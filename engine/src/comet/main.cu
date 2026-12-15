#include "model.hpp"
#include "mamba.cuh"
#include "attention.cuh"
#include "placement.hpp"
#include "moe.cuh"
#include <fstream>
#include <charconv>
#include <sstream>
#include <iostream>

namespace strata::comet {
void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Arena {
    std::vector<void*> allocations;
    float* allocate(size_t bytes,const void* source=nullptr) {
        float* p=nullptr;
        check(cudaMalloc(&p,bytes));
        allocations.push_back(p);
        if (source) check(cudaMemcpy(p,source,bytes,cudaMemcpyHostToDevice));
        return p;
    }
    ~Arena() { for (auto p:allocations) cudaFree(p); }
};

struct Options {
    std::string model, trace, routes, profile;
    int ctx=512, generate=1, cache_mib=0, peer_mib=0;
    static int number(const std::string& val) {
        int n;
        auto r=std::from_chars(val.data(),val.data()+val.size(),n);
        if (r.ec!=std::errc{} || r.ptr!=val.data()+val.size() || n<0)
            throw std::invalid_argument("invalid nonnegative number "+val);
        return n;
    }
    std::vector<int> tokens;
    Options(int argc,char** argv) {
        for (int i=1;i<argc;i++) {
            std::string key=argv[i];
            if (++i==argc) throw std::runtime_error("missing value for "+key);
            std::string val=argv[i];
            if (key=="--model") model=val;
            else if (key=="--ctx") ctx=number(val);
            else if (key=="--generate") generate=number(val);
            else if (key=="--cache-mib") cache_mib=number(val);
            else if (key=="--peer-mib") peer_mib=number(val);
            else if (key=="--profile") profile=val;
            else if (key=="--routes") routes=val;
            else if (key=="--trace") trace=val;
            else if (key=="--tokens") {
                std::istringstream input(val);
                std::string id;
                while (std::getline(input,id,',')) tokens.push_back(number(id));
            } else throw std::runtime_error("unknown option "+key);
        }
        if (model.empty() || ctx<1 || ctx>131072 || tokens.empty() || generate<1 ||
            tokens.size()+size_t(generate)-1>size_t(ctx))
            throw std::runtime_error("usage: strata-comet --model FILE --tokens ID,... [--generate N] [--trace DIR]");
    }
};

struct Engine {
    Options opts;
    Model model;
    Arena arena;
    int pos=0;
    float* state[89]{};
    float* x=arena.allocate(4096*4);
    float* norm=arena.allocate(4096*4);
    float* proj=arena.allocate(18560*4);
    float* mixed=arena.allocate(10240*4);
    float* y=arena.allocate(8192*4);
    float* tmp=arena.allocate(8192*4);
    float* scratch=arena.allocate(1<<20);

    void* cache[89]{};
    Routing* routing=reinterpret_cast<Routing*>(arena.allocate(sizeof(Routing)));
    float* raw=arena.allocate(22*1024*4);
    float* scores=arena.allocate(131072*4);
    std::vector<float> logits=std::vector<float>(131072);
    std::vector<float> rows=std::vector<float>(22*1024);
    std::ofstream routes;
    std::unique_ptr<Placement> placement;

    explicit Engine(const Options& o) : opts(o),model(o.model) {
        if (!o.routes.empty()) {
            routes.open(o.routes);
            if (!routes) throw std::runtime_error("cannot open route trace");
        }
        for (auto w:model.dense) w->device=arena.allocate(w->bytes,w->host);
        for (int i=0;i<88;i++) {
            auto kind=model.blocks[i].kind;
            if (kind==Kind::Mamba) state[i]=arena.allocate(state_size*4);
            if (kind==Kind::Attention) cache[i]=arena.allocate(kv_bytes(opts.ctx,false));
        }
        placement=std::make_unique<Placement>(model,o.cache_mib,o.peer_mib,o.profile);
        reset();
    }
    void reset() {
        pos=0;
        for (auto s:state) if (s) check(cudaMemset(s,0,state_size*4));
    }
    void trace(const std::string& name,const float* data,int n=4096) {
        if (opts.trace.empty()) return;
        std::vector<float> row(n);
        check(cudaMemcpy(row.data(),data,n*4,cudaMemcpyDeviceToHost));
        auto path=opts.trace+"/"+std::to_string(pos)+"."+name;
        if (!std::ofstream(path,std::ios::binary).write(reinterpret_cast<char*>(row.data()),n*4))
            throw std::runtime_error("cannot write "+path);
    }
    void project(const Weight& w,const float* input,float* output) {
        matvec(w.device,w.type,w.cols,w.rows,input,output,scratch,nullptr);
    }
    void mamba(int layer) {
        auto& b=model.blocks[layer];
        project(b.in,norm,proj);
        convolve<<<40,256>>>(state[layer]+8192*128,proj+8192,b.conv.device,b.bias.device,mixed);
        scan<<<1024,256>>>(state[layer],proj,mixed,b.dt.device,b.a.device,b.d.device,y);
        if (!layer) trace("mamba2_y_add_d-0",y,8192);
        gate<<<32,256>>>(proj,y);
        rms<<<8,256>>>(y,b.group.device,tmp);
        project(b.out,tmp,mixed);
        if (!layer) trace("mamba_out-0",mixed);
    }
    void attention(int i) {
        auto& b=model.blocks[i];
        project(b.q,norm,proj);
        project(b.k,norm,proj+4096);
        project(b.v,norm,proj+4352);
        attend(cache[i],opts.ctx,pos,false,proj,proj+4096,proj+4352,y,nullptr);
        project(b.o,y,mixed);
        if (i==7) trace("attn_out-7",mixed);
    }
    void moe(int i) {
        auto& b=model.blocks[i];
        project(b.reduce,norm,routing->latent);
        project(b.router,norm,proj);
        if (i==1) trace("ffn_moe_logits-1",proj,256);
        route<<<1,32>>>(proj,b.correction.device,routing);
        if (i==1) trace("ffn_moe_weights_scaled-1",routing->weights,22);
        Routing r;
        check(cudaMemcpy(&r,routing,sizeof(r),cudaMemcpyDeviceToHost));
        if (routes.is_open()) {
            routes << i;
            for (int id:r.ids) routes << ' ' << id;
            routes << '\n';
        }
        // The shared branch depends only on the normalized residual, so
        // launch it before the CPU begins working on the selected experts.
        project(b.shared_up,norm,tmp);
        relu_squared<<<21,256>>>(tmp);
        project(b.shared_down,tmp,y);
        placement->run(i,r.latent,r.ids,rows.data());
        check(cudaMemcpy(raw,rows.data(),rows.size()*4,cudaMemcpyHostToDevice));
        combine<<<4,256>>>(raw,routing,tmp);
        if (i==1) {
            trace("ffn_moe_out-1",tmp,1024);
            trace("ffn_shexp-1",y);
        }
        project(b.expand,tmp,mixed);
        add<<<16,256>>>(mixed,y);
    }
    const float* step(int token) {
        if (token<0 || token>=131072 || pos>=opts.ctx) throw std::out_of_range("token or context");
        embed(model.embedding.device,token,x,nullptr);
        trace("inp_embd",x);
        for (int i=0;i<88;i++) {
            auto& b=model.blocks[i];
            rms<<<1,1024>>>(x,b.norm.device,norm);
            if (!i) trace("attn_norm-0",norm);
            if (b.kind==Kind::Mamba) mamba(i);
            else if (b.kind==Kind::Attention) attention(i);
            else moe(i);
            add<<<16,256>>>(x,mixed);
            if (!opts.trace.empty()) trace("nemotron_h_block_out-"+std::to_string(i),x);
            check(cudaGetLastError());
        }
        rms<<<1,1024>>>(x,model.norm.device,norm);
        trace("result_norm",norm);
        project(model.head,norm,scores);
        trace("logits",scores,131072);
        check(cudaMemcpy(logits.data(),scores,logits.size()*4,cudaMemcpyDeviceToHost));
        ++pos;
        return logits.data();
    }
};
} // namespace strata::comet

int main(int argc,char** argv) try {
    strata::comet::Options opts(argc,argv);
    strata::comet::Engine engine(opts);
    const size_t prompt=opts.tokens.size();
    for (size_t i=0;i<opts.tokens.size();i++) {
        int token=opts.tokens[i];
        auto* logits=engine.step(token);
        if (!std::all_of(logits,logits+131072,[](float x){ return std::isfinite(x); }))
            throw std::runtime_error("nonfinite target logits");
        auto best=std::max_element(logits,logits+131072)-logits;
        std::cout << engine.pos-1 << " " << token << " " << best << " " << logits[best] << std::endl;
        if (i+1>=prompt && i+2<prompt+opts.generate && best!=2 && best!=11)
            opts.tokens.push_back(int(best));
    }
    strata::comet::check(cudaDeviceSynchronize());
    const auto& stats=engine.placement->stats();
    for (int d=0;d<3;d++)
        std::cerr << (d==2?"host":d?"gpu1":"gpu0") << " resident_bytes=" << stats.resident_bytes[d]
                  << " picks=" << stats.picks[d] << " requested_bytes=" << stats.bytes[d] << '\n';
} catch(const std::exception& e) {
    std::cerr << "Comet: " << e.what() << '\n';
    return 1;
}
