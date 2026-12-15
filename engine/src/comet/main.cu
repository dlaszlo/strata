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
    int ctx=512, generate=1, cache_mib=0, peer_mib=0, tile=1;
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
            else if (key=="--tile") tile=number(val);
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
        if (tile<1 || tile>16 || model.empty() || ctx<1 || ctx>131072 || tokens.empty() || generate<1 ||
            tokens.size()+size_t(generate)-1>size_t(ctx))
            throw std::runtime_error("usage: strata-comet --model FILE --tokens ID,... [--generate N] [--trace DIR]");
    }
};

struct Engine {
    Options opts;
    Model model;
    Arena arena;
    static constexpr int limit=16;
    int pos=0, row=0;
    float* state[89]{};
    float* residual=arena.allocate(limit*4096*4);
    float* x=residual;
    float* shared=arena.allocate(limit*4096*4);
    float* hidden=arena.allocate(limit*4096*4);
    float* norm=arena.allocate(4096*4);
    float* proj=arena.allocate(18560*4);
    float* mixed=arena.allocate(10240*4);
    float* y=arena.allocate(8192*4);
    float* tmp=arena.allocate(8192*4);
    float* scratch=arena.allocate(1<<20);

    void* cache[89]{};
    Routing* routing=reinterpret_cast<Routing*>(arena.allocate(limit*sizeof(Routing)));
    float* raw=arena.allocate(limit*22*1024*4);
    float* scores=arena.allocate(limit*131072*4);
    std::vector<float> logits=std::vector<float>(limit*131072);
    std::vector<float> rows=std::vector<float>(limit*22*1024);
    std::array<Routing,limit> host_routes;
    std::array<float,limit*1024> latent;
    std::array<int,limit*22> ids;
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
        auto path=opts.trace+"/"+std::to_string(pos+this->row)+"."+name;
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
        attend(cache[i],opts.ctx,pos+row,false,proj,proj+4096,proj+4352,y,nullptr);
        project(b.o,y,mixed);
        if (i==7) trace("attn_out-7",mixed);
    }
    void load_row(int t) {
        row=t;
        x=residual+4096*t;
    }
    void save_block(int i) {
        add<<<16,256>>>(x,mixed);
        if (!opts.trace.empty()) trace("nemotron_h_block_out-"+std::to_string(i),x);
    }
    void moe(int i,int n) {
        auto& b=model.blocks[i];
        const auto& scale=i==88 ? b.post : b.norm;
        for (int t=0;t<n;t++) {
            load_row(t);
            rms<<<1,1024>>>(x,scale.device,norm);
            project(b.reduce,norm,routing[t].latent);
            project(b.router,norm,proj);
            if (i==1) trace("ffn_moe_logits-1",proj,256);
            route<<<1,32>>>(proj,b.correction.device,routing+t);
            if (i==1) trace("ffn_moe_weights_scaled-1",routing[t].weights,22);
        }
        check(cudaMemcpy(host_routes.data(),routing,n*sizeof(Routing),cudaMemcpyDeviceToHost));
        for (int t=0;t<n;t++) {
            auto& r=host_routes[t];
            std::copy_n(r.latent,1024,latent.data()+t*1024);
            std::copy_n(r.ids,22,ids.data()+t*22);
            if (routes.is_open()) {
                routes << i;
                for (int id:r.ids) routes << ' ' << id;
                routes << '\n';
            }
            // Overlap shared projections with expert work on the host.
            if (n>1) rms<<<1,1024>>>(residual+4096*t,scale.device,norm);
            project(b.shared_up,norm,tmp);
            relu_squared<<<21,256>>>(tmp);
            project(b.shared_down,tmp,shared+4096*t);
        }
        placement->run_batch(i,n,latent.data(),ids.data(),rows.data());
        check(cudaMemcpy(raw,rows.data(),size_t(n)*22*1024*4,cudaMemcpyHostToDevice));
        for (int t=0;t<n;t++) {
            load_row(t);
            combine<<<4,256>>>(raw+t*22*1024,routing+t,tmp);
            if (i==1) {
                trace("ffn_moe_out-1",tmp,1024);
                trace("ffn_shexp-1",shared+t*4096);
            }
            project(b.expand,tmp,mixed);
            add<<<16,256>>>(mixed,shared+t*4096);
            save_block(i);
        }
    }

    // One layer at a time. State and attention advance in token order,
    // while repeated expert requests can share the same packed rows.
    void forward(const int* tokens,int n,bool last_only=false) {
        if (n<1 || n>limit || pos+n>opts.ctx) throw std::out_of_range("invalid context tile");
        for (int t=0;t<n;t++) {
            if (tokens[t]<0 || tokens[t]>=131072) throw std::out_of_range("invalid token");
            load_row(t);
            embed(model.embedding.device,tokens[t],x,nullptr);
            trace("inp_embd",x);
        }
        for (int i=0;i<88;i++) {
            auto& b=model.blocks[i];
            if (b.kind==Kind::Moe) moe(i,n);
            else for (int t=0;t<n;t++) {
                load_row(t);
                rms<<<1,1024>>>(x,b.norm.device,norm);
                if (!i) trace("attn_norm-0",norm);
                if (b.kind==Kind::Mamba) mamba(i);
                else attention(i);
                save_block(i);
            }
            check(cudaGetLastError());
        }
        int start=last_only?n-1:0;
        for (int t=0;t<n;t++) {
            load_row(t);
            rms<<<1,1024>>>(x,model.norm.device,hidden+4096*t);
            if (t<start) continue;
            trace("result_norm",hidden+4096*t);
            project(model.head,hidden+4096*t,scores+131072*t);
            trace("logits",scores+131072*t,131072);
        }
        check(cudaMemcpy(logits.data()+131072*start,scores+131072*start,
                         size_t(n-start)*131072*4,cudaMemcpyDeviceToHost));
        pos+=n;
        load_row(0);
    }
    const float* step(int token) {
        forward(&token,1);
        return logits.data();
    }
};
} // namespace strata::comet

int main(int argc,char** argv) try {
    strata::comet::Options opts(argc,argv);
    strata::comet::Engine engine(opts);
    const size_t prompt=opts.tokens.size();
    for (size_t first=0;first<opts.tokens.size();) {
        int n=int(std::min<size_t>(opts.tile,opts.tokens.size()-first));
        engine.forward(opts.tokens.data()+first,n);
        for (int t=0;t<n;t++) {
            size_t i=first+t;
            auto* logits=engine.logits.data()+131072*t;
            if (!std::all_of(logits,logits+131072,[](float x){ return std::isfinite(x); }))
                throw std::runtime_error("nonfinite target logits");
            auto best=std::max_element(logits,logits+131072)-logits;
            std::cout << i << " " << opts.tokens[i] << " " << best << " " << logits[best] << std::endl;
            if (i+1>=prompt && i+2<prompt+opts.generate && best!=2 && best!=11)
                opts.tokens.push_back(int(best));
        }
        first+=n;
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
