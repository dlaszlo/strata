#include "model.hpp"
#include "mamba.cuh"
#include <fstream>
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
    std::string model, trace;
    int ctx=512;
    std::vector<int> tokens;
    Options(int argc,char** argv) {
        for (int i=1;i<argc;i++) {
            std::string key=argv[i];
            if (++i==argc) throw std::runtime_error("missing value for "+key);
            std::string val=argv[i];
            if (key=="--model") model=val;
            else if (key=="--ctx") ctx=std::stoi(val);
            else if (key=="--trace") trace=val;
            else if (key=="--tokens") {
                std::istringstream input(val);
                std::string id;
                while (std::getline(input,id,',')) tokens.push_back(std::stoi(id));
            } else throw std::runtime_error("unknown option "+key);
        }
        if (model.empty() || ctx<1 || ctx>131072 || tokens.empty())
            throw std::runtime_error("usage: strata-comet --model FILE --tokens ID,... [--trace DIR]");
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

    explicit Engine(const Options& o) : opts(o),model(o.model) {
        auto& b=model.blocks[0];
        if (b.kind!=Kind::Mamba) throw std::runtime_error("expected a recurrent first block");
        for (auto w:{&model.embedding,&b.in,&b.norm,&b.conv,&b.bias,&b.dt,&b.a,&b.d,&b.group,&b.out})
            w->device=arena.allocate(w->bytes,w->host);
        state[0]=arena.allocate(state_size*4);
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
    void step(int token) {
        if (token<0 || token>=131072 || pos>=opts.ctx) throw std::out_of_range("token or context");
        embed(model.embedding.device,token,x,nullptr);
        trace("inp_embd",x);
        rms<<<1,1024>>>(x,model.blocks[0].norm.device,norm);
        trace("attn_norm-0",norm);
        mamba(0);
        add<<<16,256>>>(x,mixed);
        trace("nemotron_h_block_out-0",x);
        check(cudaGetLastError());
        ++pos;
    }
};
} // namespace strata::comet

int main(int argc,char** argv) try {
    strata::comet::Options opts(argc,argv);
    strata::comet::Engine engine(opts);
    for (int token:opts.tokens) engine.step(token);
    strata::comet::check(cudaDeviceSynchronize());
} catch(const std::exception& e) {
    std::cerr << "Comet: " << e.what() << '\n';
    return 1;
}
