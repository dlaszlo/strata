#pragma once
#include "model.hpp"
#include "mamba.cuh"
#include "attention.cuh"
#include "moe.cuh"
#include "placement.hpp"
#include "prompt_timing.hpp"
#include "prompt_dense.cuh"
#include "prompt_ssd.cuh"
#include "prompt_attention.cuh"
#include "prompt_options.hpp"

namespace strata::comet {
namespace prompt_detail {
static __global__ void gather_ids(const Routing* routes,int* ids) {
    if (threadIdx.x<22) ids[blockIdx.x*22+threadIdx.x]=routes[blockIdx.x].ids[threadIdx.x];
}

static __global__ void append_draft(void* cache,int capacity,int start,const float* kv) {
    const int t=blockIdx.y;
    attention_detail::append_row<true>(cache,capacity,start+t,nullptr,kv+t*512,kv+t*512+256);
}
} // namespace prompt_detail

// Scratch lifetimes are per layer. No vocabulary-sized matrix is allocated
// per prompt position. The diagnostic CLI still requests all its small rows.
struct PromptBatch {
    float *x,*norm,*proj,*mixed,*y,*tmp,*raw,*scratch;
    float* expert_work=nullptr;
    Routing* routing;
    int* device_ids;
    int* bounds=nullptr;
    std::vector<int> ids;
    PromptOptions options;
    PromptTiming timing;
    std::unique_ptr<ssd_detail::Handle> ssd;

    template<class Arena>
    PromptBatch(Arena& arena,int n,PromptOptions opts) : ids(22*n),options(opts),timing(opts.timing) {
        auto rows=[&](size_t cols){ return arena.allocate(n*cols*sizeof(float)); };
        if (opts.ssd) ssd=std::make_unique<ssd_detail::Handle>();
        x=rows(4096);
        // The recurrent scan starts after b.in consumes norm on the same
        // stream. Small SSD tiles may need more than the RMS output size.
        const size_t norm_bytes=size_t(n)*4096*sizeof(float);
        const size_t scan_bytes=opts.ssd && n>=256 ?
            std::max(norm_bytes,sizeof(ssd_detail::Workspace)) : norm_bytes;
        if (opts.share_expert_work) {
            // The MoE shared projection leaves 4096 floats per row live
            // in mixed. Once it consumes norm, the rest of mixed, y and norm
            // can hold the expert quantizer. The staging streams join before
            // combine writes y. The primary projection stays on stream zero.
            mixed=arena.allocate(size_t(n)*(10240+8192)*sizeof(float)+scan_bytes);
            y=mixed+size_t(n)*10240;
            norm=y+size_t(n)*8192;
            expert_work=mixed+size_t(n)*4096;
        } else {
            norm=arena.allocate(scan_bytes);
        }
        // The router and shared projections finish before the expert jobs
        // write raw. Their streams join before combine reads raw, and only
        // then does the expansion write proj. Mamba needs both slices live.
        constexpr int projection=18560, temporary=8192;
        static_assert(22*1024 <= projection+temporary);
        raw=proj=rows(projection+temporary);
        tmp=proj+size_t(n)*projection;
        if (!opts.share_expert_work) {
            mixed=rows(10240);
            y=rows(8192);
        }
        if (opts.dense) bounds=reinterpret_cast<int*>(arena.allocate(2*sizeof(int)));
        scratch=arena.allocate(opts.dense ? prompt_detail::pg::q8_bytes(n,8192) :
                              size_t(n)*8192/32*sizeof(dense_detail::Activation));
        routing=reinterpret_cast<Routing*>(arena.allocate(n*sizeof(Routing)));
        device_ids=reinterpret_cast<int*>(arena.allocate(ids.size()*sizeof(int)));
    }

    static void ensure(cudaError_t status) {
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    void project(const Weight& w,int n,const float* in,float* out,int xs=0,int ys=0) {
        if (bounds && n>=96 && (w.type==Q4K || w.type==Q6K)) {
            prompt_detail::project_tc(w.device,w.type,w.cols,w.rows,in,out,
                xs ? xs : w.cols,ys ? ys : w.rows,n,bounds,scratch,nullptr);
            return;
        }
        matvec_batch(w.device,w.type,w.cols,w.rows,in,out,scratch,nullptr,n,
                     xs ? xs : w.cols,ys ? ys : w.rows);
    }

    template<class Engine>
    void experts(Engine& e,int i,int n,bool compact,bool final) {
        auto& b=e.model.blocks[i];
        constexpr int stride=sizeof(Routing)/sizeof(float);
        timing.boundary(PromptTiming::Route);
        project(b.reduce,n,norm,routing->latent,4096,stride);
        project(b.router,n,norm,proj);
        route<<<n,32>>>(proj,b.correction.device,routing);
        if (compact) {
            // Small windows should keep both resident caches and the CPU
            // lane. Only their dense projections and scan are batched here.
            ensure(cudaMemcpy(e.host_routes.data(),routing,n*sizeof(Routing),cudaMemcpyDeviceToHost));
            for (int t=0;t<n;t++) {
                std::copy_n(e.host_routes[t].ids,22,ids.data()+t*22);
                std::copy_n(e.host_routes[t].latent,1024,e.latent.data()+t*1024);
            }
        } else {
            prompt_detail::gather_ids<<<n,32>>>(routing,device_ids);
            ensure(cudaMemcpy(ids.data(),device_ids,size_t(n)*22*sizeof(int),cudaMemcpyDeviceToHost));
        }
        if (e.routes.is_open()) {
            for (int t=0;t<n;t++) {
                e.routes << i;
                for (int j=0;j<22;j++) e.routes << ' ' << ids[t*22+j];
                e.routes << '\n';
            }
        }
        timing.boundary(PromptTiming::Shared);
        project(b.shared_up,n,norm,tmp);
        relu_squared<<<21*n,256>>>(tmp);
        project(b.shared_down,n,tmp,mixed);
        timing.boundary(PromptTiming::Experts);
        if (compact) {
            e.placement->run_batch(i,n,e.latent.data(),ids.data(),e.rows.data(),e.opts.paired_up);
            ensure(cudaMemcpy(raw,e.rows.data(),size_t(n)*22*1024*sizeof(float),cudaMemcpyHostToDevice));
        } else {
            e.placement->run_prompt(i,n,routing->latent,stride,ids.data(),raw);
            if (final && n>=256 && e.opts.retune) {
                timing.boundary(PromptTiming::Replace);
                ensure(cudaStreamSynchronize(nullptr));
                e.placement->retune(i,n,ids.data(),e.opts.retune);
            }
        }
        timing.boundary(PromptTiming::Dense);
        combine<<<dim3(4,n),256>>>(raw,routing,y);
        project(b.expand,n,y,proj);
        add<<<16*n,256>>>(proj,mixed);
    }

    template<class Engine>
    void seed_draft(Engine& e,const int* tokens,int n) {
        auto& b=e.model.blocks[88];
        // y[0] belongs to the preceding tile, y[1..n] to the current tile.
        Engine::copy(y,e.previous,4096);
        for (int t=0;t<n;t++) embed(e.model.embedding.device,tokens[t],x+t*4096,nullptr);
        rms<<<dim3(1,n),1024>>>(x,b.enorm.device,tmp,8192);
        rms<<<dim3(1,n),1024>>>(y,b.hnorm.device,tmp+4096,8192);
        project(b.fusion,n,tmp,x);
        rms<<<dim3(1,n),1024>>>(x,b.norm.device,norm);
        project(b.k,n,norm,proj,4096,512);
        project(b.v,n,norm,proj+256,4096,512);
        prompt_detail::append_draft<<<dim3(4,n),32>>>(e.cache[88],e.opts.ctx,e.pos,proj);
        Engine::copy(e.previous,y+4096*n,4096);
    }

    template<class Engine>
    void layer(Engine& e,int i,float* residual,int position,int n,bool verify,bool final) {
        auto& b=e.model.blocks[i];
        timing.boundary(PromptTiming::Dense);
        rms<<<dim3(1,n),1024>>>(residual,b.norm.device,norm);
        if (b.kind==Kind::Mamba) {
            project(b.in,n,norm,proj);
            timing.boundary(PromptTiming::Scan);
            if (ssd && !verify && n>=256) {
                ssd_detail::run(*ssd,reinterpret_cast<ssd_detail::Workspace*>(norm),e.state[i],
                    proj,b.conv.device,b.bias.device,b.dt.device,b.a.device,b.d.device,
                    b.group.device,mixed,y,tmp,n,nullptr);
            } else {
                mamba_batch(e.state[i],proj,b.conv.device,b.bias.device,b.dt.device,b.a.device,b.d.device,
                    b.group.device,mixed,y,tmp,n,nullptr,verify ? e.snapshot[i] : nullptr,e.opts.mtp_replay);
            }
            timing.boundary(PromptTiming::Dense);
            project(b.out,n,tmp,proj);
        } else if (b.kind==Kind::Attention) {
            project(b.q,n,norm,proj,4096,4608);
            project(b.k,n,norm,proj+4096,4096,4608);
            project(b.v,n,norm,proj+4352,4096,4608);
            timing.boundary(PromptTiming::Attention);
            const auto attention=options.attention && n>=96 ?
                attention_detail::attend_flash : attend_batch;
            attention(e.cache[i],e.opts.ctx,position,n,proj,proj+4096,proj+4352,y,
                         4608,4608,4608,4096,nullptr);
            timing.boundary(PromptTiming::Dense);
            project(b.o,n,y,proj);
        } else {
            experts(e,i,n,verify || (e.opts.server && n<=e.limit),final);
        }
        add<<<16*n,256>>>(residual,proj);
        if (!e.opts.trace.empty()) for (int t=0;t<n;t++) {
            e.row=t;
            e.trace("nemotron_h_block_out-"+std::to_string(i),residual+4096*t);
        }
        ensure(cudaGetLastError());
    }

    // Only whole tiles reach this path. Preserve the order of every
    // recurrent update and the causal attention frontier within each layer.
    template<class Engine>
    void run_layers(Engine& e,const int* tokens,int count) {
        const int n=e.opts.prefill;
        if (count<n || count%n || count>options.span || e.pos+count>e.opts.ctx)
            throw std::out_of_range("invalid layer reuse extent");
        for (int t=0;t<count;t++) if (tokens[t]<0 || tokens[t]>=131072)
            throw std::out_of_range("invalid token");
        if (e.opts.kv_lend) e.placement->reserve_kv(kv_bytes(e.pos+count,false)/2);
        timing.begin(e.pos,count);
        if (bounds) prompt_detail::set_bounds<<<1,1>>>(bounds,n);
        e.placement->with_layers(count,[&](float* rows) {
            for (int t=0;t<count;t++)
                embed(e.model.embedding.device,tokens[t],rows+size_t(t)*4096,nullptr);
            for (int i=0;i<88;i++) {
                for (int first=0;first<count;first+=n) {
                    layer(e,i,rows+size_t(first)*4096,e.pos+first,n,false,false);
                    if (e.control) e.control(first+n==count ? i+1 : 0);
                }
            }
            timing.boundary(PromptTiming::Draft);
            if (e.opts.mtp) for (int first=0;first<count;first+=n) {
                rms<<<dim3(1,n),1024>>>(rows+size_t(first)*4096,e.model.norm.device,y+4096);
                seed_draft(e,tokens+first,n);
                e.pos+=n;
            }
            else e.pos+=count;
            ensure(cudaGetLastError());
            timing.boundary(PromptTiming::Replace);
        });
        timing.finish();
    }

    template<class Engine>
    const float* run(Engine& e,const int* tokens,int n,bool last_only,bool final,bool verify=false) {
        if (n<1 || n>e.opts.prefill || e.pos+n>e.opts.ctx || (!last_only && n>e.limit))
            throw std::out_of_range("invalid wide prompt tile");
        if (verify && (n>e.opts.mtp+1 || last_only || !final))
            throw std::out_of_range("invalid verification tile");
        for (int t=0;t<n;t++) if (tokens[t]<0 || tokens[t]>=131072)
            throw std::out_of_range("invalid token");
        PlacementStats before{};
        if (options.timing && n>=96) before=e.placement->stats();
        timing.begin(e.pos,n);
        if (bounds && n>=96) prompt_detail::set_bounds<<<1,1>>>(bounds,n);
        if (e.opts.kv_lend) e.placement->reserve_kv(kv_bytes(e.pos+n,false)/2);
        for (int t=0;t<n;t++) embed(e.model.embedding.device,tokens[t],x+t*4096,nullptr);
        for (int i=0;i<88;i++) layer(e,i,x,e.pos,n,verify,final);
        timing.boundary(PromptTiming::Other);
        float* hidden=verify ? e.hidden : y+4096;
        rms<<<dim3(1,n),1024>>>(x,e.model.norm.device,hidden);
        if (final) {
            const int start=last_only ? n-1 : 0;
            project(e.model.head,n-start,hidden+4096*start,e.scores);
            if (!e.opts.trace.empty()) for (int t=start;t<n;t++) {
                e.row=t;
                e.trace("result_norm",hidden+4096*t);
                e.trace("logits",e.scores+131072*(t-start),131072);
            }
            ensure(cudaMemcpy(e.logits.data(),e.scores,size_t(n-start)*131072*4,cudaMemcpyDeviceToHost));
        }
        timing.boundary(PromptTiming::Draft);
        if (!verify && e.opts.mtp) seed_draft(e,tokens,n);
        ensure(cudaGetLastError());
        timing.finish();
        if (options.timing && n>=96) {
            const auto& end=e.placement->stats();
            std::fprintf(stderr,"comet_staging start=%d rows=%d bytes=%llu cpu_pack_ms=%.3f "
                         "cpu_wait_ms=%.3f dma_sum_ms=%.3f staged_kernel_sum_ms=%.3f\n",
                         e.pos,n,static_cast<unsigned long long>(end.prompt_upload_bytes-before.prompt_upload_bytes),
                         end.stage_pack_ms-before.stage_pack_ms,end.stage_wait_ms-before.stage_wait_ms,
                         end.stage_copy_ms-before.stage_copy_ms,end.stage_compute_ms-before.stage_compute_ms);
        }
        e.pos+=n;
        e.load_row(0);
        return final ? e.logits.data()+(last_only ? 0 : n-1)*131072 : nullptr;
    }
};
} // namespace strata::comet
