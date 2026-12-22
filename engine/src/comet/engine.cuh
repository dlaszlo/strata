#pragma once
#include "model.hpp"
#include "mamba.cuh"
#include "attention.cuh"
#include "placement.hpp"
#include "moe.cuh"
#include "mtp.cuh"
#include "draft_top.cuh"
#include "prefill.cuh"
#include "readahead.hpp"
#include <fstream>
#include <filesystem>
#include <charconv>
#include <chrono>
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
    static constexpr int max_replay_depth=8;
    bool mtp_replay=false, expert_batch=false, paired_up=false, draft_argmax=false;
    bool server=false, time_decode=false, hold=false, auto_depth=false;
    std::string model, trace, routes, profile;
    PromptOptions prompt;
    int retune=0, adapt=0;
    int ctx=512, generate=1, cache_mib=0, peer_mib=0, tile=1, mtp=0, reuse=1, kv_lend=0, prefill=0, warm=0, batch_verify=0;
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
            if (key=="--serve") { server=true; continue; }
            if (++i==argc) throw std::runtime_error("missing value for "+key);
            std::string val=argv[i];
            auto toggle=[&] {
                const int v=number(val);
                if (v>1) throw std::invalid_argument(key+" expects 0 or 1");
                return v==1;
            };
            if (key=="--time-prefill") prompt.timing=toggle();
            else if (key=="--time-decode") time_decode=toggle();
            else if (key=="--hold") hold=toggle();
            else if (key=="--layer-span") prompt.span=number(val);
            else if (key=="--tc-dense") prompt.dense=toggle();
            else if (key=="--tc-moe") prompt.moe=toggle();
            else if (key=="--tc-attn") prompt.attention=toggle();
            else if (key=="--ssd") prompt.ssd=toggle();
            else if (key=="--model") model=val;
            else if (key=="--ctx") ctx=number(val);
            else if (key=="--generate") generate=number(val);
            else if (key=="--reuse") reuse=number(val);
            else if (key=="--kv-lend") kv_lend=number(val);
            else if (key=="--mtp") mtp=number(val);
            else if (key=="--share-expert-work") prompt.share_expert_work=toggle();
            else if (key=="--draft-argmax") draft_argmax=toggle();
            else if (key=="--paired-up") paired_up=toggle();
            else if (key=="--expert-batch") expert_batch=toggle();
            else if (key=="--mtp-replay") mtp_replay=toggle();
            else if (key=="--mtp-auto") auto_depth=toggle();
            else if (key=="--batch-verify") batch_verify=number(val);
            else if (key=="--warm-map") warm=number(val);
            else if (key=="--retune") retune=number(val);
            else if (key=="--adapt") adapt=number(val);
            else if (key=="--prefill") prefill=number(val);
            else if (key=="--tile") tile=number(val);
            else if (key=="--cache-mib") cache_mib=number(val);
            else if (key=="--peer-mib") peer_mib=number(val);
            else if (key=="--profile") profile=val;
            else if (key=="--routes") routes=val;
            else if (key=="--trace") trace=val;
            else if (key=="--tokens") {
                if (val.empty() || val.back()==',') throw std::invalid_argument("missing token ID");
                std::istringstream input(val);
                std::string id;
                while (std::getline(input,id,',')) tokens.push_back(number(id));
            } else throw std::runtime_error("unknown option "+key);
        }
        for (int id:tokens)
            if (id>=131072) throw std::invalid_argument("token outside Comet vocabulary");
        if (!routes.empty() && std::filesystem::exists(routes) &&
            (std::filesystem::equivalent(routes,model) ||
             (!profile.empty() && std::filesystem::equivalent(routes,profile))))
            throw std::invalid_argument("route output aliases an input file");
        if (time_decode && !server) throw std::invalid_argument("--time-decode needs --serve");
        if (hold && !server) throw std::invalid_argument("--hold needs --serve");
        if (mtp_replay && (!batch_verify || mtp<2 || mtp>max_replay_depth))
            throw std::invalid_argument("--mtp-replay needs --batch-verify 1 and --mtp 2..8");
        if (auto_depth && (!server || mtp<2 || mtp>5))
            throw std::invalid_argument("--mtp-auto needs --serve and --mtp 2..5");
        if (adapt>32 || (adapt && (!server || !cache_mib)))
            throw std::invalid_argument("--adapt needs 0..32, --serve and a primary cache");
        if (batch_verify>1 || (batch_verify && (!mtp || prefill<mtp+1)))
            throw std::invalid_argument("--batch-verify 1 needs --mtp and enough --prefill rows for verification");
        if (prompt.enabled() && (!server || prefill<96))
            throw std::invalid_argument("prompt experiments need --serve and --prefill >=96");
        if (prompt.ssd && prefill<256)
            throw std::invalid_argument("Comet SSD needs --prefill >=256");
        if (warm>1) throw std::invalid_argument("--warm-map expects 0 or 1");
        if (retune>128 || (retune && prefill<256))
            throw std::invalid_argument("--retune needs 0..128 and at least 256 prefill rows when enabled");
        if (prefill>2048 || (prefill && prefill<tile))
            throw std::invalid_argument("--prefill must be 0 or between --tile and 2048");
        if (prompt.span && (!prompt.moe || !prefill || prompt.span>131072 ||
            prompt.span<4*prefill || prompt.span%prefill || !trace.empty() || !routes.empty() ||
            cache_mib<990+(prompt.span+63)/64))
            throw std::invalid_argument("--layer-span needs --tc-moe, 4 or more whole prefill tiles, "
                                        "at most 131072 rows, enough primary cache and no traces");
        if (kv_lend>1 || (kv_lend && cache_mib<4))
            throw std::invalid_argument("--kv-lend needs 0 or 1 and at least 4 MiB primary cache when enabled");
        if (reuse>1 || (!mtp_replay && mtp>5) || tile<1 || tile>16 || model.empty() || ctx<1 || ctx>262144 || (server!=tokens.empty()) || generate<1 ||
            tokens.size()+size_t(generate)-1>size_t(ctx))
            throw std::runtime_error("usage: strata-comet --model FILE (--serve | --tokens ID,...) [--generate N] [--trace DIR]");
    }
};

struct Engine {
    Options opts;
    Model model;
    Arena arena;
    static constexpr int limit=16;
    int pos=0, row=0;
    float* state[89]{};
    float* snapshot[89]{};
    float* boundary[89]{};
    float* saved_hidden=nullptr;
    std::vector<int> saved_prompt, history;
    std::vector<float> saved_logits;
    bool valid=false, boundary_valid=false;
    float* previous=arena.allocate(4096*4);
    float* chain=arena.allocate(4096*4);
    static_assert(Options::max_replay_depth+1<=limit);
    static_assert(Options::max_replay_depth-1<=mamba_detail::slice);
    std::array<int,Options::max_replay_depth+1> verify{};
    int offered=0, consumed=0;
    int accepted=0, rejected=0, proposed=0;
    struct DraftWindow {
        int depth=0, cycles=0, accepted=0, proposed=0;
        std::array<int,6> counts{};

        int choose(int maximum,int used,int computed) {
            // Count all paid proposals, including a rejected suffix. Keep
            // at least one proposal so a predictable stretch can recover.
            if (!depth) depth=maximum;
            if (cycles==16) {
                const int hits=used-accepted, tries=computed-proposed;
                if (100*hits < 70*tries) depth=std::max(1,depth-1);
                else if (100*hits > 85*tries) depth=std::min(maximum,depth+1);
                accepted=used;
                proposed=computed;
                cycles=0;
            }
            ++cycles;
            ++counts[depth];
            return depth;
        }
    } draft_window;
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
    std::unique_ptr<PromptBatch> wide;
    PlacementStats decode_start{};
    using Clock=std::chrono::steady_clock;
    struct DecodeTiming {
        int cycles=0, rows=0;
        Clock::duration draft{}, verify{};
        // Logical is the GGUF size of the distinct host experts per tile.
        // Touched is what the host kernels load of it (PlacementStats).
        uint64_t draft_logical=0, verify_logical=0, draft_touched=0, verify_touched=0;
    } timing;
    void (*control)(int)=nullptr;

    explicit Engine(const Options& o) : opts(o),model(o.model) {
        if (!o.routes.empty()) {
            routes.open(o.routes);
            if (!routes) throw std::runtime_error("cannot open route trace");
        }
        if (o.prompt.moe || o.prompt.dense || o.prompt.attention) {
            cudaDeviceProp prop{};
            check(cudaGetDeviceProperties(&prop,0));
            if (prop.major<8) throw std::invalid_argument("Comet Tensor Core prefill needs sm_80+");
        }
        auto reader=o.warm ? warm_mapping(model) : std::jthread{};
        for (auto w:model.dense) w->device=arena.allocate(w->bytes,w->host);
        for (int i=0;i<88;i++) {
            auto kind=model.blocks[i].kind;
            if (kind==Kind::Mamba) {
                state[i]=arena.allocate(state_size*4);
                if (o.server && o.reuse) boundary[i]=arena.allocate(state_size*4);
                if (o.mtp) {
                    const size_t floats=o.mtp_replay ? replay_floats(o.mtp) : o.mtp*state_size;
                    snapshot[i]=arena.allocate(floats*sizeof(float));
                }
            }
            if (kind==Kind::Attention) cache[i]=arena.allocate(kv_bytes(opts.ctx,false));
        }
        if (o.server && o.reuse) saved_hidden=arena.allocate(4096*4);
        if (o.mtp) cache[88]=arena.allocate(kv_bytes(opts.ctx,true));
        std::vector<KvPlane> planes;
        // The draft can run ahead of the target and is deliberately excluded.
        if (o.kv_lend) for (int i=0;i<88;i++) if (cache[i]) {
            const size_t bytes=kv_bytes(o.ctx,false)/2;
            planes.push_back({cache[i],bytes});
            planes.push_back({static_cast<unsigned char*>(cache[i])+bytes,bytes});
        }
        if (o.prefill) wide=std::make_unique<PromptBatch>(arena,o.prefill,o.prompt);
        placement=std::make_unique<Placement>(model,o.cache_mib,o.peer_mib,o.profile,planes,o.prefill,o.prompt.moe,o.prompt.timing,
                                               o.expert_batch,wide ? wide->expert_work : nullptr);
        if (o.time_decode) placement->count_touched_bytes();
        reset();
        if (reader.joinable()) reader.join();
    }
    void reset() {
        valid=boundary_valid=false;
        placement->reset_loans();
        pos=offered=consumed=accepted=rejected=proposed=0;
        check(cudaMemset(previous,0,4096*4));
        for (auto s:state) if (s) check(cudaMemset(s,0,state_size*4));
    }
    template<class Stream>
    bool transfer_boundary(Stream& io,int count,bool writing) {
        size_t bytes_needed=4096*sizeof(float);
        for (auto* saved:boundary) if (saved) bytes_needed+=state_size*sizeof(float);
        for (int i=0;i<89;i++) if (cache[i]) bytes_needed+=kv_bytes(count,i==88);
        if (writing ? bytes_needed>io.remaining() : bytes_needed!=io.remaining()) return false;
        placement->require_restored();
        placement->end_decode();
        check(cudaSetDevice(0));
        if (writing) {
            if (count>pos) return false;
            check(cudaStreamSynchronize(nullptr));
        } else {
            reset();
            // Reclaim target rows before overwriting any borrowed expert.
            if (opts.kv_lend) placement->reserve_kv(kv_bytes(count,false)/2);
        }
        std::vector<unsigned char> buffer(4u<<20);
        auto copy_rows=[&](void* data,size_t bytes) {
            auto* p=static_cast<unsigned char*>(data);
            while (bytes) {
                if (control) control(0);
                const auto n=std::min(bytes,buffer.size());
                if (writing) check(cudaMemcpy(buffer.data(),p,n,cudaMemcpyDeviceToHost));
                if (!io.bytes(buffer.data(),n)) return false;
                if (!writing) check(cudaMemcpy(p,buffer.data(),n,cudaMemcpyHostToDevice));
                p+=n;
                bytes-=n;
            }
            return true;
        };
        if (!copy_rows(saved_hidden,4096*sizeof(float))) return false;
        for (auto* saved:boundary)
            if (saved && !copy_rows(saved,state_size*sizeof(float))) return false;
        // K and V are separate planes with capacity stride. Exclude all
        // generated rows, including the speculative tail of the F16 draft.
        for (int i=0;i<89;i++) if (cache[i]) {
            const auto used=kv_bytes(count,i==88)/2;
            auto* v=static_cast<unsigned char*>(cache[i])+kv_bytes(opts.ctx,i==88)/2;
            if (!copy_rows(cache[i],used) || !copy_rows(v,used)) return false;
        }
        return true;
    }
    void trace(const std::string& name,const float* data,int n=4096) {
        if (opts.trace.empty()) return;
        std::vector<float> values(n);
        check(cudaMemcpy(values.data(),data,n*4,cudaMemcpyDeviceToHost));
        auto path=opts.trace+"/"+std::to_string(pos+row)+"."+name;
        if (std::filesystem::exists(path) && std::filesystem::equivalent(path,opts.model))
            throw std::invalid_argument("trace output aliases model");
        if (!std::ofstream(path,std::ios::binary).write(reinterpret_cast<char*>(values.data()),n*4))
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
    void attention(int i,int draft_pos=-1) {
        auto& b=model.blocks[i];
        project(b.q,norm,proj);
        project(b.k,norm,proj+4096);
        project(b.v,norm,proj+4352);
        attend(cache[i],opts.ctx,i==88?draft_pos:pos+row,i==88,proj,proj+4096,proj+4352,y,nullptr,scratch);
        project(b.o,y,mixed);
        if (i==7) trace("attn_out-7",mixed);
    }
    void load_row(int t) {
        row=t;
        x=residual+4096*t;
    }
    void save_block(int i) {
        add<<<16,256>>>(x,mixed);
        if (i!=88 && !opts.trace.empty()) trace("nemotron_h_block_out-"+std::to_string(i),x);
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
        placement->run_batch(i,n,latent.data(),ids.data(),rows.data(),opts.paired_up);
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
    void forward(const int* tokens,int n,bool last_only=false,bool tentative=false) {
        if (tentative && opts.mtp_replay && n>1)
            throw std::logic_error("compact snapshots require batched verification");
        if (n<1 || n>limit || pos+n>opts.ctx) throw std::out_of_range("invalid context tile");
        // Include speculative rows before the first append or expert lookup.
        if (opts.kv_lend) placement->reserve_kv(kv_bytes(pos+n,false)/2);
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
                if (b.kind==Kind::Mamba) {
                    mamba(i);
                    if (tentative && t+1<n)
                        copy(snapshot[i]+t*state_size,state[i],state_size);
                }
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
    static void copy(float* dst,const float* src,size_t count) {
        check(cudaMemcpyAsync(dst,src,count*sizeof(float),cudaMemcpyDeviceToDevice));
    }

    // Pair token p with the normalized target state at p-1 (zero at BOS).
    // For committed positions only the K/V projections are needed.
    int draft(int token,int p,const float* prior,bool propose) {
        auto& b=model.blocks[88];
        load_row(0);
        embed(model.embedding.device,token,x,nullptr);
        rms<<<1,1024>>>(x,b.enorm.device,tmp);
        rms<<<1,1024>>>(prior,b.hnorm.device,tmp+4096);
        project(b.fusion,tmp,x);
        rms<<<1,1024>>>(x,b.norm.device,norm);
        if (!propose) {
            project(b.k,norm,proj);
            project(b.v,norm,proj+256);
            attention_detail::append<true><<<4,32>>>(cache[88],opts.ctx,p,nullptr,proj,proj+256);
            return -1;
        }
        attention(88,p);
        add<<<16,256>>>(x,mixed);
        moe(88,1);
        head_norm<<<1,1024>>>(x,b.final_norm.device,chain);
        project(model.head,chain,scores);
        if (opts.draft_argmax) {
            draft_top::Key top;
            const auto* result=draft_top::launch(scores,scratch);
            check(cudaGetLastError());
            check(cudaMemcpy(&top,result,sizeof(top),cudaMemcpyDeviceToHost));
            const int id=draft_top::token(top);
            if (id<0) throw std::runtime_error("nonfinite MTP logits");
            return id;
        }
        check(cudaMemcpy(logits.data(),scores,131072*4,cudaMemcpyDeviceToHost));
        auto top=std::max_element(logits.begin(),logits.begin()+131072);
        if (!std::isfinite(*top)) throw std::runtime_error("nonfinite MTP logits");
        return int(top-logits.begin());
    }
    void discard_tentative() {
        if (consumed<offered) {
            for (int i=0;i<88;i++) {
                if (!state[i]) continue;
                if (!opts.mtp_replay || !consumed) {
                    copy(state[i],snapshot[i]+consumed*state_size,state_size);
                } else {
                    // Replay only accepted rows from the seed boundary.
                    // Projection inputs are per layer. No expert, router,
                    // logits, attention history or position is recomputed.
                    const auto& b=model.blocks[i];
                    replay_mamba(state[i],snapshot[i],b.conv.device,b.bias.device,
                                 b.dt.device,b.a.device,wide->mixed,wide->tmp,consumed,nullptr);
                    check(cudaGetLastError());
                }
            }
        }
        consumed=offered=0;
    }

    // K/V rows before a boundary are immutable. Recurrent state is not:
    // keep the last prompt boundary as well as the live committed suffix.
    size_t begin(const std::vector<int>& prompt,const float*& cached) {
        placement->require_restored();
        placement->end_decode();
        auto extends=[&](const std::vector<int>& prefix) {
            return !prefix.empty() && prompt.size()>=prefix.size() &&
                   std::equal(prefix.begin(),prefix.end(),prompt.begin());
        };
        bool can_reuse=valid && saved_hidden;
        valid=false; // A failed request must not publish half-written state.
        accepted=rejected=proposed=0;
        if (can_reuse && prompt.size()>history.size() && extends(history)) {
            discard_tentative();
            return history.size();
        }
        // A cancelled append may have overwritten the live state, but it
        // cannot touch earlier KV rows or the saved recurrent boundary.
        if ((can_reuse || (opts.hold && boundary_valid)) && extends(saved_prompt)) {
            consumed=offered=0;
            pos=int(saved_prompt.size());
            for (int i=0;i<88;i++)
                if (state[i]) copy(state[i],boundary[i],state_size);
            copy(previous,saved_hidden,4096);
            cached=saved_logits.data();
            return saved_prompt.size();
        }
        reset();
        return 0;
    }
    void save_boundary(const std::vector<int>& prompt,size_t n,const float* last) {
        if (!saved_hidden) return;
        boundary_valid=false;
        for (int i=0;i<88;i++)
            if (state[i]) copy(boundary[i],state[i],state_size);
        copy(saved_hidden,previous,4096);
        if (last!=saved_logits.data()) saved_logits.assign(last,last+131072);
        saved_prompt.assign(prompt.begin(),prompt.begin()+n);
        boundary_valid=true;
    }
    void checkpoint(const std::vector<int>& prompt,const float* last,bool keep_boundary=false) {
        if (control) control(0);
        timing={};
        draft_window={};
        if (opts.adapt) placement->begin_decode(opts.adapt);
        if (opts.prompt.enabled() || opts.adapt) decode_start=placement->stats();
        if (!saved_hidden) return;
        if (!keep_boundary || !boundary_valid) save_boundary(prompt,prompt.size(),last);
        history=prompt;
    }
    void finish(bool ok) {
        valid=ok && saved_hidden && history.size()==size_t(pos);
        if (!ok) boundary_valid=false;
        if (opts.auto_depth) {
            const auto& c=draft_window.counts;
            std::fprintf(stderr,"comet_depth requested_1=%d requested_2=%d requested_3=%d requested_4=%d requested_5=%d\n",
                         c[1],c[2],c[3],c[4],c[5]);
        }
        if (opts.adapt) {
            placement->end_decode();
            const auto& end=placement->stats();
            std::fprintf(stderr,"comet_adapt bytes=%llu ms=%.3f\n",
                         static_cast<unsigned long long>(end.adapted_bytes-decode_start.adapted_bytes),
                         end.adapt_ms-decode_start.adapt_ms);
        }
        if (opts.time_decode) {
            using Ms=std::chrono::duration<double,std::milli>;
            // Scripts read the host_bytes fields. They hold the logical size.
            std::fprintf(stderr,"comet_phases cycles=%d rows=%d drafts=%d draft_ms=%.3f verify_ms=%.3f"
                         " draft_host_bytes=%llu verify_host_bytes=%llu\n",
                         timing.cycles,timing.rows,proposed,
                         Ms(timing.draft).count(),Ms(timing.verify).count(),
                         static_cast<unsigned long long>(timing.draft_logical),
                         static_cast<unsigned long long>(timing.verify_logical));
            std::fprintf(stderr,"comet_host_weights draft_logical_bytes=%llu verify_logical_bytes=%llu"
                         " draft_touched_bytes=%llu verify_touched_bytes=%llu\n",
                         static_cast<unsigned long long>(timing.draft_logical),
                         static_cast<unsigned long long>(timing.verify_logical),
                         static_cast<unsigned long long>(timing.draft_touched),
                         static_cast<unsigned long long>(timing.verify_touched));
        }
        if (opts.prompt.enabled()) {
            const auto& end=placement->stats();
            std::fprintf(stderr,"comet_decode accepted=%d proposed=%d",accepted,proposed);
            for (int d=0;d<3;d++)
                std::fprintf(stderr," %s_picks=%llu",d==0?"gpu0":d==1?"gpu1":"host",
                             static_cast<unsigned long long>(end.picks[d]-decode_start.picks[d]));
            std::fputc('\n',stderr);
        }
    }
    const float* advance(int token,int remaining) {
        if (control) control(0);
        const float* result=step(token,remaining);
        if (saved_hidden) history.push_back(token);
        return result;
    }
    int tile_size() const { return opts.prompt.span ? opts.prompt.span : wide ? opts.prefill : opts.tile; }
    const float* prefill(const int* tokens,int n,bool last_only,bool final=true) {
        if (control) control(0);
        if (opts.prompt.span && last_only && n>opts.prefill) {
            if (n>opts.prompt.span || pos+n>opts.ctx) throw std::out_of_range("invalid layer span");
            // n is the new suffix after begin() has subtracted the reused prefix.
            // Leave the final tile on the normal path for its exact replacement policy.
            int first=0;
            if (n>=4*opts.prefill) {
                first=((n-int(final))/opts.prefill)*opts.prefill;
                wide->run_layers(*this,tokens,first);
                if (first==n) return nullptr;
            }
            for (;first<n;first+=opts.prefill) {
                const int rows=std::min(n-first,opts.prefill);
                const bool end=first+rows==n;
                const auto* out=prefill(tokens+first,rows,true,final && end);
                if (end) return out;
            }
        }
        // A short chat or edit cannot amortize streaming most of the
        // expert bank. Keep the wide dense kernels and small expert tiles.
        if (wide && opts.server && last_only && opts.prefill>=96 && n>limit && n<96) {
            for (int first=0;first<n;first+=opts.tile) {
                const int rows=std::min(n-first,opts.tile);
                const bool end=first+rows==n;
                const auto* out=wide->run(*this,tokens+first,rows,true,final && end);
                if (end) return out;
            }
        }
        if (wide)
            return wide->run(*this,tokens,n,last_only,final);
        forward(tokens,n,last_only);
        if (opts.mtp) {
            for (int t=0;t<n;t++)
                draft(tokens[t],pos-n+t,t?hidden+(t-1)*4096:previous,false);
            copy(previous,hidden+(n-1)*4096,4096);
        }
        return logits.data()+131072*(n-1);
    }
    int predict() const {
        return consumed<offered ? verify[consumed+1] : -1;
    }
    // The caller samples only target logits. A matching token consumes
    // an already evaluated target row, including its true hidden state.
    // On mismatch restore the state after the last committed input.
    const float* step(int token,int remaining) {
        if (consumed<offered) {
            if (token==predict()) {
                draft(token,pos,previous,false);
                ++pos;
                ++accepted;
                ++consumed;
                copy(previous,hidden+consumed*4096,4096);
                return logits.data()+131072*consumed;
            }
            ++rejected;
            discard_tentative();
        }
        offered=consumed=0;
        placement->before_verify(remaining);
        verify[0]=token;
        const int requested=opts.auto_depth ? draft_window.choose(opts.mtp,accepted,proposed) : opts.mtp;
        const int depth=std::min({requested,remaining-1,opts.ctx-pos-1});
        if (opts.mtp && depth<=0) draft(token,pos,previous,false);
        // Proposal and target evaluation both return results to the host.
        // Measure wall time at those boundaries without adding GPU fences.
        auto start=Clock::time_point{};
        uint64_t logical=0, touched=0;
        if (opts.time_decode) {
            logical=placement->stats().distinct_bytes[2];
            touched=placement->stats().host_touched_bytes;
            start=Clock::now();
        }
        for (int j=0;j<depth;j++) {
            int id=draft(verify[j],pos+j,j?chain:previous,true);
            ++proposed;
            if (id==2 || id==11) break;
            verify[++offered]=id;
        }
        if (opts.time_decode) {
            const auto now=Clock::now();
            const auto& stats=placement->stats();
            timing.draft+=now-start;
            timing.draft_logical+=stats.distinct_bytes[2]-logical;
            timing.draft_touched+=stats.host_touched_bytes-touched;
            ++timing.cycles;
            timing.rows+=offered+1;
            start=now;
            logical=stats.distinct_bytes[2];
            touched=stats.host_touched_bytes;
        }
        if (opts.batch_verify && offered)
            wide->run(*this,verify.data(),offered+1,false,true,true);
        else
            forward(verify.data(),offered+1,false,true);
        if (opts.time_decode) {
            timing.verify+=Clock::now()-start;
            timing.verify_logical+=placement->stats().distinct_bytes[2]-logical;
            timing.verify_touched+=placement->stats().host_touched_bytes-touched;
        }
        // K/V beyond pos is invisible and overwritten on the next append.
        pos-=offered;
        if (opts.mtp) copy(previous,hidden,4096);
        return logits.data();
    }
};
} // namespace strata::comet
