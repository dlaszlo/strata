#include "engine.cuh"
#include "serve.hpp"
#include "checkpoints.hpp"
#include <poll.h>
#include <unistd.h>

// Only the standalone server reads stdin. Leave a queued GEN or QUIT
// untouched. A STOP unwinds the prompt through the cache restore guard.
static void check_control(int layer) {
    pollfd input{STDIN_FILENO,POLLIN,0};
    if (std::cin.rdbuf()->in_avail()>0 || (poll(&input,1,0)>0 && (input.revents&POLLIN))) {
        if (std::cin.peek()=='S') {
            std::string command;
            std::getline(std::cin,command);
            if (command=="STOP" || command=="STOP\r") throw strata::comet::pipe::RequestStopped{};
            throw std::runtime_error("invalid control command");
        }
    }
    // A layer is not a committed token prefix. Report it separately.
    if (layer && !(layer%16)) std::cout << "INFO comet_layer=" << layer << std::endl;
}

static void generate(strata::comet::Engine& engine) {
    const auto& opts=engine.opts;

    const size_t prompt=opts.tokens.size();
    int next=-1;
    auto emit=[&](size_t i,int token,const float* logits) {
        if (!std::all_of(logits,logits+131072,[](float x){ return std::isfinite(x); }))
            throw std::runtime_error("nonfinite target logits");
        next=int(std::max_element(logits,logits+131072)-logits);
        std::cout << i << " " << token << " " << next << " " << logits[next] << std::endl;
    };
    for (size_t first=0;first<prompt;) {
        int n=int(std::min<size_t>(opts.tile,prompt-first));
        engine.prefill(opts.tokens.data()+first,n,false);
        for (int t=0;t<n;t++)
            emit(first+t,opts.tokens[first+t],engine.logits.data()+131072*t);
        first+=n;
    }
    for (int j=1;j<opts.generate && next!=2 && next!=11;j++) {
        int token=next;
        emit(prompt+j-1,token,engine.step(token,opts.generate-j));
    }
    if (opts.mtp) std::cerr << "proposed=" << engine.proposed << " accepted=" << engine.accepted
                            << " rollbacks=" << engine.rejected << '\n';
}

int main(int argc,char** argv) try {
    strata::comet::Options opts(argc,argv);
    strata::comet::Engine engine(opts);
    if (opts.server) {
        if (opts.prompt.span || opts.hold) {
            std::ios::sync_with_stdio(false);
            engine.control=check_control;
        }
        strata::comet::Checkpoints checkpoints;
        if (checkpoints.enabled() && !opts.reuse)
            throw std::invalid_argument("managed Comet sessions require --reuse 1");
        strata::comet::serve(engine,opts.ctx,std::cin,std::cout,engine.control!=nullptr,opts.hold,
                             checkpoints.enabled() ? &checkpoints : nullptr);
        if (checkpoints.enabled()) checkpoints.save(engine);
    }
    else generate(engine);
    strata::comet::check(cudaDeviceSynchronize());
    const auto& stats=engine.placement->stats();
    if (opts.prefill)
        std::cerr << "prompt_slots=" << stats.prompt_slots << " prompt_upload_bytes=" << stats.prompt_upload_bytes << '\n';
    if (opts.retune)
        std::cerr << "replacements=" << stats.replacements << " replacement_bytes=" << stats.replacement_bytes << '\n';
    if (opts.kv_lend)
        std::cerr << "loan_bytes=" << stats.loan_bytes << " loan_upload_bytes=" << stats.loan_upload_bytes << '\n';
    for (int d=0;d<3;d++)
        std::cerr << (d==2?"host":d?"gpu1":"gpu0") << " resident_bytes=" << stats.resident_bytes[d]
                  << " picks=" << stats.picks[d] << " requested_bytes=" << stats.bytes[d]
                  << " distinct_tile_bytes=" << stats.distinct_bytes[d] << '\n';
} catch(const std::exception& e) {
    std::cerr << "Comet: " << e.what() << '\n';
    return 1;
}
