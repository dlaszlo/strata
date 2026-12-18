// Run with the original GGUF. Force disagreement in each draft slot and
// compare all logits after the correction and a further recurrent step.
#include "engine.cuh"
#include <cstring>

int main(int argc,char** argv) try {
    using namespace strata::comet;
    Options opts(argc,argv);
    if (opts.mtp<2 || opts.ctx<7+opts.mtp) throw std::invalid_argument("need at least two drafts and room for correction");
    Engine engine(opts);
    if (opts.prompt.span) {
        // Simulate cancellation after the residual area has been overwritten.
        // A later decode must see precisely the original resident bytes.
        struct Interrupted {};
        constexpr int count=64;
        std::vector<float> before(4096*count),after(before.size());
        const auto bytes=before.size()*sizeof(float);
        try {
            engine.placement->with_layers(count,[&](float* rows) {
                check(cudaMemcpy(before.data(),rows,bytes,cudaMemcpyDeviceToHost));
                check(cudaMemset(rows,0x55,bytes));
                throw Interrupted{};
            });
            throw std::runtime_error("interruption was swallowed");
        } catch (const Interrupted&) {}
        engine.placement->require_restored();
        engine.placement->with_layers(count,[&](float* rows) {
            check(cudaMemcpy(after.data(),rows,bytes,cudaMemcpyDeviceToHost));
        });
        if (std::memcmp(before.data(),after.data(),bytes))
            throw std::runtime_error("primary expert cache changed after interruption");
        std::cout << "interrupted prompt restore exact\n";
    }
    // With --ctx 11451 a Q4_K + Q5_0 expert fits at the end of
    // each plane. The first verification tile must evict all of them.
    const bool crossing=opts.kv_lend && opts.ctx==11451;
    for (int rejected=0;rejected<opts.mtp;rejected++) {
        std::vector<int> ids={3149,12333,4790,4244,1850,2460};
        engine.reset();
        engine.prefill(ids.data(),5,true);
        if (crossing && !engine.placement->stats().loan_bytes)
            throw std::runtime_error("expected loans after five rows");
        engine.step(ids.back(),opts.mtp+1);
        if (crossing && engine.placement->stats().loan_bytes)
            throw std::runtime_error("speculative rows did not reclaim KV");
        if (engine.offered!=opts.mtp) throw std::runtime_error("unexpected draft count");
        for (int t=0;t<rejected;t++) {
            ids.push_back(engine.predict());
            engine.step(ids.back(),opts.mtp+1);
        }
        ids.push_back((engine.predict()+1)%131072);
        const float* corrected=engine.step(ids.back(),1);
        std::vector<float> expected(corrected,corrected+131072);
        if (engine.rejected!=1 || engine.accepted!=rejected)
            throw std::runtime_error("unexpected rollback count");
        ids.push_back(1010);
        const float* next=engine.step(ids.back(),1);
        expected.insert(expected.end(),next,next+131072);
        engine.reset();
        // The control tile computes everything after reclaiming all loans.
        if (opts.kv_lend) engine.placement->reserve_kv(kv_bytes(opts.ctx,false)/2);
        engine.forward(ids.data(),int(ids.size()));
        if (std::memcmp(expected.data(),engine.logits.data()+131072*(ids.size()-2),expected.size()*4))
            throw std::runtime_error("target logits changed after rejecting slot "+std::to_string(rejected));
        std::cout << "rejected slot " << rejected << " exact\n";
    }
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
