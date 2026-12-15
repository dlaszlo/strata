// Run with the original GGUF. Force disagreement in each draft slot and
// compare all logits after the correction and a further recurrent step.
#include "engine.cuh"
#include <cstring>

int main(int argc,char** argv) try {
    using namespace strata::comet;
    Options opts(argc,argv);
    if (opts.mtp!=3 || opts.ctx<12) throw std::invalid_argument("use --mtp 3 --tokens 3149");
    Engine engine(opts);
    for (int rejected=0;rejected<3;rejected++) {
        std::vector<int> ids={3149,12333,4790,4244,1850,2460};
        engine.reset();
        engine.prefill(ids.data(),5,true);
        engine.step(ids.back(),4);
        if (engine.offered!=3) throw std::runtime_error("expected three draft candidates");
        for (int t=0;t<rejected;t++) {
            ids.push_back(engine.predict());
            engine.step(ids.back(),4);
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
        engine.forward(ids.data(),int(ids.size()));
        if (std::memcmp(expected.data(),engine.logits.data()+131072*(ids.size()-2),expected.size()*4))
            throw std::runtime_error("target logits changed after rejecting slot "+std::to_string(rejected));
        std::cout << "rejected slot " << rejected << " exact\n";
    }
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
