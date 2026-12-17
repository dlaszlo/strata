// Test-only binary. stdin has a GEN line followed by optional token IDs
// separated by spaces. stdout has the prompt and the target logit rows,
// including the original prompt's last row. Never use private requests.
#include "engine.cuh"
#include "serve.hpp"
#include <unistd.h>

int main(int argc,char** argv) try {
    using namespace strata::comet;
    Options opts(argc,argv);
    if (!opts.server || !opts.prefill || !opts.trace.empty() || isatty(STDOUT_FILENO))
        throw std::invalid_argument("use --serve --prefill N and redirect binary stdout");
    std::string line,cmd;
    if (!std::getline(std::cin,line)) throw std::invalid_argument("missing GEN request");
    std::istringstream input(line);
    if (!(input>>cmd) || cmd!="GEN") throw std::invalid_argument("expected GEN");
    auto req=strata::comet::pipe::parse_request(input,opts.ctx);
    std::vector<int> forced;
    while (std::cin>>line) {
        const int id=Options::number(line);
        if (id>=strata::comet::pipe::vocabulary || forced.size()>=size_t(opts.ctx)-req.prompt.size())
            throw std::invalid_argument("invalid continuation");
        forced.push_back(id);
    }
    Engine engine(opts);
    const float* logits=nullptr;
    for (size_t first=0;first<req.prompt.size();) {
        int n=int(std::min<size_t>(engine.tile_size(),req.prompt.size()-first));
        logits=engine.prefill(req.prompt.data()+first,n,true,first+n==req.prompt.size());
        first+=n;
    }
    static_assert(sizeof(int)==4 && sizeof(float)==4);
    const int header[]={int(req.prompt.size()),int(forced.size())};
    std::cout.write(reinterpret_cast<const char*>(header),sizeof(header));
    std::cout.write(reinterpret_cast<const char*>(req.prompt.data()),header[0]*4);
    if (!forced.empty()) std::cout.write(reinterpret_cast<const char*>(forced.data()),header[1]*4);
    auto emit=[](const float* row) {
        if (!row || !std::all_of(row,row+strata::comet::pipe::vocabulary,[](float x){ return std::isfinite(x); }))
            throw std::runtime_error("invalid target row");
        if (!std::cout.write(reinterpret_cast<const char*>(row),strata::comet::pipe::vocabulary*4))
            throw std::runtime_error("write failed");
    };
    emit(logits);
    for (int id:forced) emit(engine.step(id,1));
    check(cudaDeviceSynchronize());
    if (!std::cout.flush()) throw std::runtime_error("flush failed");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Comet probe: " << e.what() << '\n';
    return 1;
}
