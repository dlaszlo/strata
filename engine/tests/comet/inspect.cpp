#include "model.hpp"
#include <iostream>
int main(int argc, char** argv) try {
    if (argc!=2) return 2;
    strata::comet::Model model(argv[1]);
    size_t bytes=0;
    for (auto& b : model.blocks)
        if (b.kind==strata::comet::Kind::Moe) bytes+=b.up.bytes+b.down.bytes;
    std::cout << model.file.tensors().size() << " tensors, " << bytes << " target expert bytes\n";
    return bytes!=34960ull*1024*1024;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
