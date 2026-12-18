// strata-q36's floor for --peer-reserve-mib (Forgejo #38, include/strata/qwen35/peer_reserve.hpp): a value below it is
// refused in words before the load, the default and the floor itself go on, and without a peer nothing is refused.  CPU only.
#include "strata/qwen35/peer_reserve.hpp"

#include <cstdio>
#include <string>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}
}  // namespace

int main() {
    using strata::qwen35::kPeerReserveMinMib;
    using strata::qwen35::peer_reserve_refusal;
    const std::string zero = peer_reserve_refusal(1, 0);
    check(!zero.empty(), "0 MiB with a peer is refused (the #38 start)");
    check(zero.find("--peer-reserve-mib 0") != std::string::npos && zero.find("at least 128 MiB") != std::string::npos,
          "the refusal names the value given and the floor");
    check(!peer_reserve_refusal(1, kPeerReserveMinMib - 1).empty(), "one below the floor is refused");
    check(!peer_reserve_refusal(1, -5).empty(), "a negative value is refused");
    check(peer_reserve_refusal(1, kPeerReserveMinMib).empty(), "the floor itself goes on");
    check(peer_reserve_refusal(1, 600).empty(), "the default goes on");
    check(peer_reserve_refusal(-1, 0).empty() && peer_reserve_refusal(0, 0).empty(), "without a peer nothing is refused");
    if (fails) return 1;
    std::printf("q36_peer_reserve_test: OK\n");
    return 0;
}
