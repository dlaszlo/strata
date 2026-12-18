// strata-q36: the VRAM a second card's expert tier (--peer-device) must leave free there (Forgejo #38).
//
// The tier fills the peer card with expert slots up to --peer-reserve-mib of its free memory.  What is kept is not only
// for the tier's own tables and scratch: the CUDA runtime and libraries also need memory on every card of the process.
// With 0 MiB kept, the first cuBLAS product on card 0 (its handle, its stream, card 0's buffers) stopped the engine
// before READY with "cublasGemmEx f16: cuBLAS status 14" (CUBLAS_STATUS_INTERNAL_ERROR; Ornith-1.5 Q4_K_M, 4070 Ti
// Super + 4060, at 262144 and 131072 cells) - most likely code the library loads into each card on first use; not
// traced further.  With the default 600 MiB the peer card still had 586 MiB free at READY.  So a value below the floor
// is refused at the start, in words, instead of a library error halfway through the load.  The floor is the one the
// Hy4 engine's peer keeps (hy4flash_gguf/own/device.hpp, peer_reserve_bytes).
#pragma once

#include <string>

namespace strata::qwen35 {

inline constexpr int kPeerReserveMinMib = 128;

/// Empty when the start may go on; otherwise the sentence to print (exit 2).  Without a peer (peer_device < 1) the
/// value is unused and never refused.
inline std::string peer_reserve_refusal(int peer_device, int reserve_mib) {
    if (peer_device < 1 || reserve_mib >= kPeerReserveMinMib) return {};
    return "--peer-reserve-mib " + std::to_string(reserve_mib) + ": the second card must keep at least " +
           std::to_string(kPeerReserveMinMib) +
           " MiB free (the CUDA libraries need memory on every card; with less, cuBLAS fails during the load); give " + std::to_string(kPeerReserveMinMib) + " or more, or leave it out (600)";
}

}  // namespace strata::qwen35
