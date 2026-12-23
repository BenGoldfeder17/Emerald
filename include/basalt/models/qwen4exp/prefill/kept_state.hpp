// include/basalt/models/qwen4exp/prefill/kept_state.hpp - a running state a prompt read keeps as it passes a position.
#pragma once

#include <cstdint>

namespace basalt::prefill {

/// The rows a kept state lies past its chunk's start are a multiple of this: the gated delta rule's packet (gdn_prompt.cu).
constexpr int64_t kKeptRowGrid = 16;

/// The running state at a position inside a read, copied as the read passes it: the read's chunks, its products and its
/// text stay those of a read that keeps none.
struct KeptState {
    int64_t at = -1;             ///< the position asked for
    uint8_t* to = nullptr;       ///< device memory for the state: the GDN rows, the PLE history, then each QSA layer's indexer tail
    int64_t pos = -1;            ///< the position kept, `at` or up to kKeptRowGrid - 1 before it; -1 until the read has passed it
    int32_t ple_prev[2] = {-1, -1};   ///< the two tokens before `pos`, oldest first
    uint64_t bytes = 0;          ///< the bytes copied so far
};

}  // namespace basalt::prefill
