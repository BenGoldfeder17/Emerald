// src/models/qwen4exp/serve/tail_points.hpp - the points of a prompt read whose running state a Qwen4 or Flash-Next read keeps on
// its way (--prompt-cache-tail, --prompt-cache-every; header-only, no GPU).
#pragma once

#include "basalt/program/conv_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// The tail checkpoints lie this many rows before the turn checkpoint: the near one, from which a new chat with the same document
/// and a short question reads little more than the question, and the far one for a longer question.
constexpr int64_t kTailNear = 256, kTailFar = 2048;
/// The fewest fresh rows before the turn a read keeps each of them for: a shorter one is read again in well under half a second, and
/// a kept state costs its read some 20 ms on an RTX Spark N1X and a place in the pool.
constexpr int64_t kTailNearFrom = 2048, kTailFarFrom = 16384;

/// The points kept by a read of the fresh rows [from, turn) before the turn checkpoint at `turn`, ascending: `tail` (at most two)
/// before the turn, and with `every` above 0 also the last conv_cache::kInside multiples of it, none within half of `every` of
/// either end. A kept state costs the read a copy: it is not cut there, so its text is that of a read that keeps none.
inline std::vector<int64_t> tail_points(int64_t from, int64_t turn, int tail, int64_t every) {
    std::vector<int64_t> at;
    from = std::max<int64_t>(from, 0);
    const int64_t rows = turn - from;
    if (tail > 0 && rows >= kTailNearFrom) at.push_back(turn - kTailNear);
    if (tail > 1 && rows >= kTailFarFrom) at.push_back(turn - kTailFar);
    if (every > 0 && rows >= every) {
        const int64_t half = every / 2 + every % 2;
        size_t n = 0;
        for (int64_t p = (turn - half) / every * every; p - from >= half && n < basalt::program::conv_cache::kInside; p -= every, ++n)
            at.push_back(p);
    }
    std::sort(at.begin(), at.end());
    at.erase(std::unique(at.begin(), at.end()), at.end());
    return at;
}

}  // namespace basalt::models::qwen4exp::serve
