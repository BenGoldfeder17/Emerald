// src/models/mistral5/prompt_plan.hpp - where a read of a Mistral 5 prompt keeps its tail checkpoints, and the rows one sweep of
// experts from the SSD serves (header-only, no GPU).
#pragma once

#include <array>
#include <cstdint>

namespace basalt::models::mistral5 {

/// With experts on the SSD a pass of the prompt path reads each of them once, a sweep, for up to this many rows: 8 chunks of
/// PromptPath::kHomeChunk, the most the tier lent room for on a card of 37 GB.
constexpr int kSweepRows = 32768;

/// The most rows a read takes in decode windows; a longer one runs in chunks, and a chunk copies in the experts the card lacks: every one
/// from RAM, about a second; from the SSD the ones its rows choose (PromptPath, a pass of one chunk). Seconds to the first token on the
/// RTX Spark N1X with experts on the SSD, in windows and in a chunk: 90 rows 1.7 to 3.3 and 1.6 to 2.3, 300 rows 5.6 and 3.0, 1,000
/// rows 13.3 and 4.1 on text it has not seen; in a chat that goes on, whose experts are near, 110 rows 1.2 and 1.3, 160 rows 1.9
/// and 1.5. A picture of 320 x 240 (117 rows) takes the same either way, a larger one less in a chunk.
constexpr int window_read_rows(bool off_card, bool spilled) {
    if (!off_card) return 32;
    return spilled ? 96 : 320;
}

/// The tail checkpoints (--prompt-cache-tail) lie this many rows before the turn checkpoint: the near one, from which windows read a
/// short question, and a second one for a longer question, the further back the longer the document. A read keeps them as it
/// passes them (tail_points), never by a stop: every read long enough for one runs in chunks, where a stop would cost one more pass.
constexpr int kTailNearRows = 64, kTailRows = 256, kTailFarRows = 2048;

/// The points whose states a read in chunks keeps as it passes them, for a turn checkpoint at `turn` and rows read from `from` on,
/// `keep` of them at most: the near one, then the second one, from which a read is a pass over the experts too, so only where it
/// saves rows enough (each point adds a running state to every copy of the conversation in RAM and on disk). -1: not kept.
constexpr std::array<int64_t, 2> tail_points(int64_t turn, int64_t from, int keep, int chunk_from) {
    const int64_t rows = turn - from;
    std::array<int64_t, 2> at{-1, -1};
    if (rows <= chunk_from) return at;
    if (keep > 0 && rows >= 4 * kTailNearRows) at[0] = turn - kTailNearRows;
    if (keep > 1 && rows >= 2 * kTailRows) at[1] = turn - (rows >= 4 * kTailFarRows ? kTailFarRows : kTailRows);
    return at;
}

}  // namespace basalt::models::mistral5
