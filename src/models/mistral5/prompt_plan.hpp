// src/models/mistral5/prompt_plan.hpp - where a read of a Mistral 5 prompt keeps its tail checkpoints, and the rows one sweep of
// experts from the SSD serves (header-only, no GPU).
#pragma once

#include <array>
#include <cstdint>

namespace basalt::models::mistral5 {

/// With experts on the SSD a pass of the prompt path reads each of them once, a sweep, for up to this many rows: 8 chunks of
/// PromptPath::kHomeChunk, the most the tier lent room for on a card of 37 GB.
constexpr int kSweepRows = 32768;

/// The most rows a read takes in decode windows; a longer one runs in chunks, and a chunk copies in every expert the card lacks:
/// about a second from RAM. From the SSD of the RTX Spark N1X a read in one chunk takes 13 to 14 s to its first token whatever its rows, and one
/// in windows 1.3 s and 13 ms a row on text it has not seen (24 texts of 370 to 1,950 tokens): equal near 940 rows, and windows leave the text's
/// experts near for the reply. A picture's rows go to experts that text does not keep near, 29 ms a row at first sight (and about 12
/// for one like the last): equal at some 450.
constexpr int window_read_rows(bool off_card, bool spilled, bool picture) {
    if (!off_card) return 32;
    if (!spilled) return 320;
    return picture ? 512 : 1000;
}

/// The tail checkpoints (--prompt-cache-tail) lie this many rows before the turn checkpoint: the near one, from which a short
/// question runs in decode windows, and the far one, from which a longer question still passes over most of a document.
constexpr int kTailRows = 256, kTailFarRows = 2048;

/// The grid of the stops that a read of `rows` rows before its turn checkpoint makes for them
/// (ModelSession::tail_checkpoint_grid). A read in windows stops at almost no cost, and has no prompt path open whose buffers
/// could keep a state on the way. 0: a read too short to be worth it, or one in chunks, where a stop would cost one more pass over
/// the experts off the card (tail_points).
constexpr int tail_stop_grid(int64_t rows, int chunk_from) {
    return rows >= 2 * kTailRows && rows <= chunk_from ? kTailRows : 0;
}

/// The points whose states a read in chunks keeps as it passes them, for a turn checkpoint at `turn` and rows read from `from` on,
/// `keep` of them at most: the near one, then the far one, from which a read is a pass over the experts too, so only where it saves
/// many rows (each point adds a running state to every copy of the conversation in RAM and on disk). -1: not kept.
constexpr std::array<int64_t, 2> tail_points(int64_t turn, int64_t from, int keep, int chunk_from) {
    const int64_t rows = turn - from;
    std::array<int64_t, 2> at{-1, -1};
    if (rows <= chunk_from) return at;
    if (keep > 0 && rows >= 2 * kTailRows) at[0] = turn - kTailRows;
    if (keep > 1 && rows >= 4 * kTailFarRows) at[1] = turn - kTailFarRows;
    return at;
}

}  // namespace basalt::models::mistral5
