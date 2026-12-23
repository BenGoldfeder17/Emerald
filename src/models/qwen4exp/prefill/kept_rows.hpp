// src/models/qwen4exp/prefill/kept_rows.hpp - where a prompt chunk is cut for the running states it keeps on its way
// (Prefill::keep_states): only the kernels that carry a state from row to row run in pieces (header-only, no GPU).
#pragma once

#include "basalt/models/qwen4exp/prefill/kept_state.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::prefill::detail {

/// A state kept inside a chunk: before the chunk's row `row`, into `state`.
struct KeptRow {
    int64_t row = 0;
    KeptState* state = nullptr;
};

/// The states wanted inside the chunk [p0, p0 + T), shortest first: each on the last row that is a whole number of the
/// recurrence's packets past the chunk's start, so a packet holds the rows it would hold without it. None at or before `from`
/// (the state there is held already), and one where two fall on the same row.
inline std::vector<KeptRow> kept_rows(std::vector<KeptState>& states, int64_t from, int64_t p0, int64_t T) {
    std::vector<KeptRow> out;
    for (KeptState& s : states) {
        if (s.to == nullptr || s.at < p0 || s.at >= p0 + T) continue;
        const int64_t row = (s.at - p0) / kKeptRowGrid * kKeptRowGrid;
        if (p0 + row <= from || std::any_of(out.begin(), out.end(), [&](const KeptRow& k) { return k.row == row; })) continue;
        out.push_back({row, &s});
    }
    std::sort(out.begin(), out.end(), [](const KeptRow& a, const KeptRow& b) { return a.row < b.row; });
    return out;
}

/// Rows [0, T) through `rows(first, count)` in the pieces the kept states cut them into, with `keep(k)` where one is due.
template <class Rows, class Keep>
bool in_pieces(const std::vector<KeptRow>& kept, int64_t T, Rows rows, Keep keep) {
    int64_t at = 0;
    for (const KeptRow& k : kept) {
        if (k.row > at) rows(at, k.row - at);
        at = k.row;
        if (!keep(k)) return false;
    }
    if (T > at) rows(at, T - at);
    return true;
}

}  // namespace basalt::prefill::detail
