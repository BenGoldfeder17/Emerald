// include/basalt/spec/drawn_rows.hpp - how the rows of a sampled window are drawn when a drafter drew its drafts or a
// grammar refuses tokens.
//
// Speculative sampling keeps a drafter's drawn draft d by its proposal, with min(1, p(d) / q(d)), and draws what is left of
// p over q else. The two together give the model's p, so the row must be drawn that way whatever d was. A grammar that takes
// a refused draft out of the window breaks it: the row before the draft becomes a plain draw exactly when d was a refused
// token, and the allowed ones it stood for come out too often (0.637 for 0.60 in drawn_rows_test). So the window leaves the
// refused draft out, which costs no row, and the row before it is judged on it all the same.
//
// The same holds for a window of one row, which feeds no draft at all. A short copy takes the window when the drafter drew the
// copy's first token, and its first row is judged on that draw; the drafter's own window, which runs when it drew any other
// token, may have one row. A plain draw there would give the copied token too often (0.468 for 0.28 in drawn_rows_test).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::spec {

/// What a window says about the drafter's draws it was planned with (DecodeRequest::drawn_lead and refused_draft).
struct WindowDraws {
    int lead = 0;
    int32_t refused = -1;
};

/// `own`: the drafter's drafts, of which the first `drawn` are draws a row of this window keeps by their proposal: all of
/// them in the drafter's own window, the ones it was chosen for in a copy's (CopyChoice::lead), none where the drafter drew
/// nothing. `fed`: how many of its drafts the window still feeds; `cut`: a grammar took out the next one. The row that would
/// feed the draft left out is judged on it by value.
inline WindowDraws window_draws(const int32_t* own, int drawn, int fed, bool cut) {
    const int lead = std::max(0, std::min(drawn, fed));
    return {lead, lead < drawn && (cut || lead == 0) ? own[lead] : -1};
}

/// The window's leading rows that are judged on a drawn draft; `refused` is the last one's, when the window does not feed it.
struct DrawnRows {
    int n = 0;
    int32_t refused = -1;
};

/// `fed`: the drafts the window feeds, of which the request says the first `lead` are the drafter's draws; `own`: the drafts
/// the drafter left, `drawn` of them with a proposal; `refused`: DecodeRequest::refused_draft. Drafts that are not the
/// drafter's leave every row a plain draw.
inline DrawnRows drawn_rows(const int32_t* fed, int lead, const int32_t* own, int drawn, int32_t refused) {
    lead = std::max(0, std::min(lead, drawn));
    if (!std::equal(fed, fed + lead, own)) return {};
    if (refused >= 0 && lead < drawn && own[lead] == refused) return {lead + 1, refused};
    return {lead, -1};
}

/// Counts how often each row of a window is drawn again, by the script filter or the grammar: every draw takes a random
/// number of its own (ModelSession::resample_row's attempt).
class RowRedraws {
public:
    int next(int row) {
        if ((size_t) row >= n_.size()) n_.resize((size_t) row + 1, 0);
        return ++n_[(size_t) row];
    }

private:
    std::vector<int> n_;   // (empty, and no allocation, in a window without a refused token)
};

}  // namespace basalt::spec
