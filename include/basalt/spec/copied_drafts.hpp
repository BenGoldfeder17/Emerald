// include/basalt/spec/copied_drafts.hpp - a window's drafts that no model makes: a copy or a series.
//
// Prompt lookup (SuffixDrafter::propose) reads on from an earlier repeat of the tail, in the conversation or in the second
// source. A series (SuffixDrafter::propose_series, propose_rows) continues the layout the reply's last rows share: a table's
// lines, an array's objects, with their counters advanced. Where both have an answer the policy weighs both, each with its own
// record in this request, and the series wins a tie, because the row before holds its own numbers and not the next one's. While
// the reply copies a text from outside itself only the copy is asked: that text knows what follows, and a series inside it
// would only guess. Drafts only: verify decides.
#pragma once

#include "basalt/spec/draft_policy.hpp"
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::spec {

struct CopiedDrafts {
    int k = 0;            ///< the tokens in the caller's buffer
    int match = 0;        ///< the matched suffix behind a copy; DraftPolicy::kSeries for a series
    bool aux = false;     ///< a copy read from the lookup's second source
    bool series() const { return match == DraftPolicy::kSeries; }
    /// Whether they may take a window from drafts that begin with another token: a long match, or a series.
    bool sure() const { return series() || match >= SuffixDrafter::LONG_ORDER; }
    /// The draft log's word for them: 1 the conversation, 2 the second source, 3 a series.
    int source() const { return series() ? 3 : aux ? 2 : 1; }
};

/// A series the last window did not take (the policy or the drafter had something better): the tokens that came instead
/// judge it, once the next window is planned. One a request.
struct SeriesWatch {
    int32_t next[DraftPolicy::kMaxT];
    int k = 0;
    size_t at = 0;   ///< the history's size when it was proposed
    void untaken(const int32_t* tokens, int n, size_t size) {
        k = std::min(n, DraftPolicy::kMaxT);
        std::copy(tokens, tokens + k, next);
        at = size;
    }
    void judge(const SuffixDrafter& index, DraftPolicy::LookupTrust& trust) {
        const int seen = index.size() > at ? (int) std::min<size_t>(index.size() - at, (size_t) k) : 0;
        int right = 0;
        while (right < seen && index.token(at + (size_t) right) == next[right]) ++right;
        if (seen > 0) DraftPolicy::observe_series(seen, right, trust);
        k = 0;
    }
};

/// What the drafter left for the window, as far as the choice of copied drafts sees it. A drafter's draft may be a draw of its
/// own (`drawn`): such a row keeps it by the drafter's proposal (speculative sampling), which gives the model's distribution
/// only if the choice of the window does not lean on the token drawn.
struct DrafterDrafts {
    const int32_t* ids = nullptr;
    const float* chance = nullptr;   ///< each draft's stated chance: a drawing drafter states its best token's, whatever it drew
    int n = 0;
    bool tree = false;
    bool drawn = false;
    bool lone = false;               ///< the slot runs alone: a sure copy may overrule an unsure drafter
};

/// Which copied drafts may stand for the drafter's, and how their first row is picked. Copied drafts may when they begin with
/// the drafter's own first token, or, being sure, when the drafter is unsure. With drawn drafts the two differ:
///   free    taken whatever token was drawn, so nothing the draw decides may enter the choice: every row is a plain draw;
///   agreed  taken because the token drawn is theirs, else the drafter's window runs: the first row then has to keep its draft
///           by the drafter's proposal in both cases (lead()). Taking it as a plain draw would make the agreed token too rare.
class CopyChoice {
public:
    enum class Ask { no, agreed, free };
    explicit CopyChoice(const DrafterDrafts& d) : d_(d) {}

    Ask ask(const CopiedDrafts& c, int32_t first) const {
        const bool agrees = d_.n > 0 && first == d_.ids[0];
        const bool free = d_.n == 0 || (d_.lone && c.sure() && (d_.tree || d_.chance[0] < 0.85f));
        if (!d_.drawn) return free ? Ask::free : agrees ? Ask::agreed : Ask::no;
        if (free) return Ask::free;
        return agrees && !free_taken_ ? Ask::agreed : Ask::no;   // a free window beside one that leans on the draw would lean on it too
    }
    /// The drafter's chances as the choice may know them: of drawn drafts only those stated before the draw it must not lean on.
    const float* chances(Ask a) {
        if (!d_.drawn) return d_.chance;
        for (int i = 0; i < std::min(d_.n, DraftPolicy::kMaxT); ++i) known_[i] = d_.chance[a == Ask::agreed ? std::min(i, 1) : 0];
        return known_;
    }
    /// The policy's word on drafts asked about, the series' before the copy's.
    void note(const CopiedDrafts& c, Ask a, bool taken) {
        if (a == Ask::free && taken) free_taken_ = true;
        (c.series() ? series_ : copy_) = a;
    }
    /// The leading drafts of the taken window that are the drafter's draws and are kept by its proposal (DecodeRequest::drawn_lead).
    int lead(const CopiedDrafts& c) const { return d_.drawn && (c.series() ? series_ : copy_) == Ask::agreed ? 1 : 0; }

private:
    DrafterDrafts d_;
    float known_[DraftPolicy::kMaxT] = {};
    bool free_taken_ = false;
    Ask series_ = Ask::no, copy_ = Ask::no;
};

/// The match from which a copy of a text outside the reply is followed whatever layout the reply has.
constexpr int kCopyMatch = 24;

/// A series of at most `cap` tokens: of rows that may differ in length, or of equal blocks where that reaches further.
template <class Bytes, class Piece>
int series_drafts(const SuffixDrafter& index, size_t produced, int cap, int32_t* out, const Bytes& bytes, const Piece& piece) {
    cap = std::min(cap, DraftPolicy::kMaxT);
    const int k = index.propose_rows(produced, cap, out, bytes, piece);
    if (k >= cap) return k;
    int32_t blocks[DraftPolicy::kMaxT];
    const int b = index.propose_series(produced, cap, blocks, bytes, piece, true);
    if (b <= k) return k;
    std::copy(blocks, blocks + b, out);
    return b;
}

/// What a window takes of the two: the drafts in the caller's buffer and the policy's word on them (`pick.lookup` false: neither).
struct CopiedWindow {
    CopiedDrafts drafts;
    DraftPolicy::Pick pick;
};

struct NoFields {
    int operator()(int, int32_t*) const { return 0; }
};

/// The drafts for a window of `most` rows (1 <= most <= DraftPolicy::kMaxT) into `out[0..most - 1)`. `watch`, `trust`: the
/// request's; `produced`: the reply's tokens at the history's end; `lookup_most(match)`: the rows a copy behind `match` tokens
/// may fill (a series may fill them all); `bytes`, `piece`: the tokenizer's (propose_series); `weigh(drafts, first)`: the
/// policy's pick for drafts that begin with the token `first`, asked for the series first (CopyChoice). Both are weighed and the one that promises more tokens per ms is
/// taken, the series where they are level: a reply that repeats a block with other numbers in it has a copy that holds and a
/// series that breaks, and only their records tell which. `fields(cap, out)`: another source of a series, asked where the
/// rows settle nothing (propose_fields).
template <class LookupMost, class Bytes, class Piece, class Weigh, class Fields = NoFields>
CopiedWindow copied_window(SuffixDrafter& index, SeriesWatch& watch, DraftPolicy::LookupTrust& trust, size_t produced, int most,
                           int32_t* out, const LookupMost& lookup_most, const Bytes& bytes, const Piece& piece, const Weigh& weigh,
                           const Fields& fields = {}) {
    CopiedWindow w;
    if (most < 2) return w;
    watch.judge(index, trust);
    CopiedDrafts copy;
    copy.k = index.propose(most - 1, out);
    copy.match = index.last_match();
    copy.aux = index.last_from_aux();
    int32_t next[DraftPolicy::kMaxT];
    CopiedDrafts series;
    series.match = DraftPolicy::kSeries;
    if (copy.match < kCopyMatch || !index.last_from_outside(produced)) {
        series.k = series_drafts(index, produced, most - 1, next, bytes, piece);
        if (series.k == 0) series.k = fields(most - 1, next);
    }
    copy.k = std::min(copy.k, lookup_most(copy.match) - 1);
    const DraftPolicy::Pick pick = series.k > 0 ? weigh(series, next[0]) : DraftPolicy::Pick{};
    if (copy.k > 0) w = {copy, weigh(copy, out[0])};
    if (series.k <= 0) return w;
    if (pick.lookup && (!w.pick.lookup || pick.rate >= w.pick.rate)) {
        std::copy(next, next + series.k, out);
        return {series, pick};
    }
    watch.untaken(next, series.k, index.size());
    return w;
}

}  // namespace basalt::spec
