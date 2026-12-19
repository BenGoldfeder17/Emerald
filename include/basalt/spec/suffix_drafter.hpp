// include/basalt/spec/suffix_drafter.hpp - the suffix-lookup drafter (no weights, no GPU).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model and costs microseconds.
//
// Index: every trigram of the history (prompt + accepted output) maps to its WAYS most recent end positions in an
// open-addressing table, and so does every LONG_ORDER-gram in a second one: a common trigram's few slots
// fill with recent repeats, while the longer key still finds an old source of the text being quoted. The tables double as
// the history grows, up to 128 to 256 bytes per token of capacity (8 more per token used); appends are amortized O(1).
// A proposal checks the candidates of both, extends each match backwards up to `max_match`, and takes the longest
// (most recent on ties). Matches shorter than `min_match` propose nothing.
// A generation that quotes its input follows one source position for hundreds of tokens, so the drafter also keeps
// the position its last proposal read from and reads on from it while the history keeps reproducing it: a cursor
// hit needs no search and cannot answer with another occurrence of the same suffix. The cursor is state like
// last_match, and every rebuild of the history clears it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

// A second source. The history is what the model read and wrote; a reply can
// also repeat text the conversation holds in ANOTHER spelling (a file a tool returned as a JSON string, which the model
// writes back raw: the escapes make other tokens at every line break and quote) or text the client expects
// (a "predicted output"). Those tokens are no part of the history: they are indexed once per request as an immutable
// drafter of their own (make_aux) and a proposal may read on from them (set_aux). Drafts only: verify decides.

namespace basalt::spec {

class SuffixDrafter {
public:
    static constexpr int WAYS = 8;
    static constexpr int LONG_ORDER = 8;

    /// The proposals that let a lookup window replace a drafter's launch: the window's own room (window - 1 tokens) up
    /// to the drafter's fill cap. The cap is LONG_ORDER unless the model raises it (ModelSession::lookup_fill_cap): a
    /// model with a per-token side table fills its window's whole room, every other model asks at most LONG_ORDER's.
    int fill_tokens(int window) const { return window - 1 < fill_cap_ ? window - 1 : fill_cap_; }

    /// Whether a lookup proposal may replace this round's drafter launch: a long match behind the tail, proposals that
    /// fill the window (fill_tokens), and a policy that trusts the lookup. A request whose grammar is on never skips:
    /// the grammar may prune every lookup proposal, and the launch is what leaves the neural drafts behind them.
    bool replaces_launch(int match, int proposals, int window, bool policy_trusts, bool grammar) const {
        return window >= 2 && !grammar && policy_trusts && match >= 2 * LONG_ORDER && proposals >= fill_tokens(window);
    }

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19,
                           int fill_cap = LONG_ORDER);

    void reset();
    /// Synchronize the history to `tokens[0..n)`: extends incrementally if the current history is a prefix, else resets.
    void sync(const int32_t* tokens, size_t n);
    /// Sync then append the first pick. Returns true when a prepared index replaces a rebuild.
    bool sync_and_append(const int32_t* tokens, size_t n, int32_t pick, const SuffixDrafter* prepared);
    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    /// Idempotent: repeated calls without an append() in between return the same proposals.
    int propose(int max_k, int32_t* out);
    /// Propose next tokens as if `extra[0..extra_n)` were appended to the history, without mutating the index.
    int propose_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out = nullptr) const;

    /// Length of the match behind the last proposal (0 if none).
    int last_match() const { return last_match_; }
    size_t size() const { return hist_.size(); }

    /// An index over tokens that are not in any history, for set_aux: built once, read by any number of drafters.
    static std::shared_ptr<const SuffixDrafter> make_aux(const int32_t* tokens, size_t n, int min_match, int max_match);
    /// The second source proposals may read from (null: none). Kept across sync(); a request sets its own.
    void set_aux(std::shared_ptr<const SuffixDrafter> aux) {
        aux_ = std::move(aux);
        aux_next_ = 0;
        last_aux_ = false;
    }
    bool has_aux() const { return aux_ != nullptr; }
    /// Whether the last proposal read from the second source.
    bool last_from_aux() const { return last_aux_; }

private:
    /// The longest occurrence in this index's history of the token run `tail[0..n)` held elsewhere, among the slots'
    /// candidates: its length (0: none of min_match_ or more), and in `end` the history position of its last token.
    int find_for(const int32_t* tail, size_t n, size_t& end) const;
    /// A proposal's own result (`k` tokens in `out`, match `match`) against the second source's for the token run
    /// `tail[0..n)` (the history's end, hypothetical tokens included) with the aux cursor at `pos` (0: none): the aux
    /// proposal replaces it when its match is deeper, or as deep while the aux source is the one being followed.
    /// Returns the tokens in `out`; `match` updated, `from` the aux position worth following (0: none), `used` whether
    /// the aux proposal is the one in `out`.
    int aux_pick(const int32_t* tail, size_t n, size_t pos, bool sticky, int k, int max_k, int32_t* out, int& match,
                 size_t& from, bool& used) const;
    int propose_own(int max_k, int32_t* out);
    int propose_after_own(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out) const;
    static uint64_t tri_key(uint32_t a, uint32_t b, uint32_t c);
    static uint64_t long_key(const int32_t* last);   // `last` points at the run's final token
    std::shared_ptr<const SuffixDrafter> aux_;
    size_t aux_next_ = 0;    // as cursor_next_, a position in aux_'s history; 0: no aux source being followed
    bool last_aux_ = false;
    struct Slot {
        uint64_t key = 0;             // trigram hash + 1 (0 = empty)
        uint32_t pos[WAYS] = {};      // end positions, most recent first
        uint8_t n = 0;
    };
    Slot* find_slot(std::vector<Slot>& table, uint64_t key, bool insert);
    const Slot* find_slot_ro(const std::vector<Slot>& table, uint64_t key) const;
    static void push(Slot* s, size_t end);
    uint64_t key_at(size_t end) const;
    uint64_t long_key_at(size_t end) const;
    void grow();   // both tables twice as wide, the keys in again
    bool is_prefix_of(const int32_t* tokens, size_t n) const;
    void sync_prefix(const int32_t* tokens, size_t n, bool extend);

    int min_match_, max_match_, fill_cap_;
    std::vector<int32_t> hist_;
    static constexpr uint32_t kLongBit = 1u << 31;
    std::vector<Slot> table_, long_;
    std::vector<uint32_t> dirty_;   // the slots in use (long table flagged), so a reset clears only those
    size_t mask_ = 0;
    static constexpr size_t kFirstCap = 1u << 13;   // the tables start this wide and double with the history
    size_t max_cap_ = 1;
    size_t used_[2] = {0, 0};   // the slots in use in table_ and long_
    int last_match_ = 0;
    /// Where the last proposal read from: the index in hist_ of the next expected continuation token, advanced one
    /// per accepted token by append() and re-verified backwards by every proposal. 0 means no active cursor, which
    /// is a safe sentinel: a search locks only a source min_match_ deep or deeper, and that leaves next >= min_match_.
    size_t cursor_next_ = 0;
};

}  // namespace basalt::spec
