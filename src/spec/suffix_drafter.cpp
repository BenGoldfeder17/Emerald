// src/spec/suffix_drafter.cpp - see include/basalt/spec/suffix_drafter.hpp.
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens, int fill_cap)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match_, max_match)), fill_cap_(std::max(1, fill_cap)) {
    while (max_cap_ < capacity_tokens * 2) max_cap_ <<= 1;   // load factor <= 0.5 at the nominal capacity
    size_t cap = std::min(max_cap_, kFirstCap);
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
}

void SuffixDrafter::reset() {
    hist_.clear();
    for (const uint32_t d : dirty_) (d & kLongBit ? long_ : table_)[d & ~kLongBit] = Slot{};   // only what was filled
    dirty_.clear();
    used_[0] = used_[1] = 0;
    last_match_ = 0;
    cursor_next_ = 0;
    aux_next_ = 0;
    last_aux_ = false;
}

std::shared_ptr<const SuffixDrafter> SuffixDrafter::make_aux(const int32_t* tokens, size_t n, int min_match, int max_match) {
    if (tokens == nullptr || n < 4) return nullptr;
    auto a = std::make_shared<SuffixDrafter>(min_match, max_match, n + 64);
    a->append(tokens, n);
    return a;
}

uint64_t SuffixDrafter::tri_key(uint32_t a32, uint32_t b32, uint32_t c32) {
    const uint64_t a = a32, b = b32, c = c32;
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // key_at's
}

uint64_t SuffixDrafter::long_key(const int32_t* last) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < LONG_ORDER; ++i) h = mix(h ^ (uint32_t) last[-i]) + (uint64_t) i;   // long_key_at's
    return h | 1ull;
}

int SuffixDrafter::find_for(const int32_t* tail, size_t n, size_t& end) const {
    end = 0;
    const size_t h = hist_.size();
    if (n < 3 || h < 4) return 0;
    const Slot* slots[2] = {n >= (size_t) LONG_ORDER ? find_slot_ro(long_, long_key(tail + n - 1)) : nullptr,
                            find_slot_ro(table_, tri_key((uint32_t) tail[n - 3], (uint32_t) tail[n - 2], (uint32_t) tail[n - 1]))};
    int best = 0;
    for (const Slot* s : slots) {
        if (s == nullptr) continue;
        for (int w = 0; w < s->n; ++w) {
            const size_t p = s->pos[w];
            if (p + 1 >= h) continue;                       // nothing follows it
            int len = 0;
            while (len < max_match_ && (size_t) len < n && len <= (int) p && hist_[p - (size_t) len] == tail[n - 1 - (size_t) len]) ++len;
            if (len > best) { best = len; end = p; }
        }
    }
    return best >= min_match_ ? best : 0;
}

int SuffixDrafter::aux_pick(const int32_t* tail, size_t n, size_t pos, bool sticky, int k, int max_k, int32_t* out, int& match,
                            size_t& from, bool& used) const {
    from = 0;
    used = false;
    if (!aux_ || n == 0 || max_k <= 0) return k;
    const std::vector<int32_t>& ah = aux_->hist_;
    int alen = 0;
    bool followed = false;
    if (pos != 0 && pos < ah.size()) {   // the source being followed: its tail has to still be the history's
        while (alen < max_match_ && (size_t) alen < n && pos > (size_t) alen &&
               ah[pos - 1 - (size_t) alen] == tail[n - 1 - (size_t) alen]) ++alen;
        followed = alen >= min_match_;
    }
    size_t at = pos;
    if (!followed) {
        size_t end = 0;
        alen = aux_->find_for(tail, n, end);
        if (alen < min_match_) return k;
        at = end + 1;
    }
    from = at;   // worth following, whichever proposal is used
    // deeper than the history's own match, or as deep while this is the source the reply has been reading from
    if (!(alen > match || (alen == match && sticky && followed))) return k;
    match = alen;
    used = true;
    int j = 0;
    for (size_t q = at; q < ah.size() && j < max_k; ++q) out[j++] = ah[q];
    return j;
}

void SuffixDrafter::grow() {
    const size_t cap = std::min(max_cap_, (mask_ + 1) * 2);
    if (cap == mask_ + 1) return;
    std::vector<Slot> old[2] = {std::move(table_), std::move(long_)};
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
    std::vector<uint32_t> was = std::move(dirty_);
    dirty_.clear();
    used_[0] = used_[1] = 0;
    for (const uint32_t d : was) {   // in the order they were filled, so each key probes as it did
        const Slot& s = old[d & kLongBit ? 1 : 0][d & ~kLongBit];
        *find_slot(d & kLongBit ? long_ : table_, s.key, true) = s;
    }
}

bool SuffixDrafter::is_prefix_of(const int32_t* tokens, size_t n) const {
    const size_t h = hist_.size();
    return h <= n && (h == 0 || std::memcmp(hist_.data(), tokens, h * sizeof(int32_t)) == 0);
}

void SuffixDrafter::sync_prefix(const int32_t* tokens, size_t n, bool extend) {
    if (!extend) reset();
    last_match_ = 0;
    // A synchronized history is a fresh index: the cursor names a position in the history it was found in.
    cursor_next_ = 0;
    aux_next_ = 0;
    last_aux_ = false;
    const size_t h = hist_.size();
    if (n > h) append(tokens + h, n - h);
}

void SuffixDrafter::sync(const int32_t* tokens, size_t n) {
    sync_prefix(tokens, n, is_prefix_of(tokens, n));
}

bool SuffixDrafter::sync_and_append(const int32_t* tokens, size_t n, int32_t pick, const SuffixDrafter* prepared) {
    const bool extend = is_prefix_of(tokens, n);
    // Keep an ordinary extension cheap. Below capacity, equal histories retain the same positions regardless of table size.
    if ((!extend || hist_.empty()) && prepared != nullptr && n < max_cap_ / 2 &&
        min_match_ == prepared->min_match_ && max_match_ == prepared->max_match_ && max_cap_ == prepared->max_cap_ &&
        fill_cap_ == prepared->fill_cap_ &&
        !prepared->hist_.empty() && prepared->hist_.size() - 1 == n && prepared->hist_.back() == pick &&
        (n == 0 || std::memcmp(prepared->hist_.data(), tokens, n * sizeof(int32_t)) == 0)) {
        std::shared_ptr<const SuffixDrafter> own_aux = std::move(aux_);   // a request's own, not the prepared index's
        *this = *prepared;
        aux_ = std::move(own_aux);
        aux_next_ = 0;
        last_aux_ = false;
        last_match_ = 0;
        // The copy brings prepared's cursor along, and this drafter's own names the history it is leaving: admission
        // hands out a fresh index with no cursor, and the caller's next propose() searches one out - an append only
        // advances a cursor a search established, it never establishes one.
        cursor_next_ = 0;
        return true;
    }
    sync_prefix(tokens, n, extend);
    append(pick);
    return false;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

uint64_t SuffixDrafter::long_key_at(size_t end) const {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < LONG_ORDER; ++i) h = mix(h ^ (uint32_t) hist_[end - (size_t) i]) + (uint64_t) i;
    return h | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(std::vector<Slot>& table, uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            dirty_.push_back((uint32_t) i | (&table == &long_ ? kLongBit : 0u));
            ++used_[&table == &long_ ? 1 : 0];
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        // The appended token is the source's next token while the generation follows it; one token off and the
        // cursor no longer names a source, so it goes. Compared before push_back: at a lag of one the cursor sits
        // on the token just pushed, not on the source position it left.
        if (cursor_next_ != 0) {
            if (cursor_next_ < hist_.size() && hist_[cursor_next_] == tokens[i]) ++cursor_next_;
            else cursor_next_ = 0;
        }
        if (aux_next_ != 0) {   // the same for the second source
            if (aux_ && aux_next_ < aux_->hist_.size() && aux_->hist_[aux_next_] == tokens[i]) ++aux_next_;
            else aux_next_ = 0;
        }
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < 2) continue;
        if (std::max(used_[0], used_[1]) * 2 >= mask_ + 1) grow();   // up to max_cap_, the load factor stays <= 0.5
        push(find_slot(table_, key_at(end), true), end);
        if (end >= (size_t) LONG_ORDER - 1) push(find_slot(long_, long_key_at(end), true), end);
    }
}

void SuffixDrafter::push(Slot* s, size_t end) {
    if (s == nullptr) return;
    for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
    s->pos[0] = (uint32_t) end;
    if (s->n < WAYS) ++s->n;
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    int k = propose_own(max_k, out);
    if (!aux_) return k;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return k;
    // The second source: followed from its own cursor, or searched for the history's end. Idempotent as the own
    // proposal is: nothing here moves with a second call (the cursor is set to the same place, last_aux_ to the
    // same answer).
    const size_t tn = std::min<size_t>(n, (size_t) max_match_);
    size_t from = 0;
    bool used = false;
    k = aux_pick(hist_.data() + (n - tn), tn, aux_next_, last_aux_, k, max_k, out, last_match_, from, used);
    aux_next_ = from;
    last_aux_ = used;
    return k;
}

int SuffixDrafter::propose_own(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    // Read on from the position the last proposal used while the history still reproduces it: no search, and no
    // chance of answering with another occurrence of the same suffix. The source has to still clear min_match_,
    // the same bar the search has: below it the cursor is dropped and the search below decides. propose() does not
    // move the cursor here - serve calls it twice in a round (a launch-skip check, then the draft itself) with no
    // append() between, and a cursor that moved would hand the second call a proposal shifted by the first one's length.
    if (cursor_next_ != 0 && cursor_next_ <= cur) {
        int len = 0;
        while (len < max_match_ && cursor_next_ > (size_t) len &&
               hist_[cursor_next_ - 1 - (size_t) len] == hist_[cur - (size_t) len]) ++len;
        if (len >= min_match_) {
            last_match_ = len;
            int k = 0;
            for (size_t q = cursor_next_; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
            return k;
        }
        cursor_next_ = 0;
    }
    // The trigram slot holds only the newest repeats of a common trigram; the long slot keeps the repeats of the last
    // LONG_ORDER tokens, so an older source of a quoted stretch survives there. Longest match wins, the long slot's first.
    const Slot* slots[2] = {n >= (size_t) LONG_ORDER ? find_slot(long_, long_key_at(cur), false) : nullptr,
                            find_slot(table_, key_at(cur), false)};
    size_t best_end = 0;
    int best_len = 0;
    for (const Slot* s : slots) {
        if (s == nullptr) continue;
        for (int w = 0; w < s->n; ++w) {
            const size_t p = s->pos[w];
            if (p >= cur) continue;                         // the current suffix itself
            int len = 0;
            while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
            if (len > best_len) { best_len = len; best_end = p; }   // most recent first, so ties keep the newer
        }
    }
    if (best_len < min_match_) {
        cursor_next_ = 0;
        return 0;
    }
    last_match_ = best_len;
    // The next round reads on from where this proposal starts: append() hands back hist_[best_end + 1] first, so
    // the cursor advances one token per accepted one while the history reproduces the source.
    cursor_next_ = best_end + 1;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

const SuffixDrafter::Slot* SuffixDrafter::find_slot_ro(const std::vector<Slot>& table, uint64_t key) const {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        const Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
    return nullptr;
}

int SuffixDrafter::propose_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out) const {
    int match = 0;
    int k = propose_after_own(extra, extra_n, max_k, out, &match);
    if (aux_ && max_k > 0 && hist_.size() + extra_n >= 4) {
        // the history's end with the hypothetical tokens on it, and the aux cursor advanced over them as append() would
        constexpr size_t kTail = 256;
        int32_t tail[kTail];
        const size_t base_n = hist_.size(), tot = base_n + extra_n;
        const size_t tn = std::min<size_t>({tot, (size_t) max_match_, kTail});
        for (size_t i = 0; i < tn; ++i) {
            const size_t idx = tot - tn + i;
            tail[i] = idx < base_n ? hist_[idx] : extra[idx - base_n];
        }
        size_t pos = aux_next_;
        for (size_t i = 0; i < extra_n && pos != 0; ++i)
            pos = pos < aux_->hist_.size() && aux_->hist_[pos] == extra[i] ? pos + 1 : 0;
        size_t from = 0;
        bool used = false;
        k = aux_pick(tail, tn, pos, last_aux_, k, max_k, out, match, from, used);
    }
    if (match_out) *match_out = match;
    return k;
}

int SuffixDrafter::propose_after_own(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out) const {
    if (match_out) *match_out = 0;
    const size_t base_n = hist_.size(), tot = base_n + extra_n;
    if (tot < 4 || max_k <= 0) return 0;
    const size_t cur = tot - 1;
    const auto at = [&](size_t idx) -> int32_t {
        return idx < base_n ? hist_[idx] : extra[idx - base_n];
    };
    // A live cursor predicts the continuation of the source it locked onto. Run the same advance append() does -
    // the source may run on into the hypothetical tokens themselves, exactly as it may into the accepted ones -
    // and report the match the next propose() re-verifies backwards at its tail, so a launch-skip check and the
    // draft it stands for cannot report different matches. The bar is the search's own: below min_match_ the
    // cursor is dropped and the search decides, exactly as it does after a real append.
    if (cursor_next_ != 0) {
        size_t pos = cursor_next_;
        bool live = true;
        for (size_t i = 0; i < extra_n; ++i) {
            if (pos < base_n + i && at(pos) == extra[i]) ++pos;
            else { live = false; break; }
        }
        if (live && pos <= cur) {
            int len = 0;
            while (len < max_match_ && pos > (size_t) len &&
                   at(pos - 1 - (size_t) len) == at(cur - (size_t) len)) ++len;
            if (len >= min_match_) {
                if (match_out) *match_out = len;
                int k = 0;
                for (size_t q = pos; q <= cur && k < max_k; ++q) out[k++] = at(q);
                return k;
            }
        }
    }
    const uint64_t tri_key = [&] {
        const uint64_t a = (uint32_t) at(cur - 2), b = (uint32_t) at(cur - 1), c = (uint32_t) at(cur);
        return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
    }();
    uint64_t lkey = 0;
    if (tot >= (size_t) LONG_ORDER) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < LONG_ORDER; ++i) h = mix(h ^ (uint32_t) at(cur - (size_t) i)) + (uint64_t) i;
        lkey = h | 1ull;
    }
    const Slot* slots[2] = {tot >= (size_t) LONG_ORDER ? find_slot_ro(long_, lkey) : nullptr,
                            find_slot_ro(table_, tri_key)};
    size_t best_end = 0;
    int best_len = 0;
    for (size_t p = cur > 0 ? cur - 1 : 0; p >= base_n && p < cur; --p) {
        int len = 0;
        while (len < max_match_ && len <= (int) p && at(p - (size_t) len) == at(cur - (size_t) len)) ++len;
        if (len > best_len) { best_len = len; best_end = p; }
        if (p == 0) break;
    }
    for (const Slot* s : slots) {
        if (s == nullptr) continue;
        for (int w = 0; w < s->n; ++w) {
            const size_t p = s->pos[w];
            if (p >= cur) continue;
            int len = 0;
            while (len < max_match_ && len <= (int) p && at(p - (size_t) len) == at(cur - (size_t) len)) ++len;
            if (len > best_len) { best_len = len; best_end = p; }
        }
    }
    if (best_len < min_match_) return 0;
    if (match_out) *match_out = best_len;
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = at(q);
    return k;
}

}  // namespace basalt::spec
