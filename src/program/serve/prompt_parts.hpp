// src/program/serve/prompt_parts.hpp - where a prompt's read stops for a checkpoint (header-only, no GPU).
#pragma once

#include "basalt/program/conv_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace basalt::program::serve {

/// Defer both parts only when another request can share the windows and the first stop of a fresh
/// prompt is its turn checkpoint. A root, a media checkpoint or a restored prefix stays on the admission path.
inline bool fold_turn_prefix(int64_t at, int64_t to, int64_t turn, int64_t limit, size_t slots, bool another_request) {
    return slots > 1 && another_request && at == 0 && to == turn && to > 0 && to <= limit;
}

/// Whether a part that would stop at `turn` reads on to the prompt's last token `last` with the checkpoint saved at `turn`
/// afterwards: the model's running state stays valid at `turn` up to `lag` rows past it, so the rows after it need no part
/// of their own (a short one runs the prompt path on its own).
inline bool lag_turn_checkpoint(int64_t to, int64_t turn, int64_t last, int64_t lag) {
    return to == turn && turn > 0 && turn < last && last - turn <= lag;
}

/// Forced rows stop exactly at the turn checkpoint, then go on up to the last prompt token.
inline int folded_prompt_rows(int64_t pos, int64_t pending, int64_t checkpoint, int width) {
    if (checkpoint > pos) pending = std::min(pending, checkpoint - pos);
    return (int) std::min<int64_t>(width, pending);
}

/// Keep a folded turn prefix on the model's single-window plan. Split only groups that include
/// such a prefix, in their original order, without shortening any slot's forced window.
template <class SlotAt>
void limit_turn_groups(std::vector<std::vector<size_t>>& groups, const std::vector<int>& rows, int cap, SlotAt slot_at) {
    for (size_t g = 0; g < groups.size(); ++g) {
        auto& group = groups[g];
        int total = 0;
        bool prefix = false;
        for (size_t j = 0; j < group.size(); ++j) {
            const size_t i = group[j];
            const auto& sl = slot_at(i);
            prefix = prefix || (sl.pend_check > sl.p && sl.pend_check - sl.p < (int64_t) sl.pend.size());
            total += rows[i];
            if (!prefix || total <= cap || j == 0) continue;
            std::vector<size_t> tail(group.begin() + j, group.end());
            group.resize(j);
            groups.insert(groups.begin() + g + 1, std::move(tail));
            break;
        }
    }
}

/// The last complete part of a stopped prompt. The session may have advanced past it, so its running state
/// must be mounted before its tokens can become a live conversation again.
template <class Checkpoint>
const Checkpoint* stopped_prompt_checkpoint(const std::vector<Checkpoint>& checks) {
    const Checkpoint* best = nullptr;
    for (const Checkpoint& c : checks)
        if (!c.ids.empty() && (best == nullptr || c.ids.size() > best->ids.size())) best = &c;
    return best;
}

/// Where a prompt read from `resume` stops for its turn checkpoint (-1: none), the checkpoint the chat's next turn resumes
/// from: before the last `turn_token` in (resume, end) that opens the reply's own header (`reply_role`), which the next
/// turn's rendering may write differently. A template whose turn token opens no reply (`reply_role` -1: the user's turn
/// only, with no reply header in the prompt) writes the next turn's history through the prompt's last token, so
/// with `at_last_token` (a session model, which reads that token apart) the checkpoint is before it; without, before the
/// last turn token.
inline int64_t turn_boundary(const std::vector<int64_t>& ids, int64_t end, int64_t resume, int64_t turn_token,
                             int64_t reply_role, bool at_last_token) {
    int64_t at = -1;
    if (turn_token >= 0)
        for (int64_t i = end - 1; i > resume; --i)
            if (ids[(size_t) i] == turn_token) { at = i; break; }
    const bool opens_reply = at >= 0 && reply_role >= 0 && at + 1 < (int64_t) ids.size() && ids[(size_t) at + 1] == reply_role;
    if (at_last_token && !opens_reply && end - 1 > resume) at = end - 1;
    return at;
}

/// The chain's root of a prompt read from token 0: its first turn boundary below `below` (the end of the system prompt,
/// with the tools), when at least `min_tokens` precede it; -1 for none.  A boundary whose role is `reply_role` opens
/// the model's own reply: that is the new turn's header (a prompt with no system turn), which no other chat shares, so
/// it is no root and the read is not cut there.  `reply_role` -1: the template's turn token opens no reply.
/// A turn token that also opens the reply opens every turn, so one at 1, after a token that opens the prompt (a BOS),
/// opens the first turn and is no boundary.  A turn token that opens the user turn only ends the system prompt there.
/// `system_role` (-1: none): a boundary that opens another system turn does not end the system prompt, so a run of
/// leading system turns (Qwen4's reasoning-effort turn before the client's own system prompt) is one system prompt and
/// the root sits at the end of the last of them.
inline int64_t root_boundary(const std::vector<int64_t>& ids, int64_t below, int64_t turn_token, int64_t reply_role,
                             int64_t min_tokens, int64_t system_role = -1) {
    if (turn_token < 0 || min_tokens <= 0) return -1;
    const int64_t from = reply_role >= 0 && ids.size() > 1 && ids[1] == turn_token ? 2 : 1;
    for (int64_t i = from; i < below && i < (int64_t) ids.size(); ++i)
        if (ids[(size_t) i] == turn_token) {
            if (system_role >= 0 && i + 1 < (int64_t) ids.size() && ids[(size_t) i + 1] == system_role) continue;
            const bool reply = reply_role >= 0 && i + 1 < (int64_t) ids.size() && ids[(size_t) i + 1] == reply_role;
            return i >= min_tokens && !reply ? i : -1;
        }
    return -1;
}

/// The tail checkpoints of a prompt read of fresh text (--prompt-cache-tail): the last `count` multiples of the model's
/// tail grid (ModelSession::tail_checkpoint_grid) below the turn checkpoint at `turn`, shortest first, each with a whole
/// `grid` of fresh tokens or more past `floor` (where the read starts, or the root checkpoint it takes) before it.  A
/// prompt that shares the start and parts inside the last turn - the same document with another question, in a new chat
/// - then resumes from the deepest one it reaches: at most a grid and the question are read again, where it read the
/// whole turn.  The grid is the model's prompt chunk, where every read cuts its pieces anyway, so a read that stops at a
/// multiple takes the arithmetic of one that runs through it.  `inside(g)`: g falls inside a picture's rows, where no
/// read stops.  None without a turn checkpoint, a grid or a count.
template <class Inside>
std::vector<int64_t> tail_boundaries(int64_t floor, int64_t turn, int64_t grid, int count, Inside inside) {
    std::vector<int64_t> out;
    if (grid <= 0 || count <= 0 || turn <= 0) return out;
    for (int64_t g = (turn - 1) / grid * grid; g - std::max<int64_t>(floor, 0) >= grid && (int) out.size() < count; g -= grid)
        if (!inside(g)) out.insert(out.begin(), g);
    return out;
}

/// Whether `c` is a tail checkpoint (ConversationCheckpoint::kPeriodic); a checkpoint type without sources has none.
template <class Checkpoint>
bool periodic_checkpoint(const Checkpoint& c) {
    if constexpr (requires { c.source == Checkpoint::kPeriodic; }) return c.source == Checkpoint::kPeriodic;
    else return false;
}

/// The `tails` tail checkpoints among checks[i] for i in `on` that a slot keeps beside its root and latest turn ends: the
/// longest, for the latest message sent again with another end, then those of the longest reads, so a new chat with the same
/// document finds them after the chat that read it has gone on for turns with shorter messages; of equals the longer.
template <class Checkpoint>
std::vector<size_t> kept_tails(const std::vector<Checkpoint>& checks, const std::vector<size_t>& on, size_t tails) {
    std::vector<size_t> out;
    for (const size_t i : on)
        if (periodic_checkpoint(checks[i])) out.push_back(i);
    std::stable_sort(out.begin(), out.end(), [&](size_t a, size_t b) { return checks[a].ids.size() > checks[b].ids.size(); });
    if constexpr (requires(const Checkpoint& c) { c.read_rows; })
        if (out.size() > 2)
            std::stable_sort(out.begin() + 1, out.end(), [&](size_t a, size_t b) { return checks[a].read_rows > checks[b].read_rows; });
    if (out.size() > tails) out.resize(tails);
    return out;
}

/// A tail checkpoint a chain drops once it holds more than the `most` it keeps (kept_tails); checks.size() for none.
template <class Checkpoint>
size_t chain_tail_victim(const std::vector<Checkpoint>& checks, size_t most) {
    std::vector<size_t> every(checks.size());
    for (size_t i = 0; i < every.size(); ++i) every[i] = i;
    const std::vector<size_t> kept = kept_tails(checks, every, checks.size());
    return kept.size() > most ? kept.back() : checks.size();
}

/// The checkpoint the shared pool gives up first, as {chain, index}; {chains.size(), 0} when only what every chain needs is left
/// (then conv_cache::pool_victim's rule).  In this order: a tail checkpoint beside a better one of its chain; a turn end past
/// the root, the anchor and the two latest of its chain (what a batch slot keeps, conv_cache::kSlotCheckpoints), the least
/// recently used first; the last tail of a chain.  Of tails the one whose read was the shortest goes first, then the least recently
/// used.  So a document's point outlasts old turns, and never takes the place of a turn a chat goes on from.
template <class Checkpoint>
std::pair<size_t, size_t> pool_spare_victim(const std::vector<std::vector<Checkpoint>*>& chains) {
    const std::pair<size_t, size_t> none{chains.size(), 0};
    std::pair<size_t, size_t> extra = none, turn = none, last = none;
    const auto at = [&](std::pair<size_t, size_t> v) -> const Checkpoint& { return (*chains[v.first])[v.second]; };
    const auto worse = [](const Checkpoint& a, const Checkpoint& b) {
        return a.read_rows != b.read_rows ? a.read_rows < b.read_rows : a.used < b.used;
    };
    for (size_t c = 0; c < chains.size(); ++c) {
        const std::vector<Checkpoint>& ch = *chains[c];
        size_t best = ch.size();
        std::vector<size_t> turns;
        for (size_t i = 0; i < ch.size(); ++i) {
            if (!periodic_checkpoint(ch[i])) turns.push_back(i);
            else if (best == ch.size() || !worse(ch[i], ch[best])) best = i;
        }
        for (size_t i = 0; i < ch.size(); ++i)
            if (periodic_checkpoint(ch[i]) && i != best && (extra == none || worse(ch[i], at(extra)))) extra = {c, i};
        if (best < ch.size() && (last == none || worse(ch[best], at(last)))) last = {c, best};
        std::stable_sort(turns.begin(), turns.end(), [&](size_t a, size_t b) { return ch[a].ids.size() < ch[b].ids.size(); });
        for (size_t k = 1; k + (basalt::program::conv_cache::kSlotCheckpoints - 1) < turns.size(); ++k) {
            const Checkpoint& t = ch[turns[k]];
            if (!t.anchor && t.source != Checkpoint::kRoot && (turn == none || t.used < at(turn).used)) turn = {c, turns[k]};
        }
    }
    // with no tail anywhere the chains keep what they always did
    if (last == none) return none;
    return extra != none ? extra : turn != none ? turn : last;
}

/// The exact edge of the final projected media block, using the same pad run as prefill.
template <class ImageKey, class Token>
int64_t media_end_boundary(const std::vector<ImageKey>& imgs, const std::vector<Token>& ids,
                           int64_t image_pad, int64_t video_pad) {
    if (imgs.empty()) return -1;
    int64_t end = imgs.back().start;
    if (end < 0 || end >= (int64_t) ids.size()) return -1;
    const int64_t start = end;
    while (end < (int64_t) ids.size() &&
           (ids[(size_t) end] == image_pad || (video_pad >= 0 && ids[(size_t) end] == video_pad))) ++end;
    return end > start ? end : -1;
}

/// Keep the unchanged pictures before the final media block. Image identity includes its position; a cut at
/// its start excludes that block from the checkpoint's image keys and never splits its rows.
template <class ImageKey>
int64_t media_prefix_boundary(const std::vector<ImageKey>& imgs, int64_t floor, int64_t below) {
    if (imgs.size() < 2) return -1;
    const int64_t at = imgs.back().start;
    return at > floor && at < below ? at : -1;
}

/// The checkpoints inside a read that the model keeps on its way instead of stopping there (ModelSession::prefill_keep_rows), ascending:
/// those of `points` between `from` and the turn checkpoint at `turn`, for a read of at least `min_rows` rows (0: none).
inline std::vector<int64_t> kept_inside(std::vector<int64_t> points, int64_t from, int64_t turn, int64_t min_rows) {
    if (min_rows <= 0 || turn - from < min_rows) return {};
    std::sort(points.begin(), points.end());
    points.erase(std::unique(points.begin(), points.end()), points.end());
    std::erase_if(points, [&](int64_t p) { return p <= from || p >= turn; });
    return points;
}

/// The end of a mixed text and picture part that starts at `at`, of at most `most` rows unless its first pictures (up to
/// `pictures_end`) take more: before the next picture (`next_picture`, -1: none), at the read's stop when at most `rest` rows would
/// be left.
inline int64_t mixed_part_end(int64_t at, int64_t to, int64_t pictures_end, int64_t next_picture, int64_t most, int64_t rest) {
    int64_t end = std::max(pictures_end, at + most);
    if (next_picture >= 0 && next_picture < to) return std::min(end, next_picture);
    return to - end <= rest ? to : end;
}

/// The oldest non-root checkpoint, leaving retained media boundaries and the chain's anchor (the turn end the next user
/// turn resumes from, ConversationCheckpoint::anchor) in place while turn ends rotate, and the `tails` longest tail
/// checkpoints (kept_tails).  With nothing else left, the oldest that is not the root.
template <class Checkpoint>
size_t slot_checkpoint_victim(const std::vector<Checkpoint>& checks, int64_t media_a = -1, int64_t media_b = -1,
                              size_t tails = 0) {
    size_t root = 0;
    for (size_t i = 1; i < checks.size(); ++i)
        if (checks[i].ids.size() < checks[root].ids.size()) root = i;
    std::vector<size_t> every(checks.size());
    for (size_t i = 0; i < every.size(); ++i) every[i] = i;
    const std::vector<size_t> kept = kept_tails(checks, every, tails);
    size_t oldest = checks.size(), any = checks.size();
    for (size_t i = 0; i < checks.size(); ++i) {
        if (i == root) continue;
        if (any == checks.size() || checks[i].ids.size() < checks[any].ids.size()) any = i;
        if ((int64_t) checks[i].ids.size() != media_a && (int64_t) checks[i].ids.size() != media_b && !checks[i].anchor &&
            std::find(kept.begin(), kept.end(), i) == kept.end() &&
            (oldest == checks.size() || checks[i].ids.size() < checks[oldest].ids.size())) oldest = i;
    }
    return oldest < checks.size() ? oldest : any;
}

/// The places a slot's chain holds past its root and latest turn ends for its tail checkpoints: the `tails` longest that
/// slot_checkpoint_victim keeps, the chain's shortest (which it keeps as the root anyway) not counted.
template <class Checkpoint>
size_t slot_tail_places(const std::vector<Checkpoint>& checks, size_t tails) {
    if (checks.empty()) return 0;
    size_t root = 0;
    for (size_t i = 1; i < checks.size(); ++i)
        if (checks[i].ids.size() < checks[root].ids.size()) root = i;
    std::vector<size_t> every(checks.size());
    for (size_t i = 0; i < every.size(); ++i) every[i] = i;
    const std::vector<size_t> kept = kept_tails(checks, every, tails);
    return kept.size() - (std::find(kept.begin(), kept.end(), root) != kept.end() ? 1 : 0);
}

/// The turn checkpoint at `to` becomes the chain's anchor (ConversationCheckpoint::anchor), the only one: its request did
/// not continue the conversation the chain holds token for token, so a run of exact continuations (tool calls) starts at
/// it.  A request that continues the held conversation exactly leaves the anchor where it is.
template <class Checkpoint>
void mark_turn_anchor(std::vector<Checkpoint>& checks, int64_t to) {
    for (Checkpoint& c : checks) c.anchor = (int64_t) c.ids.size() == to && c.source == Checkpoint::kTurnEnd;
}

/// The checkpoints a batch slot keeps at admission, moved out of `checks`: the conversation's shortest (the system prompt,
/// which other requests may share) and its longest ones, conv_cache::kSlotCheckpoints in all (its next turn, and the
/// turn before it, where the next turn resumes when a side request ran in between), and the anchor (one more), where
/// the next user turn resumes after tool calls whose reasoning its history drops.  Includes a checkpoint whose length
/// equals `live.size()`, which is where `in_slot` admissions leave `live` when the turn checkpoint sits at `n - 1`
/// before any decode step runs.  `out` takes them shortest first, as a chain holds them (conv_cache.hpp); the others
/// stay in `checks`, in their order. Optional media boundaries share the existing pool budget, and so do the `tails`
/// longest tail checkpoints (kept_tails), where a new chat with the same document resumes.
/// Moved, not copied: a checkpoint is the model's whole running state, and the
/// admission waits for its copy.
template <class Checkpoint, class IdsEqual>
void select_slot_checkpoints(std::vector<Checkpoint>& checks, const std::vector<int32_t>& live, IdsEqual ids_equal,
                             std::vector<Checkpoint>& out, int64_t media_a = -1, int64_t media_b = -1,
                             size_t tails = 0) {
    std::vector<size_t> on;   // the checkpoints on live's path
    for (size_t i = 0; i < checks.size(); ++i) {
        const Checkpoint& c = checks[i];
        if (!c.ids.empty() && c.ids.size() <= live.size() && ids_equal(c.ids.data(), c.ids.size(), live.data()))
            on.push_back(i);
    }
    if (on.empty()) return;
    std::stable_sort(on.begin(), on.end(),
                     [&](size_t a, size_t b) { return checks[a].ids.size() < checks[b].ids.size(); });
    // the root and the longest ones; with an anchor past the root, one more. Tail checkpoints have places of their own below, or
    // the two of a long message would push out the turn before it
    const bool anchored = std::any_of(on.begin() + 1, on.end(), [&](size_t i) { return checks[i].anchor; });
    const size_t most = basalt::program::conv_cache::kSlotCheckpoints + (anchored ? 1 : 0);
    std::vector<size_t> keep{on.front()}, longest;
    for (size_t k = 1; k < on.size(); ++k)
        if (tails == 0 || !periodic_checkpoint(checks[on[k]])) longest.push_back(on[k]);
    keep.insert(keep.end(), longest.end() - (std::ptrdiff_t) std::min(longest.size(), most - 1), longest.end());
    // Optional media anchors share the existing checkpoint pool; pressure may evict them as usual.
    for (const size_t i : on)
        if (((int64_t) checks[i].ids.size() == media_a || (int64_t) checks[i].ids.size() == media_b) &&
            std::find(keep.begin(), keep.end(), i) == keep.end())
            keep.push_back(i);
    // the anchor too: the next user turn resumes from it once the tool calls past it are dropped from the history
    for (const size_t i : on)
        if (checks[i].anchor && std::find(keep.begin(), keep.end(), i) == keep.end()) keep.push_back(i);
    for (const size_t i : kept_tails(checks, on, tails))
        if (std::find(keep.begin(), keep.end(), i) == keep.end()) keep.push_back(i);
    std::sort(keep.begin(), keep.end(), [&](size_t a, size_t b) { return checks[a].ids.size() < checks[b].ids.size(); });
    for (const size_t i : keep) out.push_back(std::move(checks[i]));
    std::sort(keep.begin(), keep.end());
    for (auto i = keep.rbegin(); i != keep.rend(); ++i)   // the later ones first: the earlier stay put
        checks.erase(checks.begin() + (std::ptrdiff_t) *i);
}

/// Another slot's start of a prompt: `slot` -1 for none; `at` the slot's checkpoint, null for its whole conversation;
/// `chain` the checkpoints it comes from (the slot's root is looked up there).
template <class Checkpoint>
struct SlotStart {
    int slot = -1;
    int64_t tokens = 0;
    const Checkpoint* at = nullptr;
    const std::vector<Checkpoint>* chain = nullptr;
};

/// The longest start of the prompt past `floor` tokens that a slot other than `own` holds with the request's control
/// vector `cvec`: a checkpoint of a slot that decodes or keeps its conversation (the cells below a checkpoint never
/// change), or with `live_ends` an idle slot's whole conversation. `eligible(slot, ids, imgs)` checks the prompt match
/// and whether the source can be copied. The first eligible slot wins a tie.
template <class Slot, class Eligible>
auto slot_start(const std::vector<Slot>& slots, int own, bool cvec, int64_t floor, bool live_ends, Eligible eligible) {
    using Checkpoint = typename std::decay_t<decltype(std::declval<const Slot&>().checks)>::value_type;
    SlotStart<Checkpoint> best;
    for (int b = 0; b < (int) slots.size(); ++b) {
        const Slot& sl = slots[(size_t) b];
        if (b == own || (!sl.active && !sl.cached) || sl.cvec != cvec) continue;
        if (live_ends && !sl.active && (int64_t) sl.ids.size() > std::max(floor, best.tokens) && eligible(b, sl.ids, sl.imgs))
            best = {b, (int64_t) sl.ids.size(), nullptr, &sl.checks};
        for (const Checkpoint& c : sl.checks)
            if ((int64_t) c.ids.size() > std::max(floor, best.tokens) && eligible(b, c.ids, c.imgs))
                best = {b, (int64_t) c.ids.size(), &c, &sl.checks};
    }
    return best;
}

/// Extend a selected checkpoint only through a finished text reply. Keep the normal path when the original suffix
/// might use a batched prompt kernel instead of decode windows: the two computations round differently.
/// The draft layer pairs the last committed position with the following pick, which must match too.
template <class Slot, class Eligible>
bool idle_tail(const Slot& sl, int b, int64_t checkpoint, const std::vector<int32_t>& ids, int64_t limit, Eligible eligible) {
    const int64_t end = (int64_t) sl.ids.size();
    return checkpoint > 0 && limit > 0 && (int64_t) ids.size() - 1 - checkpoint <= limit &&
           sl.cached && !sl.active && !sl.partial && !sl.swapped && !sl.stop && sl.imgs.empty() && sl.pend.empty() &&
           sl.p == end && end > checkpoint && sl.ids.size() < ids.size() && ids[sl.ids.size()] == sl.x &&
           eligible(b, sl.ids, sl.imgs);
}

/// The longest checkpoint of a chain past `floor` tokens that begins the prompt (`starts(ids, imgs)`), the first of
/// equals; null when none.
template <class Checkpoint, class Starts>
const Checkpoint* chain_start(const std::vector<Checkpoint>& checks, int64_t floor, Starts starts) {
    const Checkpoint* best = nullptr;
    for (const Checkpoint& c : checks)
        if ((int64_t) c.ids.size() > floor && starts(c.ids, c.imgs)) {
            best = &c;
            floor = (int64_t) c.ids.size();
        }
    return best;
}

/// `best`, or the longest checkpoint of `checks` past it and `floor` as slot `slot`'s, with `checks` as its chain (the
/// solo chain is slot 0's conversation, kept apart from slot 0's own chain).
template <class Checkpoint, class Eligible>
SlotStart<Checkpoint> chain_or_slot(SlotStart<Checkpoint> best, int slot, const std::vector<Checkpoint>& checks,
                                    int64_t floor, Eligible eligible) {
    const auto starts = [&](const auto& ids, const auto& imgs) { return eligible(slot, ids, imgs); };
    if (const Checkpoint* c = chain_start(checks, std::max(floor, best.tokens), starts))
        best = {slot, (int64_t) c->ids.size(), c, &checks};
    return best;
}

/// Moves an idle slot's checkpoints back into the solo chain without duplicating checkpoints already held there, and
/// keeps the chain shortest first, as conv_cache.hpp has it: the evictors pin a chain's first checkpoint as its root.
/// Appended, the slot's root would sit behind the turn ends its admission left in the chain, unpinned and with the
/// stalest stamp of all (a turn that continues the conversation never mounts it): the first to leave once the chain
/// passes --prompt-cache, and a new chat would read the whole system prompt again.
template <class Checkpoint, class IdsEqual>
void merge_slot_checkpoints(std::vector<Checkpoint>& src, std::vector<Checkpoint>& dst, IdsEqual ids_equal) {
    for (Checkpoint& c : src) {
        const bool have = std::any_of(dst.begin(), dst.end(), [&](const Checkpoint& k) {
            return k.ids.size() == c.ids.size() && k.imgs == c.imgs &&
                   ids_equal(k.ids.data(), k.ids.size(), c.ids.data());
        });
        if (!have) dst.push_back(std::move(c));
    }
    src.clear();
    std::stable_sort(dst.begin(), dst.end(),
                     [](const Checkpoint& a, const Checkpoint& b) { return a.ids.size() < b.ids.size(); });
}

/// Moves checkpoints from `src` that are valid prefixes of (`live`, `live_imgs`) into `dst`, skipping duplicates,
/// and clears `src`. Used when slot 0 is parked so middle turn checkpoints kept in the solo chain travel with the
/// parked conversation and never outlive slot 0's KV cells as stale checkpoints.
template <class Checkpoint, class ImgKey, class ImgsBelow, class IdsEqual>
void merge_prefix_checkpoints(std::vector<Checkpoint>& src, std::vector<Checkpoint>& dst,
                              const std::vector<int32_t>& live, const std::vector<ImgKey>& live_imgs,
                              ImgsBelow imgs_below, IdsEqual ids_equal) {
    for (Checkpoint& c : src) {
        if (c.ids.empty() || c.ids.size() > live.size()) continue;
        if (!ids_equal(c.ids.data(), c.ids.size(), live.data())) continue;
        if (c.imgs != imgs_below(live_imgs, (int64_t) c.ids.size())) continue;
        const bool have = std::any_of(dst.begin(), dst.end(), [&](const Checkpoint& k) {
            return k.ids.size() == c.ids.size() && k.imgs == c.imgs &&
                   ids_equal(k.ids.data(), k.ids.size(), c.ids.data());
        });
        if (!have) dst.push_back(std::move(c));
    }
    src.clear();
}

/// The root a conversation taken back from a batch slot keeps: of the slot's checkpoints, the shortest that the resumed
/// tokens (`resumed`, `resumed_imgs`) extend, other than `from` (the checkpoint the resume starts at, which the caller
/// keeps anyway; nullptr when it starts at the slot's last token).  In practice the end of the system prompt, which the
/// evictors pin (conv_cache.hpp).  Without it the chain held only the point it resumed from: the root was gone from then
/// on, and the next prompt that shared only the system prompt with the conversation - a client that rewrote its
/// history, a new chat - was read from token 0.  Returns `checks.size()` for none.
template <class Checkpoint, class ImgKey, class ImgsBelow, class IdsEqual>
size_t slot_root_checkpoint(const std::vector<Checkpoint>& checks, const Checkpoint* from,
                            const std::vector<int32_t>& resumed, const std::vector<ImgKey>& resumed_imgs,
                            ImgsBelow imgs_below, IdsEqual ids_equal) {
    size_t root = checks.size();
    for (size_t i = 0; i < checks.size(); ++i) {
        const Checkpoint& c = checks[i];
        if (&c == from || c.ids.empty() || c.ids.size() >= resumed.size()) continue;
        if (!ids_equal(c.ids.data(), c.ids.size(), resumed.data())) continue;
        if (c.imgs != imgs_below(resumed_imgs, (int64_t) c.ids.size())) continue;
        if (root == checks.size() || c.ids.size() < checks[root].ids.size()) root = i;
    }
    return root;
}

}  // namespace basalt::program::serve
