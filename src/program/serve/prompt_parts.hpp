// src/program/serve/prompt_parts.hpp - where a prompt's read stops for a checkpoint (header-only, no GPU).
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/program/conv_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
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

/// Save behind a completed read only while the model still holds that state. Staying on the
/// absolute chunk grid lets a shortened edit use the same prompt arithmetic as a fresh read.
inline int64_t late_edit_boundary(int64_t from, int64_t at, int64_t turn, int64_t chunk, int64_t lag) {
    if (chunk <= 0 || lag <= 0 || from < 0 || turn <= from || at < turn) return -1;
    const int64_t pos = (turn - 1) / chunk * chunk;
    return pos - from >= 8192 && at - pos <= lag ? pos : -1;
}

/// Forced rows stop exactly at the turn checkpoint, then go on up to the last prompt token.
inline int folded_prompt_rows(int64_t pos, int64_t pending, int64_t checkpoint, int width) {
    if (checkpoint > pos) pending = std::min(pending, checkpoint - pos);
    return (int) std::min<int64_t>(width, pending);
}

/// Keep folded prompt-reading slots on the model's single-window plan. Split only groups that include
/// a slot flagged by `limited(i)`, in their original order, without shortening any slot's forced window.
template <class Limited>
void limit_folded_groups(std::vector<std::vector<size_t>>& groups, const std::vector<int>& rows, int cap, Limited limited) {
    for (size_t g = 0; g < groups.size(); ++g) {
        auto& group = groups[g];
        int total = 0;
        bool capped = false;
        for (size_t j = 0; j < group.size(); ++j) {
            const size_t i = group[j];
            capped = capped || limited(i);
            total += rows[i];
            if (!capped || total <= cap || j == 0) continue;
            std::vector<size_t> tail(group.begin() + j, group.end());
            group.resize(j);
            groups.insert(groups.begin() + g + 1, std::move(tail));
            break;
        }
    }
}

/// Keep a folded turn prefix on the model's single-window plan. Split only groups that include
/// such a prefix, in their original order, without shortening any slot's forced window.
template <class SlotAt>
void limit_turn_groups(std::vector<std::vector<size_t>>& groups, const std::vector<int>& rows, int cap, SlotAt slot_at) {
    limit_folded_groups(groups, rows, cap, [&](size_t i) {
        const auto& sl = slot_at(i);
        return sl.pend_check > sl.p && sl.pend_check - sl.p < (int64_t) sl.pend.size();
    });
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

/// A checkpoint inside a long message (ConversationCheckpoint::kPeriodic), beside the root and the turn ends: a tail
/// checkpoint, a multiple of --prompt-cache-every (stride_stops) or a start shared with a waiting prompt. A checkpoint type
/// without sources has none.
template <class Checkpoint>
bool is_stride(const Checkpoint& c) {
    if constexpr (requires { c.source; Checkpoint::kPeriodic; }) return c.source == Checkpoint::kPeriodic;
    else if constexpr (requires { c.source; }) return c.source == basalt::core::ConversationCheckpoint::kPeriodic;
    else return false;
}

/// The `tails` strides among checks[i] for i in `on` that a chain keeps beside its root and latest turn ends: the
/// longest, for the latest message sent again with another end, then those of the longest reads, so a new chat with the same
/// document finds them after the chat that read it has gone on for turns with shorter messages; of equals the longer.
template <class Checkpoint>
std::vector<size_t> kept_tails(const std::vector<Checkpoint>& checks, const std::vector<size_t>& on, size_t tails) {
    std::vector<size_t> out;
    for (const size_t i : on)
        if (is_stride(checks[i])) out.push_back(i);
    std::stable_sort(out.begin(), out.end(), [&](size_t a, size_t b) { return checks[a].ids.size() > checks[b].ids.size(); });
    if constexpr (requires(const Checkpoint& c) { c.read_rows; })
        if (out.size() > 2)
            std::stable_sort(out.begin() + 1, out.end(), [&](size_t a, size_t b) { return checks[a].read_rows > checks[b].read_rows; });
    if (out.size() > tails) out.resize(tails);
    return out;
}

template <class Checkpoint>
std::vector<size_t> kept_tails(const std::vector<Checkpoint>& checks, size_t tails) {
    std::vector<size_t> every(checks.size());
    for (size_t i = 0; i < every.size(); ++i) every[i] = i;
    return kept_tails(checks, every, tails);
}

/// The stride a chain drops once it holds more than the `most` it keeps (kept_tails); checks.size() for none.
template <class Checkpoint>
size_t chain_stride_victim(const std::vector<Checkpoint>& checks, size_t most = basalt::program::conv_cache::kStrides) {
    const std::vector<size_t> kept = kept_tails(checks, checks.size());
    return kept.size() > most ? kept.back() : checks.size();
}

/// The turn ends of a chain past what a slot needs (conv_cache::kSlotCheckpoints: its root and two latest turn ends), shortest
/// first: neither the anchor nor an edge of the last picture is one.
template <class Checkpoint>
std::vector<size_t> spare_turns(const std::vector<Checkpoint>& ch) {
    std::vector<size_t> turns, out;
    for (size_t i = 0; i < ch.size(); ++i)
        if (!is_stride(ch[i])) turns.push_back(i);
    std::stable_sort(turns.begin(), turns.end(), [&](size_t a, size_t b) { return ch[a].ids.size() < ch[b].ids.size(); });
    for (size_t k = 1; k + (basalt::program::conv_cache::kSlotCheckpoints - 1) < turns.size(); ++k) {
        const Checkpoint& t = ch[turns[k]];
        const auto& pictures = ch[turns.back()].imgs;
        const bool edge = !pictures.empty() && ((t.imgs == pictures && ch[turns[k - 1]].imgs != pictures) ||
                                                (int64_t) t.ids.size() == pictures.back().start);
        if (!t.anchor && t.source != Checkpoint::kRoot && !edge) out.push_back(turns[k]);
    }
    return out;
}

/// The checkpoint the shared pool gives up first, as {chain, index}; {chains.size(), 0} when only what every chain needs is left
/// (then conv_cache::pool_victim's rule).  In this order: a stride beside a better one of its chain; a turn end past
/// the root, the anchor and the two latest of its chain (what a batch slot keeps, conv_cache::kSlotCheckpoints), the least
/// recently used first; the last stride of a chain.  Of strides the one whose read was the shortest goes first, then the least
/// recently used.  So a document's point outlasts old turns, and never takes the place of a turn a chat goes on from.
/// `strides_only`: no turn end (after a chain was copied).
/// `solo`: the solo session's chain. Before all of that (unless `strides_only`), the others' (the slots') spare turn ends go (`spare_turns`): a slot
/// holds them only in what the pool has free (conv_cache::slot_checkpoints), so they cost no other chat a checkpoint.
template <class Checkpoint>
std::pair<size_t, size_t> pool_spare_victim(const std::vector<std::vector<Checkpoint>*>& chains, bool strides_only = false,
                                            std::optional<size_t> solo = std::nullopt) {
    const std::pair<size_t, size_t> none{chains.size(), 0};
    std::pair<size_t, size_t> extra = none, turn = none, last = none, over = none;
    const auto at = [&](std::pair<size_t, size_t> v) -> const Checkpoint& { return (*chains[v.first])[v.second]; };
    const auto worse = [](const Checkpoint& a, const Checkpoint& b) {
        return a.read_rows != b.read_rows ? a.read_rows < b.read_rows : a.used < b.used;
    };
    for (size_t c = 0; c < chains.size(); ++c) {
        const std::vector<Checkpoint>& ch = *chains[c];
        size_t best = ch.size();
        for (size_t i = 0; i < ch.size(); ++i)
            if (is_stride(ch[i]) && (best == ch.size() || !worse(ch[i], ch[best]))) best = i;
        for (size_t i = 0; i < ch.size(); ++i)
            if (is_stride(ch[i]) && i != best && (extra == none || worse(ch[i], at(extra)))) extra = {c, i};
        if (best < ch.size() && (last == none || worse(ch[best], at(last)))) last = {c, best};
        std::pair<size_t, size_t>& mine = solo && c != *solo ? over : turn;
        for (const size_t i : spare_turns(ch))
            if (mine == none || ch[i].used < at(mine).used) mine = {c, i};
    }
    if (!strides_only && over != none) return over;
    // with no stride anywhere the chains keep what they always did
    if (last == none) return none;
    return extra != none ? extra : turn != none && !strides_only ? turn : last;
}

/// A parked pass would count against the next conversation's space even if it fits now.
/// Keep it only in the single-session cache with room beyond the regular checkpoints.
inline bool document_pass_room(size_t pool, int64_t regular, bool ram_tier, bool disk_tier) {
    return !ram_tier && !disk_tier && pool > (size_t) regular;
}

/// Keep one completed pass near the end of a long document. Leave a substantial suffix for a late edit,
/// and skip early boundaries where most of the document would still need reading.
inline bool document_pass(int64_t pos, int64_t end) {
    return pos >= 32768 && end - pos >= 8192 && end - pos <= 49152;
}

/// A short question or labeled request on the last line of a long first user turn. Only suggest where to save fresh state.
/// Restore still compares every token of the prefix, including the token that ends the preceding line.
template <class Bytes>
int64_t document_question(const std::vector<int32_t>& ids, int64_t turn, int64_t marker, Bytes bytes, int64_t from = 0) {
    constexpr int64_t prefix = 384, shortest = 4, longest = 64;
    if (marker < 0 || turn < prefix + shortest || turn != (int64_t) ids.size() - 1) return -1;
    bool question = false;
    for (int64_t i = turn - 1; i >= turn - longest - 1; --i) {
        const std::string_view text = bytes(ids[(size_t) i]);
        if (text.empty()) return -1;
        if (text.find('\n') != std::string_view::npos) {
            const int64_t split = i + 1;
            if (split <= from || text.back() != '\n' || turn - split < shortest) return -1;
            if (!question) {
                // A label can span tokens. Include the first byte after its space.
                constexpr size_t limit = 10;  // "Request: " plus one
                std::string lead;
                for (int64_t j = split; j < turn && lead.size() < limit; ++j)
                    lead.append(std::string_view(bytes(ids[(size_t) j])).substr(0, limit - lead.size()));
                for (std::string_view label : {"Task: ", "Query: ", "Request: "})
                    if (lead.starts_with(label) && lead.find_first_not_of(" \t\r", label.size()) == label.size())
                        question = true;
                if (!question) return -1;
            }
            const auto end = ids.begin() + turn;
            const auto user = std::find(ids.begin(), end, marker);
            if (user == end || split - (user - ids.begin()) < prefix) return -1;
            if (std::find(user + 1, end, marker) != end) return -1;
            return split;
        }
        question |= text.find('?') != std::string_view::npos;
    }
    return -1;
}

/// After restoring the system root, look for a repeated document followed by a different short question.
/// The previous tokens only locate a cut. The checkpoint comes from reading the current prompt.
inline int64_t repeated_document_boundary(const std::vector<int32_t>& previous, const std::vector<int32_t>& prompt,
                                          int64_t root, int64_t turn) {
    if (root < 256 || turn <= root || turn > (int64_t) prompt.size()) return -1;
    const int64_t limit = std::min<int64_t>(turn, previous.size());
    if (limit - root <= 256) return -1;
    const int64_t same = std::mismatch(previous.begin(), previous.begin() + limit, prompt.begin()).first - previous.begin();
    return same >= root + 256 && same < limit && turn - same <= 128 ? same : -1;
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

/// How far `prompt` goes along with a held conversation (`held`, its last turn end at `last`) in which it changes an older message:
/// the two part before that turn end, and what stands before it comes again later in the prompt. 0 otherwise: a prompt that goes
/// on from the held conversation, another one, or the same with another last message; and where they part no later than `past`.
inline int64_t edited_from(const std::vector<int32_t>& held, size_t last, const std::vector<int32_t>& prompt, int64_t past = 0) {
    constexpr size_t kAgain = 48;
    last = std::min(last, held.size());
    const size_t most = std::min(last, prompt.size());
    const auto end = held.begin() + (std::ptrdiff_t) last;
    const size_t same = (size_t) (std::mismatch(held.begin(), held.begin() + (std::ptrdiff_t) most, prompt.begin()).first - held.begin());
    if ((int64_t) same <= past || same + kAgain > last) return 0;
    return std::search(prompt.begin() + (std::ptrdiff_t) same, prompt.end(), end - (std::ptrdiff_t) kAgain, end) != prompt.end()
               ? (int64_t) same : 0;
}
inline int64_t edited_from(const std::vector<int32_t>& held, const std::vector<basalt::core::ConversationCheckpoint>& chain,
                           const std::vector<int32_t>& prompt) {
    return edited_from(held, basalt::core::conversation_last_turn(chain), prompt);
}

/// A client that shortens old messages (a coding agent clears a tool's output of some turns ago) changes the message after it in
/// its next request. No turn end lies between the two: the turns after a change are read in one go. So a read of a prompt changed
/// at `parted` (edited_from) also keeps the state there, or at the last multiple of the model's `grid` before it, and the next request
/// reads on from there. -1 where that spares less than kEditedLeast tokens: that few lie before it (from `from`, where the
/// read starts) or between it and the turn at `turn`.
constexpr int64_t kEditedLeast = 1024;
inline int64_t edited_point(int64_t parted, int64_t from, int64_t turn, int64_t grid) {
    const int64_t at = grid > 0 ? parted / grid * grid : parted;
    return parted > 0 && at - from >= kEditedLeast && turn - at >= kEditedLeast ? at : -1;
}

/// Where a text read of [at, end) also stops for a stride checkpoint: the deepest `most` multiples of `stride`,
/// ascending. Multiples of the position, not of the read's start, so a prompt resumed at one stops where its fresh read
/// does. None within half a stride of either end of the read or of the root at `root` (-1: none).
inline std::vector<int64_t> stride_stops(int64_t at, int64_t end, int64_t root, int64_t stride, size_t most) {
    std::vector<int64_t> out;
    if (stride <= 0 || stride > end) return out;
    const int64_t half = stride / 2 + stride % 2;
    for (int64_t p = (end - half) / stride * stride; p > 0 && p - at >= half && out.size() < most; p -= stride)
        if (root < 0 || std::max(p, root) - std::min(p, root) >= half) out.push_back(p);
    std::reverse(out.begin(), out.end());
    return out;
}

/// A declared system boundary remains the root even when an earlier checkpoint exists.
/// Strides (kPeriodic) are never selected as the root; untagged checkpoints keep the shortest-prefix policy.
template <class Checkpoint>
size_t checkpoint_root(const std::vector<Checkpoint>& checks) {
    size_t root = checks.size();
    bool declared = false;
    for (size_t i = 0; i < checks.size(); ++i) {
        if (is_stride(checks[i])) continue;
        bool semantic = false;
        if constexpr (requires { checks[i].source; Checkpoint::kRoot; })
            semantic = checks[i].source == Checkpoint::kRoot;
        else if constexpr (requires { checks[i].source; })
            semantic = checks[i].source == basalt::core::ConversationCheckpoint::kRoot;
        if (root == checks.size() || (semantic && !declared) ||
            (semantic == declared && (semantic ? checks[i].ids.size() > checks[root].ids.size()
                                              : checks[i].ids.size() < checks[root].ids.size()))) {
            root = i;
            declared = semantic;
        }
    }
    return root;
}

template <class Checkpoint>
size_t checkpoint_anchor(const std::vector<Checkpoint>& checks) {
    size_t anchor = checks.size();
    for (size_t i = 0; i < checks.size(); ++i)
        if (!is_stride(checks[i]) && (anchor == checks.size() || checks[i].ids.size() < checks[anchor].ids.size())) anchor = i;
    return anchor;
}

/// Moves `chain`'s strides to `to`, behind what it holds.
template <class Checkpoint>
void take_strides(std::vector<Checkpoint>& chain, std::vector<Checkpoint>& to) {
    const auto first = std::stable_partition(chain.begin(), chain.end(), [](const Checkpoint& c) { return !is_stride(c); });
    to.insert(to.end(), std::make_move_iterator(first), std::make_move_iterator(chain.end()));
    chain.erase(first, chain.end());
}

/// `from`'s checkpoints for a second holder of its conversation: the strides move there, so no more of them are held at
/// any time; the others are copied, each by `copy(checkpoint, chain)` (which may leave one out). Shortest first.
template <class Checkpoint, class Copy>
std::vector<Checkpoint> share_chain(std::vector<Checkpoint>& from, Copy copy) {
    std::vector<Checkpoint> strides, out;
    take_strides(from, strides);
    for (const Checkpoint& c : from) (void) copy(c, out);
    take_strides(strides, out);
    std::stable_sort(out.begin(), out.end(), [](const Checkpoint& a, const Checkpoint& b) { return a.ids.size() < b.ids.size(); });
    return out;
}

/// A chain without its strides while this lives.
template <class Checkpoint>
struct StridesAside {
    std::vector<Checkpoint>& chain;
    std::vector<Checkpoint> strides{};
    explicit StridesAside(std::vector<Checkpoint>& c) : chain(c) { take_strides(chain, strides); }
    StridesAside(const StridesAside&) = delete;
    StridesAside& operator=(const StridesAside&) = delete;
    ~StridesAside() { put_back(); }
    size_t bytes() const {
        size_t n = 0;
        for (const Checkpoint& c : strides) n += c.bytes();
        return n;
    }
    void put_back() {
        if (strides.empty()) return;
        take_strides(strides, chain);
        std::stable_sort(chain.begin(), chain.end(), [](const Checkpoint& a, const Checkpoint& b) { return a.ids.size() < b.ids.size(); });
    }
};

/// A slot's chain without its spare turn ends (spare_turns) while this lives: a conversation that leaves for the RAM or the
/// disk tier takes along what a slot always kept.
template <class Checkpoint>
struct TurnsAside {
    std::vector<Checkpoint>& chain;
    std::vector<Checkpoint> turns{};
    explicit TurnsAside(std::vector<Checkpoint>& c) : chain(c) {
        std::vector<size_t> spare = spare_turns(chain);
        turns.reserve(spare.size());
        std::sort(spare.rbegin(), spare.rend());
        for (const size_t i : spare) {
            turns.push_back(std::move(chain[i]));
            chain.erase(chain.begin() + (std::ptrdiff_t) i);
        }
    }
    TurnsAside(const TurnsAside&) = delete;
    TurnsAside& operator=(const TurnsAside&) = delete;
    ~TurnsAside() {   // (the chain has the room it had)
        if (turns.empty()) return;
        chain.insert(chain.end(), std::make_move_iterator(turns.begin()), std::make_move_iterator(turns.end()));
        std::stable_sort(chain.begin(), chain.end(), [](const Checkpoint& a, const Checkpoint& b) { return a.ids.size() < b.ids.size(); });
    }
};

template <class Checkpoint>
void drop_spare_turns(std::vector<Checkpoint>& chain) {
    TurnsAside<Checkpoint> aside(chain);
    aside.turns.clear();
}

/// The oldest non-root checkpoint, leaving retained media boundaries and the chain's anchor (the turn end the next user
/// turn resumes from, ConversationCheckpoint::anchor) in place while turn ends rotate, and the `tails` strides it keeps
/// (kept_tails).  With nothing else left, the oldest that is neither the root nor a stride, and last the stride worth least.
template <class Checkpoint>
size_t slot_checkpoint_victim(const std::vector<Checkpoint>& checks, int64_t media_a = -1, int64_t media_b = -1,
                              size_t tails = basalt::program::conv_cache::kStrides) {
    const size_t root = checkpoint_root(checks);
    const std::vector<size_t> kept = kept_tails(checks, tails);
    size_t oldest = checks.size(), any = checks.size();
    for (size_t i = 0; i < checks.size(); ++i) {
        if (i == root) continue;
        if (!is_stride(checks[i]) && (any == checks.size() || checks[i].ids.size() < checks[any].ids.size())) any = i;
        if ((int64_t) checks[i].ids.size() != media_a && (int64_t) checks[i].ids.size() != media_b && !checks[i].anchor &&
            std::find(kept.begin(), kept.end(), i) == kept.end() &&
            (oldest == checks.size() || checks[i].ids.size() < checks[oldest].ids.size())) oldest = i;
    }
    return oldest < checks.size() ? oldest : any < checks.size() || kept.empty() ? any : kept.back();
}

/// The places a slot's chain holds past its root and latest turn ends for the strides that slot_checkpoint_victim keeps.
template <class Checkpoint>
size_t slot_tail_places(const std::vector<Checkpoint>& checks, size_t tails) {
    return kept_tails(checks, tails).size();
}

/// The turn checkpoint at `to` becomes the chain's anchor (ConversationCheckpoint::anchor), the only one: its request did
/// not continue the conversation the chain holds token for token, so a run of exact continuations (tool calls) starts at
/// it.  A request that continues the held conversation exactly leaves the anchor where it is.
template <class Checkpoint>
void mark_turn_anchor(std::vector<Checkpoint>& checks, int64_t to) {
    for (Checkpoint& c : checks) c.anchor = (int64_t) c.ids.size() == to && c.source == Checkpoint::kTurnEnd;
}

/// The checkpoints a batch slot keeps at admission, moved out of `checks`: the conversation's shortest (the system prompt,
/// which other requests may share) and its longest ones, `slot_limit` in all (its next turn, the turn before it, where
/// the next turn resumes when a side request ran in between, and those before them), and the anchor (one more), where
/// the next user turn resumes after tool calls whose reasoning its history drops.  Includes a checkpoint whose length
/// equals `live.size()`, which is where `in_slot` admissions leave `live` when the turn checkpoint sits at `n - 1`
/// before any decode step runs.  `out` takes them shortest first, as a chain holds them (conv_cache.hpp); the others
/// stay in `checks`, in their order. Optional media boundaries share the existing pool budget, and so do the `tails`
/// strides it keeps (kept_tails), where a new chat with the same document, or a long message that changed, resumes.
/// Moved, not copied: a checkpoint is the model's whole running state, and the
/// admission waits for its copy.
template <class Checkpoint, class IdsEqual>
void select_slot_checkpoints(std::vector<Checkpoint>& checks, const std::vector<int32_t>& live, IdsEqual ids_equal,
                             std::vector<Checkpoint>& out, int64_t media_a = -1, int64_t media_b = -1,
                             size_t tails = basalt::program::conv_cache::kStrides,
                             size_t slot_limit = basalt::program::conv_cache::kSlotCheckpoints) {
    std::vector<size_t> on, strides;   // the checkpoints on live's path, the strides apart
    for (size_t i = 0; i < checks.size(); ++i) {
        const Checkpoint& c = checks[i];
        if (!c.ids.empty() && c.ids.size() <= live.size() && ids_equal(c.ids.data(), c.ids.size(), live.data()))
            (is_stride(c) ? strides : on).push_back(i);
    }
    if (on.empty() && strides.empty()) return;
    const auto shorter = [&](size_t a, size_t b) { return checks[a].ids.size() < checks[b].ids.size(); };
    std::stable_sort(on.begin(), on.end(), shorter);
    // the root and the longest ones; with an anchor past the root, one more. The strides have places of their own below, or
    // the two of a long message would push out the turn before it
    const bool anchored = !on.empty() && std::any_of(on.begin() + 1, on.end(), [&](size_t i) { return checks[i].anchor; });
    const size_t most = std::max<size_t>(slot_limit, 1) + (anchored ? 1 : 0);
    std::vector<size_t> keep;
    if (!on.empty()) {
        keep.push_back(on.front());
        const size_t root = checkpoint_root(checks);
        if (std::find(on.begin(), on.end(), root) != on.end() && root != on.front()) keep.push_back(root);
        for (auto k = on.rbegin(); k != on.rend() && keep.size() < most; ++k)
            if (std::find(keep.begin(), keep.end(), *k) == keep.end()) keep.push_back(*k);
    }
    // Optional media anchors share the existing checkpoint pool; pressure may evict them as usual.
    for (const size_t i : on)
        if (((int64_t) checks[i].ids.size() == media_a || (int64_t) checks[i].ids.size() == media_b) &&
            std::find(keep.begin(), keep.end(), i) == keep.end())
            keep.push_back(i);
    // the anchor too: the next user turn resumes from it once the tool calls past it are dropped from the history
    for (const size_t i : on)
        if (checks[i].anchor && std::find(keep.begin(), keep.end(), i) == keep.end()) keep.push_back(i);
    const std::vector<size_t> kept = kept_tails(checks, strides, tails);
    keep.insert(keep.end(), kept.begin(), kept.end());
    std::sort(keep.begin(), keep.end(), shorter);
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

/// (opt-in) a short turn of `--tail-role-token`'s role right before `turn_at` stays out of the checkpoint.
/// Two-token opener templates (`reply_role_token >= 0`) match `<turn_token><tail_role_token>`; single-token opener
/// templates (`reply_role_token < 0`) match `<tail_role_token>` within 64 tokens before `turn_at`.
inline int64_t tail_role_boundary(const std::vector<int64_t>& ids, int64_t turn_at, int64_t resume,
                                  int64_t turn_token, int64_t reply_role_token, int64_t tail_role_token) {
    if (turn_at <= 0 || tail_role_token < 0) return turn_at;
    const int64_t lim = std::min<int64_t>(turn_at, (int64_t) ids.size());
    const int64_t floor = std::max<int64_t>(0, resume);
    if (turn_token >= 0 && reply_role_token >= 0) {
        for (int64_t i = lim - 1; i > floor; --i) {
            if (ids[(size_t) i] == turn_token) {
                if (i + 1 < lim && ids[(size_t) i + 1] == tail_role_token) return i;
                break;
            }
        }
        return turn_at;
    }
    const int64_t min_single = std::max<int64_t>(floor + 1, lim - 64);
    for (int64_t i = lim - 1; i >= min_single; --i) {
        if (turn_token >= 0 && ids[(size_t) i] == turn_token) break;
        if (ids[(size_t) i] == tail_role_token) return i;
    }
    return turn_at;
}

/// The longest start of the prompt past `floor` tokens that a slot other than `own` holds with the request's
/// `adapter`: a checkpoint of a slot that decodes or keeps its conversation (the cells below a checkpoint never
/// change), or with `live_ends` an idle slot's whole conversation. `eligible(slot, ids, imgs)` checks the prompt match
/// and whether the source can be copied. The first eligible slot wins a tie.
template <class Slot, class Eligible>
auto slot_start(const std::vector<Slot>& slots, int own, uint64_t adapter, int64_t floor, bool live_ends, Eligible eligible) {
    using Checkpoint = typename std::decay_t<decltype(std::declval<const Slot&>().checks)>::value_type;
    SlotStart<Checkpoint> best;
    for (int b = 0; b < (int) slots.size(); ++b) {
        const Slot& sl = slots[(size_t) b];
        if (b == own || (!sl.active && !sl.cached) || sl.adapter != adapter) continue;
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
    const size_t declared = checkpoint_root(checks);
    for (size_t i = 0; i < checks.size(); ++i) {
        const Checkpoint& c = checks[i];
        if (&c == from || is_stride(c) || c.ids.empty() || c.ids.size() >= resumed.size()) continue;
        if (!ids_equal(c.ids.data(), c.ids.size(), resumed.data())) continue;
        if (c.imgs != imgs_below(resumed_imgs, (int64_t) c.ids.size())) continue;
        if (i == declared) return i;
        if (root == checks.size() || c.ids.size() < checks[root].ids.size()) root = i;
    }
    return root;
}

}  // namespace basalt::program::serve
