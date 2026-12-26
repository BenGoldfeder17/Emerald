// src/models/mistral5/kv_ensure.hpp - recovery step selection when elastic KV backing hits a VRAM floor.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

/// Combine two populated pools' kv_pool_fits_after results. A pool already fitting (-1) needs no release.
constexpr int kv_pair_fits_after(int a, int b) {
    if (a == 0 || b == 0) return 0;
    return a == 1 || b == 1 ? 1 : -1;
}

enum class KvEnsureStep {
    Yield,
    Shrink,
    PartialLend,
    LendAll,
    DropPromptRoom,
    HalfReserve,
    Refuse,
};

struct KvEnsureState {
    int attempt = 0;
    int yields = 0;
    bool keep_prompt = true;
    bool lent = false;
    bool half = false;   ///< the cells may take half of the VRAM reserve

    /// Whether the tier takes its slots back once the growth is over. Lent copies, yes. Grown slots that were closed stay closed:
    /// the cells grow a step at a time, and slots opened again behind one step would have to close, 2 GiB of experts copied, for the
    /// next. They open where a prompt ends or caches left room for them (PromptPath::end, Session::kv_room_take).
    bool needs_restore() const { return lent; }
};

/// Prompt staging gives up the temporary copies before allocating. Count that space
/// toward the soft prompt reserve, never toward the card's free-memory floor.
inline uint64_t kv_ensure_keep_free(uint64_t free_floor, uint64_t prompt_room, const KvEnsureState& st,
                                    uint64_t copies = 0) {
    return free_floor + (st.keep_prompt && prompt_room > copies ? prompt_room - copies : 0);
}

/// Next recovery step after KV backing failed for device room (not a full KV pool, and the KV pool is usable).
/// Preserves the soft prompt reserve while borrowable copies can still be shrunk or lent, then drops it down to
/// `free_floor` rather than refusing the conversation (PromptPath::begin degrades to narrower chunks or decode windows).
/// `in_part`: the slots beside the homes close row by row (core::ExpertTier::elastic). They stand in the prompt's room, so what they
/// hold counts toward the reserve and closing them never adds to it: as many close as the cells need, all of them only after the
/// reserve is given up. With none left, because a read closed them and another program took the room before they could open again, the
/// only conversation on the card goes down to half the VRAM reserve, the floor of a window inside another session's read.
/// `others`: other sessions hold cells of the pool. Then the growth is refused with the reserve whole: the server moves idle
/// conversations out of VRAM and asks again, and the last conversation left takes the reserve. `last`: none is left to move, the others
/// run or read (ModelSession::kv_back_last): a running reply takes the reserve then too, rather than wait for one of them to end. Half
/// of the VRAM reserve stays the lone conversation's.
inline KvEnsureStep kv_ensure_next_step(const KvEnsureState& st, bool frozen, bool has_homes, bool can_partial_lend,
                                        uint64_t prompt_room, bool others = false, bool in_part = false,
                                        bool last = false) {
    if (!frozen && in_part) {
        if (st.yields < 2) return KvEnsureStep::Yield;
        if (st.attempt == 0 && (!st.keep_prompt || prompt_room == 0)) return KvEnsureStep::Shrink;
    } else if (!frozen) {
        if (st.attempt == 0) return KvEnsureStep::Shrink;
        if (!has_homes) {
            if (st.attempt == 1 && can_partial_lend) return KvEnsureStep::PartialLend;
            if (st.attempt <= 2) return KvEnsureStep::LendAll;
        }
    }
    if (st.keep_prompt && prompt_room > 0 && (!others || last)) return KvEnsureStep::DropPromptRoom;
    if (!frozen && in_part && !others && !st.half) return KvEnsureStep::HalfReserve;
    return KvEnsureStep::Refuse;
}

/// Why backing the cells failed: the pool's budget is used up, a cache no longer maps at all, or else the card is short of room;
/// and whether other sessions hold cells of the pool.
struct KvShortage {
    bool pool = false, broken = false, others = false;
};

enum class KvEnsured { Backed, PoolShort, Broken, CardShort, Failed };

/// Backs a session's cells, step after step until they map or nothing is left to try (Session::ensure). `Card` is the card the
/// session runs on, or a test's: back(keep_free), shortage(), what the steps ask (aside, aside_floor, free_floor, prompt_room,
/// copies, in_part and what the slots that close so hold (beside), frozen, has_homes, partial_lend) and what they do
/// (release_copies, close_prompt, yield, shrink, lend, lend_all, settle, and restore, which takes lent copies back and opens no
/// grown slot). `last`: kv_ensure_next_step's.
template <class Card>
KvEnsured kv_ensure(Card& card, bool last = false) {
    KvEnsureState st;
    const auto end = [&](KvEnsured e) { return st.needs_restore() && !card.restore() ? KvEnsured::Failed : e; };
    for (;;) {
        const uint64_t prompt_room = card.prompt_room();   // read again each attempt: ending the prompt frees its buffers
        // inside another session's read a window needs a page or two while the read's buffers fill the card: the floor there is
        // lower, and nothing may be lent for more
        const bool aside = card.aside();
        if (card.back(aside || st.half ? card.aside_floor() : kv_ensure_keep_free(card.free_floor(), prompt_room, st, card.copies() + card.beside())))
            return end(KvEnsured::Backed);
        const KvShortage why = card.shortage();
        if (why.pool || why.broken) return end(why.pool ? KvEnsured::PoolShort : KvEnsured::Broken);
        // Return the optional decode allocation before disturbing the tier or the prompt reserve.
        if (!aside && card.copies() > 0) {
            if (!card.release_copies()) return KvEnsured::Failed;
            continue;
        }
        const KvEnsureStep step = aside ? KvEnsureStep::Refuse
                                        : kv_ensure_next_step(st, card.frozen(), card.has_homes(), card.partial_lend(), prompt_room, why.others, card.in_part(),
                                                              last);
        if (step == KvEnsureStep::Refuse) return end(KvEnsured::CardShort);
        if (step == KvEnsureStep::DropPromptRoom) {
            st.keep_prompt = false;
            st.yields = 0;
            continue;
        }
        if (step == KvEnsureStep::HalfReserve) {
            st.half = true;
            continue;
        }
        if (!card.close_prompt()) return KvEnsured::Failed;
        if (step == KvEnsureStep::Yield) {
            ++st.yields;
            if (!card.yield()) st.yields = 2;   // none is open
        } else if (step == KvEnsureStep::Shrink) {
            card.shrink();
            st.attempt = 1;
        } else if (step == KvEnsureStep::PartialLend && card.lend(st.keep_prompt ? prompt_room : 0)) {
            st.lent = true;
            st.attempt = 2;
        } else {
            card.lend_all(st.lent);
            st.lent = true;
            st.attempt = 3;
        }
        if (!card.settle()) return KvEnsured::Failed;
    }
}

}  // namespace basalt::models::mistral5
