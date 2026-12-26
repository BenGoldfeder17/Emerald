// src/models/mistral5/kv_ensure_test.cpp - host tests for Mistral 5 elastic KV growth recovery steps.
#include "models/mistral5/kv_ensure.hpp"

#include <cstdio>

using namespace basalt::models::mistral5;

namespace {
int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

constexpr uint64_t kMiB = 1ull << 20;

// A card on numbers for kv_ensure: expert homes with grown slots beside them, or copies that can be lent, and a reply whose cells
// grow `step` bytes at a time. `idle`: the bytes of an idle conversation, which leaves the card when a growth is refused, as the
// server has it.
struct Card {
    uint64_t free = 0, floor = 1024 * kMiB, prompt = 3673 * kMiB, grown = 2048 * kMiB, idle = 0, step = 2 * kMiB;
    uint64_t lendable = 0;       // a copies-only tier's arena (0: homes)
    uint64_t lent = 0;
    bool open = true;            // the grown slots
    uint64_t row = 0;            // != 0: they close row by row
    bool in_read = false;        // inside another session's read
    int closed = 0, yielded = 0, taken_back = 0, parked = 0;
    bool took_reserve = false, parked_after_reserve = false;

    uint64_t free_floor() const { return floor; }
    uint64_t prompt_room() const { return prompt; }
    bool aside() const { return in_read; }
    uint64_t aside_floor() const { return floor / 2; }
    uint64_t copies() const { return 0; }
    bool in_part() const { return row > 0; }
    uint64_t beside() const { return row > 0 ? grown : 0; }
    bool yield() {
        if (grown == 0) return false;
        for (; free < step + floor && grown > 0; ++yielded) grown -= row, free += row;
        return true;
    }
    bool frozen() const { return false; }
    bool has_homes() const { return lendable == 0; }
    bool partial_lend() const { return lendable > 0; }
    bool back(uint64_t keep_free) {
        if (free < step + keep_free) return false;
        if (!in_read && prompt > 0 && keep_free + beside() < floor + prompt) took_reserve = true;
        free -= step;
        return true;
    }
    KvShortage shortage() const { return {false, false, idle > 0}; }
    bool release_copies() { return false; }
    bool close_prompt() { return true; }
    void shrink() {
        if (open) free += grown, open = false, ++closed;
        if (row) grown = 0;
    }
    bool lend(uint64_t beside) {
        const uint64_t most = lendable - lent, want = step + beside < most ? step + beside : most;
        lent += want, free += want;
        return want > 0;
    }
    void lend_all(bool) { free += lendable - lent, lent = lendable; }
    bool settle() { return true; }
    bool restore() {
        ++taken_back;
        const uint64_t room = free > floor ? free - floor : 0, back = lent < room ? lent : room;
        free -= back, lent -= back;
        return true;
    }

    // SessionRuntime::pool_back: refused, the idle conversation leaves, and the growth is asked again
    bool grow() {
        const KvEnsured r = kv_ensure(*this);
        if (r == KvEnsured::Backed) return true;
        if (r != KvEnsured::CardShort || idle == 0 || in_read) return false;
        free += idle, idle = 0, ++parked;
        parked_after_reserve = parked_after_reserve || took_reserve;
        return kv_ensure(*this) == KvEnsured::Backed;
    }
};
}  // namespace

int main() {
    // A release can resolve a shortage on only one rank. Either rank staying short rules out the pair.
    CHECK(kv_pair_fits_after(-1, -1) == -1);
    CHECK(kv_pair_fits_after(1, -1) == 1);
    CHECK(kv_pair_fits_after(-1, 1) == 1);
    CHECK(kv_pair_fits_after(1, 1) == 1);
    for (int other = -1; other <= 1; ++other) {
        CHECK(kv_pair_fits_after(0, other) == 0);
        CHECK(kv_pair_fits_after(other, 0) == 0);
    }

    constexpr uint64_t kFloor = 1024ull << 20;
    constexpr uint64_t kPrompt = 4937ull << 20;

    // A small KV extension must not evict and refill a whole decode allocation
    // when the next prompt can recover all the room it needs from the copies.
    {
        KvEnsureState st;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st, kPrompt / 2) == kFloor + kPrompt / 2);
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st, kPrompt) == kFloor);
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st, kPrompt + 1) == kFloor);
        CHECK(kv_ensure_keep_free(kFloor, 0, st, kPrompt) == kFloor);
        st.keep_prompt = false;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st, 1) == kFloor);
    }

    // Homes on card with no borrowable copies left: try shrink once to keep prompt_room, then drop prompt_room down to
    // free_floor() instead of refusing, and refuse only if free_floor() itself cannot be met.
    {
        KvEnsureState st;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st) == kFloor + kPrompt);
        CHECK(kv_ensure_next_step(st, false, true, false, kPrompt) == KvEnsureStep::Shrink);
        st.attempt = 1;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st) == kFloor + kPrompt);
        CHECK(kv_ensure_next_step(st, false, true, false, kPrompt) == KvEnsureStep::DropPromptRoom);
        st.keep_prompt = false;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st) == kFloor);
        CHECK(kv_ensure_next_step(st, false, true, false, kPrompt) == KvEnsureStep::Refuse);
    }

    // Frozen tier with homes on card: skip tier mutations, still drop prompt_room before refusing.
    {
        KvEnsureState st;
        CHECK(kv_ensure_next_step(st, true, true, false, kPrompt) == KvEnsureStep::DropPromptRoom);
        st.keep_prompt = false;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st) == kFloor);
        CHECK(kv_ensure_next_step(st, true, true, false, kPrompt) == KvEnsureStep::Refuse);
    }

    // Open prompt initially consumed the full prompt reserve (prompt_room == 0), then prompt_end() during Shrink freed
    // its buffers so prompt_room becomes non-zero on attempt 1: still drops prompt_room if needed.
    {
        KvEnsureState st;
        CHECK(kv_ensure_keep_free(kFloor, 0, st) == kFloor);
        CHECK(kv_ensure_next_step(st, false, true, false, 0) == KvEnsureStep::Shrink);
        st.attempt = 1;
        CHECK(kv_ensure_keep_free(kFloor, kPrompt, st) == kFloor + kPrompt);
        CHECK(kv_ensure_next_step(st, false, true, false, kPrompt) == KvEnsureStep::DropPromptRoom);
    }

    // Copies-only tier (has_homes == false, prompt_room == 0): Shrink -> PartialLend -> LendAll -> Refuse.
    {
        KvEnsureState st;
        CHECK(kv_ensure_next_step(st, false, false, true, 0) == KvEnsureStep::Shrink);
        st.attempt = 1;
        CHECK(kv_ensure_next_step(st, false, false, true, 0) == KvEnsureStep::PartialLend);
        st.attempt = 2;
        CHECK(kv_ensure_next_step(st, false, false, true, 0) == KvEnsureStep::LendAll);
        st.attempt = 3;
        CHECK(kv_ensure_next_step(st, false, false, true, 0) == KvEnsureStep::Refuse);
    }

    // Copies-only tier without partial lend: Shrink -> LendAll -> Refuse.
    {
        KvEnsureState st;
        CHECK(kv_ensure_next_step(st, false, false, false, 0) == KvEnsureStep::Shrink);
        st.attempt = 1;
        CHECK(kv_ensure_next_step(st, false, false, false, 0) == KvEnsureStep::LendAll);
        st.attempt = 3;
        CHECK(kv_ensure_next_step(st, false, false, false, 0) == KvEnsureStep::Refuse);
    }

    // Frozen copies-only tier with no prompt reserve: refuses immediately.
    {
        KvEnsureState st;
        CHECK(kv_ensure_next_step(st, true, false, true, 0) == KvEnsureStep::Refuse);
    }

    // Other sessions hold cells: refused with the reserve whole, frozen or not.
    {
        KvEnsureState st;
        CHECK(kv_ensure_next_step(st, false, true, false, kPrompt, true) == KvEnsureStep::Shrink);
        st.attempt = 1;
        CHECK(kv_ensure_next_step(st, false, true, false, kPrompt, true) == KvEnsureStep::Refuse);
        CHECK(kv_ensure_next_step(st, true, true, false, kPrompt, true) == KvEnsureStep::Refuse);
    }

    // ... unless none of them is idle and the server asks for a running reply once more: the reserve then, but not half of the VRAM
    // reserve, which stays the lone conversation's.
    {
        KvEnsureState st;
        st.attempt = 1;
        CHECK(kv_ensure_next_step(st, false, true, false, kPrompt, true, false, true) == KvEnsureStep::DropPromptRoom);
        CHECK(kv_ensure_next_step(st, true, true, false, kPrompt, true, false, true) == KvEnsureStep::DropPromptRoom);
        st.yields = 2;
        CHECK(kv_ensure_next_step(st, false, true, false, kPrompt, true, true, true) == KvEnsureStep::DropPromptRoom);
        st.keep_prompt = false;
        CHECK(kv_ensure_next_step(st, false, true, false, kPrompt, true, true, true) == KvEnsureStep::Refuse);
        CHECK(kv_ensure_next_step(st, false, true, false, kPrompt, false, true, true) == KvEnsureStep::HalfReserve);
    }

    // Lent copies come back after the growth, closed slots do not.
    {
        KvEnsureState st;
        st.attempt = 1;
        CHECK(!st.needs_restore());
        st.lent = true;
        CHECK(st.needs_restore());
    }

    // A reply that grows by 1 GiB in 2 MiB steps, 200 MiB above the reserves at the start: the grown slots close once.
    {
        Card c;
        c.free = c.floor + c.prompt + 200 * kMiB;
        for (int i = 0; i < 512; ++i) CHECK(c.grow());
        CHECK(c.closed == 1);
        CHECK(!c.open);
        CHECK(c.taken_back == 0);
        CHECK(!c.took_reserve);
    }

    // The same reply beside an idle conversation, until the room the slots left is gone: the idle one leaves before the prompt's
    // reserve is touched, and the reserve is there for the last conversation, down to the floor.
    {
        Card c;
        c.free = c.floor + c.prompt + 200 * kMiB;
        c.idle = 600 * kMiB;
        const uint64_t before_reserve = (200 + 2048 + 600) / 2;
        for (uint64_t i = 0; i < before_reserve; ++i) CHECK(c.grow());
        CHECK(c.parked == 1);
        CHECK(!c.took_reserve);
        for (uint64_t i = 0; i < 3672 / 2; ++i) CHECK(c.grow());
        CHECK(c.took_reserve);
        CHECK(!c.parked_after_reserve);
        CHECK(c.closed == 1);
        CHECK(!c.grow());   // 1 MiB above the floor
        CHECK(c.free >= c.floor);
    }

    // Slots that close row by row and hold the prompt's room: the reply takes one row after the other and none more than it needs. The
    // idle conversation leaves before the reserve is touched; then the last slots and the free memory go to the reply.
    {
        Card c;
        c.row = 88 * kMiB;
        c.grown = 45 * c.row;   // 3,960 MiB, the reserve is 3,673
        c.free = c.floor + 64 * kMiB;
        c.idle = 600 * kMiB;
        const uint64_t total = c.free - c.floor + c.grown;
        for (int i = 0; i < 100; ++i) CHECK(c.grow());
        CHECK(c.closed == 0 && c.yielded == 2);
        for (uint64_t i = 100; i < (total - c.prompt) / c.step; ++i) CHECK(c.grow());
        CHECK(c.closed == 0 && c.parked == 0 && !c.took_reserve);
        CHECK(c.free < c.floor + 2 * c.row);
        for (int i = 0; i < 300; ++i) CHECK(c.grow());
        CHECK(c.parked == 1 && !c.took_reserve);
        while (c.free >= c.floor + c.step || c.grown > 0) CHECK(c.grow());
        CHECK(c.took_reserve && !c.parked_after_reserve);
        CHECK(c.grown == 0 && c.free >= c.floor);
        while (c.grow()) {}   // the only conversation left: down to half the reserve
        CHECK(c.free >= c.floor / 2 && c.free < c.floor / 2 + c.step);
        CHECK(c.taken_back == 0);
    }

    // A read closed every row and another program took the room: the next request's cells still find some, beside another conversation on the
    // card only once that one has left.
    {
        Card c;
        c.row = 88 * kMiB;
        c.grown = 0;
        c.free = 992 * kMiB;
        c.step = 140 * kMiB;
        CHECK(c.grow());
        Card d = c;
        d.free = 600 * kMiB;
        d.idle = 60 * kMiB;
        CHECK(kv_ensure(d) == KvEnsured::CardShort);
        CHECK(d.grow() && d.parked == 1);
        c.row = 0;   // slots that close as a whole: refused as before
        c.open = false;
        c.free = 992 * kMiB;
        CHECK(!c.grow());
    }

    // Two running replies beside another program that holds 2 GB (the log of 24 December: 1,985 MiB free, 2 MiB asked for, refused
    // because 1,024 + 3,829 MiB less 2,241 MiB of slots beside the homes were to stay free). Asked once more the reply gets its cells:
    // the free memory first, then the slots, down to the VRAM reserve and no further.
    {
        Card c;
        c.prompt = 3829 * kMiB;
        c.row = 83 * kMiB;
        c.grown = 27 * c.row;
        c.free = 1985 * kMiB;
        c.idle = 600 * kMiB;   // the other reply's cells, which nobody can move out
        CHECK(kv_ensure(c) == KvEnsured::CardShort);
        CHECK(kv_ensure(c, true) == KvEnsured::Backed);
        CHECK(c.closed == 0);
        const uint64_t total = c.free + c.grown;
        int grown = 0;
        while (kv_ensure(c, true) == KvEnsured::Backed) ++grown;
        CHECK(c.free >= c.floor && c.free < c.floor + c.step && c.grown == 0);
        CHECK((uint64_t) grown == (total - c.floor) / c.step);
    }

    // Inside another session's read: down to the lower floor, and then refused with nothing closed or lent.
    {
        Card c;
        c.in_read = true;
        c.free = c.floor / 2 + 4 * kMiB;
        CHECK(c.grow());
        CHECK(c.grow());
        CHECK(kv_ensure(c) == KvEnsured::CardShort);
        CHECK(kv_ensure(c, true) == KvEnsured::CardShort);
        CHECK(c.open && c.lent == 0);
    }

    // Copies alone: a growth borrows from them, and what it leaves goes back.
    {
        Card c;
        c.prompt = 0;
        c.lendable = 1024 * kMiB;
        c.free = c.floor;
        c.open = false;
        for (int i = 0; i < 512; ++i) CHECK(c.grow());
        CHECK(c.taken_back == 512);
        CHECK(c.lent == 1024 * kMiB);
        CHECK(!c.grow());
        CHECK(c.free == c.floor);
    }

    if (g_fail == 0) std::printf("mistral5_kv_ensure_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
