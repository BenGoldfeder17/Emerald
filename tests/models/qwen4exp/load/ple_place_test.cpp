// tests/models/qwen4exp/load/ple_place_test.cpp - where --ple-io auto puts the n-gram table (host only)
#include "models/qwen4exp/load/ple_place.hpp"

#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using basalt::models::qwen4exp::generate::ple_auto_place;
    using basalt::models::qwen4exp::generate::PlePlace;
    constexpr uint64_t GiB = 1ull << 30, MiB = 1ull << 20;
    const uint64_t table = 10700 * MiB, keep = 800 * MiB;

    // The 64 GB laptop with the shipped start (four conversations of 262,144 tokens, int8 K/V): 15 GiB free before the
    // table, the conversations can take 13 GiB, and 5 GiB of RAM is free above the guard.
    {
        const PlePlace p = ple_auto_place(15 * GiB, table, keep, 13 * GiB, 5 * GiB, true);
        check(p.fits && !p.vram, "conversations that would push more experts out than RAM holds: the table stays on the SSD");
        check(p.room == 15 * GiB - table - keep, "the room is what the table and the kept bytes leave");
        check(p.spill == 13 * GiB - p.room, "the spill is what the conversations take past the room");
    }
    // The same card with four conversations of 65,536 tokens: they fit beside the table.
    {
        const PlePlace p = ple_auto_place(15 * GiB, table, keep, 3 * GiB, 5 * GiB, true);
        check(p.fits && p.vram && p.spill == 0, "conversations that fit beside the table: GPU memory");
    }
    // In between: some experts would leave the card, and RAM holds them above its guard.
    {
        const PlePlace p = ple_auto_place(15 * GiB, table, keep, 7 * GiB, 5 * GiB, true);
        check(p.fits && p.vram && p.spill > 0 && p.spill <= 5 * GiB, "a spill RAM holds above its guard: GPU memory");
        const PlePlace q = ple_auto_place(15 * GiB, table, keep, 7 * GiB, 2 * GiB, true);
        check(q.fits && !q.vram, "the same spill with less RAM free: the SSD");
        const PlePlace e = ple_auto_place(15 * GiB, table, keep, 7 * GiB, q.spill, true);
        check(e.vram, "a spill of exactly the spare RAM still fits");
    }
    // A 128 GB machine: everything fits.
    check(ple_auto_place(42 * GiB, table, keep, 13 * GiB, 60 * GiB, true).vram, "a card with room for both: GPU memory");
    // No RAM guard: no request is stopped for RAM, and the table keeps the place it had.
    check(ple_auto_place(15 * GiB, table, keep, 13 * GiB, 0, false).vram, "without a RAM guard the table goes to GPU memory as before");
    // A K/V that is not elastic has its room already: nothing more to take.
    check(ple_auto_place(15 * GiB, table, keep, 0, 0, true).vram, "no elastic K/V: GPU memory");
    // The table does not fit at all: not this rule's answer.
    {
        const PlePlace p = ple_auto_place(11 * GiB, table, keep, 0, 60 * GiB, true);
        check(!p.fits && !p.vram, "a table that does not fit beside the kept bytes is not placed");
        check(!ple_auto_place(8 * GiB, table, keep, 0, 60 * GiB, true).fits, "nor one larger than the free memory");
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
