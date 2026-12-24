// tests/models/qwen4exp/load/window_rows_test.cpp - auto-sized batch window row bounds (full-resident vs partial-resident)
#include "models/qwen4exp/load/window_rows.hpp"
#include "basalt/models/qwen4exp/decode/series.hpp"

#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using basalt::models::qwen4exp::generate::auto_window_rows;
    namespace series = basalt::models::qwen4exp::series;
    check(series::rows(0, 8) == 0 && series::rows(15, 8) == 0, "no extra graph without another whole tile");
    check(series::rows(16, 8) == 16 && series::rows(25, 8) == 24 && series::rows(32, 8) == 32 && series::rows(100, 8) == 64,
          "a lone series takes whole tiles within both the expert tail and the solo bound");
    check(series::rows(32, 32) == 0 && series::rows(32, 64) == 0, "none where the solo windows hold the tail's rows already");
    check(!series::ready(0, 9000, 9000), "a shared round resets the solo warmup even with many accepted drafts");
    check(!series::ready(63, 400, 400) && !series::ready(64, 1, 1) && !series::ready(64, 400, 359) &&
          series::ready(64, 400, 360), "only sustained high acceptance enables a series");
    check(!series::cache_ready(50, 401, 8) && series::cache_ready(51, 401, 8),
          "the adaptive tier gets enough rounds to cover the last partial swap group");
    check(series::cache_ready(0, 0, 8) && series::cache_ready(0, 401, 0),
          "resident and pinned tiers need no placement warmup");
    check(!series::cache_ready(0, 8, 8) && series::cache_ready(1, 8, 8),
          "a cold tier must have ranked even a single full swap group");
    for (int kept = 1; kept <= 32; ++kept) {
        const int prefix = series::prefix(kept - 1, 8);
        check(prefix % 8 == 0 && kept - prefix >= 1 && kept - prefix <= 8,
              "the final MTP chunk holds the anchor after any partial acceptance");
    }
    constexpr int64_t GiB = 1ll << 30;
    constexpr int64_t MiB = 1ll << 20;
    const auto wb = [](int rows) -> int64_t {
        return (int64_t) std::max(0, rows - basalt::kernels::kSegMaxT) * (6ll << 20);   // a segment is the free base
    };
    // at the default width a slot's segment is 8 rows: the batch cases at that width are priced as before the wide windows
    const auto wb8 = [](int rows) -> int64_t {
        return (int64_t) std::max(0, rows - basalt::kernels::kGlueMaxT) * (6ll << 20);
    };

    // Solo: never expands past solo spec rows
    check(auto_window_rows(0, 8, 8, false, false, 11 * GiB, 18 * GiB, wb) == 8, "solo (batch=0) stays at spec");
    check(auto_window_rows(1, 8, 8, false, false, 11 * GiB, 18 * GiB, wb) == 8, "solo (batch=1) stays at spec");
    // A wide solo --spec keeps its rows only while every expert stays resident beside the wider arena
    check(auto_window_rows(0, 32, 8, false, false, 11 * GiB, 18 * GiB, wb) == 8,
          "solo wide spec falls back to the fused ceilings' width when experts spill");
    check(auto_window_rows(1, 32, 8, false, false, 11 * GiB, 18 * GiB, wb) == 8,
          "single-slot wide spec falls back to the fused ceilings' width when experts spill");
    check(auto_window_rows(0, 32, 8, false, false, 25 * GiB, 19 * GiB, wb) == 32, "full-resident card keeps the wide spec");
    check(auto_window_rows(0, 32, 8, false, false, 19 * GiB + 20 * MiB, 19 * GiB, wb) == 16,
          "wide solo spec steps down to the widest rows that keep every expert resident");
    check(auto_window_rows(0, 32, 8, false, false, 19 * GiB + 50 * MiB, 19 * GiB, wb) == 24,
          "wide solo spec steps by the glue tile's rows (24 between 32 and 16)");
    check(auto_window_rows(0, 32, 8, false, false, 11 * GiB, 18 * GiB, wb, 8 * GiB) == 32,
          "a peer's expert tier counts as resident room for the wide solo spec");
    check(auto_window_rows(0, 32, 8, false, false, 11 * GiB, 18 * GiB, wb, 7 * GiB) == 16,
          "a peer's expert tier shrinks the solo wide spec only as far as every expert still fits");
    check(auto_window_rows(1, 32, 8, false, true, 11 * GiB, 18 * GiB, wb) == 32,
          "a layer split keeps the wide solo spec (its per-stage cache is budgeted separately)");
    // The widest solo window (64 rows, --spec above 32) on the same terms
    check(auto_window_rows(0, 64, 8, false, false, 25 * GiB, 19 * GiB, wb) == 64, "full-resident card keeps the 64-row spec");
    check(auto_window_rows(1, 64, 8, false, false, 25 * GiB, 19 * GiB, wb) == 64, "single-slot 64-row spec keeps its rows too");
    check(auto_window_rows(0, 64, 8, false, false, 19 * GiB + 200 * MiB, 19 * GiB, wb) == 48,
          "the 64-row spec steps down by the glue tile's rows to the widest that keeps every expert resident");
    check(auto_window_rows(0, 64, 8, false, false, 19 * GiB + 100 * MiB, 19 * GiB, wb) == 32,
          "the 64-row spec can land on the 32-row window");
    check(auto_window_rows(0, 64, 8, false, false, 11 * GiB, 18 * GiB, wb) == 8,
          "the 64-row spec falls back to the fused ceilings' width when experts spill");
    check(auto_window_rows(0, 35, 8, false, false, 25 * GiB, 19 * GiB, wb) == 35, "a width between 32 and 64 is kept as asked");
    check(auto_window_rows(0, 35, 8, false, false, 19 * GiB + 100 * MiB, 19 * GiB, wb) == 32,
          "and steps down from the tile below it");

    // Full-resident card: takes full want when it fits
    check(auto_window_rows(32, 8, 8, true, false, 25 * GiB, 19 * GiB, wb8) == 256,
          "full-resident card takes 256 rows");
    // Borderline full-resident card: never displaces experts to grow past min_floor
    check(auto_window_rows(4, 8, 8, true, false, 19 * GiB + 20 * MiB, 19 * GiB, wb8) == 8,
          "borderline full-resident keeps min_floor (8) so every expert stays in VRAM");
    check(auto_window_rows(4, 8, 8, true, false, 19 * GiB + 60 * MiB, 19 * GiB, wb8) == 16,
          "full-resident steps up to widest multiple fitting every expert (16)");

    // A wider --spec in a batch: the segmented kernels' 16 rows a slot, stepping down by a segment
    check(auto_window_rows(4, 32, 8, true, false, 25 * GiB, 19 * GiB, wb) == 64,
          "four slots at a wide spec take 16 rows a slot");
    check(auto_window_rows(4, 12, 8, true, false, 25 * GiB, 19 * GiB, wb) == 64,
          "four slots at spec 12 take 16 rows a slot too");
    check(auto_window_rows(4, 32, 8, true, false, 19 * GiB + 200 * MiB, 19 * GiB, wb) == 48,
          "a wide spec in a batch steps down by a segment while every expert stays resident");
    check(auto_window_rows(4, 8, 8, true, false, 25 * GiB, 19 * GiB, wb8) == 32,
          "four slots at the default width keep 8 rows a slot on a full-resident card");
    check(auto_window_rows(4, 64, 8, true, false, 25 * GiB, 19 * GiB, wb) == 64,
          "four slots at the 64-row spec take 16 rows a slot: the same 64 rows a request alone fills");
    check(auto_window_rows(2, 64, 8, true, false, 25 * GiB, 19 * GiB, wb) == 64,
          "two slots at the 64-row spec keep 64 rows, the lone request's window");
    check(auto_window_rows(2, 64, 8, true, false, 19 * GiB + 200 * MiB, 19 * GiB, wb) == 64,
          "a batch never goes below the spec's own rows");

    // Partial-resident single card (k=8): uses device-planned tail cap for 2..8 slots
    const int cap8 = std::min(basalt::kernels::kVerifyDmMaxRows, (int) (basalt::kernels::kDmCap / 8));
    check(auto_window_rows(2, 8, 8, true, false, 11 * GiB, 18 * GiB, wb8) == std::min(16, cap8),
          "partial-resident 2 slots (k=8) unlocks 16 rows");
    check(auto_window_rows(3, 8, 8, true, false, 11 * GiB, 18 * GiB, wb8) == std::min(24, cap8),
          "partial-resident 3 slots (k=8) unlocks dm_cap");
    check(auto_window_rows(4, 8, 8, true, false, 11 * GiB, 18 * GiB, wb8) == std::min(32, cap8),
          "partial-resident 4 slots (k=8) unlocks dm_cap");
    check(auto_window_rows(8, 8, 8, true, false, 11 * GiB, 18 * GiB, wb8) == cap8,
          "partial-resident 8 slots (k=8) unlocks dm_cap");
    check(auto_window_rows(64, 8, 8, true, false, 11 * GiB, 18 * GiB, wb8) == 64,
          "partial-resident 64 slots keeps host floor 64");

    // Partial-resident single card (k=10, Flash-Next)
    const int cap10 = std::min(basalt::kernels::kVerifyDmMaxRows, (int) (basalt::kernels::kDmCap / 10));
    check(auto_window_rows(8, 8, 10, true, false, 20 * GiB, 74 * GiB, wb8) == cap10,
          "partial-resident 8 slots (k=10) unlocks kDmCap/10");

    // Layer split stays at min_floor
    check(auto_window_rows(4, 8, 8, true, true, 11 * GiB, 18 * GiB, wb8) == 8, "layer split stays at min_floor");

    // Drafting off or short spec: never allocates rows beyond slots * spec
    check(auto_window_rows(4, 0, 8, true, false, 11 * GiB, 18 * GiB, wb8) == 4, "spec=0 keeps 1 row/slot");
    check(auto_window_rows(4, 1, 8, true, false, 11 * GiB, 18 * GiB, wb8) == 4, "spec=1 keeps 1 row/slot");
    check(auto_window_rows(3, 4, 8, true, false, 11 * GiB, 18 * GiB, wb8) == 12, "3 slots x spec=4 caps at 12 rows");

    // Tight VRAM guard: counts extra arena bytes against remaining expert-cache VRAM at min_floor
    check(auto_window_rows(4, 8, 8, true, false, 500 * MiB, 18 * GiB, wb8) == 8,
          "tiny available VRAM stays at min_floor");
    const auto wb_full = [](int rows) -> int64_t {
        return 100 * MiB + (int64_t) std::max(0, rows - basalt::kernels::kGlueMaxT) * (6ll << 20);   // the step is one segment (8 rows at this width)
    };
    check(auto_window_rows(4, 8, 8, true, false, 800 * MiB, 18 * GiB, wb_full) == 8,
          "non-zero base arena subtracted before applying tiny-VRAM budget");
    check(auto_window_rows(4, 8, 8, true, false, 1024 * MiB, 18 * GiB, wb_full) == 16,
          "partial-resident steps down to highest affordable row count");

    // Per-window packing cap (Session::batch_rows) and the partial-resident round budget (Session::round_rows)
    using basalt::models::qwen4exp::generate::round_draft_rows;
    using basalt::models::qwen4exp::generate::window_pack_rows;
    using basalt::kernels::kVerifyHostMaxT;
    using basalt::kernels::kVerifyHostPlanRows;
    using basalt::kernels::kVerifyMaxT;
    // Every expert resident: the whole window, whatever the tail holds
    check(window_pack_rows(true, 32, 256) == 256, "all-resident packs the whole 256-row window");
    check(window_pack_rows(true, 0, 56) == 56, "all-resident packs up to max_t (56)");
    check(window_pack_rows(true, 32, 512) == kVerifyMaxT, "all-resident never exceeds kVerifyMaxT");
    // Partially resident with a device-planned tail: never wider than the tail
    check(window_pack_rows(false, 32, 256) == 32, "partial-resident packs the tail's 32 rows (max_t 256)");
    check(window_pack_rows(false, 32, 64) == 32, "partial-resident packs the tail's 32 rows (max_t 64)");
    check(window_pack_rows(false, 32, 40) == 32, "partial-resident 40-row verifier still packs 32");
    check(window_pack_rows(false, 25, 64) == 25, "partial-resident follows a narrower tail (k=10: 25)");
    check(window_pack_rows(false, 16, 16) == 16, "partial-resident tail as wide as the verifier");
    // No device plan: the host-planned fallback is unchanged
    check(window_pack_rows(false, 0, 256) == kVerifyHostMaxT, "host-only packs kVerifyHostMaxT");
    check(window_pack_rows(false, 0, 40) == 40, "host-only packs up to max_t (40)");

    // The round's draft budget is what it was before the packing cap followed the tail
    check(round_draft_rows(1, 32, 64) == 32, "1 slot fills the tail's rows");
    check(round_draft_rows(8, 32, 64) == 32, "8 slots fill the tail's rows");
    check(round_draft_rows(32, 32, 64) == 32, "32 slots take one row each");
    check(round_draft_rows(40, 32, 64) == 40, "40 slots keep one row each past the tail's rows");
    check(round_draft_rows(64, 32, 256) == kVerifyHostMaxT, "64 slots keep one row each");
    check(round_draft_rows(4, 0, 64) == kVerifyHostPlanRows, "host-only fills kVerifyHostPlanRows");
    check(round_draft_rows(40, 0, 64) == 40, "host-only 40 slots keep one row each");
    check(round_draft_rows(4, 32, 16) == 16, "the round stays within max_t");
    // 40 slots past a 32-row tail: one row each, in two windows the tail plans (32 + 8), none host-planned
    {
        const int pack = window_pack_rows(false, 32, 64), round = round_draft_rows(40, 32, 64);
        check(round == 40 && pack == 32 && (round + pack - 1) / pack == 2, "40 slots run as two device-planned windows");
    }
    bool every_slot_has_row = true, pack_within_tail = true;
    for (int dm : {8, 16, 25, 32})
        for (int slots = 1; slots <= basalt::kernels::kMaxBatchSlots; ++slots) {
            const int max_t = std::max(slots, 64);
            if (round_draft_rows(slots, dm, max_t) < slots) every_slot_has_row = false;
            const int pack = window_pack_rows(false, dm, max_t);
            if (pack > dm || pack < 1) pack_within_tail = false;
        }
    check(every_slot_has_row, "partial-resident rounds hold a row for every slot (1..64 slots)");
    check(pack_within_tail, "partial-resident windows never pack past the tail (1..64 slots)");

    // Explicit partial cache on one card: the verifier takes the host-planned bound; every other case is unchanged (0)
    using basalt::models::qwen4exp::generate::explicit_partial_window_rows;
    check(explicit_partial_window_rows(true, true, 40, 8, 6144, 10240) == kVerifyHostMaxT,
          "explicit partial cache, 40 slots x spec 8: 64 rows, not 256");
    {
        const int max_t = explicit_partial_window_rows(true, true, 40, 8, 6144, 10240);
        check(round_draft_rows(40, 32, max_t) == 40 && window_pack_rows(false, 32, max_t) == 32,
              "explicit partial 40 slots: a row a slot, windows of the tail's 32 rows");
        check(round_draft_rows(40, 0, max_t) == 40 && window_pack_rows(false, 0, max_t) == kVerifyHostMaxT,
              "explicit partial 40 slots: the host-only fallback fits the verifier");
    }
    check(explicit_partial_window_rows(true, true, 40, 8, -1, 10240) == 0, "automatic cache keeps its rows");
    check(explicit_partial_window_rows(true, true, 40, 8, 0, 10240) == 0, "no explicit count keeps its rows");
    check(explicit_partial_window_rows(true, true, 40, 8, 10240, 10240) == 0, "explicit full cache keeps its rows");
    check(explicit_partial_window_rows(true, true, 40, 8, 20480, 10240) == 0, "explicit oversized cache keeps its rows");
    check(explicit_partial_window_rows(true, false, 40, 8, 6144, 10240) == 0, "more than one card keeps its rows");
    check(explicit_partial_window_rows(false, true, 40, 8, 6144, 10240) == 0, "no server keeps its rows");
    check(explicit_partial_window_rows(true, true, 0, 8, 6144, 10240) == 0, "solo (batch=0) keeps its rows");
    check(explicit_partial_window_rows(true, true, 1, 8, 6144, 10240) == 0, "solo (batch=1) keeps its rows");
    check(explicit_partial_window_rows(true, true, 40, 128, 6144, 10240) == 0,
          "a draft window past the bound keeps its rows");
    bool explicit_bound = true, explicit_fits = true;
    for (int spec : {0, 1, 4, 8})
        for (int slots = 2; slots <= basalt::kernels::kMaxBatchSlots; ++slots) {
            const int want = basalt::kernels::verify_window_rows(slots, spec);
            const int got = explicit_partial_window_rows(true, true, slots, spec, 1, 10240);
            if (got != (want > kVerifyHostMaxT ? kVerifyHostMaxT : 0)) explicit_bound = false;
            const int max_t = got > 0 ? got : want;
            if (max_t < slots || max_t < spec) explicit_fits = false;
            for (int dm : {0, 8, 16, 25, 32}) {
                if (round_draft_rows(slots, dm, max_t) < slots) explicit_fits = false;
                if (window_pack_rows(false, dm, max_t) > max_t) explicit_fits = false;
            }
        }
    check(explicit_bound, "explicit partial rows are min(want, kVerifyHostMaxT), set only when that narrows (2..64 slots)");
    check(explicit_fits, "explicit partial rows hold every slot's row and every packed window (2..64 slots)");
    // The splits' and streamed KV's bound: one window's rows, not the batch window's total
    using basalt::kernels::solo_window_rows;
    check(solo_window_rows(0, 8) == 8, "solo at spec 8: the whole width");
    check(solo_window_rows(1, 16) == 16, "one slot at spec 16: the whole width");
    check(solo_window_rows(0, 32) == 32, "wide solo spec keeps its rows");
    check(solo_window_rows(1, 64) == 64, "the 64-row spec too");
    check(solo_window_rows(1, 100) == 64, "solo clamps to the window's 64 rows");
    check(solo_window_rows(4, 8) == 32, "a lone slot of several reads a prompt part through 32 rows at any spec");
    check(solo_window_rows(4, 18) == 32, "at spec 18 too");
    check(solo_window_rows(2, 8) == 16, "as far as the batch window holds them");
    check(solo_window_rows(64, 32) == 32 && solo_window_rows(4, 64) == 64, "and its windows are as wide as the spec, past a segment");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
