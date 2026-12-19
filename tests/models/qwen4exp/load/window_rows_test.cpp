// tests/models/qwen4exp/load/window_rows_test.cpp - auto-sized batch window row bounds (full-resident vs partial-resident)
#include "models/qwen4exp/load/window_rows.hpp"

#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using basalt::models::qwen4exp::generate::auto_window_rows;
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

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
