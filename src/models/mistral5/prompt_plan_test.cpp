// src/models/mistral5/prompt_plan_test.cpp - the tail checkpoints a read keeps, by its length, and the parts a lone read goes in
// with experts on the SSD (no GPU, no model).
#include "models/mistral5/prompt_plan.hpp"
#include "program/serve/prompt_window.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}
}  // namespace

int main() {
    using namespace basalt::models::mistral5;
    using Points = std::array<int64_t, 2>;
    const Points none{-1, -1};
    constexpr int kFrom = window_read_rows(true, true, false);   // experts on the SSD

    // on the RTX Spark N1X a desktop picture of 1024 x 640 (880 rows) took 27 s in windows at first sight and 15 to 16 s in a chunk
    check(window_read_rows(true, true, false) == 1000 && window_read_rows(true, true, true) == 512,
          "experts on the SSD: a picture runs as a chunk from fewer rows than text");
    check(window_read_rows(true, false, true) == window_read_rows(true, false, false) && window_read_rows(false, false, true) == 32,
          "experts in RAM or on the card: pictures and text alike");

    // a read in windows: a stop costs it nothing, and no prompt path is open whose buffers could keep a state on the way
    check(tail_stop_grid(900, kFrom) == kTailRows && tail_points(900, 0, 2, kFrom) == none,
          "a document read in windows gets its checkpoints from stops");
    check(tail_stop_grid(kFrom, kFrom) == kTailRows && tail_points(kFrom, 0, 2, kFrom) == none, "the longest such read too");
    check(tail_stop_grid(511, kFrom) == 0 && tail_stop_grid(512, kFrom) == kTailRows, "a shorter one is soon read again: no stops");
    // a read in chunks: a stop would cost another sweep of the experts off the card
    check(tail_stop_grid(kFrom + 1, kFrom) == 0 && tail_points(kFrom + 1, 0, 2, kFrom) == Points({kFrom + 1 - 256, -1}),
          "the shortest read in chunks keeps the near point on the way");
    bool all = true;
    for (int64_t rows = 512; rows < 9000; ++rows) all = all && (tail_stop_grid(rows, kFrom) > 0 || tail_points(rows, 0, 2, kFrom)[0] > 0);
    check(all, "a document of 512 tokens or more always has a checkpoint near its end");
    // the far point: a read from it is a sweep too, so it saves only the rows before it, at 30 MiB a parked conversation
    check(tail_points(8402, 0, 2, kFrom) == Points({8146, 6354}), "an 8.4K document: both points");
    check(tail_points(8191, 0, 2, kFrom) == Points({7935, -1}), "a shorter one: the near point only");
    check(tail_points(8402, 0, 1, kFrom) == Points({8146, -1}), "one asked: the near one");
    check(tail_points(8402, 0, 0, kFrom) == none, "none asked");
    check(tail_points(12402, 4000, 2, kFrom) == Points({12146, 10354}), "behind a cached start: counted from there");
    check(tail_points(400, 0, 2, 32) == none, "too little before the near point (every expert on the card: chunks from 32 rows)");

    // a lone read goes in parts of a sweep from where it starts, between which a shorter request may take its turn; a rest that windows
    // read goes with the part before it: never more sweeps than the rows need
    const auto parts = [](int64_t from, int64_t rows) {
        std::vector<int64_t> out;
        for (int64_t at = from; at < from + rows; at = out.back())
            out.push_back(basalt::program::serve::plan_prompt_grid(at, from + rows, true, false, 0, kSweepRows, 1, false, 0, kFrom).end);
        return out;
    };
    using Ends = std::vector<int64_t>;
    check(parts(0, 20900) == Ends({20900}) && parts(12500, 20900) == Ends({33400}), "a message of 20,900 tokens: one part wherever it starts");
    check(parts(30000, 8400) == Ends({38400}), "one that crosses the grid soon after its start: one part");
    check(parts(0, 50000) == Ends({32768, 50000}) && parts(0, 100000) == Ends({32768, 65536, 98304, 100000}), "longer reads: a part a sweep");
    check(parts(16000, 51000) == Ends({48768, 67000}), "... also behind a cached start");
    const auto sweeps = [&](int64_t from, int64_t rows) {   // what the passes of each part cost (Session::prefill_chunk)
        int64_t n = 0, at = from;
        for (const int64_t end : parts(from, rows)) {
            for (int64_t left = end - at; left > kFrom; left -= std::min<int64_t>(left, kSweepRows)) ++n;
            at = end;
        }
        return n;
    };
    bool least = true;
    for (int64_t from = 0; from < 60000; from += 911)
        for (int64_t rows = 1001; rows < 100000; rows += 977) least = least && sweeps(from, rows) == sweeps(0, rows);
    check(least, "a read takes as many sweeps wherever it starts");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
