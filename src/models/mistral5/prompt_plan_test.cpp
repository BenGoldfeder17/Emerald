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
    constexpr int kFrom = window_read_rows(true, true);   // experts on the SSD

    // on the RTX Spark N1X a read of 160 rows or more takes less in a chunk, which reads the experts its rows choose, whatever was read before
    check(kFrom <= 160 && kFrom >= 64, "experts on the SSD: windows for a short turn only");
    check(window_read_rows(true, false) > kFrom && window_read_rows(false, false) == 32,
          "a chunk copies every expert in from RAM: windows for longer reads");

    // every read long enough for a checkpoint near its end keeps it on the way: no read stops for one
    check(tail_points(255, 0, 2, kFrom) == none, "a short document is soon read again: no checkpoint");
    bool all = true, windows = true;
    for (int64_t rows = 256; rows < 9000; ++rows) {
        const Points at = tail_points(rows, 0, 2, kFrom);
        all = all && at[0] == rows - 64;
        windows = windows && rows - at[0] + 32 <= kFrom;
    }
    check(all, "a document of 256 tokens or more always has a checkpoint near its end");
    check(windows, "a short question in the place of another one is read from there in windows, without a pass over the experts");
    // the second point, for a longer question: 256 rows back, for a long document 2,048
    check(tail_points(511, 0, 2, kFrom) == Points({447, -1}) && tail_points(512, 0, 2, kFrom) == Points({448, 256}),
          "from 512 tokens on a second one 256 rows back");
    check(tail_points(8191, 0, 2, kFrom) == Points({8127, 7935}) && tail_points(8402, 0, 2, kFrom) == Points({8338, 6354}),
          "2,048 rows back in a document of 8,192 tokens or more");
    check(tail_points(8402, 0, 1, kFrom) == Points({8338, -1}), "one asked: the near one");
    check(tail_points(8402, 0, 0, kFrom) == none, "none asked");
    check(tail_points(12402, 4000, 2, kFrom) == Points({12338, 10354}), "behind a cached start: counted from there");
    check(tail_points(300, 0, 2, 320) == none, "a document that windows read keeps none (every expert in RAM)");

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
