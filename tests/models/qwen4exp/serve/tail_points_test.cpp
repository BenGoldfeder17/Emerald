// tests/models/qwen4exp/serve/tail_points_test.cpp - the points of a prompt read whose running state a Qwen4 read keeps on its way
// (tail_points.hpp), and the rows of a chunk that is cut for them (kept_rows.hpp). CPU only.
#include "models/qwen4exp/prefill/kept_rows.hpp"
#include "models/qwen4exp/serve/tail_points.hpp"

#include <cstdio>
#include <vector>

namespace {
using basalt::models::qwen4exp::serve::tail_count;
using basalt::models::qwen4exp::serve::tail_points;
using basalt::prefill::KeptState;
using basalt::prefill::detail::in_pieces;
using basalt::prefill::detail::kept_rows;
using basalt::prefill::detail::KeptRow;
using At = std::vector<int64_t>;

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

void points() {
    check(tail_points(0, 24043, 2, 0) == At({21995, 23787}), "a document of 24K tokens: 256 and 2,048 tokens before its turn end");
    check(tail_points(0, 24043, 1, 0) == At({23787}), "one asked: the near one");
    check(tail_points(0, 8840, 2, 0) == At({6792, 8584}), "8.8K tokens: both, so the first question may be longer than 256 tokens");
    check(tail_points(0, 4096, 2, 0) == At({2048, 3840}) && tail_points(0, 4095, 2, 0) == At({3839}), "the farther one from 4,096 fresh tokens");
    check(tail_points(20000, 24095, 3, 0) == At({23839}), "counted from where the read starts");
    check(tail_points(0, 32768, 3, 0) == At({24576, 30720, 32512}) && tail_points(0, 32767, 3, 0) == At({30719, 32511}),
          "the third one, 8,192 tokens before the turn end, from 32,768");
    check(tail_points(20000, 52767, 3, 0) == At({50719, 52511}) && tail_points(20000, 90000, 3, 0) == At({81808, 87952, 89744}),
          "the third one counts the read's own rows too");
    check(tail_points(0, 70000, 2, 0) == At({67952, 69744}) && tail_points(0, 70000, 9, 0) == At({61808, 67952, 69744}),
          "two asked: without the third; there are three at most");
    check(tail_count(false, 2) == 3 && tail_count(true, 2) == 2 && tail_count(true, 0) == 0, "three unless the setting is given");
    check(tail_points(0, 8840, 0, 0).empty() && tail_points(0, -1, 2, 0).empty(), "none asked, or no turn checkpoint: none");
    check(tail_points(0, 3000, 2, 0) == At({2744}), "3,000 tokens too");
    check(tail_points(0, 2000, 2, 0).empty(), "a short message is read again");
    check(tail_points(70000, 71900, 2, 0).empty() && tail_points(70000, 72100, 2, 0) == At({71844}),
          "a later message counts its own rows, not the conversation's");
    check(tail_points(-1, 2234, 2, 0) == At({1978}), "a read from the start");
    check(tail_points(0, 70000, 2, 16384) == At({16384, 32768, 49152, 67952, 69744}),
          "--prompt-cache-every: multiples of it, none within half of it of the turn");
    check(tail_points(0, 193000, 0, 16384) == At({131072, 147456, 163840, 180224}), "the last four of them");
    check(tail_points(20000, 70000, 0, 16384) == At({32768, 49152}), "past where the read starts");
    check(tail_points(0, 10000, 0, 16384).empty(), "a message shorter than it has none");
}

void rows() {
    std::vector<uint8_t> room(1);
    const auto want = [&](At at) {
        std::vector<KeptState> s;
        for (const int64_t a : at) s.push_back({.at = a, .to = room.data()});
        return s;
    };
    auto s = want({8584, 6792});
    auto k = kept_rows(s, 0, 0, 8840);
    check(k.size() == 2 && k[0].row == 6784 && k[0].state == &s[1] && k[1].row == 8576, "whole packets of 16 rows before the points, in order");
    k = kept_rows(s, 0, 24, 8816);
    check(k.size() == 2 && 24 + k[0].row == 6792 && 24 + k[1].row == 8584, "the packets count from the chunk's start");
    k = kept_rows(s, 0, 7000, 1000);
    check(k.empty(), "a chunk that holds none of them");
    s = want({4096});
    check(kept_rows(s, 0, 0, 4096).empty() && kept_rows(s, 0, 4096, 4096).size() == 1, "a point on a chunk's edge is the next chunk's");
    check(kept_rows(s, 4096, 4096, 4096).empty(), "nothing is kept where the read starts");
    s = want({100, 105});
    check(kept_rows(s, 0, 0, 4096).size() == 1, "two points in one packet are one");
    s[0].to = nullptr;
    s[1].to = nullptr;
    check(kept_rows(s, 0, 0, 4096).empty(), "no memory for them: none");

    std::vector<std::pair<int64_t, int64_t>> ran;
    At kept_at;
    KeptState st;
    const std::vector<KeptRow> cut{{0, &st}, {32, &st}, {64, &st}};
    const bool ok = in_pieces(cut, 100, [&](int64_t a, int64_t n) { ran.push_back({a, n}); },
                              [&](const KeptRow& r) { kept_at.push_back(r.row); return true; });
    check(ok && ran == std::vector<std::pair<int64_t, int64_t>>({{0, 32}, {32, 32}, {64, 36}}) && kept_at == At({0, 32, 64}),
          "the pieces cover every row once, a state is due before its row");
    ran.clear();
    check(in_pieces({}, 100, [&](int64_t a, int64_t n) { ran.push_back({a, n}); }, [](const KeptRow&) { return false; }) &&
              ran == std::vector<std::pair<int64_t, int64_t>>({{0, 100}}),
          "a chunk that keeps none runs in one piece");
    check(!in_pieces(cut, 100, [](int64_t, int64_t) {}, [](const KeptRow&) { return false; }), "a copy that fails ends the chunk");
}
}  // namespace

int main() {
    points();
    rows();
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
