// tests/spec/drawn_rows_test.cpp - a sampled reply keeps the model's odds when its drafter draws its drafts: where a grammar
// takes a refused draft out of the window (drawn_rows.hpp), where a short copy is on offer, and where the drafts' chances set the window's length
// (DraftPolicy::window_drawn). The laws are summed exactly over everything the drafter may draw.
#include "basalt/core/draft_cum.hpp"
#include "basalt/spec/copied_drafts.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "basalt/spec/drawn_rows.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using basalt::spec::DraftPolicy;
using basalt::spec::drawn_rows;
using basalt::spec::window_draws;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-86s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

constexpr int N = 3;   // the tokens a row may give
using Law = std::array<double, N>;
using Law4 = std::array<double, 4>;

Law sharpened(const Law& p) {   // the drafter draws at 0.4 of the model's temperature
    Law q;
    double z = 0.0;
    for (int i = 0; i < N; ++i) z += q[i] = std::pow(p[i], 1.0 / 0.4);
    for (double& x : q) x /= z;
    return q;
}

// what a row gives when the drafter drew `d`: judged on it (sampler_tail.cuh, drawn_pick), or a plain draw
void add_row(Law& to, const Law& p, const Law& q, int d, double weight, bool judged) {
    if (!judged) {
        for (int i = 0; i < N; ++i) to[i] += weight * p[i];
        return;
    }
    const double kept = std::min(1.0, p[d] / q[d]);
    double mass = 0.0;
    for (int i = 0; i < N; ++i) mass += std::max(p[i] - q[i], 0.0);
    to[d] += weight * kept;
    for (int i = 0; i < N && mass > 0.0; ++i) to[i] += weight * (1.0 - kept) * std::max(p[i] - q[i], 0.0) / mass;
}

// Token 0 is refused. The drafter's draft at row `at` is its draw; the ones before it stand and are right.
Law under_grammar(const Law& p, int at, bool forced, bool copied, bool told) {
    const Law q = sharpened(p);
    Law row{};
    for (int d = 0; d < N; ++d) {
        std::vector<int32_t> own((size_t) at, 9);
        own.push_back(100 + d);
        const int drawn = at + 1, kept = d == 0 ? at : at + 1;
        std::vector<int32_t> fed(own.begin(), own.begin() + kept);
        int lead = kept;
        if (kept == at && forced) {   // the grammar's own tokens stand in the window instead
            fed.push_back(101);
            fed.push_back(55);
            lead = copied ? kept : 0;   // (they come only where nothing was kept: at == 0)
        }
        const auto says = window_draws(own.data(), drawn, kept, kept < drawn);
        const auto rows = drawn_rows(fed.data(), lead, own.data(), drawn, told ? says.refused : -1);
        add_row(row, p, q, d, q[(size_t) d], rows.n > at);
    }
    // a refused token is drawn again among the others, with a number of its own
    Law reply{};
    for (int i = 1; i < N; ++i) reply[(size_t) i] = row[(size_t) i] + row[0] * p[(size_t) i] / (1.0 - p[0]);
    return reply;
}

void grammar_tests() {
    const Law p{0.50, 0.30, 0.20};
    for (const int at : {0, 2}) for (const bool forced : {false, true}) {
        if (forced && at > 0) continue;
        const Law now = under_grammar(p, at, forced, false, true), before = under_grammar(p, at, forced, false, false);
        std::printf("  (refused at draft %d%s: 0.60 comes out at %.3f, %.3f when the draft was only cut)\n", at,
                    forced ? ", the grammar's tokens behind it" : "", now[1], before[1]);
        check(std::fabs(now[1] - 0.60) < 1e-12 && std::fabs(now[2] - 0.40) < 1e-12, "the allowed tokens keep their odds");
        check(before[1] > 0.63, "which the cut alone broke");
    }
    const int32_t own[3] = {5, 6, 7}, other[3] = {5, 8, 7};
    check(drawn_rows(own, 3, own, 3, -1).n == 3 && drawn_rows(own, 3, own, 2, -1).n == 2, "every drawn draft fed is judged, no other");
    check(drawn_rows(other, 3, own, 3, -1).n == 0 && drawn_rows(other, 1, own, 3, 6).n == 2, "other drafts than the drafter's are plain draws");
    check(drawn_rows(own, 1, own, 3, 7).n == 1 && drawn_rows(own, 0, own, 0, 5).n == 0, "a refused draft that is not the drafter's next is none");
    const auto says = [&](int drawn, int fed, bool cut, int lead, int32_t refused) {
        const auto w = window_draws(own, drawn, fed, cut);
        return w.lead == lead && w.refused == refused;
    };
    check(says(1, 0, true, 0, 5) && says(1, 1, true, 1, -1) && says(0, 0, true, 0, -1),
          "a copy taken for its first token tells that one alone, a window of plain draws none");
    check(says(3, 1, true, 1, 6) && says(3, 1, false, 1, -1) && says(3, 0, false, 0, 5) && says(0, 0, false, 0, -1),
          "a window that feeds no draft tells the first, one the length rule ended tells none");
    basalt::spec::RowRedraws again;
    const int first[] = {again.next(5), again.next(2), again.next(2), again.next(5), again.next(0)};
    check(first[0] == 1 && first[1] == 1 && first[2] == 2 && first[3] == 2 && first[4] == 1, "each row counts its own draws");
}

// A short copy behind four tokens of match, on offer beside a drafter whose best chance is `best`: the copy takes the window when
// the drafter drew its first token (CopyChoice), else the drafter's own window runs, as long as its length rule keeps it
// (Session::own_window). The first row's law, by what the window says of the draws.
Law4 beside_a_copy(const Law4& p, bool lone, bool told, int& own_rows, int& copies) {
    Law4 q, law{};
    double z = 0.0;
    for (size_t i = 0; i < p.size(); ++i) z += q[i] = std::pow(p[i], 1.0 / 0.4);
    for (double& x : q) x /= z;
    const float best = (float) *std::max_element(p.begin(), p.end());
    const auto own_window = [](const float* chance) {
        int t = 1;
        while (t <= 4 && basalt::core::draft_keep(basalt::core::DraftCumTable::Dflash2, chance, t - 1, 0.7f * basalt::core::kDraftCumBase0)) ++t;
        return t;
    };
    DraftPolicy policy(64, 0.03, true, 0.0);
    DraftPolicy::LookupTrust trust;
    copies = 0;
    for (int d = 0; d < (int) p.size(); ++d) {
        const int32_t own[4] = {d, 90, 91, 92}, copy[3] = {0, 90, 91};
        const float chance[4] = {best, 0.5f, 0.5f, 0.5f};
        basalt::spec::CopyChoice choice({own, chance, 4, false, true, lone});
        basalt::spec::CopiedDrafts c;
        c.k = 3;
        c.match = 4;
        own_rows = own_window(chance);
        int rows = own_rows, judged = 4;
        const auto ask = choice.ask(c, copy[0]);
        const auto pick = ask == basalt::spec::CopyChoice::Ask::no ? DraftPolicy::Pick{} : policy.choose(own_window(choice.chances(ask)), c.k, c.match, trust);
        choice.note(c, ask, pick.lookup);
        if (pick.lookup) {
            rows = pick.t;
            judged = choice.lead(c);
            ++copies;
        }
        const auto says = window_draws(own, judged, rows - 1, false);
        const auto row = drawn_rows(pick.lookup ? copy : own, says.lead, own, 4, told ? says.refused : -1);
        const double kept = row.n > 0 ? std::min(1.0, p[(size_t) d] / q[(size_t) d]) : 0.0;
        double mass = 0.0;
        for (size_t i = 0; i < p.size(); ++i) mass += std::max(p[i] - q[i], 0.0);
        law[(size_t) d] += q[(size_t) d] * kept;
        for (size_t i = 0; i < p.size(); ++i) {
            const double left = row.n > 0 ? (mass > 1e-15 ? std::max(p[i] - q[i], 0.0) / mass : 0.0) : p[i];
            law[i] += q[(size_t) d] * (1.0 - kept) * left;
        }
    }
    return law;
}

void copy_tests() {
    struct Case { Law4 p; int own_rows; };
    for (const Case& c : {Case{{0.28, 0.26, 0.24, 0.22}, 1}, Case{{0.15, 0.29, 0.28, 0.28}, 1}, Case{{0.40, 0.30, 0.20, 0.10}, 2}})
        for (const bool lone : {false, true}) {
            int own_rows = 0, copies = 0;
            const Law4 now = beside_a_copy(c.p, lone, true, own_rows, copies), before = beside_a_copy(c.p, lone, false, own_rows, copies);
            double off = 0.0;
            for (size_t i = 0; i < c.p.size(); ++i) off = std::max(off, std::fabs(now[i] - c.p[i]));
            std::printf("  (a copy's first token at %.2f, own window of %d: comes out at %.3f, %.3f when a window of one row was a plain draw)\n",
                        c.p[0], own_rows, now[0], before[0]);
            check(copies == 1 && own_rows == c.own_rows, "the copy takes the window when the drafter drew its first token");
            check(off < 1e-12, "the copied token keeps its odds");
            check(own_rows > 1 || before[0] > c.p[0] + 0.05, "which the plain draw broke");
        }
}

// A drafter's block of three: each step's odds hang on what was drawn before it, and so do the chances it states.
struct Block {
    Law p[3][9];
    explicit Block(std::mt19937& rng) {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        for (int depth = 0; depth < 3; ++depth)
            for (int at = 0; at < (depth == 0 ? 1 : depth == 1 ? 3 : 9); ++at) {
                Law& l = p[depth][at];
                const double sharp = u(rng) < 0.4 ? 8.0 : 1.5;
                double z = 0.0;
                for (double& x : l) z += x = std::exp(sharp * u(rng));
                for (double& x : l) x /= z;
            }
    }
};

template <class Window>
std::pair<Law, double> block_law(const Block& b, const DraftPolicy& policy, const Window& window) {
    Law row{};
    double tokens = 0.0, ms = 0.0;
    const Law q0 = sharpened(b.p[0][0]);
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) for (int k = 0; k < N; ++k) {
        const Law &p1 = b.p[1][i], &p2 = b.p[2][3 * i + j];
        const Law q1 = sharpened(p1), q2 = sharpened(p2);
        const double w = q0[i] * q1[j] * q2[k];
        const auto best = [](const Law& p) { return (float) *std::max_element(p.begin(), p.end()); };
        const float chance[3] = {best(b.p[0][0]), best(p1), best(p2)};   // each its best token's, whatever it drew
        const int t = window(chance);
        add_row(row, b.p[0][0], q0, i, w, t >= 2);
        const double keep[3] = {std::min(1.0, b.p[0][0][i] / q0[i]), std::min(1.0, p1[j] / q1[j]), std::min(1.0, p2[k] / q2[k])};
        double all = 1.0, e = 1.0;
        for (int r = 0; r + 1 < t; ++r) e += all *= keep[r];
        tokens += w * e;
        ms += w * policy.cost_ms(t);
    }
    return {row, tokens / ms};
}

void length_tests() {
    // Rows that all cost the same leave each draft to its own chance. A dear step with cheap rows behind it (measured on Qwen4: 9
    // rows 4 ms over 8, each one after that 1 ms) pays only for drafts that go on well, and that hangs on the draw.
    DraftPolicy policy(16, 0.03, true, 0.0), even(16, 0.03, true, 0.0);
    for (int i = 0; i < 320; ++i) {
        policy.observe_cost(1 + i % 16, i % 16 == 0 ? 10.0 : 15.0 + 1.0 * (i % 16));
        even.observe_cost(1 + i % 16, 10.0 + 4.0 * (i % 16));
    }
    std::mt19937 rng(20261228);
    double lean = 0.0, was = 0.0, rate = 0.0, before = 0.0, level = 0.0, worth = 0.0;
    int differ = 0;
    constexpr int kBlocks = 2000;
    for (int n = 0; n < kBlocks; ++n) {
        const Block b(rng);
        const auto [now, r] = block_law(b, policy, [&](const float* c) { return policy.window_drawn(c, 3); });
        const auto [old, o] = block_law(b, policy, [&](const float* c) { return policy.window(c, 3); });
        const auto [flat, f] = block_law(b, even, [&](const float* c) { return even.window(c, 3); });
        const double drawn = block_law(b, even, [&](const float* c) { return even.window_drawn(c, 3); }).second;
        double off = 0.0;
        worth = std::max(worth, std::fabs(drawn / f - 1.0));
        for (int i = 0; i < N; ++i) {
            level = std::max(level, std::fabs(flat[i] - b.p[0][0][i]));
            lean = std::max(lean, std::fabs(now[i] - b.p[0][0][i]));
            off = std::max(off, std::fabs(old[i] - b.p[0][0][i]));
        }
        was = std::max(was, off);
        differ += off > 0.005;
        rate += r / kBlocks;
        before += o / kBlocks;
    }
    std::printf("  (off the model's odds by %.1e at most; %.3f, and by over 0.005 in %d of %d blocks, when all chances set the length,"
                " %.1e of it at even rows; %.4f tokens per ms, %.4f before)\n", lean, was, differ, kBlocks, level, rate, before);
    check(lean < 1e-12, "a window's length does not lean on what the drafter drew");
    check(was > 0.02, "which the most tokens per ms over all chances did");
    check(level < 1e-12 && worth < 1e-12, "where every row costs the same the two are one, and lean on nothing");
    bool same = true;
    for (float c = 0.05f; c < 1.0f; c += 0.05f) {
        const float flat[15] = {c, c, c, c, c, c, c, c, c, c, c, c, c, c, c};
        same = same && policy.window_drawn(flat, 15) == policy.window(flat, 15);
    }
    check(same, "drafts of one chance get the window they had");
    const float none[1] = {0.5f};
    check(policy.window_drawn(none, 0) == 1, "no drafts, one row");
}
}  // namespace

int run_drawn_rows_test() {
    grammar_tests();
    copy_tests();
    length_tests();
    std::printf("drawn rows tests: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
