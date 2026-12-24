// tests/spec/draft_policy_test.cpp - DraftPolicy: when does a lookup window beat the MTP's? How many of a drafter's
// stated-chance drafts does a window take?
//
// Simulated rounds with measured window costs (about 10 ms more per token) check that
//   1. with no lookup proposal the MTP window is kept;
//   2. lookup drafts that are mostly rejected stop being taken (their bucket's rate falls);
//   3. lookup drafts that are always accepted are taken, and the window grows with them;
//   4. match-length buckets learn separately (short matches failing does not stop long ones);
//   5. the policy never proposes a window beyond its cap;
//   6. a size measured too dear long ago is measured again.
// Drafter windows (stated chances, DeepSeek's measured shape: about 3.6 ms more per row on 13 ms):
//   7. drafts that are always accepted fill the window, which grows past a size measured too dear at the start;
//   8. middling chances stop the window where another row costs more than it returns;
//   9. a head that overstates its chances is calibrated down, and the window shrinks with it;
//  10. rows that cost little take more drafts at the same chances;
//  11. never more rows than the drafts, nor beyond the cap.
// A drafter with stated chances against a lookup proposal (choose_window):
//  12. no proposal keeps the drafter's window; a long, reliable copy takes a wider window than confident drafts would;
//  13. a short copy that keeps failing loses to confident drafts; windows past 8 rows stay within the cap.
// Drafting against plain rounds (draft_next, observe_round):
//  14. drafting that commits more tokens per ms than plain rounds keeps drafting (after a short plain probe);
//  15. drafting that loses pauses for most rounds, measures itself again, and drafts again when its rounds get cheap;
//  16. an untimed policy always drafts.
// A round of several slots (own_window_ms):
//  17. its time is all the slots' and teaches no window's cost, or a wide window looks as cheap as one row;
//  18. nor does it age what lone windows taught.
// Several requests (LookupTrust):
//  19. a request starts with the same trust in lookup whatever the one before it copied, and learns its own: failing copies
//      after a rewrite cost what they cost alone, and a rewrite after failing copies takes wide windows at once;
//  20. a rewrite whose narrow windows pay does not stay in them: the wide window, whose cost is only guessed from the narrow
//      ones, is tried;
//  21. requests at once do not teach each other, and what they measure of the machine is for all of them;
//  22. a series (kSeries) has a class of its own: it takes the wide window at once, and gives it up when it breaks.
#include "basalt/spec/draft_policy.hpp"

#include <cmath>
#include <cstdio>
#include <random>

using basalt::spec::DraftPolicy;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
// a policy with one request: its trust goes along
struct OneRequest : DraftPolicy {
    using DraftPolicy::DraftPolicy;
    LookupTrust trust;
    Pick choose(int t_mtp, int k, int match) const { return DraftPolicy::choose(t_mtp, k, match, trust); }
    Pick choose_window(const float* c, int n, int k, int match) const { return DraftPolicy::choose_window(c, n, k, match, trust); }
    void observe(bool lookup, int t, int a, int match, double ms) { DraftPolicy::observe(lookup, t, a, match, ms, trust); }
    double lookup_rate(int match) const { return DraftPolicy::lookup_rate(match, trust); }
};
double cost(int t) { return 19.0 + 10.5 * (t - 1); }   // ms per round, measured shape
double ds_cost(int t) { return 13.0 + 3.6 * (t - 1); }  // DeepSeek's round: verify + commit + draft
// rounds of a drafter whose drafts are each accepted with chance `q` (a fixed-seed draw), stating `stated`; returns the
// window the policy picks most often over the last half
int run(DraftPolicy& p, float stated, float q, int rounds, double (*c)(int)) {
    const float ch[5] = {stated, stated, stated, stated, stated};
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    int seen[DraftPolicy::kMaxT + 1] = {};
    for (int i = 0; i < rounds; ++i) {
        const int t = p.window(ch, 5);
        int a = 0;
        while (a < t - 1 && u(rng) < q) ++a;
        p.observe_window(ch, t, a, c(t));
        if (2 * i >= rounds) ++seen[t];
    }
    int best = 1;
    for (int t = 1; t <= DraftPolicy::kMaxT; ++t)
        if (seen[t] > seen[best]) best = t;
    return best;
}
// `rounds` windows of a reply beside a drafter that states 0.8 for each of 4 drafts and holds it, with a lookup of 63 tokens
// behind a match of `match` in each: a file being copied (all of them right) or new code (`right` of them). Returns the
// rows its lookup windows ran.
double wide_cost(int t) { return 20.0 + 0.7 * (t - 1); }   // Qwen4 on the N1X, about
int reply(DraftPolicy& p, DraftPolicy::LookupTrust& trust, int rounds, int match, int right) {
    const float ch[4] = {0.8f, 0.8f, 0.8f, 0.8f};
    int rows = 0;
    for (int i = 0; i < rounds; ++i) {
        const DraftPolicy::Pick k = p.choose_window(ch, 4, 63, match, trust);
        if (k.lookup) {
            p.observe(true, k.t, std::min(right, k.t - 1), match, wide_cost(k.t), trust);
            rows += k.t;
        } else {
            p.observe_window(ch, k.t, k.t - 1, wide_cost(k.t));
        }
    }
    return rows;
}
// a server that has measured its windows
DraftPolicy measured() {
    DraftPolicy p(DraftPolicy::kMaxT, 0.03, true, 0.0);
    for (int i = 0; i < 40; ++i) p.observe_cost(1 + i % 8, wide_cost(1 + i % 8)), p.observe_cost(64, wide_cost(64));
    return p;
}
}  // namespace

int run_draft_policy_test() {
    std::printf("draft_policy_test\n");
    {
        OneRequest p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));   // MTP windows of 4: 3 tokens each
        const DraftPolicy::Pick k = p.choose(4, 0, 0);
        check(!k.lookup && k.t == 4, "no proposal: the MTP window");
    }
    {
        OneRequest p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));
        for (int t = 2; t <= 6; ++t) p.observe(false, t, 0, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 0, 4, cost(6));      // short matches, all rejected
        check(p.lookup_rate(4) < 0.15, "rejected short-match drafts: their rate falls below 0.15");
        check(!p.choose(4, 5, 4).lookup, "rejected short-match drafts: no longer taken");
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 5, 30, cost(6));     // long matches, all accepted
        check(p.lookup_rate(30) > 0.9, "accepted long-match drafts: their rate rises above 0.9");
        const DraftPolicy::Pick k = p.choose(4, 5, 30);
        check(k.lookup && k.t == 6, "accepted long matches: the full lookup window is taken");
        check(!p.choose(4, 5, 4).lookup, "buckets are separate: short matches still not taken");
        check(p.choose(4, 20, 30).t <= 6, "never beyond the window cap");
    }
    {
        OneRequest p(8);
        for (int i = 0; i < 50; ++i) p.observe(false, 3, 2, 0, cost(3));      // a very good MTP: 3 of 3 tokens
        for (int t = 2; t <= 8; ++t) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 4, 2, 8, cost(4));       // lookup at q ~ 0.67
        check(!p.choose(3, 7, 8).lookup, "a mediocre lookup does not replace a strong MTP window");
    }
    {
        OneRequest p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a near-perfect MTP, only size 4 seen
        const DraftPolicy::Pick k = p.choose(4, 5, 40);
        check(k.lookup && k.t == 6, "an unmeasured size is probed for a confident lookup");
        for (int i = 0; i < 3; ++i) p.observe(true, 6, 5, 40, 3.0 * cost(6));   // it turns out very expensive
        check(!p.choose(4, 5, 40).lookup, "after the probes, the measured cost decides");
        for (int i = 0; i < 300; ++i) p.observe(false, 4, 3, 0, cost(4));
        check(p.choose(4, 5, 40).lookup, "a size measured long ago is probed again");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.999f, 0.999f, 0.999f, 0.999f, 0.999f};
        for (int i = 0; i < 20; ++i) {   // a cold start: size 6 measured dear beside size 1
            p.observe_window(nullptr, 1, 0, ds_cost(1));
            p.observe_window(ch, 6, 5, 3.0 * ds_cost(6));
        }
        check(p.window(ch, 5) < 6, "drafter: a size measured dear is not taken at first");
        const int t = run(p, 0.999f, 1.0f, 800, ds_cost);
        check(t == 6, "drafter: accepted drafts fill the window once its cost is known");
        check(p.cost_ms(6) < 1.2 * ds_cost(6), "drafter: the dear size's cost is measured again");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.6f, 0.6f, 0.6f, 0.6f, 0.6f};
        const int t = run(p, 0.6f, 0.6f, 300, ds_cost);
        // E/cost at q 0.6: t1 1/13 = .0769, t2 1.6/16.6 = .0964, t3 1.96/20.2 = .0970, t4 2.18/23.8 = .0914
        check(t == 2 || t == 3, "drafter: middling chances stop at 2 or 3 rows");
        check(p.window(ch, 5) <= 3, "drafter: no deeper than the rows pay");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        const int t0 = run(p, 0.95f, 0.95f, 200, ds_cost);
        DraftPolicy o(6);
        const int t1 = run(o, 0.95f, 0.45f, 300, ds_cost);   // stated 0.95, accepted 0.45
        check(o.chance_rate(0.95f) < 0.7, "drafter: an overstated chance is calibrated down");
        check(t1 < t0, "drafter: the window shrinks with the calibrated chance");
        (void) ch;
    }
    {
        DraftPolicy p(6), q(6);
        const int t_dear = run(p, 0.75f, 0.75f, 300, ds_cost);
        const int t_cheap = run(q, 0.75f, 0.75f, 300, [](int t) { return 13.0 + 0.8 * (t - 1); });
        check(t_cheap > t_dear, "drafter: cheap rows take more drafts at the same chances");
    }
    {
        DraftPolicy p(4);
        const float ch[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        check(p.window(ch, 2) <= 3, "drafter: never more rows than drafts + 1");
        check(p.window(ch, 5) <= 4, "drafter: never beyond the cap");
        check(p.window(ch, 0) == 1, "drafter: no drafts, one row");
    }
    {
        OneRequest p(DraftPolicy::kMaxT);
        const float ch[DraftPolicy::kMaxT - 1] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        for (int i = 0; i < 200; ++i) {
            const int t = 1 + i % DraftPolicy::kMaxT;
            p.observe(true, t, t - 1, 40, 20.0 + 1.5 * (t - 1));   // copies behind long matches: all accepted, rows cheap
        }
        const DraftPolicy::Pick none = p.choose_window(ch, 7, 0, 0);
        check(!none.lookup && none.t == p.window(ch, 7), "drafter vs lookup: no proposal, the drafter's window");
        const DraftPolicy::Pick k = p.choose_window(ch, 7, 15, 40);
        check(k.lookup && k.t > 8, "drafter vs lookup: a long reliable copy takes a wide window");
        check(p.choose_window(ch, 7, 40, 40).t <= DraftPolicy::kMaxT, "drafter vs lookup: never beyond the cap");
        for (int i = 0; i < 200; ++i) p.observe(true, 6, 0, 4, 20.0 + 1.5 * 5);   // short matches: the first draft fails
        const float sure[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        check(!p.choose_window(sure, 7, 5, 4).lookup, "drafter vs lookup: a failing short copy loses to sure drafts");
    }
    {   // The cost of a second row is 0.35. Both near ties are inside the 1.5% rate band.
        OneRequest p(DraftPolicy::kMaxT, 0.03, true, 1.0, true);
        DraftPolicy ordinary(DraftPolicy::kMaxT), fixed(DraftPolicy::kMaxT, 0.03, false, 1.0, true);
        const float below = 0.34f, above = 0.36f, weak = 0.30f, strong = 0.69f;
        for (int i = 0; i < 7; ++i) p.observe_cost(2, 1.35);
        check(p.window(&below, 1) == 1, "no width preference during warmup");
        p.observe_cost(2, 1.35);
        for (int i = 0; i < 8; ++i) {
            ordinary.observe_cost(2, 1.35);
            fixed.observe_cost(2, 1.35);
        }
        check(ordinary.window(&below, 1) == 1 && fixed.window(&below, 1) == 1, "ordinary and untimed policies keep the best rate");
        check(p.window(&below, 1) == 2 && p.may_verify(&below, 0, 1), "near tie keeps the second row and allows its draft");
        check(p.window(&weak, 1) == 1 && !p.may_verify(&weak, 0, 1), "a clear loss still drops the second row");
        // Lookup expects 1.75 tokens. It beats 1.69 by the 3% margin only at the unadjusted neural rate.
        check(p.choose_window(&strong, 1, 1, 4).lookup, "lookup competes against the unadjusted rate");
        p.observe_cost(1, 1.0);
        check(p.window(&above, 1) == 1 && !p.may_verify(&above, 0, 1), "near tie keeps a single row and stops early");
        p.observe_cost(1, 0.0);
        check(p.window(&above, 1) == 1, "a round without a timing teaches nothing and keeps the preference");
    }
    {   // may_verify: a draft it rules out is in no window of any later chances, and stopping there keeps the window
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        bool sound = true, same = true;
        int stops = 0, asked = 0;
        for (int pass = 0; pass < 40; ++pass) {
            DraftPolicy p(6);
            const double row = 1.0 + 6.0 * u(rng);   // ms a row on top of a 15 ms round
            for (int i = 0; i < 30 + pass * 7; ++i) {
                float ch[5];
                for (float& c : ch) c = u(rng);
                const int t = p.window(ch, 5);
                int a = 0;
                while (a < t - 1 && u(rng) < ch[a]) ++a;
                p.observe_window(ch, t, a, 15.0 + row * (t - 1));
            }
            for (int k = 0; k < 200; ++k) {
                float ch[5];
                for (float& c : ch) c = u(rng) < 0.3f ? 0.99f + 0.01f * u(rng) : u(rng);
                const int n = 1 + k % 5;
                for (int j = 0; j < n; ++j) {
                    ++asked;
                    if (p.may_verify(ch, j, n)) continue;
                    ++stops;
                    const int cut = p.window(ch, j);   // the drafts made before the stop
                    for (int r = 0; r < 20; ++r) {
                        float full[5];
                        std::copy(ch, ch + 5, full);
                        for (int i = j + 1; i < n; ++i) full[i] = r == 0 ? 1.0f : u(rng);
                        const int t = p.window(full, n);
                        sound = sound && t <= j + 1;
                        same = same && t == cut;
                    }
                    break;
                }
            }
        }
        std::printf("  (may_verify stopped %d of %d asks)\n", stops, asked);
        check(sound, "may_verify: a draft ruled out is in no window of any later chances");
        check(same, "may_verify: the window of the drafts made is the full window");
        check(stops > asked / 10, "may_verify: drafts are ruled out");
        DraftPolicy p(6);
        for (int i = 0; i < 100; ++i) {   // prose-like: a first draft at 0.6, a second at 0.45
            const float ch[5] = {0.6f, 0.45f, 0.45f, 0.45f, 0.45f};
            const int t = p.window(ch, 2);
            p.observe_window(ch, t, i % 5 < 3 ? std::min(1, t - 1) : 0, 16.0 + 4.0 * (t - 1));
        }
        const float lo[2] = {0.6f, 0.2f};
        check(p.window(lo, 2) <= 2 && !p.may_verify(lo, 1, 2), "may_verify: a weak second draft is not made");
        const float none[1] = {0.0f};
        check(!p.may_verify(none, 0, 0) && !p.may_verify(none, 5, 5), "may_verify: no draft past the drafts or the cap");
    }
    {   // an untimed policy ignores round times: the same outcomes give the same picks whatever the clock said
        OneRequest fast(8, 0.03, false), slow(8, 0.03, false);
        std::mt19937 rng(7);
        std::uniform_int_distribution<int> acc(0, 5);
        bool same = true;
        for (int i = 0; i < 300; ++i) {
            const int t = 2 + i % 6, a2 = std::min(acc(rng), t - 1), m = 3 + (i * 5) % 40;
            const bool lk = i % 3 == 0;
            fast.observe(lk, t, a2, m, 10.0 + 7.0 * t);
            slow.observe(lk, t, a2, m, 55.0 - 3.0 * t + (i % 11));
            const DraftPolicy::Pick x = fast.choose(t, 5 + i % 9, m), y = slow.choose(t, 5 + i % 9, m);
            same = same && x.lookup == y.lookup && x.t == y.t;
        }
        check(same, "untimed: the picks do not depend on the round times");
    }
    {   // resident vs spilled prior: on-card placement flattens unmeasured row cost; spilled matches the CPU-spilled shape
        DraftPolicy def(DraftPolicy::kMaxT), res(DraftPolicy::kMaxT, 0.03, true, 0.0);
        DraftPolicy spilled(DraftPolicy::kMaxT, 0.03, true, 0.45);
        bool exact = true;
        for (int t = 1; t <= DraftPolicy::kMaxT; ++t) exact = exact && def.cost_ms(t) == spilled.cost_ms(t);
        check(exact, "spill prior: spilled off-card share matches the CPU-spilled shape");
        check(res.cost_ms(1) == def.cost_ms(1) && res.cost_ms(8) < spilled.cost_ms(8),
              "spill prior: on-card placement has a flatter unmeasured row cost than spilled");
        const float block[4] = {0.78f, 0.50f, 0.81f, 0.97f};
        check(res.window(block, 4) > spilled.window(block, 4),
              "spill prior: non-monotonic block drafts take a wider window when resident");
        const int learned = run(res, 0.6f, 0.6f, 300, ds_cost);
        check(learned <= 3, "spill prior: measured round times still govern once observed");
    }
    {
        // observe_cost calibrates window cost ratios without altering drafter confidence bins.
        DraftPolicy p(16, 0.03, true, 0.0), cold(16, 0.03, true, 0.0);
        const double q0 = p.chance_rate(0.05f);
        cold.observe_cost(1, 12.0);
        p.observe_cost(1, 12.0);
        for (int i = 0; i < 24; ++i) {
            p.observe_cost(1, 12.0);
            p.observe_cost(3, 12.4);
            p.observe_cost(8, 13.1);
        }
        check(p.cost_ms(8) / p.cost_ms(1) < cold.cost_ms(8) / cold.cost_ms(1) &&
                  p.cost_ms(8) < p.cost_ms(1) * 1.25,
              "observe_cost: learns flat resident cost curve across early windows");
        check(p.chance_rate(0.05f) == q0, "observe_cost: leaves drafter confidence bins untouched");
    }
    {
        // rounds of a loop: plain 7 ms; drafted rounds commit `tok` tokens in `dms` ms (from round `cheap` on, `dms2`)
        const auto loop = [](DraftPolicy& p, int rounds, double tok, double dms, int cheap, double dms2, int& drafted) {
            bool before = false;
            drafted = 0;
            for (int i = 0; i < rounds; ++i) {
                const bool now = p.draft_next();
                const double ms = (i >= cheap ? dms2 : dms) * (now ? 1.0 : 0.0) + (now ? 0.0 : 7.0);
                p.observe_round(before, now, before ? 3 : 1, before && now ? (int) tok : 1, ms);
                if (now && i >= rounds / 2) ++drafted;
                before = now;
            }
        };
        DraftPolicy good(5);
        int d = 0;
        loop(good, 400, 2.0, 9.0, 1 << 30, 0.0, d);   // 0.22 tokens/ms against 0.14
        check(d > 190, "drafting that pays: drafts nearly every round");
        DraftPolicy bad(5);
        loop(bad, 800, 1.2, 9.5, 1 << 30, 0.0, d);    // 0.126 tokens/ms against 0.143
        check(d < 60, "drafting that loses: paused for most rounds");
        check(bad.plain_rate() > bad.drafting_rate(), "drafting that loses: measured below plain rounds");
        DraftPolicy turn(5);
        loop(turn, 2000, 1.2, 9.5, 400, 5.0, d);      // drafting gets cheap: 0.24 tokens/ms
        check(d > 900, "drafting that turns cheap: drafts again");
        DraftPolicy fixed(5, 0.03, false);
        loop(fixed, 100, 1.0, 50.0, 1 << 30, 0.0, d);
        check(d == 50, "untimed: always drafts");
    }
    {
        OneRequest full(DraftPolicy::kMaxT);
        DraftPolicy mixed(DraftPolicy::kMaxT, 0.03, true, 0.2);
        bool mono_full = true, mono_mixed = true;
        for (int t = 1; t <= DraftPolicy::kMaxT; ++t) {
            const double cf = full.cost_ms(t), cm = mixed.cost_ms(t);
            mono_full = mono_full && std::isfinite(cf) && cf > 0.0 && (t == 1 || cf > full.cost_ms(t - 1));
            mono_mixed = mono_mixed && std::isfinite(cm) && cm > 0.0 && (t == 1 || cm > mixed.cost_ms(t - 1));
        }
        check(mono_full && mono_mixed, "kShape covers 1..kMaxT with finite strictly increasing costs");
        const float zero[20] = {};
        check(full.window(zero, 20) == 1, "zero-acceptance drafts do not pick t >= 17");
        const double cost = full.cost_ms(DraftPolicy::kMaxT);
        full.observe(true, DraftPolicy::kMaxT + 32, DraftPolicy::kMaxT + 31, DraftPolicy::kSeries, 100.0);
        check(full.cost_ms(DraftPolicy::kMaxT) == cost, "a wider series leaves the calibrated costs alone");
        full.observe_cost(17, 40.0);
        bool finite_after = true;
        for (int t = 1; t <= DraftPolicy::kMaxT; ++t)
            finite_after = finite_after && std::isfinite(full.cost_ms(t)) && full.cost_ms(t) > 0.0;
        check(finite_after, "observe_cost(17, 40.0) keeps every cost finite and positive");
    }
    // 17. Cascade-3 on an RTX Spark N1X: 12.9 ms for a row alone, 39.9 ms for 16; a round of 16 + 1 + 1 + 1 rows takes 44 ms
    {
        using basalt::spec::own_window_ms;
        OneRequest p(DraftPolicy::kMaxT, 0.03, true, 0.0);
        for (int i = 0; i < 8; ++i) {
            p.observe(false, 1, 0, 0, own_window_ms(true, false, 12.9, 0.0));
            p.observe(true, 16, 15, 30, own_window_ms(true, false, 42.9, 3.0));
        }
        const double alone = p.cost_ms(16) / p.cost_ms(1);
        check(alone > 2.8 && alone < 3.4, "a lone window's time less its graph capture is its cost");
        for (int i = 0; i < 60; ++i) {   // a short match of 15 drafts, of which the first is right
            p.observe(true, 16, 1, 8, own_window_ms(false, false, 44.0, 0.0));
            for (int s = 0; s < 3; ++s) p.observe(false, 1, 0, 0, own_window_ms(false, false, 44.0, 0.0));
        }
        check(p.cost_ms(16) / p.cost_ms(1) > 2.8, "a shared round's time is not the cost of one slot's rows");
        check(p.choose(1, 15, 8).t <= 4, "... so a poor match gets a few rows, not all its drafts");
        check(own_window_ms(true, true, 12.9, 0.0) == 0.0, "a cold window teaches no cost");
    }
    // 18. costs far from the prior shape (64 rows at 6.9 times one row, where it says 9.8) stay known through 25 rounds of four slots
    {
        OneRequest p(DraftPolicy::kMaxT, 0.03, true, 0.0);
        for (int i = 0; i < 12; ++i) p.observe_cost(1, 12.9), p.observe_cost(16, 39.9), p.observe_cost(64, 88.5);
        const double one = p.cost_ms(1), some = p.cost_ms(16), wide = p.cost_ms(64);
        for (int i = 0; i < 100; ++i) p.observe(false, 1, 0, 0, 0.0);
        check(p.cost_ms(1) == one && p.cost_ms(16) == some && p.cost_ms(64) == wide, "rounds that teach no cost leave the learned ones");
        OneRequest untimed(DraftPolicy::kMaxT, 0.03, false, 0.0);
        untimed.observe(false, 1, 0, 0, 0.0);
        check(untimed.cost_ms(1) > 0.0, "an untimed policy goes on with the prior shape");
    }
    // 19. a returned file, then new code whose lookups have one token right, and the other way round
    for (const int match : {8, 16, 32}) {
        DraftPolicy alone = measured(), after = measured();
        DraftPolicy::LookupTrust a, file, code;
        const int rows_alone = reply(alone, a, 40, match, 1);
        const int copied = reply(after, file, 60, match, 63);
        const int rows_after = reply(after, code, 40, match, 1);
        std::printf("  (match %d: failing copies ran %d rows alone, %d after a rewrite)\n", match, rows_alone, rows_after);
        check(copied > 60 * 60, "a rewrite takes wide windows");
        check(rows_after <= rows_alone + 8, "failing copies after a rewrite cost what they cost alone");
        DraftPolicy first = measured();
        DraftPolicy::LookupTrust next, only;
        const int file_alone = reply(first, only, 20, match, 63), file_after = reply(after, next, 20, match, 63);
        std::printf("  (match %d: 20 windows of a rewrite ran %d rows alone, %d after failing copies)\n", match, file_alone, file_after);
        check(file_after >= file_alone - 8, "a rewrite after failing copies is as wide as alone");
    }
    // 20. measured on Qwen4: 15 rows 33.9 ms, 16 rows 38.1, 64 rows 66.4. The line through the first two guesses 240 ms for 64
    {
        const auto ms = [](int t) { return t <= 8 ? 15.0 + 1.1 * t : t < 16 ? 28.1 + (t - 9) : 38.1 + 0.59 * (t - 16); };
        DraftPolicy p(DraftPolicy::kMaxT, 0.03, true, 0.0);
        for (int i = 0; i < 80; ++i) p.observe_cost(1 + i % 16, ms(1 + i % 16));
        const float ch[7] = {0.95f, 0.9f, 0.9f, 0.9f, 0.8f, 0.8f, 0.8f};
        DraftPolicy::LookupTrust file, poor;
        int windows = 0, tokens = 0;
        for (; tokens < 2300; ++windows) {
            const DraftPolicy::Pick k = p.choose_window(ch, 7, 63, 40, file);
            if (k.lookup) p.observe(true, k.t, k.t - 1, 40, ms(k.t), file);
            else p.observe_window(ch, k.t, 4, ms(k.t));
            tokens += k.lookup ? k.t : 5;
        }
        std::printf("  (2,300 copied tokens in %d windows)\n", windows);
        check(windows < 50, "a rewrite does not stay in the narrow windows that pay");
        for (int i = 0; i < 80; ++i) p.observe_cost(1 + i % 16, ms(1 + i % 16));   // the wide size's cost is old again
        for (int i = 0; i < 6; ++i) p.observe(true, 16, 3, 40, 0.0, poor);
        check(p.choose_window(ch, 7, 63, 40, poor).t <= 16, "a copy that breaks often tries no wide window");
    }
    {   // 21. a rewrite and new code in turns, as two slots write them
        DraftPolicy p = measured(), q = measured();
        DraftPolicy::LookupTrust file, code, alone;
        int rows = 0, wide = 0;
        for (int i = 0; i < 40; ++i) {
            wide += reply(p, file, 1, 32, 63);
            rows += reply(p, code, 1, 32, 1);
        }
        check(rows <= reply(q, alone, 40, 32, 1) + 8, "at once: the rewrite does not lengthen the new code's failing copies");
        check(wide > 40 * 60, "at once: the new code does not narrow the rewrite's windows");
        check(DraftPolicy::lookup_rate(32, code) < 0.9 && DraftPolicy::lookup_rate(32, file) > 0.99, "at once: each learns its own rate");
        const double before = p.cost_ms(40);
        for (int i = 0; i < 20; ++i) p.observe(true, 40, 39, 32, 2.0 * wide_cost(40), file);
        check(p.cost_ms(40) > 1.2 * before, "what one request measures of the machine is for all of them");
    }
    {   // 22. a series beside sure drafts, as Qwen4 writes a table; the copies of the row before fail at every counter
        DraftPolicy p = measured();
        DraftPolicy::LookupTrust table;
        const float ch[4] = {0.99f, 0.99f, 0.99f, 0.99f};
        for (int i = 0; i < 40; ++i) p.observe(true, 16, 2, 16, wide_cost(16), table);
        const DraftPolicy::Pick first = p.choose_window(ch, 4, 63, DraftPolicy::kSeries, table);
        check(first.lookup && first.t >= 40, "a series takes a wide window whatever short copies earned");
        for (int i = 0; i < 2; ++i) p.observe(true, 48, 47, DraftPolicy::kSeries, wide_cost(48), table);
        check(p.choose_window(ch, 4, 63, DraftPolicy::kSeries, table).t == 64, "and all of it once it has held");
        for (int i = 0; i < 3; ++i) p.observe(true, 64, 0, DraftPolicy::kSeries, wide_cost(64), table);
        const DraftPolicy::Pick after = p.choose_window(ch, 4, 63, DraftPolicy::kSeries, table);
        check(!after.lookup || after.t < 32, "a series that keeps breaking takes no wide window");
        check(DraftPolicy::lookup_rate(16, table) < 0.8 && DraftPolicy::lookup_rate(40, table) > 0.9, "and copies keep their own rates");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
