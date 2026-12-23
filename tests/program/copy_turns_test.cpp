// tests/program/copy_turns_test.cpp - how often a slot that copies text runs beside slots that write (CPU): rounds of a made-up
// clock, with the round times measured on the N1X.
#include "program/serve/copy_turns.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {
using basalt::program::serve::CopySplit;
using basalt::program::serve::CopyTurns;
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

struct Run {
    double writer = 0.0;   // a writer's part of the speed it has without the copiers
    double copier = 0.0;   // a copier's tokens over a writer's
    int in_a_row = 0;      // the most rounds in a row without the copiers
};
// `rounds` rounds of a server: `plain` ms a round without the copiers, `wide` ms with them
Run run(CopyTurns& t, int writers, int copiers, double plain, double wide, double copied, double written, int rounds, bool measured = true,
        int hiccup = -1) {
    if (measured)
        for (int i = 0; i < 5; ++i) t.observe_plain(writers, plain);
    double ms = 0.0, copy = 0.0, wrote = 0.0;
    int waited = 0;
    Run r;
    for (int i = 0; i < rounds; ++i) {
        const bool w = t.wait(writers, copiers, copied / written);
        waited = w ? waited + 1 : 0;
        r.in_a_row = std::max(r.in_a_row, waited);
        const double took = (w ? plain : wide) + (i == hiccup ? 2000.0 : 0.0);
        if (w) {
            t.observe_plain(writers, took);
            t.observe_without(writers, copiers);
        } else {
            t.observe_with(writers, copiers, took);
            copy += copied;
        }
        if (i != hiccup) ms += took;
        wrote += written;
    }
    r.writer = wrote / ms / (written / plain);
    r.copier = copy / wrote;
    return r;
}

// When `writers` replies of `need` tokens and a copy of 2,300 tokens (16 a round beside them, 64 in 90 ms alone) have ended, in ms
struct Ends {
    double writers = 0.0, copy = 0.0;
};
Ends ends(bool turns, int writers, double plain, double wide, int need) {
    CopyTurns t;
    for (int i = 0; i < 5; ++i) t.observe_plain(writers, plain);
    Ends e;
    double ms = 0.0;
    for (int copy = 2300; need > 0 || copy > 0;) {
        if (need > 0 && copy > 0 && turns && t.wait(writers, 1, 16.0)) {
            ms += plain;
            t.observe_plain(writers, plain);
            t.observe_without(writers, 1);
        } else if (need > 0 && copy > 0) {
            ms += wide;
            copy -= 16;
            if (turns) t.observe_with(writers, 1, wide);
        } else if (copy > 0) {
            ms += 90.0;
            copy -= 64;
        } else {
            ms += plain;
        }
        if (need > 0 && --need == 0) e.writers = ms;
        if (copy <= 0 && e.copy == 0.0) e.copy = ms;
    }
    return e;
}
}  // namespace

int run_copy_turns_test() {
    {   // Cascade-3: a round of three writers takes 22.6 ms, one with a copier's 16 rows 46 ms
        CopyTurns t;
        const Run r = run(t, 3, 1, 22.6, 46.0, 16, 1, 1000);
        std::printf("     3 writers, 1 copier: a writer keeps %.2f of its speed, the copier gets %.1f times a writer's tokens\n", r.writer, r.copier);
        check(r.writer > 0.73 && r.writer < 0.78, "three writers beside a copier keep three quarters of their speed (without turns: half)");
        check(r.copier > 4.0, "the copier stays well ahead of them");
    }
    {
        CopyTurns t;
        const Run r = run(t, 1, 1, 13.0, 42.0, 16, 1, 1000);
        check(r.writer > 0.64 && r.writer < 0.70 && r.copier > 2.0, "one writer beside a copier keeps two thirds");
    }
    {
        CopyTurns t;
        const Run r = run(t, 1, 2, 13.0, 60.0, 16, 1, 1000);
        check(r.writer > 0.48 && r.writer < 0.53 && r.copier > 2.0, "one writer beside two copiers keeps half, and they stay ahead of it");
    }
    {   // where a wide window costs little nobody waits
        CopyTurns t;
        const Run r = run(t, 3, 1, 30.0, 38.0, 16, 1, 1000);
        check(r.in_a_row == 0 && r.copier == 16.0, "a round that costs the writers less than their due holds nobody back");
    }
    {   // a copier that would fall behind the writers does not wait, whatever its window costs
        CopyTurns t;
        const Run r = run(t, 3, 1, 10.0, 500.0, 16, 4, 1000);
        check(r.copier >= 1.0 && r.in_a_row == 3, "a copier never falls behind the writers");
    }
    {   // the writers' round is measured first, where none ran before the copier
        CopyTurns t;
        const Run r = run(t, 3, 1, 22.6, 46.0, 16, 1, 1000, false);
        check(r.writer > 0.73 && r.writer < 0.78, "with no round of the writers measured before, the first ones are");
    }
    {   // ... and when no round can be (every one holds a lookup window), nobody waits for it for ever
        CopyTurns t;
        int waits = 0;
        for (int i = 0; i < 100; ++i)
            if (t.wait(3, 1, 16.0)) {
                ++waits;
                t.observe_without(3, 1);
            } else {
                t.observe_with(3, 1, 46.0);
            }
        check(waits > 0 && waits <= 8, "the measurement is given up after a few rounds");
    }
    {
        CopyTurns t;
        const Run r = run(t, 3, 1, 22.6, 46.0, 16, 1, 400, true, 100);
        check(r.in_a_row <= 15 && r.writer < 0.80 && r.copier > 3.5, "one round of two seconds does not hold the copier back for long");
    }

    // The turns spread the copy's wide rounds out and save none of them: a reply shorter than the copy ends sooner, one that
    // outlasts it ends when it would have ended without turns, and the copy ends later.
    for (const int writers : {3, 1}) {
        const double plain = writers == 3 ? 22.0 : 13.0, wide = writers == 3 ? 46.0 : 43.0;
        const Ends s0 = ends(false, writers, plain, wide, 150), s1 = ends(true, writers, plain, wide, 150);
        const Ends l0 = ends(false, writers, plain, wide, 1200), l1 = ends(true, writers, plain, wide, 1200);
        std::printf("     %d writing: 150 tokens end after %.1f s, without turns %.1f; 1,200 after %.1f, without %.1f; the copy beside those after %.1f, without %.1f\n",
                    writers, s1.writers / 1000, s0.writers / 1000, l1.writers / 1000, l0.writers / 1000, l1.copy / 1000, l0.copy / 1000);
        check(s1.writers < 0.75 * s0.writers, "replies shorter than the copy end sooner with turns");
        check(std::abs(l1.writers / l0.writers - 1.0) < 0.01, "replies that outlast the copy end at the same time with turns and without");
        check(l1.copy > 1.8 * l0.copy, "the copy beside them takes about twice as long");
    }

    // which slots copy
    const auto same = [](const CopySplit& s, std::vector<int> c, std::vector<int> w) { return s.copying == c && s.writing == w; };
    check(same(CopyTurns::split({1, 16, 1, 1}, {90, 20, 90, 90}, {false, true, false, false}), {1}, {0, 2, 3}), "the slot whose windows keep 16 tokens copies");
    check(same(CopyTurns::split({16, 16}, {20, 20}, {true, true}), {}, {}), "slots that all copy share the rounds as before");
    check(same(CopyTurns::split({40}, {20}, {true}), {}, {}), "a slot alone never waits");
    check(same(CopyTurns::split({1, 16, 1}, {90, 20, 90}, {false, false, false}), {}, {}), "past the text it copied a slot writes like the others");
    check(same(CopyTurns::split({1, 3, 1.5}, {90, 90, 90}, {true, true, true}), {}, {}), "a reply that repeats a name now and then does not copy");
    check(same(CopyTurns::split({1, 9}, {1, 60}, {false, true}), {}, {}), "a slot that just started is no measure for the others");
    check(CopyTurns::split({1, 16, 2, 12}, {9, 9, 9, 9}, {false, true, false, true}).ratio == 6.0, "the slowest copier against the fastest writer");
    check(CopyTurns::owed(3, 1) == 0.75 && CopyTurns::owed(7, 1) == 0.875 && CopyTurns::owed(2, 2) == 0.5 &&
              CopyTurns::owed(1, 1) == 2.0 / 3.0 && CopyTurns::owed(1, 2) == 0.5, "the writers' due is their share of the slots, one writer counted as two");
    std::printf("%s: %d failures\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
