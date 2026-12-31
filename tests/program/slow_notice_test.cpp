// tests/program/slow_notice_test.cpp - the rule behind "Emerald is N times slower than usual" (slow_notice.hpp), with a made-up
// clock and made-up figures of the operating system: a stuck GPU clock gives one notice that ends with the speed's return, and
// everything that makes a reply slow for another reason gives none.
#include "slow_notice.hpp"

#include <cstdio>

using namespace basalt::program::serve;
using basalt::platform::GpuUsage;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

constexpr uint64_t MiB = 1ull << 20;

/// An engine, its laptop and its clock.
struct Laptop {
    SlowNotice rule;
    SlowNotice::Time now{std::chrono::hours(1)};
    GpuUsage gpu{24000 * MiB, 400 * MiB, 0, 0, false};
    bool known = true;
    double others = 0;     ///< the share of the time the GPU works for other programs
    double busy = 0.95;    ///< the share of a window the GPU works for the engine
    int changes = 0, readings = 0;

    void pass(double ms) {
        now += std::chrono::duration_cast<SlowNotice::Time::duration>(std::chrono::duration<double, std::milli>(ms));
        gpu.all_ms += ms * others;
    }
    void window(double ms, int rows = 1, int64_t depth = 1000, bool alone = true, bool cold = false) {
        pass(ms);
        gpu.own_ms += ms * busy;
        gpu.all_ms += ms * busy;
        changes += rule.on_window({now, ms, rows, depth, alone, cold}, [&](GpuUsage& u) { ++readings; u = gpu; return known; });
    }
    void reply(double seconds, double ms, int rows = 1, int64_t depth = 1000, bool alone = true) {
        for (double t = 0; t < seconds * 1000; t += ms) window(ms, rows, depth, alone);
    }
    bool said() const { return rule.times_slower() > 0; }
};

/// A laptop whose replies have run at their usual 15 ms a window for three minutes.
Laptop used() {
    Laptop l;
    l.reply(180, 15);
    CHECK(!l.said() && l.changes == 0);
    return l;
}

void a_stuck_clock() {
    Laptop l = used();
    l.reply(8, 75);
    CHECK(!l.said());                          // not yet long enough
    l.reply(120, 75);
    CHECK(l.said() && l.changes == 1);         // once, however long it lasts
    CHECK(l.rule.times_slower() == 5);
    l.reply(30, 15);                           // the speed is back: the notice goes
    CHECK(!l.said() && l.changes == 2);
    l.reply(600, 150);                         // and comes again; the slow windows did not become the usual ones
    CHECK(l.changes == 3 && l.rule.times_slower() == 10);
    l.reply(60, 40);                           // better, but not what it was: the notice stays
    CHECK(l.said() && l.changes == 3);
}

/// The clock is well again without a restart, and the replies are short ones as before.
void short_replies_end_the_notice() {
    Laptop l = used();
    l.reply(5, 15);
    l.reply(60, 150);
    CHECK(l.said() && l.changes == 1);
    for (int i = 0; i < 5; ++i) {
        l.pass(60000);
        l.reply(6, 150);
    }
    CHECK(l.said() && l.changes == 1);
    for (int i = 0; i < 5; ++i) {
        l.pass(60000);
        l.reply(6, 15);
    }
    CHECK(!l.said() && l.changes == 2);
    for (int n = 0; n < 60; ++n) {                 // a lesson that began before the notice does not end it
        Laptop m = used();
        for (int i = 0; i < 600 + 20 * n; ++i) m.pass(6), m.window(15);   // the CPU's part of a window is not in its time
        for (int i = 0; i < 200; ++i) m.pass(60), m.window(150);
        CHECK(m.said() && m.changes == 1);
    }
}

/// What ran beside other work teaches nothing, also when it is all there was.
void company_does_not_teach() {
    Laptop l;
    l.reply(600, 150, 1, 1000, false);
    l.reply(30, 15);
    l.reply(30, 150);
    CHECK(l.said());
}

/// Ordinary use: no reply lasts ten seconds until the clock is stuck.
void short_replies_teach_too() {
    for (const double seconds : {0.5, 6.0, 9.5}) {
        Laptop l;
        for (int i = 0; i < 200; ++i) {
            l.window(20, 1, 1000, false);          // a reply's first window counts as not alone
            l.reply(seconds, 15);
            l.pass(60000);
        }
        CHECK(!l.said() && l.changes == 0);
        l.window(200, 1, 1000, false);
        l.reply(60, 150);
        CHECK(l.said() && l.changes == 1 && l.rule.times_slower() == 10);
    }
    Laptop l;                                      // short replies that are slow do not become the usual ones
    for (int i = 0; i < 100; ++i) {
        l.window(i < 30 ? 15 : 150, 1, 1000, false);
        l.reply(6, i < 30 ? 15 : 150);
        l.pass(60000);
    }
    CHECK(!l.said());
    l.reply(60, 150);
    CHECK(l.said());
}

/// The clock sticks while nobody writes, and the next chat has a depth or a number of rows that was never seen.
void an_unknown_kind_does_not_learn_a_stuck_clock() {
    Laptop l = used();
    l.reply(60, 150, 1, 10000);
    CHECK(!l.said());                              // nothing to compare with
    l.reply(60, 150, 1, 1000);
    CHECK(l.said() && l.changes == 1);
    for (int i = 0; i < 5; ++i) {
        l.reply(30, 150, 1, 10000);
        l.reply(30, 170, 3, 1000);
        l.reply(30, 150, 1, 1000);
    }
    CHECK(l.said() && l.changes == 1);             // still stuck: not one word more
    l.reply(30, 18, 1, 10000);                     // well again, seen in a depth nobody knows: no slower than a short chat
    CHECK(!l.said() && l.changes == 2);

    Laptop d;                                      // the long chat first, then the short one
    d.reply(180, 20, 1, 10000);
    d.reply(60, 75, 1, 1000);
    d.reply(60, 100, 1, 10000);
    CHECK(d.said() && d.changes == 1);
    d.reply(60, 75, 1, 1000);
    CHECK(d.said() && d.changes == 1);

    Laptop w;                                      // only wide windows are known: a narrow one costs less, also when it is slow
    w.reply(180, 104, 64);
    w.reply(60, 520, 64);
    CHECK(w.said());
    w.reply(60, 75);
    CHECK(w.said() && w.changes == 1);

    Laptop m = used();                             // half of what teaches was usual, the rest came from the stuck clock
    m.reply(2, 15);
    for (int i = 0; i < 10; ++i) {
        m.reply(25, 15);
        m.reply(4, 100, 1, 10000);
        m.pass(60000);
    }
    m.reply(30, 100, 1, 1000);
    CHECK(m.said());
    m.reply(60, 100, 1, 10000);
    CHECK(m.said() && m.changes == 1);

    for (const int64_t deep : {40000, 100000, 200000}) {   // a long chat is no excuse: it costs a third more there, not five times
        Laptop c = used();
        c.reply(60, 100, 1, deep);
        CHECK(!c.said());                          // (nothing to compare with)
        c.reply(60, 75);
        CHECK(c.said() && c.changes == 1);
        c.reply(60, 100, 1, deep);
        CHECK(c.said() && c.changes == 1);         // still stuck: it does not run "at its usual speed again"
    }
}

/// What is healthy there is learned: medians of Cascade-3 (rows) and a chat that is deep from its first word.
void a_healthy_unknown_kind_is_learned() {
    Laptop l = used();
    l.reply(60, 104, 64);
    l.reply(60, 40, 1, 100000);
    CHECK(!l.said() && l.changes == 0);
    l.reply(60, 520, 64);
    CHECK(l.said());
    l.reply(60, 40, 1, 100000);
    CHECK(!l.said());
    l.reply(60, 200, 1, 100000);
    CHECK(l.said());
}

void three_times_slower_is_not_enough() {
    Laptop l = used();
    l.reply(300, 45);
    CHECK(!l.said());
    for (int i = 0; i < 3000; ++i) l.window(i % 5 == 0 ? 15 : 150);   // nor is one that is slow four windows of five
    CHECK(!l.said() && l.changes == 0);
}

void moved_memory() {
    Laptop l = used();
    l.gpu.gpu_bytes -= 1800 * MiB;             // a part of the engine's GPU memory went to Windows' RAM
    l.gpu.host_bytes += 1800 * MiB;
    l.reply(120, 90);
    CHECK(!l.said() && l.changes == 0);        // hibernating is not the advice for that
    for (int n = 0; n < 20; ++n) {             // moved in the middle of a lesson, between two replies: not yet a usual state
        Laptop m = used();
        m.reply(0.5 * n, 15);
        m.gpu.host_bytes += 1800 * MiB;
        m.window(20, 1, 1000, false);
        m.reply(1, 15);
        m.reply(60, 90);
        CHECK(!m.said());
    }
    for (const bool short_replies : {false, true}) {   // moved, then first a chat of a depth nobody knows, as slow as the rest:
        Laptop m = used();                             // a lesson that teaches no usual speed does not make this memory usual
        m.gpu.host_bytes += 1800 * MiB;
        for (int n = 0; n < (short_replies ? 4 : 1); ++n) {
            if (short_replies) m.window(200, 1, 10000, false);
            m.reply(short_replies ? 6 : 30, 150, 1, 10000);
            if (short_replies) m.pass(60000);
        }
        m.reply(60, 150);
        CHECK(!m.said());
    }
}

void beside_other_work() {
    Laptop l = used();
    l.reply(60, 150, 1, 1000, false);          // a long prompt read beside the reply, a video, a second reply: ten times slower
    CHECK(!l.said());
    for (int i = 0; i < 300; ++i) {            // a second reply that comes and goes
        l.reply(3, 150);
        l.window(150, 1, 1000, false);
    }
    CHECK(!l.said() && l.changes == 0);
    l.reply(30, 15);
    l.reply(30, 75);                           // what ran beside it did not become the usual speed
    CHECK(l.said());
}

void the_first_picture() {
    Laptop l = used();
    l.pass(3000);                              // the encoder's weights come into page-locked RAM, the picture is read
    l.gpu.host_bytes += 3300 * MiB;
    l.window(400, 1, 2000, false);
    l.window(300, 1, 2000, true, true);        // and new graphs are captured
    l.reply(60, 16, 1, 2000);
    CHECK(!l.said() && l.changes == 0);
    l.reply(60, 80, 1, 2000);                  // the weights are not what moved much later: they keep no notice back
    CHECK(l.said());
}

void a_game() {
    Laptop l = used();
    l.others = 0.8;                            // it takes four fifths of the GPU's time
    l.busy = 0.2;
    l.reply(120, 75);
    CHECK(!l.said());
    l.busy = 0.7;                              // the same where the shares add up to more than the time
    l.reply(120, 75);
    CHECK(!l.said() && l.changes == 0);
}

void on_battery() {
    Laptop l = used();
    l.gpu.on_battery = true;
    l.reply(120, 90);
    CHECK(!l.said() && l.changes == 0);
}

void the_first_minute() {
    Laptop l;
    l.reply(30, 200);                          // experts still find their places
    l.reply(300, 15);
    CHECK(!l.said() && l.changes == 0);
    Laptop m;
    m.reply(5, 15);
    m.reply(50, 100);
    CHECK(!m.said() && m.readings == 0);
}

void the_cpu_or_the_disk_is_slow() {
    Laptop l = used();
    l.busy = 0.2;                              // the GPU waits for something else
    l.reply(120, 90);
    CHECK(!l.said());
}

void a_long_conversation() {
    Laptop l = used();
    for (int64_t d = 1000; d < 250000; d += 1000) l.reply(2, 15 * (1 + d / 50000.0), 1, d);   // six times slower at its end
    CHECK(!l.said() && l.changes == 0);
    l.reply(60, 15 * 6, 1, 249000);
    CHECK(!l.said());
    Laptop w = used();
    w.reply(60, 90, 48);                       // wide windows of copied text take longer, and nobody has seen one before
    CHECK(!w.said());
}

void short_slow_spells() {
    Laptop l = used();
    for (int i = 0; i < 20; ++i) {
        l.reply(6, 100);                       // something for a few seconds now and then
        l.reply(12, 15);
    }
    CHECK(!l.said());
    for (int i = 0; i < 20; ++i) {             // short replies with pauses: no block is ever full
        l.reply(4, 100);
        l.pass(60000);
    }
    CHECK(!l.said() && l.changes == 0);
}

void no_figures() {
    Laptop l;
    l.known = false;                           // Linux, or a Windows that does not say
    l.reply(180, 15);
    l.reply(120, 150);
    CHECK(!l.said() && l.changes == 0);
}

void it_costs_little() {
    Laptop l = used();
    const int before = l.readings;
    l.reply(100, 10);
    CHECK(l.readings - before <= 22);          // two readings a block, not one a window
}

/// Windows that capture a graph, or that have no time of their own, fill no block: a second and a half of slow ones among them is no notice.
void cold_windows_do_not_fill_a_block() {
    for (const double own : {400.0, 0.0}) {
        Laptop l = used();
        l.pass(6000);
        for (int i = 0; i < 100; ++i) {            // 7.5 s of slow windows in 47.5 s
            l.window(75);
            if (own > 0) {
                l.window(own, 1, 1000, true, true);
            } else {
                l.gpu.own_ms += 400 * l.busy, l.gpu.all_ms += 400 * l.busy;
                l.pass(400);
                l.window(0);
            }
        }
        CHECK(!l.said() && l.changes == 0);
        l.reply(3, 75);                            // with these it is ten seconds
        CHECK(l.said() && l.changes == 1);
    }
}

/// Nor do they end one: on Cascade-3 a new number of rows captures a graph every few seconds, also while the clock is stuck.
void cold_windows_do_not_end_a_block() {
    for (const double seconds : {0.3, 3.0, 9.0}) {
        Laptop l = used();
        l.pass(60000);
        l.window(75, 1, 1000, true, true);     // a reply's first window: the pause before it is not the next block's
        for (double t = 0; t < 30; t += seconds) {
            l.reply(seconds, 75);
            l.window(75, 1, 1000, true, true);
        }
        CHECK(l.said() && l.changes == 1);
    }
}

/// A lesson that starts right after judge() records the block's end host_bytes, not the stale start-of-block reading.
void lesson_takes_end_host_bytes_after_judge() {
    Laptop l;
    l.gpu.host_bytes = 2200 * MiB;             // encoder weights sitting in RAM at the start
    l.reply(180, 15);                          // learns 15 ms, host_bytes_ = 2200 MiB
    while (!l.said()) l.window(150);           // fire notice -> clears block_ and lesson_
    while (l.said()) l.window(15);             // end notice -> take_lesson clears lesson_ (block_ still has 667 windows)
    l.pass(6000);                              // > kPauseMs -> next window clears block_ so block_ and lesson_ start aligned
    // Start a fresh 10 s block while host_bytes is still 2200 MiB, then release weights mid-block.
    l.window(15);                              // window #1: block_ begins at 2200 MiB, lesson_ begins at 2200 MiB
    l.gpu.host_bytes = 400 * MiB;
    for (int i = 0; i < 666; ++i) l.window(15); // window #667: lesson_ finishes (10005 ms) and clears; block_ is at 9990 ms
    l.window(15);                              // window #668: block_ judges (end=400 MiB) and starts the new lesson here!
    for (int i = 0; i < 666; ++i) l.window(15); // complete ONLY that single post-judge lesson (host_bytes_ -> 400 MiB)
    // Now another program pushes 1,800 MiB of model memory into shared RAM (400 -> 2200 MiB) and slows replies >4x.
    // Without the end_usage fix, the post-judge lesson kept stale 2200 MiB and this fires a false stuck-clock alert.
    const int before = l.changes;
    l.gpu.host_bytes = 2200 * MiB;
    l.reply(30, 150);                          // moved memory, NOT a stuck clock -> must stay silent
    CHECK(!l.said() && l.changes == before);
}

}  // namespace

int main() {
    a_stuck_clock();
    short_replies_teach_too();
    short_replies_end_the_notice();
    company_does_not_teach();
    an_unknown_kind_does_not_learn_a_stuck_clock();
    a_healthy_unknown_kind_is_learned();
    three_times_slower_is_not_enough();
    moved_memory();
    beside_other_work();
    the_first_picture();
    a_game();
    on_battery();
    the_first_minute();
    the_cpu_or_the_disk_is_slow();
    a_long_conversation();
    short_slow_spells();
    no_figures();
    it_costs_little();
    cold_windows_do_not_fill_a_block();
    cold_windows_do_not_end_a_block();
    lesson_takes_end_host_bytes_after_judge();
    if (g_fail == 0) std::printf("slow_notice_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
