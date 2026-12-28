// table_loan_test - an n-gram table's last rows in device memory nobody else wants (ngram::TableLoan): what is filled and in
// which order, what a take gives back and what it leaves alone, that no reader's rows go while it holds them, and that the
// bytes held are counted at every moment.  A device of numbers, no GPU.
#include "basalt/core/lent_memory.hpp"
#include "basalt/ngram/table_loan.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {
using basalt::core::LentAsk;
using basalt::ngram::LoanOps;
using basalt::ngram::LoanOptions;
using basalt::ngram::TableLoan;

int failures = 0;
void check(const std::string& what, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

constexpr uint64_t MiB = 1ull << 20;
constexpr uint32_t kRow = 72;
constexpr uint64_t kRows = 10 * MiB / kRow + 5;   // ten pieces of 1 MiB and a short eleventh
constexpr uint64_t kBytes = kRows * kRow;

struct Fake {
    std::atomic<int64_t> free{0};
    std::atomic<int64_t> hidden{0};   // taken, and in the free memory only after a look
    std::atomic<int64_t> lent{0};
    std::atomic<int64_t> host{1 << 30};   // what the host can commit
    int64_t growth = 0;                   // and what it can add to that
    int64_t host_keep = 4 * (int64_t) MiB;
    std::set<uint64_t> backed;
    std::vector<uint64_t> filled, dropped;
    std::atomic<int> settled{0};
    std::thread::id owner = std::this_thread::get_id();
    bool settles = true;       // whether waiting for the device works
    bool host_counts = false;  // what the device holds is taken off the host too, as Windows does
    bool fill_ok = true;
    std::function<void()> while_filling;

    bool drops = true;         // whether the driver takes memory back
    bool counted_late = false; // the driver counts what the loan takes with the next work only
    std::atomic<int64_t> most{0};   // the most anybody could have read as free, the lent bytes with it
    void watch() { most = std::max(most.load(), free + lent); }

    LoanOps ops() {
        LoanOps o;
        o.enter = [] {};
        o.back = [this](uint64_t off, uint64_t n) {
            if (!backed.insert(off).second) {   // memory a failed drop left there
                watch();
                return true;
            }
            (counted_late ? hidden : free) += counted_late ? (int64_t) n : -(int64_t) n;
            if (host_counts) host -= (int64_t) n;
            watch();
            return true;
        };
        o.fill = [this](uint64_t off, uint64_t) {
            filled.push_back(off);
            free -= hidden.exchange(0);   // work reached the device
            if (while_filling) while_filling();
            return fill_ok;
        };
        o.drop = [this](uint64_t off, uint64_t n) {
            watch();
            if (!drops) return false;
            if (backed.erase(off) != 1) check("a piece that has no memory was dropped", false);
            dropped.push_back(off);
            free += (int64_t) n;
            if (host_counts) host += (int64_t) n;
            watch();
            return true;
        };
        o.free_bytes = [this] { return (uint64_t) std::max<int64_t>(0, free); };
        o.host_free = [this] { return (uint64_t) std::max<int64_t>(0, host); };
        o.host_room = [this](uint64_t n, uint64_t) {
            const int64_t lacks = (int64_t) n + host_keep - host;
            if (lacks > growth) return false;
            if (lacks > 0) {
                growth -= lacks;
                host += lacks;
            }
            return true;
        };
        o.look = [this] {
            free -= hidden;
            hidden = 0;
        };
        o.settle = [this] {   // it would end the capture of a graph the owner has open, and wait for work that waits for the owner
            if (std::this_thread::get_id() != owner) check("another thread than the owner waited for the device", false);
            ++settled;
            return settles;
        };
        o.lent = [this](int64_t d) {
            lent += d;
            watch();
        };
        o.rest = [] {};
        return o;
    }
};

LoanOptions options() {
    LoanOptions o;
    o.piece = MiB;
    o.keep = 4 * MiB;
    o.least = 4 * MiB;
    o.slack = MiB;
    o.host_keep = 4 * MiB;
    o.host_low = 2 * MiB;
    o.host_least = MiB;
    o.calm_s = 0;
    o.host_calm_s = 0;
    o.take_s = 0;
    o.others_fall = MiB;
    o.others_room = 4 * MiB;
    o.own_s = 0;
    return o;
}

uint32_t row_at(uint64_t off) { return (uint32_t) ((off + kRow - 1) / kRow); }

void fills_from_the_end() {
    Fake f;
    f.free = 64 * (int64_t) MiB;
    TableLoan loan(kRows, kRow, options(), f.ops());
    check("nothing is held before a fill", loan.first_row() == kRows && loan.held_bytes() == 0);
    check("a piece is filled", loan.fill_next());
    check("the last, short piece first", f.filled.size() == 1 && f.filled[0] == 10 * MiB && loan.first_row() == row_at(10 * MiB));
    check("a row that starts before the piece is not in it", (uint64_t) loan.first_row() * kRow >= 10 * MiB);
    while (loan.fill_next()) {}
    check("then all of it", loan.full() && loan.held_bytes() == kBytes && f.lent == (int64_t) kBytes && f.filled.back() == 0);
}

void leaves_the_margin() {
    Fake f;
    f.free = 9 * (int64_t) MiB;   // the margin of 4, twice the slack of 1: three pieces fit, the short one among them
    TableLoan loan(kRows, kRow, options(), f.ops());
    while (loan.fill_next()) {}
    check("filled down to the margin", f.free >= 6 * (int64_t) MiB && f.free < 7 * (int64_t) MiB && loan.first_row() == row_at(8 * MiB));
    loan.want(MiB, LentAsk::Take);
    check("a take the margin covers takes nothing back", f.dropped.empty());
    f.free -= (int64_t) MiB;
    loan.want(4 * MiB, LentAsk::Take);   // 5.x free, 4 taken, 4 stay: 3 lack, and the slack
    f.free -= 4 * (int64_t) MiB;
    check("a larger one takes the lowest pieces, all that are there", f.dropped == std::vector<uint64_t>({8 * MiB, 9 * MiB, 10 * MiB}));
    check("and the rows are the SSD's again", loan.first_row() == kRows && loan.held_bytes() == 0 && f.lent == 0);
}

void gives_in_pieces() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    TableLoan loan(kRows, kRow, options(), f.ops());
    while (loan.fill_next()) {}
    check("the whole table with 6 MiB left", loan.full());
    const int settled = f.settled;
    loan.want(3 * MiB, LentAsk::Take);
    f.free -= 3 * (int64_t) MiB;
    check("one MiB short: two pieces go, the first ones", f.dropped == std::vector<uint64_t>({0, MiB}) && loan.first_row() == row_at(2 * MiB));
    check("the device was waited for", f.settled > settled);
    check("the margin is there after the take", f.free >= 4 * (int64_t) MiB);
    check("no filling back into the slack", !loan.fill_next());
    f.free += 3 * (int64_t) MiB;
    check("filled again once memory is free", loan.fill_next() && loan.fill_next() && loan.full());
    loan.want(2 * MiB, LentAsk::Refused);
    check("a refused take gives whatever is free", f.dropped.size() == 5 && loan.first_row() == row_at(3 * MiB));
}

void said_ahead() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    TableLoan loan(kRows, kRow, options(), f.ops());
    while (loan.fill_next()) {}   // 6 MiB left
    loan.want(5 * MiB, LentAsk::Ready);
    const size_t given = f.dropped.size();
    for (int i = 0; i < 5; ++i) {
        loan.want(MiB, LentAsk::Take);
        f.free -= (int64_t) MiB;
    }
    check("a take said ahead is given back once, not a part at a time", given > 0 && f.dropped.size() == given && f.free >= 4 * (int64_t) MiB);
}

void waits_for_a_prompt() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    TableLoan loan(kRows, kRow, options(), f.ops());
    {
        const TableLoan::Fetching fetching(loan);
        loan.start();
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        check("nothing is filled while a prompt reads from the SSD", f.filled.empty());
    }
    for (int i = 0; i < 200 && !loan.full(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    check("and it is afterwards", loan.full());
}

void a_take_during_a_fill() {
    Fake f;
    f.free = 64 * (int64_t) MiB;
    TableLoan loan(kRows, kRow, options(), f.ops());
    for (int i = 0; i < 3; ++i) loan.fill_next();   // from 8 MiB on
    f.while_filling = [&] {
        f.free = 4 * (int64_t) MiB;
        loan.want(MiB, LentAsk::Take);   // two pieces: 8 and 9
        f.while_filling = nullptr;
    };
    check("the piece being filled is given back too", !loan.fill_next());
    check("no hole in what is held", loan.first_row() == row_at(10 * MiB) && f.backed == std::set<uint64_t>({10 * MiB}) &&
                                         loan.held_bytes() == kBytes - 10 * MiB && f.lent == (int64_t) (kBytes - 10 * MiB));
    f.free = 64 * (int64_t) MiB;
    f.fill_ok = false;
    check("a piece that was not read is no piece", !loan.fill_next() && loan.first_row() == row_at(10 * MiB) && f.backed.size() == 1);
}

void the_host_is_short() {
    Fake f;
    f.free = 64 * (int64_t) MiB;
    f.host = 5 * (int64_t) MiB;
    TableLoan loan(kRows, kRow, options(), f.ops());
    check("a piece that leaves the host its part", loan.fill_next() && loan.fill_next());
    f.host = 4 * (int64_t) MiB;
    check("and none that does not", !loan.fill_next());
    loan.ease();
    check("nothing goes back while the host has enough", f.dropped.empty());
    f.host = MiB;   // under 2: back to 4
    const uint64_t held = loan.held_bytes();
    loan.ease();
    check("pieces go back when it is short", !f.dropped.empty() && loan.held_bytes() < held);
}

void a_take_from_the_margin() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    LoanOptions o = options();
    o.least = 2 * MiB;
    TableLoan loan(kRows, kRow, o, f.ops());
    while (loan.fill_next()) {}   // 6 MiB left
    loan.want(3 * MiB, LentAsk::Take);
    f.free -= 3 * (int64_t) MiB;
    check("a take may leave less free than a filling does", loan.full());
    loan.want(2 * MiB, LentAsk::Take);
    f.free -= 2 * (int64_t) MiB;
    check("down to its own floor", !loan.full() && f.free >= 2 * (int64_t) MiB);
    f.dropped.clear();
    loan.ease();
    check("nothing goes back at that", f.dropped.empty());
    f.free = MiB / 2;
    loan.ease();
    check("another program's memory comes out of the table too", !f.dropped.empty() && f.free >= 2 * (int64_t) MiB);
}

void other_programs_take() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    LoanOptions o = options();
    o.least = 2 * MiB;
    TableLoan loan(kRows, kRow, o, f.ops());
    while (loan.fill_next()) {}   // 6 MiB left
    for (int i = 0; i < 3; ++i) loan.ease();
    loan.want(MiB, LentAsk::Take);
    f.free -= (int64_t) MiB;
    f.hidden = MiB;
    for (int i = 0; i < 3; ++i) loan.ease();
    check("the engine's own take moves nothing, seen late or not", loan.full() && f.dropped.empty() && f.hidden == 0);
    f.free += (int64_t) MiB;
    loan.ease();
    f.free -= MiB / 2;
    loan.ease();
    check("nor does a small change", loan.full());
    f.free -= (int64_t) MiB;   // 3.5 left, far above the 2 a take may leave
    loan.ease();
    check("another program's take makes room for more, long before memory is short",
          f.free >= 8 * (int64_t) MiB && f.free < 10 * (int64_t) MiB && !loan.full() && loan.held_bytes() > 0);
    const uint64_t held = loan.held_bytes();
    for (int i = 0; i < 2; ++i) loan.ease();
    check("once", loan.held_bytes() == held);
    f.free -= 4 * (int64_t) MiB + MiB / 2;
    loan.ease();
    check("a larger one for as much again", f.free >= 8 * (int64_t) MiB + (int64_t) MiB / 2 && loan.held_bytes() < held);
    f.free = 64 * (int64_t) MiB;
    check("and nothing returns for some minutes", !loan.fill_next());
}

void other_programs_took_long_ago() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    LoanOptions o = options();
    o.others_calm_s = 0.05;
    TableLoan loan(kRows, kRow, o, f.ops());
    while (loan.fill_next()) {}
    for (int i = 0; i < 3; ++i) loan.ease();
    f.free -= 2 * (int64_t) MiB;
    loan.ease();
    check("room was made", !loan.full());
    f.free = 64 * (int64_t) MiB;
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    while (loan.fill_next()) {}
    check("the table returns after that", loan.full());
}

void a_reserve_asked_for() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    LoanOptions o = options();
    o.least = 2 * MiB;
    TableLoan loan(kRows, kRow, o, f.ops());
    while (loan.fill_next()) {}   // 6 MiB left
    loan.set_margin(9 * MiB);
    check("the table makes the reserve free, and no more than that", f.free >= 9 * (int64_t) MiB && f.free < 11 * (int64_t) MiB && loan.held_bytes() > 0);
    const uint64_t held = loan.held_bytes();
    while (loan.fill_next()) {}
    check("nothing is filled into it", loan.held_bytes() == held);
    loan.want(3 * MiB, LentAsk::Take);
    f.free -= 3 * (int64_t) MiB;
    check("a take leaves it free", f.free >= 9 * (int64_t) MiB);
    loan.set_margin(40 * MiB);
    f.free += 5 * (int64_t) MiB;   // what experts gave
    check("more than there is: all of it goes, and none returns", loan.held_bytes() == 0 && !loan.fill_next() && f.lent == 0);
    loan.set_margin(0);
    f.free = 17 * (int64_t) MiB;
    while (loan.fill_next()) {}
    check("the start's margin again", loan.full());
    loan.want(4 * MiB, LentAsk::Take);
    f.free -= 4 * (int64_t) MiB;
    check("and its floor for takes", loan.full());
}

void a_reserve_asked_for_during_a_fill() {
    Fake f;
    f.free = 9 * (int64_t) MiB;
    TableLoan loan(kRows, kRow, options(), f.ops());
    f.while_filling = [&] {
        f.while_filling = nullptr;
        loan.set_margin(20 * MiB);
    };
    check("the piece being filled goes too", !loan.fill_next() && loan.held_bytes() == 0 && f.backed.empty() && f.lent == 0);
}

void takes_not_shown_yet() {
    Fake f;
    f.free = 9 * (int64_t) MiB;
    LoanOptions o = options();
    o.take_s = 0.2;
    TableLoan loan(kRows, kRow, o, f.ops());
    loan.want(4 * MiB, LentAsk::Take);
    check("no filling while an announced take is being made", !loan.fill_next() && f.filled.empty());
    f.hidden = 4 * (int64_t) MiB;
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    check("nor into what it took", !loan.fill_next() && f.filled.empty() && f.free == 5 * (int64_t) MiB);
    f.free += 4 * (int64_t) MiB;
    check("but into memory that is free again", loan.fill_next());
}

void readers_come_first() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    TableLoan loan(kRows, kRow, options(), f.ops());
    while (loan.fill_next()) {}
    std::atomic<bool> done{false};
    auto hold = loan.reading();
    std::thread taker([&] {
        f.owner = std::this_thread::get_id();   // (nobody owns a loan that was not started)
        loan.want(8 * MiB, LentAsk::Take);
        done = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    check("a reader's rows stay while it holds them", !done && loan.first_row() == 0 && f.dropped.empty());
    hold.launched();
    taker.join();
    f.owner = std::this_thread::get_id();
    check("and go when it is done", loan.first_row() > 0 && !f.dropped.empty());
}

template <class F> bool soon(F&& f) {
    for (int i = 0; i < 400 && !f(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return f();
}

// The loan's thread gives pieces back beside the engine's work: it waits for what reads them, not for the device.
void given_back_beside_the_engine() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    LoanOptions o = options();
    o.least = 2 * MiB;
    TableLoan loan(kRows, kRow, o, f.ops());
    loan.start();
    check("the table is there", soon([&] { return loan.full(); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(700));   // past its last look
    auto window = loan.reading();
    window.launched();
    const int settled = f.settled;
    f.free = (int64_t) MiB;   // someone else took nearly all of it
    check("no reader sees the rows any more", soon([&] { return loan.first_row() > 0; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    check("the memory stays while a window that saw them runs", f.dropped.empty() && f.free == (int64_t) MiB);
    { auto next = loan.reading(); }   // a later one does not hold them
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    check("also when a later one has ended", f.dropped.empty());
    window.end();
    check("and goes when it has finished", soon([&] { return f.free >= 2 * (int64_t) MiB; }));
    check("without a wait for the device", f.settled == settled);
}

// The owner takes memory while the thread waits for the owner's own window: neither waits for the other.
void a_take_beside_a_give_back() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    LoanOptions o = options();
    o.least = 2 * MiB;
    TableLoan loan(kRows, kRow, o, f.ops());
    loan.start();
    check("the table is there again", soon([&] { return loan.full(); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(700));
    auto window = loan.reading();
    window.launched();
    f.free = (int64_t) MiB;
    check("the thread is about to give some back", soon([&] { return loan.first_row() > 0; }));
    loan.want(3 * MiB, LentAsk::Take);   // on the owner's thread: the device finishes the window
    check("the owner has its memory at once", f.free >= 5 * (int64_t) MiB && loan.held_bytes() > 0);
    f.free -= 3 * (int64_t) MiB;
    window.end();
    loan.stop();
    check("every piece went once", (int64_t) loan.held_bytes() == f.lent && f.backed.size() + f.dropped.size() == f.filled.size());
}

// Memory another thread wants comes from the loan's own, and the asking thread waits for nothing.
void another_threads_take() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    TableLoan loan(kRows, kRow, options(), f.ops());
    loan.start();
    check("the whole table before another thread asks", soon([&] { return loan.full(); }));
    auto window = loan.reading();
    window.launched();
    std::thread([&] { loan.want(4 * MiB, LentAsk::Take); }).join();   // (it would never return if it waited for the window)
    check("nothing is dropped under the window", f.dropped.empty());
    window.end();
    check("another thread's take is served soon after", soon([&] { return f.free >= 8 * (int64_t) MiB; }));
}

// The engine reads free memory at any moment and adds what is lent: never more than there is.
void nothing_counted_twice() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    f.counted_late = true;
    TableLoan loan(kRows, kRow, options(), f.ops());
    while (loan.fill_next()) {}
    check("the whole table", loan.full());
    loan.want(4 * MiB, LentAsk::Refused);
    check("a give-back of several pieces", f.dropped.size() >= 4);
    f.free = MiB;   // the rest was taken
    f.most = 0;
    const int64_t there = f.free + f.lent;
    loan.ease();
    check("and one by the thread", loan.held_bytes() < 6 * MiB);
    check("no byte is free and lent at once", f.most == there);
    Fake g;
    g.free = 17 * (int64_t) MiB;
    g.counted_late = true;
    TableLoan other(kRows, kRow, options(), g.ops());
    while (other.fill_next()) {}
    g.while_filling = [&] { g.watch(); };
    other.want(4 * MiB, LentAsk::Refused);
    g.fill_ok = false;
    (void) other.fill_next();
    check("nor while pieces come, or are not read", g.most == 17 * (int64_t) MiB);
}

void a_drop_the_driver_refuses() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    TableLoan loan(kRows, kRow, options(), f.ops());
    while (loan.fill_next()) {}
    f.drops = false;
    loan.want(4 * MiB, LentAsk::Refused);
    check("memory the driver kept is neither held nor lent", f.lent == (int64_t) loan.held_bytes() && loan.held_bytes() < kBytes && f.free < 7 * (int64_t) MiB);
    f.drops = true;
    f.free += 5 * (int64_t) MiB;   // room for a filling
    while (loan.fill_next()) {}
    check("it is used again when the table returns", loan.full() && f.lent == (int64_t) kBytes && f.backed.size() == 11);
}

// The owner could not wait for the device: its pieces stay, and the idle rule does not try for ever.
void idle_after_the_device_failed() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    LoanOptions o = options();
    o.idle_s = 0.05;
    TableLoan loan(kRows, kRow, o, f.ops());
    while (loan.fill_next()) {}
    f.settles = false;
    loan.want(20 * MiB, LentAsk::Refused);
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    std::atomic<bool> back{false};
    std::thread look([&] {
        loan.ease();
        back = true;
    });
    if (!soon([&] { return back.load(); })) {
        check("the idle rule returns", false);
        std::fflush(stdout);
        std::_Exit(1);
    }
    look.join();
    check("the idle rule returns, and the memory stays", loan.held_bytes() == kBytes && f.dropped.empty());
    f.settles = true;
}

void no_ram_for_the_thread() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    std::atomic<int> tries{0};
    f.while_filling = [&] {
        if (++tries == 3) throw std::bad_alloc();
    };
    LoanOptions o = options();
    o.others_calm_s = 1.0;
    TableLoan loan(kRows, kRow, o, f.ops());
    loan.start();
    check("a refused allocation stops the filling, not the process", soon([&] { return tries == 3; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    check("the piece at hand is given back", tries == 3 && f.backed.size() == 2 && f.lent == (int64_t) loan.held_bytes() && loan.held_bytes() > 0);
    check("and the table is filled later", soon([&] { return loan.full(); }));
    loan.stop();
}

void the_device_fails() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    TableLoan loan(kRows, kRow, options(), f.ops());
    while (loan.fill_next()) {}
    f.settles = false;
    loan.want(4 * MiB, LentAsk::Take);
    check("no piece goes while work may read it", f.dropped.empty() && loan.first_row() > 0 && loan.held_bytes() == kBytes);
    f.settles = true;
    loan.want(4 * MiB, LentAsk::Take);
    check("it goes with the next take that can wait", !f.dropped.empty() && f.free >= 8 * (int64_t) MiB);
}

// Device memory is charged to RAM plus page file, and the page file cannot grow (15.9 GiB free at the start, in MiB here).
void a_page_file_that_cannot_grow() {
    Fake f;
    f.free = 64 * (int64_t) MiB;
    f.host = 15 * (int64_t) MiB;
    f.host_counts = true;
    f.host_keep = 8 * (int64_t) MiB;
    LoanOptions o = options();
    o.host_keep = 8 * MiB;
    o.host_low = 7 * MiB;
    o.host_least = 2 * MiB;
    TableLoan loan(kRows, kRow, o, f.ops());
    while (loan.fill_next()) {}
    check("other programs keep their part of the page file", f.host >= 8 * (int64_t) MiB && f.host < 9 * (int64_t) MiB && loan.held_bytes() > 5 * MiB);
    f.host -= 5 * (int64_t) MiB;   // one of them takes some
    loan.ease();
    check("and find as much again", f.host >= 8 * (int64_t) MiB && loan.held_bytes() > 0);
    f.host += 5 * (int64_t) MiB;   // and gives it back
    while (loan.fill_next()) {}
    f.dropped.clear();
    loan.want(5 * MiB, LentAsk::Take);   // the device has room for it
    f.free -= 5 * (int64_t) MiB;
    f.host -= 5 * (int64_t) MiB;
    check("the engine's take leaves the host something", f.host >= 2 * (int64_t) MiB);
    loan.want(4 * MiB, LentAsk::Take);
    check("the next one is not refused for want of page file", f.host >= 6 * (int64_t) MiB && !f.dropped.empty());
}

void a_page_file_that_grows() {
    Fake f;
    f.free = 64 * (int64_t) MiB;
    f.host = 9 * (int64_t) MiB;
    f.growth = 100 * (int64_t) MiB;
    f.host_counts = true;
    f.host_keep = 8 * (int64_t) MiB;
    LoanOptions o = options();
    o.host_keep = 8 * MiB;
    o.host_low = 7 * MiB;
    TableLoan loan(kRows, kRow, o, f.ops());
    while (loan.fill_next()) {}
    check("a page file that can grow does, and the whole table is there", loan.full() && f.host >= 8 * (int64_t) MiB);
    f.host = 3 * (int64_t) MiB;
    loan.ease();
    check("it grows for another program too", loan.full() && f.host >= 8 * (int64_t) MiB);
}

void the_hosts_memory_alone() {
    Fake f;
    f.free = 64 * (int64_t) MiB;
    f.host = 15 * (int64_t) MiB;
    f.host_counts = true;
    TableLoan loan(kRows, kRow, options(), f.ops());
    while (loan.fill_next()) {}   // 11 MiB: 4 are left
    const uint64_t held = loan.held_bytes();
    loan.want(4 * MiB, LentAsk::Host);
    check("a conversation that fits beside the table moves nothing", loan.held_bytes() == held);
    loan.want(9 * MiB, LentAsk::Host);
    check("a larger one gets the table's memory", f.host >= 9 * (int64_t) MiB && loan.held_bytes() > 0);
}

void nobody_reads() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    LoanOptions o = options();
    o.idle_s = 0.2;
    TableLoan loan(kRows, kRow, o, f.ops());
    while (loan.fill_next()) {}
    { auto r = loan.reading(); }
    loan.ease();
    check("a table somebody just read stays", loan.full());
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    loan.ease();
    check("one nobody reads goes back", loan.held_bytes() == 0 && f.backed.empty() && f.lent == 0);
    loan.ease();
    check("and stays away", !loan.fill_next());
    { auto r = loan.reading(); }
    loan.ease();
    check("until a request comes", loan.fill_next());
}

void a_refused_take() {
    basalt::core::LentMemory& m = basalt::core::LentMemory::get();
    static std::vector<LentAsk> asks;
    int self = 0, tries = 0;
    const auto refused_once = [&] { return ++tries > 1; };
    check("no second try without a holder", !basalt::core::take_device_memory(5, refused_once) && tries == 1);
    m.set_holder([](void*, uint64_t, LentAsk how) { asks.push_back(how); }, &self);
    m.add(100);
    tries = 0;
    check("a refused take is tried again once the holder gave", basalt::core::take_device_memory(5, refused_once) && tries == 2 &&
                                                                   asks == std::vector<LentAsk>({LentAsk::Take, LentAsk::Refused}));
    check("lent memory makes up for a short host", basalt::core::lent_memory_covers(150, 60) && asks.back() == LentAsk::Host);
    asks.clear();
    check("and is left alone where it does not", !basalt::core::lent_memory_covers(170, 60) && !basalt::core::lent_memory_covers(60, 60) && asks.empty());
    m.clear_holder(&self);
    m.sub(100);
}

void the_rows_left() {
    const std::vector<uint32_t> rows = {5, 99, 100, 101, 7};
    std::vector<uint32_t> out(5);
    check("the rows below the first one held are left",
          TableLoan::below(rows.data(), 5, 100, out.data()) == 3 &&
              out == std::vector<uint32_t>({5, 99, TableLoan::kNone, TableLoan::kNone, 7}));
    check("none when all are held", TableLoan::below(rows.data(), 5, 0, out.data()) == 0);
}

void the_engines_way() {
    basalt::core::LentMemory& m = basalt::core::LentMemory::get();
    static uint64_t asked = 0;
    int self = 0;
    basalt::core::device_memory_wanted(7);
    check("nobody is asked without a holder", asked == 0);
    m.set_holder([](void*, uint64_t b, LentAsk) { asked += b; }, &self);
    m.add(100);
    basalt::core::device_memory_wanted(7);
    {
        const basalt::core::LentMemory::Own own;
        basalt::core::device_memory_wanted(1000);
    }
    check("the holder is asked, but not for its own takes", asked == 7);
    m.clear_holder(&self);
    m.sub(100);
    basalt::core::device_memory_wanted(7);
    check("and no more once it is gone", asked == 7 && m.bytes() == 0);
}

void on_its_own_thread() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    TableLoan loan(kRows, kRow, options(), f.ops());
    loan.start();
    for (int i = 0; i < 200 && !loan.full(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    check("the thread fills it", loan.full());
    loan.stop();
}

void start_resets_asleep_and_gave() {
    // 1) asleep_ reset: after idle_rule() puts the loan asleep, start() wakes and refills without a new reader
    {
        Fake f;
        f.free = 17 * (int64_t) MiB;
        LoanOptions o = options();
        o.idle_s = 0.25;
        TableLoan loan(kRows, kRow, o, f.ops());
        while (loan.fill_next()) {}
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        loan.ease();   // puts loan asleep_ = true
        check("asleep after idle", loan.held_bytes() == 0 && !loan.fill_next());
        loan.start();
        check("start() resets asleep_ and refills without a new reader", soon([&] { return loan.full(); }));
        loan.stop();
    }
    // 2) gave_ reset: after a take sets gave_ = true, a recent read would delay filling for kQuiet (3 s) unless start() clears gave_
    {
        Fake f;
        f.free = 17 * (int64_t) MiB;
        TableLoan loan(kRows, kRow, options(), f.ops());
        while (loan.fill_next()) {}
        loan.want(2 * MiB, LentAsk::Refused);   // sets gave_ = true and gave_at_ = now
        f.free = 17 * (int64_t) MiB;
        { auto r = loan.reading(); }   // recent read: turn() would block filling for kQuiet (3 s) if gave_ stayed true
        const auto t0 = std::chrono::steady_clock::now();
        loan.start();
        bool refilled_fast = false;
        for (int i = 0; i < 120; ++i) {
            if (loan.full()) {
                refilled_fast = std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(1500);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        check("start() resets gave_ and refills immediately despite recent read", refilled_fast);
        loan.stop();
    }
}

void retire_keeps_unsettled_pieces() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    LoanOptions o = options();
    o.least = 2 * MiB;
    TableLoan loan(kRows, kRow, o, f.ops());
    while (loan.fill_next()) {}
    f.settles = false;
    loan.want(2 * MiB, LentAsk::Refused);   // raises 3 pieces (0, 1, 2 MiB); settle() fails -> stays in going_
    check("unsettled pieces stay pinned", f.dropped.empty() && loan.held_bytes() == kBytes);
    // Low free memory triggers retire() on the remaining held pieces; it must NOT drop the unsettled pieces (0, 1, 2 MiB)
    f.free = (int64_t) (MiB / 2);
    loan.ease();
    bool dropped_unsettled = false;
    for (uint64_t off : f.dropped)
        if (off < 3 * MiB) dropped_unsettled = true;
    check("retire() does not drop pieces whose give_back() failed ops_.settle()", !dropped_unsettled && !f.dropped.empty());
    // Once the device settles again, give_back() drops the previously unsettled pieces cleanly
    f.settles = true;
    loan.want(MiB, LentAsk::Refused);
    check("settled give_back() drops previously unsettled pieces",
          (int64_t) loan.held_bytes() == f.lent && f.backed.size() + f.dropped.size() == f.filled.size());
}

void era_wraparound_no_conflation() {
    // Case 1: reader from era 0 must still block a retire() that runs after an intervening give_back() bumped era 0 -> 1 -> 2.
    {
        Fake f;
        f.free = 17 * (int64_t) MiB;
        LoanOptions o = options();
        o.least = 2 * MiB;
        TableLoan loan(kRows, kRow, o, f.ops());
        while (loan.fill_next()) {}
        auto r0 = loan.reading();   // era 0
        r0.launched();
        // Owner bumps era 0 -> 1
        loan.want(MiB, LentAsk::Refused);
        const size_t dropped_before = f.dropped.size();
        const uint64_t held_before = loan.held_bytes();
        f.free = (int64_t) (MiB / 2);
        std::atomic<bool> retired{false};
        std::thread bg([&] {
            loan.ease();   // bumps era 1 -> 2, must still wait for r0 (era 0 <= wait_era 1)
            retired = true;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        check("era wraparound: retire() waits for older era-0 reader after era bumped 0->1->2",
              !retired.load() && loan.held_bytes() == held_before);
        r0.end();
        bg.join();
        check("era wraparound: retire() completes once era-0 reader ends", retired.load() && f.dropped.size() > dropped_before);
    }
    // Case 2: a newer era-2 reader must NOT block a retire() waiting on era 0 (old 2-slot in_air_[era & 1] conflated era 0 and era 2).
    {
        Fake f;
        f.free = 17 * (int64_t) MiB;
        LoanOptions o = options();
        o.least = 2 * MiB;
        TableLoan loan(kRows, kRow, o, f.ops());
        while (loan.fill_next()) {}
        auto r0 = loan.reading();   // era 0
        r0.launched();
        f.free = (int64_t) (MiB / 2);
        std::atomic<bool> retired{false};
        std::thread bg([&] {
            loan.ease();   // bumps era 0 -> 1 (wait_era = 0), waits for r0
            retired = true;
        });
        check("era conflation: retire() raised first_row() and waits on era 0",
              soon([&] { return loan.first_row() > 0; }) && !retired.load());
        const uint32_t first_after_retire = loan.first_row();
        // Owner raises more than going_ (3 MiB) to bump era 1 -> 2, then a new reader starts in era 2 (collided with era 0 under era & 1)
        f.free = 17 * (int64_t) MiB;
        loan.want(4 * MiB, LentAsk::Refused);
        check("era conflation: owner give_back() bumped era to 2", loan.first_row() > first_after_retire);
        auto r2 = loan.reading();   // era 2
        r2.launched();
        // Ending r0 must unblock retire() immediately even while r2 stays active
        r0.end();
        check("era conflation: era-2 reader does not block retire() waiting on era 0", soon([&] { return retired.load(); }));
        r2.end();
        bg.join();
    }
}

void idle_wake_has_no_calm_delay() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    LoanOptions o = options();
    o.idle_s = 0.05;
    o.calm_s = 5.0;   // long calm delay: wake from idle_rule() must NOT wait 5 seconds
    TableLoan loan(kRows, kRow, o, f.ops());
    while (loan.fill_next()) {}
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    loan.ease();
    check("idle_rule() gave all pieces back", loan.held_bytes() == 0);
    { auto r = loan.reading(); }
    loan.ease();   // wakes from asleep_
    check("idle_rule() wake does not retain calm_s delay", loan.fill_next());
}
}  // namespace

int main() {
    fills_from_the_end();
    leaves_the_margin();
    gives_in_pieces();
    said_ahead();
    waits_for_a_prompt();
    a_take_during_a_fill();
    the_host_is_short();
    a_take_from_the_margin();
    other_programs_take();
    other_programs_took_long_ago();
    a_reserve_asked_for();
    a_reserve_asked_for_during_a_fill();
    takes_not_shown_yet();
    readers_come_first();
    given_back_beside_the_engine();
    a_take_beside_a_give_back();
    another_threads_take();
    the_device_fails();
    nothing_counted_twice();
    a_drop_the_driver_refuses();
    idle_after_the_device_failed();
    no_ram_for_the_thread();
    a_page_file_that_cannot_grow();
    a_page_file_that_grows();
    the_hosts_memory_alone();
    nobody_reads();
    a_refused_take();
    the_rows_left();
    the_engines_way();
    on_its_own_thread();
    start_resets_asleep_and_gave();
    retire_keeps_unsettled_pieces();
    era_wraparound_no_conflation();
    idle_wake_has_no_calm_delay();
    std::printf("%s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
