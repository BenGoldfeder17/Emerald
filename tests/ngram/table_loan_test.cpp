// table_loan_test - an n-gram table's last rows in device memory nobody else wants (ngram::TableLoan): what is filled and in
// which order, what a take gives back and what it leaves alone, that no reader's rows go while it holds them, and that the
// bytes held are counted at every moment.  A device of numbers, no GPU.
#include "basalt/core/lent_memory.hpp"
#include "basalt/ngram/table_loan.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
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
    std::atomic<int64_t> lent{0};
    int64_t host = 1 << 30;   // what the host can commit
    std::set<uint64_t> backed;
    std::vector<uint64_t> filled, dropped;
    int settled = 0;
    bool fill_ok = true;
    std::function<void()> while_filling;

    LoanOps ops() {
        LoanOps o;
        o.enter = [] {};
        o.back = [this](uint64_t off, uint64_t n) {
            backed.insert(off);
            free -= (int64_t) n;
            return true;
        };
        o.fill = [this](uint64_t off, uint64_t) {
            filled.push_back(off);
            if (while_filling) while_filling();
            return fill_ok;
        };
        o.drop = [this](uint64_t off, uint64_t n) {
            if (backed.erase(off) != 1) check("a piece that has no memory was dropped", false);
            dropped.push_back(off);
            free += (int64_t) n;
        };
        o.free_bytes = [this] { return (uint64_t) std::max<int64_t>(0, free); };
        o.host_free = [this] { return (uint64_t) host; };
        o.host_room = [this](uint64_t n) { return host >= (int64_t) n + 4 * (int64_t) MiB; };
        o.settle = [this] { ++settled; };
        o.lent = [this](int64_t d) { lent += d; };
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
    o.host_low = 2 * MiB;
    o.calm_s = 0;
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
    for (int i = 0; i < 3; ++i) loan.ease();
    check("the engine's own take moves nothing", loan.full() && f.dropped.empty());
    f.free -= MiB / 2;
    loan.ease();
    check("nor does a small change", loan.full());
    f.free -= (int64_t) MiB;   // 3.5 left, far above the 2 a take may leave
    loan.ease();
    check("another program's take makes room for more, long before memory is short",
          f.free >= 8 * (int64_t) MiB && f.free < 10 * (int64_t) MiB && !loan.full() && loan.held_bytes() > 0);
    const uint64_t held = loan.held_bytes();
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
    int64_t hidden = 0;   // taken, and in the free memory only once the device has caught up
    LoanOps ops = f.ops();
    ops.settle = [&] {
        f.free -= hidden;
        hidden = 0;
    };
    TableLoan loan(kRows, kRow, options(), ops);
    loan.want(4 * MiB, LentAsk::Take);
    hidden = 4 * (int64_t) MiB;
    check("no filling into memory that was just taken", !loan.fill_next() && f.filled.empty());
}

void readers_come_first() {
    Fake f;
    f.free = 17 * (int64_t) MiB;
    TableLoan loan(kRows, kRow, options(), f.ops());
    while (loan.fill_next()) {}
    std::atomic<bool> done{false};
    auto hold = loan.reading();
    std::thread taker([&] {
        loan.want(8 * MiB, LentAsk::Take);
        done = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    check("a reader's rows stay while it holds them", !done && loan.first_row() == 0 && f.dropped.empty());
    hold.unlock();
    taker.join();
    check("and go when it is done", loan.first_row() > 0 && !f.dropped.empty());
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
    the_rows_left();
    the_engines_way();
    on_its_own_thread();
    std::printf("%s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
