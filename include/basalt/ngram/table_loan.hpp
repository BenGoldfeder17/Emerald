// include/basalt/ngram/table_loan.hpp - the last part of an n-gram table, in GPU memory while that is free.
//
// The table stays on the SSD (PleReader).  The loan holds the rows from `first_row()` to the table's end in device memory
// nobody else uses at the moment, fills it piece by piece from the end on its own thread, and gives pieces back, the lowest
// first, as soon as someone wants the memory (core::LentMemory).  A row below first_row() is read from the SSD as ever, so
// the loan changes when a row arrives and never what it holds.
//
// From the end, because the table's second half holds the rows of three-token groups: they repeat less than the two-token
// ones, so they are the rows the reader's row cache misses most.
//
//   reader:   r = loan.reading(); first = loan.first_row();  rows >= first: launch work that reads them from device memory;
//             r.launched() once the work needs nothing more of the host;  r.end() once it has finished
//   taker:    want(bytes): first_row() rises under the exclusive lock, the device finishes what is launched, the pieces go
//
// Two kinds of threads.  The owner is the engine's: it calls start(), captures graphs, launches the readers' work and takes
// memory.  It may wait for the whole device, and does so before it drops pieces.  The loan's own thread never does: a wait
// for the device from another thread invalidates the graph capture the owner has open, and it would wait for work that waits
// for the owner.  When that thread gives pieces back, it learns from the readers that the rows are read no more, holds no
// lock meanwhile, and leaves the pieces to the owner where the owner wants memory first.
//
// The device's part is behind LoanOps, so the rules are tested without one (tests/ngram/table_loan_test.cpp).
#pragma once

#include "basalt/core/lent_memory.hpp"
#include "basalt/platform/memory.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::ngram {

/// What the loan asks of the device and the file.  Offsets are bytes of the table; a range is one piece, or the last one's
/// shorter rest.  All but `settle` may run on the loan's thread, at any moment of the engine's work.
struct LoanOps {
    std::function<void()> enter;                                      ///< the loan's thread starts: make the device current
    std::function<bool(uint64_t off, uint64_t bytes)> back;           ///< device memory under the range; false: none to be had
    std::function<bool(uint64_t off, uint64_t bytes)> fill;           ///< the table's bytes into it, there on return; false: not
    /// The range's memory back to the device; nothing reads it.  False: the device kept it.  It is nobody's then, until `back`
    /// is asked for the same range and finds it there.
    std::function<bool(uint64_t off, uint64_t bytes)> drop;
    std::function<uint64_t()> free_bytes;                             ///< the device's free memory, as far as the driver has counted
    std::function<void()> look;                                       ///< makes the driver count what was taken a moment ago; waits for nobody's work
    std::function<uint64_t()> host_free;                              ///< what the host can still commit: device memory counts there on Windows
    /// Whether `bytes` more leave the host its own part.  `soon`: what the loan would like to fill in all, for a host that can
    /// make room once instead of a piece at a time.
    std::function<bool(uint64_t bytes, uint64_t soon)> host_room;
    std::function<bool()> settle;                                     ///< the owner's only: waits until the device has finished what is launched; false: it failed
    /// What whoever reads the device's free memory may add to it changed: up once a piece's bytes are there, by when the driver
    /// counts its memory as used, and down before its memory goes.  Never both free and lent, or a plan takes it twice.
    std::function<void(int64_t delta)> lent;
    std::function<void()> rest;                                       ///< nothing to fill for now: let go of the file
};

struct LoanOptions {
    uint64_t piece = 64ull << 20;
    uint64_t keep = 1ull << 30;       ///< stays free on the device when the loan fills
    uint64_t least = 512ull << 20;    ///< stays free when someone takes memory: below it pieces go back
    uint64_t slack = 128ull << 20;    ///< given back beyond what a take lacks, so the next small one finds it
    // The host's own part.  Windows charges device memory to RAM plus page file and refuses a program that asks for more than
    // is left: the loan is a cache, so it leaves what the installer sets aside for the other programs.
    uint64_t host_keep = platform::kOtherProgramsCommit;   ///< stays free when the loan fills
    uint64_t host_low = platform::kOtherProgramsCommit - (1ull << 30);   ///< with less than this pieces go back until `host_keep` is free
    uint64_t host_least = 2ull << 30;                      ///< stays free when the engine itself takes memory
    double take_s = 0.1;              ///< a take that was announced has been made after so long: then the free memory is read again
    double calm_s = 3.0;              ///< after memory was taken back, nothing is filled for so long
    double host_calm_s = 60.0;        ///< after the host was short, too
    double idle_s = 300.0;            ///< without a reader for so long everything goes back until one comes; 0: never
    // Other programs take memory without a word, and a system that pages GPU memory puts what does not fit into the host's
    // RAM instead of refusing it: free memory then never gets low.  So a fall the engine did not make counts, not a low.
    uint64_t others_fall = 256ull << 20;   ///< a fall of the free memory by this much without a take is other programs'
    uint64_t others_room = 2ull << 30;     ///< then at least this much, or as much as they took, is made free beside `keep`
    double others_calm_s = 300.0;          ///< and nothing is filled for so long
    double own_s = 2.0;                    ///< a fall this soon after a take is the engine's own
};

class TableLoan {
public:
    /// The row number that stands for "not here" in the lists `below` writes: past every table's end, so the reader reads
    /// nothing for it.
    static constexpr uint32_t kNone = 0xFFFFFFFFu;

    TableLoan(uint64_t n_rows, uint32_t row_bytes, LoanOptions options, LoanOps ops);
    virtual ~TableLoan();   ///< stops, and gives everything back: the owner's
    TableLoan(const TableLoan&) = delete;
    TableLoan& operator=(const TableLoan&) = delete;

    /// Starts the thread that fills what the device has room for, now and whenever there is room again.  The caller is the
    /// owner from here on.
    void start();
    void stop();

    /// The first row in device memory; the row count when none is.  It moves up only under the exclusive side of `reading`.
    uint32_t first_row() const { return first_row_.load(std::memory_order_acquire); }
    bool full() const { return first_row() == 0; }
    uint64_t held_bytes() const { return held_.load(std::memory_order_relaxed); }

    /// A reader's part, from the look at first_row() until the work it launched has finished.  Ends by itself.
    class Reading {
    public:
        Reading() = default;
        Reading(Reading&& o) noexcept { *this = std::move(o); }
        Reading& operator=(Reading&& o) noexcept {
            if (this == &o) return *this;
            end();
            loan_ = std::exchange(o.loan_, nullptr);
            lock_ = std::move(o.lock_);
            era_ = o.era_;
            return *this;
        }
        ~Reading() { end(); }
        /// The work that reads the rows is launched and needs nothing more of the host: first_row() may move, and the rows this
        /// reader saw stay until end().
        void launched() {
            if (lock_.owns_lock()) lock_.unlock();
        }
        /// It has finished, or was never launched.
        void end() {
            launched();
            if (loan_ != nullptr) loan_->ended(era_);
            loan_ = nullptr;
        }

    private:
        friend class TableLoan;
        TableLoan* loan_ = nullptr;
        std::shared_lock<std::shared_mutex> lock_;
        uint64_t era_ = 0;
    };
    Reading reading();

    /// Writes `rows` to `out` with kNone for each row from `first` on, and returns how many are left to be read elsewhere.
    static size_t below(const uint32_t* rows, size_t n, uint32_t first, uint32_t* out);

    /// Someone takes `bytes` of device memory next: gives back what that and `least` lack, on the device and, as device memory
    /// is charged there too, on the host.  LentAsk::Host: it is the host's memory alone that is taken.  The owner's, while no
    /// work of its own waits for the host; it returns once the memory is the device's again.  Another thread's call returns at
    /// once, and the loan's thread gives the memory back soon after.
    void want(uint64_t bytes, core::LentAsk how);

    /// The engine was asked to leave `keep` bytes of the device free for other programs (POST /v1/vram): gives back what
    /// that lacks, fills nothing into it, and leaves as much after a take.  At or below the start's margin: the start's.
    /// The owner's.
    void set_margin(uint64_t keep);
    uint64_t margin() const { return keep_.load(); }

    /// While one lives, a prompt's rows are read from the SSD: the thread fills nothing meanwhile.
    struct Fetching {
        TableLoan& loan;
        explicit Fetching(TableLoan& l) : loan(l) { ++loan.fetching_; }
        ~Fetching() { --loan.fetching_; }
        Fetching(const Fetching&) = delete;
        Fetching& operator=(const Fetching&) = delete;
    };

    /// Returns once no Fetching lives, or the loan stops.  The thread's, before each read of its own.
    void let_prompts_read();

    /// Fills the next piece when the device and the host have room for it.  The thread's step; a test calls it itself.
    bool fill_next();
    /// Gives back what the host is short of, and what the device is, makes room where other programs take memory, and gives
    /// everything back when nobody has read for `idle_s`.  The thread's other step.
    void ease();

private:
    using Clock = std::chrono::steady_clock;
    struct Going {   // rows no reader gets any more, their memory still there
        uint64_t from, to;
        bool need_settle = false;   // true when give_back()'s ops_.settle() failed: only a settled give_back() may drop it
    };
    void run();
    void turn();                                 // one round of the thread: gives back, fills a piece, waits
    void watch_others();
    void idle_rule();
    void ended(uint64_t era);
    bool owner() const { return owner_.load() == std::thread::id{} || owner_.load() == std::this_thread::get_id(); }
    double since(Clock::time_point t) const { return std::chrono::duration<double>(Clock::now() - t).count(); }
    uint64_t raise(uint64_t bytes);              // `take_mu_` held: that much leaves the readers' sight; how much did
    uint64_t drop_going(bool settled);           // `take_mu_` held, nothing reads them: their memory goes back; how much did
    uint64_t give_back(uint64_t bytes);          // the owner's, `take_mu_` held: raise, wait for the device, drop
    uint64_t retire(uint64_t bytes);             // the thread's, no lock held: raise, wait for the readers, drop
    void set_from(uint64_t from);                // the first held byte, and the row it makes the first

    const uint64_t n_rows_;
    const uint32_t row_bytes_;
    const uint64_t bytes_;                       // the table's
    const LoanOptions o_;
    const LoanOps ops_;

    std::shared_mutex read_mu_;                  // readers between looking a row up and launching what reads it
    std::atomic<uint32_t> first_row_;
    std::atomic<uint64_t> held_{0};              // with the going ones
    std::atomic<int64_t> read_at_ns_{0};         // the last reader
    std::atomic<int> fetching_{0};
    std::atomic<uint64_t> takes_{0};             // calls of `want`
    uint64_t looked_takes_ = 0;                  // the filler's: the takes its reading of the free memory knows of
    std::atomic<uint64_t> asked_{0};             // what other threads want, for the thread to give back
    std::atomic<std::thread::id> owner_{};       // none before start(): every caller is taken for it

    // Readers' work that is not finished, keyed by monotonic 64-bit era.  The thread bumps `era_` under the exclusive
    // side of `read_mu_` when it raises `first_row()`, and the raised rows are safe to drop once every active reader
    // with `era <= wait_era` has ended (no 2-slot wraparound conflation).
    std::atomic<uint64_t> era_{0};
    std::mutex air_mu_;
    std::condition_variable air_cv_;
    std::vector<std::pair<uint64_t, int>> in_air_;

    std::atomic<uint64_t> keep_, least_;         // the margins now: o_'s, or what set_margin asked for

    // the thread's own: whether other programs take memory
    uint64_t seen_free_ = 0;                     // free and held together at the last look; 0: not known
    uint64_t seen_takes_ = 0;
    bool moved_ = false;                         // pieces came or went since the last look
    Clock::time_point others_until_{};
    Clock::time_point started_at_{};
    Clock::time_point fill_from_{}, fill_to_{};  // a filling: its first piece, and the end of its last one so far
    uint64_t fill_had_ = 0;                      // held before it
    bool asleep_ = false;                        // the idle rule gave everything back
    int64_t asleep_read_ = 0;                    // read_at_ns_ then

    std::mutex take_mu_;                         // guards what follows: one taker, or the filler between two pieces
    uint64_t from_;                              // readers see [from_, bytes_), whole pieces
    std::vector<Going> going_;
    bool filling_ = false, spoiled_ = false;     // a piece is being filled below from_; pieces above it went meanwhile
    int64_t room_ = 0;                           // the device's free memory when last read, less what was taken since
    Clock::time_point room_at_{}, gave_at_{};
    std::atomic<Clock::time_point> take_at_{};   // the last take

    std::mutex run_mu_;
    std::condition_variable run_cv_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> gave_{false};              // pieces went back once: the filling waits for quiet from then on
    std::thread thread_;
};

}  // namespace basalt::ngram
