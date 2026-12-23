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
//   reader:   lock = loan.reading(); first = loan.first_row();  rows >= first: launch work that reads them from device
//             memory;  release the lock once the work is launched and needs nothing more of the host
//   taker:    want(bytes): first_row() rises under the exclusive lock, the device finishes what is launched, the pieces go
//
// The device's part is behind LoanOps, so the rules are tested without one (tests/ngram/table_loan_test.cpp).
#pragma once

#include "basalt/core/lent_memory.hpp"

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

namespace basalt::ngram {

/// What the loan asks of the device and the file.  Offsets are bytes of the table; a range is one piece, or the last one's
/// shorter rest.
struct LoanOps {
    std::function<void()> enter;                                      ///< the loan's thread starts: make the device current
    std::function<bool(uint64_t off, uint64_t bytes)> back;           ///< device memory under the range; false: none to be had
    std::function<bool(uint64_t off, uint64_t bytes)> fill;           ///< the table's bytes into it, there on return; false: not
    std::function<void(uint64_t off, uint64_t bytes)> drop;           ///< the range's memory back to the device
    std::function<uint64_t()> free_bytes;                             ///< the device's free memory now
    std::function<uint64_t()> host_free;                              ///< what the host can still commit: device memory counts there on Windows
    std::function<bool(uint64_t bytes)> host_room;                    ///< whether `bytes` more leave the host its own part
    std::function<void()> settle;                                     ///< waits until the device has finished what is launched
    std::function<void(int64_t delta)> lent;                          ///< the bytes held changed
    std::function<void()> rest;                                       ///< nothing to fill for now: let go of read buffers
};

struct LoanOptions {
    uint64_t piece = 64ull << 20;
    uint64_t keep = 1ull << 30;       ///< stays free on the device when the loan fills
    uint64_t least = 512ull << 20;    ///< stays free when someone takes memory: below it pieces go back
    uint64_t slack = 128ull << 20;    ///< given back beyond what a take lacks, so the next small one finds it
    uint64_t host_low = 2ull << 30;   ///< with less than this left on the host, pieces go back until twice that is
    double calm_s = 3.0;              ///< after memory was taken back, nothing is filled for so long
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
    virtual ~TableLoan();   ///< stops, and gives everything back
    TableLoan(const TableLoan&) = delete;
    TableLoan& operator=(const TableLoan&) = delete;

    /// Starts the thread that fills what the device has room for, now and whenever there is room again.
    void start();
    void stop();

    /// The first row in device memory; the row count when none is.  It moves up only under the exclusive side of `reading`.
    uint32_t first_row() const { return first_row_.load(std::memory_order_acquire); }
    bool full() const { return first_row() == 0; }
    uint64_t held_bytes() const { return held_.load(std::memory_order_relaxed); }
    std::shared_lock<std::shared_mutex> reading();

    /// Writes `rows` to `out` with kNone for each row from `first` on, and returns how many are left to be read elsewhere.
    static size_t below(const uint32_t* rows, size_t n, uint32_t first, uint32_t* out);

    /// Someone takes `bytes` of device memory next: gives back what that and `least` lack.  Any thread that has no work of
    /// its own waiting for the host.
    void want(uint64_t bytes, core::LentAsk how);

    /// The engine was asked to leave `keep` bytes of the device free for other programs (POST /v1/vram): gives back what
    /// that lacks, fills nothing into it, and leaves as much after a take.  At or below the start's margin: the start's.
    /// Any thread that may call `want`.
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
    /// Gives back what the host is short of, and what the device is, and makes room where other programs take memory.
    /// The thread's other step.
    void ease();

private:
    using Clock = std::chrono::steady_clock;
    void run();
    void watch_others();
    void give_back(uint64_t bytes);              // `take_mu_` held
    void set_from(uint64_t from);                // the first held byte, and the row it makes the first

    const uint64_t n_rows_;
    const uint32_t row_bytes_;
    const uint64_t bytes_;                       // the table's
    const LoanOptions o_;
    const LoanOps ops_;

    std::shared_mutex read_mu_;                  // readers between looking a row up and launching what reads it
    std::atomic<uint32_t> first_row_;
    std::atomic<uint64_t> held_{0};
    std::atomic<int64_t> read_at_ns_{0};         // the last reader
    std::atomic<int> fetching_{0};
    std::atomic<uint64_t> takes_{0};             // calls of `want`
    uint64_t settled_takes_ = 0;                 // the filler's: the takes its reading of the free memory knows of

    std::atomic<uint64_t> keep_, least_;         // the margins now: o_'s, or what set_margin asked for

    // the thread's own: whether other programs take memory
    uint64_t seen_free_ = 0;                     // free and held together at the last look; 0: not known
    uint64_t seen_takes_ = 0;
    bool filled_ = false;                        // filled since the last look
    Clock::time_point took_at_{}, others_until_{};

    std::mutex take_mu_;                         // guards what follows: one taker, or the filler between two pieces
    uint64_t from_;                              // held: [from_, bytes_), whole pieces
    bool filling_ = false, spoiled_ = false;     // a piece is being filled below from_; pieces above it went meanwhile
    int64_t room_ = 0;                           // the device's free memory when last read, less what was taken since
    Clock::time_point room_at_{}, gave_at_{};

    std::mutex run_mu_;
    std::condition_variable run_cv_;
    bool stop_ = false;
    std::atomic<bool> gave_{false};              // pieces went back once: the filling waits for quiet from then on
    std::thread thread_;
};

}  // namespace basalt::ngram
