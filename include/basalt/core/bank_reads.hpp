// include/basalt/core/bank_reads.hpp - blobs of one file read ahead of their use, unbuffered, into a ring of (page-locked) banks.
//
// A prompt that copies thousands of experts from the pack to the card is bound by how fast the drive delivers them. The
// blobs are queued in the order they are needed, in waves of a bank each; a thread keeps reads in flight while there is a
// free bank, and the user takes the waves in the same order, copies them on and releases their bank. The bytes land in the
// bank itself: no page of the file enters this process or the file cache, and no thread copies them.
//
// Blobs that follow each other in the file are one read. This matters where the file is also mapped: NTFS then completes a
// file's unbuffered reads one at a time, and one long read still uses the whole drive. Measured on an RTX Spark N1X laptop
// with the experts of a prompt (3.2 MiB each, four in ten of a layer's), the pack mapped: 1.1 GB/s through the view,
// 1.6 in unbuffered reads of 1 MiB, 2.8 to 3.2 in one read a blob, 3.5 in one read for each run of neighbours.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

class BankReads {
public:
    /// `bytes` of the file at `off`, or of `ram` when it is given (a blob whose bytes are in memory the card's copies
    /// cannot take in one batch: it is copied into the bank beside the others).
    struct Blob {
        uint64_t off = 0, bytes = 0;
        const uint8_t* ram = nullptr;
        int id = 0;   ///< the caller's, handed back by take()
    };
    /// A blob where it landed.
    struct Landed {
        const uint8_t* at = nullptr;
        uint64_t bytes = 0;
        int id = 0;
    };

    BankReads() = default;
    ~BankReads();
    BankReads(const BankReads&) = delete;
    BankReads& operator=(const BankReads&) = delete;

    /// `path` is the file, `fd` a descriptor of it that reads through the file cache: for a read the unbuffered handle
    /// refuses, and for all of them when `path` names another file by now. Starts the read thread.
    bool open(const std::string& path, int fd, std::string& err);
    bool is_open() const { return thread_.joinable(); }

    /// The ring: `banks` buffers of `bank_bytes` each from `base` on (aligned to 4096 bytes, both). A released bank is
    /// read into again once `idle(bank, wait)` returns true: whether the copies out of it are done, waiting for them with
    /// `wait`. It runs on the read thread. Only while nothing is queued (after cancel()); a null `base` takes the ring away.
    void set_banks(uint8_t* base, int banks, uint64_t bank_bytes, std::function<bool(int bank, bool wait)> idle);

    /// Queues `blobs` in the order given, in as many waves as they need, and returns that number (0: none, or a blob is
    /// larger than a bank). Blobs in the file's order make the longest reads.
    int push(const std::vector<Blob>& blobs);
    /// Takes back the waves whose reads have not started (from the end of the queue); how many are left to take().
    int drop_unread();
    /// The oldest queued wave not taken yet, once it has landed. `landed` holds its blobs, in the order they were queued.
    /// Returns its bank, or -1 with `err` when a read failed or nothing is queued. Give the bank back with release().
    int take(std::vector<Landed>& landed, std::string& err);
    /// The copies out of `bank` are under way (idle() knows when they end).
    void release(int bank);
    /// Drops every wave and returns once no read is under way. The banks are free then: call it when the copies are done.
    void cancel();

    /// Bytes read from the file since open().
    uint64_t bytes_read() const;
    /// Whether the reads go around the file cache.
    bool unbuffered() const { return direct_.bypasses_cache(); }

private:
    struct Run {
        uint64_t off = 0;     ///< aligned
        uint32_t bytes = 0;   ///< aligned: it may pass the end of the file
        uint32_t need = 0;    ///< bytes from `off` to the last blob's end
        uint64_t at = 0;      ///< its place in the bank
        bool done = false;
    };
    struct Wave {
        std::vector<Blob> blobs;
        std::vector<uint64_t> at;   ///< [blob] its place in the bank
        std::vector<Run> runs;
        int bank = -1;              ///< -1: not started
        int left = 0;               ///< reads under way
        bool failed = false;
    };
    void run();
    void start(Wave& w);
    void land(Wave& w, Run& r, bool ok);
    Wave* next();                   ///< the first wave not started

    platform::DirectFile direct_;
    int fd_ = -1;
    uint8_t* base_ = nullptr;
    int banks_ = 0;
    uint64_t bank_bytes_ = 0;
    std::function<bool(int, bool)> idle_;
    enum class Bank : uint8_t { Free, Held, Released };
    std::vector<Bank> state_;
    int next_bank_ = 0;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Wave> queue_;        ///< queued and not taken; the started ones first
    int reading_ = 0;               ///< waves with reads under way
    bool asking_ = false;           ///< the read thread is in idle_
    bool in_wait_ = false;          ///< the read thread waits for the file's completions without a limit
    bool quit_ = false, cancel_ = false;
    uint64_t bytes_ = 0;
    std::thread thread_;
};

}  // namespace basalt::core
