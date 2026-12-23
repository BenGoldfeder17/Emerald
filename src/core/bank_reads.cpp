// src/core/bank_reads.cpp - see include/basalt/core/bank_reads.hpp.
#include "basalt/core/bank_reads.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::core {
namespace {

constexpr uint64_t kAlign = platform::DirectFile::alignment();
constexpr uint64_t kMostRun = 32ull << 20;   // one read
constexpr int kReading = 2;                  // waves under way: enough to keep the drive busy, few enough to drop the rest
constexpr int kIssuers = 4;                  // threads that start the reads (a start may block while the file is mapped)
constexpr int kWaves = 1 << 10, kRuns = 1 << 10;   // a completion's tag: the wave's bank and the run

uint64_t down(uint64_t v) { return v / kAlign * kAlign; }
uint64_t up(uint64_t v) { return down(v + kAlign - 1); }

}  // namespace

BankReads::~BankReads() {
    if (!thread_.joinable()) return;
    cancel();
    {
        std::lock_guard<std::mutex> g(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    thread_.join();
    direct_.close();
}

bool BankReads::open(const std::string& path, int fd, std::string& err) {
    fd_ = fd;
    std::string why;
    if (!direct_.open(path, why, kIssuers, /*mapped_elsewhere=*/false))
        basalt::log::warn("basalt", "file experts read through the file cache: %s", why.c_str());
    // Another file may have taken the name since `fd` was opened: its bytes at these offsets are not the experts.
    platform::FileId held, named;
    if (direct_.is_open() && platform::file_id(fd, held) && platform::file_id(path, named) && !named.same_file(held)) {
        direct_.close();
        basalt::log::warn("basalt", "file experts read through the file cache: %s is another file than at the start", path.c_str());
    }
    try {
        thread_ = std::thread([this] { run(); });
    } catch (const std::exception& e) {
        direct_.close();
        err = std::string("cannot start the file read thread: ") + e.what();
        return false;
    }
    return true;
}

void BankReads::set_banks(uint8_t* base, int banks, uint64_t bank_bytes, std::function<bool(int, bool)> idle) {
    std::lock_guard<std::mutex> g(mu_);
    base_ = base;
    banks_ = base ? std::min(banks, kWaves) : 0;
    bank_bytes_ = down(bank_bytes);
    idle_ = std::move(idle);
    state_.assign((size_t) banks_, Bank::Free);
    next_bank_ = 0;
}

int BankReads::push(const std::vector<Blob>& blobs) {
    std::deque<Wave> made;
    uint64_t used = 0;
    for (const Blob& b : blobs) {
        const uint64_t a0 = down(b.off), a1 = up(b.off + b.bytes);
        const uint64_t alone = b.ram ? up(b.bytes) : a1 - a0;
        if (b.bytes == 0 || alone > bank_bytes_ || alone > kMostRun) return 0;
        Wave* w = made.empty() ? nullptr : &made.back();
        // a file blob that starts where the last read ends (or in its last block) makes that read longer
        if (w && !b.ram && !w->runs.empty() && w->blobs.back().ram == nullptr) {
            Run& r = w->runs.back();
            const uint64_t end = r.off + r.bytes, more = a1 > end ? a1 - end : 0;
            if (a0 >= r.off && a0 <= end && r.bytes + more <= kMostRun && used + more <= bank_bytes_) {
                w->at.push_back(r.at + (b.off - r.off));
                w->blobs.push_back(b);
                r.need = (uint32_t) std::max<uint64_t>(r.need, b.off + b.bytes - r.off);
                r.bytes += (uint32_t) more;
                used += more;
                continue;
            }
        }
        if (!w || used + alone > bank_bytes_ || w->runs.size() + 1 >= (size_t) kRuns) {
            made.emplace_back();
            w = &made.back();
            used = 0;
        }
        w->blobs.push_back(b);
        if (b.ram) {
            w->at.push_back(used);
        } else {
            w->at.push_back(used + (b.off - a0));
            w->runs.push_back({a0, (uint32_t) (a1 - a0), (uint32_t) (b.off + b.bytes - a0), used});
        }
        used += alone;
    }
    const int n = (int) made.size();
    if (n == 0) return 0;
    bool wake = false;
    {
        std::lock_guard<std::mutex> g(mu_);
        for (Wave& w : made) queue_.push_back(std::move(w));
        wake = in_wait_;
    }
    cv_.notify_all();
    if (wake) direct_.wake();
    return n;
}

int BankReads::drop_unread() {
    std::lock_guard<std::mutex> g(mu_);
    while (!queue_.empty() && queue_.back().bank < 0) queue_.pop_back();
    return (int) queue_.size();
}

int BankReads::take(std::vector<Landed>& landed, std::string& err) {
    landed.clear();
    std::unique_lock<std::mutex> lk(mu_);
    if (queue_.empty() || !base_) {
        err = "no expert read is queued";
        return -1;
    }
    cv_.wait(lk, [&] { return queue_.front().bank >= 0 && queue_.front().left == 0; });
    const Wave w = std::move(queue_.front());
    queue_.pop_front();
    if (w.failed) {
        state_[(size_t) w.bank] = Bank::Free;
        err = "cannot read an expert from the pack";
        return -1;
    }
    const uint8_t* bank = base_ + (uint64_t) w.bank * bank_bytes_;
    for (size_t i = 0; i < w.blobs.size(); ++i) landed.push_back({bank + w.at[i], w.blobs[i].bytes, w.blobs[i].id});
    return w.bank;
}

void BankReads::release(int bank) {
    bool wake = false;
    {
        std::lock_guard<std::mutex> g(mu_);
        if (bank < 0 || bank >= banks_) return;
        state_[(size_t) bank] = Bank::Released;
        wake = in_wait_;
    }
    cv_.notify_all();
    if (wake) direct_.wake();
}

void BankReads::cancel() {
    std::unique_lock<std::mutex> lk(mu_);
    if (!thread_.joinable()) return;
    cancel_ = true;
    while (!queue_.empty() && queue_.back().bank < 0) queue_.pop_back();
    cv_.notify_all();
    cv_.wait(lk, [&] { return reading_ == 0 && !asking_; });
    queue_.clear();
    std::fill(state_.begin(), state_.end(), Bank::Free);
    cancel_ = false;
}

uint64_t BankReads::bytes_read() const {
    std::lock_guard<std::mutex> g(mu_);
    return bytes_;
}

BankReads::Wave* BankReads::next() {
    for (Wave& w : queue_)
        if (w.bank < 0) return &w;
    return nullptr;
}

// A read's end (the lock held): short, or refused by the unbuffered handle, its bytes come through the file cache.
void BankReads::land(Wave& w, Run& r, bool ok) {
    r.done = true;
    if (!ok && !platform::pread_all(fd_, base_ + (uint64_t) w.bank * bank_bytes_ + r.at, r.need, r.off)) w.failed = true;
    bytes_ += r.need;
    if (--w.left == 0) {
        --reading_;
        cv_.notify_all();
    }
}

// The reads of a wave whose bank is chosen (the lock held).
void BankReads::start(Wave& w) {
    uint8_t* bank = base_ + (uint64_t) w.bank * bank_bytes_;
    for (size_t i = 0; i < w.blobs.size(); ++i)
        if (w.blobs[i].ram) std::memcpy(bank + w.at[i], w.blobs[i].ram, w.blobs[i].bytes);
    w.left = (int) w.runs.size();
    if (w.left == 0) {
        cv_.notify_all();
        return;
    }
    ++reading_;
    std::string err;
    for (size_t i = 0; i < w.runs.size(); ++i) {
        Run& r = w.runs[i];
        const uint64_t tag = (uint64_t) w.bank * kRuns + i;
        if (!direct_.is_open() || !direct_.submit(r.off, bank + r.at, r.bytes, tag, err)) land(w, r, false);
    }
}

void BankReads::run() {
    platform::Completion done[64];
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        // the next waves into the banks that are free, in the ring's order
        bool held = false;      // the next bank's copies are still under way
        for (Wave* w = next(); w && !cancel_ && banks_ > 0 && reading_ < kReading; w = next()) {
            Bank& b = state_[(size_t) next_bank_];
            if (b == Bank::Held) break;
            if (b == Bank::Released) {
                const int bank = next_bank_;
                const bool wait = reading_ == 0;
                asking_ = true;
                lk.unlock();
                const bool ready = !idle_ || idle_(bank, wait);
                lk.lock();
                asking_ = false;
                if (cancel_) {
                    cv_.notify_all();
                    break;
                }
                if (!ready) {
                    held = true;
                    break;
                }
                state_[(size_t) bank] = Bank::Free;
                continue;       // the queue may have changed meanwhile
            }
            b = Bank::Held;
            w->bank = next_bank_;
            next_bank_ = (next_bank_ + 1) % banks_;
            start(*w);
        }
        if (reading_ > 0) {
            in_wait_ = !held;
            lk.unlock();
            const int n = direct_.wait(done, 64, held ? 1 : -1);
            lk.lock();
            in_wait_ = false;
            for (int i = 0; i < n; ++i) {
                if (done[i].tag == platform::DirectFile::WAKE_TAG) continue;
                const int bank = (int) (done[i].tag / kRuns);
                for (Wave& w : queue_) {
                    if (w.bank != bank || w.left == 0) continue;
                    Run& r = w.runs[(size_t) (done[i].tag % kRuns)];
                    land(w, r, done[i].ok && done[i].bytes >= r.need);
                    break;
                }
            }
            if (n <= 0 && !held) {   // the file's queue failed: what is under way comes through the cache, and all after it
                direct_.close();
                for (Wave& w : queue_)
                    for (Run& r : w.runs)
                        if (w.bank >= 0 && w.left > 0 && !r.done) land(w, r, false);
            }
            continue;
        }
        if (quit_) return;
        if (held) {             // idle() was asked to wait and said no: ask again soon
            cv_.wait_for(lk, std::chrono::milliseconds(1));
            continue;
        }
        cv_.wait(lk, [&] {
            return quit_ || (next() && !cancel_ && banks_ > 0 && state_[(size_t) next_bank_] != Bank::Held);
        });
    }
}

}  // namespace basalt::core
