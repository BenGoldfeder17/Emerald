// src/ngram/table_loan.cpp - see include/basalt/ngram/table_loan.hpp.
#include "basalt/ngram/table_loan.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <utility>

namespace basalt::ngram {
namespace {
constexpr uint64_t kDoubt = 1ull << 30;   // a reading this much above what is needed is taken without waiting for the device
constexpr auto kReadingAge = std::chrono::milliseconds(500);
constexpr auto kActive = std::chrono::milliseconds(100);   // a reader this recent: requests run
constexpr auto kQuiet = std::chrono::seconds(3);           // no reader for so long: nobody writes, and no prompt is between two chunks
constexpr auto kLook = std::chrono::milliseconds(500);     // between two looks for room
double gib(uint64_t b) { return (double) b / 1073741824.0; }
}  // namespace

TableLoan::TableLoan(uint64_t n_rows, uint32_t row_bytes, LoanOptions options, LoanOps ops)
    : n_rows_(n_rows), row_bytes_(row_bytes), bytes_(n_rows * row_bytes), o_(options), ops_(std::move(ops)),
      first_row_((uint32_t) n_rows), keep_(options.keep), least_(options.least), from_(bytes_) {}

TableLoan::~TableLoan() {
    stop();
    const std::lock_guard<std::mutex> lk(take_mu_);
    if (from_ < bytes_) give_back(bytes_ - from_);
}

void TableLoan::start() {
    if (thread_.joinable()) return;
    stop_ = false;
    thread_ = std::thread([this] { run(); });
}

void TableLoan::stop() {
    {
        const std::lock_guard<std::mutex> lk(run_mu_);
        stop_ = true;
    }
    run_cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

std::shared_lock<std::shared_mutex> TableLoan::reading() {
    read_at_ns_.store(Clock::now().time_since_epoch().count(), std::memory_order_relaxed);
    return std::shared_lock<std::shared_mutex>(read_mu_);
}

size_t TableLoan::below(const uint32_t* rows, size_t n, uint32_t first, uint32_t* out) {
    size_t left = 0;
    for (size_t i = 0; i < n; ++i) {
        const bool here = rows[i] >= first;
        out[i] = here ? kNone : rows[i];
        left += here ? 0 : 1;
    }
    return left;
}

void TableLoan::set_from(uint64_t from) {
    from_ = from;
    first_row_.store((uint32_t) ((from + row_bytes_ - 1) / row_bytes_), std::memory_order_release);
}

void TableLoan::give_back(uint64_t bytes) {
    const uint64_t old = from_;
    uint64_t to = old;
    while (to < bytes_ && to - old < bytes) to = std::min(bytes_, (to / o_.piece + 1) * o_.piece);
    if (to == old) return;
    if (filling_) spoiled_ = true;   // the piece being filled would lie apart from the rest
    {
        const std::lock_guard<std::shared_mutex> lk(read_mu_);   // every reader has launched what reads the old rows
        set_from(to);
    }
    ops_.settle();
    for (uint64_t at = old; at < to;) {
        const uint64_t end = std::min(bytes_, (at / o_.piece + 1) * o_.piece);
        ops_.drop(at, end - at);
        at = end;
    }
    gave_ = true;
    held_.fetch_sub(to - old);
    ops_.lent(-(int64_t) (to - old));
    gave_at_ = Clock::now();
}

void TableLoan::want(uint64_t bytes, core::LentAsk how) {
    const std::lock_guard<std::mutex> lk(take_mu_);
    ++takes_;
    if (from_ == bytes_) return;
    const bool refused = how == core::LentAsk::Refused;
    const int64_t need = (int64_t) (bytes + least_), taken = how == core::LentAsk::Ready ? 0 : (int64_t) bytes;
    const Clock::time_point t0 = Clock::now();
    if (!refused) {
        if (t0 - room_at_ < kReadingAge && room_ >= need) {
            room_ -= taken;
            return;
        }
        // The driver counts an allocation only once the device has caught up: a reading that is not far above the need is
        // taken again after that.
        room_ = (int64_t) ops_.free_bytes();
        if (room_ < need + (int64_t) kDoubt) {
            ops_.settle();
            room_ = (int64_t) ops_.free_bytes();
        }
        room_at_ = Clock::now();
        if (room_ >= need) {
            room_ -= taken;
            return;
        }
    }
    const uint64_t before = bytes_ - from_;
    give_back((refused ? bytes : (uint64_t) (need - room_)) + o_.slack);
    const uint64_t gave = before - (bytes_ - from_);
    room_ = (refused ? 0 : room_) + (int64_t) gave - taken;
    room_at_ = Clock::now();
    basalt::log::info("basalt ple", "the n-gram table gave %.2f GiB of GPU memory back in %.1f ms: %.2f of its %.2f GiB stay "
                      "there, the rest is read from the SSD", gib(gave),
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), gib(bytes_ - from_), gib(bytes_));
}

void TableLoan::set_margin(uint64_t keep) {
    const std::lock_guard<std::mutex> lk(take_mu_);
    ++takes_;   // the engine's doing too: the looks at the free memory start again from here
    const bool more = keep > o_.keep;
    keep_ = more ? keep : o_.keep;
    least_ = more ? keep : o_.least;
    room_at_ = {};
    if (!more) return;
    if (filling_) spoiled_ = true;   // that piece has its memory already
    if (from_ == bytes_) return;
    ops_.settle();
    const uint64_t before = bytes_ - from_, left = ops_.free_bytes();
    if (left < keep) give_back(keep - left);
    if (const uint64_t gave = before - (bytes_ - from_); gave > 0)
        basalt::log::info("basalt ple", "the n-gram table gave %.2f GiB of GPU memory back for the reserve that was asked for: %.2f of "
                          "its %.2f GiB stay there, the rest is read from the SSD", gib(gave), gib(bytes_ - from_), gib(bytes_));
}

bool TableLoan::fill_next() {
    if (Clock::now() < others_until_) return false;
    // what was taken since shows in the free memory once the device has caught up (not under the lock: takers go on)
    if (const uint64_t n = takes_.load(); n != settled_takes_) {
        ops_.settle();
        settled_takes_ = n;
    }
    // the host's part before the lock, as Windows may grow its page file for it; asked for only where the device has room
    if (full() || ops_.free_bytes() < keep_ + 2 * o_.slack || !ops_.host_room(o_.piece)) return false;
    uint64_t at = 0, end = 0;
    {
        const std::lock_guard<std::mutex> lk(take_mu_);
        if (takes_.load() != settled_takes_) return false;   // someone took some meanwhile
        const Clock::time_point t = Clock::now();
        if (from_ == 0 || std::chrono::duration<double>(t - gave_at_).count() < o_.calm_s) return false;
        end = from_;
        at = (from_ - 1) / o_.piece * o_.piece;
        // twice the slack above the margin: what a take gave back is not filled again until something else freed memory
        if (ops_.free_bytes() < keep_ + 2 * o_.slack + (end - at)) return false;
        ops_.lent((int64_t) (end - at));
        if (!ops_.back(at, end - at)) {
            ops_.lent(-(int64_t) (end - at));
            gave_at_ = t;   // the driver has less than it says: not again at once
            return false;
        }
        held_.fetch_add(end - at);
        filling_ = filled_ = true;
        spoiled_ = false;
        room_at_ = {};
    }
    const bool ok = ops_.fill(at, end - at);
    const std::lock_guard<std::mutex> lk(take_mu_);
    filling_ = false;
    if (ok && !spoiled_) {
        set_from(at);   // the bytes are there: a reader may see them from now on
        return true;
    }
    ops_.drop(at, end - at);   // no reader ever saw the piece
    held_.fetch_sub(end - at);
    ops_.lent(-(int64_t) (end - at));
    if (!ok) gave_at_ = Clock::now();
    return false;
}

void TableLoan::watch_others() {
    const Clock::time_point t = Clock::now();
    const uint64_t takes = takes_.load();
    if (takes != seen_takes_) {
        seen_takes_ = takes;
        took_at_ = t;
        seen_free_ = 0;
    }
    if (filled_ || std::chrono::duration<double>(t - took_at_).count() < o_.own_s) {
        filled_ = false;
        seen_free_ = 0;
        return;
    }
    // what the table holds comes and goes with the loan itself
    const auto look = [this] { return ops_.free_bytes() + held_bytes(); };
    if (seen_free_ == 0) {   // from here on: once the device has caught up with what the engine took
        ops_.settle();
        seen_free_ = look();
        return;
    }
    uint64_t now = look();
    if (now + o_.others_fall <= seen_free_) {
        ops_.settle();
        now = look();
    }
    if (now + o_.others_fall > seen_free_) {
        seen_free_ = std::max(seen_free_, now);
        return;
    }
    const std::lock_guard<std::mutex> lk(take_mu_);
    if (takes_.load() != takes) return;   // the engine took some meanwhile
    const uint64_t took = seen_free_ - now;
    seen_free_ = now;
    others_until_ = t + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(o_.others_calm_s));
    room_at_ = {};
    const uint64_t want = o_.keep + std::max(o_.others_room, took), left = ops_.free_bytes(), before = bytes_ - from_;
    if (left < want) give_back(want - left);
    if (const uint64_t gave = before - (bytes_ - from_); gave > 0)
        basalt::log::info("basalt ple", "the n-gram table gave %.2f GiB of GPU memory back: other programs took %.2f GiB and may want more; "
                          "%.2f of its %.2f GiB stay there, the rest is read from the SSD", gib(gave), gib(took), gib(bytes_ - from_), gib(bytes_));
}

void TableLoan::ease() {
    watch_others();
    if (ops_.free_bytes() < o_.least) {
        const std::lock_guard<std::mutex> lk(take_mu_);
        const uint64_t before = bytes_ - from_;
        give_back(o_.least + o_.slack);
        if (const uint64_t gave = before - (bytes_ - from_); gave > 0)
            basalt::log::info("basalt ple", "the n-gram table gave %.2f GiB of GPU memory back: other programs or late allocations took "
                              "what was left free", gib(gave));
    }
    const uint64_t left = ops_.host_free();
    if (left >= o_.host_low) return;
    const std::lock_guard<std::mutex> lk(take_mu_);
    const uint64_t before = bytes_ - from_;
    give_back(2 * o_.host_low - left);
    if (const uint64_t gave = before - (bytes_ - from_); gave > 0)
        basalt::log::info("basalt ple", "the n-gram table gave %.2f GiB of GPU memory back: Windows had %.2f GiB of RAM and page file left "
                          "for all programs, and GPU memory counts there too", gib(gave), gib(left));
}

void TableLoan::let_prompts_read() {
    std::unique_lock<std::mutex> lk(run_mu_);
    while (!stop_ && fetching_.load() > 0) run_cv_.wait_for(lk, std::chrono::milliseconds(5));
}

void TableLoan::run() {
    ops_.enter();
    Clock::time_point began{};
    uint64_t had = 0;
    for (;;) {
        let_prompts_read();
        ease();
        const Clock::time_point t0 = Clock::now();
        const uint64_t before = held_bytes();
        // Beside requests the first filling goes on, slowly; what conversations took back returns when it is quiet.
        const auto since_read = [this] {
            return Clock::duration(Clock::now().time_since_epoch().count() - read_at_ns_.load(std::memory_order_relaxed));
        };
        const bool more = !(gave_ && since_read() < kQuiet) && fill_next();
        const Clock::time_point t1 = Clock::now();
        if (more && began == Clock::time_point{}) {
            began = t0;
            had = before;
        }
        if (began != Clock::time_point{} && (!more || full())) {
            basalt::log::info("basalt ple", "%.2f GiB of the n-gram table read into free GPU memory in %.1f s: %.2f of its %.2f GiB "
                              "are there now, until something else wants the memory", gib(held_bytes() - std::min(had, held_bytes())),
                              std::chrono::duration<double>(t1 - began).count(), gib(held_bytes()), gib(bytes_));
            began = {};
        }
        std::unique_lock<std::mutex> lk(run_mu_);
        if (!more || full()) {
            lk.unlock();
            ops_.rest();
            lk.lock();
            run_cv_.wait_for(lk, kLook, [this] { return stop_; });
        } else {
            // a fifth of the time then: the SSD and the memory bus are the requests' first
            if (since_read() < kActive)
                run_cv_.wait_for(lk, std::min<Clock::duration>(4 * (t1 - t0), std::chrono::milliseconds(250)), [this] { return stop_; });
        }
        if (stop_) return;
    }
}

}  // namespace basalt::ngram
