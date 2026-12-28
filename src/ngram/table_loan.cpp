// src/ngram/table_loan.cpp - see include/basalt/ngram/table_loan.hpp.
#include "basalt/ngram/table_loan.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/refused.hpp"

#include <algorithm>
#include <exception>
#include <utility>

namespace basalt::ngram {
namespace {
constexpr uint64_t kDoubt = 1ull << 30;   // a reading this much above what is needed is taken without waiting for the device
constexpr auto kReadingAge = std::chrono::milliseconds(500);
constexpr auto kActive = std::chrono::milliseconds(100);   // a reader this recent: requests run
constexpr auto kQuiet = std::chrono::seconds(3);           // no reader for so long: nobody writes, and no prompt is between two chunks
constexpr auto kLook = std::chrono::milliseconds(500);     // between two looks for room
uint64_t short_of(uint64_t need, uint64_t have) { return need > have ? need - have : 0; }
double gib(uint64_t b) { return (double) b / 1073741824.0; }
std::chrono::steady_clock::duration seconds(double s) {
    return std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(s));
}
}  // namespace

TableLoan::TableLoan(uint64_t n_rows, uint32_t row_bytes, LoanOptions options, LoanOps ops)
    : n_rows_(n_rows), row_bytes_(row_bytes), bytes_(n_rows * row_bytes), o_(options), ops_(std::move(ops)),
      first_row_((uint32_t) n_rows), keep_(options.keep), least_(options.least), started_at_(Clock::now()), from_(bytes_) {
    going_.reserve(16);
    in_air_.reserve(16);
}

TableLoan::~TableLoan() {
    stop();
    const std::lock_guard<std::mutex> lk(take_mu_);
    if (held_.load() > 0) (void) give_back(bytes_);
}

void TableLoan::start() {
    if (thread_.joinable()) return;
    stop_ = false;
    asleep_ = false;
    asleep_read_ = 0;
    gave_ = false;
    seen_free_ = 0;
    moved_ = false;
    fill_from_ = {};
    {
        const std::lock_guard<std::mutex> lk(take_mu_);
        gave_at_ = {};
    }
    owner_ = std::this_thread::get_id();
    started_at_ = Clock::now();
    thread_ = std::thread([this] { run(); });
}

void TableLoan::stop() {
    {
        const std::lock_guard<std::mutex> lk(run_mu_);
        stop_ = true;
    }
    run_cv_.notify_all();
    {
        const std::lock_guard<std::mutex> lk(air_mu_);
    }
    air_cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

TableLoan::Reading TableLoan::reading() {
    read_at_ns_.store(Clock::now().time_since_epoch().count(), std::memory_order_relaxed);
    Reading r;
    r.lock_ = std::shared_lock<std::shared_mutex>(read_mu_);
    r.era_ = era_.load(std::memory_order_acquire);   // (it changes under the exclusive side only)
    r.loan_ = this;
    {
        const std::lock_guard<std::mutex> lk(air_mu_);
        if (!in_air_.empty() && in_air_.back().first == r.era_) {
            ++in_air_.back().second;
        } else {
            bool found = false;
            for (auto& [e, c] : in_air_) {
                if (e == r.era_) {
                    ++c;
                    found = true;
                    break;
                }
            }
            if (!found) in_air_.push_back({r.era_, 1});
        }
    }
    return r;
}

void TableLoan::ended(uint64_t era) {
    bool notify = false;
    {
        const std::lock_guard<std::mutex> lk(air_mu_);
        for (auto it = in_air_.begin(); it != in_air_.end(); ++it) {
            if (it->first != era) continue;
            if (--it->second == 0) {
                in_air_.erase(it);
                notify = true;
            }
            break;
        }
    }
    if (notify) air_cv_.notify_all();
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

uint64_t TableLoan::raise(uint64_t bytes) {
    const uint64_t old = from_;
    uint64_t to = old;
    while (to < bytes_ && to - old < bytes) to = std::min(bytes_, (to / o_.piece + 1) * o_.piece);
    if (to == old) return 0;
    if (filling_) spoiled_ = true;   // the piece being filled would lie apart from the rest
    going_.push_back({old, to});
    const std::lock_guard<std::shared_mutex> lk(read_mu_);   // every reader has launched what reads the old rows
    set_from(to);
    ++era_;
    return to - old;
}

uint64_t TableLoan::drop_going(bool settled) {
    if (going_.empty()) return 0;
    uint64_t freed = 0;
    bool any_dropped = false;
    size_t keep = 0;
    for (size_t i = 0; i < going_.size(); ++i) {
        const Going g = going_[i];
        if (!settled && g.need_settle) {
            going_[keep++] = g;
            continue;
        }
        any_dropped = true;
        for (uint64_t at = g.from; at < g.to;) {
            const uint64_t end = std::min(bytes_, (at / o_.piece + 1) * o_.piece);
            // off the count before it is free: the engine may read the free memory at this moment
            held_.fetch_sub(end - at);
            ops_.lent(-(int64_t) (end - at));
            if (ops_.drop(at, end - at)) freed += end - at;
            at = end;
        }
    }
    going_.resize(keep);
    if (any_dropped) {
        gave_ = true;
        room_at_ = {};
        gave_at_ = Clock::now();
    }
    return freed;
}

uint64_t TableLoan::give_back(uint64_t bytes) {
    uint64_t going = 0;
    for (const Going& g : going_) going += g.to - g.from;   // the thread's: nobody's either
    if (bytes > going) (void) raise(bytes - going);
    if (going_.empty()) return 0;
    if (!ops_.settle()) {
        // The device failed: its memory stays where work may still read it; do not let retire() drop it unsettled.
        for (Going& g : going_) g.need_settle = true;
        return 0;
    }
    return drop_going(true);
}

uint64_t TableLoan::retire(uint64_t bytes) {
    uint64_t gone = 0;
    uint64_t wait_era = 0;
    {
        const std::lock_guard<std::mutex> lk(take_mu_);
        gone = raise(bytes);
        if (gone == 0) return 0;
        wait_era = era_.load(std::memory_order_acquire) - 1;
    }
    // Without take_mu_: the owner takes memory meanwhile, and its work may wait for it.
    {
        std::unique_lock<std::mutex> lk(air_mu_);
        const auto drained = [&] {
            return stop_.load() ||
                   std::none_of(in_air_.begin(), in_air_.end(),
                                [wait_era](const auto& p) { return p.first <= wait_era; });
        };
        while (!drained()) air_cv_.wait_for(lk, std::chrono::milliseconds(1), drained);
        if (stop_.load()) return 0;   // the destructor drops them
    }
    const std::lock_guard<std::mutex> lk(take_mu_);
    // If an owner give_back() ran meanwhile and ops_.settle() failed, every pending piece is marked need_settle and
    // must stay until a future give_back() settles the device.
    const bool all_unsettled =
        !going_.empty() &&
        std::all_of(going_.begin(), going_.end(), [](const Going& g) { return g.need_settle; });
    if (all_unsettled) return 0;
    (void) drop_going(false);   // drops only entries not waiting on ops_.settle() (unless the owner already dropped them)
    moved_ = true;
    return gone;
}

void TableLoan::want(uint64_t bytes, core::LentAsk how) {
    if (!owner()) {   // no wait for the device from here, nor for the owner's readers
        if (held_.load() == 0) return;
        const uint64_t lacks = std::max({how == core::LentAsk::Refused ? bytes : 0,
                                         how == core::LentAsk::Host ? 0 : short_of(bytes + least_, ops_.free_bytes()),
                                         short_of(bytes + (how == core::LentAsk::Host ? 0 : o_.host_least), ops_.host_free())});
        for (uint64_t was = asked_.load(); lacks > was && !asked_.compare_exchange_weak(was, lacks);) {}
        run_cv_.notify_all();
        return;
    }
    const std::lock_guard<std::mutex> lk(take_mu_);
    const Clock::time_point t0 = Clock::now();
    const bool host_only = how == core::LentAsk::Host, refused = how == core::LentAsk::Refused;
    if (!host_only) {
        ++takes_;
        take_at_ = t0;
    }
    if (held_.load() == 0) return;
    const uint64_t host_lacks = short_of(bytes + (host_only ? 0 : o_.host_least), ops_.host_free());
    const int64_t need = (int64_t) (bytes + least_), taken = how == core::LentAsk::Take || refused ? (int64_t) bytes : 0;
    uint64_t lacks = refused ? bytes : 0;
    if (!host_only && !refused) {
        const bool fresh = t0 - room_at_ < kReadingAge && room_ >= need;
        if (!fresh) {
            // A reading that is not far above the need is taken again with what was taken a moment ago in it.
            room_ = (int64_t) ops_.free_bytes();
            if (room_ < need + (int64_t) kDoubt) {
                ops_.look();
                room_ = (int64_t) ops_.free_bytes();
            }
            room_at_ = Clock::now();
        }
        if (room_ < need) lacks = (uint64_t) (need - room_);
    }
    if (lacks == 0 && host_lacks == 0) {
        room_ -= taken;
        return;
    }
    const uint64_t gave = give_back(std::max(lacks, host_lacks) + o_.slack);
    room_ = (refused ? 0 : room_) + (int64_t) gave - taken;
    room_at_ = host_only ? Clock::time_point{} : Clock::now();
    if (gave > 0)
        basalt::log::info("basalt ple", "the n-gram table gave %.2f GiB of GPU memory back in %.1f ms%s: %.2f of its %.2f GiB stay "
                          "there, the rest is read from the SSD", gib(gave),
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                          host_lacks > lacks ? ", as Windows counts it against RAM and page file" : "", gib(bytes_ - from_), gib(bytes_));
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
    if (held_.load() == 0) return;
    ops_.look();
    const uint64_t left = ops_.free_bytes();
    if (left >= keep) return;
    if (const uint64_t gave = give_back(keep - left); gave > 0)
        basalt::log::info("basalt ple", "the n-gram table gave %.2f GiB of GPU memory back for the reserve that was asked for: %.2f of "
                          "its %.2f GiB stay there, the rest is read from the SSD", gib(gave), gib(bytes_ - from_), gib(bytes_));
}

bool TableLoan::fill_next() {
    if (full() || asleep_ || Clock::now() < others_until_) return false;
    const uint64_t takes = takes_.load();
    if (takes != looked_takes_) {   // what was just taken would be filled over
        if (since(take_at_.load()) < o_.take_s) return false;
        ops_.look();
        looked_takes_ = takes;
    }
    // the host's part before the lock, as Windows may grow its page file for it; asked for only where the device has room
    const uint64_t left = ops_.free_bytes(), floor = keep_ + 2 * o_.slack;
    if (left < floor) return false;
    uint64_t at = 0, end = 0;
    {
        const std::lock_guard<std::mutex> lk(take_mu_);
        end = from_;
    }
    if (end == 0 || !ops_.host_room(std::min(o_.piece, end), std::min(end, left - floor))) return false;
    {
        const std::lock_guard<std::mutex> lk(take_mu_);
        if (takes_.load() != takes || !going_.empty()) return false;   // someone took some meanwhile
        const Clock::time_point t = Clock::now();
        if (from_ == 0 || std::chrono::duration<double>(t - gave_at_).count() < o_.calm_s) return false;
        end = from_;
        at = (from_ - 1) / o_.piece * o_.piece;
        // twice the slack above the margin: what a take gave back is not filled again until something else freed memory
        if (ops_.free_bytes() < keep_ + 2 * o_.slack + (end - at)) return false;
        if (!ops_.back(at, end - at)) {
            gave_at_ = t;   // the driver has less than it says: not again at once
            return false;
        }
        held_.fetch_add(end - at);
        filling_ = moved_ = true;
        spoiled_ = false;
        room_at_ = {};
    }
    bool ok = false;
    std::exception_ptr thrown;
    try {
        ok = ops_.fill(at, end - at);
    } catch (...) {
        thrown = std::current_exception();
    }
    const std::lock_guard<std::mutex> lk(take_mu_);
    filling_ = false;
    if (ok && !spoiled_) {
        ops_.lent((int64_t) (end - at));
        set_from(at);   // the bytes are there: a reader may see them from now on
        return true;
    }
    held_.fetch_sub(end - at);
    (void) ops_.drop(at, end - at);   // no reader ever saw the piece
    if (!ok) gave_at_ = Clock::now();
    if (thrown) std::rethrow_exception(thrown);
    return false;
}

void TableLoan::watch_others() {
    const uint64_t takes = takes_.load();
    if (takes != seen_takes_ || moved_ || since(take_at_.load()) < o_.own_s) {
        seen_takes_ = takes;
        moved_ = false;
        seen_free_ = 0;
        return;
    }
    // what the table holds comes and goes with the loan itself
    const bool first = seen_free_ == 0;
    if (first) ops_.look();   // what the engine took is none of the others'
    const uint64_t now = ops_.free_bytes() + held_bytes();
    if (first || now + o_.others_fall > seen_free_) {
        seen_free_ = std::max(seen_free_, now);
        return;
    }
    if (takes_.load() != takes) return;   // the engine took some meanwhile
    const uint64_t took = seen_free_ - now;
    seen_free_ = now;
    others_until_ = Clock::now() + seconds(o_.others_calm_s);
    const uint64_t want = o_.keep + std::max(o_.others_room, took), left = ops_.free_bytes();
    if (left >= want) return;
    if (const uint64_t gave = retire(want - left); gave > 0)
        basalt::log::info("basalt ple", "the n-gram table gave %.2f GiB of GPU memory back: other programs took %.2f GiB and may want more; "
                          "%.2f of its %.2f GiB stay there, the rest is read from the SSD", gib(gave), gib(took), gib(held_bytes()), gib(bytes_));
}

void TableLoan::idle_rule() {
    const int64_t read = read_at_ns_.load(std::memory_order_relaxed);
    if (asleep_) {
        asleep_ = read == asleep_read_;
        return;
    }
    const Clock::time_point used = std::max(started_at_, Clock::time_point(Clock::duration(read)));
    if (o_.idle_s <= 0 || held_bytes() == 0 || since(used) < o_.idle_s) return;
    asleep_ = true;
    asleep_read_ = read;
    const uint64_t takes_before = takes_.load();
    uint64_t gave = 0;
    // a few pieces at a time: whoever comes now keeps what is left
    while (!stop_ && held_bytes() > 0 && read_at_ns_.load(std::memory_order_relaxed) == read) {
        const uint64_t went = retire(8 * o_.piece);
        if (went == 0) break;   // what is left waits for the owner, whose wait for the device failed
        gave += went;
    }
    if (takes_.load() == takes_before) {
        const std::lock_guard<std::mutex> lk(take_mu_);
        if (takes_.load() == takes_before) {
            gave_at_ = {};   // do not retain the calm_s delay on wake
            gave_ = false;   // it returns as after the start, beside the request that wakes it
        }
    }
    if (gave > 0)
        basalt::log::info("basalt ple", "the n-gram table gave its %.2f GiB of GPU memory back: no request for %.0f s; it returns with the next one",
                          gib(gave), o_.idle_s);
}

void TableLoan::ease() {
    if (const uint64_t asked = asked_.exchange(0); asked > 0) {
        if (const uint64_t gave = retire(asked + o_.slack); gave > 0)
            basalt::log::info("basalt ple", "the n-gram table gave %.2f GiB of GPU memory back for the engine's work beside the replies", gib(gave));
    }
    watch_others();
    idle_rule();
    if (held_bytes() == 0) return;
    if (ops_.free_bytes() < o_.least) {
        if (const uint64_t gave = retire(o_.least + o_.slack); gave > 0)
            basalt::log::info("basalt ple", "the n-gram table gave %.2f GiB of GPU memory back: what was left free was used, "
                              "by other programs or by this engine's own reads", gib(gave));
    }
    const uint64_t left = ops_.host_free();
    // a page file Windows makes larger serves the others as well, and the table stays
    if (left >= o_.host_low || ops_.host_room(0, 0)) return;
    const uint64_t gave = retire(o_.host_keep - left);
    others_until_ = std::max(others_until_, Clock::now() + seconds(o_.host_calm_s));
    if (gave > 0)
        basalt::log::info("basalt ple", "the n-gram table gave %.2f GiB of GPU memory back: Windows had %.2f GiB of RAM and page file left "
                          "for all programs, and GPU memory counts there too", gib(gave), gib(left));
}

void TableLoan::let_prompts_read() {
    std::unique_lock<std::mutex> lk(run_mu_);
    while (!stop_ && fetching_.load() > 0 && asked_.load() == 0) run_cv_.wait_for(lk, std::chrono::milliseconds(5));
}

void TableLoan::run() {
    ops_.enter();
    platform::ready_for_refusals();
    while (!stop_) {
        char why[160] = "";   // (said after the catch block: platform/refused.hpp)
        try {
            turn();
            continue;
        } catch (const std::exception& e) {   // most likely no RAM: the table is the first thing to do without
            std::strncpy(why, e.what(), sizeof why - 1);
        }
        if (Clock::now() >= others_until_)
            basalt::log::warn("basalt ple", "filling free GPU memory with the n-gram table stops for %.0f s (%s): the rows that are not "
                              "there come from the SSD", o_.others_calm_s, why);
        others_until_ = Clock::now() + seconds(o_.others_calm_s);
        std::unique_lock<std::mutex> lk(run_mu_);
        run_cv_.wait_for(lk, kLook, [this] { return stop_.load(); });
    }
}

void TableLoan::turn() {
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
    if (more) {
        if (fill_from_ == Clock::time_point{}) {
            fill_from_ = t0;
            fill_had_ = before;
        }
        fill_to_ = t1;
    }
    // (a take of the engine stops it for a moment only: one line for all of it)
    if (fill_from_ != Clock::time_point{} && (full() || (!more && t1 - fill_to_ > kQuiet))) {
        const uint64_t held = held_bytes();
        basalt::log::info("basalt ple", "%.2f GiB of the n-gram table read into free GPU memory in %.1f s: %.2f of its %.2f GiB "
                          "are there now, until something else wants the memory", gib(held - std::min(fill_had_, held)),
                          std::chrono::duration<double>(fill_to_ - fill_from_).count(), gib(held), gib(bytes_));
        fill_from_ = {};
    }
    if (!more || full()) {
        ops_.rest();
        const bool taken = !full() && takes_.load() != looked_takes_;   // the engine takes memory: soon again
        std::unique_lock<std::mutex> lk(run_mu_);
        run_cv_.wait_for(lk, taken ? seconds(o_.take_s) : Clock::duration(kLook), [this] { return stop_ || asked_.load() > 0; });
    } else if (since_read() < kActive) {
        // a fifth of the time then: the SSD and the memory bus are the requests' first
        std::unique_lock<std::mutex> lk(run_mu_);
        run_cv_.wait_for(lk, std::min<Clock::duration>(4 * (t1 - t0), std::chrono::milliseconds(250)), [this] { return stop_ || asked_.load() > 0; });
    }
}

}  // namespace basalt::ngram
