// src/program/serve/slow_notice.hpp - whether replies have become several times slower than they were because the GPU's clock
// is probably stuck.  Some N1X laptops do that (docs/known-issues.md, slow-gpu-clock): the tools that show the clock may show a
// usual one meanwhile, and only hibernating is known to help.  A false alarm tells somebody to hibernate a laptop for nothing,
// so in doubt the rule says nothing.
//
// It compares a decode window only with windows of as many rows at a like depth of the conversation, by their median since the
// start, and it judges blocks: windows in a row, kBlockMs long, of a reply that runs alone.  A window beside anything else (a
// second reply, a prompt being read, a picture) ends the block and enters no median.  A cold one (a shape's first, before it has
// a graph), or one without a time of its own, enters none either: the block goes on, and is longer by the time it took.  What is
// usual is learned from lessons: as many windows of replies that ran alone, but over as many replies as it takes, for most
// replies are shorter than a block.
// The notice begins with a block in which
//   - nine windows of ten are over kSlowTimes slower, after the share of the time the GPU worked for other programs is taken off
//     (a game),
//   - the GPU worked for the engine most of the time (else the CPU or the disk is what is slow),
//   - no more of the engine's GPU memory lies in Windows' RAM than when the last lesson of usual speed began, or up to a block
//     before that, when it was last read (else that may be the reason), and
//   - the laptop is plugged in (on battery the GPU is slower on purpose),
// and it ends with the first block or lesson of usual speed.  A kind of window that was not seen before is learned only when
// it is not several times slower than the nearest known kind makes likely: the clock may have been stuck before it came.
// The caller reads the operating system's figures (platform/gpu_usage.hpp) when a block begins and when it ends.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "basalt/platform/gpu_usage.hpp"

namespace basalt::program::serve {

/// One decode window as the rule sees it.
struct SlowWindow {
    std::chrono::steady_clock::time_point end{};
    double ms = 0;         ///< the model's window call, without the time the CPU computed experts in it
    int rows = 1;
    int64_t depth = 0;     ///< the conversation's position
    bool alone = false;    ///< of a reply that runs alone, as the window before it
    bool cold = false;     ///< a shape's first window, before it has a graph: not judged, but it does not end the block
};

class SlowNotice {
public:
    using Time = std::chrono::steady_clock::time_point;
    static constexpr double kStartMs = 60000;   ///< after the first window nothing is judged and nothing learned for so long
    static constexpr double kBlockMs = 10000;
    static constexpr int kBlockWindows = 20;
    static constexpr double kPauseMs = 5000;    ///< a longer pause between two windows ends the block
    static constexpr int kLearned = 50;         ///< windows of a kind before its median is one
    static constexpr double kUsualTimes = 1.5;  ///< under it the speed is usual: it teaches, and ends the notice
    static constexpr double kSlowTimes = 4;
    static constexpr double kRowsStep = 8;      ///< so many rows more cost at most one more one-row window (64 take 2 to 8)
    static constexpr double kGpuBusy = 0.5;     ///< the least share of the block the GPU worked for the engine
    static constexpr uint64_t kMovedBytes = 256ull << 20;

    /// Takes one window; true when the notice began or ended.  `usage(out)` is asked when a block begins and ends.
    template <class Usage>
    bool on_window(const SlowWindow& w, Usage&& usage) {
        if (!started_) started_ = true, first_ = w.end;
        if (!w.alone || ms(last_, w.end) > kPauseMs) block_.clear();
        const bool unjudged = w.cold || !(w.ms > 0);
        if (unjudged) left_out_ += w.end - last_;
        last_ = w.end;
        if (!w.alone || unjudged || ms(first_, w.end) < kStartMs) return false;
        if (block_.empty()) {
            begin_ = w.end;
            left_out_ = {};
            begin_known_ = usage(begin_usage_);
        }
        const Kind kind{w.rows, depth_class(w.depth)};
        block_.push_back({kind, w.ms});
        const int was = times_slower_;
        bool judged = false;
        basalt::platform::GpuUsage end_usage{};
        bool end_known = false;
        if ((int) block_.size() >= kBlockWindows && ms(begin_ + left_out_, w.end) >= kBlockMs) {
            end_known = usage(end_usage);
            judge(end_usage, end_known && begin_known_, ms(begin_, w.end));
            block_.clear();
            judged = true;
            if (was != times_slower_) {
                lesson_.clear();
                return (was > 0) != (times_slower_ > 0);
            }
        }
        take_lesson(kind, w.ms, judged ? end_usage.host_bytes : begin_usage_.host_bytes,
                    judged ? end_known : begin_known_);
        return (was > 0) != (times_slower_ > 0);
    }

    /// How many times slower than usual the replies ran when the notice began; 0 while there is none.
    int times_slower() const { return times_slower_; }

private:
    using Kind = std::pair<int, int>;   // rows, depth class
    /// The times of a kind of window, counted in steps of a twentieth: their median without a list that grows.
    struct Times {
        std::map<int, uint32_t> counts;
        uint32_t n = 0;
    };

    static double ms(Time a, Time b) { return std::chrono::duration<double, std::milli>(b - a).count(); }
    /// A window's time grows with the conversation: under 4,096 tokens, then a class per doubling.
    static int depth_class(int64_t depth) {
        int c = 0;
        for (int64_t top = 4096; depth >= top && c < 20; top *= 2) ++c;
        return c;
    }

    void learn(const Kind& k, double t) {
        Times& x = times_[k];
        ++x.counts[(int) std::lround(std::log(t) / kStep)];
        ++x.n;
    }
    /// The median of a kind, 0 while too few windows of it were seen.
    double usual(const Kind& k) const {
        const auto it = times_.find(k);
        if (it == times_.end() || it->second.n < (uint32_t) kLearned) return 0;
        uint32_t left = it->second.n / 2;
        for (const auto& [step, n] : it->second.counts) {
            if (left < n) return std::exp(step * kStep);
            left -= n;
        }
        return 0;
    }

    using Windows = std::vector<std::pair<Kind, double>>;
    /// How many times slower than its kind's median each window of a known kind was, in order.  Where only unknown kinds run
    /// while a notice holds, a known kind that costs less stands in: windows no slower than that are of usual speed.
    std::vector<double> ratios(const Windows& ws) const {
        std::vector<double> r;
        for (const auto& [k, t] : ws)
            if (const double u = usual(k); u > 0) r.push_back(t / u);
        if ((int) r.size() < kBlockWindows && times_slower_ > 0)
            for (const auto& [k, t] : ws)
                if (const Kind* o = usual(k) > 0 ? nullptr : nearest(k); o && o->first <= k.first && o->second <= k.second)
                    r.push_back(t / usual(*o));
        std::sort(r.begin(), r.end());
        return r;
    }

    /// The known kind nearest to an unknown one: of as many rows or else fewer, at a like depth or else a smaller one, or else
    /// the next above.  Null while none is known.
    const Kind* nearest(const Kind& k) const {
        const auto away = [](int from, int to) { return to <= from ? from - to : 1000 + to; };
        const Kind* best = nullptr;
        std::pair<int, int> at{};
        for (const auto& [o, x] : times_) {
            if (x.n < (uint32_t) kLearned) continue;
            const std::pair<int, int> d{away(k.first, o.first), away(k.second, o.second)};
            if (best == nullptr || d < at) best = &o, at = d;
        }
        return best;
    }
    /// The median from which on windows of an unknown kind may come from a stuck clock; 0 where nothing says it.
    double most(const Kind& k) const {
        const Kind* o = usual(k) > 0 ? nullptr : nearest(k);
        if (o == nullptr) return 0;
        if (o->first >= k.first && o->second >= k.second) return usual(*o) * kUsualTimes;   // it costs no less than this one
        return usual(*o) * kSlowTimes * std::max(1.0, (kRowsStep + k.first) / (kRowsStep + o->first));
    }

    void take_lesson(const Kind& k, double t, uint64_t host_bytes, bool host_known) {
        if (lesson_.empty()) {
            // as the lesson began: what moves while it runs may be what slows the next block
            lesson_ms_ = 0;
            lesson_host_bytes_ = host_bytes;
            lesson_host_known_ = host_known;
        }
        lesson_.push_back({k, t});
        lesson_ms_ += t;
        if ((int) lesson_.size() < kBlockWindows || lesson_ms_ < kBlockMs) return;
        const std::vector<double> r = ratios(lesson_);
        const bool enough = (int) r.size() >= kBlockWindows;
        if (enough) slow_ = r[r.size() / 2] >= kUsualTimes;
        if (!slow_) times_slower_ = 0;
        // too few windows of a known kind: a start, or a new depth.  They may teach, unless the last known ones were slow
        if (!slow_ && (enough || r.empty() || r[r.size() / 2] < kUsualTimes)) {
            std::map<Kind, std::vector<double>> kinds;   // in order: what costs least is learned first
            for (const auto& [kind, ms] : lesson_) kinds[kind].push_back(ms);
            for (auto& [kind, times] : kinds) {
                std::sort(times.begin(), times.end());
                if (const double top = most(kind); top > 0 && times[times.size() / 2] >= top) continue;
                for (const double ms : times) learn(kind, ms);
            }
            // (windows of unknown kinds alone prove no usual speed: what memory lies in RAM then is not yet the usual)
            if (lesson_host_known_ && (enough || !host_known_)) host_bytes_ = lesson_host_bytes_, host_known_ = true;
        }
        lesson_.clear();
    }

    void judge(const basalt::platform::GpuUsage& end, bool known, double block_ms) {
        const std::vector<double> r = ratios(block_);
        if ((int) r.size() < kBlockWindows) return;
        const double times = r[r.size() / 2];
        slow_ = times >= kUsualTimes;
        if (!slow_) times_slower_ = 0;
        // slow for a reason the rule does not know: a notice given before stays until the speed is back
        if (!slow_ || times_slower_ > 0 || !known || !host_known_) return;
        const double own = (end.own_ms - begin_usage_.own_ms) / block_ms;
        const double others = std::clamp((end.all_ms - begin_usage_.all_ms) / block_ms - own, 0.0, 1.0);
        if (r[r.size() / 10] * (1 - others) > kSlowTimes && own > kGpuBusy && end.host_bytes < host_bytes_ + kMovedBytes &&
            !begin_usage_.on_battery && !end.on_battery)
            times_slower_ = (int) std::lround(times * (1 - others));
    }

    static constexpr double kStep = 0.05;
    std::map<Kind, Times> times_;
    Windows block_, lesson_;
    double lesson_ms_ = 0;
    bool started_ = false, begin_known_ = false, host_known_ = false, slow_ = false;
    Time first_{}, last_{}, begin_{};
    Time::duration left_out_{};        ///< the time of the block's windows that are not judged
    basalt::platform::GpuUsage begin_usage_;
    uint64_t host_bytes_ = 0;          ///< GpuUsage::host_bytes as last read when the last lesson of usual speed began
    uint64_t lesson_host_bytes_ = 0;   ///< ... and as this one began
    bool lesson_host_known_ = false;
    int times_slower_ = 0;
};

}  // namespace basalt::program::serve
