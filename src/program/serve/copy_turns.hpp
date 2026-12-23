// src/program/serve/copy_turns.hpp - the turns of a slot that copies among slots that write: a wide window of prompt lookup
// in every round makes every round of the others longer, so the copying slots sit some rounds out (docs/architecture/batching.md).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace basalt::program::serve {

/// Which slots of a round copy and which write.
struct CopySplit {
    std::vector<int> copying, writing;   ///< indices into the round's slots
    double ratio = 0.0;                  ///< the slowest copier's tokens a window over the fastest writer's
};

/// Whether the copying slots of a round wait for the next one. Wherever some slots copy text and others write, a round with
/// the copiers' windows takes W ms and one without them N ms, and both give a writer the same tokens: with the copiers in
/// every round a writer keeps N / W of its speed. The writers are owed a part of the speed they have without the copiers
/// (owed()): each round with the copiers puts what it cost them past that on an account, each round without pays some
/// back, and the copiers wait while the account is open. W is each round's own time and N a running mean of the rounds
/// without copiers for that number of slots, so the rule holds for any model, and where the wide windows cost little
/// nobody waits. A copier never waits so long that it falls behind the writers.
/// The turns spread the wide rounds out and save none: a text needs as many of them as before, and each costs the writers
/// W - N. A reply that ends before the copy ends sooner than without turns, one that outlasts it ends at the same time.
class CopyTurns {
public:
    static constexpr double kCopies = 4.0;      ///< a slot copies when it gets this many times the tokens a window another one gets
    static constexpr int kSettled = 4;          ///< the windows after which a slot's tokens a window count
    static constexpr int kLeastWriters = 2;     ///< the writers count as this many slots at least (owed)
    static constexpr double kGain = 0.2;        ///< how fast a slot's mean of tokens a window follows

    /// The slots by their mean tokens a window (`gain`), how many windows that mean has seen, and whether prompt lookup has
    /// text for the next one. Both lists are empty unless some slots copy and others write.
    static CopySplit split(const std::vector<double>& gain, const std::vector<int64_t>& windows, const std::vector<bool>& lookup) {
        CopySplit s;
        double least = 0.0;
        for (size_t i = 0; i < gain.size(); ++i)
            if (windows[i] >= kSettled && gain[i] > 0.0 && (least == 0.0 || gain[i] < least)) least = gain[i];
        if (least == 0.0) return s;
        double slow = 0.0, fast = 0.0;
        for (size_t i = 0; i < gain.size(); ++i) {
            const bool copies = lookup[i] && windows[i] >= 2 && gain[i] >= kCopies * least;
            (copies ? s.copying : s.writing).push_back((int) i);
            if (copies) slow = slow == 0.0 ? gain[i] : std::min(slow, gain[i]);
            else fast = std::max(fast, gain[i]);
        }
        if (s.copying.empty() || s.writing.empty()) return {};
        s.ratio = slow / std::max(fast, least);
        return s;
    }
    /// The part of their speed without the copiers that `writers` slots keep beside `copiers`: their share of the slots, one
    /// writer counted as two (beside one copier it keeps two thirds, not half).
    static double owed(int writers, int copiers) {
        const double w = (double) std::max(writers, kLeastWriters);
        return w / (w + (double) std::max(0, copiers));
    }
    /// Whether the copiers sit out the round that starts now.
    bool wait(int writers, int copiers, double ratio) {
        const int most = std::max(0, (int) std::floor(ratio) - 1);   // rounds in a row
        const Base& b = base(writers);
        const bool due = b.n < kMinSamples ? b.tries < kTries : account_ > 0.0;
        const bool w = due && waited_ < most;
        waited_ = w ? waited_ + 1 : 0;
        most_ = most;
        ++(w ? rounds_without_ : rounds_with_);
        (void) copiers;
        return w;
    }
    /// A round of `slots` slots in which no window was a lookup's took `ms`.
    void observe_plain(int slots, double ms) {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        Base& b = base(slots);
        if (b.n == 0) b.ms = ms;
        else if (b.n < kMinSamples) b.ms = std::min(b.ms, ms);   // the first rounds of a shape can hold its graph's capture
        else b.ms += kRate * (std::min(ms, 2.0 * b.ms) - b.ms);
        if (b.n < kMinSamples) ++b.n;
    }
    /// The copiers sat out a round.
    void observe_without(int writers, int copiers) {
        Base& b = base(writers);
        if (b.tries < kTries) ++b.tries;
        if (b.n < kMinSamples) return;
        const double back = (1.0 - owed(writers, copiers)) * b.ms;
        account_ = std::max(account_ - back, -back);
    }
    /// A round with the copiers took `ms`.
    void observe_with(int writers, int copiers, double ms) {
        const Base& b = base(writers);
        if (b.n < kMinSamples || !(ms > 0.0) || !std::isfinite(ms)) return;
        with_ms_ = with_ms_ == 0.0 ? ms : with_ms_ + kRate * (ms - with_ms_);
        const double part = owed(writers, copiers), back = (1.0 - part) * b.ms;
        // (one long round, a hiccup, is not worth more waiting than a copier may do in a row)
        account_ = std::clamp(account_ + part * ms - b.ms, -back, back * std::max(1, most_));
    }
    int64_t rounds() const { return rounds_with_ + rounds_without_; }
    std::string describe(int writers) const {
        char b[160];
        const double n = (size_t) writers < base_.size() ? base_[(size_t) writers].ms : 0.0;
        std::snprintf(b, sizeof b, "%lld rounds with the copying slots (%.1f ms), %lld without (%d writing: %.1f ms)",
                      (long long) rounds_with_, with_ms_, (long long) rounds_without_, writers, n);
        return b;
    }

private:
    static constexpr double kRate = 0.1;
    static constexpr int kMinSamples = 3, kTries = 8;
    struct Base {
        double ms = 0.0;   ///< a round without lookup windows
        int n = 0;         ///< its samples, up to kMinSamples
        int tries = 0;     ///< the rounds the copiers waited so far, up to kTries: past them nobody waits for a measurement
    };
    Base& base(int slots) {
        const size_t i = (size_t) std::max(0, slots);
        if (i >= base_.size()) base_.resize(i + 1);
        return base_[i];
    }
    std::vector<Base> base_;
    double account_ = 0.0;   ///< ms the writers are owed
    double with_ms_ = 0.0;
    int waited_ = 0, most_ = 0;
    int64_t rounds_with_ = 0, rounds_without_ = 0;
};

}  // namespace basalt::program::serve
