// src/program/serve/think_cap.hpp - the thinking tokens a reply may still write (think_cap=...).
//
// The server limits a reply's thinking and writes the close itself when the limit is reached. A window decodes many
// tokens at once, so the server alone finds out too late, and where the cut fell depended on where a window ended.
// Here the reply ends on the limit's own token, as it ends on max_new: the window keeps the rows up to it
// (reply_rows.hpp) and the session holds nothing past it. No window gets narrower, and a reply whose thinking closes in
// time goes on to max_new as if there were no limit.
//
// A run for the thinking alone (`e`) also ends where the thinking ends: on the token that completes its close, or,
// before the model opened it, on the first token that is none of its opening's. The server draws the answer in another
// run, at the answer's own temperature from its first token (thinking_temperature).
//
//   think_cap=<n>:<in>[e]:<end>[/<end>...]:[<open>][:<begun>]
//     n      the thinking tokens this run may write, at least 1
//     in     1: the run starts inside the thinking, 0: before or after it; with an `e`: a run for the thinking alone
//     end    the token ids that close it, comma-separated; `/` between spellings (the control token, the ordinary tokens)
//     open   the token ids with which the model opens a thinking block itself (none: the prompt opened it)
//     begun  the last tokens before this run, when a reply goes on in another run inside an opening or a close: its start
//
// The count is the server's (Service._run, `thought`): a token counts when the thinking is open after it, so the last
// token of an opening counts and the token that completes a close does not. serve/engine/think_cap.py is the same
// rule in Python; both read tests/data/serve/think_cap_cases.txt. Plain values in, decisions out; no engine state.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace basalt::program::serve {

class ThinkCap {
public:
    /// Off: no limit.
    ThinkCap() = default;

    /// Reads the value of a think_cap= key. False: not of the form above, and the limit stays off.
    static bool parse(const std::string& text, ThinkCap& out) {
        out = ThinkCap{};
        std::vector<std::string> part(1);
        for (const char c : text) {
            if (c == ':') part.emplace_back();
            else part.back() += c;
        }
        if (part.size() < 4 || part.size() > 5) return false;
        std::vector<int32_t> n;
        ThinkCap cap;
        cap.alone_ = part[1].size() == 2 && part[1][1] == 'e';
        if (cap.alone_) part[1].pop_back();
        if (part[1] != "0" && part[1] != "1") return false;
        if (!ids(part[0], n) || n.size() != 1 || n[0] < 1) return false;
        for (size_t at = 0; !part[2].empty() && at <= part[2].size();) {
            const size_t to = std::min(part[2].find('/', at), part[2].size());
            cap.ends_.emplace_back();
            if (!ids(part[2].substr(at, to - at), cap.ends_.back())) return false;
            at = to + 1;
        }
        if (!part[3].empty() && !ids(part[3], cap.open_)) return false;
        if (part.size() == 5 && !ids(part[4], cap.tail_)) return false;
        cap.left_ = n[0];
        cap.inside_ = part[1] == "1";
        if (cap.alone_ && !cap.inside_ && cap.open_.empty()) return false;
        cap.on_ = true;
        out = std::move(cap);
        return true;
    }

    /// The reply ends here: its thinking is open and has written all it may, or it ended in a run for it alone.
    bool reached() const { return ended_ || (on_ && inside_ && left_ <= 0); }

    /// One token sent.
    void note(int32_t token) {
        if (!on_ || ended_ || (!inside_ && open_.empty())) return;
        tail_.push_back(token);
        if (inside_) {
            for (const std::vector<int32_t>& end : ends_)
                if (ends_with(end)) {
                    inside_ = false;
                    ended_ = alone_;
                    tail_.clear();
                    return;
                }
            --left_;
        } else if (ends_with(open_)) {
            inside_ = true;
            tail_.clear();
            --left_;
        } else if (alone_ && !(tail_.size() < open_.size() && std::equal(tail_.begin(), tail_.end(), open_.begin()))) {
            ended_ = true;
        }
        if (tail_.size() > kTail) tail_.erase(tail_.begin());
    }

    /// The most tokens the reply may hold once this window's picks `from`..`to` are sent after `produced` others:
    /// `max_new`, or the count at which one of the picks ends the reply (reached).
    int64_t reply_cap(const int32_t* picks, int from, int to, int64_t produced, int64_t max_new) const {
        if (!on_ || (!inside_ && open_.empty()) || (!alone_ && left_ > (int64_t) to - from + 1)) return max_new;
        ThinkCap ahead = *this;
        for (int i = from; i <= to && produced < max_new; ++i) {
            ahead.note(picks[i]);
            ++produced;
            if (ahead.reached()) return produced;
        }
        return max_new;
    }

private:
    static constexpr size_t kTail = 16;   ///< the last tokens kept to match an opening or a close over a window's end

    static bool ids(const std::string& text, std::vector<int32_t>& out) {
        const char* at = text.c_str();
        for (;;) {
            char* end = nullptr;
            const long long v = std::strtoll(at, &end, 10);
            if (end == at || v < 0 || v > INT32_MAX || out.size() == kTail) return false;
            out.push_back((int32_t) v);
            if (*end == '\0') return true;
            if (*end != ',') return false;
            at = end + 1;
        }
    }
    bool ends_with(const std::vector<int32_t>& seq) const {
        return !seq.empty() && tail_.size() >= seq.size() && std::equal(seq.rbegin(), seq.rend(), tail_.rbegin());
    }

    bool on_ = false, inside_ = false;
    bool alone_ = false, ended_ = false;   ///< a run for the thinking alone, and whether the thinking ended in it
    int64_t left_ = 0;
    std::vector<std::vector<int32_t>> ends_;
    std::vector<int32_t> open_, tail_;
};

}  // namespace basalt::program::serve
