// src/program/serve/input_reader.hpp - the engine's input cut into lines and payloads, in step also when the host has no
// memory for one of them.
//
// A prompt arrives as a line that says how many bytes of text follow it. Text or a line the host refuses the memory for is
// read to its end all the same and dropped, so the command after it is read from its first byte; the caller then answers
// that one command with the refusal.
#pragma once

#include "basalt/platform/refused.hpp"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <functional>
#include <string>
#include <utility>

namespace basalt::program::serve {

/// The payload's length in a line `<command> [<slot>] <max_new> [k=v ...] <nbytes> [k=v ...]` whose first `lead` words come
/// before it: the first number behind them, or -1. Allocates nothing: a payload can only be dropped once its length is known.
inline long long payload_bytes(const char* line, size_t lead) {
    constexpr const char* kSpace = " \t\r\n\v\f";
    for (size_t word = 0;; ++word) {
        line += std::strspn(line, kSpace);
        const size_t n = std::strcspn(line, kSpace);
        if (n == 0) return -1;
        if (word >= lead) {
            char* end = nullptr;
            errno = 0;
            const long long v = std::strtoll(line, &end, 10);
            if (end == line + n && errno == 0 && v >= 0) return v;
        }
        line += n;
    }
}

/// The words a command with text behind it has before the text's length (its name, the slot, max_new); 0 for any other.
inline size_t text_lead(const std::string& name) {
    return name == "PROMPT" ? 1 : name == "GENT" ? 2 : name == "SGENT" || name == "BGENT" ? 3 : 0;
}

class InputReader {
public:
    enum class Got {
        whole,
        refused,   ///< read to its end and dropped
        ended,     ///< the input ended first, or the reader is asked to stop
    };
    /// Up to `n` bytes into `to`: how many, 0 at the end, -1 with errno, -2 to stop.
    using Read = std::function<std::ptrdiff_t(char* to, size_t n)>;

    explicit InputReader(Read read) : read_(std::move(read)) { held_.reserve(kHeld); }

    /// The next line without its end; the last one may lack it. When refused, `out` is the command's name (empty when not
    /// even that is known), and refused_text() the length of the text behind the line.
    Got line(std::string& out) {
        size_t from = 0;   // no line ends before it
        for (;;) {
            if (const size_t nl = held_.find('\n', from); nl != npos) {
                const bool room = platform::with_host_memory([&] { out.assign(held_, 0, nl); });
                if (!room) {
                    held_[nl] = '\0';
                    note_refused(out);
                }
                held_.erase(0, nl + 1);
                if (held_.size() <= kHeld) own_buffer();
                return room ? Got::whole : Got::refused;
            }
            from = held_.size();
            const std::ptrdiff_t n = more(sizeof chunk_);
            if (n == -2) return Got::ended;
            if (n <= 0) {
                if (held_.empty()) return Got::ended;
                out.swap(held_);
                held_.clear();
                return Got::whole;
            }
            if (!platform::with_host_memory([&] { hold((size_t) n); })) return drop_line((size_t) n, out);
        }
    }

    /// The bytes of text behind the line that was refused; -1 when it has none or its length is not known.
    long long refused_text() const { return text_; }

    /// Exactly the next `n` bytes.
    Got bytes(size_t n, std::string& out) {
        out.clear();
        const size_t have = std::min(held_.size(), n);
        if (!platform::with_host_memory([&] {
                out.reserve(n);   // (read straight into its place: no second copy of a long prompt)
                out.append(held_, 0, have);
            }))
            return drop(n) ? Got::refused : Got::ended;
        held_.erase(0, have);
        while (out.size() < n) {
            const std::ptrdiff_t got = more(std::min(sizeof chunk_, n - out.size()));
            if (got <= 0) return Got::ended;
            out.append(chunk_, (size_t) got);
        }
        return Got::whole;
    }

    /// Reads the next `n` bytes and keeps none; false when the input ends first.
    bool drop(size_t n) {
        const size_t have = std::min(held_.size(), n);
        held_.erase(0, have);
        for (n -= have; n > 0;) {
            const std::ptrdiff_t got = more(std::min(sizeof chunk_, n));
            if (got <= 0) return false;
            n -= (size_t) got;
        }
        return true;
    }

private:
    static constexpr size_t npos = std::string::npos;
    static constexpr size_t kHeld = 64 << 10;   // taken at the start and kept: most lines never ask for more
    static constexpr size_t kChunk = 4096;

    std::ptrdiff_t more(size_t most) {
        for (;;) {
            const std::ptrdiff_t n = read_(chunk_, most);
            if (n == -1 && errno == EINTR) continue;
            return n;
        }
    }

    // `n` bytes of the chunk behind what is held. A longer line gets a buffer of its own; the one of the start waits in own_.
    void hold(size_t n) {
        if (n > held_.capacity() - held_.size()) {
            std::string longer;
            longer.reserve(std::max(2 * held_.capacity(), held_.size() + n));
            longer = held_;
            if (own_.capacity() < kHeld) own_.swap(held_);
            held_.swap(longer);
        }
        held_.append(chunk_, n);
    }

    // Back to the buffer of the start, once what is held fits there; the memory of the long line goes back. Asks for none.
    void own_buffer() {
        if (own_.capacity() < kHeld) return;   // (it is in use)
        own_.assign(held_);
        held_.swap(own_);
        std::string().swap(own_);
    }

    // held_ begins with the refused line, as far as it is known, up to a 0.
    void note_refused(std::string& out) {
        out.clear();
        out.append(held_.c_str(), std::min<size_t>(std::strcspn(held_.c_str(), " "), 15));   // (15: no memory of its own)
        const size_t lead = text_lead(out);
        text_ = lead > 0 ? payload_bytes(held_.c_str(), lead) : -1;
    }

    // The rest of a line that outgrew the memory: `n` bytes of it stand in the chunk, what came before in held_.
    Got drop_line(size_t n, std::string& out) {
        held_.resize(held_.rfind(' ') + 1);   // (whole words only; nothing when there is no space)
        note_refused(out);
        held_.clear();
        own_buffer();   // the long line's memory goes back: the next commands need some
        for (;;) {
            if (const void* nl = std::memchr(chunk_, '\n', n)) {
                const size_t next = (size_t) ((const char*) nl - chunk_) + 1;
                held_.assign(chunk_ + next, n - next);
                return Got::refused;
            }
            const std::ptrdiff_t got = more(sizeof chunk_);
            if (got == -2) return Got::ended;
            if (got <= 0) return Got::refused;   // the input ends with this line
            n = (size_t) got;
        }
    }

    Read read_;
    std::string held_;   // read, not yet asked for
    std::string own_;    // held_'s buffer of the start while a line longer than that is held, else empty
    long long text_ = -1;
    char chunk_[kChunk];
};

}  // namespace basalt::program::serve
