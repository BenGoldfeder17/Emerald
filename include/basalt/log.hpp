// include/basalt/log.hpp - the engine's one way to write a log line to stderr.
//
// Every line carries its level, so the server and the terminal read it from the line and never guess from words:
//
//     info:     <tag>: <text>
//     warning:  <tag>: warning: <text>
//     error:    <tag>: error: <text>
//
// `tag` is the line's source, "basalt <area>" ("basalt generate", "basalt load"). The format is printf's; the line
// is built whole and written with one call, so lines from different threads do not interleave. `raw` writes text
// as given (tables, progress redraws) and counts as info. tools/check_stderr_logging.sh keeps every other write to
// stderr out of the engine sources.
#pragma once

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <new>
#include <string>
#include <utility>

#include "basalt/platform/format_check.hpp"

namespace basalt::log {

enum class Level { info, warning, error };

namespace detail {

inline void write_all(const char* s, size_t n) {
    std::fwrite(s, 1, n, stderr);
    std::fflush(stderr);
}
inline void write_all(const std::string& s) { write_all(s.data(), s.size()); }

inline std::string format(const char* fmt, std::va_list ap) {
    std::va_list again;
    va_copy(again, ap);
    char stack_buf[512];
    const int n = std::vsnprintf(stack_buf, sizeof stack_buf, fmt, ap);
    std::string out;
    if (n < 0) {
        out = fmt;
    } else if ((size_t) n < sizeof stack_buf) {
        out.assign(stack_buf, (size_t) n);
    } else {
        out.resize((size_t) n + 1);
        std::vsnprintf(&out[0], out.size(), fmt, again);
        out.resize((size_t) n);
    }
    va_end(again);
    return out;
}

inline const char* mark(Level level) {
    return level == Level::warning ? ": warning: " : level == Level::error ? ": error: " : ": ";
}

// Writes `<head><sep><text>` and `end`. A line of up to a KB needs no memory. A longer one whose memory is refused is
// cut there: the log is what tells why an allocation failed, so nothing may fail for it. The cut line is written after
// the catch block, never in it: a catch block runs on top of the stack of the throw, and Windows ends a process
// (0xC00000FD) whose stack needs one more page when it has none left to give.
inline void write_line(const char* head, const char* sep, const char* end, const char* fmt, std::va_list ap) {
    std::va_list again;
    va_copy(again, ap);
    char buf[1024];
    constexpr int kRoom = (int) sizeof buf - 1;   // (the end of a line takes the place of the text's last 0)
    const int before = std::clamp(std::snprintf(buf, sizeof buf, "%s%s", head, sep), 0, kRoom);
    int text = std::vsnprintf(buf + before, sizeof buf - (size_t) before, fmt, ap);
    if (text < 0) text = std::snprintf(buf + before, sizeof buf - (size_t) before, "%s", fmt);
    size_t n = (size_t) before + (size_t) std::max(text, 0);
    bool whole = false;
    if (n > (size_t) kRoom) {
        try {
            write_all(std::string(head) + sep + format(fmt, again) + end);
            whole = true;
        } catch (const std::bad_alloc&) {
        }
        n = (size_t) kRoom;
    }
    if (!whole) {
        if (*end != '\0') buf[n++] = *end;
        write_all(buf, n);
    }
    va_end(again);
}

}  // namespace detail

/// The line `<tag>: [warning: |error: ]<text>` without its newline.
inline std::string line(Level level, const char* tag, const std::string& text) {
    return std::string(tag) + detail::mark(level) + text;
}

/// The line `info`, `warn` and `error` write, with its newline.
inline std::string render_v(Level level, const char* tag, const char* fmt, std::va_list ap) {
    return line(level, tag, detail::format(fmt, ap)) + "\n";
}

inline std::string render(Level level, const char* tag, const char* fmt, ...) BASALT_PRINTF_FORMAT(3, 4);
inline std::string render(Level level, const char* tag, const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    std::string out = render_v(level, tag, fmt, ap);
    va_end(ap);
    return out;
}

inline void emit_v(Level level, const char* tag, const char* fmt, std::va_list ap) {
    detail::write_line(tag, detail::mark(level), "\n", fmt, ap);
}

inline void info(const char* tag, const char* fmt, ...) BASALT_PRINTF_FORMAT(2, 3);
inline void warn(const char* tag, const char* fmt, ...) BASALT_PRINTF_FORMAT(2, 3);
inline void error(const char* tag, const char* fmt, ...) BASALT_PRINTF_FORMAT(2, 3);
inline void raw(const char* fmt, ...) BASALT_PRINTF_FORMAT(1, 2);

inline void info(const char* tag, const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    emit_v(Level::info, tag, fmt, ap);
    va_end(ap);
}

inline void warn(const char* tag, const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    emit_v(Level::warning, tag, fmt, ap);
    va_end(ap);
}

inline void error(const char* tag, const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    emit_v(Level::error, tag, fmt, ap);
    va_end(ap);
}

inline void raw(const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    detail::write_line("", "", "", fmt, ap);
    va_end(ap);
}

/// A log line read back: its tag, level and text. Older engines wrote "basalt error: <text>" and
/// "basalt warning: <text>"; both read as a line of tag "basalt". False for a line that is not an engine log line.
struct Parsed {
    Level level = Level::info;
    std::string tag;
    std::string text;
};

inline bool parse(const std::string& line, Parsed& out) {
    if (line.compare(0, 6, "basalt") != 0) return false;
    for (const char* legacy : {"basalt error: ", "basalt warning: "}) {
        const std::string head = legacy;
        if (line.compare(0, head.size(), head) == 0) {
            out = {head[7] == 'e' ? Level::error : Level::warning, "basalt", line.substr(head.size())};
            return true;
        }
    }
    const size_t colon = line.find(": ");
    if (colon == std::string::npos) return false;
    for (size_t i = 6; i < colon; ++i) {
        const char c = line[i];
        const bool word = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        if (!word && c != ' ' && c != '-') return false;
    }
    std::string rest = line.substr(colon + 2);
    out.level = Level::info;
    out.tag = line.substr(0, colon);
    for (const auto& m : {std::make_pair("warning: ", Level::warning), std::make_pair("error: ", Level::error)}) {
        const std::string marker = m.first;
        if (rest.compare(0, marker.size(), marker) == 0) {
            out.level = m.second;
            rest.erase(0, marker.size());
            break;
        }
    }
    out.text = rest;
    return true;
}

/// The stream for diagnostic dumpers that take a FILE* and print their own unprefixed lines.
inline std::FILE* stream() { return stderr; }

/// Writes `text` as given (no tag, no newline added).
inline void raw_text(const std::string& text) { detail::write_all(text); }

}  // namespace basalt::log
