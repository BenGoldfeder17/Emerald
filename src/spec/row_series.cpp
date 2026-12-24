// src/spec/row_series.cpp - SuffixDrafter::propose_rows: the reply's rows, aligned by what they share.
//
// propose_series wants blocks of equal length. Rows often are not: a name takes three tokens in one object and one in the
// next, and where every digit is a token a counter grows by one from 9 to 10. Here a run of digits is one element with a
// value, and the last three rows are found by the elements around the tail (every number alike), so each row may have its
// own length. The drafts read on from there while the three rows agree: text they share, numbers that advance by the same
// step. They stop at the first field the rows do not settle, which is the drafter's to write; the row after it starts again.
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <charconv>

namespace basalt::spec {
namespace {

constexpr int kNumber = -1;   // an element's id: a run of decimal digits, whatever its value
constexpr int kHex = -2;      // the digits after 0x, which no rule here advances
constexpr size_t kLookBack = 1024;   // the reply's tokens read for the rows: the search is bounded whatever the context
constexpr int kMostWidth = 15;       // digits a value holds exactly
constexpr int kLeastMatch = 4;       // elements two rows share up to the tail
constexpr int kMostMatch = 48;

struct Element {
    int32_t id = kNumber;   // a token, kNumber or kHex
    bool line = false;      // a token that ends a line, or holds its end
    int32_t width = 0;      // a number's digits
    int64_t value = 0;
    bool zero = false;      // it begins with a zero that is not all of it: its width is the format's
};

// The place of `el[0..at]`'s end in the row before: where the elements up to `at` and up to an earlier place are alike, every
// number as any other. The latest place alike back to the start of the tail's line, else the one alike the longest (the
// latest on ties); -1: none of kLeastMatch elements.
int row_before(const std::vector<Element>& el, int at) {
    const auto same = [&](int j, int i) { return el[(size_t) j].id == el[(size_t) i].id; };
    int line = 1;   // the elements from the end of the line before up to `at`
    while (line <= at && line < kMostMatch && !el[(size_t) (at - line)].line) ++line;
    const int enough = line <= at && line < kMostMatch ? std::max(line + 1, kLeastMatch) : kMostMatch;
    int best = 0, place = -1;
    for (int j = at - 2; j + 1 >= kLeastMatch; --j) {
        if (!same(j, at)) continue;
        int len = 1, text = el[(size_t) j].id >= 0;
        while (len < kMostMatch && len <= j && same(j - len, at - len)) {
            text += el[(size_t) (j - len)].id >= 0;
            ++len;
        }
        if (len > best && text >= kLeastMatch - 1) { best = len; place = j; }
        if (best >= enough) break;
    }
    return best >= kLeastMatch ? place : -1;
}

// The digits of the number after three rows' (the newest first), or none when they settle nothing.
int next_number(const Element& a, const Element& b, const Element& c, char* digits, bool& advanced) {
    if (std::max({a.width, b.width, c.width}) > kMostWidth) return 0;
    const int64_t step = a.value - b.value;
    if (step != 0 && step != b.value - c.value) return 0;
    const int64_t next = a.value + step;
    if (next < 0) return 0;
    char plain[24];
    const int n = (int) (std::to_chars(plain, plain + sizeof plain, next).ptr - plain);
    const int width = a.zero || b.zero || c.zero ? std::max(n, (int) a.width) : n;
    if (width > kMostWidth) return 0;
    std::fill(digits, digits + (width - n), '0');
    std::copy(plain, plain + n, digits + (width - n));
    advanced = advanced || step != 0;
    return width;
}

Element number(const char* digits, int width) {
    Element e;
    e.width = width;
    e.zero = width > 1 && digits[0] == '0';
    for (int i = 0; i < width && i < kMostWidth; ++i) e.value = 10 * e.value + (digits[i] - '0');
    return e;
}

}  // namespace

int SuffixDrafter::propose_rows(size_t generated, int cap, int32_t* out,
                                const std::function<std::string_view(int32_t)>& bytes,
                                const std::function<int32_t(std::string_view)>& piece) const {
    const size_t n = std::min({generated, hist_.size(), kLookBack});
    if (n < 3 * LONG_ORDER || cap < LONG_ORDER) return 0;
    const int32_t* first = hist_.data() + (hist_.size() - n);
    std::vector<Element> el;
    el.reserve(n + (size_t) cap);
    const auto all = [](std::string_view s, auto&& is) { return !s.empty() && std::all_of(s.begin(), s.end(), is); };
    const auto decimal = [](char c) { return c >= '0' && c <= '9'; };
    const auto hex = [&](char c) { return decimal(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); };
    char tail[kMostWidth + 1] = {};   // the digits of the number the reply ends in
    bool after_0x = false;
    for (size_t i = 0; i < n; ++i) {
        const std::string_view s = bytes(first[i]);
        if (!el.empty() && all(s, hex) && (el.back().id == kHex || after_0x)) {
            if (after_0x) el.push_back(Element{.id = kHex});
            after_0x = false;
            continue;
        }
        if (!all(s, decimal)) {
            after_0x = (s == "x" && !el.empty() && el.back().id == kNumber && el.back().width == 1 && el.back().value == 0) ||
                       (s.size() > 1 && (s.ends_with("0x") || s.ends_with("0X")));
            el.push_back(Element{.id = first[i], .line = s.find('\n') != std::string_view::npos});
            continue;
        }
        if (el.empty() || el.back().id != kNumber) el.push_back(Element{});
        Element& e = el.back();
        for (const char c : s) {
            if (e.width < kMostWidth) {
                e.value = 10 * e.value + (c - '0');
                tail[e.width] = c;
            }
            ++e.width;
        }
        e.zero = e.width > 1 && tail[0] == '0';
    }
    const int last = (int) el.size() - 1;
    if (el[(size_t) last].id == kHex || after_0x || (el[(size_t) last].id >= 0 && bytes(el[(size_t) last].id).empty())) return 0;
    std::array<int, 3> at{};
    int from = last;
    for (int& p : at) {
        p = row_before(el, from);
        if (p < 0) return 0;
        from = p;
    }
    const int chunk = piece("100") >= 0 ? 3 : 1;   // a number's digits in threes from its first, or one by one
    int k = 0;
    bool advanced = false;
    const auto write = [&](const char* digits, int width, int have) {   // the digits past the `have` the reply holds
        if (have % chunk != 0) return false;
        for (int i = have; i < width && k < cap; i += chunk) {
            const int32_t id = piece({digits + i, (size_t) std::min(chunk, width - i)});
            if (id < 0) return false;
            out[k++] = id;
        }
        return true;
    };
    char digits[kMostWidth + 1];
    Element& end = el[(size_t) last];
    if (end.id == kNumber) {   // the reply ends in a number: is it whole?
        const int width = end.width > kMostWidth ? 0 : next_number(el[(size_t) at[0]], el[(size_t) at[1]], el[(size_t) at[2]], digits, advanced);
        if (width < end.width || !std::equal(tail, tail + end.width, digits)) return 0;
        if (width > end.width) {
            if (!write(digits, width, end.width)) return 0;
            end = number(digits, width);
        }
    }
    for (int i = 1; k < cap; ++i) {
        const Element a = el[(size_t) (at[0] + i)], b = el[(size_t) (at[1] + i)], c = el[(size_t) (at[2] + i)];
        if (a.id != b.id) break;
        if (a.id != kNumber) {
            if (a.id == kHex || bytes(a.id).empty()) break;
            out[k++] = a.id;
            el.push_back(a);
            continue;
        }
        if (c.id != kNumber) break;
        const int width = next_number(a, b, c, digits, advanced);
        if (width == 0 || !write(digits, width, 0)) break;
        el.push_back(number(digits, width));
    }
    return advanced && k >= LONG_ORDER ? k : 0;
}

}  // namespace basalt::spec
