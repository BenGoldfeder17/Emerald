// tests/program/think_cap_test.cpp - where a reply's thinking ends (think_cap.hpp).
// The cases of the shared table, each one run in windows of every width: the reply ends on the same token whatever the
// window, and a window that does not reach the limit is not cut. Then the forms a value may not have.
#include "reply_rows.hpp"
#include "think_cap.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace basalt::program::serve;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

/// The tokens a reply sends in windows of `width` rows, as decode_loop.hpp and slot_window.cpp run them: the first
/// window has `forced` prompt rows ahead of its picks.
size_t send(ThinkCap cap, const std::vector<int32_t>& all, int width, int forced, int64_t max_new) {
    int64_t produced = 0;
    int e0 = forced;
    while (produced < (int64_t) all.size() && produced < max_new && !cap.reached()) {
        std::vector<int32_t> picks((size_t) e0, -1);   // the forced rows' picks are not the reply's
        for (int i = 0; i < width && produced + i < (int64_t) all.size(); ++i) picks.push_back(all[(size_t) (produced + i)]);
        const int a = (int) picks.size() - 1;
        const int64_t most = cap.reply_cap(picks.data(), e0, a, produced, max_new);
        const ReplyRows rr = reply_rows(picks.data(), e0, a, produced, most, {}, false);
        CHECK(rr.emit > 0);
        for (int i = e0; i < e0 + rr.emit; ++i) cap.note(picks[(size_t) i]);
        produced += rr.emit;
        const bool over = produced >= max_new || cap.reached();
        CHECK(rr.ends == over);                                  // the window that reaches the limit ends the reply
        CHECK(rr.keep == (over ? e0 + rr.emit : a + 1));         // and keeps no row past the limit's token
        e0 = 0;
    }
    return (size_t) produced;
}

void table(const char* path) {
    std::ifstream in(path);
    CHECK(in.good());
    int cases = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#' || line[0] == '\r') continue;
        const size_t a = line.find('|'), b = line.rfind('|');
        std::string spec = line.substr(0, a);
        while (!spec.empty() && spec.back() == ' ') spec.pop_back();
        std::istringstream tokens(line.substr(a + 1, b - a - 1));
        std::vector<int32_t> all;
        for (int32_t t; tokens >> t;) all.push_back(t);
        const size_t at = (size_t) std::stoul(line.substr(b + 1));
        ThinkCap cap;
        CHECK(ThinkCap::parse(spec, cap));
        const size_t want = at > 0 ? at : all.size();
        for (int width = 1; width <= 16; ++width)
            for (int forced = 0; forced <= 2; ++forced) {
                const size_t got = send(cap, all, width, forced, 1000);
                if (got != want) {
                    std::printf("FAIL %s in windows of %d after %d prompt rows: %zu tokens, not %zu\n", line.c_str(), width, forced, got, want);
                    ++g_fail;
                }
                // max_new still ends a reply that comes to it first
                CHECK(send(cap, all, width, forced, 2) == std::min<size_t>(want, 2));
            }
        ++cases;
    }
    CHECK(cases >= 38);
}

void forms() {
    ThinkCap cap;
    for (const char* bad : {"", "3", "3:1:7", "0:1:7:", "-1:1:7:", "3:2:7:", "3:1:7,:", "3:1:7/:", "3:1:x:", "3:1:7:x", "3:1:7::", "3:1:7::x", "3:1:7::1:", "3:e:7:", "3:1x:7:", "3:2e:7:", "3:0e:7:", "2147483648:1e:7:", "3:0:7:1,2:1,", "a:1:7:",
                            "3:1:1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1:"}) {
        const bool ok = ThinkCap::parse(bad, cap);
        if (ok) { std::printf("FAIL parsed '%s'\n", bad); ++g_fail; }
        CHECK(!cap.reached());
    }
    const ThinkCap off;                                          // no key: max_new alone ends a reply
    const int32_t picks[] = {1, 2, 3};
    CHECK(off.reply_cap(picks, 0, 2, 5, 100) == 100);
    CHECK(send(off, {1, 2, 3, 4, 5}, 2, 1, 1000) == 5);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: think_cap_test <think_cap_cases.txt>\n"); return 2; }
    table(argv[1]);
    forms();
    if (g_fail == 0) std::printf("think_cap_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
