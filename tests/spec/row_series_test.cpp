// tests/spec/row_series_test.cpp - a reply's rows go on (SuffixDrafter::propose_rows), a copy or a series (copied_window),
// and what a series no window took teaches (SeriesWatch).
#include "basalt/spec/copied_drafts.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using basalt::spec::DraftPolicy;
using basalt::spec::SuffixDrafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// A tokenizer whose tokens are single characters, digits one by one or in threes from the first ("1234" is 123 4).
struct Text {
    bool threes = false;
    std::vector<std::string> table;   // id -> bytes; 0 is a control token
    explicit Text(bool t) : threes(t) {
        table.emplace_back();
        for (int c = 1; c < 256; ++c) table.emplace_back(1, (char) c);
        for (int w = 10; w <= 100; w *= 10)
            for (int v = 0; v < 10 * w; ++v) {
                std::string s = std::to_string(v);
                s.insert(0, (w == 10 ? 2u : 3u) - std::min<size_t>(s.size(), w == 10 ? 2 : 3), '0');
                table.push_back(s);
            }
    }
    std::string_view bytes(int32_t id) const { return table[(size_t) id]; }
    int32_t piece(std::string_view s) const {
        if (s.size() == 1) return (unsigned char) s[0];
        if (!threes || s.size() > 3) return -1;
        return (s.size() == 2 ? 256 : 356) + std::stoi(std::string(s));
    }
    std::vector<int32_t> ids(const std::string& s) const {
        std::vector<int32_t> v;
        for (size_t i = 0; i < s.size();) {
            size_t n = 1;
            if (threes && std::isdigit((unsigned char) s[i]))
                while (n < 3 && i + n < s.size() && std::isdigit((unsigned char) s[i + n])) ++n;
            v.push_back(piece(std::string_view(s).substr(i, n)));
            i += n;
        }
        return v;
    }
    std::string text(const int32_t* t, int n) const {
        std::string s;
        for (int i = 0; i < n; ++i) s += bytes(t[i]);
        return s;
    }
};

// What the rows propose behind `reply`, as text.
std::string rows(const Text& t, const std::string& reply, int cap = 63) {
    SuffixDrafter d(3, 64, 4096);
    const std::vector<int32_t> v = t.ids(reply);
    d.append(v.data(), v.size());
    int32_t out[64] = {};
    const int k = d.propose_rows(v.size(), cap, out, [&](int32_t id) { return t.bytes(id); }, [&](std::string_view s) { return t.piece(s); });
    return t.text(out, k);
}

void rows_tests() {
    for (const bool threes : {false, true}) {
        const Text t(threes);
        const auto line = [](int i) { return "id: " + std::to_string(i) + ", port: " + std::to_string(8080 + 10 * i) + ";\n"; };
        std::string reply, want;
        for (int i = 6; i < 9; ++i) reply += line(i);
        reply += line(9);
        for (int i = 10; i < 16; ++i) want += line(i);
        const std::string got = rows(t, reply);
        check(got.size() >= 40 && want.compare(0, got.size(), got) == 0,
              threes ? "numbers grow by a digit, digits in threes" : "numbers grow by a digit, digits one by one");
        // a reply that stops inside a row, with fixed width counters and a carry
        reply.clear();
        for (int i = 96; i < 99; ++i) reply += "user_0" + std::to_string(i) + " <user0" + std::to_string(i) + "@host>\n";
        const std::string more = rows(t, reply + "user_");
        check(more.starts_with("099 <user099@host>\nuser_100 <user100@host>\nuser_101"), "leading zeros keep the width through a carry");
        // names of any length between the numbers: the rows stop there, and go on behind it
        reply = "{no: 1, name: Hydrogen, group: 7}\n{no: 2, name: He, group: 7}\n{no: 3, name: Lithium, group: 7}\n{no: 4, name: Beryl";
        check(rows(t, reply).empty(), "inside a name nothing is known");
        check(rows(t, reply + ", group: ") == "7}\n{no: 5, name: ", "behind it the rows go on to the next name");
        // the numbers after 0x are not decimal
        reply.clear();
        for (int i = 10; i < 14; ++i) reply += "REG_" + std::to_string(i) + " = 0x" + std::to_string(i + 2) + ";\n";
        check(rows(t, reply) == "REG_14 = 0x", "hexadecimal digits are no counter");
        check(rows(t, reply + "REG_14 = 0x1").empty(), "nor is a part of them");
    }
    const Text t(false);
    std::string reply;
    for (int i = 11; i < 15; ++i) reply += "row number " + std::to_string(i) + ".\n";
    check(rows(t, reply + "row number 1").starts_with("5.\nrow number 16.\n"), "a number the reply has begun is finished");
    check(rows(t, reply + "row number 2").empty(), "unless it began as another one");
    check(rows(t, reply, 12) == "row number 1", "no more than asked for");
    check(rows(t, "row number 5.\nrow number 9.\nrow number 7.\nrow number 8.\n") == "", "no step, no series");
    check(rows(t, "the same line\nthe same line\nthe same line\nthe same line\n").empty(), "rows without a counter are a lookup's");
    std::string end = reply + "row number 15";
    std::vector<int32_t> v = t.ids(end);
    v.push_back(0);
    SuffixDrafter d(3, 64, 4096);
    d.append(v.data(), v.size());
    int32_t out[64];
    check(d.propose_rows(v.size(), 63, out, [&](int32_t id) { return t.bytes(id); }, [&](std::string_view s) { return t.piece(s); }) == 0,
          "nothing follows a control token");
}

// The rounds a reply takes beside a drafter that keeps `kept` drafts a round and always knows the next token, on a machine
// whose rows cost what Qwen4's do: with copies alone, or with copies and series.
int rounds(const Text& t, const std::string& reply, bool with_series, int kept) {
    const std::vector<int32_t> ids = t.ids(reply);
    const auto cost = [](int T) { return T <= 16 ? 24.0 + 0.9 * T : 38.1 + 0.59 * (T - 16); };
    SuffixDrafter d(3, 64, 1 << 14, 63);
    DraftPolicy policy(64, 0.03, true, 0.0);
    for (int i = 0; i < 80; ++i) policy.observe_cost(1 + i % 16, cost(1 + i % 16));
    DraftPolicy::LookupTrust trust;
    basalt::spec::SeriesWatch watch;
    const std::vector<float> chance((size_t) kept, 0.9f);
    int n = 0;
    size_t p = 1;
    d.append(ids[0]);
    while (p < ids.size()) {
        int32_t out[64] = {};
        const auto weigh = [&](const basalt::spec::CopiedDrafts& c, int32_t first) -> DraftPolicy::Pick {
            return first == ids[p] ? policy.choose_window(chance.data(), kept, c.k, c.match, trust) : DraftPolicy::Pick{};
        };
        basalt::spec::CopiedWindow c;
        if (with_series) {
            c = basalt::spec::copied_window(d, watch, trust, p, 64, out, [](int) { return 64; }, [&](int32_t id) { return t.bytes(id); },
                                            [&](std::string_view s) { return t.piece(s); }, weigh);
        } else {
            c.drafts.k = d.propose(63, out);
            c.drafts.match = d.last_match();
            if (c.drafts.k > 0) c.pick = weigh(c.drafts, out[0]);
        }
        int a = kept;
        if (c.pick.lookup) {
            for (a = 0; a < c.pick.t - 1 && p + (size_t) a < ids.size() && out[a] == ids[p + (size_t) a];) ++a;
            policy.observe(true, c.pick.t, a, c.drafts.match, cost(c.pick.t), trust);
        }
        for (int i = 0; i <= a && p < ids.size(); ++i) d.append(ids[p++]);
        ++n;
    }
    return n;
}

void copied_tests() {
    const Text t(false);
    const auto bytes = [&](int32_t id) { return t.bytes(id); };
    const auto piece = [&](std::string_view s) { return t.piece(s); };
    DraftPolicy::LookupTrust none;
    basalt::spec::SeriesWatch unwatched;
    const DraftPolicy fresh(64, 0.03, true, 0.0);
    // what a window takes when the drafter's next token is `first` (-1: it has none)
    const auto take = [&](SuffixDrafter& d, size_t produced, int32_t* to, int room, DraftPolicy::LookupTrust& trust, int32_t first = -1) {
        return basalt::spec::copied_window(d, unwatched, trust, produced, 64, to, [&](int) { return room; }, bytes, piece,
                                           [&](const basalt::spec::CopiedDrafts& c, int32_t with) -> DraftPolicy::Pick {
                                               if (first >= 0 && with != first) return {};
                                               return fresh.choose(1, c.k, c.match, trust);
                                           });
    };
    const auto line = [](int i) { return "  item " + std::to_string(i) + " is here,\n"; };
    int32_t out[64] = {};
    std::string table;
    for (int i = 5; i < 9; ++i) table += line(i);
    {   // the row before holds its own number: the series knows the next one, and the rows after it
        SuffixDrafter d(3, 64, 4096);
        const auto v = t.ids(table);
        d.append(v.data(), v.size());
        const auto c = take(d, d.size(), out, 16, none).drafts;
        const std::string want = line(9) + line(10) + line(11) + line(12);
        check(c.series() && c.sure() && c.source() == 3 && c.k == 63 && want.compare(0, 63, t.text(out, c.k)) == 0,
              "a table goes on as a series over the whole window");
        const auto early = take(d, line(8).size(), out, 16, none).drafts;
        check(!early.series() && early.k == 15 && t.text(out, 15) == line(8).substr(0, 15), "the prompt's rows are no evidence: a lookup, in its room");
    }
    {   // the reply writes a text of the prompt back: the copy goes on past the table's end, a series would not
        SuffixDrafter d(3, 64, 4096);
        const auto prompt = t.ids(table + line(9) + "and that is all there is to say.\nNow repeat it.\n"), reply = t.ids(table);
        d.append(prompt.data(), prompt.size());
        d.append(reply.data(), reply.size());
        const auto c = take(d, reply.size(), out, 64, none).drafts;
        check(!c.series() && c.source() == 1 && c.match >= basalt::spec::kCopyMatch && t.text(out, c.k).starts_with(line(9) + "and that is all"),
              "a copy of the prompt stays a copy inside a table");
    }
    {   // a series no window took is judged by what came instead
        SuffixDrafter d(3, 64, 4096);
        const auto v = t.ids(table), next = t.ids(line(9));
        d.append(v.data(), v.size());
        DraftPolicy::LookupTrust right, wrong;
        basalt::spec::SeriesWatch w;
        w.judge(d, right);
        check(DraftPolicy::lookup_rate(DraftPolicy::kSeries, right) == DraftPolicy::lookup_rate(DraftPolicy::kSeries, {}), "no series, no verdict");
        const auto c = take(d, d.size(), out, 16, none).drafts;
        for (int i = 0; i < 3; ++i) DraftPolicy::observe_series(63, 0, right);
        const double low = DraftPolicy::lookup_rate(DraftPolicy::kSeries, right);
        w.untaken(out, c.k, d.size());
        d.append(next.data(), next.size());
        w.judge(d, right);
        check(DraftPolicy::lookup_rate(DraftPolicy::kSeries, right) > low + 0.1, "one that was right earns its trust back");
        w.untaken(out, c.k, d.size());
        d.append(32);
        d.append(32);
        d.append(33);
        w.judge(d, wrong);
        check(DraftPolicy::lookup_rate(DraftPolicy::kSeries, wrong) < 0.9 && w.k == 0, "one that was wrong loses it, once");
    }
    {   // a block repeats with numbered lines in it: behind its last one the series counts on, and only the copy is right
        const auto block = [](char name) {
            std::string s = std::string("## Case ") + name + "\n";
            for (int i = 1; i < 5; ++i) s += "Step " + std::to_string(i) + ": open the page and wait.\n";
            return s + "Expected: no error is shown.\n\n";
        };
        const std::string start = block('Q') + block('K');
        std::string at = block('X');
        at.resize(at.find("Expected"));
        SuffixDrafter d(3, 64, 4096);
        const auto v = t.ids(start + at);
        d.append(v.data(), v.size());
        DraftPolicy::LookupTrust trust;
        const auto counts = take(d, d.size(), out, 64, trust);
        check(counts.pick.lookup && counts.drafts.series() && t.text(out, counts.drafts.k).starts_with("Step 5: open"), "a numbered block: the series counts on");
        const auto refused = take(d, d.size(), out, 64, trust, t.piece("E"));
        check(refused.pick.lookup && !refused.drafts.series() && refused.pick.t > 16 && t.text(out, refused.drafts.k).starts_with("Expected: no error is shown.\n\n## Case "),
              "a series the drafter contradicts leaves the window to the copy");
        check(unwatched.k == std::min(counts.drafts.k, 63) && t.text(unwatched.next, 6) == "Step 5", "and is judged by what comes instead");
        for (int i = 0; i < 6; ++i) DraftPolicy::observe_series(63, 0, trust);
        const auto distrusted = take(d, d.size(), out, 64, trust);
        check(distrusted.pick.lookup && !distrusted.drafts.series() && distrusted.pick.t > 16 && t.text(out, distrusted.drafts.k).starts_with("Expected"),
              "so does a series that has broken before");
        std::string reply, counted;
        for (char c = 'A'; c < 'U'; ++c) reply += block(c);
        for (int i = 1; i < 41; ++i) counted += "  item " + std::to_string(i) + " costs " + std::to_string(500 * i) + " and is here,\n";
        for (const int kept : {0, 4}) {
            const int copies = rounds(t, reply, false, kept), both = rounds(t, reply, true, kept);
            const int rows = rounds(t, counted, false, kept), series = rounds(t, counted, true, kept);
            std::printf("  (%d kept drafts: blocks %d rounds with copies, %d with series too; a counted list %d and %d)\n", kept, copies, both, rows, series);
            check(both <= copies + copies / 20, "blocks with numbered lines take no more rounds than with copies alone");
            check(2 * series < rows, "and a counted list half of them");
        }
    }
    {   // what a round without a series pays, at the longest look back: words, and rows that never settle
        std::mt19937 rng(7);
        for (const bool uneven : {false, true}) {
            SuffixDrafter d(3, 64, 8192);
            for (int i = 0; i < 4096; ++i) d.append(uneven && i % 12 > 5 ? 80 + i % 12 : uneven && i % 12 == 5 ? 10 : (int32_t) (33 + rng() % 90));
            int k = 0;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 2000; ++i) k += basalt::spec::series_drafts(d, d.size(), 63, out, bytes, piece);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 2000;
            std::printf("  (a search that finds no series, %s: %.1f us)\n", uneven ? "uneven rows" : "words", us);
            check(k == 0, "no series where the rows do not agree");
        }
    }
}
// The law of a sampled reply's next token when the drafter draws its drafts: summed exactly over what it may draw, each window
// as copied_window chooses it. A plain row draws from the model's `p`; one that keeps the drafter's draw d by its proposal `q`
// gives d with min(1, p(d) / q(d)) and else what is left of p over q (sampler_tail.cuh, drawn_pick).
void drawn_tests() {
    const Text t(false);
    const auto bytes = [&](int32_t id) { return t.bytes(id); };
    const auto piece = [&](std::string_view s) { return t.piece(s); };
    const auto line = [](int i) { return "  item " + std::to_string(i) + " is here,\n"; };
    struct Case { const char* what; std::string prompt, reply; bool lone; };
    std::string rows;
    for (int i = 5; i < 9; ++i) rows += line(i);
    const std::string words = "the quick brown fox jumps over a lazy dog and runs away.";
    const Case cases[] = {
        {"a series, alone", "", rows, true}, {"a series beside others", "", rows, false},
        {"a long copy, alone", words, words.substr(0, 30), true}, {"a long copy beside others", words, words.substr(0, 30), false},
        {"a short copy, alone", words, "??? fox", true},
    };
    for (const Case& c : cases) {
        SuffixDrafter d(3, 64, 4096);
        const auto prompt = t.ids(c.prompt), reply = t.ids(c.reply);
        d.append(prompt.data(), prompt.size());
        d.append(reply.data(), reply.size());
        double worst = 0.0, shifted = 0.0;
        int taken = 0;
        for (const double top : {0.60, 0.90, 0.35}) {
            // the copied drafts' first token and two others; the drafter draws from the model's own law at 0.4 of its temperature
            int32_t first[64] = {};
            basalt::spec::SeriesWatch watch;
            DraftPolicy::LookupTrust trust;
            DraftPolicy policy(64, 0.03, true, 0.0);
            const auto any = basalt::spec::copied_window(d, watch, trust, reply.size(), 64, first, [](int) { return 64; }, bytes, piece,
                                                         [&](const basalt::spec::CopiedDrafts& x, int32_t) { return policy.choose(1, x.k, x.match, trust); });
            check(any.pick.lookup, c.what);
            const int32_t token[3] = {first[0], 1, 2};
            const double p[3] = {top, (1.0 - top) * 0.7, (1.0 - top) * 0.3};
            double q[3], z = 0.0;
            for (int i = 0; i < 3; ++i) z += q[i] = std::pow(p[i], 1.0 / 0.4);
            for (double& x : q) x /= z;
            double law[3] = {}, naive[3] = {};
            for (int drew = 0; drew < 3; ++drew) {
                const int32_t ids[4] = {token[drew], 7, 8, 9};
                const float best = (float) std::max({p[0], p[1], p[2]}), next = drew == 0 ? 0.99f : 0.05f;   // the chances behind a draft hang on it
                const float chance[4] = {best, next, next, next};
                basalt::spec::CopyChoice choice({ids, chance, 4, false, true, c.lone});
                int32_t out[64] = {};
                const auto w = basalt::spec::copied_window(d, watch, trust, reply.size(), 64, out, [](int) { return 64; }, bytes, piece,
                                                           [&](const basalt::spec::CopiedDrafts& x, int32_t with) -> DraftPolicy::Pick {
                                                               const auto ask = choice.ask(x, with);
                                                               if (ask == basalt::spec::CopyChoice::Ask::no) return {};
                                                               const auto pick = policy.choose_window(choice.chances(ask), 4, x.k, x.match, trust);
                                                               choice.note(x, ask, pick.lookup);
                                                               return pick;
                                                           });
                taken += w.pick.lookup;
                const auto keep = [&](double (&to)[3], bool drawn_row) {
                    if (!drawn_row) {
                        for (int i = 0; i < 3; ++i) to[i] += q[drew] * p[i];
                        return;
                    }
                    const double kept = std::min(1.0, p[drew] / q[drew]);
                    double mass = 0.0;
                    for (int i = 0; i < 3; ++i) mass += std::max(p[i] - q[i], 0.0);
                    to[drew] += q[drew] * kept;
                    for (int i = 0; i < 3 && mass > 0.0; ++i) to[i] += q[drew] * (1.0 - kept) * std::max(p[i] - q[i], 0.0) / mass;
                };
                keep(law, !w.pick.lookup || choice.lead(w.drafts) > 0);
                keep(naive, token[drew] != first[0]);   // the rule before: the copy when the draw agrees, as plain draws
            }
            for (int i = 0; i < 3; ++i) worst = std::max(worst, std::fabs(law[i] - p[i]));
            if (top == 0.60) shifted = naive[0];
        }
        std::printf("  (%s: off the model's law by %.1e at most, %d of 9 windows copied; 0.60 came out at %.2f when an agreed draw was drawn again)\n",
                    c.what, worst, taken, shifted);
        check(worst < 1e-12 && taken > 0, "the next token has the model's law whatever the drafter drew");
        check(std::fabs(shifted - 0.60) > 0.05, "which the plain rule missed");
    }
    // a greedy or seeded request's drafts are not drawn: the choice is the one before
    const int32_t ids[2] = {5, 6};
    const float sure[2] = {0.9f, 0.8f}, unsure[2] = {0.6f, 0.8f};
    basalt::spec::CopiedDrafts copy, series;
    copy.match = 4;
    series.match = DraftPolicy::kSeries;
    using Ask = basalt::spec::CopyChoice::Ask;
    basalt::spec::CopyChoice a({ids, sure, 2, false, false, true}), b({ids, unsure, 2, false, false, true}), none({ids, sure, 0, false, false, false});
    check(a.ask(copy, 5) == Ask::agreed && a.ask(series, 7) == Ask::no && b.ask(series, 7) == Ask::free && b.ask(copy, 7) == Ask::no &&
              none.ask(copy, 7) == Ask::free && a.chances(Ask::agreed) == sure && a.lead(copy) == 0, "without draws the old rule stands");
}

void held_tests() {
    DraftPolicy::LookupTrust trust;
    check(!DraftPolicy::series_held(trust), "a request's first series has not held yet");
    for (int i = 0; i < 3; ++i) DraftPolicy::observe_copied(DraftPolicy::kSeries, 3, 3, trust);
    check(DraftPolicy::series_held(trust), "three narrow windows of it have");
    DraftPolicy::observe_copied(DraftPolicy::kSeries, 15, 0, trust);
    check(!DraftPolicy::series_held(trust), "and a break takes that back");
    DraftPolicy::LookupTrust copies;
    DraftPolicy::observe_copied(30, 5, 5, copies);
    const double good = DraftPolicy::lookup_rate(30, copies);
    DraftPolicy::observe_copied(30, 5, 1, copies);
    check(good > 0.97 && DraftPolicy::lookup_rate(30, copies) < good, "the part of a window that was a copy teaches as a window does");
}
}  // namespace

int run_row_series_test() {
    rows_tests();
    copied_tests();
    drawn_tests();
    held_tests();
    std::printf("row series tests: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
