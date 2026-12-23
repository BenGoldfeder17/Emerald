// tests/ngram/table_copy_shared_test.cpp - one copy of the n-gram table for the models that hold the same one
// (ngram::prepare_table_copy), on synthetic model files: taken over only when every row is equal, compared once, a model
// file that changes noticed, one model deleted without the other, and two starts at once. CPU and disk only.
//
// The bytes around the table differ from model to model and every row carries its table's generation, so rows of a wrong
// table or a wrong place show as a mismatch.
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/ngram/table_copy.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace ng = basalt::ngram;
namespace pf = basalt::platform;

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                                     \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);     \
            std::fprintf(stderr, __VA_ARGS__);                            \
            std::fprintf(stderr, "\n");                                   \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

constexpr uint32_t RB = 72;                 // a row of the published Qwen4-35B-A3B pack's table
constexpr uint64_t HEAD = 3 * 4096 + 192;   // row 0 off a page boundary
constexpr uint32_t ROWS = 60000;            // 4.3 MB of rows: about a thousand pages
constexpr uint64_t TAIL = 1000;             // another tensor after the table
constexpr uint32_t NONE = ~0u;

struct Spec {
    uint32_t gen = 1;            // the table's generation: equal for models that hold the same table
    uint8_t other = 0xAB;        // the bytes around the table
    uint32_t odd_row = NONE;     // one row that differs in one bit
};

void expected_row(uint32_t row, const Spec& s, uint8_t* out) {
    for (uint32_t b = 0; b < RB; ++b) out[b] = (uint8_t) ((row * 2654435761u + b * 97u + s.gen * 31u) >> 7);
    std::memcpy(out, &row, 4);
    std::memcpy(out + 4, &s.gen, 4);
    if (row == s.odd_row) out[RB - 1] ^= 1;
}

bool write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::FILE* f = pf::open_file_utf8(path, "wb");
    if (f == nullptr) return false;
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    return std::fclose(f) == 0 && ok;
}

void write_model(const std::string& path, const Spec& s) {
    std::vector<uint8_t> f(HEAD + (uint64_t) ROWS * RB + TAIL, s.other);
    for (uint32_t i = 0; i < ROWS; ++i) expected_row(i, s, &f[HEAD + (uint64_t) i * RB]);
    CHECK(write_file(path, f), "cannot write %s", path.c_str());
}

ng::TableSource source(const std::string& model) {
    ng::TableSource s;
    s.path = model;
    s.offset = HEAD;
    s.n_rows = ROWS;
    s.row_bytes = RB;
    return s;
}

// One start of `model`: its copy prepared, and every row read back from it.
ng::TableCopy start(const std::string& model, const Spec& s, const char* what, const std::string& at = "",
                    uint32_t samples = 64) {
    const std::string copy = at.empty() ? ng::table_copy_path(model) : at;
    ng::TableCopyOptions opt;
    opt.sample_pages = samples;
    ng::TableCopy out;
    std::string why, err;
    if (!ng::prepare_table_copy(source(model), copy, opt, out, why)) {
        CHECK(false, "%s: %s", what, why.c_str());
        return out;
    }
    ng::PleReader rd;
    if (!rd.open(copy, out.offset, ROWS, 64, 0, err, RB, /*mapped_elsewhere=*/false)) {
        CHECK(false, "%s: the reader cannot open the copy: %s", what, err.c_str());
        return out;
    }
    std::vector<uint32_t> rows(ROWS);
    for (uint32_t i = 0; i < ROWS; ++i) rows[i] = i;
    std::vector<uint8_t> got((size_t) ROWS * RB);
    const auto t = rd.issue(rows.data(), rows.size(), got.data());
    CHECK(rd.collect(t, err), "%s: collect: %s", what, err.c_str());
    uint8_t want[RB];
    for (uint32_t i = 0; i < ROWS; ++i) {
        expected_row(i, s, want);
        if (std::memcmp(want, &got[(size_t) i * RB], RB) != 0) {
            CHECK(false, "%s: row %u is not the model's", what, i);
            break;
        }
    }
    return out;
}

bool one_file(const std::string& a, const std::string& b) {
    pf::FileId x, y;
    return pf::file_id(a, x) && pf::file_id(b, y) && x.same_file(y);
}

bool exists(const std::string& path) {
    uint64_t n = 0;
    return pf::file_size(path, n);
}

int temp_files(const std::string& dir) {
    std::vector<pf::DirFile> files;
    pf::list_files(dir, files);
    int n = 0;
    for (const auto& f : files)
        if (f.name.size() > 4 && f.name.compare(f.name.size() - 4, 4, ".tmp") == 0) ++n;
    return n;
}

struct Pair {   // two models of one folder, and their copies
    std::string dir, a, b, ca, cb;
    explicit Pair(const std::string& d) : dir(d), a(d + "/a.basalt"), b(d + "/b.basalt") {
        ca = ng::table_copy_path(a);
        cb = ng::table_copy_path(b);
        clear();
        CHECK(pf::make_dirs(dir), "cannot make %s", dir.c_str());
    }
    ~Pair() { clear(); }
    void clear() {
        std::vector<pf::DirFile> files;
        pf::list_files(dir, files);
        for (const auto& f : files) pf::remove_file(dir + "/" + f.name);
        pf::remove_file(dir);
    }
};

const Spec kA{1, 0xAB, NONE}, kB{1, 0x17, NONE};

void test_second_model_takes_the_first_copy(const std::string& dir) {
    Pair p(dir);
    write_model(p.a, kA);
    write_model(p.b, kB);
    CHECK(start(p.a, kA, "first model").made, "the first model did not make its copy");
    ng::TableCopy o = start(p.b, kB, "second model");
    CHECK(!o.made && o.compared && o.shared && o.linked_with == p.ca && !o.freed,
          "the second model wrote a copy of the same table (made %d compared %d)", o.made, o.compared);
    CHECK(one_file(p.ca, p.cb), "the two copies are not one file");
    for (int i = 0; i < 2; ++i) {
        o = start(p.b, kB, "second model again");
        CHECK(!o.made && !o.compared && o.shared && o.linked_with.empty(), "the second model compared or wrote again");
        o = start(p.a, kA, "first model again");
        CHECK(!o.made && !o.compared && !o.shared && o.linked_with.empty(), "the first model compared or wrote again");
    }
    CHECK(one_file(p.ca, p.cb), "the two copies are no longer one file");
    CHECK(temp_files(dir) == 0, "a temporary file was left");
}

// Two model files of one size with one write time: nothing in the header of a copy tells whose it is.
void test_equal_size_and_time(const std::string& dir) {
    Pair p(dir);
    write_model(p.a, kA);
    write_model(p.b, kB);
    std::error_code ec;
    std::filesystem::last_write_time(p.b, std::filesystem::last_write_time(p.a, ec), ec);
    int64_t ta = 0, tb = 1;
    CHECK(!ec && pf::file_write_time(p.a, ta) && pf::file_write_time(p.b, tb) && ta == tb, "cannot set a write time");
    CHECK(start(p.a, kA, "equal times, first").made, "the first model did not make its copy");
    ng::TableCopy o = start(p.b, kB, "equal times, second");
    CHECK(!o.made && o.compared && one_file(p.ca, p.cb), "equal times: the second model wrote a copy");
    for (int i = 0; i < 2; ++i) {
        o = start(p.b, kB, "equal times, second again");
        CHECK(!o.made && !o.compared && o.shared, "equal times: the second model compared or wrote again");
        o = start(p.a, kA, "equal times, first again");
        CHECK(!o.made && !o.compared && !o.shared, "equal times: the first model compared or wrote again");
    }
}

// What 1.2.0 left behind for a user of both models: a full copy beside each.
void test_two_copies_become_one(const std::string& dir) {
    Pair p(dir);
    write_model(p.a, kA);
    write_model(p.b, kB);
    start(p.a, kA, "first model");
    CHECK(pf::rename_replace(p.ca, dir + "/aside"), "cannot move the first copy");
    start(p.b, kB, "second model alone");
    CHECK(pf::rename_replace(dir + "/aside", p.ca), "cannot put the first copy back");
    CHECK(!one_file(p.ca, p.cb), "the test needs two copies");
    // what an adoption that stopped half way left behind goes too
    const std::string orphan = p.cb + ".123456789.tmp";
    CHECK(write_file(orphan, std::vector<uint8_t>(8192, 1)), "cannot write %s", orphan.c_str());

    ng::TableCopy o = start(p.b, kB, "second model with both copies");
    CHECK(!o.made && o.compared && o.freed && o.linked_with == p.ca, "the second copy stayed (compared %d)", o.compared);
    CHECK(one_file(p.ca, p.cb), "the two copies are not one file");
    CHECK(!exists(orphan), "an unfinished file of an earlier start was left");
    o = start(p.a, kA, "first model after");
    CHECK(!o.made && !o.compared, "the first model compared or wrote again");
    o = start(p.b, kB, "second model after");
    CHECK(!o.made && !o.compared && !o.freed, "the second model compared or wrote again");
    CHECK(temp_files(dir) == 0, "a temporary file was left");
}

void test_one_bit_keeps_them_apart(const std::string& dir) {
    Pair p(dir);
    Spec odd = kB;
    odd.odd_row = 30011;   // on a page that two samples (the first and the last page) do not see
    write_model(p.a, kA);
    write_model(p.b, odd);
    start(p.a, kA, "first model", "", 2);
    ng::TableCopy o = start(p.b, odd, "one bit differs", "", 2);
    CHECK(o.made && o.compared && !o.shared && !one_file(p.ca, p.cb), "a copy that differs in one bit was taken over");
    for (int i = 0; i < 2; ++i) {
        o = start(p.b, odd, "one bit differs, again", "", 2);
        CHECK(!o.made && !o.compared, "two tables that differ were compared again");
    }
    start(p.a, kA, "first model after", "", 2);
    o = start(p.a, kA, "first model after, again", "", 2);
    CHECK(!o.made && !o.compared, "two tables that differ were compared again from the other side");
    CHECK(temp_files(dir) == 0, "a temporary file was left");
}

void test_changed_model_is_noticed(const std::string& dir) {
    Pair p(dir);
    write_model(p.a, kA);
    write_model(p.b, kB);
    start(p.a, kA, "first model", "", 2);
    start(p.b, kB, "second model", "", 2);
    CHECK(one_file(p.ca, p.cb), "the two copies are not one file");

    // the second model file replaced by one whose table differs in a row no sample sees
    Spec odd = kB;
    odd.odd_row = 30011;
    write_model(p.b, odd);
    ng::TableCopy o = start(p.b, odd, "changed", "", 2);
    CHECK(o.made && !one_file(p.ca, p.cb), "a changed model file kept the old table");
    o = start(p.a, kA, "the other model after the change", "", 2);
    CHECK(!o.made, "the other model lost its copy");

    // and back: the table is the first one's again
    write_model(p.b, kB);
    o = start(p.b, kB, "changed back", "", 2);
    CHECK(!o.made && o.compared && one_file(p.ca, p.cb), "equal again, but not shared again");

    // the model that made the copy changes: the one that shares it keeps the old rows
    const Spec next{2, 0xAB, NONE};
    write_model(p.a, next);
    o = start(p.a, next, "the maker changed", "", 2);
    CHECK(o.made && !one_file(p.ca, p.cb), "the maker's new table was not written");
    o = start(p.b, kB, "after the maker changed", "", 2);
    CHECK(!o.made && !o.compared, "the other model lost its copy when the maker changed");

    // a model file with a new write time and the same rows: compared, not written again
    CHECK(pf::touch_file(p.a), "cannot touch %s", p.a.c_str());
    o = start(p.a, next, "touched", "", 2);
    CHECK(!o.made && o.compared, "a copy that still holds the model's rows was written again");
    o = start(p.a, next, "touched, again", "", 2);
    CHECK(!o.made && !o.compared, "touched: compared again");
}

void test_deleting_one_model(const std::string& dir) {
    for (const bool first : {true, false}) {
        Pair p(dir);
        write_model(p.a, kA);
        write_model(p.b, kB);
        start(p.a, kA, "first model");
        start(p.b, kB, "second model");
        const std::string gone = first ? p.a : p.b, left = first ? p.b : p.a;
        CHECK(pf::remove_file(gone) && pf::remove_file(ng::table_copy_path(gone)), "cannot delete %s", gone.c_str());
        const ng::TableCopy o = start(left, first ? kB : kA, "the model that is left");
        CHECK(!o.made && !o.compared, "the model that is left wrote or compared its copy again");
        pf::FileId id;
        CHECK(pf::file_id(ng::table_copy_path(left), id) && id.links == 1, "a name of the deleted model is left");
    }
}

// A server that runs reads the copy while the other model starts, and while the other model is deleted.
void test_copy_in_use(const std::string& dir) {
    Pair p(dir);
    write_model(p.a, kA);
    write_model(p.b, kB);
    const ng::TableCopy a = start(p.a, kA, "first model");
    ng::PleReader running;
    std::string err;
    CHECK(running.open(p.ca, a.offset, ROWS, 64, 0, err, RB, false), "cannot open the copy: %s", err.c_str());
    const ng::TableCopy o = start(p.b, kB, "second model beside a running first");
    CHECK(!o.made && one_file(p.ca, p.cb), "a copy in use was not shared");
    CHECK(pf::remove_file(p.b) && pf::remove_file(p.cb), "the second model cannot be deleted while the first one runs");
    const uint32_t row = ROWS - 1;
    uint8_t got[RB], want[RB];
    expected_row(row, kA, want);
    CHECK(running.collect(running.issue(&row, 1, got), err) && std::memcmp(got, want, RB) == 0,
          "the running server lost its rows: %s", err.c_str());
}

// Both models told to use one path: it is not written anew each time the other one starts.
void test_one_named_path(const std::string& dir) {
    Pair p(dir);
    const std::string at = dir + "/table";
    write_model(p.a, kA);
    write_model(p.b, kB);
    CHECK(start(p.a, kA, "named path", at).made, "the copy was not made at the path named");
    const ng::TableCopy o = start(p.b, kB, "named path, second model", at);
    CHECK(!o.made && o.compared, "the second model wrote the copy again");
    for (int i = 0; i < 2; ++i) {
        const ng::TableCopy x = start(p.a, kA, "named path, again", at), y = start(p.b, kB, "named path, again", at);
        CHECK(!x.made && !x.compared && !y.made && !y.compared, "the copy at a named path was written or compared again");
    }
}

// The notes are only a shortcut: without them, or with nonsense in them, the rows are compared again.
void test_notes_lost(const std::string& dir) {
    Pair p(dir);
    write_model(p.a, kA);
    write_model(p.b, kB);
    start(p.a, kA, "first model");
    start(p.b, kB, "second model");
    const std::string notes = ng::table_copy_notes_path(p.cb);
    CHECK(exists(notes), "no notes were kept");
    CHECK(pf::remove_file(notes), "cannot delete the notes");
    ng::TableCopy o = start(p.b, kB, "notes deleted");
    CHECK(!o.made && o.compared && one_file(p.ca, p.cb), "notes deleted: not compared again");
    const std::string junk = "same 12\nsame zz zz 4\nsame 1 2 3";
    CHECK(write_file(notes, std::vector<uint8_t>(junk.begin(), junk.end())), "cannot write the notes");
    o = start(p.b, kB, "notes damaged");
    CHECK(!o.made && o.compared && one_file(p.ca, p.cb), "notes damaged: not compared again");
}

// A copy that is damaged where no sample looks is not taken over by another model, and one damaged where a sample looks
// is given up by both.
void test_damaged_copy(const std::string& dir) {
    Pair p(dir);
    write_model(p.a, kA);
    write_model(p.b, kB);
    start(p.a, kA, "first model", "", 2);
    uint64_t size = 0;
    CHECK(pf::file_size(p.ca, size), "no copy");
    std::FILE* f = pf::open_file_utf8(p.ca, "r+b");
    CHECK(f != nullptr && pf::fseek64(f, (int64_t) (size / 2)) == 0 && std::fputc(0x5A, f) != EOF &&
              std::fputc(0xA5, f) != EOF && std::fclose(f) == 0,
          "cannot damage the copy");
    ng::TableCopy o = start(p.b, kB, "second model beside a damaged copy", "", 2);
    CHECK(o.made && !one_file(p.ca, p.cb), "a damaged copy was taken over");
    // with every page sampled the first model sees it, and finds the second one's
    o = start(p.a, kA, "the damaged copy's own model", "", 4096);
    CHECK(!o.made && o.compared && one_file(p.ca, p.cb), "the damaged copy was not given up for the good one");
}

// A start that stopped after its copy became another name of the first one, before the old copy was deleted.
void test_a_start_stopped_at_the_last_step(const std::string& dir) {
    Pair p(dir);
    write_model(p.a, kA);
    write_model(p.b, kB);
    start(p.a, kA, "first");
    start(p.b, kB, "second");
    CHECK(one_file(p.ca, p.cb), "the second model did not take the first one's copy");
    const std::string left = p.cb + ".123456789.tmp";
    const std::string used = p.cb + "." + std::to_string((long long) pf::process_id()) + ".tmp";
    CHECK(write_file(left, std::vector<uint8_t>(8192, 1)) && write_file(used, std::vector<uint8_t>(8192, 1)), "cannot write %s", left.c_str());
    start(p.a, kA, "the other model again");
    CHECK(exists(left), "a start removed another model's file");
    start(p.b, kB, "the model again");
    CHECK(!exists(left), "what a stopped start set aside stayed");
    CHECK(exists(used), "a file of a process that runs was removed");
    pf::remove_file(used);
}

void test_two_starts_at_once(const std::string& dir) {
    for (int round = 0; round < 12; ++round) {
        Pair p(dir);
        write_model(p.a, kA);
        write_model(p.b, kB);
        if (round % 3 == 1) {   // both have a copy of their own
            start(p.a, kA, "at once, first copy");
            pf::rename_replace(p.ca, dir + "/aside");
            start(p.b, kB, "at once, second copy");
            pf::rename_replace(dir + "/aside", p.ca);
        } else if (round % 3 == 2) {
            start(p.a, kA, "at once, one copy");
        }
        bool ok[2] = {false, false};
        std::string why[2];
        const auto go = [&](int i) {
            ng::TableCopy out;
            ok[i] = ng::prepare_table_copy(source(i == 0 ? p.a : p.b), i == 0 ? p.ca : p.cb, ng::TableCopyOptions{}, out,
                                           why[i]);
        };
        std::thread ta(go, 0), tb(go, 1);
        ta.join();
        tb.join();
        CHECK(ok[0] && ok[1], "round %d: a start was left without its copy: %s%s", round, why[0].c_str(), why[1].c_str());
        start(p.a, kA, "after two starts at once");
        start(p.b, kB, "after two starts at once");
        start(p.a, kA, "after two starts at once");
        CHECK(one_file(p.ca, p.cb), "round %d: still two copies", round);
        CHECK(temp_files(dir) == 0, "round %d: a temporary file was left", round);
    }
}

}  // namespace

int main() {
    const std::string dir = pf::temp_dir() + "/table_copy_shared_test." + std::to_string((long long) pf::process_id());
    test_second_model_takes_the_first_copy(dir);
    test_equal_size_and_time(dir);
    test_two_copies_become_one(dir);
    test_one_bit_keeps_them_apart(dir);
    test_changed_model_is_noticed(dir);
    test_deleting_one_model(dir);
    test_copy_in_use(dir);
    test_one_named_path(dir);
    test_notes_lost(dir);
    test_damaged_copy(dir);
    test_a_start_stopped_at_the_last_step(dir);
    test_two_starts_at_once(dir);
    if (g_fail) {
        std::fprintf(stderr, "table_copy_shared_test: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("table_copy_shared_test: all checks passed\n");
    return 0;
}
