// tests/ngram/table_copy_test.cpp - the n-gram table as a file of its own (ngram::prepare_table_copy), on synthetic
// model files: the copy made and read back through PleReader, kept when in step, made again when the model file or
// the copy changes, and refused where it must not be written. CPU and disk only.
//
// Every row of the synthetic table encodes its own index and the model file's generation, so a copy with a wrong
// offset or one left from another model file shows as a mismatch rather than as plausible data.
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/ngram/table_copy.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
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
constexpr uint64_t HEAD = 3 * 4096 + 192;   // row 0 off a page boundary, as a shard's data offset can leave it
constexpr uint32_t ROWS = 60000;            // 4.3 MB of rows: about a thousand pages
constexpr uint64_t TAIL = 1000;             // another tensor after the table

void expected_row(uint32_t row, uint32_t gen, uint8_t* out) {
    for (uint32_t b = 0; b < RB; ++b) out[b] = (uint8_t) ((row * 2654435761u + b * 97u + gen * 31u) >> 7);
    std::memcpy(out, &row, 4);
    std::memcpy(out + 4, &gen, 4);
}

std::vector<uint8_t> model_bytes(uint32_t rows, uint32_t gen) {
    std::vector<uint8_t> f(HEAD + (uint64_t) rows * RB + TAIL, 0xAB);
    for (uint32_t i = 0; i < rows; ++i) expected_row(i, gen, &f[HEAD + (uint64_t) i * RB]);
    std::memset(&f[HEAD + (uint64_t) rows * RB], 0xCD, TAIL);
    return f;
}

bool write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::FILE* f = pf::open_file_utf8(path, "wb");
    if (f == nullptr) return false;
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    return std::fclose(f) == 0 && ok;
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::vector<uint8_t> out;
    uint64_t n = 0;
    if (!pf::file_size(path, n)) return out;
    std::FILE* f = pf::open_file_utf8(path, "rb");
    if (f == nullptr) return out;
    out.resize((size_t) n);
    if (std::fread(out.data(), 1, out.size(), f) != out.size()) out.clear();
    std::fclose(f);
    return out;
}

ng::TableSource source(const std::string& model, uint32_t rows = ROWS) {
    ng::TableSource s;
    s.path = model;
    s.offset = HEAD;
    s.n_rows = rows;
    s.row_bytes = RB;
    return s;
}

// The rows of generation `gen` read back from the copy through the reader, opened as a file nothing maps.
bool copy_reads(const std::string& copy, uint64_t offset, uint32_t gen, const char* what) {
    ng::PleReader rd;
    std::string err;
    if (!rd.open(copy, offset, ROWS, 64, 0, err, RB, /*mapped_elsewhere=*/false)) {
        CHECK(false, "%s: the reader cannot open the copy: %s", what, err.c_str());
        return false;
    }
    std::mt19937 rng(11);
    std::vector<uint32_t> rows(3000);
    for (auto& r : rows) r = rng() % ROWS;
    rows[0] = 0;
    rows[1] = ROWS - 1;
    std::vector<uint8_t> out(rows.size() * RB);
    const auto t = rd.issue(rows.data(), rows.size(), out.data());
    if (!rd.collect(t, err)) {
        CHECK(false, "%s: collect: %s", what, err.c_str());
        return false;
    }
    uint8_t want[RB];
    for (size_t i = 0; i < rows.size(); ++i) {
        expected_row(rows[i], gen, want);
        if (std::memcmp(want, &out[i * RB], RB) != 0) {
            CHECK(false, "%s: row %u differs", what, rows[i]);
            return false;
        }
    }
    return true;
}

// The files in `dir` whose names end in `.tmp`.
int temp_files(const std::string& dir) {
    std::vector<pf::DirFile> files;
    pf::list_files(dir, files);
    int n = 0;
    for (const auto& f : files)
        if (f.name.size() > 4 && f.name.compare(f.name.size() - 4, 4, ".tmp") == 0) ++n;
    return n;
}

void test_make_read_keep(const std::string& dir) {
    const std::string model = dir + "/m1.basalt", copy = ng::table_copy_path(model);
    CHECK(copy == model + ".ngram", "the copy's default name is %s", copy.c_str());
    CHECK(write_file(model, model_bytes(ROWS, 1)), "cannot write %s", model.c_str());
    const std::vector<uint8_t> model_before = read_file(model);

    ng::TableCopyOptions opt;
    ng::TableCopy out;
    std::string why;
    CHECK(ng::prepare_table_copy(source(model), copy, opt, out, why), "make: %s", why.c_str());
    CHECK(out.made, "make: the copy was not reported as made");
    CHECK(out.offset % 4096 == HEAD % 4096, "make: row 0 at %llu, not at the model file's place in its page",
          (unsigned long long) out.offset);
    uint64_t size = 0;
    CHECK(pf::file_size(copy, size) && size == out.bytes && size % 4096 == 0 &&
              size >= out.offset + (uint64_t) ROWS * RB,
          "make: the copy holds %llu bytes (reported %llu)", (unsigned long long) size, (unsigned long long) out.bytes);
    copy_reads(copy, out.offset, 1, "make");
    CHECK(temp_files(dir) == 0, "make: a temporary file was left");
    CHECK(read_file(model) == model_before, "make: the model file changed");

    // in step: kept as it is
    ng::TableCopy again;
    CHECK(ng::prepare_table_copy(source(model), copy, opt, again, why), "keep: %s", why.c_str());
    CHECK(!again.made, "keep: a copy in step was made again");
    CHECK(again.offset == out.offset && again.bytes == out.bytes, "keep: another offset or size");
    opt.make = false;
    CHECK(ng::prepare_table_copy(source(model), copy, opt, again, why), "keep, make off: %s", why.c_str());
}

void test_missing(const std::string& dir) {
    const std::string model = dir + "/m2.basalt", copy = model + ".ngram";
    CHECK(write_file(model, model_bytes(ROWS, 2)), "cannot write %s", model.c_str());
    ng::TableCopyOptions opt;
    opt.make = false;
    ng::TableCopy out;
    std::string why;
    CHECK(!ng::prepare_table_copy(source(model), copy, opt, out, why), "missing, make off: a copy was reported");
    CHECK(!why.empty(), "missing: no reason given");
    uint64_t size = 0;
    CHECK(!pf::file_size(copy, size), "missing, make off: a copy was written");
}

void test_model_changed(const std::string& dir) {
    const std::string model = dir + "/m3.basalt", copy = model + ".ngram";
    CHECK(write_file(model, model_bytes(ROWS, 3)), "cannot write %s", model.c_str());
    ng::TableCopyOptions opt;
    ng::TableCopy out;
    std::string why;
    CHECK(ng::prepare_table_copy(source(model), copy, opt, out, why), "first: %s", why.c_str());

    // the model file rewritten with another table of the same size
    CHECK(write_file(model, model_bytes(ROWS, 4)), "cannot rewrite %s", model.c_str());
    opt.make = false;
    CHECK(!ng::prepare_table_copy(source(model), copy, opt, out, why), "changed, make off: the old copy was accepted");
    opt.make = true;
    CHECK(ng::prepare_table_copy(source(model), copy, opt, out, why) && out.made, "changed: not made again: %s",
          why.c_str());
    copy_reads(copy, out.offset, 4, "changed");

    // the same bytes with a new write time: the copy is out of step too
    CHECK(pf::touch_file(model), "cannot touch %s", model.c_str());
    opt.make = false;
    CHECK(!ng::prepare_table_copy(source(model), copy, opt, out, why), "touched, make off: the copy was accepted");

    // another table geometry against the copy there
    opt.make = true;
    CHECK(ng::prepare_table_copy(source(model), copy, opt, out, why), "touched: %s", why.c_str());
    opt.make = false;
    CHECK(!ng::prepare_table_copy(source(model, ROWS - 1), copy, opt, out, why), "fewer rows: the copy was accepted");
    CHECK(temp_files(dir) == 0, "changed: a temporary file was left");
}

void test_copy_damaged(const std::string& dir) {
    const std::string model = dir + "/m4.basalt", copy = model + ".ngram";
    CHECK(write_file(model, model_bytes(ROWS, 5)), "cannot write %s", model.c_str());
    ng::TableCopyOptions opt;
    ng::TableCopy out;
    std::string why;
    CHECK(ng::prepare_table_copy(source(model), copy, opt, out, why), "first: %s", why.c_str());
    const std::vector<uint8_t> good = read_file(copy);
    CHECK(good.size() > 8192, "the copy is too small to damage");
    if (good.size() <= 8192) return;

    // a byte of the table's first page
    std::vector<uint8_t> bad = good;
    bad[(size_t) out.offset + 100] ^= 0x5A;
    CHECK(write_file(copy, bad), "cannot damage the copy");
    opt.make = false;
    CHECK(!ng::prepare_table_copy(source(model), copy, opt, out, why), "a changed page was accepted");
    opt.make = true;
    CHECK(ng::prepare_table_copy(source(model), copy, opt, out, why) && out.made, "not made again: %s", why.c_str());
    CHECK(read_file(copy) == good, "the copy made again differs from the first");

    // a byte of the table's last page
    bad = good;
    bad[bad.size() - 4096 + 7] ^= 0x01;
    CHECK(write_file(copy, bad), "cannot damage the copy");
    opt.make = false;
    CHECK(!ng::prepare_table_copy(source(model), copy, opt, out, why), "a changed last page was accepted");

    // cut short
    bad.assign(good.begin(), good.begin() + (ptrdiff_t) (good.size() / 2));
    CHECK(write_file(copy, bad), "cannot cut the copy");
    CHECK(!ng::prepare_table_copy(source(model), copy, opt, out, why), "a copy cut short was accepted");

    // a changed header
    bad = good;
    bad[40] ^= 0x10;
    CHECK(write_file(copy, bad), "cannot damage the header");
    CHECK(!ng::prepare_table_copy(source(model), copy, opt, out, why), "a changed header was accepted");
    opt.make = true;
    CHECK(ng::prepare_table_copy(source(model), copy, opt, out, why) && out.made, "header: not made again: %s",
          why.c_str());
    copy_reads(copy, out.offset, 5, "made again");
}

void test_never_replaced(const std::string& dir) {
    const std::string model = dir + "/m5.basalt";
    CHECK(write_file(model, model_bytes(ROWS, 6)), "cannot write %s", model.c_str());
    const std::vector<uint8_t> model_before = read_file(model);
    ng::TableCopyOptions opt;
    ng::TableCopy out;
    std::string why;

    // the model file named as the copy
    CHECK(!ng::prepare_table_copy(source(model), model, opt, out, why), "the model file was taken as its own copy");
    CHECK(read_file(model) == model_before, "the model file named as the copy changed");

    // a file that is not a table copy
    const std::string other = dir + "/notes.ngram";
    const std::vector<uint8_t> text(20000, 'x');
    CHECK(write_file(other, text), "cannot write %s", other.c_str());
    CHECK(!ng::prepare_table_copy(source(model), other, opt, out, why), "a file that is not a copy was replaced");
    CHECK(read_file(other) == text, "a file that is not a copy changed");

    // no room: the volume would keep less than asked
    const std::string copy = model + ".ngram";
    opt.keep_free = ~0ull / 4;
    CHECK(!ng::prepare_table_copy(source(model), copy, opt, out, why), "made without the room asked for");
    CHECK(why.find("free") != std::string::npos, "no room: the reason does not say so: %s", why.c_str());
    uint64_t size = 0;
    CHECK(!pf::file_size(copy, size), "no room: a copy was written");

    // a folder that does not exist
    opt.keep_free = 0;
    CHECK(!ng::prepare_table_copy(source(model), dir + "/missing/m5.ngram", opt, out, why), "made in a missing folder");
    CHECK(!why.empty(), "missing folder: no reason given");

    // a table that does not fit the model file
    CHECK(!ng::prepare_table_copy(source(model, ROWS * 2), copy, opt, out, why), "a table past the end was copied");
    CHECK(!pf::file_size(copy, size), "a table past the end: a copy was written");
    CHECK(temp_files(dir) == 0, "refusals left a temporary file");
    CHECK(read_file(model) == model_before, "the model file changed");
}

void test_orphan_removed(const std::string& dir) {
    const std::string model = dir + "/m6.basalt", copy = model + ".ngram";
    CHECK(write_file(model, model_bytes(ROWS, 7)), "cannot write %s", model.c_str());
    // what a start that stopped while it wrote the copy leaves behind
    const std::string orphan = copy + ".123456789.tmp";
    CHECK(write_file(orphan, std::vector<uint8_t>(8192, 1)), "cannot write %s", orphan.c_str());
    ng::TableCopyOptions opt;
    ng::TableCopy out;
    std::string why;
    CHECK(ng::prepare_table_copy(source(model), copy, opt, out, why) && out.made, "make: %s", why.c_str());
    uint64_t size = 0;
    CHECK(!pf::file_size(orphan, size), "the unfinished copy of an earlier start was left");
}

}  // namespace

int main() {
    const std::string dir = pf::temp_dir() + "/table_copy_test." + std::to_string((long long) pf::process_id());
    if (!pf::make_dirs(dir)) {
        std::fprintf(stderr, "cannot make %s\n", dir.c_str());
        return 2;
    }
    test_make_read_keep(dir);
    test_missing(dir);
    test_model_changed(dir);
    test_copy_damaged(dir);
    test_never_replaced(dir);
    test_orphan_removed(dir);
    std::vector<pf::DirFile> files;
    pf::list_files(dir, files);
    for (const auto& f : files) pf::remove_file(dir + "/" + f.name);
    pf::remove_file(dir);
    if (g_fail) {
        std::fprintf(stderr, "table_copy_test: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("table_copy_test: all checks passed\n");
    return 0;
}
