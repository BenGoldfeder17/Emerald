// src/ngram/table_copy.cpp - see include/basalt/ngram/table_copy.hpp.
#include "basalt/ngram/table_copy.hpp"

#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/shared_memory.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <future>
#include <vector>

namespace basalt::ngram {
namespace {

namespace pf = basalt::platform;

constexpr uint64_t kPage = 4096;
constexpr uint64_t kChunk = 64ull << 20;   // one read and one write while a copy is made
constexpr char kMagic[8] = {'B', 'N', 'G', 'R', 'A', 'M', 'C', 'P'};
constexpr uint32_t kVersion = 1;

// The copy's first page; the rest of the page is zeros. The model file's pages from the one that holds row 0 to the
// one that holds the last row follow it, so row 0 keeps its place inside its page.
struct Header {
    char magic[8];
    uint32_t version;
    uint32_t row_bytes;
    uint64_t n_rows;
    uint64_t rows_offset;     // byte of row 0 in the copy
    uint64_t source_offset;   // byte of row 0 in the model file
    uint64_t source_bytes;    // the model file's size
    int64_t source_time;      // its last write time (platform::file_write_time)
    uint64_t copy_bytes;      // the copy's size, a multiple of the page
    uint64_t header_hash;     // FNV-1a of this header with this field 0
};
static_assert(sizeof(Header) <= kPage, "the header is one page");

uint64_t header_hash(Header h) {
    h.header_hash = 0;
    uint64_t x = 1469598103934665603ull;
    const uint8_t* p = (const uint8_t*) &h;
    for (size_t i = 0; i < sizeof h; ++i) x = (x ^ p[i]) * 1099511628211ull;
    return x;
}

uint64_t page_up(uint64_t x) { return (x + kPage - 1) / kPage * kPage; }

struct Fd {
    int fd = -1;
    explicit Fd(int f = -1) : fd(f) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() { close(); }
    void close() {
        if (fd >= 0) pf::close_fd(fd);
        fd = -1;
    }
};

struct Buf {
    uint8_t* p;
    explicit Buf(size_t n) : p((uint8_t*) pf::DirectFile::alloc_aligned(n)) {}
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { pf::DirectFile::free_aligned(p); }
};

// A file opened to be read around the OS cache where the platform allows it, else through the cache.
int open_read(const std::string& path) {
    const int fd = pf::open_unbuffered(path);
    return fd >= 0 ? fd : pf::open_fd_utf8(path);
}

// What the model file says its copy holds: the copy's header, and the model file's page that holds row 0.
struct Expect {
    Header h;
    uint64_t first = 0;
    uint64_t pages() const { return (h.copy_bytes - kPage) / kPage; }
    // the part of [at, at + n) of the copy's pages (`at` counted from its first one) that holds rows, from `at` on
    uint64_t row_begin(uint64_t at) const {
        const uint64_t lo = h.rows_offset - kPage;
        return lo > at ? lo - at : 0;
    }
    uint64_t row_end(uint64_t at, uint64_t n) const {
        const uint64_t hi = h.rows_offset - kPage + h.n_rows * h.row_bytes;
        return hi > at ? std::min(n, hi - at) : 0;
    }
};

bool expect(const TableSource& src, Expect& e, std::string& why) {
    if (src.row_bytes == 0 || src.row_bytes > kPage || src.n_rows == 0) {
        why = "the n-gram table of " + src.path + " has no rows to copy";
        return false;
    }
    uint64_t size = 0;
    int64_t time = 0;
    if (!pf::file_size(src.path, size) || !pf::file_write_time(src.path, time)) {
        why = "cannot read the size and write time of " + src.path;
        return false;
    }
    if (src.n_rows > ~0ull / src.row_bytes || src.offset > size || src.n_rows * src.row_bytes > size - src.offset) {
        why = "the n-gram table extends past the end of " + src.path;
        return false;
    }
    e.first = src.offset / kPage * kPage;
    std::memset(&e.h, 0, sizeof e.h);
    std::memcpy(e.h.magic, kMagic, sizeof kMagic);
    e.h.version = kVersion;
    e.h.row_bytes = src.row_bytes;
    e.h.n_rows = src.n_rows;
    e.h.rows_offset = kPage + (src.offset - e.first);
    e.h.source_offset = src.offset;
    e.h.source_bytes = size;
    e.h.source_time = time;
    e.h.copy_bytes = kPage + page_up(src.offset + src.n_rows * src.row_bytes) - e.first;
    e.h.header_hash = header_hash(e.h);
    return true;
}

// The copy's pages a check compares: `k` spread from the first to the last.
std::vector<uint64_t> sample_pages(uint64_t n_pages, uint32_t k) {
    std::vector<uint64_t> v;
    if (n_pages == 0) return v;
    k = std::max<uint32_t>(k, 2);
    for (uint32_t i = 0; i < k; ++i) v.push_back(n_pages == 1 ? 0 : (n_pages - 1) * i / (k - 1));
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

// A copy made from a model file whose table has the same shape and the same place in its page as `e`'s.
bool same_shape(const Header& h, const Expect& e) {
    return h.version == e.h.version && h.row_bytes == e.h.row_bytes && h.n_rows == e.h.n_rows &&
           h.rows_offset == e.h.rows_offset && h.copy_bytes == e.h.copy_bytes;
}

// What an earlier start found when it compared every row of a copy with a model file's table. The hash of the copy
// `e` describes stands for the model file (its size, write time and table's place are in it), the copy's own header hash
// and write time for the copy: when either changes, the note says nothing any more.
struct Note {
    bool same = false;
    uint64_t model = 0;
    uint64_t copy = 0;
    int64_t copy_time = 0;
    bool about(const Expect& e, uint64_t copy_hash, int64_t time) const {
        return model == e.h.header_hash && copy == copy_hash && copy_time == time;
    }
};
constexpr size_t kMaxNotes = 32;

struct Notes {
    std::vector<Note> v;
    const Note* find(const Expect& e, uint64_t copy_hash, int64_t time) const {
        for (const Note& n : v)
            if (n.about(e, copy_hash, time)) return &n;
        return nullptr;
    }
};

Notes read_notes(const std::string& copy_path) {
    Notes notes;
    std::FILE* f = pf::open_file_utf8(table_copy_notes_path(copy_path), "rb");
    if (f == nullptr) return notes;
    char line[256];
    while (notes.v.size() < kMaxNotes && std::fgets(line, sizeof line, f) != nullptr) {
        char word[16] = {}, end = 0;
        Note n;
        if (std::sscanf(line, "%15s %16" SCNx64 " %16" SCNx64 " %" SCNd64 "%c", word, &n.model, &n.copy, &n.copy_time,
                        &end) != 5 || end != '\n')
            continue;
        n.same = std::strcmp(word, "same") == 0;
        if (n.same || std::strcmp(word, "differs") == 0) notes.v.push_back(n);
    }
    std::fclose(f);
    return notes;
}

// The temporary name this process writes beside a copy.
std::string temp_path(const std::string& path) {
    return path + "." + std::to_string((long long) pf::process_id()) + ".tmp";
}

bool write_notes(const std::string& copy_path, const Notes& notes) {
    std::string text = "# n-gram table copies compared row by row with a model file's table; without this file they are "
                       "compared again\n";
    for (const Note& n : notes.v) {
        char line[128];
        std::snprintf(line, sizeof line, "%s %016" PRIx64 " %016" PRIx64 " %" PRId64 "\n", n.same ? "same" : "differs",
                      n.model, n.copy, n.copy_time);
        text += line;
    }
    const std::string tmp = temp_path(copy_path);
    const int fd = pf::open_write_utf8(tmp);
    if (fd < 0) return false;
    const bool ok = pf::pwrite_all(fd, text.data(), text.size(), 0) && pf::sync_fd(fd);
    pf::close_fd(fd);
    if (ok && pf::rename_replace(tmp, table_copy_notes_path(copy_path))) return true;
    pf::remove_file(tmp);
    return false;
}

void add_note(Notes& notes, const Note& n) {
    if (notes.v.size() >= kMaxNotes) notes.v.erase(notes.v.begin());
    notes.v.push_back(n);
}

// Opens the copy at `path` and reads its header, with the file's id and write time.
struct Opened {
    Fd fd;
    Header h{};
    pf::FileId id;
    int64_t time = 0;
    uint64_t size = 0;
};
enum class Copy { None, Unreadable, NotOne, Damaged, Ok };

Copy open_copy(const std::string& path, Opened& o) {
    if (!pf::file_size(path, o.size)) return Copy::None;
    o.fd.fd = open_read(path);
    Buf page(kPage);
    if (o.fd.fd < 0 || page.p == nullptr) return Copy::Unreadable;
    if (o.size < kPage || !pf::pread_all(o.fd.fd, page.p, kPage, 0)) return Copy::NotOne;
    std::memcpy(&o.h, page.p, sizeof o.h);
    if (std::memcmp(o.h.magic, kMagic, sizeof kMagic) != 0) return Copy::NotOne;
    return o.h.header_hash == header_hash(o.h) && pf::file_write_time(path, o.time) ? Copy::Ok : Copy::Damaged;
}

// Compares pages of the open copy, spread from its first to its last, with the model file's. `rows_only`: the bytes
// before the first row and after the last one are another model's, and nothing reads them.
bool samples_match(const std::string& model, const Expect& e, int copy, uint32_t samples, bool rows_only, bool& read) {
    read = false;
    Fd src(pf::open_fd_utf8(model));
    Buf page(kPage), other(kPage);
    if (src.fd < 0 || page.p == nullptr || other.p == nullptr) return false;
    for (const uint64_t j : sample_pages(e.pages(), samples)) {
        const uint64_t at = e.first + j * kPage;
        const uint64_t valid = std::min<uint64_t>(kPage, e.h.source_bytes - at);
        if (!pf::pread_all(copy, page.p, kPage, kPage + j * kPage) || !pf::pread_all(src.fd, other.p, valid, at))
            return false;
        std::memset(other.p + valid, 0, kPage - valid);
        const uint64_t lo = rows_only ? e.row_begin(j * kPage) : 0, hi = rows_only ? e.row_end(j * kPage, kPage) : kPage;
        if (lo < hi && std::memcmp(page.p + lo, other.p + lo, hi - lo) != 0) {
            read = true;
            return false;
        }
    }
    read = true;
    return true;
}

// Whether `path` holds the copy `e` describes, or one of another model file that `notes` says has the same rows.
// `exists`: a file is there; `is_copy`: it starts with a copy's header, in step or not; `shared`: another model made it.
bool check(const std::string& model, const Expect& e, const std::string& path, const Notes& notes, uint32_t samples,
           bool& exists, bool& is_copy, bool& shared, std::string& why) {
    Opened o;
    const Copy c = open_copy(path, o);
    exists = c != Copy::None;
    is_copy = c == Copy::Damaged || c == Copy::Ok;
    shared = false;
    switch (c) {
        case Copy::None: why = "there is no copy at " + path; return false;
        case Copy::Unreadable: why = "cannot read " + path; return false;
        case Copy::NotOne: why = path + " is not a copy of an n-gram table"; return false;
        case Copy::Damaged: why = "the n-gram table's copy " + path + " is damaged"; return false;
        case Copy::Ok: break;
    }
    if (o.size < o.h.copy_bytes) {
        why = "the n-gram table's copy " + path + " is shorter than its table";
        return false;
    }
    bool read = true;
    if (std::memcmp(&o.h, &e.h, sizeof o.h) == 0 && samples_match(model, e, o.fd.fd, samples, /*rows_only=*/false, read))
        return true;
    // Another model's copy, also when that model file has this one's size and write time and so the same header.
    const Note* n = read && same_shape(o.h, e) ? notes.find(e, o.h.header_hash, o.time) : nullptr;
    shared = n != nullptr && n->same && samples_match(model, e, o.fd.fd, samples, /*rows_only=*/true, read);
    if (!shared)
        why = read ? "the n-gram table's copy " + path + " is out of step with " + model
                   : "cannot read " + path + " and " + model + " to compare them";
    return shared;
}

// Reads [at, at + n) of a file whose bytes end at `at + valid` (valid <= n). The reads stay aligned for a file
// read around the cache: only the last one, at the end of the file, comes back short.
bool read_part(int fd, uint8_t* p, uint64_t n, uint64_t valid, uint64_t at) {
    uint64_t done = 0;
    while (done < valid) {
        errno = 0;
        const int64_t got = pf::pread(fd, p + done, (size_t) (n - done), at + done);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        done += (uint64_t) got;
    }
    return true;
}

void split_path(const std::string& path, std::string& dir, std::string& name) {
    const size_t k = path.find_last_of("/\\");
    dir = k == std::string::npos ? "." : k == 0 ? path.substr(0, 1) : path.substr(0, k);
    name = k == std::string::npos ? path : path.substr(k + 1);
}

// What a start that stopped while it wrote a copy, or set one aside, left: `<name>.<process>.tmp` of a process that is gone.
void remove_orphans(const std::string& dir, const std::string& name, const std::vector<pf::DirFile>& files) {
    const std::string head = name + ".";
    for (const auto& f : files) {
        if (f.name.size() <= head.size() + 4 || f.name.compare(0, head.size(), head) != 0 ||
            f.name.compare(f.name.size() - 4, 4, ".tmp") != 0)
            continue;
        const std::string id = f.name.substr(head.size(), f.name.size() - head.size() - 4);
        if (id.empty() || id.size() > 18 || id.find_first_not_of("0123456789") != std::string::npos) continue;
        if (pf::SharedMemoryRegion::pid_alive(std::stoull(id))) continue;   // this process's too: another thread may be at it
        pf::remove_file(dir + "/" + f.name);
    }
}

// Writes the copy `e` describes to a temporary file beside `path`, checks it, and puts it in place. False when it
// cannot be written; `placed` false when it was written but another file kept its place (an open copy).
bool make(const TableSource& src, const Expect& e, const std::string& path, const TableCopyOptions& opt, bool& placed,
          std::string& why) {
    placed = false;
    std::string dir, name;
    split_path(path, dir, name);
    std::vector<pf::DirFile> files;
    if (!pf::list_files(dir, files)) {
        why = "cannot make the n-gram table's copy " + path + ": its folder cannot be read";
        return false;
    }
    remove_orphans(dir, name, files);
    const uint64_t free_bytes = pf::disk_free_bytes(dir);
    if (free_bytes < e.h.copy_bytes || free_bytes - e.h.copy_bytes < opt.keep_free) {
        char buf[200];
        std::snprintf(buf, sizeof buf, ": the copy takes %.1f GiB and the volume has %.1f GiB free, of which %.1f GiB is kept free",
                      (double) e.h.copy_bytes / 1073741824.0, (double) free_bytes / 1073741824.0,
                      (double) opt.keep_free / 1073741824.0);
        why = "no copy of the n-gram table made at " + path + buf;
        return false;
    }
    const std::string tmp = temp_path(path);
    struct Removed {   // the temporary file goes unless it was put in place; declared first, so it is closed by then
        const std::string& path;
        bool keep = false;
        ~Removed() {
            if (!keep) pf::remove_file(path);
        }
    } removed{tmp};
    Fd out(pf::open_write_uncached(tmp));
    if (out.fd < 0) out.fd = pf::open_write_utf8(tmp);
    if (out.fd < 0) {
        why = "cannot create " + tmp;
        return false;
    }
    Fd in(open_read(src.path));
    Buf buf(kChunk);
    if (in.fd < 0 || buf.p == nullptr) {
        why = "cannot read " + src.path + " to copy its n-gram table";
        return false;
    }
    const uint64_t end = e.first + (e.h.copy_bytes - kPage);
    for (uint64_t at = e.first; at < end; at += kChunk) {
        const uint64_t n = std::min(kChunk, end - at), valid = std::min(n, e.h.source_bytes - at);
        if (!read_part(in.fd, buf.p, n, valid, at)) {
            why = "cannot read " + src.path + " to copy its n-gram table";
            return false;
        }
        if (valid < n) std::memset(buf.p + valid, 0, n - valid);
        if (!pf::pwrite_all(out.fd, buf.p, n, kPage + (at - e.first))) {
            why = "cannot write " + tmp;
            return false;
        }
    }
    std::memset(buf.p, 0, kPage);
    std::memcpy(buf.p, &e.h, sizeof e.h);
    if (!pf::pwrite_all(out.fd, buf.p, kPage, 0) || !pf::sync_fd(out.fd)) {
        why = "cannot write " + tmp;
        return false;
    }
    out.close();
    in.close();
    bool exists = false, is_copy = false, shared = false;
    if (!check(src.path, e, tmp, Notes{}, opt.sample_pages, exists, is_copy, shared, why)) {
        why = "the copy written does not read back: " + why;
        return false;
    }
    placed = pf::rename_replace(tmp, path);
    removed.keep = placed;
    return true;
}

enum class Rows { Same, Differ, Unread };

// Compares every row of an open copy with the model file's table: the two files are read side by side.
Rows compare_rows(const TableSource& src, const Expect& e, int copy) {
    Fd in(open_read(src.path));
    Buf a(kChunk), b(kChunk);
    if (in.fd < 0 || a.p == nullptr || b.p == nullptr) return Rows::Unread;
    const uint64_t bytes = e.h.copy_bytes - kPage;
    for (uint64_t at = 0; at < bytes; at += kChunk) {
        const uint64_t n = std::min(kChunk, bytes - at), valid = std::min(n, e.h.source_bytes - (e.first + at));
        auto model = std::async([&] { return read_part(in.fd, a.p, n, valid, e.first + at); });
        const bool got = read_part(copy, b.p, n, n, kPage + at);
        if (!model.get() || !got) return Rows::Unread;
        const uint64_t lo = e.row_begin(at), hi = e.row_end(at, n);
        if (lo < hi && std::memcmp(a.p + lo, b.p + lo, hi - lo) != 0) return Rows::Differ;
    }
    // a model file written to meanwhile was not compared
    Expect now;
    std::string why;
    return expect(src, now, why) && now.h.header_hash == e.h.header_hash ? Rows::Same : Rows::Unread;
}

// Whether the open copy holds `e`'s rows: from the notes, or by comparing all of them once and writing that down.
// False as well when it cannot be told.
bool holds_rows(const TableSource& src, const Expect& e, const std::string& path, const Opened& o, Notes& notes,
                const TableCopyOptions& opt, TableCopy& out) {
    if (!same_shape(o.h, e) || o.size < o.h.copy_bytes) return false;
    const Note* known = notes.find(e, o.h.header_hash, o.time);
    if (known != nullptr && !known->same) return false;
    bool read = false;
    const bool alike = samples_match(src.path, e, o.fd.fd, opt.sample_pages, /*rows_only=*/true, read);
    if (!read || known != nullptr) return alike;
    // the comparison is made only where it can be written down, or every start would make it
    if (alike && !write_notes(path, notes)) return false;
    Rows r = Rows::Differ;
    if (alike) {
        r = compare_rows(src, e, o.fd.fd);
        if (r == Rows::Unread) return false;
        out.compared = true;
    }
    add_note(notes, Note{r == Rows::Same, e.h.header_hash, o.h.header_hash, o.time});
    return write_notes(path, notes) && r == Rows::Same;
}

// Makes `path` another name of the open copy at `other`. What was at `path` is set aside first and deleted last, so a
// start that stops in between, or another one doing the same the other way round, never leaves a model without a file
// that the next start finds.
// `freed`: nothing is left of it.
bool link_copy(const std::string& path, const std::string& other, const Opened& o, bool& freed) {
    freed = false;
    const std::string aside = temp_path(path);
    uint64_t size = 0;
    const bool had = pf::file_size(path, size);
    if (had && !pf::rename_replace(path, aside)) return false;   // in use, or a folder that cannot be written
    pf::FileId now;
    const bool linked = pf::hard_link(other, path);
    if (linked && pf::file_id(path, now) && now.same_file(o.id)) {
        freed = had && pf::remove_file(aside);
        return true;
    }
    if (linked) pf::remove_file(path);
    if (had) pf::rename_replace(aside, path);
    return false;
}

// Looks for the table in the copies there are: at `path` itself (a model file that only got a new write time, or a path
// two models name), then under the other models' names in its folder, and takes the first that holds the same rows.
// With `in_step` the model has a good copy of its own, which gives way when that frees its bytes. True when it found one.
bool share(const TableSource& src, const Expect& e, const std::string& path, bool in_step, const TableCopyOptions& opt,
           Notes& notes, TableCopy& out) {
    Opened own;
    const Copy own_state = open_copy(path, own);
    const bool own_id = own.fd.fd >= 0 && pf::file_id(own.fd.fd, own.id);
    if (in_step && (!own_id || own.id.links != 1)) return false;
    if (!in_step && own_state == Copy::Ok && holds_rows(src, e, path, own, notes, opt, out)) return true;
    std::string dir, name;
    split_path(path, dir, name);
    std::vector<pf::DirFile> files;
    if (!pf::list_files(dir, files)) return false;
    std::sort(files.begin(), files.end(), [](const pf::DirFile& a, const pf::DirFile& b) { return a.name < b.name; });
    const std::string ending = table_copy_path("");
    for (const pf::DirFile& f : files) {
        if (f.name == name || f.bytes < e.h.copy_bytes || f.name.size() <= ending.size() ||
            f.name.compare(f.name.size() - ending.size(), ending.size(), ending) != 0)
            continue;
        const std::string other = path.substr(0, path.size() - name.size()) + f.name;
        Opened o;
        if (open_copy(other, o) != Copy::Ok || !pf::file_id(o.fd.fd, o.id) || (own_id && o.id.same_file(own.id)) ||
            !holds_rows(src, e, path, o, notes, opt, out))
            continue;
        own.fd.close();
        bool freed = false;
        if (!link_copy(path, other, o, freed)) return false;   // no hard links here, or the model's own copy is in use
        out.linked_with = other;
        out.freed = freed && own_id && own.id.links == 1;
        return true;
    }
    return false;
}

}  // namespace

std::string table_copy_path(const std::string& model_path) { return model_path + ".ngram"; }
std::string table_copy_notes_path(const std::string& copy_path) { return copy_path + ".same"; }

bool prepare_table_copy(const TableSource& src, const std::string& path, const TableCopyOptions& opt, TableCopy& out,
                        std::string& why) {
    const double t0 = pf::now_us();
    out = TableCopy{};
    why.clear();
    Expect e;
    if (!expect(src, e, why)) return false;
    Notes notes = read_notes(path);
    bool exists = false, is_copy = false;
    std::string state;
    bool ok = check(src.path, e, path, notes, opt.sample_pages, exists, is_copy, out.shared, state);
    if (!ok && exists && !is_copy) {
        why = state + ", so it is not replaced";
        return false;
    }
    uint64_t size = 0;
    if (opt.make && (share(src, e, path, ok, opt, notes, out) || (ok && !pf::file_size(path, size))))
        ok = check(src.path, e, path, notes, opt.sample_pages, exists, is_copy, out.shared, state);
    if (!ok) {
        if (!opt.make) {
            why = state;
            return false;
        }
        bool placed = false;
        if (!make(src, e, path, opt, placed, why)) return false;
        // a copy another start put in place meanwhile is as good as this one
        if (!check(src.path, e, path, read_notes(path), opt.sample_pages, exists, is_copy, out.shared, state)) {
            why = placed ? state : "cannot put the n-gram table's copy in place of " + path + " (open elsewhere?): " + state;
            return false;
        }
        out.made = placed;
    }
    if (opt.make) {   // also when nothing was made or shared: a start stopped at its last step leaves a table under another name
        std::string dir, name;
        split_path(path, dir, name);
        std::vector<pf::DirFile> files;
        if (pf::list_files(dir, files)) remove_orphans(dir, name, files);
    }
    out.offset = e.h.rows_offset;
    out.bytes = e.h.copy_bytes;
    out.seconds = (pf::now_us() - t0) / 1e6;
    return true;
}

}  // namespace basalt::ngram
