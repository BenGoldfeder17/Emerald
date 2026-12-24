// src/ngram/table_copy.cpp - see include/basalt/ngram/table_copy.hpp.
#include "basalt/ngram/table_copy.hpp"

#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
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

// Whether `path` holds the copy `e` describes. `exists`: a file is there; `is_copy`: it starts with a copy's
// header, in step or not.
bool check(const std::string& model, const Expect& e, const std::string& path, uint32_t samples, bool& exists,
           bool& is_copy, std::string& why) {
    exists = is_copy = false;
    uint64_t size = 0;
    if (!pf::file_size(path, size)) {
        why = "there is no copy at " + path;
        return false;
    }
    exists = true;
    Fd fd(open_read(path));
    Buf page(kPage), other(kPage);
    if (fd.fd < 0 || page.p == nullptr || other.p == nullptr) {
        why = "cannot read " + path;
        return false;
    }
    Header h{};
    if (size < kPage || !pf::pread_all(fd.fd, page.p, kPage, 0) ||
        (std::memcpy(&h, page.p, sizeof h), std::memcmp(h.magic, kMagic, sizeof kMagic) != 0)) {
        why = path + " is not a copy of an n-gram table";
        return false;
    }
    is_copy = true;
    if (h.header_hash != header_hash(h)) {
        why = "the n-gram table's copy " + path + " is damaged";
        return false;
    }
    if (std::memcmp(&h, &e.h, sizeof h) != 0) {
        why = "the n-gram table's copy " + path + " is out of step with " + model;
        return false;
    }
    if (size < h.copy_bytes) {
        why = "the n-gram table's copy " + path + " is shorter than its table";
        return false;
    }
    Fd src(pf::open_fd_utf8(model));
    if (src.fd < 0) {
        why = "cannot read " + model;
        return false;
    }
    for (const uint64_t j : sample_pages(e.pages(), samples)) {
        const uint64_t at = e.first + j * kPage;
        const uint64_t valid = std::min<uint64_t>(kPage, e.h.source_bytes - at);
        if (!pf::pread_all(fd.fd, page.p, kPage, kPage + j * kPage) || !pf::pread_all(src.fd, other.p, valid, at)) {
            why = "cannot read " + path + " and " + model + " to compare them";
            return false;
        }
        bool same = std::memcmp(page.p, other.p, valid) == 0;
        for (uint64_t b = valid; same && b < kPage; ++b) same = page.p[b] == 0;
        if (!same) {
            why = "the n-gram table's copy " + path + " is out of step with " + model;
            return false;
        }
    }
    return true;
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

// What a start that stopped while it wrote a copy left: `<name>.<digits>.tmp`, other than this process's own.
void remove_orphans(const std::string& dir, const std::string& name, const std::vector<pf::DirFile>& files) {
    const std::string head = name + ".", mine = std::to_string((long long) pf::process_id());
    for (const auto& f : files) {
        if (f.name.size() <= head.size() + 4 || f.name.compare(0, head.size(), head) != 0 ||
            f.name.compare(f.name.size() - 4, 4, ".tmp") != 0)
            continue;
        const std::string id = f.name.substr(head.size(), f.name.size() - head.size() - 4);
        if (id.empty() || id == mine || id.find_first_not_of("0123456789") != std::string::npos) continue;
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
    const std::string tmp = path + "." + std::to_string((long long) pf::process_id()) + ".tmp";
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
    bool exists = false, is_copy = false;
    if (!check(src.path, e, tmp, opt.sample_pages, exists, is_copy, why)) {
        why = "the copy written does not read back: " + why;
        return false;
    }
    placed = pf::rename_replace(tmp, path);
    removed.keep = placed;
    return true;
}

}  // namespace

std::string table_copy_path(const std::string& model_path) { return model_path + ".ngram"; }

bool prepare_table_copy(const TableSource& src, const std::string& path, const TableCopyOptions& opt, TableCopy& out,
                        std::string& why) {
    const double t0 = pf::now_us();
    out = TableCopy{};
    why.clear();
    Expect e;
    if (!expect(src, e, why)) return false;
    bool exists = false, is_copy = false;
    std::string state;
    if (!check(src.path, e, path, opt.sample_pages, exists, is_copy, state)) {
        if (exists && !is_copy) {
            why = state + ", so it is not replaced";
            return false;
        }
        if (!opt.make) {
            why = state;
            return false;
        }
        bool placed = false;
        if (!make(src, e, path, opt, placed, why)) return false;
        // a copy another start put in place meanwhile is as good as this one
        if (!check(src.path, e, path, opt.sample_pages, exists, is_copy, state)) {
            why = placed ? state : "cannot put the n-gram table's copy in place of " + path + " (open elsewhere?): " + state;
            return false;
        }
        out.made = placed;
    }
    out.offset = e.h.rows_offset;
    out.bytes = e.h.copy_bytes;
    out.seconds = (pf::now_us() - t0) / 1e6;
    return true;
}

}  // namespace basalt::ngram
