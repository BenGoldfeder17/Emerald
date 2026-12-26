// tests/core/elastic_share_refused_test.cpp - core::ElasticArray where the driver refuses what sharing pages needs: both
// arrays stay as they were, nothing is shared from then on, and the cells can be backed and copied instead. Where it gives
// a page its memory only with its access, and has none, the array is out of memory and goes on. The driver is
// a fake (pages in host memory, mapped at made-up addresses, with an access each): no GPU.
#include "basalt/core/device.hpp"
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {
constexpr uint64_t kGran = 4096;

struct Mapping {   // one granule of a mapping
    unsigned long long handle = 0;
    uint64_t off = 0;   // in the handle's bytes
    int access = 0;   // 0 none yet, 1 read-only, 2 read and write
};
struct Driver {
    std::map<unsigned long long, std::vector<uint8_t>> pages;   // physical, by handle
    std::map<uint64_t, Mapping> mapped;                         // by the granule's address
    std::map<unsigned long long, int> refs;                     // the handle's own reference and its mappings
    unsigned long long next = 1;
    uint64_t va = 1ull << 40;
    // what is refused
    bool no_read_only = false, no_second_mapping = false, no_memory = false;
    int refuse_access_at = 0;   // the n-th set_access from now, once
    bool access_memory = false;   // that refusal is for lack of memory: the driver gives a page its memory only with its access
    int keep_mapped = 0;          // this many unmaps from now are refused
    int accesses = 0;

    void drop(unsigned long long h) {
        if (--refs[h] == 0) refs.erase(h), pages.erase(h);
    }
    // the bytes behind [p, p + n), `write` as a kernel would: null where the access would fault
    bool each(const void* p, size_t n, bool write, uint8_t* host, bool to_host) {
        for (size_t at = 0; at < n;) {
            const uint64_t a = (uint64_t) (uintptr_t) p + at, base = a / kGran * kGran;
            const auto it = mapped.find(base);
            if (it == mapped.end() || it->second.access < (write ? 2 : 1)) return false;
            const size_t off = (size_t) (a - base), len = std::min<size_t>(n - at, (size_t) kGran - off);
            uint8_t* const page = pages[it->second.handle].data() + it->second.off + off;
            if (to_host) std::memcpy(host + at, page, len);
            else std::memcpy(page, host + at, len);
            at += len;
        }
        return true;
    }
};
Driver g;
}  // namespace

namespace basalt::core {
bool device_memory(int, uint64_t& free_bytes, uint64_t& total_bytes, std::string&) {
    free_bytes = total_bytes = 1ull << 40;
    return true;
}
namespace vmm {
bool supported() { return true; }
uint64_t granularity() { return kGran; }
uint64_t host_granularity() { return 0; }
uint8_t* reserve(uint64_t bytes, uint64_t) {
    uint8_t* const p = (uint8_t*) (uintptr_t) g.va;
    g.va += bytes + 16 * kGran;
    return p;
}
bool release_range(uint8_t*, uint64_t) { return true; }
unsigned long long map_host(uint8_t*, uint64_t, bool*) { return 0; }
unsigned long long create(uint64_t bytes, bool* oom) {
    if (oom) *oom = g.no_memory;
    if (g.no_memory) return 0;
    g.pages[g.next].assign((size_t) bytes, 0xee);
    g.refs[g.next] = 1;
    return g.next++;
}
bool release(unsigned long long h) {
    g.drop(h);
    return true;
}
bool map_only(uint8_t* va, uint64_t bytes, unsigned long long h) {
    if (g.no_second_mapping && g.refs[h] > 1) return false;
    const uint64_t at = (uint64_t) (uintptr_t) va;
    if (bytes == 0 || bytes % kGran != 0 || g.pages.count(h) == 0 || g.pages[h].size() != bytes) return false;
    for (uint64_t o = 0; o < bytes; o += kGran)
        if (g.mapped.count(at + o)) return false;
    for (uint64_t o = 0; o < bytes; o += kGran) g.mapped[at + o] = {h, o, 0};
    ++g.refs[h];
    return true;
}
bool unmap_only(uint8_t* va, uint64_t bytes) {
    if (g.keep_mapped > 0) {
        --g.keep_mapped;
        return false;
    }
    const uint64_t at = (uint64_t) (uintptr_t) va;
    const auto it = g.mapped.find(at);
    if (it == g.mapped.end() || it->second.off != 0 || g.pages[it->second.handle].size() != bytes) return false;
    const unsigned long long h = it->second.handle;
    for (uint64_t o = 0; o < bytes; o += kGran) g.mapped.erase(at + o);
    g.drop(h);
    return true;
}
bool set_access(uint8_t* va, uint64_t bytes, bool read_only, bool* out_of_memory) {
    if (out_of_memory) *out_of_memory = false;
    ++g.accesses;
    const uint64_t from = (uint64_t) (uintptr_t) va;
    if (g.refuse_access_at > 0 && --g.refuse_access_at == 0) {   // it reached the first page before it failed
        g.mapped[from].access = read_only ? 1 : 2;
        if (out_of_memory) *out_of_memory = g.access_memory;
        return false;
    }
    if (g.no_read_only && read_only) return false;
    for (uint64_t a = from; a < from + bytes; a += kGran)
        if (!g.mapped.count(a)) return false;
    for (uint64_t a = from; a < from + bytes; a += kGran) g.mapped[a].access = read_only ? 1 : 2;
    return true;
}
}  // namespace vmm
}  // namespace basalt::core

// the few runtime calls elastic_array.cpp makes, over the fake pages
extern "C" {
cudaError_t CUDARTAPI cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t CUDARTAPI cudaSetDevice(int) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaGetLastError(void) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaMalloc(void**, size_t) { return cudaErrorMemoryAllocation; }
cudaError_t CUDARTAPI cudaFree(void*) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaDeviceSynchronize(void) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaMemset(void* p, int value, size_t n) {
    std::vector<uint8_t> v(n, (uint8_t) value);
    return g.each(p, n, true, v.data(), false) ? cudaSuccess : cudaErrorInvalidValue;
}
cudaError_t CUDARTAPI cudaMemsetAsync(void* p, int value, size_t n, cudaStream_t) { return cudaMemset(p, value, n); }
cudaError_t CUDARTAPI cudaMemcpy(void* dst, const void* src, size_t n, enum cudaMemcpyKind kind) {
    std::vector<uint8_t> v(n);
    bool ok = true;
    if (kind == cudaMemcpyHostToDevice) std::memcpy(v.data(), src, n);
    else ok = g.each(src, n, false, v.data(), true);
    if (ok && kind == cudaMemcpyDeviceToHost) std::memcpy(dst, v.data(), n);
    else if (ok) ok = g.each(dst, n, true, v.data(), false);
    return ok ? cudaSuccess : cudaErrorInvalidValue;
}
cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, size_t n, enum cudaMemcpyKind kind, cudaStream_t) {
    return cudaMemcpy(dst, src, n, kind);
}
}

namespace {
using basalt::core::ElasticArray;
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}
std::vector<uint8_t> text(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = (uint8_t) (i * 131u + i / 997u + seed);
    return v;
}
bool write(const ElasticArray& a, const std::vector<uint8_t>& v) {
    return cudaMemcpy(a.data(), v.data(), v.size(), cudaMemcpyHostToDevice) == cudaSuccess;
}
bool holds(const ElasticArray& a, const std::vector<uint8_t>& v) {
    std::vector<uint8_t> h(v.size());
    return cudaMemcpy(h.data(), a.data(), h.size(), cudaMemcpyDeviceToHost) == cudaSuccess && h == v;
}

// Two conversations of 6 and `old_pages` pages; the share of 4 goes through `refuse`, set just before it. Then: the source
// reads and writes as before, the destination holds what it held, and a copy of the source's start into it works.
void refused_share(const char* name, uint64_t old_pages, void (*refuse)()) {
    ElasticArray::allow_sharing(true);
    g = Driver{};
    std::string err;
    {
        ElasticArray src, dst;
        const std::vector<uint8_t> a = text(6 * kGran, 3), old = text((size_t) (old_pages * kGran), 90);
        check(src.open(8 * kGran, err, 1, true) && dst.open(8 * kGran, err, 1, true) && src.ensure(6 * kGran, 0, err) &&
                  dst.ensure(old_pages * kGran, 0, err) && write(src, a) && write(dst, old), name);
        check(ElasticArray::sharing_works(), "the trial passes on a driver that shares");
        const size_t pages = g.pages.size();
        refuse();
        check(dst.share_prefix_from(src, 4 * kGran, err) == 0 && err.empty(), "a refused share shares nothing and is no error");
        g.no_read_only = g.no_second_mapping = false;
        g.refuse_access_at = 0;
        check(!ElasticArray::sharing_works(), "sharing is off afterwards");
        check(src.usable() && src.backed() == 6 * kGran && src.read_only_end() == 0 && src.shared_bytes() == 0 && holds(src, a) &&
                  write(src, a), "the source reads and writes as before");
        check(dst.usable() && dst.backed() == old_pages * kGran && dst.read_only_end() == 0 && holds(dst, old) && write(dst, old),
              "the destination is as it was");
        check(g.pages.size() == pages, "no page is lost or left over");
        const int accesses = g.accesses;
        check(dst.share_prefix_from(src, 4 * kGran, err) == 0 && err.empty() && g.accesses == accesses, "the driver is not asked again");
        const std::vector<uint8_t> start(a.begin(), a.begin() + (ptrdiff_t) (4 * kGran));
        check(dst.ensure(4 * kGran, 0, err) && write(dst, start) && holds(dst, start) && holds(src, a), "the cells are copied instead");
    }
    if (fails) std::printf("(in: %s)\n", name);
    check(g.pages.empty() && g.mapped.empty(), "everything is given back");
}

// A driver that makes and maps a page on a full card and answers "out of memory" only when the page gets its access.
void access_without_memory() {
    std::string err;
    for (const bool shareable : {false, true}) {   // a grow: one mapping, or a page at a time
        ElasticArray::allow_sharing(true);
        g = Driver{};
        ElasticArray a;
        const std::vector<uint8_t> v = text(2 * kGran, 11);
        check(a.open(8 * kGran, err, 1, shareable) && a.ensure(2 * kGran, 0, err) && write(a, v), "an array of two pages");
        const size_t pages = g.pages.size();
        g.refuse_access_at = 1, g.access_memory = true;
        check(!a.ensure(5 * kGran, 0, err) && a.out_of_memory(), "a grow whose access finds no memory is out of memory");
        check(a.usable() && a.backed() == 2 * kGran && holds(a, v) && write(a, v), "the array holds its cells and is usable");
        check(g.pages.size() == pages && g.mapped.size() == 2, "the new pages went back");
        check(a.ensure(5 * kGran, 0, err) && !a.out_of_memory() && a.backed() == 5 * kGran && holds(a, v) && write(a, text(5 * kGran, 1)),
              "the same grow works once there is memory");
        g.refuse_access_at = 1, g.access_memory = false;
        check(!a.ensure(6 * kGran, 0, err) && !a.out_of_memory() && !a.usable() && a.backed() == 0,
              "an access refused for another reason leaves the array unusable, as before");
    }
    {   // a grow whose pages cannot be taken back either: nothing is certain any more, whatever the reason was
        ElasticArray::allow_sharing(true);
        g = Driver{};
        ElasticArray a;
        check(a.open(8 * kGran, err, 1) && a.ensure(kGran, 0, err), "an array of one page");
        g.refuse_access_at = 1, g.access_memory = true, g.keep_mapped = 1;
        check(!a.ensure(3 * kGran, 0, err) && !a.out_of_memory() && !a.usable(), "a page that stays mapped makes the array unusable");
    }
    {   // the copy of a shared page: it stays shared, and a later try makes it
        ElasticArray::allow_sharing(true);
        g = Driver{};
        ElasticArray src, dst;
        const std::vector<uint8_t> v = text(3 * kGran, 40);
        check(src.open(4 * kGran, err, 1, true) && dst.open(4 * kGran, err, 1, true) && src.ensure(3 * kGran, 0, err) && write(src, v) &&
                  dst.share_prefix_from(src, 3 * kGran, err) == 3 * kGran, "two arrays that share three pages");
        const size_t pages = g.pages.size();
        g.refuse_access_at = 1, g.access_memory = true;
        check(!dst.privatize_from(kGran, 0, err) && dst.out_of_memory() && dst.usable(), "a copy whose access finds no memory is out of memory");
        check(dst.shared_bytes() == 3 * kGran && holds(dst, v) && holds(src, v) && g.pages.size() == pages, "every page is still shared");
        check(dst.privatize_from(kGran, 0, err) && dst.shared_bytes() == kGran && holds(dst, v), "the copies are made once there is memory");
        g.refuse_access_at = 1, g.access_memory = false;
        check(!dst.privatize_from(0, 0, err) && !dst.out_of_memory(), "a copy refused for another reason is not out of memory");
    }
    {   // the trial of sharing decides nothing on a card without memory for its page
        ElasticArray::allow_sharing(true);
        g = Driver{};
        g.refuse_access_at = 1, g.access_memory = true;
        ElasticArray a, b;
        check(a.open(4 * kGran, err, 1, true) && ElasticArray::sharing_works() && g.mapped.empty(), "a trial whose access finds no memory decides nothing");
        g.no_read_only = true;
        check(b.open(4 * kGran, err, 1, true) && !ElasticArray::sharing_works(), "and the next open tries again");
    }
}
}  // namespace

int main() {
    std::string err;
    for (const uint64_t old_pages : {uint64_t{0}, uint64_t{2}, uint64_t{5}}) {
        refused_share("a page is not mapped a second time", old_pages, [] { g.no_second_mapping = true; });
        refused_share("read-only is refused", old_pages, [] { g.no_read_only = true; });
        refused_share("the new array's access is refused half way", old_pages, [] { g.refuse_access_at = 1; });
        refused_share("the source's access is refused half way", old_pages, [] { g.refuse_access_at = 2; });
    }
    {   // the trial at the first shareable open finds the refusal before any conversation is touched
        for (const bool second : {false, true}) {
            ElasticArray::allow_sharing(true);
            g = Driver{};
            (second ? g.no_second_mapping : g.no_read_only) = true;
            ElasticArray a, b;
            check(a.open(8 * kGran, err, 1, true) && b.open(8 * kGran, err, 1, true) && !ElasticArray::sharing_works(),
                  "the trial turns sharing off");
            check(g.mapped.empty(), "the trial leaves nothing mapped");
        }
    }
    {   // no memory: the trial decides nothing, a grow is refused, and the arrays and the sharing go on
        ElasticArray::allow_sharing(true);
        g = Driver{};
        ElasticArray src, dst;
        g.no_memory = true;
        check(src.open(8 * kGran, err, 1, true) && ElasticArray::sharing_works(), "a trial without memory decides nothing");
        g.no_memory = false;
        const std::vector<uint8_t> a = text(4 * kGran, 7);
        check(dst.open(8 * kGran, err, 1, true) && src.ensure(4 * kGran, 0, err) && write(src, a), "arrays for the refused grow");
        g.no_memory = true;
        check(dst.share_prefix_from(src, 3 * kGran, err) == 3 * kGran && err.empty(), "a share takes no memory");
        check(!dst.ensure(5 * kGran, 0, err) && dst.out_of_memory() && dst.usable() && dst.backed() == 3 * kGran,
              "the refused grow leaves the shared start");
        check(!dst.privatize_from(kGran, 0, err) && dst.out_of_memory() && dst.usable(), "a page of its own is refused too");
        check(src.usable() && holds(src, a) && ElasticArray::sharing_works(), "the source holds its cells");
        dst.trim(0);
        check(dst.usable() && dst.backed() == 0 && src.privatize_from(0, 0, err) && src.read_only_end() == 0 && write(src, a),
              "once the new array lets go, the source writes again without memory");
        g.no_memory = false;
        check(dst.ensure(4 * kGran, 0, err) && write(dst, a) && holds(dst, a), "and the slot is filled when there is memory");
    }
    access_without_memory();
    ElasticArray::allow_sharing(true);
    std::printf(fails == 0 ? "elastic_share_refused_test: ok\n" : "elastic_share_refused_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
