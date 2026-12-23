// src/models/qwen4exp/kernels/ple_loan.cpp - see include/basalt/models/qwen4exp/kernels/ple_loan.hpp.
#include "basalt/models/qwen4exp/kernels/ple_loan.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/lent_memory.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <vector>

namespace basalt::kernels {
namespace {

constexpr uint64_t kPage = platform::DirectFile::alignment();
constexpr uint64_t kReadBytes = 8ull << 20;    // one read of the copy, and one upload; the next is read beside it
constexpr uint64_t kHalf = kReadBytes + 2 * kPage;

// The device's and the file's side of a loan.  The loan's thread fills, and drops what it gave back itself; the owner drops
// what it wants.
//
// What the thread asks of the driver, while the engine captures graphs, launches and waits (ngram::TableLoan says what it must
// not do; measured on the N1X, tests/models/qwen4exp/kernels/ple_loan_test.cpp holds it to it):
//   cudaMemGetInfo and NVML's figure, cuMemCreate, cuMemMap, cuMemSetAccess, cuMemUnmap, cuMemRelease, and a copy and the wait for
//   it on a stream of its own: each took under 6 ms beside 150 ms of work on another stream, and no capture failed beside them.
// Not on it: cudaDeviceSynchronize, which invalidates every open capture and waits for all work; cudaFreeHost, which waits for
// all work too and holds the engine's calls up meanwhile, and cudaHostAlloc, cudaStreamCreate and cudaStreamDestroy, which hold
// them up for milliseconds: the owner makes and ends the buffers and the streams.
struct Card {
    uint8_t* base = nullptr;
    uint64_t reserved = 0;
    uint64_t gran = 0;
    uint64_t piece = 0;
    int device = 0;
    std::string path;
    uint64_t rows_offset = 0;
    std::vector<unsigned long long> handles;   // one a piece
    uint8_t* buffer = nullptr;           // page-locked: what is read, and a page for `look`
    void* spot = nullptr;                // a page on the device for `look`
    cudaStream_t stream = nullptr;       // the thread's
    cudaStream_t look_stream = nullptr;
    // the filling thread's own
    platform::DirectFile file;
    bool told = false;
    ngram::TableLoan* loan = nullptr;

    ~Card() {
        if (buffer != nullptr) cudaFreeHost(buffer);
        if (spot != nullptr) cudaFree(spot);
        for (cudaStream_t s : {stream, look_stream})
            if (s != nullptr) cudaStreamDestroy(s);
        for (size_t i = 0; i < handles.size(); ++i)   // what the driver kept before
            if (handles[i] != 0) (void) drop(i * piece, std::min(piece, reserved - i * piece));
        if (base != nullptr) core::vmm::release_range(base, reserved);
    }
    uint64_t whole(uint64_t bytes) const { return (bytes + gran - 1) / gran * gran; }

    bool back(uint64_t off, uint64_t bytes) {
        if (handles[off / piece] != 0) return true;   // the driver kept it when it was to go
        const core::LentMemory::Own own;
        unsigned long long h = core::vmm::map(base + off, whole(bytes));
        handles[off / piece] = h;
        return h != 0;
    }
    bool drop(uint64_t off, uint64_t bytes) {
        unsigned long long& h = handles[off / piece];
        if (h == 0) return true;
        if (!core::vmm::unmap(base + off, whole(bytes), h)) {   // (it says why)
            log::warn("basalt ple", "%.0f MiB of GPU memory the n-gram table gave back stay in use: the driver did not take them. They are "
                      "used again when the table returns", (double) whole(bytes) / 1048576.0);
            return false;   // still mapped: `back` finds it
        }
        h = 0;
        return true;
    }
    bool fail(const std::string& what) {
        if (!told) log::warn("basalt ple", "the n-gram table was not read into free GPU memory (%s): its rows come from the SSD", what.c_str());
        told = true;
        return false;
    }
    bool fill(uint64_t off, uint64_t bytes) {
        std::string err;
        if (!file.is_open() && !file.open(path, err, 1)) return fail(err);
        cudaError_t e = cudaSuccess;
        bool read = true;
        for (uint64_t at = 0, i = 0; at < bytes && read && e == cudaSuccess; ++i) {
            const uint64_t n = std::min(kReadBytes, bytes - at);
            const uint64_t from = rows_offset + off + at, page = from / kPage * kPage;
            const uint64_t span = (from + n - page + kPage - 1) / kPage * kPage;
            uint8_t* const half = buffer + (i & 1) * kHalf;
            loan->let_prompts_read();
            read = file.read_all(page, half, span, err);
            // the upload before this one is the last that may still run: its half is read into next
            e = cudaStreamSynchronize(stream);
            if (read && e == cudaSuccess) e = cudaMemcpyAsync(base + off + at, half + (from - page), (size_t) n, cudaMemcpyHostToDevice, stream);
            at += n;
        }
        const cudaError_t end = cudaStreamSynchronize(stream);   // also after a failure: the piece's memory goes back then
        if (e == cudaSuccess) e = end;
        if (e != cudaSuccess) (void) cudaGetLastError();
        if (!read || e != cudaSuccess) return fail(read ? cudaGetErrorString(e) : err);
        return true;
    }
    // NVML counts what was taken with the next work that reaches the device, on whatever stream (measured: a wait without work, on
    // a stream or for 50 ms, changes nothing).
    void look() {
        if (cudaMemcpyAsync(spot, buffer + 2 * kHalf, (size_t) kPage, cudaMemcpyHostToDevice, look_stream) != cudaSuccess ||
            cudaStreamSynchronize(look_stream) != cudaSuccess)
            (void) cudaGetLastError();
    }
    uint64_t free_bytes() const {
        size_t f = 0, t = 0;
        if (core::gpu_mem_info_unlent(&f, &t) == cudaSuccess) return f;
        (void) cudaGetLastError();
        return 0;
    }
};

// The table's loan with its card, and the engine's way to it.
struct Loan : ngram::TableLoan {
    Loan(uint64_t n_rows, uint32_t row_bytes, const ngram::LoanOptions& o, std::shared_ptr<Card> c)
        : ngram::TableLoan(n_rows, row_bytes, o, ops(c, o)), card(std::move(c)) {
        card->loan = this;
        core::LentMemory::get().set_holder([](void* self, uint64_t bytes, core::LentAsk how) { static_cast<Loan*>(self)->want(bytes, how); }, this);
    }
    ~Loan() { core::LentMemory::get().clear_holder(this); }

    static ngram::LoanOps ops(const std::shared_ptr<Card>& c, const ngram::LoanOptions& o) {
        ngram::LoanOps p;
        p.enter = [c] { (void) cudaSetDevice(c->device); };
        p.back = [c](uint64_t off, uint64_t n) { return c->back(off, n); };
        p.fill = [c](uint64_t off, uint64_t n) { return c->fill(off, n); };
        p.drop = [c](uint64_t off, uint64_t n) { return c->drop(off, n); };
        p.free_bytes = [c] { return c->free_bytes(); };
        p.look = [c] { c->look(); };
        p.host_free = [] { return platform::free_commit(); };
        p.host_room = [keep = o.host_keep](uint64_t n, uint64_t soon) {
            return platform::free_commit() >= n + keep || (soon > n && platform::commit_ahead(soon, keep)) || platform::commit_ahead(n, keep);
        };
        p.settle = [] {
            const cudaError_t e = cudaDeviceSynchronize();
            if (e != cudaSuccess) log::error("basalt ple", "waiting for the device failed (%s): the n-gram table keeps its GPU memory", cudaGetErrorString(e));
            return e == cudaSuccess;
        };
        p.lent = [](int64_t d) { d >= 0 ? core::LentMemory::get().add((uint64_t) d) : core::LentMemory::get().sub((uint64_t) -d); };
        p.rest = [c] { c->file.close(); };
        return p;
    }
    std::shared_ptr<Card> card;
};

}  // namespace

bool ple_loan_open(PleTable& table, ngram::LoanOptions o, std::string& why) {
    PleDev d;
    if (table.mode() != PleIo::Direct || table.copy_path().empty() || !table.reads_bypass_cache()) {
        why = "the table is not read from a copy of its own";
        return false;
    }
    if (!ple_dev_packed(table, d)) { why = std::string("the card does not decode ") + table.format() + " rows from their bytes"; return false; }
    auto c = std::make_shared<Card>();
    c->gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    if (c->gran == 0) { why = "the device has no virtual memory management"; return false; }
    if (cudaGetDevice(&c->device) != cudaSuccess) { (void) cudaGetLastError(); why = "no current device"; return false; }
    o.piece = c->piece = c->whole(o.piece);
    c->path = table.copy_path();
    c->rows_offset = table.copy_offset();
    c->reserved = c->whole(table.table_bytes());
    c->handles.assign((size_t) ((table.table_bytes() + c->piece - 1) / c->piece), 0);
    if (cudaHostAlloc((void**) &c->buffer, 2 * kHalf + kPage, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&c->spot, (size_t) kPage) != cudaSuccess ||
        cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&c->look_stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        why = "no page-locked RAM or no stream to read the table with";
        return false;
    }
    c->base = core::vmm::reserve(c->reserved);
    if (c->base == nullptr) { why = "no address range for the table"; return false; }
    table.set_loan(std::make_unique<Loan>(table.rows(), table.row_bytes(), o, std::move(c)));
    return true;
}

bool ple_loan_dev(const PleTable& table, int device, PleDev& d) {
    const auto* loan = static_cast<const Loan*>(table.loan());
    if (loan == nullptr || (device >= 0 && loan->card->device != device) || !ple_dev_packed(table, d)) return false;
    d.rows = loan->card->base;
    d.n_rows = table.rows();
    d.device = loan->card->device;
    return true;
}

}  // namespace basalt::kernels
