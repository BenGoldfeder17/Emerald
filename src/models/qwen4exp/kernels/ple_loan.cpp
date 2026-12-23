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
constexpr uint64_t kReadBytes = 16ull << 20;   // one read of the copy, and one upload

// The device's and the file's side of a loan.  The loan's thread fills; whoever wants memory drops.
struct Card {
    uint8_t* base = nullptr;
    uint64_t reserved = 0;
    uint64_t gran = 0;
    uint64_t piece = 0;
    int device = 0;
    std::string path;
    uint64_t rows_offset = 0;
    std::vector<unsigned long long> handles;   // one a piece
    // the filling thread's own
    platform::DirectFile file;
    uint8_t* buffer = nullptr;
    cudaStream_t stream = nullptr;
    bool told = false;
    ngram::TableLoan* loan = nullptr;

    ~Card() {
        rest();
        if (stream != nullptr) cudaStreamDestroy(stream);
        if (base != nullptr) core::vmm::release_range(base, reserved);
    }
    uint64_t whole(uint64_t bytes) const { return (bytes + gran - 1) / gran * gran; }

    bool back(uint64_t off, uint64_t bytes) {
        const core::LentMemory::Own own;
        unsigned long long h = core::vmm::map(base + off, whole(bytes));
        handles[off / piece] = h;
        return h != 0;
    }
    void drop(uint64_t off, uint64_t bytes) {
        unsigned long long& h = handles[off / piece];
        if (h != 0) core::vmm::unmap(base + off, whole(bytes), h);
        h = 0;
    }
    // no more read buffers than while something is read: 16 MiB of page-locked RAM
    void rest() {
        if (buffer != nullptr) cudaFreeHost(buffer);
        buffer = nullptr;
        file.close();
    }
    bool fail(const std::string& what) {
        if (!told) log::warn("basalt ple", "the n-gram table was not read into free GPU memory (%s): its rows come from the SSD", what.c_str());
        told = true;
        return false;
    }
    bool fill(uint64_t off, uint64_t bytes) {
        std::string err;
        if (!file.is_open() && !file.open(path, err, 1)) return fail(err);
        if (buffer == nullptr && cudaHostAlloc((void**) &buffer, kReadBytes + 2 * kPage, cudaHostAllocDefault) != cudaSuccess) {
            buffer = nullptr;
            (void) cudaGetLastError();
            return fail("no page-locked RAM for the reads");
        }
        if (stream == nullptr && cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            stream = nullptr;
            (void) cudaGetLastError();
            return fail("no stream");
        }
        for (uint64_t at = 0; at < bytes;) {
            const uint64_t n = std::min(kReadBytes, bytes - at);
            const uint64_t from = rows_offset + off + at, page = from / kPage * kPage;
            const uint64_t span = (from + n - page + kPage - 1) / kPage * kPage;
            loan->let_prompts_read();
            if (!file.read_all(page, buffer, span, err)) return fail(err);
            cudaError_t e = cudaMemcpyAsync(base + off + at, buffer + (from - page), (size_t) n, cudaMemcpyHostToDevice, stream);
            if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
            if (e != cudaSuccess) {
                (void) cudaGetLastError();
                return fail(cudaGetErrorString(e));
            }
            at += n;
        }
        return true;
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
        p.drop = [c](uint64_t off, uint64_t n) { c->drop(off, n); };
        p.free_bytes = [c] { return c->free_bytes(); };
        p.host_free = [] { return platform::free_commit(); };
        p.host_room = [low = o.host_low](uint64_t n) { return platform::commit_ahead(n, 2 * low); };
        p.settle = [] { (void) cudaDeviceSynchronize(); };
        p.lent = [](int64_t d) { d >= 0 ? core::LentMemory::get().add((uint64_t) d) : core::LentMemory::get().sub((uint64_t) -d); };
        p.rest = [c] { c->rest(); };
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
