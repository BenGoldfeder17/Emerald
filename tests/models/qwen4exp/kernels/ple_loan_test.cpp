// ple_loan_test - the n-gram table in GPU memory nobody else wants (kernels/ple_loan.hpp), on a real device: the rows the card
// reads there and those the host brings give the host's bits, whatever part is there, stored rows and FP32 ones; the memory
// is counted as free and comes back when the driver's functions take some; nothing changes while pieces come and go under
// a reader; and the loan's own thread, which fills and gives back meanwhile, ends no graph capture.  A synthetic table of 160 MiB, no model; exit 77 without a CUDA device or with too little free memory.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/models/qwen4exp/kernels/ple_loan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace k = basalt::kernels;
using basalt::ngram::TableLoan;

constexpr uint32_t kIq4Nl = 20;   // ggml type id
constexpr int kHd = 128;
constexpr uint64_t kRowBytes = kHd / 32 * 18;
constexpr uint64_t kRows = (160ull << 20) / kRowBytes + 11;   // two pieces of 64 MiB and one of 32
int failures = 0;

void diag_gpu_state(const TableLoan* loan, const char* where) {
    size_t raw_free = 0, raw_total = 0, lent_free = 0, lent_total = 0, unlent_free = 0, unlent_total = 0;
    const cudaError_t raw_err = cudaMemGetInfo(&raw_free, &raw_total);
    (void) basalt::core::gpu_mem_info(&lent_free, &lent_total);
    (void) basalt::core::gpu_mem_info_unlent(&unlent_free, &unlent_total);
    std::printf("DIAG [%s] cudaMemGetInfo(%s): free=%.1f MiB / total=%.1f MiB; unlent=%.1f MiB; lent=%.1f MiB",
                where, cudaGetErrorString(raw_err), (double) raw_free / 1048576.0, (double) raw_total / 1048576.0,
                (double) unlent_free / 1048576.0, (double) lent_free / 1048576.0);
    if (loan != nullptr)
        std::printf("; loan held=%.1f MiB first_row=%u full=%d margin=%.1f MiB",
                    (double) loan->held_bytes() / 1048576.0, loan->first_row(), loan->full() ? 1 : 0,
                    (double) loan->margin() / 1048576.0);
    std::printf("\n");
    std::fflush(stdout);
}

void check(const std::string& what, bool ok, const TableLoan* loan = nullptr) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) {
        diag_gpu_state(loan, what.c_str());
        ++failures;
    }
}

template <typename T>
void put(std::vector<uint8_t>& b, T v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
}

bool write_gguf(const std::string& path) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);             // tensors
    put<uint64_t>(b, 0);             // metadata
    const std::string name = "per_layer_token_embd.weight";
    put<uint64_t>(b, name.size());
    b.insert(b.end(), name.begin(), name.end());
    put<uint32_t>(b, 2);
    put<uint64_t>(b, (uint64_t) kHd);
    put<uint64_t>(b, kRows);
    put<uint32_t>(b, kIq4Nl);
    put<uint64_t>(b, 0);
    b.resize((b.size() + 31) / 32 * 32);
    const size_t head = b.size();
    b.resize(head + kRows * kRowBytes);
    std::mt19937_64 rng(7);
    for (size_t i = head; i < b.size(); i += 8) {
        const uint64_t v = rng();
        std::memcpy(b.data() + i, &v, std::min<size_t>(8, b.size() - i));
    }
    for (size_t i = head; i < b.size(); i += 18)   // finite scales
        if ((b[i + 1] & 0x7c) == 0x7c) b[i + 1] ^= 0x40;
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return out.good();
}

// Windows of rows as the decode and the prompt path read them: looked up, the missing ones gathered, the rest left to the card.
struct Reader {
    k::PleTable& table;
    k::PleDev d;
    size_t tokens, n;
    uint8_t* host = nullptr;
    void* host_dev = nullptr;
    uint32_t* sel = nullptr;
    void* sel_dev = nullptr;
    float* out = nullptr;
    cudaStream_t stream = nullptr;
    std::vector<float> want, got;
    std::vector<uint32_t> rows, left;
    std::mt19937 rng{3};
    bool ok = false;

    Reader(k::PleTable& t, size_t tok) : table(t), tokens(tok), n(tok * k::PLE_N_HEADS), want(n * kHd), got(n * kHd), rows(n), left(n) {
        ok = k::ple_loan_dev(t, 0, d) && cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
             cudaHostAlloc((void**) &host, n * kHd * 4, cudaHostAllocMapped) == cudaSuccess &&
             cudaHostGetDevicePointer(&host_dev, host, 0) == cudaSuccess &&
             cudaHostAlloc((void**) &sel, k::ple_dev_select_words(n) * 4, cudaHostAllocMapped) == cudaSuccess &&
             cudaHostGetDevicePointer(&sel_dev, sel, 0) == cudaSuccess && cudaMalloc((void**) &out, n * kHd * 4) == cudaSuccess;
    }
    ~Reader() {
        if (stream) cudaStreamDestroy(stream);
        if (host) cudaFreeHost(host);
        if (sel) cudaFreeHost(sel);
        if (out) cudaFree(out);
    }
    // the rows are the host's bits; `card` returns how many of them the card had
    bool window(bool packed, size_t& card) {
        std::string err;
        for (uint32_t& r : rows) r = (uint32_t) (rng() % kRows);
        if (!table.gather_rows(rows.data(), tokens, want.data(), err)) return false;
        auto hold = table.loan()->reading();   // until the kernel has read the rows
        {
            sel[0] = table.loan()->first_row();
            std::copy(rows.begin(), rows.end(), sel + 1);
            const size_t below = TableLoan::below(rows.data(), n, sel[0], left.data());
            card = n - below;
            if (below > 0 && !(packed ? table.gather_packed(left.data(), tokens, host, err)
                                      : table.gather_rows(left.data(), tokens, reinterpret_cast<float*>(host), err))) return false;
            k::ple_dev_select_rows(d, static_cast<const uint32_t*>(sel_dev), host_dev, packed, n, out, stream);
            hold.launched();
        }
        return cudaStreamSynchronize(stream) == cudaSuccess &&
               cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
               std::memcmp(want.data(), got.data(), got.size() * 4) == 0;
    }
};

uint64_t free_now(bool lent) {
    size_t f = 0, t = 0;
    (void) cudaDeviceSynchronize();
    (void) (lent ? basalt::core::gpu_mem_info(&f, &t) : basalt::core::gpu_mem_info_unlent(&f, &t));
    return f;
}

// A slot's first windows as the engine makes them: memory taken and announced, then graphs captured, while the loan's thread
// fills, looks at the free memory and gives pieces back.  Any wait for the whole device from that thread ends a capture.
void captures_beside_its_thread(k::PleTable& table, Reader& reader) {
    TableLoan& loan = *table.loan();
    uint8_t* scratch = nullptr;
    cudaStream_t cs = nullptr;
    if (cudaMalloc((void**) &scratch, 1 << 20) != cudaSuccess || cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess) {
        check("buffers for the captures", false);
        return;
    }
    loan.start();
    int captures = 0, failed = 0, wrong = 0, times_full = 0, times_given = 0;
    std::string why;
    void* foreign = nullptr;
    size_t card = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    double take_at = 0.3, freed_at = -10, full_at = -1;
    while (seconds() < 14.0) {
        if (seconds() > take_at) {
            loan.want(1 << 20, basalt::core::LentAsk::Take);
            take_at += 0.7;
        }
        for (int i = 0; i < 12; ++i) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t x = nullptr;
            cudaError_t e = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
            for (int n = 0; e == cudaSuccess && n < 200; ++n) e = cudaMemsetAsync(scratch + n * 4096, n, 4096, cs);
            const cudaError_t end = cudaStreamEndCapture(cs, &g);
            if (e == cudaSuccess) e = end;
            if (e == cudaSuccess) e = cudaGraphInstantiate(&x, g, 0);
            if (g) cudaGraphDestroy(g);
            if (x) cudaGraphExecDestroy(x);
            ++captures;
            if (e != cudaSuccess) {
                ++failed;
                why = cudaGetErrorString(e);
                (void) cudaGetLastError();
            }
        }
        // (what went back returns after three seconds without a reader)
        if (seconds() - freed_at > 4.0 && !reader.window(captures % 24 == 0, card)) ++wrong;
        // another program takes memory a second after the table is there, and gives it back when pieces have gone
        if (loan.full() && full_at < 0) {
            ++times_full;
            full_at = seconds();
        }
        if (full_at > 0 && foreign == nullptr && seconds() - full_at > 1.0) {
            if (cudaMalloc(&foreign, 700ull << 20) != cudaSuccess) foreign = nullptr;
            else (void) cudaMemset(foreign, 0, 700ull << 20);
        } else if (foreign != nullptr && loan.held_bytes() < table.table_bytes()) {
            ++times_given;
            (void) cudaFree(foreign);
            foreign = nullptr;
            full_at = -1;
            freed_at = seconds();
        }
    }
    if (foreign != nullptr) (void) cudaFree(foreign);
    loan.stop();
    std::printf("INFO %d captures, %d failed (%s); the table was there %d times and gave way %d times\n", captures, failed, why.c_str(), times_full,
                times_given);
    check("no capture is ended by the loan's thread", failed == 0 && captures > 200, &loan);
    check("the rows are the host's bits meanwhile", wrong == 0, &loan);
    check("it filled and gave back beside them", times_full >= 2 && times_given >= 1, &loan);
    cudaStreamDestroy(cs);
    (void) cudaFree(scratch);

    // nobody reads for `idle_s`: the thread gives everything back, and the next reader brings it back
    const auto within = [&](double s, auto&& ok) {
        const auto from = std::chrono::steady_clock::now();
        while (!ok() && std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count() < s) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return ok();
    };
    loan.start();
    check("the table returns", within(10, [&] { return loan.full(); }) && reader.window(true, card) && card == reader.n, &loan);
    check("a table nobody reads goes back", within(12, [&] { return loan.held_bytes() == 0; }), &loan);
    check("the rows come from the SSD then too", reader.window(true, card) && card == 0, &loan);
    check("and it is there again after the next reader", within(5, [&] { return loan.full(); }) && reader.window(true, card) && card == reader.n, &loan);
    loan.stop();
}

void run(const std::string& path) {
    k::PleTable table;
    std::string err, note;
    if (!table.open(path, err, k::PleIoOptions{}) || !table.read_from_copy(path + ".ngram", note, err)) { check("open: " + err, false); return; }
    std::string why;
    basalt::ngram::LoanOptions o;
    o.slack = 64ull << 20;
    o.calm_s = 0;
    // Room for the table and 256 MiB more: Windows' desktop and other programs take and free up to 130 MiB at once while this runs.
    o.keep = free_now(false) - (160ull << 20) - 2 * o.slack - (256ull << 20);
    o.least = o.keep;
    o.host_keep = 1ull << 30;   // (what else runs on this machine is not the test's matter)
    o.host_low = 512ull << 20;
    o.others_calm_s = 0.3;
    o.others_room = 256ull << 20;
    o.own_s = 0.2;
    o.take_s = 0;
    o.idle_s = 6;
    if (!k::ple_loan_open(table, o, why)) {
        if (table.copy_path().empty() || !table.reads_bypass_cache() || !basalt::core::vmm::supported()) std::printf("SKIP: %s (%s)\n", why.c_str(), note.c_str());
        else check("a loan: " + why, false);
        return;
    }
    Reader small(table, 7), large(table, 5000);   // 80,000 rows: more than the grid's blocks
    check("buffers", small.ok && large.ok);
    if (failures) return;
    size_t card = 0;
    for (int piece = 0; piece <= 3; ++piece) {
        for (const bool packed : {true, false}) {
            const std::string what = std::to_string(piece) + " of 3 pieces on the card, " + (packed ? "stored" : "FP32") + " host rows: the host's bits";
            const bool a = small.window(packed, card), b = large.window(packed, card);
            check(what, a && b && (piece == 0 ? card == 0 : piece == 3 ? card == large.n : card > 0 && card < large.n));
        }
        if (piece < 3) check("a piece is filled", table.loan()->fill_next(), table.loan());
    }

    // Filled, the table counts as free: as much is free then as before. Others may take or free some in between, so a difference is
    // measured again with the table given back and filled anew. A wrong count differs every time.
    bool counts = false;
    for (int turn = 0; turn < 20 && !counts; ++turn) {
        table.loan()->want(160ull << 20, basalt::core::LentAsk::Refused);
        const uint64_t held = table.loan()->held_bytes(), before = free_now(true);
        while (table.loan()->fill_next()) {}
        const uint64_t with = free_now(true), without = free_now(false);
        counts = held == 0 && table.loan()->full() && with + (48ull << 20) > before && before + (48ull << 20) > with && without + (100ull << 20) < with;
        if (!counts) std::printf("INFO free before %.1f MiB, with the table %.1f, without its part %.1f: measured again\n", (double) before / 1048576.0, (double) with / 1048576.0, (double) without / 1048576.0);
    }
    check("the memory it holds counts as free", counts, table.loan());

    // someone else takes memory through the driver's functions
    const uint64_t take = 1ull << 30;
    uint8_t* va = basalt::core::vmm::reserve(take);
    const unsigned long long h = va != nullptr ? basalt::core::vmm::map(va, take) : 0;
    check("a large take succeeds and the table goes", h != 0 && table.loan()->held_bytes() == 0);
    if (h) (void) cudaMemset(va, 0, take);   // as every taker does; memory no work has touched still reads as free here
    check("nothing comes back beside it", !table.loan()->fill_next());
    check("the rows come from the SSD then", large.window(true, card) && card == 0);
    if (h) basalt::core::vmm::unmap(va, take, h);
    if (va) basalt::core::vmm::release_range(va, take);
    check("back again when the memory is free", table.loan()->fill_next() && large.window(true, card) && card > 0);

    // pieces come and go under a reader
    std::atomic<bool> stop{false};
    std::atomic<int> gone{0}, came{0};
    std::thread mover([&] {   // (this loan was not started, so it takes every thread for its owner)
        (void) cudaSetDevice(0);
        std::mt19937 rng(5);
        while (!stop) {
            if (rng() % 3 == 0) {
                table.loan()->want(1, basalt::core::LentAsk::Refused);
                ++gone;
            } else if (table.loan()->fill_next()) ++came;
        }
    });
    int windows = 0, bad = 0, mixed = 0;
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(4)) {
        if (!small.window(windows % 2 == 0, card)) ++bad;
        mixed += card > 0 && card < small.n ? 1 : 0;
        ++windows;
    }
    stop = true;
    mover.join();
    std::printf("INFO %d windows, %d with rows from both sides, %d pieces came, %d takes\n", windows, mixed, came.load(), gone.load());
    check("pieces come and go under a reader: the host's bits", bad == 0 && windows > 20 && mixed > 0 && gone > 3 && came > 3);

    // a loan of its own for what follows, as the engine starts one. Its room is larger than the first one's: other programs and
    // the captures themselves take memory while it runs, and with 64 MiB the table did not always return.
    const uint64_t rest = free_now(false) + table.loan()->held_bytes();
    table.set_loan(nullptr);
    const uint64_t need_room = (160ull << 20) + 2 * o.slack + (256ull << 20);
    o.keep = rest > need_room ? rest - need_room : 0;
    o.least = o.keep > (256ull << 20) ? o.keep - (256ull << 20) : 0;
    o.take_s = 0.05;
    std::printf("INFO second loan budget: rest=%.1f MiB, keep=%.1f MiB, least=%.1f MiB\n",
                (double) rest / 1048576.0, (double) o.keep / 1048576.0, (double) o.least / 1048576.0);
    if (!k::ple_loan_open(table, o, why)) { check("a second loan: " + why, false); return; }
    Reader again(table, 7);
    if (again.ok) captures_beside_its_thread(table, again);
    else check("buffers of the second reader", false);
}
}  // namespace

int main() {
    int ndev = 0;
    size_t free_b = 0, total_b = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0 || cudaSetDevice(0) != cudaSuccess ||
        basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess || free_b < (size_t{2} << 30)) {
        std::printf("SKIP: no CUDA device with 2 GiB free\n");
        return 77;
    }
    const std::string path = (std::filesystem::temp_directory_path() / "ple_loan_test.gguf").string();
    if (!write_gguf(path)) check("write " + path, false);
    else run(path);
    std::error_code ec;
    for (const char* tail : {"", ".ngram", ".ngram.same"}) std::filesystem::remove(path + tail, ec);
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
