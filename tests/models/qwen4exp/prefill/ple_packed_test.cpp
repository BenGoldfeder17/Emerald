// ple_packed_test - a prompt chunk's n-gram rows as the table stores them, decoded on the card
// (PleTable::gather_packed, ple_dev_decode_packed), against the host's decode (PleTable::gather_rows), bit for bit: IQ4_NL
// and Q8_0 rows of both widths, from the SSD and from RAM, below and above the launch grid's width.  Then the prompt path's
// own buffers: `init` page-locks what the longest chunk of a read needs, a longer chunk grows them once, and a shorter one
// leaves them.  `ple_packed_test time` prints what a chunk's rows cost each way instead.  Synthetic tables, no model; exit
// 77 without a CUDA device or with too little free memory.
#include "basalt/core/expert_source.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/ple_dev.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace k = basalt::kernels;
namespace cpu = basalt::kernels::cpu;
using basalt::prefill::Prefill;

constexpr uint32_t kIq4Nl = 20, kQ80 = 8;   // ggml type ids
constexpr uint32_t kRows = 4096;
int failures = 0;

void check(const std::string& what, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

template <typename T>
void put(std::vector<uint8_t>& b, T v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
}

// Random blocks of a finite f16 scale (subnormal ones and both signs included) and random codes.
bool write_gguf(const std::string& path, uint32_t type, int hd) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);             // tensors
    put<uint64_t>(b, 0);             // metadata
    const std::string name = "per_layer_token_embd.weight";
    put<uint64_t>(b, name.size());
    b.insert(b.end(), name.begin(), name.end());
    put<uint32_t>(b, 2);
    put<uint64_t>(b, (uint64_t) hd);
    put<uint64_t>(b, kRows);
    put<uint32_t>(b, type);
    put<uint64_t>(b, 0);             // offset within the data section
    b.resize((b.size() + 31) / 32 * 32);
    std::mt19937 rng(type * 1000 + (uint32_t) hd);
    const int block = type == kIq4Nl ? 16 : 32;
    for (uint64_t i = 0; i < (uint64_t) kRows * (uint64_t) (hd / 32); ++i) {
        uint16_t scale = (uint16_t) rng();
        if ((scale & 0x7c00) == 0x7c00) scale ^= 0x4000;   // no infinity and no NaN
        put<uint16_t>(b, scale);
        for (int j = 0; j < block; ++j) put<uint8_t>(b, (uint8_t) rng());
    }
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return out.good();
}

void compare(const std::string& path, uint32_t type, int hd, k::PleIo mode) {
    const std::string name = std::string(type == kIq4Nl ? "IQ4_NL" : "Q8_0") + " x " + std::to_string(hd) +
                             (mode == k::PleIo::Direct ? " from the SSD" : " from RAM");
    k::PleTable table;
    k::PleIoOptions io;
    io.mode = mode;
    std::string err;
    if (!table.open(path, err, io)) { check(name + ": open: " + err, false); return; }
    k::PleDev d;
    if (!k::ple_dev_packed(table, d)) { check(name + ": decodes on the card", false); return; }
    std::mt19937 rng(11);
    for (const int tokens : {1, 7, 300, 5000}) {   // 5000 tokens: 80,000 rows, more than the grid's 65,535 blocks
        const size_t n = (size_t) tokens * k::PLE_N_HEADS;
        std::vector<uint32_t> rows(n);
        for (uint32_t& r : rows) r = rng() % kRows;
        std::vector<float> want(n * (size_t) hd), got(n * (size_t) hd);
        uint8_t* host = nullptr;
        void* alias = nullptr;
        float* out = nullptr;
        bool ok = cudaHostAlloc(reinterpret_cast<void**>(&host), n * table.row_bytes(), cudaHostAllocMapped) == cudaSuccess &&
                  cudaHostGetDevicePointer(&alias, host, 0) == cudaSuccess &&
                  cudaMalloc(reinterpret_cast<void**>(&out), got.size() * sizeof(float)) == cudaSuccess;
        ok = ok && table.gather_rows(rows.data(), (size_t) tokens, want.data(), err) &&
             table.gather_packed(rows.data(), (size_t) tokens, host, err);
        if (ok) {
            k::ple_dev_decode_packed(d, static_cast<const uint8_t*>(alias), n, out, nullptr);
            ok = cudaMemcpy(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        check(name + ", " + std::to_string(tokens) + " tokens: the host's bits",
              ok && std::memcmp(want.data(), got.data(), got.size() * sizeof(float)) == 0);
        if (out) cudaFree(out);
        if (host) cudaFreeHost(host);
    }
}

// `ple_packed_test time`: what a chunk's rows cost the compute stream, each way, in ms (the best and the median of 20).
void timing(const std::string& path) {
    k::PleTable table;
    k::PleDev d;
    std::string err;
    if (!table.open(path, err, k::PleIoOptions{}) || !k::ple_dev_packed(table, d)) { check("open: " + err, false); return; }
    constexpr size_t kTokens = 16384, n = kTokens * k::PLE_N_HEADS;
    const size_t packed = n * table.row_bytes(), full = n * (size_t) table.head_dim() * sizeof(float);
    std::vector<uint32_t> rows(n);
    for (size_t i = 0; i < n; ++i) rows[i] = (uint32_t) (i * 7919u % kRows);
    uint8_t *host = nullptr, *dev = nullptr, *wide = nullptr;
    void* alias = nullptr;
    float* out = nullptr;
    cudaStream_t s = nullptr;
    if (cudaHostAlloc(reinterpret_cast<void**>(&host), packed, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void**>(&wide), full, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostGetDevicePointer(&alias, host, 0) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&dev), packed) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&out), full) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) { check("timing: memory", false); return; }
    const auto run = [&](const char* what, auto&& launch) {
        std::vector<double> ms;
        for (int i = 0; i < 20; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            launch();
            cudaStreamSynchronize(s);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        std::printf("TIME %-52s best %8.2f  median %8.2f ms\n", what, ms.front(), ms[ms.size() / 2]);
    };
    run("host: gather_rows (one thread, rows cached)", [&] { (void) table.gather_rows(rows.data(), kTokens, reinterpret_cast<float*>(wide), err); });
    run("host: gather_packed (one thread, rows cached)", [&] { (void) table.gather_packed(rows.data(), kTokens, host, err); });
    run("card: the decoded rows uploaded", [&] { cudaMemcpyAsync(out, wide, full, cudaMemcpyHostToDevice, s); });
    run("card: packed rows decoded from host memory", [&] { k::ple_dev_decode_packed(d, static_cast<const uint8_t*>(alias), n, out, s); });
    run("card: packed rows uploaded, then decoded", [&] {
        cudaMemcpyAsync(dev, host, packed, cudaMemcpyHostToDevice, s);
        k::ple_dev_decode_packed(d, dev, n, out, s);
    });
    cudaStreamDestroy(s);
    cudaFree(out);
    cudaFree(dev);
    cudaFreeHost(wide);
    cudaFreeHost(host);
}

class NoSource final : public basalt::core::ExpertSource {
public:
    const uint8_t* blob(int64_t, int64_t) override { return nullptr; }
    bool pinned(int64_t, int64_t) const override { return false; }
};

// The prompt path over a table on the SSD, stopped before its first layer: only its host buffers are looked at.
void buffers(const std::string& path) {
    basalt::core::ModelGeometry g;
    std::string err;
    cpu::NativeFmt f;
    std::ostringstream lay;
    if (!cpu::native_fmt(40, 40, 2560, 640, f, err)) { check("expert format: " + err, false); return; }
    lay << "# experts v6: ple-packed-test\n";
    for (int64_t l = 0; l < g.n_layers; ++l)
        lay << l << " 40 40 " << (uint64_t) l * f.bytes * 512 << " " << f.bytes << "\n";
    if (!cpu::expert_layout_load_text(lay.str(), g.n_layers, 512, err, 2560, 640)) { check("expert layout: " + err, false); return; }

    k::PleTable table;
    if (!table.open(path, err, k::PleIoOptions{})) { check("open: " + err, false); return; }
    basalt::core::SessionState ss;
    basalt::core::QsaState qs;
    qs.max_cells = 2048;
    qs.kv_int8 = true;
    qs.n_pages = 128;
    ss.qsa_states = &qs;
    // a wired n-gram block (PleRun::ready); the run stops before anything reads these
    float some[4] = {};
    int32_t ids[2] = {-1, -1};
    ss.ple.table = &table;
    ss.ple.hist = ss.ple.emb_dev = ss.ple.emb_host = ss.ple.scratch = some;
    ss.ple.token = ss.ple.prev = ids;
    ss.ple.w.key_codes = reinterpret_cast<const uint8_t*>(some);
    ss.ple.w.key_scales = ss.ple.w.norm_key = ss.ple.w.norm_query = ss.ple.w.norm_conv = some;
    ss.ple.w.value_bf16 = ss.ple.w.conv1d_f16 = reinterpret_cast<const uint16_t*>(some);

    constexpr int64_t kChunk = 1024, kRead = 256;
    const uint64_t token = 2ull * k::PLE_N_HEADS * table.row_bytes();   // in both buffers
    const uint64_t need = Prefill::bytes_needed(g, ss, kChunk);
    void* borrow = nullptr;
    cudaStream_t cs = nullptr;
    NoSource src;
    basalt::core::WeightTable wt;
    if (cudaMalloc(&borrow, (size_t) need) != cudaSuccess || cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        std::printf("SKIP the prompt path's buffers: %llu MiB of device memory\n", (unsigned long long) (need >> 20));
    } else {
        Prefill pf;
        pf.set_read_rows(kRead);
        const bool made = pf.init(wt, g, ss, &src, nullptr, nullptr, kChunk, cs, err, borrow, need);
        check("init" + (made ? std::string() : ": " + err), made);
        if (made) {
            check("init locks the packed rows of the longest read", pf.ple_host_bytes() == kRead * token);
            pf.should_stop = [] { return true; };
            const std::vector<int64_t> tokens((size_t) 2 * kChunk, 1);
            const auto after = [&](int64_t n) {
                err.clear();
                const bool stopped = !pf.run(tokens.data(), n, 0, err) && err == "cancelled";
                return stopped ? pf.ple_host_bytes() : 0;
            };
            check("a shorter chunk leaves them", after(100) == kRead * token);
            check("a longer chunk grows them", after(700) == 700 * token);
            check("a prompt of two chunks needs one chunk's", after(2 * kChunk) == kChunk * token);
            check("they are kept for the next read", after(50) == kChunk * token);
        }
    }
    if (cs) cudaStreamDestroy(cs);
    if (borrow) cudaFree(borrow);
    ss.qsa_states = nullptr;
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    size_t free_b = 0, total_b = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0 || cudaSetDevice(0) != cudaSuccess ||
        cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < (size_t{2} << 30)) {
        std::printf("SKIP: no CUDA device with 2 GiB free\n");
        return 77;
    }
    const auto dir = std::filesystem::temp_directory_path();
    for (const uint32_t type : {kIq4Nl, kQ80})
        for (const int hd : {128, 160}) {
            const std::string path = (dir / ("ple_packed_test-" + std::to_string(type) + "-" + std::to_string(hd) + ".gguf")).string();
            if (!write_gguf(path, type, hd)) { check("write " + path, false); continue; }
            if (argc > 1 && std::strcmp(argv[1], "time") == 0) {
                if (type == kIq4Nl && hd == 128) timing(path);
                std::filesystem::remove(path);
                continue;
            }
            compare(path, type, hd, k::PleIo::Direct);
            compare(path, type, hd, k::PleIo::Mmap);
            if (type == kIq4Nl && hd == 160) buffers(path);
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
