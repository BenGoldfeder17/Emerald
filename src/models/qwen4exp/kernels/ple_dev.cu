// src/models/qwen4exp/kernels/ple_dev.cu - see include/basalt/models/qwen4exp/kernels/ple_dev.hpp.
#include "basalt/models/qwen4exp/kernels/ple_dev.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>
#include <chrono>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace basalt::kernels {
namespace {

__constant__ int8_t kIq4NlDev[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ int exl3_bytesum_dev(uint32_t state) {
    const uint32_t x = state * 0x83DCD12Du;
    return (int) ((x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24));
}

__device__ __forceinline__ void ple_dev_decode_row(const PleDev& d, uint32_t row, uint16_t* s_w, float* o) {
    const int hd = d.hd;
    if (row >= d.n_rows) {   // read_row: an out-of-range row reads as zeros
        if ((int) threadIdx.x < hd) o[threadIdx.x] = 0.0f;
        return;
    }
    const uint16_t* src = (const uint16_t*) (d.rows + (size_t) row * d.row_bytes);
    for (int i = threadIdx.x; i < (int) d.row_bytes / 2; i += blockDim.x) s_w[i] = src[i];
    __syncthreads();
    const int i = threadIdx.x;
    if (i >= hd) return;
    if (d.fmt == 0) {   // IQ4_NL: 18-byte blocks, an f16 scale then split halves
        const uint8_t* blk = (const uint8_t*) s_w + (size_t) (i / 32) * 18;
        const int j = i % 32;
        const float sc = f32_from_f16((uint16_t) (blk[0] | (blk[1] << 8)));
        const uint8_t q = blk[2 + (j & 15)];
        o[i] = __fmul_rn(sc, (float) kIq4NlDev[j < 16 ? (q & 15) : (q >> 4)]);
        return;
    }
    if (d.fmt == 2) {   // Q8_0: 34-byte blocks, an f16 scale then 32 int8
        const uint8_t* blk = (const uint8_t*) s_w + (size_t) (i / 32) * 34;
        const float sc = f32_from_f16((uint16_t) (blk[0] | (blk[1] << 8)));
        o[i] = __fmul_rn((float) (int8_t) blk[2 + i % 32], sc);
        return;
    }
    // EXL3 tail-biting ring: step i's 16-bit state is its own K bits lowest, the earlier steps' above
    const int k = d.exl3_k, words = hd * k / 16;
    const uint32_t mask = (1u << k) - 1;
    const uint16_t* st = s_w + 1;
    auto symbol = [&](int s) {
        const int bit = s * k, lo = bit >> 4, hi = lo + 1 == words ? 0 : lo + 1;
        return ((((uint32_t) st[hi] << 16) | st[lo]) >> (bit & 15)) & mask;
    };
    const int back = (15 + k) / k;
    uint32_t state = 0;
    for (int s = i - back; s <= i; ++s) state = (state << k) | symbol(s < 0 ? s + hd : s);
    state &= 0xffffu;
    const float scale = f32_from_f16(s_w[0]);
    float v = __fmul_rn(d.mul1[exl3_bytesum_dev(state)], scale);
    int hb = PLE_N_HEADS - 1;
    while (hb > 0 && row < d.consts.offset[hb]) --hb;
    v = __fadd_rn(v, d.bias[(size_t) hb * hd + i]);
    o[i] = v;
}

// one block per (head, token), one thread per value (strided in y for T > 32768)
__global__ void __launch_bounds__(PLE_HEAD_DIM) ple_dev_gather_kernel(PleDev d, const int32_t* __restrict__ tokens,
                                                                      const int32_t* __restrict__ prev2,
                                                                      int T, float* __restrict__ out) {
    const int h = blockIdx.x, hd = d.hd;
    __shared__ uint32_t s_row;
    __shared__ uint16_t s_w[(PLE_ROW_BYTES_MAX + 1) / 2];
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        if (threadIdx.x == 0) {
            // the token's predecessors, oldest first: prev2, then the window's earlier tokens
            int32_t p[2];
            for (int s = 0; s < 2; ++s) {
                const int j = t - 2 + s;   // index into the window; negative reads prev2
                p[s] = j >= 0 ? tokens[j] : *(const volatile int32_t*) (prev2 + 2 + j);
            }
            int64_t ctx[NGRAM_SIZE];
            ctx[0] = tokens[t];
            bool cut = false;
            for (int s = 1; s < NGRAM_SIZE; ++s) {
                const int32_t v = cut ? TOKEN_NULL : p[(NGRAM_SIZE - 1) - s];
                cut = cut || v < 0 || v == d.consts.eos;
                ctx[s] = cut ? d.consts.eos : v;
            }
            const int n = h / HEADS_PER_NGRAM + 2;
            uint64_t mixed = (uint64_t) ctx[0] * d.consts.mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * d.consts.mult[j];
            s_row = (uint32_t) (mixed % d.consts.vocab[h] + d.consts.offset[h]);
        }
        __syncthreads();
        ple_dev_decode_row(d, s_row, s_w, out + ((size_t) t * PLE_N_HEADS + h) * hd);
        __syncthreads();
    }
}

// one block per requested row index (strided in x for large counts); null `rows`: the rows 0 .. n_rows - 1 in order
__global__ void __launch_bounds__(PLE_HEAD_DIM) ple_dev_gather_rows_kernel(PleDev d, const uint32_t* __restrict__ rows,
                                                                           size_t n_rows, float* __restrict__ out) {
    __shared__ uint16_t s_w[(PLE_ROW_BYTES_MAX + 1) / 2];
    for (size_t idx = (size_t) blockIdx.x; idx < n_rows; idx += (size_t) gridDim.x) {
        ple_dev_decode_row(d, rows != nullptr ? rows[idx] : (uint32_t) idx, s_w, out + idx * (size_t) d.hd);
        __syncthreads();
    }
}

// ple_dev_select_rows: one block per row.  Row i comes from the table when `sel` puts it there, else from the host's rows,
// which are stored rows or FP32 values.
__global__ void __launch_bounds__(PLE_HEAD_DIM) ple_dev_select_rows_kernel(PleDev d, const uint32_t* __restrict__ sel,
                                                                           const uint8_t* __restrict__ host, bool packed,
                                                                           size_t n_rows, float* __restrict__ out) {
    __shared__ uint16_t s_w[(PLE_ROW_BYTES_MAX + 1) / 2];
    __shared__ uint32_t s_sel[2];
    const int hd = d.hd;
    PleDev h = d;
    h.rows = host;
    h.n_rows = n_rows;
    if (threadIdx.x == 0) s_sel[0] = sel[0];   // the first row on the card: one read a block
    for (size_t idx = (size_t) blockIdx.x; idx < n_rows; idx += (size_t) gridDim.x) {
        if (threadIdx.x == 0) s_sel[1] = sel[1 + idx];
        __syncthreads();
        float* const o = out + idx * (size_t) hd;
        if (s_sel[1] >= s_sel[0]) ple_dev_decode_row(d, s_sel[1], s_w, o);
        else if (packed) ple_dev_decode_row(h, (uint32_t) idx, s_w, o);
        else if ((int) threadIdx.x < hd) o[threadIdx.x] = ((const float*) host)[idx * (size_t) hd + threadIdx.x];
        __syncthreads();
    }
}

std::mutex g_mu;
PleDev g_dev;
const uint8_t* g_base = nullptr;
bool g_failed = false;

std::mutex g_host_mu;
cudaStream_t g_host_stream = nullptr;
int g_host_dev = -1;
uint32_t* g_host_rows = nullptr;
float* g_host_out = nullptr;
size_t g_host_cap_rows = 0;
size_t g_host_cap_floats = 0;

}  // namespace

void ple_dev_release(const uint8_t* base) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (base == nullptr || g_base != base) return;
    if (g_dev.bias != nullptr) cudaFree((void*) g_dev.bias);
    if (g_dev.mul1 != nullptr) cudaFree((void*) g_dev.mul1);
    g_dev = PleDev{};
    g_base = nullptr;
    g_failed = false;
}

const PleDev* ple_dev_get(const PleTable& table, const PleConsts& consts, std::string& why) {
    std::lock_guard<std::mutex> lk(g_mu);
    PleHostView v;
    if (!table.host_view(v)) {
        why = std::string("the table (") + table.format() +
              (table.mode() == PleIo::Vram ? ", in VRAM" : table.mode() == PleIo::Mmap ? ", in memory" : ", read from the SSD") +
              ") has no device decode";
        return nullptr;
    }
    if (v.hd > PLE_HEAD_DIM || v.row_bytes > (uint32_t) PLE_ROW_BYTES_MAX || (v.row_bytes & 1) != 0 ||
        ((uintptr_t) v.data & 1) != 0) {
        why = "the table's rows do not fit the device decode";
        return nullptr;
    }
    if (g_base == v.data && g_dev.rows != nullptr) return &g_dev;
    if (g_failed) { why = "the table's registration failed earlier"; return nullptr; }
    const auto t0 = std::chrono::steady_clock::now();
    const size_t page = 4096;
    // a table held in VRAM or registered RAM is read directly through v.device; any other host table is registered here
    const bool held = v.device != nullptr;
    const uintptr_t b0 = held ? (uintptr_t) v.data : (uintptr_t) v.data & ~(uintptr_t) (page - 1);
    const uintptr_t b1 = ((uintptr_t) v.data + (size_t) v.n_rows * v.row_bytes + page - 1) & ~(uintptr_t) (page - 1);
    void* dp = (void*) v.device;
    cudaError_t e = held ? cudaSuccess : cudaHostRegister((void*) b0, b1 - b0, cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (e == cudaSuccess && !held) e = cudaHostGetDevicePointer(&dp, (void*) b0, 0);
    float *bias = nullptr, *mul1 = nullptr;
    if (e == cudaSuccess && v.fmt == 1) {
        e = cudaMalloc((void**) &bias, sizeof(float) * PLE_N_HEADS * v.hd);
        if (e == cudaSuccess) e = cudaMalloc((void**) &mul1, sizeof(float) * 1021);
        if (e == cudaSuccess) e = cudaMemcpy(bias, v.head_bias, sizeof(float) * PLE_N_HEADS * v.hd, cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = cudaMemcpy(mul1, v.mul1_by_sum, sizeof(float) * 1021, cudaMemcpyHostToDevice);
    }
    if (e != cudaSuccess) {
        cudaGetLastError();
        g_failed = true;
        why = std::string("the table's registration failed: ") + cudaGetErrorString(e);
        return nullptr;
    }
    g_dev.rows = (const uint8_t*) dp + ((uintptr_t) v.data - b0);
    g_dev.n_rows = v.n_rows;
    g_dev.row_bytes = v.row_bytes;
    g_dev.hd = v.hd;
    g_dev.fmt = v.fmt;
    g_dev.exl3_k = v.exl3_k;
    g_dev.device = v.vram ? v.device_id : -1;
    g_dev.bias = bias;
    g_dev.mul1 = mul1;
    g_dev.consts = consts;
    g_base = v.data;
    if (v.vram)
        basalt::log::info("basalt ple", "device gather: reads the %.2f GiB table directly from CUDA%d VRAM",
                          (double) (v.n_rows * (uint64_t) v.row_bytes) / 1073741824.0, v.device_id);
    else if (held)
        basalt::log::info("basalt ple", "device gather: reads the %.1f GiB table through the registration that holds it in RAM",
                          (double) (b1 - b0) / (1u << 30));
    else
        basalt::log::info("basalt ple", "device gather: %.1f GiB table registered in %.2f s",
                          (double) (b1 - b0) / (1u << 30),
                          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return &g_dev;
}

void ple_dev_gather(const PleDev& d, const int32_t* tokens, const int32_t* prev2, int T, float* out, void* stream) {
    if (T < 1 || d.rows == nullptr) throw std::invalid_argument("ple_dev_gather: no table or no tokens");
    const unsigned gy = T > 32768 ? 32768u : (unsigned) T;
    ple_dev_gather_kernel<<<dim3(PLE_N_HEADS, gy), PLE_HEAD_DIM, 0, (cudaStream_t) stream>>>(d, tokens, prev2, T, out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ple_dev_gather: ") + cudaGetErrorString(e));
}

void ple_dev_gather_rows(const PleDev& d, const uint32_t* rows, size_t n_rows, float* out, void* stream) {
    if (n_rows == 0) return;
    if (d.rows == nullptr) throw std::invalid_argument("ple_dev_gather_rows: no table");
    const unsigned gx = n_rows > 65535u ? 65535u : (unsigned) n_rows;
    ple_dev_gather_rows_kernel<<<gx, PLE_HEAD_DIM, 0, (cudaStream_t) stream>>>(d, rows, n_rows, out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ple_dev_gather_rows: ") + cudaGetErrorString(e));
}

bool ple_dev_packed(const PleTable& table, PleDev& d) {
    const int fmt = std::strcmp(table.format(), "IQ4_NL") == 0 ? 0 : std::strcmp(table.format(), "Q8_0") == 0 ? 2 : -1;
    if (fmt < 0 || table.mode() == PleIo::Vram || table.head_dim() > PLE_HEAD_DIM ||
        table.row_bytes() > (uint32_t) PLE_ROW_BYTES_MAX || (table.row_bytes() & 1) != 0)
        return false;
    d = PleDev{};
    d.row_bytes = table.row_bytes();
    d.hd = table.head_dim();
    d.fmt = fmt;
    return true;
}

void ple_dev_decode_packed(const PleDev& d, const uint8_t* packed, size_t n_rows, float* out, void* stream) {
    if (n_rows == 0) return;
    if (packed == nullptr || ((uintptr_t) packed & 1) != 0 || (d.fmt != 0 && d.fmt != 2) || n_rows > 0xffffffffu)
        throw std::invalid_argument("ple_dev_decode_packed: no rows, or not a format decoded from its bytes alone");
    PleDev p = d;
    p.rows = packed;
    p.n_rows = n_rows;
    const unsigned gx = n_rows > 65535u ? 65535u : (unsigned) n_rows;
    ple_dev_gather_rows_kernel<<<gx, PLE_HEAD_DIM, 0, (cudaStream_t) stream>>>(p, nullptr, n_rows, out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ple_dev_decode_packed: ") + cudaGetErrorString(e));
}

void ple_dev_select_rows(const PleDev& d, const uint32_t* sel, const void* host, bool packed, size_t n_rows, float* out,
                         void* stream) {
    if (n_rows == 0) return;
    if (d.rows == nullptr || sel == nullptr || host == nullptr || (d.fmt != 0 && d.fmt != 2) || n_rows > 0xffffffffu)
        throw std::invalid_argument("ple_dev_select_rows: no table, or not a format decoded from its bytes alone");
    const unsigned gx = n_rows > 65535u ? 65535u : (unsigned) n_rows;
    ple_dev_select_rows_kernel<<<gx, PLE_HEAD_DIM, 0, (cudaStream_t) stream>>>(d, sel, (const uint8_t*) host, packed, n_rows, out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ple_dev_select_rows: ") + cudaGetErrorString(e));
}

bool ple_dev_gather_rows_host(const PleDev& d, const uint32_t* h_rows, size_t n_rows, float* h_out, std::string& err) {
    if (n_rows == 0) return true;
    if (d.rows == nullptr) { err = "ple_dev_gather_rows_host: no table"; return false; }
    std::lock_guard<std::mutex> lk(g_host_mu);
    int prev_dev = -1;
    (void) cudaGetDevice(&prev_dev);
    const int target_dev = d.device >= 0 ? d.device : (prev_dev >= 0 ? prev_dev : 0);
    const bool switched = prev_dev >= 0 && prev_dev != target_dev;
    if (switched && cudaSetDevice(target_dev) != cudaSuccess) {
        err = std::string("ple_dev_gather_rows_host: cudaSetDevice: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    auto restore = [&] { if (switched) (void) cudaSetDevice(prev_dev); };
    if (g_host_stream != nullptr && g_host_dev != target_dev) {
        cudaStreamDestroy(g_host_stream); g_host_stream = nullptr;
        if (g_host_rows) { cudaFree(g_host_rows); g_host_rows = nullptr; g_host_cap_rows = 0; }
        if (g_host_out) { cudaFree(g_host_out); g_host_out = nullptr; g_host_cap_floats = 0; }
    }
    if (g_host_stream == nullptr) {
        if (cudaStreamCreateWithFlags(&g_host_stream, cudaStreamNonBlocking) != cudaSuccess) {
            err = std::string("ple_dev_gather_rows_host: stream: ") + cudaGetErrorString(cudaGetLastError());
            restore();
            return false;
        }
        g_host_dev = target_dev;
    }
    // Chunk very large host gathers so fallback scratch stays bounded (~16 MiB)
    constexpr size_t kMaxChunk = 32768;
    const size_t need_rows = n_rows < kMaxChunk ? n_rows : kMaxChunk;
    const size_t need_floats = need_rows * (size_t) d.hd;
    if (need_rows > g_host_cap_rows) {
        if (g_host_rows) cudaFree(g_host_rows);
        g_host_rows = nullptr; g_host_cap_rows = 0;
        if (cudaMalloc(&g_host_rows, need_rows * sizeof(uint32_t)) != cudaSuccess) {
            err = std::string("ple_dev_gather_rows_host: rows alloc: ") + cudaGetErrorString(cudaGetLastError());
            restore();
            return false;
        }
        g_host_cap_rows = need_rows;
    }
    if (need_floats > g_host_cap_floats) {
        if (g_host_out) cudaFree(g_host_out);
        g_host_out = nullptr; g_host_cap_floats = 0;
        if (cudaMalloc(&g_host_out, need_floats * sizeof(float)) != cudaSuccess) {
            err = std::string("ple_dev_gather_rows_host: out alloc: ") + cudaGetErrorString(cudaGetLastError());
            restore();
            return false;
        }
        g_host_cap_floats = need_floats;
    }
    for (size_t off = 0; off < n_rows; off += kMaxChunk) {
        const size_t k = (n_rows - off) < kMaxChunk ? (n_rows - off) : kMaxChunk;
        cudaError_t e = cudaMemcpyAsync(g_host_rows, h_rows + off, k * sizeof(uint32_t), cudaMemcpyHostToDevice, g_host_stream);
        if (e == cudaSuccess) {
            const unsigned gx = k > 65535u ? 65535u : (unsigned) k;
            ple_dev_gather_rows_kernel<<<gx, PLE_HEAD_DIM, 0, g_host_stream>>>(d, g_host_rows, k, g_host_out);
            e = cudaGetLastError();
        }
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(h_out + off * (size_t) d.hd, g_host_out, k * (size_t) d.hd * sizeof(float),
                                cudaMemcpyDeviceToHost, g_host_stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(g_host_stream);
        if (e != cudaSuccess) {
            err = std::string("ple_dev_gather_rows_host: ") + cudaGetErrorString(e);
            restore();
            return false;
        }
    }
    restore();
    return true;
}

}  // namespace basalt::kernels
