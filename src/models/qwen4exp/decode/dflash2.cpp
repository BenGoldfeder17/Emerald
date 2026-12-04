// src/models/qwen4exp/decode/dflash2.cpp - see the header.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/gpu_wait.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

namespace basalt::core {
namespace wg = basalt::kernels::wgemm;

namespace {

constexpr int kGgmlQ8_0 = 8;
constexpr int kTopColsMax = 8;   // q80_screen_topk's max columns per launch (q80_screen.cu kTopCols)

int num(const Json& m, const char* k, bool& ok) {
    const Json* v = m.get(k);
    if (v == nullptr || !v->is_number()) { ok = false; return 0; }
    return (int) v->i64();
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class Body>
bool capture_or_launch(cudaGraphExec_t& g, bool& graphs, cudaStream_t s, Body&& body) {
    if (!graphs || s == nullptr) {
        body();
        return true;
    }
    if (g == nullptr) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void) cudaGetLastError();
            graphs = false;
            body();
            return true;
        }
        body();
        const cudaError_t ce = cudaStreamEndCapture(s, &graph);
        const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g, graph, 0) : ce;
        if (graph) cudaGraphDestroy(graph);
        if (ci != cudaSuccess) {
            (void) cudaGetLastError();
            g = nullptr;
            graphs = false;
            basalt::log::warn("basalt dflash2", "CUDA graph capture failed (%s); running ungraphed",
                              cudaGetErrorString(ci));
            body();
            return true;
        }
    }
    return cudaGraphLaunch(g, s) == cudaSuccess;
}

}  // namespace

bool Dflash2Config::from_meta(const Json& meta, const ModelGeometry& g, Dflash2Config& c, std::string& err) {
    const Json* d = meta.get("dflash2");
    if (d == nullptr || !d->is_object()) { err = "dflash2: the pack has no meta.dflash2"; return false; }
    bool ok = true;
    c.layers = num(*d, "layers", ok);
    c.block = num(*d, "block", ok);
    c.mask_id = num(*d, "mask_token_id", ok);
    c.window = num(*d, "window", ok);
    c.n_head = num(*d, "heads", ok);
    c.n_kv = num(*d, "kv_heads", ok);
    c.head_dim = num(*d, "head_dim", ok);
    c.ff = num(*d, "ff", ok);
    c.conv_group = num(*d, "conv_group", ok);
    c.rank = num(*d, "rank", ok);
    c.top_k = num(*d, "top_k", ok);
    const Json* th = d->get("rope_theta");
    const Json* eps = d->get("eps");
    const Json* causal = d->get("causal");
    const Json* t = d->get("target_layers");
    if (!ok || th == nullptr || eps == nullptr || causal == nullptr || t == nullptr || !t->is_array()) {
        err = "dflash2: meta.dflash2 lacks a setting";
        return false;
    }
    c.theta = (float) th->num();
    c.eps = (float) eps->num();
    c.causal = causal->b;
    c.targets.clear();
    for (const Json& x : t->items) c.targets.push_back((int) x.i64());
    if (c.block < 2 || c.block > 16 || c.layers < 1 || c.head_dim != 128 || c.n_kv < 1 || c.n_head % c.n_kv != 0 ||
        c.conv_group < 1 || g.n_embd % c.conv_group != 0 || c.top_k < 1 || c.top_k > kernels::kLogprobMaxTop ||
        c.rank < 1 || c.window < 1 || c.targets.empty()) {
        err = "dflash2: a drafter shape the engine does not run";
        return false;
    }
    for (int l : c.targets)
        if (l < 0 || l + 1 >= g.n_layers) { err = "dflash2: a target layer outside the model"; return false; }
    return true;
}

Dflash2Drafter::~Dflash2Drafter() {
    if (g_pre_) cudaGraphExecDestroy(g_pre_);
    for (cudaGraphExec_t g : g_mid_)
        if (g) cudaGraphExecDestroy(g);
    for (cudaGraphExec_t g : g_head_)
        if (g) cudaGraphExecDestroy(g);
    for (void* p : allocs_) cudaFree(p);
    for (void* p : host_allocs_) cudaFreeHost(p);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_conf_) cudaFreeHost(h_conf_);
    for (Lane& ln : lane_)
        if (ln.h_pos) cudaFreeHost(ln.h_pos);
    if (own_) cudaStreamDestroy(own_);
}

void* Dflash2Drafter::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    const size_t n = std::max<size_t>(bytes, 16);
    if (!ok || cudaMalloc(&p, n) != cudaSuccess) {
        ok = false;
        (void) cudaGetLastError();
        return nullptr;
    }
    allocs_.push_back(p);
    dev_bytes_ += n;
    return p;
}

uint64_t Dflash2Drafter::plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                                    uint64_t head_bytes) {
    const int64_t N = g.n_embd, AQ = (int64_t) c.n_head * c.head_dim, KV = (int64_t) c.n_kv * c.head_dim;
    const int NT = (int) c.targets.size();
    const int groups = (int) (N / c.conv_group);
    auto mat_b = [](int64_t rows, int64_t K, bool fp4) -> uint64_t {
        return fp4 && kernels::nvfp4p::fits(rows, K) ? kernels::nvfp4p::bytes(rows, K) + 16
                                                     : (uint64_t) rows * (uint64_t) K * 2;
    };
    uint64_t weights = mat_b(N, N * NT, true) + mat_b(c.rank, N, false) + (uint64_t) N * 8;
    const uint64_t per_layer = mat_b(AQ, N, true) + 2 * mat_b(KV, N, true) + mat_b(N, AQ, true) +
                               2 * mat_b(c.ff, N, true) + mat_b(N, c.ff, true) +
                               2 * mat_b(4LL * groups, N, false) + (uint64_t) (10 * N + 2 * c.head_dim) * 4;
    weights += (uint64_t) c.layers * per_layer;
    // Cap at section_bytes in case a future section is already smaller.
    weights = std::min(weights, section_bytes);
    const uint64_t cap = (uint64_t) c.window + 64;
    const uint64_t rings = (uint64_t) sessions * c.layers * 2 * cap * c.n_kv * c.head_dim * 2;
    const uint64_t taps = (uint64_t) kTapRows * c.targets.size() * g.n_embd * (4 + 2);
    uint64_t screen = 0;
    if (kernels::q80_screen_supported((int) g.n_embd)) {
        const int64_t rows = (int64_t) (head_bytes / ((uint64_t) g.n_embd / 32 * 34));
        screen = kernels::q80_screen_bytes((int) g.n_embd, rows) + kernels::q80_screen_topk_scratch_bytes(rows, c.block);
    }
    return weights + rings + taps + screen + (64ull << 20);
}

int Dflash2Drafter::tap_slot(int64_t l) const {
    for (size_t k = 0; k < c_.targets.size(); ++k)
        if (c_.targets[k] == l) return (int) k;
    return -1;
}

bool Dflash2Drafter::load(const FileRange& section, const Json& meta, const ModelGeometry& g, int sessions, std::string& err) {
    if (!Dflash2Config::from_meta(meta, g, c_, err)) return false;
    const Json* tens = meta.get("dflash2")->get("tensors");
    if (tens == nullptr || !tens->is_object()) { err = "dflash2: meta.dflash2 has no tensor table"; return false; }
    n_embd_ = g.n_embd;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int NT = (int) c_.targets.size();
    const int groups = (int) (N / c_.conv_group);

    std::vector<uint8_t> host((size_t) section.bytes);
    if (!read_range_at(section, 0, host.data(), section.bytes, err)) return false;

    bool ok = true;
    if (cudaStreamCreateWithFlags(&own_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "dflash2: failed to create conversion stream";
        return false;
    }

    auto find = [&](const std::string& name, int64_t elems, uint64_t& off) {
        const Json* t = tens->get(name);
        const Json* o = t ? t->get("offset") : nullptr;
        const Json* b = t ? t->get("bytes") : nullptr;
        if (o == nullptr || b == nullptr || b->u64() != (uint64_t) elems * 2 || o->u64() + b->u64() > section.bytes) {
            err = "dflash2: tensor " + name + " is missing or has the wrong size";
            return false;
        }
        off = o->u64();
        return true;
    };

    // Temporary GPU staging buffer for BF16 -> NVFP4 plane conversion (freed right after load).
    const size_t max_mat_bytes = (size_t) std::max<int64_t>({N * N * NT, AQ * N, (int64_t) c_.ff * N}) * 2;
    void* tmp_bf16 = nullptr;
    if (cudaMalloc(&tmp_bf16, std::max<size_t>(max_mat_bytes, 16)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "dflash2: out of device memory for weight conversion";
        return false;
    }
    struct TmpGuard {
        void* p = nullptr;
        cudaStream_t st = nullptr;
        ~TmpGuard() {
            if (!p) return;
            if (st) (void) cudaStreamSynchronize(st);
            cudaFree(p);
        }
    } tmp_guard{tmp_bf16, own_};

    int n_fp4 = 0;
    auto load_mat = [&](const std::string& name, int64_t rows, int64_t K, bool allow_fp4) -> Mat {
        Mat m;
        uint64_t off = 0;
        if (!find(name, rows * K, off)) return m;
        const size_t bf_b = (size_t) rows * (size_t) K * 2;
        if (allow_fp4 && kernels::nvfp4p::fits(rows, K)) {
            void* planes = dev(kernels::nvfp4p::bytes(rows, K), ok);
            float* sc = (float*) dev(sizeof(float), ok);
            if (!ok || cudaMemcpyAsync(tmp_bf16, host.data() + off, bf_b, cudaMemcpyHostToDevice, own_) != cudaSuccess) {
                err = "dflash2: out of device memory for " + name;
                return m;
            }
            kernels::nvfp4p::from_bf16(tmp_bf16, rows, K, planes, sc, own_);
            if (cudaStreamSynchronize(own_) != cudaSuccess) {
                err = "dflash2: NVFP4 conversion failed for " + name;
                return m;
            }
            m = {planes, sc, wg::Format::Nvfp4};
            ++n_fp4;
            return m;
        }
        void* d = dev(bf_b, ok);
        if (!ok || cudaMemcpy(d, host.data() + off, bf_b, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: out of device memory for " + name;
            return m;
        }
        m = {d, nullptr, wg::Format::Bf16};
        return m;
    };

    auto load_codebook = [&](const std::string& name, int64_t elems) -> const uint16_t* {
        uint64_t off = 0;
        if (!find(name, elems, off)) return nullptr;
        const size_t bytes = (size_t) elems * 2;
        // Selector codebooks are only gathered sparsely (top_k = 16 rows/token): keep them in mapped host memory
        // to save ~242 MiB of GPU VRAM with negligible latency.
        void* h = nullptr;
        void* view = nullptr;
        if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped) == cudaSuccess) {
            host_allocs_.push_back(h);
            if (cudaHostGetDevicePointer(&view, h, 0) == cudaSuccess && view != nullptr) {
                std::memcpy(h, host.data() + off, bytes);
                return static_cast<const uint16_t*>(view);
            }
        }
        (void) cudaGetLastError();
        void* d = dev(bytes, ok);
        if (!ok || cudaMemcpy(d, host.data() + off, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: out of memory for " + name;
            return nullptr;
        }
        return static_cast<const uint16_t*>(d);
    };

    auto f32 = [&](const std::string& name, int64_t elems) -> float* {
        uint64_t off = 0;
        if (!find(name, elems, off)) return nullptr;
        std::vector<float> v((size_t) elems);
        const uint16_t* src = (const uint16_t*) (host.data() + off);
        for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = bf16_to_f32(src[i]);
        float* d = (float*) dev((size_t) elems * 4, ok);
        if (!ok || cudaMemcpy(d, v.data(), (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: out of device memory";
            return nullptr;
        }
        return d;
    };

    fc_ = load_mat("fc.weight", N, N * NT, false);
    hidden_norm_ = f32("hidden_norm.weight", N);
    norm_ = f32("norm.weight", N);
    sel_h_ = load_mat("candidate_selector.hidden_projection.weight", c_.rank, N, false);
    {   // the codebooks: [vocab][rank] each, the vocabulary checked at bind
        const Json* t = tens->get("candidate_selector.predecessor_codebook");
        const Json* b = t ? t->get("bytes") : nullptr;
        sel_rows_ = b ? (int64_t) (b->u64() / 2 / (uint64_t) c_.rank) : 0;
        pred_ = load_codebook("candidate_selector.predecessor_codebook", sel_rows_ * c_.rank);
        succ_ = load_codebook("candidate_selector.successor_codebook", sel_rows_ * c_.rank);
    }
    L_.resize((size_t) c_.layers);
    for (int l = 0; l < c_.layers && err.empty(); ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Layer& D = L_[(size_t) l];
        D.q = load_mat(p + "self_attn.q_proj.weight", AQ, N, true);
        D.k = load_mat(p + "self_attn.k_proj.weight", KV, N, true);
        D.v = load_mat(p + "self_attn.v_proj.weight", KV, N, true);
        D.o = load_mat(p + "self_attn.o_proj.weight", N, AQ, true);
        D.gate = load_mat(p + "mlp.gate_proj.weight", c_.ff, N, true);
        D.up = load_mat(p + "mlp.up_proj.weight", c_.ff, N, true);
        D.down = load_mat(p + "mlp.down_proj.weight", N, c_.ff, true);
        D.conv_a = load_mat(p + "attention_conv.kernel_projection.weight", 4LL * groups, N, false);
        D.conv_f = load_mat(p + "mlp_conv.kernel_projection.weight", 4LL * groups, N, false);
        D.attn_norm = f32(p + "input_layernorm.weight", N);
        D.post_norm = f32(p + "post_attention_layernorm.weight", N);
        D.q_norm = f32(p + "self_attn.q_norm.weight", c_.head_dim);
        D.k_norm = f32(p + "self_attn.k_norm.weight", c_.head_dim);
        D.base_a = f32(p + "attention_conv.base_kernel", 4 * N);
        D.base_f = f32(p + "mlp_conv.base_kernel", 4 * N);
    }
    if (!err.empty()) {
        L_.clear();
        return false;
    }
    host.clear();
    host.shrink_to_fit();

    // Free conversion staging before allocating rings and scratch.
    (void) cudaStreamSynchronize(own_);
    cudaFree(tmp_guard.p);
    tmp_guard.p = nullptr;

    // the rings: a window and a block past it, so a block's own cells never cover a position the window still reads
    cap_ = c_.window + 64;
    rings_.assign((size_t) sessions, std::vector<Ring>((size_t) c_.layers));
    for (auto& rs : rings_)
        for (Ring& r : rs) {
            r.k = (uint16_t*) dev((size_t) cap_ * KV * 2, ok);
            r.v = (uint16_t*) dev((size_t) cap_ * KV * 2, ok);
        }
    const int B = c_.block, R = kTapRows;
    for (Lane& ln : lane_) {
        ln.taps = (float*) dev((size_t) R * NT * N * 4, ok);
        ln.act = dev((size_t) R * NT * N * 2, ok);
        ln.ctx = (float*) dev((size_t) R * N * 4, ok);
        ln.kb = (float*) dev((size_t) R * KV * 4, ok);
        ln.vb = (float*) dev((size_t) R * KV * 4, ok);
        ln.pos3 = (int32_t*) dev((size_t) R * 3 * 4, ok);
        if (ok && cudaHostAlloc((void**) &ln.h_pos, (size_t) kStages * R * 3 * 4, cudaHostAllocDefault) != cudaSuccess) ok = false;
    }
    act_ = lane_[0].act;
    act_h_ = dev(std::max<size_t>(wg::act_bytes(c_.ff), (size_t) kBatchSlots * B * c_.ff * 2), ok);
    kb_ = lane_[0].kb;
    vb_ = lane_[0].vb;
    xn_ = (float*) dev((size_t) B * N * 4, ok);
    pos3_ = (int32_t*) dev((size_t) B * 3 * 4, ok);
    x_ = (float*) dev((size_t) B * N * 4, ok);
    bh_ = (float*) dev((size_t) B * N * 4, ok);
    dyn_ = (float*) dev((size_t) B * 4 * groups * 4, ok);
    q_ = (float*) dev((size_t) B * AQ * 4, ok);
    qo_ = (float*) dev((size_t) B * AQ * 4, ok);
    ao_ = (float*) dev((size_t) B * AQ * 4, ok);
    tmp_ = (float*) dev((size_t) B * N * 4, ok);
    const bool swiglu_fp4 = L_[0].gate.fmt == wg::Format::Nvfp4 && L_[0].up.fmt == wg::Format::Nvfp4;
    if (!swiglu_fp4) {
        g_ = (float*) dev((size_t) B * c_.ff * 4, ok);
        u_ = (float*) dev((size_t) B * c_.ff * 4, ok);
        h_ = (float*) dev((size_t) B * c_.ff * 4, ok);
    }
    att_cells_ = cap_ + 64;
    att_scr_ = (float*) dev(kernels::gqa_decode_scratch_floats(att_cells_ + B, B, c_.n_head, c_.head_dim) * 4, ok);
    selh_ = (float*) dev((size_t) B * c_.rank * 4, ok);
    hq_ = dev((size_t) B * N * 2 + 4096, ok);
    lp_ = (float*) dev((size_t) B * kernels::kLogprobStride * 4, ok);
    tok_ = (int32_t*) dev(64 * 4, ok);
    picks_ = (int32_t*) dev(64 * 4, ok);
    ids_ = (int32_t*) dev(64 * 4, ok);
    conf_ = (float*) dev(64 * 4, ok);
    if (!ok || cudaHostAlloc((void**) &h_meta_, 64 * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_ids_, 64 * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_conf_, 64 * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "dflash2: out of device memory for its rings and scratch";
        L_.clear();
        return false;
    }
    cudaMemset(picks_, 0, 64 * 4);

    // the window gemm's workspace: every call shape and format, for the most rows a call takes
    size_t need_p = 0, need_t = 0;
    auto need = [&](wg::Format fmt, int64_t K, std::initializer_list<int64_t> rows, int T,
                    wg::Epilogue epi = wg::Epilogue::Store) {
        wg::Call cl;
        cl.fmt = fmt;
        cl.K = K;
        cl.epi = epi;
        cl.n = 0;
        for (int64_t r : rows) cl.m[cl.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(cl, p, t);
        const size_t gr = (size_t) (T + wg::kRows - 1) / wg::kRows;
        need_p = std::max(need_p, p * gr);
        need_t = std::max(need_t, t * gr);
    };
    const int MB = kBatchSlots * B;
    need(fc_.fmt, N * NT, {N}, R);
    need(L_[0].k.fmt, N, {KV, KV}, R);
    need(L_[0].conv_a.fmt, N, {4LL * groups}, MB);
    need(L_[0].q.fmt, N, {AQ, KV, KV}, MB);
    need(L_[0].o.fmt, AQ, {N}, MB);
    need(L_[0].gate.fmt, N, {c_.ff, c_.ff}, MB, swiglu_fp4 ? wg::Epilogue::SwiGLU : wg::Epilogue::Store);
    need(L_[0].down.fmt, c_.ff, {N}, MB);
    need(sel_h_.fmt, N, {c_.rank}, MB);
    for (Lane& ln : lane_) {
        ln.ws.partial = (float*) dev(need_p * 4, ok);
        ln.ws.tickets = (int32_t*) dev(need_t * 4, ok);
        ln.ws.partial_floats = need_p;
        ln.ws.tickets_n = need_t;
        if (ok) cudaMemset(ln.ws.tickets, 0, need_t * 4);
    }
    if (!ok) { err = "dflash2: out of device memory for its workspace"; L_.clear(); return false; }

    g_mid_.assign((size_t) c_.layers, nullptr);
    g_head_.assign((size_t) B, nullptr);

    // the block's input rows: the anchor (set per draft), then the mask token
    std::vector<int32_t> tk((size_t) B, c_.mask_id);
    cudaMemcpy(tok_, tk.data(), (size_t) B * 4, cudaMemcpyHostToDevice);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: load failed on the device"; L_.clear(); return false; }
    basalt::log::info("basalt dflash2", "drafter: %d layers (%d NVFP4 plane matrices, %s codebooks), %.1f MiB VRAM",
                      c_.layers, n_fp4, host_allocs_.empty() ? "VRAM" : "mapped host",
                      (double) dev_bytes_ / 1048576.0);
    return true;
}

bool Dflash2Drafter::bind(const NativeHead* head, int64_t n_vocab, std::string& err) {
    if (head == nullptr || !head->loaded() || head->planes() || !kernels::native_mmvq_supported(head->type())) {
        err = "dflash2: the target's head is not in a form the drafter reads";
        return false;
    }
    if (native_embed() == nullptr) { err = "dflash2: the target's embedding is not the native table"; return false; }
    if (sel_rows_ != n_vocab) { err = "dflash2: the selector's vocabulary is not the target's"; return false; }
    head_ = head;
    n_vocab_ = n_vocab;
    bool ok = true;
    const int B = c_.block;
    if (head->type() == kGgmlQ8_0 && kernels::q80_screen_supported((int) n_embd_)) {   // screened through a 2-bit copy
        if (head->vproxy() != nullptr) {
            screen_ = head->vproxy();
        } else {
            void* scr = dev(kernels::q80_screen_bytes((int) n_embd_, n_vocab), ok);
            if (!ok) { err = "dflash2: out of device memory for the head's 2-bit copy"; return false; }
            kernels::q80_screen_pack(head->weights(), (int) n_embd_, n_vocab, scr, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: the head's 2-bit copy failed"; return false; }
            screen_ = scr;
        }
        screen_scr_ = dev(kernels::q80_screen_topk_scratch_bytes(n_vocab, std::max(B, kTopColsMax)), ok);
        if (!ok) { err = "dflash2: out of device memory for the head screen scratch"; return false; }
        return true;
    }
    logits_ = (float*) dev((size_t) B * n_vocab * 4, ok);
    lp_scr_ = (float*) dev(kernels::row_logprobs_scratch_floats(B, (int) n_vocab) * 4, ok);
    if (!ok) { err = "dflash2: out of device memory for the head's rows"; return false; }
    return true;
}

void Dflash2Drafter::gemm_mat(const Mat* m, const int64_t* rows, float* const* y, int n, int64_t K, const void* act,
                              int T, const kernels::wgemm::Workspace& ws, cudaStream_t s) const {
    wg::Call cl;
    cl.fmt = m[0].fmt;
    cl.K = K;
    cl.n = n;
    for (int i = 0; i < n; ++i)
        cl.m[i] = {(const uint8_t*) m[i].w, rows[i], m[i].scale, y[i], rows[i]};
    wg::gemm(cl, act, T, ws, s);
}

void Dflash2Drafter::swiglu_mlp(const Layer& D, const void* act_in, float* y_out, int T,
                                const kernels::wgemm::Workspace& ws, void* act_h, float* g, float* u, float* h,
                                cudaStream_t s) const {
    const int64_t N = n_embd_;
    if (D.gate.fmt == wg::Format::Nvfp4 && D.up.fmt == wg::Format::Nvfp4) {
        wg::Call gu;
        gu.fmt = wg::Format::Nvfp4;
        gu.K = N;
        gu.n = 2;
        gu.epi = wg::Epilogue::SwiGLU;
        gu.m[0] = {(const uint8_t*) D.gate.w, c_.ff, D.gate.scale, nullptr, c_.ff};
        gu.m[1] = {(const uint8_t*) D.up.w, c_.ff, D.up.scale, nullptr, c_.ff};
        gu.act_out = act_h;
        wg::gemm(gu, act_in, T, ws, s);
    } else {
        const Mat m[2] = {D.gate, D.up};
        const int64_t r[2] = {c_.ff, c_.ff};
        float* y[2] = {g, u};
        gemm_mat(m, r, y, 2, N, act_in, T, ws, s);
        kernels::swiglu_scaled(g, u, nullptr, nullptr, h, T, c_.ff, c_.ff, s);
        wg::pack(h, c_.ff, c_.ff, T, act_h, s);
    }
    const Mat md[1] = {D.down};
    const int64_t rd[1] = {N};
    float* yd[1] = {y_out};
    gemm_mat(md, rd, yd, 1, c_.ff, act_h, T, ws, s);
}

bool Dflash2Drafter::commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err) {
    if (n <= 0) return true;
    if (lane < 0 || lane > 1 || sess < 0 || (size_t) sess >= rings_.size() || row0 < 0 || row0 + n > kTapRows) {
        err = "dflash2: a commit outside the drafter's rows";
        return false;
    }
    kernels::PdlScope pdl(true);
    Lane& ln = lane_[lane];
    if (lane == 1) s = own_;
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    if (ln.at + n > (int64_t) kStages * kTapRows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += n;
    for (int t = 0; t < n; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(ln.pos3, hp, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
    wg::pack(ln.taps + (size_t) row0 * K, K, K, n, ln.act, s);
    {
        const Mat m[1] = {fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm_mat(m, r, y, 1, K, ln.act, n, ln.ws, s);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, n, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const Mat m[2] = {D.k, D.v};
        const int64_t r[2] = {KV, KV};
        float* y[2] = {ln.kb, ln.vb};
        gemm_mat(m, r, y, 2, N, ln.act, n, ln.ws, s);
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        kernels::attn_qk_prepare(nullptr, ln.kb, ln.vb, nullptr, D.k_norm, c_.eps, rope, ln.pos3, n, 0, c_.n_kv, nullptr, rg.k,
                                 rg.v, pos, s, c_.head_dim, false, cap_);
    }
    if (lane == 1 && cudaStreamSynchronize(s) != cudaSuccess) { err = "dflash2: a prompt commit failed"; return false; }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count,
                                   cudaStream_t s, std::string& err) {
    int T = 0;
    for (int i = 0; i < count; ++i) {
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || row0[i] < 0 || n[i] < 0 || row0[i] + n[i] > kTapRows) {
            err = "dflash2: a commit outside the drafter's rows";
            return false;
        }
        T = std::max(T, row0[i] + n[i]);
    }
    if (T == 0) return true;
    kernels::PdlScope pdl(true);
    Lane& ln = lane_[0];
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    if (ln.at + T > (int64_t) kStages * kTapRows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += T;
    for (int t = 0; t < T; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = 0;
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < n[i]; ++t) {
            int32_t* h = hp + (size_t) (row0[i] + t) * 3;
            h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
        }
    cudaMemcpyAsync(ln.pos3, hp, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, s);
    wg::pack(ln.taps, K, K, T, ln.act, s);
    {
        const Mat m[1] = {fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm_mat(m, r, y, 1, K, ln.act, T, ln.ws, s);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, T, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const Mat m[2] = {D.k, D.v};
        const int64_t r[2] = {KV, KV};
        float* y[2] = {ln.kb, ln.vb};
        gemm_mat(m, r, y, 2, N, ln.act, T, ln.ws, s);
        for (int i = 0; i < count; ++i) {
            if (n[i] <= 0) continue;
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            kernels::attn_qk_prepare(nullptr, ln.kb + (size_t) row0[i] * KV, ln.vb + (size_t) row0[i] * KV, nullptr, D.k_norm,
                                     c_.eps, rope, ln.pos3 + (size_t) row0[i] * 3, n[i], 0, c_.n_kv, nullptr, rg.k, rg.v,
                                     pos[i], s, c_.head_dim, false, cap_);
        }
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

void Dflash2Drafter::run_stage_pre(cudaStream_t s) const {
    kernels::PdlScope pdl(true);
    const int B = c_.block;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    kernels::WindowSegs segs;
    segs.n = 1;
    segs.row0[1] = B;
    native_embed()->gather_dev(tok_, B, x_, s);
    const Layer& D = L_[0];
    wg::norm_pack(x_, D.attn_norm, c_.eps, N, B, act_, xn_, s);
    {
        const Mat m[1] = {D.conv_a};
        const int64_t r[1] = {4LL * groups};
        float* y[1] = {dyn_};
        gemm_mat(m, r, y, 1, N, act_, B, lane_[0].ws, s);
    }
    kernels::dyn_conv2(xn_, dyn_, 4LL * groups, D.base_a, bh_, B, N, c_.conv_group, s, &segs);
    wg::pack(bh_, N, N, B, act_, s);
    {
        const Mat m[3] = {D.q, D.k, D.v};
        const int64_t r[3] = {AQ, KV, KV};
        float* y[3] = {q_, kb_, vb_};
        gemm_mat(m, r, y, 3, N, act_, B, lane_[0].ws, s);
    }
}

void Dflash2Drafter::run_stage_mid(int l, cudaStream_t s) const {
    kernels::PdlScope pdl(true);
    const int B = c_.block;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    kernels::WindowSegs segs;
    segs.n = 1;
    segs.row0[1] = B;
    // Finish layer l - 1 (post-attn + MLP)
    const Layer& P = L_[(size_t) l - 1];
    wg::pack(ao_, AQ, AQ, B, act_, s);
    {
        const Mat m[1] = {P.o};
        const int64_t r[1] = {N};
        float* y[1] = {tmp_};
        gemm_mat(m, r, y, 1, AQ, act_, B, lane_[0].ws, s);
    }
    kernels::dyn_conv2(tmp_, dyn_ + 2 * groups, 4LL * groups, P.base_a + 2 * N, bh_, B, N, c_.conv_group, s, &segs);
    kernels::add_scaled(x_, bh_, nullptr, (int64_t) B * N, s);
    wg::norm_pack(x_, P.post_norm, c_.eps, N, B, act_, xn_, s);
    {
        const Mat m[1] = {P.conv_f};
        const int64_t r[1] = {4LL * groups};
        float* y[1] = {dyn_};
        gemm_mat(m, r, y, 1, N, act_, B, lane_[0].ws, s);
    }
    kernels::dyn_conv2(xn_, dyn_, 4LL * groups, P.base_f, bh_, B, N, c_.conv_group, s, &segs);
    wg::pack(bh_, N, N, B, act_, s);
    swiglu_mlp(P, act_, tmp_, B, lane_[0].ws, act_h_, g_, u_, h_, s);
    kernels::dyn_conv2(tmp_, dyn_ + 2 * groups, 4LL * groups, P.base_f + 2 * N, bh_, B, N, c_.conv_group, s, &segs);
    kernels::add_scaled(x_, bh_, nullptr, (int64_t) B * N, s);

    // Start layer l (pre-attn)
    const Layer& D = L_[(size_t) l];
    wg::norm_pack(x_, D.attn_norm, c_.eps, N, B, act_, xn_, s);
    {
        const Mat m[1] = {D.conv_a};
        const int64_t r[1] = {4LL * groups};
        float* y[1] = {dyn_};
        gemm_mat(m, r, y, 1, N, act_, B, lane_[0].ws, s);
    }
    kernels::dyn_conv2(xn_, dyn_, 4LL * groups, D.base_a, bh_, B, N, c_.conv_group, s, &segs);
    wg::pack(bh_, N, N, B, act_, s);
    {
        const Mat m[3] = {D.q, D.k, D.v};
        const int64_t r[3] = {AQ, KV, KV};
        float* y[3] = {q_, kb_, vb_};
        gemm_mat(m, r, y, 3, N, act_, B, lane_[0].ws, s);
    }
}

void Dflash2Drafter::run_stage_head(int D1, cudaStream_t s) const {
    kernels::PdlScope pdl(true);
    const int B = c_.block;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    kernels::WindowSegs segs;
    segs.n = 1;
    segs.row0[1] = B;
    // Finish last layer (post-attn + MLP)
    const Layer& P = L_.back();
    wg::pack(ao_, AQ, AQ, B, act_, s);
    {
        const Mat m[1] = {P.o};
        const int64_t r[1] = {N};
        float* y[1] = {tmp_};
        gemm_mat(m, r, y, 1, AQ, act_, B, lane_[0].ws, s);
    }
    kernels::dyn_conv2(tmp_, dyn_ + 2 * groups, 4LL * groups, P.base_a + 2 * N, bh_, B, N, c_.conv_group, s, &segs);
    kernels::add_scaled(x_, bh_, nullptr, (int64_t) B * N, s);
    wg::norm_pack(x_, P.post_norm, c_.eps, N, B, act_, xn_, s);
    {
        const Mat m[1] = {P.conv_f};
        const int64_t r[1] = {4LL * groups};
        float* y[1] = {dyn_};
        gemm_mat(m, r, y, 1, N, act_, B, lane_[0].ws, s);
    }
    kernels::dyn_conv2(xn_, dyn_, 4LL * groups, P.base_f, bh_, B, N, c_.conv_group, s, &segs);
    wg::pack(bh_, N, N, B, act_, s);
    swiglu_mlp(P, act_, tmp_, B, lane_[0].ws, act_h_, g_, u_, h_, s);
    kernels::dyn_conv2(tmp_, dyn_ + 2 * groups, 4LL * groups, P.base_f + 2 * N, bh_, B, N, c_.conv_group, s, &segs);
    kernels::add_scaled(x_, bh_, nullptr, (int64_t) B * N, s);

    // rows 1 .. D1: the head's candidates, the selector's projection, one path through them
    wg::norm_pack(x_ + N, norm_, c_.eps, N, D1, act_, xn_, s);
    kernels::native_quantize_q8_1(xn_, hq_, (int) N, D1, s);
    if (screen_ != nullptr) {
        kernels::q80_screen_topk(screen_, head_->weights(), hq_, (int) N, n_vocab_, D1, c_.top_k, screen_scr_, lp_,
                                 kernels::kLogprobStride, s);
    } else {
        kernels::native_mmvq(head_->type(), head_->weights(), hq_, logits_, (int) N, (int) n_vocab_, D1, s);
        kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_, lp_scr_, s);
    }
    {
        const Mat m[1] = {sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm_mat(m, r, y, 1, N, act_, D1, lane_[0].ws, s);
    }
    kernels::CandidateDraw draw;
    kernels::candidate_path(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, ids_, conf_, draw, s);
    cudaMemcpyAsync(h_ids_, ids_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(h_conf_, conf_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
}

bool Dflash2Drafter::draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err, int want_drafts) {
    if (sess < 0 || (size_t) sess >= rings_.size() || head_ == nullptr) {
        err = "dflash2: a draft for a session the drafter does not hold";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int B = c_.block;
    const int D1 = B - 1;   // block drafter: all B-1 slots in parallel for the same cost; the caller's policy trims
    (void) want_drafts;
    last_d1_ = D1;
    h_meta_[0] = anchor;
    for (int t = 0; t < B; ++t) h_meta_[1 + 3 * t] = h_meta_[2 + 3 * t] = h_meta_[3 + 3 * t] = (int32_t) (pos + t);
    cudaMemcpyAsync(tok_, h_meta_, 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(pos3_, h_meta_ + 1, (size_t) B * 3 * 4, cudaMemcpyHostToDevice, s);

    if (!capture_or_launch(g_pre_, graphs_, s, [&] { run_stage_pre(s); })) {
        err = "dflash2: pre-stage graph launch failed";
        return false;
    }
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        kernels::attn_qk_prepare(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3_, B, c_.n_head, c_.n_kv, qo_, rg.k, rg.v,
                                 pos, s, c_.head_dim, false, cap_);
        kernels::GqaWindowSeg gs;
        gs.k_cache = rg.k;
        gs.v_cache = rg.v;
        gs.pos0 = pos;
        gs.T = B;
        gs.hi = pos + B;
        gs.window = c_.window;
        gs.cap = cap_;
        gs.causal = c_.causal;
        gs.min_pos = 0;
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, &gs, 1, att_scr_, att_cells_, ao_, s, true);
        if (l + 1 < c_.layers) {
            if (!capture_or_launch(g_mid_[(size_t) l + 1], graphs_, s, [&] { run_stage_mid(l + 1, s); })) {
                err = "dflash2: mid-stage graph launch failed";
                return false;
            }
        } else {
            if (!capture_or_launch(g_head_[(size_t) D1], graphs_, s, [&] { run_stage_head(D1, s); })) {
                err = "dflash2: head-stage graph launch failed";
                return false;
            }
        }
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: draft failed on the device"; return false; }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

int Dflash2Drafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n) {
    (void) stream_sync(s, lazy_wait_, 50.0);
    const int n = std::min(last_d1_ > 0 ? last_d1_ : drafts(), max_n);
    std::copy(h_ids_, h_ids_ + n, ids);
    std::copy(h_conf_, h_conf_ + n, conf);
    return n;
}

bool Dflash2Drafter::ensure_batch(std::string& err) {
    if (batch_.ready) return true;
    const int B = c_.block, R = kBatchSlots * B;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    bool ok = true;
    batch_.act = lane_[0].act;
    batch_.act_h = act_h_;
    batch_.x = (float*) dev((size_t) R * N * 4, ok);
    batch_.xn = (float*) dev((size_t) R * N * 4, ok);
    batch_.bh = (float*) dev((size_t) R * N * 4, ok);
    batch_.dyn = (float*) dev((size_t) R * 4 * groups * 4, ok);
    batch_.q = (float*) dev((size_t) R * AQ * 4, ok);
    batch_.kb = (float*) dev((size_t) R * KV * 4, ok);
    batch_.vb = (float*) dev((size_t) R * KV * 4, ok);
    batch_.qo = (float*) dev((size_t) R * AQ * 4, ok);
    batch_.ao = (float*) dev((size_t) R * AQ * 4, ok);
    batch_.tmp = (float*) dev((size_t) R * N * 4, ok);
    if (L_[0].gate.fmt != wg::Format::Nvfp4 || L_[0].up.fmt != wg::Format::Nvfp4) {
        batch_.g = (float*) dev((size_t) R * c_.ff * 4, ok);
        batch_.u = (float*) dev((size_t) R * c_.ff * 4, ok);
        batch_.h = (float*) dev((size_t) R * c_.ff * 4, ok);
    }
    batch_.att_scr = (float*) dev(kernels::gqa_decode_scratch_floats(att_cells_ + B, R, c_.n_head, c_.head_dim) * 4, ok);
    batch_.selh = (float*) dev((size_t) R * c_.rank * 4, ok);
    batch_.hq = dev((size_t) R * N * 2 + 4096, ok);
    batch_.lp = (float*) dev((size_t) R * kernels::kLogprobStride * 4, ok);
    batch_.tok = (int32_t*) dev((size_t) R * 4, ok);
    batch_.pos3 = (int32_t*) dev((size_t) R * 3 * 4, ok);
    batch_.ids = (int32_t*) dev((size_t) R * 4, ok);
    batch_.conf = (float*) dev((size_t) R * 4, ok);
    if (screen_ == nullptr) {
        batch_.logits = (float*) dev((size_t) kTopColsMax * n_vocab_ * 4, ok);
        batch_.lp_scr = (float*) dev(kernels::row_logprobs_scratch_floats(kTopColsMax, (int) n_vocab_) * 4, ok);
    }
    auto pin = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaHostAlloc(&p, bytes, cudaHostAllocDefault) != cudaSuccess) { ok = false; return nullptr; }
        host_allocs_.push_back(p);
        return p;
    };
    batch_.h_tok = (int32_t*) pin((size_t) R * 4);
    batch_.h_pos3 = (int32_t*) pin((size_t) R * 3 * 4);
    batch_.h_ids = (int32_t*) pin((size_t) R * 4);
    batch_.h_conf = (float*) pin((size_t) R * 4);
    if (!ok) {
        err = "dflash2: out of device memory for batched drafting";
        return false;
    }
    batch_.ready = true;
    return true;
}

bool Dflash2Drafter::draft_batch(const int* sess, const int32_t* anchors, const int64_t* pos, const int* want, int count,
                                 cudaStream_t s, std::string& err) {
    if (count <= 0) { batch_.n = 0; batch_.synced = true; return true; }
    if (count == 1) {
        batch_.n = 1;
        batch_.synced = false;
        batch_.d1[0] = c_.block - 1;
        return draft(sess[0], anchors[0], pos[0], s, err, batch_.d1[0]);
    }
    if (count > kBatchSlots || head_ == nullptr) {
        err = "dflash2: batch count out of range";
        return false;
    }
    for (int i = 0; i < count; ++i)
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size()) {
            err = "dflash2: a draft for a session the drafter does not hold";
            return false;
        }
    if (!ensure_batch(err)) return false;

    const auto t0 = std::chrono::steady_clock::now();
    kernels::PdlScope pdl(true);
    const int B = c_.block, R = count * B;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);

    (void) want;
    for (int i = 0; i < count; ++i) {
        batch_.d1[i] = B - 1;
        batch_.h_tok[i * B] = anchors[i];
        for (int t = 1; t < B; ++t) batch_.h_tok[i * B + t] = c_.mask_id;
        for (int t = 0; t < B; ++t) {
            int32_t* p3 = batch_.h_pos3 + (size_t) (i * B + t) * 3;
            p3[0] = p3[1] = p3[2] = (int32_t) (pos[i] + t);
        }
    }
    cudaMemcpyAsync(batch_.tok, batch_.h_tok, (size_t) R * 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(batch_.pos3, batch_.h_pos3, (size_t) R * 3 * 4, cudaMemcpyHostToDevice, s);
    native_embed()->gather_dev(batch_.tok, R, batch_.x, s);

    kernels::WindowSegs segs;
    segs.n = count;
    for (int i = 0; i <= count; ++i) segs.row0[i] = i * B;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;

    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        wg::norm_pack(batch_.x, D.attn_norm, c_.eps, N, R, batch_.act, batch_.xn, s);
        {
            const Mat m[1] = {D.conv_a};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {batch_.dyn};
            gemm_mat(m, r, y, 1, N, batch_.act, R, lane_[0].ws, s);
        }
        kernels::dyn_conv2(batch_.xn, batch_.dyn, 4LL * groups, D.base_a, batch_.bh, R, N, c_.conv_group, s, &segs);
        wg::pack(batch_.bh, N, N, R, batch_.act, s);
        {
            const Mat m[3] = {D.q, D.k, D.v};
            const int64_t r[3] = {AQ, KV, KV};
            float* y[3] = {batch_.q, batch_.kb, batch_.vb};
            gemm_mat(m, r, y, 3, N, batch_.act, R, lane_[0].ws, s);
        }
        kernels::GqaWindowSeg gsegs[kBatchSlots];
        for (int i = 0; i < count; ++i) {
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            kernels::attn_qk_prepare(batch_.q + (size_t) i * B * AQ, batch_.kb + (size_t) i * B * KV,
                                     batch_.vb + (size_t) i * B * KV, D.q_norm, D.k_norm, c_.eps, rope,
                                     batch_.pos3 + (size_t) i * B * 3, B, c_.n_head, c_.n_kv,
                                     batch_.qo + (size_t) i * B * AQ, rg.k, rg.v, pos[i], s, c_.head_dim, false, cap_);
            gsegs[i].k_cache = rg.k;
            gsegs[i].v_cache = rg.v;
            gsegs[i].pos0 = pos[i];
            gsegs[i].T = B;
            gsegs[i].hi = pos[i] + B;
            gsegs[i].window = c_.window;
            gsegs[i].cap = cap_;
            gsegs[i].causal = c_.causal;
            gsegs[i].min_pos = 0;
        }
        kernels::gqa_window_attn_segs(batch_.qo, c_.n_head, c_.n_kv, c_.head_dim, gsegs, count, batch_.att_scr, att_cells_,
                                      batch_.ao, s, true);
        wg::pack(batch_.ao, AQ, AQ, R, batch_.act, s);
        {
            const Mat m[1] = {D.o};
            const int64_t r[1] = {N};
            float* y[1] = {batch_.tmp};
            gemm_mat(m, r, y, 1, AQ, batch_.act, R, lane_[0].ws, s);
        }
        kernels::dyn_conv2(batch_.tmp, batch_.dyn + 2 * groups, 4LL * groups, D.base_a + 2 * N, batch_.bh, R, N, c_.conv_group,
                           s, &segs);
        kernels::add_scaled(batch_.x, batch_.bh, nullptr, (int64_t) R * N, s);

        wg::norm_pack(batch_.x, D.post_norm, c_.eps, N, R, batch_.act, batch_.xn, s);
        {
            const Mat m[1] = {D.conv_f};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {batch_.dyn};
            gemm_mat(m, r, y, 1, N, batch_.act, R, lane_[0].ws, s);
        }
        kernels::dyn_conv2(batch_.xn, batch_.dyn, 4LL * groups, D.base_f, batch_.bh, R, N, c_.conv_group, s, &segs);
        wg::pack(batch_.bh, N, N, R, batch_.act, s);
        swiglu_mlp(D, batch_.act, batch_.tmp, R, lane_[0].ws, batch_.act_h, batch_.g, batch_.u, batch_.h, s);
        kernels::dyn_conv2(batch_.tmp, batch_.dyn + 2 * groups, 4LL * groups, D.base_f + 2 * N, batch_.bh, R, N, c_.conv_group,
                           s, &segs);
        kernels::add_scaled(batch_.x, batch_.bh, nullptr, (int64_t) R * N, s);
    }

    // Norm and pack each slot's draft rows contiguously so sel_h and q80_screen_topk batch across slots.
    int off_d[kBatchSlots + 1] = {};
    for (int i = 0; i < count; ++i) {
        const int d1 = batch_.d1[i];
        wg::norm_pack(batch_.x + (size_t) (i * B + 1) * N, norm_, c_.eps, N, d1,
                      (uint8_t*) batch_.act + (size_t) off_d[i] * N * 2,
                      batch_.xn + (size_t) off_d[i] * N, s);
        off_d[i + 1] = off_d[i] + d1;
    }
    const int total_d = off_d[count];
    kernels::native_quantize_q8_1(batch_.xn, batch_.hq, (int) N, total_d, s);
    {
        const Mat m[1] = {sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {batch_.selh};
        gemm_mat(m, r, y, 1, N, batch_.act, total_d, lane_[0].ws, s);
    }
    const size_t q8_row = kernels::native_q8_1_bytes((int) N, 1);
    for (int c0 = 0; c0 < total_d; c0 += kTopColsMax) {
        const int nc = std::min(kTopColsMax, total_d - c0);
        const void* hqc = (const uint8_t*) batch_.hq + (size_t) c0 * q8_row;
        float* lpc = batch_.lp + (size_t) c0 * kernels::kLogprobStride;
        if (screen_ != nullptr) {
            kernels::q80_screen_topk(screen_, head_->weights(), hqc, (int) N, n_vocab_, nc, c_.top_k, screen_scr_, lpc,
                                     kernels::kLogprobStride, s);
        } else {
            kernels::native_mmvq(head_->type(), head_->weights(), hqc, batch_.logits, (int) N, (int) n_vocab_, nc, s);
            kernels::row_logprobs(batch_.logits, nc, (int) n_vocab_, picks_, c_.top_k, lpc, batch_.lp_scr, s);
        }
    }
    kernels::CandidateDraw draw;
    for (int i = 0; i < count; ++i) {
        kernels::candidate_path(batch_.lp + (size_t) off_d[i] * kernels::kLogprobStride, kernels::kLogprobStride, c_.top_k,
                                batch_.selh + (size_t) off_d[i] * c_.rank, pred_, succ_, c_.rank, batch_.tok + i * B,
                                batch_.d1[i], batch_.ids + i * B, batch_.conf + i * B, draw, s);
    }
    cudaMemcpyAsync(batch_.h_ids, batch_.ids, (size_t) R * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(batch_.h_conf, batch_.conf, (size_t) R * 4, cudaMemcpyDeviceToHost, s);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: batched draft failed on the device"; return false; }
    batch_.n = count;
    batch_.synced = false;
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

int Dflash2Drafter::take_batch(int slot_idx, cudaStream_t s, int32_t* ids, float* conf, int max_n) {
    if (slot_idx < 0 || slot_idx >= batch_.n) return 0;
    if (batch_.n == 1) return take(s, ids, conf, max_n);
    if (!batch_.synced) {
        (void) stream_sync(s, lazy_wait_, 50.0);
        batch_.synced = true;
    }
    const int B = c_.block;
    const int n = std::min(batch_.d1[slot_idx], max_n);
    std::copy(batch_.h_ids + slot_idx * B, batch_.h_ids + slot_idx * B + n, ids);
    std::copy(batch_.h_conf + slot_idx * B, batch_.h_conf + slot_idx * B + n, conf);
    return n;
}

}  // namespace basalt::core
