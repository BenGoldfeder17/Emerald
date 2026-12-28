// src/models/nemotronh/prompt.cpp - see prompt.hpp.
#include "models/nemotronh/prompt.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/prefill/fp8_gemm.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "models/nemotronh/drafter.hpp"
#include "models/nemotronh/experts.hpp"
#include "models/nemotronh/model.hpp"

#include <algorithm>
#include <limits>

namespace basalt::models::nemotronh {

namespace bk = basalt::kernels;
namespace fp8 = basalt::prefill::fp8;
namespace fp4 = basalt::prefill::fp4;

struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += std::max<size_t>(n * sizeof(T), 16);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g) {
    const size_t C = kChunk;
    const size_t E = (size_t) g.n_embd;
    const size_t m_in = g.n_mamba > 0 ? (size_t) g.mamba.in_cols() : 0;
    const size_t m_cd = g.n_mamba > 0 ? (size_t) g.mamba.conv_dim() : 0;
    const size_t m_di = g.n_mamba > 0 ? (size_t) g.mamba.d_inner() : 0;
    const size_t qd = g.n_attn > 0 ? (size_t) g.attn.n_head * (size_t) g.attn.hd : 0;
    const size_t kd = g.n_attn > 0 ? (size_t) g.attn.n_kv * (size_t) g.attn.hd : 0;
    const size_t ffn = (size_t) std::max(g.n_ff_shared, g.n_ff);

    io_ = c.take<int32_t>(2 * C);
    x_ = c.take<float>(C * E);
    xn_ = c.take<float>(C * E);
    mlp_ = c.take<float>(C * E);

    const size_t proj_w = std::max<size_t>({m_in, qd, ffn, 1});
    proj_ = c.take<float>(C * proj_w);
    if (g.n_mamba > 0) {
        xbc_ = c.take<float>(C * m_cd);
        dt_ = c.take<float>(C * (size_t) g.mamba.n_heads);
        steps_ = c.take<float>(2 * C * (size_t) g.mamba.n_heads);
    }
    const size_t y_w = std::max<size_t>({m_di, qd, 1});
    mamba_y_ = c.take<float>(C * y_w);
    if (g.n_attn > 0) {
        k_ = c.take<float>(C * kd);
        v_ = c.take<float>(C * kd);
    }
    const size_t act_cols = std::max<size_t>({E, m_di, qd, ffn});
    act_ = c.take<uint8_t>(fp8::act_bytes((int64_t) C, (int64_t) act_cols));
    if (g.draft.layers > 0) taps_ = c.take<uint16_t>(C * (size_t) draft_tap_width(g));

    if (!g.moe()) return;
    const size_t NE = (size_t) g.n_expert;
    const size_t P = C * (size_t) g.n_used;
    const size_t Fe = (size_t) g.n_ff_exp;
    tabs_ = c.take<unsigned long long>((size_t) g.n_moe * NE);
    rlog_ = c.take<float>(C * NE);
    rw_ = c.take<float>(P);
    ids_ = c.take<int32_t>(P);
    bounds_ = c.take<int32_t>(NE + 1);
    tile_off_ = c.take<int32_t>(NE + 1);
    blk_off_ = c.take<int32_t>(NE + 1);
    tok_ = c.take<int32_t>(P);
    dst_ = c.take<int32_t>(P);
    exp_ = c.take<int32_t>(P);
    sort_scr_ = c.take<uint8_t>(bk::moe_sort_scratch((int) P, (int) NE));
    a4x_ = c.take<uint8_t>(fp4::token_bytes((int64_t) C, 2 * (int64_t) E));
    gsx_ = c.take<float>(C);
    a4h_ = c.take<uint8_t>(fp4::a4_bytes((int64_t) P, 2 * (int64_t) Fe, (int) NE));
    gsh_ = c.take<float>(fp4::scale_count((int64_t) P, (int) NE));
    h_ = c.take<float>(P * Fe);
    ex_ = c.take<float>(P * E);
}

uint64_t PromptPath::bytes(const Geometry& g) {
    PromptPath p;
    Carve c;
    p.layout(c, g);
    return c.at;
}

PromptPath::~PromptPath() {
    end();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1]})
        if (e) cudaEventDestroy(e);
    if (copy_) cudaStreamDestroy(copy_);
    if (staged_) cudaEventDestroy(staged_);
    if (io_h_) cudaFreeHost(io_h_);
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const NemotronHModel& m, std::string& err) {
    m_ = &m;
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&copied_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&copied_[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&done_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&done_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    Carve c;
    layout(c, m.geo());
    if (cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of device memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m.geo());
    return true;
}

bool PromptPath::begin(cudaStream_t st, std::string& err) {
    const NemotronHModel& m = *m_;
    const Geometry& g = m.geo();
    core::ExpertTier* tier = m.tier();
    if (!tier) return true;
    if (!m.experts()->prompt_begin(st, err)) return false;
    if (m.stage_experts() > 0) tier->shrink();
    tier->settle();
    const int NE = g.n_expert;
    ram_.assign((size_t) g.n_moe, {});
    int most = 0;
    for (int mi = 0; mi < g.n_moe; ++mi) {
        int n = 0;
        for (int e = 0; e < NE; ++e) n += tier->locate(mi, e).dev == nullptr;
        most = std::max(most, n);
    }
    if (most > m.stage_experts()) {
        if (m.stage_experts() > 0) tier->grow();
        err = "the prompt's staging holds " + std::to_string(m.stage_experts()) + " experts a layer, a layer has " +
              std::to_string(most) + " off the card";
        return false;
    }
    if (most > 0) {
        stage_n_ = most;
        const size_t sz = 2 * (size_t) most * m.stage_slot() + 4096;
        if (cudaMalloc((void**) &staging_, sz) != cudaSuccess || cudaMemset(staging_, 0, sz) != cudaSuccess) {
            cudaGetLastError();
            if (staging_) {
                cudaFree(staging_);
                staging_ = nullptr;
            }
            stage_n_ = 0;
            if (m.stage_experts() > 0) tier->grow();
            err = "no device memory for prompt expert staging (" + std::to_string(sz >> 20) + " MiB)";
            return false;
        }
    }
    compute_ = st;
    began_ = true;
    std::vector<unsigned long long> tab((size_t) g.n_moe * (size_t) NE);
    for (int mi = 0; mi < g.n_moe; ++mi) {
        const size_t blob_b = m.pack().experts[(size_t) mi].blob_bytes;
        int k = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source s = tier->locate(mi, e);
            if (s.dev) {
                tab[(size_t) mi * (size_t) NE + (size_t) e] = (unsigned long long) s.dev;
                continue;
            }
            tab[(size_t) mi * (size_t) NE + (size_t) e] =
                (unsigned long long) (staging_ + ((size_t) (mi & 1) * (size_t) stage_n_ + (size_t) k) * m.stage_slot());
            ram_[(size_t) mi].push_back({k++, tier->host_blob(mi, e), blob_b});
        }
    }
    if (cudaMemcpyAsync(tabs_, tab.data(), tab.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        end();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    return true;
}

void PromptPath::end() {
    if (!began_) return;
    began_ = false;
    const cudaStream_t compute = compute_;
    compute_ = nullptr;
    if (staging_) {
        cudaStreamSynchronize(compute);
        if (copy_) cudaStreamSynchronize(copy_);
        cudaFree(staging_);
        staging_ = nullptr;
        stage_n_ = 0;
    }
    if (m_->stage_experts() > 0) m_->tier()->grow();
}

void PromptPath::issue(int m_idx) {
    const int b = m_idx & 1;
    cudaStreamWaitEvent(copy_, done_[b], 0);
    for (const Staged& x : ram_[(size_t) m_idx]) {
        cudaMemcpyAsync(staging_ + ((size_t) b * (size_t) stage_n_ + (size_t) x.k) * m_->stage_slot(),
                        x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
    }
    cudaEventRecord(copied_[b], copy_);
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches,
                       float* ssm_state, float* conv_state, bool keep, cudaStream_t st) {
    compute_ = st;
    const NemotronHModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const float eps = g.rms_eps;
    stage(tokens, rows, pos0, st);
    const int32_t* pos = io_ + kChunk;
    embed_rows(m.embedding(), io_, rows, E, x_, st);

    if (staging_)
        for (int mi = 0; mi < std::min(2, g.n_moe); ++mi) issue(mi);

    for (int l = 0; l < g.n_layers; ++l) {
        const LayerWeights& w = m.layer(l);
        if (w.kind == LayerKind::Mamba) {
            const MambaShape& ms = g.mamba;
            const int mi = w.kind_idx;
            fp8::rms_norm_quantize(x_, w.norm, eps, rows, E, act_, xn_, st);
            fp8::gemm(w.mamba_in.w, ms.in_cols(), E, w.mamba_in.scale, act_, rows, proj_, ms.in_cols(), fp8::Epilogue::Store, st);
            bk::bf16_rows_dot(xn_, w.mamba_dt, dt_, rows, ms.n_heads, E, st);
            float* cs = conv_state + (size_t) mi * ms.conv_state_floats();
            float* ss = ssm_state + (size_t) mi * ms.ssm_floats();
            mamba2_conv_silu(proj_, ms.in_cols(), ms.d_inner(), w.conv_w, w.conv_b, cs, rows, ms, xbc_, nullptr, st);
            mamba2_conv_commit(proj_ + ms.d_inner(), ms.in_cols(), 0, cs, 1, rows, ms, st);
            mamba2_scan_rows(xbc_, dt_, w.ssm_a, w.dt_bias, w.ssm_d, ss, ss, rows, ms, steps_, mamba_y_, st);
            mamba2_gated_group_rmsnorm(mamba_y_, proj_, ms.in_cols(), w.ssm_norm, eps, rows, ms, mamba_y_, nullptr, st);
            fp8::quantize(mamba_y_, rows, ms.d_inner(), ms.d_inner(), act_, st);
            fp8::gemm(w.mamba_out.w, E, ms.d_inner(), w.mamba_out.scale, act_, rows, x_, E, fp8::Epilogue::Add, st);
        } else if (w.kind == LayerKind::Attn) {
            const AttnShape& as = g.attn;
            const int64_t qd = (int64_t) as.n_head * as.hd;
            const int64_t kd = (int64_t) as.n_kv * as.hd;
            const int ai = w.kind_idx;
            fp8::rms_norm_quantize(x_, w.norm, eps, rows, E, act_, nullptr, st);
            const fp8::Segment qkv[3] = {{w.q.w, qd, w.q.scale, proj_, qd},
                                         {w.k.w, kd, w.k.scale, k_, kd},
                                         {w.v.w, kd, w.v.scale, v_, kd}};
            fp8::gemm_segmented(qkv, 3, E, act_, rows, fp8::Epilogue::Store, st);
            KvWrite kw;
            kw.k = k_; kw.v = v_; kw.ldk = kd; kw.ldv = kd; kw.pos = pos;
            kw.sh = as; kw.kv_type = m.kv_type(); kw.kv.c[0] = caches[(size_t) ai];
            attn_store_kv(kw, rows, st);
            AttnPrompt ap;
            ap.q = proj_; ap.pos0 = pos0; ap.sh = as; ap.kv_type = m.kv_type();
            ap.kv = caches[(size_t) ai]; ap.out = mamba_y_;
            attn_prompt(ap, rows, st);
            fp8::quantize(mamba_y_, rows, qd, qd, act_, st);
            fp8::gemm(w.o.w, E, qd, w.o.scale, act_, rows, x_, E, fp8::Epilogue::Add, st);
        } else if (w.kind == LayerKind::Moe) {
            const int mi = w.kind_idx;
            const int NE = g.n_expert, k = g.n_used, Fe = g.n_ff_exp, P = rows * k;
            fp8::rms_norm_quantize(x_, w.norm, eps, rows, E, act_, xn_, st);
            // Shared expert
            fp8::gemm(w.shared_up.w, g.n_ff_shared, E, w.shared_up.scale, act_, rows, proj_, g.n_ff_shared, fp8::Epilogue::Store, st);
            relu2_f32(proj_, (int64_t) rows * g.n_ff_shared, proj_, st);
            fp8::quantize(proj_, rows, g.n_ff_shared, g.n_ff_shared, act_, st);
            fp8::gemm(w.shared_down.w, E, g.n_ff_shared, w.shared_down.scale, act_, rows, mlp_, E, fp8::Epilogue::Store, st);
            // Routed experts
            bk::f32_rows_dot(xn_, w.router, rlog_, rows, NE, E, st);
            bk::RouterArgs ra;
            ra.n_expert = NE; ra.n_embd = E; ra.k = k;
            ra.weight_scale = g.routed_scale;
            ra.gate = bk::RouterGate::Sigmoid;
            bk::router_select(rlog_, w.router_bias, rows, ra, ids_, rw_, st);
            bk::moe_sort(ids_, rows, k, NE, sort_scr_, bounds_, tok_, dst_, exp_, st);
            const unsigned long long* blobs = tabs_ + (size_t) mi * (size_t) NE;
            if (staging_) cudaStreamWaitEvent(st, copied_[mi & 1], 0);
            bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, Fe);
            bk::native_expert_gateless(L, std::numeric_limits<float>::infinity());
            fp4::plan_blocks(bounds_, NE, tile_off_, blk_off_, st);
            fp4::quantize_tokens(xn_, rows, E, E, a4x_, gsx_, st, true);
            fp4::Product up;
            up.blobs = blobs; up.blk_off = blk_off_; up.blocks = fp4::max_blocks(P, NE); up.n = NE;
            up.w_rows = Fe; up.w_cols = E; up.a4 = a4x_; up.gs = gsx_; up.bounds = bounds_;
            up.ids = tok_; up.tokens = rows;
            up.relu2 = true; up.tail_off = L.bytes - 16; up.dst = h_; up.ld_dst = Fe; up.two = true;
            fp4::run(up, st);
            fp4::quantize(h_, nullptr, bounds_, tile_off_, NE, a4h_, gsh_, Fe, Fe, P, st, true);
            fp4::Product dn = up;
            dn.relu2 = false; dn.ids = nullptr; dn.w_off = L.down_off; dn.w_rows = E; dn.w_cols = Fe;
            dn.a4 = a4h_; dn.gs = gsh_; dn.tile_off = tile_off_; dn.dst = ex_; dn.dst_ids = dst_; dn.ld_dst = E;
            fp4::run(dn, st);
            if (staging_) {
                cudaEventRecord(done_[mi & 1], st);
                if (mi + 2 < g.n_moe) issue(mi + 2);
            }
            moe_combine_add(x_, mlp_, ex_, rw_, rows, k, E, st);
        } else {
            fp8::rms_norm_quantize(x_, w.norm, eps, rows, E, act_, nullptr, st);
            fp8::gemm(w.mlp_up.w, g.n_ff, E, w.mlp_up.scale, act_, rows, proj_, g.n_ff, fp8::Epilogue::Store, st);
            relu2_f32(proj_, (int64_t) rows * g.n_ff, proj_, st);
            fp8::quantize(proj_, rows, g.n_ff, g.n_ff, act_, st);
            fp8::gemm(w.mlp_down.w, E, g.n_ff, w.mlp_down.scale, act_, rows, x_, E, fp8::Epilogue::Add, st);
        }
        for (size_t j = 0; keep && j < g.draft.taps.size(); ++j)
            if (g.draft.taps[j] == l) tap_rows(x_, rows, E, pos, taps_, draft_tap_width(g), (int64_t) j * E, kChunk, nullptr, 0, st);
    }
}

const uint16_t* PromptPath::kept(int64_t pos) const { return taps_ + (size_t) (pos % kChunk) * (size_t) draft_tap_width(m_->geo()); }

}  // namespace basalt::models::nemotronh
