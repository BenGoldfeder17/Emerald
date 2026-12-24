#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::gdn(const core::LayerView& v) {
    // ======================= GDN =======================
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    float* state = ss.gdn_state + (size_t) (cur->gdn_slot - ss.gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    // the BF16 product rows (qkv, z, out) take no LoRA here
    if (!no_lora(core::kLoopQkv) || !no_lora(core::kLoopZ) || !no_lora(core::kLoopOut)) return false;
    // qkv and z leave the product as BF16 rows (the int8 tensor cores' or, for native Q6_K blocks, the FP16 product's)
    if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, m.qkv}, {"attn_gate.weight", wg, m.z}},
                    err, i8::Epilogue::StoreBF16))
        return false;
    using basalt::models::qwen4exp::Proj;
    const int64_t l = v.layer();
    adapt(l, {{Proj::Qkv, m.qkv, C}, {Proj::Z, m.z, ZV}}, m.mixed_h);
    if (wa->i8 == nullptr && wb->i8 == nullptr && wa->kind == core::WeightKind::Bf16InF32 &&
        wb->kind == core::WeightKind::Bf16InF32 && wa->data && wb->data) {
        // alpha and beta over the same rows: one launch reads them once
        const Gemm::BF16Seg segs[2] = {{(const uint16_t*) wa->data, m.ab, wa->ne1 > 0 ? wa->ne1 : 1, 2 * HV},
                                       {(const uint16_t*) wb->data, m.ab + HV, wb->ne1 > 0 ? wb->ne1 : 1, 2 * HV}};
        m.gemm.bf16_multi(m.mixed_bf, segs, 2, T, wa->ne0);
    } else {
        if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
        if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    }
    if (!lora(core::kLoopA, m.mixed, N, m.ab, 2 * HV) || !lora(core::kLoopB, m.mixed, N, m.ab + HV, 2 * HV)) return false;
    adapt(l, {{Proj::Alpha, m.ab, 2 * HV}, {Proj::Beta, m.ab + HV, 2 * HV}}, m.mixed_h, true);
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, (int) HV);
    const basalt::kernels::GdnGate act = g.gdn_gate_silu ? basalt::kernels::GdnGate::Silu : basalt::kernels::GdnGate::Sigmoid;
    const int64_t K = HV * g.ssm_state_size;
    // the rule carries its state in FP32 from packet to packet, so a chunk run in pieces of whole packets writes the same rows
    const auto recur = [&](auto rows) { return in_pieces(kept, T, rows, [&](const KeptRow& k) { return keep_gdn(k, state); }); };
    if (!g.native_dense) {
        // the norm writes ssm_out's int8 activations into the bound plane; under TP each token's scale is the full
        // row's (both ranks' heads), and the product's FP32 partial goes to the all-reduce (two cards read whole chunks)
        int8_t* const codes = (int8_t*) m.gemm.i8_plane();
        float* const scales = i8::plane_scales(codes, T, K);
        uint16_t* const yh = adapted(l, Proj::Out) ? m.yn : nullptr;
        basalt::kernels::GdnRowAmaxHook hook;
        if (m.tp_sync != nullptr) {
            hook.buf = m.tp_amax;
            hook.rank = m.tp_sync->rank;
            hook.user = (void*) m.tp_sync;
            hook.exchange = tp_amax_exchange;
            basalt::kernels::gdn_row_amax_hook(&hook);
        }
        const bool ran = recur([&](int64_t a, int64_t n) {
            gdn_recurrence_bf16(state, conv, m.qkv + a * C, (const float*) wc->data, m.gate + a * HV, m.beta + a * HV,
                                m.z + a * K, (const float*) wnm->data, EPS, m.gdn_work, m.y + a * K, n, m.cs, act, nullptr,
                                nullptr, nullptr, nullptr, (int) HV, codes + a * K, scales + a, yh != nullptr ? yh + a * K : nullptr);
        });
        if (m.tp_sync != nullptr) basalt::kernels::gdn_row_amax_hook(nullptr);
        if (!ran) return false;
        if (!defer_output(wo) && !dense_proj(m.gemm, false, v, nullptr, T, {{"ssm_out.weight", wo, out_rows()}}, err, out_epi()))
            return false;
    } else {
        // native GGUF blocks: the norm's BF16 rows as the FP16 rows of the dequantized product
        if (!recur([&](int64_t a, int64_t n) {
                gdn_recurrence_bf16(state, conv, m.qkv + a * C, (const float*) wc->data, m.gate + a * HV, m.beta + a * HV,
                                    m.z + a * K, (const float*) wnm->data, EPS, m.gdn_work, m.y + a * K, n, m.cs, act, nullptr,
                                    nullptr, nullptr, nullptr, (int) HV, nullptr, nullptr, m.yn + a * K);
            })) return false;
        if (!dense_proj(m.gemm, true, v, m.yn, T, {{"ssm_out.weight", wo, out_rows()}}, err, out_epi()))
            return false;
    }
    adapt(l, {{Proj::Out, m.bo, N}}, m.yn);
    return true;
}

}  // namespace basalt::prefill
