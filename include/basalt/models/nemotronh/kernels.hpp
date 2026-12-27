// include/basalt/models/nemotronh/kernels.hpp - the Nemotron-H (Cascade-3) CUDA kernels: Mamba-2 (causal conv1d + SiLU,
// register-resident FP32 SSM scan, gated group RMSNorm), NoPE GQA attention (FP16 and per-head scaled INT8/FP8 KV caches,
// split-K decode and flash prompt on FP16 tensor cores), and the glue between dense and MoE products.
//
// All activations are fp32 rows ([rows][width], row-major) and every pointer is device memory unless a comment says
// otherwise. A row's result never depends on how many rows share its call or where it sits among them. `stream` may be
// null (the call then synchronises).
#pragma once

#include "basalt/kernels/window_segs.hpp"
#include "basalt/model/batch_rows.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::nemotronh {

constexpr int kRows = 16;          ///< rows of one batch segment (and off-card decode window)
constexpr int kLoneRows = 64;      ///< widest lone decode window when all experts are resident
constexpr int kBatchRows = 64;     ///< widest batch window across sessions
constexpr int window_rows(int sessions, bool wide) {
    return wide ? kLoneRows : model::batch_window_rows(sessions, kRows, kRows);
}
constexpr int kMaxHeads = 64;      ///< maximum attention query heads
constexpr int kMaxGroup = 16;      ///< maximum attention query heads per KV head
constexpr int kMoePairs = 128;     ///< maximum (row, slot) pairs per off-card decode window (kRows * k)

// ---- Mamba-2 ----------------------------------------------------------------------------------------------------------

struct MambaShape {
    int n_heads = 64;
    int head_dim = 64;
    int n_groups = 8;
    int d_state = 128;
    int conv_kernel = 4;

    int d_inner() const { return n_heads * head_dim; }
    int group_state() const { return n_groups * d_state; }
    int conv_dim() const { return d_inner() + 2 * group_state(); }
    int group_size() const { return d_inner() / n_groups; }
    int in_cols() const { return d_inner() + conv_dim(); }   ///< [gate | xBC] rows of mamba_in
    size_t ssm_floats() const { return (size_t) n_heads * (size_t) head_dim * (size_t) d_state; }
    size_t conv_state_floats() const { return (size_t) (conv_kernel - 1) * (size_t) conv_dim(); }
};

/// Causal depthwise 1D convolution over xBC_raw (rows at proj + r * ld_proj + xbc_off, width s.conv_dim()) using history
/// `state` ([conv_kernel - 1][conv_dim], oldest first, left untouched), adding `bias` (optional) and applying SiLU into
/// `out` ([rows][conv_dim]). With `in_copy`, the raw inputs are also copied there ([rows][conv_dim]).
void mamba2_conv_silu(const float* proj, int64_t ld_proj, int64_t xbc_off, const float* w, const float* bias,
                      const float* state, int rows, const MambaShape& s, float* out, float* in_copy, void* stream);

/// Advances `layers` layers' convolution states ([layers][conv_kernel - 1][conv_dim], oldest first) by `rows` raw inputs
/// at `in + layer * in_stride + r * ld_in`. Safe in-place on `state`.
void mamba2_conv_commit(const float* in, int64_t ld_in, int64_t in_stride, float* state, int layers, int rows,
                        const MambaShape& s, void* stream);

/// Register-resident FP32 SSM scan over `rows` consecutive steps from `ssm_in` ([n_heads][head_dim][d_state]) into
/// `ssm_out` (may alias `ssm_in`). `xbc` is [rows][conv_dim] ([x | B | C] after conv+SiLU), `dt_raw` is [rows][n_heads],
/// `A` is precomputed -exp(A_log) [n_heads], `dt_bias` and `D` are [n_heads]. Writes `out` ([rows][d_inner]) when non-null.
void mamba2_scan(const float* xbc, const float* dt_raw, const float* A, const float* dt_bias, const float* D,
                 const float* ssm_in, float* ssm_out, int rows, const MambaShape& s, float* out, void* stream);

/// mamba2_scan for the many rows of a prompt chunk: the same bits, less work a row. `steps` is scratch of [rows][n_heads][2]
/// floats, `out` is always written.
void mamba2_scan_rows(const float* xbc, const float* dt_raw, const float* A, const float* dt_bias, const float* D,
                      const float* ssm_in, float* ssm_out, int rows, const MambaShape& s, float* steps, float* out,
                      void* stream);

/// Gated group RMSNorm with norm_before_gate = false: u = y * silu(gate), then RMSNorm per group of s.group_size() with
/// `eps`, multiplied by `w` [d_inner]. `gate` has row stride `ld_gate`. Writes FP32 `out` and/or wgemm BF16 `act`.
void mamba2_gated_group_rmsnorm(const float* y, const float* gate, int64_t ld_gate, const float* w, float eps,
                                int rows, const MambaShape& s, float* out, void* act, void* stream);

/// Per-segment Mamba-2 buffers for a batched decode window (layer 0 pointers; MambaOff adds a layer's offset). `rec`: the rows a
/// session records of a window (NemotronHModel::rec_rows: 64, or 16 with experts off the card), at least the segment's.
struct MambaSeg {
    const float* conv_state = nullptr;   ///< [n_mamba][conv_kernel - 1][conv_dim]
    float* rec_in = nullptr;             ///< [n_mamba][rec][conv_dim]
    float* rec_conv = nullptr;           ///< [n_mamba][rec][conv_dim]
    float* rec_dt = nullptr;             ///< [n_mamba][rec][n_heads]
    const float* ssm = nullptr;          ///< [n_mamba][n_heads][head_dim][d_state]
    float* ssm_win = nullptr;            ///< [n_mamba][n_heads][head_dim][d_state]
    int row0 = 0, rows = 0;
    uint16_t* taps = nullptr;            ///< the session's kept rows for its drafter (tap_rows), null without one
};
struct MambaOff {
    int64_t conv_state = 0;
    int64_t rec_conv = 0;
    int64_t rec_dt = 0;
    int64_t ssm = 0;
};

/// Batched conv+SiLU + dt_raw recording for each segment in `segs[0..nseg)`. Bitwise identical to per-segment calls.
void mamba2_conv_silu_segs(const float* proj, int64_t ld_proj, int64_t xbc_off, const float* w, const float* bias,
                           const float* dt_in, const MambaShape& s, const MambaSeg* segs, int nseg,
                           const MambaOff& off, int max_seg_rows, void* stream);

/// Batched SSM scan over each segment's recorded conv/dt rows from `ssm` to `ssm_win`, writing outputs at `out + row0 * d_inner`.
void mamba2_scan_segs(const float* A, const float* dt_bias, const float* D, const MambaShape& s,
                      const MambaSeg* segs, int nseg, const MambaOff& off, float* out, void* stream);

// ---- NoPE GQA Attention -----------------------------------------------------------------------------------------------

struct AttnShape {
    int n_head = 32;
    int n_kv = 2;
    int hd = 128;
};

/// KV cache storage format: exact FP16, per-(cell, head) symmetric INT8 + FP32 scale, or per-(cell, head) E4M3 + FP32 scale.
enum class KvType : int { F16 = 0, Int8 = 1, F8 = 2 };

/// Bytes of one (position, kv_head) entry in K or V (16-byte aligned for cp.async).
#if defined(__CUDACC__)
__host__ __device__
#endif
inline int kv_head_bytes(KvType t, int hd) {
    return t == KvType::F16 ? hd * 2 : ((hd + 4 + 15) & ~15);
}

/// One conversation's K and V caches of an attention layer.
struct SegKv {
    void* k = nullptr;
    void* v = nullptr;
    int64_t cap = 0;
    int64_t cs = 0, vcs = 0;   ///< bytes from one position's cell to the next (0: packed [cap][n_kv][hb])
};

#if defined(__CUDACC__)
__host__ __device__
#endif
inline int64_t kv_head_byte_off(int64_t cs, int64_t cell, int n_kv, int h, int hb) {
    return cs ? cell * cs + (int64_t) h * hb : (cell * n_kv + h) * hb;
}

struct KvSegs {
    basalt::kernels::WindowSegs at;
    SegKv c[basalt::kernels::kWindowSegsMax];
};

/// Stores raw (NoPE, unnormed) K and V projections into the cache cells at `pos[0..rows)`.
struct KvWrite {
    const float* k = nullptr;
    const float* v = nullptr;
    int64_t ldk = 0, ldv = 0;
    const int32_t* pos = nullptr;
    AttnShape sh;
    KvType kv_type = KvType::F16;
    KvSegs kv;
};
void attn_store_kv(const KvWrite& w, int rows, void* stream);

/// Split-K NoPE GQA decode attention over keys [0..pos[r]] with scale 1 / sqrt(hd), softmax in fp32.
struct AttnDecode {
    const float* q = nullptr;        ///< [rows][n_head][hd], row stride ldq (or n_head * hd when 0)
    int64_t ldq = 0;
    const int32_t* pos = nullptr;
    AttnShape sh;
    KvType kv_type = KvType::F16;
    KvSegs kv;
    int64_t max_keys = 0;
    float* scratch = nullptr;        ///< attn_scratch_floats
    float* out = nullptr;            ///< [rows][n_head][hd]
    void* act = nullptr;             ///< non-null: writes wgemm BF16 rows instead of `out`
};
size_t attn_scratch_floats(int rows, int n_head, int hd);
void attn_decode(const AttnDecode& a, int rows, void* stream);

/// Causal flash NoPE GQA prompt attention for `rows` consecutive positions starting at `pos0`, reading cached K/V [0..pos0+rows-1].
struct AttnPrompt {
    const float* q = nullptr;        ///< [rows][n_head][hd]
    int64_t pos0 = 0;
    AttnShape sh;
    KvType kv_type = KvType::F16;
    SegKv kv;
    float* out = nullptr;            ///< [rows][n_head][hd]
};
void attn_prompt(const AttnPrompt& a, int rows, void* stream);
/// The same over cells of any format, a barrier a tile of 16 keys: what attn_prompt runs for int8 and fp8 cells. Over fp16
/// cells it gives the same bits in about 1.6 times the time.
void attn_prompt_cells(const AttnPrompt& a, int rows, void* stream);

// ---- Glue & MoE off-card hand-off -------------------------------------------------------------------------------------

/// out[r] = bf16_to_f32(table[tokens[r]]) (table may be mapped host memory).
void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream);

/// RMSNorm(x, w, eps) -> fp32 `xn` (optional), wgemm BF16 `act` (optional), and q8_1 blocks `xq` (optional) in one launch.
void moe_norm_pack(const float* x, const float* w, float eps, int rows, int width, float* xn, void* act, void* xq,
                   void* stream);

/// y[i] = max(x[i], 0)^2 over `n` elements (may run in place).
void relu2_f32(const float* x, int64_t n, float* y, void* stream);

/// act[r][c] = bf16(max(x[r][c], 0)^2) for wgemm BF16 input.
void relu2_pack(const float* x, int rows, int64_t width, void* act, void* stream);

/// x[r][c] += (shared ? shared[r][c] : 0) + (experts ? sum_{s=0..k-1} weights[r*k+s] * experts[(r*k+s)*width + c] : 0).
void moe_combine_add(float* x, const float* shared, const float* experts, const float* weights, int rows, int k,
                     int width, void* stream);

// ---- The drafter's hand-off (src/models/nemotronh/drafter.hpp) --------------------------------------------------------

/// Keeps each row for a drafter as bf16: x[r][0..width) at store + (pos[r] % slots) * ld + col, or in a batch window
/// (`nseg` > 0, `segs` on the device) in the store of the row's segment (MambaSeg::taps; null: not kept). The last columns
/// (fewer than `width` left behind them in a store's row) zero those left.
void tap_rows(const float* x, int rows, int width, const int32_t* pos, uint16_t* store, int64_t ld, int64_t col, int slots,
              const MambaSeg* segs, int nseg, void* stream);

/// `n` kept rows from position *first (device) on, side by side: out[i] = store[(*first + i) % slots], `ld` values each.
void tap_gather(const uint16_t* store, int64_t ld, int slots, const int32_t* first, int n, uint16_t* out, void* stream);

/// act[r][c] = bf16(x[r][c]) for c < cols, 0 up to K: rows for a product of a matrix stored with K columns, its own `cols`.
void pack_padded(const float* x, int rows, int cols, int K, void* act, void* stream);

/// kernels::dyn_conv2 of one block's rows as such rows: act[t][c] its bf16 values for c < H, 0 up to K.
void dyn_conv2_padded(const float* x, const float* dyn, int64_t ld_dyn, const float* base, void* act, int T, int H, int K, int group,
                      void* stream);

/// out[i] = {pos0 + i, pos0 + i, pos0 + i} for n rows (a rope's positions).
void position_rows(int32_t pos0, int n, int32_t* out, void* stream);

/// Doorbell for off-card routed experts (mapped host memory).
struct MoeBell {
    alignas(64) uint32_t ring;
    uint32_t ticket;
    alignas(64) uint32_t done;
    uint32_t abort;
};

/// Publishes choices and already-normed inputs `xn` for rows that touch any off-card expert (tab[e] == 0).
void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* xn, int width,
              int layer, float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream);

/// Copies host-computed expert rows into `out` once `bell->done == *seq`.
void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out,
               int width, MoeBell* bell, const uint32_t* seq, void* stream);

}  // namespace basalt::models::nemotronh
