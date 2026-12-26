// src/models/nemotronh/session_forward.cpp - Nemotron-H decode & batch window forward pass, graph capture, and sampling.
#include "models/nemotronh/session_internal.hpp"

#include "basalt/core/device_take.hpp"

#include <chrono>

namespace basalt::models::nemotronh {

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

int64_t Session::full_keys_of(int64_t last) {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return k;
}

int64_t Session::stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions, int& slot_out) {
    const int slot = (int) (stage_n_++ % kStage);
    slot_out = slot;
    core::window_sync::host_sync(stage_ev_[slot]);
    const int R = sh_->R;
    int32_t* io = io_h_ + (size_t) slot * 2 * kBatchRows;
    int64_t last = 0;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[R + i] = positions ? positions[i] : (int32_t) (pos0 + i);
        last = std::max<int64_t>(last, io[R + i]);
    }
    cudaMemcpyAsync(sh_->io, io, (size_t) 2 * (size_t) R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
    return full_keys_of(last);
}

bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err) {
    tap_begin(pos0, rows);
    TierExperts* ex = m_.experts();
    if (ex && !ex->begin_window(stream_, err)) return false;
    const bool ok = launch_window(tokens, rows, pos0, head, err);
    if (ex) {
        ex->issue_copies();
        ex->end_window(rows, stream_);
    }
    return ok && (!ex || !ex->failed(err));
}

bool Session::launch_window(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err) {
    int slot = 0;
    const int64_t keys = stage(tokens, rows, pos0, nullptr, slot);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
    cudaError_t refused = cudaSuccess;   // why a graph's step did not run
    if (const core::CapturedGraph* g = graphs_.find(key)) {
        if (g->launch(stream_, err, &refused)) return check(err);
    } else if (direct_.insert(key).second || nocapture_.count(key) != 0) {   // a shape's first window runs direct
        window_cold_ = true;
        body(rows, head, keys, logits_);
        return check(err);
    } else {
        const auto t0 = std::chrono::steady_clock::now();
        graphs_.make_room();
        core::CapturedGraph gr;
        bool ok = gr.begin(stream_, err);
        if (ok) {
            body(rows, head, keys, logits_);
            ok = gr.end(stream_, err);
        }
        if (!ok) {
            refused = gr.status();
        } else {
            capture_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (graphs_.insert(key, std::move(gr)).launch(stream_, err, &refused)) return check(err);
        }
    }
    if (!core::graph_without_memory(refused, stream_, "nemotronh: a window of " + std::to_string(rows) + " rows", err)) return false;
    // nothing of the graph ran: the kept ones give their memory back and the window runs direct
    graphs_.clear();
    nocapture_.insert(key);
    window_cold_ = true;
    body(rows, head, keys, logits_);
    return check(err);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

KvSegs Session::kv_segs(int attn_idx) const {
    KvSegs s;
    if (!view_) {
        s.c[0] = caches_[(size_t) attn_idx];
        return s;
    }
    s.at = view_->w.device_segs();
    for (int i = 0; i < view_->n; ++i) s.c[i] = static_cast<const Session*>(view_->ss[i])->caches_[(size_t) attn_idx];
    return s;
}

void Session::attn_rows(const AttnDecode& a, int64_t qd, int rows) {
    for (int r0 = 0; r0 < rows; r0 += kRows) {
        const int n = std::min(kRows, rows - r0);
        AttnDecode g = a;
        g.q = a.q + (size_t) r0 * (size_t) qd;
        g.pos = a.pos + r0;
        g.act = static_cast<uint16_t*>(a.act) + (size_t) r0 * (size_t) qd;
        if (a.kv.at.n > 0) {
            g.kv.at.n = 0;
            for (int k = 0; k < a.kv.at.n; ++k) {
                const int b = std::max(a.kv.at.row0[k], r0), e = std::min(a.kv.at.row0[k + 1], r0 + n);
                if (b >= e) continue;
                g.kv.c[g.kv.at.n] = a.kv.c[k];
                g.kv.at.row0[g.kv.at.n++] = b - r0;
            }
            g.kv.at.row0[g.kv.at.n] = n;
        }
        attn_decode(g, n, stream_);
    }
}

void Session::product(const Mat& m, float* y, int64_t ld_y, int rows, wg::Epilogue epi) {
    wg::Call c;
    c.fmt = wg::Format::F8;
    c.K = m.K;
    c.m[0] = {m.w, m.rows, m.scale, y, ld_y};
    c.n = 1;
    c.epi = epi;
    wg::gemm(c, sh_->act, rows, sh_->ws, stream_);
}

void Session::body(int rows, int head, int64_t full_keys, float* logits) {
    Shared& x = *sh_;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* tok = x.io;
    const int32_t* pos = x.io + x.R;
    bk::PdlScope pdl(true, true);

    embed_rows(m_.embedding(), tok, rows, E, x.x, stream_);

    for (int l = 0; l < g_.n_layers; ++l) {
        const LayerWeights& w = m_.layer(l);
        if (w.kind == LayerKind::Mamba) {
            const MambaShape& ms = g_.mamba;
            const int mi = w.kind_idx;
            wg::norm_pack(x.x, w.norm, eps, E, rows, x.act, x.xn, stream_);
            product(w.mamba_in, x.proj, ms.in_cols(), rows);
            if (!view_) {
                float* r_dt = rec_dt_ + (size_t) mi * (size_t) rec_rows_ * (size_t) ms.n_heads;
                float* r_in = rec_in_ + (size_t) mi * (size_t) rec_rows_ * (size_t) ms.conv_dim();
                float* r_cv = rec_conv_ + (size_t) mi * (size_t) rec_rows_ * (size_t) ms.conv_dim();
                const float* cs = conv_state_ + (size_t) mi * ms.conv_state_floats();
                const float* ss = ssm_ + (size_t) mi * ms.ssm_floats();
                float* sw = ssm_win_ + (size_t) mi * ms.ssm_floats();
                bk::bf16_rows_dot(x.xn, w.mamba_dt, r_dt, rows, ms.n_heads, E, stream_);
                mamba2_conv_silu(x.proj, ms.in_cols(), ms.d_inner(), w.conv_w, w.conv_b, cs, rows, ms, r_cv, r_in, stream_);
                mamba2_scan(r_cv, r_dt, w.ssm_a, w.dt_bias, w.ssm_d, ss, sw, rows, ms, x.mamba_y, stream_);
            } else {
                bk::bf16_rows_dot(x.xn, w.mamba_dt, x.dt, rows, ms.n_heads, E, stream_);
                MambaOff off;
                off.conv_state = (int64_t) mi * (int64_t) ms.conv_state_floats();
                off.rec_conv = (int64_t) mi * (int64_t) rec_rows_ * (int64_t) ms.conv_dim();
                off.rec_dt = (int64_t) mi * (int64_t) rec_rows_ * (int64_t) ms.n_heads;
                off.ssm = (int64_t) mi * (int64_t) ms.ssm_floats();
                mamba2_conv_silu_segs(x.proj, ms.in_cols(), ms.d_inner(), w.conv_w, w.conv_b, x.dt, ms,
                                      x.mseg, view_->n, off, batch_max_seg_rows_, stream_);
                mamba2_scan_segs(w.ssm_a, w.dt_bias, w.ssm_d, ms, x.mseg, view_->n, off, x.mamba_y, stream_);
            }
            mamba2_gated_group_rmsnorm(x.mamba_y, x.proj, ms.in_cols(), w.ssm_norm, eps, rows, ms, nullptr, x.act, stream_);
            product(w.mamba_out, x.x, E, rows, wg::Epilogue::Add);
        } else if (w.kind == LayerKind::Attn) {
            const AttnShape& as = g_.attn;
            const int64_t qd = (int64_t) as.n_head * as.hd;
            const int64_t kd = (int64_t) as.n_kv * as.hd;
            wg::norm_pack(x.x, w.norm, eps, E, rows, x.act, nullptr, stream_);
            {
                wg::Call c;
                c.fmt = wg::Format::F8;
                c.K = E;
                c.m[0] = {w.q.w, qd, w.q.scale, x.proj, qd};
                c.m[1] = {w.k.w, kd, w.k.scale, x.k, kd};
                c.m[2] = {w.v.w, kd, w.v.scale, x.v, kd};
                c.n = 3;
                wg::gemm(c, x.act, rows, x.ws, stream_);
            }
            const KvSegs kvs = kv_segs(w.kind_idx);
            KvWrite kw;
            kw.k = x.k; kw.v = x.v; kw.ldk = kd; kw.ldv = kd; kw.pos = pos;
            kw.sh = as; kw.kv_type = m_.kv_type(); kw.kv = kvs;
            attn_store_kv(kw, rows, stream_);
            AttnDecode ad;
            ad.q = x.proj; ad.ldq = qd; ad.pos = pos; ad.sh = as;
            ad.kv_type = m_.kv_type(); ad.kv = kvs; ad.max_keys = full_keys;
            ad.scratch = x.attn_scr; ad.act = x.act;
            attn_rows(ad, qd, rows);
            product(w.o, x.x, E, rows, wg::Epilogue::Add);
        } else if (w.kind == LayerKind::Moe) {
            const int mi = w.kind_idx;
            moe_norm_pack(x.x, w.norm, eps, rows, E, x.xn, x.act, x.xq, stream_);
            // Shared expert
            product(w.shared_up, x.proj, g_.n_ff_shared, rows);
            relu2_pack(x.proj, rows, g_.n_ff_shared, x.act, stream_);
            product(w.shared_down, x.mlp, E, rows);
            // Routed experts
            bk::RouterArgs ra;
            ra.n_expert = g_.n_expert; ra.n_embd = E; ra.k = g_.n_used;
            ra.weight_scale = g_.routed_scale;
            ra.gate = bk::RouterGate::Sigmoid;
            bk::router(x.xn, w.router, w.router_bias, rows, ra, x.rlog, x.ids, x.rw, stream_);
            TierExperts& ex = *m_.experts();
            const bool off = ex.off_card();
            if (off) ex.ring(mi, rows, x.xn, x.ids, stream_);
            bk::moe_plan(x.ids, rows, g_.n_used, g_.n_expert, ex.tab(mi), x.ex_ptr, x.ex_start, x.ex_ng, x.ex_dst, x.ex_tok, stream_);
            bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
            bk::native_expert_gateless(L, std::numeric_limits<float>::infinity());
            const int pairs = rows * g_.n_used;
            bk::native_expert_grouped(L, x.ex_ptr, x.ex_start, x.ex_ng, x.ex_dst, x.ex_tok,
                                      std::min(pairs, g_.n_expert), pairs, x.xq, x.ex_scr, x.ex_rows, stream_);
            if (off) ex.merge(mi, rows, x.ids, x.ex_rows, stream_);
            moe_combine_add(x.x, x.mlp, x.ex_rows, x.rw, rows, g_.n_used, E, stream_);
        } else {
            wg::norm_pack(x.x, w.norm, eps, E, rows, x.act, nullptr, stream_);
            product(w.mlp_up, x.proj, g_.n_ff, rows);
            relu2_pack(x.proj, rows, g_.n_ff, x.act, stream_);
            product(w.mlp_down, x.x, E, rows, wg::Epilogue::Add);
        }
        tap_rows_of(l, rows);
    }

    if (head <= 0) return;
    wg::norm_pack(x.x + (size_t) (rows - head) * (size_t) E, m_.output_norm(), eps, E, head, x.act, nullptr, stream_);
    {
        const Mat& hm = m_.head();
        wg::Call c;
        c.fmt = wg::Format::F8;
        c.K = hm.K;
        c.m[0] = {hm.w, hm.rows, nullptr, logits, (int64_t) g_.n_vocab};
        c.m[0].row_scales = hm.scale;
        c.n = 1;
        wg::gemm(c, x.act, head, x.ws, stream_);
    }
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else {
        sp.greedy = true;
        sp.temperature = 0.0f;
    }
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) rec_rows_ * (size_t) history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) alloc(n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * (size_t) history_len_,
                        (size_t) rows * (size_t) history_len_ * 4, cudaMemcpyHostToDevice, st);
    }
    sampling_ = sp;
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::nemotronh
