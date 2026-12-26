// src/models/nemotronh/drafter.cpp - a Nemotron-H session's drafter (drafter.hpp): the kept rows' commits to its rings, a
// block's pass (committing the rows before it first; captured by shape) and the drafts it gives.
#include "models/nemotronh/drafter.hpp"

#include "basalt/spec/dflash2_block.hpp"
#include "models/nemotronh/session_internal.hpp"

namespace basalt::models::nemotronh {

void draft_workspace(const Geometry& g, size_t& partial_floats, size_t& tickets) {
    const DraftGeometry& d = g.draft;
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;
    partial_floats = tickets = 0;
    const size_t commit = (kCommitRows + wg::kRows - 1) / wg::kRows;   // a commit's row groups each take their own part
    const auto need = [&](size_t groups, wg::Format fmt, int64_t K, std::initializer_list<int64_t> rows, bool swiglu = false) {
        wg::Call c;
        c.fmt = fmt;
        c.K = K;
        c.n = 0;
        for (const int64_t r : rows) c.m[c.n++].rows = r;
        if (swiglu) c.epi = wg::Epilogue::SwiGLU;
        size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        partial_floats = std::max(partial_floats, groups * p);
        tickets = std::max(tickets, groups * t);
    };
    using F = wg::Format;
    need(commit, F::Nvfp4, draft_tap_width(g), {E});
    need(commit, F::Nvfp4, padded_k(E), {kd, kd});
    need(1, F::Nvfp4, padded_k(E), {qd, kd, kd});
    need(1, F::Nvfp4, qd, {E});
    need(1, F::Nvfp4, padded_k(E), {d.n_ff, d.n_ff}, true);
    need(1, F::Nvfp4, d.n_ff, {E});
    need(1, F::Nvfp4, padded_k(E), {(int64_t) g.n_vocab});
    need(1, F::Bf16, E, {dyn});
    need(1, F::Bf16, E, {(int64_t) d.rank});
}

void draft_commit(const DraftWeights& w, const Geometry& g, DraftScratch& d, DraftState& ds, const uint16_t* taps, int n, int64_t pos,
                  const int32_t* pos3, const int32_t* pos_dev, cudaStream_t s) {
    if (n <= 0) return;
    const spec::dflash2::Shape sh = draft_shape(g);
    DraftOps ops{w, g, d.cact, nullptr, d.ws, s};
    ops.run(draft_call({&w.fc}, {d.ctx}), taps, n);
    bk::rms_norm_rows(d.ctx, w.hidden_norm, d.ctxn, n, g.n_embd, sh.eps, s);
    pack_padded(d.ctxn, n, g.n_embd, (int) padded_k(g.n_embd), d.cact, s);
    spec::dflash2::context_layers(ops, g.draft.layers, sh, d.cact, d.dk, d.dv, pos3, n, ds.dk.data(), ds.dv.data(), pos, ds.cells, s, pos_dev);
}

bool Session::drafts() const { return ds_ != nullptr && !m_.experts_off(); }

void Session::tap_rows_of(int l, int rows) {
    if (!ds_) return;
    const std::vector<int>& taps = g_.draft.taps;
    for (size_t j = 0; j < taps.size(); ++j)
        if (taps[j] == l)
            tap_rows(sh_->x, rows, g_.n_embd, sh_->io + sh_->R, ds_->taps, draft_tap_width(g_), (int64_t) j * g_.n_embd, kTapSlots,
                     view_ ? sh_->mseg : nullptr, view_ ? view_->n : 0, stream_);
}

// The rows kept below `upto` into the rings.
void Session::draft_flush(int64_t upto) {
    DraftState& ds = *ds_;
    const int n = (int) (upto - ds.done);
    if (n <= 0) return;
    DraftScratch& d = sh_->draft;
    cudaStreamWaitEvent(stream_, sh_->draft_done, 0);
    {
        bk::PdlScope pdl(true, true);
        position_rows((int32_t) ds.done, n, d.pos, stream_);
        tap_gather(ds.taps, draft_tap_width(g_), kTapSlots, d.pos, n, d.taps, stream_);
        draft_commit(m_.drafter(), g_, d, ds, d.taps, n, ds.done, d.pos, nullptr, stream_);
    }
    cudaEventRecord(sh_->draft_done, stream_);
    ds.done = upto;
    ds.high = std::max(ds.high, upto);
}

// `n` rows from `pos` are about to be kept: the ones from `pos` on were another continuation's.
void Session::tap_begin(int64_t pos, int n) {
    if (!ds_) return;
    DraftState& ds = *ds_;
    if (pos == 0 || pos < ds.from || pos > ds.end) ds.reset(pos);
    ds.done = std::min(ds.done, pos);
    if (pos + n - ds.done > kTapSlots) draft_flush(pos);
    ds.end = pos + n;
}

// A chunk's rows (PromptPath kept them): the rows before it first, then these, kCommitRows at a time.
void Session::draft_prompt(int64_t pos, int n) {
    DraftState& ds = *ds_;
    if (pos == 0 || pos < ds.from || pos > ds.end) ds.reset(pos);
    ds.done = std::min(ds.done, pos);
    draft_flush(pos);
    DraftScratch& d = sh_->draft;
    cudaStreamWaitEvent(stream_, sh_->draft_done, 0);
    for (int r0 = 0; r0 < n; r0 += kCommitRows) {
        const int m = std::min(kCommitRows, n - r0);
        bk::PdlScope pdl(true, true);
        position_rows((int32_t) (pos + r0), m, d.pos, stream_);
        draft_commit(m_.drafter(), g_, d, ds, sh_->prompt.kept(pos + r0), m, pos + r0, d.pos, nullptr, stream_);
    }
    cudaEventRecord(sh_->draft_done, stream_);
    ds.done = ds.end = pos + n;
    ds.high = std::max(ds.high, pos + n);
}

// The pass: its tokens and positions to the card, `n` kept rows before `pos` into the rings, the block, its drafts back.
// `dev`: positions read from the card (a captured pass).
void Session::draft_body(int n, int64_t pos, int64_t min_pos, bool dev) {
    const DraftWeights& w = m_.drafter();
    const DraftGeometry& dg = g_.draft;
    DraftState& ds = *ds_;
    DraftScratch& d = sh_->draft;
    const int B = dg.block, E = g_.n_embd, D = B - 1;
    const cudaStream_t s = stream_;
    cudaMemcpyAsync(d.tok, ds.in_h, (size_t) B * 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(d.pos, ds.in_h + B, (size_t) (n + B) * 12, cudaMemcpyHostToDevice, s);
    const int32_t* bpos = d.pos + (size_t) n * 3;
    {
        bk::PdlScope pdl(true, true);
        if (n > 0) {
            tap_gather(ds.taps, draft_tap_width(g_), kTapSlots, d.pos, n, d.taps, s);
            draft_commit(w, g_, d, ds, d.taps, n, pos - n, d.pos, dev ? d.pos : nullptr, s);
        }
        embed_rows(m_.embedding(), d.tok, B, E, d.x, s);
        spec::dflash2::Scratch<float> sc;
        sc.x = d.x, sc.xn = d.xn, sc.dyn = d.dyn, sc.bq = d.bq, sc.bk = d.bk, sc.bv = d.bv, sc.bqo = d.bqo;
        sc.battn = d.battn, sc.tmp = d.tmp, sc.bpos = bpos;
        const spec::dflash2::Shape sh = draft_shape(g_);
        DraftOps ops{w, g_, d.act, d.xn, d.ws, s, d.act_h};
        spec::dflash2::Seg seg{ds.dk.data(), ds.dv.data(), pos, B, ds.cells, min_pos, dev ? bpos : nullptr};
        const int r0[2] = {0, B};
        spec::dflash2::block_layers(ops, dg.layers, sh, sc, &seg, 1, r0, B, d.att_cells, s);
        // the drafts' rows: normed, the model's head over them, the selector's projection
        wg::norm_pack(d.x + E, w.norm, sh.eps, E, D, d.act, d.xn, s);
        ops.run(draft_call({&w.sel_h}, {d.sel}), d.act, D);
        if (w.head.w) {
            pack_padded(d.xn, D, E, (int) padded_k(E), d.act, s);
            ops.run(draft_call({&w.head}, {d.logits}), d.act, D);
        } else {
            const Mat& hm = m_.head();
            wg::Call c;
            c.fmt = wg::Format::F8;
            c.K = hm.K;
            c.m[0] = {hm.w, hm.rows, nullptr, d.logits, (int64_t) g_.n_vocab};
            c.m[0].row_scales = hm.scale;
            wg::gemm(c, d.act, D, d.ws, s);
        }
    }
    bk::row_logprobs(d.logits, D, g_.n_vocab, d.tok + 1, dg.top_k, d.lp, d.lp_scratch, s);
    bk::candidate_path(d.lp, bk::kLogprobStride, dg.top_k, d.sel, w.pred, w.succ, dg.rank, d.tok, D, d.ids, d.conf,
                       bk::CandidateDraw{}, s, nullptr, nullptr, d.pairs);
    cudaMemcpyAsync(ds.ids_h, d.ids, (size_t) D * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(ds.conf_h, d.conf, (size_t) D * 4, cudaMemcpyDeviceToHost, s);
}

// The pass by its shape: the first of a shape as launched, the next one captured, as the windows are.
bool Session::draft_launch(int n, int64_t pos, int64_t min_pos, std::string& err) {
    DraftState& ds = *ds_;
    const DraftState::Key key{n, min_pos};
    cudaError_t refused = cudaSuccess;   // why a graph's step did not run
    if (const core::CapturedGraph* g = ds.graphs.find(key)) {
        if (g->launch(stream_, err, &refused)) return check(err);
    } else if (ds.direct.insert(key).second || ds.nocapture.count(key) != 0) {
        draft_body(n, pos, min_pos, false);
        return check(err);
    } else {
        ds.graphs.make_room();
        core::CapturedGraph gr;
        bool ok = gr.begin(stream_, err);
        if (ok) {
            draft_body(n, pos, min_pos, true);
            ok = gr.end(stream_, err);
        }
        if (!ok) refused = gr.status();
        else if (ds.graphs.insert(key, std::move(gr)).launch(stream_, err, &refused)) return check(err);
    }
    if (!core::graph_without_memory(refused, stream_, "nemotronh: a drafter's pass", err)) return false;
    ds.graphs.erase(key);   // nothing of it ran: this shape stays as launched
    ds.nocapture.insert(key);
    draft_body(n, pos, min_pos, false);
    return check(err);
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (!ds_) return {model::Status::NotImplemented, "nemotronh: the pack has no drafter"};
    DraftState& ds = *ds_;
    const DraftGeometry& dg = g_.draft;
    const int B = dg.block;
    ds.pending = 0;
    if (!drafts() || stale_ || n < 1 || pos < 1 || pos <= ds.from || pos > ds.end || m_.context() - pos < B) return {};
    std::string err;
    try {
        ds.done = std::min(ds.done, pos);
        if (pos - ds.done > kGraphCommit) draft_flush(pos);
        const int rows = (int) (pos - ds.done);
        ds.in_h[0] = anchor;
        for (int t = 1; t < B; ++t) ds.in_h[t] = dg.mask_id;
        for (int t = 0; t < rows + B; ++t)
            for (int a = 0; a < 3; ++a) ds.in_h[B + 3 * t + a] = (int32_t) (ds.done + t);
        cudaStreamWaitEvent(stream_, sh_->draft_done, 0);
        // the lowest cell the window may read, where the rings hold less than the window
        const int64_t low = ds.from > std::max<int64_t>(0, pos - dg.window + 1) ? ds.from : 0;
        if (!draft_launch(rows, pos, low, err)) return {model::Status::Error, "nemotronh: the drafter: " + err};
        cudaEventRecord(sh_->draft_done, stream_);
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("nemotronh: the drafter: ") + e.what()};
    }
    ds.done = pos;
    ds.high = std::max(ds.high, pos + B);
    ds.pending = (int) std::min<int64_t>({(int64_t) B - 1, (int64_t) max_window() - 1, m_.context() - pos - 1});
    return {};
}

// One conversation drafts at a time: a round of several goes on without drafts (NotImplemented, as from a model without a
// drafter: the round then teaches the policy what its copies were worth), their rows kept for the next block.
model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    if (!ds_) return {model::Status::NotImplemented, "nemotronh: the pack has no drafter"};
    if (count == 1) return peers[0]->draft_begin(anchors[0], pos[0], n[0]);
    for (int i = 0; i < count; ++i)
        if (Session* s = dynamic_cast<Session*>(peers[i]); s && s->ds_) s->ds_->pending = 0;
    return {model::Status::NotImplemented, "nemotronh: several conversations take no drafts"};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (!ds_) return {model::Status::NotImplemented, "nemotronh: the pack has no drafter"};
    DraftState& ds = *ds_;
    if (ds.pending == 0) return {};
    if (core::stream_sync(stream_, ds.lazy) != cudaSuccess) return {model::Status::Error, "nemotronh: the drafter failed"};
    n = std::min(ds.pending, max_n);
    std::copy(ds.ids_h, ds.ids_h + n, ids);
    std::copy(ds.conf_h, ds.conf_h + n, conf);
    ds.pending = 0;
    return {};
}

}  // namespace basalt::models::nemotronh
