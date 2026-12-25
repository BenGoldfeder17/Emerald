// src/models/nemotronh/session.cpp - Nemotron-H shared scratch, session buffers, settle/rollback, and attach_bytes.
#include "models/nemotronh/session_internal.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device_take.hpp"

namespace basalt::models::nemotronh {

Shared::~Shared() {
    if (mseg_h) cudaFreeHost(mseg_h);
    if (draft_done) cudaEventDestroy(draft_done);
    for (void* p : bufs) cudaFree(p);
}

namespace {

template <class A>
void lay_shared(Shared& s, const Geometry& g, int64_t R, bool blog, A&& a) {
    const int64_t E = g.n_embd;
    const int64_t m_in = g.n_mamba > 0 ? g.mamba.in_cols() : 0;
    const int64_t m_cd = g.n_mamba > 0 ? g.mamba.conv_dim() : 0;
    const int64_t m_di = g.n_mamba > 0 ? g.mamba.d_inner() : 0;
    const int64_t qd = g.n_attn > 0 ? (int64_t) g.attn.n_head * g.attn.hd : 0;
    const int64_t kd = g.n_attn > 0 ? (int64_t) g.attn.n_kv * g.attn.hd : 0;
    const int64_t ffn = std::max(g.n_ff_shared, g.n_ff);
    const int64_t proj_w = std::max<int64_t>({m_in, qd, ffn, 1});
    const int64_t act_w = std::max<int64_t>({E, m_di, qd, ffn});

    auto f = [&](int64_t n) { return (float*) a((size_t) std::max<int64_t>(n, 1) * 4); };
    s.x = f(R * E);
    s.xn = f(R * E);
    s.mlp = f(R * E);
    s.proj = f(R * proj_w);
    if (g.n_mamba > 0) {
        s.xbc = f(R * m_cd);
        s.mamba_y = f(R * m_di);
        s.dt = f(R * g.mamba.n_heads);
        s.mseg = (MambaSeg*) a((size_t) bk::kWindowSegsMax * sizeof(MambaSeg));
    }
    if (g.n_attn > 0) {
        s.k = f(R * kd);
        s.v = f(R * kd);
        s.attn_scr = f((int64_t) attn_scratch_floats(kRows, g.attn.n_head, g.attn.hd));
    }
    s.act = a(wg::act_bytes(act_w));
    s.blog = blog ? f(R * g.n_vocab) : nullptr;
    s.io = (int32_t*) a((size_t) 2 * (size_t) R * 4);

    if (g.moe()) {
        const int64_t P = R * g.n_used;
        s.rlog = f(R * g.n_expert);
        s.rw = f(P);
        s.ids = (int32_t*) a((size_t) P * 4);
        s.xq = a((size_t) R * (size_t) (E / 32) * 36);
        s.ex_ptr = (unsigned long long*) a((size_t) P * 8);
        s.ex_start = (int32_t*) a((size_t) (P + 2) * 4);
        s.ex_ng = (int32_t*) a(4);
        s.ex_dst = (int32_t*) a((size_t) P * 4);
        s.ex_tok = (int32_t*) a((size_t) P * 4);
        bk::NativeExpertLayout L = bk::native_expert_layout(40, 40, E, g.n_ff_exp);
        bk::native_expert_gateless(L, std::numeric_limits<float>::infinity());
        s.ex_scr = a(bk::native_expert_scratch_bytes(L, P));
        s.ex_rows = f(P * E);
    }
    if (g.draft.layers > 0) lay_draft(s.draft, g, a);
}

template <class A>
void lay_own(int32_t*& pick, float*& lp, const Geometry& g, A&& a) {
    pick = (int32_t*) a(4 * (size_t) (kLoneRows + kRows + 8));
    lp = (float*) a((bk::row_logprobs_scratch_floats(kRows, g.n_vocab) + (size_t) kRows * bk::kLogprobStride) * 4);
}

}  // namespace

uint64_t attach_bytes(const Geometry& g, int sessions) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    {
        Shared s;
        lay_shared(s, g, window_rows(sessions, true), sessions > 1, count);
    }
    sum += core::cuda_malloc_bytes(PromptPath::bytes(g));
    int32_t* pick = nullptr;
    float* lp = nullptr;
    for (int i = 0; i < std::max(sessions, 1); ++i) lay_own(pick, lp, g, count);
    return sum;
}

bool Shared::init(const NemotronHModel& m, int rows, std::string& err) {
    R = rows;
    bool ok = true;
    auto a = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs.push_back(p);
        return p;
    };
    lay_shared(*this, m.geo(), R, m.sessions() > 1, a);
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the forward's scratch";
        return false;
    }
    if (m.geo().n_mamba > 0) {
        if (cudaHostAlloc((void**) &mseg_h, (size_t) kStage * bk::kWindowSegsMax * sizeof(MambaSeg), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            mseg_h = nullptr;
            err = "cannot pin the batch Mamba-2 segment tables";
            return false;
        }
    }
    if (m.has_drafter() &&
        (cudaEventCreateWithFlags(&draft_done, cudaEventDisableTiming) != cudaSuccess ||
         cudaMemset(draft.ws.tickets, 0, std::max<size_t>(draft.ws.tickets_n, 1) * 4) != cudaSuccess)) {
        cudaGetLastError();
        err = "cannot ready the drafter's scratch";
        return false;
    }
    return prompt.init(m, err);
}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    graphs_.clear();
    ds_.reset();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    for (cudaEvent_t e : stage_ev_)
        if (e) cudaEventDestroy(e);
    if (stream_) cudaStreamDestroy(stream_);
}

bool Session::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    rec_rows_ = m_.rec_rows();
    uint8_t* fixed = (uint8_t*) pooled_.add_fixed(pool_fixed_bytes(g_, rec_rows_), err);
    if (!fixed) return false;
    auto carve = [&](size_t bytes) -> void* {
        void* p = fixed;
        fixed += (bytes + 255) & ~(size_t) 255;
        return p;
    };
    logits_ = (float*) carve((size_t) rec_rows_ * (size_t) g_.n_vocab * 4);
    if (g_.n_mamba > 0) {
        const MambaShape& ms = g_.mamba;
        ssm_bytes_ = (size_t) g_.n_mamba * ms.ssm_floats() * 4;
        conv_bytes_ = (size_t) g_.n_mamba * ms.conv_state_floats() * 4;
        const size_t rec_conv_b = (size_t) g_.n_mamba * (size_t) rec_rows_ * (size_t) ms.conv_dim() * 4;
        const size_t rec_dt_b = (size_t) g_.n_mamba * (size_t) rec_rows_ * (size_t) ms.n_heads * 4;
        ssm_ = (float*) carve(ssm_bytes_);
        ssm_win_ = (float*) carve(ssm_bytes_);
        conv_state_ = (float*) carve(conv_bytes_);
        rec_in_ = (float*) carve(rec_conv_b);
        rec_conv_ = (float*) carve(rec_conv_b);
        rec_dt_ = (float*) carve(rec_dt_b);
    }

    if (m_.has_drafter()) {   // the rings and the kept rows with the state they follow
        const DraftGeometry& d = g_.draft;
        ds_ = std::make_unique<DraftState>();
        ds_->cells = draft_ring_cells(d);
        for (int l = 0; l < d.layers; ++l) {
            ds_->dk.push_back((uint16_t*) carve(draft_ring_stride(d)));
            ds_->dv.push_back((uint16_t*) carve(draft_ring_stride(d)));
        }
        ds_->taps = (uint16_t*) carve((size_t) kTapSlots * (size_t) draft_tap_width(g_) * 2);
        const std::pair<void**, size_t> host[] = {{(void**) &ds_->in_h, (size_t) (d.block + 3 * (kGraphCommit + d.block)) * 4},
                                                  {(void**) &ds_->ids_h, (size_t) d.block * 4},
                                                  {(void**) &ds_->conf_h, (size_t) d.block * 4}};
        for (const auto& [p, bytes] : host) {
            if (cudaMallocHost(p, bytes) != cudaSuccess) {
                cudaGetLastError();
                err = "cannot pin the drafter's staging";
                return false;
            }
            pinned_.push_back(*p);
        }
    }

    caches_.assign((size_t) g_.n_attn, SegKv{});
    if (g_.n_attn > 0) {
        std::vector<void*> at;
        const int64_t cs = pooled_.add_cells(pool_cell_sizes(g_, m_.kv_type()), m_.context(), at, err);
        if (cs == 0) return false;
        for (int i = 0; i < g_.n_attn; ++i) {
            caches_[(size_t) i] = {at[(size_t) (2 * i)], at[(size_t) (2 * i + 1)], m_.context(), cs, cs};
        }
    }
    pooled_.set_unmapped(kSessionGraphs);
    m_.set_least(pooled_.least_backing());

    bool ok = true;
    lay_own(pick_, lp_, g_, [&](size_t bytes) { return alloc(bytes, ok); });
    draws_.init(g_.n_vocab, [this](size_t bytes) {
        bool took = true;
        void* p = alloc(bytes, took);
        if (!took) cudaGetLastError();
        return p;
    });
    if (ok && cudaMallocHost((void**) &pick_h_, 4 * (size_t) (kLoneRows + 8)) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(pick_h_);
    if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * 2 * kBatchRows * 4) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(io_h_);
    for (cudaEvent_t& e : stage_ev_)
        if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session";
        return false;
    }

    sh_ = std::static_pointer_cast<Shared>(m_.shared().lock());
    if (!sh_) {
        sh_ = std::make_shared<Shared>();
        if (!sh_->init(m_, m_.window_rows(), err)) return false;
        sh_->batch.set_slots(m_.sessions());
        m_.shared() = sh_;
    }
    return true;
}

bool Session::settle(int64_t pos, std::string& err) {
    if (pos == 0) {
        win_pos_ = 0;
        win_rows_ = 0;
        if (g_.n_mamba > 0) {
            if (cudaMemsetAsync(ssm_, 0, ssm_bytes_, stream_) != cudaSuccess ||
                cudaMemsetAsync(conv_state_, 0, conv_bytes_, stream_) != cudaSuccess) {
                err = "cannot zero Mamba-2 state";
                return false;
            }
        }
        return true;
    }
    if (win_rows_ == 0) {
        if (pos != win_pos_) {
            err = "position " + std::to_string((long long) pos) + " is not where the conversation stands (" +
                  std::to_string((long long) win_pos_) + ")";
            return false;
        }
        return true;
    }
    const int64_t kept = pos - win_pos_;
    if (kept < 0 || kept > win_rows_) {
        err = "position " + std::to_string((long long) pos) + " is not reachable from the last window";
        return false;
    }
    if (g_.n_mamba > 0 && kept > 0) {
        const MambaShape& ms = g_.mamba;
        const int n = (int) kept;
        const int64_t cd = ms.conv_dim();
        const int64_t nh = ms.n_heads;
        const size_t sf = ms.ssm_floats();
        if (n == win_rows_) {
            cudaMemcpyAsync(ssm_, ssm_win_, ssm_bytes_, cudaMemcpyDeviceToDevice, stream_);
        } else {
            for (int l = 0; l < g_.n_layers; ++l) {
                const LayerWeights& w = m_.layer(l);
                if (w.kind != LayerKind::Mamba) continue;
                const int mi = w.kind_idx;
                mamba2_scan(rec_conv_ + (size_t) mi * (size_t) rec_rows_ * (size_t) cd,
                            rec_dt_ + (size_t) mi * (size_t) rec_rows_ * (size_t) nh,
                            w.ssm_a, w.dt_bias, w.ssm_d,
                            ssm_ + (size_t) mi * sf, ssm_ + (size_t) mi * sf,
                            n, ms, nullptr, stream_);
            }
        }
        mamba2_conv_commit(rec_in_, cd, (int64_t) rec_rows_ * cd, conv_state_, g_.n_mamba, n, ms, stream_);
    }
    win_pos_ = pos;
    win_rows_ = 0;
    return check(err);
}

std::unique_ptr<model::ModelSession> make_session(NemotronHModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::nemotronh
