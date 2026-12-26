#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/ple.hpp"
#include "basalt/models/qwen4exp/kernels/ple_loan.hpp"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/core/host_plan.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/helper_thread.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <shared_mutex>
#include <string>
#include <vector>
#include <future>

namespace basalt::prefill {
using namespace detail;

uint64_t Prefill::ple_host_bytes() const { return 2 * (uint64_t) impl_->ple_host_bytes; }

size_t Prefill::ple_host_need(const basalt::kernels::PleTable& table, int64_t rows) {
    basalt::kernels::PleDev d;
    const PleFeed feed = table.mode() == basalt::kernels::PleIo::Vram ? PleFeed::Tokens
                         : basalt::kernels::ple_dev_packed(table, d) ? PleFeed::Packed : PleFeed::Decoded;
    return ple_stage_bytes(feed, rows, (size_t) basalt::kernels::PLE_N_HEADS * table.row_bytes(),
                           (int64_t) basalt::kernels::PLE_N_HEADS * table.head_dim()) +   // (before `init`: N is not set yet)
           (feed == PleFeed::Packed && table.loan() != nullptr ? ple_select_bytes(rows, basalt::kernels::PLE_N_HEADS) : 0);
}

void Prefill::Impl::ple_room(size_t bytes) {
    if (bytes <= ple_host_bytes) return;
    ple_host_bytes = 0;
    for (int b = 0; b < 2; ++b) {
        if (ple_copied[b] != nullptr) (void) cudaEventSynchronize(ple_copied[b]);
        if (ple_pinned[b]) cudaFreeHost(ple_host[b]);
        ple_host[b] = nullptr;
        ple_pinned[b] = core::host_alloc((void**) &ple_host[b], bytes, cudaHostAllocDefault) == cudaSuccess;
        if (ple_pinned[b]) {
            std::vector<uint8_t>().swap(ple_pageable[b]);
            continue;
        }
        (void) cudaGetLastError();
        ple_pageable[b].resize(bytes);          // pageable: the upload is staged before it returns
        ple_host[b] = ple_pageable[b].data();
    }
    ple_host_bytes = bytes;
}

// The feed of this run and host buffers that hold its longest chunk.  Before the first chunk: no gather runs, and the
// run before left its streams idle.
void Prefill::Run::ple_buffers() {
    const int64_t rows = std::min(n, m.T);
    const size_t token = ss.ple.table != nullptr ? (size_t) basalt::kernels::PLE_N_HEADS * ss.ple.table->row_bytes() : 0;
    // (tensor mode: the second card takes the first one's decoded rows, TpPleShare)
    ple_feed = ple_dev != nullptr ? PleFeed::Tokens
               : m.tp_sync == nullptr && ss.ple.table != nullptr && basalt::kernels::ple_dev_packed(*ss.ple.table, ple_packed) ? PleFeed::Packed
                                                                                                         : PleFeed::Decoded;
    // the packed rows land in the scratch region, which holds the FP32 embedding rows of a chunk and so more than these
    ple_loan = ple_feed == PleFeed::Packed && basalt::kernels::ple_loan_dev(*ss.ple.table, m.device, ple_lent) ? ss.ple.table->loan() : nullptr;
    const size_t select = ple_loan != nullptr ? ple_select_bytes(rows, basalt::kernels::PLE_N_HEADS) : 0;
    if (ple_feed == PleFeed::Packed && ple_stage_bytes(ple_feed, m.T, token, N) + select > m.region_bytes) {
        ple_feed = PleFeed::Decoded;
        ple_loan = nullptr;
    }
    m.ple_room(ple_stage_bytes(ple_feed, rows, token, N) + select);
    for (std::vector<uint32_t>& ids : m.ple_rows)
        if (ple_dev == nullptr && ids.size() < (size_t) rows * basalt::kernels::PLE_N_HEADS)
            ids.resize((size_t) rows * basalt::kernels::PLE_N_HEADS);
}

bool Prefill::Run::ple_gather(int64_t c0, int buf, std::string& e) {
    const int64_t T = chunk_len(c0);
    if (m.tp_sync != nullptr && m.tp_ple != nullptr) {
        TpPleShare& sh = *m.tp_ple;
        if (m.tp_sync->rank == 1) {
            const float* src = nullptr;
            {
                std::unique_lock<std::mutex> lk(sh.mu);
                sh.cv.wait(lk, [&] { return sh.aborted || sh.r0_ready_c0[buf] >= c0; });
                if (sh.aborted || !sh.r0_ok[buf] || sh.r0_ptr[buf] == nullptr) {
                    e = "prefill (tp2): rank 0 PLE gather aborted";
                    return false;
                }
                src = sh.r0_ptr[buf];
            }
            std::memcpy(m.ple_host[buf], src, (size_t) T * (size_t) N * sizeof(float));
            {
                std::lock_guard<std::mutex> lk(sh.mu);
                sh.r1_done_c0[buf] = c0;
            }
            sh.cv.notify_all();
            return true;
        }
        // Rank 0: wait until Rank 1 finished copying the previous chunk out of this double-buffer slot.
        std::unique_lock<std::mutex> lk(sh.mu);
        sh.cv.wait(lk, [&] { return sh.aborted || sh.r0_ready_c0[buf] < 0 || sh.r1_done_c0[buf] >= sh.r0_ready_c0[buf]; });
        if (sh.aborted) {
            e = "prefill (tp2): PLE share aborted";
            return false;
        }
    }
    auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };   // prev0, then the tokens
    const uint32_t first = ple_loan != nullptr ? ple_loan->first_row() : 0;
    std::atomic<size_t> left{0};
    // tokens [a, b): their rows' ids, then the rows.  A long chunk's share runs on several threads: the first chunk's
    // gather runs beside layer 0 alone, and one thread's random reads of the table outlast that layer several times
    auto part = [&](int64_t a, int64_t b, std::string& pe) {
        int32_t pv[2] = {at(c0 + a), at(c0 + a + 1)};
        uint32_t* const ids = m.ple_rows[buf].data();
        for (int64_t t = a; t < b; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            basalt::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts, ids + t * basalt::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        const uint32_t* const from = ids + a * basalt::kernels::PLE_N_HEADS;
        if (ple_loan != nullptr) return ple_gather_left(a, b, first, buf, left, pe);
        if (ple_feed == PleFeed::Packed)
            return ss.ple.table->gather_packed(from, (size_t) (b - a),
                                               m.ple_host[buf] + (size_t) a * basalt::kernels::PLE_N_HEADS * ple_packed.row_bytes, pe);
        return ss.ple.table->gather_rows(from, (size_t) (b - a), reinterpret_cast<float*>(m.ple_host[buf]) + a * N, pe);
    };
    constexpr int64_t kPerThread = 2048;
    const int nt = (int) std::clamp<int64_t>(T / kPerThread, 1, 8);
    bool ok = true;
    if (nt == 1) {
        ok = part(0, T, e);
    } else {
        std::vector<std::string> errs((size_t) nt);
        std::vector<std::future<bool>> fut;
        for (int w = 1; w < nt; ++w)
            fut.push_back(std::async(std::launch::async, part, T * w / nt, T * (w + 1) / nt, std::ref(errs[(size_t) w])));
        ok = part(0, T / nt, errs[0]);
        for (std::future<bool>& f : fut) ok = f.get() && ok;
        if (!ok)
            for (const std::string& x : errs)
                if (!x.empty()) { e = x; break; }
    }
    m.ple_first[buf] = first;
    m.ple_left[buf] = left.load();
    if (m.tp_sync != nullptr && m.tp_ple != nullptr && m.tp_sync->rank == 0) {
        TpPleShare& sh = *m.tp_ple;
        {
            std::lock_guard<std::mutex> lk(sh.mu);
            sh.r0_ptr[buf] = reinterpret_cast<const float*>(m.ple_host[buf]);
            sh.r0_ok[buf] = ok;
            sh.r0_ready_c0[buf] = c0;
        }
        sh.cv.notify_all();
    }
    return ok;
}

// tokens [a, b) of a chunk whose rows' ids are known, with the rows from `first` on in GPU memory: the others as stored, from
// the SSD into the host buffer (the ones on the card leave their places as zeros), counted into `left`
bool Prefill::Run::ple_gather_left(int64_t a, int64_t b, uint32_t first, int buf, std::atomic<size_t>& left, std::string& e) {
    constexpr int64_t H = basalt::kernels::PLE_N_HEADS;
    std::vector<uint32_t> ids((size_t) (b - a) * H);
    const size_t n = basalt::ngram::TableLoan::below(m.ple_rows[buf].data() + a * H, ids.size(), first, ids.data());
    if (n == 0) return true;
    left += n;
    const basalt::ngram::TableLoan::Fetching fetching(*ple_loan);
    return ss.ple.table->gather_packed(ids.data(), (size_t) (b - a), m.ple_host[buf] + (size_t) a * H * ple_packed.row_bytes, e);
}

// the chunk's rows onto the device just before layer 1 reads them, and the next chunk's gather started
bool Prefill::Run::Chunk::ple_land(bool side) {
    if (!ple_pending) return true;
    ple_pending = false;
    if (ple_dev != nullptr) {
        const auto tp = Clock::now();
        if (cudaEventSynchronize(m.ple_copied[ple_buf]) != cudaSuccess) {
            err = std::string("prefill: PLE device gather sync failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };
        int32_t* h_in = reinterpret_cast<int32_t*>(m.ple_host[ple_buf]);
        h_in[0] = at(c0);
        h_in[1] = at(c0 + 1);
        for (int64_t t = 0; t < T; ++t) h_in[2 + t] = (int32_t) tokens[c0 + t];
        int32_t* d_in = reinterpret_cast<int32_t*>(m.region);
        if (cudaMemcpyAsync(d_in, h_in, (size_t) (T + 2) * sizeof(int32_t), cudaMemcpyHostToDevice, m.cs) != cudaSuccess ||
            cudaEventRecord(m.ple_copied[ple_buf], m.cs) != cudaSuccess) {
            err = std::string("prefill: PLE token upload failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        try {
            basalt::kernels::ple_dev_gather(*ple_dev, d_in + 2, d_in, (int) T, m.ple_emb, m.cs);
        } catch (const std::exception& e) {
            err = std::string("prefill: ") + e.what();
            return false;
        }
        ple_buf ^= 1;
        owner.stats_.ms_ple += ms_since(tp);
        return true;
    }
    const auto tp = Clock::now();
    if (!ple_next.get()) {
        err = ple_next_err;
        return false;
    }
    const bool packed = ple_feed == PleFeed::Packed;
    // the rows the card was to read itself: still there, and held until the launch below, or read now after all
    basalt::ngram::TableLoan::Reading& hold = run.ple_hold[ple_buf];
    if (run.ple_loan != nullptr) {
        hold = run.ple_loan->reading();
        while (run.ple_loan->first_row() > m.ple_first[ple_buf]) {   // the table gave memory back since the gather
            m.ple_first[ple_buf] = run.ple_loan->first_row();
            hold.end();   // (whoever takes the memory does not wait for the SSD)
            std::atomic<size_t> left{0};
            if (!run.ple_gather_left(0, T, m.ple_first[ple_buf], ple_buf, left, err)) return false;
            m.ple_left[ple_buf] = left.load();
            hold = run.ple_loan->reading();
        }
    }
    // (a pinned buffer only: a pageable copy stages through the host.  Packed rows are a seventh of the bytes, and they
    // are decoded after their upload: both go on the compute stream)
    side = side && !packed && m.ple_go != nullptr && m.ple_pinned[ple_buf];
    cudaStream_t const up = side ? m.copy : m.cs;
    const size_t n_rows = (size_t) T * basalt::kernels::PLE_N_HEADS;
    const size_t bytes = packed ? n_rows * run.ple_packed.row_bytes : (size_t) T * N * sizeof(float);
    void* const to = packed ? (void*) m.region : (void*) m.ple_emb;   // (the region is idle here, as for the token ids above)
    const auto check = [&](cudaError_t status, const char* step) {
        if (status == cudaSuccess) return true;
        err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(status) +
              " (" + step + ", chunk at " + std::to_string(c0) + ", " + std::to_string(bytes) + " bytes)";
        return false;
    };
    if (side && (!check(cudaEventRecord(m.ple_go, m.cs), "record start") ||
                 !check(cudaStreamWaitEvent(m.copy, m.ple_go), "wait for start"))) return false;
    const bool rows_up = run.ple_loan == nullptr || m.ple_left[ple_buf] > 0;   // (not when every row is on the card)
    if (rows_up && !check(cudaMemcpyAsync(to, m.ple_host[ple_buf], bytes, cudaMemcpyHostToDevice, up), "copy")) return false;
    if (run.ple_loan != nullptr) {   // which rows are where, behind the rows' places
        uint32_t* const sel = reinterpret_cast<uint32_t*>(m.ple_host[ple_buf] + bytes);
        sel[0] = m.ple_first[ple_buf];
        std::copy_n(m.ple_rows[ple_buf].data(), n_rows, sel + 1);
        if (!check(cudaMemcpyAsync(m.region + bytes, sel, ple_select_bytes(T, basalt::kernels::PLE_N_HEADS), cudaMemcpyHostToDevice, up),
                   "copy of the row numbers")) return false;
    }
    if (!packed && !check(cudaEventRecord(m.ple_copied[ple_buf], up), "record completion")) return false;
    if (packed) {   // (the event stands behind the decoding, which reads the table's part on the card)
        try {
            if (run.ple_loan != nullptr)
                basalt::kernels::ple_dev_select_rows(run.ple_lent, reinterpret_cast<const uint32_t*>(m.region + bytes), m.region, true,
                                                     n_rows, m.ple_emb, m.cs);
            else basalt::kernels::ple_dev_decode_packed(run.ple_packed, m.region, n_rows, m.ple_emb, m.cs);
        } catch (const std::exception& e) {
            err = std::string("prefill: ") + e.what();
            return false;
        }
        if (!check(cudaEventRecord(m.ple_copied[ple_buf], up), "record completion")) return false;
    }
    hold.launched();
    if (c0 + T < n) {
        // the other buffer's upload (a chunk ago) is done before the SSD thread refills it
        if (!check(cudaEventSynchronize(m.ple_copied[ple_buf ^ 1]), "wait for previous buffer")) return false;
        run.ple_hold[ple_buf ^ 1].end();
        ple_next = std::async(std::launch::async, [&run = run, c1 = c0 + T, b = ple_buf ^ 1] {
            return run.ple_gather(c1, b, run.ple_next_err);
        });
    }
    if (side) ple_wait = m.ple_copied[ple_buf];
    ple_buf ^= 1;
    if (m.warm.pending && m.warm.run_pos0 == pos0) {
        m.warm.pending = false;
        if (m.warm.fut.valid()) {
            m.warm.stop.store(true, std::memory_order_release);
            m.warm.fut.wait();
        }
        m.warm.stop.store(false, std::memory_order_relaxed);
        const auto consts = m.ss->ple.consts;
        auto* const table = m.ss->ple.table;
        // only a warm-up: without memory for its thread it is left out
        if (table != nullptr && basalt::platform::room_for_a_thread()) (void) basalt::platform::with_host_memory([&] {
            m.warm.fut = std::async(std::launch::async, [&m = m, consts, table] {
                basalt::platform::ready_for_refusals();
                try {
                    constexpr size_t kSlice = 2048;   // tokens per request, so the reader is shared with the chunk reads
                    const std::vector<int64_t>& w = m.warm.tok;
                    std::vector<uint32_t> rows;
                    std::string e;
                    for (size_t a = 2; a < w.size(); a += kSlice) {
                        if (m.warm.stop.load(std::memory_order_acquire)) return;
                        const size_t b = std::min(a + kSlice, w.size());
                        rows.resize((b - a) * basalt::kernels::PLE_N_HEADS);
                        for (size_t i = a; i < b; ++i) {
                            const int32_t tok = (int32_t) w[i];
                            const int32_t pv[2] = {(int32_t) w[i - 2], (int32_t) w[i - 1]};
                            basalt::kernels::ngram_rows(&tok, pv, 1, consts,
                                                        rows.data() + (i - a) * basalt::kernels::PLE_N_HEADS);
                        }
                        if (!table->warm_rows(rows.data(), b - a, e)) return;
                    }
                } catch (const std::exception&) {}   // the later read fetches what is missing
            });
        });
    }
    owner.stats_.ms_ple += ms_since(tp);
    return true;
}

bool Prefill::Run::Chunk::ple_layer(int64_t l) {
    if (l != 1 || !ple_on) return true;
    // the PLE block works on the FP32 rows
    r_widen(m.Rb, T * D, m.cs);
    const bool ok = ple_rows();
    r_narrow(m.Rb, T * D, m.cs);
    return ok;
}

bool Prefill::Run::Chunk::ple_rows() {
    if (ple_batch) {
        // the whole chunk at once, in sub-batches carved from the idle scratch region: the key and value
        // projections as GEMMs (a token at a time they re-read the whole BF16 key per token), the rest with the per-token kernels' arithmetic (native_ple_postops_batch)
        const auto tp = Clock::now();
        const basalt::kernels::PleWeights& pw = ss.ple.w;
        const int64_t HD = basalt::kernels::ple_hc_dim();
        const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * 2 + 4096;
        const int64_t SB = std::min<int64_t>(T, (int64_t) (m.region_bytes / per_token));
        for (int64_t s0 = 0; s0 < T; s0 += SB) {
            const int64_t nb = std::min(SB, T - s0);
            uint8_t* q = m.region;
            auto carve_f = [&](size_t n) { float* p = (float*) q; q += (n * 4 + 255) & ~(size_t) 255; return p; };
            float* key = carve_f((size_t) nb * HD);
            float* qn = carve_f((size_t) nb * HD);
            float* val = carve_f((size_t) nb * N);
            float* gate = carve_f((size_t) nb * 4);
            uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * N / 2);
            const float* emb = m.ple_emb + s0 * N;
            if (pw.key_bf16 != nullptr) {
                to_bf16(emb, e16, nb * N, m.cs);
                m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
            } else {
                to_f16(emb, e16, nb * N, m.cs);
                m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                to_bf16(emb, e16, nb * N, m.cs);
            }
            m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
            // a state kept inside the sub-batch: the history before it, then moved past the rows before the state's
            const auto here = [&](const KeptRow& k) { return k.row >= s0 && k.row < s0 + nb; };
            for (const KeptRow& k : kept)
                if (here(k) && !keep_ple(k, ss.ple.hist)) return false;
            try {
                basalt::kernels::native_ple_postops_batch(key, m.R + s0 * D, val, ss.ple.hist, pw, qn, gate, (int) nb, m.cs);
                for (const KeptRow& k : kept)
                    if (here(k) && k.row > s0)
                        basalt::kernels::native_ple_history(reinterpret_cast<float*>(k.state->to + kept_z.gdn), qn, (int) (k.row - s0), m.cs);
            } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
        }
        owner.stats_.ms_ple += ms_since(tp);
    } else {
        const auto tp = Clock::now();
        for (int64_t t = 0; t < T; ++t) {
            for (const KeptRow& k : kept)
                if (k.row == t && !keep_ple(k, ss.ple.hist)) return false;
            basalt::kernels::PleOut po;
            po.normalized = m.ple_norm;
            po.result = m.R + t * D;
            try {
                basalt::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ss.ple.hist, ss.ple.w, po,
                                           ss.ple.scratch, m.cs);
            } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
            basalt::kernels::ple_history_advance(ss.ple.hist, m.ple_norm, m.cs);
        }
        owner.stats_.ms_ple += ms_since(tp);
    }
    return true;
}

}  // namespace basalt::prefill
