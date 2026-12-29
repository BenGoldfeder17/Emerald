// tests/models/nemotronh/forward_test.cpp - end-to-end Nemotron-H engine test on a .basalt pack (synthetic or real):
// checks step-by-step decode, multi-token window, prompt prefill_chunk (> kRows), Mamba-2 settle rollback, checkpoint
// save/restore (running_state + save_cells), multi-session decode_batch parity, pos==0 reset bit-identity, and the lone
// windows prompt lookup fills (every width and every rollback of kRows rows against one-row decode; the draws, log
// probabilities and masked redraws of 16 and 64 rows).
// Optional `--dump-logits FILE` dumps FP32 logits for external Python/PyTorch reference verification.
// Skips with exit code 77 when no pack (argv[1] or BASALT_NEMOTRONH_PACK) or GPU is present.
#include "models/nemotronh/adapter.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/nemotronh/kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

float cos_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
    }
    return (float) (dot / (std::sqrt(na * nb) + 1e-30));
}

float rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return den > 0.0 ? (float) std::sqrt(num / den) : (float) std::sqrt(num);
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack;
    std::string dump_path;
    std::string tokens_arg;
    std::string kv_fmt = "fp16";
    int diag_tier_vram = -1;
    bool diag_tier_frozen = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) dump_path = argv[++i];
        else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens_arg = argv[++i];
        else if (std::strcmp(argv[i], "--kv") == 0 && i + 1 < argc) kv_fmt = argv[++i];
        else if (std::strcmp(argv[i], "--diag-tier-vram") == 0 && i + 1 < argc) diag_tier_vram = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--diag-tier-frozen") == 0) diag_tier_frozen = true;
        else if (pack.empty()) pack = argv[i];
    }
    if (pack.empty()) {
        if (const char* env = std::getenv("BASALT_NEMOTRONH_PACK")) pack = env;
    }
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Nemotron-H pack (argument or BASALT_NEMOTRONH_PACK) or no GPU\n");
        return 77;
    }

    const std::unique_ptr<model::ModelAdapter> a = models::nemotronh::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 2048;
    req.sessions = 2;
    req.kv = kv_fmt;
    req.diag_tier_vram = diag_tier_vram;
    req.diag_tier_frozen = diag_tier_frozen;
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) {
        std::fprintf(stderr, "start failed: %s\n", e.message.c_str());
        return 1;
    }
    check(started.sessions.size() == 2, "started 2 sessions");
    model::ModelSession& s0 = *started.sessions[0];
    model::ModelSession& s1 = *started.sessions[1];
    const int64_t V = started.model->desc().n_vocab;

    // 25 deterministic prompt tokens within vocab (avoid Tekken reserved <SPECIAL_*> 0..999 on full-vocab packs); on the real
    // vocabulary the start of a sentence: the prompt path's NVFP4 activations are held to decode's rows on text (cos 0.998),
    // and token ids that make no text take them further off (0.969, with the same pick)
    const int N = 25;
    std::vector<int32_t> prompt;
    if (!tokens_arg.empty()) {
        const char* p = tokens_arg.c_str();
        while (*p && (int) prompt.size() < N) {
            char* end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (end == p) break;
            prompt.push_back((int32_t) (v % V));
            p = (*end == ',') ? end + 1 : end;
        }
    }
    if (prompt.empty() && V == 131072)   // "The Odyssey tells how Odysseus, king of Ithaca, spends ten years sailing home ..."
        prompt = {1784, 119734, 20209, 2606, 86146, 1415, 1374, 1044, 12566, 1307, 1362, 1411, 13039,
                  1044, 102658, 4361, 3351, 75878, 4590, 1562, 45366, 1317, 1794, 11444, 14616};
    const int64_t base_id = V >= 2048 ? 1024 : 3;
    while ((int) prompt.size() < N) prompt.push_back((int32_t) ((base_id + (int64_t) prompt.size() * 7) % V));

    auto run_decode = [&](model::ModelSession& s, const int32_t* toks, int n, int64_t pos, int32_t& pick, std::vector<float>& logits) {
        model::DecodeRequest r;
        r.tokens = toks; r.n_tokens = n; r.pos = pos; r.next_token = &pick;
        logits.resize((size_t) V);
        r.logits = logits.data();
        const model::Result res = s.decode_window(r);
        if (!res.ok()) {
            std::fprintf(stderr, "decode_window failed: %s\n", res.message.c_str());
            std::exit(1);
        }
    };

    // 1. Step-by-step decode of all 25 tokens
    std::vector<std::vector<float>> step_logits(N);
    std::vector<int32_t> step_picks(N);
    for (int i = 0; i < N; ++i) run_decode(s0, &prompt[i], 1, i, step_picks[i], step_logits[i]);
    bool all_finite = true;
    for (float v : step_logits[N - 1]) all_finite = all_finite && std::isfinite(v);
    check(all_finite, "step-by-step logits are finite");

    // the same again. With experts off the card (--diag-tier-vram N) this fails unless --diag-tier-frozen holds their places:
    // an expert that moves between the card and the CPU rounds otherwise, whatever the windows' widths
    int unlike = 0;
    for (int i = 0; i < N; ++i) {
        int32_t pick = -1;
        std::vector<float> lg;
        run_decode(s0, &prompt[i], 1, i, pick, lg);
        unlike += std::memcmp(lg.data(), step_logits[i].data(), (size_t) V * 4) != 0;
    }
    check(unlike == 0, "step-by-step decode repeats itself BIT-EXACT (" + std::to_string(unlike) + " rows differ)");

    // 2. Re-run from pos == 0: multi-token window (10) + multi-token window (15) -> must match step-by-step bit-for-bit!
    int32_t p10 = -1, p25 = -1;
    std::vector<float> l10, l25;
    run_decode(s0, prompt.data(), 10, 0, p10, l10);
    check(p10 == step_picks[9] && std::memcmp(l10.data(), step_logits[9].data(), (size_t) V * 4) == 0,
          "window(10) from pos=0 matches step-by-step BIT-EXACT");
    run_decode(s0, prompt.data() + 10, 15, 10, p25, l25);
    check(p25 == step_picks[24] && std::memcmp(l25.data(), step_logits[24].data(), (size_t) V * 4) == 0,
          "window(15) from pos=10 matches step-by-step BIT-EXACT");

    // 3. Mamba-2 rollback test: decode 8 tokens at pos=0 (with wrong last 4 tokens), then settle only 4 and continue!
    std::vector<int32_t> spec_win(prompt.begin(), prompt.begin() + 8);
    for (int i = 4; i < 8; ++i) spec_win[i] = (int32_t) ((prompt[i] + 13) % V);
    int32_t dummy = -1;
    std::vector<float> dl;
    run_decode(s0, spec_win.data(), 8, 0, dummy, dl);
    // Now rewind to pos=4 (only first 4 accepted) and run tokens 4..9
    run_decode(s0, prompt.data() + 4, 6, 4, p10, l10);
    check(p10 == step_picks[9] && std::memcmp(l10.data(), step_logits[9].data(), (size_t) V * 4) == 0,
          "Mamba-2 rollback (8 -> accept 4 -> continue 6) BIT-EXACT");

    // 4. Checkpoint save & restore (running_state + save_cells) at pos=10
    core::RunningState st_save;
    check(s0.running_state(10, true, st_save).ok(), "running_state save at pos=10");
    std::vector<std::vector<uint8_t>> reg_copy;
    cudaStreamSynchronize((cudaStream_t) st_save.stream);
    for (const auto& rg : st_save.regions) {
        std::vector<uint8_t> buf(rg.bytes);
        cudaMemcpy(buf.data(), rg.dev, rg.bytes, cudaMemcpyDeviceToHost);
        reg_copy.push_back(std::move(buf));
    }
    std::vector<core::ConversationKv> kv_save;
    check(s0.save_cells(kv_save, 10).ok(), "save_cells at pos=10");

    // Overwrite s0 with completely different tokens from pos=0
    std::vector<int32_t> trash(12, 1);
    run_decode(s0, trash.data(), 12, 0, dummy, dl);

    // Restore into s0 at pos=10
    check(s0.restore_cells(kv_save, 10).ok(), "restore_cells at pos=10");
    core::RunningState st_rest;
    check(s0.running_state(10, false, st_rest).ok(), "running_state restore regions at pos=10");
    check(st_rest.regions.size() == reg_copy.size(), "running_state region count matches");
    for (size_t i = 0; i < reg_copy.size(); ++i)
        cudaMemcpy(st_rest.regions[i].dev, reg_copy[i].data(), reg_copy[i].size(), cudaMemcpyHostToDevice);
    check(s0.running_restored(10, nullptr).ok(), "running_restored at pos=10");
    run_decode(s0, prompt.data() + 10, 15, 10, p25, l25);
    check(p25 == step_picks[24] && std::memcmp(l25.data(), step_logits[24].data(), (size_t) V * 4) == 0,
          "checkpoint restore at pos=10 -> continue to 25 BIT-EXACT");

    // 5. Prefill path (> kRows = 16): prefill_chunk(24) then decode token 24!
    model::PrefillRequest pr;
    pr.tokens = prompt.data();
    pr.n_tokens = 24;
    pr.pos = 0;
    check(s0.prefill_chunk(pr).ok(), "prefill_chunk(24 > kRows) succeeds");
    int32_t p_pre = -1;
    std::vector<float> l_pre;
    run_decode(s0, &prompt[24], 1, 24, p_pre, l_pre);
    const float pre_rel = rel_l2(l_pre, step_logits[24]);
    const float pre_cos = cos_sim(l_pre, step_logits[24]);
    check(pre_cos > 0.99f && p_pre == step_picks[24],
          "prefill_chunk(24) + decode(1) vs decode step-by-step cos=" + std::to_string(pre_cos) +
              " rel_l2=" + std::to_string(pre_rel) + " pick=(" + std::to_string(p_pre) + "," + std::to_string(step_picks[24]) + ")");

    // 6. Batched decode across s0 & s1 at different positions & histories!
    std::vector<int32_t> prompt2(15);
    for (int i = 0; i < 15; ++i) prompt2[i] = (int32_t) ((i * 11 + 5) % V);
    // First compute lone ground truth for s1 at pos 0..14
    int32_t p1_lone = -1;
    std::vector<float> l1_lone;
    run_decode(s1, prompt2.data(), 10, 0, dummy, dl);
    run_decode(s1, prompt2.data() + 10, 5, 10, p1_lone, l1_lone);

    // Reset both s0 and s1 to prefixes, then run decode_batch together!
    const int n0 = s0.batch_rows() >= 20 ? 15 : 10;
    const int p0 = N - n0;
    run_decode(s0, prompt.data(), p0, 0, dummy, dl);
    run_decode(s1, prompt2.data(), 10, 0, dummy, dl);
    int32_t bp0 = -1, bp1 = -1;
    std::vector<float> bl0((size_t) V), bl1((size_t) V);
    model::ModelSession* ss[2] = {&s0, &s1};
    model::DecodeRequest dr[2];
    dr[0].tokens = prompt.data() + p0; dr[0].n_tokens = n0; dr[0].pos = p0; dr[0].next_token = &bp0; dr[0].logits = bl0.data();
    dr[1].tokens = prompt2.data() + 10; dr[1].n_tokens = 5; dr[1].pos = 10; dr[1].next_token = &bp1; dr[1].logits = bl1.data();
    const model::Result br = s0.decode_batch(ss, dr, 2);
    check(br.ok(), "decode_batch(2 sessions, " + std::to_string(n0) + "+5 rows, cap=" +
                       std::to_string(s0.batch_rows()) + ") succeeds" + (br.ok() ? "" : (": " + br.message)));
    check(bp0 == step_picks[24] && std::memcmp(bl0.data(), step_logits[24].data(), (size_t) V * 4) == 0,
          "batch session 0 logits BIT-EXACT vs lone decode");
    check(bp1 == p1_lone && std::memcmp(bl1.data(), l1_lone.data(), (size_t) V * 4) == 0,
          "batch session 1 logits BIT-EXACT vs lone decode");

    // 7. Lone windows of kRows behind a prompt (prompt lookup's), across position 1024 where the attention's bound of keys
    // doubles: every row's logits against one-row decode, with every width direct, captured and replayed; then windows
    // whose drafts go wrong after 1..15 kept rows, each followed by the next window; the running state that is left.
    {
        constexpr int kRowsT = models::nemotronh::kRows;
        const int P0 = 1000, N7 = 200;
        std::vector<int32_t> text((size_t) (P0 + N7 + models::nemotronh::kLoneRows));
        for (size_t i = 0; i < text.size(); ++i) text[i] = (int32_t) ((base_id + (int64_t) (i * i * 31 + i * 7) % (V - base_id)) % V);
        const auto read_prefix = [&](model::ModelSession& s) {
            model::PrefillRequest q;
            q.tokens = text.data(); q.n_tokens = P0; q.pos = 0;
            if (!s.prefill_chunk(q).ok()) { std::fprintf(stderr, "prefill failed\n"); std::exit(1); }
        };
        const auto state_of = [&](model::ModelSession& s, int64_t pos) {
            core::RunningState st;
            std::vector<uint8_t> out;
            if (!s.running_state(pos, true, st).ok()) return out;
            cudaStreamSynchronize((cudaStream_t) st.stream);
            for (const auto& rg : st.regions) {
                const size_t at = out.size();
                out.resize(at + rg.bytes);
                cudaMemcpy(out.data() + at, rg.dev, rg.bytes, cudaMemcpyDeviceToHost);
            }
            return out;
        };
        // one-row decode: the reference rows and the state behind them
        std::vector<std::vector<float>> ref((size_t) N7);
        std::vector<int32_t> ref_pick((size_t) N7);
        read_prefix(s0);
        for (int i = 0; i < N7; ++i) run_decode(s0, &text[(size_t) (P0 + i)], 1, P0 + i, ref_pick[(size_t) i], ref[(size_t) i]);
        const std::vector<uint8_t> ref_state = state_of(s0, P0 + N7);
        // a window of `n` rows whose rows past `kept` are other tokens: the rows that count must be the reference's
        std::vector<float> row((size_t) V);
        const auto window = [&](model::ModelSession& s, int off, int n, int kept) {
            std::vector<int32_t> t(text.begin() + P0 + off, text.begin() + P0 + off + n), pick((size_t) n);
            for (int i = kept; i < n; ++i) t[(size_t) i] = (int32_t) ((t[(size_t) i] + 13) % V);
            model::DecodeRequest r;
            r.tokens = t.data(); r.n_tokens = n; r.pos = P0 + off; r.row_tokens = pick.data();
            if (const model::Result res = s.decode_window(r); !res.ok()) {
                std::fprintf(stderr, "decode_window failed: %s\n", res.message.c_str());
                std::exit(1);
            }
            int bad = 0;
            for (int i = 0; i < kept && off + i < N7; ++i)
                if (!s.copy_logits(i, row.data()).ok() || pick[(size_t) i] != ref_pick[(size_t) (off + i)] ||
                    std::memcmp(row.data(), ref[(size_t) (off + i)].data(), (size_t) V * 4) != 0) ++bad;
            return bad;
        };
        const int lone_max = s0.lone_window();
        std::vector<int> widths = {2, 3, 7, 8, 9, 15, kRowsT};
        if (lone_max >= 64) {
            widths.insert(widths.end(), {24, 32, 48, 64});
            check(s0.max_window() == kRowsT && s0.window_rows_fit(63) == 56 && s0.window_rows_fit(64) == 64,
                  "resident Cascade-3 exposes 16-row batch / 64-row lone lookup windows");
        } else {
            check(s0.max_window() == 1 && lone_max == kRowsT,
                  "off-card Cascade-3 stays within kRows (16) for TierExperts");
        }
        for (const int n : widths) {
            int bad = 0;
            read_prefix(s0);
            for (int off = 0; off + n <= N7; off += n) bad += window(s0, off, n, n);
            check(bad == 0, "windows of " + std::to_string(n) + " rows behind a " + std::to_string(P0) +
                                "-token prompt match one-row decode BIT-EXACT (" + std::to_string(bad) + " rows differ)");
        }
        if (lone_max >= 64) {
            read_prefix(s0);
            int off = 0, bad = 0;
            for (const int kept : {1, 7, 17, 33, 63}) {
                bad += window(s0, off, 64, kept);
                off += kept;
            }
            bad += window(s0, off, 64, 64);
            off += 64;
            while (off < N7) {
                const int step = std::min(15, N7 - off);
                bad += window(s0, off, 64, step);
                off += step;
            }
            check(bad == 0, "64-row windows rolled back to 1,7,17,33,63 kept rows BIT-EXACT (" +
                                std::to_string(bad) + " rows differ)");
            check(off == N7 && state_of(s0, P0 + N7) == ref_state,
                  "the running state after 64-row rollbacks is one-row decode's BIT-EXACT");
        }
        for (int pass = 0; pass < 2; ++pass) {
            read_prefix(s0);
            int off = 0, bad = 0;
            for (int kept = 1; kept < kRowsT; ++kept) {
                bad += window(s0, off, kRowsT, kept);
                off += kept;
            }
            for (; off + kRowsT <= N7; off += kRowsT) bad += window(s0, off, kRowsT, kRowsT);
            while (off < N7) bad += window(s0, off, kRowsT, std::min(5, N7 - off)), off += std::min(5, N7 - off);
            check(bad == 0, "windows rolled back to 1..15 kept rows, pass " + std::to_string(pass) + ", BIT-EXACT (" +
                                std::to_string(bad) + " rows differ)");
            check(off == N7 && state_of(s0, P0 + N7) == ref_state, "the running state after the rollbacks is one-row decode's BIT-EXACT");
        }
        // a window rolled back, then a multi-row batch window with the other session, then a lone window again: behind all of the
        // batch's rows, then behind the first five of them
        for (const int keep : {kRowsT, 5}) {
        read_prefix(s0);
        read_prefix(s1);
        int bad = window(s0, 0, keep == kRowsT ? lone_max : 13, 6) + window(s1, 0, lone_max, 11);
        check(s0.window_cold() == (keep != kRowsT), "a width's first window alone runs direct");
        const int bn0 = s0.max_window() >= kRowsT ? kRowsT : 1;
        const int bn1 = s1.max_window() >= kRowsT ? kRowsT : 1;
        std::vector<int32_t> bp0_out((size_t) bn0, -1), bp1_out((size_t) bn1, -1);
        std::vector<float> g0((size_t) V), g1((size_t) V);
        model::DecodeRequest two[2];
        two[0].tokens = &text[(size_t) (P0 + 6)]; two[0].n_tokens = bn0; two[0].pos = P0 + 6;
        (bn0 > 1 ? two[0].row_tokens : two[0].next_token) = bp0_out.data(); two[0].logits = g0.data();
        two[1].tokens = &text[(size_t) (P0 + 11)]; two[1].n_tokens = bn1; two[1].pos = P0 + 11;
        (bn1 > 1 ? two[1].row_tokens : two[1].next_token) = bp1_out.data(); two[1].logits = g1.data();
        check(s0.decode_batch(ss, two, 2).ok(), "decode_batch (" + std::to_string(bn0) + "+" + std::to_string(bn1) +
                                                    " rows) behind two rolled-back windows succeeds");
        bool batch_ok = std::memcmp(g0.data(), ref[(size_t) (6 + bn0 - 1)].data(), (size_t) V * 4) == 0 &&
                        std::memcmp(g1.data(), ref[(size_t) (11 + bn1 - 1)].data(), (size_t) V * 4) == 0;
        for (int i = 0; i < bn0; ++i) batch_ok = batch_ok && bp0_out[(size_t) i] == ref_pick[(size_t) (6 + i)];
        for (int i = 0; i < bn1; ++i) batch_ok = batch_ok && bp1_out[(size_t) i] == ref_pick[(size_t) (11 + i)];
        check(batch_ok, "batch rows behind rolled-back windows BIT-EXACT");
        check(!s0.window_cold() && s0.window_capture_ms() == 0.0, "a batch window has no lone window's cold mark or capture time");
        bad += window(s0, 6 + std::min(keep, bn0), lone_max, lone_max) + window(s1, 11 + std::min(keep, bn1), lone_max, lone_max);
        check(bad == 0, "lone windows before and after a batch window of which " + std::to_string(std::min(keep, bn0)) +
                            " rows stay BIT-EXACT (" + std::to_string(bad) + " rows differ)");
        }

        // 8. What a window draws beside the greedy picks: seeded draws under penalties (each row behind its own last 64
        // tokens), the picks' log probabilities and a redraw under a mask, each row against its one-row window
        constexpr int kHist = 64, kTop = 5, kStride = kernels::kLogprobStride;
        const std::vector<uint32_t> mask((size_t) (V + 31) / 32, 0x49249249u);   // about every third token
        struct Drawn {
            std::vector<int32_t> pick, masked;
            std::vector<float> lp;
        };
        const auto drawn = [&](int off, int n) {
            Drawn d{std::vector<int32_t>((size_t) n), std::vector<int32_t>((size_t) n), std::vector<float>((size_t) n * kStride)};
            std::vector<int32_t> h;
            for (int i = 0; i < n; ++i) h.insert(h.end(), text.begin() + P0 + off + i + 1 - kHist, text.begin() + P0 + off + i + 1);
            kernels::SamplerParams sp;   // Cascade-3's own temperature 1 and top-k 20
            sp.seed = 1234, sp.counter = (uint64_t) off;
            sp.penalty_last_n = kHist, sp.penalty_repeat = 1.1f, sp.penalty_present = 0.3f;
            model::DecodeRequest r;
            r.tokens = &text[(size_t) (P0 + off)]; r.n_tokens = n; r.pos = P0 + off; r.row_tokens = d.pick.data();
            r.sampling = &sp; r.history = h.data(); r.history_len = kHist;
            bool ok = s0.decode_window(r).ok() && s0.row_logprobs(0, n, d.pick.data(), kTop, d.lp.data()).ok();
            for (int i = 0; i < n; ++i) ok = ok && s0.resample_row(i, 1, mask.data(), nullptr, d.masked[(size_t) i]).ok();
            if (!ok) { std::fprintf(stderr, "a sampled window of %d rows failed\n", n); std::exit(1); }
            return d;
        };
        read_prefix(s0);
        std::vector<Drawn> one;
        for (int i = 0; i < lone_max; ++i) one.push_back(drawn(i, 1));
        int greedy = 0, off_mask = 0;
        for (int i = 0; i < lone_max; ++i) {
            greedy += one[(size_t) i].pick[0] == ref_pick[(size_t) i];
            const uint32_t t = (uint32_t) one[(size_t) i].masked[0];
            off_mask += (mask[t / 32] >> (t % 32) & 1u) == 0;
        }
        check(greedy < lone_max && off_mask == 0, "one-row draws leave the greedy pick (" + std::to_string(greedy) + " of " +
                                                      std::to_string(lone_max) + " take it) and redraws keep to the mask");
        for (const int n : {kRowsT, lone_max}) {
            read_prefix(s0);
            const Drawn d = drawn(0, n);
            int picks = 0, lps = 0, redraws = 0;
            for (int i = 0; i < n; ++i) {
                const Drawn& o = one[(size_t) i];
                picks += d.pick[(size_t) i] != o.pick[0];
                redraws += d.masked[(size_t) i] != o.masked[0];
                lps += std::memcmp(&d.lp[(size_t) i * kStride], o.lp.data(), (size_t) (2 + 2 * kTop) * 4) != 0;
            }
            check(picks + lps + redraws == 0, "a sampled window of " + std::to_string(n) + " rows: draws, log probabilities and masked "
                  "redraws are one-row windows' (" + std::to_string(picks) + ", " + std::to_string(lps) + ", " + std::to_string(redraws) + " differ)");
        }
    }

    if (!dump_path.empty()) {
        std::ofstream out(dump_path, std::ios::binary);
        for (int i = 0; i < N; ++i)
            out.write(reinterpret_cast<const char*>(step_logits[i].data()), (std::streamsize) (V * 4));
        check(out.good(), "dumped logits to " + dump_path);
    }

    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
