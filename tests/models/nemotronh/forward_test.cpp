// tests/models/nemotronh/forward_test.cpp - end-to-end Nemotron-H engine test on a .basalt pack (synthetic or real):
// checks step-by-step decode, multi-token window, prompt prefill_chunk (> kRows), Mamba-2 settle rollback, checkpoint
// save/restore (running_state + save_cells), multi-session decode_batch parity, and pos==0 reset bit-identity.
// Optional `--dump-logits FILE` dumps FP32 logits for external Python/PyTorch reference verification.
// Skips with exit code 77 when no pack (argv[1] or BASALT_NEMOTRONH_PACK) or GPU is present.
#include "models/nemotronh/adapter.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"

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
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) dump_path = argv[++i];
        else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens_arg = argv[++i];
        else if (std::strcmp(argv[i], "--kv") == 0 && i + 1 < argc) kv_fmt = argv[++i];
        else if (std::strcmp(argv[i], "--diag-tier-vram") == 0 && i + 1 < argc) diag_tier_vram = std::atoi(argv[++i]);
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
    req.max_context = 512;
    req.sessions = 2;
    req.kv = kv_fmt;
    req.diag_tier_vram = diag_tier_vram;
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) {
        std::fprintf(stderr, "start failed: %s\n", e.message.c_str());
        return 1;
    }
    check(started.sessions.size() == 2, "started 2 sessions");
    model::ModelSession& s0 = *started.sessions[0];
    model::ModelSession& s1 = *started.sessions[1];
    const int64_t V = started.model->desc().n_vocab;

    // 25 deterministic prompt tokens within vocab (avoid Tekken reserved <SPECIAL_*> 0..999 on full-vocab packs)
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

    if (!dump_path.empty()) {
        std::ofstream out(dump_path, std::ios::binary);
        for (int i = 0; i < N; ++i)
            out.write(reinterpret_cast<const char*>(step_logits[i].data()), (std::streamsize) (V * 4));
        check(out.good(), "dumped logits to " + dump_path);
    }

    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
