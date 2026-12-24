// tests/models/qwen4exp/mtp_plan_bytes_test.cpp - what the draft layer's load() allocates from VRAM (the expert
// cache sizing reserves it): the pack's dense section plus the routed experts' Q2_0 blobs.  Host only.
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/mtp_scratch.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        std::exit(1);
    }
}
}  // namespace

// A draft call's outputs in the engine's own order, the drafts before their probabilities (serve/engine.hpp): what the call
// writes stays in its arrays for every window width, so the probabilities of the drafts it made are the caller's to read.
void draft_outputs() {
    using basalt::core::kMtpChainMax;
    for (int max_t : {2, 8, 16, 17, 32, 33, 48, basalt::kernels::kVerifySegMaxT}) {
        constexpr int kHeld = kMtpChainMax + 16;
        std::vector<uint32_t> held((size_t) 4 * kHeld, 7u);
        auto* drafts = reinterpret_cast<int32_t*>(held.data());
        auto* probs = reinterpret_cast<float*>(held.data() + kHeld);
        const int n = std::min(5, max_t - 1);
        for (int j = 0; j < n; ++j) { drafts[j] = 100 + j; probs[j] = 0.5f; }
        basalt::core::mtp_end_drafts(n, max_t, drafts, probs);
        bool kept = true, zeroed = true, inside = true;
        for (int j = 0; j < n; ++j) kept = kept && drafts[j] == 100 + j && probs[j] == 0.5f;
        for (int j = n; j < std::min(max_t - 1, kMtpChainMax); ++j) zeroed = zeroed && drafts[j] == 0 && probs[j] == 0.0f;
        for (int j = 2 * kHeld; j < 4 * kHeld; ++j) inside = inside && held[(size_t) j] == 7u;
        const std::string at = " with windows of " + std::to_string(max_t) + " rows";
        check(kept, ("a draft call keeps the drafts and probabilities it made" + at).c_str());
        check(zeroed, ("a draft call zeroes what is behind them" + at).c_str());
        check(inside, ("a draft call writes nothing past its outputs" + at).c_str());
    }
}

int main() {
    draft_outputs();
    using basalt::core::mtp_detail::draft_q8_bytes;
    using basalt::kernels::native_q8_1_bytes;
    for (int t : {1, 2, 3, 4, 8}) {
        const int hidden = std::min(8, t * 4);
        for (int width : {2048, 2560}) {
            const int attention = width == 2048 ? 4096 : 6144;
            const auto bytes = draft_q8_bytes(width, attention, 4, t);
            check(bytes >= native_q8_1_bytes(width, hidden), "the hidden input chunk fits");
            check(bytes >= native_q8_1_bytes(attention, t), "the attention rows fit");
            if (t >= 4) check(bytes == native_q8_1_bytes(attention, t), "a wide enough window needs no extra bytes");
        }
    }

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "basalt_mtp_plan_bytes_test";
    std::filesystem::create_directories(dir);
    const basalt::core::ModelGeometry g{};
    basalt::core::ModelGeometry gg = g;
    gg.n_expert = 4;
    gg.n_embd = 2048;
    gg.n_ff = 512;
    const uint64_t blob = basalt::kernels::cpu::q2_blob_bytes(gg.n_embd, gg.n_ff);
    check(blob > 0, "the Q2_0 blob size at the draft layer's widths");
    const uint64_t n = 8192;
    const auto dense = dir / "dense";
    const auto index = dir / "index";
    const auto experts = dir / "experts";
    {
        std::ofstream f(dense, std::ios::binary);
        const std::string pad((size_t) n, 'x');
        f.write(pad.data(), (std::streamsize) n);
    }
    {
        std::ofstream f(index);
        f << "fc_hidden.weight bf16 16 256 0 " << n << "\n";
    }
    {
        std::ofstream f(experts, std::ios::binary);
        const std::string pad((size_t) (4 * blob), 'y');
        f.write(pad.data(), (std::streamsize) (4 * blob));
    }
    basalt::core::MtpFiles files;
    files.dense = basalt::core::FileRange(dense.string(), 0, n);
    files.index = basalt::core::FileRange(index.string(), 0, 0);
    files.experts = basalt::core::FileRange(experts.string(), 0, 0);
    uint64_t out = 0;
    std::string err;
    check(basalt::core::MtpDrafter::plan_bytes(files, gg, out, err), "plan_bytes computed");
    check(out == n + 4 * blob, "plan_bytes = the dense section + the experts' blobs");
    const basalt::core::ModelGeometry d = basalt::core::MtpDrafter::draft_geometry(files, gg);
    check(d.n_expert == 4, "draft_geometry counts the experts file's blobs");
    std::printf("mtp_plan_bytes_test: %d checks ok (dense %llu + 4 x %llu = %llu bytes)\n", checks,
                (unsigned long long) n, (unsigned long long) blob, (unsigned long long) out);
    return 0;
}
