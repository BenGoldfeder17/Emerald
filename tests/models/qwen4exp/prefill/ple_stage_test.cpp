// ple_stage_test - the size of the two page-locked buffers a prompt chunk's n-gram rows pass through (host only).  They hold
// the rows as the table stores them, for the longest chunk a read takes: Qwen4-35B-A3B on the RTX Spark laptop reads
// chunks of 16,384 tokens under a start chunk of 65,536, and must not lock 1 GiB for them.
#include "models/qwen4exp/prefill/ple_stage.hpp"

#include <cstdio>

using namespace basalt::prefill::detail;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
        if (!ok) ++failures;
    };
    // Qwen4-35B-A3B: n_embd 2048, sixteen IQ4_NL rows of 128 values (72 bytes) a token
    constexpr int64_t kEmbd = 2048;
    constexpr size_t kToken = 16 * 72;
    const int64_t laptop = ple_stage_rows(65536, 16384);
    check(laptop == 16384, "the buffers follow the longest chunk of a read, not the start's largest");
    check(ple_stage_rows(4096, 16384) == 4096, "never more than the chunk that is laid out");
    check(ple_stage_rows(65536, 0) == 65536, "a caller that names no read length gets the whole chunk");
    check(2 * ple_stage_bytes(PleFeed::Packed, laptop, kToken, kEmbd) == size_t{36} << 20, "packed rows: 36 MiB for both");
    check(2 * ple_stage_bytes(PleFeed::Tokens, laptop, kToken, kEmbd) < size_t{1} << 20, "a table on the card: token ids only");
    check(2 * ple_stage_bytes(PleFeed::Decoded, 65536, kToken, kEmbd) == size_t{1} << 30, "decoded rows of the largest chunk: 1 GiB");
    check(ple_stage_bytes(PleFeed::Tokens, 1, kToken, kEmbd) == 12, "the ids of one token and the two before it");
    check(ple_stage_bytes(PleFeed::Packed, 0, kToken, kEmbd) == 0 && ple_stage_bytes(PleFeed::Tokens, 0, kToken, kEmbd) == 0,
          "nothing for an empty chunk");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
