// tests/core/copy_crew_test.cpp - core::CopyCrew: every byte in place when a call returns, call after call, with and without helpers.
#include "basalt/core/copy_crew.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::core::CopyCrew;

namespace {

int check(int helpers) {
    CopyCrew crew;
    crew.start(helpers);
    if (crew.helpers() != helpers) return std::printf("%d helpers of %d started\n", crew.helpers(), helpers), 1;
    crew.run({});
    const std::vector<uint64_t> sizes = {1, CopyCrew::kPiece - 1, CopyCrew::kPiece, 3 * CopyCrew::kPiece + 17, 0, 4096};
    uint64_t total = 0;
    for (uint64_t n : sizes) total += n;
    std::vector<uint8_t> src(total), dst(total);
    for (int call = 0; call < 400; ++call) {   // the pieces of a call are written over for the next one: a late claim would show
        for (uint64_t i = 0; i < total; i += 97) src[i] = (uint8_t) (i * 31 + call);
        std::vector<CopyCrew::Copy> copies;
        uint64_t at = 0;
        const size_t blobs = 1 + (size_t) call % sizes.size();
        for (size_t b = 0; b < blobs; ++b) {
            copies.push_back({dst.data() + at, src.data() + at, sizes[b]});
            at += sizes[b];
        }
        crew.run(copies);
        for (uint64_t i = 0; i < at; ++i)
            if (dst[i] != src[i]) return std::printf("%d helpers, call %d: byte %llu differs\n", helpers, call, (unsigned long long) i), 1;
    }
    return 0;
}

}  // namespace

int main() {
    int bad = 0;
    for (int helpers : {0, 1, 5}) bad += check(helpers);
    std::printf(bad ? "copy_crew_test: FAILED\n" : "copy_crew_test: ok\n");
    return bad;
}
