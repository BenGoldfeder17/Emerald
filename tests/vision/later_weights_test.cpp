// tests/vision/later_weights_test.cpp - Qwen4's image encoder with its weights staged at the start, read at the first picture,
// and read a part at a time where their RAM is not free: the same rows, bit for bit (a pack and a GPU).
#include "basalt/core/model_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/preprocess.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace basalt::vision;

namespace {

constexpr int kTokens = 256;   // the region of a small picture

bool rows_of(CudaEncoder& enc, const std::vector<float>& patches, Size sz, std::vector<float>& rows, std::string& err) {
    void* region = nullptr;
    const size_t bytes = enc.arena_bytes(kTokens);
    if (cudaMalloc(&region, bytes) != cudaSuccess) return err = "no device memory", false;
    const bool ok = enc.attach(region, bytes, kTokens, err) && (enc.encode(patches, sz, rows) || (err = enc.last_error(), false));
    enc.detach();
    cudaFree(region);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_QWEN4_PACK");
    const std::string path = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (path.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Qwen4 pack (argument or BASALT_QWEN4_PACK) or no GPU\n");
        return 77;
    }
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
        failures += !ok;
    };
    std::string err;
    basalt::core::ModelFile file;
    if (!file.open(path, err)) return std::printf("open: %s\n", err.c_str()), 1;
    const basalt::core::FileRange range = file.range("vision/mmproj");
    Image img{320, 256, std::vector<uint8_t>((size_t) 320 * 256 * 3)};
    for (size_t i = 0; i < img.rgb.size(); ++i) img.rgb[i] = (uint8_t) (i * 2654435761u >> 21);
    const Geometry geo;
    const Size sz = fit_size(img.w, img.h, geo);
    std::vector<float> planar, patches, first, later, parts, zeros;
    normalize_planar(to_canvas(img, sz), planar);
    patchify(planar, sz, geo, patches);
    {
        CudaEncoder enc;
        Mmproj mp;
        if (!mp.open(range, err) || !enc.stage(mp, true, err) || !enc.create(err) || !rows_of(enc, patches, sz, first, err))
            return std::printf("staged at the start: %s\n", err.c_str()), 1;
    }
    const uint64_t reserve = basalt::platform::ram_reserve();
    CudaEncoder enc;
    {
        Mmproj mp;
        if (!mp.open(range, err, "qwen3vl_merger", true) || !enc.stage_later(mp, range, "test", err) || !enc.create(err))
            return std::printf("found at the start: %s\n", err.c_str()), 1;
    }
    check(enc.held_bytes() == 0 && basalt::platform::promised_ram() == enc.weights_bytes(), "a start takes no RAM for the weights and promises it");
    const auto t0 = std::chrono::steady_clock::now();
    if (!rows_of(enc, patches, sz, later, err)) return std::printf("the first picture: %s\n", err.c_str()), 1;
    std::printf("      the first picture: %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    check(enc.held_bytes() == enc.weights_bytes(), "the first picture leaves them in RAM");
    check(!first.empty() && later == first, "its rows are those of weights staged at the start");
    enc.release_weights();
    basalt::platform::set_ram_reserve(1ull << 50);
    const auto t1 = std::chrono::steady_clock::now();
    if (!rows_of(enc, patches, sz, parts, err)) return std::printf("a part at a time: %s\n", err.c_str()), 1;
    std::printf("      a part at a time: %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
    basalt::platform::set_ram_reserve(reserve);
    check(enc.held_bytes() == 0 && parts == first, "without the RAM for them the rows are the same, and none is held");
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
