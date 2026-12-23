// tests/models/mistral5/vision_weights_test.cpp - Mistral 5's image encoder with its weights in one block of RAM and read a
// part at a time where that RAM is not free: the same rows, bit for bit (a pack and a GPU).
#include "basalt/platform/memory.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace basalt::models::mistral5;

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MISTRAL5_PACK");
    const std::string path = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (path.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Mistral 5 pack (argument or BASALT_MISTRAL5_PACK) or no GPU\n");
        return 77;
    }
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
        failures += !ok;
    };
    Pack pack;
    std::string err;
    if (!open_pack(path, pack, err)) return std::printf("open: %s\n", err.c_str()), 1;
    ImageEncoder enc;
    if (!enc.stage(pack, path, err)) return std::printf("stage: %s\n", err.c_str()), 1;
    check(enc.held_bytes() == 0 && basalt::platform::promised_ram() == enc.weights_bytes(), "a start takes no RAM for the weights and promises it");
    const ImagePlan p = plan_image(320, 256, pack.geo.v_image);
    std::vector<float> planar((size_t) 3 * p.w() * p.h()), whole, parts;
    for (size_t i = 0; i < planar.size(); ++i) planar[i] = (float) ((i * 2654435761u >> 21) & 255) / 64.f - 2.f;
    const uint64_t reserve = basalt::platform::ram_reserve();
    for (const bool block : {true, false}) {
        basalt::platform::set_ram_reserve(block ? 0 : 1ull << 50);
        const auto t0 = std::chrono::steady_clock::now();
        if (!enc.run(planar, p, block ? whole : parts, err)) return std::printf("run: %s\n", err.c_str()), 1;
        std::printf("      %s: %.2f s\n", block ? "the first picture" : "a part at a time",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        check(enc.held_bytes() == (block ? enc.weights_bytes() : 0), block ? "the weights stay in RAM" : "nothing stays in RAM");
        enc.release();
    }
    basalt::platform::set_ram_reserve(reserve);
    check(!whole.empty() && whole == parts, "the rows are the same");
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
