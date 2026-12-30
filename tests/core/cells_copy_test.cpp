// tests/core/cells_copy_test.cpp - cells written back from host memory (core::cells_copy) stand on the card when it returns: the next
// kernel on another stream reads them, not what the slot held before. No model.
//
// As a conversation's start goes to another slot: the cells of a few positions into spread places, then its running state from
// page-locked memory on the slot's own stream, then a window that reads the cells. On an integrated GPU cudaMemcpy2D returns before the
// bytes have landed; without the wait in cells_copy the array written last still read old here.
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/region_copy.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::core;

namespace {
constexpr size_t kArrays = 12, kRow = 512, kStep = kArrays * kRow;   // six layers' keys and values, a position's side by side
constexpr size_t kStateBytes = size_t(48) << 20;
constexpr int kMost = 384, kTries = 20;

void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) { std::printf("FAIL: cuda: %s\n", cudaGetErrorString(e)); std::exit(1); }
}
void check(bool ok, const std::string& what) {
    if (!ok) { std::printf("FAIL: %s\n", what.c_str()); std::exit(1); }
}

/// The tries, of kTries, after which the card still held old cells.
int stale(int positions, uint8_t* dev, uint8_t* seen, uint8_t* spread, uint8_t* state, CheckpointDeferral& deferral, cudaStream_t stream) {
    const size_t bytes = (size_t) positions * kStep;
    std::vector<std::vector<uint8_t>> host(kArrays, std::vector<uint8_t>((size_t) positions * kRow));
    std::vector<uint8_t> got(bytes);
    int bad = 0;
    for (int t = 0; t < kTries; ++t) {
        const uint8_t now = (uint8_t) (1 + t), old = (uint8_t) (101 + t);
        cuda_check(cudaMemsetAsync(dev, old, bytes, stream));
        cuda_check(cudaStreamSynchronize(stream));
        for (size_t a = 0; a < kArrays; ++a) {
            std::memset(host[a].data(), now, host[a].size());
            check(cells_copy(host[a].data(), dev + a * kRow, 0, host[a].size(), kRow, (int64_t) kStep, false), "the cells are written");
        }
        std::string err;
        check(deferral.restore({{state, {{spread, kStateBytes}}}}, stream, err), "the running state: " + err);
        cuda_check(regions_gather({{dev, bytes}}, seen, stream));   // the next window
        cuda_check(cudaStreamSynchronize(stream));
        cuda_check(cudaMemcpy(got.data(), seen, bytes, cudaMemcpyDeviceToHost));
        bad += got != std::vector<uint8_t>(bytes, now);
    }
    return bad;
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    // every wait below has this end
    std::thread([] {
        std::this_thread::sleep_for(std::chrono::seconds(60));
        std::printf("FAIL: not done after 60 s\n");
        std::fflush(stdout);
        std::_Exit(1);
    }).detach();
    cudaStream_t stream = nullptr;
    uint8_t *dev = nullptr, *seen = nullptr, *spread = nullptr, *state = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cuda_check(cudaMalloc((void**) &dev, kMost * kStep));
    cuda_check(cudaMalloc((void**) &seen, kMost * kStep));
    cuda_check(cudaMalloc((void**) &spread, kStateBytes));
    cuda_check(cudaHostAlloc((void**) &state, kStateBytes, cudaHostAllocDefault));
    std::memset(state, 7, kStateBytes);
    {
        CheckpointDeferral deferral;
        std::string err;
        check(deferral.reserve(kStateBytes, err), "the spare: " + err);
        std::string found;
        for (const int positions : {23, 181, kMost})
            if (const int bad = stale(positions, dev, seen, spread, state, deferral, stream); bad > 0)
                found += " " + std::to_string(bad) + " of " + std::to_string(kTries) + " at " + std::to_string(positions) + " positions;";
        check(found.empty(), "a kernel read old cells after cells_copy:" + found);
    }
    cudaFreeHost(state);
    cudaFree(spread);
    cudaFree(seen);
    cudaFree(dev);
    cudaStreamDestroy(stream);
    std::printf("cells_copy_test: ok\n");
    return 0;
}
