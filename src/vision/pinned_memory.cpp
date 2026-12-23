// src/vision/pinned_memory.cpp - the page-locked memory of the CUDA runtime for basalt/vision/host_weights.hpp.
#include "basalt/vision/host_weights.hpp"

#include <cuda_runtime.h>

namespace basalt::vision {

const HostMemorySource kPinnedHostMemory = {
    [](size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable) == cudaSuccess) return p;
        (void) cudaGetLastError();
        return nullptr;
    },
    [](void* p) {
        if (cudaFreeHost(p) != cudaSuccess) (void) cudaGetLastError();
    }};

}  // namespace basalt::vision
