// include/basalt/platform/gpu_usage.hpp - what the operating system says of this process on the GPU: where its GPU
// memory lies, and how long the GPU worked for it and for everybody.  Windows only; elsewhere every reading fails.
#pragma once

#include <cstdint>

namespace basalt::platform {

struct GpuUsage {
    uint64_t gpu_bytes = 0;    ///< this process's allocations that lie in the GPU's own memory
    uint64_t host_bytes = 0;   ///< ... and in Windows' RAM: its page-locked memory, and what Windows moved out
    double own_ms = 0;         ///< how long the GPU's engines worked for this process, a running total
    double all_ms = 0;         ///< ... and for every process, this one included
    bool on_battery = false;   ///< the laptop runs on its battery (an unknown state reads as battery)
};

/// Reads the adapter with this LUID (8 bytes, as CUDA gives it).  One reading takes well under a millisecond.  False when
/// the system does not say it, as of an adapter this process has not used.
bool read_gpu_usage(const char* luid, GpuUsage& out);

}  // namespace basalt::platform
