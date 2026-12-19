// tests/core/vmm_charge_probe.hpp - when the free-memory reading counts a physical allocation of the virtual memory API.
//
// The KV floor's tests watch the free reading to see that pages taken from a held floor take no device memory. They
// assume the reading counts a physical allocation from the moment it is created (cuMemCreate), as the Linux driver does.
// Under Windows (WDDM, seen on the N1X) the reading counts it only once it has been mapped and written, and then for as
// long as the handle lives, mapped or not: a held floor's pages show in the reading the first time a session takes
// each of them, and never again after. The probe tells the two apart on a piece of `bytes`; a driver that does neither
// is reported as Unknown, and the tests then keep the create-time rule (and fail).
#pragma once

#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace basalt::test {

enum class VmmCharge { AtCreate, AtFirstMap, Unknown };

/// Creates, maps, writes and unmaps a piece of `bytes` (a multiple of the granularity) and reads `free_now` between the
/// steps: AtCreate when the create took the bytes, AtFirstMap when only the mapped and written piece did and it still
/// counts once unmapped while its handle lives.
template <class FreeNow>
VmmCharge probe_vmm_charge(FreeNow free_now, uint64_t bytes) {
    namespace vmm = basalt::core::vmm;
    const auto taken = [&](size_t from, size_t to) { return from > to && from - to >= bytes / 2; };
    const size_t f0 = free_now();
    const unsigned long long h = vmm::create(bytes);
    if (h == 0) return VmmCharge::Unknown;
    const size_t f1 = free_now();
    uint8_t* va = vmm::reserve(bytes);
    VmmCharge out = VmmCharge::Unknown;
    if (va != nullptr && vmm::map_handle(va, bytes, h)) {
        const bool written = cudaMemset(va, 0, (size_t) bytes) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
        const size_t f2 = free_now();
        vmm::unmap_only(va, bytes);
        const size_t f3 = free_now();
        if (taken(f0, f1)) out = VmmCharge::AtCreate;
        else if (written && taken(f0, f2) && taken(f0, f3)) out = VmmCharge::AtFirstMap;
        std::printf("vmm charge probe, %llu MiB: free %zu MiB, created %zu, mapped and written %zu, unmapped %zu: %s\n",
                    (unsigned long long) (bytes >> 20), f0 >> 20, f1 >> 20, f2 >> 20, f3 >> 20,
                    out == VmmCharge::AtCreate     ? "counted at create"
                    : out == VmmCharge::AtFirstMap ? "counted from the first map (WDDM)"
                                                   : "neither");
    }
    vmm::release(h);
    if (va != nullptr) vmm::release_range(va, bytes);
    return out;
}

}  // namespace basalt::test
