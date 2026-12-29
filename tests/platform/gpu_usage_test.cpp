// tests/platform/gpu_usage_test.cpp - this process's figures on every graphics adapter the system lists (gpu_usage.hpp):
// an adapter that does not exist gives no figures, nor does one this process has not used; where there are some, they fit.
#include "basalt/platform/gpu_usage.hpp"

#include <cstdio>
#include <cstring>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <dxgi1_4.h>
#endif

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int main() {
    using basalt::platform::GpuUsage;
    using basalt::platform::read_gpu_usage;
    GpuUsage u;
    u.host_bytes = 1;
    CHECK(!read_gpu_usage(nullptr, u) && u.host_bytes == 0);
    const char nobody[8] = {'\x7f', '\x7f', '\x7f', '\x7f', '\x7f', '\x7f', '\x7f', '\x7f'};
    CHECK(!read_gpu_usage(nobody, u));
    int adapters = 0;
#ifdef _WIN32
    IDXGIFactory1* factory = nullptr;
    if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**) &factory))) {
        IDXGIAdapter1* adapter = nullptr;
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; ++i) {
            DXGI_ADAPTER_DESC1 d{};
            if (SUCCEEDED(adapter->GetDesc1(&d)) && (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
                char luid[8];
                std::memcpy(luid, &d.AdapterLuid, sizeof luid);
                GpuUsage a, b;
                if (read_gpu_usage(luid, a) && read_gpu_usage(luid, b)) {
                    CHECK(b.all_ms >= a.all_ms && a.own_ms >= 0 && a.own_ms <= a.all_ms);
                    CHECK(a.gpu_bytes < (1ull << 30));   // this program holds next to nothing
                }
                ++adapters;
            }
            adapter->Release();
        }
        factory->Release();
    }
#endif
    if (g_fail == 0) std::printf("gpu_usage_test: ok, %d adapter(s)\n", adapters);
    return g_fail == 0 ? 0 : 1;
}
