// src/platform/gpu_usage.cpp - the figures behind Task Manager's GPU columns, asked for this process alone.
#include "basalt/platform/gpu_usage.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <winternl.h>   // NTSTATUS, which windows.h leaves out here

#include <d3dkmthk.h>

#include <cstring>
#endif

namespace basalt::platform {

#ifdef _WIN32
bool read_gpu_usage(const char* luid, GpuUsage& out) {
    out = {};
    if (luid == nullptr) return false;
    // the function is exported by gdi32 but has no import library of its own in every SDK
    using Query = NTSTATUS(APIENTRY*)(const D3DKMT_QUERYSTATISTICS*);
    static const Query query = [] {
        const HMODULE gdi = LoadLibraryExW(L"gdi32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        return gdi == nullptr ? nullptr
                              : reinterpret_cast<Query>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTQueryStatistics")));
    }();
    if (query == nullptr) return false;
    D3DKMT_QUERYSTATISTICS s;
    const auto ask = [&](D3DKMT_QUERYSTATISTICS_TYPE type, ULONG id) {
        std::memset(&s, 0, sizeof s);
        s.Type = type;
        std::memcpy(&s.AdapterLuid, luid, sizeof s.AdapterLuid);
        if (type == D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT || type == D3DKMT_QUERYSTATISTICS_PROCESS_NODE) s.hProcess = GetCurrentProcess();
        if (type == D3DKMT_QUERYSTATISTICS_SEGMENT || type == D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT) s.QuerySegment.SegmentId = id;
        else if (type != D3DKMT_QUERYSTATISTICS_ADAPTER) s.QueryNode.NodeId = id;
        return query(&s) == 0;
    };
    if (!ask(D3DKMT_QUERYSTATISTICS_ADAPTER, 0)) return false;
    const ULONG segments = s.QueryResult.AdapterInformation.NbSegments, nodes = s.QueryResult.AdapterInformation.NodeCount;
    for (ULONG i = 0; i < segments; ++i) {
        if (!ask(D3DKMT_QUERYSTATISTICS_SEGMENT, i)) return false;
        const bool host = s.QueryResult.SegmentInformation.Aperture != 0;
        if (!ask(D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT, i)) return false;
        (host ? out.host_bytes : out.gpu_bytes) += s.QueryResult.ProcessSegmentInformation.BytesCommitted;
    }
    constexpr double kTicksPerMs = 10000.0;   // 100 ns each
    for (ULONG i = 0; i < nodes; ++i) {
        if (!ask(D3DKMT_QUERYSTATISTICS_NODE, i)) return false;
        out.all_ms += (double) s.QueryResult.NodeInformation.GlobalInformation.RunningTime.QuadPart / kTicksPerMs;
        if (!ask(D3DKMT_QUERYSTATISTICS_PROCESS_NODE, i)) return false;
        out.own_ms += (double) s.QueryResult.ProcessNodeInformation.RunningTime.QuadPart / kTicksPerMs;
    }
    SYSTEM_POWER_STATUS power{};
    out.on_battery = !GetSystemPowerStatus(&power) || power.ACLineStatus != 1;
    return true;
}
#else
bool read_gpu_usage(const char*, GpuUsage& out) {
    out = {};
    return false;
}
#endif

}  // namespace basalt::platform
