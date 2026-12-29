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
    using OpenLuid = NTSTATUS(APIENTRY*)(D3DKMT_OPENADAPTERFROMLUID*);
    using QueryInfo = NTSTATUS(APIENTRY*)(const D3DKMT_QUERYADAPTERINFO*);
    using CloseAdapter = NTSTATUS(APIENTRY*)(const D3DKMT_CLOSEADAPTER*);
    struct GdiApi {
        Query query = nullptr;
        OpenLuid open_luid = nullptr;
        QueryInfo query_info = nullptr;
        CloseAdapter close_adapter = nullptr;
    };
    static const GdiApi api = [] {
        GdiApi a;
        const HMODULE gdi = LoadLibraryExW(L"gdi32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (gdi == nullptr) return a;
        a.query = reinterpret_cast<Query>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTQueryStatistics")));
        a.open_luid = reinterpret_cast<OpenLuid>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTOpenAdapterFromLuid")));
        a.query_info = reinterpret_cast<QueryInfo>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTQueryAdapterInfo")));
        a.close_adapter = reinterpret_cast<CloseAdapter>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTCloseAdapter")));
        return a;
    }();
    if (api.query == nullptr) return false;
    D3DKMT_QUERYSTATISTICS s;
    const auto ask = [&](D3DKMT_QUERYSTATISTICS_TYPE type, ULONG id) {
        std::memset(&s, 0, sizeof s);
        s.Type = type;
        std::memcpy(&s.AdapterLuid, luid, sizeof s.AdapterLuid);
        if (type == D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT || type == D3DKMT_QUERYSTATISTICS_PROCESS_NODE) s.hProcess = GetCurrentProcess();
        if (type == D3DKMT_QUERYSTATISTICS_SEGMENT || type == D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT) s.QuerySegment.SegmentId = id;
        else if (type != D3DKMT_QUERYSTATISTICS_ADAPTER) s.QueryNode.NodeId = id;
        return api.query(&s) == 0;
    };
    if (!ask(D3DKMT_QUERYSTATISTICS_ADAPTER, 0)) return false;
    const ULONG segments = s.QueryResult.AdapterInformation.NbSegments, nodes = s.QueryResult.AdapterInformation.NodeCount;
    for (ULONG i = 0; i < segments; ++i) {
        if (!ask(D3DKMT_QUERYSTATISTICS_SEGMENT, i)) return false;
        const bool host = s.QueryResult.SegmentInformation.Aperture != 0;
        if (!ask(D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT, i)) return false;
        (host ? out.host_bytes : out.gpu_bytes) += s.QueryResult.ProcessSegmentInformation.BytesCommitted;
    }
    // Filter WDDM nodes to 3D / Compute engines so unrelated engines (Video Decode/Encode, Copy, Security) do not inflate `others`.
    D3DKMT_HANDLE adapter = 0;
    if (api.open_luid != nullptr && api.query_info != nullptr && api.close_adapter != nullptr) {
        D3DKMT_OPENADAPTERFROMLUID op{};
        std::memcpy(&op.AdapterLuid, luid, sizeof op.AdapterLuid);
        if (api.open_luid(&op) == 0) adapter = op.hAdapter;
    }
    constexpr double kTicksPerMs = 10000.0;   // 100 ns each
    bool filtered_any = false;
    double all_raw = 0.0, own_raw = 0.0;
    for (ULONG i = 0; i < nodes; ++i) {
        if (!ask(D3DKMT_QUERYSTATISTICS_NODE, i)) {
            if (adapter != 0) { D3DKMT_CLOSEADAPTER cl{adapter}; api.close_adapter(&cl); }
            return false;
        }
        const double n_all = (double) s.QueryResult.NodeInformation.GlobalInformation.RunningTime.QuadPart / kTicksPerMs;
        if (!ask(D3DKMT_QUERYSTATISTICS_PROCESS_NODE, i)) {
            if (adapter != 0) { D3DKMT_CLOSEADAPTER cl{adapter}; api.close_adapter(&cl); }
            return false;
        }
        const double n_own = (double) s.QueryResult.ProcessNodeInformation.RunningTime.QuadPart / kTicksPerMs;
        all_raw += n_all;
        own_raw += n_own;
        bool use = adapter == 0;
        if (adapter != 0) {
            D3DKMT_NODEMETADATA meta{};
            meta.NodeOrdinalAndAdapterIndex = i;
            D3DKMT_QUERYADAPTERINFO qi{};
            qi.hAdapter = adapter;
            qi.Type = KMTQAITYPE_NODEMETADATA;
            qi.pPrivateDriverData = &meta;
            qi.PrivateDriverDataSize = sizeof meta;
            if (api.query_info(&qi) == 0) {
                const DXGK_ENGINE_TYPE et = meta.NodeData.EngineType;
                // Count 3D and Other (Compute/CUDA) engines; exclude Video Decode/Encode, Copy, Overlay, Crypto.
                use = et == DXGK_ENGINE_TYPE_3D || et == DXGK_ENGINE_TYPE_OTHER;
                filtered_any = true;
            } else {
                use = true;
            }
        }
        if (use) {
            out.all_ms += n_all;
            out.own_ms += n_own;
        }
    }
    if (adapter != 0) {
        D3DKMT_CLOSEADAPTER cl{adapter};
        api.close_adapter(&cl);
    }
    if (adapter != 0 && !filtered_any) {
        out.all_ms = all_raw;
        out.own_ms = own_raw;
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
