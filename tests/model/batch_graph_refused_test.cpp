// tests/model/batch_graph_refused_test.cpp - a graph the device has no memory for (core/graph.hpp, model/batch_driver.hpp): refused
// at the end of its capture, at its first launch or at a later one, its window runs direct and exactly once. The runtime is a fake
// that counts what runs: no GPU, and the case is reached on a driver that pages device memory too.
#include "basalt/model/batch_driver.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// The runtime: a step of work counts when it runs, a capture counts its steps, a launch runs them all or none.
struct Runtime {
    int ran = 0;        // steps run
    int captured = 0;   // steps in the open capture
    bool capturing = false;
    int graphs = 0;     // executables alive
    cudaError_t last = cudaSuccess;
    cudaError_t instantiate = cudaSuccess, launch = cudaSuccess, record = cudaSuccess, sync = cudaSuccess;   // the next call's status, once
    void step() { ++(capturing ? captured : ran); }
    cudaError_t answer(cudaError_t& next) {
        const cudaError_t e = next;
        next = cudaSuccess;
        if (e != cudaSuccess) last = e;
        return e;
    }
};
Runtime rt;
struct Exec { int steps; };
}  // namespace

namespace basalt::platform {
void sleep_precise(int64_t) {}   // (--gpu-wait lazy, not used here)
}  // namespace basalt::platform

extern "C" {
cudaError_t CUDARTAPI cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) {
    rt.capturing = true;
    rt.captured = 0;
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamEndCapture(cudaStream_t, cudaGraph_t* g) {
    rt.capturing = false;
    *g = reinterpret_cast<cudaGraph_t>(new Exec{rt.captured});
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaGraphGetNodes(cudaGraph_t g, cudaGraphNode_t*, size_t* n) {
    *n = (size_t) reinterpret_cast<Exec*>(g)->steps;
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaGraphInstantiate(cudaGraphExec_t* ex, cudaGraph_t g, unsigned long long) {
    if (const cudaError_t e = rt.answer(rt.instantiate); e != cudaSuccess) return e;
    *ex = reinterpret_cast<cudaGraphExec_t>(new Exec{*reinterpret_cast<Exec*>(g)});
    ++rt.graphs;
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaGraphInstantiateWithFlags(cudaGraphExec_t* ex, cudaGraph_t g, unsigned long long flags) {
    return cudaGraphInstantiate(ex, g, flags);
}
cudaError_t CUDARTAPI cudaGraphDestroy(cudaGraph_t g) {
    delete reinterpret_cast<Exec*>(g);
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaGraphExecDestroy(cudaGraphExec_t ex) {
    delete reinterpret_cast<Exec*>(ex);
    --rt.graphs;
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaGraphLaunch(cudaGraphExec_t ex, cudaStream_t) {
    if (const cudaError_t e = rt.answer(rt.launch); e != cudaSuccess) return e;
    rt.ran += reinterpret_cast<Exec*>(ex)->steps;
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int) {
    *e = reinterpret_cast<cudaEvent_t>(&rt);
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t, cudaStream_t) { return rt.answer(rt.record); }
cudaError_t CUDARTAPI cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t) { return rt.answer(rt.sync); }
cudaError_t CUDARTAPI cudaStreamQuery(cudaStream_t) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaGetLastError(void) {
    const cudaError_t e = rt.last;
    rt.last = cudaSuccess;
    return e;
}
const char* CUDARTAPI cudaGetErrorString(cudaError_t e) { return e == cudaErrorMemoryAllocation ? "out of memory" : "another error"; }
}

namespace {
using namespace basalt::model;

class Fake final : public BatchSession {
public:
    explicit Fake(BatchShared* sh) : sh_(sh) {}
    Result decode_window(const DecodeRequest&) override { return {}; }
    Result prefill_chunk(const PrefillRequest&) override { return {}; }

protected:
    const char* batch_name() const override { return "fake"; }
    int64_t batch_context() const override { return 4096; }
    BatchShared& batch_shared() override { return *sh_; }
    cudaStream_t batch_stream() const override { return nullptr; }
    int batch_rows() const override { return 16; }
    bool batch_reserve(const DecodeRequest&, std::string&) override { return true; }
    bool batch_stage(const BatchView&, GraphLru<basalt::core::CapturedGraph>::Key&, std::string&) override { return true; }
    bool batch_forward(const BatchView&, std::string&) override {
        rt.step();
        return true;
    }
    void batch_take(const BatchView&, int) override {}
    const int32_t* batch_draw(const BatchView&, int, std::string&) override { return pick_; }

private:
    BatchShared* sh_;
    int32_t pick_[4] = {7, 7, 7, 7};
};

struct Two {   // two conversations of one model; a window of `rows` rows each
    BatchShared sh;
    Fake a{&sh}, b{&sh};
    int64_t pos = 10;
    Result window(int rows = 1) {
        const std::vector<int32_t> t((size_t) rows, 1);
        int32_t out[2] = {};
        DecodeRequest r[2];
        for (int i = 0; i < 2; ++i) r[i].tokens = t.data(), r[i].n_tokens = rows, r[i].pos = pos, r[i].next_token = &out[i];
        pos += rows;
        ModelSession* peers[2] = {&a, &b};
        return a.decode_batch(peers, r, 2);
    }
};

// One graph on its own: what `launch` tells about a failure, and what graph_without_memory makes of it.
void one_graph() {
    rt = Runtime{};
    basalt::core::CapturedGraph g;
    std::string err;
    cudaError_t launched = cudaErrorUnknown;
    const bool made = g.begin(nullptr, err) && (rt.step(), true) && g.end(nullptr, err);
    check(made && g.launch(nullptr, err, &launched) && launched == cudaSuccess && rt.ran == 1, "a graph's launch runs its step");
    rt.launch = cudaErrorMemoryAllocation;
    check(!g.launch(nullptr, err, &launched) && launched == cudaErrorMemoryAllocation && rt.ran == 1, "a launch without memory says so");
    check(basalt::core::graph_without_memory(launched, nullptr, "one graph", err) && err.empty() && cudaGetLastError() == cudaSuccess,
          "it may run direct, with nothing left of the error");
    rt.launch = cudaErrorLaunchFailure;
    check(!g.launch(nullptr, err, &launched) && !basalt::core::graph_without_memory(launched, nullptr, "one graph", err) && !err.empty(),
          "a launch that failed for another reason stays failed");
    rt.record = cudaErrorMemoryAllocation;
    check(!g.launch(nullptr, err, &launched) && launched == cudaSuccess && rt.ran == 2 &&
              !basalt::core::graph_without_memory(launched, nullptr, "one graph", err),
          "without memory for the event behind the launch, the graph runs: its step is not launched again");
    rt.launch = cudaErrorMemoryAllocation;
    check(!g.launch(nullptr, err, &launched), "a launch without memory");
    rt.sync = cudaErrorLaunchFailure;
    check(!basalt::core::graph_without_memory(launched, nullptr, "one graph", err), "a stream that failed meanwhile is a failure");
}
}  // namespace

int main() {
    one_graph();
    check(rt.graphs == 0, "the graph is gone");
    for (const int refused_at : {2, 3, 4, 7}) {   // the window that meets the refusal: the second captures, the third launches first
        rt = Runtime{};
        Two t;
        bool ok = true;
        for (int i = 1; i <= 9; ++i) {
            const int before = rt.ran;
            if (i == refused_at) (i == 2 ? rt.instantiate : rt.launch) = cudaErrorMemoryAllocation;
            ok = t.window().ok() && rt.ran == before + 1 && ok;
        }
        check(ok, ("nine windows, the graph refused at window " + std::to_string(refused_at) + ": each runs once").c_str());
        check(t.sh.graphs.size() == 0 && rt.graphs == 0, "its graph is dropped and not made again");
        for (int i = 0; i < 3; ++i) ok = t.window(2).ok() && ok;
        check(ok && t.sh.graphs.size() == 1, "another composition gets its graph");
    }
    {   // what is not for lack of memory still fails the window
        rt = Runtime{};
        Two t;
        check(t.window().ok() && t.window().ok(), "a composition with its graph");
        rt.launch = cudaErrorLaunchFailure;
        check(!t.window().ok() && rt.ran == 2, "a launch that fails for another reason fails the window");
        rt.record = cudaErrorMemoryAllocation;
        check(!t.window().ok() && rt.ran == 3, "a launched graph is not run a second time");
    }
    check(rt.graphs == 0, "every graph is gone");
    std::printf(failures == 0 ? "all ok\n" : "%d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
