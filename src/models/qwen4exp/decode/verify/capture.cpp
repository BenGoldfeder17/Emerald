#include "common.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/ple_loan.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// Whether the zero-doorbell graph is right for the next window: only while every expert of [lb_, le_) is in VRAM
// now (the host table is the one the device copy was uploaded from).  A stage with a device-planned tail changes its
// commit's form with its graphs, so the last commit is settled in the old form first.
bool Verifier::refresh_ar(std::string& err) {
    if (tp_sync_ != nullptr) return true;
    if (!all_resident_ || ar_forced_ || hits_.h_res == nullptr || g_ == nullptr) return true;
    const int64_t ne = g_->n_expert;
    const int32_t* r = hits_.h_res + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
    const bool off = lo < 0;
    if (off == ar_off_) return true;
    if (dm_ != nullptr && !settle_commit(err)) return false;
    ar_off_ = off;
    basalt::log::info("basalt verify", "layers [%lld, %lld) %s", (long long) lb_,
                 (long long) (le_ < 0 ? g_->n_layers : le_),
                 !off ? "are 100% VRAM resident again: the zero-doorbell graph"
                 : dm_ != nullptr ? "have experts out of VRAM: the doorbell graph runs the windows, its MoE tail planned on the device"
                                  : "have experts out of VRAM: the doorbell graph runs the windows, its experts planned on the host");
    return true;
}

// --exp ple_dev (auto-on under --ple-io vram), decided before the first graph that reads PLE rows:
// they gather on the device or copy the host's
void Verifier::pick_ple_dev() {
    if (ple_dev_tried_ || ss_ == nullptr || !ss_->ple.ready() || !ple_stage()) return;
    ple_dev_tried_ = true;
    const bool is_vram = ss_->ple.table != nullptr && ss_->ple.table->mode() == basalt::kernels::PleIo::Vram;
    if (tp_sync_ == nullptr && ss_->ple.table != nullptr && ss_->ple.table->loan() != nullptr &&
        basalt::kernels::ple_loan_dev(*ss_->ple.table, device_, ple_loan_dev_)) {
        const size_t words = basalt::kernels::ple_dev_select_words((size_t) max_t_ * basalt::kernels::PLE_N_HEADS);
        if (cudaHostAlloc((void**) &h_ple_sel_, words * 4, cudaHostAllocMapped) == cudaSuccess &&
            cudaHostGetDevicePointer((void**) &m_ple_sel_, h_ple_sel_, 0) == cudaSuccess) {
            ple_loan_ = ss_->ple.table->loan();
            ple_left_.resize(words);
            return;
        }
        (void) cudaGetLastError();
        basalt::log::warn("basalt ple", "no page-locked RAM for the row numbers: this verifier reads every row from the SSD");
    }
    if (basalt::core::exp_flag("ple_dev", is_vram ? 1 : 0) == 0) return;
    std::string why;
    const basalt::kernels::PleDev* d = basalt::kernels::ple_dev_get(*ss_->ple.table, ss_->ple.consts, why);
    if (d != nullptr && d->device >= 0 && d->device != device_) {
        basalt::log::warn("basalt ple", "device gather off on CUDA%d: VRAM table lives on CUDA%d", device_, d->device);
        return;
    }
    ple_dev_ = d;
    if (ple_dev_ == nullptr) basalt::log::warn("basalt ple", "device gather off: %s", why.c_str());
}

const uint32_t* Verifier::ple_host_rows(const uint32_t* rows, int R, int Rb) {
    using namespace basalt::kernels;
    if (ple_loan_ == nullptr) return rows;
    const size_t n = (size_t) R * PLE_N_HEADS;
    ple_hold_.end();   // (the window before has finished: this one's row numbers go where its kernel read its own)
    ple_hold_ = ple_loan_->reading();
    const uint32_t first = ple_loan_->first_row();
    h_ple_sel_[0] = first;
    std::copy(rows, rows + n, h_ple_sel_ + 1);
    std::fill(h_ple_sel_ + 1 + n, h_ple_sel_ + 1 + (size_t) Rb * PLE_N_HEADS, basalt::ngram::TableLoan::kNone);   // zeros
    return basalt::ngram::TableLoan::below(rows, n, first, ple_left_.data()) == 0 ? nullptr : ple_left_.data();
}

bool Verifier::ple_fetch(const uint32_t* rows, int R, int Rb, std::string& err) {
    const uint32_t* const left = ple_host_rows(rows, R, Rb);
    if (left == nullptr || ss_->ple.table->gather_batch(left, (size_t) R, h_ple_, err)) return true;
    ple_hold_.launched();
    return false;
}

bool Verifier::ple_on_card(const uint32_t* rows, int R, int Rb) {
    std::string none;
    return ple_loan_ != nullptr && ple_loan_->full() && ple_fetch(rows, R, Rb, none);
}

void Verifier::ple_copy_rows(int64_t T, void* stream) {
    using namespace basalt::kernels;
    if (ple_loan_ == nullptr) copy_from_mapped(ple_, m_ple_, T * g_->n_embd, stream);
    else ple_dev_select_rows(ple_loan_dev_, m_ple_sel_, m_ple_, false, (size_t) T * PLE_N_HEADS, ple_, stream);
}

bool Verifier::capture(int T, std::string& err) {
    const OnDevice on_device(device_);
    pick_ple_dev();
    cudaGraphExec_t& exec_t = ar_off_ ? exec_nr_[T] : exec_[T];
    bool& stale_t = ar_off_ ? stale_nr_[T] : stale_[T];
    if (exec_t != nullptr && !stale_t) return true;
    const std::string what = "the " + std::to_string(T) + "-token window";
    const auto once = [&](CaptureTry& t) {
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            t.why = "verify: begin capture failed";
            return false;
        }
        std::string rerr;
        pdl_rec_ = t.pdl;
        basalt::kernels::pdl_count() = 0;
        const bool ok = record_captured(rerr, [&](std::string& e) { return record_window(T, cs_, e); });
        pdl_rec_ = false;
        const long pdl_n = basalt::kernels::pdl_count();
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
        const bool updated = exec_t != nullptr && stale_t;
        cudaError_t ie = cudaSuccess;
        if (ok && ce == cudaSuccess && !place_graph(exec_t, stale_t, graph, cudaGraphInstantiateFlagUseNodePriority)) ie = cudaGetLastError();
        if (graph != nullptr) cudaGraphDestroy(graph);
        if (!ok || ce != cudaSuccess || ie != cudaSuccess) {
            t.disturbed = ce == cudaErrorStreamCaptureInvalidated;
            t.why = !ok ? rerr : std::string(ce != cudaSuccess ? "verify: end capture: " : "verify: instantiate: ") +
                                     cudaGetErrorString(ce != cudaSuccess ? ce : ie);
            (void) cudaGetLastError();
            if (exec_t != nullptr) cudaGraphExecDestroy(exec_t);
            exec_t = nullptr;
            stale_t = false;
            return false;
        }
        const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
        const cudaError_t us = cudaStreamSynchronize(cs_);
        if (updated) return true;   // (a graph pointed at another session: no new capture to report)
        if (t.pdl)
            basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s), %ld programmatic "
                                 "dependent launches", T, cudaGetErrorString(ue), cudaGetErrorString(us), pdl_n);
        else
            basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s)", T,
                         cudaGetErrorString(ue), cudaGetErrorString(us));
        return true;
    };
    return capture_with_pdl(what, once, err);
}

bool Verifier::capture_with_pdl(const std::string& what, const std::function<bool(CaptureTry&)>& once, std::string& err) {
    const bool asked = basalt::kernels::pdl_requested() && !pdl_off_;
    bool pdl = asked;
    const bool ok = capture_tries("basalt verify", what, &pdl, once, err);
    pdl_off_ = pdl_off_ || (asked && !pdl);
    return ok;
}

bool Verifier::place_graph(cudaGraphExec_t& ex, bool& stale, cudaGraph_t graph, unsigned long long flags) {
    if (ex != nullptr && stale) {
        stale = false;
        cudaGraphExecUpdateResultInfo info{};
        if (cudaGraphExecUpdate(ex, graph, &info) == cudaSuccess) return true;
        (void) cudaGetLastError();   // not the same work (the driver says why in info): a new instance
        cudaGraphExecDestroy(ex);
        ex = nullptr;
    }
    stale = false;
    if (ex != nullptr) return true;
    return cudaGraphInstantiateWithFlags(&ex, graph, flags) == cudaSuccess;
}

}  // namespace basalt::core
