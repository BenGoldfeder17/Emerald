// include/basalt/core/capture_tries.hpp - a graph capture that gets another try before it counts as failed.
//
// A capture can fail through no fault of its own: a call that waits for the whole device, made by any thread while it is
// open, invalidates it, and the driver can refuse an instantiation for want of memory it has a moment later.  The work was
// only recorded, nothing ran, so recording it again gives the same graph.
#pragma once

#include "basalt/log.hpp"

#include <exception>
#include <string>

namespace basalt::core {

/// Whether this thread records a capture that can be tried again: launch code without a way back (fp8_tma::cuda_check) throws
/// then instead of ending the process.
inline bool& capture_open() {
    thread_local bool open = false;
    return open;
}
struct CaptureOpen {
    CaptureOpen() : was_(capture_open()) { capture_open() = true; }
    ~CaptureOpen() { capture_open() = was_; }
    CaptureOpen(const CaptureOpen&) = delete;
    CaptureOpen& operator=(const CaptureOpen&) = delete;

private:
    bool was_;
};

/// `record(err)` between a capture's begin and its end: what it throws becomes its failure, so the end is always reached.
template <class Record>
bool record_captured(std::string& err, Record&& record) {
    const CaptureOpen open;
    try {
        return record(err);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

/// One try: what it is to do, and what it says when it fails.
struct CaptureTry {
    bool pdl = false;         ///< record with programmatic dependent launch
    bool disturbed = false;   ///< it failed because something outside it invalidated it (cudaErrorStreamCaptureInvalidated)
    std::string why;
};

/// Calls `once(CaptureTry&)` until it returns true, three times at the most.  `pdl`: whether to record with programmatic
/// dependent launch, null where the capture has no such choice; a failure that was no disturbance turns it off for good, as it
/// may be the reason.  `once` leaves no capture open and no half-made graph behind when it fails.  False with `err` when the
/// last try failed too.
template <class Once>
bool capture_tries(const char* tag, const std::string& what, bool* pdl, Once&& once, std::string& err) {
    constexpr int kTries = 3;
    for (int i = 1;; ++i) {
        CaptureTry t;
        t.pdl = pdl != nullptr && *pdl;
        if (once(t)) return true;
        if (i == kTries) {
            err = t.why;
            return false;
        }
        if (t.pdl && !t.disturbed) {
            basalt::log::warn(tag, "%s failed with programmatic dependent launch (%s): capturing it without", what.c_str(), t.why.c_str());
            *pdl = false;
        } else {
            basalt::log::warn(tag, "%s was not captured (%s): capturing it again", what.c_str(), t.why.c_str());
        }
    }
}

}  // namespace basalt::core
