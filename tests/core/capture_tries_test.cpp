// capture_tries_test - a graph capture gets more than one try (core/capture_tries.hpp): the second one after a disturbance keeps
// programmatic dependent launch, another failure gives it up, and three failures are one.  No GPU.
#include "basalt/core/capture_tries.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(const char* what, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

struct Step {
    bool ok, disturbed;
};
// what each try was asked for ('P' with dependent launch, '-' without), and whether it ended well
std::string run(const std::vector<Step>& steps, bool* pdl, bool& ok, std::string& err) {
    std::string asked;
    size_t i = 0;
    ok = basalt::core::capture_tries("test", "a window", pdl, [&](basalt::core::CaptureTry& t) {
        asked += t.pdl ? 'P' : '-';
        const Step s = i < steps.size() ? steps[i] : Step{false, false};
        ++i;
        t.disturbed = s.disturbed;
        t.why = "failure " + std::to_string(i);
        return s.ok;
    }, err);
    return asked;
}
}  // namespace

int main() {
    bool ok = false, pdl = true;
    std::string err;
    check("one try when it works", run({{true, false}}, &pdl, ok, err) == "P" && ok && pdl && err.empty());
    check("a disturbed capture is recorded again as it was", run({{false, true}, {true, false}}, &pdl, ok, err) == "PP" && ok && pdl);
    check("another failure gives dependent launch up", run({{false, false}, {true, false}}, &pdl, ok, err) == "P-" && ok && !pdl);
    check("and it stays given up", run({{true, false}}, &pdl, ok, err) == "-" && ok && !pdl);
    pdl = true;
    check("a disturbance, then a failure of its own", run({{false, true}, {false, false}, {true, false}}, &pdl, ok, err) == "PP-" && ok && !pdl);
    check("a capture without the choice is tried again too", run({{false, true}, {false, false}, {true, false}}, nullptr, ok, err) == "---" && ok);
    check("three failures are one, with the last reason", run({}, nullptr, ok, err) == "---" && !ok && err == "failure 3");
    using basalt::core::capture_open;
    bool inside = false;
    const bool threw = !basalt::core::record_captured(err, [&](std::string&) -> bool {
        inside = capture_open();
        throw std::runtime_error("a launch failed");
    });
    check("what a launch throws ends the recording, not the process", threw && inside && !capture_open() && err == "a launch failed");
    std::printf("%s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
