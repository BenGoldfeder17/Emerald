// tests/program/machine_defaults_test.cpp - what a start chooses by itself on an integrated GPU under Windows, that a
// setting which was given is kept, and that every other machine keeps the flags' own defaults (CPU only).
#include "basalt/program/machine_defaults.hpp"

#include <cstdio>
#include <string>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

/// A model with a drafter's window of `window` rows and copies of up to `copies` rows.
class Fake final : public model::ModelAdapter {
public:
    Fake(int window, int copies) : window_(window), copies_(copies) {}
    const char* arch() const override { return "fake"; }
    std::string validate(const GgufFile&) const override { return {}; }
    model::ModelDesc describe(const GgufFile&) const override { return {}; }
    model::TokenizerSpec tokenizer_spec() const override { return {}; }
    int max_slots() const override { return 4; }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }
    model::TokenNames token_names() const override { return {}; }
    PreTokenizer pretokenizer() const override { return {}; }
    program::grammar::ToolForm tool_form() const override { return {}; }
    int planned_spec(const program::CommonOptions& o) const override { return o.spec_given ? o.spec : window_; }
    int widest_copy_window(const program::CommonOptions& o) const override { return o.model == "slow drafter" ? 0 : copies_; }

private:
    int window_, copies_;
};

program::CommonOptions served() {
    platform::set_ram_reserve(platform::kDefaultRamReserveBytes);
    program::CommonOptions o;
    o.serve = true;
    return o;
}

}  // namespace

int main() {
    const Fake wide(8, 64), plain(8, 0), no_drafter(0, 64);
    {
        program::CommonOptions o = served();
        const std::string said = program::choose_machine_defaults(o, &wide, true, 1);
        check(o.ram_reserve_mib == 4096 && platform::ram_reserve() == uint64_t(4096) << 20, "4 GiB of RAM stay free for Windows");
        check(o.gpu_wait == "lazy", "the wait for the GPU sleeps");
        check(o.spec == 64 && wide.planned_spec(o) == 64, "a model with wide copy windows runs them");
        check(said == "--ram-reserve-mib 4096, --gpu-wait lazy, --spec 64", "the start names what it chose");
    }
    {
        program::CommonOptions o = served();
        check(program::choose_machine_defaults(o, &wide, false, 1).empty() && o.ram_reserve_mib == 2048 && o.gpu_wait == "auto" &&
                  o.spec == 0 && !o.spec_given && platform::ram_reserve() == platform::kDefaultRamReserveBytes,
              "every other machine keeps the flags' own defaults");
    }
    {   // the values equal the general defaults, so only the mark that they were given can keep them
        program::CommonOptions o = served();
        o.ram_reserve_given = o.gpu_wait_given = o.spec_given = true;
        o.spec = 8;
        check(program::choose_machine_defaults(o, &wide, true, 1).empty() && o.ram_reserve_mib == 2048 && o.gpu_wait == "auto" &&
                  o.spec == 8 && platform::ram_reserve() == platform::kDefaultRamReserveBytes,
              "what was given is kept, the general defaults' own values too");
    }
    {
        program::CommonOptions o = served();
        o.gpu_wait_given = true, o.gpu_wait = "block";
        check(program::choose_machine_defaults(o, &wide, true, 1) == "--ram-reserve-mib 4096, --spec 64" && o.gpu_wait == "block",
              "one setting given leaves the others to the start");
    }
    const auto spec_after = [](const Fake& f, size_t cards, auto&& change) {
        program::CommonOptions o = served();
        change(o);
        (void) program::choose_machine_defaults(o, &f, true, cards);
        return o.spec_given ? o.spec : 0;
    };
    const auto nothing = [](program::CommonOptions&) {};
    check(spec_after(plain, 1, nothing) == 0, "a model without wide copy windows keeps its own window");
    check(spec_after(no_drafter, 1, nothing) == 0, "a pack without a drafter stays at plain decode");
    check(spec_after(wide, 1, [](program::CommonOptions& o) { o.model = "slow drafter"; }) == 0,
          "the adapter is asked about this start: a drafter that wide windows slow down keeps its own");
    check(spec_after(wide, 2, nothing) == 0, "several cards keep the model's own window");
    check(spec_after(wide, 1, [](program::CommonOptions& o) { o.suffix_draft = 0; }) == 0, "prompt lookup off: nothing to widen");
    check(spec_after(wide, 1, [](program::CommonOptions& o) { o.mtp_max_t = 4; }) == 0, "a cap on the drafter's windows is kept");
    check(spec_after(wide, 1, [](program::CommonOptions& o) { o.serve = false; }) == 0, "only a served start widens its windows");
    {
        program::CommonOptions o = served();
        check(program::choose_machine_defaults(o, nullptr, true, 1) == "--ram-reserve-mib 4096, --gpu-wait lazy", "no model open");
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
