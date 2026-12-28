// tests/program/doctor_test.cpp - what `basalt doctor` says about a machine it is handed (no GPU, no driver needed).
#include "doctor.hpp"

#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

using namespace basalt::program::cli;

namespace {
bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }
}  // namespace

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%-70s %s\n", what, ok ? "ok" : "FAIL");
        failures += !ok;
    };

    {
        const Finding f = check_driver(0, "", 13);
        check(f.problem && has(f.text, "no NVIDIA driver") && has(f.text, "nvidia.com/drivers"), "no driver: a problem with the fix");
    }
    {
        const Finding f = check_driver(12080, "570.86.10", 13, "580");
        check(f.problem && has(f.text, "570.86.10") && has(f.text, "CUDA 12.8") && has(f.text, "580 or newer"),
              "a CUDA 12.8 driver: too old, named with its version and the fix");
    }
    {
        const Finding f = check_driver(0, "610.12", 13, "616.41");
        check(f.problem && has(f.text, "the NVIDIA driver 610.12 gives this program no CUDA") && has(f.text, "release 616.41 or newer"),
              "a driver without CUDA for this GPU: named, with the release that has it");
    }
    {
        const Finding f = check_driver(0, "621.24", 13, "616.41");
        check(f.problem && has(f.text, "621.24") && has(f.text, "616.41") && has(f.text, "reinstall"),
              "a new enough driver without CUDA: reinstall it, not a release it has");
    }
    {
        const std::string release = std::string("release ") + kNeedDriver + " or newer";      // the build's platform
        check(has(check_driver(0, "", 13).text, release.c_str()) && has(check_driver(12080, "", 13).text, release.c_str()),
              "the release named is this platform's");
    }
    {
        const Finding f = check_driver(13030, "621.24", 13);
        check(!f.problem && has(f.text, "621.24") && has(f.text, "CUDA 13.3"), "a CUDA 13.3 driver: passes, named");
    }
    check(!check_driver(13000, "", 13).problem, "CUDA 13.0 exactly: passes");
    check(driver_older_than("616.05", "616.41") && driver_older_than("580.97", "616.41") && !driver_older_than("616.41", "616.41") &&
              !driver_older_than("1000.1", "616.41"),
          "releases compare part by part, as numbers");
    check(!driver_older_than("580", "580.0") && driver_older_than("580", "580.95.05") && !driver_older_than("580.95.05", "580"),
          "a missing part counts as 0");
    check(!driver_older_than("", "616.41") && !driver_older_than("unknown", "616.41") && !driver_older_than("616.", "616.41") &&
              !driver_older_than("616.41", ""),
          "what is no release number is not called old");
    {   // CUDA works and the driver is still below the platform's least release: both numbers, an error
        const Finding f = check_driver(13030, "610.47", 13, "616.41");
        check(f.problem && has(f.text, "610.47") && has(f.text, "616.41 or newer") && has(f.text, "nvidia.com/drivers"),
              "a driver below the least release with working CUDA: a problem, both named");
    }
    for (const char* at_least : {"616.41", "616.50", "621.24", ""}) {
        const Finding f = check_driver(13030, at_least, 13, "616.41");
        check(!f.problem && !has(f.text, "616.41 or"), "at or above the least release, or unnamed: passes, no advice");
    }

    const DoctorCard b5090{0, "RTX 5090", 12, 0}, b4090{1, "RTX 4090", 8, 9}, spark{0, "GB10", 12, 1};
    {
        const Finding f = check_gpus({b5090, b4090}, true, 120);
        check(!f.problem && has(f.text, "GPU 0 RTX 5090 (12.0)") && has(f.text, "GPU 1 RTX 4090 (8.9)"),
              "a 12.0 card among others: passes, every card listed");
    }
    {
        const Finding f = check_gpus({b4090}, true, 120);
        check(f.problem && has(f.text, "compute capability 12.0") && has(f.text, "found GPU 1 RTX 4090 (8.9)"),
              "an Ada card alone: a problem naming what was found");
    }
    check(check_gpus({b5090}, true, 121).problem, "a 12.1 build refuses a 12.0 card");
    check(!check_gpus({spark}, true, 121).problem, "a 12.1 build takes the GB10");
    {
        const Finding f = check_gpus({}, true, 120);
        check(f.problem && has(f.text, "no GPU is visible"), "no card visible: a problem");
    }
    {
        const Finding f = check_gpus({}, false, 120);
        check(f.problem && has(f.text, "NVML"), "cards not listable: a problem naming the management library");
    }
    {
        const Finding f = check_gpus({DoctorCard{3, "", 0, 0}}, true, 120);
        check(f.problem && has(f.text, "compute capability unknown"), "a card of unknown capability is not taken");
    }

    {
        const Finding f = check_wsl("WSL2");
        check(!f.problem && f.warn && f.id == "wsl" && !f.text.empty(), "WSL2: a warning named wsl");
        check(check_wsl("Linux").text.empty() && check_wsl("Windows").text.empty(), "Linux and Windows: no line");
    }
    {
        const Finding f = check_video("FFmpeg 8 (libavformat 62.3.100)", "/usr/lib/libavformat.so.62", "");
        check(!f.problem && !f.warn && f.id == "video" && has(f.text, "FFmpeg 8") &&
              has(f.text, "from /usr/lib/libavformat.so.62"), "video loaded: passes, names the release and the library");
        const Finding no_path = check_video("FFmpeg 8 (libavformat 62.3.100)", "", "");
        check(!no_path.problem && !no_path.warn && !has(no_path.text, " from "), "video loaded without a path: passes");
        const Finding off = check_video("", "", "no FFmpeg libraries found (tried libavformat.so.62)");
        check(!off.problem && !off.warn && off.id == "video" && has(off.text, "video input is off") &&
              has(off.text, "libavformat.so.62") && has(off.text, "FFmpeg 6, 7, 8 or 9") &&
              has(off.text, "-WithVideo") && has(off.text, "docs/platforms.md#ffmpeg-for-video"), "video off: information with the reason and the way to add it, no warning");
        const Finding blank = check_video("", "", "");
        check(!blank.problem && !blank.warn && has(blank.text, "did not load"), "video off with no reason: says so");
    }
    {
        const Finding f = check_ram(65536, 4096);
        check(!f.problem && f.warn && has(f.text, "64 GiB total") && has(f.text, "4 GiB available"), "low available RAM: a warning");
        check(!check_ram(65536, 40000).warn, "plenty of RAM: no warning");
        check(!check_ram(65536, 0).warn && has(check_ram(65536, 0).text, "unknown"), "RAM unreadable: no warning, says unknown");
    }
    {
        MachineReport r;
        r.driver_cuda = 13030;
        r.driver_name = "621.24";
        r.cards_known = true;
        r.cards = {{0, "RTX \"5090\"", 12, 0, 32607}, {1, "", 0, 0}};
        r.cublas_loaded = true;
        r.cublas_path = "C:\\cuda\\cublas64_13.dll";
        r.cublas_version = "13.0.2";
        r.ram_total_mib = 65536;
        r.findings = {check_driver(13030, "621.24", 13), check_ram(65536, 1024)};
        r.findings[0].id = "driver";
        r.findings[1].id = "ram";
        const std::string j = machine_json(r);
        const std::string driver = std::string("\"driver\":{\"name\":\"621.24\",\"cuda\":\"13.3\",\"min\":\"") + kNeedDriver + "\"}";
        check(has(j, driver.c_str()), "json: the driver, with the least release of this platform");
        check(has(j, "{\"index\":0,\"name\":\"RTX \\\"5090\\\"\",\"arch\":\"12.0\",\"vram_mib\":32607}"), "json: a card, quoted");
        check(has(j, "{\"index\":1,\"name\":null,\"arch\":null,\"vram_mib\":null}"), "json: an unknown card is nulls");
        check(has(j, "\"path\":\"C:\\\\cuda\\\\cublas64_13.dll\",\"version\":\"13.0.2\""), "json: cuBLAS with an escaped path");
        check(has(j, "\"ram\":{\"total_mib\":65536,\"available_mib\":null}"), "json: RAM, unknown as null");
        check(has(j, "{\"id\":\"driver\",\"status\":\"ok\"") && has(j, "{\"id\":\"ram\",\"status\":\"warn\""), "json: statuses");
        MachineReport none;
        none.queried = false;
        const std::string m = machine_json(none);
        check(has(m, "\"driver\":null,\"gpus\":null") && has(m, "\"cublas\":null"), "json: a machine not queried is nulls");
        MachineReport no_video;
        no_video.findings = {check_video("", "", "no FFmpeg libraries found")};
        check(has(machine_json(no_video), "{\"id\":\"video\",\"status\":\"ok\""), "json: video off is no warning");
    }
    {   // parse_doctor_args: help, flags, positional models, duplicates, conflicts
        auto parse = [](std::initializer_list<const char*> args) {
            std::vector<const char*> v(args);
            return parse_doctor_args((int) v.size(), v.data());
        };
        using V = std::vector<std::string>;
        {
            const DoctorCli c = parse({"basalt", "doctor", "--help"});
            check(c.help && c.error.empty() && has(doctor_usage(), "--report"), "cli: doctor --help sets help");
            const DoctorCli h = parse({"basalt", "doctor", "-h"});
            check(h.help && h.error.empty(), "cli: doctor -h sets help");
        }
        {
            const DoctorCli c = parse({"basalt", "doctor", "--python", "py.exe", "model.basalt"});
            check(!c.help && c.error.empty() && !c.report && !c.json &&
                      c.server_argv == V({"basalt", "doctor", "--python", "py.exe", "--model", "model.basalt"}),
                  "cli: --python PY MODEL maps positional model to --model");
        }
        {
            const DoctorCli c = parse({"basalt", "doctor", "--python=py.exe", "--report", "model.basalt"});
            check(c.error.empty() && c.report && !c.json &&
                      c.server_argv == V({"basalt", "doctor", "--python", "py.exe", "--model", "model.basalt"}),
                  "cli: --python=PY --report MODEL works cleanly");
        }
        {
            const DoctorCli c = parse({"basalt", "doctor", "--report", "--report", "model.basalt"});
            check(c.error.empty() && c.report &&
                      c.server_argv == V({"basalt", "doctor", "--model", "model.basalt"}),
                  "cli: duplicate --report does not leak into server args");
        }
        {
            const DoctorCli c = parse({"basalt", "doctor", "--json", "--json", "model.basalt"});
            check(c.error.empty() && c.json &&
                      c.server_argv == V({"basalt", "doctor", "--model", "model.basalt"}),
                  "cli: duplicate --json does not leak into server args");
        }
        {
            const DoctorCli c = parse({"basalt", "doctor", "a.basalt", "--report", "b.basalt"});
            check(!c.error.empty() && has(c.error, "b.basalt"),
                  "cli: second positional model errors instead of clobbering the first");
        }
        {
            const DoctorCli c = parse({"basalt", "doctor", "--report", "--json"});
            check(!c.error.empty() && has(c.error, "--report") && has(c.error, "--json"),
                  "cli: conflicting --report --json is diagnosed");
        }
        {
            const DoctorCli c = parse({"basalt", "doctor", "--config", "c.json", "--models-dir=md", "--port", "8080"});
            check(c.error.empty() &&
                      c.server_argv == V({"basalt", "doctor", "--config", "c.json", "--models-dir", "md", "--port", "8080"}),
                  "cli: unknown flag value is not mistaken for positional model");
        }
        {
            const DoctorCli c = parse({"basalt", "doctor", "--python"});
            check(!c.error.empty() && has(c.error, "needs a value"), "cli: missing option value is diagnosed");
        }
        {   // the caller of --json reads one object also when a word cannot be read, so the parser has to have seen it
            check(parse({"basalt", "doctor", "a.basalt", "b.basalt", "--json"}).json, "cli: --json behind the word that cannot be read");
            check(parse({"basalt", "doctor", "--json", "--models-dir"}).json, "cli: --json before a missing value");
            check(parse({"basalt", "doctor", "--report", "--json"}).json, "cli: --json beside --report");
            check(!parse({"basalt", "doctor", "a.basalt", "b.basalt"}).json, "cli: no --json where none was given");
        }
    }
    return failures != 0;
}
