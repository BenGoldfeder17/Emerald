// src/program/cli/doctor.cpp - the judgements of `basalt doctor` over what was found (no CUDA, no OS calls), so a CPU
// test can give them any machine. What the machine is asked lives in doctor_run.cpp.
#include "doctor.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::program::cli {

namespace {

constexpr const char* kDriverUrl = "https://www.nvidia.com/drivers";

std::string cc_text(int major, int minor) { return std::to_string(major) + "." + std::to_string(minor); }

std::string quote(const std::string& in) {
    std::string out = "\"";
    for (const unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else out += (char) c;
        }
    }
    return out + "\"";
}

std::string number_or_null(unsigned long long v) { return v ? std::to_string(v) : "null"; }

// "616.41" as {616, 41}; empty when `text` is not numbers separated by dots
std::vector<unsigned long> release_parts(const std::string& text) {
    std::vector<unsigned long> parts;
    unsigned long part = 0;
    bool digits = false;
    for (const char c : text) {
        if (c >= '0' && c <= '9') {
            part = part * 10 + (unsigned long) (c - '0');
            digits = true;
        } else if (c == '.' && digits) {
            parts.push_back(part);
            part = 0;
            digits = false;
        } else return {};
    }
    if (!digits) return {};
    parts.push_back(part);
    return parts;
}

}  // namespace

bool driver_older_than(const std::string& installed, const std::string& least) {
    std::vector<unsigned long> a = release_parts(installed), b = release_parts(least);
    if (a.empty() || b.empty()) return false;
    const size_t n = a.size() > b.size() ? a.size() : b.size();
    a.resize(n);   // "580" is "580.0"
    b.resize(n);
    return a < b;
}

Finding check_driver(int driver_cuda, const std::string& driver_name, int need_major, const std::string& need_release) {
    const std::string named = driver_name.empty() ? std::string() : " " + driver_name;
    const std::string fix = "release " + need_release + " or newer from " + kDriverUrl;
    if (driver_cuda <= 0) {
        if (driver_name.empty()) return {true, "no NVIDIA driver was found: install the NVIDIA driver, " + fix};
        const bool recent = !release_parts(driver_name).empty() && !driver_older_than(driver_name, need_release);
        return {true, "the NVIDIA driver" + named + " gives this program no CUDA: " +
                          (recent ? "restart the computer, or reinstall the driver, " : "install ") + fix};
    }
    const int major = driver_cuda / 1000, minor = (driver_cuda % 1000) / 10;
    const std::string have = "the NVIDIA driver" + named + " (CUDA " + std::to_string(major) + "." + std::to_string(minor) + ")";
    if (major < need_major)
        return {true, have + " is older than Basalt needs (CUDA " + std::to_string(need_major) +
                          "): install " + fix};
    if (driver_older_than(driver_name, need_release))
        return {true, have + " is older than the least this build supports (" + need_release + "): install " + fix};
    return {false, have};
}

Finding check_gpus(const std::vector<DoctorCard>& cards, bool known, int build_cc) {
    const std::string need = cc_text(build_cc / 10, build_cc % 10);
    if (!known)
        return {true, "the NVIDIA management library (NVML) did not load, so the GPUs cannot be listed: reinstall the "
                      "NVIDIA driver from " + std::string(kDriverUrl)};
    std::string found;
    bool usable = false;
    for (const DoctorCard& c : cards) {
        const bool cc_known = c.cc_major > 0;
        if (cc_known && c.cc_major * 10 + c.cc_minor == build_cc) usable = true;
        if (!found.empty()) found += ", ";
        found += "GPU " + (c.number >= 0 ? std::to_string(c.number) : std::string("?")) + " " +
                 (c.name.empty() ? std::string("(unnamed)") : c.name) + " (" +
                 (cc_known ? cc_text(c.cc_major, c.cc_minor) : std::string("compute capability unknown")) + ")";
    }
    if (cards.empty())
        return {true, "no GPU is visible (CUDA_VISIBLE_DEVICES may hide them): Basalt needs a Blackwell GPU of compute "
                      "capability " + need};
    if (!usable)
        return {true, "no Blackwell GPU of compute capability " + need + " is visible (found " + found +
                          "): this build runs on " + (build_cc == 121 ? "the integrated GPU of a DGX Spark or RTX Spark"
                                                                       : "an RTX 50-series or RTX PRO Blackwell card")};
    return {false, found};
}

Finding check_ram(unsigned long long total_mib, unsigned long long available_mib) {
    const std::string total = total_mib ? std::to_string(total_mib / 1024) + " GiB" : std::string("unknown");
    if (available_mib == 0) return {false, "RAM: " + total + " total, the available amount is unknown"};
    const std::string have = "RAM: " + total + " total, " + std::to_string(available_mib / 1024) + " GiB available";
    if (available_mib < kRamWarnMib)
        return {false, have + ": experts that do not fit in VRAM are held in RAM, so close other programs or expect a small model", true};
    return {false, have};
}

Finding check_wsl(const std::string& os_name) {
    if (os_name != "WSL2") return {};
    return {false,
            "WSL2 limits CUDA page-locked host memory far below guest RAM: lower --conversation-cache-mib / "
            "--checkpoint-pool-mib or use --vision cpu if pinned allocations fail",
            true, "wsl"};
}

Finding check_video(const std::string& version, const std::string& path, const std::string& why) {
    if (!version.empty())
        return {false, "video input: " + version + (path.empty() ? "" : " from " + path), false, "video"};
    const std::string reason = why.empty() ? "FFmpeg's libraries did not load" : why;
    return {false,
            "video input is off (" + reason + "): to add FFmpeg, run powershell -ExecutionPolicy "
            "Bypass -File installer\\install.ps1 -WithVideo in Emerald's folder, or install "
            "FFmpeg 6, 7, 8 or 9 yourself (docs/platforms.md#ffmpeg-for-video); images and text work without it",
            false, "video"};
}
std::string machine_json(const MachineReport& r) {
    std::string out = "{\"driver\":";
    if (!r.queried) out += "null";
    else {
        out += "{\"name\":" + (r.driver_name.empty() ? std::string("null") : quote(r.driver_name)) + ",\"cuda\":";
        out += r.driver_cuda > 0 ? quote(cc_text(r.driver_cuda / 1000, (r.driver_cuda % 1000) / 10)) : std::string("null");
        out += ",\"min\":" + quote(r.driver_min) + "}";
    }
    out += ",\"gpus\":";
    if (!r.queried || !r.cards_known) out += "null";
    else {
        out += "[";
        for (size_t i = 0; i < r.cards.size(); ++i) {
            const DoctorCard& c = r.cards[i];
            if (i) out += ",";
            out += "{\"index\":" + (c.number >= 0 ? std::to_string(c.number) : std::string("null"));
            out += ",\"name\":" + (c.name.empty() ? std::string("null") : quote(c.name));
            out += ",\"arch\":" + (c.cc_major > 0 ? quote(cc_text(c.cc_major, c.cc_minor)) : std::string("null"));
            out += ",\"vram_mib\":" + number_or_null(c.vram_mib) + "}";
        }
        out += "]";
    }
    out += ",\"cuda\":{\"cublas\":";
    if (!r.queried) out += "null";
    else if (!r.cublas_loaded) out += "{\"found\":false,\"path\":null,\"version\":null}";
    else out += "{\"found\":true,\"path\":" + (r.cublas_path.empty() ? std::string("null") : quote(r.cublas_path)) +
                ",\"version\":" + quote(r.cublas_version) + "}";
    out += "},\"ram\":{\"total_mib\":" + number_or_null(r.ram_total_mib) +
           ",\"available_mib\":" + number_or_null(r.ram_available_mib) + "},\"checks\":[";
    for (size_t i = 0; i < r.findings.size(); ++i) {
        const Finding& f = r.findings[i];
        if (i) out += ",";
        out += "{\"id\":" + quote(f.id) + ",\"status\":" + (f.problem ? "\"fail\"" : f.warn ? "\"warn\"" : "\"ok\"") +
               ",\"message\":" + quote(f.text) + "}";
    }
    return out + "]}";
}

const char* doctor_usage() {
    return "usage:\n"
           "  basalt doctor [--config FILE | MODEL.basalt] [--python PY] [--json] [--models-dir DIR] [server args...]\n"
           "  basalt doctor --report [--config FILE | MODEL.basalt]\n"
           "\n"
           "  --report           print a privacy-checked summary of the computer, settings and --gpu-plan results\n"
           "  --json             write the doctor checks as one JSON object to standard output\n"
           "  --config FILE      path to basalt_config.json\n"
           "  --model FILE       path to a .basalt model file (or pass MODEL.basalt directly)\n"
           "  --python PY        Python interpreter to use for serve/doctor.py\n"
           "  --models-dir DIR   folder whose free disk space is reported, in place of the model's own\n"
           "  -h, --help         show this help text and exit\n";
}

DoctorCli parse_doctor_args(int argc, const char* const* argv) {
    DoctorCli out;
    if (argc >= 1 && argv != nullptr && argv[0] != nullptr) out.server_argv.push_back(argv[0]);
    if (argc >= 2 && argv != nullptr && argv[1] != nullptr) out.server_argv.push_back(argv[1]);
    // --json counts wherever it stands: a word that cannot be read ends the loop below, and the answer is one JSON object all the same
    for (int i = 2; i < argc; ++i) out.json = out.json || (argv[i] != nullptr && std::strcmp(argv[i], "--json") == 0);
    bool have_model = false;
    bool prev_unknown_flag = false;
    auto joined = [](const std::string& a, const char* flag) -> const char* {
        const size_t n = std::strlen(flag);
        return a.size() > n && a.compare(0, n, flag) == 0 && a[n] == '=' ? a.c_str() + n + 1 : nullptr;
    };
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i] != nullptr ? argv[i] : "";
        if (a == "--help" || a == "-h") {
            out.help = true;
            return out;
        }
        if (a == "--report") {
            out.report = true;
            prev_unknown_flag = false;
            continue;
        }
        if (a == "--json") {
            prev_unknown_flag = false;
            continue;
        }
        if (const char* v = joined(a, "--python")) {
            out.server_argv.push_back("--python");
            out.server_argv.push_back(v);
            prev_unknown_flag = false;
            continue;
        }
        if (const char* v = joined(a, "--model")) {
            out.server_argv.push_back("--model");
            out.server_argv.push_back(v);
            have_model = true;
            prev_unknown_flag = false;
            continue;
        }
        if (const char* v = joined(a, "--config")) {
            out.server_argv.push_back("--config");
            out.server_argv.push_back(v);
            prev_unknown_flag = false;
            continue;
        }
        if (const char* v = joined(a, "--models-dir")) {
            out.server_argv.push_back("--models-dir");
            out.server_argv.push_back(v);
            prev_unknown_flag = false;
            continue;
        }
        if (a == "--python" || a == "--model" || a == "--config" || a == "--models-dir") {
            if (i + 1 >= argc) {
                out.error = a + " needs a value";
                return out;
            }
            out.server_argv.push_back(a);
            out.server_argv.push_back(argv[++i] != nullptr ? argv[i] : "");
            if (a == "--model") have_model = true;
            prev_unknown_flag = false;
            continue;
        }
        if (!a.empty() && a[0] == '-') {
            out.server_argv.push_back(a);
            prev_unknown_flag = (a.find('=') == std::string::npos);
            continue;
        }
        if (prev_unknown_flag) {
            out.server_argv.push_back(a);
            prev_unknown_flag = false;
            continue;
        }
        if (have_model) {
            out.error = "unexpected argument '" + a + "': a model was already given";
            return out;
        }
        out.server_argv.push_back("--model");
        out.server_argv.push_back(a);
        have_model = true;
    }
    if (out.report && out.json) out.error = "--report and --json cannot be combined";
    return out;
}

}  // namespace basalt::program::cli
