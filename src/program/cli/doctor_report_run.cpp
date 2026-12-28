// src/program/cli/doctor_report_run.cpp - `basalt doctor --report`: what the computer, the model files, the engine and its
// logs are asked. What of it is printed is doctor_report.cpp's to decide. No context is made here and no model is loaded:
// each plan comes from this program run once more with --gpu-plan.
#include "doctor.hpp"
#include "doctor_report.hpp"
#include "serve.hpp"

#include "basalt_git.h"
#include "emerald_version.h"
#include "basalt/core/model_file.hpp"
#include "basalt/core/model_format.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/machine_facts.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace basalt::program::cli {

namespace {

constexpr uint64_t kLogTail = 32ull << 20;   // the engine moves a log of 10 MiB aside at a start (serve/engine/process.py)
constexpr uint64_t kConfigMost = 4ull << 20;

// The last `most` bytes of a file; false when it cannot be read.
bool read_end(const std::string& path, uint64_t most, std::string& out) {
    uint64_t size = 0;
    if (!basalt::platform::file_size(path, size)) return false;
    std::FILE* f = basalt::platform::open_file_utf8(path, "rb");
    if (f == nullptr) return false;
    const uint64_t n = std::min(size, most);
    out.resize((size_t) n);
    const bool ok = basalt::platform::fseek64(f, (int64_t) (size - n)) == 0;
    out.resize(ok && n > 0 ? std::fread(out.data(), 1, (size_t) n, f) : 0);
    std::fclose(f);
    return ok;
}

bool read_at(const std::string& path, uint64_t offset, uint64_t n, std::string& out) {
    std::FILE* f = basalt::platform::open_file_utf8(path, "rb");
    if (f == nullptr) return false;
    out.resize((size_t) n);
    const bool ok = basalt::platform::fseek64(f, (int64_t) offset) == 0 && std::fread(out.data(), 1, (size_t) n, f) == n;
    std::fclose(f);
    return ok;
}

// The pack's architecture in the words of this build's own adapter; empty when it has none for the pack.
std::string architecture(const core::ModelFile& file) {
    const core::Json* kv = file.meta().get("gguf_kv");
    const core::Json* arch = kv != nullptr ? kv->get("general.architecture") : nullptr;
    const model::ModelAdapter* adapter = arch != nullptr && arch->is_string() ? model::find_adapter(arch->s) : nullptr;
    return adapter != nullptr ? adapter->arch() : std::string();
}

// The header the pack had before a drafter was added; empty when none was (serve/engine/modelfile.py, _meta_before).
std::string header_before(const core::ModelFile& file) {
    const core::ModelFile::Section* section = file.find("dflash2");
    const core::Json* drafter = file.meta().get("dflash2");
    const core::Json* base = section != nullptr && drafter != nullptr ? drafter->get("base") : nullptr;
    const core::Json* offset = base != nullptr ? base->get("offset") : nullptr;
    const core::Json* sample = base != nullptr ? base->get("sample") : nullptr;
    std::string out;
    if (offset == nullptr || sample == nullptr || offset->neg || sample->neg || sample->u64() < core::kHeaderBytes ||
        offset->u64() > section->bytes || sample->u64() > section->bytes - offset->u64())
        return out;
    return read_at(section->path, section->offset + offset->u64(), core::kHeaderBytes, out) ? out : std::string();
}

bool open_pack(const std::string& path, core::ModelFile& file) {
    std::string err;
    return file.open(path, err, true) && file.load_meta(err);
}

std::string engine_log(const std::string& path) {
    core::ModelFile file;
    std::string head, log;
    if (!open_pack(path, file) || !read_at(path, 0, core::kHeaderBytes, head)) return {};
    const std::string home = basalt::platform::home_dir(), name = pack_cache_name(head, header_before(file));
    if (home.empty() || name.empty()) return {};
    return read_end(home + "/.cache/basalt/" + name + "/engine.log", kLogTail, log) ? log : std::string();
}

// A path of the config file as the server reads it: relative to the file's folder, ~ for the user's own.
std::string config_path(const std::string& path, const std::string& folder) {
    if (path == "~" || path.compare(0, 2, "~/") == 0 || path.compare(0, 2, "~\\") == 0) return basalt::platform::home_dir() + path.substr(1);
    const bool absolute = path[0] == '/' || path[0] == '\\' || (path.size() > 1 && path[1] == ':');
    return absolute || folder.empty() ? path : folder + "/" + path;
}

std::string folder_of(const std::string& path) {
    const size_t at = path.find_last_of("/\\");
    return at == std::string::npos ? std::string() : path.substr(0, at);
}

ReportMachine read_machine() {
    ReportMachine m;
    m.version = EMERALD_VERSION;
    m.commit = std::string(BASALT_BENCH_GIT) + (BASALT_BENCH_DIRTY ? "-dirty" : "");
    m.private_names = basalt::platform::personal_names();
    const basalt::platform::ComputerModel computer = basalt::platform::computer_model();
    m.maker = computer.maker;
    m.model = computer.model;
    const MachineReport r = machine_report();
    m.driver = r.driver_name;
    m.driver_cuda = r.driver_cuda;
    m.ram_total = r.ram_total_mib << 20;
    m.ram_free = r.ram_available_mib << 20;
    // the GPU this build runs on; else the first
    const DoctorCard* card = r.cards.empty() ? nullptr : &r.cards[0];
    for (const DoctorCard& c : r.cards)
        if (c.cc_major * 10 + c.cc_minor == BASALT_CUDA_CC) {
            card = &c;
            break;
        }
    if (card != nullptr) {
        m.gpu = card->name;
        m.gpu_share = (uint64_t) card->vram_mib << 20;
    }
    if (const auto p = basalt::platform::page_file()) {
        m.page_file = p->bytes;
        m.page_growth = p->growth;
    }
    m.commit_free = basalt::platform::available_commit();
    return m;
}

}  // namespace

int doctor_report(const std::string& exe, const std::string& root, const ServerArgs& sa) {
    std::string config = root + "/basalt_config.json", model;
    bool named = !sa.problems.empty();       // a path that is none: its file cannot be read
    for (size_t i = 0; i + 1 < sa.args.size(); ++i) {
        if (sa.args[i] == "--config") {
            config = sa.args[i + 1];
            named = true;
        } else if (sa.args[i] == "--model") model = sa.args[i + 1];
    }
    ReportSource s;
    std::string text, folder;
    if (named || model.empty()) {
        if (sa.problems.empty() && read_end(config, kConfigMost, text)) s.config = text;
        else if (named) s.config = std::string();
        folder = folder_of(config);
    } else s.model = model;
    const auto real = [&](const std::string& path) { return config_path(path, folder); };
    s.arch = [&](const std::string& m) {
        core::ModelFile file;
        return open_pack(real(m), file) ? architecture(file) : std::string();
    };
    s.takes = [](const std::string& flag, const std::string& arch) { return model::find_flag(flag, arch.c_str()) != nullptr; };
    bool noted_plan = false;
    s.plan = [&](const std::string& m, const std::vector<std::string>& words) {
        if (!noted_plan) {
            noted_plan = true;
            basalt::log::info("basalt doctor", "the engine is asked about each model; this takes some seconds");
        }
        std::vector<std::string> argv = {exe, "--model", real(m), "--serve"};
        argv.insert(argv.end(), words.begin(), words.end());
        argv.push_back("--gpu-plan");
        return basalt::platform::capture_output(argv, false).value_or("");
    };
    s.log = [&](const std::string& m) { return engine_log(real(m)); };
    s.disk_free = [&](const std::string& m) {
        const uint64_t there = m.empty() ? 0 : basalt::platform::disk_free_bytes(folder_of(real(m)));
        return there > 0 ? there : basalt::platform::disk_free_bytes(root);
    };
    const std::string out = report_text(read_machine(), s);
    std::fwrite(out.data(), 1, out.size(), stdout);
    std::fflush(stdout);
    return 0;
}

}  // namespace basalt::program::cli
