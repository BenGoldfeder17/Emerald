// src/program/cli/doctor_report.cpp - see doctor_report.hpp: the text of `basalt doctor --report` over what was read (no
// CUDA, no OS calls), so a CPU test can give it any computer, config, plan and log.
#include "doctor_report.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/core/model_format.hpp"
#include "basalt/program/community_row.hpp"

#include <algorithm>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>

namespace basalt::program::cli {

namespace {

using core::Json;

constexpr const char* kUnknown = "not known";
constexpr double kGiB = 1073741824.0;
constexpr size_t kMostModels = 6;                 // more would make the text too long to read before it is pasted
constexpr uint64_t kBusyBytes = 3ull << 30;       // more of the GPU in use than this is a program, not Windows (install-fit.ps1)
constexpr uint64_t kWindowsBytes = 1ull << 30;    // what Windows itself holds of it

std::string text_of(const char* format, ...) {
    char buf[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buf, sizeof buf, format, args);
    va_end(args);
    return buf;
}

std::string gb(uint64_t bytes) { return text_of("%.1f", (double) bytes / kGiB); }
std::string gb_or_unknown(uint64_t bytes) { return bytes > 0 ? gb(bytes) + " GB" : std::string(kUnknown); }
std::string gb_or_unknown(const std::optional<uint64_t>& bytes) { return bytes ? gb(*bytes) + " GB" : std::string(kUnknown); }

std::string lower(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

bool word_char(char c) { return std::isalnum((unsigned char) c) != 0; }

// Whether `name` is in `text`: anywhere when it is long, as a word of its own when it is short ("Al" is not in "Yoga Slim").
bool holds_name(const std::string& text, const std::string& name) {
    const std::string t = lower(text), n = lower(name);
    if (n.empty()) return false;
    for (size_t at = t.find(n); at != std::string::npos; at = t.find(n, at + 1)) {
        const bool whole = (at == 0 || !word_char(t[at - 1])) && (at + n.size() == t.size() || !word_char(t[at + n.size()]));
        if (whole || n.size() >= 4) return true;
    }
    return false;
}

// `f()`, or `other` when it throws: one part that fails does not stop the report
template <class T, class F> T guarded(F&& f, T other) {
    try {
        return f();
    } catch (...) {
        return other;
    }
}

// ---------------------------------------------------------------- the config file

// The settings that are printed, in this order. `flag`: the engine's own, given to its plan when the model takes it.
struct Key {
    const char* name;
    bool flag;
};
constexpr Key kKeys[] = {{"gpu", true}, {"gpu-mode", true}, {"max-context", true}, {"kv", true},
                         {"kv-resident", true}, {"max-running", true}, {"kv-pool", true}, {"spec", true},
                         {"embedding-gpu", true}, {"ple-io", true}, {"vision", true}, {"prompt-a16", true}, {"expert-cache", true},
                         {"mmap-experts", true}, {"resident-experts", true}, {"resident-cpu-experts", true},
                         {"resident-budget-gib", true}, {"vram-reserve-mib", true}, {"ram-reserve-mib", true},
                         {"conversation-cache-mib", true}, {"conversation-cache-disk-mib", false},
                         {"conversation-cache-disk-queue-mib", false}, {"gpu-wait", false}, {"idle-unload", false}};

// The only words a setting's value is printed as.
constexpr const char* kWords[] = {"on", "off", "auto", "full", "all", "global", "none", "true", "false", "fp16", "fp8", "f32", "int8", "nvfp4", "k8v4",
                                  "k8v5", "direct", "ram", "vram", "dynamic", "resident", "cpu", "gpu", "external", "spin", "yield", "block", "lazy",
                                  "host", "peer", "split", "tensor", "pool"};

// Settings of the engine that have nothing to do with memory. Every other one that is not in kKeys either is printed by its name.
constexpr const char* kNotMemory[] = {"model", "seed", "greedy", "temperature", "top-k", "top-p", "max-new", "conversation-cache-disk-min-tokens"};

struct Setting {
    bool known = false;          // its value is a number or one of kWords
    bool given = true;           // false: `false` or `off`, which leaves the flag out
    std::string value;           // as printed; empty for a switch that is on
};
using Settings = std::map<std::string, Setting>;

struct Entry {
    std::string model;           // its path, for the functions of ReportSource alone
    Settings settings;           // of kKeys
    std::set<std::string> others;   // the names of the others that are on, as far as they can be the engine's
};

std::string without_comments(const std::string& text) {   // serve/util/config_json.py
    std::string out = text.compare(0, 3, "\xEF\xBB\xBF") == 0 ? text.substr(3) : text;
    bool quoted = false;
    for (size_t i = 0; i < out.size(); ++i) {
        if (quoted && out[i] == '\\') ++i;
        else if (out[i] == '"') quoted = !quoted;
        else if (!quoted && out[i] == '/' && i + 1 < out.size() && out[i + 1] == '/')
            while (i < out.size() && out[i] != '\n') out[i++] = ' ';
    }
    return out;
}

std::string key_name(const std::string& key) {            // serve/config.py, config_name
    std::string k = lower(key);
    while (!k.empty() && std::isspace((unsigned char) k.front())) k.erase(k.begin());
    while (!k.empty() && std::isspace((unsigned char) k.back())) k.pop_back();
    std::replace(k.begin(), k.end(), '_', '-');
    return k.compare(0, 2, "--") == 0 ? k.substr(2) : k;
}

Setting read_setting(const Json& v) {
    Setting s;
    if (v.type == Json::Type::Bool) {
        s.known = true;
        s.given = v.b;
    } else if (v.type == Json::Type::Int) {
        s.known = v.u <= 999999999999ull;
        s.value = (v.neg ? "-" : "") + std::to_string(v.u);
    } else if (v.type == Json::Type::Float) {
        s.known = true;
        s.value = text_of("%.6g", v.f);
    } else if (v.is_string()) {
        const std::string w = lower(v.s);
        const size_t digits = std::min(w.find_first_not_of("0123456789."), w.size());
        const bool one = std::count(w.begin(), w.end(), '.') <= 1 && w != ".";   // more dots are an address
        const bool number = digits > 0 && one && w.size() <= 12 && (digits == w.size() || (digits + 1 == w.size() && std::strchr("km", w[digits])));
        s.known = number || std::any_of(std::begin(kWords), std::end(kWords), [&](const char* k) { return w == k; });
        s.given = w != "off" && w != "false";
        s.value = number ? v.s : w;              // "64k" and "1M" as written
    }
    if (!s.known) s.value.clear();
    return s;
}

// "gpu": a number, a list of numbers, the same as words, or "all" (serve/engine/vision.py, check_gpu). An id of a GPU is none.
Setting read_gpu(const Json& v) {
    const auto word = [](const Json& x) { return x.type == Json::Type::Int && !x.neg ? std::to_string(x.u) : x.is_string() ? lower(x.s) : std::string("?"); };
    Setting s;
    if (v.is_array())
        for (const Json& x : v.items) s.value += (s.value.empty() ? "" : ",") + word(x);
    else s.value = word(v);
    s.value.erase(std::remove(s.value.begin(), s.value.end(), ' '), s.value.end());
    size_t digits = 0;
    bool list = s.value.size() <= 32;
    for (const char c : s.value + ",") {
        list = list && (c == ',' ? digits > 0 && digits <= 4 : c >= '0' && c <= '9');
        digits = c == ',' ? 0 : digits + 1;
    }
    s.known = list || s.value == "all";
    if (!s.known) s.value.clear();
    return s;
}

void read_settings(const Json& section, Entry& e) {
    Settings& out = e.settings;
    for (const auto& [key, value] : section.members) {
        const std::string name = key_name(key);
        const bool one = std::any_of(std::begin(kKeys), std::end(kKeys), [&](const Key& k) { return name == k.name; });
        const bool off = value.type == Json::Type::Bool && !value.b;
        if (!one && !off && name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") == std::string::npos) e.others.insert(name);
        for (const Key& k : kKeys) {
            if (name != k.name) continue;
            const bool gpu = std::strcmp(k.name, "gpu") == 0;
            const bool pool = std::strcmp(k.name, "kv-pool") == 0 && value.type == Json::Type::Bool && value.b;   // true stands for "on"
            if (pool) out[k.name] = {true, true, "on"};
            else if (gpu && value.is_string() && value.s.empty()) out.erase(k.name);   // as if it were not there
            else out[k.name] = gpu ? read_gpu(value) : read_setting(value);
        }
    }
}

// The model entries of a config file; false when it cannot be read. Its other keys are not looked at.
bool read_entries(const std::string& text, std::vector<Entry>& out) {
    Json doc;
    std::string err;
    const std::string plain = without_comments(text);
    if (!core::parse_json(plain.data(), plain.size(), doc, err) || !doc.is_object()) return false;
    const Json* models = doc.get("models");
    if (models == nullptr || !models->is_array()) return false;
    const Json* engine = doc.get("engine");
    for (const Json& m : models->items) {
        const Json* path = m.is_object() ? m.get("model") : nullptr;
        if (path == nullptr || !path->is_string() || path->s.empty()) continue;   // an adapter of another entry, or no entry
        Entry e;
        e.model = path->s;
        if (engine != nullptr && engine->is_object()) read_settings(*engine, e);
        read_settings(m, e);                                            // the entry's own win
        out.push_back(std::move(e));
    }
    return true;
}

// ---------------------------------------------------------------- one model

// The files the installer offers, `|` between them (data/offered-packs.txt, through cmake/doctor.cmake). Another file's name is
// its owner's, so it is not printed.
constexpr const char* kOffered = BASALT_OFFERED_PACKS;

std::string model_name(const std::string& path, const std::string& arch) {
    const std::string file = lower(path.substr(path.find_last_of("/\\") + 1));    // npos + 1 is 0
    const std::string offered = kOffered;
    for (size_t from = 0; from < offered.size();) {
        const size_t end = std::min(offered.find('|', from), offered.size());
        const std::string name = offered.substr(from, end - from);
        if (file == lower(name) + ".basalt") return name;
        from = end + 1;
    }
    return arch.empty() ? "another model" : "another model of the kind " + arch;
}

uint64_t number(const Json* v) { return v != nullptr && v->type == Json::Type::Int && !v->neg ? v->u : 0; }
const Json* at(const Json* v, const char* key) { return v != nullptr && v->is_object() ? v->get(key) : nullptr; }

// What the engine's reasons say when memory is what lacks (the plan_memory of each model, core/kv_floor.hpp, core/exact_slots.hpp).
constexpr const char* kTooLittle[] = {"out of device memory", "not enough device memory", "MiB available", "MiB free", "GiB free", "expert cache", "GiB of RAM"};

struct PlanCard {
    int smi = 0;
    uint64_t free = 0, total = 0;
};

struct Plan {
    bool known = false;
    std::string verdict;
    bool memory = false;         // of the verdict "no": there is too little of it; else a setting is refused
    int card = 0;
    uint64_t free = 0, total = 0, reserve = 0, weights = 0, kv = 0, kv_full = 0, expert_bytes = 0, used = 0, ram = 0;
    uint64_t experts = 0, experts_full = 0, experts_total = 0;
    std::vector<PlanCard> cards;
};

Plan read_plan(const std::string& answer) {
    Plan p;
    const size_t from = answer.find('{');
    if (from == std::string::npos) return p;
    size_t end = answer.find('\n', from);
    if (end == std::string::npos) end = answer.size();
    Json doc;
    std::string err;
    if (!core::parse_json(answer.data() + from, end - from, doc, err)) return p;
    const Json* m = at(&doc, "memory");
    const Json* verdict = at(m, "verdict");
    const Json* cards = at(m, "cards");
    if (verdict == nullptr || !verdict->is_string()) return p;
    const Json* chosen = at(&doc, "cards");
    if (chosen != nullptr && !chosen->items.empty()) p.card = (int) std::min<uint64_t>(number(at(&chosen->items[0], "smi")), 99);
    if (cards != nullptr && !cards->items.empty()) {
        for (size_t j = 0; j < cards->items.size(); ++j) {
            const Json* cj = &cards->items[j];
            int smi = (int) j;
            if (chosen != nullptr && j < chosen->items.size())
                smi = (int) std::min<uint64_t>(number(at(&chosen->items[j], "smi")), 99);
            else if (const Json* dev = at(cj, "device"); dev != nullptr)
                smi = (int) std::min<uint64_t>(number(dev), 99);
            p.cards.push_back({smi, number(at(cj, "free")), number(at(cj, "total"))});
        }
        const Json* c = &cards->items[0];
        const Json *kv = at(c, "kv"), *experts = at(c, "experts");
        p.free = number(at(c, "free"));
        p.total = number(at(c, "total"));
        p.reserve = number(at(c, "reserve"));
        p.weights = number(at(c, "weights"));
        p.kv = number(at(kv, "bytes"));
        p.kv_full = number(at(kv, "full"));
        p.experts = number(at(experts, "count"));
        p.experts_full = number(at(experts, "full"));
        p.expert_bytes = number(at(experts, "bytes"));
        p.used = number(at(c, "used"));
    }
    p.experts_total = number(at(at(m, "experts"), "total"));
    p.ram = number(at(at(m, "host"), "total"));
    p.verdict = verdict->s;
    if (const Json* why = at(m, "why"); why != nullptr && why->is_string())
        p.memory = std::any_of(std::begin(kTooLittle), std::end(kTooLittle), [&](const char* w) { return why->s.find(w) != std::string::npos; });
    p.known = p.verdict == "fits" || p.verdict == "ram" || p.verdict == "no";
    return p;
}

std::string plan_line(const Plan& p) {
    if (!p.known) return kUnknown;
    if (p.verdict == "no" && !p.memory) return "will not start: the engine refuses one of these settings";
    if (p.verdict == "no")
        return "will not start: too little memory" + (p.free > 0 ? " (" + gb(p.free) + " GB of the GPU's free)" : std::string());
    std::string out = p.verdict == "fits" ? "fits" : "starts, a part of it in RAM or on the SSD";
    const uint64_t named = p.weights + p.kv + p.expert_bytes;
    out += ". GPU " + gb(p.used) + " of " + gb(p.free) + " GB free: weights " + gb(p.weights);
    if (p.experts_total > 0) out += ", experts " + gb(p.expert_bytes);
    out += ", conversations " + gb(p.kv) + (p.kv_full > p.kv ? " to " + gb(p.kv_full) : std::string());
    out += ", other " + gb(p.used > named ? p.used - named : 0) + "; kept free " + gb(p.reserve) + ". RAM " + gb(p.ram) + " GB.";
    if (p.experts_total > 0) {
        out += text_of(" Experts on the GPU: %llu of %llu", (unsigned long long) p.experts, (unsigned long long) p.experts_total);
        if (p.experts_full < p.experts) out += text_of(", %llu with a full context", (unsigned long long) p.experts_full);
        out += ".";
    }
    return out;
}

// Where a start put the experts, counted as the plan counts them. The homes line gives the fixed places; the one after it
// counts the places opened beside them, which hold copies of experts whose fixed place is elsewhere.
struct Placed {
    int per_layer = 0, fixed = 0, second = 0, on = 0, ram = 0, file = 0;   // second: of `fixed`, those on a second card
};

std::string placed_text(const Placed& p, uint64_t experts_total) {
    const uint64_t each = (uint64_t) p.per_layer, layers = experts_total % each == 0 ? experts_total / each : 0;
    std::string out = "experts on the GPU: ";
    if (layers > 0) out += text_of("%llu of %llu, ", (unsigned long long) p.on * layers, (unsigned long long) experts_total);
    out += text_of("%d of each layer's %d", p.on, p.per_layer);
    if (p.on > p.fixed) out += text_of(" (%d in fixed places, %d more beside them)", p.fixed, p.on - p.fixed);
    return out + text_of("; fixed places elsewhere: %d in RAM, %d on the SSD", p.ram, p.file);
}

// The last start in an engine log: numbers read out of lines whose words are known, never a line itself. `experts_total`:
// the model's experts in all layers, 0 when its plan is not known.
std::string start_line(const std::string& log, uint64_t experts_total) {
    const size_t start = log.rfind(" basalt: system: ");
    if (start == std::string::npos) return kUnknown;
    bool ready = false;
    Placed placed;
    std::string experts, gpu_free, ram_free;
    for (size_t from = start; from < log.size();) {
        size_t end = log.find('\n', from);
        if (end == std::string::npos) end = log.size();
        const std::string line = log.substr(from, std::min<size_t>(end - from, 1000));
        from = end + 1;
        const auto after = [&](const char* words) -> const char* {
            const size_t i = line.find(words);
            return i == std::string::npos ? nullptr : line.c_str() + i + std::strlen(words);
        };
        int n = 0, main = 0, second = 0, ram = 0, file = 0, copies = 0, on = 0;
        unsigned long long mib = 0;
        double a = 0, b = 0;
        if (const char* p = after(": expert homes of ");
            p != nullptr && std::sscanf(p, "%d per layer: main card %d, second card %d, RAM %d, file %d; main card copies %d", &n, &main, &second, &ram, &file,
                                         &copies) >= 5 && n > 0)
            placed = {n, main + second, second, main + second + copies, ram, file};
        else if (const char* t = after(": VRAM expert tier ");
                 t != nullptr && std::strstr(t, " beside the prompt workspaces)") != nullptr && std::sscanf(t, "%d of %d", &on, &n) == 2) {
            if (n == placed.per_layer) placed.on = std::max(placed.on, on + placed.second);
        } else if (const char* q = after(": expert cache "); q != nullptr && std::sscanf(q, "%llu slots, %lf GiB of VRAM;", &mib, &a) == 2)
            experts = text_of("room for %llu experts on the GPU (%.1f GB)", mib, a);
        else if (const char* r = after(" basalt serve: ");
                 r != nullptr && std::strstr(r, " MiB of VRAM free with everything loaded") != nullptr && std::sscanf(r, "%llu MiB", &mib) == 1) {
            ready = true;
            gpu_free = gb(mib << 20);
        } else if (r != nullptr && ready && std::sscanf(r, "RAM %lf GiB free, commit charge %lf GiB free", &a, &b) == 2) {
            ram_free = text_of("%.1f GB of RAM, %.1f GB of RAM and page file together", a, b);
            break;                                 // what follows is about requests
        }
    }
    std::string out = placed.per_layer > 0 ? placed_text(placed, experts_total) : experts;
    const char* older = ". It may be older than these settings.";   // nothing in the log says which settings it had
    if (!ready) return out + (out.empty() ? "" : "; ") + "it did not say that it was ready" + older;
    out += (out.empty() ? "" : "; ") + ("free when it was ready: " + gpu_free + " GB of the GPU's");
    return out + (ram_free.empty() ? "" : ", " + ram_free) + older;
}

std::string settings_line(const Entry& e, const std::function<bool(const Key&)>& takes) {
    std::string out;
    for (const Key& k : kKeys) {
        const auto it = e.settings.find(k.name);
        if (it == e.settings.end() || !takes(k)) continue;
        const Setting& s = it->second;
        out += (out.empty() ? "" : ", ") + std::string(k.name) + " " +
               (!s.known ? kUnknown : !s.value.empty() ? s.value.c_str() : s.given ? "on" : "off");
    }
    return out.empty() ? "none, all as Emerald chooses" : out;
}

// The engine's other settings in this entry. A name is printed only when the engine has a setting of that name, so it is one of a
// fixed list as well; the plan is asked without them, and what they hold can be a path.
std::string others_text(const Entry& e, const std::function<bool(const std::string&)>& takes) {
    std::string out;
    for (const std::string& name : e.others) {
        if (std::any_of(std::begin(kNotMemory), std::end(kNotMemory), [&](const char* k) { return name == k; }) || !takes(name)) continue;
        out += (out.empty() ? "" : ", ") + name;
    }
    return out;
}

// The flags of the entry's plan; false when one of them has a value the report does not know.
bool plan_words(const Entry& e, const std::function<bool(const Key&)>& takes, std::vector<std::string>& out) {
    for (const Key& k : kKeys) {
        const auto it = e.settings.find(k.name);
        if (!k.flag || it == e.settings.end() || !takes(k)) continue;
        const Setting& s = it->second;
        if (!s.known) return false;
        if (!s.given) continue;
        const bool vision = std::strcmp(k.name, "vision") == 0;
        if (vision && s.value != "dynamic") continue;                            // a program of its own reads the pictures
        out.push_back(std::string("--") + k.name);
        if (!vision && !s.value.empty()) out.push_back(s.value);
    }
    return true;
}

}  // namespace

std::string hardware_name(const std::string& raw, const std::vector<std::string>& private_names) {
    std::string s = raw;
    while (!s.empty() && s.back() == ' ') s.pop_back();
    s.erase(0, std::min(s.find_first_not_of(' '), s.size()));
    if (s.empty() || s.size() > 80) return kUnknown;
    for (const char c : s)
        if (!word_char(c) && std::strchr(" -_.,+()&#", c) == nullptr) return kUnknown;
    for (const std::string& name : private_names)
        if (holds_name(s, name)) return kUnknown;
    return s;
}

std::string pack_cache_name(const std::string& head, const std::string& before) {
    const auto digests = [](const std::string& h) {
        std::map<std::string, std::string> out;
        core::FileHeader f{};
        if (h.size() < core::kHeaderBytes) return out;
        std::memcpy(&f, h.data(), sizeof f);
        if (std::memcmp(f.magic, core::kModelMagic, sizeof f.magic) != 0 || f.n_sections > core::kMaxSections) return out;
        for (uint32_t i = 0; i < f.n_sections; ++i) {
            core::SectionEntry e{};
            std::memcpy(&e, h.data() + sizeof f + i * sizeof e, sizeof e);
            out[std::string(e.name, strnlen(e.name, sizeof e.name))] = std::string((const char*) e.sha256, sizeof e.sha256);
        }
        return out;
    };
    const auto now = digests(head), old = digests(before);
    const auto meta = old.count("meta") != 0 ? old.find("meta") : now.find("meta");
    if (now.count("meta") == 0) return {};
    std::string text = meta->second;
    bool weights = false;
    for (const char* name : {"experts", "dense_i8", "dense", "gguf", "hc_fp8", "head_i8"})   // WEIGHT_SECTIONS
        if (const auto it = now.find(name); it != now.end()) {
            weights = true;
            text += std::string(name) + '\0' + it->second;
        }
    if (weights) return sha256_hex(text).substr(0, 16);
    std::string hex;
    for (size_t i = 0; i < 8; ++i) hex += text_of("%02x", (unsigned) (unsigned char) text[i]);
    return hex;
}

std::string report_text(const ReportMachine& m, const ReportSource& s) {
    std::vector<Entry> entries;
    bool readable = true;
    if (s.config) readable = guarded([&] { return read_entries(*s.config, entries); }, false);
    else if (!s.model.empty()) entries.push_back({s.model, {}});
    if (!readable) entries.clear();

    std::string models;
    uint64_t gpu_free = 0;
    bool have_gpu_free = false;
    std::map<int, uint64_t> reclaim_by_card;   // per-GPU reclaim bytes, keyed by --gpu / smi card number
    std::set<int> seen_cards;
    for (size_t i = 0; i < entries.size() && i < kMostModels; ++i) {
        const Entry& e = entries[i];
        const std::string arch = guarded([&] { return s.arch(e.model); }, std::string());
        models += "\n" + model_name(e.model, arch) + "\n";
        const auto takes = [&](const Key& k) {
            return !k.flag || arch.empty() || guarded([&] { return s.takes(std::string("--") + k.name, arch); }, true);
        };
        models += "  settings: " + settings_line(e, takes) + "\n";
        if (arch.empty()) {
            models += "  its file is not there or cannot be read\n";
            continue;
        }
        const std::string others = others_text(e, [&](const std::string& name) { return guarded([&] { return s.takes("--" + name, arch); }, false); });
        if (!others.empty()) models += "  also set, but not in the plan: " + others + "\n";
        std::vector<std::string> words;
        Plan p;
        if (plan_words(e, takes, words)) {
            const auto ask = [&] {
                std::vector<std::string> w = words;
                std::string pairs;
                for (const auto& [c, r] : reclaim_by_card) {
                    if (r == 0) continue;
                    if (!pairs.empty()) pairs += ',';
                    pairs += std::to_string(c) + ":" + std::to_string(r >> 20);
                }
                if (!pairs.empty()) w.insert(w.end(), {"--plan-reclaim-mib", pairs});
                return guarded([&] { return read_plan(s.plan(e.model, w)); }, Plan{});
            };
            p = ask();
            if (p.known) {   // measure live usage once per GPU so each card gets its own reclaim
                bool need_rerun = false;
                for (const PlanCard& c : p.cards) {
                    if (c.total == 0 || !seen_cards.insert(c.smi).second) continue;
                    if (!have_gpu_free) {
                        have_gpu_free = true;
                        gpu_free = c.free;
                    }
                    if (c.total > c.free + kBusyBytes) {
                        reclaim_by_card[c.smi] = c.total - c.free - kWindowsBytes;
                        need_rerun = true;
                    }
                }
                if (need_rerun) p = ask();
            }
        }
        models += "  the engine's plan of a start: " + plan_line(p) + "\n";
        models += "  its last start: " + guarded([&] { return start_line(s.log(e.model), p.experts_total); }, std::string(kUnknown)) + "\n";
    }
    if (entries.size() > kMostModels) models += "\n" + std::to_string(entries.size() - kMostModels) + " more models are left out here.\n";

    const auto device = [&](const std::string& name) { return hardware_name(name, m.private_names); };
    const std::string maker = device(m.maker), model = device(m.model);
    std::string out = "Report about Emerald on one laptop. Read it before you paste it: it should hold nothing private.\n";
    out += "Emerald: " + device(m.version) + " (commit " + device(m.commit) + ")\n";
    out += "Laptop: " + (maker == kUnknown && model == kUnknown ? kUnknown : "maker " + maker + ", model " + model) + "\n";
    out += "GPU: " + device(m.gpu) + "\n";
    out += "GPU's share of the memory: " + gb_or_unknown(m.gpu_share) + "\n";
    out += "RAM left for Windows: " + gb_or_unknown(m.ram_total) + "\n";
    out += "Page file: " + gb_or_unknown(m.page_file) + ", can grow by " + gb_or_unknown(m.page_growth) + "\n";
    out += "NVIDIA driver: " + device(m.driver) + " (CUDA " +
           (m.driver_cuda > 0 ? text_of("%d.%d", m.driver_cuda / 1000, m.driver_cuda % 1000 / 10) : std::string(kUnknown)) + ")\n";
    const uint64_t disk = guarded([&] { return s.disk_free(entries.empty() ? std::string() : entries[0].model); }, uint64_t{0});
    out += "Free at the moment: GPU " + gb_or_unknown(gpu_free) + ", RAM " + gb_or_unknown(m.ram_free) + ", RAM and page file together " +
           gb_or_unknown(m.commit_free) + ", drive of the models " + (disk > 0 ? text_of("%.0f GB", (double) disk / kGiB) : kUnknown) + "\n";
    if (!readable) out += "Models: the settings file cannot be read (bin\\basalt.exe config check says why)\n";
    else if (entries.empty()) out += "Models: none is set up\n";
    else out += "Models set up: " + std::to_string(entries.size()) + ". For this report none was loaded.\n";
    if (reclaim_by_card.size() == 1 && seen_cards.size() <= 1) {
        const uint64_t r = reclaim_by_card.begin()->second;
        out += "Programs hold " + gb(r + kWindowsBytes) + " GB of the GPU's memory at the moment. The plans count " + gb(r) + " GB of it as free, the RAM as it is.\n";
    } else {
        for (const auto& [c, r] : reclaim_by_card)
            out += "Programs hold " + gb(r + kWindowsBytes) + " GB of GPU " + std::to_string(c) + "'s memory at the moment. The plans count " + gb(r) + " GB of it as free, the RAM as it is.\n";
    }
    return out + models;
}

}  // namespace basalt::program::cli
