// tests/program/doctor_report_test.cpp - the text of `basalt doctor --report` for a made-up computer (no GPU, no model): what it
// says, and that nothing private gets into it, whatever the config, the engine's answers, the logs and the errors hold.
#include "doctor_report.hpp"

#include "basalt/core/model_format.hpp"
#include "basalt/platform/machine_facts.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace basalt::program::cli;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%-86s %s\n", what, ok ? "ok" : "FAIL");
    failures += !ok;
}
bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }
std::string lower(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}
size_t lines(const std::string& text) { return (size_t) std::count(text.begin(), text.end(), '\n'); }

// everything about Jane Doe that lies in the files, the answers and the errors below
constexpr const char* kPrivate[] = {"jane", "doe", "lapt0p7", "sk-secret", "hunter2", "192.168.7.20", "example.org", "8123", "diary",
                                    "divorce", "gpu-1b2c", "sn-5cd9", "users", "c:\\", "d:\\", ":/", "appdata", "@", "http", "api", "alias"};
bool clean(const std::string& text) {
    const std::string t = lower(text);
    for (const char* p : kPrivate)
        if (has(t, p)) {
            std::printf("  found \"%s\": %.90s\n", p, text.c_str() + (t.find(p) > 30 ? t.find(p) - 30 : 0));
            return false;
        }
    for (const char c : text)
        if (c != '\n' && (c < 32 || c > 126)) return false;
    return true;
}

const char* kConfig = R"(// Jane's settings
{
  "version": 2,
  "models": [
    { "model": "C:\\Users\\Jane Doe\\models\\Qwen4-35B-A3B-NVFP4.basalt", "alias": "Jane's diary", "gpu": "1",
      "max-context": 262144, "kv": "int8", "max_running": 4, "vision": "dynamic", "idle-unload": 1800, "embedding-gpu": true,
      "conversation-cache-dir": "D:\\Jane Doe\\chats", "system-prompt": "My divorce" },
    { "model": "D:/Jane Doe/Mistral-5-Nano-Preview-MXFP4.basalt", "alias": "sk-secret-1", "gpu": "GPU-1b2c-77", "kv": "C:\\Users\\Jane Doe", "resident-budget-gib": 24 },
    { "model": "~/models/janes-own.basalt", "alias": "divorce", "max-context": "64k", "spec": 0 },
    { "base": "divorce", "alias": "doe-lora", "adapter": "C:\\Users\\Jane Doe\\lora" },
    { "model": "gone/Muse-Glimmer-1.5-30B-NVFP4.basalt" }
  ],
  "engine": { "vram-reserve-mib": 1024, "ram-reserve-mib": 4096, "conversation-cache-mib": 2048, "spec": 64, "gpu-wait": "lazy",
              "jane-doe-key": "hunter2", "log": "C:\\Users\\Jane Doe\\e.log" },
  "server": { "host": "192.168.7.20", "port": 8123, "api-key": "sk-secret-1", "public-url": "https://jane.example.org" }
})";

const char* kFits = R"(noise from C:\Users\Jane Doe
{"arch":"qwen4exp","model":"Jane's diary","cards":[{"visible":0,"token":"GPU-1b2c-77","smi":0,"name":"DOE-LAPT0P7"}],"notes":["C:\\Users\\Jane Doe"],"error":"","memory":{"kv":"int8","context":262144,"verdict":"fits","why":"","experts":{"total":10240,"bytes":18119557120},"cards":[{"device":0,"role":"main","free":38223224832,"total":39191576576,"reserve":1073741824,"weights":14390657024,"kv":{"bytes":123153408,"per_token":12100,"full":3245534208},"workspace":221774464,"runtime":1652033444,"vision":0,"experts":{"count":10240,"full":10240,"bytes":18122014720,"share":1.0000},"used":34509633060}],"host":{"experts":0,"expert_bytes":0,"total":1258336620,"available":14323146752}}}
)";
const char* kRam = R"({"cards":[{"smi":0}],"memory":{"verdict":"ram","why":"","experts":{"total":14848,"bytes":49627004928},"cards":[{"free":38223224832,"total":39191576576,"reserve":1073741824,"weights":4997910788,"kv":{"bytes":0,"full":2573526016},"workspace":127453184,"runtime":354418688,"experts":{"count":9193,"full":8410,"bytes":30726094848},"used":36205877508}],"host":{"total":6941638656}}})";
const char* kNo = R"({"cards":[{"smi":0}],"error":"C:\\Users\\Jane Doe","memory":{"verdict":"no","why":"museglimmer: out of device memory for 18985 MiB of weights of C:\\Users\\Jane Doe\\models","experts":{"total":0},"cards":[{"free":12884901888,"total":12884901888}],"host":{"total":0}}})";

const char* kLog =
    "12-26 01:00:00 basalt: system: Windows, CUDA driver 13.5 / runtime 13.5\n"
    "12-26 01:00:01 basalt mistral5: expert homes of 512 per layer: main card 1, second card 0, RAM 2, file 509; main card copies 0\n"
    "12-26 02:00:00 basalt: system: Windows, CUDA driver 13.5 / runtime 13.5\n"
    "12-26 02:00:00 basalt: gpus: DOE-LAPT0P7 (nvidia-smi 0)\n"
    "12-26 02:00:01 basalt mistral5: draft head (C:\\Users\\Jane Doe\\data\\mtp.txt, 101 MiB)\n"
    "12-26 02:00:01 basalt mistral5: expert homes of 512 per layer: main card 263, second card 0, RAM 60, file 189; main card copies 0 (31685 MiB free as the tier opened)\n"
    "12-26 02:00:02 basalt mistral5: VRAM expert tier 23.74 GiB, 263 of 512 experts per layer (51%); CPU pool 19 workers\n"
    "12-26 02:00:08 basalt mistral5: VRAM expert tier 317 of 512 experts per layer (263 beside the prompt workspaces)\n"
    "12-26 02:00:09 basalt serve: 2210 MiB of VRAM free with everything loaded\n"
    "12-26 02:00:09 basalt serve: RAM 8.25 GiB free, commit charge 9.29 GiB free (RAM plus page file)\n"
    "12-26 02:00:10 basalt serve: conversation \"My divorce\" at D:\\Jane Doe\\chats, RAM 1.00 GiB free, commit charge 1.00 GiB free\n";

ReportMachine made_up() {
    ReportMachine m;
    m.version = "1.3.2";
    m.commit = "abcdef123";
    m.maker = "Contoso Inc.";
    m.model = "ProBook X1 (14-inch)";
    m.gpu = "RTX Spark N1X (6144-core Blackwell RTX GPU)";
    m.gpu_share = 37376ull << 20;
    m.driver = "621.24";
    m.driver_cuda = 13050;
    m.ram_total = 26811ull << 20;
    m.ram_free = 13825ull << 20;
    m.page_file = 12ull << 30;
    m.page_growth = 66ull << 30;
    m.commit_free = 24ull << 30;
    m.private_names = {"Jane Doe", "janedoe", "DOE-LAPT0P7", "Doe"};
    return m;
}

ReportSource sources() {
    ReportSource s;
    s.config = kConfig;
    s.arch = [](const std::string& model) -> std::string {
        if (has(model, "gone/")) return "";
        if (has(model, "janes-own")) return "nemotronh";
        return has(model, "Mistral") ? "mistral5" : "qwen4exp";
    };
    s.takes = [](const std::string& flag, const std::string& arch) {      // as the engine's table: a name that is none is not taken
        static const std::set<std::string> engine = {
            "--gpu", "--gpu-mode", "--max-context", "--kv", "--kv-resident", "--max-running", "--kv-pool", "--spec", "--embedding-gpu", "--vision", "--mmap-experts",
            "--resident-experts", "--resident-cpu-experts", "--resident-budget-gib", "--vram-reserve-mib", "--ram-reserve-mib", "--conversation-cache-mib",
            "--conversation-cache-dir", "--kv-disk", "--adapter", "--prompt-cache", "--vram-elastic", "--temperature", "--model"};
        return engine.count(flag) != 0 && !(flag == "--spec" && arch == "mistral5");
    };
    s.plan = [](const std::string&, const std::vector<std::string>&) -> std::string { return kFits; };
    s.log = [](const std::string&) -> std::string { return kLog; };
    s.disk_free = [](const std::string&) -> uint64_t { return 760ull << 30; };
    return s;
}

std::string header(const std::vector<std::pair<const char*, char>>& sections) {
    std::string h((size_t) basalt::core::kHeaderBytes, '\0');
    basalt::core::FileHeader f{};
    std::memcpy(f.magic, basalt::core::kModelMagic, sizeof f.magic);
    f.version = 2;
    f.n_sections = (uint32_t) sections.size();
    std::memcpy(h.data(), &f, sizeof f);
    for (size_t i = 0; i < sections.size(); ++i) {
        basalt::core::SectionEntry e{};
        std::snprintf(e.name, sizeof e.name, "%s", sections[i].first);
        std::memset(e.sha256, sections[i].second, sizeof e.sha256);
        std::memcpy(h.data() + sizeof f + i * sizeof e, &e, sizeof e);
    }
    return h;
}

}  // namespace

int main() {
    {
        const std::string t = report_text(made_up(), sources());
        std::printf("%s\n", t.c_str());
        check(clean(t), "nothing of the user's, the computer's, the paths, keys, hosts or titles is in it");
        check(has(t, "Read it before you paste it") && t.find("Read it") < t.find('\n'), "the first line asks to read it before it is pasted");
        check(has(t, "Emerald: 1.3.2 (commit abcdef123)") && has(t, "maker Contoso Inc., model ProBook X1 (14-inch)"), "the version and the laptop");
        check(has(t, "GPU's share of the memory: 36.5 GB") && has(t, "RAM left for Windows: 26.2 GB") && has(t, "NVIDIA driver: 621.24 (CUDA 13.5)") &&
                  has(t, "Page file: 12.0 GB, can grow by 66.0 GB"), "the share, the RAM, the driver and the page file");
        check(has(t, "GPU 35.6 GB, RAM 13.5 GB, RAM and page file together 24.0 GB, drive of the models 760 GB"), "what is free at the moment, in one line");
        check(has(t, "Qwen4-35B-A3B-NVFP4\n  settings: gpu 1, max-context 262144, kv int8, max-running 4, spec 64, embedding-gpu on, vision dynamic, "
                     "vram-reserve-mib 1024, ram-reserve-mib 4096, conversation-cache-mib 2048, gpu-wait lazy, idle-unload 1800\n"),
              "a model's settings, the shared ones with its own");
        check(has(t, "fits. GPU 32.1 of 35.6 GB free: weights 13.4, experts 16.9, conversations 0.1 to 3.0, other 1.7; kept free 1.0. RAM 1.2 GB. "
                     "Experts on the GPU: 10240 of 10240."), "the engine's plan, in GB");
        check(has(t, "last start: experts on the GPU: 6340 of 10240, 317 of each layer's 512 (263 in fixed places, 54 more beside them); "
                     "fixed places elsewhere: 60 in RAM, 189 on the SSD; free when it was ready: 2.2 GB of the GPU's, "
                     "8.2 GB of RAM, 9.3 GB of RAM and page file together. It may be older than these settings.\n"), "the last start in the log, not the one before");
        check(has(t, "settings: gpu not known, ") && has(t, "kv not known, resident-budget-gib 24") && !has(t.substr(t.find("Mistral")), "spec 64, embedding"),
              "a value that is none is not printed, and no setting the model does not take");
        check(has(t, "another model of the kind nemotronh\n  settings: max-context 64k, spec 0"), "a file of the user's own is not named; the entry's setting wins");
        check(has(t, "Muse-Glimmer-1.5-30B-NVFP4") && has(t, "its file is not there"), "a model whose file is gone");
        check(t == report_text(made_up(), sources()), "the same again for the same computer");
    }
    {   // five models, as many as the installer offers: short enough to be read
        ReportSource s = sources();
        std::string c = "{\"models\": [";
        for (const char* m : {"Qwen4-35B-A3B-NVFP4", "Qwen4-35B-A3B-abliterated-NVFP4", "Muse-Glimmer-1.5-30B-NVFP4", "Mistral-5-Nano-Preview-MXFP4",
                              "Nemotron-Labs-Cascade-3-30B-A3B-NVFP4"})
            c += std::string(c.back() == '[' ? "" : ",") + "{\"model\": \"models/" + m + ".basalt\"}";
        s.config = c + "]}";
        const std::string t = report_text(made_up(), s);
        check(lines(t) <= 40 && has(t, "Models set up: 5"), "all five models: at most 40 lines");
        c += ",{\"model\": \"a\"},{\"model\": \"b\"},{\"model\": \"c\"}";
        s.config = c + "]}";
        check(has(report_text(made_up(), s), "2 more models are left out here"), "more than six: the rest is counted");
    }
    {   // the flags of the plan
        ReportSource s = sources();
        std::vector<std::vector<std::string>> asked;
        s.plan = [&](const std::string&, const std::vector<std::string>& w) -> std::string { asked.push_back(w); return kRam; };
        const std::string t = report_text(made_up(), s);
        const std::vector<std::string> want = {"--gpu", "1", "--max-context", "262144", "--kv", "int8", "--max-running", "4", "--spec", "64", "--embedding-gpu",
                                               "--vision", "--vram-reserve-mib", "1024", "--ram-reserve-mib", "4096", "--conversation-cache-mib", "2048"};
        check(asked.size() == 2 && asked[0] == want, "the plan gets the entry's flags; none is asked with a value that is not known");
        check(has(t, "starts, a part of it in RAM or on the SSD. GPU 33.7 of 35.6") && has(t, "Experts on the GPU: 9193 of 14848, 8410 with a full context."),
              "a plan with a part of the experts elsewhere");
        check(has(t, "last start: experts on the GPU: 9193 of 14848, 317 of each layer's 512 ("), "the last start counts them as the plan does");
    }
    {   // which GPU: in every form the server takes, and as the plan is asked
        ReportSource s = sources();
        std::vector<std::string> asked;
        s.plan = [&](const std::string&, const std::vector<std::string>& w) -> std::string { asked = w; return kFits; };
        const auto with = [&](const std::string& keys) {
            asked = {"none"};
            s.config = "{\"models\": [{\"model\": \"m\", " + keys + "}], \"engine\": {\"gpu\": 2}}";
            return report_text(made_up(), s);
        };
        using Words = std::vector<std::string>;
        check(has(with("\"spec\": 0"), "settings: gpu 2, spec 0\n") && asked == Words{"--gpu", "2", "--spec", "0"}, "the GPU as a number, for all models");
        check(has(with("\"gpu\": [0, 1], \"gpu-mode\": \"peer\""), "settings: gpu 0,1, gpu-mode peer\n") && asked == Words{"--gpu", "0,1", "--gpu-mode", "peer"},
              "a list of GPUs");
        check(has(with("\"gpu\": \"0, 1\", \"gpu-mode\": \"split\""), "settings: gpu 0,1, gpu-mode split\n") && asked.size() == 4 && asked[1] == "0,1",
              "the same as words");
        check(has(with("\"gpu\": \"all\""), "settings: gpu all\n") && asked == Words{"--gpu", "all"}, "all GPUs");
        check(has(with("\"gpu\": \"\""), "settings: none, all as Emerald chooses\n") && asked.empty(), "an empty one is none");
        for (const char* odd : {"\"GPU-1b2c-77\"", "\"0,\"", "\"1.5\"", "\"12345\"", "true", "[\"jane\"]", "[]", "-1"}) {
            const std::string t = with(std::string("\"gpu\": ") + odd);
            check(clean(t) && has(t, "settings: gpu not known\n") && has(t, "plan of a start: not known") && asked == Words{"none"}, "a GPU that is none");
        }
    }
    {   // "kv-pool": true is the server's --kv-pool on
        ReportSource s = sources();
        std::vector<std::string> asked;
        s.plan = [&](const std::string&, const std::vector<std::string>& w) -> std::string { asked = w; return kFits; };
        s.config = R"({"models": [{"model": "m", "kv-pool": true, "embedding-gpu": true, "spec": 0}]})";
        const std::string t = report_text(made_up(), s);
        check(has(t, "settings: kv-pool on, spec 0, embedding-gpu on\n") && asked == std::vector<std::string>{"--kv-pool", "on", "--spec", "0", "--embedding-gpu"},
              "a pool that is on has its value in the plan's words");
    }
    {   // digits and dots are not always a number
        ReportSource s = sources();
        s.config = R"({"models": [{"model": "m", "max-context": "1.5M", "spec": "192.168.7.20", "ram-reserve-mib": "4096.", "vram-reserve-mib": "."}]})";
        const std::string t = report_text(made_up(), s);
        check(clean(t) && has(t, "settings: max-context 1.5M, spec not known, vram-reserve-mib not known, ram-reserve-mib 4096.\n"), "an address is no number");
    }
    {   // the switches that say where the experts outside the GPU lie
        ReportSource s = sources();
        std::vector<std::string> asked;
        s.plan = [&](const std::string&, const std::vector<std::string>& w) -> std::string { asked = w; return kRam; };
        s.config = R"({"models": [{"model": "m", "mmap-experts": true, "resident-cpu-experts": true, "resident-experts": false}]})";
        const std::string t = report_text(made_up(), s);
        check(has(t, "settings: mmap-experts on, resident-experts off, resident-cpu-experts on\n") &&
                  asked == std::vector<std::string>{"--mmap-experts", "--resident-cpu-experts"}, "experts left in the file: printed, and in the plan's words");
    }
    {   // K/V streamed from RAM
        ReportSource s = sources();
        std::vector<std::string> asked;
        s.plan = [&](const std::string&, const std::vector<std::string>& w) -> std::string { asked = w; return kRam; };
        for (const char* value : {"20480", "\"host\"", "\"auto\""}) {
            s.config = "{\"models\": [{\"model\": \"m\", \"kv\": \"int8\", \"kv-resident\": " + std::string(value) + "}]}";
            std::string plain = value;
            plain.erase(std::remove(plain.begin(), plain.end(), '"'), plain.end());
            check(has(report_text(made_up(), s), ("settings: kv int8, kv-resident " + plain + "\n").c_str()) &&
                      asked == std::vector<std::string>{"--kv", "int8", "--kv-resident", plain}, "K/V streamed from RAM: printed, and in the plan's words");
        }
    }
    {   // the engine's other settings: named, so that nobody takes the plan for more than it is, and never with their value
        ReportSource s = sources();
        std::vector<std::string> asked;
        s.plan = [&](const std::string&, const std::vector<std::string>& w) -> std::string { asked = w; return kFits; };
        s.config = R"({"models": [{"model": "m", "spec": 0, "kv_disk": "C:\\Users\\Jane Doe\\kv", "adapter": ["C:\\Users\\Jane Doe\\lora"], "temperature": 0.7,
                       "vram-elastic": false, "alias": "Jane's diary", "jane-doe": 1, "prompt-cache=C:\\Users\\Jane Doe": 4}], "engine": {"--prompt-cache": 8, "sk-secret-1": 3}})";
        const std::string t = report_text(made_up(), s);
        check(clean(t) && has(t, "settings: spec 0\n  also set, but not in the plan: adapter, kv-disk, prompt-cache\n  the engine's plan"),
              "other settings of the engine are named, without a value; anything else is not");
        check(asked == std::vector<std::string>{"--spec", "0"}, "and the plan is asked without them");
        s.config = R"({"models": [{"model": "m", "spec": 0, "temperature": 0.7}]})";
        check(!has(report_text(made_up(), s), "also set"), "no such line where there are none");
    }
    {   // a server that runs holds the GPU: the plans are asked again as if it had ended
        ReportSource s = sources();
        std::vector<std::string> last;
        s.plan = [&](const std::string&, const std::vector<std::string>& w) -> std::string {
            last = w;
            const bool again = std::find(w.begin(), w.end(), "--plan-reclaim-mib") != w.end();
            return again ? kFits : R"({"cards":[{"smi":3}],"memory":{"verdict":"no","cards":[{"free":7516192768,"total":39191576576}]}})";
        };
        const std::string t = report_text(made_up(), s);
        check(last.size() > 2 && last.back() == "3:29184" && has(t, "Programs hold 29.5 GB") && has(t, "GPU 7.0 GB, RAM") && !has(t, "will not start"),
              "a GPU in use: the plans count what programs hold as free, and the text says so");
    }
    {
        ReportSource s = sources();
        s.plan = [](const std::string&, const std::vector<std::string>&) -> std::string { return kNo; };
        const std::string t = report_text(made_up(), s);
        check(clean(t) && has(t, "will not start: too little memory (12.0 GB of the GPU's free)"), "a plan that says no, without the engine's own words");
        const auto because = [&](const std::string& why) {
            s.plan = [why](const std::string&, const std::vector<std::string>&) -> std::string {
                return "{\"memory\":{\"verdict\":\"no\",\"why\":\"" + why + "\",\"cards\":[{\"free\":38117834752,\"total\":39191576576}]}}";
            };
            return report_text(made_up(), s);
        };
        for (const char* why : {"--max-context 262144 needs 9000 MiB, 8000 MiB available; lower --max-context or use --kv int8",
                                "mistral5: not enough device memory for the expert tier", "--expert-cache 9000: only 4000 fit (12.00 GiB free, 1024 MiB reserve)",
                                "--max-context 262144: its KV leaves the main card's expert cache 100 slots, a token needs 240",
                                "the main card has 900 MiB free; the dense weights, the session and the reserve take 9000 MiB, which leaves no expert cache",
                                "the experts need 17 GiB of RAM, 9 GiB is available"})
            check(has(because(why), "will not start: too little memory (35.5 GB of the GPU's free)\n"), "too little memory, in the engine's words for it");
        for (const char* why : {"mistral5: --kv-pool N|full: the pool holds one conversation of the context and the slots' state; no floor",
                                "--max-context 2097152 is outside 1,024 .. 1048576", "mistral5: --vision: the pack has no image encoder", "--adapter: Jane Doe"}) {
            const std::string u = because(why);
            check(clean(u) && has(u, "will not start: the engine refuses one of these settings\n") && !has(u, "too little"), "a setting the model does not take");
        }
    }
    {   // every part fails, with an error that names the user
        ReportSource s = sources();
        const auto fail = [](auto&&...) -> std::string { throw std::runtime_error("C:\\Users\\Jane Doe: denied"); };
        s.plan = fail;
        s.log = fail;
        s.disk_free = [](const std::string&) -> uint64_t { throw std::runtime_error("D:\\Jane Doe"); };
        s.takes = [](const std::string&, const std::string&) -> bool { throw std::runtime_error("Jane Doe"); };
        std::string t = report_text(made_up(), s);
        check(clean(t) && has(t, "plan of a start: not known") && has(t, "last start: not known") && has(t, "drive of the models not known"),
              "parts that fail are not known, and the rest goes on");
        s.arch = fail;
        t = report_text(made_up(), s);
        check(clean(t) && has(t, "Models set up: 4"), "also when no model file can be read");
        const std::string empty = report_text(ReportMachine{}, s);
        check(clean(empty) && has(empty, "Laptop: not known") && has(empty, "Page file: not known") && has(empty, "RAM left for Windows: not known"),
              "a computer that says nothing");
    }
    for (const char* text : {"", "{", "[]", "{\"models\": 3}", "C:\\Users\\Jane Doe", "{\"api-key\": \"sk-secret-1\", \"models\": [}"}) {
        ReportSource s = sources();
        s.config = text;
        const std::string t = report_text(made_up(), s);
        check(clean(t) && has(t, "the settings file cannot be read") && has(t, "36.5 GB"), "a broken config: said, without its text; the computer is there");
    }
    {
        ReportSource s = sources();
        s.config.reset();
        check(has(report_text(made_up(), s), "Models: none is set up"), "no config");
        s.config = "{\"models\": []}";
        check(has(report_text(made_up(), s), "Models: none is set up"), "a config without models");
        s.config = "{\"models\": [3, null, {\"model\": 5}, {\"alias\": \"Jane\"}], \"engine\": \"Doe\"}";
        const std::string t = report_text(made_up(), s);
        check(clean(t) && has(t, "Models: none is set up"), "entries that are none");
        s.config.reset();
        s.model = "C:\\Users\\Jane Doe\\Qwen4-35B-A3B-NVFP4.basalt";
        const std::string one = report_text(made_up(), s);
        check(clean(one) && has(one, "Qwen4-35B-A3B-NVFP4\n  settings: none, all as Emerald chooses"), "a pack named on the command line");
    }
    {   // logs: a start that did not come to ready, Qwen4's and Muse's words, numbers that are not there
        ReportSource s = sources();
        const auto with = [&](const char* log) {
            s.log = [log](const std::string&) -> std::string { return log; };
            return report_text(made_up(), s);
        };
        check(has(with("1 basalt: system: Windows\n1 basalt mistral5: expert homes of 512 per layer: main card 9, second card 0, RAM 8, file 7;\n"),
                  "experts on the GPU: 180 of 10240, 9 of each layer's 512; fixed places elsewhere: 8 in RAM, 7 on the SSD; it did not say that it was ready"),
              "a start that was not ready");
        s.plan = [](const std::string&, const std::vector<std::string>&) -> std::string { return ""; };
        check(has(with("1 basalt: system: W\n1 basalt mistral5: expert homes of 512 per layer: main card 0, second card 0, RAM 512, file 0; main card copies 90 (1 MiB "
                       "free as the tier opened)\n"), "experts on the GPU: 90 of each layer's 512 (0 in fixed places, 90 more beside them); fixed places elsewhere: 512"),
              "without a plan: of each layer; copies count too");
        s.plan = [](const std::string&, const std::vector<std::string>&) -> std::string { return kFits; };
        check(has(with("1 basalt: system: W\n1 basalt generate: expert cache 10240 slots, 16.88 GiB of VRAM; policy is PROFILE\n1 basalt serve: 14848 MiB of VRAM free "
                       "with everything loaded\n"), "room for 10240 experts on the GPU (16.9 GB); free when it was ready: 14.5 GB of the GPU's. It may be older than "
                  "these settings.\n"), "Qwen4's line");
        check(has(with(""), "last start: not known\n") && has(with("Jane Doe"), "last start: not known\n"), "no log, or one without a start");
        const std::string odd = with("1 basalt: system: W\n1 basalt x: expert homes of Jane Doe per layer\n1 basalt serve: Jane MiB of VRAM free with everything loaded\n");
        check(clean(odd) && has(odd, "it did not say that it was ready"), "lines with words where numbers belong");
    }
    {
        const std::vector<std::string> names = {"Al", "DOE-LAPT0P7", "Jane"};
        check(hardware_name("Yoga Slim 7", {"li"}) == "Yoga Slim 7" && hardware_name("Al Book", names) == "not known" &&
                  hardware_name("Alien 17", names) == "Alien 17", "a short name counts as a word of its own");
        check(hardware_name("Desk of jane", names) == "not known" && hardware_name("xDOE-LAPT0P7x", names) == "not known" &&
                  hardware_name("JaneBook", names) == "not known", "a long one anywhere, in any case");
        check(hardware_name("C:\\x", {}) == "not known" && hardware_name("a/b", {}) == "not known" && hardware_name("a@b", {}) == "not known" &&
                  hardware_name("a\nb", {}) == "not known" && hardware_name("J\xC3\xBCrgen", {}) == "not known" && hardware_name("", {}) == "not known" &&
                  hardware_name(std::string(81, 'x'), {}) == "not known", "paths, addresses, line ends and other alphabets are no hardware name");
        check(hardware_name(" ProArt P16 ", {}) == "ProArt P16", "blanks around it go");
    }
    {   // the same folder names as serve/engine/modelfile.py's cache_dir gives for these digests
        const std::string now = header({{"meta", 1}, {"experts", 2}, {"dense", 3}, {"gguf", 4}, {"dflash2", 5}});
        check(pack_cache_name(now, "") == "a4033cdd7bbea6f6", "the log's folder of a pack");
        check(pack_cache_name(now, header({{"meta", 9}})) == "e3560bcf261316d5", "of one that got a drafter: by the header it had before");
        check(pack_cache_name(header({{"meta", 1}}), "") == "0101010101010101", "of one without weights");
        check(pack_cache_name("no pack", "").empty() && pack_cache_name(header({}), "").empty(), "none for what is no pack");
    }
    {   // all documented enum values for kKeys[] are accepted and do not suppress --gpu-plan (including prompt-a16: global, kv: f32)
        ReportSource s = sources();
        s.takes = [](const std::string&, const std::string&) { return true; };
        std::vector<std::string> asked;
        s.plan = [&](const std::string&, const std::vector<std::string>& w) -> std::string { asked = w; return kFits; };
        const auto check_enum = [&](const char* key, const char* json_val, const char* printed, bool expect_flag, const char* flag_val) {
            asked = {"sentinel"};
            s.config = std::string(R"({"models":[{"model":"m",")") + key + "\":" + json_val + "}]}";
            const std::string t = report_text(made_up(), s);
            const std::string want_set = std::string("settings: ") + key + " " + printed + "\n";
            bool ok = has(t, want_set.c_str()) && !has(t, "not known") && asked != std::vector<std::string>{"sentinel"};
            if (expect_flag) {
                std::vector<std::string> want_w = {std::string("--") + key};
                if (flag_val != nullptr && flag_val[0] != '\0') want_w.push_back(flag_val);
                ok = ok && asked == want_w;
            }
            check(ok, (std::string("enum accepted without suppressing --gpu-plan: ") + key + "=" + json_val).c_str());
        };
        check_enum("prompt-a16", "\"global\"", "global", true, "global");
        check_enum("prompt-a16", "\"all\"", "all", true, "all");
        check_enum("prompt-a16", "\"off\"", "off", false, "");
        check_enum("prompt-a16", "true", "on", true, "");
        for (const char* v : {"fp16", "fp8", "f32", "int8", "nvfp4", "k8v4", "k8v5"})
            check_enum("kv", (std::string("\"") + v + "\"").c_str(), v, true, v);
        for (const char* v : {"direct", "ram", "auto", "vram"})
            check_enum("ple-io", (std::string("\"") + v + "\"").c_str(), v, true, v);
        for (const char* v : {"peer", "split", "tensor", "pool"})
            check_enum("gpu-mode", (std::string("\"") + v + "\"").c_str(), v, true, v);
        for (const char* v : {"auto", "spin", "yield", "block", "lazy"})
            check_enum("gpu-wait", (std::string("\"") + v + "\"").c_str(), v, false, "");
        for (const char* v : {"host", "auto"})
            check_enum("kv-resident", (std::string("\"") + v + "\"").c_str(), v, true, v);
        for (const char* v : {"on", "full"})
            check_enum("kv-pool", (std::string("\"") + v + "\"").c_str(), v, true, v);
        check_enum("expert-cache", "\"auto\"", "auto", true, "auto");
        check_enum("vision", "\"dynamic\"", "dynamic", true, "");
        check_enum("vision", "\"cpu\"", "cpu", false, "");
        check_enum("vision", "\"off\"", "off", false, "");
    }
    {   // multi-GPU reclaim: each card is measured and reclaimed independently (no GPU 0 reclaim misattribution)
        ReportSource s = sources();
        // Model A on GPU 0 (idle: 35.6/36.5 GB), Model B on GPU 1 (busy: 7.0/36.5 GB)
        s.config = R"({"models":[{"model":"models/Qwen4-35B-A3B-NVFP4.basalt","gpu":"0"},{"model":"models/Muse-Glimmer-1.5-30B-NVFP4.basalt","gpu":"1"}]})";
        std::vector<std::vector<std::string>> calls;
        s.plan = [&](const std::string& m, const std::vector<std::string>& w) -> std::string {
            calls.push_back(w);
            const auto it = std::find(w.begin(), w.end(), "--plan-reclaim-mib");
            const std::string reclaim = (it != w.end() && it + 1 != w.end()) ? *(it + 1) : "";
            if (has(m, "Qwen4"))
                return R"({"cards":[{"smi":0}],"memory":{"verdict":"fits","cards":[{"free":38223224832,"total":39191576576,"used":34509633060}]}})";
            if (reclaim.find("1:29184") != std::string::npos)
                return R"({"cards":[{"smi":1}],"memory":{"verdict":"fits","cards":[{"free":38223224832,"total":39191576576,"used":34509633060}]}})";
            return R"({"cards":[{"smi":1}],"memory":{"verdict":"no","cards":[{"free":7516192768,"total":39191576576}]}})";
        };
        const std::string t = report_text(made_up(), s);
        check(calls.size() == 3 && has(t, "GPU 1's memory") && !has(t, "GPU 0's memory") && !has(t, "will not start"),
              "multi-GPU: busy GPU 1 is reclaimed even after idle GPU 0 was queried first");
        // Single multi-GPU model (--gpu 0,1) with different busy amounts on card 0 and card 1
        s.config = R"({"models":[{"model":"models/Qwen4-35B-A3B-NVFP4.basalt","gpu":"0,1","gpu-mode":"peer"}]})";
        std::string last_reclaim;
        s.plan = [&](const std::string&, const std::vector<std::string>& w) -> std::string {
            const auto it = std::find(w.begin(), w.end(), "--plan-reclaim-mib");
            last_reclaim = (it != w.end() && it + 1 != w.end()) ? *(it + 1) : "";
            if (!last_reclaim.empty())
                return R"({"cards":[{"smi":0},{"smi":1}],"memory":{"verdict":"fits","cards":[{"free":38223224832,"total":39191576576,"used":34509633060},{"free":24696061952,"total":25769803776,"used":10000000000}]}})";
            return R"({"cards":[{"smi":0},{"smi":1}],"memory":{"verdict":"no","cards":[{"free":7516192768,"total":39191576576},{"free":10737418240,"total":25769803776}]}})";
        };
        const std::string t2 = report_text(made_up(), s);
        check(last_reclaim == "0:29184,1:13312" && has(t2, "GPU 0's memory") && has(t2, "GPU 1's memory"),
              "multi-GPU: --gpu 0,1 attributes each card's own reclaim independently");
    }
    {   // trailing slashes on USERPROFILE / HOME do not defeat personal_names redaction
        check(basalt::platform::home_leaf_name("C:\\Users\\Jane Doe") == "Jane Doe", "home_leaf_name: plain Windows path");
        check(basalt::platform::home_leaf_name("C:\\Users\\Jane Doe\\") == "Jane Doe", "home_leaf_name: trailing backslash stripped");
        check(basalt::platform::home_leaf_name("C:\\Users\\Jane Doe\\\\") == "Jane Doe", "home_leaf_name: multiple trailing backslashes stripped");
        check(basalt::platform::home_leaf_name("/home/alice/") == "alice", "home_leaf_name: trailing slash stripped");
        check(basalt::platform::home_leaf_name("C:\\").empty() && basalt::platform::home_leaf_name("/").empty() &&
                  basalt::platform::home_leaf_name("").empty(),
              "home_leaf_name: root or empty path yields empty");
    }
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
