// tests/model/adapter_builtin_test.cpp - the program's own registration: every adapter the build holds, once each, DeepSeek's
// load error and shipped profiles, and the flags each model reports as lossy. Linking the models needs the CUDA runtime,
// so this runs where that is installed; no GPU work. ctest passes the repo's data/profiles as the first argument.
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/shipped_profiles.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/kv_formats.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/schema.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#ifdef BASALT_MODEL_QWEN4EXP
#include "../../src/models/qwen4exp/cli/options.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

/// A .basalt of these sections, one byte each: enough for what a start reads from the section table alone.
std::string write_pack(const std::filesystem::path& path, const std::vector<std::string>& sections) {
    using namespace basalt::core;
    std::vector<char> file((size_t) kHeaderBytes, 0);
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, sizeof h.magic);
    h.version = kModelVersion;
    h.n_sections = (uint32_t) sections.size();
    for (size_t i = 0; i < sections.size(); ++i) {
        SectionEntry e{};
        std::memcpy(e.name, sections[i].data(), sections[i].size());
        e.offset = (file.size() + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
        e.bytes = 1;
        file.resize((size_t) e.offset + 1, 0);
        std::memcpy(file.data() + sizeof h + i * sizeof e, &e, sizeof e);
    }
    h.file_bytes = file.size();
    std::memcpy(file.data(), &h, sizeof h);
    std::ofstream(path, std::ios::binary).write(file.data(), (std::streamsize) file.size());
    return path.string();
}

}  // namespace

int main(int argc, char** argv) {
    using namespace basalt;
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        if (!ok) ++failures;
    };
    models::register_builtin_models();
    models::register_builtin_models();
    // BASALT_MODELS decides which adapters exist: each built model is registered once, each left out is refused by name
    size_t built = 0;
    const auto expect = [&](const char* arch, bool is_built) {
        built += is_built ? 1 : 0;
        check((model::find_adapter(arch) != nullptr) == is_built, is_built ? "a built model is registered" : "a model left out is not registered");
        if (!is_built) {
            const std::string why = model::unavailable_architecture(arch);
            check(why.find("left out") != std::string::npos && why.find("BASALT_MODELS=") != std::string::npos &&
                      why.find(std::string("-DBASALT_MODELS=\"")) != std::string::npos && why.find(arch) != std::string::npos,
                  "a model left out is refused with the option that adds it");
        }
    };
#ifdef BASALT_MODEL_QWEN4EXP
    expect("qwen4exp", true);
#else
    expect("qwen4exp", false);
#endif
#ifdef BASALT_MODEL_DEEPSEEK41
    expect("deepseek41", true);
#else
    expect("deepseek41", false);
#endif
#ifdef BASALT_MODEL_QWEN35
    expect("qwen35", true);
#else
    expect("qwen35", false);
#endif
#ifdef BASALT_MODEL_QWEN35MOE
    expect("qwen35moe", true);
#else
    expect("qwen35moe", false);
    const std::string omitted = model::unavailable_architecture("qwen35moe");
    check(omitted.find("deprecated") != std::string::npos && omitted.find("Qwen4-35B-A3B") != std::string::npos,
          "the omitted deprecated model names its successor");
#endif
#ifdef BASALT_MODEL_HY4FLASH
    expect("hy4flash", true);
    // and under the architecture its test pack (made from the AngelSlim GGUF) carries
    check(model::find_adapter("hy_v4_flash") != nullptr, "hy4flash also answers to hy_v4_flash");
    check(model::find_adapter("hy_v4_flash") != nullptr && std::string(model::find_adapter("hy_v4_flash")->arch()) == "hy4flash",
          "found by hy_v4_flash, the adapter reports hy4flash (the flag table's key)");
    ++built;
#else
    expect("hy4flash", false);
#endif
#ifdef BASALT_MODEL_INKLING2
    expect("inkling2", true);
#else
    expect("inkling2", false);
#endif
#ifdef BASALT_MODEL_ERNIE55
    expect("ernie55", true);
#else
    expect("ernie55", false);
#endif
#ifdef BASALT_MODEL_GEMMA4
    expect("gemma4", true);
#else
    expect("gemma4", false);
#endif
#ifdef BASALT_MODEL_GLM5NEXT
    expect("glm5next", true);
    // and under the architecture a pack converted from the release's GGUF keeps in its gguf_kv
    check(model::find_adapter("glm5-next") != nullptr, "glm5next also answers to glm5-next");
    check(model::find_adapter("glm5-next") != nullptr && std::string(model::find_adapter("glm5-next")->arch()) == "glm5next",
          "found by glm5-next, the adapter reports glm5next (the flag table's key)");
    check(model::find_flag("--spec", model::find_adapter("glm5-next")->arch()) != nullptr,
          "a glm5-next pack takes --spec (#2877)");
    ++built;
#else
    expect("glm5next", false);
#endif
#ifdef BASALT_MODEL_MISTRAL5
    expect("mistral5", true);
#else
    expect("mistral5", false);
#endif
#ifdef BASALT_MODEL_MUSEGLIMMER
    expect("museglimmer", true);
#else
    expect("museglimmer", false);
#endif
#ifdef BASALT_MODEL_NEMOTRONH
    expect("nemotronh", true);
#else
    expect("nemotronh", false);
#endif
    check(model::adapter_names().size() == built, "registering twice keeps one adapter per name");
    if (const model::ModelAdapter* ds = model::find_adapter("deepseek41")) {
        model::Started started;
        check(ds->start({}, started).status == model::Status::Error, "deepseek41 start without a path is an error");
        const auto o = ds->make_options();
        check(!ds->finish_flags(*o) && o->lossy.empty(), "deepseek41 with no flag is not lossy");
        // the drafter's ranking ranks its own 3 x 128 experts: one file for every pack, one with experts removed too
        const std::string ranking = "deepseek41-dspark-3x128.prof";
        check(ds->shipped_profiles("deepseek41-40x384") == std::vector<std::string>{"deepseek41-40x384.prof", ranking},
              "deepseek41 40 x 384 ships its routing order and the drafter's ranking");
        check(ds->shipped_profiles("deepseek41-40x192") == std::vector<std::string>{ranking},
              "deepseek41 with experts removed reads the same drafter ranking");
        if (argc < 2) {
            check(false, "deepseek41: the data/profiles folder is given");
        } else {
            const std::string path = std::string(argv[1]) + "/" + ranking;
            uint64_t bytes = 0;
            std::vector<std::pair<int32_t, int32_t>> pairs;
            int64_t slots = 0;
            std::string err;
            check(core::missing_shipped_profile(argv[1], ds->shipped_profiles("deepseek41-40x384")).empty(),
                  "deepseek41: every profile it ships is in data/profiles");
            check(platform::file_size(path, bytes) &&
                      core::read_expert_profile(core::FileRange{path, 0, bytes}, 3, 128, pairs, slots, err) && pairs.size() == 3 * 128,
                  "deepseek41: the drafter's ranking reads at its 3 stages x 128 experts");
        }
    }
    // one flag as the command line gives it: the flag table reads it, then the routing reader or the model's own store takes it
    const auto take_flag = [](const model::ModelAdapter& a, std::vector<char*>& argv, int& i, program::CommonOptions& o) {
        int code = 0;
        model::FlagArgs args((int) argv.size(), argv.data(), i);
        const model::FlagRow* row = model::find_flag(argv[i], a.arch());
        model::FlagValue value;
        if (row == nullptr || !model::read_flag(*row, a.arch(), args, value, code)) return false;
        if (row->id == model::Flag::route_tail_skip || row->id == model::Flag::route_prior) model::read_route_flag(row->id, args, o.route, code);
        else if (!a.apply_flag(*row, value, args, o, code)) return false;
        return code == 0;
    };
    // the flags as the command line gives them, then the model's finish_flags
    const auto lossy_of = [&](const model::ModelAdapter& a, std::vector<std::string> words) {
        const auto o = a.make_options();
        words.insert(words.begin(), "basalt");
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        for (int i = 1; i < (int) argv.size(); ++i)
            if (!take_flag(a, argv, i, *o)) return std::vector<program::CommonOptions::LossyFlag>{{"?", argv[i]}};
        (void) a.finish_flags(*o);
        return o->lossy;
    };
    if (const model::ModelAdapter* q = model::find_adapter("qwen4exp")) {
#ifdef BASALT_MODEL_QWEN4EXP
        models::qwen4exp::Options loop;
        loop.serve = true;
        loop.loop.adapter = "adapter.safetensors";
        loop.loop.passes = 3;
        check(!q->finish_flags(loop) && loop.batch == 1 &&
                  !models::qwen4exp::cli::validate_generation_options(loop, false),
              "looped serving accepts the implicit single slot");
        loop.batch = 2;
        check(!models::qwen4exp::cli::validate_generation_options(loop, false),
              "looped serving takes parallel slots");
#endif
        const auto o = q->make_options();
        o->spec_given = true;
        o->spec = 1;
        check(q->planned_spec(*o) == 0, "qwen4exp plans plain decode with --spec 1");
        o->spec = 2;
        check(q->planned_spec(*o) == 4, "qwen4exp plans two extra rows for prompt lookup");
        o->spec = 7;
        check(q->planned_spec(*o) == 8, "qwen4exp caps the lookup window at the verifier width");
        // a wider --spec is the opt-in and keeps its tier: to 32 rows as it always has, past 32 to a solo window's 64
        o->spec = 8;
        check(q->planned_spec(*o) == 8, "qwen4exp --spec 8 stays the default 8-row window");
        o->spec = 9;
        check(q->planned_spec(*o) == 11, "qwen4exp --spec 9 opts into the wide tier with its two lookup rows");
        o->spec = 30;
        check(q->planned_spec(*o) == 32, "qwen4exp --spec 30 reaches the 32-row window");
        o->spec = 32;
        check(q->planned_spec(*o) == 32, "qwen4exp --spec 32 is a 32-row window, as before the 64-row one");
        o->spec = 33;
        check(q->planned_spec(*o) == 35, "qwen4exp --spec 33 opts into the widest tier");
        o->spec = 64;
        check(q->planned_spec(*o) == 64, "qwen4exp --spec 64 is a 64-row window");
        o->spec = 200;
        check(q->planned_spec(*o) == 64, "qwen4exp caps any wider --spec at the 64 rows a solo window holds");
        o->spec = 6;
        o->suffix_draft = 0;
        check(q->planned_spec(*o) == 6, "qwen4exp keeps --spec without prompt lookup");
        o->spec = 200;
        check(q->planned_spec(*o) == 64, "qwen4exp caps a wider --spec without prompt lookup too");
        o->spec = 6;
        o->suffix_draft = 3;
        o->mtp_max_t = 4;
        check(q->planned_spec(*o) == 6, "qwen4exp keeps --spec with a separate MTP cap");

#ifdef BASALT_MODEL_QWEN4EXP
        {   // the wide copy windows a start may choose: only where the DFlash 2 drafter runs (the MTP drafts new text
            // 2.7 times slower in a 64-row start)
            namespace fs = std::filesystem;
            const fs::path dir = fs::temp_directory_path() /
                ("basalt-adapter-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            fs::create_directories(dir);
            const std::vector<std::string> mtp = {"mtp/dense", "mtp/dense.index", "mtp/experts"};
            const auto with = [&mtp](std::vector<std::string> more) { more.insert(more.end(), mtp.begin(), mtp.end()); return more; };
            const std::string both = write_pack(dir / "both.basalt", with({"dflash2"})),
                              block = write_pack(dir / "block.basalt", {"dflash2"}),
                              mtp_only = write_pack(dir / "mtp.basalt", mtp),
                              three = write_pack(dir / "three.basalt", with({"dflash2", "dmtp"})),
                              none = write_pack(dir / "none.basalt", {"dense"});
            const auto widest = [q](const std::string& pack, const std::string& drafter) {
                const auto a = q->make_options();
                a->model = pack;
                static_cast<models::qwen4exp::Options&>(*a).drafter = drafter;
                const int rows = q->widest_copy_window(*a);
                if (rows == 0) return 0;
                a->spec = rows, a->spec_given = true;   // as the start sets it
                return q->planned_spec(*a);
            };
            check(widest(both, "") == 64 && widest(both, "dflash2") == 64 && widest(block, "") == 64,
                  "qwen4exp names 64 as the --spec of its widest copy windows where DFlash 2 drafts");
            check(widest(both, "mtp") == 0, "qwen4exp --drafter mtp keeps its own windows");
            check(widest(mtp_only, "") == 0, "a pack with the MTP drafter alone keeps its own windows");
            check(widest(three, "") == 0 && widest(three, "dmtp") == 0, "the DMTP drafter, which drafts behind the MTP, too");
            check(widest(three, "dflash2") == 64, "--drafter dflash2 beside a dmtp section takes the wide ones");
            check(widest(none, "") == 0 && widest("", "") == 0, "no drafter, no pack: no wide windows");
            std::error_code ignored;
            fs::remove_all(dir, ignored);
        }
#endif

        check(lossy_of(*q, {}).empty(), "qwen4exp with no flag is not lossy");
        const auto one = lossy_of(*q, {"--route-tail-skip", "7"});
        check(one.size() == 1 && one[0].flag == "--route-tail-skip" &&
                  one[0].effect == "--route-tail-skip 7 drops low-ranked missed experts",
              "qwen4exp --route-tail-skip 7 is lossy, with its warning");
        const auto all = lossy_of(*q, {"--route-prior", "1.5", "--route-tail-skip"});
        check(all.size() == 2 && all[0].effect == "--route-prior 1.5 changes expert routing" &&
                  all[1].effect == "--route-tail-skip 9 drops low-ranked missed experts",
              "qwen4exp: every lossy flag, bare ones at their defaults, in the warning order");
        const auto cp_bare = lossy_of(*q, {"--route-coprune"});
        check(cp_bare.size() == 1 && cp_bare[0].flag == "--route-coprune" &&
                  cp_bare[0].effect == "--route-coprune 4:0.16:2 prunes low-utility window experts",
              "qwen4exp bare --route-coprune defaults to safe (4:0.16:2) and is lossy");
        const auto cp_safe = lossy_of(*q, {"--route-coprune", "safe"});
        check(cp_safe.size() == 1 && cp_safe[0].effect == "--route-coprune 4:0.16:2 prunes low-utility window experts",
              "qwen4exp --route-coprune safe preset");
        const auto cp_custom = lossy_of(*q, {"--route-coprune", "3:0.19:1", "--resident-experts"});
        check(cp_custom.size() == 1 && cp_custom[0].effect == "--route-coprune 3:0.19:1 prunes low-utility window experts",
              "qwen4exp --route-coprune custom K:W:P");
        const auto cp_next = lossy_of(*q, {"--route-coprune", "--resident-experts"});
        check(cp_next.size() == 1 && cp_next[0].effect == "--route-coprune 4:0.16:2 prunes low-utility window experts",
              "qwen4exp bare --route-coprune does not swallow the following flag");
        for (const char* removed_preset : {"balanced", "turbo"}) {
            const auto o = q->make_options();
            std::vector<std::string> words = {"basalt", "--route-coprune", removed_preset};
            std::vector<char*> argv;
            for (auto& w : words) argv.push_back(w.data());
            int i = 1;
            // the flag is taken bare and leaves the word unread (i stays at the flag): the command line then refuses
            // the word as an unknown argument, as any word no flag names
            check(take_flag(*q, argv, i, *o) && i == 1 && model::find_flag(argv[2], q->arch()) == nullptr,
                  "qwen4exp --route-coprune does not accept removed named presets");
        }
        for (const char* bad_spec : {"10:0.16", "0:0.16", "4:0", "4:1.5", "4:0.16:99", "4"}) {
            const auto o = q->make_options();
            std::vector<std::string> words = {"basalt", "--route-coprune", bad_spec};
            std::vector<char*> argv;
            for (auto& w : words) argv.push_back(w.data());
            int i = 1;
            check(!take_flag(*q, argv, i, *o), "qwen4exp --route-coprune rejects invalid spec");
        }
    }
    // the routing flags of every mixture-of-experts model: the bare prior is the model's own; the tail skip needs the pack's
    // experts per token, so without a pack it is refused
    for (const auto& [arch, bare] : {std::pair<const char*, const char*>{"deepseek41", "0.1"}, {"hy4flash", "0.01"}}) {
        const model::ModelAdapter* m = model::find_adapter(arch);
        if (m == nullptr) continue;
        const auto p = lossy_of(*m, {"--route-prior"});
        check(p.size() == 1 && p[0].effect == std::string("--route-prior ") + bare + " changes expert routing", "the bare --route-prior is the model's");
        const auto o = m->make_options();
        std::vector<std::string> words = {"basalt", "--route-tail-skip", "3"};
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        int i = 1;
        check(take_flag(*m, argv, i, *o) && o->route.tail_skip == 3, "--route-tail-skip 3 is taken");
        check(m->finish_flags(*o).value_or(0) == 2, "--route-tail-skip without the pack's experts per token is refused");
    }
    check(model::find_flag("--route-prior", "qwen35") == nullptr && model::find_flag("--route-prior", "hy4flash") != nullptr,
          "a dense model does not take the routing flags");
    check(model::find_flag("--embedding-gpu", "qwen35") != nullptr &&
              model::find_flag("--embedding-gpu", "qwen35moe") != nullptr &&
              model::find_flag("--embedding-gpu", "qwen4exp") != nullptr &&
              model::find_flag("--embedding-gpu", "gemma4") == nullptr,
          "--embedding-gpu is declared for qwen35, qwen35moe and qwen4exp only");
    if (const model::ModelAdapter* q = model::find_adapter("qwen35")) {
        // Emerald's configs set "spec": 64 for the models whose lookup windows go that wide; this one takes its own most
        auto o = std::make_unique<program::CommonOptions>();
        o->spec_given = true;
        o->spec = 64;
        check(q->planned_spec(*o) == 16, "qwen35 plans a wider --spec as the 16 rows its windows hold");
        check(!q->finish_flags(*o).has_value() && o->spec <= 16, "qwen35 caps a wider --spec instead of refusing the start");
        o->spec = -1;
        check(q->finish_flags(*o).value_or(0) == 2, "qwen35 refuses a negative --spec");
    }
    check(model::find_flag("--route-coprune", "qwen35") == nullptr && model::find_flag("--route-coprune", "qwen4exp") != nullptr,
          "a dense model does not take --route-coprune");
    if (const model::ModelAdapter* e = model::find_adapter("ernie55")) {
        const program::GpuModes gm = e->gpu_modes();
        check(gm.peer == 6 && gm.split == 2 && gm.tensor == 0,
              "ernie55 peer takes the main card and five peers, split two cards");
        const auto tf = e->tool_form();
        check(tf.call_open == "<ernie:tool_call>\n" && tf.call_close == "\n</ernie:tool_call>" &&
                  tf.fn_open == "<invoke name=\"" && tf.fn_mid == "\">" && tf.fn_close == "</invoke>" &&
                  tf.param_open == "<parameter name=\"" && tf.param_mid_text == "\">" &&
                  tf.param_mid_value == "\">" && tf.param_close == "</parameter>" &&
                  tf.text_end == "</parameter>" && tf.calls_share_block && tf.trigger == "<ernie:tool_call>",
              "ernie55 tool_form matches compact <invoke><parameter> wire format");
        const auto rf = e->reply_form();
        check(rf.think_open == "<ernie:think>" && rf.think_close == "</ernie:think>" &&
                  rf.header.empty() && rf.answer_open.empty(),
              "ernie55 reply_form uses <ernie:think> / </ernie:think>");
    }
    if (const model::ModelAdapter* mt = model::find_adapter("mistral5")) {
        const program::GpuModes gm = mt->gpu_modes();
        check(gm.peer == 6 && gm.split == 0 && gm.tensor == 2,
              "mistral5 peer takes the main card and five peers, tensor takes two cards, no split");
    }
    if (const model::ModelAdapter* k = model::find_adapter("inkling2")) {
        namespace gr = program::grammar;
        const gr::ToolForm saved = gr::tool_form();
        gr::set_tool_form(k->tool_form());
        std::string err;
        const auto g = gr::Grammar::parse(gr::tool_call_gbnf(
            R"([{"name":"search","parameters":{"type":"object","properties":{"query":{"type":"string"},"num_results":{"type":"integer"}},"required":["query"]}}])",
            gr::ToolGrammarOptions{}, err), err);
        bool takes = false;
        if (g) {
            gr::GrammarState s(g);
            takes = s.accept("<|message_model|>search<|content_invoke_tool_json|>{\"name\":\"search\",\"args\":"
                             "{\"num_results\":3,\"query\":\"x\"}}<|end_message|>") && s.accepting();
        }
        check(takes, "inkling2: a call with its argument keys sorted, as the template writes them, passes the tool grammar");
        gr::set_tool_form(saved);
    }
    // --kv: each model's list is declared in its adapter, default first, and the flag check, the plan answer and the settings
    // table's row in docs/configuration/index.md all read it
    struct KvExpect {
        const char* arch;
        std::vector<std::string> supported;
        std::vector<std::string> experimental;
    };
    const std::vector<KvExpect> kv_expect = {
        {"qwen4exp", {"fp16", "int8", "nvfp4", "k8v4", "k8v5"}, {"k8v5"}},
        {"qwen35", {"fp16", "int8", "nvfp4", "k8v5"}, {"k8v5"}},
        {"qwen35moe", {"fp16", "int8", "nvfp4", "k8v5"}, {"k8v5"}},
        {"deepseek41", {"fp8", "fp16"}, {}},
        {"hy4flash", {"fp16", "fp8", "f32"}, {}},
        {"inkling2", {"fp16", "fp8", "int8", "nvfp4"}, {}},
        {"ernie55", {"fp8", "fp16"}, {}},
        {"gemma4", {"fp16", "fp8"}, {}},
        {"glm5next", {}, {}},
        {"mistral5", {"fp8", "int8"}, {}},
        {"museglimmer", {"fp16", "fp8", "int8", "nvfp4"}, {}},
    };
    const auto names_of = [](const model::KvFormats& f, bool experimental_only) {
        std::vector<std::string> out;
        for (const model::KvFormat& k : f)
            if (!experimental_only || k.experimental) out.push_back(k.name);
        return out;
    };
    std::map<std::string, std::vector<std::string>> kv_declared;   // arch -> supported, for the docs check
    std::map<std::string, std::vector<std::string>> kv_marked;
    for (const KvExpect& e : kv_expect) {
        const model::ModelAdapter* a = model::find_adapter(e.arch);
        if (a == nullptr) continue;
        const model::KvFormats f = a->kv_formats();
        const std::string who = std::string(e.arch) + " --kv";
        kv_declared[e.arch] = names_of(f, false);
        kv_marked[e.arch] = names_of(f, true);
        check(names_of(f, false) == e.supported && names_of(f, true) == e.experimental, (who + " list, order and experimental marks").c_str());
        if (e.supported.empty()) {
            check(model::kv_formats_json(f).empty(), (who + ": a model without it reports no kv object").c_str());
            continue;
        }
        std::string json = "{\"supported\":[", marks;
        for (size_t i = 0; i < e.supported.size(); ++i) json += (i ? ",\"" : "\"") + e.supported[i] + "\"";
        for (size_t i = 0; i < e.experimental.size(); ++i) marks += (i ? ",\"" : "\"") + e.experimental[i] + "\"";
        json += "],\"default\":\"" + e.supported[0] + "\",\"experimental\":[" + marks + "]}";
        check(model::kv_formats_json(f) == json, (who + " as the plan answer reports it").c_str());
        bool every_accepted = true;
        for (const std::string& v : e.supported) {
            const auto o = a->make_options();
            o->kv = v;
            every_accepted = every_accepted && !a->finish_flags(*o) && o->kv == v;
        }
        check(every_accepted, (who + ": every listed value passes").c_str());
        const auto none = a->make_options();
        check(!a->finish_flags(*none) && (none->kv.empty() || none->kv == e.supported[0]), (who + ": no value is the default").c_str());
        const auto bad = a->make_options();
        bad->kv = "int3";
        check(a->finish_flags(*bad).value_or(0) == 2, (who + ": a value outside the list is refused").c_str());
        std::string accepted = e.supported[0] + " (default)";
        for (size_t i = 1; i < e.supported.size(); ++i)
            accepted += ", " + e.supported[i] + (std::find(e.experimental.begin(), e.experimental.end(), e.supported[i]) != e.experimental.end() ? " (experimental)" : "");
        check(model::kv_refusal(f, "int3") == "--kv int3: invalid value; accepted: " + accepted, (who + ": the refusal names the accepted values").c_str());
    }
    // docs/configuration/index.md: the `kv` row's values and defaults, model by model, are the declared lists
    if (argc < 3) {
        check(false, "the docs check is given docs/configuration/index.md");
    } else {
        std::ifstream in(argv[2]);
        std::string line, row;
        while (std::getline(in, line))
            if (line.rfind("| `kv` |", 0) == 0) row = line;
        check(!row.empty(), "docs: the settings table has a `kv` row");
        std::vector<std::string> cells;
        for (size_t at = row.find('|'); at != std::string::npos;) {   // the first four cells: flag, scope, values, default
            const size_t next = row.find('|', at + 1);
            if (next == std::string::npos) break;
            cells.push_back(row.substr(at + 1, next - at - 1));
            at = next;
            if (cells.size() == 4) break;
        }
        // the docs' names for the models, and the adapter each one is
        const std::map<std::string, std::string> doc_arch = {
            {"Flash-Next", "qwen4exp"}, {"Qwen4-35B-A3B", "qwen4exp"}, {"DeepSeek", "deepseek41"}, {"Qwen3.8-27B", "qwen35"},
            {"Qwen3.6-35B-A3B", "qwen35moe"}, {"Hy4-flash", "hy4flash"}, {"Inkling 2 Mini", "inkling2"},
            {"ERNIE-5.5-Flash", "ernie55"}, {"Gemma 4", "gemma4"}, {"Mistral 5 Nano", "mistral5"},
            {"Muse Glimmer 1.5", "museglimmer"}, {"Nemotron-Labs Cascade-3", "nemotronh"}};
        const auto trim = [](std::string t) {
            const size_t b = t.find_first_not_of(' '), e = t.find_last_not_of(' ');
            return b == std::string::npos ? std::string() : t.substr(b, e - b + 1);
        };
        const auto split = [&](const std::string& text, char sep) {
            std::vector<std::string> out;
            std::stringstream ss(text);
            for (std::string part; std::getline(ss, part, sep);) out.push_back(trim(part));
            return out;
        };
        const auto unquote = [&](std::string t) {
            t = trim(t);
            if (t.size() >= 2 && t.front() == '`' && t.back() == '`') t = t.substr(1, t.size() - 2);
            return t;
        };
        std::map<std::string, std::vector<std::string>> doc_supported, doc_marked;
        std::map<std::string, std::string> doc_default;
        bool shaped = cells.size() == 4;
        if (shaped) {
            for (const std::string& group : split(cells[2], ';')) {   // "Flash-Next and Qwen4-35B-A3B: `fp16`, `k8v5` (experimental)"
                const size_t colon = group.find(": ");
                if (colon == std::string::npos) { shaped = false; break; }
                std::vector<std::string> names;
                for (const std::string& n : split(group.substr(0, colon), ',')) {
                    size_t and_at;
                    std::string rest = n;
                    while ((and_at = rest.find(" and ")) != std::string::npos) {
                        names.push_back(rest.substr(0, and_at));
                        rest = rest.substr(and_at + 5);
                    }
                    names.push_back(rest);
                }
                std::vector<std::string> values, marked;
                for (const std::string& v : split(group.substr(colon + 2), ',')) {
                    const size_t mark = v.find(" (experimental)");
                    values.push_back(unquote(mark == std::string::npos ? v : v.substr(0, mark)));
                    if (mark != std::string::npos) marked.push_back(values.back());
                }
                for (const std::string& n : names) {
                    const auto at = doc_arch.find(n);
                    if (at == doc_arch.end()) { shaped = false; break; }
                    doc_supported[at->second] = values;
                    doc_marked[at->second] = marked;
                }
            }
            for (const std::string& d : split(cells[3], ',')) {   // "Flash-Next `fp16`, DeepSeek `fp8`"
                const size_t tick = d.find(" `");
                const auto at = tick == std::string::npos ? doc_arch.end() : doc_arch.find(d.substr(0, tick));
                if (at == doc_arch.end()) { shaped = false; break; }
                doc_default[at->second] = unquote(d.substr(tick + 1));
            }
            // a default is a model's, and the models sharing a list share its default
            for (const auto& [name, arch] : doc_arch)
                if (doc_default.count(arch) == 0 && doc_supported.count(arch) != 0) shaped = false;
        }
        check(shaped, "docs: the `kv` row reads as `Model: values` groups and `Model default` entries");
        for (const auto& [arch, supported] : kv_declared) {
            if (supported.empty()) {
                check(doc_supported.count(arch) == 0, (std::string("docs: ") + arch + " takes no --kv and the row names no values for it").c_str());
                continue;
            }
            const auto at = doc_supported.find(arch);
            check(at != doc_supported.end() && at->second == supported && doc_marked[arch] == kv_marked[arch] &&
                      doc_default[arch] == supported.front(),
                  (std::string("docs: the `kv` row matches ") + arch + "'s declared formats, marks and default").c_str());
        }
    }
    return failures ? 1 : 0;
}
