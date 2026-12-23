// tests/models/nemotronh/adapter_test.cpp - CPU tests for the Nemotron-H adapter, metadata validation, and single-digit
// Tekken pre-tokenizer split.
#include "models/nemotronh/adapter.hpp"
#include "models/nemotronh/meta.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;
namespace nh = basalt::models::nemotronh;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_failures;
    }
}

std::vector<std::string> split_pieces(const model::ModelAdapter::PreTokenizer& pt, const std::string& s) {
    std::vector<size_t> ends;
    pt.split(s.data(), s.size(), ends);
    std::vector<std::string> out;
    size_t prev = 0;
    for (size_t e : ends) {
        out.push_back(s.substr(prev, e - prev));
        prev = e;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    const std::unique_ptr<model::ModelAdapter> a = nh::make_adapter();
    check(a != nullptr, "make_adapter() returns an adapter");
    if (!a) return 1;

    check(std::strcmp(a->arch(), nh::kArch) == 0, "arch is nemotronh");
    const auto pt = a->pretokenizer();
    check(std::strcmp(pt.name, "nemotronh") == 0 && pt.ignore_merges, "nemotronh pretokenizer ignores merges");

    // Verify single-digit splitting (\p{N}) and cased word splitting without contractions
    {
        const auto p = split_pieces(pt, "Cascade-3 has 2026 tokens and don't split 42!");
        const std::vector<std::string> want = {
            "Cascade", "-", "3", " has", " ", "2", "0", "2", "6", " tokens", " and", " don", "'t", " split", " ", "4", "2", "!"
        };
        check(p == want, "single-digit Tekken pre-tokenizer matches Cascade-3 regex");
        if (p != want) {
            std::printf("  got:");
            for (const auto& x : p) std::printf(" [%s]", x.c_str());
            std::printf("\n");
        }
    }
    {
        const auto p = split_pieces(pt, "camelCase123ABC");
        const std::vector<std::string> want = {"camel", "Case", "1", "2", "3", "ABC"};
        check(p == want, "cased split separates camelCase and every single digit");
    }

    const model::KvFormats kf = a->kv_formats();
    check(kf.size() == 3 && std::strcmp(kf[0].name, "fp16") == 0 &&
              std::strcmp(kf[1].name, "int8") == 0 && std::strcmp(kf[2].name, "fp8") == 0,
          "kv formats are fp16 (default), int8, fp8");

    const model::TokenNames tn = a->token_names();
    check(tn.eos.size() == 2 && tn.eos[0] == "<|im_end|>" && tn.eos[1] == "</s>", "stop tokens are <|im_end|> and </s>");
    check(tn.turn == "<|im_start|>" && tn.reply_role == "assistant" && tn.system_role == "system", "ChatML turn/roles");

    const program::grammar::ToolForm tf = a->tool_form();
    check(tf.call_open == "<tool_call>\n" && tf.call_close == "\n</tool_call>\n" &&
              tf.fn_open == "<function=" && tf.param_open == "<parameter=",
          "Qwen3-Coder XML tool form with trailing newline before <|im_end|>");

    const program::grammar::ReplyForm rf = a->reply_form();
    check(rf.think_open == "<think>" && rf.think_close == "</think>" && !rf.reply_opens_think,
          "think reply form matches template");

    {
        program::CommonOptions o;
        o.kv = "int8";
        check(!a->finish_flags(o).has_value() && o.kv == "int8" && o.spec == 0, "--kv int8 accepted, spec defaults to 0");
        o.kv = "fp8";
        check(!a->finish_flags(o).has_value() && o.kv == "fp8", "--kv fp8 accepted");
        o.kv = "nvfp4";
        check(a->finish_flags(o).has_value(), "unsupported --kv nvfp4 refused");
        o.kv = "fp16";
        o.spec = 8;
        o.spec_given = true;
        check(!a->finish_flags(o).has_value() && o.spec == 0, "--spec >= 2 warns and turns off without drafter");
        check(a->widest_copy_window(o) == 0, "its copy windows are not sized by --spec");
    }

    const char* env = std::getenv("BASALT_NEMOTRONH_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    if (!pack.empty()) {
        core::ModelFile file;
        std::string err;
        if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
            std::printf("FAIL: %s: %s\n", pack.c_str(), err.c_str());
            ++g_failures;
        } else {
            const GgufFile gg(pack);
            const std::string verr = nh::validate_meta(gg);
            check(verr.empty(), "pack metadata validates: " + verr);
            const model::ModelDesc d = nh::describe_meta(gg);
            check(d.arch == "nemotronh" && d.n_layers > 0 && d.n_embd > 0 && d.n_vocab > 0, "pack describes geometry");
        }
    }

    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
