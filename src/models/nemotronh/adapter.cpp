// src/models/nemotronh/adapter.cpp - Nemotron-H (Cascade-3) model adapter: registers the architecture, validates and
// describes the pack from `nemotronh.*` metadata, provides the single-digit Tekken pre-tokenizer and Qwen-XML tool form,
// and creates a NemotronHModel.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/models/nemotronh/kernels.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/nemotronh/meta.hpp"
#include "models/nemotronh/model.hpp"

#include "pretok_cased.hpp"

namespace basalt::models::nemotronh {
namespace {

// Cascade-3 Tekken/Nemotron-3 pre-tokenizer: cased letter runs without contractions, single-digit splits (\p{N}).
void pretok_nemotronh(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {false, false, true});
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<NemotronHModel>(); }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { nemotronh::plan_memory(ask, out); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "nemotronh"}; }

    // Cascade-3 uses the Qwen3-Coder XML tool-call form with a trailing newline after `</tool_call>` before
    // `<|im_end|>` (chat_template.jinja: `</function>\n</tool_call>\n<|im_end|>`). Without that trailing `\n` in
    // `call_close`, emitting `\n` after `</tool_call>` enters the parallel-call repeat branch and masks `<|im_end|>`.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f = program::qwen_tool_form();
        f.call_close = "\n</tool_call>\n";
        return f;
    }

    // The chat template opens `<think>` in the generation prompt; replies close it with `</think>`.
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "<think>";
        f.think_close = "</think>";
        f.reply_opens_think = false;
        return f;
    }

    PreTokenizer pretokenizer() const override {
        PreTokenizer p;
        p.name = "nemotronh";
        p.split = pretok_nemotronh;
        p.ignore_merges = true;
        return p;
    }

    std::vector<PreTokenizer> pretokenizers() const override {
        PreTokenizer alias = pretokenizer();
        alias.name = "nemotron3";
        return {pretokenizer(), alias};
    }

    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }
    int max_slots() const override { return basalt::kernels::kWindowSegsMax; }
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    bool reads_beside(const program::CommonOptions&) const override { return false; }

    model::KvFormats kv_formats() const override { return {{"fp16"}, {"int8"}, {"fp8"}}; }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt nemotronh")) return code;
        const int block = draft_block(o.model);
        if (!o.spec_given) o.spec = block;
        if (o.spec >= 2 && block == 0) {
            basalt::log::warn("basalt nemotronh", "--spec %d off: this pack has no drafter", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }
    // a pack's DFlash 2 drafter runs unless --spec 0 or 1 turns it off (prompt lookup goes on without it)
    int planned_spec(const program::CommonOptions& o) const override {
        const int block = draft_block(o.model);
        return !o.spec_given ? block : o.spec >= 2 && block > 0 ? o.spec : 0;
    }

    model::TokenNames token_names() const override {
        return {{"<|im_end|>", "</s>"}, "<|im_start|>", "", "", "assistant", "system"};
    }

private:
    // the drafter's block when the pack holds one, else 0
    static int draft_block(const std::string& path) {
        core::ModelFile file;
        std::string err;
        const core::Json* d = !path.empty() && file.open(path, err) && file.load_meta(err) ? file.meta().get("dflash2") : nullptr;
        const core::Json* n = d ? d->get("block") : nullptr;
        return n && n->is_number() ? std::min(kRows, (int) n->num()) : 0;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::nemotronh
