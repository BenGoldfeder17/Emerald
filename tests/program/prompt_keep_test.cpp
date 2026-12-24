// tests/program/prompt_keep_test.cpp - a prompt read through its checkpoints by a session that keeps states inside a read
// (ModelSession::prefill_keep_rows): the end of the system prompt and a picture's edges cost no stop, and pictures go with the text
// around them in one call. CPU only: a session that records what it is asked for.
#include "session_runtime.hpp"

#include "basalt/core/conversation_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

constexpr int32_t kEos = 2, kUser = 3, kUserEnd = 4, kImagePad = 10, kEmbd = 4;
using Span = std::pair<int64_t, int64_t>;   // from, to

struct FakeSession final : basalt::model::ModelSession {
    int64_t keep_rows = 0;
    int part_rows = 0, rest_rows = 0;
    std::vector<Span> calls, pictures;
    std::vector<int64_t> asked;           // the positions a read was asked to keep
    std::vector<int64_t> kept, saved;     // the checkpoints saved from a kept state, and from the session's own
    std::vector<int64_t> now;             // what the last read kept
    std::vector<int64_t> own;             // points of its own choice, kept as a read passes them (Qwen4's tail checkpoints)

    bool prefill_mixed_images() const override { return true; }
    int prefill_mixed_part_rows() const override { return part_rows; }
    int prefill_rest_rows() const override { return rest_rows; }
    int64_t prefill_keep_rows() const override { return keep_rows; }
    size_t running_bytes() const override { return 16; }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    basalt::model::Result prefill_embeddings(const float*, int n_rows, int64_t pos, basalt::model::ImageGrid,
                                             const basalt::model::PrefillCallbacks&) override {
        calls.push_back({pos, pos + n_rows});
        return {};
    }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override {
        calls.push_back({r.pos, r.pos + r.n_tokens});
        for (int i = 0; i < r.n_images; ++i) pictures.push_back({r.images[i].pos, r.images[i].pos + r.images[i].n_rows});
        asked.insert(asked.end(), r.keep, r.keep + r.n_keep);
        now.clear();
        for (int i = 0; i < r.n_keep; ++i)
            if (r.keep[i] <= r.pos + r.n_tokens) now.push_back(r.keep[i]);
        for (const int64_t p : own)
            if (p > r.pos && p <= r.pos + r.n_tokens) now.push_back(p);
        return {};
    }
    std::vector<int64_t> tail_kept() const override { return now; }
    // refused, so that no device memory is touched: the read goes on without the checkpoint
    basalt::model::Result tail_state(int64_t pos, basalt::core::RunningState&) override {
        kept.push_back(pos);
        return {basalt::model::Status::NotImplemented, "a test keeps no state"};
    }
    basalt::model::Result running_state(int64_t pos, bool save, basalt::core::RunningState&) override {
        if (save) saved.push_back(pos);
        return {basalt::model::Status::NotImplemented, "a test keeps no state"};
    }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override {
        if (r.next_token) *r.next_token = kEos;
        return {};
    }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    FakeModel() {
        d.n_vocab = 64;
        d.n_embd = kEmbd;
    }
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    FakeSession* s = nullptr;
    std::unique_ptr<SessionRuntime> rt;

    explicit Harness(int64_t keep_rows, int part_rows = 0, int rest_rows = 0) {
        opts.max_context = 256;
        opts.prompt_cache = 8;
        opts.prompt_cache_root = 16;
        opts.prompt_cache_tail = 0;
        opts.conversation_cache_prefault_mib = 0;
        opts.vision = true;
        opts.image_pad_id = kImagePad;
        opts.turn_token = kUser;
        opts.eos_ids = {kEos};
        started.model = std::make_unique<FakeModel>();
        auto f = std::make_unique<FakeSession>();
        f->keep_rows = keep_rows, f->part_rows = part_rows, f->rest_rows = rest_rows;
        s = f.get();
        started.sessions.push_back(std::move(f));
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->policy.emplace(1, 0.03, false, false);
        rt->conversations = basalt::core::ConversationCache(1 << 20, 4);
        rt->bs.resize(1);
    }

    // 20 tokens of system prompt, then the user's turn: `before` tokens, the pictures' pads, `text` tokens
    Flow run(const std::filesystem::path& dir, int before, const std::vector<int>& pads, int text) {
        std::vector<int> ids(20, 30);
        ids[0] = 1;
        ids.push_back(kUser);
        ids.insert(ids.end(), (size_t) before, 31);
        const auto path = dir / "rows.sve";
        std::ofstream out(path, std::ios::binary);
        for (size_t i = 0; i < pads.size(); ++i) {
            const int32_t hdr[5] = {kEmbeddingsMagic, pads[i], 0, 0, kEmbd};
            out.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
            const std::vector<float> rows((size_t) pads[i] * kEmbd, 1.0f + (float) i);
            out.write(reinterpret_cast<const char*>(rows.data()), (std::streamsize) (rows.size() * sizeof(float)));
            ids.insert(ids.end(), (size_t) pads[i], kImagePad);
        }
        out.close();
        ids.insert(ids.end(), (size_t) text, 32);
        ids.push_back(kUserEnd);
        std::string line = pads.empty() ? "GEN 1 " : "GENI 1 " + path.string() + " ";
        for (size_t i = 0; i < ids.size(); ++i) line += (i ? "," : "") + std::to_string(ids[i]);
        rt->line = std::move(line);
        SessionRequest req(*rt);
        return req.execute();
    }
};

using Spans = std::vector<Span>;
using At = std::vector<int64_t>;

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "basalt_prompt_keep_test";
    std::filesystem::create_directories(dir);
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(p, ec); }
    } cleanup{dir};

    {   // a system prompt and a question: one read, the state at the system prompt's end kept on the way
        Harness h(8);
        CHECK(h.run(dir, 0, {}, 40) == Flow::next);
        CHECK(h.s->calls == Spans({{0, 61}}));
        CHECK(h.s->asked == At({20}) && h.s->kept == At({20}) && h.s->saved == At({61}));
    }
    {   // ... and a picture between them: still one read, with the picture's end kept too
        Harness h(8);
        CHECK(h.run(dir, 3, {12}, 9) == Flow::next);
        CHECK(h.s->calls == Spans({{0, 45}}));
        CHECK(h.s->pictures == Spans({{24, 36}}));
        CHECK(h.s->kept == At({20, 36}) && h.s->saved == At({45}));
    }
    {   // two pictures: the edge before the last one as well
        Harness h(8);
        CHECK(h.run(dir, 0, {5, 7}, 9) == Flow::next);
        CHECK(h.s->calls == Spans({{0, 42}}));
        CHECK(h.s->pictures == Spans({{21, 26}, {26, 33}}));
        CHECK(h.s->kept == At({20, 26, 33}) && h.s->saved == At({42}));
    }
    {   // a read too short to keep states inside stops at each checkpoint
        Harness h(100);
        CHECK(h.run(dir, 0, {}, 40) == Flow::next);
        CHECK(h.s->calls == Spans({{0, 20}, {20, 61}}));
        CHECK(h.s->asked.empty() && h.s->kept.empty() && h.s->saved == At({20, 61}));
    }
    {   // so does a session that keeps none
        Harness h(0);
        CHECK(h.run(dir, 0, {12}, 9) == Flow::next);
        CHECK(h.s->calls == Spans({{0, 20}, {20, 33}, {33, 42}}));
        CHECK(h.s->kept.empty() && h.s->saved == At({20, 33, 42}));
    }
    {   // parts of at most 24 rows: a picture is never cut, a rest of up to 4 rows goes with the part before it
        Harness h(8, 24, 4);
        CHECK(h.run(dir, 0, {12, 12}, 27) == Flow::next);
        CHECK(h.s->calls == Spans({{0, 33}, {33, 57}, {57, 72}}));
        CHECK(h.s->pictures == Spans({{21, 33}, {33, 45}}));
        CHECK(h.s->kept == At({20, 33, 45}) && h.s->saved == At({72}));
        Harness g(8, 24, 4);
        CHECK(g.run(dir, 0, {12, 12}, 14) == Flow::next);
        CHECK(g.s->calls == Spans({{0, 33}, {33, 59}}));
    }
    {   // the read stops where a waiting prompt parts from it: a tail point before that stop is saved at its end, since the next
        // part's read drops what this one kept
        Harness h(0);
        h.opts.batch = 2;
        h.opts.max_context = 4096;
        h.s->own = {2200, 2500};
        std::vector<int32_t> other(2300, 32);   // the prompt below up to 2300 tokens, then other text
        std::fill(other.begin(), other.begin() + 20, 30);
        other[0] = 1;
        other[20] = kUser;
        other.insert(other.end(), 40, 33);
        (void) h.rt->hold_prompt({other, false});
        CHECK(h.run(dir, 0, {}, 2600) == Flow::next);
        CHECK(h.s->calls == Spans({{0, 20}, {20, 2300}, {2300, 2621}}));
        CHECK(h.s->kept == At({2200, 2500}) && h.s->saved == At({20, 2300, 2621}));
    }

    if (g_fail) {
        std::printf("%d failures\n", g_fail);
        return 1;
    }
    std::printf("prompt_keep_test: ok\n");
    return 0;
}
