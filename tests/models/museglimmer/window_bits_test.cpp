// tests/models/museglimmer/window_bits_test.cpp - a row's logits and its seeded draw do not depend on the window it is
// computed in: the same tokens one a window, in lone windows of 2 to 64 rows, in batch windows beside other slots at
// other positions, and on the path a draft tree keeps, bit for bit. How wide a window is follows measured times
// (spec/draft_policy.cpp) and how many slots share a round follows the traffic, so a reply repeats only while this holds.
// Behind a short prompt and one past 8,192 keys, where the attention takes eight rows a block. Needs a Muse Glimmer pack
// with its drafter (argument or BASALT_MUSEGLIMMER_PACK; a second argument names the --kv) and a GPU; exits 77 without.
#include "models/museglimmer/adapter.hpp"

#include "basalt/kernels/sampler.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++g_failures;
}

void need(const model::Result& e, const char* what) {
    if (!e.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, e.message.c_str());
        std::exit(1);
    }
}

constexpr int kSlots = 4, kRows = 64, kTree = 48;

int32_t token_at(int64_t i) { return 1000 + (int32_t) ((i * 7919) % 100000); }

// the draw of token number `counter`: the settings of a request with a seed
kernels::SamplerParams sampler(int64_t counter) {
    kernels::SamplerParams p;
    p.temperature = 1.0f, p.top_p = 0.95f, p.top_k = 100, p.seed = 7;
    p.counter = (uint64_t) counter;
    return p;
}

// what each row gave with one row a window
struct Rows {
    std::vector<std::vector<float>> logits;
    std::vector<int32_t> picks;
};

// How many of a window's rows 0 .. n - 1 differ from the reference's rows from `at` on.
int differ(model::ModelSession& s, const Rows& ref, int at, int n, const int32_t* picks) {
    std::vector<float> row(ref.logits[0].size());
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        need(s.copy_logits(i, row.data()), "copy_logits");
        const std::vector<float>& want = ref.logits[(size_t) (at + i)];
        bad += std::memcmp(row.data(), want.data(), want.size() * sizeof(float)) != 0 || picks[i] != ref.picks[(size_t) (at + i)];
    }
    return bad;
}

void read(model::ModelSession& s, const std::vector<int32_t>& text, int n) {
    model::PrefillRequest p;
    p.tokens = text.data(), p.n_tokens = n, p.total_tokens = n;
    need(s.prefill_chunk(p), "prefill");
}

void at_position(const std::vector<model::ModelSession*>& s, size_t nv, int prompt) {
    const std::string behind = " (behind " + std::to_string(prompt) + " tokens)";
    std::vector<int32_t> text((size_t) prompt + kRows);
    for (size_t i = 0; i < text.size(); ++i) text[i] = token_at((int64_t) i);
    for (model::ModelSession* x : s) read(*x, text, prompt);

    Rows one;
    for (int i = 0; i < kRows; ++i) {
        const kernels::SamplerParams sp = sampler(i);
        int32_t pick = -1;
        one.logits.emplace_back(nv);
        model::DecodeRequest r;
        r.tokens = text.data() + prompt + i, r.n_tokens = 1, r.pos = prompt + i, r.sampling = &sp;
        r.next_token = &pick, r.logits = one.logits.back().data();
        need(s[0]->decode_window(r), "one row");
        one.picks.push_back(pick);
    }

    for (const int width : {2, 4, 7, 16, 24, 64}) {
        int bad = 0;
        for (int at = 0; at < kRows; at += width) {
            const int n = std::min(width, kRows - at);
            const kernels::SamplerParams sp = sampler(at);
            int32_t picks[kRows] = {};
            model::DecodeRequest r;
            r.tokens = text.data() + prompt + at, r.n_tokens = n, r.pos = prompt + at, r.sampling = &sp, r.row_tokens = picks;
            need(s[0]->decode_window(r), "lone window");
            bad += differ(*s[0], one, at, n, picks);
        }
        check(bad == 0, "windows of " + std::to_string(width) + ": " + std::to_string(bad) + " of 64 rows differ from one row a window" + behind);
    }

    // rounds of two to four slots; every slot goes through the same tokens at its own pace (at most kRows of them)
    const int share[][kSlots] = {{1, 1, 1, 1}, {16, 3, 8, 5}, {16, 16, 16, 16}, {2, 12, 0, 0}, {1, 7, 16, 0}, {5, 12, 1, 9}, {5, 12, 1, 9}};
    int at[kSlots] = {}, bad = 0, rows = 0;
    for (const int (&n)[kSlots] : share) {
        std::vector<model::ModelSession*> peers;
        std::vector<model::DecodeRequest> reqs;
        kernels::SamplerParams sp[kSlots];
        int32_t picks[kSlots][kRows] = {};
        std::vector<int> slot;
        for (int k = 0; k < kSlots; ++k) {
            if (n[k] == 0) continue;
            sp[k] = sampler(at[k]);
            model::DecodeRequest r;
            r.tokens = text.data() + prompt + at[k], r.n_tokens = n[k], r.pos = prompt + at[k], r.sampling = &sp[k], r.row_tokens = picks[k];
            peers.push_back(s[(size_t) k]), reqs.push_back(r), slot.push_back(k);
        }
        need(peers[0]->decode_batch(peers.data(), reqs.data(), (int) peers.size()), "batch window");
        for (const int k : slot) {
            bad += differ(*s[(size_t) k], one, at[k], n[k], picks[k]);
            at[k] += n[k], rows += n[k];
        }
    }
    check(bad == 0, "rounds of two to four slots: " + std::to_string(bad) + " of " + std::to_string(rows) + " rows differ from one row a window" + behind);

    // a seeded reply written one row a window, then again over the drafter's trees
    Rows reply;
    std::vector<int32_t> said{text[(size_t) prompt]};
    for (int i = 0; i < kTree; ++i) {
        const kernels::SamplerParams sp = sampler(i);
        int32_t pick = -1;
        reply.logits.emplace_back(nv);
        model::DecodeRequest r;
        r.tokens = &said.back(), r.n_tokens = 1, r.pos = prompt + i, r.sampling = &sp;
        r.next_token = &pick, r.logits = reply.logits.back().data();
        need(s[0]->decode_window(r), "the reply's row");
        reply.picks.push_back(pick);
        said.push_back(pick);
    }
    int trees = 0, kept = 0;
    bad = 0;
    read(*s[0], text, prompt);
    for (int p = 0; p + 16 <= kTree;) {
        int32_t win[16] = {said[(size_t) p]}, picks[16] = {};
        float conf[16] = {};
        int n = 0, accepted = -1;
        need(s[0]->draft_begin(win[0], prompt + p, 15), "draft_begin");
        need(s[0]->draft_end(win + 1, conf, 15, n, {}), "draft_end");
        const kernels::SamplerParams sp = sampler(p);
        model::DecodeRequest r;
        r.tokens = win, r.n_tokens = n + 1, r.pos = prompt + p, r.sampling = &sp, r.row_tokens = picks;
        r.drawn_drafts = true, r.tree_accepted = &accepted;
        need(s[0]->decode_window(r), "tree window");
        if (accepted >= 0) ++trees;
        else for (accepted = 0; accepted < n && win[accepted + 1] == picks[accepted];) ++accepted;
        bad += differ(*s[0], reply, p, accepted + 1, picks);
        kept += accepted + 1;
        p += accepted + 1;
    }
    check(trees > 0 && bad == 0, "windows over a draft tree: " + std::to_string(bad) + " of " + std::to_string(kept) + " kept rows differ from one row a window, " +
                                     std::to_string(trees) + " trees" + behind);
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    {
        program::CommonOptions o;
        o.model = pack;
        if (a->planned_spec(o) == 0) {
            std::printf("skip: %s carries no drafter\n", pack.c_str());
            return 77;
        }
    }
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 16384;
    req.sessions = kSlots;
    req.kv = argc > 2 ? argv[2] : "int8";
    req.draft = true;
    req.spec = kRows;
    model::Started started;
    need(a->start(req, started), "start");
    std::vector<model::ModelSession*> s;
    for (auto& p : started.sessions) s.push_back(p.get());
    for (model::ModelSession* x : s) {
        need(x->prepare(), "prepare");
        need(x->kv_back(8300 + 2 * kRows), "kv_back");
    }
    const size_t nv = (size_t) started.model->desc().n_vocab;
    at_position(s, nv, 300);
    at_position(s, nv, 8300);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
