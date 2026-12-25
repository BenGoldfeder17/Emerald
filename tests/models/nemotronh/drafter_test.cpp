// tests/models/nemotronh/drafter_test.cpp - Nemotron-H's DFlash 2 drafter on a real pack that holds one: a reply decoded with
// drafts is the plain reply; its drafts fit the text; a pass replayed from its graph gives the drafts of a pass run as launched;
// rows kept in a batch window give the drafts rows of a lone window give; a prompt chunk's rows, a conversation taken back to a
// checkpoint and one restored from outside all draft on.
// Skips with exit code 77 when no pack (argv[1] or BASALT_NEMOTRONH_DRAFTER_PACK), no drafter in it or no GPU is present.
#include "models/nemotronh/adapter.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}
void must(const model::Result& r, const char* what) {
    if (r.ok()) return;
    std::fprintf(stderr, "%s failed: %s\n", what, r.message.c_str());
    std::exit(1);
}

struct Drafts {
    std::vector<int32_t> ids;
    std::vector<float> conf;
    bool operator==(const Drafts& o) const { return ids == o.ids && conf == o.conf; }
};

Drafts draft(model::ModelSession& s, int32_t anchor, int64_t pos) {
    Drafts d{std::vector<int32_t>(16), std::vector<float>(16)};
    int n = 0;
    must(s.draft_begin(anchor, pos, 15), "draft_begin");
    must(s.draft_end(d.ids.data(), d.conf.data(), 15, n, {}), "draft_end");
    d.ids.resize((size_t) n);
    d.conf.resize((size_t) n);
    return d;
}

// a window of `toks` at pos, every row's pick
std::vector<int32_t> window(model::ModelSession& s, const std::vector<int32_t>& toks, int64_t pos) {
    std::vector<int32_t> out(toks.size(), -1);
    model::DecodeRequest r;
    r.tokens = toks.data();
    r.n_tokens = (int) toks.size();
    r.pos = pos;
    r.row_tokens = out.data();
    must(s.decode_window(r), "decode_window");
    return out;
}

struct Run {
    std::vector<int32_t> text;    // the anchor's token at [0], position P
    std::vector<Drafts> drafts;
    int offered = 0, kept = 0, windows = 0;
};

// `want` tokens after `anchor` (at pos) with every draft of each block verified, or `most` of them
Run generate(model::ModelSession& s, int32_t anchor, int64_t pos, int want, int most) {
    Run g;
    g.text = {anchor};
    while ((int) g.text.size() <= want) {
        std::vector<int32_t> w = {g.text.back()};
        const int64_t p = pos + (int64_t) g.text.size() - 1;
        if (most > 0) {
            g.drafts.push_back(draft(s, w[0], p));
            const Drafts& d = g.drafts.back();
            w.insert(w.end(), d.ids.begin(), d.ids.begin() + std::min<size_t>(d.ids.size(), (size_t) most));
        }
        const std::vector<int32_t> out = window(s, w, p);
        size_t a = 0;
        while (a + 1 < w.size() && w[a + 1] == out[a]) ++a;
        g.text.insert(g.text.end(), out.begin(), out.begin() + (long) a + 1);
        g.offered += (int) w.size() - 1;
        g.kept += (int) a;
        ++g.windows;
    }
    g.text.resize((size_t) want + 1);
    return g;
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack = argc > 1 ? argv[1] : "";
    if (pack.empty())
        if (const char* env = std::getenv("BASALT_NEMOTRONH_DRAFTER_PACK")) pack = env;
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Nemotron-H pack with a drafter (argument or BASALT_NEMOTRONH_DRAFTER_PACK) or no GPU\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::nemotronh::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 8192;
    req.sessions = 2;
    req.draft = true;
    req.spec = 8;
    model::Started started;
    must(a->start(req, started), "start");
    model::ModelSession& s0 = *started.sessions[0];
    model::ModelSession& s1 = *started.sessions[1];
    {
        int n = 0;
        if (s0.draft_end(nullptr, nullptr, 0, n, {}).status == model::Status::NotImplemented) {
            std::printf("skip: the pack holds no drafter\n");
            return 77;
        }
    }

    // "The Odyssey tells how Odysseus, king of Ithaca, spends ten years sailing home ..."
    const std::vector<int32_t> start = {1784, 119734, 20209, 2606, 86146, 1415, 1374, 1044, 12566, 1307, 1362, 1411, 13039,
                                        1044, 102658, 4361, 3351, 75878, 4590, 1562, 45366, 1317, 1794, 11444, 14616};
    const int64_t P = (int64_t) start.size() - 1;
    const std::vector<int32_t> lead(start.begin(), start.end() - 1);
    const int want = 400;
    const auto begin = [&](model::ModelSession& s) {
        for (size_t i = 0; i < lead.size(); i += 8)
            window(s, {lead.begin() + (long) i, lead.begin() + (long) std::min(i + 8, lead.size())}, (int64_t) i);
    };

    // 1. the reply without drafts, then with them: the same text, whatever part of a block is verified
    begin(s0);
    const Run plain = generate(s0, start.back(), P, want, 0);
    begin(s0);
    const Run first = generate(s0, start.back(), P, want, 7);
    check(first.text == plain.text, "a reply of " + std::to_string(want) + " tokens with 7 drafts a window is the plain reply");
    const double share = first.offered ? 100.0 * first.kept / first.offered : 0.0;
    std::printf("     %d windows, %.2f tokens each, %.1f%% of the drafts kept\n", first.windows, (double) want / first.windows, share);
    check(first.kept >= first.windows / 2, "the drafts fit the text (half a draft a window at least)");
    begin(s0);
    const Run three = generate(s0, start.back(), P, want, 3);
    check(three.text == plain.text, "the same reply with 3 drafts a window");

    // 2. the same passes again, on graphs captured meanwhile, and in the other session: the same drafts
    begin(s0);
    const Run again = generate(s0, start.back(), P, want, 7);
    check(again.drafts == first.drafts, "captured passes give the drafts of the passes run as launched");
    begin(s1);
    const Run other = generate(s1, start.back(), P, want, 7);
    check(other.drafts == first.drafts, "the other session's drafts are the same");

    // 3. rows kept in a batch window
    const std::vector<int32_t>& t = plain.text;
    const auto rows = [&](int from, int n) { return std::vector<int32_t>(t.begin() + from, t.begin() + from + n); };
    begin(s0);
    window(s0, rows(0, 12), P);
    window(s0, rows(12, 5), P + 12);
    const Drafts lone = draft(s0, t[17], P + 17);
    begin(s0);
    begin(s1);
    window(s0, rows(0, 12), P);
    window(s1, rows(0, 9), P);
    {
        const std::vector<int32_t> w0 = rows(12, 5), w1 = rows(9, 11);
        std::vector<int32_t> o0(5), o1(11);
        model::DecodeRequest two[2];
        two[0].tokens = w0.data(), two[0].n_tokens = 5, two[0].pos = P + 12, two[0].row_tokens = o0.data();
        two[1].tokens = w1.data(), two[1].n_tokens = 11, two[1].pos = P + 9, two[1].row_tokens = o1.data();
        model::ModelSession* ss[2] = {&s0, &s1};
        must(s0.decode_batch(ss, two, 2), "decode_batch");
        const int32_t anchors[2] = {t[17], t[17]};
        const int64_t at[2] = {P + 17, P + 17};
        const int n[2] = {7, 7};
        const bool none_made = s0.draft_batch(ss, anchors, at, n, 2).status == model::Status::NotImplemented;
        int got = -1;
        Drafts none{std::vector<int32_t>(16), std::vector<float>(16)};
        must(s1.draft_end(none.ids.data(), none.conf.data(), 15, got, {}), "draft_end");
        check(none_made && got == 0, "a round of two conversations takes no drafts");
    }
    check(draft(s0, t[17], P + 17) == lone, "rows a batch window kept give a lone window's drafts");
    check(draft(s1, t[17], P + 17) == lone, "and the other session's, 3 rows of its window past the block's start");

    // 4. rows of a prompt chunk: the products differ a little (the chunk's activations are FP8), the drafts still fit
    const int64_t mid = P + 300;
    std::vector<int32_t> all(lead);
    all.insert(all.end(), t.begin(), t.begin() + 300);
    const auto read = [&](model::ModelSession& s, int64_t from, int64_t to) {
        model::PrefillRequest r;
        r.tokens = all.data() + from;
        r.n_tokens = (int) (to - from);
        r.pos = from;
        must(s.prefill_chunk(r), "prefill_chunk");
    };
    read(s0, 0, mid);
    const Run behind = generate(s0, t[300], mid, 90, 7);
    std::printf("     behind a prompt chunk: %.2f tokens a window\n", 90.0 / behind.windows);
    check(behind.kept >= behind.windows / 2, "drafts behind a prompt chunk fit the text");

    // 5. back to a checkpoint inside the conversation: the rings keep what lies before it; restored from outside they start again
    read(s0, 0, mid - 100);
    core::RunningState st;
    must(s0.running_state(mid - 100, true, st), "running_state");
    std::vector<std::vector<uint8_t>> bytes;
    for (const core::DeviceRegion& r : st.regions) {
        bytes.emplace_back(r.bytes);
        if (core::device_copy(bytes.back().data(), r.dev, r.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
    }
    std::vector<core::ConversationKv> cells;
    must(s0.save_cells(cells, mid - 100), "save_cells");
    read(s0, mid - 100, mid);
    const Drafts straight = draft(s0, t[300], mid);
    const auto back = [&](model::ModelSession& s, bool outside) {
        if (outside) must(s.restore_cells(cells, mid - 100), "restore_cells");
        core::RunningState to;
        must(s.running_state(mid - 100, false, to), "running_state");
        for (size_t i = 0; i < to.regions.size(); ++i)
            if (core::device_copy(to.regions[i].dev, bytes[i].data(), bytes[i].size(), cudaMemcpyHostToDevice) != cudaSuccess) std::exit(1);
        must(s.running_restored(mid - 100, nullptr), "running_restored");
        read(s, mid - 100, mid);
    };
    back(s0, false);
    check(draft(s0, t[300], mid) == straight, "back at a checkpoint of the same conversation: the same drafts");
    back(s1, true);
    const Run restored = generate(s1, t[300], mid, 90, 7);
    std::printf("     restored from outside, 100 rows read since: %.2f tokens a window\n", 90.0 / restored.windows);
    check(restored.text == behind.text && restored.kept > 0, "restored from outside: the same text, and drafts again");

    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
