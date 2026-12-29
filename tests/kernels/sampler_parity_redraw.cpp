// tests/kernels/sampler_parity_redraw.cpp - a token drawn again because a grammar or the script filter refused the first.
//
// Whatever was refused, the row's token must come out with the odds the allowed tokens have among themselves. That holds only
// if the second draw does not know the number of the first: with the row's own number a refused favourite, which owns the
// low numbers, always hands over to the next favourite (0.80 for 0.60 below). Every path a pick can take is asked.
#include "sampler_parity.hpp"

#include "basalt/kernels/sampler_compact.hpp"

namespace sampler_parity_test {
namespace {

using basalt::kernels::SamplerParams;

constexpr int kDraws = 50000;
constexpr double kBound = 0.01;   // four standard deviations of a share over kDraws, and the numbers are fixed: it never moves

struct Path {
    const char* name;
    int split;      // sample_tokens_split's, or -1 the compact sampler
    int rows, vocab, top_k;
    float min_p;
};
constexpr Path kPaths[] = {
    {"two launches", 0, 256, 300, 20, 0.0f},      {"warp rounds", 1, 256, 300, 20, 0.0f},
    {"sorted lists", 2, 256, 300, 20, 0.0f},      {"list of 50", 2, 256, 300, 50, 0.0f},
    {"one block", 2, 512, 300, 20, 0.0f},         {"wide, whole vocabulary", 3, 64, 300, 0, 0.0f},
    {"wide, top_k 100", 3, 64, 300, 100, 0.0f},   {"compact, top_k 40", -1, 32, 262144, 40, 0.0f},
    {"compact, min_p", -1, 32, 262144, 0, 0.001f},
};

struct Case {
    const char* name;
    std::vector<double> p;              // tokens 0 .. n, the likeliest first
    std::vector<int> filter, grammar;   // the tokens the script filter refuses, and the grammar after it
};

struct Rows {
    Path path;
    std::vector<int> out;
    float *logits = nullptr, *bias = nullptr;
    uint32_t* mask = nullptr;
    int* d_out = nullptr;
    void* scratch = nullptr;
    size_t scratch_bytes = 0;

    Rows(const Path& at, const std::vector<double>& p) : path(at), out((size_t) at.rows) {
        // (the other tokens never come; no two alike, or the compact sampler would leave their ties to the wide one)
        std::vector<float> l((size_t) at.rows * at.vocab);
        for (size_t t = 0; t < (size_t) at.rows; ++t)
            for (size_t v = 0; v < (size_t) at.vocab; ++v)
                l[t * at.vocab + v] = v < p.size() ? (float) std::log(p[v]) : -30.0f - (float) ((uint32_t) v * 2654435761u) * 1e-9f;
        check(cudaMalloc(&logits, l.size() * sizeof(float)), "redraw logits");
        check(cudaMemcpy(logits, l.data(), l.size() * sizeof(float), cudaMemcpyHostToDevice), "redraw logits upload");
        check(cudaMalloc(&bias, (size_t) at.vocab * sizeof(float)), "redraw bias");
        check(cudaMalloc(&mask, (size_t) (at.vocab + 31) / 32 * sizeof(uint32_t)), "redraw mask");
        check(cudaMalloc(&d_out, out.size() * sizeof(int)), "redraw out");
        scratch_bytes = (size_t) at.rows * 3072 * sizeof(float);
        if (at.split < 0) check(cudaMalloc(&scratch, scratch_bytes), "redraw scratch");
    }
    Rows(const Rows&) = delete;
    Rows& operator=(const Rows&) = delete;
    ~Rows() {
        cudaFree(logits);
        cudaFree(bias);
        cudaFree(mask);
        cudaFree(d_out);
        if (scratch) cudaFree(scratch);
    }

    void refuse(const std::vector<int>& ids) {
        std::vector<uint32_t> m((size_t) (path.vocab + 31) / 32, ~0u);
        std::vector<float> b((size_t) path.vocab, 0.0f);
        for (const int v : ids) {
            m[(size_t) v / 32] &= ~(1u << (v & 31));
            b[(size_t) v] = -std::numeric_limits<float>::infinity();
        }
        check(cudaMemcpy(mask, m.data(), m.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "redraw mask upload");
        check(cudaMemcpy(bias, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice), "redraw bias upload");
    }

    // every row's token at draws counter .. counter + rows, drawn for the `redraw`-th time again
    bool draw(uint64_t counter, int redraw, bool refusing) {
        SamplerParams p;
        p.top_k = path.top_k;
        p.top_p = 1.0f;
        p.min_p = path.min_p;
        p.seed = 4242;
        p.counter = counter;
        p.redraw = redraw;
        if (path.split < 0) {   // (this sampler takes a ban as a bias, not as a mask)
            p.logit_bias = refusing ? bias : nullptr;
            if (!basalt::kernels::try_sample_compact(logits, path.rows, path.vocab, p, d_out, scratch, scratch_bytes, nullptr))
                return false;
        } else {
            p.allow_mask = refusing ? mask : nullptr;
            basalt::kernels::sample_tokens_split(path.split, logits, path.rows, path.vocab, nullptr, 0, p, d_out, nullptr, 0,
                                                 nullptr, nullptr);
        }
        check(cudaMemcpy(out.data(), d_out, out.size() * sizeof(int), cudaMemcpyDeviceToHost), "redraw out read");
        return true;
    }
};

// The shares the tokens come out with; `own` false: every redraw with the row's first number, as before.
std::vector<double> shares(Rows& r, const Case& c, bool own) {
    std::vector<int> all = c.filter;
    all.insert(all.end(), c.grammar.begin(), c.grammar.end());
    bool ran = true;
    const auto draws = [&](int redraw, const std::vector<int>& refused) {
        std::vector<int> got;
        if (!refused.empty()) r.refuse(refused);
        for (int at = 0; at < kDraws && ran; at += r.path.rows) {
            ran = r.draw((uint64_t) at, own ? redraw : 0, !refused.empty());
            got.insert(got.end(), r.out.begin(), r.out.end());
        }
        return got;
    };
    const std::vector<int> first = draws(0, {}), filtered = c.filter.empty() ? first : draws(1, c.filter);
    const std::vector<int> masked = draws(1, all), masked_after = c.filter.empty() ? masked : draws(2, all);
    if (!ran) return {};
    const auto in = [](const std::vector<int>& set, int v) { return std::find(set.begin(), set.end(), v) != set.end(); };
    std::vector<double> n(c.p.size() + 1, 0.0);
    for (size_t i = 0; i < first.size(); ++i) {   // the script filter looks first, then the grammar, as a window's rows are checked
        const bool again = in(c.filter, first[i]);
        int v = again ? filtered[i] : first[i];
        if (in(c.grammar, v)) v = again ? masked_after[i] : masked[i];
        n[v >= 0 && (size_t) v < c.p.size() ? (size_t) v : c.p.size()] += 1.0 / (double) first.size();
    }
    return n;
}

// A row judged on a draft given by value (SamplerParams::refused_draft) picks what it picks with that draft in the array.
int by_value() {
    int bad = 0;
    constexpr int rows = 11, vocab = 300, Q = 4;   // (more rows than the wide path takes in one pass)
    const Path at{"", 0, rows, vocab, 0, 0.0f};
    Rows r(at, {0.4, 0.3, 0.2, 0.1});
    std::vector<int> ids, drafts((size_t) rows), broken((size_t) rows);
    std::vector<float> q;
    for (int t = 0; t < rows; ++t) {
        for (const int v : {0, 1, 2, 3}) ids.push_back(v);
        for (const float v : {0.1f, 0.3f, 0.5f, 0.1f}) q.push_back(v);
        drafts[(size_t) t] = t % 2 == 0 ? 2 : 1;   // (each less likely than the drafter thinks, or as likely)
    }
    int *d_ids = nullptr, *d_drafts = nullptr;
    float* d_q = nullptr;
    check(cudaMalloc(&d_ids, ids.size() * sizeof(int)), "ids");
    check(cudaMalloc(&d_drafts, drafts.size() * sizeof(int)), "drafts");
    check(cudaMalloc(&d_q, q.size() * sizeof(float)), "q");
    check(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice), "ids upload");
    check(cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "q upload");
    for (const int n_drawn : {1, rows}) for (const int split : {0, 1, 2, 3}) {
        broken = drafts;
        broken[(size_t) n_drawn - 1] = 299;
        int differ = 0, changed = 0;
        for (int c = 0; c < 200; ++c) {
            SamplerParams p;
            p.top_k = split == 3 ? 0 : 20;
            p.top_p = 1.0f;
            p.seed = 7;
            p.counter = (uint64_t) c * rows;
            p.q_ids = d_ids;
            p.q_p = d_q;
            p.q_n = Q;
            p.drafts = d_drafts;
            p.n_drawn = n_drawn;
            std::vector<int> got[3];
            for (int k = 0; k < 3; ++k) {   // the array whole; its last entry wrong but given by value; its last entry wrong
                const std::vector<int>& d = k == 0 ? drafts : broken;
                check(cudaMemcpy(d_drafts, d.data(), d.size() * sizeof(int), cudaMemcpyHostToDevice), "drafts upload");
                p.refused_draft = k == 1 ? drafts[(size_t) n_drawn - 1] : -1;
                basalt::kernels::sample_tokens_split(split, r.logits, rows, vocab, nullptr, 0, p, r.d_out, nullptr, 0, nullptr, nullptr);
                check(cudaMemcpy(r.out.data(), r.d_out, r.out.size() * sizeof(int), cudaMemcpyDeviceToHost), "out read");
                got[k] = r.out;
            }
            differ += got[0] != got[1];
            changed += got[0] != got[2];
        }
        const bool ok = differ == 0 && changed > 0;
        std::printf("  a draft by value, split %d, %2d rows judged: %d of 200 windows differ (%d without it)%s\n", split, n_drawn,
                    differ, changed, ok ? "" : "  *** WRONG ***");
        bad += !ok;
    }
    cudaFree(d_ids);
    cudaFree(d_drafts);
    cudaFree(d_q);
    return bad;
}

}  // namespace

int redraw_parity() {
    int bad = 0;
    const Case cases[] = {
        {"a refused favourite", {0.50, 0.30, 0.20}, {}, {0}},
        {"an unlikely refused token", {0.60, 0.28, 0.07, 0.05}, {}, {3}},
        {"filtered, then refused", {0.40, 0.30, 0.18, 0.12}, {0}, {1}},
    };
    for (const Path& at : kPaths) for (const Case& c : cases) {
        std::vector<double> want = c.p;
        want.push_back(0.0);
        double left = 0.0;
        for (const auto* const refused : {&c.filter, &c.grammar})
            for (const int v : *refused) want[(size_t) v] = 0.0;
        for (const double x : want) left += x;
        for (double& x : want) x /= left;
        Rows r(at, c.p);
        const std::vector<double> now = shares(r, c, true), before = shares(r, c, false);
        if (now.empty() || before.empty()) {
            std::printf("  %-24s %-26s *** did not run ***\n", at.name, c.name);
            ++bad;
            continue;
        }
        double off = 0.0, was = 0.0;
        for (size_t v = 0; v < want.size(); ++v) {
            off = std::max(off, std::fabs(now[v] - want[v]));
            was = std::max(was, std::fabs(before[v] - want[v]));
        }
        const bool ok = off < kBound && was > 4 * kBound;   // the second half: the case can see the fault
        std::printf("  %-24s %-26s off by %.4f at most (%.4f with the row's first number)%s\n", at.name, c.name, off, was,
                    ok ? "" : "  *** WRONG ***");
        bad += !ok;
    }
    return bad + by_value();
}

}  // namespace sampler_parity_test
