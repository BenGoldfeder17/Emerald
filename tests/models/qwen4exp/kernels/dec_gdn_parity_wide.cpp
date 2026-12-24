#include "dec_gdn_parity.hpp"

namespace dec_gdn_parity_test {

// ---- windows past Flash-Next's (up to kDecMaxT rows: a dense decode window): every row bitwise the same at any width (the
// narrow and wide instantiations), the rows against the CPU, a wide commit equal to two narrow ones, a segment of kDecMaxT
bool parity_wide(cudaStream_t s, bool timing) {
    std::mt19937 rng(131);
    const size_t SF = (size_t) S * HV * S + (size_t) C * 3;
    constexpr int W = kDecMaxT;
    constexpr int StorageW = 32;
    Layer L = make_layer(14, 23, 14, rng);
    const std::vector<float> st0 = down(L.state, SF), cw = down(L.conv_w, (size_t) C * 4), gam = down(L.gamma, S);
    const std::vector<float> qkv = randn((size_t) StorageW * C, 1.f, rng), z = randn((size_t) StorageW * ZV, 1.f, rng), x = randn((size_t) StorageW * N, 1.f, rng);
    float *d_qkv = upload(qkv), *d_z = upload(z), *d_x = upload(x);
    auto fbuf = [&](size_t n) { float* p; CK(cudaMalloc(&p, n * 4 + 64)); CK(cudaMemset(p, 0xff, n * 4)); return p; };
    float *h = fbuf((size_t) StorageW * C), *g = fbuf((size_t) StorageW * HV), *b = fbuf((size_t) StorageW * HV), *y = fbuf((size_t) StorageW * ZV);
    float *h1 = fbuf((size_t) StorageW * C), *g1 = fbuf((size_t) StorageW * HV), *b1 = fbuf((size_t) StorageW * HV), *y1 = fbuf((size_t) StorageW * ZV);
    void* yq;
    CK(cudaMalloc(&yq, (size_t) 2 * StorageW * (ZV / 32) * 36 + 64));
    CK(cudaDeviceSynchronize());
    int32_t* tree_parent = nullptr;
    bool tree_split = false;
    unsigned long long* stamps = nullptr;
    int embed_width = N;
    const uint16_t *wa = L.wa, *wb = L.wb;
    float* rec_x = d_x;
    auto rec = [&](float* state, int row0, int T, float* hh, float* gg, float* bb, float* yy) {
        DecRecArgs a;
        a.state = state; a.qkv = d_qkv + (size_t) row0 * C; a.conv_w = L.conv_w; a.x = rec_x + (size_t) row0 * embed_width; a.w_alpha = wa;
        a.w_beta = wb; a.dt = L.dt; a.ssm_a = L.ssm_a; a.z = d_z + (size_t) row0 * ZV; a.gamma = L.gamma;
        a.h = hh + (size_t) row0 * C; a.gate = gg + (size_t) row0 * HV; a.beta = bb + (size_t) row0 * HV;
        a.y = yy + (size_t) row0 * ZV; a.yq = yq; a.C = C; a.n_embd = embed_width; a.h_k = HK; a.h_v = HV; a.eps = EPS;
        a.tree_parent = tree_parent;
        a.stamps = stamps;
        if (tree_split) {
            a.o = a.y;
            dec_gdn_rec_split(a, T, s);
            dec_gdn_rec_norm(a, T, s);
        } else {
            dec_gdn_rec(a, T, s);
        }
    };
    bool ok = true;
    long long d = 0;
    double ma = 0;
    rec(L.state, 0, W, h, g, b, y);
    for (int T = 1; T < W; ++T) {
        rec(L.state, 0, T, h1, g1, b1, y1);
        CK(cudaStreamSynchronize(s));
        d += cmp_f("wide h", h, h1, (size_t) T * C, ma) + cmp_f("wide gate", g, g1, (size_t) T * HV, ma) +
             cmp_f("wide beta", b, b1, (size_t) T * HV, ma) + cmp_f("wide y", y, y1, (size_t) T * ZV, ma);
    }
    const CpuSeg c = cpu_seg(st0, qkv, z, cw, gam, down(g, (size_t) W * HV), down(b, (size_t) W * HV), W);
    const std::vector<float> hw = down(h, (size_t) W * C), yw = down(y, (size_t) W * ZV);
    const double ec = max_err(hw.data(), c.h.data(), c.h.size()), ey = max_err(yw.data(), c.y.data(), c.y.size());
    // A chain-shaped tree must reproduce sequential recurrence for every prefix.
    std::vector<int32_t> parents(W);
    for (int t = 0; t < W; ++t) parents[t] = t - 1;
    tree_parent = upload(parents);
    for (int T = 2; T <= W; ++T) {
        rec(L.state, 0, T, h1, g1, b1, y1);
        CK(cudaStreamSynchronize(s));
        const auto yt = down(y1, (size_t) T * ZV);
        const double error = max_err(yt.data(), c.y.data(), yt.size());
        std::printf("tree chain T=%d CPU max relative error %.9g\n", T, error);
        ok = ok && std::isfinite(error) && error < 1e-3;
    }
    for (int t = 1; t < W; ++t) parents[t] = (t - 1) / 2;
    CK(cudaMemcpy(tree_parent, parents.data(), parents.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    rec(L.state, 0, W, h1, g1, b1, y1);
    CK(cudaStreamSynchronize(s));
    const auto tree_y = down(y1, (size_t) W * ZV);
    const auto tree_g = down(g1, (size_t) W * HV), tree_b = down(b1, (size_t) W * HV);
    double branch_error = 0;
    for (int t = 0; t < W; ++t) {
        std::vector<int> path;
        for (int u = t; u >= 0; u = parents[u]) path.push_back(u);
        std::reverse(path.begin(), path.end());
        std::vector<float> pq, pz, pg, pb;
        for (int u : path) {
            pq.insert(pq.end(), qkv.begin() + (size_t) u * C, qkv.begin() + (size_t) (u + 1) * C);
            pz.insert(pz.end(), z.begin() + (size_t) u * ZV, z.begin() + (size_t) (u + 1) * ZV);
            pg.insert(pg.end(), tree_g.begin() + (size_t) u * HV, tree_g.begin() + (size_t) (u + 1) * HV);
            pb.insert(pb.end(), tree_b.begin() + (size_t) u * HV, tree_b.begin() + (size_t) (u + 1) * HV);
        }
        const auto ref = cpu_seg(st0, pq, pz, cw, gam, pg, pb, (int) path.size());
        branch_error = std::max(branch_error, max_err(tree_y.data() + (size_t) t * ZV,
                                                     ref.y.data() + (path.size() - 1) * ZV, ZV));
    }
    std::printf("tree branches CPU max relative error %.9g\n", branch_error);
    ok = ok && std::isfinite(branch_error) && branch_error < 1e-3;
    // Zero-padding the gate projections preserves the inputs while exercising the dense model's wider kernel.
    constexpr int DenseH = 5120;
    std::vector<uint16_t> wide_wa((size_t) HV * DenseH), wide_wb(wide_wa.size());
    const auto old_wa = down(L.wa, (size_t) HV * N), old_wb = down(L.wb, (size_t) HV * N);
    for (int row = 0; row < HV; ++row) {
        std::copy_n(old_wa.data() + (size_t) row * N, N, wide_wa.data() + (size_t) row * DenseH);
        std::copy_n(old_wb.data() + (size_t) row * N, N, wide_wb.data() + (size_t) row * DenseH);
    }
    std::vector<float> wide_x((size_t) StorageW * DenseH);
    for (int row = 0; row < StorageW; ++row)
        std::copy_n(x.data() + (size_t) row * N, N, wide_x.data() + (size_t) row * DenseH);
    auto *d_wa = upload(wide_wa), *d_wb = upload(wide_wb);
    float* d_wide_x = upload(wide_x);
    wa = d_wa; wb = d_wb; rec_x = d_wide_x; embed_width = DenseH;
    rec(L.state, 0, W, h1, g1, b1, y1);
    CK(cudaStreamSynchronize(s));
    const auto dense_y = down(y1, (size_t) W * ZV);
    const double dense_error = max_err(dense_y.data(), tree_y.data(), tree_y.size());
    std::printf("tree dense geometry versus narrow max relative error %.9g\n", dense_error);
    ok = ok && std::isfinite(dense_error) && dense_error < 1e-5;
    // A timestamped call uses one head per cluster. Compare the dense output at
    // every width against its prefix in that reference, both straight and branching.
    unsigned long long* trace = nullptr;
    CK(cudaMalloc(&trace, 4 * HV * 10 * sizeof(*trace)));
    int32_t* const branches = tree_parent;
    for (bool tree : {false, true}) {
        tree_parent = tree ? branches : nullptr;
        stamps = trace;
        rec(L.state, 0, W, h1, g1, b1, y1);
        stamps = nullptr;
        CK(cudaStreamSynchronize(s));
        const auto bytes = [&](const void* src, size_t n) { return down(static_cast<const uint8_t*>(src), n); };
        const auto out = bytes(y1, W * ZV * sizeof(float)), packed = bytes(yq, W * (ZV / 32) * 36);
        for (int T = 1; T <= W; ++T) {
            CK(cudaMemsetAsync(y1, 0xff, T * ZV * sizeof(float), s));
            CK(cudaMemsetAsync(yq, 0xff, T * (ZV / 32) * 36, s));
            rec(L.state, 0, T, h1, g1, b1, y1);
            CK(cudaStreamSynchronize(s));
            const auto prefix = bytes(y1, T * ZV * sizeof(float)), q = bytes(yq, T * (ZV / 32) * 36);
            if (!std::equal(prefix.begin(), prefix.end(), out.begin()) || !std::equal(q.begin(), q.end(), packed.begin())) {
                std::printf("dense prefix T=%d tree=%d differs\n", T, (int) tree);
                ok = false;
            }
        }
    }
    tree_parent = branches;
    CK(cudaFree(trace));
    // the split kernels hold kSegMaxT rows: the split run is at SplitW rows against the cluster run's first SplitW
    constexpr int SplitW = W < basalt::kernels::kSegMaxT ? W : basalt::kernels::kSegMaxT;
    tree_split = true;
    rec(L.state, 0, SplitW, h1, g1, b1, y1);
    CK(cudaStreamSynchronize(s));
    const auto split_y = down(y1, (size_t) SplitW * ZV);
    const double split_error = max_err(split_y.data(), dense_y.data(), split_y.size());
    std::printf("tree split versus cluster max relative error %.9g\n", split_error);
    ok = ok && std::isfinite(split_error) && split_error < 1e-5;
    if (timing) {
        cudaEvent_t begin, end;
        CK(cudaEventCreate(&begin)); CK(cudaEventCreate(&end));
        for (bool chain : {false, true}) {
            for (int t = 1; t < W; ++t) parents[t] = chain ? t - 1 : (t - 1) / 2;
            CK(cudaMemcpy(tree_parent, parents.data(), parents.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaStreamSynchronize(s));
            for (int split = 0; split < 2; ++split) {
                tree_split = split != 0;
                const int tw = tree_split ? SplitW : W;
                cudaGraph_t graph;
                cudaGraphExec_t exec;
                CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                rec(L.state, 0, tw, h1, g1, b1, y1);
                CK(cudaStreamEndCapture(s, &graph));
                CK(cudaGraphInstantiate(&exec, graph, 0));
                for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(exec, s));
                CK(cudaEventRecord(begin, s));
                for (int i = 0; i < 100; ++i) CK(cudaGraphLaunch(exec, s));
                CK(cudaEventRecord(end, s));
                CK(cudaEventSynchronize(end));
                float ms;
                CK(cudaEventElapsedTime(&ms, begin, end));
                const double bytes = SF * 4.0 + HV * DenseH * 4.0 + W * (DenseH + C + ZV * 2 + C + HV * 2) * 4.0;
                std::printf("tree T=%d H=%d %s %s cache-warm %.2f us, %.1f effective GB/s\n", tw, DenseH,
                            chain ? "chain" : "binary", split ? "split+norm" : "cluster", ms * 10.0, bytes / (ms * 10.0) / 1e3);
                CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(graph));
            }
        }
        CK(cudaEventDestroy(begin)); CK(cudaEventDestroy(end));
    }
    tree_split = false;
    CK(cudaFree(tree_parent));
    parents.resize(StorageW);
    parents[0] = -1;
    for (int t = 1; t < StorageW; ++t) parents[t] = (t - 1) / 2;
    tree_parent = upload(parents);
    rec(L.state, 0, StorageW, h1, g1, b1, y1);
    CK(cudaStreamSynchronize(s));
    const auto full_y = down(y1, (size_t) StorageW * ZV);
    const auto full_g = down(g1, (size_t) StorageW * HV), full_b = down(b1, (size_t) StorageW * HV);
    double full_error = 0;
    for (int t = 0; t < StorageW; ++t) {
        std::vector<int> path;
        for (int u = t; u >= 0; u = parents[u]) path.push_back(u);
        std::reverse(path.begin(), path.end());
        std::vector<float> pq, pz, pg, pb;
        for (int u : path) {
            pq.insert(pq.end(), qkv.begin() + (size_t) u * C, qkv.begin() + (size_t) (u + 1) * C);
            pz.insert(pz.end(), z.begin() + (size_t) u * ZV, z.begin() + (size_t) (u + 1) * ZV);
            pg.insert(pg.end(), full_g.begin() + (size_t) u * HV, full_g.begin() + (size_t) (u + 1) * HV);
            pb.insert(pb.end(), full_b.begin() + (size_t) u * HV, full_b.begin() + (size_t) (u + 1) * HV);
        }
        const auto ref = cpu_seg(st0, pq, pz, cw, gam, pg, pb, (int) path.size());
        full_error = std::max(full_error, max_err(full_y.data() + (size_t) t * ZV,
                                               ref.y.data() + (path.size() - 1) * ZV, ZV));
    }
    std::printf("tree 32 dense geometry CPU max relative error %.9g\n", full_error);
    ok = ok && std::isfinite(full_error) && full_error < 1e-3;
    wa = L.wa; wb = L.wb; rec_x = d_x; embed_width = N;
    CK(cudaFree(d_wa)); CK(cudaFree(d_wb)); CK(cudaFree(d_wide_x));
    CK(cudaFree(tree_parent));
    tree_parent = nullptr;
    // N = 2048 (Qwen4-35B-A3B): rec_tree32_kernel<8> across the 16/17 boundary, and its microbench line
    {
        constexpr int A3bH = 2048;
        std::mt19937 rng_a(23);
        std::vector<uint16_t> wa3((size_t) HV * A3bH), wb3(wa3.size());
        for (auto& v : wa3) v = (uint16_t) (rng_a() & 0x3c00u);   // bf16 magnitudes, as make_layer's
        for (auto& v : wb3) v = (uint16_t) (rng_a() & 0x3c00u);
        std::vector<float> x3((size_t) StorageW * A3bH);
        for (auto& v : x3) v = ((float) (rng_a() & 0xffffu) / 65535.f - 0.5f) * 2.f;
        auto *d_wa3 = upload(wa3), *d_wb3 = upload(wb3);
        float* d_x3 = upload(x3);
        float *h3 = fbuf((size_t) StorageW * C), *g3 = fbuf((size_t) StorageW * HV), *b3 = fbuf((size_t) StorageW * HV),
              *y3 = fbuf((size_t) StorageW * ZV);
        const uint16_t* const wa0 = wa, * const wb0 = wb;
        float* const rx0 = rec_x;
        const int ew0 = embed_width;
        wa = d_wa3; wb = d_wb3; rec_x = d_x3; embed_width = A3bH;
        rec(L.state, 0, W, h3, g3, b3, y3);
        CK(cudaStreamSynchronize(s));
        for (int T = 1; T < W; ++T) {
            rec(L.state, 0, T, h1, g1, b1, y1);
            CK(cudaStreamSynchronize(s));
            d += cmp_f("a3b h", h3, h1, (size_t) T * C, ma) + cmp_f("a3b gate", g3, g1, (size_t) T * HV, ma) +
                 cmp_f("a3b beta", b3, b1, (size_t) T * HV, ma) + cmp_f("a3b y", y3, y1, (size_t) T * ZV, ma);
        }
        if (timing) {
            cudaEvent_t begin, end;
            CK(cudaEventCreate(&begin)); CK(cudaEventCreate(&end));
            for (int width : {A3bH, ew0}) {   // the A3B width and the narrow (2560) one
                wa = width == A3bH ? d_wa3 : wa0;
                wb = width == A3bH ? d_wb3 : wb0;
                rec_x = width == A3bH ? d_x3 : rx0;
                embed_width = width;
                for (int T : {8, 16, 17, W}) {
                    cudaGraph_t graph;
                    cudaGraphExec_t exec;
                    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                    rec(L.state, 0, T, h1, g1, b1, y1);
                    CK(cudaStreamEndCapture(s, &graph));
                    CK(cudaGraphInstantiate(&exec, graph, 0));
                    for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(exec, s));
                    CK(cudaEventRecord(begin, s));
                    for (int i = 0; i < 100; ++i) CK(cudaGraphLaunch(exec, s));
                    CK(cudaEventRecord(end, s));
                    CK(cudaEventSynchronize(end));
                    float ms;
                    CK(cudaEventElapsedTime(&ms, begin, end));
                    const double bytes = SF * 4.0 + HV * width * 4.0 + T * (width + C + ZV * 2 + C + HV * 2) * 4.0;
                    std::printf("tree T=%d H=%d cluster cache-warm %.2f us, %.1f effective GB/s\n", T, width, ms * 10.0,
                                bytes / (ms * 10.0) / 1e3);
                    CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(graph));
                }
            }
            wa = d_wa3; wb = d_wb3; rec_x = d_x3; embed_width = A3bH;
            CK(cudaEventDestroy(begin)); CK(cudaEventDestroy(end));
        }
        wa = wa0; wb = wb0; rec_x = rx0; embed_width = ew0;
        for (void* p : {(void*) d_wa3, (void*) d_wb3, (void*) d_x3, (void*) h3, (void*) g3, (void*) b3, (void*) y3})
            CK(cudaFree(p));
    }
    // The chunked kernel (a linear window past kSegMaxT rows, up to kRecChunkRows): at every width its rows are the
    // register kernels' bits, the q8_1 rows included; a window of kRecChunkRows rows is the 32-row window and then 32
    // rows from the state that one leaves, and the state it leaves itself is that second window's
    {
        constexpr int A3bH = 2048, CW = basalt::kernels::kRecChunkRows, RW = basalt::kernels::kRecBlockRows;
        static_assert(CW == 2 * RW, "the test splits the widest chunked window into two register windows");
        std::mt19937 rng_c(57);
        std::vector<uint16_t> wac((size_t) HV * A3bH), wbc(wac.size());
        std::normal_distribution<float> nd(0.f, 0.03f);
        for (auto& v : wac) v = bf16(nd(rng_c));
        for (auto& v : wbc) v = bf16(nd(rng_c));
        const std::vector<float> qkv_c = randn((size_t) CW * C, 1.f, rng_c), z_c = randn((size_t) CW * ZV, 1.f, rng_c),
                                 x_c = randn((size_t) CW * A3bH, 1.f, rng_c);
        auto *d_wac = upload(wac), *d_wbc = upload(wbc);
        float *d_qc = upload(qkv_c), *d_zc = upload(z_c), *d_xc = upload(x_c);
        const size_t q8_row = (size_t) (ZV / 32) * 36;
        auto qbuf = [&] { void* p; CK(cudaMalloc(&p, CW * q8_row + 64)); CK(cudaMemset(p, 0xee, CW * q8_row)); return p; };
        struct Out { float *h, *g, *b, *y; void* yq; float* st; };
        auto obuf = [&] {
            return Out{fbuf((size_t) CW * C), fbuf((size_t) CW * HV), fbuf((size_t) CW * HV), fbuf((size_t) CW * ZV), qbuf(), fbuf(SF)};
        };
        Out R = obuf(), A = obuf(), B = obuf();
        auto recc = [&](const float* state, int row0, int T, const Out& o, bool keep_state) {
            DecRecArgs a;
            a.state = state; a.qkv = d_qc + (size_t) row0 * C; a.conv_w = L.conv_w; a.x = d_xc + (size_t) row0 * A3bH;
            a.w_alpha = d_wac; a.w_beta = d_wbc; a.dt = L.dt; a.ssm_a = L.ssm_a; a.z = d_zc + (size_t) row0 * ZV;
            a.gamma = L.gamma; a.h = o.h + (size_t) row0 * C; a.gate = o.g + (size_t) row0 * HV;
            a.beta = o.b + (size_t) row0 * HV; a.y = o.y + (size_t) row0 * ZV;
            a.yq = (char*) o.yq + (size_t) row0 * q8_row; a.C = C; a.n_embd = A3bH; a.h_k = HK; a.h_v = HV; a.eps = EPS;
            a.state_out = keep_state ? o.st : nullptr;
            dec_gdn_rec(a, T, s);
        };
        auto same = [&](const char* what, const Out& p, const Out& q, int row0, int T) {
            const size_t r0 = (size_t) row0;
            return cmp_f(what, p.h + r0 * C, q.h + r0 * C, (size_t) T * C, ma) +
                   cmp_f(what, p.g + r0 * HV, q.g + r0 * HV, (size_t) T * HV, ma) +
                   cmp_f(what, p.b + r0 * HV, q.b + r0 * HV, (size_t) T * HV, ma) +
                   cmp_f(what, p.y + r0 * ZV, q.y + r0 * ZV, (size_t) T * ZV, ma) +
                   cmp_b(what, (char*) p.yq + r0 * q8_row, (char*) q.yq + r0 * q8_row, (size_t) T * q8_row);
        };
        long long dc = 0;
        // the register kernels' rows: 32 from the layer's state (keeping the state after them), then 32 from that state
        dec_gdn_rec_chunk_from(CW + 1);
        recc(L.state, 0, RW, R, true);
        CK(cudaStreamSynchronize(s));
        const std::vector<float> st32 = down(R.st, SF);
        float* d_st32 = upload(st32);
        recc(d_st32, RW, RW, R, true);   // rows 32..63 of the inputs, written to rows 32..63 of R; R.st = the state after 64
        CK(cudaStreamSynchronize(s));
        // chunked at every width against them
        dec_gdn_rec_chunk_from(2);
        for (int T = 2; T <= CW; ++T) {
            recc(L.state, 0, T, A, false);
            CK(cudaStreamSynchronize(s));
            const long long dt = same("chunked rows", R, A, 0, T);
            if (dt != 0) std::printf("    chunked window of %d rows: %lld values differ\n", T, dt);
            dc += dt;
        }
        // the state a chunked window leaves, at a width with a partial last chunk and at the widest
        recc(L.state, 0, RW, B, true);
        CK(cudaStreamSynchronize(s));
        {
            const std::vector<float> got = down(B.st, SF);
            long long ds = 0;
            for (size_t i = 0; i < SF; ++i) ds += std::memcmp(&got[i], &st32[i], 4) != 0;
            if (ds != 0) std::printf("    chunked state after %d rows: %lld values differ\n", RW, ds);
            dc += ds;
        }
        recc(L.state, 0, CW, B, true);
        CK(cudaStreamSynchronize(s));
        dc += cmp_f("chunked state after the widest window", R.st, B.st, SF, ma);
        for (int T : {3, 13, 27}) {   // a short window's state against the register kernel's
            dec_gdn_rec_chunk_from(CW + 1);
            recc(L.state, 0, T, A, true);
            dec_gdn_rec_chunk_from(2);
            recc(L.state, 0, T, B, true);
            CK(cudaStreamSynchronize(s));
            dc += cmp_f("chunked state of a short window", A.st, B.st, SF, ma);
        }
        std::printf("chunked recurrence (2..%d rows): %s\n", CW, dc == 0 ? "bitwise the register kernels' rows and state" : "DIFF");
        d += dc;
        if (timing) {
            cudaEvent_t begin, end;
            CK(cudaEventCreate(&begin)); CK(cudaEventCreate(&end));
            for (int from : {CW + 1, basalt::kernels::kSegMaxT + 1, 9}) {
                dec_gdn_rec_chunk_from(from);
                for (int T : {8, 9, 12, 16, 17, 24, 32, 48, 64}) {
                    if (T > RW && from > CW) continue;   // the register kernels hold 32 rows
                    cudaGraph_t graph;
                    cudaGraphExec_t exec;
                    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                    recc(L.state, 0, T, A, false);
                    CK(cudaStreamEndCapture(s, &graph));
                    CK(cudaGraphInstantiate(&exec, graph, 0));
                    for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(exec, s));
                    CK(cudaEventRecord(begin, s));
                    for (int i = 0; i < 100; ++i) CK(cudaGraphLaunch(exec, s));
                    CK(cudaEventRecord(end, s));
                    CK(cudaEventSynchronize(end));
                    float ms;
                    CK(cudaEventElapsedTime(&ms, begin, end));
                    std::printf("rec H=%d heads=%d T=%d %s cache-warm %.2f us\n", A3bH, HV, T,
                                T >= from ? "chunked" : "registers", ms * 10.0);
                    CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(graph));
                }
            }
            CK(cudaEventDestroy(begin)); CK(cudaEventDestroy(end));
        }
        dec_gdn_rec_chunk_from(basalt::kernels::kSegMaxT + 1);
        for (const Out& o : {R, A, B})
            for (void* p : {(void*) o.h, (void*) o.g, (void*) o.b, (void*) o.y, o.yq, (void*) o.st}) CK(cudaFree(p));
        for (void* p : {(void*) d_wac, (void*) d_wbc, (void*) d_qc, (void*) d_zc, (void*) d_xc, (void*) d_st32}) CK(cudaFree(p));
    }
    // a segment of SegW rows beside one of 5, against each alone (rec_seg_kernel holds kSegMaxT rows)
    {
        constexpr int SegW = W < basalt::kernels::kSegMaxT ? W : basalt::kernels::kSegMaxT;
        float* s2 = upload(st0);
        std::vector<SegRow> rows(SegW + 5);
        for (int j = 0; j < SegW; ++j) rows[j] = SegRow{L.state, 0, j, SegW, SegW, 0, 100 + j, nullptr};
        for (int j = 0; j < 5; ++j) rows[SegW + j] = SegRow{s2, SegW, j, 5, 5, 1, 100 + j, nullptr};
        SegRow* d_rows = upload(rows);
        float *hs = fbuf((size_t) (SegW + 5) * C), *gs = fbuf((size_t) (SegW + 5) * HV), *bs = fbuf((size_t) (SegW + 5) * HV),
              *ys = fbuf((size_t) (SegW + 5) * ZV), *qkv2 = nullptr, *z2 = nullptr, *x2 = nullptr;
        // the 5-row segment reads rows SegW.. of its inputs: the first five rows again
        std::vector<float> q2(qkv.begin(), qkv.begin() + (size_t) SegW * C),
                           zz(z.begin(), z.begin() + (size_t) SegW * ZV), xx(x.begin(), x.begin() + (size_t) SegW * N);
        q2.insert(q2.end(), qkv.begin(), qkv.begin() + (size_t) 5 * C);
        zz.insert(zz.end(), z.begin(), z.begin() + (size_t) 5 * ZV);
        xx.insert(xx.end(), x.begin(), x.begin() + (size_t) 5 * N);
        qkv2 = upload(q2); z2 = upload(zz); x2 = upload(xx);
        CK(cudaDeviceSynchronize());
        DecRecArgs a;
        a.qkv = qkv2; a.conv_w = L.conv_w; a.x = x2; a.w_alpha = L.wa; a.w_beta = L.wb; a.dt = L.dt; a.ssm_a = L.ssm_a;
        a.z = z2; a.gamma = L.gamma; a.h = hs; a.gate = gs; a.beta = bs; a.y = ys; a.yq = yq; a.C = C; a.n_embd = N;
        a.h_k = HK; a.h_v = HV; a.eps = EPS;
        dec_gdn_rec_seg(a, d_rows, 0, SegW + 5, SegW, s);   // a segment holds kSegMaxT rows
        rec(L.state, 0, 5, h1, g1, b1, y1);   // the 5-row segment alone (same state and inputs as rows 0..4)
        CK(cudaStreamSynchronize(s));
        d += cmp_f("seg wide h", h, hs, (size_t) SegW * C, ma) + cmp_f("seg wide y", y, ys, (size_t) SegW * ZV, ma);
        d += cmp_f("seg 5 h", h1, hs + (size_t) SegW * C, (size_t) 5 * C, ma) + cmp_f("seg 5 y", y1, ys + (size_t) SegW * ZV, (size_t) 5 * ZV, ma);
        for (void* p : {(void*) s2, (void*) d_rows, (void*) hs, (void*) gs, (void*) bs, (void*) ys, (void*) qkv2, (void*) z2, (void*) x2})
            CK(cudaFree(p));
    }
    // the commit of 12 rows at once against 8 then 4, and against the CPU
    double es = 0;
    {
        const int keep = 12;
        const std::vector<float> hL = randn((size_t) W * C, 0.1f, rng), qL = randn((size_t) W * C, 1.f, rng),
                                 gL = randn((size_t) W * HV, 0.3f, rng), bL = randn((size_t) W * HV, 0.3f, rng);
        float *d_hL = upload(hL), *d_qL = upload(qL), *d_gL = upload(gL), *d_bL = upload(bL), *sa = upload(st0), *sb = upload(st0);
        int32_t* nk;
        CK(cudaMalloc(&nk, 12));
        const int32_t ks[3] = {keep, 8, keep - 8};
        CK(cudaMemcpy(nk, ks, sizeof ks, cudaMemcpyHostToDevice));
        auto commit = [&](float* st, int row0, int which, int max_n) {
            GdnCommitLayers a;
            a.state = st; a.h = d_hL + (size_t) row0 * C; a.qkv = d_qL + (size_t) row0 * C; a.gate = d_gL + (size_t) row0 * HV;
            a.beta = d_bL + (size_t) row0 * HV; a.state_stride = SF; a.h_stride = (size_t) W * C; a.gb_stride = (size_t) W * HV;
            a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = 1; a.n_keep = nk + which;
            gdn_commit_layers(a, s, 32, max_n);
        };
        commit(sa, 0, 0, keep);
        commit(sb, 0, 1, 8);
        commit(sb, 8, 2, 4);
        CK(cudaStreamSynchronize(s));
        d += cmp_f("commit 12 vs 8+4", sa, sb, SF, ma);
        // the dyn+finisher completion and the lazy entry point at the same wide keep: the same state as the plain
        // commit above. The finisher and lazy kernels pick their row instantiation from max_n, so passing the wide
        // keep (not a bucket index) must commit every kept row through them.
        float *sc = upload(st0), *sd = upload(st0);
        CommitCtl* ctl = nullptr;
        int32_t* epoch = nullptr;
        uint32_t* begun = nullptr;
        CK(cudaMalloc(&ctl, sizeof(CommitCtl)));
        CK(cudaMalloc(&epoch, sizeof(int32_t)));
        CK(cudaMalloc(&begun, sizeof(uint32_t)));
        CK(cudaMemset(ctl, 0, sizeof(CommitCtl)));
        auto wide_commit_args = [&](float* st) {
            GdnCommitLayers a;
            a.state = st; a.h = d_hL; a.qkv = d_qL; a.gate = d_gL; a.beta = d_bL; a.state_stride = SF;
            a.h_stride = (size_t) W * C; a.gb_stride = (size_t) W * HV;
            a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = 1; a.n_keep = nk;
            return a;
        };
        const int32_t ep1 = 1, ep2 = 2;
        CK(cudaMemcpy(epoch, &ep1, sizeof ep1, cudaMemcpyHostToDevice));
        gdn_commit_begin(ctl, epoch, begun, s);
        gdn_commit_layers_dyn(wide_commit_args(sc), ctl, s, 32, keep);
        gdn_commit_finish(wide_commit_args(sc), ctl, s, 32, keep);
        CK(cudaMemcpy(epoch, &ep2, sizeof ep2, cudaMemcpyHostToDevice));
        gdn_commit_begin(ctl, epoch, begun, s);
        gdn_commit_lazy(wide_commit_args(sd), ctl, 1, nullptr, 0, s, 32, nullptr, keep);
        CK(cudaStreamSynchronize(s));
        d += cmp_f("commit 12 dyn+finisher", sa, sc, SF, ma) + cmp_f("commit 12 lazy", sa, sd, SF, ma);
        for (void* p : {(void*) sc, (void*) sd, (void*) ctl, (void*) epoch, (void*) begun}) CK(cudaFree(p));
        const std::vector<float> cc = cpu_commit(st0, hL.data(), qL.data(), gL.data(), bL.data(), keep);
        const std::vector<float> got = down(sa, SF);
        es = max_err(got.data(), cc.data(), SF);
        for (void* p : {(void*) d_hL, (void*) d_qL, (void*) d_gL, (void*) d_bL, (void*) sa, (void*) sb, (void*) nk}) CK(cudaFree(p));
    }
    // the commit of more rows than a block keeps in registers (replayed kCommitRegRows at a time): 44 rows at once
    // against 32 then 12 and against the CPU, through the plain kernel, the claimed items with their finisher, and the
    // lazy entry; and the widest commit against two of 32
    double es_wide = 0;
    {
        constexpr int CW = basalt::kernels::kRecChunkRows, RW = basalt::kernels::kRecBlockRows;
        const std::vector<float> hL = randn((size_t) CW * C, 0.1f, rng), qL = randn((size_t) CW * C, 1.f, rng),
                                 gL = randn((size_t) CW * HV, 0.3f, rng), bL = randn((size_t) CW * HV, 0.3f, rng);
        float *d_hL = upload(hL), *d_qL = upload(qL), *d_gL = upload(gL), *d_bL = upload(bL);
        int32_t* nk;
        CK(cudaMalloc(&nk, 24));
        CommitCtl* ctl = nullptr;
        int32_t* epoch = nullptr;
        uint32_t* begun = nullptr;
        CK(cudaMalloc(&ctl, sizeof(CommitCtl)));
        CK(cudaMalloc(&epoch, sizeof(int32_t)));
        CK(cudaMalloc(&begun, sizeof(uint32_t)));
        int ep = 0;
        long long dw = 0;
        for (int keep : {44, CW, RW + 1}) {
            float *sa = upload(st0), *sb = upload(st0), *sc = upload(st0), *sd = upload(st0);
            const int32_t ks[3] = {keep, RW, keep - RW};
            CK(cudaMemcpy(nk, ks, sizeof ks, cudaMemcpyHostToDevice));
            CK(cudaMemset(ctl, 0, sizeof(CommitCtl)));
            auto args = [&](float* st, int row0, int which) {
                GdnCommitLayers a;
                a.state = st; a.h = d_hL + (size_t) row0 * C; a.qkv = d_qL + (size_t) row0 * C;
                a.gate = d_gL + (size_t) row0 * HV; a.beta = d_bL + (size_t) row0 * HV; a.state_stride = SF;
                a.h_stride = (size_t) CW * C; a.gb_stride = (size_t) CW * HV;
                a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = 1; a.n_keep = nk + which;
                return a;
            };
            gdn_commit_layers(args(sa, 0, 0), s, 32, keep);
            gdn_commit_layers(args(sb, 0, 1), s, 32, RW);
            gdn_commit_layers(args(sb, RW, 2), s, 32, keep - RW);
            const int32_t ep1 = ++ep, ep2 = ++ep;
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(epoch, &ep1, sizeof ep1, cudaMemcpyHostToDevice));
            gdn_commit_begin(ctl, epoch, begun, s);
            gdn_commit_layers_dyn(args(sc, 0, 0), ctl, s, 32, keep);
            gdn_commit_finish(args(sc, 0, 0), ctl, s, 32, keep);
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(epoch, &ep2, sizeof ep2, cudaMemcpyHostToDevice));
            gdn_commit_begin(ctl, epoch, begun, s);
            gdn_commit_lazy(args(sd, 0, 0), ctl, 1, nullptr, 0, s, 32, nullptr, keep);
            CK(cudaStreamSynchronize(s));
            const long long dk = cmp_f("wide commit vs 32 + rest", sa, sb, SF, ma) + cmp_f("wide commit dyn+finisher", sa, sc, SF, ma) +
                                 cmp_f("wide commit lazy", sa, sd, SF, ma);
            if (dk != 0) std::printf("    commit of %d rows: %lld values differ\n", keep, dk);
            dw += dk;
            const std::vector<float> cc = cpu_commit(st0, hL.data(), qL.data(), gL.data(), bL.data(), keep);
            const std::vector<float> got = down(sa, SF);
            es_wide = std::max(es_wide, max_err(got.data(), cc.data(), SF));
            for (void* p : {(void*) sa, (void*) sb, (void*) sc, (void*) sd}) CK(cudaFree(p));
        }
        std::printf("commit past %d rows (to %d): %s; CPU max rel err %.2g\n", RW, CW,
                    dw == 0 ? "bitwise 32 rows then the rest, on every path" : "DIFF", es_wide);
        d += dw;
        for (void* p : {(void*) d_hL, (void*) d_qL, (void*) d_gL, (void*) d_bL, (void*) nk, (void*) ctl, (void*) epoch, (void*) begun})
            CK(cudaFree(p));
    }
    ok = ok && es_wide < 1e-3;
    std::printf("wide windows (up to %d rows): rows across widths and segments %s; CPU max rel err conv %.2g recurrence %.2g "
                "commit %.2g\n", W, d == 0 ? "bitwise" : "DIFF", ec, ey, es);
    ok = ok && d == 0 && ec < 1e-4 && ey < 1e-3 && es < 1e-3;
    for (void* p : {(void*) d_qkv, (void*) d_z, (void*) d_x, (void*) h, (void*) g, (void*) b, (void*) y, (void*) h1, (void*) g1,
                    (void*) b1, (void*) y1, yq})
        CK(cudaFree(p));
    return ok;
}

void bench(cudaStream_t s) {
    std::mt19937 rng(7);
    constexpr int NL = 12;   // distinct layers per graph: far more weight than the L2 holds
    const int types[NL][3] = {{23, 21, 14}, {14, 14, 14}, {12, 12, 13}, {14, 23, 14}, {13, 23, 12}, {14, 21, 14},
                              {23, 12, 14}, {14, 13, 21}, {12, 21, 23}, {14, 14, 14}, {23, 23, 13}, {14, 21, 14}};
    std::vector<Layer> Ls;
    size_t tot = 0, totw[3] = {0, 0, 0};
    for (auto& t : types) {
        Ls.push_back(make_layer(t[0], t[1], t[2], rng));
        tot += Ls.back().bytes;
        totw[0] += mat_bytes(t[0], N, C) + mat_bytes(t[1], N, ZV);
        totw[1] += (size_t) S * HV * S * 4 + (size_t) C * 16 + 2 * (size_t) HV * N * 2;
        totw[2] += mat_bytes(t[2], ZV, N);
    }
    std::printf("bench: %d layers, %.1f MB per layer on average (in %.1f, rec %.1f, out %.1f)\n", NL,
                tot / 1e6 / NL, totw[0] / 1e6 / NL, totw[1] / 1e6 / NL, totw[2] / 1e6 / NL);
    Bufs b = make_bufs();
    float* x = upload(randn((size_t) kVerifyMaxT * N, 1.f, rng));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const char* names[4] = {"in-proj", "conv+ab+rec", "out-proj", "whole"};
    const int masks[4] = {1, 2, 4, 7};
    for (int T : {1, 2, 3, 4, 6, 8}) {
        for (int k = 0; k < 4; ++k) {
            double us[4];
            for (int path = 0; path < 4; ++path) {
                g_gdnf = path;
                cudaGraph_t g;
                cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                {
                    PdlScope ps(true, true);
                    for (const Layer& L : Ls) {
                        if (path == 0) run_ref(L, x, b, T, s, masks[k]);
                        else run_gdnf(L, x, b, T, s, masks[k]);
                    }
                }
                CK(cudaStreamEndCapture(s, &g));
                CK(cudaGraphInstantiate(&ge, g, 0));
                for (int w = 0; w < 3; ++w) CK(cudaGraphLaunch(ge, s));
                const int R = 20;
                CK(cudaEventRecord(e0, s));
                for (int i = 0; i < R; ++i) CK(cudaGraphLaunch(ge, s));
                CK(cudaEventRecord(e1, s));
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                us[path] = ms * 1000.0 / R / NL;
                CK(cudaGraphExecDestroy(ge));
                CK(cudaGraphDestroy(g));
            }
            const double bytes = (k == 3 ? (double) tot : (double) totw[k]) / NL;
            std::printf("T=%d %-12s ref %6.2f us (%5.0f GB/s)  gdnf1 %6.2f  gdnf2 %6.2f  gdnf3 %6.2f us (%5.0f GB/s)\n",
                        T, names[k], us[0], bytes / us[0] / 1e3, us[1], us[2], us[3], bytes / us[3] / 1e3);
        }
    }
}

// Segmented windows of one-row segments (the batch window) over 12 layers' states: the per-segment calls the batch window
// made (conv, gates, recurrence per row) and dec_gdn_rec per row, against the segment kernels, as graphs; us per layer.
void bench_seg(cudaStream_t s) {
    std::mt19937 rng(21);
    constexpr int NL = 12;
    Layer L = make_layer(14, 23, 14, rng);
    const size_t SF = (size_t) S * HV * S + (size_t) C * 3;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int nseg : {1, 2, 5, 8}) {
        const int R = nseg;
        float* st = upload(randn(NL * nseg * SF, 0.1f, rng));
        float *d_qkv = upload(randn((size_t) R * C, 1.f, rng)), *d_z = upload(randn((size_t) R * ZV, 1.f, rng)),
              *d_x = upload(randn((size_t) R * N, 1.f, rng));
        std::vector<SegRow> rows(R);
        for (int k = 0; k < R; ++k) rows[k] = SegRow{st + (size_t) k * NL * SF, k, 0, 1, 1, k, 100, nullptr};
        SegRow* d_rows = upload(rows);
        float *h, *g, *b, *y;
        void* yq;
        CK(cudaMalloc(&h, (size_t) R * C * 4)); CK(cudaMalloc(&g, (size_t) R * HV * 4)); CK(cudaMalloc(&b, (size_t) R * HV * 4));
        CK(cudaMalloc(&y, (size_t) R * ZV * 4)); CK(cudaMalloc(&yq, (size_t) R * (ZV / 32) * 36));
        auto stages = [&](int path, int l) {
            if (path == 0) {   // per row, as the batch window ran
                for (int k = 0; k < R; ++k) {
                    float* sl = st + ((size_t) k * NL + l) * SF;
                    gdn_conv_l2_multi(sl + (size_t) S * HV * S, d_qkv + (size_t) k * C, L.conv_w, h + (size_t) k * C, C, 2 * HK,
                                      EPS, 1, s, 0);
                }
                gdn_ab_multi(d_x, L.wa, L.wb, L.dt, L.ssm_a, g, b, N, HV, R, s);
                for (int k = 0; k < R; ++k)
                    gdn_step_norm_multi(st + ((size_t) k * NL + l) * SF, h + (size_t) k * C, C, g + (size_t) k * HV,
                                        b + (size_t) k * HV, d_z + (size_t) k * ZV, L.gamma, EPS, y + (size_t) k * ZV, HK, HV, 1,
                                        nullptr, s, 0);
            } else if (path == 1) {   // the segment kernels
                gdn_conv_l2_seg(d_rows, (size_t) l * SF + (size_t) S * HV * S, d_qkv, L.conv_w, h, C, 2 * HK, EPS, R, s);
                gdn_ab_multi(d_x, L.wa, L.wb, L.dt, L.ssm_a, g, b, N, HV, R, s);
                gdn_step_norm_seg(d_rows, (size_t) l * SF, h, C, g, b, d_z, L.gamma, EPS, y, HK, HV, R, s);
            } else {   // dec_gdn_rec per row, or once over the segments
                DecRecArgs a;
                a.qkv = d_qkv; a.conv_w = L.conv_w; a.x = d_x; a.w_alpha = L.wa; a.w_beta = L.wb; a.dt = L.dt;
                a.ssm_a = L.ssm_a; a.z = d_z; a.gamma = L.gamma; a.h = h; a.gate = g; a.beta = b; a.yq = yq; a.C = C;
                a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = EPS; a.early_trigger = false;
                if (path == 3) { dec_gdn_rec_seg(a, d_rows, (size_t) l * SF, R, 1, s); return; }
                for (int k = 0; k < R; ++k) {
                    DecRecArgs r = a;
                    r.state = st + ((size_t) k * NL + l) * SF; r.qkv += (size_t) k * C; r.x += (size_t) k * N;
                    r.z += (size_t) k * ZV; r.h += (size_t) k * C; r.gate += (size_t) k * HV; r.beta += (size_t) k * HV;
                    r.yq = (char*) yq + (size_t) k * (ZV / 32) * 36;
                    dec_gdn_rec(r, 1, s);
                }
            }
        };
        double us[4];
        for (int path = 0; path < 4; ++path) {
            // per-row calls read state slice k*NL+l, the segment kernels (state_off l * SF) the table's: point the table at layer 0
            cudaGraph_t gr;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int l = 0; l < NL; ++l) stages(path, l);
            CK(cudaStreamEndCapture(s, &gr));
            CK(cudaGraphInstantiate(&ge, gr, 0));
            for (int w = 0; w < 3; ++w) CK(cudaGraphLaunch(ge, s));
            constexpr int REPS = 50;
            CK(cudaEventRecord(e0, s));
            for (int r = 0; r < REPS; ++r) CK(cudaGraphLaunch(ge, s));
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            us[path] = ms * 1000.0 / REPS / NL;
            CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr));
        }
        std::printf("bench seg S=%d x 1 row (us per layer, graph of %d layers): conv+ab+rec per row %.1f | segment kernels %.1f"
                    " || dec_gdn_rec per row %.1f | dec_gdn_rec_seg %.1f\n",
                    nseg, NL, us[0], us[1], us[2], us[3]);
        CK(cudaFree(st));
    }
}

}  // namespace dec_gdn_parity_test
