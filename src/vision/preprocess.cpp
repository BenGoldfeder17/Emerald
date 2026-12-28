// src/vision/preprocess.cpp - see basalt/vision/preprocess.hpp.
#include "basalt/vision/preprocess.hpp"

#include "basalt/platform/compiler.hpp"
#include "preprocess_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_STDIO
#include "stb_image.h"

namespace basalt::vision {

namespace {

const char* image_failure_reason() {
    const char* reason = stbi_failure_reason();
    return (reason && reason[0] != '\0') ? reason : "unreadable image";
}

}  // namespace

bool decode_image(const uint8_t* data, size_t len, Image& out, std::string& err, int64_t max_pixels, std::vector<uint8_t>* alpha) {
    if (data == nullptr || len == 0) { err = "empty image"; return false; }
    const int n = (int) std::min<size_t>(len, 0x7fffffff);
    int w = 0, h = 0, c = 0;
    // The header first: a file that claims more pixels than the guard allows is refused before the decode allocates
    // anything.  stb's own size checks still apply afterwards.
    if (!stbi_info_from_memory(data, n, &w, &h, &c) || w <= 0 || h <= 0) {
        err = image_failure_reason();
        return false;
    }
    if (max_pixels <= 0 || (int64_t) w * (int64_t) h > max_pixels) {
        const std::string limit = max_pixels >= (1 << 20) ? std::to_string(max_pixels >> 20) + " megapixels"
                                                          : std::to_string(max_pixels) + " pixels";
        err = "the image is " + std::to_string(w) + "x" + std::to_string(h) + " pixels; the limit is " + limit;
        return false;
    }
    if (alpha) alpha->clear();
    const bool keep = alpha && (c == 2 || c == 4);   // grey or colour with an alpha channel (or a transparent colour)
    uint8_t* px = stbi_load_from_memory(data, n, &w, &h, &c, keep ? 4 : 3);
    if (!px) {
        err = image_failure_reason();
        return false;
    }
    out.w = w;
    out.h = h;
    if (keep) {
        const size_t np = (size_t) w * h;
        out.rgb.resize(np * 3);
        alpha->resize(np);
        for (size_t i = 0; i < np; ++i) {
            out.rgb[i * 3] = px[i * 4];
            out.rgb[i * 3 + 1] = px[i * 4 + 1];
            out.rgb[i * 3 + 2] = px[i * 4 + 2];
            (*alpha)[i] = px[i * 4 + 3];
        }
    } else {
        out.rgb.assign(px, px + (size_t) w * h * 3);
    }
    stbi_image_free(px);
    return true;
}

void over_white(Image& img, const std::vector<uint8_t>& alpha) {
    for (size_t i = 0; i < alpha.size(); ++i)
        for (int c = 0; c < 3; ++c) {
            const int a = alpha[i], s = img.rgb[i * 3 + c];
            const int t = 255 * (255 - a) + s * a + 128;
            img.rgb[i * 3 + c] = (uint8_t) (((t >> 8) + t) >> 8);
        }
}

Size fit_size(int w, int h, const Geometry& g) {
    if (w <= 0 || h <= 0 || g.patch <= 0 || g.merge <= 0 || g.max_tokens <= 0) return {0, 0};
    const int64_t f = (int64_t) g.patch * g.merge;
    const int64_t min_px = (int64_t) std::max(0, g.min_tokens) * f * f, max_px = (int64_t) g.max_tokens * f * f;
    // the reference smart_resize's arithmetic: doubles, and Python round() (nearbyint rounds half to even in the
    // default rounding mode)
    auto round_f = [f](double x) { return (int64_t) std::nearbyint(x / (double) f) * f; };
    auto ceil_f = [f](double x) { return (int64_t) std::ceil(x / (double) f) * f; };
    auto floor_f = [f](double x) { return (int64_t) std::floor(x / (double) f) * f; };
    int64_t wb = round_f((double) w), hb = round_f((double) h);
    if (hb * wb > max_px) {
        const double beta = std::sqrt((double) h * (double) w / (double) max_px);
        hb = std::max(f, floor_f((double) h / beta));
        wb = std::max(f, floor_f((double) w / beta));
    } else if (hb * wb < min_px) {
        const double beta = std::sqrt((double) min_px / ((double) h * (double) w));
        hb = ceil_f((double) h * beta);
        wb = ceil_f((double) w * beta);
    }
    hb = std::max(f, hb);
    wb = std::max(f, wb);
    // Clamping one axis up to `f` (or extreme aspect ratios) can push the product past max_tokens; shrink until it fits.
    while ((hb / f) * (wb / f) > g.max_tokens) {
        if (hb == f && wb == f) break;
        if (hb == f) {
            wb = std::max(f, (int64_t) g.max_tokens * f);
        } else if (wb == f) {
            hb = std::max(f, (int64_t) g.max_tokens * f);
        } else {
            const double beta = std::sqrt((double) hb * (double) wb / (double) max_px);
            const int64_t h2 = std::max(f, floor_f((double) hb / beta));
            const int64_t w2 = std::max(f, floor_f((double) wb / beta));
            if (h2 == hb && w2 == wb) {
                if (hb > wb) hb -= f; else wb -= f;
            } else {
                hb = h2;
                wb = w2;
            }
        }
    }
    return {(int) wb, (int) hb};
}

namespace {

double cubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

inline uint8_t clip8(int v) { return (uint8_t) (v < 0 ? 0 : v > 255 ? 255 : v); }

#if defined(BASALT_ARCH_X86)
bool use_avx2() {
    static const bool ok = basalt::platform::cpu_has_avx2();
    return ok;
}
#endif

}  // namespace

namespace detail {

Taps make_taps(int in, int out) {
    if (in <= 0 || out <= 0) return {};
    const double scale = (double) in / out;
    const double fscale = std::max(1.0, scale);
    const double support = 2.0 * fscale;
    Taps t;
    t.ksize = (int) std::ceil(support) * 2 + 1;
    t.start.resize(out);
    t.count.resize(out);
    t.w.assign((size_t) out * t.ksize, 0);
    std::vector<double> tmp(t.ksize);
    int max_cnt = 0;
    for (int o = 0; o < out; ++o) {
        const double center = (o + 0.5) * scale;
        int lo = (int) (center - support + 0.5);
        int hi = (int) (center + support + 0.5);
        lo = std::max(lo, 0);
        hi = std::min(hi, in) - lo;
        const double ss = 1.0 / fscale;
        double sum = 0.0;
        for (int i = 0; i < hi; ++i) {
            tmp[i] = cubic((i + lo - center + 0.5) * ss);
            sum += tmp[i];
        }
        for (int i = 0; i < hi; ++i) {
            const double v = sum != 0.0 ? tmp[i] / sum : tmp[i];
            const double s = v * (double) (1 << kBicubicBits);
            t.w[(size_t) o * t.ksize + i] = (int32_t) (s + (v < 0 ? -0.5 : 0.5));
        }
        t.start[o] = lo;
        t.count[o] = hi;
        if (hi > max_cnt) max_cnt = hi;
    }
    t.max_count = max_cnt;
    return t;
}

void resample_x_scalar(const uint8_t* src, uint8_t* dst, int iw, int ih, int ow, const Taps& t) {
    for (int y = 0; y < ih; ++y) {
        const uint8_t* row = src + (size_t) y * iw * 3;
        uint8_t* d = dst + (size_t) y * ow * 3;
        for (int x = 0; x < ow; ++x) {
            const int32_t* k = &t.w[(size_t) x * t.ksize];
            const uint8_t* p = row + (size_t) t.start[x] * 3;
            int32_t s0 = 1 << (kBicubicBits - 1), s1 = s0, s2 = s0;
            for (int i = 0; i < t.count[x]; ++i, p += 3) {
                const int32_t w = k[i];
                s0 += p[0] * w;
                s1 += p[1] * w;
                s2 += p[2] * w;
            }
            d[x * 3] = clip8(s0 >> kBicubicBits);
            d[x * 3 + 1] = clip8(s1 >> kBicubicBits);
            d[x * 3 + 2] = clip8(s2 >> kBicubicBits);
        }
    }
}

void resample_y_row_ring_scalar(const uint8_t* ring, int ring_cap, int start_slot, int cnt,
                                const int32_t* k, uint8_t* dst_row, size_t row_bytes) {
    constexpr size_t kTile = 256;
    const int n0 = std::min(cnt, ring_cap - start_slot);
    const int n1 = cnt - n0;
    const uint8_t* base0 = ring + (size_t) start_slot * row_bytes;
    int32_t acc[kTile];
    for (size_t j0 = 0; j0 < row_bytes; j0 += kTile) {
        const size_t len = std::min(kTile, row_bytes - j0);
        for (size_t j = 0; j < len; ++j) acc[j] = 1 << (kBicubicBits - 1);
        auto accum_seg = [&](const uint8_t* base, const int32_t* ks, int n) {
            int i = 0;
            for (; i + 4 <= n; i += 4) {
                const uint8_t* s0 = base + (size_t) i * row_bytes + j0;
                const uint8_t* s1 = s0 + row_bytes;
                const uint8_t* s2 = s1 + row_bytes;
                const uint8_t* s3 = s2 + row_bytes;
                const int32_t k0 = ks[i], k1 = ks[i + 1], k2 = ks[i + 2], k3 = ks[i + 3];
                for (size_t j = 0; j < len; ++j)
                    acc[j] += s0[j] * k0 + s1[j] * k1 + s2[j] * k2 + s3[j] * k3;
            }
            for (; i < n; ++i) {
                const uint8_t* s = base + (size_t) i * row_bytes + j0;
                const int32_t ki = ks[i];
                for (size_t j = 0; j < len; ++j) acc[j] += s[j] * ki;
            }
        };
        accum_seg(base0, k, n0);
        if (n1 > 0) accum_seg(ring, k + n0, n1);
        for (size_t j = 0; j < len; ++j) dst_row[j0 + j] = clip8(acc[j] >> kBicubicBits);
    }
}

void resample_y_scalar(const uint8_t* src, uint8_t* dst, int iw, int oh, const Taps& t) {
    const size_t row = (size_t) iw * 3;
    for (int y = 0; y < oh; ++y) {
        const uint8_t* base = src + (size_t) t.start[y] * row;
        resample_y_row_ring_scalar(base, t.count[y], 0, t.count[y],
                                   &t.w[(size_t) y * t.ksize], dst + (size_t) y * row, row);
    }
}

#if defined(BASALT_ARCH_ARM64)

namespace {

// In-place 8x8 byte transpose using baseline AArch64 NEON intrinsics (identical to stb_image's NEON transpose).
inline void transpose8x8_u8(uint8x8_t r[8]) {
    auto trn8 = [](uint8x8_t& a, uint8x8_t& b) {
        const uint8x8x2_t t = vtrn_u8(a, b);
        a = t.val[0];
        b = t.val[1];
    };
    auto trn16 = [](uint8x8_t& a, uint8x8_t& b) {
        const uint16x4x2_t t = vtrn_u16(vreinterpret_u16_u8(a), vreinterpret_u16_u8(b));
        a = vreinterpret_u8_u16(t.val[0]);
        b = vreinterpret_u8_u16(t.val[1]);
    };
    auto trn32 = [](uint8x8_t& a, uint8x8_t& b) {
        const uint32x2x2_t t = vtrn_u32(vreinterpret_u32_u8(a), vreinterpret_u32_u8(b));
        a = vreinterpret_u8_u32(t.val[0]);
        b = vreinterpret_u8_u32(t.val[1]);
    };
    trn8(r[0], r[1]);
    trn8(r[2], r[3]);
    trn8(r[4], r[5]);
    trn8(r[6], r[7]);
    trn16(r[0], r[2]);
    trn16(r[1], r[3]);
    trn16(r[4], r[6]);
    trn16(r[5], r[7]);
    trn32(r[0], r[4]);
    trn32(r[1], r[5]);
    trn32(r[2], r[6]);
    trn32(r[3], r[7]);
}

inline void macc8_neon(int32x4_t& a0, int32x4_t& a1, uint8x8_t v, int32x4_t vk) {
    const uint16x8_t u16 = vmovl_u8(v);
    const int32x4_t lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(u16)));
    const int32x4_t hi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(u16)));
    a0 = vmlaq_s32(a0, lo, vk);
    a1 = vmlaq_s32(a1, hi, vk);
}

inline void macc16_neon(int32x4_t& a0, int32x4_t& a1, int32x4_t& a2, int32x4_t& a3, uint8x16_t v, int32x4_t vk) {
    macc8_neon(a0, a1, vget_low_u8(v), vk);
    macc8_neon(a2, a3, vget_high_u8(v), vk);
}

inline uint8x8_t pack8_neon(int32x4_t a0, int32x4_t a1) {
    const int16x4_t s0 = vqmovn_s32(vshrq_n_s32(a0, kBicubicBits));
    const int16x4_t s1 = vqmovn_s32(vshrq_n_s32(a1, kBicubicBits));
    return vqmovun_s16(vcombine_s16(s0, s1));
}

// Transpose 8 source rows over columns [in_lo, in_hi) from interleaved RGB [row][col * 3 + ch]
// into column-major [col - in_lo][ch][row 0..7] (24 bytes per column: 8 R, 8 G, 8 B).
// vld3_u8 reads exactly 24 bytes (8 pixels) so reads never exceed `in_hi * 3`.
void transpose_8rows_rgb_neon(const uint8_t* const rows[8], int in_lo, int in_hi, uint8_t* buf) {
    int c = in_lo;
    for (; c + 8 <= in_hi; c += 8) {
        const size_t off = static_cast<size_t>(c) * 3;
        uint8x8_t R[8], G[8], B[8];
        for (int r = 0; r < 8; ++r) {
            const uint8x8x3_t rgb = vld3_u8(rows[r] + off);
            R[r] = rgb.val[0];
            G[r] = rgb.val[1];
            B[r] = rgb.val[2];
        }
        transpose8x8_u8(R);
        transpose8x8_u8(G);
        transpose8x8_u8(B);
        for (int k = 0; k < 8; ++k) {
            uint8_t* out = buf + static_cast<size_t>(c - in_lo + k) * 24;
            vst1_u8(out + 0, R[k]);
            vst1_u8(out + 8, G[k]);
            vst1_u8(out + 16, B[k]);
        }
    }
    for (; c < in_hi; ++c) {
        uint8_t* out = buf + static_cast<size_t>(c - in_lo) * 24;
        const size_t off = static_cast<size_t>(c) * 3;
        for (int r = 0; r < 8; ++r) {
            const uint8_t* p = rows[r] + off;
            out[r] = p[0];
            out[8 + r] = p[1];
            out[16 + r] = p[2];
        }
    }
}

// Untranspose [x - x0][ch][row 0..7] back to interleaved RGB rows drows[0..rem-1] for columns [x0, x1).
// vst3_u8 writes exactly 24 bytes (8 pixels) so writes never exceed `x1 * 3`.
void untranspose_8rows_rgb_neon(const uint8_t* obuf, uint8_t* const drows[8], int rem, int x0, int x1) {
    int x = x0;
    if (rem == 8) {
        for (; x + 8 <= x1; x += 8) {
            uint8x8_t R[8], G[8], B[8];
            for (int k = 0; k < 8; ++k) {
                const uint8_t* o = obuf + static_cast<size_t>(x - x0 + k) * 24;
                R[k] = vld1_u8(o + 0);
                G[k] = vld1_u8(o + 8);
                B[k] = vld1_u8(o + 16);
            }
            transpose8x8_u8(R);
            transpose8x8_u8(G);
            transpose8x8_u8(B);
            const size_t x3 = static_cast<size_t>(x) * 3;
            for (int r = 0; r < 8; ++r) {
                uint8x8x3_t rgb;
                rgb.val[0] = R[r];
                rgb.val[1] = G[r];
                rgb.val[2] = B[r];
                vst3_u8(drows[r] + x3, rgb);
            }
        }
    }
    for (; x < x1; ++x) {
        const uint8_t* o = obuf + static_cast<size_t>(x - x0) * 24;
        const size_t x3 = static_cast<size_t>(x) * 3;
        for (int r = 0; r < rem; ++r) {
            drows[r][x3] = o[r];
            drows[r][x3 + 1] = o[8 + r];
            drows[r][x3 + 2] = o[16 + r];
        }
    }
}

inline void resample_y_row_two_seg_neon(const uint8_t* base0, int n0, const uint8_t* base1, int n1,
                                        const int32_t* k, uint8_t* dst_row, size_t row, int32x4_t vround) {
    size_t j = 0;
    for (; j + 32 <= row; j += 32) {
        int32x4_t a0 = vround, a1 = vround, a2 = vround, a3 = vround;
        int32x4_t a4 = vround, a5 = vround, a6 = vround, a7 = vround;
        const uint8_t* s = base0 + j;
        for (int i = 0; i < n0; ++i, s += row) {
            const int32x4_t vk = vdupq_n_s32(k[i]);
            macc16_neon(a0, a1, a2, a3, vld1q_u8(s + 0), vk);
            macc16_neon(a4, a5, a6, a7, vld1q_u8(s + 16), vk);
        }
        if (n1 > 0) {
            s = base1 + j;
            const int32_t* k1 = k + n0;
            for (int i = 0; i < n1; ++i, s += row) {
                const int32x4_t vk = vdupq_n_s32(k1[i]);
                macc16_neon(a0, a1, a2, a3, vld1q_u8(s + 0), vk);
                macc16_neon(a4, a5, a6, a7, vld1q_u8(s + 16), vk);
            }
        }
        vst1q_u8(dst_row + j + 0, vcombine_u8(pack8_neon(a0, a1), pack8_neon(a2, a3)));
        vst1q_u8(dst_row + j + 16, vcombine_u8(pack8_neon(a4, a5), pack8_neon(a6, a7)));
    }
    if (j + 16 <= row) {
        int32x4_t a0 = vround, a1 = vround, a2 = vround, a3 = vround;
        const uint8_t* s = base0 + j;
        for (int i = 0; i < n0; ++i, s += row) {
            macc16_neon(a0, a1, a2, a3, vld1q_u8(s), vdupq_n_s32(k[i]));
        }
        if (n1 > 0) {
            s = base1 + j;
            const int32_t* k1 = k + n0;
            for (int i = 0; i < n1; ++i, s += row) {
                macc16_neon(a0, a1, a2, a3, vld1q_u8(s), vdupq_n_s32(k1[i]));
            }
        }
        vst1q_u8(dst_row + j, vcombine_u8(pack8_neon(a0, a1), pack8_neon(a2, a3)));
        j += 16;
    }
    if (j + 8 <= row) {
        int32x4_t a0 = vround, a1 = vround;
        const uint8_t* s = base0 + j;
        for (int i = 0; i < n0; ++i, s += row) {
            macc8_neon(a0, a1, vld1_u8(s), vdupq_n_s32(k[i]));
        }
        if (n1 > 0) {
            s = base1 + j;
            const int32_t* k1 = k + n0;
            for (int i = 0; i < n1; ++i, s += row) {
                macc8_neon(a0, a1, vld1_u8(s), vdupq_n_s32(k1[i]));
            }
        }
        vst1_u8(dst_row + j, pack8_neon(a0, a1));
        j += 8;
    }
    for (; j < row; ++j) {
        int32_t acc = 1 << (kBicubicBits - 1);
        const uint8_t* s = base0 + j;
        for (int i = 0; i < n0; ++i, s += row) acc += static_cast<int32_t>(*s) * k[i];
        if (n1 > 0) {
            s = base1 + j;
            const int32_t* k1 = k + n0;
            for (int i = 0; i < n1; ++i, s += row) acc += static_cast<int32_t>(*s) * k1[i];
        }
        dst_row[j] = clip8(acc >> kBicubicBits);
    }
}

}  // namespace

void resample_x_neon(const uint8_t* src, uint8_t* dst, int iw, int ih, int ow, const Taps& t) {
    if (iw <= 0 || ih <= 0 || ow <= 0) return;

    const size_t src_stride = static_cast<size_t>(iw) * 3;
    const size_t dst_stride = static_cast<size_t>(ow) * 3;
    const int* starts = t.start.data();
    const int* counts = t.count.data();
    const int32_t* weights = t.w.data();
    const size_t ksize = static_cast<size_t>(t.ksize);

    constexpr int kInTile = 512;
    constexpr int kOutTile = 256;
    alignas(16) uint8_t stack_buf[kInTile * 24];
    alignas(16) uint8_t obuf[kOutTile * 24];
    std::vector<uint8_t> heap_buf;

    const int32x4_t vround = vdupq_n_s32(1 << (kBicubicBits - 1));

    for (int y = 0; y < ih; y += 8) {
        const int rem = std::min(8, ih - y);
        const uint8_t* rows[8];
        uint8_t* drows[8];
        rows[0] = src + static_cast<size_t>(y) * src_stride;
        drows[0] = dst + static_cast<size_t>(y) * dst_stride;
        for (int r = 1; r < 8; ++r) {
            rows[r] = (r < rem) ? rows[r - 1] + src_stride : rows[r - 1];
            drows[r] = (r < rem) ? drows[r - 1] + dst_stride : drows[r - 1];
        }

        int x0 = 0;
        while (x0 < ow) {
            const int in_lo = starts[x0];
            int in_hi = starts[x0] + counts[x0];
            int x1 = x0 + 1;
            while (x1 < ow && (x1 - x0) < kOutTile) {
                const int s = starts[x1];
                const int e = s + counts[x1];
                if (s < in_lo || std::max(in_hi, e) - in_lo > kInTile) break;
                if (e > in_hi) in_hi = e;
                ++x1;
            }

            const int span = in_hi - in_lo;
            uint8_t* buf = stack_buf;
            if (span > kInTile) {
                heap_buf.resize(static_cast<size_t>(span) * 24);
                buf = heap_buf.data();
            }
            if (span > 0) transpose_8rows_rgb_neon(rows, in_lo, in_hi, buf);

            for (int x = x0; x < x1; ++x) {
                const int cnt = counts[x];
                const int32_t* k = weights + static_cast<size_t>(x) * ksize;
                const uint8_t* col = buf + static_cast<size_t>(starts[x] - in_lo) * 24;

                int32x4_t accR0 = vround, accR1 = vround;
                int32x4_t accG0 = vround, accG1 = vround;
                int32x4_t accB0 = vround, accB1 = vround;

                int i = 0;
                for (; i + 2 <= cnt; i += 2, col += 48) {
                    const int32x4_t vk0 = vdupq_n_s32(k[i]);
                    macc8_neon(accR0, accR1, vld1_u8(col + 0), vk0);
                    macc8_neon(accG0, accG1, vld1_u8(col + 8), vk0);
                    macc8_neon(accB0, accB1, vld1_u8(col + 16), vk0);

                    const int32x4_t vk1 = vdupq_n_s32(k[i + 1]);
                    macc8_neon(accR0, accR1, vld1_u8(col + 24), vk1);
                    macc8_neon(accG0, accG1, vld1_u8(col + 32), vk1);
                    macc8_neon(accB0, accB1, vld1_u8(col + 40), vk1);
                }
                if (i < cnt) {
                    const int32x4_t vk0 = vdupq_n_s32(k[i]);
                    macc8_neon(accR0, accR1, vld1_u8(col + 0), vk0);
                    macc8_neon(accG0, accG1, vld1_u8(col + 8), vk0);
                    macc8_neon(accB0, accB1, vld1_u8(col + 16), vk0);
                }

                uint8_t* o = obuf + static_cast<size_t>(x - x0) * 24;
                vst1_u8(o + 0, pack8_neon(accR0, accR1));
                vst1_u8(o + 8, pack8_neon(accG0, accG1));
                vst1_u8(o + 16, pack8_neon(accB0, accB1));
            }

            untranspose_8rows_rgb_neon(obuf, drows, rem, x0, x1);
            x0 = x1;
        }
    }
}

void resample_y_row_ring_neon(const uint8_t* ring, int ring_cap, int start_slot, int cnt,
                              const int32_t* k, uint8_t* dst_row, size_t row_bytes) {
    if (row_bytes == 0) return;
    const int32x4_t vround = vdupq_n_s32(1 << (kBicubicBits - 1));
    const int n0 = std::min(cnt, ring_cap - start_slot);
    const int n1 = cnt - n0;
    resample_y_row_two_seg_neon(ring + static_cast<size_t>(start_slot) * row_bytes, n0,
                                ring, n1, k, dst_row, row_bytes, vround);
}

void resample_y_neon(const uint8_t* src, uint8_t* dst, int iw, int oh, const Taps& t) {
    if (iw <= 0 || oh <= 0) return;

    const size_t row = static_cast<size_t>(iw) * 3;
    const int32x4_t vround = vdupq_n_s32(1 << (kBicubicBits - 1));
    const int* starts = t.start.data();
    const int* counts = t.count.data();
    const int32_t* weights = t.w.data();
    const size_t ksize = static_cast<size_t>(t.ksize);

    for (int y = 0; y < oh; ++y) {
        resample_y_row_two_seg_neon(src + static_cast<size_t>(starts[y]) * row, counts[y],
                                    nullptr, 0,
                                    weights + static_cast<size_t>(y) * ksize,
                                    dst + static_cast<size_t>(y) * row,
                                    row, vround);
    }
}

#endif  // defined(BASALT_ARCH_ARM64)

}  // namespace detail

namespace {

void resample_x(const uint8_t* src, uint8_t* dst, int iw, int ih, int ow, const Taps& t) {
#if defined(BASALT_ARCH_X86)
    if (use_avx2()) { detail::resample_x_avx2(src, dst, iw, ih, ow, t); return; }
#elif defined(BASALT_ARCH_ARM64)
    detail::resample_x_neon(src, dst, iw, ih, ow, t);
    return;
#endif
    detail::resample_x_scalar(src, dst, iw, ih, ow, t);
}

void resample_y(const uint8_t* src, uint8_t* dst, int iw, int oh, const Taps& t) {
#if defined(BASALT_ARCH_X86)
    if (use_avx2()) { detail::resample_y_avx2(src, dst, iw, oh, t); return; }
#elif defined(BASALT_ARCH_ARM64)
    detail::resample_y_neon(src, dst, iw, oh, t);
    return;
#endif
    detail::resample_y_scalar(src, dst, iw, oh, t);
}

void resample_y_row_ring(const uint8_t* ring, int ring_cap, int start_slot, int cnt,
                         const int32_t* k, uint8_t* dst_row, size_t row_bytes) {
#if defined(BASALT_ARCH_X86)
    if (use_avx2()) {
        detail::resample_y_row_ring_avx2(ring, ring_cap, start_slot, cnt, k, dst_row, row_bytes);
        return;
    }
#elif defined(BASALT_ARCH_ARM64)
    detail::resample_y_row_ring_neon(ring, ring_cap, start_slot, cnt, k, dst_row, row_bytes);
    return;
#endif
    detail::resample_y_row_ring_scalar(ring, ring_cap, start_slot, cnt, k, dst_row, row_bytes);
}

}  // namespace

Image resample(const Image& s, int ow, int oh, const std::function<Taps(int in, int out)>& taps) {
    Image d;
    if (s.w <= 0 || s.h <= 0 || ow <= 0 || oh <= 0) return d;
    if (s.rgb.size() < static_cast<size_t>(s.w) * static_cast<size_t>(s.h) * 3) return d;
    d.w = ow;
    d.h = oh;
    const bool hx = ow != s.w, hy = oh != s.h;
    if (hx && hy) {
        // horizontal pass first, as torchvision's resize (the processors' own) and Pillow up to 12.3 do; Pillow 13 runs
        // the vertical pass first when the height shrinks by more than twice what the width does.
        // Stream 8-row horizontal batches through an L2-resident ring buffer instead of materialising the full ow x s.h
        // intermediate image, keeping the exact same uint8 intermediate values byte for byte.
        const Taps tx = taps(s.w, ow), ty = taps(s.h, oh);
        d.rgb.resize((size_t) ow * oh * 3);
        const int ring_cap = std::min(s.h, (ty.max_count + 15) & ~7);
        const size_t src_row = (size_t) s.w * 3;
        const size_t mid_row = (size_t) ow * 3;
        auto ring = std::make_unique_for_overwrite<uint8_t[]>((size_t) ring_cap * mid_row);
        int produced = 0;
        for (int y = 0; y < oh; ++y) {
            const int need = ty.start[y] + ty.count[y];
            while (produced < need) {
                const int batch = std::min(8, s.h - produced);
                const int slot = produced % ring_cap;
                resample_x(s.rgb.data() + (size_t) produced * src_row,
                           ring.get() + (size_t) slot * mid_row, s.w, batch, ow, tx);
                produced += batch;
            }
            resample_y_row_ring(ring.get(), ring_cap, ty.start[y] % ring_cap, ty.count[y],
                                &ty.w[(size_t) y * ty.ksize], d.rgb.data() + (size_t) y * mid_row, mid_row);
        }
    } else if (hx) {
        d.rgb.resize((size_t) ow * s.h * 3);
        resample_x(s.rgb.data(), d.rgb.data(), s.w, s.h, ow, taps(s.w, ow));
    } else if (hy) {
        d.rgb.resize((size_t) s.w * oh * 3);
        resample_y(s.rgb.data(), d.rgb.data(), s.w, oh, taps(s.h, oh));
    } else {
        d.rgb = s.rgb;
    }
    return d;
}

Image resize_bicubic_to(const Image& src, int w, int h) { return resample(src, w, h, detail::make_taps); }

Image to_canvas(const Image& src, Size target) { return resize_bicubic_to(src, target.w, target.h); }

void normalize_planar(const Image& c, std::vector<float>& out) {
    const size_t n = (size_t) c.w * c.h;
    out.resize(n * 3);
    for (size_t i = 0; i < n; ++i)
        for (int ch = 0; ch < 3; ++ch) out[ch * n + i] = ((float) c.rgb[i * 3 + ch] - 127.5f) / 127.5f;
}

void patchify(const std::vector<float>& planar, Size canvas, const Geometry& g, std::vector<float>& out) {
    const int P = g.patch, gx = canvas.w / P, gy = canvas.h / P, m = g.merge;
    const size_t plane = (size_t) canvas.w * canvas.h, row = (size_t) 3 * P * P;
    out.resize((size_t) gx * gy * row);
    size_t n = 0;
    for (int yb = 0; yb < gy; yb += m)
        for (int xb = 0; xb < gx; xb += m)
            for (int dy = 0; dy < m; ++dy)
                for (int dx = 0; dx < m; ++dx, ++n) {
                    float* d = &out[n * row];
                    for (int c = 0; c < 3; ++c)
                        for (int ky = 0; ky < P; ++ky)
                            std::copy_n(&planar[c * plane + (size_t) ((yb + dy) * P + ky) * canvas.w + (xb + dx) * P], P,
                                        d + ((size_t) c * P + ky) * P);
                }
}

Size padded_canvas(int w, int h, const Geometry& g) {
    const int f = g.patch * g.merge;
    return {(w + f - 1) / f * f, (h + f - 1) / f * f};
}

void patchify_padded(const Image& img, const Geometry& g, const float mean[3], const float std[3], std::vector<float>& out) {
    const Size canvas = padded_canvas(img.w, img.h, g);
    const int P = g.patch, gx = canvas.w / P, gy = canvas.h / P, m = g.merge;
    const size_t row = (size_t) 3 * P * P;
    // round to nearest even bf16, as the device's __float2bfloat16_rn (no NaN reaches here)
    const auto bf16 = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        std::memcpy(&f, &u, 4);
        return f;
    };
    float cm[3], cs[3];
    for (int c = 0; c < 3; ++c) { cm[c] = bf16(kClipMean[c]); cs[c] = bf16(kClipStd[c]); }
    out.resize((size_t) gx * gy * row);
    size_t n = 0;
    for (int yb = 0; yb < gy; yb += m)
        for (int xb = 0; xb < gx; xb += m)
            for (int dy = 0; dy < m; ++dy)
                for (int dx = 0; dx < m; ++dx, ++n) {
                    float* d = &out[n * row];
                    for (int c = 0; c < 3; ++c)
                        for (int ky = 0; ky < P; ++ky)
                            for (int kx = 0; kx < P; ++kx) {
                                const int X = (xb + dx) * P + kx, Y = (yb + dy) * P + ky;
                                const float v = X < img.w && Y < img.h ? (float) img.rgb[((size_t) Y * img.w + X) * 3 + c] : -1.0f;
                                const float x = bf16((v / 255.0f - kClipMean[c]) / kClipStd[c]);
                                d[((size_t) c * P + ky) * P + kx] = bf16((x * cs[c] + cm[c] - mean[c]) / std[c]);
                            }
                }
}

}  // namespace basalt::vision
