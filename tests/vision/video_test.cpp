// tests/vision/video_test.cpp - video sampling, sizing, timestamps and patches against the reference processor
// (transformers Qwen3VLVideoProcessor, fps 2, 4..768 frames), decoding the committed clip, and refusing files that
// name other files for FFmpeg to open (CPU only).
//
//   video_test <fixture.mp4>                 the rules, then the clip and the refusals when this machine has FFmpeg
//                                            (else skipped)
//   video_test <clip> <reference dir>        parity with a reference dump (meta.txt, frames.u8, pixels.f32)
//
// The reference numbers below come from transformers 5.22.2 with its pyav loader; the clip is tests/data/video/
// synth.mp4 (96x64, 25 frames at 10 fps).
#include "basalt/vision/ffmpeg_api.hpp"
#include "basalt/vision/video.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace basalt::vision;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("video %-66s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

template <class T>
std::string join(const std::vector<T>& v) {
    std::ostringstream s;
    for (size_t i = 0; i < v.size(); ++i) s << (i ? "," : "") << v[i];
    return s.str();
}

// The reference's numbers for a few sources: (frames, fps) -> indices, (frames, w, h) -> canvas.
void rules() {
    const VideoOptions o;
    check(join(sample_indices(25, 10.0, o)) == "0,6,12,18,24", "25 frames at 10 fps sample 5");
    check(join(sample_indices(48, 8.0, o)) == "0,4,9,13,17,21,26,30,34,38,43,47", "48 frames at 8 fps sample 12");
    check(join(sample_indices(240, 337500.0 / 14131.0, o)) ==
              "0,13,25,38,50,63,75,88,101,113,126,138,151,164,176,189,201,214,226,239",
          "240 frames at 23.88 fps sample 20");
    check(join(sample_indices(3, 30.0, o)) == "0,1,2", "a 3-frame clip samples all 3 (the count never passes the total)");
    check(sample_indices(100000, 30.0, o).size() == 768, "a long clip samples max_frames");
    const std::vector<double> ts = group_times({0, 6, 12, 18, 24}, 10.0);
    check(ts.size() == 3 && ts[0] == 0.3 && ts[1] == 1.5 && ts[2] == 2.4, "group times pair the frames, the last one repeated");
    const std::vector<double> t2 = group_times({0, 13, 25, 38}, 337500.0 / 14131.0);
    check(t2.size() == 2 && t2[0] == 0.27215259259259256 && t2[1] == 1.3188933333333333, "group times are the reference's doubles");
    struct Fit { int n, w, h, ow, oh; };
    const Fit fits[] = {
        {5, 96, 64, 96, 64}, {12, 320, 240, 320, 256}, {10, 640, 360, 640, 352}, {20, 720, 358, 704, 352},
        {768, 1920, 1080, 192, 96}, {4, 3840, 2160, 2720, 1536}, {4, 20, 20, 32, 32},
        {1, 1920, 1080, 1920, 1088}, {1, 3840, 2160, 2720, 1536},
    };
    for (const Fit& f : fits) {
        const Size s = fit_video(f.n, f.w, f.h, o);
        check(s.w == f.ow && s.h == f.oh, std::to_string(f.n) + " frames of " + std::to_string(f.w) + "x" + std::to_string(f.h) +
                                              " fit " + std::to_string(f.ow) + "x" + std::to_string(f.oh) + " (got " +
                                              std::to_string(s.w) + "x" + std::to_string(s.h) + ")");
    }
    // an odd frame count is rounded up to whole two-frame groups before the budget check (sizes from transformers 5.26's
    // Qwen3VLVideoProcessor smart_resize with factor 32, min volume 4096)
    struct Budget { int n, w, h, max_tokens, ow, oh; };
    const Budget budgets[] = {
        {5, 1920, 1080, 1000, 768, 416}, {7, 1280, 720, 800, 576, 320}, {3, 640, 480, 300, 448, 320},
        {5, 1920, 1080, 8192, 1920, 1088}, {9, 640, 360, 200, 256, 128},
    };
    for (const Budget& b : budgets) {
        VideoOptions ob = o;
        ob.max_tokens = b.max_tokens;
        ob.group_tokens = 1 << 30;
        const Size s = fit_video(b.n, b.w, b.h, ob);
        check(s.w == b.ow && s.h == b.oh, std::to_string(b.n) + " frames of " + std::to_string(b.w) + "x" + std::to_string(b.h) +
                                              " in " + std::to_string(b.max_tokens) + " tokens fit " + std::to_string(b.ow) + "x" +
                                              std::to_string(b.oh) + " (got " + std::to_string(s.w) + "x" + std::to_string(s.h) + ")");
    }
    check(fit_video(4, 4000, 10, o).w == 0, "an aspect ratio past 200 is refused");
    // the patch row: channel, frame of the pair, row, column; a lone last frame pairs with itself
    const Size c{32, 32};
    std::vector<uint8_t> fr((size_t) 3 * 32 * 32 * 3);
    for (size_t i = 0; i < fr.size(); ++i) fr[i] = (uint8_t) (i * 7 % 251);
    std::vector<float> p;
    patchify_video(fr, 3, c, Geometry{}, p);
    check(p.size() == (size_t) 2 * 4 * 1536, "3 frames of 32x32 make 2 groups of 4 rows of 1536");
    auto px = [&](int f, int y, int x, int ch) { return ((float) fr[(size_t) f * 3072 + ((size_t) y * 32 + x) * 3 + ch] - 127.5f) / 127.5f; };
    check(p[0] == px(0, 0, 0, 0) && p[256] == px(1, 0, 0, 0) && p[512] == px(0, 0, 0, 1) && p[1536 + 17] == px(0, 1, 17, 0),
          "row order: channel, then frame, then pixel; then the next patch in merge order");
    check(p[(size_t) 4 * 1536] == px(2, 0, 0, 0) && p[(size_t) 4 * 1536 + 256] == px(2, 0, 0, 0), "the odd last frame is repeated");
}

// The request line of an encoder process: a path with a space comes quoted, one without as it is.
void request_line() {
    struct Line { const char *line, *video, *output; double fps; int max_frames; };
    const Line good[] = {
        {"ENCV a.vid a.part", "a.vid", "a.part", 2.0, 768},
        {"ENCV a.vid a.part fps=4 max_frames=16", "a.vid", "a.part", 4.0, 16},
        {"ENCV C:\\tmp\\a.vid C:\\tmp\\a.part", "C:\\tmp\\a.vid", "C:\\tmp\\a.part", 2.0, 768},
        {"ENCV \"/tmp/a b/c.vid\" \"/tmp/a b/c.part\" fps=4", "/tmp/a b/c.vid", "/tmp/a b/c.part", 4.0, 768},
        {"ENCV \"C:\\\\a b\\\\c.vid\" a.part", "C:\\a b\\c.vid", "a.part", 2.0, 768},
        {"ENCV a.vid \"a \\\"b\\\".part\" max_frames=8", "a.vid", "a \"b\".part", 2.0, 8},
    };
    for (const Line& g : good) {
        std::string video, output, err;
        VideoOptions o;
        const bool ok = parse_encv(g.line, video, output, o, err);
        check(ok && video == g.video && output == g.output && o.fps == g.fps && o.max_frames == g.max_frames,
              std::string("reads ") + g.line + (err.empty() ? "" : ": " + err));
    }
    for (const char* line : {"ENCV", "ENCV a.vid", "ENCV \"a b.vid\"", "ENCV \"a b.vid a.part", "ENCV \"a.vid\"b a.part",
                             "ENCV \"\" a.part", "ENC a.vid a.part", "ENCV a b.vid a.part", "ENCV a.vid a.part fps=0"}) {
        std::string video, output, err;
        VideoOptions o;
        check(!parse_encv(line, video, output, o, err) && !err.empty(), std::string("refuses ") + line);
    }
}

// Uploads are saved under a name that says nothing of their format, so FFmpeg goes by the content. The clip saved that
// way still decodes. A concatenation script and a DASH manifest, which name a file for FFmpeg to open, are refused: the
// script by the container check, the manifest by it where this FFmpeg has the DASH demuxer, else as unreadable.
void uploads(const std::string& clip) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir = fs::temp_directory_path(ec) /
                         ("basalt_video_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (ec || !fs::create_directories(dir, ec)) { check(false, "a scratch folder for the uploads"); return; }
    auto utf8 = [](const fs::path& p) {   // read_video takes UTF-8
        const std::u8string u = p.u8string();
        return std::string(reinterpret_cast<const char*>(u.data()), u.size());
    };
    auto save = [&](const char* name, const std::string& text) {
        std::ofstream(dir / name, std::ios::binary) << text;
        return utf8(dir / name);
    };
    fs::copy_file(clip, dir / "clip.vid", ec);
    const std::string upload = utf8(dir / "clip.vid");
    const std::string script = save("concat.vid", "ffconcat version 1.0\nfile clip.vid\n");
    const std::string manifest = save("dash.vid",
        "<?xml version=\"1.0\"?>\n<MPD xmlns=\"urn:mpeg:dash:schema:mpd:2011\" type=\"static\" mediaPresentationDuration=\"PT3S\" "
        "minBufferTime=\"PT1S\" profiles=\"urn:mpeg:dash:profile:isoff-on-demand:2011\"><Period><AdaptationSet "
        "mimeType=\"video/mp4\"><Representation id=\"1\" bandwidth=\"1000\" width=\"96\" height=\"64\"><BaseURL>clip.vid"
        "</BaseURL></Representation></AdaptationSet></Period></MPD>\n");
    Video v;
    std::string err;
    check(read_video(upload, VideoOptions{}, v, err) && v.total == 25, "the clip saved as an upload decodes" + (err.empty() ? "" : ": " + err));
    check(video_nvdec_bytes(upload) > 0, "and its NVDEC size is known");
    const std::string refused = "the video is not in a container read here";
    err.clear();
    bool read = read_video(script, VideoOptions{}, v, err);
    check(!read && err.rfind(refused, 0) == 0, "a concatenation script is refused: " + err);
    check(video_nvdec_bytes(script) == -1, "a concatenation script has no NVDEC size");
    err.clear();
    read = read_video(manifest, VideoOptions{}, v, err);
    check(!read, "a DASH manifest is refused: " + err);
    check(video_nvdec_bytes(manifest) == -1, "a DASH manifest has no NVDEC size");
    fs::remove_all(dir, ec);
}

// The clip with the matrix {a, b, c, d} of a phone's track header in place of its own: a pixel stored at (x, y) is shown at
// (a x + c y, b x + d y), moved back into the picture. Every quarter turn, alone and mirrored, comes out as a player shows it.
void turned_clips(const std::string& clip) {
    std::ifstream in(clip, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const size_t head = bytes.find("tkhd");
    Video flat;
    std::string err;
    const bool ready = head != std::string::npos && head + 80 <= bytes.size() && bytes[head + 4] == 0 && read_video(clip, VideoOptions{}, flat, err);
    check(ready, "the clip has a track header to turn" + (err.empty() ? "" : ": " + err));
    if (!ready) return;
    struct Turned { const char* what; int a, b, c, d; };
    const Turned cases[] = {
        {"upright phone clip (a quarter turn to the right)", 0, 1, -1, 0}, {"half a turn", -1, 0, 0, -1},
        {"a quarter turn to the left", 0, -1, 1, 0}, {"mirrored left to right", -1, 0, 0, 1}, {"mirrored top to bottom", 1, 0, 0, -1},
        {"mirrored along one diagonal", 0, 1, 1, 0}, {"mirrored along the other", 0, -1, -1, 0}, {"as stored", 1, 0, 0, 1},
    };
    std::error_code ec;
    const std::filesystem::path file = std::filesystem::temp_directory_path(ec) /
        ("basalt_video_turn_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".mp4");
    const int w = flat.canvas.w, h = flat.canvas.h;
    const size_t frame = (size_t) w * h * 3;
    for (const Turned& t : cases) {
        std::string changed = bytes;
        const int m[4] = {t.a, t.b, t.c, t.d};
        const size_t at[4] = {0, 4, 12, 16};   // a, b, (u), c, d in 16.16, big-endian, 44 bytes past the box's name
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = (uint32_t) (m[i] * 65536);
            for (int k = 0; k < 4; ++k) changed[head + 44 + at[i] + (size_t) k] = (char) (v >> (24 - 8 * k));
        }
        std::ofstream(file, std::ios::binary) << changed;
        for (const bool source_size : {false, true}) {
            VideoOptions o;
            o.source_size = source_size;
            Video v;
            err.clear();
            const bool read = read_video(file.string(), o, v, err);
            const Size want = t.a != 0 ? Size{w, h} : Size{h, w};
            bool same = read && v.canvas.w == want.w && v.canvas.h == want.h && v.src_w == want.w && v.src_h == want.h &&
                        v.indices == flat.indices && v.frames.size() == flat.frames.size();
            for (size_t f = 0; same && f < v.indices.size(); ++f)
                for (int y = 0; same && y < h; ++y)
                    for (int x = 0; same && x < w; ++x) {
                        const int X = t.a * x + t.c * y + (t.a < 0 ? w - 1 : t.c < 0 ? h - 1 : 0);
                        const int Y = t.b * x + t.d * y + (t.b < 0 ? w - 1 : t.d < 0 ? h - 1 : 0);
                        for (int c = 0; c < 3; ++c)
                            same = same && v.frames[f * frame + ((size_t) Y * want.w + X) * 3 + c] == flat.frames[f * frame + ((size_t) y * w + x) * 3 + c];
                    }
            check(same, std::string(t.what) + (source_size ? ", at its own size" : "") + " (" + std::to_string(v.canvas.w) + "x" +
                            std::to_string(v.canvas.h) + ")" + (err.empty() ? "" : ": " + err));
        }
    }
    std::filesystem::remove(file, ec);
}

void fixture(const std::string& clip) {
    std::string why;
    if (ffmpeg(why) == nullptr) {
        std::printf("video: no FFmpeg here (%s); the clip is not decoded\n", why.c_str());
        return;
    }
    Video v;
    std::string err;
    check(read_video(clip, VideoOptions{}, v, err), "the clip decodes" + (err.empty() ? "" : ": " + err));
    check(v.total == 25 && v.fps == 10.0, "25 frames at 10 fps");
    check(join(v.indices) == "0,6,12,18,24" && v.canvas.w == 96 && v.canvas.h == 64 && v.groups() == 3,
          "5 frames sampled onto a 96x64 canvas, 3 groups");
    // what the reference decoded (PyAV, rgb24): every channel's sum over the five frames; one step per pixel at most
    const long long want[3] = {1572831, 1479227, 1484999};
    long long got[3] = {0, 0, 0};
    for (size_t i = 0; i < v.frames.size(); ++i) got[i % 3] += v.frames[i];
    const long long px = (long long) v.frames.size() / 3;
    // swscale's Arm conversion to RGB rounds where x86's cuts off: measured with FFmpeg 8.1 and 9.1, a channel's mean is up
    // to 0.32 of a step above the reference, which was decoded on x86 (the exact conversion is 0.51 above it)
#if defined(_M_ARM64) || defined(__aarch64__)
    const long long most = px * 2 / 5;
#else
    const long long most = px / 50;
#endif
    bool close = true;
    for (int c = 0; c < 3; ++c) close &= std::llabs(got[c] - want[c]) <= most;
    check(close, "the decoded pixels are the reference's (channel sums " + std::to_string(got[0]) + "," +
                     std::to_string(got[1]) + "," + std::to_string(got[2]) + ")");
    Video bad;
    check(!read_video(clip + ".missing", VideoOptions{}, bad, err) && !err.empty(), "a missing file is refused with a reason");
    check(read_video(clip, VideoOptions{}, v, err) && v.groups() == 3 && err.empty(), "the clip decodes after a refusal left its reason");
    uploads(clip);
    turned_clips(clip);
    // Two 3 s browser recordings beside it: no frame count and no frame rate, and in the second no length either. Their
    // frames are counted and the rate is what their times say.
    for (const char* name : {"recording.webm", "recording_slices.webm"}) {
        const std::string rec = clip.substr(0, clip.find_last_of("/\\") + 1) + name;
        err.clear();
        const bool decoded = read_video(rec, VideoOptions{}, v, err);
        check(decoded, std::string(name) + " decodes" + (err.empty() ? "" : ": " + err));
        if (!decoded) continue;
        const std::vector<double> t = group_times(v.indices, v.fps);
        check(v.total > 60 && v.total < 110 && v.fps > 20 && v.fps < 35, std::string(name) + ": " + std::to_string(v.total) + " frames at " + std::to_string(v.fps));
        check(v.groups() == 3 && v.indices.back() == v.total - 1 && t.back() > 2.5 && t.back() < 3.3, std::string(name) + ": sampled to its end");
        VideoOptions two;
        two.max_seconds = 2;
        const bool refused = !read_video(rec, two, bad, err);
        check(refused && err.find("the limit is 2 s") != std::string::npos, std::string(name) + " is refused past the length limit: " + err);
    }
}

// Parity with a reference dump: sampling and canvas exact, pixels within one uint8 step after normalisation.
int parity(const std::string& clip, const std::string& dir) {
    std::ifstream mt(dir + "/meta.txt");
    int64_t total = 0, n = 0;
    double fps = 0;
    int gt = 0, gh = 0, gw = 0, fh = 0, fw = 0;
    mt >> total >> fps >> n;
    std::vector<int64_t> idx((size_t) n);
    for (auto& x : idx) mt >> x;
    std::vector<double> ts;
    mt >> gt >> gh >> gw >> fh >> fw;
    ts.resize((size_t) gt);
    for (auto& x : ts) mt >> x;
    if (!mt) { std::fprintf(stderr, "cannot read %s/meta.txt\n", dir.c_str()); return 2; }
    Video v;
    std::string err;
    check(read_video(clip, VideoOptions{}, v, err), "decodes " + clip + (err.empty() ? "" : ": " + err));
    check(v.total == total && v.fps == fps, "total and fps as the reference");
    check(v.indices == idx, "sampled indices as the reference");
    check(v.canvas.w == gw * 16 && v.canvas.h == gh * 16 && v.groups() == gt, "canvas and groups as the reference");
    check(group_times(v.indices, v.fps) == ts, "group times as the reference");
    std::vector<float> ref((size_t) gt * gh * gw * 1536);
    std::ifstream pf(dir + "/pixels.f32", std::ios::binary);
    pf.read((char*) ref.data(), (std::streamsize) (ref.size() * 4));
    std::vector<uint8_t> frames((size_t) n * fh * fw * 3);
    std::ifstream ff(dir + "/frames.u8", std::ios::binary);
    ff.read((char*) frames.data(), (std::streamsize) frames.size());
    auto compare = [&](const std::vector<float>& got, const char* what) {
        double mx = 0;
        size_t over = 0, off = 0;
        for (size_t i = 0; i < ref.size() && i < got.size(); ++i) {
            const double d = std::fabs((double) got[i] - ref[i]);
            mx = std::max(mx, d);
            off += d > 1e-6;
            over += d > 1.0 / 127.5 + 1e-6;
        }
        std::printf("video parity %s: %s max |diff| %.6f (%.2f steps), %zu of %zu values differ, %zu past one step\n",
                    clip.c_str(), what, mx, mx * 127.5, off, ref.size(), over);
        check(got.size() == ref.size(), std::string(what) + ": as many values as the reference");
    };
    std::vector<float> p;
    patchify_video(v.frames, (int) v.indices.size(), v.canvas, Geometry{}, p);
    compare(p, "decoded here");
    // the reference's own decoded frames through the resize and patches: the resize alone
    std::vector<uint8_t> canv;
    for (int64_t i = 0; i < n; ++i) {
        Image im{fw, fh, std::vector<uint8_t>(frames.begin() + i * fw * fh * 3, frames.begin() + (i + 1) * fw * fh * 3)};
        const Image c = video_frame_to_canvas(im, v.canvas);
        canv.insert(canv.end(), c.rgb.begin(), c.rgb.end());
    }
    patchify_video(canv, (int) n, v.canvas, Geometry{}, p);
    compare(p, "reference frames");
    return failures ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3) return parity(argv[1], argv[2]);
    rules();
    request_line();
    if (argc >= 2) fixture(argv[1]);
    return failures ? 1 : 0;
}
