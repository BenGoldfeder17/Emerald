// tests/platform/no_memory_left_video.cpp - frames through the threads that convert a video's frames, for
// no_memory_left_test: the class is video.cpp's own, so the file is taken in whole. FFmpeg is not needed: the converter's
// first call into it runs `before_it_fails` on the converter's thread and refuses the frame.
#include "vision/video.cpp"

namespace {
void (*g_before)() = nullptr;
}

std::string convert_a_frame(void (*before_it_fails)(), int frames) {
    using namespace basalt::vision;
    g_before = before_it_fails;
    Ffmpeg f;
    f.av_frame_free = [](ff::AVFrame** at) { *at = nullptr; };
    f.sws_getContext = [](int, int, int, int, int, int, int, ff::SwsFilter*, ff::SwsFilter*, const double*) -> ff::SwsContext* {
        g_before();
        return nullptr;
    };
    alignas(16) static unsigned char frame[1024] = {};
    const int size = 4, format = 2;   // (a format that is not split into planes first)
    std::memcpy(frame + ff::kFrameWidth, &size, sizeof size);
    std::memcpy(frame + ff::kFrameHeight, &size, sizeof size);
    std::memcpy(frame + ff::kFrameFormat, &format, sizeof format);
    const VideoOptions o;
    Video out;
    Converters threads(f, ff::kAbiRows[0], o, out, frames);
    threads.start();
    for (int i = 0; i < frames; ++i) threads.push(reinterpret_cast<ff::AVFrame*>(frame), 0, 0, 0, {});
    return threads.finish();
}
