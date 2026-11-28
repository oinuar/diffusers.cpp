#include "Qwen3VLImageProcessor.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {

// Python's round() on a non-negative double: the nearest integer, ties
// to even (the reference smart_resize's `round(height / factor)`).
int64_t round_half_to_even(double x) {
    int64_t i = static_cast<int64_t>(std::floor(x));
    double frac = x - static_cast<double>(i);

    if (frac < 0.5)
        return i;

    if (frac > 0.5)
        return i + 1;

    // frac is exactly 0.5: to the even neighbour.
    return (i % 2 == 0) ? i : i + 1;
}

// The reference's per-pixel rescale + normalize chain (the Qwen2-VL
// image processor's numpy path, as run by the MiniMax-H3 pipeline):
// the uint8 value is upcast to float64, scaled by 1 / 255, downcast
// to float32, then (x - mean) / std in float32.
float rescale_normalize(uint8_t v, float mean, float std) {
    float x = static_cast<float>(static_cast<double>(v) * (1.0 / 255.0));
    return (x - mean) / std;
}

// One uint8 RGB frame as a channels-first float32 frame,
// (3 * height * width), rescaled and normalized.
std::vector<float> normalize_frame(const Image& frame, const Qwen3VLImageProcessor::Config& config) {
    const size_t c = frame.channels();
    const size_t h = frame.height();
    const size_t w = frame.width();

    if (c != 3)
        throw std::invalid_argument(
            "Qwen3VLImageProcessor: expected an RGB frame, got " + std::to_string(c) + " channels");

    std::vector<float> out(c * h * w);

    for (size_t ch = 0; ch < c; ++ch)
        for (size_t i = 0; i < h * w; ++i)
            out[ch * h * w + i] = rescale_normalize(
                frame.pixels()[i * c + ch],
                config.image_mean[ch],
                config.image_std[ch]);

    return out;
}

}

std::pair<int64_t, int64_t> Qwen3VLImageProcessor::smart_resize(
    int64_t height,
    int64_t width,
    int64_t factor,
    int64_t min_pixels,
    int64_t max_pixels)
{
    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0)
        throw std::invalid_argument(
            "absolute aspect ratio must be smaller than 200, got " +
            std::to_string(static_cast<double>(std::max(height, width)) / std::min(height, width)));

    int64_t h_bar = round_half_to_even(static_cast<double>(height) / factor) * factor;
    int64_t w_bar = round_half_to_even(static_cast<double>(width) / factor) * factor;

    if (h_bar * w_bar > max_pixels) {
        double beta = std::sqrt(static_cast<double>(height) * width / max_pixels);
        h_bar = std::max(factor, static_cast<int64_t>(std::floor(static_cast<double>(height) / beta / factor)) * factor);
        w_bar = std::max(factor, static_cast<int64_t>(std::floor(static_cast<double>(width) / beta / factor)) * factor);
    }
    else if (h_bar * w_bar < min_pixels) {
        double beta = std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
        h_bar = static_cast<int64_t>(std::ceil(static_cast<double>(height) * beta / factor)) * factor;
        w_bar = static_cast<int64_t>(std::ceil(static_cast<double>(width) * beta / factor)) * factor;
    }

    return {h_bar, w_bar};
}

std::pair<int64_t, int64_t> Qwen3VLImageProcessor::smart_resize_video(
    int64_t num_frames,
    int64_t height,
    int64_t width,
    int64_t temporal_factor,
    int64_t factor,
    int64_t min_pixels,
    int64_t max_pixels)
{
    if (num_frames < temporal_factor)
        throw std::invalid_argument(
            "t:" + std::to_string(num_frames) +
            " must be larger than temporal_factor:" + std::to_string(temporal_factor));

    if (height < factor || width < factor) {
        double scale = std::max(static_cast<double>(factor) / height, static_cast<double>(factor) / width);
        height = static_cast<int64_t>(height * scale);
        width = static_cast<int64_t>(width * scale);
    }

    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0)
        throw std::invalid_argument(
            "absolute aspect ratio must be smaller than 200, got " +
            std::to_string(static_cast<double>(std::max(height, width)) / std::min(height, width)));

    int64_t h_bar = round_half_to_even(static_cast<double>(height) / factor) * factor;
    int64_t w_bar = round_half_to_even(static_cast<double>(width) / factor) * factor;
    int64_t t_bar = round_half_to_even(static_cast<double>(num_frames) / temporal_factor) * temporal_factor;

    if (t_bar * h_bar * w_bar > max_pixels) {
        double beta = std::sqrt(static_cast<double>(num_frames) * height * width / max_pixels);
        h_bar = std::max(factor, static_cast<int64_t>(std::floor(static_cast<double>(height) / beta / factor)) * factor);
        w_bar = std::max(factor, static_cast<int64_t>(std::floor(static_cast<double>(width) / beta / factor)) * factor);
    }
    else if (t_bar * h_bar * w_bar < min_pixels) {
        double beta = std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(num_frames) * height * width));
        h_bar = static_cast<int64_t>(std::ceil(static_cast<double>(height) * beta / factor)) * factor;
        w_bar = static_cast<int64_t>(std::ceil(static_cast<double>(width) * beta / factor)) * factor;
    }

    return {h_bar, w_bar};
}

Qwen3VLImageProcessor::VisionInput Qwen3VLImageProcessor::preprocess_image(
    const Image& image,
    const Config& config)
{
    VisionInput result;

    const int64_t factor = config.patch_size * config.merge_size;
    auto [h_bar, w_bar] = smart_resize(image.height(), image.width(), factor, config.min_pixels, config.max_pixels);

    if (h_bar <= 0 || w_bar <= 0 || h_bar % config.patch_size != 0 || w_bar % config.patch_size != 0)
        throw std::invalid_argument(
            "Qwen3VLImageProcessor: smart-resized canvas " + std::to_string(h_bar) + "x" +
            std::to_string(w_bar) + " is not a positive multiple of the patch size");

    // The reference resizes with a bicubic resampler; the identity
    // (the test regime, a canvas equal to the input size) is a plain
    // pass-through, and the non-identity case goes through
    // Image::resize (see the task 15 notes on the filter choice).
    std::vector<float> frame;

    if (static_cast<int64_t>(image.height()) != h_bar || static_cast<int64_t>(image.width()) != w_bar) {
        Image canvas = image.resize(static_cast<size_t>(w_bar), static_cast<size_t>(h_bar));
        frame = normalize_frame(canvas, config);
    }
    else
        frame = normalize_frame(image, config);

    const int64_t p = config.patch_size;
    const int64_t m = config.merge_size;
    const int64_t tp = config.temporal_patch_size;
    const int64_t gh = h_bar / p;
    const int64_t gw = w_bar / p;

    const int64_t dim = 3 * tp * p * p;
    const int64_t rows = gh * gw;

    const size_t offset = result.pixel_values.size();
    result.pixel_values.resize(offset + rows * dim);
    float* pv = result.pixel_values.data() + offset;

    // The Qwen3-VL patch-embed layout: the rows are
    // (grid_h / merge, grid_w / merge, merge, merge), and within a row
    // (channel, temporal, patch row, patch column), the temporal dim
    // of a single image duplicated.
    for (int64_t g2y = 0; g2y < gh / m; ++g2y)
        for (int64_t g2x = 0; g2x < gw / m; ++g2x)
            for (int64_t mh = 0; mh < m; ++mh)
                for (int64_t mw = 0; mw < m; ++mw) {
                    const int64_t row = (g2y * (gw / m) + g2x) * (m * m) + mh * m + mw;
                    const int64_t y0 = (g2y * m + mh) * p;
                    const int64_t x0 = (g2x * m + mw) * p;
                    float* dst = pv + row * dim;

                    for (int64_t c = 0; c < 3; ++c)
                        for (int64_t t = 0; t < tp; ++t)
                            for (int64_t py = 0; py < p; ++py)
                                for (int64_t px = 0; px < p; ++px)
                                    *dst++ = frame[(c * h_bar + y0 + py) * w_bar + x0 + px];
                }

    result.grid_thw.push_back({1, gh, gw});

    return result;
}

Qwen3VLImageProcessor::VisionInput Qwen3VLImageProcessor::preprocess_images(
    const std::vector<Image>& images,
    const Config& config)
{
    if (images.empty())
        throw std::invalid_argument("Qwen3VLImageProcessor: no images");

    VisionInput result;

    for (const auto& image : images) {
        auto one = preprocess_image(image, config);
        result.pixel_values.insert(result.pixel_values.end(), one.pixel_values.begin(), one.pixel_values.end());
        result.grid_thw.insert(result.grid_thw.end(), one.grid_thw.begin(), one.grid_thw.end());
    }

    return result;
}

Qwen3VLImageProcessor::VisionInput Qwen3VLImageProcessor::preprocess_video(
    const std::vector<Image>& frames,
    const Config& config)
{
    if (frames.empty())
        throw std::invalid_argument("Qwen3VLImageProcessor: no frames");

    const int64_t f0 = static_cast<int64_t>(frames[0].height());
    const int64_t w0 = static_cast<int64_t>(frames[0].width());

    for (const auto& frame : frames)
        if (static_cast<int64_t>(frame.height()) != f0 || static_cast<int64_t>(frame.width()) != w0)
            throw std::invalid_argument("Qwen3VLImageProcessor: the frame stack must share one canvas");

    const int64_t f = static_cast<int64_t>(frames.size());
    const int64_t factor = config.patch_size * config.merge_size;
    auto [h_bar, w_bar] = smart_resize_video(
        f,
        f0,
        w0,
        config.temporal_patch_size,
        factor,
        config.video_min_pixels,
        config.video_max_pixels);

    if (h_bar <= 0 || w_bar <= 0 || h_bar % config.patch_size != 0 || w_bar % config.patch_size != 0)
        throw std::invalid_argument(
            "Qwen3VLImageProcessor: smart-resized canvas " + std::to_string(h_bar) + "x" +
            std::to_string(w_bar) + " is not a positive multiple of the patch size");

    const bool resized = f0 != h_bar || w0 != w_bar;

    // The reference pads the frame count to a multiple of
    // temporal_patch_size by repeating the last frame.
    const int64_t tp = config.temporal_patch_size;
    const int64_t f_padded = f + (tp - f % tp) % tp;
    const int64_t grid_t = f_padded / tp;

    // The identity (the test regime, a canvas equal to the frame size)
    // is a plain pass-through, and the non-identity case goes through
    // Image::resize (see the task 15 notes on the filter choice).
    std::vector<std::vector<float>> frame_pixels;
    frame_pixels.reserve(f);

    for (int64_t i = 0; i < f; ++i) {
        if (resized) {
            Image canvas = frames[i].resize(static_cast<size_t>(w_bar), static_cast<size_t>(h_bar));
            frame_pixels.push_back(normalize_frame(canvas, config));
        }
        else
            frame_pixels.push_back(normalize_frame(frames[i], config));
    }

    const int64_t p = config.patch_size;
    const int64_t m = config.merge_size;
    const int64_t gh = h_bar / p;
    const int64_t gw = w_bar / p;

    VisionInput result;

    const int64_t dim = 3 * tp * p * p;
    const int64_t rows = grid_t * gh * gw;

    const size_t offset = result.pixel_values.size();
    result.pixel_values.resize(offset + rows * dim);
    float* pv = result.pixel_values.data() + offset;

    // The Qwen3-VL video patchify layout: the rows are
    // (grid_t, grid_h / merge, grid_w / merge, merge, merge), and
    // within a row (channel, temporal, patch row, patch column), the
    // temporal slots of the t-th row holding frames t * tp .. t * tp
    // + tp - 1 (the padded ones repeating the last frame).
    for (int64_t t = 0; t < grid_t; ++t)
        for (int64_t g2y = 0; g2y < gh / m; ++g2y)
            for (int64_t g2x = 0; g2x < gw / m; ++g2x)
                for (int64_t mh = 0; mh < m; ++mh)
                    for (int64_t mw = 0; mw < m; ++mw) {
                        const int64_t row = ((t * (gh / m) + g2y) * (gw / m) + g2x) * (m * m) + mh * m + mw;
                        const int64_t y0 = (g2y * m + mh) * p;
                        const int64_t x0 = (g2x * m + mw) * p;
                        float* dst = pv + row * dim;

                        for (int64_t c = 0; c < 3; ++c)
                            for (int64_t k = 0; k < tp; ++k)
                                for (int64_t py = 0; py < p; ++py)
                                    for (int64_t px = 0; px < p; ++px) {
                                        const int64_t fi = std::min(t * tp + k, f - 1);
                                        *dst++ = frame_pixels[fi][(c * h_bar + y0 + py) * w_bar + x0 + px];
                                    }
                    }

    result.grid_thw.push_back({grid_t, gh, gw});

    return result;
}

std::vector<int32_t> Qwen3VLImageProcessor::create_mm_token_type_ids(
    const std::vector<int32_t>& token_ids,
    int32_t image_token_id,
    int32_t video_token_id)
{
    std::vector<int32_t> out(token_ids.size(), 0);

    for (size_t i = 0; i < token_ids.size(); ++i) {
        if (token_ids[i] == image_token_id)
            out[i] = 1;

        // The reference applies the image, video and audio masks in
        // that order, overwriting; a token that is both image and
        // video is video. Qwen3-VL carries no audio pad, so two masks
        // suffice.
        if (token_ids[i] == video_token_id)
            out[i] = 2;
    }

    return out;
}
