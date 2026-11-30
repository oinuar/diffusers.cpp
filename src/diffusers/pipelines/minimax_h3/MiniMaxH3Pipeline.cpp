#include "diffusers/pipelines/minimax_h3/MiniMaxH3Pipeline.hpp"
#include "diffusers/models/autoencoders/minimax_h3/AutoencoderKLMiniMaxH3.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/AutoencoderKLMiniMaxH3Audio.hpp"
#include "diffusers/schedulers/scheduling_minimax_h3/MiniMaxH3Scheduler.hpp"
#include "diffusers/schedulers/Schedule.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLModel.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextConfig.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionConfig.hpp"
#include "nn/RethrowVisitor.hpp"
#include "ggml/GGUFLoaderVisitor.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include <stdexcept>
#include <limits>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

namespace {

// Python's round(): round half to even. The canvas and audio-latent
// arithmetic in the reference relies on it, so the port reproduces it
// exactly (the inputs are non-negative, so no sign handling is needed).
int64_t py_round(double x) {
    double fl = std::floor(x);
    double fr = x - fl;

    if (fr < 0.5)
        return (int64_t)fl;
    if (fr > 0.5)
        return (int64_t)(fl + 1.0);

    int64_t ifl = (int64_t)fl;
    return (ifl % 2 == 0) ? ifl : ifl + 1;
}

// The rotary grid constants (before_denoise.py).
constexpr double kRopeSpatialScale = 32.0;
constexpr double kRopeFrameRescale = 5.0 / 3.0;
constexpr int64_t kFramesPerLatent[5] = {1, 4, 4, 4, 4};

// The Qwen3-VL vision tokens (the tokenizer's added tokens), the
// fl2va presentation's vision block delimiters and pads.
constexpr const char* kVisionStart = "<|vision_start|>";
constexpr const char* kImagePad = "<|image_pad|>";
constexpr const char* kVisionEnd = "<|vision_end|>";

// _spatial_position_grid: one aspect-normalized spatial rotary axis,
// built with numpy's linspace (endpoint=False), which is
// start + arange(num) * (stop - start) / num in float64.
std::vector<double> spatial_position_grid(int64_t dim, int64_t patch, double sqrt_area) {
    int64_t num = dim / patch;
    double ratio = (double)dim / sqrt_area;
    double left = (1.0 - ratio) / 2.0;
    double stop = left + ratio;
    double delta = stop - left;
    double step = delta / (double)num;

    std::vector<double> grid((size_t)num);
    for (int64_t i = 0; i < num; ++i)
        grid[(size_t)i] = ((double)i * step + left) * kRopeSpatialScale;
    return grid;
}

// _temporal_position_grid: the rotary time of every latent frame, with
// the non-uniform 5/3 * (1, 4, 4, 4, 4) spacing. The cumsum is
// sequential (torch's float64 cumsum).
std::vector<double> temporal_position_grid(int64_t num_latent_frames, double origin) {
    std::vector<double> spans((size_t)num_latent_frames);
    for (int64_t i = 0; i < num_latent_frames; ++i)
        spans[(size_t)i] = kRopeFrameRescale * (double)kFramesPerLatent[i % 5];

    std::vector<double> temporal((size_t)num_latent_frames);
    temporal[0] = origin;
    double running = 0.0;
    for (int64_t k = 1; k < num_latent_frames; ++k) {
        running += spans[(size_t)(k - 1)];
        temporal[(size_t)k] = origin + running;
    }
    return temporal;
}

template <typename T>
void read(const json& j, const char* key, T& value) {
    if (!j.contains(key) || j[key].is_null())
        return;

    value = j[key].get<T>();
}

// The sigma shift a scheduler subfolder's scheduler_config.json
// configures (model_index.json points at scheduler/ and
// audio_scheduler/); the MiniMaxH3Scheduler defaults (12.0 video /
// 3.0 audio) stand in when the file or the key is absent.
float scheduler_shift(const std::filesystem::path& path, float default_shift) {
    std::ifstream file(path / "scheduler_config.json");
    if (!file.is_open())
        return default_shift;

    json j;
    file >> j;

    float shift = default_shift;
    read(j, "shift", shift);
    return shift;
}

// numpy 2.x's float64 `pairwise_sum` (numpy_core/src/umath/loops_util.h),
// which is the exact kernel of numpy's float64 reduction: the
// 8-accumulator unroll under 128 elements, halving above it. The port
// is bit-exact (verified against numpy 2.5.4 on random arrays), which
// the `last` keyframe anchor's time reduction needs.
double numpy_pairwise_sum(const double* a, int64_t n) {
    if (n < 8) {
        double res = 0.0;
        for (int64_t i = 0; i < n; ++i)
            res += a[i];
        return res;
    }
    if (n < 128) {
        double r0 = 0.0, r1 = 0.0, r2 = 0.0, r3 = 0.0, r4 = 0.0, r5 = 0.0, r6 = 0.0, r7 = 0.0;
        for (int64_t i = 0; i < n - (n % 8); i += 8) {
            r0 += a[i + 0];
            r1 += a[i + 1];
            r2 += a[i + 2];
            r3 += a[i + 3];
            r4 += a[i + 4];
            r5 += a[i + 5];
            r6 += a[i + 6];
            r7 += a[i + 7];
        }
        // accumulate now to avoid stack spills for single peel loop
        double res = (r0 + r1) + (r2 + r3) + (r4 + r5) + (r6 + r7);
        for (int64_t i = n - (n % 8); i < n; ++i)
            res += a[i];
        return res;
    }
    // divide by two but avoid non-multiples of unroll factor
    int64_t n2 = n / 2;
    n2 -= n2 % 8;
    return numpy_pairwise_sum(a, n2) + numpy_pairwise_sum(a + n2, n - n2);
}

// The Qwen3-VL video pad token (the ref2va presentation's per-block
// pad; the tokenizer's added token, like the image pad's).
constexpr const char* kVideoPad = "<|video_pad|>";

// resolve_canvas_size: a display aspect ratio onto a MiniMax-H3
// canvas - the short edge starts at short_edge, the area is capped
// at max_pixels, both axes round to the nearest canvas_multiple
// (Python's round, half to even). Only the ratio of the two
// arguments matters; the released checkpoint's trained window (1:4
// to 4:1) bounds it.
std::pair<int64_t, int64_t> resolve_canvas(
    double aspect_width,
    double aspect_height,
    int64_t canvas_multiple,
    int64_t canvas_short_edge,
    int64_t canvas_max_pixels)
{
    if (aspect_width <= 0.0 || aspect_height <= 0.0)
        throw std::invalid_argument("MiniMaxH3Pipeline: the aspect ratio must be positive");

    double ratio = aspect_width / aspect_height;
    if (!(0.25 <= ratio && ratio <= 4.0))
        throw std::invalid_argument("MiniMaxH3Pipeline: the aspect ratio must be between 1:4 and 4:1");

    double w, h;
    if (ratio >= 1.0) {
        w = (double)canvas_short_edge * ratio;
        h = (double)canvas_short_edge;
    } else {
        w = (double)canvas_short_edge;
        h = (double)canvas_short_edge / ratio;
    }

    double area = w * h;
    if (area > (double)canvas_max_pixels) {
        // The reference's `** 0.5`, which CPython evaluates with
        // libm's pow; std::sqrt can differ in the last ulp from it.
        double scale = std::pow((double)canvas_max_pixels / area, 0.5);
        w *= scale;
        h *= scale;
    }

    int64_t height = std::max<int64_t>(canvas_multiple, py_round(h / (double)canvas_multiple) * canvas_multiple);
    int64_t width = std::max<int64_t>(canvas_multiple, py_round(w / (double)canvas_multiple) * canvas_multiple);
    return {height, width};
}

// _frame_position_grid: the (h, w) rotary coordinates of one latent
// frame, row-major - the height grid on the first axis, the width
// grid on the second - and the width grid the frame was built from
// (the audio rows pin to its two extremes).
std::pair<std::vector<double>, std::vector<double>> frame_position_grid(
    int64_t latent_height,
    int64_t latent_width,
    int64_t patch_h,
    int64_t patch_w)
{
    double sqrt_area = std::sqrt((double)latent_height * (double)latent_width);
    auto height_grid = spatial_position_grid(latent_height, patch_h, sqrt_area);
    auto width_grid = spatial_position_grid(latent_width, patch_w, sqrt_area);

    std::vector<double> grid(height_grid.size() * width_grid.size() * 2);
    for (size_t h = 0; h < height_grid.size(); ++h)
        for (size_t w = 0; w < width_grid.size(); ++w) {
            grid[(h * width_grid.size() + w) * 2 + 0] = height_grid[h];
            grid[(h * width_grid.size() + w) * 2 + 1] = width_grid[w];
        }
    return {std::move(grid), std::move(width_grid)};
}

// _fill_audio_positions: the channel-major audio rows' rotary
// coordinates - one unit per latent on the rotary clock, zero on the
// (unused) height axis, pinned to the width grid's two extremes per
// channel.
void fill_audio_positions(
    std::vector<double>& position_ids,
    int64_t start,
    int64_t num_audio_latents,
    double rotary_time,
    const std::vector<double>& width_grid,
    int64_t audio_channels)
{
    for (int64_t c = 0; c < audio_channels; ++c)
        for (int64_t a = 0; a < num_audio_latents; ++a) {
            int64_t row = start + c * num_audio_latents + a;
            position_ids[(size_t)row * 3 + 0] = rotary_time + (double)a;
            position_ids[(size_t)row * 3 + 2] = (c == 0) ? width_grid[0] : width_grid.back();
        }
}

}

MiniMaxH3Pipeline::RequestResolution MiniMaxH3Pipeline::resolve_request(
    int64_t height,
    int64_t width,
    int64_t num_frames,
    int64_t canvas_multiple,
    int64_t canvas_short_edge,
    int64_t canvas_max_pixels,
    int64_t frames_per_chunk,
    int64_t latents_per_chunk,
    int64_t vae_spatial_compression_ratio,
    std::pair<int64_t, int64_t> aspect,
    float fps,
    float min_duration,
    float max_duration,
    int64_t audio_latents_per_second
) {
    RequestResolution res;
    double f_fps = (double)fps;
    double f_min = (double)min_duration;
    double f_max = (double)max_duration;

    // 1. The pixel canvas.
    if (height == 0 || width == 0) {
        // The aspect ratio to generate on: the pipeline's own 16:9 for
        // the t2va path, the first keyframe's (width, height) for fl2va
        // (the reference's resolve_canvas_size(*keyframes[0].size, ...)).
        auto [h, w] = resolve_canvas(
            (double)aspect.first,
            (double)aspect.second,
            canvas_multiple,
            canvas_short_edge,
            canvas_max_pixels);
        res.height = h;
        res.width = w;
    } else {
        if (height % canvas_multiple != 0 || width % canvas_multiple != 0)
            throw std::invalid_argument(
                "MiniMaxH3Pipeline: height and width must be multiples of "
                + std::to_string(canvas_multiple));
        res.height = height;
        res.width = width;
    }

    // 2. The frame count, snapped to the VAE's chunkable form and
    //    checked against the duration window (on the aligned count).
    if (num_frames < 1)
        throw std::invalid_argument("MiniMaxH3Pipeline: num_frames must be positive");

    int64_t aligned = num_frames;
    while (aligned % frames_per_chunk != latents_per_chunk)
        aligned += 1;

    double duration = (double)aligned / f_fps;
    if (!(f_min <= duration && duration <= f_max))
        throw std::invalid_argument(
            "MiniMaxH3Pipeline: num_frames out of the duration window");

    res.num_frames = aligned;
    res.num_latent_frames = (aligned - latents_per_chunk) / frames_per_chunk * latents_per_chunk + 2;
    res.latent_height = res.height / vae_spatial_compression_ratio;
    res.latent_width = res.width / vae_spatial_compression_ratio;
    res.num_audio_latents = py_round(((double)aligned / f_fps) * (double)audio_latents_per_second);

    return res;
}

MiniMaxH3Pipeline::Layout MiniMaxH3Pipeline::build_layout(
    int64_t num_text_tokens,
    int64_t num_latent_frames,
    int64_t latent_height,
    int64_t latent_width,
    int64_t num_audio_latents,
    const std::array<int64_t, 3>& patch_size,
    int64_t audio_channels,
    int64_t audio_tag,
    int64_t video_tag,
    int64_t text_tag,
    const std::vector<bool>& keyframe_anchors,
    const std::vector<int32_t>& text_token_tags
) {
    if (!text_token_tags.empty() && (int64_t)text_token_tags.size() != num_text_tokens)
        throw std::invalid_argument("MiniMaxH3Pipeline: build_layout's text token tags must cover the text rows");

    int64_t patch_h = patch_size[1];
    int64_t patch_w = patch_size[2];
    int64_t rows_per_frame = (latent_height / patch_h) * (latent_width / patch_w);
    int64_t num_audio_rows = num_audio_latents * audio_channels;
    int64_t num_video_rows = num_latent_frames * rows_per_frame;
    int64_t num_condition_rows = (int64_t)keyframe_anchors.size() * rows_per_frame;
    // [text | keyframe conditions | target audio | target video].
    int64_t sequence_length = num_text_tokens + num_condition_rows + num_audio_rows + num_video_rows;

    int64_t condition_start = num_text_tokens;
    int64_t audio_start = condition_start + num_condition_rows;
    int64_t video_start = audio_start + num_audio_rows;

    double sqrt_area = std::sqrt((double)latent_height * (double)latent_width);
    auto height_grid = spatial_position_grid(latent_height, patch_h, sqrt_area);
    auto width_grid = spatial_position_grid(latent_width, patch_w, sqrt_area);
    auto temporal = temporal_position_grid(num_latent_frames, (double)num_text_tokens);

    // The "last" anchor's rotary time, the reference's
    // `float(num_text_tokens) + float(spans.sum()) - _ROPE_FRAME_RESCALE`
    // (spans summed by numpy's float64 pairwise summation).
    double last_anchor_time = (double)num_text_tokens;
    if (!keyframe_anchors.empty() && keyframe_anchors.back()) {
        std::vector<double> spans((size_t)num_latent_frames);
        for (int64_t i = 0; i < num_latent_frames; ++i)
            spans[(size_t)i] = kRopeFrameRescale * (double)kFramesPerLatent[i % 5];
        last_anchor_time = (double)num_text_tokens + numpy_pairwise_sum(spans.data(), num_latent_frames) - kRopeFrameRescale;
    }

    Layout layout;
    layout.sequence_length = sequence_length;
    layout.num_video_rows = num_condition_rows + num_video_rows;
    layout.num_condition_video_rows = num_condition_rows;
    layout.num_condition_audio_rows = 0; // fl2va conditions on video alone
    layout.num_audio_rows = num_audio_rows;
    layout.num_text_tokens = num_text_tokens;
    layout.position_ids.assign((size_t)sequence_length * 3, 0.0);
    layout.token_tags.assign((size_t)sequence_length, (int32_t)text_tag);

    // Text rows sit on the time axis at their row index, tagged by the
    // presentation (t2va: text; fl2va: the label and prompt rows text,
    // the vision blocks video).
    for (int64_t i = 0; i < num_text_tokens; ++i) {
        layout.position_ids[(size_t)i * 3 + 0] = (double)i;
        if (!text_token_tags.empty())
            layout.token_tags[(size_t)i] = text_token_tags[(size_t)i];
    }

    // Condition rows: one block of rows per keyframe, anchored in time
    // on the keyframe it represents, on the frame grid's (h, w).
    for (size_t a = 0; a < keyframe_anchors.size(); ++a) {
        double anchor_time = keyframe_anchors[a] ? last_anchor_time : (double)num_text_tokens;
        for (int64_t r = 0; r < rows_per_frame; ++r) {
            int64_t h = r / (latent_width / patch_w);
            int64_t w = r % (latent_width / patch_w);
            int64_t row = condition_start + (int64_t)a * rows_per_frame + r;
            layout.position_ids[(size_t)row * 3 + 0] = anchor_time;
            layout.position_ids[(size_t)row * 3 + 1] = height_grid[(size_t)h];
            layout.position_ids[(size_t)row * 3 + 2] = width_grid[(size_t)w];
            layout.token_tags[(size_t)row] = (int32_t)video_tag;
        }
    }

    // Audio rows are channel-major and share the video's rotary clock:
    // one unit per latent, pinned to the two extremes of the width grid.
    for (int64_t c = 0; c < audio_channels; ++c) {
        for (int64_t a = 0; a < num_audio_latents; ++a) {
            int64_t row = audio_start + c * num_audio_latents + a;
            layout.position_ids[(size_t)row * 3 + 0] = (double)num_text_tokens + (double)a;
            layout.position_ids[(size_t)row * 3 + 1] = 0.0;
            layout.position_ids[(size_t)row * 3 + 2] = (c == 0) ? width_grid[0] : width_grid.back();
            layout.token_tags[(size_t)row] = (int32_t)audio_tag;
        }
    }

    // Video rows continue the time axis from the text.
    for (int64_t t = 0; t < num_latent_frames; ++t) {
        for (int64_t h = 0; h < latent_height / patch_h; ++h) {
            for (int64_t w = 0; w < latent_width / patch_w; ++w) {
                int64_t row = video_start + t * rows_per_frame + h * (latent_width / patch_w) + w;
                layout.position_ids[(size_t)row * 3 + 0] = temporal[(size_t)t];
                layout.position_ids[(size_t)row * 3 + 1] = height_grid[(size_t)h];
                layout.position_ids[(size_t)row * 3 + 2] = width_grid[(size_t)w];
                layout.token_tags[(size_t)row] = (int32_t)video_tag;
            }
        }
    }

    // Row indices (the video rows are conditioning-first, the reference's
    // `cat([arange(condition_start, audio_start), arange(video_start,
    // sequence_length)])`; the audio rows the middle, the text rows the
    // head).
    layout.video_indices.resize((size_t)layout.num_video_rows);
    for (int64_t i = 0; i < num_condition_rows; ++i)
        layout.video_indices[(size_t)i] = (int32_t)(condition_start + i);
    for (int64_t i = 0; i < num_video_rows; ++i)
        layout.video_indices[(size_t)num_condition_rows + (size_t)i] = (int32_t)(video_start + i);
    layout.audio_indices.resize((size_t)num_audio_rows);
    for (int64_t i = 0; i < num_audio_rows; ++i)
        layout.audio_indices[(size_t)i] = (int32_t)(audio_start + i);
    layout.text_indices.resize((size_t)num_text_tokens);
    for (int64_t i = 0; i < num_text_tokens; ++i)
        layout.text_indices[(size_t)i] = (int32_t)i;

    return layout;
}

MiniMaxH3Pipeline::RowTimestep MiniMaxH3Pipeline::build_row_timesteps(
    const std::vector<int32_t>& video_indices,
    const std::vector<int32_t>& audio_indices,
    int64_t num_condition_video_rows,
    int64_t num_condition_audio_rows,
    int64_t num_text_tokens,
    float video_timestep,
    float audio_timestep,
    float condition_video_timestep,
    float condition_audio_timestep
) {
    int64_t sequence_length = (int64_t)video_indices.size() + (int64_t)audio_indices.size() + num_text_tokens;
    std::vector<float> row_timesteps((size_t)sequence_length, video_timestep);

    for (int64_t j = 0; j < num_condition_video_rows; ++j)
        row_timesteps[(size_t)video_indices[(size_t)j]] = condition_video_timestep;
    for (int64_t j = num_condition_audio_rows; j < (int64_t)audio_indices.size(); ++j)
        row_timesteps[(size_t)audio_indices[(size_t)j]] = audio_timestep;
    for (int64_t j = 0; j < num_condition_audio_rows; ++j)
        row_timesteps[(size_t)audio_indices[(size_t)j]] = condition_audio_timestep;

    // torch.unique(row_timesteps, sorted=True, return_inverse=True).
    std::vector<float> sorted = row_timesteps;
    std::sort(sorted.begin(), sorted.end());

    std::vector<float> unique;
    for (auto v : sorted)
        if (unique.empty() || v != unique.back())
            unique.push_back(v);

    std::vector<int32_t> inverse((size_t)sequence_length);
    for (int64_t i = 0; i < sequence_length; ++i) {
        auto it = std::lower_bound(unique.begin(), unique.end(), row_timesteps[(size_t)i]);
        inverse[(size_t)i] = (int32_t)(it - unique.begin());
    }

    return {std::move(unique), std::move(inverse)};
}

std::vector<int64_t> MiniMaxH3Pipeline::video_frame_repeats(int64_t num_frames, double fps, double target_fps) {
    if (num_frames < 0)
        throw std::invalid_argument("MiniMaxH3Pipeline: the frame count must be non-negative");
    if (fps <= 0.0)
        throw std::invalid_argument("MiniMaxH3Pipeline: the reference video must have a positive frame rate");

    std::vector<int64_t> repeats((size_t)num_frames);
    if (fps == target_fps) {
        std::fill(repeats.begin(), repeats.end(), 1);
        return repeats;
    }

    // The reference's slot table: floor(np.arange(N) * scale + 0.5),
    // the appended boundary floor(N * scale + 0.5), the per-frame
    // repeats the diff.
    double scale = target_fps / fps;
    std::vector<double> slots((size_t)num_frames + 1);
    for (int64_t i = 0; i < num_frames; ++i)
        slots[(size_t)i] = std::floor((double)i * scale + 0.5);
    slots[(size_t)num_frames] = std::floor((double)num_frames * scale + 0.5);
    for (int64_t i = 0; i < num_frames; ++i)
        repeats[(size_t)i] = (int64_t)(slots[(size_t)i + 1] - slots[(size_t)i]);
    return repeats;
}

std::vector<float> MiniMaxH3Pipeline::sinc_resample(const std::vector<float>& samples, int64_t orig_rate, int64_t new_rate) {
    if (orig_rate == new_rate)
        return samples; // the transform's own early return
    if (orig_rate <= 0 || new_rate <= 0)
        throw std::invalid_argument("MiniMaxH3Pipeline: the resample rates must be positive");

    // The rate reduction: torch's `// gcd` pair.
    const int64_t g = std::gcd(orig_rate, new_rate);
    const int64_t orig = orig_rate / g;
    const int64_t neu = new_rate / g;

    // The sinc_interp_hann kernel (the reference's defaults:
    // lowpass_filter_width 6, rolloff 0.99), built in float64 and
    // cast to float32, one row per phase of the new rate.
    const double base = (double)std::min(orig, neu) * 0.99;
    const int64_t width = (int64_t)std::ceil(6.0 * (double)orig / base);
    const int64_t kernel_size = 2 * width + orig;
    std::vector<float> kernel((size_t)neu * (size_t)kernel_size);
    for (int64_t k = 0; k < neu; ++k) {
        // The row offset: torch's arange(0, -new_freq, -1) (int64)
        // divided by new_freq in float32, promoted to float64.
        const double row = (double)(static_cast<float>(-k) / static_cast<float>(neu));
        for (int64_t j = 0; j < kernel_size; ++j) {
            double t = row + (double)(-width + j) / (double)orig;
            t *= base;
            t = std::max(-6.0, std::min(6.0, t));
            double window = std::cos(t * M_PI / 6.0 / 2.0);
            window *= window;
            t *= M_PI;
            double sinc = (t == 0.0) ? 1.0 : std::sin(t) / t;
            sinc *= window * (base / (double)orig);
            kernel[(size_t)k * (size_t)kernel_size + (size_t)j] = (float)sinc;
        }
    }

    // The application: zero-pad (width, width + orig), cross-correlate
    // the phases with stride orig, interleave them, and truncate to
    // ceil(new_rate * length / orig_rate). The conv1d is float32;
    // torch's CPU accumulation order can differ from this naive loop
    // in the last bits (task 18 compares numerically).
    const int64_t L = (int64_t)samples.size();
    std::vector<float> padded((size_t)L + 2 * (size_t)width + (size_t)orig, 0.0f);
    std::copy(samples.begin(), samples.end(), padded.begin() + width);

    const int64_t num_outputs = L / orig + 1;
    std::vector<float> resampled((size_t)num_outputs * (size_t)neu);
    for (int64_t k = 0; k < neu; ++k) {
        const float* kern = kernel.data() + (size_t)k * (size_t)kernel_size;
        for (int64_t n = 0; n < num_outputs; ++n) {
            float acc = 0.0f;
            const float* p = padded.data() + (size_t)n * (size_t)orig;
            for (int64_t i = 0; i < kernel_size; ++i)
                acc = std::fmaf(kern[(size_t)i], p[(size_t)i], acc);
            resampled[(size_t)n * (size_t)neu + (size_t)k] = acc;
        }
    }

    // The reference's `torch.ceil(torch.as_tensor(new_freq * length /
    // orig_freq)).long()`, Python float arithmetic.
    const int64_t target = (int64_t)std::ceil((double)(new_rate * L) / (double)orig_rate);
    resampled.resize((size_t)target);
    return resampled;
}

std::vector<float> MiniMaxH3Pipeline::normalize_audio_condition(
    const std::vector<float>& waveform,
    int64_t channels,
    int64_t sample_rate,
    int64_t target_sample_rate,
    double max_duration)
{
    if (channels < 1 || channels > 2)
        throw std::invalid_argument("MiniMaxH3Pipeline: a reference soundtrack must be a mono or stereo waveform");
    if (sample_rate <= 0 || target_sample_rate <= 0)
        throw std::invalid_argument("MiniMaxH3Pipeline: the reference soundtrack sample rates must be positive");
    if (waveform.size() < (size_t)channels)
        throw std::invalid_argument("MiniMaxH3Pipeline: a reference soundtrack must carry at least one sample per channel");

    // Truncated at the original rate (the reference's int(max_duration
    // * sample_rate) truncation, float64, toward zero).
    int64_t num_samples = (int64_t)(waveform.size() / (size_t)channels);
    num_samples = std::min(num_samples, (int64_t)(max_duration * (double)sample_rate));
    if (num_samples <= 0)
        throw std::invalid_argument("MiniMaxH3Pipeline: the reference soundtrack truncates to nothing");

    // Upmixed mono to stereo by repeating the channel, channel-major;
    // the truncation is per channel (the reference slices columns of
    // the (channels, samples) layout, never a flat prefix of the
    // channel-major buffer).
    const int64_t per_channel = (int64_t)(waveform.size() / (size_t)channels);
    std::vector<float> stereo((size_t)2 * (size_t)num_samples);
    if (channels == 1) {
        for (int64_t i = 0; i < num_samples; ++i) {
            stereo[(size_t)i] = waveform[(size_t)i];
            stereo[(size_t)num_samples + (size_t)i] = waveform[(size_t)i];
        }
    } else {
        for (int64_t i = 0; i < num_samples; ++i) {
            stereo[(size_t)i] = waveform[(size_t)i];
            stereo[(size_t)num_samples + (size_t)i] = waveform[(size_t)per_channel + (size_t)i];
        }
    }

    // Resampled onto the target rate, channel by channel (the
    // reference's Resample is a view(-1, L) batch over the channels).
    if (sample_rate == target_sample_rate)
        return stereo;

    auto channel0 = std::vector<float>(stereo.begin(), stereo.begin() + (size_t)num_samples);
    auto channel1 = std::vector<float>(stereo.begin() + (size_t)num_samples, stereo.end());
    auto resampled0 = sinc_resample(std::move(channel0), sample_rate, target_sample_rate);
    auto resampled1 = sinc_resample(std::move(channel1), sample_rate, target_sample_rate);
    std::vector<float> out;
    out.reserve(resampled0.size() + resampled1.size());
    out.insert(out.end(), resampled0.begin(), resampled0.end());
    out.insert(out.end(), resampled1.begin(), resampled1.end());
    return out;
}

Image MiniMaxH3Pipeline::normalize_image_reference(const Image& image, int64_t canvas_multiple, int64_t reference_image_short_edge) {
    int64_t w = image.width();
    int64_t h = image.height();
    if (w <= 0 || h <= 0)
        throw std::invalid_argument("MiniMaxH3Pipeline: a reference image must have a positive size");
    if (w > 4 * h || h > 4 * w)
        throw std::invalid_argument("MiniMaxH3Pipeline: a reference image must be within 1:4 and 4:1");

    // The short-edge scale (upscale included, no area cap), the axes
    // rounded to canvas_multiple with Python's round.
    double scale = (double)reference_image_short_edge / (double)std::min(w, h);
    int64_t target_w = std::max<int64_t>(canvas_multiple, py_round((double)w * scale / (double)canvas_multiple) * canvas_multiple);
    int64_t target_h = std::max<int64_t>(canvas_multiple, py_round((double)h * scale / (double)canvas_multiple) * canvas_multiple);

    if (w == target_w && h == target_h)
        return image; // already at the target: the parity-exact route
    return image.resize((size_t)target_w, (size_t)target_h);
}

std::vector<Image> MiniMaxH3Pipeline::normalize_video_condition(
    const std::vector<Image>& frames,
    double fps,
    int64_t num_frames,
    int64_t canvas_multiple,
    int64_t canvas_short_edge,
    int64_t canvas_max_pixels,
    double target_fps)
{
    if (frames.empty())
        throw std::invalid_argument("MiniMaxH3Pipeline: a reference video must have at least one frame");
    if (fps <= 0.0)
        throw std::invalid_argument("MiniMaxH3Pipeline: a reference video must have a positive frame rate");

    // Resampled onto the target fps grid, whole frames dropped and
    // duplicated (the reference's np.repeat over the slot diff).
    std::vector<Image> resampled;
    if (fps != target_fps) {
        auto repeats = video_frame_repeats((int64_t)frames.size(), fps, target_fps);
        size_t total = 0;
        for (auto r : repeats)
            total += (size_t)r;
        resampled.reserve(total);
        for (size_t i = 0; i < frames.size(); ++i)
            for (int64_t r = 0; r < repeats[(size_t)i]; ++r)
                resampled.push_back(frames[i]);
    } else {
        resampled = frames;
    }

    // Truncated to the generated frame count.
    if ((int64_t)resampled.size() > num_frames)
        resampled.erase(resampled.begin() + num_frames, resampled.end());

    // Placed on the canvas of the reference's own aspect ratio (the
    // request's canvas rule), the LANCZOS rescale second.
    auto [h, w] = resolve_canvas(
        (double)resampled[0].width(),
        (double)resampled[0].height(),
        canvas_multiple,
        canvas_short_edge,
        canvas_max_pixels);
    if ((int64_t)resampled[0].height() == h && (int64_t)resampled[0].width() == w)
        return resampled;
    for (auto& frame : resampled)
        frame = frame.resize((size_t)w, (size_t)h);
    return resampled;
}

MiniMaxH3Pipeline::SampledVideoReference MiniMaxH3Pipeline::sample_video_condition_frames(
    const std::vector<Image>& frames,
    double fps,
    double sample_fps,
    int64_t temporal_patch)
{
    if (frames.empty())
        throw std::invalid_argument("MiniMaxH3Pipeline: a reference video must have at least one frame");
    if (fps <= 0.0 || sample_fps <= 0.0)
        throw std::invalid_argument("MiniMaxH3Pipeline: the reference video sampling rates must be positive");

    // The 2 fps grid: stride fps / sample_fps, the cursor rounded
    // with Python's round (half to even), a new index only when the
    // rounded cursor advances.
    double stride = fps / sample_fps;
    std::vector<int64_t> indices;
    double cursor = 0.0;
    while (py_round(cursor) < (int64_t)frames.size()) {
        if (indices.empty() || py_round(cursor) > indices.back())
            indices.push_back(py_round(cursor));
        cursor += stride;
    }
    if ((int64_t)indices.size() < temporal_patch)
        throw std::invalid_argument(
            "MiniMaxH3Pipeline: a reference video must span at least one temporal patch at the sampling rate");

    // The merged pairs' timestamps, the grid padded to a multiple of
    // the temporal patch by repeating the last timestamp.
    std::vector<double> timestamps(indices.size());
    for (size_t i = 0; i < indices.size(); ++i)
        timestamps[i] = (double)i / sample_fps;
    for (size_t i = 0; i < (-timestamps.size()) % (size_t)temporal_patch; ++i)
        timestamps.push_back(timestamps.back());

    std::vector<double> block_timestamps;
    for (size_t i = 0; i < timestamps.size(); i += (size_t)temporal_patch)
        block_timestamps.push_back((timestamps[i] + timestamps[i + (size_t)temporal_patch - 1]) / 2.0);

    std::vector<Image> sampled;
    sampled.reserve(indices.size());
    for (auto index : indices)
        sampled.push_back(frames[(size_t)index]);

    return {std::move(sampled), std::move(block_timestamps)};
}

std::pair<std::vector<int32_t>, std::vector<int32_t>> MiniMaxH3Pipeline::build_ref2va_presentation(
    const Qwen2TokenizerFast& tokenizer,
    const std::string& prompt,
    const std::vector<Ref2VAReferenceGeometry>& references,
    const std::vector<int64_t>& image_token_counts,
    const std::vector<int64_t>& video_block_token_counts,
    const std::vector<std::vector<double>>& video_block_timestamps,
    int64_t text_tag,
    int64_t video_tag)
{
    const int image_pad_id = tokenizer.convert_tokens_to_ids(kImagePad);
    const int video_pad_id = tokenizer.convert_tokens_to_ids(kVideoPad);
    const int vision_start_id = tokenizer.convert_tokens_to_ids(kVisionStart);
    const int vision_end_id = tokenizer.convert_tokens_to_ids(kVisionEnd);

    std::vector<int32_t> token_ids;
    std::vector<int32_t> token_tags;

    auto emit_text = [&](const std::string& text) {
        auto ids = tokenizer.encode(text);
        token_ids.insert(token_ids.end(), ids.begin(), ids.end());
        token_tags.insert(token_tags.end(), ids.size(), (int32_t)text_tag);
    };

    auto emit_vision = [&](int pad_id, int64_t num_tokens) {
        token_ids.push_back((int32_t)vision_start_id);
        token_ids.insert(token_ids.end(), (size_t)num_tokens, (int32_t)pad_id);
        token_ids.push_back((int32_t)vision_end_id);
        token_tags.insert(token_tags.end(), 2 + (size_t)num_tokens, (int32_t)video_tag);
    };

    // Every reference prepends a label in packed order, numbered per
    // modality. A soundtrack that is not a video's never reaches the
    // conditioner - its label stands alone.
    int image_count = 0;
    int video_count = 0;
    int audio_count = 0;
    for (auto& reference : references) {
        if (reference.has_audio)
            emit_text("<Audio " + std::to_string(++audio_count) + ">: ");

        if (reference.kind == 0) { // image
            emit_text("<Picture " + std::to_string(++image_count) + ">: ");
            emit_vision(image_pad_id, image_token_counts[(size_t)image_count - 1]);
        } else if (reference.kind == 1) { // video
            emit_text("<Video " + std::to_string(++video_count) + ">: ");
            const auto& timestamps = video_block_timestamps[(size_t)video_count - 1];
            for (double timestamp : timestamps) {
                char label[32];
                std::snprintf(label, sizeof(label), "<%.1f seconds>", timestamp);
                emit_text(label);
                emit_vision(video_pad_id, video_block_token_counts[(size_t)video_count - 1]);
            }
        }
    }

    emit_text(prompt);
    return {std::move(token_ids), std::move(token_tags)};
}

MiniMaxH3Pipeline::Layout MiniMaxH3Pipeline::build_ref2va_layout(
    int64_t num_text_tokens,
    const std::vector<int32_t>& text_token_tags,
    const std::vector<Ref2VAReferenceGeometry>& references,
    int64_t num_latent_frames,
    int64_t latent_height,
    int64_t latent_width,
    int64_t num_audio_latents,
    const std::array<int64_t, 3>& patch_size,
    int64_t audio_channels,
    int64_t audio_tag,
    int64_t video_tag)
{
    if ((int64_t)text_token_tags.size() != num_text_tokens)
        throw std::invalid_argument("MiniMaxH3Pipeline: build_ref2va_layout's text token tags must cover the text rows");

    int64_t patch_h = patch_size[1];
    int64_t patch_w = patch_size[2];
    int64_t num_target_video_rows = num_latent_frames * (latent_height / patch_h) * (latent_width / patch_w);
    int64_t num_target_audio_rows = num_audio_latents * audio_channels;

    int64_t num_reference_video_rows = 0;
    int64_t num_reference_audio_rows = 0;
    for (auto& reference : references) {
        if (reference.kind == 0 || reference.kind == 1) {
            if (reference.visual_geometry[1] % patch_h != 0 || reference.visual_geometry[2] % patch_w != 0)
                throw std::invalid_argument("MiniMaxH3Pipeline: the reference visual geometry must be patch-divisible");
            num_reference_video_rows += reference.visual_geometry[0]
                * (reference.visual_geometry[1] / patch_h)
                * (reference.visual_geometry[2] / patch_w);
        }
        if (reference.has_audio) {
            if (reference.audio_rows <= 0 || reference.audio_rows % audio_channels != 0)
                throw std::invalid_argument("MiniMaxH3Pipeline: the reference audio rows must be positive and channel-major");
            num_reference_audio_rows += reference.audio_rows;
        }
    }

    // [text | reference blocks | target audio | target video].
    int64_t sequence_length =
        num_text_tokens + num_reference_video_rows + num_reference_audio_rows + num_target_audio_rows + num_target_video_rows;

    Layout layout;
    layout.sequence_length = sequence_length;
    layout.num_video_rows = num_reference_video_rows + num_target_video_rows;
    layout.num_condition_video_rows = num_reference_video_rows;
    layout.num_condition_audio_rows = num_reference_audio_rows;
    layout.num_audio_rows = num_reference_audio_rows + num_target_audio_rows;
    layout.num_text_tokens = num_text_tokens;
    layout.position_ids.assign((size_t)sequence_length * 3, 0.0);
    layout.token_tags.assign((size_t)sequence_length, (int32_t)video_tag);

    for (int64_t i = 0; i < num_text_tokens; ++i) {
        layout.position_ids[(size_t)i * 3 + 0] = (double)i;
        layout.token_tags[(size_t)i] = text_token_tags[(size_t)i];
    }

    auto [target_frame_grid, target_width_grid] = frame_position_grid(latent_height, latent_width, patch_h, patch_w);

    std::vector<int32_t> video_indices;
    std::vector<int32_t> audio_indices;
    video_indices.reserve((size_t)layout.num_video_rows);
    audio_indices.reserve((size_t)layout.num_audio_rows);

    int64_t cursor = num_text_tokens;
    double rotary_time = (double)num_text_tokens;

    for (auto& reference : references) {
        const int64_t t_l = reference.visual_geometry[0];
        const int64_t h_l = reference.visual_geometry[1];
        const int64_t w_l = reference.visual_geometry[2];
        const int64_t num_video_rows = (reference.kind == 0 || reference.kind == 1)
            ? t_l * (h_l / patch_h) * (w_l / patch_w)
            : 0;
        const int64_t num_audio_rows = reference.has_audio ? reference.audio_rows : 0;
        const int64_t reference_audio_latents = num_audio_rows / audio_channels;

        if (reference.kind == 0) {
            // An image reference: one frame of rows at the current
            // rotary origin, on its own (h, w) grid.
            for (int64_t i = 0; i < num_video_rows; ++i)
                video_indices.push_back((int32_t)(cursor + i));
            auto [frame_grid, width_grid] = frame_position_grid(h_l, w_l, patch_h, patch_w);
            for (size_t r = 0; r < (size_t)num_video_rows; ++r) {
                layout.position_ids[(size_t)(cursor + (int64_t)r) * 3 + 0] = rotary_time;
                layout.position_ids[(size_t)(cursor + (int64_t)r) * 3 + 1] = frame_grid[r * 2 + 0];
                layout.position_ids[(size_t)(cursor + (int64_t)r) * 3 + 2] = frame_grid[r * 2 + 1];
            }
            (void)width_grid;
            rotary_time += 1.0;
            cursor += num_video_rows;
        } else if (reference.kind == 2) {
            // A standalone audio reference: its channel-major rows on
            // the target canvas's width grid, at the current clock.
            for (int64_t i = 0; i < num_audio_rows; ++i)
                audio_indices.push_back((int32_t)(cursor + i));
            fill_audio_positions(layout.position_ids, cursor, reference_audio_latents, rotary_time, target_width_grid, audio_channels);
            rotary_time += (double)reference_audio_latents;
            cursor += num_audio_rows;
        } else {
            // A video reference: its soundtrack rows first (if it
            // carries one), then its frame rows on the frame grid's
            // (h, w).
            const int64_t audio_start = cursor;
            const int64_t video_start = cursor + num_audio_rows;
            for (int64_t i = 0; i < num_audio_rows; ++i)
                audio_indices.push_back((int32_t)(audio_start + i));
            for (int64_t i = 0; i < num_video_rows; ++i)
                video_indices.push_back((int32_t)(video_start + i));
            auto [frame_grid, width_grid] = frame_position_grid(h_l, w_l, patch_h, patch_w);
            fill_audio_positions(layout.position_ids, audio_start, reference_audio_latents, rotary_time, width_grid, audio_channels);
            auto frame_time = temporal_position_grid(t_l, rotary_time);
            for (int64_t t = 0; t < t_l; ++t)
                for (size_t r = 0; r < frame_grid.size() / 2; ++r) {
                    int64_t row = video_start + t * (frame_grid.size() / 2) + (int64_t)r;
                    layout.position_ids[(size_t)row * 3 + 0] = frame_time[(size_t)t];
                    layout.position_ids[(size_t)row * 3 + 1] = frame_grid[r * 2 + 0];
                    layout.position_ids[(size_t)row * 3 + 2] = frame_grid[r * 2 + 1];
                }
            // The reference's clock advances by the longer of the
            // soundtrack and the video's own span (the sequential
            // float64 sum of the 5/3 * (1, 4, 4, 4, 4) pattern).
            double video_span = 0.0;
            for (int64_t i = 0; i < t_l; ++i)
                video_span += kRopeFrameRescale * (double)kFramesPerLatent[i % 5];
            rotary_time += std::max((double)reference_audio_latents, video_span);
            cursor += num_audio_rows + num_video_rows;
        }
    }

    // The target rows: the audio at the current clock (the reference's
    // `audio_start = cursor`), the video on the frame grid's clock.
    const int64_t audio_start = cursor;
    const int64_t video_start = cursor + num_target_audio_rows;
    fill_audio_positions(layout.position_ids, audio_start, num_audio_latents, rotary_time, target_width_grid, audio_channels);
    auto frame_time = temporal_position_grid(num_latent_frames, rotary_time);
    for (int64_t t = 0; t < num_latent_frames; ++t)
        for (size_t r = 0; r < target_frame_grid.size() / 2; ++r) {
            int64_t row = video_start + t * (target_frame_grid.size() / 2) + (int64_t)r;
            layout.position_ids[(size_t)row * 3 + 0] = frame_time[(size_t)t];
            layout.position_ids[(size_t)row * 3 + 1] = target_frame_grid[r * 2 + 0];
            layout.position_ids[(size_t)row * 3 + 2] = target_frame_grid[r * 2 + 1];
        }
    for (int64_t i = 0; i < num_target_video_rows; ++i)
        video_indices.push_back((int32_t)(video_start + i));
    for (int64_t i = 0; i < num_target_audio_rows; ++i)
        audio_indices.push_back((int32_t)(audio_start + i));

    // The row tags: the text rows follow the presentation, the audio
    // rows the audio tag, the video rows the video tag (the
    // reference's token_tags assignment).
    for (auto row : audio_indices)
        layout.token_tags[(size_t)row] = (int32_t)audio_tag;
    for (auto row : video_indices)
        layout.token_tags[(size_t)row] = (int32_t)video_tag;

    layout.video_indices = std::move(video_indices);
    layout.audio_indices = std::move(audio_indices);
    layout.text_indices.resize((size_t)num_text_tokens);
    for (int64_t i = 0; i < num_text_tokens; ++i)
        layout.text_indices[(size_t)i] = (int32_t)i;

    return layout;
}

Tensor MiniMaxH3Pipeline::patchify_video_rows(Tensor volume, int64_t C, int64_t T, int64_t H, int64_t W, int64_t pt, int64_t ps) {
    // volume: (C, T * pt, H * ps, W * ps) -> rows: (T * H * W, C * pt * ps * ps).
    // The exact inverse of the VAE decoder's unpatchify (the 4-D trick),
    // which is the reference's patchify_video_latents for a square patch.
    auto S = T * H * W;

    auto x = volume.reshape({C, T, pt * H * ps, W * ps});
    x = x.permute({0, 2, 1, 3}).contiguous();
    x = x.reshape({C * pt, H, T * ps, W * ps});
    x = x.permute({0, 2, 1, 3}).contiguous();
    x = x.reshape({C * pt * ps, S, ps});
    x = x.permute({1, 0, 2}).contiguous();
    x = x.reshape({S, C * pt * ps * ps});

    return x;
}

Tensor MiniMaxH3Pipeline::unpatchify_video_rows(Tensor rows, int64_t C, int64_t T, int64_t H, int64_t W, int64_t pt, int64_t ps) {
    // rows: (T * H * W, C * pt * ps * ps) -> volume: (C, T * pt, H * ps, W * ps).
    auto S = T * H * W;

    auto x = rows.reshape({S, C * pt * ps, ps}).permute({1, 0, 2}).contiguous();
    x = x.reshape({C * pt, T * ps, H, W * ps}).permute({0, 2, 1, 3}).contiguous();
    x = x.reshape({C, pt * H * ps, T, W * ps}).permute({0, 2, 1, 3}).contiguous();
    x = x.reshape({C, T * pt, H * ps, W * ps});

    return x;
}

Tensor MiniMaxH3Pipeline::reference_audio_rows(
    Scope& scope,
    AutoencoderKLMiniMaxH3Audio& audio_vae,
    const Tensor& wave,
    const Tensor& mean,
    const Tensor& std
) {
    // (2, L) normalized soundtrack -> (2, A_c, N) posterior mode,
    // (2, A_c, N) - mean / std -> (2, N, A_c) channel-major rows ->
    // (1, 2 * N, A_c).
    auto latents = audio_vae.encode(scope, wave).mode();
    auto norm = (latents - mean) / std;
    auto rows = norm.permute({0, 2, 1}).contiguous();
    return rows.reshape({1, rows.shape()[0] * rows.shape()[1], rows.shape()[2]});
}

std::vector<Image> MiniMaxH3Pipeline::preprocess_keyframes(
    std::optional<Image> image,
    std::optional<Image> last_image,
    int64_t width,
    int64_t height
) {
    // Packed order: the first keyframe (if given), then the last.
    std::vector<Image> keyframes;
    if (image)
        keyframes.push_back(*image);
    if (last_image)
        keyframes.push_back(*last_image);

    if (keyframes.empty())
        throw std::invalid_argument("MiniMaxH3Pipeline: preprocess_keyframes needs at least one keyframe");

    std::vector<Image> prepared;
    for (size_t index = 0; index < keyframes.size(); ++index) {
        const auto& keyframe = keyframes[index];

        if ((int64_t)keyframe.width() == width && (int64_t)keyframe.height() == height) {
            // Already at the canvas: pass through untouched (the
            // reference's parity-exact route).
            prepared.push_back(keyframe);
        } else if (index == 0) {
            // The geometry anchor is stretched onto the canvas, PIL's
            // resize((width, height), LANCZOS).
            prepared.push_back(keyframe.resize((size_t)width, (size_t)height));
        } else {
            // The follower is cover-cropped, with the released model's
            // own arithmetic (round, then centre with
            // (resized - canvas) // 2): VaeImageProcessor's
            // resize_mode="crop" would floor-divide and centre
            // differently, moving the conditioning by a pixel on some
            // aspect ratios.
            double kw = (double)keyframe.width();
            double kh = (double)keyframe.height();
            double scale = std::max((double)width / kw, (double)height / kh);
            int64_t resized_w = std::max<int64_t>(width, py_round(kw * scale));
            int64_t resized_h = std::max<int64_t>(height, py_round(kh * scale));
            int64_t left = std::max<int64_t>(0, (resized_w - width) / 2);
            int64_t top = std::max<int64_t>(0, (resized_h - height) / 2);
            auto resized = keyframe.resize((size_t)resized_w, (size_t)resized_h);
            prepared.push_back(resized.crop((size_t)left, (size_t)top, (size_t)width, (size_t)height));
        }
    }

    return prepared;
}

int64_t MiniMaxH3Pipeline::canvas_multiple() const {
    return vae_.spatial_compression_ratio() * patch_size_[2];
}

int64_t MiniMaxH3Pipeline::vae_spatial_compression_ratio() const {
    return vae_.spatial_compression_ratio();
}

int64_t MiniMaxH3Pipeline::frames_per_chunk() const {
    return vae_.config().clip_length;
}

int64_t MiniMaxH3Pipeline::latents_per_chunk() const {
    return vae_.tokens_chunk_size();
}

int64_t MiniMaxH3Pipeline::vae_latent_channels() const {
    return vae_.config().latent_channels;
}

int64_t MiniMaxH3Pipeline::audio_latent_channels() const {
    return audio_vae_.config().latent_channels;
}

int64_t MiniMaxH3Pipeline::video_reference_latent_frames(
    int64_t num_frames,
    int64_t frames_per_chunk,
    int64_t latents_per_chunk,
    int64_t token_drop
) {
    if (num_frames <= 0)
        throw std::invalid_argument("MiniMaxH3Pipeline: the frame count must be positive");

    // The reference encoder step snaps the frame count *down* to the
    // form frames_per_chunk * n + latents_per_chunk (17 * n + 5 for
    // the released checkpoint), clamped to the frames the reference
    // actually carries (the frames[:snapped] slice), and encodes the
    // result.
    int64_t snapped = std::max<int64_t>(1, (num_frames - latents_per_chunk) / frames_per_chunk) * frames_per_chunk + latents_per_chunk;
    int64_t encoded = std::min(num_frames, snapped);

    // The C++ VAE's encode output frame count for `encoded` pixel
    // frames (N > 1): the tail padded to a multiple of the clip
    // length, the clips' tokens_chunk_size tokens each, the chunked
    // token drop. N == 1: the single frame's single latent frame.
    if (encoded == 1)
        return 1;

    int64_t padded = encoded;
    if (padded % frames_per_chunk != 0)
        padded += frames_per_chunk - padded % frames_per_chunk;
    return (padded / frames_per_chunk) * latents_per_chunk - token_drop;
}

int64_t MiniMaxH3Pipeline::video_reference_latent_frames(int64_t num_frames) const {
    return video_reference_latent_frames(num_frames, frames_per_chunk(), latents_per_chunk(), vae_.config().token_drop);
}

int64_t MiniMaxH3Pipeline::audio_condition_rows(int64_t num_samples) const {
    if (num_samples <= 0)
        throw std::invalid_argument("MiniMaxH3Pipeline: the sample count must be positive");

    // The audio VAE's encode row count for a (2, L) waveform: 2
    // channel batches of ceil(L / hop) latents (the encode right-
    // pads to the hop multiple).
    int64_t hop = audio_vae_.hop_length();
    return 2 * ((num_samples + hop - 1) / hop);
}

MiniMaxH3Pipeline::MiniMaxH3Pipeline(
    MiniMaxH3Transformer3DModel&& transformer,
    AutoencoderKLMiniMaxH3&& vae,
    AutoencoderKLMiniMaxH3Audio&& audio_vae,
    Qwen3VLForConditionalGeneration&& text_encoder,
    Qwen2TokenizerFast&& tokenizer,
    MiniMaxH3Scheduler&& scheduler,
    MiniMaxH3Scheduler&& audio_scheduler,
        Computation<void> computation,
        const std::array<int64_t, 3>& patch_size,
        int64_t canvas_short_edge,
        int64_t canvas_max_pixels,
        int64_t text_encoder_layer,
        float fps,
        float min_duration,
        float max_duration,
        Qwen3VLImageProcessor::Config image_processor_config,
        std::optional<MiniMaxH3Transformer3DModel> transformer_ref,
        int64_t reference_image_short_edge,
        float video_sample_fps
)
    : transformer_(std::move(transformer)),
      vae_(std::move(vae)),
      audio_vae_(std::move(audio_vae)),
      text_encoder_(std::move(text_encoder)),
      tokenizer_(std::move(tokenizer)),
      scheduler_(std::move(scheduler)),
      audio_scheduler_(std::move(audio_scheduler)),
      computation_(std::move(computation)),
      patch_size_(patch_size),
      image_processor_config_(image_processor_config),
      transformer_ref_(std::move(transformer_ref)),
      reference_image_short_edge_(reference_image_short_edge),
      video_sample_fps_(video_sample_fps),
      canvas_short_edge_(canvas_short_edge),
      canvas_max_pixels_(canvas_max_pixels),
      text_encoder_layer_(text_encoder_layer),
      fps_(fps),
      min_duration_(min_duration),
      max_duration_(max_duration)
{
    // The reference refuses a conditioning index at or past the text
    // tower's last layer: the post-norm hidden state is not the
    // conditioning MiniMax-H3 was trained against.
    if (text_encoder_layer_ >= text_encoder_.text_config().num_hidden_layers)
        throw std::invalid_argument(
            "MiniMaxH3Pipeline: text_encoder_layer must be below the text encoder's "
            + std::to_string(text_encoder_.text_config().num_hidden_layers) + " layers, got "
            + std::to_string(text_encoder_layer_));
}

MiniMaxH3Pipeline MiniMaxH3Pipeline::from_pretrained(
    Context& vae_context,
    Context& audio_vae_context,
    Context& transformer_context,
    Context& text_encoder_context,
    const std::filesystem::path& path,
    std::optional<Context*> transformer_ref_context
) {
    // 1. Initialize the components from their config files. The VAEs
    //    have Config::from_file; the transformer and text encoder
    //    configs are parsed inline (their from_file lands with the
    //    GGUF conversion support, task 22).
    auto vae_config = AutoencoderKLMiniMaxH3::Config::from_file(path / "vae" / "config.json");
    auto audio_vae_config = AutoencoderKLMiniMaxH3Audio::Config::from_file(path / "audio_vae" / "config.json");

    auto parse_transformer_config = [](const std::filesystem::path& dir) {
        MiniMaxH3Transformer3DModel::Config config;
        std::ifstream file(dir / "config.json");
        if (!file.is_open())
            throw std::runtime_error("Failed to open configuration file: " + (dir / "config.json").string());
        json j;
        file >> j;

        read(j, "num_attention_heads", config.num_attention_heads);
        read(j, "attention_head_dim", config.attention_head_dim);
        read(j, "hidden_size", config.hidden_size);
        read(j, "num_layers", config.num_layers);
        read(j, "num_refiner_layers", config.num_refiner_layers);
        read(j, "ffn_dim", config.ffn_dim);
        read(j, "in_channels", config.in_channels);
        read(j, "audio_in_channels", config.audio_in_channels);
        read(j, "patch_size", config.patch_size);
        read(j, "text_dim", config.text_dim);
        read(j, "freq_dim", config.freq_dim);
        read(j, "time_embed_hidden_dim", config.time_embed_hidden_dim);
        read(j, "time_embed_dim", config.time_embed_dim);
        read(j, "rope_freq_dim", config.rope_freq_dim);
        read(j, "rope_theta", config.rope_theta);
        read(j, "norm_eps", config.norm_eps);
        read(j, "qk_norm_eps", config.qk_norm_eps);
        read(j, "final_norm_eps", config.final_norm_eps);
        return config;
    };
    auto transformer_config = parse_transformer_config(path / "transformer");

    Qwen3VLTextConfig text_config;
    Qwen3VLVisionConfig vision_config;
    {
        std::ifstream file(path / "text_encoder" / "config.json");
        if (!file.is_open())
            throw std::runtime_error("Failed to open configuration file: " + (path / "text_encoder" / "config.json").string());
        json j;
        file >> j;

        if (j.contains("text_config")) {
            const auto& t = j["text_config"];
            read(t, "vocab_size", text_config.vocab_size);
            read(t, "hidden_size", text_config.hidden_size);
            read(t, "intermediate_size", text_config.intermediate_size);
            read(t, "num_hidden_layers", text_config.num_hidden_layers);
            read(t, "num_attention_heads", text_config.num_attention_heads);
            read(t, "num_key_value_heads", text_config.num_key_value_heads);
            read(t, "head_dim", text_config.head_dim);
            read(t, "attention_bias", text_config.attention_bias);
            read(t, "rms_norm_eps", text_config.rms_norm_eps);
            read(t, "rope_theta", text_config.rope_theta);
            read(t, "mrope_section", text_config.mrope_section);
            read(t, "max_position_embeddings", text_config.max_position_embeddings);
            if (t.contains("pad_token_id") && !t["pad_token_id"].is_null())
                text_config.pad_token_id = t["pad_token_id"].get<int64_t>();
        }
        if (j.contains("vision_config")) {
            const auto& v = j["vision_config"];
            read(v, "depth", vision_config.depth);
            read(v, "hidden_size", vision_config.hidden_size);
            read(v, "intermediate_size", vision_config.intermediate_size);
            read(v, "num_heads", vision_config.num_heads);
            read(v, "in_channels", vision_config.in_channels);
            read(v, "patch_size", vision_config.patch_size);
            read(v, "temporal_patch_size", vision_config.temporal_patch_size);
            read(v, "spatial_merge_size", vision_config.spatial_merge_size);
            read(v, "num_position_embeddings", vision_config.num_position_embeddings);
            read(v, "out_hidden_size", vision_config.out_hidden_size);
            read(v, "deepstack_visual_indexes", vision_config.deepstack_visual_indexes);
            read(v, "rope_theta", vision_config.rope_theta);
        }
    }

    MiniMaxH3Transformer3DModel transformer(transformer_config);
    AutoencoderKLMiniMaxH3 vae(vae_config);
    AutoencoderKLMiniMaxH3Audio audio_vae(audio_vae_config);
    Qwen3VLForConditionalGeneration text_encoder(text_config, vision_config);

    // 2. Load the weights.
    {
        GGUFLoaderVisitor loader(vae_context, path / "vae");
        RethrowVisitor visitor(loader);
        vae.accept(visitor);
        visitor.rethrow();
        loader.validate();
    }
    {
        GGUFLoaderVisitor loader(audio_vae_context, path / "audio_vae");
        RethrowVisitor visitor(loader);
        audio_vae.accept(visitor);
        visitor.rethrow();
        loader.validate();
    }
    {
        GGUFLoaderVisitor loader(transformer_context, path / "transformer");
        RethrowVisitor visitor(loader);
        transformer.accept(visitor);
        visitor.rethrow();
        loader.validate();
    }
    // The ref2va transformer_ref/ partition, when a context for it
    // is given (the released checkpoint's separate 61.7 GB partition).
    std::optional<MiniMaxH3Transformer3DModel> transformer_ref;
    if (transformer_ref_context) {
        transformer_ref = MiniMaxH3Transformer3DModel(parse_transformer_config(path / "transformer_ref"));
        GGUFLoaderVisitor loader(**transformer_ref_context, path / "transformer_ref");
        RethrowVisitor visitor(loader);
        transformer_ref->accept(visitor);
        visitor.rethrow();
        loader.validate();
    }

    {
        GGUFLoaderVisitor loader(text_encoder_context, path / "text_encoder");
        RethrowVisitor visitor(loader);
        text_encoder.accept(visitor);
        visitor.rethrow();
        loader.validate();
    }

    // 3. Load the tokenizer.
    auto tokenizer = Qwen2TokenizerFast::from_pretrained(path / "tokenizer");

    // The Qwen3-VL image processor's config (the fl2va keyframes'
    // vision path); the released defaults stand in when the
    // preprocessor_config.json is absent.
    Qwen3VLImageProcessor::Config image_processor_config;
    {
        std::ifstream file(path / "preprocessor_config.json");
        if (file.is_open()) {
            json j;
            file >> j;
            const json& size = j.value("size", json::object());
            if (size.contains("shortest_edge"))
                image_processor_config.min_pixels = size["shortest_edge"].get<int64_t>();
            if (size.contains("longest_edge"))
                image_processor_config.max_pixels = size["longest_edge"].get<int64_t>();
            read(j, "patch_size", image_processor_config.patch_size);
            read(j, "temporal_patch_size", image_processor_config.temporal_patch_size);
            read(j, "merge_size", image_processor_config.merge_size);
            read(j, "image_mean", image_processor_config.image_mean);
            read(j, "image_std", image_processor_config.image_std);
        }
    }

    // 4. Construct the pipeline with the released defaults: the canvas
    //    (768 / 768 * 1344), the conditioning layer (50) and the 24 fps
    //    5..15 s duration window; the scheduler shifts come from the
    //    scheduler subfolders (the MiniMaxH3Scheduler defaults, 12.0
    //    video / 3.0 audio, when unconfigured).
    return MiniMaxH3Pipeline(
        std::move(transformer),
        std::move(vae),
        std::move(audio_vae),
        std::move(text_encoder),
        std::move(tokenizer),
        MiniMaxH3Scheduler(scheduler_shift(path / "scheduler", 12.0f)),
        MiniMaxH3Scheduler(scheduler_shift(path / "audio_scheduler", 3.0f)),
        Computation<void>([&] {
            std::set<Context*> contexts = {&vae_context, &audio_vae_context, &transformer_context, &text_encoder_context};
            if (transformer_ref_context)
                contexts.insert(*transformer_ref_context);
            return contexts;
        }()),
        transformer_config.patch_size,
        768,
        768 * 1344,
        50,
        24.0f,
        5.0f,
        15.0f,
        image_processor_config,
        std::move(transformer_ref)
    );
}

Computation<std::vector<Tensor>> MiniMaxH3Pipeline::operator()(GenerationOptions&& options) {
    // 1. Resolve the request (host side).
    const auto patch_size = patch_size_;
    const int64_t patch_t = patch_size[0];
    const int64_t patch_h = patch_size[1];
    const int64_t patch_w = patch_size[2];
    if (patch_h != patch_w)
        throw std::invalid_argument("MiniMaxH3Pipeline: the video patch must be square (patch_h == patch_w)");
    const int64_t ps = patch_h;

    // The workflow: the t2va (no keyframes), the fl2va (first / last
    // keyframe) or the ref2va (references) presentation.
    const bool fl2va = (options.image || options.last_image);
    const bool ref2va = !options.references.empty();
    if (ref2va && fl2va)
        throw std::invalid_argument(
            "MiniMaxH3Pipeline: the ref2va references and the fl2va keyframes are mutually exclusive");
    if (ref2va && !transformer_ref_)
        throw std::invalid_argument("MiniMaxH3Pipeline: the ref2va request needs a transformer_ref");

    // The canvas aspect ratio: the first keyframe's (width, height) for
    // fl2va (the reference's resolve_canvas_size(*keyframes[0].size,
    // ...), keyframes in packed order), the pipeline's own 16:9 for
    // t2va.
    std::pair<int64_t, int64_t> aspect = {16, 9};
    if (fl2va) {
        const auto& first = options.image ? *options.image : *options.last_image;
        aspect = {first.width(), first.height()};
    }

    auto request = resolve_request(
        options.height,
        options.width,
        options.num_frames,
        canvas_multiple(),
        canvas_short_edge_,
        canvas_max_pixels_,
        frames_per_chunk(),
        latents_per_chunk(),
        vae_spatial_compression_ratio(),
        aspect,
        fps_,
        min_duration_,
        max_duration_
    );

    // 2. Apply the per-request sigma-shift overrides.
    if (options.flow_shift)
        scheduler_.set_shift(*options.flow_shift);
    if (options.audio_flow_shift)
        audio_scheduler_.set_shift(*options.audio_flow_shift);

    // 3. Build the presentation (host side).
    //
    // t2va: the prompt alone, every row tagged text.
    // fl2va: per keyframe (packed order) the "<Picture i>: " label and
    // a vision block (<vision_start> + num_image_tokens image pads +
    // <vision_end>), then the prompt verbatim; the label and prompt
    // rows are tagged text, the vision blocks video.
    std::vector<Image> keyframes;
    std::vector<bool> keyframe_anchors;
    std::optional<Qwen3VLImageProcessor::VisionInput> vision;
    if (fl2va) {
        keyframes = preprocess_keyframes(options.image, options.last_image, request.width, request.height);
        if (options.image)
            keyframe_anchors.push_back(false); // "first"
        if (options.last_image)
            keyframe_anchors.push_back(true); // "last"
        if (options.condition_latents.size() != keyframes.size() || options.condition_noise.size() != keyframes.size())
            throw std::invalid_argument(
                "MiniMaxH3Pipeline: the fl2va request needs one condition latent and one condition noise per keyframe");
        vision = Qwen3VLImageProcessor::preprocess_images(keyframes, image_processor_config_);
    }

    // The ref2va setup step (host side): validate the reference
    // counts, normalize every reference onto the pipeline's own
    // rates and resolutions, and gather what the graph needs - the
    // per-reference geometry, the normalized soundtracks, the
    // vision inputs and the presentation's token counts.
    std::vector<Ref2VAReferenceGeometry> ref_geometries;
    std::vector<std::array<int64_t, 3>> ref_visual_geometries; // per image / video reference, packed
    std::vector<std::vector<float>> ref_audio_waveforms;       // (2, L) per audio-bearing reference, packed
    std::vector<Image> ref_images;                             // per image reference, packed
    std::vector<SampledVideoReference> ref_sampled_videos;     // per video reference, packed
    std::vector<float> video_pixel_values;
    std::vector<std::array<int64_t, 3>> video_grid_thw;
    std::vector<int64_t> image_token_counts;
    std::vector<int64_t> video_block_token_counts;
    std::vector<std::vector<double>> video_block_timestamps;
    if (ref2va) {
        int num_images = 0;
        int num_videos = 0;
        int num_audios = 0;
        for (auto& ref : options.references) {
            if (std::holds_alternative<ImageReference>(ref))
                ++num_images;
            else if (std::holds_alternative<VideoReference>(ref))
                ++num_videos;
            else
                ++num_audios;
        }
        // The reference's count limits (the setup step's defaults).
        if (num_images > 9 || num_videos > 3 || num_audios > 3 || (int64_t)options.references.size() > 12)
            throw std::invalid_argument(
                "MiniMaxH3Pipeline: MiniMax-H3 accepts at most 9 image, 3 video and 3 audio references (12 in total)");
        if (num_images + num_videos == 0)
            throw std::invalid_argument(
                "MiniMaxH3Pipeline: an audio reference has to be paired with at least one image or video reference");

        const int64_t audio_target_rate = audio_vae_.config().sampling_rate;
        // The truncation window: the generated clip's duration, on
        // the aligned frame count (the reference's num_frames / fps).
        const double ref_max_duration = (double)request.num_frames / (double)fps_;
        const int64_t spatial_ratio = vae_spatial_compression_ratio();

        for (auto& ref : options.references) {
            Ref2VAReferenceGeometry geometry;
            geometry.kind = 0;
            geometry.has_audio = false;
            geometry.visual_geometry = {0, 0, 0};
            geometry.audio_rows = 0;

            auto normalize_soundtrack = [&](const std::vector<float>& audio, int64_t channels, int64_t sample_rate) {
                const int64_t rate = (sample_rate > 0) ? sample_rate : audio_target_rate;
                auto waveform = normalize_audio_condition(audio, channels, rate, audio_target_rate, ref_max_duration);
                geometry.has_audio = true;
                geometry.audio_rows = audio_condition_rows((int64_t)waveform.size() / 2);
                ref_audio_waveforms.push_back(std::move(waveform));
            };

            if (auto* image = std::get_if<ImageReference>(&ref)) {
                auto normalized = normalize_image_reference(image->image, canvas_multiple(), reference_image_short_edge_);
                ref_images.push_back(normalized);
                geometry.visual_geometry = {
                    1,
                    (int64_t)normalized.height() / spatial_ratio,
                    (int64_t)normalized.width() / spatial_ratio
                };
            } else if (auto* video = std::get_if<VideoReference>(&ref)) {
                geometry.kind = 1;
                if (video->frames.empty() || video->fps <= 0.0)
                    throw std::invalid_argument(
                        "MiniMaxH3Pipeline: a reference video must have frames at a positive frame rate");
                auto frames = normalize_video_condition(
                    video->frames,
                    video->fps,
                    request.num_frames,
                    canvas_multiple(),
                    canvas_short_edge_,
                    canvas_max_pixels_,
                    (double)fps_);
                auto sampled = sample_video_condition_frames(
                    frames,
                    (double)fps_,
                    (double)video_sample_fps_,
                    image_processor_config_.temporal_patch_size);
                ref_sampled_videos.push_back(std::move(sampled));
                geometry.visual_geometry = {
                    video_reference_latent_frames((int64_t)frames.size()),
                    (int64_t)frames[0].height() / spatial_ratio,
                    (int64_t)frames[0].width() / spatial_ratio
                };
                if (video->audio)
                    normalize_soundtrack(*video->audio, video->audio_channels, video->sample_rate);
            } else {
                auto& audio = std::get<AudioReference>(ref);
                geometry.kind = 2;
                normalize_soundtrack(audio.audio, audio.audio_channels, audio.sample_rate);
            }
            ref_geometries.push_back(std::move(geometry));
        }

        // The per image / video reference geometry, packed order
        // (what the reference's layout reads off the condition
        // latents, and what the rows scope validates them against).
        for (auto& g : ref_geometries)
            if (g.kind == 0 || g.kind == 1)
                ref_visual_geometries.push_back(g.visual_geometry);

        // One condition latent (and noise) per image / video
        // reference, packed order (the reference's encode_vae_condition
        // outputs, the caller-passed posterior samples).
        if (options.condition_latents.size() != ref_visual_geometries.size() || options.condition_noise.size() != ref_visual_geometries.size())
            throw std::invalid_argument(
                "MiniMaxH3Pipeline: the ref2va request needs one condition latent and one condition noise per image and video reference");

        // The vision inputs: the image references in one batch, each
        // video reference's 2 fps frames in their own video batch
        // (each on its own canvas), concatenated in packed order
        // (the reference's single processor call over the stacked
        // videos).
        vision = Qwen3VLImageProcessor::preprocess_images(ref_images, image_processor_config_);
        const int64_t merge_size = image_processor_config_.merge_size;
        for (auto& grid : vision->grid_thw)
            image_token_counts.push_back((grid[0] * grid[1] * grid[2]) / (merge_size * merge_size));
        for (auto& sampled : ref_sampled_videos) {
            auto video = Qwen3VLImageProcessor::preprocess_video(sampled.frames, image_processor_config_);
            video_pixel_values.insert(video_pixel_values.end(), video.pixel_values.begin(), video.pixel_values.end());
            video_grid_thw.insert(video_grid_thw.end(), video.grid_thw.begin(), video.grid_thw.end());
            video_block_token_counts.push_back((video.grid_thw[0][1] * video.grid_thw[0][2]) / (merge_size * merge_size));
            video_block_timestamps.push_back(sampled.block_timestamps);
        }
    }

    std::vector<int> token_ids;
    std::vector<int32_t> text_token_tags;
    if (fl2va) {
        const int64_t merge_size = image_processor_config_.merge_size;
        const int vision_start_id = tokenizer_.convert_tokens_to_ids(kVisionStart);
        const int image_pad_id = tokenizer_.convert_tokens_to_ids(kImagePad);
        const int vision_end_id = tokenizer_.convert_tokens_to_ids(kVisionEnd);

        for (size_t index = 0; index < keyframes.size(); ++index) {
            const int64_t num_image_tokens =
                (vision->grid_thw[index][0] * vision->grid_thw[index][1] * vision->grid_thw[index][2])
                / (merge_size * merge_size);

            auto label_ids = tokenizer_.encode("<Picture " + std::to_string(index + 1) + ">: ");
            token_ids.insert(token_ids.end(), label_ids.begin(), label_ids.end());
            text_token_tags.insert(text_token_tags.end(), label_ids.size(), (int32_t)text_tag);

            token_ids.push_back(vision_start_id);
            token_ids.insert(token_ids.end(), (size_t)num_image_tokens, image_pad_id);
            token_ids.push_back(vision_end_id);
            text_token_tags.insert(text_token_tags.end(), 2 + (size_t)num_image_tokens, (int32_t)video_tag);
        }

        auto prompt_ids = tokenizer_.encode(options.prompt);
        token_ids.insert(token_ids.end(), prompt_ids.begin(), prompt_ids.end());
        text_token_tags.insert(text_token_tags.end(), prompt_ids.size(), (int32_t)text_tag);
    } else if (ref2va) {
        // ref2va: per reference (packed order) the label and vision
        // blocks, then the prompt verbatim; the label and prompt rows
        // are tagged text, the vision blocks video.
        auto [present_ids, present_tags] = build_ref2va_presentation(
            tokenizer_,
            options.prompt,
            ref_geometries,
            image_token_counts,
            video_block_token_counts,
            video_block_timestamps,
            text_tag,
            video_tag);
        token_ids.assign(present_ids.begin(), present_ids.end());
        text_token_tags = std::move(present_tags);
    } else {
        token_ids = tokenizer_.encode(options.prompt);
    }
    const int64_t num_text_tokens = (int64_t)token_ids.size();

    // 4. Build the packed layout (host side).
    const int64_t C = vae_latent_channels();
    const int64_t T_l = request.num_latent_frames;
    const int64_t H_l = request.latent_height;
    const int64_t W_l = request.latent_width;
    const int64_t N_a = request.num_audio_latents;
    const int64_t A_c = audio_latent_channels();

    auto layout = ref2va
        ? build_ref2va_layout(
            num_text_tokens,
            text_token_tags,
            ref_geometries,
            T_l,
            H_l,
            W_l,
            N_a,
            patch_size,
            2, // audio_channels (stereo)
            audio_tag,
            video_tag)
        : build_layout(
            num_text_tokens,
            T_l,
            H_l,
            W_l,
            N_a,
            patch_size,
            2, // audio_channels (stereo)
            audio_tag,
            video_tag,
            text_tag,
            keyframe_anchors,
            text_token_tags
        );
    const int64_t sequence_length = layout.sequence_length;
    const int64_t num_video_rows = layout.num_video_rows;
    const int64_t num_condition_video_rows = layout.num_condition_video_rows;
    const int64_t num_generated_video_rows = num_video_rows - num_condition_video_rows;
    const int64_t num_audio_rows = layout.num_audio_rows;
    const int64_t num_condition_audio_rows = layout.num_condition_audio_rows;
    const int64_t patch_dim = C * patch_t * patch_h * patch_w;

    // 5. Build the per-step timestep plan and the two schedules (host
    //    side). The schedule holds num_inference_steps sigmas and
    //    drives num_inference_steps - 1 model evaluations (the
    //    terminal sigma is never conditioned on), so the fold runs
    //    over the schedule's size, as the reference loops over
    //    `scheduler.timesteps`.
    //
    // The reference's build_row_timesteps collapses a step's distinct
    // timesteps (torch.unique): one when two of the row timesteps
    // collide in float32, up to four in the ref2va request (the
    // generated video, the reference audio held at the reference
    // audio timestep, the keyframe / reference video anchors, and
    // the audio), three in the fl2va request, two in the t2va.
    // The folded graph carries a fixed-shape timestep tensor, so
    // every step is padded to the four values; a collision
    // duplicates the entry, and the transformer's identical
    // embeddings make the pad unobservable.
    const int64_t n_steps = options.num_inference_steps;
    auto video_schedule = std::make_shared<Schedule>(scheduler_.schedule(n_steps));
    auto audio_schedule = std::make_shared<Schedule>(audio_scheduler_.schedule(n_steps));

    const int64_t n_iter = (int64_t)video_schedule->size();
    if ((int64_t)audio_schedule->size() != n_iter)
        throw std::invalid_argument("MiniMaxH3Pipeline: the video and audio schedules must have the same number of steps");

    auto plan = std::make_shared<std::vector<std::pair<std::array<float, 4>, std::vector<int32_t>>>>(n_iter);
    for (int64_t i = 0; i < n_iter; ++i) {
        auto row = build_row_timesteps(
            layout.video_indices,
            layout.audio_indices,
            layout.num_condition_video_rows,
            layout.num_condition_audio_rows,
            num_text_tokens,
            video_schedule->timesteps()[i],
            audio_schedule->timesteps()[i],
            std::max(video_schedule->timesteps()[i], keyframe_noise_aug),
            1.0f // condition_audio_timestep (the ref2va reference audio rows; unused otherwise)
        );

        auto& [timestep, timestep_indices] = (*plan)[(size_t)i];
        timestep[0] = row.unique_timesteps[0];
        timestep[1] = row.unique_timesteps.size() > 1 ? row.unique_timesteps[1] : row.unique_timesteps[0];
        timestep[2] = row.unique_timesteps.size() > 2 ? row.unique_timesteps[2] : timestep[1];
        timestep[3] = row.unique_timesteps.size() > 3 ? row.unique_timesteps[3] : timestep[2];
        timestep_indices.assign(row.timestep_indices.begin(), row.timestep_indices.end());
    }

    // The fl2va text encoding inputs (host side): the processor's
    // Qwen-internal modality run ids (0 text, 1 image, 2 video), the
    // (3, 1, S) mrope position grid they drive, and the flat positions
    // of the image pad tokens. The video run id is a value that never
    // appears in the fl2va sequence: the reference resolves it as the
    // tokenizer's video pad token id, which likewise never appears
    // here (only the image pads do).
    std::vector<int64_t> text_position_ids;
    std::vector<float> pixel_values;
    std::vector<std::array<int64_t, 3>> grid_thw;
    std::vector<int32_t> image_positions;
    std::vector<int32_t> video_positions;
    if (fl2va) {
        std::vector<int32_t> token_ids_i32(token_ids.begin(), token_ids.end());
        const int32_t image_pad_id = (int32_t)tokenizer_.convert_tokens_to_ids(kImagePad);
        auto mm_types = Qwen3VLImageProcessor::create_mm_token_type_ids(
            token_ids_i32,
            image_pad_id,
            std::numeric_limits<int32_t>::min()
        );

        auto [grid, deltas] = Qwen3VLModel::get_rope_index(
            token_ids_i32,
            mm_types,
            1,
            num_text_tokens,
            vision->grid_thw,
            {}, // video grids
            image_processor_config_.merge_size,
            {} // attention mask (no padding)
        );
        text_position_ids = grid;

        for (size_t i = 0; i < token_ids_i32.size(); ++i)
            if (token_ids_i32[i] == image_pad_id)
                image_positions.push_back((int32_t)i);

        pixel_values = vision->pixel_values;
        grid_thw = vision->grid_thw;
    } else if (ref2va) {
        // The ref2va text encoding inputs: the same, with the video
        // run id the tokenizer's real video pad token (the reference
        // presentation's per-block pad) and the per-video grid
        // batch; the image positions are the image pad tokens
        // alone (the video pads are the video positions).
        std::vector<int32_t> token_ids_i32(token_ids.begin(), token_ids.end());
        const int32_t image_pad_id = (int32_t)tokenizer_.convert_tokens_to_ids(kImagePad);
        const int32_t video_pad_id = (int32_t)tokenizer_.convert_tokens_to_ids(kVideoPad);
        auto mm_types = Qwen3VLImageProcessor::create_mm_token_type_ids(token_ids_i32, image_pad_id, video_pad_id);

        auto [grid, deltas] = Qwen3VLModel::get_rope_index(
            token_ids_i32,
            mm_types,
            1,
            num_text_tokens,
            vision->grid_thw,
            video_grid_thw,
            image_processor_config_.merge_size,
            {} // attention mask (no padding)
        );
        text_position_ids = grid;

        for (size_t i = 0; i < token_ids_i32.size(); ++i) {
            if (token_ids_i32[i] == image_pad_id)
                image_positions.push_back((int32_t)i);
            else if (token_ids_i32[i] == video_pad_id)
                video_positions.push_back((int32_t)i);
        }

        pixel_values = vision->pixel_values;
        grid_thw = vision->grid_thw;
    }

    // 6. Text encoding (graph): the Qwen3-VL conditioner, reading the
    //    hidden state the transformer conditions on. The t2va prompt
    //    runs the text tower alone (the arange position grid); the
    //    fl2va presentation runs the vision path with the host-computed
    //    mrope grid.
    auto prompt_embeds = computation_.scope([this, token_ids, num_text_tokens, fl2va, ref2va, text_position_ids, pixel_values, grid_thw, video_pixel_values, video_grid_thw, video_positions, image_positions](Scope scope) -> Tensor {
        auto input_ids = scope.context().create<int32_t>({1, num_text_tokens}, [token_ids](std::mt19937&) {
            return std::vector<int32_t>(token_ids.begin(), token_ids.end());
        });
        auto attention_mask = scope.context().create<float>({1, num_text_tokens}, [num_text_tokens](std::mt19937&) {
            return std::vector<float>((size_t)num_text_tokens, 1.0f);
        });

        std::optional<Tensor> position_ids = std::nullopt;
        std::optional<Tensor> pixel_values_tensor = std::nullopt;
        std::optional<Tensor> video_pixel_values_tensor = std::nullopt;
        if (fl2va || ref2va) {
            position_ids = scope.context().create<int32_t>({3, 1, num_text_tokens}, [text_position_ids](std::mt19937&) {
                std::vector<int32_t> out(text_position_ids.size());
                for (size_t i = 0; i < text_position_ids.size(); ++i)
                    out[i] = (int32_t)text_position_ids[i];
                return out;
            });
            const int64_t patch_channels =
                3 * image_processor_config_.temporal_patch_size * image_processor_config_.patch_size * image_processor_config_.patch_size;
            pixel_values_tensor = scope.context().create<float>(
                {(int64_t)pixel_values.size() / patch_channels, patch_channels},
                [pixel_values](std::mt19937&) {
                    return pixel_values;
                });
            if (ref2va) {
                // The video pixel values: the per-video temporal
                // batches concatenated, one row per temporal patch
                // (each video's own grid, in packed order).
                video_pixel_values_tensor = scope.context().create<float>(
                    {(int64_t)video_pixel_values.size() / patch_channels, patch_channels},
                    [video_pixel_values](std::mt19937&) {
                        return video_pixel_values;
                    });
            }
        }

        std::map<size_t, Tensor> extract;
        extract[(size_t)this->text_encoder_layer_] = Tensor();
        this->text_encoder_.model().forward(
            scope,
            input_ids,
            attention_mask,
            position_ids,
            pixel_values_tensor,
            grid_thw,
            image_positions,
            video_pixel_values_tensor,
            video_grid_thw,
            video_positions,
            &extract
        );
        return extract.at((size_t)this->text_encoder_layer_);
    });

    // 7. Layout tensors (constants): the float64 position grid cast to
    //    the compute dtype, and the per-row modality tags and indices.
    auto position_ids = computation_.state({sequence_length, 3}, [layout](std::mt19937&) {
        std::vector<float> out(layout.position_ids.size());
        for (size_t i = 0; i < layout.position_ids.size(); ++i)
            out[i] = (float)layout.position_ids[i];
        return out;
    });
    auto token_tags = computation_.state({sequence_length}, [layout](std::mt19937&) {
        return std::vector<int32_t>(layout.token_tags.begin(), layout.token_tags.end());
    });
    auto video_indices = computation_.state({num_video_rows}, [layout](std::mt19937&) {
        return std::vector<int32_t>(layout.video_indices.begin(), layout.video_indices.end());
    });
    auto audio_indices = computation_.state({num_audio_rows}, [layout](std::mt19937&) {
        return std::vector<int32_t>(layout.audio_indices.begin(), layout.audio_indices.end());
    });
    auto text_indices = computation_.state({num_text_tokens}, [layout](std::mt19937&) {
        return std::vector<int32_t>(layout.text_indices.begin(), layout.text_indices.end());
    });

    // The denormalization constants the pipeline applies around the
    // decodes, as in the reference. The vectors are captured by value:
    // the providers run at execution time, after this pipeline object
    // (and its config members) has been destroyed by the caller.
    auto vae_mean = computation_.state({C, 1, 1, 1}, [mean = vae_.config().latents_mean, C](std::mt19937&) {
        std::vector<float> out((size_t)C);
        for (int64_t c = 0; c < C; ++c)
            out[(size_t)c] = c < (int64_t)mean.size() ? mean[(size_t)c] : 0.0f;
        return out;
    });
    auto vae_std = computation_.state({C, 1, 1, 1}, [stds = vae_.config().latents_std, C](std::mt19937&) {
        std::vector<float> out((size_t)C);
        for (int64_t c = 0; c < C; ++c)
            out[(size_t)c] = c < (int64_t)stds.size() ? stds[(size_t)c] : 1.0f;
        return out;
    });
    auto audio_mean = computation_.state({A_c, 1}, [mean = audio_vae_.config().latents_mean, A_c](std::mt19937&) {
        std::vector<float> out((size_t)A_c);
        for (int64_t c = 0; c < A_c; ++c)
            out[(size_t)c] = c < (int64_t)mean.size() ? mean[(size_t)c] : 0.0f;
        return out;
    });
    auto audio_std = computation_.state({A_c, 1}, [stds = audio_vae_.config().latents_std, A_c](std::mt19937&) {
        std::vector<float> out((size_t)A_c);
        for (int64_t c = 0; c < A_c; ++c)
            out[(size_t)c] = c < (int64_t)stds.size() ? stds[(size_t)c] : 1.0f;
        return out;
    });

    // ImageNet's pixel convention: the video VAE decodes into
    // (x - pixel_mean) / pixel_std RGB, which the pipeline reverts
    // (MiniMaxH3ModularPipeline.pixel_mean / pixel_std).
    auto pixel_mean = computation_.state({3, 1, 1, 1}, [](std::mt19937&) {
        return std::vector<float>({0.485f, 0.456f, 0.406f});
    });
    auto pixel_std = computation_.state({3, 1, 1, 1}, [](std::mt19937&) {
        return std::vector<float>({0.229f, 0.224f, 0.225f});
    });

    // 8. Prepare the initial rows (graph): the condition rows (the
    //    fl2va keyframe anchors or the ref2va image / video
    //    references, each mixed at the 0.999 noise level and
    //    re-imposed there for every step) and the generated video
    //    noise, both patchified; the generated audio noise, with the
    //    ref2va reference soundtracks encoded and prepended.
    auto rows = computation_.scope([this, options, &vae_mean, &vae_std, &audio_mean, &audio_std, C, T_l, H_l, W_l, N_a, A_c, ref2va, ref_visual_geometries, ref_audio_waveforms, num_condition_video_rows, num_generated_video_rows, num_video_rows, num_audio_rows, patch_t, ps, patch_dim](Scope scope) -> std::vector<Tensor> {
        // Condition rows: the fl2va keyframes or the ref2va image /
        // video references (packed order). The reference's
        // encode_vae_condition recipe, minus the VAE encoding itself
        // (the caller passes the sampled posterior): the float16
        // round trip of the sampled latent, the (x - mean) / std
        // normalization, and the 0.999-level noise mix.
        // (1, C, T_k, H_k, W_k) -> (T_k * rows_per_frame, patch_dim).
        std::vector<Tensor> video_parts;
        for (size_t k = 0; k < options.condition_latents.size(); ++k) {
            int64_t T_k, H_k, W_k;
            if (ref2va) {
                const auto& g = ref_visual_geometries[k];
                T_k = g[0];
                H_k = g[1];
                W_k = g[2];
            } else {
                T_k = 1;
                H_k = H_l;
                W_k = W_l;
            }
            // cond: (C, T_k, H_k, W_k) - the reference's posterior
            // sample, fp32, unnormalized.
            auto cond = *options.condition_latents[k];
            if (cond.shape()[0] != C || cond.shape()[1] != T_k || cond.shape()[2] != H_k || cond.shape()[3] != W_k)
                throw std::runtime_error(
                    "MiniMaxH3Pipeline: the " + std::to_string(k) + "-th condition latent does not match its reference's geometry");
            // The reference rounds the sampled latent to float16
            // (~11 bits of every conditioning latent) before
            // normalizing: the cast pair is that round trip.
            auto cond_round = Tensor(scope.runtime().cast(*cond, GGML_TYPE_F16), cond.shape());
            auto cond_fp = Tensor(scope.runtime().cast(*cond_round, cond.dtype()), cond.shape());
            // (x - mean) / std; vae_mean / vae_std are (C, 1, 1, 1).
            auto cond_norm = (cond_fp - *vae_mean) / *vae_std;
            // Mix the reference's noise in at the 0.999 level.
            auto noised = scheduler_.scale_noise(scope, cond_norm, keyframe_noise_aug, *options.condition_noise[k]);
            // Patchify: (C, T_k, H_k, W_k) -> (T_k * rows_per_frame, patch_dim).
            auto packed = patchify_video_rows(noised, C, T_k / patch_t, H_k / ps, W_k / ps, patch_t, ps);
            video_parts.push_back(packed.reshape({1, (int64_t)packed.shape()[0], patch_dim}));
        }

        // Generated video rows: (C, T_l, H_l, W_l) -> (1, N_gen,
        // patch_dim).
        Tensor generated;
        if (options.latents) {
            auto rows_ = patchify_video_rows(**options.latents, C, T_l / patch_t, H_l / ps, W_l / ps, patch_t, ps);
            generated = rows_.reshape({1, num_generated_video_rows, patch_dim});
        } else {
            auto volume = scope.context().create<float>({C, T_l, H_l, W_l}, [C, T_l, H_l, W_l](std::mt19937& rng) {
                std::vector<float> noise((size_t)C * (size_t)T_l * (size_t)H_l * (size_t)W_l);
                std::normal_distribution<float> normal(0.0f, 1.0f);
                for (auto& v : noise)
                    v = normal(rng);
                return noise;
            });
            auto rows_ = patchify_video_rows(volume, C, T_l / patch_t, H_l / ps, W_l / ps, patch_t, ps);
            generated = rows_.reshape({1, num_generated_video_rows, patch_dim});
        }

        // The video rows the transformer reads: the condition rows
        // first, the generated rows after (the reference's
        // `cat([condition_rows, block_state.latents], dim=1)`).
        Tensor video;
        if (video_parts.empty()) {
            video = generated;
        } else {
            std::vector<Tensor> all = video_parts;
            all.push_back(generated);
            video = Tensor::cat(all, 1);
        }

        // Generated audio rows: (2, A_c, N_a) -> (1, 2 * N_a, A_c).
        Tensor audio;
        if (options.audio_latents) {
            auto a = (**options.audio_latents).permute({0, 2, 1}).contiguous();
            audio = a.reshape({2 * N_a, A_c}).reshape({1, 2 * N_a, A_c});
        } else {
            auto a = scope.context().create<float>({2, A_c, N_a}, [A_c, N_a](std::mt19937& rng) {
                std::vector<float> noise(2 * (size_t)A_c * (size_t)N_a);
                std::normal_distribution<float> normal(0.0f, 1.0f);
                for (auto& v : noise)
                    v = normal(rng);
                return noise;
            });
            auto r = a.permute({0, 2, 1}).contiguous();
            audio = r.reshape({2 * N_a, A_c}).reshape({1, 2 * N_a, A_c});
        }

        // The ref2va reference audio rows (packed order of the audio-
        // bearing references): the audio VAE's encode of the normalized
        // soundtrack - the posterior mode, never sampled - normalized.
        // They ride through the loop clean at the reference audio
        // timestep (the loop never writes the reference rows).
        if (ref2va && !ref_audio_waveforms.empty()) {
            std::vector<Tensor> audio_parts;
            for (size_t k = 0; k < ref_audio_waveforms.size(); ++k) {
                const auto& waveform = ref_audio_waveforms[k];
                const int64_t L = (int64_t)waveform.size() / 2;
                auto wave = scope.context().create<float>({2, L}, [waveform](std::mt19937&) {
                    return waveform;
                });
                audio_parts.push_back(reference_audio_rows(scope, audio_vae_, wave, *audio_mean, *audio_std));
            }
            std::vector<Tensor> all = audio_parts;
            all.push_back(audio);
            audio = Tensor::cat(all, 1);
        }

        return {video, audio};
    });

    // 9. Denoise (graph): one transformer forward per step over the
    //    packed sequence (the released transformer for the t2va /
    //    fl2va requests, transformer_ref for the ref2va ones),
    //    stepping only the generated video rows down the video
    //    schedule and the generated audio rows down the audio one;
    //    the condition rows are re-imposed by construction (they are
    //    only ever re-catted, never written).
    auto rows_final = rows.fold(n_iter, [this, &prompt_embeds, &position_ids, &token_tags, &video_indices, &audio_indices, &text_indices, plan, video_schedule, audio_schedule, sequence_length, ref2va, num_condition_video_rows, num_generated_video_rows, num_condition_audio_rows, num_audio_rows](Scope scope, size_t& i, std::vector<Tensor> rows) -> std::vector<Tensor> {
        auto video_rows = rows[0];
        auto audio_rows = rows[1];

        // The per-step (timestep, timestep_indices) pair, rewritten on
        // every iteration (i is the repeat scope's iteration clock).
        auto timestep = scope.context().value<float>({4}, [&i, plan](std::mt19937&) {
            return std::vector<float>((*plan)[i].first.begin(), (*plan)[i].first.end());
        });
        auto timestep_indices = scope.context().value<int32_t>({sequence_length}, [&i, plan](std::mt19937&) {
            return (*plan)[i].second;
        });

        auto& denoiser = ref2va ? transformer_ref_.value() : transformer_;
        auto [video_pred, audio_pred] = denoiser.forward(
            scope,
            video_rows,
            audio_rows,
            *prompt_embeds,
            timestep,
            timestep_indices,
            *token_tags,
            *position_ids,
            *video_indices,
            *audio_indices,
            *text_indices
        );

        // The schedule scalars of every step, rewritten on every
        // iteration: the body is built once (with i = 0), so reading
        // (*schedule)[i] as a value here would freeze iteration 0's
        // Step into the graph.
        auto step_scalar = [scope, &i](const std::shared_ptr<Schedule>& schedule, size_t field) {
            return scope.context().value<float>({}, [schedule, field, &i](std::mt19937&) {
                const auto step = (*schedule)[(size_t)i];
                return std::vector<float>{field == 0 ? step.timestep : (field == 1 ? step.sigma : step.sigma_next)};
            });
        };

        // The generated rows only: the condition rows of the packed
        // sequence (the first num_condition_video_rows) are stepped
        // out (the reference's `noise_pred[0, n_cond:]` /
        // `latents[n_cond:]`), stepped, and re-catted in place.
        auto generated_pred = video_pred.narrow(1, num_condition_video_rows, num_generated_video_rows);
        auto generated_rows = video_rows.narrow(1, num_condition_video_rows, num_generated_video_rows);
        auto generated_next = scheduler_.step(
            scope,
            generated_pred,
            generated_rows,
            step_scalar(video_schedule, 0),
            step_scalar(video_schedule, 1),
            step_scalar(video_schedule, 2)
        );
        auto video_next = (num_condition_video_rows > 0)
            ? Tensor::cat({video_rows.narrow(1, 0, num_condition_video_rows), generated_next}, 1)
            : generated_next;
        // The generated audio rows only: the ref2va reference rows
        // (the first num_condition_audio_rows) are stepped out,
        // stepped, and re-catted in place, exactly as the video
        // condition rows are (the reference's
        // `audio_latents[num_condition_audio_rows:] = step(...)`).
        auto generated_audio_pred = audio_pred.narrow(1, num_condition_audio_rows, num_audio_rows - num_condition_audio_rows);
        auto generated_audio_rows = audio_rows.narrow(1, num_condition_audio_rows, num_audio_rows - num_condition_audio_rows);
        auto generated_audio_next = audio_scheduler_.step(
            scope,
            generated_audio_pred,
            generated_audio_rows,
            step_scalar(audio_schedule, 0),
            step_scalar(audio_schedule, 1),
            step_scalar(audio_schedule, 2)
        );
        auto audio_next = (num_condition_audio_rows > 0)
            ? Tensor::cat({audio_rows.narrow(1, 0, num_condition_audio_rows), generated_audio_next}, 1)
            : generated_audio_next;

        return {video_next, audio_next};
    });

    // 10. Decode (graph): the generated video rows are unpatchified,
    //     denormalized and VAE-decoded; the fl2va condition rows are
    //     the anchors, not output, and are dropped here. The audio is
    //     denormalized and decoded.
    return computation_.scope([this, &rows_final, &prompt_embeds, &vae_mean, &vae_std, &pixel_mean, &pixel_std, &audio_mean, &audio_std, C, T_l, H_l, W_l, N_a, A_c, patch_t, ps, num_condition_video_rows, num_generated_video_rows, num_condition_audio_rows, num_audio_rows, output_prompt_embeds = options.output_prompt_embeds](Scope scope) -> std::vector<Tensor> {
        auto final_rows = *rows_final;
        auto video_rows = final_rows[0];
        auto audio_rows = final_rows[1];

        // Video: (1, N_gen, patch_dim) -> (C, T_l, H_l, W_l) ->
        // pixels.
        auto generated_rows = (num_condition_video_rows > 0)
            ? video_rows.narrow(1, num_condition_video_rows, num_generated_video_rows)
            : video_rows;
        auto video_volume = unpatchify_video_rows(generated_rows.squeeze(0), C, T_l / patch_t, H_l / ps, W_l / ps, patch_t, ps);
        auto video_denorm = video_volume * *vae_std + *vae_mean;
        auto video = (vae_.decode(scope, video_denorm) * *pixel_std + *pixel_mean).clamp(0.0f, 1.0f);

        // Audio: the generated rows (the ref2va reference rows are
        // the anchors, not output, and are dropped here) -
        // (1, 2 * N_a, A_c) -> (2, A_c, N_a) -> (1, 2, samples). The
        // decode output length is the VAE's own (the causal decoder
        // pads past N_a * hop), as in the reference.
        auto generated_audio_rows = (num_condition_audio_rows > 0)
            ? audio_rows.narrow(1, num_condition_audio_rows, num_audio_rows - num_condition_audio_rows)
            : audio_rows;
        auto audio_batched = generated_audio_rows.squeeze(0).reshape({2, N_a, A_c}).permute({0, 2, 1}).contiguous();
        auto audio_denorm = audio_batched * *audio_std + *audio_mean;
        auto audio = audio_vae_.decode(scope, audio_denorm).reshape({1, 2, -1});

        std::vector<Tensor> out = {video, audio};
        if (output_prompt_embeds)
            out.push_back(*prompt_embeds);
        return out;
    });
}
