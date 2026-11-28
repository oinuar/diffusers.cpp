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
        // The t2va path has no keyframe to take the aspect ratio from,
        // so MiniMax-H3 generates on its own 16:9 canvas.
        double aspect_width = 16.0;
        double aspect_height = 9.0;
        double ratio = aspect_width / aspect_height;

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

        res.height = std::max<int64_t>(canvas_multiple, py_round(h / (double)canvas_multiple) * canvas_multiple);
        res.width = std::max<int64_t>(canvas_multiple, py_round(w / (double)canvas_multiple) * canvas_multiple);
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
    int64_t text_tag
) {
    int64_t patch_h = patch_size[1];
    int64_t patch_w = patch_size[2];
    int64_t rows_per_frame = (latent_height / patch_h) * (latent_width / patch_w);
    int64_t num_audio_rows = num_audio_latents * audio_channels;
    int64_t num_video_rows = num_latent_frames * rows_per_frame;
    // t2va: no keyframe anchors, so no condition rows.
    int64_t sequence_length = num_text_tokens + num_audio_rows + num_video_rows;

    int64_t audio_start = num_text_tokens;
    int64_t video_start = audio_start + num_audio_rows;

    double sqrt_area = std::sqrt((double)latent_height * (double)latent_width);
    auto height_grid = spatial_position_grid(latent_height, patch_h, sqrt_area);
    auto width_grid = spatial_position_grid(latent_width, patch_w, sqrt_area);
    auto temporal = temporal_position_grid(num_latent_frames, (double)num_text_tokens);

    Layout layout;
    layout.sequence_length = sequence_length;
    layout.num_video_rows = num_video_rows;
    layout.num_audio_rows = num_audio_rows;
    layout.num_text_tokens = num_text_tokens;
    layout.position_ids.assign((size_t)sequence_length * 3, 0.0);
    layout.token_tags.assign((size_t)sequence_length, (int32_t)text_tag);

    // Text rows sit on the time axis at their row index.
    for (int64_t i = 0; i < num_text_tokens; ++i)
        layout.position_ids[(size_t)i * 3 + 0] = (double)i;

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

    // Row indices (t2va: the video rows are the tail of the sequence,
    // the audio rows the middle, the text rows the head).
    layout.video_indices.resize((size_t)num_video_rows);
    for (int64_t i = 0; i < num_video_rows; ++i)
        layout.video_indices[(size_t)i] = (int32_t)(video_start + i);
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
        float max_duration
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
    const std::filesystem::path& path
) {
    // 1. Initialize the components from their config files. The VAEs
    //    have Config::from_file; the transformer and text encoder
    //    configs are parsed inline (their from_file lands with the
    //    GGUF conversion support, task 22).
    auto vae_config = AutoencoderKLMiniMaxH3::Config::from_file(path / "vae" / "config.json");
    auto audio_vae_config = AutoencoderKLMiniMaxH3Audio::Config::from_file(path / "audio_vae" / "config.json");

    MiniMaxH3Transformer3DModel::Config transformer_config;
    {
        std::ifstream file(path / "transformer" / "config.json");
        if (!file.is_open())
            throw std::runtime_error("Failed to open configuration file: " + (path / "transformer" / "config.json").string());
        json j;
        file >> j;

        read(j, "num_attention_heads", transformer_config.num_attention_heads);
        read(j, "attention_head_dim", transformer_config.attention_head_dim);
        read(j, "hidden_size", transformer_config.hidden_size);
        read(j, "num_layers", transformer_config.num_layers);
        read(j, "num_refiner_layers", transformer_config.num_refiner_layers);
        read(j, "ffn_dim", transformer_config.ffn_dim);
        read(j, "in_channels", transformer_config.in_channels);
        read(j, "audio_in_channels", transformer_config.audio_in_channels);
        read(j, "patch_size", transformer_config.patch_size);
        read(j, "text_dim", transformer_config.text_dim);
        read(j, "freq_dim", transformer_config.freq_dim);
        read(j, "time_embed_hidden_dim", transformer_config.time_embed_hidden_dim);
        read(j, "time_embed_dim", transformer_config.time_embed_dim);
        read(j, "rope_freq_dim", transformer_config.rope_freq_dim);
        read(j, "rope_theta", transformer_config.rope_theta);
        read(j, "norm_eps", transformer_config.norm_eps);
        read(j, "qk_norm_eps", transformer_config.qk_norm_eps);
        read(j, "final_norm_eps", transformer_config.final_norm_eps);
    }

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
    {
        GGUFLoaderVisitor loader(text_encoder_context, path / "text_encoder");
        RethrowVisitor visitor(loader);
        text_encoder.accept(visitor);
        visitor.rethrow();
        loader.validate();
    }

    // 3. Load the tokenizer.
    auto tokenizer = Qwen2TokenizerFast::from_pretrained(path / "tokenizer");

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
        Computation<void>({&vae_context, &audio_vae_context, &transformer_context, &text_encoder_context}),
        transformer_config.patch_size,
        768,
        768 * 1344,
        50,
        24.0f,
        5.0f,
        15.0f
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
        fps_,
        min_duration_,
        max_duration_
    );

    // 2. Apply the per-request sigma-shift overrides.
    if (options.flow_shift)
        scheduler_.set_shift(*options.flow_shift);
    if (options.audio_flow_shift)
        audio_scheduler_.set_shift(*options.audio_flow_shift);

    // 3. Tokenize the prompt (host side).
    auto token_ids = tokenizer_.encode(options.prompt);
    const int64_t num_text_tokens = (int64_t)token_ids.size();

    // 4. Build the packed layout (host side).
    const int64_t C = vae_latent_channels();
    const int64_t T_l = request.num_latent_frames;
    const int64_t H_l = request.latent_height;
    const int64_t W_l = request.latent_width;
    const int64_t N_a = request.num_audio_latents;
    const int64_t A_c = audio_latent_channels();

    auto layout = build_layout(
        num_text_tokens,
        T_l,
        H_l,
        W_l,
        N_a,
        patch_size,
        2, // audio_channels (stereo)
        audio_tag,
        video_tag,
        text_tag
    );
    const int64_t sequence_length = layout.sequence_length;
    const int64_t num_video_rows = layout.num_video_rows;
    const int64_t num_audio_rows = layout.num_audio_rows;
    const int64_t patch_dim = C * patch_t * patch_h * patch_w;

    // 5. Build the per-step timestep plan and the two schedules (host
    //    side). The schedule holds num_inference_steps sigmas and
    //    drives num_inference_steps - 1 model evaluations (the
    //    terminal sigma is never conditioned on), so the fold runs
    //    over the schedule's size, as the reference loops over
    //    `scheduler.timesteps`.
    //
    // The reference's build_row_timesteps collapses a step's distinct
    // timesteps (torch.unique): one when the video and audio
    // timesteps of a step collide in float32, two otherwise. The
    // folded graph carries a fixed-shape timestep tensor, so every
    // step is padded to the two values the t2va row assignment draws
    // on; a collision duplicates the entry, and the transformer's two
    // identical embeddings make the pad unobservable.
    const int64_t n_steps = options.num_inference_steps;
    auto video_schedule = std::make_shared<Schedule>(scheduler_.schedule(n_steps));
    auto audio_schedule = std::make_shared<Schedule>(audio_scheduler_.schedule(n_steps));

    const int64_t n_iter = (int64_t)video_schedule->size();
    if ((int64_t)audio_schedule->size() != n_iter)
        throw std::invalid_argument("MiniMaxH3Pipeline: the video and audio schedules must have the same number of steps");

    auto plan = std::make_shared<std::vector<std::pair<std::array<float, 2>, std::vector<int32_t>>>>(n_iter);
    for (int64_t i = 0; i < n_iter; ++i) {
        auto row = build_row_timesteps(
            layout.video_indices,
            layout.audio_indices,
            0, // num_condition_video_rows (t2va)
            0, // num_condition_audio_rows (t2va)
            num_text_tokens,
            video_schedule->timesteps()[i],
            audio_schedule->timesteps()[i],
            1.0f, // condition_video_timestep (unused for t2va)
            1.0f  // condition_audio_timestep (unused for t2va)
        );

        auto& [timestep, timestep_indices] = (*plan)[(size_t)i];
        timestep[0] = row.unique_timesteps[0];
        timestep[1] = row.unique_timesteps.size() > 1 ? row.unique_timesteps[1] : row.unique_timesteps[0];
        timestep_indices.assign(row.timestep_indices.begin(), row.timestep_indices.end());
    }

    // 6. Text encoding (graph): the Qwen3-VL text tower, reading the
    //    hidden state the transformer conditions on.
    auto prompt_embeds = computation_.scope([this, token_ids, num_text_tokens](Scope scope) -> Tensor {
        auto input_ids = scope.context().create<int32_t>({1, num_text_tokens}, [token_ids](std::mt19937&) {
            return std::vector<int32_t>(token_ids.begin(), token_ids.end());
        });
        auto attention_mask = scope.context().create<float>({1, num_text_tokens}, [num_text_tokens](std::mt19937&) {
            return std::vector<float>((size_t)num_text_tokens, 1.0f);
        });

        std::map<size_t, Tensor> extract;
        extract[(size_t)this->text_encoder_layer_] = Tensor();
        this->text_encoder_.model().forward(
            scope,
            input_ids,
            attention_mask,
            std::nullopt, // position_ids (text-only)
            std::nullopt, // pixel_values
            {},
            {},
            std::nullopt, // pixel_values_videos
            {},
            {},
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

    // 8. Prepare the initial rows (graph): patchify the video noise and
    //    lay out the audio noise.
    auto rows = computation_.scope([this, options, C, T_l, H_l, W_l, N_a, A_c, num_video_rows, num_audio_rows, patch_t, ps, patch_dim](Scope scope) -> std::vector<Tensor> {
        // Video rows: (C, T_l, H_l, W_l) -> (1, N_v, patch_dim).
        Tensor video;
        if (options.latents) {
            auto rows_ = patchify_video_rows(**options.latents, C, T_l / patch_t, H_l / ps, W_l / ps, patch_t, ps);
            video = rows_.reshape({1, num_video_rows, patch_dim});
        } else {
            auto volume = scope.context().create<float>({C, T_l, H_l, W_l}, [C, T_l, H_l, W_l](std::mt19937& rng) {
                std::vector<float> noise((size_t)C * (size_t)T_l * (size_t)H_l * (size_t)W_l);
                std::normal_distribution<float> normal(0.0f, 1.0f);
                for (auto& v : noise)
                    v = normal(rng);
                return noise;
            });
            auto rows_ = patchify_video_rows(volume, C, T_l / patch_t, H_l / ps, W_l / ps, patch_t, ps);
            video = rows_.reshape({1, num_video_rows, patch_dim});
        }

        // Audio rows: (2, A_c, N_a) -> (1, 2 * N_a, A_c).
        Tensor audio;
        if (options.audio_latents) {
            auto a = (**options.audio_latents).permute({0, 2, 1}).contiguous();
            audio = a.reshape({num_audio_rows, A_c}).reshape({1, num_audio_rows, A_c});
        } else {
            auto a = scope.context().create<float>({2, A_c, N_a}, [A_c, N_a](std::mt19937& rng) {
                std::vector<float> noise(2 * (size_t)A_c * (size_t)N_a);
                std::normal_distribution<float> normal(0.0f, 1.0f);
                for (auto& v : noise)
                    v = normal(rng);
                return noise;
            });
            auto r = a.permute({0, 2, 1}).contiguous();
            audio = r.reshape({num_audio_rows, A_c}).reshape({1, num_audio_rows, A_c});
        }

        return {video, audio};
    });

    // 9. Denoise (graph): one transformer forward per step over the
    //    packed sequence, stepping the video and audio rows down their
    //    own schedules.
    auto rows_final = rows.fold(n_iter, [this, &prompt_embeds, &position_ids, &token_tags, &video_indices, &audio_indices, &text_indices, plan, video_schedule, audio_schedule, sequence_length](Scope scope, size_t& i, std::vector<Tensor> rows) -> std::vector<Tensor> {
        auto video_rows = rows[0];
        auto audio_rows = rows[1];

        // The per-step (timestep, timestep_indices) pair, rewritten on
        // every iteration (i is the repeat scope's iteration clock).
        auto timestep = scope.context().value<float>({2}, [&i, plan](std::mt19937&) {
            return std::vector<float>((*plan)[i].first.begin(), (*plan)[i].first.end());
        });
        auto timestep_indices = scope.context().value<int32_t>({sequence_length}, [&i, plan](std::mt19937&) {
            return (*plan)[i].second;
        });

        auto [video_pred, audio_pred] = transformer_.forward(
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

        auto video_next = scheduler_.step(
            scope,
            video_pred,
            video_rows,
            step_scalar(video_schedule, 0),
            step_scalar(video_schedule, 1),
            step_scalar(video_schedule, 2)
        );
        auto audio_next = audio_scheduler_.step(
            scope,
            audio_pred,
            audio_rows,
            step_scalar(audio_schedule, 0),
            step_scalar(audio_schedule, 1),
            step_scalar(audio_schedule, 2)
        );

        return {video_next, audio_next};
    });

    // 10. Decode (graph): unpatchify + denormalize + VAE-decode the
    //     video; denormalize + decode the audio.
    return computation_.scope([this, &rows_final, &vae_mean, &vae_std, &pixel_mean, &pixel_std, &audio_mean, &audio_std, C, T_l, H_l, W_l, N_a, A_c, patch_t, ps](Scope scope) -> std::vector<Tensor> {
        auto final_rows = *rows_final;
        auto video_rows = final_rows[0];
        auto audio_rows = final_rows[1];

        // Video: (1, N_v, patch_dim) -> (C, T_l, H_l, W_l) -> pixels.
        auto video_volume = unpatchify_video_rows(video_rows.squeeze(0), C, T_l / patch_t, H_l / ps, W_l / ps, patch_t, ps);
        auto video_denorm = video_volume * *vae_std + *vae_mean;
        auto video = (vae_.decode(scope, video_denorm) * *pixel_std + *pixel_mean).clamp(0.0f, 1.0f);

        // Audio: (1, 2 * N_a, A_c) -> (2, A_c, N_a) -> (1, 2,
        // samples). The decode output length is the VAE's own (the
        // causal decoder pads past N_a * hop), as in the reference.
        auto audio_batched = audio_rows.squeeze(0).reshape({2, N_a, A_c}).permute({0, 2, 1}).contiguous();
        auto audio_denorm = audio_batched * *audio_std + *audio_mean;
        auto audio = audio_vae_.decode(scope, audio_denorm).reshape({1, 2, -1});

        return {video, audio};
    });
}
