#pragma once

#include "diffusers/models/transformers/minimax_h3/MiniMaxH3Transformer3DModel.hpp"
#include "diffusers/models/autoencoders/minimax_h3/AutoencoderKLMiniMaxH3.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/AutoencoderKLMiniMaxH3Audio.hpp"
#include "Image.hpp"
#include "diffusers/schedulers/scheduling_minimax_h3/MiniMaxH3Scheduler.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLForConditionalGeneration.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLImageProcessor.hpp"
#include "transformers/models/qwen2/Qwen2TokenizerFast.hpp"
#include "ggml/Computation.hpp"
#include "ggml/Context.hpp"
#include "ggml/Tensor.hpp"
#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// The MiniMax-H3 `t2va` / `fl2va` pipeline (tasks 16, 17): a single
// packed-sequence diffusion model that generates a video and its
// stereo soundtrack from a text prompt, optionally anchored on a
// first and a last keyframe image (the `fl2va` workflow: the
// keyframes ride the packed sequence as conditioning video rows, the
// Qwen3-VL conditioner sees them as vision blocks in the
// presentation, and the denoising loop steps only the generated
// rows, re-imposing the anchors by construction).
//
// The C++ class flattens the Python modular block chain of
// diffusers/modular_pipelines/minimax_h3 (the t2va variants of the
// text-encoder / prepare-layout / prepare-latents / set-timesteps
// blocks, the denoise loop, and the decode blocks) into one graph:
//
//   1. resolve the request (canvas, frame count, latent geometry);
//   2. build the presentation (the prompt alone for `t2va`, the
//      per-keyframe "<Picture i>: " labels and vision blocks plus the
//      prompt for `fl2va`), run the Qwen3-VL conditioner over it
//      (vision tokens included for `fl2va`), and read the hidden
//      state the transformer conditions on;
//   3. build the packed layout (the float64 (t, h, w) position grid,
//      the per-row modality tags, and the three row-index tensors);
//   4. patchify the video noise and lay out the audio noise into
//      rows;
//   5. denoise: one transformer forward per step over the packed
//      sequence, stepping the video and audio rows down their own
//      schedules (shift 12.0 / 3.0);
//   6. unpatchify the video rows, denormalize and VAE-decode them to
//      pixels; denormalize the audio rows and decode them to a stereo
//      waveform.
//
// The runtime returns tensors, so operator() yields the decoded video
// (3, T, H, W) in [0, 1] and the soundtrack (1, 2, num_samples).
class MiniMaxH3Pipeline {
public:
    struct GenerationOptions {
        std::string prompt;

        // The pixel canvas. 0 / 0 resolves to the pipeline's own 16:9
        // canvas (short edge canvas_short_edge, area capped at
        // canvas_max_pixels); otherwise both must be given and
        // multiples of the canvas multiple.
        int64_t height = 0;
        int64_t width = 0;

        // The requested frame count; snapped up to the next
        // 17 * n + 5 the video VAE can encode and clamped to the
        // 5-15 second window at 24 fps.
        int64_t num_frames = 0;

        int64_t num_inference_steps = 50;

        // The `fl2va` keyframes (already placed on the request's
        // canvas by the caller, the reference's
        // preprocess_keyframe rule): the first keyframe (`image`) and
        // optionally the last (`last_image`).
        std::optional<Image> image;
        std::optional<Image> last_image;

        // Explicit noise (the C++ runtime does not draw it for the
        // tests), passed as computation inputs and dereferenced inside
        // the graph. latents: (latent_channels, num_latent_frames,
        // latent_height, latent_width); audio_latents: (2,
        // audio_latent_channels, num_audio_latents). condition_latents
        // and condition_noise: one entry per keyframe, in packed order
        // (image, last_image); condition_latents i: (latent_channels,
        // 1, latent_height, latent_width), the keyframe's posterior
        // sample (the reference's posterior.sample(generator=Generator
        // (42))), fp32, unnormalized - the pipeline applies the float16
        // round trip and the (x - latents_mean) / latents_std
        // normalization; condition_noise i: the same shape, the noise
        // the conditioning is mixed with at the 0.999 level (the
        // reference draws it off the request's generator).
        std::optional<Computation<Tensor>> latents;
        std::optional<Computation<Tensor>> audio_latents;
        std::vector<Computation<Tensor>> condition_latents;
        std::vector<Computation<Tensor>> condition_noise;

        // When set, the returned tensors hold a third entry: the
        // prompt embeddings the transformer conditions on (1,
        // num_text_tokens, hidden_size) - the selected hidden state of
        // the Qwen3-VL conditioner, the reference's
        // `block_state.prompt_embeds`.
        bool output_prompt_embeds = false;

        // Per-request sigma-shift overrides; fall back to the
        // schedulers' configured shifts (12.0 video / 3.0 audio).
        std::optional<float> flow_shift;
        std::optional<float> audio_flow_shift;
    };

    // The resolved request geometry (host side).
    struct RequestResolution {
        int64_t height = 0;        // pixel canvas
        int64_t width = 0;
        int64_t num_frames = 0;    // aligned
        int64_t num_latent_frames = 0;
        int64_t latent_height = 0;
        int64_t latent_width = 0;
        int64_t num_audio_latents = 0;
    };

    // The packed layout of one t2va / fl2va request (host side).
    // position_ids is the float64 (sequence_length, 3) (t, h, w)
    // grid; the reference builds it in float64 and downcasts to the
    // compute dtype before the transformer's rope, so the consumer
    // sees the float32 cast. The fl2va condition rows sit right after
    // the text, one block of rows per keyframe, anchored in time on
    // the keyframe they represent; video_indices carries them first.
    struct Layout {
        std::vector<double> position_ids;
        std::vector<int32_t> token_tags;
        std::vector<int32_t> video_indices;
        std::vector<int32_t> audio_indices;
        std::vector<int32_t> text_indices;

        int64_t sequence_length = 0;
        int64_t num_video_rows = 0;       // condition rows + generated rows
        int64_t num_condition_video_rows = 0;
        int64_t num_condition_audio_rows = 0;
        int64_t num_audio_rows = 0;
        int64_t num_text_tokens = 0;
    };

    // One step of the per-row timestep plan: the distinct timesteps of
    // the packed sequence, sorted, and the index of every row into them.
    struct RowTimestep {
        std::vector<float> unique_timesteps;
        std::vector<int32_t> timestep_indices;
    };

    // Mirrors the reference's canvas / frame / latent arithmetic
    // (resolve_canvas_size, align_num_frames, video_latent_num_frames,
    // audio_latent_num_frames). height / width of 0 resolve a canvas
    // from `aspect` (the pipeline's own 16:9 for t2va; the first
    // keyframe's (width, height) for fl2va). The rounding matches
    // Python's round() (half to even), which the reference relies on.
    static RequestResolution resolve_request(
        int64_t height,
        int64_t width,
        int64_t num_frames,
        int64_t canvas_multiple,
        int64_t canvas_short_edge,
        int64_t canvas_max_pixels,
        int64_t frames_per_chunk,
        int64_t latents_per_chunk,
        int64_t vae_spatial_compression_ratio,
        std::pair<int64_t, int64_t> aspect = {16, 9},
        float fps = 24.0f,
        float min_duration = 5.0f,
        float max_duration = 15.0f,
        int64_t audio_latents_per_second = 40
    );

    // Mirrors the reference's build_packed_sequence: the t2va task
    // (no keyframe anchors, every text row tagged `text_tag`) and the
    // fl2va task (one condition block of rows per keyframe anchor,
    // tagged `video_tag`, and per-row text tags for the label / vision
    // / prompt rows). keyframe_anchors[i] is the anchor of the i-th
    // keyframe in packed order: true is "last".
    static Layout build_layout(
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
        const std::vector<bool>& keyframe_anchors = {},
        const std::vector<int32_t>& text_token_tags = {}
    );

    // Mirrors the reference's build_row_timesteps.
    static RowTimestep build_row_timesteps(
        const std::vector<int32_t>& video_indices,
        const std::vector<int32_t>& audio_indices,
        int64_t num_condition_video_rows,
        int64_t num_condition_audio_rows,
        int64_t num_text_tokens,
        float video_timestep,
        float audio_timestep,
        float condition_video_timestep,
        float condition_audio_timestep
    );

    // Pack / unpack the video latents into transformer rows, the
    // reference's patchify_video_latents and its inverse. T, H, W are
    // the patch counts (num_latent_frames / patch_t, latent_height /
    // patch_h, latent_width / patch_w) and ps = patch_h = patch_w.
    // volume: (C, T * pt, H * ps, W * ps) -> rows: (T * H * W,
    // C * pt * ps * ps), frame-major then row-major.
    static Tensor patchify_video_rows(Tensor volume, int64_t C, int64_t T, int64_t H, int64_t W, int64_t pt, int64_t ps);
    static Tensor unpatchify_video_rows(Tensor rows, int64_t C, int64_t T, int64_t H, int64_t W, int64_t pt, int64_t ps);

    // Places the fl2va keyframes onto the target canvas (the
    // reference's preprocess_keyframe): a keyframe already at the
    // canvas passes through untouched; the first keyframe (index 0)
    // is stretched to the canvas; every other is center-cropped
    // (cover crop) with the LANCZOS resample, scale = max(w / kw,
    // h / kh), resized_size = (max(w, round(kw * scale)), max(h,
    // round(kh * scale))), left = max(0, (resized_w - w) // 2), top
    // = max(0, (resized_h - h) // 2). Returns them in packed order
    // (image, last_image); throws when neither is given.
    static std::vector<Image> preprocess_keyframes(
        std::optional<Image> image,
        std::optional<Image> last_image,
        int64_t width,
        int64_t height
    );

    // The modality tags a row carries (the transformer's AdaLN table
    // keys off them): the checkpoint contract.
    static constexpr int64_t video_tag = 0;
    static constexpr int64_t text_tag = 1;
    static constexpr int64_t audio_tag = 2;

    // The noise level the released model holds its keyframe anchors
    // at: the conditioning is mixed at t = 0.999 and re-imposed there
    // for every denoising step (the reference's
    // `components.keyframe_noise_aug` pipeline property).
    static constexpr float keyframe_noise_aug = 0.999f;

    // The video frame rate and the duration window the aligned frame
    // count has to stay in (the reference's `components.fps`,
    // `min_duration`, `max_duration`: 24 fps and 5..15 s for the
    // released checkpoint; a test model shrinks the window to admit
    // short clips).
    MiniMaxH3Pipeline(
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
        Qwen3VLImageProcessor::Config image_processor_config = Qwen3VLImageProcessor::Config()
    );

    // Loads the t2va / fl2va components from the repository
    // subfolders (vae/, audio_vae/, transformer/, text_encoder/,
    // tokenizer/), the released defaults for the canvas and the
    // conditioning layer; the Qwen3-VL image processor's config
    // (path / "preprocessor_config.json", if present).
    static MiniMaxH3Pipeline from_pretrained(
        Context& vae_context,
        Context& audio_vae_context,
        Context& transformer_context,
        Context& text_encoder_context,
        const std::filesystem::path& path
    );

    // Builds the t2va / fl2va graph: returns [video (3, T, H, W),
    // audio (1, 2, num_samples)], the prompt embeddings (1,
    // num_text_tokens, hidden_size) appended when
    // options.output_prompt_embeds is set.
    Computation<std::vector<Tensor>> operator()(GenerationOptions&& options);

    // Derived geometry the request resolution needs.
    int64_t canvas_multiple() const;
    int64_t vae_spatial_compression_ratio() const;
    int64_t frames_per_chunk() const;
    int64_t latents_per_chunk() const;
    int64_t vae_latent_channels() const;
    int64_t audio_latent_channels() const;

private:
    MiniMaxH3Transformer3DModel transformer_;
    AutoencoderKLMiniMaxH3 vae_;
    AutoencoderKLMiniMaxH3Audio audio_vae_;
    Qwen3VLForConditionalGeneration text_encoder_;
    Qwen2TokenizerFast tokenizer_;
    MiniMaxH3Scheduler scheduler_;
    MiniMaxH3Scheduler audio_scheduler_;
    Computation<void> computation_;
    std::array<int64_t, 3> patch_size_;
    Qwen3VLImageProcessor::Config image_processor_config_;
    int64_t canvas_short_edge_;
    int64_t canvas_max_pixels_;
    int64_t text_encoder_layer_;
    float fps_;
    float min_duration_;
    float max_duration_;
};
