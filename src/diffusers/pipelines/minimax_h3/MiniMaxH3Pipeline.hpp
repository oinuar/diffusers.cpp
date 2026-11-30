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
#include <variant>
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
    // The `ref2va` reference inputs (references.py): in-memory values
    // mirroring the reference dataclasses' fields - a single frame,
    // a frame stack at its own rate with an optional soundtrack, or a
    // waveform at its own rate. The pipeline normalizes them onto its
    // own rates and resolutions (the setup step); the dataclasses'
    // media-decoding surface (from_file) is not ported (task 18).
    struct ImageReference {
        Image image;  // (height, width, 3) uint8 RGB
    };

    struct VideoReference {
        std::vector<Image> frames;  // uint8 RGB frames, all the same size
        double fps = 24.0;  // the rate frames carries
        std::optional<std::vector<float>> audio;  // (channels * num_samples) f32, channel-major
        int64_t audio_channels = 0;  // 1 mono / 2 stereo; 0 = no soundtrack
        int64_t sample_rate = 0;  // the rate audio carries; 0 = the audio VAE's rate
    };

    struct AudioReference {
        std::vector<float> audio;  // (channels * num_samples) f32, channel-major
        int64_t audio_channels;  // 1 mono / 2 stereo
        int64_t sample_rate = 0;  // the rate audio carries; 0 = the audio VAE's rate
    };

    using Reference = std::variant<ImageReference, VideoReference, AudioReference>;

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

        // The `ref2va` references, in packed order (the order the model
        // reads them: it labels the prompt presentation and advances
        // the shared rotary clock, so a different order is a different
        // request). At most 9 images, 3 videos, 3 audios, 12 in total,
        // and audio references cannot stand alone.
        std::vector<Reference> references;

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

    // The `ref2va` reference setup step (MiniMaxH3Ref2VASetupStep),
    // host side: the reference inputs normalized onto the pipeline's
    // own rates and resolutions. The resampling is signal processing
    // and is ported (task 18); the media I/O around it is not.

    // The 24 fps frame grid resample's per-input-frame repeat counts
    // (the reference's np.floor(np.arange(N) * scale + 0.5) slot
    // table): the output is input frame i repeated repeats[i] times,
    // output length = the sum. scale = target_fps / fps; fps ==
    // target_fps leaves the frames untouched (all ones).
    static std::vector<int64_t> video_frame_repeats(int64_t num_frames, double fps, double target_fps);

    // The torchaudio transforms.Resample port (the reference's audio
    // resampling): the sinc_interp_hann kernel (lowpass_filter_width
    // 6, rolloff 0.99) built in float64 and applied as a float32
    // strided cross-correlation interleaved over the new rate's
    // phase, truncated to ceil(new_rate * length / orig_rate). Same
    // rate: the transform's own early return (identity).
    static std::vector<float> sinc_resample(const std::vector<float>& samples, int64_t orig_rate, int64_t new_rate);

    // The reference's _normalize_audio_condition: truncate the
    // soundtrack to max_duration at its own rate, upmix mono to
    // stereo, resample to target_sample_rate. waveform: (channels *
    // num_samples) f32, channel-major, over [-1, 1]. Returns (2 *
    // num_samples) f32, channel-major, at target_sample_rate.
    static std::vector<float> normalize_audio_condition(
        const std::vector<float>& waveform,
        int64_t channels,
        int64_t sample_rate,
        int64_t target_sample_rate,
        double max_duration
    );

    // The reference's image branch: the image resized to its own
    // short edge (upscale included, no area cap), both axes rounded
    // to canvas_multiple (Python's round, half to even); a 1:4 to
    // 4:1 aspect ratio. An image already at the target size passes
    // through untouched.
    static Image normalize_image_reference(const Image& image, int64_t canvas_multiple, int64_t reference_image_short_edge);

    // The reference's _normalize_video_condition: resample the frames
    // onto target_fps (whole frames dropped / duplicated), truncate
    // them to num_frames, and place them on the canvas of their own
    // aspect ratio (the request's canvas rule; a frame stack already
    // at the canvas passes through untouched).
    static std::vector<Image> normalize_video_condition(
        const std::vector<Image>& frames,
        double fps,
        int64_t num_frames,
        int64_t canvas_multiple,
        int64_t canvas_short_edge,
        int64_t canvas_max_pixels,
        double target_fps
    );

    // The reference's _sample_video_condition_frames: the frame
    // indices of the 2 fps grid (stride = fps / sample_fps, the
    // cursor rounded with Python's round, half to even), and the
    // merged pairs' timestamps - (timestamps[i] + timestamps[i + tp -
    // 1]) / 2 per block, the grid padded to a multiple of
    // temporal_patch by repeating the last timestamp.
    struct SampledVideoReference {
        std::vector<Image> frames;
        std::vector<double> block_timestamps;
    };

    static SampledVideoReference sample_video_condition_frames(
        const std::vector<Image>& frames,
        double fps,
        double sample_fps,
        int64_t temporal_patch
    );

    // One reference's contribution to the ref2va layout: its modality
    // (0 image, 1 video, 2 audio), whether it carries a soundtrack,
    // the geometry of what the encoder produced for it (T_l, H_l,
    // W_l for an image / video reference), and the soundtrack's
    // channel-major row count.
    struct Ref2VAReferenceGeometry {
        int kind;
        bool has_audio;
        std::array<int64_t, 3> visual_geometry;
        int64_t audio_rows;
    };

    // Mirrors the reference's _build_presentation (the
    // MiniMaxH3Ref2VATextEncoderStep): every reference prepends a
    // label in packed order, numbered per modality - "<Picture i>: "
    // plus a vision block for an image, "<Audio j>: " alone for a
    // soundtrack that is not a video's (a waveform never reaches the
    // conditioner), "<Audio j>: " before "<Video k>: " for a video
    // with sound, and one "<t seconds>"-labelled vision block per
    // merged frame pair for a video. The prompt follows verbatim.
    // image_token_counts[i] / video_block_token_counts[i] /
    // video_block_timestamps[i] describe the i-th image / video
    // reference in packed order.
    static std::pair<std::vector<int32_t>, std::vector<int32_t>> build_ref2va_presentation(
        const Qwen2TokenizerFast& tokenizer,
        const std::string& prompt,
        const std::vector<Ref2VAReferenceGeometry>& references,
        const std::vector<int64_t>& image_token_counts,
        const std::vector<int64_t>& video_block_token_counts,
        const std::vector<std::vector<double>>& video_block_timestamps,
        int64_t text_tag,
        int64_t video_tag
    );


    // Mirrors the reference's build_ref2va_packed_sequence: [text |
    // reference blocks | target audio | target video], one block per
    // reference in packed order - an image reference a single frame
    // of rows at the rotary origin; an audio reference (a soundtrack
    // or a standalone clip) its channel-major rows on the video's
    // width grid; a video its soundtrack rows, if it carries one,
    // and then its frame rows. The target audio rows start at the
    // current clock, the target video frames follow on the frame
    // grid's clock. text_token_tags: the tag per text row (the
    // vision-block rows are `video_tag`).
    static Layout build_ref2va_layout(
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
        int64_t video_tag
    );

    // Pack / unpack the video latents into transformer rows, the
    // reference's patchify_video_latents and its inverse. T, H, W are
    // the patch counts (num_latent_frames / patch_t, latent_height /
    // patch_h, latent_width / patch_w) and ps = patch_h = patch_w.
    // volume: (C, T * pt, H * ps, W * ps) -> rows: (T * H * W,
    // C * pt * ps * ps), frame-major then row-major.
    static Tensor patchify_video_rows(Tensor volume, int64_t C, int64_t T, int64_t H, int64_t W, int64_t pt, int64_t ps);
    static Tensor unpatchify_video_rows(Tensor rows, int64_t C, int64_t T, int64_t H, int64_t W, int64_t pt, int64_t ps);

    // The ref2va reference audio rows (task 18): the audio VAE's encode of
    // the (2, L) normalized soundtrack - the posterior mode, never
    // sampled - normalized by (z - mean) / std and rowified to (1,
    // 2 * N, A_c), the reference's reference-audio path.
    static Tensor reference_audio_rows(
        Scope& scope,
        AutoencoderKLMiniMaxH3Audio& audio_vae,
        const Tensor& wave,
        const Tensor& mean,
        const Tensor& std
    );

    // The latent frame count of a reference video's encoding for N
    // normalized frames (task 18): the reference encoder step snaps
    // the count *down* to the form frames_per_chunk * n +
    // latents_per_chunk (clamped to the frames the reference
    // actually carries), and the C++ VAE's encode arithmetic runs on
    // the result (the tail padded to a multiple of the clip length,
    // the clips' tokens_chunk_size tokens each, the chunked token
    // drop; a single frame a single latent frame).
    static int64_t video_reference_latent_frames(
        int64_t num_frames,
        int64_t frames_per_chunk,
        int64_t latents_per_chunk,
        int64_t token_drop
    );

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
        Qwen3VLImageProcessor::Config image_processor_config = Qwen3VLImageProcessor::Config(),
        // The `ref2va` denoiser's transformer (the released
        // checkpoint's transformer_ref/ partition): required for
        // reference requests, unused otherwise.
        std::optional<MiniMaxH3Transformer3DModel> transformer_ref = std::nullopt,
        // The short edge an image reference is encoded at, whatever
        // canvas the request generates at (the reference's
        // config.reference_image_short_edge: 2048 for the released
        // checkpoint).
        int64_t reference_image_short_edge = 2048,
        // The frame rate the reference video's vision path samples at
        // (the reference's MiniMaxH3Ref2VATextEncoderStep video
        // sample fps: 2.0).
        float video_sample_fps = 2.0f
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
        const std::filesystem::path& path,
        // When set, the transformer_ref/ partition is loaded into the
        // context for the ref2va workflow.
        std::optional<Context*> transformer_ref_context = std::nullopt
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
    // The latent frame count of a reference video's encoding for N
    // normalized frames: the reference's snap down to the
    // frames_per_chunk * n + latents_per_chunk form (clamped to the
    // available frames) and the C++ VAE's encode arithmetic on the
    // result (the tail padded to a multiple of the clip length, the
    // clips' tokens_chunk_size tokens each, the chunked token drop;
    // a single frame a single latent frame).
    int64_t video_reference_latent_frames(int64_t num_frames) const;
    // The audio VAE's encode row count for a (2, L) waveform: 2
    // channel batches of ceil(L / hop) latents.
    int64_t audio_condition_rows(int64_t num_samples) const;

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
    std::optional<MiniMaxH3Transformer3DModel> transformer_ref_;
    int64_t reference_image_short_edge_;
    float video_sample_fps_;
    int64_t canvas_short_edge_;
    int64_t canvas_max_pixels_;
    int64_t text_encoder_layer_;
    float fps_;
    float min_duration_;
    float max_duration_;
};
