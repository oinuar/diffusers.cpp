#pragma once

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "Image.hpp"

// Qwen3-VL's host-side image / video preprocessing, the part of the
// MiniMax-H3 conditioner's Qwen3VLProcessor + Qwen2VLImageProcessorFast
// (transformers 5.24.1) that is host code:
//
//   * smart_resize / smart_resize_video -- the Qwen2-VL
//     aspect-ratio-preserving round-to-a-multiple-of-`factor` with the
//     min/max pixel clamp (the video variant's temporal budget).
//   * preprocess_images -- the image -> pixel_values + image_grid_thw
//     path: resize to the smart-resized canvas, rescale to [0, 1],
//     normalize by mean/std, patchify into the Qwen3-VL patch-embed
//     layout (a single image's temporal dim of size
//     `temporal_patch_size` is duplicated).
//   * preprocess_video -- the frame-stack (a `ref2va` video
//     reference) variant: the Qwen3-VL video patchify layout,
//     grid_thw = (frames / temporal_patch_size, H / patch_size,
//     W / patch_size), the last frame repeated when the frame count
//     does not divide `temporal_patch_size`.
//   * create_mm_token_type_ids -- the processor's Qwen-internal
//     modality run ids (0 text, 1 image, 2 video) that drive
//     Qwen3VLModel::get_rope_index.
//
// The Config defaults mirror the released MiniMax-H3
// processor/preprocessor_config.json (patch 16 / temporal 2 / merge 2,
// image mean/std [0.5, 0.5, 0.5], 65536 / 16777216 pixel budget; the
// video budget is the Qwen3-VL video processor's class default).
class Qwen3VLImageProcessor {
public:
    struct Config {
        int64_t patch_size = 16;
        int64_t temporal_patch_size = 2;
        int64_t merge_size = 2;

        // The image pixel budget (the preprocessor's size
        // {shortest_edge, longest_edge}).
        int64_t min_pixels = 65536;
        int64_t max_pixels = 16777216;

        // The video pixel budget (the Qwen3-VL video processor's
        // size defaults: 128 * 32 * 32 / 32 * 32 * 768).
        int64_t video_min_pixels = 128 * 32 * 32;
        int64_t video_max_pixels = 32 * 32 * 768;

        std::array<float, 3> image_mean = {0.5f, 0.5f, 0.5f};
        std::array<float, 3> image_std = {0.5f, 0.5f, 0.5f};
    };

    // The vision input: pixel_values in the Qwen3-VL patch-embed
    // layout, (seq_len, 3 * temporal_patch_size * patch_size *
    // patch_size) row-major, and one (t, h, w) grid per image / video.
    struct VisionInput {
        std::vector<float> pixel_values;
        std::vector<std::array<int64_t, 3>> grid_thw;
    };

    // The Qwen2-VL aspect-ratio-preserving resize: each dimension is
    // rounded (Python round, ties to even) to a multiple of `factor`,
    // then the pixel area is clamped into [min_pixels, max_pixels].
    // Throws std::invalid_argument for an aspect ratio greater than
    // 200 (the reference's ValueError).
    static std::pair<int64_t, int64_t> smart_resize(
        int64_t height,
        int64_t width,
        int64_t factor = 32,
        int64_t min_pixels = 65536,
        int64_t max_pixels = 16777216);

    // The video variant: the frame count is at least
    // `temporal_factor`, undersized dimensions are scaled up to
    // `factor`, and the `t_bar * h_bar * w_bar` budget is clamped into
    // [min_pixels, max_pixels] (t_bar = frames rounded to a multiple
    // of `temporal_factor`).
    static std::pair<int64_t, int64_t> smart_resize_video(
        int64_t num_frames,
        int64_t height,
        int64_t width,
        int64_t temporal_factor = 2,
        int64_t factor = 32,
        int64_t min_pixels = 128 * 32 * 32,
        int64_t max_pixels = 32 * 32 * 768);

    // One image: the Qwen2-VL image processor's path -- resize to the
    // smart-resized canvas (a no-op when the canvas is the input
    // size), rescale to [0, 1] and normalize by mean/std, patchify
    // with the temporal dim duplicated.
    static VisionInput preprocess_image(const Image& image, const Config& config);

    // A batch of images (the fl2va keyframes): each image on its own
    // smart-resized canvas, the pixel_values concatenated, one grid
    // per image.
    static VisionInput preprocess_images(const std::vector<Image>& images, const Config& config);
    // A frame stack (a ref2va video reference): all frames on the same
    // smart-resized canvas (the video variant's budget), the Qwen3-VL
    // video patchify layout, the last frame repeated to pad the frame
    // count to a multiple of `temporal_patch_size`.
    static VisionInput preprocess_video(const std::vector<Image>& frames, const Config& config);
    // The processor's Qwen-internal modality run ids: 0 text, 1 for
    // `image_token_id`, 2 for `video_token_id` (the vision delimiters
    // stay text, like the reference).
    static std::vector<int32_t> create_mm_token_type_ids(
        const std::vector<int32_t>& token_ids,
        int32_t image_token_id,
        int32_t video_token_id);
};
