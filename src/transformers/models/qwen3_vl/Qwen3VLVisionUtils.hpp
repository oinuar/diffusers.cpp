#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

// Host functions mirroring transformers 5.24.1's
// `transformers.vision_utils.py` vision precomputes for the
// Qwen3-VL vision tower: per-patch interpolation indices/weights
// of the learned (num_grid_per_side, num_grid_per_side) position
// grid, the (h, w) rotary position ids, and the per-frame
// attention segment boundaries. They are graph-build-time host
// math (deterministic integer / fp32), the values the graph binds.
//
// grid_thw entries are (t, h, w) per image / video.

namespace qwen3vl_vision {

/**
 * Mirrors get_vision_interpolation_indices_and_weights with
 * mode = "bilinear", align_corners = True, padding = "border"
 * (the Qwen3VLVisionModel settings), spatial-merge-block patch
 * order (spatial_merge_size = 2 in the release config).
 *
 * Returns (indices, weights), each flat row-major (total_thw, 4):
 * the four gather rows of the flattened pos_embed table and their
 * bilinear weights, patches in spatial-merge-block order (the
 * frame order the tower's sequence layout uses), repeated across
 * the t frames.
 */
inline std::pair<std::vector<int32_t>, std::vector<float>> interpolation_indices_and_weights(
    const std::vector<std::array<int64_t, 3>>& grid_thw,
    int64_t num_grid_per_side,
    int64_t spatial_merge_size
) {
    const int64_t side = num_grid_per_side;
    const int64_t merge = spatial_merge_size;

    int64_t total = 0;

    for (const auto& grid : grid_thw)
        total += grid[0] * grid[1] * grid[2];

    std::vector<int32_t> indices;
    std::vector<float> weights;

    indices.reserve(total * 4);
    weights.reserve(total * 4);

    // _interpolation_axis_taps_weights, bilinear,
    // align_corners = True, padding = "border": the reference
    // computes index.to(float32) * (side - 1) /
    // clamp(size - 1, min=1), floor, then the two taps [floor,
    // floor + 1] clamped to [0, side - 1] with weights
    // (1 - |src - floor - offset|).clamp(min=0).
    auto axis_taps = [side](int64_t index, int64_t size) {
        float src = (float)index * (float)(side - 1) / (float)std::max(size - 1, (int64_t)1);

        int64_t fl = (int64_t)std::floor((double)src);

        int64_t tap0 = std::min(std::max(fl, (int64_t)0), side - 1);
        int64_t tap1 = std::min(std::max(fl + 1, (int64_t)0), side - 1);

        float d0 = std::abs(src - (float)fl);
        float d1 = std::abs(src - (float)fl - 1.0f);

        return std::make_pair(
            std::array<int64_t, 2>{tap0, tap1},
            std::array<float, 2>{std::max(0.0f, 1.0f - d0), std::max(0.0f, 1.0f - d1)}
        );
    };

    for (const auto& grid : grid_thw) {
        auto [t, h, w] = grid;

        int64_t blocks_w = w / merge;

        for (int64_t i = 0; i < t * h * w; ++i) {
            // within = (arange(total) - starts) % (h * w): the
            // position within a single frame's flat patch
            // sequence (the frames repeat the frame grid).
            int64_t within = i % (h * w);

            // Decode within into (row, col), the reference's
            // spatial-merge-block order (block_row, block_col,
            // in_row, in_col).
            int64_t in_col = within % merge;
            int64_t in_row = (within / merge) % merge;
            int64_t block_col = (within / (merge * merge)) % blocks_w;
            int64_t block_row = within / (merge * merge * blocks_w);
            int64_t row = block_row * merge + in_row;
            int64_t col = block_col * merge + in_col;

            auto [h_taps, h_weights] = axis_taps(row, h);
            auto [w_taps, w_weights] = axis_taps(col, w);

            // 2-D separable outer product: n * n taps per patch,
            // (a, b) with a over the h axis, b over the w axis.
            for (int64_t a = 0; a < 2; ++a)
                for (int64_t b = 0; b < 2; ++b) {
                    indices.push_back((int32_t)(h_taps[a] * side + w_taps[b]));
                    weights.push_back(h_weights[a] * w_weights[b]);
                }
        }
    }

    return {std::move(indices), std::move(weights)};
}

/**
 * Mirrors get_vision_position_ids (include_temporal = False, the
 * 2-axis (h, w) qwen3_vl case): the spatial indices in
 * block-major order over the m x m merge blocks (the reference's
 * reshape (h / m, m, w / m, m) -> transpose(1, 2) -> flatten of
 * the raster meshgrid), repeated across the t frames,
 * concatenated over the images.
 *
 * Returns the flat row-major (total_thw, 2) (h, w) pairs.
 */
inline std::vector<int32_t> position_ids(
    const std::vector<std::array<int64_t, 3>>& grid_thw,
    int64_t spatial_merge_size
) {
    const int64_t merge = spatial_merge_size;

    std::vector<int32_t> out;

    for (const auto& grid : grid_thw) {
        auto [t, h, w] = grid;

        std::vector<int32_t> hpos;
        std::vector<int32_t> wpos;

        hpos.reserve(h * w);
        wpos.reserve(h * w);

        for (int64_t block_row = 0; block_row < h / merge; ++block_row)
            for (int64_t block_col = 0; block_col < w / merge; ++block_col)
                for (int64_t in_row = 0; in_row < merge; ++in_row)
                    for (int64_t in_col = 0; in_col < merge; ++in_col) {
                        hpos.push_back((int32_t)(block_row * merge + in_row));
                        wpos.push_back((int32_t)(block_col * merge + in_col));
                    }

        for (int64_t frame = 0; frame < t; ++frame)
            for (int64_t i = 0; i < h * w; ++i) {
                out.push_back(hpos[i]);
                out.push_back(wpos[i]);
            }
    }

    return out;
}

/**
 * Mirrors get_vision_cu_seqlens (merge_temporal = False, the
 * qwen2_vl / qwen3_vl convention): each frame is its own
 * attention segment (h * w per frame, t segments per entry).
 *
 * Returns the (num_segments + 1,) int32 cumulative boundaries.
 */
inline std::vector<int32_t> cu_seqlens(const std::vector<std::array<int64_t, 3>>& grid_thw) {
    std::vector<int32_t> out;

    out.push_back(0);

    int32_t acc = 0;

    for (const auto& grid : grid_thw)
        for (int64_t frame = 0; frame < grid[0]; ++frame) {
            acc += (int32_t)(grid[1] * grid[2]);
            out.push_back(acc);
        }

    return out;
}

} // namespace qwen3vl_vision
