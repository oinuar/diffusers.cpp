#pragma once

#include "nn/Module.hpp"
#include <array>
#include <vector>

struct Qwen3VLVisionConfig;

/**
 * The Qwen3-VL vision encoder's output (the reference's
 * BaseModelOutputWithDeepstackFeatures): the block stack's final
 * hidden states (num_patches, hidden), the merger's output
 * (num_patches / spatial_merge_size ** 2, out_hidden_size), and
 * the deepstack merger outputs captured at the
 * deepstack_visual_indexes layers (same shape as the pooler
 * output).
 */
struct Qwen3VLVisionOutput {
    Tensor hidden_states;
    Tensor pooler_output;
    std::vector<Tensor> deepstack_features;
};

/**
 * The Qwen3-VL vision encoder (transformers 5.24.1,
 * Qwen3VLVisionModel): patch embed + the interpolated learned
 * position grid, the 2-D axial rotary, the pre-norm block stack
 * with the block-diagonal (per-image) attention, the deepstack
 * mergers, and the final merger.
 *
 * The grid layout host code (get_vision_interpolation_indices_and_
 * weights, get_vision_position_ids, get_vision_cu_seqlens) runs
 * at graph-build time; its values bind into the graph.
 */
class Qwen3VLVisionModel : public Module {
public:
    Qwen3VLVisionModel(const Qwen3VLVisionConfig& config);

    /**
     * pixel_values: (num_patches, in_channels *
     * temporal_patch_size * patch_size * patch_size) — the
     * processor's (num_patches, C, T, H, W) tensor, its last
     * three dimensions flattened (the row-major order is kept).
     *
     * grid_thw: (num_images,) (t, h, w) grids, host values.
     */
    Qwen3VLVisionOutput forward(
        Scope scope,
        Tensor pixel_values,
        const std::vector<std::array<int64_t, 3>>& grid_thw
    );

private:
    int64_t spatial_merge_size_;
    int64_t num_grid_per_side_;
    std::vector<int64_t> deepstack_visual_indexes_;
};
