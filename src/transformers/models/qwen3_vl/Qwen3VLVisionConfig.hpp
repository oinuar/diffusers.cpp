#pragma once

#include <vector>

/**
 * The Qwen3-VL vision encoder config (transformers 5.24.1,
 * Qwen3VLVisionConfig), the fields the vision tower uses.
 *
 * The released MiniMax-H3 vision tower: depth 27, hidden 1152,
 * 16 heads (head_dim 72), patch 16 x temporal 2, spatial merge 2,
 * 48 x 48 learned position grid (2304), out_hidden_size 5120,
 * deepstack indexes [8, 16, 24], rope_theta 10000.0 (the axial
 * rope's default_theta; the checkpoint carries no
 * rope_parameters of its own).
 */
struct Qwen3VLVisionConfig {
    int64_t depth = 27;
    int64_t hidden_size = 1152;
    int64_t intermediate_size = 4304;

    int64_t num_heads = 16;
    int64_t in_channels = 3;

    int64_t patch_size = 16;
    int64_t temporal_patch_size = 2;
    int64_t spatial_merge_size = 2;

    int64_t num_position_embeddings = 2304;
    int64_t out_hidden_size = 5120;

    std::vector<int64_t> deepstack_visual_indexes = {8, 16, 24};

    // The vision rotary (Qwen3VLVisionRotaryEmbedding) is axial
    // with the mixin's default theta; head_dim derives from
    // hidden_size / num_heads (the vision config has no head_dim
    // field of its own).
    float rope_theta = 10000.0f;
};
