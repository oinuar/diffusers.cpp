#pragma once

#include "nn/Module.hpp"
#include <utility>

struct Qwen3VLVisionConfig;

/**
 * The Qwen3-VL vision tower's axial 2-D rotary embedding
 * (transformers 5.24.1, Qwen3VLVisionRotaryEmbedding).
 *
 * The same frequencies rotate the H and W axes (the reference
 * pre-computes head_dim / 4 frequencies, the cos / sin are
 * recomposed to head_dim / 2 per axis and concatenated with
 * themselves to cover the whole head: no partial rotation).
 *
 * position_ids is (num_patches, 2): column 0 the h positions,
 * column 1 the w positions (get_vision_position_ids, block-major
 * over the spatial merge blocks, repeated across frames). Any
 * integer dtype is accepted; the reference casts to float32.
 *
 * inv_freq = 1 / theta ** arange(0, head_dim / 2, 2) /
 * (head_dim / 2) is fp32 (the reference's non-persistent
 * buffer), recomputed per graph.
 *
 * Returns (cos, sin), each (num_patches, head_dim).
 */
class Qwen3VLVisionRotaryEmbedding : public Module {
public:
    Qwen3VLVisionRotaryEmbedding(const Qwen3VLVisionConfig& config);

    std::pair<Tensor, Tensor> forward(Scope scope, Tensor x, Tensor position_ids);

private:
    int64_t head_dim_;
    float rope_theta_;
};
