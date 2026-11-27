#pragma once

#include "nn/Module.hpp"
#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"
#include <utility>

// The MiniMax-H3 ViT decoder's 3-axis rotary embedding
// (autoencoder_kl_minimax_h3.py, MiniMaxH3VideoRotaryPosEmbed).
//
// Coordinates are length-normalized to [-1, 1) per axis and scaled by
// 2 * pi, the (t, h, w) angles are concatenated per axis and then
// duplicated, so the first `dim` head channels of every head rotate,
// dim = int(attention_head_dim * rope_dim_ratio).
//
// inv_freq = 1 / theta ** arange(0, 1, 2 * num_axes / dim) is a
// non-persistent fp32 buffer in the reference; it is recomputed in the
// graph here.
//
class MiniMaxH3VideoRotaryPosEmbed : public Module {
public:
    MiniMaxH3VideoRotaryPosEmbed(int64_t dim, float theta = 100.0f, int64_t num_axes = 3);

    // position_ids: (batch, seq, num_axes), fp32.
    // Returns (cos, sin), each (batch, seq, 1, 2 * (dim / (2 * num_axes)) * num_axes).
    std::pair<Tensor, Tensor> forward(Scope scope, Tensor position_ids);

private:
    int64_t dim_;
    float theta_;
    int64_t num_axes_;
};
