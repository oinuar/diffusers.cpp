#pragma once

#include "nn/Module.hpp"
#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"
#include <utility>

// The MiniMax-H3 transformer's 3-axis rotary embedding
// (transformer_minimax_h3.py, MiniMaxH3RotaryPosEmbed).
//
// A single `inv_freq` buffer of `rope_freq_dim` frequencies is shared
// by the three (t, h, w) axes. Each axis contributes
// `rope_freq_dim` angles, the three blocks are concatenated to
// `3 * rope_freq_dim` and then concatenated with themselves, so the
// `rotate_half` convention (chunk / cat) rotates
// `2 * 3 * rope_freq_dim` of the `head_dim` channels.
//
// `inv_freq = 1 / theta ** arange(0, 2 * rope_freq_dim, 2) / (2 * rope_freq_dim)`
// is a non-persistent fp32 buffer in the reference; it is recomputed
// in the graph here (there is nothing to load).
//
class MiniMaxH3RotaryPosEmbed : public Module {
public:
    MiniMaxH3RotaryPosEmbed(int64_t rope_freq_dim = 16, float rope_theta = 10000.0f);

    // position_ids: (seq_len, 3), any numeric dtype (the reference
    // casts to float32).
    // Returns (cos, sin), each (seq_len, 2 * 3 * rope_freq_dim).
    std::pair<Tensor, Tensor> forward(Scope scope, Tensor position_ids);

private:
    int64_t rope_freq_dim_;
    float rope_theta_;
};
