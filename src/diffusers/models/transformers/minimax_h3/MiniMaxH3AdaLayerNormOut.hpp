#pragma once

#include "nn/Module.hpp"
#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"

// The final norm of the packed sequence, shift / scale modulated per
// row (transformer_minimax_h3.py, MiniMaxH3AdaLayerNormOut).
//
// Same module layout and checkpoint keys as AdaLayerNormContinuous
// (a `norm` plus a `linear` projecting the conditioning embedding to
// 2 * hidden_size), with two MiniMax-H3 specifics: the modulation
// table holds one row per timestep and is addressed per row of the
// packed sequence rather than per batch item, and the two halves of
// the projection are `shift` then `scale`, the order LTX2 and Wan use
// in their output layers.
//
class MiniMaxH3AdaLayerNormOut : public Module {
public:
    MiniMaxH3AdaLayerNormOut(int64_t hidden_size, int64_t time_embed_dim, float eps);

    // hidden_states: (batch, seq_len, hidden_size)
    // temb:          (num_timesteps, time_embed_dim)
    // timestep_indices: (seq_len,), the index of every row's timestep
    // in `timestep` (the modulation-table row).
    Tensor forward(Scope scope, Tensor hidden_states, Tensor temb, Tensor timestep_indices);
};
