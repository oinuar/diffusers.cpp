#pragma once

#include "nn/Module.hpp"
#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"
#include <array>

// MiniMax-H3 tags every row of the packed sequence with the modality
// it belongs to and keeps one set of AdaLN modulation parameters per
// (timestep, modality) pair: 0 = video, 1 = text, 2 = audio.
// (transformer_minimax_h3.py, MINIMAX_H3_MODALITY_NUM)
static constexpr int64_t MINIMAX_H3_MODALITY_NUM = 3;

// The per-block AdaLN modulation projection
// (transformer_minimax_h3.py, MiniMaxH3AdaLayerNormModulation).
//
// Projects the shared timestep embedding into the six per-(timestep,
// modality) modulation parameters of one transformer block.
//
// (num_timesteps, time_embed_dim) -> six tensors of shape
// (num_timesteps * MINIMAX_H3_MODALITY_NUM, hidden_size), in the
// diffusers shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp,
// gate_mlp order. The row layout of the returned tensors is
// [t0_mod0, t0_mod1, t0_mod2, t1_mod0, ...], which is what
// `timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags`
// addresses.
//
// A single projection is shared by norm1 and norm2 and by the three
// modalities, so it cannot be folded into either norm the way
// AdaLayerNormZero does. It is therefore a block-level module of its
// own, named after the checkpoint's adaln_proj, with the modulation
// projection under the `linear` name diffusers uses inside every
// AdaLN module.
//
class MiniMaxH3AdaLayerNormModulation : public Module {
public:
    MiniMaxH3AdaLayerNormModulation(int64_t time_embed_dim, int64_t hidden_size);

    // Returns the six modulation tensors, each
    // (num_timesteps * MINIMAX_H3_MODALITY_NUM, hidden_size), in
    // shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
    // order.
    std::array<Tensor, 6> forward(Scope scope, Tensor temb);

private:
    int64_t hidden_size_;
};
