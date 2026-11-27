#pragma once

#include "nn/Module.hpp"

// The MiniMax-H3 audio VAE's causal attention projection
// (autoencoder_kl_minimax_h3_audio.py,
// MiniMaxH3AudioAttnProjection): the block that rewires the 2048-wide
// DAC encoder trunk to the latent channels:
//
//   x = proj(norm3(x)) + attn(norm1(x))
//   x = x + mlp(norm2(x))
//
// with a MiniMaxH3AudioCausalAttention, a Linear, two LayerNorms and
// a MiniMaxH3AudioGeGluMlp.
class MiniMaxH3AudioAttnProjection : public Module {
public:
    MiniMaxH3AudioAttnProjection(
        int64_t in_dim,
        int64_t out_dim,
        int64_t num_heads,
        int64_t mlp_ratio = 2
    );

    // x: (B, S, in_dim); out: (B, S, out_dim).
    Tensor forward(Scope scope, Tensor x);
};
