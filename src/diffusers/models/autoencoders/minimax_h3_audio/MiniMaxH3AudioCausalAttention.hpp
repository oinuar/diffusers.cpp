#pragma once

#include "nn/Module.hpp"

// The MiniMax-H3 audio VAE's causal attention
// (autoencoder_kl_minimax_h3_audio.py,
// MiniMaxH3AudioCausalAttention + MiniMaxH3AudioAttnProcessor): a
// bias-free fused QKV projection (the per-head biases
// `q_bias` / `zero_k_bias` / `v_bias` are folded into the F.linear
// bias as torch.cat((q_bias, zero_k_bias, v_bias))), causal
// self-attention, then the heads are **mean-pooled away** (not
// concatenated), the remaining head dimension is adaptively
// average-pooled down to `out_dim`, and the `out_dim -> out_dim`
// projection is applied to the pooled heads.
//
// `zero_k_bias` is a persistent zero buffer in the checkpoint (a
// registered buffer, not a parameter); the biases are loaded like
// any other tensor.
class MiniMaxH3AudioCausalAttention : public Module {
public:
    MiniMaxH3AudioCausalAttention(
        int64_t in_dim,
        int64_t out_dim,
        int64_t num_heads
    );

    // x: (B, S, in_dim); out: (B, S, out_dim).
    Tensor forward(Scope scope, Tensor x);

private:
    int64_t in_dim_;
    int64_t out_dim_;
    int64_t num_heads_;
    int64_t head_dim_;
};
