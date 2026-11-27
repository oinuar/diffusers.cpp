#pragma once

#include "nn/Module.hpp"
#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"

// The MiniMax-H3 video VAE's non-causal ViT decoder
// (autoencoder_kl_minimax_h3.py, MiniMaxH3VideoViTDecoder3d).
//
// A (C, T, H, W) latent volume (batch folded into a single latent) is
// linearly patchified, a learnable register-token row and a zero CLS
// token are prepended, the packed sequence runs through the
// transformer blocks with the 3-axis rope (the position grid is host
// code at graph build time, mirroring the reference's arange-based
// normalized coordinates), and the output is linearly projected and
// unpatchified to (out_channels, T * patch_size_t, H * patch_size,
// W * patch_size).
//
class MiniMaxH3VideoViTDecoder3d : public Module {
public:
    MiniMaxH3VideoViTDecoder3d(
        int64_t in_channels = 24,
        int64_t out_channels = 3,
        int64_t patch_size = 16,
        int64_t patch_size_t = 4,
        int64_t num_layers = 36,
        int64_t num_attention_heads = 32,
        int64_t attention_head_dim = 64,
        int64_t num_register_tokens = 4,
        int64_t ffn_mult = 4,
        float rope_theta = 100.0f,
        float rope_dim_ratio = 0.75f,
        float norm_eps = 1e-5f
    );

    // hidden_states: (in_channels, T, H, W).
    // Returns (out_channels, T * patch_size_t, H * patch_size, W * patch_size).
    Tensor forward(Scope scope, Tensor hidden_states);

private:
    int64_t in_channels_;
    int64_t out_channels_;
    int64_t patch_size_;
    int64_t patch_size_t_;
    int64_t num_register_tokens_;
    int64_t dim_;
};
