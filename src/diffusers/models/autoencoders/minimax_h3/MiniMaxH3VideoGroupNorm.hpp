#pragma once

#include "nn/modules/normalization/GroupNorm.hpp"

// Group normalization applied to each latent frame in isolation
// (autoencoder_kl_minimax_h3.py, MiniMaxH3VideoGroupNorm, the
// `use_t_isolated_gn` of the original config): the temporal axis is
// folded into the batch axis so the statistics never mix across frames.
//
// The data travels as a channel-first 4-D volume (C, T, H, W), batch 1.
class MiniMaxH3VideoGroupNorm : public GroupNorm {
public:
    MiniMaxH3VideoGroupNorm(
        int64_t num_groups,
        int64_t num_channels,
        float eps = 1e-6f,
        bool affine = true,
        bool bias = true
    );

    Tensor forward(Scope scope, Tensor x);

private:
    // The base keeps its configuration private; the derived forward
    // needs it.
    int64_t num_groups_;
    float eps_;
    bool affine_;
    bool bias_;
};
