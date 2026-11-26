#pragma once

#include "nn/Module.hpp"
#include <string>

// The MiniMax-H3 video encoder's residual block
// (autoencoder_kl_minimax_h3.py, MiniMaxH3VideoResnetBlock3d): two
// 3x3x3 CausalConv3d convolutions with temporal-isolated GroupNorm +
// SiLU, plus a 1x1x1 skip projection when the channel counts differ.
//
// The data travels as a channel-first 4-D volume (C, T, H, W), batch 1.
class MiniMaxH3VideoResnetBlock3d : public Module {
public:
    MiniMaxH3VideoResnetBlock3d(
        int64_t in_channels,
        int64_t out_channels,
        int64_t norm_num_groups = 32,
        float norm_eps = 1e-6f,
        const std::string& spatial_padding_mode = "reflect"
    );

    Tensor forward(Scope scope, Tensor hidden_states);
};
