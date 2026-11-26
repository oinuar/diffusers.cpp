#pragma once

#include "nn/Module.hpp"
#include <string>
#include <vector>

// The MiniMax-H3 video encoder's down block
// (autoencoder_kl_minimax_h3.py, MiniMaxH3VideoDownBlock3d):
// `num_layers` ResnetBlock3d resnets plus one Downsampler when
// temporal_downsample_factor * spatial_downsample_factor > 1.
//
// The data travels as a channel-first 4-D volume (C, T, H, W), batch 1.
class MiniMaxH3VideoDownBlock3d : public Module {
public:
    MiniMaxH3VideoDownBlock3d(
        int64_t in_channels,
        int64_t out_channels,
        int64_t num_layers,
        int64_t temporal_downsample_factor,
        int64_t spatial_downsample_factor,
        int64_t norm_num_groups = 32,
        float norm_eps = 1e-6f,
        const std::string& spatial_padding_mode = "reflect"
    );

    Tensor forward(Scope scope, Tensor hidden_states);
};
