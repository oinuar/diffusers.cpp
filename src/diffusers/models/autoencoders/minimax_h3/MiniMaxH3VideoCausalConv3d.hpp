#pragma once

#include "nn/modules/conv/Conv3d.hpp"
#include <string>

// The 3-D convolution used throughout the MiniMax-H3 video encoder
// (autoencoder_kl_minimax_h3.py, MiniMaxH3VideoCausalConv3d): symmetric
// spatial padding in `spatial_padding_mode` ("reflect" in the released
// checkpoint) plus causal temporal padding (`temporal_padding` zero
// frames prepended, none appended). The padding is a Tensor::pad op and
// the Conv3d itself runs with zero padding.
//
// The data travels as a channel-first 4-D volume (C, T, H, W), batch 1.
class MiniMaxH3VideoCausalConv3d : public Conv3d {
public:
    // The scalar `kernel_size` / `stride` forms (broadcast to all three
    // axes), the Python `int` forms.
    MiniMaxH3VideoCausalConv3d(
        int64_t in_channels,
        int64_t out_channels,
        int64_t kernel_size,
        int64_t stride = 1,
        int64_t spatial_padding = 0,
        int64_t temporal_padding = 0,
        const std::string& spatial_padding_mode = "reflect"
    );

    // The per-axis (KD, KH, KW) / (ST, SH, SW) forms, the Python
    // `tuple` forms.
    MiniMaxH3VideoCausalConv3d(
        int64_t in_channels,
        int64_t out_channels,
        std::array<int64_t, 3> kernel_size,
        std::array<int64_t, 3> stride = {1, 1, 1},
        int64_t spatial_padding = 0,
        int64_t temporal_padding = 0,
        const std::string& spatial_padding_mode = "reflect"
    );

    Tensor forward(Scope scope, Tensor x);

public:
    int64_t spatial_padding_;
    int64_t temporal_padding_;
    std::string spatial_padding_mode_;
};
