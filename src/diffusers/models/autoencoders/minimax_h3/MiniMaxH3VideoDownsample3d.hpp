#pragma once

#include "nn/Module.hpp"
#include <string>

// The MiniMax-H3 video encoder's strided 3x3x3 downsampling convolution
// (autoencoder_kl_minimax_h3.py, MiniMaxH3VideoDownsample3d). A spatial
// stride of 2 is preceded by an asymmetric bottom/right pad of 1 (the
// convolution itself carries no spatial padding), so the output is
// exactly ceil(size / 2).
//
// The data travels as a channel-first 4-D volume (C, T, H, W), batch 1.
class MiniMaxH3VideoDownsample3d : public Module {
public:
    MiniMaxH3VideoDownsample3d(
        int64_t in_channels,
        int64_t out_channels,
        int64_t temporal_stride = 1,
        int64_t spatial_stride = 2,
        const std::string& spatial_padding_mode = "reflect"
    );

    Tensor forward(Scope scope, Tensor hidden_states);

private:
    int64_t spatial_stride_;
    std::string spatial_padding_mode_;
};
