#pragma once

#include "nn/Module.hpp"

// The MiniMax-H3 audio VAE's DAC encoder block
// (autoencoder_kl_minimax_h3_audio.py,
// MiniMaxH3AudioEncoderBlock): three MiniMaxH3AudioResidualUnits at
// dilations 1 / 3 / 9 (on `dim // 2` channels), a MiniMaxH3AudioSnake1d,
// and the strided channel-doubling `Conv1d(dim // 2 -> dim,
// kernel_size = 2 * stride, stride, padding = ceil(stride / 2))`.
//
// The Python strided convolution is weight_norm'd; per the project
// decision the C++ Conv1d takes the folded plain weight.
class MiniMaxH3AudioEncoderBlock : public Module {
public:
    MiniMaxH3AudioEncoderBlock(int64_t dim, int64_t stride);

    Tensor forward(Scope scope, Tensor x);
};
