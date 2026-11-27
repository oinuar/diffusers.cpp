#pragma once

#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioLowPassFilter1d.hpp"

// The MiniMax-H3 audio VAE's anti-aliased `ratio`x downsampler
// (autoencoder_kl_minimax_h3_audio.py,
// MiniMaxH3AudioDownSample1d): a MiniMaxH3AudioLowPassFilter1d with
// cutoff = 0.5 / ratio, half_width = 0.6 / ratio, stride = ratio.
class MiniMaxH3AudioDownSample1d : public Module {
public:
    MiniMaxH3AudioDownSample1d(int64_t ratio, int64_t kernel_size);

    Tensor forward(Scope scope, Tensor x);
};
