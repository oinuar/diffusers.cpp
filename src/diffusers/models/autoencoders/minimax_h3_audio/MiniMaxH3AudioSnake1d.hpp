#pragma once

#include "nn/Module.hpp"

// The MiniMax-H3 audio VAE's Snake activation
// (autoencoder_kl_minimax_h3_audio.py, MiniMaxH3AudioSnake1d):
// `x + (alpha + 1e-9)^-1 * sin(alpha * x)^2` over (C, L) signals, with a
// per-channel learnable `alpha` of shape (1, C, 1) in the checkpoint.
// Used throughout the DAC encoder.
class MiniMaxH3AudioSnake1d : public Module {
public:
    explicit MiniMaxH3AudioSnake1d(int64_t channels);

    Tensor forward(Scope scope, Tensor x);
};
