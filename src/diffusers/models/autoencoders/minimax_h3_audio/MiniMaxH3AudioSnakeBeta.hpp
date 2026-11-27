#pragma once

#include "nn/Module.hpp"

// The MiniMax-H3 audio VAE's BigVGAN Snake activation
// (autoencoder_kl_minimax_h3_audio.py, MiniMaxH3AudioSnakeBeta):
// `x + (exp(beta) + 1e-9)^-1 * sin(exp(alpha) * x)^2` over (C, L)
// signals, with separate frequency (`alpha`) and magnitude (`beta`)
// parameters, both stored in log space as (C,) vectors.
class MiniMaxH3AudioSnakeBeta : public Module {
public:
    explicit MiniMaxH3AudioSnakeBeta(int64_t channels);

    Tensor forward(Scope scope, Tensor x);
};
