#pragma once

#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioDownSample1d.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioUpSample1d.hpp"
#include "nn/Module.hpp"

// The MiniMax-H3 audio VAE's alias-free activation wrapper
// (autoencoder_kl_minimax_h3_audio.py,
// MiniMaxH3AudioActivation1d): upsample -> activation -> downsample.
// The activation is either the DAC Snake1d or the BigVGAN SnakeBeta
// (the released decoder uses the latter); both are registered under
// the child name "act", as in the Python reference.
class MiniMaxH3AudioActivation1d : public Module {
public:
    enum class Activation {
        Snake1d,
        SnakeBeta
    };

    MiniMaxH3AudioActivation1d(
        int64_t channels,
        Activation activation,
        int64_t ratio = 2,
        int64_t kernel_size = 12
    );

    Tensor forward(Scope scope, Tensor x);
};
