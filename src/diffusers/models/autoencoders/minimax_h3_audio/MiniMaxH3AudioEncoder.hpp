#pragma once

#include "nn/Module.hpp"
#include <vector>

// The MiniMax-H3 audio VAE's DAC waveform encoder
// (autoencoder_kl_minimax_h3_audio.py, MiniMaxH3AudioEncoder):
// `(1, samples) -> (d_latent, samples / prod(strides))`, the
// `nn.Sequential` stack:
//
//   block.0:   Conv1d(1 -> d_model, k = 7, padding = 3)
//   block.1-..: one MiniMaxH3AudioEncoderBlock per stride, the channel
//               width doubling at each stage (d_model *= 2 before the
//               block)
//   block.N-1: MiniMaxH3AudioSnake1d(d_model)
//   block.N:   Conv1d(d_model -> d_latent, k = 3, padding = 1)
//
// The Python convolutions are weight_norm'd; per the project decision
// the C++ Conv1ds take the folded plain weights.
class MiniMaxH3AudioEncoder : public Module {
public:
    MiniMaxH3AudioEncoder(
        int64_t d_model,
        const std::vector<int64_t>& strides,
        int64_t d_latent
    );

    Tensor forward(Scope scope, Tensor x);
};
