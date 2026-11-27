#pragma once

#include "nn/Module.hpp"

// The MiniMax-H3 audio VAE's DAC residual unit
// (autoencoder_kl_minimax_h3_audio.py,
// MiniMaxH3AudioResidualUnit):
// `Snake1d -> Conv1d(k = 7, dilation, padding = (7 - 1) * dilation // 2)
//  -> Snake1d -> Conv1d(k = 1)`, plus a shortcut that is center-cropped
// (`hidden_states[..., pad:-pad]`, `pad = (L_in - L_out) // 2`) when the
// block shrinks the time axis (defensive: the k = 7 / exact-padding
// combination never shrinks, but the reference has the branch).
//
// The Python convolutions are weight_norm'd; per the project decision
// the C++ Conv1ds take the folded plain weights.
class MiniMaxH3AudioResidualUnit : public Module {
public:
    MiniMaxH3AudioResidualUnit(int64_t dim, int64_t dilation);

    Tensor forward(Scope scope, Tensor x);
};
