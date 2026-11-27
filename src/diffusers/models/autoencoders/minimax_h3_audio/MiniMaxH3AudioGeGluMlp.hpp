#pragma once

#include "nn/Module.hpp"

// The MiniMax-H3 audio VAE's pre-norm GeGLU MLP
// (autoencoder_kl_minimax_h3_audio.py, MiniMaxH3AudioGeGluMlp):
// `w2(gelu_tanh(w0(norm(x))) * w1(norm(x)))` (GELU, tanh approx).
class MiniMaxH3AudioGeGluMlp : public Module {
public:
    MiniMaxH3AudioGeGluMlp(int64_t in_features, int64_t hidden_features);

    // x: (S, in_features) or (B, S, in_features).
    Tensor forward(Scope scope, Tensor x);
};
