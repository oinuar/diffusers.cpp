#pragma once

#include "ggml/Tensor.hpp"

class Scope;

// The MiniMax-H3 audio VAE posterior, parameterized as (mean,
// log_std) (autoencoder_kl_minimax_h3_audio.py,
// MiniMaxH3AudioDiagonalGaussianDistribution): the checkpoint keeps
// two separate Conv1d heads (mean_proj, logs_proj) instead of one
// fused moments projection, and the second head predicts the log
// standard deviation, not the log variance. The two tensors are
// stored as produced, and mode() is bit-for-bit mean_proj's output.
//
// Stochastic inputs are passed explicitly (project convention):
// sample() takes the noise tensor.
class MiniMaxH3AudioDiagonalGaussianDistribution {
public:
    MiniMaxH3AudioDiagonalGaussianDistribution(Tensor mean, Tensor logs);

    Tensor mode() const {
        return mean_;
    }

    // mean + exp(logs) * noise, noise shaped like mean.
    Tensor sample(Tensor noise);

    const Tensor& mean() const {
        return mean_;
    }

    const Tensor& logs() const {
        return logs_;
    }

private:
    Tensor mean_;
    Tensor logs_;
    Tensor std_;
};
