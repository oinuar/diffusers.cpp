#pragma once

#include "ggml/Tensor.hpp"

class Scope;

class DiagonalGaussianDistribution {
public:
    // `split_dim` is the moments' channel axis: dim 1 for the batched
    // (B, 2C, ...) image moments, dim 0 for the batch-1 (2C, ...) video
    // volumes of the MiniMax-H3 video VAE.
    DiagonalGaussianDistribution(Scope& scope, Tensor parameters, bool deterministic = false, int64_t split_dim = 1);

    Tensor sample(Scope& scope);

    Tensor mode() const {
        return mean_;
    }

    const Tensor& mean() const {
        return mean_;
    }

    const Tensor& logvar() const {
        return logvar_;
    }

private:
    Tensor mean_;
    Tensor logvar_;
    Tensor std_;
    Tensor var_;

    bool deterministic_;
};
