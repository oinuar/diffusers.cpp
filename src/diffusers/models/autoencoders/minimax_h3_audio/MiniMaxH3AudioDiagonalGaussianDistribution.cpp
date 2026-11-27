#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioDiagonalGaussianDistribution.hpp"

MiniMaxH3AudioDiagonalGaussianDistribution::MiniMaxH3AudioDiagonalGaussianDistribution(
    Tensor mean,
    Tensor logs
)
    : mean_(std::move(mean)),
      logs_(std::move(logs)),
      std_(exp(logs_))
{
}

Tensor MiniMaxH3AudioDiagonalGaussianDistribution::sample(Tensor noise) {
    return mean_ + std_ * noise;
}
