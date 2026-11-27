#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioSnakeBeta.hpp"
#include "nn/Parameter.hpp"

MiniMaxH3AudioSnakeBeta::MiniMaxH3AudioSnakeBeta(int64_t channels) {
    // (C,) log-space frequency / magnitude parameters, reshaped to
    // (C, 1) for the (C, L) data (the batch-1 convention).
    modules["alpha"] =
        std::make_shared<Parameter>(
            Tensor::Shape({channels})
        );

    modules["beta"] =
        std::make_shared<Parameter>(
            Tensor::Shape({channels})
        );
}

Tensor MiniMaxH3AudioSnakeBeta::forward(Scope scope, Tensor x) {
    auto alpha =
        std::static_pointer_cast<Parameter>(
            modules["alpha"])
        ->forward(scope)
        .reshape(Tensor::Shape({
            x.shape()[0],
            1
        }));

    auto beta =
        std::static_pointer_cast<Parameter>(
            modules["beta"])
        ->forward(scope)
        .reshape(Tensor::Shape({
            x.shape()[0],
            1
        }));

    // The square is a product, not pow(2): the sine's argument can be
    // negative (log of a negative is NaN).
    auto s = sin(exp(alpha) * x);

    return x + (s * s) / (exp(beta) + 1e-9f);
}
