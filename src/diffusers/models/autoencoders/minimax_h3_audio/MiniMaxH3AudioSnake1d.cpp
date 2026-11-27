#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioSnake1d.hpp"
#include "nn/Parameter.hpp"

MiniMaxH3AudioSnake1d::MiniMaxH3AudioSnake1d(int64_t channels) {
    // (1, C, 1): the checkpoint layout, reshaped to (C, 1) for the
    // (C, L) data (the batch-1 convention).
    modules["alpha"] =
        std::make_shared<Parameter>(
            Tensor::Shape({
                1,
                channels,
                1
            })
        );
}

Tensor MiniMaxH3AudioSnake1d::forward(Scope scope, Tensor x) {
    auto alpha =
        std::static_pointer_cast<Parameter>(
            modules["alpha"])
        ->forward(scope)
        .reshape(Tensor::Shape({
            x.shape()[0],
            1
        }));

    // The square is a product, not pow(2): the sine's argument can be
    // negative (log of a negative is NaN).
    auto s = sin(alpha * x);

    return x + (s * s) / (alpha + 1e-9f);
}
