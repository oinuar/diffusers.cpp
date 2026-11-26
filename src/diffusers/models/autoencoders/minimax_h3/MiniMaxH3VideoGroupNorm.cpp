#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoGroupNorm.hpp"
#include "nn/Parameter.hpp"
#include "ggml/Context.hpp"

MiniMaxH3VideoGroupNorm::MiniMaxH3VideoGroupNorm(
    int64_t num_groups,
    int64_t num_channels,
    float eps,
    bool affine,
    bool bias
)
    : GroupNorm(num_groups, num_channels, eps, affine, bias),
      num_groups_(num_groups),
      eps_(eps),
      affine_(affine),
      bias_(bias)
{
}

Tensor MiniMaxH3VideoGroupNorm::forward(Scope scope, Tensor x) {
    auto shape = x.shape();

    const int64_t channels = shape[0];
    const int64_t frames = shape[1];
    const int64_t height = shape[2];
    const int64_t width = shape[3];

    /*
        PyTorch (B, C, T, H, W):

          |
          v
        permute(0, 2, 1, 3, 4) -> (B, T, C, H, W)
          |
          v
        view -> (B * T, C, 1, H, W), a GroupNorm over (C / G, H, W)

        With the batch folded out, the temporal axis is the batch axis:
        each frame is normalized in isolation and the statistics never
        mix across frames.
    */
    x = x.permute({1, 0, 2, 3});

    x = x.reshape({
        frames,
        num_groups_,
        -1
    });

    x = Tensor(
        scope.runtime().norm(
            *x,
            eps_
        ),
        x.shape()
    );

    x = x.reshape({
        frames,
        channels,
        height,
        width
    });

    x = x.permute({1, 0, 2, 3});

    if (affine_) {

        auto weight =
            std::static_pointer_cast<Parameter>(
                modules["weight"])
            ->forward(scope);

        weight = weight.reshape({
            channels,
            1,
            1,
            1
        });

        x = x * weight;

        if (bias_) {
            auto bias =
                std::static_pointer_cast<Parameter>(
                    modules["bias"])
                ->forward(scope);

            bias = bias.reshape({
                channels,
                1,
                1,
                1
            });

            x = x + bias;
        }
    }

    return x;
}
