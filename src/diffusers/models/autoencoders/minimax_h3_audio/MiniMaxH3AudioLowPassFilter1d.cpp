#include "ggml/Runtime.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioLowPassFilter1d.hpp"
#include "nn/Parameter.hpp"

MiniMaxH3AudioLowPassFilter1d::MiniMaxH3AudioLowPassFilter1d(
    float cutoff,
    float half_width,
    int64_t stride,
    int64_t kernel_size
)
    : pad_left_(kernel_size / 2 - (kernel_size % 2 == 0 ? 1 : 0)),
      pad_right_(kernel_size / 2),
      stride_(stride),
      kernel_size_(kernel_size)
{
    (void)cutoff;
    (void)half_width;

    // (1, 1, K): the checkpoint's persistent Kaiser-sinc buffer
    // (one tap per input channel, expanded over the channels at
    // forward time).
    modules["filter"] =
        std::make_shared<Parameter>(
            Tensor::Shape({
                1,
                1,
                kernel_size
            })
        );
}

Tensor MiniMaxH3AudioLowPassFilter1d::forward(Scope scope, Tensor x) {
    // Replicate padding over the (last) time axis.
    if (pad_left_ > 0 || pad_right_ > 0)
        x = x.pad({pad_left_, pad_right_}, "replicate");

    // Depthwise conv: the (1, 1, K) filter expanded to (C, 1, K).
    auto filter =
        std::static_pointer_cast<Parameter>(
            modules["filter"])
        ->forward(scope)
        .expand(Tensor::Shape({
            x.shape()[0],
            1,
            kernel_size_
        }));

    auto conv = scope.runtime().conv_1d_dw_precise(
        *filter,
        *x,
        stride_,
        0,
        1
    );

    // ggml's result is [L', C, 1], the (C, L') channel-first output,
    // L' = (L + pad_left + pad_right - K) / stride + 1.
    const auto L =
        (x.shape()[1] - kernel_size_) / stride_ + 1;

    return Tensor(conv, Tensor::Shape({x.shape()[0], L}));
}
