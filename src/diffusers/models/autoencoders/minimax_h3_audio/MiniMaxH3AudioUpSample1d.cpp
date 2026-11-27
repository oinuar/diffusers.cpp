#include "ggml/Context.hpp"
#include "ggml/Runtime.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioUpSample1d.hpp"
#include "nn/Parameter.hpp"

MiniMaxH3AudioUpSample1d::MiniMaxH3AudioUpSample1d(
    int64_t ratio,
    int64_t kernel_size
)
    : ratio_(ratio),
      pad_(kernel_size / ratio - 1),
      kernel_size_(kernel_size)
{
    pad_left_ = pad_ * ratio_ + (kernel_size_ - ratio_) / 2;
    pad_right_ = pad_ * ratio_ + (kernel_size_ - ratio_ + 1) / 2;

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

Tensor MiniMaxH3AudioUpSample1d::forward(Scope scope, Tensor x) {
    // Replicate padding on both sides (the Python `F.pad(..., mode
    // = "replicate")`).
    if (pad_ > 0)
        x = x.pad({pad_, pad_}, "replicate");

    const auto C = x.shape()[0];
    const auto L = x.shape()[1];
    const auto K = kernel_size_;
    const auto s = ratio_;

    // The (1, 1, K) filter, flipped along K (the transpose reads the
    // kernel in reverse) and expanded to (C, 1, K).
    std::vector<int32_t> flip_idx(K);

    for (int64_t k = 0; k < K; ++k)
        flip_idx[k] = static_cast<int32_t>(K - 1 - k);

    auto filter =
        std::static_pointer_cast<Parameter>(
            modules["filter"])
        ->forward(scope)
        .index_select(
            2,
            scope.context().create<int32_t>(
                Tensor::Shape{K},
                [idx = std::move(flip_idx)](std::mt19937&) { return idx; })
        )
        .expand(Tensor::Shape({C, 1, K}));

    // x_u: (C, L) -> (C, (L - 1) * s + 1), x_u[i * s] = x[i]: insert
    // (s - 1) zeros after each sample.
    auto x_u = x.unsqueeze(2)
        .pad({0, s - 1})
        .flatten(1)
        .narrow(1, 0, (L - 1) * s + 1);

    // Zero-extend both ends by K - 1 (the identity's window).
    auto x_u2 = x_u.pad({K - 1, K - 1});

    // y = conv1d_dw(x_u2, flip(f)): (C, (L - 1) * s + K), which is
    // exactly the transposed-convolution output, unscaled.
    auto conv = scope.runtime().conv_1d_dw_precise(
        *filter,
        *x_u2,
        1,
        0,
        1
    );

    Tensor y(
        conv,
        Tensor::Shape({C, (L - 1) * s + K})
    );

    // The `ratio`x scale, then the trailing slice
    // `[..., pad_left : -pad_right]`.
    y = y * (float)s;

    return y.narrow(
        1,
        pad_left_,
        (L - 1) * s + K - pad_left_ - pad_right_
    );
}
