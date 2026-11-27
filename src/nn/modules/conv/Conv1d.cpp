#include "nn/modules/conv/Conv1d.hpp"
#include "nn/Parameter.hpp"
#include "ggml/Context.hpp"

Conv1d::Conv1d(
    int64_t in_channels,
    int64_t out_channels,
    int64_t kernel_size,
    int64_t stride,
    int64_t padding,
    int64_t dilation,
    bool bias
)
    : kernel_size_(kernel_size),
      stride_(stride),
      padding_(padding),
      dilation_(dilation),
      bias_(bias)
{
    // (OC, IC, K): the checkpoint layout; its ggml layout {K, IC, OC}
    // is the kernel ggml_conv_1d takes (see the class docs).
    modules["weight"] =
        std::make_shared<Parameter>(
            Tensor::Shape({
                out_channels,
                in_channels,
                kernel_size
            })
        );

    if (bias_) {
        modules["bias"] =
            std::make_shared<Parameter>(
                Tensor::Shape({out_channels})
            );
    }
}

Tensor Conv1d::forward(Scope scope, Tensor x) {
    auto weight =
        std::static_pointer_cast<Parameter>(
            modules["weight"])
        ->forward(scope);

    // Conv1D requires that x is contiguous
    if (!x.is_contiguous())
        x = x.contiguous();

    const auto out_channels = weight.shape()[0];

    // conv_1d_precise keeps the im2col in the weight's dtype: ggml's
    // conv_1d downcasts it to F16 for F32 weights, losing the fp32
    // precision the Python reference (and the tests) expect.
    auto conv = scope.runtime().conv_1d_precise(
        *weight,
        *x,
        stride_,
        padding_,
        dilation_
    );

    // x is (IC, L); ggml's result is [L', OC, 1], the (OC, L') channel-
    // first output, L' the PyTorch / ggml output size
    // floor((L + 2 * p - d * (K - 1) - 1) / s) + 1.
    const auto L =
        (x.shape()[1] + 2 * padding_ - dilation_ * (kernel_size_ - 1) - 1) /
        stride_ + 1;

    Tensor y(
        conv,
        Tensor::Shape({out_channels, L})
    );

    if (bias_) {
        auto bias =
            std::static_pointer_cast<Parameter>(
                modules["bias"])
            ->forward(scope);

        /*
         * PyTorch bias:
         *
         * [OC]
         *
         * Broadcast over the (L') length:
         *
         * [OC, L']
         *
         * Logical (ggml) order:
         *
         * [L', OC]
         */
        y = y + bias.reshape(
            Tensor::Shape({
                bias.shape()[0],
                1
            })
        );
    }

    return y;
}
