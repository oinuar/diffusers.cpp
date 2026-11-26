#include "nn/modules/conv/Conv3d.hpp"
#include "nn/Parameter.hpp"
#include "ggml/Context.hpp"

namespace {

std::array<int64_t, 3> axis3(int64_t value) {
    return {value, value, value};
}

// ggml's output-size formula (ggml.c), matching PyTorch's
// floor((in + 2 * p - d * (k - 1) - 1) / s) + 1.
int64_t conv_out_size(int64_t in, int64_t k, int64_t s, int64_t p, int64_t d) {
    return (in + 2 * p - d * (k - 1) - 1) / s + 1;
}

}

Conv3d::Conv3d(
    int64_t in_channels,
    int64_t out_channels,
    int64_t kernel_size,
    int64_t stride,
    int64_t padding,
    int64_t dilation,
    bool bias
)
    : Conv3d(
        in_channels,
        out_channels,
        axis3(kernel_size),
        axis3(stride),
        axis3(padding),
        axis3(dilation),
        bias
    )
{
}

Conv3d::Conv3d(
    int64_t in_channels,
    int64_t out_channels,
    std::array<int64_t, 3> kernel_size,
    std::array<int64_t, 3> stride,
    std::array<int64_t, 3> padding,
    std::array<int64_t, 3> dilation,
    bool bias
)
    : kernel_size_(kernel_size),
      stride_(stride),
      padding_(padding),
      dilation_(dilation),
      bias_(bias)
{
    // (OC*IC, KD, KH, KW): the fused row-major layout of the
    // checkpoint's (OC, IC, KD, KH, KW) tensor, the kernel layout
    // ggml_conv_3d_direct accepts (see the class docs).
    modules["weight"] =
        std::make_shared<Parameter>(
            Tensor::Shape({
                out_channels * in_channels,
                kernel_size[0],
                kernel_size[1],
                kernel_size[2]
            })
        );

    if (bias_) {
        modules["bias"] =
            std::make_shared<Parameter>(
                Tensor::Shape({out_channels})
            );
    }
}

Tensor Conv3d::forward(Scope scope, Tensor x) {
    auto weight =
        std::static_pointer_cast<Parameter>(
            modules["weight"])
        ->forward(scope);

    // Conv3D requires that x is contiguous
    if (!x.is_contiguous())
        x = x.contiguous();

    // x is (C, T, H, W): C = in_channels, the remaining axes in
    // (T, H, W) order. ggml's conv_3d_direct walks the input as
    // (W, H, T) (its ne[0], ne[1], ne[2]), so the per-axis values
    // feed it in reversed order: (W, H, T) = (axis 2, 1, 0).
    const auto in_channels = x.shape()[0];
    const auto out_channels = weight.shape()[0] / in_channels;

    auto conv = scope.runtime().conv_3d_direct(
        *weight,
        *x,
        stride_[2],
        stride_[1],
        stride_[0],
        padding_[2],
        padding_[1],
        padding_[0],
        dilation_[2],
        dilation_[1],
        dilation_[0],
        in_channels,
        1,
        out_channels
    );

    auto shape = x.shape();

    shape[0] = out_channels;

    shape[1] = conv_out_size(
        x.shape()[1],
        kernel_size_[0],
        stride_[0],
        padding_[0],
        dilation_[0]
    );

    shape[2] = conv_out_size(
        x.shape()[2],
        kernel_size_[1],
        stride_[1],
        padding_[1],
        dilation_[1]
    );

    shape[3] = conv_out_size(
        x.shape()[3],
        kernel_size_[2],
        stride_[2],
        padding_[2],
        dilation_[2]
    );

    Tensor y(
        conv,
        shape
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
         * Broadcast over the (T, H, W) volume:
         *
         * [OC, T, H, W]
         *
         * Logical (ggml) order:
         *
         * [W, H, T, OC]
         */
        auto bias_4d = bias.reshape(
            Tensor::Shape({
                bias.shape()[0],
                1,
                1,
                1
            })
        );

        y = y + bias_4d;
    }

    return y;
}
