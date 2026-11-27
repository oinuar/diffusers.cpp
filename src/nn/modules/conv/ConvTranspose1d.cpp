#include "nn/modules/conv/ConvTranspose1d.hpp"
#include "nn/Parameter.hpp"
#include "ggml/Context.hpp"
#include <stdexcept>
#include <vector>

namespace {

// PyTorch's conv_transpose1d output length
// (L - 1) * s - 2 * p + d * (K - 1) + op + 1.
int64_t conv_transpose_out_size(int64_t L, int64_t K, int64_t s, int64_t p, int64_t d, int64_t op) {
    return (L - 1) * s - 2 * p + d * (K - 1) + op + 1;
}

}

ConvTranspose1d::ConvTranspose1d(
    int64_t in_channels,
    int64_t out_channels,
    int64_t kernel_size,
    int64_t stride,
    int64_t padding,
    int64_t output_padding,
    int64_t dilation,
    bool bias
)
    : kernel_size_(kernel_size),
      stride_(stride),
      padding_(padding),
      output_padding_(output_padding),
      dilation_(dilation),
      bias_(bias)
{
    // (IC, OC, K): the nn.ConvTranspose1d checkpoint layout; its ggml
    // layout {K, OC, IC} is the kernel ggml_conv_transpose_1d takes
    // (see the class docs).
    modules["weight"] =
        std::make_shared<Parameter>(
            Tensor::Shape({
                in_channels,
                out_channels,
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

Tensor ConvTranspose1d::forward(Scope scope, Tensor x) {
    auto weight =
        std::static_pointer_cast<Parameter>(
            modules["weight"])
        ->forward(scope);

    // ConvTranspose1D requires that x is contiguous
    if (!x.is_contiguous())
        x = x.contiguous();

    const auto out_channels = weight.shape()[1];
    const auto L = x.shape()[1];
    const auto K = kernel_size_;
    const auto s = stride_;
    const auto p = padding_;
    const auto d = dilation_;
    const auto op = output_padding_;

    const auto L_out = conv_transpose_out_size(L, K, s, p, d, op);

    if (L_out <= 0)
        throw std::runtime_error(
            "ConvTranspose1d: the output length is " +
            std::to_string(L_out) +
            " (input length " + std::to_string(L) +
            ", kernel " + std::to_string(K) +
            ", stride " + std::to_string(s) +
            ", padding " + std::to_string(p) +
            ", dilation " + std::to_string(d) +
            ", output_padding " + std::to_string(op) + ")");

    Tensor y;

    if (p == 0 && d == 1 && op == 0) {
        // The plain form ggml_conv_transpose_1d implements directly:
        // the kernel (IC, OC, K) travels as-is (ggml {K, OC, IC}), the
        // result is [L', OC, N, 1], L' = (L - 1) * s + K.
        auto conv = scope.runtime().conv_transpose_1d(
            *weight,
            *x,
            s,
            0,
            1
        );

        y = Tensor(
            conv,
            Tensor::Shape({out_channels, (L - 1) * s + K})
        );
    } else {
        // The general form (see the class docs): z[j] is a plain conv1d
        // of the zero-inserted upsample of x (x_u[i * s] = x[i]) with
        // the kernel reversed along K:
        //
        //   z[j] = y_f[j + start],  start = p - (K - 1) * d
        //   y_f = conv1d(x_u, flip(w), dilation = d)   (zero-extended)
        //
        // so the output window [start, start + L_out) of y_f is read
        // back with a pad + slice.
        //
        // The (OC, IC, K) conv1d kernel, reversed along K (the flip is
        // a gather over the K kernel positions, a static host index).
        Tensor kernel = weight.permute(Tensor::Shape({1, 0, 2}));

        std::vector<int32_t> flip_idx(K);

        for (int64_t k = 0; k < K; ++k)
            flip_idx[k] = static_cast<int32_t>(K - 1 - k);
        kernel = kernel.index_select(
            2,
            scope.context().create<int32_t>(Tensor::Shape{K}, [idx = std::move(flip_idx)](std::mt19937&) { return idx; })
        );

        // ggml_conv_1d reshapes its kernel, which must be contiguous
        // (index_select returned a permuted view).
        if (!kernel.is_contiguous())
            kernel = kernel.contiguous();

        // x_u: (IC, L) -> (IC, (L - 1) * s + 1), x_u[i * s] = x[i]:
        // insert (s - 1) zeros between the samples.
        Tensor x_u = x;

        if (s != 1)
            x_u = x.unsqueeze(2)
                .pad({0, s - 1})
                .flatten(1)
                .narrow(1, 0, (L - 1) * s + 1);

        // The y_f window the transpose reads is
        // [max(0, start), max(0, start) + L_out): left-pad x_u so the
        // window starts at 0, and right-pad so the conv1d output
        // reaches the end of the window (its extra zeros are part of
        // the zero-extension anyway, feeding e.g. the output_padding
        // tail).
        const auto start = p - d * (K - 1);
        const auto left = start < 0 ? -start : 0;
        const auto lo = start > 0 ? start : 0;
        const auto right =
            lo + L_out + d * (K - 1) > left + x_u.shape()[1]
            ? lo + L_out + d * (K - 1) - left - x_u.shape()[1]
            : 0;

        auto x_u2 = x_u.pad({left, right});

        // conv_1d_precise: the fp32-precise form (see Conv1d for why
        // the plain conv_1d is not used).
        auto conv = scope.runtime().conv_1d_precise(
            *kernel,
            *x_u2,
            1,
            0,
            d
        );

        // (OC, x_u2_len - (K - 1) * d); z is the window [lo, lo + L_out).
        y = Tensor(
            conv,
            Tensor::Shape({out_channels, x_u2.shape()[1] - d * (K - 1)})
        );

        if (lo != 0 || y.shape()[1] != L_out)
            y = y.narrow(1, lo, L_out);
    }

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
