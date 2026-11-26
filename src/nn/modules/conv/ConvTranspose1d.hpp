#pragma once

#include "nn/Module.hpp"

// A 1-D transposed convolution on (C, L) signals, mirroring
// nn.ConvTranspose1d on the ggml backend:
//
//   * The checkpoint (nn.ConvTranspose1d) stores the weight as
//     (IC, OC, K); its ggml layout {K, OC, IC} is exactly the kernel
//     ggml_conv_transpose_1d takes, so the Parameter binds the GGUF
//     tensor directly (no load-time permutation).
//   * The data travels channel-first (IC, L) (the batch-1 convention);
//     the output is (OC, L').
//   * ggml_conv_transpose_1d implements only the plain form
//     (padding = 0, dilation = 1, no output padding) and is used
//     directly for it. The general form (any padding / dilation /
//     output_padding) is built from the identity
//
//         z[j] = sum_k x[(j + p - k * d) / s] * w[k]     (the index an
//                                                        in-range
//                                                        multiple of s)
//
//       as a plain conv1d on the zero-inserted upsample of x:
//
//         z[j] = y[j + start],   start = p - (K - 1) * d
//         y = conv1d(x_u2, flip(w), dilation = d)
//         x_u2 = x_u zero-padded on both ends, x_u[i * s] = x[i]
//
//       which keeps the op a composition of the plain conv1d, pad and
//       slice ops (works through the meta backend and in graphs).
class ConvTranspose1d : public Module {
public:
    ConvTranspose1d(
        int64_t in_channels,
        int64_t out_channels,
        int64_t kernel_size,
        int64_t stride = 1,
        int64_t padding = 0,
        int64_t output_padding = 0,
        int64_t dilation = 1,
        bool bias = true
    );

    Tensor forward(Scope scope, Tensor x);

public:
    int64_t kernel_size_;
    int64_t stride_;
    int64_t padding_;
    int64_t output_padding_;
    int64_t dilation_;
    bool bias_;
};
