#pragma once

#include "nn/Module.hpp"

// A 1-D convolution on (C, L) signals, mirroring nn.Conv1d on the ggml
// backend:
//
//   * The checkpoint stores the weight as (OC, IC, K); its ggml layout
//     {K, IC, OC} is exactly the kernel ggml_conv_1d takes, so the
//     Parameter binds the GGUF tensor directly (no load-time permutation).
//   * The data travels channel-first (IC, L) (the batch-1 convention);
//     the output is (OC, L').
//   * Only zero padding: a non-zero padding is ggml's p0; any other pad
//     mode is the caller's job via Tensor::pad.
class Conv1d : public Module {
public:
    Conv1d(
        int64_t in_channels,
        int64_t out_channels,
        int64_t kernel_size,
        int64_t stride = 1,
        int64_t padding = 0,
        int64_t dilation = 1,
        bool bias = true
    );

    Tensor forward(Scope scope, Tensor x);

public:
    int64_t kernel_size_;
    int64_t stride_;
    int64_t padding_;
    int64_t dilation_;
    bool bias_;
};
