#pragma once

#include "nn/Module.hpp"
#include <array>

// A 3-D convolution on (T, H, W) volumes, mirroring nn.Conv3d on the
// ggml backend:
//
//   * The checkpoint stores the weight as (OC, IC, KD, KH, KW). The
//     C++ Parameter is declared 4-D (OC*IC, KD, KH, KW) -- the flat
//     row-major byte layout is identical, so the GGUF tensor binds
//     directly and no load-time permutation is needed. The fused
//     (OC*IC, ...) row layout is exactly the kernel that
//     ggml_conv_3d_direct accepts.
//   * The data travels as a channel-first 4-D volume (C, T, H, W)
//     (batch 1); the output volume is (OC, T', H', W').
//   * Only zero padding: a non-zero padding is ggml's p0/p1/p2; any
//     other pad mode is the caller's job via Tensor::pad.
class Conv3d : public Module {
public:
    Conv3d(
        int64_t in_channels,
        int64_t out_channels,
        int64_t kernel_size,
        int64_t stride = 1,
        int64_t padding = 0,
        int64_t dilation = 1,
        bool bias = true
    );

    // Per-axis forms, (KD, KH, KW) / (ST, SH, SW) / (PT, PH, PW) /
    // (DT, DH, DW), mirroring the nn.Conv3d constructor argument
    // shapes.
    Conv3d(
        int64_t in_channels,
        int64_t out_channels,
        std::array<int64_t, 3> kernel_size,
        std::array<int64_t, 3> stride = {1, 1, 1},
        std::array<int64_t, 3> padding = {0, 0, 0},
        std::array<int64_t, 3> dilation = {1, 1, 1},
        bool bias = true
    );

    Tensor forward(Scope scope, Tensor x);

public:
    std::array<int64_t, 3> kernel_size_;
    std::array<int64_t, 3> stride_;
    std::array<int64_t, 3> padding_;
    std::array<int64_t, 3> dilation_;
    bool bias_;
};
