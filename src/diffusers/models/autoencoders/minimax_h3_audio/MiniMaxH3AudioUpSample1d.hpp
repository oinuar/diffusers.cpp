#pragma once

#include "nn/Module.hpp"

// The MiniMax-H3 audio VAE's anti-aliased `ratio`x upsampler
// (autoencoder_kl_minimax_h3_audio.py, MiniMaxH3AudioUpSample1d):
// a depthwise Kaiser-sinc transposed convolution
// (`F.conv_transpose1d`, stride = ratio, groups = C) scaled by
// `ratio`, sandwiched between a replicate pad (`pad` on both sides,
// `pad = K // ratio - 1`) and the `[..., pad_left : -pad_right]`
// slice:
//
//   pad_left  = pad * ratio + (K - ratio) // 2
//   pad_right = pad * ratio + (K - ratio + 1) // 2
//
// ggml_conv_transpose_1d has no groups form, so the depthwise
// transpose runs as the zero-insertion identity of the plain
// conv_transpose (padding = 0, dilation = 1, no output padding):
// `z[j] = y[j - (K - 1)]` with `y = conv1d_dw(x_u, flip(f))`,
// `x_u[i * ratio] = x[i]` zero-extended on both ends by K - 1.
//
// The `filter` buffer (1, 1, K) is persistent in the checkpoint; it
// is declared as a loaded Parameter, not computed in C++.
class MiniMaxH3AudioUpSample1d : public Module {
public:
    MiniMaxH3AudioUpSample1d(int64_t ratio, int64_t kernel_size);

    Tensor forward(Scope scope, Tensor x);

public:
    int64_t ratio_;
    int64_t pad_;
    int64_t pad_left_;
    int64_t pad_right_;
    int64_t kernel_size_;
};
