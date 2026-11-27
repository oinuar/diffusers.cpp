#pragma once

#include "nn/Module.hpp"

// The MiniMax-H3 audio VAE's depthwise Kaiser-sinc low-pass filter
// (autoencoder_kl_minimax_h3_audio.py,
// MiniMaxH3AudioLowPassFilter1d), i.e. the anti-aliased downsampler:
// a depthwise `Conv1d` (groups = C) with a stride, replicate-padded on
// the left by `pad_left = K // 2 - (K even ? 1 : 0)` and on the right
// by `pad_right = K // 2` (the padding is a Tensor::pad op; the conv
// itself runs with zero padding).
//
// The `filter` buffer (1, 1, K) is persistent in the checkpoint (the
// kaiser_sinc_filter1d value, registered in Python); it is declared as
// a loaded Parameter, not computed in C++.
class MiniMaxH3AudioLowPassFilter1d : public Module {
public:
    MiniMaxH3AudioLowPassFilter1d(
        float cutoff,
        float half_width,
        int64_t stride,
        int64_t kernel_size
    );

    Tensor forward(Scope scope, Tensor x);

public:
    int64_t pad_left_;
    int64_t pad_right_;
    int64_t stride_;
    int64_t kernel_size_;
};
