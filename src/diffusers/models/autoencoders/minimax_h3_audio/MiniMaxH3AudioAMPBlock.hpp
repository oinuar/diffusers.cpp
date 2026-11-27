#pragma once

#include "nn/Module.hpp"
#include <vector>

// The MiniMax-H3 audio VAE's BigVGAN anti-aliased multi-periodicity
// block (autoencoder_kl_minimax_h3_audio.py,
// MiniMaxH3AudioAMPBlock, AMPBlock1): per dilation entry a
// (dilated Conv1d, dilation-1 Conv1d) pair, every convolution
// preceded by its own alias-free SnakeBeta activation (task 10's
// MiniMaxH3AudioActivation1d). The forward accumulates
//
//     x += conv2(act2(conv1(act1(x))))
//
// per pair; the alternating activation layout is the checkpoint's
// `activations` ModuleList of 2 * len(dilation) entries, the even
// ones before convs1, the odd ones before convs2.
//
// The Python model's convolutions carry weight_norm; per the project
// decision (tasks/README.md) the weights are taken as folded plain
// weights and the C++ convs are plain Conv1ds.
class MiniMaxH3AudioAMPBlock : public Module {
public:
    MiniMaxH3AudioAMPBlock(
        int64_t channels,
        int64_t kernel_size,
        const std::vector<int64_t>& dilation
    );

    // x: (C, L); returns (C, L) (the conv paddings keep the length).
    Tensor forward(Scope scope, Tensor x);
};
