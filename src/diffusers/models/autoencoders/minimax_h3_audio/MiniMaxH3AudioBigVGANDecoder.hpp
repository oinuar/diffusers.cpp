#pragma once

#include "nn/Module.hpp"
#include <vector>

// The MiniMax-H3 audio VAE's BigVGAN decoder
// (autoencoder_kl_minimax_h3_audio.py,
// MiniMaxH3AudioBigVGANDecoder):
//
//     conv_pre (Conv1d)
//     per stage: ups.<i>.0 (a ConvTranspose1d inside a single-element
//                ModuleList, the checkpoint's nesting), then
//                num_kernels parallel AMPBlocks whose outputs are
//                summed and divided by the count
//     activation_post (alias-free SnakeBeta)
//     conv_post (Conv1d -> 1 channel, no bias)
//     clamp to [-1, 1]
//
// The input travels as (C, N) (the batch-1 convention); the output is
// (1, N * prod(upsample_rates)) = (1, N * 800) at the released rates.
//
// The Python model's convolutions carry weight_norm; per the project
// decision (tasks/README.md) the weights are taken as folded plain
// weights and the C++ convs are plain Conv1d / ConvTranspose1d.
class MiniMaxH3AudioBigVGANDecoder : public Module {
public:
    MiniMaxH3AudioBigVGANDecoder(
        int64_t in_channels,
        int64_t upsample_initial_channel,
        const std::vector<int64_t>& upsample_rates,
        const std::vector<int64_t>& upsample_kernel_sizes,
        const std::vector<int64_t>& resblock_kernel_sizes,
        const std::vector<std::vector<int64_t>>& resblock_dilation_sizes
    );

    Tensor forward(Scope scope, Tensor x);

private:
    size_t num_kernels_;
    size_t num_upsamples_;
};
