#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioBigVGANDecoder.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioAMPBlock.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioActivation1d.hpp"
#include "nn/ModuleList.hpp"
#include "nn/modules/conv/Conv1d.hpp"
#include "nn/modules/conv/ConvTranspose1d.hpp"

MiniMaxH3AudioBigVGANDecoder::MiniMaxH3AudioBigVGANDecoder(
    int64_t in_channels,
    int64_t upsample_initial_channel,
    const std::vector<int64_t>& upsample_rates,
    const std::vector<int64_t>& upsample_kernel_sizes,
    const std::vector<int64_t>& resblock_kernel_sizes,
    const std::vector<std::vector<int64_t>>& resblock_dilation_sizes
)
    : num_kernels_(resblock_kernel_sizes.size()),
      num_upsamples_(upsample_rates.size())
{
    if (upsample_kernel_sizes.size() != num_upsamples_)
        throw std::invalid_argument(
            "MiniMaxH3AudioBigVGANDecoder: upsample_kernel_sizes (" +
            std::to_string(upsample_kernel_sizes.size()) +
            ") must have one entry per upsample rate (" +
            std::to_string(num_upsamples_) + ")");

    if (resblock_dilation_sizes.size() != num_kernels_)
        throw std::invalid_argument(
            "MiniMaxH3AudioBigVGANDecoder: resblock_dilation_sizes (" +
            std::to_string(resblock_dilation_sizes.size()) +
            ") must have one entry per resblock kernel size (" +
            std::to_string(num_kernels_) + ")");

    modules["conv_pre"] =
        std::make_shared<Conv1d>(
            in_channels,
            upsample_initial_channel,
            7,
            1,
            3
        );

    auto ups = std::make_shared<ModuleList>(num_upsamples_);
    auto resblocks = std::make_shared<ModuleList>(num_upsamples_ * num_kernels_);

    size_t r = 0;

    for (size_t i = 0; i < num_upsamples_; ++i) {
        // Each upsampler is wrapped in a one-element ModuleList in the
        // Python reference (the checkpoint's `ups.<i>.0`); the nesting
        // is kept so the state dict stays a passthrough.
        auto stage = std::make_shared<ModuleList>(1);

        (*stage)[0] = std::make_shared<ConvTranspose1d>(
            upsample_initial_channel / (1LL << i),
            upsample_initial_channel / (1LL << (i + 1)),
            upsample_kernel_sizes[i],
            upsample_rates[i],
            (upsample_kernel_sizes[i] - upsample_rates[i]) / 2
        );

        (*ups)[i] = stage;

        const auto channels = upsample_initial_channel / (1LL << (i + 1));

        for (size_t j = 0; j < num_kernels_; ++j)
            (*resblocks)[r++] = std::make_shared<MiniMaxH3AudioAMPBlock>(
                channels,
                resblock_kernel_sizes[j],
                resblock_dilation_sizes[j]
            );
    }

    // The stage after the last upsampler: the activation and the
    // final (bias-less) 1-channel convolution.
    const auto channels = upsample_initial_channel / (1LL << num_upsamples_);

    modules["ups"] = ups;
    modules["resblocks"] = resblocks;

    modules["activation_post"] =
        std::make_shared<MiniMaxH3AudioActivation1d>(
            channels,
            MiniMaxH3AudioActivation1d::Activation::SnakeBeta
        );

    modules["conv_post"] =
        std::make_shared<Conv1d>(
            channels,
            1,
            7,
            1,
            3,
            1,
            /* bias = */ false
        );
}

Tensor MiniMaxH3AudioBigVGANDecoder::forward(Scope scope, Tensor x) {
    x = std::static_pointer_cast<Conv1d>(modules["conv_pre"])->forward(scope, x);

    auto ups = std::static_pointer_cast<ModuleList>(modules["ups"]);
    auto resblocks = std::static_pointer_cast<ModuleList>(modules["resblocks"]);

    for (size_t i = 0; i < num_upsamples_; ++i) {
        auto stage = std::static_pointer_cast<ModuleList>((*ups)[i]);

        x = std::static_pointer_cast<ConvTranspose1d>((*stage)[0])->forward(scope, x);

        // The parallel AMP blocks each consume the stage's upsampled
        // input; their outputs are summed and the sum (not the input)
        // becomes the stage's output, divided by the block count.
        Tensor residual;

        for (size_t j = 0; j < num_kernels_; ++j) {
            auto block =
                std::static_pointer_cast<MiniMaxH3AudioAMPBlock>(
                    (*resblocks)[i * num_kernels_ + j]
                );

            auto out = block->forward(scope, x);

            residual = (j == 0) ? out : residual + out;
        }

        x = residual / (float)num_kernels_;
    }

    x = std::static_pointer_cast<MiniMaxH3AudioActivation1d>(
        modules["activation_post"])
        ->forward(scope, x);

    x = std::static_pointer_cast<Conv1d>(modules["conv_post"])->forward(scope, x);

    return x.clamp(-1.0f, 1.0f);
}
