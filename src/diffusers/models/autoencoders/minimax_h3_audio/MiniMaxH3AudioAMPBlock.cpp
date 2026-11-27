#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioAMPBlock.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioActivation1d.hpp"
#include "nn/ModuleList.hpp"
#include "nn/modules/conv/Conv1d.hpp"

MiniMaxH3AudioAMPBlock::MiniMaxH3AudioAMPBlock(
    int64_t channels,
    int64_t kernel_size,
    const std::vector<int64_t>& dilation
) {
    auto convs1 = std::make_shared<ModuleList>(dilation.size());
    auto convs2 = std::make_shared<ModuleList>(dilation.size());
    auto activations = std::make_shared<ModuleList>(2 * dilation.size());

    size_t i = 0;

    for (auto d : dilation) {
        (*convs1)[i] = std::make_shared<Conv1d>(
            channels,
            channels,
            kernel_size,
            1,
            (kernel_size * d - d) / 2,
            d
        );

        (*convs2)[i] = std::make_shared<Conv1d>(
            channels,
            channels,
            kernel_size,
            1,
            (kernel_size - 1) / 2
        );

        // The even activation precedes the pair's first (dilated)
        // convolution, the odd one its second.
        (*activations)[2 * i] =
            std::make_shared<MiniMaxH3AudioActivation1d>(
                channels,
                MiniMaxH3AudioActivation1d::Activation::SnakeBeta
            );

        (*activations)[2 * i + 1] =
            std::make_shared<MiniMaxH3AudioActivation1d>(
                channels,
                MiniMaxH3AudioActivation1d::Activation::SnakeBeta
            );

        ++i;
    }

    modules["convs1"] = convs1;
    modules["convs2"] = convs2;
    modules["activations"] = activations;
}

Tensor MiniMaxH3AudioAMPBlock::forward(Scope scope, Tensor x) {
    auto convs1 = std::static_pointer_cast<ModuleList>(modules["convs1"]);
    auto convs2 = std::static_pointer_cast<ModuleList>(modules["convs2"]);
    auto activations = std::static_pointer_cast<ModuleList>(modules["activations"]);

    for (size_t i = 0; i < convs1->size(); ++i) {
        auto act1 =
            std::static_pointer_cast<MiniMaxH3AudioActivation1d>(
                (*activations)[2 * i]
            );

        auto act2 =
            std::static_pointer_cast<MiniMaxH3AudioActivation1d>(
                (*activations)[2 * i + 1]
            );

        auto conv1 =
            std::static_pointer_cast<Conv1d>(
                (*convs1)[i]
            );

        auto conv2 =
            std::static_pointer_cast<Conv1d>(
                (*convs2)[i]
            );

        auto residual = conv1->forward(scope, act1->forward(scope, x));
        residual = conv2->forward(scope, act2->forward(scope, residual));
        x = residual + x;
    }

    return x;
}
