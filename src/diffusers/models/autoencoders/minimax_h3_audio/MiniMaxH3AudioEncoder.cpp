#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioEncoder.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioEncoderBlock.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioSnake1d.hpp"
#include "nn/ModuleList.hpp"
#include "nn/modules/conv/Conv1d.hpp"

MiniMaxH3AudioEncoder::MiniMaxH3AudioEncoder(
    int64_t d_model,
    const std::vector<int64_t>& strides,
    int64_t d_latent
)
{
    auto block = std::make_shared<ModuleList>(strides.size() + 3);

    size_t i = 0;

    (*block)[i++] = std::make_shared<Conv1d>(1, d_model, 7, 1, 3);

    for (auto stride : strides) {
        d_model *= 2;
        (*block)[i++] = std::make_shared<MiniMaxH3AudioEncoderBlock>(d_model, stride);
    }

    (*block)[i++] = std::make_shared<MiniMaxH3AudioSnake1d>(d_model);
    (*block)[i] = std::make_shared<Conv1d>(d_model, d_latent, 3, 1, 1);

    modules["block"] = block;
}

Tensor MiniMaxH3AudioEncoder::forward(Scope scope, Tensor x) {
    auto block = std::static_pointer_cast<ModuleList>(modules["block"]);

    for (size_t i = 0; i < block->size(); ++i) {
        auto& stage = *(*block)[i];

        if (auto conv = dynamic_cast<Conv1d*>(&stage))
            x = conv->forward(scope, x);
        else if (auto encoder_block = dynamic_cast<MiniMaxH3AudioEncoderBlock*>(&stage))
            x = encoder_block->forward(scope, x);
        else if (auto snake = dynamic_cast<MiniMaxH3AudioSnake1d*>(&stage))
            x = snake->forward(scope, x);
        else
            throw std::runtime_error("MiniMaxH3AudioEncoder: unexpected block type");
    }

    return x;
}
