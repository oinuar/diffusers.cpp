#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioEncoderBlock.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioResidualUnit.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioSnake1d.hpp"
#include "nn/ModuleList.hpp"
#include "nn/modules/conv/Conv1d.hpp"
#include <cmath>

MiniMaxH3AudioEncoderBlock::MiniMaxH3AudioEncoderBlock(
    int64_t dim,
    int64_t stride
)
{
    modules["block"] = std::shared_ptr<ModuleList>(
        new ModuleList({
            std::make_shared<MiniMaxH3AudioResidualUnit>(dim / 2, 1),
            std::make_shared<MiniMaxH3AudioResidualUnit>(dim / 2, 3),
            std::make_shared<MiniMaxH3AudioResidualUnit>(dim / 2, 9),
            std::make_shared<MiniMaxH3AudioSnake1d>(dim / 2),
            std::make_shared<Conv1d>(
                dim / 2,
                dim,
                2 * stride, // kernel_size
                stride,
                (stride + 1) / 2 // padding: ceil(stride / 2)
            )
        })
    );
}

Tensor MiniMaxH3AudioEncoderBlock::forward(Scope scope, Tensor x) {
    auto block = std::static_pointer_cast<ModuleList>(modules["block"]);

    auto out = std::static_pointer_cast<MiniMaxH3AudioResidualUnit>((*block)[0])
        ->forward(scope, x);
    out = std::static_pointer_cast<MiniMaxH3AudioResidualUnit>((*block)[1])
        ->forward(scope, out);
    out = std::static_pointer_cast<MiniMaxH3AudioResidualUnit>((*block)[2])
        ->forward(scope, out);
    out = std::static_pointer_cast<MiniMaxH3AudioSnake1d>((*block)[3])
        ->forward(scope, out);
    out = std::static_pointer_cast<Conv1d>((*block)[4])
        ->forward(scope, out);

    return out;
}
