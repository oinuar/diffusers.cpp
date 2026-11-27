#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioResidualUnit.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioSnake1d.hpp"
#include "nn/ModuleList.hpp"
#include "nn/modules/conv/Conv1d.hpp"

MiniMaxH3AudioResidualUnit::MiniMaxH3AudioResidualUnit(
    int64_t dim,
    int64_t dilation
)
{
    modules["block"] = std::shared_ptr<ModuleList>(
        new ModuleList({
            std::make_shared<MiniMaxH3AudioSnake1d>(dim),
            std::make_shared<Conv1d>(
                dim,
                dim,
                7, // kernel_size
                1, // stride
                (7 - 1) * dilation / 2, // padding
                dilation
            ),
            std::make_shared<MiniMaxH3AudioSnake1d>(dim),
            std::make_shared<Conv1d>(dim, dim, 1)
        })
    );
}

Tensor MiniMaxH3AudioResidualUnit::forward(Scope scope, Tensor x) {
    auto block = std::static_pointer_cast<ModuleList>(modules["block"]);

    auto residual = std::static_pointer_cast<MiniMaxH3AudioSnake1d>((*block)[0])
        ->forward(scope, x);
    residual = std::static_pointer_cast<Conv1d>((*block)[1])
        ->forward(scope, residual);
    residual = std::static_pointer_cast<MiniMaxH3AudioSnake1d>((*block)[2])
        ->forward(scope, residual);
    residual = std::static_pointer_cast<Conv1d>((*block)[3])
        ->forward(scope, residual);

    // Center-crop the shortcut when the block shrinks the time axis.
    const auto pad = (x.shape()[1] - residual.shape()[1]) / 2;

    if (pad > 0)
        x = x.narrow(1, pad, x.shape()[1] - 2 * pad);

    return x + residual;
}
