#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioActivation1d.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioSnake1d.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioSnakeBeta.hpp"

namespace {

Tensor run_activation(Module& act, Scope scope, Tensor x) {
    auto snake1d = dynamic_cast<MiniMaxH3AudioSnake1d*>(&act);

    if (snake1d)
        return snake1d->forward(scope, x);

    auto snake_beta = dynamic_cast<MiniMaxH3AudioSnakeBeta*>(&act);

    if (snake_beta)
        return snake_beta->forward(scope, x);

    throw std::runtime_error(
        "MiniMaxH3AudioActivation1d: unknown activation module "
        "(expected a MiniMaxH3AudioSnake1d or a MiniMaxH3AudioSnakeBeta)");
}

}

MiniMaxH3AudioActivation1d::MiniMaxH3AudioActivation1d(
    int64_t channels,
    Activation activation,
    int64_t ratio,
    int64_t kernel_size
)
{
    switch (activation) {
        case Activation::Snake1d:
            modules["act"] = std::make_shared<MiniMaxH3AudioSnake1d>(channels);
            break;
        case Activation::SnakeBeta:
            modules["act"] = std::make_shared<MiniMaxH3AudioSnakeBeta>(channels);
            break;
    }

    modules["upsample"] =
        std::make_shared<MiniMaxH3AudioUpSample1d>(ratio, kernel_size);
    modules["downsample"] =
        std::make_shared<MiniMaxH3AudioDownSample1d>(ratio, kernel_size);
}

Tensor MiniMaxH3AudioActivation1d::forward(Scope scope, Tensor x) {
    x = std::static_pointer_cast<MiniMaxH3AudioUpSample1d>(
        modules["upsample"])
        ->forward(scope, x);

    x = run_activation(*modules["act"], scope, x);

    return std::static_pointer_cast<MiniMaxH3AudioDownSample1d>(
        modules["downsample"])
        ->forward(scope, x);
}
