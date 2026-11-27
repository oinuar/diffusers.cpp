#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioDownSample1d.hpp"

MiniMaxH3AudioDownSample1d::MiniMaxH3AudioDownSample1d(
    int64_t ratio,
    int64_t kernel_size
)
{
    modules["lowpass"] =
        std::make_shared<MiniMaxH3AudioLowPassFilter1d>(
            0.5f / (float)ratio,
            0.6f / (float)ratio,
            ratio,
            kernel_size
        );
}

Tensor MiniMaxH3AudioDownSample1d::forward(Scope scope, Tensor x) {
    return std::static_pointer_cast<MiniMaxH3AudioLowPassFilter1d>(
        modules["lowpass"])
        ->forward(scope, x);
}
