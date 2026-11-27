#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoRotaryPosEmbed.hpp"
#include "ggml/Context.hpp"
#include "ggml/Runtime.hpp"
#include <cmath>

MiniMaxH3VideoRotaryPosEmbed::MiniMaxH3VideoRotaryPosEmbed(int64_t dim, float theta, int64_t num_axes)
    : dim_(dim), theta_(theta), num_axes_(num_axes)
{
    if (dim % (2 * num_axes) != 0)
        throw std::runtime_error(
            "MiniMaxH3VideoRotaryPosEmbed: dim " + std::to_string(dim) +
            " must be divisible by 2 * num_axes " + std::to_string(2 * num_axes));
}

std::pair<Tensor, Tensor> MiniMaxH3VideoRotaryPosEmbed::forward(Scope scope, Tensor position_ids) {
    auto n_per_axis = dim_ / (2 * num_axes_);

    // inv_freq = 1 / theta ** arange(0, 1, 2 * num_axes / dim), fp32.
    auto inv_freq = scope.context().create<float>({n_per_axis}, [theta = theta_, n_per_axis, step = 2.0f * (float)num_axes_ / (float)dim_](std::mt19937&) {
        std::vector<float> values(n_per_axis);

        for (int64_t i = 0; i < n_per_axis; ++i)
            values[i] = 1.0f / powf(theta, step * (float)i);

        return values;
    });

    // angles = 2 * pi * position_ids[:, :, :, None] * inv_freq[None, None, None, :]
    auto angles = (position_ids * static_cast<float>(2.0 * M_PI)).unsqueeze(3) *
        inv_freq.unsqueeze(0).unsqueeze(0).unsqueeze(0);

    // flatten(2, 3).tile(2).unsqueeze(2)
    angles = angles.flatten(2, 3);
    angles = Tensor::cat({angles, angles}, -1);
    angles = angles.unsqueeze(2);

    return {cos(angles), sin(angles)};
}
