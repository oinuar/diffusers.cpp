#include "diffusers/models/transformers/minimax_h3/MiniMaxH3RotaryPosEmbed.hpp"
#include "diffusers/models/attention/DtypeCast.hpp"
#include "ggml/Context.hpp"
#include <cmath>

MiniMaxH3RotaryPosEmbed::MiniMaxH3RotaryPosEmbed(int64_t rope_freq_dim, float rope_theta)
    : rope_freq_dim_(rope_freq_dim), rope_theta_(rope_theta)
{
    if (rope_freq_dim < 1)
        throw std::runtime_error("MiniMaxH3RotaryPosEmbed: rope_freq_dim must be >= 1");
}

std::pair<Tensor, Tensor> MiniMaxH3RotaryPosEmbed::forward(Scope scope, Tensor position_ids) {
    // inv_freq = 1 / theta ** (arange(0, 2 * d, 2) / (2 * d)), fp32,
    // the non-persistent buffer the reference computes in __init__.
    auto inv_freq = scope.context().create<float>({rope_freq_dim_}, [theta = rope_theta_, d = rope_freq_dim_](std::mt19937&) {
        std::vector<float> values(d);

        for (int64_t i = 0; i < d; ++i)
            values[i] = 1.0f / powf(theta, (float)i / (float)d);

        return values;
    });

    // The reference casts the positions to float32 before the
    // multiply.
    auto position = to_dtype(scope, position_ids, GGML_TYPE_F32);

    // (seq_len, 3, rope_freq_dim)
    auto freqs = position.unsqueeze(-1) * inv_freq.unsqueeze(0).unsqueeze(0);
    // The reference unbinds the axis dimension (dropping it) and
    // concatenates the three (seq_len, rope_freq_dim) axis blocks
    // along the last dimension: the axis blocks are contiguous in
    // memory, so flatten(1, 2) is the same layout. Then the result
    // is concatenated with itself for the rotate_half (chunk / cat)
    // application.
    freqs = freqs.flatten(1, 2);
    freqs = Tensor::cat({freqs, freqs}, -1);

    return {cos(freqs), sin(freqs)};
}
