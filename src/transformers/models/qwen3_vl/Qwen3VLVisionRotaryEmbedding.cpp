#include "transformers/models/qwen3_vl/Qwen3VLVisionRotaryEmbedding.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionConfig.hpp"
#include "diffusers/models/attention/DtypeCast.hpp"
#include "ggml/Context.hpp"
#include <cmath>

Qwen3VLVisionRotaryEmbedding::Qwen3VLVisionRotaryEmbedding(const Qwen3VLVisionConfig& config)
    : head_dim_(config.hidden_size / config.num_heads),
      rope_theta_(config.rope_theta)
{
    if (head_dim_ < 4 || head_dim_ % 4 != 0)
        throw std::runtime_error(
            "Qwen3VLVisionRotaryEmbedding: head_dim must be a multiple of 4 >= 4");
}

std::pair<Tensor, Tensor> Qwen3VLVisionRotaryEmbedding::forward(Scope scope, Tensor x, Tensor position_ids) {
    // inv_freq length = (head_dim / 2) / 2 = head_dim / 4:
    // 1 / theta ** arange(0, head_dim / 2, 2) / (head_dim / 2).
    auto half = head_dim_ / 4;

    auto inv_freq = scope.context().create<float>({half}, [theta = rope_theta_, half](std::mt19937&) {
        std::vector<float> values(half);

        for (int64_t i = 0; i < half; ++i)
            values[i] = 1.0f / powf(theta, (float)i / (float)half);

        return values;
    });

    // (num_patches, 2) -> float32 -> (num_patches, 2, half)
    auto pos = to_dtype(scope, position_ids, GGML_TYPE_F32);
    auto freqs = pos.unsqueeze(-1) * inv_freq.unsqueeze(0).unsqueeze(0);

    // recomposition_frequencies: cat([freq_h, freq_w], -1) to
    // (num_patches, head_dim / 2), then cat with itself to cover
    // the whole head.
    auto freqs_h = freqs.narrow(1, 0, 1).squeeze(1);
    auto freqs_w = freqs.narrow(1, 1, 1).squeeze(1);

    auto cos_hw = Tensor::cat({cos(freqs_h), cos(freqs_w)}, -1);
    auto sin_hw = Tensor::cat({sin(freqs_h), sin(freqs_w)}, -1);

    auto cosines = Tensor::cat({cos_hw, cos_hw}, -1);
    auto sines = Tensor::cat({sin_hw, sin_hw}, -1);

    // The reference returns float32 (the consumer's
    // apply_rotary_pos_emb_vision casts q / k to float32 too).
    return {cosines, sines};
}
