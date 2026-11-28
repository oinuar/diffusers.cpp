#include "transformers/models/qwen3_vl/Qwen3VLTextRotaryEmbedding.hpp"
#include "diffusers/models/attention/DtypeCast.hpp"
#include "ggml/Context.hpp"
#include <cmath>

Qwen3VLTextRotaryEmbedding::Qwen3VLTextRotaryEmbedding(
    int64_t head_dim,
    float rope_theta,
    std::vector<int64_t> section
)
    : head_dim(head_dim),
      rope_theta(rope_theta),
      mrope_section(std::move(section))
{
    if (head_dim < 2 || head_dim % 2 != 0)
        throw std::runtime_error(
            "Qwen3VLTextRotaryEmbedding: head_dim must be an even number >= 2");

    if (mrope_section.size() != 3)
        throw std::runtime_error(
            "Qwen3VLTextRotaryEmbedding: mrope_section must have three (t, h, w) entries");
}

std::pair<Tensor, Tensor> Qwen3VLTextRotaryEmbedding::forward(Scope scope, Tensor x, Tensor position_ids) {
    auto half = head_dim / 2;

    // inv_freq = 1 / theta ** arange(0, head_dim, 2) / head_dim,
    // fp32, the reference's non-persistent buffer.
    auto inv_freq = scope.context().create<float>({half}, [theta = rope_theta, half](std::mt19937&) {
        std::vector<float> values(half);

        for (int64_t i = 0; i < half; ++i)
            values[i] = 1.0f / powf(theta, (float)i / (float)half);

        return values;
    });

    // The reference's recomposition starts from the T row and overwrites
    // the H slots 1, 4, 7, ... (while j < 3 * section[1]) with the H row
    // and the W slots 2, 5, 8, ... (while j < 3 * section[2]) with the W
    // row. The three 0/1 masks cover every slot exactly once, so the
    // masked sum selects the right row per slot, elementwise exactly.
    auto mask_h = scope.context().create<float>({half}, [section = mrope_section, half](std::mt19937&) {
        std::vector<float> values(half, 0.0f);

        for (int64_t j = 0; j < half; ++j)
            if (j % 3 == 1 && j < 3 * section[1])
                values[j] = 1.0f;

        return values;
    });

    auto mask_w = scope.context().create<float>({half}, [section = mrope_section, half](std::mt19937&) {
        std::vector<float> values(half, 0.0f);

        for (int64_t j = 0; j < half; ++j)
            if (j % 3 == 2 && j < 3 * section[2])
                values[j] = 1.0f;

        return values;
    });

    auto mask_t = 1 - mask_h - mask_w;
    // The reference casts the positions to float32 and expands a
    // 2-D (B, S) grid to three equal axes (expand(3, -1, -1)).
    auto pos = to_dtype(scope, position_ids, GGML_TYPE_F32);

    if (pos.ndim() == 2)
        pos = pos.unsqueeze(0).expand({3, pos.shape()[0], pos.shape()[1]});

    // (3, B, S, half)
    auto freqs = pos.unsqueeze(-1) * inv_freq.unsqueeze(0).unsqueeze(0).unsqueeze(0);

    auto angles = freqs[0] * mask_t.unsqueeze(0).unsqueeze(0)
        + freqs[1] * mask_h.unsqueeze(0).unsqueeze(0)
        + freqs[2] * mask_w.unsqueeze(0).unsqueeze(0);

    // The reference concatenates the (B, S, half) angles with
    // themselves for the rotate_half application, then casts to
    // x's dtype.
    auto cosines = Tensor::cat({cos(angles), cos(angles)}, -1);
    auto sines = Tensor::cat({sin(angles), sin(angles)}, -1);

    return {
        to_dtype(scope, cosines, x.dtype()),
        to_dtype(scope, sines, x.dtype())
    };
}
