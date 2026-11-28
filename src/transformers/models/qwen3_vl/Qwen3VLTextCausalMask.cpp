#include "transformers/models/qwen3_vl/Qwen3VLTextCausalMask.hpp"
#include "ggml/Context.hpp"
#include <limits>

Tensor create_qwen3vl_text_causal_mask(
    Scope scope,
    int64_t seq_len,
    std::optional<Tensor> attention_mask
) {
    const float neg_inf = -std::numeric_limits<float>::infinity();

    // ggml_flash_attn_ext() requires the attention mask to be F16, so
    // the causal mask is created directly in F16 (casting is not
    // supported on the Meta backend).
    auto mask = scope.context().value<ggml_fp16_t>({1, 1, seq_len, seq_len},
        [=](std::mt19937&) {
            std::vector<ggml_fp16_t> values;
            values.reserve(seq_len * seq_len);

            for (int64_t i = 0; i < seq_len; ++i)
                for (int64_t j = 0; j < seq_len; ++j)
                    values.push_back(ggml_fp32_to_fp16(j <= i ? 0.0f : neg_inf));

            return values;
        }
    );

    if (attention_mask) {
        auto expanded_mask = attention_mask.value()
            .unsqueeze(1)
            .unsqueeze(1);

        // 1 -> 0
        // 0 -> large negative value.
        //
        // Do NOT use -inf here:
        // (1 - 1) * -inf == 0 * -inf == NaN
        expanded_mask = (1.0f - expanded_mask) * -1e9f;

        expanded_mask = expanded_mask.expand({
            attention_mask.value().shape()[0],
            1,
            seq_len,
            seq_len
        });

        mask = mask + expanded_mask;
    }

    return mask;
}
