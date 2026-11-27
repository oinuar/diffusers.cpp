#include "ggml/Context.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioCausalAttention.hpp"
#include "nn/Linear.hpp"
#include "nn/attention/FlashAttentionOp.hpp"
#include "nn/attention/ScaledDotProductAttention.hpp"
#include "nn/Parameter.hpp"
#include <limits>

MiniMaxH3AudioCausalAttention::MiniMaxH3AudioCausalAttention(
    int64_t in_dim,
    int64_t out_dim,
    int64_t num_heads
)
    : in_dim_(in_dim),
      out_dim_(out_dim),
      num_heads_(num_heads),
      head_dim_(in_dim / num_heads)
{
    modules["qkv"] =
        std::make_shared<Linear>(in_dim, 3 * in_dim, /* bias = */ false);

    // The per-head biases: `q_bias`, `zero_k_bias` (a persistent zero
    // buffer in the Python reference) and `v_bias`, folded into the
    // F.linear bias as torch.cat((q_bias, zero_k_bias, v_bias)).
    modules["q_bias"] =
        std::make_shared<Parameter>(
            Tensor::Shape({in_dim})
        );

    modules["v_bias"] =
        std::make_shared<Parameter>(
            Tensor::Shape({in_dim})
        );

    modules["zero_k_bias"] =
        std::make_shared<Parameter>(
            Tensor::Shape({in_dim})
        );

    // The projection runs on the pooled heads: out_dim -> out_dim.
    modules["proj"] =
        std::make_shared<Linear>(out_dim, out_dim);
}

Tensor MiniMaxH3AudioCausalAttention::forward(Scope scope, Tensor x) {
    auto qkv = std::static_pointer_cast<Linear>(modules["qkv"]);
    auto proj = std::static_pointer_cast<Linear>(modules["proj"]);

    const auto S = x.shape()[1];
    // F.linear with the cat'd per-head bias: the bias is added after
    // the projection (the fused QKV linear has no bias of its own).
    auto bias_cat = Tensor::cat(
        {
            std::static_pointer_cast<Parameter>(modules["q_bias"])->forward(scope),
            std::static_pointer_cast<Parameter>(modules["zero_k_bias"])->forward(scope),
            std::static_pointer_cast<Parameter>(modules["v_bias"])->forward(scope)
        },
        0
    );

    auto qkv_out = qkv->forward(scope, x) + bias_cat;

    // (B, S, 3 * H * D) -> three (B, S, H * D) -> three (B, S, H, D).
    // The narrowed chunks are materialized: ggml's flash-attention
    // kernels assume contiguous q / k / v.
    auto qkv_parts = qkv_out.chunk(3, 2);

    auto query =
        (qkv_parts[0] + 0.0f).unflatten(2, {num_heads_, head_dim_});
    auto key =
        (qkv_parts[1] + 0.0f).unflatten(2, {num_heads_, head_dim_});
    auto value =
        (qkv_parts[2] + 0.0f).unflatten(2, {num_heads_, head_dim_});

    // The causal mask, lower-triangular including the diagonal
    // (ggml_flash_attn_ext() requires the mask to be F16).
    const float neg_inf = -std::numeric_limits<float>::infinity();

    auto mask = scope.context().value<ggml_fp16_t>({1, 1, S, S},
        [S, neg_inf](std::mt19937&) {
            std::vector<ggml_fp16_t> data;
            data.reserve(S * S);

            for (int64_t i = 0; i < S; ++i)
                for (int64_t j = 0; j < S; ++j)
                    data.push_back(
                        ggml_fp32_to_fp16(j <= i ? 0.0f : neg_inf)
                    );

            return data;
        });

    ScaledDotProductAttention<FlashAttentionOp> attention;

    auto attn = attention(scope, query, key, value, mask);

    // The heads are mean-pooled away instead of being concatenated,
    // and the head dimension is adaptively average-pooled down to
    // out_dim.
    auto pooled = attn.mean(2, false).adaptive_avg_pool1d(out_dim_);

    return proj->forward(scope, pooled);
}
