#include "transformers/models/qwen3_vl/Qwen3VLVisionAttention.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionConfig.hpp"
#include "nn/Linear.hpp"
#include "nn/attention/FlashAttentionOp.hpp"
#include "nn/attention/ScaledDotProductAttention.hpp"
#include "ggml/Context.hpp"
#include <cmath>

Qwen3VLVisionAttention::Qwen3VLVisionAttention(const Qwen3VLVisionConfig& config)
    : num_heads_(config.num_heads),
      head_dim_(config.hidden_size / config.num_heads)
{
    modules["qkv"] = std::make_shared<Linear>(config.hidden_size, 3 * config.hidden_size);
    modules["proj"] = std::make_shared<Linear>(config.hidden_size, config.hidden_size);
}

Tensor Qwen3VLVisionAttention::forward(
    Scope scope,
    Tensor hidden_states,
    const std::vector<int32_t>& cu_seqlens,
    std::pair<Tensor, Tensor> position_embeddings
) {
    auto seq_length = hidden_states.shape()[0];
    auto hidden = hidden_states.shape()[1];

    auto qkv = std::static_pointer_cast<Linear>(modules["qkv"]);
    auto proj = std::static_pointer_cast<Linear>(modules["proj"]);

    // (N, 3 * H * D) -> three (N, H * D) -> three (N, H, D), the
    // reference's reshape(seq_length, 3, H, D).permute(1, 0, 2, 3)
    // .unbind(0). The narrowed chunks are materialized: ggml's
    // flash-attention kernels assume contiguous q / k / v.
    auto qkv_out = qkv->forward(scope, hidden_states);
    auto query = qkv_out.narrow(1, 0, hidden).contiguous().reshape({seq_length, num_heads_, head_dim_});
    auto key = qkv_out.narrow(1, hidden, hidden).contiguous().reshape({seq_length, num_heads_, head_dim_});
    auto value = qkv_out.narrow(1, 2 * hidden, hidden).contiguous().reshape({seq_length, num_heads_, head_dim_});

    // apply_rotary_pos_emb_vision: (q * cos) + (rotate_half(q) *
    // sin), rotate_half(x) = (-x2, x1); the reference casts to
    // float32 and back (a no-op in fp32). The (cos, sin) pair is
    // (N, head_dim) per token, (N, 1, head_dim) over the (N, H, D)
    // layout's heads.
    auto half = head_dim_ / 2;
    auto cos1 = position_embeddings.first.narrow(-1, 0, half).unsqueeze(1);
    auto cos2 = position_embeddings.first.narrow(-1, half, half).unsqueeze(1);
    auto sin1 = position_embeddings.second.narrow(-1, 0, half).unsqueeze(1);
    auto sin2 = position_embeddings.second.narrow(-1, half, half).unsqueeze(1);

    auto apply = [&](Tensor& states) {
        auto x1 = states.narrow(-1, 0, half);
        auto x2 = states.narrow(-1, half, half);

        states = Tensor::cat({
            x1 * cos1 - x2 * sin1,
            x2 * cos2 + x1 * sin2
        }, -1);
    };

    apply(query);
    apply(key);

    // The reference's non-flash branch: split over the cu_seqlens
    // lengths, an unmasked attention per chunk, cat -- the
    // block-diagonal (per-image) attention.
    ScaledDotProductAttention<FlashAttentionOp> attention;

    // head_dim ** -0.5 (the reference's Python float, fp32-rounded).
    float scaling = (float)std::pow((double)head_dim_, -0.5);

    std::vector<Tensor> outputs;
    outputs.reserve(cu_seqlens.size() - 1);

    for (size_t c = 1; c < cu_seqlens.size(); ++c) {
        auto start = cu_seqlens[c - 1];
        auto length = cu_seqlens[c] - cu_seqlens[c - 1];

        // (N, H, D) -> (length, H, D) -> (1, length, H, D), the
        // ScaledDotProductAttention [B, S, H, D] contract.
        auto q = query.narrow(0, start, length).unsqueeze(0);
        auto k = key.narrow(0, start, length).unsqueeze(0);
        auto v = value.narrow(0, start, length).unsqueeze(0);

        outputs.push_back(attention(scope, q, k, v, std::nullopt, scaling));
    }

    // The per-chunk (1, length, H, D) outputs concatenated over
    // the sequence: (1, N, H, D) -> (N, H * D).
    auto attn_output = Tensor::cat(outputs, 1).reshape({seq_length, hidden});

    return proj->forward(scope, attn_output);
}
