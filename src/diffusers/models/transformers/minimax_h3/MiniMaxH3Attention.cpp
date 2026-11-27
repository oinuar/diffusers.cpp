#include "diffusers/models/transformers/minimax_h3/MiniMaxH3Attention.hpp"
#include "nn/Linear.hpp"
#include "nn/ModuleList.hpp"
#include "nn/Dropout.hpp"
#include "nn/attention/ScaledDotProductAttention.hpp"
#include "nn/attention/FlashAttentionOp.hpp"
#include "nn/modules/normalization/RMSNorm.hpp"

MiniMaxH3Attention::MiniMaxH3Attention(
    int64_t hidden_size,
    int64_t heads,
    int64_t dim_head,
    float qk_norm_eps
)
    : heads_(heads), dim_head_(dim_head), inner_dim_(heads * dim_head)
{
    modules["to_q"] = std::make_shared<Linear>(hidden_size, inner_dim_, false);
    modules["to_k"] = std::make_shared<Linear>(hidden_size, inner_dim_, false);
    modules["to_v"] = std::make_shared<Linear>(hidden_size, inner_dim_, false);

    // Per-head RMSNorm with affine weights (nn.RMSNorm's default),
    // applied over `dim_head` after the heads are split.
    modules["norm_q"] = std::make_shared<RMSNorm>(dim_head, qk_norm_eps, true);
    modules["norm_k"] = std::make_shared<RMSNorm>(dim_head, qk_norm_eps, true);

    modules["to_out"] = std::shared_ptr<ModuleList>(new ModuleList({
        std::make_shared<Linear>(inner_dim_, hidden_size, false),
        std::make_shared<Dropout>(0.0)
    }));
}

Tensor MiniMaxH3Attention::forward(Scope scope, Tensor hidden_states, std::optional<std::pair<Tensor, Tensor>> rotary_emb) {
    auto to_q = std::static_pointer_cast<Linear>(modules["to_q"]);
    auto to_k = std::static_pointer_cast<Linear>(modules["to_k"]);
    auto to_v = std::static_pointer_cast<Linear>(modules["to_v"]);
    auto norm_q = std::static_pointer_cast<RMSNorm>(modules["norm_q"]);
    auto norm_k = std::static_pointer_cast<RMSNorm>(modules["norm_k"]);

    // Reshape by a fixed head_dim and let -1 absorb the head count.
    auto query = to_q->forward(scope, hidden_states).unflatten(-1, {heads_, -1});
    auto key = to_k->forward(scope, hidden_states).unflatten(-1, {heads_, -1});
    auto value = to_v->forward(scope, hidden_states).unflatten(-1, {heads_, -1});

    query = norm_q->forward(scope, query);
    key = norm_k->forward(scope, key);

    if (rotary_emb) {
        // The reference's `_apply_rotary_emb` reshapes the (S, rotary_dim)
        // cos / sin to (1, S, 1, rotary_dim) before broadcasting over the
        // (B, S, H, D) heads; the ggml broadcast aligns the trailing
        // dimensions, so the two singleton axes must be explicit.
        auto cos = rotary_emb->first.unsqueeze(0).unsqueeze(2);
        auto sin = rotary_emb->second.unsqueeze(0).unsqueeze(2);

        auto rotary_dim = cos.shape()[cos.shape().rank() - 1];
        auto rotary_sizes = std::vector<int64_t>{rotary_dim, dim_head_ - rotary_dim};

        auto query_parts = query.split_with_sizes(rotary_sizes, -1);
        auto key_parts = key.split_with_sizes(rotary_sizes, -1);

        // The reference's `query_rotary * cos + query_rotated * sin`
        // (query_rotated = cat(-q2, q1)) expanded per half: the cos /
        // sin are tiled [f, f], so the first half is q1 * c - q2 * s
        // and the second q2 * c + q1 * s (no explicit negation
        // needed).
        auto query_rot = query_parts[0].chunk(2, -1);
        auto key_rot = key_parts[0].chunk(2, -1);

        auto cos_parts = cos.chunk(2, -1);
        auto sin_parts = sin.chunk(2, -1);

        query = Tensor::cat(std::vector<Tensor>{
            query_rot[0] * cos_parts[0] - query_rot[1] * sin_parts[0],
            query_rot[1] * cos_parts[1] + query_rot[0] * sin_parts[1],
            query_parts[1]
        }, -1);

        key = Tensor::cat(std::vector<Tensor>{
            key_rot[0] * cos_parts[0] - key_rot[1] * sin_parts[0],
            key_rot[1] * cos_parts[1] + key_rot[0] * sin_parts[1],
            key_parts[1]
        }, -1);
    }

    // The model packs one request into a single attention document,
    // so it passes no mask; full self-attention over the whole
    // packed sequence.
    ScaledDotProductAttention<FlashAttentionOp> attention;

    hidden_states = attention(scope, query, key, value);

    hidden_states = hidden_states.flatten(2, 3);

    auto to_out = std::static_pointer_cast<ModuleList>(modules["to_out"]);

    hidden_states = std::static_pointer_cast<Linear>((*to_out)[0])->forward(scope, hidden_states);
    hidden_states = std::static_pointer_cast<Dropout>((*to_out)[1])->forward(scope, hidden_states);

    return hidden_states;
}
