#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoAttention.hpp"
#include "diffusers/models/attention/DtypeCast.hpp"
#include "nn/Linear.hpp"
#include "nn/ModuleList.hpp"
#include "nn/Dropout.hpp"
#include "nn/attention/ScaledDotProductAttention.hpp"
#include "nn/attention/FlashAttentionOp.hpp"
#include "nn/modules/normalization/RMSNorm.hpp"
#include "nn/Parameter.hpp"

MiniMaxH3VideoAttention::MiniMaxH3VideoAttention(int64_t dim, int64_t heads, int64_t dim_head, float eps, bool bias)
    : heads_(heads), dim_head_(dim_head), inner_dim_(heads * dim_head)
{
    modules["norm_q"] = std::make_shared<RMSNorm>(dim_head, eps, false);
    modules["norm_k"] = std::make_shared<RMSNorm>(dim_head, eps, false);
    modules["to_q"] = std::make_shared<Linear>(dim, inner_dim_, bias);
    modules["to_k"] = std::make_shared<Linear>(dim, inner_dim_, bias);
    modules["to_v"] = std::make_shared<Linear>(dim, inner_dim_, bias);

    modules["to_out"] = std::shared_ptr<ModuleList>(new ModuleList({
        std::make_shared<Linear>(inner_dim_, dim, bias),
        std::make_shared<Dropout>(0.0)
    }));
}

ggml_type MiniMaxH3VideoAttention::compute_dtype() const {
    return std::static_pointer_cast<Linear>(children().at("to_q"))->weight()->dtype();
}

Tensor MiniMaxH3VideoAttention::forward(Scope scope, Tensor hidden_states, std::optional<std::pair<Tensor, Tensor>> rotary_emb) {
    auto to_q = std::static_pointer_cast<Linear>(modules["to_q"]);
    auto to_k = std::static_pointer_cast<Linear>(modules["to_k"]);
    auto to_v = std::static_pointer_cast<Linear>(modules["to_v"]);
    auto norm_q = std::static_pointer_cast<RMSNorm>(modules["norm_q"]);
    auto norm_k = std::static_pointer_cast<RMSNorm>(modules["norm_k"]);

    auto query = to_q->forward(scope, hidden_states).unflatten(-1, {heads_, -1});
    auto key = to_k->forward(scope, hidden_states).unflatten(-1, {heads_, -1});
    auto value = to_v->forward(scope, hidden_states).unflatten(-1, {heads_, -1});

    // The reference normalizes Q/K in float32 regardless of the compute
    // dtype.
    auto dtype = compute_dtype();

    query = norm_q->forward(scope, to_dtype(scope, query, GGML_TYPE_F32));
    key = norm_k->forward(scope, to_dtype(scope, key, GGML_TYPE_F32));

    query = to_dtype(scope, query, dtype);
    key = to_dtype(scope, key, dtype);

    if (rotary_emb) {
        auto cos = to_dtype(scope, rotary_emb->first, dtype);
        auto sin = to_dtype(scope, rotary_emb->second, dtype);

        auto rotary_dim = cos.shape()[cos.shape().rank() - 1];

        auto rotary_sizes = std::vector<int64_t>{rotary_dim, dim_head_ - rotary_dim};

        auto query_parts = query.split_with_sizes(rotary_sizes, -1);
        auto key_parts = key.split_with_sizes(rotary_sizes, -1);

        // The reference's `query_rotary * cos + query_rotated * sin`
        // (query_rotated = cat(-q2, q1)) expanded per half: the cos /
        // sin are tiled [f, f], so the first half is q1 * c - q2 * s and
        // the second q2 * c + q1 * s (no explicit negation needed).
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

    ScaledDotProductAttention<FlashAttentionOp> attention;

    hidden_states = attention(scope, query, key, value);

    hidden_states = hidden_states.flatten(2, 3);

    auto to_out = std::static_pointer_cast<ModuleList>(modules["to_out"]);

    hidden_states = std::static_pointer_cast<Linear>((*to_out)[0])->forward(scope, hidden_states);
    hidden_states = std::static_pointer_cast<Dropout>((*to_out)[1])->forward(scope, hidden_states);

    return hidden_states;
}
