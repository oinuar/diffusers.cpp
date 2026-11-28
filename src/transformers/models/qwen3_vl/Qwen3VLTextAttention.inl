#include "transformers/models/qwen3_vl/Qwen3VLTextAttention.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextConfig.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextRMSNorm.hpp"
#include "nn/Module.hpp"
#include "nn/Linear.hpp"
#include "ggml/Context.hpp"

template <class AttnOp>
Qwen3VLTextAttention<AttnOp>::Qwen3VLTextAttention(const Qwen3VLTextConfig& config, int layer_idx) {
    this->layer_idx = layer_idx;
    this->head_dim = config.head_dim;
    this->num_key_value_groups = config.num_attention_heads / config.num_key_value_heads;
    this->is_causal = true;

    modules["q_proj"] = std::make_shared<Linear>(config.hidden_size, config.num_attention_heads * this->head_dim, config.attention_bias);
    modules["k_proj"] = std::make_shared<Linear>(config.hidden_size, config.num_key_value_heads * this->head_dim, config.attention_bias);
    modules["v_proj"] = std::make_shared<Linear>(config.hidden_size, config.num_key_value_heads * this->head_dim, config.attention_bias);
    modules["o_proj"] = std::make_shared<Linear>(config.num_attention_heads * this->head_dim, config.hidden_size, config.attention_bias);

    // Qwen3-VL applies RMSNorm specifically on the head_dim
    modules["q_norm"] = std::make_shared<Qwen3VLTextRMSNorm>(this->head_dim, config.rms_norm_eps);
    modules["k_norm"] = std::make_shared<Qwen3VLTextRMSNorm>(this->head_dim, config.rms_norm_eps);
}


template <class AttnOp>
Tensor Qwen3VLTextAttention<AttnOp>::forward(
    Scope scope,
    Tensor hidden_states,
    std::pair<Tensor, Tensor> position_embeddings,
    std::optional<Tensor> attention_mask
) {
    auto batch_size = hidden_states.shape()[0];
    auto seq_len = hidden_states.shape()[1];

    auto q_proj = std::static_pointer_cast<Linear>(modules["q_proj"]);
    auto k_proj = std::static_pointer_cast<Linear>(modules["k_proj"]);
    auto v_proj = std::static_pointer_cast<Linear>(modules["v_proj"]);
    auto o_proj = std::static_pointer_cast<Linear>(modules["o_proj"]);
    auto q_norm = std::static_pointer_cast<Qwen3VLTextRMSNorm>(modules["q_norm"]);
    auto k_norm = std::static_pointer_cast<Qwen3VLTextRMSNorm>(modules["k_norm"]);

    Tensor::Shape hidden_shape({batch_size, seq_len, -1, head_dim});

    // 1. Projections and reshaping to [B, S, H, D]
    auto query_states = q_proj->forward(scope, hidden_states).reshape(hidden_shape);
    auto key_states = k_proj->forward(scope, hidden_states).reshape(hidden_shape);
    auto value_states = v_proj->forward(scope, hidden_states).reshape(hidden_shape);

    // 2. Apply Q/K normalization
    query_states = q_norm->forward(scope, query_states);
    key_states = k_norm->forward(scope, key_states);

    // 3. The mrope application: (q * cos) + (rotate_half(q) * sin),
    // (x1, x2) = q.chunk(2, -1), rotate_half(q) = (-x2, x1). The
    // (cos, sin) pair is (B, S, head_dim), (B, S, 1, head_dim) over
    // the AttnOp's [B, S, H, D] layout, so per head the pair
    // arithmetic is:
    //   out1 = x1 * cos1 - x2 * sin1
    //   out2 = x2 * cos2 + x1 * sin2
    // (a - b is bit-identical to the reference's a + (-b)).
    auto half = head_dim / 2;
    auto cos1 = position_embeddings.first.narrow(-1, 0, half).unsqueeze(2);
    auto cos2 = position_embeddings.first.narrow(-1, half, half).unsqueeze(2);
    auto sin1 = position_embeddings.second.narrow(-1, 0, half).unsqueeze(2);
    auto sin2 = position_embeddings.second.narrow(-1, half, half).unsqueeze(2);

    auto apply = [&](Tensor& states) {
        auto x1 = states.narrow(-1, 0, half);
        auto x2 = states.narrow(-1, half, half);

        states = Tensor::cat({
            x1 * cos1 - x2 * sin1,
            x2 * cos2 + x1 * sin2
        }, -1);
    };

    apply(query_states);
    apply(key_states);

    // 4. Attention calculation using operator
    AttnOp attn_op;
    auto attn_output = attn_op(scope, query_states, key_states, value_states, attention_mask, pow(head_dim, -0.5));

    // 5. Transpose back, reshape and output projection
    auto attn_output_reshaped = attn_output.reshape({batch_size, seq_len, -1});

    // Sink op: the planner may leave o_proj row-parallel (PARTIAL output).
    // The meta backend materializes the P -> R AllReduce only at a
    // subgraph boundary before a consumer, and a PARTIAL tensor can never
    // be read -- so the graph's output must be an op that consumes the
    // (bridged) result and is itself replicated.
    return o_proj->forward(scope, attn_output_reshaped).clone();
}
