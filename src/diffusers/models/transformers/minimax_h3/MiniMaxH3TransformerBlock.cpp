#include "diffusers/models/transformers/minimax_h3/MiniMaxH3TransformerBlock.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3Attention.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3AdaLayerNormModulation.hpp"
#include "diffusers/models/attention/FeedForward.hpp"
#include "nn/modules/normalization/RMSNorm.hpp"

MiniMaxH3TransformerBlock::MiniMaxH3TransformerBlock(
    int64_t hidden_size,
    int64_t num_attention_heads,
    int64_t attention_head_dim,
    int64_t ffn_dim,
    int64_t time_embed_dim,
    float norm_eps,
    float qk_norm_eps
)
{
    modules["norm1"] = std::make_shared<RMSNorm>(hidden_size, norm_eps, true);

    modules["attn"] = std::make_shared<MiniMaxH3Attention>(
        hidden_size,
        num_attention_heads,
        attention_head_dim,
        qk_norm_eps
    );

    modules["norm2"] = std::make_shared<RMSNorm>(hidden_size, norm_eps, true);

    // The shared swiglu FeedForward, an explicit inner_dim, no bias.
    modules["ff"] = std::make_shared<FeedForward>(
        hidden_size,
        std::nullopt,
        4,
        ffn_dim,
        false
    );

    modules["adaln_proj"] = std::make_shared<MiniMaxH3AdaLayerNormModulation>(time_embed_dim, hidden_size);
}

Tensor MiniMaxH3TransformerBlock::forward(
    Scope scope,
    Tensor hidden_states,
    Tensor temb,
    Tensor adaln_indices,
    std::pair<Tensor, Tensor> rotary_emb
) {
    auto norm1 = std::static_pointer_cast<RMSNorm>(modules["norm1"]);
    auto attn = std::static_pointer_cast<MiniMaxH3Attention>(modules["attn"]);
    auto norm2 = std::static_pointer_cast<RMSNorm>(modules["norm2"]);
    auto ff = std::static_pointer_cast<FeedForward>(modules["ff"]);
    auto adaln_proj = std::static_pointer_cast<MiniMaxH3AdaLayerNormModulation>(modules["adaln_proj"]);

    auto [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp] = adaln_proj->forward(scope, temb);

    auto residual = hidden_states;
    auto norm_hidden_states = norm1->forward(scope, hidden_states);
    norm_hidden_states =
        norm_hidden_states * (1.0f + scale_msa.index_select(0, adaln_indices)) +
        shift_msa.index_select(0, adaln_indices);

    auto attn_output = attn->forward(scope, norm_hidden_states, rotary_emb);

    hidden_states = residual + gate_msa.index_select(0, adaln_indices) * attn_output;

    residual = hidden_states;
    norm_hidden_states = norm2->forward(scope, hidden_states);
    norm_hidden_states =
        norm_hidden_states * (1.0f + scale_mlp.index_select(0, adaln_indices)) +
        shift_mlp.index_select(0, adaln_indices);

    auto ff_output = ff->forward(scope, norm_hidden_states);

    hidden_states = residual + gate_mlp.index_select(0, adaln_indices) * ff_output;

    return hidden_states;
}
