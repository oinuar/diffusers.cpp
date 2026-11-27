#include "diffusers/models/transformers/minimax_h3/MiniMaxH3TokenRefinerBlock.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3Attention.hpp"
#include "diffusers/models/attention/FeedForward.hpp"
#include "nn/modules/normalization/RMSNorm.hpp"

MiniMaxH3TokenRefinerBlock::MiniMaxH3TokenRefinerBlock(
    int64_t hidden_size,
    int64_t num_attention_heads,
    int64_t attention_head_dim,
    int64_t ffn_dim,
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

    // The shared swiglu FeedForward (net.0 = SwiGLU, net.1 = Dropout,
    // net.2 = Linear), an explicit inner_dim and no bias.
    modules["ff"] = std::make_shared<FeedForward>(
        hidden_size,
        std::nullopt,
        4,
        ffn_dim,
        false
    );
}

Tensor MiniMaxH3TokenRefinerBlock::forward(Scope scope, Tensor hidden_states) {
    auto norm1 = std::static_pointer_cast<RMSNorm>(modules["norm1"]);
    auto attn = std::static_pointer_cast<MiniMaxH3Attention>(modules["attn"]);
    auto norm2 = std::static_pointer_cast<RMSNorm>(modules["norm2"]);
    auto ff = std::static_pointer_cast<FeedForward>(modules["ff"]);

    hidden_states = hidden_states + attn->forward(scope, norm1->forward(scope, hidden_states));
    hidden_states = hidden_states + ff->forward(scope, norm2->forward(scope, hidden_states));

    return hidden_states;
}
