#include "transformers/models/qwen3_vl/Qwen3VLTextDecoderLayer.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextConfig.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextRMSNorm.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextMLP.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextAttention.hpp"
#include "nn/attention/ScaledDotProductAttention.hpp"
#include "nn/attention/FlashAttentionOp.hpp"
#include "nn/ModuleList.hpp"
#include "nn/Module.hpp"

Qwen3VLTextDecoderLayer::Qwen3VLTextDecoderLayer(const Qwen3VLTextConfig& config, int layer_idx) {
    modules["self_attn"] = std::make_shared<Qwen3VLTextAttention<ScaledDotProductAttention<FlashAttentionOp>>>(config, layer_idx);
    modules["mlp"] = std::make_shared<Qwen3VLTextMLP>(config);
    modules["input_layernorm"] = std::make_shared<Qwen3VLTextRMSNorm>(config.hidden_size, config.rms_norm_eps);
    modules["post_attention_layernorm"] = std::make_shared<Qwen3VLTextRMSNorm>(config.hidden_size, config.rms_norm_eps);
}

Tensor Qwen3VLTextDecoderLayer::forward(
    Scope scope,
    Tensor hidden_states,
    std::pair<Tensor, Tensor> position_embeddings,
    std::optional<Tensor> attention_mask
) {
    auto self_attn = std::static_pointer_cast<Qwen3VLTextAttention<ScaledDotProductAttention<FlashAttentionOp>>>(modules["self_attn"]);
    auto mlp = std::static_pointer_cast<Qwen3VLTextMLP>(modules["mlp"]);
    auto input_layernorm = std::static_pointer_cast<Qwen3VLTextRMSNorm>(modules["input_layernorm"]);
    auto post_attention_layernorm = std::static_pointer_cast<Qwen3VLTextRMSNorm>(modules["post_attention_layernorm"]);

    auto residual = hidden_states;
    hidden_states = input_layernorm->forward(scope, hidden_states);
    hidden_states = self_attn->forward(scope, hidden_states, position_embeddings, attention_mask);
    hidden_states = residual + hidden_states;

    residual = hidden_states;
    hidden_states = post_attention_layernorm->forward(scope, hidden_states);
    hidden_states = mlp->forward(scope, hidden_states);
    hidden_states = residual + hidden_states;

    return hidden_states;
}
