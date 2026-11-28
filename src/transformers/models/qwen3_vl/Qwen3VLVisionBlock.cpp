#include "transformers/models/qwen3_vl/Qwen3VLVisionBlock.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionAttention.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionConfig.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionMLP.hpp"
#include "nn/modules/normalization/LayerNorm.hpp"

Qwen3VLVisionBlock::Qwen3VLVisionBlock(const Qwen3VLVisionConfig& config) {
    modules["norm1"] = std::make_shared<LayerNorm>(config.hidden_size, 1e-06f);
    modules["norm2"] = std::make_shared<LayerNorm>(config.hidden_size, 1e-06f);
    modules["attn"] = std::make_shared<Qwen3VLVisionAttention>(config);
    modules["mlp"] = std::make_shared<Qwen3VLVisionMLP>(config);
}

Tensor Qwen3VLVisionBlock::forward(
    Scope scope,
    Tensor hidden_states,
    const std::vector<int32_t>& cu_seqlens,
    std::pair<Tensor, Tensor> position_embeddings
) {
    auto norm1 = std::static_pointer_cast<LayerNorm>(modules["norm1"]);
    auto norm2 = std::static_pointer_cast<LayerNorm>(modules["norm2"]);
    auto attn = std::static_pointer_cast<Qwen3VLVisionAttention>(modules["attn"]);
    auto mlp = std::static_pointer_cast<Qwen3VLVisionMLP>(modules["mlp"]);

    hidden_states = hidden_states + attn->forward(scope, norm1->forward(scope, hidden_states), cu_seqlens, position_embeddings);
    hidden_states = hidden_states + mlp->forward(scope, norm2->forward(scope, hidden_states));

    return hidden_states;
}
