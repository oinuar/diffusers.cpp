#include "diffusers/models/transformers/minimax_h3/MiniMaxH3TokenRefiner.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3TokenRefinerBlock.hpp"
#include "nn/ModuleList.hpp"
#include "nn/modules/normalization/RMSNorm.hpp"

MiniMaxH3TokenRefiner::MiniMaxH3TokenRefiner(
    int64_t hidden_size,
    int64_t num_attention_heads,
    int64_t attention_head_dim,
    int64_t ffn_dim,
    int64_t num_layers,
    float norm_eps,
    float qk_norm_eps,
    float final_norm_eps
)
{
    auto refiner_blocks = std::make_shared<ModuleList>(num_layers);

    for (auto i = 0; i < num_layers; ++i)
        (*refiner_blocks)[i] = std::make_shared<MiniMaxH3TokenRefinerBlock>(
            hidden_size,
            num_attention_heads,
            attention_head_dim,
            ffn_dim,
            norm_eps,
            qk_norm_eps
        );

    modules["refiner_blocks"] = std::move(refiner_blocks);

    modules["final_norm"] = std::make_shared<RMSNorm>(hidden_size, final_norm_eps, true);
}

Tensor MiniMaxH3TokenRefiner::forward(Scope scope, Tensor hidden_states) {
    auto refiner_blocks = std::static_pointer_cast<ModuleList>(modules["refiner_blocks"]);
    auto final_norm = std::static_pointer_cast<RMSNorm>(modules["final_norm"]);

    for (auto i = 0; i < refiner_blocks->size(); ++i)
        hidden_states = std::static_pointer_cast<MiniMaxH3TokenRefinerBlock>((*refiner_blocks)[i])->forward(scope, hidden_states);

    return final_norm->forward(scope, hidden_states);
}
