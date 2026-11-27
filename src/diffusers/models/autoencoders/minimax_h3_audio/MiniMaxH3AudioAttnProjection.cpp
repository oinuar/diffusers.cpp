#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioAttnProjection.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioCausalAttention.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioGeGluMlp.hpp"
#include "nn/Linear.hpp"
#include "nn/modules/normalization/LayerNorm.hpp"

MiniMaxH3AudioAttnProjection::MiniMaxH3AudioAttnProjection(
    int64_t in_dim,
    int64_t out_dim,
    int64_t num_heads,
    int64_t mlp_ratio
)
{
    modules["norm1"] = std::make_shared<LayerNorm>(in_dim);
    modules["attn"] =
        std::make_shared<MiniMaxH3AudioCausalAttention>(in_dim, out_dim, num_heads);
    modules["proj"] = std::make_shared<Linear>(in_dim, out_dim);
    modules["norm3"] = std::make_shared<LayerNorm>(in_dim);
    modules["norm2"] = std::make_shared<LayerNorm>(out_dim);
    modules["mlp"] =
        std::make_shared<MiniMaxH3AudioGeGluMlp>(out_dim, out_dim * mlp_ratio);
}

Tensor MiniMaxH3AudioAttnProjection::forward(Scope scope, Tensor x) {
    auto norm1 = std::static_pointer_cast<LayerNorm>(modules["norm1"]);
    auto attn = std::static_pointer_cast<MiniMaxH3AudioCausalAttention>(modules["attn"]);
    auto proj = std::static_pointer_cast<Linear>(modules["proj"]);
    auto norm3 = std::static_pointer_cast<LayerNorm>(modules["norm3"]);
    auto norm2 = std::static_pointer_cast<LayerNorm>(modules["norm2"]);
    auto mlp = std::static_pointer_cast<MiniMaxH3AudioGeGluMlp>(modules["mlp"]);

    x = proj->forward(scope, norm3->forward(scope, x)) +
        attn->forward(scope, norm1->forward(scope, x));

    x = x + mlp->forward(scope, norm2->forward(scope, x));

    return x;
}
