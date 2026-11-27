#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoTransformerBlock.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoAttention.hpp"
#include "diffusers/models/attention/FeedForward.hpp"
#include "diffusers/models/attention/DtypeCast.hpp"
#include "nn/modules/normalization/RMSNorm.hpp"
#include "nn/Linear.hpp"
#include "nn/Parameter.hpp"
#include "ggml/Runtime.hpp"

MiniMaxH3VideoTransformerBlock::MiniMaxH3VideoTransformerBlock(
    int64_t dim,
    int64_t heads,
    int64_t dim_head,
    int64_t ffn_mult,
    float eps,
    bool bias
)
    : dim_(dim)
{
    modules["norm1"] = std::make_shared<RMSNorm>(dim, eps, true);
    modules["attn"] = std::make_shared<MiniMaxH3VideoAttention>(dim, heads, dim_head, eps, bias);
    modules["scale1"] = std::make_shared<Parameter>(Tensor::Shape({dim}));
    modules["norm2"] = std::make_shared<RMSNorm>(dim, eps, true);
    modules["ff"] = std::make_shared<FeedForward>(dim, std::nullopt, ffn_mult, std::nullopt, bias);
    modules["scale2"] = std::make_shared<Parameter>(Tensor::Shape({dim}));
}

Tensor MiniMaxH3VideoTransformerBlock::forward(Scope scope, Tensor hidden_states, std::optional<std::pair<Tensor, Tensor>> rotary_emb) {
    auto norm1 = std::static_pointer_cast<RMSNorm>(modules["norm1"]);
    auto attn = std::static_pointer_cast<MiniMaxH3VideoAttention>(modules["attn"]);
    auto scale1 = std::static_pointer_cast<Parameter>(modules["scale1"]);
    auto norm2 = std::static_pointer_cast<RMSNorm>(modules["norm2"]);
    auto ff = std::static_pointer_cast<FeedForward>(modules["ff"]);
    auto scale2 = std::static_pointer_cast<Parameter>(modules["scale2"]);

    auto compute_dtype = attn->compute_dtype();

    // The reference normalizes in float32 regardless of the compute
    // dtype.
    auto normed = to_dtype(scope, hidden_states, GGML_TYPE_F32);
    normed = norm1->forward(scope, normed);
    normed = to_dtype(scope, normed, compute_dtype);

    // The residual stream stays fp32 once the fp32-pinned proj_in has
    // run, so the product and the addition both stay fp32 in the
    // reference.
    auto prod = to_dtype(scope, attn->forward(scope, normed, rotary_emb), GGML_TYPE_F32) * scale1->forward(scope);
    hidden_states = to_dtype(scope, hidden_states, GGML_TYPE_F32) + prod;

    normed = to_dtype(scope, hidden_states, GGML_TYPE_F32);
    normed = norm2->forward(scope, normed);
    normed = to_dtype(scope, normed, compute_dtype);

    prod = to_dtype(scope, ff->forward(scope, normed), GGML_TYPE_F32) * scale2->forward(scope);
    hidden_states = to_dtype(scope, hidden_states, GGML_TYPE_F32) + prod;

    return hidden_states;
}
