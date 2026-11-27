#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoViTDecoder3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoRotaryPosEmbed.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoTransformerBlock.hpp"
#include "diffusers/models/attention/DtypeCast.hpp"
#include "nn/Linear.hpp"
#include "nn/ModuleList.hpp"
#include "nn/Parameter.hpp"
#include "nn/modules/normalization/LayerNorm.hpp"
#include "ggml/Context.hpp"
#include "ggml/Runtime.hpp"
#include <cmath>

// Inverse of the reference's pack step:
//
//     x[s, f]  with  s = t * (H * W) + h * W + w,
//                  f = c * (pt * ps * ps) + i * (ps * ps) + j * ps + k
//     ->  out[c, t * pt + i, h * ps + j, w * ps + k] = x[s, f]
//
// GGML tensors are at most 4-D, so the seven logical axes are carried
// through reshape (view) + permute + contiguous steps: each step
// regroups the flat memory into four contiguous axis blocks, so no
// data moves except in the contiguous() copies.
//
// Flat order (fastest first): k, j, i, c, w, h, t -> k, w, j, h, i, t, c.
static Tensor unpatchify_video_tokens(Tensor x, int64_t C, int64_t T, int64_t H, int64_t W, int64_t pt, int64_t ps) {
    auto S = T * H * W;

    // [k] [j i c] [w h t] -> [k] [w h t] [j i c].
    x = x.reshape({S, C * pt * ps, ps}).permute({1, 0, 2}).contiguous();

    // [k w] [h] [t j] [i c] -> [k w] [t j] [h] [i c].
    x = x.reshape({C * pt, T * ps, H, W * ps}).permute({0, 2, 1, 3}).contiguous();

    // [k w] [t] [j h i] [c] -> [k w] [j h i] [t] [c].
    x = x.reshape({C, pt * H * ps, T, W * ps}).permute({0, 2, 1, 3}).contiguous();

    return x.reshape({C, T * pt, H * ps, W * ps});
}

MiniMaxH3VideoViTDecoder3d::MiniMaxH3VideoViTDecoder3d(
    int64_t in_channels,
    int64_t out_channels,
    int64_t patch_size,
    int64_t patch_size_t,
    int64_t num_layers,
    int64_t num_attention_heads,
    int64_t attention_head_dim,
    int64_t num_register_tokens,
    int64_t ffn_mult,
    float rope_theta,
    float rope_dim_ratio,
    float norm_eps
)
    :
    in_channels_(in_channels),
    out_channels_(out_channels),
    patch_size_(patch_size),
    patch_size_t_(patch_size_t),
    num_register_tokens_(num_register_tokens),
    dim_(num_attention_heads * attention_head_dim)
{
    modules["rope"] =
        std::make_shared<MiniMaxH3VideoRotaryPosEmbed>(
            static_cast<int64_t>(attention_head_dim * rope_dim_ratio),
            rope_theta
        );

    // Pinned to fp32 in the reference.
    modules["proj_in"] = std::make_shared<Linear>(in_channels, dim_, true);

    modules["register_tokens"] =
        std::make_shared<Parameter>(Tensor::Shape({1, num_register_tokens, dim_}));

    auto blocks = std::make_shared<ModuleList>(num_layers);

    for (int64_t i = 0; i < num_layers; ++i)
        (*blocks)[i] = std::make_shared<MiniMaxH3VideoTransformerBlock>(
            dim_,
            num_attention_heads,
            attention_head_dim,
            ffn_mult,
            norm_eps
        );

    modules["transformer_blocks"] = std::move(blocks);

    // Pinned to fp32 in the reference.
    modules["norm_out"] = std::make_shared<LayerNorm>(dim_, norm_eps, true, true);

    // Not pinned in the reference: the projection follows the compute
    // dtype.
    modules["proj_out"] = std::make_shared<Linear>(dim_, out_channels * patch_size_t * patch_size * patch_size, true);
}

Tensor MiniMaxH3VideoViTDecoder3d::forward(Scope scope, Tensor hidden_states) {
    auto T = hidden_states.shape()[1];
    auto H = hidden_states.shape()[2];
    auto W = hidden_states.shape()[3];

    auto S = T * H * W;
    auto S_suffix = S + num_register_tokens_ + 1;

    auto rope = std::static_pointer_cast<MiniMaxH3VideoRotaryPosEmbed>(modules["rope"]);
    auto proj_in = std::static_pointer_cast<Linear>(modules["proj_in"]);
    auto register_tokens = std::static_pointer_cast<Parameter>(modules["register_tokens"]);
    auto blocks = std::static_pointer_cast<ModuleList>(modules["transformer_blocks"]);
    auto norm_out = std::static_pointer_cast<LayerNorm>(modules["norm_out"]);
    auto proj_out = std::static_pointer_cast<Linear>(modules["proj_out"]);

    // (C, T, H, W) -> (1, S, C)
    auto tokens = hidden_states.permute({1, 2, 3, 0}).reshape({1, S, in_channels_});
    tokens = proj_in->forward(scope, tokens);

    // Prepend the register tokens and the zero CLS token.
    auto suffix = to_dtype(scope, register_tokens->forward(scope), tokens.dtype());
    auto cls = to_dtype(scope, Tensor::zeros({1, 1, dim_}), tokens.dtype());
    tokens = Tensor::cat(std::vector<Tensor>{tokens, suffix, cls}, 1);

    // The reference's normalized position grid (host code at graph
    // build time): 2 * (arange(0.5, size) / size) - 1 per axis, the
    // (t, h, w) mesh flattened t-major, zeros for the suffix tokens.
    auto position_ids = scope.context().create<float>({1, S_suffix, 3}, [S_suffix, T, H, W](std::mt19937&) {
        auto grid = [](int64_t size) {
            std::vector<float> values(size);

            for (int64_t i = 0; i < size; ++i)
                values[i] = 2.0f * ((0.5f + (float)i) / (float)size) - 1.0f;

            return values;
        };

        auto gt = grid(T);
        auto gh = grid(H);
        auto gw = grid(W);

        std::vector<float> values((size_t)S_suffix * 3, 0.0f);

        size_t s = 0;

        for (int64_t t = 0; t < T; ++t)
            for (int64_t h = 0; h < H; ++h)
                for (int64_t w = 0; w < W; ++w) {
                    values[s * 3 + 0] = gt[t];
                    values[s * 3 + 1] = gh[h];
                    values[s * 3 + 2] = gw[w];
                    ++s;
                }

        return values;
    });

    auto rotary_emb = rope->forward(scope, position_ids);
    for (size_t i = 0; i < blocks->size(); ++i)
        tokens =
            std::static_pointer_cast<MiniMaxH3VideoTransformerBlock>((*blocks)[i])
            ->forward(scope, tokens, rotary_emb);

    tokens = norm_out->forward(scope, tokens);
    tokens = to_dtype(scope, tokens, proj_out->weight()->dtype());
    tokens = proj_out->forward(scope, tokens);

    // Drop the register / CLS outputs.
    tokens = tokens.narrow(1, 0, S);

    return unpatchify_video_tokens(tokens.reshape({S, tokens.shape()[2]}), out_channels_, T, H, W, patch_size_t_, patch_size_);
}
