#pragma once

#include "nn/Module.hpp"
#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"
#include <optional>
#include <utility>

// The MiniMax-H3 ViT decoder transformer block
// (autoencoder_kl_minimax_h3.py, MiniMaxH3VideoTransformerBlock).
//
// Pre-norm attention + pre-norm swiglu feed-forward, the pre-norms
// engaged in fp32 regardless of the compute dtype. scale1 / scale2 are
// plain bound Parameters (zero-initialized in the reference, the values
// come from the checkpoint / test).
//
class MiniMaxH3VideoTransformerBlock : public Module {
public:
    MiniMaxH3VideoTransformerBlock(
        int64_t dim,
        int64_t heads,
        int64_t dim_head,
        int64_t ffn_mult = 4,
        float eps = 1e-5f,
        bool bias = true
    );

    // hidden_states: (batch, seq, dim); rotary_emb: optional (cos, sin)
    // pair from MiniMaxH3VideoRotaryPosEmbed.
    Tensor forward(Scope scope, Tensor hidden_states, std::optional<std::pair<Tensor, Tensor>> rotary_emb = std::nullopt);

private:
    int64_t dim_;
};
