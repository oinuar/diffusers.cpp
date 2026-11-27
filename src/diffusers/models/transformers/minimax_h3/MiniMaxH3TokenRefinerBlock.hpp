#pragma once

#include "nn/Module.hpp"
#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"
#include <utility>

// Plain pre-norm transformer block used to refine the projected
// text stream (transformer_minimax_h3.py,
// MiniMaxH3TokenRefinerBlock). No AdaLN and no rotary embedding.
//
class MiniMaxH3TokenRefinerBlock : public Module {
public:
    MiniMaxH3TokenRefinerBlock(
        int64_t hidden_size,
        int64_t num_attention_heads,
        int64_t attention_head_dim,
        int64_t ffn_dim,
        float norm_eps,
        float qk_norm_eps
    );

    Tensor forward(Scope scope, Tensor hidden_states);
};
