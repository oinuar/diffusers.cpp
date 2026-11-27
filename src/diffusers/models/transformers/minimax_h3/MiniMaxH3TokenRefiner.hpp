#pragma once

#include "nn/Module.hpp"
#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"

// The text stream refiner (transformer_minimax_h3.py,
// MiniMaxH3TokenRefiner): plain pre-norm blocks (no AdaLN, no
// rotary embedding) x num_layers, then a final RMSNorm.
//
class MiniMaxH3TokenRefiner : public Module {
public:
    MiniMaxH3TokenRefiner(
        int64_t hidden_size,
        int64_t num_attention_heads,
        int64_t attention_head_dim,
        int64_t ffn_dim,
        int64_t num_layers,
        float norm_eps,
        float qk_norm_eps,
        float final_norm_eps
    );

    Tensor forward(Scope scope, Tensor hidden_states);
};
