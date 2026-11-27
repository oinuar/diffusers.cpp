#pragma once

#include "nn/Module.hpp"
#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"
#include <optional>
#include <utility>

// The MiniMax-H3 ViT decoder attention
// (autoencoder_kl_minimax_h3.py, MiniMaxH3VideoAttention).
//
// to_q / to_k / to_v linears (bias), non-affine Q/K RMSNorms engaged in
// fp32 regardless of the compute dtype, the optional 3-axis rope
// (rotating the first `rotary_dim` head channels), full unmasked
// self-attention, and the to_out.0 linear (the to_out.1 dropout is a
// no-op at inference).
//
class MiniMaxH3VideoAttention : public Module {
public:
    MiniMaxH3VideoAttention(int64_t dim, int64_t heads, int64_t dim_head, float eps = 1e-5f, bool bias = true);

    // hidden_states: (batch, seq, dim); rotary_emb: optional (cos, sin)
    // pair from MiniMaxH3VideoRotaryPosEmbed, each (batch, seq, 1, rotary_dim).
    Tensor forward(Scope scope, Tensor hidden_states, std::optional<std::pair<Tensor, Tensor>> rotary_emb = std::nullopt);

    // The compute dtype (the reference's get_parameter_dtype(self.attn.to_q)).
    ggml_type compute_dtype() const;

private:
    int64_t heads_;
    int64_t dim_head_;
    int64_t inner_dim_;
};
