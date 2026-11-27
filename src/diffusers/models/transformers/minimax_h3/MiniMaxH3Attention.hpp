#pragma once

#include "nn/Module.hpp"
#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"
#include <utility>

// Full self-attention over one packed sequence
// (transformer_minimax_h3.py, MiniMaxH3Attention).
//
// There is no cross-attention anywhere in MiniMax-H3.
//
// The q/k projections carry `inner_dim = heads * dim_head`, which
// exceeds `hidden_size` in the released model (56 * 128 = 7168 >
// 5376). The q/k are normalized per head (RMSNorm over `dim_head`)
// before the 3-axis rotary embedding rotates the leading
// `2 * 3 * rope_freq_dim` head channels (the remaining channels pass
// through unchanged).
//
class MiniMaxH3Attention : public Module {
public:
    MiniMaxH3Attention(
        int64_t hidden_size,
        int64_t heads,
        int64_t dim_head,
        float qk_norm_eps = 1e-5f
    );

    // hidden_states: (batch, seq_len, hidden_size)
    // rotary_emb:    (cos, sin), each (batch, seq_len, 1, rotary_dim),
    //                or nullopt for no rotary (the token refiner).
    Tensor forward(Scope scope, Tensor hidden_states, std::optional<std::pair<Tensor, Tensor>> rotary_emb = std::nullopt);

private:
    int64_t heads_;
    int64_t dim_head_;
    int64_t inner_dim_;
};
