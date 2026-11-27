#pragma once

#include "nn/Module.hpp"
#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"
#include <utility>

// MiniMax-H3 block (transformer_minimax_h3.py,
// MiniMaxH3TransformerBlock): pre-norm self-attention and
// feed-forward, each modulated by AdaLN parameters selected per row
// of the packed sequence from the (timestep, modality) table.
//
class MiniMaxH3TransformerBlock : public Module {
public:
    MiniMaxH3TransformerBlock(
        int64_t hidden_size,
        int64_t num_attention_heads,
        int64_t attention_head_dim,
        int64_t ffn_dim,
        int64_t time_embed_dim,
        float norm_eps,
        float qk_norm_eps
    );

    // hidden_states:  (batch, seq_len, hidden_size)
    // temb:           (num_timesteps, time_embed_dim)
    // adaln_indices:  (seq_len,), the modulation-table row of every
    //                 row: timestep_indices * 3 + token_tags
    // rotary_emb:     (cos, sin), each (batch, seq_len, 1, rotary_dim)
    Tensor forward(
        Scope scope,
        Tensor hidden_states,
        Tensor temb,
        Tensor adaln_indices,
        std::pair<Tensor, Tensor> rotary_emb
    );
};
