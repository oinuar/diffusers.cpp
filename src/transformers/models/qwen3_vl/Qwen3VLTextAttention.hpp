#pragma once

#include "nn/Module.hpp"
#include <utility>

struct Qwen3VLTextConfig;

/**
 * The Qwen3-VL text tower's attention (transformers 5.24.1,
 * Qwen3VLTextAttention): GQA, per-head q/k RMSNorm, and the mrope
 * application q * cos + rotate_half(q) * sin (the reference's
 * apply_rotary_pos_emb), where the (cos, sin) pair is (B, S,
 * head_dim) and shared across heads (unsqueeze_dim=1).
 */
template <class AttnOp>
class Qwen3VLTextAttention : public Module {
public:
    Qwen3VLTextAttention(const Qwen3VLTextConfig& config, int layer_idx);

    Tensor forward(Scope scope, Tensor hidden_states,
                   std::pair<Tensor, Tensor> position_embeddings,
                   std::optional<Tensor> attention_mask = std::nullopt);

private:
    int layer_idx;
    int head_dim;
    int num_key_value_groups;
    bool is_causal;
};

#include "transformers/models/qwen3_vl/Qwen3VLTextAttention.inl"
