#pragma once

#include "nn/Module.hpp"
#include <utility>
#include <vector>

/**
 * The Qwen3-VL text tower's multi-axis rotary embedding
 * (transformers 5.24.1, Qwen3VLTextRotaryEmbedding).
 *
 * position_ids is either (B, S) -- a text-only prompt, where all
 * three (t, h, w) axes equal the plain arange -- or (3, B, S), the
 * per-axis position grid. Any integer dtype is accepted; the
 * reference casts the positions to float32.
 *
 * inv_freq = 1 / theta ** arange(0, head_dim, 2) / head_dim is
 * fp32 (the reference's non-persistent buffer) and recomputed per
 * graph.
 *
 * The reference computes per-axis angles freqs (3, B, S, head_dim/2)
 * and recomposes them slot by slot: slot j % 3 == 1 takes the H axis
 * while j < 3 * mrope_section[1], slot j % 3 == 2 takes the W axis
 * while j < 3 * mrope_section[2], and the T axis takes the rest. The
 * recomposed (B, S, head_dim/2) angles are concatenated with
 * themselves so apply_rotary_pos_emb's rotate_half (chunk / cat)
 * covers the whole head. The result is cast to x's dtype.
 *
 * Returns (cos, sin), each (B, S, head_dim).
 */
class Qwen3VLTextRotaryEmbedding : public Module {
public:
    Qwen3VLTextRotaryEmbedding(
        int64_t head_dim,
        float rope_theta,
        std::vector<int64_t> mrope_section = {24, 20, 20});

    std::pair<Tensor, Tensor> forward(Scope scope, Tensor x, Tensor position_ids);

private:
    int64_t head_dim;
    float rope_theta;
    std::vector<int64_t> mrope_section;
};
