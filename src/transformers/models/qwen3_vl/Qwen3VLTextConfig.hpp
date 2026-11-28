#pragma once

#include <optional>
#include <vector>

/**
 * The Qwen3-VL text encoder config (transformers 5.24.1,
 * Qwen3VLTextConfig), the fields the text tower uses.
 *
 * The released MiniMax-H3 text encoder: hidden 5120, 64 layers,
 * 64 attention / 8 KV heads (GQA), head_dim 128, vocab 151936,
 * rope_theta 5e6, mrope_section [24, 20, 20], rms_norm_eps 1e-6.
 */
struct Qwen3VLTextConfig {
    int64_t vocab_size = 151936;
    int64_t hidden_size = 4096;
    int64_t intermediate_size = 22016;

    int64_t num_hidden_layers = 32;
    int64_t num_attention_heads = 32;
    int64_t num_key_value_heads = 8;
    int64_t head_dim = 128;

    bool attention_bias = false;
    float rms_norm_eps = 1e-06f;
    float rope_theta = 5000000.0f;

    // The (t, h, w) frequency-slot counts of the text rotary
    // embedding's stride-3 recomposition (the reference's
    // "mrope_section", [24, 20, 20] in the release).
    std::vector<int64_t> mrope_section = {24, 20, 20};

    int64_t max_position_embeddings = 262144;

    std::optional<int64_t> pad_token_id = std::nullopt;
};
