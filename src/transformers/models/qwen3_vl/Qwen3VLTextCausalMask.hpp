#pragma once

#include "ggml/Scope.hpp"
#include "ggml/Tensor.hpp"
#include <optional>

/**
 * The reference's create_causal_mask for the pipeline's no-padding
 * case (attention_mask = ones, no cache, no sliding window): a
 * full-causal F16 additive mask (1, 1, seq_len, seq_len) -- 0 where
 * allowed, -inf where masked -- with an optional (B, S) 0/1 padding
 * term (1 - mask) * -1e9 (the reference uses -inf, the 1e9 keeps
 * the F16 mask finite and the softmax difference is negligible).
 */
Tensor create_qwen3vl_text_causal_mask(
    Scope scope,
    int64_t seq_len,
    std::optional<Tensor> attention_mask = std::nullopt);
