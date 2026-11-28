#pragma once

#include "nn/Module.hpp"
#include <utility>

struct Qwen3VLTextConfig;

/**
 * The Qwen3-VL text tower's decoder layer (transformers 5.24.1,
 * Qwen3VLTextDecoderLayer). Like the Qwen3 decoder layer, but the
 * rotary takes the shared (cos, sin) mrope pair instead of
 * position_ids.
 */
class Qwen3VLTextDecoderLayer : public Module {
public:
    Qwen3VLTextDecoderLayer(const Qwen3VLTextConfig& config, int layer_idx);

    Tensor forward(Scope scope, Tensor hidden_states,
                   std::pair<Tensor, Tensor> position_embeddings,
                   std::optional<Tensor> attention_mask = std::nullopt);
};
