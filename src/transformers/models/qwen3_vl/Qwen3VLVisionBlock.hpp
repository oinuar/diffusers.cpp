#pragma once

#include "nn/Module.hpp"
#include <utility>
#include <vector>

struct Qwen3VLVisionConfig;

/**
 * The Qwen3-VL vision tower's transformer block
 * (transformers 5.24.1, Qwen3VLVisionBlock): pre-norm
 * LayerNorm (eps 1e-6) -> attention, pre-norm LayerNorm -> MLP,
 * residual around each.
 */
class Qwen3VLVisionBlock : public Module {
public:
    Qwen3VLVisionBlock(const Qwen3VLVisionConfig& config);

    /**
     * hidden_states: (num_patches, hidden_size).
     *
     * cu_seqlens: the (num_chunks + 1,) int32 cumulative
     * boundaries (get_vision_cu_seqlens), host-computed.
     *
     * position_embeddings: the (cos, sin) pair, each
     * (num_patches, head_dim).
     */
    Tensor forward(
        Scope scope,
        Tensor hidden_states,
        const std::vector<int32_t>& cu_seqlens,
        std::pair<Tensor, Tensor> position_embeddings
    );
};
