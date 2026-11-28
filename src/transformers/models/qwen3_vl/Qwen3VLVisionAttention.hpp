#pragma once

#include "nn/Module.hpp"
#include <array>
#include <utility>
#include <vector>

struct Qwen3VLVisionConfig;

/**
 * The Qwen3-VL vision tower's attention (transformers 5.24.1,
 * Qwen3VLVisionAttention): a fused qkv projection (with bias),
 * the 2-D axial rotary on q / k, non-causal self-attention,
 * then the output projection (with bias).
 *
 * The reference's "other implementations" (non-flash) branch
 * processes each frame separately: torch.split over the
 * cu_seqlens lengths, an eager attention per chunk, cat --
 * the block-diagonal (per-image) attention. The C++ mirrors
 * that math: one unmasked attention per cu_seqlens chunk, the
 * outputs concatenated.
 */
class Qwen3VLVisionAttention : public Module {
public:
    Qwen3VLVisionAttention(const Qwen3VLVisionConfig& config);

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

private:
    int64_t num_heads_;
    int64_t head_dim_;
};
