#pragma once

#include "nn/Module.hpp"

struct Qwen3VLVisionConfig;

/**
 * The Qwen3-VL vision tower's patch merger
 * (transformers 5.24.1, Qwen3VLVisionPatchMerger):
 * LayerNorm -> fc1 (4 * hidden -> 4 * hidden) -> gelu (the
 * exact, erf GELU) -> fc2 (4 * hidden -> out_hidden_size).
 *
 * The input rows are the tower's patches in spatial-merge-block
 * order, so every spatial_merge_size ** 2 consecutive rows are
 * one merge block:
 *
 * - use_postshuffle_norm = false (the final merger): the LayerNorm
 *   runs per patch (hidden) before the (N, hidden) ->
 *   (N / 4, 4 * hidden) view.
 * - use_postshuffle_norm = true (the deepstack mergers): the view
 *   comes first and the LayerNorm runs over the 4 * hidden merged
 *   row.
 */
class Qwen3VLVisionPatchMerger : public Module {
public:
    Qwen3VLVisionPatchMerger(const Qwen3VLVisionConfig& config, bool use_postshuffle_norm);

    /**
     * x: (num_patches, hidden_size), num_patches a multiple of
     * spatial_merge_size ** 2; out: (num_patches /
     * spatial_merge_size ** 2, out_hidden_size).
     */
    Tensor forward(Scope scope, Tensor x);

private:
    bool use_postshuffle_norm_;
};
