#pragma once

#include "nn/Module.hpp"
#include <map>
#include <optional>
#include <vector>

struct Qwen3VLTextConfig;

/**
 * The Qwen3-VL text tower (transformers 5.24.1,
 * Qwen3VLTextModel).
 *
 * The module tree mirrors the HF state-dict paths
 * (model.language_model.*): embed_tokens, layers.N.{self_attn, mlp,
 * input_layernorm, post_attention_layernorm}, norm, and the shared
 * rotary_emb.
 */
class Qwen3VLTextModel : public Module {
public:
    Qwen3VLTextModel(const Qwen3VLTextConfig& config);

    /**
     * Runs the text tower.
     *
     * input_ids / inputs_embeds - exactly one of the two.
     *
     * position_ids - (B, S) (text-only prompt: all three t, h, w
     * axes equal the arange), (3, B, S) (the mrope grid), or
     * (4, B, S) (text axis + mrope grid; the first row is dropped
     * for the rotary, mirroring the reference's
     * position_ids[1:]).
     *
     * attention_mask - optional (B, S) 0/1 mask; the pipeline passes
     * ones (no padding), which yields the plain full-causal mask.
     *
     * visual_positions - the row-major flat sequence positions the
     * reference's visual_pos_masks (B, S) bool marks, e.g.
     * visual_pos_masks.nonzero().flatten(1). The deepstack
     * scatter-add (hidden_states[visual_pos_masks] += embed)
     * targets these positions; graph-wise it is an index_select /
     * index_copy (the runtime has no cumsum to derive them from the
     * mask tensor).
     *
     * deepstack_visual_embeds - the deepstack visual feature embeds,
     * one (V, hidden) tensor per deepstack index, injected after
     * layers 0, 1, ..., len - 1 (the reference's
     * _deepstack_process).
     *
     * Returns the normalized hidden states (B, S, hidden).
     */
    Tensor forward(Scope scope,
                   std::optional<Tensor> input_ids = std::nullopt,
                   std::optional<Tensor> inputs_embeds = std::nullopt,
                   std::optional<Tensor> position_ids = std::nullopt,
                   std::optional<Tensor> attention_mask = std::nullopt,
                   std::optional<Tensor> visual_positions = std::nullopt,
                   const std::vector<Tensor>& deepstack_visual_embeds = {},
                   std::map<size_t, Tensor>* extract_layer_hidden_states = nullptr);

    /**
     * The input-embedding lookup (embed_tokens), exposed for
     * the Qwen3VLModel's masked-scatter of the vision embeds
     * (the reference's self.get_input_embeddings()(input_ids)).
     */
    Tensor embed_tokens(Scope scope, Tensor input_ids);
};
