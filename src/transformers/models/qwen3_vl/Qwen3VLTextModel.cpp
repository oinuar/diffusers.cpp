#include "transformers/models/qwen3_vl/Qwen3VLTextModel.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextCausalMask.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextConfig.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextDecoderLayer.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextRMSNorm.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextRotaryEmbedding.hpp"
#include "nn/ModuleList.hpp"
#include "nn/Embedding.hpp"
#include "ggml/Context.hpp"

Qwen3VLTextModel::Qwen3VLTextModel(const Qwen3VLTextConfig& config) {
    modules["embed_tokens"] = std::make_shared<Embedding>(config.vocab_size, config.hidden_size, config.pad_token_id);

    auto layers = std::make_shared<ModuleList>(config.num_hidden_layers);
    modules["layers"] = layers;

    for (int i = 0; i < layers->size(); ++i)
        (*layers)[i] = std::make_shared<Qwen3VLTextDecoderLayer>(config, i);

    modules["norm"] = std::make_shared<Qwen3VLTextRMSNorm>(config.hidden_size, config.rms_norm_eps);

    // The reference holds the rotary on the model and shares the
    // (cos, sin) pair across the layers.
    modules["rotary_emb"] = std::make_shared<Qwen3VLTextRotaryEmbedding>(
        config.head_dim, config.rope_theta, config.mrope_section);
}

Tensor Qwen3VLTextModel::embed_tokens(Scope scope, Tensor input_ids) {
    auto embed_tokens = std::static_pointer_cast<Embedding>(modules["embed_tokens"]);

    return embed_tokens->forward(scope, input_ids);
}

Tensor Qwen3VLTextModel::forward(
    Scope scope,
    std::optional<Tensor> input_ids,
    std::optional<Tensor> inputs_embeds,
    std::optional<Tensor> position_ids,
    std::optional<Tensor> attention_mask,
    std::optional<Tensor> visual_positions,
    const std::vector<Tensor>& deepstack_visual_embeds,
    std::map<size_t, Tensor>* extract_layer_hidden_states
) {
    if (!input_ids && !inputs_embeds)
        throw std::invalid_argument(
            "You must specify exactly one of input_ids or inputs_embeds");

    if (!inputs_embeds) {
        auto embed_tokens = std::static_pointer_cast<Embedding>(modules["embed_tokens"]);
        inputs_embeds = embed_tokens->forward(scope, input_ids.value());
    }

    auto hidden_states = *inputs_embeds;
    auto batch_size = hidden_states.shape()[0];
    auto seq_len = hidden_states.shape()[1];

    // The reference expands a None / (B, S) position_ids to a
    // (4, B, S) grid (text + t, h, w all equal) and a (4, B, S)
    // input to (3, B, S) for the rotary (position_ids[1:]) -- a
    // (3, B, S) input passes through as is. The (B, S) arange case
    // is equivalent to the rotary's own 3-axis expansion of the 2-D
    // grid, so it is kept 2-D here.
    Tensor rotary_position_ids;

    if (position_ids) {
        auto pos = *position_ids;

        if (pos.ndim() == 4)
            rotary_position_ids = pos.narrow(0, 1, 3);
        else
            rotary_position_ids = pos;
    } else {
        auto arange = scope.context().create<int32_t>({seq_len}, [seq_len](std::mt19937&) {
            std::vector<int32_t> ids(seq_len);

            for (int64_t i = 0; i < seq_len; ++i)
                ids[i] = static_cast<int32_t>(i);

            return ids;
        });

        rotary_position_ids = arange.unsqueeze(0).expand({batch_size, seq_len});
    }

    // The pipeline passes attention_mask = ones (no padding), so the
    // reference's create_causal_mask degenerates to the full-causal
    // mask; the optional 0/1 mask adds the padding term.
    auto mask = create_qwen3vl_text_causal_mask(scope, seq_len, attention_mask);

    auto rotary_emb = std::static_pointer_cast<Qwen3VLTextRotaryEmbedding>(modules["rotary_emb"]);
    auto position_embeddings = rotary_emb->forward(scope, hidden_states, rotary_position_ids);

    auto layers = std::static_pointer_cast<ModuleList>(modules["layers"]);

    if (extract_layer_hidden_states) {
        auto it = extract_layer_hidden_states->find(0);

        if (it != extract_layer_hidden_states->end())
            it->second = hidden_states.clone();
    }

    for (size_t i = 0; i < layers->size(); ++i) {
        auto layer = std::static_pointer_cast<Qwen3VLTextDecoderLayer>((*layers)[i]);

        hidden_states = layer->forward(scope, hidden_states, position_embeddings, mask);

        // The reference records each layer's output before the
        // deepstack injection (its hidden_states[i + 1]); index
        // layers->size() is the final norm's output.
        if (extract_layer_hidden_states && i + 1 < layers->size()) {
            auto it = extract_layer_hidden_states->find(i + 1);

            if (it != extract_layer_hidden_states->end())
                it->second = hidden_states.clone();
        }

        // The reference's _deepstack_process: hidden_states[visual_pos_masks]
        // += deepstack_visual_embeds[i], the mask's True rows in row-major
        // order -- the same selection index_copy makes on the flat (B*S, H)
        // layout.
        if (visual_positions && i < deepstack_visual_embeds.size()) {
            auto embed = deepstack_visual_embeds[i];
            auto flat = hidden_states.reshape({batch_size * seq_len, hidden_states.shape()[2]});

            auto selected = flat.index_select(0, *visual_positions);
            flat = flat.index_copy(0, *visual_positions, selected + embed);

            hidden_states = flat.reshape(hidden_states.shape());
        }
    }

    auto norm = std::static_pointer_cast<Qwen3VLTextRMSNorm>(modules["norm"]);

    hidden_states = norm->forward(scope, hidden_states);

    if (extract_layer_hidden_states) {
        auto it = extract_layer_hidden_states->find(layers->size());

        if (it != extract_layer_hidden_states->end())
            it->second = hidden_states.clone();
    }

    return hidden_states;
}
