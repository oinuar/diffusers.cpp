#include "diffusers/models/transformers/minimax_h3/MiniMaxH3Transformer3DModel.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3RotaryPosEmbed.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3AdaLayerNormModulation.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3TokenRefiner.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3TransformerBlock.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3AdaLayerNormOut.hpp"
#include "diffusers/models/attention/DtypeCast.hpp"
#include "diffusers/models/embeddings/Timesteps.hpp"
#include "diffusers/models/embeddings/TimestepEmbedding.hpp"
#include "nn/Linear.hpp"
#include "nn/ModuleList.hpp"

MiniMaxH3Transformer3DModel::MiniMaxH3Transformer3DModel(const Config& config, const ParameterDtypes& dtypes)
    : hidden_size_(config.hidden_size)
{
    auto video_patch_dim = config.video_patch_dim();

    // 1. Per-modality input projections.
    modules["proj_in"] = std::make_shared<Linear>(video_patch_dim, hidden_size_, true);
    modules["audio_proj_in"] = std::make_shared<Linear>(config.audio_in_channels, hidden_size_, true);
    modules["context_embedder"] = std::make_shared<Linear>(config.text_dim, hidden_size_, true);

    // 2. Timestep embedding, shared by every AdaLN projection.
    modules["time_proj"] =
        std::make_shared<Timesteps>(config.freq_dim, true, 0.0f);

    modules["time_embedder"] = std::make_shared<TimestepEmbedding<>>(
        config.freq_dim,
        config.time_embed_hidden_dim,
        config.time_embed_dim
    );

    // 3. Rotary embedding over the packed (t, h, w) grid.
    modules["rope"] = std::make_shared<MiniMaxH3RotaryPosEmbed>(config.rope_freq_dim, config.rope_theta);

    // 4. Text stream refiner.
    modules["token_refiner"] = std::make_shared<MiniMaxH3TokenRefiner>(
        hidden_size_,
        config.num_attention_heads,
        config.attention_head_dim,
        config.ffn_dim,
        config.num_refiner_layers,
        config.norm_eps,
        config.qk_norm_eps,
        config.final_norm_eps
    );

    // 5. The block stack.
    auto transformer_blocks = std::make_shared<ModuleList>(config.num_layers);

    for (auto i = 0; i < config.num_layers; ++i)
        (*transformer_blocks)[i] = std::make_shared<MiniMaxH3TransformerBlock>(
            hidden_size_,
            config.num_attention_heads,
            config.attention_head_dim,
            config.ffn_dim,
            config.time_embed_dim,
            config.norm_eps,
            config.qk_norm_eps
        );

    modules["transformer_blocks"] = std::move(transformer_blocks);

    // 6. Shared output norm and the two per-modality output heads.
    // Both heads run over every row of the packed sequence; the rows
    // of each modality are selected afterwards.
    modules["norm_out"] = std::make_shared<MiniMaxH3AdaLayerNormOut>(
        hidden_size_,
        config.time_embed_dim,
        config.final_norm_eps
    );
    modules["proj_out"] = std::make_shared<Linear>(hidden_size_, video_patch_dim, true);
    modules["audio_proj_out"] = std::make_shared<Linear>(hidden_size_, config.audio_in_channels, true);

    // The mixed-precision checkpoint layout (see ParameterDtypes).
    apply_parameter_dtypes(*this, dtypes);
}

std::pair<Tensor, Tensor> MiniMaxH3Transformer3DModel::forward(
    Scope scope,
    Tensor hidden_states,
    Tensor audio_hidden_states,
    Tensor encoder_hidden_states,
    Tensor timestep,
    Tensor timestep_indices,
    Tensor token_tags,
    Tensor position_ids,
    Tensor video_indices,
    Tensor audio_indices,
    Tensor text_indices
) {
    // The sequence length: the (t, h, w) grid has one row per
    // position of the packed sequence.
    auto sequence_length = position_ids.shape()[0];

    auto rope = std::static_pointer_cast<MiniMaxH3RotaryPosEmbed>(modules["rope"]);
    auto proj_in = std::static_pointer_cast<Linear>(modules["proj_in"]);
    auto audio_proj_in = std::static_pointer_cast<Linear>(modules["audio_proj_in"]);
    auto context_embedder = std::static_pointer_cast<Linear>(modules["context_embedder"]);
    auto token_refiner = std::static_pointer_cast<MiniMaxH3TokenRefiner>(modules["token_refiner"]);
    auto time_proj = std::static_pointer_cast<Timesteps>(modules["time_proj"]);
    auto time_embedder = std::static_pointer_cast<TimestepEmbedding<>>(modules["time_embedder"]);
    auto transformer_blocks = std::static_pointer_cast<ModuleList>(modules["transformer_blocks"]);
    auto norm_out = std::static_pointer_cast<MiniMaxH3AdaLayerNormOut>(modules["norm_out"]);
    auto proj_out = std::static_pointer_cast<Linear>(modules["proj_out"]);
    auto audio_proj_out = std::static_pointer_cast<Linear>(modules["audio_proj_out"]);

    // (seq_len, 3) -> (cos, sin) (seq_len, 2 * 3 * rope_freq_dim); the
    // attention reshapes them to (1, seq_len, 1, ...) when applying
    // them to the heads.
    auto [cos, sin] = rope->forward(scope, position_ids);

    auto rotary_emb = std::make_pair(cos, sin);

    // 1. Project each modality and scatter the rows into the packed
    // sequence buffer. The checkpoint is mixed-precision (the two
    // patch projections are float32 while context_embedder and the
    // block stack are bfloat16 in the release), so every input is
    // aligned with its projection's parameter dtype, mirroring the
    // reference's explicit casts. The text stream sets the dtype of
    // the packed sequence.
    auto video_embeds = proj_in->forward(scope, to_dtype(scope, hidden_states, proj_in->weight()->dtype()));
    auto audio_embeds = audio_proj_in->forward(scope, to_dtype(scope, audio_hidden_states, audio_proj_in->weight()->dtype()));
    auto text_embeds = context_embedder->forward(scope, to_dtype(scope, encoder_hidden_states, context_embedder->weight()->dtype()));
    text_embeds = token_refiner->forward(scope, text_embeds);

    auto packed = Tensor::zeros({1, sequence_length, hidden_size_});
    packed = packed.index_copy(1, text_indices, text_embeds);
    packed = packed.index_copy(1, video_indices, to_dtype(scope, video_embeds, packed.dtype()));
    packed = packed.index_copy(1, audio_indices, to_dtype(scope, audio_embeds, packed.dtype()));

    // 2. One timestep embedding per distinct noise level. `temb` is
    // shared by all AdaLN projections, which are bfloat16 in the
    // checkpoint while time_embedder is float32, so it stays at the
    // time embedder's precision: each AdaLN module applies its own
    // activation to it and casts to its projection's dtype after.
    auto temb = time_proj->forward(scope, timestep);

    auto linear_1 = std::static_pointer_cast<Linear>(time_embedder->children().at("linear_1"));

    temb = time_embedder->forward(scope, to_dtype(scope, temb, linear_1->weight()->dtype()));

    // 3. Row -> AdaLN table row. ggml has no integer arithmetic
    // ops, so the product + sum run in float (exact for the small
    // non-negative values) and are cast back to the integer type the
    // index ops take.
    auto adaln_indices = to_dtype(
        scope,
        to_dtype(scope, timestep_indices, GGML_TYPE_F32) * static_cast<float>(MINIMAX_H3_MODALITY_NUM)
            + to_dtype(scope, token_tags, GGML_TYPE_F32),
        GGML_TYPE_I32
    );

    for (auto i = 0; i < transformer_blocks->size(); ++i)
        packed = std::static_pointer_cast<MiniMaxH3TransformerBlock>((*transformer_blocks)[i])->forward(
            scope,
            packed,
            temb,
            adaln_indices,
            rotary_emb
        );

    // 4. Both heads run over every row, then the rows of each
    // modality are selected. The heads are pinned to float32 in the
    // checkpoint while the block stack runs at the compute dtype, so
    // the activation is aligned with their parameter dtype.
    packed = norm_out->forward(scope, packed, temb, timestep_indices);
    packed = to_dtype(scope, packed, proj_out->weight()->dtype());

    auto video_output = proj_out->forward(scope, packed).index_select(1, video_indices);
    auto audio_output = audio_proj_out->forward(scope, packed).index_select(1, audio_indices);

    return {video_output, audio_output};
}
