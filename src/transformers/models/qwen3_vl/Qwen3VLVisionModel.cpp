#include <algorithm>
#include <cmath>

#include "transformers/models/qwen3_vl/Qwen3VLVisionModel.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionAttention.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionBlock.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionConfig.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionPatchEmbed.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionPatchMerger.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionRotaryEmbedding.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionUtils.hpp"
#include "nn/Embedding.hpp"
#include "nn/ModuleList.hpp"
#include "ggml/Context.hpp"

Qwen3VLVisionModel::Qwen3VLVisionModel(const Qwen3VLVisionConfig& config)
    : spatial_merge_size_(config.spatial_merge_size),
      num_grid_per_side_(static_cast<int64_t>(std::round(std::sqrt((double)config.num_position_embeddings)))),
      deepstack_visual_indexes_(config.deepstack_visual_indexes)
{
    modules["patch_embed"] = std::make_shared<Qwen3VLVisionPatchEmbed>(config);

    modules["pos_embed"] = std::make_shared<Embedding>(config.num_position_embeddings, config.hidden_size);

    modules["rotary_pos_emb"] = std::make_shared<Qwen3VLVisionRotaryEmbedding>(config);

    auto blocks = std::make_shared<ModuleList>(config.depth);
    modules["blocks"] = blocks;

    for (int64_t i = 0; i < config.depth; ++i)
        (*blocks)[i] = std::make_shared<Qwen3VLVisionBlock>(config);

    modules["merger"] = std::make_shared<Qwen3VLVisionPatchMerger>(config, /* use_postshuffle_norm = */ false);

    auto deepstack_merger_list = std::make_shared<ModuleList>(config.deepstack_visual_indexes.size());
    modules["deepstack_merger_list"] = deepstack_merger_list;

    for (size_t i = 0; i < config.deepstack_visual_indexes.size(); ++i)
        (*deepstack_merger_list)[i] = std::make_shared<Qwen3VLVisionPatchMerger>(config, /* use_postshuffle_norm = */ true);
}

Qwen3VLVisionOutput Qwen3VLVisionModel::forward(
    Scope scope,
    Tensor pixel_values,
    const std::vector<std::array<int64_t, 3>>& grid_thw
) {
    auto num_patches = pixel_values.shape()[0];

    // The grid layout host code, bound into the graph.
    auto [interp_indices, interp_weights] = qwen3vl_vision::interpolation_indices_and_weights(
        grid_thw, num_grid_per_side_, spatial_merge_size_);

    auto vision_position_ids = qwen3vl_vision::position_ids(grid_thw, spatial_merge_size_);
    auto cu_seqlens = qwen3vl_vision::cu_seqlens(grid_thw);

    auto indices = scope.context().create<int32_t>({num_patches, 4}, [interp_indices](std::mt19937&) {
        return interp_indices;
    });
    auto weights = scope.context().create<float>({num_patches, 4}, [interp_weights](std::mt19937&) {
        return interp_weights;
    });
    auto position_ids = scope.context().create<int32_t>({num_patches, 2}, [vision_position_ids](std::mt19937&) {
        return vision_position_ids;
    });

    auto patch_embed = std::static_pointer_cast<Qwen3VLVisionPatchEmbed>(modules["patch_embed"]);
    auto pos_embed = std::static_pointer_cast<Embedding>(modules["pos_embed"]);
    auto rotary_pos_emb = std::static_pointer_cast<Qwen3VLVisionRotaryEmbedding>(modules["rotary_pos_emb"]);
    auto blocks = std::static_pointer_cast<ModuleList>(modules["blocks"]);
    auto merger = std::static_pointer_cast<Qwen3VLVisionPatchMerger>(modules["merger"]);
    auto deepstack_merger_list = std::static_pointer_cast<ModuleList>(modules["deepstack_merger_list"]);

    auto hidden_states = patch_embed->forward(scope, pixel_values);

    // pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
    auto pos_embeds = (pos_embed->forward(scope, indices) * weights.unsqueeze(-1)).sum(1);

    hidden_states = hidden_states + pos_embeds;

    auto position_embeddings = rotary_pos_emb->forward(scope, hidden_states, position_ids);

    Qwen3VLVisionOutput output;
    output.deepstack_features.reserve(deepstack_visual_indexes_.size());

    for (int64_t layer_num = 0; layer_num < blocks->size(); ++layer_num) {
        auto block = std::static_pointer_cast<Qwen3VLVisionBlock>((*blocks)[layer_num]);

        hidden_states = block->forward(scope, hidden_states, cu_seqlens, position_embeddings);

        auto it = std::find(deepstack_visual_indexes_.begin(), deepstack_visual_indexes_.end(), layer_num);

        if (it != deepstack_visual_indexes_.end()) {
            auto deepstack_merger = std::static_pointer_cast<Qwen3VLVisionPatchMerger>(
                (*deepstack_merger_list)[std::distance(deepstack_visual_indexes_.begin(), it)]
            );

            output.deepstack_features.push_back(deepstack_merger->forward(scope, hidden_states));
        }
    }

    output.hidden_states = hidden_states;
    output.pooler_output = merger->forward(scope, hidden_states);

    return output;
}
