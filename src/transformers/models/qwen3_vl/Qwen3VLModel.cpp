#include "transformers/models/qwen3_vl/Qwen3VLModel.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextConfig.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextModel.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionConfig.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionModel.hpp"
#include "ggml/Context.hpp"
#include <algorithm>
#include <iterator>
#include <map>

Qwen3VLModel::Qwen3VLModel(const Qwen3VLTextConfig& text_config, const Qwen3VLVisionConfig& vision_config)
    : spatial_merge_size_(vision_config.spatial_merge_size)
{
    modules["visual"] = std::make_shared<Qwen3VLVisionModel>(vision_config);
    modules["language_model"] = std::make_shared<Qwen3VLTextModel>(text_config);
}

int64_t Qwen3VLModel::spatial_merge_size() const {
    return spatial_merge_size_;
}

std::pair<std::vector<int64_t>, std::vector<int64_t>> Qwen3VLModel::get_rope_index(
    const std::vector<int32_t>& input_ids,
    const std::vector<int32_t>& mm_token_type_ids,
    int64_t batch_size,
    int64_t seq_len,
    const std::vector<std::array<int64_t, 3>>& image_grid_thw,
    const std::vector<std::array<int64_t, 3>>& video_grid_thw,
    int64_t spatial_merge_size,
    const std::vector<int32_t>& attention_mask
) {
    // The reference splits the video grids per frame first (the
    // timestamps separate the frames): repeat_interleave by t,
    // t := 1.
    std::vector<std::array<int64_t, 3>> video_grids;

    for (const auto& grid : video_grid_thw)
        for (int64_t frame = 0; frame < grid[0]; ++frame)
            video_grids.push_back({1, grid[1], grid[2]});

    std::vector<int64_t> position_ids(3 * batch_size * seq_len, 0);
    std::vector<int64_t> mrope_position_deltas;
    mrope_position_deltas.reserve(batch_size);

    size_t image_it = 0;
    size_t video_it = 0;

    for (int64_t batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
        // The kept (unmasked) token positions.
        std::vector<int64_t> kept;
        kept.reserve(seq_len);

        for (int64_t s = 0; s < seq_len; ++s)
            if (attention_mask.empty() || attention_mask[batch_idx * seq_len + s] != 0)
                kept.push_back(s);

        auto token_type = [&](int64_t s) {
            return mm_token_type_ids[batch_idx * seq_len + s];
        };

        // The (modality, start, end) runs, the reference's
        // itertools.groupby over the token types.
        int64_t current_pos = 0;
        std::vector<int64_t> llm_positions(3 * kept.size(), 0);

        size_t i = 0;

        while (i < kept.size()) {
            auto type = token_type(kept[i]);
            size_t j = i + 1;

            while (j < kept.size() && token_type(kept[j]) == type)
                ++j;

            if (type == 0) {
                // text: all three axes advance by 1.
                auto text_len = (int64_t)(j - i);

                for (int64_t k = 0; k < text_len; ++k) {
                    llm_positions[3 * (i + k) + 0] = current_pos + k;
                    llm_positions[3 * (i + k) + 1] = current_pos + k;
                    llm_positions[3 * (i + k) + 2] = current_pos + k;
                }

                current_pos += text_len;
            } else {
                // image / video: the get_vision_position_ids grid
                // (raster t / h / w, the h / w axes offset by the
                // start position, the t axis quantized by
                // time_interval = 1.0 and offset after).
                auto grid = type == 1 ? image_grid_thw[image_it++] : video_grids[video_it++];

                auto grid_h = grid[1] / spatial_merge_size;
                auto grid_w = grid[2] / spatial_merge_size;

                for (int64_t t = 0; t < grid[0]; ++t)
                    for (int64_t h = 0; h < grid_h; ++h)
                        for (int64_t w = 0; w < grid_w; ++w) {
                            auto idx = i + (t * grid_h + h) * grid_w + w;

                            llm_positions[3 * idx + 0] = t + current_pos;
                            llm_positions[3 * idx + 1] = h + current_pos;
                            llm_positions[3 * idx + 2] = w + current_pos;
                        }

                current_pos += std::max(grid[1], grid[2]) / spatial_merge_size;
            }

            i = j;
        }

        // Scatter the kept positions into (3, B, S) (the masked
        // columns stay zero, as the reference's masked assignment).
        for (size_t k = 0; k < kept.size(); ++k)
            for (int64_t axis = 0; axis < 3; ++axis)
                position_ids[axis * batch_size * seq_len + batch_idx * seq_len + kept[k]] =
                    llm_positions[3 * k + axis];

        auto max_pos = (int64_t)0;

        for (auto v : llm_positions)
            max_pos = std::max(max_pos, v);

        mrope_position_deltas.push_back(max_pos + 1 - (int64_t)kept.size());
    }

    return {std::move(position_ids), std::move(mrope_position_deltas)};
}

Tensor Qwen3VLModel::forward(
    Scope scope,
    Tensor input_ids,
    Tensor attention_mask,
    std::optional<Tensor> position_ids,
    std::optional<Tensor> pixel_values,
    const std::vector<std::array<int64_t, 3>>& image_grid_thw,
    const std::vector<int32_t>& image_positions,
    std::optional<Tensor> pixel_values_videos,
    const std::vector<std::array<int64_t, 3>>& video_grid_thw,
    const std::vector<int32_t>& video_positions,
    std::map<size_t, Tensor>* extract_layer_hidden_states
) {
    auto visual = std::static_pointer_cast<Qwen3VLVisionModel>(modules["visual"]);
    auto language_model = std::static_pointer_cast<Qwen3VLTextModel>(modules["language_model"]);

    auto batch_size = input_ids.shape()[0];
    auto seq_len = input_ids.shape()[1];

    auto inputs_embeds = language_model->embed_tokens(scope, input_ids);
    auto hidden_dim = inputs_embeds.shape()[2];

    bool has_image = pixel_values.has_value();
    bool has_video = pixel_values_videos.has_value();

    std::optional<Tensor> visual_positions;
    std::vector<Tensor> deepstack_visual_embeds;

    if (has_image || has_video) {
        std::optional<Tensor> image_embeds;
        std::optional<Tensor> video_embeds;
        std::vector<Tensor> image_deepstack;
        std::vector<Tensor> video_deepstack;

        if (has_image) {
            auto image_output = visual->forward(scope, pixel_values.value(), image_grid_thw);

            image_embeds = image_output.pooler_output;
            image_deepstack = image_output.deepstack_features;
        }

        if (has_video) {
            auto video_output = visual->forward(scope, pixel_values_videos.value(), video_grid_thw);

            video_embeds = video_output.pooler_output;
            video_deepstack = video_output.deepstack_features;
        }

        // The merged visual positions: the reference's
        // (image_mask | video_mask) in row-major flat order, the
        // sorted union of the two position lists.
        std::vector<int32_t> merged;
        merged.reserve(image_positions.size() + video_positions.size());

        std::merge(
            image_positions.begin(), image_positions.end(),
            video_positions.begin(), video_positions.end(),
            std::back_inserter(merged)
        );

        auto bind = [&](const std::vector<int32_t>& values) {
            return scope.context().create<int32_t>({(int64_t)values.size()}, [values](std::mt19937&) {
                return values;
            });
        };

        auto flat = inputs_embeds.reshape({batch_size * seq_len, hidden_dim});

        if (has_image)
            flat = flat.index_copy(0, bind(image_positions), image_embeds.value());

        if (has_video)
            flat = flat.index_copy(0, bind(video_positions), video_embeds.value());

        inputs_embeds = flat.reshape({batch_size, seq_len, hidden_dim});

        if (has_image && has_video) {
            // The reference's joint embeds: the visual positions
            // in row-major order, the image / video embeds at
            // their ranks.
            std::map<int32_t, int32_t> rank_of;

            for (size_t k = 0; k < merged.size(); ++k)
                rank_of[merged[k]] = (int32_t)k;

            std::vector<int32_t> image_ranks;
            std::vector<int32_t> video_ranks;
            image_ranks.reserve(image_positions.size());
            video_ranks.reserve(video_positions.size());

            for (auto pos : image_positions)
                image_ranks.push_back(rank_of[pos]);

            for (auto pos : video_positions)
                video_ranks.push_back(rank_of[pos]);

            deepstack_visual_embeds.reserve(image_deepstack.size());

            for (size_t k = 0; k < image_deepstack.size(); ++k) {
                auto embed_joint = Tensor::zeros({(int64_t)merged.size(), hidden_dim});

                embed_joint = embed_joint.index_copy(0, bind(image_ranks), image_deepstack[k]);
                embed_joint = embed_joint.index_copy(0, bind(video_ranks), video_deepstack[k]);

                deepstack_visual_embeds.push_back(embed_joint);
            }

            visual_positions = bind(merged);
        } else if (has_image) {
            deepstack_visual_embeds = std::move(image_deepstack);
            visual_positions = bind(image_positions);
        } else {
            deepstack_visual_embeds = std::move(video_deepstack);
            visual_positions = bind(video_positions);
        }
    }

    return language_model->forward(
        scope,
        std::nullopt,
        inputs_embeds,
        position_ids,
        attention_mask,
        visual_positions,
        deepstack_visual_embeds,
        extract_layer_hidden_states
    );
}
