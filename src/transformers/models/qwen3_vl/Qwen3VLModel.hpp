#pragma once

#include "nn/Module.hpp"
#include <array>
#include <map>
#include <optional>
#include <utility>
#include <vector>

struct Qwen3VLTextConfig;
struct Qwen3VLVisionConfig;

/**
 * The Qwen3-VL combining model (transformers 5.24.1,
 * Qwen3VLModel): the vision encoder + the text tower, the
 * multimodal mrope host code (get_rope_index), and the forward
 * the pipeline calls (text_encoder.model in the reference
 * block): embedding, the vision pass, the masked-scatter of
 * the image / video embeds, the deepstack aggregation, and the
 * text tower with the mrope position grid.
 *
 * The module tree mirrors the HF state-dict paths
 * (model.visual.*, model.language_model.*).
 */
class Qwen3VLModel : public Module {
public:
    Qwen3VLModel(const Qwen3VLTextConfig& text_config, const Qwen3VLVisionConfig& vision_config);

    /**
     * The reference's get_rope_index (pure host code, lines
     * 919-1010): the (3, B, S) mrope position grid and the
     * mrope_position_deltas.
     *
     * input_ids / mm_token_type_ids: (B, S) row-major (text 0,
     * image 1, video 2). The video grids are split per frame
     * first (the reference's repeat_interleave with t := 1);
     * the image / video grid entries are consumed in order, one
     * per vision run in the sequence. attention_mask: (B, S)
     * 0/1 row-major, empty for no padding.
     *
     * Returns (position_ids flat (3, B, S) row-major,
     * mrope_position_deltas (B,)).
     */
    static std::pair<std::vector<int64_t>, std::vector<int64_t>> get_rope_index(
        const std::vector<int32_t>& input_ids,
        const std::vector<int32_t>& mm_token_type_ids,
        int64_t batch_size,
        int64_t seq_len,
        const std::vector<std::array<int64_t, 3>>& image_grid_thw,
        const std::vector<std::array<int64_t, 3>>& video_grid_thw,
        int64_t spatial_merge_size,
        const std::vector<int32_t>& attention_mask = {}
    );

    /**
     * Mirrors the reference forward (lines 1139-1248) for the
     * text + image / video workflow: embedding, the vision
     * passes (when pixel_values / pixel_values_videos are
     * given), the masked-scatter of the vision embeds into the
     * token positions, the deepstack embed aggregation, and
     * the text tower.
     *
     * input_ids: (B, S) int32.
     *
     * attention_mask: (B, S) 0/1 (the pipeline passes ones).
     *
     * position_ids: (3, B, S) (the get_rope_index grid, the
     * fl2va / ref2va path) or (4, B, S) (text axis + mrope
     * grid); nullopt for the text-only prompt (the arange
     * expansion, the t2va path).
     *
     * pixel_values: (num_patches, C * T * P * P);
     * image_grid_thw the host (t, h, w) grids; image_positions
     * the flat (B * S) row-major positions of the image tokens
     * (the reference's input_ids == image_token_id rows), in
     * image order. Same triple for the video references.
     *
     * Returns the normalized hidden states (B, S, hidden);
     * extract_layer_hidden_states collects the per-layer
     * outputs like the text tower (the layer the pipeline
     * selects from).
     */
    Tensor forward(
        Scope scope,
        Tensor input_ids,
        Tensor attention_mask,
        std::optional<Tensor> position_ids = std::nullopt,
        std::optional<Tensor> pixel_values = std::nullopt,
        const std::vector<std::array<int64_t, 3>>& image_grid_thw = {},
        const std::vector<int32_t>& image_positions = {},
        std::optional<Tensor> pixel_values_videos = std::nullopt,
        const std::vector<std::array<int64_t, 3>>& video_grid_thw = {},
        const std::vector<int32_t>& video_positions = {},
        std::map<size_t, Tensor>* extract_layer_hidden_states = nullptr
    );

    int64_t spatial_merge_size() const;

private:
    int64_t spatial_merge_size_;
};
