#pragma once

#include "nn/Module.hpp"
#include "nn/ParameterDtypes.hpp"
#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"
#include <array>
#include <utility>

// MiniMaxH3Transformer3DModel (transformer_minimax_h3.py).
//
// A transformer for joint video + audio generation over one packed
// 1-D sequence that holds the text condition, the conditioning
// image / video rows, the audio rows and the target video rows.
// Attention is full self-attention over that sequence; there is no
// cross-attention and no per-modality block weights. Modality-specific
// behaviour comes only from the two input patch projections, the
// per-row AdaLN modality tag, and the two output heads.
//
// The caller is responsible for building the packed layout:
// patchifying the video latents, ordering the rows, and producing the
// (t, h, w) position grid, the per-row modality tags and the per-row
// timestep indices. The sequence carries no padding.
//
// The batch axis is a pure replication axis: the structural arguments
// (timestep, timestep_indices, token_tags, position_ids and the three
// index tensors) describe one packed layout that every batch item
// shares, and each item is a single attention document.
//
// Mixed precision: the released checkpoint keeps proj_in,
// audio_proj_in, time_embedder, proj_out and audio_proj_out in
// float32 while everything else (including the AdaLN projections) is
// bfloat16. The `_keep_in_fp32_modules` list is expressed as a
// ParameterDtypes (substring patterns matched against the parameter
// paths, applied at construction); the defaults below are float32.
//
// The GGUF `from_pretrained` config loading (Config::from_file) is
// added with the conversion support (task 22).
//
class MiniMaxH3Transformer3DModel : public Module {
public:
    struct Config {
        int64_t num_attention_heads = 56;
        int64_t attention_head_dim = 128;
        int64_t hidden_size = 5376;
        int64_t num_layers = 50;
        int64_t num_refiner_layers = 2;
        int64_t ffn_dim = 14336;
        int64_t in_channels = 24;
        int64_t audio_in_channels = 32;
        // The (t, h, w) patch used to pack the video latents into
        // rows.
        std::array<int64_t, 3> patch_size = {1, 2, 2};
        int64_t text_dim = 5120;
        int64_t freq_dim = 256;
        int64_t time_embed_hidden_dim = 5376;
        int64_t time_embed_dim = 2688;
        int64_t rope_freq_dim = 16;
        float rope_theta = 10000.0f;
        float norm_eps = 1e-5f;
        float qk_norm_eps = 1e-5f;
        float final_norm_eps = 1e-5f;

        // in_channels * prod(patch_size): the feature count of every
        // video row.
        int64_t video_patch_dim() const {
            return in_channels * patch_size[0] * patch_size[1] * patch_size[2];
        }
    };

    explicit MiniMaxH3Transformer3DModel(const Config& config, const ParameterDtypes& dtypes = ParameterDtypes());

    // hidden_states:          (batch, num_video_tokens, video_patch_dim)
    // audio_hidden_states:    (batch, num_audio_tokens, audio_in_channels)
    // encoder_hidden_states:  (batch, num_text_tokens, text_dim)
    // timestep:               (num_timesteps,), the distinct timestep
    //                         values present in the packed sequence,
    //                         in [0, 1] and unscaled
    // timestep_indices:       (seq_len,), the index of every row's
    //                         timestep in `timestep`
    // token_tags:             (seq_len,), the modality of every row:
    //                         0 video, 1 text, 2 audio
    // position_ids:           (seq_len, 3), the (t, h, w) rotary
    //                         coordinates of every row
    // video_indices:          (num_video_tokens,), the positions of
    //                         the video rows in the packed sequence
    // audio_indices:          (num_audio_tokens,)
    // text_indices:           (num_text_tokens,)
    //
    // Returns (video_output, audio_output):
    // video_output: (batch, num_video_tokens, video_patch_dim)
    // audio_output: (batch, num_audio_tokens, audio_in_channels)
    // in the row order of video_indices / audio_indices.
    std::pair<Tensor, Tensor> forward(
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
    );

private:
    int64_t hidden_size_;
};
