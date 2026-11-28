#pragma once

#include "diffusers/models/autoencoders/vae/DiagonalGaussianDistribution.hpp"
#include "nn/Module.hpp"
#include <filesystem>
#include <string>
#include <vector>

// The MiniMax-H3 video VAE (autoencoder_kl_minimax_h3.py,
// AutoencoderKLMiniMaxH3): a causal 3-D CNN encoder (17 pixel frames ->
// 5 latent frames per clip) and a non-causal ViT decoder, with the
// VAE's public behavior on top of the two stacks:
//
//   * temporal chunking: encode runs clip_length-frame clips through
//     quant_conv(encoder(.)) and drops token_drop trailing latent
//     frames; decode decodes tokens_chunk_size-frame latent chunks
//     (widened by token_overlap for the cross-fade), cross-fades the
//     overlapping decoded chunks by frame_overlap, and cuts the
//     trailing pixel frames the pad-token repetition produced;
//   * spatial tiling (on by default in the release): the frame plane
//     is tiled, each tile runs through the stack alone, and the
//     overlaps are linearly blended back;
//   * the diagonal-gaussian posterior over the encoder moments.
//
// The data travels as channel-first 4-D volumes (C, T, H, W), batch 1:
// encode takes (in_channels, T, H, W) pixels and returns the
// DiagonalGaussianDistribution over the (2 * latent_channels, T_l,
// H_l, W_l) moments; decode takes (latent_channels, T_l, H_l, W_l)
// latents (denormalized, the pipeline applies latents_mean /
// latents_std) and returns (out_channels, T', H, W) pixels.
class AutoencoderKLMiniMaxH3 : public Module {
public:
    struct Config {
        static Config from_file(const std::filesystem::path& path);

        int64_t in_channels = 3;
        int64_t out_channels = 3;
        int64_t latent_channels = 24;

        std::vector<int64_t> block_out_channels = {128, 256, 256, 512, 512, 1024};
        int64_t layers_per_block = 2;
        std::vector<int64_t> spatial_downsample_factors = {2, 2, 2, 2, 1, 1};
        std::vector<int64_t> temporal_downsample_factors = {1, 2, 2, 1, 1, 1};
        int64_t norm_num_groups = 32;
        float norm_eps = 1e-6f;
        std::string spatial_padding_mode = "reflect";

        int64_t decoder_num_layers = 36;
        int64_t decoder_num_attention_heads = 32;
        int64_t decoder_attention_head_dim = 64;
        int64_t decoder_num_register_tokens = 4;
        int64_t decoder_ffn_mult = 4;
        float decoder_rope_theta = 100.0f;
        float decoder_rope_dim_ratio = 0.75f;
        float decoder_norm_eps = 1e-5f;

        int64_t clip_length = 17;
        int64_t token_drop = 3;

        // Config values (not state_dict entries) the pipeline applies
        // around encode / decode: encode normalizes (z - mean) / std,
        // decode denormalizes z * std + mean. The code defaults are
        // zeros / ones; the released checkpoint stores real values.
        std::vector<float> latents_mean;
        std::vector<float> latents_std;

        // Spatial tiling, on by default in the release.
        bool use_tiling = true;
        int64_t tile_sample_min_height = 256;
        int64_t tile_sample_min_width = 256;
        int64_t tile_sample_min_overlap_height = 64;
        int64_t tile_sample_min_overlap_width = 64;
    };

    explicit AutoencoderKLMiniMaxH3(const Config& config);

    // x: (in_channels, T, H, W). The moments are (2 * latent_channels,
    // T_l, H_l, W_l); a single frame goes through one clip unchopped,
    // otherwise the last frame is repeated to a multiple of
    // clip_length, the clips' latents are concatenated, and token_drop
    // trailing latent frames are dropped. The moments' channel axis is
    // dim 0 (batch folded, as in the 4-D convention).
    DiagonalGaussianDistribution encode(Scope& scope, Tensor x);

    // z: (latent_channels, T_l, H_l, W_l), denormalized. Returns
    // (out_channels, T', H * ratio, W * ratio).
    Tensor decode(Scope& scope, Tensor z);

    int64_t spatial_compression_ratio() const;
    int64_t temporal_compression_ratio() const;

    const Config& config() const {
        return config_;
    }

    // Derived temporal-chunking geometry.
    int64_t frame_pre_padding() const;
    int64_t tokens_chunk_size() const;
    int64_t token_overlap() const;
    int64_t frame_overlap() const;

    const std::vector<float>& latents_mean() const;
    const std::vector<float>& latents_std() const;

private:
    // _encode_clip / _decode_clip: one temporal clip, spatially tiled
    // when tiling is enabled.
    Tensor encode_clip(Scope scope, Tensor x);
    Tensor decode_clip(Scope scope, Tensor z);

    Config config_;
    int64_t spatial_ratio_;
    int64_t temporal_ratio_;
    int64_t frame_pre_padding_;
    int64_t tokens_chunk_size_;
    int64_t token_overlap_;
    int64_t frame_overlap_;
};
