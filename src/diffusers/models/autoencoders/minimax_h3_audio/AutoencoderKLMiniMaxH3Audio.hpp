#pragma once

#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioDiagonalGaussianDistribution.hpp"
#include "nn/Module.hpp"
#include <filesystem>
#include <string>
#include <vector>

// The MiniMax-H3 audio autoencoder (autoencoder_kl_minimax_h3_audio.py,
// AutoencoderKLMiniMaxH3Audio): a DAC-lineage convolutional encoder
// (downsampling by prod(encoder_rates) = 800, i.e. 40 latents/s at
// 32 kHz), a causal-attention projection (pre_block) that rewires the
// 2048-wide encoder trunk to the 32-channel latent width, the
// mean_proj / logs_proj posterior heads, and a BigVGAN decoder
// (dec_in_proj + MiniMaxH3AudioBigVGANDecoder, upsampling by
// prod(decoder_rates) = 800).
//
// The data travels as channel-first 2-D waveforms (C, L) with C = 1
// per mono channel; the pipeline passes the two stereo channels as a
// 2-batch (a (2, L) waveform, a (2, latent_channels, N) latent).
// encode() takes (batch, samples) and returns the posterior over
// (batch, latent_channels, samples / 800).
class AutoencoderKLMiniMaxH3Audio : public Module {
public:
    struct Config {
        static Config from_file(const std::filesystem::path& path);

        int64_t encoder_dim = 64;
        std::vector<int64_t> encoder_rates = {2, 4, 4, 5, 5};
        int64_t latent_dim = 2048;
        int64_t latent_channels = 32;
        int64_t num_attention_heads = 8;

        // The BigVGAN decoder (task 11).
        int64_t decoder_dim = 1024;
        std::vector<int64_t> decoder_rates = {5, 5, 2, 2, 2, 2, 2};
        std::vector<int64_t> decoder_kernel_sizes = {9, 9, 4, 4, 4, 4, 4};
        std::vector<int64_t> resblock_kernel_sizes = {3, 7, 11};
        std::vector<std::vector<int64_t>> resblock_dilation_sizes = {
            {1, 3, 5},
            {1, 3, 5},
            {1, 3, 5}
        };

        int64_t sampling_rate = 32000;

        // Config values (not state_dict entries) the pipeline applies
        // around encode / decode: encode normalizes (z - mean) / std,
        // decode denormalizes z * std + mean. The code defaults are
        // empty (zeros / ones); the released checkpoint stores real
        // values.
        std::vector<float> latents_mean;
        std::vector<float> latents_std;
    };

    explicit AutoencoderKLMiniMaxH3Audio(const Config& config);

    // x: (batch, samples), the mono waveform (1, L) or the stereo
    // 2-batch (2, L). The waveform is right-padded to a multiple of
    // the hop length (800 samples) first. Returns the posterior over
    // (batch, latent_channels, samples / 800); the MiniMax-H3
    // pipeline always consumes the posterior mean (mode()).
    MiniMaxH3AudioDiagonalGaussianDistribution encode(Scope& scope, Tensor x);

    // latents: (batch, latent_channels, N), the denormalized latents
    // (the MiniMax-H3 pipeline passes the two stereo channels as a
    // 2-batch). Returns the waveform (batch, N * hop_length), clamped
    // to [-1, 1] inside the decoder.
    Tensor decode(Scope& scope, Tensor latents);

    int64_t hop_length() const;

    const std::vector<float>& latents_mean() const;
    const std::vector<float>& latents_std() const;

    const Config& config() const {
        return config_;
    }

private:
    Config config_;
    int64_t hop_length_;
};
