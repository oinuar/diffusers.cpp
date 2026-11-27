#include "diffusers/models/autoencoders/minimax_h3_audio/AutoencoderKLMiniMaxH3Audio.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioAttnProjection.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioBigVGANDecoder.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioEncoder.hpp"
#include "nn/modules/conv/Conv1d.hpp"
#include <fstream>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

namespace {

template <typename T>
void read(const json& j, const char* key, T& value) {
    if (!j.contains(key) || j[key].is_null())
        return;

    value = j[key].get<T>();
}

}

AutoencoderKLMiniMaxH3Audio::Config AutoencoderKLMiniMaxH3Audio::Config::from_file(
    const std::filesystem::path& path
) {
    std::ifstream file(path);

    if (!file.is_open())
        throw std::runtime_error("Failed to open configuration file: " + path.string());

    json j;
    file >> j;

    Config cfg;

    read(j, "encoder_dim", cfg.encoder_dim);
    read(j, "encoder_rates", cfg.encoder_rates);
    read(j, "latent_dim", cfg.latent_dim);
    read(j, "latent_channels", cfg.latent_channels);
    read(j, "num_attention_heads", cfg.num_attention_heads);

    read(j, "decoder_dim", cfg.decoder_dim);
    read(j, "decoder_rates", cfg.decoder_rates);
    read(j, "decoder_kernel_sizes", cfg.decoder_kernel_sizes);
    read(j, "resblock_kernel_sizes", cfg.resblock_kernel_sizes);
    read(j, "resblock_dilation_sizes", cfg.resblock_dilation_sizes);

    read(j, "sampling_rate", cfg.sampling_rate);

    read(j, "latents_mean", cfg.latents_mean);
    read(j, "latents_std", cfg.latents_std);

    return cfg;
}

AutoencoderKLMiniMaxH3Audio::AutoencoderKLMiniMaxH3Audio(const Config& config)
    : config_(config),
      hop_length_(1)
{
    for (auto rate : config.encoder_rates)
        hop_length_ *= rate;

    const auto decoder_hop = [&config]() {
        auto product = 1;

        for (auto rate : config.decoder_rates)
            product *= rate;

        return product;
    }();

    if (decoder_hop != hop_length_)
        throw std::invalid_argument(
            "`decoder_rates` must upsample by the encoder hop length " +
            std::to_string(hop_length_) + ", got " + std::to_string(decoder_hop) + "."
        );

    if (config.latent_dim % config.latent_channels != 0)
        throw std::invalid_argument(
            "`latent_dim` (" + std::to_string(config.latent_dim) +
            ") must be a multiple of `latent_channels` (" +
            std::to_string(config.latent_channels) + ")."
        );

    modules["encoder"] =
        std::make_shared<MiniMaxH3AudioEncoder>(
            config.encoder_dim,
            config.encoder_rates,
            config.latent_dim
        );

    modules["pre_block"] =
        std::make_shared<MiniMaxH3AudioAttnProjection>(
            config.latent_dim,
            config.latent_channels,
            config.num_attention_heads
        );

    modules["mean_proj"] =
        std::make_shared<Conv1d>(config.latent_channels, config.latent_channels, 1);

    modules["logs_proj"] =
        std::make_shared<Conv1d>(config.latent_channels, config.latent_channels, 1);

    modules["dec_in_proj"] =
        std::make_shared<Conv1d>(config.latent_channels, config.latent_dim, 1);

    modules["decoder"] = std::make_shared<MiniMaxH3AudioBigVGANDecoder>(
        config.latent_dim,
        config.decoder_dim,
        config.decoder_rates,
        config.decoder_kernel_sizes,
        config.resblock_kernel_sizes,
        config.resblock_dilation_sizes
    );
}

MiniMaxH3AudioDiagonalGaussianDistribution AutoencoderKLMiniMaxH3Audio::encode(
    Scope& scope,
    Tensor x
)
{
    if (x.ndim() != 2)
        throw std::runtime_error(
            "encode(): x must be (batch, samples), got rank " + std::to_string(x.ndim())
        );

    // Right-pad to a multiple of the hop length (800 samples).
    const auto L = x.shape()[1];
    const auto right_pad = (L + hop_length_ - 1) / hop_length_ * hop_length_ - L;

    if (right_pad > 0)
        x = x.pad({0, right_pad});

    auto encoder = std::static_pointer_cast<MiniMaxH3AudioEncoder>(modules["encoder"]);
    auto pre_block = std::static_pointer_cast<MiniMaxH3AudioAttnProjection>(modules["pre_block"]);
    auto mean_proj = std::static_pointer_cast<Conv1d>(modules["mean_proj"]);
    auto logs_proj = std::static_pointer_cast<Conv1d>(modules["logs_proj"]);

    // The conv stack is channel-first (C, L) with the single channel
    // folded into the 2-D convention, so the batch travels one item
    // at a time (the pipeline's stereo 2-batch is two such items).
    std::vector<Tensor> means;
    std::vector<Tensor> logs;

    for (auto b = 0; b < x.shape()[0]; ++b) {
        auto item = encoder->forward(scope, x.narrow(0, b, 1));  // (latent_dim, Lh)

        // The attention block consumes the PyTorch (batch, seq, channels)
        // layout, so lift the single-item conv output to a 1-batch, run it
        // through the block, and fold the batch back out.
        item = pre_block->forward(scope, item.unsqueeze(0).transpose(1, 2))
                   .transpose(1, 2)
                   .squeeze(0);  // (latent_channels, Lh)

        means.push_back(mean_proj->forward(scope, item));
        logs.push_back(logs_proj->forward(scope, item));
    }

    // Stack the per-item (latent_channels, Lh) heads back into the
    // (batch, latent_channels, Lh) posterior.
    const auto latent = Tensor::Shape({
        x.shape()[0],
        config_.latent_channels,
        means[0].shape()[1]
    });

    return MiniMaxH3AudioDiagonalGaussianDistribution(
        Tensor::cat(means, 0).reshape(latent),
        Tensor::cat(logs, 0).reshape(latent)
    );
}

Tensor AutoencoderKLMiniMaxH3Audio::decode(
    Scope& scope,
    Tensor latents
)
{
    if (latents.ndim() != 3)
        throw std::runtime_error(
            "decode(): latents must be (batch, latent_channels, N), got rank " +
            std::to_string(latents.ndim())
        );

    if (latents.shape()[1] != config_.latent_channels)
        throw std::runtime_error(
            "decode(): latents must have latent_channels = " +
            std::to_string(config_.latent_channels) + " channels, got " +
            std::to_string(latents.shape()[1])
        );

    auto dec_in_proj = std::static_pointer_cast<Conv1d>(modules["dec_in_proj"]);
    auto decoder = std::static_pointer_cast<MiniMaxH3AudioBigVGANDecoder>(modules["decoder"]);

    // The conv stack is channel-first (C, L) with the batch folded
    // out, so the batch travels one item at a time (the pipeline's
    // stereo 2-batch is two such items), as in encode().
    std::vector<Tensor> items;
    items.reserve(latents.shape()[0]);

    for (auto b = 0; b < latents.shape()[0]; ++b) {
        auto item = latents.narrow(0, b, 1).squeeze(0);  // (latent_channels, N)

        item = decoder->forward(scope, dec_in_proj->forward(scope, item));

        // (1, N * hop_length); the channel-first cat along the batch
        // dim below yields the (batch, samples) waveform.
        items.push_back(item);
    }

    return Tensor::cat(items, 0);  // (batch, N * hop_length)
}

int64_t AutoencoderKLMiniMaxH3Audio::hop_length() const {
    return hop_length_;
}

const std::vector<float>& AutoencoderKLMiniMaxH3Audio::latents_mean() const {
    return config_.latents_mean;
}

const std::vector<float>& AutoencoderKLMiniMaxH3Audio::latents_std() const {
    return config_.latents_std;
}
