#include "diffusers/models/autoencoders/minimax_h3/AutoencoderKLMiniMaxH3.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoEncoder3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoViTDecoder3d.hpp"
#include "diffusers/models/attention/DtypeCast.hpp"
#include "nn/modules/conv/Conv3d.hpp"
#include "ggml/Context.hpp"
#include "ggml/Runtime.hpp"
#include <fstream>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

namespace {

// Python's % (the C++ % truncates toward zero; the reference chunking
// geometry is built from negative dividends).
int64_t py_mod(int64_t a, int64_t b) {
    auto m = a % b;
    if (m < 0)
        m += b;
    return m;
}

struct TilePlan {
    std::vector<int64_t> starts;
    std::vector<int64_t> lengths;
    std::vector<int64_t> overlaps;
};

// _split_tiles: lay `tile_size`-wide tiles over `length` pixels. The
// number of tiles is the smallest one whose union can cover `length`
// while keeping every overlap at least `min_overlap`; the slack is then
// distributed round-robin over the overlaps in whole `ratio` steps so
// that every tile boundary stays latent-aligned.
TilePlan split_tiles(int64_t length, int64_t tile_size, int64_t min_overlap, int64_t ratio) {
    TilePlan plan;

    if (tile_size >= length) {
        plan.starts = {0};
        plan.lengths = {length};
        return plan;
    }

    auto num_tiles = (length + tile_size - 1) / tile_size;

    while (tile_size * num_tiles - min_overlap * (num_tiles - 1) - length < 0)
        ++num_tiles;

    plan.overlaps.assign(static_cast<size_t>(num_tiles - 1), min_overlap);

    int64_t overlap_sum = 0;
    for (auto ov : plan.overlaps)
        overlap_sum += ov;

    auto remaining = tile_size * num_tiles - overlap_sum - length;

    for (auto i = 0; i < remaining / ratio; ++i)
        plan.overlaps[static_cast<size_t>(i % (num_tiles - 1))] += ratio;

    plan.starts.push_back(0);

    for (auto i = 0; i < num_tiles - 1; ++i)
        plan.starts.push_back(plan.starts.back() + tile_size - plan.overlaps[static_cast<size_t>(i)]);

    plan.lengths.assign(static_cast<size_t>(num_tiles), tile_size);

    return plan;
}

// _blend: linear cross-fade of the `blend_extent` trailing slices of a
// into the leading slices of b along dim (negative dims).
Tensor blend(Scope scope, Tensor a, Tensor b, int64_t blend_extent, int64_t dim) {
    auto extent = std::min({a.shape()[dim], b.shape()[dim], blend_extent});

    // positions = arange(extent) in b's dtype.
    auto positions = to_dtype(scope, Tensor::arange(0.0f, static_cast<float>(extent)), b.dtype());

    // Broadcast shape: 1 everywhere, extent at dim (the volumes are 4-D).
    std::vector<int64_t> extents(4, 1);
    extents[4 + dim] = extent;
    auto weight_shape = Tensor::Shape({extents[0], extents[1], extents[2], extents[3]});

    auto inv_extent = positions.reshape(weight_shape) / static_cast<float>(extent);
    auto weight_a = 1.0f - inv_extent;
    auto weight_b = inv_extent;

    auto slice_a = a.narrow(dim, a.shape()[dim] - extent, extent);
    auto slice_b = b.narrow(dim, 0, extent);
    auto blended = slice_a * weight_a + slice_b * weight_b;

    if (extent == b.shape()[dim])
        return blended;

    auto rest = b.narrow(dim, extent, b.shape()[dim] - extent);

    return Tensor::cat({blended, rest}, dim);
}

// _stitch_tiles: blend the vertically and horizontally adjacent tiles
// and drop the already-stitched parts, mirroring the reference's
// (asymmetric) order: the horizontal blend takes the unmodified left
// tile and the vertically blended current tile.
Tensor stitch_tiles(Scope scope, std::vector<std::vector<Tensor>>& tiles, const std::vector<int64_t>& height_overlaps, const std::vector<int64_t>& width_overlaps) {
    std::vector<Tensor> result_rows;

    for (size_t i = 0; i < tiles.size(); ++i) {
        std::vector<Tensor> result_row;

        for (size_t j = 0; j < tiles[i].size(); ++j) {
            auto tile = tiles[i][j];

            if (i > 0)
                tile = blend(scope, tiles[i - 1][j], tile, height_overlaps[i - 1], -2);

            if (j > 0)
                tile = blend(scope, tiles[i][j - 1], tile, width_overlaps[j - 1], -1);

            if (i < tiles.size() - 1)
                tile = tile.narrow(-2, 0, tile.shape()[-2] - height_overlaps[i]);

            if (j < tiles[i].size() - 1)
                tile = tile.narrow(-1, 0, tile.shape()[-1] - width_overlaps[j]);

            result_row.push_back(std::move(tile));
        }

        result_rows.push_back(Tensor::cat(result_row, -1));
    }

    return Tensor::cat(result_rows, -2);
}

template <typename T>
void read(const json& j, const char* key, T& value) {
    if (!j.contains(key) || j[key].is_null())
        return;

    value = j[key].get<T>();
}

}

AutoencoderKLMiniMaxH3::AutoencoderKLMiniMaxH3(const Config& config)
    : config_(config),
      spatial_ratio_(1),
      temporal_ratio_(1)
{
    for (auto factor : config.spatial_downsample_factors)
        spatial_ratio_ *= factor;

    for (auto factor : config.temporal_downsample_factors)
        temporal_ratio_ *= factor;

    modules["encoder"] = std::make_shared<MiniMaxH3VideoEncoder3d>(
        config.in_channels,
        2 * config.latent_channels, // out_channels
        config.block_out_channels,
        config.layers_per_block,
        config.spatial_downsample_factors,
        config.temporal_downsample_factors,
        config.norm_num_groups,
        config.norm_eps,
        config.spatial_padding_mode
    );

    modules["quant_conv"] = std::make_shared<Conv3d>(
        2 * config.latent_channels, // in_channels
        2 * config.latent_channels, // out_channels
        1 // kernel_size
    );

    modules["post_quant_conv"] = std::make_shared<Conv3d>(
        config.latent_channels, // in_channels
        config.latent_channels, // out_channels
        1 // kernel_size
    );

    modules["decoder"] = std::make_shared<MiniMaxH3VideoViTDecoder3d>(
        config.latent_channels, // in_channels
        config.out_channels,
        spatial_ratio_, // patch_size
        temporal_ratio_, // patch_size_t
        config.decoder_num_layers,
        config.decoder_num_attention_heads,
        config.decoder_attention_head_dim,
        config.decoder_num_register_tokens,
        config.decoder_ffn_mult,
        config.decoder_rope_theta,
        config.decoder_rope_dim_ratio,
        config.decoder_norm_eps
    );

    // Derived temporal-chunking geometry. `clip_length` pixel frames
    // are encoded at a time; because `clip_length` is not a multiple of
    // `temporal_ratio`, the decoder has to re-derive the implicit
    // leading pad (`frame_pre_padding`) and the overlap that
    // `token_drop` leaves behind.
    frame_pre_padding_ = py_mod(-config.clip_length, temporal_ratio_);
    tokens_chunk_size_ = (config.clip_length + temporal_ratio_ - 1) / temporal_ratio_;
    token_overlap_ = py_mod(-config.token_drop, tokens_chunk_size_);
    frame_overlap_ = std::max<int64_t>(token_overlap_ * temporal_ratio_ - frame_pre_padding_, 0);
}

int64_t AutoencoderKLMiniMaxH3::spatial_compression_ratio() const {
    return spatial_ratio_;
}

int64_t AutoencoderKLMiniMaxH3::temporal_compression_ratio() const {
    return temporal_ratio_;
}

int64_t AutoencoderKLMiniMaxH3::frame_pre_padding() const {
    return frame_pre_padding_;
}

int64_t AutoencoderKLMiniMaxH3::tokens_chunk_size() const {
    return tokens_chunk_size_;
}

int64_t AutoencoderKLMiniMaxH3::token_overlap() const {
    return token_overlap_;
}

int64_t AutoencoderKLMiniMaxH3::frame_overlap() const {
    return frame_overlap_;
}

const std::vector<float>& AutoencoderKLMiniMaxH3::latents_mean() const {
    return config_.latents_mean;
}

const std::vector<float>& AutoencoderKLMiniMaxH3::latents_std() const {
    return config_.latents_std;
}

Tensor AutoencoderKLMiniMaxH3::encode_clip(Scope scope, Tensor x) {
    auto encoder = std::static_pointer_cast<MiniMaxH3VideoEncoder3d>(modules["encoder"]);
    auto quant_conv = std::static_pointer_cast<Conv3d>(modules["quant_conv"]);

    if (!config_.use_tiling)
        return quant_conv->forward(scope, encoder->forward(scope, x));

    auto y = split_tiles(x.shape()[2], config_.tile_sample_min_height, config_.tile_sample_min_overlap_height, spatial_ratio_);
    auto x_plan = split_tiles(x.shape()[3], config_.tile_sample_min_width, config_.tile_sample_min_overlap_width, spatial_ratio_);

    std::vector<std::vector<Tensor>> rows;

    for (size_t i = 0; i < y.starts.size(); ++i) {
        std::vector<Tensor> row;

        for (size_t j = 0; j < x_plan.starts.size(); ++j) {
            auto tile = x.narrow(2, y.starts[i], y.lengths[i]).narrow(3, x_plan.starts[j], x_plan.lengths[j]);
            row.push_back(quant_conv->forward(scope, encoder->forward(scope, tile)));
        }

        rows.push_back(std::move(row));
    }

    std::vector<int64_t> latent_y_overlaps, latent_x_overlaps;

    for (auto overlap : y.overlaps)
        latent_y_overlaps.push_back(overlap / spatial_ratio_);

    for (auto overlap : x_plan.overlaps)
        latent_x_overlaps.push_back(overlap / spatial_ratio_);

    return stitch_tiles(scope, rows, latent_y_overlaps, latent_x_overlaps);
}

Tensor AutoencoderKLMiniMaxH3::decode_clip(Scope scope, Tensor z) {
    auto post_quant_conv = std::static_pointer_cast<Conv3d>(modules["post_quant_conv"]);
    auto decoder = std::static_pointer_cast<MiniMaxH3VideoViTDecoder3d>(modules["decoder"]);

    if (!config_.use_tiling)
        return decoder->forward(scope, post_quant_conv->forward(scope, z));

    // Tiles are laid out in pixel space and then mapped back onto the
    // latent grid.
    auto height = z.shape()[2] * spatial_ratio_;
    auto width = z.shape()[3] * spatial_ratio_;
    auto y = split_tiles(height, config_.tile_sample_min_height, config_.tile_sample_min_overlap_height, spatial_ratio_);
    auto x_plan = split_tiles(width, config_.tile_sample_min_width, config_.tile_sample_min_overlap_width, spatial_ratio_);

    std::vector<std::vector<Tensor>> rows;

    for (size_t i = 0; i < y.starts.size(); ++i) {
        std::vector<Tensor> row;

        for (size_t j = 0; j < x_plan.starts.size(); ++j) {
            auto tile = z
                .narrow(2, y.starts[i] / spatial_ratio_, y.lengths[i] / spatial_ratio_)
                .narrow(3, x_plan.starts[j] / spatial_ratio_, x_plan.lengths[j] / spatial_ratio_);
            row.push_back(decoder->forward(scope, post_quant_conv->forward(scope, tile)));
        }

        rows.push_back(std::move(row));
    }

    return stitch_tiles(scope, rows, y.overlaps, x_plan.overlaps);
}

DiagonalGaussianDistribution AutoencoderKLMiniMaxH3::encode(Scope& scope, Tensor x) {
    auto num_frames = x.shape()[1];
    Tensor moments;

    if (num_frames == 1) {
        // A single frame has no temporal extent to chunk, so it goes
        // through the spatial encoder alone. Padding it up to
        // clip_length by repetition instead would run the temporal
        // path over clip_length copies of the same image and return
        // more than one latent frame, which is not the conditioning
        // MiniMax-H3 was trained with.
        moments = encode_clip(scope, x);
    }
    else {
        if (num_frames % config_.clip_length != 0) {
            auto pad_frames = x.narrow(1, num_frames - 1, 1).repeat({1, config_.clip_length - num_frames % config_.clip_length, 1, 1});
            x = Tensor::cat({x, pad_frames}, 1);
        }

        std::vector<Tensor> clips;

        for (auto i = 0; i < x.shape()[1] / config_.clip_length; ++i)
            clips.push_back(encode_clip(scope, x.narrow(1, i * config_.clip_length, config_.clip_length)));

        moments = Tensor::cat(clips, 1);

        // The drop is part of the chunked path only: the single-frame
        // early return above keeps its one latent frame.
        if (config_.token_drop > 0)
            moments = moments.narrow(1, 0, moments.shape()[1] - config_.token_drop);
    }

    // The batch-1 moments are (2 * latent_channels, T, H, W): the
    // channel axis is dim 0.
    return DiagonalGaussianDistribution(scope, moments, false, 0);
}

Tensor AutoencoderKLMiniMaxH3::decode(Scope& scope, Tensor z) {
    auto token_drop = config_.token_drop;
    auto chunk_num_frames = tokens_chunk_size_ * temporal_ratio_;

    auto num_tokens = z.shape()[1] + token_drop;
    auto pad_tokens = py_mod(-num_tokens, tokens_chunk_size_);
    auto num_chunks = (num_tokens + pad_tokens) / tokens_chunk_size_ - (token_drop > 0 ? 1 : 0);

    // The reference's _decode computes zero chunks for a T_l below
    // tokens_chunk_size_ - token_drop and its torch.cat of the empty
    // chunk list raises; mirror the failure (the released pipeline
    // decodes at least 7 latent frames).
    if (num_chunks <= 0)
        throw std::runtime_error(
            "AutoencoderKLMiniMaxH3::decode: " + std::to_string(z.shape()[1]) +
            " latent frames decode to zero chunks (the reference _decode computes " +
            std::to_string(num_chunks) + " chunks and torch.cat raises on the empty list); the minimum decodable frame count is " +
            std::to_string(tokens_chunk_size_ - (token_drop > 0 ? token_drop : 0)));

    if (pad_tokens > 0)
        z = Tensor::cat({z, z.narrow(1, z.shape()[1] - 1, 1).repeat({1, pad_tokens, 1, 1})}, 1);

    std::vector<Tensor> decoded_chunks;
    Tensor overlap;
    bool has_overlap = false;

    for (auto i = 0; i < num_chunks; ++i) {
        auto start = i * tokens_chunk_size_;
        auto clip = decode_clip(scope, z.narrow(1, start, tokens_chunk_size_ + token_overlap_));

        for (auto j = 0; j <= (token_drop > 0 ? 1 : 0); ++j) {
            auto frame_start = j * chunk_num_frames;
            // The reference slice is clamped: the j == 1 chunk takes the
            // clip's trailing token_overlap * temporal_ratio frames.
            auto chunk = clip.narrow(1, frame_start, std::min(chunk_num_frames, clip.shape()[1] - frame_start));
            chunk = chunk.narrow(1, frame_pre_padding_, chunk.shape()[1] - frame_pre_padding_);

            if (j == 0) {
                if (has_overlap)
                    chunk = blend(scope, overlap, chunk, frame_overlap_, -3);
                decoded_chunks.push_back(std::move(chunk));
            }
            else {
                overlap = std::move(chunk);
                has_overlap = true;
            }
        }
    }

    if (has_overlap)
        decoded_chunks.push_back(std::move(overlap));

    auto dec = Tensor::cat(decoded_chunks, 1);

    // `pad_tokens` repeated latent frames produced trailing pixel
    // frames that were never requested. A chunk's last latent frame
    // only covers `clip_length % temporal_ratio` pixel frames, the
    // others cover `temporal_ratio`.
    if (pad_tokens > 0) {
        auto intra_tail = config_.clip_length % temporal_ratio_;
        auto num_tokens_before_pad = z.shape()[1] - pad_tokens;
        int64_t pad_frames = 0;

        for (auto k = 0; k < pad_tokens; ++k)
            pad_frames += (intra_tail && (num_tokens_before_pad + k) % tokens_chunk_size_ == 0) ? intra_tail : temporal_ratio_;

        dec = dec.narrow(1, 0, dec.shape()[1] - pad_frames);
    }

    return dec;
}

AutoencoderKLMiniMaxH3::Config AutoencoderKLMiniMaxH3::Config::from_file(const std::filesystem::path& path) {
    std::ifstream file(path);

    if (!file.is_open())
        throw std::runtime_error("Failed to open configuration file: " + path.string());

    json j;
    file >> j;

    Config cfg;

    read(j, "in_channels", cfg.in_channels);
    read(j, "out_channels", cfg.out_channels);
    read(j, "latent_channels", cfg.latent_channels);

    read(j, "block_out_channels", cfg.block_out_channels);
    read(j, "layers_per_block", cfg.layers_per_block);
    read(j, "spatial_downsample_factors", cfg.spatial_downsample_factors);
    read(j, "temporal_downsample_factors", cfg.temporal_downsample_factors);
    read(j, "norm_num_groups", cfg.norm_num_groups);
    read(j, "norm_eps", cfg.norm_eps);
    read(j, "spatial_padding_mode", cfg.spatial_padding_mode);

    read(j, "decoder_num_layers", cfg.decoder_num_layers);
    read(j, "decoder_num_attention_heads", cfg.decoder_num_attention_heads);
    read(j, "decoder_attention_head_dim", cfg.decoder_attention_head_dim);
    read(j, "decoder_num_register_tokens", cfg.decoder_num_register_tokens);
    read(j, "decoder_ffn_mult", cfg.decoder_ffn_mult);
    read(j, "decoder_rope_theta", cfg.decoder_rope_theta);
    read(j, "decoder_rope_dim_ratio", cfg.decoder_rope_dim_ratio);
    read(j, "decoder_norm_eps", cfg.decoder_norm_eps);

    read(j, "clip_length", cfg.clip_length);
    read(j, "token_drop", cfg.token_drop);

    read(j, "latents_mean", cfg.latents_mean);
    read(j, "latents_std", cfg.latents_std);

    read(j, "use_tiling", cfg.use_tiling);
    read(j, "tile_sample_min_height", cfg.tile_sample_min_height);
    read(j, "tile_sample_min_width", cfg.tile_sample_min_width);
    read(j, "tile_sample_min_overlap_height", cfg.tile_sample_min_overlap_height);
    read(j, "tile_sample_min_overlap_width", cfg.tile_sample_min_overlap_width);

    return cfg;
}
