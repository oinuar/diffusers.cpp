#include <cstring>
#include "../TestCLI.hpp"
#include "nn/RethrowVisitor.hpp"

#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoCausalConv3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoDownsample3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoEncoder3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoGroupNorm.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoRotaryPosEmbed.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoAttention.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoTransformerBlock.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoResnetBlock3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoViTDecoder3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/AutoencoderKLMiniMaxH3.hpp"
#include "nn/modules/conv/Conv3d.hpp"
#include "diffusers/schedulers/scheduling_minimax_h3/MiniMaxH3Scheduler.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioActivation1d.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioAMPBlock.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioAttnProjection.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLImageProcessor.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioBigVGANDecoder.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioCausalAttention.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioEncoder.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioEncoderBlock.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioGeGluMlp.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioLowPassFilter1d.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioResidualUnit.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioSnake1d.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioSnakeBeta.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioUpSample1d.hpp"
#include "diffusers/models/autoencoders/minimax_h3_audio/AutoencoderKLMiniMaxH3Audio.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3RotaryPosEmbed.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3AdaLayerNormModulation.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3AdaLayerNormOut.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3Attention.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3TokenRefiner.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3TokenRefinerBlock.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3TransformerBlock.hpp"
#include "diffusers/models/transformers/minimax_h3/MiniMaxH3Transformer3DModel.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextCausalMask.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextConfig.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextDecoderLayer.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextAttention.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextMLP.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextModel.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextRMSNorm.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextRotaryEmbedding.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLForConditionalGeneration.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLModel.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionAttention.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionBlock.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionConfig.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionMLP.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionModel.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionPatchEmbed.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionPatchMerger.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionRotaryEmbedding.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionUtils.hpp"
#include "nn/attention/ScaledDotProductAttention.hpp"
#include "nn/attention/FlashAttentionOp.hpp"
#include "nn/ParameterDtypes.hpp"
#include "diffusers/pipelines/minimax_h3/MiniMaxH3Pipeline.hpp"
#include "transformers/models/qwen2/Qwen2TokenizerFast.hpp"
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace {

ggml_type parse_sample_dtype(const std::string& dtype) {
    if (dtype == "f32")
        return GGML_TYPE_F32;

    if (dtype == "f16")
        return GGML_TYPE_F16;

    if (dtype == "bf16")
        return GGML_TYPE_BF16;

    throw std::runtime_error("Unsupported sample dtype: '" + dtype + "'");
}

std::vector<std::array<int64_t, 3>> parse_grid_thw(const std::vector<int64_t>& values, const std::string& option) {
    if (values.size() % 3 != 0)
        throw std::runtime_error(option + " must hold (t, h, w) triples");

    std::vector<std::array<int64_t, 3>> grids(values.size() / 3);

    for (size_t i = 0; i < grids.size(); ++i)
        grids[i] = {values[3 * i], values[3 * i + 1], values[3 * i + 2]};

    return grids;
}

Qwen3VLImageProcessor::Config parse_image_processor_config(const ArgumentParser& args) {
    auto config = Qwen3VLImageProcessor::Config();

    if (auto value = args.get_optional<int64_t>("--patch_size"))
        config.patch_size = *value;

    if (auto value = args.get_optional<int64_t>("--temporal_patch_size"))
        config.temporal_patch_size = *value;

    if (auto value = args.get_optional<int64_t>("--merge_size"))
        config.merge_size = *value;

    if (auto value = args.get_optional<int64_t>("--min_pixels"))
        config.min_pixels = *value;

    if (auto value = args.get_optional<int64_t>("--max_pixels"))
        config.max_pixels = *value;

    if (auto value = args.get_optional<int64_t>("--video_min_pixels"))
        config.video_min_pixels = *value;

    if (auto value = args.get_optional<int64_t>("--video_max_pixels"))
        config.video_max_pixels = *value;

    if (auto value = args.get_many<float>("--image_mean"); !value.empty()) {
        if (value.size() != 3)
            throw std::runtime_error("--image_mean expects 3 values");

        config.image_mean = {value[0], value[1], value[2]};
    }

    if (auto value = args.get_many<float>("--image_std"); !value.empty()) {
        if (value.size() != 3)
            throw std::runtime_error("--image_std expects 3 values");

        config.image_std = {value[0], value[1], value[2]};
    }

    return config;
}

Qwen3VLVisionConfig parse_vision_config(const ArgumentParser& args) {
    Qwen3VLVisionConfig config;
    config.depth = args.get_one<int64_t>("--vision_depth");
    config.hidden_size = args.get_one<int64_t>("--vision_hidden_size");
    config.intermediate_size = args.get_one<int64_t>("--vision_intermediate_size");
    config.num_heads = args.get_one<int64_t>("--vision_num_heads");
    config.in_channels = args.get_optional<int64_t>("--vision_in_channels").value_or(3);
    config.patch_size = args.get_optional<int64_t>("--vision_patch_size").value_or(16);
    config.temporal_patch_size = args.get_optional<int64_t>("--vision_temporal_patch_size").value_or(2);
    config.spatial_merge_size = args.get_optional<int64_t>("--vision_spatial_merge_size").value_or(2);
    config.num_position_embeddings = args.get_one<int64_t>("--vision_num_position_embeddings");
    config.out_hidden_size = args.get_one<int64_t>("--vision_out_hidden_size");
    config.rope_theta = args.get_optional<float>("--vision_rope_theta").value_or(10000.0f);

    if (auto indexes = args.get_many<int64_t>("--vision_deepstack_index"); !indexes.empty()) {
        // The option replaces the config's defaults (the released
        // tower's [8, 16, 24]), not appends to them.
        config.deepstack_visual_indexes = std::move(indexes);
    }

    return config;
}
// The MiniMaxH3Pipeline command shares one argument namespace between
// all the component config parsers, so each parser reads its own
// namespaced option first and falls back to the shared name the
// per-component commands pass.
template <typename T>
std::optional<T> config_value(const ArgumentParser& args, const char* prefix, const char* name) {
    if (auto value = args.get_optional<T>(std::string("--") + prefix + name))
        return value;
    return args.get_optional<T>(std::string("--") + name);
}

template <typename T>
std::vector<T> config_values(const ArgumentParser& args, const char* prefix, const char* name) {
    if (auto value = args.get_many<T>(std::string("--") + prefix + name); !value.empty())
        return value;
    return args.get_many<T>(std::string("--") + name);
}


// The VAE-level 1x1x1 quant_conv (a plain Conv3d, no causal wrapper)
// applied to the encoder output, the untiled
// AutoencoderKLMiniMaxH3._encode_clip path: quant_conv(encoder(x)).
// The child names mirror the AutoencoderKLMiniMaxH3 module tree.
class MiniMaxH3VideoEncoder3dQuantConv : public Module {
public:
    MiniMaxH3VideoEncoder3dQuantConv(std::shared_ptr<MiniMaxH3VideoEncoder3d> encoder, std::shared_ptr<Conv3d> quant_conv) {
        modules["encoder"] = encoder;
        modules["quant_conv"] = quant_conv;
    }
};

// The shared AutoencoderKLMiniMaxH3 configuration options, the
// encode and decode commands' common part.
AutoencoderKLMiniMaxH3::Config parse_vae_config(const ArgumentParser& args) {
    auto config = AutoencoderKLMiniMaxH3::Config();

    if (auto value = config_value<int64_t>(args, "vae_", "in_channels"))
        config.in_channels = *value;

    if (auto value = config_value<int64_t>(args, "vae_", "out_channels"))
        config.out_channels = *value;

    if (auto value = config_value<int64_t>(args, "vae_", "latent_channels"))
        config.latent_channels = *value;

    if (auto value = args.get_many<int64_t>("--block_out_channels"); !value.empty())
        config.block_out_channels = std::move(value);

    if (auto value = args.get_optional<int64_t>("--layers_per_block"))
        config.layers_per_block = *value;

    if (auto value = args.get_many<int64_t>("--spatial_downsample_factors"); !value.empty())
        config.spatial_downsample_factors = std::move(value);

    if (auto value = args.get_many<int64_t>("--temporal_downsample_factors"); !value.empty())
        config.temporal_downsample_factors = std::move(value);

    if (auto value = args.get_optional<int64_t>("--norm_num_groups"))
        config.norm_num_groups = *value;

    if (auto value = args.get_optional<float>("--norm_eps"))
        config.norm_eps = *value;

    if (auto value = args.get_optional<std::string>("--spatial_padding_mode"))
        config.spatial_padding_mode = std::move(*value);

    if (auto value = args.get_optional<int64_t>("--decoder_num_layers"))
        config.decoder_num_layers = *value;

    if (auto value = args.get_optional<int64_t>("--decoder_num_attention_heads"))
        config.decoder_num_attention_heads = *value;

    if (auto value = args.get_optional<int64_t>("--decoder_attention_head_dim"))
        config.decoder_attention_head_dim = *value;

    if (auto value = args.get_optional<int64_t>("--decoder_num_register_tokens"))
        config.decoder_num_register_tokens = *value;

    if (auto value = args.get_optional<int64_t>("--decoder_ffn_mult"))
        config.decoder_ffn_mult = *value;

    if (auto value = args.get_optional<float>("--decoder_rope_theta"))
        config.decoder_rope_theta = *value;

    if (auto value = args.get_optional<float>("--decoder_rope_dim_ratio"))
        config.decoder_rope_dim_ratio = *value;

    if (auto value = args.get_optional<float>("--decoder_norm_eps"))
        config.decoder_norm_eps = *value;

    if (auto value = args.get_optional<int64_t>("--clip_length"))
        config.clip_length = *value;


    if (auto value = args.get_many<float>("--latents_mean"); !value.empty())
        config.latents_mean = std::move(value);

    if (auto value = args.get_many<float>("--latents_std"); !value.empty())
        config.latents_std = std::move(value);

    if (auto value = args.get_optional<int64_t>("--token_drop"))
        config.token_drop = *value;

    if (auto value = args.get_optional<bool>("--use_tiling"))
        config.use_tiling = *value;

    if (auto value = args.get_optional<int64_t>("--tile_sample_min_height"))
        config.tile_sample_min_height = *value;

    if (auto value = args.get_optional<int64_t>("--tile_sample_min_width"))
        config.tile_sample_min_width = *value;

    if (auto value = args.get_optional<int64_t>("--tile_sample_min_overlap_height"))
        config.tile_sample_min_overlap_height = *value;

    if (auto value = args.get_optional<int64_t>("--tile_sample_min_overlap_width"))
        config.tile_sample_min_overlap_width = *value;

    return config;
}

// The shared AutoencoderKLMiniMaxH3Audio configuration options:
// the encoder half (encoder_dim / encoder_rates / latent_dim /
// latent_channels / num_attention_heads) and the BigVGAN decoder
// half (decoder_dim / decoder_rates / decoder_kernel_sizes /
// resblock_kernel_sizes / resblock_dilation_sizes, the last one a
// JSON list of int lists, e.g. [[1,3,5],[1,3,5],[1,3,5]]).
AutoencoderKLMiniMaxH3Audio::Config parse_audio_vae_config(const ArgumentParser& args) {
    auto config = AutoencoderKLMiniMaxH3Audio::Config();

    if (auto value = config_value<int64_t>(args, "audio_vae_", "encoder_dim"))
        config.encoder_dim = *value;

    if (auto value = config_values<int64_t>(args, "audio_vae_", "encoder_rates"); !value.empty())
        config.encoder_rates = std::move(value);

    if (auto value = config_value<int64_t>(args, "audio_vae_", "latent_dim"))
        config.latent_dim = *value;

    if (auto value = config_value<int64_t>(args, "audio_vae_", "latent_channels"))
        config.latent_channels = *value;

    if (auto value = config_value<int64_t>(args, "audio_vae_", "num_attention_heads"))
        config.num_attention_heads = *value;

    if (auto value = config_value<int64_t>(args, "audio_vae_", "decoder_dim"))
        config.decoder_dim = *value;

    if (auto value = config_values<int64_t>(args, "audio_vae_", "decoder_rates"); !value.empty())
        config.decoder_rates = std::move(value);

    if (auto value = config_values<int64_t>(args, "audio_vae_", "decoder_kernel_sizes"); !value.empty())
        config.decoder_kernel_sizes = std::move(value);

    if (auto value = config_values<int64_t>(args, "audio_vae_", "resblock_kernel_sizes"); !value.empty())
        config.resblock_kernel_sizes = std::move(value);

    if (auto value = config_value<nlohmann::json>(args, "audio_vae_", "resblock_dilation_sizes")) {
        config.resblock_dilation_sizes.clear();

        for (auto& group : *value)
            config.resblock_dilation_sizes.push_back(group.get<std::vector<int64_t>>());
    }

    if (auto value = config_values<float>(args, "audio_vae_", "latents_mean"); !value.empty())
        config.latents_mean = std::move(value);

    if (auto value = config_values<float>(args, "audio_vae_", "latents_std"); !value.empty())
        config.latents_std = std::move(value);

    return config;
}

// The shared MiniMaxH3Transformer3DModel configuration options, the
// Config's defaults otherwise.
MiniMaxH3Transformer3DModel::Config parse_transformer_config(const ArgumentParser& args) {
    auto config = MiniMaxH3Transformer3DModel::Config();

    if (auto value = config_value<int64_t>(args, "transformer_", "num_attention_heads"))
        config.num_attention_heads = *value;

    if (auto value = config_value<int64_t>(args, "transformer_", "attention_head_dim"))
        config.attention_head_dim = *value;

    if (auto value = config_value<int64_t>(args, "transformer_", "hidden_size"))
        config.hidden_size = *value;

    if (auto value = config_value<int64_t>(args, "transformer_", "num_layers"))
        config.num_layers = *value;

    if (auto value = config_value<int64_t>(args, "transformer_", "num_refiner_layers"))
        config.num_refiner_layers = *value;

    if (auto value = config_value<int64_t>(args, "transformer_", "ffn_dim"))
        config.ffn_dim = *value;

    if (auto value = config_value<int64_t>(args, "transformer_", "in_channels"))
        config.in_channels = *value;

    if (auto value = config_value<int64_t>(args, "transformer_", "audio_in_channels"))
        config.audio_in_channels = *value;

    if (auto value = config_values<int64_t>(args, "transformer_", "patch_size"); !value.empty()) {
        if (value.size() != 3)
            throw std::runtime_error("Invalid --patch_size (expected 3 values)");

        config.patch_size = {value[0], value[1], value[2]};
    }

    if (auto value = config_value<int64_t>(args, "transformer_", "text_dim"))
        config.text_dim = *value;

    if (auto value = config_value<int64_t>(args, "transformer_", "freq_dim"))
        config.freq_dim = *value;

    if (auto value = config_value<int64_t>(args, "transformer_", "time_embed_hidden_dim"))
        config.time_embed_hidden_dim = *value;

    if (auto value = config_value<int64_t>(args, "transformer_", "time_embed_dim"))
        config.time_embed_dim = *value;

    if (auto value = config_value<int64_t>(args, "transformer_", "rope_freq_dim"))
        config.rope_freq_dim = *value;

    if (auto value = config_value<float>(args, "transformer_", "rope_theta"))
        config.rope_theta = *value;

    if (auto value = config_value<float>(args, "transformer_", "norm_eps"))
        config.norm_eps = *value;

    if (auto value = config_value<float>(args, "transformer_", "qk_norm_eps"))
        config.qk_norm_eps = *value;

    if (auto value = config_value<float>(args, "transformer_", "final_norm_eps"))
        config.final_norm_eps = *value;

    return config;
}
// The `ref2va` reference, one JSON object per --reference option
// (the in-memory values mirroring the reference dataclasses):
//
//   {"kind": "image", "image": "<path>"}
//   {"kind": "video", "frames": ["<path>", ...], "fps": 12.0,
//    "audio": <a (channels, num_samples) array or a path to a file
//    holding one>, "sample_rate": 48000}
//   {"kind": "audio", "audio": <...>, "sample_rate": 48000}
//
// "audio" is channel-major over [-1, 1]; "sample_rate" absent or 0
// means the audio VAE's own rate.
std::pair<std::vector<float>, int64_t> parse_reference_audio(const nlohmann::json& doc) {
    nlohmann::json array;

    if (doc.is_string()) {
        std::ifstream file(doc.get<std::string>());
        if (!file)
            throw std::runtime_error("the soundtrack file does not exist");
        array = nlohmann::json::parse(file);
    } else {
        array = doc;
    }

    if (!array.is_array() || array.empty() || !array[0].is_array())
        throw std::runtime_error("the soundtrack must be a (channels, num_samples) array");

    const int64_t samples = array[0].size();
    std::vector<float> waveform;

    for (auto& channel : array) {
        if (channel.size() != (size_t)samples)
            throw std::runtime_error("the soundtrack's channels must carry the same sample count");
        for (auto& sample : channel)
            waveform.push_back(sample.get<float>());
    }

    return {waveform, (int64_t)array.size()};
}

MiniMaxH3Pipeline::Reference parse_reference(const std::string& value) {
    auto doc = nlohmann::json::parse(value);

    if (!doc.contains("kind"))
        throw std::runtime_error("--reference: missing 'kind'");

    auto kind = doc.at("kind").get<std::string>();

    if (kind == "image") {
        return MiniMaxH3Pipeline::ImageReference{Image::from_file(doc.at("image").get<std::string>())};
    }

    if (kind == "video") {
        MiniMaxH3Pipeline::VideoReference ref;
        for (auto& path : doc.at("frames"))
            ref.frames.push_back(Image::from_file(path.get<std::string>()));
        ref.fps = doc.value("fps", 24.0);
        if (doc.contains("audio")) {
            auto [waveform, channels] = parse_reference_audio(doc.at("audio"));
            ref.audio = std::move(waveform);
            ref.audio_channels = channels;
        }
        if (doc.contains("sample_rate"))
            ref.sample_rate = doc.at("sample_rate").get<int64_t>();
        return ref;
    }

    if (kind == "audio") {
        auto [waveform, channels] = parse_reference_audio(doc.at("audio"));
        MiniMaxH3Pipeline::AudioReference ref;
        ref.audio = std::move(waveform);
        ref.audio_channels = channels;
        ref.sample_rate = doc.value("sample_rate", int64_t(0));
        return ref;
    }

    throw std::runtime_error("--reference: unknown kind '" + kind + "'");
}


// The per-parameter dtype options: --dtype-default <dtype> sets the
// base dtype (float32 by default) and every --param-dtype <pattern>=<dtype>
// overrides it for the parameters whose path contains <pattern>. The
// reference expresses this as the model's _keep_in_fp32_modules
// list, which a test passes as e.g. --dtype-default bf16
// --param-dtype proj_in=f32 --param-dtype audio_proj_in=f32 ...
ParameterDtypes parse_param_dtypes(const ArgumentParser& args) {
    ParameterDtypes dtypes;

    if (auto value = args.get_optional<std::string>("--dtype-default"))
        dtypes.set_default(parse_sample_dtype(*value));

    for (auto& spec : args.get_many<std::string>("--param-dtype")) {
        auto pos = spec.find('=');

        if (pos == std::string::npos)
            throw std::runtime_error("Invalid --param-dtype (expected pattern=dtype): " + spec);

        dtypes.add(spec.substr(0, pos), parse_sample_dtype(spec.substr(pos + 1)));
    }

    return dtypes;
}

}

class TestMiniMaxH3CLI : public TestCLI {
public:
    TestMiniMaxH3CLI(int argc, char** argv) : TestCLI(argc, argv) {}

    virtual size_t get_graph_size() const {
        // The audio VAE at the release shape carries a few thousand
        // parameter tensors in the weights context, past the default
        // 2048-object capacity.
        if (args_.get(0).rfind("AutoencoderKLMiniMaxH3Audio", 0) == 0 ||
            args_.get(0).rfind("MiniMaxH3Audio", 0) == 0)
            return 16384;

        // The transformer at the release shape (50 blocks) builds a
        // graph of a few thousand nodes, past the default capacity.
        if (args_.get(0) == "MiniMaxH3Transformer3DModel")
            return 16384;

        return TestCLI::get_graph_size();
    }

    virtual Computation<std::vector<Tensor>> compute(Context& context) {

        if (args_.get(0) == "MiniMaxH3Scheduler_schedule") {
            Computation<void> computation({&context});

            auto num_inference_steps = args_.get_one<int>("--num_inference_steps");
            auto shift = args_.get_optional<float>("--shift").value_or(12.0f);
            auto set_shift = args_.get_optional<float>("--set_shift");

            auto result = computation.scope([num_inference_steps, shift, set_shift](Scope scope) -> std::vector<Tensor> {
                MiniMaxH3Scheduler scheduler(shift);

                if (set_shift)
                    scheduler.set_shift(*set_shift);

                auto schedule = scheduler.schedule(num_inference_steps);

                // The providers run at execution time, after this lambda
                // returns, so capture the data by value.
                auto timesteps_data = std::vector<float>(schedule.timesteps().begin(), schedule.timesteps().end());
                auto sigmas_data = std::vector<float>(schedule.sigmas().begin(), schedule.sigmas().end());

                auto timesteps = scope.context().create<float>(
                    {static_cast<int64_t>(timesteps_data.size())},
                    [timesteps_data](std::mt19937&) {
                        return timesteps_data;
                    });

                auto sigmas = scope.context().create<float>(
                    {static_cast<int64_t>(sigmas_data.size())},
                    [sigmas_data](std::mt19937&) {
                        return sigmas_data;
                    });

                return {timesteps, sigmas};
            });

            return result;
        }

        if (args_.get(0) == "MiniMaxH3Scheduler_step") {
            Computation<void> computation({&context});

            auto num_inference_steps = args_.get_one<int>("--num_inference_steps");
            auto index = args_.get_one<int>("--index");
            auto shift = args_.get_optional<float>("--shift").value_or(12.0f);
            auto set_shift = args_.get_optional<float>("--set_shift");
            auto dtype = parse_sample_dtype(args_.get_one<std::string>("--sample_dtype"));

            auto model_output = args_.get_one<Computation<Tensor>>("--model_output", {computation, dtype});
            auto sample = args_.get_one<Computation<Tensor>>("--sample", {computation, dtype});

            auto result = computation.scope([num_inference_steps, index, shift, set_shift, &model_output, &sample](Scope scope) -> Tensor {
                MiniMaxH3Scheduler scheduler(shift);

                if (set_shift)
                    scheduler.set_shift(*set_shift);

                auto schedule = scheduler.schedule(num_inference_steps);

                return scheduler.step(scope, *model_output, *sample, schedule[index]);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3Scheduler_scale_noise") {
            Computation<void> computation({&context});

            auto timestep = args_.get_one<float>("--timestep");
            auto dtype = parse_sample_dtype(args_.get_one<std::string>("--sample_dtype"));

            auto sample = args_.get_one<Computation<Tensor>>("--sample", {computation, dtype});
            auto noise = args_.get_one<Computation<Tensor>>("--noise", {computation, dtype});

            auto result = computation.scope([timestep, &sample, &noise](Scope scope) -> Tensor {
                MiniMaxH3Scheduler scheduler;

                return scheduler.scale_noise(scope, *sample, timestep, *noise);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3VideoCausalConv3d") {
            Computation<void> computation({&context});

            auto in_channels = args_.get_one<int64_t>("--in_channels");
            auto out_channels = args_.get_one<int64_t>("--out_channels");
            auto kernel_size = args_.get_one<int64_t>("--kernel_size");
            auto stride = args_.get_optional<int64_t>("--stride").value_or(1);
            auto stride_t = args_.get_optional<int64_t>("--stride_t");
            auto stride_h = args_.get_optional<int64_t>("--stride_h");
            auto stride_w = args_.get_optional<int64_t>("--stride_w");
            auto spatial_padding = args_.get_optional<int64_t>("--spatial_padding").value_or(0);
            auto temporal_padding = args_.get_optional<int64_t>("--temporal_padding").value_or(0);
            auto spatial_padding_mode = args_.get_optional<std::string>("--spatial_padding_mode").value_or("reflect");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            std::shared_ptr<MiniMaxH3VideoCausalConv3d> model;

            if (stride_t || stride_h || stride_w)
                model = std::make_shared<MiniMaxH3VideoCausalConv3d>(
                    in_channels,
                    out_channels,
                    std::array<int64_t, 3>{kernel_size, kernel_size, kernel_size},
                    std::array<int64_t, 3>{
                        stride_t.value_or(stride),
                        stride_h.value_or(stride),
                        stride_w.value_or(stride)
                    },
                    spatial_padding,
                    temporal_padding,
                    spatial_padding_mode
                );
            else
                model = std::make_shared<MiniMaxH3VideoCausalConv3d>(
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride,
                    spatial_padding,
                    temporal_padding,
                    spatial_padding_mode
                );

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model->accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model->forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3VideoGroupNorm") {
            Computation<void> computation({&context});

            auto num_groups = args_.get_one<int64_t>("--num_groups");
            auto num_channels = args_.get_one<int64_t>("--num_channels");
            auto eps = args_.get_optional<float>("--eps").value_or(1e-6f);
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3VideoGroupNorm model(
                num_groups,
                num_channels,
                eps,
                true // affine
            );

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3VideoResnetBlock3d") {
            Computation<void> computation({&context});

            auto in_channels = args_.get_one<int64_t>("--in_channels");
            auto out_channels = args_.get_one<int64_t>("--out_channels");
            auto norm_num_groups = args_.get_optional<int64_t>("--norm_num_groups").value_or(32);
            auto norm_eps = args_.get_optional<float>("--norm_eps").value_or(1e-6f);
            auto spatial_padding_mode = args_.get_optional<std::string>("--spatial_padding_mode").value_or("reflect");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3VideoResnetBlock3d model(
                in_channels,
                out_channels,
                norm_num_groups,
                norm_eps,
                spatial_padding_mode
            );

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3VideoDownsample3d") {
            Computation<void> computation({&context});

            auto in_channels = args_.get_one<int64_t>("--in_channels");
            auto out_channels = args_.get_one<int64_t>("--out_channels");
            auto temporal_stride = args_.get_optional<int64_t>("--temporal_stride").value_or(1);
            auto spatial_stride = args_.get_optional<int64_t>("--spatial_stride").value_or(2);
            auto spatial_padding_mode = args_.get_optional<std::string>("--spatial_padding_mode").value_or("reflect");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3VideoDownsample3d model(
                in_channels,
                out_channels,
                temporal_stride,
                spatial_stride,
                spatial_padding_mode
            );

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3VideoEncoder3d") {
            Computation<void> computation({&context});

            auto in_channels = args_.get_optional<int64_t>("--in_channels").value_or(3);
            auto out_channels = args_.get_optional<int64_t>("--out_channels").value_or(48);
            auto block_out_channels = args_.get_many<int64_t>("--block_out_channels");
            auto layers_per_block = args_.get_optional<int64_t>("--layers_per_block").value_or(2);
            auto spatial_downsample_factors = args_.get_many<int64_t>("--spatial_downsample_factors");
            auto temporal_downsample_factors = args_.get_many<int64_t>("--temporal_downsample_factors");
            auto norm_num_groups = args_.get_optional<int64_t>("--norm_num_groups").value_or(32);
            auto norm_eps = args_.get_optional<float>("--norm_eps").value_or(1e-6f);
            auto spatial_padding_mode = args_.get_optional<std::string>("--spatial_padding_mode").value_or("reflect");
            auto quant_conv = args_.get_optional<bool>("--quant_conv").value_or(false);
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            auto encoder = std::make_shared<MiniMaxH3VideoEncoder3d>(
                in_channels,
                out_channels,
                block_out_channels,
                layers_per_block,
                spatial_downsample_factors,
                temporal_downsample_factors,
                norm_num_groups,
                norm_eps,
                spatial_padding_mode
            );

            // The VAE-level 1x1x1 quant_conv (a plain nn.Conv3d, no
            // causal wrapper) applied to the encoder output, the
            // untiled AutoencoderKLMiniMaxH3._encode_clip path. The
            // container mirrors the AutoencoderKLMiniMaxH3 module tree
            // (children "encoder" / "quant_conv") so the parameter
            // paths line up.
            std::shared_ptr<Module> model = encoder;
            std::shared_ptr<Conv3d> quant;

            if (quant_conv) {
                quant = std::make_shared<Conv3d>(
                    2 * (out_channels / 2), // in_channels
                    2 * (out_channels / 2), // out_channels
                    1 // kernel_size
                );

                model = std::make_shared<MiniMaxH3VideoEncoder3dQuantConv>(encoder, quant);
            }

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model->accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                auto encoded = encoder->forward(scope, *hidden_states);

                if (quant)
                    encoded = quant->forward(scope, encoded);

                return encoded;
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3VideoRotaryPosEmbed") {
            Computation<void> computation({&context});

            auto dim = args_.get_one<int64_t>("--dim");
            auto theta = args_.get_optional<float>("--theta").value_or(100.0f);
            auto num_axes = args_.get_optional<int64_t>("--num_axes").value_or(3);
            auto position_ids = args_.get_one<Computation<Tensor>>("--position_ids", {computation});

            MiniMaxH3VideoRotaryPosEmbed model(dim, theta, num_axes);

            auto result = computation.scope([&](Scope scope) -> std::vector<Tensor> {
                auto [cos, sin] = model.forward(scope, *position_ids);

                return {cos, sin};
            });

            return result;
        }

        if (args_.get(0) == "MiniMaxH3VideoAttention") {
            Computation<void> computation({&context});

            auto dim = args_.get_one<int64_t>("--dim");
            auto heads = args_.get_one<int64_t>("--heads");
            auto dim_head = args_.get_one<int64_t>("--dim_head");
            auto eps = args_.get_optional<float>("--eps").value_or(1e-5f);
            auto bias = args_.get_optional<bool>("--bias").value_or(true);
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3VideoAttention model(dim, heads, dim_head, eps, bias);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            if (args_.get_optional<std::string>("--rotary_cos")) {
                auto cos = args_.get_one<Computation<Tensor>>("--rotary_cos", {computation});
                auto sin = args_.get_one<Computation<Tensor>>("--rotary_sin", {computation});

                auto result = computation.scope([&](Scope scope) -> Tensor {
                    return model.forward(scope, *hidden_states, std::make_pair(*cos, *sin));
                });

                return Computation<Tensor>::all(result);
            }

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3VideoTransformerBlock") {
            Computation<void> computation({&context});

            auto dim = args_.get_one<int64_t>("--dim");
            auto heads = args_.get_one<int64_t>("--heads");
            auto dim_head = args_.get_one<int64_t>("--dim_head");
            auto ffn_mult = args_.get_optional<int64_t>("--ffn_mult").value_or(4);
            auto eps = args_.get_optional<float>("--eps").value_or(1e-5f);
            auto bias = args_.get_optional<bool>("--bias").value_or(true);
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3VideoTransformerBlock model(dim, heads, dim_head, ffn_mult, eps, bias);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            if (args_.get_optional<std::string>("--rotary_cos")) {
                auto cos = args_.get_one<Computation<Tensor>>("--rotary_cos", {computation});
                auto sin = args_.get_one<Computation<Tensor>>("--rotary_sin", {computation});

                auto result = computation.scope([&](Scope scope) -> Tensor {
                    return model.forward(scope, *hidden_states, std::make_pair(*cos, *sin));
                });

                return Computation<Tensor>::all(result);
            }

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3VideoViTDecoder3d") {
            Computation<void> computation({&context});

            auto in_channels = args_.get_optional<int64_t>("--in_channels").value_or(24);
            auto out_channels = args_.get_optional<int64_t>("--out_channels").value_or(3);
            auto patch_size = args_.get_optional<int64_t>("--patch_size").value_or(16);
            auto patch_size_t = args_.get_optional<int64_t>("--patch_size_t").value_or(4);
            auto num_layers = args_.get_optional<int64_t>("--num_layers").value_or(36);
            auto num_attention_heads = args_.get_optional<int64_t>("--num_attention_heads").value_or(32);
            auto attention_head_dim = args_.get_optional<int64_t>("--attention_head_dim").value_or(64);
            auto num_register_tokens = args_.get_optional<int64_t>("--num_register_tokens").value_or(4);
            auto ffn_mult = args_.get_optional<int64_t>("--ffn_mult").value_or(4);
            auto rope_theta = args_.get_optional<float>("--rope_theta").value_or(100.0f);
            auto rope_dim_ratio = args_.get_optional<float>("--rope_dim_ratio").value_or(0.75f);
            auto norm_eps = args_.get_optional<float>("--norm_eps").value_or(1e-5f);
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3VideoViTDecoder3d model(
                in_channels,
                out_channels,
                patch_size,
                patch_size_t,
                num_layers,
                num_attention_heads,
                attention_head_dim,
                num_register_tokens,
                ffn_mult,
                rope_theta,
                rope_dim_ratio,
                norm_eps
            );

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "AutoencoderKLMiniMaxH3_encode") {
            Computation<void> computation({&context});

            auto config = parse_vae_config(args_);
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            auto model = std::make_shared<AutoencoderKLMiniMaxH3>(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model->accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([model, &hidden_states](Scope scope) -> std::vector<Tensor> {
                auto posterior = model->encode(scope, *hidden_states);

                // The moments split: mean / logvar (mode == mean).
                return {posterior.mean(), posterior.logvar()};
            });

            return result;
        }

        if (args_.get(0) == "AutoencoderKLMiniMaxH3_decode") {
            Computation<void> computation({&context});

            auto config = parse_vae_config(args_);
            auto latents = args_.get_one<Computation<Tensor>>("--latents", {computation});

            auto model = std::make_shared<AutoencoderKLMiniMaxH3>(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model->accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([model, &latents](Scope scope) -> Tensor {
                return model->decode(scope, *latents);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3AudioSnake1d") {
            Computation<void> computation({&context});

            auto channels = args_.get_one<int64_t>("--channels");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3AudioSnake1d model(channels);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3AudioSnakeBeta") {
            Computation<void> computation({&context});

            auto channels = args_.get_one<int64_t>("--channels");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3AudioSnakeBeta model(channels);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3AudioLowPassFilter1d") {
            Computation<void> computation({&context});

            auto cutoff = args_.get_one<float>("--cutoff");
            auto half_width = args_.get_one<float>("--half_width");
            auto stride = args_.get_one<int64_t>("--stride");
            auto kernel_size = args_.get_one<int64_t>("--kernel_size");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3AudioLowPassFilter1d model(cutoff, half_width, stride, kernel_size);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3AudioUpSample1d") {
            Computation<void> computation({&context});

            auto ratio = args_.get_one<int64_t>("--ratio");
            auto kernel_size = args_.get_one<int64_t>("--kernel_size");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3AudioUpSample1d model(ratio, kernel_size);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3AudioDownSample1d") {
            Computation<void> computation({&context});

            auto ratio = args_.get_one<int64_t>("--ratio");
            auto kernel_size = args_.get_one<int64_t>("--kernel_size");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3AudioDownSample1d model(ratio, kernel_size);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3AudioActivation1d") {
            Computation<void> computation({&context});

            auto channels = args_.get_one<int64_t>("--channels");
            auto activation = args_.get_one<std::string>("--activation");
            auto ratio = args_.get_optional<int64_t>("--ratio").value_or(2);
            auto kernel_size = args_.get_optional<int64_t>("--kernel_size").value_or(12);
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3AudioActivation1d::Activation kind;

            if (activation == "snake1d")
                kind = MiniMaxH3AudioActivation1d::Activation::Snake1d;
            else if (activation == "snake_beta")
                kind = MiniMaxH3AudioActivation1d::Activation::SnakeBeta;
            else
                throw std::runtime_error("Unknown activation: '" + activation + "'");

            MiniMaxH3AudioActivation1d model(channels, kind, ratio, kernel_size);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3AudioResidualUnit") {
            Computation<void> computation({&context});

            auto dim = args_.get_one<int64_t>("--dim");
            auto dilation = args_.get_one<int64_t>("--dilation");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3AudioResidualUnit model(dim, dilation);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3AudioEncoderBlock") {
            Computation<void> computation({&context});

            auto dim = args_.get_one<int64_t>("--dim");
            auto stride = args_.get_one<int64_t>("--stride");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3AudioEncoderBlock model(dim, stride);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3AudioEncoder") {
            Computation<void> computation({&context});

            auto d_model = args_.get_one<int64_t>("--d_model");
            auto strides = args_.get_many<int64_t>("--strides");
            auto d_latent = args_.get_one<int64_t>("--d_latent");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3AudioEncoder model(d_model, strides, d_latent);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3AudioGeGluMlp") {
            Computation<void> computation({&context});

            auto in_features = args_.get_one<int64_t>("--in_features");
            auto hidden_features = args_.get_one<int64_t>("--hidden_features");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3AudioGeGluMlp model(in_features, hidden_features);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3AudioCausalAttention") {
            Computation<void> computation({&context});

            auto in_dim = args_.get_one<int64_t>("--in_dim");
            auto out_dim = args_.get_one<int64_t>("--out_dim");
            auto num_heads = args_.get_one<int64_t>("--num_heads");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3AudioCausalAttention model(in_dim, out_dim, num_heads);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3AudioAttnProjection") {
            Computation<void> computation({&context});

            auto in_dim = args_.get_one<int64_t>("--in_dim");
            auto out_dim = args_.get_one<int64_t>("--out_dim");
            auto num_heads = args_.get_one<int64_t>("--num_heads");
            auto mlp_ratio = args_.get_optional<int64_t>("--mlp_ratio").value_or(2);
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3AudioAttnProjection model(in_dim, out_dim, num_heads, mlp_ratio);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "AutoencoderKLMiniMaxH3Audio_encode") {
            Computation<void> computation({&context});

            auto config = parse_audio_vae_config(args_);

            auto sample = args_.get_one<Computation<Tensor>>("--sample", {computation});

            auto model = std::make_shared<AutoencoderKLMiniMaxH3Audio>(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model->accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([model, &sample](Scope scope) -> std::vector<Tensor> {
                auto posterior = model->encode(scope, *sample);

                // The two posterior heads: mean / logs (log std).
                return {posterior.mean(), posterior.logs()};
            });

            return result;
        }

        if (args_.get(0) == "AutoencoderKLMiniMaxH3Audio_decode") {
            Computation<void> computation({&context});

            auto config = parse_audio_vae_config(args_);

            auto latents = args_.get_one<Computation<Tensor>>("--latents", {computation});

            auto model = std::make_shared<AutoencoderKLMiniMaxH3Audio>(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model->accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([model, &latents](Scope scope) -> Tensor {
                return model->decode(scope, *latents);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "AutoencoderKLMiniMaxH3Audio_forward") {
            // The reference forward(sample) round trip: encode, take
            // the posterior mode (MiniMax-H3 never samples), decode.
            // One graph, no host-side branching on data.
            Computation<void> computation({&context});

            auto config = parse_audio_vae_config(args_);

            auto sample = args_.get_one<Computation<Tensor>>("--sample", {computation});

            auto model = std::make_shared<AutoencoderKLMiniMaxH3Audio>(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model->accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([model, &sample](Scope scope) -> Tensor {
                auto posterior = model->encode(scope, *sample);

                return model->decode(scope, posterior.mode());
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3AudioAMPBlock") {
            Computation<void> computation({&context});

            auto channels = args_.get_one<int64_t>("--channels");
            auto kernel_size = args_.get_one<int64_t>("--kernel_size");
            auto dilation = args_.get_many<int64_t>("--dilation");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            if (dilation.empty())
                throw std::runtime_error("Missing option: --dilation");

            MiniMaxH3AudioAMPBlock model(channels, kernel_size, dilation);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3AudioBigVGANDecoder") {
            Computation<void> computation({&context});

            auto in_channels = args_.get_one<int64_t>("--in_channels");
            auto upsample_initial_channel = args_.get_one<int64_t>("--upsample_initial_channel");
            auto upsample_rates = args_.get_many<int64_t>("--upsample_rates");
            auto upsample_kernel_sizes = args_.get_many<int64_t>("--upsample_kernel_sizes");
            auto resblock_kernel_sizes = args_.get_many<int64_t>("--resblock_kernel_sizes");

            auto resblock_dilation_sizes = args_.get_one<nlohmann::json>("--resblock_dilation_sizes");

            std::vector<std::vector<int64_t>> dilations;

            for (auto& group : resblock_dilation_sizes)
                dilations.push_back(group.get<std::vector<int64_t>>());

            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            if (upsample_rates.empty() || upsample_kernel_sizes.empty() || resblock_kernel_sizes.empty())
                throw std::runtime_error("Missing option: --upsample_rates / --upsample_kernel_sizes / --resblock_kernel_sizes");

            MiniMaxH3AudioBigVGANDecoder model(
                in_channels,
                upsample_initial_channel,
                upsample_rates,
                upsample_kernel_sizes,
                resblock_kernel_sizes,
                dilations
            );

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }


        if (args_.get(0) == "MiniMaxH3RotaryPosEmbed") {
            Computation<void> computation({&context});

            auto rope_freq_dim = args_.get_optional<int64_t>("--rope_freq_dim").value_or(16);
            auto rope_theta = args_.get_optional<float>("--rope_theta").value_or(10000.0f);
            auto position_ids = args_.get_one<Computation<Tensor>>("--position_ids", {computation});

            auto result = computation.scope([rope_freq_dim, rope_theta, &position_ids](Scope scope) -> std::vector<Tensor> {
                MiniMaxH3RotaryPosEmbed rope(rope_freq_dim, rope_theta);

                auto [cos, sin] = rope.forward(scope, *position_ids);

                return {cos, sin};
            });

            return result;
        }

        if (args_.get(0) == "MiniMaxH3AdaLayerNormModulation") {
            Computation<void> computation({&context});

            auto time_embed_dim = args_.get_one<int64_t>("--time_embed_dim");
            auto hidden_size = args_.get_one<int64_t>("--hidden_size");
            auto temb = args_.get_one<Computation<Tensor>>("--temb", {computation});

            MiniMaxH3AdaLayerNormModulation model(time_embed_dim, hidden_size);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> std::vector<Tensor> {
                auto modulation = model.forward(scope, *temb);

                return {modulation[0], modulation[1], modulation[2], modulation[3], modulation[4], modulation[5]};
            });

            return result;
        }

        if (args_.get(0) == "MiniMaxH3AdaLayerNormOut") {
            Computation<void> computation({&context});

            auto hidden_size = args_.get_one<int64_t>("--hidden_size");
            auto time_embed_dim = args_.get_one<int64_t>("--time_embed_dim");
            auto eps = args_.get_one<float>("--eps");

            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});
            auto temb = args_.get_one<Computation<Tensor>>("--temb", {computation});
            auto timestep_indices = args_.get_one<Computation<Tensor>>("--timestep_indices", {computation});

            MiniMaxH3AdaLayerNormOut model(hidden_size, time_embed_dim, eps);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states, *temb, *timestep_indices);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3Attention") {
            Computation<void> computation({&context});

            auto hidden_size = args_.get_one<int64_t>("--hidden_size");
            auto heads = args_.get_one<int64_t>("--heads");
            auto dim_head = args_.get_one<int64_t>("--dim_head");
            auto qk_norm_eps = args_.get_optional<float>("--qk_norm_eps").value_or(1e-5f);

            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3Attention model(hidden_size, heads, dim_head, qk_norm_eps);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            if (args_.get_optional<std::string>("--rotary_cos")) {
                auto cos = args_.get_one<Computation<Tensor>>("--rotary_cos", {computation});
                auto sin = args_.get_one<Computation<Tensor>>("--rotary_sin", {computation});

                auto result = computation.scope([&](Scope scope) -> Tensor {
                    return model.forward(scope, *hidden_states, std::make_pair(*cos, *sin));
                });

                return Computation<Tensor>::all(result);
            }

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3TokenRefinerBlock") {
            Computation<void> computation({&context});

            auto config = parse_transformer_config(args_);
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3TokenRefinerBlock model(
                config.hidden_size,
                config.num_attention_heads,
                config.attention_head_dim,
                config.ffn_dim,
                config.norm_eps,
                config.qk_norm_eps
            );

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3TokenRefiner") {
            Computation<void> computation({&context});

            auto config = parse_transformer_config(args_);
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            MiniMaxH3TokenRefiner model(
                config.hidden_size,
                config.num_attention_heads,
                config.attention_head_dim,
                config.ffn_dim,
                config.num_refiner_layers,
                config.norm_eps,
                config.qk_norm_eps,
                config.final_norm_eps
            );

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3TransformerBlock") {
            Computation<void> computation({&context});

            auto config = parse_transformer_config(args_);

            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});
            auto temb = args_.get_one<Computation<Tensor>>("--temb", {computation});
            auto adaln_indices = args_.get_one<Computation<Tensor>>("--adaln_indices", {computation});
            auto rotary_cos = args_.get_one<Computation<Tensor>>("--rotary_cos", {computation});
            auto rotary_sin = args_.get_one<Computation<Tensor>>("--rotary_sin", {computation});

            MiniMaxH3TransformerBlock model(
                config.hidden_size,
                config.num_attention_heads,
                config.attention_head_dim,
                config.ffn_dim,
                config.time_embed_dim,
                config.norm_eps,
                config.qk_norm_eps
            );

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states, *temb, *adaln_indices, std::make_pair(*rotary_cos, *rotary_sin));
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3Transformer3DModel") {
            Computation<void> computation({&context});

            auto config = parse_transformer_config(args_);
            auto dtypes = parse_param_dtypes(args_);

            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});
            auto audio_hidden_states = args_.get_one<Computation<Tensor>>("--audio_hidden_states", {computation});
            auto encoder_hidden_states = args_.get_one<Computation<Tensor>>("--encoder_hidden_states", {computation});
            auto timestep = args_.get_one<Computation<Tensor>>("--timestep", {computation});
            auto timestep_indices = args_.get_one<Computation<Tensor>>("--timestep_indices", {computation});
            auto token_tags = args_.get_one<Computation<Tensor>>("--token_tags", {computation});
            auto position_ids = args_.get_one<Computation<Tensor>>("--position_ids", {computation});
            auto video_indices = args_.get_one<Computation<Tensor>>("--video_indices", {computation});
            auto audio_indices = args_.get_one<Computation<Tensor>>("--audio_indices", {computation});
            auto text_indices = args_.get_one<Computation<Tensor>>("--text_indices", {computation});

            auto model = std::make_shared<MiniMaxH3Transformer3DModel>(config, dtypes);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model->accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([model, &hidden_states, &audio_hidden_states, &encoder_hidden_states,
                                             &timestep, &timestep_indices, &token_tags, &position_ids,
                                             &video_indices, &audio_indices, &text_indices](Scope scope) -> std::vector<Tensor> {
                auto [video_output, audio_output] = model->forward(
                    scope,
                    *hidden_states,
                    *audio_hidden_states,
                    *encoder_hidden_states,
                    *timestep,
                    *timestep_indices,
                    *token_tags,
                    *position_ids,
                    *video_indices,
                    *audio_indices,
                    *text_indices
                );

                return {video_output, audio_output};
            });

            return result;
        }
        if (args_.get(0) == "Qwen3VLTextRotaryEmbedding") {
            Computation<void> computation({&context});

            auto head_dim = args_.get_one<int64_t>("--head_dim");
            auto rope_theta = args_.get_optional<float>("--rope_theta").value_or(5000000.0f);
            auto mrope_section = args_.get_many<int64_t>("--mrope_section");

            auto x = args_.get_one<Computation<Tensor>>("--x", {computation});
            auto position_ids = args_.get_one<Computation<Tensor>>("--position_ids", {computation, Tensor::DType<int32_t>::value});

            if (mrope_section.size() != 3)
                throw std::runtime_error("--mrope_section must have three (t, h, w) entries");

            Qwen3VLTextRotaryEmbedding model(head_dim, rope_theta, mrope_section);

            auto result = computation.scope([&](Scope scope) -> std::vector<Tensor> {
                auto [cosines, sines] = model.forward(scope, *x, *position_ids);
                return {cosines, sines};
            });

            return result;
        }

        if (args_.get(0) == "Qwen3VLTextRMSNorm") {
            Computation<void> computation({&context});

            auto hidden_size = args_.get_one<int64_t>("--hidden_size");
            auto eps = args_.get_optional<float>("--eps").value_or(1e-06f);

            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            Qwen3VLTextRMSNorm model(hidden_size, eps);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3VLTextMLP") {
            Computation<void> computation({&context});

            auto hidden_size = args_.get_one<int64_t>("--hidden_size");
            auto intermediate_size = args_.get_one<int64_t>("--intermediate_size");

            Qwen3VLTextConfig config;
            config.hidden_size = hidden_size;
            config.intermediate_size = intermediate_size;

            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            Qwen3VLTextMLP model(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3VLTextAttention") {
            Computation<void> computation({&context});

            Qwen3VLTextConfig config;
            config.hidden_size = args_.get_one<int64_t>("--hidden_size");
            config.num_attention_heads = args_.get_one<int64_t>("--num_attention_heads");
            config.num_key_value_heads = args_.get_one<int64_t>("--num_key_value_heads");
            config.head_dim = args_.get_one<int64_t>("--head_dim");
            config.rms_norm_eps = args_.get_optional<float>("--rms_norm_eps").value_or(1e-06f);
            config.attention_bias = args_.get_optional<bool>("--attention_bias").value_or(false);

            auto layer_idx = args_.get_one<int>("--layer_idx");

            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});
            auto rotary_cos = args_.get_one<Computation<Tensor>>("--rotary_cos", {computation});
            auto rotary_sin = args_.get_one<Computation<Tensor>>("--rotary_sin", {computation});

            Qwen3VLTextAttention<ScaledDotProductAttention<FlashAttentionOp>> model(config, layer_idx);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto seq_len = (*hidden_states).shape()[1];

            auto result = computation.scope([&](Scope scope) -> Tensor {
                // The reference's no-padding causal mask.
                auto mask = create_qwen3vl_text_causal_mask(scope, seq_len);
                return model.forward(scope, *hidden_states, {*rotary_cos, *rotary_sin}, mask);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3VLTextDecoderLayer") {
            Computation<void> computation({&context});

            Qwen3VLTextConfig config;
            config.hidden_size = args_.get_one<int64_t>("--hidden_size");
            config.intermediate_size = args_.get_one<int64_t>("--intermediate_size");
            config.num_attention_heads = args_.get_one<int64_t>("--num_attention_heads");
            config.num_key_value_heads = args_.get_one<int64_t>("--num_key_value_heads");
            config.head_dim = args_.get_one<int64_t>("--head_dim");
            config.rms_norm_eps = args_.get_optional<float>("--rms_norm_eps").value_or(1e-06f);
            config.attention_bias = args_.get_optional<bool>("--attention_bias").value_or(false);

            auto layer_idx = args_.get_one<int>("--layer_idx");

            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});
            auto rotary_cos = args_.get_one<Computation<Tensor>>("--rotary_cos", {computation});
            auto rotary_sin = args_.get_one<Computation<Tensor>>("--rotary_sin", {computation});

            Qwen3VLTextDecoderLayer model(config, layer_idx);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto seq_len = (*hidden_states).shape()[1];

            auto result = computation.scope([&](Scope scope) -> Tensor {
                // The reference's no-padding causal mask.
                auto mask = create_qwen3vl_text_causal_mask(scope, seq_len);
                return model.forward(scope, *hidden_states, {*rotary_cos, *rotary_sin}, mask);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3VLTextModel") {
            Computation<void> computation({&context});

            Qwen3VLTextConfig config;
            config.vocab_size = args_.get_one<int64_t>("--vocab_size");
            config.hidden_size = args_.get_one<int64_t>("--hidden_size");
            config.intermediate_size = args_.get_one<int64_t>("--intermediate_size");
            config.num_hidden_layers = args_.get_one<int64_t>("--num_hidden_layers");
            config.num_attention_heads = args_.get_one<int64_t>("--num_attention_heads");
            config.num_key_value_heads = args_.get_one<int64_t>("--num_key_value_heads");
            config.head_dim = args_.get_one<int64_t>("--head_dim");
            config.rope_theta = args_.get_optional<float>("--rope_theta").value_or(5000000.0f);
            config.rms_norm_eps = args_.get_optional<float>("--rms_norm_eps").value_or(1e-06f);
            config.attention_bias = args_.get_optional<bool>("--attention_bias").value_or(false);

            if (auto value = args_.get_optional<int64_t>("--pad_token_id"))
                config.pad_token_id = *value;

            if (auto section = args_.get_many<int64_t>("--mrope_section"); !section.empty())
                config.mrope_section = std::move(section);

            auto input_ids = args_.get_optional<Computation<Tensor>>("--input_ids", {computation, Tensor::DType<int32_t>::value});
            auto inputs_embeds = args_.get_optional<Computation<Tensor>>("--inputs_embeds", {computation});
            auto position_ids = args_.get_optional<Computation<Tensor>>("--position_ids", {computation, Tensor::DType<int32_t>::value});
            auto attention_mask = args_.get_optional<Computation<Tensor>>("--attention_mask", {computation});
            auto visual_positions = args_.get_optional<Computation<Tensor>>("--visual_positions", {computation, Tensor::DType<int32_t>::value});
            auto deepstack_embeds = args_.get_many<Computation<Tensor>>("--deepstack_embed", {computation});
            auto extract_layer_hidden_states = args_.get_many<size_t>("--extract_layer_hidden_state");

            Qwen3VLTextModel model(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> std::vector<Tensor> {
                std::map<size_t, Tensor> extract_hidden_states;

                for (auto& idx : extract_layer_hidden_states)
                    extract_hidden_states[idx] = Tensor();

                std::vector<Tensor> deepstack;

                for (auto& embed : deepstack_embeds)
                    deepstack.push_back(*embed);

                auto output = model.forward(
                    scope,
                    input_ids ? std::make_optional(**input_ids) : std::nullopt,
                    inputs_embeds ? std::make_optional(**inputs_embeds) : std::nullopt,
                    position_ids ? std::make_optional(**position_ids) : std::nullopt,
                    attention_mask ? std::make_optional(**attention_mask) : std::nullopt,
                    visual_positions ? std::make_optional(**visual_positions) : std::nullopt,
                    deepstack,
                    extract_layer_hidden_states.empty() ? nullptr : &extract_hidden_states);

                if (!extract_layer_hidden_states.empty()) {
                    std::vector<Tensor> hidden_states;

                    for (auto& [_, tensor] : extract_hidden_states)
                        hidden_states.push_back(tensor);

                    return hidden_states;
                }

                return {output};
            });

            return result;
        }

        if (args_.get(0) == "Qwen3VLVisionInterp") {
            Computation<void> computation({&context});

            auto grid_thw = parse_grid_thw(args_.get_many<int64_t>("--grid_thw"), "--grid_thw");
            auto num_grid_per_side = args_.get_one<int64_t>("--num_grid_per_side");
            auto spatial_merge_size = args_.get_one<int64_t>("--spatial_merge_size");

            auto [indices, weights] = qwen3vl_vision::interpolation_indices_and_weights(grid_thw, num_grid_per_side, spatial_merge_size);

            auto num_patches = (int64_t)indices.size() / 4;

            auto result = computation.scope([&](Scope scope) -> std::vector<Tensor> {
                return {
                    scope.context().create<int32_t>({num_patches, 4}, [indices](std::mt19937&) { return indices; }),
                    scope.context().create<float>({num_patches, 4}, [weights](std::mt19937&) { return weights; }),
                };
            });

            return result;
        }

        if (args_.get(0) == "Qwen3VLVisionRotaryEmbedding") {
            Computation<void> computation({&context});

            Qwen3VLVisionConfig config;
            config.hidden_size = args_.get_one<int64_t>("--vision_hidden_size");
            config.num_heads = args_.get_one<int64_t>("--vision_num_heads");
            config.rope_theta = args_.get_optional<float>("--vision_rope_theta").value_or(10000.0f);

            auto x = args_.get_one<Computation<Tensor>>("--x", {computation});
            auto position_ids = args_.get_one<Computation<Tensor>>("--position_ids", {computation, Tensor::DType<int32_t>::value});

            Qwen3VLVisionRotaryEmbedding model(config);

            auto result = computation.scope([&](Scope scope) -> std::vector<Tensor> {
                auto [cosines, sines] = model.forward(scope, *x, *position_ids);
                return {cosines, sines};
            });

            return result;
        }

        if (args_.get(0) == "Qwen3VLVisionMLP") {
            Computation<void> computation({&context});

            Qwen3VLVisionConfig config;
            config.hidden_size = args_.get_one<int64_t>("--vision_hidden_size");
            config.intermediate_size = args_.get_one<int64_t>("--vision_intermediate_size");

            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            Qwen3VLVisionMLP model(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3VLVisionPatchEmbed") {
            Computation<void> computation({&context});

            Qwen3VLVisionConfig config;
            config.in_channels = args_.get_one<int64_t>("--vision_in_channels");
            config.temporal_patch_size = args_.get_one<int64_t>("--vision_temporal_patch_size");
            config.patch_size = args_.get_one<int64_t>("--vision_patch_size");
            config.hidden_size = args_.get_one<int64_t>("--vision_hidden_size");

            auto x = args_.get_one<Computation<Tensor>>("--x", {computation});

            Qwen3VLVisionPatchEmbed model(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *x);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3VLVisionPatchMerger") {
            Computation<void> computation({&context});

            Qwen3VLVisionConfig config;
            config.hidden_size = args_.get_one<int64_t>("--vision_hidden_size");
            config.spatial_merge_size = args_.get_optional<int64_t>("--vision_spatial_merge_size").value_or(2);
            config.out_hidden_size = args_.get_one<int64_t>("--vision_out_hidden_size");

            auto use_postshuffle_norm = args_.get_optional<bool>("--use_postshuffle_norm").value_or(false);

            auto x = args_.get_one<Computation<Tensor>>("--x", {computation});

            Qwen3VLVisionPatchMerger model(config, use_postshuffle_norm);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *x);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3VLVisionAttention") {
            Computation<void> computation({&context});

            Qwen3VLVisionConfig config;
            config.hidden_size = args_.get_one<int64_t>("--vision_hidden_size");
            config.num_heads = args_.get_one<int64_t>("--vision_num_heads");

            auto x = args_.get_one<Computation<Tensor>>("--x", {computation});
            auto cu_seqlens = args_.get_many<int32_t>("--cu_seqlen");
            auto rotary_cos = args_.get_one<Computation<Tensor>>("--rotary_cos", {computation});
            auto rotary_sin = args_.get_one<Computation<Tensor>>("--rotary_sin", {computation});

            Qwen3VLVisionAttention model(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *x, cu_seqlens, {*rotary_cos, *rotary_sin});
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3VLVisionBlock") {
            Computation<void> computation({&context});

            Qwen3VLVisionConfig config = parse_vision_config(args_);

            auto x = args_.get_one<Computation<Tensor>>("--x", {computation});
            auto cu_seqlens = args_.get_many<int32_t>("--cu_seqlen");
            auto rotary_cos = args_.get_one<Computation<Tensor>>("--rotary_cos", {computation});
            auto rotary_sin = args_.get_one<Computation<Tensor>>("--rotary_sin", {computation});

            Qwen3VLVisionBlock model(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *x, cu_seqlens, {*rotary_cos, *rotary_sin});
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3VLVisionModel") {
            Computation<void> computation({&context});

            Qwen3VLVisionConfig config = parse_vision_config(args_);

            auto pixel_values = args_.get_one<Computation<Tensor>>("--pixel_values", {computation});
            auto grid_thw = parse_grid_thw(args_.get_many<int64_t>("--grid_thw"), "--grid_thw");

            Qwen3VLVisionModel model(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> std::vector<Tensor> {
                auto output = model.forward(scope, *pixel_values, grid_thw);

                std::vector<Tensor> outputs;
                outputs.push_back(output.hidden_states);
                outputs.push_back(output.pooler_output);

                for (auto& feature : output.deepstack_features)
                    outputs.push_back(feature);

                return outputs;
            });

            return result;
        }

        if (args_.get(0) == "Qwen3VLGetRoPEIndex") {
            Computation<void> computation({&context});

            auto input_ids = args_.get_many<int32_t>("--input_id");
            auto mm_token_type_ids = args_.get_many<int32_t>("--mm_token_type");
            auto batch_size = args_.get_one<int64_t>("--batch_size");
            auto seq_len = args_.get_one<int64_t>("--seq_len");
            auto image_grid_thw = parse_grid_thw(args_.get_many<int64_t>("--image_grid"), "--image_grid");
            auto video_grid_thw = parse_grid_thw(args_.get_many<int64_t>("--video_grid"), "--video_grid");
            auto spatial_merge_size = args_.get_one<int64_t>("--spatial_merge_size");
            auto attention_mask = args_.get_many<int32_t>("--attention_mask");

            auto [position_ids, mrope_position_deltas] = Qwen3VLModel::get_rope_index(
                input_ids,
                mm_token_type_ids,
                batch_size,
                seq_len,
                image_grid_thw,
                video_grid_thw,
                spatial_merge_size,
                attention_mask
            );

            auto result = computation.scope([&](Scope scope) -> std::vector<Tensor> {
                return {
                    scope.context().create<int64_t>({3, batch_size, seq_len}, [position_ids](std::mt19937&) { return position_ids; }),
                    scope.context().create<int64_t>({batch_size}, [mrope_position_deltas](std::mt19937&) { return mrope_position_deltas; }),
                };
            });

            return result;
        }

        if (args_.get(0) == "Qwen3VLModel") {
            Computation<void> computation({&context});

            Qwen3VLTextConfig text_config;
            text_config.vocab_size = args_.get_one<int64_t>("--vocab_size");
            text_config.hidden_size = args_.get_one<int64_t>("--hidden_size");
            text_config.intermediate_size = args_.get_one<int64_t>("--intermediate_size");
            text_config.num_hidden_layers = args_.get_one<int64_t>("--num_hidden_layers");
            text_config.num_attention_heads = args_.get_one<int64_t>("--num_attention_heads");
            text_config.num_key_value_heads = args_.get_one<int64_t>("--num_key_value_heads");
            text_config.head_dim = args_.get_one<int64_t>("--head_dim");
            text_config.rope_theta = args_.get_optional<float>("--rope_theta").value_or(5000000.0f);
            text_config.rms_norm_eps = args_.get_optional<float>("--rms_norm_eps").value_or(1e-06f);
            text_config.attention_bias = args_.get_optional<bool>("--attention_bias").value_or(false);

            if (auto value = args_.get_optional<int64_t>("--pad_token_id"))
                text_config.pad_token_id = *value;

            if (auto section = args_.get_many<int64_t>("--mrope_section"); !section.empty())
                text_config.mrope_section = std::move(section);

            Qwen3VLVisionConfig vision_config = parse_vision_config(args_);

            auto input_ids = args_.get_one<Computation<Tensor>>("--input_ids", {computation, Tensor::DType<int32_t>::value});
            auto attention_mask = args_.get_one<Computation<Tensor>>("--attention_mask", {computation});
            auto position_ids = args_.get_optional<Computation<Tensor>>("--position_ids", {computation, Tensor::DType<int32_t>::value});
            auto pixel_values = args_.get_optional<Computation<Tensor>>("--pixel_values", {computation});
            auto image_grid_thw = parse_grid_thw(args_.get_many<int64_t>("--image_grid"), "--image_grid");
            auto image_positions = args_.get_many<int32_t>("--image_position");
            auto pixel_values_videos = args_.get_optional<Computation<Tensor>>("--pixel_values_videos", {computation});
            auto video_grid_thw = parse_grid_thw(args_.get_many<int64_t>("--video_grid"), "--video_grid");
            auto video_positions = args_.get_many<int32_t>("--video_position");
            auto extract_layer_hidden_states = args_.get_many<size_t>("--extract_layer_hidden_state");

            Qwen3VLModel model(text_config, vision_config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> std::vector<Tensor> {
                std::map<size_t, Tensor> extract_hidden_states;

                for (auto& idx : extract_layer_hidden_states)
                    extract_hidden_states[idx] = Tensor();

                auto output = model.forward(
                    scope,
                    *input_ids,
                    *attention_mask,
                    position_ids ? std::make_optional(**position_ids) : std::nullopt,
                    pixel_values ? std::make_optional(**pixel_values) : std::nullopt,
                    image_grid_thw,
                    image_positions,
                    pixel_values_videos ? std::make_optional(**pixel_values_videos) : std::nullopt,
                    video_grid_thw,
                    video_positions,
                    extract_layer_hidden_states.empty() ? nullptr : &extract_hidden_states);

                if (!extract_layer_hidden_states.empty()) {
                    std::vector<Tensor> hidden_states;

                    for (auto& [_, tensor] : extract_hidden_states)
                        hidden_states.push_back(tensor);

                    return hidden_states;
                }

                return {output};
            });

            return result;
        }

        if (args_.get(0) == "Qwen3VLForConditionalGeneration") {
            Computation<void> computation({&context});

            Qwen3VLTextConfig text_config;
            text_config.vocab_size = args_.get_one<int64_t>("--vocab_size");
            text_config.hidden_size = args_.get_one<int64_t>("--hidden_size");
            text_config.intermediate_size = args_.get_one<int64_t>("--intermediate_size");
            text_config.num_hidden_layers = args_.get_one<int64_t>("--num_hidden_layers");
            text_config.num_attention_heads = args_.get_one<int64_t>("--num_attention_heads");
            text_config.num_key_value_heads = args_.get_one<int64_t>("--num_key_value_heads");
            text_config.head_dim = args_.get_one<int64_t>("--head_dim");
            text_config.rope_theta = args_.get_optional<float>("--rope_theta").value_or(5000000.0f);
            text_config.rms_norm_eps = args_.get_optional<float>("--rms_norm_eps").value_or(1e-06f);
            text_config.attention_bias = args_.get_optional<bool>("--attention_bias").value_or(false);

            if (auto value = args_.get_optional<int64_t>("--pad_token_id"))
                text_config.pad_token_id = *value;

            if (auto section = args_.get_many<int64_t>("--mrope_section"); !section.empty())
                text_config.mrope_section = std::move(section);

            Qwen3VLVisionConfig vision_config = parse_vision_config(args_);

            auto input_ids = args_.get_one<Computation<Tensor>>("--input_ids", {computation, Tensor::DType<int32_t>::value});
            auto attention_mask = args_.get_one<Computation<Tensor>>("--attention_mask", {computation});
            auto position_ids = args_.get_optional<Computation<Tensor>>("--position_ids", {computation, Tensor::DType<int32_t>::value});
            auto pixel_values = args_.get_optional<Computation<Tensor>>("--pixel_values", {computation});
            auto image_grid_thw = parse_grid_thw(args_.get_many<int64_t>("--image_grid"), "--image_grid");
            auto image_positions = args_.get_many<int32_t>("--image_position");

            Qwen3VLForConditionalGeneration model(text_config, vision_config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> std::vector<Tensor> {
                auto output = model.model().forward(
                    scope,
                    *input_ids,
                    *attention_mask,
                    position_ids ? std::make_optional(**position_ids) : std::nullopt,
                    pixel_values ? std::make_optional(**pixel_values) : std::nullopt,
                    image_grid_thw,
                    image_positions,
                    std::nullopt,
                    {},
                    {},
                    nullptr);

                return {output};
            });

            return result;
        }

        if (args_.get(0) == "Qwen3VLImageProcessorSmartResize") {
            Computation<void> computation({&context});

            auto heights = args_.get_many<int64_t>("--height");
            auto widths = args_.get_many<int64_t>("--width");

            if (heights.size() != widths.size() || heights.empty())
                throw std::runtime_error("Expected paired --height / --width values");

            const int64_t factor = args_.get_optional<int64_t>("--factor").value_or(32);
            const int64_t min_pixels = args_.get_optional<int64_t>("--min_pixels").value_or(65536);
            const int64_t max_pixels = args_.get_optional<int64_t>("--max_pixels").value_or(16777216);

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return scope.context().create<int64_t>({static_cast<int64_t>(heights.size()), 2}, [heights, widths, factor, min_pixels, max_pixels](std::mt19937&) {
                    std::vector<int64_t> values;
                    values.reserve(heights.size() * 2);

                    for (size_t i = 0; i < heights.size(); ++i) {
                        auto [h, w] = Qwen3VLImageProcessor::smart_resize(heights[i], widths[i], factor, min_pixels, max_pixels);
                        values.push_back(h);
                        values.push_back(w);
                    }

                    return values;
                });
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3VLImageProcessorSmartResizeVideo") {
            Computation<void> computation({&context});

            auto num_frames = args_.get_many<int64_t>("--num_frames");
            auto heights = args_.get_many<int64_t>("--height");
            auto widths = args_.get_many<int64_t>("--width");

            if (num_frames.size() != heights.size() || heights.size() != widths.size() || num_frames.empty())
                throw std::runtime_error("Expected paired --num_frames / --height / --width values");

            const int64_t temporal_factor = args_.get_optional<int64_t>("--temporal_factor").value_or(2);
            const int64_t factor = args_.get_optional<int64_t>("--factor").value_or(32);
            const int64_t min_pixels = args_.get_optional<int64_t>("--min_pixels").value_or(128 * 32 * 32);
            const int64_t max_pixels = args_.get_optional<int64_t>("--max_pixels").value_or(32 * 32 * 768);

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return scope.context().create<int64_t>({static_cast<int64_t>(num_frames.size()), 2}, [num_frames, heights, widths, temporal_factor, factor, min_pixels, max_pixels](std::mt19937&) {
                    std::vector<int64_t> values;
                    values.reserve(num_frames.size() * 2);

                    for (size_t i = 0; i < num_frames.size(); ++i) {
                        auto [h, w] = Qwen3VLImageProcessor::smart_resize_video(
                            num_frames[i],
                            heights[i],
                            widths[i],
                            temporal_factor,
                            factor,
                            min_pixels,
                            max_pixels);

                        values.push_back(h);
                        values.push_back(w);
                    }

                    return values;
                });
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3VLImageProcessorPreprocess") {
            Computation<void> computation({&context});

            auto images = args_.get_many<Image>("--image");

            if (images.empty())
                throw std::runtime_error("Expected at least one --image");

            auto config = parse_image_processor_config(args_);
            auto input = Qwen3VLImageProcessor::preprocess_images(images, config);

            const int64_t dim = 3 * config.temporal_patch_size * config.patch_size * config.patch_size;

            auto result = computation.scope([&](Scope scope) -> std::vector<Tensor> {
                return {
                    scope.context().create<float>(
                        {static_cast<int64_t>(input.pixel_values.size() / dim), dim},
                        [pixel_values = input.pixel_values](std::mt19937&) { return pixel_values; }),
                    scope.context().create<int64_t>({static_cast<int64_t>(input.grid_thw.size()), 3}, [grid = input.grid_thw](std::mt19937&) {
                        std::vector<int64_t> values;
                        values.reserve(grid.size() * 3);

                        for (auto& g : grid) {
                            values.push_back(g[0]);
                            values.push_back(g[1]);
                            values.push_back(g[2]);
                        }

                        return values;
                    }),
                };
            });

            return result;
        }

        if (args_.get(0) == "Qwen3VLImageProcessorPreprocessVideo") {
            Computation<void> computation({&context});

            auto frames = args_.get_many<Image>("--frame");

            if (frames.empty())
                throw std::runtime_error("Expected at least one --frame");

            auto config = parse_image_processor_config(args_);
            auto input = Qwen3VLImageProcessor::preprocess_video(frames, config);

            const int64_t dim = 3 * config.temporal_patch_size * config.patch_size * config.patch_size;

            auto result = computation.scope([&](Scope scope) -> std::vector<Tensor> {
                return {
                    scope.context().create<float>(
                        {static_cast<int64_t>(input.pixel_values.size() / dim), dim},
                        [pixel_values = input.pixel_values](std::mt19937&) { return pixel_values; }),
                    scope.context().create<int64_t>({3}, [grid = input.grid_thw[0]](std::mt19937&) {
                        return std::vector<int64_t>{grid[0], grid[1], grid[2]};
                    }),
                };
            });

            return result;
        }

        if (args_.get(0) == "Qwen3VLImageProcessorMmTokenTypes") {
            Computation<void> computation({&context});

            auto token_ids = args_.get_many<int32_t>("--token_id");
            const int32_t image_token_id = args_.get_one<int32_t>("--image_token_id");
            const int32_t video_token_id = args_.get_one<int32_t>("--video_token_id");

            if (token_ids.empty())
                throw std::runtime_error("Expected at least one --token_id");

            auto mm_token_type_ids = Qwen3VLImageProcessor::create_mm_token_type_ids(token_ids, image_token_id, video_token_id);

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return scope.context().create<int32_t>({static_cast<int64_t>(mm_token_type_ids.size())}, [mm_token_type_ids](std::mt19937&) { return mm_token_type_ids; });
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3Pipeline") {
            Computation<void> computation({&context});

            // Component configs.
            auto transformer_config = parse_transformer_config(args_);
            auto dtypes = parse_param_dtypes(args_);
            auto vae_config = parse_vae_config(args_);
            auto audio_vae_config = parse_audio_vae_config(args_);

            Qwen3VLTextConfig text_config;
            text_config.vocab_size = args_.get_one<int64_t>("--vocab_size");
            text_config.hidden_size = args_.get_one<int64_t>("--hidden_size");
            text_config.intermediate_size = args_.get_one<int64_t>("--intermediate_size");
            text_config.num_hidden_layers = args_.get_one<int64_t>("--num_hidden_layers");
            text_config.num_attention_heads = args_.get_one<int64_t>("--num_attention_heads");
            text_config.num_key_value_heads = args_.get_one<int64_t>("--num_key_value_heads");
            text_config.head_dim = args_.get_one<int64_t>("--head_dim");
            text_config.rope_theta = args_.get_optional<float>("--rope_theta").value_or(5000000.0f);
            text_config.rms_norm_eps = args_.get_optional<float>("--rms_norm_eps").value_or(1e-06f);
            text_config.attention_bias = args_.get_optional<bool>("--attention_bias").value_or(false);
            if (auto value = args_.get_optional<int64_t>("--pad_token_id"))
                text_config.pad_token_id = *value;
            if (auto section = args_.get_many<int64_t>("--mrope_section"); !section.empty())
                text_config.mrope_section = std::move(section);
            Qwen3VLVisionConfig vision_config = parse_vision_config(args_);
            auto image_processor_config = parse_image_processor_config(args_);

            // Construct the components.
            auto transformer = std::make_unique<MiniMaxH3Transformer3DModel>(transformer_config, dtypes);
            auto vae = std::make_unique<AutoencoderKLMiniMaxH3>(vae_config);
            auto audio_vae = std::make_unique<AutoencoderKLMiniMaxH3Audio>(audio_vae_config);
            auto text_encoder = std::make_unique<Qwen3VLForConditionalGeneration>(text_config, vision_config);

            // Load the weights.
            {
                CreateParametersVisitor create_parameters(context, args_, "transformer");
                RethrowVisitor visitor(create_parameters);
                transformer->accept(visitor);
                visitor.rethrow();
            }
            {
                CreateParametersVisitor create_parameters(context, args_, "vae");
                RethrowVisitor visitor(create_parameters);
                vae->accept(visitor);
                visitor.rethrow();
            }
            {
                CreateParametersVisitor create_parameters(context, args_, "audio_vae");
                RethrowVisitor visitor(create_parameters);
                audio_vae->accept(visitor);
                visitor.rethrow();
            }
            {
                CreateParametersVisitor create_parameters(context, args_, "text_encoder");
                RethrowVisitor visitor(create_parameters);
                text_encoder->accept(visitor);
                visitor.rethrow();
            }

            // The `ref2va` denoiser's transformer, the released
            // checkpoint's transformer_ref/ partition: constructed
            // and loaded only when --transformer_ref is given (a
            // ref2va request requires it; the t2va / fl2va ones
            // never touch it).
            std::optional<MiniMaxH3Transformer3DModel> transformer_ref;
            if (args_.get_optional<bool>("--transformer_ref")) {
                auto ref = std::make_unique<MiniMaxH3Transformer3DModel>(transformer_config, dtypes);

                CreateParametersVisitor create_parameters(context, args_, "transformer_ref");
                RethrowVisitor visitor(create_parameters);
                ref->accept(visitor);
                visitor.rethrow();

                transformer_ref = std::move(*ref);
            }

            // Load the tokenizer.
            auto tokenizer = Qwen2TokenizerFast::from_pretrained(args_.get_one<std::string>("--tokenizer_dir"));

            // The options.
            MiniMaxH3Pipeline::GenerationOptions options;
            options.prompt = args_.get_one<std::string>("--prompt");
            options.height = args_.get_optional<int64_t>("--height").value_or(0);
            options.width = args_.get_optional<int64_t>("--width").value_or(0);
            options.num_frames = args_.get_one<int64_t>("--num_frames");
            options.num_inference_steps = args_.get_one<int64_t>("--num_inference_steps");
            options.latents = args_.get_optional<Computation<Tensor>>("--latents", {computation});
            options.audio_latents = args_.get_optional<Computation<Tensor>>("--audio_latents", {computation});
            options.flow_shift = args_.get_optional<float>("--flow_shift");
            options.audio_flow_shift = args_.get_optional<float>("--audio_flow_shift");

            // The fl2va inputs (optional; the t2va request carries
            // none). The keyframe images load from files on the host,
            // the condition latents and their noise ride the graph.
            if (auto image = args_.get_optional<Image>("--image"))
                options.image = std::move(*image);
            if (auto image = args_.get_optional<Image>("--last_image"))
                options.last_image = std::move(*image);
            options.condition_latents = args_.get_many<Computation<Tensor>>("--condition_latent", {computation});
            options.condition_noise = args_.get_many<Computation<Tensor>>("--condition_noise", {computation});
            options.output_prompt_embeds = args_.get_optional<bool>("--output_prompt_embeds").value_or(false);

            // The `ref2va` references (optional; the t2va / fl2va
            // requests carry none), the in-memory values the
            // reference dataclasses hold.
            for (auto& reference : args_.get_many<std::string>("--reference"))
                options.references.push_back(parse_reference(reference));


            // The construction parameters (the released defaults unless
            // overridden).
            auto canvas_short_edge = args_.get_optional<int64_t>("--canvas_short_edge").value_or(768);
            auto canvas_max_pixels = args_.get_optional<int64_t>("--canvas_max_pixels").value_or(768 * 1344);
            auto text_encoder_layer = args_.get_optional<int64_t>("--text_encoder_layer").value_or(50);
            auto fps = args_.get_optional<float>("--fps").value_or(24.0f);
            auto min_duration = args_.get_optional<float>("--min_duration").value_or(5.0f);
            auto max_duration = args_.get_optional<float>("--max_duration").value_or(15.0f);
            auto reference_image_short_edge = args_.get_optional<int64_t>("--reference_image_short_edge").value_or(2048);
            auto video_sample_fps = args_.get_optional<float>("--video_sample_fps").value_or(2.0f);

            // Create the pipeline and run it.
            MiniMaxH3Pipeline pipeline(
                std::move(*transformer),
                std::move(*vae),
                std::move(*audio_vae),
                std::move(*text_encoder),
                std::move(tokenizer),
                MiniMaxH3Scheduler(),
                MiniMaxH3Scheduler(3.0f),
                std::move(computation),
                transformer_config.patch_size,
                canvas_short_edge,
                canvas_max_pixels,
                text_encoder_layer,
                fps,
                min_duration,
                max_duration,
                image_processor_config,
                std::move(transformer_ref),
                reference_image_short_edge,
                video_sample_fps
            );

            auto result = pipeline(std::move(options));

            return result;
        }

        if (args_.get(0) == "MiniMaxH3Pipeline_resolve_request") {
            Computation<void> computation({&context});

            auto height = args_.get_optional<int64_t>("--height").value_or(0);
            auto width = args_.get_optional<int64_t>("--width").value_or(0);
            auto num_frames = args_.get_one<int64_t>("--num_frames");
            auto fps = args_.get_optional<float>("--fps").value_or(24.0f);
            auto min_duration = args_.get_optional<float>("--min_duration").value_or(5.0f);
            auto max_duration = args_.get_optional<float>("--max_duration").value_or(15.0f);
            auto canvas_multiple = args_.get_optional<int64_t>("--canvas_multiple").value_or(32);
            auto canvas_short_edge = args_.get_optional<int64_t>("--canvas_short_edge").value_or(768);
            auto canvas_max_pixels = args_.get_optional<int64_t>("--canvas_max_pixels").value_or(768 * 1344);
            auto frames_per_chunk = args_.get_optional<int64_t>("--frames_per_chunk").value_or(17);
            auto latents_per_chunk = args_.get_optional<int64_t>("--latents_per_chunk").value_or(5);
            auto vae_spatial_compression_ratio = args_.get_optional<int64_t>("--vae_spatial_compression_ratio").value_or(8);
            auto audio_latents_per_second = args_.get_optional<int64_t>("--audio_latents_per_second").value_or(40);

            // Host side: the resolution runs before any graph is built,
            // and a request outside the duration window throws, so the
            // CLI exits with a failure (the test asserts it).
            auto res = MiniMaxH3Pipeline::resolve_request(
                height,
                width,
                num_frames,
                canvas_multiple,
                canvas_short_edge,
                canvas_max_pixels,
                frames_per_chunk,
                latents_per_chunk,
                vae_spatial_compression_ratio,
                {args_.get_optional<int64_t>("--aspect_w").value_or(16), args_.get_optional<int64_t>("--aspect_h").value_or(9)},
                fps,
                min_duration,
                max_duration,
                audio_latents_per_second
            );

            std::vector<int64_t> out = {
                res.height,
                res.width,
                res.num_frames,
                res.num_latent_frames,
                res.latent_height,
                res.latent_width,
                res.num_audio_latents
            };

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return scope.context().create<int64_t>({7}, [out](std::mt19937&) { return out; });
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3Pipeline_build_layout") {
            Computation<void> computation({&context});

            auto num_text_tokens = args_.get_one<int64_t>("--num_text_tokens");
            auto num_latent_frames = args_.get_one<int64_t>("--num_latent_frames");
            auto latent_height = args_.get_one<int64_t>("--latent_height");
            auto latent_width = args_.get_one<int64_t>("--latent_width");
            auto num_audio_latents = args_.get_one<int64_t>("--num_audio_latents");
            auto patch_size = std::array<int64_t, 3>{
                args_.get_one<int64_t>("--patch_t"),
                args_.get_one<int64_t>("--patch_h"),
                args_.get_one<int64_t>("--patch_w")
            };
            auto audio_channels = args_.get_optional<int64_t>("--audio_channels").value_or(2);

            // The fl2va presentation (empty for t2va): the keyframe
            // anchors in packed order ("first" / "last") and the
            // per-row text tags.
            std::vector<bool> keyframe_anchors;
            for (auto& anchor : args_.get_many<std::string>("--keyframe_anchor"))
                keyframe_anchors.push_back(anchor == "last");
            auto text_token_tags = args_.get_many<int32_t>("--text_token_tag");

            // Host side: the t2va / fl2va packed layout, the
            // checkpoint's modality tags.
            auto layout = MiniMaxH3Pipeline::build_layout(
                num_text_tokens,
                num_latent_frames,
                latent_height,
                latent_width,
                num_audio_latents,
                patch_size,
                audio_channels,
                MiniMaxH3Pipeline::audio_tag,
                MiniMaxH3Pipeline::video_tag,
                MiniMaxH3Pipeline::text_tag,
                keyframe_anchors,
                text_token_tags
            );

            // The float64 grid is carried as the bit patterns of its
            // doubles (the tensor storage has no float64). The pattern
            // is split into 24 / 24 / 16-bit chunks, each of which the
            // harness' float32 output survives exactly; the test
            // reassembles the patterns and compares the doubles
            // bit-exact.
            auto position_ids = computation.state({layout.sequence_length, 3, 3}, [layout](std::mt19937&) {
                std::vector<int64_t> out(layout.position_ids.size() * 3);
                size_t o = 0;
                for (double d : layout.position_ids) {
                    uint64_t bits;
                    std::memcpy(&bits, &d, sizeof(double));
                    out[o++] = (int64_t)(bits >> 40);
                    out[o++] = (int64_t)((bits >> 16) & 0xFFFFFF);
                    out[o++] = (int64_t)(bits & 0xFFFF);
                }
                return out;
            });
            auto token_tags = computation.state({layout.sequence_length}, [layout](std::mt19937&) {
                return std::vector<int32_t>(layout.token_tags.begin(), layout.token_tags.end());
            });
            auto video_indices = computation.state({layout.num_video_rows}, [layout](std::mt19937&) {
                return std::vector<int32_t>(layout.video_indices.begin(), layout.video_indices.end());
            });
            auto audio_indices = computation.state({layout.num_audio_rows}, [layout](std::mt19937&) {
                return std::vector<int32_t>(layout.audio_indices.begin(), layout.audio_indices.end());
            });
            auto text_indices = computation.state({layout.num_text_tokens}, [layout](std::mt19937&) {
                return std::vector<int32_t>(layout.text_indices.begin(), layout.text_indices.end());
            });
            auto num_condition_video_rows = computation.state({1}, [layout](std::mt19937&) {
                return std::vector<int32_t>{(int32_t)layout.num_condition_video_rows};
            });

            return Computation<Tensor>::all(
                position_ids,
                token_tags,
                video_indices,
                audio_indices,
                text_indices,
                num_condition_video_rows
            );
        }

        if (args_.get(0) == "MiniMaxH3Pipeline_preprocess_keyframes") {
            Computation<void> computation({&context});

            auto width = args_.get_one<int64_t>("--width");
            auto height = args_.get_one<int64_t>("--height");
            auto out_dir = args_.get_one<std::string>("--out_dir");

            // The fl2va request's keyframes (packed order: the first,
            // then the last; either or both may be absent, but at
            // least one must be present).
            std::optional<Image> image, last_image;
            if (auto loaded = args_.get_optional<Image>("--image"))
                image = std::move(*loaded);
            if (auto loaded = args_.get_optional<Image>("--last_image"))
                last_image = std::move(*loaded);

            // Host side: preprocess_keyframes is pure image work, no
            // graph needed. The preprocessed keyframes save to the
            // output directory as lossless PNGs (the test compares
            // them against the reference's bit for bit).
            auto preprocessed = MiniMaxH3Pipeline::preprocess_keyframes(std::move(image), std::move(last_image), width, height);
            std::filesystem::create_directories(out_dir);
            for (size_t i = 0; i < preprocessed.size(); ++i)
                preprocessed[i].save(std::filesystem::path(out_dir) / ("keyframe_" + std::to_string(i) + ".png"));

            auto count = (int32_t)preprocessed.size();
            auto result = computation.scope([&](Scope scope) -> Tensor {
                return scope.context().create<int32_t>({1}, [count](std::mt19937&) { return std::vector<int32_t>{count}; });
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "MiniMaxH3Pipeline_build_row_timesteps") {
            Computation<void> computation({&context});

            auto num_inference_steps = args_.get_one<int64_t>("--num_inference_steps");
            auto video_shift = args_.get_optional<float>("--video_shift").value_or(12.0f);
            auto audio_shift = args_.get_optional<float>("--audio_shift").value_or(3.0f);
            auto num_text_tokens = args_.get_one<int64_t>("--num_text_tokens");
            auto num_condition_video_rows = args_.get_optional<int64_t>("--num_condition_video_rows").value_or(0);
            auto num_condition_audio_rows = args_.get_optional<int64_t>("--num_condition_audio_rows").value_or(0);
            auto video_indices = args_.get_many<int32_t>("--video_index");
            auto audio_indices = args_.get_many<int32_t>("--audio_index");

            if (video_indices.empty() || audio_indices.empty())
                throw std::runtime_error("Expected at least one --video_index and one --audio_index");

            // The two schedules (the reference's set-timesteps step),
            // and the per-step row assignment the pipeline folds over.
            auto video_schedule = std::make_shared<Schedule>(MiniMaxH3Scheduler(video_shift).schedule(num_inference_steps));
            auto audio_schedule = std::make_shared<Schedule>(MiniMaxH3Scheduler(audio_shift).schedule(num_inference_steps));

            if ((int64_t)audio_schedule->size() != (int64_t)video_schedule->size())
                throw std::runtime_error("The video and audio schedules must have the same number of steps");

            auto result = computation.scope(
                [video_schedule,
                 audio_schedule,
                 video_indices,
                 audio_indices,
                 num_condition_video_rows,
                 num_condition_audio_rows,
                 num_text_tokens](Scope scope) -> std::vector<Tensor> {
                    std::vector<Tensor> tensors;

                    for (size_t i = 0; i < video_schedule->size(); ++i) {
                        auto row = MiniMaxH3Pipeline::build_row_timesteps(
                            video_indices,
                            audio_indices,
                            num_condition_video_rows,
                            num_condition_audio_rows,
                            num_text_tokens,
                            video_schedule->timesteps()[i],
                            audio_schedule->timesteps()[i],
                            std::max(video_schedule->timesteps()[i], 0.999f),
                            1.0f
                        );

                        std::vector<float> unique(row.unique_timesteps.begin(), row.unique_timesteps.end());
                        std::vector<int32_t> indices(row.timestep_indices.begin(), row.timestep_indices.end());

                        tensors.push_back(scope.context().create<float>({static_cast<int64_t>(unique.size())}, [unique](std::mt19937&) { return unique; }));
                        tensors.push_back(scope.context().create<int32_t>({static_cast<int64_t>(indices.size())}, [indices](std::mt19937&) { return indices; }));
                    }

                    return tensors;
                });

            return result;
        }

        if (args_.get(0) == "MiniMaxH3Pipeline_condition_rows") {
            Computation<void> computation({&context});

            auto patch_t = args_.get_one<int64_t>("--patch_t");
            auto patch_h = args_.get_one<int64_t>("--patch_h");
            auto patch_w = args_.get_one<int64_t>("--patch_w");
            if (patch_h != patch_w)
                throw std::runtime_error("MiniMaxH3Pipeline_condition_rows: --patch_h must equal --patch_w");
            auto ps = patch_h;

            auto condition_latents = args_.get_many<Computation<Tensor>>("--condition_latent", {computation});
            auto condition_noise = args_.get_many<Computation<Tensor>>("--condition_noise", {computation});
            if (condition_latents.empty() || condition_latents.size() != condition_noise.size())
                throw std::runtime_error("MiniMaxH3Pipeline_condition_rows: expected one --condition_noise per --condition_latent");

            auto latents_mean = args_.get_many<float>("--latents_mean");
            auto latents_std = args_.get_many<float>("--latents_std");

            // The reference's fl2va condition-rows recipe, minus the
            // VAE encoding (the caller passes the sampled posterior):
            // the float16 round trip of the sampled latent, the (x -
            // mean) / std normalization, the 0.999-level noise mix,
            // and the patchify - the pipeline's fl2va condition
            // block, exactly.
            auto result = computation.scope([patch_t, ps, condition_latents, condition_noise, latents_mean, latents_std](Scope scope) -> std::vector<Tensor> {
                auto first = *condition_latents[0];
                auto C = first.shape()[0];

                auto vae_mean = scope.context().create<float>({C, 1, 1, 1}, [mean = latents_mean, C](std::mt19937&) {
                    std::vector<float> out((size_t)C);
                    for (int64_t c = 0; c < C; ++c)
                        out[(size_t)c] = c < (int64_t)mean.size() ? mean[(size_t)c] : 0.0f;
                    return out;
                });
                auto vae_std = scope.context().create<float>({C, 1, 1, 1}, [stds = latents_std, C](std::mt19937&) {
                    std::vector<float> out((size_t)C);
                    for (int64_t c = 0; c < C; ++c)
                        out[(size_t)c] = c < (int64_t)stds.size() ? stds[(size_t)c] : 1.0f;
                    return out;
                });

                auto scheduler = MiniMaxH3Scheduler();
                std::vector<Tensor> parts;
                for (size_t k = 0; k < condition_latents.size(); ++k) {
                    auto cond = *condition_latents[k];
                    auto cond_round = Tensor(scope.runtime().cast(*cond, GGML_TYPE_F16), cond.shape());
                    auto cond_fp = Tensor(scope.runtime().cast(*cond_round, cond.dtype()), cond.shape());
                    auto cond_norm = (cond_fp - vae_mean) / vae_std;
                    auto noised = scheduler.scale_noise(scope, cond_norm, MiniMaxH3Pipeline::keyframe_noise_aug, *condition_noise[k]);
                    auto T_k = cond.shape()[1];
                    auto H_l = cond.shape()[2];
                    auto W_l = cond.shape()[3];
                    parts.push_back(MiniMaxH3Pipeline::patchify_video_rows(noised, C, T_k / patch_t, H_l / ps, W_l / ps, patch_t, ps));
                }

                return {Tensor::cat(parts, 0)};
            });

            return result;
        }

        if (args_.get(0) == "MiniMaxH3Pipeline_fl2va_presentation") {
            Computation<void> computation({&context});

            auto width = args_.get_one<int64_t>("--width");
            auto height = args_.get_one<int64_t>("--height");
            auto prompt = args_.get_one<std::string>("--prompt");

            std::optional<Image> image, last_image;
            if (auto loaded = args_.get_optional<Image>("--image"))
                image = std::move(*loaded);
            if (auto loaded = args_.get_optional<Image>("--last_image"))
                last_image = std::move(*loaded);

            auto tokenizer = Qwen2TokenizerFast::from_pretrained(args_.get_one<std::string>("--tokenizer_dir"));
            auto config = parse_image_processor_config(args_);

            // Host side: the pipeline's fl2va presentation (its steps
            // 3 and 5): the keyframes onto the canvas, the processor's
            // vision input, the per-keyframe "<Picture i>: " label and
            // vision block plus the prompt, and the Qwen-internal
            // modality run ids.
            auto keyframes = MiniMaxH3Pipeline::preprocess_keyframes(std::move(image), std::move(last_image), width, height);
            auto vision = Qwen3VLImageProcessor::preprocess_images(keyframes, config);

            std::vector<int32_t> token_ids;
            std::vector<int32_t> text_token_tags;
            const int vision_start_id = tokenizer.convert_tokens_to_ids("<|vision_start|>");
            const int image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>");
            const int vision_end_id = tokenizer.convert_tokens_to_ids("<|vision_end|>");

            for (size_t index = 0; index < keyframes.size(); ++index) {
                const int64_t num_image_tokens =
                    (vision.grid_thw[index][0] * vision.grid_thw[index][1] * vision.grid_thw[index][2]) / (config.merge_size * config.merge_size);

                auto label_ids = tokenizer.encode("<Picture " + std::to_string(index + 1) + ">: ");
                token_ids.insert(token_ids.end(), label_ids.begin(), label_ids.end());
                text_token_tags.insert(text_token_tags.end(), label_ids.size(), (int32_t)MiniMaxH3Pipeline::text_tag);

                token_ids.push_back((int32_t)vision_start_id);
                token_ids.insert(token_ids.end(), (size_t)num_image_tokens, (int32_t)image_pad_id);
                token_ids.push_back((int32_t)vision_end_id);
                text_token_tags.insert(text_token_tags.end(), 2 + (size_t)num_image_tokens, (int32_t)MiniMaxH3Pipeline::video_tag);
            }

            auto prompt_ids = tokenizer.encode(prompt);
            token_ids.insert(token_ids.end(), prompt_ids.begin(), prompt_ids.end());
            text_token_tags.insert(text_token_tags.end(), prompt_ids.size(), (int32_t)MiniMaxH3Pipeline::text_tag);

            auto mm_token_type_ids = Qwen3VLImageProcessor::create_mm_token_type_ids(
                token_ids,
                (int32_t)image_pad_id,
                std::numeric_limits<int32_t>::min()
            );

            const int64_t dim = 3 * config.temporal_patch_size * config.patch_size * config.patch_size;
            auto pixel_values = vision.pixel_values;
            auto grid_thw = vision.grid_thw;

            auto result = computation.scope([dim, token_ids, text_token_tags, mm_token_type_ids, pixel_values, grid_thw](Scope scope) -> std::vector<Tensor> {
                std::vector<Tensor> tensors;
                tensors.push_back(scope.context().create<int32_t>({static_cast<int64_t>(token_ids.size())}, [token_ids](std::mt19937&) { return token_ids; }));
                tensors.push_back(scope.context().create<int32_t>({static_cast<int64_t>(text_token_tags.size())}, [text_token_tags](std::mt19937&) { return text_token_tags; }));
                tensors.push_back(scope.context().create<int32_t>({static_cast<int64_t>(mm_token_type_ids.size())}, [mm_token_type_ids](std::mt19937&) { return mm_token_type_ids; }));
                tensors.push_back(scope.context().create<float>({static_cast<int64_t>(pixel_values.size()) / dim, dim}, [pixel_values](std::mt19937&) { return pixel_values; }));
                tensors.push_back(scope.context().create<int64_t>({static_cast<int64_t>(grid_thw.size()), 3}, [grid_thw](std::mt19937&) {
                    std::vector<int64_t> out;
                    out.reserve(grid_thw.size() * 3);
                    for (auto& grid : grid_thw) {
                        out.push_back(grid[0]);
                        out.push_back(grid[1]);
                        out.push_back(grid[2]);
                    }
                    return out;
                }));
                return tensors;
            });

            return result;
        }


        if (args_.get(0) == "MiniMaxH3Pipeline_normalize_video_condition") {
            Computation<void> computation({&context});

            std::vector<Image> frames;
            for (auto& path : args_.get_many<std::string>("--frame"))
                frames.push_back(Image::from_file(path));
            auto fps = args_.get_one<double>("--fps");
            auto num_frames = args_.get_one<int64_t>("--num_frames");
            auto canvas_multiple = args_.get_optional<int64_t>("--canvas_multiple").value_or(32);
            auto canvas_short_edge = args_.get_optional<int64_t>("--canvas_short_edge").value_or(768);
            auto canvas_max_pixels = args_.get_optional<int64_t>("--canvas_max_pixels").value_or(768 * 1344);
            auto target_fps = args_.get_optional<double>("--target_fps").value_or(24.0);

            // Host side: the reference's _normalize_video_condition
            // (the 24 fps frame resample, the truncation, the
            // canvas): the normalized frames out, uint8 pixels as
            // floats (exact).
            auto normalized = MiniMaxH3Pipeline::normalize_video_condition(
                frames, fps, num_frames, canvas_multiple, canvas_short_edge, canvas_max_pixels, target_fps);

            const int64_t height = (int64_t)normalized[0].height();
            const int64_t width = (int64_t)normalized[0].width();
            auto pixels = computation.state({(int64_t)normalized.size(), height, width, 3}, [normalized, height, width](std::mt19937&) {
                std::vector<float> out;
                out.reserve(normalized.size() * (size_t)height * (size_t)width * 3);
                for (auto& frame : normalized)
                    for (auto p : frame.pixels())
                        out.push_back((float)p);
                return out;
            });

            return Computation<Tensor>::all(pixels);
        }

        if (args_.get(0) == "MiniMaxH3Pipeline_normalize_soundtrack") {
            Computation<void> computation({&context});

            // The soundtrack, channel-major over [-1, 1]: the same
            // JSON-or-file form the --reference option carries.
            auto [waveform, channels] = parse_reference_audio(nlohmann::json(args_.get_one<std::string>("--audio")));
            auto sample_rate = args_.get_one<int64_t>("--sample_rate");
            auto target_sample_rate = args_.get_one<int64_t>("--target_sample_rate");
            auto max_duration = args_.get_one<double>("--max_duration");

            // Host side: the reference's _normalize_audio_condition
            // (the max_duration truncation at the own rate, the mono
            // upmix, the torchaudio Resample to the target rate).
            auto normalized = MiniMaxH3Pipeline::normalize_audio_condition(waveform, channels, sample_rate, target_sample_rate, max_duration);

            const int64_t num_samples = (int64_t)normalized.size() / 2;
            auto out = computation.state({2, num_samples}, [normalized](std::mt19937&) { return normalized; });

            return Computation<Tensor>::all(out);
        }

        if (args_.get(0) == "MiniMaxH3Pipeline_reference_audio_rows") {
            Computation<void> computation({&context});

            // The audio VAE (its encode is the reference's
            // reference-audio path), configured and loaded like the
            // pipeline command's.
            auto audio_vae_config = parse_audio_vae_config(args_);
            auto audio_vae = std::make_shared<AutoencoderKLMiniMaxH3Audio>(audio_vae_config);

            {
                CreateParametersVisitor create_parameters(context, args_, "audio_vae");
                RethrowVisitor visitor(create_parameters);
                audio_vae->accept(visitor);
                visitor.rethrow();
            }

            auto [waveform, channels] = parse_reference_audio(nlohmann::json(args_.get_one<std::string>("--audio")));
            if (channels != 2)
                throw std::runtime_error("MiniMaxH3Pipeline_reference_audio_rows: --audio must be the normalized (2, L) soundtrack");

            const int64_t num_samples = (int64_t)waveform.size() / 2;
            const int64_t A_c = audio_vae_config.latent_channels;

            auto result = computation.scope([audio_vae, waveform, num_samples, A_c](Scope scope) -> std::vector<Tensor> {
                auto wave = scope.context().create<float>({2, num_samples}, [waveform](std::mt19937&) { return waveform; });

                auto mean = scope.context().create<float>({A_c, 1}, [mean = audio_vae->config().latents_mean, A_c](std::mt19937&) {
                    std::vector<float> out((size_t)A_c);
                    for (int64_t c = 0; c < A_c; ++c)
                        out[(size_t)c] = c < (int64_t)mean.size() ? mean[(size_t)c] : 0.0f;
                    return out;
                });
                auto stds = scope.context().create<float>({A_c, 1}, [stds = audio_vae->config().latents_std, A_c](std::mt19937&) {
                    std::vector<float> out((size_t)A_c);
                    for (int64_t c = 0; c < A_c; ++c)
                        out[(size_t)c] = c < (int64_t)stds.size() ? stds[(size_t)c] : 1.0f;
                    return out;
                });

                return {MiniMaxH3Pipeline::reference_audio_rows(scope, *audio_vae, wave, mean, stds)};
            });

            return result;
        }

        if (args_.get(0) == "MiniMaxH3Pipeline_video_reference_latent_frames") {
            Computation<void> computation({&context});

            auto num_frames = args_.get_one<int64_t>("--num_frames");
            auto frames_per_chunk = args_.get_one<int64_t>("--frames_per_chunk");
            auto latents_per_chunk = args_.get_one<int64_t>("--latents_per_chunk");
            auto token_drop = args_.get_one<int64_t>("--token_drop");

            const int64_t out =
                MiniMaxH3Pipeline::video_reference_latent_frames(num_frames, frames_per_chunk, latents_per_chunk, token_drop);

            auto result = computation.scope([out](Scope scope) -> std::vector<Tensor> {
                return {scope.context().create<int64_t>({1}, [out](std::mt19937&) { return std::vector<int64_t>({out}); })};
            });

            return result;
        }

        if (args_.get(0) == "MiniMaxH3Pipeline_audio_condition_rows") {
            Computation<void> computation({&context});

            auto num_samples = args_.get_one<int64_t>("--num_samples");
            auto hop_length = args_.get_one<int64_t>("--hop_length");

            const int64_t out = 2 * ((num_samples + hop_length - 1) / hop_length);

            auto result = computation.scope([out](Scope scope) -> std::vector<Tensor> {
                return {scope.context().create<int64_t>({1}, [out](std::mt19937&) { return std::vector<int64_t>({out}); })};
            });

            return result;
        }

        if (args_.get(0) == "MiniMaxH3Pipeline_build_ref2va_layout") {
            Computation<void> computation({&context});

            auto num_text_tokens = args_.get_one<int64_t>("--num_text_tokens");
            auto num_latent_frames = args_.get_one<int64_t>("--num_latent_frames");
            auto latent_height = args_.get_one<int64_t>("--latent_height");
            auto latent_width = args_.get_one<int64_t>("--latent_width");
            auto num_audio_latents = args_.get_one<int64_t>("--num_audio_latents");
            auto patch_size = std::array<int64_t, 3>{
                args_.get_one<int64_t>("--patch_t"),
                args_.get_one<int64_t>("--patch_h"),
                args_.get_one<int64_t>("--patch_w")
            };
            auto audio_channels = args_.get_optional<int64_t>("--audio_channels").value_or(2);
            auto text_token_tags = args_.get_many<int32_t>("--text_token_tag");

            // The references' encodings' geometry, one JSON object per
            // --reference: {"kind": 0 | 1 | 2, "has_audio": false,
            // "visual": [T_l, H_l, W_l], "audio_rows": n} - the values
            // the pipeline's setup step computes from the normalized
            // references.
            std::vector<MiniMaxH3Pipeline::Ref2VAReferenceGeometry> references;
            for (auto& value : args_.get_many<std::string>("--reference")) {
                auto doc = nlohmann::json::parse(value);
                MiniMaxH3Pipeline::Ref2VAReferenceGeometry ref;
                ref.kind = doc.at("kind").get<int>();
                ref.has_audio = doc.value("has_audio", false);
                auto visual = doc.at("visual").get<std::array<int64_t, 3>>();
                ref.visual_geometry = visual;
                ref.audio_rows = doc.value("audio_rows", int64_t(0));
                references.push_back(ref);
            }

            // Host side: the reference's build_ref2va_packed_sequence.
            auto layout = MiniMaxH3Pipeline::build_ref2va_layout(
                num_text_tokens,
                text_token_tags,
                references,
                num_latent_frames,
                latent_height,
                latent_width,
                num_audio_latents,
                patch_size,
                audio_channels,
                MiniMaxH3Pipeline::audio_tag,
                MiniMaxH3Pipeline::video_tag
            );

            // The float64 grid, bit patterns split into 24 / 24 /
            // 16-bit chunks (the build_layout command's convention).
            auto position_ids = computation.state({layout.sequence_length, 3, 3}, [layout](std::mt19937&) {
                std::vector<int64_t> out(layout.position_ids.size() * 3);
                size_t o = 0;
                for (double d : layout.position_ids) {
                    uint64_t bits;
                    std::memcpy(&bits, &d, sizeof(double));
                    out[o++] = (int64_t)(bits >> 40);
                    out[o++] = (int64_t)((bits >> 16) & 0xFFFFFF);
                    out[o++] = (int64_t)(bits & 0xFFFF);
                }
                return out;
            });
            auto token_tags = computation.state({layout.sequence_length}, [layout](std::mt19937&) {
                return std::vector<int32_t>(layout.token_tags.begin(), layout.token_tags.end());
            });
            auto video_indices = computation.state({layout.num_video_rows}, [layout](std::mt19937&) {
                return std::vector<int32_t>(layout.video_indices.begin(), layout.video_indices.end());
            });
            auto audio_indices = computation.state({layout.num_audio_rows}, [layout](std::mt19937&) {
                return std::vector<int32_t>(layout.audio_indices.begin(), layout.audio_indices.end());
            });
            auto text_indices = computation.state({layout.num_text_tokens}, [layout](std::mt19937&) {
                return std::vector<int32_t>(layout.text_indices.begin(), layout.text_indices.end());
            });
            auto num_condition_video_rows = computation.state({1}, [layout](std::mt19937&) {
                return std::vector<int32_t>{(int32_t)layout.num_condition_video_rows};
            });
            auto num_condition_audio_rows = computation.state({1}, [layout](std::mt19937&) {
                return std::vector<int32_t>{(int32_t)layout.num_condition_audio_rows};
            });

            return Computation<Tensor>::all(
                position_ids,
                token_tags,
                video_indices,
                audio_indices,
                text_indices,
                num_condition_video_rows,
                num_condition_audio_rows
            );
        }

        if (args_.get(0) == "MiniMaxH3Pipeline_build_ref2va_presentation") {
            Computation<void> computation({&context});

            auto prompt = args_.get_one<std::string>("--prompt");
            auto tokenizer_dir = args_.get_one<std::string>("--tokenizer_dir");
            auto config = parse_image_processor_config(args_);

            // The reference's own rates and resolutions (the setup
            // step's inputs): the aligned target frame count the
            // videos truncate to, the 24 fps target, the image
            // short edge, the canvas rule.
            auto num_frames = args_.get_one<int64_t>("--num_frames");
            auto fps = args_.get_optional<double>("--fps").value_or(24.0);
            auto video_sample_fps = args_.get_optional<double>("--video_sample_fps").value_or(2.0);
            auto reference_image_short_edge = args_.get_optional<int64_t>("--reference_image_short_edge").value_or(2048);
            auto canvas_multiple = args_.get_optional<int64_t>("--canvas_multiple").value_or(32);
            auto canvas_short_edge = args_.get_optional<int64_t>("--canvas_short_edge").value_or(768);
            auto canvas_max_pixels = args_.get_optional<int64_t>("--canvas_max_pixels").value_or(768 * 1344);
            auto frames_per_chunk = args_.get_one<int64_t>("--frames_per_chunk");
            auto latents_per_chunk = args_.get_one<int64_t>("--latents_per_chunk");
            auto token_drop = args_.get_one<int64_t>("--token_drop");

            // Host side: the pipeline's ref2va setup block (normalize
            // the references onto the pipeline's own rates and
            // resolutions) plus its text encoder step's vision
            // preprocessing and presentation, without the encoder
            // call.
            std::vector<MiniMaxH3Pipeline::Ref2VAReferenceGeometry> geometries;
            std::vector<Image> ref_images;
            std::vector<std::pair<std::vector<Image>, std::vector<double>>> ref_videos;

            for (auto& value : args_.get_many<std::string>("--reference")) {
                auto reference = parse_reference(value);

                if (auto* image = std::get_if<MiniMaxH3Pipeline::ImageReference>(&reference)) {
                    auto normalized = MiniMaxH3Pipeline::normalize_image_reference(
                        image->image, canvas_multiple, reference_image_short_edge);
                    ref_images.push_back(normalized);

                    MiniMaxH3Pipeline::Ref2VAReferenceGeometry geometry;
                    geometry.kind = 0;
                    geometry.has_audio = false;
                    geometry.visual_geometry = {1, (int64_t)normalized.height() / 8, (int64_t)normalized.width() / 8};
                    geometry.audio_rows = 0;
                    geometries.push_back(geometry);
                } else if (auto* video = std::get_if<MiniMaxH3Pipeline::VideoReference>(&reference)) {
                    auto frames = MiniMaxH3Pipeline::normalize_video_condition(
                        video->frames,
                        video->fps,
                        num_frames,
                        canvas_multiple,
                        canvas_short_edge,
                        canvas_max_pixels,
                        fps);

                    auto sampled = MiniMaxH3Pipeline::sample_video_condition_frames(
                        frames, video->fps, video_sample_fps, config.temporal_patch_size);

                    MiniMaxH3Pipeline::Ref2VAReferenceGeometry geometry;
                    geometry.kind = 1;
                    geometry.has_audio = video->audio ? true : false;
                    geometry.visual_geometry = {
                        MiniMaxH3Pipeline::video_reference_latent_frames(
                            (int64_t)frames.size(), frames_per_chunk, latents_per_chunk, token_drop),
                        (int64_t)frames[0].height() / 8,
                        (int64_t)frames[0].width() / 8
                    };
                    geometry.audio_rows = 0; // the reference's audio rows come from the audio path
                    geometries.push_back(geometry);
                    ref_videos.push_back(std::make_pair(std::move(sampled.frames), std::move(sampled.block_timestamps)));
                } else {
                    auto* audio = std::get_if<MiniMaxH3Pipeline::AudioReference>(&reference);

                    MiniMaxH3Pipeline::Ref2VAReferenceGeometry geometry;
                    geometry.kind = 2;
                    geometry.has_audio = true;
                    geometry.visual_geometry = {0, 0, 0};
                    geometry.audio_rows = 0; // the reference's audio rows come from the audio path
                    geometries.push_back(geometry);
                    (void)audio;
                }
            }

            // The vision inputs, batched per modality like the
            // reference's _gather_vision_features: the image
            // references on their own canvases, the sampled video
            // references one preprocess per video.
            auto image_vision = Qwen3VLImageProcessor::preprocess_images(ref_images, config);
            std::vector<int64_t> image_token_counts;
            for (auto& grid : image_vision.grid_thw)
                image_token_counts.push_back((grid[0] * grid[1] * grid[2]) / (config.merge_size * config.merge_size));

            std::vector<float> video_pixel_values;
            std::vector<std::array<int64_t, 3>> video_grid_thw;
            std::vector<int64_t> video_block_token_counts;
            std::vector<std::vector<double>> video_block_timestamps;
            for (auto& [frames, timestamps] : ref_videos) {
                auto vision = Qwen3VLImageProcessor::preprocess_video(frames, config);
                video_pixel_values.insert(video_pixel_values.end(), vision.pixel_values.begin(), vision.pixel_values.end());
                video_grid_thw.push_back(vision.grid_thw[0]);
                video_block_token_counts.push_back(
                    (vision.grid_thw[0][1] * vision.grid_thw[0][2]) / (config.merge_size * config.merge_size));
                video_block_timestamps.push_back(timestamps);
            }

            const auto tokenizer = Qwen2TokenizerFast::from_pretrained(tokenizer_dir);
            auto [token_ids, text_token_tags] = MiniMaxH3Pipeline::build_ref2va_presentation(
                tokenizer,
                prompt,
                geometries,
                image_token_counts,
                video_block_token_counts,
                video_block_timestamps,
                MiniMaxH3Pipeline::text_tag,
                MiniMaxH3Pipeline::video_tag
            );

            const int image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>");
            const int video_pad_id = tokenizer.convert_tokens_to_ids("<|video_pad|>");
            auto mm_token_type_ids = Qwen3VLImageProcessor::create_mm_token_type_ids(token_ids, image_pad_id, video_pad_id);

            const int64_t dim = 3 * config.temporal_patch_size * config.patch_size * config.patch_size;
            auto image_pixels = image_vision.pixel_values;
            auto image_grid = image_vision.grid_thw;

            auto result = computation.scope(
                [token_ids, text_token_tags, mm_token_type_ids, image_pixels, dim, image_grid, &video_pixel_values, video_grid_thw,
                 video_block_timestamps](Scope scope) -> std::vector<Tensor> {
                std::vector<Tensor> tensors;
                tensors.push_back(scope.context().create<int32_t>({(int64_t)token_ids.size()}, [token_ids](std::mt19937&) { return token_ids; }));
                tensors.push_back(scope.context().create<int32_t>({(int64_t)text_token_tags.size()}, [text_token_tags](std::mt19937&) { return text_token_tags; }));
                tensors.push_back(scope.context().create<int32_t>({(int64_t)mm_token_type_ids.size()}, [mm_token_type_ids](std::mt19937&) { return mm_token_type_ids; }));
                tensors.push_back(scope.context().create<float>({(int64_t)image_pixels.size() / dim, dim}, [image_pixels](std::mt19937&) { return image_pixels; }));
                tensors.push_back(scope.context().create<int64_t>({(int64_t)image_grid.size(), 3}, [image_grid](std::mt19937&) {
                    std::vector<int64_t> out;
                    for (auto& grid : image_grid) {
                        out.push_back(grid[0]);
                        out.push_back(grid[1]);
                        out.push_back(grid[2]);
                    }
                    return out;
                }));
                tensors.push_back(scope.context().create<float>({(int64_t)video_pixel_values.size() / dim, dim}, [video_pixel_values](std::mt19937&) { return video_pixel_values; }));
                tensors.push_back(scope.context().create<int64_t>({(int64_t)video_grid_thw.size(), 3}, [video_grid_thw](std::mt19937&) {
                    std::vector<int64_t> out;
                    for (auto& grid : video_grid_thw) {
                        out.push_back(grid[0]);
                        out.push_back(grid[1]);
                        out.push_back(grid[2]);
                    }
                    return out;
                }));
                // The block timestamps are the reference's float64
                // per-block values, flattened over the videos and
                // carried as their bit patterns in int64 (exact).
                int64_t num_block_timestamps = 0;
                for (auto& timestamps : video_block_timestamps)
                    num_block_timestamps += (int64_t)timestamps.size();
                tensors.push_back(scope.context().create<int64_t>({num_block_timestamps}, [video_block_timestamps](std::mt19937&) {
                    std::vector<int64_t> out;
                    for (auto& timestamps : video_block_timestamps)
                        for (double timestamp : timestamps) {
                            uint64_t bits;
                            std::memcpy(&bits, &timestamp, sizeof(double));
                            out.push_back((int64_t)bits);
                        }
                    return out;
                }));
                return tensors;
            });

            return result;
        }

        throw std::runtime_error("Unknown command: " + args_.get(0));
    }
};

int main(int argc, char** argv) {
    TestMiniMaxH3CLI cli(argc, argv);
    return cli.main();
}
