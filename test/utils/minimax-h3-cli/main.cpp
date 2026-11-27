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

    if (auto value = args.get_optional<int64_t>("--in_channels"))
        config.in_channels = *value;

    if (auto value = args.get_optional<int64_t>("--out_channels"))
        config.out_channels = *value;

    if (auto value = args.get_optional<int64_t>("--latent_channels"))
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

    if (auto value = args.get_optional<int64_t>("--encoder_dim"))
        config.encoder_dim = *value;

    if (auto value = args.get_many<int64_t>("--encoder_rates"); !value.empty())
        config.encoder_rates = std::move(value);

    if (auto value = args.get_optional<int64_t>("--latent_dim"))
        config.latent_dim = *value;

    if (auto value = args.get_optional<int64_t>("--latent_channels"))
        config.latent_channels = *value;

    if (auto value = args.get_optional<int64_t>("--num_attention_heads"))
        config.num_attention_heads = *value;

    if (auto value = args.get_optional<int64_t>("--decoder_dim"))
        config.decoder_dim = *value;

    if (auto value = args.get_many<int64_t>("--decoder_rates"); !value.empty())
        config.decoder_rates = std::move(value);

    if (auto value = args.get_many<int64_t>("--decoder_kernel_sizes"); !value.empty())
        config.decoder_kernel_sizes = std::move(value);

    if (auto value = args.get_many<int64_t>("--resblock_kernel_sizes"); !value.empty())
        config.resblock_kernel_sizes = std::move(value);

    if (auto value = args.get_optional<nlohmann::json>("--resblock_dilation_sizes")) {
        config.resblock_dilation_sizes.clear();

        for (auto& group : *value)
            config.resblock_dilation_sizes.push_back(group.get<std::vector<int64_t>>());
    }

    return config;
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

        throw std::runtime_error("Unknown command: " + args_.get(0));
    }
};

int main(int argc, char** argv) {
    TestMiniMaxH3CLI cli(argc, argv);
    return cli.main();
}
