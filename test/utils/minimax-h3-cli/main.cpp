#include "../TestCLI.hpp"
#include "nn/RethrowVisitor.hpp"

#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoCausalConv3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoDownsample3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoEncoder3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoGroupNorm.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoResnetBlock3d.hpp"
#include "nn/modules/conv/Conv3d.hpp"
#include "diffusers/schedulers/scheduling_minimax_h3/MiniMaxH3Scheduler.hpp"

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

}

class TestMiniMaxH3CLI : public TestCLI {
public:
    TestMiniMaxH3CLI(int argc, char** argv) : TestCLI(argc, argv) {}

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
        throw std::runtime_error("Unknown command: " + args_.get(0));
    }
};

int main(int argc, char** argv) {
    TestMiniMaxH3CLI cli(argc, argv);
    return cli.main();
}
