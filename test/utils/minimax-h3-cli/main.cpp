#include "../TestCLI.hpp"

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

        throw std::runtime_error("Unknown command: " + args_.get(0));
    }
};

int main(int argc, char** argv) {
    TestMiniMaxH3CLI cli(argc, argv);
    return cli.main();
}
