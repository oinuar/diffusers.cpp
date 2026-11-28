#include "diffusers/schedulers/scheduling_minimax_h3/MiniMaxH3Scheduler.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include "ggml/Runtime.hpp"

namespace {

/**
 * @brief torch.linspace(1.0, 0.0, N, dtype=float32), bit-exact with
 * PyTorch's CPU kernel (aten/src/ATen/native/cpu/RangeFactoriesKernel.cpp):
 *
 *     step    = f32(-1.0f / (N - 1))
 *     halfway = N / 2
 *     i < halfway:      out[i] = 1.0f + step * i
 *     i >= halfway:     out[i] = 0.0f - step * (N - 1 - i)
 *
 * The torch build in test/.venv is compiled with FMA contraction, so each
 * element is a single rounding of the exact product, computed here with
 * std::fmaf (correctly rounded like the contracted instruction).
 */
std::vector<float> linspace_f32(int N) {
    std::vector<float> base(N);

    const float step = -1.0f / (float)(N - 1);
    const int64_t halfway = N / 2;

    for (int64_t i = 0; i < N; ++i) {
        if (i < halfway)
            base[i] = std::fmaf(step, (float)i, 1.0f);
        else
            base[i] = std::fmaf(-step, (float)(N - 1 - i), 0.0f);
    }

    return base;
}

/**
 * @brief A 0-dimensional value tensor of the given dtype, bound into the
 * active context (the computation's scope context).
 */
Tensor value_tensor(float value, ggml_type dtype) {
    auto tensor = Tensor::scalar<float>(value);

    if (dtype == GGML_TYPE_F32)
        return tensor;

    return Tensor(Scope::runtime().cast(*tensor, dtype), Tensor::Shape{});
}

}

MiniMaxH3Scheduler::MiniMaxH3Scheduler(float shift) {
    if (shift <= 0.0f) {
        throw std::invalid_argument(
            "MiniMaxH3Scheduler: shift must be positive, got " +
            std::to_string(shift) + ".");
    }

    shift_ = shift;
}

void MiniMaxH3Scheduler::set_shift(float shift) {
    if (shift <= 0.0f) {
        throw std::invalid_argument(
            "MiniMaxH3Scheduler: shift must be positive, got " +
            std::to_string(shift) + ".");
    }

    shift_ = shift;
}

Schedule MiniMaxH3Scheduler::schedule(int num_inference_steps) const {
    if (num_inference_steps < 2) {
        throw std::invalid_argument(
            "MiniMaxH3Scheduler: set_timesteps requires num_inference_steps >= 2, got " +
            std::to_string(num_inference_steps) + ".");
    }

    // The rectified-flow sigma range is fixed at [1.0, 0.0]; the grid is
    // always built on the host in float32.
    auto base = linspace_f32(num_inference_steps);

    // sigmas = shift * base / (1 + (shift - 1) * base), in fp32, evaluated
    // left to right as in the reference. shift - 1 is computed in double
    // before the fp32 cast, mirroring Python's float arithmetic.
    const float s = shift_;
    const float s_minus_1 = static_cast<float>(static_cast<double>(shift_) - 1.0);

    std::vector<float> sigmas;
    sigmas.reserve(base.size());

    for (float b : base) {
        const float sigma = s * b / (1.0f + s_minus_1 * b);

        // The shift compresses the grid near sigma = 1; collapse any
        // float32 collisions it creates (torch.unique_consecutive).
        if (sigmas.empty() || sigmas.back() != sigma)
            sigmas.push_back(sigma);
    }

    // t = 1 - sigma, and t = 1 is clean. The terminal sigma has no model
    // evaluation.
    std::vector<float> timesteps(sigmas.size() - 1);

    for (size_t i = 0; i + 1 < sigmas.size(); ++i)
        timesteps[i] = 1.0f - sigmas[i];

    return Schedule(std::move(timesteps), std::move(sigmas));
}

Tensor MiniMaxH3Scheduler::step(
    Scope scope,
    Tensor model_output,
    Tensor sample,
    const Schedule::Step& step
) const {
    const auto dtype = sample.dtype();
    const auto compute_dtype =
        (dtype == GGML_TYPE_F16 || dtype == GGML_TYPE_BF16) ? GGML_TYPE_F32 : dtype;

    return this->step(
        scope,
        model_output,
        sample,
        value_tensor(step.timestep, dtype),
        value_tensor(step.sigma, compute_dtype),
        value_tensor(step.sigma_next, compute_dtype)
    );
}

Tensor MiniMaxH3Scheduler::step(
    Scope scope,
    Tensor model_output,
    Tensor sample,
    Tensor timestep,
    Tensor sigma,
    Tensor sigma_next
) const {
    const auto dtype = sample.dtype();
    const auto compute_dtype =
        (dtype == GGML_TYPE_F16 || dtype == GGML_TYPE_BF16) ? GGML_TYPE_F32 : dtype;

    auto one = value_tensor(1.0f, dtype);

    // x0 = sample + (1 - timestep) * model_output, in the sample's dtype.
    auto denoised = sample + (one - timestep) * model_output;

    auto one_c = value_tensor(1.0f, compute_dtype);

    // The ratio and the x_t / x0 blend are evaluated in the compute
    // dtype (float32 for half-precision samples).
    auto ratio = sigma_next / sigma;

    auto sample_c = Tensor(scope.runtime().cast(*sample, compute_dtype), sample.shape());
    auto denoised_c = Tensor(scope.runtime().cast(*denoised, compute_dtype), denoised.shape());

    auto prev = ratio * sample_c + (one_c - ratio) * denoised_c;

    return compute_dtype == dtype
        ? prev
        : Tensor(scope.runtime().cast(*prev, dtype), prev.shape());
}

Tensor MiniMaxH3Scheduler::scale_noise(
    Scope scope,
    Tensor sample,
    float timestep,
    Tensor noise
) const {
    // The pipeline passes the noise_aug level as a 0-dimensional tensor in
    // the sample's dtype, so t and 1 - t are evaluated in the sample's
    // dtype.
    auto t = value_tensor(timestep, sample.dtype());
    auto one = value_tensor(1.0f, sample.dtype());

    return t * sample + (one - t) * noise;
}
