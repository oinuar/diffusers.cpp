#pragma once

#include "diffusers/schedulers/Schedule.hpp"
#include "ggml/Scope.hpp"

/**
 * Rectified-flow Euler scheduler for MiniMax-H3.
 *
 * A 1:1 port of diffusers' MiniMaxH3Scheduler (diffusers 0.43.0), kept
 * separate from FlowMatchEulerDiscreteScheduler for three reasons:
 *
 * 1. The velocity sign is reversed. MiniMax-H3's transformer predicts a
 *    data-ward velocity, so x0 = x_t + sigma * v instead of
 *    x_t - sigma * v.
 * 2. Timesteps are t = 1 - sigma in [0, 1], with t = 1 meaning clean
 *    (the opposite direction of the 0..num_train_timesteps convention).
 * 3. The grid is a fixed linspace(1, 0, N) in [0, 1] (always built in
 *    float32 on the host) pushed through the exponential flow shift
 *    sigma = shift * s / (1 + (shift - 1) * s), with consecutive fp32
 *    collisions collapsed (unique_consecutive); there is no sigma
 *    resampling, terminal shifting or dynamic shifting.
 *
 * The reference's stochastic_sampling and euler_update_form="velocity"
 * branches are not ported: the MiniMax-H3 pipeline uses the default
 * (non-stochastic, blend) path, and the stochastic branch needs a
 * generator state that the C++ runtime expresses by passing explicit
 * tensors instead.
 */
class MiniMaxH3Scheduler {
public:
    explicit MiniMaxH3Scheduler(float shift = 12.0f);

    /**
     * @brief Overrides the configured sigma shift; call before
     * schedule(). MiniMax-H3 exposes this per request as flow_shift
     * (video, 12.0) / audio_flow_shift (audio, 3.0).
     */
    void set_shift(float shift);

    float shift() const {
        return shift_;
    }

    /**
     * @brief Mirrors set_timesteps(num_inference_steps).
     *
     * The grid is linspace(1.0, 0.0, N) in fp32 pushed through the
     * exponential flow shift sigma = shift * s / (1 + (shift - 1) * s),
     * with consecutive fp32 collisions collapsed (unique_consecutive).
     * The terminal 0 is part of the grid (the shift maps 0 to exactly
     * 0), so the schedule holds N' sigmas (N' <= N) and drives N' - 1
     * model evaluations: timesteps = 1 - sigmas[:-1].
     */
    Schedule schedule(int num_inference_steps) const;

    /**
     * @brief Mirrors step() (the default blend branch:
     * stochastic_sampling=false, euler_update_form="blend"):
     *
     *     x0     = sample + (1 - timestep) * model_output   # sample dtype
     *     ratio  = sigma_next / sigma                       # compute dtype
     *     prev   = ratio * sample + (1 - ratio) * x0        # compute dtype
     *
     * The blend is evaluated in float32 for half-precision samples. The
     * x0 sigma is restored from the timestep the transformer was
     * conditioned on (1 - timestep, sample's dtype), while the ratio
     * uses the grid's sigmas — the two sources are kept separate as in
     * the reference, since 1 - (1 - sigma) is not exactly sigma in fp32
     * for sigma < 0.5.
     */
    Tensor step(
        Scope scope,
        Tensor model_output,
        Tensor sample,
        const Schedule::Step& step
    ) const;

    /**
     * @brief The tensor form of step(): the step's scalars arrive as
     * 0-dimensional tensors, so a repeat scope can rewrite them on
     * every execution (a `const Step&` read in the body of a fold is
     * evaluated once, at graph build time, and would be frozen at the
     * first iteration's values).
     *
     * `timestep` must be in the sample's dtype; `sigma` / `sigma_next`
     * in the compute dtype (float32 for half-precision samples), as in
     * the Step overload.
     */
    Tensor step(
        Scope scope,
        Tensor model_output,
        Tensor sample,
        Tensor timestep,
        Tensor sigma,
        Tensor sigma_next
    ) const;

    /**
     * @brief Mirrors scale_noise(sample, timestep, noise) with a tensor
     * timestep: x_t = t * sample + (1 - t) * noise.
     *
     * The pipeline passes the noise_aug level as a 0-dimensional tensor
     * in the sample's dtype, so t and 1 - t are evaluated in the
     * sample's dtype. The timestep is taken at face value and is not
     * looked up in the schedule.
     */
    Tensor scale_noise(
        Scope scope,
        Tensor sample,
        float timestep,
        Tensor noise
    ) const;

private:
    float shift_;
};
