#pragma once

#include "nn/Module.hpp"
#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"
#include <optional>

// diffusers FeedForward (models/attention.py) with the "swiglu"
// activation: net.0 = SwiGLU (fused net.0.proj -> 2 * inner_dim, chunked
// and gated), net.1 = Dropout(0.0), net.2 = Linear(inner_dim -> dim_out).
//
// `inner_dim` overrides `dim * mult` (the denoiser transformer passes an
// explicit ffn_dim). The module tree mirrors the reference:
// net.0.proj.weight / net.0.proj.bias / net.2.weight / net.2.bias.
//
class FeedForward : public Module {
public:
    FeedForward(
        int64_t dim,
        std::optional<int64_t> dim_out = std::nullopt,
        int64_t mult = 4,
        std::optional<int64_t> inner_dim = std::nullopt,
        bool bias = true
    );

    Tensor forward(Scope scope, Tensor x);

private:
    int64_t dim_out_;
};
