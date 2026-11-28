#pragma once

#include "nn/Module.hpp"

struct Qwen3VLTextConfig;

/**
 * The Qwen3-VL text tower's MLP (transformers 5.24.1,
 * Qwen3VLTextMLP) -- the same math as Qwen3MLP (gate * up with
 * SiLU, no biases).
 */
class Qwen3VLTextMLP : public Module {
public:
    Qwen3VLTextMLP(const Qwen3VLTextConfig& config);

    Tensor forward(Scope scope, Tensor x);
};
