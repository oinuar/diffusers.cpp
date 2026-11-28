#pragma once

#include "nn/Module.hpp"

struct Qwen3VLVisionConfig;

/**
 * The Qwen3-VL vision tower's MLP (transformers 5.24.1,
 * Qwen3VLVisionMLP): fc1 -> gelu_pytorch_tanh -> fc2, both
 * linear layers with biases (the released config's
 * hidden_act is "gelu_pytorch_tanh").
 */
class Qwen3VLVisionMLP : public Module {
public:
    Qwen3VLVisionMLP(const Qwen3VLVisionConfig& config);

    Tensor forward(Scope scope, Tensor x);
};
