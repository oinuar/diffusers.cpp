#pragma once

#include "nn/Module.hpp"

/**
 * The Qwen3-VL text tower's RMSNorm (transformers 5.24.1,
 * Qwen3VLTextRMSNorm) -- the same math as Qwen3RMSNorm.
 */
class Qwen3VLTextRMSNorm : public Module {
public:
    Qwen3VLTextRMSNorm(int64_t hidden_size, float eps = 1e-6f);

    Tensor forward(Scope scope, Tensor hidden_states);

private:
    int64_t hidden_size;
    float eps;
};
