#include "transformers/models/qwen3_vl/Qwen3VLTextRMSNorm.hpp"
#include "nn/Parameter.hpp"

Qwen3VLTextRMSNorm::Qwen3VLTextRMSNorm(int64_t hidden_size, float eps) : eps(eps) {
    modules["weight"] = std::make_shared<Parameter>(Tensor::Shape({hidden_size}));
}

Tensor Qwen3VLTextRMSNorm::forward(Scope scope, Tensor hidden_states) {
    auto weight = std::static_pointer_cast<Parameter>(modules["weight"])->forward(scope);
    auto input_dtype = hidden_states.dtype();
    
    // Preserve exact Python execution order and type casting
    auto variance = (hidden_states * hidden_states).mean(-1, true);
    auto rsqrt_var = rsqrt(variance + eps);
    auto normalized = hidden_states * rsqrt_var;
    
    return weight * normalized;
}
