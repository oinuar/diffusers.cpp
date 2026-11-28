#include "transformers/models/qwen3_vl/Qwen3VLVisionMLP.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionConfig.hpp"
#include "nn/Linear.hpp"
#include "ggml/Tensor.hpp"

Qwen3VLVisionMLP::Qwen3VLVisionMLP(const Qwen3VLVisionConfig& config) {
    modules["linear_fc1"] = std::make_shared<Linear>(config.hidden_size, config.intermediate_size);
    modules["linear_fc2"] = std::make_shared<Linear>(config.intermediate_size, config.hidden_size);
}

Tensor Qwen3VLVisionMLP::forward(Scope scope, Tensor x) {
    auto linear_fc1 = std::static_pointer_cast<Linear>(modules["linear_fc1"]);
    auto linear_fc2 = std::static_pointer_cast<Linear>(modules["linear_fc2"]);

    return linear_fc2->forward(scope, gelu_tanh(linear_fc1->forward(scope, x)));
}
