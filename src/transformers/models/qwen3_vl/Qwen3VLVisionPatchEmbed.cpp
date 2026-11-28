#include "transformers/models/qwen3_vl/Qwen3VLVisionPatchEmbed.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionConfig.hpp"
#include "nn/Linear.hpp"

Qwen3VLVisionPatchEmbed::Qwen3VLVisionPatchEmbed(const Qwen3VLVisionConfig& config) {
    int64_t in_features = config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size;

    modules["proj"] = std::make_shared<Linear>(in_features, config.hidden_size);
}

Tensor Qwen3VLVisionPatchEmbed::forward(Scope scope, Tensor x) {
    auto proj = std::static_pointer_cast<Linear>(modules["proj"]);

    return proj->forward(scope, x);
}
