#include "transformers/models/qwen3_vl/Qwen3VLForConditionalGeneration.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLModel.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLTextConfig.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionConfig.hpp"
#include "nn/Linear.hpp"

Qwen3VLForConditionalGeneration::Qwen3VLForConditionalGeneration(
    const Qwen3VLTextConfig& text_config,
    const Qwen3VLVisionConfig& vision_config
)
    : text_config_(text_config) {
    modules["model"] = std::make_shared<Qwen3VLModel>(text_config, vision_config);

    modules["lm_head"] = std::make_shared<Linear>(text_config.hidden_size, text_config.vocab_size, false);
}

Qwen3VLModel& Qwen3VLForConditionalGeneration::model() {
    return *std::static_pointer_cast<Qwen3VLModel>(modules["model"]);
}

const Qwen3VLTextConfig& Qwen3VLForConditionalGeneration::text_config() const {
    return text_config_;
}
