#pragma once

#include "nn/Module.hpp"

struct Qwen3VLTextConfig;
struct Qwen3VLVisionConfig;

class Qwen3VLModel;

/**
 * The Qwen3-VL generation shell (transformers 5.24.1,
 * Qwen3VLForConditionalGeneration): the Qwen3VLModel (visual +
 * language_model) + the lm_head, mirroring the HF state-dict
 * paths (model.*, lm_head.*).
 *
 * The pipeline drives the Qwen3VLModel's forward directly
 * (text_encoder.model in the reference block); the lm_head is
 * held for state-dict / checkpoint completeness.
 */
class Qwen3VLForConditionalGeneration : public Module {
public:
    Qwen3VLForConditionalGeneration(const Qwen3VLTextConfig& text_config, const Qwen3VLVisionConfig& vision_config);

    Qwen3VLModel& model();
};
