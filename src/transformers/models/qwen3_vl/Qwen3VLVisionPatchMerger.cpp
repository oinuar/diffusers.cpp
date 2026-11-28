#include "transformers/models/qwen3_vl/Qwen3VLVisionPatchMerger.hpp"
#include "transformers/models/qwen3_vl/Qwen3VLVisionConfig.hpp"
#include "nn/Linear.hpp"
#include "nn/modules/normalization/LayerNorm.hpp"
#include "ggml/Tensor.hpp"

Qwen3VLVisionPatchMerger::Qwen3VLVisionPatchMerger(
    const Qwen3VLVisionConfig& config,
    bool use_postshuffle_norm
)
    : use_postshuffle_norm_(use_postshuffle_norm)
{
    int64_t merged_size = config.hidden_size * config.spatial_merge_size * config.spatial_merge_size;

    modules["norm"] = std::make_shared<LayerNorm>(
        use_postshuffle_norm ? merged_size : config.hidden_size,
        1e-06f
    );
    modules["linear_fc1"] = std::make_shared<Linear>(merged_size, merged_size);
    modules["linear_fc2"] = std::make_shared<Linear>(merged_size, config.out_hidden_size);
}

Tensor Qwen3VLVisionPatchMerger::forward(Scope scope, Tensor x) {
    auto norm = std::static_pointer_cast<LayerNorm>(modules["norm"]);
    auto linear_fc1 = std::static_pointer_cast<Linear>(modules["linear_fc1"]);
    auto linear_fc2 = std::static_pointer_cast<Linear>(modules["linear_fc2"]);

    auto merged_rows = x.shape()[0] / 4;
    auto merged_size = x.shape()[1] * 4;

    // self.norm(x.view(-1, merged) if postshuffle else x).view(-1, merged)
    if (use_postshuffle_norm_)
        x = x.reshape({merged_rows, merged_size});

    x = norm->forward(scope, x);

    if (!use_postshuffle_norm_)
        x = x.reshape({merged_rows, merged_size});

    return linear_fc2->forward(scope, gelu(linear_fc1->forward(scope, x)));
}
