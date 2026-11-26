#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoEncoder3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoCausalConv3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoDownBlock3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoGroupNorm.hpp"
#include "nn/ModuleList.hpp"
#include "ggml/Runtime.hpp"

namespace {

// F.silu
Tensor silu(Scope scope, Tensor x) {
    return x * Tensor(scope.runtime().sigmoid(*x), x.shape());
}

}

MiniMaxH3VideoEncoder3d::MiniMaxH3VideoEncoder3d(
    int64_t in_channels,
    int64_t out_channels,
    std::vector<int64_t> block_out_channels,
    int64_t layers_per_block,
    std::vector<int64_t> spatial_downsample_factors,
    std::vector<int64_t> temporal_downsample_factors,
    int64_t norm_num_groups,
    float norm_eps,
    const std::string& spatial_padding_mode
)
{
    modules["conv_in"] =
        std::make_shared<MiniMaxH3VideoCausalConv3d>(
            in_channels,
            block_out_channels[0],
            3, // kernel_size
            1, // stride
            1, // spatial_padding
            2, // temporal_padding
            spatial_padding_mode
        );

    auto down_blocks = std::make_shared<ModuleList>(block_out_channels.size());
    modules["down_blocks"] = down_blocks;

    for (size_t i = 0; i < block_out_channels.size(); ++i) {
        (*down_blocks)[i] =
            std::make_shared<MiniMaxH3VideoDownBlock3d>(
                i == 0 ? block_out_channels[0] : block_out_channels[i - 1],
                block_out_channels[i],
                layers_per_block,
                temporal_downsample_factors[i],
                spatial_downsample_factors[i],
                norm_num_groups,
                norm_eps,
                spatial_padding_mode
            );
    }

    modules["norm_out"] =
        std::make_shared<MiniMaxH3VideoGroupNorm>(
            norm_num_groups,
            block_out_channels.back(),
            norm_eps,
            true // affine
        );

    modules["conv_out"] =
        std::make_shared<MiniMaxH3VideoCausalConv3d>(
            block_out_channels.back(),
            out_channels,
            3, // kernel_size
            1, // stride
            1, // spatial_padding
            2, // temporal_padding
            spatial_padding_mode
        );
}

Tensor MiniMaxH3VideoEncoder3d::forward(Scope scope, Tensor hidden_states) {
    auto conv_in = std::static_pointer_cast<MiniMaxH3VideoCausalConv3d>(modules["conv_in"]);
    hidden_states = conv_in->forward(scope, hidden_states);

    auto down_blocks = std::static_pointer_cast<ModuleList>(modules["down_blocks"]);

    for (auto i = 0; i < down_blocks->size(); ++i) {
        auto down_block = std::static_pointer_cast<MiniMaxH3VideoDownBlock3d>((*down_blocks)[static_cast<size_t>(i)]);
        hidden_states = down_block->forward(scope, hidden_states);
    }

    auto norm_out = std::static_pointer_cast<MiniMaxH3VideoGroupNorm>(modules["norm_out"]);
    hidden_states = silu(scope, norm_out->forward(scope, hidden_states));

    auto conv_out = std::static_pointer_cast<MiniMaxH3VideoCausalConv3d>(modules["conv_out"]);
    return conv_out->forward(scope, hidden_states);
}
