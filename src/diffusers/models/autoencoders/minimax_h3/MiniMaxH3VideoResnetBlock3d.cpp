#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoResnetBlock3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoCausalConv3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoGroupNorm.hpp"
#include "ggml/Runtime.hpp"

namespace {

// F.silu
Tensor silu(Scope scope, Tensor x) {
    return x * Tensor(scope.runtime().sigmoid(*x), x.shape());
}

}

MiniMaxH3VideoResnetBlock3d::MiniMaxH3VideoResnetBlock3d(
    int64_t in_channels,
    int64_t out_channels,
    int64_t norm_num_groups,
    float norm_eps,
    const std::string& spatial_padding_mode
)
{
    modules["norm1"] =
        std::make_shared<MiniMaxH3VideoGroupNorm>(
            norm_num_groups,
            in_channels,
            norm_eps,
            true // affine
        );

    modules["conv1"] =
        std::make_shared<MiniMaxH3VideoCausalConv3d>(
            in_channels,
            out_channels,
            3, // kernel_size
            1, // stride
            1, // spatial_padding
            2, // temporal_padding
            spatial_padding_mode
        );

    modules["norm2"] =
        std::make_shared<MiniMaxH3VideoGroupNorm>(
            norm_num_groups,
            out_channels,
            norm_eps,
            true // affine
        );

    modules["conv2"] =
        std::make_shared<MiniMaxH3VideoCausalConv3d>(
            out_channels,
            out_channels,
            3, // kernel_size
            1, // stride
            1, // spatial_padding
            2, // temporal_padding
            spatial_padding_mode
        );

    if (in_channels != out_channels) {
        modules["conv_shortcut"] =
            std::make_shared<MiniMaxH3VideoCausalConv3d>(
                in_channels,
                out_channels,
                1 // kernel_size
            );
    }
}

Tensor MiniMaxH3VideoResnetBlock3d::forward(Scope scope, Tensor hidden_states) {
    auto residual = hidden_states;

    auto norm1 = std::static_pointer_cast<MiniMaxH3VideoGroupNorm>(modules["norm1"]);
    hidden_states = silu(scope, norm1->forward(scope, hidden_states));

    auto conv1 = std::static_pointer_cast<MiniMaxH3VideoCausalConv3d>(modules["conv1"]);
    hidden_states = conv1->forward(scope, hidden_states);

    auto norm2 = std::static_pointer_cast<MiniMaxH3VideoGroupNorm>(modules["norm2"]);
    hidden_states = silu(scope, norm2->forward(scope, hidden_states));

    auto conv2 = std::static_pointer_cast<MiniMaxH3VideoCausalConv3d>(modules["conv2"]);
    hidden_states = conv2->forward(scope, hidden_states);

    if (modules.find("conv_shortcut") != modules.end()) {
        auto conv_shortcut = std::static_pointer_cast<MiniMaxH3VideoCausalConv3d>(modules["conv_shortcut"]);
        residual = conv_shortcut->forward(scope, residual);
    }

    return residual + hidden_states;
}
