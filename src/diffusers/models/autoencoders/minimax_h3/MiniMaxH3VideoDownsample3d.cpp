#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoDownsample3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoCausalConv3d.hpp"

MiniMaxH3VideoDownsample3d::MiniMaxH3VideoDownsample3d(
    int64_t in_channels,
    int64_t out_channels,
    int64_t temporal_stride,
    int64_t spatial_stride,
    const std::string& spatial_padding_mode
)
    : spatial_stride_(spatial_stride),
      spatial_padding_mode_(spatial_padding_mode)
{
    std::array<int64_t, 3> kernel_size = {3, 3, 3};
    std::array<int64_t, 3> stride = {temporal_stride, spatial_stride, spatial_stride};

    modules["conv"] =
        std::make_shared<MiniMaxH3VideoCausalConv3d>(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            0, // spatial_padding
            2, // temporal_padding
            spatial_padding_mode
        );
}

Tensor MiniMaxH3VideoDownsample3d::forward(Scope scope, Tensor hidden_states) {
    if (spatial_stride_ == 2) {
        // Asymmetric bottom/right pad of 1.
        hidden_states = hidden_states.pad(
            {
                0,
                1,
                0,
                1
            },
            spatial_padding_mode_
        );
    }

    auto conv = std::static_pointer_cast<MiniMaxH3VideoCausalConv3d>(modules["conv"]);
    return conv->forward(scope, hidden_states);
}
