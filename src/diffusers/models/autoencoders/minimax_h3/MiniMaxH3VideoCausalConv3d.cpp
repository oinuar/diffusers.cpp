#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoCausalConv3d.hpp"

namespace {

std::array<int64_t, 3> axis3(int64_t value) {
    return {value, value, value};
}

}

MiniMaxH3VideoCausalConv3d::MiniMaxH3VideoCausalConv3d(
    int64_t in_channels,
    int64_t out_channels,
    int64_t kernel_size,
    int64_t stride,
    int64_t spatial_padding,
    int64_t temporal_padding,
    const std::string& spatial_padding_mode
)
    : MiniMaxH3VideoCausalConv3d(
        in_channels,
        out_channels,
        axis3(kernel_size),
        axis3(stride),
        spatial_padding,
        temporal_padding,
        spatial_padding_mode
    )
{
}

MiniMaxH3VideoCausalConv3d::MiniMaxH3VideoCausalConv3d(
    int64_t in_channels,
    int64_t out_channels,
    std::array<int64_t, 3> kernel_size,
    std::array<int64_t, 3> stride,
    int64_t spatial_padding,
    int64_t temporal_padding,
    const std::string& spatial_padding_mode
)
    : Conv3d(
        in_channels,
        out_channels,
        kernel_size,
        stride,
        {0, 0, 0}, // padding
        {1, 1, 1}, // dilation
        true // bias
    ),
      spatial_padding_(spatial_padding),
      temporal_padding_(temporal_padding),
      spatial_padding_mode_(spatial_padding_mode)
{
}

Tensor MiniMaxH3VideoCausalConv3d::forward(Scope scope, Tensor x) {
    // Symmetric spatial padding over H and W (the two innermost axes).
    if (spatial_padding_ > 0) {
        x = x.pad(
            {
                spatial_padding_,
                spatial_padding_,
                spatial_padding_,
                spatial_padding_
            },
            spatial_padding_mode_
        );
    }

    // Causal temporal padding: `temporal_padding` zero frames prepended,
    // none appended.
    if (temporal_padding_ > 0) {
        x = x.pad(
            {
                0,
                0,
                0,
                0,
                temporal_padding_,
                0
            }
        );
    }

    return Conv3d::forward(scope, x);
}
