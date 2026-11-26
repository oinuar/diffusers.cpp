#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoDownBlock3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoResnetBlock3d.hpp"
#include "diffusers/models/autoencoders/minimax_h3/MiniMaxH3VideoDownsample3d.hpp"
#include "nn/ModuleList.hpp"

MiniMaxH3VideoDownBlock3d::MiniMaxH3VideoDownBlock3d(
    int64_t in_channels,
    int64_t out_channels,
    int64_t num_layers,
    int64_t temporal_downsample_factor,
    int64_t spatial_downsample_factor,
    int64_t norm_num_groups,
    float norm_eps,
    const std::string& spatial_padding_mode
)
{
    auto resnets = std::make_shared<ModuleList>(static_cast<size_t>(num_layers));
    modules["resnets"] = resnets;

    for (auto i = 0; i < num_layers; ++i) {
        (*resnets)[static_cast<size_t>(i)] =
            std::make_shared<MiniMaxH3VideoResnetBlock3d>(
                i == 0 ? in_channels : out_channels,
                out_channels,
                norm_num_groups,
                norm_eps,
                spatial_padding_mode
            );
    }

    if (temporal_downsample_factor * spatial_downsample_factor > 1) {
        auto downsamplers = std::make_shared<ModuleList>(1);

        (*downsamplers)[0] =
            std::make_shared<MiniMaxH3VideoDownsample3d>(
                out_channels,
                out_channels,
                temporal_downsample_factor,
                spatial_downsample_factor,
                spatial_padding_mode
            );

        modules["downsamplers"] = downsamplers;
    }
}

Tensor MiniMaxH3VideoDownBlock3d::forward(Scope scope, Tensor hidden_states) {
    auto resnets = std::static_pointer_cast<ModuleList>(modules["resnets"]);

    for (auto i = 0; i < resnets->size(); ++i) {
        auto resnet = std::static_pointer_cast<MiniMaxH3VideoResnetBlock3d>((*resnets)[static_cast<size_t>(i)]);
        hidden_states = resnet->forward(scope, hidden_states);
    }

    if (modules.find("downsamplers") != modules.end()) {
        auto downsamplers = std::static_pointer_cast<ModuleList>(modules["downsamplers"]);

        for (auto i = 0; i < downsamplers->size(); ++i) {
            auto downsampler = std::static_pointer_cast<MiniMaxH3VideoDownsample3d>((*downsamplers)[static_cast<size_t>(i)]);
            hidden_states = downsampler->forward(scope, hidden_states);
        }
    }

    return hidden_states;
}
