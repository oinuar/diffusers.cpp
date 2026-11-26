#pragma once

#include "nn/Module.hpp"
#include <string>
#include <vector>

// The MiniMax-H3 causal 3-D CNN video encoder
// (autoencoder_kl_minimax_h3.py, MiniMaxH3VideoEncoder3d): a conv_in,
// one DownBlock3d per `block_out_channels` level, a temporal-isolated
// GroupNorm + SiLU, and a conv_out.
//
// `block_out_channels` gives the channel count of every level; the
// per-level spatial / temporal downsample factors multiply out to the
// total compression ratios.
//
// The data travels as a channel-first 4-D volume (C, T, H, W), batch 1.
class MiniMaxH3VideoEncoder3d : public Module {
public:
    MiniMaxH3VideoEncoder3d(
        int64_t in_channels = 3,
        int64_t out_channels = 48,
        std::vector<int64_t> block_out_channels = {128, 256, 256, 512, 512, 1024},
        int64_t layers_per_block = 2,
        std::vector<int64_t> spatial_downsample_factors = {2, 2, 2, 2, 1, 1},
        std::vector<int64_t> temporal_downsample_factors = {1, 2, 2, 1, 1, 1},
        int64_t norm_num_groups = 32,
        float norm_eps = 1e-6f,
        const std::string& spatial_padding_mode = "reflect"
    );

    Tensor forward(Scope scope, Tensor hidden_states);
};
