#pragma once

#include "nn/Module.hpp"

struct Qwen3VLVisionConfig;

/**
 * The Qwen3-VL vision tower's patch projection
 * (transformers 5.24.1, Qwen3VLVisionPatchEmbed).
 *
 * The reference is a Conv3d(in_channels, embed_dim, kernel =
 * (temporal_patch_size, patch_size, patch_size), stride = kernel,
 * bias) applied to the processor's (num_patches, C, T, H, W)
 * pixel tensor: with the kernel covering the whole (T, H, W)
 * extent of every patch, each output row is the dot product of
 * one flattened patch with one output-channel row of the weight
 * -- a plain (embed_dim, C * T * H * W) linear layer, the
 * weight's flat row-major layout identical to the checkpoint's
 * (OC, IC, T, H, W) conv weight. The module is a Linear under
 * the checkpoint path (patch_embed.proj.*), so the C++ test
 * passes the conv weight flattened to (OC, -1).
 */
class Qwen3VLVisionPatchEmbed : public Module {
public:
    Qwen3VLVisionPatchEmbed(const Qwen3VLVisionConfig& config);

    /**
     * x: (num_patches, in_channels * temporal_patch_size *
     * patch_size * patch_size); out: (num_patches, hidden_size).
     */
    Tensor forward(Scope scope, Tensor x);
};
