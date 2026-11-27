#include "diffusers/models/transformers/minimax_h3/MiniMaxH3AdaLayerNormModulation.hpp"
#include "diffusers/models/attention/DtypeCast.hpp"
#include "nn/Linear.hpp"
#include "nn/SiLU.hpp"

MiniMaxH3AdaLayerNormModulation::MiniMaxH3AdaLayerNormModulation(int64_t time_embed_dim, int64_t hidden_size)
    : hidden_size_(hidden_size)
{
    modules["linear"] =
        std::make_shared<Linear>(time_embed_dim, 6 * hidden_size * MINIMAX_H3_MODALITY_NUM, true);
}

std::array<Tensor, 6> MiniMaxH3AdaLayerNormModulation::forward(Scope scope, Tensor temb) {
    auto linear = std::static_pointer_cast<Linear>(modules["linear"]);

    // The activation runs at `temb`'s own precision (float32, since
    // `time_embedder` is a float32 module in this mixed-precision
    // checkpoint) and only its result is cast to the projection's
    // dtype; the cast is a no-op when they already agree. Every block
    // reads the same `temb`, so a rounding applied before the
    // activation would bias every block's modulation parameters
    // identically at every sampling step.
    SiLU act;

    auto act_out = to_dtype(scope, act.forward(scope, temb), linear->weight()->dtype());

    // (num_timesteps, 6 * hidden * 3) ->
    // (num_timesteps * 3, 6 * hidden), the [t0_mod0, t0_mod1, ...]
    // row layout, chunked into the six modulations.
    auto mod = linear->forward(scope, act_out).reshape({-1, 6 * hidden_size_});

    auto chunks = mod.chunk(6, -1);

    return {chunks[0], chunks[1], chunks[2], chunks[3], chunks[4], chunks[5]};
}
