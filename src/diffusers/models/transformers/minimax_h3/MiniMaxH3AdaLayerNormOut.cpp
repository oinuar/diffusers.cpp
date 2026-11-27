#include "diffusers/models/transformers/minimax_h3/MiniMaxH3AdaLayerNormOut.hpp"
#include "diffusers/models/attention/DtypeCast.hpp"
#include "nn/Linear.hpp"
#include "nn/SiLU.hpp"
#include "nn/modules/normalization/RMSNorm.hpp"

MiniMaxH3AdaLayerNormOut::MiniMaxH3AdaLayerNormOut(int64_t hidden_size, int64_t time_embed_dim, float eps)
{
    modules["norm"] = std::make_shared<RMSNorm>(hidden_size, eps, true);
    modules["linear"] = std::make_shared<Linear>(time_embed_dim, 2 * hidden_size, true);
}

Tensor MiniMaxH3AdaLayerNormOut::forward(Scope scope, Tensor hidden_states, Tensor temb, Tensor timestep_indices) {
    auto norm = std::static_pointer_cast<RMSNorm>(modules["norm"]);
    auto linear = std::static_pointer_cast<Linear>(modules["linear"]);

    // As in MiniMaxH3AdaLayerNormModulation: activate at `temb`'s
    // precision, cast to the projection's dtype after.
    SiLU act;

    auto act_out = to_dtype(scope, act.forward(scope, temb), linear->weight()->dtype());

    // The two halves of the projection are shift then scale (the
    // LTX2 / Wan output-layer order), one table row per timestep.
    auto chunks = linear->forward(scope, act_out).chunk(2, -1);

    auto shift = chunks[0];
    auto scale = chunks[1];

    // The modulation itself stays at the block stack's precision; the
    // table is addressed per row of the packed sequence.
    auto normed = norm->forward(scope, hidden_states);

    return normed * (1.0f + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices);
}
