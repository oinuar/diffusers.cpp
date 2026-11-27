#pragma once

#include "nn/Module.hpp"
#include "nn/Linear.hpp"
#include "nn/SiLU.hpp"
#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"

// diffusers SwiGLU (models/activations.py): a fused
// proj (dim_in -> 2 * dim_out) whose output is chunked down the middle,
// the second half SiLU-activated, the halves multiplied:
//
//     (x | gate) -> x * silu(gate)
//
class SwiGLU : public Module {
public:
    SwiGLU(int64_t dim_in, int64_t dim_out, bool bias) {
        modules["proj"] = std::make_shared<Linear>(dim_in, 2 * dim_out, bias);
        modules["activation"] = std::make_shared<SiLU>();
    }

    Tensor forward(Scope scope, Tensor x) {
        auto proj = std::static_pointer_cast<Linear>(modules["proj"]);
        auto activation = std::static_pointer_cast<SiLU>(modules["activation"]);

        auto chunks = proj->forward(scope, x).chunk(2, -1);

        return chunks[0] * activation->forward(scope, chunks[1]);
    }
};
