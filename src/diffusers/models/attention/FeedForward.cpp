#include "diffusers/models/attention/FeedForward.hpp"
#include "diffusers/models/attention/SwiGLU.hpp"
#include "nn/ModuleList.hpp"
#include "nn/Dropout.hpp"
#include "nn/Linear.hpp"

FeedForward::FeedForward(
    int64_t dim,
    std::optional<int64_t> dim_out,
    int64_t mult,
    std::optional<int64_t> inner_dim,
    bool bias
) {
    auto inner = inner_dim.value_or(dim * mult);

    dim_out_ = dim_out.value_or(dim);

    modules["net"] = std::shared_ptr<ModuleList>(new ModuleList({
        std::make_shared<SwiGLU>(dim, inner, bias),
        std::make_shared<Dropout>(0.0),
        std::make_shared<Linear>(inner, dim_out_, bias)
    }));
}

Tensor FeedForward::forward(Scope scope, Tensor x) {
    auto net = std::static_pointer_cast<ModuleList>(modules["net"]);

    auto swiglu = std::static_pointer_cast<SwiGLU>((*net)[0]);
    auto dropout = std::static_pointer_cast<Dropout>((*net)[1]);
    auto proj = std::static_pointer_cast<Linear>((*net)[2]);

    x = swiglu->forward(scope, x);
    x = dropout->forward(scope, x);

    return proj->forward(scope, x);
}
