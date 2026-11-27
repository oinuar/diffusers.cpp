#include "diffusers/models/autoencoders/minimax_h3_audio/MiniMaxH3AudioGeGluMlp.hpp"
#include "nn/Linear.hpp"
#include "nn/modules/normalization/LayerNorm.hpp"

MiniMaxH3AudioGeGluMlp::MiniMaxH3AudioGeGluMlp(
    int64_t in_features,
    int64_t hidden_features
)
{
    modules["norm"] = std::make_shared<LayerNorm>(in_features);
    modules["w0"] = std::make_shared<Linear>(in_features, hidden_features);
    modules["w1"] = std::make_shared<Linear>(in_features, hidden_features);
    modules["w2"] = std::make_shared<Linear>(hidden_features, in_features);
}

Tensor MiniMaxH3AudioGeGluMlp::forward(Scope scope, Tensor x) {
    auto norm = std::static_pointer_cast<LayerNorm>(modules["norm"]);
    auto w0 = std::static_pointer_cast<Linear>(modules["w0"]);
    auto w1 = std::static_pointer_cast<Linear>(modules["w1"]);
    auto w2 = std::static_pointer_cast<Linear>(modules["w2"]);

    x = norm->forward(scope, x);
    x = gelu_tanh(w0->forward(scope, x)) * w1->forward(scope, x);
    return w2->forward(scope, x);
}
