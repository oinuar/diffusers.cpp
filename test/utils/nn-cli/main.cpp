#include "../TestCLI.hpp"
#include "nn/RethrowVisitor.hpp"

#include "nn/Linear.hpp"
#include "nn/SiLU.hpp"
#include "nn/Embedding.hpp"
#include "nn/modules/normalization/RMSNorm.hpp"
#include "nn/modules/normalization/LayerNorm.hpp"
#include "nn/modules/normalization/GroupNorm.hpp"
#include "nn/modules/conv/Conv2d.hpp"
#include "nn/modules/conv/Conv3d.hpp"
#include "nn/modules/conv/Conv1d.hpp"
#include "nn/modules/conv/ConvTranspose1d.hpp"
#include "nn/attention/ScaledDotProductAttention.hpp"
#include "nn/attention/FlashAttentionOp.hpp"

#include <array>
#include <numeric>
#include <stdexcept>

namespace {

// Expand a scalar (1 value) to a 3-tuple (3 values), mirroring the
// int / per-axis argument shapes of nn.Conv3d.
std::array<int64_t, 3> conv3d_axis(const char* name, const std::vector<int64_t>& values) {
    if (values.size() == 1)
        return {values[0], values[0], values[0]};

    if (values.size() == 3)
        return {values[0], values[1], values[2]};

    throw std::runtime_error(std::string(name) + ": expected 1 or 3 values, got " + std::to_string(values.size()));
}

}

class TestNnCLI : public TestCLI {
public:
    TestNnCLI(int argc, char** argv) : TestCLI(argc, argv) {}

    template <class Act>
    class MLP : public Module {
    public:
        MLP() {
            modules["fc1"] = std::make_shared<Linear>(8, 16);
            modules["act"] = std::make_shared<Act>();
            modules["fc2"] = std::make_shared<Linear>(16, 8);
        }

        Tensor forward(Scope scope, Tensor x) {
            x = std::static_pointer_cast<Linear>(modules["fc1"])->forward(scope, x);
            x = std::static_pointer_cast<Act>(modules["act"])->forward(scope, x);
            return std::static_pointer_cast<Linear>(modules["fc2"])->forward(scope, x);
        }
    };

    // random models; the planner does not care about values.)
    class CreateEmptyParametersVisitor : public Visitor {
    public:
        CreateEmptyParametersVisitor(Scope scope) : scope_(scope) {}

        void visit(Parameter& parameter, std::vector<std::string> path) override {
            std::string name;
            for (size_t i = 0; i < path.size(); ++i)
                name += (i ? "." : "") + path[i];

            Tensor::Shape shape = parameter.shape();
            Tensor t = Tensor(scope_.runtime().new_tensor(GGML_TYPE_F32, (int)shape.rank(), shape.data()), shape);
            ggml_set_name(*t, name.c_str());
            parameter.set(std::move(t));
        }

    private:
        Scope scope_;
    };

    virtual Computation<std::vector<Tensor>> compute(Context& context) {
        if (args_.get(0) == "Linear") {
            Computation<void> computation({&context});

            auto in_features = args_.get_one<int64_t>("--in_features");
            auto out_features = args_.get_one<int64_t>("--out_features");
            auto bias = args_.get_optional<bool>("--bias").value_or(true);
            auto x = args_.get_one<Computation<Tensor>>("--x", {computation});

            Linear model(in_features, out_features, bias);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *x);
            });

            return Computation<Tensor>::all(result);
        }
        
        if (args_.get(0) == "SiLU") {
            Computation<void> computation({&context});

            auto x = args_.get_one<Computation<Tensor>>("--x", {computation});

            SiLU model;

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *x);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "RMSNorm") {
            Computation<void> computation({&context});

            auto dim = args_.get_one<int64_t>("--dim");
            auto eps = args_.get_optional<float>("--eps").value_or(1e-5f);
            auto elementwise_affine = args_.get_optional<bool>("--elementwise_affine").value_or(true);
            auto x = args_.get_one<Computation<Tensor>>("--x", {computation});

            RMSNorm model(dim, eps, elementwise_affine);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *x);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "LayerNorm") {
            Computation<void> computation({&context});

            auto dim = args_.get_one<int64_t>("--dim");
            auto eps = args_.get_optional<float>("--eps").value_or(1e-5f);
            auto elementwise_affine = args_.get_optional<bool>("--elementwise_affine").value_or(true);
            auto bias = args_.get_optional<bool>("--bias").value_or(true);
            auto x = args_.get_one<Computation<Tensor>>("--x", {computation});

            LayerNorm model(dim, eps, elementwise_affine, bias);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *x);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "GroupNorm") {
            Computation<void> computation({&context});

            auto num_groups = args_.get_one<int64_t>("--num_groups");
            auto num_channels = args_.get_one<int64_t>("--num_channels");
            auto eps = args_.get_optional<float>("--eps").value_or(1e-5f);
            auto affine = args_.get_optional<bool>("--affine").value_or(true);
            auto bias = args_.get_optional<bool>("--bias").value_or(true);
            auto input = args_.get_one<Computation<Tensor>>("--input", {computation});

            GroupNorm model(num_groups, num_channels, eps, affine, bias);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *input);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Conv2d") {
            Computation<void> computation({&context});

            auto in_channels = args_.get_one<int64_t>("--in_channels");
            auto out_channels = args_.get_one<int64_t>("--out_channels");
            auto kernel_size = args_.get_one<int64_t>("--kernel_size");
            auto stride = args_.get_optional<int64_t>("--stride").value_or(1);
            auto padding = args_.get_optional<int64_t>("--padding").value_or(0);
            auto bias = args_.get_optional<bool>("--bias").value_or(true);
            auto x = args_.get_one<Computation<Tensor>>("--x", {computation});

            Conv2d model(in_channels, out_channels, kernel_size, stride, padding, bias);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *x);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Conv3d") {
            Computation<void> computation({&context});

            auto in_channels = args_.get_one<int64_t>("--in_channels");
            auto out_channels = args_.get_one<int64_t>("--out_channels");
            auto kernel_size = conv3d_axis("Conv3d --kernel_size", args_.get_many<int64_t>("--kernel_size"));
            auto stride = conv3d_axis("Conv3d --stride", args_.get_many<int64_t>("--stride"));
            auto padding = conv3d_axis("Conv3d --padding", args_.get_many<int64_t>("--padding"));
            auto dilation = conv3d_axis("Conv3d --dilation", args_.get_many<int64_t>("--dilation"));
            auto bias = args_.get_optional<bool>("--bias").value_or(true);
            auto x = args_.get_one<Computation<Tensor>>("--x", {computation});
            auto x_perm = args_.get_optional<Tensor::Shape>("--x_perm");

            Conv3d model(in_channels, out_channels, kernel_size, stride, padding, dilation, bias);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                auto input = *x;

                // The --x_perm view rebuilds the non-contiguous volume
                // the test passed from its contiguous storage layout.
                if (x_perm)
                    input = input.permute(*x_perm);

                return model.forward(scope, input);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "FlashAttention") {
            Computation<void> computation({&context});

            auto q = args_.get_one<Computation<Tensor>>("--q", {computation});
            auto k = args_.get_one<Computation<Tensor>>("--k", {computation});
            auto v = args_.get_one<Computation<Tensor>>("--v", {computation});
            auto mask = args_.get_optional<Computation<Tensor>>("--mask", {computation});

            FlashAttentionOp attention;

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return attention(scope.context(), *q, *k, *v, mask ? std::make_optional(**mask) : std::nullopt);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Embedding") {
            Computation<void> computation({&context});

            auto num_embeddings = args_.get_one<int64_t>("--num_embeddings");
            auto embedding_dim = args_.get_one<int64_t>("--embedding_dim");
            auto padding_idx = args_.get_optional<int64_t>("--padding_idx");
            auto input = args_.get_one<Computation<Tensor>>("--input", {computation, Tensor::DType<int32_t>::value});

            Embedding model(num_embeddings, embedding_dim, padding_idx);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *input);
            });

            return Computation<Tensor>::all(result);
        }
        
        if (args_.get(0) == "ShardedMLP") {
            Computation<void> computation({&context});
            MLP<SiLU> model;

            CreateEmptyParametersVisitor create_parameters(context);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto x = computation.bind([&]() {
                Scope scope(context);
                return Tensor::empty<float>(Tensor::Shape{2, 3, 4, 8}).input();
            });

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *x);
            });

            return Computation<Tensor>::all(result);
        }
        if (args_.get(0) == "Conv1d") {
            Computation<void> computation({&context});

            auto in_channels = args_.get_one<int64_t>("--in_channels");
            auto out_channels = args_.get_one<int64_t>("--out_channels");
            auto kernel_size = args_.get_one<int64_t>("--kernel_size");
            auto stride = args_.get_optional<int64_t>("--stride").value_or(1);
            auto padding = args_.get_optional<int64_t>("--padding").value_or(0);
            auto dilation = args_.get_optional<int64_t>("--dilation").value_or(1);
            auto bias = args_.get_optional<bool>("--bias").value_or(true);
            auto x = args_.get_one<Computation<Tensor>>("--x", {computation});
            auto x_perm = args_.get_optional<Tensor::Shape>("--x_perm");

            Conv1d model(in_channels, out_channels, kernel_size, stride, padding, dilation, bias);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                auto input = *x;

                // The --x_perm view rebuilds the non-contiguous (C, L)
                // signal the test passed from its contiguous storage
                // layout.
                if (x_perm)
                    input = input.permute(*x_perm);

                return model.forward(scope, input);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "ConvTranspose1d") {
            Computation<void> computation({&context});

            auto in_channels = args_.get_one<int64_t>("--in_channels");
            auto out_channels = args_.get_one<int64_t>("--out_channels");
            auto kernel_size = args_.get_one<int64_t>("--kernel_size");
            auto stride = args_.get_optional<int64_t>("--stride").value_or(1);
            auto padding = args_.get_optional<int64_t>("--padding").value_or(0);
            auto output_padding = args_.get_optional<int64_t>("--output_padding").value_or(0);
            auto dilation = args_.get_optional<int64_t>("--dilation").value_or(1);
            auto bias = args_.get_optional<bool>("--bias").value_or(true);
            auto x = args_.get_one<Computation<Tensor>>("--x", {computation});

            ConvTranspose1d model(in_channels, out_channels, kernel_size, stride, padding, output_padding, dilation, bias);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *x);
            });

            return Computation<Tensor>::all(result);
        }


        throw std::runtime_error("Uknown command: " + args_.get(0));
    }
};

int main(int argc, char** argv) {
    TestNnCLI cli(argc, argv);
    return cli.main();
}
