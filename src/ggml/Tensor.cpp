#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"
#include "ggml/Context.hpp"
#include "ggml/Runtime.hpp"
#include <limits>
#include <sstream>
#include <algorithm>

namespace {

// ggml's elementwise binary ops natively broadcast their second argument
// against the first: for every dim i, src[0]->ne[i] % src[1]->ne[i] must be
// zero, and the result takes src[0]'s shape. The first argument must already
// be a broadcast superset of the second — one operand at a time. The binary
// operators rely on this native broadcast exclusively: no expand/REPEAT
// fallback is ever inserted, which matters for the tensor-parallel meta
// device, where GGML_OP_REPEAT is only supported with mirrored operands.
//
// True if a's shape is a broadcast superset of b's shape: every dim of a is
// a multiple of the matching dim of b (missing dims count as 1).
bool ggml_broadcasts(const Tensor::Shape& a, const Tensor::Shape& b) {
    const int64_t rank = std::max(a.rank(), b.rank());

    for (int64_t i = 0; i < rank; ++i) {
        // Shape stores dims in ggml order (ne_[0] is the fastest dim), and a
        // rank-0 (scalar) shape is backed by a ggml tensor with ne {1,1,1,1}.
        const int64_t da = (a.rank() == 0 || i >= a.rank()) ? 1 : a.data()[i];
        const int64_t db = (b.rank() == 0 || i >= b.rank()) ? 1 : b.data()[i];

        if (db == 0 || da % db != 0)
            return false;
    }

    return true;
}

// The broadcast target of two broadcastable shapes is a broadcast superset
// of both operands (every target dim is a multiple of the matching dim of
// each operand, missing dims counting as 1), so every operand can be lifted
// to the target shape with a single native broadcast. When an operand cannot
// go into the first argument slot directly (neither shape is a superset of
// the other, or the op is not commutative), it is lifted by combining it
// with the identity element of the op created in the target shape: 0 + x ==
// x for +, -, / and 1 * x == x for *. The combination broadcasts natively
// and its result already has the target shape, so it can be combined
// natively with the other operand.
Tensor native_broadcast_identity(const Tensor::Shape& shape, ggml_type type, float value) {
    auto blank = Tensor::empty(shape, type);
    return Tensor(Scope::runtime().fill(*blank, value), shape);
}

}
std::string Tensor::Shape::to_string() const {
    std::ostringstream oss;
    oss << '(';

    for (auto i = 0; i < rank(); ++i) {
        if (i > 0)
            oss << ", ";
        oss << (*this)[i];
    }

    oss << ')';
    return oss.str();
}

Tensor Tensor::contiguous() const {
    throw_if_not_valid();
    return Tensor(Scope::runtime().cont(t_), shape_);
}

Tensor Tensor::clone() const {
    return Tensor(Scope::runtime().dup(t_), shape_);
}

Tensor& Tensor::input() {
    Scope::runtime().set_input(t_);
    return *this;
}

Tensor Tensor::scale(float value) const {
    return Tensor(Scope::runtime().scale(t_, value), shape_);
}

Tensor& Tensor::bind(std::vector<std::byte>&& bytes) {
    Scope::context().bind<std::byte>(*this, [data = std::move(bytes)](std::mt19937&) {
        return data;
    }, true);

    return *this;
}

Tensor Tensor::copy_to(Tensor dest) const {
    return Tensor(Scope::runtime().cpy(t_, *dest), dest.shape_);
}

Tensor Tensor::operator+(Tensor rhs) const {
    auto lhs = *this;
    auto target = Shape::broadcast(lhs.shape_, rhs.shape_);
    auto dtype = DType<void>::unify(lhs.dtype(), rhs.dtype());

    // ggml_add() natively broadcasts its second argument against the first
    // (the first must already be a broadcast superset). Addition is
    // commutative, so use the argument order that lets ggml broadcast.
    if (ggml_broadcasts(lhs.shape_, rhs.shape_))
        return Tensor(Scope::runtime().add(lhs.t_, rhs.t_), target);

    if (ggml_broadcasts(rhs.shape_, lhs.shape_))
        return Tensor(Scope::runtime().add(rhs.t_, lhs.t_), target);

    // Neither shape is a broadcast superset of the other (both operands
    // have singleton dims the other lacks). The target shape is still a
    // broadcast superset of both, so lift lhs to the target with a native
    // broadcast against the identity (0 + lhs == lhs), then combine the
    // lifted operand with rhs natively.
    auto identity = native_broadcast_identity(target, dtype, 0.0f);
    auto lifted = Tensor(Scope::runtime().add(identity.t_, lhs.t_), target);

    return Tensor(Scope::runtime().add(lifted.t_, rhs.t_), target);
}

Tensor Tensor::operator-(Tensor rhs) const {
    auto lhs = *this;
    auto target = Shape::broadcast(lhs.shape_, rhs.shape_);
    auto dtype = DType<void>::unify(lhs.dtype(), rhs.dtype());

    if (ggml_broadcasts(lhs.shape_, rhs.shape_))
        return Tensor(Scope::runtime().sub(lhs.t_, rhs.t_), target);

    if (ggml_broadcasts(rhs.shape_, lhs.shape_)) {
        // lhs - rhs = -(rhs - lhs) keeps both operands in an order ggml can
        // broadcast natively.
        auto diff = Tensor(Scope::runtime().sub(rhs.t_, lhs.t_), target);

        return -diff;
    }

    // Neither shape is a broadcast superset of the other. The target shape
    // is a broadcast superset of both, so lift lhs to the target with a
    // native broadcast against the identity (0 + lhs == lhs), then subtract
    // rhs natively.
    auto identity = native_broadcast_identity(target, dtype, 0.0f);
    auto lifted = Tensor(Scope::runtime().add(identity.t_, lhs.t_), target);

    return Tensor(Scope::runtime().sub(lifted.t_, rhs.t_), target);
}

Tensor Tensor::operator*(Tensor rhs) const {
    auto lhs = *this;
    auto target = Shape::broadcast(lhs.shape_, rhs.shape_);
    auto dtype = DType<void>::unify(lhs.dtype(), rhs.dtype());

    // ggml_mul() natively broadcasts its second argument against the first
    // (the first must already be a broadcast superset). Multiplication is
    // commutative, so use the argument order that lets ggml broadcast.
    if (ggml_broadcasts(lhs.shape_, rhs.shape_))
        return Tensor(Scope::runtime().mul(lhs.t_, rhs.t_), target);

    if (ggml_broadcasts(rhs.shape_, lhs.shape_))
        return Tensor(Scope::runtime().mul(rhs.t_, lhs.t_), target);

    // Neither shape is a broadcast superset of the other. The target shape
    // is a broadcast superset of both, so lift lhs to the target with a
    // native broadcast against the identity (1 * lhs == lhs), then multiply
    // by rhs natively.
    auto identity = native_broadcast_identity(target, dtype, 1.0f);
    auto lifted = Tensor(Scope::runtime().mul(identity.t_, lhs.t_), target);

    return Tensor(Scope::runtime().mul(lifted.t_, rhs.t_), target);
}

Tensor Tensor::operator/(Tensor rhs) const {
    auto lhs = *this;
    auto target = Shape::broadcast(lhs.shape_, rhs.shape_);
    auto dtype = DType<void>::unify(lhs.dtype(), rhs.dtype());

    // ggml_div() only natively broadcasts the second argument, and division
    // is not commutative, so lhs cannot be moved into the first argument
    // slot. When lhs is not a broadcast superset of rhs (the target shape
    // is still a broadcast superset of both), lift lhs to the target with a
    // native broadcast against the identity (0 + lhs == lhs), then divide
    // the lifted operand by rhs natively.
    if (ggml_broadcasts(lhs.shape_, rhs.shape_))
        return Tensor(Scope::runtime().div(lhs.t_, rhs.t_), target);

    auto identity = native_broadcast_identity(target, dtype, 0.0f);
    auto lifted = Tensor(Scope::runtime().add(identity.t_, lhs.t_), target);

    return Tensor(Scope::runtime().div(lifted.t_, rhs.t_), target);
}

Tensor Tensor::clamp(float a, float b) const {
    // ggml_clamp is really an in-place operator, so use cloned source tensor
    auto cloned = clone();
    return Tensor(Scope::runtime().clamp(cloned.t_, a, b), cloned.shape_);
}

Tensor::Shape Tensor::Shape::broadcast(const Tensor::Shape& lhs, const Tensor::Shape& rhs) {
    const size_t rank = std::max(lhs.rank(), rhs.rank());

    if (rank == 0)
        return Tensor::Shape();

    if (lhs.rank() == 0)
        return rhs;

    if (rhs.rank() == 0)
        return lhs;

    Shape result(rank);

    for (size_t i = 0; i < rank; ++i) {
        const int64_t dl = (i < lhs.rank()) ? lhs.ne_[i] : 1;
        const int64_t dr = (i < rhs.rank()) ? rhs.ne_[i] : 1;

        if (dl == dr) {
            result.ne_[i] = dl;
        } else if (dl == 1) {
            result.ne_[i] = dr;
        } else if (dr == 1) {
            result.ne_[i] = dl;
        } else {
            throw std::invalid_argument(
                "Shapes " + lhs.to_string() + " and " +
                rhs.to_string() + " are not broadcastable.");
        }
    }

    return result;
}

Tensor Tensor::empty(const Tensor::Shape& shape, ggml_type type) {
    // GGML does not support scalar tensors, let's fake it with 1D tensor
    return shape.rank() == 0
        ? Tensor(Scope::runtime().new_tensor_1d(type, 1), shape)
        : Tensor(Scope::runtime().new_tensor(type, shape.rank(), shape.data()), shape);
}

Tensor Tensor::arange(float start, float stop, float step) {
    const int64_t size = static_cast<int64_t>(std::ceil((stop - start) / step));

    return Scope::context().create<float>({size}, [=](std::mt19937&) {
        std::vector<float> values(static_cast<size_t>(size));

        for (size_t i = 0; i < values.size(); ++i)
            values[i] = start + static_cast<float>(i) * step;

        return values;
    }).name("arange");
}

Tensor Tensor::cat(const std::vector<Tensor>& tensors, int dim) {
    if (tensors.empty())
        throw std::invalid_argument("cat(): expected a non-empty list of tensors");

    auto& first = tensors.front();
    first.throw_if_not_valid();

    auto rank = first.ndim();
    dim = normalize_dim("cat()", dim, rank);
    
    auto type = first.dtype();

    for (auto& tensor : tensors) {
        tensor.throw_if_not_valid();

        if (tensor.dtype() != type)
            throw std::invalid_argument("cat(): all tensors must have the same dtype");

        if (tensor.ndim() != rank)
            throw std::invalid_argument("cat(): tensors must have the same number of dimensions");

        for (int d = 0; d < rank; ++d) {
            if (d != dim && tensor.shape()[d] != first.shape()[d]) {
                throw std::invalid_argument(
                    "cat(): tensor sizes must match except in the concatenation dimension");
            }
        }
    }

    // Perform concatenation
    auto tensor = *first;
    for (auto i = 1; i < tensors.size(); ++i)
        tensor = Scope::runtime().concat(tensor, tensors[i].t_, rank - 1 - dim);

    // Calculate the correct output shape using PyTorch indexing
    Shape shape(rank);
    for (int i = 0; i < rank; ++i) {
        if (i == dim) {
            int64_t total_size = 0;
            for (const auto& tensor : tensors)
                total_size += tensor.shape_[i];
            shape[i] = total_size;
        } else
            shape[i] = first.shape_[i];
    }

    return Tensor(tensor, shape);
}

Tensor Tensor::stack(const std::vector<Tensor>& tensors, int64_t dim) {
    if (tensors.empty())
        throw std::invalid_argument("stack(): expected at least one tensor");

    const int64_t rank = tensors[0].ndim();

    // stack adds a new dimension, so valid insertion positions are
    // [-rank-1, rank].
    dim = normalize_dim("stack()", dim, rank, true);

    std::vector<Tensor> expanded;
    expanded.reserve(tensors.size());

    for (const auto& tensor : tensors) {
        if (tensor.shape() != tensors[0].shape())
            throw std::invalid_argument(
                "stack(): all tensors must have the same shape");

        expanded.push_back(tensor.unsqueeze(dim));
    }

    return Tensor::cat(expanded, dim);
}

Tensor Tensor::reshape(const Shape& shape) const {
    throw_if_not_valid();

    Shape out(shape);

    int infer_dim = -1;
    int64_t known_product = 1;

    for (size_t i = 0; i < out.rank(); ++i) {
        const int64_t dim = out[i];

        if (dim == -1) {
            if (infer_dim != -1)
                throw std::invalid_argument(
                    "reshape(): only one dimension may be inferred");

            infer_dim = static_cast<int>(i);
        } else {
            if (dim < 0)
                throw std::invalid_argument(
                    "reshape(): dimensions must be >= 0 or -1, not " + std::to_string(dim));

            if (dim != 0 &&
                known_product > std::numeric_limits<int64_t>::max() / dim)
                throw std::overflow_error("reshape(): shape is too large");

            known_product *= dim;
        }
    }

    const int64_t numel = this->numel();

    if (infer_dim != -1) {
        if (known_product == 0 || numel % known_product != 0)
            throw std::invalid_argument(
                "reshape(): shape is incompatible with tensor size");

        out[infer_dim] = numel / known_product;
    } else if (known_product != numel) {
        throw std::invalid_argument(
            "reshape(): shape is incompatible with tensor size");
    }

    auto src = *this;

    // ggml_reshape expects the tensor to be contiguous.
    if (!src.is_contiguous())
        src = src.contiguous();

    switch (out.rank()) {
    case 0:
        // GGML scalar == 1D tensor with one element.
        return Tensor(Scope::runtime().reshape_1d(*src, 1), out);

    case 1:
        return Tensor(Scope::runtime().reshape_1d(*src, out.ne_[0]), out);

    case 2:
        return Tensor(Scope::runtime().reshape_2d(*src, out.ne_[0], out.ne_[1]), out);

    case 3:
        return Tensor(Scope::runtime().reshape_3d(*src, out.ne_[0], out.ne_[1], out.ne_[2]), out);

    case 4:
        return Tensor(Scope::runtime().reshape_4d(*src, out.ne_[0], out.ne_[1], out.ne_[2], out.ne_[3]), out);
    }

    throw std::invalid_argument("Unsupported shape: " + shape.to_string());
}

Tensor Tensor::permute(const Shape& order) const {
    throw_if_not_valid();

    auto rank = ndim();

    if (order.rank() != static_cast<size_t>(rank)) {
        throw std::invalid_argument(
            "permute(): order must specify exactly one dimension for every tensor dimension");
    }

    // Build output shape in logical (PyTorch) order
    Shape out(rank);
    std::array<bool, 4> seen = {false, false, false, false};
    std::vector<int> logical_axes(rank);

    for (int i = 0; i < rank; ++i) {
        auto axis = order[i];

        if (axis < 0)
            axis += rank;

        if (axis < 0 || axis >= rank || seen[axis])
            throw std::invalid_argument(
                "permute(): order must be a permutation of tensor dimensions");

        seen[axis] = true;
        logical_axes[i] = axis;
        out[i] = shape_[axis];
    }
    
    // Build inverse permutation for GGML
    // ggml_permute(p0,p1,p2,p3) means: old axis i goes to new position p_i
    // We have: new_logical_pos j gets data from old_logical_axis = logical_axes[j]
    // So: old_logical_axis -> new_logical_pos mapping is: logical_axes[j] -> j
    // Convert to GGML indices:
    std::array<int, 4> ggml_permute_args = {0, 1, 2, 3};
    for (int new_logical_pos = 0; new_logical_pos < rank; ++new_logical_pos) {
        int old_logical_axis = logical_axes[new_logical_pos];
        int old_ggml_axis = rank - 1 - old_logical_axis;
        int new_ggml_pos = rank - 1 - new_logical_pos;
        ggml_permute_args[old_ggml_axis] = new_ggml_pos;
    }

    return Tensor(Scope::runtime().permute(t_, 
                  ggml_permute_args[0], ggml_permute_args[1], 
                  ggml_permute_args[2], ggml_permute_args[3]), out);
}

Tensor Tensor::transpose(int64_t dim0, int64_t dim1) const {
    throw_if_not_valid();

    auto rank = ndim();

    dim0 = normalize_dim("transpose", dim0, rank);
    dim1 = normalize_dim("transpose", dim1, rank);

    if (dim0 == dim1)
        return *this;

    Shape order(rank);

    for (int i = 0; i < rank; ++i)
        order[i] = i;

    std::swap(order[dim0], order[dim1]);

    return permute(order);
}

Tensor Tensor::squeeze(int64_t dim) const {
    throw_if_not_valid();

    auto rank = ndim();
    dim = normalize_dim("squeeze()", dim, rank);

    if (shape_[dim] != 1)
        throw std::invalid_argument("squeeze(): selected dimension must have size 1");

    // PyTorch: squeezing the only dimension of a (1,) tensor produces a scalar.
    Shape out(rank > 1 ? rank - 1 : 0);

    for (int src = 0, dst = 0; src < rank; ++src) {
        if (src == dim)
            continue;

        out[dst++] = shape_[src];
    }

    return reshape(out);
}

Tensor Tensor::unsqueeze(int64_t dim) const {
    throw_if_not_valid();

    auto rank = ndim();
    dim = normalize_dim("unsqueeze()", dim, rank, true);

    Shape out(rank + 1);

    for (auto src = 0, dst = 0; dst < rank + 1; ++dst) {
        if (dst == dim) {
            out[dst] = 1;
        } else {
            out[dst] = shape_[src++];
        }
    }

    return reshape(out);
}

Tensor Tensor::flatten(int64_t start_dim, int64_t end_dim) const {
    throw_if_not_valid();

    auto rank = ndim();

    start_dim = normalize_dim("flatten()", start_dim, rank);
    end_dim   = normalize_dim("flatten()", end_dim, rank);

    if (start_dim > end_dim)
        throw std::invalid_argument("flatten(): start_dim must be <= end_dim");

    Shape out(rank - (end_dim - start_dim));

    int dst = 0;

    for (int d = 0; d < start_dim; ++d)
        out[dst++] = shape_[d];

    int64_t flattened = 1;
    for (int d = start_dim; d <= end_dim; ++d) {
        if (shape_[d] != 0 &&
            flattened > std::numeric_limits<int64_t>::max() / shape_[d])
            throw std::overflow_error("flatten(): flattened dimension is too large");

        flattened *= shape_[d];
    }

    out[dst++] = flattened;

    for (int d = end_dim + 1; d < rank; ++d)
        out[dst++] = shape_[d];

    return reshape(out);
}

Tensor Tensor::unflatten(int64_t dim, const Shape& new_shape) {
    throw_if_not_valid();

    auto rank = ndim();
    auto target_dim = normalize_dim("unflatten()", dim, rank);

    auto out_rank = rank - 1 + new_shape.rank();

    if (out_rank > 4)
        throw std::invalid_argument("unflatten(): only at most 4 dimensions are supported, not " + std::to_string(out_rank));

    Shape out(out_rank);

    int64_t dst = 0;

    for (int d = 0; d < target_dim; ++d)
        out[dst++] = shape_[d];

    int64_t infer_dim = -1;
    int64_t known_product = 1;

    for (size_t i = 0; i < new_shape.rank(); ++i) {
        const int64_t value = new_shape[i];

        if (value == -1) {
            if (infer_dim != -1)
                throw std::invalid_argument(
                    "unflatten(): only one replacement dimension may be inferred");

            infer_dim = dst;
            out[dst++] = 1;
        } else {
            if (value < 0)
                throw std::invalid_argument(
                    "unflatten(): dimensions must be >= 0 or -1");

            if (value != 0 &&
                known_product > std::numeric_limits<int64_t>::max() / value)
                throw std::overflow_error("unflatten(): shape is too large");

            known_product *= value;
            out[dst++] = value;
        }
    }

    const int64_t old_size = shape_[target_dim];

    if (infer_dim != -1) {
        if (known_product == 0 || old_size % known_product != 0)
            throw std::invalid_argument(
                "unflatten(): replacement shape is incompatible with selected dimension");

        out[infer_dim] = old_size / known_product;
    } else if (known_product != old_size) {
        throw std::invalid_argument(
            "unflatten(): replacement shape is incompatible with selected dimension");
    }

    for (int64_t d = target_dim + 1; d < rank; ++d)
        out[dst++] = shape_[d];

    return reshape(out);
}

Tensor Tensor::narrow(int64_t dim, int64_t start, int64_t length) const {
    throw_if_not_valid();

    auto rank = ndim();
    dim = normalize_dim("narrow()", dim, rank);

    const int64_t dim_size = shape_[dim];

    if (start < 0)
        start += dim_size;

    if (start < 0 || start > dim_size)
        throw std::out_of_range("narrow(): start is out of range");

    if (length < 0 || length > dim_size - start)
        throw std::out_of_range("narrow(): length is out of range");

    Shape out = shape_;
    out[dim] = length;

    const size_t offset = static_cast<size_t>(start) * t_->nb[rank - 1 - dim];

    switch (rank) {
    case 1:
        return Tensor(Scope::runtime().view_1d(t_, out.ne_[0], offset), out);

    case 2:
        return Tensor(Scope::runtime().view_2d(t_, out.ne_[0], out.ne_[1], t_->nb[1], offset), out);

    case 3:
        return Tensor(Scope::runtime().view_3d(t_, out.ne_[0], out.ne_[1], out.ne_[2], t_->nb[1], t_->nb[2], offset), out);

    case 4:
        return Tensor(Scope::runtime().view_4d(t_, out.ne_[0], out.ne_[1], out.ne_[2], out.ne_[3], t_->nb[1], t_->nb[2], t_->nb[3], offset), out);
    }

    throw std::runtime_error("narrow(): invalid rank");
}

std::vector<Tensor> Tensor::chunk(int n, int64_t dim) const {
    throw_if_not_valid();

    if (n <= 0)
        throw std::invalid_argument("chunk(): n must be greater than zero");

    dim = normalize_dim("chunk()", dim, ndim());

    const int64_t dim_size = shape_[dim];

    if (dim_size == 0)
        return { narrow(dim, 0, 0) };

    // PyTorch's chunk chooses ceil(dim_size / n), and may return fewer than n chunks.
    const int64_t split_size = (dim_size + n - 1) / n;

    return split(split_size, dim);
}

std::vector<Tensor> Tensor::split(int64_t split_size, int64_t dim) const {
    throw_if_not_valid();

    if (split_size <= 0)
        throw std::invalid_argument("split(): split_size must be greater than zero");

    dim = normalize_dim("split()", dim, ndim());

    const int64_t dim_size = shape_[dim];

    if (dim_size == 0)
        return { narrow(dim, 0, 0) };

    std::vector<Tensor> result;
    result.reserve((dim_size + split_size - 1) / split_size);

    for (int64_t start = 0; start < dim_size; start += split_size)
        result.push_back(narrow(dim, start, std::min(split_size, dim_size - start)));

    return result;
}

std::vector<Tensor> Tensor::split_with_sizes(const std::vector<int64_t>& split_sizes, int64_t dim) const {
    throw_if_not_valid();

    if (split_sizes.empty())
        throw std::invalid_argument("split_with_sizes(): split_sizes must not be empty");

    dim = normalize_dim("split_with_sizes()", dim, ndim());
    const int64_t dim_size = shape_[dim];

    // Validate and sum sizes
    int64_t total = 0;
    for (const int64_t size : split_sizes) {
        if (size < 0)
            throw std::invalid_argument("split_with_sizes(): split sizes must be non-negative");
        
        total += size;
        if (total < 0)
            throw std::overflow_error("split_with_sizes(): sum of split sizes overflowed");
    }

    if (total != dim_size)
        throw std::invalid_argument("split_with_sizes(): split sizes must sum exactly to the size of the selected dimension");

    // Build result
    std::vector<Tensor> result;
    result.reserve(split_sizes.size());

    int64_t start = 0;
    for (const int64_t size : split_sizes) {
        result.push_back(narrow(dim, start, size));
        start += size;
    }

    return result;
}

Tensor Tensor::expand(const Shape& new_shape) const {
    throw_if_not_valid();

    // Expanding to the current shape is a no-op (avoids a redundant REPEAT node).
    if (new_shape == shape_)
        return *this;

    // Expanding to a scalar is a no-op.
    if (new_shape.rank() == 0) {
        if (shape().rank() != 0) {
            throw std::runtime_error(
                "expand(): cannot expand a non-scalar to a scalar");
        }

        return *this;
    }

    auto src = *this;

    // Pad rank with leading PyTorch singleton dimensions.
    while (src.shape().rank() < new_shape.rank())
        src = src.unsqueeze(0);

    if (src.shape().rank() != new_shape.rank())
        throw std::runtime_error(
            "expand(): target rank must not be smaller than tensor rank");

    Shape repeats(new_shape.rank());

    for (int64_t i = 0; i < new_shape.rank(); ++i) {
        const int64_t current = src.shape()[i];
        const int64_t target = new_shape[i];

        if (current == target) {
            repeats[i] = 1;
        } else if (current == 1) {
            repeats[i] = target;
        } else {
            throw std::runtime_error(
                "expand(): incompatible dimension");
        }
    }

    return src.repeat(repeats);
}

#if 0
// without ggml_repeat

Tensor Tensor::repeat(const Shape& repeats) const {
    throw_if_not_valid();

    const int64_t rank = ndim();

    if (repeats.rank() != rank)
        throw std::invalid_argument(
            "repeat(): number of repeat dimensions must match tensor rank");

    auto result = *this;

    for (int64_t dim = 0; dim < rank; ++dim) {
        const int64_t count = repeats[dim];

        if (count < 0)
            throw std::invalid_argument(
                "repeat(): repeat dimensions must be non-negative");

        if (count == 0) {
            Shape out = result.shape();
            out[dim] = 0;

            return Tensor::empty(*Scope::context(), out, result.dtype());
        }

        if (count == 1)
            continue;

        const auto original = result;
        const int64_t original_size = result.shape()[dim];

        // Build the required repetitions using powers of two.
        // This requires O(log(count)) concat operations.
        std::vector<Tensor> parts;

        int64_t remaining = count;
        int64_t power = 1;
        Tensor block = original;

        while (remaining > 0) {
            if (remaining & 1)
                parts.push_back(block);

            remaining >>= 1;

            if (remaining == 0)
                break;

            block = Tensor::cat({block, block}, dim);
            power <<= 1;
        }

        result = Tensor::cat(parts, dim);
    }

    return result;
}

#else

Tensor Tensor::repeat(const Shape& repeats) const {
    throw_if_not_valid();

    const int64_t rank = ndim();

    if (repeats.rank() != rank)
        throw std::invalid_argument(
            "repeat(): number of repeat dimensions must match tensor rank");

    Shape out(rank);

    for (int64_t i = 0; i < rank; ++i) {
        if (repeats[i] < 0)
            throw std::invalid_argument(
                "repeat(): repeat dimensions must be non-negative");

        if (shape_[i] == 0)
            out[i] = 0;
        else
            out[i] = shape_[i] * repeats[i];
    }

    // GGML repeat requires the target tensor to describe the
    // desired output shape.
    auto target = empty(out, dtype());

    return Tensor(Scope::runtime().repeat(t_, *target), out);
}

#endif

namespace {

// A single pad part of `t` along `dim`: the constant-filled block (a FILL
// of a fresh leaf, so the part has `t`'s dtype and is a graph op), the
// replicated edge (a REPEAT of the one-element view), or the reflected
// edge (the reversed slice, a CONCAT of one-element views — ggml has no
// reverse primitive, and the pad amounts are small in every use).
Tensor pad_part_constant(const Tensor& t, int64_t dim, int64_t extent, float value) {
    Tensor::Shape shape = t.shape();
    shape[dim] = extent;

    return Tensor(Scope::runtime().fill(*Tensor::empty(shape, t.dtype()), value), shape);
}

Tensor pad_part_replicate(const Tensor& t, int64_t dim, int64_t extent, int64_t edge) {
    const int64_t rank = t.ndim();

    Tensor::Shape repeats(rank);

    for (int64_t i = 0; i < rank; ++i)
        repeats[i] = (i == dim) ? extent : 1;

    return t.narrow(dim, edge, 1).repeat(repeats);
}

// Reverses `t` along `dim` (extent k) by concatenating the one-element
// views from the end: [x_{k-1}, ..., x_0]. O(k) graph ops — k is the pad
// amount (0, 1, 2 in the tests, 1 in the VAE convs).
Tensor pad_part_reflect(const Tensor& t, int64_t dim, int64_t extent, int64_t start) {
    auto slice = t.narrow(dim, start, extent);

    std::vector<Tensor> parts;
    parts.reserve(extent);

    for (int64_t i = extent - 1; i >= 0; --i)
        parts.push_back(slice.narrow(dim, i, 1));

    return Tensor::cat(parts, dim);
}

}

Tensor Tensor::pad(const std::vector<int64_t>& pad, const std::string& mode, float value) const {
    throw_if_not_valid();

    const int64_t rank = ndim();

    if (rank < 1 || rank > 4)
        throw std::invalid_argument("pad(): only 1-D to 4-D tensors are supported, not " + std::to_string(rank) + "-D");

    // torch: "Padding length must be divisible by 2".
    if (pad.size() % 2 != 0)
        throw std::invalid_argument("pad(): the pad list length " + std::to_string(pad.size()) + " must be divisible by 2");

    const int64_t n_padded = static_cast<int64_t>(pad.size()) / 2;

    for (const int64_t amount : pad) {
        if (amount < 0)
            // torch interprets a negative amount as a crop; this op only
            // pads (use narrow() to crop).
            throw std::invalid_argument("pad(): pad amounts must be non-negative, got " + std::to_string(amount));
    }

    if (mode == "constant") {
        // torch: "Padding length should be less than or equal to two times
        // the input dimension but got padding length N and input of
        // dimension D".
        if (n_padded > rank)
            throw std::invalid_argument(
                "pad(): the pad list length should be less than or equal to two times the input dimension, but got padding length " +
                std::to_string(pad.size()) + " and input of dimension " + std::to_string(rank));
    } else if (mode == "reflect" || mode == "replicate") {
        // torch's non-constant pad kernels support only these
        // (input rank, number of padded dims) combinations: 2-D: 1,
        // 3-D: 1-2, 4-D: 2-3. 1-D inputs are rejected by torch — this op
        // supports them as an extension (the task requires 1-D to 4-D).
        const int64_t min_padded = (rank == 1) ? 1 : std::max<int64_t>(1, rank - 2);
        const int64_t max_padded = (rank == 1) ? 1 : std::min<int64_t>(rank - 1, 3);

        if (n_padded < min_padded || n_padded > max_padded)
            throw std::invalid_argument(
                "pad(): padding size " + std::to_string(pad.size()) + " is not supported for " +
                std::to_string(rank) + "-D input tensor in mode \"" + mode + "\"");
    } else {
        throw std::invalid_argument("pad(): unsupported mode \"" + mode + "\" (expected \"constant\", \"reflect\", or \"replicate\")");
    }

    if (pad.empty())
        return *this;

    auto result = *this;

    // Innermost dimension first (the order of the pad list). Each padded
    // dimension is independent: the part(s) are cut from the current
    // result and concatenated around it along the dimension.
    for (int64_t i = 0; i < n_padded; ++i) {
        const int64_t dim = rank - 1 - i;
        const int64_t left = pad[2 * i];
        const int64_t right = pad[2 * i + 1];

        if (left == 0 && right == 0)
            continue;

        const int64_t extent = result.shape()[dim];

        if (mode == "reflect" && (left >= extent || right >= extent))
            // torch: "Padding size should be less than the corresponding
            // input dimension, but got: padding (l, r) at dimension d of
            // input [...]".
            throw std::invalid_argument(
                "pad(): padding size should be less than the corresponding input dimension, but got: padding (" +
                std::to_string(left) + ", " + std::to_string(right) + ") at dimension " + std::to_string(dim) +
                " of input " + result.shape().to_string());

        std::vector<Tensor> parts;
        parts.reserve(3);

        if (left > 0) {
            if (mode == "constant")
                parts.push_back(pad_part_constant(result, dim, left, value));
            else if (mode == "replicate")
                parts.push_back(pad_part_replicate(result, dim, left, 0));
            else
                parts.push_back(pad_part_reflect(result, dim, left, 1));
        }

        parts.push_back(result);

        if (right > 0) {
            if (mode == "constant")
                parts.push_back(pad_part_constant(result, dim, right, value));
            else if (mode == "replicate")
                parts.push_back(pad_part_replicate(result, dim, right, extent - 1));
            else
                parts.push_back(pad_part_reflect(result, dim, right, extent - 1 - right));
        }

        result = Tensor::cat(parts, dim);
    }

    return result;
}

// index_select / index_copy: ggml's GGML_OP_GET_ROWS / GGML_OP_SET_ROWS
// select / replace the rows of a 2-D matrix (the ggml ne[1] axis) with a
// 1-D I32 index tensor. Both ops are reshaped around those row ops: the
// selected / copied dimension is permuted to the leading (row) position,
// the remaining dimensions are flattened to the matrix columns, and the
// layout is restored afterwards. The index values are read by the op at
// execution time, so the index tensor may be a computed graph value.

namespace {

bool is_index_selectable(ggml_type type) {
    // The get_rows / set_rows CPU kernels support F16 / BF16 / F32.
    return type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || type == GGML_TYPE_F32;
}

// The largest number of indices for which index_copy uses the sequential
// per-row construction (see index_copy). The sequential form is fully
// deterministic for repeated indices; the parallel form it falls back to
// requires non-repeated indices.
constexpr int64_t kMaxSequentialScatterRows = 512;

}

Tensor Tensor::index_select(int64_t dim, const Tensor& indices) const {
    throw_if_not_valid();

    if (!indices)
        throw std::invalid_argument("index_select(): indices must be a valid tensor");

    const int64_t rank = ndim();

    if (rank == 0)
        throw std::invalid_argument("index_select(): cannot select from a scalar tensor");

    const int64_t d = normalize_dim("index_select()", dim, rank);

    if (indices.ndim() != 1)
        throw std::invalid_argument("index_select(): indices must be a 1-D tensor, got " + indices.shape().to_string());

    if (!is_index_selectable(dtype()))
        throw std::invalid_argument("index_select(): the tensor must be F16, BF16, or F32, got " + std::string(ggml_type_name(dtype())));

    // ggml_get_rows takes I32 row indices.
    Tensor idx = indices;

    if (idx.dtype() != Tensor::DType<int32_t>::value)
        idx = Tensor(Scope::runtime().cast(*idx, Tensor::DType<int32_t>::value), idx.shape());

    const int64_t n_idx = idx.numel();

    // Move the selected dimension to the front (the row axis), flatten
    // the rest into the matrix columns.
    Tensor x = *this;

    if (d != 0) {
        Shape order(rank);

        for (int64_t i = 0; i < rank; ++i)
            order[i] = (i == 0) ? d : (i <= d) ? i - 1 : i;   // [d, 0, 1, ..., d-1, d+1, ..., r-1]

        x = permute(order);
    }

    int64_t cols = 1;

    for (int64_t i = 1; i < rank; ++i)
        cols *= x.shape()[i];

    Tensor x2 = x.reshape(Shape{x.shape()[0], cols});

    // get_rows(x2, idx): torch (n_idx, cols).
    Tensor gathered = Tensor(Scope::runtime().get_rows(*x2, *idx), Shape{n_idx, cols});

    // ggml_get_rows always returns F32 for floating-point input; cast
    // back to keep the input's dtype (like torch).
    if (gathered.dtype() != dtype())
        gathered = Tensor(Scope::runtime().cast(*gathered, dtype()), gathered.shape());

    // Restore the dimension order: (n_idx, d_0, ..., d_{d-1}, d_{d+1}, ...)
    // -> (d_0, ..., d_{d-1}, n_idx, d_{d+1}, ...).
    Shape result_shape = shape();
    result_shape[d] = n_idx;

    if (rank == 1)
        return gathered.reshape(result_shape);

    Shape restored = x.shape();   // (d_d, d_0, ..., d_{d-1}, d_{d+1}, ...)
    restored[0] = n_idx;

    // Move the leading (selected) dimension back to position d.
    Shape inv(rank);

    for (int64_t i = 0; i < rank; ++i)
        inv[i] = (i < d) ? i + 1 : (i == d) ? 0 : i;

    return gathered.reshape(restored).permute(inv);
}

Tensor Tensor::index_copy(int64_t dim, const Tensor& indices, const Tensor& source) const {
    throw_if_not_valid();

    if (!indices)
        throw std::invalid_argument("index_copy(): indices must be a valid tensor");

    if (!source)
        throw std::invalid_argument("index_copy(): source must be a valid tensor");

    const int64_t rank = ndim();

    if (rank == 0)
        throw std::invalid_argument("index_copy(): cannot copy into a scalar tensor");

    const int64_t d = normalize_dim("index_copy()", dim, rank);

    if (indices.ndim() != 1)
        throw std::invalid_argument("index_copy(): indices must be a 1-D tensor, got " + indices.shape().to_string());

    if (!is_index_selectable(dtype()))
        throw std::invalid_argument("index_copy(): the buffer must be F16, BF16, or F32, got " + std::string(ggml_type_name(dtype())));

    // ggml_set_rows takes I32 (or I64) row indices.
    Tensor idx = indices;

    if (idx.dtype() != Tensor::DType<int32_t>::value)
        idx = Tensor(Scope::runtime().cast(*idx, Tensor::DType<int32_t>::value), idx.shape());

    const int64_t n_idx = idx.numel();

    // The source must have the buffer's shape with dim replaced by the
    // number of indices.
    Shape expected = shape();
    expected[d] = n_idx;

    if (source.shape() != expected)
        throw std::invalid_argument(
            "index_copy(): the source shape " + source.shape().to_string() + " does not match the buffer shape " +
            shape().to_string() + " with dimension " + std::to_string(d) + " replaced by " + std::to_string(n_idx));

    // Move the copied dimension to the front (the row axis), flatten the
    // rest into the matrix columns.
    Tensor buf = *this;
    Tensor src = source;

    if (d != 0) {
        Shape order(rank);

        for (int64_t i = 0; i < rank; ++i)
            order[i] = (i == 0) ? d : (i <= d) ? i - 1 : i;   // [d, 0, 1, ..., d-1, d+1, ..., r-1]

        buf = buf.permute(order);
        src = src.permute(order);
    }

    int64_t cols = 1;

    for (int64_t i = 1; i < rank; ++i)
        cols *= buf.shape()[i];

    Tensor buf2 = buf.reshape(Shape{buf.shape()[0], cols});
    Tensor src2 = src.reshape(Shape{n_idx, cols});

    // ggml_set_rows takes F32 or F16 source rows; any other source dtype
    // (e.g. BF16) is lifted to F32 (the kernel converts the rows to the
    // buffer's dtype when it writes them).
    if (src2.dtype() != GGML_TYPE_F32 && src2.dtype() != GGML_TYPE_F16)
        src2 = Tensor(Scope::runtime().cast(*src2, GGML_TYPE_F32), src2.shape());

    // ggml's set_rows kernel parallelizes over the source rows: each
    // thread copies the rows in its range into the target in one pass, so
    // two source rows that carry the same (repeated) index race against
    // each other and the winner is not the later write. Small scatters
    // therefore use a fully deterministic sequential construction: one
    // set_rows per index, each targeting the previous result (a view of
    // the same buffer), so the graph executes the writes in order and a
    // repeated index is overwritten by the later write, exactly like
    // torch.index_copy_. Larger scatters use a single parallel set_rows:
    // O(1) graph nodes, correct for non-repeated indices (the pattern the
    // packed sequences use: disjoint video / audio / text ranges).
    Tensor updated;

    if (n_idx <= kMaxSequentialScatterRows) {
        updated = buf2;

        for (int64_t k = 0; k < n_idx; ++k)
            updated = Tensor(
                Scope::runtime().set_rows(*updated, *src2.narrow(0, k, 1), *idx.narrow(0, k, 1)),
                buf2.shape());
    } else {
        updated = Tensor(Scope::runtime().set_rows(*buf2, *src2, *idx), buf2.shape());
    }

    // Restore the dimension order: (d_d, cols) -> (d_d, d_0, ...,
    // d_{d-1}, d_{d+1}, ...) -> (d_0, ..., d_{d-1}, d_d, d_{d+1}, ...).
    Shape restored = buf.shape();

    if (rank == 1)
        return updated.reshape(restored);

    Shape inv(rank);

    for (int64_t i = 0; i < rank; ++i)
        inv[i] = (i < d) ? i + 1 : (i == d) ? 0 : i;

    return updated.reshape(restored).permute(inv);
}

Tensor Tensor::sum(int64_t dim, bool keepdim) const {
    throw_if_not_valid();

    const int64_t rank = ndim();
    dim = normalize_dim("sum()", dim, rank, false);

    // Move reduction dimension to the last axis.
    Shape order(rank);

    int64_t dst = 0;

    for (auto src = 0; src < rank; ++src) {
        if (src != dim)
            order[dst++] = src;
    }

    order[dst] = dim;

    auto x = *this;

    if (dim != rank - 1)
        x = permute(order);

    Shape out(rank - 1);

    for (int64_t src = 0, dst = 0; src < rank; ++src) {
        if (src != dim)
            out[dst++] = shape_[src];
    }

    // Tensor is required to be contiguous to sum the correct rows.
    if (!x.is_contiguous())
        x = x.contiguous();

    // GGML sum_rows reduces ne0 (fastest dimension).
    auto y = Tensor(Scope::runtime().sum_rows(*x), out);

    // ggml_sum_rows() keeps the reduced dimension as a leading 1 in the
    // output's ne, which collapses the subsequent strides (nb[1] == nb[0]).
    // The logical shape above removes the reduced dimension entirely, so
    // view-family ops that copy the raw nb[] (narrow, views) would misread
    // such a tensor. Re-materialize the fresh contiguous buffer with the
    // logical shape so the ggml ne[] and the wrapper shape agree.
    if (out.rank() > 0)
        y = y.reshape(out);

    if (keepdim)
        y = y.unsqueeze(dim);

    return y;
}

Tensor Tensor::mean(int64_t dim, bool keepdim) const {
    const int64_t size = shape_[dim];
    auto t = sum(dim, keepdim);

    return t / static_cast<float>(size);
}

Tensor Tensor::adaptive_avg_pool1d(int64_t output_size) const {
    throw_if_not_valid();

    const int64_t rank = ndim();

    // torch.nn.functional.adaptive_avg_pool1d accepts 2-D (N, L) and
    // 3-D (N, C, L) tensors; the reduction is always over the last dim.
    if (rank < 2 || rank > 3)
        throw std::invalid_argument(
            "adaptive_avg_pool1d(): expected a 2-D or 3-D tensor, got rank " + std::to_string(rank));

    if (output_size <= 0)
        throw std::invalid_argument("adaptive_avg_pool1d(): output_size must be positive");

    const int64_t dim = rank - 1;
    const int64_t input_size = shape_[dim];

    // torch's bucket boundaries (adaptive_avg_pool1d delegates to the
    // 2-D kernel's start_index / end_index): for output index i over an
    // input extent L and output extent out,
    //
    //   start = i * L / out              (integer division)
    //   end   = 1 + ((i + 1) * L - 1) / out   (integer division)
    //
    // The end formula (one past the floor) keeps every bucket
    // non-empty, so out > L (upsampling) averages overlapping windows
    // instead of producing empty ones.
    std::vector<Tensor> buckets;
    buckets.reserve(output_size);

    for (int64_t i = 0; i < output_size; ++i) {
        const int64_t start = (i / output_size) * input_size + ((i % output_size) * input_size) / output_size;
        const int64_t end = 1 + ((i + 1) * input_size - 1) / output_size;

        buckets.push_back(narrow(dim, start, end - start).mean(dim, /*keepdim=*/true));
    }

    return cat(buckets, dim);
}

Tensor Tensor::operator[](const std::vector<Slice>& indices) const {
    throw_if_not_valid();

    auto input_rank = ndim();

    int ellipsis_count = 0;
    int explicitly_consumed_dims = 0;

    for (const Slice& item : indices) {
        switch (item.kind) {
            case Slice::Kind::All:
            case Slice::Kind::Index:
            case Slice::Kind::Range:
                ++explicitly_consumed_dims;
                break;

            case Slice::Kind::Ellipsis:
                ++ellipsis_count;
                break;

            default:
                break;
        }
    }

    if (ellipsis_count > 1)
        throw std::invalid_argument(
            "operator[]: only one ellipsis is allowed");

    if (explicitly_consumed_dims > input_rank)
        throw std::invalid_argument(
            "operator[]: too many indices for tensor");

    auto implicit_all_dims = input_rank - explicitly_consumed_dims;

    std::vector<Slice> expanded;
    expanded.reserve(indices.size() + implicit_all_dims);

    bool has_ellipsis = false;

    for (const Slice& item : indices) {
        if (item.kind == Slice::Kind::Ellipsis) {
            for (int i = 0; i < implicit_all_dims; ++i)
                expanded.push_back(Slice::all());

            has_ellipsis = true;
        } else
            expanded.push_back(item);
    }

    // Python/PyTorch implicitly append ':' for unmentioned input dimensions.
    if (!has_ellipsis) {
        for (int i = 0; i < implicit_all_dims; ++i)
            expanded.push_back(Slice::all());
    }

    auto result = *this;
    auto output_dim = 0;

    for (const Slice& item : expanded) {
        switch (item.kind) {
            case Slice::Kind::NewAxis:
                result = result.unsqueeze(output_dim);
                ++output_dim;
                break;

            case Slice::Kind::All:
                ++output_dim;
                break;

            case Slice::Kind::Index: {
                const int64_t dim_size = result.shape()[output_dim];

                int64_t normalized_index = item.start.value_or(0);
                if (normalized_index < 0)
                    normalized_index += dim_size;

                if (normalized_index < 0 || normalized_index >= dim_size)
                    throw std::out_of_range("operator[]: index out of range");

                result = result.narrow(output_dim, normalized_index, 1);
                result = result.squeeze(output_dim);
                // Do not increment output_dim: integer indexing removed it.
                break;
            }

            case Slice::Kind::Range: {
                if (item.step != 1) {
                    throw std::invalid_argument(
                        "operator[]: slice steps other than 1 are not supported");
                }

                const int64_t dim_size = result.shape()[output_dim];

                int64_t normalized_start = item.start.value_or(0);
                int64_t normalized_stop  = item.stop.value_or(dim_size);

                if (normalized_start < 0)
                    normalized_start += dim_size;

                if (normalized_stop < 0)
                    normalized_stop += dim_size;

                normalized_start = std::clamp<int64_t>(normalized_start, 0, dim_size);
                normalized_stop  = std::clamp<int64_t>(normalized_stop, 0, dim_size);

                // Example: x[5:2] becomes an empty slice.
                if (normalized_stop < normalized_start)
                    normalized_stop = normalized_start;

                result = result.narrow(
                    output_dim,
                    normalized_start,
                    normalized_stop - normalized_start);

                ++output_dim;
                break;
            }

            default:
                break;
        }
    }

    return result;
}

int Tensor::normalize_dim(const std::string& method, int64_t dim, int64_t rank, bool allow_end) {
    const int64_t upper = allow_end ? rank : rank - 1;
    const int64_t lower = allow_end ? -(rank + 1) : -rank;

    if (dim < lower || dim > upper)
        throw std::out_of_range(method + ": dimension out of range");

    if (dim < 0)
        dim += rank + (allow_end ? 1 : 0);

    return dim;
}

void Tensor::throw_if_not_valid() const {
    if (!t_)
        throw std::runtime_error("undefined Tensor");
}

Tensor sqrt(const Tensor& tensor) {
    return Tensor(Scope::runtime().sqrt(tensor.t_), tensor.shape_);
}

Tensor exp(const Tensor& tensor) {
    return Tensor(Scope::runtime().exp(tensor.t_), tensor.shape_);
}

Tensor log(const Tensor& tensor) {
    return Tensor(Scope::runtime().log(tensor.t_), tensor.shape_);
}

Tensor sin(const Tensor& tensor) {
    return Tensor(Scope::runtime().sin(tensor.t_), tensor.shape_);
}

Tensor cos(const Tensor& tensor) {
    return Tensor(Scope::runtime().cos(tensor.t_), tensor.shape_);
}

Tensor sigmoid(const Tensor& tensor) {
    return Tensor(Scope::runtime().sigmoid(tensor.t_), tensor.shape_);
}

Tensor tanh(const Tensor& tensor) {
    return Tensor(Scope::runtime().tanh(tensor.t_), tensor.shape_);
}

ggml_type Tensor::DType<void>::unify(ggml_type a, ggml_type b) {
    // Quantized types cannot generally participate directly in
    // elementwise binary arithmetic. Promote them to a floating-point
    // computation type.
    //
    // Q + Q       -> F32
    // Q + F64     -> F64
    // Q + F32     -> F32
    // Q + F16     -> F16
    // Q + BF16    -> BF16
    // Q + integer -> F32
    const bool a_quantized = ggml_is_quantized(a);
    const bool b_quantized = ggml_is_quantized(b);

    if (a_quantized || b_quantized) {
        if (a_quantized && b_quantized)
            return GGML_TYPE_F32;

        const auto other = a_quantized ? b : a;

        if (other == GGML_TYPE_F64)
            return GGML_TYPE_F64;

        if (other == GGML_TYPE_F32)
            return GGML_TYPE_F32;

        if (other == GGML_TYPE_F16)
            return GGML_TYPE_F16;

        if (other == GGML_TYPE_BF16)
            return GGML_TYPE_BF16;

        // Quantized + integer has no useful common integer
        // representation, so compute in F32.
        return GGML_TYPE_F32;
    }

    // Same type
     if (a == b)
        return a;

    // Floating point
    if (a == GGML_TYPE_F64 || b == GGML_TYPE_F64)
        return GGML_TYPE_F64;

    if (a == GGML_TYPE_F32 || b == GGML_TYPE_F32)
        return GGML_TYPE_F32;

    // float16 + bfloat16 to float32
    if ((a == GGML_TYPE_F16  && b == GGML_TYPE_BF16) ||
        (a == GGML_TYPE_BF16 && b == GGML_TYPE_F16))
        return GGML_TYPE_F32;

    if (a == GGML_TYPE_F16 || b == GGML_TYPE_F16)
        return GGML_TYPE_F16;

    if (a == GGML_TYPE_BF16 || b == GGML_TYPE_BF16)
        return GGML_TYPE_BF16;

    // Signed integers: wider type wins
    if (a == GGML_TYPE_I64 || b == GGML_TYPE_I64)
        return GGML_TYPE_I64;

    if (a == GGML_TYPE_I32 || b == GGML_TYPE_I32)
        return GGML_TYPE_I32;

    if (a == GGML_TYPE_I16 || b == GGML_TYPE_I16)
        return GGML_TYPE_I16;

    if (a == GGML_TYPE_I8 || b == GGML_TYPE_I8)
        return GGML_TYPE_I8;

    throw std::runtime_error("Unsupported GGML types: " + std::string(ggml_type_name(a)) + " and " + std::string(ggml_type_name(b)));
}
