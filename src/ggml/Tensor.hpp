#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <cmath>
#include <optional>
#include <limits>
#include <cstring>
#include <ggml.h>

class Tensor {
public:
    template<typename T>
    struct DType;

    class Shape {
    public:
        static Shape broadcast(const Shape& lhs, const Shape& rhs);

        /** @brief Default-constructs a zero-shape with specified rank. */
        Shape(int64_t rank = 0) : ne_({0, 0, 0, 0}), rank_(rank) {}

        /** @brief Constructs a shape from an initializer list of dimension sizes.
         *
         * The number of elements in the list determines size. All remaining dimension slots are zeroed.
         */
        Shape(const std::initializer_list<int64_t>& list) : ne_({0, 0, 0, 0}), rank_(list.size()) {
            size_t i = 0;

            for (auto it = std::rbegin(list); it != std::rend(list); ++it)
                ne_[i++] = *it;
        }

        /** @brief Accesses the dimension at the given index. */
        const int64_t& operator [](const int64_t& index) const { return ne_[rank_ - 1 - normalize_index(index)]; }

        /** @brief Mutable access to the dimension at the given index. */
        int64_t& operator [](const int64_t& index) { return ne_[rank_ - 1 - normalize_index(index)]; }

        /** @brief Returns the logical number of dimensions (0–4). */
        const int64_t& rank() const { return rank_; }

        /** @brief Returns a pointer to the raw dimension array. */
        const int64_t* data() const { return ne_.data(); }

        /** @brief Converts the shape to a human-readable string representation. */
        std::string to_string() const;

        bool operator ==(const Shape& other) const {
            return ne_ == other.ne_ && rank_ == other.rank_;
        }

        bool operator !=(const Shape& other) const {
            return !(*this == other);
        }
    private:
        std::array<int64_t, 4> ne_;
        int64_t rank_;

        int64_t normalize_index(int64_t index) const {
            if (index < 0)
                index += rank_;

            if (index < 0 || index >= rank_)
                throw std::out_of_range("Shape index out of range: " + std::to_string(index) + ", but rank is " + std::to_string(rank_));

            return index;
        }

        friend class Tensor;
    };

    struct Slice {
        /** @brief The type of slice operation to perform. */
        enum class Kind {
            All,        // : — select all elements along dimension
            Index,      // i — select single element at index i (dimension is removed)
            Range,      // start:stop:step — select elements in range with step
            NewAxis,    // None — insert a new dimension of size 1
            Ellipsis,   // ... — expand to fill missing dimensions
        };

        Kind kind = Kind::All;
        std::optional<int64_t> start;
        std::optional<int64_t> stop;
        int64_t step = 1;

        /** @brief Creates a full-slice (:). */
        static const Slice all() {
            return {};
        }

        /** @brief Creates an index slice (i) selecting element at position i. */
        static Slice index(int64_t i) {
            Slice s;
            s.kind = Kind::Index;
            s.start = i;
            return s;
        }

        /** @brief Creates a range slice (start:stop:step). */
        static Slice range(std::optional<int64_t> start, std::optional<int64_t> stop, int64_t step = 1) {
            Slice s;
            s.kind = Kind::Range;
            s.start = start;
            s.stop = stop;
            s.step = step;
            return s;
        }

        /** @brief Creates a new-axis slice (None). */
        static Slice none() {
            Slice s;
            s.kind = Kind::NewAxis;
            return s;
        }

        /** @brief Creates an ellipsis slice (...). */
        static Slice ellipsis() {
            Slice s;
            s.kind = Kind::Ellipsis;
            return s;
        }
    };

    /** @brief Default-constructs an invalid Tensor. */
    Tensor() : t_(nullptr) {}

    /** @brief Constructs a Tensor wrapping the given ggml pointers, inferring shape.
     *
     * This is the only way to create a valid Tensor from raw ggml objects. The Tensor does not assume ownership
     * of either pointer — it is valid only while both ctx and t remain alive.
     * 
     * @remarks When Tensor shape is inferred, GGML collapses single dimensions so result can be not
     * what is expected. It is highly recommended to always pass the logical shape when constructing a Tensor.
     */
    explicit Tensor(ggml_tensor* t)
        : t_(t), shape_()
    {
        if (!!t_)
            return;

        Shape shape({t_->ne[3], t_->ne[2], t_->ne[1], t_->ne[0]});
        shape.rank_ = ggml_n_dims(t_); // NOTE: this collapses single dimensions
        shape_ = std::move(shape);
    }

    /** @brief Constructs a Tensor wrapping the given ggml pointers and a logical shape.
     *
     * This is the only way to create a valid Tensor from raw ggml objects. The Tensor does not assume ownership
     * of either pointer — it is valid only while both ctx and t remain alive.
     */
    explicit Tensor(ggml_tensor* t, const Shape& shape)
        : t_(t), shape_(shape) {}

    /** @brief Returns the number of logical dimensions. */
    int ndim() const {
        return shape_.rank();
    }

    /** @brief Returns the total number of elements in the tensor. */
    int64_t numel() const {
        if (!t_)
            return 0;

        return ggml_nelements(t_);
    }

    /** @brief Returns the data type of the underlying ggml_tensor. */
    ggml_type dtype() const {
        throw_if_not_valid();
        return t_->type;
    }

    /** @brief Returns true if tensor is valid; otherwise returns false. */
    operator bool() const {
        return t_ != nullptr;
    }

    /** @brief Returns the name of this tensor. */
    const char* name() const {
        return ggml_get_name(t_);
    }

    /** @brief Sets the name of this tensor. */
    const Tensor& name(const std::string& value) const {
        ggml_set_name(t_, value.c_str());
        return *this;
    }

    /** @brief Returns a contiguous copy of this tensor.
     *
     * Always produces a copy tensor regardless of whether the input is already contiguous. This is used when a 
     * shape-changing operation requires contiguous memory layout (e.g., reshape on non-contiguous tensors).
     */
    Tensor contiguous() const;

    /** @brief Returns true if tensor is contiguous; otherwise returns false. */
    bool is_contiguous() const {
        throw_if_not_valid();
        return ggml_is_contiguous(t_);
    }

    /** @brief Returns the logical shape of this tensor. */
    const Shape& shape() const {
        return shape_;
    }

    /** @brief Returns the raw ggml_tensor pointer. */
    ggml_tensor* operator *() const {
        return t_;
    }

    /** @brief Returns a copy of this tensor. */
    Tensor clone() const;

    /** @brief Return an input Tensor. */
    Tensor& input();

    /** @brief Scales a tensor with a constant. */
    Tensor scale(float value) const;

    /** @brief Creates an uninitialized tensor with the given shape and type. */
    template <typename T> static Tensor empty(const Shape& shape) {
        return empty(shape, DType<T>::value);
    }

    /** @brief Creates a scalar tensor filled with the given value. */
    template <typename T> static Tensor scalar(const T& value) {
        return full({}, (float)value);
    }

    /** @brief Creates a zero-filled tensor with the given shape and type. */
    static Tensor zeros(const Shape& shape) {
        return full(shape, 0.0f);
    }

    /** @brief Creates a one-filled tensor with the given shape and type. */
    static Tensor ones(const Shape& shape) {
        return full(shape, 1.0f);
    }

    /** @brief Creates an uninitialized tensor with the given shape and type. */
    static Tensor empty(const Shape& shape, ggml_type type);

    /** @brief Creates a filled tensor with the given value, shape and type. */
    template <typename T> static Tensor full(const Shape& shape, const T& value) {
        int64_t total = 1;

        for (auto i = 0; i < shape.rank(); ++i) {
            if (shape[i] != 0)
                total *= shape[i];
        }

        auto tensor = empty<T>(shape);

        tensor.name("full=" + std::to_string(value));

        return tensor.bind(std::vector<T>(total, value));
    }

    /** @brief Creates a tensor of the sequence start, start+step, ..., < stop.
     */
    static Tensor arange(float start, float stop, float step = 1.0f);

    /** @brief Concatenates a list of tensors along the given dimension `dim`. */
    static Tensor cat(const std::vector<Tensor>& tensors, int dim);

    /** @brief Stacks a list of tensors along the given dimension `dim`. */
    static Tensor stack(const std::vector<Tensor>& tensors, int64_t dim);

    template <typename T> Tensor& bind(const std::vector<T>& values) {
        std::vector<std::byte> bytes(values.size() * sizeof(T));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        return bind(std::move(bytes));
    }

    /** @brief Binds a value to tensor.
     */
    Tensor& bind(std::vector<std::byte>&& bytes);

    /** @brief Reshapes the tensor to a new shape.
     *
     * If the current tensor is non-contiguous, it is first made contiguous (copy). Shape-changing operations 
     * rely on linear element counts — the total number of elements must match. A dimension value of -1 
     * triggers automatic inference from the remaining dimensions (total elements / product of known dims).
     */
    Tensor reshape(const Shape& shape) const;

    /** @brief Permutes all four dimensions according to `order` [d0, d1, d2, d3].
     *
     * This produces a view tensor (shares underlying buffer). Negative indices are supported for each 
     * dimension in the order (e.g., -1 refers to the last dimension). Dimensions beyond ndim() are clamped.
     */
    Tensor permute(const Shape& dims) const;

    /** @brief Swaps two dimensions, producing a view tensor. */
    Tensor transpose(int64_t dim0, int64_t dim1) const;

    /** @brief Removes a single dimension at the given index `dim` (must have size 1). */
    Tensor squeeze(int64_t dim) const;

    /** @brief Inserts a new dimension of size 1 at the given index `dim`. */
    Tensor unsqueeze(int64_t dim) const;

    /** @brief Flattens dimensions from `start_dim` to `end_dim` into a single dimension. */
    Tensor flatten(int64_t start_dim=0, int64_t end_dim=-1) const;

    /** @brief Reverses a previous flatten: splits dimension `dim` into the given shape. */
    Tensor unflatten(int64_t dim, const Shape& shape);

    /** @brief Narrows a dimension: keeps elements [start, start+length) along `dim`.
     *
     * This produces a view tensor (shares underlying buffer). Equivalent to PyTorch's narrow() indexing.
     */
    Tensor narrow(int64_t dim, int64_t start, int64_t length) const;

    Tensor expand(const Shape& new_shape) const;

    Tensor repeat(const Shape& repeats) const;

    /** @brief Pads the tensor along its innermost dimensions, mirroring
     *  torch.nn.functional.pad.
     *
     * `pad` is a list of 2*d non-negative pad amounts, the innermost
     * dimension first: [d_{last}_left, d_{last}_right, ..., d_{rank-d}_left,
     * d_{rank-d}_right]. Only 1-D to 4-D tensors are supported.
     *
     * Modes:
     *  - "constant" (the default): the padded area is filled with `value`
     *    (default 0). Any pad amount is allowed and the list may cover all
     *    `rank` dimensions (2*rank entries), like torch.
     *  - "reflect": edge-exclusive mirror — [a, b, c, d] with (1, 1) becomes
     *    [b, a, b, c, d, c]. Each pad amount must be less than the extent of
     *    the padded dimension (torch's constraint); a violation throws.
     *  - "replicate": edge-inclusive mirror — [a, b, c, d] with (2, 2)
     *    becomes [a, a, a, b, c, d, d, d]. Any pad amount (including amounts
     *    past the extent) is allowed.
     *
     * The "reflect" and "replicate" modes pad only the innermost dimensions,
     * at most three of them, and follow torch's supported combinations
     * (2-D input: 1 dim, 3-D: 1-2 dims, 4-D: 2-3 dims) — with one extension:
     * 1-D inputs are supported as well, which torch's F.pad rejects.
     * Negative amounts (a crop in torch) are not supported and throw.
     *
     * The result keeps the input's dtype and is a graph of the existing
     * fill / repeat / view / concat ops, so the op works through the meta
     * backend and in Computation<Tensor> graphs.
     */
    Tensor pad(const std::vector<int64_t>& pad, const std::string& mode = "constant", float value = 0.0f) const;

    /** @brief Selects slices along `dim` at the positions of `indices`,
     *  mirroring torch.index_select.
     *
     * `indices` must be a 1-D integer tensor (any integer dtype is
     * accepted); the result has self's shape with `dim` replaced by
     * `indices.shape[0]`. Repeated and out-of-order indices are
     * supported. The result keeps self's dtype.
     *
     * The selection is a graph of the existing reshape /
     * GGML_OP_GET_ROWS / (cast) ops, so the op works through the meta
     * backend and in Computation<Tensor> graphs; `indices` may be a
     * computed (non-leaf) tensor.
     */
    Tensor index_select(int64_t dim, const Tensor& indices) const;

    /** @brief Copies `source` into this tensor's slices at `indices`
     *  along `dim`, mirroring torch.Tensor.index_copy_ (the graph form:
     *  returns the updated buffer instead of mutating in place).
     *
     * For every position k of `indices`, the buffer slice at
     * `indices[k]` is replaced by the k-th slice of `source`. `source`
     * must have this tensor's shape with `dim` replaced by
     * `indices.shape[0]`. Untouched slices keep the buffer value.
     * `indices` must be a 1-D integer tensor with values in [0, extent
     * of dim); the buffer must be a floating-point tensor.
     *
     * Repeated indices write in order (the later write wins), like
     * torch.index_copy_: the op builds one GGML_OP_SET_ROWS per index
     * (chained so the graph executes the writes in order) for up to 512
     * indices, and a single parallel SET_ROWS for larger scatters. The
     * parallel form is correct for non-repeated indices (the packed-
     * sequence pattern: disjoint video / audio / text ranges); repeated
     * indices in a scatter of more than 512 rows are not supported.
     *
     * The op is a graph of the existing permute / reshape /
     * GGML_OP_SET_ROWS ops (the set_rows result is a view of the
     * buffer), so it works through the meta backend and in
     * Computation<Tensor> graphs, and multiple index_copy calls into
     * the same buffer compose: each runs in graph order after the
     * previous one.
     */
    Tensor index_copy(int64_t dim, const Tensor& indices, const Tensor& source) const;

    /** @brief Chunks a tensor into `n` roughly equal pieces along dimension `dim`. */
    std::vector<Tensor> chunk(int n, int64_t dim = 0) const;

    /** @brief Splits a tensor into chunks of size `split_size` along dimension `dim`. */
    std::vector<Tensor> split(int64_t split_size, int64_t dim = 0) const;

    /** @brief Splits a tensor into chunks of specified sizes along dimension `dim`. */
    std::vector<Tensor> split_with_sizes(const std::vector<int64_t>& split_sizes, int64_t dim = 0) const;

    /** @brief Copies this tensor to another tensor. */
    Tensor copy_to(Tensor dest) const;

    Tensor operator+(Tensor rhs) const;

    Tensor operator-(Tensor rhs) const;

    Tensor operator*(Tensor rhs) const;

    Tensor operator/(Tensor rhs) const;

    Tensor operator -() const {
        return *this * -1.0f;
    }

    template <typename T>
    Tensor operator+(const T& rhs) const {
        return *this + scalar<T>(rhs);
    }

    template <typename T>
    Tensor operator-(const T& rhs) const {
        return *this - scalar<T>(rhs);
    }

    template <typename T>
    Tensor operator*(const T& rhs) const {
        return scale((float)rhs);
    }

    template <typename T>
    Tensor operator/(const T& rhs) const {
        return scale(1.0f / (float)rhs);
    }

    Tensor clamp(float a, float b) const;

    Tensor sum(int64_t dim, bool keepdim = false) const;

    Tensor mean(int64_t dim, bool keepdim = false) const;
    /** @brief Pools the tensor's last dimension adaptively, mirroring
     *  torch.nn.functional.adaptive_avg_pool1d for 2-D (N, L) and 3-D
     *  (N, C, L) tensors: the result has the input's shape with the last
     *  dimension replaced by `output_size`, each output element the mean
     *  of its input bucket.
     *
     * The bucket boundaries match torch exactly: for output index i,
     * the bucket is [i * L / out, 1 + ((i + 1) * L - 1) / out) in
     * integer arithmetic — never empty, and overlapping when
     * `output_size` exceeds the input extent (the upsampling case).
     * `output_size` must be positive; the input's last extent must be
     * at least 1 (all other ranks are kept as-is).
     *
     * The op is a graph of the existing narrow / mean / cat ops, so it
     * works through the meta backend and in Computation<Tensor> graphs.
     */
    Tensor adaptive_avg_pool1d(int64_t output_size) const;

    Tensor operator[](const size_t& index) const {
        return narrow(0, index, 1).squeeze(0);
    }

    Tensor operator [](const std::vector<Slice>& indices) const;
private:
    ggml_tensor* t_;
    Shape shape_;

    template <typename T> friend Tensor operator-(const T& value, const Tensor& tensor);
    template <typename T> friend Tensor operator/(const T& value, const Tensor& tensor);
    friend Tensor abs(const Tensor& tensor);
    friend Tensor sqrt(const Tensor& tensor);
    friend Tensor exp(const Tensor& tensor);
    friend Tensor log(const Tensor& tensor);
    friend Tensor sin(const Tensor& tensor);
    friend Tensor cos(const Tensor& tensor);
    friend Tensor sigmoid(const Tensor& tensor);
    friend Tensor tanh(const Tensor& tensor);
    friend Tensor pow(const Tensor& base, const Tensor& exponent);
    friend Tensor pow(const Tensor& base, float exponent);
    friend Tensor pow(float base, const Tensor& exponent);

    static int normalize_dim(const std::string& method, int64_t dim, int64_t rank, bool allow_end = false);

    void throw_if_not_valid() const;
};

template <typename T>
inline Tensor operator+(const T& value, const Tensor& tensor) {
    return tensor + value;
}

template <typename T>
inline Tensor operator-(const T& value, const Tensor& tensor) {
    return Tensor::scalar<T>(value) - tensor;
}

template <typename T>
inline Tensor operator*(const T& value, const Tensor& tensor) {
    return tensor * value;
}

template <typename T>
inline Tensor operator/(const T& value, const Tensor& tensor) {
    return Tensor::scalar<T>(value) / tensor;
}

inline Tensor abs(const Tensor& tensor) {
    auto pos = tensor.clamp(0.0f, std::numeric_limits<float>::infinity());
    auto neg = tensor.clamp(-std::numeric_limits<float>::infinity(), 0.0f);

    return pos - neg;
}

Tensor sqrt(const Tensor& tensor);

Tensor exp(const Tensor& tensor);

Tensor log(const Tensor& tensor);

Tensor sin(const Tensor& tensor);

Tensor cos(const Tensor& tensor);
Tensor sigmoid(const Tensor& tensor);

Tensor tanh(const Tensor& tensor);

/** @brief The tanh-approximation GeLU, the explicit `gelu_pytorch_tanh`
 *  expression from transformers' ACT2FN:
 *  `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
 *
 *  Note: torch.nn.functional.gelu(x, approximate="tanh") is a different
 *  (close, but not bit-identical) implementation of the same formula;
 *  this matches the explicit expression, which is what the Qwen3-VL
 *  vision MLP and the MiniMax-H3 audio VAE's GeGLU MLP use.
 *
 *  Composed from the existing mul / add / scale / tanh ops (constants
 *  in fp32), so it works through the meta backend and in
 *  Computation<Tensor> graphs; the result keeps the input's dtype.
 */
inline Tensor gelu_tanh(const Tensor& tensor) {
    // sqrt(2/pi) in double, then to fp32: torch multiplies the fp32
    // tensor by the double scalar, which the kernel casts to fp32.
    const float c = (float)std::sqrt(2.0 / 3.14159265358979323846);
    auto cube = tensor * tensor * tensor;
    auto inner = tensor + cube * 0.044715f;
    auto gate = tanh(c * inner) + 1.0f;

    return (tensor * 0.5f) * gate;
}
/** @brief The exact (erf) GeLU, `torch.nn.GELU()` / `F.gelu(x)`:
 *  `0.5 * x * (1 + erf(x / sqrt(2)))`.
 *
 *  erf is the Abramowitz & Stegun 7.1.26 rational approximation
 *  (max |error| 1.5e-7), composed from the abs / exp / div / mul /
 *  add ops, so it works through the meta backend and in
 *  Computation<Tensor> graphs; the result keeps the input's dtype.
 *
 *  The formula is the branch-free form of the odd-function
 *  decomposition, which avoids sign(x) = x / |x| (0/0 at x = 0):
 *  with P(u) = erfc(u) approximated at u = |x| / sqrt(2),
 *  gelu(x) = 0.5 * (x + |x|) - 0.5 * |x| * P.
 */
inline Tensor gelu(const Tensor& tensor) {
    // sqrt(2) in double, then to fp32.
    const float inv_sqrt2 = 1.0f / (float)std::sqrt(2.0);

    auto ax = abs(tensor);
    auto u = ax * inv_sqrt2;
    auto t = 1.0f / (1.0f + 0.3275911f * u);
    auto poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    auto erfc = poly * exp(u * -u);

    return (tensor + ax) * 0.5f - ax * erfc * 0.5f;
}


inline Tensor pow(const Tensor& base, const Tensor& exponent) {
    // exp(exponent * log(x))  — works for arbitrary real exponents
    return exp(log(base) * exponent);
}

inline Tensor pow(const Tensor& base, float exponent) {
    return exp(log(base) * exponent);
}

inline Tensor pow(float base, const Tensor& exponent) {
    return exp(log(base) * exponent);
}

inline Tensor rsqrt(const Tensor& tensor) {
    // exp(log(x) * -0.5) instead of 1.0f / sqrt(x): the scalar-over-tensor
    // division would broadcast-lift the scalar to a replicated tensor and
    // divide R by S(a), which the tensor-parallel meta backend cannot
    // execute. The pow() form keeps every op in the sharded state.
    return pow(tensor, -0.5f);
}

template<>
struct Tensor::DType<float> {
    static constexpr ggml_type value = GGML_TYPE_F32;
};

template<>
struct Tensor::DType<ggml_fp16_t> {
    static constexpr ggml_type value = GGML_TYPE_F16;
};

template<>
struct Tensor::DType<ggml_bf16_t> {
    static constexpr ggml_type value = GGML_TYPE_BF16;
};

template<>
struct Tensor::DType<int64_t> {
    static constexpr ggml_type value = GGML_TYPE_I64;
};

template<>
struct Tensor::DType<int32_t> {
    static constexpr ggml_type value = GGML_TYPE_I32;
};

template<>
struct Tensor::DType<int16_t> {
    static constexpr ggml_type value = GGML_TYPE_I16;
};

template<>
struct Tensor::DType<int8_t> {
    static constexpr ggml_type value = GGML_TYPE_I8;
};

template<>
struct Tensor::DType<void> {
    static ggml_type unify(ggml_type a, ggml_type rhs);
};
