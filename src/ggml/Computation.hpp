#pragma once

#include "ggml/Context.hpp"
#include "ggml/Scope.hpp"
#include "ggml/Runtime.hpp"
#include <deque>
#include <memory>
#include <set>
#include <unordered_map>
#include <string>
#include <type_traits>
#include <utility>
#include <iostream>
#include <vector>

// Computation is the build-phase value: a Tensor (a ggml tensor handle in
// one of the computation's contexts) plus a shared Description of the whole
// computation. The build allocates nothing and executes nothing; the result
// is a lazy description that the ExecutionRuntime executes in one pass.
//
// A scope's temporary context is disposable: once the scope has executed,
// its buffer is freed. The values that must survive the scopes are exactly
// the ones the computation dereferences (operator*): each roundtrips
// through the state context (on the CPU) -- the producing scope writes the
// value into its state cell after every execution (a save), and every
// consuming scope copies it from the state cell into a local cell of its
// own temporary context before it executes (a load).

// A scope's graph may reference only the tensors of its own buffer (plus
// the weights of the backend it runs on), so a scope's local context never
// references a state-context tensor directly: a state value consumed inside
// a scope enters the scope's graph through a local cell (a leaf tensor in
// the scope's temporary context) the ExecutionRuntime fills from the state
// context. A value the caller reads back outside any scope is materialized
// into its state cell (in the state context, which stays resident).

struct ComputationScope {
    struct Repeat {
        size_t count; // number of iteration steps
        size_t iter; // the loop clock: the per-iteration providers read it
    };

    // A value the scope persists into the state context after every
    // execution: src is the scope's output (in the scope's temporary
    // context); the state cell of dst_value (in the state context, on the
    // CPU) is the cell the ExecutionRuntime copies it into after the scope
    // executes (after every iteration of a repeat scope). For a value the
    // scope produces, dst_value is the value itself (src); for a repeat
    // scope's loop state, dst_value is the carried value (the fold's
    // initial value) the iteration result replaces.
    struct Save {
        Tensor src;
        Tensor dst_value;
    };

    // A value the scope consumes: before the scope executes (before every
    // iteration of a repeat scope), the ExecutionRuntime copies the state
    // cell of src_value (in the state context, on the CPU) into cell (a
    // leaf tensor in the scope's temporary context). The scope's graph
    // references the cell, never the state cell, so the scope may run on a
    // different backend than the state context.
    struct Load {
        Tensor src_value;
        Tensor cell;
    };

    std::optional<Context> context;     // the graph's scratch (disposable)
    std::vector<Tensor> outputs;        // the graph's outputs (in the temporary context)
    std::optional<Repeat> repeat;       // the graph should repeat
    std::vector<Save> saves;            // the values the scope persists into the state context
    std::vector<Load> loads;            // the values the scope consumes from the state context
};

// Trait to extract tensors from T and reconstruct T from tensors.
// This allows the monad to process std::vector<Tensor> (or custom structs)
// identically to a single Tensor.
template <typename T>
struct ComputationValue {
    static T unwrap(const T& x) { return x; }
    static T wrap(const T& x) { return x; }
};

// Expansion for std::optional<T>
template <typename T>
struct ComputationValue<std::optional<T>> {
    static std::vector<Tensor> unwrap(const std::optional<T>& x) {
        if (x) return ComputationValue<T>::unwrap(*x);
        return {};
    }

    static std::optional<T> wrap(const std::vector<Tensor>& ts) {
        if (ts.empty()) return std::nullopt;
        return ComputationValue<T>::wrap(ts);
    }

    static std::optional<T> empty(const std::optional<T>& x) {
        if (x) return ComputationValue<T>::state(*x);
        return std::nullopt;
    }
};

// Expansion for std::vector<T>
template <typename T>
struct ComputationValue<std::vector<T>> {
    static std::vector<Tensor> unwrap(const std::vector<T>& x) {
        std::vector<Tensor> res;
        for (const auto& elem : x) {
            auto sub = ComputationValue<T>::unwrap(elem);
            res.insert(res.end(), sub.begin(), sub.end());
        }
        return res;
    }

    static std::vector<T> wrap(const std::vector<Tensor>& ts) {
        std::vector<T> res;
        res.reserve(ts.size());
        // Reconstructs the vector by wrapping each individual tensor.
        // This perfectly supports std::vector<Tensor> and any T that maps to a single tensor.
        for (const auto& t : ts) {
            res.push_back(ComputationValue<T>::wrap({t}));
        }
        return res;
    }

    static std::vector<T> empty(const std::vector<T>& x) {
        std::vector<T> res;
        res.reserve(x.size());
        for (const auto& elem : x) {
            res.push_back(ComputationValue<T>::empty(elem));
        }
        return res;
    }
};

template <>
struct ComputationValue<Tensor> {
    static std::vector<Tensor> unwrap(const Tensor& t) {
        return {t};
    }

    static Tensor wrap(const std::vector<Tensor>& ts) {
        return ts.at(0);
    }

    static Tensor empty(const Tensor& t) {
        return Tensor::empty(t.shape(), t.dtype());
    }

    static Tensor& output(Scope scope, Tensor& t) {
        // The meta backend skips a node whose view_src is a static
        // tensor (a GGML_OP_NONE in a host buffer) and asserts that the
        // graph's last node is not such a skip (ggml_backend_meta
        // _graph_compute: i_start == n_nodes). ggml flattens view chains
        // in ggml_set_view_op, so view_src is always the base tensor. A graph
        // that ends in a view of a static tensor has no computable last node,
        // so materialize it with a copy: the dup is a compute node the meta 
        // can place, and it keeps the output in the same (replicated) distribution
        // the plan committed.
        if ((*t)->view_src != nullptr && (*t)->view_src->op == GGML_OP_NONE)
            t = t.clone();

        // Materialize output tensor by making it contiguous if needed.
        else if (!t.is_contiguous())
            t = t.contiguous();
        
        // Mark output to active runtime.
        scope.runtime().set_output(*t);

        return t;
    }
};

struct ComputationDescription {
    std::set<Context*> pinned;        // provided from outside (pinned)
    std::optional<Context> state;     // created on demand
    // A deque, not a vector: push_back must not invalidate the references
    // to scope elements that Computation::scope() / fold() hold across the
    // user body (the body nests more scopes), nor the Context addresses
    // captured in the Scope frames.
    std::deque<ComputationScope> scopes;

    // The state cell (in the state context) of a value the caller
    // dereferences: the persistent cell the caller reads the value from
    // after the run. The state cells of the other values (scope outputs a
    // scope consumes) are allocated in the state context by the
    // ExecutionRuntime before the state context is allocated.
    std::unordered_map<ggml_tensor*, Tensor> state_cells;

    // The scratch / state context object capacity. A single scope's
    // graph can carry a lot of ggml objects: the MiniMax-H3 audio
    // VAE's BigVGAN decoder at the released shape builds about six
    // thousand (its ~127 alias-free activations each expand to
    // dozens of pad / upsample / downsample nodes).
    static constexpr size_t kContextCapacity = 16384;

    Context& context() {
        if (!state)
            state.emplace(kContextCapacity /*TODO: remove temporary fix to get around context exhaustion problem*/);
        return *state;
    }

    ComputationScope& add_scope() {
        scopes.push_back(ComputationScope());
        auto& r = scopes.back();
        r.context.emplace(kContextCapacity /*TODO: remove temporary fix to get around context exhaustion problem*/);
        return r;
    }

    // The scope whose scratch context owns the tensor, or nullptr when
    // the tensor lives outside the scope contexts (in the state or a
    // pinned context).
    ComputationScope* find_scope(const Tensor& t) {
        for (auto& scope : scopes) {
            if (!scope.context)
                continue;

            for (auto cur = ggml_get_first_tensor(**scope.context); cur != nullptr; cur = ggml_get_next_tensor(**scope.context, cur))
                if (cur == *t)
                    return &scope;
        }

        return nullptr;
    }

    // True when the tensor lives in the state context.
    bool in_state(const Tensor& t) {
        if (!state)
            return false;

        for (auto cur = ggml_get_first_tensor(**state); cur != nullptr; cur = ggml_get_next_tensor(**state, cur))
            if (cur == *t)
                return true;

        return false;
    }

};

template <class T>
class Computation {
public:
    struct VoidRef {};
    typedef std::conditional_t<std::is_void_v<T>, VoidRef, T> Ref;

    template <class Body, bool Void = std::is_void_v<T>>
    struct BindResult;

    template <class Body>
    struct BindResult<Body, true> {
        using type = std::invoke_result_t<Body&>;
    };

    template <class Body>
    struct BindResult<Body, false> {
        using type = std::invoke_result_t<Body&, T&>;
    };

    template <class Body,
              bool Void = std::is_void_v<T>,
              bool TakesValue = std::is_invocable_v<Body&, Scope&, Ref&>>
    struct ScopeResult;

    // The body of a void computation takes only the scope.
    template <class Body>
    struct ScopeResult<Body, true, false> {
        using type = std::invoke_result_t<Body&, Scope&>;
    };

    // The body of a non-void computation takes the value as a second
    // argument.
    template <class Body>
    struct ScopeResult<Body, false, true> {
        using type = std::invoke_result_t<Body&, Scope&, T&>;
    };

    // ...or omits the value argument entirely. The value is then not
    // passed to the body, so the body cannot reference it.
    template <class Body>
    struct ScopeResult<Body, false, false> {
        using type = std::invoke_result_t<Body&, Scope&>;
    };

    template <class Body, bool Void = std::is_void_v<T>>
    struct FoldResult;

    template <class Body>
    struct FoldResult<Body, true> {
        using type = std::invoke_result_t<Body&, Scope&, size_t&>;
    };

    template <class Body>
    struct FoldResult<Body, false> {
        using type = std::invoke_result_t<Body&, Scope&, size_t&, T&>;
    };

    template <class... Args>
    static Computation<std::vector<T>> all(const Computation<T>& first, const Args&... rest) {
        std::vector<T> values;
        values.reserve(1 + sizeof...(rest));

        values.push_back(*first);

        (
            [&] {
                if (rest.desc() != first.desc_)
                    throw std::runtime_error(
                        "all(): computations have different descriptions");

                values.push_back(*rest);
            }(),
            ...
        );

        return {
            std::move(values),
            first.desc_
        };
    }

    explicit Computation(std::set<Context*> pinned) : Computation() {
        desc_->pinned = std::move(pinned);
    }

    Computation() : ref_(), desc_() {
        desc_ = std::make_shared<ComputationDescription>();
    }

    Computation(Ref ref, std::shared_ptr<ComputationDescription> desc) : ref_(ref), desc_(desc) {

    }

    // Dereferences the computation value, materializing it into the
    // state context when it still lives in a scope's scratch context:
    // the scratch buffer dies with the scope, so the dereference returns
    // the persistent cell instead (see state_cell). The Description
    // records the materialization, which is the only data the
    // ExecutionRuntime needs to know which values the state context
    // must carry.
    T operator *() const {
        static_assert(!std::is_void_v<T>);

        auto values = ComputationValue<T>::unwrap(ref_);

        for (auto& value : values)
            value = deref(value);

        return ComputationValue<T>::wrap(values);
    }

    T* operator ->() {
        static_assert(!std::is_void_v<T>);

        auto values = ComputationValue<T>::unwrap(ref_);

        for (auto& value : values)
            value = deref(value);

        ref_ = ComputationValue<T>::wrap(values);

        return &ref_;
    }

    std::shared_ptr<ComputationDescription> desc() const {
        return desc_;
    }

    // Sequences this computation with a function that produces the next 
    // value from the current value. 
    template <class Body>
    auto bind(Body&& body) -> Computation<typename BindResult<Body>::type> {
        using U = typename BindResult<Body>::type;

        U next;

        if constexpr (std::is_void_v<T>) {
            next = body();
        } else {
            next = body(**this);
        }

        return {next, desc_};
    }

    // Creates a single-execution graph.
    // The provided `body` builds a low-level tensor chain within a fresh,
    // scheduler-allocated temporary context. The returned Computation<U>
    // wraps the output(s) of the body. Because the temporary context is
    // disposable after execution, the outputs survive across scopes only
    // through a dereference (operator*), which materializes them into the
    // state context. For a non-void computation the body may also omit the
    // value argument entirely; the value is then not passed to it.
    template <class Body>
    auto scope(Body body) -> Computation<typename ScopeResult<Body>::type> {
        using U = typename ScopeResult<Body>::type;

        auto& r = desc_->add_scope();
        Scope scope(*r.context);

        U out;

        if constexpr (std::is_void_v<T>) {
            out = body(scope);
        } else if constexpr (std::is_invocable_v<Body&, Scope&, Ref&>) {
            out = body(scope, **this);
        } else {
            out = body(scope);
        }

        auto values = ComputationValue<U>::unwrap(out);

        for (auto& value : values)
            value = ComputationValue<std::decay_t<decltype(value)>>::output(scope, value);

        r.outputs = values;

        return {ComputationValue<U>::wrap(values), desc_};
    }

    // The Computation loop.
    // The provided `body` builds a single graph that is re-executed `count` times.
    // The body receives the scope, the loop's iteration clock (`iter`), and the current
    // computational value. Per-iteration inputs are dynamically rewritten before each
    // execution, and the body's output is fed back into the loop's state cells after
    // every step (as a save) to persist the loop state.
    //
    // The carried value roundtrips through the state context on every
    // iteration: the body receives it through a local cell in the repeat
    // scope's context (the load the dereference registers), and the
    // iteration result is saved to the state cell of the carried value --
    // so before every iteration the ExecutionRuntime copies the value
    // from the state context into the repeat scope's context, and after
    // every iteration it copies the iteration result back from the repeat
    // scope's context into the state context.
    template <class Body>
    auto fold(size_t count, Body body) -> Computation<T> {
        using U = typename FoldResult<Body>::type;

        auto& r = desc_->add_scope();
        r.repeat = {count, 0};
        Scope scope(*r.context);

        U next;

        if constexpr (std::is_void_v<T>) {
            next = body(scope, r.repeat->iter);
        } else {
            // The body receives the carried value through a local cell in
            // the repeat scope's context (the dereference registers the
            // load).
            next = body(scope, r.repeat->iter, **this);
        }
        
        auto next_values = ComputationValue<U>::unwrap(next);

        for (auto& value : next_values)
            value = ComputationValue<std::decay_t<decltype(value)>>::output(scope, value);

        r.outputs = next_values;

        if constexpr (!std::is_void_v<T>) {
            // The carried value itself (not the local cell the body
            // received): the iteration results are saved to its state cell.
            auto curr_values = ComputationValue<T>::unwrap(ref_);

            for (auto i = 0; i < next_values.size(); ++i)
                r.saves.push_back({
                    next_values[i], // src
                    curr_values[i], // dst_value
                });
        }

        return *this;
    }

    // Creates an initial state cell.
    // Allocates a persistent tensor in the state context that exists before 
    // any graph runs. The value is populated by the provided `provider` callback.
    template <typename F>
    Computation<Tensor> state(const Tensor::Shape& shape, F&& provider) {
        // U is deduced from the provider's return type (std::vector<U>).
        using U = typename std::invoke_result_t<F, std::mt19937&>::value_type;
        auto cell = desc_->context().create<U>(shape, Context::Provider<U>(provider));
        return {cell, desc_};
    }

private:
    // The active scope (the scope whose temporary context is the active
    // context), or nullptr when no scope is active or the active context
    // is not a scope of this computation.
    ComputationScope* active_scope() const {
        if (!Scope::has_context())
            return nullptr;

        auto* context = &Scope::context();
        for (auto& scope : desc_->scopes)
            if (scope.context && &*scope.context == context)
                return &scope;

        return nullptr;
    }

    // Registers the need of a state cell for the value and materializes
    // it for consumption across a scope boundary: the producing scope's
    // scratch buffer dies with the scope, so a value a later scope (or
    // the caller) reads roundtrips through the state context (see
    // ExecutionRuntime::run).
    //
    // A save is registered in the producing scope: after every execution
    // of the producer, the scope's output is copied into the value's
    // state cell (in the state context, on the CPU).
    //
    // A load is registered in the consuming scope: the value's state cell
    // is copied into a local cell (a leaf tensor in the scope's temporary
    // context) before the scope executes -- the scope's graph references
    // the cell, never the state cell, so a scope's local context never
    // references a state-context tensor and the scope may run on a
    // different backend than the state context.
    //
    // A value the caller reads back outside any scope is materialized
    // into its state cell (in the state context, which stays resident for
    // the whole run). Every materialization of the same value in the same
    // consumer (scope or caller) returns the same cell, and a value that
    // is already where the consumer needs it (the consumer's own context,
    // or a pinned context a graph may reference directly) is returned
    // as-is.
    Tensor deref(const Tensor& value) const {
        auto* producer = desc_->find_scope(value);
        auto* consumer = active_scope();

        // Consume the value in the active scope through a local cell the
        // ExecutionRuntime fills from the state context before the scope
        // executes (a load, registered once per value).
        auto consume = [this, value, consumer]() -> Tensor {
            for (auto& load : consumer->loads)
                if (*load.src_value == *value)
                    return load.cell;

            Scope cell_scope(*consumer->context);
            auto cell = ComputationValue<Tensor>::empty(value).name(value.name() + std::string(" (load)"));

            consumer->loads.push_back({
                value, // src_value
                cell // cell
            });

            return cell;
        };

        // No scope boundary: the value is consumed in the scope that
        // produced it, or it is not a scope output at all (a state value
        // the caller reads back, or a weight in a pinned context a graph
        // may reference directly).
        if (consumer && producer && consumer == producer)
            return value;

        if (producer == nullptr) {
            // A value that lives in the state context and is consumed
            // inside a scope still must not be referenced by the scope's
            // graph: it enters the scope through a local cell the
            // ExecutionRuntime fills from the state value.
            if (consumer && desc_->in_state(value))
                return consume();

            return value;
        }

        // The value crosses a scope boundary: the producer scope
        // persists it into its state cell after every execution (a save,
        // registered once per value).
        bool saved = false;
        for (auto& save : producer->saves)
            if (*save.src == *value && *save.dst_value == *value)
                saved = true;

        if (!saved)
            producer->saves.push_back({
                value, // src
                value // dst_value
            });

        if (consumer)
            return consume();

        // The caller reads the value back: the value's state cell (in the
        // state context) is the persistent cell the caller holds.
        auto it = desc_->state_cells.find(*value);
        if (it != desc_->state_cells.end())
            return it->second;

        Scope cell_scope(desc_->context());
        auto cell = ComputationValue<Tensor>::empty(value).name(value.name() + std::string(" (state)"));

        desc_->state_cells[*value] = cell;

        return cell;
    }

    Ref ref_;
    std::shared_ptr<ComputationDescription> desc_;
};
