#include "ggml/ExecutionRuntime.hpp"
#include "ggml/Scope.hpp"
#include "ggml/Context.hpp"
#include "ggml/Backend.hpp"
#include "ggml/Computation.hpp"
#include "ggml/ShardingRuntime.hpp"
#include "ProgressBar.hpp"
#include <chrono>
#include <thread>
#include <unordered_map>
#include <unordered_set>

ExecutionRuntime ExecutionRuntime::Default;


static std::string format_bytes(size_t bytes) {
    if (bytes >= 1024 * 1024 * 1024) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.2f GB", double(bytes) / (1024.0 * 1024.0 * 1024.0));
        return buf;
    }
    if (bytes >= 1024 * 1024) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.2f MB", double(bytes) / (1024.0 * 1024.0));
        return buf;
    }
    if (bytes >= 1024)
        return std::to_string(bytes / 1024) + " KB";
    return std::to_string(bytes) + " B";
}

static void print_buffer(const Device& device, size_t bytes, const char* usage) {
    if (bytes == 0)
        return;

    std::cerr << "Allocated buffer to "
              << ggml_backend_dev_name(*device)
              << " of size "
              << format_bytes(bytes)
              << usage
              << std::endl;
}

static void bind(std::mt19937& rng, Context& context, bool once_only, std::vector<std::pair<ggml_tensor*, std::vector<std::byte>>>* snapshots = nullptr) {
    for (auto& [tensor, binding] : context.bindings()) {
        if (binding.once != once_only)
            continue;

        // Dead tensors (outside the graph) are not allocated by the
        // liveness-aware graph allocator: nothing reads their value,
        // so skip the write.
        if ((*tensor)->buffer == nullptr)
            continue;

        auto bytes = binding.provider(rng);

        if (bytes.size() != ggml_nbytes(*tensor))
            throw std::runtime_error(std::string("bind(): size mismatch for '") + ggml_get_name(*tensor) + "'");

        ggml_backend_tensor_set(*tensor, bytes.data(), 0, bytes.size());

        // Store bound bytes to snapshot for later restoring.
        if (snapshots)
            snapshots->emplace_back(*tensor, std::move(bytes));
    }
}

static void copy(const Tensor& src, const Tensor& dst) {
    // A value a scope persists (a save) or the loop state of a repeat
    // scope (a feedback save) is carried between the scope's buffer and
    // the state context with a host-side copy: the value is read from
    // the source tensor (in the scope's buffer, on the scope's backend)
    // and written into the destination (a state tensor or a consumer
    // cell, on the CPU).
    //
    // Dead tensors (outside the graph) are not allocated by the
    // liveness-aware graph allocator: nothing reads their value, so
    // skip the write.
    if ((*dst)->buffer == nullptr)
        return;

    size_t nbytes = ggml_nbytes(*src);
    std::vector<std::byte> data(nbytes);
    ggml_backend_tensor_get(*src, data.data(), 0, nbytes);
    ggml_backend_tensor_set(*dst, data.data(), 0, nbytes);

    // std::cerr << "[copy] " << src.name() << " -> " << dst.name() << std::endl;
}

static void consider_backend(
    ggml_tensor* t,
    size_t scope_index,
    const std::unordered_map<ggml_tensor*, Backend*>& backend_of_weight,
    const std::unordered_map<ggml_tensor*, size_t>& scope_owner,
    const std::vector<Backend*>& scope_backends,
    Backend*& scope_backend
) {
    if (t == nullptr)
        return;

    auto it = backend_of_weight.find(t);
    if (it == backend_of_weight.end()) {
        // A tensor of another scope's context (a nested scope
        // referencing its enclosing scope's chain).
        auto oit = scope_owner.find(t);
        if (oit == scope_owner.end() || oit->second == scope_index)
            return;   // a scope-local tensor (a bound input, a consumer cell): it lives in the scope's own buffer

        // The owner scope precedes this one in the build order,
        // so its backend is already derived.
        auto* owner_backend = scope_backends[oit->second];
        if (scope_backend != nullptr && scope_backend != owner_backend)
            throw std::runtime_error(
                "run(): a nested scope's graph references the tensors of a scope "
                "running on a different backend than the weights it consumes -- "
                "restructure the computation so the nested scope's tensors live on one backend");

        scope_backend = owner_backend;
        return;
    }

    if (scope_backend != nullptr && scope_backend != it->second)
        throw std::runtime_error(
            "run(): a scope's graph consumes weights from several backends -- "
            "restructure the computation so the scope's weights live on one backend");

    scope_backend = it->second;
}

static Tensor state_cell(ComputationDescription& desc, const Tensor& value) {
    auto it = desc.state_cells.find(*value);
    if (it != desc.state_cells.end())
        return it->second;

    if (desc.find_scope(value) == nullptr)
        return value;

    Scope state_scope(desc.context());
    auto cell = Tensor::empty(value.shape(), value.dtype())
        .name(value.name() + std::string(" (state)"));

    desc.state_cells[*value] = cell;

    return cell;
}

void ExecutionRuntime::run(
    const std::vector<std::pair<Context*, Backend*>>& backends,
    std::mt19937& rng,
    ComputationDescription& desc,
    ShardingRuntime* sharding,
    ProgressBar* progress
) const {
    // The execution point: all the module forwards have been called —
    // all the low-level ggml tensor chains exist in their contexts.

    // The pinned (weights) contexts mapped to the backends the weights
    // are loaded on: a scope's graph runs on the backend of the weights
    // it consumes.
    std::unordered_map<Context*, Backend*> backend_of;
    for (const auto& [ctx, backend] : backends)
        backend_of[ctx] = backend;

    for (const auto& pin : desc.pinned) {
        if (!backend_of.count(pin))
            throw std::runtime_error("run(): the computation's pinned context (weights) has no backend in the backends list");
    }

    // All the state values live on the CPU for the whole run: holding
    // the state off the scopes' backends is what lets the scopes run on
    // different backends. A value crossing a scope boundary is carried
    // through a state tensor: the producing scope copies it into the
    // state tensor after its execution, and the consuming scope copies
    // it from the state tensor into a cell of its own context before it
    // executes (a graph may only reference the tensors of its own
    // buffer).
    Device cpu(GGML_BACKEND_DEVICE_TYPE_CPU);
    Backend cpu_backend(cpu);

    // The pinned tensors mapped to their context's backend.
    std::unordered_map<ggml_tensor*, Backend*> backend_of_weight;
    for (const auto& [ctx, backend] : backend_of) {
        for (auto t = ggml_get_first_tensor(**ctx); t; t = ggml_get_next_tensor(**ctx, t))
            backend_of_weight[t] = backend;
    }

    std::vector<ggml_cgraph*> graphs;
    graphs.reserve(desc.scopes.size());
    std::vector<Backend*> scope_backends;
    scope_backends.reserve(desc.scopes.size());

    // The scope that owns each scope-context tensor (the build-phase
    // tensors, looked up as scope-local).
    std::unordered_map<ggml_tensor*, size_t> scope_owner;
    for (size_t i = 0; i < desc.scopes.size(); ++i) {
        if (!desc.scopes[i].context)
            continue;

        for (auto t = ggml_get_first_tensor(**desc.scopes[i].context); t; t = ggml_get_next_tensor(**desc.scopes[i].context, t))
            scope_owner[t] = i;
    }

    // Derive the backend a scope's graph runs on from what the graph
    // consumes: a node reading a weight of a pinned context (its src
    // slots) pins the scope to that context's backend (a view node
    // views through view_src; the view chain is flattened, so view_src
    // is always the base tensor); a node reading a tensor of another
    // scope's context (a nested scope referencing its enclosing
    // scope's chain) pins the scope to the owner's backend -- a graph
    // may only run on one buffer, and the owner's tensors live in the
    // owner's. Every consumed pinned / cross-scope tensor resolves to
    // a single backend -> the scope runs on it. Nothing of either
    // kind: the scope only moves state values around -> it runs on the
    // CPU (the state's backend). Several backends: the user must break
    // the tie by restructuring the computation.

    if (progress)
        progress->push("Initializing", desc.scopes.size());

    // Build one graph per scope, built in the scope's context (its memory
    // comes from the context's pool): the body's tensor chain was
    // already recorded there at build time; ggml_build_forward_expand
    // expands it into the graph (the nodes, and the leaves — the
    // bound inputs of this context and the pre-allocated weights /
    // state-bound inputs). The graphs must be built BEFORE the buffers
    // are allocated: the meta backend is brittle about this order.
    for (size_t i = 0; i < desc.scopes.size(); ++i) {
        auto& r = desc.scopes[i];

        auto* gf = ggml_new_graph_custom(**r.context, r.context->capacity(), /*grads=*/false);

        // Build graph for every output Tensor.
        for (const auto& out : r.outputs)
            ggml_build_forward_expand(gf, *out);

        graphs.push_back(gf);

        Backend* scope_backend = nullptr;
        auto* nodes = ggml_graph_nodes(gf);
        for (int node = 0; node < ggml_graph_n_nodes(gf); ++node) {
            for (int src = 0; src < GGML_MAX_SRC; ++src)
                consider_backend(
                    nodes[node]->src[src], i, backend_of_weight, scope_owner, scope_backends, scope_backend);

            consider_backend(
                nodes[node]->view_src, i, backend_of_weight, scope_owner, scope_backends, scope_backend);
        }
        scope_backends.push_back(scope_backend != nullptr ? scope_backend : &cpu_backend);

        if (progress)
            progress->next();
    }

    if (progress)
        progress->pop();

    // The meta backend plans the whole trace before any meta buffer is
    // allocated: the plan's callback states are what the meta buffer
    // allocation reads (the per-device split of every static tensor).
    if (sharding != nullptr) {
        auto& plan = sharding->plan();

        if (plan.infeasible)
            throw std::runtime_error(
                "run(): the allocation plan is infeasible: " + plan.infeasible_reason + "\n\n" + sharding->dump_trace());

        std::cerr << plan.to_string();

        // The plan counts EVERY traced tensor (the weights plus every
        // intermediate value of every scope): it is the sum of the
        // tensor sizes, NOT the memory that gets allocated -- the
        // weights buffer holds the static tensors, and every scope
        // buffer holds only the peak of simultaneously-live tensors
        // (the liveness-aware graph allocation).
        auto total_sharded_bytes = 0.0;
        auto total_replicated_bytes = 0.0;

        for (auto& node : plan.nodes) {
            auto bytes = ggml_nbytes(sharding->raw_of()[node.id]);

            if (node.produced.type == ShardingRuntime::Dist::R)
                total_replicated_bytes += bytes;
            else
                total_sharded_bytes += bytes;
        }

        std::cerr << "Total tensor throughput: "
                  << format_bytes(total_sharded_bytes)
                  << " (sharded) + "
                  << format_bytes(total_replicated_bytes)
                  << " (replicated) = "
                  << format_bytes(total_sharded_bytes + total_replicated_bytes)
                  << std::endl;
    }

    // Allocate the pinned contexts (the weights) on their backends:
    // they stay resident for the whole run -- and every later run --
    // every scope reads them. The buffer is owned by the context, so a
    // re-run (or another computation sharing the weights) skips the
    // allocation.
    for (auto& [ctx, backend] : backend_of) {
        ctx->allocate(backend->device().buffer_type(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        print_buffer(backend->device(), ctx->allocated_size(), " (weights)");
    }

    // The state cells: the persistent cells (in the state context, on the
    // CPU) every value that crosses a scope boundary roundtrips through.
    // A scope's graph may reference only the tensors of its own buffer, so
    // a value crossing a scope boundary is carried through the state
    // context: the producing scope copies the value into its state cell
    // after every execution (a save), and every consuming scope copies it
    // from the state cell into a local cell of its own context before it
    // executes (a load) -- for a repeat scope, before and after every
    // iteration. A scope's local context therefore never references a
    // state-context tensor, and the scopes may run on different backends.
    //
    // A value the caller dereferenced has its state cell created at the
    // dereference (the description remembers it); a value that already
    // lives in the state context (a state() value) is its own state cell;
    // every other value (a scope output a scope consumes) gets a dedicated
    // state cell here -- the "need" the dereference registered as the
    // value's save/load. The state cells join the state context before its
    // allocation below (the allocation covers the tensors it holds at the
    // call).

    // Acknowledge the need of the scopes' state cells: allocate a state
    // cell for every value a scope saves or loads.
    for (const auto& scope : desc.scopes) {
        for (const auto& save : scope.saves)
            (void)state_cell(desc, save.dst_value);

        for (const auto& load : scope.loads)
            (void)state_cell(desc, load.src_value);
    }

    // Allocate the state context on the CPU: it stays resident for the
    // whole run -- and every later run -- it carries every value the
    // computation dereferenced (the state cells they were materialized
    // into), and the caller reads the computation's final value from it.
    if (desc.state) {
        desc.state->allocate(cpu.buffer_type(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        print_buffer(cpu, desc.state->allocated_size(), " (state)");
    }

    if (progress)
        progress->push("Executing", desc.scopes.size());

    // The weights: the one-shot bindings are streamed once into the
    // weights buffers.
    for (auto& [ctx, backend] : backend_of)
        bind(rng, *ctx, /*once_only=*/true);

    // The state's one-shot bindings: written into the allocated state
    // tensors before any execution reads them.
    if (desc.state)
        bind(rng, *desc.state, /*once_only=*/true);

    // Execute each scope.
    for (auto i = 0; i < desc.scopes.size(); ++i) {
        auto& r = desc.scopes[i];
        auto* gf = graphs[i];
        auto& scope_backend = *scope_backends[i];

        if (!r.context)
            continue;

        // Allocate this scope's scratch context on the scope's backend
        // (derived from its inputs): at any point in time only the weights,
        // the state, and at most one scope context are resident. The
        // tensors are unassigned first: a re-run finds a clean context
        // (the pointers of the previous run's freed buffers would
        // otherwise leak into the new allocation).
        //
        // Liveness-aware allocation (the graph allocator): a tensor's
        // storage is freed as soon as the graph stops consuming it, so
        // the buffer holds the peak of simultaneously-live tensors
        // instead of every tensor of the graph.
        r.context->allocate_graph(gf, scope_backend.device().buffer_type());
        print_buffer(scope_backend.device(), r.context->allocated_size(), " (graph)");

        // A PARTIAL (row-parallel) tensor on a device with a zero-sized
        // slice is never computed (the meta backend disables the compute
        // of every zero-slice tensor), so its storage keeps the stale
        // bytes the allocator left there; the AllReduce's in-place
        // 0.0f-scale zeroing of such a device cannot clear a stale NaN
        // (0.0f * NaN == NaN), and the butterfly sum would add the stale
        // values into the real result. Seed the storage with zero now,
        // while the graph allocation is fresh.
        if (sharding != nullptr)
            sharding->zero_partials();

        // The graph allocator (gallocr) treats a scope's bound inputs as
        // ordinary tensors: it may reuse their storage in place (an
        // in-place op writes its output over a leaf's buffer) and it frees
        // a leaf once its last consumer is allocated. For a single
        // execution that is harmless (each input is read once), but a
        // repeat scope re-executes the same graph, and the once-only
        // inputs are NOT re-written on every iteration -- so from the
        // second execution on they would be read back corrupted.
        // Snapshot the once-only inputs now, and restore them before every
        // execution below.
        std::vector<std::pair<ggml_tensor*, std::vector<std::byte>>> snapshots;

        // The bound inputs (once): written into the freshly allocated graph
        // tensors (ggml_backend_tensor_set).
        bind(rng, *r.context, /*once_only=*/true, r.repeat ? &snapshots : nullptr);

        ComputationScope::Repeat no_repeat{1, 0};
        auto& repeat = r.repeat ? *r.repeat : no_repeat;

        if (progress)
            progress->push("Computing (" + std::to_string(ggml_graph_n_nodes(gf)) + " graph nodes)", repeat.count);

        // The graph is a single allocation with multiple computations:
        // compute the SAME graph repeatedly. The loop state is carried
        // through the state context: before every iteration the
        // iteration value is copied from the state context into the
        // scope's context (the loads), and after every iteration the
        // iteration result is copied back from the scope's context
        // into the state context (the saves).
        for (repeat.iter = 0; repeat.iter < repeat.count; ++repeat.iter) {
            // The values this scope consumes: the state cells are copied
            // into the scope-local cells before the execution (the graph
            // may only reference the tensors of its own buffer).
            for (const auto& load : r.loads)
                copy(state_cell(desc, load.src_value), load.cell);

            // The re-bindable inputs: rewritten on every (re-)execution.
            bind(rng, *r.context, /*once_only=*/false);

            // Restore the once-only inputs the graph allocator may have
            // reused in place during the previous execution.
            for (auto& [t, data] : snapshots)
                ggml_backend_tensor_set(t, data.data(), 0, data.size());

            if (ggml_backend_graph_compute(*scope_backend, gf) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("run(): ggml_backend_graph_compute failed");

            // The values this scope persists: the outputs are copied into
            // the state cells after the execution (the state lives on the
            // CPU, the scope's outputs on the scope's backend).
            for (const auto& save : r.saves)
                copy(save.src, state_cell(desc, save.dst_value));

            if (progress)
                progress->next();
        }

        if (progress)
            progress->pop();

        // The scope is done: free its buffer. Nothing in the scope
        // context leaks outside -- the values that survive are in the
        // state context -- so every scope context is disposable.
        r.context->release();
    }

    if (progress)
        progress->pop();
}

// -------------------------------------------------------------------------
// Tensor creation / initialization
// -------------------------------------------------------------------------

ggml_tensor* ExecutionRuntime::new_tensor(
    ggml_type type,
    int n_dims,
    const int64_t* ne
) {
    return ggml_new_tensor(*Scope::context(), type, n_dims, ne);
}

ggml_tensor* ExecutionRuntime::new_tensor_1d(
    ggml_type type,
    int64_t ne0
) {
    return ggml_new_tensor_1d(*Scope::context(), type, ne0);
}

void ExecutionRuntime::set_input(
    ggml_tensor* tensor
) {
    ggml_set_input(tensor);
}

void ExecutionRuntime::set_param(
    ggml_tensor* tensor
) {
    // There is no GGML counterpart for this.
}

void ExecutionRuntime::set_output(
    ggml_tensor* tensor
) {
    ggml_set_output(tensor);
}

ggml_tensor* ExecutionRuntime::fill(
    ggml_tensor* tensor,
    float value
) {
    return ggml_fill(*Scope::context(), tensor, value);
}

// -----------------------------------------------------------------------------
// Copy / cast
// -----------------------------------------------------------------------------

ggml_tensor* ExecutionRuntime::cont(
    ggml_tensor* tensor
) {
    return ggml_cont(*Scope::context(), tensor);
}

ggml_tensor* ExecutionRuntime::dup(
    ggml_tensor* tensor
) {
    return ggml_dup(*Scope::context(), tensor);
}

ggml_tensor* ExecutionRuntime::cast(
    ggml_tensor* tensor,
    ggml_type type
) {
    return ggml_cast(*Scope::context(), tensor, type);
}

ggml_tensor* ExecutionRuntime::cpy(
    ggml_tensor* src,
    ggml_tensor* dst
) {
    return ggml_cpy(*Scope::context(), src, dst);
}

// -----------------------------------------------------------------------------
// Unary arithmetic
// -----------------------------------------------------------------------------

ggml_tensor* ExecutionRuntime::sqrt(
    ggml_tensor* tensor
) {
    return ggml_sqrt(*Scope::context(), tensor);
}

ggml_tensor* ExecutionRuntime::exp(
    ggml_tensor* tensor
) {
    // GGML_OP_EXP has no split-state rule in the meta backend; the
    // elementwise GGML_UNARY(EXP) does (handle_generic carries the src
    // state over). Same computation, meta-planable.
    return ggml_unary(*Scope::context(), tensor, GGML_UNARY_OP_EXP);
}

ggml_tensor* ExecutionRuntime::log(
    ggml_tensor* tensor
) {
    return ggml_log(*Scope::context(), tensor);
}

ggml_tensor* ExecutionRuntime::sin(
    ggml_tensor* tensor
) {
    return ggml_sin(*Scope::context(), tensor);
}

ggml_tensor* ExecutionRuntime::cos(
    ggml_tensor* tensor
) {
    return ggml_cos(*Scope::context(), tensor);
}

ggml_tensor* ExecutionRuntime::sigmoid(
    ggml_tensor* tensor
) {
    return ggml_sigmoid(*Scope::context(), tensor);
}
ggml_tensor* ExecutionRuntime::tanh(
    ggml_tensor* tensor
) {
    return ggml_tanh(*Scope::context(), tensor);
}

// -----------------------------------------------------------------------------
// Binary arithmetic
// -----------------------------------------------------------------------------

ggml_tensor* ExecutionRuntime::add(
    ggml_tensor* lhs,
    ggml_tensor* rhs
) {
    return ggml_add(*Scope::context(), lhs, rhs);
}

ggml_tensor* ExecutionRuntime::sub(
    ggml_tensor* lhs,
    ggml_tensor* rhs
) {
    return ggml_sub(*Scope::context(), lhs, rhs);
}

ggml_tensor* ExecutionRuntime::mul(
    ggml_tensor* lhs,
    ggml_tensor* rhs
) {
    return ggml_mul(*Scope::context(), lhs, rhs);
}

ggml_tensor* ExecutionRuntime::div(
    ggml_tensor* lhs,
    ggml_tensor* rhs
) {
    return ggml_div(*Scope::context(), lhs, rhs);
}

// -----------------------------------------------------------------------------
// Scalar operations
// -----------------------------------------------------------------------------

ggml_tensor* ExecutionRuntime::scale(
    ggml_tensor* tensor,
    float value
) {
    return ggml_scale(*Scope::context(), tensor, value);
}

ggml_tensor* ExecutionRuntime::clamp(
    ggml_tensor* tensor,
    float min,
    float max
) {
    return ggml_clamp(*Scope::context(), tensor, min, max);
}

// -----------------------------------------------------------------------------
// Matrix operations
// -----------------------------------------------------------------------------

ggml_tensor* ExecutionRuntime::mul_mat(
    ggml_tensor* lhs,
    ggml_tensor* rhs
) {
    return ggml_mul_mat(*Scope::context(), lhs, rhs);
}

// -----------------------------------------------------------------------------
// Reshape
// -----------------------------------------------------------------------------

ggml_tensor* ExecutionRuntime::reshape_1d(
    ggml_tensor* tensor,
    int64_t ne0
) {
    return ggml_reshape_1d(*Scope::context(), tensor, ne0);
}

ggml_tensor* ExecutionRuntime::reshape_2d(
    ggml_tensor* tensor,
    int64_t ne0,
    int64_t ne1
) {
    return ggml_reshape_2d(*Scope::context(), tensor, ne0, ne1);
}

ggml_tensor* ExecutionRuntime::reshape_3d(
    ggml_tensor* tensor,
    int64_t ne0,
    int64_t ne1,
    int64_t ne2
) {
    return ggml_reshape_3d(*Scope::context(), tensor, ne0, ne1, ne2);
}

ggml_tensor* ExecutionRuntime::reshape_4d(
    ggml_tensor* tensor,
    int64_t ne0,
    int64_t ne1,
    int64_t ne2,
    int64_t ne3
) {
    return ggml_reshape_4d(
        *Scope::context(),
        tensor,
        ne0,
        ne1,
        ne2,
        ne3
    );
}

// -----------------------------------------------------------------------------
// Permute / transpose
// -----------------------------------------------------------------------------

ggml_tensor* ExecutionRuntime::permute(
    ggml_tensor* tensor,
    int axis0,
    int axis1,
    int axis2,
    int axis3
) {
    return ggml_permute(
        *Scope::context(),
        tensor,
        axis0,
        axis1,
        axis2,
        axis3
    );
}

// -----------------------------------------------------------------------------
// Views
// -----------------------------------------------------------------------------

ggml_tensor* ExecutionRuntime::view_1d(
    ggml_tensor* tensor,
    int64_t ne0,
    size_t offset
) {
    return ggml_view_1d(
        *Scope::context(),
        tensor,
        ne0,
        offset
    );
}

ggml_tensor* ExecutionRuntime::view_2d(
    ggml_tensor* tensor,
    int64_t ne0,
    int64_t ne1,
    size_t nb1,
    size_t offset
) {
    return ggml_view_2d(
        *Scope::context(),
        tensor,
        ne0,
        ne1,
        nb1,
        offset
    );
}

ggml_tensor* ExecutionRuntime::view_3d(
    ggml_tensor* tensor,
    int64_t ne0,
    int64_t ne1,
    int64_t ne2,
    size_t nb1,
    size_t nb2,
    size_t offset
) {
    return ggml_view_3d(
        *Scope::context(),
        tensor,
        ne0,
        ne1,
        ne2,
        nb1,
        nb2,
        offset
    );
}

ggml_tensor* ExecutionRuntime::view_4d(
    ggml_tensor* tensor,
    int64_t ne0,
    int64_t ne1,
    int64_t ne2,
    int64_t ne3,
    size_t nb1,
    size_t nb2,
    size_t nb3,
    size_t offset
) {
    return ggml_view_4d(
        *Scope::context(),
        tensor,
        ne0,
        ne1,
        ne2,
        ne3,
        nb1,
        nb2,
        nb3,
        offset
    );
}

// -----------------------------------------------------------------------------
// Repeat
// -----------------------------------------------------------------------------

ggml_tensor* ExecutionRuntime::repeat(
    ggml_tensor* tensor,
    ggml_tensor* target
) {
    return ggml_repeat(*Scope::context(), tensor, target);
}

// -----------------------------------------------------------------------------
// Concatenation
// -----------------------------------------------------------------------------

ggml_tensor* ExecutionRuntime::concat(
    ggml_tensor* a,
    ggml_tensor* b,
    int dim
) {
    return ggml_concat(*Scope::context(), a, b, dim);
}

// -----------------------------------------------------------------------------
// Reduction
// -----------------------------------------------------------------------------

ggml_tensor* ExecutionRuntime::sum_rows(
    ggml_tensor* tensor
) {
    return ggml_sum_rows(*Scope::context(), tensor);
}

ggml_tensor * ExecutionRuntime::flash_attn_ext(
    ggml_tensor* q,
    ggml_tensor* k,
    ggml_tensor* v,
    ggml_tensor* mask,
    float scale,
    float max_bias,
    float logit_softcap)
{
    return ggml_flash_attn_ext(*Scope::context(), q, k, v, mask, scale, max_bias, logit_softcap);
}

ggml_tensor * ExecutionRuntime::conv_2d_direct(
    ggml_tensor* a,
    ggml_tensor* b,
    int s0,
    int s1,
    int p0,
    int p1,
    int d0,
    int d1)
{
    return ggml_conv_2d_direct(*Scope::context(), a, b, s0, s1, p0, p1, d0, d1);
}

ggml_tensor * ExecutionRuntime::conv_3d_direct(
    ggml_tensor* a,
    ggml_tensor* b,
    int s0,
    int s1,
    int s2,
    int p0,
    int p1,
    int p2,
    int d0,
    int d1,
    int d2,
    int n_channels,
    int n_batch,
    int n_channels_out)
{
    return ggml_conv_3d_direct(
        *Scope::context(), a, b, s0, s1, s2, p0, p1, p2, d0, d1, d2,
        n_channels, n_batch, n_channels_out);
}

ggml_tensor * ExecutionRuntime::conv_1d(
    ggml_tensor* a,
    ggml_tensor* b,
    int s0,
    int p0,
    int d0)
{
    return ggml_conv_1d(*Scope::context(), a, b, s0, p0, d0);
}

ggml_tensor * ExecutionRuntime::conv_1d_precise(
    ggml_tensor* a,
    ggml_tensor* b,
    int s0,
    int p0,
    int d0)
{
    // ggml_conv_1d downcasts the im2col to F16 for F32 weights (the
    // dot product then rounds both operands to F16); reproduce its
    // IM2COL + MUL_MAT composition with the im2col in the weight's
    // own dtype so an F32 convolution keeps fp32 precision.
    const auto ctx = *Scope::context();
    const auto im2col_type =
        a->type == GGML_TYPE_F32 ? GGML_TYPE_F32
      : a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32
      : GGML_TYPE_F16;

    auto im2col = ggml_im2col(ctx, a, b, s0, 0, p0, 0, d0, 0, false, im2col_type);

    auto result = ggml_mul_mat(
        ctx,
        ggml_reshape_2d(ctx, im2col, im2col->ne[0], (im2col->ne[2] * im2col->ne[1])),
        ggml_reshape_2d(ctx, a, (a->ne[0] * a->ne[1]), a->ne[2]));

    return ggml_reshape_3d(ctx, result, im2col->ne[1], a->ne[2], im2col->ne[2]);
}

ggml_tensor * ExecutionRuntime::conv_1d_dw(
    ggml_tensor* a,
    ggml_tensor* b,
    int s0,
    int p0,
    int d0)
{
    return ggml_conv_1d_dw(*Scope::context(), a, b, s0, p0, d0);
}

ggml_tensor * ExecutionRuntime::conv_1d_dw_precise(
    ggml_tensor* a,
    ggml_tensor* b,
    int s0,
    int p0,
    int d0)
{
    // The depthwise form of conv_1d_precise (see there for the dtype
    // rationale).
    const auto ctx = *Scope::context();
    const auto im2col_type =
        a->type == GGML_TYPE_F32 ? GGML_TYPE_F32
      : a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32
      : GGML_TYPE_F16;

    auto new_b = ggml_reshape_4d(ctx, b, b->ne[0], 1, b->ne[1], b->ne[2]);

    auto im2col = ggml_im2col(ctx, a, new_b, s0, 0, p0, 0, d0, 0, false, im2col_type);

    auto result = ggml_mul_mat(ctx, im2col, a);

    return ggml_reshape_3d(ctx, result, result->ne[0], result->ne[2], 1);
}

ggml_tensor * ExecutionRuntime::conv_transpose_1d(
    ggml_tensor* a,
    ggml_tensor* b,
    int s0,
    int p0,
    int d0)
{
    return ggml_conv_transpose_1d(*Scope::context(), a, b, s0, p0, d0);
}

ggml_tensor* ExecutionRuntime::get_rows(
    ggml_tensor* a,
    ggml_tensor* b)
{
    return ggml_get_rows(*Scope::context(), a, b);
}

ggml_tensor* ExecutionRuntime::set_rows(
    ggml_tensor* a,
    ggml_tensor* b,
    ggml_tensor* c)
{
    return ggml_set_rows(*Scope::context(), a, b, c);
}

ggml_tensor* ExecutionRuntime::norm(
    ggml_tensor* a,
    float eps) 
{
    return ggml_norm(*Scope::context(), a, eps);
}

ggml_tensor* ExecutionRuntime::rms_norm(
    ggml_tensor* a,
    float eps)
{
    return ggml_rms_norm(*Scope::context(), a, eps);
}

ggml_tensor* ExecutionRuntime::rope_ext(
    ggml_tensor* a,
    ggml_tensor* b,
    ggml_tensor* c,
    int n_dims,
    int mode,
    int n_ctx_orig,
    float freq_base,
    float freq_scale,
    float ext_factor,
    float attn_factor,
    float beta_fast,
    float beta_slow) 
{
    return ggml_rope_ext(*Scope::context(), a, b, c, n_dims, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
}

ggml_tensor* ExecutionRuntime::rope_multi(
    ggml_tensor* a,
    ggml_tensor* b,
    ggml_tensor* c,
    int n_dims,
    int sections[GGML_MROPE_SECTIONS],
    int mode,
    int n_ctx_orig,
    float freq_base,
    float freq_scale,
    float ext_factor,
    float attn_factor,
    float beta_fast,
    float beta_slow)
{
    return ggml_rope_multi(*Scope::context(), a, b, c, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
}

ggml_tensor* ExecutionRuntime::pool_2d(
    ggml_tensor* a,
    ggml_op_pool op,
    int k0,
    int k1,
    int s0,
    int s1,
    float p0,
    float p1) 
{
    return ggml_pool_2d(*Scope::context(), a, op, k0, k1, s0, s1, p0, p1);
}

ggml_tensor* ExecutionRuntime::interpolate(
    ggml_tensor* a,
    int64_t ne0,
    int64_t ne1,
    int64_t ne2,
    int64_t ne3,
    uint32_t mode) 
{
    return ggml_interpolate(*Scope::context(), a, ne0, ne1, ne2, ne3, mode);
}

ggml_tensor* ExecutionRuntime::upscale(
    ggml_tensor* a,
    int scale_factor,
    ggml_scale_mode mode)
{
    return ggml_upscale(*Scope::context(), a, scale_factor, mode);
}
