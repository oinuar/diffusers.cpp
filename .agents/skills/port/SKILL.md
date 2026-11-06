---
name: port
description: Use when a Python reference (diffusers / transformers / torch) is turned into a working, tested C++ port.
disable-model-invocation: true
---
# Porting Guide

How to take a Python reference (diffusers / transformers / torch) and turn it into a working, tested C++ port.

Two invariants for everything you port:

1. **Mirror the Python implementation module by module** — class names, structure, formulas, config schemas, tensor names.
2. **Replace the Python/PyTorch runtime in a few systematic ways** — see [Runtime mapping](#runtime-mapping).

## Workflow

1. [Study the Python source code](#1-study-the-python-source-code)
2. [Analyze what is already implemented in C++](#2-analyze-what-is-already-implemented-in-c)
3. [Plan the tensor operators, modules, and porting order](#3-plan-the-port)
4. [Port the single-device CPU path 1:1, with tests](#4-port-the-single-device-cpu-path-11)
5. [Check the single-device suite passes (N_DEVICES=1)](#5-check-the-single-device-suite-passes)
6. [Run the sharded multi-device path (N_DEVICES=2)](#6-run-the-sharded-multi-device-path)
7. [Plan the sharded path, if the plan is infeasible](#7-plan-the-sharded-path-if-the-plan-is-infeasible)
8. [Optimize the port](#8-optimize-the-port)
9. [Analyze the quantization](#9-analyze-the-quantization)
10. [Write the quantization config](#10-write-the-quantization-config)

Steps 1–3 are reading and planning; step 4 is the port proper, worked bottom-up: **tensor ops → modules → pipeline**; steps 5–7 get the port working on one and two devices; step 8 optimizes the working port; steps 9–10 make it shippable. Every implementation step ends with a test command — a unit is done when that command is green.

## Layout

| What | Where |
|---|---|
| Pinned Python reference (diffusers, transformers commits) | `test/requirements.txt` |
| Tensor operators | `src/ggml/Tensor.{hpp,cpp}` |
| NN primitives (`Linear`, `Conv2d`, `LayerNorm`, …) | `src/nn/` |
| Ported diffusers modules | `src/diffusers/models/` |
| Ported transformer models | `src/transformers/models/` |
| Ported pipelines | `src/diffusers/pipelines/` |
| Cross-check tests (mirror the source paths) | `test/src/` |
| Test CLIs | `test/utils/` |
| Quantization spec grammar + quant/dequant round-trip helpers | `test/utils/__init__.py` |
| Model conversion and quantization configs | `utils/convert-model/` |

## 1. Study the Python source code

The Python reference is pinned in `test/requirements.txt` (diffusers and transformers at specific commits) and installed in the test venv (`test/.venv`) — read the source exactly as the tests run against it.

Read the pipeline and everything it touches, and take notes on:

- **The pipeline's `__call__`** — the numbered steps, every option and its Python default (they become the `GenerationOptions` fields), and the components the pipeline holds.
- **Each component model** — the `config.json` schema (fields and HF defaults), the module tree (child attribute names — they define the tensor-name paths), and every `forward` formula.
- **The scheduler and tokenizer** — the step/sampling functions and prompt processing.
- **The torch op set** — list every op the port will need and check it against the [tensor operators](#tensor-operators) table; anything missing is work for [step 4.1](#41-tensor-operators).

The output of this step is the reference for the whole port: per component, the module tree with tensor names, the config schemas, and the op list.

## 2. Analyze what is already implemented in C++

Before writing anything, find out what already exists — sibling pipelines share components:

| Layer | Where | What to look for |
|---|---|---|
| Tensor operators | `src/ggml/Tensor.{hpp,cpp}` | the ops from step 1's op list |
| NN primitives | `src/nn/` | `Linear`, `Conv2d`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `Embedding`, attention |
| Ported modules | `src/diffusers/models/`, `src/transformers/models/` | e.g. the flux2 transformer blocks, the Qwen3 text encoder, the Flux2 VAE |
| Ported pipelines | `src/diffusers/pipelines/` | earlier ports to copy the shape from |
| Tests | `test/src/` | mirrors the source paths — a module with a green test is already ported; reuse it, do not re-port it |

Diff the step 1 notes against this: the work list is the missing ops, the missing modules, and the missing components/pipeline.

## 3. Plan the port

Plan bottom-up, in dependency order — a module can only be ported (and tested) once the ops and sub-modules it uses exist:

1. **Tensor operators first.** Each missing op: its name and the exact torch semantics to match (broadcasting, keepdim, dtype).
2. **Modules leaves-first.** Normalizations and embeddings → attention and feed-forward → transformer blocks → component models (text encoder, transformer, VAE).
3. **The pipeline last**, once every component is green.

Write the plan down (e.g. one todo per unit) so progress is trackable. Keep the plan 1:1 — step 4 ports the single-device CPU path only; sharding and quantization are handled later (steps 6–10), never up front.

## 4. Port the single-device CPU path 1:1

Port the step 3 plan in order: tensor ops → modules → pipeline. Two rules for this step:

- **1:1 mirror** — the port is the Python implementation with the [runtime replaced](#runtime-mapping); no restructuring for sharding or memory. Sharding-driven adjustments come later as [module patches](#module-patches) (step 7), applied only when the graph runs through the sharding runtime.
- **Test every unit as it lands** — each unit below ends with a ctest command; the unit is done when that command is green.

### 4.1 Tensor operators

Most `forward` methods translate line for line, because the tensor operator syntax is deliberately as close as possible to Python/PyTorch ([syntax reference](#tensor-operators)). If the Python code uses an op that `Tensor.hpp` doesn't have:

1. Implement it in `Tensor.cpp` as a ggml mapping, matching torch semantics exactly — broadcasting rules. Remember the op **builds the graph**: it returns a new tensor node in the current `Context`, nothing is computed at call time.
2. Add `test/src/ggml/Tensor/<op>.py` modeled on test/src/ggml/Tensor/<op>.py: feed the same random inputs to the `test-tensor-cli` binary and to torch, and compare. Cover same-shape, trailing/singleton broadcasting, scalar, and cross-rank cases.
3. Run it: `ctest --test-dir build -j8 --output-on-failure -R "src-ggml-Tensor-<op>"` (ctest names mirror the test path).

### 4.2 Modules

Work from the Python class (e.g. something under `diffusers/src/diffusers/models/...` in the pinned reference).

#### 4.2.1 Mirror the class skeleton

```cpp
class MyNorm : public Module {
public:
    struct Config {
        static Config from_file(const std::filesystem::path& path);  // parse config.json
        int64_t dim = ...;                                           // defaults = the HF defaults
        float eps = 1e-5f;
    };

    MyNorm(const Config& cfg) {
        // child name = the Python attribute name (it defines the tensor-name path)
        modules["weight"] = std::make_shared<Parameter>(Tensor::Shape{cfg.dim});
    }

    Tensor forward(Scope scope, Tensor x) {
        auto weight = weight()->forward(scope);   // Parameter returns its loaded tensor
        return (x * rsqrt(x.sum(-1, true) / dim_ + eps_)) * weight;
    }

    std::shared_ptr<Parameter> weight() const {
        return std::static_pointer_cast<Parameter>(modules.at("weight"));
    }

private:
    int64_t dim_;
    float eps_;
};
```

- **Class name = Python class name.** The model must be constructible from the same upstream `config.json` schema (`Config::from_file`), so keep the config fields and their defaults.
- **Child names define the tensor-name path.** The `modules` map key is the Python attribute name; the dotted path (e.g. `transformer_blocks.0.attn.q.weight`) is how the GGUF loader matches parameters — keep it identical to upstream.
- **`Parameter` holds a declared shape and dtype — no data.** Data is bound at load time by the visitor; a ported model is therefore fully constructible from config before any weights exist.

#### 4.2.2 Implement `forward`

Translate the Python `forward` line by line with the [tensor operator syntax](#tensor-operators). Rules:

- Signature is `forward(Scope scope, ...)` — the `Scope` is the compute-tensor allocation unit; pass it to every sub-module call.
- Return a `Tensor` built from ops; no in-place mutation, no autograd.
- Call sub-modules through the typed accessors (`static_pointer_cast`), mirroring `self.sub_module(...)` calls.

#### 4.2.3 Test it

1. Add `test/src/<same path as the module>/<ClassName>.py` with a `unittest.TestCase` subclass (see e.g. `test/src/diffusers/models/transformers/flux2/`). Build the class with the smallest config that keeps the real shape structure, generate random weights with `torch.Generator`, pass them to the C++ CLI via `--param` options, and compare against the Python reference.
2. Run it: `ctest --test-dir build -j8 --output-on-failure -R "<path-derived name>"`, e.g. `-R "src-diffusers-models-transformers-flux2-MyNorm"`.
3. If the C++ CLI crashes or test fails with assertion, the test writes a reproduction Python script to `build/test-repro/` — run it to reproduce the exact failure.

Each test directory is driven by its own CLI: `test/src/ggml/Tensor/` → `test-tensor-cli`, `test/src/nn/` → `test-nn-cli`, `test/src/diffusers/` → `test-diffusers-cli`, `test/src/diffusers/flux2` → `test-flux2-cli`, `test/src/transformers/` → `test-qwen3-cli`.

### 4.3 The pipeline

#### 4.3.1 Mirror the composition

The pipeline class holds the same components as the Python one. `from_pretrained` (see `Flux2KleinPipeline::from_pretrained` for example):

1. Constructs each model from its component's `config.json` (`Config::from_file`).
2. Loads each component's `model.gguf` by walking the module tree: `GGUFLoaderVisitor` wrapped in a `RethrowVisitor`, then `accept(...)`, `rethrow()`, and `validate()` (reports checkpoint tensors that were never loaded).
3. Loads the tokenizer from the component's `tokenizer/` folder.

#### 4.3.2 Translate `__call__` into `operator()`

- Map the numbered steps of Python's `__call__` one to one; keep the numbered step comments.
- `operator()` takes one `Context` per component plus a `GenerationOptions` struct that mirrors the `__call__` arguments (with the Python defaults) and **returns a `Computation<Tensor>`** — it builds the graph, it does not run it.
- Use `computation.scope(...)` for per-step sub-graphs; random noise comes from `computation.state(...)` with `std::mt19937` (a different RNG stream than torch — deterministic runs and tests pass random values as arguments instead).
- The eager loops become a `fold` over a state held in a `std::shared_ptr` (the computation executes lazily, so the schedule must outlive the construction).
- Public Python methods (e.g. `encode_prompt`, `prepare_image_latents`, …) become same-named pipeline methods that build their part of the graph.

#### 4.3.3 Decide what to drop

Port the core inference path and drop the Python surface the C++ runtime cannot express: the `DiffusionPipeline` base class and module registration, LoRA and other loaders, callbacks, progress bars, interrupts, compile/XLA hooks, `attention_kwargs`, and `output_type`/`return_dict` variants. Options the ported model cannot activate (e.g. guidance for a distilled model) may stay in the options struct, marked unused. Keep input validation: C++ throws where Python raises, and may be stricter where Python only warns — but preserve Python's rounding behavior for valid inputs. Graphs produce tensors only: pixel conversion, image post-processing, and output dataclasses happen after execution, outside the graph.

#### 4.3.4 Test it

1. Test the pipeline's public methods first (one test each: prompt encoding, image encoding, one denoising step, decoding, the latent pack/unpack helpers), exactly like the module tests.
2. Then add the end-to-end `test_call` with a config in the real model's shape class.

## 5. Check the single-device suite passes

With the whole port in place, run the full suite on a single CPU device (the default environment, `N_DEVICES=1`):

```bash
ctest --test-dir build -j8 --output-on-failure
```

Every test must be green before moving on — each one runs the C++ CLI and the pinned Python reference with identical inputs and compares the outputs. Fix failures at the unit level (re-run the single test with `-R "<name>"`): never proceed to sharding on a red single-device suite.

## 6. Run the sharded multi-device path

Run the same suite through the sharding runtime on two CPU devices:

```bash
N_DEVICES=2 ctest --test-dir build -j8 --output-on-failure
```

What to expect:

- Every sharded run prints the allocation plan to stderr (the format is described in [step 8](#check-the-sharding-plan-is-optimal)).
- An infeasible plan makes the run throw `run(): the allocation plan is infeasible: <reason>` plus a trace dump, and the test fails.

If the suite is green, go to [step 8](#8-optimizations): check the sharding plan is optimal, then apply the graph optimizations. If it fails with an infeasible plan, go to [step 7](#7-plan-the-sharded-path-if-the-plan-is-infeasible).

## 7. Plan the sharded path, if the plan is infeasible

Read the infeasibility reason the planner printed (it names the op or tensor that cannot be planned, followed by a trace dump) and fix the model against the meta backend's planning rules — usually with a module patch:

1. **Locate the offending computation.** The dump lists every traced tensor with its inputs and the candidate states the planner tried — find the named op and walk its input chain back to the module whose `forward` produces it.
2. **Match it against the [planning rules](#the-meta-backends-planning-rules) below.** A rule tells you *what state the tensor must be in*; the module's structure tells you *where to move the computation* so it is produced in that state. The same rule looks different in different models, so there is no fixed substitution — the restructuring is a per-module decision.
3. **Apply the restructuring as a [module patch](#module-patches)** — a change that is active only when the graph is traced through a sharding runtime, leaving the 1:1 reference form (step 4) untouched.
4. **Re-run** `N_DEVICES=2 ctest --test-dir build -j8 --output-on-failure` and repeat until the plan is feasible and the suite is green, then move on to [step 8](#8-optimizations).

### The meta backend's planning rules implemented by ShardingRuntime

The planner tries only the split states the meta backend accepts; when none survives for a tensor, the graph as drawn is infeasible. These are the common reasons for infeasible plan:

- **A view of a sharded tensor inherits no shard** unless it covers the sharded axis in full, starting from its beginning — a windowed slice of a sharded output is a fresh tensor, so the state it needs must be produced directly, not carved out of the sharded parent.
- **Elementwise ops keep one axis.** A sharded output requires both real operands sharded along the *same* axis; a size-1 broadcast operand must stay replicated. In particular, a product of two column-parallel (`S(0)`) tensors whose halves live on different devices is cross-device and rejected.
- **Concat along a sharded axis is forbidden.** For a projection over concatenated inputs, use the linearity of the matmul instead: `W @ [a; b] = W_a @ a + W_b @ b`.
- **One storage state per tensor.** The meta backend derives exactly one split state per tensor, so a plan that must produce the same tensor in two states is infeasible; some algebraic rewrites silently force this — `rsqrt` is `pow(x, -0.5)`, not `1.0f / sqrt(x)`, because the scalar-broadcast division would lift the scalar to a replicated tensor, and `R / S(a)` cannot run on the meta backend.
- **`flash_attn` shards along the heads axis** — the head count must be divisible by the device count, and its q/k/v must arrive in that sharded state.

### Module patches

Any restructuring the rules force is applied as a **module patch**: a mode-specific variant of one module, active only when the graph is traced through a sharding runtime, never unconditionally. A module patch is a *sharding change* — it changes the module's structure (which children are registered and how `forward` combines them) for the sharded graph; the reference form stays 1:1 with Python (step 4). The patch's children that take their bytes from the reference's fused tensors load them through **split configurations** on their `Parameter`s — a load-time feature of the generic loaders (below), not part of the module structure.

**Mode selection.** `Scope::runtime().use_sharding()` is true only when the active scope is traced through a `ShardingRuntime` (the meta backend). The constructor records it — `sharded_ = Scope::active() && Scope::runtime().use_sharding()` (before any scope exists the query reports not sharded) — and builds the mode-appropriate children; `forward` re-checks the same query and throws a clear error if the module was built for the other mode.

**Reconstruction.** Sometimes model graph needs reconstruction to allow sharded path. Models like Flux2 fuse weight parameters. The patch's restructured children can take their weights from the reference's *fused* tensors — the patch's separate `q` / `k` / `v` `Linear`s are slices of the reference's single `to_qkv_mlp_proj.weight`. A **split configuration** on a `Parameter` tells the loaders to take the parameter's bytes from that fused tensor instead of from the tensor at the parameter's own path — a load-time feature of the generic loaders; the module structure does not change.

The restructured math is identical to the reference — so a patch changes where the computation lives, never what it computes.

### Example: Flux2's reconstruction

The Flux2 transformer fuses several projections into single `Linear`s (a single-device memory optimization of the Python reference), and each fusion breaks a different rule above. Each fusion is patched in the module's constructor by registering the restructured `Linear`s whose weight/bias `Parameter`s carry the split configurations:

| Python reference child | Rule it breaks | Patch: restructured children |
|---|---|---|
| `attn.to_qkv_mlp_proj` — one fused `Linear` for q/k/v + the MLP's `gate \| up` input | **view**: the q/k/v chunks of the fused output inherit no shard, so the heads-sharded q/k/v that `flash_attn` requires cannot be read out of it; **elementwise**: the SwiGLU `gate * up` over the fused `gate \| up` output would be a cross-device product | `q` / `k` / `v` and `mlp_in_gate` / `mlp_in_up` `Linear`s, column-parallel (weight `S(1)` → output `S(0)`) so each q/k/v is the direct output of its own projection and the SwiGLU product stays `S(0)`; their weights are row slices of `to_qkv_mlp_proj.weight` (`split_rows`) |
| `attn.to_out` — one fused `Linear` over the `[attn; mlp]` concat | **concat** along a sharded axis is forbidden | `attn` / `mlp` row-parallel `Linear`s whose outputs are added (`W @ [a; b] = W_a @ a + W_b @ b`); their weights are column slices of `to_out.weight` (`split_cols`), the shared bias is the full `to_out.bias` on the `attn` side |
| `ff.linear_in` — one fused `Linear` for `gate \| up` | **elementwise** (as above) | `gate` / `up` `Linear`s; their weights are row slices of `linear_in.weight`, their biases column slices of `linear_in.bias` |

## 8. Optimize the port

The port is now working: the suite is green on one device (step 5) and on two under a feasible sharding plan (steps 6–7). Now optimize it — the order is deliberate: **get the port up and running first, optimize later**. Optimizations come after the sharding patches: never restructure the 1:1 port or the sharding plan up front for an optimization. Two tracks:

- **The sharding plan** — check the printed plan is optimal and restructure while it is not ([below](#check-the-sharding-plan-is-optimal)).
- **The graph itself** — replace part of the computation with an equivalent that runs more effectively on the C++ runtime, keeping the module structure 1:1 with Python; in this project that runs through [load-time parameter permutation](#load-time-parameter-permutation) (e.g. the MROPE head layout for Flux2 attention).

After every optimization, re-run the full suites (`N_DEVICES=1` and `N_DEVICES=2`) and compare the numbers — an optimization is only a win if they improve and both suites stay green.

### Check the sharding plan is optimal

A feasible plan is not automatically a good one. Every sharded run prints the plan to stderr — inspect a passing run with `VERBOSE=true N_DEVICES=2 ctest --test-dir build -V -R "<name>"`, or run the test's CLI binary directly:

```
=== plan (total cost 1234) ===
  [id] op or tensor name: <produced> --<bridge>--> <required>
  ...
meta device callback table (ggml_backend_meta_split_state per static tensor):
  <name>  axis 1    ne=[..., ...]
Total traced tensor memory (sum, not peak): X (sharded) + Y (replicated) = Z
```

Each line is one traced tensor in execution order. `R` = replicated on every device, `S(a)` = sharded along axis `a`, `P` = partial (one slice per device); a `P --AllReduce--> R` bridge is the collective that sums the partials. The callback table holds the per-device split of every static (weight) tensor — `MIRRORED` means the weight is duplicated on every device.

The planner's DP prices a candidate by the sum of its inputs' preference ranks (`S` < `P` < `R`), so **a fully sharded path — every input in some `S(a)` — always wins whenever it is feasible**. Check the printed plan against that, and restructure (usually with another [module patch](#module-patches)) while any of these hold:

- **A large tensor is produced `R` or `P` although `S(a)` is possible** — something in the graph forces the unsharded state (a view, a forbidden concat, a cross-axis product); find it from the plan's execution order and restructure.
- **More AllReduce bridges than necessary** — the canonical minimum is one per row-parallel block. A tensor reduced to `R` and then consumed replicated by several readers, or reduced more than once, is a restructure candidate.
- **A large weight is `MIRRORED` in the callback table** — that duplicates the weight on every device; it should be sharded along an axis the meta backend allows.
- **Uneven per-device splits** — the `ne=[...]` vectors should be roughly even (the default split is even; `TENSOR_SPLITS` overrides it); a lopsided split is a load imbalance.

After each restructure, re-run the same test and compare `total cost`, the bridge count, and the replicated bytes — a restructure is only a win if the numbers improve and the `N_DEVICES=2` suite stays green. Repeat until the plan is fully sharded where the rules allow, the bridges are minimal, and the weights are sharded.

### Load-time parameter permutation

A graph optimization may need the parameter's values in a layout the reference does not use. The mechanism: the `Parameter` carries a **permutation configuration** — a load-time declaration the generic loaders apply once when they bind the bytes. The module structure (the children, the names, the `forward`) is untouched; only the loaded values differ. That is what makes it the vehicle for graph optimizations: **optimized graph execution while the Python 1:1 reference structure is preserved as long as possible**. No dedicated parameter module, no per-model visitor overload, no layout work in `forward`.

**Permutation — e.g. the MROPE optimization.** `permute_rows(perm)` / `permute_elements(perm)` (see `Parameter::Permutation`) declare that the loaded values are a permutation of the checkpoint's values, applied once at load time. The Flux2 q/k projections and QK norms are loaded in the ggml MROPE (NEOX) head layout, so attention runs the whole head dimension through one `GGML_ROPE_TYPE_MROPE` op (see `Flux2PosEmbed`) instead of the reference's per-axis rotations. It is applied after the port works (step 8), and is declared on both forms of the module — reference and sharded — because both run the MROPE op.

**Loader plumbing.** Generic — one code path in two places, no per-model overloads. The loaders reorder the loaded bytes: rows as whole rows (any storage type), elements within each row (F32/F16/BF16 only):

1. In the GGUF loader, `GGUFLoaderVisitor::visit(Parameter&)` checks `parameter.permutation()` and reorders the parameter's freshly loaded bytes once at load time.
2. The test CLIs' shared `TestCLI::CreateParametersVisitor` applies the same permutation to the values it binds — parsed F32 values, or raw quantized bytes when the quantization spec resolves a non-F32 type — so the tests still pass the reference (unpermuted) weights under their Python names.

**Extending the mechanism.** When a new optimization needs a parameter in a layout the permutation cannot express — a transposed block, a non-contiguous gather, a reshaped slice — do not special-case the model; extend the mechanism instead. Add the new configuration struct and its setter to `Parameter`, and extend the two generic loaders to apply it: `GGUFLoaderVisitor::visit(Parameter&)` (the raw bytes from the file, including the quantized types) and `TestCLI::CreateParametersVisitor` (the parsed F32 values and the raw quantized bytes). Not a dedicated parameter subclass and not a per-model `visit` overload — that is exactly what the mechanism replaces. Keep the loaders generic, keep the checkpoint holding the reference tensors, and keep the tests passing the reference values under their Python names — the layout stays a load-time declaration on the `Parameter`, so the module tree and the `forward`'s 1:1 form do not change.

## 9. Analyze the quantization

The goal: the most compressed model whose output still matches the Python reference within the pipeline test's end-to-end tolerance.

There is no reusable tool — the measurement script is as model-specific as the port itself: which signals to capture, which tensor groups to test, and which specs to compare are properties of the model. Write the script yourself: a standalone file under `test/` (it imports the `utils` package, so insert the `test/` directory into `sys.path`), run with `uv run python <script>` from `test/`. The methodology below is model-independent, and every building block it needs already exists in `test/utils/__init__.py`.

### Measure the quantization error in the Python reference, not the C++ port

The C++ port is already verified 1:1 against the Python reference (steps 4–5), so measure the quantization error where the expected values are exactly known: in the Python reference. For a candidate spec:

1. Resolve each parameter's quantization type with `QuantSpec` — the same grammar as the `--type` option of `utils/convert-model` (a bare type name, a per-tensor JSON map, or a per-component object with a `*` default).
2. Round-trip every quantized parameter through `quantize_to_bytes(tensor, qtype)` — the same `gguf.quantize` call `utils/convert-model` uses to write the GGUF bytes — and `dequantize_to_float32(raw, qtype, shape)` — the float32 values ggml computes from those bytes.
3. Load the dequantized values into the Python reference and run it.

The measured error is then pure quantization error, and it is exactly what the shipped GGUF produces: the end-to-end test does the same round-trip ([step 10](#10-write-the-quantization-config)) — the C++ side receives the raw quantized bytes, the Python reference computes with the dequantized values, both sides see identical numbers.

### Build the same tiny pipeline as the end-to-end test

Take the end-to-end test configuration — a model in the real model's shape class with the structurally relevant features (the RoPE axis layout, GQA, the double/single-stream block layout, the multi-block VAE) at a small scale — and the same fixed inputs: one prompt, a few denoising steps, a fixed-seed `torch.Generator`, inputs passed explicitly. Small enough to run many specs, faithful enough that the measured errors represent the real model.

### Capture the reference signals

Run the pipeline once with the original float32 weights and record the signals every spec is scored against:

- **One intermediate output per pipeline component**, each computed under identical inputs so the component's error is isolated from the others' — e.g. the text encoder's prompt embeddings (`encode_prompt` on the same tokens) and the transformer's first denoising-step noise prediction. Capture intermediate outputs with a monkey-patched spy on the component's `forward`: record its first call (output and arguments) during the pipeline run, then replay the recorded call on the current weights. Replaying is what keeps the inputs identical — feeding the quantized encoder's embeddings into the transformer would otherwise mix the two components' errors.
- **The final output** — max / mean absolute difference, the number compared against the pipeline test's tolerance.

### Iterate over candidate specs

Express every candidate in the spec grammar above, so the winning spec is literally the JSON config written in [step 10](#10-write-the-quantization-config). For each spec: restore the original float32 state (clone it once up front — `state_dict()` shares storage with the live parameters), apply the round-trip to every parameter (buffers are never quantized — the C++ side computes them internally), recompute the signals, and report against the float32 reference: relative L2 + max abs per intermediate signal, max / mean pixel difference for the image, and the GGUF storage (MiB and % of float32 — plain dtypes are elements × bytes, block types through `gguf.quant_shape_to_byte_shape`).

Structure the spec set as:

1. **A baseline** — e.g. `Q8_0` everywhere except the attention norm weights (or the current checked-in config, if one exists).
2. **One spec per tensor group** — the baseline plus one group promoted to `BF16`/`F32`; the groups are the model's natural tensor families — the block modulation (shift/scale/gate), the input embedders and timestep embeddings, the final output projection, the attention projections, the feed-forwards, the single-stream blocks, the text encoder's embedding table / attention / MLPs, the VAE.
3. **A worst case** — everything `Q8_0`, no exceptions; it bounds the damage (and should come out the worst row — if it doesn't, the script is broken).
4. **Composite candidates** — the promoted groups combined, for the final config.

Promote a group to `BF16`/`F32` only when the measured error says it is sensitive. Expectations the numbers are supposed to confirm: the VAE stays float (it decodes pixels), norm weights (q/k norms, layernorms) stay `F32`, the big GEMM weights take `Q8_0`; embeddings, modulation, and input/output projections are usually the sensitive ones. The table decides what stays float, not taste.

## 10. Write the quantization config

1. Write the winning spec from step 9 into `utils/convert-model/` (JSON: one entry per component, each a single type name or a per-tensor pattern map — see `flux2-klein-9b-q8.json` for example).
2. Convert the Hugging Face repo: `uv run python src/convert_hf_safetensors_to_gguf.py <org/model> --type @<config>.json` (see the [README](README.md#getting-a-model)).

When validating the spec end-to-end in the test suite, feed the C++ side the raw quantized bytes via `--quant` (through `TestCase.quant_params`) and run the Python reference with the dequantized values, so both sides compute with exactly the same numbers.

## Done

A port is **complete** when all of the following hold:

1. **The single-device CPU path works** — the full test suite passes with the default `N_DEVICES=1` (steps 4–5).
2. **The multi-device path works** — the suite passes with `N_DEVICES=2` under a feasible, near-optimal sharding plan (steps 6–8).
3. **A quantization config exists** for the model in `utils/convert-model/` (steps 9–10).
4. **All tests pass** — every unit numerically verified against the pinned Python reference, component by component and end to end.

A pipeline meeting all four is marked **Ported** [in the README](README.md#supported-pipelines).

## Reference

### Runtime mapping

| Python (diffusers) | C++ (this project) |
|---|---|
| `pipe(...)` runs eagerly, returns an output dataclass | `pipeline(contexts, options)` returns a `Computation<Tensor>`; it executes later, on CPU, GPU, or sharded |
| `module(...)` eager forward | `module.forward(scope, ...)`: builds into the graph; the `Scope` allocates and frees compute tensors |
| `from_pretrained()` loads safetensors from the HF hub | `from_pretrained()` loads per-component `model.gguf` files via the `GGUFLoaderVisitor`; `Parameter`s are declared shapes filled at load time (applying any load-time parameter configuration they declare) |
| `torch.Generator` / `randn_tensor` noise | `std::mt19937` via `computation.state(...)` — a different RNG stream; pass initial latents for deterministic runs |
| `.to(device)`, `torch_dtype`, device workarounds | The device is chosen at runtime by the execution engine; no device or dtype bookkeeping inside modules |
| `PIL.Image` | `Image` (stb) |

### Tensor operators

`src/ggml/Tensor.{hpp,cpp}` is a thin layer over ggml. Shapes are in PyTorch order (first index = outermost / slowest dimension). `Slice` mirrors Python slicing exactly: `:` → `Slice::all()`, `i` → `Slice::index(i)`, `start:stop:step` → `Slice::range(start, stop, step)`, `None` → `Slice::none()`, `...` → `Slice::ellipsis()`.

| Python (PyTorch) | C++ |
|---|---|
| `a + b`, `a - b`, `a * b`, `a / b`, `-a` | `a + b`, `a - b`, `a * b`, `a / b`, `-a` |
| `a + 2.0`, `2.0 / a` | `a + 2.0f`, `2.0f / a` (scalars on either side) |
| `a[i]` | `a[i]` |
| `a[:, 1:3]`, `a[None, ...]` | `a[{Slice::all(), Slice::range(1, 3)}]`, `a[{Slice::none(), Slice::ellipsis()}]` |
| `a.reshape(-1, 4)` | `a.reshape({-1, 4})` |
| `a.permute(0, 2, 1)`, `a.squeeze(0)`, `a.unsqueeze(1)` | same names, same arguments |
| `a.narrow(1, 0, n)`, `a.chunk(2, dim=1)`, `a.split(4, dim=1)`, `a.split_with_sizes(...)` | same names |
| `a.expand(...)`, `a.repeat(...)`, `a.contiguous()` | same names |
| `torch.zeros(s)`, `torch.ones(s)`, `torch.full(s, v)`, `torch.arange(...)` | `Tensor::zeros(s)`, `Tensor::ones(s)`, `Tensor::full<T>(s, v)`, `Tensor::arange(...)` |
| `torch.cat(list, dim)`, `torch.stack(list, dim)` | `Tensor::cat(list, dim)`, `Tensor::stack(list, dim)` |
| `torch.abs/sqrt/exp/log/sin/cos`, `torch.pow` | `abs(a)`, `sqrt(a)`, `exp(a)`, `log(a)`, `sin(a)`, `cos(a)`, `pow(a, b)`, `rsqrt(a)` |
| `a.clamp(min, max)`, `a.sum(dim, keepdim)`, `a.mean(dim, keepdim)` | same |
