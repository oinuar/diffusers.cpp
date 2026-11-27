#pragma once

#include "ggml/Tensor.hpp"
#include "ggml/Scope.hpp"
#include "ggml/Runtime.hpp"

// PyTorch `.to(dtype)` semantics for the MiniMax-H3 mixed-precision
// modules: cast only when the dtype actually differs, the way the
// reference casts are no-ops when the stream already is (e.g. the
// fp32-pinned norms of an fp32 stream).
inline Tensor to_dtype(Scope scope, Tensor x, ggml_type type) {
    if (x.dtype() == type)
        return x;

    return Tensor(scope.runtime().cast(*x, type), x.shape());
}
