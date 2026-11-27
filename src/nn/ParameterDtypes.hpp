#pragma once

#include "nn/Module.hpp"
#include "nn/Parameter.hpp"
#include "nn/ModulePath.hpp"
#include "ggml/Tensor.hpp"
#include <string>
#include <utility>
#include <vector>

// Per-parameter dtypes of a mixed-precision module tree (e.g. the
// MiniMax-H3 checkpoint layout, expressed in the reference as
// `_keep_in_fp32_modules`): a default dtype plus a list of
// (pattern, dtype) pairs. `resolve` answers the dtype of the parameter
// at a given full dotted path: the longest matching pattern (substring
// match, as the reference matches its entries against the parameter
// names; ties in the order they appear) wins, the default when nothing
// matches.
class ParameterDtypes {
public:
    ParameterDtypes() = default;
    explicit ParameterDtypes(ggml_type default_dtype);

    void set_default(ggml_type dtype);
    ggml_type default_dtype() const;

    void add(const std::string& pattern, ggml_type dtype);

    bool empty() const;

    ggml_type resolve(const std::string& path) const;

private:
    ggml_type default_ = GGML_TYPE_F32;
    std::vector<std::pair<std::string, ggml_type>> patterns_;
};

// Rebuilds the parameters of the module tree (paths relative to
// `module`) with the dtypes `dtypes` resolves, keeping the shape and
// the split / permutation configuration. Parameters whose declared
// dtype already matches are left untouched; a tree is walked only when
// the spec is non-empty.
void apply_parameter_dtypes(Module& module, const ParameterDtypes& dtypes);
