#include "nn/ParameterDtypes.hpp"

ParameterDtypes::ParameterDtypes(ggml_type default_dtype)
    : default_(default_dtype)
{
}

void ParameterDtypes::set_default(ggml_type dtype) {
    default_ = dtype;
}

ggml_type ParameterDtypes::default_dtype() const {
    return default_;
}

void ParameterDtypes::add(const std::string& pattern, ggml_type dtype) {
    patterns_.emplace_back(pattern, dtype);
}

bool ParameterDtypes::empty() const {
    return default_ == GGML_TYPE_F32 && patterns_.empty();
}

ggml_type ParameterDtypes::resolve(const std::string& path) const {
    size_t best = patterns_.size();

    for (size_t i = 0; i < patterns_.size(); ++i) {
        const auto& [pattern, dtype] = patterns_[i];

        if (pattern.empty())
            continue;

        if (path.find(pattern) == std::string::npos)
            continue;

        // Longest pattern wins; a tie keeps the earlier entry.
        if (best == patterns_.size() || pattern.size() > patterns_[best].first.size())
            best = i;
    }

    return best == patterns_.size() ? default_ : patterns_[best].second;
}

namespace {

// A parameter rebuilt with `dtype`, carrying over the split /
// permutation configuration of the original (the loaders apply them
// the same way regardless of the declared dtype).
std::shared_ptr<Parameter> retype(const Parameter& parameter, ggml_type dtype) {
    auto retyped = std::make_shared<Parameter>(parameter.shape(), dtype);

    if (auto split = parameter.split()) {
        if (split->axis == Parameter::Split::Axis::Rows)
            retyped->split_rows(split->fused, split->start, split->end);
        else
            retyped->split_cols(split->fused, split->start, split->end);
    }

    if (auto permutation = parameter.permutation()) {
        if (permutation->axis == Parameter::Permutation::Axis::Rows)
            retyped->permute_rows(permutation->perm);
        else
            retyped->permute_elements(permutation->perm);
    }

    return retyped;
}

void apply_dtypes(Module& module, const ParameterDtypes& dtypes, std::vector<std::string> path) {
    ModulePath dotted;

    for (auto& [name, child] : module.children()) {
        path.push_back(name);

        if (auto* parameter = dynamic_cast<Parameter*>(child.get())) {
            auto dtype = dtypes.resolve(dotted(path));

            if (dtype != parameter->dtype())
                child = retype(*parameter, dtype);
        } else {
            apply_dtypes(*child, dtypes, path);
        }

        path.pop_back();
    }
}

}

void apply_parameter_dtypes(Module& module, const ParameterDtypes& dtypes) {
    if (dtypes.empty())
        return;

    apply_dtypes(module, dtypes, {});
}
