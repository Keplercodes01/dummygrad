#pragma once
// Looking inside models: a parameter summary, caching activations by module name, and patching or
// ablating a module's output. Built on Module hooks (module.h).
//
//   std::cout << summary(model);                                  // per-module parameter counts
//
//   ActivationCache cache(model, {"blocks.0", "blocks.5.attn"});  // names containing these
//   model.forward(ids);
//   auto a = cache["blocks.5.attn"];                              // that module's output, detached
//
//   auto h = patch_output(model, "blocks.3.ffn", [&](const TensorPtr& out) { return mul_scalar(out, 0.0f); });
//   ...  // every forward now runs with block 3's feed-forward ablated
//   h.remove();

#include "functional.h"
#include "module.h"

#include <set>

#include <cstdio>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <typeinfo>
#include <vector>
#if defined(__GNUG__)
#include <cxxabi.h>
#include <cstdlib>
#endif

namespace inspect_detail {
inline std::string type_name(const Module& m) {
    const char* raw = typeid(m).name();
#if defined(__GNUG__)
    int status = 0;
    char* demangled = abi::__cxa_demangle(raw, nullptr, nullptr, &status);
    std::string out = status == 0 && demangled ? demangled : raw;
    std::free(demangled);
    return out;
#else
    return raw;
#endif
}
inline std::string count_string(int64_t n) {
    std::string s = std::to_string(n), out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (i > 0 && (s.size() - i) % 3 == 0) out.push_back(',');
        out.push_back(s[i]);
    }
    return out;
}
}  // namespace inspect_detail

// A table of every module (to max_depth levels; -1 for all) with its type and the parameters it holds
// itself and below it, then the totals: parameters, trainable ones, buffers, and their memory
inline std::string summary(Module& model, int max_depth = 2) {
    std::ostringstream os;
    char line[512];
    std::snprintf(line, sizeof(line), "%-48s %-28s %16s\n", "module", "type", "parameters");
    os << line << std::string(94, '-') << "\n";
    auto modules = model.named_modules();
    std::set<std::string> names;
    for (auto& [name, m] : modules) names.insert(name);
    for (auto& [name, m] : modules) {
        // Depth counts the ancestors that are modules, and the name shown is the path below the nearest one:
        // children registered as "blocks.0" (with no "blocks" module) show as "blocks.0" at depth 1
        int depth = name.empty() ? 0 : 1;
        size_t parent_end = 0;
        for (size_t dot = name.find('.'); dot != std::string::npos; dot = name.find('.', dot + 1)) {
            if (names.count(name.substr(0, dot))) {
                ++depth;
                parent_end = dot + 1;
            }
        }
        if (max_depth >= 0 && depth > max_depth) continue;
        int64_t n = m->num_parameters();
        std::string shown = name.empty() ? "(model)" : std::string((size_t)(2 * (depth - 1)), ' ') + name.substr(parent_end);
        std::string type = inspect_detail::type_name(*m);
        if (type.size() > 28) type = type.substr(0, 25) + "...";
        std::snprintf(line, sizeof(line), "%-48s %-28s %16s\n", shown.substr(0, 48).c_str(), type.c_str(), inspect_detail::count_string(n).c_str());
        os << line;
    }
    int64_t total = 0, trainable = 0, buffers = 0, bytes = 0;
    for (auto& [name, t] : model.named_parameters()) {
        total += t->size();
        if (t->requires_grad) trainable += t->size();
        bytes += t->size() * (int64_t)dtype_size(t->dtype);
    }
    for (auto& [name, t] : model.named_buffers()) {
        buffers += t->size();
        bytes += t->size() * (int64_t)dtype_size(t->dtype);
    }
    os << std::string(94, '-') << "\n";
    os << "parameters: " << inspect_detail::count_string(total) << "  trainable: " << inspect_detail::count_string(trainable)
       << "  buffers: " << inspect_detail::count_string(buffers) << "  memory: " << (double)bytes / (1024.0 * 1024.0) << " MB\n";
    return os.str();
}

// Outputs of the modules whose names contain one of the patterns (every module when empty), stored on
// each forward. Hooks are removed when the cache goes away.
class ActivationCache {
public:
    ActivationCache(Module& model, const std::vector<std::string>& patterns = {}, bool detach = true) {
        for (auto& [name, m] : model.named_modules()) {
            if (name.empty()) continue;
            bool wanted = patterns.empty();
            for (const auto& p : patterns) wanted = wanted || name.find(p) != std::string::npos;
            if (!wanted) continue;
            std::string key = name;
            handles_.push_back(m->register_forward_hook([this, key, detach](Module&, const std::shared_ptr<Tensor>&, const std::shared_ptr<Tensor>& out) {
                if (out) values_[key] = detach ? out->detach() : out;
                return std::shared_ptr<Tensor>();
            }));
        }
    }
    ~ActivationCache() { remove(); }
    ActivationCache(const ActivationCache&) = delete;
    ActivationCache& operator=(const ActivationCache&) = delete;

    std::shared_ptr<Tensor> operator[](const std::string& name) const {
        auto it = values_.find(name);
        if (it == values_.end()) throw std::out_of_range("ActivationCache: nothing recorded for '" + name + "'");
        return it->second;
    }
    bool contains(const std::string& name) const { return values_.count(name) > 0; }
    const std::map<std::string, std::shared_ptr<Tensor>>& all() const { return values_; }
    void clear() { values_.clear(); }
    void remove() {
        for (auto& h : handles_) h.remove();
        handles_.clear();
    }

private:
    std::vector<HookHandle> handles_;
    std::map<std::string, std::shared_ptr<Tensor>> values_;
};

// Replaces the output of the module at path by fn(output) on every forward until the handle is removed
inline HookHandle patch_output(Module& model, const std::string& path, std::function<std::shared_ptr<Tensor>(const std::shared_ptr<Tensor>&)> fn) {
    return model.get_submodule(path).register_forward_hook(
        [fn](Module&, const std::shared_ptr<Tensor>&, const std::shared_ptr<Tensor>& out) { return fn(out); });
}
// Zero ablation, and mean ablation (each output replaced by its mean over dims, e.g. {0, 1} for batch and time)
inline HookHandle zero_ablate(Module& model, const std::string& path) {
    return patch_output(model, path, [](const std::shared_ptr<Tensor>& out) { return mul_scalar(out, 0.0f); });
}
inline HookHandle mean_ablate(Module& model, const std::string& path, std::vector<int> dims = {0}) {
    return patch_output(model, path, [dims](const std::shared_ptr<Tensor>& out) {
        std::shared_ptr<Tensor> m;
        {
            NoGradGuard no_grad;
            m = mean(out, dims, true);
        }
        return add(mul_scalar(out, 0.0f), m);
    });
}
// Replaces the output with a stored activation (from an ActivationCache of another input): activation
// patching for causal tracing
inline HookHandle patch_with(Module& model, const std::string& path, std::shared_ptr<Tensor> value) {
    return patch_output(model, path, [value](const std::shared_ptr<Tensor>& out) {
        if (value->shape != out->shape) throw std::invalid_argument("patch_with: the stored activation has another shape");
        return value;
    });
}
