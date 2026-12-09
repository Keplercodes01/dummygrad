#pragma once
// Module: base class for layers and models.
//
// A module lists its parameters, buffers and child modules in visit(); everything else —
// parameters(), named_parameters(), to(), train()/eval(), saving and loading — is derived
// from that one declaration.
//
//   struct MyBlock : Module {
//       Linear proj{64, 64};
//       RMSNorm norm{64};
//       void visit(ModuleVisitor& v) override {
//           v.module("proj", proj);
//           v.module("norm", norm);
//       }
//       TensorPtr forward(const TensorPtr& x) { return proj.forward(norm.forward(x)); }
//   };
//
// visit() is called on demand rather than recording pointers at construction, so modules stay
// safe to move (models are returned by value, e.g. from MultiGPURunner factories). Copying is
// disabled: tensors and submodules are held by shared_ptr, so a copy would share its parameters
// with the original, and moving one to another device would move parts of the other.

#include "tensor.h"
#include "ops.h"
#include "serialization.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

class Module;

struct ModuleVisitor {
    virtual ~ModuleVisitor() = default;
    // A trainable tensor. Passed by reference so to() can replace it with a moved copy.
    virtual void parameter(const std::string& name, std::shared_ptr<Tensor>& t) = 0;
    // A non-trainable tensor that moves with the module. Persistent buffers are saved in
    // checkpoints; non-persistent ones (e.g. recomputable RoPE tables) are not.
    virtual void buffer(const std::string& name, std::shared_ptr<Tensor>& t, bool persistent = true) = 0;
    virtual void module(const std::string& name, Module& m) = 0;
};

using NamedTensors = std::vector<std::pair<std::string, std::shared_ptr<Tensor>>>;

// Hooks, for looking inside a model (interpretability, debugging) without changing its code:
//
//   std::shared_ptr<Tensor> seen;
//   auto h = model.get_submodule("blocks.3.attn").register_forward_hook(
//       [&](Module&, const TensorPtr& in, const TensorPtr& out) { seen = out->detach(); return nullptr; });
//   model.forward(ids);   // seen holds block 3's attention output
//   h.remove();
//
// A forward hook sees the module's (first) input and its output after each forward and may return a
// replacement output (activation patching, ablation); null keeps it. A grad hook sees the gradient of the
// output during backward and may likewise replace it. Hooks fire from the built-in modules' forward
// (Linear, norms, Embedding, attention, feed-forward and transformer blocks) and from every Layer called
// through operator() or a Sequential. A custom module fires them by returning run_hooks(input, output).
using ForwardHook = std::function<std::shared_ptr<Tensor>(Module&, const std::shared_ptr<Tensor>& input, const std::shared_ptr<Tensor>& output)>;
using GradHook = std::function<std::shared_ptr<Tensor>(Module&, const std::shared_ptr<Tensor>& grad_output)>;

namespace module_detail {
struct HookTable {
    int next_id = 0;
    std::vector<std::pair<int, ForwardHook>> forward;
    std::vector<std::pair<int, GradHook>> grad;
};
}  // namespace module_detail

// Returned by register_*_hook; remove() detaches the hook (safe to call twice, or after the module is gone)
class HookHandle {
public:
    HookHandle() = default;
    HookHandle(std::weak_ptr<module_detail::HookTable> table, int id) : table_(std::move(table)), id_(id) {}
    void remove() {
        auto t = table_.lock();
        if (!t) return;
        auto drop = [this](auto& list) {
            list.erase(std::remove_if(list.begin(), list.end(), [this](const auto& e) { return e.first == id_; }), list.end());
        };
        drop(t->forward);
        drop(t->grad);
        table_.reset();
    }

private:
    std::weak_ptr<module_detail::HookTable> table_;
    int id_ = -1;
};

class Module {
public:
    Module() = default;
    virtual ~Module() = default;
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
    Module(Module&&) = default;
    Module& operator=(Module&&) = default;

    // Declare parameters, buffers and child modules. Names compose into dotted paths
    // ("blocks.0.attn.W_q.weight").
    virtual void visit(ModuleVisitor& v) = 0;

    // All parameters, recursively, in declaration order. A tensor reachable under several
    // names (tied weights) is listed once.
    std::vector<std::shared_ptr<Tensor>> parameters() {
        std::vector<std::shared_ptr<Tensor>> out;
        for (auto& [name, t] : named_parameters()) out.push_back(t);
        return out;
    }

    NamedTensors named_parameters() {
        NamedTensors out;
        std::unordered_set<Tensor*> seen;
        walk([&](const std::string& name, std::shared_ptr<Tensor>& t, Kind kind) {
            if (kind == Kind::Parameter && t && seen.insert(t.get()).second) out.emplace_back(name, t);
        });
        return out;
    }

    NamedTensors named_buffers() {
        NamedTensors out;
        walk([&](const std::string& name, std::shared_ptr<Tensor>& t, Kind kind) {
            if (kind != Kind::Parameter && t) out.emplace_back(name, t);
        });
        return out;
    }

    // Everything a checkpoint holds: parameters and persistent buffers.
    NamedTensors state_dict() {
        NamedTensors out;
        std::unordered_set<Tensor*> seen;
        walk([&](const std::string& name, std::shared_ptr<Tensor>& t, Kind kind) {
            if (kind == Kind::Buffer) {
                if (t) out.emplace_back(name, t);
            } else if (kind == Kind::Parameter && t && seen.insert(t.get()).second) {
                out.emplace_back(name, t);
            }
        });
        return out;
    }

    int64_t num_parameters() {
        int64_t n = 0;
        for (auto& t : parameters()) n += t->size();
        return n;
    }

    // Move parameters and buffers to device, each keeping its dtype. requires_grad is preserved, so
    // frozen parameters stay frozen, and tied references keep pointing at one shared tensor.
    void to(Device device) { move_to(device, nullptr); }
    // Move and convert: floating-point tensors become dtype (Float32, Float16 or BFloat16); others
    // (Int8) keep theirs.
    void to(Device device, DType dtype) { move_to(device, &dtype); }
    void cuda() { to(Device::CUDA); }
    void cpu() { to(Device::CPU); }
    void mps() { to(Device::MPS); }

private:
    void move_to(Device device, const DType* dtype) {
        std::unordered_map<Tensor*, std::shared_ptr<Tensor>> moved;
        walk([&](const std::string&, std::shared_ptr<Tensor>& t, Kind) {
            if (!t) return;
            bool is_float = t->dtype == DType::Float32 || t->dtype == DType::Float16 || t->dtype == DType::BFloat16;
            DType target = (dtype && is_float) ? *dtype : t->dtype;
            if (t->device == device && t->dtype == target) return;
            auto it = moved.find(t.get());
            if (it == moved.end()) {
                auto copy = t->to(device, target);
                copy->requires_grad = t->requires_grad;
                it = moved.emplace(t.get(), copy).first;
            }
            t = it->second;
        });
    }

public:

    // Train/eval mode for this module and all children (for layers like dropout that differ).
    void train(bool mode = true) {
        training_ = mode;
        walk(nullptr, [mode](const std::string&, Module& m) { m.training_ = mode; });
    }
    void eval() { train(false); }
    bool is_training() const { return training_; }

    // Calls fn with every submodule and its name ("blocks.0.attn.W_q"), parents before children
    void for_each_module(const std::function<void(const std::string&, Module&)>& fn) { walk(nullptr, fn); }

    // Every submodule with its dotted name, parents before children; the module itself first, named ""
    std::vector<std::pair<std::string, Module*>> named_modules() {
        std::vector<std::pair<std::string, Module*>> out{{"", this}};
        walk(nullptr, [&](const std::string& name, Module& m) { out.emplace_back(name, &m); });
        return out;
    }
    // The direct children only
    std::vector<std::pair<std::string, Module*>> named_children() {
        std::vector<std::pair<std::string, Module*>> out;
        walk(nullptr, [&](const std::string& name, Module& m) {
            if (name.find('.') == std::string::npos) out.emplace_back(name, &m);
        });
        return out;
    }
    // The submodule at a dotted path ("blocks.3.attn"); "" is this module. Throws when there is none.
    Module& get_submodule(const std::string& path) {
        if (path.empty()) return *this;
        for (auto& [name, m] : named_modules()) {
            if (name == path) return *m;
        }
        throw std::out_of_range("get_submodule: no submodule named '" + path + "'");
    }
    // The parameter or buffer at a dotted path ("blocks.3.attn.W_q.weight")
    std::shared_ptr<Tensor> get_tensor(const std::string& path) {
        std::shared_ptr<Tensor> found;
        walk([&](const std::string& name, std::shared_ptr<Tensor>& t, Kind) {
            if (name == path) found = t;
        });
        if (!found) throw std::out_of_range("get_tensor: no parameter or buffer named '" + path + "'");
        return found;
    }
    // Calls fn on this module and every submodule (e.g. custom initialization)
    void apply(const std::function<void(Module&)>& fn) {
        for (auto& [name, m] : named_modules()) fn(*m);
    }

    HookHandle register_forward_hook(ForwardHook hook) {
        auto& t = hook_table();
        int id = t.next_id++;
        t.forward.emplace_back(id, std::move(hook));
        return HookHandle(hooks_, id);
    }
    HookHandle register_grad_hook(GradHook hook) {
        auto& t = hook_table();
        int id = t.next_id++;
        t.grad.emplace_back(id, std::move(hook));
        return HookHandle(hooks_, id);
    }
    // Removes every hook of this module and its submodules
    void remove_hooks() {
        for (auto& [name, m] : named_modules()) m->hooks_.reset();
    }
    bool has_hooks() const { return hooks_ && (!hooks_->forward.empty() || !hooks_->grad.empty()); }

    // Replaces parameters and buffers by name with the given tensors for as long as the returned guard
    // lives (see functional_call). Unknown names throw; shapes must match.
    class TensorSwap {
    public:
        TensorSwap(Module& m, const std::unordered_map<std::string, std::shared_ptr<Tensor>>& replacements) {
            size_t used = 0;
            m.walk([&](const std::string& name, std::shared_ptr<Tensor>& t, Kind) {
                auto it = replacements.find(name);
                if (it == replacements.end()) return;
                if (!it->second || it->second->shape != t->shape) throw std::invalid_argument("functional_call: '" + name + "' has the wrong shape");
                saved_.emplace_back(&t, t);
                t = it->second;
                ++used;
            });
            if (used < replacements.size()) {
                restore();
                throw std::invalid_argument("functional_call: some names match no parameter or buffer");
            }
        }
        ~TensorSwap() { restore(); }
        TensorSwap(const TensorSwap&) = delete;
        TensorSwap& operator=(const TensorSwap&) = delete;

    private:
        void restore() {
            for (auto it = saved_.rbegin(); it != saved_.rend(); ++it) *it->first = it->second;
            saved_.clear();
        }
        std::vector<std::pair<std::shared_ptr<Tensor>*, std::shared_ptr<Tensor>>> saved_;
    };

    // Freeze (false) or unfreeze (true) every parameter.
    void requires_grad_(bool requires_grad) {
        for (auto& t : parameters()) t->requires_grad = requires_grad;
    }

    void zero_grad() {
        for (auto& t : parameters()) t->grad = nullptr;
    }

    // Copy values from a checkpoint into the existing tensors, keeping their identity (optimizer
    // state stays attached). Shape mismatches always throw. With strict, missing or unexpected
    // names throw too; otherwise they are skipped and the rest is loaded.
    void load_state_dict(const std::unordered_map<std::string, std::shared_ptr<Tensor>>& state, bool strict = true) {
        auto own = state_dict();
        std::vector<std::string> missing, unexpected, mismatched;
        std::unordered_set<std::string> own_names;
        for (auto& [name, dst] : own) {
            own_names.insert(name);
            auto it = state.find(name);
            if (it == state.end() || !it->second) {
                missing.push_back(name);
            } else if (it->second->shape != dst->shape) {
                mismatched.push_back(name + " (checkpoint " + shape_str(it->second->shape) + ", model " + shape_str(dst->shape) + ")");
            }
        }
        for (auto& [name, t] : state) {
            if (!own_names.count(name)) unexpected.push_back(name);
        }

        std::string err;
        if (!mismatched.empty()) err += "shape mismatch: " + join(mismatched) + "\n";
        if (strict && !missing.empty()) err += "missing from checkpoint: " + join(missing) + "\n";
        if (strict && !unexpected.empty()) err += "unexpected in checkpoint: " + join(unexpected) + "\n";
        if (!err.empty()) throw std::runtime_error("load_state_dict failed (pass strict=false to load a subset):\n" + err);

        for (auto& [name, dst] : own) {
            auto it = state.find(name);
            if (it == state.end() || !it->second) continue;
            auto src = it->second->to(dst->device, dst->dtype);
            ops::make_contiguous(*dst, *src);  // copies into dst's existing storage
        }
    }

    void save_safetensors(const std::string& path) {
        std::unordered_map<std::string, std::shared_ptr<Tensor>> tensors;
        for (auto& [name, t] : state_dict()) tensors[name] = t;
        io::save_safetensors(path, tensors);
    }

    void load_safetensors(const std::string& path, bool strict = true) {
        load_state_dict(io::load_safetensors(path, Device::CPU), strict);
    }

protected:
    bool training_ = true;

    // Runs the forward hooks on output (each may replace it) and attaches the grad hooks to it. Costs one
    // pointer test when there are none.
    std::shared_ptr<Tensor> run_hooks(const std::shared_ptr<Tensor>& input, std::shared_ptr<Tensor> output) {
        if (!hooks_) return output;
        auto forward = hooks_->forward;  // a copy: a hook may remove itself
        for (auto& [id, h] : forward) {
            if (auto r = h(*this, input, output)) output = r;
        }
        if (!hooks_->grad.empty() && output && output->requires_grad) {
            std::weak_ptr<module_detail::HookTable> table = hooks_;
            Module* self = this;
            output->register_hook([table, self](const std::shared_ptr<Tensor>& g) -> std::shared_ptr<Tensor> {
                auto t = table.lock();
                if (!t) return nullptr;
                auto hooks = t->grad;
                std::shared_ptr<Tensor> cur = g;
                for (auto& [id, h] : hooks) {
                    if (auto r = h(*self, cur)) cur = r;
                }
                return cur == g ? nullptr : cur;
            });
        }
        return output;
    }

private:
    std::shared_ptr<module_detail::HookTable> hooks_;
    module_detail::HookTable& hook_table() {
        if (!hooks_) hooks_ = std::make_shared<module_detail::HookTable>();
        return *hooks_;
    }

    enum class Kind { Parameter, Buffer, NonPersistentBuffer };
    using TensorFn = std::function<void(const std::string&, std::shared_ptr<Tensor>&, Kind)>;
    using ModuleFn = std::function<void(const std::string&, Module&)>;

    struct Walker : ModuleVisitor {
        std::string prefix;
        const TensorFn& on_tensor;
        const ModuleFn& on_module;
        Walker(const TensorFn& t, const ModuleFn& m) : on_tensor(t), on_module(m) {}

        void parameter(const std::string& name, std::shared_ptr<Tensor>& t) override {
            if (on_tensor) on_tensor(prefix + name, t, Kind::Parameter);
        }
        void buffer(const std::string& name, std::shared_ptr<Tensor>& t, bool persistent) override {
            if (on_tensor) on_tensor(prefix + name, t, persistent ? Kind::Buffer : Kind::NonPersistentBuffer);
        }
        void module(const std::string& name, Module& m) override {
            if (on_module) on_module(prefix + name, m);
            std::string saved = prefix;
            prefix += name + ".";
            m.visit(*this);
            prefix = saved;
        }
    };

    void walk(const TensorFn& on_tensor, const ModuleFn& on_module = nullptr) {
        Walker w(on_tensor, on_module);
        visit(w);
    }

    static std::string shape_str(const std::vector<int64_t>& shape) {
        std::ostringstream os;
        os << "[";
        for (size_t i = 0; i < shape.size(); ++i) os << (i ? ", " : "") << shape[i];
        os << "]";
        return os.str();
    }

    static std::string join(const std::vector<std::string>& names, size_t limit = 10) {
        std::string out;
        for (size_t i = 0; i < names.size() && i < limit; ++i) out += (i ? ", " : "") + names[i];
        if (names.size() > limit) out += ", ... (" + std::to_string(names.size() - limit) + " more)";
        return out;
    }
};

// Runs f() with the module's parameters and buffers replaced by the given tensors (by dotted name), then
// restores them (torch.func.functional_call): gradients flow to the given tensors, not the module's own.
// For meta-learning, ensembles of weights, and per-sample gradients.
//
//   auto fast = ...;  // {"fc.weight": w - lr * g, ...}
//   auto out = functional_call(model, fast, [&] { return model.forward(x); });
template <typename F>
auto functional_call(Module& model, const std::unordered_map<std::string, std::shared_ptr<Tensor>>& tensors, F&& f) {
    Module::TensorSwap swap(model, tensors);
    return f();
}
