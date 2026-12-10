#pragma once
#include "tensor.h"
#include "functional.h"
#include "init.h"
#include "module.h"
#include "ops.h"
#include "serialization.h"

#include <cmath>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

inline void zero_grad(const std::vector<std::shared_ptr<Tensor>>& params) {
    for (const auto& p : params) {
        if (p) p->zero_grad();
    }
}

namespace optim_detail {

// Per-parameter optimizer state, keyed by tensor address but bound to the tensor's identity:
// when a parameter is freed and another tensor reuses its address, the stale state is dropped
// instead of being applied to the new tensor.
template <typename State>
class StateMap {
public:
    // Returns the state for p, creating it (and its moment tensors) on p's device if needed.
    State& get(const std::shared_ptr<Tensor>& p) {
        auto& slot = slots_[p.get()];
        if (slot.owner.lock() != p) slot = Slot{p, State{}};
        slot.state.follow(p);
        return slot.state;
    }

    const State* find(const std::shared_ptr<Tensor>& p) const {
        auto it = slots_.find(p.get());
        if (it == slots_.end() || it->second.owner.lock() != p) return nullptr;
        return &it->second.state;
    }

    // Forget state whose parameter no longer exists (e.g. after a model moved devices).
    void prune() {
        for (auto it = slots_.begin(); it != slots_.end();) {
            it = it->second.owner.expired() ? slots_.erase(it) : std::next(it);
        }
    }

private:
    struct Slot {
        std::weak_ptr<Tensor> owner;
        State state;
    };
    std::unordered_map<Tensor*, Slot> slots_;
};

// Moves a state tensor to p's device when the model was moved after training started.
inline void follow_device(std::shared_ptr<Tensor>& t, const std::shared_ptr<Tensor>& p) {
    if (t && t->device != p->device) t = t->to(p->device);
}

inline void check_param(const std::shared_ptr<Tensor>& p, const char* who) {
    if (p->dtype != DType::Float32) throw std::runtime_error(std::string(who) + ": only Float32 parameters are supported");
    if (!p->is_contiguous()) throw std::runtime_error(std::string(who) + ": parameters must be contiguous");
    if (p->grad->device != p->device) throw std::runtime_error(std::string(who) + ": gradient and parameter are on different devices");
}

inline void load_into(const std::shared_ptr<Tensor>& dst, const std::shared_ptr<Tensor>& src, const std::string& name) {
    if (src->shape != dst->shape) throw std::runtime_error("optimizer state " + name + " has the wrong shape");
    ops::make_contiguous(*dst, *src->to(dst->device, dst->dtype));
}

// Per-parameter weight decay overrides, bound to each tensor's identity like StateMap
class DecayOverrides {
public:
    void set(const std::vector<std::shared_ptr<Tensor>>& params, float weight_decay) {
        for (const auto& p : params) {
            if (p) slots_[p.get()] = Slot{p, weight_decay};
        }
    }
    float get(const std::shared_ptr<Tensor>& p, float fallback) const {
        auto it = slots_.find(p.get());
        return (it != slots_.end() && it->second.owner.lock() == p) ? it->second.weight_decay : fallback;
    }

private:
    struct Slot {
        std::weak_ptr<Tensor> owner;
        float weight_decay;
    };
    std::unordered_map<const Tensor*, Slot> slots_;
};

}  // namespace optim_detail

// Parameters that conventionally get no weight decay: biases and normalization gains and shifts
// (names ending in "bias", "gamma" or "beta") and any other 1-D tensor. Decaying a norm's gamma
// pulls it toward 0, which the norm exists to avoid.
//
//   AdamW opt(3e-4f);  // weight_decay 0.01 for everything else
//   opt.set_weight_decay(no_weight_decay_params(model), 0.0f);
inline std::vector<std::shared_ptr<Tensor>> no_weight_decay_params(Module& model) {
    auto ends_with = [](const std::string& s, const std::string& suffix) {
        return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    std::vector<std::shared_ptr<Tensor>> out;
    for (const auto& [name, p] : model.named_parameters()) {
        if (p->ndim() <= 1 || ends_with(name, "bias") || ends_with(name, "gamma") || ends_with(name, "beta")) out.push_back(p);
    }
    return out;
}

// SGD, Adam and AdamW are defined in optim.h: Adam there means AdamW (decoupled weight decay).
