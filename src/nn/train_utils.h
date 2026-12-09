#pragma once
// Training utilities (spectral normalization is the SpectralNorm module in layers.h):
//
//   freeze(model, {"token_emb", "blocks.0."});             // by name fragment; unfreeze undoes it
//   auto [decay, no_decay] = decay_groups(model);          // biases and norm gains get no weight decay
//   opt.set_weight_decay(no_decay, 0.0f);
//
//   SAM<optim::AdamW> sam(opt, 0.05f);                      // sharpness-aware minimization
//   loss(batch)->backward(); sam.first_step(params);        // climb to the worst nearby point
//   zero_grad(params); loss(batch)->backward(); sam.second_step(params);
//
//   auto found = lr_find(model, [&](float lr) { opt.lr = lr; ...one step...; return loss; });
//   for (auto& [name, norm] : grad_norms(model)) ...       // per-parameter gradient norms, largest first

#include "functional.h"
#include "module.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace train_utils_detail {
inline bool matches(const std::string& name, const std::vector<std::string>& fragments) {
    if (fragments.empty()) return true;
    for (const auto& f : fragments) {
        if (name.find(f) != std::string::npos) return true;
    }
    return false;
}
}  // namespace train_utils_detail

// Stops gradients for the parameters whose names contain any fragment (all with none); returns how many
inline int freeze(Module& model, const std::vector<std::string>& fragments = {}) {
    int n = 0;
    for (auto& [name, p] : model.named_parameters()) {
        if (train_utils_detail::matches(name, fragments)) {
            p->requires_grad = false;
            p->grad = nullptr;
            ++n;
        }
    }
    return n;
}
inline int unfreeze(Module& model, const std::vector<std::string>& fragments = {}) {
    int n = 0;
    for (auto& [name, p] : model.named_parameters()) {
        if (train_utils_detail::matches(name, fragments)) {
            p->requires_grad = true;
            ++n;
        }
    }
    return n;
}
// Number of parameter elements (only those that require gradients, with trainable_only)
inline int64_t count_parameters(Module& model, bool trainable_only = false) {
    int64_t n = 0;
    for (auto& p : model.parameters()) {
        if (!trainable_only || p->requires_grad) n += p->size();
    }
    return n;
}

// The usual weight-decay split: tensors with fewer than two dimensions (biases, norm gains) and any whose
// name contains one of `exclude` get no decay. Frozen parameters are left out of both.
inline std::pair<std::vector<TensorPtr>, std::vector<TensorPtr>> decay_groups(Module& model, const std::vector<std::string>& exclude = {"emb"}) {
    std::vector<TensorPtr> decay, no_decay;
    for (auto& [name, p] : model.named_parameters()) {
        if (!p->requires_grad) continue;
        bool skip = p->ndim() < 2;
        for (const auto& f : exclude) skip = skip || (!f.empty() && name.find(f) != std::string::npos);
        (skip ? no_decay : decay).push_back(p);
    }
    return {decay, no_decay};
}

// ---------------------------------------------------------------------------------------------
// Gradient diagnostics
// ---------------------------------------------------------------------------------------------

// The L2 norm of all gradients together (parameters without one count zero)
inline float global_grad_norm(const std::vector<TensorPtr>& params) {
    NoGradGuard no_grad;
    double total = 0.0;
    for (const auto& p : params) {
        if (p && p->grad) total += (double)sum(square(p->grad->to(p->grad->device, DType::Float32)))->item();
    }
    return (float)std::sqrt(total);
}
// (name, gradient norm) of every parameter with a gradient, largest first. Non-finite norms come first:
// they are what to look for when a run diverges.
inline std::vector<std::pair<std::string, float>> grad_norms(Module& model) {
    NoGradGuard no_grad;
    std::vector<std::pair<std::string, float>> out;
    for (auto& [name, p] : model.named_parameters()) {
        if (!p->grad) continue;
        out.emplace_back(name, std::sqrt(sum(square(p->grad->to(p->grad->device, DType::Float32)))->item()));
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        bool fa = std::isfinite(a.second), fb = std::isfinite(b.second);
        if (fa != fb) return !fa;
        return a.second > b.second;
    });
    return out;
}

// ---------------------------------------------------------------------------------------------
// Sharpness-aware minimization (Foret et al., 2021; adaptive: Kwon et al., 2021)
// ---------------------------------------------------------------------------------------------

template <typename Opt>
class SAM {
public:
    Opt& base;
    float rho;
    bool adaptive;

    SAM(Opt& base, float rho = 0.05f, bool adaptive = false) : base(base), rho(rho), adaptive(adaptive) {
        if (!(rho > 0.0f)) throw std::invalid_argument("SAM: rho must be positive");
    }

    // Moves every parameter to w + rho g / |g| (elementwise scaled by w^2 when adaptive), using the current
    // gradients. Compute the loss and gradients again there, then call second_step.
    void first_step(const std::vector<TensorPtr>& params) {
        NoGradGuard no_grad;
        if (!moved_.empty()) throw std::logic_error("SAM: first_step twice without second_step");
        double total = 0.0;
        std::vector<TensorPtr> scaled(params.size());
        for (size_t i = 0; i < params.size(); ++i) {
            const auto& p = params[i];
            if (!p || !p->grad) continue;
            auto g = p->grad->to(p->device, p->dtype);
            scaled[i] = adaptive ? mul(abs(p), g) : g;
            total += (double)sum(square(scaled[i]->to(p->device, DType::Float32)))->item();
        }
        float scale = rho / ((float)std::sqrt(total) + 1e-12f);
        for (size_t i = 0; i < params.size(); ++i) {
            if (!scaled[i]) continue;
            const auto& p = params[i];
            auto e = mul_scalar(adaptive ? mul(abs(p), scaled[i]) : scaled[i], scale);
            ops::add_inplace(*p, *e);
            p->storage->bump_version();
            moved_.emplace_back(p, e);
        }
    }
    // Moves the parameters back and takes the base optimizer's step with the gradients from the perturbed point
    void second_step(const std::vector<TensorPtr>& params) {
        {
            NoGradGuard no_grad;
            for (auto& [p, e] : moved_) {
                ops::add_inplace(*p, *neg(e));
                p->storage->bump_version();
            }
            moved_.clear();
        }
        base.step(params);
    }

private:
    std::vector<std::pair<TensorPtr, TensorPtr>> moved_;
};

// ---------------------------------------------------------------------------------------------
// Learning-rate range test (Smith, 2017)
// ---------------------------------------------------------------------------------------------

struct LRFindResult {
    std::vector<float> lrs, losses;  // losses smoothed
    float suggestion = 0.0f;         // where the smoothed loss falls fastest
};
// Calls step(lr) (one training step at that rate, returning its loss) for geometrically rising rates from
// start to end, stopping early once the loss exceeds diverge times its best. The model's weights are put
// back afterwards; give the steps an optimizer you throw away, since its state is not.
inline LRFindResult lr_find(Module& model, const std::function<float(float)>& step, float start = 1e-7f, float end = 10.0f, int iters = 100,
                            float smoothing = 0.98f, float diverge = 4.0f) {
    if (!(start > 0.0f && end > start) || iters < 2) throw std::invalid_argument("lr_find: needs 0 < start < end and at least 2 iterations");
    std::vector<std::pair<std::string, TensorPtr>> saved;
    {
        NoGradGuard no_grad;
        for (auto& [name, t] : model.state_dict()) saved.emplace_back(name, t->clone()->detach());
    }
    LRFindResult r;
    double avg = 0.0, best = std::numeric_limits<double>::infinity();
    float ratio = std::pow(end / start, 1.0f / (float)(iters - 1));
    float lr = start;
    for (int i = 0; i < iters; ++i, lr *= ratio) {
        float loss = step(lr);
        if (!std::isfinite(loss)) break;
        avg = smoothing * avg + (1.0 - smoothing) * loss;
        double smoothed = avg / (1.0 - std::pow((double)smoothing, i + 1));
        r.lrs.push_back(lr);
        r.losses.push_back((float)smoothed);
        best = std::min(best, smoothed);
        if (smoothed > diverge * best) break;
    }
    {
        std::unordered_map<std::string, TensorPtr> back(saved.begin(), saved.end());
        model.load_state_dict(back);
    }
    // Steepest descent of the smoothed loss against log lr
    double steepest = std::numeric_limits<double>::infinity();
    for (size_t i = 1; i < r.losses.size(); ++i) {
        double slope = (r.losses[i] - r.losses[i - 1]) / (std::log(r.lrs[i]) - std::log(r.lrs[i - 1]));
        if (slope < steepest) {
            steepest = slope;
            r.suggestion = r.lrs[i];
        }
    }
    if (r.suggestion == 0.0f && !r.lrs.empty()) r.suggestion = r.lrs.front();
    return r;
}
