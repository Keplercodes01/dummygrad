#pragma once
// Model merging: combine the weights of models with the same architecture (as mergekit does).
//
//   auto base = merge::snapshot(pretrained), a = merge::snapshot(math_tuned), b = merge::snapshot(code_tuned);
//   merge::load(model, merge::ties(base, {a, b}, /*density=*/0.2f));
//
//   average        model soups (Wortsman et al., 2022): a weighted mean
//   slerp          spherical interpolation of two models, tensor by tensor
//   task_arithmetic base + scale * sum of task vectors (Ilharco et al., 2023)
//   ties           trim small changes, elect a sign per entry, average the agreeing ones (Yadav et al., 2023)
//   dare           drop changes at random and rescale the rest (Yu et al., 2024)
//
// Arithmetic runs in float32 on the host; results take each tensor's original device and dtype. Tensors that
// are not floating point (quantized codes) are copied from the first model unchanged.

#include "functional.h"
#include "module.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace merge {

using StateDict = std::unordered_map<std::string, TensorPtr>;

// Detached copies of a model's parameters and buffers
inline StateDict snapshot(Module& model) {
    NoGradGuard no_grad;
    StateDict out;
    for (auto& [name, t] : model.state_dict()) out[name] = t->clone()->detach();
    return out;
}
// Copies the values into the model (every name must exist, shapes must match)
inline void load(Module& model, const StateDict& state, bool strict = true) { model.load_state_dict(state, strict); }

namespace detail {
inline bool is_float(const TensorPtr& t) { return t->dtype == DType::Float32 || t->dtype == DType::Float16 || t->dtype == DType::BFloat16; }
inline std::vector<float> host(const TensorPtr& t) { return t->to_vector(); }
inline TensorPtr like(const std::vector<float>& v, const TensorPtr& ref) {
    return op_detail::from_values(v, ref->shape, Device::CPU)->to(ref->device, ref->dtype);
}
inline const TensorPtr& at(const StateDict& s, const std::string& name, const char* who) {
    auto it = s.find(name);
    if (it == s.end()) throw std::invalid_argument(std::string(who) + ": '" + name + "' is missing from one of the models");
    return it->second;
}
inline void same_shape(const TensorPtr& a, const TensorPtr& b, const std::string& name, const char* who) {
    if (a->shape != b->shape) throw std::invalid_argument(std::string(who) + ": '" + name + "' has different shapes");
}
// Applies f(base values, list of model values) -> merged values to every float tensor
template <typename F>
StateDict combine(const StateDict& first, const std::vector<const StateDict*>& others, const char* who, F f) {
    StateDict out;
    for (const auto& [name, t] : first) {
        if (!is_float(t)) {
            out[name] = t->clone();
            continue;
        }
        std::vector<std::vector<float>> vs;
        for (const auto* s : others) {
            const auto& o = at(*s, name, who);
            same_shape(t, o, name, who);
            vs.push_back(host(o));
        }
        out[name] = like(f(host(t), vs), t);
    }
    return out;
}
}  // namespace detail

// sum_i w_i * model_i (weights default to equal and are normalized to sum to one)
inline StateDict average(const std::vector<StateDict>& models, std::vector<float> weights = {}) {
    if (models.empty()) throw std::invalid_argument("merge::average: no models");
    if (weights.empty()) weights.assign(models.size(), 1.0f);
    if (weights.size() != models.size()) throw std::invalid_argument("merge::average: one weight per model");
    float total = 0;
    for (float w : weights) total += w;
    if (!(total > 0.0f)) throw std::invalid_argument("merge::average: weights must add up to something positive");
    std::vector<const StateDict*> all;
    for (const auto& m : models) all.push_back(&m);
    return detail::combine(models[0], all, "merge::average", [&](const std::vector<float>&, const std::vector<std::vector<float>>& vs) {
        std::vector<float> out(vs[0].size(), 0.0f);
        for (size_t m = 0; m < vs.size(); ++m)
            for (size_t i = 0; i < out.size(); ++i) out[i] += weights[m] / total * vs[m][i];
        return out;
    });
}

// Spherical interpolation from a (t = 0) to b (t = 1), per tensor; nearly parallel tensors fall back to
// linear interpolation
inline StateDict slerp(const StateDict& a, const StateDict& b, float t) {
    return detail::combine(a, {&b}, "merge::slerp", [&](const std::vector<float>& x, const std::vector<std::vector<float>>& vs) {
        const auto& y = vs[0];
        double nx = 0, ny = 0, d = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            nx += (double)x[i] * x[i];
            ny += (double)y[i] * y[i];
            d += (double)x[i] * y[i];
        }
        std::vector<float> out(x.size());
        double cosine = (nx > 0 && ny > 0) ? d / std::sqrt(nx * ny) : 1.0;
        if (std::fabs(cosine) > 0.9995) {
            for (size_t i = 0; i < x.size(); ++i) out[i] = (1.0f - t) * x[i] + t * y[i];
            return out;
        }
        double omega = std::acos(std::clamp(cosine, -1.0, 1.0)), s = std::sin(omega);
        float ca = (float)(std::sin((1.0 - t) * omega) / s), cb = (float)(std::sin(t * omega) / s);
        for (size_t i = 0; i < x.size(); ++i) out[i] = ca * x[i] + cb * y[i];
        return out;
    });
}

// base + scale * sum_i (finetuned_i - base)
inline StateDict task_arithmetic(const StateDict& base, const std::vector<StateDict>& finetuned, float scale = 1.0f) {
    std::vector<const StateDict*> all;
    for (const auto& m : finetuned) all.push_back(&m);
    return detail::combine(base, all, "merge::task_arithmetic", [&](const std::vector<float>& b, const std::vector<std::vector<float>>& vs) {
        std::vector<float> out = b;
        for (const auto& v : vs)
            for (size_t i = 0; i < out.size(); ++i) out[i] += scale * (v[i] - b[i]);
        return out;
    });
}

// TIES: in each task vector keep the `density` fraction of entries with the largest magnitude, choose each
// entry's sign by the larger total mass, and average the kept values that agree with it
inline StateDict ties(const StateDict& base, const std::vector<StateDict>& finetuned, float density = 0.2f, float scale = 1.0f) {
    if (!(density > 0.0f && density <= 1.0f)) throw std::invalid_argument("merge::ties: density must be in (0, 1]");
    std::vector<const StateDict*> all;
    for (const auto& m : finetuned) all.push_back(&m);
    return detail::combine(base, all, "merge::ties", [&](const std::vector<float>& b, const std::vector<std::vector<float>>& vs) {
        size_t n = b.size();
        std::vector<std::vector<float>> tau(vs.size(), std::vector<float>(n));
        for (size_t m = 0; m < vs.size(); ++m) {
            for (size_t i = 0; i < n; ++i) tau[m][i] = vs[m][i] - b[i];
            // Trim: zero all but the top-k magnitudes
            size_t keep = std::max<size_t>(1, (size_t)std::ceil(density * (float)n));
            if (keep < n) {
                std::vector<float> mags(n);
                for (size_t i = 0; i < n; ++i) mags[i] = std::fabs(tau[m][i]);
                std::nth_element(mags.begin(), mags.begin() + (std::ptrdiff_t)(n - keep), mags.end());
                float cut = mags[n - keep];
                size_t kept = 0;
                for (size_t i = 0; i < n; ++i) {
                    // Ties at the cut are kept in order until keep entries are used
                    if (std::fabs(tau[m][i]) > cut) ++kept;
                }
                for (size_t i = 0; i < n; ++i) {
                    float a = std::fabs(tau[m][i]);
                    if (a > cut) continue;
                    if (a == cut && kept < keep) {
                        ++kept;
                        continue;
                    }
                    tau[m][i] = 0.0f;
                }
            }
        }
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) {
            double mass = 0;
            for (const auto& t : tau) mass += t[i];
            double total = 0;
            int count = 0;
            for (const auto& t : tau) {
                if (t[i] != 0.0f && (t[i] > 0) == (mass > 0)) {
                    total += t[i];
                    ++count;
                }
            }
            out[i] = b[i] + scale * (count ? (float)(total / count) : 0.0f);
        }
        return out;
    });
}

// DARE: each task-vector entry is dropped with probability drop and the survivors scaled by 1 / (1 - drop),
// then the task vectors are added (scale times) to the base. Seeded, so merges repeat.
inline StateDict dare(const StateDict& base, const std::vector<StateDict>& finetuned, float drop = 0.9f, float scale = 1.0f, uint64_t seed = 0) {
    if (!(drop >= 0.0f && drop < 1.0f)) throw std::invalid_argument("merge::dare: drop must be in [0, 1)");
    std::mt19937_64 rng(seed);
    std::bernoulli_distribution keep(1.0 - drop);
    std::vector<const StateDict*> all;
    for (const auto& m : finetuned) all.push_back(&m);
    return detail::combine(base, all, "merge::dare", [&](const std::vector<float>& b, const std::vector<std::vector<float>>& vs) {
        std::vector<float> out = b;
        for (const auto& v : vs)
            for (size_t i = 0; i < out.size(); ++i) {
                if (keep(rng)) out[i] += scale * (v[i] - b[i]) / (1.0f - drop);
            }
        return out;
    });
}

}  // namespace merge
