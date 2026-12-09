#pragma once
// Pruning (torch.nn.utils.prune): zeroing a fraction of a weight's entries and keeping them zero.
//
//   auto masks = prune::global_unstructured(prune::weights_of(model), 0.5f);  // half of all Linear weights
//   for (...) { loss->backward(); opt.step(params); prune::reapply(masks); }
//   prune::sparsity(model.parameters());
//
// The mask multiplies the weight at once and its gradient on every backward (a tensor hook), so plain SGD
// keeps pruned entries at zero; optimizers with momentum or weight decay can still move them, which
// reapply() undoes after each step.

#include "functional.h"
#include "lora.h"
#include "module.h"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

namespace prune {

struct Mask {
    std::shared_ptr<Tensor> target;
    std::shared_ptr<Tensor> mask;  // 1 keeps, 0 prunes; target's shape, on its device
    // Zeros the pruned entries again
    void reapply() const {
        NoGradGuard no_grad;
        auto m = mask->dtype == target->dtype ? mask : mask->to(target->device, target->dtype);
        auto v = mul(target, m);
        if (v->dtype != target->dtype) v = v->to(target->device, target->dtype);
        ops::make_contiguous(*target, *v);
        target->storage->bump_version();
    }
};

namespace prune_detail {
inline Mask attach(const std::shared_ptr<Tensor>& t, std::shared_ptr<Tensor> mask) {
    Mask m{t, std::move(mask)};
    m.reapply();
    auto keep = m.mask;
    t->register_hook([keep](const std::shared_ptr<Tensor>& g) -> std::shared_ptr<Tensor> { return mul(g, keep); });
    return m;
}
// The magnitude below which `amount` of the values fall
inline float cutoff(const std::shared_ptr<Tensor>& magnitudes, float amount) {
    if (amount < 0.0f || amount > 1.0f) throw std::invalid_argument("prune: amount must be in [0, 1]");
    auto v = magnitudes->to_vector();
    size_t k = (size_t)std::lround((double)amount * (double)v.size());
    if (k == 0) return -1.0f;
    std::nth_element(v.begin(), v.begin() + (long)(k - 1), v.end());
    return v[k - 1];
}
}  // namespace prune_detail

// Prunes the `amount` fraction of entries with the smallest magnitude (ties at the cut-off are pruned too)
inline Mask l1_unstructured(const std::shared_ptr<Tensor>& t, float amount) {
    std::shared_ptr<Tensor> mask;
    {
        NoGradGuard no_grad;
        auto mag = abs(float32_input(t));
        mask = gt(mag, prune_detail::cutoff(mag, amount));
    }
    return prune_detail::attach(t, mask);
}
// Prunes a random `amount` fraction of entries
inline Mask random_unstructured(const std::shared_ptr<Tensor>& t, float amount) {
    std::shared_ptr<Tensor> mask;
    {
        NoGradGuard no_grad;
        auto r = rand(t->shape, t->device);
        mask = gt(r, prune_detail::cutoff(r, amount));
    }
    return prune_detail::attach(t, mask);
}
// Prunes whole slices along dim (output channels for dim 0) with the smallest p-norm
inline Mask ln_structured(const std::shared_ptr<Tensor>& t, float amount, float p = 2.0f, int dim = 0) {
    std::shared_ptr<Tensor> mask;
    {
        NoGradGuard no_grad;
        auto x = float32_input(t);
        int d = op_detail::wrap_dim(dim, x->ndim(), "ln_structured");
        std::vector<int> others;
        for (int i = 0; i < (int)x->ndim(); ++i) if (i != d) others.push_back(i);
        auto n = others.empty() ? abs(x) : norm(x, p, others, true);
        mask = contiguous(expand(gt(n, prune_detail::cutoff(n, amount)), x->shape));
    }
    return prune_detail::attach(t, mask);
}
// One magnitude cut-off over several tensors together: the smallest `amount` of all their entries
inline std::vector<Mask> global_unstructured(const std::vector<std::shared_ptr<Tensor>>& ts, float amount) {
    std::vector<std::shared_ptr<Tensor>> mags;
    float cut;
    {
        NoGradGuard no_grad;
        TensorList flat;
        for (const auto& t : ts) {
            mags.push_back(abs(float32_input(t)));
            flat.push_back(reshape(contiguous(mags.back()), {t->size()})->to(Device::CPU));
        }
        cut = prune_detail::cutoff(cat(flat, 0), amount);
    }
    std::vector<Mask> out;
    for (size_t i = 0; i < ts.size(); ++i) {
        std::shared_ptr<Tensor> mask;
        {
            NoGradGuard no_grad;
            mask = gt(mags[i], cut);
        }
        out.push_back(prune_detail::attach(ts[i], mask));
    }
    return out;
}
inline void reapply(const std::vector<Mask>& masks) {
    for (const auto& m : masks) m.reapply();
}
// The weight of every Linear layer in a model
inline std::vector<std::shared_ptr<Tensor>> weights_of(Module& model) {
    std::vector<std::shared_ptr<Tensor>> out;
    for_each_linear(model, [&](const std::string&, Linear& l) { out.push_back(l.W); });
    return out;
}
// Fraction of entries that are exactly zero
inline float sparsity(const std::vector<std::shared_ptr<Tensor>>& ts) {
    double zero = 0, total = 0;
    NoGradGuard no_grad;
    for (const auto& t : ts) {
        zero += (double)sum(eq(float32_input(t), 0.0f))->item();
        total += (double)t->size();
    }
    return total > 0 ? (float)(zero / total) : 0.0f;
}

}  // namespace prune
