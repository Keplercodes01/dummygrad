#pragma once
// Optimizers from recent research, with the same interface as optim.h (lr, step(params), weight decay and
// lr-scale overrides, state_dict): LAMB and LARS (large-batch layer-wise trust ratios), Adan, AdEMAMix,
// Sophia (clipped diagonal-Hessian steps), Schedule-Free AdamW and Shampoo. Updates are written with tensor
// ops, so they run on every device. Also: ChainedScheduler and WarmupCosineLR.

#include "linalg/linalg.h"
#include "optim.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace optim {

namespace research_detail {
// dst = value, in place (keeps dst's identity and device)
inline void assign(const std::shared_ptr<Tensor>& dst, const std::shared_ptr<Tensor>& value) { ops::make_contiguous(*dst, *value); }
inline float norm_of(const std::shared_ptr<Tensor>& t) { return norm(t)->item(); }
}  // namespace research_detail

#define DG_OPTIMIZER(label, ...)                                                             \
protected:                                                                                   \
    const char* name() const override { return label; }                                      \
    const std::vector<std::string>& buffer_names() const override {                          \
        static const std::vector<std::string> names = {__VA_ARGS__};                         \
        return names;                                                                        \
    }                                                                                        \
                                                                                             \
public:

// LAMB (You et al., 2019): Adam steps rescaled per tensor by ||p|| / ||step||, for very large batches
class LAMB : public Optimizer {
    DG_OPTIMIZER("LAMB", "exp_avg", "exp_avg_sq")
    float beta1, beta2, eps;
    explicit LAMB(float lr = 1e-3f, float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-6f, float weight_decay = 0.01f)
        : Optimizer(lr, weight_decay), beta1(beta1), beta2(beta2), eps(eps) {}

protected:
    void update(const std::shared_ptr<Tensor>& p, const std::shared_ptr<Tensor>& g, State& s, float lr, float wd) override {
        using namespace research_detail;
        NoGradGuard no_grad;
        s.buffer(0, p);
        s.buffer(1, p);
        auto& m = s.buffers[0];
        auto& v = s.buffers[1];
        assign(m, add(mul_scalar(m, beta1), mul_scalar(g, 1.0f - beta1)));
        assign(v, add(mul_scalar(v, beta2), mul_scalar(square(g), 1.0f - beta2)));
        float bc1 = 1.0f - std::pow(beta1, (float)s.step), bc2 = 1.0f - std::pow(beta2, (float)s.step);
        auto u = div(mul_scalar(m, 1.0f / bc1), add_scalar(sqrt(mul_scalar(v, 1.0f / bc2)), eps));
        if (wd != 0.0f) u = add(u, mul_scalar(p, wd));
        float pn = norm_of(p), un = norm_of(u);
        float trust = (pn > 0.0f && un > 0.0f) ? pn / un : 1.0f;
        ops::add_inplace(*p, *mul_scalar(u, -lr * trust));
    }
};

// LARS (You et al., 2017): momentum SGD with a layer-wise rate eta ||p|| / (||g|| + wd ||p||)
class LARS : public Optimizer {
    DG_OPTIMIZER("LARS", "momentum_buffer")
    float momentum, trust_coefficient, eps;
    explicit LARS(float lr = 1e-1f, float momentum = 0.9f, float weight_decay = 0.0f, float trust_coefficient = 1e-3f, float eps = 1e-8f)
        : Optimizer(lr, weight_decay), momentum(momentum), trust_coefficient(trust_coefficient), eps(eps) {}

protected:
    void update(const std::shared_ptr<Tensor>& p, const std::shared_ptr<Tensor>& g, State& s, float lr, float wd) override {
        using namespace research_detail;
        NoGradGuard no_grad;
        float pn = norm_of(p), gn = norm_of(g);
        float local = (pn > 0.0f && gn > 0.0f) ? trust_coefficient * pn / (gn + wd * pn + eps) : 1.0f;
        auto d = wd != 0.0f ? add(g, mul_scalar(p, wd)) : g;
        s.buffer(0, p);
        auto& buf = s.buffers[0];
        assign(buf, add(mul_scalar(buf, momentum), mul_scalar(d, local)));
        ops::add_inplace(*p, *mul_scalar(buf, -lr));
    }
};

// Adan (Xie et al., 2022): Nesterov-style momentum from gradient differences; decoupled weight decay
class Adan : public Optimizer {
    DG_OPTIMIZER("Adan", "exp_avg", "exp_avg_diff", "exp_avg_sq", "prev_grad")
    float beta1, beta2, beta3, eps;
    explicit Adan(float lr = 1e-3f, float beta1 = 0.98f, float beta2 = 0.92f, float beta3 = 0.99f, float eps = 1e-8f, float weight_decay = 0.02f)
        : Optimizer(lr, weight_decay), beta1(beta1), beta2(beta2), beta3(beta3), eps(eps) {}

protected:
    void update(const std::shared_ptr<Tensor>& p, const std::shared_ptr<Tensor>& g, State& s, float lr, float wd) override {
        using namespace research_detail;
        NoGradGuard no_grad;
        bool first = !s.buffers[3];
        for (size_t i = 0; i < 4; ++i) s.buffer(i, p);
        auto &m = s.buffers[0], &d = s.buffers[1], &n = s.buffers[2], &prev = s.buffers[3];
        auto diff = first ? zeros_like(g) : sub(g, prev);
        assign(m, add(mul_scalar(m, beta1), mul_scalar(g, 1.0f - beta1)));
        assign(d, add(mul_scalar(d, beta2), mul_scalar(diff, 1.0f - beta2)));
        assign(n, add(mul_scalar(n, beta3), mul_scalar(square(add(g, mul_scalar(diff, beta2))), 1.0f - beta3)));
        assign(prev, g);
        float t = (float)s.step;
        float bc1 = 1.0f - std::pow(beta1, t), bc2 = 1.0f - std::pow(beta2, t), bc3 = 1.0f - std::pow(beta3, t);
        auto u = div(add(mul_scalar(m, 1.0f / bc1), mul_scalar(d, beta2 / bc2)), add_scalar(sqrt(mul_scalar(n, 1.0f / bc3)), eps));
        if (wd != 0.0f) assign(p, mul_scalar(p, 1.0f - lr * wd));
        ops::add_inplace(*p, *mul_scalar(u, -lr));
    }
};

// AdEMAMix (Pagliardini et al., 2024): AdamW plus a slow EMA of gradients (beta3 ~ 0.9999) mixed in with
// weight alpha. warmup > 0 ramps alpha and beta3 up over that many steps, as the paper recommends.
class AdEMAMix : public Optimizer {
    DG_OPTIMIZER("AdEMAMix", "exp_avg", "exp_avg_slow", "exp_avg_sq")
    float beta1, beta2, beta3, alpha, eps;
    int64_t warmup;
    explicit AdEMAMix(float lr = 1e-3f, float beta1 = 0.9f, float beta2 = 0.999f, float beta3 = 0.9999f, float alpha = 5.0f, int64_t warmup = 0,
                      float eps = 1e-8f, float weight_decay = 0.0f)
        : Optimizer(lr, weight_decay), beta1(beta1), beta2(beta2), beta3(beta3), alpha(alpha), eps(eps), warmup(warmup) {}

protected:
    void update(const std::shared_ptr<Tensor>& p, const std::shared_ptr<Tensor>& g, State& s, float lr, float wd) override {
        using namespace research_detail;
        NoGradGuard no_grad;
        for (size_t i = 0; i < 3; ++i) s.buffer(i, p);
        auto &m1 = s.buffers[0], &m2 = s.buffers[1], &v = s.buffers[2];
        float t = (float)s.step, a = alpha, b3 = beta3;
        if (warmup > 0 && s.step < warmup) {
            float f = t / (float)warmup;
            a = f * alpha;
            // Interpolates the slow EMA's half-life, not beta3 itself (eq. in Sec. 3 of the paper)
            float lb1 = std::log(beta1), lb3 = std::log(beta3);
            b3 = std::min(std::exp(lb1 * lb3 / ((1.0f - f) * lb3 + f * lb1)), beta3);
        }
        assign(m1, add(mul_scalar(m1, beta1), mul_scalar(g, 1.0f - beta1)));
        assign(m2, add(mul_scalar(m2, b3), mul_scalar(g, 1.0f - b3)));
        assign(v, add(mul_scalar(v, beta2), mul_scalar(square(g), 1.0f - beta2)));
        float bc1 = 1.0f - std::pow(beta1, t), bc2 = 1.0f - std::pow(beta2, t);
        auto u = div(add(mul_scalar(m1, 1.0f / bc1), mul_scalar(m2, a)), add_scalar(sqrt(mul_scalar(v, 1.0f / bc2)), eps));
        if (wd != 0.0f) assign(p, mul_scalar(p, 1.0f - lr * wd));
        ops::add_inplace(*p, *mul_scalar(u, -lr));
    }
};

// Sophia-G (Liu et al., 2023): momentum divided by a diagonal Hessian estimate, each coordinate clipped
// to a step of at most lr. Every k steps (10 in the paper), refresh the estimate from a backward pass of
// the loss on labels sampled from the model's own predictions:
//
//   if (step % 10 == 0) { zero_grad(params); sampled_loss->backward(); opt.update_hessian(params, batch_tokens); }
class Sophia : public Optimizer {
    DG_OPTIMIZER("Sophia", "exp_avg", "hessian")
    float beta1, beta2, rho, eps;
    explicit Sophia(float lr = 1e-4f, float beta1 = 0.965f, float beta2 = 0.99f, float rho = 0.04f, float weight_decay = 0.1f, float eps = 1e-15f)
        : Optimizer(lr, weight_decay), beta1(beta1), beta2(beta2), rho(rho), eps(eps) {}

    // h = beta2 h + (1 - beta2) * batch_size * g^2, from the gradients now in p->grad
    void update_hessian(const std::vector<std::shared_ptr<Tensor>>& params, float batch_size) {
        NoGradGuard no_grad;
        for (const auto& p : params) {
            if (!p || !p->grad) continue;
            auto& s = state_.get(p);
            if (s.buffers.size() < 2) s.buffers.resize(2);
            s.buffer(1, p);
            auto g = float32_input(make_contiguous(p->grad));
            research_detail::assign(s.buffers[1], add(mul_scalar(s.buffers[1], beta2), mul_scalar(square(g), (1.0f - beta2) * batch_size)));
        }
    }

protected:
    void update(const std::shared_ptr<Tensor>& p, const std::shared_ptr<Tensor>& g, State& s, float lr, float wd) override {
        using namespace research_detail;
        NoGradGuard no_grad;
        s.buffer(0, p);
        s.buffer(1, p);
        auto &m = s.buffers[0], &h = s.buffers[1];
        assign(m, add(mul_scalar(m, beta1), mul_scalar(g, 1.0f - beta1)));
        auto ratio = clamp_max(div(abs(m), add_scalar(mul_scalar(h, rho), eps)), 1.0f);
        if (wd != 0.0f) assign(p, mul_scalar(p, 1.0f - lr * wd));
        ops::add_inplace(*p, *mul_scalar(mul(sign(m), ratio), -lr));
    }
};

// Schedule-Free AdamW (Defazio et al., 2024): no learning-rate schedule needed (warmup only). The
// parameters hold the point where gradients are taken; evaluate at the averaged weights:
//
//   opt.eval(params);  /* validation */  opt.train(params);
class ScheduleFreeAdamW : public Optimizer {
    DG_OPTIMIZER("ScheduleFreeAdamW", "z", "x", "exp_avg_sq")
    float beta1, beta2, eps;
    int64_t warmup;
    explicit ScheduleFreeAdamW(float lr = 2.5e-3f, float beta1 = 0.9f, float beta2 = 0.999f, int64_t warmup = 0, float weight_decay = 0.0f, float eps = 1e-8f)
        : Optimizer(lr, weight_decay), beta1(beta1), beta2(beta2), eps(eps), warmup(warmup) {}

    // Parameters to the averaged point x (for evaluation and saving), and back to the training point y
    void eval(const std::vector<std::shared_ptr<Tensor>>& params) {
        if (!training_) return;
        NoGradGuard no_grad;
        for (const auto& p : params) {
            const State* s = state_.find(p);
            if (!s || s->buffers.size() < 2 || !s->buffers[1]) continue;
            research_detail::assign(p, s->buffers[1]);
            p->storage->bump_version();
        }
        training_ = false;
    }
    void train(const std::vector<std::shared_ptr<Tensor>>& params) {
        if (training_) return;
        NoGradGuard no_grad;
        for (const auto& p : params) {
            const State* s = state_.find(p);
            if (!s || s->buffers.size() < 2 || !s->buffers[0] || !s->buffers[1]) continue;
            research_detail::assign(p, add(mul_scalar(s->buffers[0], 1.0f - beta1), mul_scalar(s->buffers[1], beta1)));
            p->storage->bump_version();
        }
        training_ = true;
    }

protected:
    void update(const std::shared_ptr<Tensor>& p, const std::shared_ptr<Tensor>& g, State& s, float lr, float wd) override {
        using namespace research_detail;
        if (!training_) throw std::logic_error("ScheduleFreeAdamW: call train(params) before stepping again");
        NoGradGuard no_grad;
        if (!s.buffers[0]) {
            s.buffers[0] = p->clone()->detach();
            s.buffers[1] = p->clone()->detach();
        }
        s.buffer(2, p);
        auto &z = s.buffers[0], &x = s.buffers[1], &v = s.buffers[2];
        float t = (float)s.step;
        float lr_t = lr * (warmup > 0 ? std::min(1.0f, t / (float)warmup) : 1.0f);
        assign(v, add(mul_scalar(v, beta2), mul_scalar(square(g), 1.0f - beta2)));
        float bc2 = 1.0f - std::pow(beta2, t);
        auto step = div(g, add_scalar(sqrt(mul_scalar(v, 1.0f / bc2)), eps));
        if (wd != 0.0f) step = add(step, mul_scalar(p, wd));  // decay at y, as in the reference code
        assign(z, sub(z, mul_scalar(step, lr_t)));
        double& total = weight_sums_[p.get()];
        total += (double)lr_t * (double)lr_t;
        float c = total > 0.0 ? (float)((double)lr_t * (double)lr_t / total) : 1.0f;
        assign(x, add(mul_scalar(x, 1.0f - c), mul_scalar(z, c)));
        assign(p, add(mul_scalar(z, 1.0f - beta1), mul_scalar(x, beta1)));
    }

private:
    bool training_ = true;
    std::unordered_map<const Tensor*, double> weight_sums_;
};

// Shampoo (Gupta et al., 2018) for matrices: the gradient preconditioned on both sides by inverse fourth
// roots of accumulated row and column statistics, refreshed every `every` steps, and grafted to the
// gradient's norm (the step has the size of an SGD step). Other shapes take momentum SGD steps.
class Shampoo : public Optimizer {
    DG_OPTIMIZER("Shampoo", "momentum_buffer", "left_stats", "right_stats", "left_root", "right_root")
    float momentum, eps;
    int64_t every;
    explicit Shampoo(float lr = 1e-2f, float momentum = 0.9f, float weight_decay = 0.0f, int64_t every = 10, float eps = 1e-6f)
        : Optimizer(lr, weight_decay), momentum(momentum), eps(eps), every(every) {}

    // a^(-1/4) for a symmetric positive semi-definite matrix, through its eigendecomposition
    static std::shared_ptr<Tensor> inverse_root(const std::shared_ptr<Tensor>& a, float eps) {
        NoGradGuard no_grad;
        auto [values, vectors] = linalg::eigh(a);
        auto scale = pow(add_scalar(clamp_min(values, 0.0f), eps), -0.25f);
        return matmul(mul(vectors, unsqueeze(scale, 0)), transpose(vectors, 0, 1));
    }

protected:
    void update(const std::shared_ptr<Tensor>& p, const std::shared_ptr<Tensor>& g_in, State& s, float lr, float wd) override {
        using namespace research_detail;
        NoGradGuard no_grad;
        auto g = wd != 0.0f ? add(g_in, mul_scalar(p, wd)) : g_in;
        std::shared_ptr<Tensor> dir = g;
        if (p->ndim() == 2) {
            int64_t rows = p->shape[0], cols = p->shape[1];
            if (!s.buffers[1]) {
                s.buffers[1] = mul_scalar(eye(rows, -1, p->device), eps);
                s.buffers[2] = mul_scalar(eye(cols, -1, p->device), eps);
            }
            auto gt = transpose(g, 0, 1);
            assign(s.buffers[1], add(s.buffers[1], matmul(g, gt)));
            assign(s.buffers[2], add(s.buffers[2], matmul(gt, g)));
            if (!s.buffers[3] || (s.step - 1) % every == 0) {
                s.buffers[3] = inverse_root(s.buffers[1], eps);
                s.buffers[4] = inverse_root(s.buffers[2], eps);
            }
            auto pre = matmul(matmul(s.buffers[3], g), s.buffers[4]);
            float gn = norm_of(g), pn = norm_of(pre);
            dir = pn > 0.0f ? mul_scalar(pre, gn / pn) : g;
        }
        s.buffer(0, p);
        auto& buf = s.buffers[0];
        assign(buf, add(mul_scalar(buf, momentum), dir));
        ops::add_inplace(*p, *mul_scalar(buf, -lr));
    }
};

// SOAP (Vyas et al., 2024): Adam run in the eigenbasis of Shampoo's preconditioner. Matrices keep
// exponential averages L of g g^T and R of g^T g, whose eigenvectors QL, QR are refreshed every `every`
// steps; the gradient is rotated into that basis, Adam's update is formed there and rotated back. The second
// moment is carried into each new basis by the squared overlap of old and new eigenvectors. Other shapes
// get plain AdamW. Weight decay is decoupled.
class SOAP : public Optimizer {
    DG_OPTIMIZER("SOAP", "exp_avg", "exp_avg_sq", "left_stats", "right_stats", "left_basis", "right_basis")
    float beta1, beta2, shampoo_beta, eps;
    int64_t every;
    explicit SOAP(float lr = 3e-3f, float beta1 = 0.95f, float beta2 = 0.95f, float weight_decay = 0.01f, int64_t every = 10,
                  float shampoo_beta = -1.0f, float eps = 1e-8f)
        : Optimizer(lr, weight_decay), beta1(beta1), beta2(beta2), shampoo_beta(shampoo_beta < 0.0f ? beta2 : shampoo_beta), eps(eps), every(every) {
        if (every < 1) throw std::invalid_argument("SOAP: every must be at least 1");
    }

protected:
    void update(const std::shared_ptr<Tensor>& p, const std::shared_ptr<Tensor>& g, State& s, float lr, float wd) override {
        using namespace research_detail;
        NoGradGuard no_grad;
        if (wd != 0.0f) ops::add_inplace(*p, *mul_scalar(p, -lr * wd));
        s.buffer(0, p);
        assign(s.buffers[0], add(mul_scalar(s.buffers[0], beta1), mul_scalar(g, 1.0f - beta1)));
        bool matrix = p->ndim() == 2;
        if (matrix) {
            int64_t rows = p->shape[0], cols = p->shape[1];
            auto gt = transpose(g, 0, 1);
            if (!s.buffers[2]) {
                s.buffers[2] = op_detail::filled({rows, rows}, p->device, 0.0f);
                s.buffers[3] = op_detail::filled({cols, cols}, p->device, 0.0f);
            }
            assign(s.buffers[2], add(mul_scalar(s.buffers[2], shampoo_beta), mul_scalar(matmul(g, gt), 1.0f - shampoo_beta)));
            assign(s.buffers[3], add(mul_scalar(s.buffers[3], shampoo_beta), mul_scalar(matmul(gt, g), 1.0f - shampoo_beta)));
            if (!s.buffers[4] || (s.step - 1) % every == 0) {
                auto ql = linalg::eigh(s.buffers[2]).second, qr = linalg::eigh(s.buffers[3]).second;
                if (s.buffers[4] && s.buffers[1]) {
                    // v in the new basis: sum over old coordinates weighted by squared overlaps
                    auto pl = square(matmul(transpose(ql, 0, 1), s.buffers[4]));
                    auto pr = square(matmul(transpose(qr, 0, 1), s.buffers[5]));
                    s.buffers[1] = matmul(matmul(pl, s.buffers[1]), transpose(pr, 0, 1));
                }
                s.buffers[4] = ql;
                s.buffers[5] = qr;
            }
        }
        auto rotate = [&](const std::shared_ptr<Tensor>& x) { return matrix ? matmul(matmul(transpose(s.buffers[4], 0, 1), x), s.buffers[5]) : x; };
        auto unrotate = [&](const std::shared_ptr<Tensor>& x) { return matrix ? matmul(matmul(s.buffers[4], x), transpose(s.buffers[5], 0, 1)) : x; };
        auto g_rot = rotate(g), m_rot = rotate(s.buffers[0]);
        if (!s.buffers[1]) s.buffers[1] = op_detail::filled(g_rot->shape, p->device, 0.0f);
        assign(s.buffers[1], add(mul_scalar(s.buffers[1], beta2), mul_scalar(square(g_rot), 1.0f - beta2)));
        float c1 = 1.0f - std::pow(beta1, (float)s.step), c2 = 1.0f - std::pow(beta2, (float)s.step);
        auto step_rot = div(mul_scalar(m_rot, 1.0f / c1), add_scalar(sqrt(mul_scalar(s.buffers[1], 1.0f / c2)), eps));
        ops::add_inplace(*p, *mul_scalar(unrotate(step_rot), -lr));
    }
};

#undef DG_OPTIMIZER

// ---------------------------------------------------------------------------------------------
// Schedules
// ---------------------------------------------------------------------------------------------

// Several schedules at once: the rate is base_lr times each schedule's factor (its rate / its base_lr)
class ChainedScheduler : public LRScheduler {
public:
    std::vector<std::shared_ptr<LRScheduler>> schedules;
    explicit ChainedScheduler(std::vector<std::shared_ptr<LRScheduler>> schedules)
        : LRScheduler(schedules.at(0)->base_lr), schedules(std::move(schedules)) {}
    float lr_at(int64_t s) const override {
        float lr = base_lr;
        for (const auto& sch : schedules) lr *= sch->base_lr != 0.0f ? sch->lr_at(s) / sch->base_lr : 0.0f;
        return lr;
    }
};

// Linear warmup from 0 over warmup steps, then cosine decay to min_lr at total steps (and min_lr after):
// the usual LLM schedule
class WarmupCosineLR : public LRScheduler {
public:
    int64_t warmup, total;
    float min_lr;
    WarmupCosineLR(float base_lr, int64_t warmup, int64_t total, float min_lr = 0.0f)
        : LRScheduler(base_lr), warmup(warmup), total(total), min_lr(min_lr) {
        if (total <= warmup) throw std::invalid_argument("WarmupCosineLR: total must exceed warmup");
    }
    float lr_at(int64_t s) const override {
        if (s < warmup) return base_lr * (float)(s + 1) / (float)warmup;
        if (s >= total) return min_lr;
        double progress = (double)(s - warmup) / (double)(total - warmup);
        return min_lr + (base_lr - min_lr) * 0.5f * (1.0f + (float)std::cos(3.14159265358979323846 * progress));
    }
};
// Warmup, a constant plateau, then linear decay over the last `decay` steps (warmup-stable-decay, "WSD")
class WarmupStableDecayLR : public LRScheduler {
public:
    int64_t warmup, total, decay;
    float min_lr;
    WarmupStableDecayLR(float base_lr, int64_t warmup, int64_t total, int64_t decay, float min_lr = 0.0f)
        : LRScheduler(base_lr), warmup(warmup), total(total), decay(decay), min_lr(min_lr) {
        if (warmup + decay > total) throw std::invalid_argument("WarmupStableDecayLR: warmup + decay exceed total");
    }
    float lr_at(int64_t s) const override {
        if (s < warmup) return base_lr * (float)(s + 1) / (float)warmup;
        if (s >= total) return min_lr;
        int64_t start = total - decay;
        if (s < start) return base_lr;
        float f = (float)(s - start) / (float)std::max<int64_t>(decay, 1);
        return base_lr + (min_lr - base_lr) * f;
    }
};

}  // namespace optim
