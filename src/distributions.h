#pragma once
// Probability distributions (torch.distributions): log_prob, sampling, entropy, moments and KL
// divergences, batched by broadcasting the parameters. sample() draws without a graph; rsample() is the
// reparameterized draw gradients flow through, and throws for distributions without one.

#include "functional.h"
#include "linalg/linalg.h"

#include <limits>
#include <memory>
#include <random>

namespace distributions {

constexpr float kHalfLog2Pi = 0.91893853320467274f;

class Distribution {
public:
    virtual ~Distribution() = default;
    virtual TensorPtr log_prob(const TensorPtr& x) const = 0;
    // Draws of shape sample_shape + the parameters' broadcast shape
    virtual TensorPtr rsample(const std::vector<int64_t>& sample_shape = {}) const {
        (void)sample_shape;
        throw std::runtime_error("this distribution has no reparameterized sampler; use sample() (e.g. with a score-function gradient)");
    }
    virtual TensorPtr sample(const std::vector<int64_t>& sample_shape = {}) const {
        NoGradGuard no_grad;
        return rsample(sample_shape);
    }
    virtual TensorPtr entropy() const { throw std::runtime_error("entropy is not available for this distribution"); }
    virtual TensorPtr mean() const { throw std::runtime_error("mean is not available for this distribution"); }
    virtual TensorPtr variance() const { throw std::runtime_error("variance is not available for this distribution"); }
    TensorPtr stddev() const { return sqrt(variance()); }

protected:
    // The shape of a batch of draws, and parameters broadcast to a common shape
    static std::vector<int64_t> join(std::vector<int64_t> a, const std::vector<int64_t>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    }
    static TensorPtr widen(const TensorPtr& t, const std::vector<int64_t>& shape) { return contiguous(expand(t, shape)); }
};

class Normal : public Distribution {
public:
    TensorPtr loc, scale;
    Normal(const TensorPtr& loc_in, const TensorPtr& scale_in) {
        auto shape = op_detail::broadcast_shapes(loc_in->shape, scale_in->shape, "Normal");
        loc = widen(loc_in, shape);
        scale = widen(scale_in, shape);
    }
    TensorPtr log_prob(const TensorPtr& x) const override {
        auto z = div(sub(x, loc), scale);
        return sub_scalar(sub(mul_scalar(square(z), -0.5f), log(scale)), kHalfLog2Pi);
    }
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override { return add(mul(normal(join(s, loc->shape), 0.0f, 1.0f, loc->device), scale), loc); }
    TensorPtr entropy() const override { return add_scalar(log(scale), 0.5f + kHalfLog2Pi); }
    TensorPtr mean() const override { return loc; }
    TensorPtr variance() const override { return square(scale); }
    TensorPtr cdf(const TensorPtr& x) const { return mul_scalar(erfc(mul_scalar(div(sub(x, loc), scale), -0.70710678118654752f)), 0.5f); }
    TensorPtr icdf(const TensorPtr& p) const { return add(loc, mul(scale, mul_scalar(erfinv(sub_scalar(mul_scalar(p, 2.0f), 1.0f)), 1.41421356237309505f))); }
};
// exp of a Normal
class LogNormal : public Distribution {
public:
    Normal base;
    LogNormal(const TensorPtr& loc, const TensorPtr& scale) : base(loc, scale) {}
    TensorPtr log_prob(const TensorPtr& x) const override { return sub(base.log_prob(log(x)), log(x)); }
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override { return exp(base.rsample(s)); }
    TensorPtr entropy() const override { return add(base.entropy(), base.loc); }
    TensorPtr mean() const override { return exp(add(base.loc, mul_scalar(square(base.scale), 0.5f))); }
    TensorPtr variance() const override {
        auto v = square(base.scale);
        return mul(expm1(v), exp(add(mul_scalar(base.loc, 2.0f), v)));
    }
};
class HalfNormal : public Distribution {
public:
    Normal base;
    explicit HalfNormal(const TensorPtr& scale) : base(zeros_like(scale), scale) {}
    TensorPtr log_prob(const TensorPtr& x) const override {
        return where(ge(x, 0.0f), add_scalar(base.log_prob(x), 0.69314718055994531f), -std::numeric_limits<float>::infinity());
    }
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override { return abs(base.rsample(s)); }
    TensorPtr entropy() const override { return sub_scalar(base.entropy(), 0.69314718055994531f); }
    TensorPtr mean() const override { return mul_scalar(base.scale, 0.79788456080286536f); }
    TensorPtr variance() const override { return mul_scalar(square(base.scale), 1.0f - 0.63661977236758134f); }
};

class Uniform : public Distribution {
public:
    TensorPtr low, high;
    Uniform(const TensorPtr& low_in, const TensorPtr& high_in) {
        auto shape = op_detail::broadcast_shapes(low_in->shape, high_in->shape, "Uniform");
        low = widen(low_in, shape);
        high = widen(high_in, shape);
    }
    TensorPtr log_prob(const TensorPtr& x) const override {
        return where(logical_and(ge(x, low), lt(x, high)), neg(log(sub(high, low))), -std::numeric_limits<float>::infinity());
    }
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override { return add(mul(rand(join(s, low->shape), low->device), sub(high, low)), low); }
    TensorPtr entropy() const override { return log(sub(high, low)); }
    TensorPtr mean() const override { return mul_scalar(add(low, high), 0.5f); }
    TensorPtr variance() const override { return div_scalar(square(sub(high, low)), 12.0f); }
};

class Exponential : public Distribution {
public:
    TensorPtr rate;
    explicit Exponential(const TensorPtr& rate) : rate(rate) {}
    TensorPtr log_prob(const TensorPtr& x) const override { return sub(log(rate), mul(x, rate)); }
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override { return div(neg(log1p(neg(rand(join(s, rate->shape), rate->device)))), rate); }
    TensorPtr entropy() const override { return rsub_scalar(1.0f, log(rate)); }
    TensorPtr mean() const override { return reciprocal(rate); }
    TensorPtr variance() const override { return reciprocal(square(rate)); }
};
class Laplace : public Distribution {
public:
    TensorPtr loc, scale;
    Laplace(const TensorPtr& loc_in, const TensorPtr& scale_in) {
        auto shape = op_detail::broadcast_shapes(loc_in->shape, scale_in->shape, "Laplace");
        loc = widen(loc_in, shape);
        scale = widen(scale_in, shape);
    }
    TensorPtr log_prob(const TensorPtr& x) const override { return neg(add(div(abs(sub(x, loc)), scale), log(mul_scalar(scale, 2.0f)))); }
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override {
        auto u = clamp(uniform(join(s, loc->shape), -1.0f, 1.0f, loc->device), -0.9999999f, 0.9999999f);
        auto noise = neg(mul(sign(u), log1p(neg(abs(u)))));
        return add(loc, mul(scale, noise));
    }
    TensorPtr entropy() const override { return add_scalar(log(mul_scalar(scale, 2.0f)), 1.0f); }
    TensorPtr mean() const override { return loc; }
    TensorPtr variance() const override { return mul_scalar(square(scale), 2.0f); }
};
class Cauchy : public Distribution {
public:
    TensorPtr loc, scale;
    Cauchy(const TensorPtr& loc_in, const TensorPtr& scale_in) {
        auto shape = op_detail::broadcast_shapes(loc_in->shape, scale_in->shape, "Cauchy");
        loc = widen(loc_in, shape);
        scale = widen(scale_in, shape);
    }
    TensorPtr log_prob(const TensorPtr& x) const override {
        return neg(add_scalar(add(log(scale), log1p(square(div(sub(x, loc), scale)))), 1.14472988584940017f));
    }
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override {
        auto u = sub_scalar(rand(join(s, loc->shape), loc->device), 0.5f);
        return add(loc, mul(scale, tan(mul_scalar(u, 3.14159265f))));
    }
    TensorPtr entropy() const override { return add_scalar(log(scale), 2.53102424696929079f); }
};
class Gumbel : public Distribution {
public:
    TensorPtr loc, scale;
    Gumbel(const TensorPtr& loc_in, const TensorPtr& scale_in) {
        auto shape = op_detail::broadcast_shapes(loc_in->shape, scale_in->shape, "Gumbel");
        loc = widen(loc_in, shape);
        scale = widen(scale_in, shape);
    }
    TensorPtr log_prob(const TensorPtr& x) const override {
        auto z = div(sub(x, loc), scale);
        return neg(add(add(z, exp(neg(z))), log(scale)));
    }
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override {
        return add(loc, mul(scale, gumbel_like(op_detail::empty(join(s, loc->shape), loc->device))));
    }
    TensorPtr entropy() const override { return add_scalar(log(scale), 1.57721566490153286f); }
    TensorPtr mean() const override { return add(loc, mul_scalar(scale, 0.57721566490153286f)); }
    TensorPtr variance() const override { return mul_scalar(square(scale), 1.64493406684822644f); }
};

namespace detail {
// Gamma(shape, 1) draws by Marsaglia and Tsang (2000), on the host
inline TensorPtr gamma_draws(const TensorPtr& concentration, const std::vector<int64_t>& shape) {
    auto a = contiguous(expand(concentration->detach(), shape))->to_vector();
    std::mt19937_64 rng((uint64_t)random_state().seed * 0x9e3779b97f4a7c15ULL + next_random_stream());
    for (auto& v : a) {
        std::gamma_distribution<double> g((double)v, 1.0);
        v = (float)std::max(g(rng), 1e-37);
    }
    return op_detail::from_values(a, shape, concentration->device);
}
}  // namespace detail

class Gamma : public Distribution {
public:
    TensorPtr concentration, rate;
    Gamma(const TensorPtr& c, const TensorPtr& r) {
        auto shape = op_detail::broadcast_shapes(c->shape, r->shape, "Gamma");
        concentration = widen(c, shape);
        rate = widen(r, shape);
    }
    TensorPtr log_prob(const TensorPtr& x) const override {
        auto t = add(mul(concentration, log(rate)), mul(sub_scalar(concentration, 1.0f), log(x)));
        return sub(sub(t, mul(rate, x)), lgamma(concentration));
    }
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        NoGradGuard no_grad;
        return div(detail::gamma_draws(concentration, join(s, concentration->shape)), rate);
    }
    TensorPtr entropy() const override {
        return add(add(sub(concentration, log(rate)), lgamma(concentration)), mul(rsub_scalar(1.0f, concentration), digamma(concentration)));
    }
    TensorPtr mean() const override { return div(concentration, rate); }
    TensorPtr variance() const override { return div(concentration, square(rate)); }
};
class Chi2 : public Gamma {
public:
    explicit Chi2(const TensorPtr& df) : Gamma(mul_scalar(df, 0.5f), full_like(df->detach(), 0.5f)) {}
};
class Beta : public Distribution {
public:
    TensorPtr a, b;
    Beta(const TensorPtr& a_in, const TensorPtr& b_in) {
        auto shape = op_detail::broadcast_shapes(a_in->shape, b_in->shape, "Beta");
        a = widen(a_in, shape);
        b = widen(b_in, shape);
    }
    static TensorPtr log_beta(const TensorPtr& a, const TensorPtr& b) { return sub(add(lgamma(a), lgamma(b)), lgamma(add(a, b))); }
    TensorPtr log_prob(const TensorPtr& x) const override {
        return sub(add(mul(sub_scalar(a, 1.0f), log(x)), mul(sub_scalar(b, 1.0f), log1p(neg(x)))), log_beta(a, b));
    }
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        NoGradGuard no_grad;
        auto shape = join(s, a->shape);
        auto x = detail::gamma_draws(a, shape), y = detail::gamma_draws(b, shape);
        return div(x, add(x, y));
    }
    TensorPtr entropy() const override {
        auto total = add(a, b);
        auto t = sub(log_beta(a, b), add(mul(sub_scalar(a, 1.0f), digamma(a)), mul(sub_scalar(b, 1.0f), digamma(b))));
        return add(t, mul(sub_scalar(total, 2.0f), digamma(total)));
    }
    TensorPtr mean() const override { return div(a, add(a, b)); }
    TensorPtr variance() const override {
        auto total = add(a, b);
        return div(mul(a, b), mul(square(total), add_scalar(total, 1.0f)));
    }
};
// Over the last dimension
class Dirichlet : public Distribution {
public:
    TensorPtr concentration;
    explicit Dirichlet(const TensorPtr& concentration) : concentration(concentration) {}
    TensorPtr log_prob(const TensorPtr& x) const override {
        auto c = concentration;
        auto t = sum(mul(sub_scalar(c, 1.0f), log(x)), -1, false);
        return sub(add(t, lgamma(sum(c, -1, false))), sum(lgamma(c), -1, false));
    }
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        NoGradGuard no_grad;
        auto g = detail::gamma_draws(concentration, join(s, concentration->shape));
        return div(g, sum(g, -1, true));
    }
    TensorPtr mean() const override { return div(concentration, sum(concentration, -1, true)); }
    TensorPtr entropy() const override {
        auto c = concentration;
        auto total = sum(c, -1, false);
        auto log_b = sub(sum(lgamma(c), -1, false), lgamma(total));
        auto k = (float)c->shape.back();
        return sub(add(log_b, mul(sub_scalar(total, k), digamma(total))), sum(mul(sub_scalar(c, 1.0f), digamma(c)), -1, false));
    }
};
class StudentT : public Distribution {
public:
    TensorPtr df, loc, scale;
    StudentT(const TensorPtr& df_in, const TensorPtr& loc_in, const TensorPtr& scale_in) {
        auto shape = op_detail::broadcast_shapes(op_detail::broadcast_shapes(df_in->shape, loc_in->shape, "StudentT"), scale_in->shape, "StudentT");
        df = widen(df_in, shape);
        loc = widen(loc_in, shape);
        scale = widen(scale_in, shape);
    }
    TensorPtr log_prob(const TensorPtr& x) const override {
        auto z = div(sub(x, loc), scale);
        auto half = mul_scalar(add_scalar(df, 1.0f), 0.5f);
        auto norm_const = sub(sub(lgamma(half), lgamma(mul_scalar(df, 0.5f))), add(mul_scalar(log(mul_scalar(df, 3.14159265358979f)), 0.5f), log(scale)));
        return sub(norm_const, mul(half, log1p(div(square(z), df))));
    }
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        NoGradGuard no_grad;
        auto shape = join(s, df->shape);
        auto chi = mul_scalar(detail::gamma_draws(mul_scalar(df, 0.5f), shape), 2.0f);
        return add(loc, mul(scale, mul(normal(shape, 0.0f, 1.0f, df->device), rsqrt(div(chi, df)))));
    }
    TensorPtr mean() const override { return where(gt(df, 1.0f), loc, std::numeric_limits<float>::quiet_NaN()); }
    // scale^2 df / (df - 2) past 2, infinite on (1, 2], undefined below
    TensorPtr variance() const override {
        auto finite = div(mul(square(scale), df), sub_scalar(df, 2.0f));
        auto above_one = where(gt(df, 1.0f), full_like(df->detach(), std::numeric_limits<float>::infinity()), std::numeric_limits<float>::quiet_NaN());
        return where(gt(df, 2.0f), finite, above_one);
    }
    // (df + 1) / 2 (digamma((df + 1) / 2) - digamma(df / 2)) + log(sqrt(df) B(df / 2, 1 / 2)) + log(scale)
    TensorPtr entropy() const override {
        auto half = mul_scalar(df, 0.5f), up = mul_scalar(add_scalar(df, 1.0f), 0.5f);
        auto log_beta = sub(add_scalar(lgamma(half), 0.57236494292470009f), lgamma(up));  // lgamma(1/2) = log(pi) / 2
        auto t = mul(up, sub(digamma(up), digamma(half)));
        return add(add(t, add(mul_scalar(log(df), 0.5f), log_beta)), log(scale));
    }
};

class Bernoulli : public Distribution {
public:
    TensorPtr logits;
    // From logits; with from_probs, from probabilities
    explicit Bernoulli(const TensorPtr& p, bool from_probs = false) : logits(from_probs ? logit(p, 1e-7f) : p) {}
    TensorPtr probs() const { return sigmoid(logits); }
    TensorPtr log_prob(const TensorPtr& x) const override { return neg(add(mul(rsub_scalar(1.0f, x), logits), softplus(neg(logits)))); }
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        NoGradGuard no_grad;
        return bernoulli(contiguous(expand(probs(), join(s, logits->shape))));
    }
    TensorPtr entropy() const override { return add(mul(rsub_scalar(1.0f, probs()), logits), softplus(neg(logits))); }
    TensorPtr mean() const override { return probs(); }
    TensorPtr variance() const override {
        auto p = probs();
        return mul(p, rsub_scalar(1.0f, p));
    }
};
// Class indices under logits [..., classes]
class Categorical : public Distribution {
public:
    TensorPtr logits;  // normalized: log-probabilities
    explicit Categorical(const TensorPtr& values, bool from_probs = false)
        : logits(from_probs ? sub(log(clamp_min(values, 1e-38f)), log(sum(values, -1, true))) : log_softmax(values, -1)) {}
    TensorPtr probs() const { return exp(logits); }
    TensorPtr log_prob(const TensorPtr& index) const override {
        auto shape = index->shape;
        shape.push_back(logits->shape.back());
        return squeeze(gather(expand(logits, shape), -1, unsqueeze(index, -1)), -1);
    }
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        NoGradGuard no_grad;
        // Gumbel-max: the argmax of logits + Gumbel noise is a draw
        auto l = contiguous(expand(logits->detach(), join(s, logits->shape)));
        return argmax(add(l, gumbel_like(l)), -1, false);
    }
    TensorPtr entropy() const override { return neg(sum(mul(probs(), logits), -1, false)); }
    TensorPtr mode() const { return argmax(logits, -1, false); }
};
class OneHotCategorical : public Distribution {
public:
    Categorical base;
    explicit OneHotCategorical(const TensorPtr& values, bool from_probs = false) : base(values, from_probs) {}
    TensorPtr log_prob(const TensorPtr& x) const override { return sum(mul(x, base.logits), -1, false); }
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        NoGradGuard no_grad;
        auto i = unsqueeze(base.sample(s), -1);
        auto shape = join(s, base.logits->shape);
        return scatter(op_detail::filled(shape, i->device, 0.0f), -1, i, 1.0f);
    }
    // Straight-through: one-hot values with the probabilities' gradient
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override {
        auto p = base.probs();
        return add(sample(s), sub(p, p->detach()));
    }
    TensorPtr entropy() const override { return base.entropy(); }
    TensorPtr mean() const override { return base.probs(); }
    TensorPtr variance() const override {
        auto p = base.probs();
        return mul(p, rsub_scalar(1.0f, p));
    }
};
class Poisson : public Distribution {
public:
    TensorPtr rate;
    explicit Poisson(const TensorPtr& rate) : rate(rate) {}
    TensorPtr log_prob(const TensorPtr& x) const override { return sub(sub(xlogy(x, rate), rate), lgamma(add_scalar(x, 1.0f))); }
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        auto shape = join(s, rate->shape);
        auto v = contiguous(expand(rate->detach(), shape))->to_vector();
        std::mt19937_64 rng((uint64_t)random_state().seed * 0x9e3779b97f4a7c15ULL + next_random_stream());
        for (auto& r : v) r = r > 0.0f ? (float)std::poisson_distribution<int64_t>((double)r)(rng) : 0.0f;
        return op_detail::from_values(v, shape, rate->device);
    }
    TensorPtr mean() const override { return rate; }
    TensorPtr variance() const override { return rate; }
};
// Failures before the first success
class Geometric : public Distribution {
public:
    TensorPtr probs;
    explicit Geometric(const TensorPtr& probs) : probs(probs) {}
    TensorPtr log_prob(const TensorPtr& k) const override { return add(mul(k, log1p(neg(probs))), log(probs)); }
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        NoGradGuard no_grad;
        auto u = clamp_min(rand(join(s, probs->shape), probs->device), 1e-12f);
        return floor(div(log(u), log1p(neg(probs))));
    }
    TensorPtr mean() const override { return sub_scalar(reciprocal(probs), 1.0f); }
    TensorPtr variance() const override { return div(rsub_scalar(1.0f, probs), square(probs)); }
};
class Binomial : public Distribution {
public:
    int64_t trials;
    Bernoulli base;
    Binomial(int64_t trials, const TensorPtr& p, bool from_probs = false) : trials(trials), base(p, from_probs) {}
    TensorPtr log_prob(const TensorPtr& k) const override {
        float n = (float)trials;
        auto choose = sub(rsub_scalar(std::lgamma(n + 1.0f), lgamma(add_scalar(k, 1.0f))), lgamma(rsub_scalar(n + 1.0f, k)));
        return add(choose, sub(mul(k, base.logits), mul_scalar(softplus(base.logits), n)));
    }
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        NoGradGuard no_grad;
        auto shape = join(s, base.logits->shape);
        auto p = contiguous(expand(base.probs(), shape))->to_vector();
        std::mt19937_64 rng((uint64_t)random_state().seed * 0x9e3779b97f4a7c15ULL + next_random_stream());
        for (auto& v : p) v = (float)std::binomial_distribution<int64_t>(trials, std::min(1.0, std::max(0.0, (double)v)))(rng);
        return op_detail::from_values(p, shape, base.logits->device);
    }
    TensorPtr mean() const override { return mul_scalar(base.probs(), (float)trials); }
    TensorPtr variance() const override { return mul_scalar(base.variance(), (float)trials); }
};

// Mean [..., n] and lower-triangular scale L [..., n, n] (covariance L L^T)
class MultivariateNormal : public Distribution {
public:
    TensorPtr loc, scale_tril;
    MultivariateNormal(const TensorPtr& loc, const TensorPtr& scale_tril) : loc(loc), scale_tril(scale_tril) {}
    static MultivariateNormal from_covariance(const TensorPtr& loc, const TensorPtr& covariance) { return MultivariateNormal(loc, linalg::cholesky(covariance)); }
    TensorPtr log_prob(const TensorPtr& x) const override {
        auto d = unsqueeze(sub(x, loc), -1);
        auto l_shape = std::vector<int64_t>(d->shape.begin(), d->shape.end() - 2);
        l_shape.push_back(loc->shape.back());
        l_shape.push_back(loc->shape.back());
        auto z = squeeze(linalg::solve_triangular(contiguous(expand(scale_tril, l_shape)), d, false), -1);
        float n = (float)loc->shape.back();
        auto half_logdet = sum(log(diagonal(scale_tril, 0, -2, -1)), -1, false);
        return sub_scalar(sub(mul_scalar(sum(square(z), -1, false), -0.5f), half_logdet), n * kHalfLog2Pi);
    }
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override {
        auto z = normal(join(s, loc->shape), 0.0f, 1.0f, loc->device);
        return add(squeeze(matmul(scale_tril, unsqueeze(z, -1)), -1), loc);
    }
    TensorPtr entropy() const override {
        float n = (float)loc->shape.back();
        return add_scalar(sum(log(diagonal(scale_tril, 0, -2, -1)), -1, false), n * (0.5f + kHalfLog2Pi));
    }
    TensorPtr mean() const override { return loc; }
};

// ---------------------------------------------------------------------------------------------
// More continuous distributions
// ---------------------------------------------------------------------------------------------

namespace detail {
// Uniform draws on (0, 1), never exactly 0 or 1
inline TensorPtr open_unit(const std::vector<int64_t>& shape, Device device) { return clamp(rand(shape, device), 1e-7f, 1.0f - 1e-7f); }
}  // namespace detail

class Weibull : public Distribution {
public:
    TensorPtr scale, concentration;
    Weibull(const TensorPtr& scale_in, const TensorPtr& concentration_in) {
        auto shape = op_detail::broadcast_shapes(scale_in->shape, concentration_in->shape, "Weibull");
        scale = widen(scale_in, shape);
        concentration = widen(concentration_in, shape);
    }
    TensorPtr log_prob(const TensorPtr& x) const override {
        auto z = div(x, scale);
        return sub(add(log(div(concentration, scale)), mul(sub_scalar(concentration, 1.0f), log(z))), pow(z, concentration));
    }
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override {
        auto u = detail::open_unit(join(s, scale->shape), scale->device);
        return mul(scale, pow(neg(log1p(neg(u))), reciprocal(concentration)));
    }
    TensorPtr mean() const override { return mul(scale, exp(lgamma(add_scalar(reciprocal(concentration), 1.0f)))); }
    TensorPtr variance() const override {
        auto g1 = exp(lgamma(add_scalar(reciprocal(concentration), 1.0f)));
        auto g2 = exp(lgamma(add_scalar(mul_scalar(reciprocal(concentration), 2.0f), 1.0f)));
        return mul(square(scale), sub(g2, square(g1)));
    }
    TensorPtr entropy() const override {
        const float euler = 0.57721566490153286f;
        return add_scalar(add(mul_scalar(rsub_scalar(1.0f, reciprocal(concentration)), euler), log(div(scale, concentration))), 1.0f);
    }
};
// Power law above scale, with tail index alpha
class Pareto : public Distribution {
public:
    TensorPtr scale, alpha;
    Pareto(const TensorPtr& scale_in, const TensorPtr& alpha_in) {
        auto shape = op_detail::broadcast_shapes(scale_in->shape, alpha_in->shape, "Pareto");
        scale = widen(scale_in, shape);
        alpha = widen(alpha_in, shape);
    }
    TensorPtr log_prob(const TensorPtr& x) const override {
        auto lp = sub(add(log(alpha), mul(alpha, log(scale))), mul(add_scalar(alpha, 1.0f), log(x)));
        return where(lt(x, scale), -std::numeric_limits<float>::infinity(), lp);
    }
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override {
        auto u = detail::open_unit(join(s, scale->shape), scale->device);
        return mul(scale, exp(div(neg(log(u)), alpha)));
    }
    TensorPtr mean() const override {
        auto m = div(mul(alpha, scale), sub_scalar(alpha, 1.0f));
        return where(le(alpha, 1.0f), std::numeric_limits<float>::infinity(), m);
    }
    TensorPtr variance() const override {
        auto v = div(mul(square(scale), alpha), mul(square(sub_scalar(alpha, 1.0f)), sub_scalar(alpha, 2.0f)));
        return where(le(alpha, 2.0f), std::numeric_limits<float>::infinity(), v);
    }
    TensorPtr entropy() const override { return add(add_scalar(log(div(scale, alpha)), 1.0f), reciprocal(alpha)); }
};
// On (0, 1), like Beta but with a closed-form inverse CDF
class Kumaraswamy : public Distribution {
public:
    TensorPtr a, b;
    Kumaraswamy(const TensorPtr& a_in, const TensorPtr& b_in) {
        auto shape = op_detail::broadcast_shapes(a_in->shape, b_in->shape, "Kumaraswamy");
        a = widen(a_in, shape);
        b = widen(b_in, shape);
    }
    TensorPtr log_prob(const TensorPtr& x) const override {
        auto t = add(log(mul(a, b)), mul(sub_scalar(a, 1.0f), log(x)));
        return add(t, mul(sub_scalar(b, 1.0f), log1p(neg(pow(x, a)))));
    }
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override {
        auto u = detail::open_unit(join(s, a->shape), a->device);
        return pow(neg(expm1(div(log1p(neg(u)), b))), reciprocal(a));
    }
    // n-th raw moment: b B(1 + n/a, b)
    TensorPtr moment(float n) const {
        auto t = add_scalar(mul_scalar(reciprocal(a), n), 1.0f);
        return mul(b, exp(sub(add(lgamma(t), lgamma(b)), lgamma(add(t, b)))));
    }
    TensorPtr mean() const override { return moment(1.0f); }
    TensorPtr variance() const override { return sub(moment(2.0f), square(moment(1.0f))); }
};
// On the circle: angles near loc, concentrated by concentration (kappa)
class VonMises : public Distribution {
public:
    TensorPtr loc, concentration;
    VonMises(const TensorPtr& loc_in, const TensorPtr& concentration_in) {
        auto shape = op_detail::broadcast_shapes(loc_in->shape, concentration_in->shape, "VonMises");
        loc = widen(loc_in, shape);
        concentration = widen(concentration_in, shape);
    }
    // log(2 pi I0(kappa)), stable for large kappa through the scaled Bessel function
    TensorPtr log_normalizer() const { return add_scalar(add(log(i0e(concentration)), concentration), 1.8378770664093453f); }
    TensorPtr log_prob(const TensorPtr& x) const override { return sub(mul(concentration, cos(sub(x, loc))), log_normalizer()); }
    // Best and Fisher's (1979) rejection sampler, on the host
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        NoGradGuard no_grad;
        auto shape = join(s, loc->shape);
        auto mu = contiguous(expand(loc->detach(), shape))->to_vector();
        auto k = contiguous(expand(concentration->detach(), shape))->to_vector();
        std::mt19937_64 rng((uint64_t)random_state().seed * 0x9e3779b97f4a7c15ULL + next_random_stream());
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        const double pi = 3.14159265358979323846;
        std::vector<float> out(mu.size());
        for (size_t i = 0; i < out.size(); ++i) {
            double kappa = k[i];
            if (kappa < 1e-6) {
                out[i] = (float)(mu[i] + pi * (2.0 * unit(rng) - 1.0));
                continue;
            }
            double tau = 1.0 + std::sqrt(1.0 + 4.0 * kappa * kappa);
            double rho = (tau - std::sqrt(2.0 * tau)) / (2.0 * kappa), r = (1.0 + rho * rho) / (2.0 * rho), f = 0.0;
            for (int tries = 0; tries < 1000; ++tries) {
                double z = std::cos(pi * unit(rng));
                f = (1.0 + r * z) / (r + z);
                double c = kappa * (r - f), u2 = unit(rng);
                if (c * (2.0 - c) - u2 > 0.0 || std::log(c / u2) + 1.0 - c >= 0.0) break;
            }
            double theta = std::acos(std::max(-1.0, std::min(1.0, f)));
            if (unit(rng) < 0.5) theta = -theta;
            double a = std::fmod(mu[i] + theta + pi, 2.0 * pi);
            out[i] = (float)((a < 0 ? a + 2.0 * pi : a) - pi);
        }
        return op_detail::from_values(out, shape, loc->device);
    }
    TensorPtr mean() const override { return loc; }
    // Circular variance 1 - I1(kappa) / I0(kappa)
    TensorPtr variance() const override { return rsub_scalar(1.0f, div(i1e(concentration), i0e(concentration))); }
};
// Ratio of two scaled chi-squares (the F distribution)
class FisherSnedecor : public Distribution {
public:
    TensorPtr df1, df2;
    FisherSnedecor(const TensorPtr& d1, const TensorPtr& d2) {
        auto shape = op_detail::broadcast_shapes(d1->shape, d2->shape, "FisherSnedecor");
        df1 = widen(d1, shape);
        df2 = widen(d2, shape);
    }
    TensorPtr log_prob(const TensorPtr& x) const override {
        auto h1 = mul_scalar(df1, 0.5f), h2 = mul_scalar(df2, 0.5f), hs = add(h1, h2);
        auto lbeta = sub(add(lgamma(h1), lgamma(h2)), lgamma(hs));
        auto t = add(mul(h1, log(div(df1, df2))), mul(sub_scalar(h1, 1.0f), log(x)));
        return sub(sub(t, mul(hs, log1p(div(mul(df1, x), df2)))), lbeta);
    }
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        NoGradGuard no_grad;
        auto shape = join(s, df1->shape);
        auto x1 = div(detail::gamma_draws(mul_scalar(df1, 0.5f), shape), mul_scalar(df1, 0.5f));
        auto x2 = div(detail::gamma_draws(mul_scalar(df2, 0.5f), shape), mul_scalar(df2, 0.5f));
        return div(x1, x2);
    }
    TensorPtr mean() const override { return where(gt(df2, 2.0f), div(df2, sub_scalar(df2, 2.0f)), std::numeric_limits<float>::quiet_NaN()); }
};

// ---------------------------------------------------------------------------------------------
// More discrete distributions
// ---------------------------------------------------------------------------------------------

// Successes before total_count failures, each trial succeeding with sigmoid(logits)
class NegativeBinomial : public Distribution {
public:
    TensorPtr total_count, logits;
    NegativeBinomial(const TensorPtr& total_count_in, const TensorPtr& p, bool from_probs = false) {
        auto l = from_probs ? logit(p, 1e-7f) : p;
        auto shape = op_detail::broadcast_shapes(total_count_in->shape, l->shape, "NegativeBinomial");
        total_count = widen(total_count_in, shape);
        logits = widen(l, shape);
    }
    TensorPtr probs() const { return sigmoid(logits); }
    TensorPtr log_prob(const TensorPtr& k) const override {
        auto choose = sub(sub(lgamma(add(k, total_count)), lgamma(total_count)), lgamma(add_scalar(k, 1.0f)));
        return add(choose, add(mul(total_count, log_sigmoid(neg(logits))), mul(k, log_sigmoid(logits))));
    }
    // A Poisson draw with a Gamma-distributed rate
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        NoGradGuard no_grad;
        auto shape = join(s, logits->shape);
        auto rate = mul(detail::gamma_draws(total_count, shape), exp(logits));
        return Poisson(rate).sample();
    }
    TensorPtr mean() const override { return mul(total_count, exp(logits)); }
    TensorPtr variance() const override { return div(mean(), sigmoid(neg(logits))); }
};
// Counts of total_count draws over classes [..., classes]
class Multinomial : public Distribution {
public:
    int64_t total_count;
    Categorical base;
    Multinomial(int64_t total_count, const TensorPtr& values, bool from_probs = false) : total_count(total_count), base(values, from_probs) {}
    TensorPtr log_prob(const TensorPtr& x) const override {
        auto norm_const = rsub_scalar(std::lgamma((float)total_count + 1.0f), sum(lgamma(add_scalar(x, 1.0f)), -1, false));
        return add(norm_const, sum(mul(x, base.logits), -1, false));
    }
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        NoGradGuard no_grad;
        OneHotCategorical one(base.logits);
        return sum(one.sample(join({total_count}, s)), 0, false);
    }
    TensorPtr mean() const override { return mul_scalar(base.probs(), (float)total_count); }
    TensorPtr variance() const override {
        auto p = base.probs();
        return mul_scalar(mul(p, rsub_scalar(1.0f, p)), (float)total_count);
    }
};

// ---------------------------------------------------------------------------------------------
// Continuous relaxations (Concrete / Gumbel-softmax) for gradients through discrete choices
// ---------------------------------------------------------------------------------------------

// On (0, 1): sigmoid((logits + logistic noise) / temperature)
class RelaxedBernoulli : public Distribution {
public:
    float temperature;
    TensorPtr logits;
    RelaxedBernoulli(float temperature, const TensorPtr& p, bool from_probs = false) : temperature(temperature), logits(from_probs ? logit(p, 1e-7f) : p) {}
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override {
        auto u = detail::open_unit(join(s, logits->shape), logits->device);
        auto noise = sub(log(u), log1p(neg(u)));
        return sigmoid(div_scalar(add(logits, noise), temperature));
    }
    TensorPtr log_prob(const TensorPtr& y) const override {
        float t = temperature;
        auto ly = log(y), l1y = log1p(neg(y));
        auto num = add(add_scalar(logits, std::log(t)), mul_scalar(add(ly, l1y), -t - 1.0f));
        return sub(num, mul_scalar(logaddexp(sub(logits, mul_scalar(ly, t)), mul_scalar(l1y, -t)), 2.0f));
    }
};
// On the simplex: softmax((logits + Gumbel noise) / temperature)
class RelaxedOneHotCategorical : public Distribution {
public:
    float temperature;
    Categorical base;
    RelaxedOneHotCategorical(float temperature, const TensorPtr& values, bool from_probs = false) : temperature(temperature), base(values, from_probs) {}
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override {
        auto l = expand(base.logits, join(s, base.logits->shape));
        return softmax(div_scalar(add(l, gumbel_like(contiguous(l->detach()))), temperature), -1);
    }
    TensorPtr log_prob(const TensorPtr& y) const override {
        float t = temperature, k = (float)base.logits->shape.back();
        auto ly = log(y);
        auto score = sub(base.logits, mul_scalar(ly, t));
        auto total = sub(sum(sub(score, ly), -1, false), mul_scalar(logsumexp(score, -1, false), k));
        return add_scalar(total, std::lgamma(k) + (k - 1.0f) * std::log(t));
    }
};
// On [0, 1], the normalized version of p^x (1 - p)^(1 - x) (Loaiza-Ganem & Cunningham, 2019)
class ContinuousBernoulli : public Distribution {
public:
    TensorPtr logits;
    explicit ContinuousBernoulli(const TensorPtr& p, bool from_probs = false) : logits(from_probs ? logit(p, 1e-7f) : p) {}
    TensorPtr probs() const { return sigmoid(logits); }
    // log C(p); near p = 1/2 a Taylor expansion replaces the 0/0 form
    TensorPtr log_norm() const {
        auto p = clamp(probs(), 1e-6f, 1.0f - 1e-6f);
        auto d = sub_scalar(p, 0.5f);
        auto near_half = add_scalar(mul_scalar(square(d), 4.0f / 3.0f), 0.69314718055994530942f);
        auto safe = where(lt(abs(d), 1e-2f), full_like(d, 0.1f), d);
        auto far = log(div(mul_scalar(atanh(mul_scalar(safe, -2.0f)), 2.0f), mul_scalar(safe, -2.0f)));
        return where(lt(abs(d), 1e-2f), near_half, far);
    }
    TensorPtr log_prob(const TensorPtr& x) const override {
        return add(neg(add(mul(rsub_scalar(1.0f, x), logits), softplus(neg(logits)))), log_norm());
    }
    // Inverse CDF: log1p(u (2p - 1) / (1 - p)) / log(p / (1 - p))
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override {
        auto p = clamp(probs(), 1e-6f, 1.0f - 1e-6f);
        auto u = detail::open_unit(join(s, logits->shape), logits->device);
        auto far = div(log1p(div(mul(u, sub_scalar(mul_scalar(p, 2.0f), 1.0f)), rsub_scalar(1.0f, p))), logits);
        return where(lt(abs(sub_scalar(p, 0.5f)), 1e-3f), u, far);
    }
};

// ---------------------------------------------------------------------------------------------
// Combinators
// ---------------------------------------------------------------------------------------------

// Treats the last `dims` batch dimensions of base as one event: log_prob and entropy sum over them
class Independent : public Distribution {
public:
    std::shared_ptr<Distribution> base;
    int dims;
    Independent(std::shared_ptr<Distribution> base, int dims) : base(std::move(base)), dims(dims) {}
    TensorPtr reduce(const TensorPtr& t) const {
        auto out = t;
        for (int i = 0; i < dims; ++i) out = sum(out, -1, false);
        return out;
    }
    TensorPtr log_prob(const TensorPtr& x) const override { return reduce(base->log_prob(x)); }
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override { return base->rsample(s); }
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override { return base->sample(s); }
    TensorPtr entropy() const override { return reduce(base->entropy()); }
    TensorPtr mean() const override { return base->mean(); }
    TensorPtr variance() const override { return base->variance(); }
};

// A mixture: component k of components (batch shape [..., K]) chosen with mixing's probabilities [..., K].
// Components must be scalar-valued (wrap vector ones in Independent and pass event_dims).
class MixtureSameFamily : public Distribution {
public:
    Categorical mixing;
    std::shared_ptr<Distribution> components;
    MixtureSameFamily(const TensorPtr& mixing_logits, std::shared_ptr<Distribution> components) : mixing(mixing_logits), components(std::move(components)) {}
    TensorPtr log_prob(const TensorPtr& x) const override { return logsumexp(add(components->log_prob(unsqueeze(x, -1)), mixing.logits), -1, false); }
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        NoGradGuard no_grad;
        auto k = mixing.sample(s);                    // [s..., batch...]
        auto all = components->sample(s);             // [s..., batch..., K]
        return squeeze(gather(all, -1, unsqueeze(k, -1)), -1);
    }
    TensorPtr mean() const override { return sum(mul(mixing.probs(), components->mean()), -1, false); }
    // Law of total variance
    TensorPtr variance() const override {
        auto p = mixing.probs();
        auto m = components->mean();
        auto total_mean = sum(mul(p, m), -1, true);
        return add(sum(mul(p, components->variance()), -1, false), sum(mul(p, square(sub(m, total_mean))), -1, false));
    }
};

// Invertible maps for TransformedDistribution: y = forward(x), with log |dy/dx| per element
struct Transform {
    virtual ~Transform() = default;
    virtual TensorPtr forward(const TensorPtr& x) const = 0;
    virtual TensorPtr inverse(const TensorPtr& y) const = 0;
    virtual TensorPtr log_abs_det_jacobian(const TensorPtr& x, const TensorPtr& y) const = 0;
};
struct ExpTransform : Transform {
    TensorPtr forward(const TensorPtr& x) const override { return exp(x); }
    TensorPtr inverse(const TensorPtr& y) const override { return log(y); }
    TensorPtr log_abs_det_jacobian(const TensorPtr& x, const TensorPtr&) const override { return x; }
};
struct AffineTransform : Transform {
    TensorPtr loc, scale;
    AffineTransform(TensorPtr loc, TensorPtr scale) : loc(std::move(loc)), scale(std::move(scale)) {}
    TensorPtr forward(const TensorPtr& x) const override { return add(loc, mul(scale, x)); }
    TensorPtr inverse(const TensorPtr& y) const override { return div(sub(y, loc), scale); }
    TensorPtr log_abs_det_jacobian(const TensorPtr& x, const TensorPtr&) const override { return add(log(abs(scale)), zeros_like(x)); }
};
struct SigmoidTransform : Transform {
    TensorPtr forward(const TensorPtr& x) const override { return sigmoid(x); }
    TensorPtr inverse(const TensorPtr& y) const override { return logit(y, 1e-7f); }
    TensorPtr log_abs_det_jacobian(const TensorPtr& x, const TensorPtr&) const override { return sub(neg(softplus(neg(x))), softplus(x)); }
};
struct TanhTransform : Transform {
    TensorPtr forward(const TensorPtr& x) const override { return tanh(x); }
    TensorPtr inverse(const TensorPtr& y) const override { return atanh(clamp(y, -1.0f + 1e-6f, 1.0f - 1e-6f)); }
    // log(1 - tanh^2 x) = 2 (log 2 - x - softplus(-2x)), stable for large |x|
    TensorPtr log_abs_det_jacobian(const TensorPtr& x, const TensorPtr&) const override {
        return mul_scalar(sub(rsub_scalar(0.69314718055994530942f, x), softplus(mul_scalar(x, -2.0f))), 2.0f);
    }
};
struct PowerTransform : Transform {
    float exponent;
    explicit PowerTransform(float exponent) : exponent(exponent) {}
    TensorPtr forward(const TensorPtr& x) const override { return pow(x, exponent); }
    TensorPtr inverse(const TensorPtr& y) const override { return pow(y, 1.0f / exponent); }
    TensorPtr log_abs_det_jacobian(const TensorPtr& x, const TensorPtr&) const override {
        return add_scalar(mul_scalar(log(abs(x)), exponent - 1.0f), std::log(std::fabs(exponent)));
    }
};

// base pushed through transforms in order: e.g. a tanh-squashed Gaussian policy (SAC) is
// TransformedDistribution(std::make_shared<Normal>(mu, sigma), {std::make_shared<TanhTransform>()})
class TransformedDistribution : public Distribution {
public:
    std::shared_ptr<Distribution> base;
    std::vector<std::shared_ptr<Transform>> transforms;
    TransformedDistribution(std::shared_ptr<Distribution> base, std::vector<std::shared_ptr<Transform>> transforms)
        : base(std::move(base)), transforms(std::move(transforms)) {}
    TensorPtr rsample(const std::vector<int64_t>& s = {}) const override {
        auto x = base->rsample(s);
        for (const auto& t : transforms) x = t->forward(x);
        return x;
    }
    TensorPtr sample(const std::vector<int64_t>& s = {}) const override {
        NoGradGuard no_grad;
        auto x = base->sample(s);
        for (const auto& t : transforms) x = t->forward(x);
        return x;
    }
    TensorPtr log_prob(const TensorPtr& y) const override {
        TensorPtr lp;
        auto cur = y;
        for (auto it = transforms.rbegin(); it != transforms.rend(); ++it) {
            auto x = (*it)->inverse(cur);
            auto j = (*it)->log_abs_det_jacobian(x, cur);
            lp = lp ? sub(lp, j) : neg(j);
            cur = x;
        }
        auto base_lp = base->log_prob(cur);
        return lp ? add(base_lp, lp) : base_lp;
    }
};

// Gaussian with covariance W W^T + diag(D) (factor W [..., n, r], D [..., n]): a full MultivariateNormal
inline MultivariateNormal low_rank_multivariate_normal(const TensorPtr& loc, const TensorPtr& cov_factor, const TensorPtr& cov_diag) {
    auto cov = add(matmul(cov_factor, transpose(cov_factor, -2, -1)), diag_embed(cov_diag));
    return MultivariateNormal::from_covariance(loc, cov);
}

// KL(p || q)
inline TensorPtr kl_divergence(const Normal& p, const Normal& q) {
    auto ratio = square(div(p.scale, q.scale));
    auto shift = square(div(sub(p.loc, q.loc), q.scale));
    return mul_scalar(sub(sub_scalar(add(ratio, shift), 1.0f), log(ratio)), 0.5f);
}
inline TensorPtr kl_divergence(const Categorical& p, const Categorical& q) { return sum(mul(p.probs(), sub(p.logits, q.logits)), -1, false); }
inline TensorPtr kl_divergence(const Bernoulli& p, const Bernoulli& q) {
    auto a = p.probs();
    auto t1 = mul(a, sub(log_sigmoid(p.logits), log_sigmoid(q.logits)));
    auto t0 = mul(rsub_scalar(1.0f, a), sub(log_sigmoid(neg(p.logits)), log_sigmoid(neg(q.logits))));
    return add(t1, t0);
}
inline TensorPtr kl_divergence(const Exponential& p, const Exponential& q) {
    auto r = div(q.rate, p.rate);
    return sub_scalar(sub(r, log(r)), 1.0f);
}
inline TensorPtr kl_divergence(const Gamma& p, const Gamma& q) {
    auto t1 = mul(q.concentration, log(div(p.rate, q.rate)));
    auto t2 = sub(lgamma(q.concentration), lgamma(p.concentration));
    auto t3 = mul(sub(p.concentration, q.concentration), digamma(p.concentration));
    auto t4 = mul(sub(q.rate, p.rate), div(p.concentration, p.rate));
    return add(add(t1, t2), add(t3, t4));
}
inline TensorPtr kl_divergence(const Beta& p, const Beta& q) {
    auto total = add(p.a, p.b);
    auto t = sub(Beta::log_beta(q.a, q.b), Beta::log_beta(p.a, p.b));
    t = add(t, add(mul(sub(p.a, q.a), digamma(p.a)), mul(sub(p.b, q.b), digamma(p.b))));
    return add(t, mul(add(sub(q.a, p.a), sub(q.b, p.b)), digamma(total)));
}
inline TensorPtr kl_divergence(const MultivariateNormal& p, const MultivariateNormal& q) {
    auto m = linalg::solve_triangular(q.scale_tril, p.scale_tril, false);
    auto d = linalg::solve_triangular(q.scale_tril, unsqueeze(sub(q.loc, p.loc), -1), false);
    float n = (float)p.loc->shape.back();
    auto logdet = sub(sum(log(diagonal(q.scale_tril, 0, -2, -1)), -1, false), sum(log(diagonal(p.scale_tril, 0, -2, -1)), -1, false));
    auto quad = add(sum(square(m), std::vector<int>{-2, -1}, false), sum(square(d), std::vector<int>{-2, -1}, false));
    return add(logdet, mul_scalar(sub_scalar(quad, n), 0.5f));
}

}  // namespace distributions
