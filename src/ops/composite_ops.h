#pragma once
// Ops built from other ops: NaN-aware reductions, closeness tests, statistics, reshaping helpers,
// sequence padding, pairwise distances and special functions, named as in PyTorch (torch.*, torch.special.*). Each is a short composition of
// differentiable ops, so each has a gradient wherever its parts do and runs on every device they do.
// Ops whose result is a set of positions (tril_indices, unique_consecutive, combinations) are computed on
// the host and carry no gradient. Included at the end of functional.h.

#include "fn_node.h"
#include "functional.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------------------------
// Elementwise
// ---------------------------------------------------------------------------------------------

// Maximum and minimum that ignore NaN: a NaN loses unless both are NaN
inline TensorPtr fmax(const TensorPtr& a, const TensorPtr& b) { return where(is_nan(a), b, where(is_nan(b), a, maximum(a, b))); }
inline TensorPtr fmin(const TensorPtr& a, const TensorPtr& b) { return where(is_nan(a), b, where(is_nan(b), a, minimum(a, b))); }
// clamp with tensor bounds (either may be null), broadcast against x
inline TensorPtr clamp(const TensorPtr& x, const TensorPtr& lo, const TensorPtr& hi) {
    auto y = lo ? maximum(x, lo) : x;
    return hi ? minimum(y, hi) : y;
}
inline TensorPtr clip(const TensorPtr& x, float lo, float hi) { return clamp(x, lo, hi); }
// log2(2^a + 2^b)
inline TensorPtr logaddexp2(const TensorPtr& a, const TensorPtr& b) {
    const float ln2 = 0.69314718055994530942f;
    return div_scalar(logaddexp(mul_scalar(a, ln2), mul_scalar(b, ln2)), ln2);
}
inline TensorPtr deg2rad(const TensorPtr& x) { return mul_scalar(x, 0.017453292519943295f); }
inline TensorPtr rad2deg(const TensorPtr& x) { return mul_scalar(x, 57.29577951308232f); }
inline TensorPtr sgn(const TensorPtr& x) { return sign(x); }
inline TensorPtr negative(const TensorPtr& x) { return neg(x); }
inline TensorPtr positive(const TensorPtr& x) { return x; }
inline TensorPtr true_divide(const TensorPtr& a, const TensorPtr& b) { return div(a, b); }
inline TensorPtr float_power(const TensorPtr& x, float exponent) { return pow(x, exponent); }
// 1 where x is negative (-0.0 counts as not negative here)
inline TensorPtr signbit(const TensorPtr& x) { return lt(x, 0.0f); }
// 0 for x < 0, values where x == 0, 1 for x > 0. No gradient.
inline TensorPtr heaviside(const TensorPtr& x, const TensorPtr& values) {
    NoGradGuard no_grad;
    return where(gt(x, 0.0f), 1.0f, where(eq(x, 0.0f), values, zeros_like(x)));
}
// x * 2^e
inline TensorPtr ldexp(const TensorPtr& x, const TensorPtr& e) { return mul(x, pow(2.0f, e)); }
// x log(1 + y), with 0 wherever x is 0
inline TensorPtr xlog1py(const TensorPtr& x, const TensorPtr& y) { return where(eq(x, 0.0f), 0.0f, mul(x, log1p(y))); }

// Elementwise closeness: |a - b| <= atol + rtol |b|. Equal infinities are close; NaNs only with equal_nan.
inline TensorPtr isclose(const TensorPtr& a, const TensorPtr& b, float rtol = 1e-5f, float atol = 1e-8f, bool equal_nan = false) {
    NoGradGuard no_grad;
    auto close = le(abs(sub(a, b)), add_scalar(mul_scalar(abs(b), rtol), atol));
    close = logical_or(close, eq(a, b));
    if (equal_nan) close = logical_or(close, logical_and(is_nan(a), is_nan(b)));
    return close;
}
inline bool allclose(const TensorPtr& a, const TensorPtr& b, float rtol = 1e-5f, float atol = 1e-8f, bool equal_nan = false) {
    return all(isclose(a, b, rtol, atol, equal_nan));
}
inline bool equal(const TensorPtr& a, const TensorPtr& b) { return a->shape == b->shape && all(eq(a, b)); }

// 1 where an element of x appears in test (any shape); invert flips it
inline TensorPtr isin(const TensorPtr& x, const TensorPtr& test, bool invert = false) {
    NoGradGuard no_grad;
    auto values = unique(reshape(contiguous(test), {test->size()})).values;
    if (values->size() == 0) return invert ? ones_like(x) : zeros_like(x);
    auto at = clamp(searchsorted(values, contiguous(x)), 0.0f, (float)(values->size() - 1));
    auto found = eq(take(values, at), x);
    return invert ? logical_not(found) : found;
}

// ---------------------------------------------------------------------------------------------
// Special functions (torch.special)
// ---------------------------------------------------------------------------------------------

namespace composite_detail {
// Regularized lower incomplete gamma P(a, x), by series below a + 1 and continued fraction above
inline double gammainc(double a, double x) {
    if (std::isnan(a) || std::isnan(x) || a <= 0.0 || x < 0.0) return std::numeric_limits<double>::quiet_NaN();
    if (x == 0.0) return 0.0;
    if (std::isinf(x)) return 1.0;
    double lg = std::lgamma(a);
    if (x < a + 1.0) {
        double term = 1.0 / a, total = term;
        for (int n = 1; n < 1000; ++n) {
            term *= x / (a + n);
            total += term;
            if (std::fabs(term) < std::fabs(total) * 1e-15) break;
        }
        return total * std::exp(-x + a * std::log(x) - lg);
    }
    // Lentz's continued fraction for Q(a, x)
    double tiny = 1e-300, b = x + 1.0 - a, c = 1.0 / tiny, d = 1.0 / b, h = d;
    for (int n = 1; n < 1000; ++n) {
        double an = -n * (n - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < tiny) d = tiny;
        c = b + an / c;
        if (std::fabs(c) < tiny) c = tiny;
        d = 1.0 / d;
        double delta = d * c;
        h *= delta;
        if (std::fabs(delta - 1.0) < 1e-15) break;
    }
    return 1.0 - std::exp(-x + a * std::log(x) - lg) * h;
}
}  // namespace composite_detail

// Regularized incomplete gamma functions P(a, x) and Q(a, x) = 1 - P. Differentiable in x (not a).
inline TensorPtr gammainc(const TensorPtr& a, const TensorPtr& x) {
    auto shape = op_detail::broadcast_shapes(a->shape, x->shape, "gammainc");
    TensorPtr av, xv;
    {
        NoGradGuard no_grad;
        av = contiguous(expand(float32_input(a), shape))->to(Device::CPU);
        xv = contiguous(expand(float32_input(x), shape))->to(Device::CPU);
    }
    std::vector<float> v((size_t)av->size());
    const float* pa = av->data_ptr<float>();
    const float* px = xv->data_ptr<float>();
    for (size_t i = 0; i < v.size(); ++i) v[i] = (float)composite_detail::gammainc(pa[i], px[i]);
    auto out = op_detail::from_values(v, shape, x->device);
    return make_op("gammainc", out, {a, x}, {0, 1}, [](const OpContext& c, const TensorPtr& g) -> TensorList {
        TensorPtr dx;
        if (c.needs(1)) {
            auto a = c.input(0), x = c.input(1);
            // d/dx P(a, x) = x^(a-1) e^-x / Gamma(a)
            auto density = exp(sub(sub(mul(sub_scalar(a, 1.0f), log(x)), x), lgamma(a)));
            dx = sum_to(mul(g, density), x->shape);
        }
        return {nullptr, dx};
    });
}
inline TensorPtr gammaincc(const TensorPtr& a, const TensorPtr& x) { return rsub_scalar(1.0f, gammainc(a, x)); }
inline TensorPtr igamma(const TensorPtr& a, const TensorPtr& x) { return gammainc(a, x); }
inline TensorPtr igammac(const TensorPtr& a, const TensorPtr& x) { return gammaincc(a, x); }

// The n-th derivative of digamma, for n = 0, 1, 2
inline TensorPtr polygamma(int n, const TensorPtr& x) {
    switch (n) {
        case 0: return digamma(x);
        case 1: return trigamma(x);
        case 2: return tetragamma(x);
        default: throw std::invalid_argument("polygamma: only n = 0, 1 and 2 are implemented");
    }
}
// Standard normal CDF, its log and its inverse
inline TensorPtr ndtr(const TensorPtr& x) { return mul_scalar(add_scalar(erf(mul_scalar(x, 0.70710678118654752f)), 1.0f), 0.5f); }
inline TensorPtr ndtri(const TensorPtr& p) { return mul_scalar(erfinv(sub_scalar(mul_scalar(p, 2.0f), 1.0f)), 1.41421356237309505f); }
inline TensorPtr log_ndtr(const TensorPtr& x) {
    // For very negative x, log(erfc) underflows: use the asymptotic log(phi(x) / -x) there
    auto direct = log(mul_scalar(erfc(mul_scalar(x, -0.70710678118654752f)), 0.5f));
    auto safe_x = minimum(x, full_like(x, -1.0f));
    auto tail = sub(sub(mul_scalar(square(safe_x), -0.5f), log(neg(safe_x))), full_like(x, 0.91893853320467274f));
    return where(lt(x, -20.0f), tail, direct);
}
inline TensorPtr expit(const TensorPtr& x) { return sigmoid(x); }
// -x log x, with 0 at x = 0 and -inf below 0
inline TensorPtr entr(const TensorPtr& x) {
    auto v = neg(xlogy(x, x));
    return where(lt(x, 0.0f), -std::numeric_limits<float>::infinity(), v);
}
// Exponentially scaled Bessel functions: exp(-|x|) I0(x), exp(-|x|) I1(x)
inline TensorPtr i0e(const TensorPtr& x) { return mul(exp(neg(abs(x))), i0(x)); }
inline TensorPtr i1e(const TensorPtr& x) { return mul(exp(neg(abs(x))), i1(x)); }
// exp(x^2) erfc(x)
inline TensorPtr erfcx(const TensorPtr& x) { return mul(exp(square(x)), erfc(x)); }
// Multivariate log-gamma of dimension p
inline TensorPtr multigammaln(const TensorPtr& a, int p) {
    auto out = full_like(a, 0.25f * (float)p * (float)(p - 1) * 1.1447298858494002f);
    for (int j = 0; j < p; ++j) out = add(out, lgamma(sub_scalar(a, 0.5f * (float)j)));
    return out;
}

// ---------------------------------------------------------------------------------------------
// Reductions and statistics
// ---------------------------------------------------------------------------------------------

// Sum and mean treating NaN as missing. keepdim defaults to false here, as in PyTorch.
inline TensorPtr nansum(const TensorPtr& x, const std::vector<int>& dims, bool keepdim = false) { return sum(where(is_nan(x), 0.0f, x), dims, keepdim); }
inline TensorPtr nansum(const TensorPtr& x) { return sum(where(is_nan(x), 0.0f, x)); }
inline TensorPtr nanmean(const TensorPtr& x, const std::vector<int>& dims, bool keepdim = false) {
    TensorPtr count;
    {
        NoGradGuard no_grad;
        count = sum(logical_not(is_nan(x)), dims, keepdim);
    }
    return div(nansum(x, dims, keepdim), count);
}
inline TensorPtr nanmean(const TensorPtr& x) { return nanmean(x, op_detail::all_dims(x), false); }

// Variance or standard deviation, with the mean (keepdim false, as in PyTorch)
inline std::pair<TensorPtr, TensorPtr> var_mean(const TensorPtr& x, const std::vector<int>& dims, int correction = 1, bool keepdim = false) {
    return {var(x, dims, keepdim, correction), mean(x, dims, keepdim)};
}
inline std::pair<TensorPtr, TensorPtr> std_mean(const TensorPtr& x, const std::vector<int>& dims, int correction = 1, bool keepdim = false) {
    return {std_dev(x, dims, keepdim, correction), mean(x, dims, keepdim)};
}
// Minimum and maximum in one call
inline std::pair<TensorPtr, TensorPtr> aminmax(const TensorPtr& x, int dim, bool keepdim = false) { return {amin(x, dim, keepdim), amax(x, dim, keepdim)}; }

// Covariance of the rows of x ([variables, observations]); a 1-D x is one variable. Optional
// observation weights (fweights: counts, aweights: importance) as in torch.cov.
inline TensorPtr cov(const TensorPtr& x_in, int correction = 1, const TensorPtr& fweights = nullptr, const TensorPtr& aweights = nullptr) {
    auto x = x_in->ndim() == 1 ? unsqueeze(x_in, 0) : x_in;
    if (x->ndim() != 2) throw std::invalid_argument("cov: x must be 1-D or 2-D [variables, observations]");
    int64_t n = x->shape[1];
    TensorPtr w;
    if (fweights) w = reshape(fweights, {1, n});
    if (aweights) w = w ? mul(w, reshape(aweights, {1, n})) : reshape(aweights, {1, n});
    TensorPtr avg, c;
    if (!w) {
        avg = mean(x, 1, true);
        auto xm = sub(x, avg);
        c = div_scalar(matmul(xm, transpose(xm, 0, 1)), (float)std::max<int64_t>(n - correction, 0));
    } else {
        auto wsum = sum(w);
        avg = div(sum(mul(x, w), 1, true), wsum);
        auto xm = sub(x, avg);
        TensorPtr norm_factor;
        if (correction == 0) {
            norm_factor = wsum;
        } else if (!aweights) {
            norm_factor = sub_scalar(wsum, (float)correction);
        } else {
            auto aw = reshape(aweights, {1, n});
            norm_factor = sub(wsum, div(mul_scalar(sum(mul(w, aw)), (float)correction), wsum));
        }
        c = div(matmul(mul(xm, w), transpose(xm, 0, 1)), norm_factor);
    }
    return x_in->ndim() == 1 ? reshape(c, {}) : c;
}
// Pearson correlation coefficients of the rows of x
inline TensorPtr corrcoef(const TensorPtr& x) {
    auto c = cov(x);
    if (c->ndim() == 0) return div(c, c);
    auto d = sqrt(diagonal(c));
    return clamp(div(c, outer(d, d)), -1.0f, 1.0f);
}

// Each slice along dim (all other dims together) whose p-norm exceeds maxnorm is scaled down to it
inline TensorPtr renorm(const TensorPtr& x, float p, int dim, float maxnorm) {
    int d = op_detail::wrap_dim(dim, x->ndim(), "renorm");
    std::vector<int> others;
    for (int i = 0; i < (int)x->ndim(); ++i) if (i != d) others.push_back(i);
    auto n = others.empty() ? abs(x) : norm(x, p, others, true);
    TensorPtr over;
    {
        NoGradGuard no_grad;
        over = gt(n, maxnorm);
    }
    // The scale depends on x through the norm, and its gradient includes that dependence (as in PyTorch)
    return mul(x, where(over, rdiv_scalar(maxnorm, add_scalar(n, 1e-7f)), 1.0f));
}

// Cumulative trapezoid-rule integral along the last dimension (one element shorter)
inline TensorPtr cumulative_trapezoid(const TensorPtr& y, float dx = 1.0f) {
    int64_t n = y->shape.back();
    return cumsum(mul_scalar(add(narrow(y, -1, 1, n - 1), narrow(y, -1, 0, n - 1)), 0.5f * dx), -1);
}

// ---------------------------------------------------------------------------------------------
// Products
// ---------------------------------------------------------------------------------------------

// Sum over the last dimension of a and b: a[..., k] b[..., k]
inline TensorPtr inner(const TensorPtr& a, const TensorPtr& b) {
    if (a->ndim() == 0 || b->ndim() == 0) return mul(a, b);
    return tensordot(a, movedim(b, -1, 0), 1);
}
inline TensorPtr vdot(const TensorPtr& a, const TensorPtr& b) { return dot(a, b); }
// beta m + alpha (a @ v), beta m + alpha outer(u, v), beta m + alpha (a @ b) per batch, and summed over it
inline TensorPtr addmv(const TensorPtr& m, const TensorPtr& a, const TensorPtr& v, float beta = 1.0f, float alpha = 1.0f) {
    return add(mul_scalar(m, beta), mul_scalar(mv(a, v), alpha));
}
inline TensorPtr addr(const TensorPtr& m, const TensorPtr& u, const TensorPtr& v, float beta = 1.0f, float alpha = 1.0f) {
    return add(mul_scalar(m, beta), mul_scalar(outer(u, v), alpha));
}
inline TensorPtr baddbmm(const TensorPtr& m, const TensorPtr& a, const TensorPtr& b, float beta = 1.0f, float alpha = 1.0f) {
    return add(mul_scalar(m, beta), mul_scalar(bmm(a, b), alpha));
}
inline TensorPtr addbmm(const TensorPtr& m, const TensorPtr& a, const TensorPtr& b, float beta = 1.0f, float alpha = 1.0f) {
    return add(mul_scalar(m, beta), mul_scalar(sum(bmm(a, b), 0, false), alpha));
}
// [x^0, x^1, ...] (or highest power first) for a 1-D x: [len, n]
inline TensorPtr vander(const TensorPtr& x, int64_t n = -1, bool increasing = false) {
    if (x->ndim() != 1) throw std::invalid_argument("vander: x must be 1-D");
    if (n < 0) n = x->shape[0];
    TensorList cols;
    for (int64_t i = 0; i < n; ++i) {
        int64_t power = increasing ? i : n - 1 - i;
        cols.push_back(power == 0 ? ones_like(x) : pow(x, (float)power));
    }
    if (cols.empty()) return op_detail::filled({x->shape[0], 0}, x->device, 0.0f);
    return stack(cols, 1);
}

// ---------------------------------------------------------------------------------------------
// Shapes
// ---------------------------------------------------------------------------------------------

inline TensorPtr swapaxes(const TensorPtr& x, int a, int b) { return transpose(x, a, b); }
inline TensorPtr swapdims(const TensorPtr& x, int a, int b) { return transpose(x, a, b); }
// Transpose of a matrix (a vector is returned as is); mT swaps the last two dims of any batch
inline TensorPtr t(const TensorPtr& x) {
    if (x->ndim() > 2) throw std::invalid_argument("t: expects at most 2 dimensions (use mT for batches)");
    return x->ndim() < 2 ? x : transpose(x, 0, 1);
}
inline TensorPtr mT(const TensorPtr& x) { return transpose(x, -2, -1); }
inline TensorPtr adjoint(const TensorPtr& x) { return transpose(x, -2, -1); }
inline TensorPtr ravel(const TensorPtr& x) { return reshape(contiguous(x), {x->size()}); }
inline TensorPtr view_as(const TensorPtr& x, const TensorPtr& other) { return reshape(x, other->shape); }
inline TensorPtr reshape_as(const TensorPtr& x, const TensorPtr& other) { return reshape(x, other->shape); }

inline TensorPtr fliplr(const TensorPtr& x) {
    if (x->ndim() < 2) throw std::invalid_argument("fliplr: expects at least 2 dimensions");
    return flip(x, {1});
}
inline TensorPtr flipud(const TensorPtr& x) {
    if (x->ndim() < 1) throw std::invalid_argument("flipud: expects at least 1 dimension");
    return flip(x, {0});
}
// Rotates by k quarter turns in the plane of dims, from the first towards the second
inline TensorPtr rot90(const TensorPtr& x, int k = 1, std::vector<int> dims = {0, 1}) {
    if (dims.size() != 2) throw std::invalid_argument("rot90: dims must name two dimensions");
    int a = op_detail::wrap_dim(dims[0], x->ndim(), "rot90"), b = op_detail::wrap_dim(dims[1], x->ndim(), "rot90");
    if (a == b) throw std::invalid_argument("rot90: the two dims must differ");
    k = ((k % 4) + 4) % 4;
    if (k == 0) return x;
    if (k == 2) return flip(x, {a, b});
    if (k == 1) return transpose(flip(x, {b}), a, b);
    return flip(transpose(x, a, b), {b});
}

inline TensorPtr atleast_1d(const TensorPtr& x) { return x->ndim() >= 1 ? x : reshape(x, {1}); }
inline TensorPtr atleast_2d(const TensorPtr& x) {
    if (x->ndim() >= 2) return x;
    return reshape(x, {1, x->ndim() == 1 ? x->shape[0] : 1});
}
inline TensorPtr atleast_3d(const TensorPtr& x) {
    if (x->ndim() >= 3) return x;
    if (x->ndim() == 2) return unsqueeze(x, 2);
    return reshape(x, {1, x->ndim() == 1 ? x->shape[0] : 1, 1});
}

// Splits into n nearly equal parts (the first size % n get one more), or at the given indices
inline TensorList tensor_split(const TensorPtr& x, int64_t n, int dim = 0) {
    int d = op_detail::wrap_dim(dim, x->ndim(), "tensor_split");
    if (n < 1) throw std::invalid_argument("tensor_split: needs at least one section");
    int64_t len = x->shape[(size_t)d];
    std::vector<int64_t> sizes((size_t)n, len / n);
    for (int64_t i = 0; i < len % n; ++i) ++sizes[(size_t)i];
    TensorList out;
    int64_t start = 0;
    for (int64_t s : sizes) {
        out.push_back(narrow(x, d, start, s));
        start += s;
    }
    return out;
}
inline TensorList tensor_split(const TensorPtr& x, const std::vector<int64_t>& indices, int dim) {
    int d = op_detail::wrap_dim(dim, x->ndim(), "tensor_split");
    int64_t len = x->shape[(size_t)d];
    TensorList out;
    int64_t start = 0;
    for (size_t i = 0; i <= indices.size(); ++i) {
        int64_t end = i < indices.size() ? std::min(std::max(indices[i], start), len) : len;
        out.push_back(narrow(x, d, start, end - start));
        start = end;
    }
    return out;
}
inline TensorList hsplit(const TensorPtr& x, int64_t n) { return tensor_split(x, n, x->ndim() == 1 ? 0 : 1); }
inline TensorList vsplit(const TensorPtr& x, int64_t n) { return tensor_split(x, n, 0); }
inline TensorList dsplit(const TensorPtr& x, int64_t n) { return tensor_split(x, n, 2); }

// 1-D tensors become columns; 2-D ones are joined along their columns
inline TensorPtr column_stack(const TensorList& xs) {
    TensorList cols;
    for (const auto& x : xs) cols.push_back(x->ndim() <= 1 ? reshape(x, {x->size(), 1}) : x);
    return cat(cols, 1);
}
inline TensorPtr row_stack(const TensorList& xs) { return vstack(xs); }
inline TensorPtr dstack(const TensorList& xs) {
    TensorList ys;
    for (const auto& x : xs) ys.push_back(atleast_3d(x));
    return cat(ys, 2);
}

// Matrices on the diagonal of one larger matrix, zeros elsewhere
inline TensorPtr block_diag(const TensorList& xs) {
    if (xs.empty()) throw std::invalid_argument("block_diag: needs at least one tensor");
    int64_t cols = 0;
    TensorList ms;
    for (const auto& x : xs) {
        auto m = x->ndim() == 0 ? reshape(x, {1, 1}) : x->ndim() == 1 ? reshape(x, {1, x->shape[0]}) : x;
        if (m->ndim() != 2) throw std::invalid_argument("block_diag: tensors must have at most 2 dimensions");
        cols += m->shape[1];
        ms.push_back(m);
    }
    TensorList rows;
    int64_t left = 0;
    for (const auto& m : ms) {
        rows.push_back(pad(m, {left, cols - left - m->shape[1]}));
        left += m->shape[1];
    }
    return cat(rows, 0);
}

// Every combination of one element from each 1-D tensor: [prod(len), count]
inline TensorPtr cartesian_prod(const TensorList& xs) {
    if (xs.size() == 1) return xs[0];
    auto grids = meshgrid(xs);
    TensorList cols;
    for (auto& g : grids) cols.push_back(reshape(contiguous(g), {g->size()}));
    return stack(cols, 1);
}

// Row and column indices of the lower (upper) triangle of a rows x cols matrix: [2, count]
inline TensorPtr tril_indices(int64_t rows, int64_t cols, int64_t offset = 0, Device device = Device::CPU) {
    std::vector<float> r, c;
    for (int64_t i = 0; i < rows; ++i)
        for (int64_t j = 0; j < cols; ++j)
            if (j - i <= offset) {
                r.push_back((float)i);
                c.push_back((float)j);
            }
    r.insert(r.end(), c.begin(), c.end());
    return op_detail::from_values(r, {2, (int64_t)c.size()}, device);
}
inline TensorPtr triu_indices(int64_t rows, int64_t cols, int64_t offset = 0, Device device = Device::CPU) {
    std::vector<float> r, c;
    for (int64_t i = 0; i < rows; ++i)
        for (int64_t j = 0; j < cols; ++j)
            if (j - i >= offset) {
                r.push_back((float)i);
                c.push_back((float)j);
            }
    r.insert(r.end(), c.begin(), c.end());
    return op_detail::from_values(r, {2, (int64_t)c.size()}, device);
}

// Length-r combinations of the elements of a 1-D x, in order: [count, r]
inline TensorPtr combinations(const TensorPtr& x, int r = 2, bool with_replacement = false) {
    if (x->ndim() != 1) throw std::invalid_argument("combinations: x must be 1-D");
    int64_t n = x->shape[0];
    std::vector<float> at;
    std::vector<int64_t> pick((size_t)r, 0);
    int64_t count = 0;
    std::function<void(int, int64_t)> rec = [&](int depth, int64_t from) {
        if (depth == r) {
            for (int64_t p : pick) at.push_back((float)p);
            ++count;
            return;
        }
        for (int64_t i = from; i < n; ++i) {
            pick[(size_t)depth] = i;
            rec(depth + 1, with_replacement ? i : i + 1);
        }
    };
    if (r > 0) rec(0, 0);
    if (count == 0) return op_detail::filled({0, (int64_t)r}, x->device, 0.0f);
    auto index = op_detail::from_values(at, {count * r}, x->device);
    return reshape(index_select(x, 0, index), {count, r});
}

// Runs of equal neighbours collapsed to one element (of a flattened x), with the run lengths and, for
// every element, the run it belongs to
inline UniqueResult unique_consecutive(const TensorPtr& x) {
    auto v = op_detail::host_floats(x);
    std::vector<float> values, inverse(v.size()), counts;
    for (size_t i = 0; i < v.size(); ++i) {
        bool same = i > 0 && (v[i] == v[i - 1] || (std::isnan(v[i]) && std::isnan(v[i - 1])));
        if (!same) {
            values.push_back(v[i]);
            counts.push_back(0.0f);
        }
        counts.back() += 1.0f;
        inverse[i] = (float)(values.size() - 1);
    }
    int64_t n = (int64_t)values.size();
    return {op_detail::from_values(values, {n}, x->device), op_detail::from_values(inverse, x->shape, x->device),
            op_detail::from_values(counts, {n}, x->device)};
}

// ---------------------------------------------------------------------------------------------
// Writing into copies
// ---------------------------------------------------------------------------------------------

// x with the positions where mask (broadcast to x) is nonzero filled, in order, from source's elements
inline TensorPtr masked_scatter(const TensorPtr& x, const TensorPtr& mask, const TensorPtr& source) {
    TensorPtr m, at;
    {
        NoGradGuard no_grad;
        m = contiguous(expand(ne(mask, 0.0f), x->shape));
        auto flat = reshape(m, {m->size()});
        int64_t needed = (int64_t)sum(flat)->item();
        if (needed > source->size()) throw std::invalid_argument("masked_scatter: source has fewer elements than the mask selects");
        // The k-th selected position reads source[k]; the others read source[0] and are discarded
        at = reshape(clamp_min(sub_scalar(cumsum(flat, 0), 1.0f), 0.0f), x->shape);
    }
    return where(m, take(contiguous(source), at), x);
}
// x with src written at start:end:step along dim
inline TensorPtr slice_scatter(const TensorPtr& x, const TensorPtr& src, int dim = 0, int64_t start = 0, int64_t end = -1, int64_t step = 1) {
    int d = op_detail::wrap_dim(dim, x->ndim(), "slice_scatter");
    int64_t len = x->shape[(size_t)d];
    if (end < 0 || end > len) end = len;
    if (step < 1) throw std::invalid_argument("slice_scatter: step must be positive");
    auto index = arange((double)start, (double)end, (double)step, x->device);
    if (index->size() != src->shape[(size_t)d]) throw std::invalid_argument("slice_scatter: src does not match the slice");
    return index_copy(x, d, index, src);
}
// x with src (x's shape without dim) written at position index of dim
inline TensorPtr select_scatter(const TensorPtr& x, const TensorPtr& src, int dim, int64_t index) {
    int d = op_detail::wrap_dim(dim, x->ndim(), "select_scatter");
    if (index < 0) index += x->shape[(size_t)d];
    return index_copy(x, d, op_detail::from_values({(float)index}, {1}, x->device), unsqueeze(src, d));
}
// x with src written on its diagonal (offset, in the plane of dim1, dim2)
inline TensorPtr diagonal_scatter(const TensorPtr& x, const TensorPtr& src, int64_t offset = 0, int dim1 = 0, int dim2 = 1) {
    if (x->ndim() != 2 || dim1 != 0 || dim2 != 1) throw std::invalid_argument("diagonal_scatter: only matrices (dims 0, 1) are supported");
    int64_t rows = x->shape[0], cols = x->shape[1];
    TensorPtr mask, spread;
    {
        NoGradGuard no_grad;
        auto ri = reshape(arange(0, (double)rows, 1, x->device), {rows, 1});
        auto ci = reshape(arange(0, (double)cols, 1, x->device), {1, cols});
        mask = eq(sub(ci, ri), (float)offset);
    }
    // src[k] sits at row k - min(offset, 0); write it through a diagonal embedding of the right size
    int64_t n = src->size();
    auto d = diag_embed(reshape(src, {n}));  // [n, n]
    int64_t top = offset < 0 ? -offset : 0, left = offset > 0 ? offset : 0;
    spread = pad(d, {left, cols - left - n, top, rows - top - n});
    return where(mask, spread, x);
}

// ---------------------------------------------------------------------------------------------
// Sequences and distances
// ---------------------------------------------------------------------------------------------

// Stacks sequences [T_i, ...] of different lengths into [B, max T, ...] (or [max T, B, ...] without
// batch_first), filling with value; left pads at the start, as decoder-only generation wants
inline TensorPtr pad_sequence(const TensorList& seqs, bool batch_first = true, float value = 0.0f, bool left = false) {
    if (seqs.empty()) throw std::invalid_argument("pad_sequence: no sequences");
    int64_t longest = 0;
    for (const auto& s : seqs) {
        if (!s || s->ndim() < 1) throw std::invalid_argument("pad_sequence: sequences need at least one dimension");
        if (s->ndim() != seqs[0]->ndim()) throw std::invalid_argument("pad_sequence: sequences differ in rank");
        longest = std::max(longest, s->shape[0]);
    }
    TensorList padded;
    for (const auto& s : seqs) {
        std::vector<int64_t> amounts(2 * (size_t)s->ndim(), 0);
        int64_t extra = longest - s->shape[0];
        amounts[amounts.size() - 2] = left ? extra : 0;  // dim 0 is the last pair in PyTorch's order
        amounts[amounts.size() - 1] = left ? 0 : extra;
        padded.push_back(extra ? pad(s, amounts, PadMode::Constant, value) : s);
    }
    return stack(padded, batch_first ? 0 : 1);
}
// Lengths [B] -> mask [B, max_len] with 1 for real positions (at the start, or the end with left)
inline TensorPtr length_mask(const std::vector<int64_t>& lengths, int64_t max_len = -1, bool left = false, Device device = Device::CPU) {
    if (max_len < 0) max_len = lengths.empty() ? 0 : *std::max_element(lengths.begin(), lengths.end());
    std::vector<float> m(lengths.size() * (size_t)max_len, 0.0f);
    for (size_t b = 0; b < lengths.size(); ++b)
        for (int64_t t = 0; t < max_len; ++t) {
            bool real = left ? t >= max_len - lengths[b] : t < lengths[b];
            m[b * (size_t)max_len + (size_t)t] = real ? 1.0f : 0.0f;
        }
    return op_detail::from_values(m, {(int64_t)lengths.size(), max_len}, device);
}
// Distances between every pair of rows i < j of x [N, D], in row-major order: [N (N - 1) / 2]. Only the
// pairs are differentiated, so identical rows elsewhere do not put NaN into the gradient.
inline TensorPtr pdist(const TensorPtr& x, float p = 2.0f) {
    if (x->ndim() != 2) throw std::invalid_argument("pdist: x must be [N, D]");
    int64_t n = x->shape[0];
    if (n < 2) return op_detail::filled({0}, x->device, 0.0f);
    auto idx = triu_indices(n, n, 1, x->device);
    auto i = reshape(narrow(idx, 0, 0, 1), {n * (n - 1) / 2}), j = reshape(narrow(idx, 0, 1, 1), {n * (n - 1) / 2});
    return norm(sub(index_select(x, 0, i), index_select(x, 0, j)), p, -1);
}
