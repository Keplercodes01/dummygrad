#pragma once
// Recurrent sequence models trained in parallel over time: a linear-recurrence scan, a selective
// state-space block (Mamba, Gu & Dao 2023) and minGRU (Feng et al., 2024). Written with differentiable
// ops, so they run on every device and support create_graph; the scan takes log2(time) steps.
//
//   MambaBlock block(/*d_model=*/256);
//   auto y = block.forward(x);   // x, y: [batch, time, d_model]

#include "functional.h"
#include "init.h"
#include "linear.h"
#include "module.h"

#include <cmath>
#include <stdexcept>
#include <vector>

// h_t = a_t * h_{t-1} + b_t along dim (time), from h_{-1} = h0 (zeros when null); a and b of one shape,
// h0 of that shape without dim. A parallel prefix scan (Hillis-Steele): log2(T) rounds of elementwise ops.
inline TensorPtr linear_scan(const TensorPtr& a_in, const TensorPtr& b_in, int dim = 1, const TensorPtr& h0 = nullptr) {
    if (a_in->shape != b_in->shape) throw std::invalid_argument("linear_scan: a and b must have one shape");
    int d = op_detail::wrap_dim(dim, a_in->ndim(), "linear_scan");
    int64_t T = a_in->shape[(size_t)d];
    auto a = a_in, b = b_in;
    for (int64_t k = 1; k < T; k *= 2) {
        auto shape = a->shape;
        shape[(size_t)d] = k;
        auto a_prev = cat({full(shape, 1.0f, a->device), narrow(a, d, 0, T - k)}, d);
        auto b_prev = cat({full(shape, 0.0f, b->device), narrow(b, d, 0, T - k)}, d);
        b = add(b, mul(a, b_prev));
        a = mul(a, a_prev);
    }
    return h0 ? add(b, mul(a, unsqueeze(h0, d))) : b;
}

// Causal depthwise convolution along time: x [B, T, C], weight [C, K]: y_t = sum_k w[:, k] x_{t - K + 1 + k}
inline TensorPtr causal_depthwise_conv1d(const TensorPtr& x, const TensorPtr& weight, const TensorPtr& bias = nullptr) {
    if (x->ndim() != 3 || weight->ndim() != 2 || weight->shape[0] != x->shape[2]) {
        throw std::invalid_argument("causal_depthwise_conv1d: x must be [B, T, C] and weight [C, K]");
    }
    int64_t T = x->shape[1], K = weight->shape[1];
    auto padded = pad(x, {0, 0, K - 1, 0});  // K - 1 zeros before the first step
    TensorPtr y;
    for (int64_t k = 0; k < K; ++k) {
        auto term = mul(narrow(padded, 1, k, T), reshape(narrow(weight, 1, k, 1), {1, 1, weight->shape[0]}));
        y = y ? add(y, term) : term;
    }
    return bias ? add(y, reshape(bias, {1, 1, bias->size()})) : y;
}

// Selective state-space block (Mamba): input-dependent step sizes and B, C over a diagonal state of size
// d_state per channel, gated by a parallel branch. Input and output [batch, time, d_model].
class MambaBlock : public Module {
public:
    int64_t d_model, d_inner, d_state, dt_rank, d_conv;
    Linear in_proj, x_proj, dt_proj, out_proj;
    std::shared_ptr<Tensor> conv_weight, conv_bias, A_log, D;

    explicit MambaBlock(int64_t d_model, int64_t d_state = 16, int64_t expand = 2, int64_t d_conv = 4, int64_t dt_rank = 0)
        : d_model(d_model), d_inner(expand * d_model), d_state(d_state), dt_rank(dt_rank > 0 ? dt_rank : (d_model + 15) / 16), d_conv(d_conv),
          in_proj((int)d_model, (int)(2 * expand * d_model), 0.0f, false),
          x_proj((int)(expand * d_model), (int)((dt_rank > 0 ? dt_rank : (d_model + 15) / 16) + 2 * d_state), 0.0f, false),
          dt_proj((int)(dt_rank > 0 ? dt_rank : (d_model + 15) / 16), (int)(expand * d_model)),
          out_proj((int)(expand * d_model), (int)d_model, 0.0f, false) {
        NoGradGuard no_grad;
        conv_weight = uniform({d_inner, d_conv}, -1.0f / std::sqrt((float)d_conv), 1.0f / std::sqrt((float)d_conv));
        conv_bias = full({d_inner}, 0.0f);
        // A = -[1, 2, ..., d_state] per channel (S4D-real initialization)
        std::vector<float> a((size_t)(d_inner * d_state));
        for (int64_t c = 0; c < d_inner; ++c)
            for (int64_t n = 0; n < d_state; ++n) a[(size_t)(c * d_state + n)] = std::log((float)(n + 1));
        A_log = tensor(a, {d_inner, d_state});
        D = full({d_inner}, 1.0f);
        // Step sizes start log-uniform in [1e-3, 1e-1]: the bias is softplus's inverse of them
        std::vector<float> bias((size_t)d_inner);
        auto u = rand({d_inner})->to_vector();
        for (int64_t c = 0; c < d_inner; ++c) {
            float dt = std::exp(u[(size_t)c] * (std::log(0.1f) - std::log(1e-3f)) + std::log(1e-3f));
            bias[(size_t)c] = dt + std::log(-std::expm1(-dt));
        }
        dt_proj.b = tensor(bias, {1, d_inner});
        for (auto* t : {&conv_weight, &conv_bias, &A_log, &D, &dt_proj.b}) (*t)->requires_grad = true;
    }

    TensorPtr forward(const TensorPtr& x_in) {
        if (x_in->ndim() != 3 || x_in->shape[2] != d_model) throw std::invalid_argument("MambaBlock: input must be [batch, time, d_model]");
        auto xz = in_proj.forward(x_in);
        auto x = narrow(xz, 2, 0, d_inner), z = narrow(xz, 2, d_inner, d_inner);
        x = silu(causal_depthwise_conv1d(contiguous(x), conv_weight, conv_bias));
        auto proj = x_proj.forward(x);
        auto dt = softplus(dt_proj.forward(narrow(proj, 2, 0, dt_rank)));         // [B, T, d_inner]
        auto Bm = narrow(proj, 2, dt_rank, d_state), Cm = narrow(proj, 2, dt_rank + d_state, d_state);  // [B, T, N]
        auto A = neg(exp(A_log));                                                 // [d_inner, N]
        auto dt4 = unsqueeze(dt, -1);                                             // [B, T, d_inner, 1]
        auto dA = exp(mul(dt4, A));                                               // [B, T, d_inner, N]
        auto dBx = mul(mul(dt4, unsqueeze(Bm, 2)), unsqueeze(x, -1));             // [B, T, d_inner, N]
        auto h = linear_scan(dA, dBx, 1);
        auto y = sum(mul(h, unsqueeze(Cm, 2)), -1, false);                       // [B, T, d_inner]
        y = add(y, mul(x, D));
        return run_hooks(x_in, out_proj.forward(mul(y, silu(z))));
    }

    void visit(ModuleVisitor& v) override {
        v.module("in_proj", in_proj);
        v.module("x_proj", x_proj);
        v.module("dt_proj", dt_proj);
        v.module("out_proj", out_proj);
        v.parameter("conv_weight", conv_weight);
        v.parameter("conv_bias", conv_bias);
        v.parameter("A_log", A_log);
        v.parameter("D", D);
    }
};

// minGRU: h_t = (1 - z_t) h_{t-1} + z_t h~_t with z and h~ from the input alone, so the whole sequence is
// one linear scan. Input [batch, time, d_in], output [batch, time, d_hidden].
class MinGRU : public Module {
public:
    Linear gate, candidate;
    explicit MinGRU(int64_t d_in, int64_t d_hidden) : gate((int)d_in, (int)d_hidden), candidate((int)d_in, (int)d_hidden) {}
    TensorPtr forward(const TensorPtr& x, const TensorPtr& h0 = nullptr) {
        auto z = sigmoid(gate.forward(x));
        auto h_tilde = candidate.forward(x);
        return run_hooks(x, linear_scan(rsub_scalar(1.0f, z), mul(z, h_tilde), 1, h0));
    }
    void visit(ModuleVisitor& v) override {
        v.module("gate", gate);
        v.module("candidate", candidate);
    }
};
