#pragma once
#include "tensor.h"
#include "functional.h"
#include "module.h"
#include "linear.h"
#include "layernorm.h"
#include "ops.h"
#include <cmath>
#include <vector>
#include <memory>
#include <algorithm>
#include <unordered_set>

// ============================================================================
// 1. RMSNorm (Root Mean Square Layer Normalization)
//    Used in LLaMA 1/2/3, Mistral, Gemma, DeepSeek, and modern LLMs.
//    Unlike standard LayerNorm, RMSNorm does not subtract the mean,
//    yielding higher training throughput with identical convergence.
// ============================================================================

namespace rmsnorm_detail {

inline void forward_host(const float* x, const float* gamma, float* out, float* inv_rms, int64_t rows, int64_t cols, float eps) {
    parallel_for(0, rows, row_grain(cols), [=](int64_t begin, int64_t end) {
        for (int64_t row = begin; row < end; ++row) {
            const float* xr = x + row * cols;
            float* o = out + row * cols;
            float irms = 1.0f / std::sqrt(lane_sum(cols, [=](int64_t j) { return xr[j] * xr[j]; }) / (float)cols + eps);
            inv_rms[row] = irms;
            for (int64_t j = 0; j < cols; ++j) o[j] = xr[j] * irms * gamma[j];
        }
    });
}

// dx = irms * (u - x * irms^2 * mean(u * x)) with u = grad * gamma;  dgamma = sum_rows(grad * x * irms)
inline void backward_host(const float* grad, const float* x, const float* gamma, const float* inv_rms,
                          float* gx, float* ggamma, int64_t rows, int64_t cols) {
    if (gx) {
        parallel_for(0, rows, row_grain(cols), [=](int64_t begin, int64_t end) {
            for (int64_t row = begin; row < end; ++row) {
                const float* xr = x + row * cols;
                const float* gr = grad + row * cols;
                float* o = gx + row * cols;
                float irms = inv_rms[row];
                float dot = lane_sum(cols, [=](int64_t j) { return gr[j] * gamma[j] * xr[j]; });
                float factor = irms * irms * dot / (float)cols;
                for (int64_t j = 0; j < cols; ++j) o[j] = irms * (gr[j] * gamma[j] - xr[j] * factor);
            }
        });
    }
    if (!ggamma) return;
    // Columns split over threads, rows in order: the sums do not depend on the thread count
    parallel_for(0, cols, std::max<int64_t>(16, 32768 / std::max<int64_t>(1, rows)), [=](int64_t b, int64_t e) {
        std::fill(ggamma + b, ggamma + e, 0.0f);
        for (int64_t row = 0; row < rows; ++row) {
            const float* xr = x + row * cols;
            const float* gr = grad + row * cols;
            float irms = inv_rms[row];
            for (int64_t j = b; j < e; ++j) ggamma[j] += gr[j] * xr[j] * irms;
        }
    });
}

}  // namespace rmsnorm_detail

struct RMSNormBackward : public Node {
    inline std::vector<std::shared_ptr<Tensor>> apply_graph(const std::vector<std::shared_ptr<Tensor>>& grads) override;
    std::shared_ptr<Tensor> x, gamma, inv_rms;
    int64_t rows, cols;
    float eps;

    RMSNormBackward(std::shared_ptr<Tensor> x, std::shared_ptr<Tensor> gamma, std::shared_ptr<Tensor> inv_rms,
                    int64_t rows, int64_t cols, float eps)
        : x(std::move(x)), gamma(std::move(gamma)), inv_rms(std::move(inv_rms)), rows(rows), cols(cols), eps(eps) {}

    void release_variables() override {
        x.reset();
        gamma.reset();
        inv_rms.reset();
    }

    std::vector<std::shared_ptr<Tensor>> apply(const std::vector<std::shared_ptr<Tensor>>& grads) override {
        if (grads.empty() || !grads[0] || !x || !gamma || !inv_rms) return {nullptr, nullptr};
        bool need_x = next_edges.size() > 0 && next_edges[0].function;
        bool need_g = next_edges.size() > 1 && next_edges[1].function;
        auto g = grads[0];
        Device dev = x->device;
        std::shared_ptr<Tensor> gx, gg;
#ifdef USE_CUDA
        if (dev == Device::CUDA) {
            if (need_x) gx = std::make_shared<Tensor>(x->shape, dev, x->dtype, false);
            if (need_g) gg = std::make_shared<Tensor>(gamma->shape, dev, gamma->dtype, false);
            // The gradient comes in the output's dtype: half precision when the forward wrote it (autocast)
            auto gc = contiguous(g);
            cuda::rmsnorm_backward(gc->data_ptr<void>(), gc->dtype, x->data_ptr<float>(), gamma->data_ptr<float>(), inv_rms->data_ptr<float>(),
                                   gx ? gx->data_ptr<float>() : nullptr, gg ? gg->data_ptr<float>() : nullptr, rows, cols);
            return {gx, gg};
        }
#endif
        auto host = [](const std::shared_ptr<Tensor>& t) { return t->device == Device::CPU ? t : t->cpu(); };
        auto gh = host(float32_input(g)), xh = host(x), gmh = host(gamma), ih = host(inv_rms);
        if (need_x) gx = std::make_shared<Tensor>(x->shape, Device::CPU, x->dtype, false);
        if (need_g) gg = std::make_shared<Tensor>(gamma->shape, Device::CPU, gamma->dtype, false);
        rmsnorm_detail::backward_host(gh->data_ptr<float>(), xh->data_ptr<float>(), gmh->data_ptr<float>(), ih->data_ptr<float>(),
                                      gx ? gx->data_ptr<float>() : nullptr, gg ? gg->data_ptr<float>() : nullptr, rows, cols);
        if (dev != Device::CPU) {
            if (gx) gx = gx->to(dev);
            if (gg) gg = gg->to(dev);
        }
        return {gx, gg};
    }
};

inline TensorList RMSNormBackward::apply_graph(const TensorList& g) {
    auto xv = reshape(graph_input(*this, 0, x), {rows, cols});
    auto gm = graph_input(*this, 1, gamma);
    auto u = reshape(g[0], {rows, cols});
    auto irms = rsqrt(add_scalar(mean(square(xv), -1, true), eps));
    auto ug = mul(u, gm);
    auto dx = mul(irms, sub(ug, mul(xv, mul(square(irms), mean(mul(ug, xv), -1, true)))));
    return {reshape(dx, x->shape), reshape(sum(mul(u, mul(xv, irms)), 0, false), gamma->shape)};
}

// RMSNorm over the last dimension: x / sqrt(mean(x^2) + eps) * gamma
class RMSNorm : public Module {
public:
    std::shared_ptr<Tensor> gamma;
    float eps;

    RMSNorm(int features, float eps = 1e-6f) : eps(eps) {
        gamma = std::make_shared<Tensor>(std::vector<int64_t>{features});
        gamma->fill_(1.0f);
        gamma->requires_grad = true;
    }

    std::shared_ptr<Tensor> forward(const std::shared_ptr<Tensor>& x_in) {
        DG_PROFILE_OP("rms_norm");
        if (!x_in) throw std::runtime_error("RMSNorm: input tensor is null");
        auto x = contiguous(float32_input(x_in));
        if (x->ndim() < 1) throw std::runtime_error("RMSNorm: input tensor must be at least 1D");
        int64_t cols = x->shape.back();
        if (cols != gamma->shape[0]) {
            throw std::runtime_error("RMSNorm: feature dimension mismatch, expected " + std::to_string(gamma->shape[0]) +
                                     " but got " + std::to_string(cols));
        }
        if (gamma->device != x->device) throw std::runtime_error("RMSNorm: input and gamma are on different devices");
        int64_t rows = x->size() / cols;
        Device dev = x->device;
        // On a GPU under autocast the output is written in its dtype: the GEMMs after it read it as it is, and the
        // gradients they return, and their sum, stay in half precision
        DType od = dev == Device::CUDA ? autocast_dtype() : x->dtype;
        auto out = std::make_shared<Tensor>(x->shape, dev, od, false);
        auto inv_rms = std::make_shared<Tensor>(std::vector<int64_t>{rows}, dev, x->dtype, false);

#ifdef USE_CUDA
        if (dev == Device::CUDA) {
            cuda::rmsnorm_forward(x->data_ptr<float>(), gamma->data_ptr<float>(), out->data_ptr<void>(), out->dtype,
                                  inv_rms->data_ptr<float>(), rows, cols, eps);
        } else
#endif
        if (dev == Device::CPU) {
            rmsnorm_detail::forward_host(x->data_ptr<float>(), gamma->data_ptr<float>(), out->data_ptr<float>(),
                                         inv_rms->data_ptr<float>(), rows, cols, eps);
        } else {
            auto xh = x->cpu(), gh = gamma->cpu();
            auto oh = std::make_shared<Tensor>(x->shape, Device::CPU, x->dtype, false);
            auto ih = std::make_shared<Tensor>(std::vector<int64_t>{rows}, Device::CPU, x->dtype, false);
            rmsnorm_detail::forward_host(xh->data_ptr<float>(), gh->data_ptr<float>(), oh->data_ptr<float>(),
                                         ih->data_ptr<float>(), rows, cols, eps);
            out = oh->to(dev);
            inv_rms = ih->to(dev);
        }

        bool req_grad = needs_grad(x) || needs_grad(gamma);
        out->requires_grad = req_grad;
        if (req_grad) {
            auto grad_fn = std::make_shared<RMSNormBackward>(x, gamma, inv_rms, rows, cols, eps);
            grad_fn->add_next_edge(get_grad_edge(x).function);
            grad_fn->add_next_edge(get_grad_edge(gamma).function);
            out->grad_fn = grad_fn;
        }
        return run_hooks(x_in, out);
    }

    void visit(ModuleVisitor& v) override { v.parameter("gamma", gamma); }
};

// ============================================================================
// 2. RoPE (Rotary Position Embeddings)
//    Used across modern architectures (LLaMA 3, Gemma, Mistral, Falcon, Qwen)
//    Applies continuous coordinate rotation to Query and Key representations.
// ============================================================================

// Stretching RoPE to longer contexts, as Hugging Face configs describe it
struct RopeScaling {
    enum class Type { None, Linear, Llama3 };
    Type type = Type::None;
    float factor = 1.0f;
    float low_freq_factor = 1.0f, high_freq_factor = 4.0f;  // Llama3
    float original_max_positions = 8192.0f;                 // Llama3

    // The rotation frequency to use instead of freq
    float apply(float freq) const {
        if (type == Type::None) return freq;
        if (type == Type::Linear) return freq / factor;
        const float wavelength = 2.0f * 3.14159265358979323846f / freq;
        const float low = original_max_positions / low_freq_factor, high = original_max_positions / high_freq_factor;
        if (wavelength < high) return freq;
        if (wavelength > low) return freq / factor;
        float smooth = (original_max_positions / wavelength - low_freq_factor) / (high_freq_factor - low_freq_factor);
        return (1.0f - smooth) * freq / factor + smooth * freq;
    }
};

// Precomputes the cosine and sine tables for RoPE
// Returns a pair of Tensors: {cos_freqs, sin_freqs}, each of shape [max_seq_len, dim / 2]
inline std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> precompute_freqs_cis(
    int dim, int max_seq_len, float theta = 10000.0f, const RopeScaling& scaling = {}
) {
    int half_dim = dim / 2;
    auto cos_t = std::make_shared<Tensor>(std::vector<int64_t>{max_seq_len, half_dim});
    auto sin_t = std::make_shared<Tensor>(std::vector<int64_t>{max_seq_len, half_dim});

    float* cos_ptr = cos_t->data_ptr<float>();
    float* sin_ptr = sin_t->data_ptr<float>();

    for (int i = 0; i < half_dim; ++i) {
        float freq = scaling.apply(1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(dim)));
        for (int m = 0; m < max_seq_len; ++m) {
            float val = static_cast<float>(m) * freq;
            cos_ptr[m * half_dim + i] = std::cos(val);
            sin_ptr[m * half_dim + i] = std::sin(val);
        }
    }
    return {cos_t, sin_t};
}

namespace rope_detail {

// Rotates interleaved pairs (2j, 2j + 1) of each head vector by position * freq_j; inverse = true
// rotates by the negative angle (the backward pass: R(-theta) = R(theta)^T)
inline void rotate_host(const float* in, const float* cos_t, const float* sin_t, float* out, int batch_size, int seq_len,
                        int n_heads, int head_dim, int start_pos, bool inverse) {
    const int64_t half_dim = head_dim / 2, heads = n_heads, seq = seq_len, start = start_pos;
    const float sign = inverse ? -1.0f : 1.0f;
    parallel_for(0, (int64_t)batch_size * seq, std::max<int64_t>(1, 16384 / std::max<int64_t>(1, heads * head_dim)), [=](int64_t begin, int64_t end) {
        for (int64_t row = begin; row < end; ++row) {
            const float* c = cos_t + (start + row % seq) * half_dim;
            const float* s = sin_t + (start + row % seq) * half_dim;
            for (int64_t h = 0; h < heads; ++h) {
                const float* x = in + (row * heads + h) * 2 * half_dim;
                float* o = out + (row * heads + h) * 2 * half_dim;
                for (int64_t j = 0; j < half_dim; ++j) {
                    float x0 = x[2 * j], x1 = x[2 * j + 1], sn = sign * s[j];
                    o[2 * j] = x0 * c[j] - x1 * sn;
                    o[2 * j + 1] = x0 * sn + x1 * c[j];
                }
            }
        }
    });
}

}  // namespace rope_detail

// Autograd Node for Rotary Position Embedding. Needs only the tables and the input's shape.
struct RoPEBackward : public Node {
    inline std::vector<std::shared_ptr<Tensor>> apply_graph(const std::vector<std::shared_ptr<Tensor>>& grads) override;
    std::vector<int64_t> x_shape;
    std::shared_ptr<Tensor> cos_freqs, sin_freqs;
    int start_pos;
    int batch_size, seq_len, n_heads, head_dim;

    RoPEBackward(std::vector<int64_t> x_shape, std::shared_ptr<Tensor> cos_freqs, std::shared_ptr<Tensor> sin_freqs,
                 int start_pos, int batch_size, int seq_len, int n_heads, int head_dim)
        : x_shape(std::move(x_shape)), cos_freqs(std::move(cos_freqs)), sin_freqs(std::move(sin_freqs)),
          start_pos(start_pos), batch_size(batch_size), seq_len(seq_len), n_heads(n_heads), head_dim(head_dim) {}

    void release_variables() override {
        cos_freqs.reset();
        sin_freqs.reset();
    }

    std::vector<std::shared_ptr<Tensor>> apply(const std::vector<std::shared_ptr<Tensor>>& grads) override {
        if (grads.empty() || !grads[0] || !cos_freqs || !sin_freqs) return {nullptr};
        auto dout = grads[0];  // dense: the engine densifies grads
        Device dev = dout->device;

#ifdef USE_CUDA
        if (dev == Device::CUDA && cos_freqs->device == Device::CUDA && sin_freqs->device == Device::CUDA) {
            auto dx = std::make_shared<Tensor>(x_shape, Device::CUDA, dout->dtype, false);
            cuda::rope_backward(dout->data_ptr<void>(), cos_freqs->data_ptr<float>(), sin_freqs->data_ptr<float>(),
                                dx->data_ptr<void>(), batch_size, seq_len, n_heads, head_dim, start_pos, dout->dtype);
            return {dx};
        }
#endif
        auto host = [](const std::shared_ptr<Tensor>& t) { return t->device == Device::CPU ? t : t->cpu(); };
        auto dh = host(dout), ch = host(cos_freqs), sh = host(sin_freqs);
        auto dx = std::make_shared<Tensor>(x_shape, Device::CPU, DType::Float32, false);
        rope_detail::rotate_host(dh->data_ptr<float>(), ch->data_ptr<float>(), sh->data_ptr<float>(), dx->data_ptr<float>(),
                                 batch_size, seq_len, n_heads, head_dim, start_pos, /*inverse=*/true);
        return {(dev == Device::CPU) ? dx : dx->to(dev)};
    }
};

// Applies Rotary Position Embedding to Query or Key tensor x
// Supports 4D [batch, seq_len, n_heads, head_dim], 3D [batch, seq_len, head_dim], and 2D [seq_len, head_dim].
// cos_freqs and sin_freqs are [max_seq_len, head_dim / 2] (precompute_freqs_cis); positions
// start_pos .. start_pos + seq_len - 1 must lie inside them.
inline std::shared_ptr<Tensor> apply_rotary_emb(
    const std::shared_ptr<Tensor>& x_in,
    const std::shared_ptr<Tensor>& cos_freqs_in,
    const std::shared_ptr<Tensor>& sin_freqs_in,
    int start_pos = 0
) {
    DG_PROFILE_OP("rope");
    if (!x_in || !cos_freqs_in || !sin_freqs_in) throw std::runtime_error("apply_rotary_emb: null tensor passed");
    auto x = contiguous(native_input(x_in));
    auto cos_freqs = make_contiguous(float32_input(cos_freqs_in));
    auto sin_freqs = make_contiguous(float32_input(sin_freqs_in));
    int ndim = x->ndim();
    if (ndim < 2) throw std::runtime_error("apply_rotary_emb: tensor must be at least 2D (seq_len, head_dim)");
    int head_dim = x->shape[ndim - 1];
    int n_heads = (ndim == 4) ? x->shape[2] : 1;
    int seq_len = x->shape[ndim - 2 - (ndim == 4 ? 1 : 0)];
    int batch_size = (int)(x->size() / ((int64_t)seq_len * n_heads * head_dim));

    if (head_dim % 2 != 0) {
        throw std::invalid_argument("RoPE head dimension must be even, got: " + std::to_string(head_dim));
    }
    // The kernels read table row start_pos + s for every position s, unchecked
    if (cos_freqs->ndim() != 2 || cos_freqs->shape != sin_freqs->shape || cos_freqs->shape[1] != head_dim / 2) {
        throw std::invalid_argument("apply_rotary_emb: cos/sin tables must both be [max_seq_len, " + std::to_string(head_dim / 2) +
                                    "] for head dimension " + std::to_string(head_dim));
    }
    if (start_pos < 0 || (int64_t)start_pos + seq_len > cos_freqs->shape[0]) {
        throw std::out_of_range("apply_rotary_emb: positions " + std::to_string(start_pos) + ".." +
                                std::to_string((int64_t)start_pos + seq_len - 1) + " exceed the RoPE tables' " +
                                std::to_string(cos_freqs->shape[0]) + " positions (max_seq_len)");
    }
    if (cos_freqs->device != x->device || sin_freqs->device != x->device) {
        throw std::invalid_argument("apply_rotary_emb: input and tables are on different devices");
    }

    Device dev = x->device;
    auto out = std::make_shared<Tensor>(x->shape, dev, x->dtype, false);
#ifdef USE_CUDA
    if (dev == Device::CUDA) {
        cuda::rope_forward(x->data_ptr<void>(), cos_freqs->data_ptr<float>(), sin_freqs->data_ptr<float>(),
                           out->data_ptr<void>(), batch_size, seq_len, n_heads, head_dim, start_pos, x->dtype);
    } else
#endif
    {
        auto host = [](const std::shared_ptr<Tensor>& t) { return t->device == Device::CPU ? t : t->cpu(); };
        auto xh = host(x), ch = host(cos_freqs), sh = host(sin_freqs);
        auto oh = (dev == Device::CPU) ? out : std::make_shared<Tensor>(x->shape, Device::CPU, DType::Float32, false);
        rope_detail::rotate_host(xh->data_ptr<float>(), ch->data_ptr<float>(), sh->data_ptr<float>(), oh->data_ptr<float>(),
                                 batch_size, seq_len, n_heads, head_dim, start_pos, /*inverse=*/false);
        if (dev != Device::CPU) out = oh->to(dev);
    }

    out->requires_grad = needs_grad(x);
    if (needs_grad(x)) {
        auto grad_fn = std::make_shared<RoPEBackward>(x->shape, cos_freqs, sin_freqs, start_pos, batch_size, seq_len,
                                                      n_heads, head_dim);
        grad_fn->add_next_edge(get_grad_edge(x).function);
        out->grad_fn = grad_fn;
    }
    return out;
}

// The gradient rotates back: the same rotation with the sign of the sines flipped
inline TensorList RoPEBackward::apply_graph(const TensorList& g) {
    return {reshape(apply_rotary_emb(g[0], cos_freqs, neg(sin_freqs), start_pos), x_shape)};
}

// ============================================================================
// 3. SwiGLU (Swish Gated Linear Unit)
//    Standard Feed-Forward Network in modern LLMs (LLaMA 3, PaLM, Mistral).
//    SwiGLU(x) = (SiLU(x * W_gate) * (x * W_up)) * W_down
// ============================================================================

class SwiGLU : public Module {
public:
    Linear w_gate;
    Linear w_up;
    Linear w_down;

    // hidden_features is typically int(2.0f / 3.0f * 4.0f * in_features), rounded to multiple of 256
    SwiGLU(int in_features, int hidden_features = 0, bool bias = true)
        : w_gate(in_features, hidden_features > 0 ? hidden_features : static_cast<int>(8.0f * in_features / 3.0f), 0.0f, bias),
          w_up(in_features,   hidden_features > 0 ? hidden_features : static_cast<int>(8.0f * in_features / 3.0f), 0.0f, bias),
          w_down(hidden_features > 0 ? hidden_features : static_cast<int>(8.0f * in_features / 3.0f), in_features, 0.0f, bias) {}

    std::shared_ptr<Tensor> forward(const std::shared_ptr<Tensor>& x) {
        // silu(x W_gate) * (x W_up), one kernel on a GPU, then back down to in_features
        auto h = silu_mul(w_gate.forward_autocast(x), w_up.forward_autocast(x));
        return run_hooks(x, w_down.forward(h));
    }

    void visit(ModuleVisitor& v) override {
        v.module("w_gate", w_gate);
        v.module("w_up", w_up);
        v.module("w_down", w_down);
    }
};

// ============================================================================
// 4. Gradient Clipping by Global L2 Norm
//    Prevents exploding gradients in deep LLM training.
//    Matches PyTorch's torch.nn.utils.clip_grad_norm_ semantics.
// ============================================================================

inline float clip_grad_norm_(const std::vector<std::shared_ptr<Tensor>>& parameters, float max_norm) {
    // Each gradient once (a tied weight may be listed twice), dense, so it can be scaled in place.
    // Gradients belong to their parameters (adopted or accumulated into fresh buffers), so
    // scaling them in place changes nothing else.
    std::vector<std::shared_ptr<Tensor>> grads;
    std::unordered_set<const Tensor*> seen;
    for (const auto& p : parameters) {
        if (!p || !p->grad || !seen.insert(p.get()).second) continue;
        if (p->grad->dtype != DType::Float32) throw std::runtime_error("clip_grad_norm_: gradients must be Float32");
        if (!p->grad->is_contiguous()) p->grad = make_contiguous(p->grad);
        grads.push_back(p->grad);
    }

    // Accumulate in double: summing millions of squared floats in float loses precision
    double total_sq = 0.0;
#ifdef USE_CUDA
    std::vector<const float*> device_grads;
    std::vector<float*> device_targets;
    std::vector<int64_t> device_sizes;
#endif
    for (const auto& g : grads) {
#ifdef USE_CUDA
        if (g->device == Device::CUDA) {
            // Reduced on the GPU below, all gradients in one launch with a single host copy
            device_grads.push_back(g->data_ptr<float>());
            device_targets.push_back(g->data_ptr<float>());
            device_sizes.push_back(g->size());
            continue;
        }
#endif
        auto h = (g->device == Device::CPU) ? g : g->cpu();
        const float* d = h->data_ptr<float>();
        total_sq += parallel_sum(h->size(), [=](int64_t b, int64_t e) {
            double acc = 0.0;
            for (int64_t i = b; i < e; ++i) acc += (double)d[i] * (double)d[i];
            return acc;
        });
    }
#ifdef USE_CUDA
    total_sq += cuda::sum_of_squares(device_grads, device_sizes);
#endif
    float total_norm = (float)std::sqrt(total_sq);

    if (total_norm > max_norm) {
        float scale = max_norm / (total_norm + 1e-6f);
        for (const auto& g : grads) g->storage->bump_version();  // scaled in place below
#ifdef USE_CUDA
        cuda::scale_buffers(device_targets, device_sizes, scale);
#endif
        for (const auto& g : grads) {
            if (g->device == Device::CUDA) continue;
            if (g->device == Device::CPU || g->device == Device::MPS) {
                float* d = g->data_ptr<float>();
                host_loop(g->size(), [=](int64_t i) { d[i] *= scale; });
            } else {
                NoGradGuard no_grad;
                ops::make_contiguous(*g, *mul_scalar(g, scale));
            }
        }
    }
    return total_norm;
}

// ============================================================================
// 5. CosineAnnealingLR (Cosine Annealing with Linear Warmup)
//    Gold-standard learning rate scheduler for LLM pretraining.
// ============================================================================

class CosineAnnealingLR {
public:
    float base_lr;
    float min_lr;
    int max_steps;
    int warmup_steps;
    int current_step;

    CosineAnnealingLR(float base_lr, int max_steps, int warmup_steps = 0, float min_lr = 0.0f)
        : base_lr(base_lr), min_lr(min_lr), max_steps(max_steps), warmup_steps(warmup_steps), current_step(0) {}

    float get_lr() const {
        if (current_step < warmup_steps) {
            return base_lr * static_cast<float>(current_step + 1) / static_cast<float>(std::max(1, warmup_steps));
        }
        if (current_step >= max_steps) {
            return min_lr;
        }
        float progress = static_cast<float>(current_step - warmup_steps) /
                         static_cast<float>(std::max(1, max_steps - warmup_steps));
        const float PI = 3.14159265358979323846f;
        return min_lr + 0.5f * (base_lr - min_lr) * (1.0f + std::cos(progress * PI));
    }

    void step() {
        current_step++;
    }
};
