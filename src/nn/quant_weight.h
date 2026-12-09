#pragma once
// Quantized weights for Linear layers: int8 with one scale per output column (LLM.int8-style weight-only
// quantization, about 4x smaller than fp32), or 4-bit NF4 codes with one absmax per block of 64
// (QLoRA, Dettmers et al. 2023; about 7x smaller). The float weight is rebuilt on the fly for each
// matmul, on the weight's device (a CUDA kernel on the GPU), straight into the autocast dtype, and
// backward rebuilds it again instead of keeping it: a frozen quantized model plus LoRA adapters trains
// in about the memory of its codes. nn/quantize.h quantizes whole models.

#include "functional.h"
#ifdef USE_CUDA
#include "cuda/cuda_ops.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

enum class QuantType { Int8, NF4 };

namespace quant_detail {
// The 16 NF4 levels: quantiles of a standard normal, scaled to [-1, 1] (as in bitsandbytes)
inline const float* nf4_levels() {
    static const float v[16] = {-1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
                                -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
                                0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
                                0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};
    return v;
}
inline uint8_t nearest_nf4(float x) {
    const float* v = nf4_levels();
    uint8_t best = 0;
    float dist = std::fabs(x - v[0]);
    for (uint8_t i = 1; i < 16; ++i) {
        float d = std::fabs(x - v[i]);
        if (d < dist) {
            dist = d;
            best = i;
        }
    }
    return best;
}
inline bool is_float(DType d) { return d == DType::Float32 || d == DType::Float16 || d == DType::BFloat16; }
}  // namespace quant_detail

struct QuantizedWeight {
    QuantType type = QuantType::Int8;
    std::vector<int64_t> shape;  // of the float weight: [in, out]
    int64_t block = 64;          // NF4 only
    std::shared_ptr<Tensor> data;   // Int8: codes [in, out]; NF4: [ceil(n / 2)] bytes of packed 4-bit codes
    std::shared_ptr<Tensor> scale;  // Int8: [out]; NF4: [ceil(n / block)] block absmax. Float32.

    // Quantizes a 2-D float weight; the codes go to the weight's device
    static std::shared_ptr<QuantizedWeight> quantize(const std::shared_ptr<Tensor>& w, QuantType type, int64_t block = 64) {
        if (!w || w->ndim() != 2) throw std::invalid_argument("QuantizedWeight: the weight must be 2-D [in, out]");
        if (block < 2 || block % 2 != 0) throw std::invalid_argument("QuantizedWeight: the NF4 block size must be even");
        NoGradGuard no_grad;
        auto host = contiguous(w->to(Device::CPU, DType::Float32));
        const float* p = host->data_ptr<float>();
        auto q = std::make_shared<QuantizedWeight>();
        q->type = type;
        q->shape = w->shape;
        q->block = block;
        int64_t rows = w->shape[0], cols = w->shape[1], n = rows * cols;
        if (type == QuantType::Int8) {
            q->data = std::make_shared<Tensor>(w->shape, Device::CPU, DType::Int8, false);
            q->scale = std::make_shared<Tensor>(std::vector<int64_t>{cols}, Device::CPU, DType::Float32, false);
            int8_t* d = q->data->data_ptr<int8_t>();
            float* s = q->scale->data_ptr<float>();
            for (int64_t c = 0; c < cols; ++c) {
                float m = 0.0f;
                for (int64_t r = 0; r < rows; ++r) m = std::max(m, std::fabs(p[r * cols + c]));
                s[c] = m > 0.0f ? m / 127.0f : 1.0f;
            }
            for (int64_t i = 0; i < n; ++i) {
                float v = std::nearbyint(p[i] / s[i % cols]);
                d[i] = (int8_t)std::max(-127.0f, std::min(127.0f, v));
            }
        } else {
            int64_t blocks = (n + block - 1) / block;
            q->data = std::make_shared<Tensor>(std::vector<int64_t>{(n + 1) / 2}, Device::CPU, DType::Int8, false);
            q->scale = std::make_shared<Tensor>(std::vector<int64_t>{blocks}, Device::CPU, DType::Float32, false);
            auto* d = static_cast<uint8_t*>(q->data->data_ptr<void>());
            float* s = q->scale->data_ptr<float>();
            std::fill(d, d + (n + 1) / 2, (uint8_t)0);
            for (int64_t b = 0; b < blocks; ++b) {
                float m = 0.0f;
                for (int64_t i = b * block; i < std::min(n, (b + 1) * block); ++i) m = std::max(m, std::fabs(p[i]));
                s[b] = m > 0.0f ? m : 1.0f;
            }
            for (int64_t i = 0; i < n; ++i) {
                uint8_t code = quant_detail::nearest_nf4(p[i] / s[i / block]);
                d[i >> 1] |= (i & 1) ? (uint8_t)(code << 4) : code;
            }
        }
        if (w->device != Device::CPU) q->to(w->device);
        return q;
    }

    Device device() const { return data->device; }
    void to(Device device) {
        data = data->to(device);
        scale = scale->to(device);
    }
    // Memory the codes and scales take
    int64_t bytes() const { return data->size() + scale->size() * (int64_t)dtype_size(scale->dtype); }

    // The float weight [in, out] in dtype (Float32, Float16 or BFloat16), on the codes' device
    std::shared_ptr<Tensor> dequantize(DType dtype = DType::Float32) const {
        if (!quant_detail::is_float(dtype)) throw std::invalid_argument("QuantizedWeight::dequantize: needs a float dtype");
        NoGradGuard no_grad;
        auto s = scale->dtype == DType::Float32 ? scale : scale->to(scale->device, DType::Float32);  // Module::to may convert it
        int64_t rows = shape[0], cols = shape[1], n = rows * cols;
#ifdef USE_CUDA
        if (data->device == Device::CUDA) {
            auto out = std::make_shared<Tensor>(shape, Device::CUDA, dtype, false);
            if (type == QuantType::Int8) {
                cuda::dequantize_int8(data->data_ptr<int8_t>(), s->data_ptr<float>(), out->data_ptr<void>(), dtype, rows, cols);
            } else {
                cuda::dequantize_nf4(static_cast<const uint8_t*>(data->data_ptr<void>()), s->data_ptr<float>(), out->data_ptr<void>(), dtype, n, block);
            }
            return out;
        }
#endif
        auto hd = data->device == Device::CPU ? data : data->to(Device::CPU);
        auto hs = s->device == Device::CPU ? s : s->to(Device::CPU);
        auto out = std::make_shared<Tensor>(shape, Device::CPU, DType::Float32, false);
        float* o = out->data_ptr<float>();
        const float* sc = hs->data_ptr<float>();
        if (type == QuantType::Int8) {
            const int8_t* d = hd->data_ptr<int8_t>();
            for (int64_t i = 0; i < n; ++i) o[i] = (float)d[i] * sc[i % cols];
        } else {
            const auto* d = static_cast<const uint8_t*>(hd->data_ptr<void>());
            const float* levels = quant_detail::nf4_levels();
            for (int64_t i = 0; i < n; ++i) {
                uint8_t byte = d[i >> 1];
                o[i] = levels[(i & 1) ? (byte >> 4) : (byte & 0x0f)] * sc[i / block];
            }
        }
        if (data->device == Device::CPU && dtype == DType::Float32) return out;
        return out->to(data->device, dtype);
    }
};

// x @ dequantize(w) + b, keeping only the codes for backward (dx is computed from a fresh dequantization;
// the weight itself gets no gradient). out_dtype as in linear().
inline TensorPtr quantized_linear(const TensorPtr& x, const std::shared_ptr<QuantizedWeight>& w, const TensorPtr& b = nullptr,
                                  DType out_dtype = DType::Float32) {
    DG_PROFILE_OP("quantized_linear");
    if (x->shape.back() != w->shape[0]) {
        throw std::invalid_argument("quantized_linear: input " + shape_string(x->shape) + " does not match weight " + shape_string(w->shape));
    }
    DType wdt = (x->device == Device::CUDA && out_dtype != DType::Float32) ? out_dtype : DType::Float32;
    TensorPtr out;
    {
        NoGradGuard no_grad;
        out = linear(x, w->dequantize(wdt), b, out_dtype)->detach();
    }
    DType x_dtype = x->dtype;
    auto b_shape = b ? b->shape : std::vector<int64_t>{};
    TensorList inputs{x};
    if (b) inputs.push_back(b);
    return make_op("quantized_linear", out, inputs, {}, [w, wdt, x_dtype, b_shape](const OpContext& c, const TensorPtr& g) -> TensorList {
        TensorList grads(b_shape.empty() ? 1 : 2);
        if (c.needs(0)) {
            auto dx = matmul(g, transpose(w->dequantize(g->dtype == wdt ? wdt : DType::Float32), 0, 1));
            if (dx->dtype != x_dtype && quant_detail::is_float(x_dtype)) dx = cast(dx, x_dtype);
            grads[0] = dx;
        }
        if (!b_shape.empty() && c.needs(1)) grads[1] = sum_to(float32_input(g), b_shape);
        return grads;
    });
}
