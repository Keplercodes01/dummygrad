#pragma once 
#include "tensor.h"
#include "functional.h"
#include "module.h"
#include "init.h"
#include "quant_weight.h"

// Linear / Fully-Connected Layer: x W + b, with W stored [in, out]. use_bias = false leaves b null.
//
// A low-rank adapter (LoRA, Hu et al. 2021) adds scale * x A B; enable_lora creates it, and add_lora
// (lora.h) does so across a model and freezes everything else.
//
// quantize() replaces W by int8 or 4-bit codes (see quant_weight.h): W is null afterwards and the layer is
// frozen except for its bias and adapter, so quantize, then add_lora, for QLoRA finetuning.
class Linear : public Module {
public:    
    std::shared_ptr<Tensor> W;
    std::shared_ptr<Tensor> b;  // null without a bias
    std::shared_ptr<QuantizedWeight> quant;  // non-null when quantized (W is then null)
    std::shared_ptr<Tensor> lora_A, lora_B;  // [in, rank], [rank, out]; null without an adapter
    float lora_scale = 0.0f, lora_dropout = 0.0f;

    Linear(int fan_in, int fan_out, float bias = 0.0f, bool use_bias = true) {
        W = kaiming({fan_in, fan_out});
        if (!use_bias) return;
        b = std::make_shared<Tensor>(std::vector<int64_t>{1, fan_out});
        b->fill_(bias);
        b->requires_grad = true;
    }

    int64_t in_features() const { return quant ? quant->shape[0] : W->shape[0]; }
    int64_t out_features() const { return quant ? quant->shape[1] : W->shape[1]; }
    Device device() const { return quant ? quant->device() : W->device; }
    // The weight [in, out] as a float tensor: W, or a dequantized copy
    std::shared_ptr<Tensor> weight() const { return quant ? quant->dequantize() : W; }

    // Replaces W by int8 or NF4 codes on W's device
    void quantize(QuantType type = QuantType::Int8, int64_t block = 64) {
        if (quant) return;
        quant = QuantizedWeight::quantize(W, type, block);
        W = nullptr;
    }
    // Back to a float W (frozen) from the codes
    void dequantize(DType dtype = DType::Float32) {
        if (!quant) return;
        W = quant->dequantize(dtype);
        W->requires_grad = false;
        quant = nullptr;
    }

    std::shared_ptr<Tensor> forward(const std::shared_ptr<Tensor>& x) {
        auto y = quant ? quantized_linear(x, quant, b) : linear(x, W, b);
        return run_hooks(x, lora_A ? add(y, lora_delta(x)) : y);
    }

    // Under autocast on a GPU, the output stays in the autocast dtype; otherwise the same as forward.
    // With an adapter, the sum is formed in fp32 (there is no half-precision add) and rounded once, so
    // the ops that follow (attention on adapted W_q, W_v) still run in half precision.
    std::shared_ptr<Tensor> forward_autocast(const std::shared_ptr<Tensor>& x) {
        DType ac = autocast_dtype();
        if (!lora_A) return run_hooks(x, quant ? quantized_linear(x, quant, b, ac) : linear(x, W, b, ac));
        auto y = forward(x);
        return (y->device == Device::CUDA && ac != DType::Float32) ? cast(y, ac) : y;
    }

    // Adds an adapter of the given rank; B starts at zero, so the output does not change until it trains
    void enable_lora(int rank, float alpha, float dropout_p = 0.0f) {
        if (rank < 1) throw std::invalid_argument("Linear::enable_lora: the rank must be positive");
        lora_A = std::make_shared<Tensor>(std::vector<int64_t>{in_features(), rank}, Device::CPU, DType::Float32, true);
        lora_B = std::make_shared<Tensor>(std::vector<int64_t>{rank, out_features()}, Device::CPU, DType::Float32, true);
        std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt((float)in_features()));
        for (int64_t i = 0; i < lora_A->size(); ++i) lora_A->data_ptr<float>()[i] = dist(g_gen);
        lora_B->fill_(0.0f);
        if (device() != Device::CPU) {
            lora_A = lora_A->to(device());
            lora_B = lora_B->to(device());
            lora_A->requires_grad = lora_B->requires_grad = true;
        }
        lora_scale = alpha / (float)rank;
        lora_dropout = dropout_p;
    }

    // Adds the adapter into W and removes it. The sum is formed in fp32 and rounded once to W's dtype.
    void merge_lora() {
        if (!lora_A) return;
        if (quant) throw std::runtime_error("Linear::merge_lora: the weight is quantized; dequantize() first");
        NoGradGuard no_grad;
        auto merged = add(W, mul_scalar(matmul(float32_input(lora_A), float32_input(lora_B)), lora_scale));
        if (merged->dtype != W->dtype) merged = merged->to(W->device, W->dtype);
        ops::make_contiguous(*W, *merged);
        lora_A = lora_B = nullptr;
    }

    void visit(ModuleVisitor& v) override {
        if (W) v.parameter("weight", W);
        if (quant) {
            v.buffer("weight_q", quant->data);
            v.buffer("weight_scale", quant->scale);
        }
        if (b) v.parameter("bias", b);
        if (lora_A) {
            v.parameter("lora_A", lora_A);
            v.parameter("lora_B", lora_B);
        }
    }

private:
    std::shared_ptr<Tensor> lora_delta(const std::shared_ptr<Tensor>& x) {
        // Scaled at rank width, the narrowest point
        auto in = dropout(x, lora_dropout, training_);
        return matmul(mul_scalar(matmul(in, lora_A), lora_scale), lora_B);
    }
};
