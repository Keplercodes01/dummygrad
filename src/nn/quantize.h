#pragma once
// Quantizing a model's Linear layers (see quant_weight.h for the formats).
//
//   auto model = load_pretrained("SmolLM-135M");                // or any Module
//   model.to(Device::CUDA);
//   quantize(model, QuantType::NF4, {}, {"lm_head"});           // all Linears but the output layer
//   add_lora(model, 16, 32.0f, {"W_q", "W_v"});                 // QLoRA: adapters train, codes stay frozen
//
// Quantized layers save their codes as buffers ("weight_q", "weight_scale") in state_dict, so a quantized
// model saves and loads as itself; quantize a freshly built model the same way before loading one.

#include "lora.h"
#include "module.h"

#include <string>
#include <vector>

// Quantizes every Linear whose name contains one of targets (all when empty) and none of skip; returns how
// many. Each quantized layer's bias stays trainable only if it was; the codes never train.
inline int quantize(Module& model, QuantType type = QuantType::Int8, const std::vector<std::string>& targets = {},
                    const std::vector<std::string>& skip = {}, int64_t block = 64) {
    int count = 0;
    for_each_linear(model, [&](const std::string& name, Linear& l) {
        bool wanted = targets.empty();
        for (const auto& t : targets) wanted = wanted || name.find(t) != std::string::npos;
        for (const auto& s : skip) wanted = wanted && name.find(s) == std::string::npos;
        if (!wanted || l.quant) return;
        l.quantize(type, block);
        ++count;
    });
    return count;
}
// Turns every quantized Linear back into a float one (frozen)
inline void dequantize(Module& model, DType dtype = DType::Float32) {
    for_each_linear(model, [&](const std::string&, Linear& l) { l.dequantize(dtype); });
}
// Bytes held by parameters and buffers (codes count at their packed size)
inline int64_t model_bytes(Module& model) {
    int64_t total = 0;
    for (auto& [name, t] : model.named_parameters()) total += t->size() * (int64_t)dtype_size(t->dtype);
    for (auto& [name, t] : model.named_buffers()) total += t->size() * (int64_t)dtype_size(t->dtype);
    return total;
}
