#pragma once
// Interpretability tools built on module hooks (see inspect.h for caching, patching and ablation):
//
//   SparseAutoencoder sae(d_model, 16 * d_model, /*k=*/32);       // TopK SAE (Gao et al., 2024)
//   auto out = sae.forward(activations);                          // out.loss, out.latents, out.reconstruction
//   out.loss->backward(); opt.step(sae.parameters()); sae.normalize_decoder();
//
//   auto per_layer = logit_lens(model, ids);                       // [B, T, V] logits read after every block
//   auto probe = train_linear_probe(features, labels, classes);    // how linearly decodable a property is

#include "functional.h"
#include "init.h"
#include "layers.h"
#include "module.h"
#include "optim.h"

#include <functional>
#include <stdexcept>
#include <vector>

// ---------------------------------------------------------------------------------------------
// Sparse autoencoders for dictionary learning on activations
// ---------------------------------------------------------------------------------------------

class SparseAutoencoder : public Module {
public:
    int64_t d_in, d_latent;
    int64_t k;          // > 0: keep the k largest latents per row (TopK); 0: ReLU with an L1 penalty
    float l1_coeff;     // the L1 penalty's weight (ReLU SAEs only)
    TensorPtr W_enc, b_enc, W_dec, b_dec;  // W_enc [d_in, d_latent], W_dec [d_latent, d_in]

    struct Output {
        TensorPtr reconstruction, latents;  // [N, d_in], [N, d_latent]
        TensorPtr loss;                     // reconstruction MSE (+ L1 for ReLU SAEs)
        TensorPtr mse;
        float l0 = 0.0f;                    // mean number of active latents per row
    };

    SparseAutoencoder(int64_t d_in, int64_t d_latent, int64_t k = 0, float l1_coeff = 1e-3f)
        : d_in(d_in), d_latent(d_latent), k(k), l1_coeff(l1_coeff) {
        if (k < 0 || k > d_latent) throw std::invalid_argument("SparseAutoencoder: k must be in [0, d_latent]");
        // Decoder rows of unit norm, encoder its transpose (as in Anthropic's and OpenAI's SAE recipes)
        W_dec = normal({d_latent, d_in});
        W_dec->requires_grad = true;
        normalize_decoder();
        {
            NoGradGuard no_grad;
            W_enc = make_contiguous(transpose(W_dec, 0, 1))->detach();
        }
        W_enc->requires_grad = true;
        b_enc = zeros({d_latent}, Device::CPU, DType::Float32, true);
        b_dec = zeros({d_in}, Device::CPU, DType::Float32, true);
    }

    TensorPtr encode(const TensorPtr& x) const {
        auto pre = add(matmul(sub(x, b_dec), W_enc), b_enc);
        if (k == 0) return relu(pre);
        TensorPtr mask;
        {
            NoGradGuard no_grad;
            auto kth = narrow(topk(pre, k, -1).first, -1, k - 1, 1);  // [N, 1]
            mask = ge(pre, kth);
        }
        return mul(relu(pre), mask);
    }
    TensorPtr decode(const TensorPtr& z) const { return add(matmul(z, W_dec), b_dec); }

    Output forward(const TensorPtr& x) const {
        if (x->ndim() != 2 || x->shape[1] != d_in) throw std::invalid_argument("SparseAutoencoder: input must be [N, d_in]");
        Output o;
        o.latents = encode(x);
        o.reconstruction = decode(o.latents);
        o.mse = mse_loss(o.reconstruction, x);
        o.loss = k == 0 ? add(o.mse, mul_scalar(mean(sum(abs(o.latents), 1, false)), l1_coeff)) : o.mse;
        {
            NoGradGuard no_grad;
            o.l0 = mean(sum(gt(o.latents, 0.0f), 1, false))->item();
        }
        return o;
    }
    // Rescales decoder rows to unit norm; call after each optimizer step so the L1 penalty cannot be dodged
    // by shrinking latents and growing the decoder
    void normalize_decoder() {
        NoGradGuard no_grad;
        auto n = add_scalar(norm(W_dec, 2.0f, 1, true), 1e-8f);
        init::set_values(W_dec, div(W_dec, n));
    }
    // Fraction of the variance of x the reconstruction explains
    float explained_variance(const TensorPtr& x) const {
        NoGradGuard no_grad;
        auto r = forward(x).reconstruction;
        float residual = mean(square(sub(x, r)))->item();
        float total = mean(square(sub(x, mean(x, 0, true))))->item();
        return total > 0.0f ? 1.0f - residual / total : 0.0f;
    }

    void visit(ModuleVisitor& v) override {
        v.parameter("W_enc", W_enc);
        v.parameter("b_enc", b_enc);
        v.parameter("W_dec", W_dec);
        v.parameter("b_dec", b_dec);
    }
};

// ---------------------------------------------------------------------------------------------
// Logit lens (nostalgebraist, 2020)
// ---------------------------------------------------------------------------------------------

// The model's prediction read out after every block: readout(block output) per block, in order. For any
// model with a `blocks` vector of module pointers.
template <typename Model>
std::vector<TensorPtr> logit_lens(Model& model, const TensorPtr& ids, const std::function<TensorPtr(const TensorPtr&)>& readout) {
    NoGradGuard no_grad;
    std::vector<TensorPtr> outputs(model.blocks.size());
    std::vector<HookHandle> handles;
    for (size_t i = 0; i < model.blocks.size(); ++i) {
        handles.push_back(model.blocks[i]->register_forward_hook([&outputs, i](Module&, const TensorPtr&, const TensorPtr& out) {
            outputs[i] = out;
            return TensorPtr();
        }));
    }
    model.forward(ids);
    for (auto& h : handles) h.remove();
    std::vector<TensorPtr> logits;
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (!outputs[i]) throw std::logic_error("logit_lens: block " + std::to_string(i) + " did not run");
        logits.push_back(readout(outputs[i]));
    }
    return logits;
}
// For models with a final norm rms_f and output_matrix() (ModernTransformer and the pretrained models)
template <typename Model>
std::vector<TensorPtr> logit_lens(Model& model, const TensorPtr& ids) {
    return logit_lens(model, ids, [&model](const TensorPtr& h) { return matmul_nt(model.rms_f.forward(h), model.output_matrix()); });
}

// ---------------------------------------------------------------------------------------------
// Linear probes
// ---------------------------------------------------------------------------------------------

struct LinearProbe {
    TensorPtr W, b;        // [d, classes], [classes]
    float train_accuracy = 0.0f;
    TensorPtr predict(const TensorPtr& features) const { return argmax(add(matmul(features, W), b), -1); }
};
// A softmax-regression probe on frozen features [N, d] for labels [N], trained full-batch with Adam
inline LinearProbe train_linear_probe(const TensorPtr& features, const TensorPtr& labels, int64_t classes, int steps = 300, float lr = 1e-2f,
                                      float weight_decay = 1e-4f) {
    auto x = features->detach();
    LinearProbe p;
    p.W = zeros({x->shape[1], classes}, x->device, DType::Float32, true);
    p.b = zeros({classes}, x->device, DType::Float32, true);
    optim::AdamW opt(lr, 0.9f, 0.999f, 1e-8f, weight_decay);
    for (int s = 0; s < steps; ++s) {
        p.W->grad = p.b->grad = nullptr;
        cross_entropy_loss(add(matmul(x, p.W), p.b), labels)->backward();
        opt.step({p.W, p.b});
    }
    NoGradGuard no_grad;
    p.train_accuracy = mean(eq(p.predict(x), labels))->item();
    return p;
}
