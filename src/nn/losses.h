#pragma once
// Losses as modules (torch.nn.*Loss), for code that passes a criterion around. Each holds its settings and
// calls the function of the same name in ops/loss_ops.h:
//
//   CrossEntropyLoss criterion(/*weight=*/nullptr, /*ignore_index=*/-100, /*label_smoothing=*/0.1f);
//   auto loss = criterion(logits, targets);

#include "functional.h"
#include "module.h"

#include <memory>
#include <utility>

// A loss of (input, target)
class Loss : public Module {
public:
    Reduction reduction;
    explicit Loss(Reduction r = Reduction::Mean) : reduction(r) {}
    virtual TensorPtr forward(const TensorPtr& input, const TensorPtr& target) = 0;
    TensorPtr operator()(const TensorPtr& input, const TensorPtr& target) { return forward(input, target); }
    void visit(ModuleVisitor&) override {}
};

#define DG_SIMPLE_LOSS(Name, call)                                                     \
    class Name : public Loss {                                                         \
    public:                                                                            \
        using Loss::Loss;                                                              \
        TensorPtr forward(const TensorPtr& x, const TensorPtr& y) override { return call; } \
    }

DG_SIMPLE_LOSS(MSELoss, mse_loss(x, y, reduction));
DG_SIMPLE_LOSS(L1Loss, l1_loss(x, y, reduction));
DG_SIMPLE_LOSS(SoftMarginLoss, soft_margin_loss(x, y, reduction));
DG_SIMPLE_LOSS(MultiLabelSoftMarginLoss, multilabel_soft_margin_loss(x, y, reduction));
#undef DG_SIMPLE_LOSS

class HuberLoss : public Loss {
public:
    float delta;
    explicit HuberLoss(float delta = 1.0f, Reduction r = Reduction::Mean) : Loss(r), delta(delta) {}
    TensorPtr forward(const TensorPtr& x, const TensorPtr& y) override { return huber_loss(x, y, delta, reduction); }
};
class SmoothL1Loss : public Loss {
public:
    float beta;
    explicit SmoothL1Loss(float beta = 1.0f, Reduction r = Reduction::Mean) : Loss(r), beta(beta) {}
    TensorPtr forward(const TensorPtr& x, const TensorPtr& y) override { return smooth_l1_loss(x, y, beta, reduction); }
};
// Logits [N, C, ...] against class indices (as floats), or against probabilities of the logits' shape
class CrossEntropyLoss : public Loss {
public:
    TensorPtr weight;
    int ignore_index;
    float label_smoothing;
    explicit CrossEntropyLoss(TensorPtr weight = nullptr, int ignore_index = -100, float label_smoothing = 0.0f, Reduction r = Reduction::Mean)
        : Loss(r), weight(std::move(weight)), ignore_index(ignore_index), label_smoothing(label_smoothing) {}
    TensorPtr forward(const TensorPtr& logits, const TensorPtr& target) override {
        if (target->shape == logits->shape) return soft_cross_entropy_loss(logits, target, reduction);
        return cross_entropy_loss(logits, target, weight, ignore_index, label_smoothing, reduction);
    }
};
class NLLLoss : public Loss {
public:
    TensorPtr weight;
    int ignore_index;
    explicit NLLLoss(TensorPtr weight = nullptr, int ignore_index = -100, Reduction r = Reduction::Mean)
        : Loss(r), weight(std::move(weight)), ignore_index(ignore_index) {}
    TensorPtr forward(const TensorPtr& log_probs, const TensorPtr& target) override { return nll_loss(log_probs, target, weight, ignore_index, reduction); }
};
class BCELoss : public Loss {
public:
    TensorPtr weight;
    explicit BCELoss(TensorPtr weight = nullptr, Reduction r = Reduction::Mean) : Loss(r), weight(std::move(weight)) {}
    TensorPtr forward(const TensorPtr& p, const TensorPtr& y) override { return binary_cross_entropy(p, y, weight, reduction); }
};
class BCEWithLogitsLoss : public Loss {
public:
    TensorPtr weight;
    explicit BCEWithLogitsLoss(TensorPtr weight = nullptr, Reduction r = Reduction::Mean) : Loss(r), weight(std::move(weight)) {}
    TensorPtr forward(const TensorPtr& x, const TensorPtr& y) override { return binary_cross_entropy_with_logits(x, y, weight, nullptr, reduction); }
};
// Input log-probabilities against probabilities (or log-probabilities with log_target)
class KLDivLoss : public Loss {
public:
    bool log_target, batch_mean;
    explicit KLDivLoss(bool batch_mean = true, bool log_target = false, Reduction r = Reduction::Mean) : Loss(r), log_target(log_target), batch_mean(batch_mean) {}
    TensorPtr forward(const TensorPtr& log_q, const TensorPtr& p) override { return kl_div(log_q, p, log_target, batch_mean, reduction); }
};
class PoissonNLLLoss : public Loss {
public:
    bool log_input;
    float eps;
    explicit PoissonNLLLoss(bool log_input = true, float eps = 1e-8f, Reduction r = Reduction::Mean) : Loss(r), log_input(log_input), eps(eps) {}
    TensorPtr forward(const TensorPtr& x, const TensorPtr& y) override { return poisson_nll_loss(x, y, log_input, eps, reduction); }
};
class HingeEmbeddingLoss : public Loss {
public:
    float margin;
    explicit HingeEmbeddingLoss(float margin = 1.0f, Reduction r = Reduction::Mean) : Loss(r), margin(margin) {}
    TensorPtr forward(const TensorPtr& x, const TensorPtr& y) override { return hinge_embedding_loss(x, y, margin, reduction); }
};
class MultiMarginLoss : public Loss {
public:
    float p, margin;
    explicit MultiMarginLoss(float p = 1.0f, float margin = 1.0f, Reduction r = Reduction::Mean) : Loss(r), p(p), margin(margin) {}
    TensorPtr forward(const TensorPtr& x, const TensorPtr& y) override { return multi_margin_loss(x, y, p, margin, reduction); }
};

// Losses of three tensors
class GaussianNLLLoss : public Module {
public:
    float eps;
    Reduction reduction;
    explicit GaussianNLLLoss(float eps = 1e-6f, Reduction r = Reduction::Mean) : eps(eps), reduction(r) {}
    TensorPtr forward(const TensorPtr& mu, const TensorPtr& y, const TensorPtr& variance) { return gaussian_nll_loss(mu, y, variance, eps, reduction); }
    TensorPtr operator()(const TensorPtr& mu, const TensorPtr& y, const TensorPtr& variance) { return forward(mu, y, variance); }
    void visit(ModuleVisitor&) override {}
};
class MarginRankingLoss : public Module {
public:
    float margin;
    Reduction reduction;
    explicit MarginRankingLoss(float margin = 0.0f, Reduction r = Reduction::Mean) : margin(margin), reduction(r) {}
    TensorPtr forward(const TensorPtr& a, const TensorPtr& b, const TensorPtr& y) { return margin_ranking_loss(a, b, y, margin, reduction); }
    TensorPtr operator()(const TensorPtr& a, const TensorPtr& b, const TensorPtr& y) { return forward(a, b, y); }
    void visit(ModuleVisitor&) override {}
};
class CosineEmbeddingLoss : public Module {
public:
    float margin;
    Reduction reduction;
    explicit CosineEmbeddingLoss(float margin = 0.0f, Reduction r = Reduction::Mean) : margin(margin), reduction(r) {}
    TensorPtr forward(const TensorPtr& a, const TensorPtr& b, const TensorPtr& y) { return cosine_embedding_loss(a, b, y, margin, reduction); }
    TensorPtr operator()(const TensorPtr& a, const TensorPtr& b, const TensorPtr& y) { return forward(a, b, y); }
    void visit(ModuleVisitor&) override {}
};
class TripletMarginLoss : public Module {
public:
    float margin, p;
    bool swap;
    Reduction reduction;
    explicit TripletMarginLoss(float margin = 1.0f, float p = 2.0f, bool swap = false, Reduction r = Reduction::Mean)
        : margin(margin), p(p), swap(swap), reduction(r) {}
    TensorPtr forward(const TensorPtr& anchor, const TensorPtr& positive, const TensorPtr& negative) {
        return triplet_margin_loss(anchor, positive, negative, margin, p, swap, reduction);
    }
    TensorPtr operator()(const TensorPtr& a, const TensorPtr& pos, const TensorPtr& neg) { return forward(a, pos, neg); }
    void visit(ModuleVisitor&) override {}
};
