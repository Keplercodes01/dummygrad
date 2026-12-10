#pragma once
// Evaluation metrics (as in torchmetrics / scikit-learn), computed on the host from predictions:
//
//   float acc = metrics::accuracy(logits, labels);              // top-1
//   float top5 = metrics::accuracy(logits, labels, 5);
//   auto cm = metrics::confusion_matrix(logits, labels, 10);    // [true, predicted]
//   auto f1 = metrics::f1_score(logits, labels, 10);            // macro average
//   float auc = metrics::auroc(scores, binary_labels);
//
// Predictions may be logits [N, C] (the argmax is taken) or class ids [N]. Labels are class ids [N].

#include "tensor.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace metrics {

namespace detail {
inline std::vector<int64_t> ids(const std::shared_ptr<Tensor>& t) {
    std::vector<int64_t> out;
    for (float v : t->to_vector()) out.push_back((int64_t)std::llround(v));
    return out;
}
// Class ids from logits [N, C] or ids [N]
inline std::vector<int64_t> predictions(const std::shared_ptr<Tensor>& preds) {
    if (preds->ndim() == 1) return ids(preds);
    if (preds->ndim() != 2) throw std::invalid_argument("metrics: predictions must be [N, C] scores or [N] class ids");
    auto v = preds->to_vector();
    int64_t n = preds->shape[0], c = preds->shape[1];
    std::vector<int64_t> out((size_t)n);
    for (int64_t i = 0; i < n; ++i) out[(size_t)i] = (int64_t)(std::max_element(v.begin() + i * c, v.begin() + (i + 1) * c) - (v.begin() + i * c));
    return out;
}
}  // namespace detail

// Fraction of rows whose label is among the k highest scores (k = 1: plain accuracy)
inline float accuracy(const std::shared_ptr<Tensor>& preds, const std::shared_ptr<Tensor>& labels, int64_t k = 1) {
    auto y = detail::ids(labels);
    if (y.empty()) return 0.0f;
    if (preds->ndim() == 1 || k == 1) {
        auto p = detail::predictions(preds);
        if (p.size() != y.size()) throw std::invalid_argument("accuracy: predictions and labels differ in length");
        int64_t hit = 0;
        for (size_t i = 0; i < y.size(); ++i) hit += p[i] == y[i];
        return (float)hit / (float)y.size();
    }
    auto v = preds->to_vector();
    int64_t n = preds->shape[0], c = preds->shape[1];
    if ((size_t)n != y.size()) throw std::invalid_argument("accuracy: predictions and labels differ in length");
    int64_t hit = 0;
    for (int64_t i = 0; i < n; ++i) {
        float target = v[(size_t)(i * c + y[(size_t)i])];
        int64_t above = 0;
        for (int64_t j = 0; j < c; ++j) above += v[(size_t)(i * c + j)] > target;
        hit += above < k;
    }
    return (float)hit / (float)n;
}

// counts[true class][predicted class]
inline std::vector<std::vector<int64_t>> confusion_matrix(const std::shared_ptr<Tensor>& preds, const std::shared_ptr<Tensor>& labels, int64_t classes) {
    auto p = detail::predictions(preds), y = detail::ids(labels);
    if (p.size() != y.size()) throw std::invalid_argument("confusion_matrix: predictions and labels differ in length");
    std::vector<std::vector<int64_t>> m((size_t)classes, std::vector<int64_t>((size_t)classes, 0));
    for (size_t i = 0; i < y.size(); ++i) {
        if (y[i] < 0 || y[i] >= classes || p[i] < 0 || p[i] >= classes) throw std::out_of_range("confusion_matrix: class id out of range");
        m[(size_t)y[i]][(size_t)p[i]]++;
    }
    return m;
}

struct ClassScores {
    std::vector<float> precision, recall, f1;  // per class
    float macro_precision = 0, macro_recall = 0, macro_f1 = 0;
    float micro_f1 = 0;                         // equals accuracy for single-label classification
};
inline ClassScores precision_recall_f1(const std::shared_ptr<Tensor>& preds, const std::shared_ptr<Tensor>& labels, int64_t classes) {
    auto m = confusion_matrix(preds, labels, classes);
    ClassScores s;
    int64_t correct = 0, total = 0;
    for (int64_t c = 0; c < classes; ++c) {
        int64_t tp = m[(size_t)c][(size_t)c], predicted = 0, actual = 0;
        for (int64_t o = 0; o < classes; ++o) {
            predicted += m[(size_t)o][(size_t)c];
            actual += m[(size_t)c][(size_t)o];
        }
        float p = predicted ? (float)tp / (float)predicted : 0.0f, r = actual ? (float)tp / (float)actual : 0.0f;
        s.precision.push_back(p);
        s.recall.push_back(r);
        s.f1.push_back(p + r > 0 ? 2 * p * r / (p + r) : 0.0f);
        correct += tp;
        total += actual;
    }
    auto avg = [](const std::vector<float>& v) { return v.empty() ? 0.0f : std::accumulate(v.begin(), v.end(), 0.0f) / (float)v.size(); };
    s.macro_precision = avg(s.precision);
    s.macro_recall = avg(s.recall);
    s.macro_f1 = avg(s.f1);
    s.micro_f1 = total ? (float)correct / (float)total : 0.0f;
    return s;
}
inline float f1_score(const std::shared_ptr<Tensor>& preds, const std::shared_ptr<Tensor>& labels, int64_t classes) {
    return precision_recall_f1(preds, labels, classes).macro_f1;
}

// Area under the ROC curve for scores [N] against labels in {0, 1} (ties count half), by ranking
inline float auroc(const std::shared_ptr<Tensor>& scores, const std::shared_ptr<Tensor>& labels) {
    auto s = scores->to_vector();
    auto y = detail::ids(labels);
    if (s.size() != y.size()) throw std::invalid_argument("auroc: scores and labels differ in length");
    std::vector<size_t> order(s.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return s[a] < s[b]; });
    // Mid-ranks for ties, then the Mann-Whitney U statistic
    std::vector<double> rank(s.size());
    for (size_t i = 0; i < order.size();) {
        size_t j = i;
        while (j + 1 < order.size() && s[order[j + 1]] == s[order[i]]) ++j;
        double r = 0.5 * (double)(i + j) + 1.0;
        for (size_t k = i; k <= j; ++k) rank[order[k]] = r;
        i = j + 1;
    }
    double pos = 0, neg = 0, rank_sum = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        if (y[i] == 1) {
            pos += 1;
            rank_sum += rank[i];
        } else {
            neg += 1;
        }
    }
    if (pos == 0 || neg == 0) throw std::invalid_argument("auroc: needs both positive and negative labels");
    return (float)((rank_sum - pos * (pos + 1) / 2.0) / (pos * neg));
}

// exp of a mean cross-entropy (in nats)
inline float perplexity(float mean_loss) { return std::exp(mean_loss); }

// Expected calibration error: |accuracy - confidence| averaged over equal-width confidence bins,
// weighted by bin size. probs [N, C] (softmax outputs), labels [N].
inline float expected_calibration_error(const std::shared_ptr<Tensor>& probs, const std::shared_ptr<Tensor>& labels, int bins = 15) {
    auto v = probs->to_vector();
    auto y = detail::ids(labels);
    int64_t n = probs->shape[0], c = probs->shape[1];
    std::vector<double> conf((size_t)bins, 0), acc((size_t)bins, 0), count((size_t)bins, 0);
    for (int64_t i = 0; i < n; ++i) {
        auto row = v.begin() + i * c;
        auto best = std::max_element(row, row + c);
        double p = *best;
        int b = std::min(bins - 1, (int)(p * bins));
        conf[(size_t)b] += p;
        acc[(size_t)b] += (best - row) == y[(size_t)i];
        count[(size_t)b] += 1;
    }
    double ece = 0;
    for (int b = 0; b < bins; ++b) {
        if (count[(size_t)b] > 0) ece += std::fabs(acc[(size_t)b] - conf[(size_t)b]) / (double)n;
    }
    return (float)ece;
}

}  // namespace metrics
