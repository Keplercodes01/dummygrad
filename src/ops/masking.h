#pragma once
// Attention masks: sliding window (Mistral, Gemma 2), prefix-LM (T5, PaLM, fill-in-the-middle), ALiBi
// biases (BLOOM, MPT), key padding, and block-diagonal causal masks for packed documents (Llama 3).
//
// Each is built from ops that run on any device, with 64-bit sizes: the positions a score may see are worked
// out once for one [query, key] plane and broadcast over the batch and heads, and `where` applies them, so the
// gradient (of any order) passes where a score is kept and is 0 where it is masked. Masked scores become
// -1e9, not -inf, so a row with nothing to attend to stays finite after the softmax.

#include "functional.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace masking {

namespace detail {

constexpr float kMasked = -1e9f;

// Query positions [rows, 1] and key positions [1, cols] on a device
inline std::pair<TensorPtr, TensorPtr> positions(int64_t rows, int64_t cols, Device device) {
    return {reshape(arange(0.0, (double)rows, 1.0, device), {rows, 1}), reshape(arange(0.0, (double)cols, 1.0, device), {1, cols})};
}

inline void check_scores(const TensorPtr& scores, const char* who) {
    if (!scores || scores->ndim() < 2) throw std::invalid_argument(std::string(who) + ": scores must be [..., queries, keys]");
}

// 0 where keep is nonzero, kMasked elsewhere
inline TensorPtr additive(const TensorPtr& keep) { return mul_scalar(eq(keep, 0.0f), kMasked); }

}  // namespace detail

// Scores [..., queries, keys] where query i sees keys i - window_size .. i, and -1e9 elsewhere
inline TensorPtr sliding_window_mask(const TensorPtr& scores, int64_t window_size) {
    DG_PROFILE_OP("sliding_window_mask");
    detail::check_scores(scores, "sliding_window_mask");
    if (window_size < 0) throw std::invalid_argument("sliding_window_mask: window_size must be >= 0");
    TensorPtr keep;
    {
        NoGradGuard no_grad;
        auto [i, j] = detail::positions(scores->shape[scores->ndim() - 2], scores->shape.back(), scores->device);
        auto back = sub(i, j);  // how far each key is behind its query
        keep = logical_and(ge(back, 0.0f), le(back, (float)window_size));
    }
    return where(keep, scores, detail::kMasked);
}

// Scores where the first prefix_len positions see one another both ways and later ones see only the past
inline TensorPtr prefix_causal_mask(const TensorPtr& scores, int64_t prefix_len) {
    DG_PROFILE_OP("prefix_causal_mask");
    detail::check_scores(scores, "prefix_causal_mask");
    if (prefix_len < 0) throw std::invalid_argument("prefix_causal_mask: prefix_len must be >= 0");
    TensorPtr keep;
    {
        NoGradGuard no_grad;
        auto [i, j] = detail::positions(scores->shape[scores->ndim() - 2], scores->shape.back(), scores->device);
        float p = (float)prefix_len;
        keep = where(lt(i, p), lt(j, p), ge(sub(i, j), 0.0f));
    }
    return where(keep, scores, detail::kMasked);
}

// ALiBi biases [1, n_heads, seq_len, seq_len] to add to the scores: -m_h |i - j| with head slopes m_h from
// Press et al. (2021); with causal, -1e9 for keys after the query
inline TensorPtr alibi_bias(int64_t n_heads, int64_t seq_len, bool causal = true, Device device = Device::CPU) {
    if (n_heads < 1 || seq_len < 0) throw std::invalid_argument("alibi_bias: needs n_heads >= 1 and seq_len >= 0");
    // Geometric slopes for the largest power of two of heads, the rest interleaved from the next power's
    std::vector<float> slopes((size_t)n_heads);
    int64_t n = 1;
    while (n * 2 <= n_heads) n *= 2;
    double base = std::pow(2.0, -8.0 / (double)n), extra = std::pow(2.0, -4.0 / (double)n);
    for (int64_t h = 0; h < n; ++h) slopes[(size_t)h] = (float)std::pow(base, (double)(h + 1));
    for (int64_t h = 0; h < n_heads - n; ++h) slopes[(size_t)(n + h)] = (float)std::pow(extra, (double)(2 * h + 1));
    NoGradGuard no_grad;
    auto [i, j] = detail::positions(seq_len, seq_len, device);
    auto back = sub(i, j);
    auto m = op_detail::from_values(slopes, {1, n_heads, 1, 1}, device);
    auto bias = mul(neg(m), abs(back));  // [1, n_heads, seq_len, seq_len]
    return causal ? where(ge(back, 0.0f), bias, detail::kMasked) : bias;
}

// An additive mask [batch, 1, 1, seq_len] from keep [batch, seq_len] (nonzero = a real token, 0 = padding):
// 0 for tokens and -1e9 for padding, to add to scores [batch, heads, queries, seq_len]
inline TensorPtr create_padding_mask(const TensorPtr& keep) {
    if (!keep || keep->ndim() != 2) throw std::invalid_argument("create_padding_mask: the mask must be [batch, seq_len]");
    NoGradGuard no_grad;
    return reshape(detail::additive(gt(keep, 0.5f)), {keep->shape[0], 1, 1, keep->shape[1]});
}

// An additive mask [batch, 1, seq_len, seq_len] for documents packed into one sequence: doc_ids [seq_len] or
// [batch, seq_len] names each token's document, and a token sees earlier tokens of its own document only
inline TensorPtr document_causal_mask(const TensorPtr& doc_ids) {
    if (!doc_ids || (doc_ids->ndim() != 1 && doc_ids->ndim() != 2)) {
        throw std::invalid_argument("document_causal_mask: doc_ids must be [seq_len] or [batch, seq_len]");
    }
    NoGradGuard no_grad;
    int64_t T = doc_ids->shape.back(), B = doc_ids->ndim() == 2 ? doc_ids->shape[0] : 1;
    auto ids = reshape(doc_ids, {B, T});
    auto same = eq(reshape(ids, {B, T, 1}), reshape(ids, {B, 1, T}));
    auto [i, j] = detail::positions(T, T, doc_ids->device);
    auto keep = logical_and(same, ge(sub(i, j), 0.0f));
    return reshape(detail::additive(keep), {B, 1, T, T});
}

}  // namespace masking
