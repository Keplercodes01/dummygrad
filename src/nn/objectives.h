#pragma once
// Training objectives beyond torch.nn's losses, for current research:
//
//   contrastive:  info_nce_loss, clip_loss
//   preferences:  dpo_loss (and IPO, hinge variants), simpo_loss
//   RL on LMs:    sequence_log_probs, token_kl, ppo_clip_loss, grpo_advantages
//
//   auto chosen = sequence_log_probs(policy.forward(chosen_ids), chosen_targets, chosen_mask);
//   auto rejected = sequence_log_probs(policy.forward(rejected_ids), rejected_targets, rejected_mask);
//   auto out = dpo_loss(chosen, rejected, ref_chosen, ref_rejected, /*beta=*/0.1f);
//   out.loss->backward();
//
// Sequences are [batch, time]; token ids are floats, as everywhere in the engine. Masks are 1 for tokens
// that count (the response) and 0 for the rest (prompt, padding).

#include "functional.h"

#include <stdexcept>

// ---------------------------------------------------------------------------------------------
// Sequence log-probabilities and token-level KL
// ---------------------------------------------------------------------------------------------

// log p(target_t | ...) at every position: logits [B, T, V], targets [B, T] -> [B, T]
inline TensorPtr token_log_probs(const TensorPtr& logits, const TensorPtr& targets) {
    if (logits->ndim() != 3 || targets->ndim() != 2 || logits->shape[0] != targets->shape[0] || logits->shape[1] != targets->shape[1]) {
        throw std::invalid_argument("token_log_probs: logits must be [B, T, V] and targets [B, T]");
    }
    return squeeze(gather(log_softmax(logits, -1), -1, unsqueeze(targets, -1)), -1);
}
// Summed (or, with average, mean) log-probability of each sequence's masked tokens: [B]
inline TensorPtr sequence_log_probs(const TensorPtr& logits, const TensorPtr& targets, const TensorPtr& mask = nullptr, bool average = false) {
    auto lp = token_log_probs(logits, targets);
    if (!mask) return average ? mean(lp, 1, false) : sum(lp, 1, false);
    auto total = sum(mul(lp, mask), 1, false);
    return average ? div(total, clamp_min(sum(mask, 1, false), 1.0f)) : total;
}
// Estimates of KL(policy || reference) per token from the two models' log-probabilities of sampled
// tokens (Schulman, "Approximating KL divergence"): k1 = logp - ref (unbiased, can be negative),
// k2 = (logp - ref)^2 / 2, k3 = exp(ref - logp) - (ref - logp) - 1 (unbiased and non-negative; GRPO's)
enum class KLEstimator { K1, K2, K3 };
inline TensorPtr token_kl(const TensorPtr& logp, const TensorPtr& ref_logp, KLEstimator k = KLEstimator::K3) {
    auto d = sub(ref_logp, logp);
    switch (k) {
        case KLEstimator::K1: return neg(d);
        case KLEstimator::K2: return mul_scalar(square(d), 0.5f);
        default: return sub_scalar(sub(exp(d), d), 1.0f);
    }
}
// Exact KL(softmax(p_logits) || softmax(q_logits)) over the last dimension
inline TensorPtr kl_from_logits(const TensorPtr& p_logits, const TensorPtr& q_logits) {
    auto lp = log_softmax(p_logits, -1), lq = log_softmax(q_logits, -1);
    return sum(mul(exp(lp), sub(lp, lq)), -1, false);
}
// Entropy of softmax(logits) over the last dimension
inline TensorPtr entropy_from_logits(const TensorPtr& logits) {
    auto lp = log_softmax(logits, -1);
    return neg(sum(mul(exp(lp), lp), -1, false));
}

// ---------------------------------------------------------------------------------------------
// Preference optimization
// ---------------------------------------------------------------------------------------------

struct PreferenceLoss {
    TensorPtr loss;             // mean over the batch
    TensorPtr chosen_reward;    // beta * (policy - reference) log-ratio of the chosen responses, [B], detached
    TensorPtr rejected_reward;
    float accuracy = 0.0f;      // fraction of pairs where the chosen reward is larger
};

enum class PreferenceType { Sigmoid, IPO, Hinge };

// DPO (Rafailov et al., 2023) from summed sequence log-probabilities [B] of the chosen and rejected
// responses under the policy and the frozen reference. label_smoothing > 0 gives conservative DPO.
// IPO (Azar et al., 2023) regresses the log-ratio margin to 1 / (2 beta); Hinge is the SLiC loss.
inline PreferenceLoss dpo_loss(const TensorPtr& policy_chosen, const TensorPtr& policy_rejected, const TensorPtr& ref_chosen,
                               const TensorPtr& ref_rejected, float beta = 0.1f, PreferenceType type = PreferenceType::Sigmoid,
                               float label_smoothing = 0.0f) {
    auto chosen_ratio = sub(policy_chosen, ref_chosen->detach());
    auto rejected_ratio = sub(policy_rejected, ref_rejected->detach());
    auto margin = sub(chosen_ratio, rejected_ratio);
    TensorPtr losses;
    switch (type) {
        case PreferenceType::IPO: losses = square(sub_scalar(margin, 1.0f / (2.0f * beta))); break;
        case PreferenceType::Hinge: losses = relu(rsub_scalar(1.0f, mul_scalar(margin, beta))); break;
        default: {
            auto z = mul_scalar(margin, beta);
            losses = neg(log_sigmoid(z));
            if (label_smoothing > 0.0f) losses = add(mul_scalar(losses, 1.0f - label_smoothing), mul_scalar(neg(log_sigmoid(neg(z))), label_smoothing));
        }
    }
    PreferenceLoss out;
    out.loss = mean(losses);
    out.chosen_reward = mul_scalar(chosen_ratio, beta)->detach();
    out.rejected_reward = mul_scalar(rejected_ratio, beta)->detach();
    out.accuracy = mean(gt(out.chosen_reward, out.rejected_reward))->item();
    return out;
}
// SimPO (Meng et al., 2024): no reference model; average (length-normalized) log-probabilities [B] and a
// target margin gamma
inline PreferenceLoss simpo_loss(const TensorPtr& chosen_avg_logp, const TensorPtr& rejected_avg_logp, float beta = 2.0f, float gamma = 0.5f) {
    auto z = sub_scalar(mul_scalar(sub(chosen_avg_logp, rejected_avg_logp), beta), gamma);
    PreferenceLoss out;
    out.loss = mean(neg(log_sigmoid(z)));
    out.chosen_reward = mul_scalar(chosen_avg_logp, beta)->detach();
    out.rejected_reward = mul_scalar(rejected_avg_logp, beta)->detach();
    out.accuracy = mean(gt(out.chosen_reward, out.rejected_reward))->item();
    return out;
}

// ---------------------------------------------------------------------------------------------
// Policy gradients
// ---------------------------------------------------------------------------------------------

// PPO's clipped surrogate (Schulman et al., 2017), per token or per sequence: -min(r A, clip(r) A) with
// r = exp(logp - old_logp), averaged over mask (all elements when null)
inline TensorPtr ppo_clip_loss(const TensorPtr& logp, const TensorPtr& old_logp, const TensorPtr& advantages, float clip = 0.2f,
                               const TensorPtr& mask = nullptr) {
    auto ratio = exp(sub(logp, old_logp->detach()));
    auto a = advantages->detach();
    auto surrogate = minimum(mul(ratio, a), mul(clamp(ratio, 1.0f - clip, 1.0f + clip), a));
    auto per = neg(surrogate);
    if (!mask) return mean(per);
    return div(sum(mul(per, mask)), clamp_min(sum(mask), 1.0f));
}
// GRPO advantages (Shao et al., 2024): each reward standardized within its group. rewards
// [prompts, samples per prompt] -> same shape. No gradient.
inline TensorPtr grpo_advantages(const TensorPtr& rewards, float eps = 1e-6f, bool scale = true) {
    NoGradGuard no_grad;
    if (rewards->ndim() != 2) throw std::invalid_argument("grpo_advantages: rewards must be [prompts, samples per prompt]");
    auto centered = sub(rewards, mean(rewards, 1, true));
    if (!scale) return centered;
    return div(centered, add_scalar(std_dev(rewards, 1, true, 1), eps));
}

// ---------------------------------------------------------------------------------------------
// Distillation
// ---------------------------------------------------------------------------------------------

// Knowledge distillation (Hinton et al., 2015): T^2 * KL(teacher_T || student_T) over the last dimension,
// averaged over the rest, mixed with cross-entropy on hard labels when given:
// alpha * distillation + (1 - alpha) * CE(student, labels). Reverse puts the KL the other way round,
// KL(student || teacher), the mode-seeking form used for LLMs (MiniLLM, Gu et al., 2024).
inline TensorPtr distillation_loss(const TensorPtr& student_logits, const TensorPtr& teacher_logits, float temperature = 2.0f,
                                   const TensorPtr& labels = nullptr, float alpha = 0.5f, bool reverse = false) {
    if (student_logits->shape != teacher_logits->shape) throw std::invalid_argument("distillation_loss: student and teacher logits differ in shape");
    auto s = div_scalar(student_logits, temperature), t = div_scalar(teacher_logits->detach(), temperature);
    auto kl = reverse ? kl_from_logits(s, t) : kl_from_logits(t, s);
    auto soft = mul_scalar(mean(kl), temperature * temperature);
    if (!labels) return soft;
    auto flat = reshape(student_logits, {student_logits->size() / student_logits->shape.back(), student_logits->shape.back()});
    auto hard = cross_entropy_loss(flat, reshape(labels, {labels->size()}));
    return add(mul_scalar(soft, alpha), mul_scalar(hard, 1.0f - alpha));
}

// ---------------------------------------------------------------------------------------------
// Contrastive
// ---------------------------------------------------------------------------------------------

// InfoNCE (van den Oord et al., 2018): row i of query matches row i of keys, every other row is a
// negative. Inputs [N, D]; normalize for cosine similarity.
inline TensorPtr info_nce_loss(const TensorPtr& query, const TensorPtr& keys, float temperature = 0.07f, bool normalize_inputs = true) {
    auto q = normalize_inputs ? normalize(query, 2.0f, -1) : query;
    auto k = normalize_inputs ? normalize(keys, 2.0f, -1) : keys;
    auto logits = div_scalar(matmul(q, transpose(k, 0, 1)), temperature);
    auto labels = arange(0, (double)query->shape[0], 1, query->device);
    return cross_entropy_loss(logits, labels);
}
// CLIP's symmetric loss (Radford et al., 2021) over image and text embeddings [N, D]; logit_scale is
// the learned inverse temperature (exp of a parameter, typically)
inline TensorPtr clip_loss(const TensorPtr& image, const TensorPtr& text, const TensorPtr& logit_scale) {
    auto i = normalize(image, 2.0f, -1), t = normalize(text, 2.0f, -1);
    auto logits = mul(matmul(i, transpose(t, 0, 1)), logit_scale);
    auto labels = arange(0, (double)image->shape[0], 1, image->device);
    return mul_scalar(add(cross_entropy_loss(logits, labels), cross_entropy_loss(transpose(logits, 0, 1), labels)), 0.5f);
}
