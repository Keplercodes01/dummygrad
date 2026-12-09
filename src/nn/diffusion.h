#pragma once
// Diffusion models: noise schedules, the forward (noising) process, DDPM and DDIM sampling steps and
// timestep embeddings, for epsilon-, v- or x0-predicting networks.
//
//   NoiseScheduler sched(1000, BetaSchedule::Cosine);
//   // training
//   auto t = sched.random_timesteps(batch);
//   auto noise = randn_like(x0);
//   auto xt = sched.add_noise(x0, noise, t);
//   auto loss = mse_loss(model(xt, timestep_embedding(t, 128)), sched.target(x0, noise, t));
//   // sampling (50 DDIM steps)
//   auto x = sched.sample([&](const TensorPtr& xt, const TensorPtr& t) { return model(xt, timestep_embedding(t, 128)); },
//                         {16, 3, 32, 32}, 50);

#include "functional.h"

#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

// Sinusoidal embeddings of (possibly fractional) timesteps t [B] -> [B, dim] (as in DDPM / ADM)
inline TensorPtr timestep_embedding(const TensorPtr& t, int64_t dim, float max_period = 10000.0f) {
    int64_t half = dim / 2;
    std::vector<float> freqs((size_t)half);
    for (int64_t i = 0; i < half; ++i) freqs[(size_t)i] = std::exp(-std::log(max_period) * (float)i / (float)half);
    auto f = op_detail::from_values(freqs, {1, half}, t->device);
    auto args = mul(reshape(t, {t->size(), 1}), f);
    auto emb = cat({cos(args), sin(args)}, 1);
    if (dim % 2 == 1) emb = pad(emb, {0, 1});
    return emb;
}

enum class BetaSchedule { Linear, Cosine, ScaledLinear };
enum class Prediction { Epsilon, Velocity, Sample };

class NoiseScheduler {
public:
    int64_t steps;
    Prediction prediction;
    std::vector<double> betas, alphas_cumprod;

    explicit NoiseScheduler(int64_t steps = 1000, BetaSchedule schedule = BetaSchedule::Linear, Prediction prediction = Prediction::Epsilon,
                            double beta_start = 1e-4, double beta_end = 2e-2)
        : steps(steps), prediction(prediction) {
        if (steps < 1) throw std::invalid_argument("NoiseScheduler: needs at least one step");
        betas.resize((size_t)steps);
        if (schedule == BetaSchedule::Cosine) {
            // Nichol & Dhariwal (2021): alpha-bar follows a squared cosine
            auto abar = [](double s) { return std::pow(std::cos((s + 0.008) / 1.008 * 3.14159265358979323846 / 2.0), 2.0); };
            for (int64_t i = 0; i < steps; ++i) betas[(size_t)i] = std::min(0.999, 1.0 - abar((double)(i + 1) / steps) / abar((double)i / steps));
        } else {
            for (int64_t i = 0; i < steps; ++i) {
                double f = steps == 1 ? 0.0 : (double)i / (double)(steps - 1);
                betas[(size_t)i] = schedule == BetaSchedule::Linear
                                       ? beta_start + f * (beta_end - beta_start)
                                       : std::pow(std::sqrt(beta_start) + f * (std::sqrt(beta_end) - std::sqrt(beta_start)), 2.0);
            }
        }
        alphas_cumprod.resize((size_t)steps);
        double prod = 1.0;
        for (int64_t i = 0; i < steps; ++i) alphas_cumprod[(size_t)i] = prod *= 1.0 - betas[(size_t)i];
    }

    // Uniform random training timesteps [batch]
    TensorPtr random_timesteps(int64_t batch, Device device = Device::CPU) const { return randint(0, steps, {batch}, device); }

    // x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) noise, t [B] per example
    TensorPtr add_noise(const TensorPtr& x0, const TensorPtr& noise, const TensorPtr& t) const {
        return add(mul(coef(t, x0, [](double a) { return std::sqrt(a); }), x0), mul(coef(t, x0, [](double a) { return std::sqrt(1.0 - a); }), noise));
    }
    // What the network should predict, given its Prediction type
    TensorPtr target(const TensorPtr& x0, const TensorPtr& noise, const TensorPtr& t) const {
        switch (prediction) {
            case Prediction::Epsilon: return noise;
            case Prediction::Sample: return x0;
            default: return velocity(x0, noise, t);
        }
    }
    // v = sqrt(abar) noise - sqrt(1 - abar) x0 (Salimans & Ho, 2022)
    TensorPtr velocity(const TensorPtr& x0, const TensorPtr& noise, const TensorPtr& t) const {
        return sub(mul(coef(t, x0, [](double a) { return std::sqrt(a); }), noise), mul(coef(t, x0, [](double a) { return std::sqrt(1.0 - a); }), x0));
    }

    // The network's output turned into (predicted x0, predicted noise) at timestep t (one value for the batch)
    std::pair<TensorPtr, TensorPtr> split_prediction(const TensorPtr& out, const TensorPtr& xt, int64_t t) const {
        double a = alphas_cumprod[(size_t)t];
        float sa = (float)std::sqrt(a), sb = (float)std::sqrt(1.0 - a);
        switch (prediction) {
            case Prediction::Epsilon: return {div_scalar(sub(xt, mul_scalar(out, sb)), sa), out};
            case Prediction::Sample: return {out, div_scalar(sub(xt, mul_scalar(out, sa)), sb)};
            default: {
                auto x0 = sub(mul_scalar(xt, sa), mul_scalar(out, sb));
                return {x0, add(mul_scalar(out, sa), mul_scalar(xt, sb))};
            }
        }
    }

    // One ancestral DDPM step from t to t - 1 (Ho et al., 2020); noise is added except at t = 0
    TensorPtr ddpm_step(const TensorPtr& out, int64_t t, const TensorPtr& xt, bool clip_sample = false) const {
        auto [x0, eps] = split_prediction(out, xt, t);
        if (clip_sample) x0 = clamp(x0, -1.0f, 1.0f);
        double a = alphas_cumprod[(size_t)t], a_prev = t > 0 ? alphas_cumprod[(size_t)(t - 1)] : 1.0, beta = betas[(size_t)t];
        // Posterior mean of q(x_{t-1} | x_t, x0)
        float c0 = (float)(std::sqrt(a_prev) * beta / (1.0 - a)), ct = (float)(std::sqrt(1.0 - beta) * (1.0 - a_prev) / (1.0 - a));
        auto mean_prev = add(mul_scalar(x0, c0), mul_scalar(xt, ct));
        if (t == 0) return mean_prev;
        float var = (float)(beta * (1.0 - a_prev) / (1.0 - a));
        return add(mean_prev, mul_scalar(randn_like(xt), std::sqrt(var)));
    }
    // One DDIM step from t to t_prev (-1: to the clean sample); eta = 0 is deterministic (Song et al., 2021)
    TensorPtr ddim_step(const TensorPtr& out, int64_t t, int64_t t_prev, const TensorPtr& xt, float eta = 0.0f, bool clip_sample = false) const {
        auto [x0, eps] = split_prediction(out, xt, t);
        if (clip_sample) x0 = clamp(x0, -1.0f, 1.0f);
        double a = alphas_cumprod[(size_t)t], a_prev = t_prev >= 0 ? alphas_cumprod[(size_t)t_prev] : 1.0;
        double sigma = eta * std::sqrt((1.0 - a_prev) / (1.0 - a) * (1.0 - a / a_prev));
        auto x = add(mul_scalar(x0, (float)std::sqrt(a_prev)), mul_scalar(eps, (float)std::sqrt(std::max(0.0, 1.0 - a_prev - sigma * sigma))));
        return sigma > 0.0 ? add(x, mul_scalar(randn_like(xt), (float)sigma)) : x;
    }

    // Generates samples of shape from pure noise with `sampling_steps` evenly spaced DDIM steps (all
    // `steps` and ddpm = true for ancestral DDPM sampling). model(x_t, t [B]) returns the prediction.
    TensorPtr sample(const std::function<TensorPtr(const TensorPtr&, const TensorPtr&)>& model, const std::vector<int64_t>& shape,
                     int64_t sampling_steps = 50, Device device = Device::CPU, bool ddpm = false, float eta = 0.0f, bool clip_sample = false) const {
        NoGradGuard no_grad;
        auto x = normal(shape, 0.0f, 1.0f, device);
        int64_t B = shape.at(0);
        std::vector<int64_t> ts;
        if (ddpm) {
            for (int64_t t = steps - 1; t >= 0; --t) ts.push_back(t);
        } else {
            // n evenly spaced timesteps from steps - 1 down ("trailing" spacing: the first step starts from pure noise)
            int64_t n = std::max<int64_t>(1, std::min(sampling_steps, steps));
            for (int64_t i = n; i >= 1; --i) ts.push_back((i * steps) / n - 1);
        }
        for (size_t i = 0; i < ts.size(); ++i) {
            auto tt = full({B}, (float)ts[i], device);
            auto out = model(x, tt);
            if (ddpm) {
                x = ddpm_step(out, ts[i], x, clip_sample);
            } else {
                int64_t prev = i + 1 < ts.size() ? ts[i + 1] : -1;
                x = ddim_step(out, ts[i], prev, x, eta, clip_sample);
            }
        }
        return x;
    }

    // Signal-to-noise ratio abar / (1 - abar) at each timestep of t, e.g. for min-SNR loss weighting
    TensorPtr snr(const TensorPtr& t) const {
        std::vector<float> v;
        for (float f : t->to_vector()) {
            double a = alphas_cumprod.at((size_t)f);
            v.push_back((float)(a / (1.0 - a)));
        }
        return op_detail::from_values(v, t->shape, t->device);
    }

private:
    // f(abar_t) per example, shaped [B, 1, 1, ...] to broadcast against x
    template <typename F>
    TensorPtr coef(const TensorPtr& t, const TensorPtr& x, F f) const {
        std::vector<float> v;
        for (float s : t->to_vector()) {
            int64_t i = (int64_t)s;
            if (i < 0 || i >= steps) throw std::out_of_range("NoiseScheduler: timestep out of range");
            v.push_back((float)f(alphas_cumprod[(size_t)i]));
        }
        std::vector<int64_t> shape((size_t)x->ndim(), 1);
        shape[0] = (int64_t)v.size();
        return op_detail::from_values(v, shape, x->device);
    }
};
