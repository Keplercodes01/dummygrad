#pragma once
// Reinforcement learning, built from separate parts the way TorchRL splits it: environments, buffers,
// value estimators, losses and target-network updates are independent, and pass tensors keyed by name
// (rl::Transition). Everything is in namespace rl.
//
//   Environments   Env (reset / step), VectorEnv (N copies, auto-reset), CartPole; RunningNorm
//   Buffers        RolloutBuffer (on-policy), ReplayBuffer (uniform or prioritized, off-policy)
//   Estimators     discounted_returns, gae (and with it TD(lambda) returns)
//   Losses         ppo_loss, dqn_loss, SAC's three (sac_*), squashed_gaussian
//   Targets        soft_update, hard_update
//   Language       Rollout / sample_prompts / sample_group, token_log_probs_of, grpo_loss, bradley_terry_loss,
//                  last_token_hidden, AdaptiveKLController
//
// PPO on a vector of environments, in outline:
//
//   rl::VectorEnv envs([] { return std::make_unique<rl::CartPole>(); }, 8, /*seed=*/0);
//   auto obs = envs.reset();
//   for (int iter = 0; iter < iters; ++iter) {
//       rl::RolloutBuffer buf;
//       for (int t = 0; t < 128; ++t) {
//           TensorPtr action, logp, value;
//           { NoGradGuard ng; auto [logits, v] = net(obs); distributions::Categorical pi(logits);
//             action = pi.sample(); logp = pi.log_prob(action); value = v; }
//           auto step = envs.step(action);
//           buf.add({{"obs", obs}, {"action", action}, {"log_prob", logp}, {"value", value},
//                    {"reward", step.reward}, {"done", step.terminated}});
//           obs = step.obs;
//       }
//       buf.finish(last_value(obs), /*gamma=*/0.99f, /*lambda=*/0.95f);
//       for (int epoch = 0; epoch < 4; ++epoch)
//           for (auto& mb : buf.minibatches(256, rng)) { ...ppo_loss(...)... }
//   }

#include "distributions.h"
#include "functional.h"
#include "generate.h"
#include "init.h"
#include "module.h"
#include "objectives.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rl {

// Tensors keyed by name, all with the same leading (batch) dimension
using Transition = std::map<std::string, TensorPtr>;

// ---------------------------------------------------------------------------------------------
// Environments
// ---------------------------------------------------------------------------------------------

struct Space {
    bool discrete = true;
    int64_t n = 0;                // number of actions (discrete)
    std::vector<int64_t> shape;   // shape of one observation or continuous action
    float low = -1.0f, high = 1.0f;  // bounds of continuous actions
};

struct StepResult {
    TensorPtr obs;           // the next observation ([obs shape]; [N, obs shape] from a VectorEnv)
    TensorPtr reward;        // [1] or [N]
    TensorPtr terminated;    // 1 where the episode ended in a terminal state: no bootstrapping
    TensorPtr truncated;     // 1 where it was cut off (time limit): bootstrap from final_obs
    TensorPtr final_obs;     // VectorEnv only: the last observation of episodes that ended (else the same as obs)
};

// One environment. Observations and actions are tensors; actions of discrete environments are a class id.
class Env {
public:
    virtual ~Env() = default;
    virtual Space observation_space() const = 0;
    virtual Space action_space() const = 0;
    virtual TensorPtr reset(uint64_t seed) = 0;
    virtual StepResult step(const TensorPtr& action) = 0;
};

// Cart-pole balancing (Barto, Sutton and Anderson, 1983), with the usual constants: reward 1 per step,
// terminated when the pole passes 12 degrees or the cart leaves [-2.4, 2.4], truncated at max_steps
class CartPole : public Env {
public:
    int max_steps;
    explicit CartPole(int max_steps = 500) : max_steps(max_steps) {}
    Space observation_space() const override { return {false, 0, {4}, 0.0f, 0.0f}; }
    Space action_space() const override { return {true, 2, {}, 0.0f, 0.0f}; }
    TensorPtr reset(uint64_t seed) override {
        rng_.seed(seed);
        std::uniform_real_distribution<double> u(-0.05, 0.05);
        for (double& v : s_) v = u(rng_);
        steps_ = 0;
        return obs();
    }
    StepResult step(const TensorPtr& action) override {
        int a = (int)std::llround(action->to_vector().at(0));
        if (a != 0 && a != 1) throw std::invalid_argument("CartPole: the action must be 0 or 1");
        const double g = 9.8, mc = 1.0, mp = 0.1, total = mc + mp, half = 0.5, pml = mp * half, force = 10.0, dt = 0.02;
        double x = s_[0], xd = s_[1], th = s_[2], thd = s_[3];
        double f = a == 1 ? force : -force, c = std::cos(th), s = std::sin(th);
        double temp = (f + pml * thd * thd * s) / total;
        double thacc = (g * s - c * temp) / (half * (4.0 / 3.0 - mp * c * c / total));
        double xacc = temp - pml * thacc * c / total;
        s_ = {x + dt * xd, xd + dt * xacc, th + dt * thd, thd + dt * thacc};  // explicit Euler, as in Gym
        ++steps_;
        bool terminated = std::fabs(s_[0]) > 2.4 || std::fabs(s_[2]) > 12.0 * 3.14159265358979323846 / 180.0;
        bool truncated = !terminated && steps_ >= max_steps;
        return {obs(), tensor({1.0f}), tensor({terminated ? 1.0f : 0.0f}), tensor({truncated ? 1.0f : 0.0f}), nullptr};
    }

private:
    std::array<double, 4> s_{};
    int steps_ = 0;
    std::mt19937_64 rng_;
    TensorPtr obs() const { return tensor({(float)s_[0], (float)s_[1], (float)s_[2], (float)s_[3]}); }
};

// N environments stepped together; an environment whose episode ends is reset at once, so step() always
// returns the first observation of the next episode there (the last one is in final_obs). Environment i is
// seeded with seed + i at first and then with fresh seeds from a generator seeded by seed.
class VectorEnv {
public:
    VectorEnv(const std::function<std::unique_ptr<Env>()>& make, int64_t n, uint64_t seed = 0) : seeds_(seed) {
        if (n < 1) throw std::invalid_argument("VectorEnv: needs at least one environment");
        for (int64_t i = 0; i < n; ++i) envs_.push_back(make());
        first_seed_ = seed;
    }
    int64_t size() const { return (int64_t)envs_.size(); }
    Space observation_space() const { return envs_[0]->observation_space(); }
    Space action_space() const { return envs_[0]->action_space(); }
    Env& at(int64_t i) { return *envs_.at((size_t)i); }
    // Episode returns and lengths of episodes finished since the last call
    std::vector<std::pair<float, int64_t>> finished_episodes() { return std::exchange(finished_, {}); }

    TensorPtr reset() {
        TensorList obs;
        returns_.assign(envs_.size(), 0.0f);
        lengths_.assign(envs_.size(), 0);
        for (size_t i = 0; i < envs_.size(); ++i) obs.push_back(envs_[i]->reset(first_seed_ + i));
        return stack(obs, 0);
    }
    // actions [N] (discrete) or [N, action shape]
    StepResult step(const TensorPtr& actions) {
        if (actions->shape.empty() || actions->shape[0] != size()) throw std::invalid_argument("VectorEnv::step: one action per environment");
        if (returns_.empty()) throw std::logic_error("VectorEnv::step: call reset() first");
        TensorList obs, final_obs;
        std::vector<float> rewards, term, trunc;
        for (size_t i = 0; i < envs_.size(); ++i) {
            auto r = envs_[i]->step(select(actions, 0, (int64_t)i));
            float reward = r.reward->item(), te = r.terminated->item(), tr = r.truncated->item();
            rewards.push_back(reward);
            term.push_back(te);
            trunc.push_back(tr);
            returns_[i] += reward;
            lengths_[i] += 1;
            final_obs.push_back(r.obs);
            if (te > 0.0f || tr > 0.0f) {
                finished_.emplace_back(returns_[i], lengths_[i]);
                returns_[i] = 0.0f;
                lengths_[i] = 0;
                obs.push_back(envs_[i]->reset(seeds_()));
            } else {
                obs.push_back(r.obs);
            }
        }
        int64_t n = size();
        return {stack(obs, 0), tensor(rewards, {n}), tensor(term, {n}), tensor(trunc, {n}), stack(final_obs, 0)};
    }

private:
    std::vector<std::unique_ptr<Env>> envs_;
    std::mt19937_64 seeds_;
    uint64_t first_seed_ = 0;
    std::vector<float> returns_;
    std::vector<int64_t> lengths_;
    std::vector<std::pair<float, int64_t>> finished_;
};

// Running mean and variance of observations (or returns), merged batch by batch (Chan et al.), as a Module
// so that they are saved with the model. normalize() gives (x - mean) / sqrt(var + eps), clipped.
class RunningNorm : public Module {
public:
    TensorPtr mean, var, count;  // [shape], [shape], [1]
    float eps, clip;
    explicit RunningNorm(const std::vector<int64_t>& shape, float eps = 1e-8f, float clip = 10.0f) : eps(eps), clip(clip) {
        mean = zeros(shape);
        var = ones(shape);
        count = full({1}, 1e-4f);
    }
    // x [B, shape]
    void update(const TensorPtr& x) {
        NoGradGuard no_grad;
        auto xs = x->to(mean->device, DType::Float32);
        float b = (float)xs->shape[0], n = count->item();
        auto bm = mean_of(xs), bv = var_of(xs, bm);
        auto delta = sub(bm, mean);
        float total = n + b;
        auto new_mean = add(mean, mul_scalar(delta, b / total));
        auto m2 = add(add(mul_scalar(var, n), mul_scalar(bv, b)), mul_scalar(square(delta), n * b / total));
        ops::make_contiguous(*mean, *new_mean);
        ops::make_contiguous(*var, *div_scalar(m2, total));
        count->fill_(total);
    }
    TensorPtr normalize(const TensorPtr& x) const {
        auto z = div(sub(x, mean), sqrt(add_scalar(var, eps)));
        return clip > 0.0f ? clamp(z, -clip, clip) : z;
    }
    void visit(ModuleVisitor& v) override {
        v.buffer("mean", mean);
        v.buffer("var", var);
        v.buffer("count", count);
    }

private:
    static TensorPtr mean_of(const TensorPtr& x) { return ::mean(x, 0, false); }
    static TensorPtr var_of(const TensorPtr& x, const TensorPtr& m) { return ::mean(square(sub(x, m)), 0, false); }
};

// ---------------------------------------------------------------------------------------------
// Value estimators (time-major: [T, N] for T steps of N environments)
// ---------------------------------------------------------------------------------------------

namespace detail {
inline void check_tn(const TensorPtr& t, int64_t T, int64_t N, const char* who, const char* what) {
    if (!t || t->ndim() != 2 || t->shape[0] != T || t->shape[1] != N) {
        throw std::invalid_argument(std::string(who) + ": " + what + " must be [T, N] like rewards");
    }
}
}  // namespace detail

// G_t = r_t + gamma (1 - done_t) G_{t+1}, starting from bootstrap [N] (the value after the last step; null: 0).
// done marks steps after which there is nothing to bootstrap from (terminal states).
inline TensorPtr discounted_returns(const TensorPtr& rewards, const TensorPtr& dones, float gamma, const TensorPtr& bootstrap = nullptr) {
    if (!rewards || rewards->ndim() != 2) throw std::invalid_argument("discounted_returns: rewards must be [T, N]");
    int64_t T = rewards->shape[0], N = rewards->shape[1];
    detail::check_tn(dones, T, N, "discounted_returns", "dones");
    auto r = rewards->to_vector(), d = dones->to_vector();
    std::vector<double> g(N, 0.0);
    if (bootstrap) {
        auto b = bootstrap->to_vector();
        for (int64_t i = 0; i < N; ++i) g[(size_t)i] = b.at((size_t)i);
    }
    std::vector<float> out((size_t)(T * N));
    for (int64_t t = T - 1; t >= 0; --t)
        for (int64_t i = 0; i < N; ++i) {
            size_t k = (size_t)(t * N + i);
            g[(size_t)i] = r[k] + gamma * (1.0 - d[k]) * g[(size_t)i];
            out[k] = (float)g[(size_t)i];
        }
    return op_detail::from_values(out, {T, N}, rewards->device);
}

struct Advantages {
    TensorPtr advantages;  // [T, N]
    TensorPtr returns;     // advantages + values: TD(lambda) targets for the value function
};
// Generalized advantage estimation (Schulman et al., 2016). values [T, N] are V(s_t); next_value [N] is
// V(s_T). dones [T, N] mark terminal steps (no bootstrap through them). Truncated episodes in a VectorEnv
// should add gamma * V(final_obs) to their last reward, which keeps their value estimate.
inline Advantages gae(const TensorPtr& rewards, const TensorPtr& values, const TensorPtr& next_value, const TensorPtr& dones, float gamma = 0.99f,
                      float lambda = 0.95f) {
    if (!rewards || rewards->ndim() != 2) throw std::invalid_argument("gae: rewards must be [T, N]");
    int64_t T = rewards->shape[0], N = rewards->shape[1];
    detail::check_tn(values, T, N, "gae", "values");
    detail::check_tn(dones, T, N, "gae", "dones");
    if (!next_value || next_value->size() != N) throw std::invalid_argument("gae: next_value must have N entries");
    auto r = rewards->to_vector(), v = values->to_vector(), d = dones->to_vector(), nv = next_value->to_vector();
    std::vector<float> adv((size_t)(T * N)), ret((size_t)(T * N));
    std::vector<double> last(N, 0.0);
    for (int64_t t = T - 1; t >= 0; --t)
        for (int64_t i = 0; i < N; ++i) {
            size_t k = (size_t)(t * N + i);
            double next = t == T - 1 ? nv[(size_t)i] : v[(size_t)((t + 1) * N + i)];
            double keep = 1.0 - d[k];
            double delta = r[k] + gamma * next * keep - v[k];
            last[(size_t)i] = delta + gamma * lambda * keep * last[(size_t)i];
            adv[k] = (float)last[(size_t)i];
            ret[k] = (float)(last[(size_t)i] + v[k]);
        }
    return {op_detail::from_values(adv, {T, N}, rewards->device), op_detail::from_values(ret, {T, N}, rewards->device)};
}

// ---------------------------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------------------------

// On-policy storage: add() one step of N environments at a time (each tensor [N, ...]; "reward", "done"
// and "value" are [N]), then finish() computes "advantage" and "return" with GAE, and minibatches() hands
// out shuffled minibatches of the T * N transitions.
class RolloutBuffer {
public:
    void add(const Transition& step) {
        if (finished_) throw std::logic_error("RolloutBuffer::add: already finished; make a new buffer");
        for (const auto& [k, v] : step) steps_[k].push_back(v->detach());
        ++T_;
    }
    int64_t steps() const { return T_; }
    void finish(const TensorPtr& next_value, float gamma = 0.99f, float lambda = 0.95f) {
        for (const char* k : {"reward", "done", "value"}) {
            if (!steps_.count(k)) throw std::logic_error(std::string("RolloutBuffer::finish: every step needs \"") + k + "\"");
        }
        auto tn = [&](const char* k) { return stack(steps_.at(k), 0); };
        auto a = gae(tn("reward"), tn("value"), next_value, tn("done"), gamma, lambda);
        for (const auto& [k, list] : steps_) {
            auto s = stack(list, 0);  // [T, N, ...]
            std::vector<int64_t> shape = {s->shape[0] * s->shape[1]};
            shape.insert(shape.end(), s->shape.begin() + 2, s->shape.end());
            flat_[k] = reshape(s, shape);
        }
        flat_["advantage"] = reshape(a.advantages, {a.advantages->size()});
        flat_["return"] = reshape(a.returns, {a.returns->size()});
        finished_ = true;
    }
    // Everything, flattened to [T * N, ...]
    const Transition& data() const {
        if (!finished_) throw std::logic_error("RolloutBuffer: call finish() first");
        return flat_;
    }
    std::vector<Transition> minibatches(int64_t size, std::mt19937_64& rng) const {
        const auto& d = data();
        int64_t n = d.at("advantage")->shape[0];
        std::vector<int64_t> order((size_t)n);
        std::iota(order.begin(), order.end(), int64_t(0));
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<Transition> out;
        for (int64_t start = 0; start < n; start += size) {
            int64_t len = std::min(size, n - start);
            std::vector<float> idx(order.begin() + start, order.begin() + start + len);
            auto index = op_detail::from_values(idx, {len}, d.at("advantage")->device);
            Transition mb;
            for (const auto& [k, v] : d) mb[k] = index_select(v, 0, index->to(v->device));
            out.push_back(std::move(mb));
        }
        return out;
    }

private:
    std::map<std::string, TensorList> steps_;
    Transition flat_;
    int64_t T_ = 0;
    bool finished_ = false;
};

// Sum tree over priorities, for proportional sampling in O(log n)
class SumTree {
public:
    explicit SumTree(int64_t capacity) : n_(capacity), tree_(2 * (size_t)capacity, 0.0) {
        if (capacity < 1) throw std::invalid_argument("SumTree: capacity must be positive");
    }
    void set(int64_t i, double p) {
        size_t k = (size_t)(i + n_);
        tree_[k] = p;
        for (k /= 2; k >= 1; k /= 2) tree_[k] = tree_[2 * k] + tree_[2 * k + 1];
    }
    double get(int64_t i) const { return tree_[(size_t)(i + n_)]; }
    double total() const { return tree_[1]; }
    // The leaf where the running sum passes mass (0 <= mass < total)
    int64_t find(double mass) const {
        size_t k = 1;
        while (k < (size_t)n_) {
            if (mass < tree_[2 * k] || tree_[2 * k + 1] <= 0.0) {
                k = 2 * k;
            } else {
                mass -= tree_[2 * k];
                k = 2 * k + 1;
            }
        }
        return (int64_t)k - n_;
    }

private:
    int64_t n_;
    std::vector<double> tree_;  // 1-based heap; leaves at [n, 2n)
};

// Off-policy storage in a ring of `capacity` transitions, kept on the host as float32. add() takes a
// batch (each tensor [B, ...]); sample() returns [batch, ...] tensors on `device`, plus "index" and, when
// prioritized, "weight" (importance weights, max 1). Prioritized replay (Schaul et al., 2016): items are
// drawn with probability p^alpha / sum, and update_priorities() sets p = |td error| + eps.
class ReplayBuffer {
public:
    float alpha, beta, eps;  // beta is usually annealed towards 1 over training

    ReplayBuffer(int64_t capacity, uint64_t seed = 0, bool prioritized = false, float alpha = 0.6f, float beta = 0.4f, float eps = 1e-6f)
        : alpha(alpha), beta(beta), eps(eps), capacity_(capacity), prioritized_(prioritized), rng_(seed), tree_(prioritized ? capacity : 1) {
        if (capacity < 1) throw std::invalid_argument("ReplayBuffer: capacity must be positive");
    }
    int64_t size() const { return size_; }
    int64_t capacity() const { return capacity_; }

    void add(const Transition& batch) {
        if (batch.empty()) return;
        int64_t B = batch.begin()->second->shape.at(0);
        for (const auto& [k, v] : batch) {
            if (v->shape.empty() || v->shape[0] != B) throw std::invalid_argument("ReplayBuffer::add: every tensor needs the same leading size");
            auto row = std::vector<int64_t>(v->shape.begin() + 1, v->shape.end());
            auto it = columns_.find(k);
            if (it == columns_.end()) {
                if (size_ > 0) throw std::invalid_argument("ReplayBuffer::add: key '" + k + "' was not in earlier batches");
                int64_t width = 1;
                for (int64_t d : row) width *= d;
                it = columns_.emplace(k, Column{row, width, std::vector<float>((size_t)(capacity_ * width))}).first;
            } else if (it->second.shape != row) {
                throw std::invalid_argument("ReplayBuffer::add: '" + k + "' changed shape");
            }
        }
        if (columns_.size() != batch.size()) throw std::invalid_argument("ReplayBuffer::add: every batch needs the same keys");
        std::map<std::string, std::vector<float>> host;
        for (const auto& [k, v] : batch) host[k] = v->to_vector();
        for (int64_t b = 0; b < B; ++b) {
            for (auto& [k, col] : columns_) {
                const auto& src = host.at(k);
                std::copy(src.begin() + b * col.width, src.begin() + (b + 1) * col.width, col.data.begin() + next_ * col.width);
            }
            if (prioritized_) tree_.set(next_, std::pow(max_priority_, (double)alpha));
            next_ = (next_ + 1) % capacity_;
            size_ = std::min(size_ + 1, capacity_);
        }
    }

    Transition sample(int64_t batch, Device device = Device::CPU) {
        if (size_ == 0) throw std::logic_error("ReplayBuffer::sample: the buffer is empty");
        std::vector<int64_t> idx((size_t)batch);
        std::vector<float> weights;
        if (prioritized_) {
            // Stratified: one draw from each of `batch` equal slices of the total mass
            double total = tree_.total(), slice = total / (double)batch, max_w = 0.0;
            std::uniform_real_distribution<double> u(0.0, 1.0);
            std::vector<double> w((size_t)batch);
            for (int64_t i = 0; i < batch; ++i) {
                double mass = std::min(total * (1.0 - 1e-12), slice * ((double)i + u(rng_)));
                int64_t j = std::min(tree_.find(mass), size_ - 1);
                idx[(size_t)i] = j;
                double p = tree_.get(j) / total;
                w[(size_t)i] = std::pow((double)size_ * p, -(double)beta);
                max_w = std::max(max_w, w[(size_t)i]);
            }
            for (double v : w) weights.push_back((float)(v / max_w));
        } else {
            std::uniform_int_distribution<int64_t> u(0, size_ - 1);
            for (auto& i : idx) i = u(rng_);
        }
        Transition out;
        for (const auto& [k, col] : columns_) {
            std::vector<float> v((size_t)(batch * col.width));
            for (int64_t i = 0; i < batch; ++i) std::copy(col.data.begin() + idx[(size_t)i] * col.width, col.data.begin() + (idx[(size_t)i] + 1) * col.width, v.begin() + i * col.width);
            std::vector<int64_t> shape = {batch};
            shape.insert(shape.end(), col.shape.begin(), col.shape.end());
            out[k] = op_detail::from_values(v, shape, device);
        }
        out["index"] = op_detail::from_values(std::vector<float>(idx.begin(), idx.end()), {batch}, device);
        if (prioritized_) out["weight"] = op_detail::from_values(weights, {batch}, device);
        return out;
    }
    // Priorities of sampled items from their TD errors (both [batch])
    void update_priorities(const TensorPtr& index, const TensorPtr& td_error) {
        if (!prioritized_) return;
        auto i = index->to_vector(), e = td_error->to_vector();
        if (i.size() != e.size()) throw std::invalid_argument("ReplayBuffer::update_priorities: one error per index");
        for (size_t k = 0; k < i.size(); ++k) {
            double p = std::fabs((double)e[k]) + eps;
            max_priority_ = std::max(max_priority_, p);
            tree_.set((int64_t)i[k], std::pow(p, (double)alpha));
        }
    }

private:
    struct Column {
        std::vector<int64_t> shape;
        int64_t width;
        std::vector<float> data;
    };
    int64_t capacity_, size_ = 0, next_ = 0;
    bool prioritized_;
    std::mt19937_64 rng_;
    SumTree tree_;
    double max_priority_ = 1.0;
    std::map<std::string, Column> columns_;
};

// ---------------------------------------------------------------------------------------------
// Target networks
// ---------------------------------------------------------------------------------------------

// target <- (1 - tau) target + tau source, parameter by parameter (and floating-point buffers), matched by name
inline void soft_update(Module& target, Module& source, float tau) {
    NoGradGuard no_grad;
    auto src = source.state_dict();
    std::map<std::string, TensorPtr> by_name(src.begin(), src.end());
    for (auto& [name, t] : target.state_dict()) {
        auto it = by_name.find(name);
        if (it == by_name.end()) throw std::invalid_argument("soft_update: '" + name + "' is missing from the source");
        if (it->second->shape != t->shape) throw std::invalid_argument("soft_update: '" + name + "' differs in shape");
        if (t->dtype == DType::Int8) continue;
        auto mixed = add(mul_scalar(t, 1.0f - tau), mul_scalar(it->second->to(t->device, t->dtype), tau));
        ops::make_contiguous(*t, *mixed);
        t->storage->bump_version();
    }
}
inline void hard_update(Module& target, Module& source) { soft_update(target, source, 1.0f); }

// ---------------------------------------------------------------------------------------------
// Losses
// ---------------------------------------------------------------------------------------------

struct PPOConfig {
    float clip = 0.2f;
    float value_clip = 0.0f;       // > 0: clip the value change too (as in OpenAI baselines)
    float value_coef = 0.5f;
    float entropy_coef = 0.01f;
    bool normalize_advantages = true;
};
struct PPOLoss {
    TensorPtr total, policy, value, entropy;  // total = policy + value_coef value - entropy_coef entropy
    float approx_kl = 0.0f;                   // mean of (r - 1) - log r, non-negative
    float clip_fraction = 0.0f;
};
// From a minibatch: log-probs of the taken actions now and at collection [B], advantages and returns [B],
// the current value predictions [B] (and those at collection, for value clipping), and the policy entropy [B]
inline PPOLoss ppo_loss(const TensorPtr& log_prob, const TensorPtr& old_log_prob, const TensorPtr& advantage, const TensorPtr& value,
                        const TensorPtr& returns, const TensorPtr& entropy, const PPOConfig& c = {}, const TensorPtr& old_value = nullptr) {
    auto adv = advantage->detach();
    if (c.normalize_advantages && adv->size() > 1) adv = div(sub(adv, mean(adv)), add_scalar(std_dev(adv, 0, false, 1), 1e-8f));
    PPOLoss out;
    out.policy = ppo_clip_loss(log_prob, old_log_prob, adv, c.clip);
    auto ret = returns->detach();
    auto unclipped = square(sub(value, ret));
    if (c.value_clip > 0.0f && old_value) {
        auto ov = old_value->detach();
        auto clipped_v = add(ov, clamp(sub(value, ov), -c.value_clip, c.value_clip));
        out.value = mul_scalar(mean(maximum(unclipped, square(sub(clipped_v, ret)))), 0.5f);
    } else {
        out.value = mul_scalar(mean(unclipped), 0.5f);
    }
    out.entropy = mean(entropy);
    out.total = sub(add(out.policy, mul_scalar(out.value, c.value_coef)), mul_scalar(out.entropy, c.entropy_coef));
    {
        NoGradGuard no_grad;
        auto log_ratio = sub(log_prob, old_log_prob);
        out.approx_kl = mean(sub(sub(exp(log_ratio), log_ratio), ones_like(log_ratio)))->item();
        out.clip_fraction = mean(gt(abs(sub(exp(log_ratio), ones_like(log_ratio))), c.clip))->item();
    }
    return out;
}

struct DQNLoss {
    TensorPtr loss;
    TensorPtr td_error;  // [B], detached: for prioritized replay
};
// One-step Q-learning: q [B, A] from the online network, action / reward / done [B], next_q_target [B, A]
// from the target network. With next_q_online (double DQN, van Hasselt et al., 2016) the next action is
// chosen by the online network and valued by the target one. weight [B] (importance weights) is optional.
inline DQNLoss dqn_loss(const TensorPtr& q, const TensorPtr& action, const TensorPtr& reward, const TensorPtr& done, const TensorPtr& next_q_target,
                        float gamma = 0.99f, const TensorPtr& next_q_online = nullptr, const TensorPtr& weight = nullptr, float huber_delta = 1.0f) {
    auto taken = squeeze(gather(q, 1, unsqueeze(action, 1)), 1);
    TensorPtr target;
    {
        NoGradGuard no_grad;
        auto next = next_q_online ? squeeze(gather(next_q_target, 1, unsqueeze(argmax(next_q_online, 1), 1)), 1) : amax(next_q_target, 1, false);
        target = add(reward, mul(mul_scalar(rsub_scalar(1.0f, done), gamma), next));
    }
    DQNLoss out;
    auto per = huber_delta > 0.0f ? huber_loss(taken, target, huber_delta, Reduction::None) : mul_scalar(square(sub(taken, target)), 0.5f);
    out.loss = weight ? mean(mul(per, weight)) : mean(per);
    out.td_error = sub(taken, target)->detach();
    return out;
}

// A tanh-squashed Gaussian action (SAC): a = scale * tanh(u) + bias with u ~ N(mean, exp(log_std)), and its
// log-probability summed over the last dimension, with the tanh correction in the stable form
// log(1 - tanh^2 u) = 2 (log 2 - u - softplus(-2u)). deterministic: u = mean (for evaluation).
struct SquashedSample {
    TensorPtr action, log_prob;
};
inline SquashedSample squashed_gaussian(const TensorPtr& mean, const TensorPtr& log_std, bool deterministic = false, float scale = 1.0f, float bias = 0.0f) {
    auto std_t = exp(log_std);
    auto u = deterministic ? mean : add(mean, mul(std_t, randn_like(mean)));
    distributions::Normal base(mean, std_t);
    auto correction = mul_scalar(sub(rsub_scalar(0.69314718055994530942f, u), softplus(mul_scalar(u, -2.0f))), 2.0f);
    auto lp = sub(base.log_prob(u), correction);
    if (scale != 1.0f) lp = sub_scalar(lp, std::log(std::fabs(scale)));
    return {add_scalar(mul_scalar(tanh(u), scale), bias), sum(lp, -1, false)};
}
// SAC (Haarnoja et al., 2018). The critics' target r + gamma (1 - done) (min(Q1', Q2') - alpha log pi(a'|s')),
// from the target critics at a' ~ pi(s'); all [B]
inline TensorPtr sac_critic_target(const TensorPtr& reward, const TensorPtr& done, const TensorPtr& next_q1, const TensorPtr& next_q2,
                                   const TensorPtr& next_log_prob, float alpha, float gamma = 0.99f) {
    NoGradGuard no_grad;
    auto soft = sub(minimum(next_q1, next_q2), mul_scalar(next_log_prob, alpha));
    return add(reward, mul(mul_scalar(rsub_scalar(1.0f, done), gamma), soft))->detach();
}
// The actor's loss mean(alpha log pi(a|s) - min(Q1, Q2)(s, a)) at a ~ pi(s), reparameterized
inline TensorPtr sac_actor_loss(const TensorPtr& log_prob, const TensorPtr& q1, const TensorPtr& q2, float alpha) {
    return mean(sub(mul_scalar(log_prob, alpha), minimum(q1, q2)));
}
// The temperature's loss -mean(log_alpha (log pi + target_entropy)); target_entropy is usually -action_dim
inline TensorPtr sac_alpha_loss(const TensorPtr& log_alpha, const TensorPtr& log_prob, float target_entropy) {
    return neg(mean(mul(log_alpha, add_scalar(log_prob->detach(), target_entropy))));
}

// ---------------------------------------------------------------------------------------------
// Language models
// ---------------------------------------------------------------------------------------------

// Sampled completions with a mask over the generated tokens (1 up to and including the end: eos or a stop
// sequence). Rows are stored from position 0 and padded at the end, so an ordinary causal forward pass
// scores them as if alone: padding only follows the tokens that count.
struct Rollout {
    TensorPtr ids;                     // [rows, longest prompt + generated], padded at the end with options.pad
    TensorPtr response_mask;           // same shape: 1 on generated tokens
    std::vector<int64_t> prompt_lens;  // per row
    std::vector<int64_t> lengths;      // generated tokens per row
    int64_t group = 1;                 // rows b * group .. b * group + group - 1 share prompt b
    // Rewards per row [rows] -> [prompts, group], the shape grpo_advantages takes
    TensorPtr by_prompt(const TensorPtr& per_row) const { return reshape(per_row, {per_row->size() / group, group}); }
};
// `group` completions of each prompt (prompt-major rows), all prompts in one left-padded batch
template <typename Model>
Rollout sample_prompts(Model& model, const std::vector<std::vector<int64_t>>& prompts, int64_t group, const GenerateOptions& o) {
    if (group < 1) throw std::invalid_argument("sample_prompts: group must be at least 1");
    std::vector<std::vector<int64_t>> repeated;
    for (const auto& p : prompts)
        for (int64_t g = 0; g < group; ++g) repeated.push_back(p);
    auto rows = generate_batch(model, repeated, o);
    int64_t R = (int64_t)rows.size(), T = 0;
    for (const auto& row : rows) T = std::max<int64_t>(T, (int64_t)row.size());
    std::vector<float> ids((size_t)(R * T), (float)o.pad), mask((size_t)(R * T), 0.0f);
    Rollout r;
    r.group = group;
    for (int64_t i = 0; i < R; ++i) {
        const auto& row = rows[(size_t)i];
        int64_t P = (int64_t)repeated[(size_t)i].size();
        for (int64_t t = 0; t < (int64_t)row.size(); ++t) {
            ids[(size_t)(i * T + t)] = (float)row[(size_t)t];
            if (t >= P) mask[(size_t)(i * T + t)] = 1.0f;
        }
        r.prompt_lens.push_back(P);
        r.lengths.push_back((int64_t)row.size() - P);
    }
    Device device = model.token_emb.weight->device;
    r.ids = op_detail::from_values(ids, {R, T}, device);
    r.response_mask = op_detail::from_values(mask, {R, T}, device);
    return r;
}
// `group` completions of one prompt ([time] ids)
template <typename Model>
Rollout sample_group(Model& model, const TensorPtr& prompt, int64_t group, const GenerateOptions& o) {
    if (prompt->ndim() != 1) throw std::invalid_argument("sample_group: the prompt must be [time]");
    std::vector<int64_t> p;
    for (float v : prompt->to_vector()) p.push_back((int64_t)v);
    return sample_prompts(model, {p}, group, o);
}
// log p(token_t | tokens before) for t = 1 .. T-1 under the model at a sampling temperature (use the one the
// tokens were drawn at), with the matching mask: logp, mask both [G, T - 1]
template <typename Model>
std::pair<TensorPtr, TensorPtr> token_log_probs_of(Model& model, const Rollout& r, float temperature = 1.0f) {
    int64_t T = r.ids->shape[1];
    auto inputs = narrow(r.ids, 1, 0, T - 1), targets = narrow(r.ids, 1, 1, T - 1);
    auto logits = model.forward(inputs);
    if (temperature != 1.0f && temperature > 0.0f) logits = div_scalar(logits, temperature);
    return {token_log_probs(logits, targets), narrow(r.response_mask, 1, 1, T - 1)};
}

struct GRPOLoss {
    TensorPtr loss;
    float kl = 0.0f;             // mean k3 estimate of KL(policy || reference) over counted tokens
    float clip_fraction = 0.0f;
};
// GRPO (Shao et al., 2024) on one group: per-token clipped surrogate with each sequence's advantage [G],
// plus beta times the k3 KL to the reference. logp, old_logp, ref_logp, mask [G, T]. Sequence-level
// averaging (each response's tokens averaged, then responses) follows the paper; token_level averages
// over all tokens of the group (as DAPO), which does not favour short responses.
inline GRPOLoss grpo_loss(const TensorPtr& logp, const TensorPtr& old_logp, const TensorPtr& ref_logp, const TensorPtr& advantages,
                          const TensorPtr& mask, float clip = 0.2f, float beta = 0.04f, bool token_level = false) {
    if (logp->shape != mask->shape || logp->ndim() != 2) throw std::invalid_argument("grpo_loss: log-probs and mask must be [G, T]");
    auto ratio = exp(sub(logp, old_logp->detach()));
    auto a = unsqueeze(advantages->detach(), 1);
    auto surrogate = minimum(mul(ratio, a), mul(clamp(ratio, 1.0f - clip, 1.0f + clip), a));
    auto kl = token_kl(logp, ref_logp->detach(), KLEstimator::K3);
    auto per_token = sub(mul_scalar(kl, beta), surrogate);
    TensorPtr loss;
    if (token_level) {
        loss = div(sum(mul(per_token, mask)), clamp_min(sum(mask), 1.0f));
    } else {
        loss = mean(div(sum(mul(per_token, mask), 1, false), clamp_min(sum(mask, 1, false), 1.0f)));
    }
    GRPOLoss out;
    out.loss = loss;
    NoGradGuard no_grad;
    float count = std::max(1.0f, sum(mask)->item());
    out.kl = sum(mul(kl, mask))->item() / count;
    out.clip_fraction = sum(mul(gt(abs(sub_scalar(ratio, 1.0f)), clip), mask))->item() / count;
    return out;
}

// Reward-model loss (Bradley-Terry, as in InstructGPT): -log sigmoid(r_chosen - r_rejected - margin), [B]
inline TensorPtr bradley_terry_loss(const TensorPtr& chosen_reward, const TensorPtr& rejected_reward, float margin = 0.0f) {
    return mean(neg(log_sigmoid(sub_scalar(sub(chosen_reward, rejected_reward), margin))));
}
// The hidden state at each row's last counted position: hidden [B, T, D], mask [B, T] -> [B, D]. A reward
// model or value head reads the sequence there (a Linear(D, 1) on top gives the scalar).
inline TensorPtr last_token_hidden(const TensorPtr& hidden, const TensorPtr& mask) {
    if (hidden->ndim() != 3 || mask->ndim() != 2) throw std::invalid_argument("last_token_hidden: hidden must be [B, T, D] and mask [B, T]");
    int64_t B = hidden->shape[0], T = hidden->shape[1], D = hidden->shape[2];
    auto m = mask->to_vector();
    std::vector<float> last((size_t)B, 0.0f);
    for (int64_t b = 0; b < B; ++b)
        for (int64_t t = 0; t < T; ++t)
            if (m[(size_t)(b * T + t)] > 0.0f) last[(size_t)b] = (float)t;
    auto index = expand(reshape(op_detail::from_values(last, {B}, hidden->device), {B, 1, 1}), {B, 1, D});
    return squeeze(gather(hidden, 1, make_contiguous(index)), 1);
}

// The KL coefficient of PPO for language models, adapted towards a target KL (Ziegler et al., 2019):
// coef *= 1 + clip(kl / target - 1, -0.2, 0.2) * steps / horizon
class AdaptiveKLController {
public:
    float coef, target;
    int64_t horizon;
    AdaptiveKLController(float initial = 0.2f, float target = 6.0f, int64_t horizon = 10000) : coef(initial), target(target), horizon(horizon) {}
    float update(float kl, int64_t steps) {
        float error = std::clamp(kl / target - 1.0f, -0.2f, 0.2f);
        coef *= 1.0f + error * (float)steps / (float)horizon;
        return coef;
    }
};

}  // namespace rl
