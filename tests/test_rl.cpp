// Tests for rl.h: value estimators against hand-written loops and hand-worked values, buffers, target
// updates, normalization, environments, every loss, language-model rollouts, and PPO end to end on a bandit.
//
//   ./test_rl            all tests
//   ./test_rl replay     only tests whose name contains "replay"

#include "test_util.h"

#include <map>
#include <set>

using dummygrad::gradcheck;

namespace {

ModernTransformerConfig tiny_lm() {
    ModernTransformerConfig c;
    c.vocab_size = 11;
    c.max_seq_len = 24;
    c.d_model = 16;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.n_layers = 2;
    c.hidden_dim = 24;
    c.qkv_bias = c.out_bias = c.ffn_bias = false;
    return c;
}

std::string discounted() {
    auto r = tensor({1, 1, 1}, {3, 1}), d = tensor({0, 1, 0}, {3, 1});
    // t2: 1 + 0.5 * 4 = 3; t1 ends an episode: 1; t0: 1 + 0.5 * 1
    CHECK(near(rl::discounted_returns(r, d, 0.5f, tensor({4.0f})), {1.5f, 1, 3}));
    CHECK(near(rl::discounted_returns(r, zeros({3, 1}), 1.0f), {3, 2, 1}));
    return "";
}

std::string gae_values() {
    int T = 5, N = 3;
    auto r = input({T, N}), v = input({T, N}), nv = input({N});
    auto d = tensor({0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0}, {T, N});
    float gamma = 0.9f, lambda = 0.8f;
    auto out = rl::gae(r, v, nv, d, gamma, lambda);
    auto rv = r->to_vector(), vv = v->to_vector(), dv = d->to_vector(), nvv = nv->to_vector(), a = out.advantages->to_vector();
    for (int i = 0; i < N; ++i) {
        double last = 0;
        for (int t = T - 1; t >= 0; --t) {
            size_t k = (size_t)(t * N + i);
            double next = t == T - 1 ? nvv[(size_t)i] : vv[(size_t)((t + 1) * N + i)];
            double delta = rv[k] + gamma * next * (1 - dv[k]) - vv[k];
            last = delta + gamma * lambda * (1 - dv[k]) * last;
            if (std::fabs(a[k] - last) > 1e-5) return "gae mismatch at t=" + std::to_string(t);
        }
    }
    CHECK(near(out.returns, add(out.advantages, v), 1e-6f));
    // lambda = 1: the returns are the discounted returns bootstrapped from next_value
    CHECK(near(rl::gae(r, v, nv, d, gamma, 1.0f).returns, rl::discounted_returns(r, d, gamma, nv), 1e-5f));
    // lambda = 0: one-step TD errors
    auto td0 = rl::gae(r, v, nv, d, gamma, 0.0f).advantages->to_vector();
    size_t k = (size_t)(1 * N + 0);
    if (std::fabs(td0[k] - (rv[k] + gamma * vv[(size_t)(2 * N)] - vv[k])) > 1e-5f) return "TD(0)";
    CHECK(expect_throw([&] { rl::gae(r, input({T, 2}), nv, d); }, "shape mismatch"));
    return "";
}

std::string sum_tree() {
    // Five leaves (not a power of two): every leaf is reached in proportion to its priority
    rl::SumTree tree(5);
    std::vector<double> p = {1, 0, 3, 0, 4};
    for (int i = 0; i < 5; ++i) tree.set(i, p[(size_t)i]);
    if (tree.total() != 8.0) return "total";
    std::vector<int> hits(5, 0);
    int n = 8000;
    for (int i = 0; i < n; ++i) hits[(size_t)tree.find((i + 0.5) * 8.0 / n)]++;
    for (int i = 0; i < 5; ++i) {
        if (std::fabs(hits[(size_t)i] / (double)n - p[(size_t)i] / 8.0) > 1e-3) return "leaf " + std::to_string(i) + " share";
    }
    tree.set(2, 0.0);
    if (tree.total() != 5.0) return "update";
    return "";
}

std::string replay() {
    rl::ReplayBuffer buf(5, 1);
    buf.add({{"obs", tensor({0, 0, 1, 1, 2, 2}, {3, 2})}, {"reward", tensor({0, 1, 2})}});
    buf.add({{"obs", tensor({3, 3, 4, 4, 5, 5, 6, 6}, {4, 2})}, {"reward", tensor({3, 4, 5, 6})}});
    if (buf.size() != 5) return "size";
    auto s = buf.sample(200);
    CHECK(shape_is(s["obs"], {200, 2}));
    CHECK(shape_is(s["index"], {200}));
    auto obs = s["obs"]->to_vector(), rew = s["reward"]->to_vector();
    std::set<int> seen;
    for (int i = 0; i < 200; ++i) {
        if (obs[(size_t)(2 * i)] != rew[(size_t)i] || obs[(size_t)(2 * i + 1)] != rew[(size_t)i]) return "rows mixed up";
        if (rew[(size_t)i] < 2) return "overwritten item sampled";
        seen.insert((int)rew[(size_t)i]);
    }
    if (seen.size() != 5) return "not every item sampled";
    CHECK(expect_throw([&] { buf.add({{"obs", zeros({1, 3})}, {"reward", zeros({1})}}); }, "shape change"));
    CHECK(expect_throw([&] { buf.add({{"obs", zeros({1, 2})}}); }, "missing key"));
    // Prioritized: one item with a large error is drawn most, and gets the smallest weight
    rl::ReplayBuffer pr(4, 2, true, 1.0f, 1.0f, 0.0f);
    pr.add({{"x", tensor({0, 1, 2, 3})}});
    pr.update_priorities(tensor({0, 1, 2, 3}), tensor({1, 1, 1, 5}));
    auto ps = pr.sample(4000);
    auto xs = ps["x"]->to_vector(), ws = ps["weight"]->to_vector();
    int big = 0;
    float w_big = 0, w_small = 0;
    for (size_t i = 0; i < xs.size(); ++i) {
        if (xs[i] == 3) {
            ++big;
            w_big = ws[i];
        } else {
            w_small = ws[i];
        }
    }
    if (std::fabs(big / 4000.0 - 5.0 / 8.0) > 0.03) return "prioritized share " + std::to_string(big / 4000.0);
    // beta = 1: weights (N p)^-1 / max: 1 for the small items, 1/5 for the big one
    if (std::fabs(w_small - 1.0f) > 1e-5f || std::fabs(w_big - 0.2f) > 1e-5f) return "importance weights";
    return "";
}

std::string rollout_buffer() {
    rl::RolloutBuffer buf;
    for (int t = 0; t < 4; ++t) {
        buf.add({{"obs", full({2, 3}, (float)t)}, {"action", tensor({0, 1})}, {"log_prob", tensor({-0.5f, -0.7f})},
                 {"value", zeros({2})}, {"reward", ones({2})}, {"done", zeros({2})}});
    }
    std::mt19937_64 early(0);
    CHECK(expect_throw([&] { buf.minibatches(3, early); }, "not finished"));
    buf.finish(zeros({2}), 1.0f, 1.0f);
    const auto& d = buf.data();
    CHECK(shape_is(d.at("obs"), {8, 3}));
    // gamma = lambda = 1, values 0: the advantage at step t is the number of rewards left
    CHECK(near(d.at("advantage"), {4, 4, 3, 3, 2, 2, 1, 1}));
    std::mt19937_64 rng(3);
    auto mbs = buf.minibatches(3, rng);
    if (mbs.size() != 3 || mbs[2].at("obs")->shape[0] != 2) return "minibatch sizes";
    float total = 0;
    for (auto& mb : mbs) total += sum(mb.at("advantage"))->item();
    if (total != 20.0f) return "minibatches do not cover the data once";
    return "";
}

std::string targets_and_norm() {
    Linear a(3, 2), b(3, 2);
    auto wa = a.W->to_vector(), wb = b.W->to_vector();
    rl::soft_update(a, b, 0.25f);
    std::vector<float> mixed;
    for (size_t i = 0; i < wa.size(); ++i) mixed.push_back(0.75f * wa[i] + 0.25f * wb[i]);
    CHECK(near(a.W, mixed, 1e-6f));
    rl::hard_update(a, b);
    CHECK(near(a.W, wb, 0.0f));
    // Running statistics over three batches equal those of all the data
    rl::RunningNorm norm({2});
    auto x1 = input({5, 2}, -1.0f, 3.0f), x2 = input({7, 2}, -2.0f, 1.0f), x3 = input({4, 2});
    norm.update(x1);
    norm.update(x2);
    norm.update(x3);
    auto all = cat({x1, x2, x3}, 0);
    CHECK(near(norm.mean, mean(all, 0, false), 1e-4f));
    CHECK(near(norm.var, mean(square(sub(all, mean(all, 0, true))), 0, false), 1e-3f));
    CHECK(near(norm.normalize(norm.mean), {0, 0}, 1e-6f));
    std::set<std::string> names;
    for (auto& [n, t] : norm.state_dict()) names.insert(n);
    if (!names.count("mean") || !names.count("count")) return "RunningNorm not in the state dict";
    return "";
}

std::string cartpole() {
    rl::CartPole env(200);
    auto o1 = env.reset(7);
    auto s1 = env.step(tensor({1.0f}));
    auto o2 = env.reset(7);
    CHECK(near(o2, o1, 0.0f));
    CHECK(near(env.step(tensor({1.0f})).obs, s1.obs, 0.0f));
    // Pushing one way always tips the pole within a few dozen steps
    env.reset(1);
    int steps = 0;
    for (; steps < 200; ++steps) {
        auto r = env.step(tensor({1.0f}));
        if (r.reward->item() != 1.0f) return "reward";
        if (r.terminated->item() > 0) break;
    }
    if (steps >= 100) return "pushing right did not end the episode";
    CHECK(expect_throw([&] { env.step(tensor({2.0f})); }, "bad action"));
    // A vector of environments resets finished ones and reports their episodes
    rl::VectorEnv envs([] { return std::make_unique<rl::CartPole>(10); }, 3, 0);
    auto obs = envs.reset();
    CHECK(shape_is(obs, {3, 4}));
    int ended = 0;
    for (int t = 0; t < 30; ++t) {
        auto r = envs.step(tensor({0, 1, 0}));
        CHECK(shape_is(r.reward, {3}));
        ended += (int)sum(add(r.terminated, r.truncated))->item();
    }
    auto episodes = envs.finished_episodes();
    if ((int)episodes.size() != ended || ended < 3) return "finished episodes: " + std::to_string(episodes.size());
    for (auto& [ret, len] : episodes) {
        if (ret != (float)len || len > 10) return "episode return / length";
    }
    return "";
}

std::string ppo_values() {
    auto lp = leaf_of(tensor({-0.5f, -1.0f, -2.0f, -0.3f}));
    auto adv = tensor({1, -1, 2, 0});
    auto v = leaf_of(tensor({0.5f, 0.0f, 1.0f, 2.0f}));
    auto ret = tensor({1, 0, 0, 2});
    auto ent = tensor({0.7f, 0.7f, 0.7f, 0.7f});
    rl::PPOConfig c;
    c.normalize_advantages = false;
    auto out = rl::ppo_loss(lp, lp->detach(), adv, v, ret, ent, c);
    CHECK(near(out.policy, {-0.5f}));            // -mean(A) at ratio 1
    CHECK(near(out.value, {0.5f * 1.25f / 4}));  // 0.5 mean((v - R)^2)
    CHECK(near(out.total, {-0.5f + 0.5f * 0.15625f - 0.01f * 0.7f}, 1e-6f));
    if (out.approx_kl != 0.0f || out.clip_fraction != 0.0f) return "kl / clip at ratio 1";
    out.total->backward();
    if (!lp->grad || !v->grad) return "gradients";
    // Value clipping: the larger of the clipped and unclipped errors
    c.value_clip = 0.1f;
    auto old_v = tensor({0.0f, 0.0f, 0.0f, 0.0f});
    auto clipped = rl::ppo_loss(lp, lp->detach(), adv, v, ret, ent, c, old_v);
    // v - old: (0.5, 0, 1, 2) -> clipped (0.1, 0, 0.1, 0.1); errors max((v-R)^2, (vc-R)^2) = (0.81, 0, 1, 3.61)
    CHECK(near(clipped.value, {0.5f * (0.81f + 0 + 1 + 3.61f) / 4}, 1e-5f));
    // Normalized advantages have mean 0, so the policy loss at ratio 1 is 0
    c.normalize_advantages = true;
    CHECK(near(rl::ppo_loss(lp, lp->detach(), adv, v, ret, ent, c).policy, {0}, 1e-6f));
    return "";
}

std::string dqn_values() {
    auto q = leaf_of(tensor({1, 2, 3, 4}, {2, 2}));
    auto action = tensor({1, 0}), reward = tensor({1, 1}), done = tensor({0, 1});
    auto next_t = tensor({5, 6, 7, 8}, {2, 2}), next_o = tensor({1, 0, 0, 1}, {2, 2});
    // Targets: 1 + 0.5 * max(5, 6) = 4, and 1 (episode over); taken 2 and 3
    auto plain = rl::dqn_loss(q, action, reward, done, next_t, 0.5f);
    CHECK(near(plain.td_error, {-2, 2}));
    // Double DQN: the online network picks action 0 in row 0, valued 5 by the target network
    auto dbl = rl::dqn_loss(q, action, reward, done, next_t, 0.5f, next_o);
    CHECK(near(dbl.td_error, {-1.5f, 2}));
    // Huber with delta 1: |e| - 0.5 for both rows
    CHECK(near(dbl.loss, {(1.0f + 1.5f) / 2}));
    dbl.loss->backward();
    CHECK(near(q->grad, {0, -0.5f, 0.5f, 0}));  // only the taken actions, clipped to +-1, over B
    auto weighted = rl::dqn_loss(q, action, reward, done, next_t, 0.5f, next_o, tensor({1, 0}), 0.0f);
    CHECK(near(weighted.loss, {0.5f * 1.5f * 1.5f / 2}));
    return "";
}

std::string sac_values() {
    manual_seed(4);
    auto m = input({6, 2}, -0.5f, 0.5f), log_std = input({6, 2}, -1.5f, -0.5f);
    auto s = rl::squashed_gaussian(m, log_std);
    // The same density as a Normal pushed through tanh
    distributions::TransformedDistribution td(std::make_shared<distributions::Normal>(m, exp(log_std)), {std::make_shared<distributions::TanhTransform>()});
    CHECK(near(s.log_prob, sum(td.log_prob(s.action), -1, false), 2e-3f, 1e-3f));
    auto det = rl::squashed_gaussian(m, log_std, true, 2.0f, 1.0f);
    CHECK(near(det.action, add_scalar(mul_scalar(tanh(m), 2.0f), 1.0f), 1e-6f));
    CHECK(near(rl::sac_critic_target(tensor({1, 1}), tensor({0, 1}), tensor({3, 5}), tensor({4, 2}), tensor({-1, -1}), 0.2f, 0.5f),
               {1 + 0.5f * (3 + 0.2f), 1}, 1e-6f));
    CHECK(near(rl::sac_actor_loss(tensor({-1, -2}), tensor({1, 3}), tensor({2, 0}), 0.5f), {(-0.5f - 1 + -1 - 0) / 2}));
    auto log_alpha = leaf_of(tensor({0.0f}));
    // Entropy below target (log pi + target > 0): the loss pushes alpha up
    rl::sac_alpha_loss(log_alpha, tensor({1.0f, 1.0f}), -0.5f)->backward();
    if (!(log_alpha->grad->item() < 0)) return "alpha gradient sign";
    return "";
}

std::string language_models() {
    // GRPO at old = new = reference: the loss is minus the mean advantage, KL 0
    auto lp = leaf_of(tensor({-1, -2, -3, -1, -2, -3}, {2, 3}));
    auto full_mask = ones({2, 3});
    auto g = rl::grpo_loss(lp, lp->detach(), lp->detach(), tensor({1, 1}), full_mask);
    CHECK(near(g.loss, {-1}));
    if (g.kl != 0.0f || g.clip_fraction != 0.0f) return "kl / clip";
    // Responses of 1 and 3 tokens: sequence-level averaging weighs them equally, token-level by length
    auto mask = tensor({1, 0, 0, 1, 1, 1}, {2, 3});
    CHECK(near(rl::grpo_loss(lp, lp->detach(), lp->detach(), tensor({1, 0}), mask).loss, {-0.5f}));
    CHECK(near(rl::grpo_loss(lp, lp->detach(), lp->detach(), tensor({1, 0}), mask, 0.2f, 0.04f, true).loss, {-0.25f}));
    CHECK(gradcheck([&](const TensorList& x) { return rl::grpo_loss(x[0], tensor({-1.1f, -2, -2.9f, -1, -2.2f, -3}, {2, 3}), tensor({-1, -1.8f, -3, -1.2f, -2, -3}, {2, 3}), tensor({0.5f, -1}), mask).loss; },
                    {tensor({-1, -2, -3, -1, -2, -3}, {2, 3})}));
    CHECK(near(rl::bradley_terry_loss(tensor({2.0f}), tensor({0.0f})), {std::log1p(std::exp(-2.0f))}, 1e-6f));
    auto hidden = arange(0, 24)->reshape({2, 3, 4});
    CHECK(near(rl::last_token_hidden(hidden, tensor({1, 1, 0, 1, 1, 1}, {2, 3})), {4, 5, 6, 7, 20, 21, 22, 23}));
    rl::AdaptiveKLController kl(0.2f, 6.0f, 100);
    // KL above target raises the coefficient by the clipped error: 0.2 * (1 + 0.2 * 10 / 100); below lowers it
    float up = kl.update(12.0f, 10);
    if (std::fabs(up - 0.2f * 1.02f) > 1e-7f) return "KL controller up: " + std::to_string(up);
    float down = kl.update(0.0f, 10);
    if (std::fabs(down - up * 0.98f) > 1e-7f) return "KL controller down: " + std::to_string(down);
    // Rollouts from a real model: masks stop after eos
    manual_seed(6);
    ModernTransformer model(tiny_lm());
    GenerateOptions o;
    o.max_new_tokens = 8;
    o.temperature = 1.5f;
    o.eos = {3};
    auto r = rl::sample_group(model, tensor({1, 2, 5}), 6, o);
    CHECK(shape_is(r.response_mask, r.ids->shape));
    auto ids = r.ids->to_vector(), m = r.response_mask->to_vector();
    int64_t T = r.ids->shape[1];
    for (int64_t row = 0; row < 6; ++row) {
        float counted = 0;
        for (int64_t t = 0; t < T; ++t) {
            float v = m[(size_t)(row * T + t)];
            if (t < 3 && v != 0) return "prompt counted";
            counted += v;
            if (v > 0 && ids[(size_t)(row * T + t)] == 3 && t + 1 < T && m[(size_t)(row * T + t + 1)] != 0) return "counted past eos";
        }
        if ((int64_t)counted != r.lengths[(size_t)row]) return "lengths";
    }
    auto [logp, lmask] = rl::token_log_probs_of(model, r, 1.5f);  // at the sampling temperature
    CHECK(shape_is(logp, {6, T - 1}));
    if (amax(logp)->item() > 1e-6f) return "log-probs above 0";
    // Several prompts of different lengths: padded at the end, every row scores as it would alone
    auto many = rl::sample_prompts(model, {{1, 2, 5, 4}, {7}}, 3, o);
    CHECK(shape_is(many.by_prompt(zeros({6})), {2, 3}));
    if (many.prompt_lens != std::vector<int64_t>{4, 4, 4, 1, 1, 1}) return "prompt lengths";
    auto [all_lp, all_mask] = rl::token_log_probs_of(model, many);
    int64_t W = many.ids->shape[1];
    auto all_v = all_lp->to_vector(), mask_v = all_mask->to_vector();
    for (int64_t row = 0; row < 6; ++row) {
        int64_t len = many.prompt_lens[(size_t)row] + many.lengths[(size_t)row];
        if (len < 2) continue;
        rl::Rollout alone;
        alone.ids = make_contiguous(narrow(narrow(many.ids, 0, row, 1), 1, 0, len));
        alone.response_mask = make_contiguous(narrow(narrow(many.response_mask, 0, row, 1), 1, 0, len));
        auto single = rl::token_log_probs_of(model, alone).first->to_vector();
        for (int64_t t = 0; t < len - 1; ++t) {
            if (mask_v[(size_t)(row * (W - 1) + t)] == 0) continue;
            if (std::fabs(all_v[(size_t)(row * (W - 1) + t)] - single[(size_t)t]) > 1e-4f) return "padding changed row " + std::to_string(row);
        }
    }
    return "";
}

// Two arms paying 0 and 1: PPO through VectorEnv, RolloutBuffer and ppo_loss learns to pull the second
struct Bandit : rl::Env {
    rl::Space observation_space() const override { return {false, 0, {1}, 0, 0}; }
    rl::Space action_space() const override { return {true, 2, {}, 0, 0}; }
    TensorPtr reset(uint64_t) override { return tensor({1.0f}); }
    rl::StepResult step(const TensorPtr& a) override { return {tensor({1.0f}), tensor({a->item()}), tensor({1.0f}), tensor({0.0f}), nullptr}; }
};

std::string ppo_bandit() {
    manual_seed(8);
    rl::VectorEnv envs([] { return std::make_unique<Bandit>(); }, 8, 0);
    auto logits = leaf_of(zeros({2}));
    auto value = leaf_of(zeros({1}));
    optim::Adam opt(5e-2f);
    std::mt19937_64 rng(1);
    auto obs = envs.reset();
    for (int iter = 0; iter < 30; ++iter) {
        rl::RolloutBuffer buf;
        for (int t = 0; t < 4; ++t) {
            TensorPtr action, logp;
            {
                NoGradGuard ng;
                distributions::Categorical pi(expand(unsqueeze(logits, 0), {8, 2}));
                action = pi.sample();
                logp = pi.log_prob(action);
            }
            auto step = envs.step(action);
            buf.add({{"action", action}, {"log_prob", logp}, {"value", expand(value->detach(), {8})}, {"reward", step.reward}, {"done", step.terminated}});
            obs = step.obs;
        }
        buf.finish(zeros({8}));
        for (int epoch = 0; epoch < 2; ++epoch) {
            for (auto& mb : buf.minibatches(16, rng)) {
                int64_t B = mb.at("action")->shape[0];
                distributions::Categorical pi(expand(unsqueeze(logits, 0), {B, 2}));
                auto out = rl::ppo_loss(pi.log_prob(mb.at("action")), mb.at("log_prob"), mb.at("advantage"), expand(value, {B}), mb.at("return"), pi.entropy());
                logits->grad = value->grad = nullptr;
                out.total->backward();
                opt.step({logits, value});
            }
        }
    }
    float p1 = softmax(logits, 0)->to_vector()[1];
    if (p1 < 0.9f) return "P(better arm) " + std::to_string(p1);
    return "";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) g_filter = argv[1];
    manual_seed(0);
    std::cout << "dummygrad RL test suite\n";
    run("rl/discounted", discounted);
    run("rl/gae", gae_values);
    run("rl/sum_tree", sum_tree);
    run("rl/replay", replay);
    run("rl/rollout_buffer", rollout_buffer);
    run("rl/targets_norm", targets_and_norm);
    run("rl/cartpole", cartpole);
    run("rl/ppo", ppo_values);
    run("rl/dqn", dqn_values);
    run("rl/sac", sac_values);
    run("rl/language_models", language_models);
    run("rl/ppo_bandit", ppo_bandit);
    return report();
}
