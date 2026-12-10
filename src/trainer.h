#pragma once
// A training loop with the usual parts wired together, so an experiment is a model, an optimizer and a
// loss function:
//
//   TrainerConfig cfg;
//   cfg.max_steps = 5000;
//   cfg.grad_accum = 4;                      // 4 micro-batches per optimizer step
//   cfg.autocast = DType::Float16;           // mixed precision; adds a GradScaler
//   cfg.clip_norm = 1.0f;
//   cfg.eval_every = 250;
//   cfg.checkpoint_path = "runs/exp1/ckpt.safetensors";   // resumes from it when it exists
//   cfg.log_dir = "runs/exp1";               // TensorBoard events and metrics.csv
//   optim::AdamW opt(3e-4f);
//   Trainer<optim::AdamW> trainer(model, opt, cfg, std::make_shared<optim::WarmupCosineLR>(3e-4f, 200, 5000));
//   trainer.fit([&](int64_t step, int64_t micro) { auto b = train.sample(16, 256, rng, Device::CUDA);
//                                                  return fused_cross_entropy(model.forward(b.inputs), b.targets); },
//               [&] { return evaluate(model, val); });
//
// Each step: the learning rate from the schedule, grad_accum forward/backward passes (each loss divided by
// grad_accum), unscale and clip, the optimizer step (skipped on fp16 overflow), then logging, evaluation,
// early stopping and checkpoints. The model is in train() mode during steps and eval() during evaluation.

#include "module.h"
#include "nn/grad_scaler.h"
#include "nn/lora.h"
#include "nn/modern_layers.h"
#include "nn/optim.h"
#include "tensorboard.h"
#include "training.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <sys/stat.h>

struct TrainerConfig {
    int64_t max_steps = 1000;
    int64_t grad_accum = 1;
    float clip_norm = 0.0f;            // 0: no clipping
    DType autocast = DType::Float32;   // Float16 or BFloat16 for mixed precision (Float16 adds loss scaling)
    int64_t log_every = 10;            // 0: never
    int64_t eval_every = 0;            // 0: never
    int64_t save_every = 0;            // 0: only at the end (when checkpoint_path is set)
    std::string checkpoint_path;       // resumable checkpoint; empty: none
    bool resume = true;                // continue from checkpoint_path when it exists
    bool save_best = true;             // also keep <checkpoint_path>.best with the lowest eval loss
    std::string log_dir;               // TensorBoard events and metrics.csv; empty: none
    int64_t early_stop_patience = 0;   // evaluations without improvement before stopping; 0: never
    float early_stop_min_delta = 0.0f;
    bool verbose = true;               // print a line at each log and eval
};

template <typename Opt>
class Trainer {
public:
    // The loss of one micro-batch; with grad_accum > 1 it is called grad_accum times per step
    using LossFn = std::function<std::shared_ptr<Tensor>(int64_t step, int64_t micro)>;
    using EvalFn = std::function<float()>;
    // Called after every optimizer step with the step number (1-based) and the mean loss
    std::function<void(int64_t step, float loss)> on_step;

    Trainer(Module& model, Opt& opt, TrainerConfig config, std::shared_ptr<optim::LRScheduler> schedule = nullptr)
        : model_(model), opt_(opt), cfg_(std::move(config)), schedule_(std::move(schedule)),
          scaler_(65536.0f, 2.0f, 0.5f, 2000, cfg_.autocast == DType::Float16) {
        if (cfg_.grad_accum < 1) throw std::invalid_argument("Trainer: grad_accum must be at least 1");
        if (!cfg_.log_dir.empty()) {
            tb_ = std::make_unique<SummaryWriter>(cfg_.log_dir);
            csv_ = std::make_unique<MetricsLogger>(cfg_.log_dir + "/metrics.csv", /*echo=*/false, /*append=*/cfg_.resume);
        }
    }

    // Trains until max_steps (or early stopping) and returns the final state; resumes when asked to
    TrainingState fit(const LossFn& loss_fn, const EvalFn& eval_fn = nullptr) {
        auto params = trainable_parameters(model_);
        if (params.empty()) throw std::invalid_argument("Trainer: the model has no trainable parameters");
        if (cfg_.resume && !cfg_.checkpoint_path.empty() && exists(cfg_.checkpoint_path)) {
            state_ = load_checkpoint(cfg_.checkpoint_path, model_, &opt_);
            scaler_.load_from(state_);
            auto it = state_.scalars.find("trainer.best");
            if (it != state_.scalars.end()) best_ = (float)it->second;
            if (cfg_.verbose) std::printf("resumed from %s at step %lld\n", cfg_.checkpoint_path.c_str(), (long long)state_.step);
        }
        model_.train();
        auto started = std::chrono::steady_clock::now();
        int64_t first = state_.step;
        bool stop = false;
        while (state_.step < cfg_.max_steps && !stop) {
            int64_t step = state_.step;
            if (schedule_) opt_.lr = schedule_->lr_at(step);
            ::zero_grad(params);
            double total = 0.0;
            for (int64_t micro = 0; micro < cfg_.grad_accum; ++micro) {
                std::shared_ptr<Tensor> loss;
                {
                    AutocastGuard autocast(cfg_.autocast);
                    loss = loss_fn(step, micro);
                }
                total += (double)loss->item();
                auto scaled = cfg_.grad_accum > 1 ? mul_scalar(loss, 1.0f / (float)cfg_.grad_accum) : loss;
                scaler_.scale(scaled)->backward();
            }
            float grad_norm = -1.0f;
            if (cfg_.clip_norm > 0.0f) {
                scaler_.unscale(params);
                if (!scaler_.found_inf()) grad_norm = clip_grad_norm_(params, cfg_.clip_norm);
            }
            bool stepped = scaler_.step(opt_, params);
            if (scaler_.enabled()) scaler_.update();
            state_.step = step + 1;
            float mean_loss = (float)(total / (double)cfg_.grad_accum);
            last_loss_ = mean_loss;
            if (on_step) on_step(state_.step, mean_loss);

            if (cfg_.log_every > 0 && state_.step % cfg_.log_every == 0) {
                double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                double rate = (double)(state_.step - first) / std::max(secs, 1e-9);
                log(state_.step, "train/loss", mean_loss);
                log(state_.step, "train/lr", opt_.lr);
                if (grad_norm >= 0.0f) log(state_.step, "train/grad_norm", grad_norm);
                if (scaler_.enabled()) log(state_.step, "train/loss_scale", scaler_.get_scale());
                log(state_.step, "train/steps_per_sec", (float)rate);
                if (cfg_.verbose) {
                    std::printf("step %lld  loss %.4f  lr %.3g%s  %.2f steps/s%s\n", (long long)state_.step, mean_loss, opt_.lr,
                                grad_norm >= 0.0f ? ("  |g| " + std::to_string(grad_norm)).c_str() : "", rate, stepped ? "" : "  (skipped: inf/NaN)");
                }
            }
            if (eval_fn && cfg_.eval_every > 0 && state_.step % cfg_.eval_every == 0) stop = evaluate(eval_fn);
            if (cfg_.save_every > 0 && state_.step % cfg_.save_every == 0) save(cfg_.checkpoint_path);
        }
        if (eval_fn && (cfg_.eval_every == 0 || state_.step % cfg_.eval_every != 0)) evaluate(eval_fn);
        save(cfg_.checkpoint_path);
        if (tb_) tb_->flush();
        return state_;
    }

    const TrainingState& state() const { return state_; }
    float best_eval() const { return best_; }
    float last_loss() const { return last_loss_; }
    GradScaler& scaler() { return scaler_; }
    SummaryWriter* tensorboard() { return tb_.get(); }

private:
    static bool exists(const std::string& path) {
        struct stat st;
        return stat(path.c_str(), &st) == 0;
    }
    void log(int64_t step, const std::string& name, float value) {
        if (tb_) tb_->add_scalar(name, value, step);
        if (csv_) csv_->log(step, {{name, value}});
    }
    // Runs the evaluation; returns whether to stop early
    bool evaluate(const EvalFn& eval_fn) {
        model_.eval();
        float v;
        {
            NoGradGuard no_grad;
            AutocastGuard autocast(cfg_.autocast);
            v = eval_fn();
        }
        model_.train();
        log(state_.step, "eval/loss", v);
        bool improved = v < best_ - cfg_.early_stop_min_delta;
        if (cfg_.verbose) std::printf("step %lld  eval %.4f%s\n", (long long)state_.step, v, improved ? "  (best)" : "");
        if (improved) {
            best_ = v;
            bad_evals_ = 0;
            if (cfg_.save_best && !cfg_.checkpoint_path.empty()) save(cfg_.checkpoint_path + ".best");
            return false;
        }
        return cfg_.early_stop_patience > 0 && ++bad_evals_ >= cfg_.early_stop_patience;
    }
    void save(const std::string& path) {
        if (path.empty()) return;
        state_.scalars["trainer.best"] = best_;
        scaler_.save_to(state_);
        save_checkpoint(path, model_, &opt_, state_);
    }

    Module& model_;
    Opt& opt_;
    TrainerConfig cfg_;
    std::shared_ptr<optim::LRScheduler> schedule_;
    GradScaler scaler_;
    std::unique_ptr<SummaryWriter> tb_;
    std::unique_ptr<MetricsLogger> csv_;
    TrainingState state_;
    float best_ = std::numeric_limits<float>::infinity();
    float last_loss_ = std::numeric_limits<float>::quiet_NaN();
    int64_t bad_evals_ = 0;
};
