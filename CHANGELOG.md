# Changelog

All notable changes to dummygrad are documented here. Versions follow [Semantic Versioning](https://semver.org/); while the major version is 0, minor releases may change behavior.

## [Unreleased]

## [0.11.0] - 2026-12-11

Flash attention, pretrained weights for any architecture, and a leaner engine:
- fp16 attention on CUDA no longer forms score matrices, forward or backward. The training step is 8% (23M parameters) to 12% (100M) faster on a T4, and attention's own time drops from 25 to 9.5 ms forward and from 45 to 31 ms backward.
- `load_pretrained` / `save_pretrained` load a Hugging Face checkpoint into any model by name rules, so the engine needs no code per architecture.
- The Metal and TPU backends, duplicate legacy optimizers and losses, and Qwen support are removed: about 3,800 lines.

How it was tested:
- CI runs every suite on Linux (with and without BLAS) and macOS, and under ASan + UBSan and TSan. All pass.
- On a Colab T4, the flash kernels match the GEMM path on outputs and all three gradients in 11 cases, and `test_models`, `test_engine` and `test_parity` pass.
- GPT-2 and SmolLM-135M, loaded through the rules, match Hugging Face's logits to within 3.3e-6 in fp32 and give the same greedy text.

### Upgrading
- `Device::MPS` and `Device::TPU` are gone: use `Device::CPU` (with Accelerate on Apple Silicon) or `Device::CUDA`.
- `load_llama` no longer reads Qwen2 or Qwen3 checkpoints, and `attention_bias` means biases on all four attention projections.
- `SGD` is `optim::SGD`, whose default learning rate is 1e-3 instead of 0.01. Pass the rate explicitly to keep the old one.
- `load_llama` and `load_gpt2` are strict about unknown checkpoint tensors: one that no rule covers is an error that names it, where it used to be skipped. The tensors known to appear in these checkpoints are ignored explicitly.
- `nn/conv1d.h` and `nn/conv2d.h` are gone; `conv1d` and `conv2d` come with `dummy_core.h` as before.

### Added
- **Pretrained weights into any architecture**: `load_pretrained(model, dir, rules)` and `save_pretrained` map checkpoint tensors to a model's parameters by name rules (`pretrained::Rule`), with `{i}` for layer numbers, Linear weights transposed automatically, packed tensors split (`Rule::split`), rows reordered (`reorder_rows`), unused tensors dropped (`Rule::ignore`), and any stored dtype loaded into each tensor's own dtype and device. Strict by default, with errors that name the checkpoint and model tensors. `load_llama`, `save_llama` and `load_gpt2` are now rule lists (`llama_rules`, `gpt2_rules`), so the rest of their code is gone.
- **Flash attention on CUDA** (fp16, tensor cores, head dims a multiple of 16 up to 128): forward and backward kernels that never form the [queries, keys] score matrices, with the masks, causality, past keys, shared key/value heads and strided layouts of the GEMM path. Deterministic (no atomics). On by default under fp16 autocast; `cuda::set_attention_flash(false)` and `dg_bench --no-flash` turn it off.
- **Query and key norms**: `MultiHeadAttention::Options::qk_norm` (and `ModernTransformerConfig::qk_norm`) adds an RMSNorm over each head's queries and keys before RoPE, a common fix for attention logits that grow during training.
- **Activation checkpointing per block**: `ModernTransformerConfig::checkpoint_blocks` keeps only each block's input and recomputes the rest during backward, for less activation memory at the cost of one more forward pass. Same loss and gradients as without.

### Fixed
- `mse`, `mae` / `l1loss` and `cross_entropy` (probabilities against probabilities) gave the target no gradient, returned shape `[1, 1]` instead of a scalar, and counted elements in an `int`. They are now built from `mse_loss`, `l1_loss` and differentiable ops, so both arguments get gradients, the result is a scalar, and higher-order gradients work.
- `concat` indexed in `int` (wrong past 2^31 elements) and copied on the host one element at a time. It now calls `cat`.

### Changed
- `Adam` and `SGD` are `optim::AdamW` and `optim::SGD` (`AdamW` too). The arithmetic, argument order and checkpoint names are unchanged; the old classes were a second copy of the same optimizers. `SGD`'s default learning rate is now 1e-3, as in `optim::SGD`, instead of 0.01. SGD checkpoints written before this, without a step count, still load their momentum.
- `CosineAnnealingLR` moved from the layers header to `nn/optim.h` with the other schedulers.
- `examples/train_colab.cpp` moved from `src/`.

### Removed
- **Qwen2 models** in `load_llama` and `save_llama`. `attention_bias` now means biases on all four attention projections, as in Llama.
- **The Metal (`Device::MPS`) and TPU (`Device::TPU`) backends.** Neither ran matrix products: Metal had a few elementwise kernels, masks and AdamW, and the TPU backend ran five elementwise ops through XLA. Everything else went through the host, and no test covered either. `Device` is now `CPU` or `CUDA`; on Apple Silicon the CPU backend with Accelerate does the work. About 2,300 lines, plus the Objective-C++ build step and the `dl` link on every macOS build.
- The `im2col` op (replaced by `unfold`, which also handles 1-D and 3-D inputs and dilation), its CUDA kernels, and the CUDA kernels of the old losses and the old AdamW.
- `nn/conv1d.h` and `nn/conv2d.h`: `conv1d` and `conv2d` are now in `ops/conv_ops.h`, calling `conv_nd` directly. The unused `src/example_mars.cpp`.

## [0.10.0] - 2026-12-10

The toolkit release. Most of what PyTorch, its domain libraries and the usual research add-ons offer, written for this engine and in its style:
- PyTorch-parity ops and module tools (hooks, `functional_call`, `vmap`)
- int8 / NF4 quantization and QLoRA
- a `Trainer` and research optimizers
- preference-tuning, RL and contrastive objectives
- reinforcement learning (`rl.h`)
- batched and speculative generation
- interpretability tools and model merging

Also 20% less memory for fp16 training on the 100M-parameter benchmark model, the bugs found in the post-v0.9.0 audit fixed, and the pretrained loaders checked against Hugging Face on real models.

How it was tested:
- CI runs every suite on Linux (with and without BLAS) and macOS, and under ASan + UBSan and TSan. They all pass, with no sanitizer findings.
- On a Kaggle T4, `test_parity` (33 tests, including CUDA quantization against the CPU) and `test_rl` (12) pass.

### Upgrading
These calls now throw on input they used to mishandle silently or with undefined behaviour:
- `sample_logits`, `generate` and `beam_search`: invalid sampling options, and NaN or +inf logits.
- `nonzero`, `masked_select`, `unique`, `searchsorted`, `bincount`, `randperm` and `multinomial`: positions or counts past 2^24, which float32 cannot represent exactly.
- `init::eye_`: tensors that are not 2-D.
- Loading a tokenizer whose `post_processor` names a token missing from the vocabulary.

Code that only calls these on valid input is unaffected. Otherwise the release adds API and changes no existing behaviour.

### Faster
- **20% less memory for the 100M-parameter benchmark model in fp16** (3335 MB against 4146 on a T4; 4069 against 5254 in fp32), and about 1.5% less GPU time per step (kernel time 242.8 against 246.5 ms, measured second on a hotter GPU).
  - `model.loss(inputs, targets)` on `ModernTransformer` and `GPT`, through the new `linear_cross_entropy(hidden, weight, targets)`: the output layer and the loss without the [batch, time, vocab] logits, formed a chunk of rows at a time and dropped once they are gradients (430 MB of the saving here). `hidden_states()` gives the last normalized states. `dg_bench`, the examples and the README train with it; `dg_bench --full-logits` times the old way.
  - Attention reads Q, K and V in place in the [batch, time, heads, dim] layout the projections write, and writes its output in it, so the transposes around it are views: its GEMMs take per-operand strides (pointer-array batched GEMMs). Shared key/value heads (grouped-query attention) are read in place instead of repeated; their gradients are formed per query head and summed per group. `MultiHeadAttention` no longer calls `repeat_kv`; the CPU, the tiled long-sequence kernels and second derivatives repeat as before.
  - SwiGLU's `silu(gate) * up` is one kernel (`silu_mul`), and both its gradients another: 7.2 ms of kernels per step against 13.7.
  - `RMSNorm` writes the autocast dtype on a GPU: the GEMMs after it read it as it is (26 fewer fp32 to fp16 conversions a step), and the gradients they return, and their sums over Q/K/V and gate/up, stay in half precision (36 of the 61 fp32 gradient additions a step become fp16 ones), as under torch autocast. About 2% less GPU time per step (234.3 against 238.7 ms, averaged over both orders).

### Added
- **PyTorch parity and research toolkit** (all header-only, all in `dummy_core.h`, tested in the new `test_parity` suite):
  - *Ops:* 80 more `torch.*` / `torch.special.*` functions (`composite_ops.h`): NaN-aware reductions, `isclose`/`isin`, `cov`/`corrcoef`, `gammainc`, `polygamma`, `ndtri`, `rot90`, `block_diag`, `tensor_split`, `*_scatter`, `combinations`, `pad_sequence`, `pdist`, ...; `linalg.multi_dot`, `vector_norm`, `householder_product`, `lu_solve`, `tensorinv`/`tensorsolve`; `fft.rfftn`/`irfftn`/`hfft`/`ihfft`; `vmap` and `per_sample_grads`.
  - *Modules:* forward and gradient hooks with removable handles, `named_modules`, `get_submodule`, `apply`, `functional_call`; `ModuleDict`, `ParameterList`/`ParameterDict`; `LazyLinear`, `Fold`/`Unfold`, `ChannelShuffle`, `RReLU` and other activations; `TransformerEncoder`/`TransformerDecoder`; loss modules (`nn/losses.h`); pruning (`nn/prune.h`); `init::orthogonal_`, `dirac_`, `sparse_`, `calculate_gain`.
  - *Quantization:* int8 and NF4 weights (`Linear::quantize`, `quantize(model)`), dequantized by CUDA kernels; QLoRA (LoRA on an NF4 model).
  - *Training:* `Trainer` (accumulation, autocast, clipping, schedules, eval, early stopping, resumable checkpoints, TensorBoard); `SummaryWriter` writing TensorBoard event files; LAMB, LARS, Adan, AdEMAMix, Sophia, schedule-free AdamW, Shampoo; warmup-cosine, WSD and chained schedules; SAM, `lr_find`, `freeze`, `decay_groups`, gradient norms; `TensorDataset`, `random_split`, samplers (weighted, distributed); evaluation metrics (`metrics.h`).
  - *Objectives:* DPO / IPO / SimPO, PPO, GRPO advantages, KL estimators, InfoNCE, CLIP, distillation (`nn/objectives.h`); diffusion noise schedules with DDPM / DDIM sampling (`nn/diffusion.h`).
  - *Models and inference:* Mamba and minGRU blocks on a parallel linear scan (`nn/ssm.h`); speculative decoding; stop sequences, frequency / presence penalties, `no_repeat_ngram_size`, logit bias and a logits-processor hook in `generate`; `generate_batch` for prompts of different lengths (left-padded, padding masked out; each row as it would be alone), through an optional attention mask in `ModernTransformer::forward_cached`.
  - *Reinforcement learning* (`rl.h`, tested in the new `test_rl` suite), in TorchRL's split: environments (`Env`, auto-resetting `VectorEnv`, `CartPole`), `RunningNorm`, `discounted_returns` and `gae`, `RolloutBuffer`, `ReplayBuffer` (uniform or prioritized on a sum tree), `soft_update` / `hard_update`, `ppo_loss` (value clipping, approximate KL, clip fraction), `dqn_loss` (double DQN, importance weights), SAC's losses and `squashed_gaussian`. For language models: `sample_prompts` / `sample_group` rollouts with response masks, `token_log_probs_of`, `grpo_loss` (sequence- or token-level), `bradley_terry_loss` for reward models, `last_token_hidden`, `AdaptiveKLController`.
  - *Research tools:* activation caching, patching and ablation (`nn/inspect.h`); sparse autoencoders, logit lens, linear probes (`nn/interp.h`); model merging: soups, SLERP, task arithmetic, TIES, DARE (`nn/merge.h`); twelve more distributions and transforms.
- `StudentT.variance()` and `.entropy()`, `OneHotCategorical.variance()` (they threw "not available").
- Tests for what no test reached: Cauchy, StudentT, Chi2 and OneHotCategorical against closed forms, sample moments and Monte Carlo entropy; ConstantLR, LambdaLR, PolynomialLR; SelfAttention against attention written out; MARS (learning and rollout); every mask's values; `sinusoidal_positions`, `clip_grad_value_`, `l1loss`/`mae`, `init::eye_`/`ones_`/`uniform_`; `MappedFile` and `io::SafeTensorsFile` on good, empty, truncated and lying files.
- **Sanitizers in CI.** The three CPU suites run under AddressSanitizer with LeakSanitizer and UndefinedBehaviorSanitizer, and under ThreadSanitizer with 4 threads (clang, no BLAS, so that every kernel is instrumented). On the first run they found one bug (below): no memory errors, no leaks, no data races.
- **Checked against Hugging Face on real models.** `tests/compare_pretrained.py` (with the `pretrained_dump` target) loads GPT-2, SmolLM-135M and Qwen2.5-0.5B and compares token ids with `tokenizers` on 20 kinds of text, logits in fp32 and fp16 with `transformers`, and 32 greedy tokens. On a T4: fp32 logits within 3.3e-6 (GPT-2), 1.3e-6 (SmolLM) and 5.3e-6 (Qwen2.5) of the largest logit, the same most likely token at every position in fp32 and fp16, the same greedy text, and equal ids on every text but NFD-decomposed accents (NFC is not applied).
- Tokenizers with a `Digits` pre-tokenizer step (SmolLM, StarCoder) load; they were rejected.

### Fixed
- **Sampling:** `min_p` above 1 removed every candidate and then read an empty list (undefined behaviour). `sample_logits` now requires `min_p` and `top_p` in [0, 1], `top_k >= 0` and options that are not NaN, and throws on NaN or +inf logits instead of returning the last token (greedy decoding skipped NaN). `-inf` logits (masked tokens) are allowed and never drawn. `beam_search` throws on NaN logits, which used to reach `std::sort` with an invalid comparison.
- **LoRA under autocast:** an adapted layer returned fp32, so attention after adapted `W_q`/`W_v` ran Q, K and V in fp32. Its output is now rounded to the autocast dtype like an unadapted layer's. The adapter is scaled at rank width, not output width. `merge_lora` on a half-precision weight (after `model.to(device, Float16)`) threw on the dtype; the merge is now formed in fp32 and rounded once.
- **Tokenizer:** a `post_processor` naming a token missing from the vocabulary put id -1 at the start of every encoding; it now throws when the file is read, and reads the template's `special_tokens` ids when given. Finding special tokens searched the rest of the text again after every match (quadratic in the number of matches); each token's search now moves forward once. Repeated words are merged once per `encode` call (a bounded word cache).
- The vectorized CPU `exp` converted NaN to an integer (undefined behaviour; on x86 the result happened to be NaN anyway). Found by UBSan.
- **Masks past 2^31 elements:** `sliding_window_mask`, `prefix_causal_mask`, `bool_mask`, `alibi_bias`, `create_padding_mask` and `document_causal_mask` computed positions in 32-bit `int` on the host (overflowing, for example, at batch 8, 32 heads and 4096 tokens: undefined behaviour and out-of-bounds writes). They are now built from device ops with 64-bit sizes (`arange`, comparisons, `where`), stay on the GPU, and are differentiable to any order; the mask-specific CUDA and Metal kernels and backward nodes are gone. Values are unchanged (masked scores -1e9).
- **Schedules that never ended or divided by zero:** `CosineAnnealingWarmRestarts` with `T0` or `T_mult` 0 looped forever; `StepLR` with `step_size` 0 divided by zero (undefined); `PolynomialLR` with `total` 0 gave NaN; `CyclicLR` with zero-length phases divided by zero; `OneCycleLR` accepted `total` 0. They throw now, as does `SequentialLR` with decreasing milestones.
- `init::eye_` read past a 1-D tensor's shape; it throws for anything but 2-D.
- CI: the CUDA job installs its tools from the Azure Ubuntu mirror, with retries; archive.ubuntu.com was unreachable from the runners for hours.
- **Positions as floats:** `nonzero`, `masked_select`, `unique`, `searchsorted`, `bincount`, `randperm` and `multinomial` throw past 2^24, where float32 positions and counts round, instead of returning rounded positions. `unique` treats NaN as one value, the largest (its sort used an invalid comparison); `bincount` rejects NaN and values past 2^24 (the cast was undefined).

## [0.9.0] - 2026-11-25

The research release: higher-order autograd, the op, layer, optimizer, linear-algebra, FFT and distribution libraries of a research framework, and a threaded CPU backend. On a Kaggle T4, training steps in fp16 are 21 to 24% faster than in v0.8.0 from 3.9M parameters up, with 20% less memory; fp32 steps and the tiny model are within 2%. On a Kaggle T4 x2, `test_research` (985 checks, including about 240 ops, 13 optimizers and several whole modules on CUDA against the CPU), `test_engine` (269, including the two-GPU test) and `test_models` (22) pass.

### Added
- **Higher-order gradients.** `autograd::grad` returns gradients instead of accumulating them; `create_graph=true` records the gradient computation so it can be differentiated again, to any order. The existing ops support it too: matmul, linear, softmax, the norms, RoPE, attention, the losses. (`checkpoint`, `linalg::eigvals` and the third derivative of `digamma` do not, and say so.) `autograd::jacobian`, `hessian`, `hvp`, `vjp`, `jvp`, `backward` (several outputs, weighted), `checkpoint` (recompute instead of store, with replayed dropout) and `custom_function`.
- **Autograd tools.** `Tensor::register_hook`, `retain_grad`, `detach`, `clone`, `item`, `to_vector`, `backward(gradient)`; `EnableGradGuard`.
- **Defining ops.** `make_op(name, out, inputs, saved, vjp)` builds a differentiable op from a value and a vector-Jacobian product written with other ops, with second derivatives for free. New kernels are written once as functors (`src/kernels`) and compiled for the CPU and the GPU.
- **About 300 ops:** elementwise functions and activations; comparisons, `where`, `clamp`; two-way broadcasting; views (`expand`, `permute`, `select`, `slice_step`, `diagonal`, ...), `cat`, `stack`, `split`, `pad` (constant, reflect, replicate, circular), `flip`, `roll`, `repeat`; reductions over any dimensions (`sum`, `mean`, `var`, `std_dev`, `amax`, `amin`, `prod`, `logsumexp`, `norm`), `cumsum`, `cumprod`, `cummax`, `logcumsumexp`; `gather`, `scatter`, `scatter_add`, `scatter_reduce`, `index_select`, `index_add`, `index_copy`, `masked_select`, `take`; `sort`, `topk`, `median`, `quantile`, `unique`, `searchsorted`, `bincount`, `histc`; `einsum`, `tensordot`, `kron`, `cdist`, `cross`, `outer`; softmax and log-softmax over any dimension.
- **Convolutions** in 1 to 3 dimensions with stride, padding, dilation and groups, transposed convolutions, `unfold`/`fold`, max, average, Lp and adaptive pooling, unpooling, `interpolate` (nearest, linear, cubic, area), `pixel_shuffle`, `grid_sample`, `affine_grid`.
- **Losses:** cross entropy (class weights, ignored index, label smoothing, soft targets), NLL, BCE with and without logits, KL, Huber, smooth L1, Poisson and Gaussian NLL, hinge, margin, ranking, cosine, triplet, multi-margin, focal, CTC.
- **Layers:** `Sequential`, `ModuleList`, `Conv1d/2d/3d`, `ConvTranspose1d/2d/3d`, `BatchNorm`, `GroupNorm`, `InstanceNorm`, `LocalResponseNorm`, dropout variants and `DropPath`, pooling, `Upsample`, `RNN`, `LSTM`, `GRU` (multi-layer, bidirectional) and their cells, `CrossAttention`, `Transformer` encoder-decoder, `Bilinear`, `EmbeddingBag`, `SpectralNorm`, `weight_norm`, activation layers; `init::` (Xavier, Kaiming, truncated normal, ...).
- **Optimizers** (`optim::`): SGD with Nesterov momentum, Adam, AdamW, AMSGrad, NAdam, RAdam, Adamax, Adagrad, Adadelta, RMSprop, Rprop, LBFGS, Lion, Muon, Adafactor, with per-parameter weight decay and learning rate, and checkpointable state. Schedules: step, multi-step, exponential, linear, polynomial, cosine with restarts, one-cycle, cyclic, sequential, lambda, plateau. `optim::EMA`, `optim::SWA`, `clip_grad_value_`.
- **`linalg::`**: cholesky, qr, lu, svd, eigh, eigvals, solve, solve_triangular, inv, pinv, det, slogdet, lstsq, matrix_exp, matrix_power, norms, rank, condition number; differentiable, in double precision on the host.
- **`fft::`**: fft, ifft, rfft, irfft (any length, any dimension), 2-D and n-D, stft, istft, convolution, windows; differentiable, on the host.
- **`distributions::`**: 20 distributions with log_prob, sampling, reparameterized sampling where one exists, entropy and moments; KL divergences.
- **Random numbers** from a counter-based generator (Philox): `rand`, `normal`, `randint`, `randperm`, `bernoulli`, `multinomial`, `dropout`, `gumbel_softmax` give the same values on every device and thread count for a seed.
- `test_research`: gradients, and for nearly all of them second derivatives, of about 220 ops against finite differences; CUDA against the CPU; values against definitions. `examples/research_tour.cpp`.
- **Operators and indexing.** `+ - * /` and their assignment forms (which rebind); `Tensor::index` with integers, `Slice`, `Ellipsis`, `NewAxis`, index tensors and `Mask`, following PyTorch; `index_put`; `std::cout << tensor`.
- **Text generation.** `KVCache`, `forward_cached` on `GPT` and `ModernTransformer`, `generate` (temperature, top-k, top-p, min-p, repetition penalty, end tokens, streaming), `beam_search`.
- **Pretrained models.** `load_llama` (Llama, Mistral, Qwen2; sharded checkpoints, grouped queries, linear and Llama 3 RoPE scaling), `save_llama`, `load_gpt2`; `ModernTransformerConfig` with optional biases, head width and untied output; `Linear` without a bias; `SkipInitGuard`.
- **Tokenizers.** Byte-level BPE, trained (`Tokenizer::train`) or read from `tokenizer.json`; sentencepiece-style BPE read from `tokenizer.json`.
- **LoRA** (`add_lora`, `merge_lora`, `save_lora`, `load_lora`) and **`MixtureOfExperts`** with a load-balancing loss.
- **Data.** `Dataset`, `DataLoader::prefetch`, `TokenLoader`, `Prefetcher`; token files are memory-mapped.
- `json::parse`, `MappedFile`, `io::SafeTensorsFile`, `Module::for_each_module`, `fused_attention`. `examples/generate.cpp`, `bench/bench_ops.cpp`, `test_models`.
- `-DDUMMYGRAD_USE_BLAS=OFF`, `set_num_threads`, `DUMMYGRAD_NUM_THREADS`.

### Faster
- **fp16 on the GPU: 6 to 16% faster, with 17 to 18% less memory.** Under autocast, the outputs of the linears inside attention and feed-forward blocks, relu/gelu/silu, products of equal shapes, RoPE, GQA repetition and attention stay in half precision instead of going back to fp32 between matrix products (`Linear::forward_autocast`, `native_half`). Both gradients of a product come from one kernel. T4, against the code before it in the same session: small 14.0 to 11.7 ms, medium 47.8 to 41.2, large 315 to 294, tiny unchanged; a second session agrees.
- **CPU: 2.4 to 3.3 times faster training steps** than v0.8.0 on 4-thread CI machines (OpenBLAS, both versions in one job): tiny 51.0 to 18.9 ms and small 1086 to 460 ms on one, 39.5 to 12.0 and 791 to 306 on another. Kernels run on a thread pool and vectorize (including `exp`, `log` and `tanh`), a shared weight's matmul is one GEMM over the whole batch, Linear adds its bias in place, the tied LM head multiplies by the transpose without copying, and backward runs on the calling thread.
- Without a BLAS, a packed, vectorized, threaded matrix multiply replaces the triple loop.
- **On the GPU instead of the host:** sorting (`sort`, `argsort`, `topk`, `median`, `quantile`) by radix sort, `index_add`, `scatter` and long `scatter_add` by sorting their targets (deterministic), `fft` through cuFFT.
- **Cached generation:** 1.2 ms per token against 4.5 without a cache (batch 1), 2.1 against 65 (batch 16); T4, 23M parameters, half way through 64 new tokens after a 64-token prompt.
- **Convolutions keep no columns** (memory and time not yet compared with before). The unfolded input, kernel-size times the input, was made for the whole batch and kept for backward; it is now made a few samples at a time, and again in backward. 1x1 convolutions use the input itself.
- **GPU memory is split and joined**, so memory freed at one size serves others; a training step's repeated sizes are still served at once. Copies to the GPU up to 32 MB go through page-locked memory and do not wait for queued work.
- **GPU, fp32 (alternating with v0.8.0: small and large 2% faster, medium equal):** broadcast, strided-copy and RoPE kernels index with 32-bit division, or none for equal shapes; an activation several matmuls read is converted to fp16 once and saved once.

### Changed
- **`mean`, `var` and `std_dev` take a real dimension.** `mean(x, 0)` of a 3-D tensor reduced the second-to-last dimension, and 1 the last; they now reduce dimensions 0 and 1. 2-D results are unchanged.
- Running backward through a graph that an earlier backward freed throws; it silently lost the gradients of the shared part. Pass `retain_graph=true` the first time.
- Ops built with `make_op` throw when a tensor saved for backward was modified in place.
- 1-D operands and partially broadcast batch dimensions work in `matmul` on every device.
- Running out of GPU memory returns cached blocks and retries before throwing.
- `load_safetensors` converts F64, integer and boolean tensors to Float32 instead of refusing them, and refuses malformed headers.
- `TokenDataset::tokens()` returns a copy; `SelfAttention`, `MultiHeadAttention` and `scaled_dot_product_attention` share `fused_attention`.
- `cuda::attention_forward` and `attention_backward` take an `AttentionShape`. Masked, cross- and cached attention are one op on the GPU and keep no score matrices for backward. That is not faster: a padded [8, 8, 256, 64] call with its backward takes 2.5 ms against 2.3 as separate ops in fp32 and 2.0 against 2.0 in fp16, with more scratch memory during the call.

### Fixed
- Tensors in static storage crashed the program on exit (the allocator was destroyed first).

## [0.8.0] - 2026-10-28

The audit release: every finding of a full-codebase audit fixed, plus the benchmark tooling. On a Kaggle T4, same session, median ms per step:

| config | v0.7.0 fp32 | v0.8.0 fp32 | v0.7.0 fp16 | v0.8.0 fp16 |
|---|---|---|---|---|
| tiny (0.4M params) | 1.72 | 1.54 | 1.70 | 1.56 |
| small (3.9M) | 25.4 | 22.1 | 16.0 | 15.4 |
| medium (23.1M) | 121.0 | 100.4 | 56.9 | 53.9 |
| large (100.2M) | 967 | 820 | 359 | 324 |

267 tests pass on the T4 x2, including the two-GPU test.

Groundwork for keeping activations in fp16 under autocast: half-precision tensors now work with every op. Speed is unchanged; the fp16 kernels and the switch come next.

### Fixed (2026-10-28 audit)
- **Graphs leaked when backward never ran.** Tanh, sigmoid, softmax and attention kept their own output, which points back at their backward node: a reference cycle that kept the whole graph and its activations alive after an evaluation without `NoGradGuard`, a skipped step, an exception or `retain_graph=true`. They now keep `saved_output(out)`, the same memory without the back-pointer.
- **Embedding backward wrote out of bounds on CUDA** for an out-of-range or negative token id (forward only made its row NaN), corrupting whatever sat next to the gradient. Ids are checked on the host and throw `std::out_of_range`.
- **Multi-GPU gradients were wrong.** `all_reduce_gradients_p2p` dropped every other GPU's gradients when the GPUs lacked peer access, raced between ranks, and indexed empty arrays with one GPU; both reductions went through the host and summed instead of averaging. Replaced by `all_reduce_gradients` (GPU to GPU, fixed order, averaged); `MultiGPURunner` rethrows exceptions from its threads instead of terminating.
- **CUDA causal, sliding-window and prefix masks assumed square scores**: with different query and key counts they masked the wrong elements and wrote past the output.
- **`max_pool2d` routed gradients to the wrong element** on inputs over 2^24 elements (flat indices stored as floats). It now stores window offsets, and runs on the GPU.
- **Out-of-bounds reads rejected up front:** RoPE positions past the tables (sequences longer than `max_seq_len`), tables of the wrong width, `n_kv_heads` that does not divide `n_heads`, 1-D or mismatched-batch CUDA matmul operands, a `bool_mask` mask of another shape.
- Non-causal `alibi_bias` gave future keys a growing positive bias; it penalizes `|i - j|`.
- `Module::to(device)` converted fp16 and int8 tensors to fp32; it now keeps each tensor's dtype. `randn`/`xavier`/`kaiming` ignored their dtype.
- Copying a module shared its parameters with the original (moving the copy to another device moved parts of the original). Modules are now move-only.
- `load_safetensors` loaded unsupported dtypes (I32, I64, F64, ...) as Float32 garbage; it throws. Header and shape sizes are checked for overflow; the legacy `.bin` loader detects truncation.
- `clip_grad_norm_` counted a parameter listed twice twice. `Tensor::to` ignored CUDA copy errors; `show()` read GPU memory from the host.
- Attention past 2048 tokens with head dims other than 16/32/64/128 used untiled kernels with atomics (slow, not reproducible). Head dims up to 128 now run the tiled kernels zero-padded; larger ones take the GEMM path.
- The Metal backend leaked every MPS buffer (no release without ARC) and bound nil buffers for views with an offset.
- TPU (experimental): every op recompiled its XLA program per call, the gradient all-reduce reused the first shape's program, host and TPU copies went out of sync, and `MultiTPURunner` never synchronized gradients.

### Added (2026-10-28 audit)
- **`matmul_nt(a, b)`** = a @ b^T for a 2-D `b`: on CUDA one transposed GEMM, with b's gradient in b's own layout. GPT and ModernTransformer use it for the tied LM head, which densified the [vocab, d] embedding every forward and its gradient every backward.
- **GPU kernels for ops that round-tripped through the host on CUDA:** sum, mean, var, std_dev, mse, l1_loss, cross_entropy, bool_mask, concat, im2col (so conv1d/conv2d), max_pool2d; broadcast and scale_n_shift are now broadcast add/mul compositions.
- **`set_allow_tf32(bool)`**: Float32 matmuls use TF32 tensor cores only when enabled; it is off by default, as in PyTorch (they used TF32 silently on Ampere and newer). `dg_bench` enables it to match `bench_torch.py`.
- **Per-parameter weight decay:** `opt.set_weight_decay(params, wd)` on Adam and SGD, and `no_weight_decay_params(model)` (biases, norm gains and shifts). `train_lm` uses it.
- `MultiGPURunner::for_each_replica` for per-GPU work such as optimizer steps; `DeviceMesh` initializes once.
- Tests: graphs freed without backward, bad embedding ids, two-GPU averaging (Kaggle T4 x2) and a CPU reduction, non-square masks, max-pool past 2^24 elements, rejected shapes, dtype preservation, weight-decay overrides, attention head dims 48 and 160, `matmul_nt`.

### Changed (2026-10-28 audit)
- Branch merges in backward accumulate into an unshared gradient instead of a fresh copy (bit-identical results).
- `clip_grad_norm_` and `GradScaler::unscale` run one launch over all parameters and scale in place.
- Backward nodes no longer keep whole inputs just for their shapes (RoPE, slice, max-pool, im2col), and activation backward passes skip zero-fills they overwrite.
- Embedding ids given on the host are kept for backward (no device-to-host copy); GPT and MARS positions are one `[T]` row broadcast over the batch.

### Removed (2026-10-28 audit)
- `ArenaScope` / `CUDAScratchpadArena` (memory reused while tensors still pointed into it), `CUDAGraph` (could not capture the stream every kernel runs on), `dummy_ptr`, the unused CUDA bias-epilogue kernels, and the never-called Metal matmul, attention and layernorm. `all_reduce_gradients_p2p` (see Fixed).

### Added
- **`cast(x, dtype)`**: differentiable conversion between Float32, Float16 and BFloat16 (nearest-even rounding); the gradient is converted back to the input's dtype.
- **Every op accepts fp16 and bf16 inputs.** An op without a native half-precision kernel converts such an input to fp32 first (differentiably) and returns fp32, so an unsupported dtype costs a conversion, never precision or an error. Before, passing an fp16 tensor to almost any op threw.
- CUDA `matmul` and `linear` take Float32, Float16 or BFloat16 inputs: an input already in the GEMM's compute dtype is used as is, others are converted. Each input's gradient comes back in its own dtype.
- Tests: `cast` rounding and gradients (CPU and CUDA, no host copies on CUDA); 18 ops given fp16 inputs produce bit-identical outputs to fp32 inputs, with the fp32 gradient rounded once to fp16.

- **`bench/compare.py`: one table for the whole comparison.** It runs dummygrad, optionally a baseline build of dummygrad, PyTorch eager and `torch.compile`d PyTorch back to back, and prints median step times with their spread, speed ratios, peak GPU memory, and torch.compile's one-off compile time. The notebook's benchmark cells are now one `compare.py` call per precision.
- **Same-session baselines in the notebook.** Set `BASELINE` (e.g. `v0.7.0`) and the notebook also builds that version's benchmark, from the current `bench.cpp`, and passes it to `compare.py`, so a before/after comparison is free of session-to-session noise.
- **A `large` benchmark configuration** (100M parameters: d=768, 12 layers, GQA 12/4 heads, vocabulary 32000, batch 8 x 512 tokens), where both frameworks are bound by the GPU.
- **GPU memory statistics:** `cuda_memory_stats()` reports bytes in use, peak in use (`reset_peak_memory_stats()` restarts it) and reserved by the caching allocator, matching `torch.cuda.memory_allocated` / `max_memory_allocated` / `memory_reserved`. `dg_bench` reports the peak per configuration.
- `bench_torch.py --compile[=mode]` and `--json`; `dg_bench --json`.

### Changed
- **Benchmarks report medians over a fixed time budget.** `dg_bench` and `bench_torch.py` run 10 warmup steps, then at least 50 timed steps covering at least 2 seconds (`--seconds` changes it), and report the median step with its 10th-90th percentile spread. They used to average 10 steps after 3 warmups, about 20 ms of measurement for the tiny model, which on shared cloud CPUs moved by tens of percent from run to run. `--profile` now averages 10 steps instead of 3. PyTorch now runs with its fastest settings, fused AdamW and `F.rms_norm` (the hand-written RMSNorm ran several kernels), so the comparison is against PyTorch at its best.
- `Tensor::to(dtype)` on a CUDA tensor converts on the GPU. It used to copy to the host, convert there and copy back.
- CUDA `fill` and `add_inplace` (gradient accumulation) work on fp16 and bf16, summing in fp32 and rounding once.
- `SliceBackward` copies by element size, so it works in any dtype, and on CUDA builds the gradient on the device with one strided copy. It used to round-trip every GPU gradient through the host.
- Anomaly detection also checks fp16 and bf16 gradients.

## [0.7.0] - 2026-10-27

Fused Linear and single-threaded GPU backward. On a T4 (Kaggle), fp16:

| config | v0.6.1 | v0.7.0 | PyTorch 2.11 fp16 |
|---|---|---|---|
| tiny (0.4M params) | 4.0 ms | 1.7 ms | 10.8 ms |
| small (3.9M) | 18.8 ms | 14.4 ms | 21.9 ms |
| medium (23.1M) | 55.5 ms | 50.5 ms | 50.7 ms |

The v0.6.1 column is from an earlier session; Kaggle sessions differ by a few percent (PyTorch measured 52.0 ms then). The medium profile shows where it came from: the forward op total went from 21.6 to 18.2 ms and the backward from 30.2 to 27.5 ms.

### Added
- **Fused Linear on CUDA.** `linear(x, w, b)` adds the bias inside the GEMM (cuBLASLt epilogue) instead of with a separate kernel that reads and writes the whole output again, and one `LinearBackward` node returns dx, dw and db. `Linear` uses it, so every Linear in a model gets it. On other devices `linear` is `matmul` followed by `add`. If cuBLASLt cannot fuse a case (no algorithm for the shape, or an unaligned offset view), the bias is added by a separate kernel; `cuda::linear_unfused_count()` counts those calls.
- **Backward runs on the calling thread for GPU losses.** On a GPU every kernel goes to one stream, so the engine's worker pool only added thread hand-offs. Backward now runs on the thread that called it, newest node first, whenever the loss is on a GPU. On a T4 (fp16) that made the tiny step 2.1x faster (3.6 → 1.7 ms) and small 20% faster (17.9 → 14.4 ms); medium, which is GPU-bound, is unchanged. CPU graphs keep the worker pool. `set_backward_execution(BackwardExecution::ThreadPool / CallingThread / Auto)` overrides the choice; gradients are bit-identical in every mode. `dg_bench --worker-threads` measures the pool.
- **Forward profiling.** `set_profiling(true)` now times forward ops as well as backward nodes. Forward entries are named after the op (`matmul`, `rms_norm`, `add`, `attention`, `autocast_cast` for fp16/bf16 conversions) and count self time: an op that calls other ops counts only its own work. Ops a backward node runs internally stay part of that node's time. `dg_bench --profile` prints a forward table next to the backward one, each with its total.
- `DG_PROFILE_OP("name")` gives your own ops a forward entry (`examples/custom_op.cpp` shows it).
- `ProfileEntry::phase` and `profile_report(ProfilePhase)` select one phase.
- Tests: forward and backward entries land in their own phases, nested ops record self time, and ops inside a backward node get no forward entry. Fused linear against matmul + add (fp32 and fp16): outputs agree, dx/dw/db are bit-identical, a frozen bias gets no gradient, and no call fell back. Calling-thread backward matches the worker pool bit for bit (CPU and CUDA) and propagates exceptions.

### Changed
- Profiling lives in `core/profiler.h` / `profiler.cpp` (still included by `autograd.h`). `profile_report()` with no argument returns both phases. Before, it returned backward entries only.

## [0.6.1] - 2026-10-27

Faster fp16 backward for matmuls. On a T4 (Kaggle), the fp16 medium step goes from 57.2 to 53.8 ms (PyTorch 2.11 fp16: 51.8 ms), and `MatmulBackward` from 16.7 to 13.9 ms. small goes from 22.0 to 21.3 ms.

### Changed
- **CUDA matmul backward reuses the forward's operands.** The backward node keeps the forward GEMM's inputs (contiguous, already rounded to fp16/bf16 under autocast), so backward no longer re-casts or re-densifies A and B; only dC is rounded, once for both products. Under fp16 autocast a saved activation is a half-size copy, and its fp32 original can be freed as soon as nothing else holds it. In fp32, a transposed operand (the tied LM head) is kept as the dense copy the forward already made, instead of being copied again in backward.
- **Frozen matmul operands skip their gradient.** When only one input of a CUDA matmul requires grad (a fixed input, a frozen weight in LoRA-style fine-tuning), backward runs only that input's GEMM and keeps only the operand it needs. Previously both gradients were computed and the unused one discarded.
- `cuda::matmul` can return its GEMM operands (`saved_a` / `saved_b`), and `cuda::matmul_backward` takes the input shapes plus optional gradient outputs, so either GEMM can be skipped. CUDA matmuls record a dedicated backward node; it still reports as `MatmulBackward` in profiles.
- Backward through a CUDA matmul whose saved operands were already released now throws (pass `retain_graph=true` to run backward twice) instead of silently producing no gradients.

### Added
- Tests: fp16/bf16 matmul parity for a transposed weight; a frozen operand yields only the other gradient, bit-identical to the fully trainable product (fp32 and fp16).

## [0.6.0] - 2026-10-27

Mixed-precision training: matmuls and attention on fp16/bf16 tensor cores. On a T4 (Kaggle), fp16 cuts the medium ModernTransformer step (23M parameters) from 107.6 to 57.2 ms; `MatmulBackward` goes from 48.3 to 16.7 ms and attention backward from 6.9 to 4.5 ms.

| config | fp32 | fp16 | PyTorch 2.11 fp16 |
|---|---|---|---|
| tiny (0.4M params) | 4.1 ms | 4.7 ms | 12.4 ms |
| small (3.9M) | 28.2 ms | 22.0 ms | 23.8 ms |
| medium (23.1M) | 107.6 ms | 57.2 ms | 51.4 ms |

fp16 does not pay off at tiny sizes, where converting operands and the scaler's extra pass cost more than tensor cores save. PyTorch's autocast also runs elementwise and normalization ops in fp16, which accounts for most of its lead at 23M.

### Added
- **`AutocastGuard`** (`core/autocast.h`): while one is alive, CUDA matmuls round their fp32 inputs to fp16 or bf16 and run on tensor cores, accumulating and writing fp32. Everything else stays fp32: parameters, gradients, optimizer state, and the normalization and elementwise kernels. Each op's backward uses the precision its forward ran with, so `backward()` can run outside the guard. Thread-local, like `NoGradGuard`.
- **Attention under autocast** (cuBLAS path, sequences up to 2048 tokens): Q, K, V and dO are rounded once per call, and the softmax probabilities P and score gradients dS are written in half precision for the GEMMs that read them. Scores, the softmax, lse and every GEMM output stay fp32, and the chunk size accounts for the extra half-precision buffers. The tiled kernels for longer sequences stay fp32.
- **`GradScaler`** (`nn/grad_scaler.h`): dynamic loss scaling for fp16, with PyTorch's semantics (`scale`, `unscale`, `step`, `update`). Gradients are unscaled and checked for inf/NaN on the GPU in one pass with a single host sync. Its state round-trips through `TrainingState` checkpoints (`save_to` / `load_from`).
- `dg_bench --fp16` / `--bf16` and `bench_torch.py --fp16` / `--bf16`; the notebook runs the fp16 comparison.
- The notebook runs on Kaggle as well as Colab (working directory picked per platform, nvcc located when it is not on PATH); the README has an Open in Kaggle badge.
- Tests: fp16 rounding edge cases and an exact round trip of all 65536 fp16 values; fp16 (and bf16 on Ampere+) matmul forward and gradients against fp32 for plain, batched, shared-weight and broadcast products; attention output, lse and gradients under autocast against fp32, causal and not, and the tiled kernels unchanged by autocast; GradScaler skip, backoff, growth and checkpointing; the tiny transformer trains under fp16 autocast.

### Changed
- The cuBLAS GEMM call is one shared helper (`gemm_strided_batched` in `cuda_common.h`) for matmul and attention, in fp32 or half precision.
- **`cuda::matmul` takes and returns Float32 only**, with the GEMM precision as a separate `compute` argument. The old fp16/bf16 paths stored their outputs and gradients in half precision, which no other CUDA kernel could read. `matmul_backward` no longer zero-fills its outputs before GEMMs that overwrite them.
- **Typed data access is checked:** `data_ptr<float>()` (and `float16`, `bfloat16`, `int8_t`) throws if the tensor's dtype differs, instead of reinterpreting the bytes. CUDA kernels take `float*`, so passing an fp16 tensor to any of them used to compute garbage silently. `data_ptr<void>()` and other raw types are unchecked.

### Fixed
- **fp32 to fp16 conversion on the CPU rounds to nearest even.** It used to truncate, biasing every value toward zero, and turned finite values beyond 65504 into NaN instead of infinity.

## [0.5.1] - 2026-10-25

Backward-pass tuning. On a T4, the medium ModernTransformer step (23M parameters) went from 112.6 to 103.6 ms and is now 4% faster than eager PyTorch (107.7 ms); attention backward went from 17 to 6.6 ms and AccumulateGrad from about 4 to 1.1 ms per step.

### Changed
- **Attention runs on cuBLAS for sequences up to 2048 tokens** (`cuda_attention.cu`). The [seq, seq] score matrices are materialized a chunk of heads at a time (at most 256 MB of scratch) and every product is a strided-batched GEMM: forward is S = QK^T, softmax, PV, and backward recomputes S and dO V^T and runs dV = P^T dO, dK = dS^T Q, dQ = dS K. The tiled kernels ran attention backward at about 8% of T4 fp32 peak; at these lengths cuBLAS is several times faster. Longer sequences keep the tiled kernels, whose memory is linear in the sequence length. `cuda::set_attention_gemm_max_seq` moves the cutoff (0 forces the tiled kernels). Any head dimension now gets the fast, deterministic path at these lengths, not just 16/32/64/128.
- **LayerNorm backward on CUDA is deterministic.** gamma/beta gradients were accumulated with one atomic per element per row; they are now fixed-order partial sums like the other kernels, so GPT-style models are bitwise reproducible on the GPU too. LayerNorm moved to `cuda_core_ops.cu` and was rewritten like RMSNorm.
- **LayerNorm saves less for backward.** The CUDA forward allocated an `x - mean` buffer the size of the input that it never filled or read, and kept it alive until backward; backward now recomputes x̂ from x and the per-row mean and inverse std on every device. The redundant zero-fills of the output gradients are gone too.
- **AccumulateGrad adopts a parameter's first gradient instead of copying it** when nothing else references the gradient buffer, saving one device copy per parameter per step. The engine now hands gradients to the next node by move so that the consumer holds the only reference.

### Fixed
- **LayerNorm on CUDA no longer replaces its parameters.** With gamma/beta on another device, the CUDA forward reassigned them to new GPU tensors, so an optimizer holding the originals stopped updating the layer. A device mismatch now raises an error, like RMSNorm.

### Added
- Tests: GPT and ModernTransformer gradients are bitwise identical across repeated runs on CUDA; the attention parity tests also run on the tiled and untiled kernels; adopted gradients never alias between parameters.

## [0.5.0] - 2026-10-24

The speed release. A training step no longer moves data between GPU and CPU, attention runs on tiled kernels, and the new kernels reduce in a fixed order (no atomics), so ModernTransformer training is reproducible on the GPU. On a T4, a ModernTransformer training step is 2.6x faster than eager PyTorch at 0.4M parameters, 15% faster at 3.9M, and within 4% at 23M (it was 11x slower at the start of this release).

| config | 0.4.0 | 0.5.0 | PyTorch 2.11 (eager) |
|---|---|---|---|
| tiny (0.4M params) | 24.1 ms | 3.5 ms | 9.2 ms |
| small (3.9M) | 318.9 ms | 23.6 ms | 27.1 ms |
| medium (23.1M) | 1190.2 ms | 112.6 ms | 108.6 ms |

### Fixed
- Library code no longer prints to stdout when saving or loading SafeTensors files.

### Added
- **Benchmark** (`bench/bench.cpp`, target `dg_bench`): full ModernTransformer training steps at three sizes, timed as forward / backward / optimizer, with host-device traffic per step. `bench/bench_torch.py` runs the same architecture in PyTorch; the Colab notebook runs both.
- `transfer_stats()` / `reset_transfer_stats()`: counts host-device copies made through `Tensor::to`, which exposes ops that fall back to the CPU.
- CI compiles the CUDA backend (in NVIDIA's CUDA container) on every change, and smoke-runs the benchmark on CPU.
- **GPU kernels for the ops that fell back to the CPU** (`cuda_core_ops.cu`): broadcast add/sub/mul/div forward and backward, scalar ops, RMSNorm, fused cross entropy, embedding lookup, GQA head repetition, and the gradient-norm reduction. A training step no longer copies activations or gradients between GPU and CPU. All reductions are deterministic (fixed-order partial sums, no atomics), so GPU results are reproducible too.

- **Tiled attention kernels** (`cuda_attention.cu`): FlashAttention-style forward (K/V tiles in shared memory, online softmax, saved log-sum-exp) and a FlashAttention-2 backward split into a dK/dV pass and a dQ pass, for head dims 16, 32, 64 and 128. Each row is owned by a group of head_dim / 16 threads holding register slices combined with warp shuffles, which keeps shared memory small and occupancy high. The previous kernel recomputed every dot product in every thread and accumulated dK/dV with one atomic per element per query-key pair; the new backward has no atomics and is deterministic. Other head dims keep the untiled kernels.
- **Backward profiler:** `set_profiling(true)` times every backward node (serialized and synchronized for exact numbers) and `profile_report()` lists time and calls per op; `dg_bench --profile` prints the most expensive backward ops.
- Matmul with a shared weight (e.g. every `Linear` on `[B, T, D]` input) runs as one GEMM over `[B*T, D]` in forward and backward instead of one GEMM per batch element.

### Changed
- **Broadcasting follows NumPy rules** (shapes aligned from the right; each dimension 1 or equal). The previous rule mapped a smaller batch onto contiguous groups of a larger one, which applied `[1, H, S, S]` operands such as ALiBi biases to the wrong heads whenever the batch size was above 1. Incompatible shapes now raise an error instead of reading out of bounds.
- The four broadcast ops and six scalar ops are each one implementation (`broadcast_binary`, `scalar_op`) instead of separate copies; `add`, `mul`, `cast_n_*`, `*_scalar`, `neg` are thin wrappers.
- `Embedding` looks up rows directly instead of multiplying a one-hot matrix by the table.
- `fused_cross_entropy` saves per-row log-sum-exp instead of the full probability matrix and recomputes the softmax in backward; on the GPU the loss stays on the device.
- `RMSNorm` runs natively on each device instead of building a CPU copy of the layer on every call.
- `Node::name()` gives backward functions readable names in error messages (e.g. `ScalarOpBackward(rdiv)`).

## [0.4.0] - 2026-10-24

The workflow release: everything around the model that day-to-day research needs. Write and verify custom ops, build models from modules, train with resumable checkpoints, data loaders and metric logs, and get bitwise-reproducible gradients.

### Added
- **`dummygrad::gradcheck`** (`testing.h`, included by `dummy_core.h`): checks the gradients of any function of tensors — a custom op, a layer, a whole block — against finite differences and reports the first mismatch. `test_engine` now runs its CPU gradient checks through it.
- **`NoGradGuard`** / `set_grad_enabled`: no autograd graph is recorded inside the scope, for evaluation and inference. Outputs don't require grad and hold no references to their inputs. Thread-local, like PyTorch's `no_grad`.
- **`DetectAnomalyGuard`** / `set_detect_anomaly`: backward throws at the first NaN/Inf gradient and names the backward function that produced it.
- **`examples/custom_op.cpp`** and a README guide to writing your own ops: forward, backward `Node`, graph edges, and verification with `gradcheck`. Built and run by CTest.
- `needs_grad(t)`: whether an op should record a graph edge for `t` (false inside `NoGradGuard`).
- **`Module` base class** (`nn/module.h`): a module declares its parameters, buffers and children in `visit()`, and gets `parameters()`, `named_parameters()`, `state_dict()`, `to()`, `train()`/`eval()`, `requires_grad_()`, `zero_grad()`, `num_parameters()`, `save_safetensors()` and `load_safetensors()`. Every built-in layer and model is now a `Module`; their hand-written copies of these methods (about 380 lines) are gone. Checkpoint tensor names are unchanged.

- **Resumable checkpoints** (`training.h`): `save_checkpoint` / `load_checkpoint` store the model, optimizer state, step and arbitrary scalars in one SafeTensors file, written atomically. Resuming reproduces an uninterrupted run exactly.
- **Deterministic gradients:** gradients that meet at a node are summed in a fixed order (node creation order) instead of thread arrival order, so identical runs give bitwise-identical gradients on CPU. The summing also moved out of the engine's global lock.
- **Data loading** (`data.h`): `DataLoader` for in-memory tensors with deterministic per-epoch shuffling, and `TokenDataset` for language-model token streams (raw uint16/int32 id files, byte-level text, random and sequential windows, train/validation split).
- **`MetricsLogger`:** long-format CSV metric logging with optional console echo and append-on-resume.
- **`SGD` optimizer class** with momentum and weight decay; `Adam` and `SGD` expose `state_dict` / `load_state_dict`. `AdamW` is an alias of `Adam`.
- **`examples/train_lm.cpp`:** a complete training-run template (character-level LM with validation, schedule, clipping, logging, checkpoints, `--resume`, sampling), run by CTest.

### Fixed
- **`SGD` on CUDA never updated parameters:** it copied the parameter to the CPU without its gradient, so the update was skipped. The free function is replaced by the `SGD` class, which works on every device.
- `clip_grad_norm_` accumulated the squared norm in single precision, losing accuracy on large models; it now uses double precision and works on any device. Its unused `norm_type` parameter is removed.
- **`GPT` was not causal.** `TransformerBlock` passed `causal` into `MultiHeadAttention`'s `n_kv_heads` parameter, so every GPT layer attended to future tokens and used a single shared K/V head. GPT is now causal with full multi-head attention; GPT checkpoints from earlier versions have the wrong `W_k`/`W_v` shapes and will not load (and were trained on a model that could see the future).
- `MARS::rollout` built a full autograd graph at every step and cleared `requires_grad` on the caller's seed tensor; it now runs under `NoGradGuard` and leaves its input untouched.

### Changed
- **Optimizer state is stored as tensors on each parameter's device** instead of CPU vectors plus hand-managed CUDA buffers. State is tied to the parameter's identity, so a new tensor that reuses a freed parameter's address no longer inherits stale moments, and state follows parameters across `to()`. `Adam`'s fields are now `beta1`, `beta2`, `eps` (previously `b1`, `b2`, `E`).
- **Loading checkpoints is strict by default.** Missing, unexpected and wrong-shape tensors raise an error listing them, instead of being silently skipped (a renamed layer previously meant training from random initialization unnoticed). Pass `strict=false` to load a subset; shape mismatches always raise.
- Loading copies values into the existing parameter tensors instead of swapping their storage, so tensor identity (and optimizer state attached to it) survives a load, and shapes are checked.
- `to()` preserves `requires_grad`, so frozen parameters stay frozen; previously every move re-enabled gradients. Tied tensors stay tied across moves.

## [0.3.0] - 2026-10-24

The trust release: results no longer go silently wrong for strided tensors, every op is covered by gradient checks, and CI tests every change on Linux and macOS.

### Fixed
- **Ops give correct results for strided inputs.** Forward kernels indexed raw memory, so an op applied to a view from `transpose()` or `slice()` — e.g. `relu(transpose(x))` — silently computed on the wrong elements. Every op that indexes raw memory now densifies its inputs first (no cost for already-dense tensors).
- **Slicing along any dimension except the first** produced zero gradients (an error in 0.2.0). `SliceBackward` now writes the gradient window directly.
- `one_hot` reads strided index tensors correctly.

### Added
- `contiguous(x)`: a differentiable dense copy of a strided view; returns `x` itself when already contiguous.
- **Continuous integration** (GitHub Actions): builds and runs the test suite on Linux and macOS for every pull request and push to `main`, and builds a downstream project via `FetchContent`.
- **Test coverage**: gradient checks for `concat`, `slice`, `broadcast`, `var`, `std_dev`, the attention masks, `cross_entropy`, `l1_loss`, `scale_n_shift`, `conv1d`, `conv2d`, `max_pool2d` and `Embedding`; strided-input variants of every elementwise, reduction, normalization, loss and binary op; and a check that strided and dense inputs give identical forward results (91 CPU checks in total).

## [0.2.1] - 2026-10-24

Documentation and packaging: everything needed to install dummygrad, try it, and build on it.

### Added
- **Getting Started guide** in the README: per-platform prerequisites (Ubuntu, macOS, Windows via WSL2, CUDA), build and verification steps, a walkthrough of a first program, and a troubleshooting table.
- **`examples/quickstart.cpp`**: a runnable tour of tensors, autograd and training (a two-layer network on XOR). Built by default and run by CTest as `example_quickstart`, so the README's code is compiled on every build.
- **Use dummygrad from your own project** with `FetchContent` or `add_subdirectory`, linking the new `dummygrad::dummygrad` target.
- The Colab notebook runs the quickstart and builds a separate project that depends on dummygrad via `FetchContent`.

### Changed
- When dummygrad is included in another CMake project, tests and examples are no longer built (`DUMMYGRAD_BUILD_TESTS` and the new `DUMMYGRAD_BUILD_EXAMPLES` default to `ON` only for top-level builds).

## [0.2.0] - 2026-10-24

The correctness release. Training the transformer models in 0.1 computed wrong results in several places — most severely on CUDA, where transposed tensors, wide softmax/LayerNorm rows and attention gradients were all affected. This release fixes those paths, hardens the multithreaded autograd engine and multi-GPU support, and adds a test suite that runs on a free Colab GPU.

### Fixed — CUDA correctness
- **Strided copies ignored strides.** `make_contiguous` on CUDA copied memory linearly, so every transposed tensor that was densified on the GPU — including the tied LM head in `ModernTransformer` and attention inputs — held the wrong values. It is now a strided GPU kernel, and it handles FP16/BF16/Int8 (it previously read past the end of half-precision buffers).
- **Softmax and LayerNorm on rows wider than 32.** The kernels launch up to 256 threads but reduced only within the first warp, so normalization used a partial sum. They now reduce across the whole block.
- **Flash-attention backward** read its incoming gradient (a transposed view) as dense memory, and produced no weight gradients when the layer input did not require grad.
- **Tied embedding gradients.** The LM head's gradient arrives as a strided view and was accumulated element-wise in the wrong order.
- `matmul` rejects partial batch broadcasting (e.g. `[B,H,…] @ [B,1,…]`) instead of reading out of bounds.
- Flash attention supports head dimensions up to 512 with register-sized accumulators; larger sizes raise an error instead of leaving the output unwritten.

### Fixed — models & ops (all backends)
- **Grouped-query attention read scrambled K/V.** The KV-head repeat copied transposed views as if they were contiguous, mixing sequence positions and heads. Affects any model with `n_kv_heads < n_heads`.
- **Strided gradients in backward nodes.** Several backward kernels (e.g. RoPE on CPU) read transposed incoming gradients as dense memory; on CPU, accumulating a strided gradient (tied embeddings) threw. The engine now densifies incoming gradients once, and accumulation accepts strided operands.
- Broadcast ops (`cast_n_add/sub/mul/div`) share one batch mapping (`broadcast_batch_index`) between forward and backward, including grouped (GQA-style) broadcasting.
- `conv2d` supports separate stride/padding per axis; `conv1d` now passes its arguments correctly.
- `cross_entropy` averages over samples instead of over every element.
- LayerNorm/RMSNorm produce gradients when only their parameters require grad.
- SafeTensors header parsing tolerates whitespace and keeps scalar (shape `[]`) entries.

### Fixed — autograd engine
- **Gradient aliasing in residual networks.** `AddBackward`, `AddScalarBackward` and views hand the same gradient tensor to several edges; the engine accumulated into it in place, sometimes while another worker thread was still reading it. Gradients are now copied before in-place accumulation.
- **Use-after-free races.** `backward()` could return while worker tasks still referenced its stack frame, at normal completion and after an exception. It now waits for every in-flight task; exceptions propagate and the engine stays usable afterwards.
- `Edge::input_slot` is documented and used consistently; dependency counting no longer recurses on deep graphs.

### Fixed — multi-GPU
- **Backward ran on GPU 0.** Autograd worker threads did not inherit the caller's CUDA device, so backward for replicas on GPU 1+ launched kernels on GPU 0. Workers now use the caller's device.
- **Allocator blocks could cross GPUs.** The CUDA caching allocator had one pool for all devices; it is now per-device.
- Gradients are aggregated after every replica's backward completes, then broadcast back.
- cuBLAS handles are per device and per thread.

### Added
- CUDA RoPE kernels (forward and backward).
- `test_engine` test suite (`tests/test_engine.cpp`, registered with CTest): finite-difference gradient checks for every op and layer, CUDA-vs-CPU parity checks, autograd engine stress tests, and an end-to-end transformer that must give every parameter a gradient and reduce its loss.
- Colab notebook (`notebooks/dummygrad_colab.ipynb`): build, test and train on a free GPU with no local setup.
- CMake: project version (`DUMMYGRAD_VERSION`), `DUMMYGRAD_BUILD_TESTS` option, `CMAKE_CUDA_ARCHITECTURES` defaulting to the attached GPU, Threads linkage.
- `CHANGELOG.md`, and "Status & Known Limitations" in the README.

### Changed
- CUDA libraries are linked `PUBLIC`, so programs including dummygrad headers find `cuda_runtime.h` without extra flags.
- README examples for multi-GPU training and attention masking corrected.
- The prebuilt `src/test` binary is no longer tracked.

### Upgrading
Checkpoints from 0.1 still load. Models using CUDA, grouped-query attention or tied embeddings were trained with incorrect activations or gradients, so retraining is recommended over fine-tuning.
