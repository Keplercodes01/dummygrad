#pragma once

// 1. Core Engine Primitives
#include "core/types.h"
#include "core/storage.h"
#include "core/allocator.h"
#include "core/tensor.h"
#include "core/autocast.h"
#include "core/utils.h"
#include "core/mapped_file.h"
#include "json.h"
#include "core/init.h"
#include "core/dummy_wrappers.h"

// 2. Autograd DAG & Engine
#include "autograd/node.h"
#include "autograd/autograd.h"

// 3. Math, Functional Operations & Masking
#include "ops/ops.h"
#include "ops/functional.h"
#include "ops/cool_ops.h"
#include "autograd/functional_api.h"
#include "linalg/linalg.h"
#include "spectral/spectral.h"
#include "distributions.h"
#include "ops/masking.h"

// 4. Hardware Backends
#include "backends/metal/metal_backend.h"
#include "backends/tpu/pjrt_client.h"
#include "backends/tpu/hlo_builder.h"
#include "backends/tpu/tpu_runner.h"

// 5. Neural Network Layers & Optimizers
#include "nn/linear.h"
#include "nn/lora.h"
#include "nn/quantize.h"
#include "nn/embedding.h"
#include "nn/layernorm.h"
#include "nn/modern_layers.h"
#include "nn/moe.h"
#include "nn/attention.h"
#include "nn/conv1d.h"
#include "nn/conv2d.h"
#include "nn/maxpool2d.h"
#include "nn/layers.h"
#include "nn/losses.h"
#include "nn/prune.h"
#include "nn/inspect.h"
#include "nn/recurrent.h"
#include "nn/transformer_layers.h"
#include "nn/ssm.h"
#include "nn/objectives.h"   // DPO / SimPO / PPO / GRPO / InfoNCE / CLIP
#include "nn/diffusion.h"    // noise schedules, DDPM / DDIM sampling
#include "nn/optimizers.h"
#include "nn/optim.h"
#include "nn/optim_research.h"
#include "nn/train_utils.h"      // freeze, decay groups, SAM, lr_find, grad norms
#include "nn/merge.h"            // model soups, SLERP, task arithmetic, TIES, DARE
#include "nn/interp.h"           // sparse autoencoders, logit lens, linear probes

// 6. Reference Architectures, Generation & Pretrained Weights
#include "models/transformer.h"
#include "models/mars.h"
#include "nn/generate.h"
#include "models/pretrained.h"

// Multi-GPU Distributed Engine & Checkpoint Serialization
#include "multi_gpu.h"
#include "serialization.h"

// Gradient checking for custom ops and layers
#include "testing.h"

// Training workflow: data loading, checkpoints, metric logging
#include "data.h"
#include "tokenizer.h"
#include "training.h"
#include "tensorboard.h"
#include "trainer.h"
#include "metrics.h"
#include "rl.h"                  // environments, buffers, GAE, PPO / DQN / SAC / GRPO, reward models
#include "nn/grad_scaler.h"
