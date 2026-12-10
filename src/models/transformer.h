#pragma once
#include "tensor.h"
#include "functional.h"
#include "linear.h"
#include "layernorm.h"
#include "attention.h"
#include "ops.h"
#include "embedding.h"
#include "modern_layers.h"
#include "serialization.h"
#include "functional_api.h"

// Transformer Feed-Forward Network (MLP Block)
class FeedForward : public Module {
public:
    Linear fc1;
    Linear fc2;

    FeedForward(int d_model, int d_ff = 0)
        : fc1(d_model, (d_ff > 0 ? d_ff : 4 * d_model)),
          fc2((d_ff > 0 ? d_ff : 4 * d_model), d_model) {}

    std::shared_ptr<Tensor> forward(const std::shared_ptr<Tensor>& x) {
        auto h = gelu(fc1.forward_autocast(x));
        return run_hooks(x, fc2.forward(h));
    }

    void visit(ModuleVisitor& v) override {
        v.module("fc1", fc1);
        v.module("fc2", fc2);
    }
};

// Single Transformer Decoder Block (Pre-LayerNorm)
class TransformerBlock : public Module {
public:
    LayerNorm ln1;
    MultiHeadAttention attn;
    LayerNorm ln2;
    FeedForward ffn;

    TransformerBlock(int d_model, int n_heads, bool causal = true, int d_ff = 0)
        : ln1(d_model), attn(d_model, n_heads, /*n_kv_heads=*/0, causal), ln2(d_model), ffn(d_model, d_ff) {}

    std::shared_ptr<Tensor> forward(const std::shared_ptr<Tensor>& x,
                                    const std::shared_ptr<Tensor>& mask = nullptr, KVCache* cache = nullptr) {
        // Pre-LN Residual Connection 1: x = x + Attention(LN1(x))
        auto norm1 = ln1.forward(x);
        auto attn_out = attn.forward(norm1, mask, nullptr, nullptr, 0, cache);
        auto x1 = add(x, attn_out);

        // Pre-LN Residual Connection 2: x = x + FFN(LN2(x))
        auto norm2 = ln2.forward(x1);
        auto ffn_out = ffn.forward(norm2);
        return run_hooks(x, add(x1, ffn_out));
    }

    void visit(ModuleVisitor& v) override {
        v.module("ln1", ln1);
        v.module("attn", attn);
        v.module("ln2", ln2);
        v.module("ffn", ffn);
    }
};

// GPT Language Model (Decoder-only Transformer)
class GPT : public Module {
public:
    Embedding token_emb;
    Embedding pos_emb;
    std::vector<std::shared_ptr<TransformerBlock>> blocks;
    LayerNorm ln_f;

    int vocab_size;
    int max_seq_len;
    int d_model;

    GPT(int vocab_size, int max_seq_len, int d_model, int n_heads, int n_layers)
        : token_emb(vocab_size, d_model),
          pos_emb(max_seq_len, d_model),
          ln_f(d_model),
          vocab_size(vocab_size),
          max_seq_len(max_seq_len),
          d_model(d_model) {
        if (n_layers <= 0) throw std::invalid_argument("GPT: n_layers must be > 0");
        if (n_heads <= 0) throw std::invalid_argument("GPT: n_heads must be > 0");
        if (d_model <= 0 || d_model % n_heads != 0) throw std::invalid_argument("GPT: d_model must be positive and divisible by n_heads");
        
        for (int i = 0; i < n_layers; i++) {
            blocks.push_back(std::make_shared<TransformerBlock>(d_model, n_heads, true));

            // GPT-2 Training Improvement: Scale residual projections at initialization
            // This prevents variance explosion deep in the network
            float scale = 1.0f / std::sqrt(2.0f * n_layers);
            
            auto attn_proj = blocks.back()->attn.W_o.W;
            int size_a = attn_proj->size();
            for (int j = 0; j < size_a; j++) {
                attn_proj->data_ptr<float>()[j] *= scale;
            }

            auto ffn_proj = blocks.back()->ffn.fc2.W;
            int size_f = ffn_proj->size();
            for (int j = 0; j < size_f; j++) {
                ffn_proj->data_ptr<float>()[j] *= scale;
            }
        }
    }

    // Logits [batch, time, vocab]. For training, loss() gives the same loss without the logits.
    std::shared_ptr<Tensor> forward(const std::shared_ptr<Tensor>& input_ids,
                                    const std::shared_ptr<Tensor>& pos_ids = nullptr,
                                    const std::shared_ptr<Tensor>& mask = nullptr) {
        // Weight tying: the output layer is the token embedding, read transposed in place
        return matmul_nt(hidden_states(input_ids, pos_ids, mask), token_emb.weight);
    }

    // Mean next-token cross entropy without the [batch, time, vocab] logits (see linear_cross_entropy)
    std::shared_ptr<Tensor> loss(const std::shared_ptr<Tensor>& input_ids, const std::shared_ptr<Tensor>& targets,
                                 int ignore_index = -100) {
        return linear_cross_entropy(hidden_states(input_ids), token_emb.weight, targets, ignore_index);
    }

    // The final normalized states [batch, time, d_model], before the output layer
    std::shared_ptr<Tensor> hidden_states(const std::shared_ptr<Tensor>& input_ids,
                                          const std::shared_ptr<Tensor>& pos_ids = nullptr,
                                          const std::shared_ptr<Tensor>& mask = nullptr) {
        if (!input_ids) throw std::invalid_argument("GPT::forward: input_ids is null");

        // Token + Positional Embeddings
        auto tok_x = token_emb.forward(input_ids);

        std::shared_ptr<Tensor> pos_x = nullptr;
        if (pos_ids) {
            pos_x = pos_emb.forward(pos_ids);
        } else {
            // Positions 0..T-1 as one row on the host: the [T, d_model] embedding broadcasts over the
            // batch, and the embedding keeps the host ids for its backward (no copy back from the GPU)
            int64_t T = (input_ids->ndim() >= 2) ? input_ids->shape[1] : input_ids->shape[0];
            auto positions = std::make_shared<Tensor>(std::vector<int64_t>{T}, Device::CPU, DType::Float32, false);
            float* p_ptr = positions->data_ptr<float>();
            for (int64_t t = 0; t < T; ++t) p_ptr[t] = static_cast<float>(t);
            pos_x = pos_emb.forward(positions);
        }

        auto x = add(tok_x, pos_x);

        // Pass through Transformer blocks
        for (auto& block : blocks) {
            x = block->forward(x, mask);
        }

        return ln_f.forward(x);
    }

    // Logits of new tokens [batch, time] that follow the ones in the caches (one cache per block; an empty
    // vector starts a new sequence). last_only computes just the last position's logits. Inference only.
    std::shared_ptr<Tensor> forward_cached(const std::shared_ptr<Tensor>& input_ids, std::vector<KVCache>& caches, bool last_only = true) {
        if (!input_ids || input_ids->ndim() != 2) throw std::invalid_argument("GPT::forward_cached: input_ids must be [batch, time]");
        if (caches.empty()) caches.resize(blocks.size());
        if (caches.size() != blocks.size()) throw std::invalid_argument("GPT::forward_cached: one cache per block is needed");
        int64_t T = input_ids->shape[1], past = caches[0].length;
        auto x = add(token_emb.forward(input_ids), pos_emb.forward(arange((double)past, (double)(past + T))));
        for (size_t i = 0; i < blocks.size(); ++i) x = blocks[i]->forward(x, nullptr, &caches[i]);
        if (last_only && T > 1) x = contiguous(narrow(x, 1, T - 1, 1));
        return matmul_nt(ln_f.forward(x), token_emb.weight);
    }

    void visit(ModuleVisitor& v) override {
        v.module("token_emb", token_emb);
        v.module("pos_emb", pos_emb);
        for (size_t i = 0; i < blocks.size(); ++i) v.module("blocks." + std::to_string(i), *blocks[i]);
        v.module("ln_f", ln_f);
    }
};

// ============================================================================
// Modern Transformer Block (RMSNorm + Attention/RoPE + SwiGLU)
// Architecture standard across LLaMA 3, Mistral, Gemma 2, Qwen 2, and DeepSeek
// ============================================================================
struct ModernTransformerConfig {
    int vocab_size = 0, max_seq_len = 0, d_model = 0, n_heads = 0, n_layers = 0;
    int n_kv_heads = 0;   // 0: n_heads
    int hidden_dim = 0;   // of the feed-forward blocks (0: 8/3 d_model)
    int head_dim = 0;     // 0: d_model / n_heads
    bool qkv_bias = true, out_bias = true, ffn_bias = true;
    float norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    RopeScaling rope_scaling;
    bool tie_embeddings = true;  // false: a separate output matrix, lm_head
    bool causal = true;
    bool qk_norm = false;  // RMSNorm of each head's queries and keys before RoPE (Qwen3)
    // Activation checkpointing: each block keeps only its input [batch, time, d_model] and recomputes its
    // activations during backward, one block at a time: much less activation memory, for one more forward
    // pass. Forward hooks of the blocks' modules run again during the recomputation.
    bool checkpoint_blocks = false;
};

class ModernTransformerBlock : public Module {
public:
    RMSNorm rms1;
    MultiHeadAttention attn;
    RMSNorm rms2;
    SwiGLU ffn;

    ModernTransformerBlock(int d_model, int n_heads, int n_kv_heads = 0, int hidden_dim = 0, bool causal = true)
        : rms1(d_model),
          attn(d_model, n_heads, n_kv_heads, causal),
          rms2(d_model),
          ffn(d_model, hidden_dim) {}

    explicit ModernTransformerBlock(const ModernTransformerConfig& c)
        : rms1(c.d_model, c.norm_eps),
          attn(c.d_model, c.n_heads, attention_options(c)),
          rms2(c.d_model, c.norm_eps),
          ffn(c.d_model, c.hidden_dim, c.ffn_bias) {}

    static MultiHeadAttention::Options attention_options(const ModernTransformerConfig& c) {
        MultiHeadAttention::Options o;
        o.n_kv_heads = c.n_kv_heads;
        o.causal = c.causal;
        o.qkv_bias = c.qkv_bias;
        o.out_bias = c.out_bias;
        o.head_dim = c.head_dim;
        o.qk_norm = c.qk_norm;
        o.norm_eps = c.norm_eps;
        return o;
    }

    std::shared_ptr<Tensor> forward(const std::shared_ptr<Tensor>& x,
                                    const std::shared_ptr<Tensor>& mask = nullptr,
                                    const std::shared_ptr<Tensor>& cos_t = nullptr,
                                    const std::shared_ptr<Tensor>& sin_t = nullptr,
                                    int start_pos = 0, KVCache* cache = nullptr) {
        // Pre-RMSNorm Residual Connection 1: x = x + Attention(RMSNorm1(x), RoPE)
        auto h1 = rms1.forward(x);
        auto attn_out = attn.forward(h1, mask, cos_t, sin_t, start_pos, cache);
        auto x1 = add(x, attn_out);

        // Pre-RMSNorm Residual Connection 2: x = x + SwiGLU(RMSNorm2(x1))
        auto h2 = rms2.forward(x1);
        auto ffn_out = ffn.forward(h2);
        return run_hooks(x, add(x1, ffn_out));
    }

    void visit(ModuleVisitor& v) override {
        v.module("rms1", rms1);
        v.module("attn", attn);
        v.module("rms2", rms2);
        v.module("ffn", ffn);
    }
};

// ============================================================================
// Modern Transformer Language Model (LLaMA / Mistral / DeepSeek Stack)
// Features:
// - Zero learned absolute positional embeddings (uses RoPE)
// - RMSNorm (no mean reduction overhead)
// - SwiGLU gated activations
// - Tied input/output embeddings
// ============================================================================
class ModernTransformer : public Module {
public:
    Embedding token_emb;
    std::vector<std::shared_ptr<ModernTransformerBlock>> blocks;
    RMSNorm rms_f;

    int vocab_size;
    int max_seq_len;
    int d_model;
    int n_heads;
    int n_kv_heads;
    int head_dim;

    std::shared_ptr<Tensor> cos_freqs;
    std::shared_ptr<Tensor> sin_freqs;
    std::shared_ptr<Tensor> lm_head;  // [vocab, d_model]; null when the embedding is the output matrix too
    ModernTransformerConfig config;

    static ModernTransformerConfig make_config(int vocab_size, int max_seq_len, int d_model, int n_heads, int n_layers, int n_kv_heads, int hidden_dim) {
        ModernTransformerConfig c;
        c.vocab_size = vocab_size;
        c.max_seq_len = max_seq_len;
        c.d_model = d_model;
        c.n_heads = n_heads;
        c.n_layers = n_layers;
        c.n_kv_heads = n_kv_heads;
        c.hidden_dim = hidden_dim;
        return c;
    }

    ModernTransformer(int vocab_size, int max_seq_len, int d_model, int n_heads, int n_layers, int n_kv_heads = 0, int hidden_dim = 0)
        : ModernTransformer(make_config(vocab_size, max_seq_len, d_model, n_heads, n_layers, n_kv_heads, hidden_dim)) {}

    explicit ModernTransformer(const ModernTransformerConfig& c)
        : token_emb(c.vocab_size, c.d_model),
          rms_f(c.d_model, c.norm_eps),
          vocab_size(c.vocab_size),
          max_seq_len(c.max_seq_len),
          d_model(c.d_model),
          n_heads(c.n_heads),
          n_kv_heads(c.n_kv_heads > 0 ? c.n_kv_heads : c.n_heads),
          head_dim(c.head_dim > 0 ? c.head_dim : c.d_model / std::max(1, c.n_heads)),
          config(c) {
        const int n_layers = c.n_layers;
        if (n_layers <= 0) throw std::invalid_argument("ModernTransformer: n_layers must be > 0");
        if (n_heads <= 0) throw std::invalid_argument("ModernTransformer: n_heads must be > 0");
        if (d_model <= 0 || (c.head_dim <= 0 && d_model % n_heads != 0)) throw std::invalid_argument("ModernTransformer: d_model must be positive and divisible by n_heads");

        // Precompute RoPE rotary frequency tables once at model construction
        auto [c_t, s_t] = precompute_freqs_cis(head_dim, max_seq_len, c.rope_theta, c.rope_scaling);
        cos_freqs = c_t;
        sin_freqs = s_t;
        if (!c.tie_embeddings) lm_head = xavier({c.vocab_size, c.d_model});

        for (int i = 0; i < n_layers; i++) {
            blocks.push_back(std::make_shared<ModernTransformerBlock>(c));

            // Residual projections start scaled by 1 / sqrt(2 n_layers), so the residual stream's variance does
            // not grow with depth (GPT-2)
            float scale = 1.0f / std::sqrt(2.0f * n_layers);
            for (auto* w : {&blocks.back()->attn.W_o.W, &blocks.back()->ffn.w_down.W}) {
                float* d = (*w)->data_ptr<float>();
                for (int64_t j = 0, n = (*w)->size(); j < n; ++j) d[j] *= scale;
            }
        }
    }

    // Logits [batch, time, vocab]. For training, loss() gives the same loss without the logits.
    std::shared_ptr<Tensor> forward(const std::shared_ptr<Tensor>& input_ids,
                                    const std::shared_ptr<Tensor>& mask = nullptr,
                                    int start_pos = 0) {
        // Tied LM head: the final states @ embedding^T, without materializing the transpose
        return matmul_nt(hidden_states(input_ids, mask, start_pos), output_matrix());
    }

    // The final normalized states [batch, time, d_model], before the output layer
    std::shared_ptr<Tensor> hidden_states(const std::shared_ptr<Tensor>& input_ids, const std::shared_ptr<Tensor>& mask = nullptr,
                                          int start_pos = 0) {
        if (!input_ids) throw std::invalid_argument("ModernTransformer::forward: input_ids is null");
        // No learned positions: RoPE rotates queries and keys inside each block
        auto x = token_emb.forward(input_ids);
        for (auto& block : blocks) {
            if (config.checkpoint_blocks && grad_enabled()) {
                auto b = block;
                auto m = mask, c = cos_freqs, s = sin_freqs;
                x = autograd::checkpoint([b, m, c, s, start_pos](const std::shared_ptr<Tensor>& in) { return b->forward(in, m, c, s, start_pos); }, x);
            } else {
                x = block->forward(x, mask, cos_freqs, sin_freqs, start_pos);
            }
        }
        return rms_f.forward(x);
    }

    // Mean next-token cross entropy, the same as fused_cross_entropy(forward(input_ids), targets) but without
    // the [batch, time, vocab] logits (see linear_cross_entropy): the training loss to use
    std::shared_ptr<Tensor> loss(const std::shared_ptr<Tensor>& input_ids, const std::shared_ptr<Tensor>& targets,
                                 int ignore_index = -100, const std::shared_ptr<Tensor>& mask = nullptr) {
        return linear_cross_entropy(hidden_states(input_ids, mask), output_matrix(), targets, ignore_index);
    }

    // Logits of new tokens [batch, time] that follow the ones in the caches (one cache per block; an empty
    // vector starts a new sequence). last_only computes just the last position's logits. Inference only.
    // mask: an additive attention mask [batch, 1, time, cached + time] replacing the causal one (it must then
    // be causal itself), e.g. to hide left padding (generate_batch). Positions come from RoPE alone, so
    // shifting a row by its padding leaves every query-key distance, and so its attention, unchanged.
    std::shared_ptr<Tensor> forward_cached(const std::shared_ptr<Tensor>& input_ids, std::vector<KVCache>& caches, bool last_only = true,
                                           const std::shared_ptr<Tensor>& mask = nullptr) {
        if (!input_ids || input_ids->ndim() != 2) throw std::invalid_argument("ModernTransformer::forward_cached: input_ids must be [batch, time]");
        if (caches.empty()) caches.resize(blocks.size());
        if (caches.size() != blocks.size()) throw std::invalid_argument("ModernTransformer::forward_cached: one cache per block is needed");
        int64_t T = input_ids->shape[1];
        auto x = token_emb.forward(input_ids);
        for (size_t i = 0; i < blocks.size(); ++i) x = blocks[i]->forward(x, mask, cos_freqs, sin_freqs, 0, &caches[i]);
        if (last_only && T > 1) x = contiguous(narrow(x, 1, T - 1, 1));
        return matmul_nt(rms_f.forward(x), output_matrix());
    }

    const std::shared_ptr<Tensor>& output_matrix() const { return lm_head ? lm_head : token_emb.weight; }

    void visit(ModuleVisitor& v) override {
        v.module("token_emb", token_emb);
        for (size_t i = 0; i < blocks.size(); ++i) v.module("blocks." + std::to_string(i), *blocks[i]);
        v.module("rms_f", rms_f);
        if (lm_head) v.parameter("lm_head", lm_head);
        // RoPE tables are recomputed at construction, so they move with the model but aren't saved
        v.buffer("cos_freqs", cos_freqs, /*persistent=*/false);
        v.buffer("sin_freqs", sin_freqs, /*persistent=*/false);
    }
};
