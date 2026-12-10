#pragma once
#include "tensor.h"
#include "functional.h"
#include "linear.h"
#include "modern_layers.h"
#include "fused_attention.h"
#include "kv_cache.h"

// Single-Head Self-Attention
class SelfAttention : public Module {
public:    
    Linear W_q;
    Linear W_k;
    Linear W_v;
    int d_k;
    bool causal;

    SelfAttention(int d_model, bool causal = false)
        : W_q(d_model, d_model), W_k(d_model, d_model), W_v(d_model, d_model), d_k(d_model), causal(causal) {}

    std::shared_ptr<Tensor> forward(const std::shared_ptr<Tensor>& x_in,
                                    const std::shared_ptr<Tensor>& mask = nullptr) {
        if (!x_in) throw std::runtime_error("SelfAttention: input tensor is null");
        if (x_in->ndim() < 2) throw std::runtime_error("SelfAttention: input must be at least 2D (S, D) or (B, S, D)");
        auto x = x_in;
        bool is_2d = (x->ndim() == 2);
        if (is_2d) {
            x = reshape(x, {1, x->shape[0], x->shape[1]});
        }
        int B = x->shape[0];
        int S = x->shape[1];

        auto Q = W_q.forward(x);
        auto K = W_k.forward(x);
        auto V = W_v.forward(x); 

        // Scaled dot-product attention
        float scale = 1.0f / std::sqrt(static_cast<float>(d_k));

        auto out = fused_attention(Q, K, V, mask, causal && !mask, scale);

        if (is_2d) {
            out = reshape(out, {S, d_k});
        }
        return out;
    }

    void visit(ModuleVisitor& v) override {
        v.module("W_q", W_q);
        v.module("W_k", W_k);
        v.module("W_v", W_v);
    }
};



// Multi-Head Self-Attention (Supports MHA, GQA, and MQA)
class MultiHeadAttention : public Module {
public:
    Linear W_q;
    Linear W_k;
    Linear W_v;
    Linear W_o;
    int d_model;
    int n_heads;
    int n_kv_heads;
    int d_k;
    bool causal;
    // With Options::qk_norm: RMSNorm over each head's queries and keys before RoPE, as in Qwen3 (null otherwise)
    std::shared_ptr<RMSNorm> q_norm, k_norm;

    struct Options {
        int n_kv_heads = 0;  // key and value heads (0: n_heads)
        bool causal = false;
        bool qkv_bias = true, out_bias = true;
        int head_dim = 0;    // width of one head (0: d_model / n_heads)
        bool qk_norm = false;
        float norm_eps = 1e-6f;  // of the query and key norms
    };

    // Width of one head, after checking the layout: the kv heads must divide the heads, or the attention
    // kernels would index past K and V
    static int checked_head_dim(int d_model, int n_heads, const Options& o) {
        if (n_heads <= 0 || d_model <= 0 || o.head_dim < 0 || (o.head_dim == 0 && d_model % n_heads != 0)) {
            throw std::invalid_argument("MultiHeadAttention: d_model (" + std::to_string(d_model) +
                                        ") must be a positive multiple of n_heads (" + std::to_string(n_heads) + ")");
        }
        int kv = o.n_kv_heads > 0 ? o.n_kv_heads : n_heads;
        if (o.n_kv_heads < 0 || kv > n_heads || n_heads % kv != 0) {
            throw std::invalid_argument("MultiHeadAttention: n_kv_heads (" + std::to_string(o.n_kv_heads) +
                                        ") must divide n_heads (" + std::to_string(n_heads) + ")");
        }
        return o.head_dim > 0 ? o.head_dim : d_model / n_heads;
    }

    MultiHeadAttention(int d_model, int n_heads, int n_kv_heads = 0, bool causal = false)
        : MultiHeadAttention(d_model, n_heads, make_options(n_kv_heads, causal)) {}

    // W_q comes first, so a bad layout throws before anything is allocated
    MultiHeadAttention(int d_model, int n_heads, const Options& o)
        : W_q(d_model, n_heads * checked_head_dim(d_model, n_heads, o), 0.0f, o.qkv_bias),
          W_k(d_model, (o.n_kv_heads > 0 ? o.n_kv_heads : n_heads) * checked_head_dim(d_model, n_heads, o), 0.0f, o.qkv_bias),
          W_v(d_model, (o.n_kv_heads > 0 ? o.n_kv_heads : n_heads) * checked_head_dim(d_model, n_heads, o), 0.0f, o.qkv_bias),
          W_o(n_heads * checked_head_dim(d_model, n_heads, o), d_model, 0.0f, o.out_bias),
          d_model(d_model),
          n_heads(n_heads),
          n_kv_heads(o.n_kv_heads > 0 ? o.n_kv_heads : n_heads),
          d_k(checked_head_dim(d_model, n_heads, o)),
          causal(o.causal) {
        if (o.qk_norm) {
            q_norm = std::make_shared<RMSNorm>(d_k, o.norm_eps);
            k_norm = std::make_shared<RMSNorm>(d_k, o.norm_eps);
        }
    }

    static Options make_options(int n_kv_heads, bool causal) {
        Options o;
        o.n_kv_heads = n_kv_heads;
        o.causal = causal;
        return o;
    }

    // Queries attend to this call's tokens, or with a cache to those of earlier calls as well (inference; the
    // cache decides start_pos, and a mask must then cover every key: [.., S, cached + S])
    std::shared_ptr<Tensor> forward(const std::shared_ptr<Tensor>& x_in,
                                    const std::shared_ptr<Tensor>& mask = nullptr,
                                    const std::shared_ptr<Tensor>& cos_freqs = nullptr,
                                    const std::shared_ptr<Tensor>& sin_freqs = nullptr,
                                    int start_pos = 0, KVCache* cache = nullptr) {
        if (!x_in) throw std::runtime_error("MultiHeadAttention: input tensor is null");
        if (cache) start_pos = (int)cache->length;
        if (x_in->ndim() < 2) throw std::runtime_error("MultiHeadAttention: input must be at least 2D (S, D) or (B, S, D)");
        auto x = x_in;
        bool is_2d = (x->ndim() == 2);
        if (is_2d) {
            x = reshape(x, {1, x->shape[0], x->shape[1]});
        }

        int B = x->shape[0];
        int S = x->shape[1];

        // Under autocast these stay in half precision through RoPE, GQA repetition and the attention kernel
        auto Q = W_q.forward_autocast(x); // [B, S, n_heads * d_k]
        auto K = W_k.forward_autocast(x); // [B, S, n_kv_heads * d_k]
        auto V = W_v.forward_autocast(x); // [B, S, n_kv_heads * d_k]

        // Reshape Q, K, V to 4D tensors
        auto Q_4d = reshape(Q, {B, S, n_heads, d_k});
        auto K_4d = reshape(K, {B, S, n_kv_heads, d_k});
        if (q_norm) {
            Q_4d = q_norm->forward(Q_4d);
            K_4d = k_norm->forward(K_4d);
        }

        // Apply Rotary Position Embeddings (RoPE) if frequency tables provided
        if (cos_freqs && sin_freqs) {
            Q_4d = apply_rotary_emb(Q_4d, cos_freqs, sin_freqs, start_pos);
            K_4d = apply_rotary_emb(K_4d, cos_freqs, sin_freqs, start_pos);
        }

        // Transpose to [B, heads, S, d_k]
        auto Q_split = transpose(Q_4d, 1, 2);
        auto K_split = transpose(K_4d, 1, 2);
        auto V_split = transpose(reshape(V, {B, S, n_kv_heads, d_k}), 1, 2);

        // With a cache, the queries see the tokens of earlier calls too
        int64_t past = 0;
        if (cache) {
            past = cache->length;
            auto stored = cache->append(K_split, V_split);
            if (past > 0) {
                K_split = stored.first;
                V_split = stored.second;
            }
        }

        // Grouped-query attention: with fewer kv heads, fused_attention lets each serve its group of query heads
        // without copying it

        // Scaled dot product
        float scale = 1.0f / std::sqrt(static_cast<float>(d_k));

        // [B, n_heads, S, d_k]; on a GPU laid out as [B, S, n_heads, d_k], like Q, so the merge below is a view
        auto attn_out = fused_attention(Q_split, K_split, V_split, mask, causal && !mask, scale, past);
        auto merged = reshape(transpose(attn_out, 1, 2), {B, S, n_heads * d_k});

        // Final output projection
        auto out = W_o.forward(merged);

        if (is_2d) {
            out = reshape(out, {S, d_model});
        }
        return run_hooks(x_in, out);
    }

    void visit(ModuleVisitor& v) override {
        v.module("W_q", W_q);
        v.module("W_k", W_k);
        v.module("W_v", W_v);
        v.module("W_o", W_o);
        if (q_norm) {
            v.module("q_norm", *q_norm);
            v.module("k_norm", *k_norm);
        }
    }
};
