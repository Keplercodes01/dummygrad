#pragma once
// softmax(scale * q k^T + mask) v as one op: on a GPU one kernel sequence that stores no score matrices, with a
// matching backward; elsewhere products and a softmax.

#include "functional.h"

// -1e9 where query i may not see key j: j > i + past
inline std::shared_ptr<Tensor> offset_causal_mask(int64_t queries, int64_t keys, int64_t past, Device device) {
    std::vector<float> m((size_t)(queries * keys), 0.0f);
    for (int64_t i = 0; i < queries; ++i)
        for (int64_t j = i + past + 1; j < keys; ++j) m[(size_t)(i * keys + j)] = -1e9f;
    return op_detail::from_values(m, {queries, keys}, device);
}

// GQA: each of the kv heads serves `group` consecutive query heads (query head h reads kv head
// h / group). [B, kv, S, D] -> [B, kv * group, S, D]; the gradient sums each group back.
struct RepeatKVBackward : public Node {
    std::vector<std::shared_ptr<Tensor>> apply_graph(const std::vector<std::shared_ptr<Tensor>>& grads) override {
        return {reshape(sum(reshape(grads[0], {batch, kv_heads, group, head_elems}), 2, false), in_shape)};
    }

    int64_t batch, kv_heads, group, head_elems;
    std::vector<int64_t> in_shape;

    RepeatKVBackward(int64_t batch, int64_t kv_heads, int64_t group, int64_t head_elems, std::vector<int64_t> in_shape)
        : batch(batch), kv_heads(kv_heads), group(group), head_elems(head_elems), in_shape(std::move(in_shape)) {}

    std::vector<std::shared_ptr<Tensor>> apply(const std::vector<std::shared_ptr<Tensor>>& grads) override {
        if (grads.empty() || !grads[0]) return {nullptr};
        auto g = grads[0];
        Device dev = g->device;
        auto gin = std::make_shared<Tensor>(in_shape, dev, g->dtype, false);
#ifdef USE_CUDA
        if (dev == Device::CUDA) {
            cuda::repeat_kv_backward(g->data_ptr<void>(), gin->data_ptr<void>(), batch, kv_heads, group, head_elems, g->dtype);
            return {gin};
        }
#endif
        auto gh = (dev == Device::CPU) ? g : g->cpu();
        auto oh = (dev == Device::CPU) ? gin : std::make_shared<Tensor>(in_shape, Device::CPU, g->dtype, false);
        const float* gp = gh->data_ptr<float>();
        float* op = oh->data_ptr<float>();
        const int64_t copies = group, elems = head_elems;
        parallel_for(0, batch * kv_heads, std::max<int64_t>(1, 32768 / std::max<int64_t>(1, copies * elems)), [=](int64_t begin, int64_t end) {
            for (int64_t h = begin; h < end; ++h) {
                float* dst = op + h * elems;
                std::fill(dst, dst + elems, 0.0f);
                for (int64_t r = 0; r < copies; ++r) {
                    const float* src = gp + (h * copies + r) * elems;
                    for (int64_t e = 0; e < elems; ++e) dst[e] += src[e];
                }
            }
        });
        return {(dev == Device::CPU) ? oh : oh->to(dev)};
    }
};

inline std::shared_ptr<Tensor> repeat_kv(const std::shared_ptr<Tensor>& x_in, int64_t group) {
    DG_PROFILE_OP("repeat_kv");
    if (group == 1) return x_in;
    auto x = contiguous(native_input(x_in));
    if (x->ndim() != 4) throw std::invalid_argument("repeat_kv: expected [batch, kv_heads, seq, head_dim]");
    int64_t batch = x->shape[0], kv_heads = x->shape[1], head_elems = x->shape[2] * x->shape[3];
    std::vector<int64_t> out_shape{batch, kv_heads * group, x->shape[2], x->shape[3]};
    Device dev = x->device;
    auto out = std::make_shared<Tensor>(out_shape, dev, x->dtype, false);
#ifdef USE_CUDA
    if (dev == Device::CUDA) {
        cuda::repeat_kv_forward(x->data_ptr<void>(), out->data_ptr<void>(), batch, kv_heads, group, head_elems, x->dtype);
    } else
#endif
    {
        auto xh = (dev == Device::CPU) ? x : x->cpu();
        auto oh = (dev == Device::CPU) ? out : std::make_shared<Tensor>(out_shape, Device::CPU, x->dtype, false);
        const float* xp = xh->data_ptr<float>();
        float* op = oh->data_ptr<float>();
        parallel_for(0, batch * kv_heads * group, std::max<int64_t>(1, 65536 / std::max<int64_t>(1, head_elems)), [=](int64_t begin, int64_t end) {
            for (int64_t h = begin; h < end; ++h) {
                const float* src = xp + (h / group) * head_elems;
                std::copy(src, src + head_elems, op + h * head_elems);
            }
        });
        if (dev != Device::CPU) out = oh->to(dev);
    }
    out->requires_grad = needs_grad(x);
    if (needs_grad(x)) {
        auto grad_fn = std::make_shared<RepeatKVBackward>(batch, kv_heads, group, head_elems, x->shape);
        grad_fn->add_next_edge(get_grad_edge(x).function);
        out->grad_fn = grad_fn;
    }
    return out;
}

namespace attention_detail {

// The scores' causal mask. In past tokens are ones the keys have and the queries do not.
inline std::shared_ptr<Tensor> mask_scores(std::shared_ptr<Tensor> scores, const std::shared_ptr<Tensor>& mask, bool causal, int64_t past) {
    if (mask) scores = add(scores, mask);
    if (!causal) return scores;
    int64_t queries = scores->shape[scores->shape.size() - 2], keys = scores->shape.back();
    if (past == 0) return causal_mask(scores);
    return queries + past < keys || queries > 1 ? add(scores, offset_causal_mask(queries, keys, past, scores->device)) : scores;
}

// Query heads per key/value head when k has fewer heads than q ([batch, heads, time, dim]), else 1
inline int64_t kv_group(const std::shared_ptr<Tensor>& q, const std::shared_ptr<Tensor>& k) {
    if (q->ndim() != 4 || k->ndim() != 4 || q->shape[0] != k->shape[0] || k->shape[1] == q->shape[1]) return 1;
    if (k->shape[1] == 0 || q->shape[1] % k->shape[1] != 0) return 1;
    return q->shape[1] / k->shape[1];
}

// Whether t's elements fill its memory exactly, in some order of its dimensions: then a copy of that memory, or
// a new tensor with the same strides, needs no other layout
inline bool dense(const std::shared_ptr<Tensor>& t) {
    std::vector<std::pair<int64_t, int64_t>> dims;  // (stride, size), size-1 dimensions left out
    for (size_t d = 0; d < t->shape.size(); ++d) {
        if (t->shape[d] != 1) dims.push_back({t->strides[d], t->shape[d]});
    }
    std::sort(dims.begin(), dims.end());
    int64_t expected = 1;
    for (const auto& [stride, size] : dims) {
        if (stride != expected) return false;
        expected *= size;
    }
    return true;
}

#ifdef USE_CUDA
// Batch, head and position strides of a [batch, heads, time, dim] operand for the attention kernels; zeros when
// it is contiguous
inline void layout_into(const std::shared_ptr<Tensor>& t, int64_t out[3]) {
    bool plain = t->ndim() != 4 || t->is_contiguous();
    for (int d = 0; d < 3; ++d) out[d] = plain ? 0 : t->strides[(size_t)d];
}

// A new tensor of t's shape, with t's strides when t is dense (else contiguous)
inline std::shared_ptr<Tensor> empty_like_layout(const std::shared_ptr<Tensor>& t, DType dtype) {
    if (t->is_contiguous() || !dense(t)) return std::make_shared<Tensor>(t->shape, t->device, dtype, false);
    auto flat = std::make_shared<Tensor>(std::vector<int64_t>{t->size()}, t->device, dtype, false);
    return std::make_shared<Tensor>(flat->storage, t->shape, t->strides, 0, t->device, dtype, false);
}
#endif

}  // namespace attention_detail

#ifdef USE_CUDA
// q, k, v and out as the forward read and wrote them: contiguous [batch, heads, time, head_dim], or on the GEMM path
// any layout whose last dimension is contiguous (shape's strides), with k and v perhaps having fewer heads
struct FusedAttentionBackward : public Node {
    std::shared_ptr<Tensor> q, k, v, out, lse, mask;
    cuda::AttentionShape shape;
    cuda::AttentionImpl impl;  // what the forward ran, so backward reads matching statistics
    DType compute;             // GEMM precision the forward ran with (autocast)
    uint64_t mask_version = 0;

    FusedAttentionBackward(std::shared_ptr<Tensor> q, std::shared_ptr<Tensor> k, std::shared_ptr<Tensor> v,
                           std::shared_ptr<Tensor> out, std::shared_ptr<Tensor> lse, std::shared_ptr<Tensor> mask_in,
                           const cuda::AttentionShape& shape, cuda::AttentionImpl impl, DType compute)
        : q(std::move(q)), k(std::move(k)), v(std::move(v)), out(std::move(out)), lse(std::move(lse)),
          mask(std::move(mask_in)), shape(shape), impl(impl), compute(compute) {
        if (mask) mask_version = mask->storage->version;
    }

    void release_variables() override { q = k = v = out = lse = mask = nullptr; }
    // The GEMM path reads the incoming gradient in its own layout (apply copies it only when it must)
    bool takes_strided_grads() const override { return true; }

    // The same gradients from explicit scores (memory quadratic in the sequence length)
    std::vector<std::shared_ptr<Tensor>> apply_graph(const std::vector<std::shared_ptr<Tensor>>& grads) override {
        auto qv = graph_input(*this, 0, q), kv = graph_input(*this, 1, k), vv = graph_input(*this, 2, v);
        int64_t group = attention_detail::kv_group(qv, kv);
        kv = repeat_kv(kv, group);
        vv = repeat_kv(vv, group);
        auto scores = mul_scalar(matmul(qv, transpose(kv, -2, -1)), shape.scale);
        auto p = softmax(attention_detail::mask_scores(scores, mask, shape.causal, shape.past));
        auto gp = matmul(grads[0], transpose(vv, -2, -1));
        auto gs = mul_scalar(mul(p, sub(gp, sum(mul(gp, p), -1, true))), shape.scale);
        auto gk = matmul(transpose(gs, -2, -1), qv), gv = matmul(transpose(p, -2, -1), grads[0]);
        // With shared key/value heads, each one's gradient is the sum over the query heads it served
        auto fold = [&](const std::shared_ptr<Tensor>& g, const std::shared_ptr<Tensor>& like) {
            if (group == 1) return g;
            auto split = reshape(contiguous(g), {like->shape[0], like->shape[1], group, like->shape[2] * like->shape[3]});
            return reshape(sum(split, 2, false), like->shape);
        };
        return {matmul(gs, kv), fold(gk, k), fold(gv, v)};
    }

    std::vector<std::shared_ptr<Tensor>> apply(const std::vector<std::shared_ptr<Tensor>>& grads) override {
        if (grads.empty() || !grads[0] || !q || !k || !v || !out) return {nullptr, nullptr, nullptr};
        if (mask && mask->storage->version != mask_version) throw std::runtime_error("attention: the mask was modified in place after the forward pass");
        // The GEMM path reads the incoming gradient in place when it is dense with a contiguous last dimension (the
        // transpose before W_o hands it over as [batch, heads, time, dim] over [batch, time, heads, dim] memory)
        auto grad_out = grads[0]->to(out->dtype);
        bool in_place = impl == cuda::AttentionImpl::Gemm && grad_out->ndim() == 4 && grad_out->strides.back() == 1 &&
                        attention_detail::dense(grad_out);
        if (!in_place) grad_out = make_contiguous(grad_out);
        cuda::AttentionShape s = shape;
        attention_detail::layout_into(grad_out, s.do_strides);
        auto wanted = [&](size_t i) { return impl == cuda::AttentionImpl::Tiled || (i < next_edges.size() && next_edges[i].function); };
        // Each gradient in its input's layout: the kernels write dq like q, dk like k, dv like v
        auto like = [](const std::shared_ptr<Tensor>& t) { return attention_detail::empty_like_layout(t, t->dtype); };
        auto gq = wanted(0) ? like(q) : nullptr, gk = wanted(1) ? like(k) : nullptr, gv = wanted(2) ? like(v) : nullptr;
        auto data = [](const std::shared_ptr<Tensor>& t) { return t ? t->data_ptr<void>() : nullptr; };
        cuda::attention_backward(q->data_ptr<void>(), k->data_ptr<void>(), v->data_ptr<void>(), out->data_ptr<void>(),
                                 grad_out->data_ptr<void>(), lse->data_ptr<float>(), data(gq), data(gk), data(gv),
                                 s, impl, compute, q->dtype);
        return {gq, gk, gv};
    }
};
#endif

// q is [..., queries, dim]; k and v are [..., keys, dim] with the same leading dimensions, except that for
// [batch, heads, time, dim] k and v may have fewer heads, a divisor of q's (grouped-query attention: query head h
// reads key/value head h / group). mask broadcasts to [..., queries, keys] and is added to the scores (a large
// negative value blocks). With causal, query i sees the keys j <= i + past.
//
// On a GPU the GEMM path reads q, k and v in place in any layout whose last dimension is contiguous, such as
// [batch, time, heads, dim] memory transposed to [batch, heads, time, dim], and writes the output in q's layout:
// the transposes around attention cost no copies, and shared key/value heads are never repeated.
inline std::shared_ptr<Tensor> fused_attention(const std::shared_ptr<Tensor>& q_in, const std::shared_ptr<Tensor>& k_in,
                                               const std::shared_ptr<Tensor>& v_in, const std::shared_ptr<Tensor>& mask,
                                               bool causal, float scale, int64_t past = 0) {
    DG_PROFILE_OP("attention");
    const int64_t group = attention_detail::kv_group(q_in, k_in);
#ifdef USE_CUDA
    auto leading = [](const std::shared_ptr<Tensor>& t) { return std::vector<int64_t>(t->shape.begin(), t->shape.end() - 2); };
    bool same_heads = leading(q_in) == leading(k_in) || group > 1;
    bool fused = q_in->device == Device::CUDA && k_in->device == Device::CUDA && v_in->device == Device::CUDA &&
                 q_in->ndim() >= 2 && k_in->ndim() >= 2 && v_in->ndim() >= 2 && same_heads &&
                 leading(k_in) == leading(v_in) && q_in->shape.back() == k_in->shape.back() && k_in->shape == v_in->shape &&
                 (!mask || (mask->device == Device::CUDA && !needs_grad(mask)));
    if (fused) {
        auto lead = leading(q_in);
        cuda::AttentionShape s;
        s.queries = (int)q_in->shape[lead.size()];
        s.keys = (int)k_in->shape[lead.size()];
        s.head_dim = (int)q_in->shape.back();
        s.scale = scale;
        s.causal = causal;
        s.past = (int)past;
        for (size_t d = 0; d < lead.size(); ++d) (lead.size() == 2 && d == 1 ? s.heads : s.batch) *= (int)lead[d];
        auto full = lead;
        full.push_back(s.queries);
        full.push_back(s.keys);
        std::shared_ptr<Tensor> m;
        if (mask) {
            m = op_detail::strided(mask);
            if (op_detail::broadcast_shapes(m->shape, full, "attention mask") != full) throw std::invalid_argument("attention: mask " + shape_string(m->shape) + " does not fit scores " + shape_string(full));
            auto strides = op_detail::broadcast_strides(*m, full);
            if (lead.size() > 2) {
                // More leading dimensions than the kernels know: one matrix per batch entry, unless it repeats anyway
                bool repeats = std::all_of(strides.begin(), strides.begin() + (std::ptrdiff_t)lead.size(), [](int64_t x) { return x == 0; });
                if (!repeats) m = contiguous(expand(m, full));
                s.mask_stride[0] = repeats ? 0 : (int64_t)s.queries * s.keys;
                s.mask_stride[2] = repeats ? strides[lead.size()] : s.keys;
                s.mask_stride[3] = repeats ? strides[lead.size() + 1] : 1;
            } else {
                for (size_t d = 0; d < lead.size(); ++d) s.mask_stride[d] = strides[d];
                s.mask_stride[2] = strides[lead.size()];
                s.mask_stride[3] = strides[lead.size() + 1];
            }
            s.mask = m->data_ptr<float>();
        }
        // The length alone picks the implementation; the tiled kernels need plain contiguous heads, all of them
        auto impl = cuda::attention_impl(s);
        auto q = q_in, k = k_in, v = v_in;
        if (impl == cuda::AttentionImpl::Tiled && group > 1) {
            k = repeat_kv(k, group);
            v = repeat_kv(v, group);
        } else if (group > 1) {
            s.kv_heads = s.heads / (int)group;
        }
        // The tiled kernels and a mix of dtypes run in fp32
        if (!(native_half(q) && native_half(k) && native_half(v) && impl == cuda::AttentionImpl::Gemm)) {
            q = float32_input(q);
            k = float32_input(k);
            v = float32_input(v);
        }
        // q, k and v carry the weights' requires_grad even when the model's input has none
        bool grad = grad_enabled() && (q->requires_grad || k->requires_grad || v->requires_grad);
        // The GEMM path reads an operand in place when its last dimension is contiguous and its memory is dense (a
        // converted copy, or a gradient laid out like it, keeps its strides); without gradients, any such operand
        // (a slice of a KV cache) unless it must be converted
        DType compute = autocast_dtype();
        auto in_place = [&](const std::shared_ptr<Tensor>& t) {
            if (impl != cuda::AttentionImpl::Gemm || t->ndim() != 4 || t->strides.back() != 1) return false;
            return attention_detail::dense(t) || (!grad && t->dtype == compute);
        };
        auto qc = in_place(q) ? q : make_contiguous(q), kc = in_place(k) ? k : make_contiguous(k), vc = in_place(v) ? v : make_contiguous(v);
        attention_detail::layout_into(qc, s.q_strides);
        attention_detail::layout_into(kc, s.k_strides);
        attention_detail::layout_into(vc, s.v_strides);
        auto out = attention_detail::empty_like_layout(qc, q->dtype);
        out->requires_grad = grad;
        attention_detail::layout_into(out, s.o_strides);
        auto lse_shape = lead;
        lse_shape.push_back(s.queries);
        auto lse = std::make_shared<Tensor>(lse_shape, Device::CUDA, DType::Float32, false);
        impl = cuda::attention_forward(qc->data_ptr<void>(), kc->data_ptr<void>(), vc->data_ptr<void>(), out->data_ptr<void>(),
                                       lse->data_ptr<float>(), s, compute, q->dtype);
        if (grad) {
            auto grad_fn = std::make_shared<FusedAttentionBackward>(qc, kc, vc, saved_output(out), lse, m ? m->detach() : nullptr, s, impl, compute);
            grad_fn->add_next_edge(get_grad_edge(q).function);
            grad_fn->add_next_edge(get_grad_edge(k).function);
            grad_fn->add_next_edge(get_grad_edge(v).function);
            out->grad_fn = grad_fn;
        }
        return out;
    }
#endif
    auto k = repeat_kv(k_in, group), v = repeat_kv(v_in, group);
    auto scores = mul_scalar(matmul(q_in, transpose(k, -2, -1)), scale);
    return matmul(softmax(attention_detail::mask_scores(scores, mask, causal, past)), v);
}
