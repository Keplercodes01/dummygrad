// Tests for the PyTorch-parity additions: composite ops, hooks and module tools, quantization, pruning,
// loss modules, new layers, optimizers and schedules, distributions, data utilities, TensorBoard files,
// speculative decoding, vmap / per-sample gradients, the Trainer, inspection tools, state-space
// layers, preference / RL / contrastive objectives, metrics and diffusion schedulers. Every test is small
// and finishes in well under a second (diffusion sampling included: 20 + 200 tiny steps).
//
//   ./test_parity            all tests
//   ./test_parity quant      only tests whose name contains "quant"

#include "test_util.h"

#include <filesystem>
#include <fstream>
#include <set>

using dummygrad::gradcheck;

namespace {

struct TempDir {
    std::string path;
    explicit TempDir(const std::string& name) {
        path = (std::filesystem::temp_directory_path() / ("dummygrad_parity_" + name)).string();
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

std::string grad_ok(const std::function<TensorPtr(const TensorList&)>& f, const TensorList& inputs) { return gradcheck(f, inputs); }

// Numerical integral of exp(log_prob) over [lo, hi] (midpoint rule)
float integral(const distributions::Distribution& d, float lo, float hi, int n = 4000) {
    std::vector<float> xs((size_t)n);
    float h = (hi - lo) / (float)n;
    for (int i = 0; i < n; ++i) xs[(size_t)i] = lo + h * ((float)i + 0.5f);
    auto lp = d.log_prob(tensor(xs, {n}))->to_vector();
    double total = 0;
    for (float v : lp) total += std::exp((double)v) * h;
    return (float)total;
}

ModernTransformerConfig tiny_lm(int layers = 2, int d_model = 16) {
    ModernTransformerConfig c;
    c.vocab_size = 11;
    c.max_seq_len = 24;
    c.d_model = d_model;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.n_layers = layers;
    c.hidden_dim = 24;
    c.qkv_bias = c.out_bias = c.ffn_bias = false;
    return c;
}

// ---------------------------------------------------------------------------------------------
// Composite ops
// ---------------------------------------------------------------------------------------------

std::string ops_gradients() {
    auto a = input({3, 4}), b = input({3, 4});
    CHECK(grad_ok([](const TensorList& x) { return fmax(x[0], x[1]); }, {distinct({3, 4}), distinct({3, 4}, 0.15f, 0.12f)}));
    CHECK(grad_ok([](const TensorList& x) { return logaddexp2(x[0], x[1]); }, {a, b}));
    CHECK(grad_ok([](const TensorList& x) { return cov(x[0]); }, {input({3, 6})}));
    CHECK(grad_ok([](const TensorList& x) { return corrcoef(x[0]); }, {input({3, 6})}));
    CHECK(grad_ok([](const TensorList& x) { return cov(x[0], 1, nullptr, x[1]); }, {input({2, 5}), input({5}, 0.5f, 1.5f)}));
    CHECK(grad_ok([](const TensorList& x) { return rot90(x[0], 1); }, {input({3, 4})}));
    CHECK(grad_ok([](const TensorList& x) { return rot90(x[0], 3, {1, 2}); }, {input({2, 3, 4})}));
    CHECK(grad_ok([](const TensorList& x) { return block_diag({x[0], x[1]}); }, {input({2, 3}), input({3, 1})}));
    CHECK(grad_ok([](const TensorList& x) { return masked_scatter(x[0], tensor({1, 0, 1, 0, 0, 1}, {2, 3}), x[1]); }, {input({2, 3}), input({4})}));
    CHECK(grad_ok([](const TensorList& x) { return slice_scatter(x[0], x[1], 1, 0, 4, 2); }, {input({3, 4}), input({3, 2})}));
    CHECK(grad_ok([](const TensorList& x) { return select_scatter(x[0], x[1], 0, 1); }, {input({3, 4}), input({4})}));
    CHECK(grad_ok([](const TensorList& x) { return diagonal_scatter(x[0], x[1], 1); }, {input({3, 4}), input({3})}));
    CHECK(grad_ok([](const TensorList& x) { return diagonal_scatter(x[0], x[1], -1); }, {input({3, 3}), input({2})}));
    CHECK(grad_ok([](const TensorList& x) { return renorm(x[0], 2.0f, 0, 0.5f); }, {input({3, 4}, 0.2f, 1.0f)}));
    CHECK(grad_ok([](const TensorList& x) { return gammainc(full({4}, 2.5f), x[0]); }, {input({4}, 0.5f, 3.0f)}));
    CHECK(grad_ok([](const TensorList& x) { return log_ndtr(x[0]); }, {input({5}, -3.0f, 3.0f)}));
    CHECK(grad_ok([](const TensorList& x) { return ndtri(x[0]); }, {input({5}, 0.2f, 0.8f)}));
    CHECK(grad_ok([](const TensorList& x) { return multigammaln(x[0], 3); }, {input({4}, 2.0f, 4.0f)}));
    CHECK(grad_ok([](const TensorList& x) { return inner(x[0], x[1]); }, {input({2, 3}), input({4, 3})}));
    CHECK(grad_ok([](const TensorList& x) { return vander(x[0], 4); }, {input({3})}));
    CHECK(grad_ok([](const TensorList& x) { return cumulative_trapezoid(x[0]); }, {input({2, 5})}));
    CHECK(grad_ok([](const TensorList& x) { return xlog1py(x[0], x[1]); }, {input({4}), input({4}, 0.1f, 1.0f)}));
    CHECK(grad_ok([](const TensorList& x) { return nanmean(x[0], {1}); }, {input({3, 4})}));
    CHECK(grad_ok([](const TensorList& x) { return baddbmm(x[0], x[1], x[2], 0.5f, 2.0f); }, {input({2, 2, 3}), input({2, 2, 4}), input({2, 4, 3})}));
    CHECK(grad_ok([](const TensorList& x) { return linalg::multi_dot({x[0], x[1], x[2]}); }, {input({2, 5}), input({5, 1}), input({1, 3})}));
    CHECK(grad_ok([](const TensorList& x) { return linalg::vector_norm(x[0], 3.0f, {1}); }, {input({2, 4}, 0.2f, 1.0f)}));
    CHECK(grad_ok([](const TensorList& x) { return linalg::householder_product(x[0], x[1]); }, {input({4, 3}), input({2})}));
    return "";
}

std::string ops_values() {
    auto nan = std::numeric_limits<float>::quiet_NaN();
    auto x = tensor({1.0f, nan, 3.0f, 4.0f}, {2, 2});
    CHECK(near(nansum(x, {1}), {1.0f, 7.0f}));
    CHECK(near(nanmean(x), {8.0f / 3.0f}));
    CHECK(near(fmax(tensor({nan, 1.0f, 2.0f}), tensor({5.0f, nan, 1.0f})), {5.0f, 1.0f, 2.0f}));
    CHECK(near(isclose(tensor({1.0f, 1.0f, nan}), tensor({1.0f + 1e-7f, 1.1f, nan})), {1, 0, 0}));
    CHECK(near(isclose(tensor({nan}), tensor({nan}), 1e-5f, 1e-8f, true), {1}));
    if (!allclose(tensor({1, 2}), tensor({1, 2.000001f}))) return "allclose";
    CHECK(near(isin(tensor({1, 2, 3, 4, 7}), tensor({4, 1, 9})), {1, 0, 0, 1, 0}));
    CHECK(near(isin(tensor({1, 2}), tensor({2}), true), {1, 0}));
    CHECK(near(rot90(tensor({1, 2, 3, 4}, {2, 2})), {2, 4, 1, 3}));  // numpy.rot90([[1,2],[3,4]])
    CHECK(near(rot90(tensor({1, 2, 3, 4}, {2, 2}), -1), {3, 1, 4, 2}));
    CHECK(near(fliplr(tensor({1, 2, 3, 4}, {2, 2})), {2, 1, 4, 3}));
    CHECK(near(block_diag({tensor({1, 2}, {1, 2}), tensor({3}, {1, 1})}), {1, 2, 0, 0, 0, 3}));
    CHECK(near(tril_indices(3, 3), {0, 1, 1, 2, 2, 2, 0, 0, 1, 0, 1, 2}));
    CHECK(near(triu_indices(2, 3, 1), {0, 0, 1, 1, 2, 2}));
    auto u = unique_consecutive(tensor({1, 1, 2, 2, 2, 1}));
    CHECK(near(u.values, {1, 2, 1}));
    CHECK(near(u.counts, {2, 3, 1}));
    CHECK(near(u.inverse, {0, 0, 1, 1, 1, 2}));
    CHECK(shape_is(combinations(tensor({1, 2, 3, 4}), 2), {6, 2}));
    CHECK(shape_is(combinations(tensor({1, 2, 3}), 2, true), {6, 2}));
    CHECK(shape_is(cartesian_prod({tensor({1, 2}), tensor({3, 4, 5})}), {6, 2}));
    auto parts = tensor_split(arange(7), 3);
    if (parts.size() != 3 || parts[0]->size() != 3 || parts[2]->size() != 2) return "tensor_split sizes";
    auto at = tensor_split(arange(7), {2, 5}, 0);
    if (at.size() != 3 || at[1]->size() != 3) return "tensor_split indices";
    CHECK(near(masked_scatter(zeros({4}), tensor({0, 1, 0, 1}), tensor({7, 8, 9})), {0, 7, 0, 8}));
    CHECK(near(slice_scatter(zeros({5}), tensor({1, 2}), 0, 1, 5, 2), {0, 1, 0, 2, 0}));
    CHECK(near(diagonal_scatter(zeros({2, 3}), tensor({5, 6}), 1), {0, 5, 0, 0, 0, 6}));
    CHECK(near(heaviside(tensor({-1, 0, 2}), tensor({0.5f})), {0, 0.5f, 1}));
    // P(1, x) = 1 - e^-x and Q = 1 - P
    CHECK(near(gammainc(full({3}, 1.0f), tensor({0.5f, 1.0f, 4.0f})), {1 - std::exp(-0.5f), 1 - std::exp(-1.0f), 1 - std::exp(-4.0f)}, 1e-5f));
    CHECK(near(gammaincc(tensor({3.0f}), tensor({10.0f})), {0.0027693957f}, 1e-6f, 1e-3f));
    CHECK(near(ndtr(tensor({0.0f, 1.0f})), {0.5f, 0.8413447f}));
    CHECK(near(ndtri(tensor({0.975f})), {1.959964f}, 1e-4f));
    CHECK(near(log_ndtr(tensor({-30.0f})), {-454.32109f}, 1e-2f, 1e-4f));
    CHECK(near(polygamma(1, tensor({1.0f})), {1.6449341f}, 1e-4f));
    auto c = cov(tensor({0, 1, 2, 2, 1, 0}, {2, 3}));
    CHECK(near(c, {1, -1, -1, 1}));
    CHECK(near(corrcoef(tensor({0, 1, 2, 0, 2, 4}, {2, 3})), {1, 1, 1, 1}, 1e-5f));
    CHECK(near(vander(tensor({2, 3}), 3), {4, 2, 1, 9, 3, 1}));
    CHECK(near(vander(tensor({2, 3}), 3, true), {1, 2, 4, 1, 3, 9}));
    CHECK(near(inner(tensor({1, 2}), tensor({3, 4})), {11}));
    CHECK(shape_is(atleast_3d(tensor({1, 2})), {1, 2, 1}));
    CHECK(shape_is(column_stack({tensor({1, 2}), tensor({3, 4})}), {2, 2}));
    CHECK(shape_is(dstack({tensor({1, 2}), tensor({3, 4})}), {1, 2, 2}));
    if (!equal(tensor({1, 2}), tensor({1, 2})) || equal(tensor({1, 2}), tensor({1, 3}))) return "equal";
    CHECK(near(renorm(tensor({3, 4, 0.3f, 0.4f}, {2, 2}), 2.0f, 0, 1.0f), {0.6f, 0.8f, 0.3f, 0.4f}, 1e-5f));
    return "";
}

std::string linalg_fft_values() {
    auto a = tensor({4, 1, 0, 1, 3, 1, 0, 1, 2}, {3, 3});
    auto b = input({3, 2});
    auto [P, L, U] = linalg::lu(a);
    CHECK(near(linalg::lu_solve(P, L, U, b), linalg::solve(a, b), 1e-4f));
    {
        auto A = input({2, 3}), B = input({3, 3}), v = input({3});
        CHECK(near(linalg::multi_dot({A, B, v}), mv(matmul(A, B), v), 1e-5f));
    }
    CHECK(shape_is(linalg::multi_dot({input({3}), input({3, 4}), input({4})}), {}));
    CHECK(near(linalg::vector_norm(tensor({-3, 1, 2}), std::numeric_limits<float>::infinity()), {3}));
    CHECK(near(linalg::vector_norm(tensor({0, 1, 2})), {std::sqrt(5.0f)}));
    // tau = 0 everywhere: Q is the identity's first columns
    CHECK(near(linalg::householder_product(input({3, 2}), zeros({2})), {1, 0, 0, 1, 0, 0}));
    auto t = tensor({2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4, 0, 0, 0, 0, 5}, {2, 2, 2, 2});
    CHECK(near(tensordot(linalg::tensorinv(t, 2), t, 2), eye(4)->to_vector(), 1e-5f));
    auto x = input({4, 6});
    CHECK(near(fft::irfftn(fft::rfftn(x, {0, 1}), {0, 1}, 6), x, 1e-4f));
    auto sig = input({8});
    CHECK(near(fft::hfft(fft::ihfft(sig), -1, 8), sig, 1e-4f));
    return "";
}

// ---------------------------------------------------------------------------------------------
// Modules: hooks, navigation, functional_call, containers, new layers, loss modules
// ---------------------------------------------------------------------------------------------

struct TwoLayer : Module {
    Linear fc1{3, 5}, fc2{5, 2};
    TensorPtr forward(const TensorPtr& x) { return fc2.forward(relu(fc1.forward(x))); }
    void visit(ModuleVisitor& v) override {
        v.module("fc1", fc1);
        v.module("fc2", fc2);
    }
};

std::string module_hooks() {
    TwoLayer m;
    auto x = input({4, 3});
    TensorPtr seen;
    auto h = m.get_submodule("fc1").register_forward_hook([&](Module&, const TensorPtr& in, const TensorPtr& out) {
        seen = out->detach();
        return TensorPtr();
    });
    auto y = m.forward(x);
    if (!seen) return "forward hook did not run";
    CHECK(near(seen, linear(x, m.fc1.W, m.fc1.b)));
    // Replacing the output changes the result
    auto zero = m.get_submodule("fc1").register_forward_hook([](Module&, const TensorPtr&, const TensorPtr& out) { return mul_scalar(out, 0.0f); });
    auto y0 = m.forward(x);
    CHECK(near(y0, linear(zeros({4, 5}), m.fc2.W, m.fc2.b)));
    zero.remove();
    zero.remove();  // twice is fine
    CHECK(near(m.forward(x), y));
    h.remove();
    seen = nullptr;
    m.forward(x);
    if (seen) return "removed hook still ran";
    // Grad hook sees d loss / d output and may replace it
    TensorPtr g_seen;
    auto gh = m.get_submodule("fc2").register_grad_hook([&](Module&, const TensorPtr& g) {
        g_seen = g;
        return mul_scalar(g, 2.0f);
    });
    m.zero_grad();
    sum(m.forward(x))->backward();
    if (!g_seen) return "grad hook did not run";
    CHECK(near(g_seen, ones({4, 2})->to_vector()));
    auto doubled = m.fc2.b->grad->to_vector();
    gh.remove();
    m.zero_grad();
    sum(m.forward(x))->backward();
    CHECK(near(m.fc2.b->grad, std::vector<float>{doubled[0] / 2, doubled[1] / 2}));
    // Layers fire hooks through operator() and Sequential
    auto seq = std::make_shared<Sequential>();
    seq->add<ReLU>().add<Tanh>();
    int calls = 0;
    auto sh = seq->get_submodule("1").register_forward_hook([&](Module&, const TensorPtr&, const TensorPtr&) { ++calls; return TensorPtr(); });
    seq->forward(x);
    if (calls != 1) return "Sequential layer hook ran " + std::to_string(calls) + " times";
    m.remove_hooks();
    if (m.get_submodule("fc1").has_hooks()) return "remove_hooks";
    return "";
}

std::string module_navigation() {
    TwoLayer m;
    auto mods = m.named_modules();
    if (mods.size() != 3 || mods[0].first != "" || mods[1].first != "fc1") return "named_modules";
    if (m.named_children().size() != 2) return "named_children";
    if (m.get_tensor("fc2.bias") != m.fc2.b) return "get_tensor";
    CHECK(expect_throw([&] { m.get_submodule("fc3"); }, "unknown submodule"));
    int count = 0;
    m.apply([&](Module&) { ++count; });
    if (count != 3) return "apply";
    // functional_call: replacement weights are used, gradients reach them, the originals come back
    auto x = input({2, 3});
    auto w = leaf_of(input({3, 5}));
    auto original = m.fc1.W;
    auto y = functional_call(m, {{"fc1.weight", w}}, [&] { return m.forward(x); });
    if (m.fc1.W != original) return "functional_call did not restore";
    sum(y)->backward();
    if (!w->grad) return "no gradient for the replacement";
    if (original->grad) return "the original weight got a gradient";
    CHECK(expect_throw([&] { functional_call(m, {{"nope", w}}, [&] { return x; }); }, "unknown name"));
    CHECK(expect_throw([&] { functional_call(m, {{"fc1.weight", input({2, 2})}}, [&] { return x; }); }, "wrong shape"));
    return "";
}

std::string containers() {
    struct Net : Module {
        ModuleDict<Linear> heads;
        ParameterList scales;
        ParameterDict extra;
        Net() {
            heads.emplace("a", 2, 3);
            heads.emplace("b", 2, 4);
            scales.append(ones({3}));
            extra.insert("temp", full({1}, 2.0f));
        }
        void visit(ModuleVisitor& v) override {
            v.module("heads", heads);
            v.module("scales", scales);
            v.module("extra", extra);
        }
    } net;
    std::set<std::string> names;
    for (auto& [n, t] : net.named_parameters()) names.insert(n);
    for (const char* want : {"heads.a.weight", "heads.b.bias", "scales.0", "extra.temp"}) {
        if (!names.count(want)) return std::string("missing ") + want;
    }
    if (net.heads["b"].out_features() != 4 || !net.heads.contains("a") || net.heads.keys().size() != 2) return "ModuleDict access";
    CHECK(expect_throw([&] { net.heads.at("c"); }, "missing key"));
    return "";
}

std::string new_layers() {
    auto x = arange(0, 8)->reshape({1, 8, 1});
    CHECK(near(ChannelShuffle(2).forward(x), {0, 4, 1, 5, 2, 6, 3, 7}));
    auto img = input({1, 2, 4, 4});
    Unfold unfold({2, 2}, {2, 2});
    Fold fold({4, 4}, {2, 2}, {2, 2});
    CHECK(near(fold.forward(unfold.forward(img)), img));  // non-overlapping blocks: an exact round trip
    LazyLinear lazy(7);
    if (!lazy.parameters().empty()) return "LazyLinear has parameters before its first call";
    CHECK(shape_is(lazy.forward(input({2, 5})), {2, 7}));
    if (lazy.parameters().size() != 2) return "LazyLinear parameters";
    RReLU rr;
    rr.eval();
    CHECK(near(rr.forward(tensor({-1.0f, 2.0f})), {-(1.0f / 8 + 1.0f / 3) / 2, 2.0f}));
    rr.train();
    auto r = rr.forward(full({100}, -1.0f))->to_vector();
    for (float v : r) if (v > -1.0f / 8 + 1e-6f || v < -1.0f / 3 - 1e-6f) return "RReLU slope out of range";
    CHECK(near(Hardtanh(-0.5f, 0.5f).forward(tensor({-1, 0.2f, 1})), {-0.5f, 0.2f, 0.5f}));
    CHECK(near(Threshold(0.5f, -1.0f).forward(tensor({0.2f, 0.7f})), {-1.0f, 0.7f}));
    CHECK(near(CELU(2.0f).forward(tensor({1.0f})), {1.0f}));
    auto pix = input({1, 8, 2, 2});
    CHECK(near(PixelUnshuffle(2).forward(PixelShuffle(2).forward(pix)), pix));
    TransformerOptions o;
    o.d_model = 8;
    o.n_heads = 2;
    o.d_ff = 16;
    o.dropout = 0.0f;
    TransformerEncoder enc(o, 2);
    TransformerDecoder dec(o, 1);
    auto mem = enc.forward(input({2, 5, 8}));
    CHECK(shape_is(dec.forward(input({2, 3, 8}), mem), {2, 3, 8}));
    if (enc.layers.size() != 2) return "encoder depth";
    CHECK(near(CosineSimilarity(1).forward(tensor({1, 0}, {1, 2}), tensor({0, 1}, {1, 2})), {0}));
    return "";
}

std::string loss_modules() {
    auto x = input({4, 3}), y = input({4, 3});
    CHECK(near(MSELoss()(x, y), mse_loss(x, y)));
    CHECK(near(L1Loss(Reduction::Sum)(x, y), l1_loss(x, y, Reduction::Sum)));
    CHECK(near(HuberLoss(0.5f)(x, y), huber_loss(x, y, 0.5f)));
    auto logits = input({4, 5});
    auto target = tensor({0, 4, 2, 1});
    CHECK(near(CrossEntropyLoss(nullptr, -100, 0.1f)(logits, target), cross_entropy_loss(logits, target, nullptr, -100, 0.1f)));
    auto probs = softmax(input({4, 5}), -1);
    CHECK(near(CrossEntropyLoss()(logits, probs), soft_cross_entropy_loss(logits, probs)));
    CHECK(near(NLLLoss()(log_softmax(logits, 1), target), nll_loss(log_softmax(logits, 1), target)));
    auto p = sigmoid(x), t = tensor({1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0}, {4, 3});
    CHECK(near(BCELoss()(p, t), binary_cross_entropy(p, t)));
    CHECK(near(BCEWithLogitsLoss()(x, t), binary_cross_entropy_with_logits(x, t)));
    auto negative = input({4, 3}, 2.0f, 3.0f);
    CHECK(near(TripletMarginLoss()(x, y, negative), triplet_margin_loss(x, y, negative)));
    return "";
}

std::string prune_masks() {
    auto w = leaf_of(tensor({0.1f, -2.0f, 0.3f, 4.0f, -0.05f, 1.0f}, {2, 3}));
    auto m = prune::l1_unstructured(w, 0.5f);
    CHECK(near(w, {0, -2.0f, 0, 4.0f, 0, 1.0f}));
    sum(mul(w, w))->backward();
    CHECK(near(w->grad, {0, -4.0f, 0, 8.0f, 0, 2.0f}));
    if (std::fabs(prune::sparsity({w}) - 0.5f) > 1e-6f) return "sparsity";
    // Moving a pruned entry and re-applying zeros it again
    ops::add_inplace(*w, *ones({2, 3}));
    m.reapply();
    CHECK(near(w, {0, -1.0f, 0, 5.0f, 0, 2.0f}));
    auto a = leaf_of(tensor({1, 2, 3, 4})), b = leaf_of(tensor({0.5f, 5, 6, 7}));
    prune::global_unstructured({a, b}, 0.25f);
    CHECK(near(a, {0, 2, 3, 4}));
    CHECK(near(b, {0, 5, 6, 7}));
    auto rows = leaf_of(tensor({1, 1, 3, 3, 0.1f, 0.1f}, {3, 2}));
    prune::ln_structured(rows, 1.0f / 3.0f, 2.0f, 0);
    CHECK(near(rows, {1, 1, 3, 3, 0, 0}));
    return "";
}

// ---------------------------------------------------------------------------------------------
// Quantization
// ---------------------------------------------------------------------------------------------

std::string quant_roundtrip() {
    auto w = input({32, 24});
    auto q8 = QuantizedWeight::quantize(w, QuantType::Int8);
    auto err8 = amax(abs(sub(q8->dequantize(), w)))->item();
    if (err8 > 1.0f / 127.0f) return "int8 error " + std::to_string(err8);
    auto q4 = QuantizedWeight::quantize(w, QuantType::NF4, 64);
    auto err4 = amax(abs(sub(q4->dequantize(), w)))->item();
    if (err4 > 0.2f) return "nf4 error " + std::to_string(err4);
    // Exact representable values survive NF4
    auto exact = tensor({-1.0f, 0.0f, 1.0f, 0.5626170039176941f}, {2, 2});
    CHECK(near(QuantizedWeight::quantize(exact, QuantType::NF4, 4)->dequantize(), exact, 1e-6f));
    if (q4->bytes() >= q8->bytes() || q8->bytes() >= w->size() * 4) return "sizes";
    // Odd element counts pack and unpack
    auto odd = input({3, 5});
    auto qo = QuantizedWeight::quantize(odd, QuantType::NF4, 4);
    CHECK(shape_is(qo->dequantize(), {3, 5}));
    if (has_cuda()) {
        auto qc = QuantizedWeight::quantize(w->to(Device::CUDA), QuantType::NF4, 64);
        CHECK(near(qc->dequantize()->to(Device::CPU), q4->dequantize(), 1e-6f));
        CHECK(near(qc->dequantize(DType::Float16)->to(Device::CPU, DType::Float32), q4->dequantize(), 2e-3f, 2e-3f));
        auto q8c = QuantizedWeight::quantize(w->to(Device::CUDA), QuantType::Int8);
        CHECK(near(q8c->dequantize()->to(Device::CPU), q8->dequantize(), 1e-6f));
    }
    return "";
}

std::string quant_linear() {
    Linear l(6, 4);
    auto x = input({3, 6});
    auto ref = l.forward(x);
    l.quantize(QuantType::Int8);
    if (l.W) return "W not released";
    CHECK(near(l.forward(x), ref, 0.05f, 0.05f));
    // dx flows through the codes; the codes get no gradient
    auto xl = leaf_of(x);
    sum(l.forward(xl))->backward();
    CHECK(near(xl->grad, matmul(ones({3, 4}), transpose(l.weight(), 0, 1)), 1e-4f));
    CHECK(gradcheck([&](const TensorList& in) { return quantized_linear(in[0], l.quant, in[1]); }, {input({2, 6}), input({1, 4})}));
    // In the state dict as buffers; loads back into a quantized twin
    std::set<std::string> names;
    for (auto& [n, t] : l.state_dict()) names.insert(n);
    if (!names.count("weight_q") || !names.count("weight_scale") || names.count("weight")) return "state_dict names";
    Linear twin(6, 4);
    twin.quantize(QuantType::Int8);
    std::unordered_map<std::string, TensorPtr> sd;
    for (auto& [n, t] : l.state_dict()) sd[n] = t;
    twin.load_state_dict(sd);
    CHECK(near(twin.forward(x), l.forward(x)));
    l.dequantize();
    if (!l.W || l.quant) return "dequantize";
    CHECK(near(l.forward(x), ref, 0.05f, 0.05f));
    return "";
}

std::string quant_qlora() {
    manual_seed(3);
    TwoLayer m;
    int n = quantize(m, QuantType::NF4, {}, {"fc2"});
    if (n != 1 || !m.fc1.quant || m.fc2.quant) return "quantize selection";
    add_lora(m, 2, 4.0f, {"fc1"});
    auto params = trainable_parameters(m);
    if (params.size() != 2) return "trainable: " + std::to_string(params.size());
    auto x = input({16, 3}), y = input({16, 2});
    optim::AdamW opt(1e-2f);
    float first = 0, last = 0;
    for (int i = 0; i < 40; ++i) {
        zero_grad(params);
        auto loss = mse_loss(m.forward(x), y);
        loss->backward();
        opt.step(params);
        if (i == 0) first = loss->item();
        last = loss->item();
    }
    if (!(last < first)) return "QLoRA loss did not fall";
    CHECK(expect_throw([&] { m.fc1.merge_lora(); }, "merge into codes"));
    if (model_bytes(m) <= 0) return "model_bytes";
    return "";
}

// ---------------------------------------------------------------------------------------------
// Optimizers and schedules
// ---------------------------------------------------------------------------------------------

template <typename Opt>
std::string minimizes(Opt opt, int steps = 150, float target = 0.05f) {
    manual_seed(1);
    auto w = leaf_of(input({4, 3}, -2.0f, 2.0f));
    auto goal = input({4, 3});
    float first = -1, last = 0;
    for (int i = 0; i < steps; ++i) {
        w->grad = nullptr;
        auto loss = sum(square(sub(w, goal)));
        loss->backward();
        opt.step({w});
        if (first < 0) first = loss->item();
        last = loss->item();
    }
    if (!(last < first * target)) return "loss " + std::to_string(first) + " -> " + std::to_string(last);
    return "";
}

std::string optimizers_research() {
    CHECK(minimizes(optim::LAMB(5e-2f, 0.9f, 0.999f, 1e-6f, 0.0f)));
    CHECK(minimizes(optim::LARS(0.1f, 0.9f, 0.0f, 2e-2f), 300));
    CHECK(minimizes(optim::Adan(5e-2f, 0.98f, 0.92f, 0.99f, 1e-8f, 0.0f)));
    CHECK(minimizes(optim::AdEMAMix(5e-2f, 0.9f, 0.999f, 0.99f, 1.0f, 20), 300));
    CHECK(minimizes(optim::Shampoo(5e-2f, 0.5f, 0.0f, 5), 200));
    CHECK(minimizes(optim::SOAP(5e-2f, 0.9f, 0.95f, 0.0f, 5), 200));
    {
        // SOAP's state survives a save / load: the restored optimizer takes the same next step
        auto w = leaf_of(input({3, 4})), w2 = leaf_of(w->clone()->detach());
        optim::SOAP a(1e-2f, 0.9f, 0.95f, 0.0f, 3), b(1e-2f, 0.9f, 0.95f, 0.0f, 3);
        for (int i = 0; i < 4; ++i) {
            w->grad = nullptr;
            sum(square(w))->backward();
            a.step({w});
        }
        ops::make_contiguous(*w2, *w);
        auto saved = a.state_dict({{"w", w}});
        b.load_state_dict({{"w", w2}}, std::unordered_map<std::string, TensorPtr>(saved.begin(), saved.end()));
        w->grad = nullptr;
        sum(square(w))->backward();
        w2->grad = w->grad->clone();
        a.step({w});
        b.step({w2});
        CHECK(near(w2, w, 1e-6f));
    }
    // Sophia with h = 2 (the true Hessian of this quadratic)
    {
        optim::Sophia opt(5e-2f, 0.9f, 0.99f, 1.0f, 0.0f);
        auto w = leaf_of(input({5}, -2.0f, 2.0f));
        float first = -1, last = 0;
        for (int i = 0; i < 200; ++i) {
            w->grad = nullptr;
            auto loss = sum(square(w));
            loss->backward();
            if (i % 5 == 0) {
                auto g = w->grad;
                w->grad = full({5}, 2.0f);  // stands in for a sampled-label gradient: h ~ g^2 * B
                opt.update_hessian({w}, 1.0f);
                w->grad = g;
            }
            opt.step({w});
            if (first < 0) first = loss->item();
            last = loss->item();
        }
        if (!(last < first * 0.05f)) return "Sophia did not converge";
    }
    // Schedule-free: eval() moves to the average and train() back, exactly
    {
        optim::ScheduleFreeAdamW opt(1e-1f, 0.9f, 0.999f, 5);
        auto w = leaf_of(input({6}));
        for (int i = 0; i < 400; ++i) {
            w->grad = nullptr;
            sum(square(sub_scalar(w, 1.0f)))->backward();
            opt.step({w});
        }
        auto y = w->to_vector();
        opt.eval({w});
        auto x = w->to_vector();
        CHECK(near(x, std::vector<float>(6, 1.0f), 0.15f));
        opt.train({w});
        CHECK(near(w->to_vector(), y, 1e-5f));
        opt.eval({w});
        CHECK(expect_throw([&] { w->grad = ones({6}); opt.step({w}); }, "step in eval mode"));
    }
    return "";
}

std::string schedules_more() {
    optim::WarmupCosineLR wc(1.0f, 10, 110, 0.1f);
    if (std::fabs(wc.lr_at(0) - 0.1f) > 1e-6f || std::fabs(wc.lr_at(9) - 1.0f) > 1e-6f) return "warmup";
    if (std::fabs(wc.lr_at(60) - 0.55f) > 1e-5f || std::fabs(wc.lr_at(500) - 0.1f) > 1e-6f) return "cosine";
    optim::WarmupStableDecayLR wsd(1.0f, 10, 100, 20);
    if (wsd.lr_at(50) != 1.0f || std::fabs(wsd.lr_at(90) - 0.5f) > 1e-6f) return "wsd";
    optim::ChainedScheduler chain({std::make_shared<optim::ConstantLR>(2.0f), std::make_shared<optim::ExponentialLR>(1.0f, 0.5f)});
    if (std::fabs(chain.lr_at(2) - 0.5f) > 1e-6f) return "chained " + std::to_string(chain.lr_at(2));
    return "";
}

// ---------------------------------------------------------------------------------------------
// Distributions
// ---------------------------------------------------------------------------------------------

std::string distributions_more() {
    using namespace distributions;
    auto s = [](float v) { return tensor({v}); };
    // Densities integrate to one
    struct Case {
        std::string name;
        std::shared_ptr<Distribution> d;
        float lo, hi;
    };
    std::vector<Case> cases = {
        {"Weibull", std::make_shared<Weibull>(s(1.5f), s(2.0f)), 0.0f, 15.0f},
        {"Pareto", std::make_shared<Pareto>(s(1.0f), s(3.0f)), 1.0f, 200.0f},
        {"Kumaraswamy", std::make_shared<Kumaraswamy>(s(2.0f), s(3.0f)), 0.0f, 1.0f},
        {"VonMises", std::make_shared<VonMises>(s(0.5f), s(2.0f)), -3.14159265f, 3.14159265f},
        {"FisherSnedecor", std::make_shared<FisherSnedecor>(s(5.0f), s(8.0f)), 0.0f, 60.0f},
        {"RelaxedBernoulli", std::make_shared<RelaxedBernoulli>(1.5f, s(0.3f)), 0.0f, 1.0f},
        {"ContinuousBernoulli", std::make_shared<ContinuousBernoulli>(s(0.8f)), 0.0f, 1.0f},
        {"ContinuousBernoulli(0.5)", std::make_shared<ContinuousBernoulli>(s(0.0f)), 0.0f, 1.0f},
    };
    for (auto& c : cases) {
        float total = integral(*c.d, c.lo, c.hi, 20000);
        if (std::fabs(total - 1.0f) > 2e-2f) return c.name + " integrates to " + std::to_string(total);
    }
    // Sample means match mean()
    manual_seed(5);
    auto check_mean = [](const Distribution& d, float tol, const std::string& name) -> std::string {
        float sample = mean(d.sample({20000}))->item(), exact = d.mean()->item();
        return std::fabs(sample - exact) <= tol * std::max(1.0f, std::fabs(exact)) ? "" : name + " sample mean " + std::to_string(sample) + " vs " + std::to_string(exact);
    };
    CHECK(check_mean(Weibull(s(1.5f), s(2.0f)), 0.03f, "Weibull"));
    CHECK(check_mean(Pareto(s(1.0f), s(4.0f)), 0.03f, "Pareto"));
    CHECK(check_mean(Kumaraswamy(s(2.0f), s(3.0f)), 0.03f, "Kumaraswamy"));
    CHECK(check_mean(NegativeBinomial(s(5.0f), s(0.3f)), 0.05f, "NegativeBinomial"));
    CHECK(check_mean(VonMises(s(0.5f), s(4.0f)), 0.03f, "VonMises"));
    CHECK(check_mean(FisherSnedecor(s(5.0f), s(10.0f)), 0.05f, "FisherSnedecor"));
    // The negative binomial's probabilities add up to one
    {
        NegativeBinomial nb(s(3.0f), s(-0.5f));
        auto lp = nb.log_prob(arange(0, 300));
        if (std::fabs(sum(exp(lp))->item() - 1.0f) > 1e-3f) return "NegativeBinomial pmf";
    }
    // Multinomial counts add up to n, and the pmf of a binomial matches
    {
        Multinomial mn(10, tensor({0.2f, 0.3f, 0.5f}), true);
        auto draws = mn.sample({50});
        CHECK(near(sum(draws, 1, false), std::vector<float>(50, 10.0f)));
        Binomial b(10, s(0.2f), true);
        Multinomial two(10, tensor({0.2f, 0.8f}), true);
        CHECK(near(two.log_prob(tensor({3, 7})), b.log_prob(s(3.0f))->to_vector(), 1e-4f));  // [] against [1]
    }
    // Transformed: Exp of a Normal is a LogNormal
    {
        auto base = std::make_shared<Normal>(s(0.3f), s(0.7f));
        TransformedDistribution td(base, {std::make_shared<ExpTransform>()});
        LogNormal ln(s(0.3f), s(0.7f));
        auto x = tensor({0.5f, 1.0f, 2.5f});
        CHECK(near(td.log_prob(x), ln.log_prob(x), 1e-5f));
        TransformedDistribution affine(std::make_shared<Normal>(s(0.0f), s(1.0f)), {std::make_shared<AffineTransform>(s(2.0f), s(3.0f))});
        CHECK(near(affine.log_prob(x), Normal(s(2.0f), s(3.0f)).log_prob(x), 1e-5f));
        TransformedDistribution squashed(std::make_shared<Normal>(s(0.0f), s(1.0f)), {std::make_shared<TanhTransform>()});
        if (std::fabs(integral(squashed, -1.0f, 1.0f, 20000) - 1.0f) > 2e-2f) return "tanh-squashed normal";
    }
    // A mixture of two normals
    {
        auto comps = std::make_shared<Normal>(tensor({-1.0f, 2.0f}), tensor({0.5f, 1.0f}));
        MixtureSameFamily mix(log(tensor({0.3f, 0.7f})), comps);
        auto x = tensor({0.0f, 1.5f});
        auto manual = log(add(mul_scalar(exp(Normal(s(-1.0f), s(0.5f)).log_prob(x)), 0.3f), mul_scalar(exp(Normal(s(2.0f), s(1.0f)).log_prob(x)), 0.7f)));
        CHECK(near(mix.log_prob(x), manual, 1e-5f));
        CHECK(near(mix.mean(), {0.3f * -1.0f + 0.7f * 2.0f}, 1e-5f));
        CHECK(shape_is(mix.sample({7}), {7}));
    }
    // Independent sums the event dims
    {
        auto n = std::make_shared<Normal>(zeros({2, 3}), ones({2, 3}));
        Independent ind(n, 1);
        CHECK(near(ind.log_prob(zeros({2, 3})), sum(n->log_prob(zeros({2, 3})), -1, false)));
    }
    // Relaxed one-hot: draws on the simplex, density integrates on a 2-simplex
    {
        RelaxedOneHotCategorical r(1.5f, tensor({0.2f, -0.4f}));
        CHECK(near(sum(r.rsample({5}), -1, false), std::vector<float>(5, 1.0f), 1e-5f));
        int n = 4000;
        std::vector<float> ys;
        for (int i = 0; i < n; ++i) {
            float y0 = (i + 0.5f) / n;
            ys.push_back(y0);
            ys.push_back(1.0f - y0);
        }
        auto lp = r.log_prob(tensor(ys, {n, 2}))->to_vector();
        double total = 0;
        for (float v : lp) total += std::exp((double)v) / n;
        if (std::fabs(total - 1.0) > 2e-2) return "RelaxedOneHotCategorical density " + std::to_string(total);
    }
    // Low-rank Gaussian = full one with that covariance
    {
        auto W = input({3, 2}), D = input({3}, 0.5f, 1.0f), loc = input({3});
        auto lr = low_rank_multivariate_normal(loc, W, D);
        auto full_cov = MultivariateNormal::from_covariance(loc, add(matmul(W, transpose(W, 0, 1)), diag_embed(D)));
        auto x = input({3});
        CHECK(near(lr.log_prob(x), full_cov.log_prob(x), 1e-4f));
    }
    // Gradients flow through rsample
    {
        auto scale = leaf_of(s(1.5f)), conc = leaf_of(s(2.0f));
        Weibull w(scale, conc);
        sum(w.rsample({10}))->backward();
        if (!scale->grad || !conc->grad) return "Weibull rsample gradients";
    }
    return "";
}

// ---------------------------------------------------------------------------------------------
// Data, TensorBoard
// ---------------------------------------------------------------------------------------------

std::string data_utilities() {
    auto X = arange(0, 20)->reshape({10, 2});
    auto Y = arange(0, 10);
    auto ds = std::make_shared<TensorDataset>(X, Y);
    auto b = ds->get(3);
    CHECK(near(b.inputs, {6, 7}));
    CHECK(near(b.targets, {3}));
    auto parts = random_split(ds, {0.7, 0.3}, 1);
    if (parts.size() != 2 || parts[0]->size() != 7 || parts[1]->size() != 3) return "random_split sizes";
    std::set<int64_t> seen;
    for (auto& p : parts) for (int64_t i : p->indices()) seen.insert(i);
    if (seen.size() != 10) return "random_split overlap";
    CHECK(expect_throw([&] { random_split(ds, {4, 4}); }, "lengths not adding up"));
    ConcatDataset cat_ds({ds, parts[1]});
    if (cat_ds.size() != 13) return "ConcatDataset size";
    CHECK(near(cat_ds.get(10).targets, {(float)parts[1]->indices()[0]}));
    // Distributed shards: disjoint, together everything, equal sizes
    std::set<int64_t> all;
    size_t per = 0;
    for (int r = 0; r < 3; ++r) {
        auto shard = samplers::distributed(r, 3, true, 4)(10, 0);
        if (r == 0) per = shard.size();
        if (shard.size() != per) return "uneven shards";
        all.insert(shard.begin(), shard.end());
    }
    if (all.size() != 10 || per != 4) return "distributed sampler coverage";
    // Weighted: a zero weight is never drawn; draws follow the weights
    auto draws = samplers::weighted({0.0, 1.0, 3.0}, 4000, true, 2)(3, 0);
    int64_t counts[3] = {0, 0, 0};
    for (int64_t d : draws) counts[d]++;
    if (counts[0] != 0 || std::fabs((double)counts[2] / (double)counts[1] - 3.0) > 0.4) return "weighted sampler";
    auto unique_draws = samplers::weighted({1, 1, 1, 1}, 4, false, 2)(4, 0);
    if (std::set<int64_t>(unique_draws.begin(), unique_draws.end()).size() != 4) return "weighted without replacement";
    // A loader following a sampler
    DataLoader loader(X, Y, 2, false);
    loader.set_sampler([](int64_t, int64_t) { return std::vector<int64_t>{9, 8, 7}; });
    if (loader.num_batches() != 2) return "sampler batches";
    CHECK(near(loader.batch(0).targets, {9, 8}));
    CHECK(expect_throw([&] { loader.set_sampler([](int64_t, int64_t) { return std::vector<int64_t>{11}; }); }, "out of range sampler"));
    return "";
}

std::string tensorboard_file() {
    TempDir dir("tb");
    std::string path;
    {
        SummaryWriter tb(dir.path + "/run");
        tb.add_scalar("loss", 0.5f, 1);
        tb.add_histogram("w", input({100}), 1);
        tb.add_text("note", "hello", 1);
        path = tb.path();
    }
    std::ifstream in(path, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    // Walk the records, checking each length and data checksum
    size_t pos = 0;
    int records = 0;
    while (pos < bytes.size()) {
        if (pos + 12 > bytes.size()) return "truncated header";
        uint64_t len;
        uint32_t len_crc, data_crc;
        std::memcpy(&len, &bytes[pos], 8);
        std::memcpy(&len_crc, &bytes[pos + 8], 4);
        if (len_crc != tensorboard_detail::masked_crc(&bytes[pos], 8)) return "length checksum";
        if (pos + 12 + len + 4 > bytes.size()) return "truncated record";
        std::memcpy(&data_crc, &bytes[pos + 12 + len], 4);
        if (data_crc != tensorboard_detail::masked_crc(&bytes[pos + 12], (size_t)len)) return "data checksum";
        pos += 12 + len + 4;
        ++records;
    }
    if (records != 4) return "records: " + std::to_string(records);
    // CRC-32C of "123456789" is 0xE3069283
    if (tensorboard_detail::crc32c("123456789", 9) != 0xE3069283u) return "crc32c";
    return "";
}

// ---------------------------------------------------------------------------------------------
// Generation, autograd tools, training loop, inspection, state-space layers
// ---------------------------------------------------------------------------------------------

std::string speculative() {
    manual_seed(11);
    ModernTransformer target(tiny_lm(2, 16));
    ModernTransformer draft(tiny_lm(1, 16));
    auto prompt = tensor({1, 4, 2});
    GenerateOptions g;
    g.max_new_tokens = 12;
    g.temperature = 0.0f;
    auto greedy = generate(target, prompt, g);
    SpeculativeOptions o;
    o.max_new_tokens = 12;
    o.temperature = 0.0f;
    o.draft_tokens = 3;
    SpeculativeStats stats;
    auto spec = speculative_generate(target, draft, prompt, o, &stats);
    CHECK(near(spec, greedy));
    if (stats.target_passes >= 12) return "no speedup in target passes: " + std::to_string(stats.target_passes);
    // Draft = target: everything is accepted
    auto self = speculative_generate(target, target, prompt, o, &stats);
    CHECK(near(self, greedy));
    if (stats.accepted != stats.proposed) return "self-draft rejected tokens";
    // Sampling runs and stays in the vocabulary
    o.temperature = 1.0f;
    auto sampled = speculative_generate(target, draft, prompt, o)->to_vector();
    for (float t : sampled) if (t < 0 || t >= 11) return "token out of range";
    if (sampled.size() != 15) return "sampled length " + std::to_string(sampled.size());
    return "";
}

std::string vmap_and_per_sample() {
    auto x = input({5, 3}), w = input({3, 2});
    auto f = [&](const TensorPtr& row) { return tanh(matmul(unsqueeze(row, 0), w)); };
    CHECK(near(autograd::vmap(f, x), unsqueeze(tanh(matmul(x, w)), 1)));
    auto g = autograd::vmap([](const TensorList& a) { return mul(a[0], a[1]); }, {x, tensor({2, 2, 2})}, {0, -1});
    CHECK(near(g, mul_scalar(x, 2.0f)));
    auto wl = leaf_of(w);
    auto y = input({5, 2});
    auto per = autograd::per_sample_grads([&](int64_t i) { return mse_loss(matmul(narrow(x, 0, i, 1), wl), narrow(y, 0, i, 1), Reduction::Sum); }, 5, {wl});
    CHECK(shape_is(per[0], {5, 3, 2}));
    wl->grad = nullptr;
    mse_loss(matmul(x, wl), y, Reduction::Sum)->backward();
    CHECK(near(sum(per[0], 0, false), wl->grad, 1e-4f));
    return "";
}

std::string trainer_loop() {
    TempDir dir("trainer");
    manual_seed(2);
    TwoLayer m;
    auto x = input({32, 3}), y = mul_scalar(sum(x, 1, true), 0.5f);
    auto y2 = cat({y, neg(y)}, 1);
    TrainerConfig cfg;
    cfg.max_steps = 60;
    cfg.grad_accum = 2;
    cfg.clip_norm = 5.0f;
    cfg.log_every = 20;
    cfg.eval_every = 20;
    cfg.checkpoint_path = dir.path + "/ckpt.safetensors";
    cfg.log_dir = dir.path + "/logs";
    cfg.verbose = false;
    optim::AdamW opt(1e-2f);
    Trainer<optim::AdamW> trainer(m, opt, cfg, std::make_shared<optim::WarmupCosineLR>(1e-2f, 5, 60));
    int steps_seen = 0;
    trainer.on_step = [&](int64_t, float) { ++steps_seen; };
    auto loss_fn = [&](int64_t, int64_t micro) { return mse_loss(m.forward(narrow(x, 0, micro * 16, 16)), narrow(y2, 0, micro * 16, 16)); };
    auto eval_fn = [&] { return mse_loss(m.forward(x), y2)->item(); };
    float before = eval_fn();
    auto state = trainer.fit(loss_fn, eval_fn);
    if (state.step != 60 || steps_seen != 60) return "steps";
    if (!(trainer.best_eval() < before * 0.5f)) return "did not learn: " + std::to_string(before) + " -> " + std::to_string(trainer.best_eval());
    if (!std::filesystem::exists(cfg.checkpoint_path) || !std::filesystem::exists(cfg.checkpoint_path + ".best")) return "checkpoints";
    if (!std::filesystem::exists(cfg.log_dir + "/metrics.csv")) return "metrics.csv";
    // A second trainer resumes at step 60 and runs to 80
    TwoLayer m2;
    optim::AdamW opt2(1e-2f);
    cfg.max_steps = 80;
    Trainer<optim::AdamW> again(m2, opt2, cfg);
    auto loss2 = [&](int64_t, int64_t micro) { return mse_loss(m2.forward(narrow(x, 0, micro * 16, 16)), narrow(y2, 0, micro * 16, 16)); };
    int resumed_steps = 0;
    again.on_step = [&](int64_t, float) { ++resumed_steps; };
    auto s2 = again.fit(loss2);
    if (s2.step != 80 || resumed_steps != 20) return "resume: " + std::to_string(s2.step) + ", " + std::to_string(resumed_steps);
    return "";
}

std::string inspect_tools() {
    ModernTransformer model(tiny_lm());
    auto text = summary(model);
    // Blocks are registered as "blocks.0" with no "blocks" module: shown whole, at depth 1, children below
    if (text.find("parameters:") == std::string::npos || text.find("\nblocks.0 ") == std::string::npos || text.find("\n  attn ") == std::string::npos) {
        return "summary text:\n" + text;
    }
    std::string attn;
    for (auto& [name, mm] : model.named_modules()) {
        if (name.size() >= 5 && name.compare(name.size() - 5, 5, ".attn") == 0) {
            attn = name;
            break;
        }
    }
    if (attn.empty()) return "no attention module found";
    auto ids = tensor({1, 2, 3, 4}, {1, 4});
    TensorPtr clean;
    {
        ActivationCache cache(model, {attn});
        clean = model.forward(ids);
        if (!cache.contains(attn)) return "cache missed " + attn;
        CHECK(shape_is(cache[attn], {1, 4, 16}));
        auto corrupted_ids = tensor({5, 6, 7, 8}, {1, 4});
        auto stored = cache[attn];
        // Patching the clean activation into a corrupted run changes its output
        auto base = model.forward(corrupted_ids);
        auto h = patch_with(model, attn, stored);
        auto patched = model.forward(corrupted_ids);
        h.remove();
        if (near(patched, base, 1e-6f).empty()) return "patching had no effect";
    }
    if (model.get_submodule(attn).has_hooks()) return "cache left hooks behind";
    auto h = zero_ablate(model, attn);
    auto ablated = model.forward(ids);
    h.remove();
    if (near(ablated, clean, 1e-6f).empty()) return "ablation had no effect";
    CHECK(near(model.forward(ids), clean));
    return "";
}

std::string ssm_layers() {
    // The parallel scan equals the sequential recurrence
    auto a = input({2, 7, 3}, 0.2f, 0.9f), b = input({2, 7, 3}), h0 = input({2, 3});
    auto scan = linear_scan(a, b, 1, h0)->to_vector();
    auto av = a->to_vector(), bv = b->to_vector(), hv = h0->to_vector();
    for (int n = 0; n < 2; ++n)
        for (int c = 0; c < 3; ++c) {
            float h = hv[(size_t)(n * 3 + c)];
            for (int t = 0; t < 7; ++t) {
                size_t i = (size_t)((n * 7 + t) * 3 + c);
                h = av[i] * h + bv[i];
                if (std::fabs(scan[i] - h) > 1e-5f) return "scan mismatch at t=" + std::to_string(t);
            }
        }
    CHECK(gradcheck([](const TensorList& x) { return linear_scan(x[0], x[1], 1); }, {input({1, 5, 2}, 0.2f, 0.9f), input({1, 5, 2})}));
    CHECK(gradcheck([](const TensorList& x) { return causal_depthwise_conv1d(x[0], x[1], x[2]); }, {input({1, 5, 3}), input({3, 2}), input({3})}));
    // Causality: changing step 3 leaves steps 0..2 alone
    MambaBlock mamba(8, 4);
    auto x = input({1, 6, 8});
    auto y = mamba.forward(x);
    CHECK(shape_is(y, {1, 6, 8}));
    auto x2 = x->clone()->detach();
    x2->data_ptr<float>()[3 * 8] += 1.0f;
    auto y2 = mamba.forward(x2);
    CHECK(near(narrow(y2, 1, 0, 3), narrow(y, 1, 0, 3)));
    sum(y)->backward();
    for (auto& [name, p] : mamba.named_parameters()) {
        if (!p->grad) return "no gradient for " + name;
    }
    MinGRU gru(3, 4);
    CHECK(shape_is(gru.forward(input({2, 5, 3})), {2, 5, 4}));
    return "";
}

// ---------------------------------------------------------------------------------------------
// Objectives, metrics, diffusion
// ---------------------------------------------------------------------------------------------

std::string objectives_values() {
    // Policy = reference: the DPO margin is 0 and the loss is log 2
    auto c = leaf_of(tensor({-3.0f, -5.0f})), r = leaf_of(tensor({-4.0f, -2.0f}));
    auto out = dpo_loss(c, r, c->detach(), r->detach(), 0.1f);
    CHECK(near(out.loss, {std::log(2.0f)}, 1e-6f));
    out.loss->backward();
    // Raising the chosen log-prob lowers the loss: d loss / d chosen < 0, d loss / d rejected > 0
    if (!(c->grad->to_vector()[0] < 0 && r->grad->to_vector()[0] > 0)) return "DPO gradient signs";
    auto ipo = dpo_loss(c, r, c->detach(), r->detach(), 0.5f, PreferenceType::IPO);
    CHECK(near(ipo.loss, {1.0f}, 1e-6f));  // (0 - 1 / (2 * 0.5))^2
    auto simpo = simpo_loss(tensor({-1.0f}), tensor({-2.0f}), 2.0f, 0.5f);
    CHECK(near(simpo.loss, {-std::log(1.0f / (1.0f + std::exp(-1.5f)))}, 1e-5f));
    if (simpo.accuracy != 1.0f) return "SimPO accuracy";
    // Sequence log-probs: uniform logits give -log V per counted token
    auto logits = zeros({2, 3, 4});
    auto targets = tensor({0, 1, 2, 3, 0, 1}, {2, 3});
    auto mask = tensor({1, 1, 0, 1, 0, 0}, {2, 3});
    CHECK(near(sequence_log_probs(logits, targets, mask), {-2 * std::log(4.0f), -std::log(4.0f)}, 1e-5f));
    CHECK(near(sequence_log_probs(logits, targets, mask, true), {-std::log(4.0f), -std::log(4.0f)}, 1e-5f));
    CHECK(gradcheck([&](const TensorList& x) { return sequence_log_probs(x[0], targets, mask); }, {input({2, 3, 4})}));
    // KL estimators
    auto lp = tensor({-1.0f, -2.0f}), ref = tensor({-1.5f, -1.0f});
    for (float k : token_kl(lp, ref)->to_vector()) if (k < 0) return "k3 negative";
    CHECK(near(token_kl(lp, lp), {0, 0}));
    CHECK(near(kl_from_logits(tensor({1, 2, 3}, {1, 3}), tensor({1, 2, 3}, {1, 3})), {0}, 1e-6f));
    CHECK(near(entropy_from_logits(zeros({1, 4})), {std::log(4.0f)}, 1e-6f));
    // PPO at ratio 1 is -mean(A); clipping stops the gradient past 1 + clip for positive advantages
    auto adv = tensor({1.0f, -2.0f});
    auto logp = leaf_of(tensor({-1.0f, -1.0f}));
    CHECK(near(ppo_clip_loss(logp, logp->detach(), adv), {0.5f}, 1e-6f));
    auto far = leaf_of(tensor({0.0f}));
    ppo_clip_loss(far, tensor({-1.0f}), tensor({1.0f}))->backward();  // ratio e > 1.2
    CHECK(near(far->grad, {0.0f}));
    auto a = grpo_advantages(tensor({1, 2, 3, 5, 5, 5}, {2, 3}));
    CHECK(near(a, {-1, 0, 1, 0, 0, 0}, 1e-4f));  // sample std, as in TRL
    // InfoNCE / CLIP: matching pairs score lower than shuffled ones
    auto q = input({6, 8});
    auto matched = info_nce_loss(q, q, 0.1f)->item();
    auto shuffled = info_nce_loss(q, flip(q, {0}), 0.1f)->item();
    if (!(matched < shuffled)) return "InfoNCE does not prefer matches";
    CHECK(gradcheck([](const TensorList& x) { return clip_loss(x[0], x[1], x[2]); }, {input({4, 3}), input({4, 3}), input({1}, 1.0f, 2.0f)}));
    return "";
}

std::string metrics_values() {
    auto logits = tensor({0.1f, 0.9f, 0.0f, 0.8f, 0.1f, 0.1f, 0.2f, 0.3f, 0.5f, 0.6f, 0.3f, 0.1f}, {4, 3});
    auto labels = tensor({1, 0, 1, 1});
    if (std::fabs(metrics::accuracy(logits, labels) - 0.5f) > 1e-6f) return "accuracy";
    if (std::fabs(metrics::accuracy(logits, labels, 2) - 1.0f) > 1e-6f) return "top-2";
    auto cm = metrics::confusion_matrix(logits, labels, 3);
    if (cm[1][1] != 1 || cm[1][2] != 1 || cm[1][0] != 1 || cm[0][0] != 1) return "confusion matrix";
    auto s = metrics::precision_recall_f1(logits, labels, 3);
    if (std::fabs(s.micro_f1 - 0.5f) > 1e-6f) return "micro f1";
    // class 0: p = 1/2, r = 1 -> f1 2/3; class 1: p = 1, r = 1/3 -> f1 1/2; class 2: 0
    if (std::fabs(s.macro_f1 - (2.0f / 3 + 0.5f) / 3) > 1e-5f) return "macro f1 " + std::to_string(s.macro_f1);
    // AUROC: perfect ranking, reversed, and with a tie
    if (metrics::auroc(tensor({0.1f, 0.4f, 0.8f, 0.9f}), tensor({0, 0, 1, 1})) != 1.0f) return "auroc perfect";
    if (metrics::auroc(tensor({0.9f, 0.1f}), tensor({0, 1})) != 0.0f) return "auroc reversed";
    if (std::fabs(metrics::auroc(tensor({0.5f, 0.5f, 0.1f}), tensor({1, 0, 0})) - 0.75f) > 1e-6f) return "auroc tie";
    // Calibrated by construction: confidence 1 and always right
    if (metrics::expected_calibration_error(tensor({1, 0, 0, 1}, {2, 2}), tensor({0, 1})) > 1e-6f) return "ece";
    return "";
}

std::string diffusion_schedule() {
    for (auto sched : {BetaSchedule::Linear, BetaSchedule::Cosine, BetaSchedule::ScaledLinear}) {
        NoiseScheduler s(100, sched);
        for (size_t i = 1; i < s.alphas_cumprod.size(); ++i) {
            if (!(s.alphas_cumprod[i] < s.alphas_cumprod[i - 1])) return "alphas_cumprod not decreasing";
        }
        if (!(s.alphas_cumprod.back() < 0.6)) return "too little noise at the last step";
    }
    // Each prediction type's target is turned back into the true x0 and noise
    auto x0 = input({3, 4}), noise = input({3, 4});
    auto t = tensor({40, 40, 40});
    for (auto p : {Prediction::Epsilon, Prediction::Velocity, Prediction::Sample}) {
        NoiseScheduler s(100, BetaSchedule::Cosine, p);
        auto xt = s.add_noise(x0, noise, t);
        auto [x0_hat, eps_hat] = s.split_prediction(s.target(x0, noise, t), xt, 40);
        CHECK(near(x0_hat, x0, 1e-4f));
        CHECK(near(eps_hat, noise, 1e-4f));
    }
    // An oracle that knows x0 makes DDIM and DDPM land on x0
    NoiseScheduler s(200, BetaSchedule::Linear);
    auto goal = tensor({0.5f, -0.25f, 0.75f}, {1, 3});
    auto oracle = [&](const TensorPtr& xt, const TensorPtr& tt) {
        double a = s.alphas_cumprod[(size_t)tt->to_vector()[0]];
        return div_scalar(sub(xt, mul_scalar(goal, (float)std::sqrt(a))), (float)std::sqrt(1.0 - a));
    };
    CHECK(near(s.sample(oracle, {1, 3}, 20), goal, 1e-4f));
    CHECK(near(s.sample(oracle, {1, 3}, 0, Device::CPU, true), goal, 1e-3f));
    CHECK(shape_is(timestep_embedding(tensor({0, 5, 9}), 7), {3, 7}));
    CHECK(near(narrow(timestep_embedding(tensor({0}), 6), 1, 0, 3), {1, 1, 1}));
    return "";
}

std::string init_more() {
    auto w = zeros({4, 9});
    init::orthogonal_(w, 2.0f);
    CHECK(near(matmul(w, transpose(w, 0, 1)), mul_scalar(eye(4), 4.0f)->to_vector(), 1e-5f));  // rows orthogonal, norm 2
    auto tall = zeros({9, 4});
    init::orthogonal_(tall);
    CHECK(near(matmul(transpose(tall, 0, 1), tall), eye(4), 1e-5f));
    // A dirac-initialized convolution is the identity
    auto k = zeros({3, 3, 3, 3});
    init::dirac_(k);
    auto x = input({2, 3, 5, 5});
    CHECK(near(conv2d(x, k, 1, 1), x, 1e-6f));
    auto s = zeros({10, 6});
    init::sparse_(s, 0.3f);
    auto v = s->to_vector();
    for (int c = 0; c < 6; ++c) {
        int zeros_in_col = 0;
        for (int r = 0; r < 10; ++r) zeros_in_col += v[(size_t)(r * 6 + c)] == 0.0f;
        if (zeros_in_col < 3) return "sparse_ column " + std::to_string(c);
    }
    if (std::fabs(init::calculate_gain("tanh") - 5.0f / 3.0f) > 1e-6f || std::fabs(init::calculate_gain("leaky_relu", 0.2f) - std::sqrt(2.0f / 1.04f)) > 1e-6f) return "calculate_gain";
    CHECK(expect_throw([] { init::calculate_gain("swish"); }, "unknown nonlinearity"));
    return "";
}

std::string decoding_controls() {
    std::vector<float> l = {1.0f, 3.0f, 2.0f, 0.0f};
    GenerateOptions o;
    o.temperature = 0.0f;
    // logit_bias can ban the favourite
    o.logit_bias = {{1, -std::numeric_limits<float>::infinity()}};
    if (sample_logits(l.data(), 4, o, {}, 0.5) != 2) return "logit_bias";
    o.logit_bias.clear();
    // Frequency penalty counts generated tokens only: token 1 in the prompt is not penalized
    o.frequency_penalty = 1.5f;
    if (sample_logits(l.data(), 4, o, {1, 1}, 0.5, 2) != 1) return "penalized the prompt";
    if (sample_logits(l.data(), 4, o, {0, 1}, 0.5, 1) != 2) return "frequency penalty";  // 3 - 1.5 < 2
    o.frequency_penalty = 0.0f;
    o.presence_penalty = 0.5f;
    if (sample_logits(l.data(), 4, o, {1}, 0.5) != 1) return "presence penalty too strong";  // 2.5 > 2
    o.presence_penalty = 0.0f;
    // no_repeat_ngram: "2 1" already occurred, the row ends in 2, so 1 is banned
    o.no_repeat_ngram_size = 2;
    if (sample_logits(l.data(), 4, o, {2, 1, 0, 2}, 0.5) != 2) return "no_repeat_ngram";
    if (sample_logits(l.data(), 4, o, {2, 1, 0, 3}, 0.5) != 1) return "no_repeat_ngram over-banned";
    o.no_repeat_ngram_size = 0;
    // A processor that allows only even tokens (standing in for a grammar mask)
    o.logits_processor = [](int64_t, const std::vector<int64_t>&, std::vector<float>& logits) {
        for (size_t t = 1; t < logits.size(); t += 2) logits[t] = -std::numeric_limits<float>::infinity();
    };
    if (sample_logits(l.data(), 4, o, {}, 0.5) != 2) return "logits_processor";
    // Stop sequences end generation after the sequence, in a real model
    manual_seed(4);
    ModernTransformer model(tiny_lm());
    GenerateOptions g;
    g.temperature = 0.0f;
    g.max_new_tokens = 8;
    auto full_out = generate(model, tensor({1, 2, 3}), g)->to_vector();
    g.stop_sequences = {{(int64_t)full_out[3], (int64_t)full_out[4]}};
    auto stopped = generate(model, tensor({1, 2, 3}), g)->to_vector();
    if (stopped.size() != 5) return "stop sequence: length " + std::to_string(stopped.size());
    CHECK(near(stopped, std::vector<float>(full_out.begin(), full_out.begin() + 5), 0.0f));
    return "";
}

std::string batched_generation() {
    manual_seed(12);
    ModernTransformer model(tiny_lm());
    // Greedy: every row of a left-padded batch equals generating that prompt alone
    std::vector<std::vector<int64_t>> prompts = {{1, 2, 3, 4, 5}, {6}, {7, 8}};
    GenerateOptions g;
    g.temperature = 0.0f;
    g.max_new_tokens = 7;
    auto batch = generate_batch(model, prompts, g);
    if (batch.size() != 3) return "rows";
    for (size_t i = 0; i < prompts.size(); ++i) {
        auto alone = generate(model, tensor(std::vector<float>(prompts[i].begin(), prompts[i].end())), g)->to_vector();
        if (batch[i].size() != alone.size()) return "row " + std::to_string(i) + " length";
        for (size_t t = 0; t < alone.size(); ++t) {
            if (batch[i][t] != (int64_t)alone[t]) return "row " + std::to_string(i) + " differs at " + std::to_string(t);
        }
    }
    // A row that hits eos stops; the others go on
    g.eos = {batch[1][1]};
    auto stopped = generate_batch(model, prompts, g);
    if (stopped[1].size() != 2) return "eos row length " + std::to_string(stopped[1].size());
    for (size_t i = 0; i < prompts.size(); ++i) {
        // Each row is the unstopped one cut just after its first generated eos
        auto expected = batch[i];
        auto first = std::find(expected.begin() + (std::ptrdiff_t)prompts[i].size(), expected.end(), g.eos[0]);
        if (first != expected.end()) expected.erase(first + 1, expected.end());
        if (stopped[i] != expected) return "row " + std::to_string(i) + " after eos";
    }
    // Sampling stays in the vocabulary
    GenerateOptions s;
    s.max_new_tokens = 5;
    for (const auto& row : generate_batch(model, prompts, s))
        for (int64_t t : row) if (t < 0 || t >= 11) return "token out of range";
    CHECK(expect_throw([&] { generate_batch(model, {{1}, {}}, s); }, "empty prompt"));
    return "";
}

std::string train_utilities() {
    TwoLayer m;
    if (freeze(m, {"fc1."}) != 2 || m.fc1.W->requires_grad || !m.fc2.W->requires_grad) return "freeze";
    if (count_parameters(m, true) != 5 * 2 + 2) return "count_parameters trainable";
    unfreeze(m);
    if (count_parameters(m) != 3 * 5 + 5 + 5 * 2 + 2) return "count_parameters";
    // Linear biases are [1, out]: 2-D, so they go by name
    auto [decay, no_decay] = decay_groups(m, {"bias"});
    if (decay.size() != 2 || no_decay.size() != 2) return "decay_groups";
    // Gradient norms
    auto x = input({4, 3});
    sum(m.forward(x))->backward();
    auto norms = grad_norms(m);
    if (norms.size() != 4 || norms[0].second < norms[3].second) return "grad_norms order";
    double sq = 0;
    for (auto& [n, v] : norms) sq += (double)v * v;
    if (std::fabs(global_grad_norm(m.parameters()) - (float)std::sqrt(sq)) > 1e-4f) return "global_grad_norm";
    // SAM: first_step moves by exactly rho, second_step restores before stepping
    {
        auto w = leaf_of(tensor({3.0f, 4.0f}));
        optim::SGD sgd(0.1f);
        SAM<optim::SGD> sam(sgd, 0.5f);
        sum(square(w))->backward();  // g = (6, 8), |g| = 10
        sam.first_step({w});
        CHECK(near(w, {3.3f, 4.4f}, 1e-5f));
        w->grad = nullptr;
        sum(square(w))->backward();  // g at the perturbed point = (6.6, 8.8)
        sam.second_step({w});
        CHECK(near(w, {3.0f - 0.66f, 4.0f - 0.88f}, 1e-5f));
    }
    // Spectral norm (the existing module in layers.h): the normalized matrix has largest singular value 1
    {
        auto W = tensor({3, 0, 0, 0, 1, 0}, {2, 3});  // singular values: 3 and 1
        SpectralNorm sn(2, 20);
        CHECK(near(sn.forward(W), {1, 0, 0, 0, 1.0f / 3.0f, 0}, 1e-4f));
    }
    // LR finder: restores the weights and suggests a rate below the divergence point
    {
        TwoLayer net;
        auto before = net.fc1.W->to_vector();
        auto y = input({4, 2});
        optim::SGD sgd(1e-3f);
        auto found = lr_find(net, [&](float lr) {
            sgd.lr = lr;
            zero_grad(net.parameters());
            auto loss = mse_loss(net.forward(x), y);
            loss->backward();
            sgd.step(net.parameters());
            return loss->item();
        }, 1e-5f, 100.0f, 60);
        CHECK(near(net.fc1.W, before, 0.0f));
        if (found.lrs.size() < 10 || !(found.suggestion > 1e-5f && found.suggestion < 100.0f)) return "lr_find suggestion";
    }
    return "";
}

std::string merging() {
    using merge::StateDict;  // hand-made state dicts: every expected value is worked out by hand
    StateDict base{{"w", zeros({4})}}, m1{{"w", tensor({1, -2, 0.1f, 3})}}, m2{{"w", tensor({2, 1, -0.1f, -1})}};
    CHECK(near(merge::average({m1, m2})["w"], {1.5f, -0.5f, 0, 1}));
    CHECK(near(merge::average({m1, m2}, {3, 1})["w"], {1.25f, -1.25f, 0.05f, 2}));
    CHECK(near(merge::task_arithmetic(base, {m1, m2}, 0.5f)["w"], {1.5f, -0.5f, 0, 1}));
    CHECK(near(merge::ties(base, {m1, m2}, 1.0f)["w"], {1.5f, -2, -0.1f, 3}));
    // density 0.5: m1 keeps (-2, 3); m2 keeps 2 and the first of its two tied 1s
    CHECK(near(merge::ties(base, {m1, m2}, 0.5f)["w"], {2, -2, 0, 3}));
    CHECK(near(merge::dare(base, {m1}, 0.0f)["w"], m1["w"]));
    auto kept = merge::dare(base, {m1}, 0.5f, 1.0f, 7)["w"]->to_vector();
    auto orig = m1["w"]->to_vector();
    for (size_t i = 0; i < 4; ++i) {
        if (kept[i] != 0.0f && std::fabs(kept[i] - 2 * orig[i]) > 1e-6f) return "dare rescaling";
    }
    StateDict a{{"w", tensor({1, 0})}}, b{{"w", tensor({0, 1})}};
    CHECK(near(merge::slerp(a, b, 0.5f)["w"], {0.70710678f, 0.70710678f}, 1e-6f));
    CHECK(near(merge::slerp(a, b, 0.0f)["w"], {1, 0}, 1e-6f));
    CHECK(expect_throw([&] { merge::average({a, StateDict{{"w", zeros({3})}}}); }, "shape mismatch"));
    // On real modules: merging a model with itself changes nothing
    TwoLayer x, y;
    auto sx = merge::snapshot(x);
    merge::load(y, merge::slerp(sx, sx, 0.3f));
    CHECK(near(y.fc1.W, x.fc1.W, 1e-6f));
    return "";
}

std::string distillation() {
    auto logits = input({3, 5});
    CHECK(near(distillation_loss(logits, logits), {0}, 1e-6f));
    auto labels = tensor({0, 3, 1});
    CHECK(near(distillation_loss(logits, input({3, 5}), 2.0f, labels, 0.0f), cross_entropy_loss(logits, labels), 1e-6f));
    auto teacher = input({3, 5});
    CHECK(gradcheck([&](const TensorList& x) { return distillation_loss(x[0], teacher, 3.0f, labels, 0.7f); }, {input({3, 5})}));
    auto teacher3 = input({2, 3, 5});
    CHECK(gradcheck([&](const TensorList& x) { return distillation_loss(x[0], teacher3, 1.0f, nullptr, 1.0f, true); }, {input({2, 3, 5})}));
    return "";
}

std::string sequences_distances() {
    auto padded = pad_sequence({tensor({1, 2, 3}), tensor({4})});
    CHECK(near(padded, {1, 2, 3, 4, 0, 0}));
    CHECK(near(pad_sequence({tensor({1, 2, 3}), tensor({4})}, true, -1.0f, true), {1, 2, 3, -1, -1, 4}));
    CHECK(shape_is(pad_sequence({input({2, 4}), input({5, 4})}, false), {5, 2, 4}));
    CHECK(near(length_mask({3, 1}), {1, 1, 1, 1, 0, 0}));
    CHECK(near(length_mask({3, 1}, 4, true), {0, 1, 1, 1, 0, 0, 0, 1}));
    auto x = input({4, 3});
    auto full_d = cdist(x, x)->to_vector();
    std::vector<float> upper;
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j) upper.push_back(full_d[(size_t)(i * 4 + j)]);
    CHECK(near(pdist(x), upper, 1e-5f));
    // p = 3 for the gradient check: |d|^p is smooth there, while p = 1.5 has an unbounded second derivative
    // at d = 0, which random rows can come close to (finite differences then go wrong, not the gradient)
    CHECK(gradcheck([](const TensorList& in) { return pdist(in[0], 3.0f); }, {input({4, 3})}));
    auto full_15 = cdist(x, x, 1.5f)->to_vector();
    CHECK(near(pdist(x, 1.5f), std::vector<float>{full_15[1], full_15[2], full_15[3], full_15[6], full_15[7], full_15[11]}, 1e-5f));
    return "";
}

std::string interpretability() {
    manual_seed(9);
    // Data on a few directions: a TopK SAE learns to reconstruct it
    auto dirs = input({6, 16}, -1.0f, 1.0f);
    auto codes = relu(input({256, 6}, -0.5f, 1.0f));
    auto data = matmul(codes, dirs);
    SparseAutoencoder sae(16, 32, 4);
    optim::Adam opt(1e-2f);
    float first = 0, last = 0;
    for (int i = 0; i < 200; ++i) {
        sae.zero_grad();
        auto out = sae.forward(data);
        out.loss->backward();
        opt.step(sae.parameters());
        sae.normalize_decoder();
        if (i == 0) first = out.loss->item();
        last = out.loss->item();
        if (out.l0 > 4.0f + 1e-6f) return "TopK SAE: l0 " + std::to_string(out.l0);
    }
    if (!(last < first * 0.3f)) return "SAE did not learn: " + std::to_string(first) + " -> " + std::to_string(last);
    if (!(sae.explained_variance(data) > 0.7f)) return "SAE explained variance";
    CHECK(near(norm(sae.W_dec, 2.0f, 1, false), std::vector<float>(32, 1.0f), 1e-4f));
    SparseAutoencoder relu_sae(16, 32, 0, 0.1f);
    auto ro = relu_sae.forward(data);
    if (!(ro.loss->item() > ro.mse->item())) return "ReLU SAE has no L1 term";
    // Logit lens: reading the last block gives the model's own logits
    ModernTransformer model(tiny_lm());
    auto ids = tensor({1, 2, 3, 4}, {1, 4});
    auto lens = logit_lens(model, ids);
    if (lens.size() != 2) return "logit lens layers";
    CHECK(near(lens.back(), model.forward(ids), 1e-5f));
    if (model.blocks[0]->has_hooks()) return "logit lens left hooks";
    // A linear probe separates linearly separable classes
    auto feats = input({60, 4});
    auto fv = feats->to_vector();
    std::vector<float> lab;
    for (int i = 0; i < 60; ++i) lab.push_back(fv[(size_t)(i * 4)] + fv[(size_t)(i * 4 + 2)] > 0 ? 1.0f : 0.0f);
    auto probe = train_linear_probe(feats, tensor(lab), 2, 400, 5e-2f, 0.0f);
    if (probe.train_accuracy < 0.95f) return "probe accuracy " + std::to_string(probe.train_accuracy);
    return "";
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// The older API, now thin layers over the newer ops
// ---------------------------------------------------------------------------------------------

std::string legacy_api() {
    // mse and cross_entropy: scalars, and the target gets its gradient too (the older kernels gave it none)
    auto p = leaf_of(tensor({0.2f, 0.7f, 0.1f, 0.5f}, {2, 2}));
    auto t = leaf_of(tensor({0.0f, 1.0f, 1.0f, 0.0f}, {2, 2}));
    auto l = mse(p, t);
    CHECK(shape_is(l, {}));
    CHECK(scalar(l, (0.04f + 0.09f + 0.81f + 0.25f) / 4.0f));
    l->backward();
    if (!t->grad) return "mse: no gradient for the target";
    CHECK(near(t->grad, {-0.1f, 0.15f, 0.45f, -0.25f}));
    CHECK(near(p->grad, {0.1f, -0.15f, -0.45f, 0.25f}));
    t->grad = nullptr;
    auto ce = cross_entropy(p, t);
    CHECK(scalar(ce, -(std::log(0.7f) + std::log(0.1f)) / 2.0f, 1e-5f));
    ce->backward();
    if (!t->grad) return "cross_entropy: no gradient for the target";
    CHECK(near(t->grad, {-std::log(0.2f) / 2, -std::log(0.7f) / 2, -std::log(0.1f) / 2, -std::log(0.5f) / 2}, 1e-5f));
    CHECK(scalar(mae(tensor({1, 2}, {2}), tensor({0, 4}, {2})), 1.5f));
    CHECK(near(mse(p->to(Device::CPU, DType::Float16), t), {mse(p, t)->item()}, 1e-3f));

    // concat: rows (axis 0) and columns (axis 1) of the last two dimensions
    auto x = input({2, 3, 4}), y = input({2, 1, 4}), z = input({2, 3, 2});
    CHECK(near(concat(x, y, 0), cat({x, y}, 1)));
    CHECK(near(concat(x, z, 1), cat({x, z}, 2)));
    CHECK(gradcheck([](const TensorList& in) { return concat(in[0], in[1], 1); }, {input({2, 3}), input({2, 2})}));
    CHECK(expect_throw([&] { concat(x, z, 0); }, "mismatched columns"));

    // Adam is AdamW, SGD is optim::SGD; an SGD checkpoint without a step count keeps its momentum
    static_assert(std::is_same<Adam, optim::AdamW>::value, "Adam is AdamW");
    static_assert(std::is_same<SGD, optim::SGD>::value, "SGD is optim::SGD");
    auto w = leaf_of(tensor({1.0f, 2.0f}, {2}));
    SGD sgd(0.1f, 0.9f);
    sgd.load_state_dict({{"w", w}}, std::unordered_map<std::string, TensorPtr>{{"w.momentum_buffer", tensor({1.0f, -1.0f}, {2})}});
    w->grad = tensor({0.5f, 0.5f}, {2});
    sgd.step(w);
    CHECK(near(w, {1.0f - 0.1f * 1.4f, 2.0f + 0.1f * 0.4f}));
    return "";
}

// ---------------------------------------------------------------------------------------------
// Activation checkpointing per block, and per-head query / key norms (Qwen3)
// ---------------------------------------------------------------------------------------------

std::string checkpointing_qk_norm() {
    // checkpoint_blocks: the same loss and gradients, from recomputed activations
    auto c = tiny_lm(3);
    ModernTransformer plain(c);
    c.checkpoint_blocks = true;
    ModernTransformer saved(c);
    std::unordered_map<std::string, TensorPtr> sd;
    for (auto& [n, t] : plain.state_dict()) sd[n] = t;
    saved.load_state_dict(sd);
    auto ids = tensor({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2}, {2, 6}), targets = tensor({2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3}, {2, 6});
    auto a = plain.loss(ids, targets), b = saved.loss(ids, targets);
    CHECK(near(b, {a->item()}, 1e-6f));
    a->backward();
    b->backward();
    auto pa = plain.named_parameters(), pb = saved.named_parameters();
    if (pa.size() != pb.size()) return "parameter lists differ";
    for (size_t i = 0; i < pa.size(); ++i) {
        if (!pb[i].second->grad) return "checkpointed model: no gradient for " + pb[i].first;
        std::string err = near(pb[i].second->grad, pa[i].second->grad->to_vector(), 1e-5f, 1e-4f);
        if (!err.empty()) return "checkpointed gradient of " + pa[i].first + ": " + err;
    }
    {
        NoGradGuard ng;  // without gradients nothing is checkpointed
        CHECK(near(saved.forward(ids), plain.forward(ids)->to_vector()));
    }

    // qk_norm: norms of head_dim in each block, saved as Qwen3 in Hugging Face's head layout, loaded back
    auto q = tiny_lm(2);
    q.qk_norm = true;
    ModernTransformer m(q);
    auto& attn = m.blocks[0]->attn;
    if (!attn.q_norm || attn.q_norm->gamma->shape != std::vector<int64_t>{4}) return "q_norm shape";
    bool named = false;
    for (auto& [n, t] : m.named_parameters()) named = named || n == "blocks.0.attn.k_norm.gamma";
    if (!named) return "k_norm is not a named parameter";
    for (auto& blk : m.blocks) {
        for (int64_t k = 0; k < 4; ++k) {
            blk->attn.q_norm->gamma->data_ptr<float>()[k] = 1.0f + 0.1f * (float)k;
            blk->attn.k_norm->gamma->data_ptr<float>()[k] = 0.5f + 0.2f * (float)k;
        }
    }
    TempDir dir("qwen3");
    save_llama(m, dir.path);
    auto file = io::load_safetensors(dir.path + "/model.safetensors", Device::CPU);
    // Hugging Face pairs dimension j with j + head_dim / 2; here pairs are neighbours: [g0, g2, g1, g3]
    CHECK(near(file.at("model.layers.0.self_attn.q_norm.weight"), {1.0f, 1.2f, 1.1f, 1.3f}));
    auto back = load_llama(dir.path);
    if (!back.config.qk_norm) return "the saved config does not say qwen3";
    NoGradGuard ng;
    auto ids2 = tensor({3, 1, 4, 1, 5, 9, 2, 6}, {1, 8});
    CHECK(near(back.forward(ids2), m.forward(ids2)->to_vector(), 1e-5f, 1e-5f));
    // The norms change the output (they are not skipped)
    m.blocks[0]->attn.q_norm->gamma->fill_(3.0f);
    if (near(back.forward(ids2), m.forward(ids2)->to_vector(), 1e-4f).empty()) return "q_norm has no effect";
    return "";
}

int main(int argc, char** argv) {
    if (argc > 1) g_filter = argv[1];
    manual_seed(0);
    std::cout << "dummygrad parity test suite (CUDA " << (has_cuda() ? "available" : "not available") << ")\n";
    run("ops/gradients", ops_gradients);
    run("ops/values", ops_values);
    run("ops/linalg_fft", linalg_fft_values);
    run("module/hooks", module_hooks);
    run("module/navigation", module_navigation);
    run("module/containers", containers);
    run("layers/new", new_layers);
    run("layers/losses", loss_modules);
    run("prune/masks", prune_masks);
    run("quant/roundtrip", quant_roundtrip);
    run("quant/linear", quant_linear);
    run("quant/qlora", quant_qlora);
    run("optim/research", optimizers_research);
    run("optim/schedules", schedules_more);
    run("distributions/more", distributions_more);
    run("data/utilities", data_utilities);
    run("tensorboard/file", tensorboard_file);
    run("generate/speculative", speculative);
    run("autograd/vmap", vmap_and_per_sample);
    run("train/trainer", trainer_loop);
    run("inspect/tools", inspect_tools);
    run("ssm/layers", ssm_layers);
    run("objectives/values", objectives_values);
    run("metrics/values", metrics_values);
    run("diffusion/schedule", diffusion_schedule);
    run("init/more", init_more);
    run("generate/decoding_controls", decoding_controls);
    run("generate/batch", batched_generation);
    run("train/utilities", train_utilities);
    run("merge/methods", merging);
    run("objectives/distillation", distillation);
    run("ops/sequences_distances", sequences_distances);
    run("interp/tools", interpretability);
    run("audit/legacy_api", legacy_api);
    run("models/checkpoint_qk_norm", checkpointing_qk_norm);
    return report();
}
