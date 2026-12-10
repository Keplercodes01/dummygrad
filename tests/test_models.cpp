// Tests of operators and indexing, KV caches and generation, pretrained checkpoints, adapters, experts, data,
// loading and memory. Models are checked against plain-loop implementations written here.
//
// Exit code is 0 only if every test passes. An argument runs only tests whose name contains it.

#include "test_util.h"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <numeric>
#include <set>
#include <thread>

using Ids = std::vector<int64_t>;

// A folder that disappears with the test
struct TempDir {
    std::string path;
    explicit TempDir(const std::string& name) {
        path = (std::filesystem::temp_directory_path() / ("dummygrad_" + name)).string();
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

static TensorPtr id_tensor(const Ids& ids, const std::vector<int64_t>& shape) { return tensor(std::vector<float>(ids.begin(), ids.end()), shape); }

static std::vector<Device> devices() {
    std::vector<Device> d{Device::CPU};
    if (has_cuda()) d.push_back(Device::CUDA);
    return d;
}

// ---------------------------------------------------------------------------------------------
// Operators, indexing, printing
// ---------------------------------------------------------------------------------------------

static std::string operators() {
    auto a = tensor({1, 2, 3}, {3}), b = tensor({4, 5, 6}, {3});
    CHECK(near(a + b, {5, 7, 9}));
    CHECK(near(a - b, {-3, -3, -3}));
    CHECK(near(a * b, {4, 10, 18}));
    CHECK(near(b / a, {4, 2.5f, 2}));
    CHECK(near(2.0f * a + 1, {3, 5, 7}));
    CHECK(near(1.0f - a, {0, -1, -2}));
    CHECK(near(6.0f / a, {6, 3, 2}));
    CHECK(near(a / 2.0f - 1.0f, {-0.5f, 0, 0.5f}));
    CHECK(near(-a, {-1, -2, -3}));
    CHECK(near(reshape(a, {3, 1}) * tensor({10, 1}, {2}), {10, 1, 20, 2, 30, 3}));
    // Assignment forms rebind: the other name keeps its tensor
    auto c = a;
    c += b;
    c *= 2.0f;
    c -= a;
    c /= 3.0f;
    c += 1.0f;
    CHECK(near(c, {4, 5, 6}));
    CHECK(near(a, {1, 2, 3}));
    auto x = tensor({2, 3}, {2}, Device::CPU, true);
    sum((x * x - 4.0f) / (x + 1.0f))->backward();
    CHECK(near(x->grad, {12.0f / 9.0f, 19.0f / 16.0f}));
    // Comparisons still compare pointers
    TensorPtr null;
    if (a == b || a != a || null != nullptr || !a) return "pointer comparisons changed";
    return "";
}

// Python's slice.indices, written out
static std::vector<int> python_slice(int n, std::optional<int64_t> start, std::optional<int64_t> stop, int64_t step) {
    std::vector<int> out;
    auto fix = [n, step](int64_t p) {
        if (p < 0) {
            p += n;
            if (p < 0) p = step < 0 ? -1 : 0;
        } else if (p >= n) {
            p = step < 0 ? n - 1 : n;
        }
        return p;
    };
    int64_t i = start ? fix(*start) : (step < 0 ? n - 1 : 0), end = stop ? fix(*stop) : (step < 0 ? -1 : n);
    for (; step > 0 ? i < end : i > end; i += step) out.push_back((int)i);
    return out;
}

static std::string indexing() {
    auto x = reshape(arange(0, 24), {2, 3, 4});
    CHECK(shape_is(x->index({}), {2, 3, 4}));
    CHECK(shape_is(x->index({1}), {3, 4}));
    CHECK(scalar(x->index({1, -1, 2}), 22));
    CHECK(near(x->index({Ellipsis, -1}), {3, 7, 11, 15, 19, 23}));
    CHECK(near(x->index({Slice(), Slice(1, 3), Slice(std::nullopt, std::nullopt, 2)}), {4, 6, 8, 10, 16, 18, 20, 22}));
    CHECK(shape_is(x->index({Slice(), NewAxis, 0, Ellipsis, NewAxis}), {2, 1, 4, 1}));
    CHECK(near(x->index({0, Slice(std::nullopt, std::nullopt, -1), 0}), {8, 4, 0}));
    // Every slice of short vectors
    for (int n = 0; n <= 4; ++n) {
        auto v = n > 0 ? arange(0, n) : op_detail::empty({0}, Device::CPU);
        for (int64_t start = -6; start <= 6; ++start) {
            for (int64_t stop = -6; stop <= 6; ++stop) {
                for (int64_t step : {-3, -2, -1, 1, 2, 3}) {
                    std::optional<int64_t> s0 = start == 6 ? std::nullopt : std::optional<int64_t>(start);
                    std::optional<int64_t> s1 = stop == 6 ? std::nullopt : std::optional<int64_t>(stop);
                    auto want = python_slice(n, s0, s1, step);
                    auto got = v->index({Slice(s0, s1, step)});
                    if (got->to_vector() != std::vector<float>(want.begin(), want.end())) {
                        return "slice " + std::to_string(start) + ":" + std::to_string(stop) + ":" + std::to_string(step) + " of " + std::to_string(n);
                    }
                }
            }
        }
    }
    // Integers and slices are views
    auto view = x->index({1, Slice(0, 2)});
    if (view->storage != x->storage) return "a slice copied";

    // Index tensors
    CHECK(near(x->index({tensor({1, 0}, {2}), tensor({2, -1}, {2})}), {20, 21, 22, 23, 8, 9, 10, 11}));
    CHECK(near(x->index({tensor({0, 1}, {2}), Slice(), tensor({3, 0}, {2})}), {3, 7, 11, 12, 16, 20}));  // dims first
    CHECK(near(x->index({0, Slice(), tensor({1, 2}, {2})}), {1, 2, 5, 6, 9, 10}));
    auto y = reshape(arange(0, 120), {2, 3, 4, 5});
    auto t1 = tensor({2, 0}, {2, 1}), t2 = tensor({3, 1, 0}, {3});
    auto z = y->index({Slice(), t1, t2, Slice(1, 3)});
    CHECK(shape_is(z, {2, 2, 3, 2}));
    auto zv = z->to_vector();
    size_t k = 0;
    for (int a = 0; a < 2; ++a)
        for (int i : {2, 0})
            for (int j : {3, 1, 0})
                for (int b = 1; b < 3; ++b)
                    if (zv[k++] != (float)(((a * 3 + i) * 4 + j) * 5 + b)) return "index tensors in the middle: element " + std::to_string(k - 1);
    // Past 2^24 combined positions, where one float index cannot count them
    auto wide = op_detail::filled({5000, 4000}, Device::CPU, 0.0f);
    wide->data_ptr<float>()[4999 * 4000 + 3998] = 7.0f;
    wide->data_ptr<float>()[4999 * 4000 + 3999] = 8.0f;
    CHECK(near(wide->index({tensor({4999, 4999, 0}, {3}), tensor({3999, 3998, 1}, {3})}), {8, 7, 0}));

    // Masks
    CHECK(near(x->index({Mask(gt(x, 20.5f))}), {21, 22, 23}));
    CHECK(near(x->index({Mask(tensor({0, 1, 0, 0, 0, 1}, {2, 3}))}), {4, 5, 6, 7, 20, 21, 22, 23}));
    CHECK(shape_is(x->index({Slice(), Mask(tensor({1, 0, 1}, {3}))}), {2, 2, 4}));
    CHECK(shape_is(x->index({Mask(zeros({2}))}), {0, 3, 4}));

    CHECK(expect_throw([&] { x->index({0, 0, 0, 0}); }, "too many indices"));
    CHECK(expect_throw([&] { x->index({2}); }, "an integer out of range"));
    CHECK(expect_throw([&] { x->index({tensor({2}, {1})}); }, "an index out of range"));
    CHECK(expect_throw([&] { x->index({tensor({-3}, {1})}); }, "a negative index out of range"));
    CHECK(expect_throw([&] { x->index({Ellipsis, Ellipsis}); }, "two ellipses"));
    CHECK(expect_throw([&] { x->index({Mask(zeros({3}))}); }, "a mask of another size"));
    CHECK(expect_throw([&] { x->index({Slice(0, 1, 0)}); }, "a step of 0"));
    return "";
}

static std::string index_assignment() {
    auto x = reshape(arange(0, 6), {2, 3});
    CHECK(near(index_put(x, {0}, 9.0f), {9, 9, 9, 3, 4, 5}));
    CHECK(near(x->index_put({Slice(), Slice(1, 3)}, tensor({-1, -2}, {2})), {0, -1, -2, 3, -1, -2}));
    CHECK(near(index_put(x, {Ellipsis, Slice(std::nullopt, std::nullopt, -2)}, tensor({8, 7}, {2})), {7, 1, 8, 7, 4, 8}));
    CHECK(near(x->index_put({tensor({1, 0}, {2}), tensor({2, 0}, {2})}, tensor({50, 60}, {2})), {60, 1, 2, 3, 4, 50}));
    CHECK(near(index_put(x, {Mask(gt(x, 3.5f))}, 0.0f), {0, 1, 2, 3, 0, 0}));
    CHECK(near(x->index_put({1, Slice(0, 2)}, tensor({1}, {1}), true), {0, 1, 2, 4, 5, 5}));
    CHECK(near(tensor({0, 0, 0}, {3})->index_put({tensor({2, 2, 0}, {3})}, tensor({1, 2, 4}, {3}), true), {4, 0, 3}));
    CHECK(near(x, {0, 1, 2, 3, 4, 5}));  // the input is left alone
    CHECK(expect_throw([&] { x->index_put({0}, zeros({4})); }, "a value of another shape"));
    return "";
}

static std::string printing() {
    std::ostringstream os;
    os << tensor({1, 2, 3, 4}, {2, 2}) << " " << scalar_tensor(0.5f) << " " << TensorPtr();
    if (os.str() != "[[1, 2],\n [3, 4]], shape=[2, 2] 0.5, shape=[] tensor(null)") return "printed " + os.str();
    auto big = tensor_string(arange(0, 2000));
    if (big.rfind("[0, 1, 2, ..., 1997, 1998, 1999]", 0) != 0) return "printed " + big;
    return "";
}

// ---------------------------------------------------------------------------------------------
// KV cache and generation
// ---------------------------------------------------------------------------------------------

template <typename Model>
static std::string cache_matches(Model& model, int vocab) {
    NoGradGuard no_grad;
    model.eval();
    for (Device d : devices()) {
        model.to(d);
        manual_seed(3);
        auto ids = randint(0, vocab, {2, 7})->to(d);
        auto full = model.forward(ids);
        std::vector<KVCache> caches;
        TensorList parts;
        for (auto [start, n] : {std::pair<int, int>{0, 3}, {3, 1}, {4, 2}, {6, 1}}) {
            parts.push_back(model.forward_cached(contiguous(narrow(ids, 1, start, n)), caches, /*last_only=*/false));
        }
        CHECK(near(cat(parts, 1), full, 1e-4f, 1e-4f));
        // Dropping tokens and feeding them again
        for (auto& c : caches) c.truncate(4);
        CHECK(near(model.forward_cached(contiguous(narrow(ids, 1, 4, 3)), caches), contiguous(narrow(full, 1, 6, 1)), 1e-4f, 1e-4f));
        // Rows can be rearranged
        for (auto& c : caches) {
            c.truncate(6);
            c.select_rows({1, 0, 1});
        }
        auto order = tensor({1, 0, 1}, {3}, d);
        auto last = model.forward_cached(index_select(narrow(ids, 1, 6, 1), 0, order), caches);
        CHECK(near(last, index_select(narrow(full, 1, 6, 1), 0, order), 1e-4f, 1e-4f));
        // A reset cache starts over, with another batch size
        for (auto& c : caches) c.reset();
        auto one = contiguous(narrow(ids, 0, 1, 1));
        CHECK(near(model.forward_cached(one, caches, false), contiguous(narrow(full, 0, 1, 1)), 1e-4f, 1e-4f));
    }
    model.to(Device::CPU);
    GradModeGuard grad(true);
    std::vector<KVCache> caches;
    return expect_throw([&] { model.forward_cached(zeros({1, 2}), caches); }, "a cache with gradients on");
}

static ModernTransformerConfig small_config() {
    ModernTransformerConfig c;
    c.vocab_size = 13;
    c.max_seq_len = 16;
    c.d_model = 16;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.n_layers = 2;
    c.hidden_dim = 24;
    c.qkv_bias = c.out_bias = c.ffn_bias = false;
    return c;
}

static std::string kv_cache() {
    manual_seed(1);
    GPT gpt(13, 16, 16, 4, 2);
    auto err = cache_matches(gpt, 13);
    if (!err.empty()) return "GPT: " + err;
    ModernTransformer modern(13, 16, 16, 4, 2, 1);
    err = cache_matches(modern, 13);
    if (!err.empty()) return "ModernTransformer: " + err;
    auto c = small_config();
    c.head_dim = 6;  // not d_model / n_heads
    c.tie_embeddings = false;
    ModernTransformer untied(c);
    err = cache_matches(untied, 13);
    return err.empty() ? "" : "untied: " + err;
}

static std::string generation() {
    manual_seed(2);
    ModernTransformer model(small_config());
    NoGradGuard no_grad;
    for (Device d : devices()) {
        model.to(d);
        GenerateOptions o;
        o.max_new_tokens = 6;
        o.temperature = 0.0f;
        auto prompt = id_tensor({1, 5, 2, 7, 7, 3}, {2, 3})->to(d);
        auto out = generate(model, prompt, o);
        CHECK(shape_is(out, {2, 9}));
        if (out->device != d) return "generate moved the ids to another device";
        // Greedy decoding without a cache
        auto naive = prompt;
        for (int i = 0; i < 6; ++i) {
            auto logits = model.forward(naive);
            naive = cat({naive, reshape(argmax(contiguous(narrow(logits, 1, naive->shape[1] - 1, 1)), -1), {2, 1})}, 1);
        }
        CHECK(near(out, naive));
        o.temperature = 1.0f;
        o.top_k = 1;
        CHECK(near(generate(model, prompt, o), naive));
        // Draws follow the seed
        o.top_k = 0;
        manual_seed(5);
        auto first = generate(model, prompt, o);
        auto second = generate(model, prompt, o);
        manual_seed(5);
        CHECK(near(generate(model, prompt, o), first));
        if (near(second, first).empty()) return "two generations drew the same tokens";
        // A row ends at its eos token and is padded; the other row goes on
        auto greedy = naive->to_vector();
        o.temperature = 0.0f;
        o.eos = {(int64_t)greedy[4]};
        o.pad = 12;
        auto ended = generate(model, prompt, o)->to_vector();
        int64_t width = (int64_t)ended.size() / 2;
        bool after = false;
        for (int64_t t = 3; t < width; ++t) {
            if (after && ended[(size_t)t] != 12.0f) return "tokens after the end of a row";
            if (!after && ended[(size_t)t] != greedy[(size_t)t]) return "a row changed before its end";
            after = after || ended[(size_t)t] == greedy[4];
        }
        // Stopping from the callback, and one unbatched prompt
        o.eos.clear();
        int calls = 0;
        o.on_tokens = [&](const Ids& t) { return t.size() == 1 && ++calls < 3; };
        CHECK(shape_is(generate(model, id_tensor({4, 4}, {2}), o), {1, 5}));
    }
    model.to(Device::CPU);
    // Up to the model's length, and one token more, which needs no position of its own
    GenerateOptions o;
    o.max_new_tokens = 100;
    CHECK(shape_is(generate(model, id_tensor({1, 2}, {2}), o), {1, 17}));
    CHECK(expect_throw([&] { generate(model, zeros({1, 17}), o); }, "a prompt longer than the model"));
    if (!model.is_training()) return "generate left the model in eval mode";
    return "";
}

static std::string sampling() {
    const std::vector<float> p = {0.15f, 0.5f, 0.05f, 0.3f};
    std::vector<float> logits;
    for (float v : p) logits.push_back(std::log(v) + 2.0f);
    // The share of evenly spaced draws that picked each token
    auto shares = [&](const GenerateOptions& o, const std::vector<float>& l, const Ids& seen = {}) {
        std::vector<float> s(l.size(), 0.0f);
        for (int i = 0; i < 2000; ++i) s[(size_t)sample_logits(l.data(), (int64_t)l.size(), o, seen, (i + 0.5) / 2000)] += 1.0f / 2000;
        return s;
    };
    GenerateOptions o;
    CHECK(near(shares(o, logits), p, 1e-3f));
    o.temperature = 0.5f;
    CHECK(near(shares(o, logits), {0.0225f / 0.365f, 0.25f / 0.365f, 0.0025f / 0.365f, 0.09f / 0.365f}, 1e-3f));
    o.temperature = 1.0f;
    o.top_k = 2;
    CHECK(near(shares(o, logits), {0, 0.625f, 0, 0.375f}, 1e-3f));
    o.top_k = 0;
    o.top_p = 0.6f;
    CHECK(near(shares(o, logits), {0, 0.625f, 0, 0.375f}, 1e-3f));
    o.top_p = 0.9f;
    CHECK(near(shares(o, logits), {0.15f / 0.95f, 0.5f / 0.95f, 0, 0.3f / 0.95f}, 1e-3f));
    o.top_p = 0.0f;
    CHECK(near(shares(o, logits), {0, 1, 0, 0}, 1e-3f));
    o.top_p = 1.0f;
    o.min_p = 0.25f;
    CHECK(near(shares(o, logits), {0.15f / 0.95f, 0.5f / 0.95f, 0, 0.3f / 0.95f}, 1e-3f));
    o.min_p = 0.0f;
    // Penalized tokens: positive logits shrink, negative ones grow
    o.repetition_penalty = 2.0f;
    auto q = shares(o, {1.0f, -1.0f, 0.0f}, {0, 1, 1});
    double z = std::exp(0.5) + std::exp(-2.0) + 1.0;
    CHECK(near(q, {(float)(std::exp(0.5) / z), (float)(std::exp(-2.0) / z), (float)(1.0 / z)}, 1e-3f));
    o.repetition_penalty = 1.0f;
    const float inf[2] = {INFINITY, 0.0f};
    CHECK(expect_throw([&] { sample_logits(inf, 2, o, {}, 0.5); }, "infinite logits"));
    // A masked (-inf) token is never drawn, greedy or not
    const float masked[3] = {-INFINITY, 0.0f, -INFINITY};
    for (double u : {0.0, 0.5, 0.999}) {
        if (sample_logits(masked, 3, o, {}, u) != 1) return "drew a masked token";
    }
    const float none[2] = {-INFINITY, -INFINITY}, nan[3] = {0.0f, NAN, 1.0f};
    CHECK(expect_throw([&] { sample_logits(none, 2, o, {}, 0.5); }, "every logit -inf"));
    CHECK(expect_throw([&] { sample_logits(nan, 3, o, {}, 0.5); }, "a NaN logit"));
    GenerateOptions bad = o;
    bad.temperature = 0.0f;
    CHECK(expect_throw([&] { sample_logits(nan, 3, bad, {}, 0.5); }, "a NaN logit, greedy"));
    for (int k = 0; k < 5; ++k) {
        bad = o;
        if (k == 0) bad.min_p = 1.5f;  // used to remove every candidate
        if (k == 1) bad.top_p = 1.5f;
        if (k == 2) bad.top_k = -1;
        if (k == 3) bad.temperature = NAN;
        if (k == 4) bad.min_p = -0.1f;
        CHECK(expect_throw([&] { sample_logits(logits.data(), 4, bad, {}, 0.5); }, "invalid options " + std::to_string(k)));
    }
    bad = o;
    bad.min_p = 1.0f;  // only the most likely token
    return near(shares(bad, logits), {0, 1, 0, 0}, 1e-3f);
}

// Against every possible continuation
static std::string beams() {
    manual_seed(4);
    GPT model(4, 8, 8, 2, 1);
    NoGradGuard no_grad;
    const Ids prompt = {1, 2};
    auto log_probs = [&](const Ids& seq) {
        auto lp = log_softmax(model.forward(id_tensor(seq, {1, (int64_t)seq.size()})), -1)->to_vector();
        return std::vector<float>(lp.end() - 4, lp.end());
    };
    for (bool with_eos : {false, true}) {
        std::vector<std::pair<double, Ids>> all;
        std::function<void(const Ids&, double)> grow = [&](const Ids& seq, double lp) {
            size_t n = seq.size() - prompt.size();
            bool ended = with_eos && n > 0 && seq.back() == 3;
            if (ended || n == 3) {
                all.push_back({lp / std::pow((double)n, 0.7), seq});
                return;
            }
            auto next = log_probs(seq);
            for (int64_t t = 0; t < 4; ++t) {
                auto longer = seq;
                longer.push_back(t);
                grow(longer, lp + next[(size_t)t]);
            }
        };
        grow(prompt, 0.0);
        std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        BeamSearchOptions o;
        o.max_new_tokens = 3;
        o.num_beams = 64;
        o.length_penalty = 0.7f;
        if (with_eos) o.eos = {3};
        auto got = beam_search(model, id_tensor(prompt, {2}), o);
        if (got.size() < 3) return "too few beams";
        for (size_t i = 0; i < 3; ++i) {
            if (got[i].tokens != all[i].second) return "beam " + std::to_string(i) + (with_eos ? " (eos)" : "") + " is another sequence";
            if (std::fabs(got[i].score - all[i].first) > 1e-4) return "beam score";
        }
    }
    // One beam is greedy decoding
    BeamSearchOptions one;
    one.max_new_tokens = 5;
    one.num_beams = 1;
    GenerateOptions greedy;
    greedy.max_new_tokens = 5;
    greedy.temperature = 0.0f;
    auto a = beam_search(model, id_tensor(prompt, {2}), one)[0].tokens;
    CHECK(near(std::vector<float>(a.begin(), a.end()), generate(model, id_tensor(prompt, {2}), greedy)->to_vector(), 0.0f));
    // NaN logits used to reach std::sort with an invalid comparison
    model.token_emb.weight->fill_(NAN);
    return expect_throw([&] { beam_search(model, id_tensor(prompt, {2}), one); }, "NaN logits in beam search");
}

// ---------------------------------------------------------------------------------------------
// Checkpoints
// ---------------------------------------------------------------------------------------------

static std::string json_values() {
    auto v = json::parse(" {\"a\": [1, -2.5e2, true, null], \"b\": {\"c\": \"x\\n\\u00e9\\ud83d\\ude00\\\"\"}, \"d\": {}, \"e\": []} ");
    if (v.at("a").array.size() != 4 || v.at("a").array[1].as_number() != -250.0 || !v.at("a").array[2].as_bool() || !v.at("a").array[3].is_null()) return "array";
    if (v.at("b").at("c").as_string() != "x\n\xc3\xa9\xf0\x9f\x98\x80\"") return "string escapes";
    if (v.get("missing", 3.0) != 3.0 || v.get_string("missing", "s") != "s" || v.at("a").array[0].as_int() != 1) return "defaults";
    if (json::parse(json::quote("a\"\\\n\x01")).as_string() != "a\"\\\n\x01") return "quoting";
    for (const char* bad : {"", "{", "[1,]", "{\"a\" 1}", "tru", "\"abc", "1 2", "{\"a\":1,}", "01x", "\"\\q\"", "[1", "-"}) {
        CHECK(expect_throw([&] { json::parse(bad); }, std::string("json ") + bad));
    }
    return expect_throw([] { json::parse(std::string(100000, '[')); }, "deep nesting");
}

using Weights = std::map<std::string, std::pair<std::vector<int64_t>, std::vector<float>>>;

static void add_weight(Weights& w, const std::string& name, const std::vector<int64_t>& shape, float scale = 0.2f, float shift = 0.0f) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    std::normal_distribution<float> dist(shift, scale);
    std::vector<float> v((size_t)n);
    for (auto& x : v) x = dist(g_rng);
    w[name] = {shape, v};
}
static void save_weights(const Weights& w, const std::string& path, const std::function<bool(const std::string&)>& wanted = nullptr) {
    std::unordered_map<std::string, TensorPtr> t;
    for (const auto& [name, v] : w) if (!wanted || wanted(name)) t[name] = tensor(v.second, v.first);
    io::save_safetensors(path, t);
}
static void write_file(const std::string& path, const std::string& text) { std::ofstream(path) << text; }

using Rows = std::vector<std::vector<double>>;  // [time][features]
// x M^T + bias for a matrix stored [out, in] (torch Linear)
static Rows torch_linear(const Weights& w, const std::string& name, const Rows& x) {
    const auto& [shape, m] = w.at(name + ".weight");
    auto bias = w.find(name + ".bias");
    Rows y(x.size(), std::vector<double>((size_t)shape[0], 0.0));
    for (size_t t = 0; t < x.size(); ++t)
        for (int64_t o = 0; o < shape[0]; ++o) {
            for (int64_t i = 0; i < shape[1]; ++i) y[t][(size_t)o] += (double)m[(size_t)(o * shape[1] + i)] * x[t][(size_t)i];
            if (bias != w.end()) y[t][(size_t)o] += (double)bias->second.second[(size_t)o];
        }
    return y;
}
// Causal attention; keys and values have kv heads
static Rows plain_attention(const Rows& q, const Rows& k, const Rows& v, int heads, int kv, int hd) {
    size_t T = q.size();
    Rows out(T, std::vector<double>((size_t)(heads * hd), 0.0));
    for (int h = 0; h < heads; ++h) {
        int g = h / (heads / kv);
        for (size_t t = 0; t < T; ++t) {
            std::vector<double> p(t + 1);
            double top = -1e300, z = 0.0;
            for (size_t s = 0; s <= t; ++s) {
                p[s] = 0.0;
                for (int d = 0; d < hd; ++d) p[s] += q[t][(size_t)(h * hd + d)] * k[s][(size_t)(g * hd + d)];
                p[s] /= std::sqrt((double)hd);
                top = std::max(top, p[s]);
            }
            for (auto& x : p) z += x = std::exp(x - top);
            for (size_t s = 0; s <= t; ++s)
                for (int d = 0; d < hd; ++d) out[t][(size_t)(h * hd + d)] += p[s] / z * v[s][(size_t)(g * hd + d)];
        }
    }
    return out;
}

struct LlamaShape {
    int V = 11, D = 12, H = 4, KV = 2, HD = 4, F = 20, L = 2;
    double theta = 5000.0, eps = 1e-5;
    bool tied = false;
    std::function<double(double)> scale_freq = [](double f) { return f; };
};
// The forward pass of transformers' LlamaForCausalLM on its own weight layout: logits [time * vocab]
static std::vector<float> plain_llama(const Weights& w, const LlamaShape& c, const Ids& ids) {
    const auto& emb = w.at("model.embed_tokens.weight").second;
    Rows x;
    for (int64_t id : ids) x.emplace_back(emb.begin() + id * c.D, emb.begin() + (id + 1) * c.D);
    auto norm = [&](const std::string& name, Rows r) {
        const auto& g = w.at(name).second;
        for (auto& row : r) {
            double ms = 0.0;
            for (double v : row) ms += v * v / (double)row.size();
            for (size_t i = 0; i < row.size(); ++i) row[i] *= (double)g[i] / std::sqrt(ms + c.eps);
        }
        return r;
    };
    // q cos + rotate_half(q) sin, the halves HD / 2 apart
    auto rotate = [&](Rows r, int heads) {
        for (size_t t = 0; t < r.size(); ++t)
            for (int h = 0; h < heads; ++h)
                for (int j = 0; j < c.HD / 2; ++j) {
                    double angle = (double)t * c.scale_freq(std::pow(c.theta, -2.0 * j / c.HD));
                    double& a = r[t][(size_t)(h * c.HD + j)];
                    double& b = r[t][(size_t)(h * c.HD + c.HD / 2 + j)];
                    double a0 = a, b0 = b;
                    a = a0 * std::cos(angle) - b0 * std::sin(angle);
                    b = b0 * std::cos(angle) + a0 * std::sin(angle);
                }
        return r;
    };
    auto add_rows = [](Rows& a, const Rows& b) {
        for (size_t t = 0; t < a.size(); ++t) for (size_t i = 0; i < a[t].size(); ++i) a[t][i] += b[t][i];
    };
    for (int l = 0; l < c.L; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        auto h = norm(p + "input_layernorm.weight", x);
        auto q = rotate(torch_linear(w, p + "self_attn.q_proj", h), c.H), k = rotate(torch_linear(w, p + "self_attn.k_proj", h), c.KV);
        add_rows(x, torch_linear(w, p + "self_attn.o_proj", plain_attention(q, k, torch_linear(w, p + "self_attn.v_proj", h), c.H, c.KV, c.HD)));
        h = norm(p + "post_attention_layernorm.weight", x);
        auto gate = torch_linear(w, p + "mlp.gate_proj", h), up = torch_linear(w, p + "mlp.up_proj", h);
        for (size_t t = 0; t < gate.size(); ++t) for (size_t i = 0; i < gate[t].size(); ++i) gate[t][i] = gate[t][i] / (1.0 + std::exp(-gate[t][i])) * up[t][i];
        add_rows(x, torch_linear(w, p + "mlp.down_proj", gate));
    }
    x = norm("model.norm.weight", x);
    const auto& head = c.tied ? emb : w.at("lm_head.weight").second;
    std::vector<float> logits;
    for (const auto& row : x)
        for (int v = 0; v < c.V; ++v) {
            double s = 0.0;
            for (int i = 0; i < c.D; ++i) s += row[(size_t)i] * (double)head[(size_t)(v * c.D + i)];
            logits.push_back((float)s);
        }
    return logits;
}
static Weights llama_weights(const LlamaShape& c) {
    Weights w;
    add_weight(w, "model.embed_tokens.weight", {c.V, c.D}, 1.0f);
    add_weight(w, "model.norm.weight", {c.D}, 0.1f, 1.0f);
    if (!c.tied) add_weight(w, "lm_head.weight", {c.V, c.D});
    for (int l = 0; l < c.L; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        add_weight(w, p + "input_layernorm.weight", {c.D}, 0.1f, 1.0f);
        add_weight(w, p + "post_attention_layernorm.weight", {c.D}, 0.1f, 1.0f);
        add_weight(w, p + "self_attn.q_proj.weight", {c.H * c.HD, c.D}, 0.4f);
        add_weight(w, p + "self_attn.k_proj.weight", {c.KV * c.HD, c.D}, 0.4f);
        add_weight(w, p + "self_attn.v_proj.weight", {c.KV * c.HD, c.D}, 0.4f);
        add_weight(w, p + "self_attn.o_proj.weight", {c.D, c.H * c.HD}, 0.4f);
        add_weight(w, p + "mlp.gate_proj.weight", {c.F, c.D});
        add_weight(w, p + "mlp.up_proj.weight", {c.F, c.D});
        add_weight(w, p + "mlp.down_proj.weight", {c.D, c.F});
    }
    return w;
}

static std::string llama_checkpoints() {
    const Ids ids = {3, 1, 4, 1, 5, 9, 2, 6};
    auto input_ids = id_tensor(ids, {1, 8});
    NoGradGuard no_grad;
    {
        // Two shards, grouped queries, a head width of its own, an untied output
        TempDir dir("llama");
        LlamaShape c;
        auto w = llama_weights(c);
        auto first = [](const std::string& n) { return n.find("layers.0") != std::string::npos; };
        save_weights(w, dir.path + "/model-00001-of-00002.safetensors", first);
        save_weights(w, dir.path + "/model-00002-of-00002.safetensors", [&](const std::string& n) { return !first(n); });
        std::string index = "{\"metadata\": {\"total_size\": 1}, \"weight_map\": {";
        bool comma = false;
        for (const auto& [name, v] : w) {
            index += std::string(comma ? ", " : "") + json::quote(name) + ": \"model-0000" + (first(name) ? "1" : "2") + "-of-00002.safetensors\"";
            comma = true;
        }
        write_file(dir.path + "/model.safetensors.index.json", index + "}}");
        write_file(dir.path + "/config.json",
                   "{\"model_type\": \"llama\", \"hidden_act\": \"silu\", \"vocab_size\": 11, \"hidden_size\": 12, \"intermediate_size\": 20, \"num_hidden_layers\": 2,"
                   " \"num_attention_heads\": 4, \"num_key_value_heads\": 2, \"head_dim\": 4, \"rms_norm_eps\": 1e-05, \"rope_theta\": 5000.0, \"rope_scaling\": null,"
                   " \"max_position_embeddings\": 32, \"tie_word_embeddings\": false, \"attention_bias\": false}");
        auto model = load_llama(dir.path);
        CHECK(near(model.forward(input_ids)->to_vector(), plain_llama(w, c, ids), 1e-4f, 1e-4f));
        if (load_llama(dir.path, 8).max_seq_len != 8) return "max_seq_len";
        // Saved and loaded again, and the saved file holds the original layout
        TempDir saved("llama_saved");
        save_llama(model, saved.path);
        auto tensors = io::load_safetensors(saved.path + "/model.safetensors");
        if (tensors.size() != w.size()) return "save_llama wrote " + std::to_string(tensors.size()) + " tensors";
        for (const auto& [name, v] : w) {
            auto err = near(tensors.at(name), v.second, 0.0f, 0.0f);
            if (!err.empty() || tensors.at(name)->shape != v.first) return "save_llama: " + name + " " + err;
        }
        auto again = load_llama(saved.path);
        CHECK(near(again.forward(input_ids), model.forward(input_ids), 0.0f, 0.0f));
        for (Device d : devices()) {
            again.to(d);
            CHECK(near(again.forward(input_ids->to(d))->to_vector(), plain_llama(w, c, ids), 1e-3f, 1e-3f));
        }
    }
    {
        // Mistral: a tied output, scaled RoPE, and a sliding window it does not use
        TempDir dir("mistral");
        LlamaShape c;
        c.tied = true;
        c.HD = 3 * 2;
        c.D = 24;
        c.scale_freq = [](double f) { return f / 4.0; };
        auto w = llama_weights(c);
        save_weights(w, dir.path + "/model.safetensors");
        write_file(dir.path + "/config.json",
                   "{\"model_type\": \"mistral\", \"vocab_size\": 11, \"hidden_size\": 24, \"intermediate_size\": 20, \"num_hidden_layers\": 2, \"num_attention_heads\": 4,"
                   " \"num_key_value_heads\": 2, \"rms_norm_eps\": 1e-05, \"rope_theta\": 5000.0, \"rope_scaling\": {\"type\": \"linear\", \"factor\": 4.0},"
                   " \"max_position_embeddings\": 64, \"tie_word_embeddings\": true, \"use_sliding_window\": false, \"sliding_window\": 4}");
        auto model = load_llama(dir.path);
        if (model.max_seq_len != 64) return "an unused sliding window limited the length";
        CHECK(near(model.forward(input_ids)->to_vector(), plain_llama(w, c, ids), 1e-4f, 1e-4f));
        // A checkpoint that does not fit fails with the tensor's name
        w.erase("model.layers.1.mlp.up_proj.weight");
        save_weights(w, dir.path + "/model.safetensors");
        try {
            load_llama(dir.path);
            return "a missing tensor did not throw";
        } catch (const std::exception& e) {
            if (std::string(e.what()).find("mlp.up_proj") == std::string::npos) return std::string("unclear error: ") + e.what();
        }
        write_file(dir.path + "/config.json", "{\"model_type\": \"mamba\"}");
        CHECK(expect_throw([&] { load_llama(dir.path); }, "an unknown model type"));
    }
    // Llama 3's scaling keeps short wavelengths, divides long ones and is continuous in between
    RopeScaling s;
    s.type = RopeScaling::Type::Llama3;
    s.factor = 8.0f;
    const float two_pi = 6.283185307f;
    for (auto [wavelength, want] : {std::pair<float, float>{100.0f, 1.0f}, {2047.0f, 1.0f}, {2049.0f, 0.9996f}, {8190.0f, 0.1252f}, {8200.0f, 0.125f}, {1e6f, 0.125f}}) {
        float f = two_pi / wavelength;
        if (std::fabs(s.apply(f) / f - want) > 2e-3f) return "llama3 rope scaling at wavelength " + std::to_string(wavelength);
    }
    return "";
}

static std::string gpt2_checkpoints() {
    TempDir dir("gpt2");
    const int V = 11, P = 16, D = 12, H = 3, L = 2;
    Weights w;
    add_weight(w, "transformer.wte.weight", {V, D}, 1.0f);
    add_weight(w, "transformer.wpe.weight", {P, D}, 0.5f);
    auto norm_weights = [&](const std::string& n) {
        add_weight(w, n + ".weight", {D}, 0.1f, 1.0f);
        add_weight(w, n + ".bias", {D}, 0.1f);
    };
    auto conv1d = [&](const std::string& n, int in, int out) {
        add_weight(w, n + ".weight", {in, out}, 0.4f);
        add_weight(w, n + ".bias", {out}, 0.1f);
    };
    norm_weights("transformer.ln_f");
    for (int l = 0; l < L; ++l) {
        const std::string p = "transformer.h." + std::to_string(l) + ".";
        norm_weights(p + "ln_1");
        norm_weights(p + "ln_2");
        conv1d(p + "attn.c_attn", D, 3 * D);
        conv1d(p + "attn.c_proj", D, D);
        conv1d(p + "mlp.c_fc", D, 4 * D);
        conv1d(p + "mlp.c_proj", 4 * D, D);
    }
    save_weights(w, dir.path + "/model.safetensors");
    write_file(dir.path + "/config.json",
               "{\"model_type\": \"gpt2\", \"activation_function\": \"gelu_new\", \"vocab_size\": 11, \"n_positions\": 16, \"n_embd\": 12, \"n_head\": 3, \"n_layer\": 2,"
               " \"layer_norm_epsilon\": 1e-05, \"n_inner\": null}");

    // The forward pass in plain loops
    const Ids ids = {3, 1, 4, 1, 5, 9};
    auto apply = [&](const std::string& n, const Rows& x) {
        const auto& [shape, m] = w.at(n + ".weight");
        const auto& b = w.at(n + ".bias").second;
        Rows y(x.size(), std::vector<double>((size_t)shape[1]));
        for (size_t t = 0; t < x.size(); ++t)
            for (int64_t o = 0; o < shape[1]; ++o) {
                y[t][(size_t)o] = (double)b[(size_t)o];
                for (int64_t i = 0; i < shape[0]; ++i) y[t][(size_t)o] += x[t][(size_t)i] * (double)m[(size_t)(i * shape[1] + o)];
            }
        return y;
    };
    auto norm = [&](const std::string& n, Rows x) {
        const auto& g = w.at(n + ".weight").second;
        const auto& b = w.at(n + ".bias").second;
        for (auto& row : x) {
            double mu = std::accumulate(row.begin(), row.end(), 0.0) / (double)row.size(), var = 0.0;
            for (double v : row) var += (v - mu) * (v - mu) / (double)row.size();
            for (size_t i = 0; i < row.size(); ++i) row[i] = (row[i] - mu) / std::sqrt(var + 1e-5) * (double)g[i] + (double)b[i];
        }
        return x;
    };
    auto add_rows = [](Rows& a, const Rows& b) {
        for (size_t t = 0; t < a.size(); ++t) for (size_t i = 0; i < a[t].size(); ++i) a[t][i] += b[t][i];
    };
    Rows x;
    const auto& wte = w.at("transformer.wte.weight").second;
    const auto& wpe = w.at("transformer.wpe.weight").second;
    for (size_t t = 0; t < ids.size(); ++t) {
        x.emplace_back();
        for (int i = 0; i < D; ++i) x.back().push_back((double)wte[(size_t)(ids[t] * D + i)] + (double)wpe[t * (size_t)D + (size_t)i]);
    }
    for (int l = 0; l < L; ++l) {
        const std::string p = "transformer.h." + std::to_string(l) + ".";
        auto qkv = apply(p + "attn.c_attn", norm(p + "ln_1", x));
        Rows parts[3];
        for (const auto& row : qkv) for (int k = 0; k < 3; ++k) parts[k].emplace_back(row.begin() + k * D, row.begin() + (k + 1) * D);
        add_rows(x, apply(p + "attn.c_proj", plain_attention(parts[0], parts[1], parts[2], H, H, D / H)));
        auto h = apply(p + "mlp.c_fc", norm(p + "ln_2", x));
        for (auto& row : h) for (auto& v : row) v = 0.5 * v * (1.0 + std::tanh(std::sqrt(2.0 / 3.14159265358979323846) * (v + 0.044715 * v * v * v)));
        add_rows(x, apply(p + "mlp.c_proj", h));
    }
    x = norm("transformer.ln_f", x);
    std::vector<float> want;
    for (const auto& row : x)
        for (int v = 0; v < V; ++v) {
            double s = 0.0;
            for (int i = 0; i < D; ++i) s += row[(size_t)i] * (double)wte[(size_t)(v * D + i)];
            want.push_back((float)s);
        }
    NoGradGuard no_grad;
    auto model = load_gpt2(dir.path);
    CHECK(near(model.forward(id_tensor(ids, {1, 6}))->to_vector(), want, 1e-4f, 1e-4f));
    // The other naming, without a prefix
    Weights bare;
    for (const auto& [name, v] : w) bare[name.substr(12)] = v;
    save_weights(bare, dir.path + "/model.safetensors");
    return near(load_gpt2(dir.path).forward(id_tensor(ids, {1, 6}))->to_vector(), want, 1e-4f, 1e-4f);
}

// ---------------------------------------------------------------------------------------------
// Tokenizers
// ---------------------------------------------------------------------------------------------

static std::string joined(const std::vector<std::string>& words) {
    std::string s;
    for (const auto& w : words) s += (s.empty() ? "" : "|") + w;
    return s;
}

static std::string tokenizer_splitting() {
    using tokenizer_detail::Splitter;
    Splitter gpt2, llama;
    llama.kind = Splitter::Kind::Llama3;
    auto expect = [](const Splitter& s, const std::string& text, const std::string& want) -> std::string {
        auto got = joined(s.split(text));
        return got == want ? "" : "split into " + got + ", expected " + want;
    };
    // What the original regular expressions give
    CHECK(expect(gpt2, "Hello world's 123  test\n\n x!?", "Hello| world|'s| 123| | test|\n\n| x|!?"));
    CHECK(expect(gpt2, "I'll've DON'T  ", "I|'ll|'ve| DON|'|T|  "));
    CHECK(expect(gpt2, "caf\xc3\xa9 \xe4\xbd\xa0\xe5\xa5\xbd, 3.14", "caf\xc3\xa9| \xe4\xbd\xa0\xe5\xa5\xbd|,| 3|.|14"));
    CHECK(expect(llama, "Hello world's 12345 DON'T", "Hello| world|'s| |123|45| DON|'T"));
    CHECK(expect(llama, "a\n\n  b  c\t", "a|\n\n| | b| | c|\t"));
    CHECK(expect(llama, "x = [1];\n\ny", "x| =| [|1|];\n\n|y"));
    llama.max_digits = 1;
    CHECK(expect(llama, "12", "1|2"));
    // A Digits step first (SmolLM): numbers leave, the rules see what is between them on its own
    Splitter digits;
    digits.digits = Splitter::Digits::Each;
    CHECK(expect(digits, "a 123 b", "a| |1|2|3| b"));
    CHECK(expect(digits, "x2y  7", "x|2|y|  |7"));  // spaces at the end of a stretch stay together
    digits.digits = Splitter::Digits::Runs;
    CHECK(expect(digits, "a 123 b45", "a| |123| b|45"));
    return expect(gpt2, "", "");
}

static std::string tokenizer_training() {
    std::string text;
    for (int i = 0; i < 30; ++i) text += "the cat sat on the mat and the dog sat on the log. ";
    auto tok = Tokenizer::train(text, 300, {"<|end|>"});
    if (tok.vocab_size() > 300 || tok.vocab_size() < 270) return "vocabulary of " + std::to_string(tok.vocab_size());
    auto ids = tok.encode("the cat sat on the mat");
    if (ids.size() > 8) return "the training words are not merged: " + std::to_string(ids.size()) + " tokens";
    // Anything comes back: other words, other scripts, broken UTF-8
    for (const std::string& s : {std::string("the dog's log"), std::string("Z\xc3\xbcrich \xe6\x9d\xb1\xe4\xba\xac \xf0\x9f\x98\x80\n\t x"), std::string("\xff\xfe a\xc3"), std::string("")}) {
        if (tok.decode(tok.encode(s)) != s) return "round trip of \"" + s + "\" gives \"" + tok.decode(tok.encode(s)) + "\"";
    }
    auto with = tok.encode("a<|end|>b");
    if (with.size() != 3 || with[1] != tok.token_id("<|end|>")) return "a special token was not recognized";
    if (tok.decode(with) != "ab" || tok.decode(with, true) != "a<|end|>b") return "decoding special tokens";
    if (tok.encode("<|end|>", /*special=*/false).size() < 3) return "a special token was recognized without being asked for";
    // Many special tokens, back to back and among words, and the longer of two that start at one place
    auto two = Tokenizer::train(text, 300, {"<|end|>", "<|end|>!"});
    int64_t end = two.token_id("<|end|>"), bang = two.token_id("<|end|>!");
    std::string many;
    std::vector<int64_t> want;
    for (int i = 0; i < 200; ++i) {
        many += i % 3 == 0 ? "<|end|>!" : "<|end|>";
        want.push_back(i % 3 == 0 ? bang : end);
        if (i % 2) {
            many += " the cat";
            auto words = two.encode(" the cat");
            want.insert(want.end(), words.begin(), words.end());
        }
    }
    if (two.encode(many) != want) return "a run of special tokens was split differently";
    // Each word encodes as it does alone (the word cache)
    std::string repeated;
    std::vector<int64_t> alone;
    for (int i = 0; i < 50; ++i) {
        repeated += " the mat sat";
        auto w = two.encode(" the mat sat");
        alone.insert(alone.end(), w.begin(), w.end());
    }
    if (two.encode(repeated) != alone) return "repeated words encode differently";
    // The most frequent pair is merged first: "th" or "he" or " t", whichever the count says
    auto tiny = Tokenizer::train("ababab ababab", 257);
    if (tiny.token_id("ab") != 256) return "the first merge is not ab";
    TempDir dir("tokenizer");
    tok.save(dir.path + "/tokenizer.json");
    auto again = Tokenizer::from_file(dir.path + "/tokenizer.json");
    for (const char* s : {"the cat sat", "unseen w\xc3\xb6rds", "x<|end|>"}) if (again.encode(s) != tok.encode(s)) return std::string("a saved tokenizer encodes differently: ") + s;
    return expect_throw([&] { Tokenizer::train("a", 100); }, "a vocabulary without room for the bytes");
}

static std::string tokenizer_files() {
    TempDir dir("tokenizer_files");
    // Llama 3's kind: byte-level, its own splitting rule, whole words first, a beginning-of-text token
    const std::string space = "\xc4\xa0";  // a space, spelled as a character
    write_file(dir.path + "/llama.json",
               "{\"added_tokens\": [{\"id\": 12, \"content\": \"<|begin_of_text|>\", \"special\": true}], \"normalizer\": null,"
               " \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": [{\"type\": \"Split\", \"pattern\": {\"Regex\":"
               " \"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}{1,3}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"},"
               " \"behavior\": \"Isolated\", \"invert\": false}, {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"trim_offsets\": true, \"use_regex\": false}]},"
               " \"post_processor\": {\"type\": \"Sequence\", \"processors\": [{\"type\": \"ByteLevel\"}, {\"type\": \"TemplateProcessing\", \"single\":"
               " [{\"SpecialToken\": {\"id\": \"<|begin_of_text|>\", \"type_id\": 0}}, {\"Sequence\": {\"id\": \"A\", \"type_id\": 0}}]}]},"
               " \"model\": {\"type\": \"BPE\", \"ignore_merges\": true, \"vocab\": {\"a\": 0, \"b\": 1, \"c\": 2, \"" + space + "\": 3, \"1\": 4, \"ab\": 5, \"bc\": 6,"
               " \"" + space + "a\": 7, \"" + space + "ab\": 8, \"abc\": 9, \"11\": 10, \"cab\": 11},"
               " \"merges\": [\"b c\", \"a b\", \"" + space + " a\", \"" + space + "a b\", \"1 1\"]}}");
    auto llama = Tokenizer::from_file(dir.path + "/llama.json");
    auto ids = llama.encode("ab ab1111abcb");
    // ab | ' ab' | 111 | 1 | abcb: b c merges before a b
    if (ids != std::vector<int64_t>{12, 5, 8, 10, 4, 4, 0, 6, 1}) return "Llama-style ids" + joined([&] { std::vector<std::string> v; for (auto i : ids) v.push_back(std::to_string(i)); return v; }());
    if (llama.encode("cab") != std::vector<int64_t>{12, 11}) return "a word in the vocabulary was split";
    if (llama.decode(ids) != "ab ab1111abcb") return "Llama-style decoding: " + llama.decode(ids);

    // Llama 2's kind: characters, a visible space, unknown characters as bytes
    const std::string meta = "\xe2\x96\x81";
    write_file(dir.path + "/spm.json",
               "{\"added_tokens\": [{\"id\": 1, \"content\": \"<s>\", \"special\": true}], \"normalizer\": {\"type\": \"Sequence\", \"normalizers\":"
               " [{\"type\": \"Prepend\", \"prepend\": \"" + meta + "\"}, {\"type\": \"Replace\", \"pattern\": {\"String\": \" \"}, \"content\": \"" + meta + "\"}]},"
               " \"pre_tokenizer\": null, \"model\": {\"type\": \"BPE\", \"unk_token\": \"<unk>\", \"byte_fallback\": true, \"vocab\": {\"<unk>\": 0, \"<s>\": 1, \"<0xC3>\": 2,"
               " \"<0xA9>\": 3, \"" + meta + "\": 4, \"h\": 5, \"i\": 6, \"hi\": 7, \"" + meta + "hi\": 8}, \"merges\": [[\"h\", \"i\"], [\"" + meta + "\", \"hi\"]]}}");
    auto spm = Tokenizer::from_file(dir.path + "/spm.json");
    auto got = spm.encode("hi hi\xc3\xa9");
    if (got != std::vector<int64_t>{8, 8, 2, 3}) return "sentencepiece-style ids";
    if (spm.decode(got) != "hi hi\xc3\xa9") return "sentencepiece-style decoding: " + spm.decode(got);
    // A post_processor naming a token the vocabulary lacks used to put id -1 in every encoding
    auto templated = [&](const std::string& name) {
        write_file(dir.path + "/template.json",
                   "{\"added_tokens\": [], \"normalizer\": null, \"pre_tokenizer\": {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"use_regex\": true},"
                   " \"post_processor\": {\"type\": \"TemplateProcessing\", \"single\": [{\"SpecialToken\": {\"id\": \"" + name + "\", \"type_id\": 0}},"
                   " {\"Sequence\": {\"id\": \"A\", \"type_id\": 0}}]}, \"model\": {\"type\": \"BPE\", \"vocab\": {\"a\": 0, \"b\": 1}, \"merges\": []}}");
        return Tokenizer::from_file(dir.path + "/template.json");
    };
    if (templated("b").encode("a") != std::vector<int64_t>{1, 0}) return "a post_processor token";
    CHECK(expect_throw([&] { templated("<missing>"); }, "a post_processor token missing from the vocabulary"));
    write_file(dir.path + "/bad.json", "{\"model\": {\"type\": \"WordPiece\"}}");
    return expect_throw([&] { Tokenizer::from_file(dir.path + "/bad.json"); }, "an unsupported tokenizer");
}

// ---------------------------------------------------------------------------------------------
// Adapters and experts
// ---------------------------------------------------------------------------------------------

// linear_cross_entropy and model.loss against the full logits: same loss and gradients, in chunks of any size
static std::string chunked_loss() {
    for (Device d : devices()) {
        manual_seed(3);
        auto h = normal({2, 7, 5}, 0.0f, 1.0f, d), w = normal({11, 5}, 0.0f, 0.5f, d);
        h->requires_grad = w->requires_grad = true;
        auto t = tensor({1, 0, 10, -100, 3, 3, 7, 2, 9, -100, 0, 5, 6, 1}, {2, 7}, d);
        auto full = fused_cross_entropy(matmul_nt(h, w), t);
        full->backward();
        auto dh = h->grad->detach(), dw = w->grad->detach();
        for (int64_t chunk : {0, 1, 3, 14, 100}) {
            h->grad = w->grad = nullptr;
            auto l = linear_cross_entropy(h, w, t, -100, chunk);
            CHECK(near(l, full, 1e-5f));
            mul_scalar(l, 3.0f)->backward();  // the incoming gradient scales both
            CHECK(near(h->grad, mul_scalar(dh, 3.0f), 1e-5f));
            CHECK(near(w->grad, mul_scalar(dw, 3.0f), 1e-5f));
        }
        // Without gradients it only computes the loss; with them it cannot be differentiated twice
        {
            NoGradGuard no_grad;
            auto l = linear_cross_entropy(h, w, t);
            if (l->requires_grad) return "linear_cross_entropy recorded a graph under NoGradGuard";
            CHECK(near(l, full, 1e-5f));
        }
        auto again = linear_cross_entropy(h, w, t);
        CHECK(expect_throw([&] { autograd::grad({again}, {h}, {}, true, true); }, "a second derivative"));
        // Only ignored rows: a loss of 0, not NaN
        CHECK(near(linear_cross_entropy(h, w, full_like(t, -100.0f)), {0.0f}, 0.0f));
        CHECK(expect_throw([&] { linear_cross_entropy(h, normal({11, 4}, 0.0f, 1.0f, d), t); }, "a weight of another width"));
    }
    // The models' loss() equals the loss of their logits, parameter by parameter
    auto check_model = [](auto& model, const TensorPtr& ids, const TensorPtr& targets) -> std::string {
        model.zero_grad();
        fused_cross_entropy(model.forward(ids), targets)->backward();
        std::vector<std::vector<float>> want;
        for (auto& p : model.parameters()) want.push_back(p->grad ? p->grad->to_vector() : std::vector<float>{});
        auto full = fused_cross_entropy(model.forward(ids), targets)->item();
        model.zero_grad();
        auto l = model.loss(ids, targets);
        if (std::fabs(l->item() - full) > 1e-5f) return "loss " + std::to_string(l->item()) + ", full logits give " + std::to_string(full);
        l->backward();
        size_t i = 0;
        for (auto& p : model.parameters()) {
            if (want[i].empty() != !p->grad) return "a parameter's gradient appeared or vanished";
            if (p->grad) CHECK(near(p->grad, want[i], 1e-5f, 1e-4f));
            ++i;
        }
        return "";
    };
    manual_seed(4);
    ModernTransformer modern(small_config());
    auto ids = id_tensor({1, 2, 3, 4, 5, 6}, {2, 3}), targets = id_tensor({2, 3, 4, 5, 6, 7}, {2, 3});
    CHECK(check_model(modern, ids, targets));
    GPT gpt(13, 8, 8, 2, 1);
    return check_model(gpt, ids, targets);
}

// fused_attention reading [batch, time, heads, dim] memory transposed to [batch, heads, time, dim], with fewer key/value
// heads than query heads, against contiguous inputs with the heads repeated: outputs and all three gradients
static std::string attention_layouts() {
    for (Device d : devices()) {
        for (DType dtype : {DType::Float32, DType::Float16}) {
            if (dtype == DType::Float16 && d != Device::CUDA) continue;
            manual_seed(6);
            const int64_t B = 2, S = 5, H = 6, Hkv = 2, D = 8;
            auto base_q = normal({B, S, H, D}, 0.0f, 1.0f, d), base_k = normal({B, S, Hkv, D}, 0.0f, 1.0f, d),
                 base_v = normal({B, S, Hkv, D}, 0.0f, 1.0f, d), w = normal({B, H, S, D}, 0.0f, 1.0f, d);
            for (auto* t : {&base_q, &base_k, &base_v}) {
                *t = (*t)->to(d, dtype);
                (*t)->requires_grad = true;
            }
            std::vector<std::vector<float>> want, got;
            for (int strided = 0; strided < 2; ++strided) {
                for (auto* t : {&base_q, &base_k, &base_v}) (*t)->grad = nullptr;
                AutocastGuard autocast(dtype);
                auto q = transpose(base_q, 1, 2), k = transpose(base_k, 1, 2), v = transpose(base_v, 1, 2);
                if (!strided) {
                    // The reference: contiguous, every query head with its own copy of its key/value head
                    q = contiguous(q);
                    k = repeat_kv(contiguous(k), H / Hkv);
                    v = repeat_kv(contiguous(v), H / Hkv);
                }
                auto out = fused_attention(q, k, v, nullptr, /*causal=*/true, 0.35f);
                sum(mul(cast(out, DType::Float32), w))->backward();
                auto& r = strided ? got : want;
                r = {out->to_vector(), base_q->grad->to_vector(), base_k->grad->to_vector(), base_v->grad->to_vector()};
            }
            float tol = dtype == DType::Float32 ? 1e-5f : 2e-2f;
            const char* names[] = {"output", "dq", "dk", "dv"};
            for (int i = 0; i < 4; ++i) {
                auto e = near(got[(size_t)i], want[(size_t)i], tol, tol);
                if (!e.empty()) return std::string(names[i]) + (d == Device::CUDA ? " on CUDA" : " on the CPU") + (dtype == DType::Float16 ? " fp16: " : ": ") + e;
            }
        }
    }
    return "";
}

// A model of one's own, loaded by rules: an embedding, and layers of a Linear (torch layout, rows reordered) and two
// projections a checkpoint packs into one tensor stored [in, out]
struct OwnLayer : public Module {
    Linear fc{3, 3}, q{3, 2, 0.0f, false}, k{3, 2, 0.0f, false};
    void visit(ModuleVisitor& v) override {
        v.module("fc", fc);
        v.module("q", q);
        v.module("k", k);
    }
};
struct OwnModel : public Module {
    Embedding emb{5, 3};
    std::vector<std::shared_ptr<OwnLayer>> layers{std::make_shared<OwnLayer>(), std::make_shared<OwnLayer>()};
    void visit(ModuleVisitor& v) override {
        v.module("emb", emb);
        for (size_t i = 0; i < layers.size(); ++i) v.module("layers." + std::to_string(i), *layers[i]);
    }
};

static std::string rule_checkpoints() {
    using pretrained::Rule;
    TempDir dir("rules");
    Weights w;
    add_weight(w, "embed.weight", {5, 3});
    for (int l = 0; l < 2; ++l) {
        const std::string p = "blocks." + std::to_string(l) + ".";
        add_weight(w, p + "dense.weight", {3, 3});  // [out, in]
        add_weight(w, p + "dense.bias", {3});
        add_weight(w, p + "qk.weight", {3, 4});  // [in, q | k]
        add_weight(w, p + "rotary.inv_freq", {2});
    }
    save_weights(w, dir.path + "/model.safetensors");
    const std::vector<int64_t> order = {2, 0, 1};
    const std::vector<Rule> rules = {
        {"embed.weight", "emb.weight"},
        Rule("blocks.{i}.dense.weight", "layers.{i}.fc.weight").reorder_rows(order),
        Rule("blocks.{i}.dense.bias", "layers.{i}.fc.bias").reorder_rows(order),
        Rule::split("blocks.{i}.qk.weight", {"layers.{i}.q.weight", "layers.{i}.k.weight"}, 1).as_stored(),
        Rule::ignore("blocks.{i}.rotary.inv_freq"),
    };
    NoGradGuard no_grad;
    OwnModel m;
    load_pretrained(m, dir.path, rules);
    CHECK(near(m.emb.weight, w.at("embed.weight").second, 0.0f, 0.0f));
    for (int l = 0; l < 2; ++l) {
        const std::string p = "blocks." + std::to_string(l) + ".";
        const auto& dense = w.at(p + "dense.weight").second;
        const auto& bias = w.at(p + "dense.bias").second;
        const auto& qk = w.at(p + "qk.weight").second;
        std::vector<float> fc, b, q, k;
        for (int i = 0; i < 3; ++i)
            for (int o = 0; o < 3; ++o) fc.push_back(dense[(size_t)(order[(size_t)o] * 3 + i)]);  // W[i][o] = torch[order[o]][i]
        for (int o = 0; o < 3; ++o) b.push_back(bias[(size_t)order[(size_t)o]]);
        for (int i = 0; i < 3; ++i)
            for (int c = 0; c < 2; ++c) {
                q.push_back(qk[(size_t)(i * 4 + c)]);
                k.push_back(qk[(size_t)(i * 4 + 2 + c)]);
            }
        auto& layer = *m.layers[(size_t)l];
        CHECK(near(layer.fc.W, fc, 0.0f, 0.0f));
        CHECK(near(layer.fc.b, b, 0.0f, 0.0f));
        CHECK(near(layer.q.W, q, 0.0f, 0.0f));
        CHECK(near(layer.k.W, k, 0.0f, 0.0f));
    }
    // The same rules backwards give the checkpoint again, without the ignored tensors
    auto back = pretrained_tensors(m, rules);
    if (back.size() != 7) return "pretrained_tensors wrote " + std::to_string(back.size()) + " tensors";
    for (const auto& [name, t] : back) {
        auto it = w.find(name);
        if (it == w.end()) return "pretrained_tensors wrote " + name;
        if (t->shape != it->second.first) return name + " has the wrong shape";
        CHECK(near(t, it->second.second, 0.0f, 0.0f));
    }
    // Each model tensor keeps its dtype
    OwnModel half;
    half.to(Device::CPU, DType::Float16);
    load_pretrained(half, dir.path, rules);
    if (half.layers[1]->fc.W->dtype != DType::Float16) return "loading changed the dtype";
    CHECK(near(half.layers[1]->fc.W->to(Device::CPU, DType::Float32), m.layers[1]->fc.W->to_vector(), 1e-2f, 1e-2f));

    // Errors name the tensors involved
    auto error = [&](const std::vector<Rule>& r) -> std::string {
        OwnModel fresh;
        try {
            load_pretrained(fresh, dir.path, r);
        } catch (const std::exception& e) {
            return e.what();
        }
        return "";
    };
    auto fewer = rules;
    fewer.pop_back();  // no rule for the rotary buffers
    if (error(fewer).find("blocks.1.rotary.inv_freq") == std::string::npos) return "a tensor without a rule: " + error(fewer);
    OwnModel subset;
    load_pretrained(subset, dir.path, fewer, /*strict=*/false);
    CHECK(near(subset.emb.weight, w.at("embed.weight").second, 0.0f, 0.0f));
    auto misplaced = rules;
    misplaced.erase(misplaced.begin() + 1);
    misplaced[0] = Rule("embed.weight", "layers.0.fc.weight");  // [5, 3] for a [3, 3] Linear weight
    auto e = error(misplaced);
    if (e.find("[3, 5] after transposing") == std::string::npos || e.find("emb.weight") == std::string::npos) return "wrong shapes: " + e;
    CHECK(expect_throw([&] { pretrained_tensors(m, std::vector<Rule>(rules.begin() + 1, rules.end())); }, "saving a model tensor no rule writes"));
    w.erase("blocks.1.dense.bias");
    save_weights(w, dir.path + "/model.safetensors");
    e = error(rules);
    if (e.find("layers.1.fc.bias") == std::string::npos || e.find("blocks.1.dense.bias") == std::string::npos) return "a missing tensor: " + e;
    return "";
}

// The flash kernels (fp16 on tensor cores) against the GEMM path they replace: outputs and the three gradients at odd lengths, causal or not, with past keys, a mask, shared
// key/value heads, heads read in place from [batch, time, heads, dim] memory, several head dims (above 64 the
// key/value kernel runs two warps a block), and dQ alone (keys and values that need no gradient)
static std::string flash_attention() {
#ifndef USE_CUDA
    return "";
#else
    if (!has_cuda()) return "";
    struct Case { int64_t B, H, Hkv, Sq, Sk, D; bool causal, masked, strided, q_only = false; };
    const Case cases[] = {
        {2, 4, 2, 37, 37, 64, true, false, false},  {2, 4, 4, 37, 37, 64, false, false, true},
        {1, 6, 2, 5, 40, 32, true, false, false},   {2, 2, 1, 70, 70, 128, true, true, false},
        {1, 3, 3, 33, 33, 48, false, true, true},   {3, 2, 2, 16, 16, 16, true, false, true},
        {1, 2, 1, 129, 129, 64, true, false, true}, {1, 4, 2, 45, 45, 96, true, true, false},
        {2, 2, 2, 50, 50, 80, false, false, true},  {1, 3, 1, 21, 52, 112, true, false, false},
        {2, 4, 2, 40, 40, 64, true, false, false, true},
    };
    for (const auto& c : cases) {
        manual_seed(31);
        auto make = [&](int64_t heads, int64_t len, bool grad) {
            // [B, len, heads, D] memory seen as [B, heads, len, D] when strided
            auto t = c.strided ? normal({c.B, len, heads, c.D}, 0.0f, 1.0f, Device::CUDA) : normal({c.B, heads, len, c.D}, 0.0f, 1.0f, Device::CUDA);
            t = t->to(Device::CUDA, DType::Float16);
            t->requires_grad = grad;
            return t;
        };
        auto q0 = make(c.H, c.Sq, true), k0 = make(c.Hkv, c.Sk, !c.q_only), v0 = make(c.Hkv, c.Sk, !c.q_only);
        auto w = normal({c.B, c.H, c.Sq, c.D}, 0.0f, 1.0f, Device::CUDA);
        TensorPtr mask;
        if (c.masked) {
            auto u = uniform({c.B, 1, c.Sq, c.Sk}, 0.0f, 1.0f, Device::CUDA);
            mask = add(mul_scalar(lt(u, 0.3f), -1e9f), mul_scalar(u, 0.5f));  // some keys blocked, the rest biased
        }
        std::vector<std::vector<float>> result[2];
        for (int flash = 0; flash < 2; ++flash) {
            cuda::set_attention_flash(flash == 1);
            for (auto& t : {q0, k0, v0}) t->grad = nullptr;
            AutocastGuard autocast(DType::Float16);
            auto view = [&](const TensorPtr& t) { return c.strided ? transpose(t, 1, 2) : t; };
            auto out = fused_attention(view(q0), view(k0), view(v0), mask, c.causal, 0.3f, c.Sk - c.Sq);
            sum(mul(cast(out, DType::Float32), w))->backward();
            result[flash] = {out->to_vector(), q0->grad->to_vector()};
            if (c.q_only && (k0->grad || v0->grad)) return "keys or values that need no gradient got one";
            if (!c.q_only) result[flash].insert(result[flash].end(), {k0->grad->to_vector(), v0->grad->to_vector()});
        }
        cuda::set_attention_flash(true);
        const char* names[] = {"output", "dq", "dk", "dv"};
        for (size_t i = 0; i < result[0].size(); ++i) {
            auto e = near(result[1][i], result[0][i], 4e-3f, 1e-2f);
            if (!e.empty()) {
                return std::string(names[i]) + " (D " + std::to_string(c.D) + ", Sq " + std::to_string(c.Sq) + ", Sk " +
                       std::to_string(c.Sk) + (c.causal ? ", causal" : "") + (c.masked ? ", masked" : "") +
                       (c.strided ? ", strided" : "") + "): " + e;
            }
        }
    }
    return "";
#endif
}

static std::string lora() {
    manual_seed(11);
    auto c = small_config();
    ModernTransformer model(c);
    model.eval();
    auto ids = id_tensor({1, 2, 3, 4, 5, 6}, {2, 3});
    auto before = model.forward(ids)->detach();
    int n = add_lora(model, 2, 4.0f, {"W_q", "W_v"});
    if (n != 4) return "add_lora adapted " + std::to_string(n) + " layers";
    CHECK(near(model.forward(ids), before, 1e-6f));  // B starts at zero
    auto params = trainable_parameters(model);
    if (params.size() != 8) return "trainable parameters: " + std::to_string(params.size());
    std::vector<std::vector<float>> frozen;
    for (auto& p : model.parameters()) if (!p->requires_grad) frozen.push_back(p->to_vector());

    Adam opt(0.05f);
    float first = 0.0f, last = 0.0f;
    for (int step = 0; step < 10; ++step) {
        model.zero_grad();
        auto loss = fused_cross_entropy(model.forward(ids), id_tensor({2, 3, 4, 5, 6, 7}, {2, 3}));
        loss->backward();
        (step == 0 ? first : last) = loss->item();
        opt.step(params);
    }
    if (!(last < first)) return "adapters did not learn";
    size_t i = 0;
    for (auto& p : model.parameters()) {
        if (p->requires_grad) continue;
        if (p->grad) return "a frozen parameter got a gradient";
        CHECK(near(p, frozen[i++], 0.0f, 0.0f));
    }
    auto tuned = model.forward(ids)->detach();
    if (near(tuned, before, 1e-4f).empty()) return "training changed nothing";

    TempDir dir("lora");
    save_lora(model, dir.path + "/a.safetensors");
    manual_seed(11);
    ModernTransformer fresh(c);
    fresh.eval();
    load_lora(fresh, dir.path + "/a.safetensors");
    CHECK(near(fresh.forward(ids), tuned, 1e-5f));
    merge_lora(model);
    CHECK(near(model.forward(ids), tuned, 1e-4f, 1e-4f));
    if (!trainable_parameters(model).empty()) return "adapters left after merging";
    CHECK(expect_throw([&] { add_lora(model, 2, 1.0f, {"no_such_layer"}); }, "a target that matches nothing"));

    // Dropout touches the adapter only in training
    Linear l(4, 3);
    l.enable_lora(2, 2.0f, 0.5f);
    l.lora_B->fill_(1.0f);
    auto x = ones({1, 4});
    l.eval();
    CHECK(near(l.forward(x), l.forward(x), 0.0f, 0.0f));
    l.train();
    bool differs = false;
    auto y = l.forward(x);
    for (int k = 0; k < 20; ++k) differs = differs || !near(l.forward(x), y, 1e-6f).empty();
    if (!differs) return "LoRA dropout never dropped";

    // Merging into a half-precision weight (model.to(device, Float16)) used to throw on the dtype
    for (Device d : devices()) {
        Linear h(4, 3);
        h.enable_lora(2, 2.0f);
        h.lora_B->fill_(0.25f);
        h.to(d, DType::Float16);
        auto xd = ones({2, 4})->to(d);
        auto adapted = h.forward(xd)->detach();
        h.merge_lora();
        if (h.W->dtype != DType::Float16 || h.lora_A) return "merge_lora changed the weight's dtype or kept the adapter";
        CHECK(near(h.forward(xd), adapted, 1e-2f, 1e-2f));
    }
    // Under autocast, an adapted layer's output stays in half precision, so attention after it does too
    if (has_cuda()) {
        Linear g(8, 6);
        g.enable_lora(2, 2.0f);
        g.lora_B->fill_(0.1f);
        g.to(Device::CUDA);
        auto xc = randn({3, 8}, Device::CUDA, DType::Float32, false);
        auto full = g.forward(xc)->detach();
        AutocastGuard ac(DType::Float16);
        auto half = g.forward_autocast(xc);
        if (half->dtype != DType::Float16) return "an adapted layer under autocast returned fp32";
        CHECK(near(half, full, 2e-2f, 2e-2f));
    }
    return "";
}

// SelfAttention against attention written out, and the file readers on good and broken files
static std::string attention_and_files() {
    manual_seed(5);
    SelfAttention attn(4, /*causal=*/true);
    auto x = normal({1, 3, 4}, 0.0f, 1.0f);
    {
        NoGradGuard no_grad;
        auto q = attn.W_q.forward(x), k = attn.W_k.forward(x), v = attn.W_v.forward(x);
        auto scores = div_scalar(matmul(q, transpose(k, -2, -1)), 2.0f);  // sqrt(d_k) = 2
        auto want = matmul(softmax(causal_mask(scores)), v);
        CHECK(near(attn.forward(x), want, 1e-5f));
        // A [time, d_model] input is one sequence
        CHECK(near(attn.forward(reshape(x, {3, 4})), reshape(want, {3, 4}), 1e-5f));
    }

    TempDir dir("files");
    write_file(dir.path + "/five", "hello");
    {
        MappedFile f(dir.path + "/five");
        if (f.size() != 5 || std::string(reinterpret_cast<const char*>(f.data()), 5) != "hello") return "MappedFile read other bytes";
    }
    write_file(dir.path + "/empty", "");
    if (MappedFile(dir.path + "/empty").size() != 0) return "an empty MappedFile has bytes";
    CHECK(expect_throw([&] { MappedFile(dir.path + "/missing"); }, "a missing file"));
    CHECK(expect_throw([&] { MappedFile m(dir.path); }, "a directory"));

    auto a = tensor({1, 2, 3, 4, 5, 6}, {2, 3});
    io::save_safetensors(dir.path + "/t.safetensors", {{"a", a}});
    {
        io::SafeTensorsFile f(dir.path + "/t.safetensors");
        if (!f.has("a") || f.has("b") || f.entries().size() != 1) return "SafeTensorsFile entries";
        CHECK(near(f.read("a"), a, 0.0f));
        CHECK(expect_throw([&] { f.read("b"); }, "reading a tensor the file lacks"));
    }
    // Cut short, or with a header longer than the file
    std::ifstream in(dir.path + "/t.safetensors", std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    write_file(dir.path + "/cut.safetensors", bytes.substr(0, bytes.size() - 4));
    CHECK(expect_throw([&] { io::SafeTensorsFile(dir.path + "/cut.safetensors"); }, "a truncated safetensors file"));
    std::string long_header = bytes;
    long_header[6] = 1;  // the header length's seventh byte: 2^48 bytes
    write_file(dir.path + "/long.safetensors", long_header);
    CHECK(expect_throw([&] { io::SafeTensorsFile(dir.path + "/long.safetensors"); }, "a header longer than the file"));
    write_file(dir.path + "/tiny.safetensors", "abc");
    return expect_throw([&] { io::SafeTensorsFile(dir.path + "/tiny.safetensors"); }, "a file shorter than its header length");
}

// MARS: shapes, learning a simple motion, and rollout past its context
static std::string mars_model() {
    manual_seed(9);
    MARSConfig c;
    c.action_dim = 3;
    c.d_model = 8;
    c.n_heads = 2;
    c.n_layers = 1;
    c.max_seq_len = 6;
    MARS model(c);
    CHECK(shape_is(model.forward(zeros({2, 5, 3})), {2, 5, 3}));
    CHECK(shape_is(model.forward(zeros({5, 3})), {5, 3}));
    CHECK(expect_throw([&] { model.forward(zeros({1, 7, 3})); }, "a sequence past max_seq_len"));
    CHECK(expect_throw([&] { model.forward(zeros({1, 5, 4})); }, "the wrong action_dim"));
    CHECK(expect_throw([&] { model.compute_loss(zeros({1, 1, 3})); }, "a one-frame trajectory"));
    // A trajectory moving at constant speed: next-frame prediction should learn it
    std::vector<float> v;
    for (int t = 0; t < 6; ++t)
        for (int k = 0; k < 3; ++k) v.push_back(0.1f * (float)t * (float)(k + 1));
    auto traj = tensor(v, {1, 6, 3});
    Adam opt(0.01f);
    auto params = model.parameters();
    float first = 0.0f, last = 0.0f;
    for (int step = 0; step < 60; ++step) {
        model.zero_grad();
        auto loss = model.compute_loss(traj);
        loss->backward();
        (step == 0 ? first : last) = loss->item();
        opt.step(params);
    }
    if (!(last < 0.5f * first)) return "MARS did not learn: loss " + std::to_string(first) + " -> " + std::to_string(last);
    // Rollout keeps the seed, adds frames along time, and slides past max_seq_len
    auto seed = slice(traj, 1, 0, 4);
    auto rolled = model.rollout(seed, 5);
    CHECK(shape_is(rolled, {1, 9, 3}));
    CHECK(near(slice(rolled, 1, 0, 4), seed, 0.0f));
    if (rolled->requires_grad) return "rollout recorded a graph";
    return "";
}

static std::string no_bias_linear() {
    Linear l(3, 2, 0.0f, /*use_bias=*/false);
    if (l.b || l.parameters().size() != 1) return "a bias-free layer has a bias";
    for (Device d : devices()) {
        l.to(d);
        auto x = input({2, 5, 3})->to(d);
        CHECK(near(l.forward(x), matmul(x, l.W), 1e-6f));
        sum(square(l.forward(x)))->backward();
        if (!l.W->grad) return "no gradient";
        l.zero_grad();
    }
    Linear with(3, 2, 0.5f);
    return near(with.b, {0.5f, 0.5f});
}

static std::string experts() {
    manual_seed(21);
    const int D = 6, E = 4;
    MixtureOfExperts moe(D, 8, E, 2);
    for (Device d : devices()) {
        moe.to(d);
        auto x = input({2, 5, D})->to(d);
        auto y = moe.forward(x);
        CHECK(shape_is(y, {2, 5, D}));
        // Token by token
        auto probs = softmax(moe.router.forward(reshape(x, {10, D})))->to_vector();
        std::vector<float> want;
        Ids used((size_t)E, 0);
        {
            NoGradGuard no_grad;
            for (int t = 0; t < 10; ++t) {
                const float* p = probs.data() + t * E;
                std::vector<int> order(E);
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](int a, int b) { return p[a] > p[b]; });
                auto xt = contiguous(narrow(reshape(x, {10, D}), 0, t, 1));
                auto total = zeros({1, D}, d);
                for (int k = 0; k < 2; ++k) {
                    total = total + moe.experts[(size_t)order[(size_t)k]]->forward(xt) * (p[order[(size_t)k]] / (p[order[0]] + p[order[1]]));
                    ++used[(size_t)order[(size_t)k]];
                }
                auto v = total->to_vector();
                want.insert(want.end(), v.begin(), v.end());
            }
        }
        CHECK(near(y->to_vector(), want, 1e-4f, 1e-4f));
        if (used != moe.tokens_per_expert) return "tokens_per_expert";
        sum(square(y) + moe.aux_loss)->backward();
        if (!moe.router.W->grad) return "the router got no gradient";
        for (int e = 0; e < E; ++e) if ((moe.experts[(size_t)e]->w_up.W->grad != nullptr) != (used[(size_t)e] > 0)) return "expert gradients";
        moe.zero_grad();
    }
    moe.to(Device::CPU);
    // Gradients, away from where the choice of experts changes
    auto x = input({1, 3, D});
    auto err = dummygrad::gradcheck([&](const TensorList& in) { return moe.forward(in[0]); }, {x});
    if (!err.empty()) return err;
    // The balance loss is 1 when the router is indifferent, and the number of experts when one takes everything
    moe.router.W->fill_(0.0f);
    moe.forward(x);
    CHECK(scalar(moe.aux_loss, 1.0f, 1e-5f));
    MixtureOfExperts one(D, 8, E, 1);
    one.router.W->fill_(0.0f);
    for (int i = 0; i < D; ++i) one.router.W->data_ptr<float>()[i * E + 2] = 30.0f;
    one.forward(ones({4, D}));
    CHECK(scalar(one.aux_loss, (float)E, 1e-4f));
    return expect_throw([] { MixtureOfExperts(4, 4, 2, 3); }, "top_k above the number of experts");
}

// ---------------------------------------------------------------------------------------------
// Data loading and memory
// ---------------------------------------------------------------------------------------------

static std::string prefetching() {
    // In order, whichever worker is faster
    for (int workers : {1, 3}) {
        Prefetcher<int64_t> p([](int64_t i) {
            std::this_thread::sleep_for(std::chrono::microseconds((i * 37) % 5 * 50));
            return i * i;
        }, 20, workers, 3);
        int64_t v = -1;
        for (int64_t i = 0; i < 20; ++i) if (!p.next(v) || v != i * i) return "item " + std::to_string(i);
        if (p.next(v)) return "an item past the end";
    }
    // Never more than `ahead` items before they are taken
    {
        std::atomic<int64_t> made{0};
        Prefetcher<int64_t> p([&](int64_t i) { return ++made, i; }, -1, 2, 3);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (made > 3) return "made " + std::to_string(made) + " items ahead";
    }
    // An exception comes in place of its item; later items still come
    Prefetcher<int> bad([](int64_t i) -> int {
        if (i == 2) throw std::runtime_error("bad item");
        return (int)i;
    }, 5, 2, 2);
    std::vector<int> got;
    int errors = 0, v = 0;
    for (int i = 0; i < 5; ++i) {
        try {
            bad.next(v);
            got.push_back(v);
        } catch (const std::runtime_error&) {
            ++errors;
        }
    }
    if (errors != 1 || got != std::vector<int>{0, 1, 3, 4}) return "exceptions";
    // Destroyed with work left
    Prefetcher<int> endless([](int64_t i) { return (int)i; }, -1, 2);
    endless.next(v);
    // Workers record no graphs and leave the cores to the main thread
    Prefetcher<int> modes([](int64_t) { return (grad_enabled() ? 1 : 0) + (parallel_detail::in_parallel_region() ? 0 : 2); }, 1);
    modes.next(v);
    return v == 0 ? "" : "worker modes " + std::to_string(v);
}

struct Squares : Dataset {
    int64_t size() const override { return 10; }
    Batch get(int64_t i) const override {
        if (i == 7 && fail) throw std::runtime_error("cannot read sample 7");
        return {tensor({(float)i, (float)(i * i)}, {2}), scalar_tensor((float)-i)};
    }
    bool fail = false;
};

static std::string data_workers() {
    auto X = reshape(arange(0, 30), {10, 3}), Y = arange(0, 10);
    auto run_epochs = [&](DataLoader& loader) {
        std::vector<float> seen;
        for (int64_t epoch = 0; epoch < 2; ++epoch) {
            loader.set_epoch(epoch);
            for (auto [x, y] : loader) {
                for (float f : x->to_vector()) seen.push_back(f);
                for (float f : y->to_vector()) seen.push_back(f);
            }
        }
        return seen;
    };
    for (Device d : devices()) {
        DataLoader plain(X, Y, 4, true, 3, false, d);
        auto want = run_epochs(plain);
        if (want.size() != 2 * 40) return "an epoch is incomplete";
        for (int workers : {1, 3}) {
            DataLoader loader(X, Y, 4, true, 3, false, d);
            loader.prefetch(workers, 2);
            CHECK(near(run_epochs(loader), want, 0.0f));
        }
    }
    // A dataset's samples, stacked
    auto squares = std::make_shared<Squares>();
    DataLoader samples(squares, 4, /*shuffle=*/false);
    Batch b = samples.batch(1);
    CHECK(shape_is(b.inputs, {4, 2}));
    CHECK(near(b.inputs, {4, 16, 5, 25, 6, 36, 7, 49}));
    CHECK(near(b.targets, {-4, -5, -6, -7}));
    if (samples.batch(2).inputs->shape[0] != 2) return "the last batch";
    samples.prefetch(2);
    squares->fail = true;
    int batches = 0;
    CHECK(expect_throw([&] { for (auto [x, y] : samples) { (void)x; (void)y; ++batches; } }, "a sample that cannot be read"));
    if (batches != 1) return "an error came at the wrong batch";
    // Leaving a loop early
    squares->fail = false;
    for (auto [x, y] : samples) {
        if (x && y) break;
    }
    return "";
}

static std::string token_files() {
    TempDir dir("tokens");
    std::vector<uint16_t> ids(1000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (uint16_t)(i * 7 % 600);
    const std::string path = dir.path + "/t.bin";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(ids.data()), 2000);
    auto data = TokenDataset::from_file(path);
    if (data.size() != 1000 || data.token(999) != (int32_t)ids[999] || data.vocab_size() != 600) return "mapped tokens";
    auto halves = data.split(0.5);
    if (halves.second.size() != 500 || halves.second.token(0) != (int32_t)ids[500]) return "split";
    // Batches depend on the seed and their number, not on the workers
    auto draw = [&](int workers, int64_t first) {
        TokenLoader loader(halves.first, 3, 5, 42, Device::CPU, workers, 2, first);
        std::vector<float> out;
        for (int i = 0; i < 4; ++i) {
            Batch b = loader.next();
            auto x = b.inputs->to_vector(), y = b.targets->to_vector();
            for (size_t k = 0; k + 1 < x.size(); ++k) if ((k + 1) % 5 != 0 && y[k] != x[k + 1]) return std::vector<float>();
            out.insert(out.end(), x.begin(), x.end());
        }
        return out;
    };
    auto one = draw(1, 0), three = draw(3, 0), later = draw(2, 2);
    if (one.empty()) return "targets are not the inputs shifted by one";
    CHECK(near(three, one, 0.0f));
    CHECK(near(std::vector<float>(later.begin(), later.begin() + 30), std::vector<float>(one.begin() + 30, one.end()), 0.0f));
    CHECK(expect_throw([&] { TokenDataset::from_file(dir.path + "/missing.bin"); }, "a missing file"));
    return expect_throw([&] { data.token(1000); }, "a token past the end");
}

// A driver with a limit, handing out addresses nobody touches
struct FakeMemory {
    size_t limit, held = 0;
    uintptr_t next = (uintptr_t)1 << 30;
    std::map<uintptr_t, size_t> segments;
    void* allocate(size_t bytes) {
        if (held + bytes > limit) return nullptr;
        uintptr_t p = next;
        next += bytes + 4096;
        segments[p] = bytes;
        held += bytes;
        return reinterpret_cast<void*>(p);
    }
    void release(void* p) {
        held -= segments.at(reinterpret_cast<uintptr_t>(p));
        segments.erase(reinterpret_cast<uintptr_t>(p));
    }
};

static std::string block_pool() {
    const size_t MB = (size_t)1 << 20;
    {
        FakeMemory m{400 * MB};
        BlockPool pool([&](size_t b) { return m.allocate(b); }, [&](void* p) { m.release(p); });
        std::map<uintptr_t, size_t> live;
        std::mt19937 rng(3);
        for (int step = 0; step < 20000; ++step) {
            if (live.empty() || rng() % 100 < 52) {
                // Sizes from bytes to tens of MB
                size_t bytes = (size_t)(rng() % 1000) << (rng() % 16);
                void* p = pool.allocate(bytes);
                if (!p) continue;
                auto at = reinterpret_cast<uintptr_t>(p);
                if (at % 512) return "unaligned block";
                auto seg = m.segments.upper_bound(at);
                if (seg == m.segments.begin()) return "a block outside every segment";
                --seg;
                if (at + bytes > seg->first + seg->second) return "a block past the end of its segment";
                auto after = live.lower_bound(at);
                if (after != live.end() && at + bytes > after->first) return "a block overlaps the next one";
                if (after != live.begin() && std::prev(after)->first + std::max<size_t>(1, std::prev(after)->second) > at) return "a block overlaps the one before";
                live[at] = bytes;
            } else {
                auto it = live.begin();
                std::advance(it, (long)(rng() % live.size()));
                if (!pool.free(reinterpret_cast<void*>(it->first))) return "a live block was unknown";
                live.erase(it);
            }
            if (step % 1000 == 999) pool.release_unused();
            size_t wanted = 0;
            if (step % 500 == 0) {
                for (auto& b : live) wanted += b.second;
                if (pool.in_use() < wanted || pool.in_use() > pool.reserved() || pool.reserved() != m.held) return "the books do not balance";
            }
        }
        if (pool.free(reinterpret_cast<void*>((uintptr_t)12345))) return "an unknown pointer was freed";
        void* twice = pool.allocate(100);
        if (!pool.free(twice) || pool.free(twice)) return "a block was freed twice";
        for (auto& b : live) if (!pool.free(reinterpret_cast<void*>(b.first))) return "a live block was unknown";
        if (pool.in_use() != 0) return "memory in use after everything was freed";
        pool.release_unused();
        if (m.held != 0 || pool.reserved() != 0) return "neighbours were not joined back into whole segments";
    }
    FakeMemory m{200 * MB};
    BlockPool pool([&](size_t b) { return m.allocate(b); }, [&](void* p) { m.release(p); });
    // Memory freed at one size serves others, and joins up again
    void* a = pool.allocate(60 * MB);
    pool.free(a);
    void *b = pool.allocate(25 * MB), *c = pool.allocate(25 * MB);
    if (pool.reserved() != 60 * MB) return "a free block was not split";
    pool.free(b);
    pool.free(c);
    if (pool.allocate(60 * MB) != a || pool.reserved() != 60 * MB) return "free neighbours were not joined";
    // A repeated pattern stops growing after its first round
    size_t reserved = 0;
    for (int round = 0; round < 50; ++round) {
        std::vector<void*> blocks;
        for (size_t s : {3000, 70000, 3000, 2000000, 512, 9000000, 70000}) blocks.push_back(pool.allocate(s));
        for (void* p : blocks) pool.free(p);
        if (round == 0) reserved = pool.reserved();
        if (pool.reserved() != reserved) return "a repeated pattern kept growing";
    }
    // Small and large blocks live in separate segments, and running out returns null
    if (pool.allocate(500 * MB)) return "more memory than there is";
    void* small = pool.allocate(100);
    size_t before = pool.reserved();
    pool.release_unused();
    if (pool.reserved() >= before || !pool.free(small)) return "unused segments were kept";
    return "";
}

// Steps with changing sizes reuse memory instead of reserving more
static std::string cuda_memory() {
    if (!has_cuda()) return "";
    CUDACachingAllocator::get().empty_cache();
    auto base = cuda_memory_stats();
    size_t peak = 0;
    for (int64_t n : {1000, 900, 1100, 500, 1050, 700}) {
        auto a = ones({n, 1024}, Device::CUDA), b = a + a;
        peak = std::max(peak, cuda_memory_stats().in_use - base.in_use);
    }
    auto s = cuda_memory_stats();
    if (s.in_use != base.in_use) return "memory in use after the tensors are gone";
    if (s.reserved > base.reserved + 2 * peak + ((size_t)40 << 20)) return "reserved " + std::to_string(s.reserved >> 20) + " MB";
    // Copies to the GPU that do not wait still arrive whole and in order
    TensorList sent;
    for (int i = 0; i < 20; ++i) sent.push_back(tensor(std::vector<float>(5000, (float)i), {5000})->to(Device::CUDA));
    for (int i = 0; i < 20; ++i) if (amin(sent[(size_t)i])->item() != (float)i || amax(sent[(size_t)i])->item() != (float)i) return "copy " + std::to_string(i);
    return "";
}

int main(int argc, char** argv) {
    if (argc > 1) g_filter = argv[1];
    manual_seed(0);
    std::cout << "dummygrad model test suite (CUDA " << (has_cuda() ? "available" : "not available") << ")\n";
    run("operators", operators);
    run("indexing", indexing);
    run("index_assignment", index_assignment);
    run("printing", printing);
    run("kv_cache", kv_cache);
    run("generation", generation);
    run("sampling", sampling);
    run("beam_search", beams);
    run("json", json_values);
    run("llama_checkpoints", llama_checkpoints);
    run("gpt2_checkpoints", gpt2_checkpoints);
    run("rule_checkpoints", rule_checkpoints);
    run("tokenizer_splitting", tokenizer_splitting);
    run("tokenizer_training", tokenizer_training);
    run("tokenizer_files", tokenizer_files);
    run("attention_and_files", attention_and_files);
    run("mars", mars_model);
    run("no_bias_linear", no_bias_linear);
    run("chunked_loss", chunked_loss);
    run("attention_layouts", attention_layouts);
    run("flash_attention", flash_attention);
    run("lora", lora);
    run("experts", experts);
    run("prefetching", prefetching);
    run("data_workers", data_workers);
    run("token_files", token_files);
    run("block_pool", block_pool);
    run("cuda_memory", cuda_memory);
    return report();
}
