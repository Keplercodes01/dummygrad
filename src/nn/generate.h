#pragma once
// Text generation with a KV cache, for any model with blocks, max_seq_len and forward_cached (GPT,
// ModernTransformer).
//
//   GenerateOptions o;
//   o.max_new_tokens = 100;
//   o.temperature = 0.8f;
//   o.top_p = 0.95f;
//   o.stop_sequences = {tok.encode("\n\n")};       // also: penalties, no_repeat_ngram_size, logit_bias,
//                                                  // logits_processor (constrained decoding)
//   auto ids = generate(model, prompt, o);          // [batch, time + up to 100]
//
//   auto best = beam_search(model, prompt, {});     // the most likely continuations

#include "functional.h"
#include "kv_cache.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct GenerateOptions {
    int64_t max_new_tokens = 64;
    float temperature = 1.0f;         // 0: always the most likely token
    int64_t top_k = 0;                // draw from the k most likely tokens only (0: all)
    float top_p = 1.0f;               // draw from the fewest most likely tokens whose probabilities add up to top_p
    float min_p = 0.0f;               // drop tokens less than min_p times as likely as the most likely one
    float repetition_penalty = 1.0f;  // above 1: tokens the row already contains become less likely
    std::vector<int64_t> eos;         // a row ends with any of these tokens
    int64_t pad = 0;                  // fills rows after their end
    // Called with every step's tokens, one per row (pad for rows that have ended); false stops
    std::function<bool(const std::vector<int64_t>&)> on_tokens;

    // OpenAI-style penalties on the generated tokens (not the prompt): logit -= frequency_penalty * count
    // + presence_penalty * (count > 0)
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    // No n-gram of this size appears twice in a row (prompt included); 0: off
    int64_t no_repeat_ngram_size = 0;
    // Added to the logits of these tokens at every step (-inf bans a token)
    std::vector<std::pair<int64_t, float>> logit_bias;
    // A row ends once its generated tokens end with any of these sequences (which stay in the output)
    std::vector<std::vector<int64_t>> stop_sequences;
    // Last word on the logits of every row and step, after the options above and before sampling:
    // (row, tokens so far including the prompt, logits [vocab]), e.g. for grammar-constrained decoding
    std::function<void(int64_t, const std::vector<int64_t>&, std::vector<float>&)> logits_processor;
};

namespace generate_detail {

// The model in evaluation mode, without graphs, for as long as this lives
template <typename Model>
struct InferenceScope {
    Model& model;
    bool was_training;
    NoGradGuard no_grad;
    explicit InferenceScope(Model& m) : model(m), was_training(m.is_training()) { model.eval(); }
    ~InferenceScope() {
        if (was_training) model.train();
    }
};

inline std::vector<int64_t> host_ids(const TensorPtr& t) {
    std::vector<int64_t> ids;
    for (float f : t->to_vector()) ids.push_back((int64_t)f);
    return ids;
}

// [batch, time] from [time] or [batch, time]
inline TensorPtr as_batch(const TensorPtr& prompt, const char* who) {
    if (!prompt || prompt->ndim() < 1 || prompt->ndim() > 2 || prompt->size() == 0) {
        throw std::invalid_argument(std::string(who) + ": the prompt must be [time] or [batch, time] token ids, and not empty");
    }
    return prompt->ndim() == 1 ? reshape(prompt, {1, prompt->shape[0]}) : prompt;
}

template <typename Model>
int64_t room_for(const Model& model, int64_t prompt, int64_t wanted, const char* who) {
    if (prompt > model.max_seq_len) {
        throw std::invalid_argument(std::string(who) + ": the prompt has " + std::to_string(prompt) + " tokens, the model takes " + std::to_string(model.max_seq_len));
    }
    // The last token needs no forward pass of its own, so it may be one past the model's length
    return std::min<int64_t>(wanted, model.max_seq_len - prompt + 1);
}

// Logits may be -inf (a masked token) but not NaN or +inf, and some token must be possible
inline void check_logits(const float* l, int64_t vocab, const char* who) {
    bool possible = false;
    for (int64_t t = 0; t < vocab; ++t) {
        if (std::isnan(l[t]) || l[t] == std::numeric_limits<float>::infinity()) {
            throw std::runtime_error(std::string(who) + ": logit " + std::to_string(t) + " is " + std::to_string(l[t]));
        }
        possible = possible || l[t] > -std::numeric_limits<float>::infinity();
    }
    if (!possible) throw std::runtime_error(std::string(who) + ": every logit is -inf");
}

inline TensorPtr id_column(const std::vector<int64_t>& ids, Device device) {
    std::vector<float> f(ids.begin(), ids.end());
    return op_detail::from_values(f, {(int64_t)ids.size(), 1}, device);
}

// Whether the tokens after `start` (the generated ones) end with one of the stop sequences
inline bool hits_stop(const std::vector<int64_t>& row, size_t start, const GenerateOptions& o) {
    for (const auto& stop : o.stop_sequences) {
        if (!stop.empty() && stop.size() <= row.size() - start && std::equal(stop.begin(), stop.end(), row.end() - (std::ptrdiff_t)stop.size())) return true;
    }
    return false;
}
}  // namespace generate_detail

// Draws a token from one row of logits. u is uniform on [0, 1); seen lists the tokens to penalize.
// prompt_len says where the generated tokens in seen start (for the frequency / presence penalties), row
// which row this is (for logits_processor).
inline int64_t sample_logits(const float* logits, int64_t vocab, const GenerateOptions& o, const std::vector<int64_t>& seen, double u,
                             int64_t prompt_len = 0, int64_t row = 0) {
    // Written so that NaN options fail too
    if (!(o.temperature >= 0.0f) || !(o.repetition_penalty > 0.0f)) throw std::invalid_argument("generate: temperature must be >= 0 and repetition_penalty > 0");
    if (!(o.min_p >= 0.0f && o.min_p <= 1.0f) || !(o.top_p >= 0.0f && o.top_p <= 1.0f) || o.top_k < 0) {
        throw std::invalid_argument("generate: min_p and top_p must be in [0, 1] and top_k >= 0");
    }
    if (vocab < 1) throw std::invalid_argument("generate: no logits");
    std::vector<float> l(logits, logits + vocab);
    if (o.repetition_penalty != 1.0f) {
        std::vector<char> done((size_t)vocab, 0);
        for (int64_t t : seen) {
            if (t < 0 || t >= vocab || done[(size_t)t]) continue;
            done[(size_t)t] = 1;
            l[(size_t)t] = l[(size_t)t] > 0.0f ? l[(size_t)t] / o.repetition_penalty : l[(size_t)t] * o.repetition_penalty;
        }
    }
    if (o.frequency_penalty != 0.0f || o.presence_penalty != 0.0f) {
        std::vector<int64_t> count((size_t)vocab, 0);
        for (size_t i = (size_t)std::max<int64_t>(0, prompt_len); i < seen.size(); ++i) {
            if (seen[i] >= 0 && seen[i] < vocab) count[(size_t)seen[i]]++;
        }
        for (int64_t t = 0; t < vocab; ++t) {
            if (count[(size_t)t] > 0) l[(size_t)t] -= o.frequency_penalty * (float)count[(size_t)t] + o.presence_penalty;
        }
    }
    for (const auto& [t, bias] : o.logit_bias) {
        if (t < 0 || t >= vocab) throw std::out_of_range("generate: logit_bias token out of range");
        l[(size_t)t] += bias;
    }
    if (o.no_repeat_ngram_size > 0 && (int64_t)seen.size() + 1 >= o.no_repeat_ngram_size) {
        // Ban every token that would complete an n-gram already present: earlier n-grams whose first n - 1
        // tokens equal the last n - 1 tokens of the row
        int64_t n = o.no_repeat_ngram_size, len = (int64_t)seen.size();
        for (int64_t start = 0; start + n <= len; ++start) {
            bool match = true;
            for (int64_t j = 0; j < n - 1 && match; ++j) match = seen[(size_t)(start + j)] == seen[(size_t)(len - n + 1 + j)];
            int64_t banned = seen[(size_t)(start + n - 1)];
            if (match && banned >= 0 && banned < vocab) l[(size_t)banned] = -std::numeric_limits<float>::infinity();
        }
    }
    if (o.logits_processor) {
        o.logits_processor(row, seen, l);
        if ((int64_t)l.size() != vocab) throw std::logic_error("generate: logits_processor changed the vocabulary size");
    }
    generate_detail::check_logits(l.data(), vocab, "generate");  // after the penalties, which can overflow
    if (o.temperature == 0.0f || o.top_k == 1) return (int64_t)(std::max_element(l.begin(), l.end()) - l.begin());

    // Candidates: (probability, token), the most likely ones when top_k asks for them
    std::vector<std::pair<double, int64_t>> c((size_t)vocab);
    for (int64_t t = 0; t < vocab; ++t) c[(size_t)t] = {(double)l[(size_t)t], t};
    auto better = [](const std::pair<double, int64_t>& a, const std::pair<double, int64_t>& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; };
    if (o.top_k > 0 && o.top_k < vocab) {
        std::nth_element(c.begin(), c.begin() + o.top_k, c.end(), better);
        c.resize((size_t)o.top_k);
    }
    // Finite: check_logits saw a finite logit, and the k kept include the largest
    double top = -std::numeric_limits<double>::infinity();
    for (const auto& p : c) top = std::max(top, p.first);
    double total = 0.0;
    for (auto& p : c) total += p.first = std::exp((p.first - top) / (double)o.temperature);
    if (o.min_p > 0.0f) {
        // The most likely token has weight 1 >= min_p, so at least one stays
        c.erase(std::remove_if(c.begin(), c.end(), [&](const auto& p) { return p.first < (double)o.min_p; }), c.end());
        total = 0.0;
        for (const auto& p : c) total += p.first;
    }
    if (o.top_p < 1.0f) {
        // Most likely first, until enough probability is covered
        auto worse = [&](const auto& a, const auto& b) { return better(b, a); };
        std::make_heap(c.begin(), c.end(), worse);
        auto rest = c.end();
        double kept = 0.0;
        do {
            std::pop_heap(c.begin(), rest, worse);
            --rest;
            kept += rest->first;
        } while (rest != c.begin() && kept < (double)o.top_p * total);
        c.erase(c.begin(), rest);
        total = 0.0;
        for (const auto& p : c) total += p.first;
    }
    // Candidates in token order, so the draw does not depend on how they were found
    std::sort(c.begin(), c.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    double target = u * total, sum = 0.0;
    for (const auto& p : c) {
        sum += p.first;
        if (target < sum) return p.second;
    }
    // Rounding left target past the sum: the last token that can be drawn
    for (auto it = c.rbegin(); it != c.rend(); ++it) {
        if (it->first > 0.0) return it->second;
    }
    return c.back().second;
}

// prompt ([time] or [batch, time] ids) followed by tokens drawn from the model. Every row has the prompt's
// length; generation stops at max_new_tokens, at the model's max_seq_len, or when every row has ended.
// Draws follow manual_seed.
template <typename Model>
std::shared_ptr<Tensor> generate(Model& model, const std::shared_ptr<Tensor>& prompt_in, const GenerateOptions& o = {}) {
    auto prompt = generate_detail::as_batch(prompt_in, "generate");
    generate_detail::InferenceScope<Model> scope(model);
    int64_t B = prompt->shape[0], T = prompt->shape[1];
    int64_t steps = generate_detail::room_for(model, T, o.max_new_tokens, "generate");
    auto flat = generate_detail::host_ids(prompt);
    std::vector<std::vector<int64_t>> rows((size_t)B);
    for (int64_t b = 0; b < B; ++b) rows[(size_t)b].assign(flat.begin() + b * T, flat.begin() + (b + 1) * T);
    std::vector<char> ended((size_t)B, 0);

    std::vector<KVCache> caches(model.blocks.size());
    for (auto& c : caches) c.reserve = T + steps;
    Device device = model.token_emb.weight->device;
    auto next = prompt;
    for (int64_t step = 0; step < steps; ++step) {
        auto logits = model.forward_cached(next, caches)->to_vector();  // [B, 1, vocab]
        int64_t vocab = (int64_t)logits.size() / B;
        auto u = rand({B})->to_vector();
        std::vector<int64_t> tokens((size_t)B, o.pad);
        auto ended_before = ended;  // rows that get pad this step
        for (int64_t b = 0; b < B; ++b) {
            if (ended[(size_t)b]) continue;
            int64_t t = sample_logits(logits.data() + b * vocab, vocab, o, rows[(size_t)b], (double)u[(size_t)b], T, b);
            tokens[(size_t)b] = t;
            ended[(size_t)b] = std::find(o.eos.begin(), o.eos.end(), t) != o.eos.end();
        }
        for (int64_t b = 0; b < B; ++b) {
            auto& r = rows[(size_t)b];
            r.push_back(tokens[(size_t)b]);
            if (ended_before[(size_t)b] || ended[(size_t)b]) continue;
            if (generate_detail::hits_stop(r, (size_t)T, o)) ended[(size_t)b] = 1;
        }
        bool more = !o.on_tokens || o.on_tokens(tokens);
        if (!more || std::all_of(ended.begin(), ended.end(), [](char e) { return e != 0; })) break;
        if (step + 1 < steps) next = generate_detail::id_column(tokens, device);
    }
    std::vector<float> out;
    for (const auto& r : rows) out.insert(out.end(), r.begin(), r.end());
    return op_detail::from_values(out, {B, (int64_t)rows[0].size()}, prompt->device);
}

// Prompts of different lengths in one batch: each is left-padded to the longest and the padding is masked out
// of attention, so every row comes out as it would alone (up to rounding). Returns each prompt followed by its
// generated tokens, without padding; rows that end early are shorter. Draws follow manual_seed.
//
// Needs a model whose forward_cached takes an attention mask and whose positions come from RoPE alone:
// ModernTransformer and the models loaded into it. (GPT's learned positions would shift with the padding.)
template <typename Model>
std::vector<std::vector<int64_t>> generate_batch(Model& model, const std::vector<std::vector<int64_t>>& prompts, const GenerateOptions& o = {}) {
    if (prompts.empty()) return {};
    generate_detail::InferenceScope<Model> scope(model);
    int64_t B = (int64_t)prompts.size(), L = 0;
    for (const auto& p : prompts) {
        if (p.empty()) throw std::invalid_argument("generate_batch: every prompt needs at least one token");
        L = std::max<int64_t>(L, (int64_t)p.size());
    }
    int64_t steps = generate_detail::room_for(model, L, o.max_new_tokens, "generate_batch");
    Device device = model.token_emb.weight->device;
    const float masked = -1e9f;

    std::vector<int64_t> pad((size_t)B);
    std::vector<float> ids((size_t)(B * L));
    for (int64_t b = 0; b < B; ++b) {
        pad[(size_t)b] = L - (int64_t)prompts[(size_t)b].size();
        for (int64_t t = 0; t < L; ++t) ids[(size_t)(b * L + t)] = t < pad[(size_t)b] ? (float)o.pad : (float)prompts[(size_t)b][(size_t)(t - pad[(size_t)b])];
    }
    // Prefill: causal, padding hidden. A padding query sees only itself, so no row of the softmax is empty.
    std::vector<float> prefill((size_t)(B * L * L), 0.0f);
    for (int64_t b = 0; b < B; ++b)
        for (int64_t i = 0; i < L; ++i)
            for (int64_t j = 0; j < L; ++j) {
                bool visible = j <= i && (j >= pad[(size_t)b] || j == i);
                if (!visible) prefill[(size_t)((b * L + i) * L + j)] = masked;
            }

    std::vector<std::vector<int64_t>> rows = prompts;  // real tokens only
    std::vector<char> ended((size_t)B, 0);
    std::vector<KVCache> caches(model.blocks.size());
    for (auto& c : caches) c.reserve = L + steps;
    auto next = op_detail::from_values(ids, {B, L}, device);
    auto mask = op_detail::from_values(prefill, {B, 1, L, L}, device);
    for (int64_t step = 0; step < steps; ++step) {
        auto logits = model.forward_cached(next, caches, true, mask)->to_vector();  // [B, 1, vocab]
        int64_t vocab = (int64_t)logits.size() / B;
        auto u = rand({B})->to_vector();
        std::vector<int64_t> tokens((size_t)B, o.pad);
        for (int64_t b = 0; b < B; ++b) {
            if (ended[(size_t)b]) continue;
            auto& row = rows[(size_t)b];
            size_t start = prompts[(size_t)b].size();
            int64_t t = sample_logits(logits.data() + b * vocab, vocab, o, row, (double)u[(size_t)b], (int64_t)start, b);
            tokens[(size_t)b] = t;
            row.push_back(t);
            ended[(size_t)b] = std::find(o.eos.begin(), o.eos.end(), t) != o.eos.end() || generate_detail::hits_stop(row, start, o);
        }
        bool more = !o.on_tokens || o.on_tokens(tokens);
        if (!more || std::all_of(ended.begin(), ended.end(), [](char e) { return e != 0; })) break;
        if (step + 1 < steps) {
            next = generate_detail::id_column(tokens, device);
            // One new query per row; it sees every key but the padding
            int64_t n = L + step + 1;
            std::vector<float> m((size_t)(B * n), 0.0f);
            for (int64_t b = 0; b < B; ++b)
                for (int64_t j = 0; j < pad[(size_t)b]; ++j) m[(size_t)(b * n + j)] = masked;
            mask = op_detail::from_values(m, {B, 1, 1, n}, device);
        }
    }
    return rows;
}

struct BeamSearchOptions {
    int64_t max_new_tokens = 64;
    int num_beams = 4;
    float length_penalty = 1.0f;  // a sequence's score is its log probability / (new tokens ^ length_penalty)
    std::vector<int64_t> eos;
};
struct BeamResult {
    std::vector<int64_t> tokens;  // the prompt and what follows it, with the eos that ended it
    float score;
};

// The num_beams best continuations of one prompt ([time] ids), best first
template <typename Model>
std::vector<BeamResult> beam_search(Model& model, const std::shared_ptr<Tensor>& prompt_in, const BeamSearchOptions& o = {}) {
    auto prompt = generate_detail::as_batch(prompt_in, "beam_search");
    if (prompt->shape[0] != 1) throw std::invalid_argument("beam_search: one prompt at a time");
    if (o.num_beams < 1) throw std::invalid_argument("beam_search: num_beams must be positive");
    generate_detail::InferenceScope<Model> scope(model);
    int64_t T = prompt->shape[1];
    int64_t steps = generate_detail::room_for(model, T, o.max_new_tokens, "beam_search");
    Device device = model.token_emb.weight->device;

    struct Beam {
        std::vector<int64_t> tokens;
        double log_prob;
    };
    auto score_of = [&](double log_prob, int64_t new_tokens) { return (float)(log_prob / std::pow((double)std::max<int64_t>(1, new_tokens), (double)o.length_penalty)); };
    std::vector<Beam> beams{{generate_detail::host_ids(prompt), 0.0}};
    std::vector<BeamResult> finished;
    auto by_score = [](const BeamResult& a, const BeamResult& b) { return a.score > b.score; };

    std::vector<KVCache> caches(model.blocks.size());
    for (auto& c : caches) c.reserve = T + steps;
    auto next = prompt;
    for (int64_t step = 0; step < steps && !beams.empty(); ++step) {
        auto logits = model.forward_cached(next, caches)->to_vector();
        int64_t vocab = (int64_t)(logits.size() / beams.size());
        // Enough candidates that num_beams survive even if every eos token is among them
        struct Candidate {
            double log_prob;
            int64_t beam, token;
        };
        auto better = [](const Candidate& a, const Candidate& b) {
            if (a.log_prob != b.log_prob) return a.log_prob > b.log_prob;
            return a.beam != b.beam ? a.beam < b.beam : a.token < b.token;
        };
        std::vector<Candidate> all;
        size_t keep = (size_t)o.num_beams * (1 + o.eos.size());
        for (size_t b = 0; b < beams.size(); ++b) {
            const float* row = logits.data() + (int64_t)b * vocab;
            generate_detail::check_logits(row, vocab, "beam_search");  // NaN would break the sorts below
            double top = (double)*std::max_element(row, row + vocab), sum = 0.0;
            for (int64_t t = 0; t < vocab; ++t) sum += std::exp((double)row[t] - top);
            double log_total = top + std::log(sum);
            std::vector<Candidate> mine((size_t)vocab);
            for (int64_t t = 0; t < vocab; ++t) mine[(size_t)t] = {beams[b].log_prob + (double)row[t] - log_total, (int64_t)b, t};
            size_t take = std::min(keep, mine.size());
            std::partial_sort(mine.begin(), mine.begin() + (std::ptrdiff_t)take, mine.end(), better);
            all.insert(all.end(), mine.begin(), mine.begin() + (std::ptrdiff_t)take);
        }
        std::sort(all.begin(), all.end(), better);
        std::vector<Beam> grown;
        std::vector<int64_t> from, tokens;
        for (const auto& c : all) {
            if ((int)grown.size() == o.num_beams) break;
            auto seq = beams[(size_t)c.beam].tokens;
            seq.push_back(c.token);
            if (std::find(o.eos.begin(), o.eos.end(), c.token) != o.eos.end()) {
                finished.push_back({std::move(seq), score_of(c.log_prob, step + 1)});
                continue;
            }
            grown.push_back({std::move(seq), c.log_prob});
            from.push_back(c.beam);
            tokens.push_back(c.token);
        }
        beams = std::move(grown);
        std::sort(finished.begin(), finished.end(), by_score);
        if ((int)finished.size() > o.num_beams) finished.resize((size_t)o.num_beams);
        if ((int)finished.size() == o.num_beams && !beams.empty() && o.length_penalty >= 0.0f) {
            // Longer sequences only lose probability: with the longest length's divisor, can any beat the worst kept?
            if (score_of(beams[0].log_prob, steps) <= finished.back().score) break;
        }
        if (beams.empty() || step + 1 == steps) break;
        for (auto& c : caches) c.select_rows(from);
        next = generate_detail::id_column(tokens, device);
    }
    for (const auto& b : beams) finished.push_back({b.tokens, score_of(b.log_prob, (int64_t)b.tokens.size() - T)});
    std::sort(finished.begin(), finished.end(), by_score);
    if ((int)finished.size() > o.num_beams) finished.resize((size_t)o.num_beams);
    return finished;
}

// ---------------------------------------------------------------------------------------------
// Speculative decoding (Leviathan et al., 2023; Chen et al., 2023): a small draft model proposes k tokens,
// the target model checks all of them in one forward pass. Accepted tokens cost one target pass for
// several tokens, and the output follows exactly the target's distribution (at temperature 0, exactly
// its greedy output). Both models must share the vocabulary.
// ---------------------------------------------------------------------------------------------

struct SpeculativeOptions {
    int64_t max_new_tokens = 64;
    int64_t draft_tokens = 4;      // k: tokens proposed per round
    float temperature = 1.0f;      // 0: greedy
    std::vector<int64_t> eos;
};
struct SpeculativeStats {
    int64_t proposed = 0, accepted = 0, target_passes = 0;
    double acceptance() const { return proposed ? (double)accepted / (double)proposed : 0.0; }
};

namespace generate_detail {
// Probabilities of one row of logits at a temperature (a one-hot argmax at 0)
inline std::vector<double> token_probs(const float* l, int64_t vocab, float temperature) {
    check_logits(l, vocab, "speculative_generate");
    std::vector<double> p((size_t)vocab, 0.0);
    if (temperature == 0.0f) {
        p[(size_t)(std::max_element(l, l + vocab) - l)] = 1.0;
        return p;
    }
    double top = *std::max_element(l, l + vocab), total = 0.0;
    for (int64_t t = 0; t < vocab; ++t) total += p[(size_t)t] = std::exp(((double)l[t] - top) / (double)temperature);
    for (auto& v : p) v /= total;
    return p;
}
inline int64_t draw(const std::vector<double>& p, double u) {
    double sum = 0.0;
    for (size_t t = 0; t < p.size(); ++t) {
        sum += p[t];
        if (u * 1.0 < sum) return (int64_t)t;
    }
    for (size_t t = p.size(); t-- > 0;) {
        if (p[t] > 0.0) return (int64_t)t;
    }
    return 0;
}
}  // namespace generate_detail

// prompt ([time] or [1, time]) followed by up to max_new_tokens tokens. One sequence at a time.
template <typename Target, typename Draft>
std::shared_ptr<Tensor> speculative_generate(Target& target, Draft& draft, const std::shared_ptr<Tensor>& prompt_in, const SpeculativeOptions& o = {},
                                             SpeculativeStats* stats = nullptr) {
    auto prompt = generate_detail::as_batch(prompt_in, "speculative_generate");
    if (prompt->shape[0] != 1) throw std::invalid_argument("speculative_generate: one sequence at a time");
    if (o.draft_tokens < 1 || !(o.temperature >= 0.0f)) throw std::invalid_argument("speculative_generate: draft_tokens >= 1 and temperature >= 0 are needed");
    generate_detail::InferenceScope<Target> target_scope(target);
    generate_detail::InferenceScope<Draft> draft_scope(draft);
    int64_t T = prompt->shape[1];
    int64_t limit = std::min<int64_t>(T + o.max_new_tokens, std::min<int64_t>(target.max_seq_len, draft.max_seq_len));
    if (T > limit) throw std::invalid_argument("speculative_generate: the prompt is longer than the models take");
    auto tokens = generate_detail::host_ids(prompt);
    std::vector<KVCache> tc(target.blocks.size()), dc(draft.blocks.size());
    for (auto& c : tc) c.reserve = limit + o.draft_tokens + 1;
    for (auto& c : dc) c.reserve = limit + o.draft_tokens + 1;
    Device td = target.token_emb.weight->device, dd = draft.token_emb.weight->device;
    auto ids = [](const std::vector<int64_t>& v, int64_t from, Device device) {
        std::vector<float> f(v.begin() + from, v.end());
        return op_detail::from_values(f, {1, (int64_t)f.size()}, device);
    };
    SpeculativeStats local;
    auto ended = [&] { return !tokens.empty() && std::find(o.eos.begin(), o.eos.end(), tokens.back()) != o.eos.end() && (int64_t)tokens.size() > T; };
    while ((int64_t)tokens.size() < limit && !ended()) {
        int64_t n0 = (int64_t)tokens.size();
        int64_t k = std::min<int64_t>(o.draft_tokens, limit - n0);
        // Draft k tokens, keeping each one's distribution
        std::vector<int64_t> proposal;
        std::vector<std::vector<double>> q;
        auto u = rand({2 * k + 1})->to_vector();
        int64_t dlen = dc.empty() ? 0 : dc[0].length;
        auto feed = ids(tokens, dlen, dd);
        for (int64_t j = 0; j < k; ++j) {
            auto logits = draft.forward_cached(feed, dc)->to_vector();
            q.push_back(generate_detail::token_probs(logits.data(), (int64_t)logits.size(), o.temperature));
            proposal.push_back(generate_detail::draw(q.back(), (double)u[(size_t)j]));
            if (j + 1 < k) feed = op_detail::from_values({(float)proposal.back()}, {1, 1}, dd);
        }
        // Score them all with one target pass
        int64_t tlen = tc.empty() ? 0 : tc[0].length;
        auto check = tokens;
        check.insert(check.end(), proposal.begin(), proposal.end());
        auto all = target.forward_cached(ids(check, tlen, td), tc, false)->to_vector();  // [1, pending + k, vocab]
        int64_t pending = (int64_t)check.size() - tlen, vocab = (int64_t)all.size() / pending;
        auto p_at = [&](int64_t j) {  // the target's distribution for the token after check[n0 - 1 + j]
            return generate_detail::token_probs(all.data() + (pending - k - 1 + j) * vocab, vocab, o.temperature);
        };
        local.target_passes++;
        local.proposed += k;
        int64_t accepted = 0;
        int64_t extra = -1;
        for (int64_t j = 0; j < k; ++j) {
            auto p = p_at(j);
            int64_t d = proposal[(size_t)j];
            double ratio = q[(size_t)j][(size_t)d] > 0.0 ? p[(size_t)d] / q[(size_t)j][(size_t)d] : 0.0;
            if ((double)u[(size_t)(k + j)] < std::min(1.0, ratio)) {
                ++accepted;
                if (std::find(o.eos.begin(), o.eos.end(), d) != o.eos.end()) break;
                continue;
            }
            // Rejected: draw from the part of p that q under-covers
            std::vector<double> rest((size_t)vocab);
            double total = 0.0;
            for (int64_t t = 0; t < vocab; ++t) total += rest[(size_t)t] = std::max(0.0, p[(size_t)t] - q[(size_t)j][(size_t)t]);
            if (total > 0.0) {
                for (auto& v : rest) v /= total;
            } else {
                rest = p;
            }
            extra = generate_detail::draw(rest, (double)u[(size_t)(2 * k)]);
            break;
        }
        local.accepted += accepted;
        tokens.insert(tokens.end(), proposal.begin(), proposal.begin() + accepted);
        bool stopped = accepted > 0 && std::find(o.eos.begin(), o.eos.end(), tokens.back()) != o.eos.end();
        if (extra < 0 && accepted == k && !stopped) extra = generate_detail::draw(p_at(k), (double)u[(size_t)(2 * k)]);  // a bonus token
        // Caches keep exactly the tokens now settled, except the newest
        for (auto& c : tc) c.truncate(std::min<int64_t>(c.length, (int64_t)tokens.size()));
        for (auto& c : dc) c.truncate(std::min<int64_t>(c.length, (int64_t)tokens.size()));
        if (extra >= 0 && (int64_t)tokens.size() < limit) tokens.push_back(extra);
    }
    if ((int64_t)tokens.size() > limit) tokens.resize((size_t)limit);
    if (stats) *stats = local;
    std::vector<float> out(tokens.begin(), tokens.end());
    return op_detail::from_values(out, {1, (int64_t)out.size()}, prompt->device);
}
