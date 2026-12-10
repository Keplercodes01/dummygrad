#pragma once
// Weights from another framework's checkpoint (Hugging Face safetensors) into any Module, by name rules.
//
// A rule maps one checkpoint tensor to one model tensor, or to several when the checkpoint packs them together.
// "{i}" in a rule stands for a layer number:
//
//   using pretrained::Rule;
//   std::vector<Rule> rules = {
//       {"model.embed_tokens.weight", "embed.weight"},
//       {"model.layers.{i}.mlp.up_proj.weight", "blocks.{i}.up.weight"},      // a Linear: transposed for you
//       Rule::split("h.{i}.attn.c_attn.weight", {"blocks.{i}.q.weight", "blocks.{i}.k.weight", "blocks.{i}.v.weight"}, 1)
//           .as_stored(),                                                       // already [in, out]
//       Rule::ignore("model.layers.{i}.self_attn.rotary_emb.inv_freq"),
//   };
//   load_pretrained(model, "path/to/folder", rules);
//   save_pretrained(model, "out-folder", rules);                                // the same rules, backwards
//
// What the rules take care of:
// - names: the first rule whose `from` matches a checkpoint tensor decides where it goes
// - layout: torch.nn.Linear keeps its weight [out, in] and Linear here keeps [in, out], so the weight of every
//   Linear in the model is transposed unless the rule says as_stored()
// - precision and place: fp16 / bf16 checkpoints load into each tensor's own dtype and device
// - size-1 dimensions: a [12] tensor loads into a [1, 12] one (a Linear's bias), and saves as [12] again
// - packed tensors: Rule::split cuts one tensor into equal parts along a dimension (and joins them to save)
// - row order: reorder_rows(order) puts checkpoint row order[k] at row k (before transposing)
// - sharded checkpoints (model.safetensors.index.json)
//
// Loading is strict by default: every parameter and buffer of the model must get a value, every checkpoint
// tensor must match a rule (Rule::ignore drops one), and shapes must agree. Errors name the tensors involved.

#include "json.h"
#include "linear.h"
#include "module.h"
#include "serialization.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace pretrained {

// The tensors of a model folder, read one at a time: model.safetensors, or the shards an index names
class Checkpoint {
public:
    explicit Checkpoint(const std::string& dir) {
        const std::string index = dir + "/model.safetensors.index.json";
        if (std::ifstream(index).good()) {
            auto parsed = json::parse_file(index);
            std::unordered_map<std::string, size_t> opened;
            for (const auto& [tensor, shard] : parsed.at("weight_map").object) {
                const std::string& name = shard.as_string();
                if (name.find('/') != std::string::npos || name.find('\\') != std::string::npos) throw std::runtime_error("checkpoint index names a file outside the folder: " + name);
                auto it = opened.find(name);
                if (it == opened.end()) {
                    it = opened.emplace(name, files_.size()).first;
                    files_.push_back(std::make_shared<io::SafeTensorsFile>(dir + "/" + name));
                }
                where_[tensor] = it->second;
            }
        } else {
            files_.push_back(std::make_shared<io::SafeTensorsFile>(dir + "/model.safetensors"));
            for (const auto& e : files_[0]->entries()) where_[e.first] = 0;
        }
    }

    bool has(const std::string& name) const { return where_.count(name) > 0; }

    // Every tensor's name, sorted
    std::vector<std::string> names() const {
        std::vector<std::string> out;
        for (const auto& e : where_) out.push_back(e.first);
        std::sort(out.begin(), out.end());
        return out;
    }

    // As Float32 on the CPU
    std::shared_ptr<Tensor> read(const std::string& name) const {
        auto it = where_.find(name);
        if (it == where_.end()) throw std::runtime_error("the checkpoint has no tensor " + name);
        return files_[it->second]->read(name)->to(Device::CPU, DType::Float32);
    }

private:
    std::vector<std::shared_ptr<io::SafeTensorsFile>> files_;
    std::unordered_map<std::string, size_t> where_;
};

// How one checkpoint tensor becomes model tensors (see the top of this file)
struct Rule {
    enum class Layout { Auto, AsStored, Transposed };

    std::string from;
    std::vector<std::string> to;   // empty: the tensor is ignored; several: equal parts along split_dim
    Layout layout = Layout::Auto;  // Auto: transposed when the target is the weight of a Linear
    int split_dim = 0;             // in the checkpoint's layout
    std::vector<int64_t> rows;     // model row k comes from checkpoint row rows[k]; empty: the same order

    Rule(std::string from_name, std::string to_name) : from(std::move(from_name)), to{std::move(to_name)} {}

    static Rule split(std::string from_name, std::vector<std::string> parts, int dim) {
        if (parts.size() < 2) throw std::invalid_argument("Rule::split: give two or more parts");
        Rule r(std::move(from_name), std::move(parts), dim);
        return r;
    }
    static Rule ignore(std::string from_name) { return Rule(std::move(from_name), std::vector<std::string>{}, 0); }

    Rule& as_stored() { layout = Layout::AsStored; return *this; }
    Rule& transposed() { layout = Layout::Transposed; return *this; }
    Rule& reorder_rows(std::vector<int64_t> order) { rows = std::move(order); return *this; }

private:
    Rule(std::string from_name, std::vector<std::string> parts, int dim) : from(std::move(from_name)), to(std::move(parts)), split_dim(dim) {}
};

// Where each output of a rotary projection lives in a Hugging Face weight: there the two halves of a rotated pair
// are head_dim / 2 apart, here they are neighbours. For Rule::reorder_rows on query and key projections.
inline std::vector<int64_t> rotary_order(int64_t heads, int64_t head_dim) {
    std::vector<int64_t> order;
    for (int64_t h = 0; h < heads; ++h)
        for (int64_t j = 0; j < head_dim / 2; ++j)
            for (int64_t half = 0; half < 2; ++half) order.push_back(h * head_dim + half * (head_dim / 2) + j);
    return order;
}

namespace detail {

// Whether name fits pattern, where "{i}" (at most once) matches a number, which goes to index
inline bool match(const std::string& pattern, const std::string& name, std::string& index) {
    const size_t at = pattern.find("{i}");
    if (at == std::string::npos) {
        index.clear();
        return pattern == name;
    }
    if (pattern.find("{i}", at + 3) != std::string::npos) throw std::invalid_argument("rule \"" + pattern + "\": {i} may appear once");
    const size_t tail = pattern.size() - at - 3;
    if (name.size() <= at + tail || name.compare(0, at, pattern, 0, at) != 0 ||
        name.compare(name.size() - tail, tail, pattern, at + 3, tail) != 0) {
        return false;
    }
    index = name.substr(at, name.size() - at - tail);
    return std::all_of(index.begin(), index.end(), [](char c) { return c >= '0' && c <= '9'; });
}

inline std::string fill(const std::string& pattern, const std::string& index) {
    const size_t at = pattern.find("{i}");
    return at == std::string::npos ? pattern : pattern.substr(0, at) + index + pattern.substr(at + 3);
}

inline std::string shape_text(const std::vector<int64_t>& s) {
    std::string out = "[";
    for (size_t i = 0; i < s.size(); ++i) out += (i ? ", " : "") + std::to_string(s[i]);
    return out + "]";
}

// The names of the model's Linear weights (which torch stores transposed) or biases (kept [1, out] here, [out] in a
// checkpoint)
inline std::unordered_set<std::string> linear_tensors(Module& model, const char* which) {
    std::unordered_set<std::string> out;
    for (auto& [name, m] : model.named_modules()) {
        auto* l = dynamic_cast<Linear*>(m);
        const bool has = std::string(which) == "weight" ? (l && l->W) : (l && l->b);
        if (has) out.insert(name.empty() ? std::string(which) : name + "." + which);
    }
    return out;
}

// The shape without its size-1 dimensions: [1, 12] and [12] hold the same numbers in the same order
inline std::vector<int64_t> squeezed(const std::vector<int64_t>& s) {
    std::vector<int64_t> out;
    for (int64_t d : s) if (d != 1) out.push_back(d);
    return out;
}

// A contiguous CPU float tensor with another shape of the same size
inline std::shared_ptr<Tensor> reshaped(const std::shared_ptr<Tensor>& t, const std::vector<int64_t>& shape) {
    auto out = std::make_shared<Tensor>(shape, Device::CPU, DType::Float32, false);
    std::memcpy(out->data_ptr<float>(), t->data_ptr<float>(), (size_t)t->size() * sizeof(float));
    return out;
}

inline bool transposes(const Rule& r, const std::string& target, const std::unordered_set<std::string>& linear) {
    return r.layout == Rule::Layout::Transposed || (r.layout == Rule::Layout::Auto && linear.count(target) > 0);
}

// Rows of a contiguous CPU float tensor: out[k] = t[order[k]], or out[order[k]] = t[k] when scatter
inline std::shared_ptr<Tensor> permute_rows(const std::shared_ptr<Tensor>& t, const std::vector<int64_t>& order, bool scatter, const std::string& what) {
    if (t->shape.empty() || (int64_t)order.size() != t->shape[0]) {
        throw std::runtime_error(what + ": the row order has " + std::to_string(order.size()) + " entries for a tensor of shape " + shape_text(t->shape));
    }
    auto out = std::make_shared<Tensor>(t->shape, Device::CPU, DType::Float32, false);
    const int64_t row = t->size() / t->shape[0];
    const float* src = t->data_ptr<float>();
    float* dst = out->data_ptr<float>();
    for (size_t k = 0; k < order.size(); ++k) {
        const int64_t from = scatter ? (int64_t)k : order[k], into = scatter ? order[k] : (int64_t)k;
        if (order[k] < 0 || order[k] >= t->shape[0]) throw std::runtime_error(what + ": row " + std::to_string(order[k]) + " is out of range");
        std::memcpy(dst + into * row, src + from * row, (size_t)row * sizeof(float));
    }
    return out;
}

inline std::shared_ptr<Tensor> transposed_copy(const std::shared_ptr<Tensor>& t) { return make_contiguous(transpose(t, 0, 1)); }

inline void fail(const std::string& who, const std::vector<std::string>& errors) {
    std::string text = who + " failed:";
    for (size_t i = 0; i < errors.size() && i < 20; ++i) text += "\n  " + errors[i];
    if (errors.size() > 20) text += "\n  ... and " + std::to_string(errors.size() - 20) + " more";
    throw std::runtime_error(text);
}

}  // namespace detail
}  // namespace pretrained

// Fills the model's parameters and buffers from a checkpoint by the rules; strict as described above (with strict
// false, model tensors without a value and checkpoint tensors without a rule are left alone). Each tensor keeps its
// identity, dtype and device.
inline void load_pretrained(Module& model, const pretrained::Checkpoint& checkpoint, const std::vector<pretrained::Rule>& rules, bool strict = true) {
    using namespace pretrained;
    NoGradGuard no_grad;
    std::unordered_map<std::string, std::shared_ptr<Tensor>> own;
    for (auto& [name, t] : model.state_dict()) own.emplace(name, t);
    const auto linear = detail::linear_tensors(model, "weight");
    std::unordered_set<std::string> written;
    std::vector<std::string> errors;
    for (const std::string& name : checkpoint.names()) {
        const Rule* rule = nullptr;
        std::string index;
        for (const Rule& r : rules) {
            if (detail::match(r.from, name, index)) {
                rule = &r;
                break;
            }
        }
        if (!rule) {
            if (strict) errors.push_back(name + ": no rule says where it goes (Rule::ignore drops it)");
            continue;
        }
        if (rule->to.empty()) continue;
        auto src = checkpoint.read(name);
        const int parts = (int)rule->to.size();
        const int dim = rule->split_dim < 0 ? rule->split_dim + (int)src->shape.size() : rule->split_dim;
        if (parts > 1 && (dim < 0 || dim >= (int)src->shape.size() || src->shape[(size_t)dim] % parts != 0)) {
            errors.push_back(name + " " + detail::shape_text(src->shape) + " does not split into " + std::to_string(parts) + " equal parts along dimension " + std::to_string(rule->split_dim));
            continue;
        }
        for (int k = 0; k < parts; ++k) {
            const std::string target = detail::fill(rule->to[(size_t)k], index);
            auto it = own.find(target);
            if (it == own.end()) {
                errors.push_back(name + " -> " + target + ": the model has no such parameter or buffer");
                continue;
            }
            if (!written.insert(target).second) {
                errors.push_back(target + " gets a value from more than one checkpoint tensor");
                continue;
            }
            auto t = src;
            if (parts > 1) {
                const int64_t width = src->shape[(size_t)dim] / parts;
                t = make_contiguous(narrow(src, dim, k * width, width));
            }
            if (!rule->rows.empty()) t = detail::permute_rows(t, rule->rows, false, name);
            const bool flip = detail::transposes(*rule, target, linear);
            if (flip && t->shape.size() != 2) {
                errors.push_back(name + " -> " + target + ": only a 2-D tensor can be transposed");
                continue;
            }
            if (flip) t = detail::transposed_copy(t);
            const auto& dst = it->second;
            if (t->shape != dst->shape && detail::squeezed(t->shape) == detail::squeezed(dst->shape)) t = detail::reshaped(t, dst->shape);
            if (t->shape != dst->shape) {
                errors.push_back(name + " -> " + target + ": " + detail::shape_text(t->shape) + (flip ? " after transposing" : "") +
                                 ", the model has " + detail::shape_text(dst->shape));
                continue;
            }
            auto value = t->to(dst->device, dst->dtype);
            ops::make_contiguous(*dst, *value);
        }
    }
    if (strict) {
        for (auto& [name, t] : model.state_dict()) {
            if (written.count(name)) continue;
            // The checkpoint name a rule expected for it, if any
            std::string expected, index;
            for (const Rule& r : rules) {
                for (const std::string& pattern : r.to) {
                    if (expected.empty() && detail::match(pattern, name, index)) expected = detail::fill(r.from, index);
                }
            }
            errors.push_back(name + ": no checkpoint tensor gives it a value" + (expected.empty() ? "" : " (the rules expect " + expected + ")"));
        }
    }
    if (!errors.empty()) detail::fail("load_pretrained", errors);
}

// From a model folder: model.safetensors, or shards with model.safetensors.index.json
inline void load_pretrained(Module& model, const std::string& dir, const std::vector<pretrained::Rule>& rules, bool strict = true) {
    load_pretrained(model, pretrained::Checkpoint(dir), rules, strict);
}

// The checkpoint tensors the rules make from the model, in float32 on the CPU: what load_pretrained reads, undone
// (parts joined, rows put back, Linear weights transposed back). A rule whose model tensors are absent writes nothing
// (an untied output head, a bias); every parameter and persistent buffer of the model must be written by some rule.
inline std::unordered_map<std::string, std::shared_ptr<Tensor>> pretrained_tensors(Module& model, const std::vector<pretrained::Rule>& rules) {
    using namespace pretrained;
    NoGradGuard no_grad;
    std::map<std::string, std::shared_ptr<Tensor>> own;  // sorted, so that layers come out in a fixed order
    for (auto& [name, t] : model.state_dict()) own.emplace(name, t);
    const auto linear = detail::linear_tensors(model, "weight"), biases = detail::linear_tensors(model, "bias");
    std::unordered_map<std::string, std::shared_ptr<Tensor>> out;
    std::unordered_set<std::string> saved;
    std::vector<std::string> errors;
    for (const Rule& rule : rules) {
        if (rule.to.empty()) continue;
        // The layer numbers the model has for this rule (none when its names have no {i})
        std::vector<std::string> indices;
        std::string index;
        for (const auto& entry : own) {
            if (detail::match(rule.to[0], entry.first, index)) indices.push_back(index);
        }
        for (const std::string& i : indices) {
            const std::string name = detail::fill(rule.from, i);
            std::vector<std::shared_ptr<Tensor>> parts;
            for (const std::string& pattern : rule.to) {
                const std::string target = detail::fill(pattern, i);
                auto it = own.find(target);
                if (it == own.end()) {
                    errors.push_back(name + ": the model has " + detail::fill(rule.to[0], i) + " but not " + target);
                    break;
                }
                auto t = make_contiguous(it->second)->to(Device::CPU, DType::Float32);
                if (biases.count(target)) t = detail::reshaped(t, {t->size()});  // [out], as torch keeps a bias
                if (detail::transposes(rule, target, linear)) {
                    if (t->shape.size() != 2) {
                        errors.push_back(target + ": only a 2-D tensor can be transposed");
                        break;
                    }
                    t = detail::transposed_copy(t);
                }
                if (!rule.rows.empty()) t = detail::permute_rows(t, rule.rows, true, name);
                parts.push_back(t);
                saved.insert(target);
            }
            if (parts.size() != rule.to.size()) continue;
            if (out.count(name)) {
                errors.push_back(name + " is written by more than one rule");
                continue;
            }
            out[name] = parts.size() == 1 ? parts[0] : make_contiguous(cat(parts, rule.split_dim));
        }
    }
    for (const auto& entry : own) {
        if (!saved.count(entry.first)) errors.push_back(entry.first + ": no rule writes it");
    }
    if (!errors.empty()) detail::fail("save_pretrained", errors);
    return out;
}

// Writes the rules' tensors to dir/model.safetensors (the folder must exist); config.json is the caller's
inline void save_pretrained(Module& model, const std::string& dir, const std::vector<pretrained::Rule>& rules) {
    io::save_safetensors(dir + "/model.safetensors", pretrained_tensors(model, rules));
}
