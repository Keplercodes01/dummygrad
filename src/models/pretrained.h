#pragma once
// Models saved in the Hugging Face format: a folder with config.json and model.safetensors, or several
// .safetensors files and model.safetensors.index.json.
//
//   auto model = load_llama("path/to/Llama-3.2-1B");   // Llama or Mistral
//   model.to(Device::CUDA);
//   auto gpt2 = load_gpt2("path/to/gpt2");
//   save_llama(model, "my-model");                     // readable by transformers
//
// Each is a list of name rules for load_pretrained / save_pretrained (checkpoint_rules.h); llama_rules and
// gpt2_rules return them, as a starting point for models of your own.

#include "checkpoint_rules.h"
#include "init.h"
#include "json.h"
#include "transformer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// The model a Llama-family config.json describes. max_seq_len limits the positions (0: the config's limit).
inline ModernTransformerConfig llama_config(const json::Value& c, int64_t max_seq_len = 0) {
    const std::string type = c.get_string("model_type", "llama");
    if (type != "llama" && type != "mistral") throw std::runtime_error("load_llama: model type \"" + type + "\" is not supported (llama and mistral are)");
    const std::string act = c.get_string("hidden_act", "silu");
    if (act != "silu" && act != "swish") throw std::runtime_error("load_llama: activation \"" + act + "\" is not supported");
    ModernTransformerConfig m;
    m.vocab_size = (int)c.at("vocab_size").as_int();
    m.d_model = (int)c.at("hidden_size").as_int();
    m.hidden_dim = (int)c.at("intermediate_size").as_int();
    m.n_layers = (int)c.at("num_hidden_layers").as_int();
    m.n_heads = (int)c.at("num_attention_heads").as_int();
    m.n_kv_heads = (int)c.get_int("num_key_value_heads", m.n_heads);
    m.head_dim = (int)c.get_int("head_dim", 0);
    m.norm_eps = (float)c.get("rms_norm_eps", 1e-6);
    m.tie_embeddings = c.get_bool("tie_word_embeddings", false);
    m.qkv_bias = m.out_bias = c.get_bool("attention_bias", false);  // all four projections, or none
    m.ffn_bias = c.get_bool("mlp_bias", false);

    // Newer files keep all of RoPE in rope_parameters, older ones in rope_theta and rope_scaling
    const json::Value* rope = c.find("rope_parameters");
    if (!rope || !rope->is_object()) rope = c.find("rope_scaling");
    m.rope_theta = (float)c.get("rope_theta", rope && rope->is_object() ? rope->get("rope_theta", 10000.0) : 10000.0);
    if (rope && rope->is_object()) {
        const std::string kind = rope->get_string("rope_type", rope->get_string("type", "default"));
        m.rope_scaling.factor = (float)rope->get("factor", 1.0);
        if (kind == "linear") {
            m.rope_scaling.type = RopeScaling::Type::Linear;
        } else if (kind == "llama3") {
            m.rope_scaling.type = RopeScaling::Type::Llama3;
            m.rope_scaling.low_freq_factor = (float)rope->get("low_freq_factor", 1.0);
            m.rope_scaling.high_freq_factor = (float)rope->get("high_freq_factor", 4.0);
            m.rope_scaling.original_max_positions = (float)rope->get("original_max_position_embeddings", 8192.0);
        } else if (kind != "default") {
            throw std::runtime_error("load_llama: RoPE scaling \"" + kind + "\" is not supported (linear and llama3 are)");
        }
    }
    int64_t positions = c.get_int("max_position_embeddings", 2048);
    // Within its window, sliding-window attention is ordinary attention
    if (c.get_bool("use_sliding_window", type == "mistral")) positions = std::min(positions, c.get_int("sliding_window", positions));
    m.max_seq_len = (int)(max_seq_len > 0 ? std::min(max_seq_len, positions) : positions);
    return m;
}

// The names of a Hugging Face Llama checkpoint for a ModernTransformer: Linear weights transposed, the rows of the
// query and key projections reordered for RoPE (see pretrained::rotary_order)
inline std::vector<pretrained::Rule> llama_rules(const ModernTransformer& m) {
    using pretrained::Rule;
    const auto q = pretrained::rotary_order(m.n_heads, m.head_dim), k = pretrained::rotary_order(m.n_kv_heads, m.head_dim);
    std::vector<Rule> rules = {
        {"model.embed_tokens.weight", "token_emb.weight"},
        m.lm_head ? Rule("lm_head.weight", "lm_head") : Rule::ignore("lm_head.weight"),  // tied: some files hold a copy
        {"model.norm.weight", "rms_f.gamma"},
        {"model.layers.{i}.input_layernorm.weight", "blocks.{i}.rms1.gamma"},
        {"model.layers.{i}.post_attention_layernorm.weight", "blocks.{i}.rms2.gamma"},
        Rule::ignore("model.layers.{i}.self_attn.rotary_emb.inv_freq"),
    };
    const std::pair<const char*, const char*> linears[] = {
        {"self_attn.q_proj", "attn.W_q"}, {"self_attn.k_proj", "attn.W_k"}, {"self_attn.v_proj", "attn.W_v"},
        {"self_attn.o_proj", "attn.W_o"}, {"mlp.gate_proj", "ffn.w_gate"},  {"mlp.up_proj", "ffn.w_up"},
        {"mlp.down_proj", "ffn.w_down"},
    };
    for (const auto& [hf, here] : linears) {
        for (const char* part : {".weight", ".bias"}) {
            Rule r(std::string("model.layers.{i}.") + hf + part, std::string("blocks.{i}.") + here + part);
            if (std::string(hf) == "self_attn.q_proj") r.reorder_rows(q);
            if (std::string(hf) == "self_attn.k_proj") r.reorder_rows(k);
            rules.push_back(r);
        }
    }
    return rules;
}

// A Llama or Mistral model in float32 on the CPU
inline ModernTransformer load_llama(const std::string& dir, int64_t max_seq_len = 0) {
    auto config = llama_config(json::parse_file(dir + "/config.json"), max_seq_len);
    SkipInitGuard skip_init;
    ModernTransformer m(config);
    load_pretrained(m, dir, llama_rules(m));
    return m;
}

// Writes config.json and model.safetensors, in float32, into an existing folder
inline void save_llama(ModernTransformer& m, const std::string& dir) {
    const auto& cfg = m.config;
    // What a Llama config.json can express
    if (cfg.qkv_bias != cfg.out_bias) throw std::runtime_error("save_llama: Llama has biases on all four attention projections or on none");
    if (cfg.qk_norm) throw std::runtime_error("save_llama: Llama has no query and key norms");
    for (auto& [name, mod] : m.named_modules()) {
        auto* l = dynamic_cast<Linear*>(mod);
        if (l && l->lora_A) throw std::runtime_error("save_llama: merge the LoRA adapters first");
    }
    save_pretrained(m, dir, llama_rules(m));

    std::ostringstream os;
    os.precision(9);
    auto yes = [](bool v) { return v ? "true" : "false"; };
    os << "{\n  \"architectures\": [\"LlamaForCausalLM\"],\n"
       << "  \"model_type\": \"llama\",\n"
       << "  \"hidden_act\": \"silu\",\n"
       << "  \"vocab_size\": " << m.vocab_size << ",\n"
       << "  \"hidden_size\": " << m.d_model << ",\n"
       << "  \"intermediate_size\": " << m.blocks[0]->ffn.w_gate.W->shape[1] << ",\n"
       << "  \"num_hidden_layers\": " << m.blocks.size() << ",\n"
       << "  \"num_attention_heads\": " << m.n_heads << ",\n"
       << "  \"num_key_value_heads\": " << m.n_kv_heads << ",\n"
       << "  \"head_dim\": " << m.head_dim << ",\n"
       << "  \"max_position_embeddings\": " << m.max_seq_len << ",\n"
       << "  \"rms_norm_eps\": " << cfg.norm_eps << ",\n"
       << "  \"rope_theta\": " << cfg.rope_theta << ",\n";
    if (cfg.rope_scaling.type == RopeScaling::Type::Linear) {
        os << "  \"rope_scaling\": {\"rope_type\": \"linear\", \"factor\": " << cfg.rope_scaling.factor << "},\n";
    } else if (cfg.rope_scaling.type == RopeScaling::Type::Llama3) {
        os << "  \"rope_scaling\": {\"rope_type\": \"llama3\", \"factor\": " << cfg.rope_scaling.factor
           << ", \"low_freq_factor\": " << cfg.rope_scaling.low_freq_factor << ", \"high_freq_factor\": " << cfg.rope_scaling.high_freq_factor
           << ", \"original_max_position_embeddings\": " << (int64_t)cfg.rope_scaling.original_max_positions << "},\n";
    }
    os << "  \"attention_bias\": " << yes(cfg.qkv_bias) << ",\n"
       << "  \"mlp_bias\": " << yes(cfg.ffn_bias) << ",\n"
       << "  \"tie_word_embeddings\": " << yes(!m.lm_head) << ",\n"
       << "  \"torch_dtype\": \"float32\"\n}\n";
    std::ofstream config(dir + "/config.json");
    if (!config) throw std::runtime_error("save_llama: cannot write into " + dir);
    config << os.str();
}

// The names of a Hugging Face GPT-2 checkpoint for a GPT, under prefix ("transformer." or none). GPT-2 keeps its
// projections [in, out] already, and the query, key and value projections side by side in one tensor.
inline std::vector<pretrained::Rule> gpt2_rules(const std::string& prefix = "") {
    using pretrained::Rule;
    const std::string h = prefix + "h.{i}.", b = "blocks.{i}.";
    std::vector<Rule> rules = {
        {prefix + "wte.weight", "token_emb.weight"},
        {prefix + "wpe.weight", "pos_emb.weight"},
        {prefix + "ln_f.weight", "ln_f.gamma"},
        {prefix + "ln_f.bias", "ln_f.beta"},
        {h + "ln_1.weight", b + "ln1.gamma"},
        {h + "ln_1.bias", b + "ln1.beta"},
        {h + "ln_2.weight", b + "ln2.gamma"},
        {h + "ln_2.bias", b + "ln2.beta"},
        Rule::split(h + "attn.c_attn.weight", {b + "attn.W_q.weight", b + "attn.W_k.weight", b + "attn.W_v.weight"}, 1).as_stored(),
        Rule::split(h + "attn.c_attn.bias", {b + "attn.W_q.bias", b + "attn.W_k.bias", b + "attn.W_v.bias"}, 0),
        Rule(h + "attn.c_proj.weight", b + "attn.W_o.weight").as_stored(),
        {h + "attn.c_proj.bias", b + "attn.W_o.bias"},
        Rule(h + "mlp.c_fc.weight", b + "ffn.fc1.weight").as_stored(),
        {h + "mlp.c_fc.bias", b + "ffn.fc1.bias"},
        Rule(h + "mlp.c_proj.weight", b + "ffn.fc2.weight").as_stored(),
        {h + "mlp.c_proj.bias", b + "ffn.fc2.bias"},
        // The causal mask buffers of older files, and a copy of the tied output head
        Rule::ignore(h + "attn.bias"),
        Rule::ignore(h + "attn.masked_bias"),
        Rule::ignore("lm_head.weight"),
    };
    return rules;
}

// GPT-2 (any size) in float32 on the CPU
inline GPT load_gpt2(const std::string& dir) {
    auto cfg = json::parse_file(dir + "/config.json");
    const std::string act = cfg.get_string("activation_function", "gelu_new");
    if (act != "gelu_new" && act != "gelu_pytorch_tanh") throw std::runtime_error("load_gpt2: activation \"" + act + "\" is not supported");
    if (std::abs(cfg.get("layer_norm_epsilon", 1e-5) - 1e-5) > 1e-9) throw std::runtime_error("load_gpt2: layer_norm_epsilon must be 1e-5");
    const int64_t V = cfg.at("vocab_size").as_int(), P = cfg.at("n_positions").as_int(), D = cfg.at("n_embd").as_int();
    if (cfg.get_int("n_inner", 4 * D) != 4 * D) throw std::runtime_error("load_gpt2: n_inner must be 4 * n_embd");
    pretrained::Checkpoint c(dir);
    SkipInitGuard skip_init;
    GPT m((int)V, (int)P, (int)D, (int)cfg.at("n_head").as_int(), (int)cfg.at("n_layer").as_int());
    load_pretrained(m, c, gpt2_rules(c.has("wte.weight") ? "" : "transformer."));
    return m;
}
