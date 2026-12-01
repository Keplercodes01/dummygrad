// Writes what dummygrad makes of a pretrained Hugging Face model, for tests/compare_pretrained.py to check
// against transformers and tokenizers. Not a test on its own: it needs a downloaded model.
//
//   ./pretrained_dump gpt2|llama MODEL_DIR WORK_DIR
//
// WORK_DIR holds texts.bin (texts, each as a little-endian uint32 byte count and the bytes) and prompt.txt
// (token ids, space-separated). Written there:
//   ids.txt          one line per text: its ids from tokenizer.json
//   roundtrip.txt    one line per text: 1 when decoding the ids gives the text back
//   logits_fp32.bin  [prompt length, vocab] float32, on the GPU if there is one
//   logits_fp16.bin  the same under fp16 autocast (GPU only)
//   greedy.txt       the prompt and 32 greedy tokens, with the KV cache

#include "dummy_core.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static std::vector<std::string> read_texts(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::vector<std::string> texts;
    uint32_t n;
    while (in.read(reinterpret_cast<char*>(&n), 4)) {
        std::string s(n, '\0');
        if (n && !in.read(&s[0], n)) throw std::runtime_error("truncated " + path);
        texts.push_back(std::move(s));
    }
    return texts;
}

static void write_floats(const std::string& path, const std::vector<float>& v) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * sizeof(float)));
}

template <typename Model>
static void dump_model(Model& model, const std::string& work) {
    std::vector<float> prompt;
    {
        std::ifstream in(work + "/prompt.txt");
        int64_t id;
        while (in >> id) prompt.push_back((float)id);
    }
    Device device = Device::CPU;
#ifdef USE_CUDA
    int gpus = 0;
    if (cudaGetDeviceCount(&gpus) == cudaSuccess && gpus > 0) device = Device::CUDA;
#endif
    model.to(device);
    model.eval();
    NoGradGuard no_grad;
    auto ids = tensor(prompt, {1, (int64_t)prompt.size()}, device);
    write_floats(work + "/logits_fp32.bin", model.forward(ids)->to_vector());
    std::cout << "logits fp32 on " << (device == Device::CUDA ? "CUDA" : "CPU") << "\n";
    if (device == Device::CUDA) {
        AutocastGuard autocast(DType::Float16);
        write_floats(work + "/logits_fp16.bin", model.forward(ids)->to_vector());
        std::cout << "logits fp16\n";
    }
    GenerateOptions o;
    o.max_new_tokens = 32;
    o.temperature = 0.0f;
    std::ofstream greedy(work + "/greedy.txt");
    for (float t : generate(model, ids, o)->to_vector()) greedy << (int64_t)t << " ";
    std::cout << "greedy\n";
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: pretrained_dump gpt2|llama MODEL_DIR WORK_DIR\n";
        return 2;
    }
    const std::string kind = argv[1], dir = argv[2], work = argv[3];
    try {
        auto tok = Tokenizer::from_file(dir + "/tokenizer.json");
        std::ofstream ids_out(work + "/ids.txt"), round_out(work + "/roundtrip.txt");
        for (const auto& text : read_texts(work + "/texts.bin")) {
            std::vector<int64_t> ids;
            try {
                ids = tok.encode(text);
            } catch (const std::exception& e) {
                ids_out << "error " << e.what() << "\n";
                round_out << "0\n";
                continue;
            }
            for (int64_t id : ids) ids_out << id << " ";
            ids_out << "\n";
            round_out << (tok.decode(tok.encode(text, /*special=*/false)) == text ? 1 : 0) << "\n";
        }
        std::cout << "tokenizer\n";
    } catch (const std::exception& e) {
        std::cout << "tokenizer failed: " << e.what() << "\n";
    }
    try {
        if (kind == "gpt2") {
            auto model = load_gpt2(dir);
            dump_model(model, work);
        } else {
            auto model = load_llama(dir);
            dump_model(model, work);
        }
    } catch (const std::exception& e) {
        std::cout << "model failed: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
