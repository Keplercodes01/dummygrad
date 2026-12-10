"""dummygrad against Hugging Face on real pretrained models: token ids against `tokenizers`, logits and
greedy text against `transformers`. Needs a GPU machine with torch, transformers and internet (Colab, Kaggle).

    cmake --build build --target pretrained_dump
    python tests/compare_pretrained.py --build build [--models gpt2 smollm qwen qwen3]

Exits 1 if any check fails. Thresholds: fp32 logits within 1e-4 of the largest logit and the same most likely
token at every position; fp16 within 2e-2 and the same token at 95% of positions; the greedy continuation
equal; token ids equal on every text (texts outside the scripts the splitter knows exactly are reported but
expected to differ, see the top of src/tokenizer.h).
"""

import argparse
import os
import struct
import subprocess
import sys

import numpy as np

MODELS = {
    "gpt2": ("openai-community/gpt2", "gpt2"),
    "smollm": ("HuggingFaceTB/SmolLM-135M", "llama"),
    "qwen": ("Qwen/Qwen2.5-0.5B", "llama"),  # attention biases, another splitting rule
    "qwen3": ("Qwen/Qwen3-0.6B", "llama"),  # per-head query and key norms, head_dim != hidden / heads
}

# (label, text, exact): exact means the splitter is documented to match the original on it
TEXTS = [
    ("english", "The quick brown fox jumps over the lazy dog.", True),
    ("spaces", "  leading, trailing   and   runs of spaces  ", True),
    ("lines", "line one\nline two\r\n\n\ttabbed\n\n\n", True),
    ("contractions", "I'll've DON'T you're it's we'd THEY'RE", True),
    ("numbers", "12345 3.14159 1,000,000 2024-12-01 0x1F 007", True),
    ("code", "def f(x):\n    return {'a': [x**2, x // 3]}  # comment\n", True),
    ("url", "https://example.com/path?q=1&r=two#frag user@mail.org", True),
    ("punctuation", "Wait... what?! (Really) [yes] {no} <maybe> -- ok; fine: done.", True),
    ("accents", "café naïve Zürich résumé façade Øresund", True),
    ("greek_cyrillic", "Καλημέρα κόσμε. Привет, мир!", True),
    ("arabic_hebrew", "مرحبا بالعالم שלום עולם", True),
    ("cjk", "你好，世界。今日は良い天気です。안녕하세요 세계", True),
    ("emoji", "I ❤️ 🍕 and 👩‍💻 👍🏽 🇺🇸", True),
    ("special_literal", "before<|endoftext|>after", True),
    ("long_word", "Pneumonoultramicroscopicsilicovolcanoconiosis" * 3, True),
    ("decomposed", "café ñ", False),  # NFC is not applied
    ("devanagari", "नमस्ते दुनिया", False),
    ("thai", "สวัสดีชาวโลก", False),
    ("mixed", "Price: €42.50 (≈ $45) — 50% off™ «quotes» ‘single’", True),
    ("empty", "", True),
]

PROMPT = ("The history of mathematics deals with the origin of discoveries in mathematics and the mathematical "
          "methods and notation of the past. Before the modern age and the worldwide spread of knowledge,")


def download(repo, root):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, local_dir=os.path.join(root, repo.replace("/", "--")),
                             allow_patterns=["config.json", "generation_config.json", "tokenizer.json",
                                             "tokenizer_config.json", "*.safetensors", "*.safetensors.index.json"])


def compare_model(name, build, root):
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    repo, kind = MODELS[name]
    model_dir = download(repo, root)
    work = os.path.join(root, "work-" + name)
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(work, "texts.bin"), "wb") as f:
        for _, text, _ in TEXTS:
            b = text.encode("utf-8")
            f.write(struct.pack("<I", len(b)) + b)
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    prompt = tok.encode(PROMPT, add_special_tokens=False).ids
    with open(os.path.join(work, "prompt.txt"), "w") as f:
        f.write(" ".join(map(str, prompt)))

    run = subprocess.run([os.path.join(build, "pretrained_dump"), kind, model_dir, work], capture_output=True, text=True)
    print(run.stdout + run.stderr, end="")
    failures = []

    # Token ids
    ids_path = os.path.join(work, "ids.txt")
    if "tokenizer failed" in run.stdout or not os.path.exists(ids_path):
        failures.append("tokenizer")
        ours, trips = None, None
    else:
        ours = open(ids_path).read().split("\n")
        trips = open(os.path.join(work, "roundtrip.txt")).read().split()
    exact_ok = exact_n = 0
    for i, (label, text, exact) in enumerate(TEXTS if ours is not None else []):
        theirs = tok.encode(text).ids
        mine = ours[i].split()
        same = mine == [str(t) for t in theirs]
        if exact:
            exact_n += 1
            exact_ok += same
        if not same:
            k = next((j for j in range(min(len(mine), len(theirs))) if mine[j] != str(theirs[j])), min(len(mine), len(theirs)))
            note = "expected (not exact)" if not exact else "FAIL"
            print(f"  ids {label}: differ at {k} ({note}): ours {' '.join(mine[k:k + 6])} | theirs {' '.join(map(str, theirs[k:k + 6]))}")
            if exact:
                failures.append(f"ids {label}")
        if trips[i] != "1":
            print(f"  roundtrip {label}: decoding does not give the text back")
            failures.append(f"roundtrip {label}")
    if ours is not None:
        print(f"  ids: {exact_ok}/{exact_n} texts equal")

    # Logits
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32, attn_implementation="eager")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    ids = torch.tensor([prompt], device=device)
    with torch.no_grad():
        ref = model(ids).logits[0].float().cpu().numpy()
    vocab = ref.shape[-1]
    scale = float(np.abs(ref).max())

    def check(file, tol, agree_min, label):
        path = os.path.join(work, file)
        if not os.path.exists(path):
            return
        got = np.fromfile(path, dtype=np.float32)
        if got.size != ref.size:
            # The checkpoint's embedding may be padded past the tokenizer's vocabulary
            got = got.reshape(len(prompt), -1)[:, :vocab]
        got = got.reshape(ref.shape)
        err = float(np.abs(got - ref).max()) / scale
        agree = float((got.argmax(-1) == ref.argmax(-1)).mean())
        ok = err <= tol and agree >= agree_min
        print(f"  logits {label}: max error {err:.2e} of the largest logit ({scale:.1f}), same top token at {agree:.1%} of {len(prompt)} positions: {'ok' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"logits {label}")

    check("logits_fp32.bin", 1e-4, 1.0, "fp32")
    check("logits_fp16.bin", 2e-2, 0.95, "fp16")

    # Greedy continuation with the KV cache
    with torch.no_grad():
        out = model.generate(ids, do_sample=False, max_new_tokens=32, min_new_tokens=32, pad_token_id=0)[0].tolist()
    mine = [int(t) for t in open(os.path.join(work, "greedy.txt")).read().split()]
    if mine == out:
        print(f"  greedy: 32 tokens equal: ok  ({tok.decode(out[len(prompt):])!r})")
    else:
        k = next((j for j in range(min(len(mine), len(out))) if mine[j] != out[j]), min(len(mine), len(out)))
        print(f"  greedy: differ at token {k - len(prompt)}: FAIL\n    ours   {tok.decode(mine[len(prompt):])!r}\n    theirs {tok.decode(out[len(prompt):])!r}")
        failures.append("greedy")
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return failures


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build", default="build")
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--root", default="pretrained-check", help="where models and outputs go")
    a = p.parse_args()
    failed = {}
    for name in a.models:
        print(f"== {name} ({MODELS[name][0]})", flush=True)
        try:
            f = compare_model(name, os.path.abspath(a.build), os.path.abspath(a.root))
        except Exception as e:  # report and go on to the next model
            f = [f"error: {e!r}"]
            print("  " + f[0])
        if f:
            failed[name] = f
    print("\n" + ("all checks passed" if not failed else "failed: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in failed.items())))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
