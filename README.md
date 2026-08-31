# Axiom

A **Small Language Model built from first principles** in PyTorch.

Not a wrapper around Hugging Face `transformers`. Axiom implements the tokenizer, the Llama-style decoder, the training loop, and cached sampling in this repo — then explains *why* each piece exists in seven Jupyter notebooks.

It is designed as a portfolio project you can actually train: the `toy` config is ~4.2M parameters, fits on a CPU, and learns TinyStories-shaped English.

## What is implemented

| Piece | Paper / idea | Code |
|-------|----------------|------|
| Byte-level BPE | Sennrich et al. 2016; GPT-2 byte BPE | [`axiom/tokenizer/bpe.py`](axiom/tokenizer/bpe.py) |
| RMSNorm | Zhang & Sennrich 2019 | [`axiom/model/norm.py`](axiom/model/norm.py) |
| RoPE | Su et al. 2021 (RoFormer) | [`axiom/model/rope.py`](axiom/model/rope.py) |
| Grouped-Query Attention | Ainslie et al. 2023 | [`axiom/model/attention.py`](axiom/model/attention.py) |
| SwiGLU | Shazeer 2020 | [`axiom/model/mlp.py`](axiom/model/mlp.py) |
| Pre-norm decoder + tied embeddings | Llama 2 (Touvron et al. 2023) | [`axiom/model/transformer.py`](axiom/model/transformer.py) |
| AdamW + warmup-cosine | Loshchilov & Hutter 2019 | [`axiom/train/loop.py`](axiom/train/loop.py) |
| KV-cache sampling, top-k / top-p | Holtzman et al. 2020 | [`axiom/infer/generate.py`](axiom/infer/generate.py) |

The model is a decoder-only transformer:

```
token ids → embedding
          → N × (RMSNorm → GQA+RoPE → residual → RMSNorm → SwiGLU → residual)
          → RMSNorm → tied LM head → softmax
```

**Grouped-query attention** stores fewer KV heads than query heads, so the generate-time cache is smaller. **RoPE** rotates Q/K by a position-dependent angle so attention scores depend on relative offset, not a learned position table. **SwiGLU** gates the MLP hidden state with SiLU. Embeddings and the softmax matrix are **tied**.

## Quick start

Python 3.11+, then:

```bash
uv venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu   # or CUDA torch
uv pip install -e ".[dev]"

axiom tokenize --config configs/toy.yaml
axiom train    --config configs/toy.yaml
axiom eval     --config configs/toy.yaml --ckpt checkpoints/toy/best.pt
axiom generate --ckpt checkpoints/toy/best.pt --prompt "Once upon a time" --temperature 0.8 --top-p 0.9
```

`tokenize` streams a 40 MB prefix of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (Eldan & Li, 2023), trains a 4 096-token BPE, and packs tokens. `train` runs AdamW on random 256-token crops.

Tests: `python -m pytest tests/ -v`

## Configs

Same `AxiomLM` class. Only YAML changes.

| Config | Layers | Dim | Heads / KV | Vocab | Seq | Params | Role |
|--------|--------|-----|------------|-------|-----|--------|------|
| [`configs/toy.yaml`](configs/toy.yaml) | 4 | 256 | 4 / 2 | 4096 | 256 | ~4.2M | CPU, this repo's default |
| [`configs/small.yaml`](configs/small.yaml) | 8 | 512 | 8 / 4 | 8192 | 512 | ~25M | Laptop / single GPU |
| [`configs/base.yaml`](configs/base.yaml) | 12 | 768 | 12 / 4 | 8192 | 1024 | ~80M | Scale-up recipe |

Chinchilla scaling (Hoffmann et al. 2022): for a bigger config you need more tokens, not just more layers. TinyStories is small and clean on purpose — that is why a 4M model can still emit story-like text.

## Learn the math

Notebooks are the curriculum. Each one: formula → a tiny numpy/PyTorch demo → the module in `axiom/`.

1. [Foundations](notebooks/01_foundations.ipynb) — embeddings, softmax, cross-entropy, why $1/\sqrt{d_k}$
2. [Tokenization](notebooks/02_tokenization.ipynb) — BPE as compression
3. [Attention](notebooks/03_attention.ipynb) — causal QKV, multi-head, GQA
4. [RoPE and norms](notebooks/04_rope_and_norms.ipynb) — rotations preserve length; RMS vs LayerNorm
5. [The block](notebooks/05_the_block.ipynb) — pre-norm residuals, SwiGLU, `AxiomLM`
6. [Training](notebooks/06_training.ipynb) — teacher forcing, AdamW, cosine, $\mathcal{L}\approx\ln V$ at init
7. [Inference](notebooks/07_inference.ipynb) — KV cache and sampling from `best.pt`

```bash
jupyter lab notebooks/
```

## Sample generations

`toy` config, **4.2M parameters**, trained 2 500 steps on a 40 MB TinyStories slice (~10M tokens, 8 192 tokens/step). Held-out NLL **2.15** (perplexity **~8.6**). Untrained NLL is $\ln 4096 \approx 8.32$.

**Prompt:** `Once upon a time` (temperature 0.7, top-p 0.9)

> Once upon a time, there was a little girl named Lily. She loved to play outside in the sun and feel the warm sunshine on her face. One day, Lily's mommy said, "Lily, let's go play!"
> Lily was very excited and started to play with her toys. She had so much fun playing with her friends. When it was time to go home, Lily put her toys away and her mommy said, "Thank you for playing with me, mommy!"

**Prompt:** `Once upon a time` (greedy)

> Once upon a time, there was a little girl named Lily. She loved to play outside in the sun and feel the warm sun on her face. One day, Lily's mom asked her to help with the sunflower. Lily was so excited to help and they went to the park.
> As they were walking, Lily saw a big, scary dog. The dog was barking and Lily was scared.

This is a 4M-parameter model trained from random weights. It learned TinyStories syntax, names, and dialogue — not world knowledge. More tokens and `configs/small.yaml` on a GPU continue the same curve. Full transcripts: [`samples/toy_generations.txt`](samples/toy_generations.txt).

## Project layout

```
axiom/
  tokenizer/bpe.py      byte-level BPE (GPT-2 regex pretokenize)
  model/                RMSNorm, RoPE, GQA, SwiGLU, AxiomLM
  train/                TinyStories download, packing, train loop
  infer/generate.py     KV-cache generate + nucleus sampling
  eval/perplexity.py    held-out NLL / perplexity
  cli.py                axiom tokenize | train | eval | generate
configs/                toy / small / base
notebooks/              seven lessons
tests/                  tokenizer round-trip, RoPE norm, causality, generate
```

## What this is not

No Hugging Face model classes, no RLHF/DPO, no custom CUDA/FlashAttention kernels, no multi-GPU. Those are systems or post-training work. The same YAML configs are how you would scale this code: more data (`data.train_bytes: null` for full TinyStories), a GPU, `configs/small.yaml` or `base.yaml`.

## License

MIT.
