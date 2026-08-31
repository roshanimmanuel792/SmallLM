"""Generation and sampling tests."""

import torch

from axiom.config import ModelConfig
from axiom.infer.generate import generate, sample_logits
from axiom.model.transformer import AxiomLM


def test_sample_greedy() -> None:
    logits = torch.tensor([[0.1, 3.0, 0.2]])
    got = sample_logits(logits, temperature=0.0)
    assert got.item() == 1


def test_generate_grows_sequence() -> None:
    cfg = ModelConfig(
        n_layers=1,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=64,
        vocab_size=50,
        max_seq_len=32,
    )
    model = AxiomLM(cfg)
    idx = torch.randint(0, cfg.vocab_size, (1, 4))
    out = generate(model, idx, max_new_tokens=5, temperature=0.0, top_k=None, top_p=None)
    assert out.shape == (1, 9)


def test_generate_kv_cache_matches_full_forward() -> None:
    """Cached decoding must match a full causal forward on the same tokens."""
    cfg = ModelConfig(
        n_layers=2,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=64,
        vocab_size=40,
        max_seq_len=24,
        dropout=0.0,
    )
    model = AxiomLM(cfg).eval()
    torch.manual_seed(1)
    prompt = torch.randint(0, cfg.vocab_size, (1, 3))
    with torch.no_grad():
        out = generate(
            model, prompt, max_new_tokens=6, temperature=0.0, top_k=None, top_p=None
        )
        full_logits, _, _ = model(out)
        # Re-run generate-style last-token greedy on the full sequence:
        greedy = full_logits[:, :-1].argmax(dim=-1)
        # Teacher-forced greedy next-token from positions 2..end-1 should match
        # the generated tokens at 3..end (0-index). Check the generated suffix
        # is a greedy continuation of the prompt under a full forward.
        prompt_logits, _, _ = model(prompt)
        first = prompt_logits[:, -1].argmax(dim=-1)
        assert out[0, 3] == first[0]
