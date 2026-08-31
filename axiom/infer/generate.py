"""Autoregressive generation with KV cache, temperature, top-k, and top-p."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from axiom.model.transformer import AxiomLM


def sample_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Sample a token id from ``logits`` of shape ``(B, V)``. Returns ``(B, 1)``."""
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        v, _ = torch.topk(logits, k)
        logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        mask = cum - probs > top_p
        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(
            -1, sorted_idx, sorted_logits
        )
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate(
    model: AxiomLM,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int | None = 40,
    top_p: float | None = 0.9,
    eos_id: int | None = None,
) -> torch.Tensor:
    """Prefill ``idx`` (B, T), then sample ``max_new_tokens`` with a KV cache."""
    model.eval()
    if idx.size(1) == 0:
        raise ValueError("prompt is empty")
    logits, _, caches = model(idx, start_pos=0, caches=None)
    for _ in range(max_new_tokens):
        next_id = sample_logits(logits[:, -1, :], temperature, top_k, top_p)
        idx = torch.cat([idx, next_id], dim=1)
        if eos_id is not None and bool((next_id.squeeze(-1) == eos_id).all()):
            break
        if idx.size(1) >= model.cfg.max_seq_len:
            break
        logits, _, caches = model(
            next_id, start_pos=idx.size(1) - 1, caches=caches
        )
    return idx
