"""Held-out cross-entropy and perplexity."""

from __future__ import annotations

import math

import torch

from axiom.model.transformer import AxiomLM
from axiom.train.data import iter_batches


@torch.no_grad()
def estimate_loss(
    model: AxiomLM,
    tokens: torch.Tensor,
    seq_len: int,
    batch_size: int,
    n_batches: int,
    device: torch.device,
) -> tuple[float, float]:
    """Return ``(mean_nll, perplexity)`` over ``n_batches`` random crops."""
    model.eval()
    batches = iter_batches(tokens, seq_len, batch_size, device)
    total = 0.0
    for _ in range(n_batches):
        x, y = next(batches)
        _logits, loss, _ = model(x, targets=y)
        total += float(loss.item())
    mean = total / n_batches
    ppl = math.exp(min(mean, 20.0))  # clamp for numerical sanity
    return mean, ppl
