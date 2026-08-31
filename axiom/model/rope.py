"""Rotary positional embeddings (Su et al., 2021 — RoFormer).

Absolute learned positions add a vector ``p_t`` to each token. RoPE instead
*rotates* pairs of features in Q and K by an angle that depends on position:

    (q_{t,2i}, q_{t,2i+1})  ←  R(t · θ_i) · (q_{t,2i}, q_{t,2i+1})

where ``θ_i = 10000^{-2i/d}``. The dot product ``q_t · k_s`` then depends only
on the relative offset ``t - s``, which is exactly what causal LMs need.

Rotation is norm-preserving: ``||R v|| = ||v||``.
"""

from __future__ import annotations

import torch


def precompute_rope(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``cos, sin`` of shape ``(max_seq_len, head_dim)``.

    Frequencies are duplicated so they broadcast against the full head dim
    after the even/odd split used by ``rotate_half``.
    """
    if head_dim % 2 != 0:
        raise ValueError("head_dim must be even for RoPE")
    inv_freq = 1.0 / (
        theta
        ** (
            torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
            / head_dim
        )
    )
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, head_dim/2)
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).to(dtype=dtype)
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).to(dtype=dtype)
    return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Map ``(..., d)`` to ``(-x_{d/2:}, x_{:d/2})`` — a 90° rotation of pairs."""
    d = x.shape[-1]
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to ``x`` of shape ``(B, T, H, D)``. ``cos``/``sin``: ``(T, D)``."""
    if cos.ndim == 2:
        cos = cos[None, :, None, :]
        sin = sin[None, :, None, :]
    return (x * cos) + (rotate_half(x) * sin)
