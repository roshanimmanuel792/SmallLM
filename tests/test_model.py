"""Model shape, math, and causality tests."""

import torch

from axiom.config import ModelConfig
from axiom.model.attention import repeat_kv
from axiom.model.norm import RMSNorm
from axiom.model.rope import apply_rope, precompute_rope
from axiom.model.transformer import AxiomLM


def _tiny_cfg(**kwargs) -> ModelConfig:
    defaults = dict(
        n_layers=2,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=64,
        vocab_size=128,
        max_seq_len=32,
        dropout=0.0,
    )
    defaults.update(kwargs)
    return ModelConfig(**defaults)


def test_rope_preserves_norm() -> None:
    head_dim, t, h = 16, 8, 4
    cos, sin = precompute_rope(head_dim, t)
    x = torch.randn(2, t, h, head_dim)
    y = apply_rope(x, cos, sin)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)


def test_rmsnorm_unit_rms() -> None:
    x = torch.randn(2, 5, 16)
    y = RMSNorm(16)(x)
    rms = y.float().pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5)


def test_repeat_kv_shape() -> None:
    x = torch.randn(2, 6, 2, 8)
    y = repeat_kv(x, 2)
    assert y.shape == (2, 6, 4, 8)
    assert torch.equal(y[:, :, 0], x[:, :, 0])
    assert torch.equal(y[:, :, 1], x[:, :, 0])


def test_forward_shapes_and_loss() -> None:
    cfg = _tiny_cfg()
    model = AxiomLM(cfg)
    idx = torch.randint(0, cfg.vocab_size, (3, 10))
    targets = torch.randint(0, cfg.vocab_size, (3, 10))
    logits, loss, caches = model(idx, targets=targets)
    assert logits.shape == (3, 10, cfg.vocab_size)
    assert loss is not None and loss.ndim == 0
    assert len(caches) == cfg.n_layers
    assert caches[0][0].shape == (3, 10, cfg.n_kv_heads, cfg.head_dim)


def test_param_count_positive() -> None:
    model = AxiomLM(_tiny_cfg())
    assert model.n_params() > 0
    assert model.n_params(non_embedding=True) < model.n_params()


def test_causality_later_tokens_do_not_affect_earlier_logits() -> None:
    cfg = _tiny_cfg()
    model = AxiomLM(cfg)
    model.eval()
    torch.manual_seed(0)
    x1 = torch.randint(0, cfg.vocab_size, (2, 12))
    x2 = x1.clone()
    t = 5
    x2[:, t:] = (x2[:, t:] + 1) % cfg.vocab_size
    with torch.no_grad():
        logits1, _, _ = model(x1)
        logits2, _, _ = model(x2)
    assert torch.allclose(logits1[:, :t], logits2[:, :t], atol=1e-5, rtol=1e-5)


def test_backward_smoke() -> None:
    cfg = _tiny_cfg()
    model = AxiomLM(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 7))
    targets = torch.randint(0, cfg.vocab_size, (2, 7))
    _, loss, _ = model(idx, targets=targets)
    loss.backward()
    grads = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(g == g for g in grads)  # no NaNs
