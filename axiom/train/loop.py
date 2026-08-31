"""AdamW + warmup-cosine training loop with eval and checkpointing."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
from tqdm import tqdm

from axiom.config import AxiomConfig
from axiom.eval.perplexity import estimate_loss
from axiom.model.transformer import AxiomLM
from axiom.train.data import iter_batches


def cosine_lr(step: int, warmup: int, max_steps: int, lr: float, min_lr: float) -> float:
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup) / max(1, max_steps - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (lr - min_lr)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(
    path: Path,
    model: AxiomLM,
    cfg: AxiomConfig,
    step: int,
    val_loss: float,
    tokenizer_path: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": cfg.to_dict(),
            "step": step,
            "val_loss": val_loss,
            "tokenizer_path": tokenizer_path,
        },
        path,
    )


def train_model(
    cfg: AxiomConfig,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    device: torch.device | None = None,
) -> Path:
    device = device or pick_device()
    if device.type == "cpu":
        torch.set_num_threads(max(1, torch.get_num_threads()))
    torch.manual_seed(cfg.train.seed)
    model = AxiomLM(cfg.model).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        betas=(cfg.train.beta1, cfg.train.beta2),
        weight_decay=cfg.train.weight_decay,
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    batches = iter_batches(
        train_tokens, cfg.data.seq_len, cfg.train.batch_size, device
    )
    save_dir = Path(cfg.train.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    best_val = float("inf")
    best_path = save_dir / "best.pt"
    last_path = save_dir / "last.pt"

    n_params = model.n_params()
    print(f"device={device}  params={n_params:,}  ({model.n_params(non_embedding=True):,} non-embed)")
    print(
        f"tokens/step={cfg.train.batch_size * cfg.train.grad_accum * cfg.data.seq_len:,}  "
        f"steps={cfg.train.max_steps}"
    )

    model.train()
    t0 = time.time()
    pbar = tqdm(range(cfg.train.max_steps), desc="train", unit="step")
    for step in pbar:
        lr = cosine_lr(
            step,
            cfg.train.warmup_steps,
            cfg.train.max_steps,
            cfg.train.lr,
            cfg.train.min_lr,
        )
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(cfg.train.grad_accum):
            x, y = next(batches)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                _logits, loss, _ = model(x, targets=y)
                loss = loss / cfg.train.grad_accum
            scaler.scale(loss).backward()
            loss_accum += loss.item()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        scaler.step(opt)
        scaler.update()

        rec = {"step": step, "loss": loss_accum, "lr": lr}
        if step % cfg.train.log_every == 0 or step == cfg.train.max_steps - 1:
            dt = time.time() - t0
            tps = (
                cfg.train.batch_size
                * cfg.train.grad_accum
                * cfg.data.seq_len
                * max(1, cfg.train.log_every)
            ) / max(dt, 1e-6)
            rec["tok_per_s"] = tps
            t0 = time.time()
            pbar.set_postfix(loss=f"{loss_accum:.3f}", lr=f"{lr:.2e}", tok_s=f"{tps:.0f}")

        if step % cfg.train.eval_every == 0 or step == cfg.train.max_steps - 1:
            val_loss, val_ppl = estimate_loss(
                model,
                val_tokens,
                seq_len=cfg.data.seq_len,
                batch_size=cfg.train.batch_size,
                n_batches=cfg.train.eval_batches,
                device=device,
            )
            rec["val_loss"] = val_loss
            rec["val_ppl"] = val_ppl
            pbar.set_postfix(
                loss=f"{loss_accum:.3f}",
                val=f"{val_loss:.3f}",
                ppl=f"{val_ppl:.1f}",
            )
            save_checkpoint(
                last_path, model, cfg, step, val_loss, cfg.tokenizer.path
            )
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(
                    best_path, model, cfg, step, val_loss, cfg.tokenizer.path
                )
            model.train()

        history.append(rec)

    (save_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    tok_src = Path(cfg.tokenizer.path)
    if tok_src.exists():
        (save_dir / "tokenizer.json").write_bytes(tok_src.read_bytes())
    print(f"best val loss {best_val:.4f} -> {best_path}")
    return best_path
