"""Axiom CLI: tokenize, train, eval, generate."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import typer

from axiom.config import AxiomConfig, ModelConfig
from axiom.data.download import ensure_tinystories
from axiom.eval.perplexity import estimate_loss
from axiom.infer.generate import generate
from axiom.model.transformer import AxiomLM
from axiom.tokenizer.bpe import BPETokenizer
from axiom.train.data import encode_file, load_tokens
from axiom.train.loop import pick_device, train_model

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Axiom — a from-scratch Small Language Model.",
)


def _load_cfg(config: Path) -> AxiomConfig:
    return AxiomConfig.from_yaml(config)


def run_tokenize(cfg: AxiomConfig) -> BPETokenizer:
    train_txt, valid_txt = ensure_tinystories(cfg.data.data_dir, cfg.data.train_bytes)
    text = train_txt.read_text(encoding="utf-8", errors="replace")[: cfg.tokenizer.train_chars]
    tok = BPETokenizer()
    tok.train(text, vocab_size=cfg.tokenizer.vocab_size, verbose=True)
    tok_path = Path(cfg.tokenizer.path)
    tok.save(tok_path)
    print(f"wrote {tok_path}  vocab={tok.vocab_size}")
    data_dir = Path(cfg.data.data_dir)
    encode_file(tok, train_txt, data_dir / "train.npy")
    encode_file(tok, valid_txt, data_dir / "valid.npy")
    n_train = load_tokens(data_dir / "train.npy").numel()
    n_val = load_tokens(data_dir / "valid.npy").numel()
    print(f"train tokens: {n_train:,}  val tokens: {n_val:,}")
    return tok


@app.command()
def download(
    config: Path = typer.Option(..., "--config", "-c", help="YAML config path"),
) -> None:
    """Download TinyStories (honours ``data.train_bytes``)."""
    cfg = _load_cfg(config)
    train, valid = ensure_tinystories(cfg.data.data_dir, cfg.data.train_bytes)
    typer.echo(f"train: {train} ({train.stat().st_size:,} bytes)")
    typer.echo(f"valid: {valid} ({valid.stat().st_size:,} bytes)")


@app.command()
def tokenize(
    config: Path = typer.Option(..., "--config", "-c", help="YAML config path"),
) -> None:
    """Train a BPE tokenizer and encode train/val into numpy arrays."""
    run_tokenize(_load_cfg(config))


@app.command()
def train(
    config: Path = typer.Option(..., "--config", "-c", help="YAML config path"),
) -> None:
    """Train Axiom from a config. Tokenize first if arrays are missing."""
    cfg = _load_cfg(config)
    data_dir = Path(cfg.data.data_dir)
    if not (data_dir / "train.npy").exists() or not Path(cfg.tokenizer.path).exists():
        typer.echo("tokenizer / token arrays missing — running tokenize first")
        run_tokenize(cfg)
    train_tokens = load_tokens(data_dir / "train.npy")
    val_tokens = load_tokens(data_dir / "valid.npy")
    tok = BPETokenizer.load(cfg.tokenizer.path)
    if cfg.model.vocab_size != tok.vocab_size:
        typer.echo(
            f"note: config vocab_size={cfg.model.vocab_size} "
            f"tokenizer vocab_size={tok.vocab_size} — using tokenizer"
        )
        cfg.model.vocab_size = tok.vocab_size
    path = train_model(cfg, train_tokens, val_tokens)
    typer.echo(f"checkpoint: {path}")


@app.command("eval")
def eval_cmd(
    config: Path = typer.Option(..., "--config", "-c"),
    ckpt: Path = typer.Option(..., "--ckpt", help="checkpoint .pt"),
) -> None:
    """Held-out NLL and perplexity."""
    cfg = _load_cfg(config)
    device = pick_device()
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    model_cfg = ModelConfig(**blob["config"]["model"])
    model = AxiomLM(model_cfg).to(device)
    model.load_state_dict(blob["model"])
    val_tokens = load_tokens(Path(cfg.data.data_dir) / "valid.npy")
    nll, ppl = estimate_loss(
        model,
        val_tokens,
        seq_len=cfg.data.seq_len,
        batch_size=cfg.train.batch_size,
        n_batches=max(cfg.train.eval_batches, 50),
        device=device,
    )
    typer.echo(f"val nll={nll:.4f}  perplexity={ppl:.2f}  (step {blob.get('step')})")


@app.command("generate")
def generate_cmd(
    ckpt: Path = typer.Option(..., "--ckpt"),
    prompt: str = typer.Option("Once upon a time", "--prompt", "-p"),
    max_new_tokens: int = typer.Option(120, "--max-new-tokens"),
    temperature: float = typer.Option(0.8, "--temperature"),
    top_k: int = typer.Option(40, "--top-k"),
    top_p: float = typer.Option(0.9, "--top-p"),
    tokenizer: Optional[Path] = typer.Option(None, "--tokenizer"),
) -> None:
    """Sample a continuation from a checkpoint."""
    device = pick_device()
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    model_cfg = ModelConfig(**blob["config"]["model"])
    model = AxiomLM(model_cfg).to(device)
    model.load_state_dict(blob["model"])
    candidates = []
    if tokenizer is not None:
        candidates.append(Path(tokenizer))
    if blob.get("tokenizer_path"):
        candidates.append(Path(blob["tokenizer_path"]))
    candidates.append(ckpt.parent / "tokenizer.json")
    candidates.append(Path("data/tinystories/tokenizer.json"))
    tok_path = next((p for p in candidates if p.exists()), None)
    if tok_path is None:
        raise typer.BadParameter("tokenizer file not found; pass --tokenizer")
    tok = BPETokenizer.load(tok_path)
    ids = tok.encode(prompt, add_bos=True)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = generate(
        model,
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k if top_k > 0 else None,
        top_p=top_p,
        eos_id=tok.eos_id,
    )
    text = tok.decode(out[0].tolist())
    text = text.split("<|endoftext|>")[0].strip()
    typer.echo(text)


def main() -> None:
    app()


if __name__ == "__main__":
    app()
