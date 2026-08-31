"""Packed-token datasets and a random-crop batch iterator."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from axiom.tokenizer.bpe import BPETokenizer


def encode_file(
    tokenizer: BPETokenizer,
    path: Path,
    out_path: Path,
    add_eos: bool = True,
) -> np.ndarray:
    """Encode a text file to a 1-D uint16/uint32 memmap-friendly array."""
    text = path.read_text(encoding="utf-8", errors="replace")
    # TinyStories is one story per blank-line-separated block. Encode as a
    # stream, inserting eos between stories so the model learns document ends.
    stories = [s.strip() for s in text.split("\n\n") if s.strip()]
    ids: list[int] = []
    from tqdm import tqdm

    for story in tqdm(stories, desc=f"encode {path.name}", unit="story"):
        ids.extend(tokenizer.encode(story, add_bos=False, add_eos=add_eos))
    dtype = np.uint16 if tokenizer.vocab_size < 65535 else np.uint32
    arr = np.array(ids, dtype=dtype)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, arr)
    return arr


def load_tokens(path: Path) -> torch.Tensor:
    arr = np.load(path)
    return torch.from_numpy(arr.astype(np.int64))


def iter_batches(
    tokens: torch.Tensor,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Infinite iterator of random (x, y) crops. ``y`` is ``x`` shifted by 1."""
    n = tokens.size(0) - seq_len - 1
    if n <= 0:
        raise ValueError("token stream shorter than seq_len + 1")
    span = torch.arange(seq_len + 1)
    while True:
        ix = torch.randint(0, n, (batch_size,))
        chunk = tokens[ix.unsqueeze(1) + span]
        yield chunk[:, :-1].to(device, non_blocking=True), chunk[:, 1:].to(
            device, non_blocking=True
        )
