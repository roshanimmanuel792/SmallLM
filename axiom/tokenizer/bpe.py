"""Byte-level BPE with GPT-2-style regex pretokenization.

The algorithm:

1. Split raw text into "words" with a Unicode-aware regex (GPT-2 pattern).
2. Represent each word as a sequence of UTF-8 bytes (256 base tokens).
3. Repeatedly merge the most frequent adjacent pair until we hit `vocab_size`.
4. Encode by applying the learned merges in rank order; decode by concatenating
   bytes and UTF-8-decoding.

Special tokens live at the front of the vocabulary and are never produced by
BPE merges. They can be inserted around sequences at train/generate time.

References:
- Sennrich et al., 2016. Neural Machine Translation of Rare Words with Subword Units.
- Radford et al., 2019. Language Models are Unsupervised Multitask Learners (GPT-2).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import regex as re

# GPT-2 pretokenizer. ``regex`` (not stdlib ``re``) is required for \\p{L}/\\p{N}.
GPT2_SPLIT_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d|"
    r" ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)

SPECIAL_TOKENS = ("<s>", "</s>", "<pad>")


def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of ``pair`` in ``ids`` with ``new_id``."""
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _count_pairs(seqs: list[list[int]], freqs: list[int]) -> Counter[tuple[int, int]]:
    pairs: Counter[tuple[int, int]] = Counter()
    for seq, f in zip(seqs, freqs):
        for i in range(len(seq) - 1):
            pairs[(seq[i], seq[i + 1])] += f
    return pairs


class BPETokenizer:
    """Byte-level BPE. Vocab layout: specials | 256 bytes | merges."""

    def __init__(
        self,
        pattern: str = GPT2_SPLIT_PATTERN,
        special_tokens: tuple[str, ...] = SPECIAL_TOKENS,
    ) -> None:
        self.pattern = pattern
        self._split = re.compile(pattern)
        self.special_tokens = list(special_tokens)
        self.merges: list[tuple[int, int]] = []
        self.ranks: dict[tuple[int, int], int] = {}
        self.id_to_token: dict[int, bytes] = {}
        self.token_to_id: dict[bytes, int] = {}
        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        self._build_base_vocab()

    def _build_base_vocab(self) -> None:
        self.id_to_token = {}
        self.token_to_id = {}
        self.special_to_id = {}
        self.id_to_special = {}
        idx = 0
        for tok in self.special_tokens:
            self.special_to_id[tok] = idx
            self.id_to_special[idx] = tok
            idx += 1
        self.byte_offset = idx
        for b in range(256):
            raw = bytes([b])
            self.id_to_token[idx] = raw
            self.token_to_id[raw] = idx
            idx += 1
        self.next_id = idx

    @property
    def vocab_size(self) -> int:
        return self.byte_offset + 256 + len(self.merges)

    @property
    def bos_id(self) -> int:
        return self.special_to_id["<s>"]

    @property
    def eos_id(self) -> int:
        return self.special_to_id["</s>"]

    @property
    def pad_id(self) -> int:
        return self.special_to_id["<pad>"]

    def train(self, text: str, vocab_size: int, verbose: bool = True) -> None:
        """Learn merges from ``text`` until the vocabulary has ``vocab_size`` ids."""
        if vocab_size < self.byte_offset + 256:
            raise ValueError(
                f"vocab_size must be >= {self.byte_offset + 256} "
                "(specials + 256 bytes)"
            )
        self.merges = []
        self.ranks = {}
        self._build_base_vocab()

        pieces = self._split.findall(text)
        counts = Counter(pieces)
        # Unique pieces as sequences of byte-token ids, plus their frequencies.
        seqs: list[list[int]] = []
        freqs: list[int] = []
        for piece, f in counts.items():
            seqs.append([self.byte_offset + b for b in piece.encode("utf-8")])
            freqs.append(f)

        n_merges = vocab_size - (self.byte_offset + 256)
        from tqdm import tqdm

        iterator = range(n_merges)
        if verbose:
            iterator = tqdm(iterator, desc="BPE merges", unit="merge")

        for _ in iterator:
            pair_counts = _count_pairs(seqs, freqs)
            if not pair_counts:
                break
            best, _ = pair_counts.most_common(1)[0]
            new_id = self.next_id
            self.next_id += 1
            self.merges.append(best)
            self.ranks[best] = len(self.merges) - 1
            a_bytes = self.id_to_token[best[0]]
            b_bytes = self.id_to_token[best[1]]
            merged = a_bytes + b_bytes
            self.id_to_token[new_id] = merged
            self.token_to_id[merged] = new_id
            seqs = [_merge_pair(s, best, new_id) if len(s) >= 2 else s for s in seqs]

        if verbose:
            print(f"BPE vocab size: {self.vocab_size} ({len(self.merges)} merges)")

    def _encode_piece(self, piece: str) -> list[int]:
        ids = [self.byte_offset + b for b in piece.encode("utf-8")]
        if not self.ranks:
            return ids
        while len(ids) >= 2:
            pairs = [(ids[i], ids[i + 1]) for i in range(len(ids) - 1)]
            best = min(pairs, key=lambda p: self.ranks.get(p, 10**12))
            if best not in self.ranks:
                break
            new_id = self.byte_offset + 256 + self.ranks[best]
            ids = _merge_pair(ids, best, new_id)
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for piece in self._split.findall(text):
            ids.extend(self._encode_piece(piece))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_batch(
        self, texts: Iterable[str], add_bos: bool = False, add_eos: bool = False
    ) -> list[list[int]]:
        return [self.encode(t, add_bos=add_bos, add_eos=add_eos) for t in texts]

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        chunks: list[bytes] = []
        for i in ids:
            i = int(i)
            if i in self.id_to_special:
                if not skip_special:
                    chunks.append(self.id_to_special[i].encode("utf-8"))
                continue
            chunks.append(self.id_to_token.get(i, b""))
        return b"".join(chunks).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pattern": self.pattern,
            "special_tokens": self.special_tokens,
            "merges": [list(p) for p in self.merges],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        tok = cls(
            pattern=payload["pattern"],
            special_tokens=tuple(payload["special_tokens"]),
        )
        tok.merges = [tuple(p) for p in payload["merges"]]
        tok.ranks = {pair: i for i, p in enumerate(tok.merges) for pair in [tuple(p)]}
        # Rebuild id -> bytes by applying merges in order.
        tok.next_id = tok.byte_offset + 256
        for pair in tok.merges:
            a, b = pair
            merged = tok.id_to_token[a] + tok.id_to_token[b]
            tok.id_to_token[tok.next_id] = merged
            tok.token_to_id[merged] = tok.next_id
            tok.next_id += 1
        return tok
