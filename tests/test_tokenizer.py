"""BPE tokenizer tests."""

from axiom.tokenizer.bpe import BPETokenizer


def test_roundtrip_after_train() -> None:
    text = (
        "Once upon a time there was a little girl named Lily. "
        "She loved to play in the garden with her cat. "
        "The cat was orange and very fluffy. "
        "They ran and jumped until the sun went down."
    )
    tok = BPETokenizer()
    tok.train(text * 20, vocab_size=300, verbose=False)
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert min(ids) >= tok.byte_offset  # no specials unless requested
    assert max(ids) < tok.vocab_size


def test_bos_eos_and_skip_special() -> None:
    tok = BPETokenizer()
    tok.train("hello world hello", vocab_size=280, verbose=False)
    ids = tok.encode("hello", add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id
    assert tok.decode(ids, skip_special=True) == "hello"
    assert "<s>" in tok.decode(ids, skip_special=False)


def test_save_load(tmp_path) -> None:
    tok = BPETokenizer()
    tok.train("the quick brown fox jumps over the lazy dog " * 30, vocab_size=320, verbose=False)
    path = tmp_path / "tok.json"
    tok.save(path)
    tok2 = BPETokenizer.load(path)
    s = "the fox jumps"
    assert tok2.encode(s) == tok.encode(s)
    assert tok2.decode(tok2.encode(s)) == s
    assert tok2.vocab_size == tok.vocab_size


def test_unknown_bytes_never_crash() -> None:
    tok = BPETokenizer()
    tok.train("abc", vocab_size=259, verbose=False)
    ids = tok.encode("你好 🎉")
    assert tok.decode(ids) == "你好 🎉"
