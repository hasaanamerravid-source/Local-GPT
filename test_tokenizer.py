"""
Regression tests for the from-scratch BPE tokenizer and the resumable trainer's
data plumbing.

Run with:  python test_tokenizer.py
No test framework needed - it counts its own passes and failures.
"""

import os
import sys
import tempfile

from bpe import BPETokenizer

try:  # make Unicode sample output safe on a cp1252 Windows console
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PASS = 0
FAIL = 0


def check(label, got, expected):
    global PASS, FAIL
    if got == expected:
        PASS += 1
        print(f"  ok   {label}")
    else:
        FAIL += 1
        print(f"  FAIL {label}\n         got:      {got!r}\n         expected: {expected!r}")


def check_true(label, got):
    check(label, bool(got), True)


SAMPLE = (
    "Once upon a time there was a little dog who loved to run in the park "
    "every single day. The dog was happy and kind. One day the dog met a cat. "
    "They played together in the warm sunshine and became the best of friends. "
) * 60


def trained():
    return BPETokenizer().train(SAMPLE, vocab_size=500)


def test_roundtrip():
    print("roundtrip")
    tok = trained()
    for line in [
        "Once upon a time there was a little dog.",
        "the happy dog runs and plays",
        "Hello, world! 123 + 456 = 579?",
        "café ☕ naïve — ünïcödé 日本",
        "",
    ]:
        check(f"roundtrip {line[:24]!r}", tok.decode(tok.encode(line)), line)


def test_byte_level_never_unknown():
    print("byte level")
    tok = trained()
    weird = "".join(chr(0x2500 + i) for i in range(64))  # symbols unseen in training
    check("unseen unicode still round-trips", tok.decode(tok.encode(weird)), weird)


def test_special_tokens():
    print("special tokens")
    tok = trained()
    check("eos after merges", tok.eos_id, 256 + len(tok.merges))
    check("model vocab includes eos", tok.model_vocab_size, tok.eos_id + 1)
    # Decoding the eos id must not crash even though it has no bytes.
    check_true("decode eos id is safe", tok.decode([tok.eos_id]) == "")


def test_compression():
    print("compression")
    tok = trained()
    ids = tok.encode("Once upon a time there was a little dog" * 5)
    chars = len("Once upon a time there was a little dog" * 5)
    check_true(f"fewer tokens than chars ({len(ids)} < {chars})", len(ids) < chars)


def test_determinism_and_persistence():
    print("determinism + persistence")
    a = trained()
    b = trained()
    check("same text trains same merges", a.merges, b.merges)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "tok.json")
        a.save(path)
        loaded = BPETokenizer.load(path)
        probe = "the little dog ran to the park"
        check("reload keeps encoding", loaded.encode(probe), a.encode(probe))
        check("reload keeps merges", loaded.merges, a.merges)


def test_vocab_size_respected():
    print("vocab size")
    tok = BPETokenizer().train(SAMPLE, vocab_size=300)
    check("learned requested merges", len(tok.merges), 300 - 256)


if __name__ == "__main__":
    test_roundtrip()
    test_byte_level_never_unknown()
    test_special_tokens()
    test_compression()
    test_determinism_and_persistence()
    test_vocab_size_respected()
    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)
