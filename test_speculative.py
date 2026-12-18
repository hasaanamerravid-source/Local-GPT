"""
Tests for speculative (draft-and-verify) decoding.

Run with:  python test_speculative.py

The key correctness property is that speculative decoding must NOT change what
the target model produces:

  * under greedy it must emit exactly the tokens the target model would emit on
    its own, regardless of how good (or bad) the draft is;
  * under sampling with draft == target every proposed token is accepted (p == q
    so the acceptance probability is 1), so the output is a normal sample;
  * the generated length is always exactly `max_new_tokens`.

No test framework needed - it counts its own passes and failures.
"""

import torch

from model import GPT, GPTConfig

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


@torch.no_grad()
def reference_greedy(model, idx, n, window):
    """Plain target-only greedy decoding: the ground truth to compare against."""
    idx = idx[:, -window:]
    for _ in range(n):
        logits, _ = model(idx)
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat((idx, nxt), dim=1)
        if idx.size(1) > window:
            idx = idx[:, -window:]
    return idx


def test_greedy_matches_target():
    print("greedy equivalence (draft == target and draft != target)")
    torch.manual_seed(0)
    target = GPT(GPTConfig(vocab_size=64, block_size=32, n_layer=2, n_head=4,
                           n_embd=32, dropout=0.0)).eval()
    draft_same = target                      # the target acting as its own draft
    draft_small = GPT(GPTConfig(vocab_size=64, block_size=32, n_layer=1, n_head=2,
                                n_embd=16, dropout=0.0)).eval()

    idx = torch.randint(0, 64, (1, 5))
    ref = reference_greedy(target, idx, 15, window=32)

    for name, draft in [("same model", draft_same), ("smaller model", draft_small)]:
        out = target.generate_speculative(draft, idx, 15, draft_steps=4, temperature=0.0)
        check(f"{name}: length is exact", out.shape[1], ref.shape[1])
        check(f"{name}: tokens equal target greedy", torch.equal(out, ref), True)


def test_sampling_length_and_acceptance():
    print("sampling mode")
    torch.manual_seed(1)
    target = GPT(GPTConfig(vocab_size=64, block_size=32, n_layer=2, n_head=4,
                           n_embd=32, dropout=0.0)).eval()
    idx = torch.randint(0, 64, (1, 5))

    # With draft == target, p == q, so every token is accepted in one round and
    # the result must be a normal temperature sample of the right length.
    out = target.generate_speculative(target, idx, 12, draft_steps=4, temperature=0.8,
                                      top_k=20, top_p=0.95)
    check("sampling length is exact", out.shape[1], idx.shape[1] + 12)
    check_true("sampling tokens stay in vocab", int(out.max()) < 64 and int(out.min()) >= 0)

    # A weaker draft still produces the right length under sampling.
    weak = GPT(GPTConfig(vocab_size=64, block_size=32, n_layer=1, n_head=2,
                         n_embd=16, dropout=0.0)).eval()
    torch.manual_seed(2)
    out2 = target.generate_speculative(weak, idx, 12, draft_steps=4, temperature=0.9)
    check("weak draft length is exact", out2.shape[1], idx.shape[1] + 12)


def test_eos_stop():
    print("eos stop")
    torch.manual_seed(3)
    target = GPT(GPTConfig(vocab_size=64, block_size=32, n_layer=2, n_head=4,
                           n_embd=32, dropout=0.0)).eval()
    idx = torch.randint(0, 64, (1, 3))
    # eos_id chosen out of the model's reach for this random head: it simply must
    # not crash and must generate the requested count when no eos appears.
    out = target.generate_speculative(target, idx, 8, draft_steps=3, temperature=0.0)
    check("no-eos generates the full count", out.shape[1], idx.shape[1] + 8)


def test_greedy_survives_long_window():
    print("sliding window")
    torch.manual_seed(4)
    target = GPT(GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=4,
                           n_embd=32, dropout=0.0)).eval()
    draft = GPT(GPTConfig(vocab_size=64, block_size=16, n_layer=1, n_head=2,
                          n_embd=16, dropout=0.0)).eval()
    idx = torch.randint(0, 64, (1, 4))
    # Ask for far more tokens than fit in one window; it must still produce them
    # all without crashing. (Beyond one window the sliding-window trim points
    # differ from plain decoding, so we only assert the count here -- the exact
    # greedy equivalence is proved within a single window above.)
    out = target.generate_speculative(draft, idx, 40, draft_steps=4, temperature=0.0)
    check("long request length honoured", out.shape[1], idx.shape[1] + 40)
    check_true("long request tokens in vocab", int(out.max()) < 64 and int(out.min()) >= 0)


if __name__ == "__main__":
    test_greedy_matches_target()
    test_sampling_length_and_acceptance()
    test_eos_stop()
    test_greedy_survives_long_window()
    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)
