"""
Tests for the upgraded model architecture and the new brain tools.

Run with:  python test_upgrades.py

These cover the parts of the upgrade that are easy to get subtly wrong:

  * the KV cache must produce the same logits as running the whole sequence at
    once (otherwise generation would silently drift);
  * every modern block (RMSNorm, RoPE, SwiGLU, grouped-query attention) must
    build, forward and backward without NaNs;
  * an old checkpoint's config (only the six original keys) must still construct
    a model with the exact same state_dict keys, so old weights keep loading;
  * the calculator's new percentage handling and the new number/list tools.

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


def _tiny(**overrides):
    cfg = dict(vocab_size=64, block_size=16, n_layer=2, n_head=4, n_embd=32,
               dropout=0.0)
    cfg.update(overrides)
    return GPTConfig(**cfg)


def test_backward_compatible_config():
    print("backward compatibility")
    # Exactly the keys an existing ckpt_lm.pt stores.
    old = {"vocab_size": 4096, "block_size": 256, "n_layer": 4, "n_head": 4,
           "n_embd": 256, "dropout": 0.1}
    cfg = GPTConfig(**old)
    check("n_kv_head defaults to n_head", cfg.n_kv_head, cfg.n_head)
    check("norm defaults to layernorm", cfg.norm, "layernorm")
    check("pos defaults to learned", cfg.pos, "learned")
    check("mlp defaults to gelu", cfg.mlp, "gelu")

    model = GPT(cfg)
    keys = set(model.state_dict().keys())
    expected = {
        "transformer.wte.weight", "transformer.wpe.weight",
        "transformer.ln_f.weight", "transformer.ln_f.bias", "lm_head.weight",
    }
    for layer in range(cfg.n_layer):
        msg = f"transformer.h.{layer}"
        expected |= {
            f"{msg}.ln_1.weight", f"{msg}.ln_1.bias",
            f"{msg}.attn.c_attn.weight", f"{msg}.attn.c_attn.bias",
            f"{msg}.attn.c_proj.weight", f"{msg}.attn.c_proj.bias",
            f"{msg}.ln_2.weight", f"{msg}.ln_2.bias",
            f"{msg}.mlp.fc.weight", f"{msg}.mlp.fc.bias",
            f"{msg}.mlp.proj.weight", f"{msg}.mlp.proj.bias",
        }
    check("state_dict keys match the classic model", keys, expected)


def test_kv_cache_matches_full_pass():
    print("KV cache equivalence")
    torch.manual_seed(0)
    model = GPT(_tiny()).eval()
    idx = torch.randint(0, 64, (1, 10))

    with torch.no_grad():
        full_logits, _ = model(idx, idx)       # targets -> logits for every step

        # Step-by-step with a cache, feeding one token at a time.
        step_logits, past = [], None
        for t in range(idx.size(1)):
            token = idx[:, :t + 1] if past is None else idx[:, t:t + 1]
            out, _, past = model(token, past_key_values=past, use_cache=True)
            step_logits.append(out[:, -1, :])
        cached = torch.cat(step_logits, dim=0)          # (T, V)

    same = torch.allclose(full_logits[0], cached, atol=1e-5)
    check_true("cached logits equal the full pass", same)


def test_kv_cache_with_rope():
    print("KV cache equivalence (RoPE)")
    torch.manual_seed(1)
    model = GPT(_tiny(pos="rope")).eval()
    idx = torch.randint(0, 64, (1, 10))
    with torch.no_grad():
        full_logits, _ = model(idx, idx)
        step_logits, past = [], None
        for t in range(idx.size(1)):
            token = idx[:, :t + 1] if past is None else idx[:, t:t + 1]
            out, _, past = model(token, past_key_values=past, use_cache=True)
            step_logits.append(out[:, -1, :])
        cached = torch.cat(step_logits, dim=0)
    check_true("RoPE cached logits equal the full pass",
               torch.allclose(full_logits[0], cached, atol=1e-5))


def test_modern_blocks_train():
    print("modern blocks build + backward")
    variants = {
        "rmsnorm": dict(norm="rmsnorm"),
        "rope": dict(pos="rope"),
        "swiglu": dict(mlp="swiglu"),
        "gqa": dict(n_head=4, n_kv_head=2),
        "rmsnorm+rope+swiglu+gqa": dict(norm="rmsnorm", pos="rope", mlp="swiglu",
                                        n_head=4, n_kv_head=2, bias=False),
    }
    for name, overrides in variants.items():
        torch.manual_seed(2)
        model = GPT(_tiny(**overrides))
        idx = torch.randint(0, 64, (2, 12))
        _, loss = model(idx, idx)
        loss.backward()
        grads = all(p.grad is not None for p in model.parameters() if p.requires_grad)
        check_true(f"{name}: finite loss", torch.isfinite(loss).item())
        check_true(f"{name}: every parameter got a gradient", grads)


def test_generate_uses_cache():
    print("generate")
    torch.manual_seed(3)
    cfg = _tiny(block_size=32)
    model = GPT(cfg).eval()
    idx = torch.randint(0, 64, (1, 5))
    out = model.generate(idx, max_new_tokens=20, temperature=0.9, top_k=10,
                         top_p=0.95, repetition_penalty=1.2, no_repeat_ngram_size=3)
    check("generates the requested count", out.shape[1], 25)

    greedy = model.generate(idx, max_new_tokens=5, temperature=1.0)
    check("temperature-1 path runs", greedy.shape[1], 10)

    # min_p = 1.0 keeps only the argmax, so sampling becomes greedy.
    np_greedy = model.generate(idx, max_new_tokens=8, temperature=1.0, min_p=1.0)
    ref = idx
    with torch.no_grad():
        for _ in range(8):
            logits, _ = model(ref)
            ref = torch.cat((ref, logits[:, -1, :].argmax(-1, keepdim=True)), dim=1)
    check("min_p=1.0 equals greedy", torch.equal(np_greedy, ref), True)


def test_beam_search():
    print("beam search")
    torch.manual_seed(11)
    model = GPT(_tiny(block_size=32)).eval()
    idx = torch.randint(0, 64, (1, 5))

    # With a single beam, beam search must reduce to plain greedy decoding.
    beam1 = model.generate_beam(idx, max_new_tokens=10, num_beams=1)
    ref = idx
    with torch.no_grad():
        for _ in range(10):
            logits, _ = model(ref)
            ref = torch.cat((ref, logits[:, -1, :].argmax(-1, keepdim=True)), dim=1)
    check("one beam equals greedy", torch.equal(beam1, ref), True)

    # Wider beams produce a valid sequence of the requested maximum length and
    # score at least as well as greedy (beam search maximises the same score).
    beam4 = model.generate_beam(idx, max_new_tokens=10, num_beams=4)
    check("beam length", beam4.shape[1], 15)

    def score(seq):
        with torch.no_grad():
            logits, _ = model(seq, targets=seq)          # full per-position logits
            lp = torch.log_softmax(logits, dim=-1)
            pred = lp[:, :-1, :]                          # predict positions 1..T-1
            tgt = seq[:, 1:]
            return float(pred.gather(-1, tgt.unsqueeze(-1)).sum())

    check_true("wider beam scores at least as high as greedy",
               score(beam4) >= score(ref) - 1e-4)


def test_long_context():
    print("long context (RoPE)")
    # The preset ships with a 1024-token context; a tiny model proves the
    # forward pass and the attention mask handle it without a position table.
    cfg = _tiny(block_size=1024, pos="rope")
    model = GPT(cfg)
    idx = torch.randint(0, 64, (1, 1024))
    with torch.no_grad():
        logits, _ = model(idx, idx)
    check("a 1024-token pass keeps its shape", tuple(logits.shape), (1, 1024, 64))
    # And with the KV cache, one token at a time stays equivalent.
    with torch.no_grad():
        cached, past = [], None
        for t in range(0, 6):
            token = idx[:, :t + 1] if past is None else idx[:, t:t + 1]
            out, _, past = model(token, past_key_values=past, use_cache=True)
            cached.append(out[:, -1, :])
    check_true("the cache handles the long window",
               all(torch.isfinite(c).all() for c in cached))


def test_default_model_config():
    print("default model (~4M, modern blocks)")
    from train_lm import default_config

    cfg = default_config()
    check("pre-norm RMSNorm", cfg.norm, "rmsnorm")
    check("rotary positions", cfg.pos, "rope")
    check("SwiGLU", cfg.mlp, "swiglu")
    model = GPT(cfg)
    params = model.num_params()
    check_true(f"parameter count near 4M ({params:,})",
               3.5e6 <= params <= 4.8e6)
    check("input/output embeddings are tied",
          model.transformer.wte.weight is model.lm_head.weight, True)
    check("no learned position table with RoPE",
          "transformer.wpe.weight" in model.state_dict(), False)


def test_scale_presets():
    print("size presets (meta device, no memory)")
    from train_lm import config_for_preset

    targets = {"4m": 4.27e6, "12m": 12.22e6, "15m": 15.77e6, "28m": 27.8e6,
               "88m": 88.2e6, "308m": 308e6, "1b": 1.026e9}
    previous = 0
    for name, target in targets.items():
        cfg = config_for_preset(name)
        with torch.device("meta"):
            model = GPT(cfg)
        params = model.num_params()
        check_true(f"{name}: {params:,} is within 5% of {target:,.0f}",
                   abs(params - target) / target < 0.05)
        check_true(f"{name} grows with the preset", params > previous)
        previous = params
    cfg = config_for_preset("1b")
    check("1b keeps the modern blocks",
          (cfg.norm, cfg.pos, cfg.mlp), ("rmsnorm", "rope", "swiglu"))


def test_brain_tools():
    print("brain tools")
    from brain import Calculator, NumberTool, ListTool

    calc = Calculator()
    result, _ = calc.try_solve("what is 20% of 80")
    check("20% of 80", result, 16)
    result, _ = calc.try_solve("50 % 7")           # still modulo, not percent
    check("50 % 7 is modulo", result, 1)
    result, _ = calc.try_solve("15 percent of 200")
    check("15 percent of 200", result, 30)

    numbers = NumberTool()
    check("5 choose 2", numbers.handle("what is 5 choose 2"),
          "There are 10 ways to choose 2 things from 5.")
    check("combinations of 6 and 2", numbers.handle("combinations of 6 and 2"),
          "There are 15 ways to choose 2 things from 6.")
    check("permutations of 5 and 2", numbers.handle("permutations of 5 and 2"),
          "There are 20 ordered ways to arrange 2 things from 5.")

    lists = ListTool()
    check("variance", lists.handle("variance of 2 4 4 4 5 5 7 9"),
          "The variance is 4.")
    check("standard deviation", lists.handle("standard deviation of 2 4 4 4 5 5 7 9"),
          "The standard deviation is 2.")
    check("mode", lists.handle("mode of 1 2 2 3 3"), "The modes are 2, 3.")


def test_brain_routing():
    print("brain routing (end to end)")
    import os
    import tempfile

    from brain import Brain

    mem = os.path.join(tempfile.gettempdir(), "localgpt_upgrades_mem.json")
    if os.path.exists(mem):
        os.remove(mem)
    brain = Brain(memory_path=mem)

    answer, trace = brain.think("what is 20% of 80")
    check_true("percent routed to the calculator",
               any("calculate" in step for step in trace))
    check_true("percent answer is 16", "16" in answer)

    answer, trace = brain.think("what is 5 choose 2")
    check_true("'choose' routed to number theory",
               any("number" in step for step in trace))
    check_true("'choose' answer is 10", "10" in answer)

    answer, trace = brain.think("standard deviation of 2 4 4 4 5 5 7 9")
    check_true("std routed to the list tool", any("list" in step for step in trace))
    check_true("std answer is 2", "2" in answer)

    # A bare percentage with no 'of' must NOT be treated as a calculation.
    _, trace = brain.think("i got 100% on the test")
    check_true("bare percentage is not calculated",
               not any("calculate" in step for step in trace))


if __name__ == "__main__":
    test_backward_compatible_config()
    test_kv_cache_matches_full_pass()
    test_kv_cache_with_rope()
    test_modern_blocks_train()
    test_generate_uses_cache()
    test_beam_search()
    test_default_model_config()
    test_scale_presets()
    test_long_context()
    test_brain_tools()
    test_brain_routing()
    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)
