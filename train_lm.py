"""
train_lm.py - train the token-level GPT on the prepared data, resumably.

Designed for short, interrupted training windows. Every checkpoint stores the
weights, the optimizer state, the learning-rate schedule position, the number of
tokens seen and the random state, so you can stop at any time (time limit or
Ctrl-C) and continue later exactly where you left off.

Typical one-window run:

    python train_lm.py --minutes 45

Later windows just repeat the same command - it resumes automatically.

Training efficiency (all opt-in, all off by default except where noted):

  * mixed precision -- bfloat16/float16 autocast roughly halves the step time on
    a GPU that supports it and shrinks activation memory. `--precision auto`
    picks bfloat16 when the hardware supports it, else float16, else float32.
  * gradient checkpointing -- recompute activations in the backward pass to fit a
    larger model or batch in the same VRAM (`--grad-checkpoint`).
  * torch.compile -- compile the model for a further speed-up on PyTorch 2.x
    (`--compile`; the first few steps are slow while it traces).
  * decay/no-decay parameter groups -- weight decay is applied to the weight
    matrices only, never to biases or norm parameters, which is the standard
    recipe and trains a little better.
"""

import argparse
import contextlib
import hashlib
import json
import math
import os
import time

import numpy as np
import torch

from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def load_tokens(path):
    return np.memmap(path, dtype=np.uint16, mode="r")


def tokenizer_hash(path):
    """A content hash of tokenizer.json, so a resumed run can prove the id->bytes
    mapping it is about to use is the same one the weights were trained with."""
    with open(path, "rb") as handle:
        return hashlib.sha1(handle.read()).hexdigest()


def default_config():
    # A ~4M parameter model using the modern blocks: pre-norm RMSNorm, rotary
    # position embeddings (no position table), SwiGLU, grouped-query-capable
    # attention and tied input/output embeddings. Small enough to show real
    # progress inside a single <1h window on this hardware. Change the sizes
    # here if you accept longer runs; an existing checkpoint always resumes
    # with the architecture saved inside it.
    return GPTConfig(
        vocab_size=4096,
        block_size=256,
        n_layer=4,
        n_head=8,
        n_embd=256,
        dropout=0.1,
        norm="rmsnorm",
        pos="rope",
        mlp="swiglu",
    )


def get_batch(data, batch_size, block_size, device, pin=False):
    # One vectorised gather instead of a Python loop per sample: build a
    # (batch, block+1) index grid and slice the memmap in a single C-level op.
    # A tiny corpus (shorter than block+1) must not reach randint with a
    # non-positive bound.
    high = max(1, len(data) - block_size - 1)
    ix = torch.randint(high, (batch_size,))
    offsets = ix.numpy()[:, None] + np.arange(block_size + 1)[None, :]
    block = data[offsets]
    x = torch.from_numpy(block[:, :-1].astype(np.int64))
    y = torch.from_numpy(block[:, 1:].astype(np.int64))
    if pin and torch.cuda.is_available():
        # Page-locked host memory lets the copy to the GPU overlap with compute.
        x = x.pin_memory()
        y = y.pin_memory()
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def estimate_loss(model, splits, batch_size, block_size, device, eval_iters,
                  autocast=None, pin=False):
    autocast = autocast or contextlib.nullcontext
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device, pin)
            with autocast():
                _, loss = model(x, y)
            losses[i] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def lr_at(step, warmup, max_steps, lr, min_lr):
    if step < warmup:
        return lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup) / max(warmup + 1, max_steps - warmup)
    coeff = 0.5 * (1 + math.cos(math.pi * ratio))
    return min_lr + coeff * (lr - min_lr)


def resolve_precision(requested, device):
    """Turn 'auto' into the best dtype this device supports."""
    if requested != "auto":
        return requested
    if device == "cuda":
        if torch.cuda.is_bf16_supported():
            return "bf16"
        return "fp16"
    return "fp32"          # CPU autocast is not a reliable speed-up; stay exact


def make_autocast(precision, device):
    if precision == "bf16":
        return lambda: torch.autocast(device_type=device, dtype=torch.bfloat16)
    if precision == "fp16":
        return lambda: torch.autocast(device_type=device, dtype=torch.float16)
    return contextlib.nullcontext


def build_optimizer(model, lr, weight_decay):
    """AdamW with weight decay on matrices only (not biases or norm weights)."""
    decay, no_decay = [], []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (decay if param.dim() >= 2 else no_decay).append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def main():
    parser = argparse.ArgumentParser(description="Resumable, time-boxed LM training.")
    parser.add_argument("--data-dir", default=DATA)
    parser.add_argument("--out", default=os.path.join(HERE, "ckpt_lm.pt"))
    parser.add_argument("--minutes", type=float, default=45,
                        help="stop and checkpoint after this many minutes; 0 = no time limit")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                        help="resume from --out if it exists (default on; --no-resume disables)")
    parser.add_argument("--restart", action="store_true", help="ignore any existing checkpoint")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=0, help="0 = use saved/default config")
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=0,
                        help="LR schedule horizon (not a hard stop); 0 = size it from --epochs")
    parser.add_argument("--epochs", type=float, default=3.0,
                        help="how many passes over the corpus the LR schedule should span "
                             "(used when --max-steps is 0)")
    parser.add_argument("--total-steps", type=int, default=0,
                        help="explicit schedule horizon in steps (overrides --epochs)")
    parser.add_argument("--continue-past-schedule", action="store_true",
                        help="keep going after the LR schedule finishes (default: stop and "
                             "save when the schedule is complete)")
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-iters", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--n-embd", type=int, default=256)
    parser.add_argument("--rmsnorm", action="store_true",
                        help="use RMSNorm instead of LayerNorm (new models only)")
    parser.add_argument("--rope", action="store_true",
                        help="use rotary position embeddings instead of learned ones")
    parser.add_argument("--swiglu", action="store_true",
                        help="use a SwiGLU feed-forward network instead of GELU")
    parser.add_argument("--n-kv-head", type=int, default=0,
                        help="key/value heads for grouped-query attention; 0 = n-head")
    parser.add_argument("--precision", default="auto",
                        choices=["auto", "fp32", "bf16", "fp16"],
                        help="autocast dtype for the forward/backward pass")
    parser.add_argument("--grad-checkpoint", action="store_true",
                        help="recompute activations in the backward pass (less VRAM)")
    parser.add_argument("--compile", action="store_true",
                        help="torch.compile the model (needs PyTorch 2.x)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    precision = resolve_precision(args.precision, device)
    autocast = make_autocast(precision, device)
    # GradScaler is a no-op unless we are in float16, where it prevents the small
    # gradients that occur with a tiny model underflowing to zero.
    scaler = torch.cuda.amp.GradScaler(enabled=(precision == "fp16" and device == "cuda"))
    pin = device.startswith("cuda")

    train_data = load_tokens(os.path.join(args.data_dir, "train.bin"))
    val_data = load_tokens(os.path.join(args.data_dir, "val.bin"))
    splits = {"train": train_data, "val": val_data}

    tokenizer_path = os.path.join(args.data_dir, "tokenizer.json")
    if not os.path.exists(tokenizer_path):
        raise SystemExit(f"No tokenizer at {tokenizer_path} - run prepare_data.py first.")
    with open(tokenizer_path) as handle:
        merges = len(json.load(handle)["merges"])
    current_vocab = 256 + merges + 1
    tok_sha = tokenizer_hash(tokenizer_path)

    ckpt = None
    if args.resume and not args.restart and os.path.exists(args.out):
        print(f"resuming from {args.out}")
        ckpt = torch.load(args.out, map_location="cpu", weights_only=False)

    if ckpt is not None:
        config = GPTConfig(**ckpt["config"])
        if config.vocab_size != current_vocab:
            raise SystemExit(
                f"Checkpoint vocab {config.vocab_size} != tokenizer vocab {current_vocab}. "
                "The tokenizer changed; re-run with --restart to train a matching model."
            )
        saved_sha = ckpt.get("tokenizer_sha")
        if saved_sha and saved_sha != tok_sha:
            raise SystemExit(
                "The tokenizer content changed since this checkpoint was trained "
                f"({saved_sha[:8]} -> {tok_sha[:8]}); the id->bytes mapping would no "
                "longer match the weights. Re-run with --restart to start fresh."
            )
        if not saved_sha:
            print("(note: checkpoint predates the tokenizer-hash guard; assuming it matches)")
    else:
        config = default_config()
        config.n_layer = args.n_layer
        config.n_head = args.n_head
        config.n_embd = args.n_embd
        # Modern architecture choices are opt-in and only take effect on a fresh
        # model: a resumed run is defined by the config saved in its checkpoint.
        if args.rmsnorm:
            config.norm = "rmsnorm"
        if args.rope:
            config.pos = "rope"
        if args.swiglu:
            config.mlp = "swiglu"
        if args.n_kv_head:
            assert args.n_head % args.n_kv_head == 0, \
                "--n-head must be a multiple of --n-kv-head"
            config.n_kv_head = args.n_kv_head
        if args.block_size:
            config.block_size = args.block_size
        config.vocab_size = current_vocab

    # Gradient checkpointing is a property of the model, so it must be set before
    # the graph is built (and it is stored with the config on save).
    if args.grad_checkpoint:
        config.gradient_checkpointing = True

    raw_model = GPT(config).to(device)
    optimizer = build_optimizer(raw_model, args.lr, args.weight_decay)

    model = raw_model
    if args.compile:
        if hasattr(torch, "compile"):
            print("compiling the model (the first steps will be slow) ...", flush=True)
            model = torch.compile(raw_model)
        else:
            print("torch.compile is unavailable on this PyTorch; training uncompiled")

    step, tokens_seen, best_val, total_time = 0, 0, float("inf"), 0.0
    if ckpt is not None:
        raw_model.load_state_dict(ckpt["model"])
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except Exception as exc:
            # The optimizer layout changed (e.g. an older single-group checkpoint
            # before decay grouping). Keep the weights and warm-start the
            # optimizer instead of refusing to resume.
            print(f"(optimizer state could not be restored: {exc}; starting it fresh)")
            optimizer = build_optimizer(raw_model, args.lr, args.weight_decay)
        step = ckpt["step"]
        tokens_seen = ckpt["tokens"]
        best_val = ckpt.get("best_val", float("inf"))
        total_time = ckpt.get("total_time", 0.0)
        # The docstring promises the random state is carried across windows so a
        # resumed run continues the same sampling sequence instead of restarting
        # from scratch (older checkpoints simply have none - that is fine).
        if "rng_state" in ckpt:
            torch.set_rng_state(ckpt["rng_state"])
        # The CPU generator alone does not make a GPU run reproducible.
        cuda_states = ckpt.get("rng_state_cuda")
        if cuda_states and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(cuda_states)
            except Exception as exc:
                print(f"(cuda rng state could not be restored: {exc})")
    else:
        # Reproducible fresh runs, matching the char trainer's default seed.
        torch.manual_seed(1337)

    print(f"device: {device} | precision: {precision} | params: {raw_model.num_params():,} "
          f"| vocab: {config.vocab_size}")
    print(f"block_size: {config.block_size} | batch: {args.batch_size} | "
          f"grad_accum: {args.grad_accum} | starting at step {step}")

    batch_math = args.batch_size * config.block_size * args.grad_accum
    steps_per_epoch = max(1, len(train_data) // batch_math)
    # Precedence: an explicit flag, then the horizon the checkpoint was trained
    # with (so a resumed window continues the same schedule), then a fresh
    # estimate from --epochs.
    if args.max_steps:
        schedule_steps = args.max_steps
    elif args.total_steps:
        schedule_steps = args.total_steps
    elif ckpt is not None and ckpt.get("schedule_steps"):
        schedule_steps = ckpt["schedule_steps"]
    else:
        schedule_steps = max(1, int(steps_per_epoch * args.epochs))
    print(f"schedule: {steps_per_epoch:,} steps/epoch; LR reaches min_lr at "
          f"step {schedule_steps:,}", flush=True)

    start = time.time()

    def save(reason):
        # Save the unwrapped model so the state_dict keys never gain a
        # torch.compile "_orig_mod." prefix and stay resumable.
        torch.save({
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "tokens": tokens_seen,
            "best_val": best_val,
            "total_time": total_time + (time.time() - start),
            "config": config.__dict__,
            "tokenizer_sha": tok_sha,
            "schedule_steps": schedule_steps,
            "rng_state": torch.get_rng_state().cpu(),
            "rng_state_cuda": (torch.cuda.get_rng_state_all()
                               if torch.cuda.is_available() else None),
            "reason": reason,
        }, args.out)
        print(f"  checkpoint saved ({reason}) at step {step}", flush=True)

    budget = args.minutes * 60 if args.minutes > 0 else float("inf")
    last_log = start
    tokens_last = tokens_seen
    stopped = False
    reason = "session-end"

    model.train()
    try:
        while not stopped:
            for _ in range(args.grad_accum):
                x, y = get_batch(train_data, args.batch_size, config.block_size, device, pin)
                with autocast():
                    _, loss = model(x, y)
                scaler.scale(loss / args.grad_accum).backward()

            lr = lr_at(step, args.warmup, schedule_steps, args.lr, args.min_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            # Unscale before clipping so the clip threshold is in real gradient
            # units (no-op when the scaler is disabled).
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            step += 1
            tokens_seen += batch_math

            now = time.time()
            if now - last_log >= 15:
                elapsed = now - start
                per_sec = (tokens_seen - tokens_last) / max(now - last_log, 1e-6)
                print(f"step {step:6d} | loss {loss.item():.3f} | lr {lr:.2e} | "
                      f"{per_sec:,.0f} tok/s | {elapsed:5.0f}s", flush=True)
                last_log = now
                tokens_last = tokens_seen

            if args.eval_every > 0 and step % args.eval_every == 0:
                losses = estimate_loss(model, splits, args.batch_size, config.block_size,
                                       device, args.eval_iters, autocast, pin)
                print(f"  [eval] step {step} | train {losses['train']:.3f} | "
                      f"val {losses['val']:.3f}", flush=True)
                best_val = min(best_val, losses["val"])

            if args.save_every > 0 and step % args.save_every == 0:
                save("interval")

            if now - start >= budget:
                stopped = True
                reason = "time-limit"

            # Stop once the learning-rate schedule has fully annealed, so a
            # "no time limit" run actually finishes instead of looping forever
            # at min_lr. Pass --continue-past-schedule to override.
            if not args.continue_past_schedule and step >= schedule_steps:
                stopped = True
                reason = "schedule-complete"
    except KeyboardInterrupt:
        reason = "interrupted"
        print("\ninterrupted - saving before exit", flush=True)

    losses = estimate_loss(model, splits, args.batch_size, config.block_size, device,
                          args.eval_iters, autocast, pin)
    print(f"final eval: train {losses['train']:.3f} | val {losses['val']:.3f}")
    best_val = min(best_val, losses["val"])
    # `save` adds this session's wall time itself; adding it to total_time here
    # too would count the session twice in the final checkpoint.
    save(reason)
    print(f"session tokens: {tokens_seen:,} total | wall time this session: "
          f"{(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
