"""vram_probe.py - measure real VRAM and step time for a model on this GPU.

Builds the actual model, runs a few optimizer steps with the same settings the
trainer uses (micro-batch + gradient accumulation, optionally fp16 autocast and
gradient checkpointing) and reports the peak allocated/reserved memory and the
tokens per second. Every number is measured on *this* machine, not estimated.

    python vram_probe.py
    python vram_probe.py --micro-batch 4 --accum 8 --block 256

Needs PyTorch with CUDA; on a CPU-only install it says so and exits.
"""

import argparse
import time

import torch

from model import GPT, GPTConfig


def measure(n_layer, n_head, n_embd, block, micro_batch, accum,
            precision="fp16", checkpointing=False, warmup=1, steps=2,
            vocab=4096):
    """Train a few steps and return (params, peak_alloc_mb, peak_reserved_mb, tok_s)."""
    cfg = GPTConfig(
        vocab_size=vocab, block_size=block, n_layer=n_layer, n_head=n_head,
        n_embd=n_embd, dropout=0.1, norm="rmsnorm", pos="rope", mlp="swiglu",
        gradient_checkpointing=checkpointing,
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = GPT(cfg).cuda()
    params = model.num_params()
    scaler = torch.amp.GradScaler("cuda", enabled=(precision == "fp16"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95))
    x = torch.randint(0, vocab, (micro_batch, block), device="cuda")
    y = torch.randint(0, vocab, (micro_batch, block), device="cuda")

    def autocast():
        if precision == "fp16":
            return torch.autocast("cuda", dtype=torch.float16)
        return torch.autocast("cuda", enabled=False)

    def one_step():
        for _ in range(accum):
            with autocast():
                _, loss = model(x, y)
            scaler.scale(loss / accum).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    try:
        for _ in range(warmup):
            one_step()
        torch.cuda.synchronize()
        started = time.time()
        for _ in range(steps):
            one_step()
        torch.cuda.synchronize()
        seconds = (time.time() - started) / max(1, steps)
        result = (params,
                  round(torch.cuda.max_memory_allocated() / 1e6, 1),
                  round(torch.cuda.max_memory_reserved() / 1e6, 1),
                  round(micro_batch * block * accum / max(seconds, 1e-9), 0))
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            result = (params, None, None, None)
            print(f"    CUDA OOM for this config: {exc}".split("\n")[0])
        else:
            raise
    finally:
        del model, optimizer, x, y
        torch.cuda.empty_cache()
    return result


CONFIGS = [
    # label, layers, heads, embd, precision, checkpointing
    ("6L/6H/384D  fp16", 6, 6, 384, "fp16", False),
    ("6L/6H/384D  fp32", 6, 6, 384, "fp32", False),
    ("6L/8H/320D  fp16", 6, 8, 320, "fp16", False),
    ("8L/8H/512D  fp16 + grad-checkpoint", 8, 8, 512, "fp16", True),
]


def main():
    parser = argparse.ArgumentParser(description="Measure VRAM and speed on this GPU.")
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--accum", type=int, default=8)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device - this probe measures the GPU path")
    props = torch.cuda.get_device_properties(0)
    total_mb = props.total_memory / 1e6
    free_mb = (props.total_memory - torch.cuda.memory_allocated()) / 1e6
    print(f"GPU: {props.name} | {total_mb:.0f} MB total | "
          f"micro-batch {args.micro_batch} x block {args.block} x accum {args.accum} "
          f"= {args.micro_batch * args.block * args.accum:,} tokens/step")
    print(f"{'config':36s} {'params':>10s} {'peak alloc':>10s} {'peak resv':>10s} {'tok/s':>9s}")
    for label, layers, heads, embd, precision, checkpointing in CONFIGS:
        params, alloc, reserved, tok_s = measure(
            layers, heads, embd, args.block, args.micro_batch, args.accum,
            precision=precision, checkpointing=checkpointing)
        alloc_s = f"{alloc:.0f} MB" if alloc is not None else "OOM"
        resv_s = f"{reserved:.0f} MB" if reserved is not None else "OOM"
        tok_s_s = f"{tok_s:,.0f}" if tok_s else "OOM"
        print(f"{label:36s} {params:>10,} {alloc_s:>10s} {resv_s:>10s} {tok_s_s:>9s}")


if __name__ == "__main__":
    main()
