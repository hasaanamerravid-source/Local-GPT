"""
Train the character-level GPT from scratch, fully offline.

Usage:
    python train.py                      # default run
    python train.py --max_iters 5000 --n_layer 6 --n_embd 192
    python train.py --corpus corpus.txt --out ckpt.pt

The script reads `corpus.txt` (a plain text file sitting next to it), builds a
character vocabulary, trains the model to predict the next character, and saves
a checkpoint (weights + vocabulary + config) to `ckpt.pt`.
"""

import argparse
import os
import time

import torch

from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description="Train a tiny char-level GPT from scratch.")
    p.add_argument("--corpus", default=os.path.join(HERE, "corpus.txt"))
    p.add_argument("--out", default=os.path.join(HERE, "ckpt.pt"))
    p.add_argument("--block_size", type=int, default=128)
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--n_embd", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_iters", type=int, default=3000)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return p.parse_args()


def pick_device(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU.")
        return "cpu"
    return requested


def main():
    args = parse_args()
    try:
        torch.manual_seed(args.seed)
    except (TypeError, ValueError):          # e.g. a float or garbage --seed
        torch.manual_seed(1337)
    device = pick_device(args.device)
    print(f"Device: {device}")

    # --- Load the corpus and build the character vocabulary ---------------
    with open(args.corpus, "r", encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    vocab_size = len(chars)
    print(f"Corpus: {len(text):,} characters, vocabulary size: {vocab_size}")

    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    def get_batch(split):
        d = train_data if split == "train" else val_data
        # A tiny corpus shorter than block_size+1 must not reach randint with a
        # non-positive high bound (that raises, or worse, silently under-samples).
        high = max(1, len(d) - args.block_size - 1)
        ix = torch.randint(high, (args.batch_size,))
        x = torch.stack([d[i : i + args.block_size] for i in ix])
        y = torch.stack([d[i + 1 : i + args.block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    # --- Build the model --------------------------------------------------
    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(config).to(device)
    print(f"Model parameters: {model.num_params():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.max_iters, eta_min=args.lr * 0.1
    )

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                x, y = get_batch(split)
                _, loss = model(x, y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    # --- Training loop ----------------------------------------------------
    print(f"Training for {args.max_iters} iterations...")
    start = time.time()
    model.train()
    # Exactly `max_iters` steps, matching the cosine schedule's T_max. The old
    # `max_iters + 1` ran a phantom extra step past the annealed end.
    for it in range(args.max_iters):
        if it % args.eval_interval == 0:
            losses = estimate_loss()
            print(
                f"iter {it:5d} | train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | {time.time() - start:6.1f}s"
            )

        x, y = get_batch("train")
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    # --- Save checkpoint --------------------------------------------------
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config.__dict__,
            "stoi": stoi,
            "itos": itos,
        },
        args.out,
    )
    print(f"Saved checkpoint to {args.out}")

    # --- Quick sample so you can see progress immediately -----------------
    model.eval()
    seed_text = "The "
    idx = torch.tensor([[stoi.get(c, stoi.get(" ", 0)) for c in seed_text]],
                       dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=300, temperature=0.8, top_k=40)
    print("\n--- Sample ---")
    print("".join(itos[i] for i in out[0].tolist()))
    print("--------------")


if __name__ == "__main__":
    main()
