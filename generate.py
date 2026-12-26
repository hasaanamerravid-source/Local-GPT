"""
Generate text from a trained checkpoint, fully offline.

Works with either checkpoint kind, detected automatically:

  * the character model written by train.py   (ckpt.pt / chat_ckpt.pt)
  * the BPE token model written by train_lm.py (ckpt_lm.pt)

Usage:
    python generate.py --prompt "Once upon a time"
    python generate.py --ckpt ckpt_lm.pt --chat --prompt "what is a dog?"
    python generate.py --prompt "The fox" --tokens 400
    python generate.py --prompt "Once" --temperature 0.7 --top_k 40

With --chat the prompt is wrapped in the chat template (chat_format.py) so it
matches how the token model was trained; the reply is cut at the next turn.

Press Ctrl+C to quit the interactive loop, or type an empty line.
"""

import argparse
import os

import torch

from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    default_ckpt = os.path.join(HERE, "ckpt_lm.pt")
    for candidate in ("ckpt_v2_final.pt.best", "ckpt_v2_final.pt",
                      "ckpt_v2_think.pt", "ckpt_v2_sft.pt",
                      "ckpt_v2.pt", "ckpt_lm.pt", "ckpt.pt"):
        path = os.path.join(HERE, candidate)
        if os.path.exists(path):
            default_ckpt = path
            break
    p = argparse.ArgumentParser(description="Sample text from a trained GPT.")
    p.add_argument("--ckpt", default=default_ckpt)
    p.add_argument("--prompt", default=None, help="starting text; omit for interactive mode")
    p.add_argument("--tokens", type=int, default=200, help="how many tokens to generate")
    p.add_argument("--temperature", type=float, default=0.8, help="higher = more random")
    p.add_argument("--top_k", type=int, default=40, help="sample only from the k most likely tokens")
    p.add_argument("--top_p", type=float, default=0.95, help="nucleus sampling threshold")
    p.add_argument("--min_p", type=float, default=None,
                   help="min-p sampling: drop tokens below this fraction of the top "
                        "token's probability (0<min_p<=1; 1.0 = greedy)")
    p.add_argument("--repetition_penalty", type=float, default=1.15)
    p.add_argument("--no_repeat_ngram", type=int, default=3)
    p.add_argument("--chat", action="store_true",
                   help="wrap the prompt in the chat template (token model)")
    p.add_argument("--keep-tags", action="store_true", help="do not strip role markers")
    p.add_argument("--speculative", default=None,
                   help="path to a smaller draft checkpoint; enables speculative "
                        "decoding (same distribution, fewer target passes). Uses "
                        "--temperature/--top_k/--top_p; the repetition controls are "
                        "not applied on this path.")
    p.add_argument("--draft-steps", type=int, default=4,
                   help="tokens the draft proposes per round when --speculative is used")
    p.add_argument("--beam", type=int, default=0,
                   help="if > 0, use deterministic beam search with this many beams "
                        "(ignores temperature/top-k/top-p/repetition controls)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return p.parse_args()


def load_model(path, device):
    """Load either a token model (key 'model') or a char model (key 'model_state')."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    # Recognise each format explicitly; a partial or mismatched checkpoint gets
    # a clear message instead of a raw KeyError deep inside torch.
    if "model" in ckpt:                       # token model from train_lm.py
        config = GPTConfig(**ckpt["config"])
        model = GPT(config).to(device)
        model.load_state_dict(ckpt["model"])
        from bpe import BPETokenizer
        tok_path = os.path.join(HERE, "data", "tokenizer.json")
        if not os.path.exists(tok_path):
            raise SystemExit("token model found, but data/tokenizer.json is missing")
        tokenizer = BPETokenizer.load(tok_path)
        model.eval()
        return model, tokenizer, None
    if "model_state" in ckpt and "stoi" in ckpt and "itos" in ckpt:
        config = GPTConfig(**ckpt["config"])
        model = GPT(config).to(device)
        model.load_state_dict(ckpt["model_state"])  # char model from train.py
        model.eval()
        return model, None, (ckpt["stoi"], ckpt["itos"])
    raise SystemExit(f"Unrecognized checkpoint format: {path}")


@torch.no_grad()
def sample(model, tokenizer, stoi_itos, prompt, args, device, draft=None):
    if tokenizer is not None:
        if args.chat:
            from chat_format import format_prompt, strip_reply
            prompt = format_prompt([], prompt)
        ids = tokenizer.encode(prompt)
        if not ids:
            # An empty prompt (or one that tokenizes to nothing) must not build
            # a (1, 0) tensor, which crashes inside the model. Sea of eos is a
            # valid index in every token model's vocabulary.
            ids = [tokenizer.eos_id]
        eos = tokenizer.eos_id
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        if draft is not None:
            # Speculative decoding: the draft proposes, the target verifies. The
            # output is the same distribution as plain generation, just faster.
            out = model.generate_speculative(
                draft, idx, max_new_tokens=args.tokens, draft_steps=args.draft_steps,
                temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                min_p=args.min_p, eos_id=eos,
            )
        elif args.beam > 0:
            out = model.generate_beam(idx, max_new_tokens=args.tokens,
                                      num_beams=args.beam, eos_id=eos)
        else:
            out = model.generate(
                idx, max_new_tokens=args.tokens, temperature=args.temperature,
                top_k=args.top_k, top_p=args.top_p, min_p=args.min_p,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram, eos_id=eos,
            )
        new = out[0].tolist()[len(ids):]
        if eos in new:
            new = new[:new.index(eos)]
        text = tokenizer.decode(new)
        if args.chat and not args.keep_tags:
            from chat_format import strip_reply
            text = strip_reply(text)
        return text

    stoi, itos = stoi_itos
    ids = [stoi.get(c, stoi.get(" ", 0)) for c in prompt] or [stoi.get(" ", 0)]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        idx, max_new_tokens=args.tokens, temperature=args.temperature,
        top_k=args.top_k, top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram,
    )
    # The char model has no eos token; the old code returned prompt + new
    # tokens. Slice the prompt off so --prompt "Once" yields only new text.
    new = out[0].tolist()[len(ids):]
    return "".join(itos[i] for i in new)


def main():
    args = parse_args()
    if not os.path.exists(args.ckpt):
        raise SystemExit(
            f"No checkpoint at {args.ckpt}. Train one first with:  python train_lm.py"
        )
    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model, tokenizer, stoi_itos = load_model(args.ckpt, device)
    kind = "token (BPE)" if tokenizer is not None else "character"
    print(f"Loaded {kind} checkpoint on {device}.")
    if args.chat and tokenizer is None:
        print("(note: --chat wraps prompts for token checkpoints; ignored here)")

    draft = None
    if args.speculative:
        if tokenizer is None:
            raise SystemExit("--speculative requires a token (BPE) checkpoint as the target")
        draft, _, _ = load_model(args.speculative, device)
        if draft.config.vocab_size != model.config.vocab_size:
            raise SystemExit(
                f"draft vocab {draft.config.vocab_size} != target vocab "
                f"{model.config.vocab_size}; train the draft on the same tokenizer."
            )
        print(f"Speculative decoding on: draft {args.speculative} "
              f"({draft.num_params():,} params), {args.draft_steps} steps/round.")

    if args.prompt is not None:
        print(sample(model, tokenizer, stoi_itos, args.prompt, args, device, draft))
        return

    print("Interactive mode. Type a prompt and press Enter. Empty line quits.\n")
    while True:
        try:
            prompt = input("prompt> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt.strip():
            break
        print("\n" + sample(model, tokenizer, stoi_itos, prompt, args, device, draft) + "\n")


if __name__ == "__main__":
    main()
