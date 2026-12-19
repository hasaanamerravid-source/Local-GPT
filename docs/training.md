# Training

The model is trained from scratch, from raw text, on your own machine. There
are no pretrained weights and no downloaded checkpoints: `prepare_data.py`
builds the tokenizer and the token files, `train_lm.py` trains the network
and writes `ckpt_lm.pt`, and `generate.py` samples from it.

The whole pipeline is resumable. A run can be stopped at any moment — with
Ctrl-C or when the time limit is up — and continued later with the same
command, and it picks up exactly where it left off.

```
  raw text  ->  prepare_data.py  ->  train_lm.py  ->  ckpt_lm.pt  ->  generate.py
```

---

## 1. The text

Three download scripts fetch **raw text only**, never weights. They are the
only part of the project that touches the network, and they only need to run
once.

```powershell
python download_data.py            # TinyStories + DailyDialog
python download_books.py --world   # public-domain history books + Wikipedia-derived text
python download_more.py            # more books, Simple English Wikipedia, instruction data
```

They write into a data folder, one subfolder per source:

| Subfolder | Written by | Contents |
|-----------|-----------|----------|
| `tinystories/` | `download_data.py` | `TinyStories-train.txt`, `TinyStories-valid.txt` |
| `dailydialog/` | `download_data.py` | `train.zip`, `validation.zip` |
| `books/` | `download_books.py`, `download_more.py` | One `.txt` per public-domain book |
| `wikitext/` | `download_books.py --world` | Wikipedia-derived text, `.train.txt` and `.valid.txt` |
| `simplewiki/` | `download_more.py` | Simple English Wikipedia |
| `instructions/` | `download_more.py` | Permissively licensed instruction and chat data |

The folder is chosen by the `LOCAL_GPT_DATA` environment variable, and falls
back to a hard-coded path:

```python
DATA = os.environ.get("LOCAL_GPT_DATA", r"C:\Users\Hasaan Amer\local-gpt-data")
```

Set it to wherever you want the text to live:

```powershell
$env:LOCAL_GPT_DATA = "D:\local-gpt-data"
```

The scripts write one plain-text file per source, so you can inspect exactly
what was learned from.

---

## 2. Preparing the data

```powershell
python prepare_data.py
```

This is the only step that reads the downloaded text. It:

1. reads each source, capped by a per-source byte budget;
2. lays dialogue and knowledge-base Q/A out in the chat template
   (`chat_format.py`), so the model learns to **answer** rather than only
   continue prose;
3. trains a byte-level BPE tokenizer (`bpe.py`) on a sample of the shuffled
   corpus;
4. encodes everything into `data/train.bin` and `data/val.bin` as uint16
   token streams.

### The flags

| Flag | Default | Effect |
|------|---------|--------|
| `--data-dir` | `$LOCAL_GPT_DATA` | Where the downloaded text lives |
| `--out-dir` | `./data` | Where the token files are written |
| `--vocab-size` | 4096 | Vocabulary size for the BPE tokenizer |
| `--bpe-sample-mb` | 8 | How much text to learn merges from (bigger is slower) |
| `--train-mb` | 150 | How much TinyStories text to include |
| `--val-mb` | 5 | How much validation text to include |
| `--book-mb` | 150 | How much Gutenberg history/world text to include |
| `--wiki-mb` | 150 | How much Wikipedia-derived text to include |
| `--simple-wiki-mb` | 120 | How much Simple English Wikipedia to include |
| `--instruction-mb` | 0 | How much instruction/chat text to include (0 means all) |
| `--chat-repeats` | 3 | How often the chat data is repeated |
| `--instruction-repeats` | 5 | How often the knowledge-base Q/A pairs are repeated |
| `--knowledge` | `./knowledge.json` | The knowledge base used to build the Q/A training pairs |
| `--keep-tokenizer` | off | Reuse the existing `tokenizer.json` instead of retraining it |

The repetition counts matter: a small model needs the chat format repeated
often enough to actually follow it, otherwise the story corpus dominates.

### `--keep-tokenizer`

After editing `knowledge.json` you usually want to rebuild the token files
so the model sees the new answers, but you do **not** want a new vocabulary:
that would invalidate your checkpoint. `--keep-tokenizer` reuses the exact
existing vocabulary:

```powershell
python prepare_data.py --keep-tokenizer
```

The trainer also protects you from the mistake: it stores a content hash of
`tokenizer.json` in the checkpoint and refuses to resume if the vocabulary
changed.

### The knowledge base and the training data

`prepare_data.py` uses the same knowledge-file rules as the chatbot
(`knowledge_files.py`): `science.json` and any `knowledge_<topic>.json` next
to the main file are included, and `knowledge_extra.json` is not, because it
is a staging file that `merge_knowledge.py` folds into `knowledge.json`.

---

## 3. The tokenizer

`bpe.py` is a byte-level BPE tokenizer written from scratch: no `tokenizers`,
no `tiktoken`, no downloaded vocabulary. The algorithm is the original BPE —
start from raw bytes, repeatedly find the most frequent adjacent pair of
symbols and merge it into a new symbol.

Because it is byte-level, any Unicode text can be encoded without an
"unknown" token: a string is first turned into its UTF-8 bytes, and those
bytes are what gets merged. Decoding concatenates the bytes back together.

The vocabulary is 256 bytes plus one merge per learned pair, plus one
end-of-document token:

```
vocab_size = 256 + merges + 1
```

With `--vocab-size 4096` that is 4096 merges and a vocabulary of 4097, which
is the number the trainer prints:

```
device: cuda | precision: fp16 | params: 30,063,744 | vocab: 4097
```

The special tokens are the role markers from the chat template
(`<|user|>`, `<|assistant|>`, `<|system|>`) and the end-of-document token.
They are ordinary text, so introducing the template does not change the
vocabulary and does not invalidate an existing checkpoint.

---

## 4. Training

```powershell
python train_lm.py --minutes 45
```

The run is time-boxed and resumable. Stop it at any point — with Ctrl-C, or
when the time limit is up — and continue with the same command later.

### The flags

| Flag | Default | Effect |
|------|---------|--------|
| `--minutes` | 45 | Stop and checkpoint after this many minutes; `0` means no limit |
| `--out` | `./ckpt_lm.pt` | Where the checkpoint is written |
| `--data-dir` | `./data` | Where the token files live |
| `--restart` | off | Ignore any existing checkpoint and start over |
| `--batch-size` | 64 | Micro-batch size |
| `--grad-accum` | 2 | Micro-batches accumulated into one optimizer step |
| `--block-size` | 0 | Context length; 0 uses the saved or default config |
| `--lr` | 6e-4 | Peak learning rate |
| `--min-lr` | 6e-5 | The learning rate the schedule anneals to |
| `--warmup` | 200 | Linear warm-up steps |
| `--weight-decay` | 0.1 | Weight decay, applied to weight matrices only |
| `--epochs` | 3.0 | How many passes over the corpus the schedule spans |
| `--max-steps` | 0 | The schedule horizon in steps (overrides `--epochs`) |
| `--total-steps` | 0 | An explicit schedule horizon; overrides `--epochs` |
| `--continue-past-schedule` | off | Keep training after the schedule has annealed |
| `--eval-every` | 500 | Steps between validation passes |
| `--eval-iters` | 100 | Batches per validation pass |
| `--save-every` | 500 | Steps between checkpoint saves |
| `--precision` | `auto` | `auto`, `fp32`, `bf16` or `fp16` |
| `--grad-checkpoint` | off | Recompute activations in the backward pass |
| `--compile` | off | `torch.compile` the model (needs PyTorch 2.x) |
| `--device` | `auto` | `auto`, `cpu` or `cuda` |
| `--n-layer` | 4 | Layers, for a fresh model only |
| `--n-head` | 8 | Attention heads, for a fresh model only |
| `--n-embd` | 256 | Embedding width, for a fresh model only |
| `--rmsnorm` | on for fresh models | RMSNorm instead of LayerNorm |
| `--rope` | on for fresh models | Rotary position embeddings instead of learned ones |
| `--swiglu` | on for fresh models | A SwiGLU feed-forward network instead of GELU |
| `--n-kv-head` | 0 | Key/value heads for grouped-query attention; 0 means `--n-head` |

### The learning-rate schedule

`lr_at()` is a linear warm-up followed by a cosine decay:

```python
def lr_at(step, warmup, max_steps, lr, min_lr):
    if step < warmup:
        return lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup) / max(warmup + 1, max_steps - warmup)
    coeff = 0.5 * (1 + math.cos(math.pi * ratio))
    return min_lr + coeff * (lr - min_lr)
```

The horizon is chosen in this order:

1. `--max-steps`, if given;
2. `--total-steps`, if given;
3. the horizon the checkpoint was trained with, so a resumed window continues
   the same schedule;
4. otherwise it is estimated from `--epochs` and the size of the training
   file.

The trainer prints it:

```
schedule: 23,806 steps/epoch; LR reaches min_lr at step 47,612
```

With `--minutes 0` there is no time limit: the run stops on its own once the
schedule has fully annealed, and says so:

```
checkpoint saved (schedule-complete) at step 80346
```

Add `--continue-past-schedule` to keep going at `min_lr` instead.

### The checkpoint

`train_lm.py` saves everything needed to continue exactly where it stopped:

| Key | What it holds |
|-----|---------------|
| `model` | The weights (`state_dict`) |
| `optimizer` | The AdamW state |
| `step` | The step counter |
| `tokens` | The number of tokens seen |
| `best_val` | The best validation loss so far |
| `total_time` | The wall-clock time spent training |
| `config` | The full `GPTConfig`, so a resumed run keeps the architecture |
| `tokenizer_sha` | A SHA-1 of `tokenizer.json` |
| `schedule_steps` | The schedule horizon |
| `rng_state` | The PyTorch random state |
| `reason` | Why the checkpoint was written (`interval`, `time-limit`, `schedule-complete`, `interrupted`, `session-end`) |

The model is saved **unwrapped**, so `torch.compile`'s `_orig_mod.` prefix
never appears in the state-dict keys and the checkpoint stays resumable.

### Resuming

Just run the same command again:

```powershell
python train_lm.py --minutes 45
```

The trainer prints `resuming from ckpt_lm.pt` and continues. Two guards
protect the weights:

* If the checkpoint's vocabulary size does not match the current tokenizer,
  the run stops and asks for `--restart`.
* If the tokenizer's content hash changed, the run stops too, because the
  id-to-bytes mapping would no longer match the weights.

If the optimizer state cannot be restored (an older checkpoint written before
the decay grouping), the weights are kept and the optimizer is warm-started
from scratch rather than the run being refused.

### Architecture changes

`--rmsnorm`, `--rope`, `--swiglu` and `--n-kv-head` only take effect on a
**fresh** model. A resumed run is defined by the configuration saved in its
checkpoint, so an existing model keeps loading and training unchanged.

---

## 5. Hardware notes

### A 2 GB Quadro P600 is enough

The reference machine for this project is a **Quadro P600 with 2 GB of
VRAM**. It trains the 16-layer configuration comfortably, because the model
is small and the batch is small:

```
device: cuda | precision: fp16 | params: 30,063,744 | vocab: 4097
block_size: 256 | batch: 12 | grad_accum: 3 | starting at step 0
```

The effective batch is `batch_size × block_size × grad_accum` = 12 × 256 × 3
= 9,216 tokens per optimizer step.

### Precision on Pascal: fp16, never bf16

`torch.cuda.is_bf16_supported()` returns True on a Pascal GPU even though the
hardware has no native bfloat16 support: it means "can run", not "runs fast".
The trainer therefore checks the compute capability explicitly (bf16 needs
8.0+, the Quadro P600 is 6.1), so `--precision auto` now resolves to **fp16**
on this card, and an explicit `--precision bf16` is downgraded with a warning.
On an Ampere or newer card, auto picks bf16.

`--precision fp16` enables the `GradScaler`, which stops the small gradients a
tiny model produces from underflowing to zero. **fp32 is a perfectly fine
choice here too**: the P600 has no Tensor Cores, so fp16 buys only ~8% on this
model (measured below), while fp32 removes any NaN/underflow risk.

### Measured on the Quadro P600 (2 GB)

`python vram_probe.py` measures peak VRAM and throughput with the real model
(micro-batch 4 x block 256 x accumulation 8 = 8,192 tokens per optimizer step,
RMSNorm + RoPE + SwiGLU, tied embeddings):

| config | params | peak reserved | tok/s |
|---|---|---|---|
| 6L / 6H / 384D, fp16 | 12,218,496 | 486 MB | 5,663 |
| 6L / 6H / 384D, fp32 | 12,218,496 | 558 MB | 5,339 |
| 6L / 8H / 320D, fp16 | 8,953,792 | 386 MB | 5,721 |
| 8L / 8H / 512D, fp16 + `--grad-checkpoint` | 27,838,976 | 658 MB | 2,159 |

The desktop itself already uses ~680 MB of the 2 GB, leaving ~1.4 GB - so every
configuration above fits, the 28M one thanks to gradient checkpointing. Rough
runtime: 100M tokens at ~5,600 tok/s is about 5 hours; the 28M config takes
about 13 hours for the same token count.

### Windows 10 + 2 GB: troubleshooting

* **CUDA out of memory**: halve `--batch-size` and double `--grad-accum` (the
  effective batch is unchanged), add `--grad-checkpoint`, or lower
  `--block-size`. Check `nvidia-smi` first - a browser or video can be holding
  hundreds of MB.
* **Display overhead**: the card also drives the monitor, so 600-800 MB is
  normal before any training. Close Chrome/game launchers for a long run.
* **TDR / "display driver stopped responding"**: Windows resets the GPU if one
  kernel runs for ~2 seconds. This training's kernels are short, but if you
  raise `--block-size` far beyond the card's comfort, lower it; a machine-wide
  `TdrDelay` registry increase is the last resort.
* **8 GB RAM thrashing**: the token files are memory-mapped, so keep them on a
  local disk, close other apps, and prefer smaller `*.bin` shards (the
  `--train-mb` / `--wiki-mb` budgets in `prepare_data.py` control their size).
* **NaN loss in fp16**: make sure the GradScaler path is active (it is with
  `--precision fp16`), lower `--lr`, keep `--warmup`, and rely on gradient
  clipping (already applied). Switching to `--precision fp32` costs ~8% here
  and removes the whole class of problem.

### Keeping the effective batch the same

When the GPU is busy, or the model is bigger, shrink the micro-batch and
accumulate instead. The tokens per step, the schedule and the loss are
unchanged; only the peak memory drops:

```powershell
python train_lm.py --minutes 45 --batch-size 16 --grad-accum 6
```

`--grad-checkpoint` recomputes the activations in the backward pass, which
trades compute for memory when even that is not enough. `--compile` asks
PyTorch 2.x to compile the model for a further speed-up; the first few steps
are slow while it traces.

---

## 6. Watching the run

While training is going, open
<http://127.0.0.1:8765/progress> on the running chat server, or click
**training progress** in the sidebar footer. The page reads `ckpt_lm.pt` and
`train.log` and shows a progress ring, epoch bars, the step, the ETA, the
loss, the validation loss and a loss chart drawn as inline SVG. It refreshes
itself every ten seconds.

For a static snapshot:

```powershell
python train_report.py
```

which writes `training_progress.html`.

---

## 7. Using the result

```powershell
python generate.py --prompt "The history of the printing press" --tokens 300
```

`generate.py` detects the checkpoint kind automatically: a token model
written by `train_lm.py` (key `model`) or a character model written by
`train.py` (keys `model_state`, `stoi`, `itos`). With `--chat` the prompt is
wrapped in the chat template, matching how the token model was trained, and
the reply is cut at the next turn.

The chatbot picks the token model up on its own once `ckpt_lm.pt` and
`data/tokenizer.json` both exist; the startup line says `token GPT fallback`.
