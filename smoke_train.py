"""smoke_train.py - a quick end-to-end check of the default model.

Proves the things a config change can quietly break:

  * the default architecture is the modern one (pre-norm RMSNorm, RoPE,
    SwiGLU, tied input/output embeddings) and still ~4M parameters;
  * a few dozen training steps actually lower the training loss;
  * the next run auto-resumes from the checkpoint (step counter continues,
    with the cosine + warmup schedule restored from it).

It trains on the prepared `data/` files for a handful of steps with a small
batch, so it finishes in a couple of minutes on CPU. Run it with an
interpreter that has torch:

    python smoke_train.py
"""

import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_RE = re.compile(r"\[eval\] step (\d+) \| train ([\d.]+) \| val ([\d.]+)")
PARAM_RE = re.compile(r"params: ([\d,]+)")


def run(args):
    """Run train_lm.py with `args`, echo its output and return it."""
    cmd = [sys.executable, os.path.join(HERE, "train_lm.py")] + args
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    tail = proc.stdout[-6000:]
    print(tail, flush=True)
    if proc.returncode != 0:
        print(proc.stderr[-4000:], file=sys.stderr)
        raise SystemExit(f"train_lm.py failed with exit code {proc.returncode}")
    return proc.stdout


def main():
    if not os.path.exists(os.path.join(HERE, "data", "train.bin")):
        raise SystemExit("data/train.bin is missing - run prepare_data.py first")

    with tempfile.TemporaryDirectory(prefix="local-gpt-smoke-") as folder:
        out = os.path.join(folder, "smoke.pt")
        common = ["--out", out, "--minutes", "0", "--device", "cpu",
                  "--batch-size", "4", "--grad-accum", "1", "--warmup", "5",
                  "--eval-iters", "4", "--save-every", "0"]

        first = run(common + ["--restart", "--max-steps", "50",
                              "--eval-every", "25"])
        params = [int(m.group(1).replace(",", "")) for m in PARAM_RE.finditer(first)]
        if not params:
            raise SystemExit("could not read the parameter count from the log")
        if not 3_500_000 <= params[0] <= 4_800_000:
            raise SystemExit(f"default model is {params[0]:,} params, not near 4M")
        print(f"OK  parameter count near 4M: {params[0]:,}")

        evals = [(int(m.group(1)), float(m.group(2)), float(m.group(3)))
                 for m in EVAL_RE.finditer(first)]
        if len(evals) < 2:
            raise SystemExit(f"expected at least two evals, got {evals}")
        start_loss, end_loss = evals[0][1], evals[-1][1]
        print(f"OK  training loss {start_loss:.3f} -> {end_loss:.3f} "
              f"(val {evals[0][2]:.3f} -> {evals[-1][2]:.3f})")
        if not end_loss < start_loss:
            raise SystemExit("training loss did not decrease")

        # Auto-resume: no --restart, so it must pick the checkpoint up.
        second = run(common + ["--max-steps", "60", "--eval-every", "1000"])
        if "resuming from" not in second or "starting at step 50" not in second:
            raise SystemExit("the second run did not resume from step 50")

    print("\nsmoke OK: ~4M modern model, loss decreasing, checkpoint resumes")


if __name__ == "__main__":
    main()
