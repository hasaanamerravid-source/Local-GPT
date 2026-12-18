"""
download_data.py - the one and only time this project touches the network.

Fetches raw training *text* (never model weights) into a data folder. Uses only
the Python standard library, supports resuming, and prints progress.

TinyStories is huge (~1.9 GB) but `prepare_data.py` only reads the first part
of it, so by default we download a capped prefix (`--train-mb`, default 250)
rather than the whole file. The small validation and dialogue files are fetched
in full.

Run:  python download_data.py
"""

import argparse
import os
import time
import urllib.request

# Same default as prepare_data.py: the project's own `corpora` folder. Set
# LOCAL_GPT_DATA to keep the downloaded text somewhere else.
DATA = os.environ.get(
    "LOCAL_GPT_DATA",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpora"),
)
BASE = "https://huggingface.co/datasets/{repo}/resolve/main/{filename}"


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024


def fetch(repo, filename, subdir, max_bytes=None):
    """Download one file (or the first max_bytes of it), resuming if possible."""
    dest_dir = os.path.join(DATA, subdir)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, filename)
    if os.path.exists(dest):
        print(f"[skip] {dest} already exists ({human(os.path.getsize(dest))})",
              flush=True)
        return dest

    url = BASE.format(repo=repo, filename=filename)
    part = dest + ".part"
    offset = os.path.getsize(part) if os.path.exists(part) else 0

    headers = {"User-Agent": "local-gpt/1.0"}
    end = (max_bytes - 1) if max_bytes else None
    if offset or end is not None:
        headers["Range"] = f"bytes={offset}-" + (str(end) if end is not None else "")

    print(f"downloading {filename} ...", flush=True)
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206:          # Range ignored -> start clean
            offset = 0
        content_range = response.headers.get("Content-Range")
        total = None
        if content_range and "/" in content_range:
            total = int(content_range.split("/")[-1])
            if max_bytes:
                total = min(total, max_bytes)

        done = offset
        last = time.time()
        mode = "ab" if offset else "wb"
        with open(part, mode) as handle:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last >= 3:
                    if total:
                        pct = f"{100 * done / total:5.1f}%"
                        eta = (total - done) / max(done / max(now - last, 1e-6), 1)
                        print(f"  {pct}  {human(done)}/{human(total)}  "
                              f"(~{eta / 60:.0f} min left)", flush=True)
                    else:
                        print(f"  {human(done)}", flush=True)
                    last = now
                if max_bytes and done >= max_bytes:
                    break

    os.replace(part, dest)
    print(f"  saved {dest} ({human(os.path.getsize(dest))})", flush=True)
    return dest


def safe_fetch(repo, filename, subdir, max_bytes=None):
    """fetch() that reports a failure instead of killing the whole run."""
    try:
        return fetch(repo, filename, subdir, max_bytes=max_bytes)
    except Exception as exc:
        print(f"  failed {filename}: {exc}", flush=True)
        return None


def main():
    parser = argparse.ArgumentParser(description="One-time training-text download.")
    parser.add_argument("--train-mb", type=int, default=250,
                        help="how much of TinyStories-train.txt to fetch (prefix)")
    args = parser.parse_args()

    # TinyStories: the main fluency corpus. Validation is small, fetch it whole.
    safe_fetch("roneneldan/TinyStories", "TinyStories-train.txt", "tinystories",
               max_bytes=args.train_mb * 1_000_000)
    safe_fetch("roneneldan/TinyStories", "TinyStories-valid.txt", "tinystories")

    # DailyDialog: natural everyday conversation (zipped text files).
    for name in ("train.zip", "validation.zip"):
        safe_fetch("roskoN/dailydialog", name, "dailydialog")

    print(f"done. data lives in {DATA}", flush=True)


if __name__ == "__main__":
    main()
