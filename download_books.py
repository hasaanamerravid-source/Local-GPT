"""
download_books.py - one-time fetch of history / world-knowledge text.

Two kinds of source:

1. Public-domain classics from Project Gutenberg (history, civics, economics,
   political thought). Free and legal to use.
2. Optional: a Wikipedia-derived corpus (`wikitext-103`) for broad world
   knowledge. It is a snapshot of Wikipedia (2018), not live news - say so
   when you describe what the model learned.

Only raw *text* is downloaded, never model weights. Resumable, standard
library only, progress printed.

Run:  python download_books.py            # books only
      python download_books.py --world    # also fetch the Wikipedia corpus
"""

import argparse
import os
import re
import time
import urllib.request

# Same default as prepare_data.py: the project's own `corpora` folder. Set
# LOCAL_GPT_DATA to keep the downloaded text somewhere else.
DATA = os.environ.get(
    "LOCAL_GPT_DATA",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpora"),
)

# id -> (title, slug, filename under the books folder)
BOOKS = {
    1:    ("US founding documents (Declaration, Constitution, Bill of Rights)", "us_founding_docs"),
    61:   ("Manifesto of the Communist Party - Marx & Engels", "communist_manifesto"),
    147:  ("Common Sense - Thomas Paine", "common_sense"),
    1232: ("The Prince - Machiavelli", "the_prince"),
    1228: ("On the Origin of Species - Darwin", "origin_of_species"),
    3300: ("The Wealth of Nations - Adam Smith", "wealth_of_nations"),
    3850: ("Up From Slavery - Booker T. Washington", "up_from_slavery"),
    731:  ("Decline and Fall of the Roman Empire, Vol 1 - Gibbon", "gibbon_decline_fall"),
    2707: ("The Histories - Herodotus", "herodotus_histories"),
    7370: ("Two Treatises of Government - Locke", "locke_two_treatises"),
    20203: ("Autobiography of Benjamin Franklin", "franklin_autobiography"),
}

WIKI_FILES = {
    "wikitext-103-raw-v1/train-00000-of-00002.parquet": "wiki-train-0.parquet",
    "wikitext-103-raw-v1/train-00001-of-00002.parquet": "wiki-train-1.parquet",
    "wikitext-103-raw-v1/validation-00000-of-00001.parquet": "wiki-valid.parquet",
    "wikitext-103-raw-v1/test-00000-of-00001.parquet": "wiki-test.parquet",
}


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024


def download_url(url, dest, headers=None):
    """Resumable download of one URL to dest, with periodic progress."""
    if os.path.exists(dest):
        print(f"[skip] {dest} already exists ({human(os.path.getsize(dest))})", flush=True)
        return True
    part = dest + ".part"
    offset = os.path.getsize(part) if os.path.exists(part) else 0
    hdrs = {"User-Agent": "local-gpt/1.0"}
    if headers:
        hdrs.update(headers)
    if offset:
        hdrs["Range"] = f"bytes={offset}-"

    request = urllib.request.Request(url, headers=hdrs)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206:
                offset = 0
            done = offset
            last = time.time()
            with open(part, "ab" if offset else "wb") as handle:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    handle.write(chunk)
                    done += len(chunk)
                    if time.time() - last >= 3:
                        print(f"    {human(done)}", flush=True)
                        last = time.time()
    except Exception as exc:
        print(f"    failed: {exc}", flush=True)
        return False
    os.replace(part, dest)
    print(f"    saved {dest} ({human(os.path.getsize(dest))})", flush=True)
    return True


def strip_gutenberg(text):
    """Cut the boilerplate header/footer, keeping only the book body."""
    start = re.search(r"START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", text)
    end = re.search(r"END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", text)
    if start and end and end.start() > start.end():
        return text[start.end():end.start()]
    return text


def fetch_book(book_id, title, slug):
    dest_dir = os.path.join(DATA, "books")
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, slug + ".txt")
    if os.path.exists(dest):
        print(f"[skip] book {book_id} ({title[:40]}...) already present", flush=True)
        return

    attempts = [
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
    ]
    raw = None
    for url in attempts:
        request = urllib.request.Request(url, headers={"User-Agent": "local-gpt/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read()
            if len(body) < 30_000:
                continue
            raw = body
            break
        except Exception:
            continue
    if raw is None:
        print(f"[FAIL] book {book_id} ({title[:40]}...) unreachable - skipping", flush=True)
        return

    for enc in ("utf-8", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("latin-1", errors="replace")

    text = strip_gutenberg(text)
    # Normalise CRLF and squeeze long blank runs, then keep the readable core.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    with open(dest, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(f"[ok]   book {book_id} {title[:44]:<44s} -> {human(len(text))}", flush=True)


def fetch_wikitext():
    dest_dir = os.path.join(DATA, "wikitext")
    os.makedirs(dest_dir, exist_ok=True)
    for remote, local in WIKI_FILES.items():
        url = "https://huggingface.co/datasets/wikitext/resolve/main/" + remote
        print(f"downloading {remote} ...", flush=True)
        download_url(url, os.path.join(dest_dir, local))


def convert_wikitext():
    """Turn the downloaded parquet columns into plain text files.

    Streams row by row (bounded memory): the full corpus is several hundred MB
    and must not be held in RAM at once. The parquet dump order is arbitrary
    (not alphabetical), so the head of the output file is already a fair slice
    for the capped read in `prepare_data.py`.
    """
    import pyarrow.parquet as pq

    dest_dir = os.path.join(DATA, "wikitext")
    out_train = os.path.join(dest_dir, "wiki.train.txt")
    out_valid = os.path.join(dest_dir, "wiki.valid.txt")
    if os.path.exists(out_train) and os.path.exists(out_valid):
        print("[skip] wiki text already converted", flush=True)
        return

    def dump(parts, dest):
        written = 0
        n = 0
        with open(dest, "w", encoding="utf-8", newline="\n") as handle:
            for part in parts:
                path = os.path.join(dest_dir, part)
                if not os.path.exists(path):
                    continue
                pf = pq.ParquetFile(path)
                for batch in pf.iter_batches(batch_size=500):
                    for text in batch.column("text").to_pylist():
                        if n:
                            handle.write("\n\n")
                        handle.write(text)
                        n += 1
                        written += len(text)
                        if written > 8_000_000:
                            handle.flush()
                            written = 0
        return os.path.getsize(dest)

    size = dump(("wiki-train-0.parquet", "wiki-train-1.parquet"), out_train)
    print(f"  wiki.train.txt -> {human(size)}", flush=True)

    if os.path.exists(os.path.join(dest_dir, "wiki-valid.parquet")):
        size = dump(("wiki-valid.parquet",), out_valid)
        print(f"  wiki.valid.txt -> {human(size)}", flush=True)

    for name in ("wiki-train-0.parquet", "wiki-train-1.parquet",
                 "wiki-valid.parquet", "wiki-test.parquet"):
        path = os.path.join(dest_dir, name)
        if os.path.exists(path):
            os.remove(path)
    print("  parquet files removed", flush=True)


def main():
    parser = argparse.ArgumentParser(description="One-time history/world text download.")
    parser.add_argument("--world", action="store_true",
                        help="also fetch the Wikipedia-derived corpus")
    args = parser.parse_args()

    print(f"fetching {len(BOOKS)} history/world books ...", flush=True)
    for book_id, (title, slug) in BOOKS.items():
        fetch_book(book_id, title, slug)

    if args.world:
        print("fetching Wikipedia-derived world-knowledge corpus ...", flush=True)
        fetch_wikitext()
        convert_wikitext()

    print("done.", flush=True)


if __name__ == "__main__":
    main()