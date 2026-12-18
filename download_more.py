"""
download_more.py - a second, one-time raw-text download for a broader corpus.

Adds three kinds of public-domain / permissively licensed training *text* (never
model weights), all optional and resumable:

  1. `--books N`     many more Project Gutenberg books, picked by popularity and
                     by subject (science, mathematics, history, children's
                     literature) through the `gutendex.com` catalog API.
  2. `--simplewiki`  the Simple English Wikipedia article dump, unpacked and
                     turned into plain text.
  3. `--instructions` Databricks-Dolly-15k (CC BY-SA 3.0) and OpenAssistant
                     OASST1 (Apache 2.0), rewritten into this project's chat
                     template so the model sees the assistant format.

Everything lands under the data folder (`LOCAL_GPT_DATA`) and is read by
`prepare_data.py`. Re-running is safe: finished files are skipped.

Run:  python download_more.py                 # all three
      python download_more.py --books 200 --simplewiki-mb 150
      python download_more.py --no-simplewiki --no-instructions
"""

import argparse
import bz2
import gzip
import json
import os
import re
import time
import urllib.parse
import urllib.request

from chat_format import format_dialogue

# Same default as prepare_data.py: the project's own `corpora` folder. Set
# LOCAL_GPT_DATA to keep the downloaded text somewhere else.
DATA = os.environ.get(
    "LOCAL_GPT_DATA",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpora"),
)
UA = {"User-Agent": "local-gpt/1.0"}

SIMPLEWIKI_DUMP = ("https://dumps.wikimedia.org/simplewiki/latest/"
                   "simplewiki-latest-pages-articles.xml.bz2")
DOLLY_URL = ("https://huggingface.co/datasets/databricks/databricks-dolly-15k/"
             "resolve/main/databricks-dolly-15k.jsonl")
OASST_URL = ("https://huggingface.co/datasets/OpenAssistant/oasst1/"
             "resolve/main/2023-04-12_oasst_ready.messages.jsonl.gz")


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024


def download(url, dest, max_bytes=None):
    """Resumable download of url -> dest. Returns the path, or None on failure."""
    if os.path.exists(dest):
        print(f"[skip] {os.path.basename(dest)} already present "
              f"({human(os.path.getsize(dest))})", flush=True)
        return dest
    part = dest + ".part"
    offset = os.path.getsize(part) if os.path.exists(part) else 0
    headers = dict(UA)
    if offset:
        headers["Range"] = f"bytes={offset}-"
    try:
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206:
                offset = 0
            total = None
            if max_bytes:
                total = max_bytes
            done = offset
            last = time.time()
            with open(part, "ab" if offset else "wb") as handle:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    handle.write(chunk)
                    done += len(chunk)
                    if time.time() - last >= 4:
                        pct = f"{100 * done / total:4.0f}%  " if total else ""
                        print(f"      {pct}{human(done)}", flush=True)
                        last = time.time()
                    if max_bytes and done >= max_bytes:
                        break
    except Exception as exc:
        print(f"[FAIL] {url}: {exc}", flush=True)
        return None
    os.replace(part, dest)
    print(f"    saved {os.path.basename(dest)} ({human(os.path.getsize(dest))})",
          flush=True)
    return dest


def get_json(url):
    request = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def strip_gutenberg(text):
    start = re.search(r"START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", text)
    end = re.search(r"END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", text)
    if start and end and end.start() > start.end():
        return text[start.end():end.start()]
    return text


def slugify(title):
    text = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return text[:40] or "book"


# --------------------------------------------------------------- Gutenberg --

def plain_url(formats):
    """Pick the best plain-text URL from a gutendex formats mapping."""
    for want in ("text/plain; charset=utf-8", "text/plain; charset=us-ascii",
                 "text/plain"):
        if want in formats:
            return formats[want]
    for key, value in formats.items():
        if key.startswith("text/plain"):
            return value
    return None


def _get_json(url, tries=4, timeout=45, quiet=False):
    last = None
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except Exception as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    if not quiet:
        print(f"  (catalog request failed: {url} - {last})", flush=True)
    return None


def gutendex_ids(topics, pages):
    """Collect book records from the popular listing plus each subject."""
    records, seen = [], set()
    queries = [("popular",
                "https://gutendex.com/books/?languages=en&sort=popular", pages)]
    for topic in topics:
        queries.append((topic,
                        "https://gutendex.com/books/?languages=en&sort=popular"
                        f"&topic={urllib.parse.quote(topic)}", 3))
    for label, base, page_limit in queries:
        for page in range(1, page_limit + 1):
            data = _get_json(base + f"&page={page}")
            if not data:
                break
            results = data.get("results", [])
            if not results:
                break
            for book in results:
                if book["id"] not in seen:
                    seen.add(book["id"])
                    records.append(book)
            print(f"  catalog: {label:12s} page {page:2d} -> {len(records):4d} books",
                  flush=True)
            time.sleep(0.6)
    return records


def gutenberg_top_ids():
    """Fallback catalogue: scrape the Project Gutenberg 'top 100' page."""
    url = "https://www.gutenberg.org/browse/scores/top"
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(request, timeout=45) as response:
                body = response.read().decode("utf-8", errors="ignore")
        except Exception:
            time.sleep(2 * (attempt + 1))
            continue
        ids, seen = [], set()
        for match in re.finditer(r"/ebooks/(\d+)", body):
            bid = int(match.group(1))
            if bid not in seen:
                seen.add(bid)
                ids.append(bid)
        if ids:
            return ids
    return []


def fetch_books(limit):
    topics = ["science", "mathematics", "history", "children", "philosophy"]
    try:
        from download_books import BOOKS as ALREADY
    except Exception:
        ALREADY = {}
    skip = set(ALREADY)

    dest_dir = os.path.join(DATA, "books")
    os.makedirs(dest_dir, exist_ok=True)
    existing = set(os.listdir(dest_dir))

    print(f"querying gutendex for ~{limit} popular/subject books ...", flush=True)
    catalog = gutendex_ids(topics, pages=max(3, (limit // 30) + 2))
    print(f"  catalog returned {len(catalog)} books", flush=True)

    if len(catalog) < limit:
        print("  topping up from the Gutenberg top-100 page ...", flush=True)
        for bid in gutenberg_top_ids():
            if bid in skip or any(f.startswith(f"pg{bid}_") for f in existing):
                continue
            record = _get_json(f"https://gutendex.com/books/{bid}", tries=2,
                               quiet=True)
            if record:
                catalog.append(record)
            else:
                catalog.append({"id": bid, "title": f"gutenberg_{bid}",
                                "formats": {"text/plain": (
                                    "https://www.gutenberg.org/cache/epub/"
                                    f"{bid}/pg{bid}.txt")}})

    saved = 0
    names = set(existing)
    for book in catalog:
        if saved >= limit:
            break
        bid = book["id"]
        if bid in skip:
            continue
        url = plain_url(book.get("formats", {}))
        if not url:
            continue
        name = f"pg{bid}_{slugify(book['title'])}.txt"
        if name in names:
            continue
        try:
            request = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(request, timeout=60) as response:
                raw = response.read()
        except Exception:
            continue
        if len(raw) < 20_000:
            continue
        for enc in ("utf-8", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            text = raw.decode("latin-1", errors="replace")
        text = strip_gutenberg(text).replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"\n{3,}", "\n\n", text)
        with open(os.path.join(dest_dir, name), "w", encoding="utf-8") as handle:
            handle.write(text)
        names.add(name)
        saved += 1
        if saved % 25 == 0:
            print(f"  {saved} new books ...", flush=True)
    print(f"  added {saved} new Gutenberg books", flush=True)


# ---------------------------------------------------- Simple English Wikipedia /-

def clean_wikitext(text):
    """A pragmatic wikitext -> prose pass. Good enough as training text."""
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"<ref[^>]*?/>", " ", text)
    text = re.sub(r"<ref[^>]*?>.*?</ref>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    for _ in range(10):                       # peel nested {{templates}}
        new = re.sub(r"\{\{[^{}]*\}\}", " ", text)
        if new == text:
            break
        text = new
    text = re.sub(r"\{\{.*?\}\}", " ", text, flags=re.S)
    text = re.sub(r"\{\|.*?\|\}", " ", text, flags=re.S)
    text = re.sub(r"\[\[(?:File|Image|Category):[^\]]*\]\]", " ", text, flags=re.I)
    text = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", text)     # [[a|b]] -> b
    text = re.sub(r"\[\[([^\]]*)\]\]", r"\1", text)              # [[a]] -> a
    text = re.sub(r"\[https?://[^\s\]]+\s+([^\]]*)\]", r"\1", text)  # [url text]
    text = re.sub(r"\[https?://[^\]]*\]", " ", text)             # [url]
    text = text.replace("'''", "").replace("''", "")
    text = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", text, flags=re.M)  # headings
    text = re.sub(r"^[*#:;]+\s*", "", text, flags=re.M)             # list markers
    text = re.sub(r"\{\{|\}\}", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_simplewiki(limit_mb):
    dest_dir = os.path.join(DATA, "simplewiki")
    os.makedirs(dest_dir, exist_ok=True)
    out = os.path.join(dest_dir, "simplewiki.txt")
    if os.path.exists(out) and os.path.getsize(out) > limit_mb * 500_000:
        print(f"[skip] {out} already present ({human(os.path.getsize(out))})",
              flush=True)
        return
    dump = os.path.join(dest_dir, "simplewiki-latest-pages-articles.xml.bz2")
    if not download(SIMPLEWIKI_DUMP, dump):
        return

    print(f"extracting up to {limit_mb} MB of article text ...", flush=True)
    limit = limit_mb * 1_000_000
    written = pages = 0
    import xml.etree.ElementTree as ET

    def local(elem):
        return elem.tag.rsplit("}", 1)[-1]

    def child(elem, name):
        for c in elem:
            if local(c) == name:
                return c
        return None

    with bz2.open(dump, "rb") as handle, \
            open(out, "w", encoding="utf-8", newline="\n") as sink:
        context = ET.iterparse(handle, events=("end",))
        for _event, elem in context:
            if local(elem) != "page":
                continue
            title = child(elem, "title")
            title = title.text if title is not None else ""
            redirect = child(elem, "redirect")
            revision = child(elem, "revision")
            text_elem = child(revision, "text") if revision is not None else None
            body = text_elem.text if text_elem is not None else ""
            elem.clear()
            if redirect is not None or not body or ":" in title:
                continue
            if body.lstrip().upper().startswith("#REDIRECT"):
                continue
            prose = clean_wikitext(body)
            if len(prose) < 200:
                continue
            sink.write(title + "\n\n" + prose + "\n\n")
            written += len(prose) + len(title)
            pages += 1
            if pages % 5000 == 0:
                print(f"  {pages:,} articles, {human(written)} ...", flush=True)
            if written >= limit:
                break
    print(f"  wrote {human(os.path.getsize(out))} from {pages:,} articles",
          flush=True)


# ------------------------------------------------------------- instructions --

def _write_dialogues(path, dialogues):
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for turns in dialogues:
            handle.write(format_dialogue(turns) + "\n\n")


def fetch_dolly():
    dest_dir = os.path.join(DATA, "instructions")
    os.makedirs(dest_dir, exist_ok=True)
    out = os.path.join(dest_dir, "dolly.txt")
    if os.path.exists(out):
        print(f"[skip] {out} already present ({human(os.path.getsize(out))})",
              flush=True)
        return
    raw = os.path.join(dest_dir, "databricks-dolly-15k.jsonl")
    if not os.path.exists(raw):
        if not download(DOLLY_URL, raw):
            return
    print("converting Databricks-Dolly-15k ...", flush=True)
    dialogues = []
    with open(raw, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            instruction = (row.get("instruction") or "").strip()
            context = (row.get("context") or "").strip()
            response = (row.get("response") or "").strip()
            if not instruction or not response:
                continue
            prompt = instruction + ("\n\n" + context if context else "")
            dialogues.append([("user", prompt), ("assistant", response)])
    _write_dialogues(out, dialogues)
    print(f"  dolly: {len(dialogues):,} instruction pairs -> {human(os.path.getsize(out))}",
          flush=True)


def fetch_oasst():
    dest_dir = os.path.join(DATA, "instructions")
    os.makedirs(dest_dir, exist_ok=True)
    out = os.path.join(dest_dir, "oasst1.txt")
    if os.path.exists(out):
        print(f"[skip] {out} already present ({human(os.path.getsize(out))})",
              flush=True)
        return
    raw = os.path.join(dest_dir, "oasst1.messages.jsonl.gz")
    if not os.path.exists(raw):
        if not download(OASST_URL, raw):
            return
    print("converting OpenAssistant OASST1 ...", flush=True)
    nodes = {}
    with gzip.open(raw, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            nodes[row["message_id"]] = row

    children = {}
    for mid, row in nodes.items():
        parent = row.get("parent_id")
        if parent:
            children.setdefault(parent, []).append(mid)
    for kids in children.values():                      # best-ranked reply first
        kids.sort(key=lambda m: (nodes[m].get("rank") is None,
                                 nodes[m].get("rank") or 999))

    def usable(row):
        return (row.get("lang") == "en" and not row.get("deleted")
                and row.get("review_result") is not False
                and (row.get("text") or "").strip())

    dialogues = []
    for mid, row in nodes.items():
        if row.get("parent_id") is not None or row.get("role") != "prompter":
            continue
        turns = [("user", row["text"].strip())]
        cursor = mid
        while True:
            kids = [k for k in children.get(cursor, []) if usable(nodes[k])]
            if not kids:
                break
            nxt = nodes[kids[0]]
            role = "assistant" if nxt.get("role") == "assistant" else "user"
            turns.append((role, nxt["text"].strip()))
            cursor = kids[0]
        while turns and turns[-1][0] != "assistant":   # end on a reply
            turns.pop()
        if len(turns) >= 2:
            dialogues.append(turns)
    _write_dialogues(out, dialogues)
    print(f"  oasst1: {len(dialogues):,} conversation trees -> {human(os.path.getsize(out))}",
          flush=True)


# -------------------------------------------------------------------- main --

def main():
    parser = argparse.ArgumentParser(description="Second raw-text download.")
    parser.add_argument("--books", type=int, default=300,
                        help="how many new Gutenberg books to fetch (0 = none)")
    parser.add_argument("--simplewiki", dest="simplewiki", action="store_true",
                        default=True)
    parser.add_argument("--no-simplewiki", dest="simplewiki", action="store_false")
    parser.add_argument("--simplewiki-mb", type=int, default=250,
                        help="target size of extracted Simple English text")
    parser.add_argument("--instructions", dest="instructions",
                        action="store_true", default=True)
    parser.add_argument("--no-instructions", dest="instructions",
                        action="store_false")
    args = parser.parse_args()

    print(f"data folder: {DATA}", flush=True)
    if args.books:
        print("\n== Project Gutenberg ==", flush=True)
        fetch_books(args.books)
    if args.simplewiki:
        print("\n== Simple English Wikipedia ==", flush=True)
        fetch_simplewiki(args.simplewiki_mb)
    if args.instructions:
        print("\n== instruction / chat data ==", flush=True)
        fetch_dolly()
        fetch_oasst()
    print("\ndone.", flush=True)


if __name__ == "__main__":
    main()
