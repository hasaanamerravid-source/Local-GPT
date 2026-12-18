"""
prepare_data.py - turn the downloaded text into token files for training.

Reads everything the download scripts put in the data folder - TinyStories
(fluency), DailyDialog, public-domain books, the Wikipedia-derived corpus, Simple
English Wikipedia and the instruction/chat sets - builds one plain-text corpus,
trains a from-scratch BPE tokenizer on a sample of it (unless asked to reuse an
existing one), then writes `train.bin` and `val.bin` as uint16 token streams. Run
it once; `train_lm.py` then reads only these local files, fully offline.

Run:  python prepare_data.py
"""

import argparse
import array
import os
import random
import re
import zipfile

from bpe import BPETokenizer
from chat_format import format_dialogue
import knowledge_files

# Where the downloaded corpora live. The download scripts write there; point
# LOCAL_GPT_DATA somewhere else to keep them off the system drive.
DATA_DEFAULT = os.environ.get(
    "LOCAL_GPT_DATA",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpora"),
)
OUT_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def read_head(path, limit_mb):
    """Read at most limit_mb of a text file."""
    if not os.path.exists(path):
        print(f"  (missing) {path}")
        return ""
    limit = limit_mb * 1_000_000
    parts, total = [], 0
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for chunk in iter(lambda: handle.read(1_000_000), ""):
            parts.append(chunk)
            total += len(chunk)
            if total >= limit:
                break
    return "".join(parts)[:limit]


def tinystories_docs(text):
    """Split TinyStories into documents on blank lines / the endoftext marker."""
    text = text.replace("<|endoftext|>", "\n\n")
    return [d.strip() for d in text.split("\n\n") if d.strip()]


def _tidy(utterance):
    """Undo the tokenizer spacing DailyDialog ships with (\"Say , Jim\" -> ...)."""
    text = " ".join(utterance.split())
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"\s+'", "'", text)
    text = re.sub(r"'\s+", "'", text)
    return text.strip()


def dailydialog_docs(zip_path):
    """Read DailyDialog from its zip and format each dialogue as Q/A turns.

    The real files hold one dialogue per line with turns separated by the
    `__eou__` marker; separate files hold numeric act/emotion labels we ignore.
    """
    if not os.path.exists(zip_path):
        print(f"  (missing) {zip_path}")
        return []
    docs = []
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            base = os.path.basename(name).lower()
            if not base.endswith(".txt") or "act" in base or "emotion" in base:
                continue
            raw = archive.read(name).decode("utf-8", errors="ignore")
            if "__eou__" in raw:
                for line in raw.splitlines():
                    turns = [t for t in line.split("__eou__") if t.strip()]
                    if turns:
                        docs.append(turns)
            else:                       # fallback: blank-line separated
                dialogue = []
                for line in raw.splitlines():
                    utterance = line.split("\t")[0].strip()
                    if utterance:
                        dialogue.append(utterance)
                    elif dialogue:
                        docs.append(dialogue)
                        dialogue = []
                if dialogue:
                    docs.append(dialogue)

    formatted = []
    for utterances in docs:
        turns = [
            ("user" if i % 2 == 0 else "assistant", _tidy(u))
            for i, u in enumerate(utterances)
        ]
        formatted.append(format_dialogue(turns))
    return formatted


def knowledge_docs(path, repeats=5):
    """Q/A pairs from the knowledge base, laid out in the chat template.

    These are the same facts the retriever answers from, so training on them
    teaches the model the assistant *format* and the wording of common
    questions. Exact facts stay the retriever's job; this is about style.
    Repeating them raises the instruction signal against the large story corpus.

    The same companion files the chatbot loads (`science.json` and any
    `knowledge_<topic>.json`) are included here, so the model is trained on
    exactly the corpus the assistant answers from.
    """
    paths = list(path) if isinstance(path, (list, tuple)) else [path]
    base = os.path.dirname(os.path.abspath(paths[0])) if paths else ""
    for companion in knowledge_files.companion_files(base, explicit=paths):
        if companion not in paths:
            paths.append(companion)

    entries = []
    for one in paths:
        if not os.path.exists(one):
            print(f"  (missing) {one}")
            continue
        entries.extend(knowledge_files.read_entries(one))

    docs = []
    for entry in entries:
        answer = str(entry.get("a", "")).strip()
        if not answer:
            continue
        for question in entry.get("q", []):
            question = str(question).strip()
            if question:
                docs.append(format_dialogue([("user", question), ("assistant", answer)]))
    return docs * max(1, repeats)


def docs_from_folder(folder, limit_mb, extensions):
    """Read text files in a folder, split into blank-line documents, capped."""
    docs = []
    total = 0
    if not os.path.isdir(folder):
        return docs
    for name in sorted(os.listdir(folder)):
        if not name.endswith(extensions):
            continue
        path = os.path.join(folder, name)
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as handle:
                text = handle.read(limit_mb * 1_000_000)
        except Exception as exc:
            print(f"  (error reading {path}: {exc})")
            continue
        for chunk in (c.strip() for c in text.split("\n\n") if c.strip()):
            docs.append(chunk)
            total += len(chunk)
            if total >= limit_mb * 1_000_000:
                return docs
    return docs


def main():
    parser = argparse.ArgumentParser(description="Prepare token files from raw text.")
    parser.add_argument("--data-dir", default=DATA_DEFAULT)
    parser.add_argument("--out-dir", default=OUT_DEFAULT)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--bpe-sample-mb", type=int, default=8,
                        help="how much text to learn merges from (bigger = slower)")
    parser.add_argument("--train-mb", type=int, default=150,
                        help="how much TinyStories text to include (fluency)")
    parser.add_argument("--val-mb", type=int, default=5)
    parser.add_argument("--book-mb", type=int, default=150,
                        help="how much Gutenberg history/world text to include")
    parser.add_argument("--wiki-mb", type=int, default=150,
                        help="how much Wikipedia-derived text to include")
    parser.add_argument("--simple-wiki-mb", type=int, default=120,
                        help="how much Simple English Wikipedia text to include")
    parser.add_argument("--instruction-mb", type=int, default=0,
                        help="how much instruction/chat text to include (0 = all)")
    parser.add_argument("--chat-repeats", type=int, default=3,
                        help="times to repeat instruction/chat data in training")
    parser.add_argument("--knowledge", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "knowledge.json"),
        help="knowledge base used to build instruction/Q&A training pairs")
    parser.add_argument("--instruction-repeats", type=int, default=5,
                        help="how many times to repeat the knowledge Q/A pairs")
    parser.add_argument("--keep-tokenizer", action="store_true",
                        help="reuse the existing tokenizer.json instead of retraining it "
                             "(keeps an existing checkpoint valid)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("reading TinyStories (train) ...")
    train_stories = tinystories_docs(
        read_head(os.path.join(args.data_dir, "tinystories", "TinyStories-train.txt"),
                 args.train_mb + args.bpe_sample_mb))
    print(f"  {len(train_stories):,} stories")

    print("reading TinyStories (valid) ...")
    val_stories = tinystories_docs(
        read_head(os.path.join(args.data_dir, "tinystories", "TinyStories-valid.txt"),
                  args.val_mb))
    print(f"  {len(val_stories):,} stories")

    print("reading DailyDialog ...")
    dialogue = []
    for name in ("train.zip", "validation.zip"):
        dialogue += dailydialog_docs(
            os.path.join(args.data_dir, "dailydialog", name))
    print(f"  {len(dialogue):,} dialogues")

    print("reading history/world books ...")
    books = docs_from_folder(os.path.join(args.data_dir, "books"),
                             args.book_mb, (".txt",))
    print(f"  {len(books):,} paragraphs")

    print("reading Wikipedia-derived world text ...")
    wiki_train = docs_from_folder(os.path.join(args.data_dir, "wikitext"),
                                  args.wiki_mb, (".train.txt",))
    wiki_valid = docs_from_folder(os.path.join(args.data_dir, "wikitext"),
                                  args.val_mb, (".valid.txt",))
    print(f"  {len(wiki_train):,} train / {len(wiki_valid):,} valid chunks")

    print("reading Simple English Wikipedia ...")
    simple_all = docs_from_folder(os.path.join(args.data_dir, "simplewiki"),
                                  args.simple_wiki_mb, (".txt",))
    n_val_simple = max(1, len(simple_all) // 20) if simple_all else 0
    val_simple = simple_all[:n_val_simple]
    simple_train = simple_all[n_val_simple:]
    print(f"  {len(simple_train):,} train / {len(val_simple):,} valid articles")

    print("reading instruction / chat data ...")
    chat_all = docs_from_folder(os.path.join(args.data_dir, "instructions"),
                                args.instruction_mb or 10_000, (".txt",))
    n_val_chat = max(1, len(chat_all) // 20) if chat_all else 0
    val_chat = chat_all[:n_val_chat]
    train_chat = chat_all[n_val_chat:] * max(1, args.chat_repeats)
    print(f"  {len(train_chat):,} train / {len(val_chat):,} valid chat docs")

    print("reading knowledge-base Q/A for instruction tuning ...")
    base_instructions = knowledge_docs(args.knowledge, repeats=1)
    # Hold a slice out of the training set so validation reflects the chat format.
    n_val_inst = max(1, len(base_instructions) // 10) if base_instructions else 0
    val_instructions = base_instructions[:n_val_inst]
    train_instructions = base_instructions[n_val_inst:] * max(1, args.instruction_repeats)
    print(f"  {len(train_instructions):,} train / {len(val_instructions):,} val pairs")

    # Hold out a slice of dialogue for validation too.
    n_val_dialogue = max(1, len(dialogue) // 20) if dialogue else 0
    val_dialogue = dialogue[:n_val_dialogue]
    train_dialogue = dialogue[n_val_dialogue:]

    corpus = (train_stories + train_dialogue + books + wiki_train
              + simple_train + train_instructions + train_chat)
    if not corpus:
        raise SystemExit("No training text found - run download_data.py first.")

    # Shuffle so the BPE sample (and the .bin) mix all domains evenly.
    random.Random(42).shuffle(corpus)

    tokenizer_path = os.path.join(args.out_dir, "tokenizer.json")
    if args.keep_tokenizer and os.path.exists(tokenizer_path):
        # Reuse the exact same vocabulary so an existing checkpoint stays valid.
        tokenizer = BPETokenizer.load(tokenizer_path)
        print(f"reusing existing tokenizer ({tokenizer.model_vocab_size} tokens incl. <eos>)")
    else:
        # Accumulate only as much corpus text as the sample needs. Joining the
        # whole corpus first would copy hundreds of MB of text just to slice
        # off the first few megabytes.
        limit = args.bpe_sample_mb * 1_000_000
        sample_parts, sample_total = [], 0
        for doc in corpus:
            if sample_total >= limit:
                break
            need = limit - sample_total
            block = doc + "\n\n"
            sample_parts.append(block if len(block) <= need else block[:need])
            sample_total += len(sample_parts[-1])
        sample = "".join(sample_parts)
        print(f"training BPE tokenizer (vocab {args.vocab_size}) on "
              f"{len(sample) / 1e6:.0f} MB sample ...")
        tokenizer = BPETokenizer().train(sample, vocab_size=args.vocab_size, verbose=True)
        tokenizer.save(tokenizer_path)
        print(f"  tokenizer saved ({tokenizer.model_vocab_size} tokens incl. <eos>)")

    eos = tokenizer.eos_id
    if tokenizer.model_vocab_size > 65535:
        # The token stream is stored as uint16.
        raise SystemExit(
            f"vocabulary {tokenizer.model_vocab_size} does not fit in uint16 "
            "(reduce --vocab-size)")
    print("encoding training text ...")
    # A byte-compact uint16 buffer: a plain Python list of ints would use several
    # gigabytes for a corpus this size.
    train_ids = array.array("H")
    for index, doc in enumerate(corpus, 1):
        train_ids.extend(tokenizer.encode(doc))
        train_ids.append(eos)
        if index % 20000 == 0:
            print(f"  {index:,}/{len(corpus):,} docs | "
                  f"{len(train_ids) / 1e6:.0f}M tokens", flush=True)
    with open(os.path.join(args.out_dir, "train.bin"), "wb") as handle:
        train_ids.tofile(handle)

    print("encoding validation text ...")
    val_ids = array.array("H")
    for doc in (val_stories + wiki_valid + val_simple + val_dialogue
                + val_instructions + val_chat):
        val_ids.extend(tokenizer.encode(doc))
        val_ids.append(eos)
    with open(os.path.join(args.out_dir, "val.bin"), "wb") as handle:
        val_ids.tofile(handle)

    print(f"\ndone.\n  train tokens: {len(train_ids):,}\n  val tokens:   {len(val_ids):,}")
    print(f"  written to {args.out_dir}")


if __name__ == "__main__":
    main()
