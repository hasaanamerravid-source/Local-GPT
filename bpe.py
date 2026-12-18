"""
bpe.py - a byte-level Byte-Pair-Encoding tokenizer, written from scratch.

No `tokenizers`, no `tiktoken`, no downloaded vocabulary. The algorithm is the
original BPE: start from raw bytes, repeatedly find the most frequent adjacent
pair of symbols and merge it into a new symbol. After enough merges the common
words become single tokens, which is what lets a small model spend its capacity
on meaning instead of spelling.

Byte-level means any Unicode text can be encoded without an "unknown" token:
every string is first turned into its UTF-8 bytes, and those bytes are what gets
merged. Decoding simply concatenates the bytes back together.

Performance notes (the result is identical to the naive algorithm):

  * Training only revisits the words that actually contain the pair just merged.
    A global pair -> words index and incrementally maintained pair counts replace
    the old full rescan of every word on every merge, which is what made learning
    a few thousand merges slow.
  * Encoding applies merges in canonical order (always the lowest merge index),
    found with a single scan that avoids rebuilding a pair set each step.
  * A bounded cache remembers how each pre-token encodes, since the same words
    recur constantly in a chat session.
"""

import json
import re
from collections import Counter, defaultdict

# Split text into word-like pieces first, so merges never straddle a space in a
# way that hurts readability. (Similar in spirit to GPT-2's pre-tokenizer.)
_PAT = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d"
    r"| ?[A-Za-z]+"
    r"| ?[0-9]+"
    r"| ?[^\sA-Za-z0-9]+"
    r"|\s+"
)


class BPETokenizer:
    # A chat server runs for hours; the pre-token cache would otherwise grow
    # without bound. 100k distinct pre-tokens is far beyond any real workload.
    MAX_CACHE = 100_000

    def __init__(self):
        self.merges = {}                 # (int, int) -> int
        self.vocab = {i: bytes([i]) for i in range(256)}
        self._cache = {}                 # pre-token text -> token ids (speed)

    # -- training ----------------------------------------------------------

    def train(self, text, vocab_size, verbose=False):
        """Learn `vocab_size - 256` merges from the given text."""
        assert vocab_size >= 256, "vocab_size must be at least 256"
        # Encoding before training cached pre-tokens that the new merges would
        # make stale, so the cache is cleared whenever the vocabulary changes.
        self._cache.clear()
        num_merges = vocab_size - 256

        word_freq = Counter()
        for part in _PAT.findall(text):
            word_freq[tuple(part.encode("utf-8"))] += 1

        # words: list of [symbols, frequency]. pair_counts: pair -> weighted
        # occurrences across the whole corpus. pair_words: pair -> indices of the
        # words that contain it, so a merge only revisits the affected words.
        words = [[symbols, freq] for symbols, freq in word_freq.items()]
        pair_counts = Counter()
        pair_words = defaultdict(set)
        for j, (symbols, freq) in enumerate(words):
            for pair, occ in Counter(zip(symbols, symbols[1:])).items():
                pair_counts[pair] += occ * freq
                pair_words[pair].add(j)

        for i in range(num_merges):
            if not pair_counts:
                break
            best = max(pair_counts, key=pair_counts.get)
            best_count = pair_counts[best]
            index = 256 + i

            affected = pair_words.pop(best, set())
            for j in affected:
                symbols, freq = words[j]
                old = Counter(zip(symbols, symbols[1:]))
                merged = _merge_ids(symbols, best, index)
                new = Counter(zip(merged, merged[1:]))
                words[j][0] = merged

                for pair, occ in old.items():
                    pair_counts[pair] -= occ * freq
                    if pair_counts[pair] <= 0:
                        pair_counts.pop(pair, None)
                    holder = pair_words.get(pair)
                    if holder is not None:
                        holder.discard(j)
                for pair, occ in new.items():
                    pair_counts[pair] += occ * freq
                    if pair != best:
                        pair_words[pair].add(j)

            self.merges[best] = index
            self.vocab[index] = self.vocab[best[0]] + self.vocab[best[1]]
            if verbose and (i + 1) % 500 == 0:
                print(f"  merge {i + 1}/{num_merges}: {best} -> {index} "
                      f"(count {best_count}, {len(affected)} word(s) touched)", flush=True)

        return self

    # -- encoding / decoding ----------------------------------------------

    def _encode_chunk(self, ids):
        """Apply learned merges in canonical order (lowest merge index first).

        merge ids are 256, 257, ... in the order they were learned, so the merge
        with the smallest target id is always the next one to apply.
        """
        ids = list(ids)
        merges = self.merges
        while len(ids) >= 2:
            best_new, best_pos = None, -1
            for i in range(len(ids) - 1):
                new = merges.get((ids[i], ids[i + 1]))
                if new is not None and (best_new is None or new < best_new):
                    best_new, best_pos = new, i
            if best_pos < 0:
                break
            ids[best_pos:best_pos + 2] = [best_new]
        return ids

    def encode(self, text):
        ids = []
        cache = self._cache
        if len(cache) > self.MAX_CACHE:
            cache.clear()                # bounded memory, no LRU bookkeeping
        for part in _PAT.findall(text):
            cached = cache.get(part)
            if cached is None:
                cached = self._encode_chunk(list(part.encode("utf-8")))
                cache[part] = cached
            ids.extend(cached)
        return ids

    def decode(self, ids):
        raw = b"".join(self.vocab.get(i, b"") for i in ids)
        return raw.decode("utf-8", errors="replace")

    # -- special tokens ----------------------------------------------------

    @property
    def eos_id(self):
        """The id used to separate documents in the training stream."""
        return 256 + len(self.merges)

    @property
    def model_vocab_size(self):
        """Vocabulary size including the document separator."""
        return 256 + len(self.merges) + 1

    # -- persistence -------------------------------------------------------

    def save(self, path):
        payload = {"merges": [[a, b] for (a, b) in self.merges]}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        tok = cls()
        for i, (a, b) in enumerate(payload["merges"]):
            tok.merges[(a, b)] = 256 + i
            tok.vocab[256 + i] = tok.vocab[a] + tok.vocab[b]
        return tok


def _merge_ids(symbols, pair, index):
    """Replace every non-overlapping occurrence of `pair` in `symbols` with `index`."""
    a, b = pair
    merged, i = [], 0
    while i < len(symbols):
        if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
            merged.append(index)
            i += 2
        else:
            merged.append(symbols[i])
            i += 1
    return tuple(merged)


if __name__ == "__main__":
    # Quick self-test.
    sample = ("Once upon a time there was a little dog who loved to run in the "
              "park every day. The dog was happy. " * 200)
    tokenizer = BPETokenizer().train(sample, vocab_size=400, verbose=False)
    for line in ["Once upon a time there was a little dog.",
                 "the happy dog runs",
                 "ZzQq 123 !? untrained-symbols"]:
        ids = tokenizer.encode(line)
        back = tokenizer.decode(ids)
        print(f"{len(line):3d} chars -> {len(ids):3d} tokens | roundtrip ok: {back == line}")
    print("eos_id:", tokenizer.eos_id, "model_vocab_size:", tokenizer.model_vocab_size)
