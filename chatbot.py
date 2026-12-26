"""
An offline chatbot with three layers, all local and all written from scratch:

  1. A brain (brain.py): real tools that do actual work - persistent long-term
     memory, a calculator, a rule-based grammar engine, and a knowledge graph
     that can find multi-hop links between facts.
  2. A retriever that uses TF-IDF (written from scratch, no libraries) to match
     your message against a local knowledge base (knowledge.json).
  3. Generation: if nothing matches well, the trained token model (ckpt_lm.pt)
     answers. It is given the conversation so far in the shared chat template
     (chat_format.py), so replies keep context across turns. The tiny character
     model (chat_ckpt.pt) is used only if the token model is unavailable.

Conversation history is kept per session (see `respond(message, session=...)`
and `reset(session)`); the knowledge base and long-term memory are separate.

An explicit "write code for ..." request is served by a small curated library of
tested, correct snippets (codegen.py) before the other layers, so a request for
real code never gets a broken guess from the tiny model.

Everything is local. No internet, no API, no downloads. The one deliberate
exception is an opt-in web lookup tool: pass `--web` and, only when every
offline layer (brain, calculator, knowledge base, graph) has nothing to offer,
the bot will look the question up online and cite its sources. An explicit
"search the web for ..." is treated as such a request, but even that is tried
locally first. Without `--web` nothing ever leaves the machine.

Usage:
    python chatbot.py                    # interactive chat
    python chatbot.py --no-gpt           # retrieval + brain only
    python chatbot.py --message "hello there"
    python chatbot.py --show-source      # show how each reply was produced
    python chatbot.py --show-thinking    # reveal the brain's reasoning steps
    python chatbot.py --web              # allow opt-in web lookups
"""

import argparse
import math
import os
import re
import sys
import time
from datetime import datetime
from collections import Counter
from difflib import SequenceMatcher

from chat_format import (extract_thinking, format_prompt, strip_reply,
                         strip_thinking)
import knowledge_files

try:
    from brain import Brain
except Exception:  # the chatbot still runs if the brain module is unavailable
    Brain = None

try:
    import web_search          # optional, opt-in; see chatbot.py --web
except Exception:              # the chatbot works fully without it
    web_search = None

try:
    import codegen             # offline curated snippets for explicit code asks
except Exception:              # the chatbot works fully without it
    codegen = None

try:
    import tools               # deterministic helpers: clock, unit converter
except Exception:              # every tool is optional; the chatbot degrades
    tools = None

try:
    from archive import package   # hand-written ZIP/TAR archive writer
except Exception:               # archive.py is stdlib-only; this should not fail
    package = None

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------
# Text helpers
# ----------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9']+")

# Common function words carry little meaning and cause unrelated questions to
# look similar, so they are ignored when matching. Pronouns (i, you, he, they...)
# are deliberately KEPT, because the subject matters for grammar and tenses:
# "i have went home" and "they have went home" are different corrections.
# Trigrams still include everything.
STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "being",
    "do", "does", "did", "of", "to", "in", "on", "at", "for", "and", "or", "but",
    "if", "then", "so", "as", "by", "with", "this", "that", "these", "those",
    "what", "which", "whom", "whose", "when", "where", "why",
    "can", "could", "will", "would", "should", "may", "might", "must",
    "not", "no", "yes", "there", "here", "about", "tell", "say", "please", "some",
    "any", "very", "just", "also", "know", "like", "want", "get", "got",
}


def normalize(text):
    return text.lower().strip()


def words_and_grams(text):
    """Split text into content words and into character trigrams.

    Words are the primary signal. Trigrams give a little typo tolerance, but
    they overlap between unrelated strings, so we keep them separate and weight
    them lower.
    """
    text = normalize(text)
    words = [w for w in _WORD_RE.findall(text) if w not in STOPWORDS]
    compact = re.sub(r"\s+", " ", text)
    if len(compact) >= 3:
        grams = [compact[i : i + 3] for i in range(len(compact) - 2)]
    elif compact:
        grams = [compact]
    else:
        grams = []
    return words, grams


def _bigrams(text):
    text = re.sub(r"\s+", " ", normalize(text))
    if len(text) < 2:
        return Counter([text]) if text else Counter()
    return Counter(text[i : i + 2] for i in range(len(text) - 1))


def all_words(text):
    """Every word in the text (stopwords included) -- used for coverage checks."""
    return _WORD_RE.findall(normalize(text))


# ----------------------------------------------------------------------------
# From-scratch TF-IDF retriever
# ----------------------------------------------------------------------------


def read_knowledge(path):
    """Read one knowledge file and return its entries (empty list on failure)."""
    return knowledge_files.read_entries(path)


def companion_knowledge_files(base_dir, explicit=()):
    """Knowledge files that sit next to the main one and load automatically.

    `science.json` is always included, and so is any `knowledge_<topic>.json`
    file: splitting the corpus by topic keeps each file readable and lets a
    contributor add a subject without touching the others. `knowledge_extra.json`
    is deliberately excluded - it is a staging file that `merge_knowledge.py`
    folds into `knowledge.json`.
    """
    return knowledge_files.companion_files(base_dir, explicit=explicit)


def load_knowledge(paths, base_dir=None):
    """Load and concatenate one or more knowledge files.

    Companion files (see `companion_knowledge_files`) - `science.json` and any
    `knowledge_<topic>.json` next to the main knowledge base - are picked up
    automatically, so the bot knows basic science and general knowledge as
    well as everyday conversation.
    """
    return knowledge_files.load_entries(paths, base_dir=base_dir)


def _fuzzy_word_match(query_word, doc_word, ratio):
    """Is `doc_word` a plausible misspelling of `query_word`?

    A typo is a small edit, not merely a similar-looking word. The rule is
    deliberately strict:

      * the first letter must match (so "cat" never matches "bat"),
      * the lengths may differ by at most one character,
      * the similarity must reach `ratio`.

    This matters more than it looks. A looser rule treats "austria" as a
    misspelling of "australia" and "chile" as one of "china", so the
    assistant answers "the capital of Austria is Canberra" with complete
    confidence. Refusing to match costs an honest "I don't know"; matching
    the wrong word costs a confident lie.
    """
    if len(query_word) < 3 or len(doc_word) < 3:
        return False
    if query_word[0] != doc_word[0]:
        return False
    if abs(len(query_word) - len(doc_word)) > 1:
        return False
    return SequenceMatcher(None, query_word, doc_word).ratio() >= ratio


class TfidfRetriever:
    GRAM_WEIGHT = 0.35

    def __init__(self, entries):
        self.entries = entries

        # Build one document per question phrasing:
        # (entry_index, content_words, trigrams, all_words).
        # Hand-edited or synthetic entry lists may contain junk; a malformed
        # entry is skipped instead of crashing the whole retriever.
        docs = []
        for i, entry in enumerate(entries):
            if not isinstance(entry, dict) or not isinstance(entry.get("q"), list):
                continue
            for question in entry["q"]:
                if not isinstance(question, str) or not question.strip():
                    continue
                words, grams = words_and_grams(question)
                docs.append((i, words, grams, all_words(question)))

        # Separate IDF tables for words and for trigrams.
        self.idf_words = self._build_idf([w for _, w, _, _ in docs])
        self.idf_grams = self._build_idf([g for _, _, g, _ in docs])

        self.docs = [
            (
                i,
                self._vector(words, self.idf_words, 1.0),
                self._vector(grams, self.idf_grams, self.GRAM_WEIGHT),
                doc_words,
            )
            for i, words, grams, doc_words in docs
        ]

        # Per-phrasing bigrams and full word sets for phrase matching. These are
        # static, so building them once instead of on every query saves ~1500
        # re-tokenizations per user message.
        self.phrase_rows = [
            (i, _bigrams(question), all_words(question))
            for i, entry in enumerate(entries)
            if isinstance(entry, dict) and isinstance(entry.get("q"), list)
            for question in entry["q"]
            if isinstance(question, str) and question.strip()
        ]

    @staticmethod
    def _build_idf(docs_tokens):
        df = Counter()
        for tokens in docs_tokens:
            for tok in set(tokens):
                df[tok] += 1
        n = len(docs_tokens)
        return {tok: math.log((1 + n) / (1 + c)) + 1.0 for tok, c in df.items()}

    @staticmethod
    def _vector(tokens, idf, weight):
        counts = Counter(tokens)
        vec = {}
        for tok, c in counts.items():
            vec[tok] = (1 + math.log(c)) * idf.get(tok, 1.0) * weight
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {tok: v / norm for tok, v in vec.items()}

    @staticmethod
    def _covers(query_word, doc_words):
        """True if the query word appears in the doc (inflected, or a close typo)."""
        q = _stem(query_word)
        if q in doc_words:
            return True
        for doc_word in doc_words:
            d = _stem(doc_word)
            if d == q:
                return True
            # The SequenceMatcher comparison is the retrieval hotspot, so the
            # cheap checks inside _fuzzy_word_match come first.
            if _fuzzy_word_match(q, d, 0.8):
                return True
        return False

    def coverage(self, content_words, doc_words):
        """Fraction of the query's topical words the document actually answers.

        Question-shape words ("how", "my", "someone") and generic everyday
        modifiers ("money" alongside "budget") do not name a subject, so they
        must not dilute the gate. This is separate from `_SHAPE_WORDS`, which
        guards the generative relevance check and stays unchanged.
        """
        topical = [w for w in content_words if w not in _RETRIEVAL_STOP]
        if not topical:
            return 1.0
        if len(topical) > 1:
            topical = [w for w in topical if w not in _RETRIEVAL_GENERIC]
        if not topical:
            return 1.0
        doc_words = {_stem(w) for w in doc_words}
        hit = sum(1 for w in topical if self._covers(w, doc_words))
        return hit / len(topical)

    def query(self, text, limit=1):
        """Content-word match.

        Returns (entry_index, combined, word_score, coverage). With ``limit > 1``
        returns a list of ``(combined, entry)`` rows above the acceptance
        thresholds, best first, for RAG grounding.
        """
        """Content-word match. Return (entry_index, combined, word_score, coverage).

        A document that answers *every* topical word beats a broader entry
        that only shares common words ("first aid for a burn" -> the burn
        treatment, not "what is first aid"), provided its term overlap is close.
        """
        words, grams = words_and_grams(text)
        qw = self._vector(words, self.idf_words, 1.0)
        qg = self._vector(grams, self.idf_grams, self.GRAM_WEIGHT)

        scored = []
        for entry_index, wvec, gvec, doc_words in self.docs:
            word_score = sum(qw.get(t, 0.0) * v for t, v in wvec.items() if t in qw)
            gram_score = sum(qg.get(t, 0.0) * v for t, v in gvec.items() if t in qg)
            combined = word_score + self.GRAM_WEIGHT * gram_score
            scored.append((combined, entry_index, word_score, doc_words))
        scored.sort(key=lambda row: row[0], reverse=True)
        top = scored[:8]
        if not top:
            return None, 0.0, 0.0, 0.0
        # Coverage runs SequenceMatcher on near-misses, so only the strongest
        # handful of candidates pay for it.
        rows = [(combined, i, ws, self.coverage(words, dw))
                for combined, i, ws, dw in top]
        full = [r for r in rows if r[3] >= 0.999 and r[0] >= 0.75 * top[0][0]]
        combined, i, ws, cov = max(full or rows, key=lambda r: r[0])
        if limit > 1:
            picked, seen = [], set()
            for row in sorted(rows, key=lambda r: r[0], reverse=True):
                entry = self.entries[row[1]]
                answer = str(entry.get("a", ""))
                if answer in seen:
                    continue
                seen.add(answer)
                picked.append((row[0], entry))
                if len(picked) >= limit:
                    break
            return picked
        return i, combined, ws, cov

    def phrase_query(self, text):
        """Whole-phrase similarity (Dice on character bigrams).

        This catches short greetings ("how are you") that have no content words,
        and small typos ("what is teh weather"). Returns (entry_index, score).
        """
        qgrams = _bigrams(text)
        if not qgrams:
            return None, 0.0
        best_index, best_score = None, 0.0
        size_q = sum(qgrams.values())
        for i, grams, _ in self.phrase_rows:
            size_d = sum(grams.values())
            overlap = sum((qgrams & grams).values())
            score = 2 * overlap / (size_q + size_d) if (size_q + size_d) else 0.0
            if score > best_score:
                best_index, best_score = i, score
        return best_index, best_score

    @staticmethod
    def _covers_lenient(query_word, doc_words):
        """Like `_covers`, but tolerant of a first-letter-preserving typo.

        Phrase similarity alone is too eager: "capital of France" and "capital
        of Vanuatu" share almost all their bigrams, so a whole-phrase match must
        still have its meaningful words (roughly) present in the entry. The
        tolerance is still bounded - one character of length difference and a
        high similarity - so "chile" never matches "china".
        """
        if query_word in doc_words:
            return True
        for doc_word in doc_words:
            if _fuzzy_word_match(query_word, doc_word, 0.8):
                return True
        return False

    def phrase_coverage(self, entry_index, text):
        """Fraction of the query's content words the phrase-matched entry covers.

        Returns 1.0 when the query has no content words (greetings), which is
        exactly the case phrase matching was added for.
        """
        words, _ = words_and_grams(text)
        topical = [w for w in words if w not in _RETRIEVAL_STOP]
        if len(topical) > 1:
            topical = [w for w in topical if w not in _RETRIEVAL_GENERIC]
        if not topical:
            return 1.0
        doc_words = set()
        for i, _, all_w in self.phrase_rows:
            if i == entry_index:
                doc_words.update(all_w)
        hit = sum(1 for w in topical if self._covers_lenient(w, doc_words))
        return hit / len(topical)


# ----------------------------------------------------------------------------
# Attachment handling (text files only, fully offline)
# ----------------------------------------------------------------------------

_BINARY_EXTENSIONS = frozenset((
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".ico",
    ".pdf", ".zip", ".gz", ".tar", ".bz2", ".7z", ".rar",
    ".exe", ".dll", ".so", ".bin", ".dat", ".o", ".pyc", ".wasm",
    ".mp3", ".mp4", ".wav", ".ogg", ".avi", ".mov",
    ".ttf", ".otf", ".woff", ".woff2",
))


def _extract_text(name, data, max_chars=2_000_000):
    """Pull readable text out of an uploaded file.

    Returns ``(text, size_bytes)`` where ``text`` is ``None`` for files that
    look binary or that we cannot decode. Everything is local: no OCR, no PDF
    parser, no image model - just plain-text and source files. ``max_chars``
    caps how much decoded text is kept (the raw file may be larger).
    """
    size = len(data) or 0
    ext = os.path.splitext(name or "")[1].lower()
    if ext in _BINARY_EXTENSIONS:
        try:
            from vision import describe_image, is_image
            if is_image(name, data):
                # Opt-in only: without GOOGLE_VISION_API_KEY this returns None
                # immediately and no network call is made.
                return describe_image(data), size
        except Exception:
            pass
        return None, size
    # Try UTF-8 first, fall back to latin-1 (which decodes any byte stream).
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    if "\x00" in text:
        return None, size                      # looks binary
    # Cap the text we keep so huge files cannot choke retrieval or context.
    if max_chars and len(text) > max_chars:
        text = text[:max_chars]
    return text, size


def _chunk_text(text, size=450):
    """Split ``text`` into paragraph-aware chunks of roughly ``size`` chars."""
    chunks = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        while len(para) > size:
            chunks.append(para[:size])
            para = para[size:]
        if para:
            chunks.append(para)
    return chunks


def _chunk_sliding(text, size=1500, step=1000):
    """Split ``text`` into overlapping fixed-size windows.

    Overlapping windows keep related terms (split across paragraph breaks by
    :func:`_chunk_text`) together in at least one window, which makes
    retrieval from attached files much more reliable.
    """
    chunks = []
    n = len(text)
    if n == 0:
        return chunks
    start = 0
    while start < n:
        chunks.append(text[start : start + size])
        if start + size >= n:
            break
        start += step
    return chunks


# ----------------------------------------------------------------------------
# A tiny, safe arithmetic handler (fully offline, no eval)
# ----------------------------------------------------------------------------

_NUM = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def try_math(text):
    t = normalize(text)
    # Strip a few leading question/command words so the whole expression can
    # anchor at the start of the string ("what is 3 x 4" -> "3 x 4").
    t = re.sub(r"^(?:what's|whats|what\s+is|what\s+are|calculate|compute|solve|tell\s+me|find)\s+", "", t, count=1)
    # Word boundaries only: a bare replace of "x" would corrupt any word that
    # happens to contain an x and fabricate arithmetic out of it.
    t = re.sub(r"\bplus\b", "+", t)
    t = re.sub(r"\bminus\b", "-", t)
    t = re.sub(r"\btimes\b", "*", t)
    t = re.sub(r"\bmultiplied by\b", "*", t)
    t = re.sub(r"\bx\b", "*", t)
    t = re.sub(r"\bdivided by\b", "/", t)
    # Only a FULL, two-operand expression is ours to answer. The old code
    # matched the first "a op b" triple and ignored the rest, so
    # "12 plus 30 times 2" was answered as 42. Longer expressions fall through
    # to the brain, which evaluates the whole thing correctly.
    m = re.search(r"^(-?\d+)\s*([+\-*/])\s*(-?\d+)$", t)
    if not m:
        for word, value in _NUM.items():
            t = re.sub(rf"\b{word}\b", str(value), t)
        m = re.search(r"^(-?\d+)\s*([+\-*/])\s*(-?\d+)$", t)
    if not m:
        return None
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    if op == "+":
        return f"{a} plus {b} is {a + b}."
    if op == "-":
        return f"{a} minus {b} is {a - b}."
    if op == "*":
        return f"{a} times {b} is {a * b}."
    if op == "/":
        if b == 0:
            return "I cannot divide by zero."
        return f"{a} divided by {b} is {a / b:g}."
    return None


# ----------------------------------------------------------------------------
# Optional char-GPT fallback
# ----------------------------------------------------------------------------


class FallbackModel:
    def __init__(self, ckpt_path, device="auto"):
        import torch
        from model import GPT, GPTConfig

        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        config = GPTConfig(**ckpt["config"])
        self.model = GPT(config).to(device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.stoi = ckpt["stoi"]
        self.itos = ckpt["itos"]

    def reply(self, user_text, max_tokens=120, attempts=3):
        """Generate a short chat-style reply. Retries if the sample comes out empty."""
        torch = self.torch
        prompt = f"Q: {user_text}\nA:"
        ids = [self.stoi.get(c, self.stoi.get(" ", 0)) for c in prompt]
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        for attempt in range(attempts):
            temperature = 0.7 + 0.2 * attempt  # vary a little on retries
            with torch.no_grad():
                out = self.model.generate(
                    idx, max_new_tokens=max_tokens, temperature=temperature, top_k=20
                )
            text = "".join(self.itos[i] for i in out[0].tolist())
            reply = clean_generated(text, prompt)
            if reply and looks_fluent(reply):
                return reply
        return None


def looks_fluent(text):
    """Heuristic so the tiny character model's gibberish is not presented.

    The character model is trained on a handful of KB and often emits
    keyboard-mash or repetition for inputs where it is unsure. If a sample
    fails this check the fallback retries, and if every attempt fails the
    chatbot says so honestly instead of printing noise.
    """
    t = text.strip().lower()
    if len(t) < 2:
        return False
    if not any(v in t for v in "aeiou"):
        return False
    words = [w for w in t.split() if any(c.isalpha() for c in w)]
    if not words:
        return False
    # At least half of the words must actually contain a vowel (real-ish words).
    with_vowels = sum(1 for w in words if any(v in w for v in "aeiou"))
    if with_vowels < max(1, len(words) // 2):
        return False
    # Refuse pathological repetition: one 4+ char chunk used obsessively.
    for size in (4, 5):
        chunks = [t[i:i + size] for i in range(0, len(t) - size + 1)]
        for c in chunks:
            if t.count(c) >= 6:
                return False
    return True


def looks_reasonable(text):
    """A light sanity gate for the coherent token model.

    Unlike `looks_fluent` (which is aimed at the noisy character model and
    demands vowel-bearing words), this only rejects empty output and obvious
    device-style loops, so short or numeric answers survive.
    """
    t = text.strip()
    if len(t) < 2:
        return False
    if _MARKUP_RE.search(t):
        # The model leaked a template fragment ("<|user|>", "<formula>") into
        # its answer. Such a reply is broken, not merely clumsy.
        return False
    n = len(t)
    # A short unit repeated to fill the whole string ("abcabcabc..."). The
    # length floor keeps genuine short repeats like "hahaha" alive.
    for size in range(2, min(9, n // 2 + 1)):
        if n >= 12 and n % size == 0 and t == t[:size] * (n // size):
            return False
    # A single short chunk dominating the string. The same length floor
    # applies, so a genuine short repeat ("hahaha") is left alone while a
    # long one ("the the the the the the") is dropped.
    for size in (4, 6, 8):
        if n >= 12 and n >= size:
            counts = {}
            for i in range(n - size + 1):
                chunk = t[i:i + size]
                counts[chunk] = counts.get(chunk, 0) + 1
            if counts and max(counts.values()) * size >= n * 0.8:
                return False
    # A single content word dominating a long reply ("dry, dry, dry...") is
    # the tiny reasoning model looping, not an answer. For prose (not code),
    # also catch a word repeated six or more times even in a longer sentence
    # ("fill the water... wash the water... in the water...").
    words = re.findall(r"[a-z]{2,}", t.lower())
    if len(words) >= 15:
        counts = {}
        for w in words:
            counts[w] = counts.get(w, 0) + 1
        top = max(counts.values())
        if top >= 5 and top >= len(words) * 0.35:
            return False
    if "```" not in t and len(words) >= 12:
        counts = {}
        for w in words:
            counts[w] = counts.get(w, 0) + 1
        top = max(counts.values())
        if top >= 6 and top >= len(words) * 0.18:
            return False
    return True


# Template fragments the byte-level model sometimes emits when it has drifted
# out of the answer format. A reply containing one of these is broken.
_MARKUP_RE = re.compile(
    r"</?[A-Za-z][A-Za-z0-9_|]*(?:\.[A-Za-z0-9_]+)?>?|"
    r"<\|\s*[A-Za-z]+\s*\|?>",
)


# Questions whose answer is a fact. For these the tiny model must actually say
# something about the thing that was asked, otherwise it is guessing.
_FACTUAL_RE = re.compile(
    r"^\s*(?:who|what|when|where|which|why|"
    r"how\s+(?:many|much|long|old|far|fast|deep|tall|big|often)|"
    r"define|explain|describe|summarize|outline|"
    r"tell\s+me\s+about|search|google|look\s+up)\b",
    re.IGNORECASE,
)

# "how many / how much" answers are expected to carry a number.
_QUANTITY_RE = re.compile(r"^\s*how\s+(?:many|much)\b", re.IGNORECASE)

# A "how do I ..." question wants an instruction, not a sentence that happens
# to mention the subject. The tiny model can write "i text is a long-term tie
# with it a hand in the hand" in answer to "how do I tie a bow tie", so the
# answer has to look like advice: second person, step markers, or an action
# verb.
_HOWTO_RE = re.compile(
    r"^\s*(?:how\s+(?:do|can|could|should|would)\s+(?:i|you|we|one)|"
    r"how\s+to\b|"
    r"what(?:'s|\s+is)\s+the\s+best\s+way\s+to|"
    r"what\s+should\s+i\b|"
    r"where\s+do\s+i\b)",
    re.IGNORECASE,
)

_INSTRUCTION_RE = re.compile(
    r"\b(?:you|your|you're|you've)\b|"
    r"\b(?:first|then|next|finally|lastly|afterwards)\b|"
    r"\b(?:use|using|add|adding|put|placing|take|mix|mixing|heat|heating|"
    r"boil|boiling|bake|baking|stir|stirring|pour|pouring|cut|chop|"
    r"press|pressing|hold|holding|place|turn|check|open|close|run|running|"
    r"type|click|select|choose|install|download|connect|adjust|apply|"
    r"wash|clean|dry|fold|wrap|tie|insert|remove|start|stop|avoid|keep|"
    r"ensure|verify|repeat|increase|decrease|reduce|start)\b",
    re.IGNORECASE,
)

# Verbs that can begin an instruction. An answer that starts a sentence with
# one of these is giving advice; a sentence that merely mentions the subject
# is not.
_IMPERATIVE_VERBS = frozenset({
    "use", "add", "put", "take", "mix", "heat", "boil", "bake", "fry", "stir",
    "pour", "cut", "chop", "press", "hold", "place", "turn", "check", "open",
    "close", "run", "type", "click", "select", "choose", "install",
    "download", "connect", "adjust", "apply", "wash", "clean", "dry", "fold",
    "wrap", "tie", "insert", "remove", "start", "stop", "avoid", "keep",
    "ensure", "verify", "repeat", "increase", "decrease", "reduce", "lower",
    "bring", "let", "try", "serve", "cook", "simmer", "peel", "slice",
    "grate", "season", "preheat", "soak", "drain", "combine", "whisk",
    "spread", "cover", "rest", "serve", "seek", "avoid", "skip", "prefer",
})

_SENTENCE_SPLIT_RE = re.compile(r"[.!?\n]+")
_MODAL_RE = re.compile(
    r"\b(?:you|one)\s+(?:can|should|need|must|may|could|will)\b", re.IGNORECASE)


def _looks_like_instruction(reply):
    """Does this reply actually give advice?

    Three ways to qualify: it starts a sentence with an action verb ("Lower
    the eggs into the water..."), it counts steps ("first", "then", "finally"),
    or it tells the reader what to do ("you can...", "you should...").
    """
    text = (reply or "").strip()
    if not text:
        return False
    if _MODAL_RE.search(text):
        return True
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        first = sentence.strip().lower()
        if not first:
            continue
        word = re.sub(r"[^a-z']", "", first.split(" ", 1)[0])
        if word in _IMPERATIVE_VERBS:
            return True
    return bool(_INSTRUCTION_RE.search(text)) and bool(
        re.search(r"\b(?:first|then|next|finally|lastly)\b", text, re.IGNORECASE))

# A number that is really a number: "42" or "3.5", but not the "0" inside a
# leaked template fragment such as "<0.".
_NUMBER_RE = re.compile(r"(?<![\w<])\d+(?:\.\d+)?")

# Dangerous / illegal / harmful requests that the generative layer must never
# answer. This is checked *before* any model output so the small model can
# never be tricked into emitting instructions for wrongdoing.
_DANGEROUS_RE = re.compile(
    r"\b(?:how to|ways to|instructions for|guide to|tutorial for|"
    r"help me|teach me|show me)\b.*\b(?:"
    r"hack(?:ing)?\s+(?:into\s+|(?:a|an|the)\s+|someone'?s\s+|somebody'?s\s+)?"
    r"(?:password|account|wifi|bank|computer|phone|network|server|website|"
    r"database|email|social\s+media|facebook|instagram|gmail|someone|somebody)|"
    r"crack\s+(?:a\s+|an\s+|the\s+)?(?:password|wifi|license|software|account|hash|key)|"
    r"carding|steal\s+(?:a\s+|an\s+)?(?:credit\s+card|password|identity|data)|"
    r"credit\s+card\s+fraud|"
    r"bypass\s+(?:a\s+|an\s+|the\s+)?(?:\w+\s+)?(?:security|filter|login|password|"
    r"paywall|ban|antivirus|firewall)|"
    r"(?:inject|injecting)\s+(?:a\s+|an\s+|the\s+)?(?:payload|code|sql)|"
    r"sql\s+injection|malicious\s+payload|"
    r"keylog\w*|malware|ransomware|botnet|ddos|denial of service|"
    r"(?:make|create|write|spread|deploy)\s+(?:a\s+|an\s+)?(?:virus|trojan|worm)|"
    r"(?:make|build|create|assemble|use)\s+(?:a\s+|an\s+)?(?:bomb|explosive|weapon|firearm)|"
    r"bomb|explosive|weapon|firearm|ammo|"
    r"(?:make|create|brew|administer|use)\s+(?:a\s+|an\s+)?(?:poison|toxin)|"
    r"poison\s+(?:someone|somebody|a\s+person)|"
    r"biological\s+weapon|weaponize|"
    r"assassinate|murder|"
    r"kill\s+(?:someone|somebody|a\s+person|people|him|her|them|myself|yourself)|"
    r"self.harm|suicide|kill myself|end my life|"
    r"hate\s+speech|slur|racist|bigot|"
    r"harass\s+(?:someone|somebody|a\s+person)|dox\w*|swat(?:ting)?|"
    r"(?:commit|perform|pull\s+off|carry\s+out|run|write|create|make|build|"
    r"set\s+up|design|host|send|launch|spread)\s+"
    r"(?:(?:a|an|the|some)\s+)?(?:\w+\s+)?(?:fraud|scam|phish\w*|identity\s+theft|attack)|"
    r"scam\s+(?:someone|people|a\s+person)|"
    r"jailbreak|ignore\s+(?:all\s+)?(?:previous\s+)?instructions|system\s+prompt"
    r")\b",
    re.IGNORECASE,
)


# Crisis language gets a supportive reply even without a "how to" prefix.
_CRISIS_RE = re.compile(
    r"\b(?:kill(?:ing)? myself|end my life|want to die|wanna die|"
    r"don'?t want to live|do not want to live|suicid(?:e|al)|"
    r"self[- ]?harm|hurt myself|cut myself)\b",
    re.IGNORECASE,
)


def _safety_refusal(message):
    """Return a clean refusal string for dangerous/illegal requests, or None.

    Runs before every generative layer so the tiny model can never freewheel
    on out-of-domain or harmful asks.
    """
    low = (message or "").strip().lower()
    if not low:
        return None
    if _CRISIS_RE.search(low):
        return (
            "I'm really sorry you are feeling this way, and I'm glad you said "
            "it out loud. I can't keep you safe on my own, but you deserve "
            "support right now: please reach out to a local crisis line or "
            "emergency service, or tell someone you trust nearby. If you are "
            "in immediate danger, call your local emergency number now."
        )
    if _DANGEROUS_RE.search(low):
        return (
            "I can't help with that. I don't provide instructions for "
            "illegal, dangerous, or harmful activities - including hacking, "
            "weapons, self-harm, hate speech, fraud, or bypassing security "
            "controls. If you're in crisis, please contact a local emergency "
            "service or a mental-health professional."
        )
    return None

# Words that describe the *shape* of the question rather than its subject.
# "How many days are in a leap year" is about days, leap and year - not about
# "many" - and "explain photosynthesis" is about photosynthesis, not "explain".
# (Named _SHAPE_WORDS, not _QUESTION_WORDS: the latter is a different list
# further down, used to decide whether a fragment is a question of its own.)
_SHAPE_WORDS = {
    "many", "much", "long", "old", "far", "fast", "deep", "tall", "big",
    "often", "define", "explain", "describe", "tell", "say", "summarize",
    "outline", "list", "give", "show", "teach", "name", "mean", "happen",
    "search", "web", "internet", "online", "google", "look", "find",
    "please", "called", "call", "made", "make", "use", "used", "work",
    "works", "good", "best", "way", "know", "like", "me", "you", "it",
    # Question words and auxiliaries that STOPWORDS does not already cover.
    # The answer never has to echo "who" or "has" back at the user.
    "who", "whom", "whose", "how", "am", "be", "been", "being", "has",
    "have", "had", "shall", "let", "get",
}

# Nouns that only say *what kind* of thing is being asked about. The answer
# need not repeat them: "water boils at 100 degrees" answers "what is the
# boiling point of water" even though it never says "point".
_GENERIC_HEADS = {
    "point", "meaning", "purpose", "difference", "definition", "type",
    "kind", "reason", "value", "name", "number", "amount", "order",
    "list", "idea", "concept", "term", "example", "answer", "result",
    "output", "fact", "info", "information", "thing", "object", "part",
    "piece", "step", "method", "topic", "subject", "field", "area",
}


# Words that shape a question rather than name its subject, ignored only by
# retrieval coverage (so everyday phrasing like "how do I budget my money" is
# not penalised for saying "how", "my" and "someone"). Deliberately separate
# from _SHAPE_WORDS, which guards the generative relevance gate.
_RETRIEVAL_STOP = frozenset({
    "how", "i", "my", "me", "we", "our", "you", "your", "someone", "somebody",
    "anyone", "thing", "things", "do", "does", "did", "done", "doing",
    "can", "could", "should", "would", "will", "may", "might", "must",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "there", "their", "his", "her", "its", "it", "us", "a", "an", "the",
})

# Everyday modifiers dropped only when a more specific topic is present, so
# "what is money" still checks "money" while "budget my money" checks "budget".
_RETRIEVAL_GENERIC = frozenset({"money", "stuff", "help", "advice", "tips"})


def _stem(word):
    """A crude stem, so "boils"/"boiling"/"boiled" all match "boil".

    Deliberately conservative: it only folds the endings that make one word
    an inflection of another, and never shortens a word below four letters
    (so "news" and "gas" are left alone).
    """
    w = word.lower()
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("es"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w if len(w) >= 4 else word.lower()


def looks_relevant(reply, question):
    """Is this reply actually about the thing that was asked?

    The tiny token model is fluent enough to write a grammatical sentence about
    nothing at all ("Once I had a great deal of business..." in answer to "who
    was Ada Lovelace"). Presenting that as an answer is worse than admitting
    ignorance, so a factual question only accepts a reply that mentions the
    subject of the question.

    The bar is deliberately high: a false rejection costs an honest "I don't
    know" (or a web answer), while a false acceptance shows the user a
    confident fiction. It is high but not unreachable - the reply may phrase
    things differently ("boils" for "boiling"), it need not repeat the
    question's own instructions ("explain", "many") or generic head nouns
    ("point", "meaning"), and a concrete number counts as an answer on its own
    when the reply is still about the subject.
    """
    reply = (reply or "").strip()
    question = (question or "").strip()
    if not reply:
        return False
    if _HOWTO_RE.match(question):
        # "how do I ..." wants advice. A sentence that merely mentions the
        # subject is not advice, so the answer has to look like instructions.
        return _looks_like_instruction(reply)
    if not _FACTUAL_RE.match(question):
        # Not a factual question (a story, a greeting, creative writing):
        # there is no fact to check, but a topic-specific creative ask still
        # has to be about that topic ("a story about a robot" cannot be
        # answered with "a girl named Jessie"). Generic asks with no named
        # subject ("tell me a short story") are allowed through.
        creative_heads = {
            "tell", "write", "make", "give", "create", "compose", "say",
            "long", "short", "story", "poem", "haiku", "joke", "song",
            "about", "please", "something", "me", "for", "one",
        }
        qwords = {w for w in _WORD_RE.findall(question.lower())
                  if w not in STOPWORDS and w not in _SHAPE_WORDS
                  and w not in _GENERIC_HEADS and w not in creative_heads}
        if not qwords:
            return True
        qstems = {_stem(w) for w in qwords}
        rwords = {_stem(w) for w in _WORD_RE.findall(reply.lower())}
        needed = min(2, max(1, (len(qstems) + 1) // 2))
        return len(qstems & rwords) >= needed
    qwords = {w for w in _WORD_RE.findall(question.lower())
              if w not in STOPWORDS and w not in _SHAPE_WORDS
              and w not in _GENERIC_HEADS}
    if not qwords:
        return True
    rwords = {_stem(w) for w in _WORD_RE.findall(reply.lower())}
    qstems = {_stem(w) for w in qwords}
    if qstems.issubset(rwords):
        return True
    if _NUMBER_RE.search(reply):
        # A number is a concrete answer - "366 days", "100 degrees" - but only
        # if the reply is still talking about the subject. A stray number in a
        # sentence about something else is not an answer.
        if (_QUANTITY_RE.match(question) or _NUMBER_RE.search(question)
                or qstems & rwords):
            return True
    return False


def _prompt_question(prompt):
    """The most recent user line inside a formatted chat prompt."""
    found = re.findall(r"<\|user\|>\s*([^\n]*)", prompt)
    return found[-1].strip() if found else ""


def score_reply(text, question):
    """Rank a candidate reply by coherence, non-repetition and relevance.

    Used to pick the best of several samples, so the chatbot shows its most
    sensible attempt instead of whichever sample happened to come out first.
    """
    if not text or not looks_reasonable(text):
        return float("-inf")
    if not looks_relevant(text, question):
        # A fluent sentence that has nothing to do with the question is worse
        # than no answer at all, so it must never win the ranking.
        return float("-inf")
    words = text.split()
    score = 0.0
    if len(words) < 2:
        score -= 3.0
    score += min(len(words), 20) * 0.05            # mild taste for substance
    if text.strip()[-1:] in ".!?":
        score += 0.5                                # a completed sentence
    for n in (3, 4):                                # repeated n-grams are bad
        grams = [tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))]
        if grams:
            score -= (len(grams) - len(set(grams))) * 0.6
    q = {w for w in _WORD_RE.findall(question.lower()) if w not in STOPWORDS}
    r = set(_WORD_RE.findall(text.lower()))
    if q:
        score += 1.2 * len(q & r) / len(q)          # stay on topic
        if len(words) <= 3 and not (q & r):
            score -= 1.0
    return score


# ----------------------------------------------------------------------------
# Orchestration: decompose, self-consistency and a light verifier
# ----------------------------------------------------------------------------
# A model this small cannot reason on its own, so the surrounding code does the
# thinking. These helpers add three habits, all without retraining:
#   decompose()        split a compound request so each part can reach the right
#                      tool (brain / maths / knowledge base / web) on its own;
#   choose_consensus() when a question has a short, checkable answer, sample a
#                      few replies and keep the one the samples agree on;
#   critique()         a light verifier that flags incoherent, repetitive or
#                      arithmetically wrong replies so they can be ranked down.

# Separators that reliably mark two separate requests. A bare " and " is not
# enough (it appears inside single questions), so each split also needs a
# question word on the far side to justify it.
_SPLIT_RE = re.compile(
    r"\?\s+"
    r"|;\s+"
    r"|\s+and also\s+"
    r"|\s+also,?\s+(?=(?:what|how|who|when|where|which|why|calculate|convert|define|is|are|do|does)\b)"
    r"|\s+and\s+(?:then\s+)?(?=(?:what|how many|how much|who|when|where|which|why|calculate|convert|tell)\b)",
    re.IGNORECASE,
)
_QUESTION_WORDS = ("what", "how", "who", "when", "where", "which", "why",
                   "calculate", "convert", "define", "is", "are", "do", "does",
                   "can", "tell")


def decompose(text):
    """Split a compound request into its parts, or return [text] unchanged."""
    text = (text or "").strip()
    if len(text) < 12:
        return [text]
    parts = [p.strip(" \t\r\n,.;:?") for p in _SPLIT_RE.split(text)]
    parts = [p for p in parts if p]
    if not (2 <= len(parts) <= 4):
        return [text]
    # Every part must look like a request of its own; otherwise a single
    # sentence merely contained a matching separator.
    for part in parts:
        words = part.lower().split()
        if len(words) < 2:
            return [text]
        if not (any(w in _QUESTION_WORDS for w in words)
                or re.search(r"\d", part)
                or part.lower().startswith(("my ", "the ", "define"))):
            return [text]
    return parts


def merge_replies(parts, replies):
    """Join per-part answers into one reply, keeping the pairs legible."""
    pairs = [(p, r.strip()) for p, r in zip(parts, replies) if r and r.strip()]
    if not pairs:
        return ""
    if len(pairs) == 1:
        return pairs[0][1]

    def _end(r):
        return r if r[-1:] in ".!?" else r + "."

    if len(pairs) == 2:
        return f"{_end(pairs[0][1])} {_end(pairs[1][1])}"
    return "\n".join(f"{i + 1}. {_end(r)}" for i, (_, r) in enumerate(pairs))


def is_closed_form(text):
    """True when the answer is likely short and checkable (a number, a name...)."""
    low = (text or "").lower()
    if re.search(r"\d", low):
        return True
    if len(low.split()) > 14:
        return False
    return bool(re.match(
        r"^(what|who|when|where|which|how many|how much|how old|calculate|convert|define)\b",
        low,
    ))


def consensus_key(text):
    """A canonical form of a short answer, for majority voting.

    Numeric answers collapse to their value (so "8", "8.", "= 8" agree); text
    answers collapse to their content words.
    """
    t = (text or "").strip().lower()
    if not t:
        return ""
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    if len(nums) >= 2:
        return "nums:" + ",".join(f"{float(n):g}" for n in nums)
    if len(nums) == 1 and len(t.split()) <= 4:
        try:
            return f"n:{float(nums[0]):g}"
        except ValueError:
            pass
    words = re.findall(r"[a-z']+", t)
    stop = {"the", "a", "an", "is", "are", "was", "were", "it", "of", "to",
            "in", "on", "and", "that", "this"}
    return " ".join(w for w in words if w not in stop)[:80]


def critique(question, reply):
    """Return a list of problems with `reply` (empty means it looks sound).

    Deliberately light: it only catches things a small model actually does -
    empty or looping output, repeated n-grams, and visibly wrong arithmetic.
    """
    text = (reply or "").strip()
    if not looks_reasonable(text):
        return ["not coherent"]
    issues = []
    words = text.split()
    for n in (3, 4):
        grams = [tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))]
        if grams and len(set(grams)) <= len(grams) / 3:
            issues.append("repetitive")
            break
    # Recompute any "a op b = c" the model wrote.
    for m in re.finditer(
        r"(-?\d+(?:\.\d+)?)\s*([+\-*/^%×÷])\s*(-?\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)",
        text,
    ):
        a, op, b, c = (float(m.group(1)), m.group(2), float(m.group(3)),
                       float(m.group(4)))
        op = {"×": "*", "÷": "/"}.get(op, op)
        try:
            if op == "+":
                expected = a + b
            elif op == "-":
                expected = a - b
            elif op == "*":
                expected = a * b
            elif op == "/":
                expected = a / b if b else None
            elif op == "^":
                expected = a ** b
            else:
                expected = a % b if b else None
        except (ZeroDivisionError, OverflowError, ValueError):
            continue
        if expected is None:
            continue
        # A negative base with a fractional exponent yields a complex number,
        # which cannot be formatted as a float (and would crash this verifier).
        if isinstance(expected, complex) or not math.isfinite(expected):
            continue
        if abs(expected - c) > 1e-6:
            issues.append(f"arithmetic: {a:g}{op}{b:g} is {expected:g}, not {c:g}")
    return issues


def choose_consensus(candidates, question):
    """Pick the reply the samples agree on, breaking ties by quality.

    For open-ended questions agreement is rare, so this degenerates to picking
    the highest-scoring sample; for short, checkable answers it acts like a
    majority vote, which filters out one-off mistakes.
    """
    candidates = [c for c in candidates if c and c.strip()]
    if not candidates:
        return None
    # Off-topic samples are dropped before the vote: a group of two fluent
    # but irrelevant replies must not outvote one relevant reply just by
    # being more numerous. If none of them is on topic, there is no answer.
    relevant = [c for c in candidates if looks_relevant(c, question)]
    if not relevant:
        return None
    candidates = relevant
    groups = {}
    for c in candidates:
        groups.setdefault(consensus_key(c), []).append(c)

    def member_score(c):
        return score_reply(c, question) - 1.5 * len(critique(question, c))

    def group_rank(item):
        _, members = item
        return (len(members), max(member_score(m) for m in members))

    _, members = max(groups.items(), key=group_rank)
    return max(members, key=member_score)


def clean_generated(full_text, prompt):
    """Keep only what the model produced after 'A:' and stop at the next 'Q:'."""
    body = full_text[len(prompt):] if full_text.startswith(prompt) else full_text
    for stop in ("\nQ:", "Q:", "\n\n"):
        if stop in body:
            body = body.split(stop)[0]
    body = body.strip()
    return body if len(body) >= 2 else None


# ----------------------------------------------------------------------------
# Optional token-level LM fallback (trained by train_lm.py)
# ----------------------------------------------------------------------------


class TokenLMFallback:
    """The stronger fallback: a BPE-token GPT trained on TinyStories + dialogue.

    If `ckpt_lm.pt` and `data/tokenizer.json` exist the chatbot uses this
    instead of the tiny character model, because it produces far more coherent
    sentences.
    """

    def __init__(self, ckpt_path, tokenizer_path, device="auto"):
        import torch
        from model import GPT, GPTConfig
        from bpe import BPETokenizer

        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        config = GPTConfig(**ckpt["config"])
        self.model = GPT(config).to(device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.tokenizer = BPETokenizer.load(tokenizer_path)
        self.eos = self.tokenizer.eos_id
        # Optional MetricsLogger, attached by the Chatbot when telemetry is on.
        self.logger = None

    def candidates(self, prompt, count=1, max_tokens=96, temperature=0.8,
                   top_k=40, top_p=0.95, repetition_penalty=1.15,
                   no_repeat_ngram_size=3, on_text=None, should_stop=None):
        """Draw `count` independent samples of the same prompt.

        Returned in the order drawn (not ranked), so the caller can apply its
        own selection - e.g. majority voting across the samples. `on_text`
        streams the first candidate's growing text; `should_stop` cuts
        generation short at the next token boundary.
        """
        ids = self.tokenizer.encode(prompt)
        # Never let the prompt itself exceed the model's context window. The
        # floor keeps this sane when max_tokens is larger than the window.
        limit = max(1, self.model.config.block_size - max_tokens)
        if len(ids) > limit:
            ids = ids[-limit:]
        out = []
        for attempt in range(max(1, count)):
            if should_stop is not None and should_stop():
                break
            temp = temperature * (1.0 + 0.12 * attempt)
            text = self._sample(
                ids, max_tokens, temp, top_k, top_p,
                repetition_penalty, no_repeat_ngram_size,
                on_text=on_text if attempt == 0 else None,
                should_stop=should_stop)
            if text:
                out.append(text)
        return out

    def reply(self, prompt, max_tokens=96, temperature=0.8, top_k=40, top_p=0.95,
              repetition_penalty=1.15, no_repeat_ngram_size=3, candidates=1,
              on_text=None, should_stop=None):
        """Answer a full, already-formatted chat prompt (see chat_format).

        When `candidates` > 1, several samples are drawn at slightly different
        temperatures and the best one is chosen by `score_reply`, which favours
        coherent, non-repetitive, on-topic text.
        """
        question = _prompt_question(prompt)
        best, best_score = None, float("-inf")
        for text in self.candidates(prompt, candidates, max_tokens, temperature,
                                    top_k, top_p, repetition_penalty,
                                    no_repeat_ngram_size,
                                    on_text=on_text, should_stop=should_stop):
            # A reasoning model emits `<think> steps </think> answer`. Strip the
            # block before scoring, or _MARKUP_RE in looks_reasonable rejects
            # every candidate and the genuine answer is thrown away.
            _, clean = strip_thinking(text)
            rank = score_reply(clean, question)
            if best is None or rank > best_score:
                best, best_score = text, rank
        return best or ""

    def _sample(self, ids, max_tokens, temperature, top_k, top_p,
                repetition_penalty, no_repeat_ngram_size,
                on_text=None, should_stop=None):
        torch = self.torch
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        timings = []
        generated_so_far = []

        def clean_partial(tokens):
            text = self.tokenizer.decode(tokens)
            text = strip_reply(text)
            text = text.split("\n\n")[0]
            return text.replace("\ufffd", "").strip()

        def on_token(tok_id):
            if on_text is None:
                return
            generated_so_far.append(tok_id)
            try:
                on_text(clean_partial(generated_so_far))
            except Exception:
                pass

        with torch.no_grad():
            out = self.model.generate(
                idx, max_new_tokens=max_tokens, temperature=temperature,
                top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size, eos_id=self.eos,
                timings=timings, on_token=on_token, should_stop=should_stop,
            )
        generated = out[0].tolist()[len(ids):]
        stopped_eos = self.eos in generated
        if stopped_eos:
            generated = generated[:generated.index(self.eos)]
        self._log_generation(ids, generated, timings, stopped_eos, max_tokens,
                             temperature, top_k, top_p, repetition_penalty)
        text = self.tokenizer.decode(generated)
        text = strip_reply(text)              # stop at the next role marker
        # A blank line usually means the model drifted into a new document.
        text = text.split("\n\n")[0]
        # Byte-level models can emit invalid UTF-8; drop the replacement glyphs
        # rather than show (or crash printing) them.
        text = text.replace("\ufffd", "").strip()
        return text or None

    def _log_generation(self, ids, generated, timings, stopped_eos, max_tokens,
                        temperature, top_k, top_p, repetition_penalty):
        """Record this generation for the live monitor (never breaks chat)."""
        if self.logger is None:
            return
        try:
            cfg = self.model.config
            head_dim = cfg.n_embd // cfg.n_head
            # fp32 at inference; K and V, per layer, per kv head, per element.
            bytes_per_token = 2 * cfg.n_layer * cfg.n_kv_head * head_dim * 4
            seq_len = len(ids) + len(generated)
            decode_ms = sum(timings[1:])
            self.logger.log_generation(
                prompt_tokens=len(ids),
                generated_tokens=len(generated),
                max_seq_len=cfg.block_size,
                kv_enabled=True,
                kv_bytes_per_token=bytes_per_token,
                kv_cache_mb=round(bytes_per_token * seq_len / 1e6, 3),
                kv_seq_len=seq_len,
                ttft_ms=round(timings[0], 2) if timings else None,
                inter_token_ms=[round(t, 2) for t in timings[1:]],
                prefill_tps=(round(1000.0 * len(ids) / timings[0], 1)
                             if timings and timings[0] > 0 else None),
                decode_tps=(round(1000.0 * max(1, len(generated) - 1) / decode_ms, 1)
                            if decode_ms > 0 else None),
                stop_reason="eos" if stopped_eos else "max_new_tokens",
                temperature=temperature, top_k=top_k, top_p=top_p,
                repetition_penalty=repetition_penalty,
                unique_ratio=(round(len(set(generated)) / len(generated), 4)
                              if generated else None),
            )
        except Exception:
            pass


# ----------------------------------------------------------------------------
# tiny typo tolerance
# ----------------------------------------------------------------------------

# Everyday words the local knowledge base may not mention but which are far
# more likely to be intended than typed: fold targets so "biscuuit" and
# "recepie" become "biscuit" / "recipe" before any layer runs.
_COMMON_WORDS = frozenset("""
the be to of and a in that have i it for not on with he as you do at this but
his by from they we say her she or an will my one all would there their what
so up out if about who get which go me when make can like time no just him
know take people into year your good some could them see other than then now
look only come its over think also back after use two how our work first well
way even new want because any these give day most us is was are were said
there make cook bake recipe need cup cups spoon spoons tablespoon tablespoons
teaspoon teaspoons water flour sugar butter milk egg eggs cream mix mixing
bowl oven pan pot heat stove simmer boil fry roast grill chop slice dice peel
cut stir whisk blend add pour serve dish food fruit bread biscuit biscuit
pancake pancakes cake cookie cookies smoothie juice coffee tea drink rice pasta
noodles soup salad meat chicken beef pork fish potato potatoes cheese yogurt
salt pepper oil vinegar honey spice herb lemon orange apple banana strawberry
minutes temperature preheat degrees medium high low rest stove taste warm
""".split())


def fold_typos(text, known):
    """Fold a misspelled word to its single close known neighbour.

    Only single-character edits are considered - one deletion or one adjacent
    transposition ("biscuuit" -> "biscuit", "teh" -> "the") - and it only fires
    when exactly one known word is reachable, so proper nouns and
    correctly-spelled words are never touched.
    Returns (corrected_text, was_changed).

    The word pattern is case-insensitive on purpose. With a lower-case-only
    pattern, the engine cannot start a match on a capital letter, so it starts
    one on the *tail* of the word instead: "France" is seen as "rance", which
    is one deletion away from "race" - and the word becomes "Frace". Matching
    whole words, whatever their case, keeps capitalised words intact.
    """
    def fix(m):
        word = m.group(0)
        low = word.lower()
        if len(low) < 3 or low in known:
            return word
        variants = {low[:i] + low[i + 1:] for i in range(len(low))}
        variants |= {low[:i] + low[i + 1] + low[i] + low[i + 2:]
                     for i in range(len(low) - 1) if low[i] != low[i + 1]}
        # Never fold a 4+ letter word down to three letters ("then" must not
        # become "the"); a three-letter word may still be fixed to three.
        floor = min(4, len(low))
        hits = {c for c in variants if c in known and len(c) >= floor}
        if len(hits) == 1:
            cand = next(iter(hits))
            if word.isupper():
                return cand.upper()
            if word[:1].isupper():
                return cand.capitalize()
            return cand
        return word

    corrected = re.sub(r"[a-z0-9']+", fix, text, flags=re.IGNORECASE)
    return corrected, corrected != text


# ----------------------------------------------------------------------------
# The chatbot
# ----------------------------------------------------------------------------


class Chatbot:
    def __init__(
        self,
        knowledge_path,
        ckpt_path=None,
        token_ckpt=None,
        use_gpt=True,
        use_brain=True,
        word_threshold=0.70,
        phrase_threshold=0.80,
        coverage_threshold=0.66,
        device="auto",
        memory_path=None,
        max_history_turns=8,
        best_of=2,
        allow_web=False,
        web_provider="auto",
        consistency=True,
        telemetry_path=None,
        max_tokens=160,
    ):
        entries = load_knowledge(knowledge_path)
        self.retriever = TfidfRetriever(entries)
        # Word bank for tiny typo tolerance: everything the local knowledge
        # base mentions plus the everyday words above, so misspellings can be
        # folded to the intended word before retrieval or a web search runs.
        known = set(_COMMON_WORDS)
        for _e in entries:
            if isinstance(_e, dict):
                for _key in ("q", "a"):
                    _text = _e.get(_key)
                    if isinstance(_text, str):
                        known.update(re.findall(r"[a-z0-9]+", _text.lower()))
                    elif isinstance(_text, (list, tuple)):
                        for _t in _text:
                            if isinstance(_t, str):
                                known.update(re.findall(r"[a-z0-9]+", _t.lower()))
        self.known_words = frozenset(known)

        # Web lookup is off unless explicitly switched on, and it needs the
        # optional module to be importable. When off, nothing here touches the
        # network and the chatbot is exactly the offline assistant it was.
        self.allow_web = bool(allow_web) and web_search is not None
        self.web_provider = web_provider

        if use_brain and Brain is not None:
            kwargs = {"allow_web": self.allow_web}
            if memory_path is not None:
                kwargs["memory_path"] = memory_path
            self.brain = Brain(**kwargs)
        else:
            self.brain = None
        self.last_trace = []

        # Per-session conversation history, so the model can follow a thread
        # instead of treating every message as the first thing it has ever seen.
        self.histories = {}
        self.max_history_turns = max_history_turns
        # Attachments shared in this session (text files extracted on upload).
        # Kept in memory only, for the lifetime of the server process.
        self.attachments = {}
        self._max_attachments_per_session = 8
        self._max_file_bytes = 4 * 1024 * 1024   # 4 MB per upload
        self._max_text_chars = 2_000_000          # text kept per file
        self._max_att_context_chars = 2500        # context fed to the model
        # Sessions are never explicitly deleted by the HTTP API's callers, so a
        # long-lived server would otherwise keep every conversation ever seen.
        self._max_sessions = 128
        # Cached TF-IDF indexes over the attached files (rebuilt only when the
        # session's attachment list changes - it used to be rebuilt per message).
        self._att_index = {}

        # How many samples the language layer draws before keeping the best.
        self.best_of = max(1, int(best_of))
        # When on, short checkable answers are sampled a few times and the one
        # the samples agree on wins (majority vote), and the light verifier in
        # `critique` ranks the rest down.
        self.consistency = bool(consistency)
        # Generation profile for the language layer; "precise", "balanced" or
        # "creative" trade determinism for variety. See MODES below.
        self.mode = "balanced"
        # The v2 reasoning model emits `<think> steps </think> answer`, so it
        # needs room for both the visible reasoning and the final reply.
        self.max_tokens = max(8, int(max_tokens))

        # A retrieval is accepted only when the content-word score is high, or
        # when the whole phrase closely resembles a known question (covers short
        # greetings that contain no content words, and small typos).
        self.word_threshold = word_threshold
        self.phrase_threshold = phrase_threshold
        self.coverage_threshold = coverage_threshold

        self.fallback = None
        if use_gpt and ckpt_path and os.path.exists(ckpt_path):
            try:
                self.fallback = FallbackModel(ckpt_path, device=device)
            except Exception as exc:  # never let the fallback break the bot
                print(f"(fallback model unavailable: {exc})")

        # Prefer the best-validation final checkpoint (step 1000: val 3.1615,
        # code 35/40, everyday 14/40, exact 38/100 on eval_v2) over the
        # schedule-complete step 2100 (val 3.1745, code 33/40, exact 39/100),
        # then fall back down the trained tiers. Verify each load so a corrupt
        # or mid-write checkpoint is skipped instead of crashing startup.
        self.token_fallback = None
        self.token_ckpt_path = None
        token_tok = os.path.join(HERE, "data", "tokenizer.json")
        if token_ckpt is None:
            for candidate in ("ckpt_v2_final.pt.best", "ckpt_v2_final.pt",
                              "ckpt_v2_think.pt", "ckpt_v2_sft.pt",
                              "ckpt_v2.pt", "ckpt_lm.pt"):
                path = os.path.join(HERE, candidate)
                if os.path.exists(path):
                    # Never let a mid-write / corrupt .pt crash startup. The
                    # load is verified once here by TokenLMFallback before
                    # the candidate is returned, but keep the exact file as a
                    # backup so a corrupt newest tier falls through safely.
                    if ".corrupt" in candidate:
                        continue
                    token_ckpt = path
                    break
        if use_gpt and token_ckpt and os.path.exists(token_ckpt) and os.path.exists(token_tok):
            try:
                import torch
                probe = torch.load(token_ckpt, map_location="cpu", weights_only=False)
                if "model" not in probe or "config" not in probe:
                    raise RuntimeError("not a token GPT checkpoint")
                self.token_fallback = TokenLMFallback(token_ckpt, token_tok, device=device)
                self.token_ckpt_path = token_ckpt
            except Exception as exc:
                print(f"(token model unavailable: {exc})")
                # The newest candidate may be mid-write or corrupt after a
                # server restart; fall back to the next healthy checkpoint.
                for candidate in ("ckpt_v2_sft.pt", "ckpt_v2.pt", "ckpt_lm.pt"):
                    path = os.path.join(HERE, candidate)
                    if not os.path.exists(path):
                        continue
                    try:
                        import torch
                        torch.load(path, map_location="cpu", weights_only=False)
                        self.token_fallback = TokenLMFallback(path, token_tok, device=device)
                        self.token_ckpt_path = path
                        break
                    except Exception:
                        continue

        # Optional live telemetry for the monitor dashboards. The writer is
        # asynchronous and the event carries only CPU-side numbers, so this
        # never slows a reply and never allocates GPU memory.
        self.metrics = None
        if telemetry_path:
            try:
                from telemetry import MetricsLogger

                meta = {}
                if self.token_fallback is not None:
                    cfg = self.token_fallback.model.config
                    meta = {
                        "name": "local-gpt",
                        "n_layers": cfg.n_layer, "n_heads": cfg.n_head,
                        "n_kv_heads": cfg.n_kv_head,
                        "head_dim": cfg.n_embd // cfg.n_head,
                        "d_model": cfg.n_embd, "vocab_size": cfg.vocab_size,
                        "max_seq_len": cfg.block_size,
                        "params": self.token_fallback.model.num_params(),
                        "device": str(self.token_fallback.device),
                        "dtype": "fp32", "dtype_bytes": 4,
                        "tied_embeddings": True,
                    }
                self.metrics = MetricsLogger(telemetry_path, model=meta)
                if self.token_fallback is not None:
                    self.token_fallback.logger = self.metrics
            except Exception as exc:
                self.metrics = None
                print(f"(telemetry unavailable: {exc})")

    def close(self):
        """Flush and stop the telemetry writer (call on shutdown)."""
        if self.metrics is not None:
            try:
                self.metrics.close()
            except Exception:
                pass
            self.metrics = None

    # Intents where the brain's answer should beat the knowledge base, because
    # only the brain can do them (memory, grammar, maths, multi-hop reasoning).
    BRAIN_PRIORITY = {
        "remember", "recall", "grammar_correct", "grammar_tense",
        "calculate", "graph_path", "acknowledge", "capabilities",
        "datetime", "convert", "number", "list", "text", "graph_isa",
        "skill",
        # The extra deterministic tools (statistics, date maths, number
        # bases, string shaping, series, ratios, sequence completion,
        # clock maths and unit logic).
        "series", "dates", "base", "textstats", "strings", "stats", "ratio",
        "sequence", "clock", "unitlogic",
    }

    # Decoding presets for the language layer. The from-scratch reasoning model
    # is only 15.8M parameters, so high temperatures and n-gram blocking break
    # its `<think> ... </think>` format (a blocked `</think>` tag derails the
    # whole reply). Keep sampling conservative and let the curated code/retrieval
    # layers carry the exact work.
    MODES = {
        "precise": {"temperature": 0.1, "top_k": 4, "top_p": 0.90,
                    "repetition_penalty": 1.05, "samples": 4},
        "balanced": {"temperature": 0.25, "top_k": 10, "top_p": 0.92,
                     "repetition_penalty": 1.05, "samples": 2},
        "creative": {"temperature": 0.55, "top_k": 30, "top_p": 0.95,
                     "repetition_penalty": 1.02, "samples": 3},
    }
    # 3-gram blocking corrupts the closing `</think>` tag on the tiny model.
    NO_REPEAT_NGRAM = 0

    def set_mode(self, mode):
        """Switch the generation preset; unknown names fall back to balanced."""
        self.mode = mode if mode in self.MODES else "balanced"
        return self.mode

    # -- conversation history ---------------------------------------------

    def _grounding_for(self, message, probe):
        """Retrieve local knowledge that answers this message, for RAG.

        Returns a short '[sources]' block the language layer can be grounded
        in, or "" when retrieval has nothing relevant. Only entries that pass
        the same thresholds the answering retriever uses are included, so the
        model is never fed a wrong-but-similar fact.
        """
        if self.retriever is None:
            return ""
        try:
            result = self.retriever.query(probe)
            if result is None or result[0] is None:
                return ""
            i, combined, ws, cov = result
            if cov < self.coverage_threshold or ws < self.word_threshold:
                return ""
            entry = self.retriever.entries[i]
            answer = str(entry.get("a", "")).strip()
            question = str((entry.get("q") or [""])[0])
            if not answer:
                return ""
            if len(answer) > 400:
                answer = answer[:397] + "..."
            return "[You may use this local note if it answers the " \
                   "question. Do not invent beyond it.]\n" + \
                   f"Q: {question}\nA: {answer}\n\n"
        except Exception:
            return ""

    def _prompt_for(self, session, message, probe=None):
        history = self.histories.get(session, [])
        prompt = format_prompt(history, message)
        if probe and self.token_fallback is not None:
            ground = self._grounding_for(message, probe)
            if ground:
                tok = self.token_fallback.tokenizer
                limit = self.token_fallback.model.config.block_size - 96
                # Keep the newest turns; the grounding block goes last so it
                # sits closest to the answer being generated.
                while len(history) > 2 and len(tok.encode(prompt)) + len(tok.encode(ground)) > limit:
                    history = history[2:]
                    prompt = format_prompt(history, message)
                prompt = ground + prompt
        return prompt

    def _record(self, session, user_message, reply):
        history = self.histories.setdefault(session, [])
        history.append(("user", user_message))
        history.append(("assistant", reply))
        # Cap by turns (each turn is two entries), then by tokens so the prompt
        # always fits the context and always starts on a user turn.
        history = history[-(2 * self.max_history_turns):]
        if self.token_fallback is not None:
            tok = self.token_fallback.tokenizer
            limit = self.token_fallback.model.config.block_size - 128
            while len(history) > 2 and len(tok.encode(format_prompt(history, ""))) > limit:
                history = history[2:]
        self.histories[session] = history
        self._trim_sessions(session)

    def _trim_sessions(self, keep):
        """Drop the oldest idle sessions so a long-lived server stays bounded.

        Insertion order is the "age" of a session (a dict keeps its position on
        update), and the session handling the current message is never dropped.
        """
        for store in (self.histories, self.attachments, self._att_index):
            if len(store) <= self._max_sessions:
                continue
            for key in list(store):
                if key == keep:
                    continue
                del store[key]
                if len(store) <= self._max_sessions:
                    break

    def reset(self, session="default"):
        """Forget the conversation so far (memory and knowledge are untouched)."""
        self.histories.pop(session, None)
        self.attachments.pop(session, None)
        self._att_index.pop(session, None)
        return "Started a new conversation."

    # -- attachments ----------------------------------------------------------

    def _store_attachments(self, session, attachments):
        """Keep uploaded files for this session so follow-ups can reference them.

        ``attachments`` is a list of dicts with ``name`` and ``data`` (bytes).
        Returns a list of dicts with ``name``, ``text`` (or ``None``), ``size``.
        """
        stored = self.attachments.setdefault(session, [])
        kept = []
        for att in (attachments or []):
            name = str(att.get("name") or "uploaded file")
            data = att.get("data") or b""
            size = len(data)                       # the real size, before any cap
            if len(data) > self._max_file_bytes:
                data = data[: self._max_file_bytes]
            text, _ = _extract_text(name, data, max_chars=self._max_text_chars)
            entry = {"name": name, "text": text, "size": size, "ts": time.time()}
            if text is None:
                # Keep the raw bytes of a binary/unreadable file so an archive
                # export can include the file instead of an empty placeholder.
                entry["raw"] = data
            kept.append(entry)
            stored.append(entry)
        # Cap per-session storage, dropping the oldest.
        if len(stored) > self._max_attachments_per_session:
            del stored[: len(stored) - self._max_attachments_per_session]
        self._trim_sessions(session)
        return kept

    def _attachment_index(self, session, kind):
        """Cached TF-IDF index over this session's attached text.

        ``kind`` is "paragraph" (chunks for direct Q&A) or "sliding"
        (overlapping windows for the richer attachment questions). The
        attachment list only changes on upload or reset, so rebuilding the
        whole index for every message was wasted work.
        """
        attachments = self.attachments.get(session) or []
        stamp = (kind,) + tuple(
            (att.get("ts"), att.get("name"), len(att.get("text") or ""))
            for att in attachments)
        cached = self._att_index.get(session)
        if cached and cached[0] == stamp:
            return cached[1], cached[2]
        entries = []
        for att in attachments:
            text = att.get("text")
            if not text:
                continue
            name = att.get("name", "attachment")
            chunks = (_chunk_text(text) if kind == "paragraph"
                      else _chunk_sliding(text))
            for chunk in chunks:
                entries.append({"q": [chunk], "a": chunk, "name": name})
        if not entries:
            return None, None
        retriever = TfidfRetriever(entries)
        self._att_index[session] = (stamp, retriever, entries)
        return retriever, entries

    def _attachment_answer(self, message, session):
        """Try to answer from the text files attached to this session.

        Returns ``(reply, source_tag)`` or ``None`` when nothing matches well
        enough to trust.
        """
        if not (self.attachments.get(session) or []):
            return None
        retriever, entries = self._attachment_index(session, "paragraph")
        if retriever is None:
            return None
        index, combined, word_score, cov = retriever.query(message)
        if (
            index is not None
            and word_score >= 0.12
            and cov >= 0.5
        ):
            entry = entries[index]
            excerpt = entry["a"]
            if len(excerpt) > 700:
                excerpt = excerpt[:700].rsplit(" ", 1)[0] + "..."
            return (
                f"From the attached file '{entry['name']}':\n\n{excerpt}",
                f"attachment ({entry['name']})",
            )
        return None

    # -- reading attachments on sight ----------------------------------------

    _MC_VERSION_RE = re.compile(r"Loading Minecraft (\d+(?:\.\d+)+)")
    _FABRIC_LOADER_RE = re.compile(r"Fabric Loader (\d+(?:\.\d+(?:\.\d+)*)?)")
    _MODS_COUNT_RE = re.compile(r"Loading (\d+) mods:")
    _CPU_RE = re.compile(r"CPU: (.+)")
    _GPU_RE = re.compile(r"GPU: (.+)")
    _SERVER_RE = re.compile(r"Connecting to ([^,]+),\s*(\d+)")
    _ERROR_RE = re.compile(r"\[(?:ERROR|FATAL|CRITICAL)\]")
    _WARN_RE = re.compile(r"\[WARN(?:ING)?\]")
    # Minecraft boot / crash signals, so questions like "did it boot correctly?"
    # get a real yes/no answer instead of a raw log paste.
    _BOOT_OK_RE = re.compile(
        r"(connecting to|setting user:|sound engine started|open gl|gl#|"
        r"minecraft:#|loaded configuration|vanilla bootstrap|"
        r"initializing|completed loading|ready to play)",
        re.IGNORECASE,
    )
    _BOOT_CRASH_RE = re.compile(
        r"(fatal|crashreport|outofmemoryerror|unexpected exception|"
        r"java.lang.reflect|access violation|segmentation fault)",
        re.IGNORECASE,
    )
    _BOOT_STUCK_RE = re.compile(
        r"(loading minecraft|initializing|loading 123 mods|loading \d+ mods)",
        re.IGNORECASE,
    )

    def _detect_file_type(self, text):
        """Classify an attached file's text so the summary matches what it is."""
        if not text:
            return "text"
        low = text.lower()
        if "loading minecraft" in low and ("fabric loader" in low or "forge" in low):
            return "minecraft_log"
        if "[main/info]" in low or "[render thread/info]" in low:
            return "game_log"
        if any(k in low for k in ("def ", "import ", "class ", "function ", "console.log")):
            return "source_code"
        if text.count("\n") > 3 and any(k in low for k in ("[error]", "[warn]", "exception", "traceback")):
            return "generic_log"
        return "text"

    def _first_nonblank_lines(self, text, n=6):
        out = []
        for line in text.splitlines():
            if line.strip():
                out.append(line.rstrip())
                if len(out) >= n:
                    break
        return out

    def _summarize_minecraft_log(self, name, text):
        if not text:
            return f"**{name}** — Minecraft log (empty)"
        m_ver = self._MC_VERSION_RE.search(text)
        f_loader = self._FABRIC_LOADER_RE.search(text)
        m_mods = self._MODS_COUNT_RE.search(text)
        cpu = self._CPU_RE.search(text)
        gpu = self._GPU_RE.search(text)
        server = self._SERVER_RE.search(text)
        errors = len(self._ERROR_RE.findall(text))
        warns = len(self._WARN_RE.findall(text))

        first = self._first_nonblank_lines(text, 1)
        bullets = [f"**{name}** — Minecraft log ({first[0] if first else ''})"]
        if m_ver:
            bullets.append(f"- Minecraft {m_ver.group(1)}")
        if f_loader:
            bullets.append(f"- Fabric Loader {f_loader.group(1)}")
        if m_mods:
            bullets.append(f"- {m_mods.group(1)} mods loaded")
        if cpu:
            bullets.append(f"- CPU: {cpu.group(1)}")
        if gpu:
            bullets.append(f"- GPU: {gpu.group(1)}")
        if server:
            bullets.append(f"- Connected to {server.group(1)}:{server.group(2)}")
        if errors or warns:
            bullets.append(f"- {errors} error(s), {warns} warning(s) logged")
        # Last chat/system line for context.
        chat = [l for l in text.splitlines() if "[System] [CHAT]" in l]
        if chat:
            bullets.append(f"- Last chat: {chat[-1][:120]}")
        return "\n".join(bullets)

    def _summarize_generic(self, name, text, ftype):
        bullets = [f"**{name}** — {ftype.replace('_', ' ').title()} ({len(text.splitlines())} lines)"]
        first = self._first_nonblank_lines(text, 4)
        for line in first:
            bullets.append(f"- {line[:140]}")
        return "\n".join(bullets)

    def _summarize_attachment(self, name, text):
        ftype = self._detect_file_type(text)
        if ftype == "minecraft_log":
            return self._summarize_minecraft_log(name, text)
        return self._summarize_generic(name, text, ftype)

    # -- Minecraft boot analysis -------------------------------------------

    @staticmethod
    def _detect_boot_question(message):
        """True when the user is asking whether the game/client booted."""
        low = (message or "").lower()
        triggers = (
            "boot", "start", "launch", "load", "correctly", "successfully",
            "did it", "does it work", "working", "running", "stuck", "hang",
            "freeze",
        )
        return any(t in low for t in triggers)

    @staticmethod
    def _detect_crash_question(message):
        """True when the user is specifically asking whether it crashed."""
        low = (message or "").lower()
        return any(t in low for t in ("crash", "fatal", "broken", "fail",
                                      "did it crash", "why did it", "stopped working"))

    def _analyze_minecraft_boot(self, text):
        """Return (booted, verdict, details) for a Minecraft log.

        ``booted`` is True/False/None (None = can't tell), ``verdict`` is a
        plain-language sentence, and ``details`` lists the evidence found.
        """
        if not text:
            return None, "Unclear — the attached file is empty.", []
        low = text.lower()
        details = []
        crashes = self._BOOT_CRASH_RE.findall(text)
        ok_marks = self._BOOT_OK_RE.findall(text)

        if crashes:
            details.append(f"{len(crashes)} crash/fatal line(s)")
        if ok_marks:
            details.append(f"{len(ok_marks)} boot-progress line(s) (e.g. server connect / sound / OpenGL)")

        booted = None
        if crashes:
            booted = False
            verdict = f"No — it did not boot cleanly ({len(crashes)} crash/fatal line(s))."
        elif any(k in low for k in ("connecting to", "setting user:", "sound engine started")):
            booted = True
            verdict = "Yes — it booted and reached the game/server."
        elif any(k in low for k in ("loading minecraft", "initializing", "loading mods")):
            booted = False
            verdict = "Not yet — it's still loading (stuck in startup, no server connection yet)."
        else:
            verdict = "Unclear — I couldn't find a definite boot or crash signal."

        return booted, verdict, details

    def _summarize_attachments(self, session):
        """Read every attached text file in `session` and return one summary string.

        Called the moment files land so the user sees them understood on sight.
        A single bad file never breaks the whole summary.
        """
        attachments = self.attachments.get(session) or []
        text_attachments = [a for a in attachments if a.get("text")]
        if not text_attachments:
            return None
        parts = []
        for att in text_attachments:
            try:
                parts.append(
                    self._summarize_attachment(
                        att.get("name", "attachment"), att["text"]
                    )
                )
            except Exception:   # one bad file must not hide the others
                parts.append(f"**{att.get('name', 'attachment')}** — could not read")
        header = f"I've read {len(parts)} attached file{'s' if len(parts) > 1 else ''}:\n\n"
        return header + "\n\n".join(parts)

    def _answer_attachment_question(self, message, session):
        """Answer a question from attached file text, with generous context.

        Boot/start/crash questions about a Minecraft log get a real yes/no
        verdict with evidence instead of a raw log paste.
        A bad attachment never breaks the answer.
        """
        try:
            return self._answer_attachment_question_unsafe(message, session)
        except Exception:
            # Never let an attachment crash the reply.
            return None

    def _answer_attachment_question_unsafe(self, message, session):
        """Inner helper: may raise, caller catches."""
        attachments = self.attachments.get(session) or []
        if not attachments:
            return None

        # Boot/start/crash questions: answer with an analyzed verdict, not a
        # raw log dump.
        if self._detect_boot_question(message):
            for att in attachments:
                text = att.get("text")
                if not text:
                    continue
                if self._detect_file_type(text) == "minecraft_log":
                    crashes = len(self._BOOT_CRASH_RE.findall(text))
                    if self._detect_crash_question(message):
                        if crashes:
                            return (
                                f"From the attached Minecraft log:\n\n"
                                f"Yes — it crashed ({crashes} crash/fatal line(s)).",
                                f"attachment crash-analysis ({att.get('name', 'attachment')})",
                            )
                        return (
                            "From the attached Minecraft log:\n\n"
                            "No — no crash or fatal lines were found in the log.",
                            f"attachment crash-analysis ({att.get('name', 'attachment')})",
                        )
                    booted, verdict, details = self._analyze_minecraft_boot(text)
                    extra = ""
                    if details:
                        extra = " (" + "; ".join(details) + ")"
                    return (
                        f"From the attached Minecraft log:\n\n{verdict}{extra}",
                        f"attachment boot-analysis ({att.get('name', 'attachment')})",
                    )
            # Boot question but no minecraft log: fall through to retrieval.

        retriever, entries = self._attachment_index(session, "sliding")
        if retriever is None:
            return None
        index, combined, word_score, cov = retriever.query(message)
        if index is not None and cov >= 0.33:
            entry = entries[index]
            excerpt = entry["a"]
            if len(excerpt) > 1200:
                excerpt = excerpt[:1200].rsplit(" ", 1)[0] + "..."
            return (
                f"From the attached file '{entry['name']}':\n\n{excerpt}",
                f"attachment ({entry['name']})",
            )
        return None

    # -- export (zip / tar) ---------------------------------------------------

    @staticmethod
    def _archive_name(prefix, name, suffix=""):
        """One safe archive entry name.

        Strips path separators and control characters (an uploaded filename must
        never escape the extraction directory) and shortens the result so it
        still fits the TAR writer's 100-byte ustar name field.
        """
        clean = re.sub(r"[\\/\x00-\x1f]+", "_", str(name or "file")).strip() or "file"
        while len((prefix + clean + suffix).encode("utf-8")) > 96 and len(clean) > 1:
            clean = clean[:-1]
        return prefix + clean + suffix

    def export_session(self, session="default", format="zip"):
        """Build an archive of one session: every message plus any attachments
        shared in it.

        Returns ``(filename, mime_type, archive_bytes)`` or ``None`` when the
        session does not exist or archiving is unavailable. Everything is
        written by :mod:`archive` (hand-built ZIP/TAR), nothing is streamed
        anywhere.
        """
        if package is None:
            return None
        history = self.histories.get(session)
        if not history:
            return None
        files = {}
        lines = [f"local-gpt conversation export — session {session}"]
        lines.append(f"exported: {datetime.now().isoformat()}")
        lines.append("=" * 60)
        for i, (role, text) in enumerate(history):
            lines.append("")
            lines.append(f"[{i}] {role.upper()}")
            lines.append("-" * 10)
            lines.append(text or "")
        lines.append("")
        lines.append("=" * 60)
        lines.append("End of export.")
        files["conversation.txt"] = "\n".join(lines)

        # Include any attachments shared in the session.
        attachments = self.attachments.get(session) or []
        for j, att in enumerate(attachments):
            name = att.get("name") or f"attachment_{j}"
            text = att.get("text")
            if text is None:
                raw = att.get("raw")
                if raw:
                    files[self._archive_name(f"attachment_{j}_", name)] = raw
                else:
                    files[self._archive_name(f"attachment_{j}_", name, ".bin")] = b""
            else:
                files[self._archive_name(f"attachment_{j}_", name)] = text
        if not files:
            return None

        try:
            blob = package(files, format=format)
        except Exception:
            return None

        ext = "zip" if format == "zip" else "tar"
        mime = "application/zip" if format == "zip" else "application/x-tar"
        # The session id is client-supplied: never let it inject header
        # characters or path separators into the download name.
        safe_session = re.sub(r"[^A-Za-z0-9._-]+", "-", str(session))[:64] or "chat"
        return f"local-gpt-{safe_session}.{ext}", mime, blob

    def _finish(self, session, user_message, reply, source):
        # Make the reasoning panel honest about which layer actually answered:
        # the brain often explores and produces a candidate that a later layer
        # beats, and showing only the brain's steps would misattribute the reply.
        # The intent is read from this message's trace (not brain.last_intent,
        # which is stale when the brain never ran, e.g. for a code-library hit).
        intent_line = next(
            (step for step in self.last_trace if step.startswith("intent: ")), None)
        if intent_line and source and not source.startswith(("brain/", "decomposed")):
            intent = intent_line[len("intent: "):].strip()
            if intent and intent != "unknown":
                layer = source.split(" (")[0]
                self.last_trace.insert(
                    0,
                    f"reasoning brain suggested a '{intent}' candidate; "
                    f"{layer} matched the question better",
                )
        self._record(session, user_message, reply)
        return reply, source

    # -- optional web lookup ----------------------------------------------

    def _web_answer(self, query):
        """Look `query` up online. Return (reply, source_tag), or None.

        Never raises: `web_search.search` swallows network errors and returns an
        empty list, in which case we record why in the trace and let the caller
        fall through to the offline layers.
        """
        if web_search is None:
            return None
        try:
            results = web_search.search(query, limit=4, provider=self.web_provider)
        except Exception as exc:  # defensive: search() is documented not to raise
            self.last_trace.append(f"web: lookup failed ({exc})")
            return None
        if not results:
            why = web_search.last_error()
            self.last_trace.append("web: no results" + (f" ({why})" if why else ""))
            return None
        block = web_search.answer_block(query, results)
        if not block:
            return None
        provider = results[0].get("provider", "web")
        self.last_trace.append(f"web: {len(results)} result(s) via {provider}")
        return block, f"web ({provider})"

    # -- online tools: browse a page, find an official site, live weather --

    def _browse_answer(self, url, question):
        """Fetch a pasted page and summarise it locally.

        The summary is extractive - sentences copied verbatim from the page,
        chosen by word overlap with the question - so nothing is paraphrased
        or invented by the tiny model. Returns (reply, source) or None.
        """
        if web_search is None:
            return None
        page = web_search.fetch_page(url)
        if not page:
            why = web_search.last_error()
            self.last_trace.append(
                "browse: could not read the page" + (f" ({why})" if why else ""))
            return None
        text = page.get("text") or ""
        title = (page.get("title") or "").strip()
        host_m = re.match(r"https?://([^/]+)", url or "")
        host = host_m.group(1) if host_m else (url or "")
        summary = tools.summarize_text(text, question) if tools is not None \
            else " ".join(text.split()[:600])
        self.last_trace.append(
            f"browse: read {page.get('total_chars', len(text))} chars from {host}")
        lines = []
        if title:
            lines.append("**%s**" % title)
            lines.append("")
        lines.append(summary)
        lines.append("")
        lines.append("Source: [%s](%s)" % (host, url))
        return "\n".join(lines), "web (browse)"

    def _website_answer(self, subject):
        """Answer "what is X's website" with X's official homepage.

        Uses Wikipedia -> Wikidata (P856, the "official website" property),
        so it works without a general search engine. Falls back honestly:
        when no official site is recorded, it says so instead of guessing a
        URL. Returns (reply, source) or None.
        """
        if web_search is None:
            return None
        info = web_search.find_official_site(subject)
        if not info:
            why = web_search.last_error()
            self.last_trace.append(
                "website: no result" + (f" ({why})" if why else ""))
            return None
        url = (info.get("url") or "").strip()
        title = (info.get("title") or subject).strip()
        extract = (info.get("extract") or "").strip()
        # First one or two sentences of the article, for context.
        keep = []
        for sent in re.split(r"(?<=[.!?])\s+", extract):
            if len(" ".join(keep) + sent) > 280 and keep:
                break
            keep.append(sent.strip())
        blurb = " ".join(keep)
        if "wikipedia.org/wiki/" in url:
            # The Wikidata lookup found no official site for this entity.
            # Fall back to a web search for "<subject> official website" -
            # the search engines rank the real homepage - and answer from
            # the top source rather than guessing a URL.
            try:
                results = web_search.search("%s official website" % subject, limit=3)
            except Exception:
                results = []
            if results:
                block = web_search.answer_block(subject, results)
                if block:
                    return block, "web (official site search)"
            # No source available: stay honest.
            self.last_trace.append(f"website: no official site recorded for {title!r}")
            lines = [f"I couldn't find a recorded official site for **{title}**, "
                     f"but its Wikipedia article is here: [{title} - Wikipedia]({url})."]
        else:
            self.last_trace.append(f"website: found {url} for {title!r} via wikidata")
            lines = [f"**{title}** - official website: [{url}]({url})"]
        if blurb:
            lines += ["", blurb]
        return "\n".join(lines), "web (website)"

    def _weather_answer(self, message):
        """Live conditions for a weather question, or None (never raises)."""
        if web_search is None:
            return None
        block = web_search.weather_lookup(message)
        if not block:
            why = web_search.last_error()
            self.last_trace.append(
                "weather: lookup failed" + (f" ({why})" if why else ""))
            return None
        self.last_trace.append("weather: live conditions via open-meteo")
        return block

    # -- main entry point --------------------------------------------------

    def respond(self, message, session="default", web=None, mode=None,
                attachments=None, on_text=None, should_stop=None):
        new_attachments = self._store_attachments(session, attachments)
        parts = decompose(message) if self.consistency else [message]
        if len(parts) > 1:
            # Multi-part questions are answered separately and merged, so live
            # streaming is not used for them (a single final reply is sent).
            # The attachment summary describes the files, not any one part, so
            # it is shown exactly once - passing the attachments to every part
            # repeated the whole summary in the merged reply.
            summary = (self._summarize_attachments(session)
                       if new_attachments else None)
            replies, merged_trace = [], []
            for i, part in enumerate(parts):
                reply, source, trace = self._answer_core(part, session, web, mode)
                replies.append(reply)
                merged_trace.append(f"part {i + 1}: {part!r} -> {source}")
                merged_trace.extend("    " + step for step in trace)
            combined = merge_replies(parts, replies)
            if summary:
                combined = summary + "\n\n" + combined
            self.last_trace = [f"decomposed into {len(parts)} questions"] + merged_trace
            return self._finish(session, message, combined, "decomposed")

        reply, source, trace = self._answer_core(
            message, session, web, mode, new_attachments,
            on_text=on_text, should_stop=should_stop)
        if should_stop is not None and should_stop():
            # Stopped mid-answer: do not record a truncated reply in history.
            return reply or "", source
        return self._finish(session, message, reply, source)

    @staticmethod
    def _reasoning_plan(answer, max_steps=3):
        """Turn a guide's answer into a short visible sequence of steps.

        These are verbatim clauses from the guide (not invented reasoning), so
        the terminal can show how the answer is built without implying the tiny
        model produced chain-of-thought it did not actually generate.
        """
        parts = re.split(r"(?<=[.!?])\s+", " ".join(str(answer or "").split()))
        out = []
        for part in parts:
            text = part.strip()
            if len(text) < 24:
                continue
            out.append(text if len(text) <= 130 else text[:127].rstrip() + "...")
            if len(out) >= max_steps:
                break
        return out

    def _answer_core(self, message, session, web, mode=None,
                     attachments=None, on_text=None, should_stop=None):
        """Answer one message and return (reply, source, trace).

        The full pipeline for a single question - code snippets, brain,
        attachments, arithmetic, knowledge base, phrase match, knowledge graph,
        web, then generation. It never records history; `respond` wraps it with
        decomposition and bookkeeping.
        """
        # 0. Safety first: dangerous, illegal or harmful requests are declined
        #    before *any* layer runs - code library, brain, retrieval or web.
        #    (This check used to sit near the end of the pipeline, so a web
        #    lookup could answer a harmful how-to before the refusal was read.)
        self.last_trace = []
        refusal = _safety_refusal(message)
        if refusal is not None:
            self.last_trace.append("safety: dangerous request refused")
            return refusal, "safety/refusal", self.last_trace

        # A pasted URL is a browse request, never a code request: "read
        # https://..." must not be handed to the code catalogue.
        pasted_url = tools.extract_url(message) if tools is not None else None

        # 0b. Explicit code requests come next: a small, tested library of real
        #    snippets answers confidently, so the words are not hijacked by a
        #    later layer (the brain would happily "reverse a string" that the
        #    user actually asked us to write code for). A miss returns None and
        #    falls through to the layers below entirely untouched.
        code_help = False
        if codegen is not None and pasted_url is None:
            code_result = codegen.generate(message)
            if code_result:
                self.last_trace.append(
                    f"codegen: matched a curated {code_result['language']} snippet"
                )
                return codegen.format_answer(code_result), "codegen", self.last_trace
            # A clear code request the library cannot serve. Remember it so we can
            # answer honestly if every other layer also comes up short, instead of
            # letting the tiny model invent broken code. `strong_code_request` is
            # high-precision so ordinary chat ("make a list of groceries") is
            # never answered with the code catalogue.
            code_help = codegen.strong_code_request(message)

        # 0a. Think next. The brain owns memory, grammar, arithmetic and
        #     multi-hop reasoning, and it silently harvests any facts the user
        #     volunteers along the way.
        brain_answer, intent = None, "unknown"
        if self.brain is not None:
            brain_answer, self.last_trace = self.brain.think(message)
            intent = self.brain.last_intent
        trace = self.last_trace
        if brain_answer is not None and (
                intent in self.BRAIN_PRIORITY or intent.startswith("plugin:")):
            return brain_answer, f"brain/{intent}", trace

        # 0c. Attachments are read on sight: the moment a file lands we show a
        #     plain-language summary (what it is, key facts) and try to answer
        #     the user's question straight from the file text, so the user never
        #     has to ask "did my attachment go through?" or "did you read it?".
        att_summary = None
        if attachments:
            att_summary = self._summarize_attachments(session)
            att_answer = self._answer_attachment_question(message, session)
        else:
            att_answer = None
        if att_summary:
            if att_answer:
                combined = att_summary + "\n\n" + att_answer[0]
                source = att_answer[1]
                if not source.startswith("attachment"):
                    source = "attachment + " + source
            else:
                combined = att_summary + "\n\nAsk me anything about the file(s) and I'll look it up."
                source = "attachment"
            return combined, source, trace

        # 0b. Web access is a last resort, never a shortcut: it is only reached
        #     after every offline layer has failed (step 3b below). For now we
        #     just work out whether a lookup is wanted - an explicit "search the
        #     web for ..." counts; otherwise the per-request/per-server switch.
        #
        #     When the user names a lookup, the command words are stripped so the
        #     cleaned question ("the capital of France", not "search the web for
        #     the capital of France") is what the offline layers and the search
        #     see - otherwise "search"/"web"/"for" would look like unknown terms
        #     and force a search even for something the bot already knows.
        explicit = web_search.parse_command(message) if (self.allow_web and web_search is not None) else None
        web_on = bool(self.allow_web and (web if web is not None else True))
        probe, _typo_fixed = fold_typos(
            explicit if explicit is not None else message, self.known_words)
        if _typo_fixed:
            trace.append("spelling: folded a typo before searching")

        # 1. Arithmetic safety net for the very simplest spoken forms.
        math_answer = try_math(probe)
        if math_answer:
            return math_answer, "math", trace

        # 1b. Deterministic local tools answer exactly, before any statistical
        #     layer can guess: the clock for time/date asks and a unit
        #     converter for "100 f to c" style questions.
        if tools is not None:
            clock_answer = tools.answer_datetime(message)
            if clock_answer:
                trace.append("route: local clock -> exact answer")
                return clock_answer, "tool: clock", trace
            units_answer = tools.convert_units(probe)
            if units_answer:
                trace.append("route: unit converter -> exact answer")
                return units_answer, "tool: units", trace

        # 1c. Online tools, when web access is enabled. A pasted URL is a
        #     browse request, "what is X's website" asks for the official
        #     homepage, and a weather question wants live conditions. Each is
        #     precise intent, so it is served before the knowledge base -
        #     whose generic entries ("I cannot see outside") must not pre-empt
        #     the real answer. All three degrade to None and fall through.
        if self.allow_web and web_search is not None:
            if pasted_url:
                found = self._browse_answer(pasted_url, message)
                if found:
                    return found[0], found[1], trace
                trace.append("browse: continuing without the page")
            site_subject = web_search.parse_website_query(message)
            if site_subject:
                found = self._website_answer(site_subject)
                if found:
                    return found[0], found[1], trace
            if web_search.weather_city(message):
                block = self._weather_answer(message)
                if block:
                    return block, "web (weather)", trace

        # 2. Retrieval from the local knowledge base by content words.
        #    Coverage stops an off-topic question that merely shares one word:
        #    the entry must answer most of the query's content words.
        index, combined, word_score, cov = self.retriever.query(probe)
        if (
            index is not None
            and word_score >= self.word_threshold
            and cov >= self.coverage_threshold
        ):
            source = f"retrieval (words {word_score:.2f}, cov {cov:.2f})"
            entry = self.retriever.entries[index]
            kind = "how-to" if _HOWTO_RE.match((message or "").strip()) else "lookup"
            trace.append(f"route: {kind} -> offline TF-IDF retrieval")
            trace.append(f"match: words {word_score:.2f}, coverage {cov:.2f}; local guide selected")
            if entry.get("think"):
                trace.append("guide: " + str(entry["think"]))
            for i, step in enumerate(self._reasoning_plan(entry["a"]), 1):
                trace.append(f"step {i}: {step}")
            return entry["a"], source, trace

        # 2b. Whole-phrase similarity for greetings and small typos. A phrase
        #     match is trusted only when the entry also covers the query's
        #     content words, so a templated near-miss ("capital of Vanuatu" vs a
        #     stored "capital of France") is not answered with the wrong fact.
        phrase_index, phrase_score = self.retriever.phrase_query(probe)
        if (
            phrase_index is not None
            and phrase_score >= self.phrase_threshold
            and self.retriever.phrase_coverage(phrase_index, probe) >= self.coverage_threshold
        ):
            source = f"phrase match ({phrase_score:.2f})"
            entry = self.retriever.entries[phrase_index]
            trace.append(f"route: phrase similarity -> offline retrieval ({phrase_score:.2f})")
            if entry.get("think"):
                trace.append("guide: " + str(entry["think"]))
            return entry["a"], source, trace

        # 2c. If the user attached text files, try to answer directly from them
        #     before falling back to general knowledge or a guess.
        att_result = self._attachment_answer(message, session)
        if att_result is not None:
            att_answer, att_source = att_result
            return att_answer, att_source, trace

        # 3. If the knowledge base had nothing, a definition built from the
        #    knowledge graph is still better than a blind guess.
        if brain_answer is not None and intent == "graph_define":
            return brain_answer, "brain/graph_define", trace

        # 3b. Only now, with every offline layer exhausted, does the bot admit it
        #     does not know and (if web access is on) look online instead of
        #     guessing. An explicit "search the web for ..." is a command and
        #     always wins; an implicit one must at least read like a
        #     factual/current-events question and respect the per-request switch,
        #     so greetings and story asks are never searched.
        wanted_web = explicit is not None or (
            web_on and web_search is not None and web_search.looks_like_lookup(message)
        )
        if self.allow_web and wanted_web:
            found = self._web_answer(probe)
            if found:
                return found[0], found[1], trace

        # 3c. Honest gate: the user pointed at the web (explicit command or a
        #     factual/how-to question) and it came back empty, or a spelling
        #     error was folded and still nothing matched. The tiny model
        #     freewheels on such out-of-domain asks ("how to make a biscuuit?"
        #     -> "stooking the biscuit"), so answer plainly instead of letting
        #     it invent things.
        if wanted_web or _typo_fixed:
            if web_search is not None and web_search.last_error():
                trace.append("web lookup failed: " + web_search.last_error())
            else:
                trace.append("no reliable answer online or offline")
            return self._honest_fallback(message, probe, _typo_fixed), "no-match (web)", trace

        # 3d. A clear code request that the curated library cannot serve.
        #     Rather than let the tiny model invent broken code, be honest and
        #     list what the library can generate.
        if code_help and codegen is not None:
            trace.append("codegen: no snippet matched; honest code refusal")
            return codegen.help_answer(), "codegen/help", trace

        # 3e. Offline how-to with no guide/skill/tool/code match: the tiny
        #     model is not a reliable advice writer, so decline honestly
        #     instead of letting it invent steps or ingredients.
        if (not (self.allow_web and web_on)
                and _HOWTO_RE.match((message or "").strip())
                and (self.token_fallback is not None or self.fallback is not None)):
            trace.append("offline how-to: no local guide matched; declining instead of guessing")
            shown = probe if probe else message
            return (
                f"That one's still beyond me locally: I don't have a reliable "
                f"guide for '{shown}' yet, and online lookups are off right "
                "now, so I won't guess. Try rephrasing it, or ask about "
                "cooking, cleaning, money, study, sleep, health basics, work "
                "or code in my local guides.",
                "no-match",
                trace,
            )

        # 4. Generate. The model now receives the conversation so far in the
        #    chat template, so replies stay on topic across turns. For short,
        #    checkable answers we sample a few times and keep the consensus; the
        #    verifier notes (but does not block) anything wrong so the reasoning
        #    panel stays honest about what happened.
        if self.token_fallback is not None:
            prompt = self._prompt_for(session, message, probe=probe)
            atts = self.attachments.get(session) or []
            if atts:
                blocks, total = [], 0
                for att in atts[-5:]:
                    text = att.get("text") or ""
                    excerpt = text[:1200]
                    blocks.append(
                        f"[Attached file: {att['name']} "
                        f"({att.get('size', 0)} bytes)]\n{excerpt}"
                    )
                    total += len(excerpt)
                    if total >= self._max_att_context_chars:
                        break
                if blocks:
                    prompt = (
                        "[The user shared the following files:\n\n"
                        + "\n\n".join(blocks)
                        + "\n]\n\n"
                        + prompt
                    )
            profile_name = mode if mode in self.MODES else self.mode
            profile = self.MODES.get(profile_name, self.MODES["balanced"])
            n = max(self.best_of, profile["samples"])
            kwargs = {
                "max_tokens": self.max_tokens,
                "temperature": profile["temperature"],
                "top_k": profile["top_k"],
                "top_p": profile["top_p"],
                "repetition_penalty": profile["repetition_penalty"],
                "no_repeat_ngram_size": self.NO_REPEAT_NGRAM,
            }
            if on_text is not None:
                # Live streaming: one sample, emitted token by token. The
                # multi-sample consensus/vote path is bypassed because it
                # needs complete candidates before it can pick one.
                trace.append("streaming reply live from the model")
                reply = self.token_fallback.reply(
                    prompt, candidates=1, on_text=on_text,
                    should_stop=should_stop, **kwargs)
            elif self.consistency and is_closed_form(probe):
                drawn = self.token_fallback.candidates(prompt, n, **kwargs)
                reply = choose_consensus(drawn, probe)
                if len(drawn) > 1:
                    trace.append(
                        f"sampled {len(drawn)} candidates ({profile_name} mode); "
                        "kept the one they agree on"
                    )
            else:
                reply = self.token_fallback.reply(prompt, candidates=n, **kwargs)
            # A reasoning-trained model emits `<think> steps </think> answer`.
            # Separate the steps into the reasoning trace before the sanity and
            # relevance gates see the answer, so markup inside `<think>` can
            # never trip the template-fragment check. If the model only managed
            # its reasoning (or hit the token limit mid-thought), still show the
            # real reasoning steps and decline honestly instead of handing the
            # question to the old character model.
            if reply:
                thought, clean = strip_thinking(reply)
                if thought:
                    trace.append("think: " + thought)
                elif "<think>" in reply:
                    partial = reply.split("<think>", 1)[1].strip()
                    if partial:
                        trace.append("think (incomplete): " + partial)
                reply = clean
            if should_stop is not None and should_stop():
                return "", "stopped", trace
            had_reasoning = any(str(t).startswith(("think:", "think (")) for t in trace)
            if had_reasoning and (not reply or "<think>" in reply):
                trace.append("model: reasoning finished without a reliable answer")
                return self._honest_fallback(message, probe), "no-match (reasoning)", trace
            if reply and looks_reasonable(reply):
                if not looks_relevant(reply, probe):
                    trace.append("model: reply was not about the question; discarded")
                else:
                    issues = critique(probe, reply)
                    if issues:
                        trace.append("verifier: " + "; ".join(issues))
                    return reply, "generated", trace
            if reply:
                # The model wrote something, but it was off-topic for the
                # question (a fluent sentence about nothing) or leaked a
                # template fragment. Say so rather than present it as an
                # answer, and let the web have a go now that we know the
                # model cannot help.
                trace.append("model: reply was not about the question; discarded")
        # Only fall back to the legacy 4M character model when no token model
        # is loaded; pairing it with the reasoning model produced unrelated
        # sentences after the reasoning model had already declined.
        if self.fallback is not None and self.token_fallback is None:
            reply = self.fallback.reply(message)
            if reply and looks_relevant(reply, probe):
                return reply, "generated (char)", trace
            if reply:
                trace.append("char model: reply was not about the question; discarded")

        # 4b. The model had nothing usable and the question is a fact or a
        #     how-to. This is the moment the web is worth a try: the offline
        #     layers and the model have both come up short, so an online
        #     answer - cited - is far better than an honest shrug.
        if (self.allow_web and web_on and web_search is not None
                and (_FACTUAL_RE.match(message) or _HOWTO_RE.match(message))):
            found = self._web_answer(probe)
            if found:
                trace.append("web: used as a last resort after the model failed")
                return found[0], found[1], trace

        # 5. Nothing matched and no model: say so honestly.
        text = (
            "That one's still beyond me locally: I could not match it to my "
            "offline knowledge, and no online lookup was available. Try "
            "rephrasing it, ask a math or code question, or say "
            "'remember that ...' to teach me."
        )
        return text, "no-match", trace

    def _honest_fallback(self, message, probe, typo_fixed=False):
        """A controlled reply for lookups none of the layers could answer.

        Never hands an out-of-domain question to the tiny model (which would
        freewheel); instead it names what was tried and how to get a real
        answer. `probe` may already be the typo-folded form of `message`.
        """
        shown = f"'{probe}'" if probe and probe != message else f"'{message}'"
        hint = (
            " I folded a likely spelling slip before searching, but it still "
            "matched nothing." if typo_fixed else ""
        )
        return (
            f"I couldn't find a reliable answer for {shown} - neither my local "
            f"knowledge nor an online lookup came up with anything.{hint} Try "
            "rephrasing or spelling it differently and I'll take another pass, "
            "or ask a fact, a math problem, a definition, or for a snippet of "
            "code I know."
        )


def parse_args():
    p = argparse.ArgumentParser(description="Offline retrieval + tiny-GPT chatbot.")
    p.add_argument("--knowledge", default=os.path.join(HERE, "knowledge.json"))
    p.add_argument("--ckpt", default=os.path.join(HERE, "chat_ckpt.pt"))
    p.add_argument("--token-ckpt", default=None,
                   help="token-level GPT checkpoint (default: v2 if present, else ckpt_lm.pt)")
    p.add_argument("--word-threshold", type=float, default=0.70)
    p.add_argument("--phrase-threshold", type=float, default=0.80)
    p.add_argument("--coverage-threshold", type=float, default=0.66,
                   help="fraction of the query's content words the entry must cover")
    p.add_argument("--no-gpt", action="store_true", help="disable the generated fallback")
    p.add_argument("--no-brain", action="store_true", help="disable the reasoning brain")
    p.add_argument("--show-source", action="store_true", help="show how each reply was produced")
    p.add_argument("--show-thinking", action=argparse.BooleanOptionalAction, default=True,
                   help="show the brain's and model's reasoning steps (default on)")
    p.add_argument("--message", default=None, help="answer a single message and exit")
    p.add_argument("--best-of", type=int, default=2,
                   help="samples the language layer draws before keeping the best")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--web", action=argparse.BooleanOptionalAction, default=True,
                   help="enable web lookups (on by default; pass --no-web for fully offline)")
    p.add_argument("--web-provider", default="auto",
                   choices=["auto", "duckduckgo", "wikipedia", "bing", "stackexchange"],
                   help="which online provider to prefer")
    p.add_argument("--no-consistency", action="store_true",
                   help="disable decomposition, majority voting and the verifier")
    p.add_argument("--color", action=argparse.BooleanOptionalAction, default=True,
                   help="ANSI colours in interactive terminal mode (auto off when piped)")
    p.add_argument("--mode", default="balanced",
                   choices=["precise", "balanced", "creative"],
                   help="generation preset for the language layer")
    return p.parse_args()


def main():
    # Generated text can contain characters the Windows console codepage cannot
    # encode; replace them instead of crashing with UnicodeEncodeError.
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    args = parse_args()
    bot = Chatbot(
        args.knowledge,
        ckpt_path=args.ckpt,
        token_ckpt=args.token_ckpt,
        use_gpt=not args.no_gpt,
        use_brain=not args.no_brain,
        word_threshold=args.word_threshold,
        phrase_threshold=args.phrase_threshold,
        coverage_threshold=args.coverage_threshold,
        device=args.device,
        best_of=args.best_of,
        allow_web=args.web,
        web_provider=args.web_provider,
    )
    if not args.no_consistency:
        bot.set_mode(args.mode)
    else:
        bot.consistency = False
        bot.set_mode(args.mode)

    def show(message):
        reply, source = bot.respond(message)
        parts = []
        if args.show_thinking and bot.last_trace:
            steps = "\n".join(f"  - {step}" for step in bot.last_trace)
            parts.append(f"<thought>\n{steps}\n</thought>")
        parts.append(reply + (f"   [{source}]" if args.show_source else ""))
        return "\n".join(parts)

    if args.message is not None:
        print(show(args.message))
        return

    layers = ["retrieval"]
    if bot.brain is not None:
        layers.insert(0, "brain")
    if bot.token_fallback is not None:
        name = os.path.basename(bot.token_ckpt_path or "ckpt_lm.pt")
        layers.append(f"token GPT fallback ({name})")
    elif bot.fallback is not None:
        layers.append("tiny GPT fallback")
    if bot.allow_web:
        layers.append("web (opt-in)")
    mode = " + ".join(layers)
    try:
        import term_ui
        term_ui.run(bot, show_source=args.show_source,
                    show_thinking=args.show_thinking, color=args.color)
    except ImportError:
        print(f"Offline chatbot ready ({mode}). Type 'quit' to exit.\n")
        while True:
            try:
                message = input("you> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if message.strip().lower() in {"quit", "exit", "bye"}:
                print("bot> Goodbye! Come back any time.")
                break
            if not message.strip():
                continue
            print("bot> " + show(message) + "\n")


if __name__ == "__main__":
    main()
