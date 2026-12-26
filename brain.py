"""
brain.py - a reasoning engine written entirely from scratch, in code.

This is the answer to "the model cannot think by itself". Instead of pretending
that 2.7 million learned numbers can reason, we give the assistant an actual
brain: real memory that persists, a real calculator, a real grammar engine, a
real knowledge graph, and a reasoner that plans multi-step chains through them.

Nothing here is a lookup trick pretending to be intelligence. Each component
does genuine work:

  Memory        long-term storage that survives restarts, with fact extraction
                from natural sentences ("my name is Sam" -> stored fact).
  Calculator    a recursive-descent expression parser + evaluator. No eval().
  GrammarEngine detects tenses and finds real grammatical errors by rule, then
                produces corrected sentences with an explanation.
  KnowledgeGraph entities and typed relations supporting multi-hop path finding
                (A is related to B, B to C, therefore A -> C).
  Reasoner      classifies intent, plans a chain of tool calls, executes them,
                and synthesises a final answer - reporting every step it took.

Only the shallowest layer (turning a reply into prose) uses the trained model.
"""

import json
import math
import os
import re
import tempfile
import time
from collections import defaultdict, deque, Counter
from datetime import date, datetime

from plugins import PluginManager
from skills import SkillsEngine

try:  # the extra tools are optional: the brain works without them
    from brain_tools_extra import EXTRA_TOOLS as EXTRA_TOOL_CLASSES
except Exception:  # pragma: no cover - only if the module is broken
    EXTRA_TOOL_CLASSES = ()

HERE = os.path.dirname(os.path.abspath(__file__))
MEMORY_PATH = os.path.join(HERE, "brain_memory.json")


# ============================================================================
# 1. MEMORY - long-term, persistent, with fact extraction
# ============================================================================


class Memory:
    """Persistent long-term memory with structured fact extraction.

    Stores three kinds of thing:
      facts      extracted automatically from what the user tells us
      notes      things the assistant explicitly wants to remember
      episodes   short summaries of past exchanges, for continuity
    """

    # Each rule: (compiled pattern, fact kind, template with {0} placeholder)
    FACT_PATTERNS = [
        (r"\bmy name is ([a-z][\w'\- ]{0,30}?)(?:[.!?,]|$)", "name", "name is {0}"),
        (r"\bi am called ([a-z][\w'\- ]{0,30}?)(?:[.!?,]|$)", "name", "name is {0}"),
        (r"\bcall me ([a-z][\w'\- ]{0,20}?)(?:[.!?,]|$)", "name", "name is {0}"),
        (r"\bi'?m (\d{1,2}) years? old", "age", "age is {0}"),
        (r"\bi am (\d{1,2}) years? old", "age", "age is {0}"),
        (r"\bi live in ([a-z][\w'\- ]{0,30}?)(?:[.!?,]|$)", "place", "lives in {0}"),
        (r"\bi'?m from ([a-z][\w'\- ]{0,30}?)(?:[.!?,]|$)", "place", "from {0}"),
        (r"\bi work (?:as|at|in) ([a-z][\w'\- ]{0,40}?)(?:[.!?,]|$)", "job", "works as {0}"),
        (r"\bi (?:like|love|enjoy) ([a-z][\w'\- ]{0,40}?)(?:[.!?,]|$)", "like", "likes {0}"),
        (r"\bi (?:hate|dislike) ([a-z][\w'\- ]{0,40}?)(?:[.!?,]|$)", "dislike", "dislikes {0}"),
        (r"\bi speak ([a-z][\w'\- ]{0,30}?)(?:[.!?,]|$)", "language", "speaks {0}"),
        (r"\bi am learning ([a-z][\w'\- ]{0,30}?)(?:[.!?,]|$)", "learning", "learning {0}"),
        (r"\bi have (?:a |an )?(dog|cat|bird|fish|pet)\b", "pet", "has a {0}"),
        (r"\bi (?:work|study) (?:on|about) ([a-z][\w'\- ]{0,40}?)(?:[.!?,]|$)", "topic", "studies {0}"),
        # Favourite things and dates: the kind carries the subject, so liking
        # blue and liking pizza are two memories, not one that keeps replacing
        # the other.
        (r"\bmy favou?rite ([a-z]+) is ([a-z][\w'\- ]{0,30}?)(?:[.!?,]|$)",
         "favorite:{0}", "favorite {0} is {1}"),
        (r"\bmy birthday is ([a-z0-9][\w'\- /]{0,30}?)(?:[.!?,]|$)",
         "birthday", "birthday is {0}"),
    ]

    def __init__(self, path=MEMORY_PATH):
        self.path = path
        self.facts = []
        self.notes = []
        self.episodes = []
        self._dirty = False
        self.load()

    def load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            # Never trust the file's shape: one hand-edited or half-written entry
            # must not crash the next message (see also the atomic save below).
            self.facts = [f for f in data.get("facts", [])
                          if isinstance(f, dict) and f.get("kind") and "text" in f]
            self.notes = [n for n in data.get("notes", [])
                          if isinstance(n, dict) and n.get("text")]
            self.episodes = [e for e in data.get("episodes", [])
                             if isinstance(e, dict)]
        except (OSError, json.JSONDecodeError):
            self.facts, self.notes, self.episodes = [], [], []

    def save(self):
        """Atomic, best-effort write: a crash mid-write can no longer
        truncate memory, and a locked or unwritable file can no longer take a
        reply down.

        Writes to a unique temporary file in the same folder, then renames it
        over the target, so a reader only ever sees a complete file. Returns
        True on success, False if the write could not complete (a locked or
        read-only file, a full disk); it never raises. Callers leave the dirty
        flag set on failure so the next flush retries.
        """
        folder = os.path.dirname(self.path) or "."
        payload = {
            "facts": self.facts,
            "notes": self.notes,
            "episodes": self.episodes[-200:],
        }
        tmp = None
        try:
            fd, tmp = tempfile.mkstemp(
                dir=folder, prefix=os.path.basename(self.path) + ".", suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False)
            # os.replace is atomic, but on Windows it can fail with a
            # PermissionError while another process holds the target open.
            # Retry briefly, then give up and let the next flush try again.
            for attempt in range(3):
                try:
                    os.replace(tmp, self.path)
                    return True
                except OSError:
                    if attempt < 2:
                        time.sleep(0.05)
            return False
        except Exception:
            return False
        finally:
            if tmp and os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    def flush(self):
        """Persist everything marked dirty since the last write.

        Keeps the dirty flag set if the write failed, so a later flush (the
        next message) retries rather than silently dropping the memory.
        """
        if self._dirty and self.save():
            self._dirty = False

    @staticmethod
    def _clean_value(value):
        """Trim a captured fact down to a single value.

        'hasaan and i am 19 years old' becomes 'hasaan' by cutting at the first
        conjunction, so a sentence that volunteers several facts does not
        collapse them into one.
        """
        value = value.strip(" .,!?")
        value = re.split(r"\b(?:and|but|because|so|then|also)\b", value)[0]
        return value.strip(" .,!?")

    def extract(self, text, save=True):
        """Pull structured facts out of a natural sentence.

        A rule may capture several groups; every captured value is cleaned and
        the template is filled with all of them. The fact *kind* may also be a
        template (``"favorite:{0}"``), so "my favorite colour is blue" and "my
        favorite food is pizza" are stored independently instead of replacing
        each other.
        """
        found = []
        low = text.lower()
        for pattern, kind, template in self.FACT_PATTERNS:
            for match in re.finditer(pattern, low):
                values = [self._clean_value(g) for g in match.groups() if g is not None]
                if not values or not all(values):
                    continue
                entry_kind = kind.format(*values) if "{" in kind else kind
                entry = {"kind": entry_kind, "value": values[-1],
                         "text": template.format(*values), "ts": time.time()}
                # Replace an older fact of the same kind rather than piling up.
                self.facts = [f for f in self.facts if f.get("kind") != entry_kind]
                self.facts.append(entry)
                found.append(entry)
        if found:
            self._dirty = True
            if save:
                self.save()
        return found

    # Words that carry no memory content, ignored when comparing memories.
    _MEMORY_STOP = frozenset({
        "i", "a", "an", "the", "my", "is", "am", "are", "was", "were", "that",
        "to", "of", "it", "this", "and",
    })

    @classmethod
    def _memory_key(cls, text):
        """Content words of a memory, lightly stemmed, for duplicate checks."""
        words = set()
        for word in re.findall(r"[a-z']+", (text or "").lower()):
            if word in cls._MEMORY_STOP:
                continue
            if len(word) > 5 and word.endswith("ing"):
                word = word[:-3]
            elif len(word) > 4 and word.endswith("ed"):
                word = word[:-2]
            elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
                word = word[:-1]
            words.add(word)
        return words

    def remember(self, text, save=True):
        content = text.strip()
        if not content:
            return False
        # Skip a memory whose content is already covered by a stored fact or
        # note ("I like tea" after "likes tea"), but keep one that adds words.
        new_words = self._memory_key(content)
        for entry in self.facts + self.notes:
            old_words = self._memory_key(entry.get("text", ""))
            if old_words and new_words <= old_words:
                return False
        self.notes.append({"text": content, "ts": time.time()})
        self._dirty = True
        if save:
            self.save()
        return True

    def fact(self, kind):
        for fact in self.facts:
            if fact.get("kind") == kind:
                return fact.get("value")
        return None

    def recall(self, query, limit=3):
        """Find the memories most relevant to a question."""
        tokens = set(re.findall(r"[a-z']+", query.lower()))
        scored = []
        for entry in self.facts + self.notes:
            words = set(re.findall(r"[a-z']+", entry.get("text", "").lower()))
            words |= set(re.findall(r"[a-z']+", entry.get("value", "").lower()))
            overlap = len(tokens & words)
            if overlap:
                scored.append((overlap, entry.get("text", "")))
        scored.sort(key=lambda pair: -pair[0])
        seen = set()
        out = []
        for _, text in scored:
            key = text.lower()
            if key not in seen:
                seen.add(key)
                out.append(text)
            if len(out) >= limit:
                break
        return out

    def episode(self, question, answer):
        self.episodes.append(
            {"q": question[:120], "a": answer[:160], "ts": time.time()}
        )
        self.save()

    def profile(self):
        return [f["text"] for f in self.facts]


# ============================================================================
# 2. CALCULATOR - recursive-descent parser, no eval()
# ============================================================================


class _ResultTooLargeError(ValueError):
    """Raised when an exponentiation would materialize a number with more
    decimal digits than we are willing to compute. Carries a cheap
    scientific-notation estimate of the result."""

    def __init__(self, sci):
        super().__init__("result too large to compute exactly")
        self.sci = sci


class Calculator:
    """A safe arithmetic evaluator written from scratch.

    Supports + - * / % ^, parentheses, unary minus, decimals, the constants
    pi and e, and the functions sqrt, abs, round, min, max, pow, floor, ceil.
    """

    CONSTANTS = {"pi": math.pi, "e": math.e}
    FUNCTIONS = {
        "sqrt": math.sqrt, "abs": abs, "round": round,
        "min": min, "max": max, "pow": pow,
        "floor": math.floor, "ceil": math.ceil,
    }

    TOKEN_RE = re.compile(
        r"\s*(?:"
        r"(?P<number>\d+\.?\d*|\.\d+)"
        r"|(?P<name>[a-zA-Z_]+)"
        r"|(?P<op>\*\*|[+\-*/^%])"
        r"|(?P<lparen>\()"
        r"|(?P<rparen>\))"
        r"|(?P<comma>,)"
        r")"
    )

    def tokenize(self, text):
        tokens, position = [], 0
        while position < len(text):
            match = self.TOKEN_RE.match(text, position)
            if not match:
                if text[position:].strip():
                    raise ValueError(f"unexpected character {text[position]!r}")
                break
            position = match.end()
            kind = match.lastgroup
            value = match.group(kind)
            if value is None:
                continue
            tokens.append((kind, value))
        return tokens

    def evaluate(self, expression):
        """Parse and evaluate an arithmetic expression. Raises ValueError."""
        self.tokens = self.tokenize(expression)
        if not self.tokens:
            raise ValueError("empty expression")
        self.position = 0
        result = self._expression()
        if self.position < len(self.tokens):
            raise ValueError("trailing input")
        return result

    def _peek(self):
        return self.tokens[self.position] if self.position < len(self.tokens) else (None, None)

    def _take(self):
        token = self._peek()
        self.position += 1
        return token

    def _expression(self):
        value = self._term()
        while self._peek()[1] in ("+", "-"):
            op = self._take()[1]
            right = self._term()
            value = value + right if op == "+" else value - right
        return value

    def _term(self):
        value = self._factor()
        while self._peek()[1] in ("*", "/", "%"):
            op = self._take()[1]
            right = self._factor()
            if op == "*":
                value *= right
            elif op == "/":
                if right == 0:
                    raise ValueError("division by zero")
                value /= right
            else:
                if right == 0:
                    raise ValueError("modulo by zero")
                value %= right
        return value

    def _factor(self):
        # Unary sign binds looser than exponentiation, so -2^2 is -(2^2) = -4
        # as in standard mathematical notation (the older parser returned 4).
        if self._peek()[1] in ("+", "-"):
            sign = self._take()[1]
            value = self._factor()
            return -value if sign == "-" else value
        base = self._primary()
        if self._peek()[1] in ("^", "**"):   # right-associative
            self._take()
            exponent = self._factor()
            return self._power(base, exponent)
        return base

    # The 33-million-digit decimal of 10**99_999_999 takes minutes to produce
    # (Python 3.11 int->str is quadratic-ish) and would wedge the single worker
    # thread. Refuse to materialize anything above a sane digit count and give
    # an honest scientific-notation estimate instead. The cap also stays under
    # Python's 4300-digit int->str guard so answers can always be formatted.
    _MAX_POW_DIGITS = 4000

    def _power(self, base, exponent):
        if isinstance(base, int) and isinstance(exponent, int) and exponent >= 0:
            if base == 0:
                return 1 if exponent == 0 else 0
            if base == 1:
                return 1
            if base == -1:
                return -1 if exponent % 2 else 1
            digits = int(exponent * math.log10(abs(base))) + 1
            if digits > self._MAX_POW_DIGITS:
                raise _ResultTooLargeError(self._sci_from_log(
                    exponent * math.log10(abs(base)),
                    base < 0 and exponent % 2))
        return base ** exponent

    def _sci_from_log(self, whole, negative):
        """Turn a float log10 (with sign) into 'm.xxxxx e+N' text."""
        if whole == float("inf"):
            return "too large to display"
        frac = whole - math.floor(whole)
        mantissa = math.pow(10.0, frac)
        power = int(math.floor(whole))
        if mantissa >= 9.9999995:           # rounding carried the mantissa to 10
            mantissa /= 10.0
            power += 1
        sign = "-" if negative else ""
        return "%s%.6g e+%d" % (sign, mantissa, power)

    def _too_big(self, value):
        """Return a scientific-notation estimate for an int whose decimal
        representation is too large to format safely, else None."""
        if not isinstance(value, int) or value == 0:
            return None
        whole = math.log10(abs(value))
        if whole > self._MAX_POW_DIGITS + 1:   # guard against inf and boundary
            return self._sci_from_log(whole, value < 0)
        return None

    def _primary(self):
        kind, value = self._take()
        if kind == "number":
            # Keep whole numbers exact (Python ints are arbitrary precision) so
            # large products/sums stay correct. Only decimals need floats.
            if "." in value:
                return float(value)
            try:
                return int(value)
            except ValueError:
                # CPython refuses to parse literals beyond its 4300-digit
                # int<->str guard; answer with a cheap log10 estimate instead.
                digits = value.lstrip("0")
                whole = (len(digits) - 1) + math.log10(int(digits[:14]) / 1e13)
                raise _ResultTooLargeError(
                    self._sci_from_log(whole, False)) from None
        if kind == "lparen":
            inside = self._expression()
            if self._peek()[1] != ")":
                raise ValueError("missing closing parenthesis")
            self._take()
            return inside
        if kind == "name":
            low = value.lower()
            if low in self.CONSTANTS:
                return self.CONSTANTS[low]
            if low in self.FUNCTIONS:
                if self._peek()[1] != "(":
                    raise ValueError(f"{low} needs parentheses")
                self._take()
                args = [self._expression()]
                while self._peek()[1] == ",":
                    self._take()
                    args.append(self._expression())
                if self._peek()[1] != ")":
                    raise ValueError("missing closing parenthesis")
                self._take()
                try:
                    return self.FUNCTIONS[low](*args)
                except TypeError as exc:
                    raise ValueError(f"bad arguments for {low}") from exc
            raise ValueError(f"unknown name {value!r}")
        raise ValueError(f"unexpected {value!r}")

    def try_solve(self, text):
        """Return (answer_or_None, explanation).

        Attempts arithmetic only when the sentence, once its words are turned
        into symbols, actually contains a calculation.
        """
        cleaned = self._filter(self._prettify(text))
        if not cleaned:
            return None, None
        # Arithmetic needs a real operator, a call or a known constant - a
        # bare number like "2" is not a calculation. The parser handles
        # 'sqrt(16)', 'min(3, 4)' and 'pow(2, 3)' with no operator symbol.
        if not re.search(r"[+\-*/^%(),]|\b(sqrt|abs|round|min|max|floor|ceil|pow|pi)\b|\be\b",
                         cleaned):
            return None, None
        try:
            result = self.evaluate(cleaned)
        except _ResultTooLargeError as exc:
            return "≈ " + exc.sci, cleaned
        except (ValueError, ZeroDivisionError, OverflowError):
            return None, None
        # Long numeric literals and big products never go through _power, so
        # check the evaluated result too (Python refuses to str() >4300 digits).
        big = self._too_big(result)
        if big:
            return "≈ " + big, cleaned
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return result, cleaned

    def _prettify(self, text):
        """Turn a spoken calculation into an expression."""
        low = text.lower()
        # Thousands separators: "1,000 + 2" is arithmetic, not a comma-separated
        # argument list. Only a comma between a digit and exactly three digits
        # is removed, so "3, 7, 10" keeps its list commas.
        low = re.sub(r"(?<=\d),(?=\d{3}\b)", "", low)
        low = re.sub(r"\bplus\b", "+", low)
        low = re.sub(r"\bminus\b", "-", low)
        low = re.sub(r"\btimes\b", "*", low)
        low = re.sub(r"\bmultiplied by\b", "*", low)
        low = re.sub(r"\bmultiplied\b", "*", low)
        low = re.sub(r"\bmultiply\b", "*", low)
        low = re.sub(r"\bdivided by\b", "/", low)
        low = re.sub(r"\bdivided\b", "/", low)
        low = re.sub(r"\bdivide\b", "/", low)
        low = re.sub(r"\bover\b", "/", low)
        low = re.sub(r"\bto the power of\b", "^", low)
        low = re.sub(r"\bpower of\b", "^", low)
        low = re.sub(r"\bsquare root of\s+(\d+(?:\.\d+)?)\b", r"sqrt(\1)", low)
        low = re.sub(r"\bsquare root of\b", "sqrt", low)
        low = re.sub(r"\bpercent of\b", "* 0.01 *", low)
        # "20% of 80" -> "(20/100) * 80". A number right after '%' is left alone,
        # so "50 % 7" keeps meaning the modulo operator.
        low = re.sub(r"(\d+(?:\.\d+)?)\s*%(?!\s*\d)", r"(\1/100)", low)
        # A fraction "of" is a multiplication. "square root of", "percent of" and
        # "power of" were already rewritten to symbols just above.
        low = re.sub(r"\bof\b", "*", low)
        low = re.sub(r"\bmod(ulo)?\b", "%", low)
        spelled = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                   "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
                   "ten": "10", "point": "."}
        for word, digit in spelled.items():
            low = re.sub(rf"\b{word}\b", digit, low)
        low = re.sub(r"\bx\b", "*", low)
        low = re.sub(r"[^0-9+\-*/^%().,\sa-z]", " ", low)
        low = re.sub(r"\s+", " ", low).strip()
        low = re.sub(r"(?<=[\d)])\s+([+\-*/^%])\s+(?=[\d(])", r" \1 ", low)
        return low

    def _filter(self, expression):
        """Keep only mathematics: numbers, operators and known names.

        This is what turns a sentence like 'what is 7 * 6' into the expression
        '7 * 6' by discarding the words that carry no arithmetic meaning.
        """
        try:
            tokens = self.tokenize(expression)
        except ValueError:
            return ""
        kept = []
        for kind, value in tokens:
            if kind in ("number", "op", "lparen", "rparen", "comma"):
                kept.append(value)
            elif kind == "name" and (value.lower() in self.FUNCTIONS or value.lower() in self.CONSTANTS):
                kept.append(value)
        return " ".join(kept)


# ============================================================================
# 3. GRAMMAR ENGINE - rule-based tense detection and error correction
# ============================================================================


class GrammarEngine:
    """Grammar analysis by explicit rules - no model involved.

    Recognises the twelve English tenses from their surface patterns, and finds
    genuine errors (wrong participle, broken agreement, double negatives, wrong
    article) with an explanation for each.
    """

    IRREGULAR = {
        "go": ("went", "gone"), "eat": ("ate", "eaten"), "see": ("saw", "seen"),
        "come": ("came", "come"), "take": ("took", "taken"), "make": ("made", "made"),
        "know": ("knew", "known"), "give": ("gave", "given"), "find": ("found", "found"),
        "write": ("wrote", "written"), "speak": ("spoke", "spoken"), "break": ("broke", "broken"),
        "choose": ("chose", "chosen"), "drive": ("drove", "driven"), "drink": ("drank", "drunk"),
        "begin": ("began", "begun"), "run": ("ran", "run"), "sing": ("sang", "sung"),
        "swim": ("swam", "swum"), "do": ("did", "done"), "be": ("was", "been"),
        "have": ("had", "had"), "get": ("got", "gotten"), "buy": ("bought", "bought"),
        "bring": ("brought", "brought"), "think": ("thought", "thought"),
        "teach": ("taught", "taught"), "catch": ("caught", "caught"),
        "leave": ("left", "left"), "feel": ("felt", "felt"), "keep": ("kept", "kept"),
        "sleep": ("slept", "slept"), "tell": ("told", "told"), "say": ("said", "said"),
        "meet": ("met", "met"), "read": ("read", "read"), "lose": ("lost", "lost"),
        "win": ("won", "won"), "sit": ("sat", "sat"), "stand": ("stood", "stood"),
        "understand": ("understood", "understood"), "fly": ("flew", "flown"),
        "grow": ("grew", "grown"), "fall": ("fell", "fallen"), "wear": ("wore", "worn"),
    }
    # past-form -> base, for detecting "have + past" that should be participle
    PAST_TO_BASE = {past: base for base, (past, _) in IRREGULAR.items()}
    PARTICIPLES = {part for _, (_, part) in IRREGULAR.items()}

    TENSES = [
        ("future perfect continuous", r"\bwill have been \w+ing\b",
         "will have been + verb-ing, e.g. I will have been waiting."),
        ("future perfect", r"\bwill have \w+(ed|en|t|n)\b",
         "will have + past participle, e.g. I will have finished."),
        ("future continuous", r"\bwill be \w+ing\b",
         "will be + verb-ing, e.g. I will be working."),
        ("future simple", r"\b(will|shall) \w+\b",
         "will + base verb, e.g. I will travel."),
        ("past perfect continuous", r"\bhad been \w+ing\b",
         "had been + verb-ing, e.g. I had been waiting."),
        ("past perfect", r"\bhad \w+(ed|en|t|n)\b",
         "had + past participle, e.g. I had left."),
        ("past continuous", r"\b(was|were) \w+ing\b",
         "was/were + verb-ing, e.g. I was reading."),
        ("present perfect continuous", r"\b(have|has) been \w+ing\b",
         "have/has been + verb-ing, e.g. I have been working."),
        ("present perfect", r"\b(have|has) \w+(ed|en|t|n)\b",
         "have/has + past participle, e.g. I have eaten."),
        ("present continuous", r"\b(am|is|are) \w+ing\b",
         "am/is/are + verb-ing, e.g. I am reading."),
        ("past simple", r"\b\w+ed\b", "verb + ed, e.g. I walked."),
        ("present simple", r"\b\w+s?\b", "base verb, or verb + s for he/she/it."),
    ]
    # Irregular past forms also signal past simple.
    PAST_IRREGULAR_RE = re.compile(
        r"\b(" + "|".join(sorted(PAST_TO_BASE, key=len, reverse=True)) + r")\b"
    )

    VOWEL_SOUND = re.compile(r"^(a|e|i|o|u|h(our|onest|erb))", re.IGNORECASE)
    CONSONANT_SOUND = re.compile(r"^(u(ni|se|ser)|eu|one)", re.IGNORECASE)

    def detect_tense(self, sentence):
        low = sentence.lower().strip()
        for name, pattern, explanation in self.TENSES:
            if re.search(pattern, low):
                if name == "present simple" and not re.search(r"\b\w+s\b", low):
                    continue
                return name, explanation
        if self.PAST_IRREGULAR_RE.search(low):
            return "past simple", "irregular past form, e.g. I went."
        return "unclear", "I could not identify a clear tense."

    def find_errors(self, sentence):
        """Return a list of {rule, message, fix} for real, rule-detectable errors."""
        low = sentence.lower()
        errors = []

        # 1. have/has/had + base or past form where the participle is needed.
        for match in re.finditer(r"\b(have|has|had)\s+(\w+)", low):
            aux, verb = match.group(1), match.group(2)
            base = verb if verb in self.IRREGULAR else self.PAST_TO_BASE.get(verb)
            if base:
                participle = self.IRREGULAR[base][1]
                if verb != participle:
                    errors.append({
                        "rule": "past participle",
                        "message": f"After '{aux}' use the past participle '{participle}', not '{verb}'.",
                        "fix": re.sub(rf"\b{aux} {verb}\b", f"{aux} {participle}",
                                      sentence, count=1, flags=re.IGNORECASE),
                    })

        # 2. am/is/are + base verb  ->  needs -ing.
        for match in re.finditer(r"\b(am|is|are)\s+([a-z]+)\b", low):
            aux, verb = match.group(1), match.group(2)
            if verb in self.IRREGULAR or verb in {"go", "come", "walk", "run", "read", "work", "play"}:
                errors.append({
                    "rule": "continuous form",
                    "message": f"After '{aux}' the verb takes -ing: '{verb}ing'.",
                    "fix": re.sub(rf"\b({aux}) {verb}\b", rf"\1 {verb}ing", sentence, count=1, flags=re.IGNORECASE),
                })

        # 3. Third-person singular agreement: he/she/it + base verb.
        for match in re.finditer(r"\b(he|she|it|this|that)\s+([a-z]+)\b", low):
            verb = match.group(2)
            if verb in {"go", "come", "eat", "like", "want", "need", "make", "take",
                        "have", "do", "read", "work", "play", "walk", "run", "see"}:
                subject = match.group(1)
                if verb in ("have", "do", "go"):
                    third = {"have": "has", "do": "does", "go": "goes"}[verb]
                    message = f"With '{subject}' use '{third}'."
                else:
                    third = verb + "s"
                    message = f"With '{subject}' the verb needs -s: '{third}'."
                errors.append({
                    "rule": "subject-verb agreement",
                    "message": message,
                    "fix": re.sub(rf"\b{re.escape(subject)} {verb}\b", f"{subject} {third}",
                                  sentence, count=1, flags=re.IGNORECASE),
                })

        # 4. Double negative.
        if re.search(r"\b(don't|doesn't|didn't|can't|won't|never)\b.*\b(no|nothing|nobody|nowhere)\b", low):
            errors.append({
                "rule": "double negative",
                "message": "Two negatives cancel out. Use only one, e.g. 'I don't want anything'.",
                "fix": None,
            })

        # 5. a/an before a vowel sound.
        for match in re.finditer(r"\ba\s+([a-z]+)", low):
            word = match.group(1)
            if self.VOWEL_SOUND.match(word) and not self.CONSONANT_SOUND.match(word):
                errors.append({
                    "rule": "article a/an",
                    "message": f"Before a vowel sound use 'an': 'an {word}'.",
                    "fix": re.sub(rf"\ba {word}\b", f"an {word}", sentence, count=1, flags=re.IGNORECASE),
                })

        # 6. "I is" / "I are".
        if re.search(r"\bi (is|are)\b", low):
            errors.append({
                "rule": "verb be agreement",
                "message": "With 'I' always use 'am'.",
                "fix": re.sub(r"\bi (is|are)\b", "I am", sentence, flags=re.IGNORECASE),
            })

        # 7. Forms of 'be' that disagree with a plural or third-person subject.
        for match in re.finditer(r"\b(they|we|you)\s+is\b", low):
            subject = match.group(1)
            errors.append({
                "rule": "subject-verb agreement",
                "message": f"With '{subject}' use 'are', not 'is'.",
                "fix": re.sub(rf"\b{subject} is\b", f"{subject} are", sentence,
                              count=1, flags=re.IGNORECASE),
            })
        for match in re.finditer(r"\b(he|she|it)\s+are\b", low):
            subject = match.group(1)
            errors.append({
                "rule": "subject-verb agreement",
                "message": f"With '{subject}' use 'is', not 'are'.",
                "fix": re.sub(rf"\b{subject} are\b", f"{subject} is", sentence,
                              count=1, flags=re.IGNORECASE),
            })

        # 8. have/has agreement.
        if re.search(r"\bi\s+has\b", low):
            errors.append({
                "rule": "subject-verb agreement",
                "message": "With 'I' use 'have', not 'has'.",
                "fix": re.sub(r"\bi has\b", "I have", sentence, flags=re.IGNORECASE),
            })

        return errors

    def correct(self, sentence):
        """Apply every fix we can find, in order. Returns (corrected, errors)."""
        errors = self.find_errors(sentence)
        corrected = sentence
        # The old code overwrote `corrected` with each error's fix, so only the
        # last fix survived ("i has went" -> "I have went"). Each pass applies
        # the first fix still present and re-derives, until nothing remains.
        for _ in range(len(errors)):
            for error in self.find_errors(corrected):
                if error["fix"]:
                    corrected = error["fix"]
                    break
            else:
                break
        return corrected, errors

    def explain_tense(self, sentence):
        tense, explanation = self.detect_tense(sentence)
        return f"'{sentence.strip()}' is in the {tense} tense: {explanation}"


# ============================================================================
# 3b. UTILITY TOOLS - deterministic helpers that do real work
# ============================================================================


def _article(word):
    """Pick 'a' or 'an' for a word by its first sound."""
    if not word:
        return "a"
    return "an" if word[0].lower() in "aeiou" else "a"


class DateTimeTool:
    """Date and time arithmetic using the standard library.

    Answers 'what is the date', 'what day was <date>', and 'how many days
    between <date> and <date>'. Results are computed, never guessed.
    """

    MONTHS = {m.lower(): i for i, m in enumerate(
        ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"], start=1)}
    WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                "Saturday", "Sunday"]

    DATE_RE = re.compile(
        r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"
        r"|\b(\d{1,2})/(\d{1,2})/(\d{4})\b"
        r"|\b([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b"
        r"|\b(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+),?\s+(\d{4})\b",
        re.IGNORECASE,
    )

    def _one(self, chunk):
        match = self.DATE_RE.search(chunk)
        if not match:
            return None
        g = match.groups()
        try:
            if g[0]:
                return date(int(g[0]), int(g[1]), int(g[2]))
            if g[3]:
                # 03/04/2024 is ambiguous; read it as month/day when that is a
                # real date (the US convention), else as day/month (13/04/2024).
                first, second, year = int(g[3]), int(g[4]), int(g[5])
                try:
                    return date(year, first, second)
                except ValueError:
                    return date(year, second, first)
            if g[6] and self.MONTHS.get(g[6].lower()):
                return date(int(g[8]), self.MONTHS[g[6].lower()], int(g[7]))
            if g[9] and self.MONTHS.get(g[10].lower()):
                return date(int(g[11]), self.MONTHS[g[10].lower()], int(g[9]))
        except ValueError:
            return None
        return None

    def all_dates(self, text):
        found = []
        for match in self.DATE_RE.finditer(text):
            day = self._one(match.group(0))
            if day:
                found.append(day)
        return found

    def handle(self, text):
        low = text.lower()
        if any(w in low for w in ("time", "clock")) and "date" not in low and not self.DATE_RE.search(low):
            now = datetime.now()
            return f"It is {now:%H:%M} ({now:%I:%M %p}) on {now:%A, %d %B %Y}."

        found = self.all_dates(low)
        if len(found) >= 2:
            a, b = found[0], found[1]
            days = abs((b - a).days)
            return (f"There are {days} days between {a.isoformat()} and {b.isoformat()} "
                    f"({days // 7} weeks and {days % 7} days).")
        if found:
            day = found[0]
            return f"{day.isoformat()} is a {self.WEEKDAYS[day.weekday()]}."

        if any(p in low for p in ("what is the date", "what's the date", "whats the date",
                                  "today's date", "todays date", "what day is it",
                                  "what day is today", "current date", "today's day")):
            now = datetime.now()
            return f"Today is {now:%A, %d %B %Y}."
        return None


class UnitConverter:
    """Convert between units of length, mass, volume, data and temperature.

    Every factor is a real constant; conversions are exact to floating point.
    """

    # unit -> (dimension, factor to the base unit of that dimension)
    UNITS = {
        # length (base: metre)
        "mm": ("length", 0.001), "millimetre": ("length", 0.001), "millimeter": ("length", 0.001),
        "cm": ("length", 0.01), "centimetre": ("length", 0.01), "centimeter": ("length", 0.01),
        "m": ("length", 1.0), "metre": ("length", 1.0), "meter": ("length", 1.0),
        "metres": ("length", 1.0), "meters": ("length", 1.0),
        "km": ("length", 1000.0), "kilometre": ("length", 1000.0), "kilometer": ("length", 1000.0),
        "in": ("length", 0.0254), "inch": ("length", 0.0254), "inches": ("length", 0.0254),
        "ft": ("length", 0.3048), "foot": ("length", 0.3048), "feet": ("length", 0.3048),
        "yd": ("length", 0.9144), "yard": ("length", 0.9144), "yards": ("length", 0.9144),
        "mi": ("length", 1609.344), "mile": ("length", 1609.344), "miles": ("length", 1609.344),
        # mass (base: kilogram)
        "mg": ("mass", 1e-6), "g": ("mass", 0.001), "gram": ("mass", 0.001), "grams": ("mass", 0.001),
        "kg": ("mass", 1.0), "kilogram": ("mass", 1.0), "kilograms": ("mass", 1.0),
        "lb": ("mass", 0.45359237), "lbs": ("mass", 0.45359237),
        "pound": ("mass", 0.45359237), "pounds": ("mass", 0.45359237),
        "oz": ("mass", 0.028349523125), "ounce": ("mass", 0.028349523125), "ounces": ("mass", 0.028349523125),
        "ton": ("mass", 1000.0), "tonne": ("mass", 1000.0), "tons": ("mass", 1000.0),
        # volume (base: litre)
        "ml": ("volume", 0.001), "millilitre": ("volume", 0.001), "milliliter": ("volume", 0.001),
        "l": ("volume", 1.0), "litre": ("volume", 1.0), "liter": ("volume", 1.0),
        "litres": ("volume", 1.0), "liters": ("volume", 1.0),
        "gal": ("volume", 3.785411784), "gallon": ("volume", 3.785411784), "gallons": ("volume", 3.785411784),
        "cup": ("volume", 0.2365882365), "cups": ("volume", 0.2365882365),
        "pint": ("volume", 0.473176473), "pints": ("volume", 0.473176473),
        "quart": ("volume", 0.946352946), "quarts": ("volume", 0.946352946),
        # data (base: byte)
        "byte": ("data", 1.0), "bytes": ("data", 1.0),
        "kb": ("data", 1024.0), "kilobyte": ("data", 1024.0), "kilobytes": ("data", 1024.0),
        "mb": ("data", 1024.0 ** 2), "megabyte": ("data", 1024.0 ** 2), "megabytes": ("data", 1024.0 ** 2),
        "gb": ("data", 1024.0 ** 3), "gigabyte": ("data", 1024.0 ** 3), "gigabytes": ("data", 1024.0 ** 3),
        "tb": ("data", 1024.0 ** 4), "terabyte": ("data", 1024.0 ** 4), "terabytes": ("data", 1024.0 ** 4),
        # time (base: second)
        "ms": ("time", 0.001), "millisecond": ("time", 0.001), "milliseconds": ("time", 0.001),
        "s": ("time", 1.0), "sec": ("time", 1.0), "second": ("time", 1.0), "seconds": ("time", 1.0),
        "min": ("time", 60.0), "minute": ("time", 60.0), "minutes": ("time", 60.0),
        "h": ("time", 3600.0), "hr": ("time", 3600.0), "hour": ("time", 3600.0), "hours": ("time", 3600.0),
        "day": ("time", 86400.0), "days": ("time", 86400.0),
        "week": ("time", 604800.0), "weeks": ("time", 604800.0),
        # speed (base: metre per second)
        "mps": ("speed", 1.0), "kph": ("speed", 1000.0 / 3600.0),
        "kmh": ("speed", 1000.0 / 3600.0), "mph": ("speed", 1609.344 / 3600.0),
        "knot": ("speed", 1852.0 / 3600.0), "knots": ("speed", 1852.0 / 3600.0),
    }
    TEMPS = {"c": "c", "celsius": "c", "centigrade": "c",
             "f": "f", "fahrenheit": "f",
             "k": "k", "kelvin": "k"}

    CONV_RE = re.compile(
        r"(?P<val>-?\d+\.?\d*)\s*(?P<u1>[a-z]+)\s*(?:to|into|in|as)\s*(?P<u2>[a-z]+)",
        re.IGNORECASE,
    )

    @staticmethod
    def _fmt(value):
        if abs(value - round(value)) < 1e-9 and abs(value) < 1e15:
            return f"{int(round(value)):,}"
        return f"{value:,.6g}"

    def _temp(self, value, a, b):
        a, b = self.TEMPS[a], self.TEMPS[b]
        celsius = value if a == "c" else (value - 32) * 5 / 9 if a == "f" else value - 273.15
        if b == "c":
            return celsius
        if b == "f":
            return celsius * 9 / 5 + 32
        return celsius + 273.15

    def handle(self, text):
        low = text.lower()
        low = re.sub(r"degrees?\s+celsius", "c", low)
        low = re.sub(r"degrees?\s+fahrenheit", "f", low)
        low = re.sub(r"degrees?\s+kelvin", "k", low)
        # "km/h" and "m/s" are written with a slash the unit reader cannot
        # parse; normalise them to their short single-token forms first.
        low = low.replace("km/h", "kmh").replace("m/s", "mps").replace("mi/h", "mph")
        match = self.CONV_RE.search(low)
        if not match:
            return None
        value = float(match.group("val"))
        u1 = match.group("u1").lower()
        u2 = match.group("u2").lower()
        if u1 in self.TEMPS or u2 in self.TEMPS:
            if u1 in self.TEMPS and u2 in self.TEMPS:
                result = self._temp(value, u1, u2)
                return f"{self._fmt(value)} degrees {u1.upper()} = {self._fmt(result)} degrees {u2.upper()}."
            return None
        if u1 in self.UNITS and u2 in self.UNITS:
            dim1, factor1 = self.UNITS[u1]
            dim2, factor2 = self.UNITS[u2]
            if dim1 != dim2:
                return None
            result = value * factor1 / factor2
            return f"{self._fmt(value)} {u1} = {self._fmt(result)} {u2}."
        return None


class NumberTool:
    """Number theory: primality, nth prime, factorial, Fibonacci, gcd and lcm."""

    @staticmethod
    def _is_prime(n):
        """Deterministic Miller-Rabin (exact for n < 2^64, near-certain above).
        Trial division cost O(sqrt n) and froze the whole server for big n."""
        if n < 2:
            return False
        for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            if n % p == 0:
                return n == p
        d, r = n - 1, 0
        while d % 2 == 0:
            d //= 2
            r += 1
        for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            x = pow(a, d, n)
            if x == 1 or x == n - 1:
                continue
            for _ in range(r - 1):
                x = (x * x) % n
                if x == n - 1:
                    break
            else:
                return False
        return True

    def _nth_prime(self, n):
        """Sieve the first n primes in near-linear time. The old trial-division
        loop needed ~4.8 s for n=100000 and blocked every chat request."""
        if n < 1:
            return None
        if n <= 6:
            return (2, 3, 5, 7, 11, 13)[n - 1]
        # nth prime < n(ln n + ln ln n) for n >= 6.
        limit = int(n * (math.log(n) + math.log(math.log(n)))) + 10
        sieve = bytearray(b"\x01") * (limit + 1)
        sieve[0:2] = b"\x00\x00"
        for i in range(2, int(limit ** 0.5) + 1):
            if sieve[i]:
                start = i * i
                sieve[start::i] = b"\x00" * ((limit - start) // i + 1)
        count = 0
        for i, flag in enumerate(sieve):
            if flag:
                count += 1
                if count == n:
                    return i
        return None

    @staticmethod
    def _fib(n):
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        return a

    def handle(self, text):
        low = text.lower()
        match = re.search(r"\bis\s+(\d+)\s+(?:a\s+|an\s+)?prime\b", low)
        if match:
            n = int(match.group(1))
            return f"{n} is {'a prime number' if self._is_prime(n) else 'not a prime number'}."

        match = (re.search(r"\b(\d+)(?:st|nd|rd|th)?\s+prime\b", low)
                 or re.search(r"\b(\d+)(?:st|nd|rd|th)?\s+prime number\b", low))
        if match:
            n = int(match.group(1))
            if n < 1 or n > 100000:
                return None
            return f"The {n}th prime number is {self._nth_prime(n)}."

        match = (re.search(r"\bfactorial(?:\s+of)?\s+(\d+)\b", low)
                 or re.search(r"\b(\d+)\s+factorial\b", low))
        if match:
            n = int(match.group(1))
            if n > 500:
                return None
            value = math.factorial(n)
            if n > 20:
                return f"{n}! has {len(str(value))} digits."
            return f"{n}! = {value:,}."

        match = (re.search(r"\bfibonacci(?:\s+(?:number|term|of))?\s+(\d+)\b", low)
                 or re.search(r"\b(\d+)(?:st|nd|rd|th)?\s+fibonacci\b", low))
        if match:
            n = int(match.group(1))
            if n > 1000:
                return None
            return f"Fibonacci number {n} is {self._fib(n):,}."

        match = re.search(r"\b(?:gcd|hcf|greatest common divisor)\b.*?(\d+)\D+(\d+)", low)
        if match:
            a, b = int(match.group(1)), int(match.group(2))
            return f"The greatest common divisor of {a} and {b} is {math.gcd(a, b)}."

        match = re.search(r"\b(?:lcm|least common multiple)\b.*?(\d+)\D+(\d+)", low)
        if match:
            a, b = int(match.group(1)), int(match.group(2))
            if a == 0 or b == 0:
                return "The least common multiple is 0."
            return f"The least common multiple of {a} and {b} is {abs(a * b) // math.gcd(a, b)}."

        match = (re.search(r"\bcombinations?\s+of\s+(\d+)\D+(\d+)", low)
                 or re.search(r"\b(\d+)\s+choose\s+(\d+)\b", low))
        if match:
            n, k = int(match.group(1)), int(match.group(2))
            if 0 <= k <= n <= 10000:
                return f"There are {math.comb(n, k):,} ways to choose {k} things from {n}."

        match = (re.search(r"\bpermutations?\s+of\s+(\d+)\D+(\d+)", low)
                 or re.search(r"\b(\d+)\s+permute\s+(\d+)\b", low))
        if match:
            n, k = int(match.group(1)), int(match.group(2))
            if 0 <= k <= n <= 10000:
                return (f"There are {math.perm(n, k):,} ordered ways to arrange "
                        f"{k} things from {n}.")
        return None


class ListTool:
    """Statistics and ordering over a list of numbers the user supplies."""

    KEYWORDS = ("sum", "total", "mean", "average", "median", "minimum",
                "maximum", "min", "max", "sort", "order", "product", "range",
                "variance", "standard deviation", "std", "deviation", "mode")
    _KEYWORD_RE = re.compile(
        r"\b(" + "|".join(KEYWORDS) + r")\b(.*)")

    def handle(self, text):
        low = text.lower()
        match = self._KEYWORD_RE.search(low)
        if not match:
            return None
        numbers = [float(x) for x in re.findall(r"-?\d+\.?\d*", match.group(2))]
        if len(numbers) < 2:
            return None
        op = match.group(1)

        def tidy(values):
            return ", ".join(self._fmt(v) for v in values)

        if op in ("sum", "total"):
            return f"The sum is {self._fmt(sum(numbers))}."
        if op in ("mean", "average"):
            return f"The average is {self._fmt(sum(numbers) / len(numbers))}."
        if op == "median":
            ordered = sorted(numbers)
            mid = len(ordered) // 2
            median = (ordered[mid] if len(ordered) % 2
                      else (ordered[mid - 1] + ordered[mid]) / 2)
            return f"The median is {self._fmt(median)}."
        if op in ("minimum", "min"):
            return f"The minimum is {self._fmt(min(numbers))}."
        if op in ("maximum", "max"):
            return f"The maximum is {self._fmt(max(numbers))}."
        if op in ("sort", "order"):
            return f"Sorted: {tidy(sorted(numbers))}."
        if op == "product":
            result = 1.0
            for value in numbers:
                result *= value
            return f"The product is {self._fmt(result)}."
        if op == "range":
            return f"The range is {self._fmt(max(numbers) - min(numbers))}."
        if op == "variance":
            mean = sum(numbers) / len(numbers)
            var = sum((x - mean) ** 2 for x in numbers) / len(numbers)
            return f"The variance is {self._fmt(var)}."
        if op in ("standard deviation", "std", "deviation"):
            mean = sum(numbers) / len(numbers)
            var = sum((x - mean) ** 2 for x in numbers) / len(numbers)
            return f"The standard deviation is {self._fmt(math.sqrt(var))}."
        if op == "mode":
            counts = Counter(numbers)
            top = max(counts.values())
            modes = sorted(v for v, c in counts.items() if c == top)
            if len(modes) == 1:
                return f"The mode is {self._fmt(modes[0])}."
            return f"The modes are {', '.join(self._fmt(v) for v in modes)}."
        return None

    @staticmethod
    def _fmt(value):
        if abs(value - round(value)) < 1e-9 and abs(value) < 1e15:
            return str(int(round(value)))
        return f"{value:g}"


class TextTool:
    """Deterministic string operations: reverse, count, case, palindrome, hash,
    base64, URL encode/decode, find/replace. These always work — unlike the
    small generative model — so route text tasks here instead of hallucinating."""

    def handle(self, text):
        low = text.lower()
        body = text.split(":", 1)[1].strip() if ":" in text else ""

        match = re.search(r"([\w'\- ]+?)\s+(?:a\s+|is\s+a\s+)?palindrome", low)
        if match:
            candidate = (body or match.group(1)).strip()
            clean = re.sub(r"[^a-z0-9]", "", candidate.lower())
            if not clean:
                return None
            ok = clean == clean[::-1]
            return f"'{candidate}' {'is' if ok else 'is not'} a palindrome."

        if "reverse" in low:
            target = body or re.sub(
                r".*?reverse(?:\s+the\s+(?:string|text|word|letters))?\s*[:\-]?\s*",
                "", text, flags=re.IGNORECASE).strip()
            if not target:
                return None
            return f"Reversed: {target[::-1]}"

        if "how many words" in low or "count the words" in low or "word count" in low:
            target = body or re.sub(
                r".*?(?:how many words(?: are)?(?: in)?|count the words(?: in)?|word count(?: of)?)\s*",
                "", text, flags=re.IGNORECASE).strip()
            if not target:
                return None
            return f"That is {len(target.split())} word(s)."

        if "how many characters" in low or "how many letters" in low or "character count" in low:
            target = body or re.sub(
                r".*?(?:how many (?:characters|letters)(?: are)?(?: in)?|character count(?: of)?)\s*",
                "", text, flags=re.IGNORECASE).strip()
            if not target:
                return None
            if "letters" in low:
                return f"That is {len(re.sub(r'[^a-z]', '', target.lower()))} letter(s)."
            return f"That is {len(target)} character(s)."

        for word, transform in (("uppercase", str.upper), ("upper case", str.upper),
                                ("lowercase", str.lower), ("lower case", str.lower),
                                ("title case", str.title), ("titlecase", str.title)):
            if word in low:
                target = body or re.sub(
                    rf".*?{word}\s*(?:of)?\s*[:\-]?\s*", "", text, flags=re.IGNORECASE).strip()
                if not target:
                    return None
                return f"{target} -> {transform(target)}"

        if "base64 encode" in low or "encode base64" in low:
            target = body or re.sub(
                r".*?(?:base64 encode|encode base64)\s*(?:of)?\s*[:\-]?\s*",
                "", text, flags=re.IGNORECASE).strip()
            if not target:
                return None
            import base64
            return base64.b64encode(target.encode()).decode()

        if "base64 decode" in low or "decode base64" in low:
            target = body or re.sub(
                r".*?(?:base64 decode|decode base64)\s*(?:of)?\s*[:\-]?\s*",
                "", text, flags=re.IGNORECASE).strip()
            if not target:
                return None
            import base64
            try:
                return base64.b64decode(target.encode()).decode()
            except Exception:
                return "I could not decode that base64 text."

        if "url encode" in low or "encode url" in low:
            target = body or re.sub(
                r".*?(?:url encode|encode url)\s*(?:of)?\s*[:\-]?\s*",
                "", text, flags=re.IGNORECASE).strip()
            if not target:
                return None
            import urllib.parse
            return urllib.parse.quote(target)

        if "url decode" in low or "decode url" in low:
            target = body or re.sub(
                r".*?(?:url decode|decode url)\s*(?:of)?\s*[:\-]?\s*",
                "", text, flags=re.IGNORECASE).strip()
            if not target:
                return None
            import urllib.parse
            try:
                return urllib.parse.unquote(target)
            except Exception:
                return "I could not decode that URL."

        if "hash" in low:
            for algo in ("sha256", "sha1", "md5"):
                if algo in low:
                    target = body or re.sub(
                        rf".*?(?:{algo}(?:\s+hash)?|hash.*?{algo})\s*(?:of)?\s*[:\-]?\s*",
                        "", text, flags=re.IGNORECASE).strip()
                    if not target:
                        return None
                    import hashlib
                    return hashlib.new(algo, target.encode()).hexdigest()

        if "replace" in low:
            m = re.search(r"replace\s+['\"](.*?)['\"]\s+(?:with|to)\s+['\"](.*?)['\"]\s*(?:in|of)?\s*['\"](.*?)['\"]", low)
            if m:
                old, new, target = m.group(1), m.group(2), m.group(3)
                return target.replace(old, new)
            m = re.search(r"replace\s+['\"](.*?)['\"]\s+(?:with|to)\s+['\"](.*?)['\"]", low)
            if m:
                old, new = m.group(1), m.group(2)
                return f"(replace '{old}' with '{new}' — but I need the target text too, e.g. \"replace 'cat' with 'dog' in 'the cat sat'\")"
        return None


class FindReplaceTool:
    """Deprecated alias kept for any external references."""
    def handle(self, text):
        return TextTool().handle(text)


# ============================================================================
# 4. KNOWLEDGE GRAPH - entities, typed relations, multi-hop reasoning
# ============================================================================


class KnowledgeGraph:
    """A directed graph of facts, supporting multi-hop queries.

    Relations are stored as (subject) -[relation]-> (object). Path finding uses
    breadth-first search so the assistant can chain facts together instead of
    only reading one line at a time.
    """

    def __init__(self):
        self.attributes = defaultdict(dict)     # entity -> {attr: value}
        self.edges = defaultdict(list)          # subject -> [(relation, object)]
        self._names = []                        # cached entities(), longest first
        self._adjacency = {}                    # cached undirected BFS adjacency
        self._dirty = True
        self._seed()
        self._rebuild()

    def _rebuild(self):
        """Rebuild the derived indexes once, after a burst of add() calls."""
        names = set(self.edges.keys()) | set(self.attributes.keys())
        for edges in self.edges.values():
            for _, obj in edges:
                names.add(obj)
        self._names = sorted(names, key=len, reverse=True)
        self._name_set = set(self._names)
        adjacency = defaultdict(list)
        for subject, edges in self.edges.items():
            for relation, obj in edges:
                triple = (subject, relation, obj)
                adjacency[subject].append((obj, triple))
                adjacency[obj].append((subject, triple))
        self._adjacency = adjacency
        self._dirty = False

    def add(self, subject, relation, obj):
        subject, obj = subject.lower().strip(), obj.lower().strip()
        if (relation, obj) not in self.edges[subject]:
            self.edges[subject].append((relation, obj))
            self._dirty = True

    def set_attr(self, entity, key, value):
        self.attributes[entity.lower().strip()][key.lower().strip()] = value
        # The entity list and adjacency indexes are cached; a new attribute can
        # introduce a new entity, so the cache must be rebuilt.
        self._dirty = True

    def attribute(self, entity, key):
        return self.attributes.get(entity.lower().strip(), {}).get(key.lower().strip())

    def neighbours(self, entity):
        return list(self.edges.get(entity.lower().strip(), []))

    def find(self, subject, relation=None):
        subject = subject.lower().strip()
        results = []
        for rel, obj in self.edges.get(subject, []):
            if relation is None or rel == relation:
                results.append(obj)
        return results

    def entities(self):
        """Every name that appears in the graph, longest first."""
        if self._dirty:
            self._rebuild()
        return self._names

    def has_entity(self, name):
        """True when `name` (in any plural/case form) is an entity in the graph."""
        if self._dirty:
            self._rebuild()
        return self._norm(name) in self._name_set

    def path(self, start, target, max_hops=4):
        """BFS for the shortest chain of relations linking two entities.

        Traversal is undirected so 'how is X related to Y' works either way
        round; each hop is reported as the fact that was actually stored.
        """
        start, target = start.lower().strip(), target.lower().strip()
        if self._dirty:
            self._rebuild()
        adjacency = self._adjacency
        queue = deque([(start, [])])
        seen = {start}
        while queue:
            node, trail = queue.popleft()
            if node == target and trail:
                return trail
            if len(trail) >= max_hops:
                continue
            for neighbour, triple in adjacency.get(node, []):
                if neighbour not in seen:
                    seen.add(neighbour)
                    queue.append((neighbour, trail + [triple]))
        return None

    # -- inference ---------------------------------------------------------

    def _norm(self, word):
        """Lower-case an entity name and fold a plural into its singular."""
        name = re.sub(r"\s+", " ", str(word).lower().strip())
        if name in self._name_set:
            return name
        if name.endswith("s") and name[:-1] in self._name_set:
            return name[:-1]
        return name

    def supersets(self, entity, max_hops=6):
        """Every category an entity belongs to, by following 'is a' upwards."""
        node = self._norm(entity)
        out, seen, queue = [], {node}, deque([node])
        while queue:
            current = queue.popleft()
            if len(out) >= 64:
                break
            for relation, obj in self.edges.get(current, []):
                if relation in ("is a", "is an") and obj not in seen:
                    seen.add(obj)
                    out.append(obj)
                    queue.append(obj)
        return out

    def is_a(self, subject, category, max_hops=8):
        """Is `subject` a `category`? Returns (bool, chain) with the real path."""
        start, target = self._norm(subject), self._norm(category)
        queue = deque([(start, [start])])
        seen = {start}
        while queue:
            node, chain = queue.popleft()
            if node == target and len(chain) > 1:
                return True, chain
            if len(chain) > max_hops:
                continue
            for relation, obj in self.edges.get(node, []):
                if relation in ("is a", "is an") and obj not in seen:
                    seen.add(obj)
                    queue.append((obj, chain + [obj]))
        return False, []

    def describe(self, entity):
        """Direct relations for an entity, plus one inherited category line."""
        node = self._norm(entity)
        own = list(self.edges.get(node, []))
        inherited = []
        for category in self.supersets(node)[:1]:
            for relation, obj in self.edges.get(category, []):
                if relation not in ("is a", "is an"):
                    inherited.append((relation, obj))
        return node, own, inherited

    def _seed(self):
        """A small hand-written world so multi-hop reasoning has something to do."""
        facts = [
            ("sun", "is a", "star"), ("moon", "orbits", "earth"),
            ("earth", "orbits", "sun"), ("earth", "is a", "planet"),
            ("mars", "is a", "planet"), ("mars", "orbits", "sun"),
            ("jupiter", "is a", "planet"), ("jupiter", "orbits", "sun"),
            ("water", "is made of", "hydrogen"), ("water", "is made of", "oxygen"),
            ("hydrogen", "is a", "gas"), ("oxygen", "is a", "gas"),
            ("dog", "is a", "animal"), ("cat", "is a", "animal"),
            ("whale", "is a", "mammal"), ("dog", "is a", "mammal"),
            ("cat", "is a", "mammal"), ("mammal", "is a", "animal"),
            ("animal", "is a", "living thing"), ("plant", "is a", "living thing"),
            ("tree", "is a", "plant"), ("rose", "is a", "plant"),
            ("python", "is a", "programming language"),
            ("python", "created by", "guido van rossum"),
            ("guido van rossum", "created", "python"),
            ("transformer", "is a", "neural network"),
            ("neural network", "is a", "model"), ("model", "learns from", "data"),
            ("shakespeare", "wrote", "hamlet"), ("shakespeare", "wrote", "macbeth"),
            ("hamlet", "is a", "play"), ("macbeth", "is a", "play"),
            ("paris", "is capital of", "france"),
            ("tokyo", "is capital of", "japan"),
            ("london", "is capital of", "england"),
            ("france", "is in", "europe"), ("japan", "is in", "asia"),
            ("england", "is in", "europe"),
            # -- geography --------------------------------------------------
            ("madrid", "is capital of", "spain"),
            ("rome", "is capital of", "italy"),
            ("berlin", "is capital of", "germany"),
            ("new delhi", "is capital of", "india"),
            ("beijing", "is capital of", "china"),
            ("washington", "is capital of", "the united states"),
            ("ottawa", "is capital of", "canada"),
            ("canberra", "is capital of", "australia"),
            ("cairo", "is capital of", "egypt"),
            ("brasilia", "is capital of", "brazil"),
            ("moscow", "is capital of", "russia"),
            ("spain", "is in", "europe"), ("italy", "is in", "europe"),
            ("germany", "is in", "europe"), ("russia", "is in", "europe"),
            ("china", "is in", "asia"), ("india", "is in", "asia"),
            ("egypt", "is in", "africa"), ("canada", "is in", "north america"),
            ("the united states", "is in", "north america"),
            ("brazil", "is in", "south america"), ("australia", "is in", "oceania"),
            # -- living things ---------------------------------------------
            ("human", "is a", "mammal"), ("lion", "is a", "mammal"),
            ("tiger", "is a", "mammal"), ("elephant", "is a", "mammal"),
            ("dolphin", "is a", "mammal"), ("bear", "is a", "mammal"),
            ("horse", "is a", "mammal"), ("cow", "is a", "mammal"),
            ("mouse", "is a", "mammal"), ("rabbit", "is a", "mammal"),
            ("lion", "is a", "animal"), ("tiger", "is a", "animal"),
            ("elephant", "is a", "animal"), ("human", "is a", "animal"),
            ("fish", "is a", "animal"), ("bird", "is a", "animal"),
            ("insect", "is a", "animal"), ("reptile", "is a", "animal"),
            ("amphibian", "is a", "animal"), ("mammal", "is a", "animal"),
            ("salmon", "is a", "fish"), ("shark", "is a", "fish"),
            ("whale", "is a", "animal"), ("eagle", "is a", "bird"),
            ("penguin", "is a", "bird"), ("sparrow", "is a", "bird"),
            ("snake", "is a", "reptile"), ("frog", "is a", "amphibian"),
            ("grass", "is a", "plant"), ("flower", "is a", "plant"),
            ("rose", "is a", "flower"), ("oak", "is a", "tree"),
            # -- matter and science ----------------------------------------
            ("ice", "is a", "solid"), ("water", "is a", "liquid"),
            ("steam", "is a", "gas"), ("gold", "is a", "metal"),
            ("iron", "is a", "metal"), ("silver", "is a", "metal"),
            ("copper", "is a", "metal"), ("helium", "is a", "gas"),
            ("nitrogen", "is a", "gas"), ("electron", "is a", "particle"),
            ("proton", "is a", "particle"), ("atom", "is made of", "proton"),
            ("atom", "is made of", "electron"), ("molecule", "is made of", "atom"),
            # -- maths and shapes ------------------------------------------
            ("triangle", "is a", "shape"), ("circle", "is a", "shape"),
            ("square", "is a", "shape"), ("rectangle", "is a", "shape"),
            ("hexagon", "is a", "shape"), ("one", "is a", "number"),
            ("zero", "is a", "number"), ("five", "is a", "number"),
            ("integer", "is a", "number"), ("fraction", "is a", "number"),
            # -- technology -------------------------------------------------
            ("java", "is a", "programming language"),
            ("javascript", "is a", "programming language"),
            ("c", "is a", "programming language"),
            ("computer", "is a", "machine"), ("algorithm", "is a", "process"),
            ("http", "is a", "protocol"), ("internet", "is a", "network"),
            ("cpu", "is a", "processor"),
            # -- science and biochemistry ----------------------------------
            ("physics", "is a", "science"), ("chemistry", "is a", "science"),
            ("biology", "is a", "science"), ("biochemistry", "is a", "science"),
            ("computer science", "is a", "science"), ("mathematics", "is a", "science"),
            ("carbohydrate", "is a", "biomolecule"), ("protein", "is a", "biomolecule"),
            ("lipid", "is a", "biomolecule"), ("nucleic acid", "is a", "biomolecule"),
            ("biomolecule", "is a", "molecule"),
            ("glucose", "is a", "carbohydrate"), ("sucrose", "is a", "carbohydrate"),
            ("starch", "is a", "carbohydrate"), ("cellulose", "is a", "carbohydrate"),
            ("glycogen", "is a", "carbohydrate"),
            ("dna", "is a", "nucleic acid"), ("rna", "is a", "nucleic acid"),
            ("amino acid", "is a", "molecule"), ("atp", "is a", "nucleotide"),
            ("nucleotide", "is a", "molecule"),
            ("enzyme", "is a", "protein"), ("enzyme", "is a", "catalyst"),
            ("catalyst", "is a", "substance"), ("hemoglobin", "is a", "protein"),
            ("neuron", "is a", "cell"), ("mitochondria", "is an", "organelle"),
            ("mitochondrion", "is an", "organelle"),
            ("nucleus", "is an", "organelle"), ("ribosome", "is an", "organelle"),
            ("chloroplast", "is an", "organelle"),
        ]
        for subject, relation, obj in facts:
            self.add(subject, relation, obj)


# ============================================================================
# 5. REASONER - intent, planning, tool use, transparent trace
# ============================================================================


class Brain:
    """Coordinates memory, calculator, grammar and the knowledge graph.

    `think()` returns (answer, trace). The trace lists the reasoning steps that
    actually ran, so the assistant can show its work instead of asserting an
    answer.
    """

    # The extra deterministic tools live in their own module so this file
    # stays readable. They are ordinary brain tools: they are tried after the
    # built-in ones (which already cover arithmetic, dates and statistics) but
    # before plugins and skills, so they can never shadow the core brain.
    EXTRA_TOOL_INTENTS = {
        "SequenceTool": "series",
        "SequenceCompletionTool": "sequence",
        "DateMathTool": "dates",
        "NumberBaseTool": "base",
        "TextStatsTool": "textstats",
        "StringCraftTool": "strings",
        "StatisticsTool": "stats",
        "RatioTool": "ratio",
        "ClockMathTool": "clock",
        "UnitLogicTool": "unitlogic",
    }

    def __init__(self, memory_path=MEMORY_PATH, allow_web=False):
        self.memory = Memory(memory_path)
        self.calculator = Calculator()
        self.grammar = GrammarEngine()
        self.kg = KnowledgeGraph()
        self.clock = DateTimeTool()
        self.units = UnitConverter()
        self.numbers = NumberTool()
        self.lists = ListTool()
        self.text = TextTool()
        self.last_intent = "unknown"
        # Extra tools, built lazily and defensively: a missing or broken
        # module must cost a capability, never a crash.
        self.extra_tools = []
        for tool_class in EXTRA_TOOL_CLASSES:
            intent = self.EXTRA_TOOL_INTENTS.get(tool_class.__name__)
            if intent is None:
                continue
            try:
                self.extra_tools.append((intent, tool_class()))
            except Exception:
                continue
        self._extra_cache = None
        # The brain itself stays offline; this only tells the introspection
        # answer whether the chatbot around it has web lookup switched on.
        self.allow_web = bool(allow_web)
        # Extensible offline capabilities: markdown skills in `skills/` and
        # drop-in python plugins in `plugins/`. Both load gracefully and stay
        # empty (never crash) when the folder is missing or unreadable.
        self.skills = SkillsEngine(os.path.join(HERE, "skills"))
        self.plugins = PluginManager(os.path.join(HERE, "plugins"))

    # -- intent helpers ----------------------------------------------------

    @staticmethod
    def _has(text, *phrases):
        return any(re.search(rf"\b{re.escape(p)}\b", text) for p in phrases)

    @staticmethod
    def _after_colon(text):
        """Return whatever follows the first ':' if there is one, else the text."""
        return text.split(":", 1)[1] if ":" in text else text

    @staticmethod
    def _fix_rel(relation, obj):
        """Fix 'is a' to 'is an' before a vowel sound when printing a fact."""
        if relation == "is a" and obj[:1] in "aeiou":
            return "is an"
        return relation

    # -- intent detection --------------------------------------------------

    RECALL_PHRASES = (
        "do you remember", "what do you know about me", "what is my", "whats my",
        "what's my", "who am i", "my name", "my profile", "my favorite",
        "my favourite", "what do i like", "what do i love", "what do i know",
        "what do i have", "what have i told you", "recall",
    )
    CALC_KEYWORDS = (
        "plus", "minus", "times", "multiply", "multiplied", "divide", "divided",
        "add", "subtract", "calculate", "compute", "sum of", "product of",
        "square root", "percent of", "power of", "modulo",
    )

    def _detect_intent(self, text):
        intents = self._candidate_intents(text)
        return intents[0] if intents else "unknown"

    def _candidate_intents(self, text):
        """Every tool worth trying, most likely first.

        Several tools can apply to one sentence ("sum of 3 and 4" is both
        arithmetic and a list operation), so the reasoner tries them in order
        and stops at the first that actually produces an answer.
        """
        low = text.lower().strip()
        out = []

        def add(name):
            if name not in out:
                out.append(name)

        if re.match(
                r"^\s*(?:please\s+)?(?:remember|note|keep in mind)\b", low):
            add("remember")
        if self._has(low, *self.RECALL_PHRASES):
            add("recall")
        if (re.match(
                r"^\s*(?:please\s+)?(?:correct|fix|check|proofread)\s+"
                r"(?:(?:this|it)\b\s*(?::|$|(?:sentence|text|grammar|phrase|"
                r"spelling|wording)\b)|"
                r"(?:the|my)\s+(?:grammar|sentence|text|spelling|wording|"
                r"english|writing)\b|grammar\b)", low)
                or self._has(low, "check grammar")
                or re.match(
                    r"^\s*is\s+(?:this|the following)\s+"
                    r"(?:sentence\s+|text\s+|grammar\s+)?"
                    r"(?:right|correct|grammatical)\b", low)
                or ("grammar" in low
                    and self._has(low, "correct", "fix", "check", "right"))):
            add("grammar_correct")
        if self._has(low, "tense", "what tense") and re.search(
                r"\b(is|are|was|were|has|have|will|\w+ed)\b", low):
            add("grammar_tense")
        if self._is_capabilities(low):
            add("capabilities")
        if self._is_datetime(low):
            add("datetime")
        if self._is_isa(low):
            add("graph_isa")
        if self._is_convert(low):
            add("convert")
        if self._is_number(low):
            add("number")
        if self._is_list(low):
            add("list")
        if self._is_text(low):
            add("text")
        if (re.search(r"\b\d+\s*[+\-*/^%]\s*\d", low)
                or self._has(low, *self.CALC_KEYWORDS)
                # "20% of 80" / "20 % of 80": the percent sign with a following
                # 'of' is a proportion, so route it here. (Requiring 'of' keeps
                # things like "I got 100% on the test" out of the calculator.)
                or re.search(r"\d+(?:\.\d+)?\s*%\s+of\b", low)
                # Function-only expressions ('sqrt(144)', 'min(3, 4)',
                # 'pow(2, 3)') carry no operator symbol and match no keyword,
                # yet the calculator's own gate accepts them. Route them here
                # too or they fall through to a slow web-backed define.
                or re.search(r"\b(?:sqrt|abs|round|min|max|floor|ceil|pow)\s*\(", low)
                or re.search(r"\bpi\b", low)):
            add("calculate")
        if self._has(low, "related", "connected", "relationship", "link between",
                    "how is", "connection between"):
            add("graph_path")
        if re.match(r"^(what is|what are|whats|what's|define|tell me about|who is|who was)\b", low):
            add("graph_define")
        # The extra deterministic tools are tried after the built-in ones but
        # before plugins and skills: they are core brain capabilities, and a
        # plugin or skill must never shadow them.
        for intent in self._extra_claims(low):
            add(intent)
        # Plugins are tried after every built-in tool, skills last: both are
        # honest local fallbacks that must never shadow the core brain.
        for _name, _plugin in self.plugins.matches(low):
            add(f"plugin:{_name}")
        if self.skills.match(low):
            add("skill")
        return out

    def _extra_claims(self, low):
        """Which extra tools recognise this message?

        The tools are pure functions of the message, so the answer is computed
        once per message and cached: the intent list and the handler that
        runs later then agree on exactly the same text.
        """
        cached = self._extra_cache
        if cached is not None and cached[0] == low:
            return [intent for intent, _answer in cached[1]]
        claims = []
        for intent, tool in self.extra_tools:
            try:
                answer = tool.handle(low)
            except Exception:
                answer = None
            if answer:
                claims.append((intent, answer))
        self._extra_cache = (low, claims)
        return [intent for intent, _answer in claims]

    # -- intent predicates -------------------------------------------------

    def _is_capabilities(self, low):
        return self._has(low, "what can you do", "what are you able to do",
                         "what are your abilities", "what can you help with",
                         "your capabilities", "list your skills", "what can u do")

    def _is_datetime(self, low):
        if self.clock.DATE_RE.search(low):
            return True
        return any(p in low for p in (
            "what is the date", "what's the date", "whats the date", "today's date",
            "todays date", "what day is it", "what day is today", "current date",
            "what time is it", "what's the time", "whats the time", "days between",
            "how many days"))

    def _is_isa(self, low):
        return bool(
            re.match(r"^is\s+(?:a|an)\s+[a-z][\w'\-]*\s+(?:a|an)\s+[a-z]", low)
            or re.match(r"^(?:is|are)\s+[a-z][\w'\-]*\s+[a-z][\w'\-]*\s*\??$", low)
            or re.match(r"^(?:is|are)\s+[a-z][\w'\-]*\s+(?:a|an)\s+[a-z]", low))

    def _is_convert(self, low):
        if "convert" in low:
            return True
        norm = re.sub(r"degrees?\s+celsius", "c", low)
        norm = re.sub(r"degrees?\s+fahrenheit", "f", norm)
        norm = re.sub(r"degrees?\s+kelvin", "k", norm)
        return bool(self.units.CONV_RE.search(norm))

    def _is_number(self, low):
        return bool(
            re.search(r"\b\d+\s+(?:a\s+)?prime\b", low)
            or re.search(r"\bprime\b", low)
            or re.search(r"\bfactorial\b", low)
            or re.search(r"\bfibonacci\b", low)
            or re.search(r"\b(gcd|hcf|lcm)\b", low)
            or re.search(r"\bgreatest common divisor\b", low)
            or re.search(r"\bleast common multiple\b", low)
            or re.search(r"\bcombinations?\b", low)
            or re.search(r"\bpermutations?\b", low)
            or re.search(r"\b\d+\s+choose\s+\d+\b", low))

    def _is_list(self, low):
        if not re.search(r"\b(" + "|".join(ListTool.KEYWORDS) + r")\b", low):
            return False
        return len(re.findall(r"-?\d+\.?\d*", low)) >= 2

    def _is_text(self, low):
        return any(p in low for p in (
            "reverse the", "reverse:", "count the words", "count words",
            "how many words", "how many characters", "how many letters",
            "palindrome", "uppercase", "upper case", "lowercase", "lower case",
            "title case", "titlecase", "base64 encode", "encode base64",
            "base64 decode", "decode base64", "url encode", "encode url",
            "url decode", "decode url", "sha256", "sha1", "md5", "hash",
            "replace", "find and replace"))

    # -- main entry point --------------------------------------------------

    def think(self, text):
        trace = []

        # Always harvest facts the user volunteers; flush them to disk once at
        # the end so a message never rewrites the whole memory file twice.
        extracted = self.memory.extract(text, save=False)
        self._pending_extracted = extracted
        for fact in extracted:
            trace.append(f"memory: stored {fact['text']}")

        handlers = {
            "remember": self._do_remember,
            "recall": self._do_recall,
            "grammar_correct": self._do_correct,
            "grammar_tense": self._do_tense,
            "calculate": self._do_calculate,
            "graph_path": self._do_path,
            "graph_define": self._do_define,
            "capabilities": self._do_capabilities,
            "datetime": self._do_datetime,
            "convert": self._do_convert,
            "number": self._do_number,
            "list": self._do_list,
            "text": self._do_text,
            "graph_isa": self._do_isa,
        }
        for intent, _tool in self.extra_tools:
            handlers[intent] = self._do_extra

        for _pname in self.plugins.plugins:
            def _run_plugin(text, trace, name=_pname):
                return self._do_plugin(name, text, trace)
            handlers[f"plugin:{_pname}"] = _run_plugin
        handlers["skill"] = self._do_skill

        try:
            # Try each plausible tool until one has something real to say.
            for intent in self._candidate_intents(text):
                answer = handlers[intent](text, trace)
                if answer is not None:
                    self.last_intent = intent
                    return answer, [f"intent: {intent}"] + trace

            if extracted:
                listed = "; ".join(f["text"] for f in extracted)
                trace.append("answer: acknowledged stored fact")
                self.last_intent = "acknowledge"
                return (f"Got it - I will remember that ({listed}).",
                        ["intent: acknowledge"] + trace)

            trace.append("no tool matched; handing off to language layer")
            self.last_intent = "unknown"
            return None, ["intent: unknown"] + trace
        finally:
            self.memory.flush()

    # -- handlers ----------------------------------------------------------

    def _do_extra(self, text, trace):
        """Run one of the extra deterministic tools.

        The tool was already run once while the intents were being decided, so
        the answer comes from that cache and the two can never disagree.
        """
        key = text.lower().strip()
        cached = self._extra_cache
        if cached is None or cached[0] != key:
            return None
        for intent, answer in cached[1]:
            trace.append(f"tool: {intent} answered")
            return answer
        return None

    def _do_remember(self, text, trace):
        content = re.sub(r"^\s*(please\s+)?(remember|note|keep in mind)\s*(that\s+)?",
                         "", text, flags=re.IGNORECASE).strip()
        if not content:
            return None
        if getattr(self, "_pending_extracted", None):
            # think() already pulled structured facts out of this sentence.
            # The note is still offered to remember(): it may carry content the
            # fact extraction truncated ("...and my favorite planet is Mars"),
            # and remember() itself skips anything already covered. The reply
            # always acknowledges the memory - the fact was just stored.
            trace.append("memory: fact extracted; note deduplicated against it")
            self.memory.remember(content, save=False)
            return "I will remember that."
        stored = self.memory.remember(content)
        if not stored:
            return f"I already know: {content}"
        trace.append(f"memory: noted '{content}'")
        return f"I will remember: {content}"

    def _do_recall(self, text, trace):
        profile = self.memory.profile()
        hits = self.memory.recall(text)
        if self._has(text.lower(), "name"):
            name = self.memory.fact("name")
            if name:
                trace.append("memory: recalled name")
                return f"Your name is {name}."
        if hits:
            trace.append(f"memory: recalled {len(hits)} item(s)")
            return "Here is what I remember: " + "; ".join(hits) + "."
        if profile:
            trace.append("memory: profile lookup")
            return "This is what I know about you: " + "; ".join(profile) + "."
        trace.append("memory: nothing stored")
        return "I do not have anything stored about you yet. Tell me and I will remember it."

    def _do_correct(self, text, trace):
        stripped = re.sub(
            r"^\s*(please\s+)?(correct|fix|check)\s*(this|the grammar|grammar)?\s*[:\-]?\s*",
            "", text, flags=re.IGNORECASE)
        sentence = self._after_colon(stripped).strip()
        if not sentence:
            return None
        corrected, errors = self.grammar.correct(sentence)
        trace.append(f"grammar: {len(errors)} issue(s) found")
        if not errors:
            return f"'{sentence}' looks grammatically correct to me."
        lines = [f"Corrected: {corrected}"] + [f"- {e['message']}" for e in errors]
        return "\n".join(lines)

    def _do_tense(self, text, trace):
        stripped = re.sub(r"^.*?\btense\b", "", text, flags=re.IGNORECASE)
        sentence = self._after_colon(stripped)
        sentence = re.sub(r"^\s*(is|are|was|were|of|in|the|this|sentence)\b\s*", "",
                          sentence, flags=re.IGNORECASE).strip()
        if not sentence:
            return None
        trace.append("grammar: tense analysis")
        return self.grammar.explain_tense(sentence)

    def _do_calculate(self, text, trace):
        result, expression = self.calculator.try_solve(text)
        if result is None:
            trace.append("calculator: no valid arithmetic found")
            return None
        if isinstance(result, str):
            # A "too large" estimate already reads like an answer ("≈ 1e+99999999").
            trace.append(f"calculator: {expression} (estimate)")
            return result
        trace.append(f"calculator: {expression} = {result}")
        return f"{expression} = {result}"

    def _do_path(self, text, trace):
        low = text.lower()
        mentioned = [e for e in self.kg.entities() if re.search(rf"\b{re.escape(e)}\b", low)]
        # Order by where each entity appears in the question, so the answer
        # starts from the entity the user named first.
        mentioned.sort(key=lambda e: low.index(e))
        if len(mentioned) >= 2:
            start, target = mentioned[0], mentioned[1]
            trail = self.kg.path(start, target)
            if trail:
                chain = " -> ".join(f"{a} {self._fix_rel(r, b)} {b}" for a, r, b in trail)
                trace.append(f"graph: found path in {len(trail)} hop(s)")
                return f"{start} is connected to {target}: {chain}"
            trace.append("graph: no path found")
            return f"I could not find a connection between {start} and {target}."
        return None

    # "what is the capital of X" asks for one attribute of the subject. The
    # graph stores few such attributes, so defining the subject would hand back
    # a confident-but-wrong fragment ("Australia: it is in oceania."). These
    # questions are deferred to the web layer instead.
    _ATTRIBUTE_OF_RE = re.compile(
        r"\b(?:capital(?:\s+city)?|population|president|prime minister|mayor|"
        r"governor|currency|language|height|area|size|leader|founder|"
        # physical and everyday properties
        r"boiling\s+point|melting\s+point|freezing\s+point|density|mass|weight|"
        r"temperature|speed|velocity|power|voltage|pressure|colour|color|"
        r"length|width|depth|diameter|radius|age|cost|price|distance|"
        r"duration|number|amount|purpose|meaning|value|name)\s+of\b",
        re.IGNORECASE,
    )

    # "what is the difference between a list and a tuple" is a comparison, not a
    # definition. Defining whichever entity the sentence happens to mention
    # answers a different question than the one that was asked, so these are
    # deferred to the web layer (or the knowledge base) instead.
    _COMPARISON_RE = re.compile(
        r"\bdifference\s+between\b|\bdifferences\s+between\b|"
        r"\bversus\b|\bvs\.?\b|\bcompared\s+(?:to|with)\b|\bcompare\b|"
        r"\bbetter\s+than\b|\bwhich\s+is\s+better\b",
        re.IGNORECASE,
    )

    def _do_define(self, text, trace):
        low = text.lower()
        cleaned = re.sub(r"^(what is|what's|what are|define|tell me about|who is|who was)\s*", "", low).strip(" ?.")
        cleaned = re.sub(r"^(a|an|the)\s+", "", cleaned)
        if (self._ATTRIBUTE_OF_RE.search(cleaned)
                or re.search(r"\b(?:square|cube)?\s*root\b|\bsqrt\b", low)):
            # Attribute-of questions ("capital of X") and "square root of N"
            # must never collapse onto a graph entity whose name matches a word
            # in the question ("Square: it is a shape."). Defer both to web.
            trace.append("graph: attribute/root question; deferred to web")
            return None
        if self._COMPARISON_RE.search(cleaned):
            # A comparison asks about the relationship between two things, which
            # the graph cannot answer ("difference between a list and a tuple"
            # would otherwise return "Python: it is a programming language").
            trace.append("graph: comparison question; deferred to web")
            return None
        candidates = [e for e in self.kg.entities()
                      if len(e) >= 2 and re.search(
                          rf"(?<![a-z]){re.escape(e)}(?![a-z])", cleaned)]
        if not candidates:
            trace.append("graph: subject not in knowledge graph")
            return None
        # Prefer the longest match, so "programming language" beats "java" in
        # "what is a programming language".
        candidates.sort(key=len, reverse=True)
        subject = candidates[0]
        relations = self.kg.neighbours(subject)
        if not relations:
            # Fall back to a fact inherited from the entity's category.
            _, _, inherited = self.kg.describe(subject)
            relations = inherited
            if relations:
                trace.append("graph: used an inherited fact")
        if not relations:
            return None
        trace.append(f"graph: found {len(relations)} relation(s) for '{subject}'")
        joined = "; ".join(f"it {self._fix_rel(rel, obj)} {obj}" for rel, obj in relations)
        return f"{subject.capitalize()}: {joined}."

    # -- extended tool handlers -------------------------------------------

    def _do_skill(self, text, trace):
        skill = self.skills.match(text)
        if skill is None:
            trace.append("skills: no matching skill")
            return None
        trace.append(f"skills: matched '{skill['id']}'")
        return self.skills.render(skill, text)

    def _do_plugin(self, name, text, trace):
        try:
            answer = self.plugins.handle(name, text, self, trace)
        except Exception as exc:
            trace.append(f"plugin:{name}: handler raised {type(exc).__name__}")
            return None
        if answer is None:
            trace.append(f"plugin:{name}: skipped (no answer)")
            return None
        trace.append(f"plugin:{name}: answered")
        return answer

    def _do_capabilities(self, text, trace):
        trace.append("introspection: listing available tools")
        lines = [
            "I run entirely on this machine. Here is what I can do:",
            "- Arithmetic: 'what is 12 plus 30 times 2', 'sqrt(144) + 5^2'",
            "- Number theory: primes, factorials, Fibonacci, gcd and lcm",
            "- Unit and temperature conversion: 'convert 5 km to miles'",
            "- Dates and times: 'what is the date', 'how many days between 2020-01-01 and 2021-01-01'",
            "- Lists: 'average of 3, 7, 10', 'sort 5 2 9'",
            "- Text: 'reverse the word stressed', 'how many words in ...', "
            "  'base64 encode hello', 'url encode a b c', 'sha256 hash mytext', "
            "  'replace \"cat\" with \"dog\" in \"the cat sat\"'",
            "- Knowledge graph: 'is a whale a fish?', 'how is a dog related to a plant?'",
            "- Grammar: 'correct this: he go to school'",
            "- Memory: 'remember that I like tea', then ask me about it later",
        ]
        if self.allow_web:
            lines.append(
                "- Web lookup (opt-in): when nothing local can answer, a "
                "'search the web for ...' looks it up online and cites its sources")
        if self.skills.skills:
            lines.append("- Skills: " + ", ".join(
                f"{s['name']} ({s['description']})" for s in self.skills.skills))
        if self.plugins.plugins:
            lines.append("- Plugins: " + ", ".join(
                f"{p['name']} ({p['description']})"
                for p in self.plugins.plugins.values()))
        lines.append("For anything else, a small local language model does its best.")
        return "\n".join(lines)

    def _do_datetime(self, text, trace):
        answer = self.clock.handle(text)
        if answer:
            trace.append("datetime: computed from the calendar")
        return answer

    def _do_convert(self, text, trace):
        answer = self.units.handle(text)
        if answer:
            trace.append("units: converted with exact factors")
        return answer

    def _do_number(self, text, trace):
        answer = self.numbers.handle(text)
        if answer:
            trace.append("number theory: computed exactly")
        return answer

    def _do_list(self, text, trace):
        answer = self.lists.handle(text)
        if answer:
            trace.append("list: aggregated the numbers")
        return answer

    def _do_text(self, text, trace):
        answer = self.text.handle(text)
        if answer:
            trace.append("text: string operation")
        return answer

    def _do_isa(self, text, trace):
        low = text.strip().lower().rstrip("?.! ")
        subject = category = None
        match = re.match(r"^is\s+(?:a|an)\s+([a-z][\w'\-]*)\s+(?:a|an)\s+([a-z][\w'\-]*)", low)
        if match:
            subject, category = match.group(1), match.group(2)
        else:
            match = re.match(r"^(?:is|are)\s+([a-z][\w'\-]*)\s+(?:a|an)\s+([a-z][\w'\-]*)", low)
            if match:
                subject, category = match.group(1), match.group(2)
            else:
                match = re.match(r"^(?:is|are)\s+([a-z][\w'\-]*)\s+([a-z][\w'\-]*)", low)
                if match:
                    subject, category = match.group(1), match.group(2)
        if not subject:
            return None
        subject = self.kg._norm(subject)
        category = self.kg._norm(category)
        if not self.kg.has_entity(subject) or not self.kg.has_entity(category):
            return None
        ok, chain = self.kg.is_a(subject, category)
        if ok:
            path = " -> ".join(chain)
            trace.append(f"graph: is-a chain {path}")
            return (f"Yes. {_article(subject).capitalize()} {subject} is "
                    f"{_article(category)} {category} ({path}).")
        supers = self.kg.supersets(subject)
        if supers:
            trace.append(f"graph: a {subject} is a {supers[0]}, not a {category}")
            return (f"No. {_article(subject).capitalize()} {subject} is "
                    f"{_article(supers[0])} {supers[0]}, not "
                    f"{_article(category)} {category}.")
        trace.append("graph: unknown entities")
        return f"I don't have facts linking {subject} and {category} yet."
