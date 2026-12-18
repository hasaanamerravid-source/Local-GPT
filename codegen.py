"""Offline, deterministic "code generation" layer for the local chatbot.

The trained model is tiny and cannot write code, so instead of pretending we
match a request against a curated library of clean, correct, parameterized
snippets.  When we have a confident match we return real code; otherwise we
return ``None`` so the chatbot can fall through to its other layers.

Public API
----------
``LANGUAGES``              tuple of supported language names
``looks_like_code_request`` whether the text is clearly asking for code
``detect_language``        language named in the text (or ``None``)
``generate``               best single match -> result dict, or ``None``
``format_answer``          render a result as a short answer + code fence

Everything here is pure, offline and standard-library only.
"""

from __future__ import annotations

import math
import re
import textwrap

LANGUAGES = ("python", "typescript", "javascript", "html", "css", "bash", "sql", "java", "cpp")

__all__ = [
    "LANGUAGES",
    "looks_like_code_request",
    "detect_language",
    "generate",
    "format_answer",
    "help_answer",
    "strong_code_request",
]

_PY = "python"
_TS = "typescript"
_JS = "javascript"
_HTML = "html"
_CSS = "css"
_BASH = "bash"
_SQL = "sql"
_JAVA = "java"
_CPP = "cpp"


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _code(text: str) -> str:
    """Normalize a triple-quoted snippet: de-indent and trim blank edges."""
    return textwrap.dedent(text).strip("\n")


_INT_RE = re.compile(r"\d+")


def _first_int(text: str, default: int, low: int, high: int) -> int:
    """Return the first integer in ``text`` within [low, high], else default."""
    for match in _INT_RE.finditer(text):
        value = int(match.group())
        if low <= value <= high:
            return value
    return default


# --------------------------------------------------------------------------
# language detection
# --------------------------------------------------------------------------
_LANG_PATTERNS = (
    (_PY, (r"\bpython\b", r"\bpy\b")),
    (_TS, (r"\btypescript\b", r"\bts\b")),
    (_JS, (r"\bjavascript\b", r"\bjs\b", r"\bnode(?:\.js)?\b")),
    (_HTML, (r"\bhtml\b",)),
    (_CSS, (r"\bcss\b",)),
    (_BASH, (r"\bbash\b", r"\bshell\b", r"\bsh\b", r"\bterminal\b")),
    (_SQL, (r"\bsql\b",)),
    (_JAVA, (r"\bjava\b",)),
    (_CPP, (r"c\+\+", r"\bcpp\b", r"\bc plus plus\b")),
)


def detect_language(text):
    """Return one of ``LANGUAGES`` named in ``text``, or ``None``.

    Short aliases (``py``, ``js``, ``sh``) only match as whole words so that
    ordinary prose such as "happy" or "should" is not misread as a language.
    When several languages appear, the one mentioned first wins.
    """
    if not text or not isinstance(text, str):
        return None
    lowered = text.lower()
    best_name = None
    best_pos = None
    for name, patterns in _LANG_PATTERNS:
        position = None
        for pattern in patterns:
            found = re.search(pattern, lowered)
            if found and (position is None or found.start() < position):
                position = found.start()
        if position is not None and (best_pos is None or position < best_pos):
            best_name = name
            best_pos = position
    return best_name


# When no language is named we can still infer one from a strong topic cue.
_INFER_HINTS = (
    (_CSS, ("flexbox", "flex box", "center a div", "center div", "grid layout",
             "media query", "stylesheet", "responsive layout")),
    (_HTML, ("html", "web page", "webpage", "boilerplate", "<form", "<table",
             "markup", "hypertext")),
    (_SQL, ("select ", " from ", " group by", " inner join", " left join",
            "insert into", "create table", "database", " sql ")),
    (_TS, ("typescript", "interface", "generic", "namespace", "enum")),
    (_BASH, ("bash", "shell script", "terminal", "file exists", "backup files")),
    (_JS, ("javascript", "node", "dom", "async", "await", "fetch", "queryselector")),
)


def _infer_language(text: str):
    lowered = text.lower()
    for name, cues in _INFER_HINTS:
        if any(cue in lowered for cue in cues):
            return name
    return None


# --------------------------------------------------------------------------
# is this a code request at all?
# --------------------------------------------------------------------------
_CODE_VERBS = (
    "write", "code", "create", "make", "build", "generate", "implement",
    "program", "script", "show me", "give me", "how do i", "how to",
    "help me", "i want", "i need", "can you", "example", "sample",
    "snippet", "demonstrate", "provide",
)

_CODE_TOPICS = (
    "code", "program", "function", "method", "class", "script", "snippet",
    "algorithm", "loop", "array", "list", "dictionary", "dict", "string",
    "regex", "regular expression", "file", "json", "csv", "http", "api",
    "request", "response", "endpoint", "recursion", "recursive", "decorator",
    "generator", "sort", "sorting", "search", "fibonacci", "factorial",
    "fizzbuzz", "palindrome", "prime", "sieve", "quicksort", "duplicate",
    "flatten", "frequency", "parse", "format", "async", "await", "promise",
    "fetch", "dom", "flexbox", "grid", "div", "database", "query", "table",
    "row", "rows", "column", "join", "insert", "update", "delete", "select",
    "backup", "arguments", "boilerplate", "group by", "aggregate", "order by",
    "having", "flex", "responsive", "media query", "layout", "hover", "form",
    "button", "variable", "destructure", "debounce", "shuffle", "spread",
    "template literal", "integer", "boolean", "exception", "error handling",
    "argparse", "cli", "input", "output", "object", "inheritance",
)

# A comparison asks for an explanation, not for code: "what is the difference
# between a list and a tuple in python" names a language and a topic, which
# would otherwise look exactly like a code request.
_COMPARISON_RE = re.compile(
    r"\bdifference\s+between\b|\bdifferences\s+between\b|"
    r"\bversus\b|\bvs\.?\b|\bcompared\s+(?:to|with)\b|\bcompare\b|"
    r"\bbetter\s+than\b|\bwhich\s+is\s+better\b",
    re.IGNORECASE,
)


def looks_like_code_request(text) -> bool:
    """True when ``text`` clearly asks for code, ``False`` for ordinary chatter."""
    if not text or not isinstance(text, str):
        return False
    lowered = text.lower()
    if _COMPARISON_RE.search(lowered):
        return False
    has_lang = detect_language(text) is not None
    has_verb = any(verb in lowered for verb in _CODE_VERBS)
    has_topic = any(topic in lowered for topic in _CODE_TOPICS)
    if has_verb and (has_lang or has_topic):
        return True
    if has_lang and has_topic:
        return True
    if any(strong in lowered for strong in _STRONG_HINTS):
        return True
    return False


# Unambiguous code asks that are clear even without a verb or a language.
_STRONG_HINTS = ("fizzbuzz", "fizz buzz", "center a div", "write a function",
                 "write code", "code for", "write me a", "write a script",
                 "write a program")

# High-precision topics. A plain "make a list of groceries" is ordinary chat,
# but a named language or a word like "class"/"regex" is unambiguously code.
# Used only to decide the honest help reply, never to hijack conversation.
_STRONG_TOPICS = (
    "code", "program", "function", "method", "class", "script", "snippet",
    "algorithm", "recursion", "recursive", "decorator", "generator", "regex",
    "regular expression", "fibonacci", "factorial", "fizzbuzz", "quicksort",
    "sieve", "database", "query", "sql", "json", "csv", "api", "http",
    "endpoint", "boilerplate", "markup",
)


def strong_code_request(text) -> bool:
    """High-precision test for the help fallback: is this *definitely* code?

    Stricter than :func:`looks_like_code_request`, so conversational asks like
    "make a list of groceries" are never answered with a code catalogue.
    """
    if not text or not isinstance(text, str):
        return False
    lowered = text.lower()
    if _COMPARISON_RE.search(lowered):
        # A comparison is a question about a difference, not a request for
        # code, even when it names a language ("the difference between a list
        # and a tuple in python").
        return False
    if detect_language(text) is not None:
        return True
    if any(strong in lowered for strong in _STRONG_HINTS):
        return True
    has_verb = any(verb in lowered for verb in _CODE_VERBS)
    has_topic = any(topic in lowered for topic in _STRONG_TOPICS)
    return has_verb and has_topic


# --------------------------------------------------------------------------
# parameterized builders
# --------------------------------------------------------------------------
def _build_fizzbuzz(text):
    n = _first_int(text, 100, 1, 1000)
    code = _code(f'''
        def fizzbuzz(n):
            for i in range(1, n + 1):
                if i % 15 == 0:
                    print("FizzBuzz")
                elif i % 3 == 0:
                    print("Fizz")
                elif i % 5 == 0:
                    print("Buzz")
                else:
                    print(i)

        fizzbuzz({n})
    ''')
    return code, (
        f"Here is FizzBuzz in Python, printing the numbers 1 to {n}: "
        "multiples of 3 print 'Fizz', multiples of 5 print 'Buzz', and "
        "multiples of both print 'FizzBuzz'."
    )


def _build_factorial(text):
    n = _first_int(text, 5, 0, 20)
    code = _code(f'''
        def factorial(n):
            result = 1
            for i in range(2, n + 1):
                result *= i
            return result

        print(factorial({n}))  # {math.factorial(n)}
    ''')
    return code, (
        f"Here is a Python function that computes the factorial of {n} "
        f"(which is {math.factorial(n)}) with an iterative loop."
    )


def _build_fibonacci(text):
    n = _first_int(text, 10, 1, 90)
    code = _code(f'''
        def fibonacci(n):
            a, b = 0, 1
            for _ in range(n):
                a, b = b, a + b
            return a

        print(fibonacci({n}))  # value of the {n}th Fibonacci number
    ''')
    return code, (
        f"Here is a Python function that returns the {n}th Fibonacci number "
        "in linear time."
    )


def _build_prime_check(text):
    n = _first_int(text, 29, 2, 10 ** 9)
    code = _code(f'''
        def is_prime(n):
            if n < 2:
                return False
            if n % 2 == 0:
                return n == 2
            d = 3
            while d * d <= n:
                if n % d == 0:
                    return False
                d += 2
            return True

        print(is_prime({n}))  # is {n} prime?
    ''')
    return code, (
        f"Here is a Python function that tests whether a number is prime; "
        f"it checks {n}."
    )


def _build_prime_sieve(text):
    limit = _first_int(text, 50, 2, 10 ** 6)
    code = _code(f'''
        def primes_up_to(limit):
            sieve = bytearray(b"\\x01") * (limit + 1)
            sieve[0:2] = b"\\x00\\x00"
            for i in range(2, int(limit ** 0.5) + 1):
                if sieve[i]:
                    sieve[i * i::i] = bytearray(len(sieve[i * i::i]))
            return [i for i, flag in enumerate(sieve) if flag]

        print(primes_up_to({limit}))
    ''')
    return code, (
        f"Here is a Sieve of Eratosthenes in Python that returns every prime "
        f"up to {limit}."
    )


# --------------------------------------------------------------------------
# snippet registry
# --------------------------------------------------------------------------
_SNIPPETS = []


def _add(name, language, keywords, code=None, explanation=None, build=None):
    _SNIPPETS.append({
        "name": name,
        "language": language,
        "keywords": tuple(keywords),
        "code": code,
        "explanation": explanation,
        "build": build,
    })


# ---- Python ---------------------------------------------------------------
_add("fizzbuzz", _PY, ("fizzbuzz", "fizz buzz", "fizz-buzz"), build=_build_fizzbuzz)
_add("reverse_string", _PY,
     ("reverse a string", "reverse string", "reverse the string", "string reverse"),
     code=_code('''
        def reverse(s):
            return s[::-1]

        print(reverse("hello"))  # "olleh"
     '''),
     explanation="Here is a Python function that reverses a string using slice notation.")
_add("palindrome", _PY, ("palindrome",),
     code=_code('''
        def is_palindrome(s):
            cleaned = "".join(ch.lower() for ch in s if ch.isalnum())
            return cleaned == cleaned[::-1]

        print(is_palindrome("A man, a plan, a canal: Panama"))  # True
     '''),
     explanation="Here is a Python function that checks whether a string is a palindrome, ignoring case and punctuation.")
_add("factorial", _PY, ("factorial",), build=_build_factorial)
_add("fibonacci", _PY, ("fibonacci",), build=_build_fibonacci)
_add("prime_check", _PY,
     ("prime check", "check if prime", "check for prime", "is prime",
      "prime number", "check prime", "prime"),
     build=_build_prime_check)
_add("prime_sieve", _PY,
     ("prime sieve", "sieve", "primes up to", "list of primes", "all primes",
      "generate primes"),
     build=_build_prime_sieve)
_add("quicksort", _PY,
     ("quicksort", "quick sort", "sort an array", "sort a list", "sorting algorithm"),
     code=_code('''
        def quicksort(items):
            if len(items) <= 1:
                return items
            pivot = items[len(items) // 2]
            left = [x for x in items if x < pivot]
            middle = [x for x in items if x == pivot]
            right = [x for x in items if x > pivot]
            return quicksort(left) + middle + quicksort(right)

        print(quicksort([3, 6, 1, 8, 2, 9, 4]))  # [1, 2, 3, 4, 6, 8, 9]
     '''),
     explanation="Here is a concise quicksort in Python built with list comprehensions.")
_add("binary_search", _PY, ("binary search",),
     code=_code('''
        def binary_search(items, target):
            low, high = 0, len(items) - 1
            while low <= high:
                mid = (low + high) // 2
                if items[mid] == target:
                    return mid
                if items[mid] < target:
                    low = mid + 1
                else:
                    high = mid - 1
            return -1

        print(binary_search([1, 3, 5, 7, 9, 11], 7))  # 3
     '''),
     explanation="Here is an iterative binary search in Python returning the index of the target, or -1 if it is missing.")
_add("merge_dicts", _PY,
     ("merge dict", "merge two dict", "combine dict", "merge dictionaries",
      "dictionary helper"),
     code=_code('''
        def merge_dicts(*dicts):
            result = {}
            for d in dicts:
                result.update(d)
            return result

        defaults = {"color": "blue", "size": 10}
        options = {"size": 20}
        print(merge_dicts(defaults, options))  # {'color': 'blue', 'size': 20}
     '''),
     explanation="Here is a Python helper that merges several dictionaries, with later keys winning.")
_add("frequency_count", _PY,
     ("frequency", "count words", "word count", "count occurrences",
      "how many times"),
     code=_code('''
        from collections import Counter

        def count_words(text):
            return Counter(text.lower().split())

        counts = count_words("the cat and the hat")
        print(counts)  # Counter({'the': 2, 'cat': 1, 'and': 1, 'hat': 1})
        print(counts.most_common(1))  # [('the', 2)]
     '''),
     explanation="Here is a Python function that counts how often each word appears using collections.Counter.")
_add("remove_duplicates", _PY,
     ("remove duplicate", "deduplicate", "unique values", "duplicates"),
     code=_code('''
        def remove_duplicates(items):
            seen = set()
            result = []
            for item in items:
                if item not in seen:
                    seen.add(item)
                    result.append(item)
            return result

        print(remove_duplicates([1, 2, 2, 3, 1, 4]))  # [1, 2, 3, 4]
     '''),
     explanation="Here is a Python function that removes duplicates from a list while keeping the original order.")
_add("flatten_list", _PY, ("flatten",),
     code=_code('''
        def flatten(nested):
            result = []
            for item in nested:
                if isinstance(item, list):
                    result.extend(flatten(item))
                else:
                    result.append(item)
            return result

        print(flatten([1, [2, 3], [4, [5, 6]]]))  # [1, 2, 3, 4, 5, 6]
     '''),
     explanation="Here is a recursive Python function that flattens arbitrarily nested lists into one list.")
_add("read_file", _PY,
     ("read a file", "read file", "open a file", "read from a file"),
     code=_code('''
        def read_file(path):
            with open(path, "r", encoding="utf-8") as handle:
                return handle.read()

        print(read_file("notes.txt"))
     '''),
     explanation="Here is a Python function that reads a whole text file using a context manager.")
_add("write_file", _PY,
     ("write to a file", "write a file", "write file", "save to a file"),
     code=_code('''
        def write_file(path, text):
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)

        write_file("notes.txt", "Hello, world!\\n")
     '''),
     explanation="Here is a Python function that writes text to a file, overwriting any existing contents.")
_add("json_read", _PY, ("read json", "load json", "parse json", "load a json"),
     code=_code('''
        import json

        def load_json(path):
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle)

        data = load_json("data.json")
        print(data)
     '''),
     explanation="Here is a Python function that reads and parses a JSON file into normal Python objects.")
_add("json_write", _PY, ("write json", "save json", "dump json"),
     code=_code('''
        import json

        def save_json(path, data):
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2)

        save_json("data.json", {"name": "Ada", "age": 36})
     '''),
     explanation="Here is a Python function that writes a Python object to a JSON file with indentation.")
_add("csv_read", _PY, ("read csv", "parse csv", "csv reader", "csv"),
     code=_code('''
        import csv

        def read_csv(path):
            with open(path, newline="", encoding="utf-8") as handle:
                return list(csv.DictReader(handle))

        for row in read_csv("people.csv"):
            print(row["name"], row["age"])
     '''),
     explanation="Here is a Python function that reads a CSV file into a list of dictionaries with csv.DictReader.")
_add("http_get", _PY,
     ("http get", "http request", "get request", "fetch url", "urllib",
      "make an http request"),
     code=_code('''
        import json
        import urllib.request

        def http_get(url):
            with urllib.request.urlopen(url, timeout=10) as response:
                return json.load(response)

        data = http_get("https://api.example.com/items")
        print(data)
     '''),
     explanation="Here is a Python function that performs an HTTP GET request and decodes the JSON response using urllib.")
_add("regex_email", _PY,
     ("validate email", "validate an email", "email validation", "email regex",
      "regex email", "check email", "email address"),
     code=_code('''
        import re

        EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}$")

        def is_valid_email(value):
            return bool(EMAIL_RE.match(value))

        print(is_valid_email("ada@example.com"))  # True
     '''),
     explanation="Here is a Python function that validates an email address with a regular expression.")
_add("regex_phone", _PY,
     ("validate phone", "phone number", "phone regex", "phone"),
     code=_code('''
        import re

        PHONE_RE = re.compile(r"^\\+?1?[-.\\s]?\\(?\\d{3}\\)?[-.\\s]?\\d{3}[-.\\s]?\\d{4}$")

        def is_valid_phone(value):
            return bool(PHONE_RE.match(value.strip()))

        print(is_valid_phone("+1 (555) 123-4567"))  # True
     '''),
     explanation="Here is a Python function that validates a US-style phone number with a regular expression.")
_add("date_format", _PY,
     ("date format", "format a date", "format date", "strftime", "current date",
      "datetime"),
     code=_code('''
        from datetime import datetime

        now = datetime.now()
        print(now.strftime("%Y-%m-%d %H:%M:%S"))  # e.g. 2026-10-11 14:30:00

        parsed = datetime.strptime("2026-10-11", "%Y-%m-%d")
        print(parsed.isoformat())  # 2026-10-11T00:00:00
     '''),
     explanation="Here is how to format and parse dates in Python with datetime and strftime/strptime.")
_add("try_except", _PY,
     ("try except", "try/except", "exception handling", "error handling",
      "try catch", "handle an error"),
     code=_code('''
        def parse_int(value):
            try:
                return int(value)
            except ValueError:
                return None

        print(parse_int("42"))     # 42
        print(parse_int("hello"))  # None
     '''),
     explanation="Here is a Python example of catching a ValueError with try/except.")
_add("argparse_cli", _PY,
     ("argparse", "command line argument", "command-line argument",
      "cli argument", "parse arguments", "command line parser"),
     code=_code('''
        import argparse

        def main():
            parser = argparse.ArgumentParser(description="Greet the user.")
            parser.add_argument("name", help="the name to greet")
            parser.add_argument("--count", type=int, default=1)
            args = parser.parse_args()

            for _ in range(args.count):
                print(f"Hello, {args.name}!")

        if __name__ == "__main__":
            main()
     '''),
     explanation="Here is a Python command-line program built with argparse that takes a positional name and a --count option.")
_add("class_example", _PY, ("class", "object oriented", "oop", "define a class"),
     code=_code('''
        class Dog:
            def __init__(self, name, age):
                self.name = name
                self.age = age

            def bark(self):
                return f"{self.name} says woof!"

            def __repr__(self):
                return f"Dog(name={self.name!r}, age={self.age})"

        rex = Dog("Rex", 3)
        print(rex.bark())  # Rex says woof!
     '''),
     explanation="Here is a simple Python class with a constructor, a method and a __repr__.")
_add("decorator", _PY, ("decorator",),
     code=_code('''
        import functools
        import time

        def timed(func):
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                start = time.perf_counter()
                result = func(*args, **kwargs)
                elapsed = time.perf_counter() - start
                print(f"{func.__name__} took {elapsed:.4f}s")
                return result
            return wrapper

        @timed
        def slow_add(a, b):
            return a + b

        print(slow_add(2, 3))
     '''),
     explanation="Here is a Python decorator that times how long a function takes to run.")
_add("generator", _PY, ("generator", "yield"),
     code=_code('''
        def countdown(n):
            while n > 0:
                yield n
                n -= 1

        for value in countdown(5):
            print(value)

        def read_lines(path):
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    yield line.rstrip("\\n")
     '''),
     explanation="Here are Python generators: a countdown and a lazy line reader that use yield.")
_add("sort_dicts", _PY,
     ("sort a list of dictionaries", "sort a list of dicts", "sort dict",
      "sort by key", "sort dictionaries"),
     code=_code('''
        people = [
            {"name": "Ada", "age": 36},
            {"name": "Grace", "age": 45},
            {"name": "Linus", "age": 25},
        ]

        by_age = sorted(people, key=lambda person: person["age"])
        print(by_age)
     '''),
     explanation="Here is how to sort a list of dictionaries by a key in Python.")
_add("random_sample", _PY, ("shuffle", "pick a random", "random choice", "random element"),
     code=_code('''
        import random

        items = ["apple", "banana", "cherry", "date"]
        print(random.choice(items))     # one random item
        print(random.sample(items, 2))  # two distinct random items

        random.seed(42)  # reproducible results
        random.shuffle(items)
        print(items)
     '''),
     explanation="Here is how to pick and shuffle random items in Python with the random module.")
_add("list_comprehension", _PY, ("list comprehension", "comprehension"),
     code=_code('''
        squares = [n * n for n in range(10)]
        evens = [n for n in range(20) if n % 2 == 0]
        pairs = [(x, y) for x in range(2) for y in range(2)]
        word_lengths = {word: len(word) for word in ["a", "bb", "ccc"]}

        print(squares, evens, pairs, word_lengths)
     '''),
     explanation="Here are several Python list comprehensions, including a dict comprehension.")
_add("sum_list", _PY, ("sum a list", "sum of a list", "add up", "total of a list", "sum numbers"),
     code=_code('''
        numbers = [4, 8, 15, 16, 23, 42]
        total = sum(numbers)
        average = total / len(numbers)

        print("sum:", total)        # 108
        print("average:", average)  # 18.0
     '''),
     explanation="Here is how to sum a list of numbers and compute its average in Python.")
_add("for_loop", _PY, ("for loop", "loop over a list", "loop through a list", "iterate over a list"),
     code=_code('''
        fruits = ["apple", "banana", "cherry"]
        for index, fruit in enumerate(fruits):
            print(index, fruit)
     '''),
     explanation="Here is a Python for loop that iterates over a list with enumerate.")
_add("swap_variables", _PY, ("swap two variables", "swap variables", "swap two values"),
     code=_code('''
        a, b = 1, 2
        a, b = b, a
        print(a, b)  # 2 1
     '''),
     explanation="Here is how to swap two variables in a single line in Python.")

# ---- JavaScript -----------------------------------------------------------
_add("js_fizzbuzz", _JS, ("fizzbuzz", "fizz buzz", "fizz-buzz"),
     code=_code('''
        function fizzbuzz(n) {
          for (let i = 1; i <= n; i++) {
            if (i % 15 === 0) console.log("FizzBuzz");
            else if (i % 3 === 0) console.log("Fizz");
            else if (i % 5 === 0) console.log("Buzz");
            else console.log(i);
          }
        }

        fizzbuzz(100);
     '''),
     explanation="Here is FizzBuzz in JavaScript, printing numbers 1 to 100.")
_add("js_reverse_string", _JS,
     ("reverse a string", "reverse string", "reverse the string"),
     code=_code('''
        function reverseString(s) {
          return s.split("").reverse().join("");
        }

        console.log(reverseString("hello")); // "olleh"
     '''),
     explanation="Here is a JavaScript function that reverses a string using split, reverse and join.")
_add("js_fibonacci", _JS, ("fibonacci",),
     code=_code('''
        function fibonacci(n) {
          let [a, b] = [0, 1];
          for (let i = 0; i < n; i++) {
            [a, b] = [b, a + b];
          }
          return a;
        }

        console.log(fibonacci(10)); // 55
     '''),
     explanation="Here is a JavaScript function that returns the n-th Fibonacci number.")
_add("js_fetch_json", _JS,
     ("fetch json", "fetch data", "http get", "api call", "get json",
      "fetch from an api", "fetch"),
     code=_code('''
        async function fetchJson(url) {
          const response = await fetch(url);
          if (!response.ok) {
            throw new Error(`HTTP ${response.status}`);
          }
          return response.json();
        }

        fetchJson("https://api.example.com/items")
          .then((data) => console.log(data))
          .catch((error) => console.error(error));
     '''),
     explanation="Here is a JavaScript function that fetches JSON from an API with fetch and async/await.")
_add("js_dom", _JS,
     ("dom", "queryselector", "document", "add event listener", "manipulate the dom",
      "click event"),
     code=_code('''
        const button = document.querySelector("#my-button");
        const output = document.querySelector("#output");

        button.addEventListener("click", () => {
          output.textContent = "Button clicked!";
        });
     '''),
     explanation="Here is JavaScript that selects DOM elements and reacts to a button click.")
_add("js_map_filter", _JS,
     ("map and filter", "map/filter", "array map", "map an array", "filter an array",
      "filter array"),
     code=_code('''
        const numbers = [1, 2, 3, 4, 5, 6];
        const doubled = numbers.map((n) => n * 2);
        const evens = numbers.filter((n) => n % 2 === 0);

        console.log(doubled); // [2, 4, 6, 8, 10, 12]
        console.log(evens);   // [2, 4, 6]
     '''),
     explanation="Here is how to transform and filter an array in JavaScript with map and filter.")
_add("js_class", _JS, ("class", "object oriented", "oop", "define a class"),
     code=_code('''
        class Rectangle {
          constructor(width, height) {
            this.width = width;
            this.height = height;
          }

          get area() {
            return this.width * this.height;
          }

          toString() {
            return `Rectangle(${this.width}x${this.height})`;
          }
        }

        const rect = new Rectangle(4, 5);
        console.log(rect.area); // 20
     '''),
     explanation="Here is a JavaScript class with a constructor, a getter and a method.")
_add("js_async_await", _JS, ("async", "await", "promise", "asynchronous"),
     code=_code('''
        function delay(ms) {
          return new Promise((resolve) => setTimeout(resolve, ms));
        }

        async function main() {
          console.log("start");
          await delay(1000);
          console.log("done after 1 second");
        }

        main();
     '''),
     explanation="Here is a JavaScript async/await example that waits on a promise.")
_add("js_sort_array", _JS, ("sort an array", "sort array", "sort a list", "sort numbers"),
     code=_code('''
        const numbers = [40, 1, 5, 200];
        numbers.sort((a, b) => a - b);
        console.log(numbers); // [1, 5, 40, 200]

        const people = [{ name: "Ada", age: 36 }, { name: "Grace", age: 45 }];
        people.sort((a, b) => a.age - b.age);
     '''),
     explanation="Here is how to sort arrays in JavaScript with a numeric comparator.")
_add("js_debounce", _JS, ("debounce",),
     code=_code('''
        function debounce(fn, delay) {
          let timer;
          return (...args) => {
            clearTimeout(timer);
            timer = setTimeout(() => fn(...args), delay);
          };
        }

        const onSearch = debounce((query) => console.log(query), 300);
     '''),
     explanation="Here is a JavaScript debounce helper that delays a function until calls stop.")
_add("js_destructure", _JS,
     ("destructure", "template literal", "spread operator", "object shorthand"),
     code=_code('''
        const user = { name: "Ada", age: 36 };

        const { name, age } = user;
        const updated = { ...user, age: 37 };
        const greeting = `Hello ${name}, age ${age}`;

        console.log(greeting);
        console.log(updated);
     '''),
     explanation="Here is JavaScript object destructuring, spread syntax and a template literal.")

# ---- HTML -----------------------------------------------------------------
_add("html_boilerplate", _HTML,
     ("html boilerplate", "html page", "html template", "boilerplate",
      "html document", "basic html", "html5"),
     code=_code('''
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>My Page</title>
        </head>
        <body>
            <h1>Hello, world!</h1>
        </body>
        </html>
     '''),
     explanation="Here is a minimal, valid HTML5 boilerplate you can build on.")
_add("html_form", _HTML, ("html form", "login form", "signup form", "form"),
     code=_code('''
        <form action="/submit" method="post">
            <label for="name">Name</label>
            <input type="text" id="name" name="name" required>

            <label for="email">Email</label>
            <input type="email" id="email" name="email" required>

            <button type="submit">Send</button>
        </form>
     '''),
     explanation="Here is a small HTML form with labelled text and email inputs.")
_add("html_table", _HTML, ("html table", "table"),
     code=_code('''
        <table>
            <thead>
                <tr><th>Name</th><th>Age</th></tr>
            </thead>
            <tbody>
                <tr><td>Ada</td><td>36</td></tr>
                <tr><td>Grace</td><td>45</td></tr>
            </tbody>
        </table>
     '''),
     explanation="Here is an HTML table with a header and two data rows.")

# ---- CSS ------------------------------------------------------------------
_add("css_center_div", _CSS,
     ("center a div", "center div", "vertically center", "center an element",
      "center element"),
     code=_code('''
        .container {
            display: flex;
            align-items: center;
            justify-content: center;
            min-height: 100vh;
        }
     '''),
     explanation="Here is how to center a div both horizontally and vertically with flexbox.")
_add("css_flexbox", _CSS, ("flexbox", "flex box", "flex layout", "flex"),
     code=_code('''
        .row {
            display: flex;
            flex-wrap: wrap;
            gap: 1rem;
            align-items: center;
            justify-content: space-between;
        }

        .item {
            flex: 1 1 200px;
        }
     '''),
     explanation="Here is a responsive flexbox row that wraps its items.")
_add("css_grid", _CSS, ("css grid", "grid layout", "responsive", "media query", "grid"),
     code=_code('''
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
        }

        @media (max-width: 600px) {
            .grid {
                grid-template-columns: 1fr;
            }
        }
     '''),
     explanation="Here is a responsive CSS grid that collapses to one column on small screens.")
_add("css_button", _CSS, ("css button", "style a button", "button hover", "button"),
     code=_code('''
        .button {
            display: inline-block;
            padding: 0.5rem 1rem;
            border: none;
            border-radius: 6px;
            background: #2563eb;
            color: #fff;
            font-size: 1rem;
            cursor: pointer;
            transition: background 0.2s ease;
        }

        .button:hover {
            background: #1d4ed8;
        }
     '''),
     explanation="Here is a styled CSS button with a hover state.")

# ---- Bash -----------------------------------------------------------------
_add("bash_for_loop", _BASH,
     ("bash for loop", "for loop", "loop through files", "loop over files",
      "loop"),
     code=_code('''
        for file in *.txt; do
            echo "Processing $file"
        done
     '''),
     explanation="Here is a bash for loop that runs a command for every .txt file.")
_add("bash_file_exists", _BASH,
     ("file exists", "check if a file exists", "file-exists", "check for a file"),
     code=_code('''
        if [ -f "$1" ]; then
            echo "File exists: $1"
        else
            echo "File not found: $1"
        fi
     '''),
     explanation="Here is a bash snippet that checks whether a file exists with test -f.")
_add("bash_args", _BASH,
     ("bash arguments", "command line arguments", "positional arguments",
      "script arguments", "arguments"),
     code=_code('''
        #!/usr/bin/env bash
        set -euo pipefail

        name="${1:-World}"
        count="${2:-1}"

        for ((i = 0; i < count; i++)); do
            echo "Hello, $name!"
        done
     '''),
     explanation="Here is a bash script that reads positional arguments with sensible defaults.")
_add("bash_backup", _BASH, ("backup", "backup files", "copy files"),
     code=_code('''
        #!/usr/bin/env bash
        set -euo pipefail

        src="data"
        dest="backup_$(date +%Y%m%d)"

        mkdir -p "$dest"
        cp -r "$src"/. "$dest"/
        echo "Backed up $src to $dest"
     '''),
     explanation="Here is a bash script that copies a directory into a timestamped backup folder.")
_add("bash_if_else", _BASH, ("bash if", "if else", "conditional"),
     code=_code('''
        #!/usr/bin/env bash
        if [ "$#" -eq 0 ]; then
            echo "Usage: $0 <name>"
            exit 1
        elif [ "$1" = "root" ]; then
            echo "Welcome, administrator."
        else
            echo "Hello, $1."
        fi
     '''),
     explanation="Here is a bash if/elif/else block that inspects arguments.")

# ---- SQL ------------------------------------------------------------------
_add("sql_select", _SQL, ("sql select", "select query", "select statement", "query a table", "select"),
     code=_code('''
        SELECT id, name, email
        FROM users
        WHERE active = 1
        ORDER BY name;
     '''),
     explanation="Here is a SQL SELECT query that filters and sorts rows.")
_add("sql_join", _SQL, ("sql join", "join tables", "inner join", "left join", "join"),
     code=_code('''
        SELECT orders.id, users.name, orders.total
        FROM orders
        JOIN users ON users.id = orders.user_id
        WHERE orders.total > 100
        ORDER BY orders.total DESC;
     '''),
     explanation="Here is a SQL JOIN between orders and users.")
_add("sql_group_by", _SQL, ("group by", "aggregate", "count rows", "sum by"),
     code=_code('''
        SELECT department, COUNT(*) AS employees, AVG(salary) AS average_salary
        FROM employees
        GROUP BY department
        HAVING COUNT(*) > 1
        ORDER BY average_salary DESC;
     '''),
     explanation="Here is a SQL GROUP BY query with aggregate functions and HAVING.")
_add("sql_insert", _SQL, ("insert into", "insert row", "insert data", "add a row", "insert"),
     code=_code('''
        INSERT INTO users (name, email, active)
        VALUES ('Ada Lovelace', 'ada@example.com', 1);
     '''),
     explanation="Here is a SQL INSERT statement that adds a row.")
_add("sql_update", _SQL, ("update table", "update row", "update statement", "update"),
     code=_code('''
        UPDATE users
        SET active = 0
        WHERE last_login < '2020-01-01';
     '''),
     explanation="Here is a SQL UPDATE statement that modifies matching rows.")
_add("sql_create_table", _SQL, ("create table", "create a table", "define a table", "new table"),
     code=_code('''
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
     '''),
     explanation="Here is a SQL CREATE TABLE statement with keys and constraints.")
_add("sql_delete", _SQL, ("delete from", "delete rows", "remove rows", "delete"),
     code=_code('''
        DELETE FROM users
        WHERE active = 0;
     '''),
     explanation="Here is a SQL DELETE statement that removes matching rows.")


# ---- Python: text, files and basics ---------------------------------------
_add("hello_world", _PY,
     ("hello world", "hello world program", "print hello", "first program"),
     code=_code('''
        print("Hello, world!")
     '''),
     explanation="Here is the classic first program: printing to the console.")
_add("read_file_lines", _PY,
     ("read file line by line", "read lines", "iterate lines", "loop through a file",
      "read a file line by line"),
     code=_code('''
        with open("notes.txt", encoding="utf-8") as handle:
            for line in handle:
                print(line.rstrip("\\n"))
     '''),
     explanation="Here is a Python snippet that reads a file line by line.")
_add("append_file", _PY,
     ("append to a file", "append to file", "add a line to a file", "log to a file"),
     code=_code('''
        with open("log.txt", "a", encoding="utf-8") as handle:
            handle.write("a new line\\n")
     '''),
     explanation="Here is a Python snippet that appends a line to a file.")
_add("count_words", _PY,
     ("count words", "word count", "number of words", "count the words"),
     code=_code('''
        def word_count(text):
            return len(text.split())

        print(word_count("the quick brown fox"))  # 4
     '''),
     explanation="Here is a Python function that counts the words in a string.")
_add("split_string", _PY,
     ("split a string", "split string", "split by", "split a line"),
     code=_code('''
        parts = "red,green,blue".split(",")
        print(parts)  # ['red', 'green', 'blue']
     '''),
     explanation="Here is how to split a string into a list on a delimiter.")
_add("join_list", _PY,
     ("join a list", "join list", "join strings", "list to string",
      "convert a list to a string"),
     code=_code('''
        words = ["red", "green", "blue"]
        print(", ".join(words))  # red, green, blue
     '''),
     explanation="Here is how to join a list of strings into one string.")
_add("string_format", _PY,
     ("format a string", "string formatting", "fstring", "f-string", "interpolate"),
     code=_code('''
        name = "Sam"
        score = 93.5
        print(f"{name} scored {score:.1f}")  # Sam scored 93.5
     '''),
     explanation="Here is how to build a string with an f-string.")
_add("replace_string", _PY,
     ("replace in a string", "find and replace", "replace text", "replace a substring"),
     code=_code('''
        text = "the cat sat on the mat"
        print(text.replace("cat", "dog"))
     '''),
     explanation="Here is how to replace part of a string.")
_add("strip_whitespace", _PY,
     ("trim whitespace", "strip whitespace", "remove spaces", "strip a string"),
     code=_code('''
        messy = "   hello   "
        print(repr(messy.strip()))  # 'hello'
     '''),
     explanation="Here is how to strip leading and trailing whitespace.")
_add("check_numeric", _PY,
     ("check if a string is a number", "string is numeric", "is numeric",
      "validate a number"),
     code=_code('''
        def is_number(text):
            try:
                float(text)
                return True
            except ValueError:
                return False

        print(is_number("3.14"))   # True
        print(is_number("hello"))  # False
     '''),
     explanation="Here is how to test whether a string is a number.")
_add("reverse_words", _PY,
     ("reverse the words", "reverse word order", "reverse a sentence"),
     code=_code('''
        sentence = "the quick brown fox"
        print(" ".join(sentence.split()[::-1]))  # fox brown quick the
     '''),
     explanation="Here is how to reverse the order of words in a sentence.")
_add("sort_list", _PY,
     ("sort a list", "sort list", "sort numbers", "sort an array", "sort in place"),
     code=_code('''
        numbers = [3, 1, 4, 1, 5, 9, 2]
        numbers.sort()                          # in place, ascending
        print(numbers)
        print(sorted(numbers, reverse=True))    # a new list, descending
     '''),
     explanation="Here is how to sort a list in Python, in place or into a new list.")
_add("sort_by_key", _PY,
     ("sort a list of dictionaries", "sort by key", "sort list of dicts",
      "sort by a field", "sort by value"),
     code=_code('''
        people = [{"name": "Sam", "age": 31}, {"name": "Ada", "age": 36}]
        people.sort(key=lambda person: person["age"])
        print(people)  # Ada first, then Sam
     '''),
     explanation="Here is how to sort a list of dictionaries by one field.")
_add("enumerate_list", _PY,
     ("enumerate a list", "enumerate", "index and value", "loop with an index"),
     code=_code('''
        names = ["Ann", "Bob", "Cleo"]
        for index, name in enumerate(names, start=1):
            print(index, name)
     '''),
     explanation="Here is how to loop with both the index and the value.")
_add("zip_lists", _PY,
     ("zip two lists", "combine two lists", "zip lists", "pair two lists"),
     code=_code('''
        names = ["Ann", "Bob"]
        scores = [90, 85]
        for name, score in zip(names, scores):
            print(name, score)
     '''),
     explanation="Here is how to walk two lists together with zip.")
_add("filter_list", _PY,
     ("filter a list", "filter even numbers", "filter list", "keep matching items"),
     code=_code('''
        numbers = [1, 2, 3, 4, 5, 6]
        evens = [n for n in numbers if n % 2 == 0]
        print(evens)  # [2, 4, 6]
     '''),
     explanation="Here is how to filter a list with a comprehension.")
_add("map_list", _PY,
     ("map a list", "apply a function to a list", "transform a list"),
     code=_code('''
        numbers = [1, 2, 3]
        squares = [n * n for n in numbers]
        print(squares)  # [1, 4, 9]
     '''),
     explanation="Here is how to transform every item in a list.")
_add("min_max", _PY,
     ("min and max", "smallest and largest", "min max", "largest number"),
     code=_code('''
        numbers = [7, 2, 9, 4]
        print(min(numbers), max(numbers))  # 2 9
     '''),
     explanation="Here is how to get the smallest and largest values.")
_add("dict_loop", _PY,
     ("loop over a dictionary", "iterate a dict", "loop through a dict",
      "iterate key value"),
     code=_code('''
        ages = {"Sam": 31, "Ada": 36}
        for name, age in ages.items():
            print(name, age)
     '''),
     explanation="Here is how to iterate over a dictionary's keys and values.")
_add("counter_top", _PY,
     ("most common", "count occurrences", "frequency of words", "top words",
      "count items"),
     code=_code('''
        from collections import Counter

        words = "the cat the dog the bird".split()
        print(Counter(words).most_common(2))  # [('the', 3), ('cat', 1)]
     '''),
     explanation="Here is how to count occurrences and get the most common items.")
_add("defaultdict_group", _PY,
     ("defaultdict", "group by key", "group items", "group a list"),
     code=_code('''
        from collections import defaultdict

        groups = defaultdict(list)
        for word in ["apple", "avocado", "banana"]:
            groups[word[0]].append(word)
        print(dict(groups))  # {'a': ['apple', 'avocado'], 'b': ['banana']}
     '''),
     explanation="Here is how to group items by a key with a defaultdict.")
_add("set_operations", _PY,
     ("set operations", "unique values", "intersection of lists", "union of lists"),
     code=_code('''
        a = {1, 2, 3}
        b = {2, 3, 4}
        print(a & b)  # intersection -> {2, 3}
        print(a | b)  # union        -> {1, 2, 3, 4}
     '''),
     explanation="Here is how to use sets for union and intersection.")
_add("unpack_tuple", _PY,
     ("unpack a tuple", "unpacking", "multiple assignment", "unpack values"),
     code=_code('''
        point = (3, 7)
        x, y = point
        print(x, y)  # 3 7
     '''),
     explanation="Here is how to unpack a tuple into variables.")
_add("random_number", _PY,
     ("random number", "generate a random number", "randint", "random integer"),
     code=_code('''
        import random

        print(random.randint(1, 100))                    # integer, inclusive
        print(random.choice(["red", "green", "blue"]))   # random element
     '''),
     explanation="Here is how to get random numbers and random choices.")
_add("random_password", _PY,
     ("random password", "generate a password", "strong password"),
     code=_code('''
        import secrets
        import string

        alphabet = string.ascii_letters + string.digits
        password = "".join(secrets.choice(alphabet) for _ in range(16))
        print(password)
     '''),
     explanation="Here is how to generate a cryptographically strong password.")
_add("sleep_example", _PY,
     ("sleep", "delay", "pause for", "wait seconds"),
     code=_code('''
        import time

        print("waiting...")
        time.sleep(2)   # pause for 2 seconds
        print("done")
     '''),
     explanation="Here is how to pause execution for a few seconds.")
_add("env_var", _PY,
     ("environment variable", "read env", "get env var", "os.environ",
      "env variable"),
     code=_code('''
        import os

        api_key = os.environ.get("API_KEY", "default")
        print(api_key)
     '''),
     explanation="Here is how to read an environment variable safely.")
_add("subprocess_run", _PY,
     ("run a command", "subprocess", "execute a shell command",
      "run shell command", "run a program"),
     code=_code('''
        import subprocess

        result = subprocess.run(
            ["ls", "-la"], capture_output=True, text=True, check=True
        )
        print(result.stdout)
     '''),
     explanation="Here is how to run an external command and capture its output.")
_add("pretty_json", _PY,
     ("pretty print json", "format json", "pretty json"),
     code=_code('''
        import json

        data = {"name": "Sam", "scores": [1, 2, 3]}
        print(json.dumps(data, indent=2))
     '''),
     explanation="Here is how to pretty-print a Python dict as JSON.")
_add("current_timestamp", _PY,
     ("current time", "current timestamp", "current date",
      "get the date and time", "todays date"),
     code=_code('''
        from datetime import datetime

        now = datetime.now()
        print(now.isoformat())            # 2026-01-31T10:15:00
        print(now.strftime("%Y-%m-%d"))   # 2026-01-31
     '''),
     explanation="Here is how to get the current date and time.")
_add("date_difference", _PY,
     ("days between two dates", "date difference", "difference between dates"),
     code=_code('''
        from datetime import date

        start = date(2020, 1, 1)
        end = date(2021, 1, 1)
        print((end - start).days)  # 366
     '''),
     explanation="Here is how to count the days between two dates.")
_add("url_encode", _PY,
     ("url encode", "percent encode", "encode a url"),
     code=_code('''
        from urllib.parse import quote

        print(quote("hello world!", safe=""))  # hello%20world%21
     '''),
     explanation="Here is how to URL-encode a string.")
_add("base64_example", _PY,
     ("base64", "base64 encode", "base64 decode"),
     code=_code('''
        import base64

        encoded = base64.b64encode(b"hello").decode()
        print(encoded)                    # aGVsbG8=
        print(base64.b64decode(encoded))  # b'hello'
     '''),
     explanation="Here is how to Base64-encode and decode data.")
_add("hash_sha256", _PY,
     ("hash a string", "sha256", "hash password", "checksum", "hash a password"),
     code=_code('''
        import hashlib

        digest = hashlib.sha256(b"hello").hexdigest()
        print(digest)
     '''),
     explanation="Here is how to hash data with SHA-256.")
_add("regex_find_all", _PY,
     ("regex find all", "find all matches", "extract with regex",
      "regular expression match", "findall"),
     code=_code('''
        import re

        text = "call 555-1234 or 555-9876"
        print(re.findall(r"\\d{3}-\\d{4}", text))  # ['555-1234', '555-9876']
     '''),
     explanation="Here is how to find every regex match in a string.")
_add("regex_replace", _PY,
     ("regex replace", "substitute with regex", "replace with a pattern"),
     code=_code('''
        import re

        text = "a1b2c3"
        print(re.sub(r"\\d", "#", text))  # a#b#c#
     '''),
     explanation="Here is how to replace text using a regular expression.")
_add("retry_decorator", _PY,
     ("retry", "retry decorator", "try again on failure", "retry a function"),
     code=_code('''
        import time
        from functools import wraps

        def retry(times=3, delay=1.0):
            def decorator(func):
                @wraps(func)
                def wrapper(*args, **kwargs):
                    for attempt in range(times):
                        try:
                            return func(*args, **kwargs)
                        except Exception:
                            if attempt == times - 1:
                                raise
                            time.sleep(delay)
                return wrapper
            return decorator

        @retry(times=3, delay=0.5)
        def flaky():
            return "ok"
     '''),
     explanation="Here is a decorator that retries a function on failure.")
_add("lru_cache", _PY,
     ("memoize", "lru cache", "cache a function", "memoization", "cache function"),
     code=_code('''
        from functools import lru_cache

        @lru_cache(maxsize=None)
        def fib(n):
            return n if n < 2 else fib(n - 1) + fib(n - 2)

        print(fib(30))  # 832040
     '''),
     explanation="Here is how to memoise a function with an LRU cache.")
_add("dataclass_example", _PY,
     ("dataclass", "data class", "define a dataclass"),
     code=_code('''
        from dataclasses import dataclass

        @dataclass
        class Point:
            x: float
            y: float

            def length(self):
                return (self.x ** 2 + self.y ** 2) ** 0.5

        print(Point(3, 4).length())  # 5.0
     '''),
     explanation="Here is a compact class defined with @dataclass.")
_add("context_manager", _PY,
     ("context manager", "with statement class", "enter exit", "__enter__"),
     code=_code('''
        import time

        class Timer:
            def __init__(self, label):
                self.label = label

            def __enter__(self):
                self.start = time.perf_counter()
                return self

            def __exit__(self, exc_type, exc, tb):
                elapsed = time.perf_counter() - self.start
                print(f"{self.label}: {elapsed:.3f}s")

        with Timer("work"):
            sum(range(1000))
     '''),
     explanation="Here is how to write your own context manager.")
_add("logging_example", _PY,
     ("logging", "log messages", "logger", "log to console", "log a message"),
     code=_code('''
        import logging

        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
        log = logging.getLogger(__name__)

        log.info("started")
        log.warning("something looks off")
     '''),
     explanation="Here is how to set up the logging module and write messages.")
_add("unit_test", _PY,
     ("unit test", "write a test", "unittest", "test a function", "pytest"),
     code=_code('''
        import unittest

        def add(a, b):
            return a + b

        class TestAdd(unittest.TestCase):
            def test_add(self):
                self.assertEqual(add(2, 3), 5)

        if __name__ == "__main__":
            unittest.main()
     '''),
     explanation="Here is a small unit test written with the unittest module.")
_add("class_inheritance", _PY,
     ("inheritance", "subclass", "inherit", "extend a class", "base class"),
     code=_code('''
        class Animal:
            def __init__(self, name):
                self.name = name

            def speak(self):
                raise NotImplementedError

        class Dog(Animal):
            def speak(self):
                return f"{self.name} says woof"

        print(Dog("Rex").speak())  # Rex says woof
     '''),
     explanation="Here is how to subclass a base class and override a method.")
_add("js_array_sum", _JS,
     ("sum an array", "sum array", "add up numbers", "total of an array",
      "sum numbers"),
     code=_code('''
        const numbers = [1, 2, 3, 4];
        const total = numbers.reduce((sum, n) => sum + n, 0);
        console.log(total); // 10
     '''),
     explanation="Here is how to sum an array of numbers in JavaScript.")
_add("js_array_unique", _JS,
     ("unique array", "remove duplicates from an array", "dedupe an array",
      "distinct values"),
     code=_code('''
        const numbers = [1, 2, 2, 3, 3, 3];
        const unique = [...new Set(numbers)];
        console.log(unique); // [1, 2, 3]
     '''),
     explanation="Here is how to remove duplicates from an array with a Set.")
_add("js_sort_objects", _JS,
     ("sort objects", "sort an array of objects", "sort by property",
      "sort by a field"),
     code=_code('''
        const people = [{ name: "Sam", age: 31 }, { name: "Ada", age: 36 }];
        people.sort((a, b) => a.age - b.age);
        console.log(people);
     '''),
     explanation="Here is how to sort an array of objects by one property.")
_add("js_object_entries", _JS,
     ("object entries", "loop over an object", "iterate object keys",
      "object to array"),
     code=_code('''
        const scores = { sam: 90, ada: 85 };
        for (const [name, score] of Object.entries(scores)) {
          console.log(name, score);
        }
     '''),
     explanation="Here is how to iterate over an object's keys and values.")
_add("js_spread_rest", _JS,
     ("spread", "spread operator", "rest parameters", "merge objects"),
     code=_code('''
        const a = { x: 1 };
        const b = { y: 2 };
        const merged = { ...a, ...b };

        function sum(...nums) {
          return nums.reduce((total, n) => total + n, 0);
        }
        console.log(merged, sum(1, 2, 3));
     '''),
     explanation="Here is how to use spread and rest syntax in JavaScript.")
_add("js_template_literal", _JS,
     ("template literal", "template string", "string interpolation"),
     code=_code('''
        const name = "Sam";
        const score = 93.5;
        console.log(`${name} scored ${score.toFixed(1)}`);
     '''),
     explanation="Here is how to interpolate values into a template literal.")
_add("js_string_methods", _JS,
     ("string methods", "split a string", "uppercase a string", "trim a string"),
     code=_code('''
        const text = "  Hello World  ";
        console.log(text.trim());              // "Hello World"
        console.log(text.trim().toUpperCase());
        console.log("a,b,c".split(","));       // ['a', 'b', 'c']
     '''),
     explanation="Here are the common JavaScript string methods.")
_add("js_reduce", _JS,
     ("reduce an array", "reduce", "fold an array"),
     code=_code('''
        const numbers = [1, 2, 3, 4];
        const total = numbers.reduce((acc, n) => acc + n, 0);
        console.log(total); // 10
     '''),
     explanation="Here is how to reduce an array to a single value.")
_add("js_number_format", _JS,
     ("format a number", "round a number", "to fixed", "thousands separator",
      "format currency"),
     code=_code('''
        const price = 1234.5678;
        console.log(price.toFixed(2));  // "1234.57"

        const usd = new Intl.NumberFormat("en-US", {
          style: "currency",
          currency: "USD",
        }).format(price);
        console.log(usd);              // "$1,234.57"
     '''),
     explanation="Here is how to round and format numbers in JavaScript.")
_add("js_promise_all", _JS,
     ("promise all", "run promises in parallel", "wait for all promises"),
     code=_code('''
        async function loadAll(urls) {
          const responses = await Promise.all(urls.map((url) => fetch(url)));
          return Promise.all(responses.map((response) => response.json()));
        }
     '''),
     explanation="Here is how to await several promises at once with Promise.all.")
_add("js_settimeout", _JS,
     ("settimeout", "delay", "run after a delay", "call after"), 
     code=_code('''
        console.log("start");
        setTimeout(() => {
          console.log("two seconds later");
        }, 2000);
     '''),
     explanation="Here is how to run code after a delay with setTimeout.")
_add("js_localstorage", _JS,
     ("localstorage", "save to local storage", "store data in the browser",
      "persist data"),
     code=_code('''
        localStorage.setItem("theme", "dark");
        const theme = localStorage.getItem("theme");
        console.log(theme); // "dark"
        localStorage.removeItem("theme");
     '''),
     explanation="Here is how to persist a value in the browser with localStorage.")
_add("js_event_listener", _JS,
     ("event listener", "add a click listener", "listen for an event", "button click"),
     code=_code('''
        const button = document.querySelector("#save");
        button.addEventListener("click", (event) => {
          console.log("clicked", event.target);
        });
     '''),
     explanation="Here is how to attach a click event listener to an element.")
_add("js_error_handling", _JS,
     ("try catch", "error handling", "handle errors", "throw an error"),
     code=_code('''
        function parse(text) {
          try {
            return JSON.parse(text);
          } catch (error) {
            console.error("bad JSON:", error.message);
            return null;
          }
        }
     '''),
     explanation="Here is how to handle errors with try/catch in JavaScript.")
_add("js_fetch_post", _JS,
     ("post request", "fetch post", "send json to an api", "http post"),
     code=_code('''
        async function postData(url, payload) {
          const response = await fetch(url, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          return response.json();
        }
     '''),
     explanation="Here is how to send a JSON POST request with fetch.")
_add("js_queryselector", _JS,
     ("queryselector", "select an element", "get an element by id", "dom element"),
     code=_code('''
        const title = document.querySelector("#title");
        const items = document.querySelectorAll(".item");

        title.textContent = "Updated";
        items.forEach((item) => console.log(item.textContent));
     '''),
     explanation="Here is how to select and update DOM elements.")
_add("js_module", _JS,
     ("module", "import export", "es module", "es modules"),
     code=_code('''
        // math.js
        export function add(a, b) {
          return a + b;
        }

        // main.js
        import { add } from "./math.js";
        console.log(add(2, 3)); // 5
     '''),
     explanation="Here is how to split code into ES modules with import/export.")
_add("js_closure", _JS,
     ("closure", "closures", "function returning a function"),
     code=_code('''
        function counter() {
          let count = 0;
          return function () {
            count += 1;
            return count;
          };
        }

        const next = counter();
        console.log(next(), next(), next()); // 1 2 3
     '''),
     explanation="Here is a closure: an inner function that remembers outer state.")
_add("js_random", _JS,
     ("random number", "random integer", "pick a random element"),
     code=_code('''
        const n = Math.floor(Math.random() * 100) + 1; // 1..100
        const colors = ["red", "green", "blue"];
        const pick = colors[Math.floor(Math.random() * colors.length)];
        console.log(n, pick);
     '''),
     explanation="Here is how to get random numbers and pick a random element.")
_add("js_date", _JS,
     ("current date", "format a date", "date in javascript", "todays date"),
     code=_code('''
        const now = new Date();
        console.log(now.toISOString());
        console.log(now.toLocaleDateString("en-US"));
     '''),
     explanation="Here is how to get and format the current date in JavaScript.")
_add("js_regex", _JS,
     ("regex in javascript", "regular expression", "test a pattern", "match a string"),
     code=_code('''
        const text = "call 555-1234";
        const match = text.match(/\\d{3}-\\d{4}/);
        console.log(match && match[0]); // "555-1234"
        console.log(/\\d+/.test(text)); // true
     '''),
     explanation="Here is how to test and match with regular expressions in JS.")
_add("html_link_css", _HTML,
     ("link stylesheet", "connect css to html", "include a stylesheet", "link css"),
     code=_code('''
        <!DOCTYPE html>
        <html lang="en">
        <head>
          <meta charset="utf-8">
          <title>My page</title>
          <link rel="stylesheet" href="styles.css">
        </head>
        <body>
          <h1>Hello</h1>
        </body>
        </html>
     '''),
     explanation="Here is how to connect an external CSS file to an HTML page.")
_add("html_semantic", _HTML,
     ("semantic html", "page layout", "header main footer", "html5 layout"),
     code=_code('''
        <header>
          <h1>My site</h1>
        </header>
        <nav>
          <a href="/">Home</a>
          <a href="/about">About</a>
        </nav>
        <main>
          <article>
            <h2>First post</h2>
            <p>Content goes here.</p>
          </article>
        </main>
        <footer>
          <p>&copy; 2026</p>
        </footer>
     '''),
     explanation="Here is a page skeleton built from semantic HTML5 elements.")
_add("html_image", _HTML,
     ("image tag", "add an image", "html image", "img tag"),
     code=_code('''
        <img src="cat.jpg" alt="A sleeping cat" width="320">
     '''),
     explanation="Here is how to embed an image with a useful alt attribute.")
_add("html_list", _HTML,
     ("html list", "unordered list", "ordered list", "bullet list"),
     code=_code('''
        <ul>
          <li>Milk</li>
          <li>Eggs</li>
          <li>Bread</li>
        </ul>

        <ol>
          <li>First</li>
          <li>Second</li>
        </ol>
     '''),
     explanation="Here is how to write unordered and ordered HTML lists.")
_add("html_meta_viewport", _HTML,
     ("viewport meta", "responsive meta tag", "mobile viewport", "viewport tag"),
     code=_code('''
        <meta name="viewport" content="width=device-width, initial-scale=1">
     '''),
     explanation="Here is the viewport tag that makes a page mobile-friendly.")
_add("html_anchor", _HTML,
     ("hyperlink", "anchor tag", "link to a page", "html link"),
     code=_code('''
        <a href="https://example.com" target="_blank" rel="noopener">Visit example</a>
     '''),
     explanation="Here is how to make a safe external hyperlink.")
_add("css_variables", _CSS,
     ("css variables", "custom properties", "define colors in css",
      "css custom properties"),
     code=_code('''
        :root {
          --bg: #ffffff;
          --fg: #1a1a1a;
          --accent: #c14d3a;
        }

        body {
          background: var(--bg);
          color: var(--fg);
        }
     '''),
     explanation="Here is how to define and use CSS custom properties.")
_add("css_hover_transition", _CSS,
     ("hover effect", "css transition", "smooth hover", "transition on hover"),
     code=_code('''
        .button {
          background: #c14d3a;
          transition: background 0.2s ease, transform 0.2s ease;
        }

        .button:hover {
          background: #a83c2b;
          transform: translateY(-2px);
        }
     '''),
     explanation="Here is how to add a smooth hover animation with transitions.")
_add("css_dark_mode", _CSS,
     ("dark mode css", "prefers color scheme", "dark theme css", "dark mode"),
     code=_code('''
        @media (prefers-color-scheme: dark) {
          :root {
            --bg: #111111;
            --fg: #f5f5f5;
          }
        }

        body {
          background: var(--bg);
          color: var(--fg);
        }
     '''),
     explanation="Here is how to follow the visitor's light/dark preference in CSS.")
_add("css_card", _CSS,
     ("card style", "css card", "profile card"),
     code=_code('''
        .card {
          background: #ffffff;
          border: 1px solid #e5e5e5;
          border-radius: 12px;
          padding: 20px;
          box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        }
     '''),
     explanation="Here is a clean, reusable card style.")
_add("css_sticky_header", _CSS,
     ("sticky header", "sticky navbar", "sticky nav"),
     code=_code('''
        .header {
          position: sticky;
          top: 0;
          background: #ffffff;
          z-index: 10;
        }
     '''),
     explanation="Here is how to keep a header fixed while the page scrolls.")
_add("bash_list_files", _BASH,
     ("list files", "list files in a directory", "ls command", "show files",
      "list directory contents", "bash ls"),
     code=_code('''
        ls -lah                      # long listing, all files, human sizes
        ls -1 *.py                   # just the names, one per line
        ls -d */                    # directories only
        find . -maxdepth 1 -type f -name "*.log"   # by pattern
     '''),
     explanation="Here are the usual ways to list the files in a directory.")
_add("bash_find", _BASH,
     ("find files by name", "find files recursively", "locate files",
      "search for a file", "find command"),
     code=_code('''
        find . -name "config.json"          # by name, anywhere below
        find . -type f -mtime -7             # changed in the last week
        find . -type f -size +100M           # bigger than 100 MB
        find . -type f -exec grep -l "TODO" {} \\;
     '''),
     explanation="Here is how to find files by name, date, size or contents.")
_add("bash_count_lines", _BASH,
     ("count lines", "count lines in a file", "wc -l", "line count",
      "number of lines"),
     code=_code('''
        wc -l access.log          # lines in one file
        cat *.log | wc -l         # lines across several files
        grep -c "ERROR" app.log   # lines that match a pattern
     '''),
     explanation="Here is how to count the lines in a file.")
_add("bash_loop_over_files", _BASH,
     ("loop over files", "for file in", "iterate files", "process files"),
     code=_code('''
        for file in *.txt; do
            echo "processing $file"
        done
     '''),
     explanation="Here is how to loop over the files in a directory.")
_add("bash_rename_files", _BASH,
     ("rename files", "batch rename", "rename a group of files"),
     code=_code('''
        for file in *.jpeg; do
            mv "$file" "${file%.jpeg}.jpg"
        done
     '''),
     explanation="Here is how to batch-rename files in a shell loop.")
_add("bash_read_input", _BASH,
     ("read user input", "prompt for input", "read from stdin"),
     code=_code('''
        read -p "What is your name? " name
        echo "Hello, $name"
     '''),
     explanation="Here is how to prompt for and read user input in Bash.")
_add("bash_redirect", _BASH,
     ("redirect output", "write to a file in bash", "append to a file in bash"),
     code=_code('''
        ./script.sh > output.log 2>&1   # stdout and stderr to a file
        ./script.sh >> append.log       # append instead of overwrite
     '''),
     explanation="Here is how to redirect stdout and stderr to files.")
_add("bash_grep", _BASH,
     ("grep for text", "search files for text", "find text in files",
      "recursive search"),
     code=_code('''
        grep -rn "TODO" ./src
     '''),
     explanation="Here is how to recursively search for text with grep.")
_add("bash_case", _BASH,
     ("case statement", "switch in bash", "bash case"),
     code=_code('''
        case "$1" in
            start) echo "starting" ;;
            stop)  echo "stopping" ;;
            *)     echo "usage: $0 {start|stop}" ;;
        esac
     '''),
     explanation="Here is how to branch on a value with a Bash case statement.")
_add("sql_where", _SQL,
     ("sql where", "filter rows", "where clause", "filter with a condition"),
     code=_code('''
        SELECT id, name FROM users
        WHERE active = 1 AND age >= 18;
     '''),
     explanation="Here is a SQL SELECT that filters rows with WHERE.")
_add("sql_order_limit", _SQL,
     ("order by", "limit results", "top results", "sort results", "order results"),
     code=_code('''
        SELECT name, created_at FROM users
        ORDER BY created_at DESC
        LIMIT 10;
     '''),
     explanation="Here is how to sort results and take the top rows.")
_add("sql_count", _SQL,
     ("count rows", "sql count", "average in sql", "aggregate functions",
      "sql average"),
     code=_code('''
        SELECT COUNT(*) AS total,
               AVG(age)  AS average_age
        FROM users;
     '''),
     explanation="Here is how to aggregate rows with COUNT and AVG.")
_add("sql_distinct", _SQL,
     ("distinct values", "sql distinct", "unique rows"),
     code=_code('''
        SELECT DISTINCT country FROM users ORDER BY country;
     '''),
     explanation="Here is how to return only unique values with DISTINCT.")
_add("sql_subquery", _SQL,
     ("subquery", "nested query", "select inside select"),
     code=_code('''
        SELECT name FROM users
        WHERE id IN (
            SELECT user_id FROM orders WHERE total > 100
        );
     '''),
     explanation="Here is a SQL query that filters with a subquery.")
_add("sql_index", _SQL,
     ("create index", "sql index", "speed up a query"),
     code=_code('''
        CREATE INDEX idx_users_email ON users (email);
     '''),
     explanation="Here is how to add an index to speed up lookups.")
_add("java_hello_world", _JAVA,
     ("hello world in java", "java main", "java hello world", "java program"),
     code=_code('''
        public class Main {
            public static void main(String[] args) {
                System.out.println("Hello, world!");
            }
        }
     '''),
     explanation="Here is the minimal Java program that prints to the console.")
_add("java_for_loop", _JAVA,
     ("for loop in java", "for loop", "java loop", "loop in java"),
     code=_code('''
        for (int i = 0; i < 5; i++) {
            System.out.println(i);
        }
     '''),
     explanation="Here is a classic counted for loop in Java.")
_add("java_class", _JAVA,
     ("java class", "class", "class in java", "define a java class"),
     code=_code('''
        public class Dog {
            private final String name;

            public Dog(String name) {
                this.name = name;
            }

            public String speak() {
                return name + " says woof";
            }

            public static void main(String[] args) {
                System.out.println(new Dog("Rex").speak());
            }
        }
     '''),
     explanation="Here is a small Java class with a constructor and a method.")
_add("java_fibonacci", _JAVA,
     ("fibonacci in java", "java fibonacci"),
     code=_code('''
        static long fib(int n) {
            long a = 0, b = 1;
            for (int i = 0; i < n; i++) {
                long next = a + b;
                a = b;
                b = next;
            }
            return a;
        }
     '''),
     explanation="Here is an iterative Fibonacci function in Java.")
_add("java_sort_array", _JAVA,
     ("sort an array in java", "java sort", "sort in java"),
     code=_code('''
        import java.util.Arrays;

        int[] numbers = {3, 1, 4, 1, 5};
        Arrays.sort(numbers);
        System.out.println(Arrays.toString(numbers));
     '''),
     explanation="Here is how to sort an array in Java with Arrays.sort.")
_add("java_read_file", _JAVA,
     ("read a file in java", "read a file", "java read file", "java file io"),
     code=_code('''
        import java.nio.file.Files;
        import java.nio.file.Path;
        import java.util.List;

        List<String> lines = Files.readAllLines(Path.of("notes.txt"));
        for (String line : lines) {
            System.out.println(line);
        }
     '''),
     explanation="Here is how to read a file line by line in Java.")
_add("java_fizzbuzz", _JAVA,
     ("fizzbuzz in java", "java fizzbuzz"),
     code=_code('''
        for (int i = 1; i <= 100; i++) {
            if (i % 15 == 0)      System.out.println("FizzBuzz");
            else if (i % 3 == 0)  System.out.println("Fizz");
            else if (i % 5 == 0)  System.out.println("Buzz");
            else                  System.out.println(i);
        }
     '''),
     explanation="Here is the FizzBuzz loop written in Java.")
_add("java_opengl_render", _JAVA,
     ("java rendering optimization", "render optimization", "java opengl render",
      "opengl rendering", "lwjgl render", "render loop"),
     code=_code('''
        import org.lwjgl.opengl.GL11;

        public class Renderer {
            public void render() {
                // Clear once per frame; redundant clears waste GPU bandwidth.
                GL11.glClear(GL11.GL_COLOR_BUFFER_BIT | GL11.GL_DEPTH_BUFFER_BIT);

                // Enable back-face culling: the GPU skips roughly half the triangles.
                GL11.glEnable(GL11.GL_CULL_FACE);
                GL11.glCullFace(GL11.GL_BACK);

                // Depth test so hidden pixels are rejected before fragment work.
                GL11.glEnable(GL11.GL_DEPTH_TEST);

                // Draw opaque geometry first, then transparent - reduces overdraw.
                drawOpaque();
                drawTransparent();
            }

            private void drawOpaque() {
                // Opaque pass here.
            }

            private void drawTransparent() {
                // Transparent pass, sorted back-to-front.
            }
        }
     '''),
     explanation="Here is a Java/LWJGL rendering loop with back-face culling, depth testing, and opaque-then-transparent ordering to cut GPU overdraw.")
_add("java_frustum_culling", _JAVA,
     ("java frustum culling", "culling", "frustum cull", "java view frustum"),
     code=_code('''
        public class FrustumCuller {
            private final float[] planes = new float[6 * 4];

            public boolean isVisible(float minX, float minY, float minZ,
                                     float maxX, float maxY, float maxZ) {
                // Test the 8 corners of the bounding box against each frustum plane.
                // If all corners are outside any one plane, the box is invisible.
                for (int p = 0; p < 6; p++) {
                    int inside = 0;
                    float nx = planes[p * 4], ny = planes[p * 4 + 1];
                    float nz = planes[p * 4 + 2], d = planes[p * 4 + 3];
                    float[][] corners = {
                        {minX, minY, minZ}, {maxX, minY, minZ},
                        {minX, maxY, minZ}, {maxX, maxY, minZ},
                        {minX, minY, maxZ}, {maxX, minY, maxZ},
                        {minX, maxY, maxZ}, {maxX, maxY, maxZ},
                    };
                    for (float[] c : corners) {
                        if (nx * c[0] + ny * c[1] + nz * c[2] + d >= 0) inside++;
                    }
                    if (inside == 0) return false;   // fully outside this plane
                }
                return true;                         // potentially visible
            }
        }
     '''),
     explanation="Here is Java frustum culling: objects whose bounding box lies fully outside any frustum plane are skipped entirely, saving draw calls and GPU work.")
_add("java_vbo_render", _JAVA,
     ("java vbo render", "vertex buffer object", "vbo", "java vertex buffer"),
     code=_code('''
        import org.lwjgl.opengl.GL15;
        import org.lwjgl.opengl.GL20;
        import org.lwjgl.opengl.GL30;

        public class VboMesh {
            private final int vao, vbo, ibo, indexCount;

            public VboMesh(float[] vertices, int[] indices) {
                vao = GL30.glGenVertexArrays();
                GL30.glBindVertexArray(vao);

                vbo = GL15.glGenBuffers();
                GL15.glBindBuffer(GL15.GL_ARRAY_BUFFER, vbo);
                GL15.glBufferData(GL15.GL_ARRAY_BUFFER, vertices, GL15.GL_STATIC_DRAW);

                ibo = GL15.glGenBuffers();
                GL15.glBindBuffer(GL15.GL_ELEMENT_ARRAY_BUFFER, ibo);
                GL15.glBufferData(GL15.GL_ELEMENT_ARRAY_BUFFER, indices, GL15.GL_STATIC_DRAW);

                indexCount = indices.length;
                // Vertex attribute layout goes here (position, normal, uv...).
                GL20.glVertexAttribPointer(0, 3, GL11.GL_FLOAT, false, 0, 0);
                GL20.glEnableVertexAttribArray(0);
                GL30.glBindVertexArray(0);
            }

            public void render() {
                GL30.glBindVertexArray(vao);
                GL11.glDrawElements(GL11.GL_TRIANGLES, indexCount, GL11.GL_UNSIGNED_INT, 0);
                GL30.glBindVertexArray(0);
            }
        }
     '''),
     explanation="Here is Java VBO rendering: geometry is uploaded to the GPU once and drawn with indexed elements, avoiding per-frame CPU-to-GPU uploads.")
_add("java_shader_uniform_cache", _JAVA,
     ("java shader uniform cache", "uniform cache", "java shader optimization",
      "shader uniform location"),
     code=_code('''
        import org.lwjgl.opengl.GL20;
        import java.util.HashMap;
        import java.util.Map;

        public class Shader {
            private final int program;
            private final Map<String, Integer> uniformLocations = new HashMap<>();

            public Shader(int program) {
                this.program = program;
            }

            public void setUniform1i(String name, int value) {
                int loc = uniformLocation(name);
                if (loc >= 0) GL20.glUniform1i(loc, value);
            }

            private int uniformLocation(String name) {
                return uniformLocations.computeIfAbsent(name,
                    n -> GL20.glGetUniformLocation(program, n));
            }
        }
     '''),
     explanation="Here is a Java shader uniform cache: glGetUniformLocation is expensive, so locations are looked up once and reused, cutting per-frame driver overhead.")
_add("cpp_hello_world", _CPP,
     ("hello world in c++", "cpp hello world", "c++ main", "c++ program"),
     code=_code('''
        #include <iostream>

        int main() {
            std::cout << "Hello, world!" << std::endl;
            return 0;
        }
     '''),
     explanation="Here is the minimal C++ program that prints to the console.")
_add("cpp_for_loop", _CPP,
     ("for loop in c++", "for loop", "cpp loop", "loop in c++"),
     code=_code('''
        #include <iostream>

        int main() {
            for (int i = 0; i < 5; ++i) {
                std::cout << i << '\\n';
            }
            return 0;
        }
     '''),
     explanation="Here is a classic counted for loop in C++.")
_add("cpp_class", _CPP,
     ("class in c++", "class", "cpp class", "define a cpp class"),
     code=_code('''
        #include <iostream>
        #include <string>
        #include <utility>

        class Dog {
        public:
            explicit Dog(std::string name) : name_(std::move(name)) {}

            std::string speak() const { return name_ + " says woof"; }

        private:
            std::string name_;
        };

        int main() {
            Dog dog("Rex");
            std::cout << dog.speak() << '\\n';
            return 0;
        }
     '''),
     explanation="Here is a small C++ class with a constructor and a method.")
_add("cpp_vector", _CPP,
     ("vector in c++", "vector", "cpp vector", "dynamic array c++"),
     code=_code('''
        #include <iostream>
        #include <vector>

        int main() {
            std::vector<int> numbers = {1, 2, 3};
            numbers.push_back(4);
            for (int n : numbers) {
                std::cout << n << ' ';
            }
            return 0;
        }
     '''),
     explanation="Here is how to grow and walk a std::vector in C++.")
_add("cpp_sort", _CPP,
     ("sort a vector", "sort in c++", "cpp sort", "std sort"),
     code=_code('''
        #include <algorithm>
        #include <vector>

        std::vector<int> numbers = {3, 1, 4, 1, 5};
        std::sort(numbers.begin(), numbers.end());
     '''),
     explanation="Here is how to sort a vector with std::sort.")
_add("cpp_read_file", _CPP,
     ("read a file in c++", "read a file", "cpp read file", "ifstream"),
     code=_code('''
        #include <fstream>
        #include <iostream>
        #include <string>

        int main() {
            std::ifstream file("notes.txt");
            std::string line;
            while (std::getline(file, line)) {
                std::cout << line << '\\n';
            }
            return 0;
        }
     '''),
     explanation="Here is how to read a file line by line in C++.")


# ---- TypeScript -----------------------------------------------------------
_add("ts_hello_world", _TS,
     ("hello world in typescript", "typescript hello world", "ts console log"),
     code=_code('''
        console.log("Hello, world!");
     '''),
     explanation="Here is the smallest TypeScript program: printing to the console.")
_add("ts_interface", _TS,
     ("typescript interface", "define an interface", "typescript interface example"),
     code=_code('''
        interface User {
            id: number;
            name: string;
            email?: string;
        }

        const user: User = { id: 1, name: "Ada" };
        console.log(user.name);
     '''),
     explanation="Here is a TypeScript interface that describes the shape of an object.")
_add("ts_type_alias", _TS,
     ("typescript type alias", "type alias", "typescript type"),
     code=_code('''
        type Status = "idle" | "loading" | "success" | "error";

        let status: Status = "idle";
        status = "loading";
     '''),
     explanation="Here is a TypeScript type alias that restricts a value to a fixed set of options.")
_add("ts_class", _TS,
     ("typescript class", "class in typescript", "typescript class example"),
     code=_code('''
        class Rectangle {
            constructor(public width: number, public height: number) {}

            area(): number {
                return this.width * this.height;
            }
        }

        const rect = new Rectangle(4, 5);
        console.log(rect.area()); // 20
     '''),
     explanation="Here is a TypeScript class with constructor parameter properties and a method.")
_add("ts_array_map_filter", _TS,
     ("typescript map filter", "map and filter array", "typescript array methods"),
     code=_code('''
        const numbers = [1, 2, 3, 4, 5, 6];
        const doubled = numbers.map((n) => n * 2);
        const evens = numbers.filter((n) => n % 2 === 0);

        console.log(doubled); // [2, 4, 6, 8, 10, 12]
        console.log(evens);   // [2, 4, 6]
     '''),
     explanation="Here is how to transform and filter an array in TypeScript.")
_add("ts_find", _TS,
     ("typescript find", "find an element", "array find typescript"),
     code=_code('''
        const users = [
            { id: 1, name: "Ada" },
            { id: 2, name: "Sam" },
        ];

        const found = users.find((u) => u.id === 2);
        console.log(found?.name); // "Sam"
     '''),
     explanation="Here is how to find a single element in a TypeScript array.")
_add("ts_fetch_json", _TS,
     ("typescript fetch json", "fetch api typescript", "typescript async fetch"),
     code=_code('''
        async function fetchJson<T>(url: string): Promise<T> {
            const response = await fetch(url);
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}`);
            }
            return response.json();
        }
     '''),
     explanation="Here is a generic TypeScript function that fetches and parses JSON from an API.")
_add("ts_promise", _TS,
     ("typescript promise", "new promise", "typescript async"),
     code=_code('''
        function delay(ms: number): Promise<void> {
            return new Promise((resolve) => setTimeout(resolve, ms));
        }

        async function main() {
            console.log("start");
            await delay(1000);
            console.log("done after 1 second");
        }

        main();
     '''),
     explanation="Here is a TypeScript promise that resolves after a delay, used with async/await.")
_add("ts_generic", _TS,
     ("typescript generic", "generic function", "typescript generics"),
     code=_code('''
        function first<T>(items: T[]): T | undefined {
            return items.length > 0 ? items[0] : undefined;
        }

        console.log(first([1, 2, 3])); // 1
        console.log(first(["a", "b"])); // "a"
     '''),
     explanation="Here is a generic TypeScript function that works over any element type.")
_add("ts_type_guard", _TS,
     ("typescript type guard", "type narrowing", "typescript typeof"),
     code=_code('''
        function isString(value: unknown): value is string {
            return typeof value === "string";
        }

        function print(value: unknown) {
            if (isString(value)) {
                console.log(value.toUpperCase());
            }
        }
     '''),
     explanation="Here is a TypeScript type guard that narrows an unknown value to a string.")
_add("ts_enum", _TS,
     ("typescript enum", "enum", "typescript enum example"),
     code=_code('''
        enum Direction {
            Up = "UP",
            Down = "DOWN",
            Left = "LEFT",
            Right = "RIGHT",
        }

        let move: Direction = Direction.Up;
        console.log(move); // "UP"
     '''),
     explanation="Here is a TypeScript enum that gives friendly names to a set of constants.")
_add("ts_destructure", _TS,
     ("typescript destructuring", "destructure object", "typescript destructure"),
     code=_code('''
        const user = { name: "Ada", age: 36 };
        const { name, age } = user;
        const updated = { ...user, age: 37 };

        console.log(`${name} is ${age}`);
        console.log(updated);
     '''),
     explanation="Here is TypeScript object destructuring and spread syntax.")
_add("ts_optional_chain", _TS,
     ("typescript optional chaining", "?. operator", "typescript null check"),
     code=_code('''
        type Address = { city?: string };

        const person: Address = {};
        console.log(person.city?.toUpperCase() ?? "unknown");
     '''),
     explanation="Here is TypeScript optional chaining (?.) with a nullish fallback (??).")
_add("ts_readonly", _TS,
     ("typescript readonly", "readonly array", "typescript readonly"),
     code=_code('''
        const tags: readonly string[] = ["a", "b", "c"];
        // tags.push("d"); // error: cannot push to a readonly array
        console.log(tags[0]); // "a"
     '''),
     explanation="Here is how to mark an array as readonly so it cannot be mutated.")

# ---- Python: standard library and OOP -------------------------------------
_add("py_pathlib", _PY,
     ("pathlib", "path object", "python pathlib read write file"),
     code=_code('''
        from pathlib import Path

        path = Path("notes.txt")
        path.write_text("hello\\n", encoding="utf-8")
        text = path.read_text(encoding="utf-8")
        print(text.strip())  # hello
     '''),
     explanation="Here is how to read and write files with pathlib, the modern path API.")
_add("py_typing", _PY,
     ("python type hints", "type annotation", "python typing"),
     code=_code('''
        from typing import List, Dict, Optional

        def greet(names: List[str], prefix: Optional[str] = None) -> Dict[str, str]:
            return {name: f"{prefix or 'Hello'}, {name}!" for name in names}

        print(greet(["Ada", "Sam"]))
     '''),
     explanation="Here is how to add type hints to function arguments and return values.")
_add("py_asyncio", _PY,
     ("python asyncio", "async await python", "python asynchronous"),
     code=_code('''
        import asyncio

        async def count(name: str, seconds: float):
            print(f"{name} starting")
            await asyncio.sleep(seconds)
            print(f"{name} done after {seconds}s")

        async def main():
            await asyncio.gather(count("A", 1), count("B", 2))

        asyncio.run(main())
     '''),
     explanation="Here is how to run asynchronous tasks concurrently with asyncio.")
_add("py_itertools_chain", _PY,
     ("itertools chain", "chain iterables", "python itertools"),
     code=_code('''
        from itertools import chain

        combined = list(chain([1, 2], [3, 4], "ab"))
        print(combined)  # [1, 2, 3, 4, 'a', 'b']
     '''),
     explanation="Here is how to chain several iterables into one with itertools.")
_add("py_namedtuple", _PY,
     ("python namedtuple", "named tuple", "collections namedtuple"),
     code=_code('''
        from collections import namedtuple

        Point = namedtuple("Point", ["x", "y"])
        p = Point(3, 4)
        print(p.x, p.y)  # 3 4
     '''),
     explanation="Here is how to create a lightweight, immutable record with namedtuple.")
_add("py_deque", _PY,
     ("python deque", "double ended queue", "collections deque"),
     code=_code('''
        from collections import deque

        d = deque([1, 2, 3], maxlen=3)
        d.append(4)
        print(d)  # deque([2, 3, 4], maxlen=3)
     '''),
     explanation="Here is how to use a deque with a maximum length that drops old items.")
_add("py_tempfile", _PY,
     ("python tempfile", "temporary file", "create temp file"),
     code=_code('''
        import tempfile
        import os

        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt") as handle:
            handle.write("temporary data")
            name = handle.name

        print(open(name).read())  # temporary data
        os.remove(name)
     '''),
     explanation="Here is how to create a temporary file and clean it up afterwards.")
_add("py_property", _PY,
     ("python property", "@property", "python getter setter"),
     code=_code('''
        class Celsius:
            def __init__(self, temperature=0):
                self._temperature = temperature

            @property
            def temperature(self):
                return self._temperature

            @temperature.setter
            def temperature(self, value):
                if value < -273.15:
                    raise ValueError("below absolute zero")
                self._temperature = value
     '''),
     explanation="Here is how to use @property to validate and control attribute access.")
_add("py_class_static", _PY,
     ("classmethod", "staticmethod", "python class method static method"),
     code=_code('''
        class Date:
            def __init__(self, day, month, year):
                self.day = day
                self.month = month
                self.year = year

            @classmethod
            def from_string(cls, date_string):
                day, month, year = map(int, date_string.split("-"))
                return cls(day, month, year)

            @staticmethod
            def is_leap(year):
                return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)

        print(Date.from_string("11-10-2026"))
        print(Date.is_leap(2024))  # True
     '''),
     explanation="Here is how to use @classmethod and @staticmethod in a Python class.")
_add("py_enum", _PY,
     ("python enum", "enumeration", "python enum class"),
     code=_code('''
        from enum import Enum

        class Color(Enum):
            RED = 1
            GREEN = 2
            BLUE = 3

        print(Color.RED.name)  # RED
        print(Color.RED.value)  # 1
     '''),
     explanation="Here is how to define an enumeration with the enum module.")
_add("py_sqlite3", _PY,
     ("python sqlite", "sqlite3 database", "python database example"),
     code=_code('''
        import sqlite3

        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO users (name) VALUES (?)", ("Ada",))
        for row in conn.execute("SELECT name FROM users"):
            print(row)
        conn.close()
     '''),
     explanation="Here is how to create an in-memory SQLite database and query it.")
_add("py_path_ops", _PY,
     ("python check if path exists", "create directory", "python path exists mkdir"),
     code=_code('''
        from pathlib import Path

        path = Path("data")
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            print("created", path)
     '''),
     explanation="Here is how to check whether a path exists and create directories with pathlib.")

# ---- JavaScript: arrays, objects, dates -----------------------------------
_add("js_find", _JS,
     ("javascript find", "find element in array", "array find javascript"),
     code=_code('''
        const users = [
            { id: 1, name: "Ada" },
            { id: 2, name: "Sam" },
        ];

        const found = users.find((u) => u.id === 2);
        console.log(found?.name); // "Sam"
     '''),
     explanation="Here is how to find a single element in a JavaScript array.")
_add("js_every_some", _JS,
     ("javascript every some", "array every", "array some"),
     code=_code('''
        const numbers = [2, 4, 6, 8];
        console.log(numbers.every((n) => n % 2 === 0)); // true
        console.log(numbers.some((n) => n > 6));        // true
     '''),
     explanation="Here is how to test every or some array elements with every() and some().")
_add("js_object_keys", _JS,
     ("javascript object keys", "object keys values", "javascript object iteration"),
     code=_code('''
        const scores = { sam: 90, ada: 85 };
        console.log(Object.keys(scores));   // ["sam", "ada"]
        console.log(Object.values(scores)); // [90, 85]
        console.log(Object.entries(scores)); // [["sam", 90], ["ada", 85]]
     '''),
     explanation="Here is how to get an object's keys, values and entries.")
_add("js_set_map", _JS,
     ("javascript set", "javascript map", "set and map"),
     code=_code('''
        const seen = new Set([1, 2, 2, 3]);
        console.log(seen.size); // 3

        const ages = new Map([["Ada", 36], ["Sam", 31]]);
        console.log(ages.get("Ada")); // 36
     '''),
     explanation="Here is how to use Set for unique values and Map for keyed data.")
_add("js_flatmap", _JS,
     ("javascript flatmap", "array flat map", "flatten array javascript"),
     code=_code('''
        const nested = [[1, 2], [3, 4], [5]];
        const flat = nested.flatMap((row) => row.map((n) => n * 2));
        console.log(flat); // [2, 4, 6, 8, 10]
     '''),
     explanation="Here is how to flatten and map an array in one step with flatMap.")
_add("js_intl", _JS,
     ("javascript intl", "format currency javascript", "number format javascript"),
     code=_code('''
        const price = 1234.5;
        const usd = new Intl.NumberFormat("en-US", {
            style: "currency",
            currency: "USD",
        }).format(price);
        console.log(usd); // "$1,234.50"
     '''),
     explanation="Here is how to format numbers and currency for a locale with Intl.")
_add("js_slice_splice", _JS,
     ("javascript slice splice", "array slice", "array splice"),
     code=_code('''
        const items = ["a", "b", "c", "d"];
        console.log(items.slice(1, 3)); // ["b", "c"]

        items.splice(1, 1, "x");
        console.log(items); // ["a", "x", "c", "d"]
     '''),
     explanation="Here is how to slice a copy and splice items in place in JavaScript.")

# ---- Bash: env, loops, pipelines ------------------------------------------
_add("bash_env", _BASH,
     ("bash environment variable", "echo env", "bash env variable"),
     code=_code('''
        #!/usr/bin/env bash
        echo "Home: $HOME"
        name="${NAME:-guest}"
        echo "Hello, $name"
     '''),
     explanation="Here is how to read environment variables in Bash with a default fallback.")
_add("bash_while_read", _BASH,
     ("bash while read", "read file line by line bash", "bash loop lines"),
     code=_code('''
        #!/usr/bin/env bash
        while IFS= read -r line; do
            echo "Line: $line"
        done < notes.txt
     '''),
     explanation="Here is how to read a file line by line in Bash safely.")
_add("bash_function", _BASH,
     ("bash function", "shell function", "bash function example"),
     code=_code('''
        #!/usr/bin/env bash
        greet() {
            echo "Hello, $1"
        }

        greet "Ada"
     '''),
     explanation="Here is how to define and call a Bash function with an argument.")
_add("bash_pipeline", _BASH,
     ("bash pipeline", "pipe command", "bash sort uniq"),
     code=_code('''
        cat access.log \
            | awk '{print $1}' \
            | sort \
            | uniq -c \
            | sort -rn
     '''),
     explanation="Here is how to chain commands into a pipeline that counts and ranks items.")

# ---- SQL: advanced queries ------------------------------------------------
_add("sql_window", _SQL,
     ("sql window function", "rank over partition", "sql over"),
     code=_code('''
        SELECT name, department, salary,
               RANK() OVER (PARTITION BY department ORDER BY salary DESC) AS rank
        FROM employees;
     '''),
     explanation="Here is a SQL window function that ranks salaries within each department.")
_add("sql_cte", _SQL,
     ("sql cte", "common table expression", "with clause sql"),
     code=_code('''
        WITH high_earners AS (
            SELECT id, name FROM employees WHERE salary > 100000
        )
        SELECT * FROM high_earners;
     '''),
     explanation="Here is a SQL common table expression (WITH) that names a subquery for reuse.")
_add("sql_case", _SQL,
     ("sql case", "case when sql", "sql conditional"),
     code=_code('''
        SELECT name,
               CASE
                   WHEN salary >= 100000 THEN "senior"
                   WHEN salary >= 60000 THEN "mid"
                   ELSE "junior"
               END AS level
        FROM employees;
     '''),
     explanation="Here is how to use CASE to compute a value conditionally in SQL.")
_add("sql_union", _SQL,
     ("sql union", "combine queries", "sql union all"),
     code=_code('''
        SELECT name FROM current_employees
        UNION
        SELECT name FROM former_employees;
     '''),
     explanation="Here is how to combine two queries with UNION, removing duplicates.")
_add("sql_like", _SQL,
     ("sql like", "sql wildcard", "pattern match sql"),
     code=_code('''
        SELECT name FROM users
        WHERE email LIKE "%@example.com";
     '''),
     explanation="Here is how to match a text pattern with SQL LIKE and wildcards.")

# ---- Java: collections and streams ----------------------------------------
_add("java_arraylist", _JAVA,
     ("java arraylist", "java list", "arraylist java"),
     code=_code('''
        import java.util.ArrayList;
        import java.util.List;

        List<String> names = new ArrayList<>();
        names.add("Ada");
        names.add("Sam");
        System.out.println(names.get(0)); // Ada
     '''),
     explanation="Here is how to use an ArrayList as a resizable list in Java.")
_add("java_hashmap", _JAVA,
     ("java hashmap", "java map", "hashmap java"),
     code=_code('''
        import java.util.HashMap;
        import java.util.Map;

        Map<String, Integer> ages = new HashMap<>();
        ages.put("Ada", 36);
        ages.put("Sam", 31);
        System.out.println(ages.get("Ada")); // 36
     '''),
     explanation="Here is how to use a HashMap for key-value lookups in Java.")
_add("java_stream", _JAVA,
     ("java stream", "stream filter java", "java lambda"),
     code=_code('''
        import java.util.Arrays;
        import java.util.List;
        import java.util.stream.Collectors;

        List<Integer> numbers = Arrays.asList(1, 2, 3, 4, 5, 6);
        List<Integer> evens = numbers.stream()
            .filter((n) -> n % 2 == 0)
            .collect(Collectors.toList());
        System.out.println(evens); // [2, 4, 6]
     '''),
     explanation="Here is how to filter and collect a stream in Java.")

# ---- C++: strings, maps, inheritance --------------------------------------
_add("cpp_string", _CPP,
     ("c++ string", "std string", "cpp string example"),
     code=_code('''
        #include <iostream>
        #include <string>

        int main() {
            std::string name = "Ada";
            name += " Lovelace";
            std::cout << name << '\\n'; // Ada Lovelace
            return 0;
        }
     '''),
     explanation="Here is how to build and print a std::string in C++.")
_add("cpp_map", _CPP,
     ("c++ map", "std map", "cpp map example"),
     code=_code('''
        #include <iostream>
        #include <map>
        #include <string>

        int main() {
            std::map<std::string, int> ages = {{"Ada", 36}, {"Sam", 31}};
            std::cout << ages["Ada"] << '\\n'; // 36
            return 0;
        }
     '''),
     explanation="Here is how to store and look up key-value pairs with std::map.")
_add("cpp_inheritance", _CPP,
     ("c++ inheritance", "cpp class inherit", "c++ base class"),
     code=_code('''
        #include <iostream>
        #include <string>

        class Animal {
        public:
            explicit Animal(std::string name) : name_(std::move(name)) {}
            virtual void speak() const { std::cout << "sound\\n"; }
            std::string name() const { return name_; }
        private:
            std::string name_;
        };

        class Dog : public Animal {
        public:
            using Animal::Animal;
            void speak() const override { std::cout << "woof\\n"; }
        };

        int main() {
            Dog dog("Rex");
            dog.speak(); // woof
            return 0;
        }
     '''),
     explanation="Here is a C++ base class and a derived class that overrides a virtual method.")

# ---- HTML: forms ----------------------------------------------------------
_add("html_select", _HTML,
     ("html select dropdown", "html dropdown", "html select element"),
     code=_code('''
        <label for="pet">Choose a pet</label>
        <select id="pet" name="pet">
            <option value="cat">Cat</option>
            <option value="dog">Dog</option>
            <option value="bird">Bird</option>
        </select>
     '''),
     explanation="Here is an HTML dropdown built with select and option elements.")
_add("html_button", _HTML,
     ("html button", "button element", "html form button"),
     code=_code('''
        <button type="button" onclick="alert('clicked')">Click me</button>
     '''),
     explanation="Here is an HTML button that runs a small script when clicked.")

# ---- CSS: positioning and animation ---------------------------------------
_add("css_position", _CSS,
     ("css position absolute", "css position relative", "css absolute positioning"),
     code=_code('''
        .card {
            position: relative;
        }

        .badge {
            position: absolute;
            top: 0;
            right: 0;
            background: #c14d3a;
            color: #fff;
            font-size: 0.75rem;
            padding: 2px 6px;
            border-radius: 6px;
        }
     '''),
     explanation="Here is how to position a badge absolutely inside a relatively positioned card.")
_add("css_animation", _CSS,
     ("css animation", "css keyframes", "css animate"),
     code=_code('''
        @keyframes fadeIn {
            from { opacity: 0; }
            to   { opacity: 1; }
        }

        .box {
            animation: fadeIn 1s ease-in-out;
        }
     '''),
     explanation="Here is how to animate an element with CSS keyframes.")


# --------------------------------------------------------------------------
# matching
# --------------------------------------------------------------------------
# Words with no topical signal, dropped on both sides so "reverse the string"
# and "reverse a string" are treated as the same request.
_DROP = {"a", "an", "the", "of", "and"}

# Explicit inflection/spelling normalisation, applied to every token before
# matching. Deliberately a fixed map (never a blind stemmer) so "string" stays
# "string" instead of collapsing to "str".
_SYN = {
    "reverses": "reverse", "reversing": "reverse", "reversed": "reverse",
    "sorts": "sort", "sorting": "sort", "sorted": "sort",
    "lists": "list", "arrays": "array", "strings": "string", "files": "file",
    "numbers": "number", "primes": "prime", "duplicates": "duplicate",
    "values": "value", "keys": "key", "words": "word", "chars": "char",
    "variables": "variable", "environments": "environment",
    "characters": "character", "emails": "email", "phones": "phone",
    "loops": "loop", "classes": "class", "objects": "object",
    "arguments": "argument", "args": "argument", "paths": "path", "rows": "row",
    "columns": "column", "tables": "table", "databases": "database",
    "queries": "query", "errors": "error", "exceptions": "exception",
    "requests": "request", "responses": "response", "urls": "url",
    "dates": "date", "times": "time", "options": "option", "flags": "flag",
    "reads": "read", "writes": "write", "loads": "load", "saves": "save",
    "parses": "parse", "formats": "format", "checks": "check", "counts": "count",
    "sums": "sum", "averages": "average", "means": "mean", "medians": "median",
    "filters": "filter", "maps": "map", "joins": "join", "splits": "split",
    "merges": "merge", "swaps": "swap", "removes": "remove", "adds": "add",
    "inserts": "insert", "updates": "update", "deletes": "delete",
    "finds": "find", "searches": "search", "encodes": "encode",
    "decodes": "decode", "hashes": "hash", "generates": "generate",
    "creates": "create", "makes": "make", "builds": "build",
    "converts": "convert", "validates": "validate", "sends": "send",
    "fetches": "fetch", "downloads": "download", "uploads": "upload",
}


def _tokens(text):
    """Normalise text into comparable tokens (articles dropped, variants folded)."""
    out = []
    for tok in re.findall(r"[a-z0-9]+", str(text).lower()):
        tok = _SYN.get(tok, tok)
        if tok in _DROP:
            continue
        out.append(tok)
    return out


# Keyword phrases are fixed for the life of the process (they are wired into
# `_add` at import time), so their token forms cost one computation, not one
# per request. Keyed by the raw keyword string, so it cannot go stale.
_KEYWORD_TOKENS = {}


def _keywords_tokens(keywords):
    out = []
    for keyword in keywords:
        cached = _KEYWORD_TOKENS.get(keyword)
        if cached is None:
            cached = _tokens(keyword)
            _KEYWORD_TOKENS[keyword] = cached
        out.append(cached)
    return out


def _kw_match(kw_tokens, text_tokens, text_set):
    """Strength of a keyword phrase: 1.0 contiguous, 0.6 loose, 0.0 otherwise."""
    n = len(kw_tokens)
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0 if kw_tokens[0] in text_set else 0.0
    for i in range(len(text_tokens) - n + 1):
        if text_tokens[i:i + n] == kw_tokens:
            return 1.0
    if all(t in text_set for t in kw_tokens):
        return 0.6
    return 0.0


def _score(entry, text_tokens, text_set):
    """Score one snippet against the request.

    The *best* keyword match dominates the score, and further keyword hits only
    add a small, shrinking bonus. Summing every match instead would reward the
    snippet with the most paraphrases rather than the most specific one: "write
    a python script to read a csv file" hits four "write ... file" phrasings
    and would beat the far more specific "read csv".
    """
    best, hits = 0.0, 0
    for kt in _keywords_tokens(entry["keywords"]):
        if not kt:
            continue
        strength = _kw_match(kt, text_tokens, text_set)
        if strength <= 0:
            continue
        # Longer phrases and longer words are more specific, so they count more.
        weight = (1.0 + 0.35 * (len(kt) - 1) + 0.03 * sum(len(t) for t in kt)) * strength
        if weight > best:
            best = weight
        hits += 1
    if not hits:
        return 0.0
    # Each extra paraphrase adds a little confidence, but never enough to
    # out-rank a genuinely more specific single match.
    return best + 0.15 * (hits - 1)


# One confident keyword hit is enough to answer; below this we treat the request
# as one the curated library cannot serve and fall through (or show help).
_MIN_SCORE = 1.0


def _select(text, explicit=None):
    """Return the best-matching snippet entry for ``text``, or ``None``."""
    text_tokens = _tokens(text)
    text_set = set(text_tokens)
    if explicit is None:
        explicit = detect_language(text)
    hint = explicit or _infer_language(text)

    pool = [e for e in _SNIPPETS if e["language"] == explicit] if explicit else _SNIPPETS

    best, best_score = None, 0.0
    for entry in pool:
        score = _score(entry, text_tokens, text_set)
        if score <= 0:
            continue
        if entry["language"] == hint:            # named or inferred language wins ties
            score *= 1.25
        elif hint is None and entry["language"] == _PY:
            score *= 1.05                        # Python is the safe default
        if score > best_score:
            best, best_score = entry, score

    if best is None or best_score < _MIN_SCORE:
        return None
    return best


def generate(text):
    """Return the best matching snippet for ``text``, or ``None``.

    The result is a dict with ``language``, ``code`` and ``explanation``.
    """
    if not text or not isinstance(text, str):
        return None

    explicit = detect_language(text)          # computed once per request
    best = _select(text, explicit)
    if best is None:
        return None
    # We normally only answer clear code requests, but a bare yet explicit
    # language plus a strong snippet match ("python context manager", "css card
    # style") is unambiguous enough to serve.
    if not looks_like_code_request(text) and explicit is None:
        return None

    if best["build"] is not None:
        code, explanation = best["build"](text)
    else:
        code, explanation = best["code"], best["explanation"]

    return {
        "language": best["language"],
        "code": code,
        "explanation": explanation,
    }


def help_answer():
    """An honest reply for a clear code request the snippet library cannot serve.

    Far better than letting the few-million-parameter model invent broken code:
    it says so plainly and samples what the curated, offline library *can*
    generate, using each snippet's plain-language topic rather than its id.
    """
    by_lang = {}
    for entry in _SNIPPETS:
        by_lang.setdefault(entry["language"], []).append(entry)
    lines = [
        "I don't have a ready-made snippet for that one yet — rather than guess "
        "and hand you broken code, here is a sample of what my offline code "
        "library can generate correctly:"
    ]
    for lang in LANGUAGES:
        entries = by_lang.get(lang)
        if not entries:
            continue
        topics = [entry["keywords"][0] for entry in entries[:8]]
        extra = "" if len(entries) <= 8 else ", …and %d more" % (len(entries) - 8)
        lines.append("- **%s**: %s%s" % (lang, ", ".join(topics), extra))
    lines.append("Just describe what you want in plain words and I'll match it.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------
def format_answer(result):
    """Render a ``generate`` result as a short answer plus a fenced code block."""
    if not result:
        return ""
    language = result["language"]
    explanation = result["explanation"].strip()
    code = result["code"].rstrip("\n")
    return f"{explanation}\n\n```{language}\n{code}\n```"
