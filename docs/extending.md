# Extending local-gpt

There are five ways to add to the assistant. Three need no change to a core
file at all: a skill, a plugin, and a knowledge entry. Two need a small edit
to a core file: a curated code snippet and a brain tool.

| What | Where | Needs a core edit |
|------|-------|-------------------|
| A skill | `skills/<name>.md` | No |
| A plugin | `plugins/<name>.py` | No |
| A knowledge entry | `knowledge.json` or `knowledge_<topic>.json` | No |
| A code snippet | `codegen.py` | Yes, one `_add(...)` call |
| A brain tool | `brain_tools_extra.py` | Yes, one class and one registry line |

[`EXTENDING.md`](../EXTENDING.md) at the root is the two-minute guide to the
first two. This page is the full reference.

---

## Writing a skill

A skill is a markdown file in `skills/`. It is a fixed, honest how-to answer
the assistant gives when a message matches. The body is returned **verbatim**:
the small model is never allowed to improvise a skill's content, so a skill is
always accurate and always available offline.

### The file

```
skills/
  recipe.md
  calm.md
  sleep.md
```

### The frontmatter

```markdown
---
id: tea
name: tea
description: how to brew a proper cup of tea
triggers:
  - how do i (make|brew) tea
  - brew tea
---

1. Boil fresh water.
2. Warm the pot, then add one teaspoon of leaves per cup.
3. Steep 3 minutes for black tea, 2 for green. Remove the leaves and serve.
```

| Key | Meaning |
|-----|---------|
| `id` | How the skill is identified. Defaults to the filename without `.md` |
| `name` | The display name. Defaults to `id` |
| `description` | One line, shown in the capabilities list and in Settings → Skills |
| `triggers` | Regular expressions searched against the lowercased message |

`skills.py` parses exactly three shapes in the frontmatter: `key: value`, list
items `- value` (collected under the last `key:` seen, which is how `triggers`
is written), and a single-line `description`. Anything else is ignored rather
than guessed at.

### The rules the engine follows

* Triggers are regular expressions, searched against the **lowercased**
  message.
* When several skills match, the one whose trigger matches **earliest** in
  the message wins. Ties go to the more specific, longer trigger.
* A regular expression that does not compile is ignored, so one broken
  trigger cannot break the skill.
* A skill with **no** triggers is inert and is skipped, as are `README.md`,
  files whose name starts with `_`, and files with an empty body. A skill that
  can never be invoked would only clutter the capabilities list.
* A file that is not valid UTF-8 is skipped.

### The reply

The body is served exactly as written, prefixed with:

```
I have a "tea" skill for that. Here is the guide:
```

Write the body as a complete answer, not as a prompt for a model.

### Check your work

```powershell
python chatbot.py --show-source --message "how do i brew tea"
python test_skills.py
```

The source tag will read `brain/skill`.

---

## Writing a plugin

A plugin is a Python file in `plugins/`. It is a real tool: it computes
something, and it runs inside the assistant, so it can use the brain it is
handed.

```
plugins/
  dice.py
  pomodoro.py
```

Two styles are understood. Pick one per file.

### Style 1: a `PLUGIN` dict

```python
import re

PLUGIN = {
    "name": "dice",
    "description": "roll dice, e.g. 'roll 2d6'",
    "triggers": ("roll", "dice"),          # simple substring checks
    "match": lambda text: bool(re.search(r"\d+d\d+", text)),   # optional, lowercased text
    "handle": handle,
}


def handle(text, brain, trace):
    ...            # return a string to answer, or None to decline
```

### Style 2: module-level attributes

```python
NAME = "dice"
DESCRIPTION = "roll dice, e.g. 'roll 2d6'"
TRIGGERS = ("roll", "dice")


def match(text):            # optional
    return "roll" in text


def handle(text, brain, trace):   # required
    return "..." or None
```

### The contract

* `match(text)` receives the **lowercased** message; return truthy to claim
  it. If you omit `match`, the `triggers` substrings are used. A `match`
  function that raises is swallowed and the plugin falls back to its
  triggers.
* `handle(text, brain, trace)` receives the raw message, the `Brain` (so you
  can use `brain.memory`, `brain.calculator`, `brain.kg`, and so on) and a
  trace list you may append a step to. Return a string to answer, or `None`
  to fall through to the next tool.
* `name` defaults to the filename without `.py` if you do not give one.
* A file with no callable `handle` is not a plugin, and is skipped.
* `__init__.py` is skipped.

Declining is normal and is the polite thing to do when you are not sure. A
plugin that returns `None` when it is not sure is better than one that
guesses: the next layer will try.

### The brain you are handed

| Attribute | What it is |
|-----------|------------|
| `brain.memory` | Long-term memory: `.remember(text)`, `.recall(query)`, `.fact(kind)` |
| `brain.calculator` | The arithmetic engine: `.try_solve(text)` |
| `brain.grammar` | The grammar engine: `.correct(sentence)`, `.detect_tense(sentence)` |
| `brain.kg` | The knowledge graph: `.path(start, target)`, `.is_a(subject, category)`, `.describe(entity)` |
| `brain.clock` | Date and time: `.handle(text)` |
| `brain.units` | Unit conversion: `.handle(text)` |
| `brain.numbers` | Number theory: `.handle(text)` |
| `brain.lists` | List statistics: `.handle(text)` |
| `brain.text` | Text operations: `.handle(text)` |

### The trace

`trace` is a plain list of strings. Appending to it is how a plugin explains
what it did, and the browser's reasoning timeline renders it:

```python
trace.append("plugin:pomodoro planned %d minute(s)" % total)
```

### A worked example

`plugins/pomodoro.py`:

```python
"""plugins/pomodoro.py - plan a focused work session, e.g. 'pomodoro for 90 minutes'.

A deterministic schedule (25 minutes work / 5 minutes break, capped at 10
hours) built entirely offline. 'pomodoro' with no duration plans 25 minutes.
"""

import re

NAME = "pomodoro"
DESCRIPTION = "plan a focused work session, e.g. 'pomodoro for 90 minutes'"
TRIGGERS = ("pomodoro", "focus session", "deep work session")

_HOURS = re.compile(r"(\d{1,4})\s*(?:hours?|h)\b")
_MINUTES = re.compile(r"(\d{1,4})\s*(?:minutes?|min)\b")


def match(text):
    return "pomodoro" in text or "focus session" in text


def handle(text, brain, trace):
    low = text.lower()
    hours = _HOURS.search(low)
    minutes = _MINUTES.search(low)
    if hours:
        total = int(hours.group(1)) * 60
    elif minutes:
        total = int(minutes.group(1))
    else:
        total = 25                       # bare 'pomodoro' => one 25 min block
    total = max(10, min(total, 600))

    blocks, left = [], total
    while left > 0:
        work = min(25, left)
        blocks.append(work)
        left -= work
        if left > 0:
            brk = min(5, left)
            blocks.append(brk)
            left -= brk

    chunks = ["%d min %s" % (n, "work" if i % 2 == 0 else "break")
              for i, n in enumerate(blocks)]
    trace.append("plugin:pomodoro planned %d minute(s)" % total)
    return "Pomodoro plan for %d minutes: %s." % (total, ", ".join(chunks))
```

### Check your work

```powershell
python chatbot.py --show-source --message "roll 2d6"
python test_skills.py
```

The source tag will read `brain/plugin:<name>`.

---

## Adding a knowledge entry

The knowledge base is a set of JSON files that all use one schema:

```json
{
  "entries": [
    { "q": ["what is the capital of australia"], "a": "Canberra." }
  ]
}
```

`q` is a list of question phrasings that all map to the same answer. `a` is
the answer.

### Where to put it

`knowledge_files.py` owns the rules for finding and combining the files, and
both the chatbot and the data pipeline use it, so they can never disagree:

* `knowledge.json` — the main file. Everyday conversation, grammar, small
  talk.
* `science.json` — loaded automatically when it sits next to the main file.
* Any other `knowledge_<topic>.json` — loaded automatically too, so the
  corpus can be split by subject and you can add one without touching the
  rest.
* `knowledge_extra.json` — **not** loaded. It is a staging file:
  `merge_knowledge.py` folds it into `knowledge.json`, and loading both would
  answer every entry twice.

So there are two ways to add material.

**Into an existing file.** Edit `knowledge.json` (or `science.json`, or a
topic file) and add an entry with the schema above. This is the normal case.

**Into the staging file.** Edit `knowledge_extra.json` and run:

```powershell
python merge_knowledge.py
```

It appends any new entries into `knowledge.json` and skips ones already
present, so it is safe to run repeatedly. It also rewrites one stale answer
about memory.

**As a new topic file.** Create `knowledge_<topic>.json` next to
`knowledge.json` with the same schema. It is picked up automatically on the
next start; no code change and no merge step.

### Writing a good entry

* **Give it several phrasings.** The retriever builds one document per
  phrasing, so "what is the capital of australia" and "australia's capital
  city" are two separate ways in. Write the ways a person would actually
  type.
* **Keep the answer to one or two sentences.** It is quoted as-is.
* **Check that it is actually retrievable.** A pair that only matches with
  the exact wording is not finished:

  ```powershell
  python debug_retrieval.py "what is the capital of australia"
  ```

  The output shows the top word-level and phrase-level candidates with their
  scores, so you can see why something matched, or did not, before you
  change the file.

---

## Adding a curated code snippet

The library lives in `codegen.py`. It is the only place in the project that
emits code, so a snippet has to be **correct**: it is checked by hand and
then by the test sweep.

### 1. Find the section for the language

The file is organised as language blocks, each with a language constant:

```python
_PY = "python"
_TS = "typescript"
_JS = "javascript"
_HTML = "html"
_CSS = "css"
_BASH = "bash"
_SQL = "sql"
_JAVA = "java"
_CPP = "cpp"
```

### 2. Add an entry with `_add()`

```python
_add("reverse_string", _PY,
     ("reverse a string", "reverse string", "reverse the string", "string reverse"),
     code=_code('''
        def reverse(s):
            return s[::-1]

        print(reverse("hello"))  # "olleh"
     '''),
     explanation="Here is a Python function that reverses a string using slice notation.")
```

The signature is:

```python
_add(name, language, keywords, code=None, explanation=None, build=None)
```

* `name` is an identifier for the snippet. It must be unique: the test sweep
  checks for duplicates.
* `keywords` is the list of plain-language phrasings a person might type.
  The matcher folds plurals, articles and inflections, so "reverse a string"
  already matches "reverse the string" and "reverses a string". Write the
  phrasings a human would use, not the implementation's vocabulary.
* `code` is a triple-quoted string wrapped in `_code(...)`, which de-indents
  it and trims the blank edges.
* `explanation` is one sentence saying what the code does. It is shown above
  the code block.

### 3. Use `build=` when the code has to be generated

A snippet that depends on a number the user chose needs a builder rather
than a fixed body:

```python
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


_add("factorial", _PY, ("factorial",), build=_build_factorial)
```

`build(text)` receives the raw message and returns `(code, explanation)`.
`_first_int(text, default, low, high)` pulls a number out of the message and
clamps it to a sane range.

### 4. Add the language, if it is new

Add the constant to the language constants and to `LANGUAGES`:

```python
LANGUAGES = ("python", "typescript", "javascript", "html", "css", "bash", "sql", "java", "cpp")
```

A new language also needs a pattern in `_LANG_PATTERNS` so it can be
detected in a message.

### 5. Add a test

```python
def test_generate_variety():
    print("generate: the curated library")
    result = generate("write a python function to reverse a string")
    check("reverse a string matches the python snippet",
          result["language"], "python")
    check_true("the snippet carries code", "reverse" in result["code"])
```

The sweep at the end of `test_codegen.py` already checks that every snippet
is well-formed, that the names are unique and that every language is
covered.

### 6. Run the file

```powershell
python test_codegen.py
```

It prints the snippet count at the end.

### Rules for a snippet

* It must run. Run it before you commit it.
* It must be correct for the general case, not just for the example.
* No network calls, no filesystem access, no third-party imports.
* It must not shadow an existing snippet. The matcher rewards the most
  specific match, so a near-duplicate makes both worse.

---

## Adding a brain tool

A brain tool is a deterministic function that recognises a class of message
and answers it. The contract is one method:

```python
handle(self, text) -> str | None
```

It returns a plain-text answer when it recognises the message, and `None`
when the message is not for it. Returning `None` is how the brain falls
through to the next tool.

### Where the tools live

The extra tools live in `brain_tools_extra.py`. The built-in ones (memory,
calculator, grammar, knowledge graph, dates, units, numbers, lists, text) are
in `brain.py` itself.

### 1. Write the class

```python
class WordCountTool:
    """Count the words in a quoted phrase.

    Recognises 'how many words are in "hello there world"'. Returns the count,
    or None when the message is not a word-count question.
    """

    COUNT_RE = re.compile(r"how many words\b", re.I)
    QUOTED_RE = re.compile(r"[\"“']([^\"”']+)[\"”']")

    def handle(self, text):
        """Answer a word-count question about a quoted phrase.

        Returns one plain line such as 'That phrase has 3 words.', or None
        when the message is not a word-count question.
        """
        try:
            low = text.lower().strip()
            if not low:
                return None
            if not self.COUNT_RE.search(low):
                return None
            match = self.QUOTED_RE.search(text)
            if not match:
                return None
            count = len(match.group(1).split())
            return f"That phrase has {count} word{'s' if count != 1 else ''}."
        except Exception:
            return None
```

Three rules the existing tools all follow:

* **Never raise.** The whole body is inside a `try`, and the `except` returns
  `None`. A malformed message may only cost an answer.
* **Return `None` for anything you do not handle.** A tool that claims a
  message it cannot answer produces a wrong answer.
* **Check the whole message, not just a keyword.** The built-in tools hand
  work back and forth: `StatisticsTool` declines when the message mentions
  words or characters (that is `TextStatsTool`'s job) and declines when the
  message is a date (that is `DateMathTool`'s job).

### 2. Register it

Add the class to the list at the bottom of `brain_tools_extra.py`:

```python
EXTRA_TOOLS = [
    SequenceTool,
    DateMathTool,
    NumberBaseTool,
    TextStatsTool,
    StringCraftTool,
    StatisticsTool,
    RatioTool,
    WordCountTool,
]
```

The order is the order the brain should try them in.

### 3. Give it an intent

The brain maps each tool class to an intent name in `brain.py`:

```python
EXTRA_TOOL_INTENTS = {
    "SequenceTool": "series",
    "DateMathTool": "dates",
    "NumberBaseTool": "base",
    "TextStatsTool": "textstats",
    "StringCraftTool": "strings",
    "StatisticsTool": "stats",
    "RatioTool": "ratio",
    "WordCountTool": "wordcount",
}
```

Without an entry here the tool is skipped, because the brain cannot name it.

### 4. Add the intent to the priority set

`Chatbot.BRAIN_PRIORITY` in `chatbot.py` decides whether the brain's answer
is accepted immediately or held back as a candidate:

```python
BRAIN_PRIORITY = {
    "remember", "recall", "grammar_correct", "grammar_tense",
    "calculate", "graph_path", "acknowledge", "capabilities",
    "datetime", "convert", "number", "list", "text", "graph_isa",
    "skill",
    # the extra deterministic tools
    "stats", "dates", "base", "textstats", "strings", "series", "ratio",
    "wordcount",
}
```

A tool whose intent is in this set answers straight away. An intent that is
not in it is treated as a candidate, and a later layer may answer instead —
which is what `graph_define` does.

### 5. Add a test

`test_brain_tools.py` covers the extra tools. Add a check for the new one:

```python
check("a word count is answered", WordCountTool().handle(
    'how many words are in "hello there world"'), "That phrase has 3 words.")
check_false("an unrelated message is declined",
            WordCountTool().handle("what is the capital of france"))
```

```powershell
python test_brain_tools.py
```

---

## Routing precedence, in one place

```
built-in brain tools  ->  extra brain tools  ->  plugins  ->  skills
                       ->  retrieval  ->  model  ->  web
```

The order is enforced in two places. In `brain.py`, `_candidate_intents()`
adds every built-in tool first, then the extra tools, then the plugins, then
the skills. In `chatbot.py`, the brain's answer is only accepted immediately
if the intent is in `BRAIN_PRIORITY` or is named `plugin:<name>`.

The consequence: **a plugin or skill can never shadow arithmetic, grammar,
memory, the knowledge graph or the extra tools.** They only get a chance once
the core tools have nothing to say.

---

## Crash safety

Everything above is designed so that a bad extension costs an answer, never a
crash.

| Failure | What happens |
|---------|--------------|
| The `skills/` folder is missing | The engine has nothing loaded |
| A skill file is unreadable or not UTF-8 | It is skipped |
| A skill has no frontmatter | Loaded with empty metadata, then skipped for having no triggers |
| A skill has an empty body | It is skipped |
| A trigger is not a valid regular expression | It is ignored |
| The `plugins/` folder is missing | The manager has nothing loaded |
| A plugin raises on import | It is skipped |
| A plugin has no callable `handle` | It is not a plugin, and is skipped |
| A plugin's `match` raises | It falls back to the plugin's triggers |
| A plugin's `handle` raises | It is treated as declining, and the failure is recorded in the trace |
| A brain tool raises | It is caught by the tool's own `try`, and the brain falls through |

Neither extension can take the brain down.
