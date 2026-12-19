# Extending the assistant

The bot's reasoning brain (`brain.py`) can be extended without touching any
core code. Two folders do it:

- `skills/` — **markdown skills**: canned, honest how-to answers the bot gives
  when a message matches. The brain never lets the small model improvise a
  skill's content; it hands back exactly what the skill files say.
- `plugins/` — **python plugins**: real tools (code that computes or looks
  something up) the brain can call.

Both load at startup. A missing folder, a broken plugin, or a malformed skill is
ignored rather than fatal, and everything stays offline.

---

## Adding a skill

Create `skills/<name>.md` with a small frontmatter block and a body:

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

- `id` / `name` — how the skill is listed in "what can you do".
- `description` — one line, shown in the capabilities list.
- `triggers` — regular expressions searched against the lowercased message. If
  any matches, the skill answers. A skill with **no** triggers is inert and is
  skipped (as are `README.md` and files starting with `_`).
- the body — the reply, verbatim.

When several skills match, the one whose trigger matches **earliest** wins;
ties go to the more specific (longer) trigger.

## Adding a plugin

Create `plugins/<name>.py`. Two styles work; pick one.

**Style 1 — a `PLUGIN` dict:**

```python
import re

PLUGIN = {
    "name": "dice",
    "description": "roll dice, e.g. 'roll 2d6'",
    "triggers": ("roll", "dice"),          # whole-word checks
    "match": lambda text: bool(re.search(r"\d+d\d+", text)),   # optional, lowercased text
    "handle": handle,
}


def handle(text, brain, trace):
    ...            # return a string to answer, or None to decline
```

**Style 2 — module-level attributes:**

```python
NAME = "dice"
DESCRIPTION = "roll dice, e.g. 'roll 2d6'"
TRIGGERS = ("roll", "dice")


def match(text):            # optional
    return "roll" in text


def handle(text, brain, trace):   # required
    return "..." or None
```

- `match(text)` receives the **lowercased** message; return truthy to claim it.
  If you omit `match`, a trigger is used when it appears as a whole word.
- `handle(text, brain, trace)` receives the raw message, the `Brain` (so you can
  use `brain.calculator`, `brain.memory`, and so on) and a `trace` list you may
  append a step to. Return a string to answer, or `None` to fall through to the
  next tool. Raising is safe — the plugin is treated as declining.

> **Trust:** a plugin is ordinary Python executed inside the assistant's own
> process (it can import anything, read files and use the network). Only load
> plugins you wrote or have read. The loader catches crashes, but it is not a
> sandbox.

Order of priority: the built-in brain tools run first, then plugins, then
skills. That means a plugin or skill can never shadow arithmetic, grammar,
memory or the knowledge graph — they only get a chance once the core tools have
nothing to say.

Check your work with:

    python test_skills.py
