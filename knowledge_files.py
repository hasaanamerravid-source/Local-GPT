"""
knowledge_files.py - where the knowledge base lives and how it is assembled.

The assistant answers from a set of JSON files that all share one schema:

    {"entries": [{"q": ["question", "another phrasing"], "a": "The answer."}]}

This module owns the *rules* for finding and combining those files, so the
chatbot (which answers from them) and the data pipeline (which trains on
them) can never disagree about what the knowledge base contains.

Rules:

  * `science.json` next to the main file is always loaded.
  * Any other `knowledge_<topic>.json` file next to the main file is loaded
    too, so the corpus can be split by subject and a contributor can add a
    topic without touching the rest.
  * `knowledge_extra.json` is NOT loaded. It is a staging file: `merge_knowledge.py`
    folds it into `knowledge.json`, which would otherwise load every entry
    twice.

Nothing here raises: a missing or malformed file costs a few entries, never a
crash.
"""

import json
import os

#: The staging file that `merge_knowledge.py` folds into the main knowledge
#: base. It is excluded from automatic loading to avoid duplicate entries.
STAGING_FILE = "knowledge_extra.json"

#: The science companion, always loaded when it sits next to the main file.
SCIENCE_FILE = "science.json"


def read_entries(path):
    """Read one knowledge file and return its valid entries ([] on failure).

    The file shape is checked, and so is every entry: a hand-edited fragment
    (a bare string, a missing answer, an empty question list) is dropped here
    instead of crashing the retriever that consumes the result.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, dict):
        return []
    entries = data.get("entries", [])
    if not isinstance(entries, list):
        return []
    valid = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        questions = entry.get("q")
        answer = entry.get("a")
        if not isinstance(answer, str) or not answer.strip():
            continue
        if not isinstance(questions, list) or not questions:
            continue
        if not all(isinstance(q, str) and q.strip() for q in questions):
            continue
        valid.append(entry)
    return valid


def _path_key(path):
    """A comparison key for a path, so 'science.json' and its absolute path match."""
    try:
        return os.path.normcase(os.path.realpath(os.path.abspath(path)))
    except OSError:                      # pragma: no cover - very unusual path
        return os.path.normcase(os.path.abspath(path))


def companion_files(base_dir, explicit=()):
    """Knowledge files that sit next to the main one and load automatically.

    `science.json` comes first, then any `knowledge_<topic>.json` file in
    alphabetical order. Files already listed in `explicit` are not repeated -
    compared by real path, so a relative name and its absolute form are the
    same file (comparing the raw strings loaded the main file twice and pulled
    in the whole knowledge base whenever a topic file was named explicitly).
    """
    base = base_dir or ""
    explicit_keys = {_path_key(p) for p in (explicit or ())}
    found, found_keys = [], set()
    science = os.path.join(base, SCIENCE_FILE)
    if os.path.exists(science) and _path_key(science) not in explicit_keys:
        found.append(science)
        found_keys.add(_path_key(science))
    try:
        names = sorted(os.listdir(base))
    except OSError:
        names = []
    for name in names:
        if not name.startswith("knowledge_") or not name.endswith(".json"):
            continue
        if name == STAGING_FILE:
            continue
        path = os.path.join(base, name)
        key = _path_key(path)
        if key not in explicit_keys and key not in found_keys:
            found.append(path)
            found_keys.add(key)
    return found


def load_entries(paths, base_dir=None):
    """Load and concatenate one or more knowledge files and their companions.

    `paths` may be a single path or a list. The companion files are added
    automatically (see `companion_files`), so the caller only has to name the
    main knowledge base.
    """
    if isinstance(paths, (list, tuple)):
        ordered = [p for p in paths if p]
    else:
        ordered = [paths] if paths else []

    base = base_dir
    if base is None:
        base = os.path.dirname(os.path.abspath(ordered[0])) if ordered else os.getcwd()

    for companion in companion_files(base, explicit=ordered):
        if companion not in ordered:
            ordered.append(companion)

    entries = []
    for path in ordered:
        entries.extend(read_entries(path))
    return entries
