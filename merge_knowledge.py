"""Merge knowledge_extra.json into knowledge.json.

Keeps the base file as the single source of truth the chatbot reads, while the
extra material lives in its own editable fragment. Safe to run any number of
times: entries whose questions already exist are skipped.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "knowledge.json")
EXTRA = os.path.join(HERE, "knowledge_extra.json")


def main():
    if not os.path.exists(BASE) or not os.path.exists(EXTRA):
        print(f"need both {BASE} and {EXTRA}; one is missing")
        return
    with open(BASE, encoding="utf-8") as handle:
        base = json.load(handle)
    with open(EXTRA, encoding="utf-8") as handle:
        extra = json.load(handle)
    entries = base.get("entries", [])
    extra_entries = extra.get("entries", [])

    seen = {q.strip().lower() for e in entries if isinstance(e, dict)
            for q in e.get("q", [])}
    added = 0
    for e in extra_entries:
        if not isinstance(e, dict):
            continue
        keys = [q.strip().lower() for q in e.get("q", [])]
        if not keys or any(k in seen for k in keys):
            continue
        entries.append(e)
        seen.update(keys)
        added += 1

    # The base file once claimed there was no memory; the brain now keeps one.
    for e in entries:
        if isinstance(e, dict) and "I do not keep memory between messages" in e.get("a", ""):
            e["a"] = ("I do keep a small long-term memory now. Tell me something like "
                      "'my name is Sam' or 'remember that I like tea' and I will store it "
                      "and recall it in later sessions.")

    base["entries"] = entries
    with open(BASE, "w", encoding="utf-8") as handle:
        json.dump(base, handle, ensure_ascii=False, indent=1)
    print(f"added {added} entries; total is now {len(entries)}")


if __name__ == "__main__":
    main()
