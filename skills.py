"""skills.py - an offline, OpenCode-style skill library for the brain.

A skill is a plain Markdown file in the `skills/` folder. The first few lines
are a tiny frontmatter block that names the skill and lists the trigger
patterns that should call it:

    ---
    id: recipe
    name: recipe
    description: step-by-step cooking guidance (generic technique, safe offline)
    triggers:
      - recipe
      - how do i (cook|make|bake)
    ---

    I walk you through cooking step by step. ... (the skill's body)

The body is the honest, offline answer the bot gives when the skill matches -
the brain never lets the small model hallucinate the content of a skill.

Everything here is standard library. A missing or unreadable skills folder is
not an error: the engine simply has nothing loaded and never crashes.
"""

import os
import re


def _parse_frontmatter(raw):
    """Return (meta dict, body) for a skill file.

    Frontmatter is the optional `---`-delimited block at the very top. Only
    three shapes are understood: `key: value`, list items `- value` (collected
    under the last `key:` seen, i.e. `triggers`), and `description:` (single
    line). Anything else is ignored rather than guessed at.
    """
    if not raw.startswith("---\n"):
        return {}, raw
    end = raw.find("\n---", 4)
    if end == -1:
        return {}, raw
    head, body = raw[4:end], raw[end + 4:].lstrip("\n")
    meta = {}
    current = None
    for line in head.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("- "):
            key = current or "triggers"
            if key not in meta:
                meta[key] = []
            elif not isinstance(meta[key], list):
                meta[key] = [str(meta[key])] if str(meta[key]).strip() else []
            meta[key].append(line[2:].strip())
            continue
        if ":" in line:
            key, _, value = line.partition(":")
            key = key.strip()
            meta[key] = value.strip()
            current = key
    meta.setdefault("triggers", [])
    return meta, body


class SkillsEngine:
    """Load every `skills/*.md` file once and match requests against them."""

    def __init__(self, directory):
        self.directory = directory
        self.skills = []
        self._load()

    def _load(self):
        if not os.path.isdir(self.directory):
            return
        for name in sorted(os.listdir(self.directory)):
            if not name.endswith(".md"):
                continue
            # Skip documentation and private files so a README dropped in the
            # folder does not become a phantom, unmatchable "skill".
            if name.startswith("_") or name.lower() == "readme.md":
                continue
            path = os.path.join(self.directory, name)
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    raw = handle.read().replace("\r\n", "\n")
                meta, body = _parse_frontmatter(raw)
            except (OSError, UnicodeDecodeError):
                continue
            if not body.strip():
                continue
            raw_triggers = meta.get("triggers", [])
            if isinstance(raw_triggers, str):
                raw_triggers = [raw_triggers] if raw_triggers.strip() else []
            triggers = [t for t in raw_triggers if t.strip()]
            if not triggers:
                # A skill with no trigger can never be invoked, so loading it
                # would only clutter the capabilities list.
                continue
            skill_id = meta.get("id") or name[:-3]
            self.skills.append({
                "id": skill_id,
                "name": meta.get("name") or skill_id,
                "description": meta.get("description", ""),
                "triggers": triggers,
                "body": body.strip(),
            })

    def match(self, text):
        """Return the best matching skill dict, or None.

        Triggers are regular expressions searched against the lowercased text.
        The winning skill is the one whose trigger matches earliest in the
        sentence; among ties, the longest (most specific) trigger wins - the
        same "longest match" preference the knowledge graph uses.
        """
        low = text.lower()
        best, best_key = None, None
        for skill in self.skills:
            for trigger in skill["triggers"]:
                try:
                    match = re.search(trigger, low)
                except re.error:
                    continue
                if not match:
                    continue
                key = (match.start(), -len(trigger))
                if best_key is None or key < best_key:
                    best, best_key = skill, key
        return best

    def render(self, skill, text):
        """Turn a matched skill into the assistant's reply."""
        header = f'I have a "{skill["id"]}" skill for that. Here is the guide:'
        return header + "\n\n" + skill["body"]