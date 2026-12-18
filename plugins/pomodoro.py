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