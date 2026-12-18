"""plugins/dice.py - roll dice, e.g. 'roll 2d6' or 'roll a d20'.

Fully offline. The rolls are real random draws - the bot does not fake them.
"""

import random
import re

NAME = "dice"
DESCRIPTION = "roll dice, e.g. 'roll 2d6' or 'roll a d20'"
TRIGGERS = ("roll", "dice")

_PATTERN = re.compile(r"(\d+)\s*d\s*(\d+)", re.IGNORECASE)
_SINGLE = re.compile(r"\broll\s+(?:a|an|one)?\s*d\s*(\d+)\b", re.IGNORECASE)
_MAX_DICE = 100
_MAX_SIDES = 1000


def match(text):
    return bool(_PATTERN.search(text)) or bool(_SINGLE.search(text))


def handle(text, brain, trace):
    single = _SINGLE.search(text)
    multi = _PATTERN.search(text)
    if multi and not single:
        n_dice = min(int(multi.group(1)), _MAX_DICE)
        sides = min(int(multi.group(2)), _MAX_SIDES)
    elif single:
        n_dice, sides = 1, min(int(single.group(1)), _MAX_SIDES)
    else:
        return None
    if n_dice < 1 or sides < 2:
        return None
    rolls = [random.randint(1, sides) for _ in range(n_dice)]
    trace.append("plugin:dice rolled %dd%d = %s" % (n_dice, sides, rolls))
    total = sum(rolls)
    if n_dice == 1:
        return "You rolled a d%d: %d." % (sides, total)
    return "You rolled %dd%d: %s = %d." % (
        n_dice, sides, " + ".join(str(r) for r in rolls), total)