"""
chat_format.py - the single chat template shared by data prep and inference.

The model only learns to *answer* if the text it trains on is laid out the same
way the chat sends it at run time. This module is that one layout, used by both
`prepare_data.py` (when building the training stream) and `chatbot.py` (when
asking the model for a reply).

The role markers are ordinary text. The byte-level BPE tokenizer already knows
how to encode them, so introducing the template does NOT change the vocabulary
and does not invalidate an existing checkpoint.

Layout:

    <|user|> hello
    <|assistant|> Hi! How can I help?
    <|user|> what is 2 + 2
    <|assistant|>

The prompt always ends with an open `<|assistant|>` marker; generation stops at
the end-of-document token or when the model starts a new `<|user|>` turn.
"""

import re

USER_TAG = "<|user|>"
ASSISTANT_TAG = "<|assistant|>"
SYSTEM_TAG = "<|system|>"

TURN_SEP = "\n"

# Strings that end a reply if the model emits them.
STOP_MARKERS = (USER_TAG, SYSTEM_TAG, ASSISTANT_TAG)

_ROLE_TAGS = {"user": USER_TAG, "assistant": ASSISTANT_TAG, "system": SYSTEM_TAG}


def format_turn(role, text):
    """One 'role text' line. Internal newlines are flattened so a turn is one line."""
    tag = _ROLE_TAGS.get(role, USER_TAG)
    clean = " ".join(str(text).split())
    return f"{tag} {clean}"


def format_dialogue(turns):
    """A whole dialogue from an iterable of (role, text) pairs."""
    return TURN_SEP.join(format_turn(role, text) for role, text in turns)


def format_prompt(history, message, system=None):
    """Build an inference prompt from past turns plus the new user message.

    `history` is a list of (role, text) pairs, oldest first.
    """
    lines = []
    if system:
        lines.append(format_turn("system", system))
    lines.extend(format_turn(role, text) for role, text in history)
    lines.append(format_turn("user", message))
    lines.append(ASSISTANT_TAG)
    return TURN_SEP.join(lines) + " "


def strip_reply(text):
    """Cut a generated reply at the first new role marker and tidy whitespace."""
    body = text
    for marker in STOP_MARKERS:
        if marker in body:
            body = body.split(marker)[0]
    return body.strip()


THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
# Small models sometimes close with `</think,` or `</think.` instead of a
# clean `</think>`. Treat any delimiter after `</think` as a closing tag so
# the reasoning steps still reach the trace instead of being discarded.
_THINK_CLOSE_RE = re.compile(r"</think(?:\s*>|[>,.;:!?\s]|$)", re.IGNORECASE)


def extract_thinking(text):
    """Split a `<think> steps </think> answer` reply into (steps, answer).

    Returns ``(None, cleaned_text)`` when the reply has no thinking block, so
    callers can render legacy/plain replies unchanged.
    """
    body = strip_reply(text)
    if THINK_OPEN not in body:
        return None, body
    head, _, tail = body.partition(THINK_OPEN)
    match = _THINK_CLOSE_RE.search(tail)
    if match is None:
        return None, body
    thought = " ".join(tail[:match.start()].split())
    answer = " ".join((head + tail[match.end():]).split())
    return (thought or None), answer


def strip_thinking(text):
    """Return ``(steps, answer)``, also hiding an unfinished ``<think>`` block.

    ``extract_thinking`` leaves a truncated ``<think> steps`` tail in the
    answer when generation stops mid-thought (or while the UI streams a reply
    character by character). Callers that render or score answers use this so
    raw reasoning markup never reaches the user or the sanity gates.
    """
    steps, answer = extract_thinking(text)
    if steps is not None or THINK_OPEN not in (text or ""):
        return steps, answer
    head = text.split(THINK_OPEN, 1)[0]
    return None, " ".join(head.split())
