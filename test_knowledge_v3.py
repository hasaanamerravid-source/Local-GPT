"""
Offline tests for the expanded general-knowledge files (knowledge_games.json,
knowledge_tech.json) and the from-scratch tools.

The chatbot is built on the real knowledge base (companion files load
automatically) with no model and no web, so these checks exercise the
retrieval layer only.

Run with:  python test_knowledge_v3.py
"""

import os
import sys
import tempfile

sys.path.insert(0, r"I:\testing\local-gpt")

import chatbot

PASS = 0
FAIL = 0


def check(label, got, expected):
    global PASS, FAIL
    if got == expected:
        PASS += 1
        print(f"  ok   {label}")
    else:
        FAIL += 1
        print(f"  FAIL {label}\n         got:      {got!r}\n         expected: {expected!r}")


def check_true(label, got):
    check(label, bool(got), True)


MEM = os.path.join(tempfile.gettempdir(), "lg_kb_v3_mem.json")
if os.path.exists(MEM):
    os.remove(MEM)

ROOT = r"I:\testing\local-gpt"
bot = chatbot.Chatbot(
    os.path.join(ROOT, "knowledge.json"),
    use_gpt=False,
    use_brain=False,
    allow_web=False,
    memory_path=MEM,
)

CASES = [
    ("what is a game engine?", "game engine is a software framework"),
    ("what is godot?", "free and open-source game engine"),
    ("what is unity?", "cross-platform game engine"),
    ("what is unreal engine?", "created by Epic Games"),
    ("tell me about minecraft", "sandbox video game"),
    ("who is the ceo of nvidia", "Jensen Huang"),
    ("what is a neural network?", "neural network"),
    ("how many planets are in the solar system?", "eight planets"),
    ("what is a password manager?", "password manager stores"),
]


def test():
    print("expanded knowledge entries")
    for question, expected in CASES:
        reply, source, trace = bot._answer_core(question, "t", False)
        check(f"'{question}' answers", bool(reply), True)
        check(f"'{question}' mentions '{expected}'",
              (expected in (reply or "")), True)
        check(f"'{question}' uses the knowledge base",
              (source or "").find("retrieval") >= 0, True)


if __name__ == "__main__":
    test()
    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)
