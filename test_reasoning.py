"""
Regression tests for the reasoning orchestrator (Lever 1).

Covers: compound-question decomposition, reply merging, the light verifier,
majority-vote selection, and the end-to-end Chatbot integration.

Nothing here needs the trained model, so it runs instantly.

Run with:  python test_reasoning.py
"""

import os

from chatbot import (
    choose_consensus,
    consensus_key,
    critique,
    decompose,
    is_closed_form,
    merge_replies,
)

HERE = os.path.dirname(os.path.abspath(__file__))
MEM = os.path.join(HERE, "brain_memory_retest.json")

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


def test_decompose():
    print("decomposition")
    check("single question untouched",
          decompose("what is the capital of France"),
          ["what is the capital of France"])
    check("two questions split on 'and'",
          decompose("what is 2 + 2 and what is 3 + 3"),
          ["what is 2 + 2", "what is 3 + 3"])
    check("question marks split",
          decompose("what is 2 + 2? what is 3 + 3?"),
          ["what is 2 + 2", "what is 3 + 3"])
    # A bare "and" inside one sentence must not split it.
    check("and inside a question is not a split",
          decompose("what is the capital of Trinidad and Tobago"),
          ["what is the capital of Trinidad and Tobago"])
    check("no more than four parts", decompose(
        "what is 1? what is 2? what is 3? what is 4? what is 5?"),
        ["what is 1? what is 2? what is 3? what is 4? what is 5?"])
    check("too short to split", decompose("hi and hi"), ["hi and hi"])


def test_merge():
    print("reply merging")
    check("two answers joined", merge_replies(["a", "b"], ["One.", "Two."]), "One. Two.")
    check("missing period added", merge_replies(["a", "b"], ["One", "Two"]), "One. Two.")
    check("three answers numbered",
          merge_replies(["a", "b", "c"], ["One.", "Two.", "Three."]),
          "1. One.\n2. Two.\n3. Three.")
    check("empty replies dropped", merge_replies(["a", "b"], ["One.", ""]), "One.")


def test_verifier():
    print("verifier")
    check("clean reply has no issues", critique("what is 2 + 2", "2 + 2 is 4."), [])
    check_true("wrong arithmetic is flagged",
               any("arithmetic" in issue
                   for issue in critique("what is 2 + 2", "2 + 2 = 5")))
    check("correct arithmetic passes arithmetic check",
          [i for i in critique("what is 6 x 7", "6 * 7 = 42") if "arithmetic" in i], [])
    check_true("looping reply is flagged",
               critique("x", "the cat sat the cat sat the cat sat") != [])


def test_consensus():
    print("self-consistency")
    check("numeric key ignores decoration", consensus_key("= 8"), consensus_key("8"))
    check("majority answer wins",
          choose_consensus(
              ["The answer is 4.", "The answer is 4.", "The answer is 5."],
              "what is 2 + 2"),
          "The answer is 4.")
    check_true("numeric question is closed form", is_closed_form("what is 2 + 2"))
    check_true("short fact question is closed form",
               is_closed_form("what is the capital of France"))
    check("long story request is open", is_closed_form(
        "write me a long story about a brave knight and his horse"), False)


def test_chatbot():
    print("chatbot integration")
    from chatbot import Chatbot

    if os.path.exists(MEM):
        os.remove(MEM)
    bot = Chatbot(os.path.join(HERE, "knowledge.json"), use_gpt=False, memory_path=MEM)

    reply, source = bot.respond("what is 2 + 2 and what is 3 + 3")
    check("compound question is decomposed", source, "decomposed")
    check_true("both parts answered", "4" in reply and "6" in reply)
    check_true("trace records the decomposition",
               any("decomposed" in step for step in bot.last_trace))

    # A single question must keep its original, specific source tag.
    check("single question is unchanged", bot.respond("what is 2 + 2")[1], "brain/calculate")

    if os.path.exists(MEM):
        os.remove(MEM)


if __name__ == "__main__":
    test_decompose()
    test_merge()
    test_consensus()
    test_chatbot()
    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)
