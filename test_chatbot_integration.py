"""
Integration tests: the extra brain tools wired into the chatbot, and the
knowledge-base loading rules that pull in the topic files.

Run with:  python test_chatbot_integration.py
"""

import chatbot
import brain
import knowledge_files
from chatbot import Chatbot

HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))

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


def check_false(label, got):
    check(label, bool(got), False)


# ---------------------------------------------------------------------------
# extra tools wired into the chatbot
# ---------------------------------------------------------------------------


def test_extra_tool_source_tags():
    print("extra tools reachable through the chatbot")
    bot = Chatbot(chatbot.HERE + "/knowledge.json", use_gpt=False, allow_web=False)
    cases = [
        ("days between 2024-01-01 and 2024-03-01", "brain/datetime", "60"),
        ("255 in binary", "brain/base", "11111111"),
        ("14 in roman numerals", "brain/base", "XIV"),
        ("slugify hello world", "brain/strings", "hello-world"),
        ("camelCase this string", "brain/strings", "thisString"),
        ("sum of the first 10 natural numbers", "brain/series", "55"),
        ("simplify 12:18", "brain/ratio", "2:3"),
        ("percentage change from 80 to 100", "brain/ratio", "+25%"),
    ]
    for question, expected_source, expected_needle in cases:
        reply, source, _trace = bot._answer_core(question, "integration", False)
        check("source for %r" % question, source.split(" (")[0], expected_source)
        low = (reply or "").lower()
        needle = str(expected_needle).lower()
        check("answer contains %r for %r" % (expected_needle, question),
              needle in low, True)


def test_extra_tools_in_brain_priority():
    print("extra tools in BRAIN_PRIORITY")
    for intent in ("stats", "dates", "base", "textstats", "strings", "series", "ratio"):
        check_true("%r is a brain priority" % intent,
                   intent in Chatbot.BRAIN_PRIORITY)


# ---------------------------------------------------------------------------
# knowledge loading rules
# ---------------------------------------------------------------------------


def test_knowledge_auto_loading():
    print("knowledge auto-loading")
    base = HERE
    companions = [__import__("os").path.basename(p)
                  for p in knowledge_files.companion_files(base)]
    check_true("science.json is loaded", "science.json" in companions)
    check_true("knowledge_general.json is loaded", "knowledge_general.json" in companions)
    check_true("knowledge_countries.json is loaded", "knowledge_countries.json" in companions)
    check_true("knowledge_topics.json is loaded", "knowledge_topics.json" in companions)
    check_false("staging file is not loaded",
                "knowledge_extra.json" in companions)

    entries = chatbot.load_knowledge(chatbot.HERE + "/knowledge.json")
    # A floor, not an exact count: the corpus grows and is deduplicated over
    # time, and this check only means "the whole base really loaded".
    check_true("corpus is large", len(entries) > 1200)
    check("every entry has questions and an answer",
          all(e.get("q") and e.get("a") for e in entries), True)


def test_country_facts_answered():
    print("country facts answered")
    bot = Chatbot(chatbot.HERE + "/knowledge.json", use_gpt=False, allow_web=False)
    cases = [
        ("what is the capital of nigeria", "abuja"),
        ("what currency does india use", "rupee"),
        ("what language is spoken in japan", "japanese"),
        ("what is the capital of canada", "ottawa"),
        ("what is the capital of south africa", "pretoria"),
    ]
    for question, expected in cases:
        reply, source, _trace = bot._answer_core(question, "integration", False)
        check("country fact for %r" % question,
              expected.lower() in (reply or "").lower(), True)


def test_extra_tools_registered():
    print("extra tools are registered on the brain")
    instance = brain.Brain()
    names = [tool.__class__.__name__ for _, tool in instance.extra_tools]
    check("ten extra tools are loaded", len(names), 10)
    for name in ("SequenceTool", "DateMathTool", "NumberBaseTool", "TextStatsTool",
                 "StringCraftTool", "StatisticsTool", "RatioTool"):
        check_true("%r is registered" % name, name in names)


def main():
    for fn in (test_extra_tools_registered, test_extra_tool_source_tags,
               test_extra_tools_in_brain_priority, test_knowledge_auto_loading,
               test_country_facts_answered):
        fn()
    print()
    print(f"{PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
