"""
Tests for the retrieval-precision and knowledge-loading work.

These cover the bugs found by the evaluation harness:

  * the retriever used to treat similar-looking words as the same word, so
    "austria" matched "australia" and the assistant answered "the capital of
    Austria is Canberra";
  * the typo folder used to match the *tail* of a capitalised word, so
    "France" became "Frace";
  * a comparison question ("the difference between a list and a tuple") used
    to be routed to the code library;
  * the knowledge base used to be a fixed list of files, so a new topic file
    was silently ignored;
  * a "how do I ..." question used to be answered with a fluent sentence that
    was not advice at all.

Run with:  python test_retrieval.py
"""

import json
import os
import tempfile

import chatbot
import codegen
import knowledge_files
from chatbot import Chatbot, _fuzzy_word_match, _looks_like_instruction

HERE = os.path.dirname(os.path.abspath(__file__))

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
# fuzzy word matching
# ---------------------------------------------------------------------------


def test_fuzzy_matching():
    print("fuzzy word matching")
    # A typo is a small edit, not merely a similar-looking word.
    check_true("a real typo still matches",
               _fuzzy_word_match("recieve", "receive", 0.8))
    check_true("a dropped letter still matches",
               _fuzzy_word_match("biscuuit", "biscuit", 0.8))
    check_true("a doubled letter still matches",
               _fuzzy_word_match("londn", "london", 0.8))
    check_true("a missing letter still matches",
               _fuzzy_word_match("seperate", "separate", 0.8))
    check_true("an -ed/-ing variant still matches",
               _fuzzy_word_match("capital", "capitol", 0.8))

    # These are different words that only look alike. Matching them produced
    # confidently wrong answers.
    check_false("austria is not australia",
                _fuzzy_word_match("austria", "australia", 0.8))
    check_false("chile is not china",
                _fuzzy_word_match("chile", "china", 0.8))
    check_false("indonesia is not india",
                _fuzzy_word_match("indonesia", "india", 0.8))
    check_false("poland is not poland's neighbour",
                _fuzzy_word_match("poland", "finland", 0.8))
    check_false("different first letters never match",
                _fuzzy_word_match("rome", "home", 0.8))
    check_false("very different lengths never match",
                _fuzzy_word_match("nepal", "netherlands", 0.8))


def test_retriever_does_not_conflate_countries():
    print("retriever precision")
    bot = Chatbot(os.path.join(HERE, "knowledge.json"), use_gpt=False,
                  allow_web=False)
    for question, expected in (
        ("what is the capital of austria", "vienna"),
        ("what is the capital of chile", "santiago"),
        ("what is the capital of indonesia", "jakarta"),
        ("what is the capital of saudi arabia", "riyadh"),
    ):
        reply, source, _trace = bot._answer_core(question, "test", False)
        low = (reply or "").lower()
        check("no wrong capital for %r" % question, expected in low, True)


# ---------------------------------------------------------------------------
# typo folding
# ---------------------------------------------------------------------------


def test_typo_folding_keeps_capitals():
    print("typo folding")
    bot = Chatbot(os.path.join(HERE, "knowledge.json"), use_gpt=False,
                  allow_web=False)
    known = bot.known_words
    for text in ("the capital of France", "Ireland", "Python", "Roman Empire",
                 "Japan", "New Zealand"):
        folded, changed = chatbot.fold_typos(text, known)
        check("capitalised text is left alone: %r" % text, folded, text)
        check("no change reported for %r" % text, changed, False)
    folded, changed = chatbot.fold_typos("how to make a biscuuit", known)
    check("a real typo is still folded", folded, "how to make a biscuit")
    check("the fold is reported", changed, True)


# ---------------------------------------------------------------------------
# code routing
# ---------------------------------------------------------------------------


def test_comparisons_are_not_code_requests():
    print("comparison questions")
    for question in (
        "what is the difference between a list and a tuple in python",
        "difference between tcp and udp",
        "python vs java",
        "which is better, rust or go",
    ):
        check_false("not a code request: %r" % question,
                    codegen.looks_like_code_request(question))
        check_false("not a strong code request: %r" % question,
                    codegen.strong_code_request(question))
    # A real code ask must still be recognised.
    for question in ("write a python function to reverse a string",
                     "show me java code for a bubble sort",
                     "create an html page"):
        check_true("still a code request: %r" % question,
                   codegen.looks_like_code_request(question))


# ---------------------------------------------------------------------------
# knowledge loading
# ---------------------------------------------------------------------------


def test_knowledge_loading():
    print("knowledge loading")
    base = HERE
    companions = [os.path.basename(p)
                  for p in knowledge_files.companion_files(base)]
    check_true("science.json is a companion", "science.json" in companions)
    check_true("a topic file is a companion", "knowledge_general.json" in companions)
    check_false("the staging file is not loaded",
                "knowledge_extra.json" in companions)
    entries = knowledge_files.load_entries(os.path.join(base, "knowledge.json"))
    check_true("the corpus is large", len(entries) > 900)
    check_true("every entry has questions and an answer",
               all(e.get("q") and e.get("a") for e in entries))
    check("a missing file yields nothing",
          knowledge_files.read_entries(os.path.join(base, "nope.json")), [])
    check("a staging file can still be read on purpose",
          len(knowledge_files.read_entries(
              os.path.join(base, "knowledge_extra.json"))) > 0, True)

    # A relative path and its absolute form are the same file: the topic file
    # used to be loaded twice (and the whole knowledge base pulled in) because
    # the paths were compared as raw strings.
    cwd = os.getcwd()
    os.chdir(base)
    try:
        relative = knowledge_files.load_entries("knowledge_general.json")
        absolute = knowledge_files.load_entries(
            os.path.join(base, "knowledge_general.json"))
    finally:
        os.chdir(cwd)
    check("relative and absolute paths load the same entries",
          len(relative), len(absolute))

    # A hand-edited fragment must be dropped, not crash the retriever.
    with tempfile.TemporaryDirectory() as folder:
        bad = os.path.join(folder, "knowledge_bad.json")
        with open(bad, "w", encoding="utf-8") as handle:
            json.dump({"entries": [
                {"q": ["good question"], "a": "ok"}, "junk",
                {"q": [], "a": "empty questions"}, {"q": ["no answer"]},
                {"q": ["fine"], "a": "kept"}]}, handle)
        check("malformed entries are dropped",
              knowledge_files.read_entries(bad),
              [{"q": ["good question"], "a": "ok"}, {"q": ["fine"], "a": "kept"}])
    chatbot.TfidfRetriever([{"q": ["good"], "a": "ok"}, "junk"])
    check_true("the retriever survives a junk entry", True)


# ---------------------------------------------------------------------------
# how-to answers
# ---------------------------------------------------------------------------


def test_instruction_gate():
    print("how-to answers")
    check_true("an instruction is recognised",
               _looks_like_instruction(
                   "Lower eggs into boiling water and simmer for 3 minutes."))
    check_true("second person counts",
               _looks_like_instruction("You can tie a bow tie by looping it twice."))
    check_true("step markers count",
               _looks_like_instruction("First, heat the pan. Then add the onions."))
    check_false("a sentence about the subject is not advice",
                _looks_like_instruction("The sky is blue because of how light scatters."))
    check_false("gibberish is not advice",
                _looks_like_instruction(
                    "i will be. <, but there are some other ways to write and write."))
    check_false("an empty reply is not advice", _looks_like_instruction(""))


def test_howto_routing():
    print("how-to routing")
    bot = Chatbot(os.path.join(HERE, "knowledge.json"), use_gpt=False,
                  allow_web=False)
    reply, source, _trace = bot._answer_core("how do i tie a bow tie", "t", False)
    check_false("no invented advice is presented", source.startswith("generated"))
    check_true("the reply is honest about the limit",
               "beyond me" in (reply or "").lower() or "don't know" in (reply or "").lower())


def main():
    for fn in (test_fuzzy_matching, test_retriever_does_not_conflate_countries,
               test_typo_folding_keeps_capitals, test_comparisons_are_not_code_requests,
               test_knowledge_loading, test_instruction_gate, test_howto_routing):
        fn()
    print()
    print(f"{PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
