"""
Tests for the answer-quality gates.

These cover the layer that decides whether an answer is worth showing at all:
the reply-relevance gate, the markup check, the reply ranking and the
consensus vote, the code-library matcher, the knowledge graph's refusals, and
the web layer's query handling and article picker.

No test touches the network: the HTTP layer (`web_search._http`) and the
Wikipedia summary reader are replaced with stubs.

Run with:  python test_quality.py
"""

import chatbot
import codegen
import web_search as ws
from chatbot import (
    choose_consensus,
    looks_reasonable,
    looks_relevant,
    score_reply,
)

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
# the relevance gate
# ---------------------------------------------------------------------------


def test_relevance_gate():
    print("reply relevance gate")
    # The failure it exists for: a fluent sentence about nothing.
    check_false("off-topic reply rejected",
                looks_relevant("Once I had a great deal of business.",
                               "who was ada lovelace"))
    check_true("on-topic reply accepted",
               looks_relevant("Ada Lovelace was an English mathematician.",
                              "who was ada lovelace"))
    check_true("answer naming the subject accepted",
               looks_relevant("The capital of France is Paris.",
                              "what is the capital of france"))
    check_false("answer about something else rejected",
                looks_relevant("Plants make food from sunlight.",
                               "explain photosynthesis"))

    # The question's own instruction words must not have to be echoed back.
    check_true("'explain' need not be repeated",
               looks_relevant("Photosynthesis is how plants make food.",
                              "explain photosynthesis"))
    check_true("'describe' need not be repeated",
               looks_relevant("A leap year has 366 days.",
                              "describe a leap year"))
    check_true("'summarize' need not be repeated",
               looks_relevant("Relativity is Einstein's theory of space and time.",
                              "summarize the theory of relativity"))
    check_true("interrogatives need not be repeated",
               looks_relevant("Ada Lovelace was a mathematician.",
                              "who was ada lovelace"))

    # Different inflection of the same word still counts.
    check_true("inflection tolerated",
               looks_relevant("Water boils at 100 degrees Celsius.",
                              "what is the boiling point of water"))
    check_true("plural tolerated",
               looks_relevant("The Loire is the longest river in France.",
                              "what are the longest rivers in france"))

    # A generic head noun is not something an answer has to repeat.
    check_true("generic head noun not required",
               looks_relevant("Water boils at 100 degrees Celsius.",
                              "what is the boiling point of water"))

    # A number answers a counting question.
    check_true("counting question answered with a number",
               looks_relevant("A leap year has 366 days.",
                              "how many days in a leap year"))
    check_false("counting question needs a number",
                looks_relevant("A leap year is longer than a common year.",
                               "how many days in a leap year"))

    # A stray number does not make an off-topic reply relevant.
    check_false("number alone does not rescue an off-topic reply",
                looks_relevant("She was born in 1815 and wrote 3 programs.",
                               "who was ada lovelace"))

    # Non-factual messages are not checked against a subject at all.
    check_true("greeting is not checked",
               looks_relevant("Hello there!", "tell me a joke"))
    check_true("empty question words -> nothing to check",
               looks_relevant("Anything at all.", "what is it"))
    check_false("empty reply rejected", looks_relevant("   ", "who was ada lovelace"))


def test_markup_gate():
    print("markup / loop gate")
    check_false("chat template fragment rejected",
                looks_reasonable("<|user|> what is love"))
    check_false("html tag rejected", looks_reasonable("The <b>answer</b> is 42"))
    check_false("formula fragment rejected", looks_reasonable("<formula> x"))
    check_true("ordinary sentence accepted",
               looks_reasonable("Ada Lovelace was a mathematician."))
    check_false("short unit repeated rejected",
                looks_reasonable("abcabcabcabcabcabc"))
    check_true("short repeat kept", looks_reasonable("hahaha"))


def test_reply_ranking():
    print("reply ranking and consensus")
    check("off-topic candidate scores -inf",
          score_reply("Once I had a great deal of business.", "who was ada lovelace"),
          float("-inf"))
    check_true("on-topic candidate is finite",
               score_reply("Ada Lovelace was an English mathematician.",
                           "who was ada lovelace") > float("-inf"))
    check_true("markup scores -inf",
               score_reply("<|user|> hello", "who was ada lovelace") == float("-inf"))
    # Two wrong-but-fluent samples must not outvote one correct one.
    picked = choose_consensus(
        ["Once I had a great deal of business.",
         "Once I had a great deal of business.",
         "Ada Lovelace was an English mathematician."],
        "who was ada lovelace")
    check("consensus ignores irrelevant samples", picked,
          "Ada Lovelace was an English mathematician.")


# ---------------------------------------------------------------------------
# the code library
# ---------------------------------------------------------------------------


def test_codegen_specificity():
    print("code library matching")
    # The specific snippet has to beat a snippet that merely matches several
    # loose paraphrases ("write ... file").
    best = codegen._select("write a python script to read a csv file", "python")
    check("specific snippet wins", best["name"] if best else None, "csv_read")
    check("plain 'read csv' matches",
          (codegen._select("read csv", "python") or {}).get("name"), "csv_read")
    check("'write text to a file' matches",
          (codegen._select("write text to a file", "python") or {}).get("name"),
          "write_file")
    check("'reverse a string' matches",
          (codegen._select("reverse a string", "python") or {}).get("name"),
          "reverse_string")
    check("javascript sort matches",
          (codegen._select("how do i sort a list in javascript", "javascript")
           or {}).get("name"), "js_sort_array")


# ---------------------------------------------------------------------------
# the knowledge graph refuses what it cannot answer
# ---------------------------------------------------------------------------


def test_graph_refusals():
    print("knowledge graph refusals")
    from brain import Brain

    brain = Brain()
    trace = []
    check_false("comparison question is not answered by the graph",
                brain._do_define("what is the difference between a list and a tuple",
                                 trace))
    check_true("comparison is deferred to the web",
               any("comparison" in t for t in trace))
    trace = []
    check_false("attribute-of question is not answered by the graph",
                brain._do_define("the capital of australia", trace))
    check_true("attribute question is deferred to the web",
               any("attribute" in t for t in trace))


# ---------------------------------------------------------------------------
# web query handling
# ---------------------------------------------------------------------------


def test_query_refinement():
    print("web query refinement")
    check("comparison becomes 'X vs Y'",
          ws._refine_query("what is the difference between a list and a tuple in python"),
          "list vs tuple in python")
    check("bare comparison becomes 'X vs Y'",
          ws._refine_query("difference between TCP and UDP"), "TCP vs UDP")
    check("command words are dropped",
          ws._refine_query("search the web for the capital of australia"),
          "the capital of australia")
    check("glitch tail is dropped", ws._refine_query("godot=i"), "godot")
    check("short query is left alone",
          ws._refine_query("what is the capital of france"),
          "what is the capital of france")
    check("shorthand is expanded", ws._expand_shorthand("gd script"), "GDScript")
    check("shorthand inside a sentence is expanded",
          ws._expand_shorthand("tell me about gd script"), "tell me about GDScript")
    check("ordinary text is not rewritten", ws._expand_shorthand("capital of france"),
          "capital of france")


def test_lookup_cues():
    print("lookup cues")
    check_true("'define X' is a lookup", ws.looks_like_lookup("define entropy"))
    check_true("'explain X' is a lookup", ws.looks_like_lookup("explain photosynthesis"))
    check_true("'describe X' is a lookup", ws.looks_like_lookup("describe the water cycle"))
    check_true("'what is X' is a lookup",
               ws.looks_like_lookup("what is the boiling point of water"))
    check_false("an ordinary request is not a lookup",
                ws.looks_like_lookup("make a list of groceries"))
    check_false("a greeting is not a lookup", ws.looks_like_lookup("hello"))


def test_result_ranking():
    print("result ranking")
    results = [
        {"title": "Australian Capital Territory",
         "url": "https://en.wikipedia.org/wiki/Australian_Capital_Territory",
         "snippet": "The Australian Capital Territory (ACT) is an internal territory of Australia.",
         "provider": "wikipedia"},
        {"title": "Canberra",
         "url": "https://en.wikipedia.org/wiki/Canberra",
         # Wikipedia hands out snippets that start *after* the title.
         "snippet": "is the capital city of Australia and the largest population centre.",
         "provider": "wikipedia"},
        {"title": "Capital punishment in Australia",
         "url": "https://en.wikipedia.org/wiki/Capital_punishment_in_Australia",
         "snippet": "Capital punishment in Australia has existed since 1823.",
         "provider": "wikipedia"},
    ]
    ranked = ws._rank("the capital of australia", results)
    check("the page that answers the question comes first", ranked[0]["title"],
          "Canberra")
    check_true("a page that merely mentions the phrase does not win",
               ranked[0]["title"] != "Capital punishment in Australia")


# ---------------------------------------------------------------------------
# the Wikipedia article picker
# ---------------------------------------------------------------------------


WIKI_SEARCH = {
    "who was ada lovelace": [
        {"title": "Ada Lovelace Day", "snippet": "Ada Lovelace Day is an annual event."},
        {"title": "Ada Lovelace", "snippet": "Augusta Ada King, Countess of Lovelace."},
        {"title": "Ada Lovelace Award", "snippet": "The Ada Lovelace Award honours women."},
    ],
    "what is the capital of australia": [
        {"title": "Australian Capital Territory", "snippet": "The ACT is a territory."},
        {"title": "Canberra", "snippet": "is the capital city of Australia."},
    ],
    "list vs tuple in python": [
        {"title": "Python (programming language)",
         "snippet": "Python is a high-level programming language."},
    ],
}

WIKI_SUMMARIES = {
    "Ada Lovelace Day": "Ada Lovelace Day is an annual event held in October to "
                        "celebrate the contributions of women to STEM fields.",
    "Ada Lovelace": "Augusta Ada King, Countess of Lovelace (10 December 1815 - "
                    "27 November 1852) was an English mathematician and writer, "
                    "chiefly known for her work on Charles Babbage's Analytical "
                    "Engine.",
    "Ada Lovelace Award": "The Ada Lovelace Award is a prize for women in "
                          "computing, named after Ada Lovelace.",
    "Australian Capital Territory": "The Australian Capital Territory (ACT) is a "
                                    "territory of Australia, known as the Federal "
                                    "Capital Territory until 1938.",
    "Canberra": "Canberra is the capital city of Australia and the largest "
                "population centre in the Australian Capital Territory.",
    "Python (programming language)":
        "Python is a high-level, general-purpose programming language that "
        "emphasizes code readability, simplicity, and ease of use.",
}


def _fake_wikipedia():
    """Stubbed transport: no sockets, deterministic articles."""
    import json
    import urllib.parse

    def fake_http(url, data=None, timeout=15.0, headers=None, attempts=2):
        if "list=search" in url:
            query = urllib.parse.unquote(url.split("srsearch=", 1)[-1])
            hits = WIKI_SEARCH.get(query)
            if hits is None:
                return 404, ""
            payload = {"query": {"search": [{"title": h["title"],
                                             "snippet": h["snippet"]}
                                            for h in hits]}}
            return 200, json.dumps(payload)
        title = urllib.parse.unquote(url.rsplit("/", 1)[-1]).replace("_", " ")
        text = WIKI_SUMMARIES.get(title)
        if not text:
            return 404, ""
        payload = {"extract": text,
                   "content_urls": {"desktop": {"page":
                                                 "https://en.wikipedia.org/wiki/"
                                                 + title.replace(" ", "_")}}}
        return 200, json.dumps(payload)

    return fake_http


def test_wikipedia_picker():
    print("wikipedia article picker")
    original_http = ws._http
    ws._http = _fake_wikipedia()
    try:
        picked = ws._wikipedia("who was ada lovelace", 4, 5.0, strict=False)
        check("the article about the subject wins", picked[0]["title"], "Ada Lovelace")
        check_true("its introduction is used",
                   "English mathematician" in picked[0]["snippet"])

        picked = ws._wikipedia("what is the capital of australia", 4, 5.0,
                               strict=False)
        check("the city wins over the territory", picked[0]["title"], "Canberra")

        # An article that does not talk about what was asked must not answer
        # the question, not even in strict mode.
        picked = ws._wikipedia("list vs tuple in python", 4, 5.0, strict=True)
        check("an article that ignores the question is dropped", picked, [])
        picked = ws._wikipedia("list vs tuple in python", 4, 5.0, strict=False)
        check("the same article is available when not strict",
              picked[0]["title"] if picked else None,
              "Python (programming language)")
    finally:
        ws._http = original_http


def main():
    for fn in (test_relevance_gate, test_markup_gate, test_reply_ranking,
               test_codegen_specificity, test_graph_refusals,
               test_query_refinement, test_lookup_cues, test_result_ranking,
               test_wikipedia_picker):
        fn()
    print()
    print(f"{PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
