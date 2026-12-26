"""
Offline tests for the from-scratch deterministic tools (tools.py).

No network, no model: the clock tests pass an explicit `now`.

Run with:  python test_tools.py
"""

import sys
from datetime import datetime

sys.path.insert(0, r"I:\testing\local-gpt")

import tools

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


NOW = datetime(2026, 12, 26, 15, 42, 7)   # Saturday, 26 December 2026


# ---------------------------------------------------------------------------
# URL extraction
# ---------------------------------------------------------------------------


def test_extract_url():
    print("extract_url")
    check("simple url",
          tools.extract_url("see https://example.com/docs now"), "https://example.com/docs")
    check("trailing period stripped",
          tools.extract_url("go to https://example.com."), "https://example.com")
    check("parenthesised url kept whole",
          tools.extract_url("see https://en.wikipedia.org/wiki/Foo_(bar) here"),
          "https://en.wikipedia.org/wiki/Foo_(bar)")
    check("url inside parens is stripped",
          tools.extract_url("go to (https://a.dev/x) now"), "https://a.dev/x")
    check("no url -> None", tools.extract_url("hello there"), None)


# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------


def test_convert_units():
    print("convert_units")
    check("f to c", tools.convert_units("convert 100 f to c"),
          "100 \u00b0F is about 37.78 \u00b0C.")
    check("f in celsius", tools.convert_units("100 f in celsius"),
          "100 \u00b0F is about 37.78 \u00b0C.")
    check("c to f", tools.convert_units("30 c to f"),
          "30 \u00b0C is about 86 \u00b0F.")
    check("km to miles", tools.convert_units("5 miles in km"),
          "5 miles is about 8.05 km.")
    check("how many km in a mile", tools.convert_units("how many km in a mile"),
          "1 mile is about 1.61 km.")
    check("how many miles is 10 km", tools.convert_units("how many miles is 10 km"),
          "10 km is about 6.21 miles.")
    check("kg to lbs", tools.convert_units("72 kg to lbs"),
          "72 kg is about 158.73 lb.")
    check("gb to mb", tools.convert_units("1 gb to mb"),
          "1 GB is about 1,000 MB.")
    check("liters to cups", tools.convert_units("2 liters to cups"),
          "2 L is about 8.45 cups.")
    check("not a conversion question", tools.convert_units("i have 2 cats"),
          None)
    check("not a conversion question 2", tools.convert_units("what is 2 + 2"),
          None)


# ---------------------------------------------------------------------------
# Clock / calendar
# ---------------------------------------------------------------------------


def test_answer_datetime():
    print("answer_datetime")
    check("what time is it",
          tools.answer_datetime("what time is it", now=NOW),
          "It's 3:42 PM right now.")
    check("what is the time right now",
          tools.answer_datetime("what is the time right now", now=NOW),
          "It's 3:42 PM right now.")
    check("what is the date",
          tools.answer_datetime("what is the date", now=NOW),
          "Today is Saturday, 26 December 2026.")
    check("what day is it today",
          tools.answer_datetime("what day is it today", now=NOW),
          "Today is Saturday, 26 December 2026.")
    check("ordinary question untouched",
          tools.answer_datetime("what time does the shop open", now=NOW),
          None)
    check("ordinary question untouched 2",
          tools.answer_datetime("what is the date of easter", now=NOW),
          None)


# ---------------------------------------------------------------------------
# Extractive summarising
# ---------------------------------------------------------------------------


def test_summarize_text():
    print("summarize_text")
    text = ("Godot is a game engine. It was released in 2014 by Juan Linietsky. "
            "The engine supports 2D and 3D game development. Many indie developers "
            "use Godot because it is free.")
    out = tools.summarize_text(text, "what is godot")
    check("lead sentence kept", out.startswith("Godot is a game engine."), True)
    check_true("mentions godot",
               "Godot is a game engine" in out and "indie developers" in out)
    out2 = tools.summarize_text("")
    check("empty text yields nothing", out2, "")


if __name__ == "__main__":
    test_extract_url()
    test_convert_units()
    test_answer_datetime()
    test_summarize_text()
    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)
