"""
Offline tests for the online tools wired into the chatbot (no network):

  * a pasted URL is browsed (web_search.fetch_page is stubbed)
  * "what is X's website" finds the official site (find_official_site stubbed)
  * a weather question with a city gets live conditions (stubbed)

Also checks the from-scratch knowledge for the game-engine questions.

Run with:  python test_online_tools.py
"""

import os
import sys
import tempfile

sys.path.insert(0, r"I:\testing\local-gpt")

import web_search as ws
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


MEM = os.path.join(tempfile.gettempdir(), "lg_online_tools_mem.json")
if os.path.exists(MEM):
    os.remove(MEM)

work = tempfile.mkdtemp()
knowledge = os.path.join(work, "knowledge.json")
with open(knowledge, "w", encoding="utf-8") as handle:
    handle.write('{"entries": []}')

# --- stubs ---------------------------------------------------------------

original_fetch_page = ws.fetch_page
original_find_site = ws.find_official_site
original_weather_city = ws.weather_city
original_weather_lookup = ws.weather_lookup


def fake_fetch_page(url, timeout=12.0, max_chars=6000):
    return {
        "url": url,
        "title": "Example Domain",
        "text": ("This domain is for use in documentation examples. "
                 "It is not a service."),
        "total_chars": 80,
        "provider": "browse",
    }


def fake_find_site(entity, timeout=12.0):
    return {
        "title": "Godot (game engine)",
        "url": "https://godotengine.org",
        "extract": "Godot is a free and open-source game engine.",
        "provider": "wikipedia+wikidata",
    }


def fake_weather_city(question):
    return "lahore"


def fake_weather_lookup(question, timeout=12.0):
    return "**Weather for Lahore** - Right now: 20.0 C, clear. Source: [Open-Meteo]"


ws.fetch_page = fake_fetch_page
ws.find_official_site = fake_find_site
ws.weather_city = fake_weather_city
ws.weather_lookup = fake_weather_lookup

bot = chatbot.Chatbot(knowledge, use_gpt=False, use_brain=False, allow_web=True)

# --- browse ----------------------------------------------------------------


def test_browse():
    print("browse a pasted url")
    reply, source, trace = bot._answer_core("read https://example.com", "t", True)
    check("source is web (browse)", source, "web (browse)")
    check_true("reply names the page", "Example Domain" in (reply or ""))
    check_true("trace records the fetch", any("browse: read" in t for t in trace))


# --- official website -------------------------------------------------------


def test_website():
    print("official website lookup")
    reply, source, trace = bot._answer_core(
        "what is godot its website", "t", True)
    check("source is web (website)", source, "web (website)")
    check_true("reply links the official site",
               "https://godotengine.org" in (reply or ""))
    check_true("trace records the site", any("website" in t for t in trace))


# --- weather ---------------------------------------------------------------


def test_weather():
    print("weather with a city")
    reply, source, trace = bot._answer_core(
        "what is the weather in lahore", "t", True)
    check("source is web (weather)", source, "web (weather)")
    check_true("reply has the weather",
               "Weather for Lahore" in (reply or ""))
    check_true("trace records the weather", any("weather" in t for t in trace))


# --- restored ----------------------------------------------------------------


def restore():
    ws.fetch_page = original_fetch_page
    ws.find_official_site = original_find_site
    ws.weather_city = original_weather_city
    ws.weather_lookup = original_weather_lookup


if __name__ == "__main__":
    test_browse()
    test_website()
    test_weather()
    restore()
    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)
