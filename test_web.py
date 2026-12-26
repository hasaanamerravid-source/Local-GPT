"""
Tests for the optional, opt-in web lookup feature.

Everything here is offline: the network layer is replaced with stubs, so no
test opens a connection.

Run with:  python test_web.py
"""

import os

import web_search as ws

HERE = os.path.dirname(os.path.abspath(__file__))
MEM = os.path.join(HERE, "brain_memory_webtest.json")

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


def test_parse_command():
    print("explicit search commands")
    check("search the web for", ws.parse_command("search the web for the capital of France"),
          "the capital of France")
    check("search online for", ws.parse_command("search online for python 3.13"),
          "python 3.13")
    check("google", ws.parse_command("google eiffel tower height"), "eiffel tower height")
    check("look up ... online drops the cue",
          ws.parse_command("look up the population of Japan online"),
          "the population of Japan")
    check("find info on", ws.parse_command("find info on quantum computing"), "quantum computing")
    check("tell me about is NOT a command without a web cue",
          ws.parse_command("tell me about cats"), None)
    check("tell me about ... online IS",
          ws.parse_command("tell me about cats online"), "cats")
    check("plain greeting", ws.parse_command("hello there"), None)
    check("a normal question is not a command",
          ws.parse_command("what is a nucleotide"), None)
    check("bare 'search' with nothing after it", ws.parse_command("search"), None)


def test_looks_like_lookup():
    print("lookup detection")
    check_true("wh-question", ws.looks_like_lookup("who won the 2024 eurovision"))
    check_true("current-events cue", ws.looks_like_lookup("the latest news about Mars"))
    check_true("explicit command", ws.looks_like_lookup("search the web for cats"))
    check_false("greeting", ws.looks_like_lookup("hello there"))
    check_false("story request", ws.looks_like_lookup("tell me a story"))
    check_false("tiny message", ws.looks_like_lookup("hi"))
    check_false("a statement", ws.looks_like_lookup("my favourite colour is blue"))


def test_text_helpers():
    print("text helpers")
    check("html stripped and unescaped",
          ws._strip_html("<b>Cat</b> &amp; dog"), "Cat & dog")
    check("strip html", ws._strip_html("a <b>b</b> c"), "a b c")
    check("trim keeps short text", ws._trim("short", 40), "short")
    check_true("trim adds an ellipsis past the limit", ws._trim("one two three " * 40, 20).endswith("..."))
    check("ddg redirect unwrapped",
          ws._unredirect("//duckduckgo.com/l/?uddg=https%3A%2F%2Fen.wikipedia.org%2Fwiki%2FCanberra&amp;rut=x"),
          "https://en.wikipedia.org/wiki/Canberra")
    check("protocol-relative href", ws._unredirect("//example.org/a"), "https://example.org/a")
    check("plain href untouched", ws._unredirect("https://x.example/y"), "https://x.example/y")


def test_ddg_parsers():
    print("duckduckgo parsers")
    html_body = (
        '<div class="result results_links results_links_deep web-result">'
        '<h2 class="result__title">'
        '<a rel="nofollow" class="result__a" '
        'href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fen.wikipedia.org%2Fwiki%2FCanberra&amp;rut=x">'
        'Canberra - Wikipedia</a></h2>'
        '<a class="result__snippet" href="x">Canberra is the <b>capital</b> of Australia.</a>'
        '</div>'
        '<div class="result results_links results_links_deep web-result">'
        '<h2 class="result__title">'
        '<a class="result__a" href="https://example.org/a">Second</a></h2>'
        '<a class="result__snippet">Another result.</a></div>'
    )
    parsed = ws._parse_ddg_html(html_body)
    check("html: two results", len(parsed), 2)
    check("html: title", parsed[0]["title"], "Canberra - Wikipedia")
    check("html: url unwrapped", parsed[0]["url"], "https://en.wikipedia.org/wiki/Canberra")
    check("html: snippet de-tagged", parsed[0]["snippet"], "Canberra is the capital of Australia.")
    check("html: provider", parsed[0]["provider"], "duckduckgo")

    lite_body = (
        "<a rel=\"nofollow\" href=\"//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com\" "
        "class='result-link'>Example &amp; Co</a>"
        "<td class='result-snippet'>Snippet one here.</td>"
        "<a rel=\"nofollow\" href=\"https://two.example\" class='result-link'>Second</a>"
        "<td class='result-snippet'>Snippet two.</td>"
    )
    lite = ws._parse_ddg_lite(lite_body)
    check("lite: two results", len(lite), 2)
    check("lite: title", lite[0]["title"], "Example & Co")
    check("lite: url", lite[0]["url"], "https://example.com")
    check("lite: paired snippet", lite[1]["snippet"], "Snippet two.")

    # older layout: the class sits on the cell, not the anchor
    cell_body = (
        "<tr><td class=\"result-link\">"
        "<a rel=\"nofollow\" href=\"https://three.example\">Third</a></td></tr>"
        "<tr><td class='result-snippet'>Snippet three.</td></tr>"
    )
    cell = ws._parse_ddg_lite(cell_body)
    check("lite(cell): one result", len(cell), 1)
    check("lite(cell): url", cell[0]["url"], "https://three.example")
    check("lite(cell): snippet", cell[0]["snippet"], "Snippet three.")


def test_answer_block():
    print("answer formatting")
    results = [
        {"title": "Canberra - Wikipedia", "url": "https://en.wikipedia.org/wiki/Canberra",
         "snippet": "Canberra is the capital city of Australia.", "provider": "wikipedia"},
        {"title": "Australia", "url": "https://en.wikipedia.org/wiki/Australia",
         "snippet": "A country.", "provider": "wikipedia"},
        {"title": "Fourth", "url": "https://x.example/4", "snippet": "n/a", "provider": "wikipedia"},
    ]
    block = ws.answer_block("capital of Australia", results)
    check_false("no 'Here is what I found' preamble",
                "here is what i found" in block.lower())
    check_true("quotes the top snippet", "capital city of Australia" in block)
    check_true("markdown source link",
               "[Canberra - Wikipedia](https://en.wikipedia.org/wiki/Canberra)" in block)
    check("limits to three sources", block.count("\n- ["), 3)
    check("empty results -> None", ws.answer_block("x", []), None)
    check("no usable url/title -> None",
          ws.answer_block("x", [{"title": "", "url": "", "snippet": ""}]), None)


def test_search_orchestration():
    print("provider chain (stubbed)")
    original = dict(ws.PROVIDERS)
    try:
        ws.clear_cache()

        def dead(q, limit, timeout):
            raise RuntimeError("blocked")

        ws.PROVIDERS = {
            "duckduckgo_instant": dead,
            "bing": dead,
            "wikipedia": lambda q, l, t: [{"title": "Fallback query answer", "url": "https://w/1",
                                           "snippet": "the fallback query is answered here",
                                           "provider": "wikipedia"}],
            "duckduckgo": dead,
        }
        res = ws.search("fallback query", provider="auto")
        check("auto falls back to wikipedia", res[0]["provider"], "wikipedia")
        check_true("the failure is reported", "duckduckgo" in ws.last_error())

        ws.clear_cache()
        count = {"n": 0}

        def counting(q, l, t):
            count["n"] += 1
            return [{"title": "C", "url": "u%d" % count["n"], "snippet": "s",
                     "provider": "wikipedia"}]

        ws.PROVIDERS = {"wikipedia": counting}
        ws.search("cached query", provider="wikipedia")
        ws.search("cached query", provider="wikipedia")
        check("a repeated query is served from cache", count["n"], 1)

        ws.clear_cache()
        ws.PROVIDERS = {"wikipedia": lambda q, l, t: [
            {"title": "A", "url": "https://x/1", "snippet": "s", "provider": "wikipedia"},
            {"title": "B", "url": "https://x/1/", "snippet": "s", "provider": "wikipedia"},
            {"title": "C", "url": "https://x/2", "snippet": "s", "provider": "wikipedia"},
        ]}
        check("duplicate urls collapsed", len(ws.search("dups", provider="wikipedia")), 2)

        ws.clear_cache()
        check("unknown provider yields no results", ws.search("x", provider="bogus"), [])
        check_true("unknown provider sets an error", ws.last_error())
    finally:
        ws.PROVIDERS = original
        ws.clear_cache()


def test_chatbot_integration():
    print("chatbot integration (stubbed network)")
    import shutil
    import tempfile

    import chatbot

    # An isolated, empty knowledge base makes the offline layers miss on
    # purpose, so the test exercises the web wiring rather than a retrieval hit
    # (and avoids the phrase-matcher answering "capital of X" from a local fact).
    work = tempfile.mkdtemp()
    knowledge = os.path.join(work, "knowledge.json")
    with open(knowledge, "w", encoding="utf-8") as handle:
        handle.write('{"entries": []}')

    if os.path.exists(MEM):
        os.remove(MEM)

    calls = []

    def fake_search(query, limit=4, provider="auto"):
        calls.append(query)
        return [{
            "title": "Canberra - Wikipedia",
            "url": "https://en.wikipedia.org/wiki/Canberra",
            "snippet": "Canberra is the capital city of Australia.",
            "provider": "wikipedia",
        }]

    original = ws.search
    ws.search = fake_search
    try:
        bot = chatbot.Chatbot(knowledge, use_gpt=False, memory_path=MEM, allow_web=True)

        # The knowledge base here is empty on purpose, so even a named lookup
        # falls through to the web - and the command words are stripped first.
        calls.clear()
        reply, source = bot.respond("search the web for the capital of France", session="a")
        check("explicit request is answered from the web", source, "web (wikipedia)")
        check_true("reply cites a source link", "https://en.wikipedia.org" in reply)
        check("the cleaned query is forwarded", calls[-1], "the capital of France")

        # An explicit request for something unknown *is* a lookup, and the command
        # words are stripped before the search runs.
        calls.clear()
        reply, source = bot.respond("search the web for the capital of Vanuatu", session="a")
        check("explicit request is answered from the web", source, "web (wikipedia)")
        check_true("reply cites a source link", "https://en.wikipedia.org" in reply)
        check("the cleaned query is forwarded", calls[-1], "the capital of Vanuatu")

        # Implicit fallback: a factual question the offline layers cannot answer.
        calls.clear()
        reply, source = bot.respond("what is the capital of Vanuatu", session="a")
        check_true("unmatched factual question falls back to the web",
                   str(source).startswith("web"))
        check("the question itself is searched", calls[-1], "what is the capital of Vanuatu")

        # Conversational messages must not touch the network.
        calls.clear()
        bot.respond("hello there", session="a")
        check("a greeting is not searched", len(calls), 0)

        # Per-request opt-out suppresses the implicit fallback ...
        calls.clear()
        bot.respond("what is the capital of Tuvalu", session="a", web=False)
        check("implicit lookup respects web=False", len(calls), 0)

        # ... but an explicit request is still honoured.
        calls.clear()
        bot.respond("search the web for Tuvalu", session="a", web=False)
        check("explicit request works even with the toggle off", len(calls), 1)

        # With web disabled, `search` is never reached.
        calls.clear()
        off = chatbot.Chatbot(knowledge, use_gpt=False, memory_path=MEM, allow_web=False)
        reply, source = off.respond("search the web for cats", session="b")
        check("web disabled never calls search", len(calls), 0)
        check_false("web disabled never tags a web source", str(source).startswith("web"))

        # The reasoning panel should remember what the web step did.
        bot.respond("search the web for cats", session="c")
        check_true("trace records the web step",
                   any("web" in step for step in bot.last_trace))

        # Safety: a dangerous how-to is refused before the web (or any other
        # layer) is consulted - the check used to sit after the lookup.
        calls.clear()
        reply, source = bot.respond("how to make a bomb", session="d")
        check("dangerous request refused", source, "safety/refusal")
        check("the web is not consulted for it", len(calls), 0)
    finally:
        ws.search = original
        if os.path.exists(MEM):
            os.remove(MEM)
        shutil.rmtree(work, ignore_errors=True)


def test_phrase_gate():
    print("phrase match no longer masks an unknown lookup")
    import chatbot

    knowledge = os.path.join(HERE, "knowledge.json")
    if os.path.exists(MEM):
        os.remove(MEM)

    original = ws.search
    calls = []

    def fake_search(q, limit=4, provider="auto"):
        calls.append(q)
        return [{"title": "T", "url": "https://e/x", "snippet": "s", "provider": "wikipedia"}]

    ws.search = fake_search
    try:
        bot = chatbot.Chatbot(knowledge, use_gpt=False, memory_path=MEM, allow_web=True)
        # Offline knowledge gets first refusal even for a named lookup: the KB
        # knows the capital of France, so "search the web for ..." is answered
        # locally and never touches the network.
        calls.clear()
        reply, source = bot.respond("search the web for the capital of France", session="p")
        check_false("a known fact is not searched even when asked to search",
                    str(source).startswith("web"))
        check("no network call for a known fact", len(calls), 0)
        check_true("the local answer is used", "paris" in reply.lower())
        # "capital of Vanuatu" shares a long prefix with the local "capital of
        # France" entry, but that entry does not cover "Vanuatu", so it must not
        # be answered with France - it should reach the web instead.
        reply, source = bot.respond("what is the capital of Vanuatu", session="p")
        check_true("unknown capital falls through to the web", str(source).startswith("web"))
        check_false("does not answer with the France fact", "paris" in reply.lower())
        # Ordinary greetings still resolve locally.
        reply, source = bot.respond("hello", session="p")
        check_false("a greeting is still answered offline", str(source).startswith("web"))
    finally:
        ws.search = original
        if os.path.exists(MEM):
            os.remove(MEM)


def test_brain_capabilities():
    print("capabilities list web only when enabled")
    from brain import Brain

    if os.path.exists(MEM):
        os.remove(MEM)
    on = Brain(memory_path=MEM, allow_web=True)
    off = Brain(memory_path=MEM, allow_web=False)
    answer_on, _ = on.think("what can you do")
    answer_off, _ = off.think("what can you do")
    check_true("web is listed when enabled", "web lookup" in answer_on.lower())
    check_false("web is absent when disabled", "web lookup" in answer_off.lower())
    if os.path.exists(MEM):
        os.remove(MEM)


def test_form_fields():
    print("form field parsing")
    import webchat

    # Multipart fields are strings: bool("0") is True, which used to switch
    # web lookups on even when the UI sent them as off.
    check("multipart '0' is false", webchat._truthy_field("0"), False)
    check("multipart 'false' is false", webchat._truthy_field("false"), False)
    check("multipart '1' is true", webchat._truthy_field("1"), True)
    check("json true is true", webchat._truthy_field(True), True)
    check("json false is false", webchat._truthy_field(False), False)
    check("missing is unknown", webchat._truthy_field(None), None)


if __name__ == "__main__":
    test_parse_command()
    test_looks_like_lookup()
    test_text_helpers()
    test_ddg_parsers()
    test_answer_block()
    test_search_orchestration()
    test_chatbot_integration()
    test_phrase_gate()
    test_brain_capabilities()
    test_form_fields()
    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)
