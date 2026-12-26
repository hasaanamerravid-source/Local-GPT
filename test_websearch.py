"""
Offline tests for the improved web_search internals.

No test touches the network: the HTTP layer (`web_search._http`) and
`urllib.request.urlopen` are replaced with stubs, and any test that exercises a
provider stubs the transport rather than opening a socket.

Run with:  python test_websearch.py
"""

import json

import web_search as ws


def _raises(fn):
    """True when `fn` raises instead of returning."""
    try:
        fn()
    except Exception:
        return True
    return False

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
# text / snippet handling
# ---------------------------------------------------------------------------


def test_clean_snippet():
    print("snippet cleaning")
    check("tags stripped and entities decoded",
          ws._clean_snippet("<b>Cat</b> &amp; dog"), "Cat & dog")
    check("whitespace collapsed",
          ws._clean_snippet("  a\n\t b   c  "), "a b c")
    check("trailing ascii ellipsis trimmed",
          ws._clean_snippet("A short intro ..."), "A short intro")
    check("trailing unicode ellipsis trimmed",
          ws._clean_snippet("A short intro \u2026"), "A short intro")
    check("trailing 'Read more' trimmed",
          ws._clean_snippet("Real text here Read more"), "Real text here")
    check("empty stays empty", ws._clean_snippet(""), "")
    long = ws._clean_snippet("word " * 200, limit=60)
    check_true("length is capped", len(long) <= 63)
    check_true("cap keeps a meaningful prefix", long.startswith("word word"))


# ---------------------------------------------------------------------------
# query refinement
# ---------------------------------------------------------------------------


def test_refine_query():
    print("query refinement")
    check("search the web for X",
          ws._refine_query("search the web for the capital of France"),
          "the capital of France")
    check("google X", ws._refine_query("google quantum computing"), "quantum computing")
    check("look up X", ws._refine_query("look up the Eiffel Tower"), "the Eiffel Tower")
    check("find info on X", ws._refine_query("find info on ducks"), "ducks")
    check("leading 'for' dropped", ws._refine_query("for the weather"), "the weather")
    check("trailing 'online' dropped", ws._refine_query("ducks online"), "ducks")
    check("trailing 'on the web' dropped",
          ws._refine_query("ducks on the web"), "ducks")
    check("ordinary query untouched", ws._refine_query("capital of France"),
          "capital of France")
    check("empty stays empty", ws._refine_query(""), "")
    # never let refinement destroy a query entirely
    check("non-empty fallback", ws._refine_query("search"), "search")


# ---------------------------------------------------------------------------
# junk filtering / dedupe / ranking
# ---------------------------------------------------------------------------


def test_junk_filter():
    print("junk filtering")
    check_true("google internal link is junk",
               ws._is_junk({"title": "Search", "url": "https://www.google.com/preferences"}))
    check_true("ad click url is junk",
               ws._is_junk({"title": "Buy", "url": "https://googleadservices.com/aclk?sa=1"}))
    check_true("relative (redirect-only) url is junk",
               ws._is_junk({"title": "x", "url": "/url?q=broken"}))
    check_true("empty url is junk", ws._is_junk({"title": "x", "url": ""}))
    check_true("navigation-page title is junk",
               ws._is_junk({"title": "Settings", "url": "https://example.com/s"}))
    check_false("a normal result survives",
                ws._is_junk({"title": "Canberra", "url": "https://en.wikipedia.org/wiki/Canberra"}))


def test_domain_dedupe():
    print("domain dedupe")
    ranked = [
        {"title": "one", "url": "https://site.example/a", "snippet": ""},
        {"title": "two", "url": "https://site.example/b", "snippet": ""},
        {"title": "three", "url": "https://site.example/c", "snippet": ""},
        {"title": "four", "url": "https://other.example/a", "snippet": ""},
    ]
    out = ws._dedupe_domains(ranked, max_per_domain=2)
    check("capped at two per host", len(out), 3)
    check("best (first) kept", out[0]["title"], "one")
    check("second same-host kept", out[1]["title"], "two")
    check("www is folded in",
          len(ws._dedupe_domains([
              {"title": "a", "url": "https://www.site.example/x", "snippet": ""},
              {"title": "b", "url": "https://site.example/y", "snippet": ""},
          ], max_per_domain=1)), 1)


def test_ranking():
    print("ranking")
    results = [
        {"title": "Unrelated", "url": "https://a.example/1", "snippet": "nothing to see"},
        {"title": "About mallards", "url": "https://b.example/2",
         "snippet": "The mallard is a dabbling duck."},
    ]
    ranked = ws._rank("mallard duck", results)
    check("on-topic result first", ranked[0]["title"], "About mallards")
    # a title hit should outrank an equal body-only hit
    tie = [
        {"title": "Platypus", "url": "https://a.example/1", "snippet": "a duck billed animal"},
        {"title": "Duck", "url": "https://b.example/2", "snippet": "a water bird"},
    ]
    check("title match outranks body-only", ws._rank("duck", tie)[0]["title"], "Duck")
    check("no query words -> stable order",
          ws._rank("", results)[0]["title"], "Unrelated")


def test_encyclopedic_preference():
    print("encyclopedic preference")
    check_true("what ...", ws._prefers_wikipedia("what is the capital of France"))
    check_true("who ...", ws._prefers_wikipedia("who wrote hamlet"))
    check_true("where ...", ws._prefers_wikipedia("where is mount fuji"))
    check_false("plain query", ws._prefers_wikipedia("best pizza in town"))
    check_false("how-to query", ws._prefers_wikipedia("how to boil an egg"))


# ---------------------------------------------------------------------------
# google parsing / provider
# ---------------------------------------------------------------------------

GOOGLE_HTML = (
    '<div class="g">'
    '<a href="/url?q=https%3A%2F%2Fen.wikipedia.org%2Fwiki%2FCanberra&amp;sa=U&amp;ved=2ah">'
    '<h3 class="LC20lb">Canberra - Wikipedia</h3></a>'
    '<div class="VwiC3b">Canberra is the <b>capital</b> of Australia &amp; its largest '
    'inland city.</div>'
    '</div>'
    '<div class="g">'
    '<a href="//example.org/ducks"><h3>Ducks - Example</h3></a>'
    '<div class="lEBKkf">All about ducks.</div>'
    '</div>'
    '<a href="https://www.google.com/preferences"><h3>Search settings</h3></a>'
    '<a href="/search?q=more"><h3>More results</h3></a>'
    # duplicated target should be collapsed
    '<a href="https://en.wikipedia.org/wiki/Canberra"><h3>Canberra again</h3></a>'
)


def test_google_target():
    print("google url unwrapping")
    check("q-wrapper resolved",
          ws._google_target("/url?q=https%3A%2F%2Fexample.org%2Fa&amp;sa=U"),
          "https://example.org/a")
    check("url= wrapper resolved",
          ws._google_target("https://www.google.com/url?url=https%3A%2F%2Fexample.org%2Fb"),
          "https://example.org/b")
    check("protocol-relative resolved",
          ws._google_target("//example.org/c"), "https://example.org/c")
    check("fragment stripped",
          ws._google_target("https://example.org/d#section"), "https://example.org/d")
    check("relative redirect-only junk dropped", ws._google_target("/search?q=x"), "")
    check("unwrapped internal link dropped",
          ws._google_target("https://accounts.google.com/signin"), "")
    check("plain external link kept",
          ws._google_target("https://example.org/e"), "https://example.org/e")


def test_google_parser():
    print("google parser")
    parsed = ws._parse_google(GOOGLE_HTML)
    check("two organic results", len(parsed), 2)
    check("title parsed", parsed[0]["title"], "Canberra - Wikipedia")
    check("wrapped url unwrapped", parsed[0]["url"],
          "https://en.wikipedia.org/wiki/Canberra")
    check("snippet cleaned", parsed[0]["snippet"],
          "Canberra is the capital of Australia & its largest inland city.")
    check("second url resolved", parsed[1]["url"], "https://example.org/ducks")
    check("provider tagged", parsed[0]["provider"], "google")
    check("consent/JS page yields nothing",
          ws._parse_google("<html><body>Before you continue</body></html>"), [])


def test_google_provider():
    print("google provider (stubbed HTTP)")
    original = ws._http
    calls = []

    def fake_http(url, data=None, timeout=15.0, headers=None, attempts=2):
        calls.append((url, data, headers))
        return 200, GOOGLE_HTML

    ws._http = fake_http
    ws.clear_cache()
    try:
        res = ws.search("canberra", limit=4, provider="google")
        check("provider=google works", res[0]["provider"], "google")
        check("returns at most the limit", len(res) <= 4, True)
        check_true("google request used a browser UA",
                   calls and calls[0][2] and "Mozilla" in calls[0][2].get("User-Agent", ""))
        check_true("google request hit google.com/search",
                   "google.com/search" in calls[0][0])

        # non-200 degrades to an empty result plus an error, never a raise
        ws.clear_cache()
        ws._http = lambda *a, **k: (429, "blocked")
        res = ws.search("canberra", provider="google")
        check("HTTP 429 -> empty", res, [])
        check_true("error mentions google", "google" in ws.last_error())

        # consent page (200 but unparseable) also degrades
        ws.clear_cache()
        ws._http = lambda *a, **k: (200, "<html>consent</html>")
        res = ws.search("canberra", provider="google")
        check("consent page -> empty", res, [])
        check_true("error mentions google", "google" in ws.last_error())
    finally:
        ws._http = original
        ws.clear_cache()


# ---------------------------------------------------------------------------
# provider chain
# ---------------------------------------------------------------------------


def test_provider_order():
    print("auto provider order")
    original = ws.PROVIDERS
    calls = []

    def recorder(name, result=None):
        def fn(q, l, t):
            calls.append(name)
            return [result] if result else []
        return fn
    ws.clear_cache()
    ws.PROVIDERS = {
        "duckduckgo_instant": recorder("duckduckgo_instant"),
        "bing": recorder("bing"),
        "duckduckgo": recorder("duckduckgo"),
        "google": recorder("google", {"title": "Best pizza recipes", "url": "https://g.example/1",
                                      "snippet": "best pizza recipes from scratch", "provider": "google"}),
        "wikipedia": recorder("wikipedia", {"title": "Pizza", "url": "https://w.example/1",
                                            "snippet": "pizza is an Italian dish", "provider": "wikipedia"}),
    }
    try:
        ws.PROVIDERS = {
            "duckduckgo_instant": recorder("duckduckgo_instant"),
            "bing": recorder("bing"),
            "duckduckgo": recorder("duckduckgo"),
            "google": recorder("google", {"title": "Best pizza recipes", "url": "https://g.example/1",
                                          "snippet": "best pizza recipes from scratch", "provider": "google"}),
            "wikipedia": recorder("wikipedia"),
        }
        res = ws.search("best pizza recipes", provider="auto")
        check("non-encyclopedic order is ddg instant -> bing -> wikipedia -> ddg -> google",
              calls, ["duckduckgo_instant", "bing", "wikipedia", "duckduckgo", "google"])
        check("google result wins (last link in the chain)", res[0]["provider"], "google")

        # A provider that answers with an unrelated page must not win.
        calls.clear()
        ws.clear_cache()
        ws.PROVIDERS = {
            "duckduckgo_instant": recorder("duckduckgo_instant"),
            "bing": recorder("bing"),
            "duckduckgo": recorder("duckduckgo"),
            "wikipedia": recorder("wikipedia", {"title": "Unrelated topic", "url": "https://w.example/1",
                                                "snippet": "nothing to do with cooking", "provider": "wikipedia"}),
            "google": recorder("google", {"title": "Best pizza recipes", "url": "https://g.example/1",
                                          "snippet": "best pizza recipes from scratch", "provider": "google"}),
        }
        res = ws.search("best pizza recipes", provider="auto")
        check("off-topic provider result is skipped", res[0]["provider"], "google")

        calls.clear()
        ws.clear_cache()
        ws.PROVIDERS = {
            "duckduckgo_instant": recorder("duckduckgo_instant"),
            "bing": recorder("bing"),
            "duckduckgo": recorder("duckduckgo"),
            "google": recorder("google"),
            "wikipedia": recorder(
                "wikipedia", {"title": "Capital of France", "url": "https://w.example/1",
                              "snippet": "the capital of France is Paris", "provider": "wikipedia"}),
        }
        res = ws.search("what is the capital of France", provider="auto")
        check("encyclopedic query tries wikipedia first", calls, ["wikipedia"])
        check("wikipedia result wins", res[0]["provider"], "wikipedia")
    finally:
        ws.PROVIDERS = original
        ws.clear_cache()


def test_stackexchange_provider():
    print("stackexchange provider (stubbed HTTP)")
    original = ws._http

    payload = json.dumps({
        "items": [
            {"title": "How do I reverse a string in Python?",
             "link": "https://stackoverflow.com/questions/931092",
             "score": 1717, "answer_count": 14,
             "body": "<p>There is no built in <code>reverse</code> method.</p>"},
            {"title": "", "link": "https://stackoverflow.com/questions/0",
             "body": "no title, skipped"},
        ],
    })

    def fake_http(url, data=None, timeout=15.0, headers=None, attempts=2):
        check_true("stackexchange api is used", "api.stackexchange.com" in url)
        return 200, payload

    ws._http = fake_http
    ws.clear_cache()
    try:
        results = ws._stackexchange("reverse a string", 4, 10.0)
        check("one usable result", len(results), 1)
        check("title is cleaned", results[0]["title"],
              "How do I reverse a string in Python?")
        check("snippet is plain text", results[0]["snippet"],
              "There is no built in reverse method.")
        check("provider is tagged", results[0]["provider"], "stackexchange")
        check("the link is kept", results[0]["url"],
              "https://stackoverflow.com/questions/931092")

        ws._http = lambda *a, **k: (503, "down")
        check("a failed request raises, never returns junk",
              _raises(lambda: ws._stackexchange("x", 4, 10.0)), True)
    finally:
        ws._http = original
        ws.clear_cache()


def test_programming_queries_prefer_stackexchange():
    print("programming queries")
    check_true("a python question is a programming question",
               ws._looks_programming("how to reverse a string in python"))
    check_true("an error message is a programming question",
               ws._looks_programming("what does this traceback mean"))
    check_false("a history question is not",
                ws._looks_programming("who wrote hamlet"))

    original = ws.PROVIDERS
    calls = []

    def recorder(name, result=None):
        def fn(q, l, t):
            calls.append(name)
            return [result] if result else []
        return fn

    ws.clear_cache()
    ws.PROVIDERS = {
        "duckduckgo": recorder("duckduckgo"),
        "google": recorder("google"),
        "wikipedia": recorder("wikipedia"),
        "stackexchange": recorder("stackexchange"),
    }
    try:
        ws.search("how to sort a list in python", provider="auto")
        check("stackexchange is tried first for code",
              calls[0] if calls else None, "stackexchange")
    finally:
        ws.PROVIDERS = original
        ws.clear_cache()


def test_provider_chain_resilience():
    print("auto chain resilience")
    original = ws.PROVIDERS
    ws.clear_cache()
    ws._DDG["blocked_until"] = 0.0

    def boom(q, l, t):
        raise RuntimeError("blocked")

    ws.PROVIDERS = {
        "duckduckgo_instant": boom,
        "bing": boom,
        "duckduckgo": boom,
        "google": boom,
        "wikipedia": lambda q, l, t: [{"title": "Fallback query", "url": "https://w.example/1",
                                       "snippet": "a fallback query is answered here",
                                       "provider": "wikipedia"}],
    }
    try:
        res = ws.search("fallback query", provider="auto")
        check("falls all the way through to wikipedia", res[0]["provider"], "wikipedia")
        check_true("last failure reported", "duckduckgo" in ws.last_error())
    finally:
        ws.PROVIDERS = original
        ws.clear_cache()
        ws._DDG["blocked_until"] = 0.0


def test_search_never_raises():
    print("search never raises")
    original = ws.PROVIDERS

    def explode(q, l, t):
        raise ValueError("kaboom")

    ws.clear_cache()
    ws.PROVIDERS = {"google": explode, "duckduckgo": boom, "wikipedia": boom} \
        if False else {"google": boom, "duckduckgo": boom, "wikipedia": boom}
    try:
        res = ws.search("anything", provider="auto")
        check("total failure -> empty list", res, [])
        check_true("error recorded", bool(ws.last_error()))
    finally:
        ws.PROVIDERS = original
        ws.clear_cache()


# ---------------------------------------------------------------------------
# HTTP retry
# ---------------------------------------------------------------------------


def test_http_retry():
    print("http retry / backoff")
    import urllib.request

    class Resp:
        status = 200

        class _H:
            @staticmethod
            def get_content_charset():
                return "utf-8"

        headers = _H()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"ok"

    state = {"n": 0}

    def flaky(req, timeout=None):
        state["n"] += 1
        if state["n"] == 1:
            raise OSError("temporary dns failure")
        return Resp()

    orig_open = ws.urllib.request.urlopen
    orig_sleep = ws.time.sleep
    ws.urllib.request.urlopen = flaky
    ws.time.sleep = lambda seconds: None
    try:
        status, body = ws._http("https://example.org/", attempts=2)
        check("temporary failure is retried", (status, body), (200, "ok"))
        check("two attempts were made", state["n"], 2)
    finally:
        ws.urllib.request.urlopen = orig_open
        ws.time.sleep = orig_sleep


def test_http_client_error_not_retried():
    print("http client errors are final")
    state = {"n": 0}

    def always_404(req, timeout=None):
        state["n"] += 1
        raise ws.urllib.error.HTTPError(
            "https://example.org/", 404, "Not Found", {}, None)

    orig_open = ws.urllib.request.urlopen
    ws.urllib.request.urlopen = always_404
    try:
        status, body = ws._http("https://example.org/", attempts=3)
        check("404 returned verbatim", status, 404)
        check("not retried", state["n"], 1)
    finally:
        ws.urllib.request.urlopen = orig_open


def test_bing_target():
    print("bing url unwrapping")
    import base64

    target = "https://en.wikipedia.org/wiki/Canberra"
    encoded = base64.urlsafe_b64encode(target.encode()).decode().rstrip("=")
    redirect = "https://www.bing.com/ck/a?!&&p=abc&u=a1" + encoded + "&ntb=1"
    check("ck/a redirect decoded", ws._bing_target(redirect), target)
    check("plain url kept", ws._bing_target("https://example.org/x#frag"),
          "https://example.org/x")
    check("bing plumbing dropped", ws._bing_target("https://www.bing.com/images"), "")
    check("relative junk dropped", ws._bing_target("/search?q=x"), "")


def test_bing_parser():
    print("bing parser")
    import base64

    target = "https://en.wikipedia.org/wiki/Canberra"
    encoded = base64.urlsafe_b64encode(target.encode()).decode().rstrip("=")
    markup = (
        '<ol id="b_results">'
        '<li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!&&u=a1'
        + encoded + '&ntb=1">Canberra - Wikipedia</a></h2>'
        '<p>Canberra is the capital city of Australia.</p></li>'
        '<li class="b_algo"><h2><a href="https://example.com/page">Example</a></h2>'
        '<p>An example snippet.</p></li>'
        '<li class="b_algo"><h2><a href="https://www.bing.com/search?q=more">More</a></h2></li>'
        "</ol>")
    parsed = ws._parse_bing(markup)
    check("two real results", len(parsed), 2)
    check("redirect resolved", parsed[0]["url"], target)
    check("provider tagged", parsed[0]["provider"], "bing")
    check("snippet kept", parsed[0]["snippet"],
          "Canberra is the capital city of Australia.")
    check("plain link kept", parsed[1]["url"], "https://example.com/page")
    check("a consent page parses to nothing",
          ws._parse_bing("<html><body>before you continue</body></html>"), [])


def test_bing_provider():
    print("bing provider (stubbed HTTP)")
    original = ws._http
    calls = []

    def fake_http(url, data=None, timeout=15.0, headers=None, attempts=2):
        calls.append((url, data, headers))
        return 200, ('<li class="b_algo"><h2><a href="https://example.org/a">A</a></h2>'
                     "<p>snippet a</p></li>")

    ws._http = fake_http
    ws.clear_cache()
    try:
        res = ws.search("canberra", limit=3, provider="bing")
        check("provider=bing works", res[0]["provider"], "bing")
        check_true("bing request used the browser headers",
                   calls and calls[0][2] and "Mozilla" in calls[0][2].get("User-Agent", ""))
        check_true("bing request hit bing.com/search", "bing.com/search" in calls[0][0])

        ws.clear_cache()
        ws._http = lambda *a, **k: (500, "oops")
        res = ws.search("canberra", provider="bing")
        check("HTTP 500 -> empty", res, [])
        check_true("error mentions bing", "bing" in ws.last_error())
    finally:
        ws._http = original
        ws.clear_cache()


if __name__ == "__main__":
    test_clean_snippet()
    test_refine_query()
    test_junk_filter()
    test_domain_dedupe()
    test_ranking()
    test_encyclopedic_preference()
    test_google_target()
    test_google_parser()
    test_google_provider()
    test_provider_order()
    test_stackexchange_provider()
    test_programming_queries_prefer_stackexchange()
    test_provider_chain_resilience()
    test_bing_target()
    test_bing_parser()
    test_bing_provider()
    test_http_retry()
    test_http_client_error_not_retried()
    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)
