"""
Optional, opt-in web lookup for local-gpt.

Everything here is offline by default and uses only the standard library. The
network is only touched when `search()` is called, and only ever for the
provider chain below. No import has side effects and no request is made unless
the caller explicitly asks for one.

Provider chain (`provider="auto"`):

    ordinary query:   DuckDuckGo  ->  Wikipedia  ->  Google
    encyclopedic:    Wikipedia   ->  DuckDuckGo ->  Google
    programming:      Stack Exchange -> DuckDuckGo -> Wikipedia -> Google

* DuckDuckGo (HTML endpoint, then the `lite` endpoint) is tried first for
  ordinary queries: it is fast and query-driven, but it rate-limits
  aggressively, so a cooldown is applied after a block.
* Wikipedia is the reliable fallback, and is tried *first* for encyclopedic
  questions ("who/what/when/where", "the capital of X"), where its article is
  usually the better answer anyway.
* Stack Exchange (the keyless Stack Overflow JSON API) is tried first for
  programming questions, which it answers with real voted content even while
  the scraped engines throttle this machine.
* Google is tried last with browser-like headers. It can answer with a consent
  or JavaScript page, so it degrades gracefully to nothing.
* Bing is available on request (`--web-provider bing`) but is deliberately not
  in the automatic chain: its scraped SERP is personalised and can return
  confidently irrelevant results from some networks.

All providers return a list of ``{"title", "url", "snippet", "provider"}` dicts.
`search()` never raises: on total failure it returns an empty list and
`last_error()` explains what happened.
"""

import base64
import html
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

# Wikipedia's API checks the user agent: a *spoofed browser* UA from an
# automated client is answered with HTTP 429 ("we suspect this request is
# automated"), while an honest client UA is served normally. So the API calls
# identify the project instead of pretending to be Chrome.
WIKI_USER_AGENT = "local-gpt/1.0 (offline assistant; python-urllib)"
# ...and it rate-limits by volume too, so requests are spaced out and a 429
# parks the provider for a while instead of hammering it.
WIKI_MIN_INTERVAL = 0.5
WIKI_COOLDOWN = 120.0
_WIKI = {"blocked_until": 0.0, "last_call": 0.0}
_WIKI_LOCK = threading.Lock()

# A fully browser-like header set for Google, which is picky about them.
_GOOGLE_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": ("text/html,application/xhtml+xml,application/xml;q=0.9,"
               "image/avif,image/webp,*/*;q=0.8"),
    "Accept-Language": "en-US,en;q=0.9",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-User": "?1",
    "Sec-Fetch-Dest": "document",
    "Upgrade-Insecure-Requests": "1",
    "Cache-Control": "no-cache",
}

CACHE_TTL = 600.0          # seconds a query stays cached
DDG_COOLDOWN = 300.0       # pause after DuckDuckGo blocks us
DDG_MIN_INTERVAL = 1.5     # seconds between two DuckDuckGo requests
HTTP_TIMEOUT = 15.0        # default per-request timeout
HTTP_ATTEMPTS = 2          # total tries (1 retry) on a transient failure
HTTP_BACKOFF = 0.6         # seconds, multiplied by the attempt number

_CACHE = {}
_LAST_ERROR = {"text": ""}
_DDG = {"blocked_until": 0.0, "last_call": 0.0}


def last_error():
    """Human-readable description of the most recent provider failure (or "")."""
    return _LAST_ERROR["text"]


def clear_cache():
    _CACHE.clear()
    _WIKI["blocked_until"] = 0.0
    _WIKI["last_call"] = 0.0


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _http(url, data=None, timeout=HTTP_TIMEOUT, headers=None, attempts=HTTP_ATTEMPTS):
    """GET/POST a URL and return (status, text).

    Retries transient network failures with a small linear backoff. HTTP client
    errors (4xx) are returned as-is; 5xx (and 202) are retried, then returned.
    429 is treated as final (rate-limits only get worse on retry). A final
    network failure re-raises so the caller can record why.
    """
    merged = {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"}
    if headers:
        merged.update(headers)
    if data is not None and "Content-Type" not in merged:
        merged["Content-Type"] = "application/x-www-form-urlencoded"
    req = urllib.request.Request(url, data=data, headers=merged)

    last_exc = None
    last_status = 0
    last_body = ""
    tries = max(1, int(attempts))
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                charset = resp.headers.get_content_charset() or "utf-8"
                return resp.status, resp.read().decode(charset, "replace")
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")
            except Exception:
                pass
            last_exc, last_status, last_body = exc, exc.code, body
            # A definite client error is final - do not retry it. 202 is
            # DuckDuckGo's rate-limit signal; retrying it would fire a second
            # request straight into an active throttle.
            if exc.code < 500:
                return exc.code, body
        except Exception as exc:  # URLError, socket.timeout, OSError, ...
            last_exc, last_status, last_body = exc, 0, ""
        if attempt + 1 < tries:
            time.sleep(HTTP_BACKOFF * (attempt + 1))
    if last_status:
        return last_status, last_body
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("request failed")


# ---------------------------------------------------------------------------
# small text helpers
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_ELLIPSIS_RE = re.compile(r"(?:\s*(?:\.\.\.|\u2026))+\s*$")
_READ_MORE_RE = re.compile(r"\s*(?:Read more|More)\s*$", re.IGNORECASE)


def _strip_html(text):
    return _WS_RE.sub(" ", html.unescape(_TAG_RE.sub("", text or ""))).strip()


def _trim(text, limit):
    """Shorten to <= limit characters, preferring a sentence/word boundary."""
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for sep in (". ", "! ", "? "):
        pos = cut.rfind(sep)
        if pos >= limit * 0.55:
            return cut[: pos + 1].strip()
    pos = cut.rfind(" ")
    return (cut[:pos] if pos > 0 else cut).strip() + "..."


def _clean_snippet(text, limit=320):
    """De-tag, unescape, collapse whitespace and trim snippet junk."""
    text = _strip_html(text)
    text = _ELLIPSIS_RE.sub("", text).strip()
    text = _READ_MORE_RE.sub("", text).strip()
    return _trim(text, limit)


def _unredirect(href):
    """Turn a DuckDuckGo redirect (//duckduckgo.com/l/?uddg=...) into its target."""
    href = html.unescape(href or "")
    if "uddg=" in href:
        query = urllib.parse.urlparse(href if "//" not in href[:2] else "https:" + href).query
        params = urllib.parse.parse_qs(query)
        if params.get("uddg"):
            return params["uddg"][0]
    if href.startswith("//"):
        return "https:" + href
    return href


def _host_of(url):
    """The bare host of a URL, lowercased and without a leading `www.`."""
    try:
        host = urllib.parse.urlparse((url or "").strip()).netloc.lower()
    except Exception:
        return ""
    if host.startswith("www."):
        host = host[4:]
    return host


def _dedupe(results):
    """Collapse results that point at the same URL (ignoring a trailing slash)."""
    seen, out = set(), []
    for r in results:
        url = (r.get("url") or "").strip()
        key = url.rstrip("/").lower()
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        if r.get("title") or r.get("snippet"):
            out.append(r)
    return out


# --- result quality --------------------------------------------------------

# Hosts/paths that are Google plumbing rather than answers.
_JUNK_URL_MARKERS = (
    "googleadservices.", "googlesyndication.", "/aclk?", "google.com/aclk",
    "/search?", "accounts.google.com", "policies.google.com",
    "support.google.com/websearch", "webcache.googleusercontent.com",
    "translate.google.", "maps.google.", "www.google.com/preferences",
)
_JUNK_TITLES = frozenset({
    "", "more results", "images", "videos", "news", "shopping", "maps",
    "books", "flights", "sign in", "settings", "privacy", "terms",
    "next", "previous",
})


def _is_junk(result):
    """True when a result is search plumbing, not an answer.

    Surfaced junk (sponsored links, google/internal pages, navigation pages,
    empty records) is dropped before ranking so it never reaches the answer
    block. Call sites use `if not _is_junk(r)` to keep only real results.
    """
    url = (result.get("url") or "").strip()
    title = (result.get("title") or "").strip().lower()
    if not url or url.startswith("/"):
        return True
    low = url.lower()
    if _is_google_host(_host_of(url)):
        return True
    if any(marker in low for marker in _JUNK_URL_MARKERS):
        return True
    if not title and not (result.get("snippet") or "").strip():
        return True
    if title in _JUNK_TITLES or title.endswith(("sign in", "settings")):
        return True
    return False


_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "the", "a", "an", "of", "for", "to", "in", "on", "and", "or", "is", "are",
    "was", "were", "be", "been", "being", "by", "from", "with", "about",
    "into", "at", "as", "do", "does", "did", "can", "could", "will", "would",
    "should", "that", "this", "these", "those", "it", "its", "who", "whom",
    "whose", "what", "when", "where", "which", "why", "how", "search",
    "google", "bing", "look", "up", "find", "tell", "me", "please", "info",
    "information", "web", "internet", "online",
})


def _content_words(text):
    """Significant lowercase words in `text` (used for ranking and refine)."""
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
            if len(w) > 1 and w not in _STOPWORDS]


def _word_hit(word, token):
    """True when `token` is `word` or a common inflection of it.

    Prefix-tolerant from 4 letters on, so "pancake"/"pancakes", "bake"/"baked"
    and "make"/"making" all count as the same word.
    """
    if word == token:
        return True
    if len(word) >= 4 and len(token) >= 4:
        return token.startswith(word) or word.startswith(token)
    return False


# Tiny whitelist of words that may sit between a query's content words without
# changing its meaning: "capital city of australia" still answers "the capital
# of australia". "punishment" is deliberately NOT here, so the article "Capital
# punishment in Australia" never wins that query.
_PHRASE_FILLERS = frozenset({"city"})


def _phrase_match(words, text):
    """True when `words` appear in `text` in order with only stopwords or the
    tiny filler whitelist between them. Anything may precede the first word;
    the gap rule applies between consecutive words."""
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    i = 0
    first = True
    for w in words:
        found = False
        while i < len(toks):
            t = toks[i]
            i += 1
            if t == w:
                found = True
                break
            if first:
                continue            # anything may lead up to the first word
            if t in _STOPWORDS or t in _PHRASE_FILLERS:
                continue
            return False            # content word the query never asked for
        first = False
        if not found:
            return False
    return True


def _rank(query, results):
    """Stable re-rank by overlap between the query and title+snippet.

    Title matches count double, so a page that names the thing in its title
    outranks a page that only mentions it in the body. On top of that, a query
    whose content words appear *in order* in a result gets a bonus: "the
    capital of australia" matches a snippet saying "capital of Australia" but
    NOT the title "Capital punishment in Australia", so the wrong but
    plausibly-worded page stops winning. Ties keep their original provider
    order (Python's sort is stable).

    The in-order check is the same one `_phrase_match` uses: only stopwords
    and the tiny filler whitelist may sit between the query's words. Wikipedia
    hands out snippets that start *after* the title ("is the capital city of
    Australia..."), so a check that tolerated only punctuation between the
    words would miss the very page that answers the question.
    """
    words = _content_words(query)
    if not words:
        return list(results)

    qset = set(words)

    def score(result):
        title = (result.get("title") or "").lower()
        body = (title + " " + (result.get("snippet") or "")).lower()
        title_words = set(re.findall(r"[a-z0-9]+", title))
        body_words = set(re.findall(r"[a-z0-9]+", body))
        base = (2.0 * len(qset & title_words) +
                len(qset & body_words)) / float(len(qset))
        # A title that adds words the question never asked for is about
        # something else: "Capital punishment in Australia" is not the answer
        # to "the capital of australia".
        extra = sum(1 for t in title_words
                    if t not in qset and t not in _STOPWORDS)
        seq_bonus = 0.0
        if len(words) >= 2:
            if _phrase_match(words, title):
                seq_bonus = 4.0
            elif _phrase_match(words, body):
                seq_bonus = 2.5
        return base + seq_bonus - 0.5 * extra

    return sorted(results, key=score, reverse=True)


def _dedupe_domains(results, max_per_domain=2):
    """Keep the best few results per host so one site cannot fill the page."""
    out, counts = [], {}
    for r in results:
        host = _host_of(r.get("url", ""))
        if host:
            if counts.get(host, 0) >= max_per_domain:
                continue
            counts[host] = counts.get(host, 0) + 1
        out.append(r)
    return out


# ---------------------------------------------------------------------------
# provider: DuckDuckGo (HTML, then lite)
# ---------------------------------------------------------------------------


def _parse_ddg_html(body):
    results = []
    for block in re.split(r'<div class="result results_links', body)[1:]:
        m = re.search(r'<a\b([^>]*result__a[^>]*)>(.*?)</a>', block, re.S)
        if not m:
            continue
        href = re.search(r'href="([^"]+)"', m.group(1))
        if not href:
            continue
        sm = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', block, re.S)
        results.append({"title": _strip_html(m.group(2)),
                        "url": _unredirect(href.group(1)),
                        "snippet": _clean_snippet(sm.group(1)) if sm else "",
                        "provider": "duckduckgo"})
    return results


def _parse_ddg_lite(body):
    """Parse the `lite` results page.

    Its markup has changed shape over the years (the `result-link` class can sit
    on the anchor or on the wrapping cell), so match the anchor attributes and
    also peek just before the anchor, then pair snippets by order.
    """
    results = []
    for m in re.finditer(r"<a\b([^>]*)>(.*?)</a>", body, re.S | re.I):
        attrs, text = m.group(1), m.group(2)
        near = body[max(0, m.start() - 48): m.start()]
        if "result-link" not in attrs and "result-link" not in near:
            continue
        href = re.search(r"""href=["']([^"']+)["']""", attrs, re.I)
        if not href:
            continue
        results.append({"title": _strip_html(text),
                        "url": _unredirect(href.group(1)),
                        "snippet": "",
                        "provider": "duckduckgo"})
    snippets = re.findall(r"result-snippet[^>]*>(.*?)(?:</td>|</a>)", body, re.S | re.I)
    for i, snip in enumerate(snippets):
        if i < len(results):
            results[i]["snippet"] = _clean_snippet(snip)
    return results


def _duckduckgo(query, limit, timeout):
    now = time.time()
    if now < _DDG["blocked_until"]:
        raise RuntimeError("duckduckgo cooling down after a rate limit")
    if now - _DDG["last_call"] < DDG_MIN_INTERVAL:
        time.sleep(DDG_MIN_INTERVAL - (now - _DDG["last_call"]))
    _DDG["last_call"] = time.time()

    data = urllib.parse.urlencode({"q": query, "b": ""}).encode()
    status, body = _http("https://html.duckduckgo.com/html/", data=data, timeout=timeout)
    if status == 202:
        _DDG["blocked_until"] = time.time() + DDG_COOLDOWN
        raise RuntimeError("duckduckgo rate limited (HTTP 202)")
    results = _parse_ddg_html(body) if status == 200 else []
    if not results:
        # `lite` occasionally differs; try it once before giving up.
        status, body = _http("https://lite.duckduckgo.com/lite/?q="
                             + urllib.parse.quote(query), timeout=timeout)
        if status == 202:
            _DDG["blocked_until"] = time.time() + DDG_COOLDOWN
        results = _parse_ddg_lite(body) if status == 200 else []
    if not results:
        # A legitimately empty SERP (or a page shape the parser does not know)
        # must NOT arm the 5-minute cooldown - that only blocks this query and
        # every one after it for no reason. Only a real 202 does.
        raise RuntimeError("duckduckgo returned no parseable results")
    return results[:limit]


# ---------------------------------------------------------------------------
# provider: Stack Exchange
# ---------------------------------------------------------------------------

# The assistant is mostly asked programming questions, and the Stack Exchange
# API answers them with real, voted, human answers. It needs no key, it is
# JSON rather than scraped HTML, and it keeps working when the search engines
# throttle this machine - which they do often enough to matter.
#
# The API takes one site per call, so the biggest programming site is used.
_STACKEXCHANGE_SITE = "stackoverflow"


def _strip_se_html(text):
    """Plain text from a Stack Exchange HTML fragment (drops code blocks)."""
    if not text:
        return ""
    cleaned = re.sub(r"<pre>.*?</pre>", " ", text, flags=re.S | re.I)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _stackexchange(query, limit, timeout):
    """Search Stack Overflow for programming questions and their answers."""
    url = ("https://api.stackexchange.com/2.3/search/advanced"
           "?order=desc&sort=relevance&filter=withbody&pagesize=%d&q=%s"
           "&site=%s" % (max(1, min(limit, 10)),
                         urllib.parse.quote(query), _STACKEXCHANGE_SITE))
    status, body = _http(url, timeout=timeout)
    if status != 200:
        raise RuntimeError("stackexchange returned HTTP %s" % status)
    try:
        data = json.loads(body)
    except ValueError:
        return []
    results = []
    for item in (data.get("items") or []):
        title = _strip_se_html(item.get("title") or "")
        link = (item.get("link") or "").strip()
        if not title or not link:
            continue
        snippet = _clean_snippet(_strip_se_html(item.get("body") or ""), 320)
        results.append({
            "title": title,
            "url": link,
            "snippet": snippet,
            "provider": "stackexchange",
        })
    return results[:limit]


# ---------------------------------------------------------------------------
# provider: Google
# ---------------------------------------------------------------------------

_GOOGLE_LINK_RE = re.compile(r"<a\b([^>]*)>(.*?)</a>", re.S | re.I)
_GOOGLE_H3_RE = re.compile(r"<h3[^>]*>(.*?)</h3>", re.S | re.I)
_GOOGLE_SNIPPET_RE = re.compile(
    r"<(?:div|span)[^>]*class=\"[^\"]*"
    r"(?:VwiC3b|VwiSDf|aCOpRe|IsZaa|lEBKkf|s3v9rd|hgKElc|MUxGbd)"
    r"[^\"]*\"[^>]*>(.*?)</(?:div|span)>",
    re.S | re.I,
)


def _is_google_host(host):
    return (host == "google.com" or host.startswith("google.")
            or host.endswith(".google.com") or host == "gstatic.com"
            or host.endswith(".gstatic.com"))


def _google_target(href):
    """Resolve a Google result href to a real URL, or "" if it is plumbing."""
    href = html.unescape(href or "").strip()
    if not href:
        return ""
    low = href.lower()
    if low.startswith(("/search?", "/preferences", "/advanced_search")):
        return ""
    if low.startswith("/url?") or "google.com/url?" in low:
        absolute = href if href.startswith("http") else "https://www.google.com" + href
        params = urllib.parse.parse_qs(urllib.parse.urlparse(absolute).query)
        href = (params.get("q") or params.get("url") or [""])[0]
        if not href:
            return ""
    if href.startswith("//"):
        href = "https:" + href
    if not href.lower().startswith(("http://", "https://")):
        return ""          # relative/internal link: redirect-only junk
    if _is_google_host(_host_of(href)):
        return ""
    return href.split("#", 1)[0].strip()


def _parse_google(body):
    """Best-effort parse of a Google SERP into title/url/snippet records."""
    results, seen = [], set()
    for m in _GOOGLE_LINK_RE.finditer(body or ""):
        attrs, inner = m.group(1), m.group(2)
        h3 = _GOOGLE_H3_RE.search(inner)
        if not h3:
            continue
        title = _clean_snippet(h3.group(1), 200)
        if not title:
            continue
        href = re.search(r"""href=["']([^"']+)["']""", attrs, re.I)
        if not href:
            continue
        url = _google_target(href.group(1))
        if not url:
            continue
        key = url.rstrip("/").lower()
        if key in seen:
            continue
        seen.add(key)
        snippet = ""
        window = (body or "")[m.end(): m.end() + 1200]
        sm = _GOOGLE_SNIPPET_RE.search(window)
        if sm:
            snippet = _clean_snippet(sm.group(1))
        results.append({"title": title, "url": url, "snippet": snippet,
                        "provider": "google"})
    return results


def _google(query, limit, timeout):
    params = urllib.parse.urlencode({
        "q": query,
        "num": str(max(10, min(20, int(limit) * 4))),
        "hl": "en",
    })
    status, body = _http("https://www.google.com/search?" + params,
                         timeout=timeout, headers=_GOOGLE_HEADERS)
    if status != 200:
        raise RuntimeError("google returned HTTP %s" % status)
    results = [r for r in _parse_google(body) if not _is_junk(r)]
    if not results:
        raise RuntimeError("google returned no parseable results (consent/JS page?)")
    return results[:limit]


# ---------------------------------------------------------------------------
# provider: Bing
# ---------------------------------------------------------------------------

_BING_BLOCK_RE = re.compile(r'<li class="b_algo"', re.I)
_BING_LINK_RE = re.compile(r'<h2[^>]*>\s*<a\b([^>]*)>(.*?)</a>', re.S | re.I)
_BING_HREF_RE = re.compile(r'href="([^"]+)"', re.I)


def _bing_target(href):
    """Resolve a Bing result href to a real URL, or "" for plumbing.

    Bing wraps every result in ``https://www.bing.com/ck/a?...&u=a1<base64>``;
    the target is the urlsafe-base64 of the real URL after the ``a1`` prefix.
    """
    href = html.unescape(href or "").strip()
    if not href:
        return ""
    absolute = href if href.startswith(("http://", "https://")) else "https://www.bing.com" + href
    host = _host_of(absolute)
    if host.endswith("bing.com") and "/ck/a" in absolute:
        params = urllib.parse.parse_qs(urllib.parse.urlparse(absolute).query)
        encoded = (params.get("u") or [""])[0]
        if not encoded.startswith("a1"):
            return ""
        encoded = encoded[2:]
        padded = encoded + "=" * (-len(encoded) % 4)
        try:
            target = base64.urlsafe_b64decode(padded.encode()).decode("utf-8", "replace")
        except Exception:
            return ""
        return target if target.lower().startswith(("http://", "https://")) else ""
    if host.endswith("bing.com") or _is_google_host(host):
        return ""
    if not href.lower().startswith(("http://", "https://")):
        return ""
    return href.split("#", 1)[0].strip()


def _parse_bing(body):
    """Best-effort parse of a Bing SERP into title/url/snippet records."""
    results = []
    for block in _BING_BLOCK_RE.split(body or "")[1:]:
        link = _BING_LINK_RE.search(block)
        if not link:
            continue
        href = _BING_HREF_RE.search(link.group(1))
        if not href:
            continue
        title = _clean_snippet(link.group(2), 200)
        url = _bing_target(href.group(1))
        if not title or not url:
            continue
        snippet = ""
        sm = re.search(r"<p[^>]*>(.*?)</p>", block, re.S | re.I)
        if sm:
            snippet = _clean_snippet(sm.group(1))
        results.append({"title": title, "url": url, "snippet": snippet,
                        "provider": "bing"})
    return results


def _bing(query, limit, timeout):
    params = urllib.parse.urlencode({"q": query, "count": str(max(10, int(limit) * 3)),
                                    "setlang": "en"})
    status, body = _http("https://www.bing.com/search?" + params,
                         timeout=timeout, headers=_GOOGLE_HEADERS)
    if status != 200:
        raise RuntimeError("bing returned HTTP %s" % status)
    results = [r for r in _parse_bing(body) if not _is_junk(r)]
    if not results:
        raise RuntimeError("bing returned no parseable results")
    return results[:limit]


# ---------------------------------------------------------------------------
# provider: Wikipedia
# ---------------------------------------------------------------------------


def _wiki_request(url, timeout):
    """One Wikipedia API request: spaced out, with an honest UA and a cooldown.

    Returns (status, body) like `_http`. Raises while the provider is cooling
    down after a 429, so the provider chain moves on instead of hammering it.
    """
    with _WIKI_LOCK:
        now = time.time()
        if now < _WIKI["blocked_until"]:
            raise RuntimeError("wikipedia cooling down after a rate limit")
        wait = WIKI_MIN_INTERVAL - (now - _WIKI["last_call"])
        # Reserve this slot now; the lock is not held during the request.
        _WIKI["last_call"] = now + max(0.0, wait)
    if wait > 0:
        time.sleep(wait)
    status, body = _http(url, timeout=timeout,
                         headers={"User-Agent": WIKI_USER_AGENT})
    if status == 429:
        _WIKI["blocked_until"] = time.time() + WIKI_COOLDOWN
    return status, body


def _wiki_summary(title, timeout):
    url = ("https://en.wikipedia.org/api/rest_v1/page/summary/"
           + urllib.parse.quote(title.replace(" ", "_")))
    status, body = _wiki_request(url, timeout)
    if status != 200:
        return {}
    try:
        data = json.loads(body)
    except ValueError:
        return {}
    return {
        "extract": data.get("extract") or "",
        "url": (data.get("content_urls", {}).get("desktop", {}) or {}).get("page")
        or "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
    }


# Verbs that only say *what was asked* rather than *what about*: "who wrote
# hamlet" is a question about hamlet, not about writing.
_TITLE_NOISE = frozenset({
    "wrote", "written", "born", "died", "created", "invented",
    "discovered", "directed", "founded", "happened", "known", "called",
    "uses", "used", "made", "say", "said", "tells", "told",
})


def _wikipedia(query, limit, timeout, strict=False):
    # Ask for more hits than we need. Wikipedia's own ordering shifts from
    # call to call, so the page that actually answers the question ("Canberra"
    # for "the capital of australia") is sometimes fourth or fifth in the
    # list. Ranking a wider pool costs one request and makes the choice far
    # less dependent on where the provider happened to put it.
    api = ("https://en.wikipedia.org/w/api.php?action=query&list=search"
           "&format=json&srlimit=" + str(max(1, limit, 8)) + "&srsearch="
           + urllib.parse.quote(query))
    status, body = _wiki_request(api, timeout)
    if status != 200:
        raise RuntimeError("wikipedia search returned HTTP %s" % status)
    try:
        hits = json.loads(body).get("query", {}).get("search", [])
    except ValueError:
        hits = []
    results = []
    for hit in hits:
        title = hit.get("title", "")
        results.append({
            "title": title,
            "url": "https://en.wikipedia.org/wiki/"
                   + urllib.parse.quote(title.replace(" ", "_")),
            "snippet": _clean_snippet(hit.get("snippet", "")),
            "provider": "wikipedia",
        })
    if results:
        # Relevance-order first so the most promising hits are read first.
        try:
            ordered = _rank(query, results)[:3]
        except Exception:
            ordered = results[:3]
        raw_words = _content_words(query)
        head = raw_words[-1] if raw_words else ""
        # The subject of the question: its content words minus the verb that
        # only says what was asked ("who *wrote* hamlet" is about hamlet).
        subject = {w for w in raw_words if w not in _TITLE_NOISE}

        def exact_title(hit):
            """True when the article is literally *about* the subject.

            The title has to match the query's content words exactly and must
            not carry a disambiguator: "Ada Lovelace" is the article about Ada
            Lovelace, while "Ada Lovelace (microarchitecture)" and "Ada
            Lovelace Day" are about other things that share her name.
            """
            title = (hit.get("title") or "")
            if "(" in title:
                return False
            toks = {t for t in re.findall(r"[a-z0-9]+", title.lower())
                    if t not in _STOPWORDS}
            return bool(subject) and toks == subject

        def score_intro(hit, extract):
            """Score one candidate; returns (score, coverage).

            `coverage` is the share of the query's content words the
            introduction actually mentions, and is kept separately because a
            high score can come from a title match alone: the article
            "Python (programming language)" scores well for "list vs tuple in
            python" without saying anything about lists or tuples.
            """
            tokens = re.findall(r"[a-z0-9]+", extract.lower())
            covered = (sum(1 for w in raw_words
                           if any(_word_hit(w, tok) for tok in tokens))
                       if raw_words else 0)
            coverage = covered / float(len(raw_words)) if raw_words else 0.0
            phrase = (3.0 if len(raw_words) >= 2 and _phrase_match(raw_words, extract)
                      else 0.0)
            title_tokens = re.findall(r"[a-z0-9]+", (hit.get("title") or "").lower())
            title_hits = sum(1 for w in raw_words
                             if any(_word_hit(w, tok) for tok in title_tokens))
            extra = sum(1 for tok in set(title_tokens)
                        if tok not in _STOPWORDS
                        and not any(_word_hit(w, tok) for w in raw_words))
            # An article whose base title IS the query's head noun ("what is
            # godot" -> "Godot (game engine)", not "Waiting for Godot") wins
            # big, even when a page that merely contains the word scores
            # cheaper on the "extra" penalty above.
            base = re.sub(r"\s*\([^)]*\)\s*$", "", (hit.get("title") or "")).strip().lower()
            head_bonus = 2.0 if (head and _word_hit(head, base)) else 0.0
            # The article *about* the subject beats an article that merely
            # repeats the phrase: "Ada Lovelace" is the answer to "who was
            # ada lovelace", while "Ada Lovelace Day" only mentions it. A
            # title that is exactly the subject earns a big bonus, and every
            # word the title adds on top of the subject costs a little more
            # than it used to.
            exact = 3.0 if exact_title(hit) else 0.0
            return (coverage + phrase + 0.25 * title_hits - 0.35 * extra
                    + head_bonus + exact), coverage

        picked, best_score, picked_exact = None, -1.0, False
        picked_coverage = 0.0
        # The provider's top hit is often the wrong page ("the capital of
        # australia" -> "Capital punishment in Australia"), so read at most the
        # three best-ranked introductions and keep the one that actually
        # answers the question. `timeout` is capped so a slow article never
        # stalls the whole reply.
        #
        # The introductions are fetched together: read one after another they
        # cost two or three seconds each, which is most of the reply's
        # waiting time.
        def _fetch(hit):
            try:
                summary = _wiki_summary(hit["title"], min(timeout, 8.0))
            except Exception:
                summary = {}
            return hit, summary or {}, (summary or {}).get("extract") or ""

        candidates = ordered[:3]
        if candidates:
            with ThreadPoolExecutor(max_workers=min(4, len(candidates))) as pool:
                fetched = list(pool.map(_fetch, candidates))
        else:
            fetched = []

        for hit, summary, extract in fetched:
            if not extract:
                continue
            try:
                score, coverage = score_intro(hit, extract)
                exact = exact_title(hit)
                # An article whose title *is* the subject always wins: its
                # introduction may be phrased oddly ("Augusta Ada King,
                # Countess of Lovelace...") and still be the right page, while
                # a page that merely repeats the phrase is not.
                if ((exact and not picked_exact)
                        or (exact == picked_exact and score > best_score)):
                    best_score = score
                    picked = (hit, extract, summary.get("url"))
                    picked_exact = exact
                    picked_coverage = coverage
            except Exception:
                continue
        # Compound-noun questions ("what is a banana smoothie?") are often
        # answered by the page for their head noun ("Smoothie"), which the
        # provider's search may fail to surface. When nothing strong was found,
        # make one targeted guess at that page.
        if raw_words and not picked_exact:
            best_title = (picked[0].get("title") or "").lower() if picked else ""
            need_guess = (
                best_score < 1.0
                or not any(_word_hit(raw_words[-1], tok)
                           for tok in re.findall(r"[a-z0-9]+", best_title))
            )
            if need_guess and len(raw_words[-1]) >= 4:
                if not any(g.get("title", "").lower() == raw_words[-1] for g in ordered):
                    try:
                        summary = _wiki_summary(head, min(timeout, 8.0))
                        extract = (summary or {}).get("extract") or ""
                        if extract:
                            guess = {
                                "title": head.capitalize(),
                                "url": summary.get("url") or "",
                                "snippet": "",
                                "provider": "wikipedia",
                            }
                            score, coverage = score_intro(guess, extract)
                            if score >= best_score:
                                best_score = score
                                picked = (guess, extract, summary.get("url"))
                                picked_coverage = coverage
                    except Exception:
                        pass
        if picked:
            hit, extract, summary_url = picked
            results = [hit] + [r for r in results if r is not hit]
            if extract:
                hit["snippet"] = _clean_snippet(extract, 400)
            if summary_url:
                hit["url"] = summary_url
            # In auto mode a weak pick (best_score well under a strong match)
            # is dropped so the chain falls through to DuckDuckGo instead of
            # confidently serving an off-topic article. Good direct answers
            # score ~3 (head-noun or phrase bonus); off-topic ones stay low.
            #
            # A pick also has to talk about what was asked: the article
            # "Python (programming language)" is about Python, not about the
            # difference between a list and a tuple, so it never gets to
            # answer a comparison.
            if strict and (best_score < 1.25 or picked_coverage < 0.5):
                results = []
        elif strict:
            results = []
    return results[:limit]


PROVIDERS = {
    "duckduckgo": _duckduckgo,
    "google": _google,
    "bing": _bing,
    "wikipedia": _wikipedia,
    "stackexchange": _stackexchange,
}
_ALIASES = {
    "ddg": "duckduckgo", "duck": "duckduckgo", "duckduckgo": "duckduckgo",
    "g": "google", "goog": "google", "google": "google",
    "b": "bing", "bing": "bing", "ms": "bing",
    "wiki": "wikipedia", "wikipedia": "wikipedia", "simple": "wikipedia",
    "so": "stackexchange", "stackexchange": "stackexchange",
    "stack": "stackexchange", "stackoverflow": "stackexchange",
}


# ---------------------------------------------------------------------------
# query handling
# ---------------------------------------------------------------------------

_REFINE_LEAD_RE = re.compile(
    r"^\s*(?:please\s+|hey\s+|ok(?:ay)?\s+|can\s+you\s+|could\s+you\s+)*"
    r"(?:"
    r"search(?:\s+(?:the\s+)?(?:web|internet|online))?(?:\s+for)?|"
    r"google|bing|"
    r"look\s+up|"
    r"find(?:\s+me)?(?:\s+(?:info\s+on|information\s+on|out\s+about))?|"
    r"tell\s+me\s+about|"
    r"explain|describe|summari[sz]e|define"
    r")[\s:,\-]*",
    re.IGNORECASE,
)
# "what is the difference between a list and a tuple" is really a request for
# "list vs tuple". The comparison form is what search engines answer well; the
# long form sends them looking for an article about differences.
_COMPARISON_QUERY_RE = re.compile(
    r"^(?:what(?:'|’)?s?\s+|what\s+is\s+|what\s+are\s+)?(?:the\s+)?"
    r"difference\s+between\s+(.+?)\s+and\s+(.+?)\s*\??$",
    re.IGNORECASE,
)
_TRAILING_CUE_RE = re.compile(
    r"\s+(?:on\s+the\s+(?:web|internet)|online|on\s+the\s+internet|"
    r"on\s+the\s+web)\s*$",
    re.IGNORECASE,
)
_LEAD_FOR_RE = re.compile(r"^\s*for\s+", re.IGNORECASE)
_ENCYCLOPEDIC_RE = re.compile(r"^\s*(who|whose|whom|what|when|where)\b", re.IGNORECASE)
# "the capital of australia" is just as encyclopedic as "what is the capital of
# australia", but it does not start with a question word. Wikipedia answers it
# directly, so it should not wait behind a general search engine.
_ATTRIBUTE_QUERY_RE = re.compile(
    r"^\s*(?:the\s+)?(?:capital(?:\s+city)?|population|president|"
    r"prime\s+minister|language|currency|official\s+language)\s+of\b",
    re.IGNORECASE,
)


def _refine_query(query):
    """Strip filler/command words before a search, without breaking short ones.

    "search the web for the capital of France" -> "the capital of France". A
    query that would be emptied by refinement is returned unchanged.
    """
    q = (query or "").strip()
    if not q:
        return q
    refined = _REFINE_LEAD_RE.sub("", q).strip()
    refined = _LEAD_FOR_RE.sub("", refined).strip()
    refined = _TRAILING_CUE_RE.sub("", refined)
    # Drop glitch tails like "godot=i" or "godot=?" before searching.
    refined = re.sub(r"\s*=[a-z?]{0,2}\s*$", "", refined, flags=re.IGNORECASE).strip(" ?.!,-:")
    # "difference between X and Y" -> "X vs Y": the comparison form is what
    # search engines actually answer, and it stops the engine from returning
    # an article about one of the two things instead of the difference.
    m = _COMPARISON_QUERY_RE.match(refined)
    if m:
        left = re.sub(r"^(?:the|a|an)\s+", "", m.group(1).strip())
        right = re.sub(r"^(?:the|a|an)\s+", "", m.group(2).strip())
        if left and right:
            refined = f"{left} vs {right}"
    return refined or q


def _prefers_wikipedia(query):
    """True for encyclopedic who/what/when/where-style questions."""
    q = (query or "").strip()
    return bool(_ENCYCLOPEDIC_RE.match(q) or _ATTRIBUTE_QUERY_RE.match(q))


# Programming questions are answered better by Stack Overflow than by a search
# engine, and its API is not rate-limited like the scraped endpoints.
_PROGRAMMING_RE = re.compile(
    r"\b(?:python|javascript|typescript|java|c\+\+|c#|golang|rust|ruby|php|"
    r"swift|kotlin|sql|bash|shell|html|css|react|vue|node|npm|django|flask|"
    r"pandas|numpy|git|docker|kubernetes|linux|nginx|apache|postgres|mysql|"
    r"sqlite|redis|regex|json|xml|yaml|api|ide|exception|traceback|"
    r"stack\s?trace|segmentation\s+fault|null\s?pointer|"
    r"compiler|interpreter|dependency|package|module|class|method|function|"
    r"decorator|generator|iterator|async|await|thread|mutex|"
    r"list|dict|array|tuple|hash|map|set|pointer|recursion)\b|"
    r"\b(?:code|program|script|algorithm|complexity|big\s?o)\b",
    re.IGNORECASE,
)


def _looks_programming(query):
    """True when the query is about programming."""
    return bool(_PROGRAMMING_RE.search(query or ""))


# Whitelisted shorthand/initialisms a web search would never understand on its
# own. Deliberately tiny: only unambiguous, well-known pairings.
_SHORTHAND_EXPANSIONS = (
    (re.compile(r"\bgd\s+script\b", re.IGNORECASE), "GDScript"),
)


def _expand_shorthand(text):
    """Replace known shorthand in a lookup with its full term."""
    t = (text or "").strip()
    if not t:
        return t
    for rx, repl in _SHORTHAND_EXPANSIONS:
        t = rx.sub(repl, t)
    return t


def search(query, limit=4, provider="auto", timeout=15.0):
    """Look a query up online. Returns a list of {title,url,snippet,provider}.

    Never raises: on total failure the list is empty and `last_error()` explains
    what went wrong. Results are cached for CACHE_TTL seconds.
    """
    query = (query or "").strip()
    if not query:
        return []
    refined = _refine_query(query)
    lookup = _expand_shorthand(refined)

    # Cache on what is actually sent to the network, not the raw phrasing:
    # "cats" and "search the web for cats" refine to the same lookup.
    key = (lookup.lower(), int(limit), provider)
    cached = _CACHE.get(key)
    if cached and time.time() - cached[0] < CACHE_TTL:
        return [dict(r) for r in cached[1]]

    if provider in (None, "", "auto"):
        if _prefers_wikipedia(refined) and lookup == refined:
            order = ["wikipedia", "duckduckgo", "google"]
        elif _looks_programming(refined):
            # A programming question is answered best by Stack Overflow, whose
            # API is not throttled the way the scraped search engines are.
            order = ["stackexchange", "duckduckgo", "wikipedia", "google"]
        else:
            # Google's consent wall makes it the slowest provider; try it last
            # so ordinary how-to/fact queries do not stall on it. A rewritten
            # query (lookup != refined, e.g. an abbreviation we expanded) goes
            # to the general engine first: Wikipedia often has no article for
            # the exact term ("GDScript" just redirects to Godot).
            order = ["duckduckgo", "wikipedia", "google"]
    else:
        name = _ALIASES.get(str(provider).lower())
        if name is None:
            _LAST_ERROR["text"] = "unknown provider %r" % (provider,)
            return []
        order = [name]

    _LAST_ERROR["text"] = ""
    results = []
    used_provider = None
    for name in order:
        func = PROVIDERS.get(name)
        if func is None:
            continue
        try:
            if name == "wikipedia" and provider in (None, "", "auto") and func is _wikipedia:
                # Auto mode: reject weak picks so the chain can try DuckDuckGo.
                found = _wikipedia(lookup, limit, timeout, strict=True)
            else:
                found = func(lookup, limit, timeout)
        except Exception as exc:
            _LAST_ERROR["text"] = "%s: %s" % (name, exc)
            found = []
        # Judge the provider on real answers, not on raw hits: if it only
        # produced search plumbing, the next provider gets its turn.
        found = [r for r in found if not _is_junk(r)]
        if found:
            results = found
            used_provider = name
            break

    results = [r for r in results if not _is_junk(r)]
    results = _dedupe(results)
    # Wikipedia picks its own answer by intro coverage, so re-ranking it again
    # by snippet text can only undo that deliberate choice; the other providers
    # get the generic relevance pass.
    if used_provider != "wikipedia":
        results = _rank(lookup, results)
    results = _dedupe_domains(results)
    results = results[:limit]
    # Opportunistic pruning so a long-lived server does not grow the cache
    # forever; TTL is only checked at read time otherwise. In-place so the
    # module-level dict is not shadowed inside this function.
    if len(_CACHE) > 1024:
        now = time.time()
        for k in [k for k, v in _CACHE.items() if now - v[0] >= CACHE_TTL]:
            _CACHE.pop(k, None)
    # Never cache an empty result: an empty list is usually a transient
    # network/rate-limit failure, and caching it would make every retry for
    # the next ten minutes fail without even trying.
    if results:
        _CACHE[key] = (time.time(), [dict(r) for r in results])
    return results


# ---------------------------------------------------------------------------
# request understanding
# ---------------------------------------------------------------------------

_CMD_RE = re.compile(
    r"^\s*(?:please\s+|hey\s+|ok\s+|okay\s+|can\s+you\s+|could\s+you\s+)*"
    r"(?:"
    r"search(?:\s+(?:the\s+)?(?:web|internet|online))?(?:\s+for)?|"
    r"google|bing|"
    r"look\s+up|"
    r"find\s+(?:me\s+)?(?:info\s+on|information\s+on|out\s+about)?|"
    r"tell\s+me\s+about|"         # only when followed by an explicit web cue below
    r"tell\s+me\s+how\s+(?:to\s+)?|"
    r"teach\s+me\s+how\s+(?:to\s+)?|"
    r"explain(?:\s+to\s+me)?\s+how\s+(?:to\s+)?|"
    r"show\s+me\s+how\s+(?:to\s+)?"
    r")\s*[:\-]?\s*(.+)$",
    re.IGNORECASE,
)

_WEB_CUE_RE = re.compile(
    r"\b(on\s+the\s+(?:web|internet)|online|the\s+internet|the\s+web)\b",
    re.IGNORECASE,
)


def parse_command(text):
    """If `text` is an explicit request to look something up, return the query.

    Handles "search the web for X", "google X", "look X up online", etc.
    Returns None when the message is not an explicit search request. "tell me
    about X" only counts when a web cue is present, so it does not hijack
    ordinary conversation.
    """
    text = (text or "").strip()
    if not text:
        return None
    m = _CMD_RE.match(text)
    if not m:
        return None
    head = text[: m.start(1)].lower()
    query = m.group(1).strip(" ?.!")
    if "tell me about" in head and not _WEB_CUE_RE.search(text):
        return None
    # drop a trailing web cue from the query: "cats online" -> "cats"
    query = re.sub(
        r"\s+(?:on\s+the\s+(?:web|internet)|online|on\s+the\s+internet|"
        r"on\s+the\s+web)\s*$", "", query, flags=re.IGNORECASE).strip()
    if len(query) < 2:
        return None
    return query


_QUESTION_RE = re.compile(
    r"^(who|whose|whom|what|whats|what's|when|where|which|why|how|"
    r"is|are|was|were|do|does|did|can|could|will|would|should|"
    r"name|define|list|give)\b",
    re.IGNORECASE,
)
# Short factual asks ("define entropy", "explain photosynthesis") are worth a
# lookup too: the local layers have no answer for them and the tiny model
# cannot invent one. Two words are enough here - the cue word itself says
# the message is a question.
_SHORT_FACT_RE = re.compile(
    r"^(define|explain|describe|what\s+is|what\s+are|who\s+is|who\s+was|"
    r"what\s+does)\b",
    re.IGNORECASE,
)
_CURRENT_RE = re.compile(
    r"\b(latest|current|currently|recent|recently|today|tonight|tomorrow|"
    r"yesterday|this\s+(?:year|week|month)|news|right\s+now|at\s+the\s+moment|"
    r"as\s+of|update|score|scores|price|prices|stock|weather|forecast|"
    r"who\s+won|release\s+date|population|president|prime\s+minister|"
    r"how\s+much\s+(?:is|does|do)|how\s+many)\b",
    re.IGNORECASE,
)

# "how do I make X" / "recipe for X" / "steps to bake X" is a web-worthy
# lookup even though it is not a hard fact question - the tiny local model
# cannot answer recipes from its own weights, so these must reach the web.
_HOW_TO_RE = re.compile(
    r"\b(how\s+(?:to|do\s+i|can\s+i|should\s+i|do\s+you|do\s+we)|"
    r"steps?\s+to\s+(?:make|cook|bake|prepare|fix|clean)|"
    r"recipe\s+for|recipe|instructions?\s+(?:for|to)|"
    r"best\s+way\s+to)\b",
    re.IGNORECASE,
)


def looks_like_lookup(text):
    """Heuristic: is this a factual / current-events question worth searching?

    Deliberately conservative - it only triggers for question-shaped messages or
    those with an explicit freshness cue, so the web layer is not hit for
    greetings, arithmetic or requests to tell a story.
    """
    text = (text or "").strip()
    if len(text) < 6:
        return False
    if parse_command(text) is not None:
        return True
    if _CURRENT_RE.search(text):
        return True
    if _HOW_TO_RE.search(text):
        return True
    if _SHORT_FACT_RE.match(text) and len(text.split()) >= 2:
        return True
    return bool(_QUESTION_RE.match(text) and len(text.split()) >= 3)


# ---------------------------------------------------------------------------
# presentation
# ---------------------------------------------------------------------------


def answer_block(query, results, max_sources=3):
    """Format results as a short, cited reply the chat UI can render.

    The reply leads with the best snippet text *verbatim* - never reworded by
    the tiny model, which keeps it on-source - and trails with the source links
    rendered as chips. There is deliberately no "Here is what I found..."
    preamble; the reply is already tagged as web in the UI. If the top snippet
    is thin, a second result's snippet is added so the answer reads as content,
    not just a list of links.
    """
    results = [r for r in (results or []) if r.get("title") or r.get("snippet")]
    if not results:
        return None

    paras, seen = [], set()
    for r in results:
        s = (r.get("snippet") or "").strip()
        if len(s) < 30:
            continue
        key = s[:40]
        if key in seen:
            continue
        seen.add(key)
        paras.append(_trim(s, 520))
        if len(paras) >= 2:
            break
    # A healthy lead paragraph is enough; only add a second when it is thin.
    if paras and len(paras[0]) >= 320:
        paras = paras[:1]

    lines = []
    if paras:
        lines.append("\n\n".join(paras))
        lines.append("")

    sources = []
    seen_urls = set()
    for r in results:
        url = (r.get("url") or "").strip()
        # Web results are untrusted: only real http(s) links, with none of the
        # characters that would end (or break) the markdown link the UI parses.
        if not re.match(r"^https?://", url, re.IGNORECASE):
            continue
        url = re.sub(r"[\s<>\"'`]+", "", url)
        url = url.replace("(", "%28").replace(")", "%29")
        if url in seen_urls:
            continue
        seen_urls.add(url)
        title = (r.get("title") or "").strip() or url
        # Web content must not break the markdown source chips: strip the
        # characters the UI's link regex depends on and bound the length.
        title = re.sub(r"[\[\]()]", "", title)[:120]
        sources.append("- [%s](%s)" % (title, url))
        if len(sources) >= max_sources:
            break

    if not sources:
        return "\n\n".join(paras) or None
    lines.append("Sources:")
    lines.extend(sources)
    return "\n".join(lines).strip()
