"""
tools.py - small deterministic helpers, all written from scratch.

The chatbot calls these before its statistical layers (retrieval, model,
web) because they answer exactly, with no guessing:

  * a unit converter  - "100 f to c", "10 km in miles", "how many kg in a lb"
  * a clock/calendar   - "what time is it", "what's today's date"
  * a URL extractor    - find the page a pasted link points at
  * a summariser       - pick the sentences of a page that answer a question

Nothing here touches the network, imports a library, or raises: every
function returns ``None`` (or ``""``) when the text is not the shape it
understands, and the caller moves on to the next layer.
"""

import re
import sys
from datetime import datetime

# ---------------------------------------------------------------------------
# URL extraction
# ---------------------------------------------------------------------------

_URL_RE = re.compile(r"https?://[^\s<>\"'\\\]]+", re.IGNORECASE)


def extract_url(text):
    """Return the first http(s) URL mentioned in `text`, or None.

    Trailing sentence punctuation is stripped, and a closing parenthesis
    is kept only when the URL also contains an opening one (so both
    "(see https://x.dev/a)" and "https://en.wikipedia.org/wiki/Foo_(bar)"
    come out right).
    """
    m = _URL_RE.search(text or "")
    if not m:
        return None
    url = m.group(0).rstrip(".,;:!?\u2026")
    while url.endswith(")") and url.count("(") < url.count(")"):
        url = url[:-1]
    return url or None


# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------

# Everything converts through a base unit per family. Aliases are lowercased
# and matched on whole words, so "in" (inch) never bites inside another word.
_LENGTH = {  # base: metres
    "m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0,
    "km": 1000.0, "kilometer": 1000.0, "kilometers": 1000.0,
    "kilometre": 1000.0, "kilometres": 1000.0,
    "cm": 0.01, "centimeter": 0.01, "centimeters": 0.01,
    "centimetre": 0.01, "centimetres": 0.01,
    "mm": 0.001, "millimeter": 0.001, "millimeters": 0.001,
    "mi": 1609.344, "mile": 1609.344, "miles": 1609.344,
    "ft": 0.3048, "foot": 0.3048, "feet": 0.3048,
    "in": 0.0254, "inch": 0.0254, "inches": 0.0254,
    "yd": 0.9144, "yard": 0.9144, "yards": 0.9144,
}
_WEIGHT = {  # base: kilograms
    "kg": 1.0, "kilogram": 1.0, "kilograms": 1.0, "kilo": 1.0, "kilos": 1.0,
    "g": 0.001, "gram": 0.001, "grams": 0.001,
    "mg": 1e-06, "milligram": 1e-06, "milligrams": 1e-06,
    "lb": 0.45359237, "lbs": 0.45359237, "pound": 0.45359237,
    "pounds": 0.45359237,
    "oz": 0.028349523125, "ounce": 0.028349523125, "ounces": 0.028349523125,
    "stone": 6.35029318, "stones": 6.35029318,
    "tonne": 1000.0, "tonnes": 1000.0, "t": 1000.0,
}
_VOLUME = {  # base: litres
    "l": 1.0, "liter": 1.0, "liters": 1.0, "litre": 1.0, "litres": 1.0,
    "ml": 0.001, "milliliter": 0.001, "milliliters": 0.001,
    "millilitre": 0.001, "millilitres": 0.001,
    "gal": 3.785411784, "gallon": 3.785411784, "gallons": 3.785411784,
    "floz": 0.0295735295625, "cup": 0.2365882365, "cups": 0.2365882365,
    "pint": 0.473176473, "pints": 0.473176473,
}
_SPEED = {  # base: km/h
    "kmh": 1.0, "kph": 1.0, "km/h": 1.0,
    "mph": 1.609344, "mi/h": 1.609344,
    "knot": 1.852, "knots": 1.852, "kn": 1.852,
}
_DATA = {  # base: megabytes (decimal/SI, the storage-industry standard)
    "b": 1e-06, "byte": 1e-06, "bytes": 1e-06,
    "kb": 1e-03, "kilobyte": 1e-03, "kilobytes": 1e-03,
    "mb": 1.0, "megabyte": 1.0, "megabytes": 1.0,
    "gb": 1e03, "gigabyte": 1e03, "gigabytes": 1e03,
    "tb": 1e06, "terabyte": 1e06, "terabytes": 1e06,
}
_FAMILIES = (
    ("length", _LENGTH), ("weight", _WEIGHT), ("volume", _VOLUME),
    ("speed", _SPEED), ("data", _DATA),
)

# Temperature is affine, not a ratio: it needs its own arithmetic.
_TEMPS = {
    "c": "celsius", "celsius": "celsius", "centigrade": "celsius",
    "f": "fahrenheit", "fahrenheit": "fahrenheit",
    "k": "kelvin", "kelvin": "kelvin",
}

# Pretty symbols for the reply.
_SYMBOL = {
    "celsius": "\u00b0C", "fahrenheit": "\u00b0F", "kelvin": "K",
    "km": "km", "kilometers": "km", "m": "m", "meters": "m", "mi": "miles",
    "mile": "miles", "miles": "miles", "cm": "cm", "ft": "ft", "feet": "ft",
    "in": "in", "inch": "in", "inches": "in", "kg": "kg", "kilograms": "kg",
    "g": "g", "grams": "g", "lb": "lb", "lbs": "lb", "pound": "lb",
    "pounds": "lb", "oz": "oz", "l": "L", "liters": "L", "litres": "L",
    "ml": "mL", "gal": "gal", "gallon": "gal", "cups": "cups",
    "kmh": "km/h", "kph": "km/h", "mph": "mph", "mb": "MB", "gb": "GB",
    "kb": "kB", "tb": "TB", "yd": "yd", "yards": "yd", "tonne": "t",
}

_CONVERT_RE = re.compile(
    r"(?:(?:convert|how\s+many|what\s+is|whats|what's)\s+)?"
    r"(-?\d+(?:\.\d+)?)\s*(?:degrees?\s+|deg\s+)?"
    r"([a-z/]+)\s+(?:to|in|into|as|=)\s+(?:degrees?\s+|deg\s+)?([a-z/]+)",
    re.IGNORECASE)
_HOWMANY_RE = re.compile(
    r"how\s+many\s+([a-z/]+)(?:\s+(?:is|are)\s+in|\s+in|\s+per)\s+"
    r"(?:(?:a|an|one)\s+)?([a-z/]+)",
    re.IGNORECASE)
_HOWMANY_IS_RE = re.compile(
    r"how\s+many\s+([a-z/]+)\s+(?:is|are)\s+(-?\d+(?:\.\d+)?)\s*"
    r"(?:degrees?\s+)?([a-z/]+)",
    re.IGNORECASE)
_DEGREE_HINT = re.compile(r"\b(?:degrees?|temperature|celsius|fahrenheit|kelvin|"
                          r"freezing|boiling|body temp|fever|oven)\b", re.I)


def _unit_table(word):
    """Return (family, factor, canonical) for a unit word, or None."""
    w = (word or "").lower()
    for family, table in _FAMILIES:
        if w in table:
            return family, table[w], w
    return None


def _is_temp(word):
    return (word or "").lower() in _TEMPS


def _temp_to_celsius(value, unit):
    if unit == "celsius":
        return value
    if unit == "fahrenheit":
        return (value - 32.0) * 5.0 / 9.0
    return value - 273.15


def _celsius_to_temp(value, unit):
    if unit == "celsius":
        return value
    if unit == "fahrenheit":
        return value * 9.0 / 5.0 + 32.0
    return value + 273.15


def _fmt(value):
    """Round nicely: at most 2 decimals, no trailing zeros."""
    if abs(value) >= 1000:
        text = "{:,.0f}".format(value)
    else:
        text = "{:.2f}".format(value).rstrip("0").rstrip(".")
    return text


_SINGULAR = {
    "miles": "mile", "ounces": "ounce", "cups": "cup", "gallons": "gallon",
    "stones": "stone", "pounds": "pound", "tonnes": "tonne",
    "meters": "meter", "kilometers": "kilometer", "feet": "foot",
    "inches": "inch", "yards": "yard", "grams": "gram",
}


def _quantity(value, unit):
    """"1 mile", "2 miles" - words agree in number with the value."""
    one = abs(value - 1.0) < 1e-9
    word = _SYMBOL.get(unit, unit)
    if one and word in _SINGULAR:
        word = _SINGULAR[word]
    return "%s %s" % (_fmt(value), word)


def _convert(value, src_word, dst_word):
    """One conversion; returns the reply sentence or None."""
    src_word = (src_word or "").lower()
    dst_word = (dst_word or "").lower()
    if _is_temp(src_word) and _is_temp(dst_word):
        out = _celsius_to_temp(
            _temp_to_celsius(value, _TEMPS[src_word]), _TEMPS[dst_word])
        return ("%s is about %s %s."
                % (_quantity(value, _TEMPS[src_word]),
                   _fmt(out), _SYMBOL.get(_TEMPS[dst_word], dst_word)))
    src = _unit_table(src_word)
    dst = _unit_table(dst_word)
    if not src or not dst or src[0] != dst[0]:
        return None
    out = value * src[1] / dst[1]
    return ("%s is about %s."
            % (_quantity(value, src_word), _quantity(out, dst_word)))


def convert_units(text):
    """Answer a unit-conversion question, or return None.

    Understands "100 f to c", "10 km in miles", "72 kg to lbs", "how many
    miles is 10 km" and the number-less "how many km in a mile".
    Temperatures, length, weight, volume, speed and data sizes are covered;
    anything else is left for the other layers.
    """
    text = (text or "").strip().rstrip("?")
    if not text:
        return None
    m = _CONVERT_RE.search(text)
    if m:
        try:
            value = float(m.group(1))
        except ValueError:
            return None
        return _convert(value, m.group(2), m.group(3))
    m = _HOWMANY_IS_RE.search(text)
    if m:
        try:
            value = float(m.group(2))
        except ValueError:
            return None
        return _convert(value, m.group(3), m.group(1))
    m = _HOWMANY_RE.search(text)
    if m:
        return _convert(1.0, m.group(2), m.group(1))
    # "... degrees c in f" style with the number elsewhere is not guessed.
    return None


# ---------------------------------------------------------------------------
# Clock / calendar
# ---------------------------------------------------------------------------

_APO = "'\u2019"   # straight and typographic apostrophes
_TIME_Q_RE = re.compile(
    r"^(?:hey\s+|ok\s+|please\s+)?"
    r"(?:what(?:[" + _APO + r"]?s|[" + _APO + r"]| is)?(?:\s+the)?\s+time(?:\s+is\s+it)?|"
    r"tell\s+me\s+the\s+time|current\s+time|the\s+time|time\s+now)\s*[?.!]*$",
    re.IGNORECASE)
_DATE_Q_RE = re.compile(
    r"^(?:hey\s+|ok\s+)?(?:what(?:[" + _APO + r"]?s|[" + _APO + r"]| is)?(?:\s+the)?(?:\s+today[" + _APO + r"]?s)?\s+"
    r"(?:date|day)(?:\s+(?:is\s+it|is\s+today|today))?|"
    r"today[" + _APO + r"]?s\s+date|what\s+day\s+is\s+it(?:\s+today)?|current\s+date|"
    r"the\s+date)\s*[?.!]*$",
    re.IGNORECASE)
_NOW_TAIL_RE = re.compile(
    r"\s+(?:right\s+now|now|currently|today|please)\s*[?.!]*$",
    re.IGNORECASE)


def answer_datetime(text, now=None):
    """Answer a "what time is it" / "what's the date" question, or None.

    Only exact shapes match, so "what time does the shop open" or "what
    day is eid" never reach the clock.
    """
    text = (text or "").strip()
    if not text:
        return None
    stripped = _NOW_TAIL_RE.sub("", text)
    now = now or datetime.now()
    if _TIME_Q_RE.match(text) or _TIME_Q_RE.match(stripped):
        stamp = now.strftime("%-I:%M %p") if os_supports_dash() \
            else now.strftime("%I:%M %p").lstrip("0")
        zone = now.strftime("%Z")
        return "It's %s%s right now." % (
            stamp, " " + zone if zone and zone.upper() != "UTC" else "")
    if _DATE_Q_RE.match(text) or _DATE_Q_RE.match(stripped):
        pretty = now.strftime("%A, %d %B %Y").replace(" 0", " ")
        return "Today is %s." % pretty
    return None


def os_supports_dash():
    """True on platforms where strftime('%-I') works (not Windows)."""
    return not sys.platform.startswith("win")


# ---------------------------------------------------------------------------
# Extractive summarising (used for browsed pages)
# ---------------------------------------------------------------------------

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_MIN_SENT = 20


def summarize_text(text, question="", max_sentences=4, max_chars=700):
    """Pick the sentences of `text` that best answer `question`.

    The opening sentence is always kept (on a well-formed page it is the
    definition of the thing); the rest are chosen by word overlap with
    the question, then everything is restored to reading order. Never
    raises; short/broken text just yields whatever could be salvaged.
    """
    if not text:
        return ""
    body = " ".join(str(text).split())
    sents = [s.strip() for s in _SENT_SPLIT.split(body) if len(s.strip()) >= _MIN_SENT]
    if not sents:
        sents = [body[:max_chars]] if body else []
    qwords = {w for w in re.findall(r"[a-z0-9']+", (question or "").lower())
              if len(w) > 2}
    cap = min(len(sents), 240)
    scored = []
    for i, s in enumerate(sents[:cap]):
        words = set(re.findall(r"[a-z0-9']+", s.lower()))
        overlap = len(qwords & words) if qwords else 0
        scored.append((-overlap, i))
    scored.sort()
    chosen = {0} if len(sents) == 1 else {0} | {i for _, i in scored[:max_sentences - 1]}
    chosen = sorted(i for i in chosen if i < len(sents))
    out = " ".join(sents[i] for i in chosen)
    if len(out) > max_chars:
        cut = out[:max_chars]
        stop = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        out = cut[:stop + 1] if stop > max_chars * 0.5 else cut.rstrip() + "\u2026"
    return out
