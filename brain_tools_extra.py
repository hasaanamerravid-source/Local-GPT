"""
brain_tools_extra.py - extra deterministic tools for the reasoning brain.

The brain already calculates, checks grammar and looks things up in its
knowledge graph. This module adds ten more tools that do real, repeatable
work using nothing but the standard library:

  StatisticsTool   mean, median, mode, range, standard deviation, count
  DateMathTool     date differences, date arithmetic, month lengths, weekdays
  NumberBaseTool   decimal / binary / octal / hexadecimal and Roman numerals
  TextStatsTool    words, characters, sentences, paragraphs, lines
  StringCraftTool  slug, camelCase, snake_case, kebab-case, palindromes
  SequenceTool     arithmetic and geometric series, nth terms, Fibonacci
  RatioTool        ratio simplification, scaling, percentage change

Every tool here is deterministic: it parses the message, computes with the
standard library, and shows the working when the maths is not obvious.
Nothing guesses, samples or touches the network, and no tool ever raises -
a malformed message can only cost an answer, never a crash.

Each class follows the brain's tool contract:

    handle(text) -> str | None

It returns a plain-text answer when it recognises the message, and None when
the message is not for it - that is how the brain falls through to the next
tool.

Wire them into the brain with one line:

    from brain_tools_extra import EXTRA_TOOLS
    for tool_class in EXTRA_TOOLS:
        brain.extra_tools.append(tool_class())
"""

import calendar
import math
import re
from collections import Counter
from datetime import date, timedelta


# ============================================================================
# 1. STATISTICS - descriptive statistics over a list of numbers
# ============================================================================


class StatisticsTool:
    """Descriptive statistics for a list of numbers found in the message.

    Recognises 'what is the average of 3, 7, 11, 15', 'median of 4 8 15 16
    23 42', 'standard deviation of 2, 4, 6, 8' and 'statistics for 1, 2, 3'.
    Returns the statistics that were asked for (or all of them) as one plain
    line, or None when the message carries no list of numbers to work on.
    """

    # statistic name -> the words that ask for it
    KEYWORDS = (
        ("mean", r"\bmean\b|\baverage\b"),
        ("median", r"\bmedian\b"),
        ("mode", r"\bmode\b"),
        ("range", r"\brange\b"),
        ("standard deviation", r"\bstandard\s+deviation\b|\bstd\.?\s*dev\b|\bdeviation\b"),
        ("variance", r"\bvariance\b"),
        ("sum", r"\bsum\b|\btotal\b"),
        ("minimum", r"\bmin(?:imum)?\b"),
        ("maximum", r"\bmax(?:imum)?\b"),
        ("count", r"\bcount\b|\bhow many\b"),
    )

    # The order the statistics are printed in.
    ORDER = ("mean", "median", "mode", "range", "standard deviation",
             "variance", "sum", "minimum", "maximum", "count")

    # Label shown for each statistic.
    LABELS = {
        "mean": "Mean", "median": "Median", "mode": "Mode", "range": "Range",
        "standard deviation": "Standard deviation", "variance": "Variance",
        "sum": "Sum", "minimum": "Minimum", "maximum": "Maximum",
        "count": "Count",
    }

    def handle(self, text):
        """Answer a statistics question about a list of numbers.

        Returns a line like 'Mean: 9, Median: 9, Range: 12, Count: 4', or
        None when the message is not a statistics question about numbers.
        """
        try:
            low = text.lower().strip()
            if not low:
                return None
            # Text measurements belong to the text-statistics tool.
            if re.search(r"\b(words?|characters?|letters?|sentences?|paragraphs?|lines?)\b", low):
                return None
            # 'the first 10 natural numbers' belongs to the sequence tool.
            if re.search(r"\b(natural|whole|counting)\s+numbers?\b|\bpositive\s+integers?\b", low):
                return None
            # A date is not a list of numbers.
            if re.search(r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{4}", low):
                return None

            if re.search(r"\b(statistics|stats)\b", low):
                # 'statistics for 1, 2, 3' asks for every statistic.
                wanted = list(self.ORDER)
            else:
                wanted = [name for name, pattern in self.KEYWORDS
                          if re.search(pattern, low)]
            if not wanted:
                return None

            runs = self._number_runs(low)
            if not runs:
                return None
            numbers = [float(value) for value in max(runs, key=len)]

            parts = []
            for name in self.ORDER:
                if name not in wanted:
                    continue
                value = self._compute(name, numbers)
                if value is not None:
                    parts.append(f"{self.LABELS[name]}: {value}")
            if not parts:
                return None
            return ", ".join(parts) + "."
        except Exception:
            return None

    @staticmethod
    def _number_runs(text):
        """Group the numbers in the text into runs of adjacent list items.

        '3, 7, 11' and '4 8 15' are one list each; '2024-01-01' is not,
        because the characters between the numbers are not list separators.
        Only runs of two or more numbers are returned.
        """
        runs = []
        current = []
        last_end = None
        for match in re.finditer(r"-?\d+(?:\.\d+)?", text):
            if last_end is not None:
                gap = text[last_end:match.start()]
                if gap.strip() in ("", ",", "and", "&") and len(gap) <= 4:
                    current.append(match.group(0))
                else:
                    if len(current) >= 2:
                        runs.append(current)
                    current = [match.group(0)]
            else:
                current = [match.group(0)]
            last_end = match.end()
        if len(current) >= 2:
            runs.append(current)
        return runs

    def _compute(self, name, numbers):
        """Compute one statistic. Returns a ready-to-print string or None."""
        count = len(numbers)
        total = sum(numbers)
        mean = total / count
        ordered = sorted(numbers)
        if name == "mean":
            return self._fmt(mean)
        if name == "median":
            mid = count // 2
            value = ordered[mid] if count % 2 else (ordered[mid - 1] + ordered[mid]) / 2
            return self._fmt(value)
        if name == "mode":
            counts = Counter(numbers)
            top = max(counts.values())
            modes = sorted(value for value, seen in counts.items() if seen == top)
            if len(modes) == count:
                return "none (every value appears once)"
            return ", ".join(self._fmt(value) for value in modes)
        if name == "range":
            return self._fmt(ordered[-1] - ordered[0])
        if name == "variance":
            spread = sum((value - mean) ** 2 for value in numbers)
            return (f"{self._fmt(spread / count)} (sum of squared deviations "
                    f"{self._fmt(spread)} / {count})")
        if name == "standard deviation":
            spread = sum((value - mean) ** 2 for value in numbers)
            return (f"{self._fmt(math.sqrt(spread / count))} "
                    f"(sqrt({self._fmt(spread)} / {count}))")
        if name == "sum":
            return self._fmt(total)
        if name == "minimum":
            return self._fmt(ordered[0])
        if name == "maximum":
            return self._fmt(ordered[-1])
        if name == "count":
            return str(count)
        return None

    @staticmethod
    def _fmt(value):
        """Format a number without a pointless trailing .0."""
        if abs(value - round(value)) < 1e-9 and abs(value) < 1e15:
            return str(int(round(value)))
        return f"{value:.4f}".rstrip("0").rstrip(".")


# ============================================================================
# 2. DATE MATH - differences, arithmetic, month lengths, weekdays
# ============================================================================


class DateMathTool:
    """Date arithmetic using datetime.date.

    Answers 'days between 2024-01-01 and 2024-03-01', 'what date is 30 days
    after 2024-02-01', 'how many days are in March 2024' (leap-year aware)
    and 'what day of the week was 2024-01-01'. An invalid or missing date
    yields None so the brain can try another tool.
    """

    MONTHS = {name.lower(): number for number, name in enumerate(
        ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"], start=1)}
    MONTH_NAMES = ["January", "February", "March", "April", "May", "June",
                   "July", "August", "September", "October", "November",
                   "December"]
    WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                "Saturday", "Sunday"]

    # (pattern, how the groups map onto year/month/day)
    DATE_PATTERNS = (
        (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"), "ymd"),
        (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"), "slash"),
        (re.compile(r"\b([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b", re.I), "mdy"),
        (re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+),?\s+(\d{4})\b", re.I), "dmy_name"),
    )

    # '30 days after', '3 weeks before', '2 months later'
    FORWARD_RE = re.compile(
        r"\b(?P<amount>\d+)\s*(?P<unit>days?|weeks?|months?|years?)\s*"
        r"(?P<direction>after|before|from|later|earlier|ago)\b", re.I)
    # '2024-02-01 plus 30 days'
    PLUS_RE = re.compile(
        r"(?:\+|plus|add(?:ed)?)\s*(?P<amount>\d+)\s*(?P<unit>days?|weeks?|months?|years?)\b",
        re.I)
    # 'subtract 5 days from 2024-02-01'
    MINUS_RE = re.compile(
        r"\b(?:subtract|minus|less)\s+(?P<amount>\d+)\s*(?P<unit>days?|weeks?|months?|years?)\b",
        re.I)

    def handle(self, text):
        """Answer a date-arithmetic question.

        Returns a plain sentence with the computed date or distance, or None
        when the message holds no usable date.
        """
        try:
            low = text.lower().strip()
            if not low:
                return None

            # 1. How many days does a named month have?
            if re.search(r"\bhow many days\b|\bnumber of days\b", low):
                month = self._month_year(low)
                if month:
                    name, year = month
                    days = calendar.monthrange(year, self.MONTHS[name])[1]
                    leap = (year % 4 == 0 and year % 100 != 0) or year % 400 == 0
                    note = " (leap year)" if leap and name == "february" else ""
                    return f"{self.MONTH_NAMES[self.MONTHS[name] - 1]} {year} has {days} days{note}."

            dates = self._dates(low)

            # 2. The distance between two dates.
            if len(dates) >= 2 and re.search(r"\bbetween\b|\bdifference\b|\bhow long\b", low):
                first, second = dates[0], dates[1]
                days = abs((second - first).days)
                weeks, rest = divmod(days, 7)
                return (f"{days} days between {first.isoformat()} and {second.isoformat()} "
                        f"({weeks} {self._plural(weeks, 'week')} and "
                        f"{rest} {self._plural(rest, 'day')}).")

            # 3. A date shifted by a number of days/weeks/months/years.
            if dates:
                base = dates[0]
                shift = self._shift(low)
                if shift:
                    amount, unit, sign = shift
                    result = self._apply(base, amount, unit, sign)
                    if result is not None:
                        return (f"{amount} {unit} {'after' if sign > 0 else 'before'} "
                                f"{base.isoformat()} is {result.isoformat()} "
                                f"({self.WEEKDAYS[result.weekday()]}).")

            # 4. Which day of the week was a given date?
            if len(dates) == 1 and re.search(
                    r"\bday of the week\b|\bweekday\b|\bwhat day\b|\bwhich day\b", low):
                day = dates[0]
                return f"{day.isoformat()} was a {self.WEEKDAYS[day.weekday()]}."

            return None
        except Exception:
            return None

    @staticmethod
    def _plural(count, word):
        """'1 week' but '2 weeks'."""
        return word if count == 1 else word + "s"

    def _month_year(self, text):
        """Find 'March 2024' style month and year. Returns (name, year) or None."""
        for match in re.finditer(r"\b([a-z]{3,9})\s*,?\s*(\d{4})\b", text, re.I):
            name = match.group(1).lower()
            if name in self.MONTHS:
                return name, int(match.group(2))
        return None

    def _dates(self, text):
        """Every valid date in the text, in the order they appear."""
        found = []
        for pattern, order in self.DATE_PATTERNS:
            for match in pattern.finditer(text):
                groups = match.groups()
                try:
                    if order == "ymd":
                        year, month, day = int(groups[0]), int(groups[1]), int(groups[2])
                    elif order == "slash":
                        # Same convention as the brain's DateTimeTool: month/day
                        # when that reads as a real date (03/04/2024 = March 4),
                        # day/month only when it cannot (13/04/2024).
                        first, second, year = int(groups[0]), int(groups[1]), int(groups[2])
                        try:
                            day, month = second, first
                            date(year, month, day)
                        except ValueError:
                            day, month = first, second
                    elif order == "mdy":
                        month = self.MONTHS.get(groups[0].lower())
                        if not month:
                            continue
                        day, year = int(groups[1]), int(groups[2])
                    else:
                        month = self.MONTHS.get(groups[1].lower())
                        if not month:
                            continue
                        day, year = int(groups[0]), int(groups[2])
                    found.append((match.start(), date(year, month, day)))
                except ValueError:
                    continue
        found.sort(key=lambda pair: pair[0])
        return [day for _, day in found]

    def _shift(self, text):
        """Read '30 days after' / 'plus 10 days' / 'subtract 5 days'.

        Returns (amount, unit as written, sign) or None.
        """
        match = self.FORWARD_RE.search(text)
        if match:
            amount = int(match.group("amount"))
            unit = match.group("unit")
            direction = match.group("direction").lower()
            sign = -1 if direction in ("before", "earlier", "ago") else 1
            return amount, unit, sign
        match = self.PLUS_RE.search(text)
        if match:
            return int(match.group("amount")), match.group("unit"), 1
        match = self.MINUS_RE.search(text)
        if match:
            return int(match.group("amount")), match.group("unit"), -1
        return None

    def _apply(self, base, amount, unit, sign):
        """Move a date by amount units. Returns a date or None."""
        unit = unit.rstrip("s")
        try:
            if unit == "day":
                return base + timedelta(days=sign * amount)
            if unit == "week":
                return base + timedelta(days=sign * 7 * amount)
            if unit == "month":
                return self._add_months(base, sign * amount)
            if unit == "year":
                return self._add_months(base, sign * 12 * amount)
        except (OverflowError, ValueError):
            return None
        return None

    @staticmethod
    def _add_months(base, months):
        """Add calendar months, clamping the day to the last valid one."""
        total = base.year * 12 + (base.month - 1) + months
        year, month = divmod(total, 12)
        month += 1
        day = min(base.day, calendar.monthrange(year, month)[1])
        return date(year, month, day)


# ============================================================================
# 3. NUMBER BASE - bases 2/8/10/16 and Roman numerals
# ============================================================================


class NumberBaseTool:
    """Convert numbers between bases, and to and from Roman numerals.

    Recognises '255 in binary', '1010 in decimal', 'ff in hex', 'convert 42
    to base 8' and '14 in roman numerals'. Returns the converted value with
    the base it is written in, or None when the message is not about bases.
    """

    BASE_WORDS = {
        "binary": 2, "bin": 2,
        "octal": 8, "oct": 8,
        "decimal": 10, "dec": 10,
        "hexadecimal": 16, "hex": 16,
    }
    BASE_NAMES = {2: "binary", 8: "octal", 10: "decimal", 16: "hexadecimal"}

    CONVERT_RE = re.compile(
        r"\b(?P<value>[0-9a-f]+)\s*(?:in|to|as)\s+"
        r"(?P<target>binary|octal|decimal|hexadecimal|hex|bin|oct|dec|base\s*\d{1,2})\b",
        re.I)
    ROMAN_RE = re.compile(r"\b(?P<value>[0-9a-z]+)\s*(?:in|to|as)\s+roman\b", re.I)

    ROMAN_TABLE = ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
                   (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
                   (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"))

    def handle(self, text):
        """Answer a base-conversion or Roman-numeral question.

        Returns one plain line such as '255 in binary is 11111111.', or None
        when the message is not about number bases.
        """
        try:
            low = text.lower().strip()
            if not low:
                return None

            # Roman numerals first: '14 in roman numerals'.
            match = self.ROMAN_RE.search(low)
            if match:
                token = match.group("value")
                if token.isdigit():
                    number = int(token)
                    if 1 <= number <= 3999:
                        return f"{number} in Roman numerals is {self._to_roman(number)}."
                    return None
                if re.fullmatch(r"[ivxlcdm]+", token):
                    value = self._from_roman(token.upper())
                    if value is not None:
                        return f"{token.upper()} in Roman numerals is {value}."
                return None

            match = self.CONVERT_RE.search(low)
            if not match:
                return None

            raw = match.group("value")
            target = self._target_base(match.group("target"))
            if target is None:
                return None

            source = self._source_base(raw, target)
            if source is None:
                return None

            try:
                value = int(raw, source)
            except ValueError:
                return None

            if source == 10 and target == 10:
                return f"{raw} in decimal is {value}."
            if source == 10:
                return f"{raw} in {self.BASE_NAMES[target]} is {self._digits(value, target)}."
            if target == 10:
                return f"{raw} in {self.BASE_NAMES[source]} is {value} in decimal."
            if source == target:
                return f"{raw} in {self.BASE_NAMES[source]} is {value} in decimal."
            return (f"{raw} in {self.BASE_NAMES[source]} is {value} in decimal, "
                    f"which is {self._digits(value, target)} in {self.BASE_NAMES[target]}.")
        except Exception:
            return None

    def _target_base(self, word):
        """Turn the target word into a base number, or None if unknown."""
        word = word.strip().lower()
        if word.startswith("base"):
            try:
                base = int(word.split()[1])
            except (IndexError, ValueError):
                return None
            return base if base in self.BASE_NAMES else None
        return self.BASE_WORDS.get(word)

    @staticmethod
    def _source_base(raw, target):
        """Work out the base the value was written in.

        When the target is decimal the source has to be inferred: hex letters
        mean hexadecimal, an 8 or 9 means decimal, and a run of only 0s and 1s
        (three or more digits) means binary. Otherwise decimal is assumed.
        """
        if re.search(r"[g-z]", raw, re.I):
            return None                       # not a digit in any of our bases
        if target == 10:
            if re.search(r"[a-f]", raw, re.I):
                return 16
            if re.search(r"[89]", raw):
                return 10
            if len(raw) >= 3 and set(raw.lower()) <= {"0", "1"}:
                return 2
            return 10
        if re.search(r"[a-f]", raw, re.I):
            return 16
        return 10

    @staticmethod
    def _digits(value, base):
        """Write a non-negative integer in the given base."""
        if value == 0:
            return "0"
        if base == 16:
            return format(value, "x")
        digits = "0123456789abcdefghijklmnopqrstuvwxyz"
        negative = value < 0
        value = abs(value)
        out = []
        while value:
            out.append(digits[value % base])
            value //= base
        if negative:
            out.append("-")
        return "".join(reversed(out))

    @classmethod
    def _to_roman(cls, number):
        """Convert 1..3999 into Roman numerals."""
        out = []
        for value, symbol in cls.ROMAN_TABLE:
            while number >= value:
                out.append(symbol)
                number -= value
        return "".join(out)

    @staticmethod
    def _from_roman(text):
        """Convert Roman numerals back into an integer, or None if invalid."""
        table = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
        total = 0
        previous = 0
        for char in reversed(text):
            value = table.get(char)
            if value is None:
                return None
            if value < previous:
                total -= value
            else:
                total += value
                previous = value
        return total if total > 0 else None


# ============================================================================
# 4. TEXT STATISTICS - words, characters, sentences, paragraphs, lines
# ============================================================================


class TextStatsTool:
    """Measure a quoted passage: words, characters, sentences, paragraphs,
    lines and words of a given length.

    Recognises 'count the words in "the quick brown fox"', 'how many
    characters in "hello world"', 'how many sentences in ...' and 'how many
    5-letter words are in ...'. Returns the counts as one plain line, or None
    when the message asks for no text measurement.
    """

    # 'how many ... in|of|for <passage>' - the passage starts after the first
    # connector word that follows the question.
    COMMAND_RE = re.compile(
        r"^\s*(?:please\s+)?"
        r"(?:how many|count(?:\s+the)?|number of)?\s*"
        r"[\w\s\-]*?"
        r"\b(?:in|of|for)\s+"
        r"(?:the\s+)?(?:text|passage|string|words?|characters?|letters?|"
        r"sentences?|paragraphs?|lines?)?\s*"
        r"[:\-]?\s*",
        re.I)

    LENGTH_RE = re.compile(
        r"\b(\d+)\s*[- ]?\s*(?:letter|character|char|long)\s+words?\b"
        r"|\bwords?\s+(?:of\s+)?length\s+(\d+)\b", re.I)

    # What one of each thing is called.
    SINGULAR = {
        "words": "word", "characters": "character", "letters": "letter",
        "sentences": "sentence", "paragraphs": "paragraph", "lines": "line",
        "characters without spaces": "character without spaces",
    }

    def handle(self, text):
        """Answer a question about the size of a passage.

        Returns '4 words.' or 'Words: 4, characters: 19, sentences: 1.', or
        None when the message is not about measuring text.
        """
        try:
            if not text or not text.strip():
                return None

            # Split the message into the question and the passage it is
            # about, so the words of the passage cannot be mistaken for the
            # words of the question.
            command, passage = self._split(text)
            if not passage:
                return None
            low = command.lower()

            length_match = self.LENGTH_RE.search(low)
            wanted = []
            if length_match:
                size = int(length_match.group(1) or length_match.group(2))
                wanted.append((f"words of length {size}", size))
                # Take the phrase out of the question so '5 letter words' is
                # not also read as a request for letters and for words.
                low = low.replace(length_match.group(0), " ")
            if re.search(r"\bwithout\s+spaces?\b", low) and re.search(r"\bcharacters?\b", low):
                wanted.append(("characters without spaces", None))
            elif re.search(r"\bcharacters?\b", low):
                wanted.append(("characters", None))
            if re.search(r"\bletters?\b", low):
                wanted.append(("letters", None))
            if re.search(r"\bwords?\b", low):
                wanted.append(("words", None))
            if re.search(r"\bsentences?\b", low):
                wanted.append(("sentences", None))
            if re.search(r"\bparagraphs?\b", low):
                wanted.append(("paragraphs", None))
            if re.search(r"\blines?\b", low):
                wanted.append(("lines", None))
            if not wanted:
                # A generic request still needs the words 'text' or 'passage'.
                if not re.search(r"\b(text|passage|string)\b", low):
                    return None
                wanted = [("words", None), ("characters", None),
                          ("characters without spaces", None), ("sentences", None),
                          ("paragraphs", None), ("lines", None)]

            results = []
            for name, size in wanted:
                value = self._measure(passage, name, size)
                if value is not None:
                    results.append((name, value))
            if not results:
                return None
            if len(results) == 1:
                name, value = results[0]
                if value == 1:
                    name = self.SINGULAR.get(name, name)
                return f"{value} {name}."
            return ", ".join(f"{name}: {value}" for name, value in results) + "."
        except Exception:
            return None

    def _split(self, text):
        """Split the message into (question, passage)."""
        quoted = self._quoted(text)
        if quoted:
            index = text.find(quoted)
            return text[:index], quoted
        if ":" in text:
            head, tail = text.split(":", 1)
            if tail.strip():
                return head, tail.strip()
        match = self.COMMAND_RE.match(text)
        if not match:
            return text, ""
        return text[:match.end()], text[match.end():].strip()

    @staticmethod
    def _quoted(text):
        """Return the content of the first quoted string, if there is one."""
        match = re.search(r'"([^"]*)"', text)
        if match and match.group(1).strip():
            return match.group(1).strip()
        match = re.search(r"(?<![A-Za-z])'([^']*)'", text)
        if match and match.group(1).strip():
            return match.group(1).strip()
        return None

    @staticmethod
    def _measure(passage, name, size):
        """Count one thing about the passage."""
        if name == "words":
            return len(passage.split())
        if name == "characters":
            return len(passage)
        if name == "characters without spaces":
            return len(re.sub(r"\s", "", passage))
        if name == "letters":
            return len(re.findall(r"[A-Za-z]", passage))
        if name == "sentences":
            return len([part for part in re.split(r"[.!?]+", passage) if part.strip()])
        if name == "paragraphs":
            blocks = re.split(r"\n\s*\n", passage)
            return len([part for part in blocks if part.strip()])
        if name == "lines":
            return len(passage.splitlines()) or 1
        if name.startswith("words of length"):
            words = re.findall(r"[A-Za-z0-9']+", passage)
            return len([word for word in words
                        if len(re.sub(r"[^A-Za-z0-9]", "", word)) == size])
        return None


# ============================================================================
# 5. STRING CRAFT - deterministic string shaping
# ============================================================================


class StringCraftTool:
    """Shape a piece of text in a deterministic way.

    Recognises 'slugify "Hello World"', 'camel case of hello world', 'snake
    case of ...', 'kebab case of ...', 'title case of ...', 'reverse the words
    in ...', 'sort the words alphabetically in ...', 'count the vowels in ...',
    'count the consonants in ...' and 'is "racecar" a palindrome'. Returns the
    result as plain text, or None when the message asks for none of these.
    """

    CAMEL_RE = re.compile(r"\bcamel[\s\-_]*case\b", re.I)
    SNAKE_RE = re.compile(r"\bsnake[\s\-_]*case\b", re.I)
    KEBAB_RE = re.compile(r"\bkebab[\s\-_]*case\b", re.I)
    TITLE_RE = re.compile(r"\btitle[\s\-_]*case\b", re.I)
    SLUG_RE = re.compile(r"\bslug(?:ify)?\b", re.I)
    REVERSE_RE = re.compile(r"\breverse\s+(?:the\s+)?words?\b", re.I)
    SORT_RE = re.compile(r"\bsort\s+(?:the\s+)?words?\b", re.I)
    VOWEL_RE = re.compile(r"\b(?:count\s+(?:the\s+)?)?vowels?\b", re.I)
    CONSONANT_RE = re.compile(r"\b(?:count\s+(?:the\s+)?)?consonants?\b", re.I)

    def handle(self, text):
        """Apply the requested string transformation.

        Returns the transformed text (or a count), or None when the message
        is not a string-crafting request.
        """
        try:
            if not text or not text.strip():
                return None
            low = text.lower()

            if "palindrome" in low:
                return self._palindrome(text)

            if self.SLUG_RE.search(low):
                target = self._target(text, self.SLUG_RE)
                if not target:
                    return None
                return f"Slug: {self._slug(target)}"

            if self.CAMEL_RE.search(low):
                target = self._target(text, self.CAMEL_RE)
                if not target:
                    return None
                return f"Camel case: {self._camel(target)}"

            if self.SNAKE_RE.search(low):
                target = self._target(text, self.SNAKE_RE)
                if not target:
                    return None
                return f"Snake case: {self._snake(target)}"

            if self.KEBAB_RE.search(low):
                target = self._target(text, self.KEBAB_RE)
                if not target:
                    return None
                return f"Kebab case: {self._kebab(target)}"

            if self.TITLE_RE.search(low):
                target = self._target(text, self.TITLE_RE)
                if not target:
                    return None
                return f"Title case: {self._title(target)}"

            if self.REVERSE_RE.search(low):
                target = self._target(text, self.REVERSE_RE)
                if not target:
                    return None
                words = self._words(target)
                if not words:
                    return None
                return f"Reversed words: {' '.join(reversed(words))}"

            if self.SORT_RE.search(low):
                target = self._target(text, self.SORT_RE)
                if not target:
                    return None
                words = self._words(target)
                if not words:
                    return None
                return f"Sorted words: {' '.join(sorted(words, key=str.lower))}"

            if self.VOWEL_RE.search(low) or self.CONSONANT_RE.search(low):
                target = self._target(text, self.VOWEL_RE if self.VOWEL_RE.search(low)
                                      else self.CONSONANT_RE)
                if not target:
                    return None
                letters = [char for char in target if char.isalpha()]
                vowels = sum(1 for char in letters if char.lower() in "aeiou")
                consonants = len(letters) - vowels
                parts = []
                if self.VOWEL_RE.search(low):
                    parts.append(f"{vowels} vowels")
                if self.CONSONANT_RE.search(low):
                    parts.append(f"{consonants} consonants")
                if not parts:
                    return None
                return ", ".join(parts) + "."

            return None
        except Exception:
            return None

    def _palindrome(self, text):
        """Answer 'is "racecar" a palindrome?'."""
        target = self._quoted(text)
        if not target:
            # The word sits between 'is' and 'palindrome'; it needs at least
            # two letters so 'is a palindrome' does not read the article 'a'
            # as the word being tested.
            match = re.search(r"\b(?:is|are)\s+([A-Za-z0-9']{2,})\s+(?:an?\s+)?palindrome\b",
                               text, re.I)
            target = match.group(1).strip() if match else None
        if not target:
            return None
        clean = re.sub(r"[^a-z0-9]", "", target.lower())
        if not clean:
            return None
        ok = clean == clean[::-1]
        return f"'{target}' {'is' if ok else 'is not'} a palindrome."

    def _target(self, text, command_re):
        """The text the command applies to.

        A quoted string wins; then a colon; then the words that follow the
        command ('camel case of hello world'); and finally the words that
        come before it ('convert hello world to camel case').
        """
        quoted = self._quoted(text)
        if quoted:
            return quoted
        if ":" in text:
            tail = text.split(":", 1)[1].strip()
            if tail:
                return tail
        match = command_re.search(text)
        if not match:
            return None
        tail = text[match.end():].strip()
        tail = re.sub(r"^(?:are|is|in|of|for|from|to)\s+", "", tail, flags=re.I)
        tail = tail.strip(" :-\"'")
        if tail:
            return tail
        head = text[:match.start()].strip()
        head = re.sub(r"^(?:please\s+)?(?:convert|change|make|turn|rewrite|write)\s+",
                      "", head, flags=re.I)
        head = re.sub(r"\s+(?:to|in|as|into)\s*$", "", head, flags=re.I)
        head = head.strip(" :-\"'")
        return head or None

    @staticmethod
    def _quoted(text):
        """Return the content of the first quoted string, if there is one."""
        match = re.search(r'"([^"]*)"', text)
        if match and match.group(1).strip():
            return match.group(1).strip()
        match = re.search(r"(?<![A-Za-z])'([^']*)'", text)
        if match and match.group(1).strip():
            return match.group(1).strip()
        return None

    @staticmethod
    def _words(text):
        """Split text into words, also splitting camelCase and PascalCase."""
        out = []
        for part in re.split(r"[^A-Za-z0-9]+", text):
            if not part:
                continue
            pieces = re.findall(r"[A-Z]+(?![a-z])|[A-Z][a-z0-9]*|[a-z0-9]+", part)
            out.extend(pieces or [part])
        return out

    @classmethod
    def _slug(cls, text):
        """Lower-case, hyphen separated, no punctuation."""
        return "-".join(word.lower() for word in cls._words(text))

    @classmethod
    def _camel(cls, text):
        """lowerCamelCase."""
        words = cls._words(text)
        if not words:
            return ""
        head = words[0].lower()
        tail = [word.capitalize() for word in words[1:]]
        return head + "".join(tail)

    @classmethod
    def _snake(cls, text):
        """snake_case."""
        return "_".join(word.lower() for word in cls._words(text))

    @classmethod
    def _kebab(cls, text):
        """kebab-case."""
        return "-".join(word.lower() for word in cls._words(text))

    @classmethod
    def _title(cls, text):
        """Title Case."""
        return " ".join(word.capitalize() for word in cls._words(text))


# ============================================================================
# 6. SEQUENCES - series sums, nth terms, Fibonacci
# ============================================================================


class SequenceTool:
    """Series maths: sums and terms of arithmetic and geometric series,
    sums of natural numbers, and Fibonacci numbers.

    Recognises 'sum of the first 10 natural numbers', 'sum of arithmetic
    series 2,4,6,...,20', 'sum of geometric series 1,2,4,...,64', 'the 10th
    term of the arithmetic series 2,4,6,...' and 'fibonacci number 20'.
    Returns the value with the working, or None when the message is not about
    a sequence.
    """

    FIB_RE = re.compile(r"\bfibonacci\b[^0-9]*(\d+)\b|\b(\d+)(?:st|nd|rd|th)?\s+fibonacci\b",
                        re.I)
    NATURAL_RE = re.compile(
        r"\b(?:sum|total)\b[^0-9]*\b(?:first\s+)?(\d+)\s+"
        r"(?:natural|whole|counting)\s+numbers?\b", re.I)
    SERIES_RE = re.compile(
        r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)"
        r"\s*(?:,\s*)?\.{2,3}\s*,?\s*(-?\d+(?:\.\d+)?)?")
    PLAIN_SERIES_RE = re.compile(r"(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)+)")
    NTH_RE = re.compile(r"\b(\d+)(?:st|nd|rd|th)?\s+term\b", re.I)
    FIRST_N_RE = re.compile(r"\b(?:first\s+)?(\d+)\s+terms?\b", re.I)

    def handle(self, text):
        """Answer a sequence question.

        Returns one plain line with the computed value and its working, or
        None when the message is not about sequences.
        """
        try:
            if not text or not text.strip():
                return None
            low = text.lower()

            # Fibonacci first: 'fibonacci number 20'.
            match = self.FIB_RE.search(low)
            if match:
                number = int(match.group(1) or match.group(2))
                if number < 0 or number > 1000:
                    return None
                return f"Fibonacci number {number} is {self._fibonacci(number):,}."

            # 'sum of the first 10 natural numbers'.
            match = self.NATURAL_RE.search(low)
            if match:
                count = int(match.group(1))
                if count < 1 or count > 1000000:
                    return None
                if re.search(r"\bwhole\b", low) or re.search(r"\bcounting\b", low):
                    total = count * (count - 1) // 2
                    return (f"Sum of the first {count} whole numbers (0 to {count - 1}): "
                            f"{total:,} ({count} x {count - 1} / 2).")
                total = count * (count + 1) // 2
                return (f"Sum of the first {count} natural numbers: {total:,} "
                        f"({count} x {count + 1} / 2).")

            if not re.search(r"\bseries\b|\bprogression\b|\bsequence\b", low):
                return None

            series = self._series(low)
            if series is None:
                return None
            first, second, third, last, kind = series

            if kind == "geometric":
                return self._geometric(low, first, second, last)
            return self._arithmetic(low, first, second, third, last)
        except Exception:
            return None

    def _series(self, low):
        """Read the series out of the message.

        Returns (first, second, third, last, kind) or None. The kind is
        'geometric' or 'arithmetic'.
        """
        kind = None
        if "geometric" in low:
            kind = "geometric"
        elif "arithmetic" in low:
            kind = "arithmetic"

        match = self.SERIES_RE.search(low)
        if match:
            first = float(match.group(1))
            second = float(match.group(2))
            third = float(match.group(3))
            last = float(match.group(4)) if match.group(4) else None
            return first, second, third, last, kind or self._kind(first, second, third)

        # A plain comma separated list, but only when the message calls it a
        # series ('sum of the series 2, 4, 6').
        match = self.PLAIN_SERIES_RE.search(low)
        if match:
            values = [float(part) for part in re.findall(r"-?\d+(?:\.\d+)?", match.group(1))]
            if len(values) < 3:
                return None
            return values[0], values[1], values[2], None, kind or self._kind(values[0], values[1], values[2])
        return None

    @staticmethod
    def _kind(first, second, third):
        """Guess whether a series is arithmetic or geometric."""
        if abs((second - first) - (third - second)) < 1e-9 and second != first:
            return "arithmetic"
        if first != 0 and abs(second * second - first * third) < 1e-9:
            return "geometric"
        return "arithmetic"

    def _arithmetic(self, low, first, second, third, last):
        """Sum or nth term of an arithmetic series."""
        step = second - first
        count = None
        match = self.FIRST_N_RE.search(low)
        if match:
            count = int(match.group(1))
        elif last is not None and step != 0:
            exact = (last - first) / step
            if abs(exact - round(exact)) < 1e-9:
                count = int(round(exact)) + 1

        # The nth term.
        match = self.NTH_RE.search(low)
        if match:
            index = int(match.group(1))
            if index < 1 or index > 1000000:
                return None
            value = first + (index - 1) * step
            return (f"The {index}th term of the arithmetic series is "
                    f"{self._fmt(value)} (a + (n - 1) x d = "
                    f"{self._fmt(first)} + {index - 1} x {self._fmt(step)}).")

        if count is None:
            return None
        if count < 1 or count > 1000000:
            return None
        total = count * (2 * first + (count - 1) * step) / 2
        return (f"Sum of {count} terms of the arithmetic series "
                f"{self._fmt(first)}, {self._fmt(second)}, ...: {self._fmt(total)} "
                f"(n/2 x (2a + (n - 1) x d) = {count}/2 x "
                f"({self._fmt(2 * first)} + {count - 1} x {self._fmt(step)})).")

    def _geometric(self, low, first, second, last):
        """Sum of a geometric series."""
        if first == 0:
            return None
        ratio = second / first
        if abs(ratio - 1) < 1e-12:
            return None
        count = None
        match = self.FIRST_N_RE.search(low)
        if match:
            count = int(match.group(1))
        elif last is not None and ratio > 0:
            steps = math.log(last / first) / math.log(ratio)
            if abs(steps - round(steps)) < 1e-9:
                count = int(round(steps)) + 1
        if count is None or count < 1 or count > 100000:
            return None
        total = first * (ratio ** count - 1) / (ratio - 1)
        return (f"Sum of {count} terms of the geometric series "
                f"{self._fmt(first)}, {self._fmt(second)}, ...: {self._fmt(total)} "
                f"(a x (r^n - 1) / (r - 1) = {self._fmt(first)} x "
                f"({self._fmt(ratio)}^{count} - 1) / {self._fmt(ratio - 1)}).")

    @staticmethod
    def _fibonacci(n):
        """The n-th Fibonacci number (F0 = 0, F1 = 1)."""
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        return a

    @staticmethod
    def _fmt(value):
        """Format a number without a pointless trailing .0."""
        if abs(value - round(value)) < 1e-9 and abs(value) < 1e15:
            return str(int(round(value)))
        return f"{value:.4f}".rstrip("0").rstrip(".")


# ============================================================================
# 7. RATIOS - simplify, scale, percentage change
# ============================================================================


class RatioTool:
    """Ratios between two numbers.

    Recognises 'simplify 12:18', 'ratio of 3 to 4', 'scale 3:4 to 6:8' and
    'percentage change from 80 to 100'. Returns the simplified ratio or the
    computed change with its working, or None when the message is not about
    ratios.
    """

    SIMPLIFY_RE = re.compile(
        r"\bsimplif(?:y|ied|ication)\b.*?(-?\d+(?:\.\d+)?)\s*:\s*(-?\d+(?:\.\d+)?)", re.I)
    RATIO_RE = re.compile(
        r"\bratio\s+of\s+(-?\d+(?:\.\d+)?)\s+to\s+(-?\d+(?:\.\d+)?)", re.I)
    SCALE_RE = re.compile(
        r"\bscale\b.*?(-?\d+(?:\.\d+)?)\s*:\s*(-?\d+(?:\.\d+)?)\s+to\s+"
        r"(-?\d+(?:\.\d+)?)\s*:\s*(-?\d+(?:\.\d+)?)", re.I)
    CHANGE_RE = re.compile(
        r"\bpercent(?:age)?\s+(?:change|increase|decrease|difference)\b"
        r".*?\bfrom\s+(-?\d+(?:\.\d+)?)\s+to\s+(-?\d+(?:\.\d+)?)", re.I)

    def handle(self, text):
        """Answer a ratio question.

        Returns one plain line with the result and its working, or None when
        the message is not about ratios.
        """
        try:
            if not text or not text.strip():
                return None
            low = text.lower()

            match = self.SIMPLIFY_RE.search(low)
            if match:
                return self._simplify(float(match.group(1)), float(match.group(2)))

            match = self.SCALE_RE.search(low)
            if match:
                return self._scale(*[float(part) for part in match.groups()])

            match = self.RATIO_RE.search(low)
            if match:
                return self._ratio(float(match.group(1)), float(match.group(2)))

            match = self.CHANGE_RE.search(low)
            if match:
                return self._change(float(match.group(1)), float(match.group(2)))

            return None
        except Exception:
            return None

    def _simplify(self, first, second):
        """Reduce 'a:b' to its smallest whole-number form."""
        if first == 0 or second == 0:
            return None
        divisor = math.gcd(int(first * 1000), int(second * 1000)) / 1000
        if divisor <= 0:
            return None
        left, right = first / divisor, second / divisor
        if abs(left - round(left)) < 1e-9 and abs(right - round(right)) < 1e-9:
            left, right = int(round(left)), int(round(right))
            return f"{self._fmt(first)}:{self._fmt(second)} simplifies to {left}:{right} (divided by {self._fmt(divisor)})."
        return (f"{self._fmt(first)}:{self._fmt(second)} simplifies to "
                f"{self._fmt(left)}:{self._fmt(right)} (divided by {self._fmt(divisor)}).")

    def _ratio(self, first, second):
        """State 'a to b' as a ratio, a fraction and a decimal."""
        if second == 0:
            return None
        value = first / second
        return (f"The ratio of {self._fmt(first)} to {self._fmt(second)} is "
                f"{self._fmt(first)}:{self._fmt(second)} = "
                f"{self._fmt(first)}/{self._fmt(second)} = {self._fmt(value)}.")

    def _scale(self, first, second, third, fourth):
        """Scale the ratio first:second into third:fourth."""
        if first == 0 or second == 0:
            return None
        factor_one = third / first
        factor_two = fourth / second
        if abs(factor_one - factor_two) < 1e-9:
            factor = factor_one
            return (f"Scaling {self._fmt(first)}:{self._fmt(second)} to "
                    f"{self._fmt(third)}:{self._fmt(fourth)} multiplies every part by "
                    f"{self._fmt(factor)} ({self._fmt(first)} becomes {self._fmt(third)}, "
                    f"{self._fmt(second)} becomes {self._fmt(fourth)}).")
        return (f"Scaling {self._fmt(first)}:{self._fmt(second)} to "
                f"{self._fmt(third)}:{self._fmt(fourth)} does not keep one factor: "
                f"{self._fmt(first)} x {self._fmt(factor_one)} = {self._fmt(third)} but "
                f"{self._fmt(second)} x {self._fmt(factor_two)} = {self._fmt(fourth)}.")

    def _change(self, old, new):
        """Percentage change between two values."""
        if old == 0:
            return None
        change = (new - old) / old * 100
        word = "increase" if change > 0 else "decrease" if change < 0 else "change"
        sign = "+" if change > 0 else ""
        return (f"From {self._fmt(old)} to {self._fmt(new)} is a {sign}"
                f"{self._fmt(change)}% {word} "
                f"({self._fmt(new - old)} / {self._fmt(old)} x 100).")

    @staticmethod
    def _fmt(value):
        """Format a number without a pointless trailing .0."""
        if abs(value - round(value)) < 1e-9 and abs(value) < 1e15:
            return str(int(round(value)))
        return f"{value:.4f}".rstrip("0").rstrip(".")


# ============================================================================
# 9. SEQUENCE COMPLETION - arithmetic, geometric, Fibonacci, squares, cubes
# ============================================================================


class SequenceCompletionTool:
    """Complete common number sequences and explain the rule.

    Recognises arithmetic (constant difference), geometric (constant ratio),
    Fibonacci-like (sum of previous two), square (n^2), cube (n^3), and
    n*(n+1) (pronic) sequences from a short list of starting terms.
    """

    _SEQ_RE = re.compile(
        r"^\s*(?:complete|next|what is the next|what comes after|"
        r"continue|missing number|sequence)\b.*?(\d[\d\s,]*\d)\s*$",
        re.IGNORECASE,
    )
    _NUMBERS_RE = re.compile(r"-?\d+")

    def handle(self, text):
        low = (text or "").strip().lower()
        if not any(w in low for w in ("sequence", "next", "missing",
                                       "continue", "complete")):
            return None
        m = self._SEQ_RE.search(text)
        if not m:
            return None
        nums = [int(x) for x in self._NUMBERS_RE.findall(m.group(1))]
        if len(nums) < 3:
            return None
        rule, nxt = self._solve(nums)
        if rule is None:
            return None
        joined = ", ".join(str(n) for n in nums)
        return (f"The next number after {joined} is {nxt}. Rule: {rule}.")

    def _solve(self, nums):
        """Try each sequence family in order; return (rule_description, next)."""
        # Arithmetic: constant difference.
        diffs = [nums[i + 1] - nums[i] for i in range(len(nums) - 1)]
        if len(set(diffs)) == 1:
            return (f"add {diffs[0]} each time", nums[-1] + diffs[0])

        # Geometric: constant ratio (avoid division by zero).
        if all(n != 0 for n in nums):
            ratios = [nums[i + 1] / nums[i] for i in range(len(nums) - 1)]
            if all(abs(r - ratios[0]) < 1e-9 for r in ratios):
                r = ratios[0]
                return (f"multiply by {r} each time", nums[-1] * r)

        # Fibonacci-like: each term is the sum of the previous two.
        if all(nums[i] == nums[i - 1] + nums[i - 2]
               for i in range(2, len(nums))):
            return ("each term is the sum of the previous two", nums[-1] + nums[-2])

        # Squares: n^2 starting at 1.
        if all(nums[i] == (i + 1) ** 2 for i in range(len(nums))):
            n = len(nums) + 1
            return ("squares of consecutive integers (n^2)", n * n)

        # Cubes: n^3 starting at 1.
        if all(nums[i] == (i + 1) ** 3 for i in range(len(nums))):
            n = len(nums) + 1
            return ("cubes of consecutive integers (n^3)", n * n * n)

        # Pronic / n*(n+1): 2, 6, 12, 20, 30...
        if all(nums[i] == (i + 1) * (i + 2) for i in range(len(nums))):
            n = len(nums) + 1
            return ("n times (n + 1)", n * (n + 1))

        # Powers of a constant base: 3, 9, 27, 81...
        if all(n != 0 for n in nums):
            base = nums[1] / nums[0]
            if abs(base - round(base)) < 1e-9 and base != 1:
                base = int(round(base))
                if all(nums[i] == base ** (i + 1) for i in range(len(nums))):
                    n = len(nums) + 1
                    return (f"powers of {base} (base^n)", base ** n)

        return None, None


# ============================================================================
# 10. CLOCK MATH - mirror times, hand angles, day-of-week offsets
# ============================================================================


class ClockMathTool:
    """Answer clock and calendar questions from a short phrase.

    Handles mirror-clock times, the angle between hour and minute hands, and
    day-of-week offsets (``N days from weekday``).
    """

    _MIRROR_RE = re.compile(
        r"mirror.*?(\d{1,2})\s*:?\s*(\d{2})\s*(am|pm)?|"
        r"(\d{1,2})\s*:?\s*(\d{2})\s*(am|pm)?.*?mirror",
        re.IGNORECASE,
    )
    _ANGLE_RE = re.compile(
        r"(?:angle|degrees).*?(\d{1,2})\s*:?\s*(\d{2})|"
        r"(\d{1,2})\s*:?\s*(\d{2}).*?(?:angle|degrees)",
        re.IGNORECASE,
    )
    _DAYS_RE = re.compile(
        r"(\d+)\s+days?\s+(?:from|after)\s+(monday|tuesday|wednesday|thursday|"
        r"friday|saturday|sunday)",
        re.IGNORECASE,
    )
    _WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday",
                 "saturday", "sunday")

    def handle(self, text):
        low = (text or "").strip().lower()
        if not any(w in low for w in ("clock", "mirror", "angle", "degree",
                                       "hand", "days from", "days after",
                                       "weekday")):
            return None

        m = self._MIRROR_RE.search(text)
        if m:
            groups = m.groups()
            h = int(groups[0] or groups[3])
            minute = int(groups[1] or groups[4])
            mirrored = self._mirror_time(h, minute)
            return (f"In a mirror, {h:02d}:{minute:02d} looks like "
                    f"{mirrored}.")

        m = self._ANGLE_RE.search(text)
        if m:
            groups = m.groups()
            h = int(groups[0] or groups[3])
            minute = int(groups[1] or groups[4])
            angle = self._clock_angle(h, minute)
            return (f"At {h:02d}:{minute:02d}, the angle between the hour and "
                    f"minute hands is {angle} degrees.")

        m = self._DAYS_RE.search(text)
        if m:
            n = int(m.group(1))
            start = m.group(2).lower()
            idx = self._WEEKDAYS.index(start)
            result = self._WEEKDAYS[(idx + n) % 7]
            return (f"{n} days from {start.capitalize()} is {result.capitalize()}.")

        return None

    @staticmethod
    def _mirror_time(hour, minute):
        """Mirror a clock time horizontally."""
        total = hour * 60 + minute
        mirrored_total = (720 - total) % 720
        if mirrored_total == 0:
            mirrored_total = 720
        mh = mirrored_total // 60 or 12
        mm = mirrored_total % 60
        return f"{mh}:{mm:02d}"

    @staticmethod
    def _clock_angle(hour, minute):
        """Smaller angle between hour and minute hands."""
        hour = hour % 12
        minute_angle = minute * 6
        hour_angle = hour * 30 + minute * 0.5
        angle = abs(hour_angle - minute_angle)
        if angle > 180:
            angle = 360 - angle
        if abs(angle - round(angle)) < 1e-9:
            return int(round(angle))
        return f"{angle:.1f}"


# ============================================================================
# 11. UNIT LOGIC - weight/volume/density comparisons (kilogram riddles, etc.)
# ============================================================================


class UnitLogicTool:
    """Answer unit-logic riddles where the intuitive answer is wrong.

    Handles "which is heavier: a kilogram of X or a kilogram of Y" (same mass,
    different volume/density) and the same question with *different* units
    ("a kilogram of feathers or a pound of iron"), which is a real comparison
    and must be computed rather than declared a tie.
    """

    # Mass of one unit, in kilograms.
    _MASS = {"kilogram": 1.0, "kg": 1.0, "gram": 0.001, "g": 0.001,
             "pound": 0.45359237, "lb": 0.45359237, "lbs": 0.45359237,
             "ounce": 0.028349523125, "oz": 0.028349523125}
    _UNIT = r"(?:kilograms?|kg|grams?|g|pounds?|lbs?|ounces?|oz)"
    _UNIT_LOGIC_RE = re.compile(
        r"\b(?:which is heavier|which weighs more|which is lighter)\b.*?"
        r"(?P<q1>\d+(?:\.\d+)?)?\s*(?P<u1>" + _UNIT + r")\s+of\s+(?:a\s+)?(?P<i1>[a-z]+)\b.*?"
        r"(?P<q2>\d+(?:\.\d+)?)?\s*(?P<u2>" + _UNIT + r")\s+of\s+(?:a\s+)?(?P<i2>[a-z]+)\b",
        re.IGNORECASE,
    )

    @classmethod
    def _unit_key(cls, unit):
        unit = unit.lower()
        if unit in cls._MASS:
            return unit
        if unit.endswith("s") and unit[:-1] in cls._MASS:
            return unit[:-1]
        return unit

    @staticmethod
    def _fmt(value):
        return f"{value:g}"

    def handle(self, text):
        low = (text or "").strip().lower()
        if not any(w in low for w in ("heavier", "weighs more", "lighter",
                                      "kilogram", "kg", "gram", "pound", "ounce")):
            return None
        m = self._UNIT_LOGIC_RE.search(text)
        if not m:
            return None
        q1 = float(m.group("q1") or 1)
        q2 = float(m.group("q2") or 1)
        u1 = m.group("u1").lower()
        u2 = m.group("u2").lower()
        item_a, item_b = m.group("i1"), m.group("i2")
        mass_a = q1 * self._MASS[self._unit_key(u1)]
        mass_b = q2 * self._MASS[self._unit_key(u2)]
        amount_a = f"{self._fmt(q1)} {u1}"
        amount_b = f"{self._fmt(q2)} {u2}"

        if abs(mass_a - mass_b) < 1e-9:
            return (f"They weigh the same: {amount_a} of {item_a} and {amount_b} of "
                    f"{item_b} have the same mass. Their volume differs (density is "
                    f"what changes), but the weight is identical.")
        asked_lighter = "lighter" in low
        a_is_heavier = mass_a > mass_b
        heavier = (f"{amount_a} of {item_a}" if a_is_heavier
                   else f"{amount_b} of {item_b}")
        lighter = (f"{amount_b} of {item_b}" if a_is_heavier
                   else f"{amount_a} of {item_a}")
        winner = lighter if asked_lighter else heavier
        word = "lighter" if asked_lighter else "heavier"
        return (f"{winner.capitalize()} is {word}: {amount_a} is {self._fmt(mass_a)} kg "
                f"and {amount_b} is {self._fmt(mass_b)} kg.")


# ============================================================================
# 12. REGISTRY - the tools, in the order the brain should try them
# ============================================================================

EXTRA_TOOLS = [
    SequenceTool,
    SequenceCompletionTool,
    DateMathTool,
    NumberBaseTool,
    TextStatsTool,
    StringCraftTool,
    StatisticsTool,
    RatioTool,
    ClockMathTool,
    UnitLogicTool,
]
