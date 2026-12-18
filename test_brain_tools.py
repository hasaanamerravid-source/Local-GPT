"""
Tests for the extra deterministic brain tools.

Run with:  py -3.11 test_brain_tools.py
No test framework needed - it counts its own passes and failures.
"""

from brain_tools_extra import (
    EXTRA_TOOLS,
    ClockMathTool,
    DateMathTool,
    NumberBaseTool,
    RatioTool,
    SequenceCompletionTool,
    SequenceTool,
    StatisticsTool,
    StringCraftTool,
    TextStatsTool,
    UnitLogicTool,
)

PASS = 0
FAIL = 0

# Nonsense that must never make a tool answer - and never make it raise.
NONSENSE = [
    "",
    "   ",
    "hello",
    "the sky is nice today",
    "?!?",
    "average of",
    "days between",
    "in binary",
    "count the words",
    "ratio of",
    "sum of the series",
    "\x00\x01",
    "a" * 500,
    "2024-13-45",
    "12:",
    ":12",
]


def check(label, got, expected):
    global PASS, FAIL
    ok = got == expected
    if ok:
        PASS += 1
        print(f"  ok   {label}")
    else:
        FAIL += 1
        print(f"  FAIL {label}\n         got:      {got!r}\n         expected: {expected!r}")


def check_true(label, got):
    check(label, bool(got), True)


def check_in(label, needle, haystack):
    check(label, needle in haystack, True)


def test_statistics():
    print("statistics")
    tool = StatisticsTool()

    check("mean", tool.handle("what is the average of 3, 7, 11, 15"), "Mean: 9.")
    check("median of an even list", tool.handle("median of 4 8 15 16 23 42"),
          "Median: 15.5.")
    check("mode", tool.handle("mode of 1, 2, 2, 3, 4"), "Mode: 2.")
    check("range", tool.handle("range of 3, 9, 27"), "Range: 24.")
    check("standard deviation", tool.handle("standard deviation of 2, 4, 6, 8"),
          "Standard deviation: 2.2361 (sqrt(20 / 4)).")
    check("variance", tool.handle("variance of 2, 4, 6, 8"),
          "Variance: 5 (sum of squared deviations 20 / 4).")
    check("count", tool.handle("how many numbers are in 1, 2, 3, 4, 5"), "Count: 5.")
    check("several statistics at once",
          tool.handle("mean, median and range of 3, 7, 11, 15"),
          "Mean: 9, Median: 9, Range: 12.")
    check("minimum and maximum", tool.handle("minimum and maximum of 3, 9, 27"),
          "Minimum: 3, Maximum: 27.")
    check("sum", tool.handle("sum of 3, 4, 5"), "Sum: 12.")
    check("negative numbers", tool.handle("average of -3, 7, 11"), "Mean: 5.")
    check("decimal numbers", tool.handle("average of 1.5, 2.5, 3.5"), "Mean: 2.5.")
    check("no repeated value has no mode",
          tool.handle("mode of 1, 2, 3"), "Mode: none (every value appears once).")

    answer = tool.handle("statistics for 1, 2, 3, 4, 5")
    check_in("statistics asks for everything", "Mean: 3", answer)
    check_in("statistics reports the count", "Count: 5", answer)
    check_in("statistics reports the range", "Range: 4", answer)

    # Not this tool's message.
    check("ordinary prose", tool.handle("the sky is nice today"), None)
    check("no list of numbers", tool.handle("average of apples and oranges"), None)
    check("empty message", tool.handle(""), None)
    check("nothing after the keyword", tool.handle("average of"), None)
    check("a date is not a list", tool.handle("average of 2024-01-01"), None)
    check("text measuring belongs elsewhere",
          tool.handle("how many words are in 1, 2, 3"), None)
    check("natural numbers belong elsewhere",
          tool.handle("sum of the first 10 natural numbers"), None)


def test_date_math():
    print("date maths")
    tool = DateMathTool()

    check("days between two dates",
          tool.handle("days between 2024-01-01 and 2024-03-01"),
          "60 days between 2024-01-01 and 2024-03-01 (8 weeks and 4 days).")
    check("days between across a leap year",
          tool.handle("days between 2024-01-01 and 2025-01-01"),
          "366 days between 2024-01-01 and 2025-01-01 (52 weeks and 2 days).")
    check("days after", tool.handle("what date is 30 days after 2024-02-01"),
          "30 days after 2024-02-01 is 2024-03-02 (Saturday).")
    check("days before", tool.handle("5 days before 2024-03-01"),
          "5 days before 2024-03-01 is 2024-02-25 (Sunday).")
    check("months after", tool.handle("2 months after 2024-01-31"),
          "2 months after 2024-01-31 is 2024-03-31 (Sunday).")
    check("days in a long month",
          tool.handle("how many days are in March 2024"), "March 2024 has 31 days.")
    check("days in a leap February",
          tool.handle("how many days are in February 2024"),
          "February 2024 has 29 days (leap year).")
    check("days in an ordinary February",
          tool.handle("how many days are in February 2023"), "February 2023 has 28 days.")
    check("day of the week", tool.handle("what day of the week was 2024-01-01"),
          "2024-01-01 was a Monday.")

    # Not this tool's message.
    check("ordinary prose", tool.handle("hello"), None)
    check("empty message", tool.handle(""), None)
    check("no date at all", tool.handle("what is the date"), None)
    check("an impossible date", tool.handle("days between 2024-02-30 and 2024-03-01"), None)
    check("nonsense month", tool.handle("how many days are in Smarch 2024"), None)


def test_number_base():
    print("number bases")
    tool = NumberBaseTool()

    check("decimal to binary", tool.handle("255 in binary"),
          "255 in binary is 11111111.")
    check("binary to decimal", tool.handle("1010 in decimal"),
          "1010 in binary is 10 in decimal.")
    check("hexadecimal to decimal", tool.handle("ff in hex"),
          "ff in hexadecimal is 255 in decimal.")
    check("decimal to hexadecimal", tool.handle("255 to hex"),
          "255 in hexadecimal is ff.")
    check("decimal to octal", tool.handle("convert 42 to base 8"),
          "42 in octal is 52.")
    check("decimal to binary again", tool.handle("10 in binary"),
          "10 in binary is 1010.")
    check("roman numerals", tool.handle("14 in roman numerals"),
          "14 in Roman numerals is XIV.")
    check("roman numerals back", tool.handle("XIV in roman numerals"),
          "XIV in Roman numerals is 14.")

    # Not this tool's message.
    check("ordinary prose", tool.handle("hello"), None)
    check("empty message", tool.handle(""), None)
    check("an unsupported base", tool.handle("255 in quinary"), None)
    check("a roman number that is out of range",
          tool.handle("5000 in roman numerals"), None)
    check("digits that no base can hold", tool.handle("zz in binary"), None)


def test_text_stats():
    print("text statistics")
    tool = TextStatsTool()

    check("words", tool.handle('count the words in "the quick brown fox"'), "4 words.")
    check("characters", tool.handle('how many characters in "hello world"'),
          "11 characters.")
    check("characters without spaces",
          tool.handle('how many characters without spaces in "hello world"'),
          "10 characters without spaces.")
    check("letters", tool.handle('how many letters in "abc def"'), "6 letters.")
    check("sentences", tool.handle('count the sentences in "One. Two. Three."'),
          "3 sentences.")
    check("paragraphs", tool.handle('how many paragraphs in "one\n\ntwo"'),
          "2 paragraphs.")
    check("lines", tool.handle('how many lines in "one line"'), "1 line.")
    check("words of a given length",
          tool.handle('how many 5 letter words are in "there are seven words here"'),
          "3 words of length 5.")
    check("a passage without quotes",
          tool.handle("word count of the quick brown fox"), "3 words.")
    check("a passage after a colon",
          tool.handle("how many words are in the passage: once upon a time"),
          "4 words.")

    answer = tool.handle('text statistics of "hello world"')
    check_in("every measurement is reported", "words: 2", answer)
    check_in("characters are reported", "characters: 11", answer)
    check_in("sentences are reported", "sentences: 1", answer)

    # Not this tool's message.
    check("ordinary prose", tool.handle("hello"), None)
    check("empty message", tool.handle(""), None)
    check("no passage to measure", tool.handle("count the words"), None)
    check("a question about numbers", tool.handle("how many numbers are in 1, 2, 3"), None)


def test_string_craft():
    print("string craft")
    tool = StringCraftTool()

    check("slugify", tool.handle('slugify "Hello World! Foo"'),
          "Slug: hello-world-foo")
    check("camel case", tool.handle("camel case of hello world"),
          "Camel case: helloWorld")
    check("camel case written before the command",
          tool.handle("convert hello world to camel case"),
          "Camel case: helloWorld")
    check("snake case", tool.handle("snake case of hello world"),
          "Snake case: hello_world")
    check("kebab case", tool.handle("kebab case of hello world"),
          "Kebab case: hello-world")
    check("title case", tool.handle("title case of hello world"),
          "Title case: Hello World")
    check("reverse words", tool.handle('reverse the words in "a b c"'),
          "Reversed words: c b a")
    check("sort words", tool.handle('sort the words alphabetically in "b a c"'),
          "Sorted words: a b c")
    check("vowels", tool.handle('count the vowels in "hello world"'), "3 vowels.")
    check("consonants", tool.handle('count the consonants in "hello world"'),
          "7 consonants.")
    check("palindrome", tool.handle('is "racecar" a palindrome'),
          "'racecar' is a palindrome.")
    check("not a palindrome", tool.handle('is "hello" a palindrome'),
          "'hello' is not a palindrome.")
    check("palindrome ignores spaces and punctuation",
          tool.handle('is "never odd or even" a palindrome'),
          "'never odd or even' is a palindrome.")

    # Not this tool's message.
    check("ordinary prose", tool.handle("hello"), None)
    check("empty message", tool.handle(""), None)
    check("nothing to transform", tool.handle("slugify"), None)
    check("a palindrome with no word", tool.handle("is a palindrome"), None)


def test_sequence():
    print("sequences")
    tool = SequenceTool()

    check("sum of natural numbers", tool.handle("sum of the first 10 natural numbers"),
          "Sum of the first 10 natural numbers: 55 (10 x 11 / 2).")
    check("sum of an arithmetic series",
          tool.handle("sum of arithmetic series 2,4,6,...,20"),
          "Sum of 10 terms of the arithmetic series 2, 4, ...: 110 "
          "(n/2 x (2a + (n - 1) x d) = 10/2 x (4 + 9 x 2)).")
    check("sum of a geometric series",
          tool.handle("sum of geometric series 1,2,4,...,64"),
          "Sum of 7 terms of the geometric series 1, 2, ...: 127 "
          "(a x (r^n - 1) / (r - 1) = 1 x (2^7 - 1) / 1).")
    check("first n terms of an arithmetic series",
          tool.handle("sum of the first 5 terms of the arithmetic series 2,4,6,..."),
          "Sum of 5 terms of the arithmetic series 2, 4, ...: 30 "
          "(n/2 x (2a + (n - 1) x d) = 5/2 x (4 + 4 x 2)).")
    check("the nth term", tool.handle("the 10th term of the arithmetic series 2,4,6,..."),
          "The 10th term of the arithmetic series is 20 (a + (n - 1) x d = 2 + 9 x 2).")
    check("fibonacci", tool.handle("fibonacci number 20"), "Fibonacci number 20 is 6,765.")
    check("fibonacci again", tool.handle("fibonacci 10"), "Fibonacci number 10 is 55.")

    # Not this tool's message.
    check("ordinary prose", tool.handle("hello"), None)
    check("empty message", tool.handle(""), None)
    check("a series with no terms", tool.handle("sum of the series"), None)
    check("a series with one term", tool.handle("sum of arithmetic series 2,..."), None)


def test_ratio():
    print("ratios")
    tool = RatioTool()

    check("simplify a ratio", tool.handle("simplify 12:18"),
          "12:18 simplifies to 2:3 (divided by 6).")
    check("simplify with the word ratio in front",
          tool.handle("simplify the ratio 12:18"),
          "12:18 simplifies to 2:3 (divided by 6).")
    check("a ratio of two numbers", tool.handle("ratio of 3 to 4"),
          "The ratio of 3 to 4 is 3:4 = 3/4 = 0.75.")
    check("scale a ratio", tool.handle("scale 3:4 to 6:8"),
          "Scaling 3:4 to 6:8 multiplies every part by 2 (3 becomes 6, 4 becomes 8).")
    check("percentage change upwards", tool.handle("percentage change from 80 to 100"),
          "From 80 to 100 is a +25% increase (20 / 80 x 100).")
    check("percentage change downwards", tool.handle("percentage change from 100 to 80"),
          "From 100 to 80 is a -20% decrease (-20 / 100 x 100).")

    # Not this tool's message.
    check("ordinary prose", tool.handle("hello"), None)
    check("empty message", tool.handle(""), None)
    check("a ratio with no numbers", tool.handle("ratio of"), None)
    check("division by zero", tool.handle("ratio of 3 to 0"), None)


def test_clock_math():
    print("clock maths")
    tool = ClockMathTool()
    check("hand angle at 3:30", tool.handle("what is the angle at 3:30"),
          "At 03:30, the angle between the hour and minute hands is 75 degrees.")
    check("mirror time", tool.handle("what does 3:00 look like in a mirror"),
          "In a mirror, 03:00 looks like 9:00.")
    check("day offset", tool.handle("what day is 10 days after Monday"),
          "10 days from Monday is Thursday.")
    check("not a clock question", tool.handle("hello"), None)


def test_unit_logic():
    print("unit logic")
    tool = UnitLogicTool()
    check("same unit weighs the same",
          tool.handle("which is heavier, a kilogram of feathers or a kilogram of iron"),
          "They weigh the same: 1 kilogram of feathers and 1 kilogram of iron have "
          "the same mass. Their volume differs (density is what changes), but the "
          "weight is identical.")
    answer = tool.handle("which is heavier, a kilogram of feathers or a pound of iron")
    check_in("a kilogram beats a pound", "feathers", answer)
    check_in("the verdict is heavier", "heavier", answer)
    check("the real masses are shown", "0.453592" in answer, True)
    answer = tool.handle("which is lighter, a pound of feathers or a kilogram of iron")
    check_in("the lighter one is named", "feathers", answer)
    check_in("the verdict is lighter", "lighter", answer)
    check("not a unit riddle", tool.handle("hello"), None)


def test_sequence_completion():
    print("sequence completion")
    tool = SequenceCompletionTool()
    check("arithmetic sequence", tool.handle("complete the sequence 2, 4, 6, 8"),
          "The next number after 2, 4, 6, 8 is 10. Rule: add 2 each time.")
    check("squares", tool.handle("what is the next number in 1 4 9 16"),
          "The next number after 1, 4, 9, 16 is 25. "
          "Rule: squares of consecutive integers (n^2).")
    check("not a sequence question", tool.handle("hello there"), None)


def test_date_convention():
    print("date convention")
    from brain import DateTimeTool

    # The two date tools must agree about the ambiguous slash format.
    for text in ("03/04/2024", "13/04/2024", "04/03/2024"):
        check(f"both tools agree on {text}",
              DateMathTool()._dates(text), DateTimeTool().all_dates(text))


def test_registry():
    print("registry")
    check("ten tools are exported", len(EXTRA_TOOLS), 10)
    check_true("every tool has a handle method",
               all(hasattr(tool, "handle") for tool in EXTRA_TOOLS))
    check_true("the tools are classes",
               all(isinstance(tool, type) for tool in EXTRA_TOOLS))

    for tool_class in EXTRA_TOOLS:
        name = tool_class.__name__
        tool = tool_class()
        for message in NONSENSE:
            try:
                answer = tool.handle(message)
            except Exception as exc:            # pragma: no cover - a failure
                check(f"{name} survives {message!r}", f"raised {exc!r}", None)
                continue
            check(f"{name} ignores {message!r}", answer, None)


def main():
    test_statistics()
    test_date_math()
    test_number_base()
    test_text_stats()
    test_string_craft()
    test_sequence()
    test_ratio()
    test_clock_math()
    test_unit_logic()
    test_sequence_completion()
    test_date_convention()
    test_registry()
    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
