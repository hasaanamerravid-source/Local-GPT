"""Tests for the offline code-generation layer in codegen.py.

Covers the public API: LANGUAGES, looks_like_code_request, detect_language,
generate and format_answer, plus a broad sweep over the curated snippet
library.

Run with:  python test_codegen.py
"""

import codegen
from codegen import (
    LANGUAGES,
    detect_language,
    format_answer,
    generate,
    looks_like_code_request,
    strong_code_request,
)


def check(label, actual, expected):
    global PASS, FAIL
    if actual == expected:
        PASS += 1
        print(f"  [PASS] {label}")
    else:
        FAIL += 1
        print(f"  [FAIL] {label}\n         expected: {expected!r}\n         actual:   {actual!r}")


def check_true(label, condition):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  [PASS] {label}")
    else:
        FAIL += 1
        print(f"  [FAIL] {label}")


PASS = 0
FAIL = 0


def test_languages():
    print("languages")
    check("LANGUAGES tuple", LANGUAGES,
          ("python", "typescript", "javascript", "html", "css", "bash", "sql", "java", "cpp"))
    check("LANGUAGES is a tuple", isinstance(LANGUAGES, tuple), True)


def test_looks_like_code_request():
    print("looks_like_code_request")
    code_asks = [
        "write a python function to reverse a string",
        "can you write a function that sorts a list",
        "show me a fibonacci function",
        "implement quicksort in python",
        "give me a snippet to read a json file",
        "write a bash script",
        "how do i write a sql query",
        "make an html form",
        "create a css button",
        "write a python class",
        "generate a regex for email validation",
        "write a java program",
        "write a c++ function",
    ]
    for prompt in code_asks:
        check_true(f"code request: {prompt!r}", looks_like_code_request(prompt))

    plain = [
        "what is the capital of France",
        "hello",
        "what is 2+2",
        "how are you",
        "tell me a joke",
        "what is a dog",
        "who wrote hamlet",
        "what is the weather today",
    ]
    for prompt in plain:
        check(f"not a code request: {prompt!r}", looks_like_code_request(prompt), False)

    check("empty string is not code", looks_like_code_request(""), False)
    check("None is not code", looks_like_code_request(None), False)


def test_detect_language():
    cases = [
        ("write code in python", "python"),
        ("a py script", "python"),
        ("a javascript function", "javascript"),
        ("some js for the browser", "javascript"),
        ("a node server", "javascript"),
        ("an html page", "html"),
        ("some css styling", "css"),
        ("a bash script", "bash"),
        ("a shell command", "bash"),
        ("a terminal trick", "bash"),
        ("a sql query", "sql"),
        ("a java class", "java"),
        ("write some c++", "cpp"),
    ]
    for text, expected in cases:
        check(f"detect {expected}: {text!r}", detect_language(text), expected)

    check("detects none", detect_language("what is the capital of France"), None)
    check("short alias needs a word boundary", detect_language("a happy person"), None)


def test_generate_variety():
    prompts = [
        ("write a python function to reverse a string", "python"),
        ("show me fizzbuzz in python", "python"),
        ("write a function to check if a number is prime", "python"),
        ("implement a prime sieve up to 100 in python", "python"),
        ("write a python function to calculate the factorial of 6", "python"),
        ("python fibonacci function", "python"),
        ("how do i quicksort a list in python", "python"),
        ("python binary search", "python"),
        ("python read a file", "python"),
        ("python write json to a file", "python"),
        ("python read csv", "python"),
        ("python http get request with urllib", "python"),
        ("validate an email address with regex in python", "python"),
        ("python argparse cli", "python"),
        ("python decorator example", "python"),
        ("python generator example", "python"),
        ("write a javascript function to reverse a string", "javascript"),
        ("javascript fetch json from an api", "javascript"),
        ("javascript dom click event", "javascript"),
        ("javascript map and filter an array", "javascript"),
        ("javascript async await example", "javascript"),
        ("write javascript fibonacci", "javascript"),
        ("write javascript class rectangle", "javascript"),
        ("html boilerplate", "html"),
        ("html form", "html"),
        ("html table", "html"),
        ("css center a div", "css"),
        ("css flexbox layout", "css"),
        ("css responsive grid with media query", "css"),
        ("css button hover", "css"),
        ("bash for loop", "bash"),
        ("bash check if a file exists", "bash"),
        ("bash command line arguments", "bash"),
        ("bash backup files", "bash"),
        ("sql select query", "sql"),
        ("sql join tables", "sql"),
        ("sql group by", "sql"),
        ("sql insert into", "sql"),
        ("sql update table", "sql"),
        ("sql create table", "sql"),
        ("sql delete rows", "sql"),
        # --- new library breadth ---
        ("python sum a list of numbers", "python"),
        ("python sort an array of objects by a field", "python"),
        ("python enumerate a list with an index", "python"),
        ("python zip two lists together", "python"),
        ("python filter a list", "python"),
        ("python loop over a dictionary", "python"),
        ("python count word frequency", "python"),
        ("python pretty print json", "python"),
        ("python read environment variables", "python"),
        ("python generate a random password", "python"),
        ("python url encode a string", "python"),
        ("python base64 encode", "python"),
        ("python sha256 hash a string", "python"),
        ("python regex find all matches", "python"),
        ("python memoize a function", "python"),
        ("python dataclass example", "python"),
        ("python context manager", "python"),
        ("python logging example", "python"),
        ("python unit test", "python"),
        ("python class inheritance", "python"),
        ("python append to a file", "python"),
        ("python count words", "python"),
        ("python read a file line by line", "python"),
        ("javascript sum an array", "javascript"),
        ("javascript remove duplicates from an array", "javascript"),
        ("javascript sort an array of objects by property", "javascript"),
        ("javascript loop over an object", "javascript"),
        ("javascript spread operator", "javascript"),
        ("javascript template literal", "javascript"),
        ("javascript reduce an array", "javascript"),
        ("javascript promise all", "javascript"),
        ("javascript settimeout delay", "javascript"),
        ("javascript localstorage", "javascript"),
        ("javascript try catch error handling", "javascript"),
        ("javascript queryselector", "javascript"),
        ("javascript closure example", "javascript"),
        ("html link css stylesheet", "html"),
        ("html image tag", "html"),
        ("css variables custom properties", "css"),
        ("css dark mode prefers color scheme", "css"),
        ("css card style", "css"),
        ("bash loop over files", "bash"),
        ("bash rename files", "bash"),
        ("bash read user input", "bash"),
        ("sql order by limit", "sql"),
        ("sql count rows", "sql"),
        ("sql distinct values", "sql"),
        ("sql subquery", "sql"),
        ("sql create index", "sql"),
        ("write a hello world program in java", "java"),
        ("java for loop", "java"),
        ("java fibonacci", "java"),
        ("java sort an array", "java"),
        ("java read a file", "java"),
        ("java fizzbuzz", "java"),
        ("java rendering optimization", "java"),
        ("java frustum culling", "java"),
        ("java vbo render", "java"),
        ("java shader uniform cache", "java"),
        ("hello world in c++", "cpp"),
        ("c++ for loop", "cpp"),
        ("c++ vector example", "cpp"),
        ("c++ sort a vector", "cpp"),
        ("c++ read a file", "cpp"),
        # --- TypeScript ---
        ("hello world in typescript", "typescript"),
        ("typescript interface example", "typescript"),
        ("typescript type alias", "typescript"),
        ("typescript class example", "typescript"),
        ("typescript map and filter array", "typescript"),
        ("typescript find element", "typescript"),
        ("typescript fetch json api", "typescript"),
        ("typescript promise delay", "typescript"),
        ("typescript generic function", "typescript"),
        ("typescript type guard", "typescript"),
        ("typescript enum example", "typescript"),
        ("typescript destructure object", "typescript"),
        ("typescript optional chaining", "typescript"),
        ("typescript readonly array", "typescript"),
        # --- new library breadth ---
        ("python pathlib read write file", "python"),
        ("python type hints function", "python"),
        ("python asyncio gather", "python"),
        ("python itertools chain", "python"),
        ("python namedtuple example", "python"),
        ("python deque maxlen", "python"),
        ("python tempfile example", "python"),
        ("python property getter setter", "python"),
        ("python classmethod staticmethod", "python"),
        ("python enum class", "python"),
        ("python sqlite database", "python"),
        ("python path exists mkdir", "python"),
        ("javascript find element in array", "javascript"),
        ("javascript array every some", "javascript"),
        ("javascript object keys values", "javascript"),
        ("javascript set and map", "javascript"),
        ("javascript flatmap flatten", "javascript"),
        ("javascript intl currency format", "javascript"),
        ("javascript slice splice", "javascript"),
        ("bash environment variable", "bash"),
        ("bash read file line by line", "bash"),
        ("bash function example", "bash"),
        ("bash pipeline sort uniq", "bash"),
        ("sql window function rank", "sql"),
        ("sql common table expression", "sql"),
        ("sql case when", "sql"),
        ("sql union combine", "sql"),
        ("sql like wildcard", "sql"),
        ("java arraylist example", "java"),
        ("java hashmap example", "java"),
        ("java stream filter", "java"),
        ("c++ string example", "cpp"),
        ("c++ map example", "cpp"),
        ("c++ class inheritance", "cpp"),
        ("html select dropdown", "html"),
        ("html button element", "html"),
        ("css position absolute", "css"),
        ("css animation keyframes", "css"),
    ]
    for prompt, expected_language in prompts:
        result = generate(prompt)
        if result is None:
            check(f"generates {expected_language}: {prompt!r}", result, "a result")
            continue
        check(f"language for {prompt!r}", result["language"], expected_language)
        check_true(f"code for {prompt!r}", bool(result["code"].strip()))
        check_true(f"explanation for {prompt!r}", bool(result["explanation"].strip()))


def test_generate_parameters():
    result = generate("write a python function to calculate the factorial of 7")
    check_true("factorial mentions 7", "7" in result["code"])
    check_true("factorial explanation mentions 7", "7" in result["explanation"])

    result = generate("python prime sieve up to 200")
    check_true("sieve uses 200", "200" in result["code"])

    result = generate("show me fizzbuzz up to 30 in python")
    check_true("fizzbuzz uses 30", "30" in result["code"])


def test_generate_none():
    check("plain factual question", generate("what is the capital of France"), None)
    check("greeting", generate("hello"), None)
    check("arithmetic", generate("what is 2+2"), None)
    check("unrelated code ask", generate("write a poem about the sea"), None)


def test_matching_robustness():
    print("matching robustness")
    # Inflection and articles must not change the outcome.
    a = generate("write a python function that reverses a string")
    b = generate("write a python function to reverse the string")
    check_true("inflected request matches", a is not None and a["language"] == "python")
    check_true("article/inflection insensitive", a and b and a["code"] == b["code"])

    # A topic word must not fire inside a longer, unrelated word.
    from codegen import _tokens
    check("whole-word tokenising", _tokens("classic griddle"), ["classic", "griddle"])

    # Synonyms and plural forms should still route correctly.
    check("plural sorts the list", (generate("write python that sorts the list") or {}).get("language"),
          "python")
    check("plural loop over files", (generate("bash loop over the files") or {}).get("language"),
          "bash")

    # A clear code request that the library cannot serve returns None from
    # generate (so the caller can show help), but is still recognised as code.
    unmatched = "write a python function to send an email report"
    check("unmatched snippet returns None", generate(unmatched), None)
    check_true("unmatched ask is still a code request", looks_like_code_request(unmatched))


def test_help_answer():
    print("help answer")
    text = codegen.help_answer()
    for lang in LANGUAGES:
        check_true(f"help lists {lang}", lang in text)
    check_true("help lists snippet topics",
               "reverse a string" in text and "fizzbuzz" in text)
    check_true("help is honest", "don't have a ready-made snippet" in text)


def test_strong_code_request():
    print("strong code request")
    definite = [
        "write a python function to send an email report",
        "write a function to parse a log file",
        "how do i write a sql query",
        "make an html form",
        "write a c++ program",
        "give me a regex for phone numbers",
    ]
    for prompt in definite:
        check_true(f"strong code: {prompt!r}", strong_code_request(prompt))

    chat = [
        "make a list of groceries",
        "create a list of ideas for a party",
        "write a poem about the sea",
        "i want to write a book",
        "tell me a joke",
        "how are you",
    ]
    for prompt in chat:
        check(f"not strong code: {prompt!r}", strong_code_request(prompt), False)


def test_format_answer():
    result = generate("write a python function to reverse a string")
    output = format_answer(result)
    check_true("contains a python fence", "```python" in output)
    check_true("contains the code", "def reverse" in output)
    check_true("ends with a closing fence", output.rstrip().endswith("```"))
    first_line = output.splitlines()[0]
    check_true("starts with an explanation line", first_line != "" and not first_line.startswith("```"))

    html = format_answer(generate("html boilerplate"))
    check_true("fence is tagged html", "```html" in html)

    empty = format_answer(None)
    check("formatting None is empty", empty, "")


def test_snippet_library():
    print("snippet library")
    snippets = codegen._SNIPPETS
    check_true("at least 45 snippets", len(snippets) >= 45)

    names = [s["name"] for s in snippets]
    check("snippet names are unique", len(names), len(set(names)))

    languages = {s["language"] for s in snippets}
    check("every language is covered", languages, set(LANGUAGES))

    for snippet in snippets:
        assert snippet["language"] in LANGUAGES, snippet["name"]
        if snippet["build"] is None:
            assert snippet["code"] and snippet["code"].strip(), snippet["name"]
            assert snippet["explanation"] and snippet["explanation"].strip(), snippet["name"]
        assert snippet["keywords"], snippet["name"]
    check_true("every snippet is well-formed", True)


def main():
    print("codegen tests")
    test_languages()
    test_looks_like_code_request()
    test_detect_language()
    test_generate_variety()
    test_generate_parameters()
    test_generate_none()
    test_matching_robustness()
    test_help_answer()
    test_strong_code_request()
    test_format_answer()
    test_snippet_library()

    print()
    print(f"summary: {PASS} passed, {FAIL} failed")
    print(f"snippets: {len(codegen._SNIPPETS)}")
    topics = sorted({s["name"] for s in codegen._SNIPPETS})
    print(f"covered topics ({len(topics)}): " + ", ".join(topics))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
