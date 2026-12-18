# Evaluation question set

`questions.json` is the evaluation corpus for the local-gpt chatbot: 426
questions that exercise every layer of the assistant, each with the layer that
should answer it and the facts that answer must contain.

It is data only. The harness that runs it (`evaluate.py`) is a separate piece of
work and is not part of this directory.

```json
{
  "questions": [
    {
      "id": "math-001",
      "category": "math",
      "message": "what is 15 percent of 250",
      "expect_source": "brain/calculate",
      "expect_contains": ["37.5"],
      "expect_not_contains": []
    }
  ]
}
```

## Fields

| field | type | meaning |
| --- | --- | --- |
| `id` | string | unique, `<category>-<nnn>`, zero padded from `001`. Ids are also the order in which the harness should run the questions. |
| `category` | string | one of `math`, `unit`, `datetime`, `text`, `number`, `list`, `grammar`, `memory`, `knowledge`, `code`, `chat`, `web`. It is the *topic* of the question; `expect_source` is the *layer* that answers it, and the two do not always agree (an average is `math` but is computed by `brain/list`; a grammar question about prepositions is `grammar` but is answered from the knowledge base). |
| `message` | string | the exact text a user would type. Lower case, no trailing punctuation, natural chat style. |
| `expect_source` | string | the source tag the chatbot must report for this message. |
| `expect_contains` | list of strings | every string must appear somewhere in the reply, case-insensitively. Keep them short and factual: the exact number for arithmetic (`"37.5"`, `"1,048,576"`), one or two decisive words for a fact (`"photosynthesis"`, `"moving plates"`). |
| `expect_not_contains` | list of strings | strings that must *not* appear. Used sparingly, only where a specific wrong answer is plausible (a wrong number, a wrong entity). Three questions in this file use it. |

### Matching rules

* `expect_source` is compared **case-insensitively as a prefix** of the source
  string returned by `Chatbot.respond()`. The project appends diagnostic detail
  to some tags, so the prefix is what is stable:
  * `retrieval (words 0.83, cov 0.90)`
  * `phrase match (0.91)`
  * `web (duckduckgo)` / `web (wikipedia)`
  * `no-match` / `no-match (web)`
  * `brain/calculate`, `codegen`, `generated`, `brain/graph_define` are exact.
* `expect_contains` is a **case-insensitive substring** test against the reply.
  Numbers are written exactly as the tool prints them, including thousands
  separators (`"5,040"`, `"1,048,576"`) and trailing zeros (`"17.637"`).

## Source tags used here

| tag | meaning |
| --- | --- |
| `brain/calculate` | `brain.Calculator` - arithmetic, percentages, powers, roots. |
| `brain/convert` | `brain.UnitConverter` - length, mass, volume, data and temperature. |
| `brain/datetime` | `brain.DateTimeTool` - now, weekday of a date, days between two dates. |
| `brain/dates` | `brain_tools_extra.DateMathTool` - month lengths, date arithmetic. |
| `brain/number` | `brain.NumberTool` - primes, factorials, Fibonacci, gcd/lcm, combinations, permutations. |
| `brain/base` | `brain_tools_extra.NumberBaseTool` - binary/octal/hex/decimal and Roman numerals. |
| `brain/list` | `brain.ListTool` - sum, average, median, min, max, sort, product, range, variance, mode. |
| `brain/stats` | `brain_tools_extra.StatisticsTool` - all descriptive statistics at once, counts. |
| `brain/series` | `brain_tools_extra.SequenceTool` - sums and nth terms of series. |
| `brain/ratio` | `brain_tools_extra.RatioTool` - ratio simplification, scaling, percentage change. |
| `brain/text` | `brain.TextTool` - reverse, word/character count, palindrome, case, url encode/decode, hashes, find/replace. |
| `brain/textstats` | `brain_tools_extra.TextStatsTool` - sentences, paragraphs, words of a given length. |
| `brain/strings` | `brain_tools_extra.StringCraftTool` - slug, camelCase, snake_case, kebab-case, vowels, word order. |
| `brain/grammar_correct` | `brain.GrammarEngine.find_errors` - the rule based corrections. |
| `brain/grammar_tense` | `brain.GrammarEngine.detect_tense` - which tense a sentence is in. |
| `brain/remember` | the brain stores a fact or a note. |
| `brain/recall` | the brain reads back what it stored. |
| `brain/capabilities` | the bot describing what it can do. |
| `brain/graph_define`, `brain/graph_isa`, `brain/graph_path` | knowledge-graph answers (used by the project, not in this file). |
| `codegen` | the curated snippet library in `codegen.py` answered first. |
| `codegen/help` | a clear code request the snippet library cannot serve. |
| `retrieval` | the TF-IDF retriever over `knowledge.json` (+ `science.json`). |
| `generated` | the small local language model. |
| `web` | the opt-in web lookup (`allow_web=True`). |
| `no-match` | nothing could answer the message. |

## How the harness should use it

```python
from chatbot import Chatbot

bot = Chatbot("knowledge.json", use_gpt=True, allow_web=True)
for q in questions["questions"]:
    reply, source, trace = bot.respond(q["message"], session="eval")
    assert source.lower().startswith(q["expect_source"].lower())
    for needle in q["expect_contains"]:
        assert needle.lower() in reply.lower()
    for needle in q["expect_not_contains"]:
        assert needle.lower() not in reply.lower()
```

Use `respond()` (not `_answer_core()`) if you also want the conversation
history and the decomposition of compound messages to be exercised.

### Three things the harness must get right

1. **Memory questions are session-scoped.** `memory-001` … `memory-013` only
   make sense as one conversation: the `brain/remember` questions store facts
   and the `brain/recall` questions read them back. Run the whole memory block
   in order against **one** session and **one** memory file, otherwise the
   recall questions have nothing to recall and answer
   *"I do not have anything stored about you yet"*.
   The rest of the file is order independent.
2. **Web questions need the web switched on.** They are only reachable when the
   bot is built with `allow_web=True` (the `--web` flag) and the machine has
   network access. With the web off they fall through to `no-match (web)` and
   fail by design. Two of them use the explicit *"search the web for …"*
   command, the rest rely on `web_search.looks_like_lookup()` recognising a
   current-facts question.
3. **The knowledge base the bot loads.** The `knowledge` and `chat` questions
   are answered from `knowledge.json` (which already contains
   `knowledge_extra.json`) plus the `science.json` companion that
   `load_knowledge()` picks up automatically. `knowledge_general.json` holds
   440 more entries in the same schema, but the default `Chatbot` does **not**
   load it, so no question in this file is drawn from it - a question from that
   file could not be answered at runtime.

## Coverage

| category | questions | what it covers |
| --- | --- | --- |
| `math` | 50 | arithmetic, percentages, fractions, powers, roots, averages, word problems, series, ratios, descriptive statistics. |
| `unit` | 26 | length, mass, volume, data and temperature conversion. |
| `datetime` | 20 | current time and date, weekday of a date, days between two dates, days in a month. |
| `text` | 26 | reverse, word/character/letter counts, palindromes, case, url decode, md5/sha1/sha256, find/replace, sentence counts, slug/camel/snake/kebab case, vowels. |
| `number` | 20 | primality, nth prime, factorial, Fibonacci, gcd, lcm, combinations, permutations, number bases, Roman numerals. |
| `list` | 16 | sum, average, median, minimum, maximum, sort, product, range, variance, standard deviation, mode, mean. |
| `grammar` | 37 | past participle, subject-verb agreement, `I am`/`I have`, `a`/`an`, double negative, continuous form, plus the knowledge-base grammar entries (articles, prepositions of time, irregular verbs, comparatives, superlatives, modals, pronouns) and tense detection. |
| `memory` | 13 | "remember that …", "what is my …", "do you remember …" (session-scoped). |
| `knowledge` | 98 | science, computing, astronomy, earth science, chemistry, biology, and a few history and geography facts. |
| `code` | 76 | the curated snippet library: python, javascript, typescript, html, css, bash, sql, java, c++, plus base64 and url encoding. |
| `chat` | 25 | greetings, thanks, "how are you", "who are you", "what can you do", small talk, capability questions. |
| `web` | 19 | current facts and lookups that genuinely need the internet. |
| **total** | **426** | |

## How this set was validated

Every question was checked against the real code, not against expectation:

1. **Schema** - the file parses, all six fields are present on every question,
   ids are unique and match `<category>-<nnn>`, `expect_contains` is a
   non-empty list, every category is one of the twelve above.
2. **Knowledge** - every `knowledge` question (and the knowledge-backed
   `grammar`/`chat` questions) was matched against `knowledge.json`,
   `science.json`, `knowledge_extra.json` and `knowledge_general.json`; the
   expected keyword has to occur in the stored answer.
3. **Code** - `codegen.generate(message)` was called for every `code` question;
   it has to return a snippet, the detected language has to match the snippet's
   language, and the expected string has to appear in the snippet.
4. **Math** - every arithmetic answer was recomputed independently with
   `fractions.Fraction`/`decimal` (not with the project's own calculator) and
   the exactly correct value was written into `expect_contains`.
5. **End to end** - all 426 questions were run through the real `Chatbot`
   (no GPT model, web layer stubbed) and the reported source and reply content
   were compared with `expect_source` / `expect_contains` /
   `expect_not_contains`. 426/426 pass.

## Known limits

* The `web` expectations are topic keywords ("bitcoin", "tokyo"). The web layer
  quotes the best search snippet verbatim, so the keyword appears in the reply
  or in the cited source title - but a search that returns nothing useful, or
  a machine with no network, will fail the case. The offline layers
  deliberately have no answer for these questions: they are checked to fall
  through to `no-match` when the web is off.
* `grammar-016` ("the child play outside") asserts that the rule engine reports
  *"looks grammatically correct"*. That is the current behaviour of
  `GrammarEngine`, which has no rule for a singular subject with a plural
  verb; the case pins that behaviour rather than endorsing it.
* Some phrasings are claimed by a different layer than you would expect,
  because the pipeline tries the layers in a fixed order. Three examples that
  are easy to get wrong: "what is the average of 12, 15 and 18" is answered by
  `brain/list` (the list tool runs before the calculator), "base64 encode
  hello" is answered by `codegen` (the snippet library runs before the brain)
  and "how many days are in february 2024" is answered by `brain/dates` (the
  extra date tool runs before the older date tool). All are recorded with the
  source they really produce; the base64 and url-encoding cases therefore live
  in the `code` category rather than in `text`.
