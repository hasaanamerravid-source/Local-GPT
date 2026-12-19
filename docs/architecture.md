# Architecture

local-gpt is a stack of small, independent pieces. Each one does one job, and
the stack falls through them in a fixed order until something answers. Nothing
in the stack calls a hosted service, and no pretrained weights are loaded: every
parameter in the model is trained by the code in this repository.

## The whole system

```
                              the browser
                                   |
                     fetch() POST /api/chat  ->  JSON
                                   v
  +--------------------------------------------------------------------+
  |  webchat.py     standard-library HTTP server on 127.0.0.1:8765       |
  |                 serves webui/ as static files                        |
  |                 /api/chat  /api/reset  /api/health                   |
  |                 /api/extensions  /api/export  /api/train  /progress  |
  +---------------------------------+----------------------------------+
                                    |
                                    v
  +--------------------------------------------------------------------+
  |  chatbot.py      Chatbot.respond() -> decompose() -> _answer_core() |
  +---+-------------+------------+-----------+----------+------------+
      |             |            |           |          |
      v             v            v           v          v
  +-----------+ +---------+ +---------+ +---------+ +-----------+
  | codegen   | | brain   | | TF-IDF  | | model   | | web_search|
  | .py       | | .py     | | retriever| | .py     | | .py       |
  |           | |         | | (in     | | ckpt_lm | |           |
  | 222       | | memory  | |chatbot) | | .pt     | | ddg / SE  |
  | snippets  | | calc    | |         | |         | | -> wiki -> |
  | 9 langs   | | grammar | | 1299    | | 16      | | google     |
  |           | | graph   | | entries | | layers  | |           |
  |           | | +10 more| | 4099    | | 4.3M    | | cited     |
  |           | | skills  | | docs    | | params  | | answers   |
  |           | | plugins | |         | |         | |           |
  +-----------+ +---------+ +---------+ +---------+ +-----------+
      ^             ^
      |             |
  skills/        plugins/
  *.md           *.py
```

## Layer precedence

Five layers, tried in this order. The first one that produces an answer wins
and the rest are not consulted.

| # | Layer | Module | What it is for |
|---|-------|--------|----------------|
| 0 | Code library | `codegen.py` | A curated, hand-checked snippet for an explicit "write code" request |
| 1 | Brain | `brain.py` | Deterministic tools: memory, calculator, grammar, knowledge graph, date and time, units, number theory, list maths, text operations, plus the ten extra tools from `brain_tools_extra.py` |
| 2 | Retrieval | `chatbot.TfidfRetriever` | A real answer from the local knowledge base |
| 3 | Model | `model.py` + `ckpt_lm.pt` | The trained token model, for wording |
| 4 | Web | `web_search.py` | An opt-in, cited, last-resort lookup |

Two properties matter as much as the order:

* **Built-in tools always beat extensions.** The extra deterministic tools are
  tried after the ten built-in brain tools, plugins come next and skills last,
  so a skill or plugin can never shadow arithmetic, grammar, memory, the
  knowledge graph or the extra tools.
* **The web is only ever a last resort.** It is reached after the code
  library, the brain, the arithmetic net and retrieval have all come up empty,
  or after the model produced a reply that failed the relevance gate.

### The order inside `_answer_core`

`Chatbot._answer_core()` (`chatbot.py`) is the function that implements the
precedence. It returns `(reply, source, trace)`. The steps below are in
execution order, with the source tag each one produces.

| Step | Code | Source tag |
|------|------|------------|
| 0 | `codegen.generate(message)` | `codegen` |
| 0a | `self.brain.think(message)`, accepted when `intent` is in `Chatbot.BRAIN_PRIORITY` or starts with `plugin:` | `brain/<intent>` |
| 0b | `_summarize_attachments()` and `_answer_attachment_question()` | `attachment`, `attachment (<file>, <file>) + <source>` |
| 1 | `try_math(probe)` | `math` |
| 2 | `self.retriever.query(probe)` | `retrieval (words X.XX, cov X.XX)` |
| 2b | `self.retriever.phrase_query(probe)` | `phrase match (X.XX)` |
| 2c | `self._attachment_answer(message, session)` | `attachment (<file>)`, `attachment crash-analysis (<file>)`, `attachment boot-analysis (<file>)` |
| 3 | the brain's `graph_define` answer, when it produced one | `brain/graph_define` |
| 3b | `self._web_answer(probe)` | `web (duckduckgo)`, `web (wikipedia)`, `web (google)` |
| 3c | `_honest_fallback()` when a wanted lookup came back empty | `no-match (web)` |
| 3d | `codegen.help_answer()` for a clear code request the library cannot serve | `codegen/help` |
| 4 | the token model, gated by `looks_reasonable()` | `generated` |
| 4b | the character fallback, gated by `looks_relevant()` | `generated (char)` |
| 4c | the web again, once the model has failed | `web (provider)` |
| 5 | the honest "I do not know" reply | `no-match` |

Two things are computed before step 1 and used from there on: the `probe`
(the message with the command words and any single-deletion typo folded away)
and `code_help` (`codegen.strong_code_request(message)`, remembered so that
step 3d can answer honestly if every other layer also comes up short).

When `decompose()` splits a compound request, each part goes through
`_answer_core()` on its own and the answers are joined by `merge_replies()`.
The source tag is then `decomposed`.

## Module map

| File | Responsibility |
|------|----------------|
| `chatbot.py` | The answer pipeline: decomposition, the retriever, the relevance gate, the consensus vote, attachment handling, session history, export, the `Chatbot` class and the terminal front end |
| `brain.py` | The reasoning engine: `Memory`, `Calculator`, `GrammarEngine`, `KnowledgeGraph`, `DateTimeTool`, `UnitConverter`, `NumberTool`, `ListTool`, `TextTool`, the intent router and the skill/plugin routing |
| `brain_tools_extra.py` | Ten further deterministic tools (`StatisticsTool`, `DateMathTool`, `NumberBaseTool`, `TextStatsTool`, `StringCraftTool`, `SequenceTool`, `RatioTool`, `SequenceCompletionTool`, `ClockMathTool`, `UnitLogicTool`), exported as `EXTRA_TOOLS` |
| `codegen.py` | The curated code library: 222 parameterised snippets across 9 languages, the matcher, `strong_code_request()` and `help_answer()` |
| `web_search.py` | The optional web layer: the DuckDuckGo, Stack Exchange, Wikipedia and Google providers, query refinement, ranking, article picking, caching and rate limiting |
| `model.py` | The decoder-only Transformer: `GPTConfig`, attention, RoPE, RMSNorm, SwiGLU, the KV cache, sampling, speculative decoding, beam search |
| `skills.py` | The markdown skill engine: frontmatter parsing, loading, matching |
| `plugins.py` | The plugin manager: discovery, import, normalisation, matching, safe invocation |
| `knowledge_files.py` | Where the knowledge base lives: which JSON files load, which are staging files, and how they are combined |
| `bpe.py` | The byte-level BPE tokenizer, written from scratch |
| `chat_format.py` | The single chat template shared by data preparation and inference |
| `archive.py` | The hand-written ZIP and TAR writers |
| `train_lm.py` | The resumable, time-boxed token-model trainer |
| `train.py` | The original character-model trainer |
| `prepare_data.py` | Turns downloaded text into `data/tokenizer.json`, `data/train.bin` and `data/val.bin` |
| `generate.py` | Loads a checkpoint of either kind and samples from it |
| `webchat.py` | The local HTTP server and the JSON API |
| `train_report.py` | Reads the checkpoint and the log, renders the live training dashboard |
| `merge_knowledge.py` | Appends `knowledge_extra.json` into `knowledge.json`, skipping entries already present |
| `debug_retrieval.py` | Prints the top word-level and phrase-level retrieval candidates with their scores |
| `download_data.py` | One-time fetch of TinyStories and DailyDialog text (raw text only) |
| `download_books.py` | One-time fetch of public-domain history and world books |
| `download_more.py` | A second one-time fetch: more books, Simple English Wikipedia, instruction data |
| `webui/index.html` | The page structure: sidebar, topbar, thread, composer, attachment row, settings view, SVG icon sprite |
| `webui/styles.css` | The stylesheet: light and dark themes, the accent colours, the animated backdrop, density and reduced-motion handling |
| `webui/app.js` | The whole front end: chat rendering, markdown, settings, the command palette, attachment upload, export, the training widget |
| `webui/icon.svg` | The logo and the favicon |

### Data files

| File | Contents |
|------|----------|
| `knowledge.json` | 239 entries: everyday conversation, grammar, small talk |
| `science.json` | 291 entries: physics, chemistry, biology, biochemistry, computer science, maths, earth and space |
| `knowledge_general.json` | 440 entries of general world knowledge, in the same schema |
| `knowledge_extra.json` | 83 entries of extra grammar and talk. A staging file: `merge_knowledge.py` folds it into `knowledge.json`, and it is deliberately not loaded directly |
| `data/tokenizer.json` | The trained BPE vocabulary, written by `prepare_data.py` |
| `data/train.bin`, `data/val.bin` | The uint16 token streams the trainer reads |
| `brain_memory.json` | The brain's long-term memory, written at runtime |

Every knowledge file uses one schema:

```json
{
  "entries": [
    { "q": ["what is the capital of australia"], "a": "Canberra." }
  ]
}
```

`q` is a list of question phrasings that all map to the same answer; `a` is
the answer.

`knowledge_files.py` owns the rules for finding and combining those files, so
the chatbot and the data pipeline can never disagree about what the knowledge
base contains:

* `science.json` next to the main file is always loaded.
* Any other `knowledge_<topic>.json` file next to the main file is loaded too,
  so the corpus can be split by subject and a contributor can add one without
  touching the rest.
* `knowledge_extra.json` is **not** loaded. It is a staging file, and
  `merge_knowledge.py` folds it into `knowledge.json`; loading it as well
  would answer every entry twice.

The retriever therefore loads `knowledge.json` (239 entries), `science.json`
(291) and `knowledge_general.json` (440): 970 entries, which become 2,546
documents, one per question phrasing.

## The data flow for one message

`Chatbot.respond(message, session=...)` (`chatbot.py`) does the following.

1. **Store attachments.** `_store_attachments()` extracts the text of any
   uploaded files and keeps them for the session. The limits are: 4 MB per
   file, 300,000 characters of text kept per file, and 8 files per session.
2. **Decompose.** `decompose()` splits a compound request into at most four
   parts. The message must be at least 12 characters, must yield between two
   and four parts, and every part must look like a request in its own right;
   otherwise the original text is used unchanged.
3. **Answer.** `_answer_core()` runs the layers in the order above.
4. **Record.** `_finish()` appends the turn to the session history, capped by
   turns (`max_history_turns`, default 8) and then by tokens, so the prompt
   always fits the context window and always starts on a user turn.
5. **Expose the trace.** `self.last_trace` holds the steps that actually ran.
   It is what `--show-thinking` prints and what the browser's reasoning
   timeline renders.

`_finish()` also prepends one line to the trace whenever a layer other than
the brain answered, so the panel says which candidate the brain suggested and
which layer beat it:

```
reasoning brain suggested a 'graph_define' candidate; retrieval matched the question better
```

[docs/pipeline.md](pipeline.md) traces two real messages through all of this.

## Retrieval design

`TfidfRetriever` in `chatbot.py` is written from scratch. No vector store, no
embedding model, no network.

**Documents.** One document per question phrasing, not per entry. A knowledge
entry with three phrasings becomes three documents that all point back at the
same answer. Each document keeps its content words, its character trigrams and
its full word set.

**Content words.** `STOPWORDS` removes function words ("the", "is", "of", …)
but deliberately keeps pronouns, because the subject matters for grammar:
"i have went home" and "they have went home" are different corrections.

**Two IDF tables.** One for words and one for trigrams, each built as
`log((1 + n) / (1 + df)) + 1`. Trigrams are weighted at
`TfidfRetriever.GRAM_WEIGHT = 0.35`, because they overlap between unrelated
strings and would otherwise dominate.

**Vectors.** Each document's tokens become a `(1 + log(count)) * idf * weight`
vector, L2-normalised. The query is vectorised the same way, and the
content-word score is the dot product of the two word vectors.

**Thresholds.** Three gates decide whether a retrieval is trusted.

| Gate | Default | Flag | What it prevents |
|------|---------|------|------------------|
| Word score | 0.70 | `--word-threshold` | A weak topical match being accepted as an answer |
| Coverage | 0.66 | `--coverage-threshold` | "do you like pizza" matching an entry just because both say "you" |
| Phrase | 0.80 | `--phrase-threshold` | A templated near-miss: "capital of Vanuatu" answered with "capital of France is Paris" |

**Coverage.** The fraction of the query's content words the entry actually
answers. A query word counts as covered if it appears exactly, or if
`difflib.SequenceMatcher` rates it at 0.8 or better against a document word.

`SequenceMatcher` is the retrieval hotspot, so `_covers()` skips the fuzzy
comparison entirely unless the two words share a first letter and are at least
three characters long. Two words with a similarity ratio of 0.8 or above always
share a first letter, so the cheap pre-check never loses a match.

**Phrase matching.** `phrase_query()` compares character bigrams with the
Dice coefficient, which catches short greetings ("how are you") that have no
content words at all, and small typos ("what is teh weather"). A phrase match
is trusted only when the entry also covers the query's content words, with a
looser similarity threshold of 0.6 (`_covers_lenient`).

**Diagnostics.** `debug_retrieval.py` prints the top word-level and
phrase-level candidates with their scores:

```powershell
python debug_retrieval.py "what is the capital of australia"
```

## The brain's tools

`brain.py` builds a `Brain` object with one attribute per tool. `Brain.think()`
classifies the message, then tries the plausible tools in order and stops at
the first one that produces an answer.

| Attribute | Class | What it does |
|-----------|-------|--------------|
| `brain.memory` | `Memory` | Long-term storage in `brain_memory.json`, with facts extracted from plain sentences ("my name is Sam" → `name is sam`), notes and episodes |
| `brain.calculator` | `Calculator` | A recursive-descent expression parser and evaluator. No `eval`. Supports `+ - * / % ^`, parentheses, unary minus, decimals, the constants `pi` and `e`, and the functions `sqrt`, `abs`, `round`, `min`, `max`, `pow`, `floor`, `ceil` |
| `brain.grammar` | `GrammarEngine` | Names the twelve English tenses and finds real errors by rule: wrong participle, broken agreement, double negatives, wrong article, each with an explanation |
| `brain.kg` | `KnowledgeGraph` | Entities and typed relations, with breadth-first path finding for multi-hop queries and is-a inference |
| `brain.clock` | `DateTimeTool` | The date, the weekday of a date, and the number of days between two dates |
| `brain.units` | `UnitConverter` | Length, mass, volume, data and temperature, with exact constants |
| `brain.numbers` | `NumberTool` | Primality, the nth prime, factorial, Fibonacci, gcd and lcm |
| `brain.lists` | `ListTool` | Sum, mean, median, range, product, sort, variance, standard deviation and mode over a list of numbers |
| `brain.text` | `TextTool` | Reverse, counts, case, palindrome test, base64 encode and decode, URL encode and decode, SHA-256, SHA-1 and MD5 hashing, find and replace, title case |

`brain_tools_extra.py` adds ten more, each following the same contract
(`handle(text) -> str | None`):

| Class | Intent | What it does |
|-------|--------|--------------|
| `StatisticsTool` | `stats` | Mean, median, mode, range, standard deviation, variance, sum, minimum, maximum, count |
| `DateMathTool` | `dates` | Date differences, date arithmetic, month lengths, weekdays |
| `NumberBaseTool` | `base` | Decimal, binary, octal, hexadecimal and Roman numerals |
| `TextStatsTool` | `textstats` | Words, characters, sentences, paragraphs and lines |
| `StringCraftTool` | `strings` | Slugs, camelCase, snake_case, kebab-case, palindromes |
| `SequenceTool` | `series` | Arithmetic and geometric series, nth terms, Fibonacci |
| `RatioTool` | `ratio` | Ratio simplification, scaling, percentage change |
| `SequenceCompletionTool` | `sequence` | Number-sequence completion: arithmetic, geometric, squares, cubes, primes, factorials, alternate terms, interleaved chains |
| `ClockMathTool` | `clock` | Clock angle problems (hour/minute hands), mirror-clock reflection, elapsed time between clock times |
| `UnitLogicTool` | `unitlogic` | Unit riddles and puzzle logic: weights, measurement comparisons, count puzzles, sequence puzzle facts |

`Brain.EXTRA_TOOL_INTENTS` maps each class to its intent, and `Brain.__init__`
instantiates them defensively: a broken tool costs a capability, never a
crash. They are tried after the built-in tools but before plugins and skills,
so they are core brain capabilities and an extension can never shadow them.

### The intent order

`Brain._candidate_intents()` returns the tools worth trying, most likely
first:

```
remember, recall, grammar_correct, grammar_tense, capabilities, datetime,
graph_isa, convert, number, list, text, calculate, graph_path, graph_define,
stats | dates | base | textstats | strings | series | ratio |
sequence | clock | unitlogic,
plugin:<name>, skill
```

The brain's answer is accepted immediately only when the intent is in
`Chatbot.BRAIN_PRIORITY`:

```python
BRAIN_PRIORITY = {
    "remember", "recall", "grammar_correct", "grammar_tense",
    "calculate", "graph_path", "acknowledge", "capabilities",
    "datetime", "convert", "number", "list", "text", "graph_isa",
    "skill",
    # the extra deterministic tools
    "stats", "dates", "base", "textstats", "strings", "series", "ratio",
    "sequence", "clock", "unitlogic",
}
```

`graph_define` is deliberately not in that set: a definition from the graph is
a candidate, not an answer, and step 3 of `_answer_core()` decides whether to
use it.

## The web layer

`web_search.py` is standard-library only and never raises: on total failure
`search()` returns an empty list and `last_error()` explains what happened.

### Providers and the chain

| Provider | Module function | Notes |
|----------|-----------------|-------|
| DuckDuckGo | `_duckduckgo` | The html endpoint, then the lite endpoint. Free and keyless, but it rate-limits after a few queries and is then backed off for 300 seconds |
| Wikipedia | `_wikipedia` | The MediaWiki API. Reliable, openly licensed, and the usual fallback |
| Google | `_google` | Last, because the consent wall makes it the slowest |

`search()` picks the order from the query. For ordinary queries it is
`duckduckgo → wikipedia → google`. Encyclopedic questions ("who…", "what…",
"when…", "where…") and attribute questions ("the capital of …", "the
population of …") start from `wikipedia → duckduckgo → google`, because
Wikipedia answers them directly and a general search engine is usually
rate-limited and slow. A query that was rewritten on its way in (an expanded
abbreviation, say) goes to the general engine first, because Wikipedia often
has no article for the exact term.

Force one provider with `--web-provider duckduckgo|wikipedia|bing|stackexchange`. The alias table
in `_ALIASES` also accepts `ddg`, `duck`, `g`, `goog`, `wiki`, `simple`, and
`web_search.PROVIDERS` includes `google` for direct calls.

### Ranking rules

`_rank()` scores each result as:

```
(2 * |query words ∩ title words| + |query words ∩ body words|) / |query words|
    + 4.0   if the query's words appear in order in the title
    + 2.5   if they appear in order in title + snippet
    - 0.5   for each extra, non-stopword word in the title
```

Title matches count double, so a page that names the thing in its title
outranks a page that only mentions it in the body. The phrase bonus uses the
same in-order check as the rest of the module: only stopwords and a tiny
filler whitelist (`_PHRASE_FILLERS = {"city"}`) may sit between the query's
words, because Wikipedia hands out snippets that start *after* the title. The
extra-title-word penalty stops "Capital punishment in Australia" from
answering "the capital of australia".

Results are then deduplicated by URL, and `_dedupe_domains()` keeps at most two
results per host so one site cannot fill the page. Wikipedia results are not
re-ranked after picking, because Wikipedia chooses its own answer by
introduction coverage and a second generic pass would undo that deliberate
choice.

### Picking the right article

For an encyclopedic question, several Wikipedia candidates are searched for,
their introductions are fetched **in parallel** (each costs two or three
seconds), and the one that is *about* the subject wins. `_wikipedia()` scores
each candidate as:

```
coverage + phrase + 0.25 * title_hits - 0.35 * extra + head_bonus + exact
```

* `coverage` is the share of the query's content words the introduction
  mentions.
* `phrase` is 3.0 when the query's words appear in order in the introduction.
* `head_bonus` is 2.0 when the article's base title is the query's head noun
  ("what is godot" → "Godot (game engine)", not "Waiting for Godot").
* `exact` is 3.0 when the article's title *is* the subject: "Ada Lovelace",
  not "Ada Lovelace Day" or "Ada Lovelace (microarchitecture)". An exact title
  wins outright, whatever else it scored.

In auto mode a weak pick is dropped so the chain falls through to DuckDuckGo:
`strict=True` rejects a candidate when `best_score < 1.25` or its coverage is
below 0.5.

### Request handling and politeness

`parse_command()` recognises an explicit lookup ("search the web for X",
"google X", "look X up online", "tell me how to X", "teach me how to X",
"explain how to X", "show me how to X"). "tell me about X" only counts when
an explicit web cue is present, so it does not hijack ordinary conversation.
`looks_like_lookup()` decides whether a message reads like a factual or how-to
question worth searching.

Results are cached for 600 seconds (`CACHE_TTL`), keyed on what is actually
sent to the network. DuckDuckGo requests are spaced at least 1.5 seconds
apart, the request timeout is 15 seconds, and a transient failure gets one
retry with a 0.6-second backoff. An HTTP 429 is treated as final.

## The model

`model.py` is a decoder-only Transformer:

```
tokens -> token embedding (+ positional embedding)
       -> N x [ Norm -> Causal Self-Attention -> residual
                 Norm -> Feed-Forward Network -> residual ]
       -> Norm -> linear head -> logits over the vocabulary
```

`GPTConfig`'s own field defaults are conservative (`n_layer=16`, `n_head=6`,
`n_embd=384`, `block_size=128`, `vocab_size=256`, `dropout=0.1`) so that any
caller gets a working model. `train_lm.py` builds the *fresh-model* default on
top of that: a ~4.3M parameter model with `n_layer=4`, `n_head=8`,
`n_embd=256`, `block_size=256`, pre-norm RMSNorm, RoPE, SwiGLU and tied
input/output embeddings. An existing checkpoint always resumes with the
architecture saved inside it instead.

Three modern blocks plus GQA are selectable, and each one no-ops to the
original behaviour when left at its default, so older checkpoints keep
loading:

| Option | Values | CLI flag |
|--------|--------|----------|
| Norm | `layernorm` or `rmsnorm` | `--rmsnorm` |
| Positional | `learned` or `rope` | `--rope` |
| Feed-forward | `gelu` or `swiglu` | `--swiglu` |
| Attention | multi-head or grouped-query (`n_kv_head`) | `--n-kv-head` |

Two changes are on by default because they change speed only, never the
maths: KV caching during generation, which turns generation from O(T²) into
O(T), and PyTorch's fused attention (`F.scaled_dot_product_attention`) when
the installed PyTorch provides it, with the hand-written path kept as a
fallback.

### Decoding

`GPT.generate()` takes a temperature, top-k, top-p, min-p, a repetition
penalty, a no-repeat n-gram ban and an optional EOS stop.

`GPT.generate_speculative()` takes a draft model and verifies its proposals in
one target pass. Under greedy decoding the output is exactly the target's
greedy output; under sampling it preserves the target's distribution.

`GPT.generate_beam()` is deterministic high-probability decoding with length
normalisation (`length_penalty`, alpha, defaults to 1.0). Batch size must be 1.

### Generation presets

`Chatbot.MODES` holds the three presets the chatbot and the browser use:

| Mode | Temperature | Top-k | Top-p | Repetition penalty | Samples |
|------|-------------|-------|-------|--------------------|---------|
| `precise` | 0.4 | 20 | 0.90 | 1.25 | 4 |
| `balanced` | 0.8 | 40 | 0.95 | 1.15 | 2 |
| `creative` | 1.0 | 60 | 0.97 | 1.05 | 3 |

`balanced` is the default. The number of samples drawn is
`max(best_of, mode samples)`, so `--best-of` raises the floor.

## Extension points

Two folders extend the assistant without editing any core file.

**Skills** (`skills/`, `skills.py`) are markdown files with a frontmatter
block:

```markdown
---
id: tea
name: tea
description: how to brew a proper cup of tea
triggers:
  - how do i (make|brew) tea
---

1. Boil fresh water.
2. Warm the pot, then add one teaspoon of leaves per cup.
```

The body is returned **verbatim**. The small model is never allowed to
improvise a skill's content, so a skill is always honest and always offline.
`README.md`, files starting with `_`, files with no triggers and files with an
empty body are skipped. When several skills match, the one whose trigger
matches earliest in the message wins; ties go to the longer, more specific
trigger.

**Plugins** (`plugins/`, `plugins.py`) are Python files that act as real
tools. Two styles are understood:

```python
PLUGIN = {
    "name": "dice",
    "description": "roll dice, e.g. 'roll 2d6'",
    "triggers": ("roll", "dice"),
    "match": lambda text: bool(re.search(r"\d+d\d+", text)),
    "handle": handle,
}
```

```python
NAME = "dice"
DESCRIPTION = "roll dice, e.g. 'roll 2d6'"
TRIGGERS = ("roll", "dice")


def match(text):            # optional; receives the lowercased message
    return "roll" in text


def handle(text, brain, trace):   # required
    return "..." or None
```

`handle(text, brain, trace)` receives the raw message, the `Brain` (so it can
use `brain.memory`, `brain.calculator`, and so on) and a trace list it may
append a step to. Returning `None` means "I do not answer this" and the brain
falls through to the next tool.

**Crash safety.** Both engines are defensive by construction:

* A missing or unreadable folder is not an error; the engine simply has
  nothing loaded.
* A plugin that raises on import is skipped.
* A plugin handler that raises mid-answer is treated as declining, and the
  failure is recorded in the trace.
* A `match` function that raises falls back to the plugin's triggers.
* A malformed skill is skipped rather than fatal.
* A regular expression trigger that does not compile is ignored.

Neither extension can take the brain down. [docs/extending.md](extending.md)
is the full guide.

## The training pipeline

```
  raw text                     one-time, the network is used here only
      |
      |  download_data.py  /  download_books.py --world  /  download_more.py
      v
  data/*.txt                   plain text, one file per source
      |
      |  prepare_data.py
      |    - lays dialogue and knowledge Q/A out in the chat template
      |    - trains the byte-level BPE tokenizer on a sample (bpe.py)
      |    - writes the uint16 token streams
      v
  data/tokenizer.json
  data/train.bin
  data/val.bin
      |
      |  train_lm.py --minutes 45
      |    - resumes from ckpt_lm.pt if it exists
      |    - checkpoints weights, optimizer, LR position, tokens seen,
      |      elapsed time, a tokenizer hash and the schedule horizon
      v
  ckpt_lm.pt
      |
      |  generate.py --prompt "..."        (direct sampling)
      |  chatbot.py                        (through the chat template)
      v
  a reply
```

`prepare_data.py` sets byte budgets per source (`--train-mb`, `--book-mb`,
`--wiki-mb`, `--simple-wiki-mb`, `--instruction-mb`) and repetition counts
(`--chat-repeats`, `--instruction-repeats`). Pass `--keep-tokenizer` after
editing `knowledge.json` to rebuild the token files without invalidating an
existing checkpoint.

`train_lm.py` is designed to be stopped and continued. The learning-rate
schedule is sized from `--epochs` (default 3) unless `--max-steps` or
`--total-steps` is given, so the cosine decay actually reaches `min_lr`.
`--minutes 0` runs until the schedule is fully annealed and the run stops
with `schedule-complete`.

The trained checkpoint is preferred automatically over the tiny character
fallback once `ckpt_lm.pt` and `data/tokenizer.json` both exist. The startup
line in the terminal says `token GPT fallback` when it is in use.

[docs/training.md](training.md) covers the data pipeline, the tokenizer, the
checkpoint format, the schedule and the hardware notes.

## The web interface

`webui/` is a dependency-free single-page app: four static files, no bundler,
no CDN, no framework.

| File | Contents |
|------|----------|
| `index.html` | The page structure: sidebar, topbar, thread, composer, attachment row, settings view, SVG icon sprite |
| `styles.css` | The whole stylesheet: light and dark themes, four fixed accents plus an `Auto` accent, the animated backdrop, density and reduced-motion handling |
| `app.js` | The whole front end: chat rendering, markdown, settings, the command palette, attachment upload, export, the training widget |
| `icon.svg` | The logo and the favicon |

`webchat.py` serves those files as-is, so editing the look means editing a
file and reloading the tab. The static filenames never change.

The API:

| Endpoint | Method | Returns |
|----------|--------|---------|
| `/api/chat` | POST | `{"reply", "source", "thinking"}`; accepts JSON or `multipart/form-data` with files |
| `/api/health` | GET | `{"ok", "layers", "web", "modes", "mode", "skills", "plugins"}` |
| `/api/extensions` | GET | `{"skills": [...], "plugins": [...]}` |
| `/api/export` | GET | A `.zip` or `.tar` of the session, as a download |
| `/api/reset` | POST | `{"ok": true}`; clears the session's history and attachments |
| `/api/train` | GET | A small JSON summary of training progress |
| `/progress` | GET | The live training dashboard, rendered by `train_report.py` |

The server binds `127.0.0.1` only. Conversations are stored in the browser's
local storage; the server keeps a per-session history so switching chats
switches history. Nothing is sent anywhere.

[docs/web-ui.md](web-ui.md) covers the interface in detail.
