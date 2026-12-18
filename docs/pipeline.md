# The answer pipeline

This page follows messages through the assistant, layer by layer, with the
actual output at each step. The code it describes lives in `chatbot.py`, with
the layers themselves in `codegen.py`, `brain.py`, `model.py` and
`web_search.py`.

Every block below is real output, copied from a run of the code in this
repository.

## The shape of it

```
respond(message, session)
  |
  |-- _store_attachments()      read any uploaded text files, locally
  |
  |-- decompose()               split a compound request into parts
  |     |
  |     +-- _answer_core(part)  for each part, in order
  |     +-- merge_replies()     join the answers back together
  |
  +-- _finish()                 record the turn, cap the history
  |
  v
reply + source + trace
```

`_answer_core()` is where the layers are tried, in this order:

```
  0    _safety_refusal(message)                dangerous requests are declined first
  0b   codegen.generate(message)               the curated code library
  0a   brain.think(message)                    the brain's built-in tools
  0c   _summarize_attachments()                the files you attached
  1    try_math(probe)                         a complete two-operand sum
  2    retriever.query(probe)                  the knowledge base
  2b   retriever.phrase_query(probe)           greetings and small typos
  2c   _attachment_answer()                    the text of the attached files
  3    brain graph definition                  "what is a transformer"
  3b   web lookup                              only if enabled and wanted
  3c   honest refusal                          "I could not find a reliable answer"
  3d   honest code refusal                     "I do not have a snippet for that"
  4    the token model                         gated by looks_reasonable()
  4b   the character fallback                  the tiny model
  4c   web as a last resort                    after the model failed
  5    honest "I do not know"
```

Every layer returns nothing when it has nothing, and the pipeline moves on.
No layer guesses.

Before step 1 the pipeline computes two things it will need later: the
`probe` (the message with any single-deletion typo folded away, and with the
search command words stripped when the user asked for a lookup explicitly) and
`code_help` (`codegen.strong_code_request(message)`, remembered so step 3d
can answer honestly if everything else also comes up short).

---

## Example one: "what is 15 percent of 250"

```powershell
python chatbot.py --no-gpt --no-web --show-source --show-thinking --message "what is 15 percent of 250"
```

```
<thought>
  - intent: calculate
  - calculator: 15 * 0.01 * 250 = 37.5
</thought>
15 * 0.01 * 250 = 37.5   [brain/calculate]
```

### Step by step

**1. Attachments.** None, so `_store_attachments()` does nothing.

**2. Decomposition.** `decompose("what is 15 percent of 250")` returns the
text unchanged. The splitter only fires when the message is at least 12
characters long, yields between two and four parts, and every part looks like
a request in its own right.

**3. Layer 0, the code library.** `codegen.generate("what is 15 percent of
250")` returns `None`. There is no code verb, no code topic and no language
in the message, so the library falls through untouched.
`codegen.strong_code_request()` is also false, so `code_help` stays false.

**4. Layer 0a, the brain.** `Brain.think()` harvests any facts the user
volunteered (none here), then walks the candidate intents. The relevant one
is `calculate`: `_candidate_intents()` adds it when the message matches the
pattern `\b\d+\s*[+\-*/^%]\s*\d` or contains one of the calculator keywords,
and "percent of" is one of them.

The calculator rewrites the phrasing before parsing it:

```python
low = re.sub(r"\bpercent of\b", "* 0.01 *", low)
```

so "15 percent of 250" becomes "15 * 0.01 * 250". `Calculator.try_solve()`
runs that through its recursive-descent parser — no `eval` — and gets 37.5.

The brain returns `(answer, trace)` with `last_intent` set to `calculate`, and
the trace is:

```
intent: calculate
calculator: 15 * 0.01 * 250 = 37.5
```

**5. The priority check.** In `_answer_core()`:

```python
if brain_answer is not None and (
        intent in self.BRAIN_PRIORITY or intent.startswith("plugin:")):
    return brain_answer, f"brain/{intent}", trace
```

`calculate` is in `Chatbot.BRAIN_PRIORITY`, so the brain's answer is returned
immediately as `brain/calculate`. The retriever is never reached: the
knowledge base cannot do arithmetic.

**6. Recording.** `_finish()` appends the turn to the session history, capped
by turns and then by tokens.

Note what did **not** happen: no trace line about the brain "suggesting a
candidate", because the brain itself answered. `_finish()` only prepends that
line when the answering layer was not the brain.

---

## Example two: "convert 255 to hex"

This one is answered by one of the seven extra deterministic tools in
`brain_tools_extra.py`.

```powershell
python chatbot.py --no-gpt --no-web --show-source --show-thinking --message "convert 255 to hex"
```

```
<thought>
  - intent: base
  - tool: base answered
</thought>
255 in hexadecimal is ff.   [brain/base]
```

### Step by step

**1. Attachments and decomposition.** Nothing to do, as before.

**2. Layer 0, the code library.** No match, and the message is not a code
request.

**3. Layer 0a, the brain.** `_candidate_intents()` adds the built-in
candidates first. `convert` is one of them — `UnitConverter` claims the
message because of the word "convert" — but `UnitConverter` does not know
about number bases, so it declines.

The extra tools come next. `Brain._extra_claims()` runs each extra tool once
and keeps the ones that produced an answer:

```python
def _extra_claims(self, low):
    cached = self._extra_cache
    if cached is not None and cached[0] == low:
        return [intent for intent, _answer in cached[1]]
    claims = []
    for intent, tool in self.extra_tools:
        try:
            answer = tool.handle(low)
        except Exception:
            answer = None
        if answer:
            claims.append((intent, answer))
    self._extra_cache = (low, claims)
    return [intent for intent, _answer in claims]
```

`NumberBaseTool` recognises "convert 255 to hex" and returns
`255 in hexadecimal is ff.`, so the intent `base` is added to the candidate
list. The answer is cached under the lowercased message, so the handler and
the intent list can never disagree.

**4. The handler.** Every extra tool shares one handler:

```python
def _do_extra(self, text, trace):
    key = text.lower().strip()
    cached = self._extra_cache
    if cached is None or cached[0] != key:
        return None
    for intent, answer in cached[1]:
        trace.append(f"tool: {intent} answered")
        return answer
    return None
```

which is where the trace line `tool: base answered` comes from.

**5. The priority check.** `base` is in `Chatbot.BRAIN_PRIORITY`, so the
answer is returned as `brain/base`.

---

## Example three: "what is a transformer"

This one shows a lower layer beating the brain, and the trace line that says
so.

```powershell
python chatbot.py --no-gpt --no-web --show-source --show-thinking --message "what is a transformer"
```

```
<thought>
  - reasoning brain suggested a 'graph_define' candidate; retrieval matched the question better
  - intent: graph_define
  - graph: found 1 relation(s) for 'transformer'
</thought>
A transformer is a network that uses attention to look at all the words in a sentence.   [retrieval (words 1.00, cov 1.00)]
```

### Step by step

**1. The brain.** The message matches `^(what is|what are|…)`, so
`graph_define` is a candidate. `KnowledgeGraph` finds a relation and the
brain produces an answer.

**2. The priority check fails.** `graph_define` is deliberately *not* in
`Chatbot.BRAIN_PRIORITY`: a definition from the graph is a candidate, not an
answer. So the brain's answer is held back, and the pipeline moves on.

**3. Layer 1, the arithmetic net.** `try_math()` only answers a complete
two-operand expression, so it declines.

**4. Layer 2, retrieval.** `TfidfRetriever.query("what is a transformer")`
finds the entry. The source tag shows both scores:

```
retrieval (words 1.00, cov 1.00)
```

`words` is the content-word score and `cov` is the coverage: the entry
answers every content word in the question.

**5. The trace is made honest.** `_finish()` prepends a line whenever the
answering layer was not the brain:

```python
if self.last_trace and source and not source.startswith(("brain/", "decomposed")):
    intent = self.brain.last_intent if self.brain else "n/a"
    layer = source.split(" (")[0]
    self.last_trace.insert(
        0,
        f"reasoning brain suggested a '{intent}' candidate; "
        f"{layer} matched the question better",
    )
```

That is the first line of the `<thought>` block. Without it the panel would
show the brain's steps and imply the brain had answered.

---

## Example four: a compound question

```powershell
python chatbot.py --no-gpt --no-web --show-source --show-thinking --message "what is 2 plus 2 and what is 3 times 3"
```

```
<thought>
  - decomposed into 2 questions
  - part 1: 'what is 2 plus 2' -> brain/calculate
  -     intent: calculate
  -     calculator: 2 + 2 = 4
  - part 2: 'what is 3 times 3' -> brain/calculate
  -     intent: calculate
  -     calculator: 3 * 3 = 9
</thought>
2 + 2 = 4. 3 * 3 = 9.   [decomposed]
```

`decompose()` splits the message on the separator pattern:

```python
_SPLIT_RE = re.compile(
    r"\?\s+"
    r"|;\s+"
    r"|\s+and also\s+"
    r"|\s+also,?\s+(?=(?:what|how|who|when|where|which|why|calculate|convert|define|is|are|do|does)\b)"
    r"|\s+and\s+(?=(?:what|how many|how much|who|when|where|which|why|calculate|convert)\b)",
    re.IGNORECASE,
)
```

A bare " and " is not enough on its own — it appears inside single questions —
so each split also needs a question word on the far side. Every part must
also look like a request: it must contain a question word, a digit, or start
with "my ", "the " or "define". "Make a list of groceries and buy milk" is
not two questions, and it is not treated as one.

Each part is answered by its own `_answer_core()` call, the answers are
joined by `merge_replies()`, and the source tag is `decomposed`.

---

## The code library, first

The code library is layer 0, **before** the brain, and that order matters.

```powershell
python chatbot.py --no-gpt --no-web --show-source --show-thinking --message "write a python function to reverse a string"
```

```
<thought>
  - reasoning brain suggested a 'unknown' candidate; codegen matched the question better
  - codegen: matched a curated python snippet
</thought>
Here is a Python function that reverses a string using slice notation.

```python
def reverse(s):
    return s[::-1]

print(reverse("hello"))  # "olleh"
```   [codegen]
```

The brain has a text tool that reverses a string, so without layer 0 first
the request would have been answered with the reversed word instead of the
code that was asked for.

The matcher is token-based. `codegen._score()` rewards the *most specific*
match rather than the snippet with the most paraphrases:

```python
best, hits = 0.0, 0
for kt in _keywords_tokens(entry["keywords"]):
    ...
    weight = (1.0 + 0.35 * (len(kt) - 1) + 0.03 * sum(len(t) for t in kt)) * strength
    if weight > best:
        best = weight
    hits += 1
if not hits:
    return 0.0
return best + 0.15 * (hits - 1)
```

Plurals, articles and inflections are folded, so "reverse a string",
"reverse the string" and "reverses a string" all reach the same snippet.
A score below `_MIN_SCORE` (1.0) means the library declines and the request
falls through to the layers below.

---

## When every layer fails

```powershell
python chatbot.py --no-gpt --no-web --show-source --message "asdkjhaskdjh"
```

```
<thought>
  - reasoning brain suggested a 'unknown' candidate; no-match matched the question better
  - intent: unknown
  - no tool matched; handing off to language layer
</thought>
That one's still beyond me - I'm a small model and I'm still learning. Ask me a fact, a math problem, or tell me something to remember, and I'll do my best.   [no-match]
```

With web access enabled and an explicit lookup that comes back empty, step 3c
answers instead, and names what was tried:

```
I couldn't find a reliable answer for 'asdkjhaskdjh' - neither my local knowledge nor an online lookup came up with anything. Try rephrasing or spelling it differently and I'll take another pass, or ask a fact, a math problem, a definition, or for a snippet of code I know.   [no-match (web)]
```

---

## The relevance gate

The token model is fluent enough to write a grammatical sentence about
nothing at all. Shown as an answer to "who was Ada Lovelace", the sentence
"Once I had a great deal of business…" is worse than admitting ignorance, so
a generated reply has to pass `looks_relevant()` before it is shown:

```python
def looks_relevant(reply, question):
    ...
    if not _FACTUAL_RE.match(question):
        # Not a factual question (a story, a greeting, creative writing):
        # there is nothing to check the reply against.
        return True
    qwords = {w for w in _WORD_RE.findall(question.lower())
              if w not in STOPWORDS and w not in _SHAPE_WORDS
              and w not in _GENERIC_HEADS}
    if not qwords:
        return True
    rwords = {_stem(w) for w in _WORD_RE.findall(reply.lower())}
    qstems = {_stem(w) for w in qwords}
    if qstems.issubset(rwords):
        return True
    if _NUMBER_RE.search(reply):
        # A number is a concrete answer - "366 days", "100 degrees" - but only
        # if the reply is still talking about the subject. A stray number in a
        # sentence about something else is not an answer.
        if (_QUANTITY_RE.match(question) or _NUMBER_RE.search(question)
                or qstems & rwords):
            return True
    return False
```

The rules it enforces:

* A **factual** question ("who…", "what…", "define…", "how many…") only
  accepts a reply that talks about the subject. A story request has nothing
  to check against, so anything goes.
* The reply does **not** have to echo the question. "Photosynthesis is how
  plants make food" answers "explain photosynthesis". `_SHAPE_WORDS` holds
  the words that describe the question's shape rather than its subject
  ("explain", "many", "who"), and `_GENERIC_HEADS` holds nouns like "point"
  and "meaning" that only say what *kind* of thing is being asked about.
* Inflections are folded by `_stem()`, so "boils" matches "boiling".
* A concrete number counts as an answer on its own — but only if the reply is
  still about the subject. A stray number in an off-topic sentence does not
  rescue it.
* A reply that leaked a template fragment (`<|user|>`, `<formula>`) or that
  is a device loop is rejected outright by `looks_reasonable()`.

Off-topic samples are dropped **before** the consensus vote, so two
fluent-but-wrong samples cannot outvote one right one:

```python
relevant = [c for c in candidates if looks_relevant(c, question)]
if not relevant:
    return None
```

---

## The consensus vote

For a short, checkable answer, the language layer draws several samples and
keeps the one they agree on:

```python
if self.consistency and is_closed_form(probe):
    drawn = self.token_fallback.candidates(prompt, n, **kwargs)
    reply = choose_consensus(drawn, probe)
```

`choose_consensus()` groups the samples by `consensus_key()` and picks the
largest group, breaking ties with the reply's coherence score minus a
penalty for everything `critique()` found. `critique()` is a light verifier:
it notes arithmetic slips and repeated loops in the trace, but it does not
block the answer, because a false rejection costs an honest "I do not know"
and a false acceptance shows the user a confident fiction.

Turn it off with `--no-consistency`.

---

## Where the web fits

The web is reached in exactly two places, and both are after the offline
layers have failed:

* **3b**, when the message is an explicit lookup ("search the web for X") or
  reads like a factual or how-to question, and web access is on.
* **4c**, when the model produced a reply and the relevance gate threw it
  away. At that point an online answer with sources is better than an honest
  shrug.

An explicit command always wins, even if the offline layers could have
answered. A tidy-up happens first: the command words are stripped, so the
layers and the search engine see "the capital of France" rather than "search
the web for the capital of France". Otherwise "search", "web" and "for" would
look like unknown terms and force a lookup even for something the assistant
already knows.

A failed lookup gets an honest reply rather than a freewheeling model:

```python
if wanted_web or _typo_fixed:
    if web_search is not None and web_search.last_error():
        trace.append("web lookup failed: " + web_search.last_error())
    else:
        trace.append("no reliable answer online or offline")
    return self._honest_fallback(message, probe, _typo_fixed), "no-match (web)", trace
```

---

## The trace

`self.last_trace` is a list of plain strings describing the steps that
actually ran. It is what `--show-thinking` prints and what the browser's
reasoning timeline renders. A trace is not a performance: it is the record of
what the code did, written by the code that did it.

```
["intent: calculate", "calculator: 15 * 0.01 * 250 = 37.5"]
["codegen: matched a curated python snippet"]
["intent: base", "tool: base answered"]
["web: 2 result(s) via wikipedia"]
["web lookup failed: wikipedia: timed out"]
```

---

## Per-session state

| State | Where it lives | Cleared by |
|-------|----------------|------------|
| Conversation history | `Chatbot.histories[session]` | `bot.reset(session)`, or **New chat** in the browser |
| Attached files | `Chatbot.attachments[session]` | `bot.reset(session)`, or **Clear chat** |
| Long-term memory | `brain_memory.json` | Not by a reset. It is the assistant's memory of you |
| The knowledge base | `knowledge.json`, `science.json`, `knowledge_general.json` | Not at runtime. Edit the files and restart |

The history is capped by turns (`max_history_turns`, default 8) and then by
tokens, so the prompt always fits the model's context window and always
starts on a user turn.
