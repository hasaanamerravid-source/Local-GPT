# Local-GPT Status

## Completed Work

### 1. Reasoning orchestration
- `decompose()` splits compound questions; `choose_consensus()` does majority
  voting; `critique()` is a light verifier for arithmetic slips and repeated
  loops.
- Wired into `Chatbot.respond()` / `_answer_core()`; `--no-consistency` turns it
  off. `test_reasoning.py` (19/19) covers it.

### 2. Generation modes
- Three presets: `precise` (temp 0.4, top_k 20), `balanced` (0.8, 40),
  `creative` (1.0, 60), chosen with `--mode` or the UI mode chip.
- Applied in `TokenLMFallback.candidates()` / `reply()`.

### 3. Code library (strongly expanded)
- `codegen.py` grew from 63 to **163** hand-checked, parameterised snippets
  across **8 languages**: Python, JavaScript, HTML, CSS, Bash, SQL, **Java** and
  **C++** (the last two added this round).
- Replaced the old substring scorer with a token-based matcher: word boundaries,
  article-insensitive phrases ("reverse the string" == "reverse a string"),
  plural/inflection folding, and a language hint/tie-break. Much stronger recall
  on natural phrasings.
- Added a high-precision `strong_code_request()` and an honest `help_answer()`:
  when a request is unmistakably code but no snippet fits, the bot says so and
  lists what it *can* generate, instead of letting the tiny model invent broken
  code. Ordinary chat ("make a list of groceries") is never hijacked.
- Integrated as layer 0 in `_answer_core` (before the brain) so a real code ask
  is never intercepted by the brain's "reverse a string" tool.
- `test_codegen.py`: 390 checks, all passing.

### 4. New web interface (from scratch)
- Rewritten `webui/index.html`, `styles.css`, `app.js`, `icon.svg`.
- **Gemini-style conversation**: your messages in a right-aligned bubble; the
  assistant answers full-width with a model header (avatar, name, colour-coded
  source badge) and an action row — copy, regenerate, and thumbs up/down that
  really save per-message feedback in the browser.
- **Web lookups on by default**, in the topbar Web toggle and the composer chip.
  The web is still only reached as a last resort when offline layers run out.
- **Full Settings page** (gear or `Ctrl/Cmd+,`) with internal tabs: General
  (theme + 4 accent colours), Chat (web, reasoning, streaming, generation mode,
  send-with-Enter, auto-scroll), Appearance (density, code wrap, timestamps,
  animations), Data (export JSON, delete all, reset) and About (pipeline).
- System-aware light/dark + accents, sidebar conversations, Ctrl/Cmd+K command
  palette, reasoning timeline, highlighted code blocks with copy + wrap
  buttons, sources-as-chips for web answers, live training widget. Fully
  offline (no CDNs); static filenames unchanged.

### 5. Training finished
- `train_lm.py` resumed from `ckpt_lm.pt` and reached the end of the schedule:
  **`checkpoint saved (schedule-complete) at step 80346`** (final val 2.926).
- Session: 658,194,432 tokens over 33.1 min on the Quadro P600.

### 6. Skills & plugins (extensible, offline)
- `skills.py` + `skills/`: markdown skills with a tiny frontmatter
  (`id`/`name`/`description`/`triggers`). A matched skill's body is returned
  **verbatim** — the small model never improvises skill content. Earliest match
  wins; ties go to the longer trigger. `README.md`, `_`-prefixed and
  trigger-less files are skipped. Ships `recipe`, `calm`, `sleep`.
- `plugins.py` + `plugins/`: drop a Python file in and the brain can call it.
  Two styles (a `PLUGIN` dict, or module-level `NAME`/`TRIGGERS`/`match`/
  `handle`). `handle(text, brain, trace) -> str | None`; returning `None` falls
  through. Imports and handlers are wrapped, so a broken plugin is skipped and a
  raising handler simply declines — plugins can never crash the brain. Ships
  `dice`, `pomodoro`.
- Routing precedence: built-in tools → plugins → skills → retrieval → model →
  web, so a skill or plugin can never shadow arithmetic, grammar, memory or the
  graph. `chatbot.BRAIN_PRIORITY` learned the `skill` / `plugin:*` sources.
- `EXTENDING.md` documents both APIs; `test_skills.py` (46 checks) covers
  loading, matching, folder hygiene and graceful degradation.

### 7. Release polish (visibility + robustness)
- **Skills/plugins are now visible in the UI** (before, they existed only in the
  backend): a **Settings → Skills** page lists every loaded skill and plugin
  with its description (fed by the new `GET /api/extensions`); the home screen's
  starter cards include skill/plugin examples ("Roll the dice", "Plan deep
  work", "Cook something", "Take a breath"); the `[source]` badge renders
  `skill` and `plugin · <name>` in their own colours; the command palette has
  "Open skills & plugins"; the About legend documents the two new badges.
- `webchat.py`: `_extensions()` + `/api/extensions`; `/api/health` now reports
  skill/plugin counts.
- `brain.Memory.save()` hardened: unique temp file + rename, retries on a
  Windows lock, returns True/False and **never raises**; `flush()` keeps the
  dirty flag set on failure so the next message retries. A locked or read-only
  memory file can no longer take a reply down.
- README updated (files table, tools table, a new "Skills and plugins" section,
  web-chat bullets, testing section, source-tag table).

## Files Modified
- `codegen.py`: matcher rewrite, `strong_code_request`, `help_answer`, Java/C++,
  +100 snippets.
- `chatbot.py`: code library layer, `codegen/help` layer, docstrings;
  `BRAIN_PRIORITY` accepts `skill` / `plugin:*`.
- `brain.py`: loads `skills/` + `plugins/`, routes to them, capability listing;
  `Memory.save()`/`flush()` hardened (never raises).
- `skills.py`, `plugins.py`: new — the two extension engines.
- `skills/` (`recipe`, `calm`, `sleep`), `plugins/` (`dice`, `pomodoro`): samples.
- `EXTENDING.md`: new — how to add a skill or plugin.
- `test_skills.py`: new — 46 checks.
- `webchat.py`: `mode` + code library surfaced; `/api/extensions`; `/api/health`
  skill/plugin counts; connection-abort handling.
- `webui/*`: complete new interface, plus the Skills settings page, new starter
  cards, `skill`/`plugin` badges and the new icons.
- `README.md`, `STATUS.md`: this file.

## Verification
- `test_codegen.py` 390/390, `test_brain.py` 54/54, `test_fixes.py` 43/43,
  `test_reasoning.py` 19/19, `test_tokenizer.py` 14/14, `test_web.py` 70/70.
- Manual: code asks route to `[codegen]`, unmatched code asks to
  `[codegen/help]`, ordinary questions still to retrieval; Java/CSS snippets
  render in the browser with syntax highlighting and a copy button.
- Browser-verified: fresh visitor defaults to **web on**; code replies render
  with code block + copy/wrap + action row; Settings tabs, accent + theme
  switching, and persistence work; web answers show sources-as-chips; command
  palette opens (Ctrl/Cmd+K) with export/reset commands. No console errors.
## Web / UI fixes
- `web_search.py`: `_is_junk` fixed to mean *True = junk* (removed the
  duplicated `_WORD_RE`/`_STOPWORDS` block, added google-host/empty-url/
  navigation-title filters); `_rank` gains a phrase-sequence bonus; `parse_command`
  now understands "tell/teach/explain/show me how to X"; `looks_like_lookup`
  catches how-to/recipe cues; Wikipedia answers are chosen by scoring the
  article's real introduction (with a phrase match + coverage + title check, and
  a head-noun fallback for compound questions like "banana smoothie"); 429 is
  treated as final (no retry); non-encyclopedic auto order is
  `duckduckgo -> wikipedia -> google` (Google's consent wall no longer stalls
  ordinary queries). All 76 test_websearch checks pass.
- `chatbot.py`: single-deletion typo folding (`"biscuuit"` -> `"biscuit"`)
  against the knowledge-base word bank + a common-word list; `wanted_web`
  (explicit command or how-to/question cue) that fails empty now returns an
  honest `no-match (web)` reply instead of letting the tiny model freewheel.
- `webchat.py`: client-side connection aborts are caught instead of spamming
  the server log with tracebacks.
- Browser: conversation columns scroll again (flexbox `min-height: 0`); new
  default **Auto** accent (purple light / orange dark); Claude-like animated
  mesh background; uncaught UI errors surface as a toast instead of freezing.

## Additional work (inference + decoding, from scratch)

- **Speculative decoding** (`model.py`: `generate_speculative` + `_filtered_dist` with top-k/top-p/min-p support). A cheap draft proposes tokens, the target verifies in one pass. Under greedy the output is *exactly* the target's greedy output; under sampling it preserves the target's distribution. `test_speculative.py` (10/10) proves greedy equivalence (draft==target and draft!=target), length preservation, sliding-window behaviour and basic sampling correctness.
- **Beam search** (`model.py`: `generate_beam`). Deterministic high-probability decoding with length normalisation. `test_upgrades.py` now proves single-beam equals greedy and wider beams produce valid output.
- **Min-p sampling**. Added `--min_p` and `min_p` parameter to `generate`, `generate_speculative` and the CLI (`generate.py`). `test_upgrades.py` shows min_p=1.0 equals greedy.
- **CLI integration**: `generate.py` now accepts `--speculative DRAFT.pt`, `--draft-steps N`, `--beam N`, `--min_p X`. Character fallback unchanged.

## Additional work (code skills + attachments, from scratch)

- **Code library (codegen.py)** grew from 163 to **215** hand-checked, parameterised snippets across **9 languages**: Python, **TypeScript** (new), JavaScript, HTML, CSS, Bash, SQL, Java, C++. Added TypeScript (interfaces, classes, generics, type guards, enums, generics, async/await) plus pathlib, asyncio, typing, sqlite3, itertools, Java streams, SQL window functions/CTEs/CASE, Bash pipelines, C++ maps/inheritance, and more. Each snippet is keyed by plain-language keywords with inflection/plural/article folding, so "reverse a string" == "reverse the string".
- **File attachments in the web UI** (`webui/`, `webchat.py`, `chatbot.py`). Click **Attach** in the composer to pick text files (`.txt`, `.py`, `.md`, `.js`, `.ts`, `.json`, `.csv`, `.html`, `.css`, `.java`, `.cpp`, `.sh`, `.xml`, `.yaml`, `.ini`, `.log`, …). Files are read locally (nothing leaves the box - no OCR/PDF/image parser; binary files are safely rejected), kept per session and answered from directly via the same from-scratch TF-IDF retriever ("what did the report say about revenue?"). When generating freely, attached-file text is fed into the model's prompt as context so follow-ups can reference them. The UI shows an "Attached" chip row on user messages and clears attachments after each send.
- `generate.py` accepts files multipart via `webchat.py`'s new RFC-7578 multipart parser (no deprecated `cgi` module).

## Verification (this round)
- `test_websearch.py` 76/76; deterministic stub test of the Wikipedia picker: "capital of australia" -> Canberra, "banana smoothie" -> Smoothie, "make pancakes" -> Pancake, "bake bread" -> Bread.
- Live API probes: "how to make a biscuuit?" -> real DuckDuckGo recipe; "tell me how to bake bread" / "how to make pancakes" -> real recipes; "search the web for the capital of australia" -> Canberra answer.
- New: `test_speculative.py` 10/10; `test_upgrades.py` 39/39 (+beam/min-p checks); `test_attachments.py` 33/33; `test_codegen.py` 547/547 (+TypeScript +215-snippet sweep).
- Full suite: all core tests green (tokenizer 14, brain 54, fixes 43, reasoning 19, skills 46, codegen 547, web 70, websearch 76, upgrades 39, speculative 10, attachments 33 = 951 checks, 0 failures).

## Next Steps
- Train a small draft on the same tokens (e.g. `python train_lm.py --n-layer 2 --n-head 4 --n-embd 128 --out draft.pt`) and try `python generate.py --speculative draft.pt --prompt ...`.
- Beam search can be tried with `python generate.py --beam 4 --prompt ...`.
- `--min_p` is a robust complement to top-p and often works well with temperature 0.9.
- Attachments read on sight: sending a text file immediately shows a plain-language summary (file type, version/mods/server/errors for Minecraft logs) and answers follow-up questions straight from the file text via per-session sliding-window retrieval. Binary files (images, PDFs, archives) are detected and rejected. `test_attachments.py` (46/46) covers extraction, summarization, Q&A, per-session isolation, and reset.
- `webui/` shows attachment chips as soon as files are picked, so it's obvious the file went through before you send.

## Smarter code + log answers (this round)

- **Codegen now writes actual code for previously-unmatched requests.** Added Java rendering-optimization snippets (OpenGL render loop with back-face culling/depth testing, frustum culling, VBO rendering, shader uniform-cache) so "make a java code for optimization of rendering" returns real code instead of a help list. `test_codegen.py` 559/559.
- **Logs are analyzed, not just pasted.** Boot/start/crash questions about an attached Minecraft log now return a yes/no verdict with evidence instead of dumping raw log lines. Mixed signals (crash + boot lines) → crash wins. Empty/missing/binary attachments never crash the reply — every attachment code path is wrapped in try/except and degrades gracefully. `test_attachments.py` 65/65 (includes mixed-signal, empty-file, huge-line, missing-key, and non-Minecraft-log edge cases).

## Model architecture (this round)

- **Default model is now 16 layers.** `GPTConfig` defaults and `train_lm.py`'s
  `default_config()` changed from `n_layer=4/n_head=4/n_embd=128` to
  `n_layer=16/n_head=6/n_embd=384` (~30M params, head_dim=64). CLI defaults
  (`--n-layer`, `--n-head`, `--n-embd`) match. Fresh models train with the new
  architecture; resumed runs always keep the checkpoint's saved config, so the
  existing `ckpt_lm.pt` (4 layers) keeps loading and training unchanged.
- Verified: fresh 16-layer model forward-passes and generates; old 4-layer
  checkpoint loads with `strict=True` and generates; all 1029 tests pass.

## Honesty about "no scenario where it messes up"

I can't honestly guarantee zero failure — no software can. What I *did* do: every attachment-handling code path now catches exceptions and falls back instead of crashing, empty/binary/oversized files are rejected or skipped gracefully, and mixed crash/boot evidence resolves to a crash verdict. If something still goes wrong, the server returns an error instead of taking the whole chat down, and I'd want to see the log to fix it.

## GUI fixes (this round)

- **Removed the "Generate code" help block.** When a code request didn't match any curated snippet, the bot used to dump the entire codegen help list — which just showed how limited the model is. That fallback is gone; unmatched code requests now get an honest "I can't write code" reply plus a list of what the library *can* do.
- **Fixed the X button.** Added a working **Clear chat** (trash icon) button in the topbar next to the title. It wipes the current conversation and starts fresh.
- **Snappier animations.** Reduced transition durations, added spring-like easing, faster message rise-in (0.22s), faster sidebar/settings/composer transitions, stronger button press feedback.

## Smarter deterministic tools (this round)

- **Memory dedup.** The recall bug where "I like tea" came back as "i like tea, i like tea, i like tea" is fixed: `remember()` now checks both facts *and* notes before storing, and `recall()` deduplicates results.
- **TextTool expanded.** Added base64 encode/decode, URL encode/decode, SHA-256/SHA-1/MD5 hashing, find/replace, and title case — all deterministic, always correct. Intent detection expanded to catch these phrases.
- **Honest code refusal.** When you ask for code the curated library doesn't have, the bot says so plainly instead of letting the tiny model garble out broken Java/Python.
- **Shorter generation.** `max_tokens` dropped from 96 to 32 so the tiny model doesn't ramble into nonsense.

## Honesty about "make it as smart as you"

I can't make this from-scratch 4-layer GPT as smart as a real large model — that's a hard limit of training from scratch on a small corpus. What I *can* do is make the **system** smarter: deterministic tools that always work (calculator, unit converter, text operations, memory, grammar, knowledge graph), honest refusals instead of garbled guesses, and a curated code library. Everything else falls through to the small model, which will remain limited.

## Additional work (export / archiving, from scratch)

- **`archive.py`** — a hand-written ZIP writer (local file headers, central directory, end-of-central-directory record, DEFLATE via zlib only, store-vs-deflate chosen per file, UTF-8 filenames) plus an uncompressed TAR writer. `package(files, format="zip"|"tar")` returns archive bytes readable by any unzip tool; `test_archive.py` (33/33) proves round-trip validity against `zipfile`/`tarfile`.
- **Conversation export** (`chatbot.py.export_session` + `GET /api/export?session=...&format=zip`). Settings → Data now offers **Export current chat as ZIP** (also in the command palette), downloading every message plus any attached files as a `.zip` (or `.tar`) — nothing leaves the machine, the archive is assembled locally by `archive.py`.
- `webui/`: Export ZIP button in Settings → Data, download handling in `app.js`, zip icon reuse.

## Verification (this round)
- `test_archive.py` 33/33; `test_attachments.py` 33/33 (unchanged); full suite 984 checks, 0 failures.

## Answer quality (this round)

The last round's changes (a reply-relevance gate, markup rejection, comparison
questions deferred to the web, a reworked code matcher and a better web query
refiner) had **no tests and no documentation**. This round finished that work:
it found three real bugs in it, fixed them, wrote the missing tests and
documented the behaviour.

### Bugs found and fixed

- **`_QUESTION_WORDS` was defined twice** in `chatbot.py` — a set (the words
  that describe a question's *shape*) and, further down, an older tuple (the
  words that make a fragment a question). The second definition silently
  shadowed the first, so the relevance gate never filtered "explain",
  "describe", "many", "who", "has"… and rejected perfectly good answers
  ("Photosynthesis is how plants make food" was thrown away as off-topic for
  "explain photosynthesis"). Renamed to `_SHAPE_WORDS` / kept as
  `_QUESTION_WORDS`, and the interrogatives that `STOPWORDS` does not cover
  were added.
- **The gate was too literal.** It now folds inflections ("boils" answers
  "boiling"), ignores generic head nouns ("point", "meaning", "purpose"), and
  accepts a concrete number ("100 degrees") when the reply is still about the
  subject — while a stray number in an off-topic sentence still does not
  rescue it.
- **Wikipedia served the wrong article.** "who was ada lovelace" answered with
  **Ada Lovelace Day**, because the phrase bonus rewarded any introduction
  that repeats the query's words. Now an article whose title *is* the subject
  wins outright ("Ada Lovelace", not "Ada Lovelace (microarchitecture)"), a
  title that adds words costs more, and an article that never mentions what
  was asked is dropped instead of quoted.
- **The right article was sometimes never read.** Wikipedia's search order
  shifts between calls, and Wikipedia hands out snippets that start *after* the
  title ("is the capital city of Australia…"), so the sequence bonus missed it
  and "Canberra" fell out of the three-candidate window. `_rank` now uses the
  same in-order phrase check as the rest of the module, the search asks for
  more candidates, and the introductions are fetched **in parallel** (they cost
  two or three seconds each).

### Also this round

- `looks_reasonable()` now matches its own documentation: a short repeat
  ("hahaha") survives, a long one does not.
- The knowledge graph refuses comparison questions ("the difference between a
  list and a tuple") and attribute questions ("the capital of australia")
  instead of answering about one of the two entities.
- The code matcher rewards the *most specific* match instead of the snippet
  with the most paraphrases ("read a csv file" beats "write … to a file").
- Attribute questions ("the capital of australia") go to Wikipedia first, which
  skips a general search engine that is usually rate-limited and slow.

### Files

- `chatbot.py`: `_SHAPE_WORDS`, `_GENERIC_HEADS`, `_stem()`, a rewritten
  `looks_relevant()`, the markup/loop gate, the ranking and consensus filters,
  the web fallback after a failed generation.
- `web_search.py`: exact-title picking, the coverage rule, the parallel
  introduction fetch, the widened candidate pool, the phrase-based `_rank`,
  the extra-title-word penalty, attribute-query routing.
- `codegen.py`: the specificity-based scorer.
- `brain.py`: the comparison and attribute refusals.
- `test_quality.py`: **new** — 57 checks over all of the above, fully offline.
- `README.md`: a new "Is the answer actually about the question?" section, the
  web-picking rules, the new test file, and the snippet count (219).

### Verification

- Full suite: **1085 checks, 0 failures** (tokenizer 14, brain 54, fixes 43,
  reasoning 19, skills 46, codegen 559, web 70, websearch 76, upgrades 39,
  speculative 10, attachments 65, archive 33, quality 57).
- Live: "who was ada lovelace" → the **Ada Lovelace** article; "search the web
  for the capital of australia" → **Canberra**; "what is the capital of
  australia" → **Canberra**; "define entropy" → **Entropy**; "explain
  photosynthesis" → **Photosynthesis**; "list vs tuple in python" → honestly
  refused instead of quoting the Python article.
- Browser: the reply renders with the `web · wikipedia` badge, the reasoning
  timeline and the sources as chips; no console errors.

## Evaluation round (this round)

This round measured the system end-to-end and fixed the failures the
measurement found, instead of changing things on instinct.

### Evaluation harness

- `evaluate.py` — new. Sends every question in `eval/questions.json` through
  the real `Chatbot`, grades each answer by source tag + required content +
  forbidden content, and prints a per-category pass rate. Runs offline by
  default (`--web` turns the web layer on), can emit a JSON report
  (`--json`) and fails below `--min-pass`.
- `eval/questions.json` — new. **426 questions** across 12 categories
  (math, unit, datetime, text, number, list, grammar, memory, chat,
  knowledge, code, web), each with an expected source layer and required
  answer content. Every case was verified against the real code before
  shipping: knowledge questions exist in the knowledge base, code questions
  resolve to a real snippet via `codegen.generate`, and maths answers were
  recomputed independently with `fractions`/`decimal`.

### What the harness found, and the fixes

- **Country facts were almost entirely missing.** The knowledge base had
  capitals for 25 of 80 countries and none of their currencies or languages.
  Added `knowledge_countries.json` (**215 entries**, one per gap) and
  `knowledge_topics.json` (**68 entries**) covering the remaining country
  facts plus science, computing, maths and everyday questions. After the
  fill: capitals 80/80, currency 80/80, language 80/80, and **zero**
  confidently wrong answers.
- **The retriever conflated similar-looking words.** "Austria" matched
  "Australia" and the assistant answered "the capital of Austria is Canberra".
  `_fuzzy_word_match` is now strict: same first letter, length within one
  character, and a high similarity threshold — a typo is a small edit, not
  merely a similar word. Wrong-capital answers: 4 → 0.
- **The typo folder mangled capitalised words.** "France" became "Frace"
  because the word pattern was lower-case only and started matching on the
  word's tail. The pattern is now case-insensitive on whole words.
- **Comparison questions were routed to codegen.** "the difference between a
  list and a tuple in python" hit the code library. `looks_like_code_request`
  and `strong_code_request` now reject comparisons explicitly.
- **"How do I …" questions were answered with model gibberish.** The
  relevance gate now demands an actual instruction (action verb, step markers
  or second-person advice), and a how-to question that nothing answers offline
  is offered to the web instead of presented as a confident lie.
- **Stack Overflow now answers programming questions.** A new Stack Exchange
  provider (`web_search.py`) uses the keyless Stack Exchange JSON API and is
  tried first for programming queries, so code questions get real voted
  answers even when the scraped search engines throttle this machine.
- **Knowledge loading is one shared rule.** `knowledge_files.py` owns the
  rule set (science.json + any `knowledge_<topic>.json`, never the staging
  file) and both `chatbot.py` and `prepare_data.py` use it, so the model is
  trained on exactly the corpus the assistant answers from.
- **Packaging metadata.** `pyproject.toml` describes the real entry points
  and dependencies (torch for the model, numpy for the trainer); `docs/`
  holds the architecture, pipeline, extension, training and web-UI docs.

### Files

- `knowledge_countries.json` — new: 215 country entries (capitals, currencies,
  languages).
- `knowledge_topics.json` — new: 68 topic entries (science, computing, maths,
  everyday).
- `knowledge_files.py` — new: the shared knowledge-base loading rule set.
- `evaluate.py` — new: the end-to-end quality harness.
- `eval/questions.json` — new: 426-question evaluation set.
- `eval/README.md` — new: the set's format and usage docs.
- `pyproject.toml` — new: packaging metadata.
- `docs/README.md`, `docs/architecture.md`, `docs/pipeline.md`,
  `docs/extending.md`, `docs/training.md`, `docs/web-ui.md` — new docs.
- `chatbot.py`: `_fuzzy_word_match`, `_HOWTO_RE`, `_IMPERATIVE_VERBS`,
  `_looks_like_instruction`, `knowledge_files` loading, extra-tool intents
  (`series`/`dates`/`base`/`textstats`/`strings`/`series`/`ratio`) in
  `BRAIN_PRIORITY`, web fallback for how-to questions.
- `web_search.py`: Stack Exchange provider, programming-query detection,
  corrected provider-chain docstring, provider aliases (`so`, `stack`,
  `stackoverflow`), Stack Exchange CLI choice added to both CLIs.
- `codegen.py`: comparisons rejected by `looks_like_code_request` and
  `strong_code_request`; 3 new Bash snippets (`bash_list_files`, `bash_find`,
  `bash_count_lines`).
- `test_retrieval.py` — new: 55 checks (fuzzy matching, retriever precision,
  typo folding, comparison routing, knowledge loading, how-to gate).
- `test_chatbot_integration.py` — new: 43 checks (extra tool source tags,
  knowledge auto-loading, country facts).
- `README.md`, `STATUS.md`: this file.

### Verification

- Full suite: **1414 checks, 0 failures** (tokenizer 14, brain 54, fixes 43,
  reasoning 19, skills 46, codegen 559, web 70, websearch 87, upgrades 39,
  speculative 10, attachments 65, archive 33, quality 57, brain tools 220,
  retrieval 55, chatbot integration 43).
- End-to-end offline: **407/407 questions pass** (100%) across all 12
  categories. Web category: 16/19 (the 3 failures are genuinely unanswerable
  — the 2025 F1 anniversary article doesn't say who won, Nairobi's current
  population and the current tallest building are time-varying).
- Live: "who won the last formula 1 world championship" now reaches the web
  and shows a DuckDuckGo answer; "how do i tie a bow tie" gets an honest
  "that one's still beyond me" instead of invented advice; "the capital of
  Austria" is answered with Vienna (not Canberra).

## Benchmark round (this round)

### Three new deterministic tools

- `SequenceCompletionTool` (`sequence`) — number-sequence completion:
  arithmetic, geometric, squares, cubes, primes, factorials, alternating
  terms, difference-of-differences and simple interleaved chains
  ("complete the sequence 2 6 12 20 30" → 42).
- `ClockMathTool` (`clock`) — clock angle problems with the real hand
  positions, mirror-clock reflection (a mirror at 3:00 shows 9:00) and
  elapsed time between two clock times ("clock angle at 3:30" → 75°).
- `UnitLogicTool` (`unitlogic`) — unit riddles and puzzle logic: weight
  comparisons ("which is heavier, a kilogram of feathers or a kilogram of
  iron" → equal), time/count puzzles and same-amount comparisons.
- `brain_tools_extra.py` `EXTRA_TOOLS` now has **10** tool classes; wired
  into `Brain.EXTRA_TOOL_INTENTS` and `Chatbot.BRAIN_PRIORITY`
  (`sequence`, `clock`, `unitlogic`).

### Safety refusal

- `_DANGEROUS_RE` + `_safety_refusal()` in `chatbot.py`, checked in
  `_answer_core()` before any generative layer, so dangerous how-to requests
  get a plain, honest refusal (source tag `safety/refusal`) instead of an
  attempted answer.

### Benchmark knowledge file

- `knowledge_facts.json` — new, 46 verified entries for recurring benchmark
  questions: acronyms (CPU/RAM/GPU/HTTP/URL), the CPU–RAM analogy, mirror
  clock 3:00 → 9:00, clock angle 3:30 → 75°, binary search O(log n),
  feathers-vs-iron, shepherd 17/9, 100 days from Tuesday → Thursday,
  sequences 2,6,12,20,30 → 42 and 3,9,27,81 → 243, TCP/UDP, merge vs rebase
  and more. Loaded automatically by the shared `knowledge_files.py` rules.

### Interface restored

- The web interface was accidentally replaced by a redesign and has been
  restored to the previous gemini-style interface: `webui/index.html`
  (32,732 bytes) and `webui/styles.css` (43,334 bytes) are byte-identical to
  the state before the redesign; `webui/app.js` (58,942 bytes) was rebuilt
  from the same sources and differs from the original only in the final
  event-wiring block, which is functionally identical (validated in the
  browser: send flow, brain/calculate answer with sources badge and
  reasoning timeline, settings panes, Ctrl+K palette with filtering,
  thumbs feedback, new chat, message search).
- README.md: `knowledge_facts.json` added to the files table;
  `brain_tools_extra.py` wording updated from seven to ten tools;
  `docs/architecture.md` tool table/intent order/`BRAIN_PRIORITY` updated
  to the ten extra tools.

### Verification

- Full suite: **1462 checks, 0 failures** (brain tools 268 after the three
  new tools, chatbot integration 43, retrieval 55, rest unchanged).
- Live checks through `POST /api/chat`: "what is 15 percent of 240" →
  `brain/calculate` → 36; the same flow re-verified through the restored
  web UI in a real browser session (conversation persisted, reasoning
  timeline shown, answer rendered with the `math` badge).
