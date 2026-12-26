# local-gpt

A **GPT language model built from scratch** and run **entirely offline**. No
API keys and no pretrained weights — every number in the model is trained here,
by us. The base model trains on a corpus that ships with the project, fully
offline.

There is also an optional path to a *bigger, more fluent* model trained on
public text. The network is used exactly once, to fetch raw text — never
weights — and everything after that runs offline. See
[Scaling up on real text](#scaling-up-on-real-text-optional).

It is a decoder-only Transformer (the same family of architecture behind GPT),
implemented by hand in PyTorch:

```
tokens -> token embedding + positional embedding
       -> N x [ LayerNorm -> Causal Self-Attention -> residual
                 LayerNorm -> Feed-Forward Network -> residual ]
       -> LayerNorm -> linear head -> next-character probabilities
```

The attention math, causal masking, residual wiring, weight tying and sampling
are all written in `model.py`. Only basic layers (`Linear`, `LayerNorm`,
`Dropout`, `Embedding`) come from PyTorch.

## Files

| File | Purpose |
|------|---------|
| `model.py`   | The GPT model, defined from scratch |
| `train.py`   | Trains a model on a corpus and saves a checkpoint |
| `generate.py`| Loads `ckpt.pt` and generates text |
| `chatbot.py` | Offline chatbot: code library + brain + TF-IDF retriever + GPT fallback (+ opt-in web lookup) |
| `codegen.py` | Curated library of 222 correct, parameterised code snippets across 9 languages (Python, TypeScript, JS, HTML, CSS, Bash, SQL, Java, C++) for explicit "write code" requests |
| `archive.py` | Hand-written ZIP/TAR archive writer (byte-level ZIP container, DEFLATE via zlib) for packaging files into downloads |
| `brain.py`   | Reasoning engine written from scratch: memory, calculator, grammar, knowledge graph |
| `brain_tools_extra.py` | Ten more deterministic brain tools: statistics, date arithmetic, number bases, text statistics, string shaping, series, sequences, clock maths, unit logic, ratios |
| `skills.py`  | Offline markdown **skills**: guides the brain returns verbatim (never hallucinated) when your message matches |
| `plugins.py` | Tiny Python **plugin** API: drop a file in `plugins/` and the brain can call it as a tool (crash-proof) |
| `web_search.py` | Optional, opt-in web lookup tool (keyless providers: DuckDuckGo instant, Bing, Wikipedia, Stack Exchange, Google; weather via Open-Meteo; direct page browsing) |
| `tools.py` | Deterministic helpers: URL extraction, unit conversion (temperature/length/weight/volume/speed/data), local clock/calendar, extractive page summarisation |
| `bpe.py`     | Byte-level BPE tokenizer, written from scratch (no `tokenizers`/`tiktoken`) |
| `knowledge_files.py` | Where the knowledge base lives: finds and combines the topic files |
| `evaluate.py` | Quality harness: runs a question set through the whole pipeline and reports the pass rate per category |
| `download_data.py` | One-time fetch of TinyStories + DailyDialog text (raw text only) |
| `download_books.py` | One-time fetch of public-domain history/world books (+ Wikipedia text with `--world`) |
| `download_more.py` | Second fetch: many more Gutenberg books, Simple English Wikipedia, and permissively licensed instruction data |
| `prepare_data.py`  | Builds `data/tokenizer.json`, `data/train.bin`, `data/val.bin` from that text |
| `train_lm.py`      | Resumable, time-boxed trainer for the token model (`ckpt_lm.pt`) |
| `train_report.py`  | Live training-progress dashboard (reads the checkpoint + log, renders HTML/SVG) |
| `webchat.py`       | Local web server: serves `webui/` plus `/api/chat`, `/api/stream` (NDJSON), `/api/stop`, `/api/train`, `/api/health`, `/api/extensions`, `/progress` |
| `term_ui.py` | Brand-new terminal-native CLI front end: ANSI phosphor palette, box-drawing banner, slash commands, timing and trace display |
| `webui/`           | The calm chat interface (quiet cards, no terminal cosplay) as static files: `index.html`, `styles.css`, `app.js`, `icon.svg` |
| `skills/`          | Markdown skills, loaded at startup (`recipe.md`, `calm.md`, `sleep.md` ship as examples) |
| `plugins/`         | Python plugins, loaded at startup (`dice.py`, `pomodoro.py` ship as examples) |
| `EXTENDING.md`     | How to add your own skill or plugin, with both plugin styles |
| `chat_format.py`   | The one chat template (role markers) shared by data prep and inference |
| `knowledge.json` | Local knowledge base (question variants + answers) |
| `science.json` | General-science knowledge base (physics, chemistry, biology, biochemistry, computer science, maths, earth & space); loaded automatically next to `knowledge.json` |
| `knowledge_general.json` | General knowledge: geography, history, people, computing, maths, everyday practical knowledge |
| `knowledge_countries.json` | Country facts: capitals, currencies and languages for 80 countries |
| `knowledge_topics.json` | Topic facts: science, computing, maths and everyday practical questions |
| `knowledge_games.json` | Game-development knowledge: game engine, Godot, Unity, Unreal Engine, game development, Minecraft, Roblox, Steam, consoles, esports, pixel art, modding, physics/rendering/game loop, 3D modeling/Blender |
| `knowledge_tech.json` | Tech knowledge: LLMs, ChatGPT, OpenAI, Nvidia (CEO Jensen Huang), Microsoft, Apple, Amazon, Google/Alphabet, Meta, Tesla, SpaceX, climate change, VR/AR, 3D printing, OSes, C++/Rust/Go/TypeScript, neural networks, GitHub, security, cloud, apps, malware, encryption, open source, Linux, API, database |
| `knowledge_facts.json` | Benchmark fact entries: acronyms, sequences, clock/mirror angles, unit puzzles, day arithmetic |
| `knowledge_everyday.json` | Practical everyday guides (cooking, cleaning, sleep, health basics, money, study, travel, digital safety, plus curated friendly replies), generated by `build_everyday_knowledge.py` from the `everyday_life*.json` files so retrieval answers them directly |
| `knowledge_extra.json` | Extra grammar/talk/reasoning material, merged into `knowledge.json` |
| `merge_knowledge.py` | Appends `knowledge_extra.json` into `knowledge.json` |
| `test_brain.py` | Regression tests for the brain and the chatbot |
| `test_tokenizer.py` | Regression tests for the BPE tokenizer |
| `test_fixes.py` | Regression tests for the audit fixes (math, chat format, history, decoding) |
| `test_codegen.py` | Regression tests for the code-snippet library |
| `test_reasoning.py` | Regression tests for reasoning orchestration (decomposition, consensus, verifier) |
| `test_speculative.py` | Regression tests for speculative decoding (correctness + length) |
| `test_upgrades.py` | Regression tests for KV cache, modern blocks, beam search, min-p, brain tools |
| `test_attachments.py` | Regression tests for file-attachment extraction and answering |
| `test_archive.py` | Regression tests for the hand-written ZIP/TAR writer |
| `test_skills.py` | Regression tests for skills and plugins (loading, matching, graceful degradation) |
| `test_websearch.py` | Regression tests for the web-search internals (parsers, ranking, retries) |
| `test_tools.py` | Regression tests for the from-scratch tools (URL extraction, unit conversion, clock/date, page summarisation) |
| `test_online_tools.py` | Offline tests for the online tools wired into the chatbot (URL browse, official website, weather) |
| `test_knowledge_v3.py` | Regression tests for the expanded game/tech knowledge (game engine, Godot, Unity, Unreal, minecraft, nvidia CEO, neural network, planet count) |
| `test_quality.py` | Regression tests for the answer-quality gates (relevance, ranking, article picking) |
| `test_brain_tools.py` | Regression tests for the ten extra deterministic brain tools |
| `test_retrieval.py` | Regression tests for retrieval precision (word matching, knowledge loading, routing) |
| `test_chatbot_integration.py` | Integration tests: extra tools in the chatbot, knowledge loading |
| `test_stream.py` | Token streaming (`on_token`) and cooperative stop (`should_stop`) hooks |
| `test_safety_and_guides.py` | Safety-gate precision (real harmful asks refused, benign ones allowed, crisis language supported) and everyday guide/orange retrieval routing |
| `test_v2.py` | v2 corpus manifests, thinking format, checkpoint tiers, terminal UI |
| `eval/questions.json` | The evaluation question set used by `evaluate.py` (426 questions) |
| `docs/` | Technical documentation: architecture, pipeline, extension APIs, training, web UI |
| `corpus.txt` | Fable/prose text used to train the base model (`ckpt.pt`) |
| `dialogue_corpus.txt` | Q&A dialogue text used to train the chat fallback (`chat_ckpt.pt`) |
| `requirements.txt` | Dependencies (PyTorch and numpy; the downloads need only the standard library) |
| `ckpt.pt`, `chat_ckpt.pt` | Created by training |
| `build_v2_data.py` | Curates the local token stream into an instruction-rich corpus and distills exact Q/A from the deterministic brain (`data/v2_train.bin`) |
| `build_sft_data.py`, `build_think_data.py` | Stage-2 tool-distillation SFT corpus and stage-3 `<think>` reasoning, code and everyday-life corpus |
| `everyday_life.json`, `everyday_life_extra.json`, `everyday_life_more.json`, `everyday_life_more2.json`, `everyday_life_more3.json`, `everyday_life_more4.json`, `everyday_life_chat.json` | Locally authored practical guides (cooking, cleaning, sleep, health basics, budgeting, study, travel, digital safety, home fixes, car basics, career/social skills) plus curated friendly replies (kind words, bad day, encouragement, meal ideas, short story). The first two are distilled into the thinking stage; all are published to runtime retrieval via `build_everyday_knowledge.py` |
| `build_code_think.py`, `build_final_data.py` | Verified code reasoning corpus (800 executed Python/JS/SQL tasks + 1,446 snippets) and final combined corpus |
| `eval_v2.py`, `eval_model.py` | Validation loss + 100 held-out exact Q/A; and a multi-domain benchmark (exact, code, everyday, thinking) |
| `run_v2_windows.ps1`, `run_v2_sft.ps1`, `run_v2_think.ps1`, `run_v2_final.ps1` | Resumable training stages with live `train.log` telemetry and atomic checkpoint writes |
| `SHOWCASE.md` | What to try in the new terminal chat |
| `docs/v2.md` | The v2 data recipe, training schedule and honest limits |
| `ckpt_v2.pt`, `ckpt_v2_sft.pt`, `ckpt_v2_think.pt`, `ckpt_v2_final.pt`, `ckpt_v2_final.pt.best` | The v2 model tiers created by training (`final.best` > `final` > `think` > `sft` > `v2` auto-loaded) |
| `ckpt_lm.pt`, `data/` | Created by `prepare_data.py` + `train_lm.py` |
| `training_progress.html` | A snapshot of the training dashboard (`python train_report.py`) |
| `brain_memory.json` | Created at runtime: the brain's long-term memory |

## The brain (reasoning built in code)

`brain.py` is the answer to "the model cannot think by itself". Instead of
pretending a few million learned numbers can reason, the assistant is given real
tools that do genuine work. Each one is written from scratch and reports a
**trace** of the steps it actually took, so it can show its work.

| Tool | What it really does | Example |
|------|---------------------|---------|
| **Memory** | Stores facts across sessions and extracts them from plain sentences | "my name is Sam" → remembers `name is sam` |
| **Calculator** | A recursive-descent parser and evaluator (no `eval`), with percentages | "12 plus 30 times 2" → `12 + 30 * 2 = 72`; "20% of 80" → `16` |
| **Grammar engine** | Names the twelve tenses and fixes real errors by rule | "he go" → "he goes"; "i have went" → "i have gone" |
| **Knowledge graph** | Entities and typed relations, with multi-hop path finding and **is-a inference** | "how is a dog related to a living thing" → dog → animal → living thing; "is a whale a fish?" → no, a mammal |
| **Date & time** | Calendar arithmetic from the standard library | "how many days between 2020-01-01 and 2021-01-01" → 366 days |
| **Unit converter** | Exact factors for length, mass, volume, data and temperature | "convert 5 km to miles" → `3.10686 miles` |
| **Number theory** | Primality, nth prime, factorial, Fibonacci, gcd, lcm, and counting (combinations/permutations) | "what is the 10th prime" → `29`; "5 choose 2" → `10` |
| **List maths** | Sum, mean, median, range, product, sort, variance, standard deviation and mode | "average of 3, 7, 10" → `6.66667`; "std of 2 4 4 4 5 5 7 9" → `2` |
| **Text tools** | Reverse, word/character count, upper/lower case, palindrome test | "reverse the word stressed" → `desserts` |
| **Skills** | Returns a markdown guide from `skills/` verbatim when your message matches its triggers | "how do I cook pasta" → the recipe skill's guide |
| **Plugins** | Runs a Python tool from `plugins/` and returns its result | "roll 2d6" → `6 + 3 = 9`; "pomodoro for 90 minutes" → a work/break plan |

The brain runs first; if it has nothing to say it hands off to retrieval, then
to the model. It never guesses — when a tool cannot answer, it stays silent and
lets the next layer try. A single sentence may suit several tools ("sum of 3 and
4" is both arithmetic and a list operation), so the reasoner tries the plausible
ones in priority order and keeps the first that produces a real answer.

```powershell
python chatbot.py --no-gpt --show-thinking --message "how is a dog related to a living thing"
python chatbot.py --no-gpt --message "my name is Sam"
python chatbot.py --no-gpt --message "what is my name"
python chatbot.py --no-gpt --message "what is 12 plus 30 times 2"
python chatbot.py --no-gpt --message "correct this: i have went home"
python chatbot.py --no-gpt --message "is a whale a fish"
python chatbot.py --no-gpt --message "convert 5 km to miles"
python chatbot.py --no-gpt --message "what can you do"
python test_brain.py
```

`--show-thinking` prints the brain's working inside a `<thought>` block, keeping
the reasoning separate from the final answer shown to you.

## Skills and plugins (extend it without touching the core)

Two folders let you teach the assistant new things at startup — no edits to
`brain.py` or any other core file:

- **`skills/`** — plain **markdown** files. Each has a tiny frontmatter block
  (`id`, `name`, `description`, `triggers`) and a body. When your message
  matches a trigger, the brain replies with the body **verbatim** — the small
  model is never allowed to improvise a skill's content, so a skill is always
  honest and offline. Three ship as examples: `recipe.md` ("how do I cook
  pasta"), `calm.md` ("help me calm down") and `sleep.md` ("I can't sleep").
- **`plugins/`** — **Python** files that act as real tools. A plugin declares a
  name, a description, triggers and a `handle(text, brain, trace)` function that
  returns a string (or `None` to decline and let the brain fall through). A
  plugin can use the brain it is handed (`brain.memory`, `brain.calculator`,
  …). Two ship as examples: `dice.py` ("roll 2d6") and `pomodoro.py` ("pomodoro
  for 90 minutes").

Both load once at startup. A missing folder, a broken plugin, or a malformed
skill is skipped rather than fatal; a plugin that raises mid-answer simply
yields no answer. Built-in tools always run first, so a skill or plugin can
never shadow arithmetic, memory or the knowledge graph. Routing precedence is
**built-in tools → plugins → skills → retrieval → model → web**.

**`EXTENDING.md`** has the two-minute guide to writing your own. The terminal UI
lists everything that loaded under **⚙ → ENGINE** (or `/skills`), and `test_skills.py`
covers the loading, matching and degradation behaviour.

```powershell
python chatbot.py --show-source --message "roll 2d6"
python chatbot.py --show-source --message "how do I cook pasta"
python test_skills.py
```

## Chatbot (brain + retrieval + generated fallback)

The base model above is a text **generator**, not a chatbot. `chatbot.py` adds a
real conversational front end with five offline layers (plus an opt-in sixth):

1. **Code library** (`codegen.py`) — an explicit "write code for ..." request is
   matched against a curated, hand-checked library of 222 correct,
   parameterised snippets across **Python, TypeScript, JavaScript, HTML, CSS,
   Bash, SQL, Java and C++**. It answers first, so a request for real code never
   gets a
   broken guess from the tiny model. Matching is token-based (word boundaries,
   plurals and synonyms all count, so "reverses a string" finds "reverse a
   string"), and anything it cannot match falls straight through to the layers
   below. If a request is unambiguously code but no snippet fits, the bot says
   so honestly and lists what the library *can* generate, instead of inventing
   broken code.
2. **Brain** (`brain.py`) — real tools that do actual work: persistent memory,
   a calculator, a rule-based grammar engine and a knowledge graph for multi-hop
   reasoning. It also runs the **skills** (`skills/`) and **plugins**
   (`plugins/`) you add. See [The brain](#the-brain-reasoning-built-in-code) and
   [Skills and plugins](#skills-and-plugins-extend-it-without-touching-the-core)
   above.
3. **Retriever** — a TF-IDF matcher written from scratch (no libraries) that
   looks up your message in `knowledge.json` and returns a real answer. A
   companion `science.json` (basic physics, chemistry, biology, biochemistry,
   computer science, maths and earth/space facts) sits next to it and is merged
   in automatically, so the bot also knows general science. It uses
   content words (function words stripped, but pronouns kept — the subject
   matters for grammar), plus two guards against off-topic matches:
   - a **word threshold** (`--word-threshold`, default 0.70)
   - a **coverage threshold** (`--coverage-threshold`, default 0.66) — the
     entry must actually answer most of your message's content words, so
     "do you like pizza" does not match just because both say "you"
   - a **whole-phrase check** (`--phrase-threshold`, default 0.80) for
     greetings and small typos like "what is teh weather". A phrase match is
     trusted only when the entry also covers your message's content words, so a
     templated near-miss ("what is the capital of Vanuatu") is not answered with
     an unrelated local fact ("...of France is Paris").
4. **Generation** — when nothing matches well, the trained token model
   (`ckpt_lm.pt`) answers. It now receives the **conversation so far** in the
   shared chat template (`chat_format.py`), so replies stay on topic across
   turns instead of treating every message as the first. If `ckpt_lm.pt` is
   absent it falls back to the tiny character model (`chat_ckpt.pt`).
5. **Web lookup (on by default)** — used only as a last resort, so the offline
   layers above always keep first refusal. An explicit "search the web for ..."
   (or a factual question the layers above cannot answer) is looked up online and
   answered **with sources**, instead of letting the small model guess. Disable it
   with `--no-web`. See
   [Web lookup](#web-lookup-on-by-default-easily-turned-off).

It also answers simple arithmetic exactly (e.g. "what is 7 times 8").

### Is the answer actually about the question?

A tiny model will happily write a grammatical sentence about nothing at all —
"Once I had a great deal of business…" in answer to "who was Ada Lovelace".
Showing that as an answer is worse than admitting ignorance, so every
generated reply has to pass a **relevance gate** before it is shown:

- a factual question ("who…", "what…", "define…", "how many…") only accepts a
  reply that actually talks about the subject — it must mention the question's
  content words, or give a number;
- the gate does **not** demand the question be echoed back: "explain
  photosynthesis" is answered by "Photosynthesis is how plants make food",
  and "boils" counts as "boiling";
- a reply that leaked a template fragment (`<|user|>`, `<formula>`) or a
  device loop is rejected outright;
- off-topic samples are dropped *before* the self-consistency vote, so two
  wrong-but-fluent samples cannot outvote one right one;
- if nothing usable is left and the question is a fact, the web gets a turn —
  and if the web cannot answer it either, the bot says so plainly.

`test_quality.py` covers all of this.

The bot keeps a per-session message history (capped to the model's context
window) and records every turn, whether the answer came from the brain,
retrieval or generation. `New chat` in the web page (or `bot.reset(session)`)
clears it without touching long-term memory or the knowledge base.

> **Reality check:** the token model is a few million parameters trained for a
> limited number of hours. It writes short, grammatical, mostly on-topic
> sentences; it does not reason and its facts can be wrong. Reliable answers come
> from the brain and the knowledge base. Run with `--no-gpt` if you want every
> reply to be dependable.

```powershell
python chatbot.py                       # interactive chat
python chatbot.py --message "hello"     # one-shot
python chatbot.py --show-source         # show which layer answered
python chatbot.py --show-thinking       # show the brain's reasoning steps
python chatbot.py --no-brain            # turn off the reasoning brain
python chatbot.py --no-gpt              # retrieval + brain only
```

### Web terminal (type in your browser)

Prefer a console over the command line? Serve the same bot on localhost:

```powershell
py -3.11 webchat.py                     # then open http://127.0.0.1:8765
```

A small standard-library HTTP server (no new dependencies, localhost only)
serves a calm chat interface in `webui/` (`index.html`, `styles.css`,
`app.js`, `icon.svg`) — quiet cards, muted neutrals and no terminal
cosplay (no ASCII banner, no glow, no scanlines by default), with dark and
light themes.

What you get:

- **Chat cards and streaming** — replies stream into a calm card, with
  **Send** / **Stop** buttons, source tags and a collapsible reasoning
  trace.
- **Layer transparency** — each reply is prefixed with a `[source]` tag,
  response time, copy/redo controls and a collapsible reasoning trace box
  showing what the brain actually did.
- **Deterministic tools** (offline, exact) — the local clock/date for
  "what time is it", unit conversion ("100 f to c", "how many miles is
  10 km"), URL extraction and extractive page summarisation, plus online
  tools when web is on: pasted-URL browse, "what is X's website" (official
  site lookup), and weather by city (Open-Meteo).
- **Expanded knowledge** — `knowledge_games.json` (game engine, Godot,
  Unity, Unreal Engine, Minecraft, Roblox, game development, 3D modeling,
  pixel art, physics, modding, …) and `knowledge_tech.json` (LLMs,
  ChatGPT, Nvidia/Jensen Huang, Microsoft, Apple, Amazon, Google, Meta,
  Tesla, SpaceX, climate change, VR/AR, 3D printing, OSes, C++/Rust/Go/
  TypeScript, neural nets, GitHub, security, cloud, apps).
- **File attachments** — click the attach button or drag files onto the
  composer (`.txt`, `.md`, `.py`, `.js`, `.ts`, `.json`, `.csv`, `.html`,
  `.css`, `.java`, `.cpp`, `.sh`, `.xml`, `.yaml`, `.ini`, `.log`, …).
  Files are read locally, shown as chips, and answered from directly;
  binary files are rejected safely.
- **Live trainer readout** in the session pane footer (step, percent, loss,
  ETA) and an online indicator (`/api/health`) showing the active
  checkpoint (`ckpt_v2.pt` once trained).
- **Settings (`:config`)** — theme, reasoning trace, generation mode, web
  toggle, loaded skills/plugins, ZIP export and local-data reset.
- **Export as ZIP** — downloads the whole conversation plus attached files,
  assembled locally by `archive.py`.
- **Web lookups** — on by default but only used as a last resort; pass
  `--no-web` to stay fully offline (the UI chip reflects the server's
  setting).

Conversations are stored in your browser (nothing is sent anywhere) and each one
keeps its own history on the server, so you can switch between chats and start a
fresh one with **+ New chat**. It picks up the token model automatically once
`ckpt_lm.pt` exists.

Useful flags:

```powershell
python webchat.py --device cpu          # run the models on CPU (e.g. while training)
python webchat.py --no-gpt              # brain + retrieval only, no generation
python webchat.py --best-of 1           # draw 1 sample instead of ranking 2
python webchat.py --no-web              # disable web lookups, fully offline
```

### Web lookup (on by default, easily turned off)

Web access is on by default but only ever used as a **last resort**: the offline
layers are always tried first. Pass `--no-web` to disable it completely and stay
fully offline.

```powershell
python chatbot.py --message "search the web for the capital of Australia"
python chatbot.py --no-web --message "the capital of Australia"   # offline only
python webchat.py                       # Web toggle shown, on by default
python webchat.py --no-web              # toggle disabled / fully offline
```

How it behaves:

- **Offline first.** The brain, the calculator and the knowledge base are tried
  first; the web is only reached when they have nothing, and only for
  question-shaped or current-events messages (never greetings or stories).
- **Toggle in the UI.** The "Web" switch (Settings) turns *implicit* lookups on or
  off for your session; an explicit "search the web for ..." is honoured whenever
  web access is enabled at the server.
- **Answers are cited.** Replies quote the top result and list the sources as
  links rather than paraphrasing with the tiny model; the badge reads
  `web (wikipedia)` or `web (duckduckgo)`, and the reasoning panel records the
  lookup.
- **Providers and privacy.** Queries go to a search provider: DuckDuckGo's
  html/lite endpoints are tried first (free, keyless, but it rate-limits after a
  few queries and is then backed off), then the Wikipedia API (reliable and
  openly licensed, so it is the usual fallback). Force one with
  `--web-provider duckduckgo|wikipedia|bing|stackexchange`. The implementation is `web_search.py`,
  standard library only.
- **The right article is chosen.** For an encyclopedic question the Wikipedia
  API is asked for several candidates, their introductions are read (in
  parallel, so the reply is not held up) and the one that is *about* the
  subject wins — "who was ada lovelace" answers with the **Ada Lovelace**
  article, not "Ada Lovelace Day" or "Ada Lovelace (microarchitecture)". A
  candidate that never mentions what was asked is dropped rather than quoted.
- **A wrong answer is refused.** If no article really covers the question
  ("list vs tuple in python" has no Wikipedia article), the bot says it could
  not find a reliable answer instead of serving a related-but-wrong page.
- **Direct tools when web is on.** Three precise intents are served before
  search, with their own source tags:
  - a pasted URL ("read https://example.com") is fetched and summarised;
  - "what is X's website" finds the official site (Wikidata/Wikipedia, then
    a web search for "<subject> official website");
  - a weather question ("what is the weather in lahore") gets live
    conditions from Open-Meteo.
  Each is offline-safe: with `--no-web` these fall through to the offline
  layers.

Treat web results as **untrusted**: they are external text and can be wrong or
out of date. Nothing is fetched, cached or sent until you explicitly enable web
access and ask for a lookup.

While a token model is training you can watch its progress visually: open
**http://127.0.0.1:8765/progress** (also linked as **training progress** in the
sidebar footer). The page reads `ckpt_lm.pt` and `train.log` and shows an overall
progress ring, an epoch-by-epoch bar, key numbers (step, steps left, ETA, loss,
validation loss, throughput) and a loss chart drawn as inline SVG. It refreshes
itself every 10 seconds, so it stays live. For a static snapshot:

```powershell
python train_report.py                  # writes training_progress.html
```

When the language layer is used, it now draws several samples and keeps the one
with the best coherence/relevance score (`score_reply` in `chatbot.py`), so you
see its most sensible attempt rather than whichever came out first.

Train the fallback (produces `chat_ckpt.pt`):

```powershell
python train.py --corpus dialogue_corpus.txt --out chat_ckpt.pt --max_iters 3000
```

To teach it something new, add an entry to `knowledge.json` — no retraining
needed. Example:

```json
{ "q": ["what is your mascot"], "a": "A small offline otter, of course." }
```

## Live monitoring (training & inference)

A separate, read-only monitoring system for the model: an async JSONL telemetry
stream (`telemetry.py`), a web dashboard and a terminal dashboard. Neither
monitor imports torch or allocates GPU memory - they are separate processes
that only read the stream and query the NVIDIA driver / OS through
`nvidia-ml-py` and `psutil` (every unsupported sensor - e.g. board power on a
Quadro P600 - renders as `N/A` instead of crashing).

```powershell
pip install psutil nvidia-ml-py rich
python monitor_web.py                 # http://localhost:8765 (static/dashboard.html)
python monitor_cli.py                 # rich.live terminal dashboard
```

Both read `logs/telemetry.jsonl` by default (`--log <path>`); the CLI also
takes `--interval 1.0`, `--mode train|infer|all` and `--once` (one frame, for
scripts). The web page offers a 0.5/1/2/5 s refresh selector, pause/resume,
session reset, CSV/JSON export and a training/inference mode filter. The web
monitor and the chat server both default to port 8765, so run one of them with
`--port 8766` when using both - or start both at once with the launcher:

```powershell
powershell -ExecutionPolicy Bypass -File run_local.ps1
# chat    http://localhost:8766
# monitor http://localhost:8765
```

To feed the monitors from a real run:

```powershell
python train_lm.py --telemetry logs/telemetry.jsonl
```

The chat server writes generation telemetry automatically (context window,
KV-cache size, TTFT, inter-token latency, tokens/s, sampling settings) to
`logs/telemetry.jsonl`, so the dashboard shows live numbers while you chat
too. Inference code can log the same events with
`MetricsLogger.log_generation(...)`. Without any
producer both dashboards still show GPU/CPU/RAM live, and
`python test_telemetry.py` emits a simulated training + inference session
(including a rising context window) so they can be tried immediately.

## Grammar and basic conversation

The knowledge base includes English **grammar** and **everyday small talk**, so
it can explain tenses and hold a normal conversation:

```powershell
python chatbot.py --no-gpt --message "present perfect tense"
python chatbot.py --no-gpt --message "a vs an"
python chatbot.py --no-gpt --message "in on at time"
python chatbot.py --no-gpt --message "what are irregular verbs"
python chatbot.py --no-gpt --message "present simple vs present continuous"
```

It also answers common **sentence corrections**:

```powershell
python chatbot.py --no-gpt --message "correct this i have went home"
python chatbot.py --no-gpt --message "correct this she is go to market"
python chatbot.py --no-gpt --message "correct this we will travels next week"
```

Grammar is stored in `knowledge.json` (tenses, articles, prepositions,
pronouns, comparatives, modals, irregular verbs, sentence structure, punctuation
and conversational style). To add more, edit `knowledge_extra.json` and run:

```powershell
python merge_knowledge.py
```

It appends any new entries into `knowledge.json` and skips ones already present,
so it is safe to run repeatedly.

## Testing it

```powershell
python test_brain.py                  # regression tests (54 brain, tools + chatbot checks)
python test_codegen.py                # regression tests (559 code-snippet library checks across 9 languages)
python test_reasoning.py              # regression tests (19 decomposition / voting / verifier checks)
python test_tokenizer.py              # regression tests (14 BPE tokenizer checks)
python test_fixes.py                  # regression tests (43 audit-fix + science + report + ranking checks)
python test_web.py                    # regression tests (70 opt-in web-lookup checks, all offline)
python test_websearch.py              # regression tests (76 web_search internals, all offline)
python test_quality.py                # regression tests (57 answer-quality gate checks, all offline)
python test_skills.py                 # regression tests (46 skill/plugin loading + matching checks)
python test_upgrades.py               # regression tests (KV-cache parity + modern blocks + beam/min-p + 4M default config + new brain tools)
python test_speculative.py            # regression tests (10 speculative-decoding correctness checks)
python test_attachments.py            # regression tests (33 attachment extraction + answering checks)
python test_archive.py                # regression tests (33 hand-written ZIP/TAR archive checks)
python smoke_train.py                 # ~4M modern model: trains, loss falls, checkpoint resumes (needs torch)
python chatbot.py --show-source --message "what is a transformer"
python chatbot.py                     # interactive chat (type quit to exit)
python chatbot.py --no-gpt            # no generation, brain + retrieval only
python generate.py --chat --prompt "what is the past tense" --tokens 200
```

`--show-source` reveals how each reply was produced:

| Tag | Meaning |
|-----|---------|
| `codegen` | A curated, tested code snippet (Python, JS, HTML, CSS, Bash, SQL, Java or C++) |
| `codegen/help` | Clearly a code request, but no snippet matches; lists what it *can* generate |
| `retrieval (words 1.00, cov 1.00)` | Found a real answer in `knowledge.json` |
| `phrase match (0.90)` | Close whole-phrase match (greetings, typos) |
| `brain/calculate` | Solved by the brain's calculator |
| `brain/grammar_correct`, `brain/grammar_tense` | Grammar engine |
| `brain/remember`, `brain/recall` | Long-term memory |
| `brain/graph_path`, `brain/graph_define`, `brain/graph_isa` | Knowledge-graph reasoning and is-a inference |
| `brain/datetime` | Calendar / date arithmetic |
| `brain/convert` | Unit or temperature conversion |
| `brain/number` | Number theory (prime, factorial, Fibonacci, gcd/lcm) |
| `brain/list` | Statistics / sorting over a list of numbers |
| `brain/text` | String operations (reverse, count, case, palindrome) |
| `brain/skill` | A markdown skill from `skills/` (returned verbatim) |
| `brain/plugin:<name>` | A Python plugin from `plugins/` produced the answer |
| `brain/capabilities` | The bot listing what it can do |
| `math` | Computed by the simple arithmetic safety net |
| `generated` | Token model (with conversation history), or char model if token model missing |
| `generated (char)` | The tiny character fallback |
| `no-match` | It says it does not know (use `--no-gpt`) |

### Diagnosing a wrong answer

```powershell
python debug_retrieval.py "your question here"
```

Prints the top word-level and phrase-level candidates with scores, so you can
see why something matched (or did not) before editing `knowledge.json`.

## Setup

PyTorch and numpy are needed (numpy only by the token trainer). If they are missing:

```powershell
pip install -r requirements.txt
```

## Train

```powershell
python train.py
```

This runs 3000 iterations and prints train/val loss, then a sample. On a CPU it
finishes in a few minutes; with an NVIDIA GPU (CUDA) it is much faster. A
saved model is a few megabytes.

Want a bigger model or longer run?

```powershell
python train.py --max_iters 8000 --n_layer 6 --n_head 6 --n_embd 192 --block_size 192
```

## Generate

Interactive:

```powershell
python generate.py
```

Non-interactive:

```powershell
python generate.py --prompt "The fox" --tokens 500 --temperature 0.8 --top_k 40
```

- `--temperature` — lower (e.g. 0.5) is safer/repetitive, higher (e.g. 1.1) is wilder.
- `--top_k` — restrict sampling to the k most likely next characters.
- `--top_p` — nucleus sampling: keep the smallest token set whose probability sums to this much (default 0.95).
- `--min_p` — min-p sampling: drop tokens below this fraction of the top token's probability (`0 < min_p <= 1`). It adapts to how confident the model is; `--min_p 1.0` makes decoding greedy. Combines well with `--top_p`.
- `--beam N` — deterministic **beam search** with `N` beams. Trades speed for quality and ignores the temperature / top-k / top-p / repetition controls.
- `--speculative DRAFT.pt` — **speculative decoding**. A smaller draft model proposes tokens and this (larger) model verifies them in a single pass. Output is drawn from exactly the same distribution as plain generation, but with far fewer target passes — so it is faster whenever the draft agrees often. The draft must share the target's tokenizer (`--draft-steps` sets how many tokens it proposes per round, default 4).

Train a draft for speculative decoding with the flags you already have — a small
model on the same tokens:

```powershell
python train_lm.py --n-layer 2 --n-head 4 --n-embd 128 --out draft.pt
python generate.py --chat --speculative draft.pt --prompt "Once upon a time" --tokens 300
```

## How it learns

The model is shown the corpus one character at a time and asked to predict the
next character. Every wrong guess nudges its internal numbers slightly so the
next guess is better. Repeated over thousands of batches, it discovers
spelling, word boundaries, sentence structure and the style of the corpus —
without ever being taught any grammar.

## A note on overfitting

The bundled corpus is intentionally small (~12,000 characters), so after a few
thousand steps the ~800K-parameter model starts to **memorize** the text: train
loss keeps falling while validation loss slowly rises. That is why the sample
output above can look almost verbatim. With such a tiny dataset this is
expected and is a useful lesson in itself.

To get more original (and harder-to-memorize) text, either:

- train for fewer steps — the sweet spot on this corpus is around 750–1000
  iterations (`python train.py --max_iters 1000`), or
- make the corpus much larger (paste in your own book-length text), or
- shrink the model (`--n_layer 3 --n_embd 96`) and raise `--dropout 0.2` /
  `--weight_decay 0.1` so it has less capacity to memorize.

The training script now supports `--weight_decay` (default 0.01) for this
purpose.

## Scaling up on real text (optional)

The bundled corpus is tiny, which caps how fluent the model can be. The single
biggest upgrade available without borrowing anyone's weights is **better data
and a bigger vocabulary**: public text to learn from, and a sub-word tokenizer
so the model spends its capacity on words instead of spelling.

This is a separate, optional path. It is the only part of the project that uses
the network, and only once.

### What it uses (raw text only — never weights)

| Source | Licence | Why |
|--------|---------|-----|
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | CDLA-Sharing-1.0 | Purpose-built so tiny models produce coherent English |
| DailyDialog | CC BY-NC-SA 4.0 | Natural everyday back-and-forth conversation |
| Public-domain books (Project Gutenberg, listed via `gutendex.com`) | public domain | History, science, mathematics, literature, children's stories |
| Wikipedia-derived corpus (`wikitext-103`) | CC BY-SA | Broad world knowledge |
| [Simple English Wikipedia](https://dumps.wikimedia.org/simplewiki/) | CC BY-SA | Plainer-language world knowledge that fits a small model |
| [Databricks-Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | CC BY-SA 3.0 | Instruction-following, in the assistant format |
| [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1) | Apache 2.0 | Multi-turn assistant conversation |

Downloading *text* does not break "from scratch": the model, the tokenizer and
the training loop are all still ours. What we will not do is download someone
else's finished model. Every source is either public domain or an open licence
(CC BY-SA, Apache 2.0, CDLA); CC BY-SA sources carry attribution and share-alike,
so keep those terms in mind if you redistribute. `download_more.py` writes one
plain-text file per source, so you can inspect exactly what was learned from.

> **What "the world" does (and does not) mean here:** the Wikipedia-derived
> corpus is a snapshot (2018) — like an old encyclopedia, not live news — and
> the public-domain books are older still. That is the honest way to teach an
> offline model about the world. Expect it to *talk* about history, science and
> citizenship; do not expect it to know 2026 events.

### The pipeline

```powershell
# 1. One-time text downloads (the network is used only here)
python download_data.py            # TinyStories + DailyDialog
python download_books.py --world   # history books + Wikipedia world text
python download_more.py            # more books + Simple English Wikipedia + instructions

# 2. Build the tokenizer and the token files (once)
python prepare_data.py

#    (later, after editing knowledge.json, rebuild WITHOUT retraining the
#     tokenizer so your existing checkpoint stays valid)
python prepare_data.py --keep-tokenizer

# 3. Train, in whatever windows you have, resuming each time
python train_lm.py --minutes 45
```

`prepare_data.py` lays the dialogue and the knowledge-base Q/A pairs out in the
chat template (`chat_format.py`), so the model learns to **answer** rather than
only continue prose, and holds out a slice of those pairs for validation. How
much of each source goes in is up to you: `--train-mb`, `--book-mb`, `--wiki-mb`,
`--simple-wiki-mb` and `--instruction-mb` set the byte budgets, and
`--chat-repeats` / `--instruction-repeats` decide how often the chat and Q/A data
is repeated (repetition is what makes a small model actually follow the format).

`train_lm.py` checkpoints **everything** — weights, optimizer, learning-rate
position, tokens seen, elapsed time, a tokenizer content hash and the schedule
horizon — so it can be stopped at any time (the `--minutes` limit or Ctrl-C) and
continued later with the same command. Short sessions accumulate into one model.
The learning-rate schedule is sized from `--epochs` (default 3) unless you pass
`--max-steps`, so the cosine decay actually reaches `min_lr` instead of stopping
near the peak.

On a small GPU (or when your desktop competes for VRAM), keep the effective
batch the same while shrinking the micro-batch:
`--batch-size 16 --grad-accum 2`. The tokens per step, the schedule and the loss
are unchanged; only peak memory drops. A busy live wallpaper or game engine can
also starve the GPU — check that nothing else is holding it before a long run.

Once `ckpt_lm.pt` exists, `chatbot.py` automatically prefers it over the tiny
character fallback (the startup mode line will say `token GPT fallback`).

### Honest expectations

- This buys **fluency and a chat format**, not **reasoning**. A model this size
  can write simple, grammatical, on-topic sentences and follow the turn
  structure it was trained on; it still cannot think. Reasoning stays in the
  brain, as it should.
- Training mixes story text (fluency) with dialogue and knowledge-base Q/A pairs
  laid out in the chat template (instruction following). Exact facts remain the
  retriever's job; the model provides the wording and the conversation flow.
- Training on this hardware is slow. A meaningful run is many hours spread over
  many sessions. The defaults (~4.3M params, ~4k vocabulary) are chosen so a
  single short window still visibly lowers the loss.
- The tokenizer is byte-level BPE (`bpe.py`), so it never hits an "unknown
  token" and handles any text.

### Useful flags

```powershell
python train_lm.py --minutes 0                   # no time limit: run to completion
python train_lm.py --minutes 30                  # or stop after a short window
python train_lm.py --epochs 4                     # size the LR schedule to 4 passes
python train_lm.py --continue-past-schedule       # keep going after the schedule anneals
python train_lm.py --max-steps 24000              # or set the schedule horizon directly
python train_lm.py --restart                      # ignore the checkpoint, start over
python train_lm.py --n-layer 6 --n-embd 384       # bigger model (first run only)
python train_lm.py --precision auto               # bf16/fp16 autocast (auto by default)
python train_lm.py --grad-checkpoint             # trade compute for VRAM
python train_lm.py --compile                     # torch.compile the model (PyTorch 2.x)
python train_lm.py --rmsnorm --rope --swiglu     # modern blocks (already the default)
python train_lm.py --n-head 8 --n-kv-head 2      # grouped-query attention (first run only)
python train_lm.py --preset 1b --estimate         # exact params + memory, allocates nothing
```

**Model sizes.** `--preset 4m|15m|28m|88m|308m|1b` sets the three shape knobs
for a fresh run (the modern blocks stay on). `--estimate` builds the config on
the meta device and prints the exact parameter count and memory needs without
allocating a single tensor. The 15M preset is the largest one measured as
trainable on this GPU (~250 MB for a mixed-precision Adam step, plus
activations); the larger presets are for real hardware. The context window is a
separate flag (`--block-size`, default 256): RoPE has no position-table limit, so
1024 works, but attention is quadratic - the 15M model at 1024 tokens measured
~400 tok/s on the Quadro P600 versus ~4,500 tok/s for the 4M model at 256. The
1B preset has ~2 GB of fp16 weights and needs ~16 GB for a training step, so it
cannot be loaded or trained here, and the bundled corpus is far too small for it
anyway.

With `--minutes 0` there is no time limit; the run stops on its own once the
learning-rate schedule has fully annealed (`schedule-complete`) and saves. Add
`--continue-past-schedule` only if you want it to keep training at `min_lr`.

Model size is fixed once training starts (the checkpoint remembers the
architecture), so choose the size on the first run.

**Training speed.** `--precision auto` (the default) uses bfloat16, or float16
where bfloat16 is unsupported, roughly halving step time and activation memory on
a suitable GPU; `--precision fp32` forces the old exact path. `--grad-checkpoint`
recomputes activations in the backward pass so a larger model or batch fits in
the same VRAM, and `--compile` asks PyTorch 2.x to compile the model for a
further speed-up (the first steps are slow while it traces). Weight decay is
applied to the weight matrices only, never to biases or norm parameters.

**Modern architecture (new models only).** A fresh model already uses
RMSNorm, rotary position embeddings, SwiGLU and tied input/output embeddings;
`--rmsnorm`, `--rope` and `--swiglu` remain accepted (they are now the default)
and `--n-kv-head` adds grouped-query attention. A resumed run always follows
the architecture saved in its checkpoint, so older checkpoints keep loading.

## v2: curated from-scratch model

`ckpt_v2.pt` is a strictly from-scratch upgrade of the token model — no
downloaded weights, no API keys. It keeps the modern 15.8M-parameter architecture
(RMSNorm, RoPE, SwiGLU, tied embeddings) but fixes the two things that held the
old model back: **data signal** and **training length**.

`data/train.bin` is 219M tokens, but most of it is short Wikipedia fragments and
markup; only 18.6M tokens are in the chat template. `build_v2_data.py` filters
out the junk, upweights the chat dialogues and generates ~6,300 exact Q/A pairs
by running the deterministic brain tools on fresh questions (tool distillation).
That produces `data/v2_train.bin` (~96.5M tokens), with `data/val.bin` left
untouched for comparable validation.

```powershell
py -3.11 build_v2_data.py
py -3.11 train_lm.py --out ckpt_v2.pt --train-bin data/v2_train.bin --val-bin data/val.bin --max-steps 11777 --lr 8e-4 --min-lr 8e-5 --warmup 100 --weight-decay 0.05 --batch-size 16 --grad-accum 2 --precision fp16 --eval-every 500 --eval-iters 20 --save-every 500 --minutes 90
py -3.11 eval_v2.py --ckpt ckpt_v2.pt
py -3.11 build_sft_data.py
powershell -ExecutionPolicy Bypass -File run_v2_sft.ps1
py -3.11 build_think_data.py
py -3.11 build_code_think.py
powershell -ExecutionPolicy Bypass -File run_v2_think.ps1
py -3.11 build_final_data.py
powershell -ExecutionPolicy Bypass -File run_v2_final.ps1
py -3.11 build_everyday_knowledge.py
py -3.11 test_v2.py
py -3.11 test_stream.py
```

Training is resumable: repeat the `train_lm.py` command in as many windows as
you like, or run `powershell -ExecutionPolicy Bypass -File run_v2_windows.ps1 6`
to chain 45-minute windows (logging to `train.log` for the live dashboard and
evaluating `ckpt_v2.pt.best` after each), then `run_v2_sft.ps1` for the
low-LR instruction/tool-distillation pass and `run_v2_think.ps1` for the
chain-of-thought (`<think> steps </think> answer`) pass. Thinking blocks
are shown as an expanded `┌─ thinking` panel in both the browser terminal
and the CLI. `chatbot.py`, `generate.py` and `webchat.py` prefer the highest
trained tier automatically; pass `--token-ckpt ckpt_lm.pt` to compare against v1.
See `docs/v2.md` for the full recipe and honest limits.

The last stage, `run_v2_final.ps1`, fine-tunes from `ckpt_v2_think.pt.best`
on `data/v2_final.bin` (10.9M tokens: 30,801 thinking docs, 55,341 synthetic
verified tool Q/A docs, 12,000 chat docs, 9,263 verified code docs, 2,580
everyday docs) for 2,100 steps at LR 8e-5 → 8e-6, keeping thinking, code and
practical guidance while re-teaching exact answers. `train_lm.py` now saves
checkpoints atomically (temp file + rename) so an interrupted write can never
corrupt the previous checkpoint again. `eval_v2.py` + `eval_model.py` scored
`ckpt_v2_final.pt.best` (step 1000) at val 3.1615, code **35/40**, everyday
**14/40**, thinking **100/100**, exact 38/100 on held-out tool Q/A; the step
2100 `ckpt_v2_final.pt` scored val 3.1745, code 33/40, everyday 14/40, exact
39/100. The best-validation checkpoint is auto-loaded first.

The browser terminal streams replies token by token over `POST /api/stream`
(NDJSON: `chunk` events, then one `final` event with the verified reply, source
and trace). While a reply is generating, the composer button becomes
`Stop` and `POST /api/stop` halts sampling at the next token. Streaming draws one
candidate only; consensus runs stay on `/api/chat` for attachments and
compatibility. The visible reasoning process has two parts: deterministic
answers show `route:`, `match:`, `guide:` and verbatim `step 1/2/3:` lines
in the reasoning trace (with cause-and-effect `think` notes on upgraded guides),
and generated answers surface real `<think>` steps in the thinking panel while
hiding unfinished markup. Practical everyday guides are also published as
`knowledge_everyday.json` (426 entries from the seven `everyday_life*.json`
files, auto-loaded by `knowledge_files.py`), so questions like "how to improve
sleep", "how to stop a panic attack", "how to write a resume", "how to make
pancakes", "how to tie a bow tie", "how to jump start a car", "how to study
effectively", "what to eat for dinner", "how to check tire pressure",
"say something kind to me" or "what should I cook for dinner" are answered
directly by retrieval with their reasoning notes. `brain.py`'s intent gates were also
narrowed so "how to fix a squeaky door" and "how to remember what I study" go
to retrieval instead of the grammar/memory tools, and an offline how-to with no
guide match now declines honestly rather than letting the tiny model invent
steps. `chatbot.py`'s safety gate was narrowed to actual harmful intent so
legitimate asks about credit-card debt, removing a virus, killing weeds or
cracking an egg are no longer falsely refused. `chatbot.py`,
`generate.py` and `webchat.py` auto-load the highest healthy tier
(`ckpt_v2_final.pt.best` > `ckpt_v2_final.pt` > `ckpt_v2_think.pt` >
`ckpt_v2_sft.pt` > `ckpt_v2.pt` > `ckpt_lm.pt`) and skip a corrupted checkpoint
instead of crashing.

## Notes

- The character model's vocabulary is just the set of characters found in
  `corpus.txt`; the token model uses `bpe.py` instead.
- Everything runs on CPU or CUDA; `--device cpu` forces CPU.
- To train on your own text, replace `corpus.txt` and retrain.
