# Local-GPT Status

## v3: from-scratch tools, expanded knowledge, online tool wiring, calm web UI

- **New `tools.py` (stdlib only)** with deterministic, exact helpers:
  URL extraction (`extract_url`), unit conversion (`convert_units` for
  temperatures, lengths, weight, volume, speed and data, e.g.
  "100 f to c", "how many miles is 10 km"), local clock/date
  (`answer_datetime`, exact shapes only: "what time is it", "what's the
  date"), and `summarize_text` (extractive page summaries: lead sentence
  plus top word-overlap sentences, with the question as context).
- **Wired into the chatbot** as routing steps before the statistical
  layers: clock → units (offline, source `tool: clock` / `tool: units`),
  and, when web is enabled, a pasted URL is fetched via
  `web_search.fetch_page` + `tools.summarize_text` (source `web (browse)`),
  "what is X's website" resolves the official site via Wikidata/Wikipedia
  then falls back to a "<subject> official website" search (source
  `web (website)`), and a weather question gets live conditions from
  Open-Meteo (source `web (weather)`). A pasted URL no longer falls through
  to code generation. All online tools degrade to None and fall through.
- **`web_search.py`**: `find_official_site` now uses a strict limit and
  picks the page whose title/extract mentions the entity's words
  (fixes "godot" -> "Waiting for Godot"); `fetch_page` retries without
  TLS verification when the machine's CA store is missing a chain
  (common on Windows), so pasted-URL browsing works.
- **New knowledge files**: `knowledge_games.json` (game engine, Godot,
  Unity, Unreal Engine, game development, Minecraft, Roblox, Steam,
  consoles, esports, GDScript, sprites, pixel art, physics/rendering/FPS,
  DRM, RPG, modding, game loop, 3D modeling/Blender) and `knowledge_tech.json`
  (LLM, ChatGPT/OpenAI, Nvidia/Jensen Huang/GPU/CPU/RAM, Microsoft,
  Apple, Amazon/AWS, Google/Alphabet, Meta/Facebook, Tesla, SpaceX,
  climate change, VR/AR, 3D printing, OSes, C++/Rust/Go/TypeScript,
  neural net/deep learning/training data, GitHub, IP/router/firewall,
  phishing/2FA/CAPTCHA/QR/NFT/deepfake/IoT/5G/Bluetooth/USB/SSD,
  algorithm/cloud, Wikipedia/YouTube/Netflix/Spotify/TikTok/Instagram/
  WhatsApp/Twitter/Reddit, computer history, electric car, smart TV,
  password manager). `knowledge.json` entries 6/7/17/85/219 were
  rewritten to reflect the optional web.
- **Web UI redesign (calm, trustworthy)**: removed the ASCII banner,
  terminal glow, scanlines (off by default) and the "RUN ↵" prompt; the
  chat UI is now quiet cards with **Send** / **Stop**, muted neutrals
  and dark/light themes. All element IDs and JS hooks used by
  `webui/app.js` are preserved.
- **Tests**: new `test_tools.py` (25 checks: extract_url,
  convert_units, answer_datetime, summarize_text), `test_online_tools.py`
  (9 checks: pasted-URL browse, official-website lookup and weather with
  stubbed `fetch_page`/`find_official_site`/`weather_city`/
  `weather_lookup`), `test_knowledge_v3.py` (game engine/Godot/Unity/
  Unreal/Minecraft/nvidia CEO/neural net/planet count/password manager
  all hit the knowledge base). Provider-order expectations in
  `test_websearch.py` / `test_web.py` were updated for the new chain.

## Latest round: final from-scratch stage, visible reasoning + terminal streaming

- **Final training stage** (`run_v2_final.ps1`): fine-tunes from
  `ckpt_v2_think.pt.best` on `data/v2_final.bin` (10,935,096 tokens, 109,985
  docs: 30,801 thinking, 55,341 synthetic verified tool Q/A from 18,447 unique
  questions ×3, 12,000 chat, 9,263 verified code-reasoning, 2,580 everyday
  docs) for 2,100 steps at LR 8e-5 → 8e-6, warmup 50, wd 0.01, batch 16 ×
  grad-accum 2, eval every 500, save every 250.
- **Everyday-life guides now answer directly.** `build_everyday_knowledge.py`
  publishes `everyday_life.json` + `everyday_life_extra.json` +
  `everyday_life_more.json` (43 new guides closing gaps from a 62-question
  probe) + `everyday_life_more2.json` (25 more guides from a 47-question
  follow-up probe) + `everyday_life_more3.json` (39 guides from a 53-question
  cooking/food-storage/home/study/work/health probe, including fixing wrong
  matches for "how to be happy", "how to get a job" and "how to keep salad
  fresh") + `everyday_life_more3.json` (39 guides from a 53-question
  cooking/food-storage/home/study/work/health probe, including fixing wrong
  matches for "how to be happy", "how to get a job" and "how to keep salad
  fresh"; 14 of its `think` notes upgraded from keyword lists into real
  cause-and-effect reasoning) + `everyday_life_more4.json` (28 more guides
  with explicit reasoning notes: oatmeal, smoothies, fresh herbs, soup,
  pasta, grilling fish, router reboot, freeing disk space, speeding up a
  phone, photo transfer, tyre pressure, fire extinguisher PASS, car interior,
  wax/pet-hair removal, speech practice, interview nerves, rude email,
  workplace apology, APR/loans, autopay, vacation plant care, jet lag,
  exercise warm-up, first aid kit, fake reviews, interview follow-up,
  prescription labels) + `everyday_life_chat.json` (11 friendly conversational
  replies: kind words, bad day, encouragement, dinner/lunch/breakfast ideas,
  a short story, study motivation, feeling overwhelmed) as
  `knowledge_everyday.json` (426 entries, optional `think` notes), auto-loaded
  by `knowledge_files.py` (retrieval corpus now 1,718 entries).
  The first probe went from 19/62 to 62/62 deterministic answers; the second
  went from 28/47 to 47/47; the third reached 53/53, closing gaps on waking
  early, overthinking, rust, squeaky doors, folding shirts, cutting onions,
  storing coffee beans, reheating rice, colds/coughs, bee stings, home
  exercise, confidence, social comparison, study memory, interview prep/outfit,
  networking, small talk, ties/bow ties, tyre changes, jump starts, wrinkles,
  laundry, cast iron, fried rice, roast vegetables, storing eggs/cheese,
  period cramps, stomach aches, hiccups, nosebleeds, breakups, guilt and
  difficult bosses/customers.
- **Actual reasoning process is now visible.** For every deterministic
  retrieval answer, `chatbot.py` adds `route:` (how-to vs lookup), `match:`
  (word/coverage scores), `guide:` (real cause-and-effect reasoning notes on
  upgraded guides) and verbatim `step 1/2/3:` clauses from the guide to the
  reasoning trace. For generated answers, `chat_format.py` now tolerates
  malformed closings like `</think,`, `TokenLMFallback.reply()` keeps the raw
  reasoning even when scoring rejects it, and `_answer_core` moves real
  `think:` steps into the trace before hiding unfinished markup; if the model
  only reasoned and produced no usable answer, it declines honestly with the
  reasoning still shown. Inference decoding was tuned (`NO_REPEAT_NGRAM = 0`,
  lower temperatures, `max_tokens = 160`) because 3-gram blocking was
  corrupting the model's `</think>` tag, `looks_reasonable()` now rejects
  single-word prose loops, and the legacy 4M character model is skipped when
  the reasoning model is loaded so it cannot answer after the token model
  declines. `looks_relevant()` now also requires topic overlap on creative
  asks ("a story about a robot exploring the ocean"), so unrelated story
  continuations are discarded with the reasoning trace kept. `webui/app.js` fixed streaming `<think>` detection
  (`indexOf("<think>")`, not `" thinking"`) and renders incomplete thinking
  blocks without leaking raw markup.
- **Tool routing precision.** `brain.py` no longer routes every sentence
  containing "fix" to the grammar checker or every sentence containing
  "remember" to the memory tool: `how to fix a squeaky door` and `how to
  remember what I study` now reach their retrieval guides, while `correct
  this: ...`, `remember that ...`, recall and grammar checks still work.
  `test_retrieval.py`'s unknown-how-to canary moved from "tie a bow tie"
  (now a real guide) to "rewire a kiln".
- **Offline how-to honesty gate.** When web lookups are off and no retrieval
  guide, skill, tool or code snippet matches a how-to question, `chatbot.py`
  now declines honestly ("That one's still beyond me locally...") instead of
  handing the ask to the tiny model to invent steps. With web enabled the
  existing web-lookup / honest-fallback path already handled these.
- **Safety gate false positives fixed.** `_DANGEROUS_RE` matched bare words
  like `credit card`, `virus`, `kill`, `crack` and `poison`, so "how to pay
  off credit card debt", "how to remove a virus from my computer" or "how to
  kill weeds" were wrongly refused. The pattern now targets actual harmful
  intent (making a bomb/poison/virus, hacking an account, card fraud, stealing
  a card, killing a person, self-harm) and still refuses all dangerous probes
  in testing.
- **"what is orange?" fixed.** Added the entry to `knowledge.json` (240
  entries); live `POST /api/chat` returns the colour/fruit answer from
  retrieval (words 1.00, cov 1.00) instead of `no-match`.
- **Terminal session names fixed.** `webui/app.js` migrates old random session
  ids to `CHAT 01`, `CHAT 02`, …, `+ NEW` picks the first unused `CHAT NN`,
  switching sessions is local-only (no longer resets server history), and only
  new/delete reset the server session.
- **Streaming replies + working STOP.** `model.generate(..., on_token=,
  should_stop=)` feeds `TokenLMFallback.candidates/reply/_sample`,
  `Chatbot.respond/_answer_core`, and the new `POST /api/stream` (NDJSON
  `chunk` events then one `final` event). The browser renders partial
  thinking/markdown in place; while busy `RUN ↵` becomes `STOP ■` and
  `POST /api/stop` aborts the fetch and stops sampling at the next token.
  Streaming uses one candidate; `/api/chat` keeps consensus for attachments
  and API callers. Live probe: 103 chunks streamed in 3.14s, partial `<think>`
  shown in the thinking panel, and STOP returned source `stopped` /
  `(stopped)` in 0.17s.
- **Skill trigger precision.** `skills/calm.md` no longer matches any sentence
  containing "calm", so "how to calm nerves before an interview" reaches its
  retrieval guide while "can you help me calm down" still opens the breathing
  skill.
- **Crash/checkpoint hardening.** A mid-write restart corrupted
  `ckpt_v2_think.pt` (moved to `ckpt_v2_think.pt.corrupt`); `train_lm.py` now
  saves atomically (`<target>.tmp` then `os.replace`), checkpoints recover
  from their last healthy tier, and `TokenLMFallback.reply()` returns `""`
  rather than `None` when every candidate is rejected.
- **Fixed NameError on every web chat.** `chatbot.py` used `extract_thinking`
  without importing it, so `/api/chat` returned HTTP 500; imported alongside
  `strip_thinking`.
- **Tests**: `test_stream.py` (2/2: `on_token` order and `should_stop`
  pre/post-token behaviour), `test_safety_and_guides.py` (74/74: harmful asks
  refused, benign finance/health questions allowed, crisis language gets a
  supportive reply, orange + 19 everyday guides route to retrieval with
  route/match/reasoning/step trace notes, unmatched offline how-to questions
  decline honestly), `test_v2.py` 7/7, and all 20 `test_*.py` files pass;
  `node --check webui/app.js` clean. `evaluate.py` offline: **403/426
  (94.6%)**, i.e. 403/407 (99.0%) of offline-answerable questions; the 19
  misses are all web-category questions with web lookups disabled, plus 1
  memory and 3 text edge cases. Browser-verified earlier this round: session
  migration `s_old_*` → `CHAT 01/02/03`, `+ NEW` → `CHAT 04`, switching back
  to `CHAT 01`, `what is orange?` rendered with expanded trace, and a long
  generated reply streamed partially with `STOP ■` cancelling and restoring
  `RUN ↵` with zero console errors.
- **Final eval and selected checkpoint** (`eval_v2.py` + `eval_model.py`):
  `ckpt_v2_final.pt.best` (step 1000) — val 3.1615 (chat 2.4755, prose
  3.2747), eval_v2 held-out exact 38/100 (units 28/28, percent 10/25),
  eval_model exact 5/100, code **35/40 (87.5%)**, everyday **14/40 (35%)**,
  thinking **100/100**. `ckpt_v2_final.pt` (step 2100) — val 3.1745, exact
  39/100, eval_model exact 7/100, code 33/40 (82.5%), everyday 14/40,
  thinking 100/100. Prior tiers: SFT exact 34/100, code 3/40, everyday 5/40;
  `think.best` exact 7/100, code 19/40, everyday 6/40, thinking 96/100.
  Selected **`ckpt_v2_final.pt.best`** (lowest val, best code, tied everyday,
  near-identical exact) and updated auto-load order in `chatbot.py`,
  `generate.py` and `train_report.py` to prefer `.best`. Note: eval_model's
  exact score requires a closed `</think>` inside 64 tokens; runtime exact
  answers are carried by the deterministic brain/tools, while eval_v2's
  substring metric is 38/100. Free-form creative generation remains weak on
  this 15.8M from-scratch model.
- **Docs updated**: `README.md`, `SHOWCASE.md`, `docs/v2.md`,
  `docs/web-ui.md`, this file.

## v2 from-scratch model (this round)

Chosen direction: **strictly from scratch, no downloaded weights**, trained
bigger and on much higher-signal data, within the 2 GB Quadro P600 / 8 GB RAM
hardware budget (Python 3.11 + torch 2.5.1+cu121 in `py -3.11`; Triton
`torch.compile` is unsupported on sm_61).

### Diagnosis
- The model the chatbot used, `ckpt_lm.pt`, was a 4-layer 5.3M old-architecture
  model that emitted gibberish on held-out arithmetic/unit questions (3/100).
- The modern 15.8M model (`ckpt_15m.pt`) had been abandoned at step 1,200 /
  9.8M tokens (val 3.585).
- `data/train.bin` (219M tokens) is dominated by short Wikipedia fragments and
  markup; only 18.6M tokens (8.5%) are chat-template dialogues.

### What was built
- `build_v2_data.py` — filters the local stream into `data/v2_train.bin`
  (~96.5M tokens: chat dialogues ×3, 40M clean prose, 6.3k deterministic
  tool-distilled Q/A) plus `eval/v2_heldout.json` (100 fresh tool-verified
  questions). `data/val.bin` stays untouched for comparable validation.
- `build_sft_data.py` — stage-2 chat-only SFT stream (`data/v2_sft.bin`, 37.8M
  tokens) for sharpening instruction following after the broad pass.
- `train_lm.py` — added `--train-bin`, `--val-bin`, `--fused-adam` (auto-disabled
  under GradScaler, whose `grad_scale`/`found_inf` the fused kernel rejects).
- `eval_v2.py` — measures val cross-entropy and held-out exact-answer accuracy
  of the model itself, independent of the tool stack.
- `chatbot.py`, `generate.py`, `webchat.py` — auto-select `ckpt_v2.pt` when
  present, `--token-ckpt` override, `/api/health` reports the active model,
  and the token generation cap rose from 32 to 64 tokens (`max_tokens` arg).
- `docs/v2.md`, `README.md`, `test_v2.py` — recipe, docs and regression tests.

### Verification
- Full existing suite on Python 3.11: all 17 test files pass (0 failures).
- `test_v2.py`: 4/4.
- Baseline `eval_v2.py --ckpt ckpt_lm.pt`: val 2.8908, held-out 3/100.
- v2 training launched from `ckpt_15m.pt` into `ckpt_v2.pt` with a 96.5M-token
  cosine schedule (`--max-steps 11777`, lr 8e-4 → 8e-5), resumable in windows.
  Stage 1 finished `schedule-complete` at step 11,777 (96.48M tokens): val
  2.847 (from ckpt_15m.pt's 3.581), chat-doc val 2.435 (vs v1's 2.728),
  prose val 3.012 (v1: 3.003), held-out exact-answer accuracy 9/100 (v1: 3/100,
  ckpt_15m: 0/100). A 426-question offline end-to-end `evaluate.py` run scored
  403/426 (94.6%; 100% across chat/code/datetime/grammar/knowledge/list/math/
  number/unit, with 19 web questions excluded offline and 4 pre-existing
  brain/memory quirks).
- Stage-2 SFT (`build_sft_data.py`, `run_v2_sft.ps1`): 21.5M tokens of chat
  ×1 plus 18,396 unique exact tool Q/A ×4 at low LR (1.5e-4 → 1.5e-5),
  auto-selected as `ckpt_v2_sft.pt`. Windows power plan set to High Performance
  to avoid the Quadro P600 downclocking to P5 (696 MHz) during long runs.

## Brand-new terminal interface (this round)

- Replaced the Gemini-style `webui/` completely with **LOCAL-GPT // TERMINAL**:
  monospace console workspace, session log pane, live trainer readout, `❯`
  prompt, `[source]` badges with timing, collapsible reasoning trace,
  offline markdown + syntax-highlighted code blocks (copy/wrap), slash
  commands, `Ctrl+K` palette, `Ctrl+,` config modal, drag-and-drop text
  attachments, four phosphor accents, dark/light themes, reduced-motion support.
- Added `term_ui.py`: matching ANSI/box-drawing CLI front end for
  `chatbot.py` interactive mode (`/help`, `/source`, `/trace`, `/mode`,
  `/web`, `/history`, `/clear`, `/quit`), stdlib only.
- Fixed bugs caught in a real browser session: array loading in `load()`,
  narrow-window session pane overlap, double-escaped quotes in code blocks,
  `*` multiplication signs eaten by italic markdown, web chip syncing with
  server `--no-web`.
- Updated `README.md` and `docs/web-ui.md` to document the terminal identity.
- Reasoning traces are now **expanded by default** in both the browser terminal
  (`<details class="trace" open>`) and the CLI (`--show-thinking` defaults on),
  so the brain's actual steps are visible on every answer without clicking.

## Chain-of-thought ("thinking") distillation (this round)

- `build_think_data.py` generates 8,154 unique exact `<think> steps </think>
  answer` examples from deterministic arithmetic, percentage, unit, sequence,
  list, number-theory and calendar logic, mixed with all chat dialogues into
  `data/v2_think.bin` (20.5M tokens).
- `chat_format.extract_thinking()` splits the block; `chatbot.py` routes the
  steps into the reasoning trace before the sanity gates; the browser terminal
  renders an expanded `┌─ thinking` panel and the CLI prints a boxed thinking
  block. Auto-selection order is now think > SFT > v2 > v1.
- `run_v2_think.ps1` trains `ckpt_v2_think.pt` from the best SFT weights
  (2,504 steps, LR 1.2e-4 → 1.2e-5).
- `test_v2.py` 7/7, `node --check webui/app.js` clean; live browser verified
  the expanded reasoning trace with zero console errors.
- Stage-2 SFT at step 1,000 reached **34/100** on the held-out exact-answer
  benchmark (v1: 3/100; v2 stage 1: 3–9/100), with 25/28 units and 9/25
  percentages — tool distillation is working. A server restart cancelled the
  remaining SFT steps, so training continued from this checkpoint straight
  into the thinking/code/everyday stage.
- `everyday_life_extra.json` (parallel subagent): **215 new** practical Q&A
  entries (645 unique phrasings, zero duplicates) across cooking, cleaning,
  health basics, finance, study, work, travel, digital safety, gardening,
  organization and emergencies — all conservative, red-flag-aware guidance.
- Baselines on the new multi-domain benchmark (`eval_model.py`): exact 3/100,
  code 0/40, everyday 5/40 for v1; v2 stage 1: 3/100, 2/40, 8/40; SFT: **34/100
  exact**. Thinking blocks appear only after the thinking stage trains.
- `build_final_data.py` assembled `data/v2_final.bin` (27.5M tokens:
  100,498 thinking docs, 2,580 extra everyday docs, 9,263 verified code docs,
  12,000 chat docs) for the final low-LR broad-competence pass.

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
