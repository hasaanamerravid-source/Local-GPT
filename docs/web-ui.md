# The web interface

`webchat.py` serves a single-page interface on `127.0.0.1`. There is no
framework, no bundler and no CDN: four static files are served as-is, and one
small JSON API sits behind them.

```powershell
python webchat.py
```

```
local-gpt web chat: http://127.0.0.1:8765
```

Open <http://127.0.0.1:8765>. The server binds the loopback address only, so
nothing on your network can reach it.

---

## The files

| File | Contents |
|------|----------|
| `webui/index.html` | The page structure: sidebar, topbar, thread, composer, attachment row, the settings view, and an inline SVG icon sprite |
| `webui/styles.css` | The whole stylesheet: light and dark themes, the accent colours, the animated backdrop, density and reduced-motion handling |
| `webui/app.js` | The whole front end: chat rendering, markdown, settings, the command palette, attachment upload, export, the training widget |
| `webui/icon.svg` | The logo and the favicon |

`webchat.py` reads them from disk on every request, so editing the look means
editing a file and reloading the tab. The static filenames never change, so
bookmarks and cached assets keep working.

Nothing is fetched from a CDN, so the interface works with the network
switched off.

---

## The page

**Sidebar.** The brand button starts a new chat, a search box filters the
conversation list, and the list itself shows every chat with its title. At
the bottom there is a **training widget** (polled from `/api/train`) and a
status dot (polled from `/api/health`).

**Topbar.** The chat title, a subtitle, a **Clear chat** button, a reasoning
toggle, a **Web** toggle, and the settings gear.

**Thread.** Your messages sit in a bubble on the right; the assistant answers
full-width with a model header (avatar, name and a colour-coded source badge)
and an action row.

**Composer.** A text area, a send button, an **Attach** button, the mode
chip and the Web chip. Enter sends, Shift+Enter adds a line.

**Welcome screen.** An empty chat shows a short introduction and nine
starter cards, each of which fills the composer and sends straight away:

| Card | Prompt it sends |
|------|-----------------|
| Do the math | What is 17 times 24? |
| Reason it out | Is a whale a fish? |
| Generate code | Write a Python function to reverse a string |
| Roll the dice | Roll 2d6 |
| Plan deep work | Pomodoro for 90 minutes |
| Cook something | How do I cook pasta? |
| Take a breath | Help me calm down |
| Convert units | Convert 5 km to miles |
| Remember something | Remember that I like tea |

Four of them exercise the extension APIs, so the skills and plugins that
loaded are visible from the first screen.

---

## Source badges

Every assistant reply carries a badge derived from the source tag the server
returns. `sourceKind()` maps the tag to a colour, `sourceLabel()` maps it to
the text:

| Source tag | Badge text | Colour |
|------------|-----------|--------|
| `codegen` | `codegen` | code |
| `codegen/help` | `codegen/help` | code |
| `brain/calculate` | `brain · calculate` | brain |
| `brain/skill` | `skill` | skill |
| `brain/plugin:dice` | `plugin · dice` | plugin |
| `retrieval (words 1.00, cov 1.00)` | `retrieval` | retrieval |
| `phrase match (0.90)` | `phrase match (0.90)` | retrieval |
| `attachment (report.txt)` | `attachment (report.txt)` | brain |
| `web (wikipedia)` | `web · wikipedia` | web |
| `generated` | `generated` | model |
| `generated (char)` | `generated (char)` | model |
| `no-match` | `no answer` | muted |
| `no-match (web)` | `no answer` | muted |
| `decomposed` | `decomposed` | brain |

Anything the front end does not recognise keeps its raw source tag as the
badge text. The About pane in Settings lists the same legend.

The About pane in Settings lists the same legend.

---

## Settings

Open Settings with the gear icon or `Ctrl/Cmd+,`. Every option is stored in
this browser's local storage under an `lg_*_v2` key, and nothing is sent
anywhere.

### General

| Control | Values | Default |
|---------|--------|---------|
| Appearance | Auto, Light, Dark | Auto (follows the system) |
| Accent colour | Auto, Terracotta, Indigo, Emerald, Violet | Auto |

The `Auto` accent is purple in light mode and orange in dark mode.

### Chat

| Control | Effect | Default |
|---------|--------|---------|
| Web lookups | Turns implicit online lookups on or off for this browser. An explicit "search the web for…" is honoured whenever the server has web access switched on | On |
| Reasoning timeline | Shows the steps behind each answer | On |
| Stream the reply | Reveals answers with a typewriter effect | On |
| Creativity | The generation mode: Precise, Balanced or Creative | Balanced |
| Send with Enter | Enter sends; Shift+Enter always makes a new line | On |
| Auto-scroll | Follow new messages as they arrive | On |

### Appearance

| Control | Values | Default |
|---------|--------|---------|
| Density | Comfortable, Compact | Comfortable |
| Wrap long code | Soft-wrap code blocks instead of scrolling | Off |
| Show timestamps | The time each message was sent | On |
| Backdrop | Off, Subtle, Medium, Vivid | Medium |
| Message size | Small, Medium, Large | Medium |
| Animations | Hover lifts, entrances and panel transitions | On |

The animation setting is also honoured under `prefers-reduced-motion`.

### Skills

Lists every skill and plugin the brain loaded at startup, with a short
description. It is fed by `GET /api/extensions`, which reads straight off the
live brain, so the page always reflects what is actually on disk.

### Data

| Control | Effect |
|---------|--------|
| Export conversations | Downloads every chat as a JSON file, built in the browser |
| Export current chat as ZIP | Downloads the current conversation, with any attached files, as a `.zip` from the server |
| Delete all conversations | Removes every chat from this browser. It cannot be undone |
| Reset settings | Restores every option to its default |

### About

The answer layers the server reports, a link to the live training dashboard,
and the source-badge legend.

---

## The command palette

`Ctrl/Cmd+K` opens the palette. It searches the conversations and runs
commands:

| Command | What it does |
|---------|--------------|
| New chat | Starts a fresh conversation |
| Open settings | Opens the settings view |
| Open skills & plugins | Opens Settings on the Skills tab |
| Cycle theme | Moves between Auto, Light and Dark |
| Show/Hide reasoning timeline | Toggles the reasoning panel |
| Enable/Disable web search | Toggles the Web switch |
| Cycle generation mode | Moves between Precise, Balanced and Creative |
| Open training progress | Opens `/progress` in a new tab |
| Export conversations | Downloads the JSON export |
| Export current chat as ZIP | Downloads the ZIP export |
| Clear this conversation | Wipes the current chat |
| Toggle sidebar | Collapses or expands the sidebar |

---

## The HTTP API

`webchat.py` uses `http.server.ThreadingHTTPServer`. All the routes below are
real; they are the ones in the module's own docstring and its `do_GET` and
`do_POST` handlers.

### Static files

| Route | Serves | Content type |
|-------|--------|--------------|
| `GET /` | `webui/index.html` | `text/html; charset=utf-8` |
| `GET /index.html` | `webui/index.html` | `text/html; charset=utf-8` |
| `GET /styles.css` | `webui/styles.css` | `text/css; charset=utf-8` |
| `GET /app.css` | `webui/styles.css` | `text/css; charset=utf-8` |
| `GET /app.js` | `webui/app.js` | `application/javascript; charset=utf-8` |
| `GET /icon.svg` | `webui/icon.svg` | `image/svg+xml` |
| `GET /favicon.svg` | `webui/icon.svg` | `image/svg+xml` |
| `GET /favicon.ico` | `webui/icon.svg` | `image/svg+xml` |

`/app.css` and the two favicon paths are aliases, so a page that expects
them still works.

### JSON endpoints

| Route | Method | Request | Response |
|-------|--------|---------|----------|
| `/api/chat` | POST | JSON or `multipart/form-data` | `{"reply", "source", "thinking"}` |
| `/api/reset` | POST | `{"session"}` | `{"ok": true}` |
| `/api/health` | GET | — | `{"ok", "layers", "web", "modes", "mode", "skills", "plugins"}` |
| `/api/extensions` | GET | — | `{"skills": [...], "plugins": [...]}` |
| `/api/train` | GET | — | `{"step", "total", "pct", "loss", "rate", "eta"}` |
| `/api/export` | GET | `?session=<id>&format=zip\|tar` | The archive, as a download |
| `/progress` | GET | — | The training dashboard, as HTML |
| `/training` | GET | — | An alias for `/progress` |

Any other `GET` returns `204 No Content`. Any other `POST` returns
`404` with `{"reply": "not found"}`.

### `POST /api/chat`

With JSON:

```json
{
  "message": "what is 12 plus 30 times 2",
  "session": "k3f9x1",
  "web": true,
  "mode": "balanced"
}
```

`session` defaults to `"default"`. `web` may be `true`, `false` or absent,
in which case the server's own setting decides. `mode` is one of `precise`,
`balanced` or `creative`.

The response is:

```json
{
  "reply": "12 + 30 * 2 = 72",
  "source": "brain/calculate",
  "thinking": ["intent: calculate", "calculator: 12 + 30 * 2 = 72"]
}
```

`thinking` is the trace: the steps that actually ran, in order.

With `multipart/form-data`, the same fields are sent as form fields and the
files ride along under the name `files[]`:

```
message    = the text
session    = the session id
web        = "1" or "0"
mode       = the generation mode
files[]    = the uploaded file (repeatable)
```

The multipart parser is hand-written and follows RFC 7578, so the deprecated
`cgi` module is not used. Malformed parts are skipped rather than raising.

### `GET /api/health`

```json
{
  "ok": true,
  "layers": "code · brain · retrieval · model · web",
  "web": true,
  "modes": ["precise", "balanced", "creative"],
  "mode": "balanced",
  "skills": 3,
  "plugins": 2
}
```

`layers` reflects the server's flags: the `model` layer is dropped with
`--no-gpt` and the `web` layer with `--no-web`. The interface polls this
every few seconds to drive the status dot, and it turns the Web switch off
when the server reports that web access is unavailable.

### `GET /api/extensions`

```json
{
  "skills": [
    {"id": "recipe", "name": "recipe", "description": "step-by-step cooking guidance (generic technique, safe offline)"}
  ],
  "plugins": [
    {"name": "dice", "description": "roll dice, e.g. 'roll 2d6' or 'roll a d20'"}
  ]
}
```

### `GET /api/export`

```
GET /api/export?session=<id>&format=zip
```

The format may be `zip` or `tar`; anything else is treated as `zip`. The
response carries a `Content-Disposition: attachment` header and the archive
bytes. A session with no history returns `404` with
`{"reply": "nothing to export"}`.

### `GET /api/train`

```json
{"step": 1200, "total": 47612, "pct": 2.52, "loss": 3.104, "rate": 2.81, "eta": "4h 51m"}
```

It is built from the training log only, deliberately without loading the
checkpoint, so it stays cheap enough to poll while a run is going. The result
is cached for four seconds.

---

## The flags

| Flag | Default | Effect |
|------|---------|--------|
| `--port` | 8765 | The port to listen on |
| `--no-gpt` | off | Brain and retrieval only; no generation |
| `--best-of` | 2 | Samples the language layer draws before keeping the best |
| `--device` | `auto` | `auto`, `cpu` or `cuda`. Use `cpu` while a training run has the GPU |
| `--web` / `--no-web` | web on | Enable or disable web lookups. `--no-web` hides the toggle in the interface and makes the server exactly the offline assistant |
| `--web-provider` | `auto` | `auto`, `duckduckgo`, `wikipedia`, `bing` or `stackexchange` |
| `--mode` | `balanced` | The default generation mode; the interface can override it per message |

---

## Sessions and conversations

There are two separate things, and they are easy to confuse.

**The conversation** lives in the browser. Every chat is an object with an
id, a title, a timestamp and a list of messages, and the whole list is kept
in `localStorage` under `lg_convos_v2`. Messages carry their role, text,
timestamp, the source tag, the trace, and the thumbs up/down rating.

**The session** is the server-side key. Each conversation has one, and the
server keeps the message history and the attached files under it. The
interface sends the session id with every request, so switching chats
switches history on the server as well.

The two are kept apart deliberately: the browser's copy is what you export,
and the server's copy is what the model needs to continue a thread.

### Resetting

`POST /api/reset` with `{"session": "..."}` calls `Chatbot.reset(session)`,
which drops the session's history and its attachments. It does **not** touch
the brain's long-term memory or the knowledge base: those are not the
conversation.

### The action row

Every assistant reply has a row of buttons:

* **Copy** copies the reply text.
* **Regenerate** drops the messages after that point and asks again with the
  same text.
* **Thumbs up** and **thumbs down** record a rating of `1` or `-1` on the
  message. Clicking the same button again clears it. The rating is stored
  with the conversation in the browser and is included in the JSON export.

---

## Attachments

Click **Attach** in the composer to pick files. The picker accepts
`.txt`, `.md`, `.py`, `.js`, `.ts`, `.json`, `.csv`, `.html`, `.css`, `.java`,
`.cpp`, `.c`, `.h`, `.go`, `.rs`, `.rb`, `.php`, `.sh`, `.xml`, `.yaml`,
`.yml`, `.ini` and `.log`. Up to five files can be queued for one message,
and the composer shows a chip per file so it is obvious the file went
through before the message is sent. The chips clear after each send.

Everything happens on the machine. The files are read by the server, kept in
memory for that session, and never uploaded anywhere.

### What the server accepts

| Limit | Value | Where |
|-------|-------|-------|
| Request body | 25 MB | `webchat._MAX_UPLOAD_BYTES` |
| Files per request | 5 | `webchat._MAX_FILES_PER_REQUEST` |
| Files per session | 8 | `Chatbot._max_attachments_per_session` |
| Bytes per file | 4 MB | `Chatbot._max_file_bytes` |
| Characters kept per file | 300,000 | `Chatbot._max_text_chars` |
| Attachment text given to the model | 2,500 characters | `Chatbot._max_att_context_chars` |
| Attachments quoted in the prompt | the last 5 | `_answer_core()` |
| Session id length | 256 characters | the `POST` handler |

Binary files are detected by extension and by the presence of a null byte,
and are rejected: there is no OCR, no PDF parser and no image model.

### How attachments are answered

When files are attached, the pipeline answers from them before falling
through to general knowledge:

1. The files are summarised on sight, so you can see at a glance that they
   were read — the type of file, and the key facts in it.
2. Your question is answered directly from the file text, using the same
   from-scratch TF-IDF retriever over overlapping 1,500-character windows.
3. If the model has to generate freely, the text of the last five attachments
   (up to 2,500 characters in total) is placed in front of the prompt as
   context, so a follow-up can refer to them.

Boot, start and crash questions about an attached Minecraft log get a yes/no
verdict with the evidence rather than a raw log dump.

---

## Export

There are two exports, and they are different.

### Export conversations (JSON)

Built entirely in the browser. The file is
`local-gpt-conversations.json`:

```json
{
  "app": "local-gpt",
  "exported": "2026-10-22T18:04:11.000Z",
  "conversations": [
    {
      "id": "k3f9x1a",
      "session": "k3f9x1a",
      "title": "what is the capital of australia",
      "ts": 1790000000000,
      "msgs": [
        {"role": "user", "text": "what is the capital of australia", "ts": 1790000000000},
        {"role": "bot", "text": "Canberra.", "source": "retrieval (words 1.00, cov 1.00)", "thinking": [], "ts": 1790000000001}
      ]
    }
  ]
}
```

Every conversation is included, with every message, its source tag, its
trace and its rating.

### Export current chat as ZIP

Built by the server, so the attached files travel with it. The request is
`GET /api/export?session=<id>&format=zip`, and the archive contains:

| Entry | What it is |
|-------|------------|
| `conversation.txt` | The whole conversation, one block per message, with a header and a footer |
| `attachment_<n>_<name>` | The text of each attached file, in the order it was shared |
| `_attachment_<n>_<name>.bin` | A placeholder for a file that could not be read as text |

The archive is assembled by `archive.py`, a hand-written ZIP writer (local
file headers, central directory, end-of-central-directory record, DEFLATE
through `zlib` only). The filename is `local-gpt-<session>.zip`, and
`format=tar` produces an uncompressed TAR instead. Nothing is uploaded
anywhere: the bytes are built on the machine and saved to your downloads.

---

## Privacy

* The server binds `127.0.0.1` only. It is not reachable from the network.
* Conversations live in the browser's local storage, and on the server in
  memory, for the lifetime of the process.
* The only outbound request the project can make is a web lookup, and only
  when the server was started without `--no-web` **and** the browser's Web
  switch is on **and** every offline layer has failed.
* An explicit "search the web for …" is a command and is honoured whenever
  the server has web access enabled, whatever the browser switch says.
* Files are read locally. Nothing is uploaded.
* The export is built locally and downloaded locally.

Pass `--no-web` to the server and the assistant is exactly the offline
assistant: the Web toggle disappears from the interface and no lookup can be
made.
