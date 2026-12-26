# The chat interface

`webchat.py` serves a single-page **calm chat interface** on `127.0.0.1`.
There is no framework, no bundler and no CDN: four static files are served
as-is, and one small JSON API sits behind them. The look is quiet and
trustworthy: muted neutral cards, no terminal cosplay (no ASCII banner,
no glow, no scanlines by default), and dark/light themes.

```powershell
py -3.11 webchat.py                 # http://127.0.0.1:8765
```

The server binds the loopback address only, so nothing on your network can
reach it. The CLI equivalent is `term_ui.py` (launched automatically by
`chatbot.py` in interactive mode), which uses the same visual identity with
ANSI colours and box drawing.

## The files

| File | Contents |
|------|----------|
| `webui/index.html` | Status bar, session pane, chat scrollback, prompt composer, command palette and config modal |
| `webui/styles.css` | Calm neutral themes (dark/light), card layout, markdown/code styles, responsive pane, reduced-motion handling |
| `webui/app.js` | Chat rendering, streaming, offline markdown + syntax highlighting, slash commands, palette, attachments, settings, health/training polling |
| `webui/icon.svg` | Terminal prompt favicon |

`webchat.py` reads them from disk on every request, so editing the look means
editing a file and reloading the tab. Nothing is fetched from a CDN.

## Layout

- **Status bar** — brand mark, online LED, active model tier shown from
  `/api/health` (`ckpt_v2_final.pt.best` > `ckpt_v2_final.pt` >
  `ckpt_v2_think.pt` > `ckpt_v2_sft.pt` > `ckpt_v2.pt`), layer stack, WEB and MODE chips, session-pane toggle, `⌘K`
  palette and `⚙` settings.
- **Session pane** — `+ NEW`, named local sessions (`CHAT 01`, `CHAT 02`, …;
  old random ids are migrated on load), and a live trainer widget (step,
  percent, loss, ETA from `/api/train`). Collapsed by default on narrow
  windows so it never covers the chat.
- **Scrollback** — your prompts and replies, with a `[source]` badge,
  timestamp, copy/redo actions, an expanded thinking panel when `THINK`
  is on, and a collapsible reasoning trace listing the brain's steps.
- **Composer** — prompt input, auto-growing textarea, attachment button,
  `Send` (becomes `Stop` while a reply streams), and a keyboard hint row.
  Files can also be dragged in.

## Keyboard and slash commands

`Enter` sends · `Shift+Enter` newline · `↑/↓` input history · `Ctrl+K`
palette · `Ctrl+B` session pane · `Ctrl+L` clear · `Ctrl+,` settings · `Esc`
close overlays.

`/help` · `/new` · `/clear` · `/mode precise|balanced|creative` ·
`/web on|off` · `/theme dark|light` · `/trace on|off` · `/type on|off` ·
`/skills` · `/status` · `/train` · `/export` · `/settings`

## API used by the UI

| Route | Use |
|-------|-----|
| `GET /api/health` | status, active model, layers, mode, web, skill/plugin counts |
| `GET /api/extensions` | loaded skills and plugins |
| `GET /api/train` | training progress for the footer widget |
| `GET /api/export?session=…&format=zip` | local ZIP export of a conversation |
| `GET /progress` | full training report |
| `POST /api/chat` | JSON or multipart (with attachments) → `{reply, source, thinking}` |
| `POST /api/stream` | JSON (no attachments) → NDJSON: zero or more `{"type":"chunk","text":…}` events, then one `{"type":"final","reply","source","thinking"}` event |
| `POST /api/stop` | Cooperative stop for an in-flight session generated reply (`{session}`); sampling halts at the next token and the client shows "Stopped" |
| `POST /api/reset` | clear a session's server-side history |

Settings and the session list live in `localStorage`; server-side histories are
keyed by session id and cleared with `POST /api/reset`. Switching sessions in
the pane is local-only; `+ NEW` and deleting a session reset that session on
the server.

## Streaming and STOP

Plain text messages go through `POST /api/stream`. While the model writes,
the pending reply updates in place: `` steps stream into the thinking panel
(tolerating incomplete or malformed `` closings), while markdown renders
in the reply body; deterministic retrieval answers show a `route: / match: /
guide: / step N:` reasoning trace. The final event replaces it with the verified
reply and trace. Streaming draws a single candidate (`candidates=1`) so the first token
appears immediately; non-streaming `/api/chat` keeps consensus/selection for
attachments and API callers. Clicking `Stop` (or sending `POST /api/stop`)
aborts the client fetch, marks the session stopped server-side, halts sampling
at the next token boundary, and removes the pending reply. Brain, retrieval
and skills replies are fast and finish normally even if `Stop` is pressed.
