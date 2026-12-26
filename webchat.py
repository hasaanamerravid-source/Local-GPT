"""
webchat.py - a local web page for talking to the chatbot.

Runs a small standard-library HTTP server on localhost. It wraps the existing
`Chatbot` (code library + brain + retrieval + small GPT) and serves the custom UI
in `webui/` plus a few small JSON endpoints. No new dependencies, nothing leaves
the box.

Routes
    GET  /                the app            (webui/index.html)
    GET  /styles.css      UI stylesheet      (webui/styles.css)
    GET  /app.js          UI controller      (webui/app.js)
    GET  /icon.svg        logo / favicon     (webui/icon.svg)
    GET  /progress        live training dashboard (train_report.render)
    GET  /api/train       small JSON of training progress
    GET  /api/health      small JSON of server status (incl. whether web is on)
    GET  /api/extensions  the skills and plugins the brain loaded
    POST /api/chat        {"message","session","web","mode"} -> {"reply","source","thinking"}
    POST /api/reset       {"session"} -> {"ok":true}

Usage
    python webchat.py --port 8765 --device cpu --best-of 2
    python webchat.py --no-web        # disable web lookups and stay fully offline

Web lookups are on by default. The server exposes a "Web" toggle in the UI; pass
--no-web to hide/disable it and be exactly the offline assistant.
"""

import argparse
import hashlib
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from chatbot import Chatbot

HERE = os.path.dirname(os.path.abspath(__file__))
WEBUI = os.path.join(HERE, "webui")

# path -> (file in webui/, content type)
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml; charset=utf-8"),
    "/favicon.svg": ("icon.svg", "image/svg+xml; charset=utf-8"),
    "/favicon.ico": ("icon.svg", "image/svg+xml; charset=utf-8"),
}

BOT = None
LOCK = threading.Lock()
LAYERS = "code · brain · retrieval · model"
WEB_ENABLED = False
# Sessions whose client pressed STOP while a reply was being generated.
_CANCELLED_SESSIONS = {}

# tiny cache so the sidebar widget does not parse the log on every keypress
_TRAIN_CACHE = {"t": 0.0, "data": None}


def _train_summary():
    """Compact training progress for the sidebar, from the log only.

    Deliberately avoids loading the checkpoint (no torch import), so this stays
    cheap enough to poll every few seconds while training runs.
    """
    now = time.time()
    if _TRAIN_CACHE["data"] is not None and now - _TRAIN_CACHE["t"] < 4.0:
        return _TRAIN_CACHE["data"]
    data = {"total": 0}
    try:
        import train_report

        log = train_report.parse_log()
        steps = log["steps"]
        total = log["schedule_steps"] or 0
        step = steps[-1]["step"] if steps else 0
        rate = train_report._rate(steps)
        eta = (total - step) / rate if (rate and total and total > step) else None
        data = {
            "step": step,
            "total": total,
            "pct": (100.0 * step / total) if total else 0.0,
            "loss": steps[-1]["loss"] if steps else None,
            "rate": round(rate, 3) if rate else None,
            "eta": train_report._human_time(eta) if eta else "",
        }
    except Exception:
        data = {"total": 0}
    _TRAIN_CACHE.update(t=now, data=data)
    return data


def _extensions():
    """The skills and plugins the brain loaded, for the UI's list view.

    Reads straight off the live brain so the page always reflects what is
    actually loaded on disk. Defensive throughout: a brain without the skills
    or plugins engines (or one still mid-init) simply reports nothing.
    """
    skills, plugins = [], []
    brain = getattr(BOT, "brain", None)
    if brain is not None:
        try:
            skills = [{"id": s.get("id", ""), "name": s.get("name", ""),
                       "description": s.get("description", "")}
                      for s in getattr(getattr(brain, "skills", None), "skills", [])]
        except Exception:
            skills = []
        try:
            plugins = [{"name": p.get("name", ""), "description": p.get("description", "")}
                       for p in getattr(getattr(brain, "plugins", None), "plugins", {}).values()]
        except Exception:
            plugins = []
    return {"skills": skills, "plugins": plugins}


_MAX_UPLOAD_BYTES = 25 * 1024 * 1024   # 25 MB cap on a single request body
_MAX_FILES_PER_REQUEST = 5              # never more than this many uploads


def _truthy_field(value):
    """Parse a form/JSON field into True, False or None (unknown).

    Multipart fields are always strings, so ``bool(value)`` is wrong:
    ``bool("0")`` and ``bool("false")`` are both True.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    return None


def _parse_multipart(body, content_type):
    """Parse multipart/form-data (RFC 7578) without the deprecated cgi module.

    Returns ``(fields, files)`` where ``fields`` maps form field names to
    strings and ``files`` is a list of ``{"name", "filename", "data"}`` dicts.
    Defensive: malformed parts are skipped rather than raising.
    """
    fields = {}
    files = []
    match = re.search(r"boundary\s*=\s*([^\s;]+)", content_type or "")
    if not match:
        return fields, files
    boundary = match.group(1).strip('"')
    delim = b"--" + boundary.encode("latin-1")
    # The body starts and ends with the delimiter, so the first and last
    # split pieces are empty / the trailing "--".
    for segment in body.split(delim)[1:-1]:
        segment = segment.strip(b"\r\n")
        if not segment:
            continue
        head, sep, part_body = segment.partition(b"\r\n\r\n")
        if not sep:
            continue
        headers = {}
        for line in head.decode("latin-1").split("\r\n"):
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        disposition = headers.get("content-disposition", "")
        name_m = re.search(r'name="([^"]*)"', disposition)
        file_m = re.search(r'filename="([^"]*)"', disposition)
        name = name_m.group(1) if name_m else ""
        filename = file_m.group(1) if file_m else None
        part_body = part_body[:-2] if part_body.endswith(b"\r\n") else part_body
        # Exactly one CRLF belongs to the multipart framing. Stripping *all*
        # trailing newlines would silently edit the uploaded file's content.
        if filename is None:
            fields[name] = part_body.decode("utf-8", "replace")
        else:
            files.append({
                "name": name,
                "filename": os.path.basename(filename) or "uploaded file",
                "data": part_body,
            })
    return fields, files


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):        # keep the console quiet
        pass

    def _send(self, code, body, content_type, cache="no-store"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj), "application/json; charset=utf-8")

    # ------------------------------------------------------------- GET ----
    def do_GET(self):
        path = self.path.split("?", 1)[0]

        if path in STATIC:
            name, ctype = STATIC[path]
            try:
                with open(os.path.join(WEBUI, name), "rb") as handle:
                    body = handle.read()
            except OSError:
                self._send(404, "not found", "text/plain; charset=utf-8")
                return
            self._send(200, body, ctype)
            return

        if path in ("/progress", "/training"):
            try:
                import train_report

                page = train_report.render()
            except Exception as exc:  # never break the chat server for a report
                page = f"<pre>training report unavailable: {exc}</pre>"
            self._send(200, page, "text/html; charset=utf-8")
            return

        if path == "/api/train":
            self._json(_train_summary())
            return

        if path == "/api/health":
            ext = _extensions()
            self._json({"ok": True, "layers": LAYERS,
                        "model": (os.path.basename(BOT.token_ckpt_path)
                                  if BOT and BOT.token_ckpt_path else None),
                        "web": (BOT.allow_web if BOT else WEB_ENABLED),
                        "modes": list(Chatbot.MODES.keys()),
                        "mode": BOT.mode if BOT else "balanced",
                        "skills": len(ext["skills"]), "plugins": len(ext["plugins"])})
            return

        if path == "/api/extensions":
            self._json(_extensions())
            return

        if path == "/api/export":
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)
            session = (params.get("session") or ["default"])[0]
            format_ = (params.get("format") or ["zip"])[0]
            if format_ not in ("zip", "tar"):
                format_ = "zip"
            try:
                with LOCK:              # histories are mutated under this lock
                    result = BOT.export_session(session=session, format=format_)
            except Exception as exc:
                self._json({"reply": "export failed: %s" % exc}, 500)
                return
            if result is None:
                self._json({"reply": "nothing to export"}, 404)
                return
            filename, mime, blob = result
            # The name is built from a client-supplied session id; strip
            # anything that could break out of the header value.
            filename = re.sub(r"[^A-Za-z0-9._-]+", "-", filename)[:120] or "export"
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(blob)))
            self.send_header("Content-Disposition",
                             'attachment; filename="%s"' % filename)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(blob)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            return

        self._send(404, b"not found", "text/plain; charset=utf-8")

    # ------------------------------------------------------------ POST ----
    def do_POST(self):
        if self.path not in ("/api/chat", "/api/stream", "/api/reset", "/api/stop"):
            self._json({"reply": "not found"}, 404)
            return
        # Never trust the client: a garbage or huge Content-Length must not
        # crash the handler (ValueError) or park the thread reading an
        # attacker-sized body (slowloris on ThreadingHTTPServer).
        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
        except (TypeError, ValueError):
            length = 0
        length = max(0, min(length, _MAX_UPLOAD_BYTES))
        try:
            body = self.rfile.read(length) or b""
            content_type = self.headers.get("Content-Type", "")
            attachments = None
            if "multipart/form-data" in content_type:
                fields, files = _parse_multipart(body, content_type)
                message = str(fields.get("message") or "").strip()
                raw_session = fields.get("session")
                session = str(raw_session).strip() if raw_session is not None else "default"
                web = _truthy_field(fields.get("web"))
                mode = fields.get("mode")
                mode = str(mode)[:16] if isinstance(mode, str) else None
                # Limit how many files ride along with a single message.
                attachments = [
                    {"name": f["filename"], "data": f["data"]}
                    for f in files[:_MAX_FILES_PER_REQUEST]
                ]
            else:
                payload = json.loads(body or b"{}")
                message = str(payload.get("message") or "").strip()
                raw_session = payload.get("session")
                session = str(raw_session).strip() if raw_session is not None else "default"
                web = _truthy_field(payload.get("web"))
                mode = payload.get("mode")
                mode = str(mode)[:16] if isinstance(mode, str) else None
            if not session:
                session = "default"
            elif len(session) > 256:
                # Bound the key without truncating it: two long ids sharing a
                # prefix must not collide, so the whole id is folded into a hash.
                session = "h:" + hashlib.sha1(session.encode("utf-8")).hexdigest()
        except Exception:
            self._json({"reply": "bad request"}, 400)
            return

        if self.path == "/api/reset":
            try:
                with LOCK:
                    BOT.reset(session)
            except Exception as exc:
                self._json({"reply": "server error: %s" % exc,
                            "source": "error", "thinking": []}, 500)
                return
            self._json({"ok": True})
            return

        if self.path == "/api/stop":
            # Cooperative stop: mark the session so the in-flight /api/chat
            # handler returns "(stopped)" instead of the full reply. The brain
            # and retrieval layers always finish (they are fast and exact);
            # only long generations are cut short for the client.
            try:
                payload = json.loads(body or b"{}")
                session = str(payload.get("session") or "default")[:256]
            except Exception:
                session = "default"
            _CANCELLED_SESSIONS[session] = True
            self._json({"ok": True})
            return

        if not message:
            if not attachments:
                self._json({"reply": "", "source": "", "thinking": []})
                return
            # Files alone are a valid request: the attachment reader summarises
            # them when there is no question text.
            message = "read the attached files"

        if self.path == "/api/stream":
            # Server-sent NDJSON over a normal POST: "chunk" events carry the
            # growing reply while the model writes, then one "final" event has
            # the verified reply, source and reasoning trace. STOP works via
            # /api/stop; should_stop() halts sampling at the next token.
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            def emit(obj):
                try:
                    self.wfile.write((json.dumps(obj) + "\n").encode("utf-8"))
                    self.wfile.flush()
                except Exception:
                    _CANCELLED_SESSIONS[session] = True

            last_sent = [None]

            def on_text(text):
                text = str(text or "")
                if text and text != last_sent[0]:
                    last_sent[0] = text
                    emit({"type": "chunk", "text": text})

            def should_stop():
                return bool(_CANCELLED_SESSIONS.get(session))

            _CANCELLED_SESSIONS.pop(session, None)
            try:
                with LOCK:
                    reply, source = BOT.respond(
                        message, session=session, web=web, mode=mode,
                        attachments=attachments, on_text=on_text,
                        should_stop=should_stop)
                    thinking = list(BOT.last_trace)
            except Exception as exc:
                emit({"type": "final", "reply": "server error: %s" % exc,
                      "source": "error", "thinking": []})
                return
            stopped = _CANCELLED_SESSIONS.pop(session, None)
            emit({"type": "final",
                  "reply": "(stopped)" if stopped else reply,
                  "source": source, "thinking": thinking})
            return

        try:
            _CANCELLED_SESSIONS.pop(session, None)
            with LOCK:                     # the model is not thread-safe
                reply, source = BOT.respond(
                    message, session=session, web=web, mode=mode,
                    attachments=attachments)
                thinking = list(BOT.last_trace)
        except Exception as exc:
            self._json({"reply": "server error: %s" % exc,
                        "source": "error", "thinking": []}, 500)
            return
        if _CANCELLED_SESSIONS.pop(session, None):
            # The client aborted; the answer is still recorded server-side so
            # the thread of the conversation stays coherent, but the client
            # asked to stop and gets a short confirmation instead.
            self._json({"reply": "(stopped)", "source": source,
                        "thinking": thinking})
            return
        self._json({"reply": reply, "source": source, "thinking": thinking})


def main():
    global BOT, LAYERS, WEB_ENABLED

    parser = argparse.ArgumentParser(description="Local web chat for the chatbot.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-gpt", action="store_true", help="brain + retrieval only")
    parser.add_argument("--best-of", type=int, default=2,
                        help="language-layer samples drawn before keeping the best")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="run the models on cpu to avoid competing with a training run")
    parser.add_argument("--web", action=argparse.BooleanOptionalAction, default=True,
                        help="enable web lookups (on by default; use --no-web for offline only)")
    parser.add_argument("--web-provider", default="auto",
                        choices=["auto", "duckduckgo", "wikipedia", "bing", "stackexchange"],
                        help="which online provider to prefer")
    parser.add_argument("--mode", default="balanced",
                        choices=["precise", "balanced", "creative"],
                        help="default generation preset (the UI can override it)")
    parser.add_argument("--token-ckpt", default=None,
                        help="token-level GPT checkpoint (default: v2 if trained, else ckpt_lm.pt)")
    args = parser.parse_args()

    layers = ["code", "brain", "retrieval"]
    if not args.no_gpt:
        layers.append("model")
    if args.web:
        layers.append("web")
    LAYERS = " · ".join(layers)
    WEB_ENABLED = bool(args.web)

    BOT = Chatbot(
        knowledge_path=os.path.join(HERE, "knowledge.json"),
        ckpt_path=os.path.join(HERE, "chat_ckpt.pt"),
        token_ckpt=args.token_ckpt,
        use_gpt=not args.no_gpt,
        use_brain=True,
        device=args.device,
        best_of=args.best_of,
        allow_web=args.web,
        web_provider=args.web_provider,
        telemetry_path=os.path.join(HERE, "logs", "telemetry.jsonl"),
    )
    BOT.set_mode(args.mode)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"local-gpt web chat: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        BOT.close()
        server.server_close()


if __name__ == "__main__":
    main()
