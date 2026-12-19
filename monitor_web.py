"""monitor_web.py - the standalone telemetry dashboard server.

Serves `static/dashboard.html` and a Server-Sent-Events stream of the live
summary. It is a *reader*: a background hub tails the JSONL telemetry log,
samples GPU/CPU/RAM with pynvml/psutil (no GPU memory, no torch import) and
broadcasts one JSON snapshot per tick. Every browser connection is then just a
subscriber - no per-client training state, no shared mutable model.

    python monitor_web.py                     # http://localhost:8765
    python monitor_web.py --port 8766 --log logs/telemetry.jsonl

Routes
    GET  /                   the dashboard
    GET  /static/<file>      dashboard assets
    GET  /events?interval=1  SSE stream (0.5 / 1 / 2 / 5 s), one JSON per tick
    GET  /api/status         the latest summary as JSON
    GET  /api/system         one fresh hardware sample
    GET  /api/export?format=csv|json   everything the monitor has seen
    POST /api/reset          reset the session counters (peaks, energy, tokens)
"""

import argparse
import csv
import io
import json
import os
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import telemetry

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(HERE, "static")
TICK = 0.5


# ---------------------------------------------------------------------------
# The hub: one reader thread shared by every SSE connection
# ---------------------------------------------------------------------------


class Hub:
    """Tail the log, sample the hardware and publish one snapshot per tick."""

    def __init__(self, log_path=None, pid=None, export_limit=20000):
        self.log_path = log_path
        self.tailer = telemetry.Tailer(log_path, from_end=True) if log_path else None
        all_time = telemetry.last_total_totals(log_path) if log_path else {}
        self.aggregator = telemetry.Aggregator(all_time=all_time)
        self.sampler = telemetry.SystemSampler(pid=pid)
        self.pinned_pid = bool(pid)
        self.events = deque(maxlen=export_limit)
        self.lock = threading.Lock()
        self.seq = 0
        self.latest = None
        self.started = time.time()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="monitor-hub",
                                        daemon=True)
        self.tick()

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()

    def _loop(self):
        while not self._stop.wait(TICK):
            try:
                self.tick()
            except Exception:              # a sensor hiccup must not kill the hub
                pass

    def tick(self):
        # The log may not exist yet when the dashboard starts (the chat server
        # creates it on its first reply): attach as soon as it appears, starting
        # at its end so old sessions are not replayed.
        if self.tailer is None and self.log_path and os.path.exists(self.log_path):
            self.tailer = telemetry.Tailer(self.log_path, from_end=True)
            self.aggregator.all_time.update(
                telemetry.last_total_totals(self.log_path))
        new = self.tailer.read() if self.tailer is not None else []
        # Follow the producer's pid for the process metrics unless one was
        # pinned on the command line (the session event carries it).
        if not self.pinned_pid and self.sampler.pid is None:
            for event in reversed(new):
                if event.get("kind") == "session" and event.get("pid"):
                    self.sampler.pid = int(event["pid"])
                    break
        sample = self.sampler.sample()
        system_event = dict(sample)
        system_event.update(kind="system", session="monitor", ts=sample.get("ts") or time.time())
        with self.lock:
            for event in new:
                self.aggregator.feed(event)
                self.events.append(event)
            self.aggregator.feed(system_event)
            self.events.append(system_event)
            self.seq += 1
            self.latest = {
                "type": "tick",
                "seq": self.seq,
                "ts": time.time(),
                "uptime_s": round(time.time() - self.started, 1),
                "summary": self.aggregator.summary(),
                "system": sample,
                "log": self.log_path,
            }

    def backfill(self):
        with self.lock:
            return {
                "loss": list(self.aggregator.loss_history),
                "val": list(self.aggregator.val_history),
                "events": self.aggregator.events,
            }

    def reset(self):
        with self.lock:
            self.aggregator.reset()
            self.seq += 1
            self.latest = {
                "type": "tick", "seq": self.seq, "ts": time.time(),
                "uptime_s": round(time.time() - self.started, 1),
                "summary": self.aggregator.summary(),
                "system": self.sampler.sample(), "log": self.log_path,
            }

    def export_events(self):
        with self.lock:
            return list(self.events)


def _flatten(event, prefix=""):
    """One event as a flat {column: value} row (nested dicts become a.b)."""
    row = {}
    for key, value in event.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            row.update(_flatten(value, name + "."))
        elif isinstance(value, (list, tuple)):
            row[name] = "|".join(str(v) for v in value)
        else:
            row[name] = value
    return row


def export_csv(events):
    rows = [_flatten(e) for e in events if isinstance(e, dict)]
    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

HUB = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):          # keep the console quiet
        pass

    def _send(self, code, body, content_type, extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, default=str), "application/json; charset=utf-8")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            return self._static("dashboard.html", "text/html; charset=utf-8")
        if path.startswith("/static/"):
            return self._static(os.path.basename(path), None)

        if path == "/events":
            return self._events(params)

        if path == "/api/status":
            with HUB.lock:
                latest = HUB.latest
            return self._json(latest or {})

        if path == "/api/system":
            return self._json(HUB.sampler.sample())

        if path == "/api/export":
            fmt = (params.get("format") or ["json"])[0].lower()
            events = HUB.export_events()
            stamp = time.strftime("%Y%m%d-%H%M%S")
            if fmt == "csv":
                body = export_csv(events)
                ctype, ext = "text/csv; charset=utf-8", "csv"
            else:
                body = json.dumps(events, indent=1, default=str).encode("utf-8")
                ctype, ext = "application/json; charset=utf-8", "json"
            return self._send(200, body, ctype, {
                "Content-Disposition":
                    f'attachment; filename="local-gpt-telemetry-{stamp}.{ext}"'})

        self._send(404, b"not found", "text/plain; charset=utf-8")

    def _static(self, name, content_type):
        path = os.path.join(STATIC_DIR, name)
        if not os.path.isfile(path):
            return self._send(404, b"not found", "text/plain; charset=utf-8")
        if content_type is None:
            content_type = {
                ".html": "text/html; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".js": "application/javascript; charset=utf-8",
                ".svg": "image/svg+xml; charset=utf-8",
                ".json": "application/json; charset=utf-8",
            }.get(os.path.splitext(name)[1].lower(), "application/octet-stream")
        try:
            with open(path, "rb") as handle:
                body = handle.read()
        except OSError:
            return self._send(404, b"not found", "text/plain; charset=utf-8")
        self._send(200, body, content_type)

    def _events(self, params):
        try:
            interval = float((params.get("interval") or ["1"])[0])
        except ValueError:
            interval = 1.0
        interval = max(0.2, min(15.0, interval))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def frame(payload):
            data = json.dumps(payload, default=str)
            self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
            self.wfile.flush()

        last_seq, last_sent = -1, 0.0
        try:
            with HUB.lock:
                hello = HUB.latest or {}
            frame({"type": "hello", "summary": hello.get("summary") or {},
                   "system": hello.get("system") or {},
                   "backfill": HUB.backfill(), "interval": interval})
            while True:
                with HUB.lock:
                    latest, seq = HUB.latest, HUB.seq
                now = time.time()
                if seq != last_seq and now - last_sent >= interval:
                    frame(latest)
                    last_seq, last_sent = seq, now
                elif now - last_sent >= 15:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    last_sent = now
                time.sleep(0.1)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except OSError:
            return

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(min(length, 1_000_000))
        if parsed.path == "/api/reset":
            HUB.reset()
            return self._json({"ok": True})
        self._json({"error": "not found"}, 404)


class MonitorServer(ThreadingHTTPServer):
    """Threading server that ignores clients hanging up (browser refresh)."""

    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError,
                            BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def main():
    global HUB

    parser = argparse.ArgumentParser(description="Live telemetry dashboard (web).")
    parser.add_argument("--log", default=telemetry.DEFAULT_LOG,
                        help="JSONL telemetry file written by MetricsLogger")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--pid", type=int, default=None,
                        help="model process to report CPU/RSS for "
                             "(default: discovered from the session event)")
    args = parser.parse_args()

    log_path = args.log
    if log_path and os.path.exists(log_path):
        print(f"reading telemetry from {log_path}", flush=True)
    else:
        print(f"no telemetry at {args.log} yet - showing hardware only "
              f"(the dashboard connects to it as soon as it appears)", flush=True)
    HUB = Hub(log_path=log_path, pid=args.pid).start()

    server = MonitorServer((args.host, args.port), Handler)
    print(f"local-gpt monitor: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        HUB.stop()
        server.server_close()


if __name__ == "__main__":
    main()
