"""telemetry.py - lightweight, async-written telemetry for local-gpt.

One JSON object per line (JSONL) is the whole protocol. A `MetricsLogger`
inside the training / inference process appends events through a bounded
queue on a background thread, so logging never blocks a step and costs no GPU
memory. The two dashboards (`monitor_web.py`, `monitor_cli.py`) are separate
processes that only *read* the file.

Event schema (every event has ``ts`` and ``session``):

    session     one per process: pid, model metadata, started
    train_step  step, loss, lr, grad norms, timings, tokens, ...
    eval        step, train_loss, val_loss
    generation  prompt/generated tokens, context, KV cache, sampling controls,
                TTFT, prefill/decode speed, per-token latencies, stop reason
    health      nan_inf, plateau, spike, clip_events
    system      gpu / cpu / ram / disk / process snapshot

Every derived number (context %, KV-cache MB, attention fraction, perplexity,
percentiles, energy in Wh/J, tok/Wh, ...) is computed by the pure helpers in
this module, so the web page, the CLI and the tests can never disagree.

Optional dependencies, each degrading gracefully when missing:

    psutil           CPU / RAM / swap / disk / process metrics
    nvidia-ml-py     GPU utilisation, VRAM, clocks, power, temperature, fans
    torch            CUDA memory counters (only read if already imported - the
                     monitor processes must never initialise CUDA)
    rich             the CLI dashboard

Nothing here allocates GPU memory: pynvml and psutil query the driver and the
OS, and `_torch_memory()` deliberately refuses to import torch.
"""

from __future__ import annotations

import json
import math
import os
import queue
import secrets
import sys
import threading
import time
from collections import Counter, deque

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOG_DIR = os.path.join(HERE, "logs")
DEFAULT_LOG = os.path.join(DEFAULT_LOG_DIR, "telemetry.jsonl")


# ---------------------------------------------------------------------------
# Reading the stream (monitors are read-only; they never write to it)
# ---------------------------------------------------------------------------


def read_events(path, max_bytes=4_000_000):
    """Read the tail of a JSONL telemetry log.

    Bounded by ``max_bytes`` so a multi-gigabyte log does not blow up a
    dashboard's memory: only the newest events are returned, oldest first.
    Partial or corrupt lines are skipped, never raised.
    """
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            start = max(0, size - max_bytes)
            handle.seek(start)
            data = handle.read()
    except OSError:
        return []
    lines = data.split(b"\n")
    if start:
        lines = lines[1:]          # the first line may be cut in half
    events = []
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            event = json.loads(raw)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


class Tailer:
    """Follow a JSONL file, returning only the events appended since last call.

    Handles a missing file, a partial last line, and the file being truncated
    or replaced (offset resets instead of reading garbage).
    """

    def __init__(self, path, from_end=False):
        self.path = path
        self.offset = 0
        self._buffer = b""
        if from_end:
            try:
                self.offset = os.path.getsize(path)
            except OSError:
                self.offset = 0

    def read(self):
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return []
        if size < self.offset:            # truncated / rotated
            self.offset, self._buffer = 0, b""
        if size == self.offset:
            return []
        try:
            with open(self.path, "rb") as handle:
                handle.seek(self.offset)
                chunk = handle.read()
                self.offset = handle.tell()
        except OSError:
            return []
        lines = (self._buffer + chunk).split(b"\n")
        self._buffer = lines.pop()        # keep the unfinished tail
        events = []
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if isinstance(event, dict):
                events.append(event)
        return events


def last_total_totals(path):
    """All-time counters persisted next to the log, or {} when none exist."""
    try:
        with open(path + ".totals.json", "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


# ---------------------------------------------------------------------------
# Pure metric helpers (shared by the web page, the CLI and the tests)
# ---------------------------------------------------------------------------


def _finite(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def kv_bytes_per_token(n_layers, n_kv_heads, head_dim, dtype_bytes=2):
    """Bytes one token occupies in the KV cache: 2 (K and V) x layers x
    kv heads x head dim x bytes per element."""
    try:
        return int(2 * int(n_layers) * int(n_kv_heads) * int(head_dim) * int(dtype_bytes))
    except (TypeError, ValueError):
        return None


def kv_cache_mb(bytes_per_token, seq_len):
    """KV-cache size for ``seq_len`` tokens, in megabytes."""
    if bytes_per_token is None or not _finite(seq_len):
        return None
    return bytes_per_token * int(seq_len) / 1e6


def attention_fraction(seq_len, max_seq_len):
    """Quadratic attention footprint: (seq/max)^2, as a fraction 0..1."""
    if not _finite(seq_len) or not _finite(max_seq_len) or max_seq_len <= 0:
        return None
    ratio = max(0.0, min(1.0, float(seq_len) / float(max_seq_len)))
    return ratio * ratio


def context_breakdown(prompt_tokens, generated_tokens, max_seq_len):
    """Split the context window into prompt / generated / free tokens."""
    prompt = max(0, int(prompt_tokens or 0))
    generated = max(0, int(generated_tokens or 0))
    used = prompt + generated
    limit = max(0, int(max_seq_len or 0))
    free = max(0, limit - used) if limit else 0
    pct = (100.0 * used / limit) if limit else 0.0
    return {
        "prompt": prompt,
        "generated": generated,
        "used": used,
        "free": free,
        "max": limit,
        "pct": round(pct, 2),
        "prompt_pct": round(100.0 * prompt / limit, 2) if limit else 0.0,
        "generated_pct": round(100.0 * generated / limit, 2) if limit else 0.0,
        "attention_pct": round(100.0 * (attention_fraction(used, limit) or 0.0), 2),
    }


def perplexity(loss):
    """exp(loss), guarded against overflow / nonsense."""
    if not _finite(loss) or float(loss) > 50:
        return None
    try:
        return round(math.exp(float(loss)), 4)
    except OverflowError:
        return None


def percentile(values, p):
    """Nearest-rank percentile of a list (p in 0..100), or None if empty."""
    data = sorted(float(v) for v in values if _finite(v))
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    rank = (len(data) - 1) * max(0.0, min(100.0, float(p))) / 100.0
    low = int(math.floor(rank))
    high = min(low + 1, len(data) - 1)
    return data[low] + (data[high] - data[low]) * (rank - low)


def inter_token_stats(values):
    """mean / p50 / p95 / max of per-token latencies, in ms."""
    data = [float(v) for v in (values or []) if _finite(v)]
    if not data:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {
        "count": len(data),
        "mean": round(sum(data) / len(data), 3),
        "p50": round(percentile(data, 50), 3),
        "p95": round(percentile(data, 95), 3),
        "max": round(max(data), 3),
    }


def unique_ratio(tokens):
    """Distinct tokens / total tokens - low values catch repetition loops."""
    data = list(tokens or [])
    if not data:
        return None
    return round(len(set(data)) / len(data), 4)


def energy_wh(power_w, dt_s):
    """Watt-hours for a power draw held for dt seconds."""
    if not _finite(power_w) or not _finite(dt_s) or dt_s <= 0:
        return 0.0
    return float(power_w) * float(dt_s) / 3600.0


def tokens_per_wh(tokens, wh):
    if not _finite(tokens) or not _finite(wh) or wh <= 0:
        return None
    return round(float(tokens) / float(wh), 3)


def joules_per_k_token(tokens, joules):
    if not _finite(tokens) or not _finite(joules) or tokens <= 0:
        return None
    return round(float(joules) / (float(tokens) / 1000.0), 3)


# ---------------------------------------------------------------------------
# Hardware sampling (pynvml + psutil), every field optional
# ---------------------------------------------------------------------------

_NVML = {"state": "unset", "lib": None}


def _nvml():
    """Import and initialise NVML once. Returns the module or None."""
    if _NVML["state"] != "unset":
        return _NVML["lib"]
    _NVML["state"] = "tried"
    try:
        import pynvml

        pynvml.nvmlInit()
        _NVML["lib"] = pynvml
    except Exception:
        _NVML["lib"] = None
    return _NVML["lib"]


def _optional_psutil():
    try:
        import psutil

        return psutil
    except Exception:
        return None


def _mb(value_bytes):
    if not _finite(value_bytes):
        return None
    return round(float(value_bytes) / (1024 * 1024), 1)


def _gb(value_bytes):
    if not _finite(value_bytes):
        return None
    return round(float(value_bytes) / (1024 ** 3), 2)


def _torch_memory():
    """CUDA memory counters - only when torch is *already* imported.

    A monitor process must never import torch (that can initialise CUDA and
    take VRAM), so sys.modules is checked instead of importing it.
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return {}
    try:
        if not torch.cuda.is_available():
            return {}
        mb = 1024 * 1024
        return {
            "torch_allocated_mb": round(torch.cuda.memory_allocated() / mb, 1),
            "torch_reserved_mb": round(torch.cuda.memory_reserved() / mb, 1),
            "torch_max_allocated_mb": round(torch.cuda.max_memory_allocated() / mb, 1),
        }
    except Exception:
        return {}


def _gpu_sample():
    """One GPU snapshot. Every field is independent: an unsupported query
    (board power on a Quadro P600, for example) is None, not an exception."""
    pynvml = _nvml()
    if pynvml is None:
        return {"available": False, "reason": "no NVIDIA driver / pynvml unavailable"}

    def get(fn, default=None):
        try:
            value = fn()
            return default if value is None else value
        except Exception:
            return default

    try:
        count = pynvml.nvmlDeviceGetCount()
    except Exception:
        return {"available": False, "reason": "NVML query failed"}
    if not count:
        return {"available": False, "reason": "no GPU found"}
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)

    name = get(lambda: pynvml.nvmlDeviceGetName(handle))
    if isinstance(name, bytes):
        name = name.decode("utf-8", "replace")
    util = get(lambda: pynvml.nvmlDeviceGetUtilizationRates(handle))
    memory = get(lambda: pynvml.nvmlDeviceGetMemoryInfo(handle))
    power_mw = get(lambda: pynvml.nvmlDeviceGetPowerUsage(handle))
    limit_mw = get(lambda: pynvml.nvmlDeviceGetEnforcedPowerLimit(handle))
    power_w = round(power_mw / 1000.0, 2) if _finite(power_mw) else None
    limit_w = round(limit_mw / 1000.0, 2) if _finite(limit_mw) else None

    throttle = []
    reasons = get(lambda: pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle), 0)
    flags = {
        "gpu_idle": getattr(pynvml, "nvmlClocksThrottleReasonGpuIdle", None),
        "applications_clocks": getattr(pynvml, "nvmlClocksThrottleReasonApplicationsClocksSetting", None),
        "sw_power_cap": getattr(pynvml, "nvmlClocksThrottleReasonSwPowerCap", None),
        "hw_slowdown": getattr(pynvml, "nvmlClocksThrottleReasonHwSlowdown", None),
        "sync_boost": getattr(pynvml, "nvmlClocksThrottleReasonSyncBoost", None),
        "sw_thermal": getattr(pynvml, "nvmlClocksThrottleReasonSwThermalSlowdown", None),
        "hw_thermal": getattr(pynvml, "nvmlClocksThrottleReasonHwThermalSlowdown", None),
        "hw_power_brake": getattr(pynvml, "nvmlClocksThrottleReasonHwPowerBrakeSlowdown", None),
        "display_clock": getattr(pynvml, "nvmlClocksThrottleReasonDisplayClockSetting", None),
    }
    if _finite(reasons):
        for label, flag in flags.items():
            if flag and int(reasons) & int(flag):
                throttle.append(label)

    return {
        "available": True,
        "name": name,
        "util_pct": get(lambda: util.gpu) if util is not None else None,
        "mem_util_pct": get(lambda: util.memory) if util is not None else None,
        "vram_used_mb": _mb(getattr(memory, "used", None)) if memory is not None else None,
        "vram_free_mb": _mb(getattr(memory, "free", None)) if memory is not None else None,
        "vram_total_mb": _mb(getattr(memory, "total", None)) if memory is not None else None,
        "vram_pct": (round(100.0 * memory.used / memory.total, 1)
                     if memory is not None and getattr(memory, "total", 0) else None),
        "temp_c": get(lambda: pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)),
        "fan_pct": get(lambda: pynvml.nvmlDeviceGetFanSpeed(handle)),
        "sm_clock_mhz": get(lambda: pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)),
        "mem_clock_mhz": get(lambda: pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)),
        "pstate": get(lambda: pynvml.nvmlDeviceGetPerformanceState(handle)),
        "power_w": power_w,
        "power_limit_w": limit_w,
        "power_pct": (round(100.0 * power_w / limit_w, 1)
                      if power_w is not None and limit_w else None),
        "throttle": throttle,
        **_torch_memory(),
    }


class SystemSampler:
    """Cheap CPU / RAM / disk / GPU snapshots.

    Every value is best-effort: a missing dependency or an unsupported sensor
    yields None (the dashboards render it as N/A) and never raises. Disk
    throughput is computed from the difference between two samples.
    """

    def __init__(self, pid=None, estimate_cpu_power=False, cpu_tdp_w=65.0):
        self.psutil = _optional_psutil()
        self.pid = pid
        self.estimate_cpu_power = bool(estimate_cpu_power)
        self.cpu_tdp_w = float(cpu_tdp_w)
        self._last_disk = None
        self._last_t = None

    def process(self):
        """A psutil.Process for `pid`, or None when it is gone/unavailable."""
        if self.psutil is None or not self.pid:
            return None
        try:
            proc = self.psutil.Process(self.pid)
            return proc if proc.is_running() else None
        except Exception:
            return None

    def _cpu(self):
        if self.psutil is None:
            return {"available": False}
        ps = self.psutil
        out = {"available": True}
        try:
            out["pct"] = ps.cpu_percent(interval=None)
            out["per_core"] = ps.cpu_percent(interval=None, percpu=True)
        except Exception:
            out["pct"], out["per_core"] = None, None
        try:
            freq = ps.cpu_freq()
            out["freq_mhz"] = round(freq.current, 0) if freq else None
        except Exception:
            out["freq_mhz"] = None
        try:
            out["cores_logical"] = ps.cpu_count(logical=True)
            out["cores_physical"] = ps.cpu_count(logical=False)
        except Exception:
            pass
        proc = self.process()
        if proc is not None:
            try:
                out["process_cpu_pct"] = round(proc.cpu_percent(interval=None), 1)
            except Exception:
                out["process_cpu_pct"] = None
        if self.estimate_cpu_power and out.get("pct") is not None:
            out["cpu_power_w"] = round(self.cpu_tdp_w * out["pct"] / 100.0, 1)
            out["cpu_power_note"] = f"TDP-scaled estimate ({self.cpu_tdp_w:g} W TDP)"
        else:
            out["cpu_power_w"] = None
            out["cpu_power_note"] = "N/A (no CPU power sensor on this platform)"
        return out

    def _ram(self):
        if self.psutil is None:
            return {"available": False}
        ps = self.psutil
        out = {"available": True}
        try:
            mem = ps.virtual_memory()
            out.update(used_gb=_gb(mem.used), total_gb=_gb(mem.total),
                       pct=mem.percent, available_gb=_gb(mem.available))
        except Exception:
            out.update(used_gb=None, total_gb=None, pct=None)
        try:
            swap = ps.swap_memory()
            out["swap_used_mb"] = _mb(swap.used)
        except Exception:
            out["swap_used_mb"] = None
        proc = self.process()
        if proc is not None:
            try:
                out["process_rss_mb"] = _mb(proc.memory_info().rss)
            except Exception:
                out["process_rss_mb"] = None
        return out

    def _disk(self):
        if self.psutil is None:
            return {"available": False}
        ps = self.psutil
        out = {"available": True}
        now = time.time()
        try:
            counters = ps.disk_io_counters()
        except Exception:
            counters = None
        if counters is not None and self._last_disk is not None and self._last_t:
            dt = max(1e-6, now - self._last_t)
            out["read_mb_s"] = round((counters.read_bytes - self._last_disk.read_bytes) / dt / 1e6, 3)
            out["write_mb_s"] = round((counters.write_bytes - self._last_disk.write_bytes) / dt / 1e6, 3)
        else:
            out["read_mb_s"] = None
            out["write_mb_s"] = None
        self._last_disk, self._last_t = counters, now
        try:
            usage = ps.disk_usage(HERE)
            out["free_gb"] = _gb(usage.free)
            out["used_gb"] = _gb(usage.used)
        except Exception:
            out["free_gb"] = None
        return out

    def sample(self):
        """One system snapshot: gpu / cpu / ram / disk, each independent."""
        out = {"ts": time.time()}
        for name, fn in (("gpu", _gpu_sample), ("cpu", self._cpu),
                         ("ram", self._ram), ("disk", self._disk)):
            try:
                out[name] = fn()
            except Exception as exc:            # never let one sensor stop the rest
                out[name] = {"available": False, "reason": str(exc)}
        return out


# ---------------------------------------------------------------------------
# The producer: an async, non-blocking JSONL writer
# ---------------------------------------------------------------------------

_STOP = object()


class MetricsLogger:
    """Async JSONL writer for training / inference telemetry.

    `log()` never blocks: events go into a bounded queue consumed by a daemon
    thread. If the consumer falls behind (a slow disk), events are dropped and
    counted instead of slowing the training step down. `sample_system=True`
    also appends a `system` event every `system_interval` seconds, read from
    pynvml/psutil (still no GPU memory).

    All-time counters (tokens, steps, energy) are persisted next to the log in
    ``<log>.totals.json`` so they survive restarts.
    """

    def __init__(self, path=DEFAULT_LOG, session=None, sample_system=False,
                 system_interval=5.0, pid=None, max_queue=20000,
                 estimate_cpu_power=False, model=None):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        # Keep the stream bounded on a long-lived server: rotate one generation
        # once the file is large. Readers handle the truncation on their own.
        try:
            if os.path.exists(path) and os.path.getsize(path) > 64 * 1024 * 1024:
                os.replace(path, path + ".1")
        except OSError:
            pass
        self.session = session or (time.strftime("%Y%m%d-%H%M%S")
                                   + "-" + secrets.token_hex(3))
        self._queue = queue.Queue(maxsize=max(1, int(max_queue)))
        self._stop = threading.Event()
        self._closed = False
        self.dropped = 0
        self.written = 0
        self._totals_path = path + ".totals.json"
        self._totals_lock = threading.Lock()
        self.totals = self._load_totals()

        self._sampler = None
        self._system_thread = None
        self._system_interval = max(0.2, float(system_interval))
        if sample_system:
            self._sampler = SystemSampler(pid=pid or os.getpid(),
                                          estimate_cpu_power=estimate_cpu_power)

        self._writer = threading.Thread(target=self._write_loop,
                                        name="telemetry-writer", daemon=True)
        self._writer.start()
        if self._sampler is not None:
            self._system_thread = threading.Thread(target=self._system_loop,
                                                   name="telemetry-system", daemon=True)
            self._system_thread.start()
        self.log("session", session=self.session, pid=os.getpid(),
                 python=sys.version.split()[0], started=time.time(),
                 model=dict(model or {}))

    # -- writing -----------------------------------------------------------

    def log(self, kind, **fields):
        """Queue one event. Returns it; never blocks and never raises."""
        event = dict(fields)
        event.update(ts=time.time(), session=self.session, kind=str(kind))
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            self.dropped += 1
        return event

    def _write_loop(self):
        with open(self.path, "a", encoding="utf-8") as handle:
            while True:
                try:
                    item = self._queue.get(timeout=0.2)
                except queue.Empty:
                    handle.flush()
                    if self._stop.is_set():
                        return
                    continue
                batch = [item]
                while len(batch) < 256:
                    try:
                        batch.append(self._queue.get_nowait())
                    except queue.Empty:
                        break
                for entry in batch:
                    if entry is _STOP:
                        handle.flush()
                        return
                    try:
                        handle.write(json.dumps(entry, ensure_ascii=False,
                                                default=str) + "\n")
                        self.written += 1
                    except Exception:
                        self.dropped += 1
                handle.flush()

    def _system_loop(self):
        while not self._stop.wait(self._system_interval):
            try:
                self.log_system()
            except Exception:
                pass

    def flush(self, timeout=5.0):
        """Wait until the queued events have been written (or the timeout)."""
        deadline = time.time() + timeout
        while self._queue.qsize() and time.time() < deadline:
            time.sleep(0.01)
        time.sleep(0.01)

    def close(self):
        """Drain the queue, stop the threads and persist the totals."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        try:
            self._queue.put_nowait(_STOP)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(_STOP)
            except queue.Full:
                pass
        self._writer.join(timeout=5)
        if self._system_thread is not None:
            self._system_thread.join(timeout=2)
        self.save_totals()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # -- all-time counters ---------------------------------------------------

    def _load_totals(self):
        try:
            with open(self._totals_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def save_totals(self):
        with self._totals_lock:
            payload = dict(self.totals)
        tmp = self._totals_path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=1)
            os.replace(tmp, self._totals_path)
        except OSError:
            pass

    def update_totals(self, **deltas):
        """Add to the persisted all-time counters (tokens, steps, ...)."""
        with self._totals_lock:
            for key, value in deltas.items():
                if _finite(value):
                    self.totals[key] = round(
                        float(self.totals.get(key, 0.0)) + float(value), 3)
        return dict(self.totals)

    # -- typed helpers -------------------------------------------------------

    def log_train(self, step, loss, **fields):
        return self.log("train_step", step=step, loss=loss, **fields)

    def log_eval(self, step, train_loss, val_loss, **fields):
        return self.log("eval", step=step, train_loss=train_loss,
                        val_loss=val_loss, **fields)

    def log_generation(self, **fields):
        return self.log("generation", **fields)

    def log_health(self, **fields):
        return self.log("health", **fields)

    def log_system(self, sample=None):
        if sample is None:
            if self._sampler is None:
                return None
            sample = self._sampler.sample()
        return self.log("system", **sample)


# ---------------------------------------------------------------------------
# The consumer: one rolling summary both dashboards render
# ---------------------------------------------------------------------------


class Aggregator:
    """Consume telemetry events and keep the live summary the dashboards show.

    It is incremental (each event updates counters, peaks and bounded
    deques), so a long-running monitor stays cheap. `reset()` clears the
    session counters - peaks, energy, token counts - without touching the
    all-time totals loaded from disk.
    """

    HISTORY = 500

    def __init__(self, all_time=None):
        self.all_time = dict(all_time or {})
        self.reset()

    def reset(self):
        """Clear the session counters (peaks, energy, token counts)."""
        self.model = {}
        self.pid = None
        self.mode = None
        # context window
        self.ctx_prompt = self.ctx_generated = self.ctx_max = 0
        self.ctx_used = 0
        self.ctx_peak = 0
        self.ctx_history = deque(maxlen=20)
        self.truncations = 0
        self.attention_pct = 0.0
        # KV cache
        self.kv_enabled = None
        self.kv_current_mb = self.kv_max_mb = None
        self.kv_bytes_per_token = None
        self.kv_hits = self.kv_misses = self.kv_evictions = 0
        # tokens
        self.tok_prompt = self.tok_generated = 0
        self.req_prompt = self.req_generated = 0
        # throughput / latency
        self.tps = self.train_tps = None
        self.batches_per_sec = self.samples_per_sec = None
        self.step_ms = self.forward_ms = self.backward_ms = None
        self.optimizer_ms = self.data_wait_ms = None
        self.ttft_ms = self.prefill_tps = self.decode_tps = None
        self.inter_tokens = deque(maxlen=self.HISTORY)
        # sampling diagnostics
        self.temperature = self.top_k = self.top_p = None
        self.repetition_penalty = None
        self.gen_lengths = deque(maxlen=50)
        self.stop_reasons = Counter()
        self.unique_ratios = deque(maxlen=50)
        # loss / optimisation
        self.loss_train = self.loss_val = self.loss_prev = None
        self.best_val = self.best_step = None
        self.loss_history = deque(maxlen=self.HISTORY)
        self.val_history = deque(maxlen=self.HISTORY)
        self.lr = self.scheduled_lr = None
        self.grad_norm_pre = self.grad_norm_post = None
        self.clip_events = 0
        self.weight_decay = None
        self.effective_batch = None
        self.step = self.total_steps = 0
        self.epoch = None
        self.eta_s = None
        # health
        self.nan_inf = 0
        self.spike = False
        # power / energy
        self.power_w = self.power_limit_w = None
        self.power_peak = 0.0
        self.power_history = deque(maxlen=600)
        self.energy_wh = self.energy_j = 0.0
        self._last_power_ts = None
        # system
        self.system = {}
        self.events = 0
        self.last_ts = None

    def feed(self, event):
        """Apply one event. Unknown kinds are ignored."""
        if not isinstance(event, dict):
            return
        self.events += 1
        self.last_ts = event.get("ts")
        kind = event.get("kind")
        if kind == "session":
            self.model.update(event.get("model") or {})
            self.pid = event.get("pid")
        elif kind == "train_step":
            self._feed_train(event)
        elif kind == "eval":
            self._feed_eval(event)
        elif kind == "generation":
            self._feed_generation(event)
        elif kind == "health":
            self._feed_health(event)
        elif kind == "system":
            self._feed_system(event)

    def feed_all(self, events):
        for event in events or []:
            self.feed(event)
        return self

    # -- per-kind updates --------------------------------------------------

    def _feed_train(self, event):
        self.mode = "train"
        loss = event.get("loss")
        if _finite(loss):
            self.loss_prev = self.loss_train
            self.loss_train = float(loss)
            self.loss_history.append(self.loss_train)
            if (self.loss_prev is not None
                    and self.loss_train > self.loss_prev * 1.5 + 0.2):
                self.spike = True
        else:
            self.nan_inf += 1
        for key in ("lr", "scheduled_lr", "grad_norm_pre", "grad_norm_post",
                    "weight_decay", "effective_batch", "epoch", "eta_s",
                    "batches_per_sec", "samples_per_sec", "step_ms",
                    "forward_ms", "backward_ms", "optimizer_ms", "data_wait_ms"):
            value = event.get(key)
            if value is not None:
                setattr(self, key, value)
        if event.get("clipped") or event.get("clip_events"):
            self.clip_events += int(event.get("clip_events") or 1)
        if event.get("nan_inf"):
            self.nan_inf += int(event["nan_inf"])
        self.step = int(event.get("step") or self.step)
        self.total_steps = int(event.get("total_steps") or self.total_steps)
        self.train_tps = event.get("tokens_per_sec", self.train_tps)
        if self.train_tps:
            self.tps = self.train_tps

    def _feed_eval(self, event):
        self.mode = self.mode or "train"
        if _finite(event.get("train_loss")):
            self.loss_train = float(event["train_loss"])
            self.loss_history.append(self.loss_train)
        if _finite(event.get("val_loss")):
            self.loss_val = float(event["val_loss"])
            self.val_history.append(self.loss_val)
            if self.best_val is None or self.loss_val < self.best_val:
                self.best_val = self.loss_val
                self.best_step = int(event.get("step") or self.step)
        self.step = int(event.get("step") or self.step)

    def _feed_generation(self, event):
        self.mode = "infer"
        prompt = int(event.get("prompt_tokens") or 0)
        generated = int(event.get("generated_tokens") or 0)
        self.req_prompt, self.req_generated = prompt, generated
        self.ctx_max = int(event.get("max_seq_len") or self.ctx_max or 0)
        breakdown = context_breakdown(prompt, generated, self.ctx_max)
        self.ctx_prompt = breakdown["prompt"]
        self.ctx_generated = breakdown["generated"]
        self.ctx_used = breakdown["used"]
        self.attention_pct = breakdown["attention_pct"]
        self.ctx_peak = max(self.ctx_peak, self.ctx_used)
        if self.ctx_used:
            self.ctx_history.append(self.ctx_used)

        truncated = event.get("truncated_tokens") or event.get("context_truncated")
        if truncated:
            self.truncations += int(truncated) if isinstance(truncated, int) else 1

        # KV cache: the producer may report the size, otherwise it is derived
        # from the architecture metadata and the current context.
        if event.get("kv_enabled") is not None:
            self.kv_enabled = bool(event["kv_enabled"])
        elif self.kv_enabled is None:
            self.kv_enabled = True
        bpt = event.get("kv_bytes_per_token")
        if bpt is None:
            model = self.model
            head_dim = model.get("head_dim")
            if head_dim is None and model.get("d_model") and model.get("n_heads"):
                head_dim = int(model["d_model"]) // int(model["n_heads"])
            bpt = kv_bytes_per_token(
                model.get("n_layers"),
                model.get("n_kv_heads") or model.get("n_heads"),
                head_dim, model.get("dtype_bytes", 2))
        if bpt:
            self.kv_bytes_per_token = bpt
        current = event.get("kv_cache_mb")
        if current is None and self.kv_enabled:
            current = kv_cache_mb(self.kv_bytes_per_token,
                                  event.get("kv_seq_len", self.ctx_used))
        if current is not None:
            self.kv_current_mb = current
        if self.kv_enabled and self.kv_bytes_per_token and self.ctx_max:
            self.kv_max_mb = kv_cache_mb(self.kv_bytes_per_token, self.ctx_max)
        self.kv_hits += int(event.get("kv_hits") or 0)
        self.kv_misses += int(event.get("kv_misses") or 0)
        self.kv_evictions += int(event.get("kv_evictions") or 0)

        self.tok_prompt += prompt
        self.tok_generated += generated
        self.all_time["prompt_tokens"] = self.all_time.get("prompt_tokens", 0) + prompt
        self.all_time["generated_tokens"] = self.all_time.get("generated_tokens", 0) + generated

        for key in ("ttft_ms", "prefill_tps", "decode_tps", "step_ms"):
            value = event.get(key)
            if value is not None:
                setattr(self, key, value)
        if self.decode_tps:
            self.tps = self.decode_tps
        for value in event.get("inter_token_ms") or []:
            self.inter_tokens.append(value)
        for key in ("temperature", "top_k", "top_p", "repetition_penalty"):
            if event.get(key) is not None:
                setattr(self, key, event[key])
        self.gen_lengths.append(generated)
        reason = event.get("stop_reason")
        if reason:
            self.stop_reasons[str(reason)] += 1
        ratio = event.get("unique_ratio")
        if ratio is None and event.get("tokens"):
            ratio = unique_ratio(event["tokens"])
        if ratio is not None:
            self.unique_ratios.append(float(ratio))

    def _feed_health(self, event):
        if event.get("nan_inf"):
            self.nan_inf += int(event["nan_inf"])
        if event.get("clip_events"):
            self.clip_events += int(event["clip_events"])
        if event.get("spike"):
            self.spike = True
        if event.get("plateau") is not None:
            self.plateau = bool(event["plateau"])

    def _feed_system(self, event):
        # This monitor samples the hardware itself, but only the model process
        # can see torch's allocator counters: keep the last known ones instead
        # of letting the local sample overwrite them with None.
        merged = dict(event)
        for key in ("torch_allocated_mb", "torch_reserved_mb", "torch_max_allocated_mb"):
            if merged.get(key) is None and (self.system or {}).get(key) is not None:
                merged[key] = self.system[key]
        self.system = merged
        gpu = event.get("gpu") or {}
        self.power_limit_w = gpu.get("power_limit_w") or self.power_limit_w
        power = gpu.get("power_w")
        ts = event.get("ts") or time.time()
        if _finite(power):
            power = float(power)
            self.power_w = power
            self.power_peak = max(self.power_peak, power)
            self.power_history.append((ts, power))
            if self._last_power_ts is not None:
                dt = ts - self._last_power_ts
                if 0 < dt <= 120:            # ignore gaps (paused dashboard)
                    self.energy_wh += energy_wh(power, dt)
                    self.energy_j += power * dt
            self._last_power_ts = ts
        else:
            self.power_w = None

    # -- derived views -----------------------------------------------------

    def rolling_power(self, window=60.0):
        if not self.power_history:
            return None
        now = self.power_history[-1][0]
        values = [p for t, p in self.power_history if now - t <= window]
        return round(sum(values) / len(values), 2) if values else None

    def plateau(self):
        """Loss has barely moved over the recent window (and it is non-trivial)."""
        recent = list(self.loss_history)[-12:]
        if len(recent) < 12:
            return False
        return (max(recent) - min(recent)) < 0.005 and recent[-1] > 0.05

    def alerts(self):
        """Active alert strip entries, most severe first."""
        out = []
        gpu = self.system.get("gpu") or {}
        if _finite(gpu.get("vram_pct")) and gpu["vram_pct"] > 90:
            out.append({"level": "crit", "text": f"VRAM {gpu['vram_pct']:.0f}% used"})
        if self.ctx_max and self.ctx_used / self.ctx_max > 0.9:
            out.append({"level": "crit",
                        "text": f"Context {100.0 * self.ctx_used / self.ctx_max:.0f}% full"})
        if _finite(gpu.get("temp_c")) and gpu["temp_c"] > 80:
            out.append({"level": "crit", "text": f"GPU {gpu['temp_c']} °C"})
        if self.nan_inf:
            out.append({"level": "crit", "text": f"NaN/Inf loss x{self.nan_inf}"})
        if self.spike:
            out.append({"level": "warn", "text": "Loss spike detected"})
        if self.plateau():
            out.append({"level": "warn", "text": "Loss plateau"})
        if self.kv_evictions:
            out.append({"level": "warn", "text": f"KV-cache evictions x{self.kv_evictions}"})
        return out

    def summary(self):
        """Everything a dashboard needs, as one JSON-able dict."""
        ctx_pct = (100.0 * self.ctx_used / self.ctx_max) if self.ctx_max else 0.0
        kv_pct = (100.0 * self.kv_current_mb / self.kv_max_mb
                  if self.kv_current_mb is not None and self.kv_max_mb else None)
        loss_delta = (self.loss_train - self.loss_prev
                      if self.loss_train is not None and self.loss_prev is not None
                      else None)
        total_tokens = self.tok_prompt + self.tok_generated
        all_time_tokens = (self.all_time.get("prompt_tokens", 0)
                           + self.all_time.get("generated_tokens", 0)
                           + self.all_time.get("tokens", 0))
        return {
            "ts": self.last_ts,
            "mode": self.mode,
            "events": self.events,
            "context": {
                "prompt": self.ctx_prompt,
                "generated": self.ctx_generated,
                "used": self.ctx_used,
                "free": max(0, self.ctx_max - self.ctx_used) if self.ctx_max else 0,
                "max": self.ctx_max,
                "pct": round(ctx_pct, 2),
                "peak": self.ctx_peak,
                "recent_peaks": list(self.ctx_history)[-5:],
                "truncations": self.truncations,
                "attention_pct": self.attention_pct,
            },
            "kv": {
                "enabled": self.kv_enabled,
                "current_mb": (round(self.kv_current_mb, 3)
                               if self.kv_current_mb is not None else None),
                "max_mb": round(self.kv_max_mb, 3) if self.kv_max_mb is not None else None,
                "pct": round(kv_pct, 2) if kv_pct is not None else None,
                "bytes_per_token": self.kv_bytes_per_token,
                "hits": self.kv_hits,
                "misses": self.kv_misses,
                "evictions": self.kv_evictions,
            },
            "tokens": {
                "request_prompt": self.req_prompt,
                "request_generated": self.req_generated,
                "request_total": self.req_prompt + self.req_generated,
                "session_prompt": self.tok_prompt,
                "session_generated": self.tok_generated,
                "session_total": total_tokens,
                "all_time": int(all_time_tokens),
            },
            "throughput": {
                "tokens_per_sec": self.tps,
                "train_tokens_per_sec": self.train_tps,
                "batches_per_sec": self.batches_per_sec,
                "samples_per_sec": self.samples_per_sec,
            },
            "latency": {
                "step_ms": self.step_ms,
                "forward_ms": self.forward_ms,
                "backward_ms": self.backward_ms,
                "optimizer_ms": self.optimizer_ms,
                "data_wait_ms": self.data_wait_ms,
                "ttft_ms": self.ttft_ms,
                "prefill_tps": self.prefill_tps,
                "decode_tps": self.decode_tps,
                "inter_token": inter_token_stats(self.inter_tokens),
            },
            "sampling": {
                "temperature": self.temperature,
                "top_k": self.top_k,
                "top_p": self.top_p,
                "repetition_penalty": self.repetition_penalty,
                "avg_generation_len": (round(sum(self.gen_lengths) / len(self.gen_lengths), 1)
                                       if self.gen_lengths else None),
                "stop_reasons": dict(self.stop_reasons),
                "unique_ratio": (round(sum(self.unique_ratios) / len(self.unique_ratios), 4)
                                 if self.unique_ratios else None),
            },
            "loss": {
                "train": self.loss_train,
                "val": self.loss_val,
                "train_ppl": perplexity(self.loss_train),
                "val_ppl": perplexity(self.loss_val),
                "delta": round(loss_delta, 4) if loss_delta is not None else None,
                "best_val": self.best_val,
                "best_step": self.best_step,
            },
            "optim": {
                "lr": self.lr,
                "scheduled_lr": self.scheduled_lr,
                "grad_norm_pre": self.grad_norm_pre,
                "grad_norm_post": self.grad_norm_post,
                "clip_events": self.clip_events,
                "weight_decay": self.weight_decay,
                "effective_batch": self.effective_batch,
            },
            "progress": {
                "step": self.step,
                "total_steps": self.total_steps,
                "steps_done": self.step,
                "steps_left": (max(0, self.total_steps - self.step)
                               if self.total_steps else None),
                "pct": (round(100.0 * self.step / self.total_steps, 2)
                        if self.total_steps else None),
                "epoch": self.epoch,
                "eta_s": self.eta_s,
            },
            "health": {
                "nan_inf": self.nan_inf,
                "spike": self.spike,
                "plateau": self.plateau(),
            },
            "model": dict(self.model),
            "system": self.system,
            "power": {
                "watts": self.power_w,
                "limit_w": self.power_limit_w,
                "pct_of_limit": (round(100.0 * self.power_w / self.power_limit_w, 1)
                                 if self.power_w is not None and self.power_limit_w else None),
                "session_peak_w": round(self.power_peak, 2) if self.power_peak else None,
                "rolling_60s_w": self.rolling_power(60.0),
                "energy_wh": round(self.energy_wh, 4),
                "energy_j": round(self.energy_j, 1),
                "tokens_per_wh": tokens_per_wh(total_tokens, self.energy_wh),
                "joules_per_1k_tokens": joules_per_k_token(total_tokens, self.energy_j),
            },
            "alerts": self.alerts(),
        }



