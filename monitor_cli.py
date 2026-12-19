"""monitor_cli.py - the live terminal dashboard for local-gpt telemetry.

Reads the same JSONL stream as `monitor_web.py` (written asynchronously by
`telemetry.MetricsLogger`) and samples GPU/CPU with pynvml/psutil. It never
imports torch and never touches GPU memory.

    python monitor_cli.py                          # follow logs/telemetry.jsonl
    python monitor_cli.py --log logs/telemetry.jsonl --interval 1.0
    python monitor_cli.py --mode train              # training events only
    python monitor_cli.py --once                   # render one frame and exit

Requires `rich` (pip install rich psutil nvidia-ml-py).
"""

import argparse
import os
import sys
import time
from collections import deque

import telemetry

SPARK = "▁▂▃▄▅▆▇█"


# ---------------------------------------------------------------------------
# tiny rendering helpers
# ---------------------------------------------------------------------------


def sparkline(values, width=24):
    """A one-line unicode sparkline of the last `width` numbers."""
    data = [float(v) for v in (values or []) if isinstance(v, (int, float))][-width:]
    if not data:
        return "–"
    low, high = min(data), max(data)
    span = high - low
    if span <= 0:
        return SPARK[0] * len(data)
    return "".join(SPARK[min(7, max(0, int((v - low) / span * 7)))] for v in data)


def fmt(value, digits=1, suffix=""):
    if not isinstance(value, (int, float)):
        return "N/A"
    if abs(value) >= 1e6:
        return f"{value / 1e6:.2f}M{suffix}"
    if abs(value) >= 1e4:
        return f"{value / 1e3:.1f}k{suffix}"
    return f"{value:,.{digits}f}{suffix}"


def pct(value):
    return "N/A" if not isinstance(value, (int, float)) else f"{value:.1f}%"


def threshold(p):
    """The green / yellow / red colour for a percentage."""
    if not isinstance(p, (int, float)):
        return "grey62"
    return "red" if p > 90 else "yellow" if p > 70 else "green"


def segmented(prompt, generated, maximum, width=36):
    """The [ Prompt | Generated | Free ] context bar as coloured blocks."""
    from rich.text import Text

    if not maximum:
        return Text("░" * width, style="grey30")
    used = prompt + generated
    p = max(0, min(width, round(width * prompt / maximum)))
    g = max(0, min(width - p, round(width * generated / maximum)))
    f = width - p - g
    pct_used = 100.0 * used / maximum
    return Text.assemble(
        ("█" * p, threshold(pct_used)),
        ("█" * g, "magenta"),
        ("░" * f, "grey30"),
        (f"  {used}/{maximum} ({pct_used:.1f}%)", threshold(pct_used)),
    )


def kv_bar(current, maximum, width=36):
    from rich.text import Text

    if not maximum or current is None:
        return Text("–", style="grey62")
    frac = max(0.0, min(1.0, current / maximum))
    filled = round(width * frac)
    return Text.assemble(
        ("█" * filled, threshold(100 * frac)),
        ("░" * (width - filled), "grey30"),
        (f"  {current:.3f}/{maximum:.3f} MB ({100 * frac:.1f}%)", "grey70"),
    )


def kv_table(pairs):
    from rich.table import Table

    table = Table.grid(padding=(0, 2), expand=True)
    table.add_column(justify="left", ratio=1)
    table.add_column(justify="right", ratio=1)
    for key, value in pairs:
        table.add_row(f"[grey62]{key}[/]", str(value))
    return table


# ---------------------------------------------------------------------------
# the dashboard
# ---------------------------------------------------------------------------


class Dashboard:
    def __init__(self, log_path, mode="all", interval=1.0, from_history=True):
        self.log_path = log_path
        self.mode = mode
        self.interval = interval
        self.aggregator = telemetry.Aggregator(
            all_time=telemetry.last_total_totals(log_path))
        self.sampler = telemetry.SystemSampler()
        self.tailer = None
        self.started = time.time()
        self.sparks = {"ctx": deque(maxlen=48), "power": deque(maxlen=48),
                       "loss": deque(maxlen=48), "tps": deque(maxlen=48),
                       "vram": deque(maxlen=48)}
        if from_history and log_path and os.path.exists(log_path):
            self.aggregator.feed_all(telemetry.read_events(log_path))
        if log_path:
            self.tailer = telemetry.Tailer(log_path, from_end=True)

    # -- data ---------------------------------------------------------------

    def _wanted(self, event):
        if self.mode == "all":
            return True
        kind = event.get("kind")
        if kind in ("system", "session", "health"):
            return True
        if self.mode == "train":
            return kind in ("train_step", "eval")
        return kind == "generation"

    def refresh(self):
        if self.tailer is not None:
            for event in self.tailer.read():
                if self._wanted(event):
                    self.aggregator.feed(event)
        sample = self.sampler.sample()
        system_event = dict(sample)
        system_event.update(kind="system", session="monitor",
                            ts=sample.get("ts") or time.time())
        self.aggregator.feed(system_event)
        s = self.aggregator.summary()
        self.sparks["ctx"].append(s["context"]["pct"])
        self.sparks["power"].append(s["power"]["watts"])
        self.sparks["loss"].append(s["loss"]["train"])
        self.sparks["tps"].append(s["throughput"]["tokens_per_sec"])
        self.sparks["vram"].append((s["system"].get("gpu") or {}).get("vram_pct"))
        return s

    # -- rendering ----------------------------------------------------------

    def render(self, s):
        from rich.console import Group
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        ctx, kv, tok = s["context"], s["kv"], s["tokens"]
        lat, thr, smp = s["latency"], s["throughput"], s["sampling"]
        loss, opt, prog = s["loss"], s["optim"], s["progress"]
        power, model = s["power"], s["model"]
        system = s["system"]
        gpu = system.get("gpu") or {}
        cpu = system.get("cpu") or {}
        ram = system.get("ram") or {}
        disk = system.get("disk") or {}

        uptime = int(time.time() - self.started)
        header = Text.assemble(
            ("local-gpt monitor", "bold"),
            (f"   {self.log_path or 'no telemetry log'}", "grey62"),
            (f"   mode {self.mode} · {uptime}s", "grey62"),
        )

        context = Group(
            Text.assemble(("Context  ", "bold"), segmented(ctx["prompt"], ctx["generated"], ctx["max"])),
            Text.assemble(("KV cache ", "bold"), kv_bar(kv["current_mb"], kv["max_mb"])),
            Text.assemble(
                (f"attention footprint {pct(ctx['attention_pct'])} · ", "grey62"),
                (f"peak {ctx['peak']} · truncations {ctx['truncations']} · ", "grey62"),
                (f"B/token {kv['bytes_per_token'] or 'N/A'} · hits {kv['hits']} misses {kv['misses']} evictions {kv['evictions']}", "grey62"),
            ),
        )

        tokens = kv_table([
            ("Tokens/s", fmt(thr["tokens_per_sec"], 1)),
            ("Batches/s · samples/s", f"{fmt(thr['batches_per_sec'], 2)} · {fmt(thr['samples_per_sec'], 1)}"),
            ("TTFT", fmt(lat["ttft_ms"], 1, " ms")),
            ("Prefill · decode", f"{fmt(lat['prefill_tps'], 0)} · {fmt(lat['decode_tps'], 0)} tok/s"),
            ("ITL mean / p50 / p95 / max",
             " / ".join(fmt(lat["inter_token"][k], 1) for k in ("mean", "p50", "p95", "max")) + " ms"),
            ("Request tokens", f"{tok['request_prompt']} + {tok['request_generated']}"),
            ("Session tokens", f"{tok['session_total']:,} (all-time {tok['all_time']:,})"),
        ])

        model_table = kv_table([
            ("Architecture", f"{model.get('n_layers', '?')}L · d{model.get('d_model', '?')} · "
                             f"{model.get('n_heads', '?')}h · kv {model.get('n_kv_heads', '?')} · "
                             f"vocab {model.get('vocab_size', '?')} · ctx {model.get('max_seq_len', '?')}"),
            ("Params", fmt(model.get("params"), 0)),
            ("Device · dtype", f"{model.get('device', '?')} · {model.get('dtype', '?')}"),
            ("Checkpoint", f"{fmt(model.get('checkpoint_mb'), 1)} MB · {model.get('checkpoint_at', 'N/A')}"),
            ("Temperature · top-k · top-p", f"{fmt(smp['temperature'], 2)} · {smp['top_k'] or 'N/A'} · {fmt(smp['top_p'], 2)}"),
            ("Rep. penalty · avg gen len", f"{fmt(smp['repetition_penalty'], 2)} · {fmt(smp['avg_generation_len'], 1)}"),
            ("Stop reasons", ", ".join(f"{k} {v}" for k, v in smp["stop_reasons"].items()) or "–"),
            ("Unique token ratio", fmt(smp["unique_ratio"], 3)),
        ])

        power_table = kv_table([
            ("GPU power", f"{fmt(power['watts'], 1)} W of {fmt(power['limit_w'], 0)} W ({pct(power['pct_of_limit'])})"),
            ("Peak · 60 s avg", f"{fmt(power['session_peak_w'], 1)} W · {fmt(power['rolling_60s_w'], 1)} W"),
            ("Energy", f"{fmt(power['energy_wh'], 3)} Wh · {fmt(power['energy_j'], 0)} J"),
            ("tok/Wh · J/1k tok", f"{fmt(power['tokens_per_wh'], 2)} · {fmt(power['joules_per_1k_tokens'], 1)}"),
            ("Temp · fan", f"{gpu.get('temp_c', 'N/A')} °C · {gpu.get('fan_pct', 'N/A')}%"),
            ("SM · mem clock", f"{gpu.get('sm_clock_mhz', 'N/A')} · {gpu.get('mem_clock_mhz', 'N/A')} MHz"),
            ("P-state · throttle", f"P{gpu.get('pstate', '?')} · {', '.join(gpu.get('throttle') or []) or 'none'}"),
        ])

        hardware = kv_table([
            ("GPU", f"{gpu.get('name', 'N/A')} · {pct(gpu.get('util_pct'))} util · {pct(gpu.get('mem_util_pct'))} mem"),
            ("VRAM", f"{fmt(gpu.get('vram_used_mb'), 0)} / {fmt(gpu.get('vram_total_mb'), 0)} MB ({pct(gpu.get('vram_pct'))})"),
            ("Torch VRAM", f"alloc {fmt(gpu.get('torch_allocated_mb'), 0)} · reserved {fmt(gpu.get('torch_reserved_mb'), 0)} · max {fmt(gpu.get('torch_max_allocated_mb'), 0)} MB"),
            ("CPU", f"{pct(cpu.get('pct'))} · {fmt(cpu.get('freq_mhz'), 0)} MHz · {cpu.get('cores_logical', '?')} threads"),
            ("Process CPU · RSS", f"{pct(cpu.get('process_cpu_pct'))} · {fmt(ram.get('process_rss_mb'), 0)} MB"),
            ("RAM", f"{fmt(ram.get('used_gb'), 1)} / {fmt(ram.get('total_gb'), 1)} GB ({pct(ram.get('pct'))}) · swap {fmt(ram.get('swap_used_mb'), 0)} MB"),
            ("Disk", f"r {fmt(disk.get('read_mb_s'), 1)} · w {fmt(disk.get('write_mb_s'), 1)} MB/s · free {fmt(disk.get('free_gb'), 1)} GB"),
        ])

        training = kv_table([
            ("Loss (train · val)", f"{fmt(loss['train'], 4)} · {fmt(loss['val'], 4)}"),
            ("PPL (train · val)", f"{fmt(loss['train_ppl'], 2)} · {fmt(loss['val_ppl'], 2)}"),
            ("Δ loss · best val", f"{fmt(loss['delta'], 4)} · {fmt(loss['best_val'], 4)} @ {loss['best_step'] or '–'}"),
            ("LR (scheduled)", f"{fmt(opt['lr'], 6)} ({fmt(opt['scheduled_lr'], 6)})"),
            ("Grad norm pre · post", f"{fmt(opt['grad_norm_pre'], 3)} · {fmt(opt['grad_norm_post'], 3)}"),
            ("Clip events · wd · batch", f"{opt['clip_events']} · {fmt(opt['weight_decay'], 3)} · {opt['effective_batch'] or '–'}"),
            ("Step · epoch", f"{prog['step']:,} / {prog['total_steps'] or '?'} ({pct(prog['pct'])}) · {prog['epoch'] or '–'}"),
            ("ETA", f"{int(prog['eta_s'] / 60)} min" if isinstance(prog["eta_s"], (int, float)) else "–"),
        ])

        health = kv_table([
            ("NaN/Inf events", s["health"]["nan_inf"]),
            ("Loss spike", "YES" if s["health"]["spike"] else "no"),
            ("Loss plateau", "YES" if s["health"]["plateau"] else "no"),
            ("Step time", fmt(lat["step_ms"], 1, " ms")),
            ("fwd · bwd · opt · data",
             f"{fmt(lat['forward_ms'], 1)} · {fmt(lat['backward_ms'], 1)} · "
             f"{fmt(lat['optimizer_ms'], 1)} · {fmt(lat['data_wait_ms'], 1)} ms"),
        ])

        spark_line = Text.assemble(
            ("ctx ", "grey62"), (sparkline(self.sparks["ctx"]), "blue"), ("   "),
            ("power ", "grey62"), (sparkline(self.sparks["power"]), "yellow"), ("   "),
            ("loss ", "grey62"), (sparkline(self.sparks["loss"]), "magenta"), ("   "),
            ("tok/s ", "grey62"), (sparkline(self.sparks["tps"]), "green"), ("   "),
            ("vram ", "grey62"), (sparkline(self.sparks["vram"]), "red"),
        )

        grid = Table.grid(expand=True)
        grid.add_column(ratio=1)
        grid.add_column(ratio=1)
        grid.add_row(Panel(tokens, title="tokens & latency", border_style="grey30"),
                     Panel(model_table, title="model", border_style="grey30"))
        grid.add_row(Panel(power_table, title="power & clocks", border_style="grey30"),
                     Panel(hardware, title="hardware", border_style="grey30"))
        grid.add_row(Panel(training, title="training", border_style="grey30"),
                     Panel(health, title="health", border_style="grey30"))
        return Group(header, Panel(context, title="context & kv-cache", border_style="grey30"),
                     grid, Panel(spark_line, title="sparklines", border_style="grey30"))


def main():
    parser = argparse.ArgumentParser(description="Live telemetry dashboard (terminal).")
    parser.add_argument("--log", default=telemetry.DEFAULT_LOG)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--mode", default="all", choices=["train", "infer", "all"])
    parser.add_argument("--once", action="store_true",
                        help="render one frame and exit (for scripts / smoke tests)")
    args = parser.parse_args()

    try:
        from rich.console import Console
        from rich.live import Live
    except ImportError:
        print("monitor_cli needs rich:  pip install rich", file=sys.stderr)
        return 2
    console = Console()

    dash = Dashboard(args.log, mode=args.mode, interval=args.interval)
    if args.once:
        summary = dash.refresh()
        console.print(dash.render(summary))
        return 0
    with Live(console=console, refresh_per_second=max(1, int(1 / max(0.1, args.interval))),
              screen=True) as live:
        try:
            while True:
                started = time.time()
                live.update(dash.render(dash.refresh()))
                time.sleep(max(0.0, args.interval - (time.time() - started)))
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
