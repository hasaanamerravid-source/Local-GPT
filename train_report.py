"""
train_report.py - a professional, live training-progress dashboard.

Reads the token trainer's checkpoint (`ckpt_lm.pt`) and console log (`train.log`)
and renders a clean HTML dashboard: overall progress, epoch bars, key metrics
and a loss chart (smoothed trend + raw trace + validation markers + best-val
highlight + wall-clock finish time). The page refreshes itself so it stays live.

    python train_report.py --out training_progress.html   # write a snapshot
    python webchat.py ...                                  # then open /progress
"""

import math
import os
import re
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CKPT = os.path.join(HERE, "ckpt_lm.pt")
DEFAULT_LOG = os.path.join(HERE, "train.log")
FALLBACK_RATE = 1.7


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------


def _read_text(path):
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except OSError:
        return ""
    candidates = []
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        candidates.append(raw.decode("utf-16", errors="replace"))
    if raw[:3] == b"\xef\xbb\xbf":
        candidates.append(raw.decode("utf-8-sig", errors="replace"))
    candidates.append(raw.decode("utf-8", errors="replace"))
    return max(candidates, key=lambda s: s.count("step ") - s.count("\x00"))


_CKPT_CACHE = {}
_LOG_CACHE = {}


def active_ckpt():
    """The checkpoint the assistant loads: final.best > final > think > SFT > v2."""
    for name in ("ckpt_v2_final.pt.best", "ckpt_v2_final.pt",
                 "ckpt_v2_think.pt", "ckpt_v2_sft.pt", "ckpt_v2.pt"):
        path = os.path.join(HERE, name)
        if os.path.exists(path):
            return path
    return DEFAULT_CKPT


def read_checkpoint(path=None):
    path = path or active_ckpt()
    try:
        stat = os.stat(path)
    except OSError:
        return {}
    key = (os.path.abspath(path), stat.st_mtime_ns, stat.st_size)
    if key in _CKPT_CACHE:
        return _CKPT_CACHE[key]
    try:
        import torch
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return {}
    keys = ("step", "tokens", "best_val", "total_time", "schedule_steps", "reason", "config")
    summary = {k: ckpt.get(k) for k in keys}
    _CKPT_CACHE.clear()
    _CKPT_CACHE[key] = summary
    return summary


def parse_log(path=DEFAULT_LOG):
    try:
        stat = os.stat(path)
    except OSError:
        return {"steps": [], "evals": [],
                "steps_per_epoch": None, "schedule_steps": None}
    key = (os.path.abspath(path), stat.st_mtime_ns, stat.st_size)
    if key in _LOG_CACHE:
        return _LOG_CACHE[key]
    text = _read_text(path)
    line_re = re.compile(
        r"step\s+(\d+)\s*\|\s*loss\s+([\d.]+)\s*\|\s*lr\s+([\d.eE+-]+)\s*\|"
        r"\s*([\d,]+)\s*tok/s\s*\|\s*(\d+)s"
    )
    eval_re = re.compile(
        r"\[eval\]\s+step\s+(\d+)\s*\|\s*train\s+([\d.]+)\s*\|\s*val\s+([\d.]+)"
    )
    sched_re = re.compile(
        r"schedule:\s*([\d,]+)\s*steps/epoch;\s*LR reaches min_lr at step\s*([\d,]+)"
    )
    steps, evals = [], []
    steps_per_epoch = None
    schedule_steps = None
    for match in line_re.finditer(text):
        steps.append({
            "step": int(match.group(1)),
            "loss": float(match.group(2)),
            "lr": float(match.group(3)),
            "tps": int(match.group(4).replace(",", "")),
            "t": int(match.group(5)),
        })
    for match in eval_re.finditer(text):
        evals.append({"step": int(match.group(1)), "train": float(match.group(2)),
                      "val": float(match.group(3))})
    headers = list(sched_re.finditer(text))
    if headers:
        last = headers[-1]
        steps_per_epoch = int(last.group(1).replace(",", ""))
        schedule_steps = int(last.group(2).replace(",", ""))
    result = {"steps": steps, "evals": evals,
              "steps_per_epoch": steps_per_epoch, "schedule_steps": schedule_steps}
    # The log is parsed on every dashboard refresh; cache by file identity so a
    # 10-second auto-refresh does not re-scan a multi-megabyte log each time.
    _LOG_CACHE.clear()
    _LOG_CACHE[key] = result
    return result


def _rate(steps):
    if len(steps) < 2:
        return None
    start = 0
    for i in range(1, len(steps)):
        if steps[i]["t"] < steps[i - 1]["t"]:
            start = i
    seg = steps[start:]
    if len(seg) >= 2:
        dt = seg[-1]["t"] - seg[0]["t"]
        ds = seg[-1]["step"] - seg[0]["step"]
        if dt > 0 and ds > 0:
            return ds / dt
    return None


def _fmt(n, dec=0):
    if n is None:
        return "—"
    return f"{n:,.{dec}f}" if dec else f"{n:,}"


def _human_time(seconds):
    if seconds is None or seconds <= 0 or not math.isfinite(seconds):
        return "—"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def collect(ckpt_path=None, log_path=DEFAULT_LOG):
    ck = read_checkpoint(ckpt_path)
    log = parse_log(log_path)

    schedule_steps = log["schedule_steps"] or ck.get("schedule_steps") or 0
    steps_per_epoch = log["steps_per_epoch"]
    if not steps_per_epoch and schedule_steps:
        steps_per_epoch = schedule_steps // 3 or schedule_steps

    ckpt_step = int(ck.get("step") or 0)
    step = max(ckpt_step, max([e["step"] for e in log["evals"]], default=0))
    if log["steps"]:
        step = max(step, log["steps"][-1]["step"])
    if ckpt_step:
        step = max(step, ckpt_step)

    r = _rate(log["steps"])
    rate = r if r is not None else FALLBACK_RATE
    remaining = max(0, schedule_steps - step) if schedule_steps else 0
    eta = (remaining / rate) if schedule_steps and rate > 0 else None

    epochs_total = (schedule_steps / steps_per_epoch) if steps_per_epoch else 3.0
    epoch_now = (step / steps_per_epoch) if steps_per_epoch else 0

    # The checkpoint's total_time already includes this session up to its last
    # save, and the log's `t` counts the whole session, so adding the two
    # double-counts. Estimate only the time logged since the last checkpoint.
    ckpt_time = float(ck.get("total_time") or 0.0)
    elapsed_total = ckpt_time
    if log["steps"]:
        last_t = float(log["steps"][-1]["t"])
        if not ckpt_step:
            elapsed_total = last_t
        elif log["steps"][-1]["step"] > ckpt_step:
            at_ckpt = 0.0
            for entry in log["steps"]:
                if entry["step"] <= ckpt_step:
                    at_ckpt = float(entry["t"])
                else:
                    break
            elapsed_total = ckpt_time + max(0.0, last_t - at_ckpt)

    best_val = ck.get("best_val") if ck.get("best_val") != float("inf") else None
    if best_val is None and log["evals"]:
        best_val = min(e["val"] for e in log["evals"])

    smoothed = []
    alpha = 0.2
    s_cur = None
    for d in log["steps"][-1100:]:
        s_cur = d["loss"] if s_cur is None else alpha * d["loss"] + (1 - alpha) * s_cur
        smoothed.append((d["step"], round(s_cur, 4)))

    finish_ts = int(time.time() + eta) if eta else None

    return {
        "step": step,
        "schedule_steps": schedule_steps,
        "steps_per_epoch": steps_per_epoch,
        "rate": rate,
        "rate_raw": r,
        "tokens": ck.get("tokens"),
        "best_val": best_val,
        "elapsed": elapsed_total,
        "current_loss": log["steps"][-1]["loss"] if log["steps"] else None,
        "current_lr": log["steps"][-1]["lr"] if log["steps"] else None,
        "tps": log["steps"][-1]["tps"] if log["steps"] else None,
        "evals": log["evals"],
        "losses": log["steps"],
        "smoothed": smoothed,
        "epochs": epochs_total,
        "epoch_now": epoch_now,
        "eta": eta,
        "finish_ts": finish_ts,
    }


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------


def _donut(pct):
    r = 76.0
    circ = 2 * math.pi * r
    dash = circ * max(0.0, min(1.0, pct / 100.0))
    return (
        f'<svg viewBox="0 0 200 200" class="ring" role="img" aria-label="{pct:.2f}%">'
        f'<circle cx="100" cy="100" r="{r:.0f}" class="ring-bg"/>'
        f'<circle cx="100" cy="100" r="{r:.0f}" class="ring-fg" '
        f'stroke-dasharray="{dash:.1f} {circ - dash:.1f}" '
        f'transform="rotate(-90 100 100)"/>'
        f'<text x="100" y="96" class="ring-pct">{pct:.2f}%</text>'
        f'<text x="100" y="124" class="ring-sub">complete</text>'
        f'</svg>'
    )


def _epoch_bar(step, steps_per_epoch, epochs):
    if not steps_per_epoch:
        return ""
    ep_total = steps_per_epoch * epochs
    parts = []
    for i in range(int(math.ceil(epochs))):
        start = i * steps_per_epoch
        width = min(steps_per_epoch, ep_total - start)
        frac = 1.0 if step >= start + width else ((step - start) / width if step > start else 0.0)
        label = "done" if frac >= 1.0 else (f"{frac * 100:.1f}%" if frac > 0 else "0%")
        cls = "ep done" if frac >= 1.0 else ("ep active" if frac > 0 else "ep")
        parts.append(
            f'<div class="{cls}" style="flex:{width} 1 0">'
            f'<div class="ep-fill" style="width:{frac * 100:.2f}%"></div>'
            f'<span class="ep-label">Epoch {i + 1} &middot; {label}</span></div>'
        )
    return '<div class="epochs">' + "".join(parts) + "</div>"


def _chart(summary):
    losses = summary["losses"][-700:]
    evals = summary["evals"]
    total = summary["schedule_steps"] or 1
    smooth = summary["smoothed"]
    W, H = 1000, 340
    pad_l, pad_r, pad_t, pad_b = 64, 24, 20, 42

    raw_pts = [(d["step"], d["loss"]) for d in losses]
    pts = raw_pts + [(e["step"], e["val"]) for e in evals]
    if not pts:
        return '<p class="muted">No loss points logged yet — the chart appears as training runs.</p>'

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    xmin = max(0, min(xs) - 400)
    xmax = total
    ymin, ymax = min(ys), max(ys)
    if ymax - ymin < 0.3:
        ymin -= 0.15
        ymax += 0.15
    pad = (ymax - ymin) * 0.1
    ymin -= pad
    ymax += pad

    def sx(x):
        return pad_l + (x - xmin) / max(1, xmax - xmin) * (W - pad_l - pad_r)

    def sy(y):
        return pad_t + (ymax - y) / max(1e-9, ymax - ymin) * (H - pad_t - pad_b)

    grid = []
    for g in range(6):
        y = ymin + (ymax - ymin) * g / 5
        yy = sy(y)
        grid.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" class="grid"/>')
        grid.append(f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" class="axis end">{y:.2f}</text>')
    spe = summary["steps_per_epoch"] or total
    x = 0
    while x <= xmax:
        xx = sx(x)
        grid.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" class="grid v"/>')
        grid.append(f'<text x="{xx:.1f}" y="{H - pad_b + 18}" class="axis mid">{x // 1000}k</text>')
        x += spe

    def poly(data, cls):
        if len(data) < 2:
            return ""
        return f'<polyline class="{cls}" points="' + " ".join(
            f"{sx(s):.1f},{sy(v):.1f}" for s, v in data) + '"/>'

    raw = poly(raw_pts, "loss-raw")
    sm_line = poly(smooth, "loss-sm")

    best = summary.get("best_val")
    dots = []
    for e in evals:
        cx, cy = sx(e["step"]), sy(e["val"])
        is_best = best is not None and abs(e["val"] - best) < 1e-4
        cls = "val-dot best" if is_best else "val-dot"
        dots.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{4.5 if is_best else 3.5}" class="{cls}">'
            f'<title>step {e["step"]:,} · val {e["val"]:.4f}</title></circle>')
        if is_best:
            dots.append(f'<text x="{cx + 7:.1f}" y="{cy - 7:.1f}" class="best-label">best</text>')

    cur_x = sx(summary["step"])
    cursor = (
        f'<line x1="{cur_x:.1f}" y1="{pad_t}" x2="{cur_x:.1f}" y2="{H - pad_b}" class="cursor"/>'
        f'<text x="{cur_x:.1f}" y="{pad_t + 12:.1f}" class="cursor-label">now</text>'
    )
    return (
        f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="training loss over time">'
        f'{"".join(grid)}{sm_line}{raw}{"".join(dots)}{cursor}'
        f'<text x="{pad_l}" y="{H - 8}" class="axis">training step</text>'
        f'<text x="{pad_l - 50}" y="{pad_t - 6}" class="axis">loss</text>'
        f'</svg>'
    )


def _card(label, value):
    return (f'<div class="card"><div class="k">{label}</div>'
            f'<div class="v">{value}</div></div>')


def _cards(s):
    left = max(0, (s["schedule_steps"] or 0) - s["step"])
    ep = int(s["epoch_now"]) + 1 if s["step"] < (s["schedule_steps"] or 0) else int(round(s["epochs"]))
    ep = max(1, ep)
    frac = s["epoch_now"] - int(s["epoch_now"])
    finish = time.strftime("%Y-%m-%d %H:%M", time.localtime(s["finish_ts"])) if s.get("finish_ts") else "—"
    rate = f'{s["rate"]:.2f} steps/s'
    if s.get("rate_raw"):
        rate += f' <span class="dim">(live {s["rate_raw"]:.2f})</span>'
    rows = [
        ("Current step", f'{_fmt(s["step"])} <span class="dim">/ {_fmt(s["schedule_steps"])}</span>'),
        ("Progress", f'{100.0 * s["step"] / (s["schedule_steps"] or 1):.2f}%'),
        ("Steps left", _fmt(left)),
        ("Epoch", f'{ep} of {int(round(s["epochs"]))} <span class="dim">({frac * 100:.1f}% in)</span>'),
        ("Time remaining", _human_time(s["eta"])),
        ("Est. finish", finish),
        ("Step rate", rate),
        ("Throughput", f'{_fmt(s["tps"])} tok/s' if s["tps"] else "—"),
        ("Train loss (now)", f'{s["current_loss"]:.4f}' if s["current_loss"] is not None else "—"),
        ("Best validation", f'{s["best_val"]:.4f}' if s["best_val"] is not None else "—"),
        ("Tokens seen", _fmt(s["tokens"])),
        ("Time elapsed", _human_time(s["elapsed"])),
        ("Learning rate", f'{s["current_lr"]:.2e}' if s["current_lr"] is not None else "—"),
        ("Total steps", _fmt(s["schedule_steps"])),
    ]
    return "".join(_card(k, v) for k, v in rows)


def render(ckpt_path=None, log_path=DEFAULT_LOG, refresh=10):
    ckpt_path = ckpt_path or active_ckpt()
    s = collect(ckpt_path, log_path)
    total = s["schedule_steps"] or 1
    pct = min(100.0, 100.0 * s["step"] / total)
    finished = bool(s["schedule_steps"]) and s["step"] >= s["schedule_steps"]
    status = ("Training complete" if finished else "Training in progress")
    updated = time.strftime("%Y-%m-%d %H:%M:%S")
    refresh_tag = f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ""
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{refresh_tag}
<title>local-gpt · training progress</title>
<style>
  :root {{
    --bg:#0f1115; --panel:#161a20; --panel-2:#1b2028; --text:#e6e8eb; --muted:#8b929c;
    --border:#242a33; --grid:#1f242c; --accent:#4c8dff; --accent-soft:#22304a;
    --good:#3fb950; --warn:#d29922;
    --accent-glow:color-mix(in srgb,var(--accent) 60%, transparent);
    --good-glow:color-mix(in srgb,var(--good) 65%, transparent);
    --warn-glow:color-mix(in srgb,var(--warn) 60%, transparent);
    --card-glow:0 10px 34px -20px color-mix(in srgb,var(--accent) 75%, transparent);
  }}
  @media (prefers-color-scheme: light) {{
    :root {{ --bg:#f6f7f9; --panel:#fff; --panel-2:#f2f4f7; --text:#1f2328; --muted:#656d76;
             --border:#d8dee4; --grid:#eaeef2; --accent:#0969da; --accent-soft:#ddeaff;
             --good:#1a7f37; --warn:#9a6700;
             --accent-glow:color-mix(in srgb,var(--accent) 45%, transparent);
             --good-glow:color-mix(in srgb,var(--good) 50%, transparent);
             --warn-glow:color-mix(in srgb,var(--warn) 45%, transparent);
             --card-glow:0 10px 30px -22px color-mix(in srgb,var(--accent) 60%, transparent); }}
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; color:var(--text);
          background:
            radial-gradient(1100px 420px at 50% -12%, color-mix(in srgb,var(--accent) 12%, transparent), transparent 70%),
            var(--bg);
          font:15px/1.55 -apple-system,system-ui,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }}
  .page {{ max-width:1120px; margin:0 auto; padding:32px 24px 72px; }}
  header {{ display:flex; align-items:flex-start; justify-content:space-between; gap:16px; margin-bottom:24px; }}
  h1 {{ margin:0 0 4px; font-size:20px; font-weight:650; letter-spacing:-.2px; }}
  .sub {{ color:var(--muted); font-size:13px; }}
  .live {{ display:inline-flex; align-items:center; gap:8px; padding:6px 12px; border-radius:999px;
           border:1px solid var(--border); background:var(--panel); color:var(--muted);
           font-size:12px; letter-spacing:.3px; white-space:nowrap; }}
  .dot {{ width:8px; height:8px; border-radius:50%; background:var(--accent); position:relative;
          box-shadow:0 0 9px 1px var(--accent-glow); }}
  .dot::after {{ content:""; position:absolute; inset:0; border-radius:50%; background:var(--accent);
                 animation:ping 2.4s ease-out infinite; opacity:.55; }}
  @keyframes ping {{ 0% {{ transform:scale(1); opacity:.5; }} 75%,100% {{ transform:scale(2.4); opacity:0; }} }}

  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px;
           box-shadow:var(--card-glow);
           transition:border-color .25s ease, box-shadow .25s ease, transform .25s ease; }}
  .top {{ display:grid; grid-template-columns:220px 1fr; gap:16px; margin-bottom:16px; }}
  .ringwrap {{ position:relative; padding:20px; display:flex; align-items:center; justify-content:center; }}
  .ringwrap::before {{ content:""; position:absolute; inset:0; pointer-events:none;
      background:radial-gradient(circle at 50% 50%, color-mix(in srgb,var(--accent) 16%, transparent), transparent 68%); }}
  .ring {{ width:180px; height:180px; }}
  .ring-bg {{ fill:none; stroke:var(--grid); stroke-width:13; }}
  .ring-fg {{ fill:none; stroke:var(--accent); stroke-width:13; stroke-linecap:round;
              transition:stroke-dasharray .8s ease;
              filter:drop-shadow(0 0 5px var(--accent-glow)) drop-shadow(0 0 14px color-mix(in srgb,var(--accent) 26%, transparent)); }}
  .ring-pct {{ fill:var(--text); font-size:30px; font-weight:700; text-anchor:middle;
               font-variant-numeric:tabular-nums; letter-spacing:-.5px; }}
  .ring-sub {{ fill:var(--muted); font-size:12px; text-anchor:middle; }}

  .epochwrap {{ padding:20px; display:flex; flex-direction:column; justify-content:center; gap:14px; }}
  .sec-title {{ font-size:13px; font-weight:600; color:var(--text); }}
  .sec-sub {{ font-size:12.5px; color:var(--muted); margin-top:2px; }}
  .epochs {{ display:flex; gap:10px; }}
  .ep {{ position:relative; height:54px; border-radius:9px; overflow:hidden;
         background:var(--panel-2); border:1px solid var(--border); }}
  .ep-fill {{ position:absolute; inset:0 auto 0 0; width:0%; background:var(--accent-soft);
              border-right:2px solid var(--accent); transition:width .8s ease;
              box-shadow:0 0 14px -2px var(--accent-glow); }}
  .ep.done .ep-fill {{ background:var(--accent); opacity:.9;
                       box-shadow:0 0 18px -2px var(--accent-glow); }}
  .ep-label {{ position:relative; display:flex; align-items:center; justify-content:center;
               height:100%; font-size:12.5px; color:var(--text); font-variant-numeric:tabular-nums; }}

  .metrics {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(180px,1fr));
              gap:12px; margin-bottom:16px; }}
  .metrics .card {{ padding:13px 15px; }}
  .metrics .card:hover {{ transform:translateY(-2px);
                          border-color:color-mix(in srgb,var(--accent) 42%, var(--border));
                          box-shadow:0 12px 34px -18px color-mix(in srgb,var(--accent) 80%, transparent); }}
  .card .k {{ color:var(--muted); font-size:11px; letter-spacing:.6px; text-transform:uppercase; margin-bottom:6px; }}
  .card .v {{ font-size:19px; font-weight:650; font-variant-numeric:tabular-nums; letter-spacing:-.2px; }}
  .card .dim {{ color:var(--muted); font-weight:400; font-size:12.5px; }}

  .chartwrap {{ padding:18px 20px 20px; }}
  .chart-head {{ margin-bottom:8px; }}
  .chart {{ width:100%; height:auto; display:block; }}
  .grid {{ stroke:var(--grid); stroke-width:1; }}
  .grid.v {{ stroke-dasharray:3 5; opacity:.8; }}
  .axis {{ fill:var(--muted); font-size:10.5px; }}
  .axis.end {{ text-anchor:end; }}
  .axis.mid {{ text-anchor:middle; }}
  .loss-raw {{ fill:none; stroke:var(--muted); stroke-width:1; opacity:.35; }}
  .loss-sm {{ fill:none; stroke:var(--accent); stroke-width:2.2; stroke-linejoin:round; stroke-linecap:round;
              filter:drop-shadow(0 0 5px color-mix(in srgb,var(--accent) 45%, transparent)); }}
  .val-dot {{ fill:var(--text); stroke:var(--panel); stroke-width:1.5; }}
  .val-dot.best {{ fill:var(--good); filter:drop-shadow(0 0 6px var(--good-glow)); }}
  .best-label {{ fill:var(--good); font-size:10px; font-weight:600; }}
  .cursor {{ stroke:var(--warn); stroke-width:1.4; stroke-dasharray:4 4; opacity:.95;
             filter:drop-shadow(0 0 3px var(--warn-glow)); }}
  .cursor-label {{ fill:var(--warn); font-size:10px; text-anchor:middle; font-weight:600; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:16px; color:var(--muted); font-size:12.5px; margin-top:12px; }}
  .sw {{ display:inline-block; width:20px; height:2px; border-radius:2px; background:var(--accent);
         vertical-align:middle; margin-right:7px; }}
  .sw.raw {{ background:var(--muted); opacity:.5; }}
  .sw.dot {{ width:9px; height:9px; border-radius:50%; background:var(--text); }}
  .sw.best {{ background:var(--good); }}
  .sw.cur {{ background:var(--warn); }}
  .muted {{ color:var(--muted); }}
  @media (max-width:760px) {{ .top {{ grid-template-columns:1fr; }} }}
</style></head>
<body><div class="page">
  <header>
    <div>
      <h1>local-gpt &middot; training progress</h1>
      <div class="sub">Updated {updated} &middot; auto-refresh every {refresh}s</div>
    </div>
    <div class="live"><span class="dot"></span>{status}</div>
  </header>

  <div class="top">
    <div class="card ringwrap">{_donut(pct)}</div>
    <div class="card epochwrap">
      <div>
        <div class="sec-title">Epoch progress</div>
        <div class="sec-sub">Each bar fills as its epoch completes.</div>
      </div>
      {_epoch_bar(s["step"], s["steps_per_epoch"], s["epochs"])}
    </div>
  </div>

  <div class="metrics">{_cards(s)}</div>

  <div class="card chartwrap">
    <div class="chart-head">
      <div class="sec-title">Loss trajectory</div>
      <div class="sec-sub">Smoothed trendline over a faint raw trace; validation points with the best run highlighted.</div>
    </div>
    {_chart(s)}
    <div class="legend">
      <span><span class="sw"></span>train loss (smoothed)</span>
      <span><span class="sw raw"></span>train loss (raw)</span>
      <span><span class="sw dot"></span>validation loss</span>
      <span><span class="sw dot best"></span>best validation</span>
      <span><span class="sw cur"></span>current step</span>
    </div>
  </div>
</div></body></html>"""


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Render the live training dashboard.")
    ap.add_argument("--ckpt", default=None, help="checkpoint (default: active v2 or v1)")
    ap.add_argument("--log", default=DEFAULT_LOG)
    ap.add_argument("--out", default=os.path.join(HERE, "training_progress.html"))
    ap.add_argument("--no-refresh", action="store_true")
    args = ap.parse_args()
    page = render(args.ckpt, args.log, refresh=0 if args.no_refresh else 10)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(page)
    s = collect(args.ckpt, args.log)
    pct = 100.0 * s["step"] / (s["schedule_steps"] or 1)
    print(f"wrote {args.out}")
    print(f"  step {s['step']:,} / {s['schedule_steps']:,} ({pct:.2f}%)")


if __name__ == "__main__":
    main()
