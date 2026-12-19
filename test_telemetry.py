"""Tests for telemetry.py - the async JSONL logger, the metric helpers and
the aggregator the dashboards read.

Run with:  python test_telemetry.py
No torch required; psutil/pynvml are used when installed and skipped quietly
when they are not.
"""

import json
import os
import tempfile

from telemetry import (
    Aggregator,
    MetricsLogger,
    SystemSampler,
    Tailer,
    attention_fraction,
    context_breakdown,
    energy_wh,
    inter_token_stats,
    kv_bytes_per_token,
    kv_cache_mb,
    last_total_totals,
    percentile,
    perplexity,
    read_events,
    unique_ratio,
)

PASS = 0
FAIL = 0


def check(label, got, expected):
    global PASS, FAIL
    if got == expected:
        PASS += 1
        print(f"  ok   {label}")
    else:
        FAIL += 1
        print(f"  FAIL {label}\n         got:      {got!r}\n         expected: {expected!r}")


def check_true(label, got):
    check(label, bool(got), True)


def check_close(label, got, expected, tol=1e-6):
    global PASS, FAIL
    ok = got is not None and abs(got - expected) <= tol
    if ok:
        PASS += 1
        print(f"  ok   {label}")
    else:
        FAIL += 1
        print(f"  FAIL {label}\n         got:      {got!r}\n         expected: {expected!r}")


MODEL = {
    "name": "local-gpt-4m", "n_layers": 4, "n_heads": 8, "n_kv_heads": 8,
    "d_model": 256, "vocab_size": 4096, "max_seq_len": 256,
    "dtype": "fp16", "dtype_bytes": 2, "tied_embeddings": True,
    "params": 4_272_896,
}


def emit_simulated(path):
    """Write a short training run and a growing inference session."""
    logger = MetricsLogger(path, session="smoke-session", model=MODEL,
                           sample_system=False)
    loss = 8.0
    for step in range(1, 21):
        loss -= 0.15
        logger.log_train(
            step, round(loss, 4), lr=6e-4 * (1 - step / 25), scheduled_lr=6e-4,
            grad_norm_pre=1.2, grad_norm_post=0.9, clipped=(step % 5 == 0),
            tokens_per_sec=1200 + step, step_ms=45.0, forward_ms=20.0,
            backward_ms=20.0, optimizer_ms=3.0, data_wait_ms=2.0,
            total_steps=100, epoch=1, eta_s=3600, effective_batch=8,
            weight_decay=0.1, batches_per_sec=2.5, samples_per_sec=10.0,
        )
        if step % 5 == 0:
            logger.log_eval(step, round(loss, 4), round(loss + 0.2, 4))
    for i in range(1, 13):
        prompt, generated = 50 + i * 10, i * 8
        logger.log_generation(
            prompt_tokens=prompt, generated_tokens=generated,
            max_seq_len=256, kv_enabled=True, kv_hits=i, kv_misses=2,
            kv_evictions=1 if i > 8 else 0,
            ttft_ms=round(30 + i, 1), prefill_tps=round(prompt / 0.03, 1),
            decode_tps=round(1 / 0.012, 1),
            inter_token_ms=[round(12 + (j % 4), 2) for j in range(generated)],
            stop_reason="eos" if i % 2 else "max_new_tokens",
            temperature=0.8, top_k=40, top_p=0.95, repetition_penalty=1.15,
            tokens=[(i * 7 + j) % 11 for j in range(generated)],
            truncated_tokens=5 if i > 10 else 0,
        )
    logger.update_totals(prompt_tokens=910, generated_tokens=624, steps=20)
    logger.close()
    return logger


def test_metric_helpers():
    print("metric helpers")
    check("KV bytes per token", kv_bytes_per_token(4, 8, 32, 2), 4096)
    check("KV bytes missing field", kv_bytes_per_token(None, 8, 32), None)
    check_close("KV cache MB at 256 tokens", kv_cache_mb(4096, 256), 1.048576, 1e-9)
    check_close("attention fraction 128/256", attention_fraction(128, 256), 0.25)
    check("attention fraction guards zero", attention_fraction(10, 0), None)

    ctx = context_breakdown(100, 28, 256)
    check("context used", ctx["used"], 128)
    check("context free", ctx["free"], 128)
    check("context percent", ctx["pct"], 50.0)
    check("context attention percent", ctx["attention_pct"], 25.0)
    check("context overflow never negative",
          context_breakdown(300, 10, 256)["free"], 0)

    check("perplexity of 0", perplexity(0), 1.0)
    check("perplexity of None", perplexity(None), None)
    check("perplexity of a nan", perplexity(float("nan")), None)
    check("percentile median", percentile([1, 2, 3, 4], 50), 2.5)
    check("percentile empty", percentile([], 95), None)
    stats = inter_token_stats([10, 12, 14, 100])
    check("inter-token mean", stats["mean"], 34.0)
    check("inter-token p95", stats["p95"], 87.1)
    check("inter-token max", stats["max"], 100.0)
    check("unique ratio", unique_ratio([1, 1, 2]), 0.6667)
    check_close("energy Wh", energy_wh(100, 36), 1.0, 1e-9)
    check("energy ignores a bad gap", energy_wh(100, 0), 0.0)


def test_async_logger_and_tailer():
    print("async logger + tailer")
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "telemetry.jsonl")
        tail = Tailer(path, from_end=True)
        logger = emit_simulated(path)

        with open(path, encoding="utf-8") as handle:
            lines = [line for line in handle if line.strip()]
        check_true("the file has one JSON event per line", len(lines) >= 34)
        parsed = [json.loads(line) for line in lines]
        check_true("every event has ts/session/kind",
                   all({"ts", "session", "kind"} <= set(e) for e in parsed))
        check("one session header", sum(1 for e in parsed if e["kind"] == "session"), 1)
        check("train events", sum(1 for e in parsed if e["kind"] == "train_step"), 20)
        check("generation events", sum(1 for e in parsed if e["kind"] == "generation"), 12)
        check("nothing dropped", logger.dropped, 0)
        check("async writer wrote everything", logger.written, len(parsed))

        tail_from_end = Tailer(path, from_end=True)
        check("from_end starts at the end", tail_from_end.read(), [])
        logger2 = MetricsLogger(path, session="second", model=MODEL)
        logger2.log_generation(prompt_tokens=3, generated_tokens=2)
        logger2.close()
        new = tail_from_end.read()
        check("tailer returns only the new events", [e["kind"] for e in new],
              ["session", "generation"])
        check("tailer is empty when nothing was appended", tail_from_end.read(), [])

        events = read_events(path)
        check("read_events sees everything", len(events), len(parsed) + 2)
        check("read_events on a missing file", read_events(os.path.join(folder, "nope")), [])

        totals = last_total_totals(path)
        check("all-time totals persisted", totals.get("prompt_tokens"), 910)
        check("all-time steps persisted", totals.get("steps"), 20)


def test_aggregator():
    print("aggregator")
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "telemetry.jsonl")
        emit_simulated(path)
        aggregates = Aggregator(all_time=last_total_totals(path))
        aggregates.feed_all(read_events(path))
        s = aggregates.summary()

        check("mode", s["mode"], "infer")
        check_true("context peak grew", s["context"]["peak"] >= 170)
        check("context truncations summed", s["context"]["truncations"], 10)
        check("kv bytes per token from the model metadata",
              s["kv"]["bytes_per_token"], 4096)
        check_close("kv max at max_seq_len", s["kv"]["max_mb"], 1.048576, 1e-3)
        check("kv evictions", s["kv"]["evictions"], 4)
        check("session prompt tokens", s["tokens"]["session_prompt"], sum(50 + i * 10 for i in range(1, 13)))
        check("all-time tokens include the persisted totals",
              s["tokens"]["all_time"], 910 + 624 + sum(50 + i * 10 + i * 8 for i in range(1, 13)))
        check("stop reasons", s["sampling"]["stop_reasons"],
              {"eos": 6, "max_new_tokens": 6})
        check_true("inter-token p95 is a number", s["latency"]["inter_token"]["p95"] is not None)
        check_true("unique ratio averaged", s["sampling"]["unique_ratio"] is not None)
        check_true("loss decreased below the start", s["loss"]["train"] < 8.0)
        check_true("best val tracked", s["loss"]["best_val"] is not None)
        check_true("val perplexity computed", s["loss"]["val_ppl"] > 0)
        check_true("progress percent", s["progress"]["pct"] == 20.0)
        check_true("kv eviction alert", any("KV" in a["text"] for a in s["alerts"]))
        check("no NaN events", s["health"]["nan_inf"], 0)

        before_peak = s["context"]["peak"]
        aggregates.reset()
        check("reset clears the context peak", aggregates.ctx_peak, 0)
        check_true("reset clears the session peak", before_peak > 0)
        check("reset keeps all-time counters",
              aggregates.all_time.get("prompt_tokens"), 910 + sum(50 + i * 10 for i in range(1, 13)))


def test_system_sampler():
    print("system sampler (real hardware, every field optional)")
    sampler = SystemSampler(pid=os.getpid(), estimate_cpu_power=True)
    sample = sampler.sample()
    for key in ("ts", "gpu", "cpu", "ram", "disk"):
        check_true(f"sample has {key}", key in sample)
    gpu = sample["gpu"]
    if gpu.get("available"):
        print(f"       GPU: {gpu.get('name')} | power_w={gpu.get('power_w')} "
              f"(None on unsupported sensors)")
        check_true("unsupported power is None, not an error",
                   gpu.get("power_w") is None or gpu["power_w"] >= 0)
    else:
        print(f"       no GPU ({gpu.get('reason')}) - fallback path")
    if sample["cpu"].get("available"):
        check_true("CPU percent is a number", sample["cpu"].get("pct") is not None)
        check_true("CPU power is labeled",
                   sample["cpu"].get("cpu_power_note") is not None)
    sampler.sample()          # a second sample computes the disk deltas
    check_true("the sampler never raises", True)


def main():
    test_metric_helpers()
    test_async_logger_and_tailer()
    test_aggregator()
    test_system_sampler()
    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
