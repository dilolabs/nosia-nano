#!/usr/bin/env python3
"""Benchmark 1 and 2 concurrent streaming coding requests on an idle server.

Live mode uses NANO_BASE_URL and NANO_API_KEY_FILE (or --base-url and
--api-key-file). It requires an idle Nosia Nano server with at least two
sessions, NVFP4 cache and the best decode switches already active. Each
stream uses the same coding prompt, fresh cache salt, greedy decoding,
ignore_eos and a fixed output length. The script validates usage, zero
cached prompt tokens, server counters, and writes per-request CSV, a JSON
summary and a two-panel SVG graph. `--self-test` runs offline without a
server or key.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
from statistics import median
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler

MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
PROMPT = (
    "Implement a Python LRU cache with a configurable capacity, get and put "
    "methods, type hints, docstrings and unittest tests. Start with code."
)
PROMPT_SHA = hashlib.sha256(PROMPT.encode()).hexdigest()
COUNT_KEYS = (
    "vllm:generation_tokens_total",
    "vllm:prompt_tokens_total",
    "vllm:prompt_tokens_cached_total",
    "nosia_requests_total{outcome=\"completed\"}",
    "nosia_requests_total{outcome=\"error\"}",
    "nosia_requests_total{outcome=\"rejected\"}",
    "nosia_requests_total{outcome=\"cancelled\"}",
    "vllm:request_prefill_time_seconds_count",
    "vllm:time_to_first_token_seconds_count",
    "vllm:request_decode_time_seconds_count",
    "vllm:e2e_request_latency_seconds_count",
)
REQUIRED_SWITCHES = {
    "nosia_nvfp4_kv_enabled": 1,
    "nosia_native_expert_enabled": 1,
    "nosia_gb10_projections_enabled": 1,
    "nosia_gb10_kernels_enabled": 1,
    "nosia_shared_int4_enabled": 1,
    "nosia_gb10_pipeline_enabled": 1,
    "nosia_gb10_fusion_enabled": 1,
    "nosia_gb10_decode_attention_enabled": 1,
    "nosia_fused_prefill_enabled": 1,
    "nosia_gb10_sparse_w2_enabled": 1,
    "nosia_gb10_expert_reuse_enabled": 0,
    "nosia_gb10_expert_rows_enabled": 0,
}
TEXT = "#1f2933"
MUTED = "#52606d"
GRID = "#e2e8f0"
AXIS = "#334155"
COLORS = ("#687789", "#9aa5b1", "#087f8c", "#0b7285")


class Client:
    def __init__(self, base_url: str, key: str | None, timeout: float = 180.0):
        self.base = base_url.rstrip("/")
        if not self.base.endswith("/v1"):
            self.base += "/v1"
        self.root = self.base.removesuffix("/v1")
        self.key = key
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}))

    def _request(self, path: str, body: dict | None = None, *, root: bool = False):
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"}
        if self.key is not None:
            headers["Authorization"] = f"Bearer {self.key}"
        url = (self.root if root else self.base) + path
        return self.opener.open(Request(url, data, headers), timeout=self.timeout)

    def json(self, path: str, body: dict | None = None, *, root: bool = False):
        with self._request(path, body, root=root) as response:
            return json.loads(response.read())


def parse_metrics(text: str) -> dict[str, float]:
    values = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, value = line.rsplit(maxsplit=1)
        values[name] = float(value)
    return values


def read_stats(client: Client) -> tuple[dict[str, float], int]:
    with client._request("/metrics", root=True) as response:
        raw = parse_metrics(response.read().decode())
    running = int(raw.get("vllm:num_requests_running", 0))
    waiting = int(raw.get("vllm:num_requests_waiting", 0))
    return raw, running + waiting


def wait_idle(client: Client, timeout: float = 30.0) -> dict[str, float]:
    deadline = time.monotonic() + timeout
    while True:
        raw, active = read_stats(client)
        if active == 0:
            return raw
        if time.monotonic() >= deadline:
            raise RuntimeError("server did not become idle")
        time.sleep(0.1)


def check_server(client: Client, max_streams: int) -> dict:
    health = client.json("/health", root=True)
    if health != {"status": "ok"}:
        raise RuntimeError(f"unhealthy server: {health!r}")
    version = client.json("/version", root=True)
    if version.get("engine") != "nosia-nano":
        raise RuntimeError(f"unexpected engine: {version!r}")
    models = client.json("/models")
    data = models.get("data") or []
    if len(data) != 1 or data[0].get("id") != MODEL:
        raise RuntimeError("unexpected model list")
    stats = wait_idle(client)
    sessions = int(stats.get("nosia_sessions", 0))
    context = int(stats.get("nosia_context_tokens", 0))
    if sessions < max_streams:
        raise RuntimeError(f"server has {sessions} sessions, need {max_streams}")
    switches = {
        key: int(stats[key])
        for key in REQUIRED_SWITCHES
        if key in stats
    }
    missing = sorted(set(REQUIRED_SWITCHES).difference(switches))
    if missing:
        raise RuntimeError("missing switch metrics: " + ", ".join(missing))
    for key, expected in REQUIRED_SWITCHES.items():
        if switches[key] != expected:
            raise RuntimeError(f"{key} is {switches[key]}, expected {expected}")
    return {
        "version": version,
        "context": context,
        "sessions": sessions,
        "switches": switches,
        "model": data[0],
    }


def stream_one(client: Client, index: int, streams: int, tokens: int, barrier: threading.Barrier):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "seed": 740,
        "ignore_eos": True,
        "max_tokens": tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_salt": secrets.token_hex(16),
    }
    barrier.wait()
    start_ns = time.perf_counter_ns()
    first_ns = None
    end_ns = None
    usage = None
    finish = None
    parts: list[str] = []
    try:
        with client._request("/chat/completions", body) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise RuntimeError("expected text/event-stream")
            while True:
                line = response.readline(65537)
                if not line:
                    raise RuntimeError("short SSE stream")
                if not line.startswith(b"data: "):
                    continue
                arrived = time.perf_counter_ns()
                payload = line[6:].strip()
                if payload == b"[DONE]":
                    end_ns = arrived
                    break
                event = json.loads(payload)
                if event.get("error"):
                    raise RuntimeError(f"SSE error: {event['error']!r}")
                if event.get("usage"):
                    usage = event["usage"]
                choices = event.get("choices") or []
                if choices:
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or ""
                    if text:
                        if first_ns is None:
                            first_ns = arrived
                        parts.append(text)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
    except Exception as exc:
        return {"stream": index, "error": str(exc)}
    if end_ns is None or first_ns is None or usage is None:
        return {"stream": index, "error": "incomplete stream"}
    if finish != "length":
        return {"stream": index, "error": f"unexpected finish: {finish!r}"}
    if usage.get("completion_tokens") != tokens:
        return {"stream": index, "error": f"completion tokens {usage.get('completion_tokens')}"}
    if usage.get("prompt_tokens_details", {}).get("cached_tokens") != 0:
        return {"stream": index, "error": "cached prompt tokens nonzero"}
    if usage.get("completion_tokens_details", {}).get("reasoning_tokens") != 0:
        return {"stream": index, "error": "reasoning tokens nonzero"}
    decode_s = (end_ns - first_ns) / 1e9
    e2e_s = (end_ns - start_ns) / 1e9
    text = "".join(parts)
    return {
        "stream": index,
        "start_ns": start_ns,
        "first_ns": first_ns,
        "end_ns": end_ns,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "ttft_ms": (first_ns - start_ns) / 1e6,
        "decode_s": decode_s,
        "decode_tps": (tokens - 1) / decode_s,
        "e2e_s": e2e_s,
        "e2e_tps": tokens / e2e_s,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "text": text,
    }


def measure_group(client: Client, streams: int, tokens: int) -> dict:
    before = wait_idle(client)
    barrier = threading.Barrier(streams)
    results: list[dict | None] = [None] * streams

    def worker(index: int):
        results[index] = stream_one(client, index, streams, tokens, barrier)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(streams)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    after = wait_idle(client)
    errors = [row["error"] for row in results if row and "error" in row]
    if errors:
        raise RuntimeError("stream failure: " + errors[0])
    rows = [row for row in results if row is not None]
    deltas = {key: after.get(key, 0) - before.get(key, 0) for key in COUNT_KEYS}
    if deltas["nosia_requests_total{outcome=\"completed\"}"] != streams:
        raise RuntimeError("unexpected completed request count")
    for key in (
        "nosia_requests_total{outcome=\"error\"}",
        "nosia_requests_total{outcome=\"rejected\"}",
        "nosia_requests_total{outcome=\"cancelled\"}",
    ):
        if deltas[key] != 0:
            raise RuntimeError(f"unexpected {key}")
    if deltas["vllm:prompt_tokens_cached_total"] != 0:
        raise RuntimeError("cached prompt tokens nonzero")
    if deltas["vllm:generation_tokens_total"] != streams * tokens:
        raise RuntimeError("unexpected generation token total")
    for key in (
        "vllm:request_prefill_time_seconds_count",
        "vllm:time_to_first_token_seconds_count",
        "vllm:request_decode_time_seconds_count",
        "vllm:e2e_request_latency_seconds_count",
    ):
        if deltas[key] != streams:
            raise RuntimeError(f"unexpected {key} delta {deltas[key]}")
    first = min(row["first_ns"] for row in rows)
    start = min(row["start_ns"] for row in rows)
    end = max(row["end_ns"] for row in rows)
    total_tokens = sum(row["completion_tokens"] for row in rows)
    aggregate_decode = sum(row["completion_tokens"] - 1 for row in rows) / ((end - first) / 1e9)
    aggregate_e2e = total_tokens / ((end - start) / 1e9)
    for row in rows:
        row.pop("text", None)
    return {
        "streams": streams,
        "tokens": tokens,
        "rows": rows,
        "aggregate_decode_tps": aggregate_decode,
        "aggregate_e2e_tps": aggregate_e2e,
        "median_stream_decode_tps": median(row["decode_tps"] for row in rows),
        "median_ttft_ms": median(row["ttft_ms"] for row in rows),
        "max_ttft_ms": max(row["ttft_ms"] for row in rows),
        "prompt_tokens": rows[0]["prompt_tokens"],
        "parity": len({row["sha256"] for row in rows}) == 1,
    }


def summarize(groups: list[dict]) -> dict:
    summary = {}
    for streams in sorted({group["streams"] for group in groups}):
        selected = [group for group in groups if group["streams"] == streams]
        summary[str(streams)] = {
            "requests": len(selected) * streams,
            "groups": len(selected),
            "median_stream_decode_tps": round(
                median(row["decode_tps"] for group in selected for row in group["rows"]), 2
            ),
            "median_aggregate_decode_tps": round(
                median(group["aggregate_decode_tps"] for group in selected), 2
            ),
            "median_aggregate_e2e_tps": round(
                median(group["aggregate_e2e_tps"] for group in selected), 2
            ),
            "median_ttft_ms": round(
                median(row["ttft_ms"] for group in selected for row in group["rows"]), 2
            ),
            "min_ttft_ms": round(
                min(row["ttft_ms"] for group in selected for row in group["rows"]), 2
            ),
            "max_ttft_ms": round(
                max(row["ttft_ms"] for group in selected for row in group["rows"]), 2
            ),
            "median_e2e_ms": round(
                median(row["e2e_s"] * 1000 for group in selected for row in group["rows"]), 2
            ),
            "parity_all": all(group["parity"] for group in selected),
        }
    return summary


def axis_ticks(values: list[float]) -> tuple[list[float], float]:
    target = max(values) * 1.18
    raw = target / 5
    magnitude = 10 ** math.floor(math.log10(raw))
    normalized = raw / magnitude
    for factor in (1, 2, 2.5, 5, 10):
        if normalized <= factor:
            step = factor * magnitude
            break
    else:
        step = 10 * magnitude
    top = math.ceil(target / step) * step
    return [step * i for i in range(int(round(top / step)) + 1)], top


def render_svg(summary: dict, meta: dict) -> str:
    one = summary["1"]
    two = summary["2"]
    speedup = two["median_aggregate_decode_tps"] / one["median_stream_decode_tps"]
    width, height = 1120, 1080
    left, right = 96, 48
    top, bottom_y = 118, 560
    plot_w = width - left - right
    plot_h = bottom_y - top
    top_values = [
        one["median_stream_decode_tps"],
        two["median_stream_decode_tps"],
        two["median_aggregate_decode_tps"],
    ]
    labels = ["1 stream\nper stream", "2 streams\neach stream", "2 streams\naggregate"]
    ticks, y_max = axis_ticks(top_values)
    scale = lambda v: bottom_y - (v / y_max) * (bottom_y - top)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="Nosia Nano GB10 concurrency benchmark">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="46" font-family="Arial, Helvetica, sans-serif" font-size="25" '
        f'font-weight="700" fill="{TEXT}">Nosia Nano GB10: 1 vs 2 concurrent coding streams</text>',
    ]
    parts.append(
        f'<text x="{left}" y="74" font-family="Arial, Helvetica, sans-serif" font-size="14" '
        f'fill="{MUTED}">NVFP4 cache, sparse W2, paged 1,048,576 positions, 512 greedy coding tokens per stream</text>'
    )
    parts.append(
        f'<text x="{left}" y="106" font-family="Arial, Helvetica, sans-serif" font-size="15" '
        f'font-weight="700" fill="{TEXT}">Decode throughput (tokens/s)</text>'
    )
    for tick in ticks:
        y = scale(tick)
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 12}" y="{y + 5:.2f}" text-anchor="end" '
            f'font-family="Arial, Helvetica, sans-serif" font-size="12" '
            f'fill="{MUTED}">{tick:.0f}</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{bottom_y}" x2="{left + plot_w}" y2="{bottom_y}" '
        f'stroke="{AXIS}" stroke-width="1.5"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom_y}" '
        f'stroke="{AXIS}" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="24" y="{top + plot_h / 2:.2f}" transform="rotate(-90 24 {top + plot_h / 2:.2f})" '
        f'text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="13" '
        f'fill="{TEXT}">Decode tokens/s</text>'
    )
    group_w = plot_w / len(labels)
    bar_w = group_w * 0.46
    for i, (label, value, color) in enumerate(zip(labels, top_values, COLORS)):
        x = left + i * group_w + (group_w - bar_w) / 2
        y = scale(value)
        parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{bottom_y - y:.2f}" '
            f'fill="{color}" rx="3"/>'
        )
        parts.append(
            f'<text x="{x + bar_w / 2:.2f}" y="{y - 8:.2f}" text-anchor="middle" '
            f'font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="700" '
            f'fill="{TEXT}">{value:.2f}</text>'
        )
        for li, line in enumerate(label.split("\n")):
            parts.append(
                f'<text x="{x + bar_w / 2:.2f}" y="{bottom_y + 24 + li * 16}" text-anchor="middle" '
                f'font-family="Arial, Helvetica, sans-serif" font-size="13" '
                f'fill="{TEXT}">{line}</text>'
            )
    panel2_top = 664
    total_y = 960
    panel2_height = total_y - panel2_top
    ttft_values = [one["median_ttft_ms"], two["median_ttft_ms"], two["max_ttft_ms"]]
    ttft_labels = ["1 stream", "2 streams median", "2 streams slowest"]
    ttft_ticks, ttft_max = axis_ticks(ttft_values)
    ttft_scale = lambda v: total_y - (v / ttft_max) * (total_y - panel2_top)
    parts.append(
        f'<text x="{left}" y="{panel2_top - 14}" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="15" font-weight="700" fill="{TEXT}">First-token latency (ms)</text>'
    )
    for tick in ttft_ticks:
        y = ttft_scale(tick)
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 12}" y="{y + 5:.2f}" text-anchor="end" '
            f'font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{MUTED}">{tick:.0f}</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{total_y}" x2="{left + plot_w}" y2="{total_y}" '
        f'stroke="{AXIS}" stroke-width="1.5"/>'
    )
    for i, (label, value) in enumerate(zip(ttft_labels, ttft_values)):
        x = left + i * group_w + (group_w - bar_w) / 2
        y = ttft_scale(value)
        parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{total_y - y:.2f}" '
            f'fill="{COLORS[(i + 1) % len(COLORS)]}" rx="3"/>'
        )
        parts.append(
            f'<text x="{x + bar_w / 2:.2f}" y="{y - 6:.2f}" text-anchor="middle" '
            f'font-family="Arial, Helvetica, sans-serif" font-size="13" fill="{TEXT}">{value:.1f}</text>'
        )
        parts.append(
            f'<text x="{x + bar_w / 2:.2f}" y="{total_y + 20}" text-anchor="middle" '
            f'font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{TEXT}">{label}</text>'
        )
    version = meta.get("engine") or (
        meta.get("server", {}).get("version", {}).get("version", "Nosia Nano 9.0.0")
    )
    commit = str(meta.get("commit", "unknown"))[:8]
    checkpoint = str(meta.get("checkpoint", "unknown"))[:12]
    footer = (
        f'Engine {version}; commit {commit}; checkpoint {checkpoint}; '
        f'{meta.get("repeats", 0)} groups per concurrency; {speedup:.2f}x aggregate decode speedup.'
    )
    parts.append(
        f'<text x="{left}" y="{height - 20}" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="12" fill="{MUTED}">{footer}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def self_test() -> None:
    rows = [
        {"streams": 1, "tokens": 512, "rows": [{
            "stream": 0, "start_ns": 0, "first_ns": 1_000_000_000, "end_ns": 6_000_000_000,
            "prompt_tokens": 30, "completion_tokens": 512, "ttft_ms": 1000,
            "decode_s": 5.0, "decode_tps": 102.2, "e2e_s": 6.0, "e2e_tps": 85.3,
            "sha256": "a" * 64,
        }], "aggregate_decode_tps": 102.2, "aggregate_e2e_tps": 85.3,
            "median_stream_decode_tps": 102.2, "median_ttft_ms": 1000, "max_ttft_ms": 1000,
            "prompt_tokens": 30, "parity": True},
        {"streams": 2, "tokens": 512, "rows": [
            {"stream": 0, "start_ns": 0, "first_ns": 1_000_000_000, "end_ns": 9_000_000_000,
             "prompt_tokens": 30, "completion_tokens": 512, "ttft_ms": 1000, "decode_s": 8.0,
             "decode_tps": 63.875, "e2e_s": 9.0, "e2e_tps": 56.9, "sha256": "a" * 64},
            {"stream": 1, "start_ns": 0, "first_ns": 1_000_000_000, "end_ns": 9_100_000_000,
             "prompt_tokens": 30, "completion_tokens": 512, "ttft_ms": 1000, "decode_s": 8.1,
             "decode_tps": 63.086, "e2e_s": 9.1, "e2e_tps": 56.3, "sha256": "a" * 64},
        ], "aggregate_decode_tps": 126.0, "aggregate_e2e_tps": 112.0,
            "median_stream_decode_tps": 63.48, "median_ttft_ms": 1000, "max_ttft_ms": 1000,
            "prompt_tokens": 30, "parity": True},
    ]
    summary = summarize(rows)
    assert summary["1"]["median_stream_decode_tps"] == 102.2
    assert summary["2"]["median_aggregate_decode_tps"] == 126.0
    svg = render_svg(summary, {"engine": "Nosia Nano 9.0.0", "commit": "test", "checkpoint": "test", "repeats": 1})
    assert "<svg" in svg and "102.2" in svg and "126.0" in svg
    print("bench_streams self-test: ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-file")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--label", default="two-stream-coding")
    parser.add_argument("--commit", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--flags", default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.output_dir:
        parser.error("--output-dir is required")
    if args.tokens < 2 or args.repeats < 1:
        parser.error("--tokens must be >= 2 and --repeats >= 1")
    base_url = args.base_url or os.environ.get("NANO_BASE_URL")
    key_file = args.api_key_file or os.environ.get("NANO_API_KEY_FILE")
    if not base_url:
        parser.error("--base-url or NANO_BASE_URL is required")
    key = Path(key_file).read_text(encoding="utf-8").rstrip("\r\n") if key_file else None
    client = Client(base_url, key)
    server = check_server(client, 2)
    if args.tokens + 1 >= server["context"]:
        raise RuntimeError("token limit exceeds server context")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    # Warmup is unrecorded and uses a shorter coding generation.
    barrier = threading.Barrier(1)
    warm = stream_one(client, 0, 1, min(64, args.tokens), barrier)
    if "error" in warm:
        raise RuntimeError("warmup failed: " + warm["error"])
    groups = []
    order = (1, 2)
    for repeat in range(args.repeats):
        order = (1, 2) if repeat % 2 == 0 else (2, 1)
        for streams in order:
            group = measure_group(client, streams, args.tokens)
            group["repeat"] = repeat + 1
            groups.append(group)
            print(
                f"repeat {repeat + 1} streams {streams}: "
                f"stream {group['median_stream_decode_tps']:.2f} tok/s, "
                f"aggregate {group['aggregate_decode_tps']:.2f} tok/s, "
                f"ttft {group['median_ttft_ms']:.1f} ms",
                flush=True,
            )
    summary = summarize(groups)
    meta = {
        "label": args.label,
        "commit": args.commit or "",
        "checkpoint": args.checkpoint or "",
        "flags": args.flags,
        "model": MODEL,
        "prompt": PROMPT,
        "prompt_sha256": PROMPT_SHA,
        "tokens_per_stream": args.tokens,
        "repeats": args.repeats,
        "server": server,
        "groups": [
            {k: v for k, v in group.items() if k != "rows"} for group in groups
        ],
        "summary": summary,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with (out / "streams.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "repeat", "streams", "stream", "prompt_tokens", "completion_tokens",
            "ttft_ms", "decode_s", "decode_tps", "e2e_s", "e2e_tps", "sha256",
            "aggregate_decode_tps", "aggregate_e2e_tps",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for group in groups:
            for row in group["rows"]:
                writer.writerow({
                    "repeat": group["repeat"],
                    "streams": group["streams"],
                    "stream": row["stream"],
                    "prompt_tokens": row["prompt_tokens"],
                    "completion_tokens": row["completion_tokens"],
                    "ttft_ms": f"{row['ttft_ms']:.3f}",
                    "decode_s": f"{row['decode_s']:.4f}",
                    "decode_tps": f"{row['decode_tps']:.2f}",
                    "e2e_s": f"{row['e2e_s']:.4f}",
                    "e2e_tps": f"{row['e2e_tps']:.2f}",
                    "sha256": row["sha256"],
                    "aggregate_decode_tps": f"{group['aggregate_decode_tps']:.2f}",
                    "aggregate_e2e_tps": f"{group['aggregate_e2e_tps']:.2f}",
                })
    (out / "summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    svg = render_svg(summary, meta)
    (out / "streams.svg").write_text(svg, encoding="utf-8")
    print(f"wrote {out / 'streams.csv'}, {out / 'summary.json'}, {out / 'streams.svg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
