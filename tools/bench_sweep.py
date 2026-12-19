#!/usr/bin/env python3
"""Run a full-prefill context sweep against a running Nosia Nano server.

The sweep follows the ds4-dfm-rs speed-bench/ds41_spark_sweep.sh protocol:
one greedy request per context frontier, fresh cache salt, zero cached prompt
tokens, scheduler timers for prefill and decode rates, and a CSV whose columns
feed the plotting tools. A sidecar meta JSON records conditions without
credentials or local paths.

Live mode reads NANO_BASE_URL and NANO_API_KEY_FILE unless --base-url and
--api-key-file are given. --self-test runs offline without a server or key.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from secrets import token_hex
from statistics import median

MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
DEFAULT_STEP = 2048
DEFAULT_MAX = 65536
DEFAULT_GENERATED = 128
DEFAULT_WARMUP = 2512
DEFAULT_TIMEOUT = 3600.0

METRICS = {
    "context": "nosia_context_tokens",
    "sessions": "nosia_sessions",
    "snapshots_per_session": "nosia_prefix_snapshots_per_session",
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "prefill_s": "vllm:request_prefill_time_seconds_sum",
    "prefill_count": "vllm:request_prefill_time_seconds_count",
    "first_token_s": "vllm:time_to_first_token_seconds_sum",
    "first_count": "vllm:time_to_first_token_seconds_count",
    "decode_s": "vllm:request_decode_time_seconds_sum",
    "decode_count": "vllm:request_decode_time_seconds_count",
    "elapsed_s": "vllm:e2e_request_latency_seconds_sum",
    "elapsed_count": "vllm:e2e_request_latency_seconds_count",
    "prompt": "vllm:prompt_tokens_total",
    "cached": "vllm:prompt_tokens_cached_total",
    "generated": "vllm:generation_tokens_total",
    "proposed": "vllm:spec_decode_num_draft_tokens_total",
    "accepted": "vllm:spec_decode_num_accepted_tokens_total",
    "intervals": "vllm:inter_token_latency_seconds_count",
}
COUNTERS = {
    "context",
    "sessions",
    "snapshots_per_session",
    "running",
    "waiting",
    "prefill_count",
    "first_count",
    "decode_count",
    "elapsed_count",
    "prompt",
    "cached",
    "generated",
    "proposed",
    "accepted",
    "intervals",
}
FLOAT_KEYS = {"prefill_s", "first_token_s", "decode_s", "elapsed_s"}

CSV_FIELDS = [
    "ctx_tokens",
    "prefill_tokens",
    "prefill_cached_tokens",
    "prefill_tps",
    "gen_tokens",
    "gen_tps",
    "first_token_sec",
    "tok_per_step",
    "wall_s",
    "clock_mhz",
    "prefill_s",
    "decode_s",
    "elapsed_s",
    "mtp_proposed",
    "mtp_accepted",
]


class Client:
    def __init__(self, base_url: str, key: str | None, timeout: float):
        self.base = base_url.rstrip("/")
        if not self.base.endswith("/v1"):
            self.base += "/v1"
        self.root = self.base.removesuffix("/v1")
        self.key = key
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, path: str, body: dict | None = None, *, root: bool = False) -> bytes:
        url = (self.root if root else self.base) + path
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"}
        if self.key is not None:
            headers["Authorization"] = f"Bearer {self.key}"
        req = urllib.request.Request(url, data, headers)
        with self.opener.open(req, timeout=self.timeout) as response:
            return response.read()

    def json(self, path: str, body: dict | None = None, *, root: bool = False):
        return json.loads(self.request(path, body, root=root))

    def text(self, path: str, *, root: bool = False) -> str:
        return self.request(path, root=root).decode()


def parse_metrics(text: str) -> dict[str, str]:
    samples: dict[str, str] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            name, value = line.rsplit(maxsplit=1)
        except ValueError as exc:
            raise ValueError(f"invalid metric line: {line!r}") from exc
        if name in samples:
            raise ValueError(f"duplicate metric name: {name}")
        samples[name] = value
    return samples


def read_stats(client: Client) -> dict:
    raw = parse_metrics(client.text("/metrics", root=True))
    switches = {
        name: int(value)
        for name, value in raw.items()
        if name.startswith("nosia_")
        and (name.endswith("_enabled") or name == "nosia_grammar_cache_mib")
    }
    stats: dict = {"switches": switches}
    missing = []
    for key, name in METRICS.items():
        if name not in raw:
            missing.append(name)
            continue
        try:
            value = float(raw[name]) if key in FLOAT_KEYS else int(float(raw[name]))
        except ValueError as exc:
            raise ValueError(f"invalid value for {name}: {raw[name]!r}") from exc
        if key in FLOAT_KEYS:
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid value for {name}: {raw[name]!r}")
        elif value < 0:
            raise ValueError(f"invalid value for {name}: {raw[name]!r}")
        stats[key] = value
    if missing:
        raise ValueError("missing metrics: " + ", ".join(sorted(missing)))
    return stats


def wait_idle(client: Client, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        stats = read_stats(client)
        if stats["running"] == 0 and stats["waiting"] == 0:
            return stats
        if time.monotonic() >= deadline:
            raise RuntimeError("server did not become idle")
        time.sleep(0.1)


def check_server(client: Client, expected_cache: str | None) -> tuple[dict, dict, dict]:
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
    if expected_cache is not None:
        actual = "nvfp4" if stats["switches"].get("nosia_nvfp4_kv_enabled") else "e4m3"
        if actual != expected_cache:
            raise RuntimeError(
                f"server cache mode {actual} does not match expected {expected_cache}"
            )
    return version, data[0], stats


def synthetic_corpus(estimated_tokens: int) -> str:
    target = max(estimated_tokens, 1) * 6
    parts: list[str] = []
    size = 0
    day = 1
    while size < target:
        for hour, wind in ((0, "east"), (6, "south"), (12, "west"), (18, "north")):
            height = 120 + (day * 13 + hour * 19) % 204
            speed = 3 + (day + hour) % 23
            line = (
                f"Day {day}, {hour:02}:00: The tide gauge at West Pier reads "
                f"{height} cm. Wind from the {wind} at {speed} knots.\n"
            )
            parts.append(line)
            size += len(line)
        day += 1
    return "".join(parts)


def tokenize(client: Client, text: str) -> list[int]:
    data = client.json("/tokenize", {"prompt": text, "add_special_tokens": False})
    ids = data.get("tokens")
    if not isinstance(ids, list) or not ids or data.get("count") != len(ids):
        raise RuntimeError("invalid tokenize response")
    if not all(type(i) is int and 0 <= i < 262144 for i in ids):
        raise RuntimeError("invalid token ID")
    return ids


def load_tokens(
    client: Client, corpus: Path | None, needed: int
) -> tuple[list[int], str, str]:
    if corpus is not None:
        raw = corpus.read_bytes()
        text = raw.decode("utf-8")
        source_name = corpus.name
        source_sha = hashlib.sha256(raw).hexdigest()
        ids = tokenize(client, text)
        if len(ids) < needed:
            raise RuntimeError(
                f"corpus has {len(ids)} tokens, need at least {needed}"
            )
        return ids, source_name, source_sha
    estimated = max(needed, 2048)
    for _ in range(5):
        text = synthetic_corpus(estimated)
        ids = tokenize(client, text)
        if len(ids) >= needed:
            return (
                ids,
                "builtin-tide-log",
                hashlib.sha256(text.encode()).hexdigest(),
            )
        estimated = int(estimated * 1.6) + 1024
    raise RuntimeError("builtin corpus did not produce enough tokens")


def read_clock() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
        ).strip()
        first = out.splitlines()[0].strip() if out else ""
        float(first)
        return first
    except Exception:
        return ""


def measure(
    client: Client,
    model: str,
    prompt_ids: list[int],
    gen_tokens: int,
    *,
    clock: bool = True,
) -> dict:
    before = wait_idle(client)
    salt = token_hex(16)
    body = {
        "model": model,
        "prompt": prompt_ids,
        "add_special_tokens": False,
        "max_tokens": gen_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "cache_salt": salt,
    }
    start = time.perf_counter()
    raw = client.request("/completions", body)
    wall = time.perf_counter() - start
    after = wait_idle(client)
    if after["switches"] != before["switches"]:
        raise RuntimeError("server switches changed during the request")
    data = json.loads(raw)
    if data.get("model") != model:
        raise RuntimeError("unexpected model in completion response")
    choices = data.get("choices") or []
    if len(choices) != 1 or choices[0].get("finish_reason") != "length":
        raise RuntimeError("unexpected completion choices or finish reason")
    usage = data.get("usage") or {}
    n = len(prompt_ids)
    expected_usage = {
        "prompt_tokens": n,
        "completion_tokens": gen_tokens,
        "total_tokens": n + gen_tokens,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 0},
    }
    if usage != expected_usage:
        raise RuntimeError(f"unexpected usage: {usage!r}")
    delta = {key: after[key] - before[key] for key in METRICS if key not in {
        "context",
        "sessions",
        "snapshots_per_session",
        "running",
        "waiting",
    }}
    if delta["prefill_count"] != 1 or delta["first_count"] != 1:
        raise RuntimeError("unexpected prefill or first-token count")
    if delta["decode_count"] != 1 or delta["elapsed_count"] != 1:
        raise RuntimeError("unexpected decode or latency count")
    if delta["prompt"] != n or delta["cached"] != 0:
        raise RuntimeError("unexpected prompt or cached token count")
    if delta["generated"] != gen_tokens:
        raise RuntimeError("unexpected generated token count")
    if delta["intervals"] != gen_tokens - 1:
        raise RuntimeError("unexpected inter-token interval count")
    if not (0 <= delta["accepted"] <= min(delta["proposed"], gen_tokens - 1)):
        raise RuntimeError("invalid MTP counters")
    prefill_s = delta["prefill_s"]
    first_token_s = delta["first_token_s"]
    decode_s = delta["decode_s"]
    elapsed_s = delta["elapsed_s"]
    if not all(
        math.isfinite(v) and v > 0
        for v in (prefill_s, first_token_s, decode_s, elapsed_s, wall)
    ):
        raise RuntimeError("invalid timing value")
    if prefill_s > first_token_s + 1e-6:
        raise RuntimeError("prefill time exceeds first-token time")
    if first_token_s + decode_s > elapsed_s + 1e-6:
        raise RuntimeError("first-token plus decode exceeds elapsed time")
    if elapsed_s > wall + 0.01:
        raise RuntimeError("server elapsed time exceeds client wall time")
    accepted = delta["accepted"]
    rounds = max(1, gen_tokens - accepted)
    return {
        "ctx_tokens": n,
        "prefill_tokens": n,
        "prefill_cached_tokens": 0,
        "prefill_tps": n / prefill_s,
        "gen_tokens": gen_tokens,
        "gen_tps": (gen_tokens - 1) / decode_s,
        "first_token_sec": first_token_s,
        "tok_per_step": gen_tokens / rounds,
        "wall_s": wall,
        "clock_mhz": read_clock() if clock else "",
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "elapsed_s": elapsed_s,
        "mtp_proposed": delta["proposed"],
        "mtp_accepted": accepted,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            out = {}
            for key in CSV_FIELDS:
                value = row[key]
                if isinstance(value, float):
                    out[key] = f"{value:.4f}"
                else:
                    out[key] = value
            writer.writerow(out)


def parse_frontiers(text: str | None) -> list[int]:
    if text is None:
        return list(range(DEFAULT_STEP, DEFAULT_MAX + 1, DEFAULT_STEP))
    values = []
    for part in text.replace(",", " ").split():
        value = int(part)
        if value <= 0:
            raise ValueError("frontiers must be positive")
        values.append(value)
    values = sorted(set(values))
    if not values:
        raise ValueError("no frontiers given")
    return values


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""


def run(args) -> int:
    base_url = args.base_url or os.environ.get(
        "NANO_BASE_URL", "http://127.0.0.1:18765/v1"
    )
    key_file = args.api_key_file or os.environ.get("NANO_API_KEY_FILE")
    key = None
    if key_file:
        key = Path(key_file).read_text(encoding="utf-8").rstrip("\r\n")
        if not key:
            raise RuntimeError("empty API key file")
    client = Client(base_url, key, args.timeout)
    version, model_info, stats = check_server(client, args.expect_cache)
    context = int(stats["context"])
    by_metrics_context = int(model_info.get("max_model_len", context))
    if by_metrics_context != context:
        raise RuntimeError("context mismatch between /v1/models and /metrics")
    frontiers = parse_frontiers(args.frontiers)
    gen_tokens = args.gen_tokens
    if gen_tokens < 2:
        raise RuntimeError("need at least two generated tokens")
    if max(frontiers) + gen_tokens > context:
        raise RuntimeError("frontier plus output exceeds server context")
    warmup = min(args.warmup_tokens, max(frontiers) - gen_tokens) if args.warmup_tokens else 0
    needed = max(max(frontiers), warmup)
    ids, corpus_name, corpus_sha = load_tokens(client, args.corpus, needed)
    started = utc_now()
    rows = []
    if warmup:
        warmup_ids = ids[:warmup]
        measure(client, MODEL, warmup_ids, min(gen_tokens, 32), clock=False)
    for index, frontier in enumerate(frontiers, 1):
        row = measure(client, MODEL, ids[:frontier], gen_tokens)
        rows.append(row)
        print(
            f"frontier {frontier}: prefill {row['prefill_tps']:.1f} tok/s, "
            f"decode {row['gen_tps']:.2f} tok/s, first {row['first_token_sec']:.3f} s",
            file=sys.stderr,
        )
    output = Path(args.output)
    write_csv(output, rows)
    cache_mode = "nvfp4" if stats["switches"].get("nosia_nvfp4_kv_enabled") else "e4m3"
    meta = {
        "protocol": 1,
        "tool": "tools/bench_sweep.py",
        "label": args.label,
        "commit": args.commit or git_commit(),
        "server_version": version.get("version"),
        "server_engine": version.get("engine"),
        "model": MODEL,
        "checkpoint": args.checkpoint
        or os.environ.get(
            "NANO_BENCH_CHECKPOINT", "9cd610c3f4de49ebdaed5ca745acee74757713d6"
        ),
        "flags": args.flags or os.environ.get("NANO_BENCH_FLAGS", "release, FP4, MTP"),
        "context": context,
        "sessions": stats["sessions"],
        "snapshots_per_session": stats["snapshots_per_session"],
        "cache_mode": cache_mode,
        "switches": stats["switches"],
        "corpus": {
            "name": corpus_name,
            "sha256": corpus_sha,
            "tokens_available": len(ids),
        },
        "frontiers": frontiers,
        "gen_tokens": gen_tokens,
        "warmup_tokens": warmup,
        "started_utc": started,
        "finished_utc": utc_now(),
        "rows": len(rows),
        "median_prefill_tps": median(row["prefill_tps"] for row in rows),
        "median_gen_tps": median(row["gen_tps"] for row in rows),
    }
    meta_path = Path(args.meta) if args.meta else Path(str(output) + ".meta.json")
    meta_path.write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {output} and {meta_path}")
    return 0


def self_test() -> None:
    raw = """# HELP test
nosia_sessions 2
nosia_context_tokens 1048576
nosia_prefix_snapshots_per_session 6
nosia_nvfp4_kv_enabled 1
vllm:num_requests_running 0
vllm:num_requests_waiting 0
vllm:request_prefill_time_seconds_sum 1.0
vllm:request_prefill_time_seconds_count 1
vllm:time_to_first_token_seconds_sum 1.0
vllm:time_to_first_token_seconds_count 1
vllm:request_decode_time_seconds_sum 2.0
vllm:request_decode_time_seconds_count 1
vllm:e2e_request_latency_seconds_sum 3.0
vllm:e2e_request_latency_seconds_count 1
vllm:prompt_tokens_total 4096
vllm:prompt_tokens_cached_total 0
vllm:generation_tokens_total 128
vllm:spec_decode_num_draft_tokens_total 20
vllm:spec_decode_num_accepted_tokens_total 10
vllm:inter_token_latency_seconds_count 127
"""
    parsed = parse_metrics(raw)
    assert parsed["nosia_sessions"] == "2"
    assert "vllm:request_prefill_time_seconds_sum" in parsed
    token_estimates = synthetic_corpus(4096)
    assert len(token_estimates) > 4096 * 4
    frontiers = parse_frontiers("4096, 2048 4096")
    assert frontiers == [2048, 4096]
    row = {
        "ctx_tokens": 4096,
        "prefill_tokens": 4096,
        "prefill_cached_tokens": 0,
        "prefill_tps": 4096.0,
        "gen_tokens": 128,
        "gen_tps": 63.5,
        "first_token_sec": 1.0,
        "tok_per_step": 128 / 118,
        "wall_s": 3.01,
        "clock_mhz": "",
        "prefill_s": 1.0,
        "decode_s": 2.0,
        "elapsed_s": 3.0,
        "mtp_proposed": 20,
        "mtp_accepted": 10,
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sweep.csv"
        write_csv(path, [row])
        with path.open(encoding="utf-8", newline="") as handle:
            loaded = list(csv.DictReader(handle))
        assert len(loaded) == 1 and loaded[0]["ctx_tokens"] == "4096"
        assert loaded[0]["gen_tokens"] == "128"
    print("bench_sweep self-test: ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="server base URL ending in /v1")
    parser.add_argument("--api-key-file", help="file containing the API key")
    parser.add_argument("--label", default="sweep", help="run label recorded in meta")
    parser.add_argument("--commit", help="source commit recorded in meta")
    parser.add_argument("--checkpoint", help="checkpoint revision or label")
    parser.add_argument("--flags", help="build and runtime flags")
    parser.add_argument(
        "--expect-cache",
        choices=("e4m3", "nvfp4"),
        help="fail unless the server reports this NANO_KV_CACHE mode",
    )
    parser.add_argument(
        "--frontiers",
        help="space or comma separated token frontiers; default 2048..65536 step 2048",
    )
    parser.add_argument("--gen-tokens", type=int, default=DEFAULT_GENERATED)
    parser.add_argument(
        "--warmup-tokens",
        type=int,
        default=DEFAULT_WARMUP,
        help="unrecorded warmup prompt length; 0 disables",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        help="UTF-8 corpus file; default is a deterministic built-in tide log",
    )
    parser.add_argument("--output", type=Path, required=False, help="CSV output path")
    parser.add_argument("--meta", type=Path, help="meta JSON output path")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.output:
        parser.error("--output is required in live mode")
    try:
        return run(args)
    except Exception as exc:
        print(f"bench_sweep: FAIL ({exc})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
