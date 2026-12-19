"""Compare checkpoints on otherwise idle 512K servers, one policy at a time.

    python3 tests/prefix_bench.py --policy last-only --output last.json
    python3 tests/prefix_bench.py --policy adaptive --output adaptive.json
    python3 tests/prefix_bench.py --compare last.json adaptive.json
    python3 tests/prefix_bench.py --policy tail --output tail.json
    python3 tests/prefix_bench.py --compare adaptive.json tail.json

Use NANO_BASE_URL and NANO_API_KEY_FILE as in nano_http.py. Switch servers
between runs, keeping session count and model fixed. Timings are client wall
time to first text and [DONE]; clone_seconds comes from the backend alone.
gpu_process_mib is an idle sample after the run (null when unknown).
Pass --gpu-pid with the host PID of the inference process on shared systems.
"""

import argparse
import hashlib
import json
import math
import secrets
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

INPUT = 500_000
OUTPUT = 64
BANKS = {"last-only": 2, "adaptive": 6, "tail": 6}
EDITS = {"90%": 450_000, "50%": 250_000, "10%": 50_000}
# First prefill boundary at or past each fifth of the aligned 499712 IDs.
ADAPTIVE_HITS = {"90%": 403_456, "50%": 202_752, "10%": 0}
TAIL_HITS = {"90%": 436_224, "50%": 249_856, "10%": 0}
SNAPSHOTS = "nosia_prefix_snapshots_per_session"
STORAGE = "nosia_prefix_snapshot_bytes_per_session"
COPIES = "nosia_prefix_copy_seconds_count"
SECONDS = "nosia_prefix_copy_seconds_sum"
COMPUTED = "nosia_prefill_computed_tokens_total"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(http, policy):
    with http.send(http.BASE.removesuffix("/v1") + "/metrics") as response:
        samples = dict(
            line.rsplit(maxsplit=1)
            for line in response.read().decode().splitlines()
            if line and not line.startswith("#")
        )
    names = (
        "nosia_sessions",
        "nosia_context_tokens",
        SNAPSHOTS,
        STORAGE,
        COPIES,
        SECONDS,
        COMPUTED,
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        *(
            f'nosia_requests_total{{outcome="{k}"}}'
            for k in ("completed", "cancelled", "rejected", "error")
        ),
    )
    stats = {}
    for key in names:
        require(key in samples, f"missing metric: {key}")
        value = float(samples[key]) if key == SECONDS else int(samples[key])
        require(math.isfinite(value) and value >= 0, f"invalid metric: {key}")
        stats[key] = value
    require(
        stats["nosia_context_tokens"] == 524288 and stats["nosia_sessions"] >= 2,
        "need the 512K profile with at least two sessions",
    )
    require(stats[SNAPSHOTS] == BANKS[policy], f"server is not running {policy}")
    require(
        samples.get("nosia_prefix_tail_enabled", "0") == str(int(policy == "tail")),
        "wrong tail checkpoint setting",
    )
    require(stats[STORAGE] > 0, "missing snapshot allocation")
    require(
        not stats["vllm:num_requests_running"]
        and not stats["vllm:num_requests_waiting"],
        "other inference in progress; need an idle server",
    )
    return stats


def check_window(before, after, *rows):
    # Compare contiguous windows. The gauges alone miss other clients that
    # arrived and left during one of the long prefills.
    expected = before.copy()
    expected['nosia_requests_total{outcome="completed"}'] += len(rows)
    expected[COMPUTED] += sum(INPUT - cached(row) for row in rows)
    if len(rows) == 2:
        expected[COPIES] += 1
        require(after[SECONDS] > before[SECONDS], "no timed GPU prefix clone")
        expected[SECONDS] = after[SECONDS]
    for key, value in expected.items():
        require(
            after[key] == value,
            f"unexpected {key} delta; check fork and server isolation",
        )


def prompts(http):
    def tokens(text):
        body = {"prompt": text, "add_special_tokens": False}
        with http.send(http.BASE + "/tokenize", body) as response:
            return json.load(response)["tokens"]

    filler = tokens("The tide rises and falls. The shore is quiet. " * 128)
    question = tokens("\nWrite a detailed explanation of the causes of tides.")
    task = question + [4, 34, 35]
    size = INPUT - 2 - len(task)
    base = [1, 3] + (filler * (size // len(filler) + 1))[:size] + task
    require(len(base) == INPUT, "wrong prompt length")
    result = {"fork": base}
    for name, pos in EDITS.items():
        ids = base.copy()
        ids[pos] = next(token for token in filler if token != base[pos])
        result[name] = ids
    return result


def cached(row):
    return row["usage"]["prompt_tokens_details"]["cached_tokens"]


def validate_row(row):
    reuse = cached(row)
    require(type(reuse) is int and 0 <= reuse <= INPUT, "invalid cached token count")
    require(
        row["usage"]
        == {
            "prompt_tokens": INPUT,
            "completion_tokens": OUTPUT,
            "total_tokens": INPUT + OUTPUT,
            "prompt_tokens_details": {"cached_tokens": reuse},
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
        "incorrect completion usage",
    )
    require(
        row["text"].strip() and row["finish_reason"] == "length",
        "empty or incomplete completion",
    )
    require(0 < row["first_ms"] <= row["total_ms"] < math.inf, "invalid latency")


def measure(http, ids, salt, pool=None):
    body = {
        "prompt": ids,
        "add_special_tokens": False,
        "cache_salt": salt,
        "temperature": 0,
        "seed": 42,
        "max_tokens": OUTPUT,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    chunks = []
    usage = reason = None
    start = time.perf_counter()
    with http.send(http.BASE + "/completions", body, timeout=1800) as response:
        for line in response:
            if line.strip() == b"data: [DONE]":
                end = time.perf_counter()
                break
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if event.get("usage") is not None:
                usage = event["usage"]
            for choice in event["choices"]:
                if choice["finish_reason"]:
                    reason = choice["finish_reason"]
                if choice["text"]:
                    if not chunks:
                        first = time.perf_counter()
                        # The scheduler publishes the prompt at first token.
                        # Drain both streams concurrently so neither timer
                        # includes waiting for the other HTTP reader.
                        if pool is not None:
                            fork = pool.submit(measure, http, ids, salt)
                    chunks.append(choice["text"])
        else:
            raise ValueError("stream ended before [DONE]")
    require(chunks and usage, "missing text or usage")
    row = {
        "model": event["model"],
        "text": "".join(chunks),
        "usage": usage,
        "finish_reason": reason,
        "first_ms": (first - start) * 1000,
        "total_ms": (end - start) * 1000,
    }
    validate_row(row)
    return row if pool is None else (row, fork.result())


def validate_case(policy, name, case):
    warm, cold = case["warm"], case["cold"]
    validate_row(warm)
    validate_row(cold)
    require(cached(cold) == 0, f"{name}: reference was not cold")
    require(
        warm["text"] == cold["text"] and warm["model"] == cold["model"],
        f"{name}: different completion from cold reference",
    )
    reuse = cached(warm)
    if name == "fork":
        require(reuse == INPUT, "fork missed the exact prompt")
    elif policy == "last-only":
        require(reuse == 0, f"{name}: unexpected last-only hit")
    else:
        hits = TAIL_HITS if policy == "tail" else ADAPTIVE_HITS
        require(
            reuse == hits[name],
            f"{name}: invalid {policy} checkpoint {reuse}",
        )


def benchmark(http, policy, *, verbose=False):
    before = metrics(http, policy)
    inputs = prompts(http)
    cases = {
        name: {"prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
        for name, ids in inputs.items()
    }
    initial = metrics(http, policy)
    check_window(before, initial)
    salt = secrets.token_hex(16)
    if verbose:
        print(f"{policy}: cold source + concurrent fork", file=sys.stderr)
    with ThreadPoolExecutor(max_workers=1) as pool:
        source, fork = measure(http, inputs["fork"], salt, pool)
    cases["fork"].update(cold=source, warm=fork)
    validate_case(policy, "fork", cases["fork"])
    after = metrics(http, policy)
    check_window(initial, after, source, fork)
    clone_count = after[COPIES] - initial[COPIES]
    clone_seconds = after[SECONDS] - initial[SECONDS]

    # Descending positions: every prior same-salt prompt still matches the
    # original up to this edit. Defer fresh salts to avoid evicting the seed.
    for kind in ("warm", "cold"):
        # A fresh salt must miss even when the exact prompt is still resident.
        for name in EDITS if kind == "warm" else reversed(EDITS):
            if verbose:
                print(f"{policy}: {kind} {name}", file=sys.stderr)
            key = salt if kind == "warm" else secrets.token_hex(16)
            cases[name][kind] = measure(http, inputs[name], key)
            before, after = after, metrics(http, policy)
            check_window(before, after, cases[name][kind])
            if kind == "cold":
                validate_case(policy, name, cases[name])

    return {
        "policy": policy,
        "sessions": initial["nosia_sessions"],
        "snapshots_per_session": initial[SNAPSHOTS],
        "snapshot_bytes_per_session": initial[STORAGE],
        "clone_count": clone_count,
        "clone_seconds": clone_seconds,
        "cases": cases,
    }


def compare(reference, candidate):
    pair = (reference["policy"], candidate["policy"])
    require(
        pair
        in (("last-only", "adaptive"), ("last-only", "tail"), ("adaptive", "tail")),
        "expected last-only vs adaptive/tail, or adaptive vs tail",
    )
    model = reference["cases"]["fork"]["cold"]["model"]
    sessions = reference["sessions"]
    require(model and sessions >= 2, "invalid model or session count")
    summary = {
        "model": model,
        "sessions": sessions,
        "prompt_tokens": INPUT,
        "completion_tokens": OUTPUT,
    }
    for policy, report in zip(pair, (reference, candidate)):
        require(
            report["policy"] == policy
            and report["snapshots_per_session"] == BANKS[policy],
            f"expected {policy} results",
        )
        require(report["sessions"] == sessions, "different session counts")
        require(report["snapshot_bytes_per_session"] > 0, "missing snapshot allocation")
        require(
            report["clone_count"] == 1 and 0 < report["clone_seconds"] < math.inf,
            "expected one timed GPU clone",
        )
        cases = report["cases"]
        require(cases.keys() == {"fork", *EDITS}, "wrong set of cases")
        rows = {}
        for name, case in cases.items():
            validate_case(policy, name, case)
            warm, cold = case["warm"], case["cold"]
            other = reference["cases"][name]
            require(
                case["prompt_sha256"] == other["prompt_sha256"]
                and cold["model"] == model
                and cold["text"] == other["cold"]["text"],
                f"{name}: different prompts, models or completions between policies",
            )
            rows[name] = {
                "reused": cached(warm),
                "first_ms": warm["first_ms"],
                "total_ms": warm["total_ms"],
                "cold_first_ms": cold["first_ms"],
                "cold_total_ms": cold["total_ms"],
            }
        summary[policy] = {
            "snapshot_bytes_per_session": report["snapshot_bytes_per_session"],
            "gpu_process_mib": report.get("gpu_process_mib"),
            "clone_seconds": report["clone_seconds"],
            "cases": rows,
        }
    delta = (
        candidate["snapshot_bytes_per_session"]
        - reference["snapshot_bytes_per_session"]
    )
    require(
        delta == 0 if pair[0] == "adaptive" else delta > 0,
        "unexpected snapshot storage",
    )
    summary.update(
        extra_snapshot_bytes_per_session=delta,
        extra_snapshot_bytes_total=delta * sessions,
    )
    return summary


def process_mib(rows, requested_pid=None):
    # The benchmark assumes one local compute process. Don't attribute
    # unrelated allocations to the server if the PID is ambiguous.
    totals = {}
    try:
        for line in rows.splitlines():
            pid, mib = map(int, line.split(","))
            totals[pid] = totals.get(pid, 0) + mib
    except ValueError:
        return None
    if requested_pid is not None:
        return totals.get(requested_pid)
    return next(iter(totals.values())) if len(totals) == 1 else None


def gpu_memory(base, requested_pid=None):
    if urlsplit(base).hostname not in ("127.0.0.1", "::1", "localhost"):
        return None
    try:
        return process_mib(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
                stderr=subprocess.DEVNULL,
            ),
            requested_pid,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def self_test():
    """Run all policies on synthetic HTTP responses, without a key, GPU or server."""
    from contextlib import nullcontext
    from copy import deepcopy
    from io import BytesIO
    from threading import Event
    from types import SimpleNamespace
    from unittest import TestCase

    test = TestCase()

    def run(policy, interference=None, **overrides):
        banks = 2 if policy == "last-only" else 6
        stats = {
            "nosia_context_tokens": 524288,
            "nosia_prefix_tail_enabled": int(policy == "tail"),
            "nosia_sessions": 4,
            "nosia_prefix_snapshots_per_session": banks,
            "nosia_prefix_snapshot_bytes_per_session": banks * 100,
            "nosia_prefix_copy_seconds_count": 3,
            "nosia_prefix_copy_seconds_sum": 1.0,
            "nosia_prefill_computed_tokens_total": 123,
            "vllm:num_requests_waiting": 0,
            "vllm:num_requests_running": 0,
            **{
                f'nosia_requests_total{{outcome="{k}"}}': 0
                for k in ("completed", "cancelled", "rejected", "error")
            },
            **overrides,
        }
        calls = []
        fork = Event()

        def events(index, cached):
            def event(choices, usage=None):
                data = {"model": "fixture", "choices": choices, "usage": usage}
                return b"data: " + json.dumps(data).encode() + b"\n"

            yield event([{"text": "first", "finish_reason": None}])
            if index == 0:
                test.assertTrue(fork.wait(2), "source drained before fork")
            yield event([{"text": " text", "finish_reason": None}])
            yield event([{"text": "", "finish_reason": "length"}])
            yield event(
                [],
                {
                    "prompt_tokens": 500000,
                    "completion_tokens": 64,
                    "total_tokens": 500064,
                    "prompt_tokens_details": {"cached_tokens": cached},
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            )
            yield b"data: [DONE]\n"

        def send(url, body=None, *, timeout=None):
            if url.endswith("/metrics"):
                return BytesIO("".join(f"{k} {v}\n" for k, v in stats.items()).encode())
            if url.endswith("/tokenize"):
                return BytesIO(b'{"tokens":[1001,1002,1003]}')
            test.assertTrue(url.endswith("/completions"))
            test.assertTrue(body["stream_options"]["include_usage"])
            test.assertTrue(body["ignore_eos"])
            test.assertEqual(body["max_tokens"], 64)
            test.assertEqual(len(body["prompt"]), 500000)
            i = len(calls)
            calls.append((body["prompt"], body["cache_salt"]))
            stats['nosia_requests_total{outcome="completed"}'] += 1
            cached = 0
            if i == 1:
                fork.set()
                stats["nosia_prefix_copy_seconds_count"] += 1
                stats["nosia_prefix_copy_seconds_sum"] += 0.125
                if interference:
                    stats[interference] += 1
                cached = 500000
            if banks == 6 and i in (2, 3):
                cached = (197 if i == 2 else 99) * 2048
                if policy == "tail":
                    cached = (213 if i == 2 else 122) * 2048
            stats["nosia_prefill_computed_tokens_total"] += 500000 - cached
            return nullcontext(events(i, cached))

        http = SimpleNamespace(BASE="http://offline/v1", send=send)
        report = benchmark(http, policy)
        test.assertEqual(len(calls), 8)
        test.assertEqual(calls[0], calls[1])
        prompts, salts = zip(*calls)
        test.assertEqual(len(set(salts[:5])), 1)
        test.assertEqual(len(set(salts)), 4)
        for i, index in enumerate((450000, 250000, 50000), 2):
            test.assertEqual(prompts[i], prompts[9 - i])
            test.assertNotEqual(prompts[i][index], prompts[0][index])
            test.assertEqual(prompts[i][:index], prompts[0][:index])
            test.assertEqual(prompts[i][index + 1 :], prompts[0][index + 1 :])
        test.assertEqual(report["clone_seconds"], 0.125)
        test.assertEqual(report["cases"]["fork"]["cold"]["text"], "first text")
        report["gpu_process_mib"] = None
        return json.loads(json.dumps(report))

    last, adaptive = run("last-only"), run("adaptive")
    tail = run("tail")
    test.assertEqual(compare(adaptive, tail)["extra_snapshot_bytes_per_session"], 0)
    test.assertEqual(compare(last, tail)["tail"]["cases"]["90%"]["reused"], 436_224)
    with test.assertRaises(ValueError):
        run("adaptive", nosia_prefix_tail_enabled=1)
    with test.assertRaises(ValueError):
        run("tail", nosia_prefix_tail_enabled=0)
    summary = compare(last, adaptive)
    test.assertEqual(summary["extra_snapshot_bytes_per_session"], 400)
    test.assertEqual(summary["extra_snapshot_bytes_total"], 1600)
    test.assertEqual(process_mib("77, 1200\n77, 800\n"), 2000)
    test.assertEqual(process_mib("77, 1200\n88, 400\n", 77), 1200)
    test.assertIsNone(process_mib("88, 400\n", 77))
    for rows in ("", "77, [N/A]\n", "77, 100\n88, 120\n"):
        test.assertIsNone(process_mib(rows))
    for counter in (
        'nosia_requests_total{outcome="completed"}',
        'nosia_requests_total{outcome="cancelled"}',
        "nosia_prefill_computed_tokens_total",
        "nosia_prefix_copy_seconds_count",
        "vllm:num_requests_waiting",
    ):
        with test.assertRaises(ValueError, msg=counter):
            run("adaptive", interference=counter)
    with test.assertRaises(ValueError):
        run("adaptive", **{"vllm:num_requests_running": 1})
    with test.assertRaises(ValueError):
        run("adaptive", nosia_prefix_snapshots_per_session=2)
    with test.assertRaises(ValueError):
        compare(last, last)
    for path, value in (
        ("clone_seconds", 0),
        ("clone_count", 0),
        ("snapshot_bytes_per_session", 0),
        ("sessions", 2),
        ("cases.fork.warm.text", "wrong"),
        ("cases.fork.warm.usage.prompt_tokens_details.cached_tokens", 0),
        ("cases.10%.prompt_sha256", "different"),
        ("cases.10%.cold.usage.prompt_tokens_details.cached_tokens", 2048),
        ("cases.50%.warm.usage.prompt_tokens_details.cached_tokens", 2049),
        ("cases.90%.warm.usage.prompt_tokens_details.cached_tokens", 2048),
        ("cases.10%.warm.usage.prompt_tokens_details.cached_tokens", 2048),
        ("cases.50%.warm.usage.prompt_tokens_details.cached_tokens", 251904),
        ("cases.90%.cold.usage.completion_tokens", 63),
        ("cases.90%.cold.usage.total_tokens", 1),
        ("cases.90%.warm.usage.completion_tokens_details.reasoning_tokens", 1),
    ):
        invalid = deepcopy(adaptive)
        target = invalid
        *keys, field = path.split(".")
        for key in keys:
            target = target[key]
        target[field] = value
        with test.assertRaises(ValueError, msg=path):
            compare(last, invalid)
    for content in ("", " ", "different from last-only"):
        left, right = deepcopy((last, adaptive))
        for row in ("warm", "cold"):
            right["cases"]["50%"][row]["text"] = content
            if not content.strip():
                left["cases"]["50%"][row]["text"] = content
        with test.assertRaises(ValueError):
            compare(left, right)
    print("prefix_bench self-test passed")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--policy", choices=BANKS, help="run on the matching server")
    mode.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("REFERENCE", "CANDIDATE"),
        help="validate and compare two JSON files offline",
    )
    mode.add_argument(
        "--self-test", action="store_true", help="run offline validation tests"
    )
    parser.add_argument("--output", type=Path, help="also save JSON to a new file")
    parser.add_argument("--gpu-pid", type=int, help="server PID on the GPU host")
    args = parser.parse_args()
    if args.self_test:
        if args.output:
            parser.error("--self-test does not write results")
        return self_test()
    if args.output and args.output.exists():
        parser.error(f"{args.output} already exists")
    if args.compare:
        result = compare(*(json.loads(path.read_text()) for path in args.compare))
    else:
        # Offline modes never load credentials or query the GPU.
        import nano_http

        result = benchmark(nano_http, args.policy, verbose=True)
        result["gpu_process_mib"] = gpu_memory(nano_http.BASE, args.gpu_pid)
    data = json.dumps(result, indent=2, allow_nan=False)
    print(data)
    if args.output:
        with args.output.open("x") as out:
            print(data, file=out)


if __name__ == "__main__":
    main()
