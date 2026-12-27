"""Compare one 7.4 optimization at a time on an isolated local server."""

import argparse
import hashlib
import json
import statistics
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

from advanced import CHAT, CHAT_BODY, EXPECTED, FORMAT, SCHEMA
from nano_http import BASE, send
from performance import INT4_GROUPS, VARIANTS, is_switch, verify_defaults, verify_switches

STAGES = {
    "compile": "nosia_grammar_compile_seconds",
    "mask": "nosia_grammar_mask_seconds",
    "upload": "nosia_cuda_upload_seconds",
    "scheduler_ttft": "vllm:time_to_first_token_seconds",
}


def metrics():
    with send(BASE.removesuffix("/v1") + "/metrics", timeout=10) as response:
        values = {
            key: float(value)
            for line in response.read().decode().splitlines()
            if line and not line.startswith("#")
            for key, value in [line.rsplit(" ", 1)]
        }
    assert values["vllm:num_requests_running"] == 0
    assert values["vllm:num_requests_waiting"] == 0
    return values


def consume(lines, tool, clock=time.perf_counter):
    first = count = reason = name = None
    parts = []
    for line in lines:
        if not line.startswith(b"data: "):
            continue
        arrived = clock()
        line = line[6:].strip()
        if line == b"[DONE]":
            break
        event = json.loads(line)
        assert not event.get("error")
        if not event["choices"]:
            count = event["usage"]["completion_tokens"]
            continue
        choice = event["choices"][0]
        delta = choice["delta"]
        reason = choice.get("finish_reason") or reason
        if tool:
            for call in delta.get("tool_calls", []):
                assert call["index"] == 0
                function = call["function"]
                name = function.get("name") or name
                parts.append(function.get("arguments", ""))
        else:
            parts.append(delta.get("content") or "")
        if first is None and parts and parts[-1]:
            first = arrived
    else:
        raise ValueError("SSE ended before [DONE]")
    assert first is not None and count and count > 0
    assert reason == ("tool_calls" if tool else "stop")
    assert not tool or name == "record"
    text = "".join(parts)
    assert json.loads(text) == EXPECTED
    return text, count, first


def sample(job):
    tool, slot, salt = job
    body = {
        **CHAT_BODY,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.7,
        "seed": -71 + slot,
        "top_k": 40,
        "top_p": 0.9,
        "cache_salt": f"{salt}-{slot}",
    }
    if tool:
        function = {"name": "record", "parameters": SCHEMA, "strict": True}
        body["tools"] = [{"type": "function", "function": function}]
        body["tool_choice"] = {"type": "function", "function": {"name": "record"}}
    else:
        body["response_format"] = FORMAT
    start = time.perf_counter()
    with send(BASE + CHAT, body) as response:
        assert response.headers.get_content_type() == "text/event-stream"
        text, count, first = consume(response, tool)
    return {
        "hash": hashlib.sha256(text.encode()).hexdigest(),
        "tokens": count,
        "first_ms": (first - start) * 1000,
    }


def check_settings(mode, values):
    verify_defaults(values)
    variant = "default" if mode == "reference" else mode
    settings = {}
    for key, value in values.items():
        if is_switch(key):
            assert value == int(value)
            settings[key] = int(value)
    verify_switches("Nosia Nano 7.4.0", settings, variant)
    return settings


def run(mode, repeats):
    assert urlparse(BASE).hostname in ("127.0.0.1", "localhost", "::1")
    initial = metrics()
    settings = check_settings(mode, initial)
    cached = settings["nosia_grammar_cache_mib"] > 0
    assert initial["nosia_sessions"] >= 4
    cases = {}
    reports = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for label, width, tool in [
            ("schema", 1, False),
            ("tool", 1, True),
            ("batch", 4, False),
        ]:
            salt = uuid.uuid4().hex
            jobs = [(tool, i, salt) for i in range(width)]
            list(pool.map(sample, jobs))
            before = metrics()
            runs = cases[label] = []
            for _ in range(repeats):
                started = time.perf_counter()
                batch = list(pool.map(sample, jobs))
                elapsed = time.perf_counter() - started
                for row in batch:
                    row["elapsed"] = elapsed
                runs.append(batch)
            after = metrics()
            assert (
                check_settings(mode, before) == check_settings(mode, after) == settings
            )
            delta = {key: after[key] - before[key] for key in before}
            total = width * repeats
            assert delta['nosia_requests_total{outcome="completed"}'] == total
            assert delta["vllm:time_to_first_token_seconds_count"] == total
            assert delta["nosia_grammar_mask_seconds_count"] > 0
            assert delta["nosia_cuda_upload_seconds_count"] > 0
            if cached:
                assert delta["nosia_grammar_compile_seconds_count"] == 0
                assert delta["nosia_grammar_cache_hits_total"] == total
            else:
                assert delta["nosia_grammar_compile_seconds_count"] >= total
                assert delta["nosia_grammar_cache_hits_total"] == 0
            proposed = int(delta["vllm:spec_decode_num_draft_tokens_total"])
            accepted = int(delta["vllm:spec_decode_num_accepted_tokens_total"])
            assert (proposed > 0) == bool(settings["nosia_constrained_mtp_enabled"])
            sparse = int(delta["nosia_sparse_draft_tokens_total"])
            assert 0 <= sparse <= proposed and (sparse > 0) == bool(
                settings["nosia_sparse_draft_enabled"]
            )
            times = {
                name: {
                    "ms": delta[key + "_sum"] * 1000,
                    "count": int(delta[key + "_count"]),
                }
                for name, key in STAGES.items()
            }
            print(
                label,
                summary(runs),
                times,
                f"accepted {accepted}/{proposed}",
                flush=True,
            )
            reports[label] = {
                "stages": times,
                "proposed": proposed,
                "sparse_proposed": sparse,
                "accepted": accepted,
            }
    return {
        "mode": mode,
        "cases": cases,
        "metrics": reports,
        "context": initial["nosia_context_tokens"],
    }


def summary(runs):
    return {
        "median_first_ms": statistics.median(
            row["first_ms"] for batch in runs for row in batch
        ),
        "median_tokens_s": statistics.median(
            sum(row["tokens"] for row in batch) / batch[0]["elapsed"] for batch in runs
        ),
    }


def compare(reference, candidate):
    assert (reference["mode"] == "reference" and candidate["mode"] in VARIANTS) or (
        reference["mode"],
        candidate["mode"],
    ) in {
        ("pairs", "sparse-draft"),
        ("throughput", "throughput-sparse"),
        ("throughput-fused", "throughput-fused-sparse"),
        ("throughput", "throughput-fused"),
        ("throughput-sparse", "throughput-fused-sparse"),
        ("throughput-fused", "throughput-projected"),
        ("throughput-fused-sparse", "throughput-projected-sparse"),
        ("throughput-projected", "throughput-projected-sparse"),
        ("throughput-projected", "throughput-joined"),
        ("throughput-projected-sparse", "throughput-joined-sparse"),
        ("throughput-joined", "throughput-joined-sparse"),
        ("throughput-joined", "throughput-attention"),
        ("throughput-joined-sparse", "throughput-attention-sparse"),
        ("throughput-attention", "throughput-attention-sparse"),
        ("native-expert", "sparse-w2"),
        ("throughput-attention", "throughput-attention-w2"),
    }
    assert reference.get("context") == candidate.get("context")
    assert reference["cases"] and reference["cases"].keys() == candidate["cases"].keys()
    for name, base in reference["cases"].items():
        if VARIANTS[candidate["mode"]].get("nosia_sparse_draft_enabled"):
            metrics = candidate["metrics"][name]
            assert type(metrics["sparse_proposed"]) is int
            assert 0 < metrics["sparse_proposed"] <= metrics["proposed"]
        other = candidate["cases"][name]
        for run, trial in zip(base, other, strict=True):
            for a, b in zip(run, trial, strict=True):
                assert (a["hash"], a["tokens"]) == (b["hash"], b["tokens"]), name
        print(
            candidate["mode"],
            name,
            "identical SSE content and counts",
            summary(base),
            summary(other),
        )


def self_test():
    from performance import REQUIRED

    for mode in (
        "kernels",
        "gb10",
        "combined",
        "shared-int4",
        "gb10-int4",
        "pipeline",
        "throughput",
        "throughput-sparse",
        "fusion",
        "throughput-fused",
        "throughput-fused-sparse",
        "projections",
        "throughput-projected",
        "throughput-projected-sparse",
        "first-pair",
        "throughput-joined",
        "throughput-joined-sparse",
        "decode-attention",
        "throughput-attention",
        "throughput-attention-sparse",
        "split-mtp",
        "throughput-split-sparse",
        "tail",
        "fast-min-p",
        "precise-prefill",
        "sparse-w2",
        "throughput-attention-w2",
    ):
        trial = {**dict.fromkeys(REQUIRED, 0), **VARIANTS[mode]}
        assert check_settings(mode, trial) == trial
        for flag in (
            "nosia_gb10_kernels_enabled",
            "nosia_shared_int4_enabled",
            "nosia_gb10_pipeline_enabled",
            "nosia_gb10_fusion_enabled",
            "nosia_gb10_projections_enabled",
            "nosia_gb10_first_pair_enabled",
            "nosia_gb10_decode_attention_enabled",
            "nosia_split_mtp_enabled",
            "nosia_prefix_tail_enabled",
            "nosia_fast_min_p_enabled",
            "nosia_precise_prefill_enabled",
            "nosia_gb10_sparse_w2_enabled",
            "nosia_sparse_draft_enabled",
        ):
            for value in (1 - trial.get(flag, 0), 0.5):
                try:
                    check_settings(mode, {**trial, flag: value})
                except (ValueError, AssertionError):
                    continue
                raise AssertionError("incorrect kernel mode accepted")

    for mode in ("reference", "default", "precise-prefill"):
        flags = VARIANTS["default" if mode == "reference" else mode]
        trial = {**dict.fromkeys(REQUIRED, 0), **flags, INT4_GROUPS: 15}
        assert check_settings(mode, trial) == trial
        for groups in (5, 1):
            try:
                check_settings(mode, {**trial, INT4_GROUPS: groups})
            except ValueError:
                continue
            raise AssertionError("8-bit decode accepted")
        assert check_settings(mode, {**trial, "nosia_default_min_p": 0}) == trial
        try:
            check_settings(mode, {**trial, "nosia_default_min_p": 0.005})
        except ValueError:
            continue
        raise AssertionError("default min_p accepted")

    def frame(delta, reason=None):
        data = {"choices": [{"delta": delta, "finish_reason": reason}]}
        return b"data: " + json.dumps(data).encode()

    content = json.dumps(EXPECTED)
    lines = [
        frame({"role": "assistant"}),
        frame({"content": ""}),
        frame({"content": content}),
        frame({}, "stop"),
        b'data: {"choices":[],"usage":{"completion_tokens":12}}',
        b"data: [DONE]",
    ]
    answer, count, first = consume(lines, False, iter(range(1, 10)).__next__)
    assert first == 3 and answer == content and count == 12
    for bad in (
        lines[:-1],
        lines[:2] + lines[3:],
        [*lines[:3], frame({}, "length"), *lines[4:]],
    ):
        try:
            consume(bad, False)
        except (ValueError, AssertionError):
            continue
        raise AssertionError("incomplete or empty response accepted")
    record = {"hash": "sample", "tokens": 12, "first_ms": 3, "elapsed": 0.1}
    base = {"mode": "reference", "cases": {"schema": [[record]]}}
    candidate = {**base, "mode": "partial"}
    compare(base, candidate)
    pairs = {**base, "mode": "pairs"}
    sparse = {
        **base,
        "mode": "sparse-draft",
        "metrics": {"schema": {"sparse_proposed": 5, "proposed": 6}},
    }
    compare(pairs, sparse)
    fast = {**base, "mode": "throughput"}
    short = {**sparse, "mode": "throughput-sparse"}
    compare(fast, short)
    fused = {**base, "mode": "throughput-fused"}
    masked = {**sparse, "mode": "throughput-fused-sparse"}
    compare(fast, fused)
    compare(short, masked)
    compare(fused, masked)
    projected = {**base, "mode": "throughput-projected"}
    projected_sparse = {**sparse, "mode": "throughput-projected-sparse"}
    compare(fused, projected)
    compare(masked, projected_sparse)
    compare(projected, projected_sparse)
    joined = {**base, "mode": "throughput-joined"}
    joined_sparse = {**sparse, "mode": "throughput-joined-sparse"}
    compare(projected, joined)
    compare(projected_sparse, joined_sparse)
    compare(joined, joined_sparse)
    attention = {**base, "mode": "throughput-attention"}
    attention_sparse = {**sparse, "mode": "throughput-attention-sparse"}
    compare(joined, attention)
    compare(joined_sparse, attention_sparse)
    compare(attention, attention_sparse)
    compare({**base, "mode": "native-expert"}, {**base, "mode": "sparse-w2"})
    compare(attention, {**base, "mode": "throughput-attention-w2"})
    for wrong in (False, 0, 7):
        try:
            compare(
                fast,
                {
                    **short,
                    "metrics": {"schema": {"sparse_proposed": wrong, "proposed": 6}},
                },
            )
        except AssertionError:
            continue
        raise AssertionError("incorrect throughput metrics accepted")
    for bad in (
        candidate,
        {**sparse, "metrics": {"schema": {"sparse_proposed": 0, "proposed": 6}}},
    ):
        try:
            compare(pairs, bad)
        except AssertionError:
            continue
        raise AssertionError("incorrect sparse draft comparison accepted")
    for bad in ({**record, "hash": "different"}, {**record, "tokens": 11}):
        try:
            compare(base, {**candidate, "cases": {"schema": [[bad]]}})
        except AssertionError:
            continue
        raise AssertionError("mismatch undetected")
    print("SSE timing, truncation and equality checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument(
        "--compare", nargs=2, type=Path, metavar=("REFERENCE", "CANDIDATE")
    )
    group.add_argument(
        "--mode", choices=["reference", *sorted(VARIANTS.keys() - {"default"})]
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.compare:
        compare(*(json.loads(path.read_text()) for path in args.compare))
    else:
        if not args.output or args.output.exists() or args.repeats < 3:
            parser.error("provide a new --output path and at least three repeats")
        result = run(args.mode, args.repeats)
        with args.output.open("x") as f:
            json.dump(result, f, indent=2)
