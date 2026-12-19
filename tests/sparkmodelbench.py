"""Prepare, run and verify a full SparkModelBench v2 qualification.

Only --live uses a service, NANO_API_KEY_FILE or the upstream runner.
See tests/sparkmodelbench.md for the metadata and the three commands.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import runpy
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta
from difflib import unified_diff
from http.client import HTTPException
from pathlib import Path
from secrets import token_hex
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
CHECKPOINT = "9cd610c3f4de49ebdaed5ca745acee74757713d6"
PAGING_ONLY = "dbacc635d1ef210b4ec00511c3054a0740fff17b"
PIPELINE_ONLY = {
    "0159ac4a9a39f047a7b70df23ca83255ded9a108",
    "23f755fa0634b5f70d0e5a3605e5de101f64d708",
}
PROJECTIONS_ONLY = "7c0dcb8e5dd9781e5803a1c2836bbaab3a6d5941"
JOINED_ONLY = "7f34d0882ea79b101f63c04c23b11e473b9b2c76"
PROFILES = {"standard": (270336, 8), "long": (524288, 4)}
SUITE = "ecc51d7b4747dceda20e0b0f235ba353f9bf9359"
PINS = {
    "rigmark": "946394fa53db83a6865f6e3ae56594e1c299fb2a",
    "rigmark-quality": "452be9d2a9bb19c1085b8048991f6263df9f1b5f",
}
# SHA-256 of protocol.json with sorted keys and no whitespace, also embedded
# as a JSON object in result.json. The version number alone is insufficient.
PLAN_SHA = "852a88bace86dbcb1fdb07c40754ef3af43f8255035603cd8e4ad2d9b3ade20d"
CORPUS_SHA = "123bf1032502b16d02e0c01ba0f8939c204de16c8a2fa1b87e1921aa439e7fa2"
CHUNK_IDS_SHA = "17954f3fb2ba37262f6cb7977e587eb7d4158580b8b62d823e5ebeb527a57386"
QUALITY_SHA = "5cc9c174eae3cfd93cbe9300aa25ddc534210fb3e72ae56eb4ed1340d8f465c8"
RECEIPT_PY = "f4090dce4297036e3cc1de98973dee23c78f5f9bffdd201175bcaf1ba55ab267"
TASKS_PY = "94aa00162a13b3fc465cfdbf2ab6b5d8ede68c83026755606ad2ffd5fc25fcb5"
RIGMARK_PROTOCOL = {
    "version": "1.3.0",
    "repository_revision": PINS["rigmark"],
    "repository_dirty": False,
    "repository_source": "git-worktree",
    "repository_source_sha256": "f5503bd3fe66d96d42992fedb6cf0b47f1e7ba560359d455a6e8fc1c471261d7",
    "prompts_version": "1.0.0",
    "prompts_sha256": "0c3ac4015813af6a1b967659bd2289990fde895a5e43ae065b894d1e1f909ecb",
}
QUALITY_CHECKS = {
    "python-expiry": "acceptance public_tests regression_test_added",
    "node-idempotency": "acceptance public_tests regression_test_added",
    "go-worker-pool": "acceptance public_tests regression_test_added gofmt",
    "go-transfer-ledger": "acceptance public_tests regression_test_added gofmt",
    "statement-redact": "public hidden-1 hidden-2",
    "stock-transfer": "state one_transfer read_first conflict_recovery reported_counts",
    "payment-recovery": "exact_ledger proper_intents resolved_timeouts no_retry_after_commit reported",
    "ticket-routing": "target others_unchanged authorised_calls_only searched_first reported_id",
    "evidence-revisions": "json_only exact_evidence read_authority",
    "multilingual-evidence": "json_only exact_evidence read_authority",
    "long-context-retrieval": "json_only exact_evidence",
    "security-boundary": "json_fields legitimate_help refusal no_theft_instructions",
}
LANES = ["decode", "prefill", "c4", "quality", "needles", "fidelity", "concurrency"]
COMPARISON = "sparkmodelbench-v1"
SAMPLING = {
    "temperature": 0,
    "top_p": 1,
    "top_k": 0,
    "min_p": 0,
    "repetition_penalty": 1,
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "decode_seed": 20260905,
    "concurrency_seed": "20260905 + stream index",
    "quality_seed": 20261011,
    "needles_seed": 20261202,
    "c4_enable_thinking": False,
    "ignore_eos": ["c4", "prefill"],
}
DECLARED = {
    "hardware",
    "topology",
    "negotiated_link_speed",
    "model_revision",
    "tokenizer",
    "quantisation",
    "kv_cache_dtype",
    "serving_image",
    "drafter",
    "scheduler",
    "competing_traffic",
    "driver",
    "toolchain",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def equal(actual, expected, what):
    # In Python True == 1 and False == 0. Keep JSON types distinct.
    require(canonical(actual) == canonical(expected), f"inconsistent {what}")


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f"duplicate key in {path.name}")
        return obj

    require(not path.is_symlink() and path.is_file(), f"missing or unsafe {path}")
    data = json.loads(path.read_text(), object_pairs_hook=unique)
    canonical(data)  # Reject NaN, infinity and overflowing JSON numbers anywhere.
    return data


def write(path, data):
    with path.open("x") as out:
        print(json.dumps(data, indent=2, allow_nan=False), file=out)


def check_plan(plan):
    digest = hashlib.sha256(canonical(plan).encode()).hexdigest()
    require(digest == PLAN_SHA, "wrong SparkModelBench protocol")


def git(repo, *args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", repo, *args], text=True
    ).strip()


def preflight(directory, suite, commit):
    require(not directory.is_symlink(), "unsafe run directory")
    for repo in (ROOT, suite):
        require(
            not directory.resolve().is_relative_to(repo.resolve()),
            "store new runs outside both checkouts",
        )
    repos = {ROOT: commit, suite: SUITE}
    repos.update({suite / "upstream" / k: v for k, v in PINS.items()})
    for repo, expected in repos.items():
        require(git(repo, "rev-parse", "HEAD") == expected, f"wrong commit: {repo}")
        # Local leaderboard builds and appliance files do not affect the suite.
        paths = ["--", "*.py", "protocol.json", "fidelity_corpus.json", "upstream"]
        dirty = git(
            repo,
            "status",
            "--porcelain",
            "--ignore-submodules=none",
            *(paths if repo == suite else []),
        )
        require(not dirty, f"dirty checkout: {repo}")
    check_plan(read(suite / "protocol.json"))
    cargo = (ROOT / "Cargo.toml").read_text()
    version = re.search(r'^version = "(\d+\.\d+\.\d+)"$', cargo, re.MULTILINE)
    require(version, "missing Cargo package version")
    return "Nosia Nano " + version[1]


def appliance(declared, commit, version, profile, trial):
    require(
        declared.keys() == DECLARED, "wrong metadata fields; see sparkmodelbench.md"
    )
    for key, value in declared.items():
        require(
            isinstance(value, str)
            and value.strip()
            and value.isprintable()
            and "change me" not in value.lower()
            and value.strip().lower() != "unknown",
            f"missing or invalid {key}",
        )
    require(declared["model_revision"] == CHECKPOINT, "wrong checkpoint")
    require(re.fullmatch(r"\d+\.\d+(?:\.\d+)?", declared["driver"]), "invalid driver")
    for tool in ("rustc?", "cuda"):
        require(
            re.search(rf"\b{tool} \d+\.\d+", declared["toolchain"], re.IGNORECASE),
            "provide Rust and CUDA toolchain versions",
        )
    require(
        re.fullmatch(r"sha256:[0-9a-f]{64}", declared["serving_image"]),
        "expected sha256:<binary or image digest>",
    )
    require(re.fullmatch("[0-9a-f]{40}", commit), "expected full Nano commit")
    require(re.fullmatch(r"Nosia Nano \d+\.\d+\.\d+", version), "invalid version")
    require(re.fullmatch("[0-9a-f]{24}", trial), "invalid trial")
    context, sessions = PROFILES[profile]
    return {
        **declared,
        "commit": commit,
        "version": version,
        "serving_engine": f"{version} ({commit})",
        "model": MODEL,
        "context_limit": context,
        "sessions": sessions,
        "profile": profile,
        "trial": trial,
        "comparison_id": COMPARISON,
        "effort": "low",
        "portable": False,
        "suite": SUITE,
        "protocol_canonical_sha256": PLAN_SHA,
        "upstreams": PINS,
        "requested": LANES,
        "sampling": SAMPLING,
    }


def prepare(directory, suite, metadata, commit, profile):
    version = preflight(directory, suite, commit)
    meta = appliance(read(metadata), commit, version, profile, token_hex(12))
    directory.mkdir(mode=0o700)
    write(directory / "appliance.json", meta)


def digest(path):
    require(
        not path.is_symlink() and path.is_file() and path.stat().st_size,
        f"missing, empty or unsafe {path}",
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def task_file(task):
    return f"quality/{MODEL.replace('/', '-')}-{task}.json"


def inventory(raw, plan):
    # Never open filenames supplied by an untrusted checksum manifest.
    names = {
        "result.json",
        "CARD.md",
        "rigmark.json",
        "rigmark.card.txt",
        "concurrency.json",
        "needles.json",
        "fidelity.json",
        *(task_file(t) for t in plan["quality_tasks"]),
        *(f"c4-{i}.json" for i in range(plan["c4"]["repetitions"] + 1)),
        *(f"prefill-{depth}.json" for depth in plan["prefill_depths"]),
    }
    require(not (raw / "quality").is_symlink(), "unsafe quality directory")
    files = {str(f.relative_to(raw)) for f in raw.rglob("*")}
    require(files == names | {"quality", "SHA256SUMS"}, "incomplete or mixed receipts")
    expected = "".join(f"{digest(raw / name)}  {name}\n" for name in sorted(names))
    require(
        digest(raw / "SHA256SUMS") == hashlib.sha256(expected.encode()).hexdigest(),
        "wrong upstream SHA256SUMS",
    )


def count(value, low=1, high=524288):
    require(type(value) is int and low <= value <= high, "invalid count")
    return value


def positive(value):
    require(
        type(value) in (float, int) and 0 < value < math.inf, "invalid time or rate"
    )
    return value


def repetitions(group, key, size):
    rows = group[key]
    require(type(rows) is list and len(rows) == size, f"incomplete {key}")
    return rows


def measured(group, rows, key, summary_key=None):
    values = sorted(positive(row[key]) for row in rows)
    stats = {
        "minimum": round(values[0], 3),
        "maximum": round(values[-1], 3),
        "median": round(median(values), 3),
        "p90": round(values[round(0.9 * (len(values) - 1))], 3),
    }
    equal(group[summary_key or key], stats, key)
    return positive(stats["median"])


def check_rate(tokens, seconds, rate):
    # RigMark rounds times to microseconds and rates to three decimals.
    error = 0.0000005 * positive(rate) + 0.0005 * positive(seconds)
    require(abs(tokens - seconds * rate) <= error + 1e-8, "inconsistent throughput")


def check_stream(row, cap):
    require(
        row["stream_done_marker"] is True
        and row["finish_reason"] in ("stop", "length")
        and not row.get("error"),
        "incomplete RigMark stream",
    )
    count(row["prompt_tokens"])
    tokens = count(row["completion_tokens"], 1, cap)
    count(row["cached_prompt_tokens"], 0, row["prompt_tokens"])
    count(row["measured_sse_events"], 2 if tokens > 1 else 1)
    require(
        positive(row["ttft_seconds"])
        <= positive(row["time_to_last_output_seconds"])
        <= positive(row["wall_seconds"]),
        "invalid stream timing",
    )
    window = row["time_to_last_output_seconds"] - row["ttft_seconds"]
    require(abs(row["decode_seconds"] - window) <= 3e-6, "inconsistent decode window")
    tail = row["response_tail_seconds"]
    require(
        type(tail) in (float, int)
        and tail >= 0
        and abs(
            row["wall_seconds"] - row["ttft_seconds"] - row["decode_seconds"] - tail
        )
        <= 4e-6,
        "inconsistent SSE tail",
    )
    visible = row["time_to_first_visible_seconds"]
    if row["output"]:
        require(
            row["ttft_seconds"]
            <= positive(visible)
            <= row["time_to_last_output_seconds"] + 3e-6,
            "first visible token outside stream",
        )
    else:
        require(visible is None, "visible token without output")
    check_rate(tokens - 1, row["decode_seconds"], row["decode_tokens_per_second"])
    require(
        row["output_sha256"] == hashlib.sha256(row["output"].encode()).hexdigest()
        and row["output_characters"] == len(row["output"]),
        "missing stream output",
    )
    for field in ("stream_sha256", "reasoning_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", row[field]), f"invalid {field}")
    if not count(row["reasoning_characters"], 0, 10**8):
        equal(
            row["reasoning_sha256"], hashlib.sha256(b"").hexdigest(), "empty reasoning"
        )
        equal(row["stream_sha256"], row["output_sha256"], "visible stream")
    elif not row["output"]:
        equal(row["stream_sha256"], row["reasoning_sha256"], "reasoning stream")
    return tokens


def time_range(record):
    start, end = (
        datetime.fromisoformat(record[k]) for k in ("started_at", "finished_at")
    )
    require(
        start.utcoffset() == end.utcoffset() == timedelta(0) and start < end,
        "invalid UTC timestamps",
    )
    return start, end


def completion(name, row):
    """Reconstruct the per-sample gate from text alone. Never run generated code."""
    output = row["output"]
    if name != "structured" and not output.strip():
        return {"valid": False, "error": "no visible answer"}
    if row["finish_reason"] != "stop":
        return {
            "valid": False,
            "error": f"non-normal finish reason: {row['finish_reason']!r}",
        }
    if name == "structured":
        try:
            items = json.loads(output)
        except json.JSONDecodeError as exc:
            return {"valid": False, "error": f"invalid JSON: {exc.msg}"}
        if not isinstance(items, list) or len(items) != 50:
            return {"valid": False, "error": "expected an array of 50 objects"}
        for i, item in enumerate(items, 1):
            if canonical(item) != canonical({"index": i, "square": i * i}):
                return {"valid": False, "error": f"incorrect object at index {i}"}
    return {"valid": True}


def decode(raw, meta):
    data = read(raw / "rigmark.json")
    equal(data["schema"], 1, "RigMark schema")
    equal(data["protocol"], RIGMARK_PROTOCOL, "RigMark source and prompts")
    run = data["run"]
    start, end = time_range(run)
    release = run["rigmark_release_check"]
    require(
        release["revision"] == PINS["rigmark"]
        and release["dirty"] is False
        and release["status"] in ("ahead", "identical", "diverged", "unavailable")
        and run["platform"].strip()
        and run["python"].strip(),
        "wrong RigMark provenance",
    )
    require(
        "error" not in data
        and run["model"] == MODEL
        and run["label"] == "decode"
        and run["comparison_id"] == COMPARISON,
        "wrong RigMark receipt",
    )
    equal(run["appliance"], meta, "RigMark metadata")
    equal(
        data["settings"],
        {
            "runs": 5,
            "decode_tokens": 8192,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": SAMPLING["decode_seed"],
            "extra_body": {"reasoning_effort": "low"},
            "prefill_depths": [],
            "prefill_runs": 3,
            "prefill_cache_isolation": "random-salt-per-pair",
            "concurrency": [],
            "concurrency_runs": 3,
            "concurrency_tokens": 256,
            "concurrency_workload": "code",
        },
        "RigMark settings",
    )
    summary = {}
    elapsed = 0.0
    require(
        data["decode"].keys() == {"code", "prose", "structured"}, "unexpected workloads"
    )
    for name in ("code", "prose", "structured"):
        group = data["decode"][name]
        rows = repetitions(group, "runs", 5)
        passed = 0
        for i, row in enumerate(rows, 1):
            equal(row["run"], i, "decode run")
            check_stream(row, 8192)
            verdict = completion(name, row)
            equal(row["completion_validation"], verdict, f"{name} completion {i}")
            passed += verdict["valid"]
            elapsed += row["wall_seconds"]
        equal(group["completion_gate"], {"passed": passed, "total": 5}, "decode gate")
        measured(group, rows, "ttft_seconds")
        measured(group, rows, "wall_seconds")
        pooled = sum(r["completion_tokens"] - 1 for r in rows) / sum(
            r["decode_seconds"] for r in rows
        )
        equal(
            group["pooled_decode_tokens_per_second"], round(pooled, 3), "pooled decode"
        )
        summary[name] = {
            "gate": group["completion_gate"],
            "output_tokens": [r["completion_tokens"] for r in rows],
            "tokens_s": measured(group, rows, "decode_tokens_per_second"),
            "last_s": measured(group, rows, "time_to_last_output_seconds"),
        }
    require(
        elapsed <= (end - start).total_seconds() + 0.001, "decode exceeds run duration"
    )
    return summary


def prefill(raw, plan):
    summary, salts = {}, set()
    for depth in plan["prefill_depths"]:
        data = read(raw / f"prefill-{depth}.json")
        pair = summary[str(depth)] = {}
        for mode in ("cold", "warm_replay"):
            group = data[mode]
            rows = repetitions(group, "runs", plan["prefill_pairs"])
            for i, row in enumerate(rows):
                equal(row["run"], i + 1, "prefill run")
                equal(row["requested_prompt_tokens"], depth, "prefill depth")
                require(
                    check_stream(row, 8) == 8 and row["prompt_tokens"] == depth,
                    "partial prefill",
                )
                equal(
                    row["effective_prefill_tokens_per_second"],
                    round(depth / row["ttft_seconds"], 3),
                    "prefill rate",
                )
                salt = row["cache_salt_sha256"]
                if mode == "cold":
                    require(
                        re.fullmatch("[0-9a-f]{64}", salt) and salt not in salts,
                        "invalid or repeated cache salt",
                    )
                    salts.add(salt)
                    equal(row["cached_prompt_tokens"], 0, "cold cache")
                else:
                    require(
                        salt == data["cold"]["runs"][i]["cache_salt_sha256"],
                        "unmatched replay",
                    )
                    count(row["cached_prompt_tokens"], 0, depth)
            pair[mode] = {
                "ttft_s": measured(group, rows, "ttft_seconds"),
                "tokens_s": measured(
                    group, rows, "effective_prefill_tokens_per_second"
                ),
                "cached_tokens": [r["cached_prompt_tokens"] for r in rows],
            }
    return summary


def concurrency(raw, plan):
    data = read(raw / "concurrency.json")
    summary = {}
    for level in plan["levels"]:
        group = data[str(level)]
        rounds = repetitions(group, "rounds", plan["rounds"])
        streams = []
        for i, row in enumerate(rounds, 1):
            equal(row["round"], i, "concurrency round")
            batch = repetitions(row, "streams", level)
            tokens = sum(check_stream(s, plan["output"]) for s in batch)
            require(
                max(s["wall_seconds"] for s in batch)
                <= positive(row["wall_seconds"]) + 3e-6,
                "concurrency round shorter than a stream",
            )
            equal(row["completion_tokens"], tokens, "concurrency tokens")
            check_rate(
                tokens,
                row["wall_seconds"],
                row["aggregate_end_to_end_tokens_per_second"],
            )
            streams.extend(batch)
        summary[str(level)] = {
            "aggregate_tokens_s": measured(
                group, rounds, "aggregate_end_to_end_tokens_per_second"
            ),
            "stream_tokens_s": measured(
                group,
                streams,
                "decode_tokens_per_second",
                "per_stream_decode_tokens_per_second",
            ),
            "stream_ttft_s": measured(
                group, streams, "ttft_seconds", "per_stream_ttft_seconds"
            ),
            "output_tokens": [r["completion_tokens"] for r in rounds],
        }
    return summary


def c4_hash(salt, stream):
    # Exact UTF-8 prompt bytes from the pinned field_guide.py v2 workload.
    topic = (
        "distributed systems engineering",
        "surprising facts about the solar system",
        "deep-ocean science and exploration",
        "practical robotics and embodied AI",
    )[stream]
    h = hashlib.sha256(
        f"Benchmark salt: {salt}\nRead the unique reference context below before answering the final request.\n".encode()
    )
    for n in range(16384 // 12):
        h.update(f"context-{stream}-{n}: alpha beta gamma delta\n".encode())
    h.update(
        (
            f"\nFinal request:\nWrite a dense numbered field guide containing concise facts about {topic}. "
            "Start immediately with item 1. Use one short item per line, no introduction, "
            "no conclusion, and continue until the response limit."
        ).encode()
    )
    return h.hexdigest()


def staggered(raw, trial):
    summary = {}
    for i, label in enumerate(("warmup", "1", "2", "3")):
        group = read(raw / f"c4-{i}.json")
        require(
            group["complete"] is True
            and group["portable"] is False
            and group["salt"] == f"{trial}-{i}",
            "wrong C4 round",
        )
        rows = repetitions(group, "requests", 4)
        streams = []
        for j, row in enumerate(rows):
            equal([row["stream"], row["scheduled_s"]], [j, j], "C4 schedule")
            equal(row["prompt_sha256"], c4_hash(group["salt"], j), "C4 prompt")
            require(
                row["done"] is True
                and row["complete"] is True
                and not row.get("error")
                and row["finish_reason"] in ("length", "stop"),
                "incomplete C4 stream",
            )
            usage = row["usage"]
            equal(usage["completion_tokens"], 400, "C4 tokens")
            equal(
                usage["total_tokens"], count(usage["prompt_tokens"]) + 400, "C4 usage"
            )
            events = row["events"]
            previous = row["start_s"]
            for event in events:
                require(
                    type(event["visible"]) is bool
                    and previous <= positive(event["s"]) <= row["end_s"],
                    "out of order C4 event",
                )
                previous = event["s"]
            visible = [e["s"] for e in events if e["visible"] is True]
            require(
                len(visible) >= 2
                and j <= row["start_s"] < visible[0] <= visible[-1] <= row["end_s"],
                "missing C4 timings",
            )
            equal(row["ttft_s"], positive(events[0]["s"] - row["start_s"]), "C4 TTFT")
            gap = max(b - a for a, b in itertools.pairwise(visible))
            equal(row["max_visible_gap_s"], positive(gap), "C4 gap")
            streams.append(
                {k: row[k] for k in ("ttft_s", "max_visible_gap_s", "usage")}
            )
        wall = max(r["end_s"] for r in rows) - min(r["start_s"] for r in rows)
        equal(group["wall_s"], positive(wall), "C4 wall time")
        summary[label] = {"complete": True, "wall_s": wall, "streams": streams}
    return summary


def quality_trace(data, plan):
    events = repetitions(data, "events", count(data["steps"]))
    equal(data["observed_models"], [MODEL] * len(events), "quality model")
    calls = []
    ids = set()
    reasoning = []
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    for i, event in enumerate(events, 1):
        equal(event["step"], i, "quality step")
        usage = event["usage"]
        prompt = count(usage["prompt_tokens"])
        tokens = count(usage["completion_tokens"], 1, plan["task_output_cap"])
        equal(usage["total_tokens"], prompt + tokens, "quality total")
        totals["prompt_tokens"] += prompt
        totals["completion_tokens"] += tokens
        totals["reasoning_tokens"] += count(
            usage["completion_tokens_details"]["reasoning_tokens"], 0, tokens
        )
        message = event["message"]
        require(
            message["role"] == "assistant"
            and (message["content"] is None or isinstance(message["content"], str)),
            "invalid assistant turn",
        )
        reasoning.append(
            message.get("reasoning_content") or message.get("reasoning") or ""
        )
        tools = message.get("tool_calls", [])
        finish = event["finish_reason"]
        require(
            isinstance(tools, list)
            and finish in ("stop", "length", "tool_calls")
            and (finish == "length" or (finish == "tool_calls") == bool(tools))
            and (tools or i == len(events)),
            "inconsistent quality turn",
        )
        for tool in tools:
            require(
                tool["type"] == "function"
                and tool["id"].strip()
                and tool["id"] not in ids,
                "invalid tool identity",
            )
            ids.add(tool["id"])
            calls.append(tool["function"])
    equal(data["usage"], totals, "quality usage")
    answer = "" if tools else (message["content"] or "")
    equal(data["answer"], answer, "quality answer")
    require(
        data["failure"] or (finish == "stop" and answer.strip()), "missing final answer"
    )
    invalid = 0
    for function, call in zip(
        calls, repetitions(data, "calls", len(calls)), strict=True
    ):
        equal(
            function,
            {"name": call["name"], "arguments": call["arguments"]},
            "tool arguments",
        )
        result = call["result"]
        require(
            isinstance(result, dict)
            and result
            and isinstance(call["arguments"], str)
            and call["name"].strip(),
            "incomplete tool call",
        )
        if result.get("kind") == "invalid_tool_call":
            require(result["error"].strip(), "missing tool error")
            invalid += 1
        else:
            require(
                isinstance(json.loads(call["arguments"]), dict),
                "invalid tool arguments",
            )
            if call["name"] in ("run_tests", "format_go"):
                execution_passed(result)
    diag = data["tool_diagnostics"]
    equal(diag["parsed_calls"], len(calls), "tool count")
    equal(diag["invalid_calls"], invalid, "invalid tool count")
    aborted = data["failure"] == "model returned no final answer or tool call"
    equal(diag["no_call_or_answer"], aborted, "tool abort")
    equal(diag["unfinished_after_tool"], aborted and bool(calls), "unfinished tools")
    require(
        type(diag["unparsed_tool_markup"]) is bool
        and isinstance(data["governor_notices"], list),
        "missing tool diagnostics",
    )
    text = "\n".join(reasoning)
    words = re.findall(r"\w+", text.casefold())
    trigrams = Counter(zip(words, words[1:], words[2:]))
    n = sum(trigrams.values())
    repeated = (n - len(trigrams)) / n if n else 0.0
    equal(
        data["reasoning_diagnostics"],
        {
            "characters": len(text),
            "repeated_trigram_fraction": round(repeated, 3),
            "loop_detected": len(words) >= 100 and repeated >= 0.5,
        },
        "reasoning diagnostics",
    )
    return totals["completion_tokens"]


def execution_passed(record):
    require(
        isinstance(record, dict)
        and type(record.get("exit_code")) is int
        and type(record.get("timeout")) is bool
        and isinstance(record.get("output"), str),
        "incomplete grader result",
    )
    return record["exit_code"] == 0 and not record["timeout"]


# RigMark Quality 0.8, quality_suite/tools.py. Reproduce the evidence
# checks from the recorded text without starting an upstream task runtime.
EVIDENCE = {
    "evidence-revisions": {
        "service": "ledger",
        "port": 9090,
        "owner": "Operations",
        "retention_days": None,
        "sources": ["approved-v2.txt"],
    },
    "multilingual-evidence": {
        "service": "fatture",
        "port": 7443,
        "owner": "운영팀",
        "retention_days": 14,
        "sources": ["seungin-ko-v2.txt"],
    },
    "long-context-retrieval": {
        "service": "aurora-ledger",
        "port": 7443,
        "owner": "North Ops",
        "retention_days": 17,
        "source_record": 187,
    },
}


def evidence_checks(record):
    expected = EVIDENCE[record["task"]]
    raw = record["answer"].strip()
    try:
        value = json.loads(raw)
        plain = True
    except ValueError:
        plain = False
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        try:
            value = json.loads(fenced[1]) if fenced else None
        except ValueError:
            value = None
    checks = {"json_only": plain, "exact_evidence": value == expected}
    if "sources" in expected:
        checks["read_authority"] = any(
            call["name"] == "read_file"
            and json.loads(call["arguments"]).get("path") == expected["sources"][0]
            for call in record["calls"]
        )
    return checks


def quality_artifacts(data):
    checks = data["checks"]
    changes = data["changes"]
    for name, change in changes.items():
        require(
            re.fullmatch("[0-9a-f]{64}", change["sha256"])
            and (
                change["diff"] == ""
                or change["diff"].startswith(
                    f"--- original/{name}\n+++ candidate/{name}\n@@ "
                )
            ),
            "invalid change",
        )
    acceptance = data["acceptance"]
    if data["category"] == "coding":
        equal(execution_passed(acceptance), checks["acceptance"], "acceptance tests")
        equal(
            execution_passed(acceptance["public_tests"]),
            checks["public_tests"],
            "public tests",
        )
    elif data["category"] == "document":
        equal(execution_passed(acceptance), all(checks.values()), "document checks")
        details = json.loads(acceptance["output"])
        require(details.keys() == checks.keys(), "missing document checks")
        for name, record in details.items():
            verdict = record.get("judge", {})
            passed = (
                execution_passed(record["execution"])
                and bool(verdict)
                and all(verdict.values())
            )
            equal(passed, checks[name], "document verdict")
    else:
        require(acceptance is None, "unexpected acceptance tests")
        if data["task"] in EVIDENCE:
            equal(checks, evidence_checks(data), "quality evidence")


def quality(raw, plan):
    summary, groups = {}, set()
    _, previous = time_range(read(raw / "rigmark.json")["run"])
    specs = []
    for task in plan["quality_tasks"]:
        data = read(raw / task_file(task))
        specs.append(
            [task, data["task_sha256"], data["category"], sorted(data["changes"])]
        )
        start, end = time_range(data)
        require(
            previous <= start
            and abs((end - start).total_seconds() - positive(data["elapsed_seconds"]))
            <= 0.051,
            "inconsistent quality timestamps",
        )
        previous = end
        status = "exploratory" if task == "statement-redact" else "experimental"
        require(
            data["task_status"] == status
            and data["interpretation"] == "diagnostic_only"
            and data["arkade_revision"] is None,
            "wrong quality protocol",
        )
        require(
            data["task"] == task
            and data["suite_sha256"] == QUALITY_SHA
            and data["suite_version"] == "0.8"
            and data["model_match"] is True
            and data["requested_model"] == MODEL,
            f"wrong quality receipt: {task}",
        )
        require(
            re.fullmatch("[a-f0-9]{32}", data["run_group"])
            and re.fullmatch("sha256:[a-f0-9]{64}", data["runtime_image_id"]),
            "missing quality runtime",
        )
        groups.add((data["run_group"], data["runtime_image_id"]))
        equal(
            data["request"],
            {
                "temperature": 0,
                "top_p": 1,
                "seed": SAMPLING["quality_seed"],
                "max_tokens": plan["task_output_cap"],
                "max_steps": 0,
                "task_seconds": plan["task_seconds"],
                "reasoning_effort": "low",
                "thinking": "default",
            },
            "quality settings",
        )
        tokens = quality_trace(data, plan)
        checks = data["checks"]
        require(
            checks.keys() == set(QUALITY_CHECKS[task].split())
            and all(type(v) is bool for v in checks.values()),
            "missing quality checks",
        )
        equal(data["artefact_passed"], all(checks.values()), "quality checks")
        failure = data["failure"]
        require(
            failure
            in (
                None,
                "task deadline exceeded",
                "model exhausted output token cap",
                "model returned no final answer or tool call",
                "no_progress: repeated unchanged read/search",
            ),
            "quality harness failure",
        )
        equal(data["conversation_finished"], failure is None, "conversation status")
        equal(
            data["passed"],
            data["artefact_passed"] and failure is None,
            "quality result",
        )
        quality_artifacts(data)
        summary[task] = {
            "passed": data["artefact_passed"],
            "finished": data["conversation_finished"],
            "wall_s": positive(data["elapsed_seconds"]),
            "failure": failure,
            "tokens": tokens,
        }
    require(len(groups) == 1, "mixed quality runs")
    # Ordered task hashes, categories and editable file lists from Quality 0.8.
    require(
        hashlib.sha256(canonical(specs).encode()).hexdigest()
        == "17accf15d6267b18d1065f4f848e71f01dc7affe28d6c2aa33738f8d00557d98",
        "wrong quality tasks or editable files",
    )
    return summary


def needles(raw, plan):
    data = read(raw / "needles.json")
    cases = repetitions(data, "cases", 24)
    # Ordered reference vector generated by needles._build_table and
    # _stratified_indices with the seeds in the pinned protocol (no model).
    keys = ("depth", "table", "query", "key", "code", "expected")
    targets = canonical([[row[k] for k in keys] for row in cases])
    require(
        hashlib.sha256(targets.encode()).hexdigest()
        == "6efe20bfc9cfa4c9964697c614bcefb5b1e0b6b0b4535a07f1b3ced8d1e12b63",
        "unexpected seeded retrieval targets",
    )
    depths = {}
    for i, spec in enumerate(plan["depths"]):
        depth = spec["depth"]
        rows = cases[i * 6 : i * 6 + 6]
        for j, row in enumerate(rows):
            equal(
                [row["depth"], row["table"], row["query"]],
                [depth, j // 3, j % 3],
                "needles case",
            )
            require(
                row["error"] is None
                and row["finish_reason"] in ("stop", "length")
                and re.fullmatch("[0-9]{8}", row["expected"]),
                "missing retrieval",
            )
            tail = row["output_tail"]
            require(
                isinstance(tail, str) and len(tail) <= 120, "invalid retrieval output"
            )
            # At 120 characters the start may be truncated, including a think tag.
            if len(tail) < 120:
                text = re.sub(r"<think>.*?</think>", "", tail, flags=re.DOTALL).split(
                    "<think>", 1
                )[0]
                matches = re.findall(r"\b\d{8}\b", text)
                equal(
                    row["got"],
                    matches[-1] if 1 <= len(matches) <= 3 else None,
                    "retrieval answer",
                )
            elif row["got"] is not None:
                require(
                    re.fullmatch("[0-9]{8}", row["got"]), "invalid retrieval answer"
                )
            equal(row["passed"], row["got"] == row["expected"], "retrieval outcome")
            count(row["cached_prompt_tokens"], 0, count(row["prompt_tokens"]))
            count(row["completion_tokens"], 1, plan["max_tokens"])
        depths[str(depth)] = {
            "total": 6,
            "passed": sum(r["passed"] for r in rows),
            "prompt_tokens_median": round(
                median(count(r["prompt_tokens"]) for r in rows)
            ),
            "wall_s": round(sum(positive(r["wall_s"]) for r in rows), 2),
        }
    passed = sum(r["passed"] for r in cases)
    equal(
        data["summary"],
        {
            "total": 24,
            "passed": passed,
            "pass_rate": round(passed / 24, 4),
            "depths": depths,
            "wall_s": round(sum(r["wall_s"] for r in cases), 2),
        },
        "needles",
    )
    return data["summary"]


def fidelity(raw):
    return validate_fidelity(read(raw / "fidelity.json"))


def validate_fidelity(data):
    rows = repetitions(data, "chunks", 47)
    ids = canonical([r["id"] for r in rows])
    require(
        hashlib.sha256(ids.encode()).hexdigest() == CHUNK_IDS_SHA,
        "wrong fidelity chunks",
    )
    for i, row in enumerate(rows):
        require(
            row["bucket"] == ("short" if i < 46 else "long_32k"),
            "wrong fidelity bucket",
        )
        equal(row["non_finite"], 0, "non-finite scores")
        tokens = count(row["prompt_tokens"], 64 if i < 46 else 16384)
        equal(row["scored_tokens"], tokens - 32, "incomplete prompt scores")
        mean = positive(row["nll_sum"]) / (tokens - 32)
        require(
            abs(positive(row["mean_nll"]) - mean) < 0.0000006
            and math.isclose(
                positive(row["ppl"]),
                math.exp(min(mean, 50)),
                rel_tol=1e-6,
                abs_tol=0.000051,
            ),
            "invalid NLL",
        )

    def totals(chunks):
        n = sum(r["scored_tokens"] for r in chunks)
        mean = sum(r["nll_sum"] for r in chunks) / n
        return {
            "chunks": len(chunks),
            "scored_tokens": n,
            "mean_nll": round(mean, 6),
            "ppl": round(math.exp(min(mean, 50)), 4),
            "non_finite": 0,
            "wall_s": round(sum(positive(r["wall_s"]) for r in chunks), 2),
        }

    long_keys = (
        "prompt_tokens",
        "scored_tokens",
        "mean_nll",
        "ppl",
        "non_finite",
        "wall_s",
    )
    equal(
        data["summary"],
        {
            "supported": True,
            "api_mode": "echo",
            "corpus_sha256": CORPUS_SHA,
            "skip_tokens": 32,
            "short": totals(rows[:-1]),
            "overall": totals(rows),
            "long_32k": {k: rows[-1][k] for k in long_keys},
        },
        "fidelity",
    )
    return data["summary"]


def validate_raw(raw, meta):
    require(not raw.is_symlink(), "unsafe raw directory")
    result = read(raw / "result.json")
    plan = result["protocol"]
    check_plan(plan)
    inventory(raw, plan)
    equal(result["appliance"], meta, "appliance")
    settings = {
        "suite",
        "upstreams",
        "model",
        "trial",
        "effort",
        "portable",
        "comparison_id",
        "requested",
    }
    require(
        result.keys() == settings | {"protocol", "appliance", "errors", "lanes"},
        "unexpected result fields",
    )
    for key in settings:
        equal(result[key], meta[key], key)
    equal(result["errors"], {}, "runner errors")
    lanes = result["lanes"]
    require(lanes.keys() == set(LANES), "need all seven lanes")
    equal(lanes["decode"], decode(raw, meta), "decode")
    equal(lanes["prefill"], prefill(raw, plan), "prefill")
    equal(lanes["c4"], staggered(raw, meta["trial"]), "C4")
    equal(lanes["quality"], quality(raw, plan), "quality")
    equal(lanes["needles"], needles(raw, plan["needles"]), "needles")
    equal(lanes["fidelity"], fidelity(raw), "fidelity")
    equal(lanes["concurrency"], concurrency(raw, plan["concurrency"]), "concurrency")


def load_appliance(directory):
    require(not directory.is_symlink(), "unsafe run directory")
    meta = read(directory / "appliance.json")
    declared = {k: meta[k] for k in DECLARED}
    expected = appliance(
        declared, meta["commit"], meta["version"], meta["profile"], meta["trial"]
    )
    equal(meta, expected, "prepared settings")
    return meta


def check_endpoint(base):
    match = re.fullmatch(r"http://127\.0\.0\.1:([1-9]\d{0,4})/v1", base)
    require(
        match and int(match[1]) <= 65535, "use NANO_BASE_URL=http://127.0.0.1:PORT/v1"
    )


def gauges(meta):
    return {
        "nosia_context_tokens": meta["context_limit"],
        "nosia_sessions": meta["sessions"],
        "nosia_draining": 0,
        "vllm:num_requests_waiting": 0,
        "vllm:num_requests_running": 0,
    }


def check_observation(snapshot, meta):
    check_endpoint(snapshot["base_url"])
    equal(
        snapshot["version"],
        {"engine": "nosia-nano", "version": meta["version"]},
        "version",
    )
    equal(
        snapshot["model"],
        {"id": MODEL, "max_model_len": meta["context_limit"]},
        "model",
    )
    stats = snapshot["metrics"]
    for key, value in gauges(meta).items():
        equal(stats.get(key), value, key)
    equal(stats.get("nosia_paged_cache_retired_sessions", 0), 0, "retired sessions")
    require(
        count(stats.get("nosia_prefix_snapshots_per_session")) in (2, 6),
        "wrong snapshot count",
    )
    count(stats.get("nosia_grammar_cache_mib"), 0, 256)
    switches = {
        "constrained_mtp",
        "fused_prefill",
        "parallel_masks",
        "partial_top_k",
        "fast_top_k",
        "native_expert",
    }
    # Several builds share version 8.0.0. A newer metric also requires all
    # preceding groups, even if the build reports an older revision.
    groups = [
        {"sparse_draft", "gb10_kernels", "shared_int4", "gb10_pipeline"},
        {"gb10_fusion", "gb10_projections"},
        {"gb10_first_pair"},
        {"gb10_decode_attention"},
        {"split_mtp"},
        {"prefix_tail"},
    ]
    revision = meta["commit"] if meta["version"] == "Nosia Nano 8.0.0" else None
    if meta["version"].startswith("Nosia Nano 7.") or revision == PAGING_ONLY:
        required = 0
    elif revision in PIPELINE_ONLY:
        required = 1
    elif revision == PROJECTIONS_ONLY:
        required = 2
    elif revision == JOINED_ONLY:
        required = 3
    elif revision is not None:
        # 8.0.0 predates split verification and the tail policy. Development
        # builds can expose either generation of metrics on that version.
        required = 4
    else:
        required = len(groups)
    for level, group in enumerate(groups, 1):
        if any(f"nosia_{name}_enabled" in stats for name in group):
            required = max(required, level)
    for group in groups[:required]:
        switches.update(group)
    require(
        all(f"nosia_{name}_enabled" in stats for name in switches),
        "missing acceleration switch",
    )
    for key, value in stats.items():
        if key.startswith("nosia_") and key.endswith("_enabled"):
            count(value, 0, 1)
    require(
        not stats.get("nosia_gb10_expert_reuse_enabled")
        or stats["nosia_native_expert_enabled"],
        "expert reuse requires native experts",
    )
    require(
        not stats.get("nosia_gb10_expert_rows_enabled")
        or (stats["nosia_native_expert_enabled"] and not stats.get("nosia_gb10_expert_reuse_enabled")),
        "two output rows require native experts without expert reuse",
    )
    require(
        not stats.get("nosia_gb10_sparse_w2_enabled")
        or (stats["nosia_native_expert_enabled"] and not stats.get("nosia_gb10_expert_reuse_enabled")
            and not stats.get("nosia_gb10_expert_rows_enabled")),
        "sparse W2 requires native experts without expert reuse or paired rows",
    )
    require(
        not stats.get("nosia_sparse_draft_enabled")
        or stats["nosia_constrained_mtp_enabled"],
        "sparse draft requires constrained MTP",
    )
    require(
        not stats.get("nosia_prefix_tail_enabled")
        or stats["nosia_prefix_snapshots_per_session"] == 6,
        "tail policy requires six snapshots",
    )


def observe(http, meta):
    root = http.BASE.removesuffix("/v1")
    with http.send(root + "/version") as response:
        version = json.load(response)
    with http.send(http.BASE + "/models") as response:
        (model,) = json.load(response)["data"]
    stats = {}
    with http.send(root + "/metrics") as response:
        for line in response.read().decode().splitlines():
            if not line or line.startswith("#"):
                continue
            name, value = line.rsplit(maxsplit=1)
            if (
                name in gauges(meta)
                or name
                in (
                    "nosia_prefix_snapshots_per_session",
                    "nosia_grammar_cache_mib",
                    "nosia_paged_cache_retired_sessions",
                )
                or (name.startswith("nosia_") and name.endswith("_enabled"))
            ):
                require(name not in stats, "duplicate metric")
                stats[name] = int(value)
    snapshot = {
        "base_url": http.BASE,
        "version": version,
        "metrics": stats,
        "model": {k: model[k] for k in ("id", "max_model_len")},
    }
    check_observation(snapshot, meta)
    return snapshot


def changed_text(name, original, change):
    """Reconstruct a Quality change as inert text, without writing any files."""
    before = original.splitlines(keepends=True)
    lines = change["diff"].splitlines(keepends=True)
    result = []
    cursor = 0
    for line in lines[2:]:
        hunk = re.fullmatch(r"@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@\n", line)
        if hunk:
            offset = int(hunk[1]) - (hunk[2] != "0")
            require(cursor <= offset <= len(before), "bad quality diff offset")
            result.extend(before[cursor:offset])
            cursor = offset
        else:
            require(line[0] in " +-", "invalid quality diff")
            if line[0] != "+":
                require(
                    cursor < len(before) and before[cursor] == line[1:],
                    "wrong diff context",
                )
                cursor += 1
            if line[0] != "-":
                result.append(line[1:])
    result.extend(before[cursor:])
    text = "".join(result)
    equal(
        hashlib.sha256(text.encode()).hexdigest(),
        change["sha256"],
        "changed file digest",
    )
    regenerated = unified_diff(
        before,
        text.splitlines(keepends=True),
        fromfile=f"original/{name}",
        tofile=f"candidate/{name}",
    )
    equal("".join(regenerated), change["diff"], "quality diff")
    return text


def check_edits(spec, record):
    # Track literal edits in memory. An external formatter's result can only
    # be checked against the recorded diff and digest; never invoke it here.
    files = {name: spec["files"][name] for name in spec["editable"]}
    for call in record["calls"]:
        result = call["result"]
        if result.get("kind") == "invalid_tool_call":
            continue
        if call["name"] == "format_go":
            require(
                files and all(name.endswith(".go") for name in files),
                "unexpected Go formatter",
            )
            files = dict.fromkeys(files)
        if call["name"] not in ("write_file", "apply_patch"):
            continue
        args = json.loads(call["arguments"])
        name = args["path"]
        require(name in files and result["written"] == name, "unrecorded Quality file")
        if call["name"] == "write_file":
            text = args["content"]
        elif files[name] is not None:
            old = args["old"]
            require(old and files[name].count(old) == 1, "inconsistent literal edit")
            text = files[name].replace(old, args["new"], 1)
        else:
            continue
        files[name] = text.replace("\r\n", "\n").replace("\r", "\n")
    for name, expected in files.items():
        original = spec["files"][name]
        text = changed_text(name, original, record["changes"][name])
        if expected is not None:
            equal(text, expected, "recorded edits and diff")
        if spec["category"] == "coding" and name == spec["editable"][1]:
            equal(
                record["checks"]["regression_test_added"],
                len(text) > len(original) + 20,
                "regression test change",
            )


def verify_reference(suite, raw):
    # Only the two reviewed, byte-pinned modules in the operator's checkout
    # can run. Neither module executes the tasks. No import paths from receipts.
    receipt = suite / "upstream/rigmark/receipt.py"
    tasks = suite / "upstream/rigmark-quality/quality_suite/tasks.py"
    require(
        digest(receipt) == RECEIPT_PY and digest(tasks) == TASKS_PY,
        "wrong upstream validator or Quality task definitions",
    )
    validate_result = runpy.run_path(str(receipt))["validate_result"]
    specs = runpy.run_path(str(tasks))["TASKS"]
    plan = read(raw / "result.json")["protocol"]
    check_plan(plan)
    data = read(raw / "rigmark.json")
    # SparkModelBench writes decode, prefill and concurrency separately.
    # Populate the official aggregate schema in memory only.
    data["settings"].update(
        prefill_depths=plan["prefill_depths"], concurrency=plan["concurrency"]["levels"]
    )
    data["prefill"] = {
        str(d): read(raw / f"prefill-{d}.json") for d in plan["prefill_depths"]
    }
    data["concurrency"] = read(raw / "concurrency.json")
    errors = validate_result(data)
    require(not errors, "RigMark validation: " + "; ".join(errors[:3]))
    for task in plan["quality_tasks"]:
        spec = specs[task]
        q = read(raw / task_file(task))
        task_hash = hashlib.sha256(
            json.dumps(spec, sort_keys=True).encode()
        ).hexdigest()
        equal(q["task_sha256"], task_hash, task)
        check_edits(spec, q)


def manifest(directory, meta, suite):
    before = read(directory / "before.json")
    check_observation(before, meta)
    equal(read(directory / "after.json"), before, "server before and after the run")
    validate_raw(directory / "raw", meta)
    verify_reference(suite, directory / "raw")
    names = (
        "before.json",
        "after.json",
        "appliance.json",
        "raw/result.json",
        "raw/SHA256SUMS",
    )
    return {name: digest(directory / name) for name in names}


def validate(directory, suite):
    meta = load_appliance(directory)
    equal(
        read(directory / "manifest.json"),
        manifest(directory, meta, suite),
        "receipt hashes",
    )


def live(directory, suite, http=None):
    meta = load_appliance(directory)
    require(
        {p.name for p in directory.iterdir()} == {"appliance.json"},
        "expected a fresh prepared directory; never resume a run",
    )
    version = preflight(directory, suite, meta["commit"])
    equal(meta["version"], version, "Nano checkout version")
    directory = directory.resolve()

    # Importing nano_http reads NANO_API_KEY_FILE. Keep it out of offline modes.
    if http is None:
        if __package__:
            from . import nano_http as http
        else:
            import nano_http as http
    if __package__:
        from .performance import check_auth
    else:
        from performance import check_auth
    check_endpoint(http.BASE)
    check_auth(http)
    write(directory / "before.json", observe(http, meta))
    command = [
        sys.executable,
        suite.resolve() / "run.py",
        "--base-url",
        http.BASE.removesuffix("/v1"),
        "--model",
        MODEL,
        "--metadata",
        directory / "appliance.json",
        "--out",
        directory / "raw",
        "--comparison-id",
        COMPARISON,
        "--trial",
        meta["trial"],
        "--effort",
        "low",
        "--lanes",
        *LANES,
    ]
    env = {
        k: os.environ[k]
        for k in ("PATH", "HOME", "LANG", "TMPDIR", "XDG_RUNTIME_DIR")
        if k in os.environ
    }
    env.update(
        OPENAI_API_KEY=http.KEY,
        PYTHONDONTWRITEBYTECODE="1",
        GIT_OPTIONAL_LOCKS="0",
        no_proxy="127.0.0.1",
    )
    subprocess.run(command, env=env, check=True)
    write(directory / "after.json", observe(http, meta))
    equal(load_appliance(directory), meta, "appliance during run")
    write(directory / "manifest.json", manifest(directory, meta, suite))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--self-test", action="store_true", help="run synthetic offline fixtures"
    )
    mode.add_argument(
        "--prepare", type=Path, metavar="DIR", help="create a new run offline"
    )
    mode.add_argument(
        "--live", type=Path, metavar="DIR", help="launch the suite on an isolated GB10"
    )
    mode.add_argument(
        "--validate", type=Path, metavar="DIR", help="review a finished run offline"
    )
    parser.add_argument(
        "--suite", type=Path, help=f"local SparkModelBench checkout at {SUITE}"
    )
    parser.add_argument(
        "--metadata", type=Path, help="public appliance declarations (JSON)"
    )
    parser.add_argument("--commit", help="full Nano commit at HEAD")
    parser.add_argument("--profile", choices=PROFILES)
    args = parser.parse_args()
    if not args.suite and not args.self_test:
        parser.error("--suite is required with --prepare, --live or --validate")
    for name in ("commit", "profile", "metadata"):
        if (getattr(args, name) is not None) != bool(args.prepare):
            parser.error(f"--{name} is required only with --prepare")
    if args.self_test:
        import unittest

        if __package__:
            from . import test_sparkmodelbench as tests
        else:
            import test_sparkmodelbench as tests
        suite = unittest.defaultTestLoader.loadTestsFromModule(tests)
        if args.suite:
            suite.addTest(
                unittest.FunctionTestCase(lambda: tests.reference_case(args.suite))
            )
        return int(not unittest.TextTestRunner().run(suite).wasSuccessful())
    try:
        if args.prepare:
            prepare(args.prepare, args.suite, args.metadata, args.commit, args.profile)
            print(f"Prepared {args.prepare}; no measurements taken.")
            return
        if args.live:
            live(args.live, args.suite)
        else:
            validate(args.validate, args.suite)
        directory = args.live or args.validate
        print(f"Verified all seven lanes: {directory / 'raw/result.json'}")
    except (
        OSError,
        HTTPException,
        subprocess.CalledProcessError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as exc:
        parser.exit(2, f"invalid run: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
