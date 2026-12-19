#!/usr/bin/env python3
"""Compare stock, isolated GB10 kernels and combined decode settings on one Spark."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from statistics import median
import subprocess

from spark_pdl import REPEATS, TIDE, TOKENS, check_result

CASES = {
    "target": ("fp4q8", TIDE),
    "tide": ("fp4", TIDE),
    "code": ("fp4", "Implement a streaming CSV parser in Python. Include quoted newlines, "
             "escaped quotes, error handling, and ten tests. Write the full implementation."),
    "prose": ("fp4", "Write a 1500-word field guide to coastal birds for a beginner. "
              "Give ten species their own sections with habitat, calls, and feeding behavior."),
}
FAST = ("NATIVE_EXPERT", "GB10_PROJECTIONS", "GB10_KERNELS", "SHARED_INT4",
        "GB10_PIPELINE", "GB10_FUSION", "GB10_DECODE_ATTENTION", "FUSED_PREFILL")
PROFILES = {
    "stock": (),
    "native": ("NATIVE_EXPERT",),
    "projections": ("GB10_PROJECTIONS",),
    "fast": FAST,
    "reuse": FAST + ("GB10_EXPERT_REUSE",),
}
ORDER = list(PROFILES) + list(reversed(PROFILES))


def validate(rows, reference):
    if len(rows) != len(CASES) * (1 + REPEATS):
        raise ValueError("incomplete batch")
    for case, row in zip(list(CASES) * (1 + REPEATS), rows):
        check_result(row, CASES[case][0], case, reference)
        seconds = row["total_s"] - row["first_token_s"]
        if seconds <= 0 or not math.isclose((TOKENS - 1) / seconds, row["decode_tok_s"]):
            raise ValueError(f"{case}: inconsistent decode interval")
        if not 0 <= row["accepted"] <= min(row["proposed"], TOKENS - 1):
            raise ValueError(f"{case}: inconsistent MTP counters")
    if reference["target"][1] != reference["tide"][1]:
        raise ValueError("greedy target and MTP continuations differ")
    return {case: rows[len(CASES) + i::len(CASES)] for i, case in enumerate(CASES)}


def report(runs):
    gains = {name: [] for name in PROFILES}
    lines = ["# Spark decode comparison", "",
             "Greedy IDs and draft counts matched within each workload. "
             "The target and MTP tide outputs also matched.", "",
             "Each pass shows median decode tok/s after warmup. Savings use the median "
             "time for all 128 tokens including prefill. Positive values are faster.", "",
             "| Case | Profile | Pass 1 | Pass 2 | Change | Saved ms | First token ms | Drafts accepted / proposed |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for case in CASES:
        rates = {}
        times = {}
        for profile in PROFILES:
            samples = [batch[case] for name, batch in runs if name == profile]
            passes = [median(r["decode_tok_s"] for r in series) for series in samples]
            if profile == "stock":
                stock = passes
            if case != "target":
                gains[profile].extend(v / ref - 1 for v, ref in zip(passes, stock))
            rows = samples[0] + samples[1]
            rates[profile] = median(r["decode_tok_s"] for r in rows)
            times[profile] = median(r["total_s"] for r in rows)
            gain = rates[profile] / rates["stock"] - 1
            first = median(r["first_token_s"] for r in rows)
            lines.append(
                f"| {case} | {profile} | {passes[0]:.2f} | {passes[1]:.2f} | {gain:+.2%} | "
                f"{(times['stock']-times[profile])*1000:+.1f} | {first*1000:.1f} | "
                f"{rows[0]['accepted']} / {rows[0]['proposed']} |"
            )
        lines.append(f"| {case} | reuse vs fast | | | {rates['reuse']/rates['fast']-1:+.2%} | "
                     f"{(times['fast']-times['reuse'])*1000:+.1f} | | |")
    lines += ["", "Changes and savings compare with stock unless labeled **reuse vs fast**."]
    best = max(gains, key=lambda name: min(gains[name]))
    floor = min(gains[best])
    lines += ["", "## Repeatability", "",
              "Smallest median decode change across the three MTP workloads and both passes. "
              "The 5% screen is a suggested threshold for further testing.", ""]
    lines.extend(f"- {name} {min(values):+.2%}" for name, values in gains.items())
    lines += ["", f"**{best}** cleared 5% in every comparison." if floor >= .05
              else "No candidate cleared 5% in every comparison."]
    lines += ["", "## Settings", "", "All inherited `NANO_*` settings were cleared. PDL stayed off.", ""]
    for name, flags in PROFILES.items():
        lines.append(f"- {name} " + (" ".join(f"`NANO_{k}=1`" for k in flags) or "(defaults)"))
    return "\n".join(lines) + "\n"


def trace_summary(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""
            SELECT CASE WHEN s.value IN ('project', 'expert_mv') AND instr(d.value, '>(') > 0
                        THEN substr(d.value, 1, instr(d.value, '>('))
                        ELSE s.value END AS kernel, count(*), sum(k.end-k.start) AS ns
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
            JOIN StringIds d ON k.demangledName=d.id
            WHERE k.graphNodeId > 0 GROUP BY kernel ORDER BY ns DESC
        """).fetchall()
    total = sum(ns for _, _, ns in rows)
    if not total:
        raise ValueError(f"{path}: missing graph node activities")
    return [f"| `{name}` | {n} | {ns/1e6:.2f} | {ns/total:.1%} |" for name, n, ns in rows[:12]]


def trace(engine, model, out):
    out.mkdir(parents=True)
    request = json.dumps(dict(mode="fp4", prompt=TIDE, max_tokens=TOKENS, temperature=0)) + "\n"
    lines = ["# Adaptive MTP graph kernels", "", "Shares use summed kernel time, including overlap."]
    reference = {}
    for name in ("stock", "fast", "reuse"):
        path = out / name
        cmd = ["nsys", "profile", "--trace=cuda", "--sample=none", "--cuda-graph-trace=node",
               "-o", path, engine.resolve(), model, "batch"]
        result = subprocess.run(cmd, check=True, input=request, text=True,
                                stdout=subprocess.PIPE, env=environment(name))
        outputs = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        if len(outputs) != 1:
            raise ValueError(f"{name}: expected one profiled response")
        check_result(outputs[0], "fp4", "tide", reference)
        db = path.with_suffix(".sqlite")
        subprocess.run(["nsys", "export", "--type=sqlite", "-o", db,
                        path.with_suffix(".nsys-rep")], check=True)
        lines += ["", f"## {name}", "", "| Kernel | Launches | ms | Share |", "|---|---:|---:|---:|"]
        lines.extend(trace_summary(db))
    (out / "kernels.md").write_text("\n".join(lines) + "\n")


def environment(name):
    env = {k: v for k, v in os.environ.items() if not k.startswith("NANO_")}
    return env | {"NANO_" + k: "1" for k in PROFILES[name]}


def compare(engine, model, out):
    out.mkdir(parents=True)
    digest = hashlib.sha256(engine.read_bytes()).hexdigest()
    requests = "".join(
        json.dumps(dict(mode=mode, prompt=prompt, max_tokens=TOKENS, temperature=0)) + "\n"
        for mode, prompt in list(CASES.values()) * (1 + REPEATS)
    )
    (out / "requests.jsonl").write_text(requests)
    reference, runs = {}, []
    for i, name in enumerate(ORDER, 1):
        print(f"Process {i}/{len(ORDER)} — {name}", flush=True)
        if hashlib.sha256(engine.read_bytes()).hexdigest() != digest:
            raise ValueError("engine binary changed during comparison")
        path = out / f"{i:02}-{name}"
        with path.with_suffix(".log").open("w") as log, path.with_suffix(".jsonl").open("w") as data:
            subprocess.run([engine.resolve(), model, "batch"], check=True, input=requests,
                           text=True, env=environment(name), stdout=data, stderr=log)
        enabled = "shared expert weights enabled" in path.with_suffix(".log").read_text()
        if enabled != (name == "reuse"):
            raise ValueError(f"{name}: unexpected expert reuse configuration")
        rows = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
        runs.append((name, validate(rows, reference)))
    summary = report(runs) + f"\nEngine SHA-256 `{digest}`\n"
    (out / "report.md").write_text(summary)
    print(summary)


def self_test():
    rows = [dict(mode=mode, prompt_tokens=2117, token_ids=[5] * TOKENS, accepted=0,
                 proposed=0, first_token_s=1, total_s=3.54, prompt_tok_s=2117, decode_tok_s=50)
            for mode, _ in list(CASES.values()) * (1 + REPEATS)]
    ref = {}
    base = validate(rows, ref)
    fast = validate([dict(r, total_s=1 + 127/55, decode_tok_s=55) for r in rows], ref)
    result = report([(name, fast if name == "reuse" else base) for name in ORDER])
    assert "tide | reuse vs fast | | | +10.00%" in result
    assert "**reuse** cleared 5%" in result
    assert "No candidate cleared" in report([(name, base) for name in ORDER])
    for change in ({"token_ids": [6] * TOKENS}, {"total_s": 1}, {"accepted": 1}):
        try:
            validate(rows[:-1] + [dict(rows[-1], **change)], ref)
        except ValueError:
            continue
        raise AssertionError("invalid result accepted")
    print("Spark decode comparison self-test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--trace", action="store_true", help="collect separate Nsight Systems MTP traces")
    parser.add_argument("--engine", type=Path, default=Path("target/spark/nosia-nano"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif not args.model or not args.output:
        parser.error("--model and --output are required")
    elif args.trace:
        trace(args.engine, args.model, args.output)
    else:
        compare(args.engine, args.model, args.output)
