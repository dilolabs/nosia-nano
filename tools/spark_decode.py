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
ROW_PROFILES = {"fast": FAST, "rows": FAST + ("GB10_EXPERT_ROWS",)}
MTP3 = {case: ("mtp3", prompt) for case, (_, prompt) in CASES.items() if case != "target"}


def validate(rows, reference, cases):
    if len(rows) != len(cases) * (1 + REPEATS):
        raise ValueError("incomplete batch")
    for case, row in zip(list(cases) * (1 + REPEATS), rows):
        check_result(row, cases[case][0], case, reference)
        if row["mode"] == "mtp3":
            depths = row["depths"]
            if (len(depths) < 4 or any(type(n) is not int or n < 0 for n in depths)
                    or depths[0] or not depths[3] or any(depths[4:])
                    or sum(depths) != row["rounds"]
                    or sum(i * n for i, n in enumerate(depths)) != row["proposed"]):
                raise ValueError(f"{case}: inconsistent mtp3 depths")
        seconds = row["total_s"] - row["first_token_s"]
        if seconds <= 0 or not math.isclose((TOKENS - 1) / seconds, row["decode_tok_s"]):
            raise ValueError(f"{case}: inconsistent decode interval")
        if not 0 <= row["accepted"] <= min(row["proposed"], TOKENS - 1):
            raise ValueError(f"{case}: inconsistent MTP counters")
    if "target" in cases and reference["target"][1] != reference["tide"][1]:
        raise ValueError("greedy target and MTP continuations differ")
    return {case: rows[len(cases) + i::len(cases)] for i, case in enumerate(cases)}


def report(runs, profiles):
    baseline = next(iter(profiles))
    gains = {name: [] for name in profiles}
    lines = ["# Spark decode comparison", "",
             "Greedy IDs and draft counts matched within each workload. "
             + ("The target and MTP tide outputs also matched." if baseline == "stock"
                else "Both profiles used fixed `mtp3`. Changes and savings compare with **fast**."), "",
             "Each pass shows median decode tok/s after warmup. Savings use the median "
             "time for all 128 tokens including prefill. Positive values are faster.", "",
             "| Case | Profile | Pass 1 | Pass 2 | Change | Saved ms | First token ms | Drafts accepted / proposed |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for case in runs[0][1]:
        rates = {}
        times = {}
        for profile in profiles:
            samples = [batch[case] for name, batch in runs if name == profile]
            passes = [median(r["decode_tok_s"] for r in series) for series in samples]
            if profile == baseline:
                control = passes
            if case != "target":
                gains[profile].extend(v / ref - 1 for v, ref in zip(passes, control))
            rows = samples[0] + samples[1]
            rates[profile] = median(r["decode_tok_s"] for r in rows)
            times[profile] = median(r["total_s"] for r in rows)
            gain = rates[profile] / rates[baseline] - 1
            first = median(r["first_token_s"] for r in rows)
            lines.append(
                f"| {case} | {profile} | {passes[0]:.2f} | {passes[1]:.2f} | {gain:+.2%} | "
                f"{(times[baseline]-times[profile])*1000:+.1f} | {first*1000:.1f} | "
                f"{rows[0]['accepted']} / {rows[0]['proposed']} |"
            )
        if "reuse" in profiles:
            lines.append(f"| {case} | reuse vs fast | | | {rates['reuse']/rates['fast']-1:+.2%} | "
                         f"{(times['fast']-times['reuse'])*1000:+.1f} | | |")
    if "reuse" in profiles:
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
    for name, flags in profiles.items():
        lines.append(f"- {name} " + (" ".join(f"`NANO_{k}=1`" for k in flags) or "(defaults)"))
    return "\n".join(lines) + "\n"


def trace_summary(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""
            SELECT CASE WHEN s.value IN ('project', 'expert_mv', 'expert_two_rows') AND instr(d.value, '>(') > 0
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


def trace(engine, model, out, expert_rows):
    out.mkdir(parents=True)
    mode = "mtp3" if expert_rows else "fp4"
    profiles = ROW_PROFILES if expert_rows else {k: PROFILES[k] for k in ("stock", "fast", "reuse")}
    request = json.dumps(dict(mode=mode, prompt=TIDE, max_tokens=TOKENS, temperature=0)) + "\n"
    lines = [f"# {mode} graph kernels", "", "Shares use summed kernel time, including overlap."]
    reference = {}
    for name, flags in profiles.items():
        path = out / name
        cmd = ["nsys", "profile", "--trace=cuda", "--sample=none", "--cuda-graph-trace=node",
               "-o", path, engine.resolve(), model, "batch"]
        result = subprocess.run(cmd, check=True, input=request, text=True,
                                stdout=subprocess.PIPE, env=environment(flags))
        outputs = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        if len(outputs) != 1:
            raise ValueError(f"{name}: expected one profiled response")
        check_result(outputs[0], mode, "tide", reference)
        db = path.with_suffix(".sqlite")
        subprocess.run(["nsys", "export", "--type=sqlite", "-o", db,
                        path.with_suffix(".nsys-rep")], check=True)
        lines += ["", f"## {name}", "", "| Kernel | Launches | ms | Share |", "|---|---:|---:|---:|"]
        lines.extend(trace_summary(db))
    (out / "kernels.md").write_text("\n".join(lines) + "\n")


def environment(flags):
    env = {k: v for k, v in os.environ.items() if not k.startswith("NANO_")}
    return env | {"NANO_" + k: "1" for k in flags}


def compare(engine, model, out, expert_rows):
    cases, profiles = (MTP3, ROW_PROFILES) if expert_rows else (CASES, PROFILES)
    order = list(profiles) + list(reversed(profiles))
    out.mkdir(parents=True)
    digest = hashlib.sha256(engine.read_bytes()).hexdigest()
    requests = "".join(
        json.dumps(dict(mode=mode, prompt=prompt, max_tokens=TOKENS, temperature=0)) + "\n"
        for mode, prompt in list(cases.values()) * (1 + REPEATS)
    )
    (out / "requests.jsonl").write_text(requests)
    reference, runs = {}, []
    for i, name in enumerate(order, 1):
        print(f"Process {i}/{len(order)} — {name}", flush=True)
        if hashlib.sha256(engine.read_bytes()).hexdigest() != digest:
            raise ValueError("engine binary changed during comparison")
        path = out / f"{i:02}-{name}"
        with path.with_suffix(".log").open("w") as log, path.with_suffix(".jsonl").open("w") as data:
            subprocess.run([engine.resolve(), model, "batch"], check=True, input=requests,
                           text=True, env=environment(profiles[name]), stdout=data, stderr=log)
        log = path.with_suffix(".log").read_text()
        if (("shared expert weights enabled" in log) != (name == "reuse")
                or ("two output rows per expert warp enabled" in log) != (name == "rows")):
            raise ValueError(f"{name}: unexpected expert kernel configuration")
        rows = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
        runs.append((name, validate(rows, reference, cases)))
    summary = report(runs, profiles) + f"\nEngine SHA-256 `{digest}`\n"
    (out / "report.md").write_text(summary)
    print(summary)


def self_test():
    rows = [dict(mode=mode, prompt_tokens=2117, token_ids=[5] * TOKENS, accepted=0,
                 proposed=0, first_token_s=1, total_s=3.54, prompt_tok_s=2117, decode_tok_s=50)
            for mode, _ in list(CASES.values()) * (1 + REPEATS)]
    ref = {}
    base = validate(rows, ref, CASES)
    fast = validate([dict(r, total_s=1 + 127/55, decode_tok_s=55) for r in rows], ref, CASES)
    order = list(PROFILES) + list(reversed(PROFILES))
    result = report([(name, fast if name == "reuse" else base) for name in order], PROFILES)
    assert "tide | reuse vs fast | | | +10.00%" in result
    assert "**reuse** cleared 5%" in result
    assert "No candidate cleared" in report([(name, base) for name in order], PROFILES)
    for change in ({"token_ids": [6] * TOKENS}, {"total_s": 1}, {"accepted": 1}):
        try:
            validate(rows[:-1] + [dict(rows[-1], **change)], ref, CASES)
        except ValueError:
            continue
        raise AssertionError("invalid result accepted")
    fixed = [dict(rows[0], mode="mtp3", depths=[0, 0, 1, 31, 0, 0], rounds=32,
                  proposed=95, accepted=95) for _ in range(len(MTP3) * (1 + REPEATS))]
    ref = {}
    base = validate(fixed, ref, MTP3)
    faster = validate([dict(r, total_s=1 + 127/55, decode_tok_s=55) for r in fixed], ref, MTP3)
    runs = [("fast", base), ("rows", faster)]
    assert "**rows** cleared 5%" in report(runs + runs[::-1], ROW_PROFILES)
    fixed[0]["depths"] = [0, 1, 0, 30, 1, 0]
    try:
        validate(fixed, ref, MTP3)
    except ValueError:
        pass
    else:
        raise AssertionError("draft above three accepted")
    print("Spark decode comparison self-test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--expert-rows", action="store_true", help="compare expert warps at fixed mtp3")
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
        trace(args.engine, args.model, args.output, args.expert_rows)
    else:
        compare(args.engine, args.model, args.output, args.expert_rows)
