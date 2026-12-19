#!/usr/bin/env python3
"""Compare ordinary and programmatic CUDA graph edges on an idle GB10."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess

from bench_sweep import synthetic_corpus

MODES = ("fp4q8", "fp4")
ORDER = (0, 1, 1, 0)
TOKENS = 128
REPEATS = 3
TIDE = synthetic_corpus(1024) + "\nContinue this tide log for 100 more days in the same format."


def check_run(rows, log, pdl, reference):
    edges = {
        int(graph): int(n)
        for n, graph in re.findall(r"PDL edge rewrite: (\d+) edges \(solo graph (\d+)\)", log)
    }
    if pdl:
        for graph in range(1, 7):
            if not edges.get(graph):
                raise ValueError(f"no PDL edges on solo graph {graph}")
    elif edges:
        raise ValueError("unexpected PDL rewrite in baseline")
    if len(rows) != len(MODES) * (1 + REPEATS):
        raise ValueError("incomplete batch")
    for mode, row in zip(MODES * (1 + REPEATS), rows):
        check_result(row, mode, mode, reference)
    return rows[len(MODES):]


def check_result(row, mode, case, reference):
    ids = row["token_ids"]
    if (
        row["mode"] != mode or not isinstance(ids, list) or len(ids) != TOKENS
        or not all(type(i) is int and 0 <= i < 262144 for i in ids)
        or row["prompt_tokens"] <= 0
    ):
        raise ValueError(f"{case}: wrong mode or length, check for early EOS")
    for key in ("first_token_s", "prompt_tok_s", "decode_tok_s"):
        if not math.isfinite(row[key]) or row[key] <= 0:
            raise ValueError(f"{case}: invalid {key}")
    result = (row["prompt_tokens"], ids, row["accepted"], row["proposed"])
    if reference.setdefault(case, result) != result:
        raise ValueError(f"{case}: prompt length, token IDs or MTP counts changed")


def report(runs):
    lines = [
        "# Spark PDL comparison", "",
        "Greedy token IDs and draft counts matched within each mode. "
        "Rates are medians after warmup. Positive decode changes are faster.", "",
        "| Mode | Input tokens | PDL | First token (ms) | Prefill tok/s | Decode tok/s (range) | Decode change | Accepted / proposed per request |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        for pdl in (0, 1):
            rows = [r for flag, batch in runs if flag == pdl for r in batch if r["mode"] == mode]
            rates = [r["decode_tok_s"] for r in rows]
            rate = median(rates)
            if not pdl:
                base = rate
            first = median(r["first_token_s"] for r in rows) * 1000
            prefill = median(r["prompt_tok_s"] for r in rows)
            r = rows[0]
            lines.append(
                f"| {mode} | {r['prompt_tokens']} | {pdl} | {first:.1f} | {prefill:.1f} | "
                f"{rate:.2f} ({min(rates):.2f}–{max(rates):.2f}) | {rate/base-1:+.2%} | "
                f"{r['accepted']} / {r['proposed']} |"
            )
    lines.extend(["", "## Median decode tokens/s by process", "",
                  "| Process | PDL | Target only | Adaptive MTP |", "|---|---:|---:|---:|"])
    for i, (pdl, rows) in enumerate(runs, 1):
        rates = [median(r["decode_tok_s"] for r in rows if r["mode"] == m) for m in MODES]
        lines.append(f"| {i} | {pdl} | {rates[0]:.2f} | {rates[1]:.2f} |")
    return "\n".join(lines) + "\n"


def compare(engine, model, out):
    out.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("NANO_")}
    requests = "".join(
        json.dumps(dict(mode=m, prompt=TIDE, max_tokens=TOKENS, temperature=0)) + "\n"
        for m in MODES * (1 + REPEATS)
    )
    (out / "requests.jsonl").write_text(requests)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    if "GB10, 12.1," not in gpu:
        raise ValueError(f"expected GB10 with compute capability 12.1, got {gpu}")
    digest = hashlib.sha256(engine.read_bytes()).hexdigest()
    reference, runs = {}, []
    for i, pdl in enumerate(ORDER, 1):
        print(f"Process {i}/{len(ORDER)}, NANO_PDL={pdl}", flush=True)
        path = out / f"{i}-pdl{pdl}"
        with path.with_suffix(".log").open("w") as log, path.with_suffix(".jsonl").open("w") as data:
            subprocess.run(
                [engine.resolve(), model, "batch"], check=True, text=True, input=requests,
                stdout=data, stderr=log, env=dict(env, NANO_PDL=str(pdl)),
            )
        rows = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
        runs.append((pdl, check_run(rows, path.with_suffix(".log").read_text(), pdl, reference)))
    summary = report(runs) + f"\nGPU and driver `{gpu}`  \nEngine SHA-256 `{digest}`\n"
    (out / "report.md").write_text(summary)
    print(summary)


def self_test():
    rows = [dict(mode=m, prompt_tokens=2048, token_ids=[1] * TOKENS, accepted=0, proposed=0,
                 first_token_s=1, prompt_tok_s=2048, decode_tok_s=50)
            for m in MODES * (1 + REPEATS)]
    log = "\n".join(f"PDL edge rewrite: 5 edges (solo graph {g})" for g in range(1, 7))
    ref = {}
    base = check_run(rows, "", 0, ref)
    trial = check_run([dict(r, decode_tok_s=55) for r in rows], log, 1, ref)
    assert len(base) == len(trial) == REPEATS * len(MODES)
    assert "+10.00%" in report([(0, base), (1, trial)])
    for trace, change in [("", {}), (log, {"token_ids": [2] * TOKENS}),
                          (log, {"decode_tok_s": math.nan})]:
        try:
            check_run(rows[:-1] + [dict(rows[-1], **change)], trace, 1, ref)
        except ValueError:
            continue
        raise AssertionError("invalid run accepted")
    print("Spark PDL comparison self-test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--engine", type=Path, default=Path("target/release/nosia-nano"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif not args.model or not args.output:
        parser.error("--model and --output are required")
    else:
        compare(args.engine, args.model, args.output)
