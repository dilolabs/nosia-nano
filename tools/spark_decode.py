#!/usr/bin/env python3
"""Compare stock, isolated GB10 kernels and combined decode settings on one Spark."""

import argparse
import csv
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
NVFP4 = FAST + ("KV_CACHE=nvfp4",)
SPARSE = NVFP4 + ("GB10_SPARSE_W2",)
SPARSE_PROFILES = {"prior-sparse": SPARSE, "sparse-w2": SPARSE}
NVFP4_PROFILES = {"fast": NVFP4, **SPARSE_PROFILES}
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
    slower = []
    lines = ["# Spark decode comparison", "",
             "Greedy IDs and draft counts matched within each workload. "
             + ("The target and MTP tide outputs also matched." if baseline == "stock"
                else f"All profiles used fixed `mtp3`. Changes and savings compare with **{baseline}**."), "",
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
            if profile == "sparse-w2" and times[profile] > times[baseline]:
                slower.append(case)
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
    if profiles == NVFP4_PROFILES:
        passed = min(gains["sparse-w2"]) >= .05 and not slower
        lines += ["", f"Revised sparse W2 vs fast: **{'PASS' if passed else 'HOLD'}**. "
                  f"Full-request regressions: {', '.join(slower) or 'none'}."]
    lines += ["", "## Settings", "", "All inherited `NANO_*` settings were cleared. PDL stayed off.", ""]
    for name, flags in profiles.items():
        lines.append(f"- {name} " + (" ".join(f"`{k}={v}`" for k, v in settings(flags).items()) or "(defaults)"))
    return "\n".join(lines) + "\n"


def trace_summary(path, w2=None):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""
            SELECT CASE WHEN d.value LIKE '%sparse_w2::project(%' THEN 'sparse_w2::project'
                        WHEN s.value IN ('project', 'expert_mv', 'expert_two_rows') AND instr(d.value, '>(') > 0
                        THEN substr(d.value, 1, instr(d.value, '>('))
                        ELSE s.value END AS kernel, count(*), sum(k.end-k.start) AS ns
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
            JOIN StringIds d ON k.demangledName=d.id
            WHERE k.graphNodeId > 0 GROUP BY kernel ORDER BY ns DESC
        """).fetchall()
        if w2 is not None:
            launches, elapsed = db.execute("""
                SELECT count(*), sum(k.end-k.start)
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds m ON k.mangledName=m.id
                WHERE k.graphNodeId > 0 AND k.gridY=40 AND instr(m.value, ?)=1
            """, (W2_KERNELS[w2][0],)).fetchone()
            if not launches:
                raise ValueError(f"{path}: missing four-row W2 launches")
            prefill, prompt_ns = db.execute("""
                SELECT count(*), sum(k.end-k.start)
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds m ON k.mangledName=m.id
                WHERE instr(m.value, '_Z10grouped_mvILb1E')=1 OR instr(m.value, '_Z11grouped_fp4ILb1E')=1
            """).fetchone()
            if not prefill:
                raise ValueError(f"{path}: missing grouped W2 prefill launches")
    total = sum(ns for _, _, ns in rows)
    if not total:
        raise ValueError(f"{path}: missing graph node activities")
    lines = [f"| `{name}` | {n} | {ns/1e6:.2f} | {ns/total:.1%} |" for name, n, ns in rows[:12]]
    if w2 is not None:
        lines += ["", f"Four-row verifier W2 only: {launches} launches, {elapsed/1e6:.2f} ms "
                  f"({elapsed/launches/1e3:.2f} µs per launch).",
                  "", f"Grouped W2 prefill: {prefill} launches, {prompt_ns/1e6:.2f} ms."]
    return lines


def binary(engine, name):
    return (engine.with_name("nosia-nano-previous") if name == "prior-sparse" else engine).resolve()


def trace(engine, model, out, fixed_profiles):
    out.mkdir(parents=True)
    mode = "mtp3" if fixed_profiles else "fp4"
    profiles = fixed_profiles or {k: PROFILES[k] for k in ("stock", "fast", "reuse")}
    request = json.dumps(dict(mode=mode, prompt=TIDE, max_tokens=TOKENS, temperature=0)) + "\n"
    lines = [f"# {mode} graph kernels", "", "Shares use summed kernel time, including overlap."]
    reference = {}
    for name, flags in profiles.items():
        path = out / name
        cmd = ["nsys", "profile", "--trace=cuda", "--sample=none", "--cuda-graph-trace=node",
               "-o", path, binary(engine, name), model, "batch"]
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
        w2 = name if profiles == NVFP4_PROFILES else None
        lines.extend(trace_summary(db, w2))
    (out / "kernels.md").write_text("\n".join(lines) + "\n")


def settings(flags):
    return {"NANO_" + key: value or "1" for key, _, value in (flag.partition("=") for flag in flags)}


def environment(flags):
    env = {k: v for k, v in os.environ.items() if not k.startswith("NANO_")}
    return env | settings(flags)


def w2_budget(engine, model, out):
    budgets = {}
    for name, flags in NVFP4_PROFILES.items():
        result = subprocess.run([binary(engine, name), model, "budget"], check=True, text=True,
                                stdout=subprocess.PIPE, env=environment(flags) | {"NANO_SESSIONS": "2"})
        budgets[name] = json.loads(result.stdout)
    (out / "budgets.json").write_text(json.dumps(budgets, indent=2) + "\n")
    fast = budgets["fast"]
    if any(b != fast for b in budgets.values()):
        raise ValueError("sparse W2 changed the engine memory budget")
    if fast["sessions"] != 2 or fast["budget"]["cache_bytes"] != 2 * fast["context"] * 3312:
        raise ValueError("expected an NVFP4 cache of 3312 bytes per position per session")
    return (f"\nNVFP4 cache at {fast['context']:,} positions: "
            f"{fast['budget']['cache_bytes']//2:,} bytes per session. All two-session budgets "
            "matched (see `budgets.json`). Timing uses one session.\n")


# The native symbol also runs on the three drafts before the first full verifier.
W2_KERNELS = {"fast": ("_Z9expert_mvILb1ELb1ELb0EE", 3, "(4,40,24)"),
              **{name: ("_ZN9sparse_w27projectE", 0, "(12,40,1)") for name in SPARSE_PROFILES}}
W2_SECTORS = "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"


def w2_sectors(lines, grid):
    rows = [r for r in csv.DictReader(lines) if r["ID"]]
    if len(rows) != 28 or len({r["ID"] for r in rows}) != 28:
        raise ValueError(f"expected 28 distinct W2 launches, found {len(rows)} rows")
    if any(r.get("Grid Size", "").replace(" ", "") != grid for r in rows):
        raise ValueError(f"expected four-row W2 grid {grid}")
    if W2_SECTORS not in rows[0]:
        raise ValueError(f"missing counter {W2_SECTORS}")
    values = [float(r[W2_SECTORS].replace(",", "")) for r in rows]
    if not all(v.is_integer() and v > 0 for v in values):
        raise ValueError("invalid W2 sector counts")
    return int(sum(values))


def w2_counters(engine, model, out):
    out.mkdir(parents=True, exist_ok=True)
    request = json.dumps(dict(mode="mtp3", prompt=TIDE, max_tokens=TOKENS, temperature=0)) + "\n"
    reference = {}
    summary = ["# First four-row verifier, 28 W2 launches", "",
               "L1TEX counts 32-byte global load sectors, including cache hits. DRAM traffic is unknown.", "",
               "| Profile | Global load sectors | Change vs fast |",
               "|---|---:|---:|"]
    for name, flags in NVFP4_PROFILES.items():
        symbol, skip, grid = W2_KERNELS[name]
        path = out / name
        cmd = ["ncu", "--clock-control", "none", "--kernel-name-base", "mangled",
               "--kernel-name", "regex:^" + symbol, "--launch-skip", str(skip), "--launch-count", "28",
               "--metrics", W2_SECTORS,
               "-o", path, binary(engine, name), model, "batch"]
        result = subprocess.run(cmd, check=True, input=request, text=True,
                                stdout=subprocess.PIPE, env=environment(flags))
        outputs = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        if len(outputs) != 1:
            raise ValueError(f"{name}: expected one profiled response")
        check_result(outputs[0], "mtp3", "tide", reference)
        with path.with_suffix(".csv").open("w") as data:
            subprocess.run(["ncu", "--import", path.with_suffix(".ncu-rep"), "--page", "raw",
                            "--csv"], stdout=data, check=True)
        with path.with_suffix(".csv").open(newline="") as data:
            sectors = w2_sectors(data, grid)
        if name == "fast":
            baseline = sectors
        summary.append(f"| {name} | {sectors:,} | {sectors / baseline - 1:+.2%} |")
    (out / "report.md").write_text("\n".join(summary) + "\n")


def compare(engine, model, out, fixed_profiles):
    cases, profiles = (MTP3, fixed_profiles) if fixed_profiles else (CASES, PROFILES)
    order = list(profiles) + list(reversed(profiles))
    out.mkdir(parents=True)
    digests = {path: hashlib.sha256(path.read_bytes()).hexdigest()
               for path in {binary(engine, name) for name in profiles}}
    if profiles == NVFP4_PROFILES and len(set(digests.values())) != 2:
        raise ValueError("build nosia-nano-previous from the previous engine commit")
    budget = w2_budget(engine, model, out) if profiles == NVFP4_PROFILES else ""
    requests = "".join(
        json.dumps(dict(mode=mode, prompt=prompt, max_tokens=TOKENS, temperature=0)) + "\n"
        for mode, prompt in list(cases.values()) * (1 + REPEATS)
    )
    (out / "requests.jsonl").write_text(requests)
    reference, runs = {}, []
    for i, name in enumerate(order, 1):
        print(f"Process {i}/{len(order)} — {name}", flush=True)
        exe = binary(engine, name)
        if hashlib.sha256(exe.read_bytes()).hexdigest() != digests[exe]:
            raise ValueError("engine binary changed during comparison")
        path = out / f"{i:02}-{name}"
        with path.with_suffix(".log").open("w") as log, path.with_suffix(".jsonl").open("w") as data:
            subprocess.run([exe, model, "batch"], check=True, input=requests,
                           text=True, env=environment(profiles[name]), stdout=data, stderr=log)
        log = path.with_suffix(".log").read_text()
        if (("shared expert weights enabled" in log) != (name == "reuse")
                or ("two output rows per expert warp enabled" in log) != (name == "rows")
                or ("sparse W2 enabled" in log) != (name in SPARSE_PROFILES)):
            raise ValueError(f"{name}: unexpected expert kernel configuration")
        rows = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
        runs.append((name, validate(rows, reference, cases)))
    summary = report(runs, profiles) + budget
    for path, digest in sorted(digests.items()):
        summary += f"\n{path.name} SHA-256 `{digest}`\n"
    if profiles == NVFP4_PROFILES:
        (out / "vs-prior-sparse.md").write_text(report(runs, SPARSE_PROFILES))
    (out / "report.md").write_text(summary)
    print(summary)


def self_test():
    counters = [f"ID,Grid Size,{W2_SECTORS}", ",,sector"] + [
        f'{i},"(12, 40, 1)","1,024.000000"' for i in range(28)]
    assert w2_sectors(counters, W2_KERNELS["sparse-w2"][2]) == 28 * 1024
    try:
        w2_sectors(counters, W2_KERNELS["fast"][2])
    except ValueError:
        pass
    else:
        raise AssertionError("incorrect verifier grid accepted")
    assert all(environment(flags)["NANO_KV_CACHE"] == "nvfp4" for flags in NVFP4_PROFILES.values())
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
    runs = [("fast", base), ("prior-sparse", base), ("sparse-w2", faster)]
    assert "**PASS**" in report(runs + runs[::-1], NVFP4_PROFILES)
    assert "**sparse-w2** cleared 5%" in report(runs + runs[::-1], SPARSE_PROFILES)
    slower = validate([dict(r, first_token_s=2, total_s=2 + 127/55, decode_tok_s=55)
                       for r in fixed], ref, MTP3)
    runs[-1] = ("sparse-w2", slower)
    assert "**HOLD**" in report(runs + runs[::-1], NVFP4_PROFILES)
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
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--expert-rows", dest="profiles", action="store_const", const=ROW_PROFILES)
    experiment.add_argument("--sparse-w2", dest="profiles", action="store_const", const=NVFP4_PROFILES)
    profiler = parser.add_mutually_exclusive_group()
    profiler.add_argument("--trace", action="store_true", help="collect separate Nsight Systems MTP traces")
    profiler.add_argument("--w2-counters", action="store_true", help="profile the first mtp3 verifier with ncu")
    parser.add_argument("--engine", type=Path, default=Path("target/spark/nosia-nano"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif not args.model or not args.output:
        parser.error("--model and --output are required")
    elif args.w2_counters:
        if args.profiles == ROW_PROFILES:
            parser.error("--w2-counters is for sparse W2 only")
        w2_counters(args.engine, args.model, args.output)
    elif args.trace:
        trace(args.engine, args.model, args.output, args.profiles)
    else:
        compare(args.engine, args.model, args.output, args.profiles)
