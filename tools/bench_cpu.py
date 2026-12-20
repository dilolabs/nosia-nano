#!/usr/bin/env python3
"""Benchmark and verify Nosia Nano CPU/host optimizations (tokenizer, MaskPool,
and pipelined checkpoint weight reading) without allocating GPU memory."""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_MODEL = Path.home() / ".cache/nosia-nano/9cd610c3f4de49ebdaed5ca745acee74757713d6"
DEFAULT_BIN = Path(__file__).resolve().parent.parent / "target/release/nosia-nano"


def run_bench(binary: Path, model_dir: Path, trials: int, threads: int | None, upload_mib: int) -> dict:
    cmd = [str(binary), str(model_dir), "bench-cpu", "--trials", str(trials), "--upload-mib", str(upload_mib)]
    if threads is not None:
        cmd.extend(["--threads", str(threads)])
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(proc.stdout)


def render_markdown(report: dict) -> str:
    lines: list[str] = []
    lines.append(
        f"CPU threads detected: `{report['available_parallelism']}` | "
        f"tokenizer threads: `{report['threads']}` | trials: `{report['trials']}`"
    )
    lines.append("")

    lines.append("### 1. Multi-threaded Tekken BPE tokenizer (serial vs parallel)")
    lines.append("")
    lines.append("| Workload | Bytes | Tokens | Serial ms | Parallel ms | Speedup | Serial MB/s | Parallel MB/s | Parallel tok/s | Exact |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in report["tokenizer"]:
        lines.append(
            f"| `{row['workload']}` | {row['bytes']:,} | {row['tokens']:,} | "
            f"{row['serial_ms']:.2f} | **{row['parallel_ms']:.2f}** | **{row['speedup']:.2f}x** | "
            f"{row['serial_mb_s']:.1f} | **{row['parallel_mb_s']:.1f}** | "
            f"{row['parallel_tok_s']:,.0f} | {row['exact']} |"
        )
    lines.append("")

    lines.append("### 2. Persistent CPU MaskPool (serial vs scoped threads vs MaskPool)")
    lines.append("")
    lines.append("| Masks | Serial us | Old scoped-threads us | New MaskPool us | vs Serial | vs Scoped | Exact |")
    lines.append("|---:|---:|---:|---:|---:|---:|---|")
    for row in report["grammar_masks"]:
        lines.append(
            f"| {row['masks']} | {row['serial_us']:.1f} | {row['scoped_threads_us']:.1f} | "
            f"**{row['mask_pool_us']:.1f}** | **{row['speedup_vs_serial']:.2f}x** | "
            f"**{row['speedup_vs_scoped']:.2f}x** | {row['exact']} |"
        )
    lines.append("")

    w = report["weights"]
    lines.append("### 3. Checkpoint plan & pipelined shard reading")
    lines.append("")
    lines.append(
        f"- Parallel 4-shard `Plan::load`: **{w['plan_load_ms']:.1f} ms** "
        f"({w['total_bytes'] / (1024**3):.2f} GiB, **{w['total_tensors']:,}** tensors)"
    )
    lines.append(
        f"- 8 MiB batching: **{w['total_tensors']:,}** per-tensor reads -> "
        f"**{w['read_syscalls']:,}** coalesced `pread` syscalls across **{w['batches']:,}** batches "
        f"({w['dma_spans']:,} coalesced DMA spans)"
    )
    rb = w.get("read_bench")
    if rb:
        lines.append("")
        lines.append("| Mode | Sample MiB | Read calls | Elapsed ms | Throughput GiB/s | vs Serial | Exact |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        mib = rb["sample_bytes"] / (1024 * 1024)
        lines.append(
            f"| Serial per-tensor | {mib:.1f} | {rb['serial_calls']:,} | {rb['serial_ms']:.2f} | "
            f"{rb['serial_gib_s']:.2f} | 1.00x | {rb['exact']} |"
        )
        lines.append(
            f"| Pipelined batched (1 reader) | {mib:.1f} | {rb['batched_calls']:,} | {rb['pipelined_1r_ms']:.2f} | "
            f"{rb['pipelined_1r_gib_s']:.2f} | {rb['serial_ms'] / rb['pipelined_1r_ms']:.2f}x | {rb['exact']} |"
        )
        lines.append(
            f"| Pipelined batched (2 readers) | {mib:.1f} | {rb['batched_calls']:,} | {rb['pipelined_2r_ms']:.2f} | "
            f"{rb['pipelined_2r_gib_s']:.2f} | {rb['serial_ms'] / rb['pipelined_2r_ms']:.2f}x | {rb['exact']} |"
        )
        lines.append(
            f"| Pipelined batched (4 readers) | {mib:.1f} | {rb['batched_calls']:,} | **{rb['pipelined_4r_ms']:.2f}** | "
            f"**{rb['pipelined_4r_gib_s']:.2f}** | **{rb['speedup_4r_vs_serial']:.2f}x** | {rb['exact']} |"
        )
    return "\n".join(lines)


def assert_exact(report: dict) -> None:
    for row in report["tokenizer"]:
        if not row["exact"]:
            raise SystemExit(f"FAIL: tokenizer mismatch on {row['workload']}")
    for row in report["grammar_masks"]:
        if not row["exact"]:
            raise SystemExit(f"FAIL: grammar mask mismatch at masks={row['masks']}")
    rb = report["weights"].get("read_bench")
    if rb and not rb["exact"]:
        raise SystemExit("FAIL: weight read fingerprint mismatch")


def self_test() -> None:
    report = {
        "available_parallelism": 20,
        "threads": 8,
        "trials": 1,
        "tokenizer": [{
            "workload": "ascii_code_512k", "bytes": 10, "tokens": 3,
            "serial_ms": 1.0, "parallel_ms": 0.5, "speedup": 2.0,
            "serial_mb_s": 1.0, "parallel_mb_s": 2.0,
            "parallel_tok_s": 300.0, "exact": True,
        }],
        "grammar_masks": [{
            "masks": 4, "serial_us": 10.0, "scoped_threads_us": 9.0,
            "mask_pool_us": 5.0, "speedup_vs_serial": 2.0,
            "speedup_vs_scoped": 1.8, "exact": True,
        }],
        "weights": {
            "plan_load_ms": 1.0, "total_bytes": 1 << 30, "total_tensors": 3,
            "read_syscalls": 2, "batches": 1, "dma_spans": 2,
            "read_bench": {
                "sample_bytes": 1 << 20, "serial_calls": 4,
                "serial_ms": 2.0, "serial_gib_s": 0.5,
                "pipelined_1r_ms": 3.0, "pipelined_1r_gib_s": 0.33,
                "pipelined_2r_ms": 1.0, "pipelined_2r_gib_s": 1.0,
                "pipelined_4r_ms": 1.2, "pipelined_4r_gib_s": 0.8,
                "speedup_4r_vs_serial": 1.67, "batched_calls": 1,
                "exact": True,
            },
        },
    }
    assert_exact(report)
    markdown = render_markdown(report)
    assert "ascii_code_512k" in markdown and "Pipelined batched" in markdown
    for mutate in (
        lambda r: r["tokenizer"][0].__setitem__("exact", False),
        lambda r: r["grammar_masks"][0].__setitem__("exact", False),
        lambda r: r["weights"]["read_bench"].__setitem__("exact", False),
    ):
        bad = copy.deepcopy(report)
        mutate(bad)
        try:
            assert_exact(bad)
        except SystemExit:
            pass
        else:
            raise AssertionError("assert_exact accepted a mismatch")
    print("bench_cpu self-test: ok")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN, help="Path to nosia-nano binary")
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get("MODEL_DIR", DEFAULT_MODEL)))
    ap.add_argument("--trials", type=int, default=9)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--upload-mib", type=int, default=512)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--md-out", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0

    if not args.bin.exists():
        print(f"error: binary not found at {args.bin} (run cargo build --release --locked --features paged-context)", file=sys.stderr)
        return 2
    if not args.model_dir.exists():
        print(f"error: model dir not found at {args.model_dir}", file=sys.stderr)
        return 2

    report = run_bench(args.bin, args.model_dir, args.trials, args.threads, args.upload_mib)
    assert_exact(report)
    md = render_markdown(report)
    print(md)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
