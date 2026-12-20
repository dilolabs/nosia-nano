#!/usr/bin/env python3
"""Reusable Nsight Systems trace analyzer, kernel diff, and CLI A/B tool for GB10 CUDA tuning."""

import argparse
import json
import os
from pathlib import Path
import sqlite3
from statistics import median
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from spark_decode import CASES  # noqa: E402
from spark_pdl import TIDE  # noqa: E402

DEFAULT_WORKLOADS = [
    ("fp4_tide", "fp4", TIDE),
    ("fp4_code", "fp4", CASES["code"][1]),
    ("fp4_prose", "fp4", CASES["prose"][1]),
    ("fp4_4k", "fp4", TIDE + "\n\n" + TIDE),
    ("mtp3_tide", "mtp3", TIDE),
    ("mtp3_code", "mtp3", CASES["code"][1]),
    ("mtp3_prose", "mtp3", CASES["prose"][1]),
]

FAMILY_CASE_SQL = """
CASE
    WHEN d.value LIKE '%expert_mv<%' THEN 'expert_mv'
    WHEN d.value LIKE '%sparse_w2::project%' THEN 'sparse_w2::project'
    WHEN d.value LIKE '%mixer_decode::project%' THEN 'mixer_decode::project'
    WHEN d.value LIKE '%low::project<(bool)1%' THEN 'low::project (LM head)'
    WHEN d.value LIKE '%low::project<(bool)0%' THEN 'low::project (layers)'
    WHEN d.value LIKE '%low::shared_project%' THEN 'low::shared_project'
    WHEN d.value LIKE '%mix_nvfp4%' THEN 'mix_nvfp4'
    WHEN d.value LIKE '%score_nvfp4%' THEN 'score_nvfp4'
    WHEN d.value LIKE '%batched_bf16::apply%' THEN 'batched_bf16::apply'
    WHEN d.value LIKE '%q8::gemv%' THEN 'q8::gemv'
    WHEN d.value LIKE '%decode_stream_norm%'
      OR d.value LIKE '%norm_pair%'
      OR d.value LIKE '%void norm<%'
      OR d.value LIKE '%write_stream%'
      OR d.value LIKE '%q8::quantize%'
      OR d.value LIKE '%fused_q8::%' THEN 'norm+write+q8'
    WHEN d.value LIKE '%head_projection::score%' THEN 'head_projection::score'
    WHEN d.value LIKE '%grouped_fp4%' THEN 'grouped_fp4'
    WHEN d.value LIKE '%prompt_recurrent%' THEN 'prompt_recurrent'
    WHEN d.value LIKE '%prompt_stream%' THEN 'prompt_stream'
    WHEN d.value LIKE '%recurrent%' THEN 'recurrent'
    WHEN d.value LIKE '%matvec<%' THEN 'matvec'
    WHEN d.value LIKE '%dsa::%' THEN 'dsa::*'
    ELSE 'other'
END
"""


def open_ro_sqlite(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def request_window(db: sqlite3.Connection, request_index: int) -> tuple[int, int, int]:
    """Return (prefill_start_ns, decode_start_ns, request_end_ns) for a request.

    Each request starts with one or more non-graph `embed` launches (one per
    prefill chunk). For two-chunk prompts such as `TIDE`, pass `--embed-index 2`
    to select the second (warm) request. When `--embed-index` is omitted, the
    helper picks the last request's first embed when there are >= 2 chunks, or
    the first embed launch otherwise.
    """
    embeds = [
        r[0]
        for r in db.execute(
            """
            SELECT k.start
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds d ON k.demangledName = d.id
            WHERE d.value LIKE '%embed%' AND (k.graphNodeId IS NULL OR k.graphNodeId = 0)
            ORDER BY k.start
            """
        ).fetchall()
    ]
    if not embeds:
        raise ValueError("no non-graph embed launches found in trace")
    if request_index >= len(embeds):
        raise ValueError(
            f"embed index {request_index} out of range (trace has {len(embeds)} embed launches)"
        )
    req_start = embeds[request_index]
    row = db.execute(
        """
        SELECT min(start)
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE start >= ? AND graphNodeId > 0
        """,
        (req_start,),
    ).fetchone()
    if row is None or row[0] is None:
        raise ValueError(f"no CUDA graph decode kernels found after embed {request_index}")
    dec_start = row[0]
    next_embeds = [t for t in embeds if t > dec_start]
    if next_embeds:
        req_end = db.execute(
            "SELECT max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start < ?",
            (next_embeds[0],),
        ).fetchone()[0]
    else:
        req_end = db.execute("SELECT max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    return req_start, dec_start, req_end


def family_breakdown(
    db: sqlite3.Connection, where_sql: str, params: tuple
) -> dict[str, tuple[int, float]]:
    rows = db.execute(
        f"""
        SELECT {FAMILY_CASE_SQL} AS family, count(*), sum(k.end - k.start) / 1e6
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds d ON k.demangledName = d.id
        WHERE {where_sql}
        GROUP BY family
        """,
        params,
    ).fetchall()
    return {fam: (n, ms or 0.0) for fam, n, ms in rows}


def timeline_stats(
    db: sqlite3.Connection, dec_start: int, req_end: int, gap_threshold_us: float = 10.0
) -> dict[str, float | int]:
    intervals = db.execute(
        """
        SELECT start, end
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE start >= ? AND end <= ? AND graphNodeId > 0
        ORDER BY start
        """,
        (dec_start, req_end),
    ).fetchall()
    if not intervals:
        return {"count": 0, "wall_ms": 0.0, "busy_ms": 0.0, "idle_ms": 0.0, "gaps": 0, "gap_ms": 0.0, "max_gap_us": 0.0}
    wall_ns = max(e for _, e in intervals) - min(s for s, _ in intervals)
    busy_ns = 0
    cur_s, cur_e = intervals[0]
    thresh_ns = gap_threshold_us * 1e3
    gaps: list[float] = []
    for s, e in intervals[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            busy_ns += cur_e - cur_s
            gap = s - cur_e
            if gap > thresh_ns:
                gaps.append(gap / 1e3)
            cur_s, cur_e = s, e
    busy_ns += cur_e - cur_s
    return {
        "count": len(intervals),
        "wall_ms": wall_ns / 1e6,
        "busy_ms": busy_ns / 1e6,
        "idle_ms": (wall_ns - busy_ns) / 1e6,
        "gaps": len(gaps),
        "gap_ms": sum(gaps) / 1e3,
        "max_gap_us": max(gaps) if gaps else 0.0,
    }


def top_kernels(
    db: sqlite3.Connection, where_sql: str, params: tuple, limit: int
) -> list[tuple]:
    return db.execute(
        f"""
        SELECT d.value, k.gridX, k.gridY, k.gridZ, k.blockX, count(*),
               sum(k.end - k.start) / 1e6 AS ms,
               avg(k.end - k.start) / 1e3 AS avg_us,
               k.registersPerThread, k.staticSharedMemory
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds d ON k.demangledName = d.id
        WHERE {where_sql}
        GROUP BY d.value, k.gridX, k.gridY, k.gridZ, k.blockX
        ORDER BY ms DESC
        LIMIT ?
        """,
        (*params, limit),
    ).fetchall()


def format_summary(db: sqlite3.Connection, embed_index: int, top_n: int) -> str:
    req_start, dec_start, req_end = request_window(db, embed_index)
    lines = [
        f"Prefill span: {(dec_start - req_start) / 1e6:.2f} ms",
        f"Decode span:  {(req_end - dec_start) / 1e6:.2f} ms",
        "",
    ]

    for label, cond, params in [
        ("TOP DECODE KERNELS", "start >= ? AND end <= ? AND graphNodeId > 0", (dec_start, req_end)),
        (
            "TOP PREFILL / NON-GRAPH KERNELS",
            "start >= ? AND start < ? AND (graphNodeId IS NULL OR graphNodeId = 0)",
            (req_start, dec_start),
        ),
    ]:
        rows = top_kernels(db, cond, params, top_n)
        tot = sum(r[6] for r in rows)
        lines.append(f"=== {label} (top {top_n}) ===")
        for name, gx, gy, gz, bx, n, ms, avg_us, regs, smem in rows:
            short = name.split("(")[0]
            pct = (ms / tot * 100.0) if tot else 0.0
            lines.append(
                f"{ms:7.2f} ms ({pct:5.1f}%) | n={n:5d} | {avg_us:7.1f} us | "
                f"g=({gx},{gy},{gz}) b={bx:3d} r={regs:3d} smem={smem:5d} | {short}"
            )
        lines.append("")

    fams = family_breakdown(db, "start >= ? AND end <= ? AND graphNodeId > 0", (dec_start, req_end))
    fam_tot = sum(ms for _, ms in fams.values())
    lines.append(f"=== DECODE BY FAMILY (sum={fam_tot:.2f} ms) ===")
    for fam, (n, ms) in sorted(fams.items(), key=lambda kv: -kv[1][1]):
        pct = (ms / fam_tot * 100.0) if fam_tot else 0.0
        lines.append(f"{ms:7.2f} ms ({pct:5.1f}%) | n={n:5d} | {fam}")

    stats = timeline_stats(db, dec_start, req_end)
    lines += [
        "",
        "=== DECODE TIMELINE EFFICIENCY ===",
        f"Graph kernels: count={stats['count']}, wall={stats['wall_ms']:.2f} ms, "
        f"busy={stats['busy_ms']:.2f} ms, idle={stats['idle_ms']:.2f} ms, "
        f"gaps>10us={stats['gaps']} (sum={stats['gap_ms']:.2f} ms, max={stats['max_gap_us']:.1f} us)",
    ]
    return "\n".join(lines) + "\n"


def format_diff(
    base_db: sqlite3.Connection, opt_db: sqlite3.Connection, base_embed: int, opt_embed: int
) -> str:
    b_rs, b_ds, b_re = request_window(base_db, base_embed)
    o_rs, o_ds, o_re = request_window(opt_db, opt_embed)
    b_pre = family_breakdown(base_db, "start >= ? AND start < ?", (b_rs, b_ds))
    o_pre = family_breakdown(opt_db, "start >= ? AND start < ?", (o_rs, o_ds))
    b_dec = family_breakdown(base_db, "start >= ? AND end <= ? AND graphNodeId > 0", (b_ds, b_re))
    o_dec = family_breakdown(opt_db, "start >= ? AND end <= ? AND graphNodeId > 0", (o_ds, o_re))

    b_pw, o_pw = (b_ds - b_rs) / 1e6, (o_ds - o_rs) / 1e6
    b_dw, o_dw = (b_re - b_ds) / 1e6, (o_re - o_ds) / 1e6
    lines = [
        f"=== PREFILL WALL: base={b_pw:.2f} ms -> opt={o_pw:.2f} ms (delta={o_pw - b_pw:+.2f} ms) ==="
    ]
    for fam in sorted(set(b_pre) | set(o_pre), key=lambda k: -b_pre.get(k, (0, 0.0))[1]):
        bn, bm = b_pre.get(fam, (0, 0.0))
        on, om = o_pre.get(fam, (0, 0.0))
        if bm > 2.0 or om > 2.0:
            lines.append(
                f"  {fam:24s}: base={bm:7.2f} ms ({bn:4d}) -> opt={om:7.2f} ms ({on:4d})  delta={om - bm:+7.2f} ms"
            )
    lines += [
        "",
        f"=== DECODE WALL: base={b_dw:.2f} ms -> opt={o_dw:.2f} ms (delta={o_dw - b_dw:+.2f} ms) ===",
    ]
    for fam in sorted(set(b_dec) | set(o_dec), key=lambda k: -b_dec.get(k, (0, 0.0))[1]):
        bn, bm = b_dec.get(fam, (0, 0.0))
        on, om = o_dec.get(fam, (0, 0.0))
        if bm > 5.0 or om > 5.0:
            lines.append(
                f"  {fam:24s}: base={bm:7.2f} ms ({bn:5d}) -> opt={om:7.2f} ms ({on:5d})  delta={om - bm:+7.2f} ms"
            )
    return "\n".join(lines) + "\n"


def format_ab_table(
    base: dict[str, list[dict]], opt: dict[str, list[dict]], workloads: list[tuple[str, str, str]]
) -> tuple[str, list[dict]]:
    lines = [
        "| Workload | Base dec | Opt dec | Dec gain | Base TTFT ms | Opt TTFT ms | TTFT gain | Base tot ms | Opt tot ms | Saved ms | IDs/Drafts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    summary = []
    for name, mode, _ in workloads:
        b, o = base[name], opt[name]
        b_dec = median(x["decode_tok_s"] for x in b)
        o_dec = median(x["decode_tok_s"] for x in o)
        b_ft = median(x["first_token_s"] * 1000.0 for x in b)
        o_ft = median(x["first_token_s"] * 1000.0 for x in o)
        b_tot = median(x["total_s"] * 1000.0 for x in b)
        o_tot = median(x["total_s"] * 1000.0 for x in o)
        exact_ids = b[0]["token_ids"] == o[0]["token_ids"]
        exact_draft = b[0]["accepted"] == o[0]["accepted"] and b[0]["proposed"] == o[0]["proposed"]
        status = "EXACT" if (exact_ids and exact_draft) else f"DIFF(ids={exact_ids},draft={exact_draft})"
        lines.append(
            f"| {name:10s} | {b_dec:7.2f} | {o_dec:7.2f} | {(o_dec / b_dec - 1.0) * 100:+6.2f}% | "
            f"{b_ft:8.1f} | {o_ft:8.1f} | {(1.0 - o_ft / b_ft) * 100:+6.2f}% | "
            f"{b_tot:8.1f} | {o_tot:8.1f} | {b_tot - o_tot:+7.1f} | {status} |"
        )
        summary.append(
            {
                "workload": name,
                "mode": mode,
                "base_decode_tok_s": b_dec,
                "opt_decode_tok_s": o_dec,
                "decode_gain_pct": (o_dec / b_dec - 1.0) * 100.0,
                "base_ttft_ms": b_ft,
                "opt_ttft_ms": o_ft,
                "ttft_gain_pct": (1.0 - o_ft / b_ft) * 100.0,
                "base_total_ms": b_tot,
                "opt_total_ms": o_tot,
                "saved_ms": b_tot - o_tot,
                "exact_ids": exact_ids,
                "exact_drafts": exact_draft,
            }
        )
    return "\n".join(lines) + "\n", summary


def run_batch(
    bin_path: Path, model_dir: Path, workloads: list[tuple[str, str, str]], max_tokens: int, warmup: int, repeats: int
) -> dict[str, list[dict]]:
    total_rounds = warmup + repeats
    reqs = [
        json.dumps({"mode": mode, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0})
        for _ in range(total_rounds)
        for _, mode, prompt in workloads
    ]
    proc = subprocess.run(
        [str(bin_path), str(model_dir), "batch"],
        input="\n".join(reqs) + "\n",
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    outs = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    if len(outs) != len(reqs):
        raise ValueError(f"{bin_path}: expected {len(reqs)} responses, got {len(outs)}")
    start = warmup * len(workloads)
    return {
        name: outs[start + idx :: len(workloads)]
        for idx, (name, _, _) in enumerate(workloads)
    }


def cmd_profile(args: argparse.Namespace) -> None:
    out_prefix = Path(args.output)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    prompt = TIDE if args.prompt == "tide" else CASES[args.prompt][1] if args.prompt in CASES else args.prompt
    reqs = [
        json.dumps({"mode": args.mode, "prompt": prompt, "max_tokens": args.max_tokens, "temperature": 0})
        for _ in range(args.requests)
    ]
    subprocess.run(
        [
            "nsys",
            "profile",
            "--force-overwrite=true",
            "--trace=cuda",
            "--sample=none",
            "--cuda-graph-trace=node",
            "-o",
            str(out_prefix),
            str(args.engine),
            str(args.model),
            "batch",
        ],
        input="\n".join(reqs) + "\n",
        text=True,
        check=True,
    )
    nsys_rep = out_prefix.with_suffix(".nsys-rep")
    sqlite_path = out_prefix.with_suffix(".sqlite")
    subprocess.run(
        ["nsys", "export", "--force-overwrite=true", "--type=sqlite", "-o", str(sqlite_path), str(nsys_rep)],
        check=True,
    )
    print(f"Exported {sqlite_path}")


def cmd_summary(args: argparse.Namespace) -> None:
    with open_ro_sqlite(Path(args.sqlite)) as db:
        print(format_summary(db, args.embed_index, args.top), end="")


def cmd_diff(args: argparse.Namespace) -> None:
    with open_ro_sqlite(Path(args.base)) as bdb, open_ro_sqlite(Path(args.opt)) as odb:
        print(format_diff(bdb, odb, args.base_embed_index, args.opt_embed_index), end="")


def cmd_ab(args: argparse.Namespace) -> None:
    model_dir = Path(args.model or os.environ.get("MODEL_DIR", ""))
    if not str(model_dir):
        raise SystemExit("pass --model DIR or set MODEL_DIR")
    workloads = DEFAULT_WORKLOADS
    if args.workloads:
        wanted = set(args.workloads.split(","))
        workloads = [w for w in DEFAULT_WORKLOADS if w[0] in wanted]
        if not workloads:
            raise SystemExit(f"no matching workloads in {args.workloads}")
    base = run_batch(Path(args.base), model_dir, workloads, args.max_tokens, args.warmup, args.repeats)
    opt = run_batch(Path(args.opt), model_dir, workloads, args.max_tokens, args.warmup, args.repeats)
    table, rows = format_ab_table(base, opt, workloads)
    print(table, end="")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2) + "\n")
    if args.require_exact and any(not (r["exact_ids"] and r["exact_drafts"]) for r in rows):
        raise SystemExit("A/B parity check failed")


def self_test() -> None:
    def make_db(mix_ms: float, w1_ms: float) -> sqlite3.Connection:
        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        db.execute(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INTEGER, end INTEGER, gridX INTEGER, gridY INTEGER, gridZ INTEGER,
                blockX INTEGER, registersPerThread INTEGER, staticSharedMemory INTEGER,
                graphNodeId INTEGER, demangledName INTEGER
            )
            """
        )
        strings = [
            (1, "void embed<false>(int)"),
            (2, "void grouped_fp4<false>(int)"),
            (3, "void decode_heads::mix_nvfp4_tiled<false>(int)"),
            (4, "void decode_stream_norm<true>(int)"),
        ]
        db.executemany("INSERT INTO StringIds VALUES (?, ?)", strings)
        mix_ns = int(mix_ms * 1e6)
        w1_ns = int(w1_ms * 1e6)
        events = [
            # Request 1 (warmup)
            (1_000_000, 1_100_000, 12, 2048, 1, 256, 32, 0, 0, 1),
            (2_000_000, 2_000_000 + w1_ns, 4, 1760, 16, 128, 56, 2304, 0, 2),
            (10_000_000, 10_000_000 + mix_ns, 16, 1, 1, 256, 40, 16640, 1, 3),
            # Request 2 (measured, 2 embeds like TIDE: chunk 0 and chunk 1)
            (20_000_000, 20_100_000, 12, 2048, 1, 256, 32, 0, 0, 1),
            (21_000_000, 21_100_000, 12, 69, 1, 256, 32, 0, 0, 1),
            (22_000_000, 22_000_000 + w1_ns, 4, 1760, 16, 128, 56, 2304, 0, 2),
            (30_000_000, 30_000_000 + mix_ns, 16, 1, 1, 256, 40, 16640, 2, 3),
            (30_000_000 + mix_ns + 20_000, 30_000_000 + mix_ns + 1_020_000, 4, 1, 1, 256, 40, 128, 3, 4),
        ]
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?)", events)
        return db

    base_db = make_db(100.0, 20.0)
    opt_db = make_db(30.0, 15.0)
    summary_text = format_summary(base_db, 1, 10)
    assert "mix_nvfp4" in summary_text
    assert "gaps>10us=1" in summary_text
    diff_text = format_diff(base_db, opt_db, 1, 1)
    assert "delta= -70.00 ms" in diff_text
    assert "delta=  -5.00 ms" in diff_text

    sample_b = [{"decode_tok_s": 70.0, "first_token_s": 0.5, "total_s": 2.3, "token_ids": [1, 2], "accepted": 10, "proposed": 16}]
    sample_o = [{"decode_tok_s": 77.0, "first_token_s": 0.5, "total_s": 2.15, "token_ids": [1, 2], "accepted": 10, "proposed": 16}]
    table, rows = format_ab_table({"fp4_tide": sample_b}, {"fp4_tide": sample_o}, [("fp4_tide", "fp4", "x")])
    assert "+10.00%" in table and "EXACT" in table
    assert rows[0]["exact_ids"] and rows[0]["exact_drafts"]
    print("cuda_diag self-test passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run offline unit tests")
    sub = parser.add_subparsers(dest="cmd")

    p_prof = sub.add_parser("profile", help="Capture nsys CUDA trace and export SQLite")
    p_prof.add_argument("--engine", required=True, help="Engine binary path")
    p_prof.add_argument("--model", required=True, help="Model checkpoint directory")
    p_prof.add_argument("--output", required=True, help="Output path prefix (without extension)")
    p_prof.add_argument("--mode", default="fp4", help="Decode mode (default: fp4)")
    p_prof.add_argument("--prompt", default="tide", help="tide, code, prose, or raw prompt text")
    p_prof.add_argument("--max-tokens", type=int, default=128)
    p_prof.add_argument("--requests", type=int, default=2, help="Number of back-to-back requests")
    p_prof.set_defaults(func=cmd_profile)

    p_sum = sub.add_parser("summary", help="Summarize an exported nsys SQLite trace")
    p_sum.add_argument("sqlite", help="Path to exported .sqlite trace")
    p_sum.add_argument("--embed-index", type=int, default=2, help="0-based non-graph embed launch starting the request")
    p_sum.add_argument("--top", type=int, default=30)
    p_sum.set_defaults(func=cmd_summary)

    p_diff = sub.add_parser("diff", help="Diff kernel families between baseline and optimized SQLite traces")
    p_diff.add_argument("base", help="Baseline .sqlite trace")
    p_diff.add_argument("opt", help="Optimized .sqlite trace")
    p_diff.add_argument("--base-embed-index", type=int, default=2)
    p_diff.add_argument("--opt-embed-index", type=int, default=2)
    p_diff.set_defaults(func=cmd_diff)

    p_ab = sub.add_parser("ab", help="Run full-model CLI batch A/B comparison")
    p_ab.add_argument("--base", required=True, help="Baseline engine binary")
    p_ab.add_argument("--opt", required=True, help="Optimized engine binary")
    p_ab.add_argument("--model", default="", help="Model checkpoint directory (or MODEL_DIR)")
    p_ab.add_argument("--workloads", default="", help="Comma-separated subset of workload names")
    p_ab.add_argument("--max-tokens", type=int, default=128)
    p_ab.add_argument("--warmup", type=int, default=1)
    p_ab.add_argument("--repeats", type=int, default=3)
    p_ab.add_argument("--json-out", default="", help="Optional path to write JSON summary")
    p_ab.add_argument("--require-exact", action="store_true", help="Exit nonzero if IDs or drafts differ")
    p_ab.set_defaults(func=cmd_ab)

    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not hasattr(args, "func"):
        parser.print_help()
        raise SystemExit(2)
    args.func(args)


if __name__ == "__main__":
    main()
