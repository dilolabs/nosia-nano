#!/usr/bin/env python3
"""Decode overhead & roofline analyzer for Nsight Systems SQLite traces on GB10."""

import argparse
from collections import defaultdict
from pathlib import Path
import sqlite3
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cuda_diag import open_ro_sqlite, request_window  # noqa: E402


def analyze_decode(db: sqlite3.Connection, embed_index: int) -> dict:
    req_start, dec_start, req_end = request_window(db, embed_index)
    rows = db.execute(
        """
        SELECT k.start, k.end, s1.value, s2.value,
               k.gridX, k.gridY, k.gridZ, k.blockX,
               k.registersPerThread, k.staticSharedMemory + k.dynamicSharedMemory,
               k.graphNodeId, k.correlationId
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s1 ON k.shortName = s1.id
        JOIN StringIds s2 ON k.demangledName = s2.id
        WHERE k.start >= ? AND k.end <= ?
        ORDER BY k.start
        """,
        (dec_start, req_end),
    ).fetchall()
    if not rows:
        raise ValueError("no decode kernels found in window")

    wall_ms = (rows[-1][1] - rows[0][0]) / 1e6
    ksum_ms = sum(r[1] - r[0] for r in rows) / 1e6
    in_graph = sum(1 for r in rows if r[10] and r[10] > 0)

    same_corr_gap = 0.0
    same_corr_cnt = 0
    diff_corr_gap = 0.0
    diff_corr_cnt = 0
    overlap_ms = 0.0
    big_gaps: list[tuple[float, str, str, int, int]] = []
    for i in range(1, len(rows)):
        diff_ms = (rows[i][0] - rows[i - 1][1]) / 1e6
        if diff_ms < 0:
            overlap_ms += -diff_ms
            continue
        if rows[i][11] == rows[i - 1][11]:
            same_corr_gap += diff_ms
            same_corr_cnt += 1
        else:
            diff_corr_gap += diff_ms
            diff_corr_cnt += 1
            if diff_ms > 0.05:
                big_gaps.append(
                    (diff_ms, rows[i - 1][2], rows[i][2], rows[i - 1][10] or 0, rows[i][10] or 0)
                )

    runtime = db.execute(
        """
        SELECT s.value, COUNT(*), SUM(r.end - r.start) / 1e6
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON r.nameId = s.id
        WHERE r.start >= ? AND r.end <= ?
        GROUP BY s.value
        ORDER BY 3 DESC
        LIMIT 15
        """,
        (dec_start, req_end),
    ).fetchall()

    memcpys = db.execute(
        """
        SELECT copyKind, COUNT(*), SUM(bytes), SUM(end - start) / 1e6
        FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start >= ? AND end <= ?
        GROUP BY copyKind
        ORDER BY 4 DESC
        """,
        (dec_start, req_end),
    ).fetchall()

    by_kernel: dict[tuple, list] = defaultdict(lambda: [0, 0.0, 0, 0])
    by_short_count: dict[str, list] = defaultdict(lambda: [0, 0.0])
    for r in rows:
        key = (r[3], (r[4], r[5], r[6]), r[7], r[8])
        by_kernel[key][0] += 1
        by_kernel[key][1] += (r[1] - r[0]) / 1e6
        by_kernel[key][2] = r[9]
        by_kernel[key][3] = 1 if (r[10] and r[10] > 0) else 0
        by_short_count[r[2]][0] += 1
        by_short_count[r[2]][1] += (r[1] - r[0]) / 1e6

    return {
        "prefill_ms": (dec_start - req_start) / 1e6,
        "wall_ms": wall_ms,
        "ksum_ms": ksum_ms,
        "gap_total_ms": wall_ms - ksum_ms,
        "total_kernels": len(rows),
        "in_graph": in_graph,
        "same_corr_gap_ms": same_corr_gap,
        "same_corr_cnt": same_corr_cnt,
        "diff_corr_gap_ms": diff_corr_gap,
        "diff_corr_cnt": diff_corr_cnt,
        "overlap_ms": overlap_ms,
        "big_gaps": sorted(big_gaps, reverse=True),
        "runtime": runtime,
        "memcpys": memcpys,
        "by_kernel": by_kernel,
        "by_short_count": by_short_count,
    }


def format_report(data: dict, top_n: int = 35) -> str:
    lines = [
        f"Prefill span : {data['prefill_ms']:.2f} ms",
        f"Decode wall  : {data['wall_ms']:.2f} ms",
        f"Kernel sum   : {data['ksum_ms']:.2f} ms ({data['total_kernels']} launches, {data['in_graph']} in graph)",
        f"Total gap    : {data['gap_total_ms']:.2f} ms ({100.0 * data['gap_total_ms'] / data['wall_ms']:.2f}% of decode wall)",
        f"  Intra-graph: {data['same_corr_gap_ms']:.2f} ms ({data['same_corr_cnt']} transitions, "
        f"avg={1000.0 * data['same_corr_gap_ms'] / max(1, data['same_corr_cnt']):.2f} us)",
        f"  Inter-launch: {data['diff_corr_gap_ms']:.2f} ms ({data['diff_corr_cnt']} transitions, "
        f"avg={1000.0 * data['diff_corr_gap_ms'] / max(1, data['diff_corr_cnt']):.2f} us)",
        f"  Overlap    : {data['overlap_ms']:.2f} ms",
        "",
        f"=== TOP INTER-LAUNCH GAPS (>50 us, count={len(data['big_gaps'])}, sum={sum(x[0] for x in data['big_gaps']):.2f} ms) ===",
    ]
    for g, prev_k, next_k, gprev, gnext in data["big_gaps"][:15]:
        lines.append(f"  {g:6.3f} ms : {prev_k} (g={1 if gprev else 0}) -> {next_k} (g={1 if gnext else 0})")

    lines += ["", "=== CUDA RUNTIME API DURING DECODE ==="]
    for name, cnt, ms in data["runtime"]:
        lines.append(f"  {ms:8.2f} ms | n={cnt:5d} | avg={1000.0 * ms / cnt:7.1f} us | {name}")

    lines += ["", "=== MEMCPYS DURING DECODE ==="]
    for kind, cnt, nbytes, ms in data["memcpys"]:
        lines.append(f"  kind={kind} | n={cnt:4d} | {nbytes / 1e6:7.2f} MB | {ms:6.3f} ms")

    lines += ["", "=== TOP LAUNCH COUNTS (INTRA-GRAPH GAP CONTRIBUTORS) ==="]
    for name, (cnt, ms) in sorted(data["by_short_count"].items(), key=lambda kv: -kv[1][0])[:18]:
        lines.append(f"  n={cnt:5d} | {ms:7.2f} ms | avg={1000.0 * ms / cnt:6.1f} us | {name}")

    lines += ["", f"=== TOP {top_n} DECODE KERNELS ==="]
    for k, v in sorted(data["by_kernel"].items(), key=lambda kv: -kv[1][1])[:top_n]:
        name = k[0]
        if len(name) > 82:
            name = name[:79] + "..."
        lines.append(
            f"  {v[1]:7.2f} ms | n={v[0]:4d} | avg={1000.0 * v[1] / v[0]:6.1f} us | "
            f"g={str(k[1]):14s} b={k[2]:4d} r={k[3]:2d} sm={v[2]:5d} | {name}"
        )
    return "\n".join(lines) + "\n"


def self_test() -> None:
    db = sqlite3.connect(":memory:")
    db.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER, end INTEGER, shortName INTEGER, demangledName INTEGER,
            gridX INTEGER, gridY INTEGER, gridZ INTEGER, blockX INTEGER,
            registersPerThread INTEGER, staticSharedMemory INTEGER, dynamicSharedMemory INTEGER,
            graphNodeId INTEGER, correlationId INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, nameId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, bytes INTEGER, copyKind INTEGER);
        INSERT INTO StringIds VALUES (1, 'embed'), (2, 'kA'), (3, 'kB'), (4, 'cudaGraphLaunch');
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
            (1000000, 1100000, 1, 1, 1, 1, 1, 256, 32, 0, 0, 0, 10),
            (2000000, 2100000, 2, 2, 16, 1, 1, 256, 32, 0, 0, 101, 20),
            (2101000, 2200000, 3, 3, 16, 1, 1, 256, 32, 0, 0, 102, 20),
            (2400000, 2500000, 2, 2, 16, 1, 1, 256, 32, 0, 0, 101, 21);
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (2000000, 2050000, 4);
        """
    )
    res = analyze_decode(db, 0)
    assert abs(res["wall_ms"] - 0.5) < 1e-6
    assert abs(res["ksum_ms"] - 0.299) < 1e-6
    assert abs(res["same_corr_gap_ms"] - 0.001) < 1e-6
    assert abs(res["diff_corr_gap_ms"] - 0.2) < 1e-6
    assert len(res["big_gaps"]) == 1
    assert "Decode wall" in format_report(res, 5)
    print("decode_overhead.py self-test OK")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sqlite", nargs="?", type=Path, help="nsys exported SQLite trace")
    ap.add_argument("--embed-index", type=int, default=2, help="0-based non-graph embed index")
    ap.add_argument("--top", type=int, default=35, help="number of top kernels to show")
    ap.add_argument("--self-test", action="store_true", help="run built-in unit test")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.sqlite:
        ap.error("sqlite path required unless --self-test is set")
    with open_ro_sqlite(args.sqlite) as db:
        data = analyze_decode(db, args.embed_index)
    print(format_report(data, args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
