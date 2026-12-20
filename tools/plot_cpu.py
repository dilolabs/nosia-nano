#!/usr/bin/env python3
"""Plot Nosia Nano CPU/host optimization and full-model GPU check results as SVG.

Reads the retained JSON artifacts in a benchmark record directory:

  cpu-bench.json   from tools/bench_cpu.py (tokenizer, MaskPool, shard reads)
  load-1.json      from tools/bench_load.py (cold HTTP serve startup A/B)
  decode-ab-1.json from tools/cuda_diag.py ab (full-model decode A/B)

Writes cpu-opt.svg (three-panel CPU/host benchmark) and full-model.svg
(cold serve load, decode tokens/s and TTFT change per workload). Only the
Python standard library is required; --self-test runs offline with synthetic
data.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
import tempfile
from pathlib import Path

COLORS = {
    "base": "#687789",
    "opt": "#087f8c",
    "serial": "#9aa6b2",
    "scoped": "#b7c1cb",
    "pool": "#087f8c",
    "one": "#7aa8ad",
    "two": "#087f8c",
    "four": "#2f5f66",
    "positive": "#0f766e",
    "negative": "#b45309",
    "neutral": "#087f8c",
}
TEXT_COLOR = "#1f2933"
MUTED_COLOR = "#64748b"
GRID_COLOR = "#e2e8f0"
AXIS_COLOR = "#334155"
FONT_FAMILY = "Inter, 'Segoe UI', Arial, sans-serif"


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def nice_ceil(value: float) -> float:
    if value <= 0:
        return 1.0
    magnitude = 10 ** math.floor(math.log10(value))
    normalized = value / magnitude
    for step in (1, 2, 2.5, 3, 4, 5, 10):
        if normalized <= step:
            return step * magnitude
    return 10 * magnitude


def nice_step(span: float, target_ticks: int) -> float:
    if span <= 0:
        return 1.0
    raw = span / target_ticks
    magnitude = 10 ** math.floor(math.log10(raw))
    normalized = raw / magnitude
    for step in (1, 2, 2.5, 5, 10):
        if normalized <= step:
            return step * magnitude
    return 10 * magnitude


def tick_values(low: float, high: float, target: int = 5) -> list[float]:
    step = nice_step(high - low, target)
    start = math.floor(low / step + 1e-9) * step
    values = []
    value = start
    while value <= high + step * 0.001:
        if value >= low - step * 0.001:
            values.append(round(value, 10))
        value += step
    return values or [low, high]


def fmt_value(value: float, digits: int | None = None) -> str:
    if digits is not None:
        return f"{value:,.{digits}f}"
    if abs(value) >= 100:
        return f"{value:,.0f}"
    if abs(value) >= 10:
        return f"{value:,.1f}"
    return f"{value:,.2f}"


def fmt_number(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 10:
        return f"{value:g}"
    return f"{value:.1f}"


def svg_text(
    x: float,
    y: float,
    value: object,
    cls: str = "label",
    anchor: str = "start",
    weight: str | None = None,
    fill: str | None = None,
    size: float | None = None,
) -> str:
    attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'class="{cls}"']
    if anchor != "start":
        attrs.append(f'text-anchor="{anchor}"')
    if weight:
        attrs.append(f'font-weight="{weight}"')
    if fill:
        attrs.append(f'fill="{fill}"')
    if size:
        attrs.append(f'font-size="{size}"')
    return f"<text {' '.join(attrs)}>{esc(value)}</text>"


def svg_line(x1: float, y1: float, x2: float, y2: float, color: str, width: float = 1) -> str:
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{width}"/>'
    )


def svg_rect(x: float, y: float, w: float, h: float, fill: str, rx: float = 2) -> str:
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" '
        f'height="{max(h, 0):.1f}" rx="{rx}" fill="{fill}"/>'
    )


def wrap_lines(lines: list[str]) -> str:
    return "\n".join(lines)


def svg_document(width: int, height: int, title: str, body: list[str]) -> str:
    style = (
        "text{font-family:" + FONT_FAMILY + "}"
        ".title{font-size:22px;font-weight:700;fill:" + TEXT_COLOR + "}"
        ".subtitle{font-size:12px;fill:" + MUTED_COLOR + "}"
        ".heading{font-size:14px;font-weight:700;fill:" + TEXT_COLOR + "}"
        ".info{font-size:11px;fill:" + MUTED_COLOR + "}"
        ".axis{font-size:12px;fill:" + AXIS_COLOR + "}"
        ".tick{font-size:11px;fill:" + MUTED_COLOR + "}"
        ".label{font-size:11px;fill:" + TEXT_COLOR + "}"
        ".strong{font-size:11px;font-weight:600;fill:" + TEXT_COLOR + "}"
        ".value{font-size:10px;font-weight:600;fill:" + TEXT_COLOR + "}"
        ".muted{font-size:10px;fill:" + MUTED_COLOR + "}"
        ".footer{font-size:10px;fill:" + MUTED_COLOR + "}"
    )
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">\n'
        f"<title>{esc(title)}</title>\n"
        f"<style>{style}</style>\n"
        f'<rect class="bg" width="{width}" height="{height}" fill="#ffffff"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def draw_grouped_bars(
    body: list[str],
    *,
    left: float,
    right: float,
    top: float,
    height: float,
    heading: str,
    info: str,
    groups: list[tuple[str, dict[str, float]]],
    series: list[str],
    series_labels: dict[str, str],
    colors: dict[str, str],
    value_format,
    axis_label: str,
    include_zero: bool = False,
    legend: bool = True,
    low: float | None = None,
    high: float | None = None,
    bar_color=None,
) -> None:
    bottom = top + height
    values = [value for _, row in groups for value in row.values()]
    min_value = min(values)
    max_value = max(values)
    lo = low if low is not None else min(0.0, min_value)
    hi = high if high is not None else max(0.0, max_value)
    if low is None and high is None:
        if min_value < 0 < max_value:
            span = nice_ceil(max(abs(min_value), abs(max_value)) * 1.15)
            lo, hi = -span, span
        else:
            if hi > 0:
                hi = nice_ceil(hi * 1.08)
            if lo < 0:
                lo = -nice_ceil(-lo * 1.08)
    if hi <= lo:
        hi = lo + 1.0

    def ycoord(value: float) -> float:
        return bottom - (value - lo) / (hi - lo) * height

    body.append(svg_text(left, top - 34, heading, "heading"))
    body.append(svg_text(left, top - 16, info, "info"))
    for tick in tick_values(lo, hi):
        y = ycoord(tick)
        body.append(svg_line(left, y, right, y, GRID_COLOR))
        label = fmt_number(tick)
        body.append(svg_text(left - 10, y + 4, label, "tick", anchor="end"))
    body.append(svg_line(left, top, left, bottom, AXIS_COLOR, 1.5))
    body.append(svg_line(left, bottom, right, bottom, AXIS_COLOR, 1.5))
    if lo < 0 < hi:
        zero = ycoord(0)
        body.append(svg_line(left, zero, right, zero, AXIS_COLOR, 1.2))
    body.append(
        f'<text class="axis" x="24" y="{top + height / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 24 {top + height / 2:.1f})">{esc(axis_label)}</text>'
    )
    if legend:
        widths = [30 + 7.0 * len(series_labels.get(name, name)) for name in series]
        x = right - sum(widths)
        legend_y = top - 20
        for name, width in zip(series, widths):
            body.append(svg_rect(x, legend_y - 8, 10, 10, colors[name], rx=1))
            body.append(svg_text(x + 15, legend_y + 1, series_labels.get(name, name), "muted"))
            x += width
    group_width = (right - left) / max(len(groups), 1)
    bar_area = group_width * 0.68
    bar_width = bar_area / max(len(series), 1)
    zero_y = ycoord(0) if lo < 0 < hi or lo <= 0 <= hi else bottom
    for group_index, (label, row) in enumerate(groups):
        group_left = left + group_index * group_width
        bar_left = group_left + (group_width - bar_area) / 2
        for series_index, name in enumerate(series):
            value = row[name]
            x = bar_left + series_index * bar_width + 1
            width = max(bar_width - 2, 1)
            y_value = ycoord(value)
            rect_y = min(y_value, zero_y)
            rect_h = abs(y_value - zero_y)
            fill = bar_color(label, name, value) if bar_color else colors[name]
            body.append(svg_rect(x, rect_y, width, rect_h, fill, rx=1.5))
            label_y = y_value - 5 if value >= 0 else y_value + 13
            body.append(svg_text(x + width / 2, label_y, value_format(value), "value", anchor="middle"))
        lines = label.split("\n")
        for line_index, line in enumerate(lines):
            body.append(
                svg_text(group_left + group_width / 2, bottom + 18 + line_index * 14, line, "label", anchor="middle")
            )


def draw_horizontal_bars(
    body: list[str],
    *,
    left: float,
    right: float,
    top: float,
    rows: list[tuple[str, str, str, float]],
    heading: str,
    info: str,
) -> float:
    bar_left = left + 190
    bar_right = right - 90
    max_value = nice_ceil(max(row[3] for row in rows))
    row_height = 40
    bottom = top + len(rows) * row_height
    body.append(svg_text(left, top - 32, heading, "heading"))
    body.append(svg_text(left, top - 14, info, "info"))
    for tick in tick_values(0, max_value, 5):
        x = bar_left + tick / max_value * (bar_right - bar_left)
        body.append(svg_line(x, top, x, bottom, GRID_COLOR))
        body.append(svg_text(x, bottom + 18, f"{tick:g}x", "tick", anchor="middle"))
    body.append(svg_line(left, top, left, bottom, AXIS_COLOR, 1.5))
    body.append(svg_line(left, bottom, right, bottom, AXIS_COLOR, 1.5))
    for index, (name, detail, exact, speedup) in enumerate(rows):
        center = top + index * row_height + row_height / 2
        body.append(svg_text(bar_left - 12, center - 2, name, "strong", anchor="end"))
        body.append(svg_text(bar_left - 12, center + 13, detail, "muted", anchor="end"))
        width = speedup / max_value * (bar_right - bar_left)
        body.append(svg_rect(bar_left, center - 9, width, 18, COLORS["opt"], rx=2))
        body.append(svg_text(bar_left + width + 8, center + 4, f"{speedup:.2f}x" + ("" if exact else " not exact"), "value"))
    return bottom


def validate_cpu(report: dict) -> None:
    tokenizer = report.get("tokenizer")
    if not isinstance(tokenizer, list) or not tokenizer:
        raise SystemExit("cpu-bench.json: missing tokenizer rows")
    for row in tokenizer:
        for key in ("workload", "serial_ms", "parallel_ms", "speedup"):
            if key not in row:
                raise SystemExit(f"cpu-bench.json: tokenizer row missing {key}")
        if float(row["serial_ms"]) <= 0 or float(row["parallel_ms"]) <= 0 or float(row["speedup"]) <= 0:
            raise SystemExit("cpu-bench.json: tokenizer timings and speedup must be positive")
    masks = report.get("grammar_masks")
    if not isinstance(masks, list) or not masks:
        raise SystemExit("cpu-bench.json: missing grammar_masks rows")
    for row in masks:
        for key in ("masks", "serial_us", "scoped_threads_us", "mask_pool_us"):
            if key not in row:
                raise SystemExit(f"cpu-bench.json: grammar_masks row missing {key}")
        if min(float(row["serial_us"]), float(row["scoped_threads_us"]), float(row["mask_pool_us"])) <= 0:
            raise SystemExit("cpu-bench.json: grammar mask timings must be positive")
    reads = report.get("weights", {}).get("read_bench")
    if not isinstance(reads, dict):
        raise SystemExit("cpu-bench.json: missing weights.read_bench")
    for key in ("serial_gib_s", "pipelined_1r_gib_s", "pipelined_2r_gib_s", "pipelined_4r_gib_s"):
        if float(reads.get(key, 0)) <= 0:
            raise SystemExit(f"cpu-bench.json: missing or invalid {key}")


def render_cpu_svg(report: dict) -> str:
    validate_cpu(report)
    width, height = 1120, 1100
    body: list[str] = []
    title = report.get("title") or "Nosia Nano GB10 CPU and host optimization benchmark"
    subtitle = (
        f"Tools benchmark: {report.get('available_parallelism', '?')} CPU threads, "
        f"{report.get('threads', '?')} tokenizer threads, {report.get('trials', '?')} trials per point"
    )
    body.append(svg_text(width / 2, 36, title, "title", anchor="middle"))
    body.append(svg_text(width / 2, 62, subtitle, "subtitle", anchor="middle"))
    tokenizer_rows = [
        (
            row["workload"],
            f"{float(row['serial_ms']):.1f} ms -> {float(row['parallel_ms']):.2f} ms",
            bool(row.get("exact", False)),
            float(row["speedup"]),
        )
        for row in report["tokenizer"]
    ]
    top1 = 130
    bottom1 = draw_horizontal_bars(
        body,
        left=60,
        right=width - 40,
        top=top1,
        rows=tokenizer_rows,
        heading="Tekken v15 tokenizer speedup (parallel vs serial, higher is better)",
        info="Zero-allocation parallel encode; all exact = "
        + str(all(bool(row.get("exact", False)) for row in report["tokenizer"])),
    )
    mask_groups = [
        (
            f"{int(row['masks'])} mask" + ("" if int(row["masks"]) == 1 else "s"),
            {
                "serial": float(row["serial_us"]),
                "scoped": float(row["scoped_threads_us"]),
                "pool": float(row["mask_pool_us"]),
            },
        )
        for row in report["grammar_masks"]
    ]
    draw_grouped_bars(
        body,
        left=90,
        right=width - 40,
        top=bottom1 + 82,
        height=205,
        heading="Persistent MaskPool grammar masks (microseconds, lower is better)",
        info="Serial vs old scoped threads vs persistent MaskPool; exact all = "
        + str(all(bool(row.get("exact", False)) for row in report["grammar_masks"])),
        groups=mask_groups,
        series=["serial", "scoped", "pool"],
        series_labels={"serial": "serial", "scoped": "scoped threads", "pool": "MaskPool"},
        colors={
            "serial": COLORS["serial"],
            "scoped": COLORS["scoped"],
            "pool": COLORS["pool"],
        },
        value_format=lambda value: f"{value:.0f}",
        axis_label="Microseconds",
    )
    reads = report["weights"]["read_bench"]
    read_groups = [
        (
            "Serial\nper-tensor",
            {"serial": float(reads["serial_gib_s"])},
        ),
        (
            "Batched\n1 reader",
            {"serial": float(reads["pipelined_1r_gib_s"])},
        ),
        (
            "Batched\n2 readers",
            {"serial": float(reads["pipelined_2r_gib_s"])},
        ),
        (
            "Batched\n4 readers",
            {"serial": float(reads["pipelined_4r_gib_s"])},
        ),
    ]
    # A single series uses one bar per mode; name the series "serial" for the
    # common color path but colour separately through group colours below.
    body.append(svg_text(90, 780, "Batched checkpoint shard reads (GiB/s, higher is better)", "heading"))
    syscalls = report["weights"].get("read_syscalls")
    tensors = report["weights"].get("total_tensors")
    batches = report["weights"].get("batches")
    info = (
        f"8 MiB batching: {tensors:,} tensor reads -> {syscalls:,} pread syscalls across {batches:,} batches; Sample {float(reads['sample_bytes']) / (1 << 20):.1f} MiB; exact all = "
        + str(bool(reads.get("exact", False)))
    )
    body.append(svg_text(90, 798, info, "info"))
    modes = [
        ("Serial per-tensor", float(reads["serial_gib_s"]), COLORS["serial"]),
        ("Batched 1 reader", float(reads["pipelined_1r_gib_s"]), COLORS["one"]),
        ("Batched 2 readers", float(reads["pipelined_2r_gib_s"]), COLORS["two"]),
        ("Batched 4 readers", float(reads["pipelined_4r_gib_s"]), COLORS["four"]),
    ]
    plot_left, plot_right, plot_top, plot_height = 90, width - 40, 820, 195
    plot_bottom = plot_top + plot_height
    high = nice_ceil(max(value for _, value, _ in modes) * 1.10)
    for tick in tick_values(0, high):
        y = plot_bottom - tick / high * plot_height
        body.append(svg_line(plot_left, y, plot_right, y, GRID_COLOR))
        body.append(svg_text(plot_left - 10, y + 4, fmt_number(tick), "tick", anchor="end"))
    body.append(svg_line(plot_left, plot_top, plot_left, plot_bottom, AXIS_COLOR, 1.5))
    body.append(svg_line(plot_left, plot_bottom, plot_right, plot_bottom, AXIS_COLOR, 1.5))
    body.append(
        f'<text class="axis" x="24" y="{plot_top + plot_height / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 24 {plot_top + plot_height / 2:.1f})">GiB / second</text>'
    )
    slot = (plot_right - plot_left) / len(modes)
    bar_width = slot * 0.5
    for index, (label, value, color) in enumerate(modes):
        center = plot_left + slot * (index + 0.5)
        bar_height = value / high * plot_height
        body.append(svg_rect(center - bar_width / 2, plot_bottom - bar_height, bar_width, bar_height, color, rx=2))
        body.append(svg_text(center, plot_bottom - bar_height - 6, f"{value:.2f}", "value", anchor="middle"))
        body.append(svg_text(center, plot_bottom + 18, label, "label", anchor="middle"))
    footer = report.get(
        "footer",
        [
            "All tokenizer, grammar-mask and shard-read comparisons report exact byte/result equality.",
            "CPU benchmark runs without GPU allocation; retained JSON and Markdown are in the same record directory.",
        ],
    )
    for index, line in enumerate(footer):
        body.append(svg_text(width / 2, height - 44 + index * 16, line, "footer", anchor="middle"))
    return svg_document(width, height, title, body)


def validate_full_model(load: dict, decode: list[dict]) -> None:
    variants = load.get("variants") or {}
    for name in ("base", "opt"):
        item = variants.get(name)
        if not isinstance(item, dict) or float(item.get("median_ready_s", 0)) <= 0:
            raise SystemExit(f"load report: missing {name} median_ready_s")
    if not isinstance(decode, list) or not decode:
        raise SystemExit("decode-ab-1.json: missing workload rows")
    for row in decode:
        if not row.get("workload"):
            raise SystemExit("decode report: workload row missing name")
        for key in ("base_decode_tok_s", "opt_decode_tok_s", "base_ttft_ms", "opt_ttft_ms", "ttft_gain_pct"):
            if key not in row:
                raise SystemExit(f"decode report: {row['workload']} missing {key}")
            if key != "ttft_gain_pct" and float(row[key]) <= 0:
                raise SystemExit(f"decode report: {row['workload']} invalid {key}")


def render_full_model_svg(load: dict, decode: list[dict]) -> str:
    validate_full_model(load, decode)
    width, height = 1120, 1020
    body: list[str] = []
    base = load["variants"]["base"]
    opt = load["variants"]["opt"]
    base_sha = str(base.get("sha256", ""))[:7] or "base"
    opt_sha = str(opt.get("sha256", ""))[:7] or "opt"
    title = "Nosia Nano GB10 full-model checks: cold serve load and decode A/B"
    subtitle = (
        f"Optimized {opt_sha} vs pre-CPU baseline {base_sha}; {load.get('trials', '?')} load trials "
        f"plus warmup {load.get('warmup', '?')}; {len(decode)} full-model decode workloads"
    )
    body.append(svg_text(width / 2, 36, title, "title", anchor="middle"))
    body.append(svg_text(width / 2, 62, subtitle, "subtitle", anchor="middle"))
    all_exact = all(bool(row.get("exact_ids")) and bool(row.get("exact_drafts")) for row in decode)
    load_groups = [
        (
            "Ready to /health",
            {
                "base": float(base["median_ready_s"]),
                "opt": float(opt["median_ready_s"]),
            },
        ),
        (
            "Logged load line",
            {
                "base": float(base["median_loaded_s"]),
                "opt": float(opt["median_loaded_s"]),
            },
        ),
    ]
    draw_grouped_bars(
        body,
        left=90,
        right=width - 40,
        top=140,
        height=205,
        heading="Cold HTTP serve startup (seconds, lower is better)",
        info=(
            f"Ready speedup {load.get('speedup', {}).get('ready', 0):.3f}x; "
            f"logged load speedup {load.get('speedup', {}).get('loaded', 0):.3f}x; "
            f"switches equal = {load.get('switches_equal')}"
        ),
        groups=load_groups,
        series=["base", "opt"],
        series_labels={"base": "base", "opt": "opt"},
        colors={"base": COLORS["base"], "opt": COLORS["opt"]},
        value_format=lambda value: f"{value:.2f}",
        axis_label="Seconds",
        include_zero=True,
    )
    decode_groups = [
        (
            row["workload"],
            {
                "base": float(row["base_decode_tok_s"]),
                "opt": float(row["opt_decode_tok_s"]),
            },
        )
        for row in decode
    ]
    draw_grouped_bars(
        body,
        left=90,
        right=width - 40,
        top=430,
        height=205,
        heading="Full-model decode rate by workload (tokens/s, higher is better)",
        info="All workloads exact = " + str(all_exact) + "; 128 greedy tokens, 1 warmup + 3 repeats",
        groups=decode_groups,
        series=["base", "opt"],
        series_labels={"base": "base", "opt": "opt"},
        colors={"base": COLORS["base"], "opt": COLORS["opt"]},
        value_format=lambda value: f"{value:.1f}",
        axis_label="Tokens / second",
        include_zero=True,
    )
    ttft_groups = [(row["workload"], {"gain": float(row["ttft_gain_pct"])}) for row in decode]
    draw_grouped_bars(
        body,
        left=90,
        right=width - 40,
        top=720,
        height=195,
        heading="TTFT change versus baseline (percent, positive is faster)",
        info="Per-workload TTFT improvement; labels show base -> opt milliseconds",
        groups=ttft_groups,
        series=["gain"],
        series_labels={"gain": "TTFT gain"},
        colors={"gain": COLORS["positive"]},
        value_format=lambda value: f"{value:+.2f}%",
        axis_label="Percent change",
        include_zero=True,
        legend=False,
        bar_color=lambda label, name, value: COLORS["positive"] if value >= 0 else COLORS["negative"],
    )
    # Colour negative TTFT bars separately and add base -> opt ms annotations.
    # The generic bars already draw positive colour; draw translucent
    # annotation values along the bottom for the absolute millisecond pairs.
    bottom_group = 720 + 195
    group_width = (width - 40 - 90) / max(len(decode), 1)
    for index, row in enumerate(decode):
        center = 90 + group_width * (index + 0.5)
        body.append(
            svg_text(
                center,
                bottom_group + 44,
                f"{float(row['base_ttft_ms']):.0f}->{float(row['opt_ttft_ms']):.0f} ms",
                "muted",
                anchor="middle",
            )
        )
    decode_gains = [
        float(row.get("decode_gain_pct", (float(row["opt_decode_tok_s"]) / float(row["base_decode_tok_s"]) - 1) * 100))
        for row in decode
    ]
    footer = [
        "Cold load ready median: base "
        f"{float(base['median_ready_s']):.3f} s vs opt {float(opt['median_ready_s']):.3f} s; "
        f"logged {float(base['median_loaded_s']):.3f} -> {float(opt['median_loaded_s']):.3f} s.",
        f"Decode rate change stayed within {min(decode_gains):+.2f}% to {max(decode_gains):+.2f}% and all greedy IDs and draft counts matched exactly."
        if all_exact
        else "Decode output parity reported a mismatch.",
    ]
    for index, line in enumerate(footer):
        body.append(svg_text(width / 2, height - 40 + index * 16, line, "footer", anchor="middle"))
    return svg_document(width, height, title, body)


def render_directory(directory: Path, output_directory: Path | None = None) -> list[Path]:
    cpu_path = directory / "cpu-bench.json"
    load_path = directory / "load-1.json"
    decode_path = directory / "decode-ab-1.json"
    missing = [str(path.name) for path in (cpu_path, load_path, decode_path) if not path.exists()]
    if missing:
        raise SystemExit(f"{directory}: missing {', '.join(missing)}")
    cpu = json.loads(cpu_path.read_text(encoding="utf-8"))
    load = json.loads(load_path.read_text(encoding="utf-8"))
    decode = json.loads(decode_path.read_text(encoding="utf-8"))
    out_dir = output_directory or directory
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_svg = out_dir / "cpu-opt.svg"
    full_svg = out_dir / "full-model.svg"
    cpu_svg.write_text(render_cpu_svg(cpu), encoding="utf-8")
    full_svg.write_text(render_full_model_svg(load, decode), encoding="utf-8")
    return [cpu_svg, full_svg]


def self_test() -> None:
    cpu = {
        "available_parallelism": 20,
        "threads": 8,
        "trials": 11,
        "tokenizer": [
            {"workload": "ascii_code_512k", "serial_ms": 31.0, "parallel_ms": 2.0, "speedup": 15.5, "exact": True},
            {"workload": "utf8_prose_256k", "serial_ms": 14.0, "parallel_ms": 5.5, "speedup": 2.5, "exact": True},
        ],
        "grammar_masks": [
            {"masks": 1, "serial_us": 120.0, "scoped_threads_us": 400.0, "mask_pool_us": 130.0, "exact": True},
            {"masks": 8, "serial_us": 430.0, "scoped_threads_us": 380.0, "mask_pool_us": 190.0, "exact": True},
        ],
        "weights": {
            "total_tensors": 60585,
            "total_bytes": 1 << 30,
            "read_syscalls": 7150,
            "batches": 7148,
            "dma_spans": 67604,
            "read_bench": {
                "sample_bytes": 512 << 20,
                "serial_gib_s": 18.0,
                "pipelined_1r_gib_s": 12.0,
                "pipelined_2r_gib_s": 30.0,
                "pipelined_4r_gib_s": 28.0,
                "exact": True,
            },
        },
    }
    load = {
        "checkpoint": "selftest",
        "trials": 3,
        "warmup": 1,
        "switches_equal": True,
        "speedup": {"ready": 1.28, "loaded": 1.28},
        "variants": {
            "base": {"median_ready_s": 38.8, "median_loaded_s": 38.7},
            "opt": {"median_ready_s": 30.3, "median_loaded_s": 30.2},
        },
    }
    decode = [
        {
            "workload": "fp4_tide",
            "base_decode_tok_s": 80.5,
            "opt_decode_tok_s": 80.6,
            "base_ttft_ms": 510.0,
            "opt_ttft_ms": 512.0,
            "decode_gain_pct": 0.13,
            "ttft_gain_pct": -0.31,
            "exact_ids": True,
            "exact_drafts": True,
        },
        {
            "workload": "mtp3_prose",
            "base_decode_tok_s": 72.7,
            "opt_decode_tok_s": 72.8,
            "base_ttft_ms": 137.0,
            "opt_ttft_ms": 136.0,
            "decode_gain_pct": 0.15,
            "ttft_gain_pct": 1.09,
            "exact_ids": True,
            "exact_drafts": True,
        },
    ]
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        (directory / "cpu-bench.json").write_text(json.dumps(cpu), encoding="utf-8")
        (directory / "load-1.json").write_text(json.dumps(load), encoding="utf-8")
        (directory / "decode-ab-1.json").write_text(json.dumps(decode), encoding="utf-8")
        outputs = render_directory(directory)
        assert [path.name for path in outputs] == ["cpu-opt.svg", "full-model.svg"]
        cpu_svg = outputs[0].read_text(encoding="utf-8")
        full_svg = outputs[1].read_text(encoding="utf-8")
        assert "<svg" in cpu_svg and "MaskPool" in cpu_svg and "ascii_code_512k" in cpu_svg
        assert "<svg" in full_svg and "Cold HTTP serve startup" in full_svg and "All workloads exact = True" in full_svg
        assert "15.50x" in cpu_svg and "1.280x" in full_svg
        bad = json.loads((directory / "cpu-bench.json").read_text(encoding="utf-8"))
        bad["tokenizer"][0]["speedup"] = 0
        (directory / "cpu-bench.json").write_text(json.dumps(bad), encoding="utf-8")
        try:
            render_directory(directory)
        except SystemExit:
            pass
        else:
            raise AssertionError("plot_cpu accepted non-positive speedup")
    print("plot_cpu self-test: ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="record directory holding cpu-bench.json, load-1.json and decode-ab-1.json")
    parser.add_argument("--out-dir", type=Path, help="directory for cpu-opt.svg and full-model.svg (default: --data)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.data:
        parser.error("--data is required unless --self-test is set")
    try:
        outputs = render_directory(args.data, args.out_dir)
    except SystemExit as exc:
        print(f"plot_cpu: {exc}", file=sys.stderr)
        return 1
    for path in outputs:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
