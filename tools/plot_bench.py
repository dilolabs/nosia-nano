#!/usr/bin/env python3
"""Plot Nosia Nano context sweeps with prefill, decode and TTFT panels.

Two modes:

  --single sweep.csv
      Dual-axis SVG with prefill and generation throughput.

  --data DIR
      Campaign mode for DIR holding e4m3-N.csv and nvfp4-N.csv (or any
      --left-prefix/--right-prefix pair). Validates frontiers, writes
      summary.json (including TTFT) and tables.md, and renders a
      three-panel SVG with prefill, decode and TTFT median curves and
      min-max bands.

Only the Python standard library is required. --png optionally writes a PNG
when matplotlib is installed. --self-test runs offline with synthetic data.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
import tempfile
from pathlib import Path
from statistics import mean, median

METRICS = ("prefill_tps", "gen_tps", "first_token_sec")
METRIC_UNITS = {"prefill_tps": "tok/s", "gen_tps": "tok/s", "first_token_sec": "s"}
METRIC_AXIS = {"prefill_tps": "Tokens / second", "gen_tps": "Tokens / second", "first_token_sec": "Seconds"}
REQUIRED_COLUMNS = (
    "ctx_tokens",
    "prefill_tokens",
    "prefill_cached_tokens",
    "prefill_tps",
    "gen_tokens",
    "gen_tps",
    "first_token_sec",
)
COLORS = {"default_left": "#687789", "default_right": "#087f8c"}
TEXT_COLOR = "#1f2933"
MUTED_COLOR = "#64748b"
GRID_COLOR = "#e2e8f0"
AXIS_COLOR = "#334155"

DEFAULTS = {
    "title": "Nosia Nano NVFP4 KV cache on one DGX Spark / GB10",
    "subtitle": "E4M3 and NVFP4 cache, same checkpoint, binary and flags",
    "heading": "Nosia Nano KV cache throughput",
    "left_prefix": "e4m3",
    "right_prefix": "nvfp4",
    "labels": {"e4m3": "E4M3 cache", "nvfp4": "NVFP4 cache"},
    "metric_headings": {
        "prefill_tps": "Full prompt prefill",
        "gen_tps": "Decode (automatic MTP policy)",
        "first_token_sec": "Time to first token (TTFT)",
    },
    "footer": [
        "Curves: per-frontier medians; bands: min-max of repeats; legend: median of run means.",
        "Full prompt prefill with greedy 128-token continuation and fresh cache salt.",
        "Same release binary, checkpoint, sessions and flags; only NANO_KV_CACHE changes.",
    ],
}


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


def frange(start: float, stop: float, step: float):
    value = start
    while value <= stop + step * 0.001:
        yield round(value, 10)
        value += step


def fmt_tick(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value / 1000:g}k"
    return f"{value:g}"


def read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(REQUIRED_COLUMNS).difference(reader.fieldnames or ())
        if missing:
            raise SystemExit(
                f"{path}: missing CSV column(s): {', '.join(sorted(missing))}"
            )
        rows = []
        for raw in reader:
            try:
                row = {
                    "ctx_tokens": int(raw["ctx_tokens"]),
                    "prefill_tokens": int(raw["prefill_tokens"]),
                    "prefill_cached_tokens": int(raw["prefill_cached_tokens"]),
                    "gen_tokens": int(raw["gen_tokens"]),
                    "prefill_tps": float(raw["prefill_tps"]),
                    "gen_tps": float(raw["gen_tps"]),
                    "first_token_sec": float(raw["first_token_sec"]),
                }
            except (TypeError, ValueError) as exc:
                raise SystemExit(f"{path}: invalid numeric row: {exc}") from exc
            if (
                row["ctx_tokens"] <= 0
                or row["prefill_tokens"] <= 0
                or row["gen_tokens"] <= 0
                or row["prefill_cached_tokens"] != 0
            ):
                raise SystemExit(f"{path}: invalid token or cache counts")
            for key in ("prefill_tps", "gen_tps", "first_token_sec"):
                value = row[key]
                if not math.isfinite(value) or value <= 0:
                    raise SystemExit(f"{path}: invalid {key}: {value!r}")
            rows.append(row)
    if not rows:
        raise SystemExit(f"{path}: no data rows")
    rows.sort(key=lambda item: item["ctx_tokens"])
    if len({row["ctx_tokens"] for row in rows}) != len(rows):
        raise SystemExit(f"{path}: duplicate context frontiers")
    return rows


def discover_runs(directory: Path, prefix: str) -> list[tuple[int, Path]]:
    runs = []
    for path in directory.glob(f"{prefix}-*.csv"):
        suffix = path.stem.rsplit("-", 1)[-1]
        try:
            number = int(suffix)
        except ValueError as exc:
            raise SystemExit(f"unexpected run file name: {path.name}") from exc
        runs.append((number, path))
    if not runs:
        raise SystemExit(
            f"{directory}: no {prefix}-N.csv files; run tools/bench_sweep.py first"
        )
    runs.sort()
    if len({number for number, _ in runs}) != len(runs):
        raise SystemExit(f"{directory}: duplicate {prefix} run numbers")
    return runs


def summarize_runs(prefix: str, paths: list[Path]) -> dict:
    runs = [read_rows(path) for path in paths]
    frontiers = [row["ctx_tokens"] for row in runs[0]]
    inputs = [row["prefill_tokens"] for row in runs[0]]
    for path, run in zip(paths[1:], runs[1:]):
        if [row["ctx_tokens"] for row in run] != frontiers:
            raise SystemExit(f"{path}: context frontiers differ from run 1")
        if [row["prefill_tokens"] for row in run] != inputs:
            raise SystemExit(f"{path}: prompt token counts differ from run 1")
    report: dict = {"repeats": len(runs), "frontiers": [], "metrics": {}}
    for key in METRICS:
        run_means = [mean(row[key] for row in run) for run in runs]
        report["metrics"][key] = {
            "run_means": run_means,
            "median_run_mean": median(run_means),
        }
    for index, frontier in enumerate(runs[0]):
        entry = {
            "frontier_tokens": frontier["ctx_tokens"],
            "actual_prompt_tokens": frontier["prefill_tokens"],
            "generated_tokens": frontier["gen_tokens"],
        }
        for key in METRICS:
            values = [run[index][key] for run in runs]
            entry[key] = {
                "runs": values,
                "median": median(values),
                "min": min(values),
                "max": max(values),
            }
        report["frontiers"].append(entry)
    return report


def load_campaign(directory: Path, left: str, right: str) -> dict:
    reports = {}
    for prefix in (left, right):
        runs = discover_runs(directory, prefix)
        reports[prefix] = summarize_runs(prefix, [path for _, path in runs])
    left_report = reports[left]
    right_report = reports[right]
    for a, b in zip(left_report["frontiers"], right_report["frontiers"]):
        if (
            a["frontier_tokens"] != b["frontier_tokens"]
            or a["actual_prompt_tokens"] != b["actual_prompt_tokens"]
        ):
            raise SystemExit("left and right sweeps have different frontiers")
    if len(left_report["frontiers"]) != len(right_report["frontiers"]):
        raise SystemExit("left and right sweeps have different frontier counts")
    return reports


def load_config(directory: Path, args) -> dict:
    config = dict(DEFAULTS)
    config["labels"] = dict(DEFAULTS["labels"])
    config["metric_headings"] = dict(DEFAULTS["metric_headings"])
    config["footer"] = list(DEFAULTS["footer"])
    path = directory / "plot.json"
    if path.exists():
        custom = json.loads(path.read_text(encoding="utf-8"))
        for key, value in custom.items():
            if key in ("labels", "metric_headings") and isinstance(value, dict):
                config[key].update(value)
            elif key == "footer" and isinstance(value, list):
                config[key] = list(value)
            else:
                config[key] = value
    for key in ("title", "subtitle", "heading", "left_prefix", "right_prefix"):
        value = getattr(args, key, None)
        if value is not None:
            config[key] = value
    for prefix, label in (
        (config["left_prefix"], getattr(args, "left_label", None)),
        (config["right_prefix"], getattr(args, "right_label", None)),
    ):
        if label:
            config["labels"][prefix] = label
    return config


def write_tables(path: Path, reports: dict, config: dict) -> None:
    lines = [
        f"# {config['heading']}",
        "",
        "Prefill and decode tokens per second and time to first token (TTFT) in seconds on one DGX Spark / GB10.",
        "",
        "| Variant | Runs | Prefill tok/s | Decode tok/s | TTFT s |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, report in reports.items():
        label = config["labels"].get(name, name)
        prefill = report["metrics"]["prefill_tps"]["median_run_mean"]
        decode = report["metrics"]["gen_tps"]["median_run_mean"]
        ttft = report["metrics"]["first_token_sec"]["median_run_mean"]
        lines.append(
            f"| {label} | {report['repeats']} | {prefill:,.1f} | {decode:,.2f} | {ttft:,.3f} |"
        )
    lines.extend(["", "Summary cells are the median of run means over frontiers.", ""])
    for name, report in reports.items():
        label = config["labels"].get(name, name)
        for key in METRICS:
            heading = config["metric_headings"][key]
            runs = report["repeats"]
            header = " | ".join(f"Run {i + 1}" for i in range(runs))
            lines.extend(
                [
                    f"## {heading} - {label}",
                    "",
                    f"| Frontier | Input tokens | {header} | Median | Min-max |",
                    "|---:|---:|" + "---:|" * (runs + 2),
                ]
            )
            for row in report["frontiers"]:
                value = row[key]
                samples = " | ".join(f"{sample:,.2f}" for sample in value["runs"])
                lines.append(
                    f"| {row['frontier_tokens'] // 1024}K | "
                    f"{row['actual_prompt_tokens']:,} | {samples} | "
                    f"{value['median']:,.2f} | {value['min']:,.2f}-{value['max']:,.2f} |"
                )
            summary = report["metrics"][key]
            lines.extend(
                [
                    "",
                    f"Median of the {runs} run means: {summary['median_run_mean']:,.2f} {METRIC_UNITS[key]}.",
                    "",
                ]
            )
    lines.extend(config.get("footer", []))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def x_ticks_for(x_min: float, x_max: float) -> list[float]:
    fixed = [2, 8, 16, 24, 32, 40, 48, 56, 64]
    ticks = [float(t) for t in fixed if x_min <= t <= x_max]
    if len(ticks) >= 2:
        return ticks
    step = nice_step(x_max - x_min, 7)
    ticks = list(frange(math.ceil(x_min / step) * step, x_max, step))
    if not ticks or ticks[0] > x_min:
        ticks.insert(0, x_min)
    if ticks[-1] < x_max:
        ticks.append(x_max)
    return ticks


def svg_points(points: list[tuple[float, float]], plot: tuple, x_min: float, x_max: float, y_max: float) -> str:
    left, top, width, height = plot
    result = []
    for x, y in points:
        px = left + (x - x_min) / (x_max - x_min) * width
        py = top + height - y / y_max * height
        result.append(f"{px:.2f},{py:.2f}")
    return " ".join(result)


def render_campaign_svg(reports: dict, config: dict, width: int = 1120, height: int = 1000) -> str:
    left_margin, right_margin = 92, 40
    plot_width = width - left_margin - right_margin
    right = left_margin + plot_width
    # Panel geometry: heading, plot top, plot height for prefill, decode and TTFT.
    panels = {"prefill_tps": (104, 116, 210), "gen_tps": (366, 378, 210),
              "first_token_sec": (622, 634, 210)}
    left_prefix = config["left_prefix"]
    right_prefix = config["right_prefix"]
    frontier_values = [
        row["frontier_tokens"] / 1024 for row in reports[left_prefix]["frontiers"]
    ]
    x_min = min(frontier_values)
    x_max = max(frontier_values)
    if x_max <= x_min:
        x_max = x_min + 1
    colors = {
        left_prefix: config.get("left_color", COLORS["default_left"]),
        right_prefix: config.get("right_color", COLORS["default_right"]),
    }
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        ".title { font-size: 22px; font-weight: 700; fill: #1f2933; }",
        ".subtitle { font-size: 13px; fill: #64748b; }",
        ".heading { font-size: 14px; font-weight: 700; fill: #1f2933; }",
        ".axis-label { font-size: 12px; font-weight: 600; fill: #334155; }",
        ".tick { font-size: 11px; fill: #64748b; }",
        ".legend { font-size: 12px; font-weight: 600; fill: #1f2933; }",
        ".footer { font-size: 10px; fill: #64748b; }",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text class="title" x="{width / 2:.1f}" y="36" text-anchor="middle">{html.escape(config["title"])}</text>',
        f'<text class="subtitle" x="{width / 2:.1f}" y="64" text-anchor="middle">{html.escape(config["subtitle"])}</text>',
    ]
    x_ticks = x_ticks_for(x_min, x_max)
    for metric in METRICS:
        heading_y, top, plot_height = panels[metric]
        bottom = top + plot_height
        plot = (left_margin, top, plot_width, plot_height)
        max_value = max(
            row[metric]["max"]
            for prefix in (left_prefix, right_prefix)
            for row in reports[prefix]["frontiers"]
        )
        y_max = nice_ceil(max_value * 1.10)
        y_step = nice_step(y_max, 5)
        parts.append(
            f'<text class="heading" x="{left_margin}" y="{heading_y}" text-anchor="start">{html.escape(config["metric_headings"][metric])}</text>'
        )
        for tick in frange(0, y_max, y_step):
            y = bottom - tick / y_max * plot_height
            parts.append(
                f'<line x1="{left_margin}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" stroke="{GRID_COLOR}" stroke-width="1"/>'
            )
            parts.append(
                f'<text class="tick" x="{left_margin - 10}" y="{y + 4:.2f}" text-anchor="end">{fmt_tick(tick)}</text>'
            )
        for tick in x_ticks:
            x = left_margin + (tick - x_min) / (x_max - x_min) * plot_width
            parts.append(
                f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{bottom}" stroke="{GRID_COLOR}" stroke-width="1"/>'
            )
            if metric == METRICS[-1]:
                parts.append(
                    f'<text class="tick" x="{x:.2f}" y="{bottom + 20}" text-anchor="middle">{fmt_tick(tick)}</text>'
                )
        parts.extend(
            [
                f'<line x1="{left_margin}" y1="{top}" x2="{left_margin}" y2="{bottom}" stroke="{AXIS_COLOR}" stroke-width="1.3"/>',
                f'<line x1="{left_margin}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="{AXIS_COLOR}" stroke-width="1.3"/>',
                f'<text class="axis-label" x="24" y="{top + plot_height / 2:.1f}" text-anchor="middle" transform="rotate(-90 24 {top + plot_height / 2:.1f})">{METRIC_AXIS[metric]}</text>',
            ]
        )
        for prefix in (left_prefix, right_prefix):
            report = reports[prefix]
            color = colors[prefix]
            x = [row["frontier_tokens"] / 1024 for row in report["frontiers"]]
            highs = [row[metric]["max"] for row in report["frontiers"]]
            lows = [row[metric]["min"] for row in report["frontiers"]]
            medians = [row[metric]["median"] for row in report["frontiers"]]
            if report["repeats"] > 1:
                band = svg_points(list(zip(x, highs)), plot, x_min, x_max, y_max)
                lower = svg_points(list(zip(reversed(x), reversed(lows))), plot, x_min, x_max, y_max)
                parts.append(
                    f'<polygon points="{band} {lower}" fill="{color}" fill-opacity="0.16" stroke="none"/>'
                )
            line = svg_points(list(zip(x, medians)), plot, x_min, x_max, y_max)
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" points="{line}"/>'
            )
        legend_x = right - 320
        legend_y = top + 14 if metric != "first_token_sec" else bottom - 72
        parts.append(
            f'<rect x="{legend_x - 10}" y="{legend_y - 6}" width="310" height="52" rx="5" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1"/>'
        )
        for index, prefix in enumerate((left_prefix, right_prefix)):
            report = reports[prefix]
            label = config["labels"].get(prefix, prefix)
            center = report["metrics"][metric]["median_run_mean"]
            y = legend_y + index * 22
            parts.append(
                f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 18}" y2="{y}" stroke="{colors[prefix]}" stroke-width="3"/>'
            )
            parts.append(
                f'<text class="legend" x="{legend_x + 26}" y="{y + 4}">{html.escape(label)} - {center:,.1f} {METRIC_UNITS[metric]}</text>'
            )
    parts.extend(
        [
            f'<text class="axis-label" x="{width / 2:.1f}" y="884" text-anchor="middle">Context frontier (K = 1,024)</text>',
        ]
    )
    footer_y = 922
    for line in config.get("footer", []):
        parts.append(
            f'<text class="footer" x="{width / 2:.1f}" y="{footer_y}" text-anchor="middle">{html.escape(line)}</text>'
        )
        footer_y += 18
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_campaign_png(reports: dict, config: dict, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "--png requires matplotlib; omit --png for the standard-library SVG"
        ) from exc
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(11, 11), sharex=True)
    fig.suptitle(config["title"], fontsize=18, fontweight="bold", y=0.985)
    fig.text(0.5, 0.945, config["subtitle"], ha="center", color="#4b5563")
    left_prefix = config["left_prefix"]
    right_prefix = config["right_prefix"]
    colors = {
        left_prefix: config.get("left_color", COLORS["default_left"]),
        right_prefix: config.get("right_color", COLORS["default_right"]),
    }
    for ax, metric in zip(axes, METRICS):
        x = [row["frontier_tokens"] / 1024 for row in reports[left_prefix]["frontiers"]]
        for prefix in (left_prefix, right_prefix):
            report = reports[prefix]
            values = [row[metric] for row in report["frontiers"]]
            center = report["metrics"][metric]["median_run_mean"]
            if report["repeats"] > 1:
                ax.fill_between(
                    x,
                    [row["min"] for row in values],
                    [row["max"] for row in values],
                    color=colors[prefix],
                    alpha=0.17,
                    linewidth=0,
                )
            label = config["labels"].get(prefix, prefix)
            ax.plot(
                x,
                [row["median"] for row in values],
                color=colors[prefix],
                linewidth=2,
                label=f"{label} - {center:,.1f} {METRIC_UNITS[metric]}",
            )
        ax.set_title(config["metric_headings"][metric], loc="left", fontsize=13, pad=10)
        ax.set_ylabel(METRIC_AXIS[metric])
        ax.grid(alpha=0.2)
        ax.legend(loc="lower right", framealpha=0.92)
        ax.margins(y=0.2)
    axes[-1].set_xlabel("Context frontier (K = 1,024)")
    axes[-1].set_xlim(min(x), max(x))
    fig.text(
        0.5,
        0.05,
        "\n".join(config.get("footer", [])),
        ha="center",
        va="center",
        fontsize=9,
        color="#4b5563",
        linespacing=1.6,
    )
    fig.subplots_adjust(top=0.90, bottom=0.14, left=0.1, right=0.97, hspace=0.42)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def render_single_svg(rows: list[dict], title: str, width: int = 960, height: int = 540) -> str:
    margin_left, margin_right, margin_top, margin_bottom = 82, 82, 66, 72
    plot = (
        margin_left,
        margin_top,
        width - margin_left - margin_right,
        height - margin_top - margin_bottom,
    )
    left, top, plot_width, plot_height = plot
    right = left + plot_width
    bottom = top + plot_height
    ctx = [row["ctx_tokens"] for row in rows]
    prefill_values = [row["prefill_tps"] for row in rows]
    gen_values = [row["gen_tps"] for row in rows]
    x_min, x_max = 0.0, float(max(ctx))
    prefill_max = nice_ceil(max(prefill_values) * 1.05)
    gen_max = nice_ceil(max(gen_values) * 1.05)
    x_step = nice_step(x_max - x_min, 6)
    x_ticks = list(frange(math.ceil(x_min / x_step) * x_step, x_max, x_step))
    prefill_step = nice_step(prefill_max, 5)
    gen_step = nice_step(gen_max, 5)
    prefill_ticks = list(frange(0, prefill_max, prefill_step))
    gen_ticks = list(frange(0, gen_max, gen_step))
    prefill_poly = svg_points(
        [(x, y) for x, y in zip(ctx, prefill_values)],
        plot,
        x_min,
        x_max,
        prefill_max,
    )
    gen_poly = svg_points(
        [(x, y) for x, y in zip(ctx, gen_values)], plot, x_min, x_max, gen_max
    )
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        ".title { font-size: 24px; font-weight: 700; fill: #1f2933; }",
        ".axis-label { font-size: 13px; font-weight: 600; fill: #334155; }",
        ".tick { font-size: 11px; fill: #64748b; }",
        ".legend { font-size: 12px; font-weight: 600; fill: #1f2933; }",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text class="title" x="{width / 2:.1f}" y="34" text-anchor="middle">{html.escape(title)}</text>',
    ]
    for tick in prefill_ticks:
        y = bottom - tick / prefill_max * plot_height
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" stroke="{GRID_COLOR}" stroke-width="1"/>'
        )
        parts.append(
            f'<text class="tick" x="{left - 10}" y="{y + 4:.2f}" text-anchor="end">{fmt_tick(tick)}</text>'
        )
    for tick in gen_ticks:
        y = bottom - tick / gen_max * plot_height
        parts.append(
            f'<text class="tick" x="{right + 10}" y="{y + 4:.2f}" text-anchor="start">{fmt_tick(tick)}</text>'
        )
    for tick in x_ticks:
        x = left + (tick - x_min) / (x_max - x_min) * plot_width
        parts.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{bottom}" stroke="{GRID_COLOR}" stroke-width="1"/>'
        )
        parts.append(
            f'<text class="tick" x="{x:.2f}" y="{bottom + 22}" text-anchor="middle">{fmt_tick(tick)}</text>'
        )
    parts.extend(
        [
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="{AXIS_COLOR}" stroke-width="1.3"/>',
            f'<line x1="{right}" y1="{top}" x2="{right}" y2="{bottom}" stroke="{AXIS_COLOR}" stroke-width="1.3"/>',
            f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="{AXIS_COLOR}" stroke-width="1.3"/>',
            f'<text class="axis-label" x="{width / 2:.1f}" y="{height - 20}" text-anchor="middle">ctx size</text>',
            f'<text class="axis-label" x="22" y="{top + plot_height / 2:.1f}" text-anchor="middle" transform="rotate(-90 22 {top + plot_height / 2:.1f})">prefill t/s</text>',
            f'<text class="axis-label" x="{width - 22}" y="{top + plot_height / 2:.1f}" text-anchor="middle" transform="rotate(90 {width - 22} {top + plot_height / 2:.1f})">generation t/s</text>',
            f'<polyline fill="none" stroke="#2563eb" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" points="{prefill_poly}"/>',
            f'<polyline fill="none" stroke="#dc2626" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" points="{gen_poly}"/>',
        ]
    )
    legend_x = right - 170
    legend_y = top + 18
    parts.extend(
        [
            f'<rect x="{legend_x - 14}" y="{legend_y - 18}" width="176" height="62" rx="6" fill="#ffffff" stroke="#cbd5e1"/>',
            f'<rect x="{legend_x}" y="{legend_y - 6}" width="12" height="12" fill="#2563eb"/>',
            f'<text class="legend" x="{legend_x + 22}" y="{legend_y + 5}">prefill</text>',
            f'<rect x="{legend_x}" y="{legend_y + 20}" width="12" height="12" fill="#dc2626"/>',
            f'<text class="legend" x="{legend_x + 22}" y="{legend_y + 31}">generation</text>',
        ]
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def derive_title(path: Path) -> str:
    words = path.stem.replace("_", " ").replace("-", " ").split()
    return (
        " ".join(
            word.upper() if word[0:1].lower() == "m" and word[1:].isdigit() else word.capitalize()
            for word in words
        )
        + " t/s"
    )


def self_test() -> None:
    def row(ctx, prefill, gen, first):
        return {
            "ctx_tokens": ctx,
            "prefill_tokens": ctx,
            "prefill_cached_tokens": 0,
            "prefill_tps": prefill,
            "gen_tokens": 128,
            "gen_tps": gen,
            "first_token_sec": first,
        }

    fields = list(REQUIRED_COLUMNS)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        datasets = {
            "e4m3": ([row(2048, 1000.0, 40.0, 2.0), row(4096, 950.0, 41.0, 4.2)],
                     [row(2048, 990.0, 39.5, 2.1), row(4096, 960.0, 40.5, 4.3)]),
            "nvfp4": ([row(2048, 1010.0, 39.0, 2.0), row(4096, 970.0, 39.5, 4.1)],
                      [row(2048, 1020.0, 39.5, 1.9), row(4096, 965.0, 40.0, 4.2)]),
        }
        for prefix, runs in datasets.items():
            for number, rows in enumerate(runs, 1):
                path = directory / f"{prefix}-{number}.csv"
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)
        config = dict(DEFAULTS)
        config["labels"] = dict(DEFAULTS["labels"])
        config["metric_headings"] = dict(DEFAULTS["metric_headings"])
        config["footer"] = list(DEFAULTS["footer"])
        reports = load_campaign(directory, "e4m3", "nvfp4")
        assert reports["e4m3"]["repeats"] == 2
        assert reports["nvfp4"]["frontiers"][0]["frontier_tokens"] == 2048
        summary = json.dumps(reports, indent=2) + "\n"
        assert "prefill_tps" in summary and "gen_tps" in summary and "first_token_sec" in summary
        (directory / "summary.json").write_text(summary, encoding="utf-8")
        write_tables(directory / "tables.md", reports, config)
        tables_text = (directory / "tables.md").read_text(encoding="utf-8")
        assert "E4M3 cache" in tables_text and "TTFT" in tables_text and "TTFT s" in tables_text
        svg = render_campaign_svg(reports, config)
        assert "<svg" in svg and "NVFP4 cache" in svg and "polyline" in svg and "Seconds" in svg
        single = render_single_svg(
            [row(2048, 1000.0, 40.0, 2.0), row(4096, 950.0, 41.0, 4.2)],
            "Sweep t/s",
        )
        assert "<svg" in single and "prefill" in single
    print("plot_bench self-test: ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", type=Path, help="single sweep CSV to plot")
    parser.add_argument("--data", type=Path, help="campaign directory with prefix-N.csv")
    parser.add_argument("-o", "--output", type=Path, help="SVG output path")
    parser.add_argument("--summary", type=Path, help="summary JSON output path")
    parser.add_argument("--tables", type=Path, help="tables markdown output path")
    parser.add_argument("--left-prefix", help="left CSV prefix, e.g. e4m3")
    parser.add_argument("--right-prefix", help="right CSV prefix, e.g. nvfp4")
    parser.add_argument("--left-label", help="left legend label")
    parser.add_argument("--right-label", help="right legend label")
    parser.add_argument("--title", help="graph title")
    parser.add_argument("--subtitle", help="graph subtitle")
    parser.add_argument("--heading", help="tables heading")
    parser.add_argument("--png", action="store_true", help="also write throughput.png")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.single:
        rows = read_rows(args.single)
        output = args.output or args.single.with_name(f"{args.single.stem}_ts.svg")
        title = args.title or derive_title(args.single)
        output.write_text(render_single_svg(rows, title), encoding="utf-8")
        print(f"wrote {output}")
        return 0
    if not args.data:
        parser.error("choose --single CSV, --data DIR, or --self-test")
    data = args.data
    config = load_config(data, args)
    reports = load_campaign(data, config["left_prefix"], config["right_prefix"])
    summary_path = args.summary or data / "summary.json"
    tables_path = args.tables or data / "tables.md"
    output = args.output or data / "throughput.svg"
    summary_path.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    write_tables(tables_path, reports, config)
    output.write_text(render_campaign_svg(reports, config), encoding="utf-8")
    if args.png:
        render_campaign_png(reports, config, data / "throughput.png")
    print(f"wrote {summary_path}, {tables_path}, {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
