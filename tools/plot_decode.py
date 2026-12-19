#!/usr/bin/env python3
"""Render decode and first-token graphs from a GB10 decode CSV.

The CSV has one row per run, profile, and workload with the columns
`run`, `profile`, `case`, `median_decode_tok_s`, and `first_token_ms`.
Standard-library SVG is always written. `--png` optionally writes PNG when
Pillow is installed. `--self-test` runs offline with synthetic data.
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import tempfile
from pathlib import Path

DEFAULT_PROFILES = ("fast", "prior-sparse", "sparse-w2")
DEFAULT_CASES = ("tide", "code", "prose")
COLORS = {"fast": "#687789", "prior-sparse": "#9aa5b1", "sparse-w2": "#087f8c"}
TEXT_COLOR = "#1f2933"
MUTED_COLOR = "#64748b"
GRID_COLOR = "#e2e8f0"
AXIS_COLOR = "#334155"
REQUIRED = {"run", "profile", "case", "median_decode_tok_s", "first_token_ms"}


def read_rows(path: Path, run: str, profiles, cases) -> dict:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED.difference(reader.fieldnames or ())
        if missing:
            raise SystemExit(f"{path}: missing column(s): {', '.join(sorted(missing))}")
        selected = {}
        for row in reader:
            if row["run"] != run or row["profile"] not in profiles or row["case"] not in cases:
                continue
            key = (row["profile"], row["case"])
            if key in selected:
                raise SystemExit(f"{path}: duplicate row for {key}")
            for name in ("median_decode_tok_s", "first_token_ms"):
                value = float(row[name])
                if not math.isfinite(value) or value <= 0:
                    raise SystemExit(f"{path}: invalid {name} for {key}")
            selected[key] = row
        for profile in profiles:
            for case in cases:
                if (profile, case) not in selected:
                    raise SystemExit(f"{path}: missing row for {profile}/{case}")
        return selected


def nice_ceil(value: float) -> float:
    if value <= 0:
        return 1.0
    magnitude = 10 ** math.floor(math.log10(value))
    normalized = value / magnitude
    for step in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if normalized <= step:
            return step * magnitude
    return 10 * magnitude


def linear_axis(values: list[float]) -> tuple[list[float], float]:
    target = max(values) * 1.15
    raw = target / 6
    magnitude = 10 ** math.floor(math.log10(raw))
    normalized = raw / magnitude
    for step_factor in (1, 2, 2.5, 5, 10):
        if normalized <= step_factor:
            step = step_factor * magnitude
            break
    else:
        step = 10 * magnitude
    top = math.ceil(target / step) * step
    count = int(round(top / step))
    return [step * i for i in range(count + 1)], top


def linear_scale(value: float, y_max: float, top: float, bottom: float) -> float:
    return bottom - (value / y_max) * (bottom - top)


def log_scale(value: float, lo: float, hi: float, top: float, bottom: float) -> float:
    ratio = (math.log10(value) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    return bottom - ratio * (bottom - top)


def bar_value(row: dict, metric: str) -> float:
    return float(row[metric])


def render_svg(rows: dict, profiles, cases, metric: str, title: str, subtitle: str,
               y_label: str, log: bool = False, footer: str = "") -> str:
    width, height = 1120, 760
    left, right, top, bottom = 96, 48, 122, 116
    plot_w = width - left - right
    plot_h = height - top - bottom
    bottom_y = top + plot_h
    values = [bar_value(rows[(p, c)], metric) for p in profiles for c in cases]
    if log:
        y_lo = 10 ** math.floor(math.log10(min(values) * 0.85))
        y_hi = 10 ** math.ceil(math.log10(max(values) * 1.15))
        ticks = [t for t in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)
                 if y_lo <= t <= y_hi]
        scale = lambda v: log_scale(v, y_lo, y_hi, top, bottom_y)
        tick_label = lambda t: f"{t:g}"
    else:
        ticks, y_max = linear_axis(values)
        scale = lambda v: linear_scale(v, y_max, top, bottom_y)
        tick_label = lambda t: f"{t:.0f}"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="48" font-family="Arial, Helvetica, sans-serif" font-size="25" '
        f'font-weight="700" fill="{TEXT_COLOR}">{html.escape(title)}</text>',
        f'<text x="{left}" y="76" font-family="Arial, Helvetica, sans-serif" font-size="15" '
        f'fill="{MUTED_COLOR}">{html.escape(subtitle)}</text>',
    ]
    for tick in ticks:
        y = scale(tick)
        lines.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" '
                     f'stroke="{GRID_COLOR}" stroke-width="1"/>')
        lines.append(f'<text x="{left - 12}" y="{y + 5:.2f}" text-anchor="end" '
                     f'font-family="Arial, Helvetica, sans-serif" font-size="13" '
                     f'fill="{MUTED_COLOR}">{html.escape(tick_label(tick))}</text>')
    lines.append(f'<line x1="{left}" y1="{bottom_y}" x2="{left + plot_w}" y2="{bottom_y}" '
                 f'stroke="{AXIS_COLOR}" stroke-width="1.5"/>')
    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom_y}" '
                 f'stroke="{AXIS_COLOR}" stroke-width="1.5"/>')
    lines.append(f'<text x="26" y="{top + plot_h / 2}" transform="rotate(-90 26 {top + plot_h / 2})" '
                 f'text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="14" '
                 f'fill="{TEXT_COLOR}">{html.escape(y_label)}</text>')

    group_w = plot_w / len(cases)
    bar_gap = 8
    inner_pad = group_w * 0.13
    bar_w = (group_w - 2 * inner_pad - bar_gap * (len(profiles) - 1)) / len(profiles)
    for ci, case in enumerate(cases):
        group_x = left + ci * group_w
        center = group_x + group_w / 2
        for pi, profile in enumerate(profiles):
            row = rows[(profile, case)]
            value = bar_value(row, metric)
            x = group_x + inner_pad + pi * (bar_w + bar_gap)
            y = scale(value)
            h = bottom_y - y
            color = COLORS.get(profile, "#475569")
            lines.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{h:.2f}" '
                         f'fill="{color}" rx="2"/>')
            text = f"{value:.0f}" if value >= 100 else f"{value:.1f}"
            lines.append(f'<text x="{x + bar_w / 2:.2f}" y="{y - 7:.2f}" text-anchor="middle" '
                         f'font-family="Arial, Helvetica, sans-serif" font-size="12" '
                         f'fill="{TEXT_COLOR}">{text}</text>')
        lines.append(f'<text x="{center:.2f}" y="{bottom_y + 28}" text-anchor="middle" '
                     f'font-family="Arial, Helvetica, sans-serif" font-size="15" '
                     f'fill="{TEXT_COLOR}">{html.escape(case)}</text>')

    legend_y = height - 66
    legend_x = left
    for profile in profiles:
        color = COLORS.get(profile, "#475569")
        lines.append(f'<rect x="{legend_x}" y="{legend_y - 10}" width="14" height="14" fill="{color}" rx="2"/>')
        lines.append(f'<text x="{legend_x + 20}" y="{legend_y + 2}" font-family="Arial, Helvetica, sans-serif" '
                     f'font-size="13" fill="{TEXT_COLOR}">{html.escape(profile)}</text>')
        legend_x += 20 + 9 * len(profile) + 34
    if footer:
        lines.append(f'<text x="{left}" y="{height - 28}" font-family="Arial, Helvetica, sans-serif" '
                     f'font-size="12" fill="{MUTED_COLOR}">{html.escape(footer)}</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_png(rows: dict, profiles, cases, metric: str, title: str, subtitle: str,
               y_label: str, path: Path, log: bool = False, footer: str = "") -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise SystemExit("--png requires Pillow; omit --png for the standard-library SVG") from exc
    width, height = 1120, 760
    left, right, top, bottom = 96, 48, 122, 116
    plot_w = width - left - right
    plot_h = height - top - bottom
    bottom_y = top + plot_h
    values = [bar_value(rows[(p, c)], metric) for p in profiles for c in cases]
    if log:
        y_lo = 10 ** math.floor(math.log10(min(values) * 0.85))
        y_hi = 10 ** math.ceil(math.log10(max(values) * 1.15))
        ticks = [t for t in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)
                 if y_lo <= t <= y_hi]
        scale = lambda v: log_scale(v, y_lo, y_hi, top, bottom_y)
        tick_label = lambda t: f"{t:g}"
    else:
        ticks, y_max = linear_axis(values)
        scale = lambda v: linear_scale(v, y_max, top, bottom_y)
        tick_label = lambda t: f"{t:.0f}"
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 25)
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except OSError:
        title_font = font = small = bold = ImageFont.load_default()
    draw.text((left, 28), title, fill=TEXT_COLOR, font=title_font)
    draw.text((left, 68), subtitle, fill=MUTED_COLOR, font=font)
    for tick in ticks:
        y = scale(tick)
        draw.line((left, y, left + plot_w, y), fill=GRID_COLOR, width=1)
        label = tick_label(tick)
        box = draw.textbbox((0, 0), label, font=small)
        draw.text((left - 12 - (box[2] - box[0]), y - 7), label, fill=MUTED_COLOR, font=small)
    draw.line((left, bottom_y, left + plot_w, bottom_y), fill=AXIS_COLOR, width=2)
    draw.line((left, top, left, bottom_y), fill=AXIS_COLOR, width=2)
    group_w = plot_w / len(cases)
    bar_gap = 8
    inner_pad = group_w * 0.13
    bar_w = (group_w - 2 * inner_pad - bar_gap * (len(profiles) - 1)) / len(profiles)
    for ci, case in enumerate(cases):
        group_x = left + ci * group_w
        for pi, profile in enumerate(profiles):
            row = rows[(profile, case)]
            value = bar_value(row, metric)
            x = group_x + inner_pad + pi * (bar_w + bar_gap)
            y = scale(value)
            color = COLORS.get(profile, "#475569")
            draw.rounded_rectangle((x, y, x + bar_w, bottom_y), radius=2, fill=color)
            text = f"{value:.0f}" if value >= 100 else f"{value:.1f}"
            box = draw.textbbox((0, 0), text, font=small)
            draw.text((x + (bar_w - (box[2] - box[0])) / 2, y - 16), text, fill=TEXT_COLOR, font=small)
        box = draw.textbbox((0, 0), case, font=bold)
        draw.text((group_x + (group_w - (box[2] - box[0])) / 2, bottom_y + 10), case,
                  fill=TEXT_COLOR, font=bold)
    legend_x = left
    legend_y = height - 66
    for profile in profiles:
        draw.rounded_rectangle((legend_x, legend_y - 10, legend_x + 14, legend_y + 4), radius=2,
                               fill=COLORS.get(profile, "#475569"))
        draw.text((legend_x + 20, legend_y - 12), profile, fill=TEXT_COLOR, font=font)
        legend_x += 20 + 9 * len(profile) + 34
    label_img = Image.new("RGBA", (160, 24), (0, 0, 0, 0))
    ImageDraw.Draw(label_img).text((0, 2), y_label, fill=TEXT_COLOR, font=font)
    rotated = label_img.rotate(90, expand=True)
    image.paste(rotated, (8, int(top + plot_h / 2 - rotated.height / 2)), rotated)
    draw = ImageDraw.Draw(image)
    draw.text((left, height - 34), footer, fill=MUTED_COLOR, font=small)
    image.save(path)


def self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "decode.csv"
        path.write_text(
            "run,profile,case,median_decode_tok_s,first_token_ms\n"
            "run5,fast,tide,65.80,831.2\n"
            "run5,fast,code,72.44,117.5\n"
            "run5,fast,prose,64.27,117.4\n"
            "run5,sparse-w2,tide,70.18,853.4\n"
            "run5,sparse-w2,code,77.47,117.9\n"
            "run5,sparse-w2,prose,69.50,118.4\n",
            encoding="utf-8",
        )
        rows = read_rows(path, "run5", ("fast", "sparse-w2"), ("tide", "code", "prose"))
        decode = render_svg(rows, ("fast", "sparse-w2"), ("tide", "code", "prose"),
                            "median_decode_tok_s", "Decode", "Subtitle", "tok/s",
                            footer="Footer")
        prefill = render_svg(rows, ("fast", "sparse-w2"), ("tide", "code", "prose"),
                             "first_token_ms", "Prefill", "Subtitle", "ms", log=True)
        assert "<svg" in decode and "70.2" in decode and "65.8" in decode
        assert "<svg" in prefill and "831" in prefill and "853" in prefill and "polyline" not in prefill
    print("plot_decode self-test: ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--run", default="run5")
    parser.add_argument("--profiles", default=",".join(DEFAULT_PROFILES))
    parser.add_argument("--cases", default=",".join(DEFAULT_CASES))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--png", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.csv:
        parser.error("--csv is required")
    profiles = tuple(x for x in args.profiles.split(",") if x)
    cases = tuple(x for x in args.cases.split(",") if x)
    rows = read_rows(args.csv, args.run, profiles, cases)
    out = args.output_dir or args.csv.parent
    out.mkdir(parents=True, exist_ok=True)
    decode_footer = (
        "Source: decode.csv. Fixed MTP 3; all profiles use NANO_KV_CACHE=nvfp4; "
        "bars are medians of the two reversed-order passes. Repeatability floor +6.52%."
    )
    prefill_footer = (
        "Source: decode.csv. Lower is better. fast (sparse W2 off) is the max-prefill "
        "suggestion on NVFP4; sparse-w2 is the best decode setting."
    )
    decode_svg = render_svg(rows, profiles, cases, "median_decode_tok_s",
                            "GB10 decode on NVFP4: fast and sparse W2 settings",
                            "Fixed MTP 3, 128 greedy tokens, two reversed-order passes",
                            "Decode tokens/s", footer=decode_footer)
    prefill_svg = render_svg(rows, profiles, cases, "first_token_ms",
                             "GB10 first-token latency on NVFP4 (lower is better)",
                             "Same runs; log scale across prompt lengths",
                             "First-token ms", log=True, footer=prefill_footer)
    (out / "decode.svg").write_text(decode_svg, encoding="utf-8")
    (out / "prefill.svg").write_text(prefill_svg, encoding="utf-8")
    if args.png:
        render_png(rows, profiles, cases, "median_decode_tok_s",
                   "GB10 decode on NVFP4: fast and sparse W2 settings",
                   "Fixed MTP 3, 128 greedy tokens, two reversed-order passes",
                   "Decode tokens/s", out / "decode.png", footer=decode_footer.replace("Source: decode.csv. ", ""))
        render_png(rows, profiles, cases, "first_token_ms",
                   "GB10 first-token latency on NVFP4 (lower is better)",
                   "Same runs; log scale across prompt lengths",
                   "First-token ms", out / "prefill.png", log=True,
                   footer=prefill_footer.replace("Source: decode.csv. ", ""))
    print(f"wrote {out / 'decode.svg'} and {out / 'prefill.svg'}"
          + (" plus PNG files" if args.png else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
