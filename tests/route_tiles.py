"""Reconcile parallel route grouping with the single-block implementation."""

import argparse
import json
import re
from pathlib import Path
from statistics import median

SUCCESS = {
    f"Route tiles: {count} shapes, 4 distributions, 5 modes; every slot and expert tile verified"
    for count in (10, 13)
}


def analyze(text):
    rows = text.splitlines()
    if len(rows) != 801 or rows[-1] not in SUCCESS:
        raise ValueError("incomplete route trial")
    iterator = iter(rows)
    series = [{}, {}]
    minimum, selected = {}, {}
    for n in (256, 1024, 2048, 4096):
        for group in series:
            group[n] = []
        for case in range(4):
            samples = [[] for _ in range(5)]
            for run in range(10):
                for j in range(5):
                    mode = (j + run) % 5
                    label = f"rows={n} case={case} run={run} mode={mode} us="
                    line = next(iterator)
                    value = line[len(label) :]
                    if not (
                        line.startswith(label)
                        and re.fullmatch(r"[0-9]{1,10}\.[0-9]{5}", value)
                        and float(value) > 0
                    ):
                        raise ValueError("invalid trial at " + label)
                    samples[mode].append(float(value))
            for i, group in enumerate(series):
                group[n].append(
                    [median(values[5 * i : 5 * i + 5]) for values in samples]
                )
        minimum[n] = [
            min(100 * (1 - row[m] / row[0]) for group in series for row in group[n])
            for m in range(5)
        ]
        best = max(range(5), key=minimum[n].__getitem__)
        selected[n] = best if minimum[n][best] >= 3 - 1e-9 else 0
    return {"series": series, "minimum_pct": minimum, "selected": selected}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    print(
        json.dumps(
            analyze(parser.parse_args().log.read_text()), indent=2, allow_nan=False
        )
    )
