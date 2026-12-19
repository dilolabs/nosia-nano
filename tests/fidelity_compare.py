"""Compare two local SparkModelBench v2 fidelity.json files and their result.json receipts."""

import argparse
import json
import math
import re
from pathlib import Path

if __package__:
    from . import sparkmodelbench as bench
else:
    import sparkmodelbench as bench


# v7.1 and v8 describe the same checkpoint tokenizer (see model.sha256).
TEKKEN_DECLARATIONS = {
    "Checkpoint tekken.json, Rust tokenizer and Mistral v15 chat format",
    "Tekken: tekken.json SHA-256 27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c; "
    "Rust tokenizer, Mistral chat template",
}


def high_precision(value, key):
    # A BF16 output head alone says nothing about the rest of the computation.
    if value.upper() in ("BF16", "FP16", "FP32"):
        return True
    bench.require(
        value.lower().startswith("reduced precision.")
        or re.match(r"(?i)(?:(?:nv|mx)?fp[48]|int[48]|q[48])\b", value),
        f"ambiguous {key}",
    )
    return False


def load(path):
    bench.require(path.name == "fidelity.json", "expected a raw fidelity.json")
    data = bench.read(path)
    summary = bench.validate_fidelity(data)
    result = bench.read(path.with_name("result.json"))
    bench.check_plan(result["protocol"])
    bench.equal(result["errors"], {}, "runner errors")
    requested = result["requested"]
    bench.require(isinstance(requested, list) and "fidelity" in requested, "missing fidelity request")
    bench.equal(result["lanes"]["fidelity"], summary, "fidelity in result.json")
    appliance = result["appliance"]
    bench.equal(result["model"], bench.MODEL, "model")
    bench.equal(appliance["model_revision"], bench.CHECKPOINT, "model_revision")
    info = {k: result[k] for k in ("trial", "suite", "model")}
    for key, value in info.items():
        if key in appliance or key == "model":
            bench.equal(appliance[key], value, key)
    for key in (
        "model_revision", "tokenizer", "quantisation", "kv_cache_dtype",
        "serving_engine", "serving_image",
    ):
        info[key] = appliance[key]
    for key, value in info.items():
        bench.require(
            isinstance(value, str)
            and value.isprintable()
            and "change me" not in value.lower()
            and value.strip().lower() not in ("", "unknown", "n/a", "none"),
            f"missing {key}",
        )
    bench.require(re.fullmatch("[0-9a-f]{40}", info["suite"]), "invalid suite")
    bench.require(
        re.fullmatch(r"(?:sha256:|Local binary SHA256 )[0-9a-f]{64}", info["serving_image"]),
        "invalid serving_image digest",
    )
    weights = high_precision(info["quantisation"], "quantisation")
    cache = high_precision(info["kv_cache_dtype"], "kv_cache_dtype")
    info["high_precision"] = weights and cache
    return info, data["chunks"]


def metrics(rows, other, label):
    tokens = sum(r["scored_tokens"] for r in rows)
    sum_a, sum_b = (math.fsum(r["nll_sum"] for r in group) for group in (rows, other))
    a, b = sum_a / tokens, sum_b / tokens
    ppl_a, ppl_b = (math.exp(min(mean, 50)) for mean in (a, b))
    return {
        "chunks": len(rows),
        "scored_tokens": tokens,
        "candidate_nll_sum": sum_a,
        f"{label}_nll_sum": sum_b,
        "candidate_nll": a,
        f"{label}_nll": b,
        "delta_nll": a - b,
        "candidate_ppl": ppl_a,
        f"{label}_ppl": ppl_b,
        "ppl_ratio": ppl_a / ppl_b,
        "max_abs_chunk_delta_nll": max(
            abs(x["nll_sum"] - y["nll_sum"]) / x["scored_tokens"]
            for x, y in zip(rows, other)
        ),
    }


def compare(candidate, baseline, diagnostic):
    a, rows = load(candidate)
    b, other = load(baseline)
    bench.require(a["trial"] != b["trial"], "need distinct trials")
    if diagnostic:
        bench.require(
            not a["high_precision"] and not b["high_precision"],
            "diagnostics require two reduced-precision runs",
        )
    else:
        bench.require(
            b["high_precision"],
            "reference requires high precision; use --diagnostic for reduced pairs",
        )
    if a["tokenizer"] != b["tokenizer"]:
        # Ignore the trailing C4 settings only for the historical diagnostic.
        names = {run["tokenizer"].partition(". ")[0] for run in (a, b)}
        bench.require(diagnostic and names == TEKKEN_DECLARATIONS, "inconsistent tokenizer")
    for x, y in zip(rows, other):
        for key in ("id", "bucket", "category", "prompt_tokens", "scored_tokens"):
            bench.equal(x.get(key), y.get(key), f"{key} for {x['id']}")

    label = "peer" if diagnostic else "reference"
    return {
        "mode": "diagnostic_only" if diagnostic else "high_precision_reference",
        "candidate": a,
        label: b,
        "corpus_sha256": bench.CORPUS_SHA,
        "api_mode": "echo",
        "skip_tokens": 32,
        "groups": {
            "short": metrics(rows[:-1], other[:-1], label),
            "long_32k": metrics(rows[-1:], other[-1:], label),
            "overall": metrics(rows, other, label),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--candidate", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference", type=Path, help="external high-precision fidelity.json")
    mode.add_argument("--diagnostic", type=Path, help="reduced-precision peer fidelity.json")
    args = parser.parse_args()
    try:
        report = compare(args.candidate, args.reference or args.diagnostic, bool(args.diagnostic))
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        parser.exit(2, f"invalid comparison: {exc}\n")


if __name__ == "__main__":
    main()
