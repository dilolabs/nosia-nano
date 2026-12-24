"""Verify warmed 32K and 500K MTP runs against earlier HTTP prompts."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

LENGTHS = (32768, 500000)
MAX_DRAFTS = 7  # engine::VERIFY - 1, reached only by copied drafts


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fields(pairs):
    obj = dict(pairs)
    require(len(pairs) == len(obj), "duplicate field")
    return obj


def read(text):
    return json.loads(text, object_pairs_hook=fields)


def digest(ids, compact):
    raw = json.dumps(ids, separators=(",", ":") if compact else None)
    return hashlib.sha256(raw.encode()).hexdigest()


def references(speed, prefix):
    require(
        speed["version"] == "Nosia Nano 7.3.0"
        and speed["settings"]["context"] == 524288,
        "wrong speed control",
    )
    require(
        prefix["policy"] == "adaptive" and prefix["sessions"] == 4,
        "wrong prefix control",
    )
    large = prefix["cases"]["fork"]
    small = speed["warmup"]["prefill_32k"]
    require(
        large["cold"]["text"] == large["warm"]["text"]
        and large["cold"]["usage"]["completion_tokens"] == 64,
        "500K control mismatch",
    )
    require(
        small["usage"]["completion_tokens"] == 8
        and small["usage"]["prompt_tokens"] == 32768,
        "32K control mismatch",
    )
    return {
        32768: (
            speed["settings"]["workloads"]["prefill_32k"]["prompt_sha256"],
            small["text"],
        ),
        500000: (large["prompt_sha256"], large["cold"]["text"]),
    }


def valid_ids(ids, length):
    require(
        isinstance(ids, list)
        and len(ids) == length
        and all(type(t) is int and 0 <= t < 262144 for t in ids),
        "bad token ID",
    )


def prompts(text, refs, offline):
    case = "suffix_prompt_ids" if offline else "gpu_suffix_history"
    text = text.replace(f"test gpu_tests::{case} ... ", "")
    before, end, tail = text.partition("\ntest result:")
    require(
        end
        and tail.startswith(" ok. 1 passed; 0 failed; 0 ignored;")
        and "suffix_" not in tail
        and "test result:" not in tail,
        "missing test success",
    )
    records = [line for line in before.splitlines() if line.startswith("suffix_")]
    require(len(records) == (2 if offline else 50), "unexpected number of observations")
    it = iter(records)
    result = {}
    for n in LENGTHS:
        tag, raw = next(it).split(" ", 1)
        require(tag == "suffix_input", "missing prompt")
        ids = read(raw)
        valid_ids(ids, n)
        expected, reference = refs[n]
        require(
            digest(ids, n == 32768) == expected and bool(reference), "prompt mismatch"
        )
        if offline:
            result[n] = expected
        else:
            result[n] = [next(it) for _ in range(24)]
    return result


def trace_counts(trace):
    require(isinstance(trace, list) and trace, "missing MTP trace")
    remaining = 63
    proposed = accepted = 0
    for pair in trace:
        require(
            isinstance(pair, list)
            and len(pair) == 2
            and all(type(v) is int for v in pair),
            "invalid MTP step",
        )
        draft, good = pair
        require(0 <= good <= draft <= min(MAX_DRAFTS, remaining - 1), "impossible MTP step")
        proposed += draft
        accepted += good
        remaining -= 1 + good
    require(remaining == 0 and proposed > 0, "incorrect number of intervals")
    return proposed, accepted


def summarize(text, refs):
    result = {}
    for n, lines in prompts(text, refs, False).items():
        inp, expected = refs[n]
        control = None
        it = iter(lines)
        series = []
        for s in range(2):
            samples = [[], []]
            for run in range(6):
                for j in range(2):
                    parallel = bool((j + run + s) % 2)
                    tag, raw = next(it).split(" ", 1)
                    row = read(raw)
                    require(
                        tag == "suffix_run"
                        and row["parallel"] is parallel
                        and all(
                            type(row[k]) is int and row[k] == v
                            for k, v in (("series", s), ("length", n), ("run", run))
                        ),
                        "trial order",
                    )
                    seconds = row["seconds"]
                    require(
                        type(seconds) in (float, int)
                        and math.isfinite(seconds)
                        and seconds > 0,
                        "bad decode time",
                    )
                    ids, trace, answer = row["ids"], row["trace"], row["text"]
                    valid_ids(ids, 64)
                    require(
                        2 not in ids
                        and isinstance(answer, str)
                        and (
                            answer.startswith(expected)
                            if n == 32768
                            else answer == expected
                        ),
                        "wrong text or EOS",
                    )
                    drafted, good = trace_counts(trace)
                    if control is None:
                        control = ids, trace, answer
                    require(
                        control == (ids, trace, answer),
                        "changed IDs, MTP trace or text",
                    )
                    if run:
                        samples[int(parallel)].append(seconds)
            serial, parallel_time = map(median, samples)
            series.append(
                {
                    "reference_s": serial,
                    "parallel_s": parallel_time,
                    "reference_tokens_s": 63 / serial,
                    "parallel_tokens_s": 63 / parallel_time,
                    "gain_pct": 100 * (serial / parallel_time - 1),
                }
            )
        result[n] = {
            "prompt_sha256": inp,
            "ids_sha256": digest(ids, True),
            "proposed": drafted,
            "accepted": good,
            "series": series,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--speed", required=True, type=Path)
    parser.add_argument("--prefix", required=True, type=Path)
    parser.add_argument("--prompts-only", action="store_true")
    args = parser.parse_args()
    try:
        refs = references(read(args.speed.read_text()), read(args.prefix.read_text()))
        text = args.log.read_text()
        result = (
            prompts(text, refs, True) if args.prompts_only else summarize(text, refs)
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError) as err:
        parser.error(str(err))
