"""Reconcile the 512K and 1M GPU boundary test logs without loading a model."""

import argparse
import base64
import codecs
import hashlib
import json
import math
import os
import re
import unittest
from pathlib import Path

LONG = 524288
PAGED = 1048576
PHASES = ("load", "target", "prefill", "fork", "decode")
TEKKEN_SHA256 = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tekken(path):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == TEKKEN_SHA256, "unexpected tokenizer")
    data = json.loads(raw)
    special = [item["token_str"].encode() for item in data["special_tokens"]]
    ordinary = [
        base64.b64decode(item["token_bytes"], validate=True) for item in data["vocab"]
    ]
    require(
        len(special) == 1000 and len(ordinary) == 261144, "unexpected tokenizer size"
    )
    return special + ordinary


def visible(ids, pieces):
    # boundary_prompt ends with END_THINK. Mirror Reply::push, leaving
    # incomplete trailing UTF-8 bytes pending at the generation limit.
    thinking = False
    raw = bytearray()
    for token in ids:
        if token in (34, 35):
            thinking = token == 34
        elif not thinking:
            raw.extend(pieces[token])
    return codecs.getincrementaldecoder("utf-8")("replace").decode(raw, final=False)


def unique(pairs):
    fields = dict(pairs)
    require(len(fields) == len(pairs), "duplicate field")
    return fields


def rust_log(text, test, first_tag):
    lines = text.splitlines()
    outcomes = [line for line in lines if line.startswith("test result:")]
    require(len(outcomes) == 1, "expected one Rust test result")
    outcome = re.fullmatch(
        r"test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; [0-9]+ filtered out; finished in ([0-9]+\.[0-9]+)s",
        outcomes[0],
    )
    require(
        outcome and math.isfinite(float(outcome[1])),
        "expected one successful timed Rust test",
    )
    prefix = f"test gpu_tests::{test} ... "
    starts = [line for line in lines if line.startswith("test ") and " ... " in line]
    require(len(starts) == 1 and starts[0].startswith(prefix), "wrong Rust test")
    require(
        lines.count("ok") == 1
        and "FAILED" not in lines
        and lines.index("ok") < lines.index(outcomes[0]),
        "missing Rust test completion",
    )
    start, end = lines.index(starts[0]), lines.index("ok")
    require(start < end, "early Rust test completion")
    # libtest can print the status prefix beside the first stderr record.
    lines[start] = lines[start].removeprefix(prefix)
    require(
        not lines[start] or lines[start].startswith(first_tag + " "),
        "unexpected Rust test prefix",
    )
    for i, line in enumerate(lines):
        if line.partition(" ")[0] in ("archive", "memory", "boundary"):
            require(start <= i < end, "record outside Rust test")
    return lines[start:end], float(outcome[1])


def raw_tokens(ids):
    require(
        isinstance(ids, list)
        and len(ids) == 32
        and all(type(i) is int and 0 <= i < 262144 and i != 2 for i in ids),
        "invalid raw tokens",
    )
    return ids


def parse_depths(text, context, pieces):
    lines, _ = rust_log(text, "gpu_archive_depths", "archive")
    cases = [
        (10, "LIME-29184"),
        (50, "RUBY-63502"),
        (90, "JADE-35761"),
        (99, "GOLD-80496"),
    ]
    rows = []
    for line in lines:
        tag, _, payload = line.partition(" ")
        require(tag not in ("boundary", "memory"), "mixed retrieval evidence")
        if tag != "archive":
            continue
        require(len(rows) < len(cases), "extra archive record")
        depth, code = cases[len(rows)]
        row = json.loads(payload, object_pairs_hook=unique)
        require(
            isinstance(row, dict)
            and row.keys()
            == {
                "pid",
                "context",
                "depth_pct",
                "position",
                "expected",
                "ids",
                "replay_ids",
                "answer",
                "hit",
            },
            "unexpected archive fields",
        )
        require(
            all(
                type(row[k]) is int for k in ("pid", "context", "depth_pct", "position")
            )
            and row["pid"] > 0
            and (not rows or row["pid"] == rows[0]["pid"])
            and row["context"] == context
            and row["depth_pct"] == depth
            and row["position"] == context * depth // 100
            and row["expected"] == code,
            "wrong archive position, process or code",
        )
        ids = raw_tokens(row["ids"])
        require(ids == raw_tokens(row["replay_ids"]), "prefix replay mismatch")
        answer = visible(ids, pieces)
        require(
            row["hit"] is True
            and answer == row["answer"]
            and re.match(r"\s*" + re.escape(code) + r"(?![\w-])", answer),
            "incorrect decoded archive answer",
        )
        rows.append(row)
    require(len(rows) == len(cases), "missing archive depth")
    return rows


def parse(text, context, limit):
    test = "gpu_matched_512k" if context != limit else "gpu_context_boundary"
    lines, duration = rust_log(text, test, "memory")
    phases = {}
    record = None
    pid = None
    for line in lines:
        tag, _, payload = line.partition(" ")
        require(tag != "archive", "unexpected archive evidence")
        if tag not in ("memory", "boundary"):
            continue
        require(record is None, "misordered boundary evidence")
        row = json.loads(payload, object_pairs_hook=unique)
        require(isinstance(row, dict), "malformed reading")
        if pid is None:
            pid = row.get("pid")
        require(
            type(row.get("pid")) is int
            and row["pid"] == pid > 0
            and type(row.get("context")) is int
            and row.get("context") == context,
            "mixed context or process",
        )
        if tag == "boundary":
            require(
                row.keys()
                == {
                    "pid",
                    "context",
                    "limit",
                    "prompt_tokens",
                    "sessions",
                    "ids",
                    "answer",
                    "drafts",
                    "accepted",
                },
                "unexpected boundary fields",
            )
            record = row
            continue
        require(
            row.keys()
            == {
                "pid",
                "context",
                "phase",
                "elapsed_s",
                "samples",
                "gpu_samples",
                "peak_process_mib",
                "min_available_kib",
                "min_swap_free_kib",
            },
            "unexpected memory fields",
        )
        phase = row.get("phase")
        require(phase in PHASES and phase not in phases, "unexpected phase")
        seconds = row.get("elapsed_s")
        require(
            type(seconds) in (float, int) and 1e-9 <= seconds < math.inf,
            "invalid elapsed time",
        )
        for key in (
            "samples",
            "gpu_samples",
            "min_swap_free_kib",
            "min_available_kib",
            "peak_process_mib",
        ):
            require(
                type(row.get(key)) is int
                and row[key] >= (0 if key == "min_swap_free_kib" else 1),
                f"invalid {key}",
            )
        require(
            row["samples"] >= 2
            # The first and final reads are unconditional; each additional
            # sample requires a full 250 ms wait in memory_probe::measure.
            and (row["samples"] - 2) * 0.25 <= seconds + 0.01
            and row["gpu_samples"] <= row["samples"]
            and (phase == "load" or row["gpu_samples"] == row["samples"]),
            "incomplete memory evidence",
        )
        phases[phase] = row
    require(record is not None and tuple(phases) == PHASES, "incomplete test")
    # Rust's test harness prints elapsed time rounded to centiseconds. All
    # phases run sequentially within the test, with probing overhead between them.
    require(
        sum(p["elapsed_s"] for p in phases.values()) <= duration + 0.01,
        "phase times exceed test duration",
    )
    require(
        all(type(record.get(k)) is int for k in ("limit", "prompt_tokens", "sessions"))
        and record.get("limit") == limit
        and record.get("prompt_tokens") == limit - 32
        and record.get("sessions") == 2,
        "unexpected test dimensions",
    )
    ids = raw_tokens(record.get("ids"))
    answer = record.get("answer")
    require(
        isinstance(answer, str) and re.match(r"\s*BLUE-48217(?![\w-])", answer),
        "incorrect archive code",
    )
    drafted, accepted = record.get("drafts"), record.get("accepted")
    # Two equal rows, 31 decode intervals each. Only the last step can
    # be unpaired, if a single interval remains in each row.
    require(
        type(drafted) is type(accepted) is int
        # A pair requires at least two remaining intervals, so even when
        # every draft is rejected the last token cannot have a proposal.
        and 0 < drafted <= 60
        and 0 <= accepted <= drafted
        and drafted % 2 == accepted % 2 == 0
        and drafted + accepted in (60, 62),
        "inconsistent MTP counts",
    )
    return {
        "phases": phases,
        # A unified-memory machine reports the same physical memory through
        # several interfaces. Do not combine process and host readings.
        "peak_process_mib": max(p["peak_process_mib"] for p in phases.values()),
        "min_available_kib": min(p["min_available_kib"] for p in phases.values()),
        "min_swap_free_kib": min(p["min_swap_free_kib"] for p in phases.values()),
        "decode_intervals_per_session": len(ids) - 1,
        "prompt_tokens_s": (limit - 32) / phases["prefill"]["elapsed_s"],
        "aggregate_decode_tokens_s": 62 / phases["decode"]["elapsed_s"],
        "mtp_acceptance": accepted / drafted,
        "boundary": record,
    }


def compare(long, matched, full, *, pieces):
    base = parse(long, LONG, LONG)
    paged = parse(matched, PAGED, LONG)
    largest = parse(full, PAGED, PAGED)
    for report in (base, paged, largest):
        record = report["boundary"]
        require(
            visible(record["ids"], pieces) == record["answer"], "Tekken answer mismatch"
        )
    for key in ("ids", "answer", "drafts", "accepted"):
        require(
            base["boundary"][key] == paged["boundary"][key],
            f"512K {key} mismatch",
        )
    return {
        "long_512k": base,
        "paged_512k": paged,
        "paged_1m": largest,
        "matched_prefill_change_pct": 100
        * (paged["prompt_tokens_s"] / base["prompt_tokens_s"] - 1),
        "matched_decode_change_pct": 100
        * (paged["aggregate_decode_tokens_s"] / base["aggregate_decode_tokens_s"] - 1),
    }


def self_test():
    test = unittest.TestCase()

    def log(context, limit, *, pid=124):
        readings = []
        for phase in ("load", "target", "prefill", "fork", "decode"):
            sample = {
                "context": context,
                "phase": phase,
                "pid": pid,
                "elapsed_s": 2.0,
                "min_available_kib": 10000000,
                "min_swap_free_kib": 0,
                "peak_process_mib": 88000,
                "samples": 5,
                "gpu_samples": 4 if phase == "load" else 5,
            }
            readings.append("memory " + json.dumps(sample))
        record = {
            "context": context,
            "pid": pid,
            "limit": limit,
            "prompt_tokens": limit - 32,
            "ids": list(range(1024, 1056)),
            "drafts": 40,
            "accepted": 20,
            "sessions": 2,
            "answer": "BLUE-48217\n",
        }
        name = "gpu_context_boundary" if context == limit else "gpu_matched_512k"
        readings[0] = f"test gpu_tests::{name} ... " + readings[0]
        readings.extend(
            [
                "boundary " + json.dumps(record),
                "ok",
                "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 142 filtered out; finished in 15.18s",
            ]
        )
        return "\n".join(readings)

    base = log(524288, 524288)
    matched = log(1048576, 524288)
    full = log(1048576, 1048576)
    # 1055 and 1056 decode alike: the matched run must still compare raw IDs.
    sample_pieces = {i: b"" for i in range(1024, 1057)}
    sample_pieces[1024] = b"BLUE-48217\n"

    def checked(*logs):
        return compare(*logs, pieces=sample_pieces)

    result = checked(base, matched, full)
    test.assertEqual(
        checked(base.replace(" ... memory", " ... \nmemory"), matched, full),
        result,
    )
    test.assertEqual(result["paged_1m"]["prompt_tokens_s"], 524272)
    test.assertEqual(result["paged_512k"]["aggregate_decode_tokens_s"], 31)
    test.assertEqual(result["long_512k"]["mtp_acceptance"], 0.5)
    test.assertEqual(result["matched_prefill_change_pct"], 0.0)
    test.assertEqual(result["paged_1m"]["phases"]["fork"]["peak_process_mib"], 88000)
    test.assertEqual(result["paged_1m"]["peak_process_mib"], 88000)
    test.assertEqual(result["paged_512k"]["min_available_kib"], 10000000)
    test.assertEqual(result["paged_512k"]["min_swap_free_kib"], 0)
    test.assertEqual(result["paged_512k"]["decode_intervals_per_session"], 31)
    test.assertEqual(result["paged_512k"]["prompt_tokens_s"], 262128)
    # Enumerate reachable counters for two identical sequences. A rejected
    # draft consumes one interval. With only one left, speculation is off.
    states = {(31, 0)}
    possible = set()
    while states:
        following = set()
        for left, accepted in states:
            if left <= 1:
                possible.add((2 * (31 - left) - accepted, accepted))
            else:
                following.add((left - 1, accepted))
                following.add((left - 2, accepted + 2))
        states = following
    for drafted in range(0, 64, 2):
        for accepted in range(0, 34, 2):
            if drafted + accepted not in (60, 62):
                continue
            trial = matched.replace('"drafts": 40', f'"drafts": {drafted}').replace(
                '"accepted": 20', f'"accepted": {accepted}'
            )
            if (drafted, accepted) in possible:
                parse(trial, PAGED, LONG)
            else:
                with test.assertRaisesRegex(ValueError, "MTP counts"):
                    parse(trial, PAGED, LONG)
    for misplaced in (
        "ok\n" + matched.replace("\nok\n", "\n"),
        matched.replace("\nok\n", "\n") + "\nok",
        matched.replace("\nboundary ", "\nok\nboundary ").replace(
            "\nok\ntest", "\ntest"
        ),
        matched.replace(" ... memory", " ... FAILED\nmemory"),
        matched.replace(
            "\nok\n", "\ntest gpu_tests::gpu_context_boundary ... ok\nok\n"
        ),
    ):
        with test.assertRaisesRegex(ValueError, "Rust test"):
            checked(base, misplaced, full)
    varied = matched.replace(
        '"peak_process_mib": 88000', '"peak_process_mib": 89000', 1
    )
    varied = varied.replace(
        '"min_available_kib": 10000000', '"min_available_kib": 1', 1
    )
    varied = varied.replace('"elapsed_s": 2.0', '"elapsed_s": 3.0', 3)
    changed = checked(base, varied, full)
    test.assertEqual(changed["paged_512k"]["peak_process_mib"], 89000)
    test.assertEqual(changed["paged_512k"]["min_available_kib"], 1)
    test.assertAlmostEqual(changed["matched_prefill_change_pct"], -100 / 3)
    test.assertEqual(changed["matched_decode_change_pct"], 0)
    for bad in (
        base,
        full,
        matched.replace("gpu_matched_512k", "gpu_context_boundary"),
        matched.replace("test gpu_tests::gpu_matched_512k ... ", ""),
        matched.replace("15.18s", "1.18s"),
        matched.replace("15.18s", "15.18s FAILED"),
        matched.replace("15.18s", "infs"),
        matched.replace('"phase": "decode"', '"phase": "decode", "untracked": NaN'),
        matched.replace(
            '"min_available_kib": 10000000',
            '"min_available_kib": 10000000, "untracked": 2',
        ),
        matched.replace('"sessions": 2', '"sessions": 2, "profile": "other"'),
        matched.replace('"elapsed_s": 2.0', '"elapsed_s": 0.01'),
        matched.replace('"samples": 5', '"samples": 999999'),
        matched.replace("ok\ntest result:", "FAILED\ntest result:"),
        matched.replace("BLUE-48217", "BLUE-482170"),
        matched.replace('"drafts": 40', '"drafts": 0'),
        matched.replace('"sessions": 2', '"sessions": 2.0'),
        matched.replace('"context": 1048576', '"context": 1048576.0'),
        matched.replace('"limit": 524288', '"limit": 524288.0'),
        matched.replace('"prompt_tokens": 524256', '"prompt_tokens": 524256.0'),
        matched.replace('"samples": 5', '"samples": 1')
        .replace('"gpu_samples": 5', '"gpu_samples": 1')
        .replace('"gpu_samples": 4', '"gpu_samples": 1'),
        "\n".join([matched.splitlines()[-1], *matched.splitlines()[:-1]]),
        matched.replace('"accepted": 20', '"accepted": 44'),
        matched.replace('"accepted": 20', '"accepted": 22'),
        matched.replace('"drafts": 40', '"drafts": 42'),
        matched.replace('"elapsed_s": 2.0', '"elapsed_s": NaN'),
        matched.replace('"min_available_kib": 10000000', '"min_available_kib": -1'),
        matched.replace('"gpu_samples": 5', '"gpu_samples": 4'),
        matched.replace('"pid": 124', '"pid": 999', 1),
        matched.replace('"prompt_tokens": 524256', '"prompt_tokens": 524255'),
        matched.replace('"drafts": 40', '"drafts": 40, "drafts": 40'),
        matched.replace('"elapsed_s": 2.0', '"elapsed_s": 5e-324'),
        matched.replace('"peak_process_mib": 88000', '"peak_process_mib": 0'),
        matched.replace("memory ", "", 1),
        matched.replace("1 passed", "0 passed"),
        matched + "\n" + matched,
    ):
        with test.assertRaises(ValueError):
            checked(base, bad, full)
    with test.assertRaisesRegex(ValueError, "512K ids mismatch"):
        checked(base, matched.replace("1055]", "1056]"), full)
    with test.assertRaises(ValueError):
        checked(base, matched, full.replace("1024, 1025", "2, 1025"))
    with test.assertRaisesRegex(ValueError, "Tekken"):
        checked(base, matched, full.replace("1024, 1025", "1025, 1025"))
    with test.assertRaisesRegex(ValueError, "Tekken"):
        checked(
            base, matched, full.replace("BLUE-48217", "BLUE-48217 followed by text")
        )
    # A trailing partial character is still pending when the length cap is hit.
    test.assertEqual(
        visible(
            [0, 34, 1, 35, 2_000, 3, 4],
            {0: b"a", 1: b"b", 2000: b"\xc3", 3: b"\xa9", 4: b"\xe2"},
        ),
        "aé",
    )
    test.assertEqual(visible([0, 1], {0: b"\xff", 1: b"x"}), "\ufffdx")
    with test.assertRaisesRegex(ValueError, "tokenizer"):
        tekken(Path(__file__))

    def archive(context):
        rows = []
        for i, (depth, code) in enumerate(
            [
                (10, "LIME-29184"),
                (50, "RUBY-63502"),
                (90, "JADE-35761"),
                (99, "GOLD-80496"),
            ]
        ):
            sample_pieces[1100 + i] = code.encode()
            ids = [1100 + i] + [1025] * 31
            row = dict(
                pid=125,
                context=context,
                depth_pct=depth,
                position=context * depth // 100,
                expected=code,
                ids=ids,
                replay_ids=ids,
                answer=code,
                hit=True,
            )
            rows.append("archive " + json.dumps(row))
        return "test gpu_tests::gpu_archive_depths ... " + "\n".join(
            rows + ["ok", base.splitlines()[-1]]
        )

    for size in (LONG, PAGED):
        good = archive(size)

        def check(text):
            return parse_depths(text, size, sample_pieces)

        test.assertEqual(len(check(good)), 4)
        test.assertEqual(
            check(good.replace(" ... archive", " ... \narchive")), check(good)
        )
        lines = good.splitlines()
        for bad in (
            archive(LONG if size == PAGED else PAGED),
            good.replace('"position": ', '"position": 3, "position": ', 1),
            good.replace('"depth_pct": 90', '"depth_pct": 50'),
            good.replace('"pid": 125', '"pid": 126', 1),
            good.replace("LIME-29184", "LIME-291840"),
            good.replace('"answer": "GOLD-80496"', '"answer": "GOLD-80496!"'),
            good.replace('"hit": true', '"hit": 1'),
            good.replace('"ids": [1100', '"ids": [1101'),
            good.replace('"replay_ids": [1100', '"replay_ids": [1101'),
            good.replace("1025, 1025", "1025, 2"),
            good.replace("1 passed", "0 passed"),
            good.replace("gpu_archive_depths", "gpu_context_boundary"),
            "\n".join(lines[:1] + lines[2:]),
            "\n".join(lines[:1] + lines[1:2] + lines[1:]),
            "\n".join(lines[0:1] + [lines[2], lines[1]] + lines[3:]),
            good + "\n" + lines[1],
            good + "\n" + good,
        ):
            with test.assertRaises(ValueError):
                check(bad)
    print("context comparison self-test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--depths", nargs=2, type=Path, metavar=("LONG", "FULL"))
    mode.add_argument(
        "--compare", nargs=3, type=Path, metavar=("LONG", "MATCHED", "FULL")
    )
    parser.add_argument("--tekken", type=Path, default=os.environ.get("TEKKEN_JSON"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        try:
            path = args.tekken
            if path is None and os.environ.get("NANO_TEST_DIR"):
                path = Path(os.environ["NANO_TEST_DIR"]) / "tekken.json"
            require(path is not None, "provide --tekken, TEKKEN_JSON or NANO_TEST_DIR")
            pieces = tekken(path)
            if args.depths:
                report = {
                    "long_512k": parse_depths(args.depths[0].read_text(), LONG, pieces),
                    "paged_1m": parse_depths(args.depths[1].read_text(), PAGED, pieces),
                }
            else:
                report = compare(
                    *(log.read_text() for log in args.compare), pieces=pieces
                )
            report["tekken_sha256"] = TEKKEN_SHA256
            print(json.dumps(report, indent=2, allow_nan=False))
        except (OSError, ValueError, OverflowError) as error:
            parser.error(str(error))
