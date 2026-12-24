import hashlib
import json
import unittest

from suffix_history import summarize, trace_counts


def example():
    rows = []
    refs = {}
    for n in (32768, 500000):
        ids = [1, 3] + [1100] * (n - 5) + [4, 34, 35]
        rows.append("suffix_input " + json.dumps(ids))
        raw = json.dumps(ids, separators=(",", ":")) if n == 32768 else json.dumps(ids)
        refs[n] = (hashlib.sha256(raw.encode()).hexdigest(), "tides")
        for series in range(2):
            for run in range(6):
                for index in range(2):
                    parallel = (series + run + index) % 2 == 1
                    row = {
                        "length": n,
                        "series": series,
                        "run": run,
                        "parallel": parallel,
                        "seconds": 100 if run == 0 else 0.9 if parallel else 1.0,
                        "ids": [1100] * 64,
                        "trace": [[2, 2]] * 21,
                        "text": "tides",
                    }
                    rows.append("suffix_run " + json.dumps(row))
    rows.append("test result: ok. 1 passed; 0 failed; 0 ignored;")
    return "\n".join(rows), refs


class Compare(unittest.TestCase):
    def test_orders_both_series_and_discards_warmup(self):
        log, refs = example()
        data = summarize(log, refs)
        for case in data.values():
            self.assertEqual(case["proposed"], 42)
            self.assertEqual(case["accepted"], 42)
            for series in case["series"]:
                self.assertEqual(series["parallel_tokens_s"], 70)
                self.assertAlmostEqual(series["gain_pct"], 100 / 9)

    def test_invalid_prompt_order_or_trace(self):
        log, refs = example()
        for a, b in (
            ("[1, 3", "[3, 1"),
            ("1100, 1100, 4", "1100, 1101, 4"),
            ('"ids": [1100', '"ids": [2'),
            ('"ids": [1100', '"ids": [1101'),
            ('"parallel": false', '"parallel": true'),
            ('"seconds": 0.9', '"seconds": NaN'),
            ('"series": 1', '"series": true'),
            ('"run": 5', '"run": 4'),
            ("[2, 2]", "[3, 2]"),
            ("[2, 2]", "[1, 2]"),
            ("[2, 2]", "[2, 1]"),
            ('"text": "tides"', '"text": "short"'),
            ("1 passed", "0 passed"),
        ):
            with self.assertRaises(ValueError, msg=a):
                summarize(log.replace(a, b, 1), refs)

    def test_copied_drafts(self):
        # 63 intervals: each step yields its accepted drafts and one more token.
        self.assertEqual(trace_counts([[7, 7]] * 7 + [[6, 6]]), (55, 55))
        self.assertEqual(trace_counts([[6, 6]] * 9), (54, 54))
        self.assertEqual(trace_counts([[7, 0]] * 7 + [[7, 7]] * 7), (98, 49))
        for bad in (
            [[8, 8]] * 7,
            [[8, 0]] + [[1, 1]] * 31,
            [[7, 7]] * 7 + [[7, 6]],
        ):
            with self.assertRaisesRegex(ValueError, "impossible MTP step"):
                trace_counts(bad)


if __name__ == "__main__":
    unittest.main()
