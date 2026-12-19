import unittest

from route_tiles import analyze


def fixture():
    for n in (256, 1024, 2048, 4096):
        for case in range(4):
            for run in range(10):
                for j in range(5):
                    mode = (j + run) % 5
                    value = 100 - 6 * mode if mode and n >= 2048 else 100
                    if mode == 4 and case == 3 and run >= 5 and n == 2048:
                        value = 101
                    if run == 0:
                        value *= 10
                    yield f"rows={n} case={case} run={run} mode={mode} us={value:.5f}"
    yield "Route tiles: 10 shapes, 4 distributions, 5 modes; every slot and expert tile verified"


class Analysis(unittest.TestCase):
    def test_wide_sweep_preserves_the_original_timing_series(self):
        text = "\n".join(fixture())
        self.assertEqual(analyze(text), analyze(text.replace("10 shapes", "13 shapes")))
        with self.assertRaises(ValueError):
            analyze(text.replace("10 shapes", "12 shapes"))

    def test_select_per_width_across_every_distribution_and_series(self):
        report = analyze("\n".join(fixture()))
        self.assertEqual(report["selected"], {256: 0, 1024: 0, 2048: 3, 4096: 4})
        self.assertAlmostEqual(report["minimum_pct"][2048][4], -1)
        self.assertEqual(report["series"][1][2048][3][4], 101)
        self.assertAlmostEqual(report["minimum_pct"][4096][4], 24)

    def test_reject_incomplete_or_unordered_data(self):
        text = "\n".join(fixture())
        for bad in (
            text + text,
            text[:-1],
            *(
                text.replace(a, b, 1)
                for a, b in (
                    ("rows=256", "rows=257"),
                    ("mode=0", "mode=1"),
                    ("case=0", "case=2"),
                    ("run=0", "run=2"),
                    ("1000.00000", "0.00000"),
                    ("1000.00000", "inf"),
                    ("1000.00000", "5e10"),
                )
            ),
        ):
            with self.assertRaises(ValueError):
                analyze(bad)


if __name__ == "__main__":
    unittest.main()
