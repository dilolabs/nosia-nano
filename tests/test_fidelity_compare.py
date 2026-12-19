"""Offline comparisons of synthetic SparkModelBench v2 receipts."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import test_sparkmodelbench as fixture
else:
    import test_sparkmodelbench as fixture


class Compare(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.candidate, self.other = (Path(tmp.name) / x for x in ("nano", "external"))
        for raw in (self.candidate, self.other):
            raw.mkdir()
            meta = dict(fixture.METADATA, model=fixture.MODEL, serving_engine=raw.name)
            if raw == self.other:
                meta.update(quantisation="BF16", kv_cache_dtype="BF16")
            result = {
                "model": fixture.MODEL,
                "appliance": meta,
                "trial": raw.name,
                "suite": fixture.SUITE,
                "protocol": fixture.PLAN,
                "requested": ["fidelity"],
                "errors": {},
                "lanes": {"fidelity": fixture.fidelity(raw)},
            }
            fixture.dump(raw / "result.json", result)

    def compare(self, mode="--reference", error=None):
        script = Path(__file__).with_name("fidelity_compare.py")
        args = ["--candidate", self.candidate / "fidelity.json", mode, self.other / "fidelity.json"]
        result = subprocess.run([sys.executable, "-B", script, *args], text=True, capture_output=True)
        if error:
            self.assertEqual(result.returncode, 2, result)
            self.assertEqual(result.stdout, "")
            self.assertNotIn("Traceback", result.stderr)
            self.assertIn(error, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")
            return json.loads(result.stdout)

    def test_weighted_deltas_use_raw_sums_before_rounding(self):
        path = self.candidate / "fidelity.json"
        data = fixture.load(path)
        row = data["chunks"][0]
        row["nll_sum"] += 1.000001
        for group in (row, data["summary"]["short"], data["summary"]["overall"]):
            mean = 1 + 1.000001 / group["scored_tokens"]
            group.update(mean_nll=round(mean, 6), ppl=round(math.exp(mean), 4))
        fixture.dump(path, data)
        result = fixture.load(self.candidate / "result.json")
        result["lanes"]["fidelity"] = data["summary"]
        fixture.dump(self.candidate / "result.json", result)

        report = self.compare()
        self.assertEqual(report["mode"], "high_precision_reference")
        self.assertEqual(report["reference"]["quantisation"], "BF16")
        self.assertEqual(report["candidate"]["trial"], "nano")
        self.assertEqual(report["groups"]["long_32k"]["delta_nll"], 0)
        for key, n in (("short", 23000), ("overall", 52673)):
            group = report["groups"][key]
            self.assertEqual(group["scored_tokens"], n)
            self.assertEqual(group.get("candidate_nll_sum"), n + 1.000001)
            self.assertEqual(group.get("reference_nll_sum"), n)
            self.assertAlmostEqual(group["delta_nll"], 1.000001 / n, places=14)
            self.assertAlmostEqual(group["ppl_ratio"], math.exp(1.000001 / n), places=14)
            self.assertAlmostEqual(group["max_abs_chunk_delta_nll"], 1.000001 / 500)

    def test_mixed_precision_is_diagnostic_only(self):
        self.compare("--diagnostic", error="two reduced")
        path = self.other / "result.json"
        result = fixture.load(path)
        meta = result["appliance"]
        meta["quantisation"] = "Reduced precision. FP4 with BF16 head and FP32 accumulation."
        fixture.dump(path, result)
        self.compare(error="high precision")
        report = self.compare("--diagnostic")
        self.assertEqual(report["mode"], "diagnostic_only")
        self.assertNotIn("reference", report)
        self.assertEqual(report["peer"]["quantisation"], meta["quantisation"])
        self.assertEqual(report["groups"]["overall"]["ppl_ratio"], 1)
        meta["quantisation"] = "FP4 with BF16 head"
        fixture.dump(path, result)
        self.compare(error="high precision")
        meta.update(quantisation="FP16", kv_cache_dtype="FP8 stored as BF16")
        fixture.dump(path, result)
        self.compare(error="high precision")

    def test_checkpoint_tokenizer_alias_only_for_diagnostics(self):
        sha = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
        path = self.candidate / "result.json"
        candidate = fixture.load(path)
        candidate["appliance"]["tokenizer"] = (
            f"Tekken: tekken.json SHA-256 {sha}; Rust tokenizer, Mistral chat template. Low effort; C4"
        )
        fixture.dump(path, candidate)
        path = self.other / "result.json"
        other = fixture.load(path)
        other["appliance"]["tokenizer"] = (
            "Checkpoint tekken.json, Rust tokenizer and Mistral v15 chat format. Low effort."
        )
        fixture.dump(path, other)
        self.compare(error="tokenizer")
        other["appliance"].update(quantisation="FP4", kv_cache_dtype="FP8")
        fixture.dump(path, other)
        self.assertEqual(self.compare("--diagnostic")["mode"], "diagnostic_only")
        for value in (sha.replace("2", "0"), sha + "; different tokenizer"):
            candidate["appliance"]["tokenizer"] = f"Tekken: tekken.json SHA-256 {value}"
            fixture.dump(self.candidate / "result.json", candidate)
            self.compare("--diagnostic", error="tokenizer")

    def test_requires_explicit_precision_and_provenance(self):
        for raw in (self.candidate, self.other):
            path = raw / "result.json"
            original = path.read_text()
            for key, value in (
                ("tokenizer", "other"),
                ("model_revision", "e" * 40),
                ("model", "other"),
                ("quantisation", "unknown"),
                ("quantisation", "BF16 with FP4 projections"),
                ("kv_cache_dtype", None),
                ("serving_engine", " "),
                ("serving_engine", "CHANGE ME: engine"),
                ("serving_image", "unknown"),
                ("serving_image", "version 1"),
            ):
                with self.subTest(side=raw.name, key=key, value=value):
                    result = json.loads(original)
                    result["appliance"][key] = value
                    fixture.dump(path, result)
                    self.compare(error=key)
            path.unlink()
            self.compare(error="result.json")
            path.write_text(original)

    def test_rejects_mixed_or_failed_receipts(self):
        path = self.other / "result.json"
        original = path.read_text()
        for field, value, error in (
            ("trial", "nano", "trial"),
            ("errors", {"fidelity": "error"}, "errors"),
            ("suite", "", "suite"),
            ("lanes", {"fidelity": {}}, "fidelity"),
            ("requested", "no fidelity", "fidelity"),
            ("protocol", {}, "protocol"),
            ("model", "other", "model"),
        ):
            with self.subTest(field=field):
                result = json.loads(original)
                result[field] = value
                fixture.dump(path, result)
                self.compare(error=error)

    def test_valid_equal_totals_cannot_hide_different_token_counts(self):
        path = self.other / "fidelity.json"
        data = fixture.load(path)
        for row, shift in zip(data["chunks"], (1, -1)):
            for key in ("prompt_tokens", "scored_tokens", "nll_sum"):
                row[key] += shift
        fixture.dump(path, data)
        self.compare(error="tokens")

    def test_rejects_invalid_chunks_or_summary_even_when_result_agrees(self):
        path = self.other / "fidelity.json"
        original = path.read_text()
        result = fixture.load(self.other / "result.json")
        for key, value, error in (
            ("nll_sum", 501, "NLL"), ("nll_sum", float("nan"), "JSON"),
            ("ppl", float("inf"), "JSON"), ("non_finite", 1, "non-finite"),
            ("id", "code-bench-2", "chunks"), ("scored_tokens", 499, "scores"),
            ("corpus_sha256", "0" * 64, "fidelity"), ("api_mode", "native", "fidelity"),
            ("skip_tokens", 0, "fidelity"), ("overall", {}, "fidelity"),
        ):
            with self.subTest(key=key, value=value):
                data = json.loads(original)
                target = data["summary"] if key in data["summary"] else data["chunks"][0]
                target[key] = value
                fixture.dump(path, data)
                result["lanes"]["fidelity"] = data["summary"]
                fixture.dump(self.other / "result.json", result)
                self.compare(error=error)


if __name__ == "__main__":
    unittest.main()
