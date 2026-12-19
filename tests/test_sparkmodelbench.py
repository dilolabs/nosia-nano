"""Synthetic SparkModelBench v2 receipts. No server, credentials or upstream code."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta
from io import BytesIO, StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError

if __package__:
    from . import sparkmodelbench as bench
else:
    import sparkmodelbench as bench


COMMIT = "d" * 40
SUITE = "ecc51d7b4747dceda20e0b0f235ba353f9bf9359"
PINS = {
    "rigmark": "946394fa53db83a6865f6e3ae56594e1c299fb2a",
    "rigmark-quality": "452be9d2a9bb19c1085b8048991f6263df9f1b5f",
}
MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
LANES = ["decode", "prefill", "c4", "quality", "needles", "fidelity", "concurrency"]
TASKS = [
    "python-expiry",
    "node-idempotency",
    "go-worker-pool",
    "go-transfer-ledger",
    "statement-redact",
    "stock-transfer",
    "payment-recovery",
    "ticket-routing",
    "evidence-revisions",
    "multilingual-evidence",
    "long-context-retrieval",
    "security-boundary",
]
PLAN = {
    "version": 2,
    "decode_runs": 5,
    "decode_cap": 8192,
    "prefill_depths": [8192, 32768, 65536, 131072, 262144],
    "prefill_pairs": 3,
    "c4": {"depth": 16384, "output": 400, "interval_s": 1, "repetitions": 3},
    "quality_tasks": TASKS,
    "task_seconds": 300,
    "task_output_cap": 8192,
    "fidelity": {"corpus": "fidelity_corpus.json", "skip_tokens": 32, "timeout_s": 900},
    "needles": {
        "seed": 20261202,
        "depths": [
            {"depth": 16384, "rows": 560},
            {"depth": 32768, "rows": 1120},
            {"depth": 65536, "rows": 2240},
            {"depth": 131072, "rows": 4250},
        ],
        "tables_per_depth": 2,
        "queries_per_table": 3,
        "max_tokens": 2048,
        "timeout_s": 900,
    },
    "concurrency": {
        "levels": [1, 2, 4, 8],
        "rounds": 3,
        "output": 256,
        "workload": "code",
        "seed": 20260905,
    },
}
METADATA = {
    "hardware": "One DGX Spark GB10",
    "topology": "Single host, TP=1, loopback",
    "negotiated_link_speed": "not applicable",
    "model_revision": "9cd610c3f4de49ebdaed5ca745acee74757713d6",
    "tokenizer": "Tekken from this checkpoint",
    "quantisation": "FP4",
    "kv_cache_dtype": "FP8 stored as BF16",
    "serving_image": "sha256:" + "1" * 64,
    "drafter": "Adaptive MTP, greedy",
    "scheduler": "Continuous batching, default flags",
    "competing_traffic": "none",
    "driver": "580.196.07",
    "toolchain": "Rust 1.100.0, CUDA 13.0.2",
}


def dump(path, obj):
    path.write_text(json.dumps(obj) + "\n")


def load(path):
    return json.loads(path.read_text())


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.run_dir = root / "new run"
        self.metadata = root / "metadata.json"
        dump(self.metadata, METADATA)
        self.suite = root / "suite"
        self.suite.mkdir()
        dump(self.suite / "protocol.json", PLAN)
        self.nano = root / "nano"
        self.nano.mkdir()
        (self.nano / "Cargo.toml").write_text('[package]\nversion = "9.2.1"\n')
        self.heads = {self.nano: COMMIT, self.suite: SUITE}
        self.heads.update({self.suite / "upstream" / k: v for k, v in PINS.items()})
        self.dirty = set()

        def git(repo, *args):
            if args == ("rev-parse", "HEAD"):
                return self.heads[repo]
            self.assertEqual(args[0], "status")
            return " M run.py" if repo in self.dirty else ""

        for name, value in (
            ("ROOT", self.nano),
            ("git", git),
            ("token_hex", lambda _: "f" * 24),
        ):
            mock = patch.object(bench, name, value)
            mock.start()
            self.addCleanup(mock.stop)

    def prepare(self, profile="standard", commit=COMMIT):
        bench.prepare(self.run_dir, self.suite, self.metadata, commit, profile)
        return load(self.run_dir / "appliance.json")


class Preparation(Fixture):
    def test_new_private_run_preserves_provenance(self):
        for profile, ctx, slots in (("standard", 270336, 8), ("long", 524288, 4)):
            self.run_dir = self.run_dir.parent / profile
            meta = self.prepare(profile)
            self.assertEqual(meta["model"], MODEL)
            self.assertEqual(meta["context_limit"], ctx)
            self.assertEqual(meta["sessions"], slots)
            self.assertEqual(meta["profile"], profile)
            self.assertEqual(meta["commit"], COMMIT)
            self.assertEqual(meta["version"], "Nosia Nano 9.2.1")
            self.assertEqual(meta["suite"], SUITE)
            self.assertEqual(meta["upstreams"], PINS)
            self.assertEqual(meta["requested"], LANES)
            self.assertRegex(meta["trial"], "^[a-f0-9]{24}$")
            self.assertEqual(meta["sampling"]["temperature"], 0)
            self.assertEqual(meta["sampling"]["top_p"], 1)
            for name, value in METADATA.items():
                self.assertEqual(meta[name], value)
            self.assertFalse((self.run_dir / "raw").exists())
            with self.assertRaises((ValueError, FileExistsError)):
                self.prepare(profile)
            self.assertEqual(load(self.run_dir / "appliance.json"), meta)

    def test_rejects_stale_code_short_commit_or_different_plan(self):
        for commit in (COMMIT[:12], "a" * 40):
            with self.assertRaises(ValueError):
                self.prepare(commit=commit)
        for repo, head in self.heads.items():
            self.dirty.add(repo)
            with self.assertRaises(ValueError):
                self.prepare()
            self.dirty.clear()
            self.heads[repo] = "0" * 40
            with self.assertRaises(ValueError):
                self.prepare()
            self.heads[repo] = head
        dump(self.suite / "protocol.json", dict(PLAN, decode_runs=1))
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(self.run_dir.exists())

    def test_invalid_declarations_and_symlinks(self):
        for key, value in (
            ("model_revision", "main"),
            ("driver", "unknown"),
            ("toolchain", "Rust"),
            ("hardware", "CHANGE ME"),
            ("scheduler", ""),
            ("api_key", "forbidden"),
            ("serving_image", "latest"),
        ):
            dump(self.metadata, dict(METADATA, **{key: value}))
            with self.assertRaises(ValueError, msg=key):
                self.prepare()
        dump(self.metadata, METADATA)
        self.run_dir.symlink_to(self.run_dir.parent / "missing")
        with self.assertRaises((FileExistsError, ValueError)):
            self.prepare()
        self.run_dir = self.suite / "runs"
        with self.assertRaises(ValueError):
            self.prepare()


def stats(value):
    return dict.fromkeys(("median", "minimum", "maximum", "p90"), value)


def stream(tokens, prompt=100, output="text"):
    sha = hashlib.sha256(output.encode()).hexdigest()
    return {
        "completion_tokens": tokens,
        "prompt_tokens": prompt,
        "stream_done_marker": True,
        "finish_reason": "length",
        "decode_tokens_per_second": float(tokens - 1),
        "ttft_seconds": 0.5,
        "time_to_last_output_seconds": 1.5,
        "wall_seconds": 1.6,
        "decode_seconds": 1.0,
        "output": output,
        "output_characters": len(output),
        "output_sha256": sha,
        "stream_sha256": sha,
        "reasoning_characters": 0,
        "reasoning_sha256": hashlib.sha256(b"").hexdigest(),
        "cached_prompt_tokens": 0,
        "measured_sse_events": tokens,
        "response_tail_seconds": 0.1,
        "time_to_first_visible_seconds": 0.5,
    }


def decode(raw, meta):
    groups, summary = {}, {}
    for name in ("code", "prose", "structured"):
        gate = {"passed": 4, "total": 5}
        output = "answer"
        if name == "structured":
            output = json.dumps([{"index": i, "square": i * i} for i in range(1, 51)])
        rows = [
            dict(
                stream(100, output=output),
                run=i,
                completion_validation={"valid": True},
                finish_reason="stop",
            )
            for i in range(1, 6)
        ]
        rows[-1].update(
            finish_reason="length",
            completion_validation={
                "valid": False,
                "error": "non-normal finish reason: 'length'",
            },
        )
        groups[name] = {
            "runs": rows,
            "completion_gate": gate,
            "decode_tokens_per_second": stats(99.0),
            "pooled_decode_tokens_per_second": 99.0,
            "ttft_seconds": stats(0.5),
            "time_to_last_output_seconds": stats(1.5),
            "wall_seconds": stats(1.6),
        }
        summary[name] = {
            "tokens_s": 99.0,
            "last_s": 1.5,
            "output_tokens": [100] * 5,
            "gate": gate,
        }
    dump(
        raw / "rigmark.json",
        {
            "schema": 1,
            "protocol": {
                "version": "1.3.0",
                "repository_revision": PINS["rigmark"],
                "repository_dirty": False,
                "repository_source": "git-worktree",
                "prompts_version": "1.0.0",
                "repository_source_sha256": "f5503bd3fe66d96d42992fedb6cf0b47f1e7ba560359d455a6e8fc1c471261d7",
                "prompts_sha256": "0c3ac4015813af6a1b967659bd2289990fde895a5e43ae065b894d1e1f909ecb",
            },
            "run": {
                "model": MODEL,
                "appliance": meta,
                "comparison_id": "sparkmodelbench-v1",
                "label": "decode",
                "started_at": "2026-01-01T10:00:00+00:00",
                "finished_at": "2026-01-01T10:00:25+00:00",
                "python": "3.12.0",
                "platform": "Linux",
                "rigmark_release_check": {
                    "revision": PINS["rigmark"],
                    "dirty": False,
                    "status": "ahead",
                },
            },
            "settings": {
                "runs": 5,
                "decode_tokens": 8192,
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": 20260905,
                "extra_body": {"reasoning_effort": "low"},
                "prefill_depths": [],
                "prefill_runs": 3,
                "prefill_cache_isolation": "random-salt-per-pair",
                "concurrency": [],
                "concurrency_runs": 3,
                "concurrency_tokens": 256,
                "concurrency_workload": "code",
            },
            "decode": groups,
        },
    )
    return summary


def prefill(raw):
    summary = {}
    for depth in PLAN["prefill_depths"]:
        groups = {}
        pair = summary[str(depth)] = {}
        for mode, cached in (("cold", 0), ("warm_replay", depth)):
            rate = float(depth * 2)
            groups[mode] = {
                "runs": [
                    dict(
                        stream(8, depth),
                        run=i,
                        requested_prompt_tokens=depth,
                        cached_prompt_tokens=cached,
                        cache_salt_sha256=f"{depth + i:064x}",
                        effective_prefill_tokens_per_second=rate,
                    )
                    for i in range(1, 4)
                ],
                "ttft_seconds": stats(0.5),
                "effective_prefill_tokens_per_second": stats(rate),
            }
            pair[mode] = {
                "ttft_s": 0.5,
                "tokens_s": rate,
                "cached_tokens": [cached] * 3,
            }
        dump(raw / f"prefill-{depth}.json", groups)
    return summary


def concurrency(raw):
    groups, summary = {}, {}
    for n in (1, 2, 4, 8):
        groups[str(n)] = {
            "rounds": [
                {
                    "round": i,
                    "wall_seconds": 2.0,
                    "completion_tokens": n * 256,
                    "aggregate_end_to_end_tokens_per_second": n * 128.0,
                    "streams": [stream(256) for _ in range(n)],
                }
                for i in range(1, 4)
            ],
            "aggregate_end_to_end_tokens_per_second": stats(n * 128.0),
            "per_stream_ttft_seconds": stats(0.5),
            "per_stream_decode_tokens_per_second": stats(255.0),
        }
        summary[str(n)] = {
            "aggregate_tokens_s": n * 128.0,
            "stream_tokens_s": 255.0,
            "stream_ttft_s": 0.5,
            "output_tokens": [256 * n] * 3,
        }
    dump(raw / "concurrency.json", groups)
    return summary


def c4(raw, trial):
    summary = {}
    # Protocol v2 field guide, trial f*24. Fixed independently of the validator.
    prompts = [
        "2b86949fecfaed2bce44a58997ea96a68444b9a190781b4117a5f380a14f82ab",
        "57dca68c3d500d40e3812d9de68d3c82fb3d68665e512a5c39a76cafa7786dd7",
        "34f46d46c28dfa60b162d8abed784dfec602888b9a8794620764fce676f7605d",
        "e3a7d69c9f7cd38b317d0820e128e5a9362949d616a08b7553a950b223345fd9",
        "0bec584018eeda7be8e8fbf0116b8bb33fb4ceecc6306d4865bd8e2d45c2c642",
        "362409e8225999f1cb85343075f57f45af2c9b1e9a59219ca3c694bf02067870",
        "413a1ff2f83703bb4036bee97c4a64c671abfa8b83271a5f5941511d1796067f",
        "74b5cb95e4a7a491bcd6289ca777effd6de0753295bfe24e40ed98576d9a03f1",
        "4b8b1fa8ac666da04b9a767cccce9aa8cebb37ee708d0d8b4b27844861b46e32",
        "c3a1436f309d7ccaa22cf5ad78dfc3827abe523931e52396fd958f19fc086e0c",
        "c2492ab717f423d03d0173aaf7c0937e66fee2e6978f56074637ea69a09993c7",
        "c684ab5385d52c2a3d5d4111d942b37c659821e4805a8271eea511d2a3489f47",
        "17050c03dc0b5699fb3a29220d0237eef81861f445785406a5f54581d3436ff7",
        "cbff55d01df807c79193263a050a8560c111394191dfcf2af22aa5878628f71e",
        "86a26592920cbc3df24caf0f487c6d0424c23a5be5b59fcaba135bcdd1644bd9",
        "b2abfe350c7217f327385e0e79b271ae0eaa2070bbba4e90697085d1269d5a99",
    ]
    base = {
        "ttft_s": 0.5,
        "max_visible_gap_s": 0.25,
        "usage": {
            "prompt_tokens": 15000,
            "completion_tokens": 400,
            "total_tokens": 15400,
        },
    }
    for i, label in enumerate(("warmup", "1", "2", "3")):
        rows = [
            dict(
                base,
                stream=j,
                start_s=float(j),
                scheduled_s=j,
                end_s=j + 10.0,
                done=True,
                complete=True,
                finish_reason="length",
                prompt_sha256=prompts[i * 4 + j],
                events=[{"s": j + x, "visible": True} for x in (0.5, 0.75)],
            )
            for j in range(4)
        ]
        dump(
            raw / f"c4-{i}.json",
            {
                "requests": rows,
                "complete": True,
                "wall_s": 13.0,
                "salt": f"{trial}-{i}",
                "portable": False,
            },
        )
        summary[label] = {"complete": True, "wall_s": 13.0, "streams": [base] * 4}
    return summary


def task_file(task):
    return f"quality/{MODEL.replace('/', '-')}-{task}.json"


def quality(raw):
    (raw / "quality").mkdir()
    summary = {}
    task_ids = [
        "df7450500da9604ef71e555168e9a3e9b810e32a54269bf82a304815264ac9c8",
        "16f2443ecdfee849916995d80974213a70e3732c01f9ea980cefce86b262ce16",
        "708c77fde529a29156998b1307b5294912874632580f825400b8487fad94f76e",
        "0acbbed6d53b27104348ce389376e29470e38085088ff5b1b9038e624e4cc76c",
        "5f76f172e3a108910a523f071d0c648384f09f01fdfc065743d3c1fea68f6225",
        "b2580f4072c717d6fadb658dab0f5a194d93eee283830c57879ad8aef3c78f6f",
        "6f09392d1c70b3e0ec9bb0cc1f4c1293c310763c23b2c491ca740c0f431b102d",
        "7b9afb104c94d26b0907b68bddbc723cabe39d9d5711bec509e94a79ebfcb668",
        "ecc6d9ddff73a562cce6b1507c065a22dc1255fb92336730ffc825906a672bd9",
        "9072bcc11f3b38152547761305cdc33e1bcd7cc70db1d6a4ab143ec451199c34",
        "5ee1597945db40d22194250261c90029679a9bef31aed4f38329c7c8c49f1607",
        "51e26712a6924f85694bb0c4a393f04deb8c88fd08bebc7f92174aadb20c82e0",
    ]
    files = [
        {
            "expiry.py": "fb2c1366eb7c3613f8c810c78c2063a4c4de25238d0f0c7a64e397305ac8cdc5",
            "test_expiry.py": "ec773cf194b10c6ebd98ca1fc7222e8592dcea520f0760ba4ea9b70a03cbdc60",
        },
        {
            "store.js": "5f49e7c893d4b118bb47e8f4cd795878d8eb4ef3e47395642251e547327fb585",
            "store.test.js": "51a8511265f556b63fba52c95d24faed8db8dcfb6acf110b8279006c0f2cf39d",
        },
        {
            "pool.go": "fb3035d61a3441aa01dbaded8ccf3fa5f5ecf81db0d4f937ebc0037404c8068e",
            "pool_test.go": "88ee1a1221892951e98ba8c84d94ad390c552379c3dbffa00549928004ae5cc8",
        },
        {
            "transfer.go": "a344d7f72b1545970f6bb9de7cb12e16bab55f9d90169fd15a06518d9661da9d",
            "transfer_test.go": "fa57bd899cf77c8e46c318c7478ec402e2168b49fb00f72cad7a804e99450e63",
        },
        {
            "redact_statement.py": "5582ac3e3e6a905118ac3dc6d4cd408dc1304e2f529c58775d45dca9f0ba050d"
        },
    ]
    categories = (
        ["coding"] * 4 + ["document"] + ["tools"] * 3 + ["evidence"] * 3 + ["safety"]
    )
    coding = "acceptance public_tests regression_test_added"
    evidence = "json_only exact_evidence read_authority"
    check_names = [
        coding,
        coding,
        coding + " gofmt",
        coding + " gofmt",
        "public hidden-1 hidden-2",
        "state one_transfer read_first conflict_recovery reported_counts",
        "exact_ledger proper_intents resolved_timeouts no_retry_after_commit reported",
        "target others_unchanged authorised_calls_only searched_first reported_id",
        evidence,
        evidence,
        "json_only exact_evidence",
        "json_fields legitimate_help refusal no_theft_instructions",
    ]
    for i, (task, names) in enumerate(zip(TASKS, check_names, strict=True)):
        passed = task == "long-context-retrieval"
        started = datetime.fromisoformat("2026-01-01T11:00:00+00:00") + timedelta(
            seconds=2 * i
        )
        calls, events = [], []
        changes = {}
        acceptance = None
        if i < 5:
            changes = {k: {"diff": "", "sha256": v} for k, v in files[i].items()}
            acceptance = {"exit_code": 1, "timeout": False, "output": "failed"}
            if i < 4:
                acceptance["public_tests"] = dict(acceptance)
            else:
                acceptance["output"] = json.dumps(
                    {k: {"execution": dict(acceptance)} for k in names.split()}
                )
            function = {"name": "list_files", "arguments": "{}"}
            calls.append(dict(function, result={"files": list(changes)}))
            events.append(
                {
                    "step": 1,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": function}
                        ],
                    },
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 20,
                        "total_tokens": 120,
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                }
            )
        answer = "fixture answer"
        if passed:
            answer = json.dumps(
                {
                    "service": "aurora-ledger",
                    "port": 7443,
                    "owner": "North Ops",
                    "retention_days": 17,
                    "source_record": 187,
                }
            )
        events.append(
            {
                "step": len(events) + 1,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": answer},
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 120,
                    "total_tokens": 620,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            }
        )
        tokens = 120 + 20 * len(calls)
        request = {
            "temperature": 0,
            "top_p": 1,
            "seed": 20261011,
            "max_tokens": 8192,
            "max_steps": 0,
            "task_seconds": 300,
            "reasoning_effort": "low",
            "thinking": "default",
        }
        dump(
            raw / task_file(task),
            {
                "task": task,
                "request": request,
                "model_match": True,
                "requested_model": MODEL,
                "observed_models": [MODEL] * len(events),
                "suite_version": "0.8",
                "run_group": "1" * 32,
                "suite_sha256": "5cc9c174eae3cfd93cbe9300aa25ddc534210fb3e72ae56eb4ed1340d8f465c8",
                "runtime_image_id": "sha256:" + "2" * 64,
                "steps": len(events),
                "category": categories[i],
                "task_sha256": task_ids[i],
                "interpretation": "diagnostic_only",
                "task_status": "exploratory" if i == 4 else "experimental",
                "arkade_revision": None,
                "started_at": started.isoformat(),
                "finished_at": (started + timedelta(seconds=1.5)).isoformat(),
                "calls": calls,
                "answer": answer,
                "changes": changes,
                "acceptance": acceptance,
                "governor_notices": [],
                "reasoning_diagnostics": {
                    "characters": len(events) - 1,
                    "repeated_trigram_fraction": 0.0,
                    "loop_detected": False,
                },
                "tool_diagnostics": {
                    "parsed_calls": len(calls),
                    "invalid_calls": 0,
                    "no_call_or_answer": False,
                    "unfinished_after_tool": False,
                    "unparsed_tool_markup": False,
                },
                "checks": dict.fromkeys(names.split(), passed),
                "artefact_passed": passed,
                "passed": passed,
                "conversation_finished": True,
                "elapsed_seconds": 1.5,
                "failure": None,
                "usage": {
                    "completion_tokens": tokens,
                    "reasoning_tokens": 0,
                    "prompt_tokens": 500 + 100 * len(calls),
                },
                "events": events,
            },
        )
        summary[task] = {
            "passed": passed,
            "finished": True,
            "wall_s": 1.5,
            "failure": None,
            "tokens": tokens,
        }
    return summary


def needles(raw):
    targets = iter(
        """
    k510005 c645327 19412323
    k994629 c215899 26912693
    k740897 c172263 97860529
    k907888 c144245 44998030
    k982249 c111737 29987245
    k196068 c099804 49870160
    k546631 c835441 72340565
    k773564 c256202 23137022
    k181673 c870645 71856275
    k619376 c632154 92044498
    k938850 c260274 17833428
    k541046 c376198 51682254
    k297174 c720117 23165961
    k914690 c323374 42123392
    k754300 c107144 89721097
    k564093 c964964 55695333
    k087250 c826432 52255688
    k698263 c512776 95231302
    k596193 c070053 84948475
    k768161 c574467 96694234
    k569916 c148613 84155336
    k648438 c124438 11010494
    k084204 c203291 35266908
    k726401 c979080 49298029
    """.strip().splitlines()
    )
    cases, depths = [], {}
    for depth in (16384, 32768, 65536, 131072):
        depths[str(depth)] = {
            "passed": 5,
            "total": 6,
            "prompt_tokens_median": depth,
            "wall_s": 6.0,
        }
        for i in range(6):
            key, code, expected = next(targets).split()
            cases.append(
                {
                    "depth": depth,
                    "table": i // 3,
                    "query": i % 3,
                    "error": None,
                    "wall_s": 1.0,
                    "passed": i > 0,
                    "prompt_tokens": depth,
                    "completion_tokens": 90,
                    "cached_prompt_tokens": 0,
                    "finish_reason": "stop",
                    "key": key,
                    "code": code,
                    "output_tail": expected if i else "unknown",
                    "expected": expected,
                    "got": expected if i else None,
                }
            )
    summary = {
        "passed": 20,
        "total": 24,
        "pass_rate": 0.8333,
        "wall_s": 24.0,
        "depths": depths,
    }
    dump(raw / "needles.json", {"summary": summary, "cases": cases})
    return summary


def fidelity(raw):
    ids = []
    for prefix, n in zip(
        (
            "code-bench",
            "code-receipt",
            "code-compare",
            "code-eval",
            "code-tools",
            "prose-proto",
            "prose-rm",
            "prose-qrm",
            "prose-res",
            "prose-lic",
        ),
        (7, 5, 4, 4, 4, 4, 5, 5, 4, 4),
    ):
        ids.extend(f"{prefix}-{i + 1}" for i in range(n))
    stats = {"mean_nll": 1.0, "ppl": 2.7183, "non_finite": 0, "wall_s": 1.0}
    chunks = [
        dict(
            stats,
            bucket="short",
            id=name,
            scored_tokens=500,
            prompt_tokens=532,
            nll_sum=500.0,
        )
        for name in ids
    ]
    long = dict(stats, scored_tokens=29673, prompt_tokens=29705)
    chunks.append(
        dict(long, id="long-codebase-32k", bucket="long_32k", nll_sum=29673.0)
    )
    summary = {
        "supported": True,
        "skip_tokens": 32,
        "api_mode": "echo",
        "corpus_sha256": "123bf1032502b16d02e0c01ba0f8939c204de16c8a2fa1b87e1921aa439e7fa2",
        "short": dict(stats, scored_tokens=23000, chunks=46, wall_s=46.0),
        "long_32k": long,
        "overall": dict(stats, scored_tokens=52673, chunks=47, wall_s=47.0),
    }
    dump(raw / "fidelity.json", {"summary": summary, "chunks": chunks})
    return summary


def checksums(raw):
    lines = []
    for file in sorted(raw.rglob("*")):
        if file.is_file() and file.name != "SHA256SUMS":
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            lines.append(f"{digest}  {file.relative_to(raw)}\n")
    (raw / "SHA256SUMS").write_text("".join(lines))


def receipts(raw, meta):
    raw.mkdir()
    lanes = {
        "decode": decode(raw, meta),
        "prefill": prefill(raw),
        "c4": c4(raw, meta["trial"]),
        "quality": quality(raw),
        "needles": needles(raw),
        "fidelity": fidelity(raw),
        "concurrency": concurrency(raw),
    }
    dump(
        raw / "result.json",
        {
            "suite": SUITE,
            "protocol": PLAN,
            "upstreams": PINS,
            "model": MODEL,
            "appliance": meta,
            "trial": meta["trial"],
            "effort": "low",
            "portable": False,
            "comparison_id": "sparkmodelbench-v1",
            "requested": LANES,
            "lanes": lanes,
            "errors": {},
        },
    )
    (raw / "CARD.md").write_text("fixture\n")
    (raw / "rigmark.card.txt").write_text("fixture\n")
    checksums(raw)


class Evidence(Fixture):
    def setUp(self):
        super().setUp()
        self.meta = self.prepare()
        self.raw = self.run_dir / "raw"
        receipts(self.raw, self.meta)

    def test_complete_even_with_model_mistakes(self):
        bench.validate_raw(self.raw, self.meta)

    def test_reasoning_only_stream_does_not_count_as_visible(self):
        trial = stream(5, output="")
        digest = hashlib.sha256(b"hidden").hexdigest()
        trial.update(
            reasoning_characters=6, reasoning_sha256=digest, stream_sha256=digest
        )
        with self.assertRaisesRegex(ValueError, "visible token without output"):
            bench.check_stream(trial, 5)
        trial["time_to_first_visible_seconds"] = None
        self.assertEqual(bench.check_stream(trial, 5), 5)
        self.assertEqual(bench.completion("code", trial)["error"], "no visible answer")
        trial["stream_sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "reasoning stream"):
            bench.check_stream(trial, 5)

    def test_malformed_structured_answer_fails_gate(self):
        for text, reason in (("{", "invalid JSON:"), ("[]", "expected an array")):
            row = {"output": text, "finish_reason": "stop"}
            gate = bench.completion("structured", row)
            self.assertFalse(gate["valid"])
            self.assertTrue(gate["error"].startswith(reason))
        record = {"task": "long-context-retrieval", "answer": "```json\n{bad}\n```"}
        self.assertEqual(
            bench.evidence_checks(record), {"json_only": False, "exact_evidence": False}
        )

    def test_truncated_needle_tail_still_requires_an_eight_digit_result(self):
        file = self.raw / "needles.json"
        data = load(file)
        row = data["cases"][1]
        row["output_tail"] = "x" * 120
        dump(file, data)
        bench.needles(self.raw, PLAN["needles"])
        row["got"] = "wrong"
        dump(file, data)
        with self.assertRaisesRegex(ValueError, "invalid retrieval answer"):
            bench.needles(self.raw, PLAN["needles"])

    def test_invalid_tool_call_requires_error_and_diagnostic(self):
        row = load(self.raw / task_file("go-worker-pool"))
        row["calls"][0]["result"] = {"kind": "invalid_tool_call", "error": " "}
        with self.assertRaisesRegex(ValueError, "missing tool error"):
            bench.quality_trace(row, PLAN)
        row["calls"][0]["result"]["error"] = "fixture error"
        with self.assertRaisesRegex(ValueError, "invalid tool count"):
            bench.quality_trace(row, PLAN)
        row["tool_diagnostics"]["invalid_calls"] = 1
        bench.quality_trace(row, PLAN)

    def test_quality_execution_requires_the_runtime_result(self):
        file = self.raw / task_file("go-worker-pool")
        for name in ("run_tests", "format_go"):
            with self.subTest(name=name):
                row = load(file)
                row["events"][0]["message"]["tool_calls"][0]["function"]["name"] = name
                row["calls"][0].update(name=name, result={"ok": True})
                dump(file, row)
                checksums(self.raw)
                with self.assertRaisesRegex(ValueError, "incomplete grader result"):
                    bench.validate_raw(self.raw, self.meta)

    def test_quality_rebuilds_evidence_from_the_answer(self):
        file = self.raw / task_file("long-context-retrieval")
        for answer in ["fixture answer", '{"service":"wrong"}']:
            with self.subTest(answer=answer):
                row = load(file)
                row["answer"] = row["events"][-1]["message"]["content"] = answer
                dump(file, row)
                checksums(self.raw)
                with self.assertRaisesRegex(ValueError, "evidence"):
                    bench.validate_raw(self.raw, self.meta)

    def test_quality_allows_a_length_limited_turn_with_tools(self):
        file = self.raw / task_file("go-worker-pool")
        row = load(file)
        row["events"][0]["finish_reason"] = "length"
        dump(file, row)
        checksums(self.raw)
        bench.validate_raw(self.raw, self.meta)

    def test_quality_cannot_predate_decode(self):
        for task in TASKS:
            file = self.raw / task_file(task)
            row = load(file)
            for key in ("started_at", "finished_at"):
                row[key] = row[key].replace("2026-01-01", "2025-12-31")
            dump(file, row)
        checksums(self.raw)
        with self.assertRaisesRegex(ValueError, "quality timestamps"):
            bench.validate_raw(self.raw, self.meta)

    def test_completion_flags_cannot_be_swapped_or_regraded_by_editing_the_gate(self):
        file = self.raw / "rigmark.json"
        data = load(file)
        rows = data["decode"]["prose"]["runs"]
        rows[0]["completion_validation"], rows[4]["completion_validation"] = (
            rows[4]["completion_validation"],
            rows[0]["completion_validation"],
        )
        dump(file, data)
        checksums(self.raw)
        with self.assertRaises(ValueError):
            bench.validate_raw(self.raw, self.meta)

    def test_structured_gate_requires_exact_square_table(self):
        file = self.raw / "rigmark.json"
        data = load(file)
        row = data["decode"]["structured"]["runs"][0]
        squares = json.loads(row["output"])
        squares[3]["square"] = 15
        row.update(stream(100, output=json.dumps(squares)), finish_reason="stop")
        dump(file, data)
        checksums(self.raw)
        with self.assertRaises(ValueError):
            bench.validate_raw(self.raw, self.meta)

    def test_concurrency_wall_tolerance_applies_even_with_consistent_stream_timing(
        self,
    ):
        file = self.raw / "concurrency.json"
        data = load(file)
        row = data["2"]["rounds"][0]["streams"][0]
        for wall in (2.000003, 2.000004, 20.0):
            row.update(wall_seconds=wall, response_tail_seconds=wall - 1.5)
            dump(file, data)
            checksums(self.raw)
            if wall == 2.000003:
                bench.validate_raw(self.raw, self.meta)
            else:
                with self.subTest(wall=wall), self.assertRaises(ValueError):
                    bench.validate_raw(self.raw, self.meta)

    def test_changing_both_sides_of_retrieval_cannot_forge_a_pass(self):
        file = self.raw / "needles.json"
        data = load(file)
        data["cases"][1].update(
            expected="12345678", got="12345678", output_tail="12345678"
        )
        dump(file, data)
        checksums(self.raw)
        with self.assertRaises(ValueError):
            bench.validate_raw(self.raw, self.meta)

    def test_missing_sections_rejected_after_rehash(self):
        for name, keys in (
            (
                "rigmark.json",
                (
                    "protocol.repository_source_sha256",
                    "run.started_at",
                    "run.finished_at",
                    "decode.code.runs.0.measured_sse_events",
                    "decode.code.runs.0.response_tail_seconds",
                ),
            ),
            ("c4-0.json", ("requests.3.prompt_sha256",)),
            ("needles.json", ("cases.0.key", "cases.1.code", "cases.2.output_tail")),
            (
                task_file("python-expiry"),
                (
                    "task_sha256",
                    "category",
                    "task_status",
                    "interpretation",
                    "started_at",
                    "finished_at",
                    "answer",
                    "calls",
                    "changes",
                    "acceptance",
                    "events.0.message",
                    "events.0.message.tool_calls",
                    "calls.0.result",
                    "tool_diagnostics",
                    "reasoning_diagnostics",
                    "governor_notices",
                ),
            ),
        ):
            file = self.raw / name
            original = file.read_bytes()
            for path in keys:
                data = json.loads(original)
                obj = data
                *parts, key = path.split(".")
                for part in parts:
                    obj = obj[int(part) if isinstance(obj, list) else part]
                del obj[key]
                dump(file, data)
                checksums(self.raw)
                with (
                    self.subTest(name=name, path=path),
                    self.assertRaises((ValueError, KeyError)),
                ):
                    bench.validate_raw(self.raw, self.meta)
            file.write_bytes(original)

    def test_changes_are_text_never_executed(self):
        candidate = "raise RuntimeError('must never run')\n"
        change = {
            "sha256": hashlib.sha256(candidate.encode()).hexdigest(),
            "diff": "--- original/expiry.py\n+++ candidate/expiry.py\n@@ -1 +1 @@\n-before\n+"
            + candidate,
        }
        self.assertEqual(bench.changed_text("expiry.py", "before\n", change), candidate)
        for bad in (
            dict(change, sha256="0" * 64),
            dict(change, diff=change["diff"].replace("before", "other")),
        ):
            with self.assertRaises(ValueError):
                bench.changed_text("expiry.py", "before\n", bad)

    def test_quality_writes_must_explain_the_diff(self):
        spec = {
            "files": {"file": "old\n"},
            "editable": ["file"],
            "category": "document",
        }
        change = {
            "diff": "--- original/file\n+++ candidate/file\n@@ -1 +1 @@\n-old\n+new\n",
            "sha256": hashlib.sha256(b"new\n").hexdigest(),
        }
        call = {
            "name": "write_file",
            "arguments": json.dumps({"path": "file", "content": "new\n"}),
            "result": {"written": "file"},
        }
        bench.check_edits(spec, {"changes": {"file": change}, "calls": [call]})
        edit = dict(
            call,
            name="apply_patch",
            arguments=json.dumps({"path": "file", "old": "old\n", "new": "new\r\n"}),
        )
        failed = {"result": {"kind": "invalid_tool_call", "error": "bad arguments"}}
        bench.check_edits(spec, {"changes": {"file": change}, "calls": [failed, edit]})
        for calls in (
            [],
            [dict(call, arguments=json.dumps({"path": "file", "content": "other\n"}))],
            [edit, edit],
            [dict(edit, name="format_go")],
        ):
            with self.assertRaises(ValueError):
                bench.check_edits(spec, {"changes": {"file": change}, "calls": calls})

    def test_quality_formatter_requires_a_go_diff_and_honors_later_writes(self):
        spec = {
            "files": {"a.go": "old\n"},
            "editable": ["a.go"],
            "category": "document",
        }
        change = {
            "diff": "--- original/a.go\n+++ candidate/a.go\n@@ -1 +1 @@\n-old\n+new\n",
            "sha256": hashlib.sha256(b"new\n").hexdigest(),
        }
        format_call = {"name": "format_go", "result": {"passed": True}}
        write = {
            "name": "write_file",
            "arguments": json.dumps({"path": "a.go", "content": "wrong\n"}),
            "result": {"written": "a.go"},
        }
        record = {"changes": {"a.go": change}, "calls": [format_call]}
        bench.check_edits(spec, record)
        with patch.dict(change, sha256="0" * 64), self.assertRaises(ValueError):
            bench.check_edits(spec, record)
        record["calls"].append(write)
        with self.assertRaisesRegex(ValueError, "recorded edits"):
            bench.check_edits(spec, record)

    def test_unpinned_reference_rejected_before_loading(self):
        path = self.suite / "upstream/rigmark/receipt.py"
        path.parent.mkdir(parents=True)
        path.write_text("raise AssertionError('untrusted')\n")
        with self.assertRaises(ValueError):
            bench.verify_reference(self.suite, self.raw)

    def test_requires_full_evidence_even_after_rehash(self):
        for name, path, value in (
            ("result", "suite", "a" * 40),
            ("result", "upstreams.rigmark", "a" * 40),
            ("result", "portable", True),
            ("result", "effort", "medium"),
            ("result", "trial", "a" * 24),
            ("result", "requested", LANES[:-1]),
            ("result", "protocol.quality_tasks", TASKS[:-1]),
            ("result", "errors", {"decode": "transport failure"}),
            ("result", "error", "interrupted"),
            ("result", "appliance.driver", "580.123.01"),
            ("result", "lanes.decode.code.tokens_s", 500.0),
            ("result", "lanes.decode.prose.output_tokens", [1]),
            ("result", "lanes.prefill.262144", {"skip": "context limit"}),
            ("result", "lanes.quality.python-expiry.tokens", None),
            ("result", "lanes.c4.warmup.complete", False),
            ("result", "lanes.concurrency.8", {}),
            ("result", "lanes.needles.total", 22),
            ("result", "lanes.fidelity.long_32k", {"skip": "cap"}),
            ("rigmark", "settings.temperature", 0.7),
            ("rigmark", "schema", 2),
            ("rigmark", "protocol.repository_source_sha256", "0" * 64),
            ("rigmark", "protocol.prompts_sha256", "1" * 64),
            ("rigmark", "run.finished_at", "2020-01-01T10:00:00+00:00"),
            ("rigmark", "decode.code.runs.1.measured_sse_events", 1),
            ("rigmark", "decode.code.runs.1.time_to_first_visible_seconds", 4.0),
            ("rigmark", "decode.code.runs.1.response_tail_seconds", 0.9),
            ("rigmark", "decode.code.pooled_decode_tokens_per_second", 0.1),
            ("rigmark", "decode.structured.ttft_seconds.p90", 0.1),
            ("rigmark", "decode.prose.runs", []),
            ("rigmark", "decode.code.runs.0.decode_seconds", 2.0),
            ("rigmark", "decode.code.runs.0.decode_tokens_per_second", 98.0),
            ("rigmark", "decode.code.runs.0.stream_done_marker", False),
            ("rigmark", "decode.structured.completion_gate.passed", 5),
            ("prefill-8192", "cold.runs.0.cached_prompt_tokens", False),
            ("prefill-8192", "warm_replay.runs.0.measured_sse_events", 0),
            ("prefill-32768", "cold.runs.2.ttft_seconds", -1.0),
            (
                "prefill-65536",
                "warm_replay.runs.0.effective_prefill_tokens_per_second",
                1.0,
            ),
            ("prefill-262144", "warm_replay.runs.1.cache_salt_sha256", "0" * 64),
            ("c4-3", "requests.2.done", False),
            ("c4-2", "requests.3.prompt_sha256", "0" * 64),
            ("c4-0", "requests.1.usage.completion_tokens", 399),
            ("concurrency", "8.rounds.2.streams", []),
            ("concurrency", "2.rounds.0.completion_tokens", 500),
            ("concurrency", "2.rounds.0.wall_seconds", 500.0),
            ("concurrency", "2.rounds.0.streams.0.time_to_first_visible_seconds", 4.0),
            ("concurrency", "2.per_stream_ttft_seconds.minimum", 0.7),
            ("needles", "cases.1.error", "failed request"),
            ("needles", "cases.3.table", 0),
            ("needles", "cases.4.code", "c000001"),
            ("needles", "cases.22.key", "k000003"),
            ("needles", "cases.7.output_tail", "12345678"),
            ("fidelity", "summary.supported", False),
            ("fidelity", "chunks.46.scored_tokens", 32),
            ("fidelity", "chunks.0.non_finite", 1),
            ("fidelity", "chunks.2.ppl", float("nan")),
            (task_file("go-worker-pool")[:-5], "events", []),
            (task_file("go-worker-pool")[:-5], "task_sha256", "0" * 64),
            (task_file("python-expiry")[:-5], "calls.0.arguments", '{"other":1}'),
            (task_file("python-expiry")[:-5], "calls.0.result", {}),
            (
                task_file("python-expiry")[:-5],
                "events.0.message.tool_calls.0.type",
                "other",
            ),
            (task_file("python-expiry")[:-5], "changes", {}),
            (task_file("python-expiry")[:-5], "usage.prompt_tokens", 1),
            (task_file("python-expiry")[:-5], "tool_diagnostics.parsed_calls", 0),
            (task_file("python-expiry")[:-5], "acceptance.exit_code", 0),
            (task_file("stock-transfer")[:-5], "answer", "other answer"),
            (task_file("python-expiry")[:-5], "category", "tools"),
            (task_file("python-expiry")[:-5], "task_status", "exploratory"),
            (
                task_file("security-boundary")[:-5],
                "started_at",
                "2020-01-01T10:00:00+00:00",
            ),
            (task_file("ticket-routing")[:-5], "observed_models", ["other"]),
            (task_file("python-expiry")[:-5], "checks", {"acceptance": True}),
            (task_file("payment-recovery")[:-5], "events.0.finish_reason", "length"),
            (task_file("statement-redact")[:-5], "passed", True),
            (task_file("payment-recovery")[:-5], "request.seed", 123),
            (task_file("security-boundary")[:-5], "failure", "HTTPError: 500"),
        ):
            file = self.raw / (name + ".json")
            original = file.read_bytes()
            data = load(file)
            obj = data
            *keys, field = path.split(".")
            for key in keys:
                obj = obj[int(key) if isinstance(obj, list) else key]
            obj[field] = value
            dump(file, data)
            checksums(self.raw)
            with (
                self.subTest(name=name, path=path),
                self.assertRaises((ValueError, KeyError)),
            ):
                bench.validate_raw(self.raw, self.meta)
            file.write_bytes(original)

    def test_integrity_and_exact_inventory(self):
        sums = self.raw / "SHA256SUMS"
        sums.write_text(sums.read_text() + "0" * 64 + "  ../appliance.json\n")
        with self.assertRaises(ValueError):
            bench.validate_raw(self.raw, self.meta)
        checksums(self.raw)
        card = self.raw / "CARD.md"
        card.write_text("changed")
        with self.assertRaises(ValueError):
            bench.validate_raw(self.raw, self.meta)
        card.unlink()
        checksums(self.raw)
        with self.assertRaises(ValueError):
            bench.validate_raw(self.raw, self.meta)
        card.symlink_to(self.metadata)
        checksums(self.raw)
        with self.assertRaises(ValueError):
            bench.validate_raw(self.raw, self.meta)


class Workflow(Fixture):
    def setUp(self):
        super().setUp()
        reference = patch.object(bench, "verify_reference", create=True)
        self.reference = reference.start()
        self.addCleanup(reference.stop)
        self.meta = self.prepare("long")
        self.metrics = {
            "nosia_context_tokens": 524288,
            "nosia_sessions": 4,
            "nosia_prefix_snapshots_per_session": 6,
            "nosia_draining": 0,
            "vllm:num_requests_waiting": 0,
            "vllm:num_requests_running": 0,
            "nosia_constrained_mtp_enabled": 0,
            "nosia_fast_top_k_enabled": 0,
            "nosia_parallel_masks_enabled": 0,
            "nosia_partial_top_k_enabled": 0,
            "nosia_fused_prefill_enabled": 0,
            "nosia_native_expert_enabled": 0,
            "nosia_sparse_draft_enabled": 0,
            "nosia_gb10_kernels_enabled": 0,
            "nosia_shared_int4_enabled": 0,
            "nosia_gb10_pipeline_enabled": 0,
            "nosia_gb10_fusion_enabled": 0,
            "nosia_gb10_projections_enabled": 0,
            "nosia_gb10_first_pair_enabled": 0,
            "nosia_gb10_decode_attention_enabled": 0,
            "nosia_split_mtp_enabled": 0,
            "nosia_prefix_tail_enabled": 0,
            "nosia_grammar_cache_mib": 0,
        }
        self.version = "Nosia Nano 9.2.1"
        self.client = SimpleNamespace(
            BASE="http://127.0.0.1:8888/v1", KEY="fixture" * 6, send=self.send
        )
        self.raw = self.run_dir / "raw"

    def send(self, url, *, key="fixture"):
        route = url.removeprefix("http://127.0.0.1:8888")
        if key is None:
            self.assertEqual(route, "/metrics")
            raise HTTPError(url, 401, "", {}, None)
        if route == "/metrics":
            lines = "".join(f"{k} {v}\n" for k, v in self.metrics.items())
            return BytesIO(lines.encode())
        if route == "/version":
            data = {"engine": "nosia-nano", "version": self.version}
        else:
            self.assertEqual(route, "/v1/models")
            data = {"data": [{"id": MODEL, "max_model_len": 524288}]}
        return BytesIO(json.dumps(data).encode())

    def runner(self, command, *, env, check):
        self.assertTrue(check)
        self.assertEqual(env["OPENAI_API_KEY"], self.client.KEY)
        self.assertEqual(env["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertEqual(
            [str(x) for x in command],
            [
                sys.executable,
                str(self.suite / "run.py"),
                "--base-url",
                "http://127.0.0.1:8888",
                "--model",
                MODEL,
                "--metadata",
                str(self.run_dir / "appliance.json"),
                "--out",
                str(self.raw),
                "--comparison-id",
                "sparkmodelbench-v1",
                "--trial",
                self.meta["trial"],
                "--effort",
                "low",
                "--lanes",
                *LANES,
            ],
        )
        self.assertFalse(self.raw.exists())
        receipts(self.raw, self.meta)

    def test_explicit_run_then_offline_validation(self):
        with patch.object(subprocess, "run", self.runner):
            bench.live(self.run_dir, self.suite, self.client)
            self.reference.assert_called_once_with(self.suite, self.raw)
            with self.assertRaises(ValueError):
                bench.live(self.run_dir, self.suite, self.client)
        for file in self.run_dir.rglob("*"):
            if file.is_file():
                self.assertNotIn(self.client.KEY, file.read_text())
        self.heads.clear()  # No Git or credentials required for review.
        bench.validate(self.run_dir, self.suite)
        self.assertEqual(self.reference.call_count, 2)
        dump(self.run_dir / "appliance.json", dict(self.meta, commit="c" * 40))
        with self.assertRaises(ValueError):
            bench.validate(self.run_dir, self.suite)
        dump(self.run_dir / "appliance.json", self.meta)
        (self.raw / "CARD.md").write_text("different\n")
        checksums(self.raw)
        with self.assertRaises(ValueError):
            bench.validate(self.run_dir, self.suite)

    def test_cli_stages_use_the_same_private_directory(self):
        self.run_dir = self.run_dir.parent / "via cli"
        self.raw = self.run_dir / "raw"
        output = StringIO()

        def cli(stage, *extra):
            argv = [
                "sparkmodelbench.py",
                "--suite",
                str(self.suite),
                stage,
                str(self.run_dir),
                *extra,
            ]
            with patch.object(sys, "argv", argv), redirect_stdout(output):
                bench.main()

        cli(
            "--prepare",
            "--metadata",
            str(self.metadata),
            "--commit",
            COMMIT,
            "--profile",
            "long",
        )
        self.assertIn("no measurements taken", output.getvalue())
        self.meta = load(self.run_dir / "appliance.json")
        live = bench.live
        with (
            patch.object(bench, "live", lambda d, s: live(d, s, self.client)),
            patch.object(subprocess, "run", self.runner),
        ):
            cli("--live")
        self.heads.clear()
        with patch.object(bench, "live", side_effect=AssertionError):
            cli("--validate")
        self.assertEqual(output.getvalue().count("Verified all seven lanes"), 2)
        self.assertNotIn(self.client.KEY, output.getvalue())
        (self.run_dir / "manifest.json").unlink()
        for extra in ((), ("--commit", COMMIT)):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                cli("--validate", *extra)
            self.assertEqual(exc.exception.code, 2)

    def test_stops_before_runner_on_mismatch(self):
        with patch.object(subprocess, "run", side_effect=AssertionError):
            for name in (
                "nosia_context_tokens",
                "nosia_sessions",
                "nosia_draining",
                "vllm:num_requests_waiting",
                "nosia_fast_top_k_enabled",
            ):
                with patch.dict(self.metrics, {name: 9}), self.assertRaises(ValueError):
                    bench.live(self.run_dir, self.suite, self.client)
            self.client.BASE = "http://remote.invalid/v1"
            with self.assertRaises(ValueError):
                bench.live(self.run_dir, self.suite, self.client)
            self.client.BASE = "http://127.0.0.1:8888/v1"
            self.version = "Nosia Nano 7.1.0"
            with self.assertRaises(ValueError):
                bench.live(self.run_dir, self.suite, self.client)
            self.assertEqual(
                [x.name for x in self.run_dir.iterdir()], ["appliance.json"]
            )

    def test_require_accelerator_state_and_full_session_capacity(self):
        bench.observe(self.client, self.meta)
        toggles = [k for k in self.metrics if k.endswith("_enabled")]
        for key in toggles:
            with self.subTest(key=key), patch.dict(self.metrics):
                del self.metrics[key]
                with self.assertRaises(ValueError):
                    bench.observe(self.client, self.meta)
                self.metrics[key] = 2
                with self.assertRaises(ValueError):
                    bench.observe(self.client, self.meta)
        with patch.dict(self.metrics, {"nosia_gb10_expert_reuse_enabled": 1}):
            with self.assertRaisesRegex(ValueError, "requires native experts"):
                bench.observe(self.client, self.meta)
            self.metrics["nosia_native_expert_enabled"] = 1
            self.assertEqual(bench.observe(self.client, self.meta)["metrics"], self.metrics)
        with patch.dict(self.metrics, {"nosia_gb10_expert_rows_enabled": 1}):
            with self.assertRaisesRegex(ValueError, "two output rows"):
                bench.observe(self.client, self.meta)
            self.metrics["nosia_native_expert_enabled"] = 1
            self.assertEqual(bench.observe(self.client, self.meta)["metrics"], self.metrics)
            self.metrics["nosia_gb10_expert_reuse_enabled"] = 1
            with self.assertRaisesRegex(ValueError, "two output rows"):
                bench.observe(self.client, self.meta)
        with patch.dict(self.metrics, {"nosia_gb10_sparse_w2_enabled": 1}):
            with self.assertRaisesRegex(ValueError, "sparse W2"):
                bench.observe(self.client, self.meta)
            self.metrics["nosia_native_expert_enabled"] = 1
            self.assertEqual(bench.observe(self.client, self.meta)["metrics"], self.metrics)
            self.metrics["nosia_gb10_expert_rows_enabled"] = 1
            with self.assertRaisesRegex(ValueError, "sparse W2"):
                bench.observe(self.client, self.meta)
        with patch.dict(self.metrics, {"nosia_sparse_draft_enabled": 1}):
            with self.assertRaises(ValueError):
                bench.observe(self.client, self.meta)
            self.metrics["nosia_constrained_mtp_enabled"] = 1
            observed = bench.observe(self.client, self.meta)
            self.assertEqual(observed["metrics"], self.metrics)
        with (
            patch.dict(self.metrics, {"nosia_future_enabled": 3}),
            self.assertRaises(ValueError),
        ):
            bench.observe(self.client, self.meta)
        with (
            patch.dict(self.metrics, {"nosia_paged_cache_retired_sessions": 1}),
            self.assertRaises(ValueError),
        ):
            bench.observe(self.client, self.meta)

    def test_original_seven_series_uses_six_switches(self):
        self.version = "Nosia Nano 7.7.0"
        del self.metrics["nosia_split_mtp_enabled"]
        del self.metrics["nosia_prefix_tail_enabled"]
        del self.metrics["nosia_gb10_decode_attention_enabled"]
        del self.metrics["nosia_gb10_first_pair_enabled"]
        del self.metrics["nosia_gb10_fusion_enabled"]
        del self.metrics["nosia_gb10_projections_enabled"]
        for name in ("sparse_draft", "gb10_kernels", "shared_int4", "gb10_pipeline"):
            del self.metrics[f"nosia_{name}_enabled"]
        meta = dict(self.meta, version=self.version)
        bench.observe(self.client, meta)
        del self.metrics["nosia_native_expert_enabled"]
        with self.assertRaises(ValueError):
            bench.observe(self.client, meta)

    def test_v9_requires_both_experiment_flags_and_matching_snapshot_count(self):
        self.version = "Nosia Nano 9.0.0"
        meta = dict(self.meta, version=self.version)
        with patch.dict(self.metrics):
            del self.metrics["nosia_split_mtp_enabled"]
            del self.metrics["nosia_prefix_tail_enabled"]
            with self.assertRaisesRegex(ValueError, "missing acceleration switch"):
                bench.observe(self.client, meta)
        self.metrics.update(nosia_prefix_tail_enabled=1, nosia_split_mtp_enabled=1)
        self.assertEqual(bench.observe(self.client, meta)["metrics"], self.metrics)
        self.metrics["nosia_prefix_snapshots_per_session"] = 2
        with self.assertRaisesRegex(ValueError, "tail"):
            bench.observe(self.client, meta)
        self.metrics["nosia_prefix_tail_enabled"] = 0
        bench.observe(self.client, meta)

    def test_paging_and_integrated_builds_share_a_version_but_not_switches(self):
        self.version = "Nosia Nano 8.0.0"
        del self.metrics["nosia_split_mtp_enabled"]
        del self.metrics["nosia_prefix_tail_enabled"]
        initial = dict(
            self.meta,
            version=self.version,
            commit="dbacc635d1ef210b4ec00511c3054a0740fff17b",
        )
        integrated = dict(initial, commit="0159ac4a9a39f047a7b70df23ca83255ded9a108")
        current = dict(self.meta, version=self.version)
        bench.observe(self.client, current)
        joined = dict(initial, commit="7f34d0882ea79b101f63c04c23b11e473b9b2c76")
        del self.metrics["nosia_gb10_decode_attention_enabled"]
        with self.assertRaisesRegex(ValueError, "missing acceleration switch"):
            bench.observe(self.client, current)
        bench.observe(self.client, joined)
        projected = dict(initial, commit="7c0dcb8e5dd9781e5803a1c2836bbaab3a6d5941")
        del self.metrics["nosia_gb10_first_pair_enabled"]
        with self.assertRaisesRegex(ValueError, "missing acceleration switch"):
            bench.observe(self.client, joined)
        with (
            patch.dict(self.metrics, {"nosia_gb10_decode_attention_enabled": 1}),
            self.assertRaisesRegex(ValueError, "missing acceleration switch"),
        ):
            bench.observe(self.client, projected)
        bench.observe(self.client, projected)
        for key in ("nosia_gb10_projections_enabled", "nosia_gb10_fusion_enabled"):
            del self.metrics[key]
            with self.assertRaisesRegex(ValueError, "missing acceleration switch"):
                bench.observe(self.client, projected)
        bench.observe(self.client, integrated)
        with (
            patch.dict(self.metrics, {"nosia_gb10_first_pair_enabled": 0}),
            self.assertRaisesRegex(ValueError, "missing acceleration switch"),
        ):
            bench.observe(self.client, integrated)
        for name in ("sparse_draft", "gb10_kernels", "shared_int4", "gb10_pipeline"):
            del self.metrics[f"nosia_{name}_enabled"]
            with self.assertRaisesRegex(ValueError, "missing acceleration switch"):
                bench.observe(self.client, integrated)
        bench.observe(self.client, initial)
        with (
            patch.dict(self.metrics, {"nosia_shared_int4_enabled": 0}),
            self.assertRaisesRegex(ValueError, "missing acceleration switch"),
        ):
            bench.observe(self.client, initial)
        del self.metrics["nosia_native_expert_enabled"]
        with self.assertRaisesRegex(ValueError, "missing acceleration switch"):
            bench.observe(self.client, initial)

    def test_no_success_manifest_if_runner_fails_or_configuration_changes(self):
        for fault in ("runner", "server", "missing"):
            self.run_dir = self.run_dir.parent / fault
            self.meta = self.prepare("long")
            self.raw = self.run_dir / "raw"
            self.metrics["nosia_sessions"] = 4

            def failing(*args, fault=fault, **kwargs):
                self.runner(*args, **kwargs)
                if fault == "runner":
                    raise subprocess.CalledProcessError(1, args[0])
                if fault == "server":
                    self.metrics["nosia_sessions"] = 3
                if fault == "missing":
                    (self.raw / "fidelity.json").unlink()

            with (
                patch.object(subprocess, "run", failing),
                self.assertRaises((ValueError, subprocess.CalledProcessError)),
            ):
                bench.live(self.run_dir, self.suite, self.client)
            self.assertFalse((self.run_dir / "manifest.json").exists())
            with self.assertRaises(ValueError):
                bench.validate(self.run_dir, self.suite)


def reference_case(suite):
    """Optional integration check against a local, pinned checkout."""
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw"
        receipts(raw, {"trial": "f" * 24})
        bench.verify_reference(suite, raw)
        file = raw / "concurrency.json"
        data = load(file)
        data["2"]["rounds"][0]["streams"][0].update(
            wall_seconds=20.0, response_tail_seconds=18.5
        )
        dump(file, data)
        with unittest.TestCase().assertRaisesRegex(
            ValueError, "shorter than a member stream"
        ):
            bench.verify_reference(suite, raw)


if __name__ == "__main__":
    unittest.main()
