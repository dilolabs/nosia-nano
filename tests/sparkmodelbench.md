# SparkModelBench qualification

Run the client from a clean Nano checkout with Python 3.10+ and Git.
`python3 tests/sparkmodelbench.py --self-test` uses synthetic receipts and a
fake server and runner. It needs no SparkModelBench checkout, network, Docker,
GPU or credentials. `--prepare` and `--validate` are also offline.
Add `--suite /path/to/sparkmodelbench` to `--self-test` to also exercise
the upstream validators with synthetic data.

Archive both server observations. Validation requires binary acceleration
switches, constrained MTP for sparse proposals and zero retired sessions
when the paged gauge is present. The original 7.7–7.9 and 8.0.0 paging
candidate (`dbacc635d1ef210b4ec00511c3054a0740fff17b`) expose six switches.
The pipeline builds (`0159ac4` and `23f755f`) also report sparse draft,
GB10 kernels, shared INT4 and the GB10 pipeline. The projected build
(`7c0dcb8`) adds GB10 fusion and grouped projections. The grouped prefill
build (`7f34d08`) adds `nosia_gb10_first_pair_enabled`. The final 8.0 build
also reports `nosia_gb10_decode_attention_enabled`. Version 9.0 requires
`nosia_split_mtp_enabled` and `nosia_prefix_tail_enabled` for a total of
sixteen binary switches. The tail policy requires six snapshots. Partial
sets are rejected, including a newer field without the
preceding group. The source checkout must still match the prepared commit,
including for offline validation.

## Prepare one profile

Use a trusted local SparkModelBench checkout at
`ecc51d7b4747dceda20e0b0f235ba353f9bf9359` with its two pinned submodules.
The client checks the workload files and both submodules, ignoring unrelated
leaderboard output. It never updates the checkout or installs dependencies.

Create a **public** JSON file outside both checkouts. Include exactly these
fields. Replace all `CHANGE ME` values with the actual configuration. Use
`sha256:` followed by 64 lowercase hex digits for the executable or image
digest. Record which one you used in `scheduler`, along with launch flags.

```json
{
  "hardware": "CHANGE ME: machine, GPU count and OS",
  "topology": "CHANGE ME: parallelism and client placement",
  "negotiated_link_speed": "CHANGE ME: measured rate or not applicable",
  "model_revision": "9cd610c3f4de49ebdaed5ca745acee74757713d6",
  "tokenizer": "CHANGE ME: tokenizer and revision",
  "quantisation": "CHANGE ME: weight and activation formats",
  "kv_cache_dtype": "CHANGE ME: cache precision",
  "serving_image": "CHANGE ME: sha256:...",
  "drafter": "CHANGE ME: speculation, depth and sampling",
  "scheduler": "CHANGE ME: batching, flags and digest type",
  "competing_traffic": "CHANGE ME: none on an isolated server",
  "driver": "CHANGE ME: numeric NVIDIA driver version",
  "toolchain": "CHANGE ME: Rust X.Y.Z, CUDA X.Y.Z, compiler and library versions"
}
```

Verify the checkpoint files against `model.sha256` and the executable
against the build record before declaring their identities. The HTTP API
cannot attest the binary, source commit, weights, driver or toolchain.
The client checks the full local Nano commit, reads its Cargo version,
and includes the declarations and request settings in the upstream receipts.

```sh
suite=/path/to/sparkmodelbench
run=/path/to/new-results/nano-standard-01
python3 tests/sparkmodelbench.py --prepare "$run" --suite "$suite" \
  --metadata /path/to/public-metadata.json --commit "$(git rev-parse HEAD)" \
  --profile standard
```

The parent directory must exist. Choose a new directory outside the checkouts
and historical archives for each trial, including retries. `standard` requires
270,336 tokens and eight sessions; `long` requires 524,288 tokens and four
sessions. Both run the complete 1/2/4/8-client sweep. Inspect `appliance.json`
before launching. Preparation generates a fresh C4 trial and takes no samples.

## Live run on a trusted, isolated GB10 only

Use an idle server with no redirects, an authenticated loopback endpoint,
and a dedicated key with inference and metrics access. Allow the full
request and token budgets. The pinned RigMark Quality runtime image
`rigmark-quality-runtime:0.4` and Docker must already be available.
During a live benchmark, upstream Quality tests generated programs in
containers. Use only the offline modes when execution of model output is
prohibited.
RigMark can contact GitHub for its release check. The upstream runner
receives the key via `OPENAI_API_KEY` in its process environment.

```sh
export NANO_BASE_URL=http://127.0.0.1:8888/v1
export NANO_API_KEY_FILE=/path/to/private-key-file
python3 tests/sparkmodelbench.py --live "$run" --suite "$suite"
```

The client rechecks both checkouts, `/version`, `/v1/models` and `/metrics`.
It launches upstream `run.py` once with protocol v2, `sparkmodelbench-v1`,
low effort and all seven lanes, including concurrency. It keeps the original
outputs in `raw/` and checks server settings again after the run. Review the
before/after snapshots for the active performance options. Two idle snapshots
cannot establish continuous isolation. Keep failed attempts separate; a run
that has started cannot be resumed.

## Review offline

```sh
python3 tests/sparkmodelbench.py --validate "$run" --suite "$suite"
```

Validation requires a trusted local checkout. The client checks the SHA-256
of RigMark's `receipt.py` and Quality's `tasks.py` before loading them. It
combines decode, prefill and concurrency in memory for the official validator,
checks SSE timing and recomputes each completion gate from the saved text.
Quality checks cover task identities, turn and tool transcripts, final answers,
timing, usage, grading records and file diffs. The client reconstructs edits
as text and checks file hashes. It never runs generated code or repeats tool
calls, formatting or grading. After a recorded Go formatting step, the diff
and digest provide the evidence for the formatted text.

The client rebuilds all 16 C4 prompt hashes and matches the 24 Needles
keys, codes and expected values against the frozen seeded workload.
Needles stores only the last 120 characters of each response. Shorter
responses can be graded again in full. At the limit the validator can
check the recorded outcome against the expected value but cannot recover
earlier text or verify which prompt the server actually received.

Keep the whole directory. `manifest.json` binds the appliance, observations,
`raw/result.json` and upstream `raw/SHA256SUMS`. The checksums detect changes;
store the manifest separately if you need an independent record. Validation
requires the two cards, all raw files, 15 decode samples, 15 cold/replay
pairs, a C4 warmup and three measured rounds of four streams, 12 quality
tasks, 24 retrievals, 46 short and one long prompt scored via `echo`, and
three concurrency rounds per level. Missing evidence, transport errors,
changed controls or invalid statistics exit 2. A measured cache miss,
incorrect answer or failed model check remains an outcome. Exit 0 confirms
complete evidence; it gives no SparkIndex score or release decision.
Read `raw/CARD.md` and `raw/rigmark.card.txt` alongside the JSON. Review
metadata, model outputs and tool traces for private information before sharing.
