# Compare SparkModelBench prompt fidelity offline

Use Python 3.10+ from the Nano checkout. Supply two original `fidelity.json`
files, each beside its own `result.json`. The command reads those files locally
and prints JSON. It never runs inference, modifies receipts or assigns a score.

```sh
python3 tests/fidelity_compare.py --candidate /path/to/nano/raw/fidelity.json \
  --reference /path/to/external/high-precision/fidelity.json

python3 tests/fidelity_compare.py --candidate /path/to/nano/raw/fidelity.json \
  --diagnostic /path/to/earlier/reduced/fidelity.json

python3 -m unittest tests.test_fidelity_compare
```

`--reference` requires an independent run whose `result.json` appliance declares
**both** `quantisation` and `kv_cache_dtype` as `BF16`, `FP16` or `FP32`
(case-insensitive, exact values). A BF16 output head alone cannot qualify.
Reduced declarations start with `Reduced precision.` or a format such as
`FP4`, `NVFP4`, `MXFP4`, `FP8`, `INT4` or `Q8`. Unknown formats fail closed.
`--diagnostic` requires two reduced runs and reports `diagnostic_only` with
a `peer` field. There is no precision override.

## What the comparison checks

- Both files must agree on the fidelity summary. The companion must record
  the pinned v2 protocol, requested fidelity lane, empty `errors`, suite commit,
  distinct trial ID, model, checkpoint revision, tokenizer, serving engine and
  binary or image SHA-256. Suite commits may differ.
- Both runs must use the [qualification](sparkmodelbench.md) model and revision,
  pinned corpus, `echo` API and 32 skipped tokens per prompt. The 46 short
  chunks and one long chunk must have the expected ordered IDs and buckets.
  Categories and both prompt and scored token counts must match per ID.
- Reference comparisons require identical tokenizer declarations. Diagnostics
  also recognize the two historical Tekken descriptions: v7.1 names the
  checkpoint's `tekken.json`; v8 supplies its [SHA-256](../model.sha256).
  The command matches their tokenizer sentences separately from C4 settings.
- The validator checks each `nll_sum` against recorded mean NLL and perplexity
  within receipt rounding, rebuilds summaries and rejects nonzero `non_finite`,
  invalid JSON numbers, duplicate keys and inconsistent counts.

For `short`, `long_32k` and `overall`, mean NLL is the sum of raw `nll_sum`
values divided by total scored tokens. `delta_nll` is candidate minus reference
or peer in nats/token. `max_abs_chunk_delta_nll` gives the largest absolute
per-chunk mean difference. `ppl_ratio` divides candidate perplexity by the
other run's perplexity, using `exp(min(mean_nll, 50))` for each.
Exit 0 means the requested comparison succeeded. Invalid inputs exit 2.

The v8 `df3d7fe` 270K and v7.1 FP4 receipts give a diagnostic NLL sum of
54,101.123994 each over 52,384 scored tokens, zero difference in every chunk
and a perplexity ratio of 1. Both runs use reduced precision. A high-precision
comparison still requires an external receipt. Independently verify the
provider's declarations and archive checksums: these files cannot establish
which weights, tokenizer bytes or arithmetic actually ran.
