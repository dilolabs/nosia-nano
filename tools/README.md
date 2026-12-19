# Benchmark tools

Follow the [fourth Spark run](SPARK.md#fourth-spark-run) to build the previous
and current engines from Git, then compare fixed MTP3 with compact NVFP4
context. `--sparse-w2` also checks the memory budgets and profiles real W2 loads.

For the [second Spark run](SPARK.md#second-spark-run), use
`MODEL_DIR=/path/to/checkpoint bash tools/check-spark.sh --decode`.
`spark_decode.py` compares five configurations and checks greedy tokens and
draft counts. It can also summarize adaptive MTP graph kernels with Nsight
Systems. Run `python3 tools/spark_decode.py --self-test` offline.

For the opt-in INT4 decode experiment, see the [DGX Spark runbook](SPARK.md).
`spark_pdl.py` compares the same engine with `NANO_PDL=0` and `1` and writes
a Markdown report after checking graph rewrites and greedy token parity.

These tools reproduce the ds4-dfm-rs HVQ sweep and graph protocol on Nosia Nano.

- `bench_sweep.py` drives a running HTTP server through full-prefill context
  frontiers. Each frontier gets one greedy request with a fresh cache salt and
  128 generated tokens. Server scheduler timers supply prefill and decode
  rates, and the CSV keeps the ds4 speed-bench columns plus the extra timing
  and MTP counters needed here.
- `plot_bench.py` renders the ds4 HVQ style graphs. `--single` draws one sweep
  with dual prefill and generation axes. `--data DIR` reads
  `<prefix>-N.csv` runs for two cache modes, writes `summary.json` and
  `tables.md`, and draws a two-panel graph with median curves and min-max
  bands. Both modes use only the Python standard library; `--png` optionally
  writes a PNG when matplotlib is installed.

## Sweep a server

The server must be idle and authenticated. Set `NANO_BASE_URL` and
`NANO_API_KEY_FILE`, or pass `--base-url` and `--api-key-file`.

```sh
export NANO_BASE_URL=http://127.0.0.1:8024/v1
export NANO_API_KEY_FILE="$HOME/.config/nosia-nano/api-key"

python3 tools/bench_sweep.py --expect-cache e4m3 --label e4m3 \
  --commit "$(git rev-parse HEAD)" --flags "release, FP4, MTP, paged-context" \
  --corpus corpus.txt --output run/e4m3-1.csv
```

Use a corpus large enough for the largest frontier. Without `--corpus` the
script generates a deterministic tide-log corpus large enough for the
requested frontiers. The default frontiers are 2,048 through 65,536 in
2,048-token steps. The script rejects a busy server, a cache mode that does
not match `--expect-cache`, a cache hit, a token count mismatch or a
non-greedy finish. Its sidecar `<csv>.meta.json` records the server version,
commit, settings, cache mode and corpus SHA-256 without credentials or local
paths.

## Render a campaign

Collect at least one CSV per cache mode in one directory:

```text
run/e4m3-1.csv
run/nvfp4-1.csv
```

Then render the comparison:

```sh
python3 tools/plot_bench.py --data run \
  --left-prefix e4m3 --right-prefix nvfp4 \
  --left-label "E4M3 cache" --right-label "NVFP4 cache" \
  --title "Nosia Nano NVFP4 KV cache on one DGX Spark / GB10" \
  --heading "Nosia Nano KV cache throughput"
```

The tool validates that every run has the same frontiers and prompt token
counts, that no request hit the cache and that all timing values are positive
and finite. It writes `run/summary.json`, `run/tables.md` and
`run/throughput.svg`. A `run/plot.json` file can override the title, subtitle,
heading, labels, prefixes, colors and footer lines, matching the ds4 HVQ
campaign layout.

For one sweep and the dual-axis single plot:

```sh
python3 tools/plot_bench.py --single run/e4m3-1.csv -o run/e4m3-1.svg
```

Run the offline checks with:

```sh
python3 tools/bench_sweep.py --self-test
python3 tools/plot_bench.py --self-test
```

The protocol follows ds4-dfm-rs `speed-bench/ds41_spark_sweep.sh`,
`speed-bench/plot_speed.py` and `docs/benchmarks/plot-ds41-64k.py`. The
measured GB10 record and raw CSV, metadata and graph files are kept under
`tools/benchmarks/nvfp4-gb10-2026-12-19/` for reuse.
