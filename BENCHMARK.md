# Nosia Nano — DGX Spark measurements

## 10.3.0 engine baseline · 270K

The [source measured at `11e2799`](https://github.com/dilolabs/nosia-nano/tree/11e2799f8c4ca7b76b478604721ad499d40665b2)
reported 10.2.0 and includes changes after the 10.2.0 tag. The 10.3.0
package retains its Rust and CUDA sources. These results belong to the
original executable, SHA-256
`9350a0c98377cc1e8f9a575096b3b4dcb29f7f03aeb39d63ffcc03636151ce01`.

On 2026-12-26 UTC, one DGX Spark GB10 ran all seven lanes of
[SparkModelBench ranked Protocol 5](https://github.com/Enntity/sparkmodelbench/tree/e05afdd53725125615ebf58dcbf9f03c1d0f3e0c)
with stock clocks, the standard native build, 270,336 positions, eight
sessions, FP4 + MTP, adaptive prefix caching, greedy decoding and low
reasoning effort. `NANO_GROUP_PREFILL=1` and `NANO_WIDE_MTP=1` were
enabled for the run. Both remain opt-in. `NANO_SPLIT_MTP=0`.

| Measurement | Result |
|---|---:|
| Median generation, code / prose / structured (tokens/s) | 93.54 / 93.86 / 116.23 |
| Geometric mean of the three generation rates (tokens/s) | 100.68 |
| Cold prefill, 8K / 32K / 64K / 128K / 256K (tokens/s) | 7,428 / 7,648 / 7,070 / 6,048 / 4,533 |
| Staggered C4, median wall time over three measured rounds (s) | 23.59 |
| Simultaneous 4 / 8 requests, aggregate (tokens/s) | 160.73 / 218.51 |
| Decode gates / Quality tasks / two-hop retrieval | 15/15 · 12/12 · 24/24 |
| Mean prompt NLL, short / 32K (nats) | 1.498921 / 0.676725 |

All 15 cold requests reported zero cached tokens and all 15 replays
reused their full prefixes. The simultaneous sweep includes prefill and
scheduling. All 45 streams used the 256-token limit on reasoning and
produced no visible answer. Staggered C4 measured visible output
separately. All 52,384 scored prompt tokens had finite log probabilities.
Prompt NLL does not test the decode shortlist or speculative verification.

The local SparkIndex 2.3 calculation was **83.6684** using the board at
`e05afdd` with this run added. Scores depend on the comparison set.
The planned second run on the 512K profile was stopped during Quality.
Only the complete 270K run is scored here.

## 10.1.0 prefix cache checks

On a shared GB10, a temporary harness loaded the checkpoint one layer at a
time to compare resumed and cold prefill at `514bcc295554`. Both 883 → 886
and 2,047 → 2,050 tokens produced the same first token and byte-identical
logits, hidden state, recurrent state, convolution history, K/V and DSA keys.
The second case crosses the boundary from dense to sparse attention.

The standalone CUDA cache tests also passed on the 270K, 512K and paged 1M
builds with synthetic weights. These checks cover correctness only. The
throughput and quality figures below apply to the revisions listed there.

## 10.0.0 engine baseline

The 10.0.0 candidate uses the Rust and CUDA sources from `f65c0c395e84`.
On 2026-12-21, a private GB10 comparison used the 270K × 8 Docker images
of `2dda38ef25fd` and `f65c0c395e84`, FP4 + MTP and three fresh 32,768-token
requests per image. All six requests reported zero cached tokens.

| Private measurement | `2dda38e` | `f65c0c3` |
|---|---:|---:|
| Median time to first token (s) | 5.394754 | 4.448920 |
| Cold 32K (tokens/s) | 6,074.049 | 7,365.383 |
| Eight clients, visible text after warm-up (tokens/s) | 178.624 | 178.531 |

The candidate's three first-token times were 4.448920129, 4.448497026
and 4.451239154 seconds. Separate full-model checks matched all 4,718,592
FP32 logits, 576 token IDs and 264 MTP decisions. The eight-client test
generated 96 visible tokens per stream. Its workload differs from the
standard concurrency lane. These private results carry no SparkIndex.

## SparkModelBench v2 with vision (2026-12-20)

The last qualification on December 20 was **`2dda38ef25fd`**. All eight standard runs used a
single GB10, 270,336 positions × 8 sessions, FP4 + MTP, six snapshots,
`throughput-attention-sparse` and low reasoning effort. The last four enabled
`NANO_GROUP_PREFILL=1` and `NANO_WIDE_MTP=1`, with `NANO_SPLIT_MTP=0`.
The historical V9 run predates vision. Each column represents one complete
seven-lane run.

| Metric | V9 `6ec0d56` | `bcebbd2` | `384980d` | `36631e0` | `30c3c4c` | `af1e4e0` | `2cc50bf` | `2dda38e` | Target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Decode, geometric mean (tokens/s) | 96.506 | 96.147 | 96.834 | 96.471 | 95.709 | 95.981 | 96.332 | 95.791 | ≥100 |
| Cold 32K prefill (tokens/s) | 5,202.028 | 5,459.499 | 5,737.733 | 5,842.544 | 5,840.681 | 5,850.007 | 5,901.726 | **6,160.306** | >7,500 |
| Eight clients, aggregate (tokens/s) | 186.076 | 186.426 | 186.736 | 186.391 | 196.484 | **206.032** | 205.987 | 205.703 | 220–240 |
| Quality | 10/12 | 10/12 | 10/12 | 10/12 | 10/12 | 10/12 | 10/12 | 10/12 | 12/12 |
| SparkIndex 2.1, historical snapshot `830aff7`, separate projections | 86.8 | 87.1 | 87.4 | 87.5 | 87.7 | 88.0 | 88.2 | 88.1 | >90 |

SparkIndex uses relative references. Scoring the first four together gives
86.7, 87.0, 87.3 and 87.5. The first three together scored 86.8, 87.0
and 87.4. The December 19 snapshot `3876718` gives **87.9 → 88.1 → 88.4 → 88.5 → 88.7**
for `36631e0`, `30c3c4c`, `af1e4e0`, `2cc50bf` and `2dda38e`, adding each run separately
after reproducing the public board byte for byte. Holding the public references
fixed gives 87.8 → 88.0 → 88.3 → 88.4 → 88.6. All scores are local estimates.
No result was submitted.

### Cold prefill qualification: `2dda38e`

Packing MXFP4 expert outputs in panels and prefetching two GDP steps
saved **233.058 ms** on the median 32K request. At each length even the
slowest of three trials beat the fastest previous trial. The runs used
the same checkpoint, suite, request settings, MTP policy and DSA selection.

| Cold tokens | Tokens/s, `2cc50bf` → `2dda38e` | Rate change | Median TTFT (s) | Time saved (ms) |
|---:|---:|---:|---:|---:|
| 8,192 | 6,035.267 → 6,218.682 | +3.04% | 1.317321 | 40.034 |
| 32,768 | 5,901.726 → 6,160.306 | +4.38% | 5.319216 | 233.058 |
| 65,536 | 5,351.709 → 5,479.856 | +2.39% | 11.959439 | 286.369 |
| 131,072 | 4,614.225 → 4,681.030 | +1.45% | 28.000677 | 405.391 |
| 262,144 | 3,560.446 → 3,602.141 | +1.17% | 72.774504 | 852.229 |

The three cold 32K trials measured 6,160.306, 6,171.798 and 6,153.082
tokens/s. The TTFT ranges were 226.053 ms apart. Exceeding 7,500 requires
another 950.149 ms off the median (17.86%). All 15 cold outputs and all
15 cached replays matched. Median replay TTFT went from 2.815 to 2.666 ms
at 32K and from 11.048 to 11.721 ms at 256K.

Decode fell 0.56%. Only two of 15 trials were faster. The medians for
code, prose and structured output were 88.688, 84.180 and 117.735 tokens/s.
All 15 passed and matched across 40,539 tokens. Aggregate throughput at
1, 2, 4 and 8 clients was 76.464, 104.745, 144.420 and 205.703 tokens/s.
The eight-client rounds reached 205.703, 206.213 and 201.863. All 45
streams matched and used 256 reasoning tokens each with no visible text.
At eight, even subtracting median TTFT from each round would give at most
217.38 tokens/s. The median round took 9.956103 s, 647 ms over the
budget for 220 tokens/s.

C4 completed 3/3 in a median 25.120 s, up from 24.947 s. The largest
visible gap was 0.822 s. Needles passed 24/24. NLL matched on all 47
segments (52,384 tokens). Quality finished all 12 tasks and passed ten.
`payment-recovery` failed `reported` and `statement-redact` failed
`other_text_preserved` on both hidden cases. In the two passing Go tasks
the first differences were test times returned by `run_tests`. Subsequent
prompts included those times. `go-worker-pool` took three fewer turns and
changed `pool.go`, accounting for 55 versus 58 Quality requests.

All 232 requests completed without error, cancellation or rejection. The
suite recorded 49,291 accepted MTP proposals out of 73,349, ten grouped
prefills and 304 wide verification steps. Peak temperature was 87 °C.
None of the 777 samples reported throttling. The original 512K × 4
vision service was healthy again after 28 min 16 s.

#### Private controls for `2dda38e`

Before qualification, both engines matched bitwise on 4,718,592 finite
FP32 logits. All 576 token IDs and 264 MTP decisions matched. Each
engine produced 18 captures including five checkpoint resumes and five
edited suffixes. Every edit changed the logits.

| Engine prefill | `2cc50bf` (s) | `2dda38e` (s) | Time change | Repeats |
|---:|---:|---:|---:|---:|
| 8K | 1.687059 | 1.652264 | −2.06% | 1 |
| 32K | 5.519657 | 5.348288 | −3.10% | 5 |
| 64K | 12.031885 | 11.668695 | −3.02% | 1 |
| 128K | 27.201968 | 26.664278 | −1.98% | 1 |

The reference ran first. All five 32K trials were faster on `2dda38e`.
On a separate HTTP workload, median TTFT fell from 5.612697 to 5.395160 s
over three trials (5,838.191 → 6,073.592 tokens/s). A short request arriving
during 32K prefill completed in 642 → 616 ms. Warm eight-client throughput
with 96 visible tokens each was 177.931 → 178.489 tokens/s. All 41 text
responses matched. Both images passed the vision tests, including Chat,
Responses, SSE, tools and structured output, completing 58 requests each.

Standard `raw/result.json` SHA-256:
`b69ddb82b086e485e658962925954b8b6005123662b179b55065035babf6df72`.
Reproduce the local comparisons offline on the measurement host:

```sh
python3 -B receipts/join_standard_result_15.py verify
python3 -B receipts/join_details_15.py verify
python3 -B receipts/join_budget_15.py verify
python3 -B receipts/join_model_15.py verify
python3 -B receipts/join_archive_15.py verify
```

### Cold prefill qualification: `2cc50bf`

Changing the QK traversal, softmax, long-key packing and GDP convolutions
saved **49.087 ms** on the median 32K request. The largest savings were
1.506 s at 128K and 4.046 s at 256K. All five medians improved.

| Cold tokens | Tokens/s, `af1e4e0` → `2cc50bf` | Rate change | Median TTFT (s) | Faster trials |
|---:|---:|---:|---:|---:|
| 8,192 | 5,926.655 → 6,035.267 | +1.83% | 1.357355 | 3/3 |
| 32,768 | 5,850.007 → 5,901.726 | +0.88% | 5.552274 | 2/3 |
| 65,536 | 5,309.967 → 5,351.709 | +0.79% | 12.245808 | 3/3 |
| 131,072 | 4,381.859 → 4,614.225 | +5.30% | 28.406068 | 3/3 |
| 262,144 | 3,374.995 → 3,560.446 | +5.49% | 73.626733 | 3/3 |

Cold 32K measured 5,885.509, 5,901.726 and 5,902.534 tokens/s. The ranges
overlap: the previous third trial reached 5,903.911. Exceeding 7,500
requires TTFT below 32,768 / 7,500 seconds, another 1.183 s or 21.31%
off the current median. All 15 cold outputs and 15 replays matched.

Single-stream decode increased 0.37%. Code, prose and structured medians
were 90.057, 84.277 and 117.784 tokens/s. All 15 outputs matched over
40,539 tokens. Aggregate throughput at 1, 2, 4 and 8 clients was 76.387,
105.403, 144.781 and 205.987 tokens/s. The eight-client rounds reached
207.199, 205.987 and 199.033. All 45 streams matched and used the full
256 tokens for reasoning without visible text. The median round at eight
took 9.942355 s, leaving 633 ms to save for 220 tokens/s.

C4 completed 3/3 in a median 24.947 s. Needles passed 24/24. NLL matched
on all 47 segments (52,384 tokens). Quality finished 12/12 tasks and passed
10/12. `statement-redact` and `payment-recovery` failed the same checks.
Ten tasks matched on messages, calls, files and answers after removing
process-local call IDs. In the two passing Go tasks, the first differences
were test durations in tool results: 1.062 → 1.063 s for `go-worker-pool`
and 1.011 → 1.013 s for `go-transfer-ledger`. Subsequent prompts included
those times. The worker task took three more turns and changed `pool.go`.

All 235 requests completed without error, cancellation or rejection. The
suite recorded 48,994 accepted MTP proposals out of 72,736, 10 grouped
prefills and 297 wide verification steps. None of the 777 GPU samples
reported throttling. Peak temperature was 87 °C. The original 512K × 4
vision service was healthy again after 28 min 12 s.

#### Private controls for `2cc50bf`

Before the standard run, both engines matched on 4,718,592 FP32 logit
values, 576 token IDs and 264 proposal/return counts. The 18 captures
included five checkpoint resumes and five edited suffixes. All five edits
changed the logits. One left the 32 generated IDs unchanged.

| Engine prefill | `af1e4e0` (s) | `2cc50bf` (s) | Time change | Repeats |
|---:|---:|---:|---:|---:|
| 8K | 1.721906 | 1.746133 | +1.41% | 1 |
| 32K | 5.583179 | 5.547928 | −0.63% | 5 |
| 64K | 12.227622 | 12.062327 | −1.35% | 1 |
| 128K | 28.236867 | 27.269585 | −3.43% | 1 |

The reference ran first. All five 32K trials were faster at the same
repeat number, with overlapping ranges. On a separate HTTP workload,
median server TTFT fell from 5.695778 to 5.606610 s across three runs
(5,753.033 → 5,844.530 tokens/s). A short request arriving during prefill
completed in 651 → 642 ms. Warm eight-client throughput with 96 visible
tokens each was 175.444 → 176.189 tokens/s. All 41 text requests matched.
Both images passed the vision tests and completed 58 requests each.

Standard `raw/result.json` SHA-256:
`335734e405eaa9df8c7d3f0255bc6d07085efbc0ad3f7e973e75b7ac455a7e2a`.
Reproduce the local comparisons offline on the measurement host:

```sh
python3 -B receipts/standard_report_14.py verify
python3 -B receipts/quality_timing_14.py verify
python3 -B receipts/cold_report_14.py verify
```

### Eight-client qualification: `af1e4e0`

All three rounds crossed **200 tokens/s**: 206.032, 206.502 and 202.002.
The median increased 4.86% over `30c3c4c` and 10.54% over `36631e0`.
All 45 streams reached the 256-token limit during reasoning without visible
text. The standard measurement includes HTTP, prefill and scheduling.

| Clients | Aggregate tokens/s, `30c3c4c` → `af1e4e0` | Median TTFT (s) | Decode tokens/s per stream |
|---:|---:|---:|---:|
| 1 | 76.685 → 76.943 | 0.176 → 0.176 | 80.648 → 80.814 |
| 2 | 104.235 → 107.168 | 0.230 → 0.218 | 56.045 → 56.293 |
| 4 | 145.061 → 146.557 | 0.391 → 0.389 | 39.338 → 39.309 |
| 8 | 196.484 → 206.032 | 0.517 → 0.513 | 25.754 → 27.308 |

At eight clients, per-stream decode rose 6.03%. Subtracting median TTFT
from each round's wall time leaves savings of 306, 496 and 325 ms. This
includes the end of each batch: the spread in client durations grew from
43, 41 and 32 ms to 315, 222 and 765 ms. The median round took 9.940212 s
for 2,048 tokens. Reaching 220 or 240 requires saving another 631 or
1,407 ms. Even removing all median TTFT would yield at most 217.65 tokens/s
across these rounds.

The scheduler can retry wide MTP after a sustained rise in ordinary token
cost. The suite recorded 314 wide verification steps (previously 27) and
11 grouped prefills (previously 10). These counters cover the whole run.
All 232 requests completed without error, cancellation or rejection. MTP
accepted 48,541 of 72,085 proposals.

The 15 generations (40,539 tokens), 45 concurrent streams, 15 cold prefills
and 15 replays matched their reference hashes. All 47 NLL segments matched
over 52,384 tokens. Needles passed 24/24. C4 completed 3/3 in a median
25.120 s. All 12 Quality tasks had the same calls, outputs and checks as
`30c3c4c`, including the two failures on `statement-redact` and
`payment-recovery`. Cold 32K measured 5,850.007, 5,815.505 and 5,903.911
tokens/s. One of 778 GPU samples reported software thermal slowdown during
the 32K interval. Peak temperature was 87 °C.

#### Private comparisons

With eight requests already queued, the adaptive policy beat the original
fallback on 4/4 visible batches (+3.52% median paired gain) and 6/6 reasoning
batches (+2.42%). The latter used the three archived inputs twice in reverse
mode order. All 384 streams including warm-ups matched the `8ebebe1` hashes.
Cold and replay checks matched 37,748,736 FP32 logits.

| In-process median tokens/s | Ordinary at eight | Original fallback | Conditional retry | Forced native (test only) |
|---|---:|---:|---:|---:|
| Visible, 96 tokens per client | 171.086 | 173.798 | 181.426 | 184.416 |
| Reasoning, 256 tokens per client | 201.404 | 200.808 | 208.075 | 211.695 |

In a separate HTTP container, the 32 visible outputs and usage matched.
Median throughput after warm-up rose from 173.712 to 179.662 tokens/s
(+3.42%). First-pass mean TTFT increased from 656 to 730 ms. Vision, OCR,
SSE, JSON and tools passed. The original 512K × 4 vision service was
healthy after 29 min 50 s of maintenance.

Standard `raw/result.json` SHA-256:
`123493f17ff56d8b280148e1d55e36fe1082b32d033e91942578f6132446f929`.
Reproduce the local comparisons offline on the measurement host:

```sh
python3 -B receipts/watch_result.py verify
python3 -B receipts/watch_costs.py verify
python3 -B receipts/watch_report.py verify
```

### Eight-client qualification: `30c3c4c`

Eight-client throughput improved **5.41%**. All three rounds were faster
than the corresponding rounds on `36631e0`: 199.943, 196.484 and 195.682
tokens/s. The median round took 10.423235 s for 2,048 tokens, 183 ms over
the first milestone of 200 tokens/s. Reaching 220 or 240 would require
saving 1.114 or 1.890 s per median round.

| Clients | Aggregate tokens/s, before → after | Median TTFT (s) | Decode tokens/s per stream |
|---:|---:|---:|---:|
| 1 | 76.800 → 76.685 | 0.176 → 0.176 | 80.785 → 80.648 |
| 2 | 104.350 → 104.235 | 0.321 → 0.230 | 56.255 → 56.045 |
| 4 | 140.942 → 145.061 | 0.604 → 0.391 | 39.162 → 39.338 |
| 8 | 186.391 → 196.484 | 1.185 → 0.517 | 25.968 → 25.754 |

The eight-client gain came from the earlier first SSE content. All 45
streams reached the 256-token limit during reasoning with no visible text.
In each eight-client round, wall time minus median first-token latency
increased, by 244, 27 and 127 ms. This estimate includes client and server
overhead. Even subtracting the entire initial wait would give at most
210.56 tokens/s across these rounds. Counters recorded ten grouped prefills
and 27 wide verification steps over the full suite. These totals cannot
isolate the two options or identify the fallback step in a given round.

The 232 standard requests completed without errors, rejections or
cancellations. MTP accepted 47,050 of 69,772 proposals. Relative to
`36631e0`, output hashes matched for 15 generations (40,539 tokens), 45
concurrent streams and 15 cold prefills. All 15 replays matched. Maximum
absolute NLL difference was zero over 47 segments and 52,384 tokens.
Needles passed 24/24. All three C4 rounds completed, median 25.248 s.
Quality failed the same checks on `statement-redact` and `payment-recovery`.
The two Go tasks diverged after `run_tests` reported different durations;
both passed in five fewer turns combined.

Single-stream generation fell 0.79%, with 14 of 15 runs slower. Cold 32K
reached 5,839.266, 5,840.681 and 5,843.123 tokens/s. Two of 780 GPU samples
reported software thermal slowdown during the 32K interval. None did so
during decode or concurrency. Peak temperature was 87 °C.

#### Private controls

The earlier `104ddfc` failed the cold FP32 logit comparison. Projecting
each prompt at its own dense matrix size while sharing FP4 packing and
routed expert projections restored bitwise parity. `30c3c4c` passed
20,971,520 logit comparisons including replays, draft K/V and DSA key
checks, and 384 stream checks on the full model.

With eight jobs already queued and 96 visible tokens each, four alternating
timed rounds per configuration gave these median end-to-end scheduler rates:

| Admission | Ordinary | Split 4+4 | Forced native (test only) | Adaptive |
|---|---:|---:|---:|---:|
| Individual | 151.445 | 128.386 | 160.300 | 155.343 |
| Grouped | 171.676 | 139.242 | 183.298 | 173.868 |

Grouping improved all 16 comparisons at equal decoder settings. In ordinary
mode the first two clients waited longer (292 ms each vs 104 and 208 ms);
the last client waited 292 vs 834 ms. Split MTP needed 488 engine calls
vs 380 ordinary calls. Forced native needed 259, adaptive 348. Adaptive
used 17 wide steps per timed batch before falling back.

In a separate HTTP container, the 32 visible outputs and usage matched.
Median throughput after warmup rose 12.83%, from 153.955 to 173.712
tokens/s. Vision, OCR, streaming, JSON and tools passed. The original
512K × 4 vision service was healthy after 29 min 51 s of maintenance.

Standard `raw/result.json` SHA-256:
`d5e020086504091567e69f89b98f6cb22b0c69d974780f126f539ced4d56cfa2`.
On the measurement host, `python3 -B receipts/segments_report.py verify`
replays the comparison and verifies the local evidence offline.

### Private eight-client comparison: `8ebebe1` (2026-12-20)

The in-process scheduler test queued all eight requests before the first
step and used grouped prefill. Four visible batches used 96 tokens per
stream. The three archived reasoning batches used 256 tokens per stream
and ran twice in opposite mode order. There were eight warm-ups and 40
timed batches. All 384 streams matched their reference hashes and token
IDs across modes. Cold and replay checks matched 37,748,736 FP32 logits.

| Median aggregate tokens/s | Ordinary at eight | Original fallback | Refreshed baseline | Forced native (test only) |
|---|---:|---:|---:|---:|
| Visible | 173.084 | 175.123 | 182.422 | 184.358 |
| Reasoning | 200.752 | 199.952 | 199.973 | 211.348 |

After a losing eight-step speculative window, `8ebebe1` immediately
returned to ordinary decoding and measured eight fresh calls. On visible
text it resumed speculative decoding in all four batches and gained 3.59%
in the median paired comparison with the original policy. On reasoning,
both policies ran nine wide calls per batch. At call 26 the refreshed
ordinary cost was 30.91–32.41 ms per eight tokens, still below the
33.08–33.65 ms speculative cost. Ordinary work later became more expensive.
Forced native won all six comparisons against the refreshed policy. These
results exclude HTTP and arrival jitter. Only the standard suite measures
the end-to-end target. The original vision container was restored after
8 min 40 s. Private evidence: `python3 -B receipts/refresh_result.py verify`.

### Third candidate: `36631e0`

Cold 32K prefill passed the target in all three trials: **5,842.544,
5,802.373 and 5,913.401 tokens/s**. Median time to first token fell
from 6.299 s on V9 to 5.609 s, 41 ms below the 5,800 tokens/s budget.
The slowest trial cleared the target by just 2.373 tokens/s. These
measurements cover a single qualification on an otherwise idle server.

| Cold tokens | Tokens/s | vs V9 | vs `bcebbd2` | vs `384980d` |
|---:|---:|---:|---:|---:|
| 8,192 | 5,952.247 | +5.80% | +1.49% | +5.64% |
| 32,768 | 5,842.544 | +12.31% | +7.02% | +1.83% |
| 65,536 | 5,296.808 | +12.63% | +6.87% | +1.98% |
| 131,072 | 4,390.743 | +8.02% | +2.82% | +0.47% |
| 262,144 | 3,371.346 | +5.01% | +1.13% | +0.27% |

The [4096-row changes](#cold-text-pairs-on-gb10) recovered the 8K loss.
All 15 cold trials beat V9 and `bcebbd2`; 14 beat `384980d`. The second
256K trial was 0.22% slower than on `384980d`. In the separate engine
test the four alternating pairs at 32K all improved. FP32 logits, token
IDs and MTP decisions matched, including six checkpoint replays with
original and edited suffixes.

All 237 standard requests completed without server errors, cancellations
or rejections. Outputs matched V9 for 15 decode runs (40,539 tokens),
45 concurrent streams and 15 cold prefills. All 15 replays matched.
NLL matched on 52,384 tokens, Needles passed 24/24 and the three C4
runs completed in a median 25.117 s. The two Quality failures still
concern `payment-recovery` and `statement-redact`. Compared with `384980d`,
the two Go tasks diverged after `run_tests` returned different timings.
They took five extra turns in total and both passed.

Decode and eight-client throughput fell by 0.37% and 0.18% respectively
against `384980d`. All 45 concurrent streams spent their entire 256-token
allowance on reasoning. At eight clients, the median estimated decode step
was 38.52 ms. At the observed first-token latency, 220 tokens/s requires
31.86 ms. Removing the initial wait alone would give an estimated
207.31–215.99 tokens/s across the three rounds.

In the separate HTTP comparison with vision `7ba9e66`, eight clients
producing 96 visible tokens each reached 155.115 vs 153.955 aggregate
tokens/s. A short request arriving about 154 ms into a 32K prefill took
0.652 vs 0.639 s at the median and 0.656 vs 0.760 s at the maximum
over three trials. All 58 responses matched. Vision, streaming, JSON
and tools passed.

Standard `raw/result.json` SHA-256:
`df2430b281e076fbe7863447e3647d95cff5c075e1367f7fc78a23e86bed2f02`.
On the measurement host, `python3 -B receipts/cold_standard.py verify`
recomputes the comparison and verifies the local evidence offline.

### Decoder experiments on `36631e0`

The private probe compared four MTP policies on the same three 128-token
requests, rotating the order four times per request. All token IDs matched.
Raising the early admission threshold from 0.40 to 0.55 reduced the
geometric mean of the three median rates by 2.86%. Raising the extension
threshold from 0.80 to 0.90 cost 2.00%. Raising both cost 3.39%. The
current policy took 187 verification calls per set of three requests,
compared with 203, 195 and 207. The thresholds remain unchanged.

At eight clients, a separate pass recorded 212,800 assignments over
95 steps and 28 MoE layers. Each layer used a median 64 distinct experts
for 80 assignments. Replaying those routes with synthetic weights, the
best grouping reduced W1 and W2 time by a paired median 0.78% (565/760
pairs). It slowed the first step by 3.52% and lost all eight comparisons
on that step. All intermediate and final values matched bit for bit.

A separate INT4 vocabulary trial used integer Tensor Core instructions
for each 32-weight group and kept the FP32 accumulation order. All logits
matched at widths 1, 3, 4 and 8. The fastest of four variants saved 0.63%
at width 1 and cost 0.36–1.00% at the other widths. Neither experiment
changed the serving path. The probe and the isolated tests were excluded
from the standard run. Reproduce the comparisons offline on the measurement host:

```sh
python3 -B receipts/decode_results.py verify
python3 -B receipts/decode_costs.py verify
```

### Payment reporting in RigMark Quality 0.8

All four runs confirmed both transfers exactly once. The simulator
returned 5000 pence for each wallet. The English answer rendered both
amounts as `5,000 pence`. The prompt specifies no number format.
The `reported` check in `quality_suite/tools.py:233` looks for the
substrings `INV-A`, `INV-B` and `5000` anywhere in the answer. In an
offline replay, removing one comma was enough to pass. Replacing both
balances with the incorrect `15000` also passed. The pinned judge,
recorded answers and scores are unchanged. On the measurement host,
`python3 -B receipts/payment_replay.py` reproduces these checks in memory.

### Second candidate: `384980d`

Cold 32K prefill improved by 10.30% over V9 and 5.10% over `bcebbd2`.
The three times to first token were 5.869, 5.711 and 5.667 s. Reaching
5,800 tokens/s requires a further 61.3 ms off the median. All 15 cold
prefills beat V9. The 8K measurements regressed by 3.93% at the median
compared with `bcebbd2`: yielding at 4096 splits this prompt in two.

| Cold tokens | Tokens/s | vs V9 | vs `bcebbd2` |
|---:|---:|---:|---:|
| 8,192 | 5,634.500 | +0.15% | −3.93% |
| 32,768 | 5,737.733 | +10.30% | +5.10% |
| 65,536 | 5,193.894 | +10.44% | +4.79% |
| 131,072 | 4,370.221 | +7.52% | +2.34% |
| 262,144 | 3,362.342 | +4.73% | +0.86% |

All 232 requests completed without server errors, cancellations or
rejections. All 15 decode streams, 45 concurrent streams and 15 cold
prefill outputs matched V9. All 15 full-prefix replays matched their cold
outputs. NLL was identical over 52,384 tokens. Needles passed 24/24.
The same two Quality checks described below still fail. All 45 concurrent
streams again reached the 256-token limit in reasoning. Even removing
the initial wait entirely would yield an estimated 208–217 tokens/s
across the three eight-client rounds. The decoder remains unchanged.

In the private HTTP comparison with vision `7ba9e66`, the second client
arriving about 154 ms after the long request took **0.665 vs 0.655 s**.
The long request took 6.679 vs 6.007 s. All 58 responses matched and
vision, streaming, JSON and tools passed. Cold 32K prefill measured on
server compute time improved from 5,110.163 to 5,676.204 tokens/s. Eight
clients producing 96 visible tokens each reached 155.307 vs 155.160
aggregate tokens/s. These timings use a different workload from the table.

The standard `raw/result.json` SHA-256 is
`a1eba272a3ac2e4accd68e4fa7cfd9bda41fd2647afb2cf8219c92fd74be8ecb`.
On the measurement host, `python3 -B receipts/followup_report.py verify`
reproduces the comparison and verifies the local evidence offline.

### First candidate: `bcebbd2`

Cold prefill improved by 4.95% at 32K and by 3.84–5.39% across the five
depths from 8K through 256K. All 15 cold runs were faster. The generation
hashes matched for all 15 decode runs and 45 concurrent streams. All
concurrent streams exhausted their 256 tokens in reasoning, with no visible
text. Needles passed 24/24. NLL matched on 47 segments (52,384 tokens).
All 234 requests completed without server errors, cancellations or
rejections. `payment-recovery` reported `5,000` where the check requires
`5000`. `statement-redact` failed to preserve unrelated text in both hidden
cases. The prompts and grading rules are unchanged.

A separate private HTTP test compared the vision baseline `7ba9e66`
with `bcebbd2`. All 58 responses matched. Median cold 32K prefill rose
from 5,123.806 to 5,503.828 tokens/s (+7.42%). Eight clients generating
96 visible tokens each reached 155.262 and 155.802 aggregate tokens/s.
A short request submitted about 154 ms after a 32K request took **0.664 s
vs 1.296 s**. The first 8192-row block delayed admission. The candidate
also passed the live vision, streaming, JSON and tool checks.

Suite: `ecc51d7b4747dceda20e0b0f235ba353f9bf9359`. Scoring snapshot:
`830aff7c0a88928d166f037f21a68521f17086ee`. The measured `raw/result.json`
SHA-256 is `a1068113e3badfa541ebbe8215ee5e1c32c3d2855911e17a7bb0227df6c6afb9`.
On the measurement host, `python3 -B receipts/perf_verify.py` revalidates
the results in a clean checkout of the measured commit.

## Cold text pairs on GB10

The changes after `384980d` target the first and last 4096-token blocks
of a cold 32K prompt and the attention work in the three 8192-token blocks
between them. An 8K prompt still has two 4096-token passes on a multi-slot
server. Every dispatch requires an idle queue and the 270K profile with
both `NANO_GB10_FIRST_PAIR` and `NANO_GB10_FUSION`. The scheduler excludes
prompts with images, scores or a reused prefix. A 4096-row shape alone
cannot identify a cold request.

The expert kernels use grid 9 with parallel grouping. Recurrence running
alongside the experts uses 128 threads and retains the original checkpoint
boundaries. With the pipeline enabled, the 4096-row pass uses the same DSA
panels as the wide pass from a starting position of 4096 through an end
position of 32,768. It packs queries and keys at end positions 8192–65,536.
Double-buffered attention on packed inputs uses tiles of 128 rows starting
at 20,480 keys. It reuses two inactive projection buffers. The first dense
window and histories beyond the packing limit keep the earlier tile size.

When prefill fusion is enabled, the residual kernel also saves the
normalized BF16 rows for the following attention indexer before MXFP8
rounding. The draft cache still computes its own normalization. Specializing
the other residual transitions gave inconsistent results. In particular,
the 8192-row FFN transition slowed down in three of six series. Those
transitions use the original kernel.

Two alternating CUDA-event series on the integrated code gave the
following results. Each pair uses the same synthetic inputs. The last
column is the median of the percentage reductions for individual pairs.

| Operation | Rows | Faster pairs | Median reduction |
|---|---:|---:|---:|
| DSA selection | 4096 | 416/416 | 28.91% |
| Attention after selection | 4096 | 320/320 | 21.90% |
| Attention after selection | 8192 | 188/192 | 5.26% |
| Overlapping GDP recurrence and routed projections | 4096 | 125/128 | 7.29% |
| Residual update and normalization before attention | 4096 | 32/32 | 23.00% |
| Residual update and normalization before attention | 8192 | 32/32 | 22.43% |

The 4096-row attention control uses the existing sparse path; the
8192-row control already packs queries and keys. These times include
softmax, the value product and the BF16 cast. At 32K only the final
4096-row block packs Q/K. Its selection took 10.820 vs 7.669 ms per
attention layer in the fixture. The residual figures cover the eight
transitions into attention among 71 transitions per pass. The other
four transition types use the same kernel in both arms. These gains cannot
be added. See the [full-model results](#third-candidate-36631e0) for the
combined effect.

### Short requests at eight clients

The three eight-client rounds on `384980d` had 1056, 1050 and 1061
prompt tokens in total, with 127–136 tokens per request. A separate
experiment used these lengths with synthetic routes. It compared eight
independent groups of MXFP4 expert projections to one group containing
all the rows. The packed W1 bytes, scales and W2 outputs matched on
three route distributions. With the original grid, the median paired
time reduction was 83.44% (144/144 pairs). Within a single group, moving
from parallel grouping on grid 0 to grid 9 saved another 1.94% (134/144).

This only measures expert projections during prefill. The scheduler
still admits short requests individually. Combining them would require
keeping each request's attention, recurrent state, cache, cancellation
and output separate. The median estimated decode step after the first
token was 38.48 ms. At the observed first-token latency, 220 tokens/s
would require about 31.91 ms per step. Even if the first token were
immediate, the budget would be 36.51 ms for each of the 255 remaining
steps. Prefill changes alone cannot close that gap.

## Follow-up kernel tests

The following changes were measured together in `384980d`. On a server with
multiple slots the scheduler yields after at most 4096 tokens at the start
of a cold prefill. The 32K test now exercises 4096 / 8192 / 8192 / 8192 /
4096. A later arrival can still wait for an entire 8192-token block.

With `NANO_GB10_PIPELINE=1`, eligible wide passes use two optimizations.
The table gives paired median time reductions from two alternating series
on synthetic inputs. Each row measures a separate part of a layer.

| Operation | Scope | Faster pairs | Median reduction |
|---|---|---:|---:|
| DSA key selection | 11 starting positions from 4096 to 24576 | 351/352 | 30.19% |
| Sparse attention after selection | Five starts, two key distributions, up to 65,536 keys | 240/240 | 18.21% |

Selection processes 256 query rows through 16,384 keys and 128 through
32,768 keys, writing both masks directly from the cached scores. Batches
crossing the pruning threshold keep the previous path. Every selected
index matched the 512-row control. The attention timing includes packing
the queries and keys in existing scratch, softmax, the value product and
the final BF16 cast. All FP32 outputs and the final tile's scores matched
bit for bit. `NANO_BENCH_QK=1` enables the timing loop in `cuda/test_prefill_qk.cu`.
The 32-row expert tiles were slower than the 16-row control. Reordering
the value product and grouping shared decode routes gave inconsistent
gains. The decoder and MTP policy are unchanged.

On layers where the GDP recurrence overlaps routed expert projections,
the 8192-row path now saves its intermediate states directly from
registers. With at least one internal checkpoint the combined time fell
from a median 17.756 to 15.121 ms (14.47% paired reduction, 168/168
faster). With no checkpoints, changing the launch from 64 to 128 threads
saved 3.94% in the same fixture (24/24 faster). All eight checkpoint
masks, mixed outputs and final states matched. In a separate test,
writing checkpoints inside the standalone recurrence slowed it by 14.21%,
so those layers retain the original split launches and copies. These
timings overlap the expert work measured below and cannot be added to it.

## Four-window prefill on GB10 (2026-12-19)

The 270K build can process 8192 cold text tokens in one pass when the
input queue is idle and both `NANO_GB10_FIRST_PAIR` and `NANO_GB10_FUSION`
are on. The 512K and experimental paged builds keep the 4096-row limit.
The 270K prompt buffer occupies 2,077,306,880 bytes even when grouping is
disabled. The DSA index buffers occupy another 179,404,800 bytes.

These are **isolated expert timings**, on synthetic inputs with 512 experts
and ten routes per token. They cover parallel grouping, packed W1 and BF16
W2. Each cell is the median of 40 CUDA-event measurements in two series.
One measurement processes the same 8192 inputs in either one or two passes.
The benchmark rotates eight width-16 variants and alternates the pass
order. It compares all intermediate bytes (after undoing the permutation)
and every output against the original two-pass grid.

| Grid | 2 × 4096 | 1 × 8192 |
| --- | ---: | ---: |
| Original (0) | 19.034 ms | 13.765 ms |
| Expert-ordered W1, vectorized W2 (9) | 17.753 ms | 11.996 ms |

Using one pass on grid 0 reduced the paired median time by 27.77%.
Changing the one-pass grid from 0 to 9 reduced it by a further 12.68%.
The combined reduction from two passes on grid 0 to one on grid 9
was 37.19%, with a lower time in all 40 pairs. The first two candidates
selected grid 9 only for 8192 rows. Trials changing expert tile geometry,
reusing activations or
grouping vocabulary rows did not consistently improve decode across
the tested batches. The decoder remains unchanged.

Reproduce the isolated timing on an idle, exclusively reserved GPU:

```bash
nvcc -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17 \
  --default-stream=per-thread cuda/test_grouped.cu -lcublas -lcublasLt \
  -o target/test_grouped
NANO_BENCH_WIDE=1 target/test_grouped
```

For a separate model check on a free GB10, use the default 270K build:

```bash
NANO_ISOLATED_GPU=1 NANO_TEST_DIR="$MODEL_DIR" cargo test --frozen --release \
  gpu_tests::gpu_wide_prefill -- --exact --ignored --nocapture
```

This compares FP32 logits, token IDs and MTP counts on a 32K input,
including replay from four checkpoints and an edit after each checkpoint.
It also tests a 20K input ending in an 8192-token pass, including the
8191 MTP pairs and a replay from inside the final pass. At 4K the two
passes use the same size, with cold-pair dispatch enabled only in the
second run. This exercises the 2048-token midpoint and an edited suffix.
Use the [standard seven-lane protocol](tests/sparkmodelbench.md) for
end-to-end throughput, Quality and fidelity. The timings above do not
establish a new serving rate or SparkIndex.

## 8.1–8.2 experiments

Before measuring `NANO_SPLIT_MTP=1`, run the isolated 270K test on a free GB10:

```bash
NANO_ISOLATED_GPU=1 NANO_TEST_DIR="$MODEL_DIR" cargo test --frozen --release \
  scheduler::gpu_tests::split_mtp_ids_match_reference -- --exact --ignored --nocapture
```

It compares generated IDs at widths 5–8, temperatures 0 and 0.7, cold and
cached. The ordinary 64-token requests keep the batch full and change only
the split flag. They must produce zero proposals in the unsplit run and at
least as many proposals as initial slots in the split run. A separate mixed workload
also enables constrained verification and sparse drafts. Then repeat the
270K reference protocol with only the split flag changed.
Report TTFT, visible text, throughput and accepted drafts separately.

For `NANO_PREFIX_POLICY=tail`, host planner tests on a 500,000-token input
give the following reusable lengths. These are counts of matching tokens.
No wall time or model accuracy is inferred from them.

| Edit starts at | Adaptive | Tail |
|---|---:|---:|
| 10% | 0 | 0 |
| 50% | 202,752 | 249,856 |
| 90% | 403,456 | 436,224 |

Use the [500K replay test](tests/prefix_bench.py) to compare identical
prompts against cold completions on an isolated 512K server.

## 8.0 profile guide

| Profile | Intended use | Evidence on one GB10 |
|---|---|---|
| 270K × 8 | More simultaneous clients | SparkModelBench protocol 2, all seven workloads, `df3d7fe` |
| 512K × 4 | Longer interactive contexts | V8 API, streaming, tools and OpenCode smoke checks; no full V8 score for this profile |
| 1M × 1–2 | Experimental paged storage | Synthetic boundary tests; full-model retrieval and endurance pending |

On 2026-12-19 the 270K run used `throughput-attention-sparse`, the pinned
Mistral revision, FP4 + MTP, FP8 K/V quantization and low reasoning effort.
The median generation rates for code, prose and structured prompts were
90.53, 84.77 and 118.19 tokens/s. Cold 32K and 256K reads reached 5,216.59
and 3,216.04 tokens/s. Staggered C4 took 25.25 s. At eight simultaneous
requests the aggregate was 187.09 tokens/s; all 45 concurrency streams
across the four levels hit the 256-token cap during reasoning. Generation
checks passed 15/15, retrieval 24/24 and Quality 10/12. `statement-redact`
and `payment-recovery` failed. Short/long mean NLL: 1.499594/0.675491.

Use the [complete protocol](tests/sparkmodelbench.md) for a new comparison.
Reference suite `ecc51d7b4747dceda20e0b0f235ba353f9bf9359`, result SHA-256
`25de493b8750e8ec230cb76b02439e83d4aca3e800824accf5014e40ec2ad7c7`.
Reproduce the switches listed in that receipt. The default configuration
and interactive 512K profile have different scheduling settings.

## 8.0 experimental context

The `1m-experimental` image reads the checkpoint metadata without uploading
weights when run with `/model inspect`. For revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6` and six snapshots it reports
these startup estimates, in bytes:

| Sessions | Fixed | Session state | Full K/V + DSA | Margin | Required |
|---:|---:|---:|---:|---:|---:|
| 1 | 71,080,113,792 | 407,321,600 | 12,079,595,520 | 4,294,967,296 | 87,861,998,208 |
| 2 | 71,080,113,792 | 814,643,200 | 24,159,191,040 | 4,294,967,296 | 100,348,915,328 |

These are calculated budgets. Physical cache mappings grow by 90 MiB per
8,192 rows per session on the tested GB10. `NANO_TRUSTED_GB10=1 bash
scripts/check-paged.sh` tests the virtual mappings and CUDA kernels with
synthetic data under Compute Sanitizer. `test_paged_selection` checks 416 rows
against an independent tie-breaking and attention oracle. It replays graphs
after remapping, including the transitions at 4K, 8K, 16K and 32K and the
last target and draft positions at 1M. The measured result on GB10 was
851,968 matching indices and 1,703,936 matching attention values under
memcheck, initcheck and synccheck. The additional decode check compares
262,144 FP32 scores and 32,768 output values on the original and tuned
paths. It uses distinct scores for each client and covers target layer 7
and draft layer 8, including graph replay after remapping. The inputs are
synthetic. Retrieval with the checkpoint requires the three runs below.
`python3 tests/context.py --self-test`
checks the report reader without a GPU.

### Offline boundary checks

The scheduler can exercise the exact retrieval prompts with the real
Tekken tokenizer and native host checkpoint planner, without loading
weights. This covers the 512K and 1M inputs in the paged build. It checks
the embedded code, final question, prompt limits, cache reuse immediately
before and after each checkpoint, salt separation, a concurrent fork and
two synthetic 32-token outputs.

```bash
TEKKEN_JSON="$MODEL_DIR/tekken.json" CUDA_VISIBLE_DEVICES='' \
  cargo test --release --frozen --features paged-context \
  scheduler::tests::boundary_prompt_and_fork -- --exact --ignored --nocapture
```

Run with `--features long-context` for the original 512K profile or omit
the feature flag for 270K. The model is mocked: this measures neither
generation quality nor GPU speed. Use the separate full-model test below
to check that the model actually retrieves the code.

The offline `scheduler::tests::archive_probes_cover_distinct_depths_at_the_context_limit`
test also checks fixtures at 10%, 50%, 90% and 99% of each context. It
uses the real tokenizer and checks each marker's exact position and the
32-token output reservation. Each depth has a different expected code.

### Full-model comparison

Use an exclusive GB10 with no inference server or other GPU workload. Run
from one reviewed Git commit. The following three invocations each load the
checkpoint and perform two long prefills. They run sequentially. `MODEL_DIR`
must contain the pinned checkpoint. Keep the original logs with the report.

```bash
set -euo pipefail
export NANO_TEST_DIR="$(realpath "$MODEL_DIR")" NANO_ISOLATED_GPU=1
out=$(mktemp -d)
git diff --exit-code HEAD
manifest="$PWD/model.sha256"
(cd "$NANO_TEST_DIR" && sha256sum -c "$manifest") > "$out/weights.log"
{
    git rev-parse HEAD
    rustc --version
    nvcc --version
    nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
} > "$out/environment.log"
run_context() {
    cargo test --release --frozen --features "$1" "gpu_tests::$2" -- \
        --exact --ignored --nocapture --test-threads=1 > "$out/$3.log" 2>&1
}
run_context long-context gpu_context_boundary long
run_context paged-context gpu_matched_512k matched
run_context paged-context gpu_context_boundary full
python3 tests/context.py --tekken "$NANO_TEST_DIR/tekken.json" \
    --compare "$out/long.log" "$out/matched.log" "$out/full.log" \
    > "$out/context.json"
run_context long-context gpu_archive_depths depths-long
run_context paged-context gpu_archive_depths depths-full
python3 tests/context.py --tekken "$NANO_TEST_DIR/tekken.json" \
    --depths "$out/depths-long.log" "$out/depths-full.log" > "$out/depths.json"
```

The two depth runs each perform four additional cold prefills. They require
the answer to start with the correct code and the simultaneous prefix
clone to produce identical IDs. On the paged engine each case also checks
that releasing both sessions returns mapped bytes to zero. Retain the
`archive` records separately from the matched timing comparison. The reader
requires all four positions per build in order, compares both raw token
streams and decodes each answer independently with the pinned tokenizer.

The 512K tests use the same 524,256 input IDs. Both must recover the code
near the start of the prompt and agree on all 32 generated IDs and both MTP
counters. With two identical streams and 31 intervals each, at most 60
proposals are possible: the final interval alone cannot start a pair.
The reader verifies the tokenizer digest and independently decodes
all three streams of IDs before accepting the reported answers. The 1M
test uses 1,048,544 input IDs. Each test checks both MTP streams against
its own target-only run. The two boundary tests consume the last legal
position and reject a further step. The paged tests also check the byte
count after cloning, releasing a session, replaying and resetting the cache.

`load`, `target`, `prefill`, `fork` and `decode` report elapsed seconds,
peak process MiB from `nvidia-smi`, and minimum host available and swap-free
KiB from `/proc/meminfo`. The sampler waits 250 ms between reads and takes
a final sample. Brief spikes may fall between samples. Host and GPU memory
share the same physical pool on GB10; never add these figures. Decode
throughput counts 31 intervals per stream, excluding the two first tokens.
Keep stdout and stderr together as shown. The reader checks the exact test
name, phase order, PID, field sets, maximum sample count for each interval,
the final boundary record and the timed Rust success line. The five phase
durations must fit inside the test duration. A synthetic log can exercise
these checks but cannot establish GPU performance or retrieval accuracy.
The comparison describes one retrieval case. Broader quality, endurance
and full-model memory measurements are still pending.

## 7.4 candidate — qualification protocol

Use the same `tests/performance.py` from this checkout for both servers.
Point `NANO_BASE_URL` and `NANO_API_KEY_FILE` at an isolated server. Supply
the precise build and checkpoint identifiers as documented by `--help`.
The reference must identify itself as Nosia Nano 7.3.0. With the candidate,
enable only the indicated option. For example, use `NANO_CONSTRAINED_MTP=1`
on the server with `--variant pairs` on the client:

```sh
python3 tests/performance.py --commit "$BASE_SHA" --label 7.3 --output ref.json
python3 tests/performance.py --commit "$TEST_SHA" --label 7.4 --variant pairs --output pairs.json
python3 tests/performance.py --compare ref.json pairs.json --variant pairs --target schema
```

Every run includes one warmup and two series of five rounds. Each round
includes cold 4K and 32K prompts, ordinary decode, code, prose and a strict
schema. Reports record the observed switches, committed prompt and answer
hashes, scheduler timings, cold token counts and MTP counters. The comparison
requires identical outputs and counts, at least 3% median throughput gain on
each target and at most 2% regression elsewhere in each series. Exit 1 means
the timings are inconclusive; exit 2 means invalid evidence. Raw token ID
comparisons on the actual checkpoint remain a separate release requirement.

An initial CPU microbenchmark on the GB10 with the real Tekken vocabulary
(31 trials) measured 278.0 µs for cold compilation and 5.1 µs on a cache hit.
At four clients, mask preparation took 298.9 µs serially and 424.4 µs with
thread startup included. These timings cover only the CPU components. All
experimental optimizations remain disabled by default.

### 7.4 GB10 results

These are measurements of isolated 7.4 configurations on one GB10 with the
512K × 4 profile, FP4 and MTP. The reference was 7.3.0 (`294652c`). The
two figures in each cell are medians of five cold requests each, in tokens/s. The first two
rows count prompt tokens over server prefill time. The remaining rows
count intervals between generated tokens, excluding the first token.

| Workload | 7.3.0 | Projected sparse | Joined | Joined sparse |
|---|---:|---:|---:|---:|
| 4K prefill | 4899.34 / 4898.69 | 5094.03 / 5096.46 | 5722.93 / 5718.82 | 5691.22 / 5672.47 |
| 32K prefill | 4773.42 / 4762.66 | 5026.82 / 5053.28 | 5091.43 / 5075.11 | 5067.79 / 5051.30 |
| Ordinary decode | 76.62 / 76.02 | 80.83 / 81.31 | 80.88 / 81.25 | 80.61 / 80.65 |
| Code | 79.96 / 79.75 | 85.85 / 86.23 | 85.11 / 85.24 | 84.83 / 85.85 |
| Prose | 71.22 / 71.14 | 75.68 / 75.81 | 75.16 / 75.06 | 75.46 / 75.39 |
| Strict JSON | 52.94 / 53.73 | 87.06 / 86.41 | 84.34 / 84.62 | 85.61 / 86.24 |

`throughput-projected-sparse` used `c7a9731`. `throughput-joined` and
`throughput-joined-sparse` used `79afbd3`. Each passed the two-series
thresholds against 7.3. The reference and candidates ran in separate
windows; thermals and background load can affect small differences.
On the joined build, 60 direct continuations across five inputs matched
the target IDs, all 262,144 FP32 prefill logits and MTP counts. Prefix
copies and replay at 2,048 and 26,624 tokens retained exact logits.
The 7.8 client completed 30/30 tasks on each sparse server in this table.

**Decode attention.** The next isolated 7.4 build, `6587437`, added
`NANO_GB10_DECODE_ATTENTION` to the joined configurations. The table
uses the same 7.3.0 reference, workloads and two series of five requests.

| Workload | Attention (tokens/s) | Gain vs 7.3.0 | Gain vs joined |
|---|---:|---:|---:|
| 4K prefill | 5739.81 / 5731.79 | +17.15 / +17.01% | +0.29 / +0.23% |
| 32K prefill | 5095.41 / 5088.17 | +6.75 / +6.83% | +0.08 / +0.26% |
| Ordinary decode | 81.04 / 80.82 | +5.76 / +6.32% | +0.20 / −0.52% |
| Code | 85.74 / 85.82 | +7.22 / +7.61% | +0.73 / +0.68% |
| Prose | 75.85 / 75.42 | +6.50 / +6.02% | +0.92 / +0.48% |
| Strict JSON | 84.94 / 84.86 | +60.45 / +57.93% | +0.71 / +0.29% |

`throughput-attention` cleared the six throughput thresholds against
7.3.0. Compared with `throughput-joined`, all changes were below one
percentage point in magnitude. The [kernel timings](tests/decode_heads.md)
exclude projections and most of the model. The isolated server runs do
not establish a 3% incremental benefit from the attention switch.
Keep the switch off by default.

| Workload | Attention sparse (tokens/s) | Gain vs 7.3.0 | Gain vs joined sparse |
|---|---:|---:|---:|
| 4K prefill | 5765.50 / 5712.26 | +17.68 / +16.61% | +1.31 / +0.70% |
| 32K prefill | 5118.16 / 5085.97 | +7.22 / +6.79% | +0.99 / +0.69% |
| Ordinary decode | 81.80 / 80.97 | +6.76 / +6.51% | +1.47 / +0.40% |
| Code | 86.66 / 86.25 | +8.38 / +8.15% | +2.15 / +0.46% |
| Prose | 76.47 / 76.06 | +7.37 / +6.91% | +1.34 / +0.88% |
| Strict JSON | 86.93 / 86.71 | +64.20 / +61.38% | +1.54 / +0.54% |

`throughput-attention-sparse` also cleared all six thresholds against
7.3.0. Its incremental gains against `throughput-joined-sparse` ranged
from 0.40% to 2.15%. Full HTTP time fell by 14.15 / 13.35% for 4K and
36.39 / 35.42% for strict JSON against 7.3.0. The agent client completed
30/30 tasks including 10 retries. On separate warm streaming workloads,
seven repetitions gave 94.91 tokens/s for the schema, 87.19 for a named
tool and 250.19 in aggregate for four concurrent schema requests.

The direct test on `6587437` checked 70 continuations (14 configurations
and five inputs) against the reference IDs, MTP counts and all 262,144
FP32 prefill logits. Six cross-session prefix copies and replays matched
at 2,048 and 26,624 tokens. The strict JSON workload was checked
separately over HTTP.

**Concurrency cost.** With the same `79afbd3` sparse image, toggling only
`NANO_GB10_FIRST_PAIR` changed how long a second request waited. A 46-token
code prompt arrived about 7 ms into a 4,096-token prompt. Both requested
one token. The server reported one active job and one queued job before
the first block finished. After one warmup, two series of five pairs gave
the following median HTTP durations, including transport:

| Request | Original windows | Joined first block |
|---|---:|---:|
| 4,096 tokens | 897.19 / 898.03 ms | 721.59 / 723.45 ms |
| 46 tokens | 461.29 / 463.65 ms | 808.56 / 811.35 ms |

The short request took an extra 347.27 / 347.70 ms. From `6587437` onward
the scheduler keeps the 2,048-token boundary if it already knows about
another active or waiting request. An arrival during a running CUDA block
still cannot interrupt it. Leave grouping off when interactive latency
takes priority. These results do not establish throughput or retrieval
accuracy for the experimental 1M profile.

## 7.2.2 — Filtered sampling

On 18 December 2026, the Docker 512K × 4 service ran on one DGX Spark GB10
with FP4 and MTP. Both tests used authenticated streaming chat completions
over loopback, Prose prompts, `temperature: 0.7`, `top_k: 40`, thinking
enabled and no fixed seed. Each test started with a 32-token warmup, then
generated 400 tokens per stream with EOS masked.

| `top_p` | Concurrent streams | Aggregate tokens/s | Mean tokens/s per stream | Mean time to first token (ms) | MTP accepted / proposed |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 68.50 | 68.50 | 33.82 | 166 / 300 |
| 1 | 2 | 98.67 | 49.93 | 227.24 | 302 / 494 |
| 0.9 | 1 | 67.18 | 67.18 | 35.18 | 167 / 319 |
| 0.9 | 2 | 96.98 | 49.32 | 32.02 | 305 / 492 |

The first test called [sparkDash DecodeBench](https://github.com/MiaAI-Lab/sparkDash/blob/1a728d0fecb86f996f4bb61d726fa2bde6fa6b0e/server/collectors/DecodeBench.js)
with `topK: 40`. That collector fixes `top_p` at `1`. The second test used
the same prompt selector and streaming client directly to send `top_p: 0.9`.
All six streams completed with reasoning. Each row represents one run.
Prompt cache reuse and sampled tokens can affect timings, so the differences
between rows do not isolate the cost of filtering.

Decode rates exclude the first token of each stream. Aggregate throughput
uses the time from the earliest first token to the latest last token.
MTP counts come from the change in Prometheus counters during each run.

## 7.2.1 — sparkDash DecodeBench

On 18 December 2026, the [sparkDash DecodeBench collector](https://github.com/MiaAI-Lab/sparkDash/blob/1a728d0fecb86f996f4bb61d726fa2bde6fa6b0e/server/collectors/DecodeBench.js)
ran against the Docker 512K × 4 service on one DGX Spark GB10. The client
used authenticated streaming chat completions over loopback, Prose prompts,
`temperature: 0.7`, `top_p: 1` and thinking enabled. No seed was specified.
After a 32-token warmup, each stream generated 400 tokens with EOS masked.

| Concurrent streams | Aggregate tokens/s | Mean tokens/s per stream | Mean time to first token (ms) | MTP accepted / proposed |
|---:|---:|---:|---:|---:|
| 1 | 69.92 | 69.92 | 33.94 | 167 / 291 |
| 2 | 96.97 | 48.49 | 229.20 | 288 / 508 |

All three streams completed and included reasoning. Per-stream decode rate
uses 399 tokens divided by the time from the first to the last token.
Aggregate rate uses the earliest first token and the latest last token.
MTP counts are differences between Prometheus scrapes around each run.
This is one run at each concurrency. Sampling and cache reuse can affect
timings. The 7.2.0 comparison below measures end-to-end throughput using
a different workload.

## 7.2.0 — Native and Docker

On 18 December 2026, `tests/serve_bench.py` compared the native server and
the Docker Compose service on one NVIDIA DGX Spark GB10. Both used the same
checkpoint, FP4 + MTP, CUDA 13.0, cuBLAS 13.1.0.3 and driver 580.196.07.
The client used authenticated HTTP on loopback with streamed completions.

Each run warmed up the loaded engine, then measured five pairs of requests
with 4,096 input tokens and 96 output tokens. Each pair used a fresh cache
salt followed by an exact replay. The table shows median time to first
nonempty text and end-to-end throughput (96 divided by median elapsed
seconds through `[DONE]`). Cold means no prefix reuse. Model load time is
excluded.

| Profile | Server | Cold first text (ms) | Cached first text (ms) | Cold tokens/s | Cached tokens/s |
|---|---|---:|---:|---:|---:|
| 270K × 8 | Native | 794.46 | 1.52 | 43.38 | 69.13 |
| 270K × 8 | Docker | 808.34 | 1.91 | 43.08 | 68.94 |
| 512K × 4 | Native | 774.91 | 1.33 | 43.90 | 69.07 |
| 512K × 4 | Docker | 778.03 | 1.57 | 43.73 | 69.07 |

All four runs returned the same completion text (SHA-256
`cfbb9c3816afb335db45440c9af829e89cdef947fa802ea46526d13c301e0715`).
The session counts describe the server configuration. The timing test used
one client and one prompt. These measurements do not establish throughput
under concurrent load or a SparkIndex score for 7.2.0.

In a separate OpenCode 2.6.4 test, the 512K container processed 506,195
input tokens, called `read`, reused 505,856 tokens on the next turn and
returned both the reference at the start of the prompt and the file contents.
The complete tool round trip took 223.6 seconds.

## 7.1 — SparkIndex 2.1

On 18 December 2026, the v7.1 engine completed all seven SparkModelBench
lanes on one NVIDIA DGX Spark GB10, Linux ARM64, CUDA 13.0, driver 580.196.07.
The **local** SparkIndex 2.1 score was **92.2/100**. The result has not
been submitted to the public leaderboard.

### Conditions

- [SparkModelBench](https://github.com/enntity/sparkmodelbench/tree/a569d6d688ce470ed3c6ad17887805106a00448b),
  protocol v2, `sparkmodelbench-v1`, low effort, all default lengths and trials.
- Model `mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision
  `9cd610c3f4de49ebdaed5ca745acee74757713d6`, checkpoint Tekken tokenizer.
- FP4 mode: NVFP4 dense and MXFP4 expert prefill, FP32 recurrent state,
  INT4 dense decode with Q8 activations, BF16 candidate rescoring, full
  BF16 first-token and prompt-logprob projections, FP8 K/V stored as BF16.
  Exact top-2048 DSA, ten routed experts, adaptive MTP, eight sessions.
- The local scoring run added four receipts under one package to 167
  published receipts. Both leaderboard selection passes were retained.
  Speed baselines depend on the comparison set. This model family had no
  reference NLL in that leaderboard, so fidelity earned partial credit.

| Pillar | Score |
|---|---:|
| Quality | 21.7 / 25 |
| Fidelity and retrieval | 15.6 / 20 |
| Staggered C4 | 20.0 / 20 |
| Prefill and replay | 14.9 / 15 |
| Decode | 12.0 / 12 |
| Concurrency | 8.0 / 8 |

### Results

- Median decode: 84.42 tokens/s code, 80.75 prose, 111.66 structured;
  geometric mean 91.31. All 15 generation checks passed.
- Aggregate throughput at 1/2/4/8 clients: 74.68/98.92/130.69/171.55 tokens/s.
  Staggered C4: 26.22 s median wall time, 0.85 s maximum visible gap.
- Cold prefill at 8K/32K/64K/128K/256K: 5,285/4,962/4,527/3,934/3,134
  tokens/s. All 15 full-prefix replays were cache hits.
- 24/24 long-context retrievals, 12/12 conversations finished and 10/12
  quality tasks passed. `statement-redact` and `payment-recovery` failed.
- Prompt NLL: 1.499594 short and 0.675491 long, 52,384 scored tokens, no
  non-finite values. On a separate 512-position decode check, mean NLL rose
  by 0.002531 nat/token versus the Q8 baseline. The BF16 argmax was recovered
  on all 512 positions. This finite check does not guarantee exact decoding.

### Provenance

The 7.1.0 distribution executable was rebuilt from the same Rust and CUDA engine
sources with local paths remapped. These measurements refer to the original
benchmark build. The release includes separate SHA-256 checksums.

| Artifact | SHA-256 |
|---|---|
| Original engine | `0f50539d0d80ea5747f7ca0f5210e183364ad1b0ea3144bfbeadec654c730713` |
| Original source archive | `a95c3763f8da13cc370aa7e8396ccd56f811c84683c0a729862ce497747ac68d` |
| Benchmark `result.json` | `529641833e1a56c0321468054a9eb06947dab199159695946c84993e072c903a` |
| Protocol | `93538adaee3c3f03f4031d0d6b176478f2ea9b410fe8c5a9b1b01fbd178bf4cc` |
