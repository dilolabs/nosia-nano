CPU threads detected: `20` | tokenizer threads: `8` | trials: `11`

### 1. Multi-threaded Tekken BPE tokenizer (serial vs parallel)

| Workload | Bytes | Tokens | Serial ms | Parallel ms | Speedup | Serial MB/s | Parallel MB/s | Parallel tok/s | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ascii_code_512k` | 577,200 | 213,200 | 31.67 | **1.87** | **16.97x** | 17.4 | **294.9** | 114,217,325 | True |
| `utf8_code_64k` | 70,200 | 24,960 | 3.71 | **1.77** | **2.09x** | 18.0 | **37.7** | 14,064,119 | True |
| `utf8_code_512k` | 561,600 | 199,680 | 29.57 | **11.30** | **2.62x** | 18.1 | **47.4** | 17,670,612 | True |
| `utf8_prose_256k` | 233,320 | 76,760 | 14.38 | **5.61** | **2.56x** | 15.5 | **39.6** | 13,676,829 | True |
| `minified_json_128k` | 122,000 | 47,000 | 7.82 | **0.67** | **11.72x** | 14.9 | **174.3** | 70,422,008 | True |

### 2. Persistent CPU MaskPool (serial vs scoped threads vs MaskPool)

| Masks | Serial us | Old scoped-threads us | New MaskPool us | vs Serial | vs Scoped | Exact |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 120.8 | 441.1 | **131.7** | **0.92x** | **3.35x** | True |
| 2 | 192.7 | 325.9 | **231.3** | **0.83x** | **1.41x** | True |
| 4 | 264.0 | 331.7 | **147.8** | **1.79x** | **2.24x** | True |
| 8 | 428.6 | 375.9 | **200.0** | **2.14x** | **1.88x** | True |

### 3. Checkpoint plan & pipelined shard reading

- Parallel 4-shard `Plan::load`: **1176.7 ms** (55.83 GiB, **60,585** tensors)
- 8 MiB batching: **60,585** per-tensor reads -> **7,150** coalesced `pread` syscalls across **7,148** batches (67,604 coalesced DMA spans)

| Mode | Sample MiB | Read calls | Elapsed ms | Throughput GiB/s | vs Serial | Exact |
|---|---:|---:|---:|---:|---:|---|
| Serial per-tensor | 512.0 | 216 | 32.83 | 15.23 | 1.00x | True |
| Pipelined batched (1 reader) | 512.0 | 64 | 45.54 | 10.98 | 0.72x | True |
| Pipelined batched (2 readers) | 512.0 | 64 | 20.27 | 24.66 | 1.62x | True |
| Pipelined batched (4 readers) | 512.0 | 64 | **18.66** | **26.80** | **1.76x** | True |
