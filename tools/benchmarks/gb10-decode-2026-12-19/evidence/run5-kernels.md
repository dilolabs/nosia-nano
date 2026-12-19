# mtp3 graph kernels

Shares use summed kernel time, including overlap.

## fast

| Kernel | Launches | ms | Share |
|---|---:|---:|---:|
| `void expert_mv<(bool)0, (bool)1, (bool)0>` | 1763 | 377.01 | 19.9% |
| `void expert_mv<(bool)1, (bool)1, (bool)0>` | 1763 | 344.18 | 18.2% |
| `void mixer_decode::project<(int)4>` | 1760 | 237.51 | 12.5% |
| `mix_nvfp4` | 623 | 118.99 | 6.3% |
| `apply` | 3526 | 114.55 | 6.0% |
| `void low::project<(bool)1, (int)4, (int)3072, (bool)0>` | 55 | 105.28 | 5.6% |
| `shared_project` | 3136 | 104.32 | 5.5% |
| `gemv` | 1225 | 88.18 | 4.7% |
| `void low::project<(bool)0, (int)4, (int)3072, (bool)0>` | 660 | 37.00 | 2.0% |
| `matvec` | 3283 | 34.51 | 1.8% |
| `norm` | 3968 | 32.81 | 1.7% |
| `recurrent` | 1824 | 29.29 | 1.5% |

Four-row verifier W2 only: 1540 launches, 323.36 ms (209.97 µs per launch).

Grouped W2 prefill: 56 launches, 206.27 ms.

## prior-sparse

| Kernel | Launches | ms | Share |
|---|---:|---:|---:|
| `void expert_mv<(bool)0, (bool)1, (bool)0>` | 1763 | 375.40 | 20.6% |
| `sparse_w2::project` | 1596 | 257.41 | 14.1% |
| `void mixer_decode::project<(int)4>` | 1760 | 237.94 | 13.1% |
| `mix_nvfp4` | 623 | 119.27 | 6.5% |
| `apply` | 3526 | 113.56 | 6.2% |
| `void low::project<(bool)1, (int)4, (int)3072, (bool)0>` | 55 | 106.58 | 5.9% |
| `shared_project` | 3136 | 105.03 | 5.8% |
| `gemv` | 1225 | 87.85 | 4.8% |
| `void low::project<(bool)0, (int)4, (int)3072, (bool)0>` | 660 | 36.70 | 2.0% |
| `matvec` | 3283 | 34.08 | 1.9% |
| `norm` | 3968 | 32.59 | 1.8% |
| `recurrent` | 1824 | 29.62 | 1.6% |

Four-row verifier W2 only: 1540 launches, 252.24 ms (163.80 µs per launch).

Grouped W2 prefill: 56 launches, 216.01 ms.

## sparse-w2

| Kernel | Launches | ms | Share |
|---|---:|---:|---:|
| `void expert_mv<(bool)0, (bool)1, (bool)0>` | 1763 | 375.78 | 21.1% |
| `void mixer_decode::project<(int)4>` | 1760 | 238.73 | 13.4% |
| `sparse_w2::project` | 1596 | 220.55 | 12.4% |
| `mix_nvfp4` | 623 | 118.84 | 6.7% |
| `apply` | 3526 | 113.52 | 6.4% |
| `shared_project` | 3136 | 105.24 | 5.9% |
| `void low::project<(bool)1, (int)4, (int)3072, (bool)0>` | 55 | 104.79 | 5.9% |
| `gemv` | 1225 | 86.55 | 4.9% |
| `void low::project<(bool)0, (int)4, (int)3072, (bool)0>` | 660 | 36.44 | 2.0% |
| `matvec` | 3283 | 33.72 | 1.9% |
| `norm` | 3968 | 32.52 | 1.8% |
| `recurrent` | 1824 | 29.17 | 1.6% |

Four-row verifier W2 only: 1540 launches, 216.07 ms (140.31 µs per launch).

Grouped W2 prefill: 56 launches, 204.35 ms.
