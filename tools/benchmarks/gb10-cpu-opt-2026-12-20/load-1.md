# Cold HTTP serve load comparison

Checkpoint `9cd610c3f4de49ebdaed5ca745acee74757713d6`; bind `127.0.0.1`; trials `3`; warmup `1`.

| Variant | Binary SHA-256 | Ready median s | Logged load median s | Ready trials s |
|---|---|---:|---:|---|
| base | `f118cdd3d87ffe50...` | 38.844 | 38.740 | 35.894, 43.131, 38.844 |
| opt | `de5a3ef7546e5b65...` | 30.384 | 30.210 | 29.848, 30.384, 31.409 |

Ready-to-health speedup: **1.278x**; logged load speedup: **1.282x**.
Switches equal: `True`.
