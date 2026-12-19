//! Compile the original consolidated checkpoint into a validated upload plan.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{collections::HashMap, fs::File, io::Read, os::unix::fs::FileExt, path::Path};

const PATTERN: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

#[derive(Deserialize)]
struct Tensor {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

impl Tensor {
    fn check(&self, dtype: &str, dims: &[u64], available: u64) -> Result<u64> {
        ensure!(
            self.dtype == dtype && self.shape == dims,
            "expected {dtype}{dims:?}, got {}{:?}",
            self.dtype,
            self.shape
        );
        let [a, b] = self.data_offsets;
        let size = dims.iter().product::<u64>()
            * match dtype {
                "BF16" => 2,
                "F32" => 4,
                "U8" => 1,
                _ => unreachable!(),
            };
        ensure!(
            b <= available && b.checked_sub(a) == Some(size),
            "invalid byte range {a}..{b}"
        );
        Ok(size)
    }
}

struct Shard {
    file: File,
    header: u64,
    length: u64,
}
struct CopyRange {
    shard: usize,
    src: u64,
    dst: u64,
    size: u64,
}

// Host-side ABI shared with cuda/engine.cu. All addresses are byte offsets
// in one allocation. There is no pointer into the checkpoint after loading.
#[repr(C)]
#[derive(Default)]
pub struct Layer {
    pub kind: u32,
    slot: u32,
    w: [u64; 20],
}

#[derive(Default)]
pub struct Plan {
    pub dir: std::path::PathBuf,
    shards: Vec<Shard>,
    copies: Vec<CopyRange>,
    pub bytes: u64,
    pub model: [u64; 9],
    pub layers: Vec<Layer>,
}

#[derive(Deserialize)]
struct Index {
    weight_map: HashMap<String, String>,
}

struct Builder {
    plan: Plan,
    tensors: HashMap<String, (usize, Tensor)>,
}

impl Plan {
    fn headers(dir: &Path) -> Result<Builder> {
        let p: Value = serde_json::from_reader(File::open(dir.join("params.json"))?)?;
        ensure!(
            p["max_position_embeddings"]
                .as_u64()
                .is_some_and(|n| n >= crate::CONTEXT as u64),
            "checkpoint does not support the configured context length"
        );
        ensure!(
            p["hybrid_layer_pattern"] == PATTERN
                && p["dim"] == 3072
                && p["vocab_size"] == 262144
                && p["n_heads"] == 16
                && p["n_kv_heads"] == 1
                && p["head_dim"] == 256
                && p["nope"] == "nope"
                && p["dsa"]["topk"] == 2048
                && p["gdp"]["num_householder"] == 3
                && p["residual"]["wide_residual"]["num_residuals"] == 3
                && p["moe"]["num_experts_per_tok"] == 10
                && p["moe"]["num_experts"] == 512
                && p["moe"]["routed_scale"] == 3.16
                && p["moe"]["shortcut_moe_pos1"] == true
                && p["norm_eps"] == 1e-5
                && p["squared_relu_tanh_clamp_scale"] == 16.0
                && p["converted"]["PackMxfp4RoutedExperts"] == true,
            "expected Nano 95B-A7B MXFP4 preview"
        );
        let index: Index =
            serde_json::from_reader(File::open(dir.join("consolidated.safetensors.index.json"))?)?;
        let mtp = &p["mtp"];
        for cfg in [&p["dsa"], &mtp["dsa"]] {
            ensure!(
                cfg["head_dim"] == 128
                    && cfg["n_heads"] == 4
                    && cfg["norm_eps"] == 1e-6
                    && cfg["rope_head_dim"] == 0
                    && cfg["fp8_indexer"] == true
                    && cfg["ssmax_scaling"] == false,
                "unsupported DSA indexer"
            );
        }
        ensure!(
            mtp["n_layers"] == 1
                && mtp["depth"] == 3
                && mtp["norm_strategy"] == "megatron"
                && mtp["target_activation_layers"] == "-1"
                && mtp["shortcut_moe"] == true
                && mtp["is_moe"] == true
                && mtp["nope"] == "nope"
                && mtp["dsa"]["topk"] == 2048,
            "expected Nano MTP head"
        );
        let mut b = Builder {
            plan: Plan {
                dir: dir.to_owned(),
                ..Default::default()
            },
            tensors: HashMap::new(),
        };
        for i in 0..4 {
            let name = format!("consolidated-{:05}-of-00004.safetensors", i + 1);
            let mut file = File::open(dir.join(&name)).with_context(|| name.clone())?;
            let mut raw = [0; 8];
            file.read_exact(&mut raw)?;
            let n = u64::from_le_bytes(raw);
            let length = file.metadata()?.len();
            ensure!(
                (2..=100_000_000).contains(&n) && n + 8 < length,
                "bad header: {name}"
            );
            let mut buf = vec![0; n as usize];
            file.read_exact(&mut buf)?;
            let mut header: HashMap<String, Value> = serde_json::from_slice(&buf)?;
            header.remove("__metadata__");
            for (key, value) in header {
                ensure!(
                    index.weight_map.get(&key) == Some(&name),
                    "shard index mismatch: {key}"
                );
                b.tensors.insert(key, (i, serde_json::from_value(value)?));
            }
            b.plan.shards.push(Shard {
                file,
                header: n + 8,
                length: length - n - 8,
            });
        }
        Ok(b)
    }

    // The language model and visual encoder have separate allocations. Reopen
    // the read-only checkpoint only on first use; no vision cost at startup.
    pub fn vision(dir: &Path) -> Result<(Self, [u64; 276])> {
        let p: Value = serde_json::from_reader(File::open(dir.join("params.json"))?)?;
        let cfg = &p["vision_encoder"];
        ensure!(
            cfg["mm_projector_id"] == "patch_merge"
                && cfg["num_hidden_layers"] == 30
                && cfg["hidden_size"] == 2048
                && cfg["intermediate_size"] == 6144
                && cfg["num_attention_heads"] == 16
                && cfg["patch_size"] == 14
                && cfg["spatial_merge_size"] == 2
                && cfg["max_image_size"] == 1540
                && cfg["num_channels"] == 3
                && cfg["image_token_id"] == 10
                && cfg["image_break_token_id"] == 12
                && cfg["image_end_token_id"] == 13
                && cfg["rope_theta"] == 10000.0
                && cfg["add_pre_mm_projector_layer_norm"] == true
                && cfg["adapter_bias"] == false
                && cfg["projector_gelu_tanh_approximate"] == true,
            "unsupported vision encoder"
        );
        let mut b = Self::headers(dir)?;
        let mut offsets = [0; 276];
        offsets[0] = b.add(
            "vision_encoder.patch_conv.weight",
            "BF16",
            &[2048, 3, 14, 14],
        )?;
        offsets[1] = b.add("vision_encoder.ln_pre.weight", "BF16", &[2048])?;
        for i in 0..30 {
            let prefix = format!("vision_encoder.transformer.layers.{i}.");
            let mut add =
                |name: &str, dims: &[u64]| b.add(&format!("{prefix}{name}.weight"), "BF16", dims);
            let layer = &mut offsets[2 + i * 9..][..9];
            layer[0] = add("attention_norm", &[2048])?;
            for (j, key) in ["wq", "wk", "wv", "wo"].iter().enumerate() {
                layer[1 + j] = add(&format!("attention.{key}"), &[2048, 2048])?;
            }
            layer[5] = add("ffn_norm", &[2048])?;
            layer[6] = add("feed_forward.w1", &[6144, 2048])?;
            layer[7] = add("feed_forward.w2", &[2048, 6144])?;
            layer[8] = add("feed_forward.w3", &[6144, 2048])?;
        }
        offsets[272] = b.add("pre_mm_projector_norm.weight", "BF16", &[2048])?;
        offsets[273] = b.add("patch_merger.merging_layer.weight", "BF16", &[2048, 8192])?;
        offsets[274] = b.add("vision_language_adapter.w_in.weight", "BF16", &[3072, 2048])?;
        offsets[275] = b.add(
            "vision_language_adapter.w_out.weight",
            "BF16",
            &[3072, 3072],
        )?;
        b.plan.copies.sort_unstable_by_key(|r| (r.shard, r.src));
        Ok((b.plan, offsets))
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let mut b = Self::headers(dir)?;
        b.plan.model = [
            b.add("tok_embeddings.weight", "BF16", &[262144, 3072])?,
            b.add("wide_residual_readout.read_logit", "BF16", &[3])?,
            b.add("norm.weight", "BF16", &[3072])?,
            b.add("output.weight", "BF16", &[262144, 3072])?,
            b.add("mtp_norm_e.weight", "BF16", &[3072])?,
            b.add("mtp_norm_h.weight", "BF16", &[3072])?,
            b.add("mtp_linear.weight", "BF16", &[3072, 6144])?,
            b.add("mtp_linear.qscale_weight", "F32", &[3072, 192])?,
            b.add("mtp_norm.weight", "BF16", &[3072])?,
        ];
        let mut slots = [0; 256];
        for (i, kind) in PATTERN.bytes().enumerate() {
            // An E shares the preceding mixer's checkpoint namespace.
            let id = if kind == b'E' { i - 1 } else { i };
            let mut layer = Layer {
                kind: kind.into(),
                slot: slots[kind as usize],
                ..Layer::default()
            };
            slots[kind as usize] += 1;
            b.layer(&format!("layers.{id}."), kind, &mut layer.w, true)?;
            b.plan.layers.push(layer);
        }
        // The drafter has a single residual stream, with a pre-attention
        // shortcut to its routed experts. The matrix slots match the target.
        for kind in *b"*E" {
            let mut layer = Layer {
                kind: kind.into(),
                ..Layer::default()
            };
            b.layer("mtp_layers.0.", kind, &mut layer.w, false)?;
            b.plan.layers.push(layer);
        }
        b.plan.copies.sort_unstable_by_key(|r| (r.shard, r.src));
        Ok(b.plan)
    }

    pub fn upload(&self, mut write: impl FnMut(u64, &[u8]) -> Result<()>) -> Result<()> {
        // Sequential disk reads, scatter directly into final GPU slots. No
        // second host-resident copy of ~55 GiB of weights on unified memory.
        let mut buf = vec![0u8; 8 << 20];
        for r in &self.copies {
            let mut done = 0;
            while done < r.size {
                let n = (r.size - done).min(buf.len() as u64) as usize;
                self.shards[r.shard]
                    .file
                    .read_exact_at(&mut buf[..n], r.src + done)?;
                write(r.dst + done, &buf[..n])?;
                done += n as u64;
            }
        }
        Ok(())
    }
}

impl Builder {
    fn add(&mut self, name: &str, dtype: &str, shape: &[u64]) -> Result<u64> {
        let (shard, t) = self
            .tensors
            .remove(name)
            .with_context(|| format!("missing tensor {name}"))?;
        let s = &self.plan.shards[shard];
        let size = t
            .check(dtype, shape, s.length)
            .with_context(|| name.to_owned())?;
        let dst = self.plan.bytes.next_multiple_of(128);
        self.plan.copies.push(CopyRange {
            shard,
            src: s.header + t.data_offsets[0],
            dst,
            size,
        });
        self.plan.bytes = dst + size;
        Ok(dst)
    }

    fn layer(&mut self, prefix: &str, kind: u8, w: &mut [u64; 20], wide: bool) -> Result<()> {
        let mut get = |key: &str, dtype: &str, shape: &[u64]| {
            self.add(&format!("{prefix}{key}"), dtype, shape)
        };
        let conn = if matches!(kind, b'M' | b'*') {
            "attention"
        } else {
            "ffn"
        };
        w[1] = get(&format!("{conn}_norm.weight"), "BF16", &[3072])?;
        if wide {
            w[0] = get(
                &format!("{conn}_connection.reader.read_logit"),
                "BF16",
                &[3],
            )?;
            w[2] = get(
                &format!("{conn}_connection.writer.write_logit"),
                "BF16",
                &[3],
            )?;
            w[3] = get(
                &format!("{conn}_connection.writer.discount.retention_logit"),
                "BF16",
                &[3],
            )?;
        }
        if kind == b'M' {
            let names: [(&str, &[u64]); 13] = [
                ("wq.weight", &[3072, 3072]),
                ("wk.weight", &[9216, 3072]),
                ("wv.weight", &[4608, 3072]),
                ("wo.weight", &[3072, 1536]),
                ("q_conv1d.weight", &[3072, 4]),
                ("k_conv1d.weight", &[9216, 4]),
                ("v_conv1d.weight", &[4608, 4]),
                ("w_beta.weight", &[72, 3072]),
                ("w_decay.weight", &[24, 3072]),
                ("decay.A_log", &[24]),
                ("decay.dt_bias", &[24]),
                ("wo_gate.weight", &[1536, 3072]),
                ("o_norm.weight", &[1536]),
            ];
            for (j, (key, shape)) in names.iter().enumerate() {
                w[4 + j] = get(&format!("attention.{key}"), "BF16", shape)?;
            }
        } else if kind == b'*' {
            for (j, (name, m, n)) in [
                ("wq", 4096, 3072),
                ("wk", 256, 3072),
                ("wv", 256, 3072),
                ("wo", 3072, 4096),
            ]
            .into_iter()
            .enumerate()
            {
                w[4 + j] = get(&format!("attention.{name}.weight"), "BF16", &[m, n])?;
                w[8 + j] = get(
                    &format!("attention.{name}.qscale_weight"),
                    "F32",
                    &[m, n / 32],
                )?;
            }
            w[12] = get("attention.indexer.wk.weight", "BF16", &[128, 3072])?;
            w[13] = get("attention.indexer.k_norm.weight", "BF16", &[128])?;
            w[14] = get("attention.indexer.k_norm.bias", "BF16", &[128])?;
            w[15] = get("attention.indexer.q_input_norm.weight", "BF16", &[3072])?;
            w[16] = get("attention.indexer.q_input_norm.bias", "BF16", &[3072])?;
            w[17] = get("attention.indexer.wq_b.weight", "BF16", &[512, 3072])?;
            w[18] = get("attention.indexer.wq_b.qscale_weight", "F32", &[512, 96])?;
            w[19] = get("attention.indexer.weights_proj.weight", "BF16", &[4, 3072])?;
        } else {
            let (ff, h) = if kind == b'E' {
                ("shared_experts", 4096)
            } else {
                ("ffn.ffn", 12288)
            };
            for (j, (name, m, n)) in [("w1", h, 3072), ("w2", 3072, h)].into_iter().enumerate() {
                w[4 + j] = get(&format!("{ff}.{name}.weight"), "BF16", &[m, n])?;
                w[6 + j] = get(&format!("{ff}.{name}.qscale_weight"), "F32", &[m, n / 32])?;
            }
            if kind == b'E' {
                if wide {
                    w[8] = get("shortcut_moe_reader.read_logit", "BF16", &[3])?;
                }
                w[9] = get("shortcut_moe_pre_norm.weight", "BF16", &[3072])?;
                w[10] = get("gate.weight", "BF16", &[512, 3072])?;
                w[11] = get("router_biases", "F32", &[512])?;
                w[12] = get("routed_expert_down_proj.weight", "BF16", &[768, 3072])?;
                w[13] = get("routed_expert_norm.weight", "BF16", &[768])?;
                w[14] = get("routed_expert_up_proj.weight", "BF16", &[3072, 768])?;
                for (j, (name, m, n)) in [
                    ("w1.weight", 4096, 384),
                    ("w1.weight_scale", 4096, 24),
                    ("w2.weight", 768, 2048),
                    ("w2.weight_scale", 768, 128),
                ]
                .into_iter()
                .enumerate()
                {
                    for e in 0..512 {
                        let ptr = get(&format!("experts.{e}.{name}"), "U8", &[m, n])?;
                        if e == 0 {
                            w[15 + j] = ptr;
                        }
                        ensure!(ptr == w[15 + j] + e * m * n, "expert stride mismatch");
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_invalid_ranges_before_gpu_allocation() {
        let tensor = |offsets| Tensor {
            dtype: "BF16".into(),
            shape: vec![2, 4],
            data_offsets: offsets,
        };
        assert!(tensor([2, 18]).check("BF16", &[2, 4], 18).is_ok());
        assert!(tensor([2, 18]).check("BF16", &[4, 2], 18).is_err());
        assert!(tensor([2, 18]).check("BF16", &[2, 4], 17).is_err());
        assert!(tensor([2, 17]).check("BF16", &[2, 4], 18).is_err());
        assert!(tensor([2, 1]).check("BF16", &[2, 4], 18).is_err());
        assert!(tensor([2, 18]).check("U8", &[2, 4], 18).is_err());
    }

    #[test]
    fn nano_checkpoint() -> anyhow::Result<()> {
        let Some(dir) = std::env::var_os("NANO_TEST_DIR") else {
            return Ok(());
        };
        let plan = Plan::load(std::path::Path::new(&dir))?;
        let (vision, offsets) = Plan::vision(&plan.dir)?;
        assert_eq!(vision.bytes, 3_339_231_232);
        assert_eq!(offsets.len(), 276);
        assert_eq!(vision.copies.len(), 276);
        assert_eq!(offsets[0], 0);
        assert!(offsets.windows(2).all(|p| p[1] > p[0] && p[1] % 128 == 0));
        assert_eq!(offsets[275] + 3072 * 3072 * 2, vision.bytes);
        assert!(plan.copies.iter().all(|r| r.dst + r.size <= plan.bytes));
        assert_eq!(plan.layers.len(), 74);
        assert_eq!(plan.layers[72].kind, b'*' as u32);
        assert_eq!(plan.layers[73].kind, b'E' as u32);
        for layer in plan.layers.iter().filter(|l| l.kind == b'*' as u32) {
            assert!(layer.w[12..].iter().all(|&offset| offset != 0));
            assert_eq!(layer.w.len(), 20);
        }
        let expert_start = plan.layers[73].w[15];
        assert_eq!(
            plan.copies.iter().filter(|r| r.dst >= expert_start).count(),
            2048
        );
        assert_eq!(
            plan.layers[..72]
                .iter()
                .filter(|l| l.kind == b'E' as u32)
                .count(),
            28
        );
        assert!(plan.bytes > 50_000_000_000 && plan.bytes < 63_300_000_000);
        Ok(())
    }
}
