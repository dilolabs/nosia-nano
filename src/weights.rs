//! Compile the original consolidated checkpoint into a validated upload plan.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{HashMap, VecDeque},
    fs::File,
    io::Read,
    os::unix::fs::FileExt,
    path::Path,
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
};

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

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UploadSpan {
    pub dst: u64,
    pub buf_offset: u32,
    pub size: u32,
}
const _: () = assert!(size_of::<UploadSpan>() == 16);

struct ReadSpan {
    src: u64,
    buf_offset: usize,
    size: usize,
}

struct UploadBatch {
    shard: usize,
    reads: Vec<ReadSpan>,
    copies: Vec<UploadSpan>,
}

struct SlotBuf(*mut u8);
// Safety: each slot index in the upload ring is owned exclusively by at most
// one producer thread or by the GPU consumer thread at any instant.
unsafe impl Send for SlotBuf {}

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
        let weight_map = &index.weight_map;
        let parsed: Vec<Result<(Shard, Vec<(String, Tensor)>)>> = thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|i| {
                    scope.spawn(move || -> Result<(Shard, Vec<(String, Tensor)>)> {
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
                        let mut entries = Vec::with_capacity(header.len());
                        for (key, value) in header {
                            ensure!(
                                weight_map.get(&key) == Some(&name),
                                "shard index mismatch: {key}"
                            );
                            entries.push((key, serde_json::from_value(value)?));
                        }
                        Ok((
                            Shard {
                                file,
                                header: n + 8,
                                length: length - n - 8,
                            },
                            entries,
                        ))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("shard header parser panicked"))
                .collect()
        });
        for (i, item) in parsed.into_iter().enumerate() {
            let (shard, entries) = item?;
            for (key, tensor) in entries {
                b.tensors.insert(key, (i, tensor));
            }
            b.plan.shards.push(shard);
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

    pub fn copy_count(&self) -> usize {
        self.copies.len()
    }

    fn build_batches(&self, slot_bytes: usize) -> Vec<UploadBatch> {
        let mut batches = Vec::new();
        let mut cur_shard = usize::MAX;
        let mut cur_used = 0usize;
        let mut reads: Vec<ReadSpan> = Vec::new();
        let mut copies: Vec<UploadSpan> = Vec::new();
        let flush = |batches: &mut Vec<UploadBatch>,
                     shard: usize,
                     reads: &mut Vec<ReadSpan>,
                     copies: &mut Vec<UploadSpan>,
                     used: &mut usize| {
            if !copies.is_empty() {
                batches.push(UploadBatch {
                    shard,
                    reads: std::mem::take(reads),
                    copies: std::mem::take(copies),
                });
                *used = 0;
            }
        };
        for r in &self.copies {
            let mut done = 0u64;
            while done < r.size {
                if cur_shard != r.shard || cur_used == slot_bytes {
                    flush(&mut batches, cur_shard, &mut reads, &mut copies, &mut cur_used);
                    cur_shard = r.shard;
                }
                let avail = slot_bytes - cur_used;
                let n = (r.size - done).min(avail as u64) as usize;
                let src = r.src + done;
                let dst = r.dst + done;
                let buf_offset = cur_used;
                if let Some(last) = reads.last_mut()
                    && last.src + last.size as u64 == src
                    && last.buf_offset + last.size == buf_offset
                {
                    last.size += n;
                } else {
                    reads.push(ReadSpan {
                        src,
                        buf_offset,
                        size: n,
                    });
                }
                if let Some(last) = copies.last_mut()
                    && last.dst + last.size as u64 == dst
                    && last.buf_offset as usize + last.size as usize == buf_offset
                    && (last.size as usize).checked_add(n).is_some_and(|s| s <= u32::MAX as usize)
                {
                    last.size += n as u32;
                } else {
                    copies.push(UploadSpan {
                        dst,
                        buf_offset: buf_offset as u32,
                        size: n as u32,
                    });
                }
                cur_used += n;
                done += n as u64;
            }
        }
        flush(&mut batches, cur_shard, &mut reads, &mut copies, &mut cur_used);
        batches
    }

    pub fn batch_stats(&self, slot_bytes: usize) -> (usize, usize, usize) {
        let batches = self.build_batches(slot_bytes);
        let read_calls: usize = batches.iter().map(|b| b.reads.len()).sum();
        let copy_calls: usize = batches.iter().map(|b| b.copies.len()).sum();
        (batches.len(), read_calls, copy_calls)
    }

    /// Benchmark serial per-tensor reads vs batched multi-reader pipelined reads
    /// over a prefix of the checkpoint, returning `(bytes, read_calls, elapsed_s, hash)`.
    pub fn bench_reads(
        &self,
        max_bytes: u64,
        slot_bytes: usize,
        readers: usize,
        batched: bool,
    ) -> Result<(u64, usize, f64, u64)> {
        let mut sub_copies = Vec::new();
        let mut total = 0u64;
        for r in &self.copies {
            if total >= max_bytes {
                break;
            }
            let take = r.size.min(max_bytes - total);
            sub_copies.push(CopyRange {
                shard: r.shard,
                src: r.src,
                dst: r.dst,
                size: take,
            });
            total += take;
        }
        let hash_chunk = |dst: u64, bytes: &[u8]| -> u64 {
            // Chunk-boundary-independent XOR fingerprint over every 64-byte-aligned dst byte.
            let mut h = 0u64;
            let rem = (dst % 64) as usize;
            let mut off = if rem == 0 { 0 } else { 64 - rem };
            while off < bytes.len() {
                let addr = dst + off as u64;
                let mix = addr
                    .wrapping_mul(0x9e3779b97f4a7c15)
                    ^ (bytes[off] as u64).wrapping_mul(0x517cc1b727220a95);
                h ^= mix.rotate_left((addr & 63) as u32);
                off += 64;
            }
            h
        };
        if !batched {
            let start = std::time::Instant::now();
            let mut buf = vec![0u8; slot_bytes];
            let mut calls = 0usize;
            let mut acc = 0u64;
            for r in &sub_copies {
                let mut done = 0u64;
                while done < r.size {
                    let n = (r.size - done).min(buf.len() as u64) as usize;
                    self.shards[r.shard]
                        .file
                        .read_exact_at(&mut buf[..n], r.src + done)?;
                    acc ^= hash_chunk(r.dst + done, &buf[..n]);
                    calls += 1;
                    done += n as u64;
                }
            }
            return Ok((total, calls, start.elapsed().as_secs_f64(), acc));
        }

        // Build batches only over sub_copies using the same shard files.
        let mut batches = Vec::new();
        let mut cur_shard = usize::MAX;
        let mut cur_used = 0usize;
        let mut reads: Vec<ReadSpan> = Vec::new();
        let mut copies: Vec<UploadSpan> = Vec::new();
        let flush = |batches: &mut Vec<UploadBatch>,
                     shard: usize,
                     reads: &mut Vec<ReadSpan>,
                     copies: &mut Vec<UploadSpan>,
                     used: &mut usize| {
            if !copies.is_empty() {
                batches.push(UploadBatch {
                    shard,
                    reads: std::mem::take(reads),
                    copies: std::mem::take(copies),
                });
                *used = 0;
            }
        };
        for r in &sub_copies {
            let mut done = 0u64;
            while done < r.size {
                if cur_shard != r.shard || cur_used == slot_bytes {
                    flush(&mut batches, cur_shard, &mut reads, &mut copies, &mut cur_used);
                    cur_shard = r.shard;
                }
                let avail = slot_bytes - cur_used;
                let n = (r.size - done).min(avail as u64) as usize;
                let src = r.src + done;
                let dst = r.dst + done;
                let buf_offset = cur_used;
                if let Some(last) = reads.last_mut()
                    && last.src + last.size as u64 == src
                    && last.buf_offset + last.size == buf_offset
                {
                    last.size += n;
                } else {
                    reads.push(ReadSpan {
                        src,
                        buf_offset,
                        size: n,
                    });
                }
                copies.push(UploadSpan {
                    dst,
                    buf_offset: buf_offset as u32,
                    size: n as u32,
                });
                cur_used += n;
                done += n as u64;
            }
        }
        flush(&mut batches, cur_shard, &mut reads, &mut copies, &mut cur_used);

        let read_calls: usize = batches.iter().map(|b| b.reads.len()).sum();
        let slot_count = 8usize.min(batches.len().max(1));
        let mut buffers: Vec<Vec<u8>> = (0..slot_count).map(|_| vec![0u8; slot_bytes]).collect();
        let ptrs: Vec<*mut u8> = buffers.iter_mut().map(|b| b.as_mut_ptr()).collect();
        let workers = readers.max(1).min(batches.len().max(1)).min(slot_count).min(8);

        let start = std::time::Instant::now();
        let (free_tx, free_rx) = mpsc::sync_channel::<(usize, SlotBuf)>(slot_count);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<(usize, usize, Result<()>)>(slot_count);
        for (i, &ptr) in ptrs.iter().enumerate() {
            free_tx.send((i, SlotBuf(ptr))).expect("ring channel closed");
        }
        let mut free_tx = Some(free_tx);
        let free_rx = Mutex::new(free_rx);
        let next_batch = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let mut acc = 0u64;

        thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                let free_rx = &free_rx;
                let ready_tx = ready_tx.clone();
                let next_batch = &next_batch;
                let failed = &failed;
                let batches = &batches;
                handles.push(scope.spawn(move || {
                    loop {
                        if failed.load(Ordering::Acquire) {
                            break;
                        }
                        let batch_idx = next_batch.fetch_add(1, Ordering::AcqRel);
                        if batch_idx >= batches.len() {
                            break;
                        }
                        let Ok((slot_id, slot_buf)) = free_rx.lock().unwrap().recv() else {
                            break;
                        };
                        let batch = &batches[batch_idx];
                        let shard_file = &self.shards[batch.shard].file;
                        let mut status = Ok(());
                        for span in &batch.reads {
                            let slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    slot_buf.0.add(span.buf_offset),
                                    span.size,
                                )
                            };
                            if let Err(err) = shard_file.read_exact_at(slice, span.src) {
                                status = Err(err.into());
                                break;
                            }
                        }
                        if status.is_err() {
                            failed.store(true, Ordering::Release);
                        }
                        let _ = ready_tx.send((slot_id, batch_idx, status));
                    }
                }));
            }
            drop(ready_tx);
            let mut first_err = None;
            while let Ok((slot_id, batch_idx, status)) = ready_rx.recv() {
                if let Err(err) = status {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    free_tx.take();
                    continue;
                }
                let buf = unsafe { std::slice::from_raw_parts(ptrs[slot_id], slot_bytes) };
                for sp in &batches[batch_idx].copies {
                    let s = sp.buf_offset as usize;
                    let n = sp.size as usize;
                    acc ^= hash_chunk(sp.dst, &buf[s..s + n]);
                }
                if let Some(tx) = &free_tx {
                    let _ = tx.send((slot_id, SlotBuf(ptrs[slot_id])));
                }
            }
            free_tx.take();
            for h in handles {
                let _ = h.join();
            }
            match first_err {
                Some(err) => Err(err),
                None => Ok(()),
            }
        })?;
        Ok((total, read_calls, start.elapsed().as_secs_f64(), acc))
    }

    /// Parallel multi-threaded shard reader overlapping disk/page-cache I/O
    /// with asynchronous DMA submission into caller-owned staging slots.
    ///
    /// # Safety
    /// Each pointer in `slots` must be valid for writes of `slot_bytes` bytes
    /// for the entire duration of this call, and `wait(slot)` must guarantee
    /// the consumer has finished reading `slots[slot]` before returning.
    pub unsafe fn upload_pipelined(
        &self,
        slots: &[*mut u8],
        slot_bytes: usize,
        readers: usize,
        mut submit: impl FnMut(usize, &[UploadSpan]) -> Result<()>,
        mut wait: impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        ensure!(!slots.is_empty() && slot_bytes > 0 && slot_bytes <= u32::MAX as usize,
            "invalid upload staging ring");
        let batches = self.build_batches(slot_bytes);
        if batches.is_empty() {
            return Ok(());
        }
        let workers = readers
            .max(1)
            .min(batches.len())
            .min(slots.len())
            .min(8);
        let (free_tx, free_rx) = mpsc::sync_channel::<(usize, SlotBuf)>(slots.len());
        let (ready_tx, ready_rx) = mpsc::sync_channel::<(usize, usize, Result<()>)>(slots.len());
        for (i, &ptr) in slots.iter().enumerate() {
            free_tx.send((i, SlotBuf(ptr))).expect("ring channel closed");
        }
        let mut free_tx = Some(free_tx);
        let free_rx = Mutex::new(free_rx);
        let next_batch = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);

        let result: Result<()> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                let free_rx = &free_rx;
                let ready_tx = ready_tx.clone();
                let next_batch = &next_batch;
                let failed = &failed;
                let batches = &batches;
                handles.push(scope.spawn(move || {
                    loop {
                        if failed.load(Ordering::Acquire) {
                            break;
                        }
                        let batch_idx = next_batch.fetch_add(1, Ordering::AcqRel);
                        if batch_idx >= batches.len() {
                            break;
                        }
                        let Ok((slot_id, slot_buf)) = free_rx.lock().unwrap().recv() else {
                            break;
                        };
                        if failed.load(Ordering::Acquire) {
                            break;
                        }
                        let batch = &batches[batch_idx];
                        let shard_file = &self.shards[batch.shard].file;
                        let mut status = Ok(());
                        for span in &batch.reads {
                            let slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    slot_buf.0.add(span.buf_offset),
                                    span.size,
                                )
                            };
                            if let Err(err) = shard_file.read_exact_at(slice, span.src) {
                                status = Err(err.into());
                                break;
                            }
                        }
                        if status.is_err() {
                            failed.store(true, Ordering::Release);
                        }
                        if ready_tx.send((slot_id, batch_idx, status)).is_err() {
                            break;
                        }
                    }
                }));
            }
            drop(ready_tx);

            let mut in_flight: VecDeque<usize> = VecDeque::with_capacity(slots.len());
            let mut first_err: Option<anyhow::Error> = None;
            let max_in_flight = (slots.len() / 2).max(1);

            while let Ok((slot_id, batch_idx, status)) = ready_rx.recv() {
                if let Err(err) = status {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    failed.store(true, Ordering::Release);
                    free_tx.take();
                    continue;
                }
                if first_err.is_some() {
                    continue;
                }
                if let Err(err) = submit(slot_id, &batches[batch_idx].copies) {
                    first_err = Some(err);
                    failed.store(true, Ordering::Release);
                    free_tx.take();
                    continue;
                }
                in_flight.push_back(slot_id);
                if in_flight.len() >= max_in_flight
                    && let Some(done_slot) = in_flight.pop_front()
                {
                    if let Err(err) = wait(done_slot) {
                        first_err = Some(err);
                        failed.store(true, Ordering::Release);
                        free_tx.take();
                        continue;
                    }
                    if let Some(tx) = &free_tx {
                        let _ = tx.send((done_slot, SlotBuf(slots[done_slot])));
                    }
                }
            }
            // Close free channel so any blocked reader exits promptly.
            free_tx.take();
            while let Some(done_slot) = in_flight.pop_front() {
                if let Err(err) = wait(done_slot)
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
            }
            for h in handles {
                if h.join().is_err() && first_err.is_none() {
                    first_err = Some(anyhow::anyhow!("weight reader thread panicked"));
                }
            }
            match first_err {
                Some(err) => Err(err),
                None => Ok(()),
            }
        });
        result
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

    #[test]
    fn pipelined_upload_matches_serial_byte_for_byte() -> anyhow::Result<()> {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("nosia-weights-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;

        let mut plan = Plan::default();
        let mut dst_cursor = 0u64;
        for shard_idx in 0..3usize {
            let path = dir.join(format!("shard-{shard_idx}.bin"));
            let mut data = vec![0u8; 200_000];
            for (i, b) in data.iter_mut().enumerate() {
                *b = ((i * 31 + shard_idx * 97 + 13) & 0xFF) as u8;
            }
            let mut f = File::create(&path)?;
            f.write_all(&data)?;
            drop(f);
            let file = File::open(&path)?;
            plan.shards.push(Shard {
                file,
                header: 0,
                length: data.len() as u64,
            });
            // Mix contiguous, gapped, small, and multi-slot ranges.
            let ranges = [
                (0u64, 1024u64),
                (1024, 2048),    // contiguous in src & dst
                (4096, 50_000),  // gapped in src, larger than slot_bytes
                (54096, 70_000), // contiguous in src, crosses slots
                (150_000, 3333), // unaligned tail
            ];
            for (src, size) in ranges {
                let dst = dst_cursor.next_multiple_of(128);
                plan.copies.push(CopyRange {
                    shard: shard_idx,
                    src,
                    dst,
                    size,
                });
                dst_cursor = dst + size;
            }
        }
        plan.bytes = dst_cursor;

        let mut expected = vec![0xAAu8; plan.bytes as usize];
        plan.upload(|offset, bytes| {
            expected[offset as usize..offset as usize + bytes.len()].copy_from_slice(bytes);
            Ok(())
        })?;

        for (slot_count, slot_bytes, readers) in [(1, 16384, 1), (4, 16384, 3), (8, 32768, 4)] {
            let mut actual = vec![0xAAu8; plan.bytes as usize];
            let mut buffers: Vec<Vec<u8>> = (0..slot_count).map(|_| vec![0u8; slot_bytes]).collect();
            let ptrs: Vec<*mut u8> = buffers.iter_mut().map(|b| b.as_mut_ptr()).collect();
            unsafe {
                plan.upload_pipelined(
                    &ptrs,
                    slot_bytes,
                    readers,
                    |slot_id, spans| {
                        let buf = std::slice::from_raw_parts(ptrs[slot_id], slot_bytes);
                        for sp in spans {
                            let s = sp.buf_offset as usize;
                            let n = sp.size as usize;
                            let d = sp.dst as usize;
                            actual[d..d + n].copy_from_slice(&buf[s..s + n]);
                        }
                        Ok(())
                    },
                    |_slot_id| Ok(()),
                )?;
            }
            assert_eq!(actual, expected, "mismatch for slots={slot_count} bytes={slot_bytes}");
        }

        // Verify error propagation never deadlocks even when submit fails mid-stream.
        let mut buffers: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; 16384]).collect();
        let ptrs: Vec<*mut u8> = buffers.iter_mut().map(|b| b.as_mut_ptr()).collect();
        let mut calls = 0usize;
        let err = unsafe {
            plan.upload_pipelined(
                &ptrs,
                16384,
                4,
                |_, _| {
                    calls += 1;
                    if calls == 2 {
                        anyhow::bail!("simulated DMA failure");
                    }
                    Ok(())
                },
                |_| Ok(()),
            )
        };
        assert!(err.is_err());

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
