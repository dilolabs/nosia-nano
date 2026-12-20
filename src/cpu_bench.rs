//! CPU-side exactness verification and throughput benchmarks for multi-threaded
//! Tekken tokenization, persistent MaskPool grammar masks, and pipelined
//! checkpoint shard reading. Runs without allocating GPU memory.
use crate::{
    grammar::{Grammar, MaskPool},
    tokenizer::Tekken,
    weights::Plan,
};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    path::Path,
    thread,
    time::{Duration, Instant},
};

fn median_secs(mut samples: Vec<Duration>) -> f64 {
    samples.sort_unstable();
    samples[samples.len() / 2].as_secs_f64()
}

fn bench_tokenizer(tok: &Tekken, trials: usize, threads: usize) -> Result<Vec<Value>> {
    let ascii_code_unit = concat!(
        "fn compute_norm(xs: &[f32], eps: f32) -> f32 {\n",
        "    // path: /usr/local/cuda/bin/nvcc\n",
        "    let sum: f32 = xs.iter().map(|v| v * v).sum();\n",
        "    println!(\"norm_check: 1234567890 ok\");\n",
        "    (sum / xs.len() as f32 + eps).sqrt()\n",
        "}\n",
    );
    let code_unit = concat!(
        "fn compute_norm(xs: &[f32], eps: f32) -> f32 {\n",
        "    // path: /usr/local/cuda/bin/nvcc\n",
        "!\n/slash_after_bang\n",
        "    let sum: f32 = xs.iter().map(|v| v * v).sum();\n",
        "    \n\t\n",
        "    println!(\"Bonjour 🦀! 1234567890 café naïve résumé\");\n",
        "    (sum / xs.len() as f32 + eps).sqrt()\n",
        "}\n",
    );
    let prose_unit = concat!(
        "NVIDIA DGX Spark GB10 pairs 20 ARM64 cores (10 Cortex-X925 and 10 Cortex-A725) ",
        "with a 48-SM Blackwell GPU sharing 128 GiB of unified LPDDR5X memory at ~238 GB/s.\n",
        "Numbers like 1048576, 262144, 95000000000, and 3.1415926535 test digit grouping.\n",
        "Multilingual text: Salut, ça va ? 日本語テスト 🚀🔥\n\n",
    );
    let minified_unit = r#"{"id":123456789,"name":"stream_worker_01","ok":true,"tags":["gb10","cuda","rust","nvfp4"],"vals":[1,23,456,7890,3.14159]},"#;

    let ascii_code_512k = ascii_code_unit.repeat(2600);
    let code_64k = code_unit.repeat(260);
    let code_512k = code_unit.repeat(2080);
    let prose_256k = prose_unit.repeat(760);
    let minified_128k = minified_unit.repeat(1000);

    let workloads = [
        ("ascii_code_512k", ascii_code_512k.as_str()),
        ("utf8_code_64k", code_64k.as_str()),
        ("utf8_code_512k", code_512k.as_str()),
        ("utf8_prose_256k", prose_256k.as_str()),
        ("minified_json_128k", minified_128k.as_str()),
    ];

    let mut rows = Vec::with_capacity(workloads.len());
    for (name, text) in workloads {
        // Warmup + exactness verification first.
        let mut ref_ids = Vec::new();
        tok.encode_serial(text, &mut ref_ids)?;
        let mut par_ids = Vec::new();
        tok.encode_parallel(text, threads, &mut par_ids)?;
        let exact = ref_ids == par_ids;
        ensure!(exact, "tokenizer mismatch on {name}");

        let mut serial_times = Vec::with_capacity(trials);
        let mut parallel_times = Vec::with_capacity(trials);
        for t in 0..trials {
            let mut run_serial = || -> Result<()> {
                let mut out = Vec::with_capacity(ref_ids.len());
                let start = Instant::now();
                tok.encode_serial(text, &mut out)?;
                serial_times.push(start.elapsed());
                ensure!(out == ref_ids, "serial drift on {name}");
                Ok(())
            };
            let mut run_parallel = || -> Result<()> {
                let mut out = Vec::with_capacity(ref_ids.len());
                let start = Instant::now();
                tok.encode_parallel(text, threads, &mut out)?;
                parallel_times.push(start.elapsed());
                ensure!(out == ref_ids, "parallel drift on {name}");
                Ok(())
            };
            if t % 2 == 0 {
                run_serial()?;
                run_parallel()?;
            } else {
                run_parallel()?;
                run_serial()?;
            }
        }
        let s_med = median_secs(serial_times);
        let p_med = median_secs(parallel_times);
        let mb = text.len() as f64 / (1024.0 * 1024.0);
        rows.push(json!({
            "workload": name,
            "bytes": text.len(),
            "tokens": ref_ids.len(),
            "threads": threads,
            "serial_ms": s_med * 1e3,
            "parallel_ms": p_med * 1e3,
            "speedup": s_med / p_med,
            "serial_mb_s": mb / s_med,
            "parallel_mb_s": mb / p_med,
            "parallel_tok_s": ref_ids.len() as f64 / p_med,
            "exact": exact,
        }));
    }
    Ok(rows)
}

fn bench_masks(tok: &Tekken, trials: usize) -> Result<Vec<Value>> {
    let format = json!({
        "type": "json_schema",
        "json_schema": {
            "name": "reply",
            "strict": true,
            "schema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "message": {"type": "string"},
                    "items": {"type": "array"}
                },
                "required": ["message", "items"]
            }
        }
    });
    let prefixes = [
        r#"{"message":""#,
        r#"{"message":"ok","items":["#,
        r#"{"message":"ok","items":[{"k":""#,
        r#"{"message":"ok","items":[true,"#,
        r#"{"message":"hello","items":[1,2,"#,
        r#"{"message":"a","items":["x","#,
        r#"{"message":"b","items":[false,null,"#,
        r#"{"message":"c","items":[{"nested":1},"#,
    ];
    let mut seeds = Vec::with_capacity(prefixes.len());
    for prefix in prefixes {
        let mut g = Grammar::compile(tok, Some(&format), None)?
            .context("expected compiled JSON schema grammar")?;
        let mut ids = Vec::new();
        tok.encode_serial(prefix, &mut ids)?;
        for id in ids {
            g.advance(id)?;
        }
        seeds.push(g);
    }

    let pool = MaskPool::new(7);
    let mask_trials = trials.max(15);
    let mut rows = Vec::new();
    for n in [1usize, 2, 4, 8] {
        // Warmup once per batch size so workers are scheduled fairly.
        {
            let mut w = seeds[..n].to_vec();
            let mut refs: Vec<&mut Grammar> = w.iter_mut().collect();
            for r in pool.prepare_batch(&mut refs) {
                r?;
            }
        }
        let mut serial_t = Vec::with_capacity(mask_trials);
        let mut scoped_t = Vec::with_capacity(mask_trials);
        let mut pool_t = Vec::with_capacity(mask_trials);
        for t in 0..mask_trials {
            let mut a = seeds[..n].to_vec();
            let mut b = seeds[..n].to_vec();
            let mut c = seeds[..n].to_vec();

            let mut run_serial = || -> Result<()> {
                let start = Instant::now();
                a.iter_mut().try_for_each(Grammar::prepare_mask)?;
                serial_t.push(start.elapsed());
                Ok(())
            };
            let mut run_scoped = || -> Result<()> {
                let start = Instant::now();
                let res: Vec<Result<()>> = thread::scope(|scope| {
                    let handles: Vec<_> = b
                        .iter_mut()
                        .map(|g| scope.spawn(move || g.prepare_mask()))
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("scoped mask worker panicked"))
                        .collect()
                });
                scoped_t.push(start.elapsed());
                for r in res {
                    r?;
                }
                Ok(())
            };
            let mut run_pool = || -> Result<()> {
                let start = Instant::now();
                let mut refs: Vec<&mut Grammar> = c.iter_mut().collect();
                let res = pool.prepare_batch(&mut refs);
                pool_t.push(start.elapsed());
                for r in res {
                    r?;
                }
                Ok(())
            };

            match t % 3 {
                0 => {
                    run_serial()?;
                    run_scoped()?;
                    run_pool()?;
                }
                1 => {
                    run_pool()?;
                    run_serial()?;
                    run_scoped()?;
                }
                _ => {
                    run_scoped()?;
                    run_pool()?;
                    run_serial()?;
                }
            }
            for i in 0..n {
                let expected = a[i].mask()?;
                ensure!(expected == b[i].mask()?, "scoped mask mismatch at n={n} i={i}");
                ensure!(expected == c[i].mask()?, "pool mask mismatch at n={n} i={i}");
            }
        }
        let s_us = median_secs(serial_t) * 1e6;
        let sc_us = median_secs(scoped_t) * 1e6;
        let p_us = median_secs(pool_t) * 1e6;
        rows.push(json!({
            "masks": n,
            "serial_us": s_us,
            "scoped_threads_us": sc_us,
            "mask_pool_us": p_us,
            "speedup_vs_serial": s_us / p_us,
            "speedup_vs_scoped": sc_us / p_us,
            "exact": true,
        }));
    }
    Ok(rows)
}

fn bench_weights(dir: &Path, upload_mib: u64) -> Result<Value> {
    let start = Instant::now();
    let plan = Plan::load(dir)?;
    let plan_ms = start.elapsed().as_secs_f64() * 1e3;
    let slot_bytes = 8usize << 20;
    let total_tensors = plan.copy_count();
    let (batches, read_syscalls, dma_spans) = plan.batch_stats(slot_bytes);

    let mut read_bench = json!(null);
    if upload_mib > 0 {
        let max_bytes = (upload_mib << 20).min(plan.bytes);
        // Warm page cache once on the sampled prefix so serial vs pipelined is apples-to-apples.
        let _ = plan.bench_reads(max_bytes, slot_bytes, 4, true)?;
        let (b_ser, calls_ser, t_ser, h_ser) = plan.bench_reads(max_bytes, slot_bytes, 1, false)?;
        let (b_p1, calls_p1, t_p1, h_p1) = plan.bench_reads(max_bytes, slot_bytes, 1, true)?;
        let (b_p2, _calls_p2, t_p2, h_p2) = plan.bench_reads(max_bytes, slot_bytes, 2, true)?;
        let (b_p4, _calls_p4, t_p4, h_p4) = plan.bench_reads(max_bytes, slot_bytes, 4, true)?;
        ensure!(
            b_ser == b_p1 && b_ser == b_p2 && b_ser == b_p4,
            "weight read byte count mismatch"
        );
        let exact = h_ser == h_p1 && h_ser == h_p2 && h_ser == h_p4;
        ensure!(exact, "weight read fingerprint mismatch between serial and pipelined");
        let gib = b_ser as f64 / (1024.0 * 1024.0 * 1024.0);
        read_bench = json!({
            "sample_bytes": b_ser,
            "serial_calls": calls_ser,
            "batched_calls": calls_p1,
            "serial_ms": t_ser * 1e3,
            "serial_gib_s": gib / t_ser,
            "pipelined_1r_ms": t_p1 * 1e3,
            "pipelined_1r_gib_s": gib / t_p1,
            "pipelined_2r_ms": t_p2 * 1e3,
            "pipelined_2r_gib_s": gib / t_p2,
            "pipelined_4r_ms": t_p4 * 1e3,
            "pipelined_4r_gib_s": gib / t_p4,
            "speedup_4r_vs_serial": t_ser / t_p4,
            "exact": exact,
        });
    }

    Ok(json!({
        "plan_load_ms": plan_ms,
        "total_bytes": plan.bytes,
        "total_tensors": total_tensors,
        "slot_bytes": slot_bytes,
        "batches": batches,
        "read_syscalls": read_syscalls,
        "dma_spans": dma_spans,
        "read_bench": read_bench,
    }))
}

pub fn run(dir: &Path, tok: &Tekken, args: &[String]) -> Result<()> {
    let mut trials = 9usize;
    let mut threads = thread::available_parallelism()
        .map_or(4, usize::from)
        .min(8);
    let mut upload_mib = 512u64;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--trials" => {
                i += 1;
                trials = args
                    .get(i)
                    .context("missing value for --trials")?
                    .parse()?;
                ensure!(trials >= 1, "--trials must be >= 1");
            }
            "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .context("missing value for --threads")?
                    .parse()?;
                ensure!(threads >= 1, "--threads must be >= 1");
            }
            "--upload-mib" => {
                i += 1;
                upload_mib = args
                    .get(i)
                    .context("missing value for --upload-mib")?
                    .parse()?;
            }
            other => bail!("unknown bench-cpu flag: {other}"),
        }
        i += 1;
    }

    let report = json!({
        "available_parallelism": thread::available_parallelism().map_or(1, usize::from),
        "trials": trials,
        "threads": threads,
        "tokenizer": bench_tokenizer(tok, trials, threads)?,
        "grammar_masks": bench_masks(tok, trials)?,
        "weights": bench_weights(dir, upload_mib)?,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
