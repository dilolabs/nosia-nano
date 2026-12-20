//! Private, full-model comparisons. All requests are queued before the first
//! scheduler step. This measures the engine, without HTTP or arrival jitter.
use super::*;
use crate::{
    chat::{END_THINK, Reply, THINK},
    tokenizer::Tekken,
    weights::Plan,
};
use serde_json::{Value, json};
use std::{
    env,
    io::Write,
    path::PathBuf,
    process::{Command, Stdio},
};

const LIMIT: usize = 96;
const REASONING_LIMIT: usize = 256;

#[test]
#[ignore = "CPU only; needs both private fixtures and benchmark settings"]
fn refresh_inputs() -> Result<()> {
    let (_, tok, visible, _) = inputs()?;
    let reasoning = reasoning_fixture()?;
    assert_eq!(reasoning.as_array().unwrap().len(), 3);
    for pass in 0..4 {
        let text = prompts(&tok, &visible, pass)?;
        assert!(text.iter().all(|ids| ids.ends_with(&[THINK, END_THINK])));
        if pass < 3 {
            let rows = reasoning_prompts(&tok, &reasoning[pass])?;
            assert_eq!(rows.len(), SLOTS);
            assert!(rows.iter().map(|p| p.len()).sum::<usize>() <= BLOCK);
            for (i, ids) in rows.iter().enumerate() {
                assert_eq!(ids.last(), Some(&4));
                assert!(!rows[..i].contains(ids));
            }
        }
    }
    Ok(())
}

fn reasoning_fixture() -> Result<Value> {
    let path = env::var("NANO_REASONING_FIXTURE")?;
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

fn reasoning_prompts(tok: &Tekken, batch: &Value) -> Result<Vec<Arc<[u32]>>> {
    let streams = batch.as_array().unwrap();
    assert_eq!(streams.len(), SLOTS);
    streams
        .iter()
        .enumerate()
        .map(|(i, stream)| {
            let body = &stream["body"];
            assert_eq!(body["temperature"], 0.0);
            assert_eq!(body["top_p"], 1.0);
            assert_eq!(body["seed"], 20260905 + i);
            assert_eq!(body["max_tokens"], REASONING_LIMIT);
            assert_eq!(body["reasoning_effort"], "low");
            assert!(body.get("ignore_eos").is_none());
            assert!(body.get("chat_template_kwargs").is_none());
            let chat: crate::chat::Chat = serde_json::from_value(body.clone())?;
            let ids = chat.encode(tok)?;
            assert_eq!(stream["prompt_tokens"], ids.len());
            Ok(ids.into())
        })
        .collect()
}

fn prompts(tok: &Tekken, fixture: &Value, example: usize) -> Result<Vec<Arc<[u32]>>> {
    let names = ["decode", "code", "prose"];
    (0..SLOTS)
        .map(|i| {
            let options = &fixture["prompts"][names[i % names.len()]]["options"];
            let text = options["messages"][0]["content"].as_str().unwrap();
            let mut ids = tok.chat(&format!(
                "{text} Write for reader {}, example {}.",
                i + 1,
                example + 1
            ))?;
            assert_eq!(options["chat_template_kwargs"]["enable_thinking"], false);
            assert_eq!(options["ignore_eos"], true);
            ids.extend([THINK, END_THINK]);
            let usage = &fixture["concurrency"][example]["streams"][i]["usage"];
            assert_eq!(usage["prompt_tokens"], ids.len());
            assert_eq!(usage["completion_tokens"], LIMIT);
            Ok(ids.into())
        })
        .collect()
}

fn check_prefill(engine: &mut Engine, prompts: &[Arc<[u32]>]) -> Result<()> {
    let mut reference = Vec::new();
    let mut inputs = Vec::new();
    for (i, ids) in prompts.iter().enumerate() {
        let first = engine.prefill_part(i, ids, Decoding::greedy(i), 0, false, &mut [])?;
        let logits = engine.slot_logits(i)?;
        assert!(logits.iter().all(|v| f32::from_bits(*v).is_finite()));
        reference.push((first.unwrap(), logits));
        // Change every physical destination between the two runs.
        inputs.push((SLOTS - i - 1, ids.as_ref(), i));
    }
    let first = engine.group_prefill(&inputs)?;
    for (i, &(slot, ids, minimum)) in inputs.iter().enumerate() {
        assert_eq!(first[i], reference[i].0);
        for replay in [false, true] {
            if replay {
                let result = engine.prefill_part(
                    slot,
                    ids,
                    Decoding::greedy(minimum),
                    ids.len(),
                    true,
                    &mut [],
                )?;
                assert_eq!(result, Some(first[i]));
            }
            let actual = engine.slot_logits(slot)?;
            let changed = actual.iter().zip(&reference[i].1).position(|(a, b)| a != b);
            ensure!(
                changed.is_none(),
                "slot {slot} replay {replay}: different logit {changed:?}"
            );
        }
    }
    eprintln!(
        "prefill checked {} x {} FP32 logits, cold and replay",
        inputs.len(),
        reference[0].1.len()
    );
    Ok(())
}

// Exercise the real proposal and target graphs without timing cache readback.
// Compare the entire committed draft prefix at each lane's own position.
fn check_draft_continuity(engine: &mut Engine, prompts: &[Arc<[u32]>]) -> Result<()> {
    let slots = std::array::from_fn::<_, SLOTS, _>(|i| i);
    let reversed = slots.map(|slot| SLOTS - 1 - slot);
    let mut ids = Vec::new();
    let mut caches = Vec::new();
    let mut inputs = Vec::new();
    for (i, prompt) in prompts.iter().enumerate() {
        let first = engine.prefill_part(i, prompt, Decoding::greedy(LIMIT), 0, false, &mut [])?;
        ids.push(vec![first.unwrap()]);
        caches.push(vec![engine.draft_rows(i, prompt.len() - 1)?]);
        inputs.push((reversed[i], prompt.as_ref(), LIMIT));
    }
    for step in 1..=16 {
        let current = slots.map(|i| ids[i][step - 1]);
        let (batch, proposed) =
            engine.decode_targets(&slots, &current, &[LIMIT - step; SLOTS], false)?;
        assert_eq!(proposed, 0);
        for i in slots {
            ids[i].extend_from_slice(&batch[i]);
            caches[i].push(engine.draft_rows(i, prompts[i].len() - 1 + step)?);
        }
    }
    let mut tokens = engine.group_prefill(&inputs)?;
    let mut offset = [0; SLOTS];
    let mut accepted = 0;
    for step in 0..=10 {
        for i in slots {
            let n = offset[i];
            assert_eq!(tokens[i], ids[i][n]);
            let actual = engine.draft_rows(reversed[i], prompts[i].len() - 1 + n)?;
            ensure!(
                actual == caches[i][n],
                "different draft K/V or keys in lane {i} after {n} tokens"
            );
        }
        if step == 10 {
            break;
        }
        let wide = step % 2 == 0;
        let remaining = offset.map(|n| LIMIT - 1 - n);
        let (batch, proposed) = engine.decode_targets(&reversed, &tokens, &remaining, wide)?;
        assert_eq!(proposed, if wide { SLOTS } else { 0 });
        for i in slots {
            let start = offset[i] + 1;
            offset[i] += batch[i].len();
            ensure!(
                batch[i] == ids[i][start..=offset[i]],
                "different tokens in lane {i} at step {step}"
            );
            tokens[i] = *batch[i].last().unwrap();
            accepted += batch[i].len() - 1;
        }
    }
    ensure!(
        accepted > 0 && accepted < 5 * SLOTS,
        "expected both rejection and acceptance"
    );
    eprintln!("draft continuity checked across five switches: {accepted}/40 accepted");
    Ok(())
}

// Keep private outputs in memory. Compute receipt digests after the timer stops.
fn digest(data: &[u8]) -> Result<String> {
    let mut child = Command::new("sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let written = child.stdin.take().unwrap().write_all(data);
    let result = child.wait_with_output()?;
    written?;
    ensure!(result.status.success(), "sha256sum failed");
    Ok(std::str::from_utf8(&result.stdout)?[..64].to_owned())
}

struct Batch<'a> {
    prompts: &'a [Arc<[u32]>],
    group: bool,
    cached: bool,
    reasoning: bool,
}

fn run(
    engine: &mut Engine,
    tok: &Tekken,
    batch: Batch<'_>,
    mode: &str,
    s: &mut Scheduler,
) -> Result<(Vec<Vec<u32>>, Value)> {
    let Batch {
        prompts,
        group,
        cached,
        reasoning,
    } = batch;
    let limit = if reasoning { REASONING_LIMIT } else { LIMIT };
    s.tuning.group_prefill = group;
    s.tuning.split_mtp = mode == "split";
    s.tuning.wide_mtp = matches!(mode, "native" | "adaptive" | "legacy");
    s.force_wide = mode == "native";
    s.calls_by_width.fill(0);
    let (q, rx) = queue_for(SLOTS);
    let jobs = prompts
        .iter()
        .map(|ids| {
            q.submit(Request {
                prompt: Prompt {
                    ids: Arc::clone(ids),
                    images: None,
                    cache_salt: None,
                    client: None,
                },
                decoding: Decoding::greedy(if reasoning { 0 } else { limit }),
                generation: None,
                limit,
                score: false,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let metrics = q.metrics.clone();
    drop(q);
    let mut first = [0.; SLOTS];
    let mut finish = [0.; SLOTS];
    let mut ids = vec![vec![]; SLOTS];
    let mut steps = 0;
    let begin = Instant::now();
    while s.step(engine, &rx) {
        let now = begin.elapsed().as_secs_f64();
        // The qualified controller permanently stopped on its first loss.
        if mode == "legacy" && s.wide.phase == WidePhase::Refresh {
            s.wide.phase = WidePhase::Disabled;
        }
        if first.iter().all(|&t| t > 0.) {
            steps += 1;
        }
        for (i, job) in jobs.iter().enumerate() {
            for chunk in job.rx.try_iter() {
                let chunk = chunk?;
                assert_eq!(
                    chunk.cached_tokens,
                    if cached { prompts[i].len() } else { 0 }
                );
                assert_eq!(finish[i], 0.);
                if ids[i].is_empty() {
                    first[i] = now;
                }
                ids[i].extend(chunk.ids);
                if chunk.finished {
                    finish[i] = now;
                }
            }
        }
    }
    assert!(
        ids.iter()
            .all(|row| row.len() == limit && !row.contains(&EOS))
    );
    assert!(finish.iter().all(|&t| t > 0.));
    let total = finish.iter().copied().fold(0., f64::max);
    let prefill = first.iter().copied().fold(0., f64::max);
    let counters = metrics.render();
    let counter = |key: &str| {
        counters
            .lines()
            .find_map(|l| l.strip_prefix(key))
            .unwrap()
            .parse::<usize>()
            .unwrap()
    };
    let batches = counter("nosia_group_prefill_batches_total ");
    let wide = counter("nosia_wide_mtp_steps_total ");
    let proposed = counter("vllm:spec_decode_num_draft_tokens_total ");
    let accepted = counter("vllm:spec_decode_num_accepted_tokens_total ");
    assert_eq!(batches, usize::from(group && !cached));
    assert_eq!(wide > 0, s.tuning.wide_mtp);
    assert_eq!(proposed > 0, mode != "ordinary");
    assert!(accepted <= proposed && proposed >= SLOTS * wide);
    let calls = s.calls_by_width.iter().sum::<usize>();
    assert!(calls >= steps && calls >= wide);
    if let Some(trace) = &s.trace {
        assert_eq!(trace.len(), calls);
        assert_eq!(trace.iter().filter(|x| x.wide).count(), wide);
        assert_eq!(trace.iter().map(|x| x.proposed).sum::<usize>(), proposed);
        assert_eq!(trace.iter().map(|x| x.accepted).sum::<usize>(), accepted);
        assert_eq!(
            trace.iter().map(|x| x.width + x.accepted).sum::<usize>(),
            SLOTS * (limit - 1)
        );
    }
    if mode == "split" {
        assert!(calls > steps);
    }
    let mut streams = vec![];
    for row in &ids {
        let mut reply = Reply::new(true, false, vec![]);
        let mut visible = 0;
        for &id in row {
            visible += usize::from(reply.content_token(id));
            reply.push(id, tok.piece(id)?, false);
        }
        reply.finish(false)?;
        if reasoning {
            assert_eq!(visible, 0);
            assert!(!reply.reasoning.is_empty());
        } else {
            assert_eq!(visible, limit);
            assert_eq!(reply.reasoning_tokens, 0);
            assert!(!reply.content.trim().is_empty());
        }
        streams.push(json!({"hash": digest(reply.content.as_bytes())?,
            "reasoning_hash": digest(reply.reasoning.as_bytes())?,
            "reasoning_characters": reply.reasoning.chars().count(),
            "visible": visible, "reasoning": reply.reasoning_tokens}));
    }
    let ids_hash = digest(&serde_json::to_vec(&ids)?)?;
    Ok((
        ids,
        json!({"mode":mode, "group":group, "cached":cached, "ids_hash":ids_hash, "streams":streams,
        "first":first, "finish":finish, "seconds":total, "prefill":prefill, "steps":steps,
        "aggregate": (SLOTS * limit) as f64 / total,
        "decode": (SLOTS * (limit - 1)) as f64 / (total - prefill),
        "calls":calls, "calls_by_width":s.calls_by_width,
        "batches":batches, "wide":wide, "proposed":proposed, "accepted":accepted}),
    ))
}

fn inputs() -> Result<(PathBuf, Tekken, Value, crate::Tuning)> {
    let dir = PathBuf::from(env::var("NANO_TEST_DIR")?);
    let tok = Tekken::load(&dir.join("tekken.json"))?;
    let fixture: Value =
        serde_json::from_slice(&std::fs::read(env::var("NANO_CONCURRENCY_FIXTURE")?)?)?;
    let settings = crate::Tuning::parse(|k| env::var(k).ok())?;
    ensure!(
        settings.gb10_fusion
            && settings.fused_prefill
            && settings.banks() == 6
            && settings.prefix == crate::PrefixPolicy::Adaptive
            && settings.gb10_projections
            && settings.gb10_decode_attention
            && settings.gb10_kernels
            && settings.gb10_pipeline
            && settings.native_expert
            && settings.shared_int4
            && settings.gb10_first_pair
            && settings.pairs
            && settings.sparse_draft
            && settings.partial
            && settings.fast_top_k
            && settings.grammar_cache_mib == 32
            && !settings.parallel
            && !settings.wide_mtp
            && !settings.split_mtp
            && !settings.group_prefill
    );
    Ok((dir, tok, fixture, settings))
}

#[test]
#[ignore = "CPU only; needs the private concurrency fixture and benchmark settings"]
fn concurrency_inputs() -> Result<()> {
    let (_, tok, fixture, _) = inputs()?;
    for example in 0..4 {
        let rows = prompts(&tok, &fixture, example)?;
        assert_eq!(rows.len(), SLOTS);
        assert!(rows.iter().map(|p| p.len()).sum::<usize>() <= BLOCK);
        for (i, row) in rows.iter().enumerate() {
            assert!(!rows[..i].contains(row));
        }
    }
    assert_eq!(
        digest(b"abc")?,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    Ok(())
}

#[test]
#[ignore = "requires exclusive GB10 access; loads the entire model"]
fn gpu_concurrency_matrix() -> Result<()> {
    ensure!(
        env::var("NANO_ISOLATED_GPU").as_deref() == Ok("1"),
        "require isolated GPU"
    );
    let (dir, tok, fixture, settings) = inputs()?;
    crate::TUNING
        .set(settings)
        .expect("run this test in isolation");
    let mut engine = Engine::load_reserved(&Plan::load(&dir)?, SLOTS)?;
    let modes = ["ordinary", "split", "native", "adaptive"];
    for pass in 0usize..=4 {
        let example = pass.saturating_sub(1);
        let prompts = prompts(&tok, &fixture, example)?;
        check_prefill(&mut engine, &prompts)?;
        if pass == 0 {
            check_draft_continuity(&mut engine, &prompts)?;
        }
        let mut reference: Option<Vec<Vec<u32>>> = None;
        for j in 0..8 {
            let index = if pass % 2 == 0 { j } else { 7 - j };
            let mode = modes[index / 2];
            let group = index % 2 != 0;
            let mut s = Scheduler::new(SLOTS);
            for &cached in if pass == 0 {
                &[false, true][..]
            } else {
                &[false][..]
            } {
                let batch = Batch {
                    prompts: &prompts,
                    group,
                    cached,
                    reasoning: false,
                };
                let (ids, mut row) = run(&mut engine, &tok, batch, mode, &mut s)?;
                row["pass"] = json!(pass);
                eprintln!("matrix {row}");
                for (i, stream) in row["streams"].as_array().unwrap().iter().enumerate() {
                    ensure!(
                        stream["hash"] == fixture["concurrency"][example]["streams"][i]["hash"],
                        "different visible text: pass {pass} {mode} group {group} cache {cached} lane {i}"
                    );
                }
                if let Some(expected) = &reference {
                    for (i, (actual, original)) in ids.iter().zip(expected).enumerate() {
                        if let Some(j) = actual.iter().zip(original).position(|(a, b)| a != b) {
                            anyhow::bail!(
                                "different token: pass {pass} {mode} group {group} cache {cached} lane {i} at {j}"
                            );
                        }
                    }
                } else {
                    reference = Some(ids);
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires exclusive GB10 access; loads the entire model"]
fn gpu_refresh_matrix() -> Result<()> {
    ensure!(env::var("NANO_ISOLATED_GPU").as_deref() == Ok("1"));
    let (dir, tok, visible, settings) = inputs()?;
    let thinking = reasoning_fixture()?;
    crate::TUNING.set(settings).expect("run in isolation");
    let mut engine = Engine::load_reserved(&Plan::load(&dir)?, SLOTS)?;
    let modes = ["ordinary", "legacy", "adaptive", "native"];
    for reasoning in [false, true] {
        // Each reasoning batch runs twice with opposite mode order.
        let (examples, rounds) = if reasoning { (3, 6) } else { (4, 4) };
        for pass in 0usize..=rounds {
            let example = pass.saturating_sub(1) % examples;
            let prompts = if reasoning {
                reasoning_prompts(&tok, &thinking[example])?
            } else {
                prompts(&tok, &visible, example)?
            };
            if pass <= examples {
                check_prefill(&mut engine, &prompts)?;
            }
            if pass == 0 {
                check_draft_continuity(&mut engine, &prompts)?;
            }
            let mut reference = None;
            let mut order = modes;
            if pass % 2 != 0 {
                order.reverse();
            }
            for mode in order {
                let batch = Batch {
                    prompts: &prompts,
                    group: true,
                    cached: false,
                    reasoning,
                };
                let mut s = Scheduler {
                    trace: Some(Vec::with_capacity(REASONING_LIMIT)),
                    ..Default::default()
                };
                let (ids, mut row) = run(&mut engine, &tok, batch, mode, &mut s)?;
                for (i, stream) in row["streams"].as_array().unwrap().iter().enumerate() {
                    if reasoning {
                        let orig = &thinking[example][i];
                        assert_eq!(stream["hash"], orig["output_sha256"]);
                        assert_eq!(stream["reasoning_hash"], orig["reasoning_sha256"]);
                        assert_eq!(stream["reasoning_characters"], orig["reasoning_characters"]);
                    } else {
                        let orig = &visible["concurrency"][example]["streams"][i];
                        assert_eq!(stream["hash"], orig["hash"]);
                    }
                }
                if let Some(expected) = &reference {
                    ensure!(
                        &ids == expected,
                        "different tokens: pass {pass}, mode {mode}"
                    );
                } else {
                    reference = Some(ids);
                }
                row["pass"] = json!(pass);
                row["reasoning"] = json!(reasoning);
                row["trace"] = json!(s.trace);
                eprintln!("refresh {row}");
            }
        }
    }
    Ok(())
}
