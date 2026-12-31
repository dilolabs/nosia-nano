use crate::{
    engine::{Decoding, Engine, Mode, PrefillMode},
    tokenizer::Tekken,
    weights::Plan,
};
use anyhow::Result;
use std::{path::PathBuf, time::Instant};

pub(crate) fn validation_widths() -> Vec<usize> {
    let max = crate::server_sessions(None).unwrap();
    [1, 2, 3, 4, 8].into_iter().filter(|&n| n <= max).collect()
}

fn corpus(tok: &Tekken) -> Result<Vec<Vec<u32>>> {
    let json: String = (0..20)
        .map(|i| {
            format!(
                r#"{{"station":"J{i}","pressure":{},"valid":{}}},"#,
                980 + i * 2,
                i % 3 != 0
            )
        })
        .collect();
    let mut cases = Vec::new();
    for text in [
        "Le petit train qui reliait la vallée aux villages du plateau s'arrêtait au pied du vieux moulin. Au début du mois de mars, des hirondelles commencèrent à tourner autour de la cheminée. La première fois que Louis les vit, il posa son livre et ouvrit la fenêtre. Un vent de terre soulevait la poussière de la place et faisait claquer le drapeau de la mairie. Il pensa aux semaines de pluie qui avaient précédé leur retour. Les enfants de l'école étaient encore en classe et personne ne remarqua le premier oiseau perché sur le toit de la gare. En remontant la rue principale, il croisa le facteur qui tenait deux lettres à la main. La plus petite portait une écriture qui lui était familière, mais il n'eut pas le courage de la lire sur place.",
        include_str!("../test_sessions.py"),
        include_str!("tokenizer.rs"),
        &json,
    ] {
        let mut ids = vec![1];
        tok.encode(text, &mut ids)?;
        assert!(ids.len() >= 161, "short test document: {}", ids.len());
        ids.truncate(161);
        cases.push(ids);
    }
    Ok(cases)
}

#[test]
#[ignore = "GB10 only: compare full BF16 distributions on fixed continuations"]
fn gpu_precision() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("NANO_TEST_DIR").expect("NANO_TEST_DIR"));
    let tok = Tekken::load(&root.join("tekken.json"))?;
    let cases = corpus(&tok)?;
    let mut engine = Engine::load(&Plan::load(&root)?)?;
    let mut baseline = Vec::new();
    let mut ref_nll = 0.;
    let mut selected = false;
    let production = engine.variant() as usize;
    let mut variants = vec![0, production];
    if std::env::var_os("NANO_SWEEP").is_some() {
        variants.extend([1, 3, 5, 7, 9, 13, 15]);
    }
    variants.sort_unstable();
    variants.dedup();
    for variant in variants {
        engine.configure(variant as i32)?;
        let mut outputs = Vec::new();
        let mut scores = Vec::new();
        let mut missed = 0;
        let mut elapsed = 0.;
        for ids in &cases {
            engine.prefill(&ids[..32], Mode::Fp4q8, Decoding::default(), &mut [])?;
            let mut nll = 0.;
            for pair in ids[32..].windows(2) {
                let begin = Instant::now();
                let id = engine.next(pair[0])?;
                elapsed += begin.elapsed().as_secs_f64();
                let (exact, prob) = engine.full_score(pair[1])?;
                assert!(prob.is_finite() && prob <= 1e-5);
                missed += usize::from(id != exact);
                nll -= f64::from(prob);
                outputs.push(id);
            }
            scores.push(nll / 128.);
        }
        let mean = scores.iter().sum::<f64>() / 4.;
        if variant == 0 {
            ref_nll = mean;
            baseline = outputs.clone();
        }
        let same = outputs
            .iter()
            .zip(&baseline)
            .filter(|(x, y)| x == y)
            .count();
        eprintln!(
            "variant={variant} NLL={mean:.6} delta={:.6} per_group={scores:?} equal_v6={same}/512 different_bf16={missed} target_tok_s={:.2}",
            mean - ref_nll,
            512. / elapsed
        );
        if variant == production {
            selected = mean - ref_nll <= 0.015 && (variant & 1 == 0 || missed == 0);
        }
    }
    assert!(selected, "selected decoder exceeds fidelity limit");
    Ok(())
}

fn reference(engine: &mut Engine, ids: &[u32], length: usize) -> Result<Vec<u32>> {
    let first = engine.prefill(ids, Mode::Fp4q8, Decoding::greedy(length), &mut [])?;
    let mut tokens = vec![first];
    for i in 1..length {
        tokens.push(engine.next(tokens[i - 1])?);
    }
    Ok(tokens)
}

// Exercise the exact context boundary on either profile. The target-only
// run has independent prompt and decode paths from the scheduler replay.
#[test]
#[ignore = "exclusive GB10 only: two full prefills, retrieval and last-ID checks"]
fn gpu_context_boundary() -> Result<()> {
    context_run(crate::CONTEXT)
}

#[cfg(feature = "paged-context")]
#[test]
#[ignore = "exclusive GB10 only: matched 512K comparison on the paged engine"]
fn gpu_matched_512k() -> Result<()> {
    context_run(524_288)
}

const BOUNDARY_OUTPUT: usize = 32;
pub(crate) const ARCHIVE_CASES: [(usize, &str); 4] = [
    (10, "LIME-29184"),
    (50, "RUBY-63502"),
    (90, "JADE-35761"),
    (99, "GOLD-80496"),
];

pub(crate) fn boundary_prompt(tok: &Tekken, limit: usize) -> Result<Vec<u32>> {
    archive_prompt(tok, limit, 514, "BLUE-48217")
}

pub(crate) fn archive_prompt(
    tok: &Tekken,
    limit: usize,
    start: usize,
    code: &str,
) -> Result<Vec<u32>> {
    let mut ids = vec![1, 3];
    anyhow::ensure!(
        (ids.len()..limit).contains(&start) && limit <= crate::CONTEXT,
        "invalid archive position"
    );
    let mut filler = Vec::new();
    tok.encode(
        "The tide rises and falls. The shore is quiet. ",
        &mut filler,
    )?;
    let mut question = Vec::new();
    tok.encode(
        "\nWhat is the archive access code? Reply with the code only.",
        &mut question,
    )?;
    question.extend([4, 34, 35]);
    ids.extend(filler.iter().cycle().take(start - ids.len()));
    tok.encode(
        &format!("\nThe archive access code is {code}. Remember this code.\n"),
        &mut ids,
    )?;
    let used = BOUNDARY_OUTPUT + question.len() + ids.len();
    anyhow::ensure!(
        used <= limit && limit <= crate::CONTEXT,
        "invalid test limit"
    );
    ids.extend(filler.iter().cycle().take(limit - used));
    ids.extend(question);
    Ok(ids)
}

fn recovered(text: &str, code: &str) -> bool {
    text.trim_start().strip_prefix(code).is_some_and(|tail| {
        !tail.starts_with(|c: char| c.is_alphanumeric() || matches!(c, '_' | '-'))
    })
}

#[test]
#[ignore = "exclusive GB10 only: four full prefills at distinct retrieval depths"]
fn gpu_archive_depths() -> Result<()> {
    anyhow::ensure!(
        std::env::var("NANO_ISOLATED_GPU").as_deref() == Ok("1"),
        "require isolated GPU"
    );
    let root = PathBuf::from(std::env::var_os("NANO_TEST_DIR").expect("NANO_TEST_DIR"));
    let tok = Tekken::load(&root.join("tekken.json"))?;
    let mut engine = Engine::load_reserved(&Plan::load(&root)?, 2)?;
    let mut hits = 0;
    for (depth, code) in ARCHIVE_CASES {
        let pos = crate::CONTEXT * depth / 100;
        let ids = archive_prompt(&tok, crate::CONTEXT, pos, code)?;
        let length = BOUNDARY_OUTPUT;
        assert_eq!(ids.len() + length, crate::CONTEXT);
        let first = start(&mut engine, 0, &ids, 0, length)?;
        engine.clone_prefix(0, 1, ids.len(), ids.len())?;
        let replay = start(&mut engine, 1, &ids, ids.len(), length)?;
        assert_eq!(replay, first);
        let mut tokens = vec![first];
        let mut replay_ids = vec![replay];
        while tokens.len() < length {
            let batch = engine.decode_batch(
                &[0, 1],
                &[*tokens.last().unwrap(); 2],
                &[length - tokens.len(); 2],
            )?;
            assert_eq!(batch[0], batch[1], "replay at {depth}%");
            tokens.extend_from_slice(&batch[0]);
            replay_ids.extend_from_slice(&batch[1]);
        }
        assert_eq!(tokens.len(), length);
        assert!(!tokens.contains(&2));
        let mut reply = crate::Reply::after(&ids);
        for &id in &tokens {
            reply.push(id, tok.piece(id)?);
        }
        let hit = recovered(&reply.text, code);
        hits += usize::from(hit);
        eprintln!(
            "archive {}",
            serde_json::json!({"context":crate::CONTEXT, "pid":std::process::id(),
            "depth_pct":depth,"position":pos,"expected":code,"ids":tokens,"replay_ids":replay_ids,
            "answer":reply.text,"hit":hit})
        );
        #[cfg(feature = "paged-context")]
        {
            engine.reclaim(1, false)?;
            engine.reclaim(0, false)?;
            assert_eq!(crate::engine::paged_bytes(), 0);
        }
    }
    assert_eq!(hits, ARCHIVE_CASES.len());
    Ok(())
}

fn context_run(limit: usize) -> Result<()> {
    use crate::CONTEXT;
    use crate::memory_probe::measure;
    anyhow::ensure!(
        std::env::var("NANO_ISOLATED_GPU").as_deref() == Ok("1"),
        "require isolated GPU"
    );
    let root = PathBuf::from(std::env::var_os("NANO_TEST_DIR").expect("NANO_TEST_DIR"));
    let tok = Tekken::load(&root.join("tekken.json"))?;
    let ids = boundary_prompt(&tok, limit)?;
    let length = BOUNDARY_OUTPUT;
    assert_eq!(ids.len() + length, limit);
    crate::validate(&ids, length)?;
    assert_eq!(crate::validate(&ids, length + 1).is_err(), limit == CONTEXT);
    let mut engine = measure("load", || Engine::load_reserved(&Plan::load(&root)?, 2))?;
    let expected = measure("target", || reference(&mut engine, &ids, length))?;
    // Consume the final valid token at CONTEXT-1, then ensure the next
    // step fails before touching any address beyond that row.
    engine.next(expected[length - 1])?;
    if limit == CONTEXT {
        assert!(engine.next(1000).is_err());
    }
    #[cfg(feature = "paged-context")]
    {
        engine.reclaim(0, false)?;
        assert_eq!(crate::engine::paged_bytes(), 0);
    }
    let first = measure("prefill", || start(&mut engine, 0, &ids, 0, length))?;
    let fork = measure("fork", || {
        engine.clone_prefix(0, 1, ids.len(), ids.len())?;
        start(&mut engine, 1, &ids, ids.len(), length)
    })?;
    assert_eq!([first, fork], [expected[0]; 2]);
    #[cfg(feature = "paged-context")]
    assert_eq!(crate::engine::paged_bytes(), 2 * limit * 9 * 640 * 2);
    let mut got = [vec![first], vec![fork]];
    let mut drafts = 0;
    let mut accepted = 0;
    measure("decode", || {
        while got[0].len() < length {
            let remaining = length - got[0].len();
            let (step, count) = engine.decode_measured(
                &[0, 1],
                &[*got[0].last().unwrap(), *got[1].last().unwrap()],
                &[remaining; 2],
            )?;
            assert_eq!(step[0], step[1]);
            drafts += count;
            accepted += (step[0].len() - 1) * 2;
            for (row, next) in got.iter_mut().zip(step) {
                row.extend(next);
                assert_eq!(row, &expected[..row.len()]);
            }
        }
        Ok(())
    })?;
    assert!(drafts > 0);
    assert_eq!(got[0], expected);
    #[cfg(feature = "paged-context")]
    {
        engine.reclaim(1, false)?;
        assert_eq!(crate::engine::paged_bytes(), limit * 9 * 640 * 2);
        engine.reclaim(0, true)?;
        assert_eq!(start(&mut engine, 0, &ids, ids.len(), length)?, first);
        engine.reclaim(0, false)?;
        assert_eq!(crate::engine::paged_bytes(), 0);
    }
    let mut reply = crate::Reply::after(&ids);
    for &id in &expected {
        reply.push(id, tok.piece(id)?);
    }
    eprintln!(
        "boundary {}",
        serde_json::json!({
            "context": CONTEXT, "limit": limit, "pid": std::process::id(),
            "prompt_tokens": ids.len(), "sessions": got.len(), "ids": expected,
            "drafts": drafts, "accepted": accepted, "answer": reply.text
        })
    );
    // EOS is masked for the boundary exercise. Allow trailing prose but
    // require the first answer to give the complete code.
    assert!(recovered(&reply.text, "BLUE-48217"));
    Ok(())
}

fn start(
    engine: &mut Engine,
    slot: usize,
    ids: &[u32],
    from: usize,
    minimum: usize,
) -> Result<u32> {
    let mut offset = from;
    loop {
        if let Some(first) = engine.prefill_part(
            slot,
            ids,
            Decoding::greedy(minimum),
            offset,
            from > 0 && offset == from,
            &mut [],
        )? {
            assert_eq!(crate::scheduler::prefill_end(offset, ids.len()), ids.len());
            return Ok(first);
        }
        offset = crate::scheduler::prefill_end(offset, ids.len());
        assert!(offset < ids.len());
    }
}

// Recreate the two cold prefill prompts from tests/performance.py. The log
// checker hashes these IDs and compares them with the HTTP reference.
fn tide_prompts(tok: &Tekken) -> Result<[Vec<u32>; 2]> {
    tide_inputs(tok, [4096, 32768])
}

fn tide_inputs<const N: usize>(tok: &Tekken, sizes: [usize; N]) -> Result<[Vec<u32>; N]> {
    use std::fmt::Write;
    let mut text = String::new();
    for day in 1..=256 {
        for (hour, wind) in [(0, "east"), (6, "south"), (12, "west"), (18, "north")] {
            let height = 120 + (day * 13 + hour * 19) % 204;
            let speed = 3 + (day + hour) % 23;
            writeln!(
                text,
                "Day {day}, {hour:02}:00: The tide gauge at West Pier reads {height} cm. Wind from the {wind} at {speed} knots."
            )?;
        }
    }
    let mut filler = vec![];
    tok.encode(&text, &mut filler)?;
    let mut tail = vec![];
    tok.encode(
        "\nWrite a detailed explanation of the causes of tides.",
        &mut tail,
    )?;
    tail.extend([4, 34, 35]);
    Ok(sizes.map(|size| {
        let mut ids = vec![1, 3];
        ids.extend(filler.iter().cycle().take(size - 2 - tail.len()));
        ids.extend_from_slice(&tail);
        assert_eq!(ids.len(), size);
        ids
    }))
}

#[test]
#[ignore = "set TEKKEN_JSON for the offline prompt identity check"]
fn grouped_prompt_ids() -> Result<()> {
    let tok = Tekken::load(&PathBuf::from(std::env::var_os("TEKKEN_JSON").unwrap()))?;
    for ids in tide_prompts(&tok)? {
        eprintln!("tide {}", serde_json::to_string(&ids)?);
    }
    Ok(())
}

fn suffix_prompts(tok: &Tekken) -> Result<[Vec<u32>; 2]> {
    let mut filler = vec![];
    tok.encode(
        &"The tide rises and falls. The shore is quiet. ".repeat(128),
        &mut filler,
    )?;
    let mut tail = vec![];
    tok.encode(
        "\nWrite a detailed explanation of the causes of tides.",
        &mut tail,
    )?;
    tail.extend([4, 34, 35]);
    let mut repeated = vec![1, 3];
    repeated.extend(filler.iter().cycle().take(500_000 - 2 - tail.len()));
    repeated.extend(tail);
    let [_, varied] = tide_prompts(tok)?;
    Ok([varied, repeated])
}

#[test]
#[ignore = "set TEKKEN_JSON to compare the two prompt digests offline"]
fn suffix_prompt_ids() -> Result<()> {
    let tok = Tekken::load(&PathBuf::from(std::env::var_os("TEKKEN_JSON").unwrap()))?;
    for (n, ids) in [32768, 500000].into_iter().zip(suffix_prompts(&tok)?) {
        assert_eq!(ids.len(), n);
        assert_eq!(&ids[..2], &[1, 3]);
        assert_eq!(&ids[n - 3..], &[4, 34, 35]);
        eprintln!("suffix_input {}", serde_json::to_string(&ids)?);
    }
    Ok(())
}

#[test]
#[ignore = "isolated 512K GB10 only; full checkpoint and a 500K prefill"]
fn gpu_suffix_history() -> Result<()> {
    anyhow::ensure!(
        std::env::var("NANO_ISOLATED_GPU").as_deref() == Ok("1"),
        "require isolated GPU"
    );
    anyhow::ensure!(crate::CONTEXT == 524_288, "require 512K profile");
    let root = PathBuf::from(std::env::var_os("NANO_TEST_DIR").unwrap());
    let tok = Tekken::load(&root.join("tekken.json"))?;
    let prompts = suffix_prompts(&tok)?;
    let mut engine = Engine::load_reserved(&Plan::load(&root)?, 1)?;
    const LIMIT: usize = 64;
    for prompt in prompts {
        let length = prompt.len();
        engine.set_suffix_trial(false)?;
        eprintln!("suffix_input {}", serde_json::to_string(&prompt)?);
        let cold = start(&mut engine, 0, &prompt, 0, LIMIT)?;
        let logits = engine.prefill_logits()?;
        assert!(logits.iter().all(|v| f32::from_bits(*v).is_finite()));
        let mut baseline = None;
        for series in 0..2 {
            for run in 0..=5 {
                for index in 0..2 {
                    let parallel = (series + run + index) % 2 == 1;
                    // Rebuild and upload draft graphs and restore the exact prefix
                    // before measuring the 63 inter-token intervals.
                    engine.set_suffix_trial(parallel)?;
                    let first = start(&mut engine, 0, &prompt, length, LIMIT)?;
                    assert_eq!(first, cold);
                    assert!(engine.prefill_logits()? == logits);
                    let mut ids = vec![first];
                    let mut trace = vec![];
                    let begin = Instant::now();
                    while ids.len() < LIMIT {
                        let (batch, proposed) = engine.decode_measured(
                            &[0],
                            &[*ids.last().unwrap()],
                            &[LIMIT - ids.len()],
                        )?;
                        let accepted = batch[0].len() - 1;
                        trace.push([proposed, accepted]);
                        ids.extend_from_slice(&batch[0]);
                    }
                    let seconds = begin.elapsed().as_secs_f64();
                    assert_eq!(ids.len(), LIMIT);
                    assert!(!ids.contains(&2));
                    if let Some((saved, history)) = &baseline {
                        assert_eq!(&ids, saved);
                        assert_eq!(&trace, history);
                    } else {
                        assert!(!parallel);
                        baseline = Some((ids.clone(), trace.clone()));
                    }
                    let mut bytes = vec![];
                    for &id in &ids {
                        bytes.extend_from_slice(tok.piece(id)?);
                    }
                    eprintln!(
                        "suffix_run {}",
                        serde_json::json!({
                            "length":length,"series":series,"run":run,"parallel":parallel,
                            "ids":ids,"trace":trace,"seconds":seconds,"text":String::from_utf8(bytes)?
                        })
                    );
                }
            }
        }
    }
    Ok(())
}

// A single checkpoint load covers the two prefill lengths, all three ordinary
// sampling workloads, and a final return to the original graph set.
pub(crate) fn compare_gb10(
    engine: &mut Engine,
    tok: &Tekken,
    reference: &serde_json::Value,
) -> Result<()> {
    let mut cases = vec![];
    for (name, ids) in ["prefill_4k", "prefill_32k"]
        .into_iter()
        .zip(tide_prompts(tok)?)
    {
        cases.push((name, ids, Decoding::greedy(8)));
    }
    for (i, name) in ["decode", "code", "prose"].into_iter().enumerate() {
        let spec = &reference["settings"]["workloads"][name];
        let text = spec["options"]["messages"][0]["content"].as_str().unwrap();
        let mut ids = tok.chat(text)?;
        ids.extend([34, 35]);
        let mut options = Decoding::new(
            Some(0.7),
            Some(742 + i as i64),
            (i > 0).then_some(40),
            (i > 0).then_some(0.9),
        )?;
        options.min_tokens = 128;
        cases.push((name, ids, options));
    }
    let mut baseline = vec![None; cases.len()];
    for (setting, combined, shared_int4, gb10_pipeline, gb10_fusion, gb10_projections) in [
        ("default", false, false, false, false, false),
        ("pipeline", false, false, true, false, false),
        ("gb10", true, false, false, false, false),
        ("gb10-int4", true, true, false, false, false),
        ("throughput", true, true, true, false, false),
        ("throughput-fused", true, true, true, true, false),
        ("throughput-projected", true, true, true, true, true),
        ("throughput-joined", true, true, true, true, true),
        ("throughput-attention", true, true, true, true, true),
        ("decode-attention", false, false, false, false, false),
        ("first-pair", false, false, false, false, false),
        ("projections", false, false, false, false, true),
        ("fusion", false, false, false, true, false),
        ("restored", false, false, false, false, false),
    ] {
        let join = matches!(
            setting,
            "first-pair" | "throughput-joined" | "throughput-attention"
        );
        engine.set_trials(crate::Tuning {
            fast_top_k: combined,
            fused_prefill: combined,
            native_expert: combined,
            gb10_kernels: combined,
            shared_int4,
            gb10_pipeline,
            gb10_fusion,
            gb10_projections,
            gb10_decode_attention: matches!(setting, "decode-attention" | "throughput-attention"),
            ..Default::default()
        })?;
        for (i, (name, prompt, options)) in cases.iter().enumerate() {
            let control = &reference["warmup"][name];
            assert_eq!(control["usage"]["prompt_tokens"], prompt.len());
            let mut offset = 0;
            let first = loop {
                let end = crate::scheduler::prefill_boundary(
                    offset,
                    prompt.len(),
                    join,
                    gb10_fusion && offset != 0,
                );
                if let Some(id) =
                    engine.prefill_segment(0, prompt, *options, offset..end, false, &mut [])?
                {
                    assert_eq!(end, prompt.len());
                    break id;
                }
                offset = end;
                assert!(offset < prompt.len());
            };
            let logits = engine.prefill_logits()?;
            assert!(logits.iter().all(|v| f32::from_bits(*v).is_finite()));
            let mut ids = vec![first];
            let (mut drafted, mut accepted) = (0, 0);
            while ids.len() < options.min_tokens {
                let (batch, proposed) = engine.decode_measured(
                    &[0],
                    &[*ids.last().unwrap()],
                    &[options.min_tokens - ids.len()],
                )?;
                drafted += proposed;
                accepted += batch[0].len() - 1;
                ids.extend_from_slice(&batch[0]);
            }
            assert_eq!(control["metrics"]["proposed"], drafted);
            assert_eq!(control["metrics"]["accepted"], accepted);
            assert_eq!(ids.len(), options.min_tokens);
            assert!(!ids.contains(&2));
            let mut bytes = vec![];
            for &id in &ids {
                bytes.extend_from_slice(tok.piece(id)?);
            }
            assert_eq!(control["text"], String::from_utf8(bytes)?);
            if let Some((expected, saved)) = &baseline[i] {
                assert_eq!(&ids, expected, "{setting} {name} token mismatch");
                assert!(&logits == saved, "{setting} {name} FP32 logits mismatch");
            } else {
                assert_eq!(setting, "default");
                eprintln!("input {}", serde_json::json!({"case":name,"ids":prompt}));
                baseline[i] = Some((ids.clone(), logits));
            }
            eprintln!(
                "gb10 {}",
                serde_json::json!({
                    "case":name, "setting":setting, "ids":ids,
                    "drafted":drafted, "accepted":accepted
                })
            );
            if join && i < 2 {
                let mut expected = Default::default();
                crate::engine::plan_checkpoints(&mut expected, 0, prompt.len());
                assert_eq!(engine.checkpoints(0)?, expected);
                let hit = expected
                    .into_iter()
                    .filter(|x| *x < prompt.len())
                    .max()
                    .unwrap();
                assert_eq!(hit % 4096, 2048);
                engine.clone_prefix(0, 1, hit, prompt.len())?;
                assert_eq!(start(engine, 1, prompt, hit, options.min_tokens)?, first);
                engine.clone_prefix(1, 0, prompt.len(), prompt.len())?;
                assert_eq!(
                    start(engine, 0, prompt, prompt.len(), options.min_tokens)?,
                    first
                );
                assert!(engine.prefill_logits()? == baseline[i].as_ref().unwrap().1);
                eprintln!("midpoint {setting} {name} {hit} cloned and replayed");
            }
        }
    }
    Ok(())
}

#[derive(PartialEq)]
struct PrefillTrace {
    logits: Vec<u32>,
    ids: Vec<u32>,
    drafts: Vec<(usize, usize)>,
}

fn prefill_trace(engine: &mut Engine, slot: usize, first: u32) -> Result<PrefillTrace> {
    let logits = engine.slot_logits(slot)?;
    assert_eq!(logits.len(), 262144);
    assert!(logits.iter().all(|v| f32::from_bits(*v).is_finite()));
    let mut ids = vec![first];
    let mut drafts = vec![];
    while ids.len() < 32 {
        let (batch, proposed) =
            engine.decode_measured(&[slot], &[*ids.last().unwrap()], &[32 - ids.len()])?;
        drafts.push((proposed, batch[0].len()));
        ids.extend_from_slice(&batch[0]);
    }
    assert_eq!(ids.len(), 32);
    assert!(!ids.contains(&2));
    assert!(drafts.iter().any(|&(n, _)| n > 0));
    Ok(PrefillTrace {
        logits,
        ids,
        drafts,
    })
}

#[test]
#[ignore = "requires exclusive GB10 access; loads the entire model"]
fn gpu_prompt_end_resume() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("NANO_TEST_DIR").unwrap());
    let tok = Tekken::load(&root.join("tekken.json"))?;
    let mut engine = Engine::load_reserved(&Plan::load(&root)?, 2)?;
    let prompts = tide_inputs(&tok, [886, 2050, 2053])?;
    for (prompt, prefix) in prompts.iter().zip([883, 2047, 2051]) {
        let cold = start(&mut engine, 0, prompt, 0, 32)?;
        let expected = prefill_trace(&mut engine, 0, cold)?;
        let first = start(&mut engine, 0, &prompt[..prefix], 0, 32)?;
        // Advance the live session past its immutable prompt checkpoint.
        prefill_trace(&mut engine, 0, first)?;
        engine.clone_prefix(0, 1, prefix, prompt.len())?;
        for slot in [0, 1] {
            let first = start(&mut engine, slot, prompt, prefix, 32)?;
            assert!(
                prefill_trace(&mut engine, slot, first)? == expected,
                "logits, tokens or drafts changed at {prefix} in slot {slot}"
            );
            assert_eq!(start(&mut engine, slot, prompt, prompt.len(), 32)?, first);
            assert!(engine.slot_logits(slot)? == expected.logits);
        }
    }
    Ok(())
}

#[test]
#[ignore = "isolated 270K GB10: compare four-window prefill and checkpoint recovery"]
fn gpu_wide_prefill() -> Result<()> {
    anyhow::ensure!(
        crate::CONTEXT == 270336 && std::env::var("NANO_ISOLATED_GPU").as_deref() == Ok("1"),
        "requires isolated 270K GPU"
    );
    let root = PathBuf::from(std::env::var_os("NANO_TEST_DIR").unwrap());
    let tok = Tekken::load(&root.join("tekken.json"))?;
    let [prompt, final_wide, pair] = tide_inputs(&tok, [32768, 20480, 4096])?;
    let mut engine = Engine::load_reserved(&Plan::load(&root)?, 2)?;
    engine.set_trials(crate::Tuning {
        fast_top_k: true,
        fused_prefill: true,
        native_expert: true,
        gb10_kernels: true,
        shared_int4: true,
        gb10_pipeline: true,
        gb10_fusion: true,
        gb10_projections: true,
        gb10_decode_attention: true,
        ..Default::default()
    })?;
    let widths = [4096, 8192, 8192, 4096, 4096, 8192, 8192, 4096];
    compare_wide_prefill(&mut engine, &prompt, &widths)?;
    // At 20K the last pass is wide. Its MTP cache has 8191 pairs, and
    // the replay must use an interior checkpoint from this final pass.
    compare_wide_prefill(&mut engine, &final_wide, &[4096, 8192])?;
    // Both arms use a single pair. Only the candidate saves the midpoint
    // from registers while expert projections are running.
    compare_wide_prefill(&mut engine, &pair, &[4096, 8192])
}

fn compare_wide_prefill(engine: &mut Engine, prompt: &[u32], widths: &[usize]) -> Result<()> {
    let mut expected = Default::default();
    crate::engine::plan_checkpoints(&mut expected, 0, prompt.len());
    let mut control = None;
    for (run, &width) in widths.iter().enumerate() {
        let begin = Instant::now();
        let mut first = None;
        let mut offset = 0;
        let mut blocks = vec![];
        while offset < prompt.len() {
            assert!(first.is_none());
            let end = crate::scheduler::prefill_boundary(
                offset,
                prompt.len(),
                true,
                width == 8192 && offset != 0,
            );
            blocks.push(end - offset);
            let mode = if width == 8192 && end - offset == 4096 {
                PrefillMode::ColdPair
            } else {
                PrefillMode::Standard
            };
            first = engine.prefill_input(
                0,
                (prompt, None),
                Decoding::greedy(32),
                offset..end,
                mode,
                &mut [],
            )?;
            offset = end;
        }
        let elapsed = begin.elapsed().as_secs_f64();
        assert_eq!(engine.checkpoints(0)?, expected);
        let actual = prefill_trace(engine, 0, first.unwrap())?;
        eprintln!(
            "wide {}",
            serde_json::json!({"length":prompt.len(),"width":width,"blocks":blocks,"run":run,"seconds":elapsed,"ids":actual.ids,"drafts":actual.drafts})
        );
        if width == 8192 {
            let mut hits = expected.into_iter().filter(|&n| n > 0 && n < prompt.len());
            let hit = if prompt.len() == 4096 {
                assert_eq!(blocks, [4096]);
                let hit = hits.next().unwrap();
                assert_eq!(hit, 2048);
                hit
            } else if prompt.len() == 20480 {
                assert_eq!(blocks, [4096, 8192, 8192]);
                let hit = hits.max().unwrap();
                assert!(hit > 12288);
                hit
            } else {
                assert_eq!(blocks, [4096, 8192, 8192, 8192, 4096]);
                hits.nth(run / 2).unwrap()
            };
            let mut edited = prompt.to_vec();
            edited[hit] = if prompt[hit] == 711 { 712 } else { 711 };
            for input in [prompt, &edited] {
                engine.clone_prefix(0, 1, hit, input.len())?;
                let first = start(engine, 1, input, hit, 32)?;
                engine.clone_prefix(1, 0, input.len(), input.len())?;
                assert_eq!(start(engine, 0, input, input.len(), 32)?, first);
                let resumed = prefill_trace(engine, 0, first)?;
                if input == prompt {
                    assert!(resumed == actual, "replayed prefix at {hit}");
                } else {
                    let cold = start(engine, 0, input, 0, 32)?;
                    assert!(
                        resumed == prefill_trace(engine, 0, cold)?,
                        "edited suffix at {hit}"
                    );
                }
            }
            eprintln!("checkpoint {hit}: original and edited suffix logits, IDs and MTP exact");
        }
        if let Some(reference) = &control {
            assert!(
                &actual == reference,
                "logits, tokens or MTP changed at run {run}"
            );
        } else {
            control = Some(actual);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires exclusive GB10 access; loads the entire model"]
fn gpu_grouped_prefill() -> Result<()> {
    anyhow::ensure!(
        std::env::var("NANO_ISOLATED_GPU").as_deref() == Ok("1"),
        "require isolated GPU"
    );
    let variant: i32 = std::env::var("NANO_GROUP_TRIAL")?.parse()?;
    anyhow::ensure!(matches!(variant, 1 | 2 | 5..=9), "invalid prefill grid");
    let root = PathBuf::from(std::env::var_os("NANO_TEST_DIR").unwrap());
    let tok = Tekken::load(&root.join("tekken.json"))?;
    let prompts = tide_prompts(&tok)?;
    let mut engine = Engine::load_reserved(&Plan::load(&root)?, 1)?;
    assert!(engine.set_group_trial(10).is_err());
    let mut baseline = [None, None];
    for prompt in &prompts {
        eprintln!("tide {}", serde_json::to_string(prompt)?);
    }
    let mut settings = [(0, false), (0, true), (variant, false), (variant, true)];
    for series in 0..2 {
        for run in 0..=5 {
            for &(grid, fused) in &settings {
                engine.set_trials(crate::Tuning {
                    fused_prefill: fused,
                    ..Default::default()
                })?;
                engine.set_group_trial(grid)?;
                for (i, prompt) in prompts.iter().enumerate() {
                    let begin = Instant::now();
                    let first = start(&mut engine, 0, prompt, 0, 8)?;
                    let elapsed = begin.elapsed().as_secs_f64();
                    // Copy after stopping the clock, before the next decode
                    // overwrites the scores. Compare the raw FP32 bits.
                    let logits = engine.prefill_logits()?;
                    assert!(logits.iter().all(|v| f32::from_bits(*v).is_finite()));
                    let mut ids = vec![first];
                    while ids.len() < 8 {
                        let batch =
                            engine.decode_batch(&[0], &[*ids.last().unwrap()], &[8 - ids.len()])?;
                        ids.extend_from_slice(&batch[0]);
                    }
                    assert_eq!(ids.len(), 8);
                    assert!(!ids.contains(&2));
                    if let Some((saved, expected)) = &baseline[i] {
                        assert!(
                            saved == &logits,
                            "prefill logits differ: grid={grid} fused={fused}"
                        );
                        assert_eq!(expected, &ids, "grid={grid} fused={fused}");
                    } else {
                        assert_eq!((grid, fused), (0, false));
                        baseline[i] = Some((logits, ids.clone()));
                    }
                    let mut bytes = vec![];
                    for &id in &ids {
                        bytes.extend_from_slice(tok.piece(id)?);
                    }
                    eprintln!(
                        "prefill {}",
                        serde_json::json!({
                            "series":series,"run":run,"variant":grid,"fused":fused,
                            "prompt":prompt.len(),"seconds":elapsed,"ids":ids,
                            "text":String::from_utf8(bytes)?
                        })
                    );
                }
            }
        }
        settings.reverse();
    }
    Ok(())
}

// Repeat and edit a file: long copies, and matches that end inside a batch of seven.
#[test]
#[ignore = "requires exclusive GB10 access; loads the entire model"]
fn gpu_copied_drafts() -> Result<()> {
    anyhow::ensure!(
        std::env::var("NANO_ISOLATED_GPU").as_deref() == Ok("1"),
        "require isolated GPU"
    );
    let root = PathBuf::from(std::env::var_os("NANO_TEST_DIR").unwrap());
    let tok = Tekken::load(&root.join("tekken.json"))?;
    let mut engine = Engine::load_reserved(&Plan::load(&root)?, 2)?;
    let file: String = [
        "copper", "garden", "window", "silver", "bridge", "candle", "forest", "marble", "rocket",
        "saddle", "timber", "velvet",
    ]
    .iter()
    .enumerate()
    .map(|(i, name)| {
        let port = i * 37 % 101;
        format!("    {name} = read_sensor(\"{name}\", port={port}, unit=\"celsius\", retries=3)\n")
    })
    .collect();
    let length = 256;
    let (mut full, mut late) = (0, 0);
    for task in [
        "Repeat this code exactly, without any comment",
        "Repeat this code, but with retries=5 on every line, without any comment",
    ] {
        let mut ids = tok.chat(&format!("{task}:\n\n{file}"))?;
        ids.extend([34, 35]);
        let expected = reference(&mut engine, &ids, length)?;
        let mut got = vec![start(&mut engine, 0, &ids, 0, length)?];
        while got.len() < length {
            let (batch, proposed) =
                engine.decode_measured(&[0], &[*got.last().unwrap()], &[length - got.len()])?;
            let accepted = batch[0].len() - 1;
            if proposed == crate::engine::VERIFY - 1 {
                full += 1;
                late += usize::from((3..proposed).contains(&accepted));
            }
            got.extend_from_slice(&batch[0]);
        }
        assert_eq!(got, expected, "{task}");
    }
    eprintln!("{full} steps with seven copied drafts, {late} rejected after the third");
    assert!(full > 0 && late > 0);
    Ok(())
}

#[test]
#[ignore = "loads the full checkpoint on a GB10; run separately"]
fn gpu_sessions() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("NANO_TEST_DIR").expect("NANO_TEST_DIR"));
    let tok = Tekken::load(&root.join("tekken.json"))?;
    let width = crate::server_sessions(None)?;
    let mut engine = Engine::load_reserved(&Plan::load(&root)?, width)?;
    let mut jobs = Vec::new();
    let length = 40;
    for (i, n) in [63, 2067, 2048, 2019, 87, 6147, 127, 114]
        .into_iter()
        .enumerate()
    {
        let mut ids = tok.chat(&format!(
            "Write Python code to compute the sum of all multiples of {} below 10000.",
            i + 2
        ))?;
        ids.extend([34, 35]);
        ids.splice(
            14..14,
            (0..n - ids.len()).map(|j| 1120 + ((i + j) % 17) as u32),
        );
        assert_eq!(ids.len(), n);
        let expected = reference(&mut engine, &ids, length)?;
        jobs.push((ids, expected));
    }
    let mut got = vec![Vec::new(); width];
    for (slot, (ids, expected)) in jobs.iter().take(width).enumerate() {
        let first = start(&mut engine, slot, ids, 0, length)?;
        assert_eq!(first, expected[0]);
        got[slot].push(first);
    }
    // Alternate singleton and mixed steps, including the primary workspace
    // parked outside the active set, DSA at 2049, and every batch width.
    let mut total = width;
    engine.pair_limit(4)?;
    let mut accepted = [0; 5];
    let mut rejected = [0; 5];
    for step in 0.. {
        let mut slots: Vec<_> = (0..width)
            .map(|j| (j + step * 3) % width)
            .filter(|&i| got[i].len() < length)
            .take([8, 1, 7, 6, 5, 4, 3, 2][step % 8])
            .collect();
        if slots.is_empty() {
            break;
        }
        if step % 2 == 0 {
            slots.reverse();
        }
        let tokens: Vec<_> = slots.iter().map(|&i| *got[i].last().unwrap()).collect();
        let budgets: Vec<_> = slots.iter().map(|&i| length - got[i].len()).collect();
        let groups = engine.decode_batch(&slots, &tokens, &budgets)?;
        for (&slot, ids) in slots.iter().zip(groups) {
            if (2..=4).contains(&slots.len()) && budgets.iter().all(|n| *n > 1) {
                if ids.len() == 2 {
                    accepted[slots.len()] += 1;
                } else {
                    rejected[slots.len()] += 1;
                }
            }
            let first = got[slot].len();
            assert_eq!(
                ids,
                jobs[slot].1[first..first + ids.len()],
                "step {step} slot {slot} offset {first}"
            );
            total += ids.len();
            got[slot].extend(ids);
        }
    }
    assert_eq!(total, width * length);
    eprintln!("paired drafts accepted={accepted:?} rejected={rejected:?}");
    assert!(
        accepted[2..=width.min(4)].iter().all(|&v| v > 0) && rejected.iter().sum::<usize>() > 0
    );
    eprintln!("{total} greedy IDs equal across changing batches");
    for (slot, (ids, expected)) in jobs.iter().take(width).enumerate() {
        let now = Instant::now();
        let mut first = start(&mut engine, slot, ids, ids.len(), length)?;
        eprintln!("{} IDs restored in {:?}", ids.len(), now.elapsed());
        assert_eq!(first, expected[0]);
        let mut offset = 1;
        while offset < length {
            let next = engine
                .decode_batch(&[slot], &[first], &[length - offset])?
                .pop()
                .unwrap();
            assert_eq!(
                next,
                expected[offset..offset + next.len()],
                "cache slot {slot} offset {offset}"
            );
            first = *next.last().unwrap();
            offset += next.len();
        }
    }
    // Scores straddling a chunk boundary must survive other prefills.
    let ids = &jobs[5].0;
    let mut full = vec![0.; ids.len()];
    let target = engine.prefill(ids, Mode::Fp4q8, Decoding::default(), &mut full)?;
    let mut split = vec![f32::NAN; ids.len()];
    for offset in [0, 2048, 6144] {
        let part = engine.prefill_part(1, ids, Decoding::default(), offset, false, &mut split)?;
        assert_eq!(part, (offset == 6144).then_some(target));
        start(&mut engine, 0, &jobs[3].0, 0, 1)?;
    }
    assert_eq!(split, full);
    // Discard the tail, extend past the original allocation and rebuild
    // the MTP pair that crosses the saved boundary.
    let mut extended = ids[..6144].to_vec();
    extended.resize(16401, 1234);
    extended.extend_from_slice(&jobs[0].0);
    let expected = reference(&mut engine, &extended, 10)?;
    let mut actual = vec![start(&mut engine, 1, &extended, 6144, 10)?];
    while actual.len() < 10 {
        let next = engine.decode_batch(&[1], &[*actual.last().unwrap()], &[10 - actual.len()])?;
        actual.extend_from_slice(&next[0]);
    }
    assert_eq!(actual, expected);
    eprintln!("Exact replay, interleaved scores and partial replay after growth passed");
    Ok(())
}

#[test]
#[ignore = "GB10 only: compare speculative sizes and unpaired batches"]
fn gpu_rates() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("NANO_TEST_DIR").expect("NANO_TEST_DIR"));
    let tok = Tekken::load(&root.join("tekken.json"))?;
    let mut engine = Engine::load_reserved(&Plan::load(&root)?, crate::server_sessions(None)?)?;
    let prompts = [
        "Describe the seasons in a mountain valley in southern France in detail.",
        "Implement a binary search tree with insert and delete in Rust.",
        "Give me a JSON array with 40 different cities and their coordinates.",
        "Explain how the atmosphere of a planet affects the possibility of life.",
        "Write a dialogue in Italian about Fibonacci sequences.",
        "Show me how to implement a polynomial solver in Python.",
        "List 35 materials that may be used for building a house.",
        "Write a poem with 25 lines about red and yellow flowers.",
    ];
    let inputs = prompts
        .iter()
        .map(|p| tok.chat(p))
        .collect::<Result<Vec<_>>>()?;
    for n in validation_widths() {
        let slots = (0..n).collect::<Vec<_>>();
        let mut reference = Vec::new();
        for &limit in if (2..=4).contains(&n) {
            &[0, 4][..]
        } else {
            &[0][..]
        } {
            engine.pair_limit(limit)?;
            let mut ids = Vec::new();
            for (i, p) in inputs[..n].iter().enumerate() {
                ids.push(vec![start(&mut engine, i, p, 0, 180)?]);
            }
            let mut now = Instant::now();
            let mut total = 0;
            let mut warming = true;
            while ids.iter().any(|v| v.len() < 96) {
                let tokens = ids.iter().map(|v| *v.last().unwrap()).collect::<Vec<_>>();
                let next = engine.decode_batch(&slots, &tokens, &vec![32; n])?;
                for (v, group) in ids.iter_mut().zip(next) {
                    total += group.len();
                    v.extend(group);
                }
                if warming && ids.iter().all(|v| v.len() >= 6) {
                    now = Instant::now();
                    total = 0;
                    warming = false;
                }
            }
            let rate = total as f64 / now.elapsed().as_secs_f64();
            eprintln!("width={n} pair_limit={limit} aggregate={rate:.2} tok/s");
            for v in &mut ids {
                v.truncate(96);
            }
            if limit == 0 {
                reference = ids;
            } else {
                assert_eq!(ids, reference);
            }
        }
    }
    Ok(())
}

// Prefill with passes of step tokens, or the scheduler's own if step is zero. Return the
// logits of the first token and 48 greedy token IDs. Joined cold pairs need the GB10 switches.
fn prefill_passes(
    engine: &mut Engine,
    ids: &[u32],
    from: usize,
    step: usize,
    gb10: bool,
) -> Result<(Vec<u32>, Vec<u32>)> {
    let (mut at, mut token) = (from, None);
    while at < ids.len() {
        let end = if step == 0 || from > 0 {
            crate::scheduler::prefill_end(at, ids.len())
        } else {
            (at + step).min(ids.len())
        };
        let mode = if from > 0 && at == from {
            PrefillMode::Resume
        } else if step == 4096 && gb10 && crate::CONTEXT == 270336 {
            PrefillMode::ColdPair
        } else {
            PrefillMode::Standard
        };
        let options = Decoding::default();
        token = engine.prefill_input(1, (ids, None), options, at..end, mode, &mut [])?;
        at = end;
    }
    let logits = engine.slot_logits(1)?;
    let mut out = vec![token.unwrap()];
    while out.len() < 48 {
        let step = engine.decode_batch(&[1], &out[out.len() - 1..], &[48 - out.len()])?;
        out.extend(step.into_iter().flatten());
    }
    Ok((logits, out))
}

// The largest pass is 8192 rows in the 270K profile and 4096 in the others.
fn pass_sizes() -> &'static [usize] {
    if crate::CONTEXT == 270336 {
        &[8192, 4096, 0]
    } else {
        &[4096, 0]
    }
}

// Without the precision switches, prefill and decode must stay as they were before
// NANO_PRECISE_PREFILL and NANO_Q8_DECODE. The digests come from this same test on
// commit 6eea08b, with the pinned checkpoint, driver 580.178.04 and CUDA 13.0.
#[test]
#[ignore = "exclusive GB10 only: set NANO_TEST_DIR"]
fn gpu_default_prefill() -> Result<()> {
    use sha2::{Digest, Sha256};
    assert_eq!(
        crate::tuning(),
        crate::Tuning::default(),
        "run this test on its own"
    );
    let root = PathBuf::from(std::env::var_os("NANO_TEST_DIR").expect("NANO_TEST_DIR"));
    let tok = Tekken::load(&root.join("tekken.json"))?;
    let [ids] = tide_inputs(&tok, [16384])?;
    let mut engine = Engine::load_reserved(&Plan::load(&root)?, 2)?;
    assert_eq!(engine.variant(), 15);
    let mut wrong = 0;
    for (name, fused, all) in [
        ("off", false, false),
        ("fused", true, false),
        ("all", true, true),
    ] {
        engine.set_trials(crate::Tuning {
            fused_prefill: fused,
            native_expert: all,
            gb10_kernels: all,
            shared_int4: all,
            gb10_pipeline: all,
            gb10_fusion: all,
            gb10_projections: all,
            gb10_decode_attention: all,
            ..Default::default()
        })?;
        for &step in pass_sizes() {
            if step == 8192 && !all {
                continue; // these passes need NANO_GB10_FUSION
            }
            let (logits, tokens) = prefill_passes(&mut engine, &ids, 0, step, all)?;
            let digest = |values: &[u32]| {
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                let hash = Sha256::digest(&bytes);
                hash[..8]
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            };
            let actual = (digest(&logits), digest(&tokens));
            eprintln!("switches={name} step={step} {actual:?}");
            wrong += usize::from((actual.0.as_str(), actual.1.as_str()) != BASE_PREFILL);
        }
    }
    assert_eq!(wrong, 0, "default prefill or decode changed");
    Ok(())
}
const BASE_PREFILL: (&str, &str) = ("37dcf5cf288a1178", "9a79bec43789e4af");

// The tests of precise prompts use the other operands with NANO_NATIVE_MX8=1.
fn native_mx8() -> bool {
    std::env::var("NANO_NATIVE_MX8").as_deref() == Ok("1")
}

// NANO_PRECISE_PREFILL must give the same rows for every pass size, with or
// without the GB10 switches, and from a checkpoint.
#[test]
#[ignore = "exclusive GB10 only: set NANO_TEST_DIR"]
fn gpu_precise_prefill() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("NANO_TEST_DIR").expect("NANO_TEST_DIR"));
    let tok = Tekken::load(&root.join("tekken.json"))?;
    let mut ids = vec![1];
    tok.encode(include_str!("scheduler.rs"), &mut ids)?;
    ids.truncate(16384);
    assert_eq!(ids.len(), 16384);
    let settings = |all: bool| crate::Tuning {
        precise_prefill: true,
        native_mx8: native_mx8(),
        fused_prefill: all,
        native_expert: all,
        gb10_kernels: all,
        shared_int4: all,
        gb10_pipeline: all,
        gb10_fusion: all,
        gb10_projections: all,
        gb10_decode_attention: all,
        ..Default::default()
    };
    crate::TUNING
        .set(settings(true))
        .expect("run this test on its own");
    let mut engine = Engine::load_reserved(&Plan::load(&root)?, 2)?;
    let first = pass_sizes()[0];
    let expected = prefill_passes(&mut engine, &ids, 0, first, true)?;
    for &step in &pass_sizes()[1..] {
        assert!(
            prefill_passes(&mut engine, &ids, 0, step, true)? == expected,
            "step {step}"
        );
    }
    // Share the first two windows, then resume with a different suffix.
    let mut other = ids[..4096].to_vec();
    other.extend(ids[9000..12001].iter().rev());
    let cold = prefill_passes(&mut engine, &other, 0, 0, true)?;
    prefill_passes(&mut engine, &ids[..6000], 0, 0, true)?;
    assert!(
        prefill_passes(&mut engine, &other, 4096, 0, true)? == cold,
        "resumed"
    );

    engine.set_trials(settings(false))?;
    assert!(
        prefill_passes(&mut engine, &ids, 0, 0, false)? == expected,
        "without GB10 switches"
    );
    engine.set_trials(settings(true))?;
    // The switch must change the prompt path. gpu_default_prefill checks the path without it.
    engine.set_precise(0)?;
    assert!(prefill_passes(&mut engine, &ids, 0, first, true)?.0 != expected.0);
    Ok(())
}

// A pass that takes the final partial window must leave the same logits, drafts
// and checkpoints as the original steps without any GB10 switch. NANO_NATIVE_MX8
// selects other prompt operands, so run this test once with it and once without.
#[test]
#[ignore = "isolated 270K GB10: compare joined final windows with the original steps"]
fn gpu_joined_tail() -> Result<()> {
    anyhow::ensure!(
        crate::CONTEXT == 270336 && std::env::var("NANO_ISOLATED_GPU").as_deref() == Ok("1"),
        "requires isolated 270K GPU"
    );
    let root = PathBuf::from(std::env::var_os("NANO_TEST_DIR").unwrap());
    let tok = Tekken::load(&root.join("tekken.json"))?;
    let mut ids = vec![1];
    tok.encode(include_str!("scheduler.rs"), &mut ids)?;
    assert!(ids.len() > 24000);
    let settings = |precise: bool, all: bool| crate::Tuning {
        precise_prefill: precise,
        native_mx8: native_mx8(),
        fused_prefill: all,
        native_expert: all,
        gb10_kernels: all,
        shared_int4: all,
        gb10_pipeline: all,
        gb10_fusion: all,
        gb10_projections: all,
        gb10_decode_attention: all,
        ..Default::default()
    };
    crate::TUNING
        .set(settings(true, true))
        .expect("run this test on its own");
    let mut engine = Engine::load_reserved(&Plan::load(&root)?, 2)?;
    // Joined passes from an offset, resuming when it is not zero.
    let joined = |engine: &mut Engine, slot: usize, prompt: &[u32], from: usize| {
        let mut offset = from;
        let mut blocks = vec![];
        loop {
            let end = crate::scheduler::prefill_boundary(offset, prompt.len(), true, true);
            blocks.push(end - offset);
            let mode = if offset == from && from > 0 {
                PrefillMode::Resume
            } else {
                PrefillMode::Standard
            };
            let options = Decoding::greedy(32);
            let input = (prompt, None);
            let first = engine.prefill_input(slot, input, options, offset..end, mode, &mut [])?;
            if let Some(id) = first {
                return anyhow::Ok((id, blocks));
            }
            offset = end;
        }
    };
    let mut wrong = vec![];
    for precise in [true, false] {
        // Odd and even tails with one, two and three boundaries. Short tails are
        // the ones that once selected another cuBLAS reduction.
        for n in [2049, 3001, 4097, 5635, 6144, 8190, 12003, 23457] {
            let prompt = &ids[..n];
            engine.set_trials(settings(precise, false))?;
            engine.set_precise(if precise { 59 } else { 0 })?;
            let first = start(&mut engine, 0, prompt, 0, 32)?;
            let expected = prefill_trace(&mut engine, 0, first)?;
            engine.set_trials(settings(precise, true))?;
            engine.set_precise(if precise { 59 } else { 0 })?;
            let (first, blocks) = joined(&mut engine, 0, prompt, 0)?;
            let mut same = vec![prefill_trace(&mut engine, 0, first)? == expected];
            // Every checkpoint this pass saved must continue to the same place.
            let mut hits = engine.checkpoints(0)?.to_vec();
            hits.retain(|&hit| hit > 0 && hit < n && hit % 2048 == 0);
            hits.sort_unstable();
            hits.dedup();
            for &hit in &hits {
                engine.clone_prefix(0, 1, hit, n)?;
                let first = start(&mut engine, 1, prompt, hit, 32)?;
                same.push(prefill_trace(&mut engine, 1, first)? == expected);
                engine.clone_prefix(0, 1, hit, n)?;
                let (first, _) = joined(&mut engine, 1, prompt, hit)?;
                same.push(prefill_trace(&mut engine, 1, first)? == expected);
            }
            eprintln!("joined precise={precise} n={n} blocks={blocks:?} hits={hits:?} {same:?}");
            if same.contains(&false) {
                wrong.push((precise, n));
            }
        }
    }
    // The same from the end of an earlier prompt, inside a window.
    for precise in [true, false] {
        for (hit, n) in [
            (4099, 6145),
            (5635, 6700),
            (6136, 6150),
            (6001, 8191),
            (9000, 12288),
            (10239, 12289),
            (11111, 14337),
            (12003, 18432),
            (22528 - 1911, 22528 + 137),
            (20483, 22528 + 6144),
        ] {
            let prompt = &ids[..n];
            let modes = |engine: &mut Engine, all: bool| -> Result<()> {
                engine.set_trials(settings(precise, all))?;
                engine.set_precise(if precise { 59 } else { 0 })
            };
            modes(&mut engine, true)?;
            let (first, _) = joined(&mut engine, 0, &ids[..hit], 0)?;
            prefill_trace(&mut engine, 0, first)?;
            modes(&mut engine, false)?;
            engine.clone_prefix(0, 1, hit, n)?;
            let first = start(&mut engine, 1, prompt, hit, 32)?;
            let expected = prefill_trace(&mut engine, 1, first)?;
            let banks = engine.checkpoints(1)?.to_vec();
            modes(&mut engine, true)?;
            engine.clone_prefix(0, 1, hit, n)?;
            let (first, blocks) = joined(&mut engine, 1, prompt, hit)?;
            let mut same = vec![prefill_trace(&mut engine, 1, first)? == expected];
            same.push(engine.checkpoints(1)?.to_vec() == banks);
            let mut hits = banks;
            hits.retain(|&at| at > hit && at < n && at % 2048 == 0);
            hits.sort_unstable();
            hits.dedup();
            for &at in &hits {
                engine.clone_prefix(1, 0, at, n)?;
                let (first, _) = joined(&mut engine, 0, prompt, at)?;
                same.push(prefill_trace(&mut engine, 0, first)? == expected);
            }
            eprintln!(
                "resumed precise={precise} {hit}..{n} blocks={blocks:?} hits={hits:?} {same:?}"
            );
            if same.contains(&false) {
                wrong.push((precise, n));
            }
        }
    }
    assert!(wrong.is_empty(), "changed results: {wrong:?}");
    Ok(())
}
