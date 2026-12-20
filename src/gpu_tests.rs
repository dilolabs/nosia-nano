use crate::{
    engine::{Decoding, Engine, Mode},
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
    assert_eq!(
        crate::engine::paged_bytes(),
        2 * crate::engine::kv_cache_bytes(limit, crate::tuning().kv_nvfp4)
    );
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
        assert_eq!(
            crate::engine::paged_bytes(),
            crate::engine::kv_cache_bytes(limit, crate::tuning().kv_nvfp4)
        );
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
    Ok([4096, 32768].map(|size| {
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
                let end = crate::scheduler::prefill_boundary(offset, prompt.len(), join, false);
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

fn unaligned_prompt(tok: &Tekken, length: usize) -> Result<Vec<u32>> {
    let mut ids = vec![1, 3];
    let mut filler = Vec::new();
    tok.encode(
        "The tide rises and falls. The shore is quiet. ",
        &mut filler,
    )?;
    anyhow::ensure!(filler.len() > 1, "short filler");
    let tail = [4, 34, 35];
    anyhow::ensure!(length > ids.len() + tail.len(), "short prompt");
    while ids.len() < length - tail.len() {
        let take = (length - tail.len() - ids.len()).min(filler.len());
        ids.extend_from_slice(&filler[..take]);
    }
    ids.extend(tail);
    anyhow::ensure!(ids.len() == length, "wrong prompt length");
    Ok(ids)
}

fn decoded_tokens(engine: &mut Engine, slot: usize, first: u32, count: usize) -> Result<Vec<u32>> {
    let mut ids = vec![first];
    while ids.len() < count {
        let mut groups =
            engine.decode_batch(&[slot], &[*ids.last().unwrap()], &[count - ids.len()])?;
        anyhow::ensure!(groups.len() == 1 && !groups[0].is_empty(), "empty decode");
        ids.extend_from_slice(&groups.pop().unwrap());
    }
    ids.truncate(count);
    Ok(ids)
}

fn logit_top_and_delta(cold: &[u32], warm: &[u32]) -> Result<(usize, usize, f32)> {
    anyhow::ensure!(
        cold.len() == warm.len() && !cold.is_empty(),
        "logit shape mismatch"
    );
    let mut cold_top = (0, f32::NEG_INFINITY);
    let mut warm_top = (0, f32::NEG_INFINITY);
    let mut max_delta = 0f32;
    for (i, (&a, &b)) in cold.iter().zip(warm).enumerate() {
        let x = f32::from_bits(a);
        let y = f32::from_bits(b);
        anyhow::ensure!(x.is_finite() && y.is_finite(), "non-finite logits");
        if x > cold_top.1 {
            cold_top = (i, x);
        }
        if y > warm_top.1 {
            warm_top = (i, y);
        }
        max_delta = max_delta.max((x - y).abs());
    }
    Ok((cold_top.0, warm_top.0, max_delta))
}

// Unaligned prompt-end checkpoint contract with the real model:
// - Aligned 2048->2051 control matches one-shot cold 2051 tokens and logits.
// - Unaligned 883->886 (dense prefix) and 883->2100 (crossing WINDOW=2048)
//   match identically across peer, warm (after decoding past 883), and
//   cross-slot fork at the kept boundary, while reporting one-shot cold
//   separately because changing prefill chunk width shifts cuBLAS/NVFP4 GEMM
//   shapes (docs/knowledge/memory/partial-reuse.md; ds4_ds41_kvreuse.inc:16-21).
// - Wrong-ID, score, and missing-bank resume checks fail closed; image-patch
//   resume rejection stays covered natively in cuda/test_cache.cu.
#[test]
#[ignore = "requires exclusive GB10 access; loads the entire model"]
fn gpu_unaligned_prompt_end_resume() -> Result<()> {
    anyhow::ensure!(
        std::env::var("NANO_ISOLATED_GPU").as_deref() == Ok("1"),
        "require isolated GPU"
    );
    let root = PathBuf::from(std::env::var_os("NANO_TEST_DIR").expect("NANO_TEST_DIR"));
    let tok = Tekken::load(&root.join("tekken.json"))?;
    let mut engine = Engine::load_reserved(&Plan::load(&root)?, 2)?;
    const TOKENS: usize = 8;

    // Aligned 2048->2051 control must match one-shot cold.
    let aligned_base = unaligned_prompt(&tok, 2048)?;
    let mut aligned_ext = aligned_base.clone();
    aligned_ext.extend([4, 34, 35]);
    let cold_first = start(&mut engine, 0, &aligned_ext, 0, TOKENS)?;
    let cold_logits = engine.prefill_logits()?;
    let cold_tokens = decoded_tokens(&mut engine, 0, cold_first, TOKENS)?;

    start(&mut engine, 0, &aligned_base, 0, TOKENS)?;
    let warm_first = engine
        .prefill_part(
            0,
            &aligned_ext,
            Decoding::greedy(TOKENS),
            2048,
            true,
            &mut [],
        )?
        .ok_or_else(|| anyhow::anyhow!("missing aligned resumed first token"))?;
    let warm_logits = engine.prefill_logits()?;
    let warm_tokens = decoded_tokens(&mut engine, 0, warm_first, TOKENS)?;
    let (cold_top, warm_top, max_delta) = logit_top_and_delta(&cold_logits, &warm_logits)?;
    anyhow::ensure!(cold_top == cold_first as usize, "cold logits top mismatch");
    anyhow::ensure!(warm_top == warm_first as usize, "warm logits top mismatch");
    anyhow::ensure!(
        warm_tokens == cold_tokens,
        "aligned 2048->2051: resumed tokens {:?} != cold {:?}",
        warm_tokens,
        cold_tokens
    );
    eprintln!("aligned 2048->2051: tokens={cold_tokens:?} max_logit_abs_delta={max_delta:e}");

    let base = unaligned_prompt(&tok, 883)?;
    let mut extended = base.clone();
    extended.extend([4, 34, 35]);

    let mut cross_ext = base.clone();
    let mut filler = Vec::new();
    tok.encode(
        "The tide rises and falls. The shore is quiet. ",
        &mut filler,
    )?;
    while cross_ext.len() < 2100 - 3 {
        let take = (2100 - 3 - cross_ext.len()).min(filler.len());
        cross_ext.extend_from_slice(&filler[..take]);
    }
    cross_ext.extend([4, 34, 35]);
    anyhow::ensure!(cross_ext.len() == 2100, "wrong cross-window length");

    for (label, target_ext, check_fail_closed) in [
        ("unaligned 883->886", &extended, true),
        ("unaligned 883->2100", &cross_ext, false),
    ] {
        // One-shot cold control on slot 0 (different chunk width).
        let cold_first = start(&mut engine, 0, target_ext, 0, TOKENS)?;
        let cold_logits = engine.prefill_logits()?;
        let cold_tokens = decoded_tokens(&mut engine, 0, cold_first, TOKENS)?;

        // Peer: resume immediately after cold 883 prefill on slot 0.
        start(&mut engine, 0, &base, 0, TOKENS)?;
        let peer_first = engine
            .prefill_part(0, target_ext, Decoding::greedy(TOKENS), 883, true, &mut [])?
            .ok_or_else(|| anyhow::anyhow!("missing peer first token"))?;
        let peer_logits = engine.prefill_logits()?;
        let peer_tokens = decoded_tokens(&mut engine, 0, peer_first, TOKENS)?;

        // Warm: decode past 883 on slot 0 to dirty live state, then resume at 883.
        let base_first = start(&mut engine, 0, &base, 0, TOKENS)?;
        let _ = decoded_tokens(&mut engine, 0, base_first, TOKENS)?;
        let warm_first = engine
            .prefill_part(0, target_ext, Decoding::greedy(TOKENS), 883, true, &mut [])?
            .ok_or_else(|| anyhow::anyhow!("missing warm first token"))?;
        let warm_logits = engine.prefill_logits()?;
        let warm_tokens = decoded_tokens(&mut engine, 0, warm_first, TOKENS)?;

        // Fork: decode past 883 on slot 1, clone 1 -> 0 so nc_prefill_logits reads slot 0.
        let src_first = start(&mut engine, 1, &base, 0, TOKENS)?;
        let _ = decoded_tokens(&mut engine, 1, src_first, TOKENS)?;
        engine.clone_prefix(1, 0, 883, target_ext.len())?;

        if check_fail_closed {
            let mut mismatch = target_ext.clone();
            mismatch[17] ^= 1;
            anyhow::ensure!(
                engine
                    .prefill_part(0, &mismatch, Decoding::greedy(TOKENS), 883, true, &mut [])
                    .is_err(),
                "wrong ID resumed past the checkpoint"
            );
            let mut scores = vec![0.; target_ext.len()];
            anyhow::ensure!(
                engine
                    .prefill_part(
                        0,
                        target_ext,
                        Decoding::greedy(TOKENS),
                        883,
                        true,
                        &mut scores
                    )
                    .is_err(),
                "score request resumed a checkpoint"
            );
            anyhow::ensure!(
                engine
                    .prefill_part(0, target_ext, Decoding::greedy(TOKENS), 882, true, &mut [])
                    .is_err(),
                "missing unaligned bank resumed"
            );
        }

        let fork_first = engine
            .prefill_part(0, target_ext, Decoding::greedy(TOKENS), 883, true, &mut [])?
            .ok_or_else(|| anyhow::anyhow!("missing fork first token"))?;
        let fork_logits = engine.prefill_logits()?;
        let fork_tokens = decoded_tokens(&mut engine, 0, fork_first, TOKENS)?;

        let (peer_top, warm_top, wp_delta) = logit_top_and_delta(&peer_logits, &warm_logits)?;
        let (_, fork_top, fp_delta) = logit_top_and_delta(&peer_logits, &fork_logits)?;
        let (cold_top, _, cold_delta) = logit_top_and_delta(&cold_logits, &warm_logits)?;
        anyhow::ensure!(cold_top == cold_first as usize, "cold logits top mismatch");
        anyhow::ensure!(peer_top == peer_first as usize, "peer logits top mismatch");
        anyhow::ensure!(warm_top == warm_first as usize, "warm logits top mismatch");
        anyhow::ensure!(fork_top == fork_first as usize, "fork logits top mismatch");
        anyhow::ensure!(
            warm_tokens == peer_tokens,
            "{label}: warm tokens {:?} != peer {:?}",
            warm_tokens,
            peer_tokens
        );
        anyhow::ensure!(
            fork_tokens == peer_tokens,
            "{label}: fork tokens {:?} != peer {:?}",
            fork_tokens,
            peer_tokens
        );
        anyhow::ensure!(
            wp_delta == 0.0,
            "{label}: warm vs peer logit delta {wp_delta:e} != 0"
        );
        anyhow::ensure!(
            fp_delta == 0.0,
            "{label}: fork vs peer logit delta {fp_delta:e} != 0"
        );
        eprintln!(
            "{label}: same_split_tokens={peer_tokens:?} one_shot_cold_tokens={cold_tokens:?} \
cold_vs_warm_max_logit_abs_delta={cold_delta:e} warm_vs_peer_delta={wp_delta:e} \
fork_vs_peer_delta={fp_delta:e}"
        );
    }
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
