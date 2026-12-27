mod access;
mod anthropic;
mod chat;
mod drain;
mod engine;
mod generation;
#[cfg(test)]
mod gpu_tests;
mod grammar;
mod images;
#[cfg(test)]
mod memory_probe;
mod metrics;
mod responses;
mod scheduler;
mod server;
mod tokenizer;
mod vision;
mod weights;

use anyhow::{Context, Result, bail, ensure};
use engine::{Decoding, Engine, Mode, VERIFY};
use generation::{Controls, Generation};
use serde::Deserialize;
use serde_json::json;
use std::{
    env,
    ffi::OsString,
    io::{self, BufRead, Write},
    path::PathBuf,
    sync::Arc,
    time::Instant,
};
use tokenizer::Tekken;
use weights::Plan;

pub const CONTEXT: usize = if cfg!(feature = "paged-context") {
    1_048_576
} else if cfg!(feature = "long-context") {
    524_288
} else {
    270_336
};
const HELP: &str = "nosia-nano MODEL_DIR inspect | budget [--gib] | encode PROMPT | generate PROMPT [MAX_TOKENS] | batch | serve PORT";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum PrefixPolicy {
    #[default]
    Adaptive,
    Last,
    Tail,
}

// Dense projections that decode keeps at eight bits instead of INT4.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Q8Decode {
    #[default]
    Off,
    // The groups that lose the most: feed-forward layers, the mixer's gates and
    // outputs, and the attention query and output.
    Main,
    // The mixer Q/K/V too.
    All,
}

impl Q8Decode {
    fn parse(value: Option<&str>) -> Result<Self> {
        match value {
            None | Some("0") => Ok(Self::Off),
            Some("1") => Ok(Self::Main),
            Some("all") => Ok(Self::All),
            _ => bail!("expected 0, 1 or all for NANO_Q8_DECODE"),
        }
    }

    // INT4 groups, see Engine::variant in cuda/engine.cu. The vocabulary shortlist
    // stays at INT4: its leading candidates are always rescored in BF16.
    fn variant(self) -> i32 {
        match self {
            Self::Off => 15,
            Self::Main => 1 | 4,
            Self::All => 1,
        }
    }
}

// Read the performance switches once, before allocating a model or starting workers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Tuning {
    pairs: bool,
    split_mtp: bool,
    group_prefill: bool,
    wide_mtp: bool,
    sparse_draft: bool,
    partial: bool,
    fast_top_k: bool,
    fast_min_p: bool,
    default_min_p: f64,
    default_temperature: f64,
    default_max_tokens: usize,
    q8_decode: Q8Decode,
    precise_prefill: bool,
    fused_prefill: bool,
    native_expert: bool,
    gb10_kernels: bool,
    shared_int4: bool,
    gb10_pipeline: bool,
    gb10_fusion: bool,
    gb10_projections: bool,
    gb10_first_pair: bool,
    gb10_decode_attention: bool,
    gb10_sparse_w2: bool,
    parallel: bool,
    prefix: PrefixPolicy,
    grammar_cache_mib: usize,
}

static TUNING: std::sync::OnceLock<Tuning> = std::sync::OnceLock::new();

fn tuning() -> Tuning {
    TUNING.get().copied().unwrap_or_default()
}

impl Tuning {
    // Engine::precise: every group of prompt layers except the mixer's Q/K/V,
    // which cost the most time and lose the least.
    fn precise_mask(&self) -> i32 {
        if self.precise_prefill { 59 } else { 0 }
    }

    fn parse(read: impl Fn(&str) -> Option<String>) -> Result<Self> {
        let flag = |name| match read(name).as_deref() {
            None | Some("0") => Ok(false),
            Some("1") => Ok(true),
            _ => bail!("expected 0 or 1 for {name}"),
        };
        let number = |name, max: f64| match read(name) {
            None => Ok(0.0),
            Some(v) => v
                .parse()
                .ok()
                .filter(|x| (0.0..=max).contains(x))
                .with_context(|| format!("expected a number from 0 to {max} for {name}")),
        };
        let pairs = flag("NANO_CONSTRAINED_MTP")?;
        let split_mtp = flag("NANO_SPLIT_MTP")?;
        let wide_mtp = flag("NANO_WIDE_MTP")?;
        let group_prefill = flag("NANO_GROUP_PREFILL")?;
        ensure!(
            CONTEXT == 270336 || !(wide_mtp || group_prefill),
            "NANO_WIDE_MTP and NANO_GROUP_PREFILL require the 270K build"
        );
        ensure!(
            !(wide_mtp && split_mtp),
            "NANO_WIDE_MTP and NANO_SPLIT_MTP are mutually exclusive"
        );
        let precise_prefill = flag("NANO_PRECISE_PREFILL")?;
        ensure!(
            !(precise_prefill && group_prefill),
            "NANO_PRECISE_PREFILL and NANO_GROUP_PREFILL are mutually exclusive"
        );
        let sparse_draft = flag("NANO_SPARSE_DRAFT")?;
        ensure!(
            !sparse_draft || pairs,
            "NANO_SPARSE_DRAFT requires NANO_CONSTRAINED_MTP=1"
        );
        let native_expert = flag("NANO_NATIVE_EXPERT")?;
        let gb10_sparse_w2 = flag("NANO_GB10_SPARSE_W2")?;
        ensure!(
            !gb10_sparse_w2 || native_expert,
            "NANO_GB10_SPARSE_W2 requires NANO_NATIVE_EXPERT=1"
        );
        Ok(Self {
            grammar_cache_mib: tokenizer::grammar_cache_bytes(
                read("NANO_GRAMMAR_CACHE_MIB")
                    .as_deref()
                    .map(std::ffi::OsStr::new),
            )? >> 20,
            pairs,
            split_mtp,
            wide_mtp,
            group_prefill,
            sparse_draft,
            partial: flag("NANO_PARTIAL_TOP_K")?,
            fast_top_k: flag("NANO_FAST_TOP_K")?,
            fast_min_p: flag("NANO_FAST_MIN_P")?,
            default_min_p: number("NANO_DEFAULT_MIN_P", 1.0)?,
            default_temperature: number("NANO_DEFAULT_TEMPERATURE", 2.0)?,
            default_max_tokens: match read("NANO_DEFAULT_MAX_TOKENS") {
                None => 0,
                Some(v) => v.parse().ok().filter(|&n| n < CONTEXT).with_context(|| {
                    format!("expected an integer below {CONTEXT} for NANO_DEFAULT_MAX_TOKENS")
                })?,
            },
            q8_decode: Q8Decode::parse(read("NANO_Q8_DECODE").as_deref())?,
            precise_prefill,
            fused_prefill: flag("NANO_FUSED_PREFILL")?,
            native_expert,
            gb10_kernels: flag("NANO_GB10_KERNELS")?,
            shared_int4: flag("NANO_SHARED_INT4")?,
            gb10_pipeline: flag("NANO_GB10_PIPELINE")?,
            gb10_fusion: flag("NANO_GB10_FUSION")?,
            gb10_projections: flag("NANO_GB10_PROJECTIONS")?,
            gb10_first_pair: flag("NANO_GB10_FIRST_PAIR")?,
            gb10_decode_attention: flag("NANO_GB10_DECODE_ATTENTION")?,
            gb10_sparse_w2,
            parallel: flag("NANO_PARALLEL_MASKS")?,
            prefix: match read("NANO_PREFIX_POLICY").as_deref() {
                None | Some("adaptive") => PrefixPolicy::Adaptive,
                Some("last") => PrefixPolicy::Last,
                Some("tail") => PrefixPolicy::Tail,
                _ => bail!("expected last, adaptive or tail for NANO_PREFIX_POLICY"),
            },
        })
    }

    fn banks(self) -> usize {
        if self.prefix == PrefixPolicy::Last {
            2
        } else {
            6
        }
    }
}

fn server_sessions(value: Option<&str>) -> Result<usize> {
    let (min, max) = if cfg!(feature = "paged-context") {
        (1, 2)
    } else if cfg!(feature = "long-context") {
        (2, 4)
    } else {
        (2, engine::SLOTS)
    };
    let Some(value) = value else { return Ok(max) };
    let n: usize = value.parse().context("invalid NANO_SESSIONS")?;
    ensure!(
        (min..=max).contains(&n),
        "expected NANO_SESSIONS in {min}..={max}"
    );
    Ok(n)
}

// The API name of the model. Clients send it in JSON, so keep it to one plain word.
fn served_name(value: Option<OsString>) -> Result<Arc<str>> {
    let Some(value) = value else {
        return Ok(server::MODEL.into());
    };
    value
        .to_str()
        .filter(|name| !name.is_empty() && name.bytes().all(|b| b.is_ascii_graphic()))
        .map(Into::into)
        .context("NANO_SERVED_NAME must be printable ASCII characters without spaces")
}

fn configured_sessions() -> Result<usize> {
    match env::var("NANO_SESSIONS") {
        Ok(value) => server_sessions(Some(&value)),
        Err(env::VarError::NotPresent) => server_sessions(None),
        Err(e) => Err(e.into()),
    }
}

fn validate(ids: &[u32], max: usize) -> Result<()> {
    ensure!(
        !ids.is_empty() && max > 0 && ids.len() <= CONTEXT && max <= CONTEXT - ids.len(),
        "expected a nonempty prompt and positive output limit, total <= {CONTEXT}"
    );
    ensure!(
        ids.iter().all(|&id| id < 262144),
        "token outside Nano vocabulary"
    );
    Ok(())
}

#[derive(Default)]
struct Reply {
    thinking: bool,
    pending: Vec<u8>,
    text: String,
}
impl Reply {
    fn after(ids: &[u32]) -> Self {
        // Raw IDs can resume inside a block, without another opening marker.
        let last_marker = ids.iter().rev().copied().find(|&id| id == 34 || id == 35);
        Self {
            thinking: last_marker == Some(34),
            ..Self::default()
        }
    }

    fn push(&mut self, id: u32, piece: &[u8]) {
        match id {
            34 => {
                self.thinking = true;
                return;
            }
            35 => {
                self.thinking = false;
                return;
            }
            2 => return,
            _ if self.thinking => return,
            _ => {}
        }
        self.pending.extend_from_slice(piece);
        while !self.pending.is_empty() {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    self.text.push_str(s);
                    self.pending.clear();
                }
                Err(e) => {
                    let end = e.valid_up_to();
                    self.text
                        .push_str(std::str::from_utf8(&self.pending[..end]).unwrap());
                    self.pending.drain(..end);
                    if let Some(n) = e.error_len() {
                        self.pending.drain(..n);
                        self.text.push('\u{fffd}');
                    } else {
                        break;
                    }
                }
            }
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    mode: Option<Mode>,
    prompt: Option<String>,
    ids: Option<Vec<u32>>,
    max_tokens: usize,
    temperature: Option<f64>,
    seed: Option<i64>,
    top_k: Option<i64>,
    top_p: Option<f64>,
    logprobs: Option<usize>,
    #[serde(flatten)]
    controls: Controls,
    // Test mode only: compare predictions along a fixed reference continuation.
    teacher: Option<Vec<u32>>,
}

impl Request {
    fn validate_output(&self) -> Result<()> {
        generation::check_buffered_scores(self.max_tokens, self.logprobs)
    }

    fn reply(&self, ids: &[u32]) -> Reply {
        if self.controls.structured() {
            Reply::default()
        } else {
            Reply::after(ids)
        }
    }

    fn tokens(&self, tok: &Tekken) -> Result<Vec<u32>> {
        let ids = match (&self.prompt, &self.ids) {
            (Some(p), None) => tok.chat(p)?,
            (None, Some(ids)) => ids.clone(),
            _ => bail!("choose either prompt or ids"),
        };
        validate(&ids, self.max_tokens)?;
        if let Some(t) = &self.teacher {
            ensure!(
                t.len() == self.max_tokens && t.iter().all(|&id| id < 262144),
                "invalid teacher sequence"
            );
        }
        Ok(ids)
    }
}

fn run(
    engine: &mut Engine,
    tok: &Tekken,
    req: &Request,
    ids: &[u32],
    stream: bool,
    (decoding, mut generation): (Decoding, Option<Box<Generation>>),
    load_s: f64,
) -> Result<()> {
    let start = Instant::now();
    // A teacher already supplies the continuation: follow the target directly.
    let mode = req.mode.unwrap_or_default();
    let mode = if req.teacher.is_some() || generation.is_some() {
        mode.target()
    } else {
        mode
    };
    let mut chunk = [0; VERIFY];
    let target = generation
        .as_deref()
        .map_or(decoding, |g| g.target(decoding));
    chunk[0] = engine.prefill(ids, mode, target, &mut [])?;
    let first = start.elapsed();
    let mut generated = Vec::with_capacity(req.max_tokens);
    let mut reply = req.reply(ids);
    let mut logprobs = Vec::new();
    let mut count = 1;
    let (mut proposed, mut accepted, mut rounds) = (0, 0, 0);
    let mut rejections = [0; VERIFY - 1];
    let mut depths = [0; VERIFY];
    'generate: loop {
        if let Some(state) = &mut generation {
            let (id, info) = state.select(engine, 0, chunk[0])?;
            chunk[0] = id;
            if let Some(score) = info {
                logprobs.push(score.record(tok)?);
            }
        }
        for &next in &chunk[..count] {
            generated.push(next);
            let old = reply.text.len();
            if req.teacher.is_none() {
                reply.push(next, tok.piece(next)?);
                if stream && reply.text.len() > old {
                    print!("{}", &reply.text[old..]);
                    io::stdout().flush()?;
                }
                if next == 2 {
                    break 'generate;
                }
            }
        }
        let remaining = req.max_tokens - generated.len();
        if remaining == 0 {
            break;
        }
        let batch = remaining.min(mode.depth() + 1);
        let i = generated.len() - 1;
        if batch == 1 {
            chunk[0] = engine.next(req.teacher.as_ref().map_or(generated[i], |t| t[i]))?;
            count = 1;
        } else {
            let depth;
            (count, depth) = engine.verify(generated[i], batch, &mut chunk)?;
            depths[depth] += 1;
            rounds += 1;
            proposed += depth;
            accepted += count - 1;
            if count <= depth && chunk[count - 1] != 2 {
                rejections[count - 1] += 1;
            }
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let decode = elapsed - first.as_secs_f64();
    let speed = if generated.len() > 1 && decode > 0.0 {
        (generated.len() - 1) as f64 / decode
    } else {
        0.0
    };
    let prompt_rate = ids.len() as f64 / first.as_secs_f64();
    if stream {
        println!();
        eprintln!(
            "{mode:?} | {} input / {} generated | first token {:.3} s | {prompt_rate:.1} tok/s prefill | {speed:.2} tok/s decode",
            ids.len(),
            generated.len(),
            first.as_secs_f64(),
        );
        if reply.thinking {
            eprintln!("output limit reached during reasoning; increase MAX_TOKENS");
        }
    } else {
        let mut report = json!({
            "mode":mode, "load_s":load_s, "prompt_tokens":ids.len(), "token_ids":generated, "text":reply.text,
            "prompt_tok_s":prompt_rate, "teacher_forced":req.teacher.is_some(),
            "first_token_s":first.as_secs_f64(), "total_s":elapsed,
            "proposed":proposed, "accepted":accepted, "rounds":rounds, "rejections":rejections, "depths":depths,
            "decode_tok_s":speed, "stopped":generated.last()==Some(&2)
        });
        if req.logprobs.is_some() {
            report["logprobs"] = logprobs.into();
        }
        if req.controls.structured() {
            report["finish_reason"] = if generated.last() == Some(&2) {
                "stop"
            } else {
                "length"
            }
            .into();
        }
        println!("{report}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let flags = Tuning::parse(|name| env::var_os(name).map(|s| s.to_string_lossy().into_owned()))?;
    TUNING
        .set(flags)
        .expect("configuration already initialized");
    let mut args = env::args().skip(1);
    let dir = PathBuf::from(args.next().context(HELP)?);
    let cmd = args.next().context(HELP)?;
    if cmd == "budget" {
        let arg = args.next();
        ensure!(
            matches!(arg.as_deref(), None | Some("--gib")) && args.next().is_none(),
            HELP
        );
        let sessions = configured_sessions()?;
        let budget = engine::memory_budget(&Plan::load(&dir)?, sessions)?;
        if arg.is_some() {
            println!("{}", budget.required_bytes.div_ceil(1 << 30));
        } else {
            println!(
                "{}",
                json!({
                    "context": CONTEXT, "sessions": sessions, "snapshots_per_session": flags.banks(),
                    "experimental": cfg!(feature="paged-context"), "budget": budget
                })
            );
        }
        return Ok(());
    }
    if cmd == "inspect" {
        let plan = Plan::load(&dir)?;
        println!(
            "72 sublayers + MTP, {:.3} GiB checkpoint tensors + Q8 and workspace, {CONTEXT} positions",
            plan.bytes as f64 / 1073741824.
        );
        #[cfg(feature = "paged-context")]
        for sessions in 1..=2 {
            println!(
                "{}",
                json!({"experimental":true,"sessions":sessions,"context":CONTEXT,
                                "budget":engine::memory_budget(&plan,sessions)?})
            );
        }
        return Ok(());
    }
    // Report bad server settings before reading any model file.
    let serve = if cmd == "serve" {
        let port: u16 = args.next().context(HELP)?.parse()?;
        ensure!(args.next().is_none() && port != 0, HELP);
        let name = served_name(env::var_os("NANO_SERVED_NAME"))?;
        Some((
            port,
            configured_sessions()?,
            name,
            access::Access::from_env()?,
        ))
    } else {
        None
    };
    let tok = Tekken::load(&dir.join("tekken.json"))?;
    if cmd == "encode" {
        let ids = tok.chat(&args.next().context(HELP)?)?;
        println!("{}", json!(ids));
        return Ok(());
    }
    if let Some((port, sessions, name, access)) = serve {
        // Check the full long-context budget at startup even for lazy VMM mappings.
        let reserved = if cfg!(feature = "long-context") || cfg!(feature = "paged-context") {
            sessions
        } else {
            1
        };
        let start = Instant::now();
        let mut engine = Engine::load_reserved(&Plan::load(&dir)?, reserved)?;
        eprintln!(
            "Loaded FP4 + MTP in {:.2} s, {sessions} sessions, {CONTEXT} positions per session",
            start.elapsed().as_secs_f64()
        );
        return server::serve(&tok, &mut engine, port, sessions, name, &access);
    }
    let default_mode = match env::var("NANO_MODE") {
        Ok(m) => serde_json::from_value::<Mode>(m.into()).context("invalid NANO_MODE")?,
        Err(env::VarError::NotPresent) => Mode::default(),
        Err(e) => return Err(e.into()),
    };
    let mut loaded = None;
    let mut submit = |mut req: Request| -> Result<()> {
        req.mode.get_or_insert(default_mode);
        req.validate_output()?;
        let mut decoding = Decoding::new(req.temperature, req.seed, req.top_k, req.top_p)?;
        if tuning().fast_min_p {
            req.controls.fast_min_p(&mut decoding);
        }
        let ids = req.tokens(&tok)?;
        let grammar = grammar::Grammar::compile(&tok, req.controls.response_format.as_ref(), None)?;
        ensure!(
            grammar.is_none() || req.teacher.is_none(),
            "teacher is incompatible with a grammar"
        );
        let generation = req
            .controls
            .prepare(&ids, decoding, grammar, req.logprobs)?;
        if loaded.is_none() {
            let started = Instant::now();
            let plan = Plan::load(&dir)?;
            eprintln!(
                "Loading {:.3} GiB of checkpoint tensors and preparing Q8…",
                plan.bytes as f64 / 1073741824.
            );
            let engine = Engine::load(&plan)?;
            let load_s = started.elapsed().as_secs_f64();
            loaded = Some((engine, load_s));
            eprintln!("Loaded in {load_s:.2} s");
        }
        let (engine, load_s) = loaded.as_mut().unwrap();
        run(
            engine,
            &tok,
            &req,
            &ids,
            cmd == "generate",
            (decoding, generation),
            *load_s,
        )
    };
    match cmd.as_str() {
        "generate" => {
            let prompt = args.next().context(HELP)?;
            let max_tokens = args.next().map(|n| n.parse()).transpose()?.unwrap_or(128);
            ensure!(args.next().is_none(), HELP);
            submit(Request {
                mode: None,
                prompt: Some(prompt),
                max_tokens,
                temperature: None,
                seed: None,
                top_k: None,
                top_p: None,
                controls: Controls::default(),
                logprobs: None,
                ids: None,
                teacher: None,
            })?;
        }
        "batch" => {
            for line in io::stdin().lock().lines() {
                let line = line?;
                let request: Request = serde_json::from_str(&line)?;
                if request.controls.structured() {
                    grammar::check_request_numbers(line.as_bytes())?;
                }
                submit(request)?;
            }
        }
        _ => bail!(HELP),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advanced_batch_sampling_options() {
        let body = json!({"ids":[1],"max_tokens":5,"min_p":0.1,"repetition_penalty":1.2,
            "frequency_penalty":1,"presence_penalty":0.5,"logit_bias":{"1000":4},
            "logprobs":4, "response_format":{"type":"json_object"}});
        assert!(serde_json::from_value::<Request>(body.clone()).is_ok());
        let mut bad = body;
        bad["silent_typo"] = json!(1);
        assert!(serde_json::from_value::<Request>(bad).is_err());
    }

    #[test]
    fn batch_limits_buffered_alternatives_and_preserves_explicit_text_mode() -> Result<()> {
        let path = json!({"ids":[1,34,1111],"max_tokens":15000,"logprobs":20,
            "response_format":{"type":"text"}});
        let req: Request = serde_json::from_value(path)?;
        assert!(req.validate_output().is_err());
        assert!(req.reply(&[1, 34, 1111]).thinking);
        Ok(())
    }

    #[test]
    fn batch_accepts_filtering() {
        let req = serde_json::from_str::<Request>(
            r#"{"ids":[1],"max_tokens":5,"temperature":0.7,"seed":-5,"top_k":40,"top_p":0.9}"#,
        );
        assert!(req.is_ok());
    }

    #[test]
    fn batch_accepts_temperature_and_signed_seed() {
        let req = serde_json::from_str::<Request>(
            r#"{"ids":[1],"max_tokens":5,"temperature":0.7,"seed":-5}"#,
        );
        assert!(req.is_ok());
    }

    #[test]
    fn no_truncation_or_invalid_inputs() {
        assert!(validate(&[1; 2047], 1).is_ok());
        assert!(validate(&[1; 2047], 2).is_ok());
        assert!(validate(&vec![1; 262144], 8192).is_ok());
        let expected = if cfg!(feature = "paged-context") {
            1_048_576
        } else if cfg!(feature = "long-context") {
            524_288
        } else {
            270_336
        };
        assert!(validate(&vec![1; expected - 8192], 8192).is_ok());
        assert!(validate(&vec![1; expected - 8192], 8193).is_err());
        assert!(validate(&[], 1).is_err());
        assert!(validate(&[262144], 1).is_err());
        assert!(validate(&[1], 0).is_err());
        assert!(validate(&[1], usize::MAX).is_err());
    }

    #[test]
    fn served_name_defaults_to_the_model_and_rejects_bad_values() {
        assert_eq!(&*served_name(None).unwrap(), server::MODEL);
        assert_eq!(
            &*served_name(Some("org/nano-95b".into())).unwrap(),
            "org/nano-95b"
        );
        for bad in ["", " ", "two words", "nano\n", "näno"] {
            assert!(served_name(Some(bad.into())).is_err(), "{bad:?}");
        }
    }

    #[test]
    #[ignore = "set NANO_TEST_DIR to the local checkpoint"]
    fn model_budget_includes_physical_pages_and_margin() -> Result<()> {
        let Some(dir) = env::var_os("NANO_TEST_DIR") else {
            return Ok(());
        };
        let plan = Plan::load(&PathBuf::from(dir))?;
        let budget = |sessions| engine::memory_budget(&plan, sessions);
        let max = server_sessions(None)?;
        assert!(budget(0).is_err() && budget(max + 1).is_err());
        let one = budget(1)?;
        let two = budget(2)?;
        assert_eq!(one.cache_bytes, CONTEXT as u64 * 9 * 640 * 2);
        assert_eq!(two.cache_bytes, 2 * one.cache_bytes);
        assert_eq!(
            two.required_bytes - one.required_bytes,
            one.cache_bytes + one.session_bytes
        );
        assert_eq!(two.margin_bytes, 4 << 30);
        assert_eq!(
            two.required_bytes,
            two.cache_bytes + two.session_bytes + two.margin_bytes + two.fixed_bytes
        );
        assert!(two.required_bytes < 120 << 30);
        for n in 1..=max {
            let actual = budget(n)?;
            let estimate = 72
                + n * if cfg!(feature = "paged-context") {
                    12
                } else if cfg!(feature = "long-context") {
                    7
                } else {
                    4
                };
            assert!(
                actual.required_bytes <= (estimate as u64) << 30,
                "profile estimate {estimate} GiB undercounts {} bytes",
                actual.required_bytes
            );
        }
        #[cfg(feature = "paged-context")]
        assert_eq!(engine::paged_bytes(), 0);
        Ok(())
    }

    #[test]
    #[cfg(feature = "paged-context")]
    fn paged_gpu_validation_respects_the_server_limit() {
        assert_eq!(gpu_tests::validation_widths(), [1, 2]);
    }

    #[test]
    fn session_limits_match_the_build() {
        let (min, max) = if cfg!(feature = "paged-context") {
            (1, 2)
        } else if cfg!(feature = "long-context") {
            (2, 4)
        } else {
            (2, 8)
        };
        assert_eq!(server_sessions(None).unwrap(), max);
        for n in 0..=9 {
            assert_eq!(
                server_sessions(Some(&n.to_string())).is_ok(),
                (min..=max).contains(&n)
            );
        }
        assert!(server_sessions(Some("invalid")).is_err());
    }

    #[test]
    fn raw_prefix_can_end_inside_a_thinking_block() {
        let mut reply = Reply::after(&[1, 3, 4, 34, 1111]);
        reply.push(1112, b"private");
        reply.push(35, b"[/THINK]");
        reply.push(1113, b"42");
        assert_eq!(reply.text, "42");
        assert!(!Reply::after(&[1, 34, 1111, 35]).thinking);
    }

    #[test]
    fn decoder_keeps_partial_utf8_and_hides_internal_blocks() {
        let mut reply = Reply::default();
        for (id, bytes) in [
            (34, b"[THINK]".as_slice()),
            (1000, b"internal"),
            (35, b"[/THINK]"),
            (1001, b"\xc3"),
            (1002, b"\xa9"),
            (2, b"</s>"),
        ] {
            reply.push(id, bytes);
            assert!(!reply.text.contains('\u{fffd}'));
        }
        assert_eq!(reply.text, "é");
    }
    #[test]
    fn decode_attention_is_an_explicit_server_option() -> Result<()> {
        let parse =
            |v: &str| Tuning::parse(|k| (k == "NANO_GB10_DECODE_ATTENTION").then(|| v.to_owned()));
        assert_eq!(parse("0")?, Tuning::default());
        assert_eq!(
            parse("1")?,
            Tuning {
                gb10_decode_attention: true,
                ..Default::default()
            }
        );
        for bad in ["", "2", "false", "-1", " 1"] {
            assert!(parse(bad).is_err());
        }
        Ok(())
    }

    #[test]
    fn fast_min_p_is_an_explicit_server_option() -> Result<()> {
        let parse = |v: &str| Tuning::parse(|k| (k == "NANO_FAST_MIN_P").then(|| v.to_owned()));
        assert_eq!(parse("0")?, Tuning::default());
        assert_eq!(
            parse("1")?,
            Tuning {
                fast_min_p: true,
                ..Default::default()
            }
        );
        for bad in ["", "2", "true", "-1", " 1"] {
            assert!(parse(bad).is_err(), "accepted {bad:?}");
        }
        Ok(())
    }

    #[test]
    fn request_defaults_are_off_and_reject_bad_values() -> Result<()> {
        let parse = |key: &str, v: &str| Tuning::parse(|k| (k == key).then(|| v.to_owned()));
        let off = Tuning::default();
        for (key, value, expected) in [
            (
                "NANO_DEFAULT_TEMPERATURE",
                "1",
                Tuning {
                    default_temperature: 1.0,
                    ..off
                },
            ),
            (
                "NANO_DEFAULT_MIN_P",
                "0.005",
                Tuning {
                    default_min_p: 0.005,
                    ..off
                },
            ),
            (
                "NANO_DEFAULT_MAX_TOKENS",
                "32768",
                Tuning {
                    default_max_tokens: 32768,
                    ..off
                },
            ),
        ] {
            assert_eq!(parse(key, "0")?, off);
            assert_eq!(parse(key, value)?, expected);
            for bad in ["", "-0.1", "on", "NaN", "inf"] {
                assert!(parse(key, bad).is_err(), "accepted {key}={bad:?}");
            }
        }
        assert!(parse("NANO_DEFAULT_TEMPERATURE", "2.1").is_err());
        assert!(parse("NANO_DEFAULT_MIN_P", "1.1").is_err());
        assert!(parse("NANO_DEFAULT_MAX_TOKENS", "1.5").is_err());
        assert!(parse("NANO_DEFAULT_MAX_TOKENS", &CONTEXT.to_string()).is_err());
        Ok(())
    }

    #[test]
    fn precision_switches_are_explicit_and_independent() -> Result<()> {
        let parse = |key: &str, v: &str| Tuning::parse(|k| (k == key).then(|| v.to_owned()));
        let off = Tuning::default();
        for key in ["NANO_PRECISE_PREFILL", "NANO_Q8_DECODE"] {
            assert_eq!(parse(key, "0")?, off);
            for bad in ["", "2", "true", "-1", " 1", "ALL"] {
                assert!(parse(key, bad).is_err(), "accepted {key}={bad:?}");
            }
        }
        let precise = parse("NANO_PRECISE_PREFILL", "1")?;
        assert_eq!(
            precise,
            Tuning {
                precise_prefill: true,
                ..off
            }
        );
        assert_eq!((off.precise_mask(), precise.precise_mask()), (0, 59));
        assert!(parse("NANO_PRECISE_PREFILL", "all").is_err());
        assert!(
            Tuning::parse(|k| {
                matches!(k, "NANO_PRECISE_PREFILL" | "NANO_GROUP_PREFILL").then(|| "1".into())
            })
            .is_err()
        );
        assert_eq!(off.q8_decode.variant(), 15);
        for (value, q8_decode, variant) in [("1", Q8Decode::Main, 5), ("all", Q8Decode::All, 1)] {
            let q8 = parse("NANO_Q8_DECODE", value)?;
            assert_eq!(q8, Tuning { q8_decode, ..off });
            assert_eq!(q8.q8_decode.variant(), variant);
        }
        Ok(())
    }

    #[test]
    fn sparse_w2_is_an_explicit_server_option() -> Result<()> {
        let parse = |sparse: &str, native: &str| {
            Tuning::parse(|k| match k {
                "NANO_GB10_SPARSE_W2" => Some(sparse.to_owned()),
                "NANO_NATIVE_EXPERT" => Some(native.to_owned()),
                _ => None,
            })
        };
        assert_eq!(parse("0", "0")?, Tuning::default());
        assert_eq!(
            parse("1", "1")?,
            Tuning {
                native_expert: true,
                gb10_sparse_w2: true,
                ..Default::default()
            }
        );
        assert!(parse("1", "0").is_err() && parse("2", "1").is_err());
        Ok(())
    }

    #[test]
    fn first_pair_is_an_explicit_server_option() -> Result<()> {
        let parse =
            |v: &str| Tuning::parse(|k| (k == "NANO_GB10_FIRST_PAIR").then(|| v.to_owned()));
        assert_eq!(parse("0")?, Tuning::default());
        assert_eq!(
            parse("1")?,
            Tuning {
                gb10_first_pair: true,
                ..Default::default()
            }
        );
        for bad in ["", "2", "true", "-1", " 1"] {
            assert!(parse(bad).is_err());
        }
        Ok(())
    }

    #[test]
    fn projections_require_an_independent_opt_in() -> Result<()> {
        let parse =
            |s: &str| Tuning::parse(|k| (k == "NANO_GB10_PROJECTIONS").then(|| s.to_owned()));
        assert_eq!(parse("0")?, Tuning::default());
        assert_eq!(
            parse("1")?,
            Tuning {
                gb10_projections: true,
                ..Default::default()
            }
        );
        for bad in ["", "2", "true", "-1", " 1"] {
            assert!(parse(bad).is_err(), "accepted {bad:?}");
        }
        Ok(())
    }

    #[test]
    fn gb10_fusion_defaults_off_and_rejects_non_binary_values() -> Result<()> {
        let parse = |s: &str| Tuning::parse(|k| (k == "NANO_GB10_FUSION").then(|| s.to_owned()));
        assert_eq!(parse("0")?, Tuning::default());
        assert_eq!(
            parse("1")?,
            Tuning {
                gb10_fusion: true,
                ..Default::default()
            }
        );
        for bad in ["", "2", "true", "-1", " 1"] {
            assert!(parse(bad).is_err(), "accepted {bad:?}");
        }
        Ok(())
    }

    #[test]
    fn pipeline_requires_an_explicit_flag() -> Result<()> {
        let parse = |s: &str| Tuning::parse(|k| (k == "NANO_GB10_PIPELINE").then(|| s.to_owned()));
        assert_eq!(parse("0")?, Tuning::default());
        assert_eq!(
            parse("1")?,
            Tuning {
                gb10_pipeline: true,
                ..Default::default()
            }
        );
        for bad in ["", "2", "true", "-1", " 1"] {
            assert!(parse(bad).is_err(), "accepted {bad:?}");
        }
        Ok(())
    }

    #[test]
    fn shared_int4_is_independent_and_default_off() -> Result<()> {
        let parse = |s: &str| Tuning::parse(|k| (k == "NANO_SHARED_INT4").then(|| s.to_owned()));
        for bad in ["", "2", "true", "-1", " 1"] {
            assert!(parse(bad).is_err(), "accepted {bad:?}");
        }
        assert_eq!(parse("0")?, Tuning::default());
        let selected = parse("1")?;
        assert!(selected.shared_int4);
        assert!(!selected.gb10_kernels && !selected.native_expert && !selected.pairs);
        Ok(())
    }

    #[test]
    fn gb10_kernels_are_explicit_and_independent() -> Result<()> {
        let parse = |s: &str| Tuning::parse(|k| (k == "NANO_GB10_KERNELS").then(|| s.to_owned()));
        for bad in ["", "2", "true", "-1", " 1"] {
            assert!(parse(bad).is_err(), "accepted {bad:?}");
        }
        assert_eq!(parse("0")?, Tuning::default());
        let changed = parse("1")?;
        assert!(changed.gb10_kernels);
        assert!(!changed.native_expert && !changed.fused_prefill && !changed.pairs);
        Ok(())
    }

    #[test]
    fn concurrency_trial_requires_explicit_compatible_options() -> Result<()> {
        let parse = |names: &[&str], value: &str| {
            Tuning::parse(|k| names.contains(&k).then(|| value.to_owned()))
        };
        for key in ["NANO_WIDE_MTP", "NANO_GROUP_PREFILL"] {
            assert!(parse(&[key], "2").is_err());
            assert_eq!(parse(&[key], "0")?, Tuning::default());
            if CONTEXT == 270336 {
                assert_ne!(parse(&[key], "1")?, Tuning::default());
            } else {
                assert!(parse(&[key], "1").is_err());
            }
        }
        assert!(parse(&["NANO_WIDE_MTP", "NANO_SPLIT_MTP"], "1").is_err());
        Ok(())
    }

    #[test]
    fn tuning_defaults_to_reference_and_rejects_unknown_switches() -> Result<()> {
        assert_eq!(Tuning::parse(|_| None)?, Tuning::default());
        assert!(Tuning::parse(|_| Some("maybe".to_owned())).is_err());
        let all = Tuning::parse(|k| {
            if matches!(k, "NANO_WIDE_MTP" | "NANO_GROUP_PREFILL") {
                return None;
            }
            Some(
                if k == "NANO_PREFIX_POLICY" {
                    "last"
                } else {
                    "1"
                }
                .to_owned(),
            )
        })?;
        assert!(all.partial && all.parallel && all.pairs && all.fast_top_k);
        assert_eq!(all.prefix, PrefixPolicy::Last);
        assert!(all.fused_prefill);
        assert!(all.native_expert);
        assert!(all.sparse_draft && !tuning().sparse_draft);
        assert!(Tuning::parse(|k| (k == "NANO_SPARSE_DRAFT").then(|| "1".into())).is_err());
        assert!(Tuning::parse(|k| (k == "NANO_SPARSE_DRAFT").then(|| "2".into())).is_err());
        assert!(Tuning::parse(|k| (k == "NANO_SPLIT_MTP").then(|| "2".into())).is_err());
        assert!(!tuning().native_expert);
        assert!(Tuning::parse(|k| (k == "NANO_NATIVE_EXPERT").then(|| "2".into())).is_err());
        assert!(!tuning().fused_prefill);
        assert!(Tuning::parse(|k| (k == "NANO_FUSED_PREFILL").then(|| "2".into())).is_err());
        assert_eq!(all.banks(), 2);
        assert_eq!(Tuning::default().banks(), 6);
        Ok(())
    }
}
