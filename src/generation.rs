//! Per-request controls for the single-step CUDA sampler. Prompt snapshots
//! never contain the grammar, counts, token biases, or the random cursor.
use crate::{
    engine::{Decoding, Engine},
    grammar::Grammar,
    tokenizer::Tekken,
};
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

const VOCAB: usize = 262_144;
const IN_PROMPT: u32 = 1 << 31;
const MAX_TOP: usize = 20;

pub fn check_buffered_scores(limit: usize, top: Option<usize>) -> Result<()> {
    if let Some(n) = top {
        ensure!(n <= MAX_TOP, "expected 0 to 20 top logprobs");
        ensure!(
            limit <= 262144 / (n + 1),
            "too many logprobs to buffer; reduce the output limit or the number of alternatives"
        );
    }
    Ok(())
}

#[derive(Default, Deserialize)]
pub struct Controls {
    pub response_format: Option<Value>,
    min_p: Option<f64>,
    repetition_penalty: Option<f64>,
    frequency_penalty: Option<f64>,
    presence_penalty: Option<f64>,
    logit_bias: Option<BTreeMap<String, f64>>,
}

impl Controls {
    pub fn structured(&self) -> bool {
        self.response_format
            .as_ref()
            .is_some_and(|f| f["type"] != "text")
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.min_p.is_none_or(|p| (0.0..=1.0).contains(&p)),
            "min_p must be between 0 and 1"
        );
        ensure!(
            self.repetition_penalty
                .is_none_or(|p| (1e-6..=1e6).contains(&p)),
            "repetition_penalty must be between 1e-6 and 1e6"
        );
        for (name, value) in [
            ("frequency_penalty", self.frequency_penalty),
            ("presence_penalty", self.presence_penalty),
        ] {
            ensure!(
                value.is_none_or(|p| (-2.0..=2.0).contains(&p)),
                "{name} must be between -2 and 2"
            );
        }
        if let Some(bias) = &self.logit_bias {
            for (key, value) in bias {
                ensure!(
                    key.parse::<usize>()
                        .is_ok_and(|id| id < VOCAB && id.to_string() == *key),
                    "logit_bias keys must be decimal token IDs from 0 to 262143"
                );
                ensure!(
                    (-100.0..=100.0).contains(value),
                    "logit_bias values must be between -100 and 100"
                );
            }
        }
        Ok(())
    }

    // The server's default. A value from the client wins, including zero.
    pub fn default_min_p(&mut self, value: f64) {
        self.min_p.get_or_insert(value);
    }

    // Let the target sampler apply min-p, so that MTP can still verify its draws.
    // Requests that need this struct for other reasons keep filtering there.
    pub fn fast_min_p(&self, decoding: &mut Decoding) {
        if decoding.temperature > 0.0 {
            decoding.min_p = self.min_p.unwrap_or_default() as f32;
        }
    }

    pub fn prepare(
        &self,
        ids: &[u32],
        decoding: Decoding,
        grammar: Option<Grammar>,
        top: Option<usize>,
    ) -> Result<Option<Box<Generation>>> {
        self.validate()?;
        ensure!(
            top.is_none_or(|n| n <= MAX_TOP),
            "expected 0 to 20 top logprobs"
        );
        let repetition = self.repetition_penalty.unwrap_or(1.0) as f32;
        let frequency = self.frequency_penalty.unwrap_or_default() as f32;
        let presence = self.presence_penalty.unwrap_or_default() as f32;
        let min_p = self.min_p.unwrap_or_default() as f32;
        let need_counts = repetition != 1.0 || frequency != 0.0 || presence != 0.0;
        let mut bias = None;
        if let Some(values) = &self.logit_bias {
            for (id, value) in values {
                if *value != 0.0 {
                    bias.get_or_insert_with(|| vec![0.0; VOCAB])[id.parse::<usize>()?] =
                        *value as f32;
                }
            }
        }
        let resample = grammar.is_some()
            || need_counts
            || bias.is_some()
            || (min_p > 0.0 && decoding.temperature > 0.0 && decoding.min_p == 0.0);
        if !resample && top.is_none() {
            return Ok(None);
        }
        let history = if need_counts {
            let mut counts = vec![0; VOCAB];
            if repetition != 1.0 {
                for &id in ids {
                    ensure!((id as usize) < VOCAB, "invalid prompt ID");
                    counts[id as usize] = IN_PROMPT;
                }
            }
            Some(counts)
        } else {
            None
        };
        Ok(Some(Box::new(Generation {
            options: Options {
                seed: decoding.seed,
                position: 0,
                temperature: decoding.temperature,
                top_k: if decoding.top_k > 0 {
                    decoding.top_k
                } else {
                    VOCAB as i32
                },
                top_p: if decoding.temperature > 0.0 {
                    decoding.top_p
                } else {
                    1.0
                },
                min_p,
                repetition,
                frequency,
                presence,
                mask_eos: 0,
                top_n: top.map_or(-1, |n| n as i32),
                original: -1,
            },
            min_tokens: decoding.min_tokens,
            grammar,
            history,
            bias,
            resample,
        })))
    }
}

// Keep these in sync with advanced::{Options,Result} in cuda/advanced.cuh.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Options {
    seed: u64,
    position: i32,
    temperature: f32,
    top_k: i32,
    top_p: f64,
    min_p: f32,
    repetition: f32,
    frequency: f32,
    presence: f32,
    mask_eos: i32,
    top_n: i32,
    original: i32,
}

#[repr(C)]
#[derive(Default, Debug)]
pub struct Selection {
    pub token: i32,
    pub logprob: f32,
    pub count: i32,
    pub ids: [i32; MAX_TOP],
    pub logprobs: [f32; MAX_TOP],
}
const _: () = assert!(size_of::<Options>() == 64 && size_of::<Selection>() == 172);

impl Selection {
    pub fn record(&self, tok: &Tekken) -> Result<Value> {
        let entry = |id, score| -> Result<Value> {
            let bytes = tok.piece(id)?;
            Ok(json!({"token":String::from_utf8_lossy(bytes), "bytes":bytes, "logprob":score}))
        };
        let mut data = entry(self.token as u32, self.logprob)?;
        let mut top = Vec::new();
        for i in 0..self.count as usize {
            top.push(entry(self.ids[i] as u32, self.logprobs[i])?);
        }
        data["top_logprobs"] = Value::Array(top);
        Ok(data)
    }
}

pub struct Generation {
    options: Options,
    min_tokens: usize,
    grammar: Option<Grammar>,
    history: Option<Vec<u32>>,
    bias: Option<Vec<f32>>,
    resample: bool,
}

// Shared with cuda/sparse_draft.cuh. A zero count selects the normal
// proposal graph. All padding IDs are zero because GEMV reads 256 rows.
#[repr(C)]
pub(crate) struct SparseDraft {
    seed: u64,
    position: i32,
    temperature: f32,
    pub(crate) count: usize,
    ids: [u32; 256],
}
const _: () = assert!(size_of::<SparseDraft>() == 1048);

impl SparseDraft {
    pub(crate) const EMPTY: Self = Self {
        seed: 0,
        position: 0,
        temperature: 0.,
        count: 0,
        ids: [0; 256],
    };

    fn from_mask(mask: &[u32], opt: Options, min_tokens: usize) -> Self {
        let mut draft = Self {
            seed: opt.seed,
            position: opt.position,
            temperature: if opt.top_k == 1 || opt.top_p == 0. {
                0.
            } else {
                opt.temperature
            },
            ..Self::EMPTY
        };
        for (i, &word) in mask.iter().enumerate() {
            let mut bits = word;
            if i == 0 && (opt.position as usize) < min_tokens {
                bits &= !(1 << crate::chat::EOS);
            }
            while bits != 0 {
                if draft.count == draft.ids.len() {
                    return Self::EMPTY;
                }
                draft.ids[draft.count] = i as u32 * 32 + bits.trailing_zeros();
                draft.count += 1;
                bits &= bits - 1;
            }
        }
        draft
    }
}

impl Generation {
    pub(crate) fn sparse_draft(&mut self) -> Result<SparseDraft> {
        if self.bias.is_some() || !self.can_pair() {
            return Ok(SparseDraft::EMPTY);
        }
        let mask = self.grammar.as_mut().unwrap().mask_words()?;
        Ok(SparseDraft::from_mask(mask, self.options, self.min_tokens))
    }

    pub fn can_pair(&self) -> bool {
        self.grammar.is_some() && self.history.is_none() && self.options.top_n < 0
    }

    pub fn grammar_mut(&mut self) -> Option<&mut Grammar> {
        self.grammar.as_mut()
    }

    // Keep the 7.2.2 prediction when only inspecting logprobs. Otherwise the
    // normal head still checks routing and logits, but skip its random draw.
    pub fn target(&self, decoding: Decoding) -> Decoding {
        if self.resample {
            Decoding {
                min_tokens: decoding.min_tokens,
                ..Decoding::default()
            }
        } else {
            decoding
        }
    }

    pub fn select(
        &mut self,
        engine: &mut Engine,
        row: usize,
        original: u32,
    ) -> Result<(u32, Option<Selection>)> {
        let mask = self.grammar.as_mut().map(Grammar::mask).transpose()?;
        let opt = &mut self.options;
        opt.mask_eos = ((opt.position as usize) < self.min_tokens).into();
        opt.original = if self.resample { -1 } else { original as i32 };
        let result = engine.select(
            row,
            *opt,
            mask.as_deref(),
            self.bias.as_deref(),
            self.history.as_deref(),
        )?;
        ensure!(
            (0..VOCAB as i32).contains(&result.token),
            "invalid CUDA token"
        );
        let id = result.token as u32;
        if let Some(grammar) = &mut self.grammar {
            ensure!(
                mask.as_ref()
                    .is_some_and(|m| m[id as usize / 32] & (1 << (id % 32)) != 0),
                "grammar mask mismatch"
            );
            grammar.advance(id)?;
        }
        if let Some(counts) = &mut self.history {
            counts[id as usize] += 1;
        }
        opt.position += 1;
        ensure!(
            (0..=opt.top_n.max(0)).contains(&result.count)
                && result.logprob.is_finite()
                && result.logprobs[..result.count as usize]
                    .iter()
                    .all(|p| p.is_finite()),
            "invalid CUDA logprobs"
        );
        Ok((id, (opt.top_n >= 0).then_some(result)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_draft_keeps_vocabulary_order_and_excludes_early_eos() {
        let mut mask = vec![0u32; VOCAB / 32];
        let mut opt = Options {
            seed: u64::MAX,
            position: 17,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.,
            repetition: 1.,
            frequency: 0.,
            presence: 0.,
            mask_eos: 0,
            top_n: -1,
            original: -1,
        };
        assert_eq!(SparseDraft::from_mask(&mask, opt, 0).count, 0);
        for id in [0, 2, 31, 32, 65536, 131072, 196608, VOCAB - 1] {
            mask[id / 32] |= 1 << (id % 32);
        }
        let draft = SparseDraft::from_mask(&mask, opt, 18);
        assert_eq!(draft.position, 17);
        assert_eq!(draft.seed, u64::MAX);
        assert_eq!(draft.temperature, 0.7);
        assert_eq!(draft.count, 7);
        assert_eq!(&draft.ids[..7], &[0, 31, 32, 65536, 131072, 196608, 262143]);
        assert!(draft.ids[7..].iter().all(|&id| id == 0));
        assert_eq!(SparseDraft::from_mask(&mask, opt, 17).count, 8);
        opt.top_p = 0.;
        assert_eq!(SparseDraft::from_mask(&mask, opt, 0).temperature, 0.);
        opt.top_p = 1.;
        opt.top_k = 1;
        assert_eq!(SparseDraft::from_mask(&mask, opt, 0).temperature, 0.);
        mask.fill(0);
        mask[..8].fill(u32::MAX);
        assert_eq!(SparseDraft::from_mask(&mask, opt, 0).count, 256);
        mask[VOCAB / 32 - 1] = 1 << 31;
        assert_eq!(SparseDraft::from_mask(&mask, opt, 0).count, 0);
        assert_eq!(SparseDraft::from_mask(&mask, opt, 18).ids[255], 262143);
        mask.fill(u32::MAX);
        assert_eq!(SparseDraft::from_mask(&mask, opt, 18).count, 0);
    }

    #[test]
    #[ignore = "GB10 and TEKKEN_JSON; uses synthetic logits, no model weights"]
    fn tekken_grammar_masks_cuda_even_when_eos_dominates() -> Result<()> {
        let tok = Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").expect("set TEKKEN_JSON"),
        ))?;
        let format = json!({"type":"json_schema","json_schema":{
            "name":"capital","strict":true,"schema":{"type":"object","properties":{
                "city":{"type":"string","enum":["Paris"]}},
                "required":["city"],"additionalProperties":false}}});
        let controls: Controls = serde_json::from_value(json!({"min_p":0.1,
            "logit_bias":{"2":100.0},"repetition_penalty":1.1}))?;
        let mut engine = Engine::sampler_fixture()?;
        for temp in [0.0, 0.7] {
            let grammar = Grammar::compile(&tok, Some(&format), None)?;
            let decoding = Decoding::new(Some(temp), Some(42), Some(40), Some(0.9))?;
            let mut state = controls.prepare(&[1], decoding, grammar, Some(3))?.unwrap();
            let mut ids = Vec::new();
            tok.encode(r#"{"city": "Paris"}"#, &mut ids)?;
            ids.push(2);
            for id in ids {
                engine.prefer_token(id)?;
                let (selected, scores) = state.select(&mut engine, 1, 2)?;
                assert_eq!(selected, id);
                let scores = scores.unwrap();
                assert_eq!(scores.ids[0], id as i32);
                assert!(scores.logprob > -0.001 && scores.logprob <= 0.0);
            }
        }
        Ok(())
    }

    #[test]
    fn neutral_options_keep_speculation() {
        let controls: Controls = serde_json::from_value(json!({"repetition_penalty":1,
            "min_p":0, "presence_penalty":0, "logit_bias":{"12":0}}))
        .unwrap();
        assert!(
            controls
                .prepare(&[1], Decoding::default(), None, None)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn fast_min_p_keeps_speculation_unless_the_scores_change() -> Result<()> {
        let controls: Controls = serde_json::from_value(json!({"min_p":0.005}))?;
        let sampled = Decoding::new(Some(1.0), Some(42), None, None)?;
        // Off by default: every token goes through the advanced sampler.
        assert!(controls.prepare(&[1], sampled, None, None)?.is_some());
        let mut fast = sampled;
        controls.fast_min_p(&mut fast);
        assert_eq!(fast.min_p, 0.005);
        assert!(controls.prepare(&[1], fast, None, None)?.is_none());
        // Token scores are read after the target has already drawn with min-p.
        let scored = controls.prepare(&[1], fast, None, Some(2))?.unwrap();
        assert!(!scored.resample && scored.target(fast).min_p == 0.005);
        // Penalties change the scores first, so min-p has to follow them.
        let both: Controls = serde_json::from_value(json!({"min_p":0.005,"presence_penalty":0.5}))?;
        let state = both.prepare(&[1], fast, None, None)?.unwrap();
        assert!(state.resample && state.options.min_p == 0.005);
        assert_eq!(state.target(fast).min_p, 0.0);
        let mut greedy = Decoding::default();
        controls.fast_min_p(&mut greedy);
        assert_eq!(greedy.min_p, 0.0);
        Ok(())
    }

    #[test]
    fn default_min_p_only_fills_a_missing_value() -> Result<()> {
        for (body, expected) in [
            (json!({}), 0.005),
            (json!({"min_p":null}), 0.005),
            (json!({"min_p":0}), 0.0),
            (json!({"min_p":0.1}), 0.1),
        ] {
            let mut controls: Controls = serde_json::from_value(body)?;
            controls.default_min_p(0.005);
            assert_eq!(controls.min_p, Some(expected));
        }
        Ok(())
    }

    #[test]
    fn counts_are_per_request_and_distinguish_prompt_from_generated_tokens() {
        let controls: Controls = serde_json::from_value(json!({"repetition_penalty":1.1,
            "frequency_penalty":0.5,"logit_bias":{"123":-90}}))
        .unwrap();
        let mut first = controls
            .prepare(&[1, 123, 123], Decoding::default(), None, Some(4))
            .unwrap()
            .unwrap();
        first.history.as_mut().unwrap()[123] += 2;
        let second = controls
            .prepare(&[1, 123], Decoding::default(), None, None)
            .unwrap()
            .unwrap();
        assert_eq!(second.history.unwrap()[123], IN_PROMPT);
        assert_eq!(second.bias.unwrap()[123], -90.0);
        assert_eq!(first.options.top_n, 4);
    }
}
