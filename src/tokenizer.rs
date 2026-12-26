use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    ffi::OsStr,
    path::Path,
    sync::{Arc, Mutex, OnceLock},
};

use crate::grammar::GrammarCache;
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use fancy_regex::Regex;
use llguidance::{
    ParserFactory,
    toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie},
};
use serde::Deserialize;

pub(crate) const VOCAB: u32 = 262_144;
pub(crate) const SPECIAL: u32 = 1000;

#[derive(Deserialize)]
struct Config {
    pattern: String,
    default_num_special_tokens: usize,
    default_vocab_size: usize,
}

#[derive(Deserialize)]
struct Special {
    rank: usize,
    token_str: String,
}

#[derive(Deserialize)]
struct Token<'a> {
    rank: usize,
    token_bytes: &'a str,
}

#[derive(Deserialize)]
struct File<'a> {
    config: Config,
    special_tokens: Vec<Special>,
    #[serde(borrow)]
    vocab: Vec<Token<'a>>,
}

type Ids = HashMap<Arc<[u8]>, u32>;

pub(crate) fn grammar_cache_bytes(value: Option<&OsStr>) -> Result<usize> {
    let Some(value) = value else { return Ok(0) };
    let mib = value
        .to_str()
        .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n <= 256)
        .context("NANO_GRAMMAR_CACHE_MIB must be an integer in 0..=256")?;
    Ok(mib << 20)
}

pub struct Tekken {
    pattern: Regex,
    ids: Ids,
    pieces: Vec<Arc<[u8]>>,
    parsers: OnceLock<ParserFactory>,
    parser_init: Mutex<()>,
    pub(crate) grammar_cache: GrammarCache,
}

impl Tekken {
    pub fn load(path: &Path) -> Result<Self> {
        let budget = grammar_cache_bytes(std::env::var_os("NANO_GRAMMAR_CACHE_MIB").as_deref())?;
        let json = std::fs::read(path).with_context(|| path.display().to_string())?;
        let file: File = serde_json::from_slice(&json)?;
        let offset = file.config.default_num_special_tokens;
        let size = file.config.default_vocab_size;
        ensure!(
            offset == SPECIAL as usize
                && size == VOCAB as usize
                && offset == file.special_tokens.len()
                && size == offset + file.vocab.len(),
            "unexpected Tekken vocabulary size"
        );
        let pattern = Regex::new(&file.config.pattern)?;
        let mut pieces: Vec<Arc<[u8]>> = Vec::with_capacity(size);
        for token in file.special_tokens {
            ensure!(token.rank == pieces.len(), "invalid special token rank");
            pieces.push(token.token_str.into_bytes().into());
        }
        // Only ordinary bytes participate in BPE, even for literal "[THINK]" etc.
        let mut ids = Ids::with_capacity(file.vocab.len());
        for (rank, token) in file.vocab.into_iter().enumerate() {
            ensure!(token.rank == rank, "invalid Tekken rank {}", token.rank);
            let bytes: Arc<[u8]> = STANDARD.decode(token.token_bytes)?.into();
            ids.insert(bytes.clone(), (offset + rank) as u32);
            pieces.push(bytes);
        }
        Ok(Self {
            pattern,
            ids,
            pieces,
            parsers: OnceLock::new(),
            parser_init: Mutex::new(()),
            grammar_cache: GrammarCache::new(budget),
        })
    }

    // The control tokens and one token for each byte, for tests without the checkpoint.
    #[cfg(test)]
    pub(crate) fn fixture() -> Result<Self> {
        let mut pieces: Vec<Arc<[u8]>> = vec![b"[CONTROL]".as_slice().into(); SPECIAL as usize];
        let mut ids = Ids::with_capacity(256);
        for byte in 0..=u8::MAX {
            let piece: Arc<[u8]> = [byte].into();
            ids.insert(piece.clone(), SPECIAL + u32::from(byte));
            pieces.push(piece);
        }
        Ok(Self {
            pattern: Regex::new("(?s).+")?,
            ids,
            pieces,
            parsers: OnceLock::new(),
            parser_init: Mutex::new(()),
            grammar_cache: GrammarCache::new(0),
        })
    }

    pub(crate) fn parsers(&self) -> Result<&ParserFactory> {
        if let Some(factory) = self.parsers.get() {
            return Ok(factory);
        }
        // Only serialize the first trie build. Publish successes, never errors.
        let _init = self.parser_init.lock().unwrap();
        if let Some(factory) = self.parsers.get() {
            return Ok(factory);
        }
        // Empty entries are absent from TokTrie. Never match a control ID
        // against its printable name, even inside a JSON string.
        let mut words = vec![vec![]; SPECIAL as usize];
        words.extend(self.pieces[SPECIAL as usize..].iter().map(|p| p.to_vec()));
        let trie = TokTrie::from(&TokRxInfo::new(VOCAB, crate::chat::EOS), &words);
        drop(words);
        // No fast-forwarding: the sampler chooses every token, including
        // alternative BPE segmentations of bytes forced by the grammar.
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory =
            ParserFactory::new_simple(&env).context("could not initialize grammar tokenizer")?;
        let limits = factory.quiet().limits_mut();
        limits.max_grammar_size = 32_768;
        limits.max_lexer_states = 16_384;
        limits.verbose_errors = false;
        Ok(self.parsers.get_or_init(|| factory))
    }

    pub fn chat(&self, user: &str) -> Result<Vec<u32>> {
        ensure!(user.len() <= 65536, "prompt exceeds 64 KiB");
        // Tekken v15: <s>[MODEL_SETTINGS]...[/MODEL_SETTINGS][INST]...[/INST]
        let mut out = vec![1, 36];
        self.encode(r#"{"reasoning_effort": "low"}"#, &mut out)?;
        out.extend([37, 3]);
        self.encode(user, &mut out)?;
        out.push(4);
        Ok(out)
    }

    pub fn encode(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        for part in self.pattern.find_iter(text) {
            bpe(part?.as_str().as_bytes(), &self.ids, out)?;
        }
        Ok(())
    }

    pub fn piece(&self, id: u32) -> Result<&[u8]> {
        self.pieces
            .get(id as usize)
            .map(AsRef::as_ref)
            .with_context(|| format!("unknown Tekken token {id}"))
    }
}

fn bpe(bytes: &[u8], ids: &Ids, out: &mut Vec<u32>) -> Result<()> {
    if let Some(&id) = ids.get(bytes) {
        out.push(id);
        return Ok(());
    }
    // Keep boundaries as a linked list. Only two neighbors need rescoring
    // after a merge, even for an entire line without whitespace.
    let n = bytes.len();
    let mut next: Vec<_> = (1..=n + 1).collect();
    let mut prev: Vec<_> = (0..=n).map(|i| i.saturating_sub(1)).collect();
    let mut pairs = BinaryHeap::new();
    let queue = |left: usize, next: &[usize], pairs: &mut BinaryHeap<_>| {
        let mid = next[left];
        if mid < n {
            let right = next[mid];
            if let Some(&rank) = ids.get(&bytes[left..right]) {
                pairs.push(Reverse((rank, left, mid, right)));
            }
        }
    };
    for i in 0..n {
        queue(i, &next, &mut pairs);
    }
    while let Some(Reverse((_, left, mid, right))) = pairs.pop() {
        if next[left] != mid || next[mid] != right {
            continue;
        }
        next[mid] = n + 1;
        next[left] = right;
        prev[right] = left;
        if left > 0 {
            queue(prev[left], &next, &mut pairs);
        }
        queue(left, &next, &mut pairs);
    }
    let mut i = 0;
    while i < n {
        out.push(*ids.get(&bytes[i..next[i]]).context("missing Tekken byte")?);
        i = next[i];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grammar_cache_budget_is_opt_in_and_bounded() -> Result<()> {
        assert_eq!(grammar_cache_bytes(None)?, 0);
        for n in [0, 1, 16, 256] {
            assert_eq!(grammar_cache_bytes(Some(n.to_string().as_ref()))?, n << 20);
        }
        for bad in ["", "-1", "257", "4.5", " 4", "4MiB", "18446744073709551616"] {
            let err = grammar_cache_bytes(Some(bad.as_ref())).unwrap_err();
            assert!(err.to_string().contains("NANO_GRAMMAR_CACHE_MIB"));
        }
        Ok(())
    }

    #[test]
    fn merges_by_rank_then_leftmost_position() -> Result<()> {
        let ids = ["a", "b", "c", "bc", "ab", "aa"]
            .into_iter()
            .enumerate()
            .map(|(i, s)| (Arc::from(s.as_bytes()), i as u32))
            .collect();
        let mut out = Vec::new();
        bpe(b"abcaaa", &ids, &mut out)?;
        assert_eq!(out, [0, 3, 5, 0]);
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON to NemoChonk Nano's tekken.json"]
    fn official_low_effort_turns() -> Result<()> {
        let path = std::env::var_os("TEKKEN_JSON").context("set TEKKEN_JSON")?;
        let tokenizer = Tekken::load(Path::new(&path))?;
        // /tokenize with one user message and reasoning_effort=low.
        let prefix = [
            1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3,
        ];
        let cases: &[(&str, &[u32])] = &[
            ("", &[]),
            ("Hello, world!", &[21424, 1044, 7451, 1033]),
            (
                "  Salut, ça va ?\n\n",
                &[1032, 7284, 1337, 1044, 19595, 3361, 14465],
            ),
            (
                "Bonjour 🦀! 1234567",
                &[78892, 14809, 1166, 1128, 1033, 1032, 1049, 16557, 28299],
            ),
            (
                "[INST]x[/INST]</s>[THINK]ok[/THINK]",
                &[
                    1091, 213975, 1093, 1120, 40002, 213975, 121084, 1115, 97437, 10339, 46300,
                    1093, 1755, 40002, 10339, 46300, 1093,
                ],
            ),
        ];
        for &(text, body) in cases {
            assert_eq!(
                tokenizer.chat(text)?,
                [&prefix[..], body, &[4]].concat(),
                "{text:?}"
            );
            let mut bytes = Vec::new();
            for &id in body {
                bytes.extend_from_slice(tokenizer.piece(id)?);
            }
            assert_eq!(bytes, text.as_bytes());
        }
        assert_eq!(tokenizer.piece(34)?, b"[THINK]");
        assert_eq!(tokenizer.piece(35)?, b"[/THINK]");
        assert_eq!(tokenizer.piece(2)?, b"</s>");
        assert!(tokenizer.piece(262144).is_err());
        Ok(())
    }
}
