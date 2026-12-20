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
const PARALLEL_ENCODE_MIN_BYTES: usize = 16 * 1024;
const PARALLEL_ENCODE_CHUNK_BYTES: usize = 8 * 1024;
const PARALLEL_ENCODE_MAX_THREADS: usize = 8;

// Exact Tekken v15 regex pattern. When a checkpoint matches this pattern,
// newline boundaries that cannot be crossed by any branch allow exact
// parallel chunk tokenization with zero token divergence.
const TEKKEN_V15_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
    r"|\p{N}{1,2}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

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
    exact_v15: bool,
    v15_regex_pool: Mutex<Vec<Regex>>,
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
        let exact_v15 = file.config.pattern == TEKKEN_V15_PATTERN;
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
            exact_v15,
            v15_regex_pool: Mutex::new(Vec::new()),
            ids,
            pieces,
            parsers: OnceLock::new(),
            parser_init: Mutex::new(()),
            grammar_cache: GrammarCache::new(budget),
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
        if text.len() >= PARALLEL_ENCODE_MIN_BYTES {
            let max_threads = std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(PARALLEL_ENCODE_MAX_THREADS)
                .min(text.len() / PARALLEL_ENCODE_CHUNK_BYTES);
            if max_threads > 1 {
                return self.encode_parallel(text, max_threads, out);
            }
        }
        let mut scratch = BpeScratch::default();
        if self.exact_v15 && text.is_ascii() {
            return self.encode_v15_ascii(text.as_bytes(), &mut scratch, out);
        }
        self.encode_chunk_regex(&self.pattern, text, &mut scratch, out)
    }

    pub fn encode_serial(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut scratch = BpeScratch::default();
        self.encode_chunk_regex(&self.pattern, text, &mut scratch, out)
    }

    fn take_v15_regex(&self) -> Result<Regex> {
        if let Some(re) = self.v15_regex_pool.lock().unwrap().pop() {
            return Ok(re);
        }
        Ok(Regex::new(TEKKEN_V15_PATTERN)?)
    }

    fn return_v15_regex(&self, re: Regex) {
        let mut pool = self.v15_regex_pool.lock().unwrap();
        if pool.len() < PARALLEL_ENCODE_MAX_THREADS {
            pool.push(re);
        }
    }

    fn encode_v15_chunk(
        &self,
        text: &str,
        scratch: &mut BpeScratch,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        if text.is_ascii() {
            return self.encode_v15_ascii(text.as_bytes(), scratch, out);
        }
        // Use a dedicated per-worker Regex to avoid fancy_regex internal cache contention.
        let re = self.take_v15_regex()?;
        let res = self.encode_chunk_regex(&re, text, scratch, out);
        self.return_v15_regex(re);
        res
    }

    fn encode_v15_ascii(
        &self,
        bytes: &[u8],
        scratch: &mut BpeScratch,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let mut i = 0;
        while i < bytes.len() {
            let end = scan_v15_ascii_next(bytes, i);
            bpe_with_scratch(&bytes[i..end], &self.ids, scratch, out)?;
            i = end;
        }
        Ok(())
    }

    pub fn encode_parallel(&self, text: &str, threads: usize, out: &mut Vec<u32>) -> Result<()> {
        let threads = threads.max(1).min(PARALLEL_ENCODE_MAX_THREADS);
        if threads <= 1 || text.len() < PARALLEL_ENCODE_CHUNK_BYTES {
            let mut scratch = BpeScratch::default();
            if self.exact_v15 && text.is_ascii() {
                return self.encode_v15_ascii(text.as_bytes(), &mut scratch, out);
            }
            return self.encode_chunk_regex(&self.pattern, text, &mut scratch, out);
        }
        if self.exact_v15 {
            let chunks = split_v15_chunks(text, threads);
            if chunks.len() > 1 {
                let mut results: Vec<Result<Vec<u32>>> =
                    std::thread::scope(|scope| {
                        let handles: Vec<_> = chunks[1..]
                            .iter()
                            .map(|&chunk| {
                                scope.spawn(move || {
                                    let mut local = Vec::with_capacity(chunk.len() / 3);
                                    let mut scratch = BpeScratch::default();
                                    self.encode_v15_chunk(chunk, &mut scratch, &mut local)?;
                                    Ok(local)
                                })
                            })
                            .collect();
                        let mut first = Vec::with_capacity(chunks[0].len() / 3);
                        let mut scratch = BpeScratch::default();
                        let first_res = self
                            .encode_v15_chunk(chunks[0], &mut scratch, &mut first)
                            .map(|()| first);
                        let mut all = Vec::with_capacity(chunks.len());
                        all.push(first_res);
                        for h in handles {
                            all.push(h.join().expect("tokenizer worker panicked"));
                        }
                        all
                    });
                let total: usize = results
                    .iter()
                    .filter_map(|r| r.as_ref().ok().map(Vec::len))
                    .sum();
                out.reserve(total);
                for res in results.drain(..) {
                    out.extend_from_slice(&res?);
                }
                return Ok(());
            }
        }
        // Fallback when no safe newline boundaries exist (e.g. minified single-line JSON):
        // scan pieces once (using fast ASCII scanner if pure ASCII), then run BPE in parallel.
        let mut pieces = Vec::with_capacity(text.len() / 4);
        if self.exact_v15 && text.is_ascii() {
            let bytes = text.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                let end = scan_v15_ascii_next(bytes, i);
                pieces.push(&bytes[i..end]);
                i = end;
            }
        } else {
            for part in self.pattern.find_iter(text) {
                pieces.push(part?.as_str().as_bytes());
            }
        }
        if pieces.len() < 256 {
            let mut scratch = BpeScratch::default();
            for bytes in pieces {
                bpe_with_scratch(bytes, &self.ids, &mut scratch, out)?;
            }
            return Ok(());
        }
        let step = pieces.len().div_ceil(threads);
        let slices: Vec<&[&[u8]]> = pieces.chunks(step).collect();
        let results: Vec<Result<Vec<u32>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = slices[1..]
                .iter()
                .map(|&slice| {
                    scope.spawn(move || {
                        let mut local = Vec::with_capacity(slice.len());
                        let mut scratch = BpeScratch::default();
                        for &bytes in slice {
                            bpe_with_scratch(bytes, &self.ids, &mut scratch, &mut local)?;
                        }
                        Ok(local)
                    })
                })
                .collect();
            let mut first = Vec::with_capacity(slices[0].len());
            let mut scratch = BpeScratch::default();
            let mut first_res = Ok(());
            for &bytes in slices[0] {
                if let Err(err) = bpe_with_scratch(bytes, &self.ids, &mut scratch, &mut first) {
                    first_res = Err(err);
                    break;
                }
            }
            let mut all = Vec::with_capacity(slices.len());
            all.push(first_res.map(|()| first));
            for h in handles {
                all.push(h.join().expect("tokenizer BPE worker panicked"));
            }
            all
        });
        let total: usize = results
            .iter()
            .filter_map(|r| r.as_ref().ok().map(Vec::len))
            .sum();
        out.reserve(total);
        for res in results {
            out.extend_from_slice(&res?);
        }
        Ok(())
    }

    fn encode_chunk_regex(
        &self,
        pattern: &Regex,
        text: &str,
        scratch: &mut BpeScratch,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        for part in pattern.find_iter(text) {
            bpe_with_scratch(part?.as_str().as_bytes(), &self.ids, scratch, out)?;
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

#[derive(Default)]
struct BpeScratch {
    next: Vec<usize>,
    prev: Vec<usize>,
    pairs: BinaryHeap<Reverse<(u32, usize, usize, usize)>>,
}

#[inline]
fn is_ascii_regex_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

#[inline]
fn is_ascii_punct(b: u8) -> bool {
    !is_ascii_regex_ws(b) && !b.is_ascii_alphanumeric()
}

/// Exact zero-allocation pure-ASCII matcher for `TEKKEN_V15_PATTERN`.
/// Caller must ensure `bytes` is pure ASCII (`bytes.is_ascii()`) and `i < bytes.len()`.
fn scan_v15_ascii_next(bytes: &[u8], i: usize) -> usize {
    let n = bytes.len();
    let b0 = bytes[i];

    // Branches 1 & 2:
    //   [^\r\n\p{L}\p{N}]?[\p{Lu}...]*[\p{Ll}...]+
    // | [^\r\n\p{L}\p{N}]?[\p{Lu}...]+[\p{Ll}...]*
    let letter_start = if b0.is_ascii_alphabetic() {
        Some(i)
    } else if b0 != b'\r'
        && b0 != b'\n'
        && !b0.is_ascii_digit()
        && i + 1 < n
        && bytes[i + 1].is_ascii_alphabetic()
    {
        Some(i + 1)
    } else {
        None
    };
    if let Some(mut j) = letter_start {
        if bytes[j].is_ascii_lowercase() {
            j += 1;
            while j < n && bytes[j].is_ascii_lowercase() {
                j += 1;
            }
        } else {
            j += 1;
            while j < n && bytes[j].is_ascii_uppercase() {
                j += 1;
            }
            while j < n && bytes[j].is_ascii_lowercase() {
                j += 1;
            }
        }
        return j;
    }

    // Branches 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
    if b0.is_ascii_digit() {
        let mut j = i + 1;
        while j < n && bytes[j].is_ascii_digit() {
            j += 1;
        }
        let rem = (j - i) % 3;
        return i + if rem == 0 { 3 } else { rem };
    }

    // Branch 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    let punct_start = if is_ascii_punct(b0) {
        Some(i)
    } else if b0 == b' ' && i + 1 < n && is_ascii_punct(bytes[i + 1]) {
        Some(i + 1)
    } else {
        None
    };
    if let Some(mut j) = punct_start {
        j += 1;
        while j < n && is_ascii_punct(bytes[j]) {
            j += 1;
        }
        while j < n && matches!(bytes[j], b'\r' | b'\n' | b'/') {
            j += 1;
        }
        return j;
    }

    // Branches 6, 7, 8: \s*[\r\n]+ | \s+(?!\S) | \s+
    let mut j = i;
    let mut last_nl = None;
    while j < n && is_ascii_regex_ws(bytes[j]) {
        if bytes[j] == b'\r' || bytes[j] == b'\n' {
            last_nl = Some(j + 1);
        }
        j += 1;
    }
    if let Some(nl_end) = last_nl {
        return nl_end;
    }
    if j == n || j - i == 1 {
        j
    } else {
        j - 1
    }
}

// A byte offset `cut` after '\n' is a guaranteed zero-context match boundary for
// TEKKEN_V15_PATTERN whenever the following bytes cannot be absorbed by either
// `[\r\n/]*` (branch 5) or `\s*[\r\n]+` (branch 6).
fn is_v15_safe_cut(bytes: &[u8], cut: usize) -> bool {
    if cut == 0 || cut >= bytes.len() || bytes[cut - 1] != b'\n' {
        return false;
    }
    let b = bytes[cut];
    if b.is_ascii_graphic() && b != b'/' {
        return true;
    }
    if b == b' ' || b == b'\t' {
        let mut j = cut + 1;
        while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
            j += 1;
        }
        return j < bytes.len() && bytes[j].is_ascii_graphic();
    }
    false
}

fn split_v15_chunks(text: &str, target_chunks: usize) -> Vec<&str> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    if target_chunks <= 1 || len == 0 {
        return vec![text];
    }
    let mut chunks = Vec::with_capacity(target_chunks);
    let mut start = 0;
    for k in 1..target_chunks {
        let target = (len * k) / target_chunks;
        if target <= start {
            continue;
        }
        let search_start = target.max(start + 1);
        let search_end = ((len * (k + 1)) / target_chunks).min(len);
        let mut found = None;
        for pos in search_start..search_end {
            if is_v15_safe_cut(bytes, pos) {
                found = Some(pos);
                break;
            }
        }
        if let Some(cut) = found {
            chunks.push(&text[start..cut]);
            start = cut;
        }
    }
    if start < len {
        chunks.push(&text[start..]);
    }
    chunks
}

#[cfg(test)]
fn bpe(bytes: &[u8], ids: &Ids, out: &mut Vec<u32>) -> Result<()> {
    let mut scratch = BpeScratch::default();
    bpe_with_scratch(bytes, ids, &mut scratch, out)
}

fn bpe_with_scratch(
    bytes: &[u8],
    ids: &Ids,
    scratch: &mut BpeScratch,
    out: &mut Vec<u32>,
) -> Result<()> {
    if let Some(&id) = ids.get(bytes) {
        out.push(id);
        return Ok(());
    }
    // Keep boundaries as a linked list. Only two neighbors need rescoring
    // after a merge, even for an entire line without whitespace.
    let n = bytes.len();
    scratch.next.clear();
    scratch.next.extend(1..=n + 1);
    scratch.prev.clear();
    scratch.prev.push(0);
    scratch.prev.extend(0..n);
    scratch.pairs.clear();
    let next = &mut scratch.next;
    let prev = &mut scratch.prev;
    let pairs = &mut scratch.pairs;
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
        queue(i, next, pairs);
    }
    while let Some(Reverse((_, left, mid, right))) = pairs.pop() {
        if next[left] != mid || next[mid] != right {
            continue;
        }
        next[mid] = n + 1;
        next[left] = right;
        prev[right] = left;
        if left > 0 {
            queue(prev[left], next, pairs);
        }
        queue(left, next, pairs);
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

    #[test]
    fn v15_safe_cuts_preserve_exact_regex_segmentation() -> Result<()> {
        let re = Regex::new(TEKKEN_V15_PATTERN)?;
        let corpus = concat!(
            "fn main() {\n",
            "    let x = 1234567890;\n",
            "    // comment\n",
            "!\n/slash\n",
            "!\n /spaced_slash\n",
            "\n   \n\t\n",
            "  \r\n  indented\n",
            "Bonjour 🦀! café naïve résumé\n",
            "\n\t/tab_slash\n",
            "{\"key\":\"value\",\"nums\":[1,23,456,7890,123456]}\n",
            "[INST]hello[/INST]</s>[THINK]ok[/THINK]\n",
            "trailing spaces   \n",
            "   leading spaces\n",
            "a\nb\nc\n!\n?\n:\n/\n//\n///\n",
        );
        let full: Vec<&str> = re
            .find_iter(corpus)
            .map(|m| Ok(m?.as_str()))
            .collect::<Result<_>>()?;
        let bytes = corpus.as_bytes();
        let mut safe_cuts = 0usize;
        for cut in 1..bytes.len() {
            if is_v15_safe_cut(bytes, cut) {
                safe_cuts += 1;
                let mut split_pieces = Vec::new();
                for part in [&corpus[..cut], &corpus[cut..]] {
                    for m in re.find_iter(part) {
                        split_pieces.push(m?.as_str());
                    }
                }
                assert_eq!(split_pieces, full, "regex divergence at safe cut {cut}");
            }
        }
        assert!(safe_cuts >= 10, "expected safe cuts, found {safe_cuts}");
        let chunks = split_v15_chunks(corpus, 6);
        assert!(chunks.len() > 1);
        let mut chunked_pieces = Vec::new();
        for chunk in chunks {
            for m in re.find_iter(chunk) {
                chunked_pieces.push(m?.as_str());
            }
        }
        assert_eq!(chunked_pieces, full);
        Ok(())
    }

    #[test]
    fn v15_ascii_scanner_matches_regex_exhaustively() -> Result<()> {
        let re = Regex::new(TEKKEN_V15_PATTERN)?;
        let check = |s: &str| -> Result<()> {
            assert!(s.is_ascii());
            let expected: Vec<&str> = re
                .find_iter(s)
                .map(|m| Ok(m?.as_str()))
                .collect::<Result<_>>()?;
            let bytes = s.as_bytes();
            let mut got = Vec::new();
            let mut i = 0;
            while i < bytes.len() {
                let end = scan_v15_ascii_next(bytes, i);
                assert!(end > i && end <= bytes.len(), "bad advance on {s:?} at {i}");
                got.push(&s[i..end]);
                i = end;
            }
            assert_eq!(got, expected, "ASCII scanner mismatch on {s:?}");
            Ok(())
        };

        // Targeted tricky cases covering every alternation branch and boundary.
        for s in [
            "",
            " ",
            "   ",
            "   a",
            "   A",
            "   1234567",
            " !abc",
            "!abc",
            "!?.abc",
            "!\n/a",
            "!\n /a",
            "\n/a",
            " //\n/a",
            "   \n   foo",
            "a\r\n\t\x0b\x0c  b",
            "ABCdefGHIjkl",
            ".ABCdef",
            ".ABC",
            ".123",
            "\tfoo\x0bbar\x0cbaz",
            "{\"k\":\"v\",\"n\":[1,12,123,1234,12345,123456,1234567]}",
            "\x00a\x7fB!\r\n/\n\r ",
        ] {
            check(s)?;
        }

        // Deterministic PRNG fuzz across all 128 ASCII bytes (2,000 strings).
        let alphabet: &[u8] =
            b"abcXYZ01239 \t\r\n\x0b\x0c/!?.:,;{}[]()\"'_-+=\x00\x7f";
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..2000 {
            let len = (next_u64() % 48) as usize + 1;
            let mut buf = Vec::with_capacity(len);
            for _ in 0..len {
                let idx = (next_u64() as usize) % alphabet.len();
                buf.push(alphabet[idx]);
            }
            let s = std::str::from_utf8(&buf)?;
            check(s)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON to NemoChonk Nano's tekken.json"]
    fn parallel_encode_matches_serial_exactly() -> Result<()> {
        let path = std::env::var_os("TEKKEN_JSON").context("set TEKKEN_JSON")?;
        let tok = Tekken::load(Path::new(&path))?;
        assert!(tok.exact_v15, "expected Tekken v15 pattern");

        // 1. Multi-line code + prose + unicode + tricky punctuation/newlines (~64 KiB).
        let unit = concat!(
            "fn compute_norm(xs: &[f32], eps: f32) -> f32 {\n",
            "    // path: /usr/local/cuda/bin/nvcc\n",
            "!\n/slash_after_bang\n",
            "    let sum: f32 = xs.iter().map(|v| v * v).sum();\n",
            "    \n\t\n",
            "    println!(\"Bonjour 🦀! 1234567890 café\");\n",
            "    (sum / xs.len() as f32 + eps).sqrt()\n",
            "}\n",
        );
        let multiline = unit.repeat(250);
        // 2. Minified single-line JSON with zero newlines (~64 KiB) -> exercises parallel BPE fallback.
        let minified = r#"{"id":123456789,"text":"The quick brown fox jumps over 12345 lazy dogs 🦀","nested":[true,false,null,3.14159]},"#.repeat(600);

        for (name, text) in [("multiline", multiline.as_str()), ("minified", minified.as_str())] {
            let mut serial = Vec::new();
            tok.encode_serial(text, &mut serial)?;
            for threads in [2, 4, 8] {
                let mut parallel = Vec::new();
                tok.encode_parallel(text, threads, &mut parallel)?;
                assert_eq!(
                    parallel, serial,
                    "parallel tokenizer mismatch for {name} with {threads} threads"
                );
            }
            let mut auto = Vec::new();
            tok.encode(text, &mut auto)?;
            assert_eq!(auto, serial, "auto tokenizer mismatch for {name}");
        }
        Ok(())
    }
}
