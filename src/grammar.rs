//! The Nano wire protocol operates on control IDs. Only the JSON portions
//! enter llguidance, so literal text like "[ARGS]" has no control semantics.
use crate::{
    chat::{ARGS, Chat, END_THINK, EOS, THINK, TOOL_CALL},
    tokenizer::{SPECIAL, Tekken, VOCAB},
};
use anyhow::{Context, Result, bail, ensure};
use jsonschema::{PatternOptions, Validator};
use llguidance::{Matcher, api::TopLevelGrammar, toktrie::SimpleVob};
use serde::Deserialize;
use serde_json::{Value, json, value::RawValue};
use std::{
    collections::VecDeque,
    fmt::Write,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::Instant,
};

const MAX_SCHEMA_BYTES: usize = 64 * 1024;
const MAX_SCHEMA_NODES: usize = 512;
const MAX_PATTERN_BYTES: usize = 256 * 1024;
const MAX_TEMPLATES: usize = 32;
const MAX_TOOLS: usize = 32;

// Measure actual work, including failed attempts. A cache hit does not
// compile, and reading a prepared mask does not compute it again.
static COMPILE: Timing = Timing::new();
static MASK: Timing = Timing::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static EVICTIONS: AtomicU64 = AtomicU64::new(0);
static OVERSIZED: AtomicU64 = AtomicU64::new(0);

struct Timing {
    nanos: AtomicU64,
    count: AtomicU64,
}

impl Timing {
    const fn new() -> Self {
        Self {
            nanos: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    fn measure<T>(&self, f: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let result = f();
        self.nanos
            .fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        self.count.fetch_add(1, Relaxed);
        result
    }
}

pub(crate) fn write_metrics(out: &mut String) {
    for (name, value) in [
        ("hits", &HITS),
        ("misses", &MISSES),
        ("evictions", &EVICTIONS),
        ("oversized", &OVERSIZED),
    ] {
        writeln!(
            out,
            "# TYPE nosia_grammar_cache_{name}_total counter\nnosia_grammar_cache_{name}_total {}",
            value.load(Relaxed)
        )
        .unwrap();
    }
    for (name, timer) in [("compile", &COMPILE), ("mask", &MASK)] {
        let sum = timer.nanos.load(Relaxed) as f64 / 1e9;
        let count = timer.count.load(Relaxed);
        writeln!(
            out,
            "# TYPE nosia_grammar_{name}_seconds summary\n\
             nosia_grammar_{name}_seconds_sum {sum}\n\
             nosia_grammar_{name}_seconds_count {count}"
        )
        .unwrap();
    }
}

// Exact serialized keys: llguidance enables serde_json's preserve_order.
// Value equality would alias objects with different property order.
struct Entry {
    key: String,
    parser: Arc<JsonParser>,
    charge: usize,
}

#[derive(Default)]
struct Index {
    entries: VecDeque<Entry>, // least recently used first
    charged: usize,
}

impl Index {
    fn get(&mut self, key: &str) -> Option<Arc<JsonParser>> {
        let pos = self.entries.iter().rposition(|e| e.key == key)?;
        let entry = self.entries.remove(pos)?;
        let parser = entry.parser.clone();
        self.entries.push_back(entry);
        Some(parser)
    }
}

pub(crate) struct GrammarCache {
    budget: usize,
    index: Mutex<Index>,
}

impl GrammarCache {
    pub(crate) fn new(budget: usize) -> Self {
        Self {
            budget,
            index: Mutex::default(),
        }
    }

    fn get(&self, key: &str) -> Option<Arc<JsonParser>> {
        if self.budget == 0 {
            return None;
        }
        let hit = self.index.lock().unwrap().get(key);
        let counter = if hit.is_some() { &HITS } else { &MISSES };
        counter.fetch_add(1, Relaxed);
        hit
    }

    fn insert(&self, key: String, parser: Arc<JsonParser>, charge: usize) -> Arc<JsonParser> {
        if self.budget == 0 {
            return parser;
        }
        if charge > self.budget {
            OVERSIZED.fetch_add(1, Relaxed);
            return parser;
        }
        // Compilation, cloning the lexer and destroying retired parsers all
        // happen outside the index lock. Simultaneous misses may compile twice.
        let mut retired = Vec::new();
        let mut index = self.index.lock().unwrap();
        if let Some(winner) = index.get(&key) {
            return winner;
        }
        while index.entries.len() >= MAX_TEMPLATES || index.charged > self.budget - charge {
            let old = index.entries.pop_front().unwrap();
            index.charged -= old.charge;
            retired.push(old);
        }
        index.charged += charge;
        index.entries.push_back(Entry {
            key,
            parser: parser.clone(),
            charge,
        });
        drop(index);
        if !retired.is_empty() {
            EVICTIONS.fetch_add(retired.len() as u64, Relaxed);
        }
        parser
    }
}

// Check the wire representation before passing schemas through serde_json::Value:
// f64 would silently turn a bound like 1.00000000000000001 into 1.0.
pub fn check_request_numbers(body: &[u8]) -> Result<()> {
    #[derive(Deserialize)]
    struct Fields<'a> {
        #[serde(borrow)]
        response_format: Option<&'a RawValue>,
        #[serde(borrow)]
        tools: Option<&'a RawValue>,
        #[serde(borrow)]
        text: Option<&'a RawValue>,
    }
    let fields: Fields = serde_json::from_slice(body)?;
    for raw in [fields.response_format, fields.tools, fields.text]
        .into_iter()
        .flatten()
    {
        check_constraint_numbers(raw.get().as_bytes())?;
    }
    Ok(())
}

fn decimal(value: &str) -> Result<(String, i32)> {
    let (mantissa, exp) = value.split_once(['e', 'E']).unwrap_or((value, "0"));
    let exp = exp
        .parse::<i32>()
        .context("excessive JSON number precision")?;
    ensure!(
        (-1000..=1000).contains(&exp),
        "excessive JSON number precision"
    );
    let (whole, fraction) = mantissa
        .trim_start_matches('-')
        .split_once('.')
        .unwrap_or((mantissa.trim_start_matches('-'), ""));
    let digits = format!("{whole}{fraction}");
    let significant = digits.trim_end_matches('0');
    let shift = digits.len() as i32 - significant.len() as i32 - fraction.len() as i32;
    Ok((
        significant.trim_start_matches('0').to_owned(),
        if significant.is_empty() {
            0
        } else {
            exp + shift
        },
    ))
}

pub(crate) fn check_constraint_numbers(bytes: &[u8]) -> Result<()> {
    check_numbers(bytes, |number| {
        let parsed = number.parse::<f64>()?;
        Ok(parsed.is_finite() && decimal(number)? == decimal(&parsed.to_string())?)
    })
}

pub(crate) fn check_tool_numbers(bytes: &[u8]) -> Result<()> {
    check_numbers(bytes, |number| {
        // Value preserves 64-bit integers but falls back to f64 on overflow.
        if !number.contains(['.', 'e', 'E']) {
            return Ok(number.parse::<u64>().is_ok() || number.parse::<i64>().is_ok());
        }
        // serde_json and the prompt's JsonText formatter can break decimal ties differently.
        let parsed: f64 = serde_json::from_str(number)?;
        let original = decimal(number)?;
        Ok(original == decimal(&serde_json::to_string(&parsed)?)?
            && original == decimal(&format!("{parsed:?}"))?)
    })
}

// Called only on parsed JSON. Skip quoted strings including escaped quotes.
fn check_numbers(bytes: &[u8], preserves: impl Fn(&str) -> Result<bool>) -> Result<()> {
    let mut i = 0;
    let mut string = false;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => string = !string,
            b'\\' if string => i += 1,
            b'-' | b'0'..=b'9' if !string => {
                let start = i;
                while i < bytes.len()
                    && matches!(bytes[i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
                {
                    i += 1;
                }
                ensure!(i - start <= 64, "excessive JSON number precision");
                let number = str::from_utf8(&bytes[start..i])?;
                ensure!(preserves(number)?, "JSON number loses precision");
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    Ok(())
}

// llguidance converts numeric constraints to f64 and expands compound
// constants into nested schemas. Avoid rounding integers or bypassing limits.
fn check_literal(value: &Value, depth: usize) -> Result<()> {
    ensure!(depth <= 16, "JSON schema literal too deep");
    match value {
        Value::Array(values) => {
            ensure!(values.len() <= 256, "JSON schema literal too large");
            for v in values {
                check_literal(v, depth + 1)?;
            }
        }
        Value::Object(map) => {
            ensure!(map.len() <= 128, "JSON schema literal too large");
            for v in map.values() {
                check_literal(v, depth + 1)?;
            }
        }
        Value::Number(n) => ensure!(
            n.as_f64()
                .is_some_and(|x| x.abs() < 9_007_199_254_740_992.0),
            "JSON schema number outside safe range"
        ),
        _ => {}
    }
    Ok(())
}

fn response_schema(format: &Value) -> Result<Option<Value>> {
    let kind = format["type"]
        .as_str()
        .context("missing response_format type")?;
    let fields = format.as_object().context("invalid response_format")?;
    ensure!(
        fields
            .keys()
            .all(|k| k == "type" || (kind == "json_schema" && k == "json_schema")),
        "unsupported response_format field"
    );
    match kind {
        "text" => Ok(None),
        "json_object" => Ok(Some(json!({"type":"object"}))),
        "json_schema" => {
            let spec = format["json_schema"]
                .as_object()
                .context("missing json_schema")?;
            for (key, value) in spec {
                match key.as_str() {
                    "schema" => ensure!(value.is_object(), "expected a JSON Schema object"),
                    "name" | "description" => {
                        ensure!(value.is_string(), "invalid json_schema {key}")
                    }
                    "strict" => ensure!(value.is_boolean(), "expected boolean json_schema strict"),
                    _ => bail!("unsupported json_schema field: {key}"),
                }
            }
            Ok(Some(
                spec.get("schema")
                    .context("missing json_schema.schema")?
                    .clone(),
            ))
        }
        _ => bail!("unsupported response_format type"),
    }
}

// Draft 2020-12 allows 2.0 as a count. Only normalize keywords in schema
// positions; property names, examples, const and enum are user data.
fn normalize_cardinality(schema: &mut Value, depth: usize) -> Result<()> {
    ensure!(depth <= 16, "JSON schema too complex or recursive");
    let Some(fields) = schema.as_object_mut() else {
        return Ok(());
    };
    for (name, value) in fields {
        let visit = |child: &mut Value| normalize_cardinality(child, depth + 1);
        match name.as_str() {
            "minItems" | "maxItems" | "minProperties" | "maxProperties" | "minLength"
            | "maxLength" => {
                if let Some(n) = value.as_f64()
                    && (0.0..=65536.).contains(&n)
                    && n.fract() == 0.
                {
                    *value = Value::from(n as u64);
                }
            }
            "$defs" | "definitions" | "properties" => {
                if let Some(map) = value.as_object_mut() {
                    map.values_mut().try_for_each(visit)?;
                }
            }
            "prefixItems" | "anyOf" | "allOf" => {
                if let Some(children) = value.as_array_mut() {
                    children.iter_mut().try_for_each(visit)?;
                }
            }
            "items" | "additionalProperties" => visit(value)?,
            _ => {}
        }
    }
    Ok(())
}

// Neither library treats unknown JSON Schema keywords as errors. Check the
// subset explicitly, including otherwise unused definitions. Charge references
// against both the depth and node limits to bound cycles and repeated expansion.
fn check_schema(
    root: &Value,
    schema: &Value,
    depth: usize,
    fuel: &mut usize,
    patterns: &mut usize,
) -> Result<()> {
    ensure!(
        depth <= 16 && *fuel > 0,
        "JSON schema too complex or recursive"
    );
    *fuel -= 1;
    if schema.is_boolean() {
        return Ok(());
    }
    for (key, v) in schema.as_object().context("invalid JSON schema")? {
        let mut visit = |v| check_schema(root, v, depth + 1, fuel, patterns);
        match key.as_str() {
            "$schema" => ensure!(
                v == "https://json-schema.org/draft/2020-12/schema",
                "unsupported schema draft"
            ),
            "$ref" => {
                let path = v
                    .as_str()
                    .and_then(|s| s.strip_prefix('#'))
                    .context("only local schema references are supported")?;
                let name = path
                    .strip_prefix("/$defs/")
                    .or_else(|| path.strip_prefix("/definitions/"));
                ensure!(
                    name.is_some_and(|s| !s.contains(['/', '%'])),
                    "expected a local definition reference"
                );
                visit(root.pointer(path).context("unknown local definition")?)?;
            }
            "$defs" | "definitions" | "properties" => {
                let map = v.as_object().context("invalid schema properties")?;
                ensure!(map.len() <= 128, "too many schema properties");
                for child in map.values() {
                    visit(child)?;
                }
            }
            "items" | "additionalProperties" => visit(v)?,
            "prefixItems" | "anyOf" | "allOf" => {
                let children = v.as_array().context("expected schema array")?;
                ensure!(children.len() <= 64, "too many subschemas");
                for child in children {
                    visit(child)?;
                }
            }
            "minItems" | "maxItems" | "minProperties" | "maxProperties" | "minLength"
            | "maxLength" => {
                ensure!(
                    v.as_u64().is_some_and(|n| n <= 65536),
                    "invalid or excessive {key}"
                );
            }
            "pattern" => {
                ensure!(
                    v.as_str().is_some_and(|s| s.len() <= 512),
                    "invalid or excessive pattern"
                );
                *patterns += 1;
            }
            "required" => {
                // allOf can merge many small lists into one large production.
                let count = v.as_array().context("invalid required")?.len();
                ensure!(
                    count <= 128 && count <= *fuel,
                    "too many required properties"
                );
                *fuel -= count;
            }
            "enum" | "const" | "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum"
            | "multipleOf" => check_literal(v, depth)?,
            "type" | "format" | "$comment" | "title" | "description" | "default" | "examples"
            | "readOnly" | "writeOnly" => {}
            _ => bail!("unsupported JSON schema keyword: {key}"),
        }
    }
    Ok(())
}

/// The compact schema, as the grammar cache key and as shown to the model.
pub(crate) fn schema_text(schema: &Value) -> Result<String> {
    let text = serde_json::to_string(schema)?;
    ensure!(text.len() <= MAX_SCHEMA_BYTES, "JSON schema exceeds 64 KiB");
    Ok(text)
}

struct JsonParser {
    matcher: Matcher,
    validator: Arc<Validator>,
}

impl Clone for JsonParser {
    fn clone(&self) -> Self {
        // Matcher::clone would share a mutable lexer and its state budget.
        // Requests and speculative proposals each need a private copy.
        Self {
            matcher: self.matcher.deep_clone(),
            validator: self.validator.clone(),
        }
    }
}

impl JsonParser {
    fn compile(tok: &Tekken, schema: Value) -> Result<Arc<Self>> {
        let key = schema_text(&schema)?;
        let cache = &tok.grammar_cache;
        if let Some(hit) = cache.get(&key) {
            return Ok(hit);
        }
        let (parser, charge) = COMPILE.measure(|| Self::build(tok, schema, key.len()))?;
        Ok(cache.insert(key, Arc::new(parser), charge))
    }

    fn build(tok: &Tekken, mut schema: Value, bytes: usize) -> Result<(Self, usize)> {
        normalize_cardinality(&mut schema, 0)?;
        let mut fuel = MAX_SCHEMA_NODES;
        let mut patterns = 0;
        check_schema(&schema, &schema, 0, &mut fuel, &mut patterns)?;
        let validator = jsonschema::draft202012::options()
            .should_validate_formats(true)
            .should_ignore_unknown_formats(false)
            .with_pattern_options(PatternOptions::regex().size_limit(MAX_PATTERN_BYTES))
            .build(&schema)
            .context("invalid JSON schema")?;
        // By default llguidance allows endless whitespace between tokens, and greedy
        // decoding can loop on it until max_tokens. Allow a blank line and an indent.
        if let Some(schema) = schema.as_object_mut() {
            schema.insert(
                "x-guidance".into(),
                serde_json::json!({"whitespace_pattern": JSON_WHITESPACE}),
            );
        }
        let mut grammar = TopLevelGrammar::from_json_schema(schema);
        grammar.max_tokens = Some(65_536);
        let mut parser = tok.parsers()?.create_parser(grammar)?;
        ensure!(
            parser.grammar_warnings().is_empty(),
            "unsupported JSON schema constraint"
        );
        // Charge the pristine template only. Double llguidance's regex-table
        // estimate for spare capacity; reserve 512 KiB for parser, validator
        // and index overhead, 128x source for key/trees/productions, 16 KiB
        // per expanded node (including references and required properties),
        // and each pattern's size limit plus regex's 2 MiB default DFA cache.
        // Neither library exposes full heap use: this caps estimated retained
        // cost, not RSS. Allocator overhead, lazy validator caches, the shared
        // tokenizer, concurrent builds and live request copies can vary.
        let lexer = parser.parser.lexer_stats();
        let charge = (512 << 10)
            + 128 * bytes
            + (MAX_SCHEMA_NODES - fuel) * (16 << 10)
            + patterns * (MAX_PATTERN_BYTES + (2 << 20))
            + 2 * lexer.num_bytes;
        let matcher = Matcher::new(Ok(parser));
        ensure!(
            !lexer.error && !matcher.is_error(),
            "JSON parser initialization failed"
        );
        Ok((
            Self {
                matcher,
                validator: Arc::new(validator),
            },
            charge,
        ))
    }

    fn start(self: Arc<Self>) -> Box<Json> {
        // Move an uncached parser; deep-clone any retained or tool template.
        Box::new(Json {
            parser: Arc::unwrap_or_clone(self),
            bytes: Vec::new(),
        })
    }
}

const JSON_WHITESPACE: &str = r"[ \t]{1,8}|[ \t]{0,8}(\r?\n){1,2}[ \t]{0,64}";

#[derive(Clone)]
struct Json {
    parser: JsonParser,
    bytes: Vec<u8>,
}

impl Json {
    fn mask(&mut self) -> Result<SimpleVob> {
        let mask = self.parser.matcher.compute_mask_or_eos()?;
        ensure!(
            self.parser.matcher.stop_reason().is_ok(),
            "JSON parser stopped unexpectedly"
        );
        ensure!(
            (0..SPECIAL).all(|id| id == EOS || !mask.is_allowed(id)),
            "unexpected JSON control token"
        );
        Ok(mask)
    }

    fn push(&mut self, id: u32) -> Result<()> {
        let env = self.parser.matcher.tok_env()?;
        self.bytes.extend_from_slice(env.tok_trie().token(id));
        ensure!(
            self.bytes.len() <= 1024 * 1024,
            "generated JSON exceeds 1 MiB"
        );
        self.parser.matcher.consume_token(id)
    }

    fn finish(&mut self) -> Result<()> {
        ensure!(self.parser.matcher.is_accepting()?, "incomplete JSON");
        let value: Value = serde_json::from_slice(&self.bytes).context("invalid generated JSON")?;
        check_constraint_numbers(&self.bytes)?;
        ensure!(
            self.parser.validator.is_valid(&value),
            "generated JSON violates schema"
        );
        Ok(())
    }
}

#[derive(Clone)]
enum Phase {
    Required,
    Text,
    Thinking,
    Name(Vec<u32>),
    Json(Box<Json>),
    Done,
}

#[derive(Clone)]
pub struct Grammar {
    phase: Phase,
    // Tool names and selection stay request-local. Only immutable compiled
    // JSON templates can be shared across requests.
    tools: Vec<(Vec<u32>, Arc<JsonParser>)>,
    // With optional tools, a turn is either calls or this JSON response.
    response: Option<Arc<JsonParser>>,
    remaining_calls: usize,
    allowed: Option<SimpleVob>,
}

impl Grammar {
    pub fn compile(
        tok: &Tekken,
        format: Option<&Value>,
        chat: Option<&Chat>,
    ) -> Result<Option<Self>> {
        let selection = chat
            .map(Chat::selected_tools)
            .transpose()?
            .unwrap_or_default();
        let mut tools = Vec::new();
        let mut remaining_calls = 0;
        let mut response = format
            .map(response_schema)
            .transpose()?
            .flatten()
            .map(|schema| JsonParser::compile(tok, schema))
            .transpose()?;
        let phase = if let Some(parser) = response.take_if(|_| selection.functions.is_empty()) {
            Phase::Json(parser.start())
        } else {
            if response.is_none()
                && !selection.required
                && !selection.functions.iter().any(|f| f.strict)
            {
                return Ok(None);
            }
            ensure!(
                selection.functions.len() <= MAX_TOOLS,
                "too many constrained tools"
            );
            remaining_calls = if selection.named || chat.is_some_and(Chat::single_call) {
                1
            } else {
                MAX_TOOLS
            };
            let mut size = 0;
            for f in selection.functions {
                size += f.parameters().len();
                ensure!(
                    size <= MAX_SCHEMA_BYTES && f.name.len() <= 128,
                    "constrained tool definitions too large"
                );
                let mut name = Vec::new();
                tok.encode(&f.name, &mut name)?;
                let mut schema: Value = if selection.required || f.strict {
                    serde_json::from_str(f.parameters())?
                } else {
                    json!({})
                };
                ensure!(
                    schema.get("type").is_none_or(|t| t == "object"),
                    "expected object tool parameters"
                );
                schema["type"] = json!("object");
                tools.push((name, JsonParser::compile(tok, schema)?));
            }
            if selection.required {
                // The turn must end in a call, so the response schema is only validated.
                response = None;
                Phase::Required
            } else {
                Phase::Text
            }
        };
        Ok(Some(Self {
            phase,
            tools,
            response,
            remaining_calls,
            allowed: None,
        }))
    }

    fn compute_mask(&mut self) -> Result<SimpleVob> {
        let controls = |ids: &[u32]| {
            let mut mask = SimpleVob::alloc(VOCAB as usize);
            for &id in ids {
                mask.allow_token(id);
            }
            mask
        };
        let mut mask = match &mut self.phase {
            Phase::Required => return Ok(controls(&[TOOL_CALL])),
            Phase::Text if let Some(response) = &self.response => {
                let mut mask = response.clone().start().mask()?;
                mask.allow_token(THINK);
                mask.allow_token(TOOL_CALL);
                return Ok(mask);
            }
            Phase::Text => controls(&[THINK, TOOL_CALL, EOS]),
            Phase::Thinking => controls(&[END_THINK]),
            Phase::Name(prefix) => {
                let mut mask = controls(&[]);
                for (name, _) in &self.tools {
                    if name.starts_with(prefix) {
                        mask.allow_token(name.get(prefix.len()).copied().unwrap_or(ARGS));
                    }
                }
                return Ok(mask);
            }
            Phase::Json(json) => {
                let mut mask = json.mask()?;
                if self.remaining_calls > 0 && mask.is_allowed(EOS) {
                    mask.allow_token(TOOL_CALL);
                }
                return Ok(mask);
            }
            Phase::Done => bail!("grammar already finished"),
        };
        mask.allow_range(SPECIAL..=VOCAB - 1);
        Ok(mask)
    }

    fn allowed(&mut self) -> Result<&SimpleVob> {
        if self.allowed.is_none() {
            let mask = MASK.measure(|| self.compute_mask())?;
            ensure!(!mask.is_zero(), "no allowed tokens");
            self.allowed = Some(mask);
        }
        self.allowed.as_ref().context("missing grammar mask")
    }

    pub(crate) fn prepare_mask(&mut self) -> Result<()> {
        self.allowed().map(|_| ())
    }

    pub(crate) fn mask_words(&mut self) -> Result<&[u32]> {
        // TokTrie may reserve an additional word for an internal sentinel.
        Ok(&self.allowed()?.as_slice()[..VOCAB as usize / 32])
    }

    pub fn mask(&mut self) -> Result<Vec<u32>> {
        Ok(self.mask_words()?.to_vec())
    }

    pub fn advance(&mut self, id: u32) -> Result<()> {
        ensure!(
            id < VOCAB && self.allowed()?.is_allowed(id),
            "token outside grammar"
        );
        self.allowed = None;
        // A failed consume or validation must leave no usable continuation.
        self.phase = match (id, std::mem::replace(&mut self.phase, Phase::Done)) {
            (EOS | TOOL_CALL, phase) => {
                if let Phase::Json(mut json) = phase {
                    json.finish()?;
                }
                if id == EOS {
                    Phase::Done
                } else {
                    self.remaining_calls -= 1;
                    Phase::Name(Vec::new())
                }
            }
            (THINK, _) => Phase::Thinking,
            (END_THINK, _) => Phase::Text,
            (ARGS, Phase::Name(name)) => {
                let (_, template) = self
                    .tools
                    .iter()
                    .find(|(n, _)| *n == name)
                    .context("unknown tool name")?;
                Phase::Json(template.clone().start())
            }
            (_, Phase::Text) if let Some(response) = self.response.take() => {
                // The model chose to answer: no tool call may follow the JSON.
                self.remaining_calls = 0;
                let mut json = response.start();
                json.push(id)?;
                Phase::Json(json)
            }
            (_, Phase::Json(mut json)) => {
                json.push(id)?;
                Phase::Json(json)
            }
            (_, Phase::Name(mut name)) => {
                name.push(id);
                Phase::Name(name)
            }
            (_, phase @ (Phase::Text | Phase::Thinking)) => phase,
            _ => bail!("unexpected token"),
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::Reply;
    use std::{
        path::Path,
        sync::{Barrier, LazyLock},
        thread,
        time::Duration,
    };

    static TOK: LazyLock<Tekken> = LazyLock::new(|| {
        Tekken::load(Path::new(&std::env::var_os("TEKKEN_JSON").unwrap())).unwrap()
    });

    static CACHED_TOK: LazyLock<Tekken> = LazyLock::new(|| {
        let mut tok = Tekken::load(Path::new(&std::env::var_os("TEKKEN_JSON").unwrap())).unwrap();
        tok.grammar_cache = GrammarCache::new(32 << 20);
        tok
    });

    fn chat(choice: Value, strict: bool) -> Chat {
        serde_json::from_value(json!({
            "messages":[{"role":"user","content":"read a file"}], "tool_choice":choice,
            "tools":[
                {"type":"function","function":{"name":"read","strict":strict,"parameters":{
                    "type":"object","properties":{"path":{"enum":["a","b"]}},
                    "required":["path"], "additionalProperties":false
                }}},
                {"type":"function","function":{"name":"list","parameters":{"type":"object"}}}
            ]
        }))
        .unwrap()
    }

    fn named(name: &str) -> Value {
        json!({"type":"function", "function":{"name":name}})
    }

    fn format(schema: Value) -> Value {
        json!({"type":"json_schema","json_schema":{"name":"test","strict":true,"schema":schema}})
    }

    fn allowed(mask: &[u32], id: u32) -> bool {
        assert_eq!(mask.len(), 8192);
        mask[id as usize / 32] & (1 << (id % 32)) != 0
    }

    fn ids(text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        TOK.encode(text, &mut ids).unwrap();
        ids
    }

    fn feed(g: &mut Grammar, text: &str) -> Result<()> {
        for id in ids(text) {
            ensure!(
                allowed(&g.mask()?, id),
                "unexpectedly blocked token {id} in {text:?}"
            );
            g.advance(id)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON and NANO_SCHEMA_REPORT for a local performance.py report"]
    fn replay_schema_masks() -> Result<()> {
        let Some(path) = std::env::var_os("NANO_SCHEMA_REPORT") else {
            return Ok(());
        };
        let report: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let format = &report["settings"]["workloads"]["schema"]["options"]["response_format"];
        let sample = &report["warmup"]["schema"];
        ensure!(sample["finish_reason"] == "stop", "incomplete JSON example");
        let text = sample["text"].as_str().context("missing schema response")?;
        let mut tokens = ids(text);
        tokens.push(EOS);
        let mut grammar = Grammar::compile(&TOK, Some(format), None)?.context("missing grammar")?;
        let mut counts = Vec::new();
        for token in tokens {
            let mask = grammar.mask()?;
            assert!(allowed(&mask, token));
            let n: u32 = mask.iter().map(|word| word.count_ones()).sum();
            let common: u32 = mask[..12288 / 32]
                .iter()
                .map(|word| word.count_ones())
                .sum();
            counts.push((n, common, token < 12288));
            grammar.advance(token)?;
        }
        ensure!(grammar.mask().is_err(), "grammar continued after EOS");
        eprintln!(
            "schema masks (canonical re-encoding including EOS): {}",
            json!({"reported":sample["usage"]["completion_tokens"],"rows":counts})
        );
        Ok(())
    }

    fn validator(g: &Grammar) -> &Arc<Validator> {
        let Phase::Json(json) = &g.phase else {
            panic!("expected JSON phase")
        };
        &json.parser.validator
    }

    #[test]
    #[ignore = "set TEKKEN_JSON and NANO_SCHEMA_SUITE to the draft2020-12 directory from 23.2.0"]
    fn upstream_draft_2020_12() -> Result<()> {
        let Some(root) = std::env::var_os("NANO_SCHEMA_SUITE") else {
            return Ok(());
        };
        let mut validator_checks = 0;
        let mut token_checks = 0;
        let mut excluded = 0;
        for keyword in [
            "type",
            "const",
            "enum",
            "required",
            "minLength",
            "maxLength",
            "minimum",
            "maximum",
            "minItems",
            "maxItems",
            "minProperties",
            "maxProperties",
        ] {
            let data = std::fs::read(Path::new(&root).join(format!("{keyword}.json")))?;
            let groups: Vec<Value> = serde_json::from_slice(&data)?;
            for group in groups {
                let schema = &group["schema"];
                let cases = group["tests"].as_array().context("missing cases")?;
                let fmt = format(schema.clone());
                // This suite visits more than 32 schemas. Keep its traffic out
                // of the LRU used by the concurrent cache identity tests.
                let compiled = Grammar::compile(&TOK, Some(&fmt), None);
                let g = match compiled {
                    Ok(Some(g)) => g,
                    Err(error)
                        if keyword == "const"
                            && error.to_string().contains("outside safe range") =>
                    {
                        eprintln!(
                            "unavailable {keyword} group {}: {error}",
                            group["description"]
                        );
                        excluded += cases.len();
                        continue;
                    }
                    _ => bail!("failed to compile {keyword}: {schema}"),
                };
                for case in cases {
                    let value = &case["data"];
                    let valid = case["valid"].as_bool().context("missing verdict")?;
                    assert_eq!(
                        validator(&g).is_valid(value),
                        valid,
                        "{keyword}: {schema} {value}"
                    );
                    validator_checks += 1;
                    if keyword == "type" {
                        // Canonicalize integral decimals to an integer spelling.
                        let text = match value.as_f64() {
                            Some(v) if v.fract() == 0.0 => format!("{v:.0}"),
                            _ => serde_json::to_string(value)?,
                        };
                        let mut parser = g.clone();
                        let accepted = feed(&mut parser, &text)
                            .and_then(|_| parser.advance(EOS))
                            .is_ok();
                        assert_eq!(accepted, valid, "{schema} input {text}");
                        token_checks += 1;
                    }
                }
            }
        }
        eprintln!(
            "Upstream: {validator_checks} validator cases, {token_checks} Tekken cases, {excluded} unsupported"
        );
        ensure!(
            token_checks == 80 && validator_checks == 238 && excluded == 4,
            "incomplete suite"
        );
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn decimal_cardinality_operates_only_on_schema_keywords() -> Result<()> {
        let value = json!({"minItems":1.5});
        let fmt = format(json!({"type":"object","properties":{
            "minLength":{"type":"string","minLength":2.0},
            "data":{"const":value}
        },"required":["minLength","data"],"additionalProperties":false}));
        let mut g = Grammar::compile(&TOK, Some(&fmt), None)?.unwrap();
        // The generator emits properties in the declared order.
        feed(&mut g, r#"{"minLength":"ab","data":{"minItems":1.5}}"#)?;
        g.advance(EOS)?;
        for bad in [1.5, -1.0, 65537.0] {
            let fmt = format(json!({"type":"array","maxItems":bad}));
            assert!(Grammar::compile(&TOK, Some(&fmt), None).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn cache_keys_preserve_order_and_isolate_requests() -> Result<()> {
        let schema = |properties| {
            format(json!({"type":"object", "properties":properties,
                "required":["a","b"], "additionalProperties":false}))
        };
        let ab = schema(json!({"a":{"const":1},"b":{"const":2}}));
        let ba = schema(json!({"b":{"const":2},"a":{"const":1}}));
        let changed = schema(json!({"a":{"const":3},"b":{"const":2}}));
        let compile = |f| Grammar::compile(&CACHED_TOK, Some(f), None).map(Option::unwrap);
        let mut first = compile(&ab)?;
        feed(&mut first, r#"{"a":"#)?;
        let mut hit = compile(&ab)?;
        assert!(Arc::ptr_eq(validator(&first), validator(&hit)));
        let mut reversed = compile(&ba)?;
        let mut other = compile(&changed)?;
        assert!(!Arc::ptr_eq(validator(&first), validator(&reversed)));
        assert!(!Arc::ptr_eq(validator(&first), validator(&other)));
        feed(&mut hit, r#"{"a":1,"b":2}"#)?;
        feed(&mut other, r#"{"a":3,"b":2}"#)?;
        feed(&mut reversed, r#"{"b":2,"a":1}"#)?;
        feed(&mut first, r#"1,"b":2}"#)?;
        for g in [&mut first, &mut hit, &mut reversed, &mut other] {
            g.advance(EOS)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn cache_bounds_and_lru() -> Result<()> {
        let parser = JsonParser::compile(&TOK, json!({"type":"object"}))?;
        let disabled = GrammarCache::new(0);
        disabled.insert("a".into(), parser.clone(), 1);
        assert!(disabled.index.lock().unwrap().entries.is_empty());

        let cache = GrammarCache::new(10);
        for key in ["a", "b"] {
            cache.insert(key.into(), parser.clone(), 5);
        }
        assert!(cache.get("a").is_some());
        cache.insert("c".into(), parser.clone(), 5);
        assert!(cache.get("b").is_none());
        cache.insert("large".into(), parser.clone(), 11);
        assert!(cache.get("large").is_none());
        assert!(cache.get("c").is_some() && cache.get("a").is_some());
        cache.insert("full".into(), parser.clone(), 10);
        assert_eq!(cache.index.lock().unwrap().entries.len(), 1);
        assert_eq!(cache.index.lock().unwrap().charged, 10);

        let cache = GrammarCache::new(256 << 20);
        for n in 0..=MAX_TEMPLATES {
            cache.insert(n.to_string(), parser.clone(), 1);
        }
        assert!(cache.get("0").is_none());
        assert_eq!(cache.index.lock().unwrap().charged, MAX_TEMPLATES);
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn shared_tool_schema_keeps_call_limits_and_tokenizers_separate() -> Result<()> {
        let f = json!({"type":"json_object"});
        let mut response = Grammar::compile(&CACHED_TOK, Some(&f), None)?.unwrap();
        let separate = Grammar::compile(&TOK, Some(&f), None)?.unwrap();
        assert!(!Arc::ptr_eq(validator(&response), validator(&separate)));
        for choice in [json!("required"), named("list")] {
            let c = chat(choice.clone(), false);
            let mut tool = Grammar::compile(&CACHED_TOK, None, Some(&c))?.unwrap();
            tool.advance(TOOL_CALL)?;
            feed(&mut tool, "list")?;
            tool.advance(ARGS)?;
            assert!(Arc::ptr_eq(validator(&response), validator(&tool)));
            feed(&mut tool, "{}")?;
            assert_eq!(allowed(&tool.mask()?, TOOL_CALL), choice == "required");
            tool.advance(EOS)?;
        }
        feed(&mut response, "{}")?;
        assert!(!allowed(&response.mask()?, TOOL_CALL));
        response.advance(EOS)
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn cache_never_retains_compile_errors() {
        for bad in [
            json!({"type":"not-a-type"}),
            json!({"maxItems":100000}),
            json!({"$ref":"#/$defs/bad"}),
        ] {
            for _ in 0..2 {
                assert!(JsonParser::compile(&CACHED_TOK, bad.clone()).is_err());
                assert!(CACHED_TOK.grammar_cache.get(&bad.to_string()).is_none());
            }
        }
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn cache_concurrent_misses_share_only_the_template() -> Result<()> {
        let f = format(json!({"enum":["red","blue","green","lime"]}));
        CACHED_TOK.parsers()?;
        let start = Barrier::new(4);
        thread::scope(|s| {
            let (start, f) = (&start, &f);
            let workers = ["red", "blue", "green", "lime"].map(|color| {
                s.spawn(move || -> Result<_> {
                    start.wait();
                    let mut g = Grammar::compile(&CACHED_TOK, Some(f), None)?.unwrap();
                    let validator = validator(&g).clone();
                    feed(&mut g, &format!("\"{color}\""))?;
                    g.advance(EOS)?;
                    Ok(validator)
                })
            });
            let reference = workers
                .into_iter()
                .map(|w| w.join().unwrap())
                .collect::<Result<Vec<_>>>()?;
            assert!(reference.iter().all(|v| Arc::ptr_eq(&reference[0], v)));
            Ok(())
        })
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn prepared_mask_and_lexer_errors_are_private_to_each_stage() -> Result<()> {
        let f = format(json!({"enum":["apple","apricot"]}));
        let compile = || Grammar::compile(&CACHED_TOK, Some(&f), None).map(Option::unwrap);
        let mut live = compile()?;
        feed(&mut live, "\"a")?;
        live.prepare_mask()?;
        let ptr = live.allowed.as_ref().unwrap().as_slice().as_ptr();
        live.prepare_mask()?;
        assert_eq!(live.allowed()?.as_slice().as_ptr(), ptr);
        let mut staged = live.clone();
        let mut broken = live.clone();
        let Phase::Json(json) = &mut broken.phase else {
            unreachable!()
        };
        // Poison only this lexer's mutex, using llguidance's own fault injection.
        assert!(json.parser.matcher.test_trigger_lexer_error().is_err());
        assert!(broken.advance(ids("p")[0]).is_err());
        feed(&mut staged, "pple\"")?;
        staged.advance(EOS)?;
        assert!(staged.prepare_mask().is_err());
        feed(&mut live, "pricot\"")?;
        live.advance(EOS)?;
        let mut fresh = compile()?;
        feed(&mut fresh, "\"apple\"")?;
        fresh.advance(EOS)
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn aggregate_metrics_show_compilation_masks_and_cache_activity() -> Result<()> {
        let mut before = String::new();
        write_metrics(&mut before);
        let f = format(json!({"const":"private-value"}));
        for _ in 0..2 {
            let mut g = Grammar::compile(&CACHED_TOK, Some(&f), None)?.unwrap();
            g.prepare_mask()?;
        }
        let mut after = String::new();
        write_metrics(&mut after);
        assert!(!after.contains("private-value") && !after.contains('{'));
        for suffix in [
            "compile_seconds_sum",
            "compile_seconds_count",
            "mask_seconds_sum",
            "mask_seconds_count",
            "cache_hits_total",
            "cache_misses_total",
        ] {
            let name = format!("nosia_grammar_{suffix} ");
            let value = |text: &str| {
                text.lines()
                    .find_map(|line| line.strip_prefix(&name))
                    .unwrap()
                    .parse::<f64>()
                    .unwrap()
            };
            assert!(value(&after) > value(&before), "{name}");
        }
        assert!(after.contains("nosia_grammar_cache_evictions_total "));
        Ok(())
    }

    // Report the span from the first worker starting its mask to the last
    // finishing, and separately the cost including thread creation and joins.
    fn parallel_masks(batch: &mut [Grammar]) -> Result<(Duration, Duration)> {
        let gate = Barrier::new(batch.len());
        let start = Instant::now();
        let worker = |g: &mut Grammar| -> Result<_> {
            gate.wait();
            let begin = Instant::now();
            g.prepare_mask()?;
            Ok((begin, Instant::now()))
        };
        let times = thread::scope(|s| {
            let jobs: Vec<_> = batch.iter_mut().map(|g| s.spawn(|| worker(g))).collect();
            jobs.into_iter()
                .map(|j| j.join().unwrap())
                .collect::<Result<Vec<_>>>()
        })?;
        let total = start.elapsed();
        let first = times.iter().map(|t| t.0).min().unwrap();
        let last = times.iter().map(|t| t.1).max().unwrap();
        Ok((last - first, total))
    }

    // Alternate a shared hot schema with unique schemas exceeding the LRU.
    // Compare each allowed bit with a freshly compiled private reference.
    fn exercise_client(tok: &Tekken, client: u64, started: Instant, seconds: u64) -> Result<u64> {
        let mut completed = 0;
        let mut report_at = 900;
        while started.elapsed().as_secs() < seconds || completed < 16 {
            let key = if completed % 2 == 0 {
                0
            } else {
                1 + 4 * completed + client
            };
            let value = format!("été-{key}");
            let spec = format(json!({"type":"object","properties":{
                "name":{"type":"string","enum":[value]}},
                "additionalProperties":false,"required":["name"]}));
            let mut cached = Grammar::compile(tok, Some(&spec), None)?.unwrap();
            let mut reference = Grammar::compile(&TOK, Some(&spec), None)?.unwrap();
            let text = json!({"name":value}).to_string();
            for id in ids(&text).into_iter().chain([EOS]) {
                cached.prepare_mask()?;
                ensure!(
                    cached.mask()? == reference.mask()?,
                    "mask mismatch for client {client} at {completed}"
                );
                cached.advance(id)?;
                reference.advance(id)?;
            }
            ensure!(cached.advance(EOS).is_err(), "reused completed parser");
            completed += 1;
            if client == 0 && started.elapsed().as_secs() >= report_at {
                let rss = std::fs::read_to_string("/proc/self/status")?;
                let memory = rss
                    .lines()
                    .find(|line| line.starts_with("VmRSS:"))
                    .unwrap_or("");
                eprintln!(
                    "CPU soak {}s client0={completed} hits={} evictions={} {memory}",
                    started.elapsed().as_secs(),
                    HITS.load(Relaxed),
                    EVICTIONS.load(Relaxed)
                );
                report_at += 900;
            }
        }
        Ok(completed)
    }

    #[test]
    #[ignore = "opt-in CPU stress with real Tekken and four concurrent clients"]
    fn grammar_soak() -> Result<()> {
        let Ok(value) = std::env::var("NANO_GRAMMAR_SOAK_SECONDS") else {
            return Ok(());
        };
        let seconds = value.parse::<u64>()?;
        ensure!((1..=86400).contains(&seconds), "invalid soak duration");
        let mut tok = Tekken::load(Path::new(&std::env::var_os("TEKKEN_JSON").unwrap()))?;
        tok.grammar_cache = GrammarCache::new(8 << 20);
        ensure!(
            TOK.grammar_cache.budget == 0,
            "unset NANO_GRAMMAR_CACHE_MIB for the reference"
        );
        TOK.parsers()?;
        tok.parsers()?;
        let tok = &tok;
        let started = Instant::now();
        let runs = thread::scope(|scope| {
            let clients: Vec<_> = (0..4)
                .map(|client| scope.spawn(move || exercise_client(tok, client, started, seconds)))
                .collect();
            clients
                .into_iter()
                .map(|j| j.join().unwrap())
                .collect::<Result<Vec<_>>>()
        })?;
        let cache = tok.grammar_cache.index.lock().unwrap();
        assert!(runs.iter().all(|n| *n > 0));
        assert!(cache.charged <= tok.grammar_cache.budget);
        assert!(cache.entries.len() <= MAX_TEMPLATES);
        assert!(HITS.load(Relaxed) > 0 && EVICTIONS.load(Relaxed) > 0);
        eprintln!(
            "CPU grammar soak elapsed={:.2}s clients={runs:?} retained={} entries={} hits={} evictions={}",
            started.elapsed().as_secs_f64(),
            cache.charged,
            cache.entries.len(),
            HITS.load(Relaxed),
            EVICTIONS.load(Relaxed)
        );
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON and NANO_GRAMMAR_BENCH=1; use --release --nocapture"]
    fn benchmark_cache_and_masks() -> Result<()> {
        if std::env::var("NANO_GRAMMAR_BENCH").as_deref() != Ok("1") {
            return Ok(());
        }
        const TRIALS: usize = 31;
        let median_us = |mut samples: Vec<Duration>| {
            samples.sort_unstable();
            samples[TRIALS / 2].as_secs_f64() * 1e6
        };
        let mut tok = Tekken::load(Path::new(&std::env::var_os("TEKKEN_JSON").unwrap()))?;
        let f = format(json!({"type":"object", "additionalProperties":false,
            "properties":{"message":{"type":"string"}, "items":{"type":"array"}},
            "required":["message","items"]}));
        let compile = |tok: &Tekken| Grammar::compile(tok, Some(&f), None).map(Option::unwrap);
        // Exclude one-time tokenizer and library initialization. Each pair
        // measures the same schema with an empty index and an immediate hit.
        drop(compile(&tok)?);
        let (mut cold, mut hot) = (Vec::new(), Vec::new());
        for _ in 0..TRIALS {
            tok.grammar_cache = GrammarCache::new(32 << 20);
            let start = Instant::now();
            let mut first = compile(&tok)?;
            cold.push(start.elapsed());
            let start = Instant::now();
            let mut hit = compile(&tok)?;
            hot.push(start.elapsed());
            assert!(Arc::ptr_eq(validator(&first), validator(&hit)));
            assert_eq!(first.mask()?, hit.mask()?);
        }
        eprintln!(
            "grammar median us ({TRIALS} trials): cold={:.1} hot={:.1} charge_bytes={}",
            median_us(cold),
            median_us(hot),
            tok.grammar_cache.index.lock().unwrap().charged
        );

        let mut seeds = Vec::new();
        for prefix in [
            r#"{"message":""#,
            r#"{"message":"ok","items":["#,
            r#"{"message":"ok","items":[{"k":""#,
            r#"{"message":"ok","items":[true,"#,
        ] {
            let mut g = compile(&tok)?;
            feed(&mut g, prefix)?;
            assert!(g.allowed.is_none());
            seeds.push(g);
        }
        for n in [1, 2, 4] {
            let (mut serial, mut parallel, mut total) = (Vec::new(), Vec::new(), Vec::new());
            for trial in 0..TRIALS {
                // Fresh independent snapshots; exclude cloning and mask copies.
                let mut a = seeds[..n].to_vec();
                let mut b = seeds[..n].to_vec();
                let mut run_serial = || -> Result<_> {
                    let start = Instant::now();
                    a.iter_mut().try_for_each(Grammar::prepare_mask)?;
                    serial.push(start.elapsed());
                    Ok(())
                };
                let (span, wall) = if trial % 2 == 0 {
                    run_serial()?;
                    parallel_masks(&mut b)?
                } else {
                    let times = parallel_masks(&mut b)?;
                    run_serial()?;
                    times
                };
                parallel.push(span);
                total.push(wall);
                for (left, right) in a.iter_mut().zip(&mut b) {
                    assert_eq!(left.mask()?, right.mask()?);
                }
            }
            eprintln!(
                "masks={n} median us/batch ({TRIALS} trials): serial={:.1} parallel={:.1} with_threads={:.1}",
                median_us(serial),
                median_us(parallel),
                median_us(total)
            );
        }
        Ok(())
    }

    #[test]
    fn auto_checks_every_generated_call() -> Result<()> {
        let chat = chat(json!("auto"), false);
        let reply = Reply::new(true, true, vec![]);
        chat.validate_reply(&reply)?;
        for (name, args, ok) in [
            ("read", "{}", true),
            ("write", "{}", false),
            ("list", "[]", false),
            ("list", "{", false),
            ("list", "{}{}", false),
        ] {
            let mut r = Reply::new(true, true, vec![]);
            for (name, args) in [("list", "{}"), (name, args)] {
                r.push(9, b"", true);
                r.push(1000, name.as_bytes(), true);
                r.push(32, b"", true);
                r.push(1000, args.as_bytes(), true);
            }
            assert_eq!(chat.validate_reply(&r).is_ok(), ok, "{name} {args}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn object_masks_specials_and_invalid_tokens() -> Result<()> {
        fn send<T: Send>() {}
        send::<Grammar>();
        let mut g = Grammar::compile(&TOK, Some(&json!({"type":"json_object"})), None)?.unwrap();
        let first = g.mask()?;
        assert!(!allowed(&first, ids("[")[0]));
        assert!(!allowed(&first, EOS));
        feed(&mut g, r#"{"k":""#)?;
        let string = g.mask()?;
        assert!((0..1000).all(|id| !allowed(&string, id)));
        feed(&mut g, r#"[THINK]🦀</s>","b":[true,1]}"#)?;
        assert!(allowed(&g.mask()?, EOS));
        g.advance(EOS)?;
        assert!(g.mask().is_err());
        for bad in [2, 9, 34, 262144, ids("[")[0]] {
            let mut g =
                Grammar::compile(&TOK, Some(&json!({"type":"json_object"})), None)?.unwrap();
            assert!(g.advance(bad).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn schema_constrains_at_sampling_time() -> Result<()> {
        let schema = format(
            json!({"type":"object","required":["n"], "additionalProperties":false,
            "properties":{"n":{"$ref":"#/$defs/small"}}, "$defs":{"small":{"type":"integer","minimum":2,"maximum":4}}}),
        );
        let mut g = Grammar::compile(&TOK, Some(&schema), None)?.unwrap();
        feed(&mut g, "{")?;
        assert!(!allowed(&g.mask()?, ids("}")[0]));
        feed(&mut g, r#""n":"#)?;
        let mask = g.mask()?;
        for bad in ["\"", "1", "5", "}"] {
            assert!(!allowed(&mask, ids(bad)[0]));
        }
        feed(&mut g, "3}")?;
        g.advance(EOS)
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn rejects_invalid_and_unsupported_constraints() {
        let many_keys: Vec<_> = (0..5)
            .map(|i| {
                let names: Vec<_> = (0..110).map(|n| format!("k{i}_{n}")).collect();
                json!({"required":names})
            })
            .collect();
        let wide = json!({"type":"object", "allOf":many_keys});
        let mut fuel = MAX_SCHEMA_NODES;
        assert!(check_schema(&wide, &wide, 0, &mut fuel, &mut 0).is_err());
        for schema in [
            json!({"type":"array","uniqueItems":true}),
            json!({"type":"object","properties":{"n":{"$ref":"file:///x"}}}),
            json!({"$defs":{"x":{"$ref":"https://example.org"}}}),
            json!({"$ref":"#/$defs/missing"}),
            json!({"$defs":{"x":{"$ref":"#/$defs/x"}}}),
            json!({"type":"integer","minimum":9007199254740993u64}),
            json!({"enum":[1,9007199254740993u64]}),
            json!({"const":vec![true; 1024]}),
            json!({"type":"integer","minimumm":12}),
            json!({"x-guidance":{"lenient":true}}),
            json!({"type":"object","required":true}),
            json!({"type":"array","minItems":1_000_000_000}),
            json!({"type":"string","description":"a".repeat(65537)}),
        ] {
            let f = format(schema);
            assert!(
                Grammar::compile(&TOK, Some(&f), None).is_err(),
                "unexpectedly accepted {f}"
            );
        }
        for f in [
            json!({"type":"json_schema"}),
            json!({"type":"unknown"}),
            json!({}),
        ] {
            assert!(Grammar::compile(&TOK, Some(&f), None).is_err());
        }
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn constrained_json_still_requires_f64_precision_for_integers() -> Result<()> {
        let mut g = Grammar::compile(&TOK, Some(&json!({"type":"json_object"})), None)?.unwrap();
        feed(&mut g, r#"{"id":18446744073709551615}"#)?;
        let err = g.advance(EOS).unwrap_err();
        assert!(err.to_string().contains("precision"), "{err}");
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn whitespace_inside_json_strings_is_not_limited() -> Result<()> {
        let spaces = " ".repeat(200);
        let f = format(json!({"type":"object","properties":{"a":{"type":"string"},
            "k          k":{"const":spaces}},"required":["a"],"additionalProperties":false}));
        let start = Grammar::compile(&TOK, Some(&f), None)?.unwrap();
        for value in [
            spaces.clone(),
            format!("x{spaces}y"),
            "\n\n\n\t\t".repeat(50),
            "def f():\n            return 1\n\n\n\n".into(),
        ] {
            let mut g = start.clone();
            let text = json!({"a":value, "k          k":spaces}).to_string();
            feed(&mut g, &text)?;
            assert!(allowed(&g.mask()?, EOS), "{text:?}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn json_whitespace_cannot_run_away() -> Result<()> {
        let f = format(json!({"type":"object","properties":{"a":{"type":"array",
            "items":{"type":"integer"}}},"required":["a"],"additionalProperties":false}));
        let start = Grammar::compile(&TOK, Some(&f), None)?.unwrap();
        for text in [
            r#"{"a":[1,2]}"#,
            r#"{"a": [1, 2]}"#,
            "{\n  \"a\": [\n    1,\n    2\n  ]\n}",
            "{\r\n\t\"a\": [\r\n\t\t1\r\n\t]\r\n}",
            "{ \n\n  \"a\": [1, \r\n\r\n 2]\n}",
        ] {
            let mut g = start.clone();
            feed(&mut g, text)?;
            assert!(allowed(&g.mask()?, EOS), "{text:?}");
        }
        // Always prefer whitespace, as a looping model does. It must run out in every gap.
        let blanks: Vec<u32> = ["\r\n", "\n", "\r", " ", "  ", "\t", "\r\n  ", "\n  "]
            .iter()
            .flat_map(|s| ids(s))
            .collect();
        for prefix in [
            "{",
            "{\"a\"",
            "{\"a\":",
            "{\"a\":[",
            "{\"a\":[1",
            "{\"a\":[1,",
            "{\"a\":[1]",
        ] {
            let mut g = start.clone();
            feed(&mut g, prefix)?;
            let mut run = 0;
            loop {
                let mask = g.mask()?;
                let Some(&id) = blanks.iter().find(|&&id| allowed(&mask, id)) else {
                    break;
                };
                g.advance(id)?;
                run += 1;
                assert!(run <= 80, "endless whitespace after {prefix:?}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn json_whitespace_stops_at_each_limit() -> Result<()> {
        let f = format(
            json!({"type":"object","properties":{"a":{"type":"integer"}},
            "required":["a"],"additionalProperties":false}),
        );
        let start = Grammar::compile(&TOK, Some(&f), None)?.unwrap();
        let token = |text: &str| {
            let ids = ids(text);
            assert_eq!(ids.len(), 1, "{text:?}");
            ids[0]
        };
        let repeat = |g: &mut Grammar, id: u32, n: usize| -> Result<()> {
            for i in 0..n {
                assert!(allowed(&g.mask()?, id), "{i} of {n}");
                g.advance(id)?;
            }
            Ok(())
        };
        let blocked = |g: &mut Grammar, texts: &[&str]| -> Result<()> {
            let mask = g.mask()?;
            for text in texts {
                assert!(!allowed(&mask, token(text)), "{text:?}");
            }
            Ok(())
        };
        let finish = |mut g: Grammar| -> Result<()> {
            feed(&mut g, r#""a":1}"#)?;
            g.advance(EOS)
        };
        let (space, tab, newline) = (token(" "), token("\t"), token("\n"));
        for blank in [space, tab] {
            // Without a line break: 8, also when one token would cross the limit.
            let mut g = start.clone();
            feed(&mut g, "{")?;
            repeat(&mut g, blank, 7)?;
            blocked(&mut g, &["  ", "    "])?;
            repeat(&mut g, blank, 1)?;
            blocked(&mut g, &[" ", "\t", "  "])?;
            finish(g.clone())?;

            // Then two line breaks and 64 characters of indent.
            repeat(&mut g, newline, 1)?;
            finish(g.clone())?;
            repeat(&mut g, newline, 1)?;
            blocked(&mut g, &["\n", "\r"])?;
            repeat(&mut g, blank, 63)?;
            blocked(&mut g, &["  ", "    "])?;
            repeat(&mut g, blank, 1)?;
            blocked(&mut g, &[" ", "\t", "  ", "\n"])?;
            finish(g)?;
        }

        let mut g = start.clone();
        feed(&mut g, "{\r\n\r\n")?;
        blocked(&mut g, &["\r", "\n"])?;
        finish(g)?;

        // The other constrained modes: any JSON object, and tool arguments.
        let object = Grammar::compile(&TOK, Some(&json!({"type":"json_object"})), None)?.unwrap();
        let tools = chat(json!("required"), true);
        let mut call = Grammar::compile(&TOK, None, Some(&tools))?.unwrap();
        call.advance(TOOL_CALL)?;
        feed(&mut call, "read")?;
        call.advance(ARGS)?;
        for mut g in [object, call] {
            feed(&mut g, "{")?;
            repeat(&mut g, space, 8)?;
            blocked(&mut g, &[" ", "\t", "  "])?;
            feed(&mut g, r#""path":"a"}"#)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn validates_actual_bytes_before_finishing() -> Result<()> {
        let mut g = Grammar::compile(&TOK, Some(&json!({"type":"json_object"})), None)?.unwrap();
        feed(&mut g, "{}")?;
        // Simulate disagreement between the recognizer and final validator.
        let Phase::Json(json) = &mut g.phase else {
            unreachable!()
        };
        json.parser.validator = Arc::new(jsonschema::validator_for(&json!({"required":["k"]}))?);
        assert!(g.advance(EOS).is_err());
        assert!(g.mask().is_err());
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn strict_calls_handle_multi_token_names_and_reject_ambiguous_definitions() -> Result<()> {
        let name = "read_a_file";
        assert!(ids(name).len() > 1);
        let tool = json!({"type":"function","function":{"name":name,"strict":true,"parameters":{
            "properties":{"k":{"const":true}}, "required":["k"], "additionalProperties":false
        }}});
        let request =
            |tools: Value| serde_json::from_value::<Chat>(json!({"tools":tools})).unwrap();
        let c = request(json!([tool]));
        let mut g = Grammar::compile(&TOK, None, Some(&c))?.unwrap();
        g.advance(TOOL_CALL)?;
        for id in ids(name) {
            assert!(!allowed(&g.mask()?, ARGS));
            g.advance(id)?;
        }
        g.advance(ARGS)?;
        feed(&mut g, r#"{"k":true}"#)?;
        g.advance(EOS)?;
        assert!(Grammar::compile(&TOK, None, Some(&request(json!([tool, tool])))).is_err());
        let mut invalid = tool;
        invalid["function"]["parameters"] = json!({"$ref":"https://example.org"});
        assert!(Grammar::compile(&TOK, None, Some(&request(json!([invalid])))).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn ordinary_auto_and_none_skip_the_grammar() -> Result<()> {
        let a = chat(json!("auto"), false);
        let none = chat(json!("none"), true);
        assert!(Grammar::compile(&TOK, Some(&json!({"type":"text"})), None)?.is_none());
        assert!(Grammar::compile(&TOK, None, Some(&a))?.is_none());
        assert!(Grammar::compile(&TOK, None, Some(&none))?.is_none());
        assert!(!none.encode(&TOK)?.contains(&5));
        assert_eq!(a.encode(&TOK)?, chat(json!("auto"), true).encode(&TOK)?);
        let f = json!({"type":"json_object"});
        let mut g = Grammar::compile(&TOK, Some(&f), Some(&none))?.unwrap();
        assert!(!allowed(&g.mask()?, TOOL_CALL));
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn response_format_with_auto_tools_allows_json_or_calls() -> Result<()> {
        let f = format(json!({"type":"object","properties":{"n":{"const":1}},
            "required":["n"],"additionalProperties":false}));
        for strict in [false, true] {
            let c = chat(json!("auto"), strict);
            let start = Grammar::compile(&TOK, Some(&f), Some(&c))?.unwrap();

            // Answer immediately or after reasoning. Prose is never allowed.
            for think in [false, true] {
                let mut g = start.clone();
                if think {
                    g.advance(THINK)?;
                    feed(&mut g, "plan {")?;
                    assert!(!allowed(&g.mask()?, EOS));
                    g.advance(END_THINK)?;
                }
                let mask = g.mask()?;
                assert!(allowed(&mask, THINK) && allowed(&mask, TOOL_CALL));
                assert!(!allowed(&mask, EOS) && !allowed(&mask, ids("OK")[0]));
                feed(&mut g, r#"{"n":"#)?;
                let mask = g.mask()?;
                assert!(!allowed(&mask, ids("2")[0]));
                assert!(!allowed(&mask, THINK) && !allowed(&mask, TOOL_CALL));
                feed(&mut g, "1}")?;
                let mask = g.mask()?;
                assert!(allowed(&mask, EOS) && !allowed(&mask, TOOL_CALL));
                g.advance(EOS)?;
                assert!(g.mask().is_err());
            }

            // Or call tools, in parallel, without a JSON response afterwards.
            let mut g = start.clone();
            for _ in 0..2 {
                g.advance(TOOL_CALL)?;
                feed(&mut g, "read")?;
                g.advance(ARGS)?;
                feed(&mut g, r#"{"path":"a"}"#)?;
                let mask = g.mask()?;
                assert!(allowed(&mask, TOOL_CALL) && !allowed(&mask, ids("{")[0]));
            }
            g.advance(EOS)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn response_format_with_forced_tools_still_requires_a_call() -> Result<()> {
        let f = json!({"type":"json_object"});
        for choice in [json!("required"), named("read")] {
            let c = chat(choice, false);
            let mut g = Grammar::compile(&TOK, Some(&f), Some(&c))?.unwrap();
            let mask = g.mask()?;
            assert!(allowed(&mask, TOOL_CALL));
            assert_eq!(mask.iter().map(|w| w.count_ones()).sum::<u32>(), 1);
            // An unsupported response schema is still reported.
            let bad = format(json!({"uniqueItems":true}));
            assert!(Grammar::compile(&TOK, Some(&bad), Some(&c)).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn response_format_with_tools_honors_single_call() -> Result<()> {
        let c: Chat = serde_json::from_value(json!({"parallel_tool_calls":false,
            "tools":[{"type":"function",
            "function":{"name":"run","parameters":{"type":"object"}}}]}))?;
        let f = json!({"type":"json_object"});
        let mut g = Grammar::compile(&TOK, Some(&f), Some(&c))?.unwrap();
        g.advance(TOOL_CALL)?;
        feed(&mut g, "run")?;
        g.advance(ARGS)?;
        feed(&mut g, "{}")?;
        assert!(!allowed(&g.mask()?, TOOL_CALL));
        g.advance(EOS)
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn required_and_forced_names_are_constrained() -> Result<()> {
        for choice in [json!("required"), named("read")] {
            let c = chat(choice.clone(), false);
            c.encode(&TOK)?;
            assert!(c.validate_reply(&Reply::new(true, true, vec![])).is_err());
            let mut g = Grammar::compile(&TOK, None, Some(&c))?.unwrap();
            let first = g.mask()?;
            assert!(allowed(&first, 9));
            assert_eq!(first.iter().map(|w| w.count_ones()).sum::<u32>(), 1);
            g.advance(9)?;
            let names = g.mask()?;
            assert_eq!(allowed(&names, ids("list")[0]), choice == "required");
            assert!(!allowed(&names, 32));
            feed(&mut g, "read")?;
            g.advance(32)?;
            feed(&mut g, "{")?;
            assert!(!allowed(&g.mask()?, ids("}")[0]));
            feed(&mut g, r#""path":"a"}"#)?;
            assert_eq!(allowed(&g.mask()?, TOOL_CALL), choice == "required");
            g.advance(EOS)?;
        }
        for c in [
            chat(named("missing"), false),
            chat(json!("bad"), false),
            serde_json::from_value(json!({
                "messages":[{"role":"user","content":"hi"}], "tool_choice":"required"
            }))?,
        ] {
            assert!(c.encode(&TOK).is_err());
            assert!(Grammar::compile(&TOK, None, Some(&c)).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn single_tool_mode_masks_second_call() -> Result<()> {
        let c: Chat = serde_json::from_value(json!({"parallel_tool_calls":false,
            "tool_choice":"required","tools":[{"type":"function",
            "function":{"name":"run","parameters":{"type":"object"}}}]}))?;
        let mut g = Grammar::compile(&TOK, None, Some(&c))?.unwrap();
        g.advance(TOOL_CALL)?;
        feed(&mut g, "run")?;
        g.advance(ARGS)?;
        feed(&mut g, "{}")?;
        assert!(!allowed(&g.mask()?, TOOL_CALL));
        g.advance(EOS)
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn strict_auto_allows_reasoning_text_and_parallel_calls() -> Result<()> {
        let c = chat(json!("auto"), true);
        let mut g = Grammar::compile(&TOK, None, Some(&c))?.unwrap();
        assert!(allowed(&g.mask()?, VOCAB - 1));
        g.advance(34)?;
        feed(&mut g, "plan")?;
        assert!(!allowed(&g.mask()?, 9));
        g.advance(35)?;
        feed(&mut g, "OK")?;
        assert!(allowed(&g.mask()?, EOS));
        for path in ["a", "b"] {
            g.advance(9)?;
            feed(&mut g, "read")?;
            g.advance(32)?;
            feed(&mut g, r#"{"path":""#)?;
            let mask = g.mask()?;
            assert!(!allowed(&mask, ids("x")[0]) && !allowed(&mask, 9));
            feed(&mut g, path)?;
            feed(&mut g, "\"}")?;
        }
        g.advance(EOS)
    }
}
