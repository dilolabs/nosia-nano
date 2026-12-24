// Text-only Mistral Instruct v15. Control tokens are always inserted by ID:
// user text, tool results and JSON strings go through ordinary BPE.
use crate::tokenizer::{SPECIAL, Tekken};
use anyhow::{Context, Result, bail, ensure};
use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, SeqAccess, Visitor},
};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    fmt,
    sync::atomic::{AtomicU64, Ordering},
};

pub const EOS: u32 = 2;
pub(crate) const TOOL_CALL: u32 = 9;
pub(crate) const ARGS: u32 = 32;
pub(crate) const THINK: u32 = 34;
pub(crate) const END_THINK: u32 = 35;

// mistral-common uses json.dumps(ensure_ascii=False), including the spaces
// after separators and the original order of schema/argument/result keys.
// Going through serde_json::Value for objects would sort those keys.
struct JsonText(String);

impl<'de> Deserialize<'de> for JsonText {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Ordered;
        impl<'de> Visitor<'de> for Ordered {
            type Value = JsonText;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("JSON")
            }
            fn visit_bool<E>(self, v: bool) -> Result<JsonText, E> {
                Ok(JsonText(v.to_string()))
            }
            fn visit_unit<E>(self) -> Result<JsonText, E> {
                Ok(JsonText("null".into()))
            }
            fn visit_i64<E>(self, v: i64) -> Result<JsonText, E> {
                Ok(JsonText(v.to_string()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<JsonText, E> {
                Ok(JsonText(v.to_string()))
            }
            fn visit_f64<E>(self, v: f64) -> Result<JsonText, E> {
                let number = format!("{v:?}");
                // JSON in the template uses a signed, two-digit exponent.
                if let Some((mantissa, exponent)) = number.split_once('e')
                    && let Ok(exp) = exponent.parse::<i32>()
                {
                    return Ok(JsonText(format!("{mantissa}e{exp:+03}")));
                }
                Ok(JsonText(number))
            }
            fn visit_str<E>(self, v: &str) -> Result<JsonText, E> {
                Ok(JsonText(json!(v).to_string()))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<JsonText, A::Error> {
                let mut items = Vec::new();
                while let Some(JsonText(item)) = a.next_element()? {
                    items.push(item);
                }
                Ok(JsonText(format!("[{}]", items.join(", "))))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<JsonText, A::Error> {
                let mut items = Vec::new();
                while let Some((key, JsonText(item))) = a.next_entry::<String, JsonText>()? {
                    items.push(format!("{}: {item}", json!(key)));
                }
                Ok(JsonText(format!("{{{}}}", items.join(", "))))
            }
        }
        d.deserialize_any(Ordered)
    }
}

fn normalized(text: &str, argument: bool) -> String {
    if text.is_empty() {
        return "{}".into();
    }
    match serde_json::from_str::<JsonText>(text) {
        Ok(v) => v.0,
        Err(_) if argument => json!(text).to_string(),
        Err(_) => text.to_owned(),
    }
}

#[derive(Deserialize)]
struct Tool {
    r#type: String,
    function: Function,
}

#[derive(Deserialize)]
pub(crate) struct Function {
    pub name: String,
    #[serde(default)]
    description: String,
    parameters: JsonText,
    #[serde(default)]
    pub strict: bool,
}

impl Function {
    pub fn parameters(&self) -> &str {
        &self.parameters.0
    }

    fn definition(&self) -> String {
        // The v15 template excludes function.strict, even if supplied.
        format!(
            r#"{{"type": "function", "function": {{"name": {}, "description": {}, "parameters": {}}}}}"#,
            json!(self.name),
            json!(self.description),
            self.parameters()
        )
    }
}

#[derive(Default)]
pub(crate) struct ToolSelection<'a> {
    pub functions: Vec<&'a Function>,
    pub required: bool,
    pub named: bool,
}

#[derive(Deserialize)]
struct Call {
    id: String,
    function: Invocation,
}

#[derive(Deserialize)]
struct Invocation {
    name: String,
    arguments: JsonText,
}

#[derive(Deserialize)]
struct Message {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(alias = "reasoning")]
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<Call>>,
    tool_call_id: Option<String>,
}

enum Part<'a> {
    Text(&'a str),
    Image(&'a str),
    Thinking(&'a str, bool),
}

impl Message {
    fn parts(&self) -> Result<Vec<Part<'_>>> {
        let mut parts = Vec::new();
        if let Some(text) = self.reasoning_content.as_deref().filter(|s| !s.is_empty()) {
            parts.push(Part::Thinking(text, true));
        }
        match &self.content {
            Value::String(s) => parts.push(Part::Text(s)),
            Value::Null if self.role == "assistant" => {}
            Value::Array(chunks) => {
                for chunk in chunks {
                    parts.push(match chunk["type"].as_str() {
                        Some("text") => Part::Text(chunk["text"].as_str().context("missing text")?),
                        Some("image_url") if self.role == "user" => {
                            let image = &chunk["image_url"];
                            ensure!(
                                image.get("detail").is_none_or(|v| v == "auto"),
                                "only auto image detail is supported"
                            );
                            Part::Image(image["url"].as_str().context("missing image_url.url")?)
                        }
                        Some("thinking") => Part::Thinking(
                            chunk["thinking"].as_str().context("missing thinking")?,
                            chunk["closed"].as_bool().unwrap_or(true),
                        ),
                        _ => bail!("unsupported content type"),
                    });
                }
            }
            _ => bail!("expected text content for {}", self.role),
        }
        Ok(parts)
    }

    fn text(&self) -> Result<String> {
        let mut texts = Vec::new();
        for part in self.parts()? {
            let Part::Text(s) = part else {
                bail!("thinking is only valid in assistant messages");
            };
            texts.push(s);
        }
        Ok(texts.join("\n\n"))
    }
}

#[derive(Deserialize)]
pub struct Chat {
    messages: Option<Vec<Message>>,
    tools: Option<Vec<Tool>>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Value,
}

impl Chat {
    pub fn has_messages(&self) -> bool {
        self.messages.is_some()
    }

    pub fn has_tool_options(&self) -> bool {
        self.tools.is_some() || self.tool_choice.is_some() || self.parallel_tool_calls.is_some()
    }

    pub fn constrained_tools(&self) -> bool {
        self.tools_enabled()
            && (self
                .tool_choice
                .as_ref()
                .is_some_and(|choice| choice != "auto")
                || self.tools.iter().flatten().any(|tool| tool.function.strict))
    }

    pub fn single_call(&self) -> bool {
        self.parallel_tool_calls == Some(false)
    }

    pub fn tools_enabled(&self) -> bool {
        self.tool_choice.as_ref().is_none_or(|v| v != "none")
            && self.tools.as_ref().is_some_and(|v| !v.is_empty())
    }

    // The prompt, decoder and final reply check must agree on the available names.
    pub(crate) fn selected_tools(&self) -> Result<ToolSelection<'_>> {
        let mut selection = ToolSelection::default();
        let name = match &self.tool_choice {
            None => None,
            Some(v) if v == "auto" => None,
            Some(v) if v == "none" => return Ok(selection),
            Some(v) if v == "required" => {
                selection.required = true;
                None
            }
            Some(v) if v["type"] == "function" => {
                selection.required = true;
                selection.named = true;
                Some(
                    v["function"]["name"]
                        .as_str()
                        .context("missing tool_choice function name")?,
                )
            }
            _ => bail!("invalid tool_choice"),
        };
        let mut names = HashSet::new();
        for tool in self.tools.iter().flatten() {
            let f = &tool.function;
            ensure!(
                tool.r#type == "function"
                    && !f.name.trim().is_empty()
                    && f.parameters().starts_with('{'),
                "invalid function tool"
            );
            ensure!(names.insert(&f.name), "duplicate function name");
            if name.is_none_or(|n| n == f.name) {
                selection.functions.push(f);
            }
        }
        ensure!(
            !selection.required || !selection.functions.is_empty(),
            "tool_choice requires a matching function"
        );
        Ok(selection)
    }

    pub fn validate_reply(&self, reply: &Reply) -> Result<()> {
        let tools = self.selected_tools()?;
        ensure!(
            !tools.required || reply.has_calls(),
            "missing required tool call"
        );
        ensure!(
            !tools.named || reply.calls.len() == 1,
            "expected one named tool call"
        );
        ensure!(
            !self.single_call() || reply.calls.len() <= 1,
            "multiple tool calls are disabled"
        );
        for call in &reply.calls {
            ensure!(
                tools.functions.iter().any(|f| f.name == call.name),
                "unknown generated tool"
            );
            let args = call
                .arguments
                .as_deref()
                .context("missing tool arguments")?;
            let value: Value = serde_json::from_str(args).context("invalid JSON tool arguments")?;
            ensure!(value.is_object(), "tool arguments must be a JSON object");
        }
        Ok(())
    }

    // The grammar only filters tokens. Unless the model also reads the schema, it plans
    // other values, and what remains after filtering degrades into blanks and repeats.
    // Before the first user message, the block keeps its place in every later turn.
    fn response_schema(
        &self,
        tok: &Tekken,
        format: Option<&Value>,
        ids: &mut Vec<u32>,
    ) -> Result<()> {
        let Some(schema) = format
            .filter(|f| f["type"] == "json_schema")
            .and_then(|f| f["json_schema"].get("schema"))
        else {
            return Ok(());
        };
        let schema = crate::grammar::schema_text(schema)?;
        let selection = self.selected_tools()?;
        if selection.required {
            return Ok(()); // the turn must be a call
        }
        let rule = if selection.functions.is_empty() {
            "Reply only with JSON matching this schema:"
        } else {
            "Unless you call a tool, reply only with JSON matching this schema:"
        };
        ids.push(17);
        tok.encode(&format!("{rule}\n{schema}"), ids)?;
        ids.push(18);
        Ok(())
    }

    fn settings(&self, tok: &Tekken, ids: &mut Vec<u32>) -> Result<()> {
        let selection = self.selected_tools()?;
        if !selection.functions.is_empty() {
            let tools: Vec<_> = selection
                .functions
                .into_iter()
                .map(Function::definition)
                .collect();
            ids.push(5);
            tok.encode(&format!("[{}]", tools.join(", ")), ids)?;
            ids.push(6);
        }
        // Nano has no "off" mode. Use its lowest effort for that hint and
        // still report any reasoning the model actually generates.
        let effort = match self.reasoning_effort.as_deref() {
            None if self.chat_template_kwargs["enable_thinking"] == false => "low",
            None | Some("medium" | "high") => "high",
            Some("low") => "low",
            Some("xhigh" | "max") => "max",
            Some(_) => bail!("unsupported reasoning_effort"),
        };
        ids.push(36);
        tok.encode(&format!(r#"{{"reasoning_effort": "{effort}"}}"#), ids)?;
        ids.push(37);
        Ok(())
    }

    #[cfg(test)]
    pub fn encode(&self, tok: &Tekken) -> Result<Vec<u32>> {
        let mut images = vec![];
        let ids = self.encode_with_images(tok, &mut images, None)?;
        ensure!(images.is_empty(), "expected text prompt");
        Ok(ids)
    }

    pub fn encode_with_images(
        &self,
        tok: &Tekken,
        images: &mut Vec<crate::images::Image>,
        response_format: Option<&Value>,
    ) -> Result<Vec<u32>> {
        let messages = self.messages.as_deref().context("missing messages")?;
        let mut ids = vec![1];
        let mut first_user = true;
        let mut pending = Vec::new();
        for group in messages.chunk_by(|a, b| a.role == b.role) {
            let role = group[0].role.as_str();
            ensure!(pending.is_empty() || role == "tool", "missing tool results");
            match role {
                "system" | "developer" => {
                    for m in group {
                        ids.push(17);
                        tok.encode(&m.text()?, &mut ids)?;
                        ids.push(18);
                    }
                }
                "user" => {
                    if first_user {
                        self.response_schema(tok, response_format, &mut ids)?;
                        self.settings(tok, &mut ids)?;
                        first_user = false;
                    }
                    ids.push(3);
                    let mut texts = vec![];
                    for m in group {
                        for part in m.parts()? {
                            match part {
                                Part::Text(t) => texts.push(t),
                                Part::Image(url) => {
                                    tok.encode(&texts.join("\n\n"), &mut ids)?;
                                    texts.clear();
                                    crate::images::append(url, &mut ids, images)?;
                                }
                                Part::Thinking(..) => {
                                    bail!("thinking is only valid in assistant messages")
                                }
                            }
                        }
                    }
                    tok.encode(&texts.join("\n\n"), &mut ids)?;
                    ids.push(4);
                }
                "assistant" => {
                    encode_assistant(tok, group, &mut ids, &mut pending)?;
                }
                "tool" => {
                    // v15 omits call IDs on the wire to the model. Order is
                    // therefore significant, even for parallel tool replies.
                    ensure!(group.len() == pending.len(), "wrong number of tool results");
                    let mut results = HashMap::new();
                    for m in group {
                        let id = m.tool_call_id.as_deref().context("missing tool_call_id")?;
                        results.insert(id, m);
                    }
                    for id in pending.drain(..) {
                        let m = results.remove(id).context("unmatched tool_call_id")?;
                        ids.push(7);
                        tok.encode(&normalized(&m.text()?, false), &mut ids)?;
                        ids.push(8);
                    }
                }
                _ => bail!("unsupported role"),
            }
        }
        ensure!(
            !first_user && pending.is_empty(),
            "expected a user message and complete tool history"
        );
        if self.chat_template_kwargs["enable_thinking"] == false {
            // Nano has no dedicated 'off' effort. Prime an empty reasoning
            // block and include these control tokens in prompt usage.
            ids.extend([THINK, END_THINK]);
        }
        Ok(ids)
    }
}

fn encode_assistant<'a>(
    tok: &Tekken,
    group: &'a [Message],
    ids: &mut Vec<u32>,
    pending: &mut Vec<&'a str>,
) -> Result<()> {
    let mut texts = Vec::new();
    let mut has_thinking = false;
    for m in group {
        for part in m.parts()? {
            match part {
                Part::Text(s) => texts.push(s),
                Part::Image(_) => bail!("images require a user message"),
                Part::Thinking(reasoning, closed) => {
                    tok.encode(&texts.join("\n\n"), ids)?;
                    texts.clear();
                    ids.push(THINK);
                    tok.encode(reasoning, ids)?;
                    if closed {
                        ids.push(END_THINK);
                    }
                    has_thinking = true;
                }
            }
        }
    }
    let text = texts.join("\n\n");
    tok.encode(
        if has_thinking {
            &text
        } else {
            text.trim_end_matches(' ')
        },
        ids,
    )?;
    for call in group.iter().filter_map(|m| m.tool_calls.as_ref()).flatten() {
        ensure!(
            !call.id.is_empty() && call.id != "null",
            "missing tool call id"
        );
        pending.push(&call.id);
        ids.push(TOOL_CALL);
        tok.encode(&call.function.name, ids)?;
        ids.push(ARGS);
        let args = &call.function.arguments.0;
        if args.starts_with('"') {
            let raw = serde_json::from_str::<String>(args)?;
            tok.encode(&normalized(&raw, true), ids)?;
        } else {
            tok.encode(args, ids)?;
        }
    }
    ids.push(EOS);
    Ok(())
}

struct GeneratedCall {
    id: String,
    name: String,
    arguments: Option<String>,
}

impl GeneratedCall {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        Self {
            id: format!("{id:09x}"),
            name: String::new(),
            arguments: None,
        }
    }

    fn openai(&self) -> Value {
        json!({
            "id":self.id, "type":"function",
            "function":{
                "name": self.name,
                "arguments": self.arguments.as_deref().unwrap_or_default()
            }
        })
    }
}

#[derive(Default)]
pub struct StreamPosition {
    content: usize,
    reasoning: usize,
    calls: usize,
    arguments: usize,
}

#[derive(Default)]
pub struct Reply {
    pub content: String,
    pub reasoning: String,
    pub reasoning_tokens: usize,
    pub stop_sequence: Option<String>,
    chat: bool,
    tools: bool,
    stops: Vec<String>,
    thinking: bool,
    pending: Vec<u8>,
    calls: Vec<GeneratedCall>,
}

impl Reply {
    pub fn new(chat: bool, tools: bool, stops: Vec<String>) -> Self {
        Self {
            chat,
            tools,
            stops,
            ..Self::default()
        }
    }

    fn has_calls(&self) -> bool {
        !self.calls.is_empty()
    }

    pub fn content_token(&self, id: u32) -> bool {
        id >= SPECIAL && !self.thinking && !self.has_calls()
    }

    pub fn finish(&mut self, eos: bool) -> Result<&'static str> {
        self.flush();
        if !eos && self.stop_sequence.is_none() {
            return Ok("length");
        }
        if !self.has_calls() {
            return Ok("stop");
        }
        // A missing [ARGS] means the stream never announced this call.
        // Fail the whole turn instead of asking the client to execute a subset.
        for call in &self.calls {
            ensure!(
                !call.name.trim().is_empty()
                    && call
                        .arguments
                        .as_ref()
                        .is_some_and(|s| !s.trim().is_empty()),
                "incomplete generated tool call"
            );
        }
        Ok("tool_calls")
    }

    pub fn message(&self) -> Value {
        let mut msg = json!({"role":"assistant", "content":self.content});
        if !self.reasoning.is_empty() {
            msg["reasoning_content"] = json!(self.reasoning);
        }
        if self.has_calls() {
            if self.content.is_empty() {
                msg["content"] = Value::Null;
            }
            msg["tool_calls"] =
                Value::Array(self.calls.iter().map(GeneratedCall::openai).collect());
        }
        msg
    }

    // Called after each token and once after flushing the last UTF-8 bytes.
    pub fn delta(&self, sent: &mut StreamPosition) -> Option<Value> {
        if self.reasoning.len() > sent.reasoning {
            let text = &self.reasoning[sent.reasoning..];
            sent.reasoning = self.reasoning.len();
            return Some(json!({"reasoning_content":text}));
        }
        if self.content.len() > sent.content {
            let text = &self.content[sent.content..];
            sent.content = self.content.len();
            return Some(if self.chat {
                json!({"content":text})
            } else {
                json!(text)
            });
        }

        let call = self.calls.last()?;
        // [ARGS] delimits the complete function name, even if it spans tokens.
        let args = call.arguments.as_deref()?;
        let index = self.calls.len() - 1;
        if sent.calls != self.calls.len() {
            sent.calls = self.calls.len();
            sent.arguments = args.len();
            let mut header = call.openai();
            header["index"] = json!(index);
            return Some(json!({"tool_calls":[header]}));
        }
        let fragment = &args[sent.arguments..];
        if fragment.is_empty() {
            return None;
        }
        sent.arguments = args.len();
        Some(json!({"tool_calls":[{"index":index, "function":{"arguments":fragment}}]}))
    }

    pub fn push(&mut self, id: u32, piece: &[u8], allow_stop: bool) {
        if id < SPECIAL {
            self.flush();
            match id {
                THINK if self.chat => self.thinking = true,
                END_THINK | EOS => self.thinking = false,
                TOOL_CALL if self.tools && !self.thinking => self.calls.push(GeneratedCall::new()),
                ARGS if let Some(call) = self.calls.last_mut() => {
                    call.arguments.get_or_insert_default();
                }
                _ => {}
            }
            return;
        }
        self.pending.extend_from_slice(piece);
        if self.thinking {
            self.reasoning_tokens += 1;
        } else if self.has_calls() {
            // Stop strings in a function name or JSON value are literal data.
            self.append_complete(self.pending.len());
            return;
        }

        // Keep only an unfinished UTF-8 character or a possible stop prefix.
        // In the usual case (no stop strings), emit each piece immediately.
        let mut end = self.pending.len();
        if allow_stop {
            for stop in &self.stops {
                let needle = stop.as_bytes();
                if let Some(at) = self.pending.windows(needle.len()).position(|s| s == needle)
                    && at < end
                {
                    end = at;
                    self.stop_sequence = Some(stop.clone());
                }
            }
        }
        if self.stop_sequence.is_some() {
            self.pending.truncate(end);
            self.flush();
            return;
        }
        // A stop may begin before min_tokens and complete afterwards.
        for stop in &self.stops {
            let n = stop.len().min(self.pending.len() + 1);
            let keep = (1..n)
                .rev()
                .find(|&len| self.pending.ends_with(&stop.as_bytes()[..len]))
                .unwrap_or(0);
            end = end.min(self.pending.len() - keep);
        }
        self.append_complete(end);
    }

    fn append_complete(&mut self, mut end: usize) {
        // Replace invalid bytes, but leave an incomplete final code point
        // for the next piece, even if earlier bytes were invalid.
        let mut start = 0;
        while let Err(e) = str::from_utf8(&self.pending[start..end]) {
            start += e.valid_up_to();
            if let Some(n) = e.error_len() {
                start += n;
            } else {
                end = start;
                break;
            }
        }
        self.append(end);
    }

    fn flush(&mut self) {
        self.append(self.pending.len());
    }

    fn append(&mut self, end: usize) {
        let text = if self.thinking {
            &mut self.reasoning
        } else if let Some(call) = self.calls.last_mut() {
            call.arguments.as_mut().unwrap_or(&mut call.name)
        } else {
            &mut self.content
        };
        text.push_str(&String::from_utf8_lossy(&self.pending[..end]));
        self.pending.drain(..end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matched_stop_uses_position_then_request_order() {
        let mut r = Reply::new(true, false, vec!["later".into(), "END".into(), "EN".into()]);
        r.push(1000, b"ok E", true);
        assert_eq!(r.content, "ok ");
        r.push(1000, b"NDlater", true);
        assert_eq!(r.stop_sequence.as_deref(), Some("END"));
        assert_eq!(r.content, "ok ");
        assert_eq!(r.finish(false).unwrap(), "stop");
    }

    #[test]
    fn matched_stop_inside_reasoning_keeps_text_private() {
        let mut r = Reply::new(true, false, vec!["END".into()]);
        r.push(THINK, b"", true);
        r.push(1000, b"secret END", true);
        assert_eq!(r.stop_sequence.as_deref(), Some("END"));
        assert!(r.content.is_empty());
        assert_eq!(r.reasoning_tokens, 1);
    }

    #[test]
    #[ignore = "set TEKKEN_JSON to NemoChonk Nano's tekken.json"]
    fn image_messages_preserve_text_and_positions() -> Result<()> {
        let tok = Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").context("missing tokenizer")?,
        ))?;
        let image = json!({"type":"image_url","image_url":{"url":crate::images::fixture(48,28)}});
        let mut req = json!({"messages":[{"role":"user","content":[
            {"type":"text","text":"before"},image,{"type":"text","text":"after"},image
        ]}]});
        let mut images = vec![];
        let ids = serde_json::from_value::<Chat>(req.clone())?.encode_with_images(
            &tok,
            &mut images,
            None,
        )?;
        assert_eq!(images.len(), 2);
        let (a, b) = (images[0].key.start, images[1].key.start);
        assert_eq!(&ids[a..a + 3], &[10, 10, 13]);
        assert_eq!(&ids[b..], &[10, 10, 13, 4]);
        let mut after = vec![];
        tok.encode("after", &mut after)?;
        assert_eq!(ids[a + 3..b], after);
        for role in ["system", "assistant", "tool", "developer"] {
            req["messages"][0]["role"] = json!(role);
            assert!(
                serde_json::from_value::<Chat>(req.clone())?
                    .encode_with_images(&tok, &mut vec![], None)
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn never_finish_an_incomplete_call_as_executable() {
        let mut reply = Reply::new(true, true, vec![]);
        let mut sent = StreamPosition::default();
        reply.push(TOOL_CALL, b"", true);
        reply.push(1000, b"read", true);
        assert!(reply.delta(&mut sent).is_none());
        assert_eq!(reply.finish(false).unwrap(), "length");
        reply.push(EOS, b"", true);
        assert!(reply.finish(true).is_err());
        assert!(reply.delta(&mut sent).is_none());

        let mut reply = Reply::new(true, true, vec![]);
        reply.push(TOOL_CALL, b"", true);
        reply.push(1000, b"list", true);
        reply.push(ARGS, b"", true);
        reply.push(1000, b"{}", true);
        assert_eq!(reply.finish(true).unwrap(), "tool_calls");
        reply.push(TOOL_CALL, b"", true);
        reply.push(1000, b"read", true);
        assert!(reply.finish(true).is_err());
    }

    #[test]
    #[ignore = "set TEKKEN_JSON to NemoChonk Nano's tekken.json"]
    fn endurance_edit_uses_a_real_checkpoint() -> Result<()> {
        let tok = Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").context("missing tokenizer")?,
        ))?;
        // Keep the receipt check in tests/endurance.py tied to the actual
        // Chat template, Tekken vocabulary and adaptive checkpoint planner.
        let log = "The tide rose at dawn. The shore was quiet.\n".repeat(2048);
        let prompt = |wind: &str| -> Result<Vec<u32>> {
            let text = format!(
                "{log}The wind turned {wind}.\n{log}Explain in a paragraph how the moon affects the tides."
            );
            serde_json::from_value::<Chat>(json!({
                "messages":[{"role":"user","content":text}],
                "chat_template_kwargs":{"enable_thinking":false}
            }))?
            .encode(&tok)
        };
        let fresh = prompt("west")?;
        let edited = prompt("east")?;
        let common = fresh
            .iter()
            .zip(&edited)
            .take_while(|(a, b)| a == b)
            .count();
        assert_eq!(
            (fresh.len(), edited.len(), common),
            (45_090, 45_090, 22_545)
        );
        let mut lengths = crate::engine::Checkpoints::default();
        crate::engine::plan_checkpoints(&mut lengths, 0, fresh.len());
        assert_eq!(
            lengths.into_iter().filter(|&n| n <= common).max(),
            Some(18_432)
        );
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON to NemoChonk Nano's tekken.json"]
    fn response_schema_is_shown_before_the_first_user_message() -> Result<()> {
        let tok = Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").context("missing tokenizer")?,
        ))?;
        let encode = |req: &Value, format: Option<Value>| {
            serde_json::from_value::<Chat>(req.clone())?.encode_with_images(
                &tok,
                &mut vec![],
                format.as_ref(),
            )
        };
        let block = |rule: &str| -> Result<Vec<u32>> {
            let mut ids = vec![17];
            tok.encode(
                &format!("{rule}\n{{\"type\":\"object\",\"title\":\"a\"}}"),
                &mut ids,
            )?;
            ids.push(18);
            Ok(ids)
        };
        let schema = json!({"type":"json_schema",
            "json_schema":{"name":"x","schema":{"type":"object","title":"a"}}});
        let mut req = json!({"messages":[{"role":"system","content":"Be brief."},
            {"role":"user","content":"Bonjour"},{"role":"assistant","content":"{}"},
            {"role":"user","content":"Encore"}]});
        let plain = encode(&req, None)?;
        for format in [json!({"type":"text"}), json!({"type":"json_object"})] {
            assert_eq!(encode(&req, Some(format))?, plain);
        }
        // One block, after the caller's system text; nothing else moves.
        let shown = block("Reply only with JSON matching this schema:")?;
        let at = plain.iter().position(|&id| id == 18).unwrap() + 1;
        let expected = [&plain[..at], &shown[..], &plain[at..]].concat();
        assert_eq!(encode(&req, Some(schema.clone()))?, expected);

        req["tools"] = json!([{"type":"function",
            "function":{"name":"run","parameters":{"type":"object"}}}]);
        let plain = encode(&req, None)?;
        let shown = block("Unless you call a tool, reply only with JSON matching this schema:")?;
        let expected = [&plain[..at], &shown[..], &plain[at..]].concat();
        assert_eq!(encode(&req, Some(schema.clone()))?, expected);
        req["tool_choice"] = json!("required");
        assert_eq!(encode(&req, Some(schema))?, encode(&req, None)?);

        // The same limit as the grammar, before any schema is tokenized.
        req["tool_choice"] = json!("auto");
        let sized = |bytes: usize| {
            let title = "a".repeat(bytes - json!({"title":""}).to_string().len());
            json!({"type":"json_schema","json_schema":{"schema":{"title":title}}})
        };
        assert!(encode(&req, Some(sized(65_536))).is_ok());
        // A forced call hides the schema, but the limit still applies.
        let named = json!({"type":"function","function":{"name":"run"}});
        for choice in [json!("auto"), json!("required"), named] {
            req["tool_choice"] = choice;
            let error = encode(&req, Some(sized(65_537))).unwrap_err();
            assert!(error.to_string().contains("exceeds 64 KiB"));
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON to NemoChonk Nano's tekken.json"]
    fn thinking_hint_closes_only_the_requested_turn() -> Result<()> {
        let tok = Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").context("missing tokenizer")?,
        ))?;
        let mut req =
            json!({"messages":[{"role":"user","content":"Bonjour"}],"reasoning_effort":"low"});
        let mut expected = tok.chat("Bonjour")?;
        assert_eq!(
            serde_json::from_value::<Chat>(req.clone())?.encode(&tok)?,
            expected
        );
        req["chat_template_kwargs"] = json!({"enable_thinking":false});
        expected.extend([THINK, END_THINK]);
        assert_eq!(serde_json::from_value::<Chat>(req)?.encode(&tok)?, expected);
        Ok(())
    }
}
