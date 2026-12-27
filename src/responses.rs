//! Stateless Responses adapter. Tokenization and generation stay on the chat path.
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::time::{SystemTime, UNIX_EPOCH};

fn only(obj: &Value, fields: &str) -> Result<()> {
    for key in obj.as_object().context("expected an object")?.keys() {
        ensure!(
            fields.split_ascii_whitespace().any(|k| k == key),
            "unsupported field: {key}"
        );
    }
    Ok(())
}

fn required<'a>(obj: &'a Value, key: &str) -> Result<&'a str> {
    obj[key]
        .as_str()
        .filter(|s| !s.is_empty())
        .with_context(|| format!("missing or invalid {key}"))
}

fn text(content: &Value, role: &str) -> Result<String> {
    if let Some(s) = content.as_str().filter(|_| role != "reasoning") {
        return Ok(s.into());
    }
    let parts = content
        .as_array()
        .filter(|v| !v.is_empty())
        .context("expected text content")?;
    let mut texts = Vec::new();
    for part in parts {
        match (role, required(part, "type")?) {
            ("reasoning", "reasoning_text") => only(part, "type text")?,
            ("assistant", "output_text") => only(part, "type text annotations logprobs")?,
            (_, "input_text") if role != "reasoning" => only(part, "type text")?,
            _ => bail!("unsupported input content type"),
        }
        texts.push(part["text"].as_str().context("expected text")?);
    }
    Ok(texts.join("\n\n"))
}

fn content(input: &Value, role: &str) -> Result<Value> {
    let Some(parts) = input
        .as_array()
        .filter(|v| role == "user" && v.iter().any(|p| p["type"] == "input_image"))
    else {
        return Ok(Value::String(text(input, role)?));
    };
    let mut chunks = Vec::with_capacity(parts.len());
    for part in parts {
        chunks.push(match required(part, "type")? {
            "input_image" => {
                only(part, "type image_url detail")?;
                let url = required(part, "image_url")?;
                ensure!(url.starts_with("data:image/"), "expected an inline image");
                ensure!(
                    part.get("detail").is_none_or(|v| v == "auto"),
                    "only auto image detail is supported"
                );
                json!({"type":"image_url","image_url":{"url":url}})
            }
            "input_text" => {
                only(part, "type text")?;
                json!({"type":"text","text":part["text"].as_str().context("expected text")?})
            }
            _ => bail!("unsupported input content type"),
        });
    }
    Ok(Value::Array(chunks))
}

fn message(item: &Value) -> Result<Value> {
    match item.get("type").map_or(Some("message"), Value::as_str) {
        Some("message") => {
            only(item, "type id role content status")?;
            let role = required(item, "role")?;
            ensure!(
                matches!(role, "user" | "assistant" | "developer" | "system"),
                "unsupported role"
            );
            Ok(json!({"role":role,"content":content(&item["content"], role)?}))
        }
        Some("function_call") => {
            only(item, "type id status call_id name arguments")?;
            let id = required(item, "call_id")?;
            let name = required(item, "name")?;
            let args = item["arguments"]
                .as_str()
                .context("expected function arguments string")?;
            Ok(
                json!({"role":"assistant","tool_calls":[{"id":id,"type":"function",
                "function":{"name":name,"arguments":args}}]}),
            )
        }
        Some("function_call_output") => {
            only(item, "type id status call_id output")?;
            Ok(
                json!({"role":"tool","tool_call_id":required(item,"call_id")?,
                "content":text(&item["output"], "tool")?}),
            )
        }
        Some("reasoning") => {
            only(item, "type id status content summary")?;
            ensure!(
                item["summary"].is_null() || item["summary"] == json!([]),
                "unsupported reasoning summary"
            );
            Ok(json!({"role":"assistant","reasoning_content":text(&item["content"], "reasoning")?}))
        }
        _ => bail!("unsupported input item type"),
    }
}

// Responses flattens both function tools and JSON schema formats.
fn nested(def: &Value, kind: &str) -> Result<Value> {
    let tool = kind == "function";
    let schema = if tool { "parameters" } else { "schema" };
    only(def, &format!("type name description {schema} strict"))?;
    ensure!(def["type"] == kind, "expected {kind}");
    required(def, "name")?;
    let mut inner = def.clone();
    let fields = inner.as_object_mut().unwrap();
    fields.retain(|k, v| k != "type" && !v.is_null());
    if tool {
        fields.entry("parameters").or_insert_with(
            || json!({"type":"object","properties":{},"additionalProperties":false}),
        );
    }
    ensure!(inner[schema].is_object(), "expected schema object");
    ensure!(
        inner["strict"].is_null() || inner["strict"].is_boolean(),
        "expected boolean strict"
    );
    ensure!(
        inner["description"].is_null() || inner["description"].is_string(),
        "expected description string"
    );
    let mut outer = json!({"type":kind});
    outer[kind] = inner;
    Ok(outer)
}

fn configure(body: &Value, chat: &mut Value) -> Result<()> {
    let tools = body["tools"].as_array().context("expected tools array")?;
    if !tools.is_empty() {
        chat["tools"] = Value::Array(
            tools
                .iter()
                .map(|t| nested(t, "function"))
                .collect::<Result<_>>()?,
        );
    }
    let choice = &body["tool_choice"];
    if !choice.is_null() {
        chat["tool_choice"] = match choice.as_str() {
            Some("auto" | "none") => choice.clone(),
            Some("required") if !tools.is_empty() => choice.clone(),
            None if choice["type"] == "function" => {
                only(choice, "type name")?;
                let name = required(choice, "name")?;
                ensure!(
                    tools.iter().any(|t| t["name"] == name),
                    "unknown tool: {name}"
                );
                json!({"type":"function","function":{"name":name}})
            }
            _ => bail!("unsupported tool_choice or missing tools"),
        };
    }
    if !body["reasoning"].is_null() {
        only(&body["reasoning"], "effort")?;
        let effort = &body["reasoning"]["effort"];
        match effort.as_str() {
            Some("none") => chat["chat_template_kwargs"] = json!({"enable_thinking":false}),
            Some("low" | "medium" | "high" | "xhigh" | "max") => {
                chat["reasoning_effort"] = effort.clone()
            }
            _ if effort.is_null() => {}
            _ => bail!("unsupported reasoning effort"),
        }
    }
    if !body["text"].is_null() {
        only(&body["text"], "format")?;
        let format = &body["text"]["format"];
        match format["type"].as_str() {
            Some("json_schema") => chat["response_format"] = nested(format, "json_schema")?,
            Some("json_object" | "text") => {
                only(format, "type")?;
                chat["response_format"] = format.clone();
            }
            _ if format.is_null() => {}
            _ => bail!("unsupported text.format"),
        }
    }
    let mut logprobs = !body["top_logprobs"].is_null();
    if !body["include"].is_null() {
        for field in body["include"]
            .as_array()
            .context("expected include array")?
        {
            ensure!(
                field == "message.output_text.logprobs",
                "unsupported include"
            );
            logprobs = true;
        }
    }
    if logprobs {
        let top = body.get("top_logprobs").map_or(Some(0), Value::as_u64);
        ensure!(matches!(top, Some(0..=20)), "top_logprobs must be 0..20");
        chat["logprobs"] = json!(true);
        chat["top_logprobs"] = json!(top);
    }
    Ok(())
}

fn messages(req: &Value) -> Result<Value> {
    let mut messages = vec![];
    if let Some(instr) = req.get("instructions") {
        ensure!(instr.is_string(), "expected instructions string");
        messages.push(json!({"role":"system","content":instr}));
    }
    match &req["input"] {
        Value::String(s) => messages.push(json!({"role":"user","content":s})),
        Value::Array(items) if !items.is_empty() => {
            for item in items {
                messages.push(message(item)?);
            }
        }
        _ => bail!("expected an input string or nonempty array"),
    }
    Ok(Value::Array(messages))
}

pub fn translate(body: &[u8]) -> Result<(Vec<u8>, Responses)> {
    let mut req: Value = serde_json::from_slice(body)?;
    let mut chat = json!({});
    let fields = req.as_object_mut().context("expected request object")?;
    fields.retain(|_, v| !v.is_null());
    fields.entry("tools").or_insert_with(|| json!([]));
    for (key, value) in fields {
        match key.as_str() {
            "model" | "temperature" | "top_p" | "top_k" | "seed" | "stream" | "stop"
            | "frequency_penalty" | "presence_penalty" | "repetition_penalty" | "min_p"
            | "logit_bias" | "cache_salt" => {
                chat[key] = value.clone();
            }
            "input" | "instructions" | "tools" | "tool_choice" | "reasoning" | "text"
            | "include" | "top_logprobs" | "max_output_tokens" => {}
            "metadata" if value.is_object() => {}
            "store" | "background" if *value == false => {}
            "parallel_tool_calls" if value.is_boolean() => chat[key] = value.clone(),
            "truncation" if *value == "disabled" => {}
            _ => bail!("unsupported field or value for stateless Responses: {key}"),
        }
    }
    chat["messages"] = messages(&req)?;
    if let Some(limit) = req.get("max_output_tokens") {
        ensure!(
            limit.as_u64().is_some_and(|n| n > 0),
            "expected positive max_output_tokens"
        );
        chat["max_completion_tokens"] = limit.clone();
    }
    if chat["stream"] == true {
        chat["stream_options"] = json!({"include_usage":true});
    }
    configure(&req, &mut chat)?;
    let mut response = json!({
        "object":"response", "status":"in_progress", "error":null, "incomplete_details":null,
        "store":false, "background":false, "previous_response_id":null, "truncation":"disabled",
        "model":req["model"], "instructions":null, "max_output_tokens":req["max_output_tokens"],
        "parallel_tool_calls":true, "tools":[], "tool_choice":"auto",
        "reasoning":{"effort":req["reasoning"]["effort"], "summary":null}, "text":{"format":{"type":"text"}},
        "temperature":0, "top_p":1, "top_logprobs":0, "metadata":{}, "output":[], "usage":null
    });
    for key in [
        "instructions",
        "tools",
        "temperature",
        "top_p",
        "tool_choice",
        "parallel_tool_calls",
        "metadata",
        "top_logprobs",
    ] {
        if let Some(value) = req.get_mut(key) {
            response[key] = value.take();
        }
    }
    let temperature = crate::tuning().default_temperature;
    if temperature > 0.0 && chat["temperature"].is_null() {
        response["temperature"] = json!(temperature);
    }
    if !req["text"]["format"].is_null() {
        response["text"] = req["text"].take();
    }
    Ok((
        serde_json::to_vec(&chat)?,
        Responses {
            response,
            ..Default::default()
        },
    ))
}

#[derive(Default)]
pub struct Responses {
    response: Value,
    output: Vec<Value>,
    message: Option<usize>,
    reasoning: Option<usize>,
    calls: Vec<usize>,
    sequence: usize,
    reason: Option<String>,
}

impl Responses {
    pub fn finish(&mut self, chat: Value) -> Result<Value> {
        self.ingest(chat, false)?;
        Ok(self.complete())
    }

    pub fn event(&mut self, chunk: Value) -> Result<Vec<Value>> {
        let mut events = self.ingest(chunk, true)?;
        self.number(&mut events);
        if !self.response["error"].is_null() {
            events.extend(self.done()?);
        }
        Ok(events)
    }

    pub fn done(&mut self) -> Result<Vec<Value>> {
        if self.response.is_null() {
            return Ok(vec![]);
        }
        let mut events = Vec::new();
        if self.sequence == 0 {
            self.start(&Value::Null, Some(&mut events));
        }
        let response = self.complete();
        if response["status"] != "failed" {
            for (index, item) in response["output"].as_array().unwrap().iter().enumerate() {
                close_item(index, item, &mut events);
            }
        }
        let status = response["status"].as_str().unwrap();
        let mut terminal = json!({"type":format!("response.{status}")});
        terminal["response"] = response;
        events.push(terminal);
        self.number(&mut events);
        Ok(events)
    }

    fn number(&mut self, events: &mut [Value]) {
        for event in events {
            event["sequence_number"] = json!(self.sequence);
            self.sequence += 1;
        }
    }

    fn start(&mut self, chat: &Value, events: Option<&mut Vec<Value>>) {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let id = chat["id"].as_str().map_or_else(
            || now.as_nanos().to_string(),
            |id| id.trim_start_matches("chatcmpl-").to_owned(),
        );
        self.response["id"] = json!(format!("resp_{id}"));
        self.response["created_at"] = json!(chat["created"].as_u64().unwrap_or(now.as_secs()));
        if chat["model"].is_string() {
            self.response["model"] = chat["model"].clone();
        }
        if let Some(events) = events {
            for kind in ["response.created", "response.in_progress"] {
                events.push(json!({"type":kind,"response":self.response}));
            }
        }
    }

    // Both paths share the same item accumulator. The finish chunk precedes
    // usage, so defer the terminal event until [DONE] (or an explicit error).
    fn ingest(&mut self, mut chat: Value, stream: bool) -> Result<Vec<Value>> {
        ensure!(!self.response.is_null(), "response already finished");
        let mut events = vec![];
        if self.sequence == 0 {
            self.start(&chat, stream.then_some(&mut events));
        }
        let error = &chat["error"];
        if !error.is_null() {
            self.response["error"] = json!({
                "code":error["code"].as_str().or(error["type"].as_str()).unwrap_or("server_error"),
                "message":error["message"].as_str().unwrap_or("generation failed")
            });
            return Ok(events);
        }
        let usage = &chat["usage"];
        if !usage.is_null() {
            self.response["usage"] = json!({
                "input_tokens":usage["prompt_tokens"],"output_tokens":usage["completion_tokens"],
                "total_tokens":usage["total_tokens"],
                "input_tokens_details":{"cached_tokens":usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0)},
                "output_tokens_details":{"reasoning_tokens":usage["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap_or(0)}
            });
        }
        let choices = chat
            .get_mut("choices")
            .and_then(Value::as_array_mut)
            .context("missing chat choices")?;
        if choices.is_empty() && stream {
            return Ok(events);
        }
        ensure!(choices.len() == 1, "expected one chat choice");
        let choice = &mut choices[0];
        if let Some(reason) = choice["finish_reason"].as_str() {
            self.reason = Some(reason.into());
        }
        let logs = choice
            .get_mut("logprobs")
            .and_then(|v| v.get_mut("content"))
            .and_then(Value::as_array_mut)
            .map(std::mem::take)
            .unwrap_or_default();
        let msg = &choice[if stream { "delta" } else { "message" }];
        if let Some(s) = msg["reasoning_content"].as_str().filter(|s| !s.is_empty()) {
            self.append_text("reasoning_text", s, vec![], stream, &mut events);
        }
        let s = msg["content"].as_str().unwrap_or_default();
        if !s.is_empty() || !logs.is_empty() {
            self.append_text("output_text", s, logs, stream, &mut events);
        }
        if let Some(calls) = msg["tool_calls"].as_array() {
            for (i, call) in calls.iter().enumerate() {
                let index = call["index"].as_u64().unwrap_or(i as u64) as usize;
                self.append_call(index, call, stream, &mut events)?;
            }
        }
        Ok(events)
    }

    fn item_id(&self, prefix: &str) -> String {
        let id = self.response["id"].as_str().unwrap();
        format!(
            "{prefix}_{}_{}",
            id.trim_start_matches("resp_"),
            self.output.len()
        )
    }

    fn append_text(
        &mut self,
        kind: &str,
        s: &str,
        logs: Vec<Value>,
        stream: bool,
        events: &mut Vec<Value>,
    ) {
        let reasoning = kind == "reasoning_text";
        let existing = if reasoning {
            self.reasoning
        } else {
            self.message
        };
        let i = existing.unwrap_or_else(|| {
            let i = self.output.len();
            let (mut item, part) = if reasoning {
                self.reasoning = Some(i);
                (
                    json!({"type":"reasoning","id":self.item_id("rs"),"summary":[]}),
                    json!({"type":"reasoning_text","text":""}),
                )
            } else {
                self.message = Some(i);
                (
                    json!({"type":"message","id":self.item_id("msg"),"role":"assistant"}),
                    json!({"type":"output_text","text":"","annotations":[],"logprobs":[]}),
                )
            };
            item["status"] = json!("in_progress");
            item["content"] = json!([]);
            if stream {
                events.push(
                    json!({"type":"response.output_item.added","output_index":i,"item":item}),
                );
                events.push(
                    json!({"type":"response.content_part.added","output_index":i,
                    "item_id":item["id"],"content_index":0,"part":part}),
                );
            }
            item["content"] = Value::Array(vec![part]);
            self.output.push(item);
            i
        });
        let item = &mut self.output[i];
        if stream {
            let mut delta = json!({"type":format!("response.{kind}.delta"), "output_index":i,
                "item_id":item["id"], "content_index":0, "delta":s});
            if !reasoning {
                delta["logprobs"] = json!(logs);
            }
            events.push(delta);
        }
        let part = &mut item["content"][0];
        if let Value::String(text) = &mut part["text"] {
            text.push_str(s);
        }
        if !logs.is_empty() {
            part["logprobs"].as_array_mut().unwrap().extend(logs);
        }
    }

    fn append_call(
        &mut self,
        index: usize,
        call: &Value,
        stream: bool,
        events: &mut Vec<Value>,
    ) -> Result<()> {
        let function = &call["function"];
        if index == self.calls.len() {
            // Nano announces a call at [ARGS], with its complete name and ID.
            // A nonstreaming length cut can occur even before the first name token.
            let name = function["name"].as_str().context("missing function name")?;
            ensure!(
                !name.is_empty() || self.reason.as_deref() == Some("length"),
                "empty function name"
            );
            let item = json!({"type":"function_call","id":self.item_id("fc"),"status":"in_progress",
                "call_id":required(call,"id")?,"name":name,"arguments":""});
            let i = self.output.len();
            if stream {
                events.push(
                    json!({"type":"response.output_item.added","output_index":i,"item":item}),
                );
            }
            self.calls.push(i);
            self.output.push(item);
        }
        let i = *self
            .calls
            .get(index)
            .context("missing function call header")?;
        let item = &mut self.output[i];
        if let Some(s) = function["arguments"].as_str().filter(|s| !s.is_empty()) {
            if let Value::String(args) = &mut item["arguments"] {
                args.push_str(s);
            }
            if stream {
                events.push(json!({"type":"response.function_call_arguments.delta",
                    "output_index":i,"item_id":item["id"],"delta":s}));
            }
        }
        Ok(())
    }

    fn complete(&mut self) -> Value {
        let mut response = self.response.take();
        let status = match self.reason.as_deref() {
            _ if !response["error"].is_null() => "failed",
            Some("stop" | "tool_calls") => "completed",
            Some(reason @ ("length" | "content_filter")) => {
                let reason = if reason == "length" {
                    "max_output_tokens"
                } else {
                    reason
                };
                response["incomplete_details"] = json!({"reason":reason});
                "incomplete"
            }
            _ => {
                response["error"] = json!({"code":"server_error","message":"missing or invalid chat finish reason"});
                "failed"
            }
        };
        response["status"] = json!(status);
        for item in &mut self.output {
            item["status"] = json!(if status == "completed" {
                "completed"
            } else {
                "incomplete"
            });
        }
        response["output"] = Value::Array(std::mem::take(&mut self.output));
        response
    }
}

fn close_item(i: usize, item: &Value, events: &mut Vec<Value>) {
    let id = &item["id"];
    if item["type"] == "function_call" {
        if item["status"] == "completed" {
            events.push(
                json!({"type":"response.function_call_arguments.done","output_index":i,
                "item_id":id,"name":item["name"],"arguments":item["arguments"]}),
            );
        }
    } else {
        let part = &item["content"][0];
        let kind = part["type"].as_str().unwrap();
        let mut done = json!({"type":format!("response.{kind}.done"),"output_index":i,
            "item_id":id,"content_index":0,"text":part["text"]});
        if kind == "output_text" {
            done["logprobs"] = part["logprobs"].clone();
        }
        events.push(done);
        events.push(json!({"type":"response.content_part.done","output_index":i,
            "item_id":id,"content_index":0,"part":part}));
    }
    events.push(json!({"type":"response.output_item.done","output_index":i,"item":item}));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(body: Value) -> Result<(Value, Responses)> {
        let (bytes, adapter) = translate(&serde_json::to_vec(&body)?)?;
        Ok((serde_json::from_slice(&bytes)?, adapter))
    }

    #[test]
    fn preserves_chat_sampling_and_cache_isolation() -> Result<()> {
        let controls = json!({"min_p":0.07,"logit_bias":{"14":1.5},
            "cache_salt":"private","parallel_tool_calls":false});
        let mut req = controls.clone();
        req["input"] = json!("question");
        let (chat, mut adapter) = request(req)?;
        for (key, value) in controls.as_object().unwrap() {
            assert_eq!(chat[key], *value);
        }
        let reply = adapter.finish(json!({"choices":[{"finish_reason":"stop",
            "message":{"content":"ok"}}]}))?;
        assert_eq!(reply["parallel_tool_calls"], false);
        assert!(reply.get("cache_salt").is_none());
        Ok(())
    }

    #[test]
    fn maps_controls_and_text() -> Result<()> {
        let (chat, _) = request(json!({
            "input":"Hi", "instructions":"Be short", "model":"nano", "stream":true,
            "max_output_tokens":30, "temperature":0.4, "top_p":0.8, "top_k":8, "seed":42,
            "presence_penalty":0.2, "frequency_penalty":-0.1, "reasoning":{"effort":"low"},
            "include":["message.output_text.logprobs"], "text":{"format":{"type":"json_object"}}
        }))?;
        assert_eq!(
            chat,
            json!({
                "messages":[{"role":"system","content":"Be short"},{"role":"user","content":"Hi"}],
                "model":"nano", "stream":true, "stream_options":{"include_usage":true},
                "max_completion_tokens":30, "temperature":0.4, "top_p":0.8, "top_k":8, "seed":42,
                "presence_penalty":0.2, "frequency_penalty":-0.1, "reasoning_effort":"low",
                "logprobs":true, "top_logprobs":0, "response_format":{"type":"json_object"}
            })
        );
        let (chat, _) = request(json!({"input":"x", "top_logprobs":20}))?;
        assert_eq!(chat["logprobs"], true);
        assert_eq!(chat["top_logprobs"], 20);
        Ok(())
    }

    #[test]
    fn omitted_parameters_define_a_no_argument_function() -> Result<()> {
        let (body, _) = request(json!({"input":"now","tools":[{
            "type":"function","name":"clock","strict":true}],"tool_choice":"required"}))?;
        assert_eq!(
            body["tools"][0]["function"]["parameters"]["additionalProperties"],
            false
        );
        Ok(())
    }

    #[test]
    fn translates_function_history_and_schemas() -> Result<()> {
        let schema = json!({"type":"object","properties":{},"additionalProperties":false});
        let body = json!({
            "input":[
                {"role":"developer","content":"brief"},
                {"type":"message","role":"user","content":[{"type":"input_text","text":"time?"}]},
                {"type":"function_call","id":"fc_1","call_id":"c","name":"clock","arguments":"{}"},
                {"type":"function_call_output","call_id":"c","output":"noon"}
            ],
            "tools":[{"type":"function","name":"clock","description":"time","parameters":schema,"strict":true}],
            "tool_choice":{"type":"function","name":"clock"},
            "text":{"format":{"type":"json_schema","name":"result","schema":schema,"strict":true}}
        });
        let (chat, _) = request(body.clone())?;
        assert_eq!(
            chat["messages"],
            json!([
                {"role":"developer","content":"brief"}, {"role":"user","content":"time?"},
                {"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"clock","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"c","content":"noon"}
            ])
        );
        assert_eq!(
            chat["tools"][0]["function"],
            json!({"name":"clock","description":"time","parameters":schema,"strict":true})
        );
        assert_eq!(
            chat["tool_choice"],
            json!({"type":"function","function":{"name":"clock"}})
        );
        assert_eq!(
            chat["response_format"],
            json!({"type":"json_schema","json_schema":{"name":"result","schema":schema,"strict":true}})
        );
        for choice in ["auto", "none", "required"] {
            let mut input = body.clone();
            input["tool_choice"] = json!(choice);
            assert_eq!(request(input)?.0["tool_choice"], choice);
        }
        Ok(())
    }

    #[test]
    fn image_input_preserves_order() -> Result<()> {
        let url = crate::images::fixture(48, 28);
        let mut body = json!({"input":[{"role":"user","content":[
            {"type":"input_text","text":"before"},{"type":"input_image","image_url":url,"detail":"auto"},
            {"type":"input_text","text":"after"}]}]});
        let (chat, _) = request(body.clone())?;
        assert_eq!(
            chat["messages"][0]["content"],
            json!([
            {"type":"text","text":"before"},{"type":"image_url","image_url":{"url":url}},
            {"type":"text","text":"after"}])
        );
        body["input"][0]["role"] = json!("system");
        assert!(request(body).is_err());
        Ok(())
    }

    #[test]
    fn rejects_stateful_or_unsupported_requests() {
        for extra in [
            json!({"store":true}),
            json!({"previous_response_id":"resp_1"}),
            json!({"background":true}),
            json!({"conversation":"c"}),
            json!({"truncation":"auto"}),
            json!({"input":[{"type":"item_reference","id":"x"}]}),
            json!({"input":[{"role":"user","content":[{"type":"input_image","image_url":"x"}]}]}),
            json!({"input":[{"type":"function_call_output","output":"no id"}]}),
            json!({"tools":[{"type":"web_search"}]}),
            json!({"tool_choice":"required"}),
            json!({"text":{"verbosity":"low"}}),
            json!({"reasoning":{"summary":"auto"}}),
            json!({"include":["reasoning.encrypted_content"]}),
            json!({"top_logprobs":21}),
            json!({"top_logprobs":-1}),
            json!({"max_output_tokens":0}),
            json!({"unknown":42}),
        ] {
            let mut body = json!({"input":"hello"});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            assert!(request(body.clone()).is_err(), "{body}");
        }
    }

    fn usage() -> Value {
        json!({"prompt_tokens":10,"completion_tokens":4,"total_tokens":14,
            "prompt_tokens_details":{"cached_tokens":3},"completion_tokens_details":{"reasoning_tokens":2}})
    }

    #[test]
    fn full_response_round_trips_as_history() -> Result<()> {
        let (_, mut adapter) = request(json!({"input":"test","top_logprobs":1}))?;
        let log = json!([{"token":"Hi","logprob":-0.1,"bytes":[72,105],"top_logprobs":[]}]);
        let result = adapter.finish(
            json!({"id":"chatcmpl-a","created":42,"model":"nano","usage":usage(),
            "choices":[{"finish_reason":"tool_calls","logprobs":{"content":log},"message":{
                "reasoning_content":"think","content":"Hi","tool_calls":[
                    {"id":"c","type":"function","function":{"name":"clock","arguments":"{}"}}
                ]}}]}),
        )?;
        assert_eq!(result["object"], "response");
        assert_eq!(result["store"], false);
        assert_eq!(result["status"], "completed");
        assert_eq!(result["created_at"], 42);
        assert_eq!(result["model"], "nano");
        assert_eq!(
            result["output"][0]["content"][0],
            json!({"type":"reasoning_text","text":"think"})
        );
        assert_eq!(
            result["output"][1]["content"][0],
            json!({"type":"output_text","text":"Hi","annotations":[],"logprobs":log})
        );
        assert_eq!(result["output"][2]["call_id"], "c");
        assert_eq!(
            result["usage"],
            json!({"input_tokens":10,"output_tokens":4,"total_tokens":14,
            "input_tokens_details":{"cached_tokens":3},"output_tokens_details":{"reasoning_tokens":2}})
        );
        let mut history = vec![json!({"role":"user","content":"test"})];
        history.extend_from_slice(result["output"].as_array().unwrap());
        history.push(json!({"type":"function_call_output","call_id":"c","output":"12:00"}));
        let (chat, _) = request(json!({"input":history}))?;
        assert_eq!(chat["messages"][1]["reasoning_content"], "think");
        assert_eq!(chat["messages"][2]["content"], "Hi");
        assert_eq!(chat["messages"][3]["tool_calls"][0]["id"], "c");
        Ok(())
    }

    #[test]
    fn stream_correlates_items_and_waits_for_usage() -> Result<()> {
        let (_, mut adapter) = request(json!({"input":"x","stream":true,"top_logprobs":0}))?;
        let mut events = Vec::new();
        let log = json!([{"token":"a","logprob":-0.2,"bytes":[97],"top_logprobs":[]}]);
        for delta in [
            json!({"role":"assistant"}),
            json!({"reasoning_content":"plan"}),
            json!({"content":"a"}),
            json!({"content":"b"}),
            json!({"tool_calls":[{"index":0,"id":"c","function":{"name":"f","arguments":"{"}}]}),
            json!({"tool_calls":[{"index":1,"id":"d","function":{"name":"g","arguments":"{}"}}]}),
            json!({"tool_calls":[{"index":0,"function":{"arguments":"}"}}]}),
        ] {
            let logs = if delta["content"] == "a" {
                json!({"content":log})
            } else {
                Value::Null
            };
            events.extend(
                adapter.event(json!({"id":"chatcmpl-b","model":"nano","created":10,
                "choices":[{"delta":delta,"logprobs":logs}]}))?,
            );
        }
        events
            .extend(adapter.event(json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}))?);
        events.extend(adapter.event(json!({"choices":[],"usage":usage()}))?);
        assert!(!events.iter().any(|e| e["type"] == "response.completed"));
        events.extend(adapter.done()?);
        assert_eq!(events[0]["type"], "response.created");
        assert_eq!(events[1]["type"], "response.in_progress");
        let last = events.last().unwrap();
        assert_eq!(last["type"], "response.completed");
        let response = &last["response"];
        assert_eq!(response["id"], events[0]["response"]["id"]);
        assert_eq!(response["usage"]["input_tokens"], 10);
        let output = &response["output"];
        assert_eq!(output[1]["content"][0]["text"], "ab");
        assert_eq!(output[1]["content"][0]["logprobs"], log);
        assert_eq!(output[2]["arguments"], "{}");
        assert_eq!(output[3]["call_id"], "d");
        for (i, event) in events.iter().enumerate() {
            assert_eq!(event["sequence_number"], i);
            if let Some(index) = event["output_index"].as_u64() {
                let id = &output[index as usize]["id"];
                assert!(event["item_id"] == *id || event["item"]["id"] == *id);
            }
        }
        for (name, count) in [
            ("output_item.added", 4),
            ("output_item.done", 4),
            ("reasoning_text.delta", 1),
            ("reasoning_text.done", 1),
            ("output_text.delta", 2),
            ("output_text.done", 1),
            ("function_call_arguments.delta", 3),
            ("function_call_arguments.done", 2),
        ] {
            assert_eq!(
                events
                    .iter()
                    .filter(|e| e["type"] == format!("response.{name}"))
                    .count(),
                count,
                "{name}"
            );
        }
        Ok(())
    }

    #[test]
    fn stream_keeps_scores_before_utf8_is_complete() -> Result<()> {
        let (_, mut stream) = request(json!({"input":"x","stream":true,"top_logprobs":0}))?;
        let log = json!([{"token":"�","bytes":[195],"logprob":-0.1,"top_logprobs":[]}]);
        let events = stream
            .event(json!({"choices":[{"delta":{"content":""},"logprobs":{"content":log}}]}))?;
        assert_eq!(events.last().unwrap()["logprobs"], log);
        stream.event(json!({"choices":[{"delta":{"content":"é"},"finish_reason":"stop"}]}))?;
        let events = stream.done()?;
        let part = &events.last().unwrap()["response"]["output"][0]["content"][0];
        assert_eq!(part["logprobs"], log);
        assert_eq!(part["text"], "é");
        Ok(())
    }

    #[test]
    fn truncated_calls_stay_incomplete() -> Result<()> {
        let (_, mut adapter) = request(json!({"input":"x"}))?;
        let result = adapter.finish(json!({"choices":[{"finish_reason":"length","message":{
            "tool_calls":[{"id":"c","function":{"name":"","arguments":""}}]}}]}))?;
        assert_eq!(result["status"], "incomplete");
        assert_eq!(result["output"][0]["status"], "incomplete");
        let (_, mut stream) = request(json!({"input":"x","stream":true}))?;
        stream.event(
            json!({"choices":[{"finish_reason":"length","delta":{"tool_calls":[
            {"id":"c","index":0,"function":{"name":"f","arguments":"{"}}]}}]}),
        )?;
        let events = stream.done()?;
        assert_eq!(events.last().unwrap()["type"], "response.incomplete");
        assert!(
            !events
                .iter()
                .any(|e| e["type"] == "response.function_call_arguments.done")
        );
        Ok(())
    }

    #[test]
    fn length_and_errors_never_report_success() -> Result<()> {
        let (_, mut partial) = request(json!({"input":"test"}))?;
        let result = partial
            .finish(json!({"choices":[{"finish_reason":"length","message":{"content":"half"}}]}))?;
        assert_eq!(result["status"], "incomplete");
        assert_eq!(result["output"][0]["status"], "incomplete");
        assert_eq!(result["incomplete_details"]["reason"], "max_output_tokens");
        let (_, mut stream) = request(json!({"input":"test","stream":true}))?;
        stream.event(json!({"choices":[{"delta":{"content":"half"}}]}))?;
        let events =
            stream.event(json!({"error":{"type":"server_error","message":"interrupted"}}))?;
        let last = events.last().unwrap();
        assert_eq!(last["type"], "response.failed");
        assert_eq!(last["response"]["error"]["message"], "interrupted");
        assert!(stream.done()?.is_empty());
        Ok(())
    }
}
