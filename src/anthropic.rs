use anyhow::{Context, Result, bail, ensure};
use blocks::history;
use serde_json::{Value, json, value::RawValue};

mod blocks;
pub(crate) mod output;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Version {
    /// 2023-06-01
    Legacy,
    /// 2026-10-21
    Current,
}

pub(crate) fn error(status: &str, message: &str) -> Value {
    let kind = match status.split_whitespace().next() {
        Some("401") => "authentication_error",
        Some("403") => "permission_error",
        Some("404") => "not_found_error",
        Some("413") => "request_too_large",
        Some("429") => "rate_limit_error",
        Some("500" | "503") => "api_error",
        _ => "invalid_request_error",
    };
    json!({"type":"error","error":{"type":kind,"message":message}})
}

pub(crate) fn translate(body: &[u8], ver: Version, count: bool) -> Result<Value> {
    #[derive(serde::Deserialize)]
    struct RawFields<'a> {
        #[serde(borrow)]
        tools: Option<&'a RawValue>,
        #[serde(borrow)]
        messages: &'a RawValue,
    }
    let raw: RawFields = serde_json::from_slice(body)?;
    if let Some(tools) = raw.tools {
        crate::grammar::check_constraint_numbers(tools.get().as_bytes())?;
    }
    // Only tool_use.input accepts numbers in the message history.
    crate::grammar::check_tool_numbers(raw.messages.get().as_bytes())?;
    let req: Value = serde_json::from_slice(body)?;
    let fields = match (count, ver) {
        (true, _) => "model system messages tools tool_choice",
        (false, Version::Current) => {
            "model system messages tools tool_choice max_tokens stream stop_sequences"
        }
        (false, Version::Legacy) => {
            "model system messages tools tool_choice max_tokens stream stop_sequences temperature top_k top_p"
        }
    };
    only(&req, fields)?;
    let mut chat = json!({
        "model":required(&req, "model")?,
        "chat_template_kwargs":{"enable_thinking":false}
    });
    chat["messages"] = Value::Array(history(&req)?);
    configure_tools(&req, &mut chat)?;
    if !count {
        configure_generation(&req, &mut chat)?;
    }
    Ok(chat)
}

fn only(v: &Value, allowed: &str) -> Result<()> {
    for key in v.as_object().context("expected object")?.keys() {
        ensure!(
            allowed.split_ascii_whitespace().any(|k| k == key),
            "unsupported field: {key}"
        );
    }
    Ok(())
}

fn required<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v[key]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .with_context(|| format!("missing or invalid {key}"))
}

fn configure_tools(req: &Value, chat: &mut Value) -> Result<()> {
    let mut names = std::collections::HashSet::new();
    if let Some(tools) = req.get("tools") {
        let tools = tools.as_array().context("expected tools array")?;
        let mut mapped = Vec::with_capacity(tools.len());
        for tool in tools {
            only(tool, "type name description input_schema strict")?;
            let name = required(tool, "name")?;
            ensure!(names.insert(name), "duplicate tool");
            ensure!(
                tool.get("type").is_none_or(|t| t == "custom")
                    && tool["input_schema"]["type"] == "object",
                "expected custom object tool"
            );
            let mut item = json!({"type":"function","function":{
                "name":name,"parameters":tool["input_schema"]
            }});
            if let Some(description) = tool.get("description") {
                ensure!(description.is_string(), "expected tool description string");
                item["function"]["description"] = description.clone();
            }
            if let Some(strict) = tool.get("strict") {
                ensure!(strict.is_boolean(), "expected boolean strict");
                item["function"]["strict"] = strict.clone();
            }
            mapped.push(item);
        }
        chat["tools"] = Value::Array(mapped);
    }
    if let Some(choice) = req.get("tool_choice") {
        let kind = required(choice, "type")?;
        let fields = match kind {
            "none" => "type",
            "tool" => "type name disable_parallel_tool_use",
            _ => "type disable_parallel_tool_use",
        };
        only(choice, fields)?;
        chat["tool_choice"] = match kind {
            "auto" | "none" => json!(kind),
            "any" if !names.is_empty() => json!("required"),
            "tool" => {
                let name = required(choice, "name")?;
                ensure!(names.contains(name), "unknown tool");
                json!({"type":"function","function":{"name":name}})
            }
            _ => bail!("invalid tool choice"),
        };
        if let Some(flag) = choice.get("disable_parallel_tool_use") {
            let disabled = flag
                .as_bool()
                .context("expected boolean disable_parallel_tool_use")?;
            chat["parallel_tool_calls"] = Value::Bool(!disabled);
        }
    }
    Ok(())
}

fn configure_generation(req: &Value, chat: &mut Value) -> Result<()> {
    ensure!(
        req["max_tokens"].as_u64().is_some_and(|n| n > 0),
        "expected positive max_tokens"
    );
    chat["max_tokens"] = req["max_tokens"].clone();
    if let Some(stream) = req.get("stream") {
        ensure!(stream.is_boolean(), "expected boolean stream");
        chat["stream"] = stream.clone();
    }
    if let Some(stops) = req.get("stop_sequences") {
        ensure!(
            stops
                .as_array()
                .is_some_and(|a| a.iter().all(Value::is_string)),
            "expected stop_sequences array of strings"
        );
        chat["stop"] = stops.clone();
    }
    for key in ["temperature", "top_p"] {
        if let Some(value) = req.get(key) {
            ensure!(
                value.as_f64().is_some_and(|n| (0.0..=1.0).contains(&n)),
                "invalid {key}"
            );
            chat[key] = value.clone();
        }
    }
    if let Some(value) = req.get("top_k") {
        let limit = u64::from(crate::tokenizer::VOCAB);
        ensure!(
            value.as_u64().is_some_and(|n| (1..=limit).contains(&n)),
            "invalid top_k"
        );
        chat["top_k"] = value.clone();
    }
    Ok(())
}
