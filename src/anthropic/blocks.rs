use super::*;
use std::{borrow::Cow, collections::HashSet};

fn parts(content: &Value) -> Result<Cow<'_, [Value]>> {
    match content {
        Value::String(s) => Ok(Cow::Owned(vec![json!({"type":"text","text":s})])),
        Value::Array(blocks) if !blocks.is_empty() => Ok(Cow::Borrowed(blocks)),
        _ => bail!("expected a string or nonempty array of blocks"),
    }
}

fn text(block: &Value) -> Result<&str> {
    only(block, "type text citations")?;
    ensure!(
        block["type"] == "text" && block["citations"].is_null(),
        "expected plain text"
    );
    block["text"].as_str().context("missing text")
}

fn joined(content: &Value) -> Result<String> {
    Ok(parts(content)?
        .iter()
        .map(text)
        .collect::<Result<Vec<_>>>()?
        .join("\n\n"))
}

fn image(block: &Value) -> Result<Value> {
    only(block, "type source")?;
    let source = &block["source"];
    only(source, "type media_type data")?;
    let mime = required(source, "media_type")?;
    ensure!(
        source["type"] == "base64" && matches!(mime, "image/png" | "image/jpeg" | "image/webp"),
        "expected inline PNG, JPEG or WebP"
    );
    let data = required(source, "data")?;
    Ok(json!({"type":"image_url","image_url":{"url":format!("data:{mime};base64,{data}")}}))
}

fn tool_use(block: &Value, pending: &mut HashSet<String>) -> Result<Value> {
    only(block, "type id name input caller toolset_name")?;
    ensure!(
        block["caller"].is_null() && block["toolset_name"].is_null() && block["input"].is_object(),
        "invalid tool_use"
    );
    let id = required(block, "id")?;
    ensure!(
        id != "null" && pending.insert(id.to_owned()),
        "invalid tool id"
    );
    let name = required(block, "name")?;
    Ok(json!({"type":"function","id":id,"function":{"name":name,"arguments":block["input"]}}))
}

fn tool_result(block: &Value, pending: &mut HashSet<String>) -> Result<Value> {
    only(block, "type tool_use_id content is_error")?;
    let id = required(block, "tool_use_id")?;
    ensure!(pending.remove(id), "unexpected tool result");
    let mut result = joined(&block["content"])?;
    if let Some(flag) = block.get("is_error")
        && flag.as_bool().context("expected boolean is_error")?
    {
        result.insert_str(0, "Tool error: ");
    }
    Ok(json!({"role":"tool","tool_call_id":id,"content":result}))
}

pub(super) fn history(req: &Value) -> Result<Vec<Value>> {
    let mut out = vec![];
    if let Some(system) = req.get("system") {
        out.push(json!({"role":"system","content":joined(system)?}));
    }
    let messages = req["messages"].as_array().context("expected messages")?;
    ensure!(
        messages.first().is_some_and(|m| m["role"] == "user")
            && messages.last().is_some_and(|m| m["role"] == "user"),
        "expected user first and last"
    );
    let mut pending = HashSet::new();
    let mut previous = "";
    for message in messages {
        only(message, "role content")?;
        let role = required(message, "role")?;
        // Chat groups adjacent messages by role, so calls and results can span messages.
        if role == "assistant" && role != previous {
            ensure!(pending.is_empty(), "missing tool results");
        }
        previous = role;
        let mut content = vec![];
        let mut calls = vec![];
        for block in parts(&message["content"])?.iter() {
            match (role, required(block, "type")?) {
                ("user" | "assistant", "text") if pending.is_empty() => {
                    content.push(json!({"type":"text","text":text(block)?}));
                }
                ("user", "image") if pending.is_empty() => content.push(image(block)?),
                ("assistant", "tool_use") => calls.push(tool_use(block, &mut pending)?),
                ("user", "tool_result") => out.push(tool_result(block, &mut pending)?),
                _ => bail!("unsupported role, block or block order"),
            }
        }
        if content.is_empty() && calls.is_empty() {
            continue;
        }
        let mut item = json!({"role":role});
        item["content"] = Value::Array(content);
        if !calls.is_empty() {
            item["tool_calls"] = Value::Array(calls);
        }
        out.push(item);
    }
    ensure!(pending.is_empty(), "missing tool results");
    Ok(out)
}
