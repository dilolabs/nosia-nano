use super::*;
use crate::chat::Reply;

fn base(id: &str, model: &str, input: usize, output: usize) -> Value {
    json!({
        "type":"message","role":"assistant","model":model,
        "id":format!("msg_{}", id.trim_start_matches("chatcmpl-")),
        "content":[],"stop_reason":null,"stop_sequence":null,
        "usage":{"input_tokens":input,"output_tokens":output}
    })
}

pub(crate) fn message(
    id: &str,
    model: &str,
    input: usize,
    output: usize,
    reply: &Reply,
    reason: &str,
) -> Result<Value> {
    let mut msg = base(id, model, input, output);
    let mut blocks = vec![];
    if !reply.content.is_empty() {
        blocks.push(json!({"type":"text","text":reply.content}));
    }
    let stop = match reason {
        "length" => "max_tokens",
        // A stop in reasoning can follow a complete call. Suppress the whole batch.
        "stop" | "tool_calls" if reply.stop_sequence.is_some() => {
            msg["stop_sequence"] = json!(reply.stop_sequence);
            "stop_sequence"
        }
        "stop" => "end_turn",
        "tool_calls" => {
            let chat = reply.message();
            let calls = chat["tool_calls"].as_array().context("missing calls")?;
            ensure!(!calls.is_empty(), "empty calls");
            for call in calls {
                let function = &call["function"];
                let raw = required(function, "arguments")?;
                let args: Value = serde_json::from_str(raw)?;
                ensure!(args.is_object(), "invalid tool input");
                crate::grammar::check_tool_numbers(raw.as_bytes())?;
                blocks.push(json!({
                    "type":"tool_use","id":format!("toolu_{}", required(call, "id")?),
                    "name":required(function, "name")?,"input":args
                }));
            }
            "tool_use"
        }
        _ => bail!("unexpected finish reason"),
    };
    msg["content"] = Value::Array(blocks);
    msg["stop_reason"] = json!(stop);
    Ok(msg)
}

pub(crate) fn start(id: &str, model: &str, input: usize) -> Value {
    json!({"type":"message_start","message":base(id, model, input, 0)})
}

// `sent` is the previous byte length of the same append-only Reply::content.
pub(crate) fn text(visible: &str, sent: &mut usize) -> Vec<Value> {
    if *sent == visible.len() {
        return vec![];
    }
    let mut events = vec![];
    if *sent == 0 {
        events.push(json!({
            "type":"content_block_start","index":0,
            "content_block":{"type":"text","text":""}
        }));
    }
    events.push(json!({
        "type":"content_block_delta","index":0,
        "delta":{"type":"text_delta","text":&visible[*sent..]}
    }));
    *sent = visible.len();
    events
}

pub(crate) fn end(msg: &Value) -> Result<Vec<Value>> {
    let mut events = vec![];
    let blocks = msg["content"].as_array().context("missing content")?;
    for (i, block) in blocks.iter().enumerate() {
        // Text was already streamed; tools are released only from the final message.
        if block["type"] == "tool_use" {
            events.push(json!({
                "type":"content_block_start","index":i,
                "content_block":{"type":"tool_use","id":block["id"],"name":block["name"],"input":{}}
            }));
            events.push(json!({
                "type":"content_block_delta","index":i,
                "delta":{"type":"input_json_delta","partial_json":serde_json::to_string(&block["input"])?}
            }));
        }
        events.push(json!({"type":"content_block_stop","index":i}));
    }
    events.push(json!({
        "type":"message_delta",
        "delta":{"stop_reason":msg["stop_reason"],"stop_sequence":msg["stop_sequence"]},
        "usage":{"output_tokens":msg["usage"]["output_tokens"]}
    }));
    events.push(json!({"type":"message_stop"}));
    Ok(events)
}
