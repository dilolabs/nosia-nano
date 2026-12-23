use super::*;
use crate::chat::{ARGS, END_THINK, EOS, Reply, THINK, TOOL_CALL};

fn conversation() -> Value {
    json!({"model":"m", "system":[{"type":"text","text":"brief"}], "messages":[
        {"role":"user","content":"read"},
        {"role":"assistant","content":[
            {"type":"text","text":"OK","citations":null},
            {"type":"tool_use","id":"a","name":"read","input":{"n":1},"caller":null},
            {"type":"tool_use","id":"b","name":"read","input":{"n":2}}]},
        {"role":"user","content":[
            {"type":"tool_result","tool_use_id":"b","content":"missing","is_error":true},
            {"type":"tool_result","tool_use_id":"a","content":[{"type":"text","text":"yes"}]},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"YQ=="}},
            {"type":"text","text":"compare"}]}]})
}

#[test]
fn history_preserves_ids_blocks_and_errors() -> Result<()> {
    let m = history(&conversation())?;
    assert_eq!(m[0], json!({"role":"system","content":"brief"}));
    assert_eq!(
        m[1],
        json!({"role":"user","content":[{"type":"text","text":"read"}]})
    );
    assert_eq!(
        m[2],
        json!({"role":"assistant","content":[{"type":"text","text":"OK"}],"tool_calls":[
            {"type":"function","id":"a","function":{"name":"read","arguments":{"n":1}}},
            {"type":"function","id":"b","function":{"name":"read","arguments":{"n":2}}}
        ]})
    );
    assert_eq!(
        m[3],
        json!({"role":"tool","tool_call_id":"b","content":"Tool error: missing"})
    );
    assert_eq!(
        m[4],
        json!({"role":"tool","tool_call_id":"a","content":"yes"})
    );
    assert_eq!(
        m[5]["content"][0]["image_url"]["url"],
        "data:image/png;base64,YQ=="
    );
    assert_eq!(m[5]["content"][1]["text"], "compare");
    Ok(())
}

#[test]
fn history_rejects_reordering_or_missing_results() {
    for (ptr, bad) in [
        ("/messages/1/content/2/id", json!("a")),
        ("/messages/2/content/1/tool_use_id", json!("b")),
        ("/messages/2/content/0/tool_use_id", json!("unknown")),
        (
            "/messages/2/content/0",
            json!({"type":"text","text":"early"}),
        ),
        (
            "/messages/1/content/2",
            json!({"type":"text","text":"late"}),
        ),
        ("/messages/2/content/2/source/type", json!("url")),
        (
            "/messages/2/content/2/source/media_type",
            json!("image/gif"),
        ),
        ("/messages/1/content/1/input", json!([])),
        ("/messages/1/content/1/name", json!("  ")),
        ("/messages/2/content/0/is_error", json!("true")),
        ("/messages/2/content/2/source/data", json!("")),
        ("/messages/1/content/1/caller", json!({"type":"direct"})),
        ("/messages/1/content/0/citations", json!([{}])),
        ("/messages/2/content", json!([])),
        ("/messages/0/role", json!("system")),
        ("/messages/2/role", json!("assistant")),
    ] {
        let mut v = conversation();
        *v.pointer_mut(ptr).unwrap() = bad;
        assert!(history(&v).is_err(), "{ptr}");
    }
}

#[test]
fn history_checks_fields_without_restricting_tool_inputs() -> Result<()> {
    let mut req = conversation();
    let call = &mut req["messages"][1]["content"][1];
    call["input"] = json!({"custom":{"type":"client"}});
    call["toolset_name"] = Value::Null;
    let m = history(&req)?;
    assert_eq!(
        m[2]["tool_calls"][0]["function"]["arguments"],
        json!({"custom":{"type":"client"}})
    );
    req["messages"][1]["content"][1]["toolset_name"] = json!("tools");
    assert!(history(&req).is_err());
    for ptr in [
        "/system/0",
        "/messages/0",
        "/messages/1/content/0",
        "/messages/1/content/1",
        "/messages/2/content/0",
        "/messages/2/content/1/content/0",
        "/messages/2/content/2",
        "/messages/2/content/2/source",
    ] {
        let mut req = conversation();
        req.pointer_mut(ptr).unwrap()["extra"] = Value::Null;
        assert!(history(&req).is_err(), "{ptr}");
    }
    Ok(())
}

#[test]
fn history_joins_system_and_result_text() -> Result<()> {
    let mut req = conversation();
    let text = json!([{"type":"text","text":"one"},{"type":"text","text":"two"}]);
    req["system"] = text.clone();
    let result = &mut req["messages"][2]["content"][0];
    result["content"] = text;
    result["is_error"] = json!(false);
    let m = history(&req)?;
    assert_eq!(m[0]["content"], "one\n\ntwo");
    assert_eq!(m[3]["content"], "one\n\ntwo");
    Ok(())
}

#[test]
fn history_preserves_user_image_order() -> Result<()> {
    let req = json!({"system":"brief","messages":[{"role":"user","content":[
        {"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"YQ=="}},
        {"type":"text","text":"then"},
        {"type":"image","source":{"type":"base64","media_type":"image/webp","data":"Yg=="}}]}]});
    let m = history(&req)?;
    assert_eq!(m[0]["content"], "brief");
    assert_eq!(
        m[1]["content"],
        json!([
            {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,YQ=="}},
            {"type":"text","text":"then"},
            {"type":"image_url","image_url":{"url":"data:image/webp;base64,Yg=="}}
        ])
    );
    Ok(())
}

fn split_calls_and_results() -> Value {
    json!({"messages":[
        {"role":"user","content":"read"},
        {"role":"assistant","content":[{"type":"tool_use","id":"a","name":"read","input":{}}]},
        {"role":"assistant","content":[{"type":"tool_use","id":"b","name":"read","input":{}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"b","content":"two"}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"one"}]}
    ]})
}

#[test]
fn history_tracks_calls_across_adjacent_messages() -> Result<()> {
    let m = history(&split_calls_and_results())?;
    assert_eq!(m.len(), 5);
    assert_eq!(m[1]["content"], json!([]));
    assert_eq!(m[1]["tool_calls"][0]["id"], "a");
    assert_eq!(m[2]["tool_calls"][0]["id"], "b");
    assert_eq!(m[3]["tool_call_id"], "b");
    assert_eq!(m[4]["tool_call_id"], "a");
    Ok(())
}

#[test]
fn history_rejects_a_missing_final_result() {
    let mut req = conversation();
    req["messages"][2]["content"]
        .as_array_mut()
        .unwrap()
        .truncate(1);
    assert!(history(&req).is_err());
}

#[test]
fn history_omits_empty_user_turns_after_results() -> Result<()> {
    let mut req = conversation();
    req["messages"][2]["content"]
        .as_array_mut()
        .unwrap()
        .truncate(2);
    let m = history(&req)?;
    assert_eq!(m.len(), 5);
    assert_eq!(m[4]["role"], "tool");
    Ok(())
}

#[test]
fn history_rejects_interrupted_or_duplicate_calls_across_messages() {
    let original = split_calls_and_results();
    for (index, extra) in [
        (2, json!({"role":"assistant","content":"too late"})),
        (2, original["messages"][1].clone()),
        (4, json!({"role":"user","content":"too early"})),
        (4, original["messages"][3].clone()),
    ] {
        let mut req = original.clone();
        req["messages"].as_array_mut().unwrap().insert(index, extra);
        assert!(history(&req).is_err(), "{req}");
    }

    // A user returning only one result cannot start another round of calls.
    let mut req = original;
    let messages = req["messages"].as_array_mut().unwrap();
    messages.insert(
        4,
        json!({"role":"assistant","content":[
            {"type":"tool_use","id":"c","name":"read","input":{}}
        ]}),
    );
    messages.push(json!({"role":"user","content":[
        {"type":"tool_result","tool_use_id":"c","content":"three"}
    ]}));
    assert!(history(&req).is_err());
}

fn adapt(v: &Value, ver: Version, count: bool) -> Result<Value> {
    translate(&serde_json::to_vec(v)?, ver, count)
}

#[test]
fn request_count_and_create_share_the_prompt() -> Result<()> {
    for ver in [Version::Current, Version::Legacy] {
        let mut v = conversation();
        v["tools"] = json!([{"name":"read","input_schema":{"type":"object"},"strict":true}]);
        v["tool_choice"] = json!({"type":"any","disable_parallel_tool_use":true});
        let count = adapt(&v, ver, true)?;
        assert_eq!(count["model"], "m");
        assert_eq!(count["messages"], Value::Array(history(&v)?));
        assert_eq!(count["tool_choice"], "required");
        assert_eq!(count["parallel_tool_calls"], false);
        assert_eq!(count["tools"][0]["function"]["strict"], true);
        assert_eq!(count["chat_template_kwargs"]["enable_thinking"], false);
        assert!(adapt(&v, ver, false).is_err());
        v["max_tokens"] = json!(40);
        assert!(adapt(&v, ver, true).is_err());
        let mut create = adapt(&v, ver, false)?;
        assert_eq!(
            create.as_object_mut().unwrap().remove("max_tokens"),
            Some(json!(40))
        );
        assert_eq!(create, count, "{ver:?}");
    }
    Ok(())
}

#[test]
fn request_requires_a_nonblank_model() {
    let mut v = json!({"messages":[{"role":"user","content":"hello"}]});
    assert!(adapt(&v, Version::Current, true).is_err());
    v["model"] = json!("  ");
    assert!(adapt(&v, Version::Current, true).is_err());
}

#[test]
fn request_rejects_plain_assistant_text_at_either_end() -> Result<()> {
    let user = json!({"role":"user","content":"hello"});
    let assistant = json!({"role":"assistant","content":"hi"});
    let mut v = json!({"model":"m","messages":[user, assistant, user]});
    adapt(&v, Version::Current, true)?;
    for messages in [json!([assistant, user]), json!([user, assistant])] {
        v["messages"] = messages;
        assert!(adapt(&v, Version::Current, true).is_err(), "{v}");
    }
    Ok(())
}

#[test]
fn request_rejects_lossy_schema_numbers_before_translation() {
    let body = br#"{"model":"m","messages":[{"role":"user","content":"x"}],"tools":[{"name":"f","input_schema":{"type":"object","minimum":1.00000000000000001}}]}"#;
    let err = translate(body, Version::Current, true).unwrap_err();
    assert!(err.to_string().contains("precision"), "{err}");

    // Schema constraints still pass through f64, even for an exact JSON integer.
    let mut v = conversation();
    v["tools"] = json!([{"name":"read","input_schema":{"type":"object","const":{"id":u64::MAX}}}]);
    let err = adapt(&v, Version::Current, true).unwrap_err();
    assert!(err.to_string().contains("precision"), "{err}");
}

#[test]
fn request_preserves_exact_tool_numbers_and_quoted_digits() -> Result<()> {
    let input = json!({"ids":[u64::MAX, i64::MIN, 9007199254740993u64],
        "nested":{"price":0.1,"rate":1.25e-8,"note":"\"18446744073709551617\" \\ 1.00000000000000001"}});
    let mut v = conversation();
    v["messages"][1]["content"][1]["input"] = input.clone();
    for count in [true, false] {
        if !count {
            v["max_tokens"] = json!(8);
        }
        let chat = adapt(&v, Version::Current, count)?;
        assert_eq!(
            chat["messages"][2]["tool_calls"][0]["function"]["arguments"],
            input
        );
    }

    Ok(())
}

#[test]
fn request_maps_custom_tools_and_selection() -> Result<()> {
    let mut v = conversation();
    v["tools"] = json!([{"type":"custom","name":"read","description":"Read a file",
        "input_schema":{"type":"object","properties":{"n":{"type":"integer"}}},"strict":false}]);
    v["tool_choice"] = json!({"type":"none"});
    let none = adapt(&v, Version::Current, true)?;
    assert_eq!(none["tool_choice"], "none");
    assert!(none.get("parallel_tool_calls").is_none());
    v["tool_choice"] = json!({"type":"auto","disable_parallel_tool_use":false});
    let auto = adapt(&v, Version::Current, true)?;
    assert_eq!(auto["tool_choice"], "auto");
    assert_eq!(auto["parallel_tool_calls"], true);
    assert_eq!(
        auto["tools"],
        json!([{"type":"function","function":{
            "name":"read","description":"Read a file",
            "parameters":v["tools"][0]["input_schema"],"strict":false
        }}])
    );
    v["tool_choice"] = json!({"type":"tool","name":"read"});
    let named = adapt(&v, Version::Current, true)?;
    assert_eq!(
        named["tool_choice"],
        json!({"type":"function","function":{"name":"read"}})
    );
    Ok(())
}

#[test]
fn request_rejects_invalid_tool_definitions_and_choices() {
    let mut v = conversation();
    let tool = json!({"name":"read","input_schema":{"type":"object"}});
    v["tool_choice"] = json!({"type":"any"});
    assert!(adapt(&v, Version::Current, true).is_err());
    v["tools"] = json!([tool]);
    for choice in [
        json!({"type":"tool","name":"absent"}),
        json!({"type":"auto","name":"read"}),
        json!({"type":"auto","disable_parallel_tool_use":1}),
        json!({"type":"none","disable_parallel_tool_use":false}),
        json!({"type":"required"}),
    ] {
        v["tool_choice"] = choice;
        assert!(adapt(&v, Version::Current, true).is_err(), "{v}");
    }
    v["tool_choice"] = json!({"type":"none"});
    v["tools"] = json!([tool, tool]);
    assert!(adapt(&v, Version::Current, true).is_err());
    for (field, value) in [
        ("strict", json!("true")),
        ("description", json!(1)),
        ("name", json!(" ")),
        ("input_schema", json!({"type":"array"})),
        ("type", json!("web_search_20250305")),
        ("cache_control", json!({})),
    ] {
        v["tools"] = json!([tool]);
        v["tools"][0][field] = value;
        assert!(adapt(&v, Version::Current, true).is_err(), "{field}");
    }
}

#[test]
fn request_count_rejects_all_generation_fields() {
    for (field, value) in [
        ("max_tokens", json!(1)),
        ("stream", json!(false)),
        ("stop_sequences", json!(["end"])),
        ("temperature", json!(0.7)),
        ("top_p", json!(0.5)),
        ("top_k", json!(3)),
    ] {
        let mut v = conversation();
        v[field] = value;
        for ver in [Version::Current, Version::Legacy] {
            let err = adapt(&v, ver, true).unwrap_err();
            assert!(err.to_string().contains(field), "{ver:?}: {err}");
        }
    }
}

#[test]
fn request_maps_generation_fields_and_limits_sampling_to_legacy() -> Result<()> {
    let mut v = conversation();
    v["max_tokens"] = json!(40);
    v["stream"] = json!(true);
    v["stop_sequences"] = json!(["end", "stop"]);
    let create = adapt(&v, Version::Current, false)?;
    assert_eq!(create["stream"], true);
    assert_eq!(create["stop"], v["stop_sequences"]);
    assert!(create.get("stop_sequences").is_none());
    for (field, value) in [
        ("temperature", json!(0.7)),
        ("top_p", json!(0.5)),
        ("top_k", json!(3)),
    ] {
        v[field] = value;
        let err = adapt(&v, Version::Current, false).unwrap_err();
        assert!(err.to_string().contains(field), "{err}");
        assert_eq!(adapt(&v, Version::Legacy, false)?[field], v[field]);
        v.as_object_mut().unwrap().remove(field);
    }
    v["temperature"] = json!(0);
    v["top_p"] = json!(1);
    v["top_k"] = json!(262144);
    adapt(&v, Version::Legacy, false)?;
    Ok(())
}

#[test]
fn request_rejects_unrepresentable_options() {
    for (key, val) in [
        ("thinking", json!({"type":"enabled"})),
        ("cache_control", json!({})),
        ("output_config", json!({})),
        ("stop_sequences", json!("stop")),
        ("stop_sequences", json!(["stop", null])),
        ("stream", json!(1)),
        ("max_tokens", json!(0)),
        ("max_tokens", json!(-1)),
        ("max_tokens", json!(1.5)),
        ("n", json!(2)),
        ("temperature", json!(1.1)),
        ("top_k", json!(0)),
        ("top_k", json!(262145)),
        ("top_p", json!(-1)),
        (
            "tools",
            json!([{"name":"web","type":"web_search_20250305"}]),
        ),
        ("tool_choice", json!({"type":"tool","name":"absent"})),
    ] {
        let mut v = conversation();
        v["max_tokens"] = json!(1);
        v[key] = val;
        assert!(
            adapt(&v, Version::Legacy, false).is_err(),
            "{key}: {}",
            v[key]
        );
    }
}

#[test]
fn output_keeps_calls_until_the_whole_turn_succeeds() -> Result<()> {
    let mut r = Reply::new(true, true, vec![]);
    let mut sent = 0;
    for (id, piece) in [
        (THINK, ""),
        (1000, "private"),
        (END_THINK, ""),
        (1000, "hi"),
        (TOOL_CALL, ""),
        (1000, "read"),
        (ARGS, ""),
        (1000, "{}"),
    ] {
        r.push(id, piece.as_bytes(), true);
    }
    let live = output::text(&r.content, &mut sent);
    assert_eq!(live.len(), 2);
    assert_eq!(live[1]["delta"]["text"], "hi");
    assert!(output::text(&r.content, &mut sent).is_empty());
    r.push(TOOL_CALL, b"", true);
    let reason = r.finish(false)?;
    let cut = output::message("chatcmpl-a", "m", 15, 9, &r, reason)?;
    assert_eq!(cut["stop_reason"], "max_tokens");
    assert_eq!(cut["content"], json!([{"type":"text","text":"hi"}]));
    assert!(!cut.to_string().contains("private"));
    assert_eq!(
        output::end(&cut)?,
        [
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":"max_tokens","stop_sequence":null},
                "usage":{"output_tokens":9}}),
            json!({"type":"message_stop"}),
        ]
    );

    r.push(1000, b"read", true);
    r.push(ARGS, b"", true);
    r.push(1000, br#"{"n":1}"#, true);
    r.push(EOS, b"", true);
    let reason = r.finish(true)?;
    let full = output::message("chatcmpl-a", "m", 15, 13, &r, reason)?;
    assert_eq!(full["content"][2]["input"], json!({"n":1}));
    assert_eq!(full["stop_reason"], "tool_use");
    let end = output::end(&full)?;
    assert_eq!(end.len(), 9);
    assert_eq!(end[0], json!({"type":"content_block_stop","index":0}));
    assert_eq!(end[1]["content_block"]["id"], full["content"][1]["id"]);
    assert_eq!(end[2]["delta"]["partial_json"], "{}");
    assert_eq!(end[3], json!({"type":"content_block_stop","index":1}));
    assert_eq!(end[4]["content_block"]["id"], full["content"][2]["id"]);
    assert_eq!(end[5]["delta"]["partial_json"], r#"{"n":1}"#);
    assert_eq!(end[6], json!({"type":"content_block_stop","index":2}));
    assert_eq!(end[7]["usage"]["output_tokens"], 13);
    assert_eq!(end[8]["type"], "message_stop");
    assert!(!json!([live, end, full]).to_string().contains("private"));
    Ok(())
}

#[test]
fn output_empty_stop_in_reasoning() -> Result<()> {
    let mut r = Reply::new(true, false, vec!["END".into()]);
    r.push(THINK, b"", true);
    r.push(1000, b"hidden END", true);
    let reason = r.finish(false)?;
    let full = output::message("chatcmpl-a", "m", 7, 2, &r, reason)?;
    let start = output::start("chatcmpl-a", "m", 7);
    assert_eq!(start["message"]["id"], full["id"]);
    assert_eq!(
        start["message"]["usage"],
        json!({"input_tokens":7,"output_tokens":0})
    );
    assert_eq!(full["content"], json!([]));
    assert_eq!(full["stop_reason"], "stop_sequence");
    assert_eq!(full["stop_sequence"], "END");
    let end = output::end(&full)?;
    assert_eq!(end.len(), 2);
    assert_eq!(end[0]["delta"]["stop_sequence"], "END");
    assert_eq!(end[0]["usage"]["output_tokens"], 2);
    assert!(!json!([start, end, full]).to_string().contains("hidden"));
    Ok(())
}

#[test]
fn output_stop_after_call_suppresses_the_call() -> Result<()> {
    let mut r = Reply::new(true, true, vec!["END".into()]);
    for (id, piece) in [
        (TOOL_CALL, ""),
        (1000, "read"),
        (ARGS, ""),
        (1000, "{}"),
        (THINK, ""),
        (1000, "hidden END"),
    ] {
        r.push(id, piece.as_bytes(), true);
    }
    let reason = r.finish(false)?;
    assert_eq!(reason, "tool_calls"); // Existing Chat Completions behavior.
    let msg = output::message("chatcmpl-a", "m", 7, 6, &r, reason)?;
    assert_eq!(msg["stop_reason"], "stop_sequence");
    assert_eq!(msg["stop_sequence"], "END");
    assert_eq!(msg["content"], json!([]));
    let end = output::end(&msg)?;
    assert_eq!(end.len(), 2);
    assert_eq!(end[0]["delta"]["stop_reason"], "stop_sequence");
    assert_eq!(end[0]["delta"]["stop_sequence"], "END");
    assert_eq!(end[1]["type"], "message_stop");
    Ok(())
}

#[test]
fn output_streams_unicode_text_once_across_token_boundaries() -> Result<()> {
    let mut r = Reply::new(true, false, vec![]);
    let mut sent = 0;
    r.push(1000, b"\xc3", true);
    assert!(output::text(&r.content, &mut sent).is_empty());
    r.push(1000, b"\xa9", true);
    assert_eq!(
        output::text(&r.content, &mut sent),
        [
            json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"é"}}),
        ]
    );
    r.push(1000, "界".as_bytes(), true);
    assert_eq!(
        output::text(&r.content, &mut sent),
        [json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"界"}})]
    );
    assert_eq!(sent, "é界".len());
    r.push(EOS, b"", true);
    let reason = r.finish(true)?;
    assert!(output::text(&r.content, &mut sent).is_empty());
    let msg = output::message("chatcmpl-a", "m", 7, 4, &r, reason)?;
    assert_eq!(msg["content"], json!([{"type":"text","text":"é界"}]));
    let end = output::end(&msg)?;
    assert_eq!(end.len(), 3);
    assert_eq!(end[0], json!({"type":"content_block_stop","index":0}));
    assert_eq!(end[1]["delta"]["stop_reason"], "end_turn");
    assert_eq!(end[2]["type"], "message_stop");
    Ok(())
}

#[test]
fn output_tool_only_starts_at_zero_with_one_complete_json_delta() -> Result<()> {
    let mut r = Reply::new(true, true, vec![]);
    r.push(TOOL_CALL, b"", true);
    r.push(1000, b"read", true);
    r.push(ARGS, b"", true);
    r.push(1000, br#"{"n":"#, true);
    r.push(1000, b"1}", true);
    r.push(EOS, b"", true);
    let reason = r.finish(true)?;
    let msg = output::message("chatcmpl-a", "m", 7, 6, &r, reason)?;
    let id = format!("toolu_{}", required(&r.message()["tool_calls"][0], "id")?);
    assert_eq!(
        msg["content"],
        json!([{"type":"tool_use","id":id,"name":"read","input":{"n":1}}])
    );
    assert_eq!(
        output::end(&msg)?,
        [
            json!({"type":"content_block_start","index":0,
                "content_block":{"type":"tool_use","id":id,"name":"read","input":{}}}),
            json!({"type":"content_block_delta","index":0,
                "delta":{"type":"input_json_delta","partial_json":r#"{"n":1}"#}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},
                "usage":{"output_tokens":6}}),
            json!({"type":"message_stop"}),
        ]
    );
    Ok(())
}

#[test]
fn output_rejects_invalid_tool_inputs_only_on_completed_turns() -> Result<()> {
    for input in [
        "{",
        "[]",
        r#"{"x":1000000000000000.3}"#,
        r#"{"id":18446744073709551617}"#,
        r#"{"id":-9223372036854775809}"#,
        r#"{"id":18446744073709552000}"#,
        r#"{"items":[{"x":1.00000000000000001}]}"#,
        r#"{"x":1e-400}"#,
    ] {
        let mut r = Reply::new(true, true, vec![]);
        r.push(TOOL_CALL, b"", true);
        r.push(1000, b"read", true);
        r.push(ARGS, b"", true);
        r.push(1000, input.as_bytes(), true);
        let reason = r.finish(false)?;
        let cut = output::message("chatcmpl-a", "m", 7, 4, &r, reason)?;
        assert_eq!(cut["stop_reason"], "max_tokens");
        assert_eq!(cut["content"], json!([]));
        let reason = r.finish(true)?;
        let result = output::message("chatcmpl-a", "m", 7, 4, &r, reason);
        assert!(result.is_err(), "{input}: {result:?}");
    }
    Ok(())
}

#[test]
fn output_plain_eos_has_no_content_block() -> Result<()> {
    let mut r = Reply::new(true, false, vec![]);
    r.push(EOS, b"", true);
    let reason = r.finish(true)?;
    let msg = output::message("chatcmpl-a", "m", 7, 1, &r, reason)?;
    assert_eq!(
        output::start("chatcmpl-a", "m", 7),
        json!({"type":"message_start","message":{"type":"message","role":"assistant",
            "id":"msg_a","model":"m","content":[],"stop_reason":null,"stop_sequence":null,
            "usage":{"input_tokens":7,"output_tokens":0}}})
    );
    assert_eq!(
        msg,
        json!({"type":"message","role":"assistant","id":"msg_a","model":"m","content":[],
            "stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":7,"output_tokens":1}})
    );
    assert_eq!(
        output::end(&msg)?,
        [
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},
                "usage":{"output_tokens":1}}),
            json!({"type":"message_stop"}),
        ]
    );
    Ok(())
}
