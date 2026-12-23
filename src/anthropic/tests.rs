use super::*;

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
