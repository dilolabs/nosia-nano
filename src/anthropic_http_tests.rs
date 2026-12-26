use super::*;
use crate::chat::{ARGS, END_THINK, THINK, TOOL_CALL};
use std::net::Ipv4Addr;

const CREATE: &str = "POST /v1/messages";
const COUNT: &str = "POST /v1/messages/count_tokens";
const CURRENT: &str = "anthropic-version: 2026-10-21\r\n";
const JSON: &str = "Content-Type: application/json\r\n";

fn tokenizer() -> Result<Tekken> {
    let path = std::env::var_os("TEKKEN_JSON").context("set TEKKEN_JSON")?;
    Tekken::load(std::path::Path::new(&path))
}

fn request(route: &str, body: &Value) -> Result<Incoming> {
    raw_request(route, &body.to_string())
}

fn raw_request(route: &str, body: &str) -> Result<Incoming> {
    let access = Access::new(Ipv4Addr::LOCALHOST, None)?;
    let raw = format!(
        "{route} HTTP/1.1\r\n{CURRENT}{JSON}Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    read_request(raw.as_bytes(), &mut vec![], &access)?.context("header rejection")
}

fn exchange(tok: &Tekken, route: &str, body: &Value, ids: Option<&[u32]>) -> Result<(u16, String)> {
    exchange_chunk(
        tok,
        MODEL,
        request(route, body)?,
        ids.map(|ids| (ids, true)),
    )
}

fn exchange_chunk(
    tok: &Tekken,
    served: &str,
    req: Incoming,
    chunk: Option<(&[u32], bool)>,
) -> Result<(u16, String)> {
    let (mut queue, rx) = scheduler::queue_for(1);
    queue.model = served.into();
    thread::scope(move |s| -> Result<_> {
        // The worker owns the only sender. Disconnection proves no work was submitted.
        let worker = s.spawn(move || -> Result<_> {
            let mut out = vec![];
            handle(tok, &queue, Ok(req), &mut out, || Ok(()))?;
            Ok(String::from_utf8(out)?)
        });
        let timeout = Duration::from_secs(30);
        match (rx.recv_timeout(timeout), chunk) {
            (Ok(jobs), Some((ids, finished))) => {
                assert_eq!(jobs.len(), 1);
                jobs[0].fixture_chunk(ids, jobs[0].prompt_length(), finished)?;
                // Keep the sender open: a stop must finish even without a terminal chunk.
                assert!(matches!(
                    rx.recv_timeout(timeout),
                    Err(RecvTimeoutError::Disconnected)
                ));
                #[cfg(feature = "sdk-tests")]
                if !finished {
                    // A matched stop sets STOP_STRING before dropping the output.
                    assert!(!jobs[0].fixture_cancelled());
                }
            }
            (Err(RecvTimeoutError::Disconnected), None) => {}
            (Ok(_), None) => bail!("unexpected queued job"),
            (Err(e), _) => bail!("missing job: {e}"),
        }
        let wire = worker.join().unwrap()?;
        Ok((
            wire[9..12].parse()?,
            wire.split_once("\r\n\r\n").unwrap().1.to_owned(),
        ))
    })
}

fn prompt() -> Value {
    json!({"model":MODEL,"system":"brief","messages":[{"role":"user","content":"read"}]})
}

fn create() -> Value {
    let mut v = prompt();
    v["max_tokens"] = json!(64);
    v
}

fn with_tools() -> Value {
    let mut v = create();
    v["tools"] = json!([{"name":"read","input_schema":{"type":"object"}}]);
    v
}

fn call(tok: &Tekken, ids: &mut Vec<u32>, name: &str, args: &str) -> Result<()> {
    ids.push(TOOL_CALL);
    tok.encode(name, ids)?;
    ids.push(ARGS);
    tok.encode(args, ids)
}

fn events(body: &str) -> Result<Vec<Value>> {
    body.trim_end()
        .split("\n\n")
        .map(|frame| {
            let (kind, data) = frame.split_once('\n').context("missing SSE data")?;
            let value: Value = serde_json::from_str(data.strip_prefix("data: ").context("data")?)?;
            assert_eq!(kind.strip_prefix("event: "), value["type"].as_str());
            Ok(value)
        })
        .collect()
}

fn text(frames: &[Value]) -> String {
    frames
        .iter()
        .filter_map(|f| f["delta"]["text"].as_str())
        .collect()
}

pub(super) fn check_error(reply: &str, status: u16, kind: &str) -> Result<Value> {
    assert!(reply.starts_with(&format!("HTTP/1.1 {status} ")), "{reply}");
    assert!(!reply.contains("100 Continue"));
    let data: Value = serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1)?;
    assert_eq!(data["type"], "error");
    assert_eq!(data["error"]["type"], kind);
    assert!(data["error"]["message"].is_string());
    Ok(data)
}

#[test]
fn anthropic_headers_gate_body_and_continue() -> Result<()> {
    let key = "abcdefgh".repeat(8);
    let access = Access::new(Ipv4Addr::LOCALHOST, Some(key.clone()))?;
    for route in [CREATE, COUNT] {
        for (headers, version) in [
            (format!("X-Api-Key: {key}\r\n{CURRENT}"), Version::Current),
            (
                format!("X-Api-Key:\t {key} \t\r\nanthropic-version:\t2026-10-21 \t\r\n"),
                Version::Current,
            ),
            (
                format!("Authorization: Bearer {key}\r\nAnthropic-Version: 2023-06-01\r\n"),
                Version::Legacy,
            ),
        ] {
            let req = format!(
                "{route} HTTP/1.1\r\n{headers}{JSON}Expect: 100-continue\r\nContent-Length: 2\r\n\r\n{{}}"
            );
            let mut out = vec![];
            let request = read_request(BufReader::new(req.as_bytes()), &mut out, &access)?;
            let (path, body, _, parsed) = request.unwrap();
            assert_eq!(path, route);
            assert_eq!(body, b"{}");
            assert_eq!(parsed, Some(version));
            assert_eq!(out, b"HTTP/1.1 100 Continue\r\n\r\n");
        }
    }
    Ok(())
}

#[test]
fn anthropic_request_line_errors_precede_continue_and_body() -> Result<()> {
    let access = Access::new(Ipv4Addr::LOCALHOST, None)?;
    for route in [CREATE, COUNT] {
        for suffix in [
            b"".as_slice(),
            b" HTTP/2.0",
            b" HTTP/1.x",
            b" HTTP/1.\xff",
            b" HTTP/1.1 private",
        ] {
            let mut req = route.as_bytes().to_vec();
            req.extend_from_slice(suffix);
            // Deliberately omit the promised body.
            write!(
                req,
                "\r\n{CURRENT}{JSON}Expect: 100-continue\r\nContent-Length: 2\r\n\r\n"
            )?;
            let mut out = vec![];
            assert!(read_request(req.as_slice(), &mut out, &access)?.is_none());
            let data = check_error(&String::from_utf8(out)?, 400, "invalid_request_error")?;
            assert_eq!(data["error"]["message"], "expected HTTP/1.x");
        }
    }
    Ok(())
}

#[test]
fn anthropic_headers_reject_bad_requests_before_continue() -> Result<()> {
    let key = "abcdefgh".repeat(8);
    let bad = "wrong-key".repeat(8);
    let access = Access::new(Ipv4Addr::LOCALHOST, Some(key.clone()))?;
    let x = format!("x-API-KEY: {key}\r\n");
    let bearer = format!("Authorization: Bearer {key}\r\n");
    for route in [CREATE, COUNT] {
        // No body is sent: attempting to read it would fail with UnexpectedEof.
        let reject = |headers: String, length: &str, status, kind: &str| -> Result<Value> {
            let req = format!(
                "{route} HTTP/1.1\r\nExpect: 100-continue\r\n{headers}Content-Length: {length}\r\n\r\n"
            );
            let mut out = vec![];
            let result = read_request(req.as_bytes(), &mut out, &access);
            assert!(!out.starts_with(b"HTTP/1.1 100 "));
            assert!(result?.is_none());
            let reply = String::from_utf8(out)?;
            assert!(!reply.contains(&key) && !reply.contains(&bad));
            check_error(&reply, status, kind)
        };
        reject(
            String::new(),
            &(MAX_BODY + 1).to_string(),
            401,
            "authentication_error",
        )?;
        for auth in [
            String::new(),
            format!("X-API-Key: {bad}\r\n"),
            format!("Authorization: Bearer {bad}\r\n"),
            format!("X-API-Key: {key}\u{a0}\r\n"),
            format!("Authorization: Bearer \u{2003}{key}\r\n"),
        ] {
            reject(
                format!("{auth}{CURRENT}{JSON}"),
                "2",
                401,
                "authentication_error",
            )?;
        }
        for headers in [
            format!("{x}{x}{CURRENT}{JSON}"),
            format!("{bearer}{bearer}{CURRENT}{JSON}"),
            format!("{x}{bearer}{CURRENT}{JSON}"),
            format!("{bearer}{x}{CURRENT}{JSON}"),
            format!("{x}{JSON}"),
            format!("{x}{CURRENT}{CURRENT}{JSON}"),
            format!("{x}anthropic-version: unknown\r\n{JSON}"),
            format!("{x}anthropic-version: \u{a0}2026-10-21\r\n{JSON}"),
            format!("{x}{CURRENT}{JSON}Anthropic-Beta: experimental\r\n"),
            format!("{x}{CURRENT}"),
            format!("{x}{CURRENT}{JSON}{JSON}"),
            format!("{x}{CURRENT}content-type: text/plain\r\n"),
            format!("{x}{CURRENT}content-type: application/json\u{a0}; charset=utf-8\r\n"),
            format!("{x}{CURRENT}{JSON}Transfer-Encoding: chunked\r\n"),
            format!("{x}{CURRENT}{JSON}Content-Length: 2\r\n"),
            format!("{x}{CURRENT}{JSON}Malformed {bad}\r\n"),
            format!("{x}{CURRENT}{JSON}Authorization : Bearer {bad}\r\n"),
            format!("{x}{CURRENT}{JSON}Expect: unsupported\r\n"),
            format!(
                "{x}{CURRENT}{JSON}Long: {}\r\n",
                "a".repeat(MAX_HEADERS as usize)
            ),
        ] {
            reject(headers, "2", 400, "invalid_request_error")?;
        }
        let valid = format!("{x}{CURRENT}{JSON}");
        for length in [bad.as_str(), "+2", "", "18446744073709551616", "2\u{a0}"] {
            let data = reject(valid.clone(), length, 400, "invalid_request_error")?;
            assert_eq!(data["error"]["message"], "invalid Content-Length");
        }
        reject(valid, &(MAX_BODY + 1).to_string(), 413, "request_too_large")?;
    }
    Ok(())
}

#[test]
fn anthropic_headers_invalid_text_gets_a_fixed_error() -> Result<()> {
    let access = Access::new(Ipv4Addr::LOCALHOST, None)?;
    for bad in [b"private\xff", b"private\0", b"private\r"] {
        let mut req = format!("{CREATE} HTTP/1.1\r\n{CURRENT}{JSON}X-Api-Key: ").into_bytes();
        req.extend_from_slice(bad);
        req.extend_from_slice(b"\r\n\r\n");
        let mut out = vec![];
        assert!(read_request(req.as_slice(), &mut out, &access)?.is_none());
        let reply = String::from_utf8(out)?;
        assert!(!reply.contains("private"));
        check_error(&reply, 400, "invalid_request_error")?;
    }
    Ok(())
}

#[test]
fn anthropic_headers_allow_keyless_loopback_and_preserve_transport_errors() -> Result<()> {
    let access = Access::new(Ipv4Addr::LOCALHOST, None)?;
    let headers = format!(
        "{COUNT} HTTP/1.1\r\n{CURRENT}Content-Type: Application/JSON \t; charset=utf-8\r\n"
    );
    let mut out = vec![];
    let empty = format!("{headers}\r\n");
    assert!(read_request(empty.as_bytes(), &mut out, &access)?.is_some());
    let truncated = format!("{headers}Content-Length: 2\r\n\r\n");
    let err = read_request(truncated.as_bytes(), &mut out, &access).unwrap_err();
    assert_eq!(
        err.downcast_ref::<io::Error>().unwrap().kind(),
        io::ErrorKind::UnexpectedEof
    );
    assert!(out.is_empty());
    let dup = format!("{headers}x-api-key: one\r\nAuthorization: Bearer two\r\n\r\n");
    assert!(read_request(dup.as_bytes(), &mut out, &access)?.is_none());
    check_error(&String::from_utf8(out)?, 400, "invalid_request_error")?;
    Ok(())
}

#[test]
fn anthropic_headers_are_scoped_to_the_two_post_routes() -> Result<()> {
    let key = "abcdefgh".repeat(8);
    let access = Access::new(Ipv4Addr::LOCALHOST, Some(key.clone()))?;
    for route in [
        "POST /v1/chat/completions",
        "POST /v1/responses",
        "GET /v1/messages",
        "POST /v1/messages/other",
        "POST /v1/messages/",
        "POST /v1/messages/count_tokens?extra=1",
    ] {
        let req = format!("{route} HTTP/1.1\r\nx-api-key: {key}\r\n{JSON}{CURRENT}\r\n");
        let mut out = vec![];
        assert!(
            read_request(req.as_bytes(), &mut out, &access)?.is_none(),
            "{route}"
        );
        let reply = String::from_utf8(out)?;
        assert!(reply.starts_with("HTTP/1.1 401 "));
        let data: Value = serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1)?;
        assert!(data.get("type").is_none());

        let bad = format!("{route} HTTP/1.1 extra\r\n\r\n");
        let mut out = vec![];
        let err = read_request(bad.as_bytes(), &mut out, &access).unwrap_err();
        assert_eq!(err.to_string(), "expected HTTP/1.x");
        assert!(out.is_empty());
        let mut bad = route.as_bytes().to_vec();
        bad.extend_from_slice(b" HTTP/1.\xff\r\n\r\n");
        let err = read_request(bad.as_slice(), &mut out, &access).unwrap_err();
        assert_eq!(
            err.downcast_ref::<io::Error>().unwrap().kind(),
            io::ErrorKind::InvalidData
        );
        assert!(out.is_empty());
    }
    let req = format!(
        "POST /v1/chat/completions/?model=demo HTTP/1.1\r\nAuthorization: Bearer {key}\u{a0}\r\n\
         Content-Length: 0\u{a0}\r\n\
         X-API-Key: ignored\r\nanthropic-beta: ignored\r\n\r\n"
    );
    let (route, _, _, version) = read_request(req.as_bytes(), &mut vec![], &access)?.unwrap();
    assert_eq!(route, "POST /v1/chat/completions");
    assert_eq!(version, None);
    Ok(())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_headers_select_messages_errors_before_drain() -> Result<()> {
    let tok = tokenizer()?;
    let (queue, rx) = scheduler::queue_for(1);
    queue.metrics.drain.begin();
    for (route, body) in [(CREATE, create()), (COUNT, prompt())] {
        let mut out = vec![];
        handle(&tok, &queue, request(route, &body), &mut out, || Ok(()))?;
        let data = check_error(&String::from_utf8(out)?, 503, "api_error")?;
        assert_eq!(data["error"]["message"], "draining");
    }
    assert!(rx.try_recv().is_err());
    Ok(())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_service_invalid_json() -> Result<()> {
    let tok = tokenizer()?;
    let (queue, rx) = scheduler::queue_for(1);
    for route in [CREATE, COUNT] {
        let mut req = request(route, &prompt())?;
        req.1 = b"{".to_vec();
        let mut out = vec![];
        handle(&tok, &queue, Ok(req), &mut out, || Ok(()))?;
        check_error(&String::from_utf8(out)?, 400, "invalid_request_error")?;
    }
    assert!(rx.try_recv().is_err());
    Ok(())
}

#[cfg(feature = "paged-context")]
#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_service_only_generation_needs_a_session() -> Result<()> {
    let tok = tokenizer()?;
    let (queue, rx) = scheduler::queue_for(1);
    queue.metrics.invalidate_slot(0, true);
    let mut out = vec![];
    handle(&tok, &queue, request(CREATE, &create()), &mut out, || {
        Err(io::ErrorKind::TimedOut.into())
    })?;
    check_error(&String::from_utf8(out)?, 503, "api_error")?;
    let mut out = vec![];
    handle(&tok, &queue, request(COUNT, &prompt()), &mut out, || Ok(()))?;
    assert!(out.starts_with(b"HTTP/1.1 200 OK"));
    assert!(rx.try_recv().is_err());
    Ok(())
}

#[test]
fn anthropic_served_name() -> Result<()> {
    let tok = Tekken::fixture()?;
    let mut ids = vec![];
    tok.encode("OK", &mut ids)?;
    ids.push(EOS);
    for served in [MODEL, "nano"] {
        let send = |route: &str, body: &Value, chunk| {
            exchange_chunk(&tok, served, request(route, body)?, chunk)
        };
        for (route, mut v) in [(COUNT, prompt()), (CREATE, create())] {
            v["model"] = json!("unknown");
            let (status, body) = send(route, &v, None)?;
            assert_eq!(status, 404, "{route}: {body}");
            assert_eq!(
                serde_json::from_str::<Value>(&body)?,
                json!({"type":"error","error":{"type":"not_found_error","message":"unknown model"}})
            );
            v.as_object_mut().unwrap().remove("model");
            assert_eq!(send(route, &v, None)?.0, 400);
            for bad in [Value::Null, json!(42), json!(" ")] {
                v["model"] = bad;
                let (status, body) = send(route, &v, None)?;
                assert_eq!(status, 400, "{route}: {body}");
                let error: Value = serde_json::from_str(&body)?;
                assert_eq!(error["error"]["type"], "invalid_request_error");
            }
        }
        for name in [served, MODEL] {
            let mut v = prompt();
            v["model"] = json!(name);
            let (status, body) = send(COUNT, &v, None)?;
            assert_eq!(status, 200, "{served} {name}: {body}");
            let count: Value = serde_json::from_str(&body)?;
            assert!(count["input_tokens"].as_u64().unwrap() > 0);

            v["max_tokens"] = json!(64);
            for stream in [false, true] {
                v["stream"] = json!(stream);
                let (status, wire) = send(CREATE, &v, Some((ids.as_slice(), true)))?;
                assert_eq!(status, 200, "{served} {name}: {wire}");
                let msg = if stream {
                    let frames = events(&wire)?;
                    assert_eq!(frames[0]["type"], "message_start");
                    assert_eq!(frames.last().unwrap()["type"], "message_stop");
                    frames[0]["message"].clone()
                } else {
                    serde_json::from_str(&wire)?
                };
                assert_eq!(msg["model"], served, "{name} stream={stream}");
                assert_eq!(msg["usage"]["input_tokens"], count["input_tokens"]);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_count_without_enqueue() -> Result<()> {
    let tok = tokenizer()?;
    let mut v = prompt();
    let png = crate::images::fixture(48, 28);
    let image = json!({"type":"image","source":{"type":"base64","media_type":"image/png",
                      "data":png.split_once(',').unwrap().1}});
    v["messages"][0]["content"] = json!([image,{"type":"text","text":"read"}]);
    let (status, body) = exchange(&tok, COUNT, &v, None)?;
    assert_eq!(status, 200);
    let expected: Request = serde_json::from_value(json!({
        "chat_template_kwargs":{"enable_thinking":false},"messages":[
        {"role":"system","content":"brief"},
        {"role":"user","content":[{"type":"image_url","image_url":{"url":png}},
                                   {"type":"text","text":"read"}]}]}))?;
    let ids = expected.tokens(&tok, MODEL, true, &mut vec![])?;
    assert!(ids.ends_with(&[THINK, END_THINK]));
    assert_eq!(
        serde_json::from_str::<Value>(&body)?,
        json!({"input_tokens":ids.len()})
    );
    v["messages"][0]["content"] = Value::Array(vec![image; 5]);
    assert_eq!(exchange(&tok, COUNT, &v, None)?.0, 400);
    let mut wrong = prompt();
    wrong["model"] = json!("unknown");
    let (status, body) = exchange(&tok, COUNT, &wrong, None)?;
    assert_eq!(status, 404);
    assert_eq!(
        serde_json::from_str::<Value>(&body)?["error"]["type"],
        "not_found_error"
    );
    Ok(())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_count_over_context() -> Result<()> {
    let tok = tokenizer()?;
    let mut v = prompt();
    v["messages"][0]["content"] = json!("abc ".repeat(CONTEXT + 1));
    let (status, body) = exchange(&tok, COUNT, &v, None)?;
    assert_eq!(status, 200);
    assert!(
        serde_json::from_str::<Value>(&body)?["input_tokens"]
            .as_u64()
            .unwrap()
            > CONTEXT as u64
    );
    v["max_tokens"] = json!(1);
    assert_eq!(exchange(&tok, CREATE, &v, None)?.0, 400);
    Ok(())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_generation() -> Result<()> {
    let tok = tokenizer()?;
    let mut v = prompt();
    let (status, count) = exchange(&tok, COUNT, &v, None)?;
    assert_eq!(status, 200);
    let n = serde_json::from_str::<Value>(&count)?["input_tokens"].clone();
    v["max_tokens"] = json!(64);
    let mut words = vec![THINK];
    tok.encode("private", &mut words)?;
    words.push(END_THINK);
    tok.encode("résumé", &mut words)?;
    words.push(EOS);
    let (status, body) = exchange(&tok, CREATE, &v, Some(&words))?;
    assert_eq!(status, 200);
    let msg: Value = serde_json::from_str(&body)?;
    assert_eq!(
        msg["usage"],
        json!({"input_tokens":n,"output_tokens":words.len()})
    );
    assert_eq!(msg["content"], json!([{"type":"text","text":"résumé"}]));
    assert_eq!(msg["stop_reason"], "end_turn");
    assert!(!body.contains("private"));
    v["stream"] = json!(true);
    let (status, wire) = exchange(&tok, CREATE, &v, Some(&words))?;
    assert_eq!(status, 200);
    let frames = events(&wire)?;
    assert_eq!(frames[0]["type"], "message_start");
    assert_eq!(
        frames[0]["message"]["usage"],
        json!({"input_tokens":n,"output_tokens":0})
    );
    assert_eq!(text(&frames), "résumé");
    assert_eq!(frames.last().unwrap()["type"], "message_stop");
    assert_eq!(frames[frames.len() - 2]["delta"]["stop_reason"], "end_turn");
    assert_eq!(
        frames[frames.len() - 2]["usage"]["output_tokens"],
        words.len()
    );
    assert!(!wire.contains("private") && !wire.contains("[DONE]"));
    v["model"] = json!("unknown");
    let (status, error) = exchange(&tok, CREATE, &v, None)?;
    assert_eq!(status, 404);
    assert_eq!(
        serde_json::from_str::<Value>(&error)?["error"]["type"],
        "not_found_error"
    );
    Ok(())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_generation_matches_tool_replay_and_image_count() -> Result<()> {
    let tok = tokenizer()?;
    let png = crate::images::fixture(48, 28);
    let mut v = prompt();
    v["tools"] = json!([{"name":"read","input_schema":{"type":"object"}}]);
    v["messages"] = json!([
        {"role":"user","content":"read"},
        {"role":"assistant","content":[{"type":"tool_use","id":"a","name":"read","input":{"n":1}}]},
        {"role":"user","content":[
            {"type":"tool_result","tool_use_id":"a","content":"done"},
            {"type":"image","source":{"type":"base64","media_type":"image/png",
                "data":png.split_once(',').unwrap().1}}]}
    ]);
    let native: Request = serde_json::from_value(json!({
        "chat_template_kwargs":{"enable_thinking":false},
        "tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}],
        "messages":[
            {"role":"system","content":"brief"},
            {"role":"user","content":"read"},
            {"role":"assistant","content":[],"tool_calls":[
                {"type":"function","id":"a","function":{"name":"read","arguments":{"n":1}}}]},
            {"role":"tool","tool_call_id":"a","content":"done"},
            {"role":"user","content":[{"type":"image_url","image_url":{"url":png}}]}
        ]
    }))?;
    let n = native.tokens(&tok, MODEL, true, &mut vec![])?.len();
    let (status, count) = exchange(&tok, COUNT, &v, None)?;
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&count)?,
        json!({"input_tokens":n})
    );
    v["max_tokens"] = json!(1);
    let (status, body) = exchange(&tok, CREATE, &v, Some(&[EOS]))?;
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&body)?["usage"]["input_tokens"],
        n
    );
    Ok(())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_replay_rejects_lossy_tool_numbers_before_enqueue() -> Result<()> {
    let tok = tokenizer()?;
    for (route, mut v) in [(COUNT, prompt()), (CREATE, create())] {
        v["messages"] = json!([
            {"role":"user","content":"read"},
            {"role":"assistant","content":[
                {"type":"tool_use","id":"a","name":"read","input":{"items":[{"id":"NUMBER"}]}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"done"}]}
        ]);
        for number in [
            "18446744073709551617",
            "-9223372036854775809",
            "1.00000000000000001",
            "1000000000000000.2",
        ] {
            // Inject the literal directly so the test client cannot round it first.
            let body = v.to_string().replace("\"NUMBER\"", number);
            let (status, wire) = exchange_chunk(&tok, MODEL, raw_request(route, &body)?, None)?;
            assert_eq!(status, 400, "{route}: {number}: {wire}");
            let error: Value = serde_json::from_str(&wire)?;
            assert_eq!(error["error"]["type"], "invalid_request_error");
            assert!(wire.contains("precision"), "{wire}");
        }
    }
    Ok(())
}

fn check_stop(
    tok: &Tekken,
    mut v: Value,
    ids: &[u32],
    visible: &str,
    generated: usize,
) -> Result<()> {
    v["stop_sequences"] = json!(["never", "END"]);
    for stream in [false, true] {
        v["stream"] = json!(stream);
        let finished = ids.last() == Some(&EOS);
        let (status, wire) =
            exchange_chunk(tok, MODEL, request(CREATE, &v)?, Some((ids, finished)))?;
        assert_eq!(status, 200, "{wire}");
        assert!(!wire.contains("tool_use") && !wire.contains("hidden"));
        let stop = if stream {
            let frames = events(&wire)?;
            assert_eq!(text(&frames), visible);
            if visible.is_empty() {
                assert_eq!(frames.len(), 3);
            }
            assert_eq!(frames.last().unwrap()["type"], "message_stop");
            let delta = &frames[frames.len() - 2];
            assert_eq!(delta["type"], "message_delta");
            assert_eq!(delta["usage"]["output_tokens"], generated);
            delta["delta"].clone()
        } else {
            let body: Value = serde_json::from_str(&wire)?;
            if visible.is_empty() {
                assert_eq!(body["content"], json!([]));
            } else {
                assert_eq!(body["content"], json!([{"type":"text","text":visible}]));
            }
            assert_eq!(body["usage"]["output_tokens"], generated);
            body
        };
        assert_eq!(stop["stop_reason"], "stop_sequence");
        assert_eq!(stop["stop_sequence"], "END");
    }
    Ok(())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_generation_hidden_stop_overrides_completed_call() -> Result<()> {
    let tok = tokenizer()?;
    let mut stopped = vec![];
    call(&tok, &mut stopped, "read", "{}")?;
    stopped.push(THINK);
    tok.encode("hidden END", &mut stopped)?;
    check_stop(&tok, with_tools(), &stopped, "", stopped.len())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_generation_hidden_stop_overrides_invalid_calls() -> Result<()> {
    let tok = tokenizer()?;
    for (name, args) in [("read", ""), ("read", "{"), ("unknown", "{}")] {
        let mut ids = vec![];
        tok.encode("go", &mut ids)?;
        call(&tok, &mut ids, "read", "{}")?;
        call(&tok, &mut ids, name, args)?;
        ids.push(THINK);
        tok.encode("hidden END", &mut ids)?;
        let generated = ids.len();
        ids.push(EOS);
        check_stop(&tok, with_tools(), &ids, "go", generated)?;
    }
    Ok(())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_stop_sequences_span_tokens_and_hide_reasoning() -> Result<()> {
    let tok = tokenizer()?;
    for (mut ids, visible) in [(vec![], "go "), (vec![THINK], "")] {
        tok.encode("go E", &mut ids)?;
        let mut through_stop = ids.clone();
        tok.encode("ND", &mut through_stop)?;
        tok.encode("ND rest", &mut ids)?;
        assert!(ids.starts_with(&through_stop) && ids.len() > through_stop.len());
        check_stop(&tok, create(), &ids, visible, through_stop.len())?;
    }

    // At cutoff the unmatched prefix must be emitted once by the final flush.
    let mut ids = vec![];
    tok.encode("go E", &mut ids)?;
    let mut v = create();
    v["stop_sequences"] = json!(["END"]);
    v["max_tokens"] = json!(ids.len());
    v["stream"] = json!(true);
    let (_, wire) = exchange(&tok, CREATE, &v, Some(&ids))?;
    assert_eq!(text(&events(&wire)?), "go E");
    Ok(())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_limits_reject_before_enqueue() -> Result<()> {
    let tok = tokenizer()?;
    for stops in [
        json!(["a", "b", "c", "d", "e"]),
        json!([""]),
        json!(["a".repeat(257)]),
    ] {
        let mut v = create();
        v["stop_sequences"] = stops;
        assert_eq!(exchange(&tok, CREATE, &v, None)?.0, 400);
    }
    let mut v = create();
    v["max_tokens"] = json!(CONTEXT);
    assert_eq!(exchange(&tok, CREATE, &v, None)?.0, 400);

    let mut v = with_tools();
    v["tool_choice"] = json!({"type":"any"});
    let mut ids = vec![];
    call(&tok, &mut ids, "read", "{}")?;
    ids.push(EOS);
    let (status, wire) = exchange(&tok, CREATE, &v, Some(&ids))?;
    assert_eq!(status, 200);
    let msg: Value = serde_json::from_str(&wire)?;
    assert_eq!(msg["stop_reason"], "tool_use");
    assert_eq!(msg["content"][0]["input"], json!({}));
    v["stop_sequences"] = json!(["END"]);
    let (status, error) = exchange(&tok, CREATE, &v, None)?;
    assert_eq!(status, 400);
    assert!(error.contains("structured generation"));
    Ok(())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_quota_rejects_before_streaming() -> Result<()> {
    let tok = tokenizer()?;
    let (queue, rx) = scheduler::queue_for(1);
    let mut v = create();
    v["stream"] = json!(true);
    let mut req = request(CREATE, &v)?;
    req.2 = Client {
        id: Some("small".into()),
        max_requests: 1,
        max_tokens: 1,
        interactive: false,
    };
    let mut out = vec![];
    handle(&tok, &queue, Ok(req), &mut out, || {
        Err(io::ErrorKind::TimedOut.into())
    })?;
    assert!(rx.try_recv().is_err());
    let reply = String::from_utf8(out)?;
    assert!(!reply.contains("text/event-stream"));
    check_error(&reply, 429, "rate_limit_error")?;
    Ok(())
}

#[cfg(feature = "sdk-tests")]
#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_disconnect_cancels_the_job_without_a_terminal_event() -> Result<()> {
    let tok = tokenizer()?;
    for stream in [false, true] {
        let mut v = create();
        v["stream"] = json!(stream);
        let req = request(CREATE, &v)?;
        let (queue, rx) = scheduler::queue_for(1);
        let (tx, done) = sync_channel(1);
        let tok = &tok;
        thread::scope(move |s| -> Result<()> {
            s.spawn(move || {
                let mut out = vec![];
                let result = handle(tok, &queue, Ok(req), &mut out, || {
                    Err(io::ErrorKind::ConnectionAborted.into())
                });
                let _ = tx.send((result, out));
            });
            let jobs = rx.recv_timeout(Duration::from_secs(5))?;
            assert_eq!(jobs.len(), 1);
            // Hold the sender open: check_peer must be what ends receive().
            let (result, out) = done.recv_timeout(Duration::from_secs(5))?;
            let err = result.unwrap_err();
            assert_eq!(
                err.downcast_ref::<io::Error>().unwrap().kind(),
                io::ErrorKind::ConnectionAborted
            );
            assert!(jobs[0].fixture_cancelled());
            if stream {
                let reply = String::from_utf8(out)?;
                let frames = events(reply.split_once("\r\n\r\n").unwrap().1)?;
                assert_eq!(frames.len(), 1);
                assert_eq!(frames[0]["type"], "message_start");
            } else {
                assert!(out.is_empty());
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn check_rejected_calls(tok: &Tekken, mut v: Value, calls: &[u32], reason: &str) -> Result<()> {
    let mut bad = calls.to_vec();
    bad.push(EOS);
    for stream in [false, true] {
        v["stream"] = json!(stream);
        v["max_tokens"] = json!(calls.len());
        let (status, cut) = exchange(tok, CREATE, &v, Some(calls))?;
        assert_eq!(status, 200);
        assert!(!cut.contains("read") && !cut.contains("tool_use"));
        if stream {
            let frames = events(&cut)?;
            assert_eq!(frames.len(), 3, "{cut}");
            assert_eq!(frames[0]["message"]["content"], json!([]));
            assert_eq!(frames[1]["delta"]["stop_reason"], "max_tokens");
            assert_eq!(frames[1]["usage"]["output_tokens"], calls.len());
            assert_eq!(frames[2]["type"], "message_stop");
        } else {
            let msg: Value = serde_json::from_str(&cut)?;
            assert_eq!(msg["content"], json!([]));
            assert_eq!(msg["stop_reason"], "max_tokens");
            assert_eq!(msg["usage"]["output_tokens"], calls.len());
        }

        v["max_tokens"] = json!(bad.len());
        let (status, wire) = exchange(tok, CREATE, &v, Some(&bad))?;
        assert_eq!(status, if stream { 200 } else { 500 }, "{wire}");
        assert!(!wire.contains("read") && !wire.contains("tool_use"));
        let error = if stream {
            let frames = events(&wire)?;
            assert_eq!(frames.len(), 2);
            assert_eq!(frames[0]["type"], "message_start");
            assert_eq!(frames[0]["message"]["content"], json!([]));
            frames[1].clone()
        } else {
            serde_json::from_str(&wire)?
        };
        let message = if stream { "generation failed" } else { reason };
        assert_eq!(
            error,
            json!({"type":"error","error":{"type":"api_error","message":message}})
        );
    }
    Ok(())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_generation_keeps_undeclared_and_disabled_calls_private() -> Result<()> {
    let tok = tokenizer()?;
    let mut disabled = with_tools();
    disabled["tool_choice"] = json!({"type":"none"});
    let mut calls = vec![];
    call(&tok, &mut calls, "read", r#"{"n":123}"#)?;
    for v in [create(), disabled] {
        check_rejected_calls(&tok, v, &calls, "unknown generated tool")?;
    }
    Ok(())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_generation_suppresses_calls_on_cutoff_and_error() -> Result<()> {
    let tok = tokenizer()?;
    let mut calls = vec![];
    call(&tok, &mut calls, "read", "{}")?;
    call(&tok, &mut calls, "read", "{")?;
    check_rejected_calls(&tok, with_tools(), &calls, "invalid JSON tool arguments")
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_generation_rejects_lossy_tool_numbers_as_a_batch() -> Result<()> {
    let tok = tokenizer()?;
    let mut calls = vec![];
    call(&tok, &mut calls, "read", r#"{"id":18446744073709551617}"#)?;
    check_rejected_calls(&tok, with_tools(), &calls, "JSON number loses precision")?;

    let mut calls = vec![];
    call(&tok, &mut calls, "read", "{}")?;
    call(
        &tok,
        &mut calls,
        "read",
        r#"{"nested":[1.00000000000000001]}"#,
    )?;
    check_rejected_calls(&tok, with_tools(), &calls, "JSON number loses precision")
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_generation_preserves_exact_tool_numbers_and_quoted_digits() -> Result<()> {
    let tok = tokenizer()?;
    let input = r#"{"id":18446744073709551615,"nested":[-9223372036854775808,1.250e-2,"\"18446744073709551617\""]}"#;
    let expected = json!({"id":u64::MAX,"nested":[i64::MIN,0.0125,"\"18446744073709551617\""]});
    let mut ids = vec![];
    call(&tok, &mut ids, "read", input)?;
    ids.push(EOS);
    let mut v = with_tools();
    v["max_tokens"] = json!(ids.len());
    let (status, wire) = exchange(&tok, CREATE, &v, Some(&ids))?;
    assert_eq!(status, 200, "{wire}");
    assert_eq!(
        serde_json::from_str::<Value>(&wire)?["content"][0]["input"],
        expected
    );
    v["stream"] = json!(true);
    let (_, wire) = exchange(&tok, CREATE, &v, Some(&ids))?;
    let frames = events(&wire)?;
    assert_eq!(frames[2]["delta"]["partial_json"], expected.to_string());
    assert_eq!(frames.last().unwrap()["type"], "message_stop");
    Ok(())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_generation_streams_text_then_validated_calls() -> Result<()> {
    let tok = tokenizer()?;
    let mut v = with_tools();
    v["stream"] = json!(true);
    let mut ids = vec![];
    tok.encode("go", &mut ids)?;
    for n in [1, 2] {
        call(&tok, &mut ids, "read", &json!({"n":n}).to_string())?;
    }
    ids.push(EOS);
    let (status, wire) = exchange(&tok, CREATE, &v, Some(&ids))?;
    assert_eq!(status, 200);
    let frames = events(&wire)?;
    assert_eq!(frames.len(), 12);
    assert_eq!(frames[0]["type"], "message_start");
    for (i, [start, delta, stop]) in frames[1..10].as_chunks::<3>().0.iter().enumerate() {
        assert_eq!(start["type"], "content_block_start");
        assert_eq!(delta["type"], "content_block_delta");
        assert_eq!(stop["type"], "content_block_stop");
        for event in [start, delta, stop] {
            assert_eq!(event["index"], i);
        }
        if i == 0 {
            assert_eq!(start["content_block"]["type"], "text");
            assert_eq!(delta["delta"], json!({"type":"text_delta","text":"go"}));
        } else {
            assert_eq!(start["content_block"]["type"], "tool_use");
            assert_eq!(start["content_block"]["name"], "read");
            assert_eq!(delta["delta"]["type"], "input_json_delta");
            let input = delta["delta"]["partial_json"].as_str().unwrap();
            assert_eq!(serde_json::from_str::<Value>(input)?, json!({"n":i}));
        }
    }
    assert_eq!(frames[10]["delta"]["stop_reason"], "tool_use");
    assert_eq!(frames[10]["usage"]["output_tokens"], ids.len());
    assert_eq!(frames[11]["type"], "message_stop");

    // Visible text is immediate; even complete calls wait for validation of the whole turn.
    ids.pop();
    call(&tok, &mut ids, "unknown", "{}")?;
    ids.push(EOS);
    let (_, error) = exchange(&tok, CREATE, &v, Some(&ids))?;
    let frames = events(&error)?;
    assert_eq!(frames.len(), 4);
    assert_eq!(text(&frames), "go");
    assert_eq!(
        frames[3],
        anthropic::error("500 Internal Server Error", "generation failed")
    );
    assert!(!error.contains("tool_use"));
    Ok(())
}

#[test]
#[ignore = "set TEKKEN_JSON"]
fn anthropic_stream_flushes_text_before_decode_failure() -> Result<()> {
    let tok = &tokenizer()?;
    let mut v = with_tools();
    v["stream"] = json!(true);
    let req = request(CREATE, &v)?;
    let mut ids = vec![];
    tok.encode("go", &mut ids)?;
    call(tok, &mut ids, "read", "{}")?;
    let (queue, rx) = scheduler::queue_for(1);
    let (reader, writer) = std::os::unix::net::UnixStream::pair()?;
    let timeout = Duration::from_secs(5);
    reader.set_read_timeout(Some(timeout))?;
    thread::scope(move |s| -> Result<()> {
        let worker = s.spawn(move || {
            let mut out = io::BufWriter::new(writer);
            handle(tok, &queue, Ok(req), &mut out, || Ok(()))
        });
        let jobs = rx.recv_timeout(timeout)?;
        assert_eq!(jobs.len(), 1);
        jobs[0].fixture_chunk(&ids, 0, false)?;
        // The worker must flush the text before we supply a terminal result.
        let mut reader = BufReader::new(reader);
        let mut wire = String::new();
        while !wire.contains("text_delta") || !wire.ends_with("\n\n") {
            ensure!(reader.read_line(&mut wire)? > 0, "premature EOF");
        }
        let frames = events(wire.split_once("\r\n\r\n").unwrap().1)?;
        assert_eq!(text(&frames), "go");
        assert!(!wire.contains("tool_use"));
        jobs[0].fixture_error();
        drop(jobs);
        let mut tail = String::new();
        reader.read_to_string(&mut tail)?;
        worker.join().unwrap()?;
        assert_eq!(
            events(&tail)?,
            [anthropic::error(
                "500 Internal Server Error",
                "generation failed"
            )]
        );
        Ok(())
    })
}
