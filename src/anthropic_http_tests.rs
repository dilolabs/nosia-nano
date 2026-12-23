use super::*;
use std::net::Ipv4Addr;

const CREATE: &str = "POST /v1/messages";
const COUNT: &str = "POST /v1/messages/count_tokens";
const CURRENT: &str = "anthropic-version: 2026-10-21\r\n";
const JSON: &str = "Content-Type: application/json\r\n";

fn check_error(reply: &str, status: u16, kind: &str) -> Result<Value> {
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
            assert!(read_request(req.as_bytes(), &mut out, &access)?.is_none());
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
            format!("{x}{CURRENT}{JSON}Anthropic-Beta: experimental\r\n"),
            format!("{x}{CURRENT}"),
            format!("{x}{CURRENT}{JSON}{JSON}"),
            format!("{x}{CURRENT}content-type: text/plain\r\n"),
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
        for length in [bad.as_str(), "+2", "", "18446744073709551616"] {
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
    let headers =
        format!("{COUNT} HTTP/1.1\r\n{CURRENT}Content-Type: Application/JSON; charset=utf-8\r\n");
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
    }
    let req = format!(
        "POST /v1/chat/completions/?model=demo HTTP/1.1\r\nAuthorization: Bearer {key}\r\n\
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
    let path = std::env::var_os("TEKKEN_JSON").context("set TEKKEN_JSON")?;
    let tok = Tekken::load(std::path::Path::new(&path))?;
    let (queue, rx) = scheduler::queue_for(1);
    queue.metrics.drain.begin();
    let access = Access::new(Ipv4Addr::LOCALHOST, None)?;
    for route in [CREATE, COUNT] {
        let req = format!("{route} HTTP/1.1\r\n{JSON}{CURRENT}\r\n");
        let mut out = vec![];
        let request = read_request(req.as_bytes(), &mut out, &access)?.unwrap();
        handle(&tok, &queue, Ok(request), &mut out, || Ok(()))?;
        let data = check_error(&String::from_utf8(out)?, 503, "api_error")?;
        assert_eq!(data["error"]["message"], "draining");
    }
    assert!(rx.try_recv().is_err());
    Ok(())
}
