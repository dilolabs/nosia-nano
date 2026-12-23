//! Run the installed OpenAI client through the real HTTP connection handler.
//! Only the model output is supplied by fixtures; no weights or CUDA are used.
use super::*;
use std::{env, net::Ipv4Addr, path::Path, process::Command, sync::atomic::AtomicBool};

fn reply(tok: &Tekken, number: usize, jobs: &[scheduler::Job]) -> Result<()> {
    let limit = crate::server_sessions(None)?.min(4);
    if number == 12 + 4 * (limit - 1) {
        assert_eq!(jobs.len(), limit);
        let input = jobs[0].fixture_prompt();
        assert_eq!(input.len(), CONTEXT - 2);
        assert_eq!(input[0], 1);
        assert_eq!(input[CONTEXT - 3], 262143);
        assert!(input[1..CONTEXT - 3].iter().all(|&id| id == 1200));
        let mut ids = vec![];
        tok.encode("abc", &mut ids)?;
        ids.push(EOS);
        for job in jobs.iter().rev() {
            assert!(Arc::ptr_eq(input, job.fixture_prompt()));
            job.fixture(&ids, 0)?;
        }
        return Ok(());
    }
    if number >= 12 {
        // The SDK requests both endpoints, buffered and streamed, in that order.
        assert_eq!(jobs.len(), 2 + (number - 12) / 4);
        let mut abc = vec![];
        tok.encode("abc", &mut abc)?;
        assert_eq!(abc.len(), 1);
        for (i, job) in jobs.iter().enumerate().rev() {
            let seed = u64::MAX.wrapping_add((i as u64).wrapping_mul(0x9e3779b97f4a7c15));
            assert_eq!(job.seed(), seed);
            assert_eq!(job.prompt_length(), jobs[0].prompt_length());
            job.fixture_chunk(&abc.repeat(i + 1), 0, false)?;
        }
        for job in jobs.iter().rev() {
            job.fixture(&[EOS], 0)?;
        }
        return Ok(());
    }
    let [job] = jobs else {
        bail!("expected a single choice")
    };
    let mut ids = vec![];
    let arguments = r#"{"path":"example.txt"}"#;
    let text = match number {
        0 => "1, 2, 3",
        1 => "OK",
        2 | 4 | 6 => {
            ids.push(crate::chat::TOOL_CALL);
            tok.encode(if number == 4 { "read_file" } else { "read" }, &mut ids)?;
            ids.push(crate::chat::ARGS);
            arguments
        }
        3 | 5 | 7 => "NANO-87B39",
        8 => arguments,
        9 => "3",
        10 => r#"["x","x"]"#,
        11 => "true",
        _ => unreachable!(),
    };
    tok.encode(text, &mut ids)?;
    if number == 0 {
        // Leave the job open so only the peer's disconnect can cancel it.
        return job.fixture_chunk(&ids, 0, false);
    }
    for token in ids {
        job.fixture_chunk(&[token], 0, false)?;
    }
    job.fixture(&[EOS], 0)
}

#[test]
#[ignore = "requires TEKKEN_JSON and an OpenAI 2.x Python environment"]
fn python_client_loopback() -> Result<()> {
    let tok = Tekken::load(Path::new(
        &env::var_os("TEKKEN_JSON").context("set TEKKEN_JSON")?,
    ))?;
    let sessions = crate::server_sessions(None)?;
    let limit = sessions.min(4);
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let addr = listener.local_addr()?;
    let mut random = [0u8; 32];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut random)?;
    let key = random.map(|b| format!("{b:02x}")).concat();
    let access = Access::new(Ipv4Addr::LOCALHOST, Some(key.clone()))?;
    let done = AtomicBool::new(false);
    thread::scope(|scope| -> Result<()> {
        let server = scope.spawn(|| -> Result<()> {
            let mut count = 0;
            let mut accepted = 0;
            for socket in listener.incoming() {
                let socket = socket?;
                if done.load(Ordering::Acquire) {
                    break;
                }
                ensure!(socket.peer_addr()?.ip().is_loopback(), "nonlocal client");
                count += 1;
                let (queue, rx) = scheduler::queue_for(sessions);
                thread::scope(|s| -> Result<()> {
                    let tok = &tok;
                    let access = &access;
                    let worker = s.spawn(move || connection(tok, &queue, &socket, access));
                    match rx.recv_timeout(Duration::from_secs(12)) {
                        Ok(jobs) => {
                            let interrupted = accepted == 0;
                            reply(tok, accepted, &jobs)?;
                            accepted += 1;
                            let result = worker.join().unwrap();
                            if interrupted {
                                assert!(result.unwrap_err().is::<io::Error>());
                                assert!(jobs[0].fixture_cancelled());
                            } else {
                                result?;
                            }
                        }
                        Err(RecvTimeoutError::Disconnected) => worker.join().unwrap()?,
                        Err(error) => return Err(error.into()),
                    }
                    Ok(())
                })?;
            }
            assert_eq!(count, 25 + 4 * (limit - 1));
            assert_eq!(accepted, 13 + 4 * (limit - 1));
            Ok(())
        });
        let outcome = Command::new("timeout")
            .args(["120", "python3", "-B", "tests/sdk_loopback.py"])
            .arg(addr.port().to_string())
            .arg(CONTEXT.to_string())
            .arg(limit.to_string())
            .env_clear()
            .env("PATH", env::var_os("PATH").context("missing PATH")?)
            .env("PYTHONNOUSERSITE", "1")
            .env("NANO_SOCKET_FIXTURE", &key)
            .status();
        done.store(true, Ordering::Release);
        drop(TcpStream::connect_timeout(&addr, Duration::from_secs(1))?);
        server.join().unwrap()?;
        ensure!(outcome?.success(), "Python SDK checks failed");
        Ok(())
    })
}

fn agent_reply(tok: &Tekken, turn: usize, job: &scheduler::Job) -> Result<()> {
    // Both APIs run lookup, invoice, recovery, redact and settlement. The recovery
    // request ends mid-argument and retries the same first eight tokens.
    let (tool, text) = match if turn < 26 { turn % 13 } else { turn } {
        0 | 2 | 5 | 6 | 8 | 10 => ("lookup", r#"{"order_id":"O-2923456789"}"#),
        1 => ("", r#"{"tracking":"TR-123456789abc"}"#),
        3 => ("quote", r#"{"sku":"S-12345678","quantity":3}"#),
        4 => ("", r#"{"receipt":"Q-987654321def","total_cents":69}"#),
        7 => ("", r#"{"sku":"S-12345678","quantity":3}"#),
        9 => (
            "",
            r#"{"document":"Ref: [MASK]\r\n  SKU\tS-12345678  \nCopy: [MASK]\n"}"#,
        ),
        11 => ("status", r#"{"tracking":"TR-123456789abc"}"#),
        12 => ("", r#"{"settled_cents":3000}"#),
        26 => ("", r#"{"city":"Paris","count":3}"#),
        27 => ("record", r#"{"city":"Paris","count":3}"#),
        28 => ("", "def find(items, x):\n    return items.index(x)"),
        29..=32 => ("", "The Moon's gravity raises tides."),
        _ => bail!("unexpected fixture request"),
    };
    let mut ids = vec![];
    if !tool.is_empty() {
        ids.push(crate::chat::TOOL_CALL);
        tok.encode(tool, &mut ids)?;
        ids.push(crate::chat::ARGS);
    }
    tok.encode(text, &mut ids)?;
    if matches!(turn, 5 | 18) {
        ids.truncate(8);
    } else {
        ids.push(EOS);
    }
    let cached = match turn {
        31 => job.prompt_length(),
        32 => 18432,
        _ => 0,
    };
    for (i, &id) in ids.iter().enumerate() {
        job.fixture_chunk(&[id], cached, i + 1 == ids.len())?;
    }
    Ok(())
}

#[test]
#[ignore = "requires TEKKEN_JSON and Python 3; synthetic agent responses"]
fn agent_protocol_loopback() -> Result<()> {
    scripted_loopback("tests/agent_loopback.py", (33, 1), agent_reply)
}

#[test]
#[ignore = "requires TEKKEN_JSON and the Anthropic Python SDK"]
fn anthropic_loopback() -> Result<()> {
    scripted_loopback("tests/anthropic_loopback.py", (8, 7), anthropic_reply)
}

fn anthropic_reply(tok: &Tekken, turn: usize, job: &scheduler::Job) -> Result<()> {
    use crate::chat::{ARGS, END_THINK, THINK, TOOL_CALL};
    let mut ids = vec![];
    match turn {
        0..=2 => {
            ids.push(THINK);
            tok.encode("private", &mut ids)?;
            ids.push(END_THINK);
            tok.encode("OK", &mut ids)?;
        }
        3 | 4 => {
            ids.push(TOOL_CALL);
            tok.encode("read", &mut ids)?;
            ids.push(ARGS);
            tok.encode(r#"{"n":1}"#, &mut ids)?;
        }
        5 => tok.encode("YES", &mut ids)?,
        6 => return job.fixture(&[TOOL_CALL], 0),
        7 => {
            job.fixture_error();
            return Ok(());
        }
        _ => bail!("unexpected Anthropic request"),
    }
    ids.push(EOS);
    for (i, &id) in ids.iter().enumerate() {
        let cached = if turn == 1 { job.prompt_length() } else { 0 };
        job.fixture_chunk(&[id], cached, i + 1 == ids.len())?;
    }
    Ok(())
}

fn scripted_loopback(
    script: &str,
    expected: (usize, usize),
    respond: fn(&Tekken, usize, &scheduler::Job) -> Result<()>,
) -> Result<()> {
    let tok = Tekken::load(Path::new(
        &env::var_os("TEKKEN_JSON").context("set TEKKEN_JSON")?,
    ))?;
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let addr = listener.local_addr()?;
    let mut random = [0u8; 32];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut random)?;
    let key = random.map(|b| format!("{b:02x}")).concat();
    let access = Access::new(Ipv4Addr::LOCALHOST, Some(key.clone()))?;
    let done = AtomicBool::new(false);
    thread::scope(|scope| -> Result<()> {
        let server = scope.spawn(|| -> Result<()> {
            let mut turns = 0;
            let mut probes = 0;
            for socket in listener.incoming() {
                let socket = socket?;
                if done.load(Ordering::Acquire) {
                    break;
                }
                ensure!(socket.peer_addr()?.ip().is_loopback(), "nonlocal client");
                let (queue, rx) = scheduler::queue_for(crate::server_sessions(None)?);
                thread::scope(|s| -> Result<()> {
                    let tok = &tok;
                    let access = &access;
                    let worker = s.spawn(move || connection(tok, &queue, &socket, access));
                    match rx.recv_timeout(Duration::from_secs(12)) {
                        Ok(jobs) => {
                            let [job] = jobs.as_slice() else {
                                bail!("unexpected choices");
                            };
                            // Decoding::new canonicalizes greedy draws to seed zero.
                            assert_eq!(job.seed(), 0);
                            respond(tok, turns, job)?;
                            turns += 1;
                        }
                        Err(RecvTimeoutError::Disconnected) => {
                            if script == "tests/agent_loopback.py" {
                                assert_eq!(turns, 26);
                            }
                            probes += 1;
                        }
                        Err(error) => return Err(error.into()),
                    }
                    worker.join().unwrap()
                })?;
            }
            assert_eq!((turns, probes), expected);
            Ok(())
        });
        let outcome = Command::new("timeout")
            .args(["120", "python3", "-B", script])
            .arg(addr.port().to_string())
            .env_clear()
            .env("PATH", env::var_os("PATH").context("missing PATH")?)
            .env("PYTHONNOUSERSITE", "1")
            .env("NANO_SOCKET_FIXTURE", &key)
            .env(
                "NANO_PNG_FIXTURE",
                crate::images::fixture(28, 28).split_once(',').unwrap().1,
            )
            .status();
        done.store(true, Ordering::Release);
        drop(TcpStream::connect_timeout(&addr, Duration::from_secs(1))?);
        server.join().unwrap()?;
        ensure!(outcome?.success(), "{script} checks failed");
        Ok(())
    })
}
