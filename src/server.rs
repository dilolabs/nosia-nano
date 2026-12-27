// One request per connection. HTTP workers tokenize, format and write replies;
// the engine stays on the calling thread.
use crate::{
    CONTEXT,
    access::{Access, Client, Denial},
    anthropic::{self, Version, output as messages},
    chat::{Chat, EOS, Reply, StreamPosition},
    engine::{Decoding, Engine, SLOTS},
    generation::{Controls, Selection},
    grammar::Grammar,
    responses::Responses,
    scheduler::{self, Queue},
    tokenizer::Tekken,
};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc::{RecvTimeoutError, sync_channel},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub const MODEL: &str = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
// The output limit of a chat request that sends none. A configured value
// shrinks to what the request can still use instead of rejecting it.
fn default_limit(configured: usize, prompt: usize, n: usize, buffered: Option<usize>) -> usize {
    if configured == 0 {
        return 8192;
    }
    let records = buffered.map_or(CONTEXT, |top| 262144 / (top + 1));
    configured
        .min(CONTEXT.saturating_sub(prompt))
        .min(CONTEXT.min(records) / n)
        .max(1)
}

const MAX_BODY: usize = 16 * 1024 * 1024;
const MAX_HEADERS: u64 = 32 * 1024;
const HTTP_WORKERS: usize = SLOTS * 4;
const PEER_CHECK: Duration = Duration::from_millis(100);

pub fn serve(
    tok: &Tekken,
    engine: &mut Engine,
    port: u16,
    sessions: usize,
    model: Arc<str>,
    access: &Access,
) -> Result<()> {
    let grace = crate::drain::install()?;
    let listener = TcpListener::bind((access.bind, port))?;
    eprintln!("Serving {model} on http://{}", listener.local_addr()?);
    let (mut queue, jobs) = scheduler::queue_for(sessions);
    queue.model = model;
    let (connections, sockets) = sync_channel(SLOTS);
    let sockets = Mutex::new(sockets);
    thread::scope(|scope| {
        let drain = queue.metrics.drain.clone();
        let acceptor = scope.spawn(move || drain.listen(listener, connections, grace));
        for _ in 0..HTTP_WORKERS {
            let sockets = &sockets;
            let queue = queue.clone();
            scope.spawn(move || {
                loop {
                    // Release the receiver lock before reading any client data.
                    let next = sockets.lock().unwrap().recv();
                    let Ok(socket) = next else { break };
                    let _ = connection(tok, &queue, &socket, access);
                }
            });
        }
        drop(queue);
        scheduler::run(engine, jobs, sessions);
        acceptor.join().expect("HTTP accept thread panicked")
    })
}

// One deadline for the whole HTTP request, including slow partial headers.
struct RequestReader<'a> {
    socket: &'a TcpStream,
    deadline: Instant,
}

impl Read for RequestReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.socket.set_read_timeout(Some(remaining))?;
        self.socket.read(buf)
    }
}

fn connection(tok: &Tekken, queue: &Queue, socket: &TcpStream, access: &Access) -> Result<()> {
    let timeout = Duration::from_secs(30);
    let input = BufReader::new(RequestReader {
        socket,
        deadline: Instant::now() + timeout,
    });
    socket.set_write_timeout(Some(timeout))?;
    socket.set_nodelay(true)?;
    let mut out = socket;
    let Some(request) = read_request(input, &mut out, access).transpose() else {
        return Ok(());
    };
    // Probe for EOF while queued or generating, even for non-streamed replies.
    // A short read timeout leaves writes blocking with their own timeout.
    socket.set_read_timeout(Some(Duration::from_millis(1)))?;
    handle(tok, queue, request, &mut out, || {
        match socket.peek(&mut [0]) {
            Ok(0) => Err(io::ErrorKind::ConnectionAborted.into()),
            Ok(_) => Ok(()),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) =>
            {
                Ok(())
            }
            Err(e) => Err(e),
        }
    })
}

enum Api {
    OpenAI,
    Responses(Box<Responses>),
    Messages,
}

fn messages_route(route: &str) -> bool {
    matches!(
        route,
        "POST /v1/messages" | "POST /v1/messages/count_tokens"
    )
}

type Incoming = (String, Vec<u8>, Client, Option<Version>);

struct RequestHead {
    size: usize,
    continued: bool,
    client: Client,
    version: Option<Version>,
}

fn read_request(
    mut input: impl BufRead,
    out: &mut impl Write,
    access: &Access,
) -> Result<Option<Incoming>> {
    let mut headers = input.by_ref().take(MAX_HEADERS);
    // Identify the route even when the HTTP version contains invalid UTF-8.
    let mut line = vec![];
    headers.read_until(b'\n', &mut line)?;
    let mut request = line
        .split(u8::is_ascii_whitespace)
        .filter(|s| !s.is_empty());
    let text = |s| str::from_utf8(s).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e));
    let method = text(request.next().context("missing method")?)?;
    let target = text(request.next().context("missing path")?)?;
    let path = target
        .split('?')
        .next()
        .unwrap_or_default()
        .trim_end_matches('/');
    let mut route = format!("{method} {path}");
    // Keep the existing path normalization for OpenAI, but require literal Messages targets.
    if path != target && messages_route(&route) {
        route = format!("{method} {target}");
    }
    let is_messages = messages_route(&route);
    let mut http = Http {
        out,
        error_status: "400 Bad Request",
        streaming: false,
        api: if is_messages {
            Api::Messages
        } else {
            Api::OpenAI
        },
    };
    let parsed = match (request.next(), request.next()) {
        (Some(b"HTTP/1.0" | b"HTTP/1.1"), None) => read_headers(headers, &route, access, &mut http),
        _ => {
            // Invalid UTF-8 remains an I/O error on other routes.
            if !is_messages {
                text(&line)?;
            }
            Err(anyhow::anyhow!("expected HTTP/1.x"))
        }
    };
    let head = match parsed {
        Ok(Some(head)) => head,
        Ok(None) => return Ok(None),
        Err(e) if is_messages && !e.is::<io::Error>() => {
            http.json(
                http.error_status,
                json!({"error":{"message":e.to_string()}}),
            )?;
            return Ok(None);
        }
        Err(e) => return Err(e),
    };
    if head.continued {
        out.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        out.flush()?;
    }
    let mut body = vec![0; head.size];
    input.read_exact(&mut body)?;
    Ok(Some((route, body, head.client, head.version)))
}

fn read_header<'a>(
    headers: &mut impl BufRead,
    line: &'a mut String,
    is_messages: bool,
) -> Result<Option<(&'a str, &'a str)>> {
    line.clear();
    match headers.read_line(line) {
        Ok(0) => bail!("missing or oversized HTTP headers"),
        Err(e) if is_messages && e.kind() == io::ErrorKind::InvalidData => {
            bail!("invalid HTTP header")
        }
        result => result?,
    };
    let line = line
        .strip_suffix("\r\n")
        .or_else(|| line.strip_suffix('\n'))
        .unwrap_or(line);
    if line.is_empty() {
        return Ok(None);
    }
    let (key, value) = line.split_once(':').context("invalid HTTP header")?;
    let value = if is_messages {
        let token = |b: u8| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b);
        ensure!(
            !key.is_empty()
                && key.bytes().all(token)
                && value.bytes().all(|b| b == b'\t' || !b.is_ascii_control()),
            "invalid HTTP header"
        );
        value.trim_matches([' ', '\t'])
    } else {
        value.trim()
    };
    Ok(Some((key, value)))
}

fn read_headers(
    mut headers: impl BufRead,
    route: &str,
    access: &Access,
    http: &mut Http,
) -> Result<Option<RequestHead>> {
    let is_messages = matches!(http.api, Api::Messages);
    let mut line = String::new();
    let mut length = None;
    let mut continued = false;
    let mut authorization = None;
    let mut version_header = None;
    let mut json = None;
    let mut beta = false;
    while let Some((key, value)) = read_header(&mut headers, &mut line, is_messages)? {
        if key.eq_ignore_ascii_case("authorization") {
            ensure!(authorization.is_none(), "duplicate Authorization");
            authorization = Some(value.to_owned());
        } else if is_messages && key.eq_ignore_ascii_case("x-api-key") {
            ensure!(authorization.is_none(), "multiple credentials");
            authorization = Some(format!("Bearer {value}"));
        } else if is_messages && key.eq_ignore_ascii_case("anthropic-version") {
            ensure!(version_header.is_none(), "duplicate anthropic-version");
            version_header = Some(value.to_owned());
        } else if is_messages && key.eq_ignore_ascii_case("anthropic-beta") {
            beta = true;
        } else if is_messages && key.eq_ignore_ascii_case("content-type") {
            ensure!(json.is_none(), "duplicate content-type");
            let media_type = value
                .split(';')
                .next()
                .unwrap_or_default()
                .trim_end_matches([' ', '\t']);
            json = Some(media_type.eq_ignore_ascii_case("application/json"));
        } else if key.eq_ignore_ascii_case("content-length") {
            ensure!(length.is_none(), "duplicate Content-Length");
            let parsed = value.parse::<usize>();
            if is_messages {
                ensure!(
                    parsed.is_ok() && value.bytes().all(|b| b.is_ascii_digit()),
                    "invalid Content-Length"
                );
            }
            length = Some(parsed?);
        } else if key.eq_ignore_ascii_case("transfer-encoding") {
            bail!("use Content-Length instead of Transfer-Encoding");
        } else if key.eq_ignore_ascii_case("expect") {
            ensure!(
                value.eq_ignore_ascii_case("100-continue"),
                "unsupported expectation"
            );
            continued = true;
        }
    }
    // Reject unauthenticated requests before 100 Continue or allocating a body.
    // The shared Bearer parser trims Unicode whitespace; Messages keys must be ASCII.
    let credentials = authorization
        .as_deref()
        .filter(|v| !is_messages || v.is_ascii());
    let client = match access.authorize(route, credentials) {
        Ok(client) => client,
        Err(denial) => {
            http.deny(denial)?;
            return Ok(None);
        }
    };
    drop(authorization);
    let version = if is_messages {
        ensure!(!beta, "unsupported anthropic-beta");
        ensure!(json == Some(true), "expected application/json");
        Some(match version_header.as_deref() {
            Some("2023-06-01") => Version::Legacy,
            Some("2026-10-21") => Version::Current,
            _ => bail!("missing or unsupported anthropic-version"),
        })
    } else {
        None
    };
    let size = length.unwrap_or_default();
    ensure!(
        !matches!(route, "GET /health" | "GET /ready") || size == 0,
        "unexpected health check body"
    );
    if is_messages && size > MAX_BODY {
        http.error_status = "413 Payload Too Large";
    }
    ensure!(size <= MAX_BODY, "request exceeds 16 MiB");
    Ok(Some(RequestHead {
        size,
        continued,
        client,
        version,
    }))
}

struct Http<'a> {
    out: &'a mut dyn Write,
    error_status: &'static str,
    streaming: bool,
    api: Api,
}

impl Http<'_> {
    fn deny(&mut self, denial: Denial) -> Result<()> {
        let (status, kind, message) = match denial {
            Denial::Unauthorized => (
                "401 Unauthorized",
                "authentication_error",
                "invalid or missing API key",
            ),
            Denial::Forbidden => ("403 Forbidden", "permission_error", "insufficient scope"),
            Denial::Unavailable => (
                "503 Service Unavailable",
                "server_error",
                "authorization unavailable",
            ),
        };
        self.json(status, json!({"error":{"message":message,"type":kind}}))
    }

    fn metrics(&mut self, body: &str) -> Result<()> {
        write!(
            self.out,
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )?;
        self.out.write_all(body.as_bytes())?;
        self.out.flush()?;
        Ok(())
    }

    fn json(&mut self, status: &str, data: Value) -> Result<()> {
        let data = match &mut self.api {
            Api::Responses(adapter) if status == "200 OK" => adapter.finish(data)?,
            Api::Messages if status != "200 OK" => {
                let detail = data["error"]["message"]
                    .as_str()
                    .or_else(|| data["status"].as_str())
                    .unwrap_or("request failed");
                anthropic::error(status, detail)
            }
            _ => data,
        };
        let body = serde_json::to_vec(&data)?;
        let challenge = if status == "401 Unauthorized" {
            "WWW-Authenticate: Bearer\r\n"
        } else {
            ""
        };
        write!(
            self.out,
            "HTTP/1.1 {status}\r\n{challenge}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )?;
        self.out.write_all(&body)?;
        self.out.flush()?;
        Ok(())
    }

    fn start_stream(&mut self) -> Result<()> {
        self.out.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
        self.out.flush()?;
        self.streaming = true;
        Ok(())
    }

    fn event(&mut self, data: Value) -> Result<()> {
        if let Api::Responses(adapter) = &mut self.api {
            let events = adapter.event(data)?;
            return self.response_events(events);
        }
        self.out.write_all(format!("data: {data}\n\n").as_bytes())?;
        self.out.flush()?;
        Ok(())
    }

    fn response_events(&mut self, events: Vec<Value>) -> Result<()> {
        for event in events {
            let kind = event["type"]
                .as_str()
                .context("missing response event type")?;
            write!(self.out, "event: {kind}\ndata: {event}\n\n")?;
        }
        self.out.flush()?;
        Ok(())
    }

    fn done(&mut self) -> Result<()> {
        if let Api::Responses(adapter) = &mut self.api {
            let events = adapter.done()?;
            return self.response_events(events);
        }
        self.out.write_all(b"data: [DONE]\n\n")?;
        self.out.flush()?;
        Ok(())
    }
}

fn handle(
    tok: &Tekken,
    queue: &Queue,
    request: Result<Incoming>,
    out: &mut impl Write,
    check_peer: impl Fn() -> io::Result<()>,
) -> Result<()> {
    let mut http = Http {
        out,
        error_status: "400 Bad Request",
        streaming: false,
        api: Api::OpenAI,
    };
    let result = request.and_then(|(route, mut body, client, version)| {
        if messages_route(&route) {
            http.api = Api::Messages;
        }
        if queue.metrics.drain.active()
            && !matches!(
                route.as_str(),
                "GET /health" | "GET /metrics" | "GET /version"
            )
        {
            return http.json("503 Service Unavailable", json!({"status":"draining"}));
        }
        #[cfg(feature = "paged-context")]
        if matches!(
            route.as_str(),
            "GET /ready"
                | "POST /v1/completions"
                | "POST /v1/chat/completions"
                | "POST /v1/messages"
                | "POST /v1/responses"
        ) && !queue.metrics.has_sessions()
        {
            return http.json("503 Service Unavailable", json!({"status":"unavailable"}));
        }
        if matches!(http.api, Api::Messages) {
            let is_count = route == "POST /v1/messages/count_tokens";
            let input = anthropic::translate(&body, version.context("missing version")?, is_count)?;
            drop(body);
            let req: Request = serde_json::from_value(input)?;
            if check_model(req.model.as_deref(), &queue.model).is_err() {
                http.error_status = "404 Not Found";
                bail!("unknown model");
            }
            if is_count {
                let n = req.tokens(tok, &queue.model, true, &mut vec![])?.len();
                return http.json("200 OK", json!({"input_tokens":n}));
            }
            return req.complete(tok, &queue.for_client(client), true, &mut http, check_peer);
        }
        let chat =
            match route.as_str() {
                "GET /health" => return http.json("200 OK", json!({"status":"ok"})),
                "GET /ready" => return http.json("200 OK", json!({"status":"ready"})),
                "GET /metrics" => return http.metrics(&queue.metrics.render()),
                "GET /version" => {
                    return http.json(
                        "200 OK",
                        json!({
                            "version": concat!("Nosia Nano ", env!("CARGO_PKG_VERSION")),
                            "engine": "nosia-nano",
                        }),
                    );
                }
                "GET /v1/models" => return http.json(
                    "200 OK",
                    json!({
                        "object":"list","data":[{"id":&*queue.model,"object":"model","owned_by":"mistralai",
                        "created":0,"max_model_len":CONTEXT}]
                    }),
                ),
                "POST /tokenize" | "POST /v1/tokenize" => {
                    let req: Request = serde_json::from_slice(&body)?;
                    let ids = req.tokens(tok, &queue.model, req.chat.has_messages(), &mut vec![])?;
                    return http.json(
                        "200 OK",
                        json!({"count":ids.len(), "tokens":ids, "max_model_len":CONTEXT}),
                    );
                }
                "POST /v1/chat/completions" => true,
                "POST /v1/responses" => {
                    crate::grammar::check_request_numbers(&body)?;
                    let (translated, adapter) = crate::responses::translate(&body)?;
                    body = translated;
                    http.api = Api::Responses(Box::new(adapter));
                    true
                }
                "POST /v1/completions" => false,
                _ => {
                    http.error_status = "404 Not Found";
                    bail!("unknown endpoint");
                }
            };
        let req: Request = serde_json::from_slice(&body)?;
        if matches!(http.api, Api::OpenAI)
            && (req.controls.structured() || req.chat.constrained_tools())
        {
            crate::grammar::check_request_numbers(&body)?;
        }
        drop(body);
        req.complete(tok, &queue.for_client(client), chat, &mut http, check_peer)
    });
    if let Err(error) = result {
        if error.is::<io::Error>() {
            return Err(error);
        }
        let kind = if error.is::<scheduler::QuotaExceeded>() {
            http.error_status = "429 Too Many Requests";
            "rate_limit_error"
        } else if http.error_status.starts_with('5') {
            "server_error"
        } else {
            "invalid_request_error"
        };
        if http.streaming && matches!(http.api, Api::Messages) {
            return http.response_events(vec![anthropic::error(
                http.error_status,
                "generation failed",
            )]);
        }
        let data =
            json!({"error":{"message":error.to_string(),"type":kind,"param":null,"code":null}});
        if http.streaming {
            http.event(data)?;
            http.done()?;
        } else {
            http.json(http.error_status, data)?;
        }
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Prompt {
    Text(String),
    Ids(Vec<u32>),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Logprobs {
    Enabled(bool),
    Count(usize),
}

#[derive(Deserialize)]
struct Request {
    model: Option<String>,
    prompt: Option<Prompt>,
    add_special_tokens: Option<bool>,
    #[serde(flatten)]
    chat: Chat,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    min_tokens: Option<usize>,
    temperature: Option<f64>,
    seed: Option<i64>,
    top_p: Option<f64>,
    top_k: Option<i64>,
    n: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Value,
    #[serde(default)]
    ignore_eos: bool,
    stop: Option<Stop>,
    #[serde(default)]
    echo: bool,
    logprobs: Option<Logprobs>,
    top_logprobs: Option<usize>,
    prompt_logprobs: Option<u32>,
    cache_salt: Option<String>,
    #[serde(flatten)]
    controls: Controls,
    #[serde(flatten)]
    extra: std::collections::BTreeMap<String, Value>,
}

impl Request {
    fn tokens(
        &self,
        tok: &Tekken,
        served: &str,
        chat: bool,
        images: &mut Vec<crate::images::Image>,
    ) -> Result<Vec<u32>> {
        check_model(self.model.as_deref(), served)?;
        if chat {
            ensure!(self.prompt.is_none(), "expected messages only");
            return self.chat.encode_with_images(
                tok,
                images,
                self.controls.response_format.as_ref(),
            );
        }
        ensure!(!self.chat.has_messages(), "expected prompt only");
        match self.prompt.as_ref().context("missing prompt")? {
            Prompt::Text(text) => {
                let mut ids = Vec::new();
                if self.add_special_tokens.unwrap_or(true) {
                    ids.push(1);
                }
                tok.encode(text, &mut ids)?;
                Ok(ids)
            }
            Prompt::Ids(ids) => {
                for &id in ids {
                    tok.piece(id)?;
                }
                Ok(ids.clone())
            }
        }
    }

    fn score_prompt(&self) -> bool {
        (self.echo && self.logprobs.is_some()) || self.prompt_logprobs.is_some()
    }

    fn generated_scores(&self, chat: bool) -> Result<Option<usize>> {
        let count = match (&self.logprobs, self.top_logprobs, chat) {
            (None, None, _) | (Some(Logprobs::Enabled(false)), None, true) => None,
            (Some(Logprobs::Enabled(true)), n, true) => Some(n.unwrap_or_default()),
            (Some(Logprobs::Count(n)), None, false) => Some(*n),
            (_, _, true) => bail!("expected logprobs: true with optional top_logprobs for chat"),
            _ => bail!("expected integer logprobs for text completions"),
        };
        ensure!(
            count.is_none_or(|n| n <= 20),
            "expected 0 to 20 top logprobs"
        );
        Ok(count)
    }

    fn validate_options(&self, chat: bool) -> Result<(Vec<String>, Decoding)> {
        ensure!(
            (1..=4).contains(&self.n.unwrap_or(1)),
            "expected n in 1..=4"
        );
        ensure!(
            chat || !self.chat.has_tool_options(),
            "tools require the chat endpoint"
        );
        ensure!(
            !self.echo || !self.controls.structured(),
            "echo is incompatible with structured output"
        );
        for (name, value) in &self.extra {
            match name.as_str() {
                "user" | "metadata" => {}
                "store" if value == false => {}
                _ => bail!("unsupported parameter: {name}"),
            }
        }
        self.controls.validate()?;
        let generated_scores = self.generated_scores(chat)?;
        let mut decoding = Decoding::new(self.temperature, self.seed, self.top_k, self.top_p)?;
        if crate::tuning().fast_min_p {
            self.controls.fast_min_p(&mut decoding);
        }
        let score = self.score_prompt();
        ensure!(
            !chat || !(self.echo || score),
            "echo and prompt scoring require /v1/completions"
        );
        ensure!(
            !score || !self.stream,
            "prompt scoring requires stream=false"
        );
        ensure!(
            self.prompt_logprobs.is_none_or(|n| n == 0),
            "only prompt_logprobs=0 is supported"
        );
        let stops = match &self.stop {
            None => Vec::new(),
            Some(Stop::One(s)) => vec![s.clone()],
            Some(Stop::Many(v)) => v.clone(),
        };
        ensure!(
            stops.len() <= 4 && stops.iter().all(|s| (1..=256).contains(&s.len())),
            "expected up to 4 stop strings of 1..256 bytes"
        );
        ensure!(
            !score || stops.is_empty(),
            "cannot interrupt prompt scoring with stop strings"
        );
        ensure!(
            generated_scores.is_none() || stops.is_empty(),
            "logprobs do not support stop strings"
        );
        Ok((stops, decoding))
    }

    fn complete(
        mut self,
        tok: &Tekken,
        queue: &Queue,
        chat: bool,
        http: &mut Http,
        check_peer: impl Fn() -> io::Result<()>,
    ) -> Result<()> {
        // A value from the client wins, including zero.
        self.temperature
            .get_or_insert(crate::tuning().default_temperature);
        self.controls.default_min_p(crate::tuning().default_min_p);
        let (stops, mut decoding) = self.validate_options(chat)?;
        let n = self.n.unwrap_or(1);
        ensure!(
            n <= queue.sessions,
            "n exceeds the configured session count"
        );
        ensure!(
            n == 1 || matches!(http.api, Api::OpenAI),
            "this endpoint supports a single output"
        );
        let mut images = vec![];
        let ids: Arc<[u32]> = self.tokens(tok, &queue.model, chat, &mut images)?.into();
        let images: Option<Arc<[_]>> = (!images.is_empty()).then(|| images.into());
        let limit = self
            .max_completion_tokens
            .or(self.max_tokens)
            .unwrap_or(if !chat {
                16
            } else {
                let buffered = !self.stream || matches!(http.api, Api::Responses(_));
                let top = self.generated_scores(chat)?.filter(|_| buffered);
                default_limit(crate::tuning().default_max_tokens, ids.len(), n, top)
            });
        let min = self.min_tokens.unwrap_or_default();
        ensure!(
            !ids.is_empty()
                && limit > 0
                && min <= limit
                && ids.len() <= CONTEXT
                && limit <= CONTEXT - ids.len(),
            "expected a nonempty prompt, min_tokens <= max_tokens and total tokens <= {CONTEXT}"
        );
        ensure!(
            ids.iter().all(|&id| id < 262144),
            "token outside Nano vocabulary"
        );
        decoding.min_tokens = if self.ignore_eos { limit } else { min };
        let score = self.score_prompt();
        let buffered_prompt = if score || self.echo { ids.len() } else { 0 };
        ensure!(
            limit + buffered_prompt <= CONTEXT / n,
            "combined output across choices exceeds context"
        );
        let top = self.generated_scores(chat)?;
        if !self.stream || matches!(http.api, Api::Responses(_)) {
            crate::generation::check_buffered_scores(n * limit, top)?;
        }
        let mut response = Completion::new(chat, queue.model.clone());
        let anthropic = matches!(http.api, Api::Messages);
        // Messages must recognize disallowed calls to keep their names and arguments private.
        let parse_calls = anthropic || (chat && self.chat.tools_enabled());
        let echo = if self.echo {
            decode_prompt(tok, &ids)?
        } else {
            String::new()
        };

        let mut requests = Vec::with_capacity(n);
        let mut replies = Vec::with_capacity(n);
        let salt = self.cache_salt.as_deref().map(Arc::<str>::from);
        let offset = echo.chars().count();
        for index in 0..n {
            // Choice zero reproduces the n=1 seed. An odd stride gives
            // distinct 64-bit Philox keys even when the seed wraps.
            let mut draw = decoding;
            draw.seed = draw
                .seed
                .wrapping_add((index as u64).wrapping_mul(0x9e3779b97f4a7c15));
            requests.push(scheduler::Request {
                prompt: scheduler::Prompt {
                    ids: ids.clone(),
                    images: images.clone().map(scheduler::Attachments::new),
                    cache_salt: salt.clone(),
                    client: None,
                },
                decoding: draw,
                generation: None,
                limit,
                score,
            });
            replies.push(ChoiceReply {
                reply: Reply::new(chat, parse_calls, stops.clone()),
                sent: StreamPosition::default(),
                visible: 0,
                probabilities: OutputScores::new(chat, offset),
                generated: 0,
                cached: 0,
                scores: Vec::new(),
                reason: None,
            });
        }
        drop(images);
        http.error_status = "503 Service Unavailable";
        let output = queue.submit_prepared(requests, |requests| {
            http.error_status = "400 Bad Request";
            let mut grammar = Grammar::compile(
                tok,
                self.controls.response_format.as_ref(),
                chat.then_some(&self.chat),
            )?;
            ensure!(
                grammar.is_none() || (stops.is_empty() && !self.ignore_eos && min == 0),
                "structured generation requires EOS, no stop strings and min_tokens=0"
            );
            for (index, request) in requests.iter_mut().enumerate() {
                let private = if index + 1 == n {
                    grammar.take()
                } else {
                    grammar.clone()
                };
                request.generation = self
                    .controls
                    .prepare(&ids, request.decoding, private, top)?;
            }
            http.error_status = "503 Service Unavailable";
            Ok(())
        })?;
        http.error_status = "500 Internal Server Error";
        if self.stream {
            http.start_stream()?;
            if anthropic {
                http.response_events(vec![messages::start(
                    &response.id,
                    &response.model,
                    ids.len(),
                )])?;
            } else {
                for index in 0..n {
                    response.index = index;
                    if chat {
                        http.event(response.chunk(json!({"role":"assistant"}), None))?;
                    } else if !echo.is_empty() {
                        http.event(response.chunk(json!(echo), None))?;
                    }
                }
            }
        }
        receive(output, n, check_peer, |chunk| {
            response.index = chunk.index;
            let state = &mut replies[chunk.index];
            state.cached = chunk.cached_tokens;
            if !chunk.scores.is_empty() {
                state.scores = chunk.scores;
            }
            let mut eos = false;
            for id in chunk.ids {
                state.generated += 1;
                eos = id == EOS && !self.ignore_eos && state.generated >= min;
                if let Some(info) = chunk.selection.as_ref()
                    && state.reply.content_token(id)
                {
                    state.probabilities.push(tok, info)?;
                }
                state.reply.push(id, tok.piece(id)?, state.generated >= min);
                if self.stream {
                    state.emit(&response, http)?;
                }
                if state.reply.stop_sequence.is_some() {
                    break;
                }
            }
            let stopped = state.reply.stop_sequence.is_some();
            if anthropic && stopped {
                // Reply::push flushed the text. Messages discard all calls on a stop,
                // including incomplete ones that finish or validate_reply would reject.
                state.reason = Some("stop");
            } else if stopped || chunk.finished {
                let reason = state.reply.finish(eos)?;
                if chat && reason != "length" {
                    self.chat.validate_reply(&state.reply)?;
                }
                state.reason = Some(reason);
                if self.stream {
                    state.emit(&response, http)?;
                    if !anthropic {
                        let empty = if chat { json!({}) } else { json!("") };
                        http.event(response.chunk(empty, Some(reason)))?;
                    }
                }
            }
            Ok(stopped)
        })?;
        let generated: usize = replies.iter().map(|r| r.generated).sum();
        if anthropic {
            let state = &replies[0];
            let message = messages::message(
                &response.id,
                &response.model,
                ids.len(),
                generated,
                &state.reply,
                state.reason.context("missing finish reason")?,
            )?;
            return if self.stream {
                http.response_events(messages::end(&message)?)
            } else {
                http.json("200 OK", message)
            };
        }
        let reasoning: usize = replies.iter().map(|r| r.reply.reasoning_tokens).sum();
        // A fork made within this request is not a cache hit on input.
        let cached = replies.iter().map(|r| r.cached).min().unwrap_or(0);
        let usage = json!({
            "prompt_tokens":ids.len(), "completion_tokens":generated, "total_tokens":ids.len()+generated,
            "prompt_tokens_details":{"cached_tokens":cached},
            "completion_tokens_details":{"reasoning_tokens":reasoning}
        });
        if self.stream {
            if self.stream_options["include_usage"] == true {
                http.event(response.envelope(true, vec![], Some(usage)))?;
            }
            return http.done();
        }
        let mut choices = Vec::with_capacity(n);
        for (index, state) in replies.into_iter().enumerate() {
            let ChoiceReply {
                reply,
                reason,
                scores,
                mut probabilities,
                ..
            } = state;
            let reason = reason.context("missing finish reason")?;
            let mut choice = json!({"index":index, "finish_reason":reason, "logprobs":null});
            if chat {
                choice["message"] = reply.message();
            } else {
                choice["text"] = Value::String(format!("{echo}{}", reply.content));
            }
            if score {
                self.attach_scores(tok, &ids, &scores, &mut choice)?;
            }
            if top.is_some() {
                let generated = probabilities.take();
                if self.echo {
                    for key in ["tokens", "token_logprobs", "text_offset", "top_logprobs"] {
                        choice["logprobs"][key]
                            .as_array_mut()
                            .unwrap()
                            .extend(generated[key].as_array().unwrap().iter().cloned());
                    }
                } else {
                    choice["logprobs"] = generated;
                }
            }
            choices.push(choice);
        }
        http.json("200 OK", response.envelope(false, choices, Some(usage)))
    }

    fn attach_scores(
        &self,
        tok: &Tekken,
        ids: &[u32],
        scores: &[f32],
        choice: &mut Value,
    ) -> Result<()> {
        ensure!(
            scores.len() == ids.len() && scores.iter().skip(1).all(|p| p.is_finite()),
            "invalid prompt scores from engine"
        );
        if self.echo && self.logprobs.is_some() {
            choice["logprobs"] = echo_logprobs(tok, ids, scores)?;
        }
        if self.prompt_logprobs.is_some() {
            choice["prompt_logprobs"] = Value::Array(
                ids.iter()
                    .enumerate()
                    .map(|(i, id)| {
                        if i == 0 {
                            Value::Null
                        } else {
                            json!({(id.to_string()): {"logprob":scores[i]}})
                        }
                    })
                    .collect(),
            );
        }
        Ok(())
    }
}

struct ChoiceReply {
    reply: Reply,
    sent: StreamPosition,
    visible: usize,
    probabilities: OutputScores,
    generated: usize,
    cached: usize,
    scores: Vec<f32>,
    reason: Option<&'static str>,
}

impl ChoiceReply {
    fn emit(&mut self, response: &Completion, http: &mut Http) -> Result<()> {
        if matches!(http.api, Api::Messages) {
            // Only visible text can stream before the complete set of calls is validated.
            let events = messages::text(&self.reply.content, &mut self.visible);
            if !events.is_empty() {
                http.response_events(events)?;
            }
            return Ok(());
        }
        response.emit(http, &self.reply, &mut self.sent, &mut self.probabilities)
    }
}

// A matched stop string ends one choice successfully. A failed write or a
// disconnected peer drops the output and cancels the job.
fn receive(
    output: scheduler::Output,
    n: usize,
    check_peer: impl Fn() -> io::Result<()>,
    mut emit: impl FnMut(scheduler::Chunk) -> Result<bool>,
) -> Result<()> {
    let mut done = vec![false; n];
    let mut next_check = Instant::now() + PEER_CHECK;
    loop {
        output.check_delivery(&done)?;
        let wait = next_check.saturating_duration_since(Instant::now());
        if wait.is_zero() {
            check_peer()?;
            next_check = Instant::now() + PEER_CHECK;
            continue;
        }
        let chunk = match output.rx.recv_timeout(wait) {
            // Generation can run ahead of stop-string recognition on the
            // HTTP worker. Ignore only errors for a choice already finished.
            Ok(Err(failure)) if done.get(failure.index) == Some(&true) => continue,
            Ok(result) => result?,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => {
                bail!("generation interrupted or client too slow")
            }
        };
        let index = chunk.index;
        ensure!(index < n, "unknown choice index");
        if done[index] {
            continue;
        }
        let finished = chunk.finished;
        let stopped = emit(chunk)?;
        if stopped {
            output.stop(index);
        }
        done[index] = finished || stopped;
        if done.iter().all(|v| *v) {
            return Ok(());
        }
    }
}

fn decode_prompt(tok: &Tekken, ids: &[u32]) -> Result<String> {
    let mut bytes = Vec::new();
    for &id in ids {
        if id >= 1000 {
            bytes.extend_from_slice(tok.piece(id)?);
        }
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

// Prompt scoring has no ranked alternatives. BOS has no preceding logits.
fn echo_logprobs(tok: &Tekken, ids: &[u32], scores: &[f32]) -> Result<Value> {
    let mut pieces = Vec::with_capacity(ids.len());
    let mut offsets = Vec::with_capacity(ids.len());
    let mut offset = 0;
    for &id in ids {
        let piece = tok.piece(id)?;
        pieces.push(String::from_utf8_lossy(piece));
        offsets.push(offset);
        if id >= 1000 {
            offset += piece.iter().filter(|&&b| b & 0xc0 != 0x80).count();
        }
    }
    let mut logprobs = json!(scores);
    logprobs[0] = Value::Null;
    Ok(
        json!({"tokens":pieces, "token_logprobs":logprobs, "text_offset":offsets, "top_logprobs":vec![Value::Null;ids.len()]}),
    )
}

// Buffer split UTF-8 bytes until the matching text delta is available.
struct OutputScores {
    chat: bool,
    offset: usize,
    pending: Vec<Value>,
}

impl OutputScores {
    fn new(chat: bool, offset: usize) -> Self {
        Self {
            chat,
            offset,
            pending: Vec::new(),
        }
    }

    fn push(&mut self, tok: &Tekken, info: &Selection) -> Result<()> {
        let mut record = info.record(tok)?;
        if !self.chat {
            // Text completions key alternatives by token string. Distinct
            // partial UTF-8 byte sequences must never share a lossy key.
            let label = |id| -> Result<Value> {
                let bytes = tok.piece(id)?;
                Ok(match str::from_utf8(bytes) {
                    Ok(s) if !s.starts_with("bytes:") => Value::from(s),
                    _ => Value::from(format!("bytes:{bytes:02x?}")),
                })
            };
            record["token"] = label(info.token as u32)?;
            for i in 0..info.count as usize {
                record["top_logprobs"][i]["token"] = label(info.ids[i] as u32)?;
            }
            record["offset"] = self.offset.into();
            self.offset += tok
                .piece(info.token as u32)?
                .iter()
                .filter(|&&b| b & 0xc0 != 0x80)
                .count();
        }
        self.pending.push(record);
        Ok(())
    }

    fn take(&mut self) -> Value {
        let records = std::mem::take(&mut self.pending);
        if self.chat {
            return json!({"content":records, "refusal":null});
        }
        let mut tokens = Vec::new();
        let mut logprobs = Vec::new();
        let mut offsets = Vec::new();
        let mut tops = Vec::new();
        for mut item in records {
            tokens.push(item["token"].take());
            logprobs.push(item["logprob"].take());
            offsets.push(item["offset"].take());
            let mut ranked = serde_json::Map::new();
            for other in item["top_logprobs"].as_array().unwrap() {
                let name = other["token"].as_str().unwrap();
                ranked
                    .entry(name)
                    .or_insert_with(|| other["logprob"].clone());
            }
            tops.push(ranked);
        }
        json!({"tokens":tokens, "token_logprobs":logprobs, "text_offset":offsets, "top_logprobs":tops})
    }
}

// Accept the reported name and the checkpoint's own name.
fn check_model(name: Option<&str>, served: &str) -> Result<()> {
    if name.is_none_or(|name| name == served || name == MODEL) {
        return Ok(());
    }
    if served == MODEL {
        bail!("this endpoint serves only {MODEL}");
    }
    bail!("this endpoint serves only {served} or {MODEL}")
}

struct Completion {
    index: usize,
    id: String,
    created: u64,
    chat: bool,
    model: Arc<str>,
}

impl Completion {
    fn new(chat: bool, model: Arc<str>) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let prefix = if chat { "chatcmpl" } else { "cmpl" };
        Self {
            id: format!("{prefix}-{created}-{number}"),
            index: 0,
            created,
            chat,
            model,
        }
    }

    fn envelope(&self, stream: bool, choices: Vec<Value>, usage: Option<Value>) -> Value {
        let object = match (self.chat, stream) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            _ => "text_completion",
        };
        json!({"id":self.id, "object":object, "created":self.created, "model":&*self.model,
            "choices":choices, "usage":usage})
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        let key = if self.chat { "delta" } else { "text" };
        self.envelope(
            true,
            vec![json!({"index":self.index,(key):delta,"finish_reason":finish,"logprobs":null})],
            None,
        )
    }

    fn emit(
        &self,
        http: &mut Http,
        reply: &Reply,
        sent: &mut StreamPosition,
        scores: &mut OutputScores,
    ) -> Result<()> {
        if let Some(delta) = reply.delta(sent) {
            let content = !self.chat || delta.get("content").is_some();
            let mut chunk = self.chunk(delta, None);
            if content && !scores.pending.is_empty() {
                chunk["choices"][0]["logprobs"] = scores.take();
            }
            http.event(chunk)?;
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "sdk-tests"))]
#[path = "sdk_tests.rs"]
mod sdk_tests;

#[cfg(test)]
#[path = "anthropic_http_tests.rs"]
mod anthropic_http_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::{env, net::Ipv4Addr};

    #[test]
    fn request_deadline_applies_even_when_more_data_arrives() -> Result<()> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let mut client = TcpStream::connect(listener.local_addr()?)?;
        let (server, _) = listener.accept()?;
        let mut reader = RequestReader {
            socket: &server,
            deadline: Instant::now() + Duration::from_secs(2),
        };
        client.write_all(b"ab")?;
        reader.read_exact(&mut [0])?;
        reader.deadline = Instant::now();
        assert_eq!(
            reader.read(&mut [0]).unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
        Ok(())
    }

    #[test]
    fn public_listeners_require_a_secret_and_loopback_still_works() {
        let secret = "0123456789abcdef".repeat(4);
        assert!(Access::new(Ipv4Addr::LOCALHOST, None).is_ok());
        for addr in [Ipv4Addr::UNSPECIFIED, Ipv4Addr::new(192, 168, 1, 1)] {
            assert!(Access::new(addr, None).is_err());
            assert!(Access::new(addr, Some("short".into())).is_err());
            assert!(Access::new(addr, Some(format!("{secret}\n{secret}"))).is_err());
            assert!(Access::new(addr, Some(format!("{secret}\n"))).is_ok());
        }
    }

    #[test]
    fn bearer_auth_precedes_body_read_and_continue() -> Result<()> {
        let secret = "0123456789abcdef".repeat(4);
        let access = Access::new(Ipv4Addr::UNSPECIFIED, Some(format!("{secret}\n")))?;
        for header in [
            "",
            "Authorization: Bearer wrong\r\n",
            "Authorization: Basic wrong\r\n",
        ] {
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\n{header}Expect: 100-continue\r\nContent-Length: 128\r\n\r\n"
            );
            let mut out = vec![];
            assert!(read_request(req.as_bytes(), &mut out, &access)?.is_none());
            let error = String::from_utf8(out)?;
            assert!(error.starts_with("HTTP/1.1 401 Unauthorized\r\n"));
            assert!(error.contains("WWW-Authenticate: Bearer"));
            assert!(!error.contains("100 Continue"));
            assert!(!error.contains(&secret));
        }
        for path in [
            "/v1/models",
            "/metrics",
            "/version",
            "/tokenize",
            "/v1/tokenize",
            "/v1/completions",
            "/v1/chat/completions",
            "/v1/responses",
        ] {
            let req = format!("GET {path}?api_key={secret} HTTP/1.1\r\n\r\n");
            assert!(read_request(req.as_bytes(), &mut vec![], &access)?.is_none());
        }
        let req = format!("GET /v1/models HTTP/1.1\r\naUtHoRiZaTiOn: bearer {secret}\r\n\r\n");
        assert!(read_request(req.as_bytes(), &mut vec![], &access)?.is_some());
        let dup = format!(
            "GET /v1/models HTTP/1.1\r\nAuthorization: Bearer {secret}\r\nAuthorization: Bearer wrong\r\n\r\n"
        );
        assert!(read_request(dup.as_bytes(), &mut vec![], &access).is_err());
        assert!(
            read_request(&b"GET /health HTTP/1.1\r\n\r\n"[..], &mut vec![], &access)?.is_some()
        );
        assert!(
            read_request(&b"POST /health HTTP/1.1\r\n\r\n"[..], &mut vec![], &access)?.is_none()
        );
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn scoped_http_denies_before_continue_and_rejects_excess_tokens() -> Result<()> {
        use std::{fs, os::unix::fs::OpenOptionsExt};
        let tok = Tekken::load(std::path::Path::new(
            &env::var_os("TEKKEN_JSON").context("set TEKKEN_JSON")?,
        ))?;
        let key = "synthetic-secret".repeat(4);
        let monitor = "metrics-only".repeat(4);
        let path = std::env::temp_dir().join(format!(
            "nano-http-{}-{}.json",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
        ));
        let mut file = fs::OpenOptions::new()
            .mode(0o600)
            .write(true)
            .create_new(true)
            .open(&path)?;
        write!(
            file,
            "{}",
            json!({"clients":[
                {"id":"editor","key":key,"scopes":["inference"],"max_tokens":3},
                {"id":"collector","key":monitor,"scopes":["metrics"]}
            ]})
        )?;
        drop(file);
        let access = crate::access::Access::scoped(Ipv4Addr::LOCALHOST, path.clone())?;
        let (q, rx) = scheduler::queue_for(1);
        let exchange = |route: &str, token: &str, body: &str| -> Result<String> {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
            let mut socket = TcpStream::connect(listener.local_addr()?)?;
            socket.set_read_timeout(Some(Duration::from_secs(2)))?;
            let (worker, _) = listener.accept()?;
            let auth = if messages_route(route) {
                format!("x-api-key: {token}")
            } else {
                format!("Authorization: Bearer {token}")
            };
            write!(
                socket,
                "{route} HTTP/1.1\r\n{auth}\r\nContent-Type: application/json\r\n\
                 anthropic-version: 2026-10-21\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )?;
            connection(&tok, &q, &worker, &access)?;
            drop(worker);
            let mut reply = String::new();
            socket.read_to_string(&mut reply)?;
            assert!(!reply.contains(&key) && !reply.contains(&monitor));
            Ok(reply)
        };
        let body = r#"{"prompt":"test","max_tokens":5,"stream":true}"#;
        assert!(exchange("POST /v1/completions", &monitor, body)?.starts_with("HTTP/1.1 403 "));
        assert!(exchange("GET /metrics", &key, "")?.starts_with("HTTP/1.1 403 "));
        assert!(exchange("GET /metrics", &monitor, "")?.contains("nosia_quota_rejections_total 0"));
        let over = exchange("POST /v1/completions", &key, body)?;
        assert!(
            over.contains("HTTP/1.1 429 ")
                && over.contains("rate_limit_error")
                && !over.contains("text/event-stream")
        );
        let routes = ["POST /v1/messages", "POST /v1/messages/count_tokens"];
        for route in routes {
            let denied = exchange(route, &monitor, "")?;
            anthropic_http_tests::check_error(&denied, 403, "permission_error")?;
        }
        let body = json!({"model":MODEL,"messages":[{"role":"user","content":"read"}],
                          "max_tokens":5,"stream":true});
        let over = exchange("POST /v1/messages", &key, &body.to_string())?;
        assert!(
            over.contains("HTTP/1.1 429 ")
                && over.contains("rate_limit_error")
                && !over.contains("text/event-stream")
        );
        assert!(rx.try_recv().is_err());
        fs::remove_file(path)?;
        assert!(exchange("GET /metrics", &monitor, "")?.starts_with("HTTP/1.1 503 "));
        for route in routes {
            let unavailable = exchange(route, &key, "")?;
            anthropic_http_tests::check_error(&unavailable, 503, "api_error")?;
        }
        assert!(exchange("GET /ready", "", "")?.contains("200 OK"));
        Ok(())
    }

    #[test]
    fn never_ignore_tool_constraints_on_the_text_endpoint() -> Result<()> {
        for body in [
            json!({"prompt":"test","tool_choice":"required"}),
            json!({"prompt":"test","tools":[{"type":"function","function":{
                "name":"lookup","parameters":{"type":"object"},"strict":true}}]}),
            json!({"prompt":"test","echo":true,"response_format":{"type":"json_object"}}),
        ] {
            let req: Request = serde_json::from_value(body.clone())?;
            assert!(req.validate_options(false).is_err(), "{body}");
        }
        Ok(())
    }

    #[test]
    fn advanced_generation_controls_and_generated_scores() {
        for (chat, value) in [
            (
                true,
                json!({"stream":true,"logprobs":true,"top_logprobs":20}),
            ),
            (false, json!({"logprobs":3,"stream":true})),
            (
                true,
                json!({"min_p":0.1,"presence_penalty":-1.0,
                           "frequency_penalty":2,"repetition_penalty":1.1,
                           "logit_bias":{"262143":100,"2":-100}}),
            ),
        ] {
            let req: Request = serde_json::from_value(value).unwrap();
            req.validate_options(chat).unwrap();
        }
    }

    #[test]
    fn advanced_invalid_controls_are_rejected() {
        for value in [
            json!({"min_p":1.1}),
            json!({"min_p":-0.1}),
            json!({"presence_penalty":-2.1}),
            json!({"frequency_penalty":2.1}),
            json!({"repetition_penalty":0}),
            json!({"logit_bias":{"262144":1}}),
            json!({"logit_bias":{"-1":20}}),
            json!({"logit_bias":{"123":-101}}),
            json!({"logprobs":true,"top_logprobs":21}),
            json!({"top_logprobs":3}),
            json!({"min_q":0.1}),
        ] {
            if let Ok(req) = serde_json::from_value::<Request>(value.clone()) {
                assert!(req.validate_options(true).is_err(), "{value}");
            }
        }
    }

    #[test]
    fn filtering_on_both_completion_routes() {
        for chat in [true, false] {
            for value in [
                json!({"temperature":0.7,"top_k":40,"top_p":0.9,"seed":-5,"stream":true}),
                json!({"temperature":2,"top_p":0}),
                json!({"temperature":1,"top_k":262144}),
                json!({"temperature":1,"top_k":-1}),
                json!({"temperature":0,"top_k":1,"top_p":0.25}),
                json!({"top_k":0,"top_p":1}),
            ] {
                let req: Request = serde_json::from_value(value).unwrap();
                req.validate_options(chat).unwrap();
            }
        }
        assert!(serde_json::from_value::<Request>(json!({"top_k":2.5})).is_err());
    }

    #[test]
    fn default_output_limit_fits_the_request() {
        for prompt in [1, CONTEXT] {
            assert_eq!(default_limit(0, prompt, 4, Some(20)), 8192);
        }
        assert_eq!(default_limit(32768, 1000, 1, None), 32768);
        assert_eq!(default_limit(32768, CONTEXT - 100, 1, None), 100);
        assert_eq!(default_limit(CONTEXT - 1, 10, 4, None), CONTEXT / 4);
        for (n, top) in [(1, 0), (1, 20), (4, 20)] {
            let limit = default_limit(32768, 10, n, Some(top));
            assert!(crate::generation::check_buffered_scores(n * limit, Some(top)).is_ok());
            assert!(limit > 3000);
        }
        // Still rejected later: there is no room for any output.
        assert_eq!(default_limit(32768, CONTEXT, 1, None), 1);
    }

    #[test]
    fn temperatures_supported_on_both_completion_routes() {
        for chat in [false, true] {
            for value in [
                json!({}),
                json!({"temperature":0}),
                json!({"temperature":0.7,
                "seed":-5, "stream":true, "top_p":1, "min_tokens":400, "ignore_eos":true,
                "chat_template_kwargs":{"enable_thinking":true}}),
                json!({"temperature":2.0,"n":1}),
                json!({"temperature":0.7,"n":2}),
            ] {
                let req: Request = serde_json::from_value(value).unwrap();
                assert!(req.validate_options(chat).is_ok());
            }
            for (value, field) in [
                (json!({"temperature":-0.01}), "temperature"),
                (json!({"temperature":2.01}), "temperature"),
                (json!({"temperature":0.7,"n":0}), "n"),
                (json!({"temperature":0.7,"n":5}), "n"),
                (json!({"temperature":0.7,"top_p":-0.1}), "top_p"),
                (json!({"temperature":0.7,"top_k":262145}), "top_k"),
                (json!({"top_p":1.01}), "top_p"),
                (json!({"top_k":-2}), "top_k"),
            ] {
                let req: Request = serde_json::from_value(value).unwrap();
                assert!(
                    req.validate_options(chat)
                        .unwrap_err()
                        .to_string()
                        .contains(field)
                );
            }
        }
        assert!(serde_json::from_value::<Request>(json!({"seed":0.5})).is_err());
    }

    #[test]
    fn streaming_accepts_function_tools_but_not_prompt_scoring() {
        let req: Request = serde_json::from_value(json!({
            "stream":true, "tool_choice":"auto",
            "tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}]
        }))
        .unwrap();
        assert!(req.validate_options(true).is_ok());
        let score: Request = serde_json::from_value(json!({
            "stream":true, "prompt_logprobs":0
        }))
        .unwrap();
        assert!(score.validate_options(false).is_err());
    }

    #[test]
    fn stream_separates_reasoning_text_and_indexed_function_arguments() -> Result<()> {
        let mut bytes = Vec::new();
        let mut http = Http {
            out: &mut bytes,
            error_status: "400 Bad Request",
            streaming: true,
            api: Api::OpenAI,
        };
        let mut reply = Reply::new(true, true, vec!["stop".into()]);
        let response = Completion::new(true, MODEL.into());
        let mut scores = OutputScores::new(true, 0);
        let mut sent = Default::default();
        for (id, piece) in [
            (34, b"".as_slice()),
            (1000, b"plan"),
            (35, b""),
            (1000, b"looking"),
            (9, b""),
            (1000, b"re"),
            (1000, b"ad"),
            (32, b""),
            (1000, b"{\"path\":\"stop\xc3"),
            (1000, b"\xa9\"}"),
            (9, b""),
            (1000, b"list"),
            (32, b""),
            (1000, b"{}"),
            (EOS, b""),
        ] {
            reply.push(id, piece, true);
            response.emit(&mut http, &reply, &mut sent, &mut scores)?;
        }
        assert_eq!(reply.finish(true)?, "tool_calls");
        response.emit(&mut http, &reply, &mut sent, &mut scores)?;
        assert!(reply.stop_sequence.is_none());
        let deltas: Vec<Value> = std::str::from_utf8(&bytes)?
            .lines()
            .filter_map(|s| s.strip_prefix("data: "))
            .map(|s| {
                let event: Value = serde_json::from_str(s).unwrap();
                assert_eq!(event["id"], response.id);
                assert_eq!(event["object"], "chat.completion.chunk");
                assert!(event["choices"][0]["finish_reason"].is_null());
                event["choices"][0]["delta"].clone()
            })
            .collect();
        assert_eq!(deltas.len(), 7);
        assert_eq!(deltas[0], json!({"reasoning_content":"plan"}));
        assert_eq!(deltas[1], json!({"content":"looking"}));
        for (i, event, name) in [(0, 2, "read"), (1, 5, "list")] {
            let header = &deltas[event]["tool_calls"][0];
            assert_eq!(header["index"], i);
            assert!(!header["id"].as_str().unwrap().is_empty());
            assert_eq!(header["type"], "function");
            assert_eq!(header["function"], json!({"name":name, "arguments":""}));
        }
        assert_ne!(
            deltas[2]["tool_calls"][0]["id"],
            deltas[5]["tool_calls"][0]["id"]
        );
        for (i, event, fragment) in [(0, 3, "{\"path\":\"stop"), (0, 4, "é\"}"), (1, 6, "{}")] {
            assert_eq!(
                deltas[event],
                json!({
                    "tool_calls":[{"index":i,"function":{"arguments":fragment}}]
                })
            );
        }
        Ok(())
    }

    #[test]
    fn served_name_is_reported_and_both_names_are_accepted() -> Result<()> {
        let tok = Tekken::fixture()?;
        let (mut queue, rx) = scheduler::queue_for(1);
        let send = |queue: &Queue, route: &str, body: Value| -> Result<String> {
            let mut out = vec![];
            let request = (
                route.into(),
                body.to_string().into(),
                Client::default(),
                None,
            );
            handle(&tok, queue, Ok(request), &mut out, || Ok(()))?;
            Ok(String::from_utf8(out)?)
        };
        let json_body = |reply: &str| -> Result<Value> {
            Ok(serde_json::from_str(
                reply.split_once("\r\n\r\n").unwrap().1,
            )?)
        };
        // Answer one request as the scheduler would. Only the tokens are made up.
        let generate = |queue: &Queue, route: &str, body: Value| -> Result<String> {
            thread::scope(|scope| {
                let worker = scope.spawn(|| send(queue, route, body));
                let jobs = rx.recv_timeout(Duration::from_secs(10))?;
                let mut ids = vec![];
                tok.encode("OK", &mut ids)?;
                ids.push(EOS);
                jobs[0].fixture(&ids, 0)?;
                worker.join().unwrap()
            })
        };
        for (served, error) in [
            (MODEL, format!("this endpoint serves only {MODEL}")),
            ("nano", format!("this endpoint serves only nano or {MODEL}")),
        ] {
            queue.model = served.into();
            let models = json_body(&send(&queue, "GET /v1/models", json!({}))?)?;
            assert_eq!(models["data"][0]["id"], served);
            for (route, prompt) in [
                ("POST /tokenize", json!({"prompt":"Hi"})),
                ("POST /v1/completions", json!({"prompt":"Hi"})),
                (
                    "POST /v1/chat/completions",
                    json!({"messages":[{"role":"user","content":"Hi"}]}),
                ),
                ("POST /v1/responses", json!({"input":"Hi"})),
            ] {
                let with = |name: Value, stream: bool| {
                    let mut body = prompt.clone();
                    body["model"] = name;
                    if stream {
                        body["stream"] = json!(true);
                    }
                    body
                };
                let rejected = send(&queue, route, with(json!("other"), false))?;
                assert!(rejected.starts_with("HTTP/1.1 400 "), "{route}: {rejected}");
                assert_eq!(json_body(&rejected)?["error"]["message"], error, "{route}");
                for name in [json!(served), json!(MODEL), Value::Null] {
                    if route == "POST /tokenize" {
                        let reply = send(&queue, route, with(name, false))?;
                        assert!(reply.starts_with("HTTP/1.1 200 "), "{reply}");
                        continue;
                    }
                    let reply = generate(&queue, route, with(name.clone(), false))?;
                    assert!(reply.starts_with("HTTP/1.1 200 "), "{route}: {reply}");
                    assert_eq!(json_body(&reply)?["model"], served, "{route} {name}");
                    let reply = generate(&queue, route, with(name.clone(), true))?;
                    let mut reported = 0;
                    for line in reply.lines().filter_map(|s| s.strip_prefix("data: {")) {
                        let event: Value = serde_json::from_str(&format!("{{{line}"))?;
                        // Responses reports the name inside its lifecycle events only.
                        for model in [&event["model"], &event["response"]["model"]] {
                            if !model.is_null() {
                                assert_eq!(model, served, "{route} {name}");
                                reported += 1;
                            }
                        }
                    }
                    assert!(reported >= 2, "{route}: {reply}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn empty_cache_salt_is_explicit_and_never_trimmed() {
        let parse = |value| serde_json::from_value::<Request>(value).unwrap().cache_salt;
        assert_eq!(parse(json!({})), None);
        assert_eq!(parse(json!({"cache_salt":""})).as_deref(), Some(""));
        assert_eq!(parse(json!({"cache_salt":" A "})).as_deref(), Some(" A "));
    }

    #[test]
    #[cfg(feature = "paged-context")]
    #[ignore = "set TEKKEN_JSON to NemoChonk Nano's tekken.json"]
    fn paged_readiness_tracks_remaining_sessions() -> Result<()> {
        let path = env::var_os("TEKKEN_JSON").context("set TEKKEN_JSON")?;
        let tok = Tekken::load(std::path::Path::new(&path))?;
        let (queue, rx) = scheduler::queue_for(2);
        let status = |route: &str| -> Result<u16> {
            let mut out = vec![];
            handle(
                &tok,
                &queue,
                Ok((route.into(), b"{}".to_vec(), Client::default(), None)),
                &mut out,
                || Ok(()),
            )?;
            Ok(std::str::from_utf8(&out[9..12])?.parse()?)
        };
        queue.metrics.invalidate_slot(0, true);
        assert_eq!(status("GET /ready")?, 200);
        queue.metrics.invalidate_slot(1, true);
        assert_eq!(status("GET /ready")?, 503);
        for route in [
            "POST /v1/completions",
            "POST /v1/chat/completions",
            "POST /v1/responses",
        ] {
            assert_eq!(status(route)?, 503);
        }
        for route in ["GET /health", "GET /metrics", "GET /version"] {
            assert_eq!(status(route)?, 200);
        }
        assert!(rx.try_recv().is_err());
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON to NemoChonk Nano's tekken.json"]
    fn metrics_and_version_are_authenticated_read_only_routes() -> Result<()> {
        let path = env::var_os("TEKKEN_JSON").context("set TEKKEN_JSON")?;
        let tok = Tekken::load(std::path::Path::new(&path))?;
        let (queue, rx) = scheduler::queue_for(3);
        let key = "test-key".repeat(8);
        let access = Access::new(Ipv4Addr::LOCALHOST, Some(key.clone()))?;
        let get = |path: &str| -> Result<String> {
            let mut out = vec![];
            let req = format!("GET {path} HTTP/1.1\r\nAuthorization: Bearer {key}\r\n\r\n");
            let request = read_request(req.as_bytes(), &mut out, &access)?.unwrap();
            handle(&tok, &queue, Ok(request), &mut out, || Ok(()))?;
            let text = String::from_utf8(out)?;
            assert!(!text.contains(&key));
            assert!(text.starts_with("HTTP/1.1 200 OK\r\n"));
            let (headers, body) = text.split_once("\r\n\r\n").unwrap();
            assert!(headers.contains(&format!("Content-Length: {}", body.len())));
            Ok(text)
        };
        let text = get("/metrics")?;
        assert!(text.contains("Content-Type: text/plain; version=0.0.4; charset=utf-8"));
        assert!(text.contains("\nnosia_sessions 3\n"));
        assert!(text.contains("\nvllm:time_to_first_token_seconds_bucket{le=\"+Inf\"} 0\n"));
        assert!(text.contains(&format!("kv_cache_size_tokens=\"{}\"", 3 * CONTEXT)));
        assert_eq!(
            text.contains("kv_cache_memory_bytes="),
            cfg!(feature = "long-context")
        );
        assert!(text.ends_with('\n'));
        // Process-wide compilation timers can advance on other test threads.
        let local = |s: &str| {
            s.lines()
                .filter(|l| l.starts_with("vllm:"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert_eq!(local(&text), local(&get("/metrics")?));
        assert!(get("/ready")?.contains("\"ready\""));
        queue.metrics.drain.begin();
        for route in [
            "GET /ready",
            "POST /v1/completions",
            "POST /v1/responses",
            "POST /v1/tokenize",
        ] {
            let mut out = Vec::new();
            handle(
                &tok,
                &queue,
                Ok((route.into(), b"{}".to_vec(), Client::default(), None)),
                &mut out,
                || Ok(()),
            )?;
            assert!(out.starts_with(b"HTTP/1.1 503 "), "{route}");
        }
        assert!(get("/health")?.contains("\"ok\""));
        assert!(get("/metrics")?.contains("nosia_draining 1\n"));
        let version = get("/version")?;
        let info: Value = serde_json::from_str(version.split_once("\r\n\r\n").unwrap().1)?;
        assert_eq!(info["engine"], "nosia-nano");
        assert_eq!(
            info["version"],
            concat!("Nosia Nano ", env!("CARGO_PKG_VERSION"))
        );
        assert!(rx.try_recv().is_err());
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn response_schema_is_tokenized_and_limited_on_every_chat_route() -> Result<()> {
        let tok = Tekken::load(std::path::Path::new(
            &env::var_os("TEKKEN_JSON").context("set TEKKEN_JSON")?,
        ))?;
        let (queue, rx) = scheduler::queue_for(1);
        drop(rx);
        let post = |path: &str, body: Value| -> Result<String> {
            let mut out = vec![];
            handle(
                &tok,
                &queue,
                Ok((
                    format!("POST /v1/{path}"),
                    body.to_string().into_bytes(),
                    Client::default(),
                    None,
                )),
                &mut out,
                || Ok(()),
            )?;
            Ok(String::from_utf8(out)?)
        };
        let messages = json!([{"role":"user","content":"Bonjour"}]);
        let schema = |bytes: usize| {
            let title = "a".repeat(bytes - json!({"title":""}).to_string().len());
            json!({"title":title})
        };
        let chat = |bytes: usize| {
            json!({"messages":messages, "response_format":{"type":"json_schema",
                "json_schema":{"name":"n","schema":schema(bytes)}}})
        };
        let count = |body: Value| -> Result<u64> {
            let reply = post("tokenize", body)?;
            assert!(reply.starts_with("HTTP/1.1 200 "), "{reply}");
            let data: Value = serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1)?;
            data["count"].as_u64().context("missing count")
        };
        let plain = count(json!({"messages":messages}))?;
        assert!(count(chat(64))? > plain);
        assert!(count(chat(65_536))? > plain);
        let responses = json!({"input":"Bonjour", "text":{"format":{"type":"json_schema",
            "name":"n","schema":schema(65_537)}}});
        for (path, body) in [
            ("tokenize", chat(65_537)),
            ("chat/completions", chat(65_537)),
            ("responses", responses),
        ] {
            let reply = post(path, body)?;
            assert!(reply.starts_with("HTTP/1.1 400 "), "{path}: {reply}");
            assert!(reply.contains("exceeds 64 KiB"), "{path}: {reply}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn lossy_schema_literals_are_rejected_before_enqueue() -> Result<()> {
        let tok = Tekken::load(std::path::Path::new(
            &env::var_os("TEKKEN_JSON").context("set TEKKEN_JSON")?,
        ))?;
        let (queue, rx) = scheduler::queue_for(1);
        drop(rx);
        for (path, body) in [
            (
                "completions",
                r#"{"prompt":"number","response_format":{"type":"json_schema","json_schema":{"schema":{"type":"integer","minimum":1.00000000000000001,"maximum":1}}}}"#,
            ),
            (
                "responses",
                r#"{"input":"number","text":{"format":{"type":"json_schema","name":"n","schema":{"type":"integer","minimum":1.00000000000000001,"maximum":1}}}}"#,
            ),
            (
                "chat/completions",
                r#"{"messages":[{"role":"user","content":"number"}],"tool_choice":"required","tools":[{"type":"function","function":{"name":"f","parameters":{"properties":{"n":{"const":1.00000000000000001}}}}}]}"#,
            ),
        ] {
            let mut out = vec![];
            handle(
                &tok,
                &queue,
                Ok((
                    format!("POST /v1/{path}"),
                    body.as_bytes().to_vec(),
                    Client::default(),
                    None,
                )),
                &mut out,
                || Ok(()),
            )?;
            let response = String::from_utf8(out)?;
            assert!(
                response.starts_with("HTTP/1.1 400") && response.contains("precision"),
                "{response}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "GB10 and TEKKEN_JSON; exercises HTTP through the CUDA selector without weights"]
    fn structured_http_and_responses_stream_use_the_same_sampler() -> Result<()> {
        let tok = Tekken::load(std::path::Path::new(
            &env::var_os("TEKKEN_JSON").context("set TEKKEN_JSON")?,
        ))?;
        let mut engine = Engine::sampler_fixture()?;
        let mut scores = OutputScores::new(false, 0);
        let mut selection = Selection {
            token: 1128,
            count: 2,
            ..Selection::default()
        };
        selection.ids[..2].copy_from_slice(&[1128, 1129]);
        assert!(str::from_utf8(tok.piece(1128)?).is_err());
        scores.push(&tok, &selection)?;
        assert_eq!(
            scores.take()["top_logprobs"][0].as_object().unwrap().len(),
            2
        );
        let mut run = |route: &str, body: Value, ids: &[u32]| -> Result<String> {
            let (queue, rx) = scheduler::queue_for(1);
            let request = (
                format!("POST /v1/{route}"),
                serde_json::to_vec(&body)?,
                Client::default(),
                None,
            );
            let tok = &tok;
            thread::scope(|scope| {
                let worker = scope.spawn(move || -> Result<String> {
                    let mut out = vec![];
                    handle(tok, &queue, Ok(request), &mut out, || Ok(()))?;
                    Ok(String::from_utf8(out)?)
                });
                if let Ok(jobs) = rx.recv() {
                    for job in jobs {
                        job.replay(&mut engine, ids)?;
                    }
                }
                worker.join().unwrap()
            })
        };
        let text = r#"{"city":"Paris","count":3}"#;
        let mut ids = Vec::new();
        tok.encode(text, &mut ids)?;
        ids.push(EOS);
        let schema = json!({"type":"object","properties":{
            "city":{"type":"string","enum":["Paris"]},"count":{"type":"integer","enum":[3]}},
            "required":["city","count"],"additionalProperties":false});
        let body = json!({"messages":[{"role":"user","content":"JSON"}],
            "response_format":{"type":"json_schema","json_schema":{"name":"place","schema":schema}},
            "logprobs":true,"top_logprobs":2,"logit_bias":{"2":100}});
        let answer = run("chat/completions", body, &ids)?;
        assert!(answer.starts_with("HTTP/1.1 200 OK"), "{answer}");
        let data: Value = serde_json::from_str(answer.split_once("\r\n\r\n").unwrap().1)?;
        let choice = &data["choices"][0];
        assert_eq!(choice["finish_reason"], "stop");
        assert_eq!(choice["message"]["content"], text);
        assert_eq!(
            choice["logprobs"]["content"].as_array().unwrap().len(),
            ids.len() - 1
        );
        let mut call = vec![crate::chat::TOOL_CALL];
        tok.encode("record", &mut call)?;
        call.push(crate::chat::ARGS);
        call.extend(ids);
        let tool = json!({"input":"Save", "tools":[{"type":"function","name":"record",
            "parameters":schema,"strict":true}],"tool_choice":{"type":"function","name":"record"},
            "stream":true,"max_output_tokens":128,"parallel_tool_calls":false});
        let stream = run("responses", tool.clone(), &call)?;
        assert!(
            stream.contains("event: response.function_call_arguments.done\n"),
            "{stream}"
        );
        assert!(!stream.contains("[DONE]"));
        let last = stream
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .next_back()
            .unwrap();
        let event: Value = serde_json::from_str(last)?;
        assert_eq!(event["type"], "response.completed");
        assert_eq!(event["response"]["output"][0]["arguments"], text);
        assert_eq!(event["response"]["usage"]["output_tokens"], call.len());
        let mut cut = tool;
        cut["max_output_tokens"] = json!(1);
        let stream = run("responses", cut, &call)?;
        assert!(stream.contains("event: response.incomplete\n"));
        assert!(!stream.contains("response.function_call_arguments.done"));
        Ok(())
    }

    #[test]
    fn late_error_only_ignored_after_that_choice_stops() -> Result<()> {
        for failing in [0, 1] {
            let (q, rx) = scheduler::queue_for(2);
            let out = q.submit_all(
                (0..2)
                    .map(|_| scheduler::Request {
                        prompt: scheduler::Prompt {
                            ids: vec![1, 1000].into(),
                            images: None,
                            cache_salt: None,
                            client: None,
                        },
                        decoding: Decoding::default(),
                        generation: None,
                        limit: 10,
                        score: false,
                    })
                    .collect(),
            )?;
            let jobs = rx.recv()?;
            jobs[0].fixture(&[1001], 0)?;
            jobs[failing].fixture_error();
            jobs[1].fixture(&[EOS], 0)?;
            drop(jobs);
            let mut seen = vec![];
            let result = receive(
                out,
                2,
                || Ok(()),
                |c| {
                    seen.push(c.index);
                    Ok(c.index == 0)
                },
            );
            if failing == 0 {
                result?;
                assert_eq!(seen, [0, 1]);
            } else {
                assert!(result.unwrap_err().to_string().contains("failed decode"));
                assert_eq!(seen, [0]);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn multiple_choices_preserve_indices_usage_and_seed_streams() -> Result<()> {
        let tok = Tekken::load(std::path::Path::new(
            &env::var_os("TEKKEN_JSON").context("set TEKKEN_JSON")?,
        ))?;
        let mut words = vec![];
        tok.encode("abc", &mut words)?;
        assert_eq!(words.len(), 1);
        for n in [2, 4] {
            for chat in [true, false] {
                for stream in [true, false] {
                    let mut body =
                        json!({"temperature":0.7,"seed":-1,"n":n,"stream":stream,"max_tokens":n+1});
                    let path = if chat {
                        body["messages"] = json!([{"role":"user","content":"Hello"}]);
                        "chat/completions"
                    } else {
                        body["prompt"] = json!([1, 1000, 1001]);
                        "completions"
                    };
                    if stream {
                        body["stream_options"] = json!({"include_usage":true});
                    }
                    let req = (
                        format!("POST /v1/{path}"),
                        serde_json::to_vec(&body)?,
                        Client::default(),
                        None,
                    );
                    let (q, rx) = scheduler::queue_for(n);
                    let tok = &tok;
                    let (text, prompt) = thread::scope(|s| -> Result<_> {
                        let worker = s.spawn(move || -> Result<_> {
                            let mut out = vec![];
                            handle(tok, &q, Ok(req), &mut out, || Ok(()))?;
                            Ok(String::from_utf8(out)?)
                        });
                        let jobs = rx.recv_timeout(Duration::from_secs(3))?;
                        assert_eq!(jobs.len(), n);
                        let prompt = jobs[0].prompt_length();
                        assert_eq!(jobs[0].seed(), u64::MAX);
                        let mut seeds = std::collections::HashSet::new();
                        // Finish in reverse order to exercise indexing independently of arrival.
                        for (i, job) in jobs.iter().enumerate().rev() {
                            assert!(seeds.insert(job.seed()));
                            let mut ids = vec![words[0]; i + 1];
                            ids.push(EOS);
                            job.fixture(&ids, if i == 0 { 0 } else { prompt })?;
                        }
                        Ok((worker.join().unwrap()?, prompt))
                    })?;
                    let body = text.split_once("\r\n\r\n").unwrap().1;
                    let usage = if stream {
                        assert_eq!(body.matches("data: [DONE]").count(), 1);
                        let frames = body
                            .lines()
                            .filter_map(|line| line.strip_prefix("data: "))
                            .filter(|s| *s != "[DONE]")
                            .map(serde_json::from_str::<Value>)
                            .collect::<Result<Vec<_>, _>>()?;
                        assert!(frames.iter().all(|v| v["id"] == frames[0]["id"]));
                        assert_eq!(frames.iter().filter(|v| !v["usage"].is_null()).count(), 1);
                        for index in 0..n {
                            let frames = frames
                                .iter()
                                .map(|f| &f["choices"][0])
                                .filter(|c| c["index"] == index)
                                .collect::<Vec<_>>();
                            assert_eq!(
                                frames
                                    .iter()
                                    .filter(|f| f["finish_reason"] == "stop")
                                    .count(),
                                1
                            );
                            let text = frames
                                .iter()
                                .filter_map(|f| {
                                    if chat {
                                        f["delta"]["content"].as_str()
                                    } else {
                                        f["text"].as_str()
                                    }
                                })
                                .collect::<String>();
                            assert_eq!(text, "abc".repeat(index + 1));
                        }
                        frames.last().unwrap()["usage"].clone()
                    } else {
                        let data: Value = serde_json::from_str(body)?;
                        for index in 0..n {
                            let c = &data["choices"][index];
                            assert_eq!(c["index"], index);
                            assert_eq!(
                                if chat {
                                    &c["message"]["content"]
                                } else {
                                    &c["text"]
                                },
                                &json!("abc".repeat(index + 1))
                            );
                        }
                        data["usage"].clone()
                    };
                    assert_eq!(usage["prompt_tokens"], prompt);
                    let tokens = n * (n + 3) / 2;
                    assert_eq!(usage["completion_tokens"], tokens);
                    assert_eq!(usage["total_tokens"], prompt + tokens);
                    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 0);
                }
            }
        }
        for (n, max) in [(3, 1), (2, CONTEXT / 2 + 1)] {
            let (q, rx) = scheduler::queue_for(2);
            let body = json!({"prompt":[1,1000],"max_tokens":max,"n":n,"stream":true});
            let mut out = vec![];
            handle(
                &tok,
                &q,
                Ok((
                    "POST /v1/completions".into(),
                    serde_json::to_vec(&body)?,
                    Client::default(),
                    None,
                )),
                &mut out,
                || Ok(()),
            )?;
            assert!(out.starts_with(b"HTTP/1.1 400 ") && rx.try_recv().is_err());
        }
        Ok(())
    }

    #[test]
    fn disconnect_is_detected_before_any_output_arrives() {
        let (queue, _pending) = scheduler::queue();
        let output = queue
            .submit(scheduler::Request {
                prompt: scheduler::Prompt {
                    ids: Arc::from([1]),
                    images: None,
                    cache_salt: None,
                    client: None,
                },
                decoding: Decoding::default(),
                generation: None,
                limit: 1,
                score: false,
            })
            .unwrap();
        let error = receive(
            output,
            1,
            || Err(io::ErrorKind::ConnectionAborted.into()),
            |_| panic!("no tokens expected"),
        )
        .unwrap_err();
        assert_eq!(
            error.downcast_ref::<io::Error>().unwrap().kind(),
            io::ErrorKind::ConnectionAborted
        );
    }
}
