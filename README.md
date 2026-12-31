# Nosia Nano 10.2.0 — experimental candidate

Run [NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
on one **NVIDIA DGX Spark GB10**. The Rust/CUDA engine serves an
OpenAI-compatible API and a CLI. It supports [native vision](#image-attachments)
in Chat, Responses and OpenCode, streamed function calls,
[structured output](#structured-output), [CUDA sampling](#temperature-and-seeds) and two
established context profiles: 270,336 tokens with up to eight sessions for the standard
native build, or [524,288 tokens with up to four sessions](#512k-context)
by default in Docker. The [experimental 1M profile](#experimental-1m-context)
requires a separate build and an isolated GB10 for qualification.
Neither runtime requires Python, PyTorch or vLLM.

Start with the [native user service](#quick-start), [foreground server](#foreground-server)
or [Docker Compose](#docker-compose). Already installed? See [updates](#updates-and-diagnostics).

## Quick start

On an idle DGX Spark with [CUDA 13 and a systemd user session](#native-requirements),
run the installer from GitHub Releases. If you already run `nosia-nano serve`,
stop it first.

```bash
curl -fsSL https://github.com/dilolabs/nosia-nano/releases/latest/download/install.sh | bash
nosia-nano start
```

The command runs the publisher's script. To review it first, see
[installation options](#installation-options). A fresh install verifies the
prebuilt 270K archive and installs under `~/.local` without `sudo`. It reuses
cached weights or asks before downloading **63.3 GB**. Read the
[model license](MODEL-LICENSE.md) before accepting. Re-run to resume.

The service starts manually. `start` prints `http://127.0.0.1:8888/v1` when
ready. If `~/.local/bin` is outside your `PATH`, use `~/.local/bin/nosia-nano`
for every command. The installer leaves shell profiles and lingering unchanged.

**Upgrading from v10.1.0?** The same installer converts a native installation
under `~/.local` to a service and keeps its model, profile, sessions and CUDA
path. Update clients using the old default port `18765` to `8888`.

- `nosia-nano stop` drains requests and stops the server.
- `nosia-nano restart` reloads the model and waits for readiness.
- `nosia-nano update` checks the latest [GitHub release](https://github.com/dilolabs/nosia-nano/releases)
  tag (`vX.Y.Z`) and verifies the archive's SHA-256 before installing a newer
  270K binary or building 512K from source. Only an active service restarts.
  If startup fails, the installer tries to restore and restart the previous version.
- `nosia-nano uninstall` removes the service and program, keeping models,
  configuration and keys.

Optionally set `NANO_PORT`, `NANO_BIND`, `NANO_SESSIONS` and `NANO_SERVED_NAME` in
`~/.config/nosia-nano/service.env` (one `NAME=value` per line), then restart.
Off loopback, set `NANO_API_KEY_FILE` or `NANO_CLIENT_KEYS_FILE` to an
absolute [key file](#authentication) path.

### Foreground server

From a checkout or [verified archive](#installation-options):

```bash
./install.sh --profile auto
~/.local/bin/nosia-nano serve 8888
```

The native server binds to `127.0.0.1` without authentication by default.
Keep the API private.

For the original 270K default, run `./install.sh`. Choose `--profile 512k`
for four long sessions from source. Automatic selection never enables 1M.
To check an existing local checkpoint and host first, run `./install.sh --check`.

No `sudo` or shell profile edits are needed. Use `nosia-nano serve 9000`
to change the port. Stop with Ctrl+C. The first server load takes about one
minute on the tested system.

Try a request from another terminal:

```bash
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "messages": [{"role":"user","content":"What is a GPU? Answer in one sentence."}],
    "temperature": 0.7, "top_k": 40, "top_p": 0.9, "seed": 42, "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

## Updates and diagnostics

```bash
./install.sh --check --profile auto   # preflight, no downloads or installation
~/.local/bin/nosia-nano doctor        # check an installed engine without loading the GPU
~/.local/bin/nosia-nano doctor --verify  # also read and hash all seven model files
~/.local/bin/nosia-nano budget        # full-occupancy estimate in bytes, as JSON
journalctl --user -u nosia-nano.service  # user service logs
./install.sh --update                 # from the new trusted source or binary release
```

`--update` validates the replacement before switching the installed files.
It keeps the model directory, CUDA location, resolved profile and session count.
If a legacy install lacks a saved profile, use `--update --profile 270k`
or `--update --profile 512k`. An explicit `--model-dir` or `MODEL_DIR`
changes the model location. A 270K archive can update a 512K installation
only if you explicitly choose the smaller profile. Archive updates also
restart an active user service. Restart foreground servers yourself.

Automatic selection reads `MemAvailable` from Linux, allowing 72 GiB for
engine, model and headroom plus 7 GiB per 512K session or 4 GiB per 270K
session. From source, 100 GiB available selects 512K × 4. Otherwise, or with
the binary archive, it tries 270K × 8 down to × 2 (80 GiB minimum).
`NANO_SESSIONS=8 ./install.sh --profile auto` requires eight sessions.
Set `NANO_SESSIONS` at launch to override the stored count for that run.
This conservative full-occupancy estimate includes lazy allocations. The
engine checks available memory again on load. After installation, `doctor`
uses the native memory calculation from `budget --gib`. It includes fixed
allocations, per-session state, full K/V and DSA storage, and a 4 GiB
margin. The budget is an estimate based on checkpoint headers and compiled
buffer sizes. It requires no GPU allocation and depends on `NANO_SESSIONS`
and `NANO_PREFIX_POLICY`. The raw binary in a container accepts `/model budget`.

Diagnostics return nonzero for missing prerequisites, model files or headroom.
On an occupied Spark, a memory warning describes the capacity for **another**
server. Check `nvidia-smi` and the existing server's `/ready` endpoint before
starting anything. Explicit installation and ordinary updates work while a
server is running. Neither diagnostic sends network requests or reads API keys.

## Native requirements

| Installation | Required software |
|---|---|
| All | Linux AArch64, GB10 (SM121, 128 GB unified memory), NVIDIA driver supporting CUDA 13, `nvidia-smi`, CUDA 13 runtime, cuBLAS and cuBLASLt 13, Bash, GNU coreutils, `flock`, `ldd` and `cmp` (diffutils) for prefix checks. Use `curl` for downloads. |
| Binary archive | glibc 2.38+ and libstdc++. No compiler required. |
| Source or Git | CUDA Toolkit 13 with `nvcc`, CUB and cuRAND headers, compatible `g++`, Rust 1.88+ with Cargo, access to crates.io or pre-cached crates. |
| User service | A running systemd user manager (`systemctl --user`), `ss` (iproute2) and `curl`. The standalone installer and `nosia-nano update` also need GNU tar and gzip. |

Tested with CUDA 13.0, driver 580.196.07, glibc 2.39 and Rust 1.100.
Set `CUDA_HOME` if the toolkit is outside `/usr/local/cuda`. Leave at least
65 GB free for a new model download. Stop other large GPU workloads before
loading the model. The context limit applies per request; available memory
limits how many long conversations can run together.

## Installation options

Download `SHA256SUMS` and your chosen file from the same
[GitHub release](https://github.com/dilolabs/nosia-nano/releases/latest).
Run `sha256sum --strict --ignore-missing -c SHA256SUMS` in that directory
and confirm the file passed before using it.

- `install.sh` — review the standalone script and run `bash install.sh` to
  install the latest user service.
- `nosia-nano-<version>-linux-aarch64.tar.gz` — prebuilt 270K engine for GB10.
- `nosia-nano-<version>-source.tar.gz` — all three build profiles and Docker Compose.

From a checkout or extracted archive, use `./install.sh --service` for a new
service or `./install.sh --update --service` to convert a foreground install.
The installer checks the GPU and libraries, verifies or builds the engine,
and reads the whole checkpoint to verify [model.sha256](model.sha256).

The full installer in a checkout or archive supports these options:

```bash
./install.sh --help
./install.sh --download                         # noninteractive opt-in
./install.sh --offline --model-dir /data/nano   # local checkpoint only
./install.sh --prefix "$HOME/apps/nano"          # custom destination
./install.sh --uninstall                         # keep models, configuration and keys
```

The default prefix is `~/.local`. Repeat a custom `--prefix` for archive
updates and removal. Files live in `lib/nosia-nano/` under the prefix.
Add `bin/` under that prefix to `PATH` to run `nosia-nano` by name.
Service prefixes allow ASCII letters, digits, spaces and `/._+-`.
Service installs and updates require real `bin/` and `lib/` directories.

The checkpoint revision is
[`9cd610c3f4de49ebdaed5ca745acee74757713d6`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6).
`--model-dir` or `MODEL_DIR` selects a directory with the seven files in the
manifest. Otherwise the installer checks `HF_HUB_CACHE`, or `HF_HOME/hub`
(normally `~/.cache/huggingface/hub`), then its own cache under
`${XDG_CACHE_HOME:-$HOME/.cache}/nosia-nano/<revision>`. Downloaded files
are kept in that separate cache. Keep the chosen model directory in place.
For offline source installation, run `cargo fetch --locked` while connected
on the build machine first.

## Docker Compose

Use `compose.yaml` and `model.sha256` on a Linux ARM64 Spark with a CUDA 13
compatible host driver, NVIDIA Container Toolkit, Docker and Compose 2.30+
(`gpus: all`). Compose defaults to `ghcr.io/dilolabs/nosia-nano:10.1.0-512k`
from GitHub Container Registry. For the 270K image, set `NANO_PROFILE=270k`
in `.env` before pulling and starting the service.

Review the [model license](MODEL-LICENSE.md) and obtain the checkpoint
separately. Stop any running native server before loading a container;
the two copies will not fit on one Spark.

```bash
# Point to the directory containing params.json and the four shards.
export MODEL_DIR="$HOME/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6"
manifest="$PWD/model.sha256"
(cd "$MODEL_DIR" && sha256sum --strict -c "$manifest")

# One time only. Never commit the key or put it in a build argument.
mkdir -p -m 700 "$HOME/.config/nosia-nano"
(umask 077; set -C; openssl rand -hex 32 > "$HOME/.config/nosia-nano/api-key")
export NANO_UID="$(id -u)" NANO_GID="$(id -g)"

docker compose pull nano
docker compose up -d --no-build --wait --wait-timeout 240
docker compose ps
curl -fsS http://127.0.0.1:8888/health
printf 'Authorization: Bearer %s\n' "$(cat "$HOME/.config/nosia-nano/api-key")" |
  curl -fsS -H @- http://127.0.0.1:8888/v1/models
```

By default Compose publishes **127.0.0.1:8888** and runs the **512K** image
with four sessions. The **270K** image defaults to eight sessions.
Keep `NANO_PROFILE`, `MODEL_DIR`, `NANO_UID` and `NANO_GID` in a local `.env`
for persistent configuration. `NANO_PORT` changes the host port. Use a
non-root UID that can read the key and all model files. The seven model
files and `NANO_API_KEY_FILE` (default `~/.config/nosia-nano/api-key`) are
individual read-only bind mounts. Docker resolves snapshot symlinks on the
host. Recreate the container after replacing any of the mounted files.

For a **trusted LAN only**, add the following to `.env`, using the actual
server IPv4 address, then repeat the `docker compose up` command above:

```dotenv
COMPOSE_FILE=compose.yaml:compose.lan.yaml
NANO_LAN_IP=192.0.2.10
```

This keeps the loopback port and adds the LAN port. Inside the container
the engine listens on `0.0.0.0:8888`. Docker publishes the ports directly;
no systemd relay is needed. HTTP exposes the Bearer key and conversations
in cleartext. Prefer loopback plus `ssh -N -L 18888:127.0.0.1:8888 user@spark`
and `http://127.0.0.1:18888/v1` on untrusted networks, or terminate TLS
before the API. Do not expose this service directly to the Internet.

### Local Docker builds

Compose appends `-<profile>` to `NANO_IMAGE_PREFIX`. To build from source
with BuildKit, set `NANO_IMAGE_PREFIX=nosia-nano:local` in `.env` and replace
`docker compose pull nano` with `docker compose build nano`. This keeps
local builds separate from pulled images. The multi-stage build pins Rust
and CUDA by digest, downloads crates from the lock file and compiles offline.
The final image includes the CUDA runtime, cuBLAS, cuBLASLt, the engine and
notices. No host Rust or CUDA compiler is required.

### Revision-tagged Docker images

From a clean Git checkout on ARM64, build both stable profiles with
`bash scripts/docker-images.sh`, or append `270k` or `512k` for just one.
The script uses committed sources, adds the Git revision as an OCI label
and loads the images locally. It leaves running services alone. To start
one of these images with your existing model and key:

```bash
export NANO_IMAGE_PREFIX="$(bash scripts/docker-images.sh --print)"
export NANO_PROFILE=512k
docker compose config --images
docker compose up -d --no-build --pull never --wait --wait-timeout 240
```

Local tags follow `ghcr.io/dilolabs/nosia-nano:<version>-<12-character-revision>-<profile>`.
Keep the same prefix for subsequent starts. The manual **ARM64 image checks**
workflow only tests and builds images on the runner. No registry access is
required to start a locally built image. Supply the checkpoint and key separately.

`docker compose logs -f nano` shows load time and session count. The public
`GET /health` checks HTTP liveness after model load; it does not generate
tokens. `restart: unless-stopped` restarts the container on process exit
or daemon restart. An unhealthy status alone does not restart it.
`docker compose down` stops and removes the service but keeps the weights,
key and built images. Then use the native commands above to switch back.

### 512K context

From a source archive or Git checkout, install the long-context build in a
separate prefix. Stop the standard server before starting this one.

```bash
./install.sh --long-context --prefix "$HOME/apps/nano-512k"
NANO_SESSIONS=4 "$HOME/apps/nano-512k/bin/nosia-nano" serve
```

The long-context server reserves all configured GPU caches at startup.
`NANO_SESSIONS` accepts 2, 3 or 4 (default 4). Each cache uses 5.625 GiB
for K/V and DSA keys, plus recurrent state and snapshots. Four caches
use 22.5 GiB for K/V and keys alone. If startup reports insufficient
memory, lower `NANO_SESSIONS` and retry. The standard build keeps its
original on-demand allocation and accepts 2 to 8 sessions (default 8).

`GET /v1/models` reports the active `max_model_len`. The limit includes the
prompt, chat template, tool definitions and requested output. For example,
reserving 8,192 output tokens leaves 516,096 input tokens in the 512K build.
HTTP requests are limited to 16 MiB by default. For large inputs use HTTP or
`batch` with token IDs; CLI text prompts are limited to 64 KiB.

### Experimental 1M context

The `paged-context` build permits 1,048,576 tokens including output, with
`NANO_SESSIONS=1` or `2` (default 2). It needs a GB10 driver with CUDA virtual
memory management. The 1M profile is not published on GHCR. Build it with
`cargo build --release --frozen --features paged-context`, separately from
`long-context`, or build a local Docker image:

```bash
export NANO_IMAGE_PREFIX=nosia-nano:local
NANO_PROFILE=1m-experimental docker compose build nano
MODEL_DIR="$MODEL_DIR" bash tests/paged.sh
```

The smoke test checks Compose, inspects the local checkpoint metadata and
rejects three sessions before loading weights. It leaves the running API
alone. See [the qualification protocol](BENCHMARK.md#80-experimental-context)
before running inference. Keep production on a previously qualified build.

Each session reserves a fixed 11.25 GiB virtual address range. K/V and DSA
storage grows in blocks of 8,192 positions on the GB10. At idle, Nano frees
complete blocks beyond the saved prompt. The startup check still budgets for
full occupancy. `inspect` prints a JSON estimate for each session count.
Other processes may allocate memory later, so admission cannot guarantee
that every future allocation will succeed.

If a failed request leaves unusable mappings, Nano resets that session.
Failed cleanup is retried once before retiring the slot. When all sessions
are retired, `/ready` and generation return HTTP 503. Check the memory and
driver logs before restarting the experimental server.

## CLI and API

```bash
nosia-nano --version
nosia-nano inspect
nosia-nano encode 'Bonjour'
nosia-nano generate 'Explain prefix caching in two sentences.' 512
printf '%s\n' '{"prompt":"Write a haiku about rain.","max_tokens":512,"temperature":0.7,"top_k":40,"top_p":0.9,"seed":42}' | nosia-nano batch
nosia-nano serve
```

`generate` loads the model for one prompt. `batch` keeps it loaded and reads
one JSON request per line with `prompt` or `ids` and `max_tokens`. The
launcher defaults to `NANO_MODE=fp4`. The output limit includes reasoning
tokens. Increase it if generation ends during reasoning.

The HTTP server exposes `GET /v1/models`, `POST /tokenize`,
`POST /v1/completions`, `POST /v1/chat/completions` and `POST /v1/responses`. It implements a
subset of the OpenAI API, with [up to four choices](#multiple-choices).
Pass `stream: true` for SSE. Use distinct `cache_salt` values to isolate
prefix reuse. Send the headers and body within 30 seconds; long generations
can continue beyond this deadline.

Set `NANO_SERVED_NAME` to report another model name in `/v1/models` and in
replies, for clients with a fixed model name. Requests can use this name or
`mistralai/NemoChonk-Nano-95B-A7B-Preview`; any other name is rejected. Use
printable ASCII characters without spaces. Leave it unset for the benchmark
clients in `tests/`, which expect the default name in replies.

### Anthropic Messages

Nano natively supports two local Anthropic routes: `POST /v1/messages` and
`POST /v1/messages/count_tokens`. Use these exact paths without a query
string or trailing slash. Both require `Content-Type: application/json` and
`anthropic-version: 2026-10-21` or `anthropic-version: 2023-06-01`.

This example requires a Nano build with Messages support; the default Compose
image predates this feature (see [Local Docker builds](#local-docker-builds)).

Point the Python SDK's `base_url` at the server root (omit `/v1`) and use
the Nano model ID below. Send only your local Nano inference key, either as
`x-api-key: <key>` or `Authorization: Bearer <key>`. Never send a cloud key.
Unset `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` before running this
example (tested with `anthropic==2.25.0` and `0.75.0`). On a deliberately
keyless loopback server, replace the key file read with `key = "local"`;
the SDK needs a nonempty key.

```python
from pathlib import Path
from anthropic import Anthropic

key = Path("~/.config/nosia-nano/api-key").expanduser().read_text().strip()
prompt = {
    "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "messages": [{"role": "user", "content": "Explain prefix caching in one sentence."}],
}
with Anthropic(base_url="http://127.0.0.1:8888", api_key=key) as nano:
    print(nano.messages.count_tokens(**prompt).input_tokens)
    with nano.messages.stream(**prompt, max_tokens=512) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
        print("\nStop:", stream.get_final_message().stop_reason)
```

For a single JSON reply, call `nano.messages.create(**prompt, max_tokens=512)`.

**Supported inputs.** Both routes take `model` and `messages`, plus optional
`system`, `tools` and `tool_choice`. Start and end the history with `user`.
Use strings or text blocks for the top-level system prompt and user/assistant
text. User messages can include up to four inline base64 `image` blocks per
request by default (still PNG, JPEG or WebP). The [image limits](#image-attachments)
are 16,384 pixels per side, 16 megapixels per image and 32 megapixels total.
The 16 MiB body limit includes base64 and history. `NANO_MAX_IMAGES` raises
the count and the totals.

**Token counts.** `count_tokens` takes only those prompt fields and skips
generation. Its `input_tokens` and the reply's `usage.input_tokens` count
the full Tekken prompt, including the template, selected tools and image
positions, even on cache hits. Nano uses low reasoning effort. Hidden
reasoning and control tokens count toward `usage.output_tokens` and `max_tokens`.

**Generation.** Supply a positive integer `max_tokens` that fits alongside
the input in the active context. Both versions accept `stream: true` for SSE
and `stop_sequences` (up to four strings, 1–256 UTF-8 bytes each). Only
`2023-06-01` accepts `temperature` and `top_p` (0–1) and `top_k` (1–262,144).

Normal completion gives `stop_reason: "end_turn"`. A stop string can match
in text or hidden reasoning. Nano omits it from text, sets `stop_reason` to
`"stop_sequence"` and returns the exact match in `stop_sequence`. On
`stop_reason: "max_tokens"`, retry the original prompt with a larger budget.
Both cutoffs suppress all tool calls and can leave `content` empty.

**Client tools.** Give each custom tool a unique name and an object
`input_schema`. Set `tool_choice.type` to `auto` (default), `none`, `any`
or `tool` with a `name`. A named choice allows one call. For `auto` or `any`,
set `disable_parallel_tool_use: true` inside the choice to limit calls to one.
Nano checks tool names and JSON objects. `any`, named choices and enabled
`strict: true` tools enforce [schema constraints](#structured-output) and
disallow stop strings. Constrained turns allow up to 32 tools, 64 KiB of
combined schemas and 32 calls.

Text streams as generated. Nano withholds all `tool_use` blocks until it
validates the whole turn, then sends one `input_json_delta` per call in SSE.
Only the client runs tools. Wait for `stop_reason: "tool_use"` and, for SSE,
the closing `message_stop`. Check permissions and arguments before execution.
Replay the assistant content, then start the next user turn with one text
`tool_result` per call. Match `tool_use_id` to the call's ID. Set `is_error: true`
for a failed tool. Nano rejects tool input numbers that would lose precision
in a reply or on replay.

**Unsupported.** Nano rejects `anthropic-beta`, `thinking`, `cache_control`,
`cache_salt`, `output_config`, `metadata`, `service_tier`, citations,
documents, remote images, server tools and unknown fields.

### Image attachments

Attach still PNG, JPEG or WebP images to user messages. Send the bytes inline;
the server never fetches a URL or reads a client path. This example uses the
same local key as the Compose service:

```python
import base64, json, urllib.request
from pathlib import Path

url = "data:image/png;base64," + base64.b64encode(Path("screen.png").read_bytes()).decode()
parts = [{"type": "image_url", "image_url": {"url": url}},
         {"type": "text", "text": "Which error is visible in this screenshot?"}]
body = {"messages": [{"role": "user", "content": parts}], "reasoning_effort": "low"}
key = Path("~/.config/nosia-nano/api-key").expanduser().read_text().strip()
req = urllib.request.Request("http://127.0.0.1:8888/v1/chat/completions",
    json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + key})
with urllib.request.urlopen(req) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
```

For `/v1/responses`, use `{"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,…"},{"type":"input_text","text":"Describe the image."}]}]}`.
Omit `detail` or set it to `auto`. Both APIs support streaming, tools and
structured text output. The OpenCode example enables attaching images to `nosia/nano`.

The 16 MiB request limit includes base64 and message history. Up to four
attachments are accepted per request, each at most 16 million pixels and
16,384 pixels per side, with 32 million pixels in total. The encoder scales
the longest side to at most 1,540 pixels and rounds each side up to a multiple
of 28. Each image consumes at most 3,080 prompt tokens including separators.
`/tokenize` returns positional markers. They carry no pixels: send the original
attachments on subsequent turns. To reuse a cached prefix, resend the same
image bytes in the same order and positions. Changing an image invalidates
checkpoints that include any part of it. Earlier checkpoints remain usable.
For multi-frame archives such as `omp` snapcompact, each frame counts toward
the image limit, including on cache hits.

Agents that resend earlier screenshots can need more. Set `NANO_MAX_IMAGES`
from 4 to 256. Above 4, the total pixel limit no longer applies (the limits per
image do), the request limit grows to 3 MiB per allowed image and the cap on
normalized inputs to 28 MiB per allowed image, if larger than the defaults.
An image that the server has seen before is hashed but not decoded again while
the prompt cache covers it. Encoding an uncached 1080p screenshot takes about
2.1 s on the GPU, or 0.67 s with `NANO_GB10_VISION=1`. Other sessions
generate between two uncached images; only those of a request's first block are
encoded without a pause. Projected rows need up to 18 MiB more per image of
the current block.

The first image loads the checkpoint's 3.11 GiB BF16 vision encoder on the GPU
thread. Its weights stay resident until shutdown. In addition to the text
budget, allow 3.49 GiB for these weights, cuBLAS workspace and encoder scratch,
plus memory for decoded images, projected rows and CUDA runtime overhead. Image
decoding is serialized and normalized inputs are capped at 512 MiB
in total by default.
Low memory can cause an image request to fail. The first load and image
processing can delay other sessions on the same GPU.

For the numeric test with a local checkpoint, follow the commands in
`tests/vision_reference.py` (NumPy, CUDA 13). For the end-to-end checks, set
`NANO_BASE_URL` (including `/v1`) and `NANO_API_KEY_FILE` for a private server
and run `python3 -B tests/vision.py --live` with Pillow 13 installed.

### Structured output

Use `response_format: {"type":"json_object"}` to require a JSON object,
or supply a schema for a more specific contract. This example uses a
loopback server with the default native settings:

```bash
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages":[{"role":"user","content":"Where is the Louvre? Return a city and country."}],
    "response_format":{"type":"json_schema","json_schema":{
      "name":"location","strict":true,
      "schema":{"type":"object","properties":{
        "city":{"type":"string"},"country":{"type":"string"}
      },"required":["city","country"],"additionalProperties":false}
    }},
    "max_tokens":128
  }'
```

For each generation step, Rust computes the legal continuations from the
Tekken token bytes. CUDA applies this mask before selecting the next token.
Even a `logit_bias` of +100 cannot override an exclusion. The engine validates
the completed JSON independently. The same mechanism applies to both
completion endpoints and `batch`. Unsupported constraints fail explicitly.
Do not combine a grammar with `stop`, `ignore_eos: true`, `echo: true` or
`min_tokens > 0`.

With tools and `tool_choice: "auto"`, each turn is either tool calls or a JSON
response matching `response_format`, optionally after reasoning. Free text is
not allowed in either case. `required` or a named tool still forces a call.

For chat requests, the server also shows a `json_schema` to the model, in a
system block before the first user message. It counts as prompt tokens. The
constraint alone does not tell the model which fields to plan for. Text
completions, `batch` and `json_object` prompts are not changed: describe the
expected JSON in the prompt.

The supported JSON Schema subset includes types, properties, required
fields, `additionalProperties`, arrays, `enum`, `const`, numeric bounds
and local `$defs` references. Use draft 2020-12. Unknown keywords,
external or recursive references, `oneOf` and `uniqueItems` are rejected.
Schema limits include 64 KiB, 16 levels, a 512-node complexity budget and
128 properties per object. Numeric constraints must survive conversion to
double precision and have absolute value below 2⁵³. Each generated JSON
value is limited to 65,536 tokens and 1 MiB. A parser limit or failed
final check returns an error.

Only consume the output after `finish_reason: "stop"` or a completed
Responses event. Stream fragments are provisional. A token limit can still
interrupt a JSON value (`length` or `incomplete`); increase the budget
and retry. Schema validation checks structure and values. Verify facts separately.

### Stateless Responses

```bash
curl -N http://127.0.0.1:8888/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"input":"Give me a JSON object with the name of a planet.",
       "text":{"format":{"type":"json_object"}},
       "stream":true,"max_output_tokens":128,"store":false}'
```

Use an `input` string or send the conversation as an array, including
`function_call` and `function_call_output` items linked by `call_id`.
Pass `instructions` separately. Define function names, parameters and
`strict` directly on each function tool. For a schema put `type`,
`name`, `schema` and `strict` under `text.format`. The service rejects
`store: true` and `previous_response_id`; keep conversation history on
the client. SSE uses named events such as `response.output_text.delta`
and ends with `response.completed`, `response.incomplete` or `response.failed`.

### Prefix reuse

The scheduler checks the client, `cache_salt`, prompt token IDs and each
image's position and SHA-256 digest before reusing a prefix. It keeps up to
four intermediate recurrent checkpoints in addition to the final window and
exact prompt. Long prefills distribute these checkpoints across the prompt
at prefill boundaries. Reusing an active session copies the
verified prefix to another slot so the continuations can diverge.
The additional snapshot storage is about 125 MiB per allocated slot.
Inspect `usage.prompt_tokens_details.cached_tokens` to see
the matched length. A new salt forces a cold request. Prompt scoring also
requires a fresh prefill. The cache holds model state; generation controls,
parser state and random draws are specific to each request.

An exact replay or a continuation can reuse the entire saved prompt, even
when it ends inside a 2,048-token window. For example, appending three tokens
to a cached 883-token prompt reports `cached_tokens: 883` and prefills only
the three new tokens. If an edit changes an earlier token, reuse falls back
to the longest matching saved window boundary or zero if none matches.

New images are decoded on receipt. The server remembers the digest and size of
the last 4,096 images: when one is sent again, it is decoded only if the
encoder needs it. The vision encoder skips fully cached images and reprocesses
a partly cached image to supply the remaining patches. The prefix cache retains
neither source files nor decoded pixels.

### Temperature and seeds

Both completion routes and the `batch` CLI accept `temperature` from 0 to 2.
Omit it or use `0` for greedy decoding. Set a positive temperature to sample
on the GPU. You can apply the filters independently or combine them:

1. `top_k` keeps the K highest-scoring eligible tokens. Use an integer from
   1 to 262,144. Omit it or use `0` or `-1` to disable the limit.
2. `min_p` (0–1, default 0) removes tokens with probability below
   `min_p` times the leading probability after temperature scaling.
3. `top_p` keeps the shortest prefix of those tokens whose cumulative
   probability reaches P, after temperature scaling and normalization.
   The token crossing the threshold stays eligible. Use a value from 0 to 1:
   `0` keeps one token, and `1` or omission disables this filter.

For example, `temperature: 0.7`, `top_k: 40` and `top_p: 0.9` sample from
the smallest group accounting for at least 90% of the probability among
the 40 leading tokens. Lower token IDs break score ties. With all filters
disabled, the sampler uses the full vocabulary. Valid filters have no effect
at temperature zero. Out-of-range values return HTTP 400.

Add a signed 64-bit integer `seed` to replay the same draws with the same
prompt and settings. Without a seed, each sampled request gets fresh
randomness, including on a prefix cache hit. Reproducibility across different
builds, hardware or floating-point kernels is not guaranteed.

The FP4 engine uses its existing output scores, including BF16 rescoring of
the leading candidates. Gumbel-max sampling leaves those scores intact.
MTP still proposes tokens greedily and accepts each one only if it matches
the sampled target token. Higher temperatures can reduce MTP acceptance
and throughput.

### Penalties and token scores

The following adjustments apply before temperature and filtering, including
in greedy mode:

| Parameter | Effect |
|---|---|
| `repetition_penalty` | For tokens present in the prompt or output, divide positive logits by the factor and multiply negative logits by it. Range `1e-6`–`1e6`, default `1`. |
| `frequency_penalty` | Subtract the penalty times the generated count. Range `-2`–`2`, default `0`. |
| `presence_penalty` | Subtract the penalty once for any token already generated. Range `-2`–`2`, default `0`. |
| `logit_bias` | Add a bias from `-100` to `100` to a token score, e.g. `{"1234":-5}`. Keys are decimal Tekken IDs `0`–`262143`. |

For chat use `logprobs: true` with optional `top_logprobs: 0`–`20`.
For text completions and `batch`, set `logprobs` to an integer from 0 to
20. Scores are natural log probabilities after penalties, biases, grammar
and EOS masking, before temperature and probability filters. Chat reports
visible content tokens and their bytes. Text completions report tokens,
character offsets, scores and alternatives. Partial UTF-8 tokens use a
hexadecimal label such as `bytes:[80]` to keep distinct alternatives.
When scores are buffered (`batch`, Responses or non-streaming requests),
the output limit times one plus the alternative count must fit within
262,144 records. `echo: true` also scores the
prompt, with a null score at position zero and no prompt alternatives.
Prompt scoring requires non-streaming text completions. Omit stop strings
when requesting token scores.

By default, grammars, active penalties, bias, active `min_p` and generated logprobs use
one target step per token. `NANO_FAST_MIN_P=1` lifts this for `min_p`. Mixed
batches also advance one token at a time while such a request is decoding. Ordinary FP4 requests, including standard
automatic tools, keep speculative decoding when the batch allows it.

For [sparkDash DecodeBench](BENCHMARK.md#722--filtered-sampling), select
**Prose**, **Temperature 0.7** and **Thinking on**. Choose ×1 or ×2 for one or
two simultaneous requests. Each request still uses `n: 1`. The tested
collector fixes `top_p` at `1`. To try both filters, use the
[quick start request](#quick-start).

### Multiple choices

Chat Completions and Completions accept `n` from 1 to the smaller of 4 and
the configured session count. Choice zero uses the original seed. Each
subsequent choice adds `0x9e3779b97f4a7c15` modulo 2⁶⁴. Greedy choices can
be identical. Each choice has independent grammar, sampling and stop state.
Responses remains stateless with a single output.

The server reserves quota and queues all choices together. The scheduler
assigns GPU sessions as they become available. Each choice consumes one request and its
full prompt plus output limit in a scoped client's budget. The sum of the
output limits must fit one context. Echo and prompt scoring count the input
length for every choice toward this bound. Buffered logprob limits apply
to all alternatives combined. A disconnect cancels all remaining choices.

Buffered results are ordered by index. For SSE, group deltas by `index`;
each choice emits one finish reason. With `stream_options.include_usage`
the server sends one final usage event before `[DONE]`. Usage counts the
prompt once and sums all outputs and reasoning. The common cached count
excludes reuse between choices in the same request. Prometheus measures
each scheduled choice independently.

### Agent performance options

The following variables are read at startup and passed through by Compose.
The default settings preserve the 7.3 selection algorithms. Compare one
change at a time on the same machine before using it for inference.

| Variable | Default | Effect |
|---|---|---|
| `NANO_GRAMMAR_CACHE_MIB` | `0` | Set a budget from 1 to 256 MiB for up to 32 compiled schemas per tokenizer. Zero disables reuse. |
| `NANO_CONSTRAINED_MTP` | `0` | Set `1` for two-row verification of constrained requests in the server. |
| `NANO_SPLIT_MTP` | `0` | Experimental: verify up to eight eligible sessions in two groups. Separate one-token tails and other ineligible rows. |
| `NANO_GROUP_PREFILL` | `0` | Experimental, 270K only: share projections across queued cold text prompts totalling at most 2048 tokens. |
| `NANO_WIDE_MTP` | `0` | Experimental, 270K only: try a single 16-row verifier for eight eligible sessions. Incompatible with `NANO_SPLIT_MTP=1`. |
| `NANO_SPARSE_DRAFT` | `0` | Experimental: score up to 256 permitted IDs for the draft, including rare tokens. Requires `NANO_CONSTRAINED_MTP=1`. |
| `NANO_PARTIAL_TOP_K` | `0` | Set `1` for exact hierarchical selection in advanced sampling with `top_k` from 1 to 64. Draws without logprobs visit only the ranked prefix after validating all scores. |
| `NANO_FAST_TOP_K` | `0` | Set `1` for hierarchical selection on ordinary filtered sampling, including MTP. If any filtered row has `top_k` outside 1–64, the entire batch uses the full sort. |
| `NANO_FAST_MIN_P` | `0` | Set `1` to apply `min_p` in the ordinary sampler, which keeps speculative decoding. Requests that also use a grammar, penalties or bias still take one target step per token. Exported as `nosia_fast_min_p_enabled`. |
| `NANO_MAX_IMAGES` | `4` | Images per request, from 4 to 256. Also raises the request size and image memory limits, see [image attachments](#image-attachments). Exported as `nosia_max_images`. |
| `NANO_Q8_DECODE` | `0` | Closer to the checkpoint, slower. `1` decodes the feed-forward layers, the mixer gate and output projections and the attention query and output projections with 8-bit instead of INT4 weights. `all` adds the mixer Q/K/V. The routed experts always keep their FP4 weights. The INT4 groups are exported as the bit mask `nosia_decode_int4_groups`. |
| `NANO_PRECISE_PREFILL` | `0` | Set `1` to read prompts closer to the checkpoint on the fast prefill path: FFN, attention, mixer gate and output projections use BF16 and the first expert projection takes FP8 inputs. Mixer Q/K/V and the second expert projection stay FP4. A cold 32K prompt takes about 35% longer than with FP4 on GB10. Incompatible with `NANO_GROUP_PREFILL=1`. Exported as `nosia_precise_prefill_enabled`. |
| `NANO_FUSED_PREFILL` | `0` | Set `1` to pack the next FP4 projection in the residual normalization kernel. Retains the rounded BF16 input for the side projections that need it. |
| `NANO_NATIVE_EXPERT` | `0` | Use native E2M1 pair conversion for the routed decode projections and fuse the first projection with its activation. Applies to target and MTP draft rows. |
| `NANO_GB10_KERNELS` | `0` | Test alternative expert routing, shared BF16 weight loads, paired MXFP8 conversion and double-buffered sparse attention. Exported as `nosia_gb10_kernels_enabled`. |
| `NANO_SHARED_INT4` | `0` | Test two output rows per warp for the two INT4 projections of the shared feed-forward network at decode batch sizes 3–8. Exported as `nosia_shared_int4_enabled`. |
| `NANO_GB10_PIPELINE` | `0` | Test register-cached DSA selection, shared queries in short sparse attention, fused MXFP8/Q8 inputs and parallel suffix search. Exported as `nosia_gb10_pipeline_enabled`. |
| `NANO_GB10_FUSION` | `0` | Test fused mixer gate and latent normalization, parallel expert grouping and paired shortcut reads. Exported as `nosia_gb10_fusion_enabled`. |
| `NANO_GB10_PROJECTIONS` | `0` | Group compressed mixer projections and rescore head candidates. Exported as `nosia_gb10_projections_enabled`. |
| `NANO_GB10_FIRST_PAIR` | `0` | Join the first two full prefill windows. With GB10 fusion on 270K, eligible cold text requests can group four windows at a time. Exported as `nosia_gb10_first_pair_enabled`. |
| `NANO_GB10_DECODE_ATTENTION` | `0` | Limit the query grid and tune value loads for target and draft decode attention. Exported as `nosia_gb10_decode_attention_enabled`. |
| `NANO_GB10_SPARSE_W2` | `0` | Skip zero activations in the second routed expert projection of decode, using a column-major copy of its weights. The copy takes about 23 GiB. Requires `NANO_NATIVE_EXPERT=1`. Exported as `nosia_gb10_sparse_w2_enabled`. |
| `NANO_GB10_VISION` | `0` | Compute the attention of the vision encoder in one kernel that keeps the scores in registers. A 1080p screenshot takes about 0.67 s instead of 2.1 s on GB10. The sums are rounded in another order, so answers about images can differ slightly; the distance to an unrounded reference is the same. Exported as `nosia_gb10_vision_enabled`. |
| `NANO_PARALLEL_MASKS` | `0` | Set `1` to prepare masks concurrently for two or more decoding grammars. Thread overhead can outweigh the saving. |
| `NANO_PREFIX_POLICY` | `adaptive` | `last` retains only the aligned and exact endpoints (two banks). Experimental `tail` uses six banks and favors late edits. |

The grammar cache uses the complete serialized schema as its key, including
property order. Schemas can contain private literals; leave the cache off
when these must disappear after each request. The budget limits estimated
retained cost. It includes a parser and validator allowance, expanded nodes,
regex limits and lexer tables. Live parser copies, concurrent compilations,
allocator overhead and shared tokenizer state also contribute to RSS.
Each request owns its lexer, generated bytes, counts and random cursor.

Constrained MTP requires one to four sessions per verification group, at least one grammar and
at least two tokens remaining for every row. Each advanced row must have a
grammar without active history penalties or generated logprobs. Other
combinations use the reference path. The second row is sampled only after
the first masked target matches the proposal and is not EOS. The server
commits the chosen prefix before publishing either token. Ordinary tools
in automatic mode continue to use normal MTP unless strict mode is requested.

With `NANO_SPLIT_MTP=1`, eligible groups of 5–8 are split into 3+2, 3+3,
4+3 or 4+4. The scheduler completes selection and commit for each group
before reusing the eight target rows. Ineligible requests advance together
first. Constrained requests still require `NANO_CONSTRAINED_MTP=1` to pair.
Check `nosia_split_mtp_enabled` and the draft and acceptance counters in
authenticated metrics. An extra model pass can cost more than the accepted
tokens save. Compare throughput, first-token latency and visible text on
the same prompts before enabling this in a deployment.

`NANO_GROUP_PREFILL=1` accepts only ordinary greedy requests, in scheduler
order, with no delay to fill the batch. Images, scoring, constraints,
sampling and cache hits use individual prefill. The group shares FP4 packing
and routed expert projections. Dense FP4 and BF16 projections keep each
prompt's matrix dimensions to preserve reduction order. Each prompt has
separate recurrent state, attention, draft history, prefix checkpoints and
output selection.

`NANO_WIDE_MTP=1` requires eight ordinary greedy text sessions with two
target positions left inside each dense window and at least two tokens
remaining. The scheduler times eight ordinary steps and eight speculative
steps on the same batch, excluding the first call of each shape for graph
capture. It compares elapsed time per committed token, including corrections.
On a tie or loss it returns to ordinary decoding for eight steps. If the
previous speculative window beats this fresh baseline, speculation resumes.
After a confirmed loss, two consecutive eight-step ordinary windows must
both exceed the last speculative cost per token before another trial.
If the losing window accepted no proposals, speculation stays off for the
batch. While winning it checks every eight speculative steps. A departing
session resets the trial. Smaller groups keep the existing decoding policy.
The 270K binary reserves the extra verification
scratch even with the flag off. The number of sessions stays at eight.

Authenticated metrics expose `nosia_group_prefill_enabled` and
`nosia_wide_mtp_enabled`. Check `nosia_group_prefill_batches_total` and
`nosia_wide_mtp_steps_total` for actual use. In the [270K qualification](BENCHMARK.md#eight-client-qualification-af1e4e0),
the two options together reached 206.032 aggregate tokens/s at eight
clients, with a median time to first token of 0.513 s. In a separate test
with all eight jobs already queued, grouping increased the wait for the
first two clients. Both options remain off by default.

The sparse draft scores just the current grammar's candidates with the Q8
draft classifier, using the target's position, seed and vocabulary IDs for
sampling. This proposal omits the suffix bonus and probability cutoffs.
The target applies all requested filters and checks all logits. Plain rows,
larger masks, empty masks after the minimum-length rule, and active logit
bias use the original proposal. The draft never consumes a grammar token.
For mask cardinalities, use `NANO_SCHEMA_REPORT=ref.json TEKKEN_JSON=... cargo
test --locked replay_schema_masks -- --ignored --nocapture` with a completed
`tests/performance.py` report. The test re-encodes the JSON bytes with Tekken;
several sequences of vocabulary IDs can represent the same bytes.

### Authentication

The native server defaults to loopback. `NANO_BIND` accepts an IPv4
address. All non-loopback binds require a key file. Setting `NANO_API_KEY_FILE`
also enables authentication on loopback. Use one random key of 32–256
printable ASCII characters without spaces. The server reads it once
at startup. All API requests except `GET /health` and `GET /ready` require
a key when enabled. Use `Authorization: Bearer <key>`. The two
[Messages routes](#anthropic-messages) also accept `x-api-key: <key>` in
its place. Example for a trusted LAN:

```bash
# Replace the example address with the Spark's LAN address.
NANO_BIND=192.0.2.10 NANO_API_KEY_FILE="$HOME/.config/nosia-nano/api-key" \
  nosia-nano serve 8888
```

#### Shared access and rotation

For separate inference and monitoring credentials, set `NANO_CLIENT_KEYS_FILE`
instead of `NANO_API_KEY_FILE`. This is opt-in. The file is a JSON object,
at most 64 KiB, containing 1–64 entries. Here is an example of creating a
private directory with two new random keys, without printing either key:

```bash
export NANO_CLIENT_KEYS_DIR="$HOME/.config/nosia-nano/clients"
install -d -m 700 "$NANO_CLIENT_KEYS_DIR"
python3 - <<'PY'
import json, os, pathlib, secrets
path = pathlib.Path(os.environ["NANO_CLIENT_KEYS_DIR"]) / "clients.json"
os.umask(0o077)
with path.open("x") as f:
    json.dump({"clients": [
        {"id": "editor", "key": secrets.token_hex(32), "scopes": ["inference"],
         "interactive": True, "max_requests": 2, "max_tokens": 524288},
        {"id": "monitor", "key": secrets.token_hex(32), "scopes": ["metrics"]}
    ]}, f)
PY
docker compose -f compose.yaml -f compose.clients.yaml up -d
```

Give each client just its own key through a secure channel. `inference`
allows models, tokenization and generation, `metrics` allows `/metrics`
and either scope allows `/version`. Wrong keys return 401; missing scope
returns 403. Use unique IDs of 1–64 ASCII letters, digits, dots, underscores
or hyphens. **An ID owns its prefix cache and budget.** Keep it when
rotating a key, and never recycle it for a different client. Cache reuse
also requires matching `cache_salt`, token IDs and images. Leave the optional
process-wide grammar cache disabled if schemas contain sensitive literals.

Use Linux `openat2`, no symlinks, and mode 0400 or 0600. The file must
belong to root or the server UID and be readable by the server. Keep the
directory private. Write a complete replacement with the same permissions,
then atomically rename it over `clients.json` in that directory. The server
reloads it for each protected request, including requests after a revocation.
Invalid or missing configuration returns 503; admitted streams can finish.
The single-key mode reads the file at startup and requires a restart to rotate.

`max_requests` (default 4) and `max_tokens` (default one full context)
limit queued and running work per ID. Each reservation covers the prompt
and maximum output. Exhaustion returns 429 before any SSE event. A full
global queue returns 503. Set `interactive` (default false) to prioritize
short requests among clients with the same number of active sessions.
After at most eight short admissions, the scheduler advances a long prefill
or admits the oldest queued request when a slot is free.

For remote access, terminate TLS at a trusted reverse proxy and keep the
backend on loopback. Forward `Authorization`, disable response buffering
for SSE and redact credentials and request bodies from logs. Limit client
body size to 16 MiB (more with `NANO_MAX_IMAGES`) and restrict the monitoring route to the collector.

#### Shutdown

On SIGTERM or SIGINT the server enters drain mode. `/ready` and new work
return 503. `/health` remains available, and protected `/metrics` exposes
`nosia_draining` and the aggregate `nosia_quota_rejections_total`. Open
streams have `NANO_DRAIN_SECONDS` (0–600, default 30) to finish. Expiry
closes remaining sockets and cancels jobs at the next scheduler boundary.
An in-flight CUDA call must return before process exit. Set Compose
`NANO_STOP_GRACE` (default `45s`) longer than this interval.

### Prometheus and sparkDash

Both server profiles expose `GET /metrics` (Prometheus text 0.0.4) and
`GET /version` (JSON) at the root of the HTTP service. Scrapes never start
inference. For Compose with one key:

```bash
printf 'Authorization: Bearer %s\n' "$(cat "$HOME/.config/nosia-nano/api-key")" |
  curl --noproxy '*' -fsS -H @- http://127.0.0.1:8888/metrics
```

The `vllm:` series follow the interface used by sparkDash's OpenAI-compatible
collector. Its backend label can therefore read `vllm`; `/version` identifies
the actual engine as Nosia Nano. The exporter does not configure sparkDash
or persist any samples. A collector using the single server key also has inference
access. Keep that key in a protected credentials file. Example Prometheus
job for a collector sharing the host network:

```yaml
scrape_configs:
  - job_name: nosia-nano
    scrape_interval: 5s
    static_configs:
      - targets: ["127.0.0.1:8888"]
    authorization:
      type: Bearer
      credentials_file: /run/secrets/api-key
```

Counters reset when the server restarts. Apply `rate()` to counters to
obtain rates, e.g. `rate(vllm:generation_tokens_total[1m])`. No prompts,
user identifiers, salts, tool arguments or credentials appear in labels.

| Metric | Meaning |
|---|---|
| `vllm:num_requests_running`, `vllm:num_requests_waiting` | Admitted jobs and jobs awaiting a slot, including the input channel. |
| `nosia_requests_total{outcome}` | Scheduler jobs completed, cancelled, failed (`error`) or rejected at submission. HTTP validation and auth errors are excluded. |
| `vllm:prompt_tokens_total`, `vllm:prompt_tokens_cached_total` | Prompt length including hits, and tokens reused, recorded at first token. `prefix_cache_queries_total` and `prefix_cache_hits_total` expose the same counts for the cache ratio. |
| `nosia_prefill_computed_tokens_total` | New tokens processed per successful prefill block, including work on later cancellations. |
| `vllm:generation_tokens_total` | Live engine output including reasoning and control tokens, before HTTP stop-string filtering. |
| `vllm:request_prefill_time_seconds`, `vllm:request_prefill_kv_computed_tokens` | Summary sums and counts for finished prefills. Time sums the engine calls for each request, excluding queueing and other jobs. |
| `vllm:time_to_first_token_seconds`, `vllm:e2e_request_latency_seconds`, `vllm:inter_token_latency_seconds` | Cumulative histograms. First token and completion are timed from enqueue, excluding tokenization and network writes. Decode step time is shared across tokens emitted together. |
| `vllm:request_decode_time_seconds`, `vllm:request_time_per_output_token_seconds` | First-to-last token time and its per-token average, for completed multi-token jobs. |
| `vllm:spec_decode_num_draft_tokens_total`, `vllm:spec_decode_num_accepted_tokens_total` | MTP proposals submitted for verification and accepted draft tokens, excluding the target token. |
| `nosia_context_tokens`, `nosia_sessions`, `nosia_kv_cache_used_tokens` | Per-session context, configured slots and logical KV positions used by active requests and retained prompts. |
| `nosia_grammar_compile_seconds`, `nosia_grammar_mask_seconds` | Summary `_sum` and `_count` of actual compilation and mask computation, including failed attempts. Parallel durations can overlap. |
| `nosia_grammar_cache_{hits,misses,evictions,oversized}_total` | Aggregate template cache activity. Disabled lookups do not count as misses. |
| `nosia_cuda_upload_seconds` | Summary of host time in mask, history and bias uploads per successful sampler call with uploads. |
| `nosia_prefix_copy_seconds` | CUDA event time for cross-session K/V, index and snapshot copies; excludes allocation and host ID copying. |
| `nosia_prefix_snapshots_per_session`, `nosia_prefix_snapshot_bytes_per_session` | Configured bank count and combined snapshot bytes per allocated slot. |
| `nosia_grammar_cache_mib` | Configured grammar cache budget, 0 to 256 MiB. |
| `nosia_constrained_mtp_enabled`, `nosia_parallel_masks_enabled`, `nosia_partial_top_k_enabled`, `nosia_fast_top_k_enabled`, `nosia_fused_prefill_enabled`, `nosia_native_expert_enabled` | Process settings, 0 or 1. |
| `vllm:kv_cache_usage_perc`, `vllm:cache_config_info` | Used fraction (0–1) and aggregate logical capacity across independent slots. Reserved K/V and DSA bytes are reported only on the fully allocated 512K profile. |
| `nosia_paged_cache_mapped_bytes`, `nosia_paged_cache_retired_sessions` | Physical cache mappings in bytes and slots withdrawn after cleanup failure. Experimental 1M build only. |

Optional integration check: on an idle loopback server, set `NANO_BASE_URL`
and `NANO_API_KEY_FILE` as below, then run
`SPARKDASH_DIR="$HOME/sparkDash" node tests/sparkdash.mjs` with a trusted
checkout and its Node dependencies installed. This imports `LlmProbe` in
a separate process and sends two short completions to verify cache reuse.
It does not contact the dashboard API or write its settings.

### Tool calls and OpenCode

`/v1/chat/completions` accepts function tools with or without streaming.
Choose `tool_choice: "auto"` (default), `"none"`, `"required"` or
`{"type":"function","function":{"name":"read"}}` to force a particular
function. Required and named choices enforce the argument schema. Set
`function.strict: true` to enforce it in automatic mode too. Ordinary
automatic calls require a declared name and a valid JSON argument object.
Constrained requests support up to 32 functions with 64 KiB of combined
schemas and 32 calls per turn. A named choice permits one call. Set
`parallel_tool_calls: false` to limit the turn to one call in other modes.
In a stream, each
`delta.tool_calls` entry starts with an index, ID, type and function name.
Concatenate `function.arguments` fragments by index. Only execute a call
after `finish_reason: "tool_calls"` and validation of the complete JSON.
The client runs the tool and returns a `role: "tool"` message with the same
`tool_call_id` after the assistant message. `stream_options.include_usage`
adds a usage event before `[DONE]`.

For OpenCode v2 with the default Compose service, see the complete
[512K configuration](examples/opencode-512k.json). It expects the key in
`~/.config/nosia-nano/api-key` and connects to loopback port `8888`.
For the standard native server, merge the following into `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "nosia/nano",
  "providers": {
    "nosia": {
      "name": "Nosia DGX Spark",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8888/v1" },
      "body": { "temperature": 0, "reasoning_effort": "low" },
      "models": {
        "nano": {
          "modelID": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
          "name": "Nosia Nano 10.2.0",
          "capabilities": { "tools": true, "input": ["text", "image"], "output": ["text"] },
          "compatibility": { "reasoningField": "reasoning_content" },
          "limit": { "context": 270336, "output": 8192 }
        }
      }
    }
  }
}
```

Remove any previous `body.tools`, `body.tool_choice` or `body.stream`
overrides so OpenCode can send its tool definitions and request streaming.
Set `limit.context` to `524288` when using the long-context server.
For Compose, copy the key securely to `~/.config/nosia-nano/api-key`
on the OpenCode machine (mode `0600`). Set `providers.nosia.settings`
to `{"baseURL":"http://127.0.0.1:8888/v1","apiKey":"{file:~/.config/nosia-nano/api-key}"}`,
adjusting the address for the LAN or SSH tunnel.
The model requests tool calls; OpenCode applies local permissions and
executes the tools on the client machine.

For a project dedicated to the 512K profile, add this top-level setting
to its `opencode.json` to keep a 500K prompt through a tool round trip:

```json
{
  "compaction": { "auto": true, "background": false, "buffer": 16384 }
}
```

OpenCode v2 normally reserves 15% for [compaction](https://opencode.ai/docs/compaction).
With this setting it starts summarizing at 507,904 tokens. The 16,384-token
reserve must cover the next tool result and output. Increase it for large
tool results. This setting applies to every model in that configuration.

## Development

From the source distribution:

```bash
cargo build --release --locked
bash tests/install.sh                       # isolated fixtures; no model required
./check.sh                                  # Rust and CUDA checks on a GB10
python3 test_sessions.py                    # against a fresh server on port 8888
python3 tests/stream_tools.py               # tool calls, results and SSE parity
python3 tests/temperature.py                # sampling, mixed requests and cache replay
python3 tests/advanced.py                   # schemas, tools, logprobs, Responses and edits
```

For Docker, check image names offline, then build and test both stable
profiles with `MODEL_DIR` set:

```bash
bash tests/images.sh
export NANO_IMAGE_PREFIX=nosia-nano:local
NANO_PROFILE=270k docker compose build nano
NANO_PROFILE=512k docker compose build nano
bash tests/docker.sh
```

HTTP checks default to `http://127.0.0.1:8888/v1`. Set `NANO_BASE_URL` to
use another endpoint. For Compose, also export
`NANO_API_KEY_FILE="$HOME/.config/nosia-nano/api-key"`. Run `test_sessions.py`
against a fresh eight-session server. `python3 tests/serve_bench.py` checks
authentication when configured, warms up the engine, then measures five
uncached requests and their cached replays. Compare the output hash and
median timings with identical model, profile and libraries. This small
HTTP comparison is independent of SparkIndex.

To check the Anthropic and OpenAI Python SDKs and [agent tasks](#agent-tasks),
set `TEKKEN_JSON` to the checkpoint's `tekken.json`. These three tests use
temporary loopback servers and scripted tokens. They check HTTP behavior;
model quality and throughput require separate live runs.

```bash
uv run --no-project --python 3.12 --with 'anthropic==2.25.0' \
  --with 'openai>=2,<3' --with 'httpx>=0.27,<1' \
  cargo test --locked --features sdk-tests server::sdk_tests:: \
  -- --ignored --nocapture --test-threads=1
```

For the optional 512K profile:

```bash
cargo build --release --locked --features long-context --target-dir target/long
cargo test --locked --features long-context
# With a running long-context server, match its NANO_SESSIONS setting:
NANO_SESSIONS=4 python3 tests/long_context.py
```

The long test takes several minutes. It submits a 524,224-token prompt,
checks retrieval, replays that prompt alongside shorter independent
sessions, and verifies the exact limit and rejection of an extra token.

Python 3 is used by the developer checks. Set `MODEL_DIR` for `check.sh`
if your checkpoint is outside the standard cache. To run the full-model
tests, stop the server, export `NANO_TEST_DIR` pointing to the checkpoint
and run `NANO_ISOLATED_GPU=1 cargo test --release --locked gpu_tests:: -- --ignored --test-threads=1`.

`gpu_tests::gpu_prompt_end_resume` compares cold prefill with in-place and
cloned continuations at 883, 2,047 and 2,051 tokens. It checks the logits,
32 generated token IDs and the number of draft tokens proposed and accepted.

Two tests need a process of their own, so add `--skip gpu_default_prefill
--skip gpu_precise_prefill` to the command above and run each as
`scripts/check-gb10.sh` does, on every profile.
`gpu_tests::gpu_default_prefill` compares prefill logits and 48 tokens with
digests from the commit before the precision switches. `gpu_tests::gpu_precise_prefill`
checks `NANO_PRECISE_PREFILL` across pass sizes, checkpoints and GB10 switches.

The `scheduler::gpu_tests::constrained_ids_match_single_step` test loads
the checkpoint and compares raw IDs at fixed seeds across single-step,
paired, cached and mixed runs. Only run this with exclusive use of the GPU.
For a CPU-only grammar stress test, set `TEKKEN_JSON` to `tekken.json`,
unset `NANO_GRAMMAR_CACHE_MIB` and run `NANO_GRAMMAR_SOAK_SECONDS=60 cargo
test --release --locked grammar_soak -- --ignored --nocapture`. This tests
four concurrent parser clients and compares every mask with a fresh parser.

The test-only MXFP4 prefill experiment uses the original grid, fixed
dimensions with different W1 launch grids, contiguous expert intermediates
and vectorized W2 writes. The server stays on the original grid. The
standalone sweep compares every packed byte, scale and BF16 result. It
rotates ten variants ten times for each length. For the full checkpoint,
keep groups of 16 assignments and choose the variant with the largest
minimum speedup across 2048 and 4096 rows. This choice is fixed before
timing the full model. Use an isolated GB10 and the same 7.3.0 HTTP
reference as `tests/performance.py`:

```sh
NANO_BENCH_GROUPS=1 target/test_grouped > grids.log
python3 tests/grouped.py --grids grids.log > grids.json
export NANO_GROUP_TRIAL=$(python3 -c 'import json; print(json.load(open("grids.json"))["selected"])')
NANO_ISOLATED_GPU=1 cargo test --release --frozen --features long-context \
  gpu_tests::gpu_grouped_prefill -- --ignored --exact --nocapture \
  --test-threads=1 > prefill.log 2>&1
python3 tests/grouped.py --grids grids.log --log prefill.log --reference baseline.json
```

Set `NANO_TEST_DIR` to the checkpoint directory first. The Rust test
measures two series in opposite order: original, fused packing, grid
alone and grid with fused packing. Each series starts with an untimed
round and includes five timed repetitions. It checks all 262144 FP32
logits of the first token bit for bit and eight continuation IDs against
the original. Reading back logits and decoding are outside the timer.
The Python report also verifies the prompt IDs and output text against
the HTTP baseline. These engine-only runs do not qualify a server setting.

The GB10 kernel trial keeps the weight formats, score precision, reduction
order and original launch paths. In FP4 prefill it assigns a warp to each
router row and two or four threads per 16 activation values for attention
or FFN packing, respectively, starting at 2048 rows. Sparse attention uses
four warps and alternates the shared value tiles. During compressed decode,
one warp reads a BF16 weight row for all inputs (two groups of four for a
batch of eight). Router selection uses 512 threads, including in the draft.

To compare the direct engine with the pinned HTTP reference on the same
isolated 512K test system, set `NANO_TEST_DIR`, then run:

```sh
NANO_ISOLATED_GPU=1 NANO_GB10_REFERENCE=baseline.json \
  cargo test --release --frozen --features long-context \
  scheduler::gpu_tests::constrained_ids_match_single_step \
  -- --ignored --exact --nocapture --test-threads=1
```

This checks the two prefill prompts and the three text prompts in six
configurations (reference, pipeline, gb10, gb10-int4, throughput, back to reference).
All 262144 first-token logits must match bit for bit. It also checks each
continuation ID, the original text, proposed and accepted counts, and
constrained outputs with and without prefix reuse. The mixed batch checks
compare MTP acceptance for the same cache state and proposal algorithm.
The fourth prompt requires two prefill calls on a cold cache. Without the reference
file the test only runs the constrained and mixed batches.

The standalone suffix search experiment compares the original scan with
128 parallel blocks and a final reduction. The engine comparison is only
available to the test binary and keeps the model, draft thresholds, prefix
state and vocabulary unchanged. On an isolated GB10 with `NANO_TEST_DIR`
set, run:

```sh
NANO_ISOLATED_GPU=1 cargo test --frozen --release --features long-context \
  gpu_tests::gpu_suffix_history -- --ignored --exact --nocapture \
  --test-threads=1 > suffix-history.log 2>&1
python3 tests/suffix_history.py --log suffix-history.log \
  --speed speed-baseline.json --prefix adaptive.json
```

The test reuses the 32K and 500K prompts from the two HTTP measurements.
Each length has one cold prefill. Both modes restore that exact prefix and
compare all 262144 logits before timing 63 decode intervals. Each series
alternates the two modes for a warmup and five timed pairs. The first
mode is reversed for series two. The 32K reference contains eight tokens;
the 500K reference contains 64. Check both texts and require identical
64-token continuations and per-step MTP counts across all runs. To check
only the input digests, set `TEKKEN_JSON` and use the ignored test
`gpu_tests::suffix_prompt_ids` and the analyzer's `--prompts-only` flag.

For HTTP comparisons use an idle loopback server and the test environment
above. Run `python3 tests/agents.py --mode reference --output ref.json` with
all optimizations off, then restart with one option enabled. Use
`--mode cache` (32 MiB), `pairs`, `parallel`, `partial`, `fast-top-k`,
`native-expert` or `fused-prefill` and a new output file. `combined`
enables these options together except for parallel masks. `kernels` sets
only `NANO_GB10_KERNELS=1`. `gb10` adds that switch to `combined`.
Use `shared-int4` for `NANO_SHARED_INT4=1` alone and `gb10-int4` on top
of `gb10`. The switch applies to the shared 3072 → 4096 → 3072 path.
At 3–5 rows each 32-term integer dot is split in half and added before
scaling. At 6–8 rows it uses a single accumulation chain. The main and
draft classifiers, attention, dense layers, routed experts, and batches
of one or two use their existing paths. `cuda/test_shared_int4.cu`
checks both projections through the activation and Q8 quantization.
Use `sparse-draft` separately with just `NANO_CONSTRAINED_MTP=1` and
`NANO_SPARSE_DRAFT=1`. Compare this mode against `pairs` to isolate the
effect of the smaller proposal vocabulary.

`pipeline` enables only `NANO_GB10_PIPELINE=1`. For unpruned sparse prompt
blocks ending at or below 32768 keys, it retains the scores in registers
for three radix passes. Blocks of eight rows or fewer keep the decode path.
Sparse query staging is limited to blocks ending at or below 4096 keys.
The compressed decoder combines the optional squared ReLU, two MXFP8 groups
and one Q8 scale in the same kernel. The ordinary drafter searches long
prefixes with 128 blocks and a final reduction. Short dense graphs retain
the original search. The target vocabulary and all sampling rules are unchanged.

`throughput` adds `pipeline` to `gb10-int4`. `throughput-sparse` also sets
`NANO_SPARSE_DRAFT=1`. Compare the two against the same reference, and
compare the sparse proposal counters separately on the strict schema, named
tool and concurrent streams. All switches default to off.

`fusion` sets only `NANO_GB10_FUSION=1`. `throughput-fused` and
`throughput-fused-sparse` add this switch to `throughput` and
`throughput-sparse`, respectively. On FP4 prompt blocks of at least
256 rows, the mixer feeds NVFP4 directly and the ten routed expert
outputs are combined and normalized in one kernel. Blocks of at least
1024 rows also group the routes in parallel on the original 16-row grid.
The compressed decoder reads both residuals before a paired mixer and
uses the same order of expert products and BF16 roundings as the reference.
The drafter also uses the fused latent normalization.

`projections` enables `NANO_GB10_PROJECTIONS=1` alone. The flag defaults to
off. `throughput-projected` and `throughput-projected-sparse` add it to
`throughput-fused` and `throughput-fused-sparse`. Check
`nosia_gb10_projections_enabled` on the authenticated metrics endpoint.
The compressed decoder uses the [grouped mixer](tests/mixer_decode.md)
when all four INT4 projections are enabled. It keeps the original bucket
selection and [rescores the candidates](tests/head_projection.md) in
groups of four at width one and two at widths two through five. At larger
widths it uses the original head. The partial winners reuse the sampling
buffer before the next draw. Prompt projections and the Q8 path are unchanged.
The isolated kernel timings cover individual operations. Measure generation
and HTTP throughput separately.

`first-pair` sets only `NANO_GB10_FIRST_PAIR=1`. `throughput-joined` and
`throughput-joined-sparse` add it to the corresponding projected builds.
With `first-pair` alone and an even number of complete 2048-token windows,
the server runs the first 4096 tokens together. This saves one pass over
the routed expert weights. Attention stays dense for the first 2048 tokens
and uses causal DSA selection for the next 2048. The original prefix plan
is retained: at an interior checkpoint, save the recurrent state, the
three raw convolution taps and the last normalized hidden row. A partial
tail, resumed prefix or prompt log-probability request keeps its original
execution path. The scheduler also retains the first 2048-token boundary
when another request is already active or pending. A client arriving after
the block starts still waits for the entire block. On the [512K test
server](BENCHMARK.md#74-gb10-results), grouping saved about 13% of HTTP
time for a single cold 4K prompt. A 46-token code prompt arriving during
that block took about 347 ms longer. Leave grouping off when concurrent
latency takes priority.

On the 270K profile, enabling both `NANO_GB10_FIRST_PAIR` and
`NANO_GB10_FUSION` lets an uncontested cold text request process four
complete windows (8192 tokens) per pass. With multiple slots the first
pass is capped at 4096 tokens so a second client can start sooner. With
an odd number of full windows the first 2048 tokens still run separately.
Each subsequent pass checks for competing work again. The checkpoint
plan stays unchanged, including cuts inside a pass. Scores, images, prefix
hits and other profiles retain the previous block sizes. An arrival during
a later pass can still wait for up to 8192 tokens of prefill.
The 270K build reserves the larger prompt buffer at startup regardless
of these switches. Use `nosia-nano "$MODEL_DIR" budget` to check memory.

The [standard 270K run on `36631e0`](BENCHMARK.md#third-candidate-36631e0)
measured **5,842.544 tokens/s** at cold 32K, up 12.31% over V9. All three
trials exceeded 5,800 tokens/s. The [optimized 4096-token passes](BENCHMARK.md#cold-text-pairs-on-gb10)
also recovered the 8K slowdown seen on `384980d`. In a private test, a
second client arriving during the first block took a median 0.639 s,
compared with 0.652 s on the vision baseline. These measurements apply
to the 270K profile. The default 512K Docker profile keeps its original
prefill path.

Decode reached 96.471 tokens/s. Eight simultaneous clients reached
186.391 aggregate tokens/s, with all streams still reasoning at the
256-token limit. A separate test with 96 visible tokens per client
measured 153.955 tokens/s. Quality remained at 10/12.

With grouped prefill and adaptive eight-session MTP, the [later `30c3c4c`
run](BENCHMARK.md#eight-client-qualification-30c3c4c) reached 196.484 aggregate
tokens/s during reasoning and 173.712 tokens/s in the private visible-text
test. Single-stream decode fell to 95.709 tokens/s. Cold 32K measured
5,840.681 tokens/s and Quality remained at 10/12.

With conditional retries, [`af1e4e0`](BENCHMARK.md#eight-client-qualification-af1e4e0)
crossed 200 tokens/s in all three eight-client rounds. The median was
206.032 tokens/s during reasoning. The separate HTTP test measured
179.662 tokens/s for visible text after warm-up. Single-stream decode
reached 95.981 tokens/s, cold 32K reached 5,850.007 and Quality stayed at 10/12.

The [cold prefill changes in `2cc50bf`](BENCHMARK.md#cold-prefill-qualification-2cc50bf)
raised standard 32K throughput to 5,901.726 tokens/s (+0.88%) and
improved 128K and 256K by 5.30% and 5.49%. Decode reached 96.332 tokens/s,
eight clients reached 205.987 tokens/s during reasoning, and Quality
remained at 10/12.

With [MXFP4 panels and GDP prefetch in `2dda38e`](BENCHMARK.md#cold-prefill-qualification-2dda38e),
standard cold 32K reached **6,160.306 tokens/s** (+4.38%). All 15 cold
trials improved. The median 32K time to first token fell to 5.319 s,
950 ms above the threshold for 7,500 tokens/s. Decode fell to 95.791
tokens/s. Eight clients reached 205.703 tokens/s during reasoning and
178.489 tokens/s in a separate private visible-text test after warm-up.
Quality stayed at 10/12. These measurements use the 270K × 8 profile.

The [10.0.0 engine baseline](BENCHMARK.md#1000-engine-baseline) reached
7,365.383 tokens/s on cold 32K prompts in a private HTTP comparison.
Use the seven standard SparkModelBench lanes for leaderboard comparisons.

`decode-attention` enables `NANO_GB10_DECODE_ATTENTION=1` alone.
`throughput-attention` and `throughput-attention-sparse` add it to the
corresponding joined configurations. The [attention graph trials](tests/decode_heads.md)
measure the scorer and mixer together. The new path uses the original
FP32 accumulation order, 256-thread softmax reduction and BF16 rounding.
`sparse-w2` enables `NANO_NATIVE_EXPERT=1` and `NANO_GB10_SPARSE_W2=1`.
`throughput-attention-w2` adds the latter to `throughput-attention`.
Both decode paths read live positions on the GPU. The server chooses a
graph using the longest active prefix including provisional MTP rows.
Through 2048 tokens it uses dense attention. From 2049 through 16384 it
scores a bounded key grid and uses eight histogram partitions for DSA.
Longer batches use the full context grid and 32 partitions. Each graph
still selects the same 2048 keys per sparse row with the same tie order.
The extra graph set is captured on demand and shares the existing DSA
scratch space. `target/test_select --bench` times both sparse grids.
The [GB10 results](BENCHMARK.md#74-gb10-results) use the 512K test server.
For the paged build, [the boundary check](BENCHMARK.md#80-experimental-context)
compares both attention paths after remapping the last cache pages. It
uses synthetic inputs and requires no model weights.

`check.sh` compares W1 bytes, W2 outputs, intermediate BF16 values,
NVFP4 scales and replayed CUDA graphs. For isolated kernel timing use
`NANO_BENCH_GATE=1`, `NANO_BENCH_ROUTE_TILES=1` or `NANO_BENCH_LATENT=1`
with the matching `test_gate_packing`, `test_route_tiles` or `test_latent`
executable. Pass each log to `python3 tests/<name>.py --log FILE`, omitting
the `test_` prefix. Run the server trials separately.

Run `python3 tests/agents.py --compare ref.json candidate.json` to check
SSE output and token counts. First content time starts before the HTTP
request and ignores empty role frames. Scheduler TTFT starts at enqueue.
For cold prefill at 4K and 32K and seeded decode, code, prose and strict
JSON, use `python3 tests/performance.py --help`. Run the same script
against the reference and each candidate. It checks the observed switches,
speculative activity, usage and output hashes for two sets of five trials.
Servers that show the `response_format` schema to the model write protocol 3
reports. Compare these with the first release that does so, in its default
configuration. Protocol 2 reports, from earlier servers, still compare with
7.3.0. The two protocols have different schema prompts and cannot be mixed.
Require at least 3% higher median throughput on each target and at most
2% regression elsewhere in each set before changing a default.
For the 500K test, run `python3 tests/prefix_bench.py --policy last-only
--output last.json` with `NANO_PREFIX_POLICY=last`, then `--policy adaptive
--output adaptive.json` on the default 512K server. Compare via
`python3 tests/prefix_bench.py --compare last.json adaptive.json`. This
test performs several long cold prefills. Use `--gpu-pid` to select the
host inference PID if other processes also have GPU allocations.

For code editing near the end of long prompts, test `NANO_PREFIX_POLICY=tail`
with `--policy tail --output tail.json`, then `--compare adaptive.json tail.json`.
On a cold prompt with at least ten complete windows, the intermediate
snapshots are placed at 1/2, 3/4, 7/8 and 15/16 of the aligned prefix,
rounded down to 2,048 tokens. Earlier edits can lose reuse. Check
`nosia_prefix_tail_enabled` to distinguish the two six-bank policies.
For independent performance trials, `tests/performance.py` and `tests/agents.py`
recognize `tail`, `split-mtp` and `throughput-split-sparse` (the measured V8
switches plus split verification). Both reject a server that runs with
`NANO_Q8_DECODE`, because it changes the output.

Maintainers can run `./scripts/package.sh` from a clean Git checkout with
Rust documentation, GNU tar, gzip and binutils installed. Verify both archives,
the standalone installer and `dist/SHA256SUMS` with `bash tests/release.sh --dist`.

### Agent tasks

Run `python3 tests/agent_tasks.py --self-test` offline with Python 3.11+.
For a live evaluation set `NANO_BASE_URL` to an isolated loopback `/v1`
endpoint and `NANO_API_KEY_FILE` to the key file. Use a new result path:

```sh
python3 tests/agent_tasks.py --live --repeats 5 --output agent-tasks.json
python3 tests/agent_tasks.py --validate agent-tasks.json --verify-payloads
```

For two additional tasks per API, add `--extended` to both commands and
choose a new report path. `redact` checks exact preservation of spaces,
tabs and mixed line endings around two replacements. `settlement` requires
a status lookup after an ambiguous timeout and the confirmed amount as
integer cents. Both use randomized local fixtures. These are independent
regressions; they have no effect on SparkModelBench Quality scores.

Each repeat runs lookup, invoice and truncation recovery in sequence on
both Chat and Responses, with greedy decoding and fresh synthetic data.
Tools return local fixture data only after a complete call matches the
expected name and arguments. Recovery retries the same prompt with a
larger output budget and checks the truncated prefix. The final JSON
must have the expected fields, types and values.

Reports include synthetic challenges, expected answers, local tool results,
response hashes, usage, accuracy, p50/p95/p99 latency and time to the first
nonempty argument or answer delta. Missing usage suppresses throughput.
The client exits 1 if any task fails. Keep failed runs for analysis.
`--validate` accepts only successful reports. It checks all six groups
(ten with `--extended`),
reconstructs the expected answers from the synthetic tool results and
recalculates token counts and timing summaries offline. The client discards
raw model payloads. The reader reports how many lengths and SHA-256 digests
match the expected JSON (compact, Python's default, or two/four-space
indentation, either field order). Truncated calls must match the corresponding
retry prefix. `--verify-payloads` requires all these matches; other legal
whitespace or escapes may be unverifiable. Retain an independent checksum
of the original report to detect changes to the report itself.

To check the HTTP protocol locally, set `TEKKEN_JSON` to the checkpoint's
`tekken.json` and run the following command. Append `,long-context` or
`,paged-context` to the feature list for the other builds.

```sh
cargo test --frozen --features sdk-tests server::sdk_tests::agent_protocol_loopback \
    -- --ignored --exact --nocapture --test-threads=1
```

This uses a temporary key, a real loopback server and scripted tokens. It
exercises agent tasks, endurance streams and authenticated metrics. Model
accuracy, throughput and 24-hour stability require separate live runs.

### Four-client endurance

Reserve an isolated GB10 and a loopback server with at least four sessions,
adaptive prefix checkpoints and sufficient quota. Set `NANO_BASE_URL`,
`NANO_API_KEY_FILE` and, for separate metrics access, `NANO_METRICS_KEY_FILE`.
Supply the host PID of the inference process as `GPU_PID` and choose a new
output directory for every run. Only `--duration` starts traffic.

```sh
python3 tests/endurance.py --self-test
python3 tests/endurance.py --check --gpu-pid "$GPU_PID"
python3 tests/endurance.py --duration 120 --smoke --gpu-pid "$GPU_PID" --output short-run
python3 tests/endurance.py --duration 86400 --gpu-pid "$GPU_PID" --output full-run
python3 tests/endurance.py --validate full-run
```

`--check` reads GPU process, power and memory readings and checks authenticated
metrics for an idle four-session or larger server with adaptive checkpoints.
It sends no inference requests. A full run checks the initial sample again
before starting any workers. A successful preflight never qualifies a run.

Four clients generate code, prose, tool calls and strict JSON. The prose
client also submits cold, repeated and edited long prompts. The full run
reserves 14 min 24 s beyond the first day for gaps between requests, then
drains outstanding work. Validation requires 24 h of simultaneous requests
in flight, measured from the intersection of the four clients' intervals.
It checks prompt reuse and reconciles intermediate and final server counters.
The client also checks SSE response identity, terminal usage, the end of
each stream, MTP acceptance bounds and equal output for a cold prompt
and its exact replay.

Keep `raw.jsonl` and `report.json` together. The report includes latency
and first-content percentiles, aggregate throughput, MTP acceptance, peak
and change in process memory, and measured board joules per generated token.
Power is device-wide. A full run refuses other GPU processes, and missing
power or memory samples prevent qualification. `--smoke` can exercise the
collector on a shared board with an explicit `--gpu-pid`; in that case
the energy estimate is omitted.

## Performance and licensing

The [SparkModelBench instructions](tests/sparkmodelbench.md) cover the
seven benchmark lanes, the pinned runner and offline receipt validation.
For raw NLL comparisons see the [offline fidelity check](tests/fidelity_compare.md).
Use a new directory per run. Only `--live` contacts a server and runs the
upstream benchmark, which executes model-generated programs in containers.
The offline self-test uses synthetic data.

With `temperature: 0.7`, `top_k: 40` and `top_p: 0.9`, the 7.2.2 Docker 512K
server decoded **67.18 tokens/s** for one stream and **96.98 tokens/s**
in total for two concurrent streams. See the [7.2.2 test conditions and
results](BENCHMARK.md#722--filtered-sampling), [7.2.1 unfiltered sampling
results](BENCHMARK.md#721--sparkdash-decodebench) and
[native and Docker measurements for 7.2.0](BENCHMARK.md#720--native-and-docker).
The **92.2/100** local SparkIndex 2.1 score applies to the
[original v7.1 build](BENCHMARK.md#71--sparkindex-21).

The engine is licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE)
and [dependency licenses](THIRD_PARTY_NOTICES.md). NVIDIA libraries are
separate dependencies for native installations; the container includes
NVIDIA software subject to its own licenses. Model weights are excluded and subject to the
[Mistral 5 Ecosystem Open-Weight License](MODEL-LICENSE.md), including
separate commercial licensing requirements for certain uses and businesses.
