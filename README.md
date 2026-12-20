# Nosia Nano 9.0.0 — experimental candidate

Run [NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
on one **NVIDIA DGX Spark GB10**. The Rust/CUDA engine serves an
OpenAI-compatible API and a CLI. It supports streamed function calls,
[structured output](#structured-output), [CUDA sampling](#temperature-and-seeds) and two
established context profiles: 270,336 tokens with up to eight sessions for the standard
native build, or [524,288 tokens with up to four sessions](#512k-context)
by default in Docker. The [experimental 1M profile](#experimental-1m-context)
requires a separate build and an isolated GB10 for qualification.
Neither runtime requires Python, PyTorch or vLLM.

Start with [native installation](#quick-start) or [Docker Compose](#docker-compose).
Already installed? See [updates](#updates-and-diagnostics).

## Quick start

Use a Git checkout or extract one of these archives:

- `nosia-nano-9.0.0-linux-aarch64.tar.gz` — prebuilt 270K engine for GB10.
- `nosia-nano-9.0.0-source.tar.gz` — all three build profiles and Docker Compose.

From the project directory on an idle Spark, install and start:

```bash
./install.sh --profile auto
~/.local/bin/nosia-nano serve
```

For the original 270K default, run `./install.sh`. Choose `--profile 512k`
for four long sessions from source. Automatic selection never enables 1M.
To check an existing local checkpoint and host first, run `./install.sh --check`.

The installer checks the GPU and libraries, verifies the executable or
compiles it, then checks the model files against [model.sha256](model.sha256).
It uses an existing Hugging Face snapshot if available. Otherwise it asks
before downloading **63.3 GB**. Read the [model license](MODEL-LICENSE.md)
before accepting. Re-run the installer to resume an interrupted transfer.
Checking the weights reads the entire checkpoint once.

No `sudo`, shell profile edits or automatic service startup. The first
server load takes about one minute on the tested system. The server runs
in the foreground; stop it with Ctrl+C. It binds to `127.0.0.1:18765`
without authentication. Keep it private.

Try a request from another terminal:

```bash
curl -fsS http://127.0.0.1:18765/v1/chat/completions \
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
./install.sh --update                 # from the new trusted source or binary release
```

`--update` validates the replacement before switching the installed files.
It keeps the model directory, CUDA location, resolved profile and session count.
Use the original `--prefix` for a custom installation. For a legacy installation
without a recorded profile, specify `--update --profile 270k` or `--update
--profile 512k`. An explicit `--model-dir` or `MODEL_DIR` changes the model
location. A prebuilt 270K archive cannot update a 512K installation in place
unless you explicitly choose the smaller profile. Running processes keep their
current executable until you restart them.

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
| Both | Linux AArch64, GB10 (SM121, 128 GB unified memory), NVIDIA driver supporting CUDA 13, `nvidia-smi`, CUDA 13 runtime, cuBLAS and cuBLASLt 13, Bash, GNU coreutils, `flock`, `ldd`. Use `curl` for downloads. |
| Binary archive | glibc 2.38+ and libstdc++. No compiler required. |
| Source or Git | CUDA Toolkit 13 with `nvcc`, CUB and cuRAND headers, compatible `g++`, Rust 1.88+ with Cargo, access to crates.io or pre-cached crates. |

Tested with CUDA 13.0, driver 580.196.07, glibc 2.39 and Rust 1.100.
Set `CUDA_HOME` if the toolkit is outside `/usr/local/cuda`. Leave at least
65 GB free for a new model download. Stop other large GPU workloads before
loading the model. The context limit applies per request; available memory
limits how many long conversations can run together.

## Installation options

```bash
./install.sh --help
./install.sh --download                         # noninteractive opt-in
./install.sh --offline --model-dir "$HOME/models/nano"   # local checkpoint only
./install.sh --prefix "$HOME/apps/nano"          # custom destination
./install.sh --uninstall                         # keep the model
```

The default prefix is `~/.local`. Use the same `--prefix` when uninstalling.
The command is in `bin/` and its files are in `lib/nosia-nano/` under the
prefix. Keep or re-extract the installer for removal. To invoke `nosia-nano`
without a path, include the prefix's `bin` directory in `PATH`.

The checkpoint revision is
[`9cd610c3f4de49ebdaed5ca745acee74757713d6`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6).
`--model-dir` or `MODEL_DIR` selects a directory with the seven files in the
manifest. Otherwise the installer checks `HF_HUB_CACHE`, or `HF_HOME/hub`
(normally `~/.cache/huggingface/hub`), then its own cache under
`${XDG_CACHE_HOME:-$HOME/.cache}/nosia-nano/<revision>`. Downloaded files
are kept in that separate cache. Keep the chosen model directory in place.
For offline source installation, run `cargo fetch --locked` while connected
on the build machine first. To check a downloaded archive before extraction,
put `SHA256SUMS` in the same directory and run
`sha256sum --strict --ignore-missing -c SHA256SUMS`. Check that the output
lists the archive you plan to use.

## Docker Compose

Use the source tree on a Linux ARM64 Spark with a CUDA 13 compatible host
driver, NVIDIA Container Toolkit, Docker with BuildKit and Compose 2.30+
(`gpus: all`). The multi-stage build pins Rust and CUDA by image digest.
It downloads crates from the lock file and builds offline. The final image
uses the CUDA base runtime and adds cuBLAS, cuBLASLt, the engine and notices.
No host Rust or CUDA compiler is required. Review the [model license](MODEL-LICENSE.md)
and obtain the checkpoint separately. Stop any running native server before
loading a container; the two copies will not fit on one Spark.

```bash
# Point to the directory containing params.json and the four shards.
export MODEL_DIR="$HOME/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6"
manifest="$PWD/model.sha256"
(cd "$MODEL_DIR" && sha256sum --strict -c "$manifest")

# One time only. Never commit the key or put it in a build argument.
mkdir -p -m 700 "$HOME/.config/nosia-nano"
(umask 077; set -C; openssl rand -hex 32 > "$HOME/.config/nosia-nano/api-key")
export NANO_UID="$(id -u)" NANO_GID="$(id -g)"

docker compose build
docker compose up -d --no-build --wait --wait-timeout 240
docker compose ps
curl -fsS http://127.0.0.1:8888/health
printf 'Authorization: Bearer %s\n' "$(cat "$HOME/.config/nosia-nano/api-key")" |
  curl -fsS -H @- http://127.0.0.1:8888/v1/models
```

By default Compose publishes **127.0.0.1:8888** and runs the **512K** build
with four sessions. For the standard build, use `NANO_PROFILE=270k docker
compose up -d --build --wait --wait-timeout 240` (eight sessions by default).
Keep `NANO_PROFILE`, `MODEL_DIR`, `NANO_UID` and `NANO_GID` in a local `.env`
for persistent configuration. `NANO_PORT` changes the host port. Use a
non-root UID that can read the key and all model files. The seven model
files and `NANO_API_KEY_FILE` (default `~/.config/nosia-nano/api-key`) are
individual read-only bind mounts. Docker resolves snapshot symlinks on the
host. Recreate the container after replacing any of the mounted files.

For a **trusted LAN only**, add the following to `.env`, using the actual
server IPv4 address, then run `docker compose up -d --build --wait`:

```dotenv
COMPOSE_FILE=compose.yaml:compose.lan.yaml
NANO_LAN_IP=192.0.2.10
```

This keeps the loopback port and adds the LAN port. Inside the container
the engine listens on `0.0.0.0:18765`. Docker publishes the ports directly;
no systemd relay is needed. HTTP exposes the Bearer key and conversations
in cleartext. Prefer loopback plus `ssh -N -L 18888:127.0.0.1:8888 user@spark`
and `http://127.0.0.1:18888/v1` on untrusted networks, or terminate TLS
before the API. Do not expose this service directly to the Internet.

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
HTTP requests are limited to 16 MiB. For large inputs use HTTP or `batch`
with token IDs; CLI text prompts are limited to 64 KiB.

### Experimental 1M context

The `paged-context` build permits 1,048,576 tokens including output, with
`NANO_SESSIONS=1` or `2` (default 2). It needs a GB10 driver with CUDA virtual
memory management. Build it from source with `cargo build --release --frozen
--features paged-context`, separately from `long-context`, or use Docker:

```bash
NANO_PROFILE=1m-experimental docker compose build nano
MODEL_DIR="$MODEL_DIR" bash tests/paged.sh
```

The same engine can run directly without Docker. The binary takes the
checkpoint directory as its first argument:

```bash
cargo build --release --frozen --features paged-context
NANO_BIND=192.0.2.10 NANO_API_KEY_FILE="$HOME/.config/nosia-nano/api-key" \
  NANO_SESSIONS=2 NANO_KV_CACHE=nvfp4 \
  target/release/nosia-nano "$MODEL_DIR" serve 8024
```

The smoke test checks Compose, inspects the local checkpoint metadata and
rejects three sessions before loading weights. It leaves the running API
alone. `scripts/start-engine.sh` starts the engine in the background and
waits for `/health`, and also provides `stop`, `restart`, `status` and `logs`
actions with `--port`, `--bind`, `--sessions`, `--kv-cache`, `--model` and
`--key-file` options. See [the qualification protocol](BENCHMARK.md#80-experimental-context)
before running inference. Keep production on a previously qualified build.

Each session reserves a fixed virtual address range: 11.25 GiB for the
default E4M3 cache or 3.234375 GiB with `NANO_KV_CACHE=nvfp4`. K/V and DSA
storage grows in blocks on the GB10: 8,192 positions per mapping for E4M3
and 131,072 positions per 414 MiB mapping for NVFP4. At idle, Nano frees
complete blocks beyond the saved prompt. The startup check still budgets for
full occupancy. `inspect` prints a JSON estimate for each session count,
including the selected cache layout. Other processes may allocate memory
later, so admission cannot guarantee that every future allocation will
succeed.

#### NVFP4 cache layout

`NANO_KV_CACHE` selects `e4m3` (default) or `nvfp4` for K/V and DSA keys.
The NVFP4 block is 36 bytes: four UE4M3 scales for the sixteen-element
sub-blocks and 32 bytes of packed E2M1 nibbles, matching the reference
`block_nvfp4` (`ggml-common.h:238-244`) and `kvalues_mxfp4`
(`ggml-common.h:1156-1159`). Quantization and decode follow
`quantize_row_nvfp4_ref` (`ggml-quants.c:381-414`) and the UE4M3 decode in
`ggml-impl.h:555-600`. A layer and token uses 288 bytes for 256 K and 256 V
values (four blocks each) and a DSA key uses 72 bytes in an 80-byte stride
with eight trailing zero bytes: 368 bytes per layer and token, 3,312 bytes
per token across nine layers. One 1M session uses 3,472,883,712 bytes
instead of 12,079,595,520, a ratio of 3.478. An invalid value fails startup.

Two deviations from the llama.cpp reference are intentional. One variable
switches K/V, V and DSA keys together where the reference has separate
`-ctk` and `-ctv` arguments; and this engine converts NVFP4 values to BF16
when loading a tile or scratch, then runs its existing BF16 MMA, WMMA and
cuBLAS paths instead of the reference's Q8 dot-product and FP4 paths. The
scalar block quantizer, packed bytes and dequantized values match the
reference oracle exactly. The `nosia_nvfp4_kv_enabled` gauge reports the
active mode.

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
nosia-nano serve 18765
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
attachments on subsequent turns. Image prompts always report zero cached
tokens. Text-only prompts continue to use the prefix cache.

The first image loads the checkpoint's 3.11 GiB BF16 vision encoder on the GPU
thread. Its weights stay resident until shutdown. In addition to the text
budget, allow 3.49 GiB for these weights, cuBLAS workspace and encoder scratch,
plus memory for decoded images, projected rows and CUDA runtime overhead. Image
decoding is serialized and normalized inputs are capped at 512 MiB in total.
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
curl -fsS http://127.0.0.1:18765/v1/chat/completions \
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
`min_tokens > 0`. Choose either a JSON response or enabled tools for a turn.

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
curl -N http://127.0.0.1:18765/v1/responses \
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

The scheduler compares prompt token IDs and `cache_salt` before reusing
any state. It keeps up to four intermediate recurrent checkpoints in addition
to the final window and exact prompt. Long prefills distribute these over
the prompt at prefill boundaries. Reusing an active session copies the
verified prefix to another slot so the continuations can diverge.
The additional snapshot storage is about 125 MiB per allocated slot.
Inspect `usage.prompt_tokens_details.cached_tokens` to see
the matched length. A new salt forces a cold request. Prompt scoring also
requires a fresh prefill. The cache holds model state; generation controls,
parser state and random draws are specific to each request.

A checkpoint bank at the exact prompt end stores only mutable decode state:
the recurrent state (`GDP_BANK`), the three raw convolution taps
(`TAP_BANK`), the normalized last hidden row (`D`) and the prompt-end logits
(`VOCAB`). K/V and DSA rows stay in the session cache or paged NVFP4 mapping;
DSA selection rows are recomputed per block, and the MTP draft pair is rebuilt
from the saved last row on resume. Score prefills and image patches remain
rejected on resume. This mirrors the reference K span contract
(`ds4_ds41_kvreuse.inc:174-356`).

The engine accepts a non-window-aligned resume only from an existing saved
prompt-end bank whose immutable prefix IDs match a ready or cloned session
state. Prefix copies accept an unaligned length only when the source bank
exists at or below `seq.exact`, the paged NVFP4 mapping covers it, and both
K/V and DSA row copies (288-byte K/V rows and 80-byte DSA key strides across
nine layers) and saved-bank copies succeed; any failure clears the destination
state and leaves no shareable checkpoint, matching the llama.cpp state-read
failure clearing (`src/llama-kv-cache.cpp:2535-2536` and
`src/llama-memory-recurrent.cpp:955-956` at `56e2e3`). Checkpoint planning
retains actual source banks and the new prompt end, never inventing banks for shifted or
skipped windows, and an identical replay is not re-saved, matching the
reference `reused < np` save rule. A shifted suffix starts its blocks at the
checkpoint instead of zero; that changes GEMM chunk widths and is a
floating-point-level difference of the same class as changing chunk width, so
compare outputs at the actual kept boundary. On the GB10 live 886-token cold
control, appending unused tokens past 886 shifted prompt logprobs by 9.4021 at
887, 12.8062 at 889 and 19.8096 at 900/1024; even a 16-token cold prompt
shifted by 1.8818 at 17 and 3.3042 at 256.

Admission accepts a non-window-aligned checkpoint only when it is the source
prompt's own end (`end == source prompt length`) and the immutable prefix IDs
match, so an 883-token prompt plus a 3-token continuation reuses cached 883
tokens and computes 3. Exact replay, aligned checkpoint hits, text-only,
salt and client guards and scores-cold behavior remain unchanged; an
unaligned checkpoint that is not the source prompt end is refused. Within the
dense `WINDOW` (2048 tokens), resumed prefill passes the cached prefix length
to `Gemm::attend`; a resumed block starting below `WINDOW` and ending past it
splits into dense prefix rows and sparse suffix rows (`index_rows` and
`first_pair_attention`) so no stale DSA selection rows are read. The
prompt-end resume still starts the shifted suffix at the checkpoint, so the
FP chunk-width caveat above applies against one-shot cold while warm, peer
and cross-slot fork match identically at the kept boundary.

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
one target step per token. Mixed batches also advance one token at a time
while such a request is decoding. Ordinary FP4 requests, including standard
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
| `NANO_SPARSE_DRAFT` | `0` | Experimental: score up to 256 permitted IDs for the draft, including rare tokens. Requires `NANO_CONSTRAINED_MTP=1`. |
| `NANO_PARTIAL_TOP_K` | `0` | Set `1` for exact hierarchical selection in advanced sampling with `top_k` from 1 to 64. Draws without logprobs visit only the ranked prefix after validating all scores. |
| `NANO_FAST_TOP_K` | `0` | Set `1` for hierarchical selection on ordinary filtered sampling, including MTP. If any filtered row has `top_k` outside 1–64, the entire batch uses the full sort. |
| `NANO_FUSED_PREFILL` | `0` | Set `1` to pack the next FP4 projection in the residual normalization kernel. Retains the rounded BF16 input for the side projections that need it. |
| `NANO_NATIVE_EXPERT` | `0` | Use native E2M1 pair conversion for the routed decode projections and fuse the first projection with its activation. Applies to target and MTP draft rows. |
| `NANO_GB10_EXPERT_REUSE` | `0` | Pair adjacent verifier rows in a single session to share loads of matching routed expert weights. Requires `NANO_NATIVE_EXPERT=1`. See the [Spark decode comparison](tools/SPARK.md#second-spark-run). |
| `NANO_GB10_EXPERT_ROWS` | `0` | Compute two outputs per warp in each routed expert projection during draft and decode. Requires `NANO_NATIVE_EXPERT=1` and `NANO_GB10_EXPERT_REUSE=0`. [Fixed MTP3 test](tools/SPARK.md#third-spark-run). |
| `NANO_GB10_SPARSE_W2` | `0` | Repack target W2 in place and skip weight reads for exact zero activations. Requires native experts, with paired rows and expert reuse off. Reload the model to change it. [NVFP4 comparison](tools/SPARK.md#fifth-spark-run). |
| `NANO_GB10_KERNELS` | `0` | Test alternative expert routing, shared BF16 weight loads, paired MXFP8 conversion and double-buffered sparse attention. Exported as `nosia_gb10_kernels_enabled`. |
| `NANO_SHARED_INT4` | `0` | Test two output rows per warp for the two INT4 projections of the shared feed-forward network at decode batch sizes 3–8. Exported as `nosia_shared_int4_enabled`. |
| `NANO_GB10_PIPELINE` | `0` | Test register-cached DSA selection, shared queries in short sparse attention, fused MXFP8/Q8 inputs and parallel suffix search. Exported as `nosia_gb10_pipeline_enabled`. |
| `NANO_GB10_FUSION` | `0` | Test fused mixer gate and latent normalization, parallel expert grouping and paired shortcut reads. Exported as `nosia_gb10_fusion_enabled`. |
| `NANO_GB10_PROJECTIONS` | `0` | Group compressed mixer projections and rescore head candidates. Exported as `nosia_gb10_projections_enabled`. |
| `NANO_GB10_FIRST_PAIR` | `0` | Join the first two full prefill windows on eligible cold server requests. Exported as `nosia_gb10_first_pair_enabled`. |
| `NANO_GB10_DECODE_ATTENTION` | `0` | Limit the query grid and tune value loads for target and draft decode attention. Exported as `nosia_gb10_decode_attention_enabled`. |
| `NANO_PDL` | `0` | Experiment with programmatic CUDA graph dependencies for 3,072-column INT4 decode projections. [Spark build, checks and A/B test](tools/SPARK.md). |
| `NANO_PARALLEL_MASKS` | `0` | Set `1` to prepare masks concurrently for two or more decoding grammars. Thread overhead can outweigh the saving. |
| `NANO_PREFIX_POLICY` | `adaptive` | `last` retains only the aligned and exact endpoints (two banks). Experimental `tail` uses six banks and favors late edits. |
| `NANO_KV_CACHE` | `e4m3` | Use `nvfp4` for packed 36-byte NVFP4 blocks in K/V and DSA storage instead of E4M3 rounded values stored as BF16. Exported as `nosia_nvfp4_kv_enabled`. |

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
`Authorization: Bearer <key>` when enabled. Example for a trusted LAN:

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
also requires matching `cache_salt` and token IDs. Leave the optional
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
body size to 16 MiB and restrict the monitoring route to the collector.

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
| `nosia_prefix_reuse_requests_total{kind}` | Admitted jobs by prefix reuse decision recorded at admission: `cold` (nothing reused), `exact` (the restored state ends at the prompt's common prefix, including identical replay and continuation), `partial` (a lower checkpoint is restored and the gap replayed) or `fork` (an active source slot was copied). Every admitted job increments exactly one kind. |
| `nosia_prefix_miss_total{reason}` | Cold jobs by miss reason: `no-checkpoint`, `salt-or-client-mismatch`, `image-uncacheable`, `score-fresh-prefill` or `partial-final-unusable-for-continuation`. Reused jobs add no miss; every cold job adds exactly one reason. |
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
| `nosia_constrained_mtp_enabled`, `nosia_parallel_masks_enabled`, `nosia_partial_top_k_enabled`, `nosia_fast_top_k_enabled`, `nosia_fused_prefill_enabled`, `nosia_native_expert_enabled`, `nosia_gb10_expert_reuse_enabled`, `nosia_gb10_expert_rows_enabled`, `nosia_gb10_sparse_w2_enabled`, `nosia_nvfp4_kv_enabled` | Process settings, 0 or 1. |
| `vllm:kv_cache_usage_perc`, `vllm:cache_config_info` | Used fraction (0–1) and aggregate logical capacity across independent slots. Reserved K/V and DSA bytes reflect the selected `NANO_KV_CACHE` layout and are reported only on the fully allocated 512K profile. |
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
      "settings": { "baseURL": "http://127.0.0.1:18765/v1" },
      "body": { "temperature": 0, "reasoning_effort": "low" },
      "models": {
        "nano": {
          "modelID": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
          "name": "Nosia Nano 9.0.0",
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
python3 test_sessions.py                    # against a fresh server on port 18765
python3 tests/stream_tools.py               # tool calls, results and SSE parity
python3 tests/temperature.py                # sampling, mixed requests and cache replay
python3 tests/advanced.py                   # schemas, tools, logprobs, Responses and edits
python3 tests/cache_diag.py --prompt-tokens 8192 --output cache-diag.json
```

For Docker, build both images with `NANO_PROFILE=270k docker compose build`
and `NANO_PROFILE=512k docker compose build`, then run `bash tests/docker.sh`
with `MODEL_DIR` set. To run HTTP checks against a running container, export
`NANO_BASE_URL=http://127.0.0.1:8888/v1` and
`NANO_API_KEY_FILE="$HOME/.config/nosia-nano/api-key"`. Run `test_sessions.py`
against a fresh eight-session server. `python3 tests/serve_bench.py` checks
authentication when configured, warms up the engine, then measures five
uncached requests and their cached replays. Compare the output hash and
median timings with identical model, profile and libraries. This small
HTTP comparison is independent of SparkIndex. For the cache sweep and
throughput graphs, use `tools/bench_sweep.py` and `tools/plot_bench.py` as
described in [tools/README.md](tools/README.md); the measured GB10 records are
in [the Dec 20 NVFP4 service benchmark after Waves 1-3](tools/benchmarks/nvfp4-gb10-2026-12-20/README.md),
[the Dec 19 live NVFP4 service benchmark](tools/benchmarks/nvfp4-gb10-2026-12-19/README.md),
[the GB10 decode benchmark](tools/benchmarks/gb10-decode-2026-12-19/README.md) and
[the two-stream coding benchmark](tools/benchmarks/gb10-two-stream-2026-12-19/README.md).

`python3 tests/cache_diag.py --prompt-tokens 8192 --output cache-diag.json`
checks live prefix cache reuse and misses on an idle two-session server using
`NANO_BASE_URL` and `NANO_API_KEY_FILE`. It reports cold prefill, exact replay
with identical text and TTFT speedup, the aligned continuation verified against
a fresh-salt one-shot cold control, the prompt-end continuation from an
883-token source checkpoint with cached 883 and computed 3 compared across
warm, peer and active-source fork at the same kept boundary (with the fresh-salt
one-shot cold control reported separately for the documented FP chunk-boundary
caveat), descending partial edits, fresh-salt and `prompt_logprobs=0` score
misses, and active-source fork clone timing, while checking `/metrics` counter
deltas against every response usage and asserting the per-label
`nosia_prefix_reuse_requests_total{kind}` and
`nosia_prefix_miss_total{reason}` decisions for each case. Run
`python3 tests/cache_diag.py --self-test` offline in the CPU checks.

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
`NANO_SPARSE_DRAFT=1`. Compare the two against the same 7.3.0 receipt, and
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
When a cold prompt contains an even number of complete 2048-token windows,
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

`decode-attention` enables `NANO_GB10_DECODE_ATTENTION=1` alone.
`throughput-attention` and `throughput-attention-sparse` add it to the
corresponding joined configurations. The [attention graph trials](tests/decode_heads.md)
measure the scorer and mixer together. The new path uses the original
FP32 accumulation order, 256-thread softmax reduction and BF16 rounding.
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
against 7.3.0 and each candidate. It checks the observed switches,
speculative activity, usage and output hashes for two sets of five trials.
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
switches plus split verification).

Maintainers can run `./scripts/package.sh` from a clean Git checkout with
Rust documentation, GNU tar, gzip and binutils installed. It creates both
archives and a checksum list in `dist/`.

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
