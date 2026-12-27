"""Measure an otherwise idle Nosia Nano server. Use the same script for both runs.

    python3 tests/performance.py --output ref.json --commit SHA --label 7.3 --repeats 5
    python3 tests/performance.py --output new.json --commit SHA --label candidate --variant pairs
    python3 tests/performance.py --compare ref.json new.json --target schema --variant pairs

Live mode uses NANO_BASE_URL and requires NANO_API_KEY_FILE. The API cannot
identify the build or weights. NANO_BENCH_TOOLCHAIN, NANO_BENCH_CHECKPOINT and
NANO_BENCH_FLAGS declare shared settings (defaults: repository Docker build
and pinned checkpoint). Record the optimization under test in --label.

Every inference gets a fresh salt. One warmup per workload precedes two measured
series. Row metrics are scheduler counter deltas. first_token_s and elapsed_s
start at enqueue; client_elapsed_s covers the entire HTTP request. Output
parity checks UTF-8 text and usage (HTTP does not expose generated token IDs).

Protocol 2 reports have prompts without the response_format schema and compare
only with 7.3.0. If the server shows the schema to the model, the report uses
protocol 3 and compares with a newer reference in its default configuration.

Comparison requires matching settings and output, >=3% median gain on
each --target (default: all) and <=2% regression elsewhere, in BOTH series.
Exit 0: pass; 1: inconclusive, retest; 2: invalid evidence or run failure.
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from http.client import HTTPException
from pathlib import Path
from secrets import token_hex
from statistics import median
from urllib.error import HTTPError

MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
PREFILL = {"prefill_4k": 4096, "prefill_32k": 32768}
QUESTIONS = {
    "decode": "Explain how a public library lends books. Include examples of "
    "reservations, overdue notices and interlibrary loans in 400 words.",
    "code": "Implement a Python LRU cache with a configurable capacity, get and "
    "put methods, type hints, docstrings and unittest tests. Start with code.",
    "prose": "Write an opening chapter of at least 600 words about a lighthouse "
    "keeper who receives a postcard dated twenty years in the future.",
    "schema": "Extract the four stops in order. Paris by train, Berlin by bus, "
    "Rome by plane, Paris by train. Return JSON with stops, each with city and mode.",
}
CASES = (*PREFILL, *QUESTIONS)
CITIES = ["Paris", "Berlin", "Rome"]
MODES = ["train", "bus", "plane"]
SCHEMA = {
    "type": "object",
    "required": ["stops"],
    "additionalProperties": False,
    "properties": {
        "stops": {
            "type": "array",
            "minItems": 4,
            "maxItems": 4,
            "items": {
                "type": "object",
                "required": ["city", "mode"],
                "additionalProperties": False,
                "properties": {
                    "city": {"type": "string", "enum": CITIES},
                    "mode": {"type": "string", "enum": MODES},
                },
            },
        }
    },
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def options(name):
    filtered = name in ("code", "prose", "schema")
    params = {
        "model": MODEL,
        "seed": 740 + CASES.index(name),
        "max_tokens": 8 if name in PREFILL else 128,
        "temperature": 0 if name in PREFILL else 0.7,
        "top_k": 40 if filtered else 0,
        "top_p": 0.9 if filtered else 1,
        "ignore_eos": name != "schema",
    }
    if name in PREFILL:
        params["add_special_tokens"] = False
    else:
        params["messages"] = [{"role": "user", "content": QUESTIONS[name]}]
        params["chat_template_kwargs"] = {"enable_thinking": False}
    if name == "schema":
        params["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "route", "strict": True, "schema": SCHEMA},
        }
    return params


def workloads(http, context):
    def tokenize(**body):
        with http.send(http.BASE + "/tokenize", body) as response:
            data = json.load(response)
        ids = data["tokens"]
        require(
            data["max_model_len"] == context
            and data["count"] == len(ids) > 0
            and all(type(i) is int and 0 <= i < 262144 for i in ids),
            "invalid tokenizer response or context changed",
        )
        return ids

    # Vary each log entry, then slice the tokenized log to the exact length.
    # Prime an empty reasoning block as in the Nano chat template.
    filler = tokenize(
        prompt="".join(
            f"Day {day}, {hour:02}:00: The tide gauge at West Pier reads "
            f"{120 + (day * 13 + hour * 19) % 204} cm. "
            f"Wind from the {wind} at {3 + (day + hour) % 23} knots.\n"
            for day in range(1, 257)
            for hour, wind in ((0, "east"), (6, "south"), (12, "west"), (18, "north"))
        ),
        add_special_tokens=False,
    )
    tail = tokenize(
        prompt="\nWrite a detailed explanation of the causes of tides.",
        add_special_tokens=False,
    ) + [4, 34, 35]
    cold = {}
    specs = {}
    protocol = 2
    for name in CASES:
        params = options(name)
        if name in PREFILL:
            n = PREFILL[name] - len(tail) - 2
            require(n > 0, "question exceeds prompt size")
            ids = [1, 3] + (filler * (n // len(filler) + 1))[:n] + tail
            cold[name] = ids
        else:
            # The server shows a response_format schema to the model.
            keys = ("messages", "chat_template_kwargs", "response_format")
            ids = tokenize(**{k: params[k] for k in keys if k in params})
            if name == "schema":
                plain = tokenize(**{k: params[k] for k in keys[:2]})
                protocol = 2 if ids == plain else 3
        specs[name] = {
            "options": params,
            "prompt_tokens": len(ids),
            "prompt_sha256": digest(canonical(ids)),
        }
    return specs, cold, protocol


REFERENCE = "Nosia Nano 7.3.0"
VARIANTS = {
    "default": {},
    "pairs": {"nosia_constrained_mtp_enabled": 1},
    "partial": {"nosia_partial_top_k_enabled": 1},
    "parallel": {"nosia_parallel_masks_enabled": 1},
    "cache": {"nosia_grammar_cache_mib": 32},
    "fast-top-k": {"nosia_fast_top_k_enabled": 1},
    "fused-prefill": {"nosia_fused_prefill_enabled": 1},
    "native-expert": {"nosia_native_expert_enabled": 1},
}
VARIANTS["combined"] = {
    key: value
    for mode, flags in VARIANTS.items()
    if mode != "parallel"
    for key, value in flags.items()
}
# Protocol 2 receipts from the original 7.4 builds have these seven gauges.
REQUIRED = set().union(*VARIANTS.values())
VARIANTS["kernels"] = {"nosia_gb10_kernels_enabled": 1}
VARIANTS["gb10"] = {**VARIANTS["combined"], **VARIANTS["kernels"]}
VARIANTS["shared-int4"] = {"nosia_shared_int4_enabled": 1}
VARIANTS["gb10-int4"] = {**VARIANTS["gb10"], **VARIANTS["shared-int4"]}
VARIANTS["sparse-draft"] = {
    **VARIANTS["pairs"],
    "nosia_sparse_draft_enabled": 1,
}
VARIANTS["pipeline"] = {"nosia_gb10_pipeline_enabled": 1}
VARIANTS["throughput"] = {**VARIANTS["gb10-int4"], **VARIANTS["pipeline"]}
VARIANTS["throughput-sparse"] = {**VARIANTS["throughput"], **VARIANTS["sparse-draft"]}
VARIANTS["fusion"] = {"nosia_gb10_fusion_enabled": 1}
VARIANTS["throughput-fused"] = {**VARIANTS["throughput"], **VARIANTS["fusion"]}
VARIANTS["throughput-fused-sparse"] = {
    **VARIANTS["throughput-sparse"],
    **VARIANTS["fusion"],
}
VARIANTS["projections"] = {"nosia_gb10_projections_enabled": 1}
VARIANTS["throughput-projected"] = {
    **VARIANTS["throughput-fused"],
    **VARIANTS["projections"],
}
VARIANTS["throughput-projected-sparse"] = {
    **VARIANTS["throughput-fused-sparse"],
    **VARIANTS["projections"],
}
VARIANTS["first-pair"] = {"nosia_gb10_first_pair_enabled": 1}
for suffix in ("", "-sparse"):
    VARIANTS["throughput-joined" + suffix] = {
        **VARIANTS["throughput-projected" + suffix],
        **VARIANTS["first-pair"],
    }


VARIANTS["decode-attention"] = {"nosia_gb10_decode_attention_enabled": 1}
for suffix in ("", "-sparse"):
    VARIANTS["throughput-attention" + suffix] = {
        **VARIANTS["throughput-joined" + suffix],
        **VARIANTS["decode-attention"],
    }

VARIANTS["split-mtp"] = {"nosia_split_mtp_enabled": 1}
VARIANTS["throughput-split-sparse"] = {
    **VARIANTS["throughput-attention-sparse"],
    **VARIANTS["split-mtp"],
}
VARIANTS["tail"] = {"nosia_prefix_tail_enabled": 1}
# No workload here sends min_p, so this only checks that the switch changes nothing else.
VARIANTS["fast-min-p"] = {"nosia_fast_min_p_enabled": 1}
VARIANTS["sparse-w2"] = {
    **VARIANTS["native-expert"],
    "nosia_gb10_sparse_w2_enabled": 1,
}
VARIANTS["throughput-attention-w2"] = {
    **VARIANTS["throughput-attention"],
    **VARIANTS["sparse-w2"],
}
VARIANTS["precise-prefill"] = {"nosia_precise_prefill_enabled": 1}

# NANO_Q8_DECODE changes the output, so no variant uses it. Builds with this gauge must
# report every INT4 group; older reports don't have it.
INT4_GROUPS = "nosia_decode_int4_groups"
ALL_INT4 = 15


# The workloads send a temperature and an output limit, but no min_p.
def verify_defaults(samples):
    require(
        float(samples.get("nosia_default_min_p", 0)) == 0,
        "benchmarks need NANO_DEFAULT_MIN_P=0",
    )


def is_switch(name):
    return name.startswith("nosia_") and (
        name.endswith("_enabled") or name in ("nosia_grammar_cache_mib", INT4_GROUPS)
    )


def verify_switches(version, switches, variant):
    require(variant in VARIANTS, "unknown variant")
    if version == REFERENCE:
        require(not switches and variant == "default", "unexpected switches on 7.3.0")
        return
    require(REQUIRED <= switches.keys(), "missing performance switches")
    switches = dict(switches)
    groups = switches.pop(INT4_GROUPS, ALL_INT4)
    require(
        type(groups) is int and groups == ALL_INT4,
        "benchmarks need NANO_Q8_DECODE=0",
    )
    for key, value in switches.items():
        require(
            (key.endswith("_enabled") or key == "nosia_grammar_cache_mib")
            and type(value) is int
            and value in (0, 1, 32),
            "invalid performance switch",
        )
    require(
        {k: v for k, v in switches.items() if v} == VARIANTS[variant],
        "declared variant differs from observed performance switches",
    )


# Only require counters shared by 7.3 and newer. Timing sums are in seconds.
GAUGES = {
    "context": "nosia_context_tokens",
    "sessions": "nosia_sessions",
    "snapshots_per_session": "nosia_prefix_snapshots_per_session",
    "waiting": "vllm:num_requests_waiting",
    "running": "vllm:num_requests_running",
}
TIMERS = {
    "prefill_s": "vllm:request_prefill_time_seconds",
    "first_token_s": "vllm:time_to_first_token_seconds",
    "decode_s": "vllm:request_decode_time_seconds",
    "elapsed_s": "vllm:e2e_request_latency_seconds",
}
OUTCOMES = ("completed", "cancelled", "rejected", "error")
METRICS = {
    **GAUGES,
    **{k: f'nosia_requests_total{{outcome="{k}"}}' for k in OUTCOMES},
    "computed": "nosia_prefill_computed_tokens_total",
    "prompt": "vllm:prompt_tokens_total",
    "cached": "vllm:prompt_tokens_cached_total",
    "generated": "vllm:generation_tokens_total",
    "intervals": "vllm:inter_token_latency_seconds_count",
    "proposed": "vllm:spec_decode_num_draft_tokens_total",
    "accepted": "vllm:spec_decode_num_accepted_tokens_total",
    **{k: v + "_sum" for k, v in TIMERS.items()},
    **{k + "_count": v + "_count" for k, v in TIMERS.items()},
}


def check_auth(http):
    # Reject malformed secrets before urllib can include the header in an error.
    require(
        http.KEY and re.fullmatch(r"[!-~]{32,256}", http.KEY),
        "NANO_API_KEY_FILE must contain one valid Nano key",
    )
    try:
        with http.send(http.BASE.removesuffix("/v1") + "/metrics", key=None):
            raise ValueError("refusing to benchmark public /metrics")
    except HTTPError as exc:
        with exc:
            require(exc.code == 401, "expected HTTP 401 for anonymous /metrics")


def metrics(http):
    samples = {}
    with http.send(http.BASE.removesuffix("/v1") + "/metrics") as response:
        for line in response.read().decode().splitlines():
            if line and not line.startswith("#"):
                name, value = line.rsplit(maxsplit=1)
                require(name not in samples, f"duplicate metric: {name}")
                samples[name] = value
    # 7.3 has six fixed snapshot banks and no gauge. Newer builds can vary it.
    verify_defaults(samples)
    switches = {k: int(v) for k, v in samples.items() if is_switch(k)}
    if not switches:
        samples.setdefault(GAUGES["snapshots_per_session"], "6")
    stats = {"switches": switches}
    if "nosia_sparse_draft_enabled" in switches:
        stats["sparse"] = int(samples["nosia_sparse_draft_tokens_total"])
        require(stats["sparse"] >= 0, "negative sparse proposal counter")
    for key, name in METRICS.items():
        require(name in samples, f"missing metric: {name}")
        value = (float if key in TIMERS else int)(samples[name])
        require(math.isfinite(value) and value >= 0, f"invalid metric: {name}")
        stats[key] = value
    require(not stats["running"] and not stats["waiting"], "server is busy")
    return stats


def validate_schema(text):
    expected = [
        {"city": "Paris", "mode": "train"},
        {"city": "Berlin", "mode": "bus"},
        {"city": "Rome", "mode": "plane"},
        {"city": "Paris", "mode": "train"},
    ]
    require(json.loads(text) == {"stops": expected}, "wrong or incomplete JSON route")


def validate_row(name, spec, row):
    usage = row["usage"]
    prompt = spec["prompt_tokens"]
    generated = usage["completion_tokens"]
    limit = spec["options"]["max_tokens"]
    text = row["text"]
    require(
        isinstance(text, str) and text.strip() and digest(text) == row["output_sha256"],
        f"{name}: missing text or invalid output digest",
    )
    require(
        type(generated) is int and 2 <= generated <= limit,
        f"{name}: invalid completion length",
    )
    if name == "schema":
        require(row["finish_reason"] == "stop", "incomplete JSON generation")
        validate_schema(text)
    else:
        require(
            generated == limit and row["finish_reason"] == "length",
            f"{name}: truncated output",
        )
    expected_usage = {
        "prompt_tokens": prompt,
        "completion_tokens": generated,
        "total_tokens": prompt + generated,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 0},
    }
    require(
        canonical(usage) == canonical(expected_usage),
        f"{name}: invalid usage or cache hit",
    )

    # One uninterrupted window per request, including the six warmups.
    # A job can start and finish between two apparently idle scrapes.
    m = row["metrics"]
    expected = {
        **dict.fromkeys((*GAUGES, *OUTCOMES), 0),
        **{k + "_count": 1 for k in TIMERS},
        "completed": 1,
        "computed": prompt,
        "prompt": prompt,
        "cached": 0,
        "generated": generated,
        "intervals": generated - 1,
    }
    require(m.keys() == METRICS.keys(), f"{name}: incomplete metrics")
    for k, value in expected.items():
        require(
            type(m[k]) is int and m[k] == value,
            f"{name}: unexpected {METRICS[k]} delta; check server isolation",
        )
    require(
        type(m["accepted"]) is type(m["proposed"]) is int
        and 0 <= m["accepted"] <= min(m["proposed"], generated - 1),
        f"{name}: invalid MTP counters",
    )
    wall = row["client_elapsed_s"]
    require(
        all(
            type(t) in (float, int) and 0 < t < math.inf
            for t in (wall, *(m[k] for k in TIMERS))
        )
        and m["prefill_s"] <= m["first_token_s"] + 1e-6
        and m["first_token_s"] + m["decode_s"] <= m["elapsed_s"] + 1e-6
        and m["elapsed_s"] <= wall + 0.001,
        f"{name}: inconsistent timing",
    )
    # The prefill emits one token. Decode spans the remaining N-1 intervals,
    # including speculative batches. Neither HTTP time nor TTFT is decode.
    rates = {
        "prompt_tokens_s": prompt / m["prefill_s"],
        "decode_tokens_s": (generated - 1) / m["decode_s"],
        "end_to_end_tokens_s": generated / wall,
    }
    require(all(math.isfinite(v) for v in rates.values()), f"{name}: invalid rate")
    return rates


def measure(http, name, spec, cold, before, clock):
    salt = token_hex(16)
    body = {**spec["options"], "cache_salt": salt}
    route = "/chat/completions"
    if name in cold:
        route = "/completions"
        body["prompt"] = cold[name]
    start = clock()
    with http.send(http.BASE + route, body) as response:
        raw = response.read()
    wall = clock() - start
    after = metrics(http)
    require(after["switches"] == before["switches"], "switches changed during run")
    data = json.loads(raw)
    require(
        data["model"] == MODEL and len(data["choices"]) == 1, "wrong model or choices"
    )
    choice = data["choices"][0]
    require(choice["index"] == 0, "unexpected choice")
    if name in cold:
        text = choice["text"]
    else:
        message = choice["message"]
        require(
            not message.get("reasoning_content") and not message.get("tool_calls"),
            f"{name}: expected text only",
        )
        text = message["content"]
    row = {
        "salt_sha256": digest(salt),
        "usage": data["usage"],
        "finish_reason": choice["finish_reason"],
        "text": text,
        "output_sha256": digest(text),
        "client_elapsed_s": wall,
        "metrics": {k: after[k] - before[k] for k in METRICS},
    }
    if "sparse" in before:
        row["sparse_proposed"] = after["sparse"] - before["sparse"]
    row.update(validate_row(name, spec, row))
    return row, after


def check_run(label, commit, repeats):
    require(isinstance(label, str) and label.strip(), "empty label")
    require(re.fullmatch(r"[a-fA-F0-9]{7,40}", commit), "expected Git commit SHA")
    require(
        type(repeats) is int and repeats >= 5, "need at least five repeats per series"
    )


def check_profile(settings):
    context, sessions = settings["context"], settings["sessions"]
    snapshots = settings["snapshots_per_session"]
    limits = {270336: 8, 524288: 4, 1048576: 2}
    require(
        type(context) is type(sessions) is type(snapshots) is int
        and context in limits
        and (1 if context == 1048576 else 2) <= sessions <= limits[context]
        and snapshots in (2, 6),
        "invalid context, session count or snapshot count",
    )


def parity(name, left, right):
    require(
        left["output_sha256"] == right["output_sha256"]
        and left["usage"] == right["usage"],
        f"{name}: output or token count parity failure",
    )


def benchmark(
    http,
    label,
    commit,
    repeats,
    *,
    variant="default",
    clock=time.perf_counter,
    verbose=False,
):
    check_run(label, commit, repeats)
    check_auth(http)
    before = metrics(http)
    check_profile(before)
    with http.send(http.BASE.removesuffix("/v1") + "/version") as response:
        version = json.load(response)
    require(version["engine"] == "nosia-nano", "wrong engine")
    verify_switches(version["version"], before["switches"], variant)
    if version["version"] != REFERENCE:
        require(
            "nosia_sparse_draft_enabled" in before["switches"],
            "missing sparse draft switch",
        )
    specs, cold, protocol = workloads(http, before["context"])
    settings = {
        "protocol": protocol,
        "toolchain": os.environ.get(
            "NANO_BENCH_TOOLCHAIN", "Rust 1.100.0, CUDA 13.0.2"
        ),
        "checkpoint": os.environ.get(
            "NANO_BENCH_CHECKPOINT", "9cd610c3f4de49ebdaed5ca745acee74757713d6"
        ),
        "flags": os.environ.get("NANO_BENCH_FLAGS", "release, FP4, MTP"),
        "context": before["context"],
        "sessions": before["sessions"],
        "snapshots_per_session": before["snapshots_per_session"],
        "repeats": repeats,
        "workloads": specs,
    }
    warmup = {}

    def batch(stage):
        nonlocal before
        rows = {}
        for name in CASES:
            if verbose:
                print(f"{label} {stage}: {name}", file=sys.stderr)
            require(before == metrics(http), "other inference between requests")
            row, before = measure(http, name, specs[name], cold, before, clock)
            if warmup:
                parity(name, warmup[name], row)
            rows[name] = row
        return rows

    warmup = batch("warmup")
    report = {
        "label": label,
        "commit": commit,
        "version": version["version"],
        "variant": variant,
        "switches": before["switches"],
        "settings": settings,
        "warmup": warmup,
        "series": [
            [batch(f"series {s + 1}, round {r + 1}/{repeats}") for r in range(repeats)]
            for s in range(2)
        ],
    }
    validate(report, set())
    return report


def validate(report, salts):
    settings = report["settings"]
    repeats = settings["repeats"]
    check_run(report["label"], report["commit"], repeats)
    require(
        re.fullmatch(r"Nosia Nano \d+\.\d+\.\d+.*", report["version"]),
        "invalid version",
    )
    check_profile(settings)
    protocol = settings["protocol"]
    require(
        type(protocol) is int and protocol in (2, 3), "unsupported performance report"
    )
    require(
        protocol == 2 or report["version"] != REFERENCE,
        "7.3.0 does not show the schema",
    )
    verify_switches(report["version"], report["switches"], report["variant"])
    for k in ("checkpoint", "flags", "toolchain"):
        require(isinstance(settings[k], str) and settings[k].strip(), f"missing {k}")
    specs = settings["workloads"]
    require(specs.keys() == set(CASES), "wrong workload set")
    for name, spec in specs.items():
        size = spec["prompt_tokens"]
        require(
            type(size) is int
            and 0 < size <= settings["context"] - options(name)["max_tokens"]
            and size == PREFILL.get(name, size)
            and re.fullmatch("[0-9a-f]{64}", spec["prompt_sha256"])
            and canonical(spec["options"]) == canonical(options(name)),
            f"{name}: invalid prompt or sampling settings",
        )
    series = report["series"]
    require(
        len(series) == 2 and all(len(group) == repeats for group in series),
        "need two complete series",
    )
    for batch in [report["warmup"], *series[0], *series[1]]:
        require(batch.keys() == specs.keys(), "incomplete round")
        for name, row in batch.items():
            salt = row["salt_sha256"]
            require(
                re.fullmatch("[0-9a-f]{64}", salt) and salt not in salts,
                "invalid or repeated salt",
            )
            salts.add(salt)
            rates = validate_row(name, specs[name], row)
            speculative = name != "schema" or bool(
                report["switches"].get("nosia_constrained_mtp_enabled")
            )
            require(
                (row["metrics"]["proposed"] > 0) == speculative,
                f"{name}: unexpected MTP activity",
            )
            metrics = row["metrics"]
            if name == "schema" and speculative:
                # Each call returns one target and at most one extra ID.
                # Only a final one-token budget can bypass the pair verifier.
                solo = metrics["intervals"] - metrics["proposed"] - metrics["accepted"]
                require(
                    solo == 0
                    or (
                        solo == 1
                        and metrics["generated"] == options(name)["max_tokens"]
                    ),
                    "inconsistent paired verifier counters",
                )
            sparse = row.get("sparse_proposed", 0)
            require(
                type(sparse) is int
                and 0 <= sparse <= metrics["proposed"]
                and (sparse > 0)
                == (
                    name == "schema"
                    and bool(report["switches"].get("nosia_sparse_draft_enabled"))
                ),
                f"{name}: inconsistent sparse proposal count",
            )
            require(
                all(row[k] == value for k, value in rates.items()),
                f"{name}: incorrect rate",
            )
            parity(name, report["warmup"][name], row)


def summarize(series, name):
    rows = [batch[name] for batch in series]
    proposed = sum(row["metrics"]["proposed"] for row in rows)
    accepted = sum(row["metrics"]["accepted"] for row in rows)
    return {
        **{k: median(row["metrics"][k] for row in rows) for k in TIMERS},
        **{
            k: median(row[k] for row in rows)
            for k in (
                "client_elapsed_s",
                "prompt_tokens_s",
                "decode_tokens_s",
                "end_to_end_tokens_s",
            )
        },
        "mtp_proposed": proposed,
        "mtp_accepted": accepted,
        "mtp_acceptance": accepted / proposed if proposed else None,
        **(
            {"sparse_proposed": sum(row["sparse_proposed"] for row in rows)}
            if all("sparse_proposed" in row for row in rows)
            else {}
        ),
    }


def compare(ref, new, targets=None, variant="default"):
    protocol = ref["settings"]["protocol"]
    require(
        new["settings"]["protocol"] == protocol,
        "reports use different benchmark protocols",
    )
    if protocol == 2:
        require(ref["version"] == REFERENCE, "reference must be Nosia Nano 7.3.0")
    require(
        ref["variant"] == "default", "reference must use the default configuration"
    )
    require(
        protocol == 2 or ref["settings"]["snapshots_per_session"] == 6,
        "reference must keep six snapshots per session",
    )
    require(new["variant"] == variant, "different variant under test")
    targets = targets or CASES
    require(set(targets) <= set(CASES), "unknown target")
    salts = set()
    validate(ref, salts)
    validate(new, salts)
    require(
        canonical(ref["settings"]) == canonical(new["settings"]),
        "different run settings",
    )
    matched = {}
    for name, spec in ref["settings"]["workloads"].items():
        row = ref["warmup"][name]
        parity(name, row, new["warmup"][name])
        matched[name] = {
            "prompt_sha256": spec["prompt_sha256"],
            "prompt_tokens": spec["prompt_tokens"],
            "output_sha256": row["output_sha256"],
            "completion_tokens": row["usage"]["completion_tokens"],
        }
    reasons = []
    series = []
    for i, (left, right) in enumerate(zip(ref["series"], new["series"]), 1):
        results = {}
        for name in CASES:
            baseline = summarize(left, name)
            candidate = summarize(right, name)
            metric = "prompt_tokens_s" if name in PREFILL else "decode_tokens_s"
            gain = 100 * (candidate[metric] / baseline[metric] - 1)
            minimum = 3 if name in targets else -2
            if gain < minimum - 1e-9:
                reasons.append(
                    f"series {i} {name}: {gain:+.4f}% (need >= {minimum:+d}%)"
                )
            results[name] = {
                "metric": metric,
                "gain_pct": gain,
                "reference": baseline,
                "candidate": candidate,
            }
        series.append(results)
    return {
        "verdict": "inconclusive" if reasons else "pass",
        "reasons": reasons,
        "targets": list(targets),
        "reference": {
            k: ref[k] for k in ("label", "commit", "version", "switches", "variant")
        },
        "candidate": {
            k: new[k] for k in ("label", "commit", "version", "switches", "variant")
        },
        "repeats": ref["settings"]["repeats"],
        "workloads": matched,
        "series": series,
    }


def self_test():
    """Exercise the HTTP protocol and comparison offline, without credentials."""
    from copy import deepcopy
    from io import BytesIO
    from types import SimpleNamespace
    from unittest import TestCase

    test = TestCase()

    def run(candidate=False, fault=None, shown=False):
        # shown: a release that shows the response_format schema to the model.
        stats = {
            "nosia_context_tokens": 524288,
            "nosia_sessions": 4,
            "vllm:num_requests_running": int(fault == "busy"),
            "vllm:num_requests_waiting": 0,
            "nosia_prefill_computed_tokens_total": 300,
            "vllm:prompt_tokens_total": 345,
            "vllm:prompt_tokens_cached_total": 45,
            "vllm:generation_tokens_total": 100,
            "vllm:spec_decode_num_draft_tokens_total": 100,
            "vllm:spec_decode_num_accepted_tokens_total": 34,
            "vllm:inter_token_latency_seconds_count": 98,
        }
        for outcome in ("completed", "rejected", "cancelled", "error"):
            stats[f'nosia_requests_total{{outcome="{outcome}"}}'] = 2
        for name in (
            "request_prefill_time",
            "time_to_first_token",
            "request_decode_time",
            "e2e_request_latency",
        ):
            stats[f"vllm:{name}_seconds_sum"] = 10
            stats[f"vllm:{name}_seconds_count"] = 2
        if candidate or shown:
            stats["nosia_prefix_snapshots_per_session"] = 6
            stats["nosia_constrained_mtp_enabled"] = int(fault == "hidden pairs")
            stats["nosia_sparse_draft_enabled"] = 0
            stats["nosia_sparse_draft_tokens_total"] = 0
            if fault == "missing sparse":
                del stats["nosia_sparse_draft_enabled"]
            stats["nosia_parallel_masks_enabled"] = 0
            stats["nosia_partial_top_k_enabled"] = 0
            stats["nosia_fast_top_k_enabled"] = 0
            stats["nosia_fused_prefill_enabled"] = 0
            if fault != "missing native":
                stats["nosia_native_expert_enabled"] = 0
            stats["nosia_grammar_cache_mib"] = 0
            if fault == "missing switch":
                del stats["nosia_parallel_masks_enabled"]
        calls = []
        probes = []
        now = 0

        def response(data):
            return BytesIO(json.dumps(data).encode())

        def send(url, body=None, *, key="fixture"):
            nonlocal now
            path = url.removeprefix("http://offline")
            if key is None:
                test.assertEqual(path, "/metrics")
                probes.append(path)
                if fault != "public":
                    raise HTTPError(url, 401, "", {"WWW-Authenticate": "Bearer"}, None)
            if path == "/metrics":
                samples = dict(stats)
                if fault == "missing":
                    del samples["vllm:generation_tokens_total"]
                if fault == "nan":
                    samples["vllm:request_decode_time_seconds_sum"] = "NaN"
                lines = "".join(f"{k} {v}\n" for k, v in samples.items())
                return BytesIO(("# TYPE nosia_sessions gauge\n" + lines).encode())
            if path == "/version":
                version = "7.4.0" if candidate else "7.3.0"
                if shown:
                    version = "10.4.0" if candidate else "10.3.0"
                return response(
                    {"engine": "nosia-nano", "version": "Nosia Nano " + version}
                )
            if path == "/v1/tokenize":
                if fault == "during setup":
                    stats['nosia_requests_total{outcome="cancelled"}'] += 1
                if not shown:
                    body = {k: v for k, v in body.items() if k != "response_format"}
                ids = [1000 + b for b in json.dumps(body, sort_keys=True).encode()]
                return response(
                    {"tokens": ids, "count": len(ids), "max_model_len": 524288}
                )
            calls.append(body)
            schema = "response_format" in body
            chat = path == "/v1/chat/completions"
            if chat:
                test.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
                prompt = {k: body[k] for k in ("messages", "chat_template_kwargs")}
                if schema and shown:
                    prompt["response_format"] = body["response_format"]
                size = len(json.dumps(prompt, sort_keys=True).encode())
            else:
                test.assertEqual(path, "/v1/completions")
                size = len(body["prompt"])
                test.assertIn(size, (4096, 32768))
            test.assertEqual(body["ignore_eos"], not schema)
            text = "A coastal station"
            if schema:
                test.assertTrue(body["response_format"]["json_schema"]["strict"])
                stops = [
                    {"city": "Paris", "mode": "train"},
                    {"city": "Berlin", "mode": "bus"},
                    {"city": "Rome", "mode": "plane"},
                    {"city": "Paris", "mode": "train"},
                ]
                if fault == "schema":
                    stops.pop()
                if fault == "wrong route":
                    stops.reverse()
                text = json.dumps({"stops": stops})
            output = 49 if schema else body["max_tokens"]
            prefill = size / (8192 if candidate else 4096)
            decode = (output - 1) / (128 if candidate else 64)
            first = prefill + 0.125
            elapsed = first + decode + 0.0625
            now += elapsed + 0.25
            for name, value in (
                ("request_prefill_time", prefill),
                ("time_to_first_token", first),
                ("request_decode_time", decode),
                ("e2e_request_latency", elapsed),
            ):
                stats[f"vllm:{name}_seconds_sum"] += value
                stats[f"vllm:{name}_seconds_count"] += 1
            stats['nosia_requests_total{outcome="completed"}'] += 1
            stats["nosia_prefill_computed_tokens_total"] += size
            stats["vllm:prompt_tokens_total"] += size
            stats["vllm:generation_tokens_total"] += output
            stats["vllm:inter_token_latency_seconds_count"] += output - 1
            if (not schema and fault != "missing MTP") or (
                schema and fault == "unexpected MTP"
            ):
                stats["vllm:spec_decode_num_draft_tokens_total"] += 6
                stats["vllm:spec_decode_num_accepted_tokens_total"] += 3
            if fault in stats:
                stats[fault] += 1
            choice = {"index": 0, "finish_reason": "stop" if schema else "length"}
            if chat:
                choice["message"] = {"role": "assistant", "content": text}
            else:
                choice["text"] = text
            return response(
                {
                    "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                    "choices": [choice],
                    "usage": {
                        "prompt_tokens": size,
                        "completion_tokens": output,
                        "total_tokens": size + output,
                        "prompt_tokens_details": {"cached_tokens": int(fault == "hit")},
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                }
            )

        key = "fixture" * 6
        if fault == "bad key":
            key += "\nsecond line"
        http = SimpleNamespace(BASE="http://offline/v1", KEY=key, send=send)
        label = "candidate" if candidate else "reference"
        commit = ("b" if candidate else "a") * 40
        report = benchmark(http, label, commit, 5, clock=lambda: now)
        test.assertEqual(probes, ["/metrics"])
        test.assertEqual(len(calls), 66)
        test.assertEqual(len({body["cache_salt"] for body in calls}), 66)
        test.assertEqual(len({body["seed"] for body in calls}), 6)
        test.assertEqual(sum(body["top_k"] == 40 for body in calls), 33)
        test.assertNotIn(key, json.dumps(report))
        return json.loads(json.dumps(report))

    ref, new = run(), run(True)
    summary = compare(ref, new)
    test.assertEqual(summary["verdict"], "pass")
    test.assertEqual(len(summary["series"]), 2)
    test.assertEqual(summary["workloads"]["prefill_32k"]["prompt_tokens"], 32768)
    test.assertEqual(summary["workloads"]["schema"]["completion_tokens"], 49)
    test.assertEqual(
        summary["workloads"]["code"]["output_sha256"], digest("A coastal station")
    )
    first = summary["series"][0]
    cold = first["prefill_4k"]["reference"]
    test.assertEqual(cold["prompt_tokens_s"], 4096)
    test.assertEqual(cold["first_token_s"], 1.125)
    test.assertEqual(cold["elapsed_s"], 1.1875 + 7 / 64)
    test.assertEqual(first["decode"]["reference"]["decode_tokens_s"], 64)
    test.assertEqual(first["schema"]["candidate"]["decode_tokens_s"], 128)
    test.assertIsNone(first["schema"]["reference"]["mtp_acceptance"])
    test.assertEqual(first["code"]["candidate"]["mtp_acceptance"], 0.5)
    test.assertEqual(first["prose"]["gain_pct"], 100)
    test.assertEqual(ref["settings"].get("snapshots_per_session"), 6)
    with test.assertRaisesRegex(ValueError, "7.3.0"):
        compare(dict(ref, version="Nosia Nano 7.4.0"), new)
    test.assertEqual(ref["settings"]["protocol"], 2)
    test.assertEqual(new["settings"]["protocol"], 2)
    base, later = run(shown=True), run(True, shown=True)
    test.assertEqual(base["settings"]["protocol"], 3)
    test.assertEqual(compare(base, later)["verdict"], "pass")
    test.assertGreater(
        base["settings"]["workloads"]["schema"]["prompt_tokens"],
        ref["settings"]["workloads"]["schema"]["prompt_tokens"],
    )
    for left, right in ((ref, later), (base, new)):
        with test.assertRaisesRegex(ValueError, "protocols"):
            compare(left, right, ["decode"])
    with test.assertRaisesRegex(ValueError, "does not show"):
        validate(dict(base, version=REFERENCE, switches={}), set())
    for protocol in (1, 4, 3.0, True, None):
        bad = dict(base, settings={**base["settings"], "protocol": protocol})
        with test.assertRaisesRegex(ValueError, "unsupported"):
            validate(bad, set())
    tuned = deepcopy(base)
    tuned["variant"] = "native-expert"
    tuned["switches"].update(VARIANTS["native-expert"])
    validate(tuned, set())
    with test.assertRaisesRegex(ValueError, "default configuration"):
        compare(tuned, later)
    # NANO_PREFIX_POLICY=last keeps two snapshots and is not the default.
    last = [deepcopy(report) for report in (base, later)]
    for report in last:
        report["settings"]["snapshots_per_session"] = 2
        validate(report, set())
    with test.assertRaisesRegex(ValueError, "six snapshots"):
        compare(*last)
    for fault in (
        "hidden pairs",
        "missing sparse",
        "missing switch",
        "missing native",
        "missing MTP",
        "unexpected MTP",
    ):
        with test.assertRaises(ValueError, msg=fault):
            run(True, fault=fault)
    with test.assertRaises(ValueError):
        compare(ref, dict(new, switches={"nosia_constrained_mtp_enabled": 1}))
    declared = deepcopy(new)
    declared["variant"] = "pairs"
    declared["switches"].update(VARIANTS["pairs"])
    with test.assertRaises(ValueError):
        compare(ref, declared)
    with test.assertRaises(ValueError):
        compare(ref, declared, variant="pairs")
    for batch in [declared["warmup"], *declared["series"][0], *declared["series"][1]]:
        batch["schema"]["metrics"].update(proposed=6, accepted=3)
    with test.assertRaisesRegex(ValueError, "paired"):
        compare(ref, declared, variant="pairs")
    for batch in [declared["warmup"], *declared["series"][0], *declared["series"][1]]:
        batch["schema"]["metrics"].update(proposed=25, accepted=23)
    test.assertEqual(compare(ref, declared, variant="pairs")["verdict"], "pass")
    # Any Q8 mask fails, whatever the declared variant. A report without the gauge is older.
    for mode in ("default", "precise-prefill"):
        candidate = deepcopy(new)
        candidate["variant"] = mode
        candidate["switches"].update(VARIANTS[mode])
        test.assertNotIn(INT4_GROUPS, candidate["switches"])
        validate(candidate, set())
        candidate["switches"][INT4_GROUPS] = ALL_INT4
        validate(candidate, set())
        test.assertEqual(compare(ref, candidate, variant=mode)["verdict"], "pass")
        for groups in (5, 1, 0, True, 15.0, None):
            candidate["switches"][INT4_GROUPS] = groups
            with test.assertRaisesRegex(ValueError, "NANO_Q8_DECODE"):
                validate(candidate, set())
    for mode, control, flag in (
        ("kernels", new, "nosia_gb10_kernels_enabled"),
        ("gb10", declared, "nosia_gb10_kernels_enabled"),
        ("shared-int4", new, "nosia_shared_int4_enabled"),
        ("gb10-int4", declared, "nosia_shared_int4_enabled"),
    ):
        candidate = deepcopy(control)
        candidate["variant"] = mode
        if mode.startswith("gb10"):
            candidate["switches"].update(VARIANTS["gb10"])
        candidate["switches"][flag] = 1
        test.assertEqual(compare(ref, candidate, variant=mode)["verdict"], "pass")
        for changed in (0, 32, True, None):
            candidate["switches"][flag] = changed
            with test.assertRaises(ValueError):
                compare(ref, candidate, variant=mode)
        del candidate["switches"][flag]
        with test.assertRaises(ValueError):
            compare(ref, candidate, variant=mode)
    previous = deepcopy(declared)
    del previous["switches"]["nosia_sparse_draft_enabled"]
    test.assertEqual(compare(ref, previous, variant="pairs")["verdict"], "pass")
    sparse = deepcopy(declared)
    sparse["variant"] = "sparse-draft"
    with test.assertRaises(ValueError):
        compare(ref, sparse, variant="sparse-draft")
    sparse["switches"]["nosia_sparse_draft_enabled"] = 1
    with test.assertRaisesRegex(ValueError, "sparse"):
        compare(ref, sparse, variant="sparse-draft")
    for batch in [sparse["warmup"], *sparse["series"][0], *sparse["series"][1]]:
        batch["schema"]["sparse_proposed"] = 24
    test.assertEqual(compare(ref, sparse, variant="sparse-draft")["verdict"], "pass")
    for mode, control in (
        ("pipeline", new),
        ("throughput", declared),
        ("throughput-sparse", sparse),
    ):
        trial = deepcopy(control)
        trial["variant"] = mode
        if mode != "pipeline":
            trial["switches"].update(VARIANTS["gb10-int4"])
        trial["switches"]["nosia_gb10_pipeline_enabled"] = 1
        test.assertEqual(compare(ref, trial, variant=mode)["verdict"], "pass")
        for flag, value in trial["switches"].items():
            if value:
                off = dict(trial, switches={**trial["switches"], flag: 0})
                with test.assertRaises(ValueError):
                    compare(ref, off, variant=mode)
        trial["warmup"]["schema"]["sparse_proposed"] = int(mode != "throughput-sparse")
        with test.assertRaisesRegex(ValueError, "sparse"):
            compare(ref, trial, variant=mode)
    for count in (False, 0, 26, 1.0):
        bad = deepcopy(sparse)
        bad["series"][1][4]["schema"]["sparse_proposed"] = count
        with test.assertRaisesRegex(ValueError, "sparse"):
            compare(ref, bad, variant="sparse-draft")
    for mode, control in (
        ("fusion", new),
        ("throughput-fused", declared),
        ("throughput-fused-sparse", sparse),
    ):
        trial = deepcopy(control)
        trial["variant"] = mode
        if mode != "fusion":
            trial["switches"].update(VARIANTS["throughput"])
        trial["switches"]["nosia_gb10_fusion_enabled"] = 1
        test.assertEqual(compare(ref, trial, variant=mode)["verdict"], "pass")
        for invalid in (False, 0, 32, 0.5):
            trial["switches"]["nosia_gb10_fusion_enabled"] = invalid
            with test.assertRaises(ValueError):
                compare(ref, trial, variant=mode)
    for mode, control in (
        ("projections", new),
        ("throughput-projected", declared),
        ("throughput-projected-sparse", sparse),
    ):
        trial = deepcopy(control)
        trial["variant"] = mode
        if mode != "projections":
            trial["switches"].update(VARIANTS["throughput-fused"])
        trial["switches"]["nosia_gb10_projections_enabled"] = 1
        test.assertEqual(compare(ref, trial, variant=mode)["verdict"], "pass")
        for invalid in (False, 0, 32, 0.5):
            trial["switches"]["nosia_gb10_projections_enabled"] = invalid
            with test.assertRaises(ValueError):
                compare(ref, trial, variant=mode)
    for mode, control in (
        ("first-pair", new),
        ("throughput-joined", declared),
        ("throughput-joined-sparse", sparse),
    ):
        trial = deepcopy(control)
        trial["variant"] = mode
        if mode != "first-pair":
            trial["switches"].update(VARIANTS["throughput-projected"])
        trial["switches"]["nosia_gb10_first_pair_enabled"] = 1
        test.assertEqual(compare(ref, trial, variant=mode)["verdict"], "pass")
        for invalid in (False, 0, 32, 0.5):
            trial["switches"]["nosia_gb10_first_pair_enabled"] = invalid
            with test.assertRaises(ValueError):
                compare(ref, trial, variant=mode)
    for mode, control in (
        ("decode-attention", new),
        ("throughput-attention", declared),
        ("throughput-attention-sparse", sparse),
    ):
        trial = deepcopy(control)
        trial["variant"] = mode
        if mode != "decode-attention":
            trial["switches"].update(VARIANTS["throughput-joined"])
        trial["switches"]["nosia_gb10_decode_attention_enabled"] = 1
        test.assertEqual(compare(ref, trial, variant=mode)["verdict"], "pass")
        for invalid in (False, 0, 32, 0.5):
            trial["switches"]["nosia_gb10_decode_attention_enabled"] = invalid
            with test.assertRaises(ValueError):
                compare(ref, trial, variant=mode)
    sparse["switches"]["nosia_constrained_mtp_enabled"] = 0
    with test.assertRaises(ValueError):
        compare(ref, sparse, variant="sparse-draft")
    for mode in ("native-expert", "combined"):
        candidate = deepcopy(declared if mode == "combined" else new)
        candidate["variant"] = mode
        candidate["switches"].update(VARIANTS[mode])
        test.assertEqual(compare(ref, candidate, variant=mode)["verdict"], "pass")
        candidate["switches"]["nosia_native_expert_enabled"] = 0
        with test.assertRaises(ValueError):
            compare(ref, candidate, variant=mode)

    for fault in (
        "public",
        "bad key",
        "busy",
        "nan",
        "missing",
        "during setup",
        "hit",
        "schema",
        "wrong route",
        "vllm:num_requests_waiting",
        'nosia_requests_total{outcome="completed"}',
        'nosia_requests_total{outcome="cancelled"}',
        'nosia_requests_total{outcome="error"}',
        'nosia_requests_total{outcome="rejected"}',
        "nosia_prefill_computed_tokens_total",
        "vllm:generation_tokens_total",
        "vllm:prompt_tokens_cached_total",
        "vllm:time_to_first_token_seconds_count",
        "vllm:inter_token_latency_seconds_count",
    ):
        with test.assertRaises(ValueError, msg=fault):
            run(fault=fault)

    for path, value in (
        ("commit", "unknown"),
        ("settings.sessions", 2),
        ("settings.snapshots_per_session", 2),
        ("settings.checkpoint", "other"),
        ("settings.flags", "other"),
        ("settings.toolchain", "other"),
        ("settings.workloads.code.prompt_sha256", "d" * 64),
        ("settings.workloads.code.options.seed", 12345),
        ("settings.workloads.code.options.temperature", 1),
        ("settings.repeats", 4),
        ("warmup.code.output_sha256", "x"),
        ("series.1", []),
        ("series.1.0.decode.decode_tokens_s", 42),
        ("series.0.2.decode.text", "changed"),
        ("series.1.4.prose.usage.completion_tokens", 64),
        ("series.0.2.schema.finish_reason", "length"),
        ("series.0.0.schema.metrics.proposed", -1),
        ("series.0.0.schema.metrics.accepted", 7),
        ("series.1.4.schema.metrics.decode_s", 0),
        ("series.1.4.code.metrics.first_token_s", 0.0001),
        ("series.1.4.code.metrics.elapsed_s", 0.02),
        ("series.1.4.code.metrics.prefill_s", float("inf")),
        ("series.1.4.prose.client_elapsed_s", float("nan")),
        ("series.0.0.prefill_4k.usage.completion_tokens_details.reasoning_tokens", 1),
    ):
        invalid = deepcopy(new)
        target = invalid
        *keys, field = [int(k) if k.isdigit() else k for k in path.split(".")]
        for key in keys:
            target = target[key]
        target[field] = value
        with test.assertRaises(ValueError, msg=path):
            compare(ref, invalid)
    with test.assertRaises(ValueError):
        compare(ref, ref)
    other = deepcopy(new)
    for batch in [other["warmup"], *other["series"][0], *other["series"][1]]:
        batch["decode"].update(text="other", output_sha256=digest("other"))
    with test.assertRaisesRegex(ValueError, "parity"):
        compare(ref, other)

    def threshold(rate, targets):
        changed = deepcopy(new)
        for batch in changed["series"][1][:3]:
            row = batch["code"]
            row["metrics"]["decode_s"] = 127 / (64 * rate)
            row["metrics"]["elapsed_s"] = 3
            row["client_elapsed_s"] = 3.25
            row["decode_tokens_s"] = 127 / row["metrics"]["decode_s"]
            row["end_to_end_tokens_s"] = 128 / 3.25
        return compare(ref, changed, targets)["verdict"]

    test.assertEqual(threshold(1.03, ["code"]), "pass")
    test.assertEqual(threshold(1.029, ["code"]), "inconclusive")
    test.assertEqual(threshold(0.98, ["schema"]), "pass")
    test.assertEqual(threshold(0.979, ["schema"]), "inconclusive")
    print("performance self-test passed")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="run offline fixtures")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("REF", "NEW"))
    mode.add_argument("--output", type=Path, help="write a new live report")
    parser.add_argument("--commit")
    parser.add_argument("--label")
    parser.add_argument("--variant", choices=VARIANTS, default="default")
    parser.add_argument("--repeats", type=int)
    parser.add_argument(
        "--target",
        choices=CASES,
        action="append",
        help="comparison target; repeat for multiple workloads",
    )
    args = parser.parse_args()
    if args.target and not args.compare:
        parser.error("--target requires --compare")
    if not args.output and any(
        arg is not None for arg in (args.commit, args.label, args.repeats)
    ):
        parser.error("--commit, --label and --repeats require --output")
    if args.self_test:
        return self_test()
    try:
        if args.compare:
            ref, new = (json.loads(path.read_text()) for path in args.compare)
            summary = compare(ref, new, args.target, variant=args.variant)
            print(json.dumps(summary, indent=2, allow_nan=False))
            return int(summary["verdict"] != "pass")
        if not args.commit or not args.label:
            parser.error("--output requires --commit and --label")
        repeats = 5 if args.repeats is None else args.repeats
        check_run(args.label, args.commit, repeats)
        if args.output.exists() or args.output.is_symlink():
            parser.error(f"{args.output} already exists")

        # Offline comparisons and tests never load credentials.
        import nano_http

        report = benchmark(
            nano_http,
            args.label,
            args.commit,
            repeats,
            variant=args.variant,
            verbose=True,
        )
        data = json.dumps(report, indent=2, allow_nan=False)
        with args.output.open("x") as out:
            print(data, file=out)
        print(f"Wrote {args.output}")
    except (
        OSError,
        HTTPException,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
    ) as exc:
        parser.exit(2, f"hard failure: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
