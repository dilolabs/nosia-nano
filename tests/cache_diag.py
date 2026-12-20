"""Live prefix cache reuse and miss diagnostic on one idle HTTP server.

    python3 tests/cache_diag.py --prompt-tokens 8192 --output cache-diag.json
    python3 tests/cache_diag.py --self-test

Use NANO_BASE_URL and NANO_API_KEY_FILE as in nano_http.py. The report covers
cold prefill, exact replay, an aligned continuation verified against a fresh
one-shot cold control, a prompt-end continuation from a non-window-aligned
source checkpoint (883+3) compared across warm, peer and active-source fork at
the same kept boundary with the one-shot cold control reported separately,
descending partial edits, a fresh-salt miss, a prompt_logprobs=0 score miss and
an active-source fork. For unaligned continuations the shifted suffix starts at
the prompt-end checkpoint, so the reference-documented FP chunk-boundary caveat
applies against one-shot cold while same-split reuse must match identically.
Every request checks the /metrics counter deltas against its usage and
attributes the admitted reuse decision kind and cold miss reason labels. The
server must be idle with at least two sessions.
"""

import argparse
import json
import math
import secrets
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

BLOCK = 2048
SHORT_TOKENS = 883
FORK_SOURCE_TOKENS = 64
PREAMBLE = "The tide rises and falls. The shore is quiet. "
QUESTION = "\nWrite a detailed explanation of the causes of tides."

QUERIES = "vllm:prefix_cache_queries_total"
HITS = "vllm:prefix_cache_hits_total"
PROMPT_COUNTER = "vllm:prompt_tokens_total"
CACHED_COUNTER = "vllm:prompt_tokens_cached_total"
COMPUTED_COUNTER = "nosia_prefill_computed_tokens_total"
COPY_COUNT = "nosia_prefix_copy_seconds_count"
COPY_SECONDS = "nosia_prefix_copy_seconds_sum"
RUNNING = "vllm:num_requests_running"
WAITING = "vllm:num_requests_waiting"
SESSIONS = "nosia_sessions"
REUSE = "nosia_prefix_reuse_requests_total"
MISS = "nosia_prefix_miss_total"
REUSE_KINDS = ("cold", "exact", "partial", "fork")
MISS_REASONS = (
    "no-checkpoint",
    "salt-or-client-mismatch",
    "image-uncacheable",
    "score-fresh-prefill",
    "partial-final-unusable-for-continuation",
)


def reuse_series(kind):
    return f'{REUSE}{{kind="{kind}"}}'


def miss_series(reason):
    return f'{MISS}{{reason="{reason}"}}'


REQUIRED_METRICS = (
    QUERIES,
    HITS,
    PROMPT_COUNTER,
    CACHED_COUNTER,
    COMPUTED_COUNTER,
    COPY_COUNT,
    COPY_SECONDS,
    RUNNING,
    WAITING,
    SESSIONS,
    *(reuse_series(kind) for kind in REUSE_KINDS),
    *(miss_series(reason) for reason in MISS_REASONS),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metrics_url(http):
    return http.BASE.removesuffix("/v1") + "/metrics"


def snapshot(http):
    with http.send(metrics_url(http)) as response:
        text = response.read().decode()
    samples = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, value = line.rsplit(maxsplit=1)
        try:
            samples[name] = int(value)
        except ValueError:
            samples[name] = float(value)
    missing = [name for name in REQUIRED_METRICS if name not in samples]
    if missing:
        raise ValueError(f"missing metric: {missing[0]}")
    for name in REQUIRED_METRICS:
        value = samples[name]
        require(
            isinstance(value, (int, float))
            and math.isfinite(value)
            and value >= 0,
            f"invalid metric: {name}",
        )
    return samples


def check_idle(samples):
    require(
        samples[RUNNING] == 0 and samples[WAITING] == 0,
        "server is not idle; stop other inference first",
    )
    require(samples[SESSIONS] >= 2, "active-source fork needs at least two sessions")


def check_window(before, after, rows, *, forks=0, kinds=None, misses=None):
    prompt = sum(row["prompt_tokens"] for row in rows)
    cached = sum(row["cached"] for row in rows)
    computed = sum(row["computed"] for row in rows)
    require(computed == prompt - cached, "inconsistent row token counts")
    expected = {
        QUERIES: prompt,
        HITS: cached,
        PROMPT_COUNTER: prompt,
        CACHED_COUNTER: cached,
        COMPUTED_COUNTER: computed,
        COPY_COUNT: forks,
    }
    for name, want in expected.items():
        delta = after[name] - before[name]
        require(delta == want, f"unexpected {name} delta: {delta} != {want}")
    seconds = after[COPY_SECONDS] - before[COPY_SECONDS]
    if forks:
        require(seconds > 0, "prefix copy counter did not advance")
    else:
        require(seconds == 0, "unexpected prefix copy during a non-fork request")
    reuse_delta = {}
    for kind in REUSE_KINDS:
        name = reuse_series(kind)
        delta = after[name] - before[name]
        require(delta >= 0, f"negative reuse decision delta for {kind}")
        reuse_delta[kind] = delta
    miss_delta = {}
    for reason in MISS_REASONS:
        name = miss_series(reason)
        delta = after[name] - before[name]
        require(delta >= 0, f"negative miss decision delta for {reason}")
        miss_delta[reason] = delta
    total_reuse = sum(reuse_delta.values())
    require(
        total_reuse == len(rows),
        f"reuse decisions {total_reuse} != {len(rows)} admitted requests",
    )
    require(
        sum(miss_delta.values()) == reuse_delta["cold"],
        "cold reuse decisions must each record exactly one miss reason",
    )
    if kinds is not None:
        require(
            set(kinds) <= set(REUSE_KINDS),
            f"unknown reuse kind in expectation: {sorted(set(kinds) - set(REUSE_KINDS))}",
        )
        for kind in REUSE_KINDS:
            want = kinds.get(kind, 0)
            require(
                reuse_delta[kind] == want,
                f"reuse kind {kind}: delta {reuse_delta[kind]} != {want}",
            )
    if misses is not None:
        require(
            set(misses) <= set(MISS_REASONS),
            f"unknown miss reason in expectation: {sorted(set(misses) - set(MISS_REASONS))}",
        )
        for reason in MISS_REASONS:
            want = misses.get(reason, 0)
            require(
                miss_delta[reason] == want,
                f"miss reason {reason}: delta {miss_delta[reason]} != {want}",
            )


def tokenize(http, text):
    body = {"prompt": text, "add_special_tokens": False}
    with http.send(http.BASE + "/tokenize", body) as response:
        return json.load(response)["tokens"]


def load_tokens(http):
    filler = tokenize(http, PREAMBLE * 512)
    task = tokenize(http, QUESTION) + [4, 34, 35]
    require(len(filler) >= 2, "tokenizer returned too few filler tokens")
    require(len(set(filler)) >= 2, "filler needs at least two distinct token IDs")
    return filler, task


def build_prompt(length, filler, task):
    require(
        length > 2 + len(task),
        f"prompt length {length} is too small for the task suffix",
    )
    size = length - 2 - len(task)
    ids = [1, 3] + (filler * (size // len(filler) + 1))[:size] + task
    require(len(ids) == length, "wrong prompt length")
    return ids


def check_prompt_end_resume(warm, peer, fork, cold, ids):
    expected_computed = len(ids) - SHORT_TOKENS
    for label, row in (("warm", warm), ("peer", peer), ("fork", fork)):
        require(row["prompt_tokens"] == len(ids), f"{label} prompt length mismatch")
        require(
            row["cached"] == SHORT_TOKENS,
            f"short {label} {SHORT_TOKENS}+{expected_computed} continuation "
            f"cached {row['cached']} != {SHORT_TOKENS}",
        )
        require(
            row["computed"] == expected_computed,
            f"prompt-end {label} continuation computed tokens mismatch",
        )
        require(
            row["cached"] + row["computed"] == len(ids),
            f"{label} resumed token sum mismatch",
        )
        require(row["model"] == cold["model"], f"prompt-end {label} changed model")
        require(
            row["completion_tokens"] == cold["completion_tokens"],
            f"prompt-end {label} changed completion length",
        )
    require(cold["prompt_tokens"] == len(ids), "cold control prompt length mismatch")
    require(cold["cached"] == 0, "fresh-salt continuation control was not cold")
    require(cold["computed"] == len(ids), "cold control computed tokens mismatch")
    require(
        warm["text"] == peer["text"],
        "prompt-end warm continuation changed completion text from same-split peer",
    )
    require(
        fork["text"] == peer["text"],
        "prompt-end fork continuation changed completion text from same-split peer",
    )
    return warm["text"] == cold["text"]


def validate_usage(usage, prompt_tokens, completion_tokens):
    require(isinstance(usage, dict), "missing usage")
    require(usage.get("prompt_tokens") == prompt_tokens, "usage prompt_tokens mismatch")
    require(
        usage.get("completion_tokens") == completion_tokens,
        "usage completion_tokens mismatch",
    )
    require(
        usage.get("total_tokens") == prompt_tokens + completion_tokens,
        "usage total_tokens mismatch",
    )
    details = usage.get("prompt_tokens_details")
    require(
        isinstance(details, dict) and type(details.get("cached_tokens")) is int,
        "missing cached_tokens",
    )
    cached = details["cached_tokens"]
    require(0 <= cached <= prompt_tokens, "cached_tokens outside prompt")
    return cached


def measure_stream(http, ids, salt, *, max_tokens, on_first=None):
    body = {
        "prompt": ids,
        "add_special_tokens": False,
        "cache_salt": salt,
        "temperature": 0,
        "seed": 42,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    chunks = []
    usage = model = reason = None
    first = None
    start = time.perf_counter()
    with http.send(http.BASE + "/completions", body, timeout=1800) as response:
        for line in response:
            if line.strip() == b"data: [DONE]":
                end = time.perf_counter()
                break
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if event.get("model"):
                model = event["model"]
            if event.get("usage") is not None:
                usage = event["usage"]
            for choice in event.get("choices", []):
                if choice.get("finish_reason"):
                    reason = choice["finish_reason"]
                if choice.get("text"):
                    if first is None:
                        first = time.perf_counter()
                        if on_first is not None:
                            on_first()
                    chunks.append(choice["text"])
        else:
            raise ValueError("stream ended before [DONE]")
    require(model and chunks and usage and first is not None, "missing stream reply")
    require(reason == "length", "stream did not finish by length")
    cached = validate_usage(usage, len(ids), max_tokens)
    text = "".join(chunks)
    return {
        "model": model,
        "text": text,
        "prompt_tokens": len(ids),
        "completion_tokens": max_tokens,
        "cached": cached,
        "computed": len(ids) - cached,
        "first_ms": (first - start) * 1000,
        "total_ms": (end - start) * 1000,
        "finish_reason": reason,
    }


def measure_score(http, ids, salt):
    body = {
        "prompt": ids,
        "add_special_tokens": False,
        "cache_salt": salt,
        "temperature": 0,
        "seed": 42,
        "max_tokens": 1,
        "ignore_eos": True,
        "stream": False,
        "prompt_logprobs": 0,
    }
    start = time.perf_counter()
    with http.send(http.BASE + "/completions", body, timeout=1800) as response:
        reply = json.load(response)
    end = time.perf_counter()
    require(isinstance(reply, dict), "invalid score response")
    choices = reply.get("choices")
    require(isinstance(choices, list) and len(choices) == 1, "expected one score choice")
    choice = choices[0]
    require(choice.get("finish_reason") == "length", "incomplete score response")
    logprobs = choice.get("prompt_logprobs")
    require(
        isinstance(logprobs, list) and len(logprobs) == len(ids),
        "missing prompt_logprobs",
    )
    require(logprobs[0] is None, "first prompt logprob must be null")
    require(isinstance(logprobs[1], dict), "missing prompt logprobs after the first token")
    model = reply.get("model")
    require(model, "missing score model")
    cached = validate_usage(reply.get("usage"), len(ids), 1)
    elapsed = (end - start) * 1000
    return {
        "model": model,
        "text": choice.get("text") or "",
        "prompt_tokens": len(ids),
        "completion_tokens": 1,
        "cached": cached,
        "computed": len(ids) - cached,
        "first_ms": elapsed,
        "total_ms": elapsed,
        "finish_reason": "length",
    }


def row_report(row):
    return {
        "cached": row["cached"],
        "computed": row["computed"],
        "first_ms": round(row["first_ms"], 3),
        "total_ms": round(row["total_ms"], 3),
        "prompt_tokens": row["prompt_tokens"],
        "completion_tokens": row["completion_tokens"],
    }


def speedup(cold, warm):
    require(warm["first_ms"] > 0 and warm["total_ms"] > 0, "non-positive warm timing")
    return {
        "cold_first_ms": round(cold["first_ms"], 3),
        "exact_first_ms": round(warm["first_ms"], 3),
        "first": round(cold["first_ms"] / warm["first_ms"], 3),
        "cold_total_ms": round(cold["total_ms"], 3),
        "exact_total_ms": round(warm["total_ms"], 3),
        "total": round(cold["total_ms"] / warm["total_ms"], 3),
    }


def edit_positions(length):
    require(length >= BLOCK + 1, "prompt is too short for a partial checkpoint")
    return sorted({length - 1, length // 2, length // 10}, reverse=True)


def run(http, *, prompt_tokens=8192, output_tokens=16, verbose=False):
    require(prompt_tokens >= BLOCK + 1, "--prompt-tokens must be at least 2049")
    require(output_tokens > 0, "--output-tokens must be positive")
    check_idle(snapshot(http))
    filler, task = load_tokens(http)
    base = build_prompt(prompt_tokens, filler, task)

    def log(message):
        if verbose:
            print(f"cache_diag: {message}", file=sys.stderr)

    def stream(
        name,
        ids,
        salt,
        max_tokens,
        on_first=None,
        kinds=None,
        misses=None,
    ):
        log(name)
        before = snapshot(http)
        row = measure_stream(
            http, ids, salt, max_tokens=max_tokens, on_first=on_first
        )
        after = snapshot(http)
        check_window(before, after, [row], kinds=kinds, misses=misses)
        return row

    def score(name, ids, salt, kinds=None, misses=None):
        log(name)
        before = snapshot(http)
        row = measure_score(http, ids, salt)
        after = snapshot(http)
        check_window(before, after, [row], kinds=kinds, misses=misses)
        return row

    salt = secrets.token_hex(16)
    cold = stream("cold", base, salt, output_tokens, kinds={"cold": 1})
    require(cold["cached"] == 0, "cold prompt unexpectedly reused the cache")

    warm = stream(
        "exact replay",
        base,
        salt,
        output_tokens,
        kinds={"exact": 1},
        misses={},
    )
    require(
        warm["cached"] == prompt_tokens,
        f"exact replay cached {warm['cached']} of {prompt_tokens}",
    )
    require(warm["text"] == cold["text"], "exact replay changed completion text")
    require(warm["model"] == cold["model"], "exact replay changed model")
    require(
        warm["first_ms"] < cold["first_ms"],
        f"exact replay TTFT did not improve: {warm['first_ms']} >= {cold['first_ms']}",
    )
    measured_speedup = speedup(cold, warm)

    continuation_ids = base + [4, 34, 35]
    continuation = stream(
        "continuation",
        continuation_ids,
        salt,
        output_tokens,
        kinds={"exact": 1},
        misses={},
    )
    aligned = prompt_tokens // BLOCK * BLOCK
    require(
        continuation["cached"] == aligned,
        f"continuation cached {continuation['cached']} != {aligned}",
    )
    require(
        continuation["computed"] == len(continuation_ids) - continuation["cached"],
        "continuation computed mismatch",
    )
    salt_cont_cold = secrets.token_hex(16)
    continuation_cold = stream(
        "continuation cold control",
        continuation_ids,
        salt_cont_cold,
        output_tokens,
        kinds={"cold": 1},
        misses={"salt-or-client-mismatch": 1},
    )
    require(
        continuation_cold["cached"] == 0,
        "fresh-salt aligned continuation control was not cold",
    )
    require(
        continuation_cold["computed"] == len(continuation_ids),
        "aligned continuation cold control computed mismatch",
    )
    require(
        continuation["text"] == continuation_cold["text"],
        "aligned continuation changed completion text from the cold control",
    )

    salt_miss = secrets.token_hex(16)
    salt_miss_row = stream(
        "fresh-salt miss",
        base,
        salt_miss,
        output_tokens,
        kinds={"cold": 1},
        misses={"salt-or-client-mismatch": 1},
    )
    require(salt_miss_row["cached"] == 0, "fresh salt reused cached tokens")
    require(salt_miss_row["text"] == cold["text"], "fresh-salt miss changed text")

    score_row = score(
        "score miss",
        base,
        salt,
        kinds={"cold": 1},
        misses={"score-fresh-prefill": 1},
    )
    require(score_row["cached"] == 0, "prompt_logprobs=0 request reused cached tokens")
    require(score_row["computed"] == prompt_tokens, "score computed wrong token count")

    salt_partial = secrets.token_hex(16)
    partial_base = stream(
        "partial base",
        base,
        salt_partial,
        output_tokens,
        kinds={"cold": 1},
        misses={"salt-or-client-mismatch": 1},
    )
    require(partial_base["cached"] == 0, "partial edit base was not cold")
    positions = edit_positions(prompt_tokens)
    require(
        len(positions) == len(set(positions))
        and positions == sorted(positions, reverse=True),
        "partial edit positions are not descending",
    )
    partial_rows = []
    nonzero = 0
    for position in positions:
        edited = base.copy()
        edited[position] = next(token for token in filler if token != base[position])
        log(f"partial edit at {position}")
        before = snapshot(http)
        row = measure_stream(
            http, edited, salt_partial, max_tokens=output_tokens
        )
        after = snapshot(http)
        if row["cached"] > 0:
            check_window(
                before,
                after,
                [row],
                kinds={"partial": 1},
                misses={},
            )
        else:
            check_window(
                before,
                after,
                [row],
                kinds={"cold": 1},
                misses={"no-checkpoint": 1},
            )
        require(
            row["cached"] % BLOCK == 0,
            f"partial edit at {position}: cached {row['cached']} is not aligned",
        )
        require(
            row["cached"] <= position,
            f"partial edit at {position}: reused {row['cached']} past first mismatch",
        )
        require(
            row["computed"] == prompt_tokens - row["cached"],
            f"partial edit at {position}: computed mismatch",
        )
        if row["cached"] > 0:
            nonzero += 1
        partial_rows.append({"position": position, **row_report(row)})
    require(nonzero >= 1, "no nonzero partial checkpoint hit")

    short_base = build_prompt(SHORT_TOKENS, filler, task)
    salt_short = secrets.token_hex(16)
    short_cold = stream(
        "short cold",
        short_base,
        salt_short,
        output_tokens,
        kinds={"cold": 1},
        misses={"no-checkpoint": 1},
    )
    require(short_cold["cached"] == 0, "short prompt was not cold")
    short_exact = stream(
        "short exact replay",
        short_base,
        salt_short,
        output_tokens,
        kinds={"exact": 1},
        misses={},
    )
    require(
        short_exact["cached"] == SHORT_TOKENS,
        f"short exact replay cached {short_exact['cached']}",
    )
    require(short_exact["text"] == short_cold["text"], "short replay changed text")
    short_ids = short_base + [4, 34, 35]
    short_cont = stream(
        "short continuation",
        short_ids,
        salt_short,
        output_tokens,
        kinds={"exact": 1},
        misses={},
    )
    salt_short_peer = secrets.token_hex(16)
    short_peer_base = stream(
        "short peer base",
        short_base,
        salt_short_peer,
        output_tokens,
        kinds={"cold": 1},
        misses={"no-checkpoint": 1},
    )
    require(short_peer_base["cached"] == 0, "short peer base was not cold")
    short_peer = stream(
        "short peer continuation",
        short_ids,
        salt_short_peer,
        output_tokens,
        kinds={"exact": 1},
        misses={},
    )
    salt_short_fork = secrets.token_hex(16)
    short_source_tokens = max(FORK_SOURCE_TOKENS, output_tokens)
    before = snapshot(http)
    short_first = Event()
    log("short active-source fork continuation")
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            measure_stream,
            http,
            short_base,
            salt_short_fork,
            max_tokens=short_source_tokens,
            on_first=short_first.set,
        )
        require(short_first.wait(60), "short fork source did not emit a first token")
        short_fork = measure_stream(
            http, short_ids, salt_short_fork, max_tokens=output_tokens
        )
        short_fork_source = future.result()
    after = snapshot(http)
    check_window(
        before,
        after,
        [short_fork_source, short_fork],
        forks=1,
        kinds={"cold": 1, "fork": 1},
    )
    require(short_fork_source["cached"] == 0, "short fork source was not cold")
    short_fork_copy_count = after[COPY_COUNT] - before[COPY_COUNT]
    short_fork_copy_seconds = after[COPY_SECONDS] - before[COPY_SECONDS]
    require(
        short_fork_copy_count == 1,
        f"short fork copy count delta {short_fork_copy_count} != 1",
    )
    require(short_fork_copy_seconds > 0, "short fork copy seconds did not advance")
    salt_short_cold = secrets.token_hex(16)
    short_cold_control = stream(
        "short continuation cold control",
        short_ids,
        salt_short_cold,
        output_tokens,
        kinds={"cold": 1},
        misses={"salt-or-client-mismatch": 1},
    )
    short_cold_matches = check_prompt_end_resume(
        short_cont, short_peer, short_fork, short_cold_control, short_ids
    )

    salt_fork = secrets.token_hex(16)
    source_tokens = max(FORK_SOURCE_TOKENS, output_tokens)
    before = snapshot(http)
    first = Event()
    log("active-source fork")
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            measure_stream,
            http,
            base,
            salt_fork,
            max_tokens=source_tokens,
            on_first=first.set,
        )
        require(first.wait(60), "fork source did not emit a first token")
        fork_row = measure_stream(http, base, salt_fork, max_tokens=output_tokens)
        source_row = future.result()
    after = snapshot(http)
    check_window(
        before,
        after,
        [source_row, fork_row],
        forks=1,
        kinds={"cold": 1, "fork": 1},
    )
    require(source_row["cached"] == 0, "fork source was not cold")
    require(
        fork_row["cached"] == prompt_tokens,
        f"active fork cached {fork_row['cached']} of {prompt_tokens}",
    )
    require(fork_row["computed"] == 0, "active fork computed tokens")
    copy_count = after[COPY_COUNT] - before[COPY_COUNT]
    copy_seconds = after[COPY_SECONDS] - before[COPY_SECONDS]
    require(copy_count == 1, f"active fork copy count delta {copy_count} != 1")
    require(copy_seconds > 0, "active fork copy seconds did not advance")

    return {
        "model": cold["model"],
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "cases": {
            "cold": row_report(cold),
            "exact": {
                **row_report(warm),
                "identical_text": True,
                "first_ms_delta": round(warm["first_ms"] - cold["first_ms"], 3),
            },
            "continuation": {
                **row_report(continuation),
                "expected_cached": aligned,
                "appended_tokens": len(continuation_ids) - prompt_tokens,
                "identical_text": True,
                "cold_control": row_report(continuation_cold),
            },
            "partial_edits": partial_rows,
            "salt_miss": row_report(salt_miss_row),
            "score_miss": row_report(score_row),
            "fork": {
                "source": row_report(source_row),
                "fork": row_report(fork_row),
                "copy_count_delta": copy_count,
                "copy_seconds": round(copy_seconds, 6),
            },
        },
        "short_continuation": {
            **row_report(short_cont),
            "base_tokens": SHORT_TOKENS,
            "appended_tokens": len(short_ids) - SHORT_TOKENS,
            "expected_cached": SHORT_TOKENS,
            "same_split_identical_text": True,
            "one_shot_cold_identical_text": short_cold_matches,
            "peer": row_report(short_peer),
            "fork": {
                "source": row_report(short_fork_source),
                "fork": row_report(short_fork),
                "copy_count_delta": short_fork_copy_count,
                "copy_seconds": round(short_fork_copy_seconds, 6),
            },
            "cold_control": row_report(short_cold_control),
            "note": (
                f"{SHORT_TOKENS}-token prompt end resumes the "
                f"{SHORT_TOKENS}+{len(short_ids) - SHORT_TOKENS} continuation "
                f"with cached={SHORT_TOKENS} computed={len(short_ids) - SHORT_TOKENS}; "
                "warm, peer and fork match identically at the kept boundary, while "
                "the one-shot cold control is reported separately because the shifted "
                "suffix changes prefill chunk widths"
            ),
        },
        "speedup": measured_speedup,
    }


def self_test():
    """Check offline validation helpers without a key, GPU or server."""
    from copy import deepcopy
    from unittest import TestCase

    test = TestCase()
    filler = [101, 102, 103, 104]
    task = [105, 106, 107, 4, 34, 35]
    for length in (SHORT_TOKENS, 8192):
        test.assertEqual(len(build_prompt(length, filler, task)), length)
    test.assertEqual(edit_positions(8192), [8191, 4096, 819])
    with test.assertRaises(ValueError):
        edit_positions(BLOCK)

    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "total_tokens": 12,
        "prompt_tokens_details": {"cached_tokens": 8},
        "completion_tokens_details": {"reasoning_tokens": 0},
    }
    test.assertEqual(validate_usage(usage, 10, 2), 8)
    for field, value in (
        ("prompt_tokens", 9),
        ("completion_tokens", 3),
        ("total_tokens", 11),
        ("cached", 11),
        ("cached", True),
    ):
        bad = deepcopy(usage)
        if field == "cached":
            bad["prompt_tokens_details"]["cached_tokens"] = value
        else:
            bad[field] = value
        with test.assertRaises(ValueError, msg=field):
            validate_usage(bad, 10, 2)

    def metrics(**overrides):
        values = {
            QUERIES: 0,
            HITS: 0,
            PROMPT_COUNTER: 0,
            CACHED_COUNTER: 0,
            COMPUTED_COUNTER: 0,
            COPY_COUNT: 0,
            COPY_SECONDS: 0,
            RUNNING: 0,
            WAITING: 0,
            SESSIONS: 2,
        }
        for kind in REUSE_KINDS:
            values[reuse_series(kind)] = 0
        for reason in MISS_REASONS:
            values[miss_series(reason)] = 0
        values.update(overrides)
        return values

    for name in REQUIRED_METRICS:
        test.assertIn(name, metrics())

    check_idle(metrics())
    with test.assertRaises(ValueError):
        check_idle(metrics(**{SESSIONS: 1}))
    with test.assertRaises(ValueError):
        check_idle(metrics(**{RUNNING: 1}))

    row = {
        "prompt_tokens": 100,
        "completion_tokens": 4,
        "cached": 60,
        "computed": 40,
        "first_ms": 10.0,
        "total_ms": 20.0,
        "text": "same",
        "model": "fixture",
    }
    before = metrics()
    after = metrics(
        **{
            QUERIES: 100,
            HITS: 60,
            PROMPT_COUNTER: 100,
            CACHED_COUNTER: 60,
            COMPUTED_COUNTER: 40,
            reuse_series("exact"): 1,
        }
    )
    check_window(
        before, after, [row], kinds={"exact": 1}, misses={}
    )
    drifted = dict(after)
    drifted[COMPUTED_COUNTER] += 1
    with test.assertRaises(ValueError):
        check_window(before, drifted, [row], kinds={"exact": 1})
    with test.assertRaises(ValueError):
        check_window(before, after, [row], forks=1)
    missing_decision = metrics(
        **{
            QUERIES: 100,
            HITS: 60,
            PROMPT_COUNTER: 100,
            CACHED_COUNTER: 60,
            COMPUTED_COUNTER: 40,
        }
    )
    with test.assertRaises(ValueError):
        check_window(before, missing_decision, [row])
    wrong_kind = dict(after)
    wrong_kind[reuse_series("exact")] = 0
    wrong_kind[reuse_series("partial")] = 1
    with test.assertRaises(ValueError):
        check_window(before, wrong_kind, [row], kinds={"exact": 1})
    with test.assertRaises(ValueError):
        check_window(before, after, [row], kinds={"bogus": 1})

    cold_row = {**row, "cached": 0, "computed": 100}
    fork_row = {**row, "cached": 100, "computed": 0}
    fork_before = metrics()
    fork_after = metrics(
        **{
            QUERIES: 200,
            HITS: 100,
            PROMPT_COUNTER: 200,
            CACHED_COUNTER: 100,
            COMPUTED_COUNTER: 100,
            COPY_COUNT: 1,
            COPY_SECONDS: 0.25,
            reuse_series("cold"): 1,
            reuse_series("fork"): 1,
            miss_series("no-checkpoint"): 1,
        }
    )
    check_window(
        fork_before,
        fork_after,
        [cold_row, fork_row],
        forks=1,
        kinds={"cold": 1, "fork": 1},
        misses={"no-checkpoint": 1},
    )
    no_copy = dict(fork_after)
    no_copy[COPY_COUNT] = fork_before[COPY_COUNT]
    with test.assertRaises(ValueError):
        check_window(
            fork_before,
            no_copy,
            [cold_row, fork_row],
            forks=1,
            kinds={"cold": 1, "fork": 1},
        )
    no_miss = dict(fork_after)
    no_miss[miss_series("no-checkpoint")] = 0
    with test.assertRaises(ValueError):
        check_window(
            fork_before,
            no_miss,
            [cold_row, fork_row],
            forks=1,
            kinds={"cold": 1, "fork": 1},
        )
    cold_before = metrics()
    cold_after = metrics(
        **{
            QUERIES: 100,
            HITS: 0,
            PROMPT_COUNTER: 100,
            CACHED_COUNTER: 0,
            COMPUTED_COUNTER: 100,
            reuse_series("cold"): 1,
            miss_series("score-fresh-prefill"): 1,
        }
    )
    check_window(
        cold_before,
        cold_after,
        [cold_row],
        kinds={"cold": 1},
        misses={"score-fresh-prefill": 1},
    )
    with test.assertRaises(ValueError):
        check_window(cold_before, cold_after, [cold_row], misses={"bogus": 1})

    report = row_report(row)
    test.assertEqual(
        set(report),
        {"cached", "computed", "first_ms", "total_ms", "prompt_tokens", "completion_tokens"},
    )
    result = speedup(cold_row, row)
    test.assertEqual(result["first"], 1.0)
    test.assertEqual(result["total"], 1.0)

    short_ids = [101] * SHORT_TOKENS + [4, 34, 35]
    cold_short = {
        **row,
        "prompt_tokens": len(short_ids),
        "cached": 0,
        "computed": len(short_ids),
    }
    warm_short = {
        **cold_short,
        "cached": SHORT_TOKENS,
        "computed": len(short_ids) - SHORT_TOKENS,
    }
    peer_short = dict(warm_short)
    fork_short = dict(warm_short)
    test.assertTrue(
        check_prompt_end_resume(warm_short, peer_short, fork_short, cold_short, short_ids)
    )
    shifted_cold = {**cold_short, "text": "one-shot chunk width"}
    test.assertFalse(
        check_prompt_end_resume(
            warm_short, peer_short, fork_short, shifted_cold, short_ids
        )
    )
    for field, value in (
        ("cached", SHORT_TOKENS - 1),
        ("computed", 4),
        ("model", "other"),
        ("completion_tokens", cold_short["completion_tokens"] + 1),
    ):
        broken = dict(warm_short)
        broken[field] = value
        with test.assertRaises(ValueError, msg=field):
            check_prompt_end_resume(
                broken, peer_short, fork_short, cold_short, short_ids
            )
    with test.assertRaises(ValueError, msg="peer mismatch"):
        check_prompt_end_resume(
            warm_short,
            {**peer_short, "text": "peer-different"},
            fork_short,
            cold_short,
            short_ids,
        )
    with test.assertRaises(ValueError, msg="fork mismatch"):
        check_prompt_end_resume(
            warm_short,
            peer_short,
            {**fork_short, "text": "fork-different"},
            cold_short,
            short_ids,
        )
    broken_cold = dict(cold_short)
    broken_cold["cached"] = 1
    with test.assertRaises(ValueError):
        check_prompt_end_resume(
            warm_short, peer_short, fork_short, broken_cold, short_ids
        )
    print("cache_diag self-test passed")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--self-test", action="store_true", help="run offline tests")
    parser.add_argument("--prompt-tokens", type=int, default=8192)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--output", type=Path, help="save JSON report to a new file")
    args = parser.parse_args()
    if args.self_test:
        if args.output:
            parser.error("--self-test does not write results")
        return self_test()
    if args.output and args.output.exists():
        parser.error(f"{args.output} already exists")
    import nano_http

    result = run(
        nano_http,
        prompt_tokens=args.prompt_tokens,
        output_tokens=args.output_tokens,
        verbose=True,
    )
    data = json.dumps(result, indent=2, allow_nan=False)
    print(data)
    if args.output:
        with args.output.open("x") as out:
            print(data, file=out)


if __name__ == "__main__":
    main()
