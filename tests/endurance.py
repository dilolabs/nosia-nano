"""Exercise an authorized, isolated Nano server on the local GB10.

    python3 tests/endurance.py --self-test
    python3 tests/endurance.py --check --gpu-pid 1234
    python3 tests/endurance.py --duration 120 --smoke --output trial
    python3 tests/endurance.py --duration 86400 --output day-1 --gpu-pid 1234
    python3 tests/endurance.py --validate day-1

Live only: set NANO_BASE_URL (default http://127.0.0.1:8888/v1) and
NANO_API_KEY_FILE as in nano_http.py. Use NANO_METRICS_KEY_FILE for a
separate metrics credential. Reserve the host and four sessions first.
The output directory must be new. Durations are seconds of four-way request
overlap. Allow 1% extra wall time (14m24s per day) plus the final drain.
Within the shared span, simultaneous pauses count once; more than 1% of the
requested duration paused disqualifies the run. Smoke reports never qualify.
Inspect raw.jsonl for monotonic ns timestamps (sample UTC anchors), usage
and output hashes.

TTFT starts before POST and excludes empty deltas and tool headers.
Per-request throughput includes prefill through [DONE]. Percentiles are
bounded histograms. Energy integrates sampled nvidia-smi power.draw over
the whole measurement window, including prefill, without idle subtraction.
Missing measurements stay null and prevent qualification.
"""

import argparse
import hashlib
import http.client
import json
import math
import os
import secrets
import subprocess
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier, Event, Lock
from urllib.parse import urlsplit

MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
AGENTS = ("code", "prose", "tool", "schema")
NS = 1_000_000_000
PAUSE_NS_PER_SECOND = NS // 100
DAY = 86400
TIMEOUT = 180
LIMIT = 128
INTERVAL = 5
BLOCK = 2048  # scheduler::Prompt::hit
MAX_DRAFTS = 7  # engine::VERIFY - 1
WORK = ("completed", "computed", "prompt_tokens", "cached_tokens", "completion_tokens")
SAMPLING = {"seed": 42, "temperature": 0, "max_tokens": LIMIT}
INPUT_ERRORS = (
    ValueError,
    TypeError,
    LookupError,
    AttributeError,
    OverflowError,
    RuntimeError,
    OSError,
)
LIVE_ERRORS = (*INPUT_ERRORS, http.client.HTTPException, KeyboardInterrupt)
METRICS = {
    "sessions": "nosia_sessions",
    "context": "nosia_context_tokens",
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "computed": "nosia_prefill_computed_tokens_total",
    "prompt_tokens": "vllm:prompt_tokens_total",
    "cached_tokens": "vllm:prompt_tokens_cached_total",
    "completion_tokens": "vllm:generation_tokens_total",
    "drafted": "vllm:spec_decode_num_draft_tokens_total",
    "accepted": "vllm:spec_decode_num_accepted_tokens_total",
    **{
        outcome: f'nosia_requests_total{{outcome="{outcome}"}}'
        for outcome in ("completed", "error", "rejected", "cancelled")
    },
}
EXPECTED = {"city": "Paris", "count": 3}
SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "enum": ["Paris"]},
        "count": {"type": "integer", "enum": [3]},
    },
    "required": ["city", "count"],
    "additionalProperties": False,
}
PROMPTS = {
    "code": "Write Python code for a binary search with two short tests.",
    "prose": "Explain in a paragraph how the moon affects the tides.",
    "tool": "Call record with city Paris and count 3.",
    "schema": "Reply in JSON with city Paris and count 3.",
}
LOG = "The tide rose at dawn. The shore was quiet.\n" * 2048
for mode, wind in (("fresh", "west"), ("edited", "east")):
    PROMPTS[mode] = LOG + f"The wind turned {wind}.\n" + LOG + PROMPTS["prose"]
PROMPTS["replay"] = PROMPTS["fresh"]


class Invalid(ValueError):
    """Only fixed diagnostic strings are safe to publish."""


def require(condition, message):
    if not condition:
        raise Invalid(message)


def count(value):
    require(type(value) is int and value >= 0, "invalid count")
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def decode(data):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    return json.loads(data, object_pairs_hook=unique)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def metadata(run_id, duration):
    return {
        "version": 1,
        "run_id": run_id,
        "duration": duration,
        "smoke": duration < DAY,
        "model": MODEL,
        "prompt_sha256": {k: digest(v) for k, v in PROMPTS.items()},
        **SAMPLING,
    }


def workload(agent, index):
    if agent == "prose":
        return ("prose", "fresh", "replay", "edited")[index % 4]
    return agent


def payload(agent, index, run_id):
    mode = workload(agent, index)
    group = index - index % 4 + 1 if mode in ("replay", "edited") else index
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPTS[mode]}],
        "chat_template_kwargs": {"enable_thinking": False},
        **SAMPLING,
        "cache_salt": f"{run_id}-{agent}-{group}",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if agent == "tool":
        function = {"name": "record", "parameters": SCHEMA, "strict": True}
        body["tools"] = [{"type": "function", "function": function}]
        body["tool_choice"] = {"type": "function", "function": {"name": "record"}}
    elif agent == "schema":
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "place", "strict": True, "schema": SCHEMA},
        }
    return body


def check_reply(agent, row):
    generated = count(row["completion_tokens"])
    require(0 < generated <= LIMIT, "invalid output length")
    require(count(row["cached_tokens"]) <= count(row["prompt_tokens"]), "invalid hit")
    require(row["prompt_tokens"] > 0, "empty prompt")
    reason = row["finish"]
    if agent in ("schema", "tool"):
        # Strict turns include EOS. A function also emits the tool marker,
        # at least one name token and the arguments marker.
        require(generated >= (5 if agent == "tool" else 2), "structured token count")
        require(reason == ("tool_calls" if agent == "tool" else "stop"), "bad finish")
        require(row["sha256"] == digest(canonical(EXPECTED)), "wrong structured output")
    else:
        require(
            reason == "stop" or (reason == "length" and generated == LIMIT),
            "bad finish",
        )
        require(
            len(row["sha256"]) == 64 and len(bytes.fromhex(row["sha256"])) == 32,
            "bad digest",
        )


def consume(stream, agent, start, clock=time.monotonic_ns):
    """Time first nonempty text/argument and [DONE]. Nano uses single-line SSE."""
    first = finish = usage = None
    request_id = None
    named = False
    parts = []
    budget = 1 << 20
    while True:
        line = stream.readline(65537)
        budget -= len(line)
        require(line and len(line) <= 65536 and budget >= 0, "short or oversized SSE")
        arrived = clock()
        require(arrived - start <= TIMEOUT * NS, "request timeout")
        require(
            line.startswith(b"data: ") and line.endswith(b"\n"), "unexpected SSE field"
        )
        require(stream.readline(2) == b"\n", "missing SSE delimiter")
        budget -= 1
        if line == b"data: [DONE]\n":
            require(not stream.read(1), "trailing SSE data")
            break
        event = decode(line[6:])
        require(
            event.get("error") is None
            and event.get("model") == MODEL
            and event.get("object") == "chat.completion.chunk",
            "SSE error",
        )
        if request_id is None:
            request_id = event.get("id")
            require(
                isinstance(request_id, str) and 0 < len(request_id) <= 128,
                "missing request id",
            )
            initial = True
        else:
            require(event.get("id") == request_id, "mixed request ids")
            initial = False
        require(usage is None, "event after usage")
        if event["choices"] == []:
            require(finish is not None, "early usage")
            usage = event["usage"]
            require(isinstance(usage, dict), "missing usage")
            continue
        (choice,) = event["choices"]
        require(count(choice["index"]) == 0 and finish is None, "unexpected choice")
        finish = choice["finish_reason"]
        delta = choice["delta"]
        require(event.get("usage") is None, "usage in choice")
        if initial:
            require(
                delta == {"role": "assistant"} and finish is None,
                "missing assistant role",
            )
            continue
        if finish is not None:
            require(delta == {}, "nonempty terminal delta")
            continue
        require(set(delta) in ({"content"}, {"tool_calls"}), "unexpected delta")
        require(not delta.get("reasoning_content"), "unexpected reasoning")
        piece = delta.get("content", "")
        if "tool_calls" in delta:
            require(agent == "tool" and not piece, "unexpected tool call")
            (call,) = delta["tool_calls"]
            require(count(call["index"]) == 0, "extra tool")
            function = call["function"]
            if not named:
                require(call.get("type") == "function" and call.get("id"), "no tool id")
                require(function.get("name") == "record", "wrong tool")
                named = True
            else:
                require("id" not in call and "name" not in function, "repeated tool")
            piece = function["arguments"]
        elif agent == "tool":
            require(not piece, "unexpected tool text")
        if piece:
            if first is None:
                first = arrived
            parts.append(piece)
    text = "".join(parts)
    require(first is not None and text.strip() and usage, "missing output or usage")
    if agent in ("tool", "schema"):
        text = canonical(decode(text))
    row = {
        "start_ns": start,
        "ttft_ns": first - start,
        "end_ns": arrived,
        "finish": finish,
        "sha256": digest(text),
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
    }
    check_reply(agent, row)
    require(
        count(usage["completion_tokens_details"]["reasoning_tokens"]) == 0, "reasoning"
    )
    require(
        count(usage["total_tokens"]) == row["prompt_tokens"] + row["completion_tokens"],
        "invalid usage",
    )
    return row


def gpu_sample(rows, power, requested=None, *, smoke=False):
    """Attribute single-device power only on an isolated host. Unknown stays null."""

    def positive(text, convert):
        try:
            value = convert(text)
            if value > 0 and math.isfinite(value):
                return value
        except (ValueError, TypeError):
            pass
        return None

    processes = (rows or "").strip().splitlines()
    if len(processes) > 1:
        require(smoke and requested is not None, "other GPU processes")
        # A shared board can exercise the sampler with an explicit PID,
        # but attribution of its power to the selected process is invalid.
        power = None
        processes = [
            line
            for line in processes
            if positive(line.partition(",")[0], int) == requested
        ]
        require(len(processes) == 1, "missing or ambiguous inference PID")
    pid, _, memory = (processes[0] if processes else "").partition(",")
    pid = positive(pid, int)
    require(not requested or not pid or pid == requested, "unexpected GPU process")
    return {
        "pid": pid,
        "mib": positive(memory, int) if pid else None,
        "watts": positive(power, float) if pid else None,
    }


class Distribution:
    """Nearest-rank upper bounds; 1024 bins/octave, <0.07% relative error."""

    def __init__(self):
        self.bins = Counter()

    def add(self, value):
        self.bins[math.ceil(1024 * math.log2(value))] += 1

    def summary(self):
        n = sum(self.bins.values())
        ranks = {}
        seen = 0
        for bucket, size in sorted(self.bins.items()):
            seen += size
            for p in (50, 95, 99):
                if 100 * seen >= p * n:
                    ranks.setdefault(f"p{p}", 2 ** (bucket / 1024))
        return ranks


class Totals:
    def __init__(self):
        self.counts = Counter()
        self.ttft = Distribution()
        self.latency = Distribution()
        self.rate = Distribution()

    def add(self, row):
        self.counts["requests"] += 1
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
            self.counts[key] += row[key]
        self.counts["full_hits"] += row["cached_tokens"] == row["prompt_tokens"]
        self.counts["partial_hits"] += 0 < row["cached_tokens"] < row["prompt_tokens"]
        latency = row["end_ns"] - row["start_ns"]
        self.ttft.add(row["ttft_ns"] / 1e6)
        self.latency.add(latency / 1e6)
        self.rate.add(row["completion_tokens"] * NS / latency)

    def summary(self):
        return {
            **self.counts,
            "ttft_ms": self.ttft.summary(),
            "latency_ms": self.latency.summary(),
            "tokens_s": self.rate.summary(),
        }


def check_metrics(current, previous=None, *, idle=False):
    require(current.keys() == METRICS.keys(), "missing server metrics")
    for key, value in current.items():
        count(value)
        if previous is None or key in ("running", "waiting"):
            continue
        if key in ("sessions", "context", "error", "cancelled", "rejected"):
            require(value == previous[key], f"unexpected change: {key}")
        else:
            require(value >= previous[key], f"counter reset: {key}")
    require(current["sessions"] >= 4 and current["context"] >= 32768, "server capacity")
    active = current["running"] + current["waiting"]
    require(active <= (0 if idle else 4), "server busy or other clients")
    require(current["accepted"] <= current["drafted"], "invalid MTP counters")
    if previous:
        require(
            current["accepted"] - previous["accepted"]
            <= current["drafted"] - previous["drafted"],
            "invalid MTP delta",
        )


class Resources:
    """Integrate measured board power over the interval bracketing all work."""

    def __init__(self):
        self.first = self.last = self.pid = None
        self.samples = self.peak = self.max_running = 0
        self.joules = 0.0
        self.missing = set()

    def add(self, row):
        before = self.last
        check_metrics(row["stats"], before and before["stats"], idle=before is None)
        self.max_running = max(self.max_running, row["stats"]["running"])
        timestamp = count(row["time_ns"])
        utc = count(row["utc_ns"])
        require(utc > 0, "missing UTC timestamp")
        power, pid, mib = row["watts"], row["pid"], row["mib"]
        # Without a PID, the board reading cannot be attributed to this run.
        if power is None or pid is None:
            self.missing.add("power")
        if power is not None:
            require(
                type(power) in (float, int) and math.isfinite(power) and power > 0,
                "invalid watts",
            )
        if pid is None or mib is None:
            self.missing.add("memory")
        if pid is not None:
            require(count(pid) and self.pid in (None, pid), "GPU process changed")
            self.pid = pid
        if mib is not None:
            require(pid and count(mib), "invalid process memory")
            self.peak = max(self.peak, mib)
        if before:
            # The scheduler accounts for a speculative batch just before
            # emitting at least one token per row. A scrape can split that
            # batch, leaving up to one unreported step per running request.
            stats = row["stats"]
            drafts = stats["drafted"] - before["stats"]["drafted"]
            generated = (
                stats["completion_tokens"] - before["stats"]["completion_tokens"]
            )
            if drafts > MAX_DRAFTS * (generated + stats["running"]):
                self.missing.add("intermediate counter: drafted")
            delta = timestamp - before["time_ns"]
            require(0 < delta <= 12 * NS and utc > before["utc_ns"], "sample gap")
            require(
                abs((utc - self.first["utc_ns"]) - (timestamp - self.first["time_ns"]))
                < NS,
                "wall clock changed",
            )
            if "power" not in self.missing:
                self.joules += (power + before["watts"]) * 0.5 * delta / NS
        else:
            self.first = row
        self.samples += 1
        self.last = row

    def summary(self, counts):
        first, last = self.first, self.last
        check_metrics(last["stats"], idle=True)
        delta = {key: last["stats"][key] - first["stats"][key] for key in METRICS}
        require(delta["completed"] == counts["requests"], "other requests")
        # Prefill supplies the first token of every completed request.
        require(
            delta["accepted"] <= counts["completion_tokens"] - counts["requests"],
            "too many accepted drafts",
        )
        for key in ("prompt_tokens", "cached_tokens", "completion_tokens"):
            require(delta[key] == counts[key], f"unexpected delta: {key}")
        require(
            delta["computed"] == counts["prompt_tokens"] - counts["cached_tokens"],
            "other prefill",
        )
        if not delta["drafted"]:
            self.missing.add("MTP proposals")
        if self.max_running < len(AGENTS):
            self.missing.add("four running requests")
        memory = "memory" not in self.missing
        joules = None if "power" in self.missing else self.joules
        return {
            "samples": self.samples,
            "max_running": self.max_running,
            "start_utc_ns": first["utc_ns"],
            "end_utc_ns": last["utc_ns"],
            "context": first["stats"]["context"],
            "sessions": first["stats"]["sessions"],
            "gpu_pid": self.pid,
            "peak_process_mib": self.peak if memory else None,
            "memory_growth_mib": last["mib"] - first["mib"] if memory else None,
            "energy_joules": joules,
            "joules_per_generated_token": joules / counts["completion_tokens"]
            if joules
            else None,
            "mtp_drafted": delta["drafted"],
            "mtp_accepted": delta["accepted"],
            "mtp_acceptance": delta["accepted"] / delta["drafted"]
            if delta["drafted"]
            else None,
        }


def check_request(row, expected, last):
    agent, mode = row["agent"], row["mode"]
    require(agent in AGENTS and count(row["index"]) == expected, "missing request")
    require(mode == workload(agent, expected), "wrong workload")
    check_reply(agent, row)
    # Verified by chat::tests::endurance_edit_uses_a_real_checkpoint with
    # the model's Tekken vocabulary and the exact non-thinking Chat template.
    if mode in ("fresh", "replay", "edited"):
        require(row["prompt_tokens"] == 45090, "unexpected tokenized long prompt")
    # This workload edits or replays fixed-length prompts; it never appends.
    if row["cached_tokens"] < row["prompt_tokens"]:
        require(row["cached_tokens"] % BLOCK == 0, "unaligned partial cache hit")
    if mode == "edited":
        # The edit changes token 22545. The default planner retains 18432
        # as the last usable checkpoint. Eviction causes a full miss.
        require(row["cached_tokens"] in (0, 18432), "impossible edit checkpoint")
    elif mode == "replay":
        # No other prompt has used this salt. The complete original is
        # either still available or was evicted by another client.
        require(
            row["cached_tokens"] in (0, row["prompt_tokens"]),
            "expected exact replay or miss",
        )
    else:
        require(row["cached_tokens"] == 0, "fresh salt hit")
    start = count(row["start_ns"])
    latency = count(row["end_ns"]) - start
    require(0 < count(row["ttft_ns"]) <= latency <= TIMEOUT * NS, "invalid latency")
    if last is not None:
        require(0 <= start - last <= 2 * NS, "overlap or stalled client")


RECORDS = {
    "sample": {"type", "stats", "time_ns", "utc_ns", "mib", "pid", "watts"},
    "request": {
        "type",
        "agent",
        "mode",
        "index",
        "start_ns",
        "end_ns",
        "ttft_ns",
        "finish",
        "sha256",
        "prompt_tokens",
        "cached_tokens",
        "completion_tokens",
    },
    "end": {"type"},
}


def raw_lines(stream):
    return iter(lambda: stream.readline(8193), b"")


class Timeline:
    """Merge disjoint per-client intervals and compare work at each scrape."""

    def __init__(self, resources):
        self.resources = resources
        self.pending = {agent: deque() for agent in AGENTS}
        self.samples = deque()
        self.finished = Counter()
        self.checked = 0
        self.concurrent = 0

    def add(self, row, last):
        queue = self.samples if row["type"] == "sample" else self.pending[row["agent"]]
        # A long prefill can finish after many short calls. Never silently
        # discard records or buffer a whole run on malformed input.
        require(len(queue) < 4096, "excessive timeline backlog")
        queue.append(row)
        if len(last) == len(AGENTS):
            self.compare_until(min(last.values()))

    @staticmethod
    def record(counts, row):
        counts["completed"] += 1
        counts["computed"] += row["prompt_tokens"] - row["cached_tokens"]
        for key in ("prompt_tokens", "cached_tokens", "completion_tokens"):
            counts[key] += row[key]

    def retire_before(self, stamp):
        while True:
            heads = [q[0] for q in self.pending.values() if q]
            first_done = min(heads, key=lambda r: r["end_ns"], default=None)
            if first_done is None or first_done["end_ns"] >= stamp:
                return
            if len(heads) == len(AGENTS):
                start = max(r["start_ns"] for r in heads)
                self.concurrent += max(0, first_done["end_ns"] - start)
            # The earliest finisher cannot intersect any later interval.
            self.record(self.finished, first_done)
            self.pending[first_done["agent"]].popleft()

    def compare_until(self, through):
        # time_ns precedes GET /metrics. The next probe (at most 12 s
        # later) bounds the response, even if request rows overtook it.
        # Wait for each agent to cover that boundary, or for the final drain.
        first = self.resources.first
        while len(self.samples) > 1 and self.samples[1]["time_ns"] < through:
            sample = self.samples.popleft()
            if sample is first:
                continue
            self.retire_before(sample["time_ns"])
            # Work ending before the GET must be visible. Prefill, cache and
            # decode can already include unfinished calls, at most four at
            # once. Only credit actual requests started by the next probe.
            possible = self.finished.copy()
            for queue in self.pending.values():
                for row in queue:
                    if row["start_ns"] > self.samples[0]["time_ns"]:
                        break
                    self.record(possible, row)
            stats = sample["stats"]
            possible["completed"] -= stats["running"] + stats["waiting"]
            for key in WORK:
                delta = stats[key] - first["stats"][key]
                if not self.finished[key] <= delta <= possible[key]:
                    self.resources.missing.add(f"intermediate counter: {key}")
            self.checked += 1

    def finish(self):
        self.compare_until(math.inf)
        self.retire_before(math.inf)
        return self.concurrent


def summarize(lines):
    """Rebuild the entire gate from raw JSONL in bounded memory."""
    checksum = hashlib.sha256()
    resources = Resources()
    timeline = Timeline(resources)
    total, groups = Totals(), defaultdict(Totals)
    first, last, indices, lengths = {}, {}, Counter(), {}
    fresh_output = None
    header = prior = None
    for line in lines:
        require(len(line) <= 8192 and line.endswith(b"\n"), "invalid record")
        checksum.update(line)
        row = decode(line)
        kind = row["type"]
        require(prior != "end", "trailing record")
        if header is None:
            require(kind == "run", "missing header")
            require(
                len(row["run_id"]) == 32 and len(bytes.fromhex(row["run_id"])) == 16,
                "bad run id",
            )
            duration = count(row["duration"])
            expected = {"type": "run", **metadata(row["run_id"], duration)}
            require(
                duration and canonical(row) == canonical(expected),
                "invalid run settings",
            )
            header = row
            prior = kind
            continue
        require(row.keys() == RECORDS.get(kind), "failure or malformed record")
        if kind == "sample":
            resources.add(row)
            timeline.add(row, last)
        elif kind == "request":
            require(resources.first, "missing initial resources")
            agent = row["agent"]
            check_request(row, indices[agent], last.get(agent))
            if row["mode"] in ("fresh", "replay"):
                output = (row["sha256"], row["completion_tokens"], row["finish"])
                if row["mode"] == "fresh":
                    fresh_output = output
                else:
                    require(output == fresh_output, "replay output changed")
            mode = "fresh" if row["mode"] == "replay" else row["mode"]
            tokens = row["prompt_tokens"]
            require(lengths.setdefault(mode, tokens) == tokens, "prompt length changed")
            require(
                tokens + LIMIT <= resources.first["stats"]["context"], "over context"
            )
            indices[agent] += 1
            first.setdefault(agent, row["start_ns"])
            last[agent] = row["end_ns"]
            timeline.add(row, last)
            total.add(row)
            groups[row["mode"]].add(row)
        else:
            require(
                kind == "end" and prior == "sample", "failure or missing final sample"
            )
        prior = kind
    require(prior == "end" and set(indices) == set(AGENTS), "incomplete run")
    require(max(first.values()) - min(first.values()) <= 2 * NS, "staggered agents")
    span = min(last.values()) - max(first.values())
    budget = duration * PAUSE_NS_PER_SECOND
    require(
        duration * NS <= span <= (duration + TIMEOUT + 2) * NS + budget,
        "invalid shared span",
    )
    concurrent = timeline.finish()
    paused = span - concurrent
    if concurrent < duration * NS:
        resources.missing.add("insufficient concurrent time")
    if paused > budget:
        resources.missing.add("excessive client pauses")
    require(
        0 <= min(first.values()) - resources.first["time_ns"] <= 12 * NS, "late start"
    )
    require(
        0 <= resources.last["time_ns"] - max(last.values()) <= 12 * NS, "late sample"
    )
    readings = resources.summary(total.counts)
    if groups.keys() != PROMPTS.keys() or not groups["replay"].counts["full_hits"]:
        resources.missing.add("long prompt cycle with cache hit")
    # Other sessions may evict a bank between calls, so allow individual misses.
    if "edited" not in groups or not groups["edited"].counts["partial_hits"]:
        resources.missing.add("edited prompt cache hit")
    status = "incomplete" if resources.missing else "passed"
    elapsed = (max(last.values()) - min(first.values())) / NS
    return {
        "status": "smoke" if header["smoke"] else status,
        "missing": sorted(resources.missing),
        "raw_sha256": checksum.hexdigest(),
        "run": header,
        "shared_span_seconds": span / NS,
        "concurrent_seconds": concurrent / NS,
        "paused_seconds": paused / NS,
        "pause_budget_seconds": budget / NS,
        "elapsed_seconds": elapsed,
        "intermediate_samples_checked": timeline.checked,
        "agents": dict(indices),
        "errors": 0,
        "total": total.summary(),
        "workloads": {key: value.summary() for key, value in groups.items()},
        "aggregate_tokens_s": total.counts["completion_tokens"] / elapsed,
        **readings,
    }


def validate(lines, report):
    require(report.get("status") == "passed", "incomplete or smoke run")
    expected = summarize(lines)
    require(
        canonical(expected) == canonical(report), "report does not match raw records"
    )


def parse_metrics(data):
    names = {name: key for key, name in METRICS.items()}
    # These settings are preconditions for the recorded edit workload.
    # Preserve the raw trace format for historical offline validation.
    expected = {
        "nosia_draining": "0",
        "nosia_prefix_snapshots_per_session": "6",
        "nosia_prefix_tail_enabled": "0",
    }
    seen = set()
    stats = {}
    for line in data.splitlines():
        name, _, raw = line.partition(" ")
        if name in expected:
            require(
                name not in seen and raw == expected[name],
                f"unsuitable setting: {name}",
            )
            seen.add(name)
        if name in names:
            key = names[name]
            require(key not in stats, "duplicate metric")
            stats[key] = count(int(raw))
    require(
        len(stats) == len(names)
        and expected.keys() - seen <= {"nosia_prefix_tail_enabled"},
        "missing server metrics",
    )
    return stats


def nvidia_smi(query):
    try:
        return subprocess.check_output(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None


class Server:
    """One direct connection per request, no proxies, redirects or shared sockets."""

    def __init__(self, pid, *, smoke=False):
        url = urlsplit(os.getenv("NANO_BASE_URL", "http://127.0.0.1:8888/v1"))
        require(
            url.scheme in ("http", "https")
            and url.hostname in ("localhost", "127.0.0.1", "::1")
            and url.path.rstrip("/") == "/v1"
            and not (url.username or url.password or url.query or url.fragment),
            "expected a local /v1 endpoint",
        )
        self.host = "127.0.0.1" if url.hostname == "localhost" else url.hostname
        self.port = url.port
        self.client = (
            http.client.HTTPConnection
            if url.scheme == "http"
            else http.client.HTTPSConnection
        )
        self.pid = pid
        self.smoke = smoke
        key = os.getenv("NANO_API_KEY_FILE")
        metrics_key = os.getenv("NANO_METRICS_KEY_FILE", key)
        keys = {
            path: Path(path).read_text().rstrip("\r\n") if path else None
            for path in (key, metrics_key)
        }
        self.api_key, self.metrics_key = keys[key], keys[metrics_key]

    @contextmanager
    def open(self, path, key, body=None):
        conn = self.client(self.host, self.port, timeout=TIMEOUT if body else 5)
        headers = {"Content-Type": "application/json"}
        if key is not None:
            headers["Authorization"] = f"Bearer {key}"
        try:
            conn.request("POST" if body else "GET", path, body, headers)
            with conn.getresponse() as response:
                require(response.status == 200, f"HTTP status {response.status}")
                yield response
        finally:
            conn.close()

    def request(self, agent, body, start):
        with self.open("/v1/chat/completions", self.api_key, body) as stream:
            require(
                stream.headers.get_content_type() == "text/event-stream", "expected SSE"
            )
            return consume(stream, agent, start)

    def probe(self):
        gpu = gpu_sample(
            nvidia_smi("--query-compute-apps=pid,used_memory"),
            nvidia_smi("--query-gpu=power.draw"),
            self.pid,
            smoke=self.smoke,
        )
        stamp = {"time_ns": time.monotonic_ns(), "utc_ns": time.time_ns()}
        with self.open("/metrics", self.metrics_key) as response:
            data = response.read(262145)
        require(len(data) <= 262144, "oversized metrics")
        return {**stamp, **gpu, "stats": parse_metrics(data.decode())}


def collect(stream, duration, request, probe, clock=time.monotonic_ns):
    run_id = secrets.token_hex(16)
    # Reserve the entire pause budget before draining any client. Only the
    # measured intersection qualifies, even when the wall deadline was met.
    span = duration * (NS + PAUSE_NS_PER_SECOND)
    lock, stop = Lock(), Event()
    issued = 0
    starts = {}
    readings = Resources()
    ready = Barrier(len(AGENTS), timeout=5)

    def write(kind, **fields):
        with lock:
            print(canonical({"type": kind, **fields}), file=stream, flush=True)

    def sample():
        row = probe()
        write("sample", **row)
        readings.add(row)
        stats = row["stats"]
        arrived = stats["completed"] - readings.first["stats"]["completed"]
        with lock:
            require(
                arrived + stats["running"] + stats["waiting"] <= issued, "other client"
            )

    def worker(agent):
        nonlocal issued
        ready.wait()
        index, last = 0, None
        while not stop.is_set():
            body = json.dumps(payload(agent, index, run_id)).encode()
            with lock:
                issued += 1
                start = clock()
                starts.setdefault(agent, start)
            try:
                result = request(agent, body, start)
                row = dict(
                    agent=agent, index=index, mode=workload(agent, index), **result
                )
                check_request(row, index, last)
            except LIVE_ERRORS as exc:
                stop.set()
                raise Invalid(f"{agent} request {index}: {diagnostic(exc)}") from None
            write("request", **row)
            last = row["end_ns"]
            with lock:
                if len(starts) == len(AGENTS) and last >= max(starts.values()) + span:
                    return
            index += 1

    write("run", **metadata(run_id, duration))
    sample()
    if duration >= DAY:
        require(not readings.missing, "missing GPU telemetry before first request")
    with ThreadPoolExecutor(max_workers=4) as pool:
        try:
            pending = {pool.submit(worker, agent) for agent in AGENTS}
            deadline = clock() + INTERVAL * NS
            while pending:
                done, pending = wait(
                    pending,
                    max(0, deadline - clock()) / NS,
                    return_when=FIRST_COMPLETED,
                )
                for future in done:
                    future.result()
                if pending and clock() >= deadline:
                    sample()
                    deadline = clock() + INTERVAL * NS
        finally:
            stop.set()
            ready.abort()
    sample()
    write("end")


def diagnostic(exc):
    return str(exc) if isinstance(exc, Invalid) else type(exc).__name__


def live(args):
    directory = args.output
    directory.mkdir(mode=0o700)
    target = directory / "report.json"
    raw = directory / "raw.jsonl"
    with target.open("x") as out:
        print('{"status":"incomplete","reason":"run unfinished"}', file=out)
    try:
        with raw.open("x") as stream:
            try:
                server = Server(args.gpu_pid, smoke=args.smoke)
                collect(stream, args.duration, server.request, server.probe)
            except LIVE_ERRORS as exc:
                print(
                    canonical({"type": "error", "reason": diagnostic(exc)}), file=stream
                )
                raise
        with raw.open("rb") as stream:
            report = summarize(raw_lines(stream))
    except LIVE_ERRORS as exc:
        report = {"status": "incomplete", "errors": 1, "reason": diagnostic(exc)}
    temporary = directory / "report.tmp"
    with temporary.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        print(file=out)
    temporary.replace(target)
    return report


def self_test():
    """Entirely synthetic; never load credentials, open sockets or run nvidia-smi."""
    from io import BytesIO, StringIO
    from threading import local
    from unittest import TestCase

    test = TestCase()

    def frame(delta=None, finish=None, usage=None):
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        data = {
            "id": "chatcmpl-1-2",
            "object": "chat.completion.chunk",
            "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "choices": [choice] if delta is not None else [],
            "usage": usage,
        }
        return b"data: " + json.dumps(data).encode() + b"\n\n"

    usage = {
        "prompt_tokens": 40,
        "completion_tokens": 12,
        "total_tokens": 52,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 0},
    }
    role = frame({"role": "assistant"})
    done = frame(usage=usage) + b"data: [DONE]\n\n"
    text = frame({"content": '{"city":"Paris","count":3}'})
    schema = role + frame({"content": ""}) + text + frame({}, "stop") + done

    def call(args, **fields):
        function = {"arguments": args, **fields}
        entry = {"index": 0, "function": function}
        if fields:
            entry.update(id="call-1", type="function")
        return frame({"tool_calls": [entry]})

    tool = (
        role
        + call("", name="record")
        + call('{"count":3,')
        + call('"city":"Paris"}')
        + frame({}, "tool_calls")
        + done
    )

    def parse(data, agent="schema"):
        return consume(BytesIO(data), agent, 0, iter(range(1, 100)).__next__)

    row = parse(schema)
    test.assertEqual(row.get("ttft_ns"), 3)
    test.assertEqual(row["completion_tokens"], 12)
    test.assertEqual(parse(tool, "tool")["sha256"], row["sha256"])
    test.assertNotIn("Paris", json.dumps(row))
    for bad in (
        schema + text,
        schema[:-1],
        schema.replace(b"\n\n", b"\n", 1),
        schema.replace(b"chatcmpl-1-2", b"chatcmpl-1-3", 1),
        schema.replace(b"chat.completion.chunk", b"text_completion", 1),
        schema.replace(role, b""),
        schema.replace(role, role + role),
        schema.replace(b"assistant", b"user"),
        schema.replace(frame({}, "stop"), frame({"content": ""}, "stop")),
        schema[:-9],
        schema.replace(b"Paris", b"London"),
        schema.replace(b":3}", b":3.0}"),
        schema.replace(b":3}", rb":3,\"count\":3}"),
        schema.replace(b"stop", b"length"),
        schema.replace(b"52", b"51"),
        schema.replace(done, b"data: [DONE]\n"),
        schema.replace(text, b""),
        schema.replace(text, b'data: {"error":"private"}\n\n'),
        b"data: " + b" " * 100000 + schema,
    ):
        with test.assertRaises(ValueError):
            parse(bad)
    for bad in (
        tool.replace(b"record", b"other"),
        tool.replace(role, role + text),
        tool.replace(b"Paris", b"Lyon"),
        tool.replace(call("", name="record"), b""),
        tool.replace(b'"index": 0', b'"index": 1'),
        tool.replace(b"tool_calls", b"stop"),
    ):
        with test.assertRaises(ValueError):
            parse(bad, "tool")

    fresh, replay, edited = [payload("prose", i, "run") for i in (1, 2, 3)]
    test.assertEqual(fresh, replay)
    test.assertEqual(fresh["cache_salt"], edited["cache_salt"])
    test.assertNotEqual(fresh["messages"], edited["messages"])
    test.assertNotEqual(fresh["cache_salt"], payload("prose", 5, "run")["cache_salt"])
    test.assertIn("tools", payload("tool", 0, "run"))
    test.assertIn("response_format", payload("schema", 0, "run"))

    test.assertEqual(
        gpu_sample("17, 87654\n", "45.5\n"),
        {"pid": 17, "mib": 87654, "watts": 45.5},
    )
    for power in ("[N/A]", "nan", "-1", "", None):
        test.assertIsNone(gpu_sample("17, [N/A]", power)["watts"])
    test.assertIsNone(gpu_sample(None, "22")["mib"])
    for rows in (None, "", "N/A, 120", "0, 120"):
        test.assertIsNone(gpu_sample(rows, "22", requested=17)["watts"])
    for rows in ("17, 700\n99, 123", "99, 123"):
        with test.assertRaises(ValueError):
            gpu_sample(rows, "30", 17)
    test.assertEqual(
        gpu_sample("99, 123\n17, 700", "30", 17, smoke=True),
        {"pid": 17, "mib": 700, "watts": None},
    )
    for pid in (None, 42):
        with test.assertRaises(Invalid):
            gpu_sample("17, 700\n99, 123", "30", pid, smoke=True)
    with test.assertRaises(Invalid):
        gpu_sample("17, 700\n17, 123", "30", 17, smoke=True)

    def fixture(seconds=86400, change=None, *, edit_hit=18432, alternating=False):
        stats = dict.fromkeys(METRICS, 0)
        stats.update(sessions=4, context=524288)

        def line(kind, **values):
            event = {"type": kind, **values}
            if change:
                change(event)
            return (json.dumps(event) + "\n").encode()

        yield line(
            "run",
            version=1,
            run_id="a" * 32,
            duration=seconds,
            smoke=seconds < 86400,
            model=MODEL,
            seed=42,
            temperature=0,
            max_tokens=128,
            prompt_sha256={k: digest(v) for k, v in PROMPTS.items()},
        )

        def entry(agent, index, start, end):
            mode = workload(agent, index)
            tokens = 45090 if mode in ("fresh", "replay", "edited") else 40
            hit = {"replay": tokens, "edited": edit_hit}.get(mode, 0)
            stats["completed"] += 1
            stats["prompt_tokens"] += tokens
            stats["computed"] += tokens - hit
            stats["cached_tokens"] += hit
            stats["completion_tokens"] += 12
            stats["drafted"] += 6
            stats["accepted"] += 3
            return line(
                "request",
                agent=agent,
                index=index,
                mode=mode,
                **{
                    **row,
                    "start_ns": start * NS,
                    "end_ns": end * NS,
                    "ttft_ns": NS,
                    "prompt_tokens": tokens,
                    "cached_tokens": hit,
                    "finish": "tool_calls" if agent == "tool" else "stop",
                },
            )

        for sec in range(0, seconds + 1, 1 if alternating else 10):
            if alternating and sec >= 6:
                # After the first six seconds only one of these two clients
                # is active. Both drain at the end, sharing the final second.
                agent = "schema" if sec % 2 else "code"
                if sec != seconds - 1:
                    yield entry(agent, (sec - 6) // 2, 0 if sec < 8 else sec - 1, sec)
                if sec == seconds:
                    yield entry("schema", (sec - 7) // 2, sec - 2, sec)
            if sec and sec % 120 == 0:
                for agent in ("prose", "tool") if alternating else AGENTS:
                    yield entry(agent, sec // 120 - 1, sec - 120, sec)
            if sec % 10 and sec != 5:
                continue
            stats["running"] = 4 if 0 < sec < seconds else 0
            if alternating and 6 < sec < seconds:
                stats["running"] = 3
            yield line(
                "sample",
                stats=stats.copy(),
                time_ns=sec * NS,
                utc_ns=(1_800_000_000 + sec) * NS,
                mib=90000 + sec,
                pid=17,
                watts=40 if sec % 20 else 60,
            )
        yield line("end")

    report = summarize(fixture())
    test.assertEqual(report.get("status"), "passed")
    test.assertEqual(report["concurrent_seconds"], 86400)
    test.assertEqual(report["total"]["requests"], 2880)
    test.assertEqual(report["mtp_acceptance"], 0.5)
    test.assertEqual(report["joules_per_generated_token"], 125)
    test.assertEqual(report["memory_growth_mib"], 86400)
    test.assertEqual(report["run"].get("temperature"), 0)
    test.assertEqual(report["run"]["seed"], 42)
    test.assertEqual(
        report["run"]["prompt_sha256"]["fresh"], digest(fresh["messages"][0]["content"])
    )
    test.assertEqual(report.get("max_running"), 4)

    def replay_changed(event):
        if event.get("mode") == "replay":
            event["sha256"] = digest("different response")

    def excess_accepted(event):
        if event["type"] == "sample":
            stats = event["stats"]
            stats["drafted"] = stats["accepted"] = stats["completion_tokens"]

    with test.assertRaisesRegex(Invalid, "replay output"):
        summarize(fixture(480, replay_changed))
    with test.assertRaisesRegex(Invalid, "accepted"):
        summarize(fixture(480, excess_accepted))
    with test.assertRaisesRegex(Invalid, "unaligned"):
        summarize(fixture(480, edit_hit=39999))

    def partial_replay(event):
        if event.get("mode") == "replay":
            event["cached_tokens"] = 39999

    with test.assertRaisesRegex(Invalid, "unaligned"):
        summarize(fixture(480, partial_replay))

    def short_replay(event):
        if event.get("mode") == "replay":
            event["cached_tokens"] = 38912
        if event.get("time_ns", 0) >= 360 * NS:
            event["stats"]["cached_tokens"] -= 45090 - 38912
            event["stats"]["computed"] += 45090 - 38912

    with test.assertRaisesRegex(Invalid, "exact replay"):
        summarize(fixture(480, short_replay))
    for hit in (10240, 16384, 20480, 38912):
        with test.assertRaisesRegex(Invalid, "edit checkpoint"):
            summarize(fixture(480, edit_hit=hit))
    for agent, minimum in (("schema", 2), ("tool", 5)):
        with test.assertRaisesRegex(Invalid, "structured token count"):
            check_reply(
                agent,
                dict(
                    row,
                    completion_tokens=minimum - 1,
                    finish="tool_calls" if agent == "tool" else "stop",
                ),
            )

    def beyond_source(event):
        if event.get("mode") == "edited":
            event.update(prompt_tokens=50090, cached_tokens=47104)
        if event.get("time_ns") == 480 * NS:
            stats = event["stats"]
            stats["prompt_tokens"] += 5000
            stats["cached_tokens"] += 47104 - 18432
            stats["computed"] = stats["prompt_tokens"] - stats["cached_tokens"]

    with test.assertRaisesRegex(Invalid, "tokenized long prompt"):
        summarize(fixture(480, beyond_source))
    cold_edits = summarize(fixture(edit_hit=0))
    test.assertEqual(cold_edits["status"], "incomplete")
    test.assertIn("edited prompt cache hit", cold_edits["missing"])
    test.assertEqual(report["workloads"]["edited"]["partial_hits"], 180)
    test.assertEqual(report["workloads"]["replay"]["full_hits"], 180)
    alternating = summarize(fixture(alternating=True))
    test.assertEqual(alternating["status"], "incomplete")
    test.assertEqual(alternating["concurrent_seconds"], 7)
    test.assertEqual(alternating["paused_seconds"], 86393)
    test.assertIn("insufficient concurrent time", alternating["missing"])
    test.assertIn("excessive client pauses", alternating["missing"])

    def gaps(event):
        if event["type"] == "run":
            event["duration"] = DAY
        if event.get("index") == 1 and event["agent"] in ("code", "schema"):
            event["start_ns"] += NS

    short_overlap = summarize(fixture(change=gaps))
    test.assertEqual(short_overlap["concurrent_seconds"], DAY - 1)
    test.assertEqual(short_overlap["status"], "incomplete")
    covered = summarize(fixture(DAY + 120, gaps))
    test.assertEqual(covered["status"], "passed")
    test.assertEqual(covered["shared_span_seconds"], DAY + 120)
    test.assertEqual(covered["concurrent_seconds"], DAY + 119)
    test.assertEqual(covered["paused_seconds"], 1)
    test.assertEqual(covered["pause_budget_seconds"], 864)

    def long_gaps(event):
        if event["type"] == "run":
            event["duration"] = DAY
        if event.get("index") and event["agent"] == "code":
            event["start_ns"] += 1_250_000_000

    over_budget = summarize(fixture(DAY + 960, long_gaps))
    test.assertGreater(over_budget["concurrent_seconds"], DAY)
    test.assertEqual(over_budget["status"], "incomplete")
    test.assertIn("excessive client pauses", over_budget["missing"])

    work = (
        "completed",
        "computed",
        "prompt_tokens",
        "cached_tokens",
        "completion_tokens",
    )

    def freeze(keys, until):
        def change(event):
            if event["type"] == "sample" and event["time_ns"] < until * NS:
                event["stats"].update(dict.fromkeys(keys, 0))

        return change

    frozen = summarize(fixture(change=freeze((*work, "drafted", "accepted"), DAY)))
    test.assertEqual(frozen["status"], "incomplete")
    for key in work:
        test.assertIn(f"intermediate counter: {key}", frozen["missing"])
        one = summarize(fixture(480, freeze([key], 480)))
        test.assertIn(f"intermediate counter: {key}", one["missing"])

    def premature(event):
        if event.get("time_ns"):
            stats = event["stats"]
            stats["cached_tokens"] = max(stats["cached_tokens"], 2048)
            stats["completed"] = max(stats["completed"], 5)

    early = summarize(fixture(480, premature))
    test.assertIn("intermediate counter: completed", early["missing"])
    test.assertIn("intermediate counter: cached_tokens", early["missing"])

    def skew(event):
        if event["type"] != "sample":
            return
        # Nonzero process counters, prefill before completion and a GET
        # timestamp just before the requests recorded ahead of its response.
        stats = event["stats"]
        if event["time_ns"] == 110 * NS:
            stats.update(prompt_tokens=160, computed=160, completion_tokens=12)
        if event["time_ns"] == 120 * NS:
            event["time_ns"] -= NS // 2
            event["utc_ns"] -= NS // 2
        for key in work:
            stats[key] += 123

    test.assertEqual(summarize(fixture(480, skew))["missing"], [])
    mtp_jump = summarize(fixture(2400, freeze(("drafted", "accepted"), 2400)))
    test.assertIn("intermediate counter: drafted", mtp_jump["missing"])
    for drafts in range(5, 9):
        # Four running requests, each with one step not yet in the token counter.
        def unreported(event):
            if event["type"] == "sample" and event["time_ns"] >= 110 * NS:
                event["stats"]["drafted"] += 4 * drafts

        found = "intermediate counter: drafted" in summarize(
            fixture(480, unreported)
        )["missing"]
        test.assertEqual(found, drafts > 7)
    test.assertEqual(report.get("intermediate_samples_checked"), 8639)
    backlog = Timeline(Resources())
    with test.assertRaisesRegex(Invalid, "backlog"):
        for _ in range(4097):
            backlog.add({"type": "sample"}, {})

    dist = Distribution()
    for i in range(1, 101):
        dist.add(i)
    for p in (50, 95, 99):
        test.assertAlmostEqual(dist.summary()[f"p{p}"], p, delta=p * 0.001)
    for metric, expected in (
        ("ttft_ms", 1000),
        ("latency_ms", 120000),
        ("tokens_s", 0.1),
    ):
        for tag in ("p50", "p95", "p99"):
            test.assertAlmostEqual(
                report["total"][metric][tag], expected, delta=expected * 0.001
            )
    validate(fixture(), report)
    short = summarize(fixture(480))
    test.assertEqual(short["status"], "smoke")
    for invalid in (short, {**short, "status": "passed"}, report):
        with test.assertRaises(ValueError):
            validate(fixture(480), invalid)
    for key in ("total", "mtp_acceptance", "memory_growth_mib", "raw_sha256"):
        with test.assertRaises(ValueError, msg=key):
            validate(fixture(), {k: v for k, v in report.items() if k != key})

    def modify(kind, **updates):
        def change(event):
            if event["type"] == kind:
                event.update(updates)

        return change

    no_power = summarize(fixture(480, modify("sample", watts=None)))
    test.assertIsNone(no_power["joules_per_generated_token"])
    test.assertIn("power", no_power["missing"])
    unidentified = summarize(fixture(480, modify("sample", pid=None, mib=None)))
    test.assertIsNone(unidentified["energy_joules"])
    test.assertIsNone(unidentified["joules_per_generated_token"])
    test.assertIn("power", unidentified["missing"])

    def missing(event):
        if event["type"] == "sample":
            event.update(mib=None, watts=None)
            event["stats"].update(drafted=0, accepted=0, running=0)

    incomplete = summarize(fixture(change=missing))
    test.assertEqual(incomplete["status"], "incomplete")
    test.assertIsNone(incomplete["memory_growth_mib"])
    test.assertIsNone(incomplete["mtp_acceptance"])
    test.assertIn("four running requests", incomplete["missing"])
    with test.assertRaises(ValueError):
        validate(fixture(change=missing), {**incomplete, "status": "passed"})
    for change in (
        modify("request", agent="code"),
        modify("request", error=True),
        modify("request", ttft_ns=0),
        modify("request", ttft_ns=121 * NS),
        modify("request", finish="length"),
        modify("request", cached_tokens=True),
        modify("request", mode="edited"),
        modify("request", start_ns=20 * NS),
        modify("request", completion_tokens=-1),
        modify("sample", watts=float("nan")),
        modify("sample", time_ns=0),
        modify("sample", utc_ns=10),
        modify("run", smoke=False),
        modify("run", duration=86400, smoke=False),
        modify("run", seed=41),
        modify("end", type="error"),
        lambda e: e.pop("mib", None),
        lambda e: e.get("stats", {}).update(waiting=1),
        lambda e: e.get("stats", {}).update(completed=0),
        lambda e: e.get("stats", {}).update(completion_tokens=0),
        lambda e: e.get("stats", {}).update(accepted=1000),
        lambda e: e.get("stats", {}).update(rejected=e.get("time_ns", 0)),
    ):
        with test.assertRaises((ValueError, KeyError)):
            summarize(fixture(480, change))
    with test.assertRaises(ValueError):
        summarize(list(fixture(480))[:-1])

    before = decode(list(fixture(120))[1])
    settings = "nosia_draining 0\nnosia_prefix_snapshots_per_session 6\n"
    scrape = settings + "".join(
        f"{key} {before['stats'][name]}\n" for name, key in METRICS.items()
    )
    test.assertEqual(parse_metrics(scrape), before["stats"])
    for bad in (
        scrape + "nosia_prefix_tail_enabled 1\n",
        scrape.replace("draining 0", "draining 1"),
        scrape.replace("session 6", "session 2"),
    ):
        with test.assertRaisesRegex(Invalid, "unsuitable setting"):
            parse_metrics(bad)
    for bad in ("", scrape * 2, scrape.replace(" 0\n", " -1\n")):
        with test.assertRaises(ValueError):
            parse_metrics(bad)

    after = {
        **before,
        "time_ns": 1_010_001_000,
        "utc_ns": before["utc_ns"] + 1_010_001_000,
    }
    after["stats"] = {
        **before["stats"],
        "completed": 4,
        "computed": 160,
        "prompt_tokens": 160,
        "completion_tokens": 48,
        "drafted": 24,
        "accepted": 12,
    }
    barrier = Barrier(4, timeout=2)
    log = StringIO()

    def forbidden(*_):
        test.fail("started an inference request with incomplete telemetry")

    for field in ("mib", "watts"):
        invalid = dict(before, **{field: None})
        with test.assertRaisesRegex(Invalid, "missing GPU telemetry"):
            collect(StringIO(), DAY, forbidden, lambda: invalid)

    def request(agent, body, start):
        test.assertTrue(isinstance(body, bytes), "serialize before timing the POST")
        test.assertTrue(decode(body)["stream_options"]["include_usage"])
        barrier.wait()
        return {
            **parse(tool if agent == "tool" else schema, agent),
            "start_ns": start,
            "end_ns": start + 1_010_000_100,
        }

    collect(log, 1, request, iter((before, after)).__next__, iter(range(50)).__next__)
    test.assertEqual(summarize(BytesIO(log.getvalue().encode()))["status"], "smoke")
    test.assertEqual(decode(log.getvalue().splitlines()[0])["seed"], 42)
    events = [decode(line) for line in log.getvalue().splitlines()]
    test.assertEqual(
        len({event["start_ns"] for event in events if event["type"] == "request"}), 4
    )
    test.assertNotIn("Paris", log.getvalue())

    # At t=1 s each client has spent 5 ms between calls. A third round is
    # needed to achieve a full second of four-way overlap.
    simulated = local()
    log = StringIO()

    def delayed(agent, body, start):
        response = request(agent, body, start)
        end = {0: NS // 2, 505_000_000: NS, NS: 1_020_000_000}[start]
        simulated.now = end + (5_000_000 if not start else 0)
        if agent == "prose" and start:
            response.update(
                prompt_tokens=45090, cached_tokens=45090 if start == NS else 0
            )
        return {**response, "end_ns": end}

    drained = {
        **after,
        "time_ns": 1_020_000_000,
        "utc_ns": before["utc_ns"] + 1_020_000_000,
        "stats": {
            **after["stats"],
            "completed": 12,
            "computed": 45490,
            "prompt_tokens": 90580,
            "cached_tokens": 45090,
            "completion_tokens": 144,
        },
    }

    def samples():
        yield before
        repeated = [decode(line) for line in log.getvalue().splitlines()]
        test.assertEqual(sum(r["type"] == "request" for r in repeated), 12)
        yield drained

    collect(log, 1, delayed, samples().__next__, lambda: getattr(simulated, "now", 0))
    test.assertEqual(
        summarize(BytesIO(log.getvalue().encode()))["concurrent_seconds"], 1.015
    )

    def failed(agent, *_):
        raise OSError("private")

    # Exercise the live writer and failure cleanup entirely offline.
    from contextlib import redirect_stdout
    from tempfile import TemporaryDirectory
    from unittest.mock import MagicMock, Mock, patch

    with TemporaryDirectory() as tmp:
        args = argparse.Namespace(
            output=Path(tmp) / "trial", duration=480, gpu_pid=17, smoke=True
        )

        def replay(stream, duration, request, probe):
            stream.writelines(line.decode() for line in fixture(duration))

        with patch.dict(globals(), Server=Mock(), collect=replay):
            saved = live(args)
            test.assertEqual(saved, decode((args.output / "report.json").read_bytes()))
            test.assertEqual(saved["status"], "smoke")
            test.assertFalse((args.output / "report.tmp").exists())
            with test.assertRaises(FileExistsError):
                live(args)
            with (args.output / "raw.jsonl").open("rb") as stream:
                test.assertEqual(summarize(raw_lines(stream)), saved)
            with (
                patch.object(
                    sys, "argv", ["endurance.py", "--validate", str(args.output)]
                ),
                test.assertRaisesRegex(SystemExit, "incomplete or smoke run"),
            ):
                main()
            # Use a private synthetic day, checking the CLI and the exact
            # on-disk report independently of the in-memory fixture above.
            day = Path(tmp) / "synthetic-day"
            collect_args = [
                "endurance.py",
                "--duration",
                str(DAY),
                "--output",
                str(day),
            ]
            output = StringIO()
            with patch.object(sys, "argv", collect_args), redirect_stdout(output):
                test.assertEqual(main(), 0)
                with test.assertRaisesRegex(SystemExit, "cannot create fresh evidence"):
                    main()
            test.assertEqual(decode(output.getvalue()), report)
            reviewed = StringIO()
            with (
                patch.object(sys, "argv", ["endurance.py", "--validate", str(day)]),
                redirect_stdout(reviewed),
            ):
                test.assertEqual(main(), 0)
                (day / "report.json").write_bytes(b" " * 65537)
                with test.assertRaisesRegex(SystemExit, "oversized report"):
                    main()
            test.assertEqual(output.getvalue(), reviewed.getvalue())
        args.output = Path(tmp) / "failed"
        with patch.dict(globals(), Server=Mock(), collect=failed):
            test.assertEqual(
                live(args), {"status": "incomplete", "errors": 1, "reason": "OSError"}
            )
            test.assertNotIn("private", (args.output / "raw.jsonl").read_text())

        with patch.dict(os.environ, clear=True):
            server = Server(17, smoke=True)
            test.assertEqual((server.host, server.port), ("127.0.0.1", 8888))
            server.api_key = "inference-fixture"
            server.metrics_key = "metrics-fixture"
            server.client = MagicMock()
            connection = server.client.return_value
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 200
            raw = settings + "".join(
                f"{name} {before['stats'][key]}\n" for key, name in METRICS.items()
            )
            response.read.return_value = (
                b"# TYPE unrelated counter\nunrelated 1\n" + raw.encode()
            )
            with patch.object(
                subprocess, "check_output", side_effect=["17, 89000", "45"]
            ):
                sample = server.probe()
                test.assertEqual(sample["stats"], before["stats"])
                test.assertEqual(sample["mib"], 89000)
                test.assertEqual(sample["watts"], 45)
            connection.close.assert_called_once()
            with (
                patch.object(
                    sys, "argv", ["endurance.py", "--check", "--gpu-pid", "17"]
                ),
                patch.dict(globals(), Server=Mock(return_value=server)),
                patch.object(
                    subprocess, "check_output", side_effect=["17, 89000", "45"]
                ),
                redirect_stdout(StringIO()) as checked,
            ):
                test.assertEqual(main(), 0)
                test.assertEqual(decode(checked.getvalue())["status"], "preflight_only")
                test.assertEqual(
                    connection.request.call_args.args[:2], ("GET", "/metrics")
                )
            test.assertEqual(
                connection.request.call_args.args[3]["Authorization"],
                "Bearer metrics-fixture",
            )
            with patch.object(subprocess, "check_output", side_effect=OSError):
                sample = server.probe()
                test.assertIsNone(sample["mib"])
                test.assertIsNone(sample["watts"])
            for bad in (raw + raw, "", raw.replace(" 0\n", " -1\n", 1)):
                with test.assertRaises(Invalid):
                    parse_metrics(bad)
            response.status = 401
            with test.assertRaisesRegex(Invalid, "401"):
                server.request("code", b"{}", 0)
            response.status = 200
            response.headers.get_content_type.return_value = "text/plain"
            with test.assertRaisesRegex(Invalid, "expected SSE"):
                server.request("code", b"{}", 0)
            response.headers.get_content_type.return_value = "text/event-stream"
            response.readline.side_effect = BytesIO(schema).readline
            response.read.return_value = b""
            test.assertEqual(
                server.request("schema", b"{}", time.monotonic_ns())["finish"], "stop"
            )
            test.assertEqual(
                connection.request.call_args.args[3]["Authorization"],
                "Bearer inference-fixture",
            )
            os.environ["NANO_BASE_URL"] = "http://remote.invalid/v1"
            with test.assertRaises(Invalid):
                Server(17)

    with test.assertRaisesRegex(
        Invalid, r"^(code|prose|schema|tool) request 0: OSError$"
    ):
        collect(StringIO(), 1, failed, lambda: before)
    with test.assertRaises(ValueError):
        collect(
            StringIO(),
            1,
            lambda *_: test.fail("busy server"),
            lambda: {**before, "stats": {**before["stats"], "running": 1}},
        )
    print("endurance self-test passed")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="offline fixtures")
    mode.add_argument(
        "--check",
        action="store_true",
        help="check full-run prerequisites via GPU telemetry and GET /metrics only",
    )
    mode.add_argument(
        "--validate", type=Path, metavar="DIRECTORY", help="offline full gate"
    )
    mode.add_argument(
        "--duration", type=int, metavar="SECONDS", help="authorized live run"
    )
    parser.add_argument("--output", type=Path, metavar="DIRECTORY")
    parser.add_argument(
        "--smoke", action="store_true", help="required for less than 24h"
    )
    parser.add_argument(
        "--gpu-pid", type=int, help="expected inference PID on the host"
    )
    args = parser.parse_args()
    if args.check:
        if args.output or args.smoke or (args.gpu_pid is not None and args.gpu_pid < 1):
            parser.error("--check accepts only an optional positive --gpu-pid")
        try:
            probe = Server(args.gpu_pid).probe()
            readings = Resources()
            readings.add(probe)
            require(not readings.missing, "missing GPU telemetry")
        except LIVE_ERRORS as exc:
            sys.exit(f"preflight failed: {diagnostic(exc)}")
        print(
            canonical(
                {
                    "status": "preflight_only",
                    "gpu_pid": probe["pid"],
                    "sessions": probe["stats"]["sessions"],
                    "context": probe["stats"]["context"],
                }
            )
        )
        return 0
    if args.duration is None:
        if args.output or args.smoke or args.gpu_pid is not None:
            parser.error("live options require --duration")
        if args.self_test:
            return self_test()
        try:
            with (args.validate / "report.json").open("rb") as stream:
                data = stream.read(65537)
                require(len(data) <= 65536, "oversized report")
                report = decode(data)
            with (args.validate / "raw.jsonl").open("rb") as stream:
                validate(raw_lines(stream), report)
        except INPUT_ERRORS as exc:
            sys.exit(f"incomplete: {diagnostic(exc)}")
    else:
        if args.duration <= 0 or not args.output or args.smoke != (args.duration < DAY):
            parser.error(
                "provide positive --duration and new --output; use --smoke only below 86400 seconds"
            )
        if args.gpu_pid is not None and args.gpu_pid < 1:
            parser.error("expected a positive PID")
        try:
            report = live(args)
        except OSError as exc:
            sys.exit(f"cannot create fresh evidence: {diagnostic(exc)}")
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(report["status"] == "incomplete")


if __name__ == "__main__":
    sys.exit(main())
