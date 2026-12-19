"""Evaluate streamed Nano tool turns. Offline: --self-test or --validate FILE.
Live: --live --output NEW.json.

The client requires one call per tool turn, letting the model select the tool
and supply the arguments. The last turn requests JSON without enabled tools.
TTFT measures the first nonempty argument or answer delta, excluding headers.
"""

import argparse
import hashlib
import io
import json
import math
import re
import secrets
import time
import unittest
from collections import Counter
from contextlib import nullcontext
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler

MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
SETTINGS = {"model": MODEL, "temperature": 0, "seed": 7, "stream": True}
ROUTES = {"chat": "/chat/completions", "responses": "/responses"}
TASKS = ("lookup", "invoice", "recovery")
EXTENDED_TASKS = TASKS + ("redact", "settlement")
LIMIT = 128
CUT = 8
TIMEOUT = 90


class Failure(Exception):
    """Fixed diagnostic codes only; never include HTTP bodies or credentials."""


def require(condition, reason="malformed_stream"):
    if not condition:
        raise Failure(reason)


def timestamp():
    return datetime.now(UTC).isoformat()


def elapsed(start):
    return (time.perf_counter() - start) * 1000


def decode(text, reason="malformed_stream"):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), reason)
        return obj

    def invalid(_):
        raise Failure(reason)

    def finite(text):
        value = float(text)
        require(math.isfinite(value), reason)
        return value

    try:
        return json.loads(
            text, object_pairs_hook=unique, parse_constant=invalid, parse_float=finite
        )
    except (ValueError, RecursionError):
        raise Failure(reason) from None


def verify(text, expected, kind):
    reason = f"invalid_{kind}_schema"
    value = decode(text, reason)
    require(isinstance(value, dict) and value.keys() == expected.keys(), reason)
    require(all(type(value[k]) is type(v) for k, v in expected.items()), reason)
    require(value == expected, f"wrong_{kind}")


def usage(raw, api, limit):
    keys = (
        ("prompt_tokens", "completion_tokens")
        if api == "chat"
        else ("input_tokens", "output_tokens")
    )
    require(isinstance(raw, dict), "missing_usage")
    prompt, output, total = (raw.get(k) for k in (*keys, "total_tokens"))
    require(
        all(type(n) is int and n > 0 for n in (prompt, output, total)), "invalid_usage"
    )
    require(output <= limit and total == prompt + output, "invalid_usage")
    return {"input_tokens": prompt, "output_tokens": output, "total_tokens": total}


def read_stream(stream, api, turn, start):
    """Nano sends one data line per event. Require the blank delimiter and EOF."""
    events = []
    remaining = 512 * 1024

    def line():
        nonlocal remaining
        data = stream.readline(65537)
        remaining -= len(data)
        require(remaining >= 0 and len(data) <= 65536, "stream_too_large")
        require(elapsed(start) < TIMEOUT * 1000, "timeout")
        return data

    while raw := line():
        require(len(events) < 1024, "stream_too_large")
        if api == "responses":
            header, raw = raw, line()
        require(raw.startswith(b"data: ") and line() == b"\n", "incomplete_stream")
        payload = raw[6:].strip()
        if payload == b"[DONE]" and api == "chat":
            events.append("[DONE]")
            continue
        event = decode(payload.decode("utf-8"))
        require(isinstance(event, dict))
        require(event.get("error") is None, "server_error")
        if api == "responses":
            require(header == f"event: {event['type']}\n".encode())
            require(
                type(event["sequence_number"]) is int
                and event["sequence_number"] == len(events)
            )
            require(event["type"] != "response.failed", "server_error")
            delta = event.get("delta")
        else:
            choices = event["choices"]
            part = choices[0]["delta"] if choices else {}
            delta = (
                part["tool_calls"][0]["function"]["arguments"]
                if "tool_calls" in part
                else part.get("content")
            )
        if delta and turn["ttft_ms"] is None:
            turn["ttft_ms"] = elapsed(start)
        events.append(event)
    return events


def zero(index):
    return type(index) is int and index == 0


def identifier(value):
    require(
        isinstance(value, str)
        and value != "null"
        and re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", value)
    )
    return value


def payload(parts):
    value = "".join(parts)
    require(len(value) <= 4096, "payload_too_large")
    return value


def chat_turn(events, turn):
    require(len(events) >= 4 and events.pop() == "[DONE]", "incomplete_stream")
    turn["id"] = identifier(events[0]["id"])
    for event in events:
        require(event["id"] == turn["id"] and event["model"] == MODEL)
        require(event["object"] == "chat.completion.chunk")
    tail = events.pop()
    require(tail["choices"] == [], "missing_usage")
    counts = usage(tail.get("usage"), "chat", turn["limit"])
    choices = []
    for event in events:
        (choice,) = event["choices"]
        require(zero(choice["index"]) and event.get("usage") is None)
        choices.append(choice)
    last = choices.pop()
    reason = last["finish_reason"]
    require(reason in ("length", "tool_calls", "stop") and last["delta"] == {})
    require(all(c["finish_reason"] is None for c in choices))
    require(choices.pop(0)["delta"] == {"role": "assistant"})
    parts = []
    for choice in choices:
        delta = choice["delta"]
        if set(delta) == {"content"}:
            require("name" not in turn)
            parts.append(delta["content"])
        else:
            require(set(delta) == {"tool_calls"})
            (call,) = delta["tool_calls"]
            require(zero(call["index"]))
            function = call["function"]
            if "name" not in turn:
                require(not parts and call["type"] == "function")
                require(set(call) == {"index", "id", "type", "function"})
                require(
                    set(function) == {"name", "arguments"}
                    and function["arguments"] == ""
                )
                turn.update(
                    name=identifier(function["name"]), call_id=identifier(call["id"])
                )
            else:
                require(
                    set(call) == {"index", "function"}
                    and set(function) == {"arguments"}
                )
                parts.append(function["arguments"])
    if reason != "length":
        require(("name" in turn) == (reason == "tool_calls"))
    turn.update(finish=reason, payload=payload(parts))
    return counts


def responses_turn(events, turn):
    require(len(events) >= 3, "incomplete_stream")
    created, progress, *body, terminal = events
    require(
        created["type"] == "response.created"
        and progress["type"] == "response.in_progress"
    )
    start = created["response"]
    require(
        start == progress["response"]
        and start["status"] == "in_progress"
        and start["output"] == []
    )
    require(start.get("error") is None and start["model"] == MODEL)
    require(
        terminal["type"] in ("response.completed", "response.incomplete"),
        "incomplete_stream",
    )
    end = terminal["response"]
    require(end["object"] == start["object"] == "response" and end["model"] == MODEL)
    require(end["id"] == start["id"] and end.get("error") is None)
    status = end["status"]
    require(terminal["type"] == f"response.{status}")
    cut = status == "incomplete"
    require(
        end.get("incomplete_details")
        == ({"reason": "max_output_tokens"} if cut else None)
    )
    counts = usage(end.get("usage"), "responses", turn["limit"])
    turn.update(id=identifier(end["id"]), finish=status)
    if cut and end["output"] == [] and not body:
        turn["payload"] = ""
        return counts
    (item,) = end["output"]
    added, *middle, closed = body
    require(
        added["type"] == "response.output_item.added"
        and closed["type"] == "response.output_item.done"
    )
    require(closed["item"] == item and item["status"] == status)
    require(all(zero(e["output_index"]) for e in body))
    item_id = identifier(item["id"])
    require(all(e["item_id"] == item_id for e in middle))
    if item["type"] == "function_call":
        require(added["item"] == dict(item, status="in_progress", arguments=""))
        kind = "response.function_call_arguments"
        turn.update(name=identifier(item["name"]), call_id=identifier(item["call_id"]))
        final = item["arguments"]
        if not cut:
            done = middle.pop()
            require(done["type"] == kind + ".done" and done["name"] == item["name"])
            require(done["arguments"] == item["arguments"])
    else:
        require(item["type"] == "message" and item["role"] == "assistant")
        require(added["item"] == dict(item, status="in_progress", content=[]))
        require(all(zero(e["content_index"]) for e in middle))
        kind = "response.output_text"
        (part,) = item["content"]
        first, *middle, done, last = middle
        require(
            part["type"] == "output_text"
            and first["type"] == "response.content_part.added"
        )
        require(first["part"] == dict(part, text=""))
        require(done["type"] == kind + ".done" and done["text"] == part["text"])
        require(last["type"] == "response.content_part.done" and last["part"] == part)
        final = part["text"]
    require(all(e["type"] == kind + ".delta" for e in middle))
    turn["payload"] = payload(e["delta"] for e in middle)
    require(turn["payload"] == final)
    return counts


def schema(fields):
    return {
        "type": "object",
        "properties": {
            k: {"type": "integer" if type(v) is int else "string"}
            for k, v in fields.items()
        },
        "required": list(fields),
        "additionalProperties": False,
    }


def challenge():
    # Private fields are only revealed by the corresponding simulated tool.
    return {
        "order_id": "O-" + secrets.token_hex(5),
        "tracking": "TR-" + secrets.token_hex(6),
        "sku": "S-" + secrets.token_hex(4),
        "quantity": 2 + secrets.randbelow(5),
        "receipt": "Q-" + secrets.token_hex(6),
        "unit_cents": 10 + secrets.randbelow(80),
    }


def scenario(task, case):
    def fields(*keys):
        return {k: case[k] for k in keys}

    # A closed table of exact inputs and outputs. No file paths or code from the model.
    tools = {
        "lookup": (fields("order_id"), fields("tracking", "sku", "quantity")),
        "quote": (fields("sku", "quantity"), fields("receipt", "unit_cents")),
    }
    prompt = f"Use lookup for order_id {case['order_id']}. "
    if task == "invoice":
        prompt += (
            "Then use quote with the returned sku and quantity. Return JSON with "
            "the quote's receipt and total_cents (unit_cents times quantity)."
        )
        expected = {
            "receipt": case["receipt"],
            "total_cents": case["unit_cents"] * case["quantity"],
        }
        steps = ["lookup", "quote"]
    elif task == "redact":
        prompt += (
            "Return JSON with document. Replace both occurrences of the tracking "
            "code in the returned document with [MASK]. Preserve every other "
            "character, including tabs, spaces and original line endings."
        )
        code = case["tracking"]
        doc = f"Ref: {code}\r\n  SKU\t{case['sku']}  \nCopy: {code}\n"
        tools["lookup"][1]["document"] = doc
        expected = {"document": doc.replace(code, "[MASK]")}
        steps = ["lookup"]
    elif task == "settlement":
        prompt += (
            "An earlier settlement timed out. Use status with the returned "
            "tracking code to reconcile it. Do not retry the operation. "
            "Return JSON with the confirmed settled_cents as an integer."
        )
        expected = {"settled_cents": case["quantity"] * 1000}
        tools["status"] = (fields("tracking"), {"state": "confirmed", **expected})
        steps = ["lookup", "status"]
    elif task == "recovery":
        prompt += "Return JSON with just the resulting sku and quantity."
        expected = fields("sku", "quantity")
        steps = ["truncate", "lookup"]
    else:
        prompt += "Return JSON with just the resulting tracking string."
        expected = fields("tracking")
        steps = ["lookup"]
    return prompt, tools, steps + ["answer"], expected


def request_body(api, history, tools, expected, turn):
    chat = api == "chat"
    body = SETTINGS.copy()
    if chat:
        body.update(
            messages=history,
            max_tokens=turn["limit"],
            chat_template_kwargs={"enable_thinking": False},
            stream_options={"include_usage": True},
        )
    else:
        body.update(
            input=history,
            max_output_tokens=turn["limit"],
            store=False,
            reasoning={"effort": "none"},
        )
    if turn["phase"] == "answer":
        fmt = {"name": "answer", "strict": True, "schema": schema(expected)}
        if chat:
            body["response_format"] = {"type": "json_schema", "json_schema": fmt}
        else:
            body["text"] = {"format": dict(type="json_schema", **fmt)}
    else:
        body.update(tool_choice="required", parallel_tool_calls=False, tools=[])
        for name, (args, _) in tools.items():
            spec = {"name": name, "strict": True, "parameters": schema(args)}
            body["tools"].append(
                {"type": "function", "function": spec}
                if chat
                else dict(type="function", **spec)
            )
    return body


def exchange(api, body, send, turn):
    start = time.perf_counter()
    try:
        with send(ROUTES[api], body) as stream:
            events = read_stream(stream, api, turn, start)
        parse = chat_turn if api == "chat" else responses_turn
        counts = parse(events, turn)
        # A tool requires TOOL_CALL, a name and ARGS. Nonempty output
        # adds at least one token, and every completed strict turn counts EOS.
        minimum = 3 if "name" in turn else 0
        minimum += bool(turn["payload"])
        minimum += turn["finish"] not in ("length", "incomplete")
        require(counts["output_tokens"] >= minimum, "invalid_usage")
        turn["usage"] = counts
    except (
        KeyError,
        TypeError,
        IndexError,
        ValueError,
        AttributeError,
        RecursionError,
    ):
        raise Failure("malformed_stream") from None
    except HTTPError as exc:
        exc.close()
        raise Failure(f"http_{exc.code}") from None
    except TimeoutError:
        raise Failure("timeout") from None
    except URLError as exc:
        reason = (
            "timeout" if isinstance(exc.reason, TimeoutError) else "transport_error"
        )
        raise Failure(reason) from None
    except (OSError, HTTPException):
        raise Failure("transport_error") from None
    finally:
        turn["latency_ms"] = elapsed(start)


def replay(api, turn, history):
    function = {"name": turn["name"], "arguments": turn["payload"]}
    output = json.dumps(turn["result"])
    uid = turn["call_id"]
    if api == "chat":
        call = {"type": "function", "id": uid, "function": function}
        history.append({"role": "assistant", "content": None, "tool_calls": [call]})
        history.append({"role": "tool", "tool_call_id": uid, "content": output})
    else:
        history.append(dict(type="function_call", call_id=uid, **function))
        history.append(
            {"type": "function_call_output", "call_id": uid, "output": output}
        )


def total_usage(rows):
    return {
        key: sum(row.get("usage", {}).get(key, 0) for row in rows)
        for key in ("input_tokens", "output_tokens", "total_tokens")
    }


def evaluate(api, task, case, send):
    prompt, tools, steps, expected = scenario(task, case)
    history = [{"role": "user", "content": prompt}]
    used_calls = set()
    responses = set()
    fragment = None
    row = {
        "api": api,
        "task": task,
        "prompt": prompt,
        "expected": expected,
        "started_at": timestamp(),
        "requests": [],
        "failure": None,
    }
    start = time.perf_counter()
    try:
        for phase in steps:
            turn = {
                "phase": phase,
                "limit": CUT if phase == "truncate" else LIMIT,
                "started_at": timestamp(),
                "ttft_ms": None,
            }
            row["requests"].append(turn)
            body = request_body(api, history, tools, expected, turn)
            exchange(api, body, send, turn)
            require(turn["id"] not in responses, "duplicate_response_id")
            responses.add(turn["id"])
            cut = turn["finish"] in ("length", "incomplete")
            if phase == "truncate":
                require(
                    cut and turn["usage"]["output_tokens"] == CUT, "missing_truncation"
                )
                require(
                    turn.get("name") == "lookup" and turn["payload"], "missing_fragment"
                )
                fragment = turn["payload"]
            elif cut:
                raise Failure("truncated")
            elif phase == "answer":
                require("name" not in turn, "unexpected_tool")
                verify(turn["payload"], expected, "answer")
            else:
                require("name" in turn, "missing_tool")
                require(turn["name"] == phase, "wrong_tool")
                require(turn["call_id"] not in used_calls, "duplicate_call_id")
                verify(turn["payload"], tools[phase][0], "arguments")
                if fragment is not None:
                    # The retry uses the same history and greedy decoding.
                    # Require actual JSON from the truncated turn to match.
                    require(
                        fragment.lstrip().startswith("{")
                        and turn["payload"].startswith(fragment),
                        "inconsistent_retry",
                    )
                # Only a complete, validated call can release a mock result.
                used_calls.add(turn["call_id"])
                turn["result"] = tools[phase][1]
                replay(api, turn, history)
    except Failure as exc:
        row["failure"] = str(exc)
    # Keep wire identifiers and generated content local to the exchange.
    # Only the closed fixture table supplies names and recorded tool results.
    for turn in row["requests"]:
        turn.pop("id", None)
        turn.pop("call_id", None)
        if turn.get("name") not in tools:
            turn.pop("name", None)
        if "payload" in turn:
            raw = turn.pop("payload").encode("utf-8", "surrogatepass")
            turn["payload_sha256"] = hashlib.sha256(raw).hexdigest()
            turn["payload_bytes"] = len(raw)
    row.update(
        success=row["failure"] is None,
        end_to_end_ms=elapsed(start),
        usage=total_usage(row["requests"]),
    )
    return row


def percentiles(values):
    data = sorted(v for v in values if v is not None)
    return {
        f"p{p}": data[math.ceil(p * len(data) / 100) - 1] if data else None
        for p in (50, 95, 99)
    }


def summarize(rows):
    turns = [t for row in rows for t in row["requests"]]
    successes = sum(row["success"] for row in rows)
    tokens = total_usage(rows)
    seconds = sum(row["end_to_end_ms"] for row in rows) / 1000
    missing = sum("usage" not in t for t in turns)
    return {
        "attempts": len(rows),
        "successes": successes,
        "accuracy": successes / len(rows),
        "failures": dict(Counter(r["failure"] for r in rows if not r["success"])),
        "usage": tokens,
        "requests_without_usage": missing,
        "output_tokens_s": tokens["output_tokens"] / seconds
        if seconds and not missing
        else None,
        "end_to_end_ms": percentiles(r["end_to_end_ms"] for r in rows),
        "request_ms": percentiles(t["latency_ms"] for t in turns),
        "ttft_ms": percentiles(t["ttft_ms"] for t in turns),
    }


def run_suite(repeats, send, *, extended=False):
    started = timestamp()
    rows = []
    tasks = {}
    for api in ROUTES:
        for task in EXTENDED_TASKS if extended else TASKS:
            runs = [evaluate(api, task, challenge(), send) for _ in range(repeats)]
            tasks[f"{api}.{task}"] = summarize(runs)
            rows.extend(runs)
    return {
        "started_at": started,
        "finished_at": timestamp(),
        **SETTINGS,
        "repeats": repeats,
        "summary": summarize(rows),
        "tasks": tasks,
        "results": rows,
    }


def save(path, repeats, send, *, extended=False):
    with path.open("x", encoding="utf-8") as file:
        report = run_suite(repeats, send, extended=extended)
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return report


def matching_json(turn, expected):
    """Reproduce common serializations of this known synthetic JSON object."""
    for fields in (expected, dict(reversed(list(expected.items())))):
        for options in ({}, {"separators": (",", ":")}, {"indent": 2}, {"indent": 4}):
            data = json.dumps(fields, **options).encode()
            if (
                len(data) == turn["payload_bytes"]
                and hashlib.sha256(data).hexdigest() == turn["payload_sha256"]
            ):
                return data
    return None


def validate(report, *, verify_payloads=False, extended=False):
    """Rebuild a successful receipt without reading credentials or running tools.

    Compare length and digest to the closed tool table. Legal alternative
    formatting may be unverifiable when raw responses have been discarded.
    """

    def equal(value, expected):
        require(
            json.dumps(value, sort_keys=True, allow_nan=False)
            == json.dumps(expected, sort_keys=True, allow_nan=False),
            "inconsistent_receipt",
        )

    def stamp(value):
        parsed = datetime.fromisoformat(value)
        require(parsed.tzinfo == UTC, "invalid_timestamp")
        return parsed

    def valid_time(value):
        return type(value) in (float, int) and 0 < value < math.inf

    require(
        report.keys()
        == SETTINGS.keys()
        | {"started_at", "finished_at", "repeats", "summary", "tasks", "results"}
    )
    equal({k: report[k] for k in SETTINGS}, SETTINGS)
    repeats = report["repeats"]
    require(type(repeats) is int and 1 <= repeats <= 10)
    rows = report["results"]
    tasks = EXTENDED_TASKS if extended else TASKS
    require(isinstance(rows, list) and len(rows) == len(tasks) * len(ROUTES) * repeats)
    last = stamp(report["started_at"])
    orders = set()
    groups = {}
    matched = total = 0
    for api in ROUTES:
        for task in tasks:
            i = len(groups) * repeats
            batch = rows[i : i + repeats]
            for row in batch:
                require(
                    row.keys()
                    == {
                        "api",
                        "task",
                        "prompt",
                        "expected",
                        "started_at",
                        "requests",
                        "failure",
                        "success",
                        "usage",
                        "end_to_end_ms",
                    }
                )
                require(
                    row["success"] is True and row["failure"] is None, "failed_task"
                )
                require((row["api"], row["task"]) == (api, task))
                require(last <= (last := stamp(row["started_at"])))
                match = re.match(
                    r"Use lookup for order_id (O-[a-f0-9]{10})\. ", row["prompt"]
                )
                require(match and match[1] not in orders, "invalid_order")
                orders.add(match[1])
                turns = row["requests"]
                require(
                    isinstance(turns, list)
                    and len(turns) == (2 if task in ("lookup", "redact") else 3)
                )
                lookup = turns[1 if task == "recovery" else 0]["result"]
                fields = {"sku", "tracking", "quantity"}
                if task == "redact":
                    fields.add("document")
                require(lookup.keys() == fields)
                require(
                    re.fullmatch(r"S-[0-9a-f]{8}", lookup["sku"])
                    and re.fullmatch(r"TR-[0-9a-f]{12}", lookup["tracking"])
                )
                require(
                    type(lookup["quantity"]) is int and 2 <= lookup["quantity"] <= 6
                )
                quote = (
                    turns[1]["result"]
                    if task == "invoice"
                    else {"receipt": "", "unit_cents": 0}
                )
                if task == "invoice":
                    require(
                        quote.keys() == {"receipt", "unit_cents"}
                        and re.fullmatch(r"Q-[0-9a-f]{12}", quote["receipt"])
                    )
                    require(
                        type(quote["unit_cents"]) is int
                        and 10 <= quote["unit_cents"] <= 89
                    )
                prompt, tools, phases, expected = scenario(
                    task, dict(order_id=match[1], **lookup, **quote)
                )
                require(row["prompt"] == prompt)
                equal(row["expected"], expected)
                for phase, t in zip(phases, turns, strict=True):
                    fields = {
                        "phase",
                        "started_at",
                        "latency_ms",
                        "ttft_ms",
                        "limit",
                        "usage",
                        "finish",
                        "payload_sha256",
                        "payload_bytes",
                    }
                    cut = phase == "truncate"
                    if phase != "answer":
                        fields.add("name")
                        require(t.get("name") == ("lookup" if cut else phase))
                        if not cut:
                            fields.add("result")
                            equal(t.get("result"), tools[phase][1])
                    require(t.keys() == fields and t["phase"] == phase)
                    require(last <= (last := stamp(t["started_at"])))
                    require(
                        valid_time(t["latency_ms"])
                        and valid_time(t["ttft_ms"])
                        and t["ttft_ms"] <= t["latency_ms"]
                    )
                    require(
                        re.fullmatch(r"[a-f0-9]{64}", t["payload_sha256"])
                        and type(t["payload_bytes"]) is int
                        and 0 < t["payload_bytes"] <= 4 * 4096
                    )
                    equal(t["limit"], CUT if cut else LIMIT)
                    if api == "chat":
                        finish = (
                            "length"
                            if cut
                            else "stop"
                            if phase == "answer"
                            else "tool_calls"
                        )
                    else:
                        finish = "incomplete" if cut else "completed"
                    require(t["finish"] == finish)
                    used = usage(t["usage"], "responses", t["limit"])
                    equal(t["usage"], used)
                    require(used["output_tokens"] >= (2 if phase == "answer" else 5))
                    if cut:
                        require(
                            used["output_tokens"] == CUT
                            and used["input_tokens"]
                            == turns[1]["usage"]["input_tokens"]
                        )
                        continue
                    value = expected if phase == "answer" else tools[phase][0]
                    shortest = json.dumps(value, separators=(",", ":")).encode()
                    require(t["payload_bytes"] >= len(shortest))
                    data = matching_json(t, value)
                    total += 1
                    matched += int(data is not None)
                    if phase == "lookup" and task == "recovery":
                        first = turns[0]
                        length = first["payload_bytes"]
                        require(length <= t["payload_bytes"])
                        total += 1
                        matched += int(
                            data is not None
                            and hashlib.sha256(data[:length]).hexdigest()
                            == first["payload_sha256"]
                        )
                equal(row["usage"], total_usage(turns))
                require(
                    valid_time(row["end_to_end_ms"])
                    and sum(t["latency_ms"] for t in turns) <= row["end_to_end_ms"]
                )
            groups[f"{api}.{task}"] = summarize(batch)
    require(last <= stamp(report["finished_at"]))
    equal(report["tasks"], groups)
    equal(report["summary"], summarize(rows))
    require(not verify_payloads or matched == total, "unverified_payload")
    return matched, total


def local_url(base):
    match = re.fullmatch(
        r"http://(?:127\.0\.0\.1|\[::1\]|localhost)(?::([0-9]{1,5}))?/v1", base
    )
    return bool(match and 1 <= int(match[1] or "80") <= 65535)


class NoRedirect(HTTPRedirectHandler):
    handler_order = 100

    def redirect_request(self, *args):
        raise Failure("redirect_refused")


def live_sender():
    # nano_http reads the optional API key file on import. Keep offline checks isolated.
    import nano_http

    if not local_url(nano_http.BASE):
        raise ValueError("NANO_BASE_URL must be a loopback HTTP /v1 endpoint")
    nano_http.CLIENT.add_handler(NoRedirect())

    def send(route, body):
        response = nano_http.send(nano_http.BASE + route, body, timeout=TIMEOUT)
        if (
            response.status != 200
            or response.headers.get_content_type() != "text/event-stream"
        ):
            response.close()
            raise Failure("unexpected_http_response")
        return response

    return send


def fixture(api, value, name=None, cut=False):
    """Split the payload across two deltas, including a potentially executable cut."""
    pieces = [value[:2], value[2:]]
    usage = {"total_tokens": 28}
    request_id = secrets.token_hex(8)
    if api == "chat":

        def chunk(delta, reason=None):
            return {"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}

        def call(function, **header):
            return chunk({"tool_calls": [{"index": 0, "function": function, **header}]})

        frames = [chunk({"role": "assistant"})]
        if name:
            frames.append(
                call({"name": name, "arguments": ""}, type="function", id=name)
            )
            frames.extend(call({"arguments": piece}) for piece in pieces)
        else:
            frames.extend(chunk({"content": piece}) for piece in pieces)
        frames.append(chunk({}, "length" if cut else "tool_calls" if name else "stop"))
        usage.update(prompt_tokens=20, completion_tokens=8)
        frames.append({"choices": [], "usage": usage})
        for frame in frames:
            frame.update(
                id="cmpl-" + request_id, object="chat.completion.chunk", model=MODEL
            )
        return [*frames, "[DONE]"]

    start = {
        "id": "resp-" + request_id,
        "object": "response",
        "model": MODEL,
        "status": "in_progress",
        "output": [],
    }
    frames = [
        {"type": "response." + kind, "response": start}
        for kind in ("created", "in_progress")
    ]
    status = "incomplete" if cut else "completed"
    item = {"id": "item", "status": "in_progress"}
    if name:
        item.update(type="function_call", call_id=name, name=name, arguments="")
    else:
        item.update(type="message", role="assistant", content=[])
    frames.append(
        {"type": "response.output_item.added", "output_index": 0, "item": item}
    )
    attrs = {"output_index": 0, "item_id": "item"}
    if name:
        kind = "response.function_call_arguments"
        done = dict(item, status=status, arguments=value)
    else:
        kind = "response.output_text"
        attrs["content_index"] = 0
        part = {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
        frames.append(dict(type="response.content_part.added", part=part, **attrs))
        done = dict(item, status=status, content=[dict(part, text=value)])
    frames.extend(dict(type=kind + ".delta", delta=piece, **attrs) for piece in pieces)
    if not name:
        frames.append(dict(type=kind + ".done", text=value, **attrs))
        frames.append(
            dict(type="response.content_part.done", part=done["content"][0], **attrs)
        )
    elif not cut:
        frames.append(dict(type=kind + ".done", name=name, arguments=value, **attrs))
    frames.append(
        {"type": "response.output_item.done", "output_index": 0, "item": done}
    )
    usage.update(input_tokens=20, output_tokens=8)
    end = dict(start, output=[done], status=status, usage=usage)
    if cut:
        end["incomplete_details"] = {"reason": "max_output_tokens"}
    frames.append({"type": "response." + status, "response": end})
    return [dict(frame, sequence_number=i) for i, frame in enumerate(frames)]


def sse(frames):
    data = b""
    for frame in frames:
        if isinstance(frame, dict) and "type" in frame:
            data += f"event: {frame['type']}\n".encode()
        payload = frame if isinstance(frame, str) else json.dumps(frame)
        data += f"data: {payload}\n\n".encode()
    return io.BytesIO(data)


class Offline(unittest.TestCase):
    def setUp(self):
        self.case = {
            "order_id": "O-123",
            "sku": "S-456",
            "quantity": 3,
            "tracking": "TR-458",
            "receipt": "Q-782",
            "unit_cents": 23,
        }

    lookup = '{"order_id":"O-123"}'
    quote = '{"sku":"S-456","quantity":3}'
    invoice = '{"total_cents":69,"receipt":"Q-782"}'
    answer = '{"tracking":"TR-458"}'

    def run_script(self, api, task, *frames):
        requests = []
        script = iter(frames)

        def send(route, body):
            self.assertEqual(
                route, "/chat/completions" if api == "chat" else "/responses"
            )
            requests.append(json.loads(json.dumps(body)))
            return sse(next(script))

        row = evaluate(api, task, self.case, send)
        self.assertEqual(len(requests), len(frames))
        self.assertEqual(row["success"], row["failure"] is None)
        return row, requests

    def test_invoice_uses_both_results(self):
        for api in ("chat", "responses"):
            row, requests = self.run_script(
                api,
                "invoice",
                fixture(api, self.lookup, "lookup"),
                fixture(api, self.quote, "quote"),
                fixture(api, self.invoice),
            )
            self.assertTrue(row["success"], row)
            self.assertEqual(
                row["usage"],
                {"input_tokens": 60, "output_tokens": 24, "total_tokens": 84},
            )
            self.assertGreaterEqual(
                row["end_to_end_ms"], sum(t["latency_ms"] for t in row["requests"])
            )
            self.assertTrue(all(t["ttft_ms"] is not None for t in row["requests"]))
            self.assertNotIn("S-456", json.dumps(requests[0]))
            self.assertNotIn("Q-782", json.dumps(requests[1]))
            chat = api == "chat"
            for body in requests[:2]:
                self.assertTrue(body["stream"])
                self.assertFalse(body["parallel_tool_calls"])
                self.assertEqual(body["tool_choice"], "required")
                for tool in body["tools"]:
                    definition = tool["function"] if chat else tool
                    self.assertTrue(definition["strict"])
                    self.assertFalse(definition["parameters"]["additionalProperties"])
            final = requests[-1]
            fmt = (
                final["response_format"]["json_schema"]
                if chat
                else final["text"]["format"]
            )
            self.assertTrue(fmt["strict"])
            self.assertNotIn("tools", final)
            history = final["messages" if chat else "input"]
            self.assertEqual(len(history), 5)
            for i, expected in ((1, "lookup"), (3, "quote")):
                call, result = history[i : i + 2]
                self.assertEqual(
                    call["tool_calls"][0]["id"] if chat else call["call_id"], expected
                )
                self.assertEqual(
                    result["tool_call_id" if chat else "call_id"], expected
                )
                self.assertIn(
                    "S-456" if i == 1 else "Q-782",
                    result["content" if chat else "output"],
                )

    def test_exact_document_and_settlement(self):
        for api in ROUTES:
            doc = "Ref: [MASK]\r\n  SKU\tS-456  \nCopy: [MASK]\n"
            for value, failure in (
                (doc, None),
                (doc.strip(), "wrong_answer"),
                (doc.replace("\r\n", "\n"), "wrong_answer"),
            ):
                row, _ = self.run_script(
                    api,
                    "redact",
                    fixture(api, self.lookup, "lookup"),
                    fixture(api, json.dumps({"document": value})),
                )
                self.assertEqual(row["failure"], failure)
            for amount, failure in (
                (3000, None),
                ("3,000", "invalid_answer_schema"),
                (3001, "wrong_answer"),
            ):
                row, _ = self.run_script(
                    api,
                    "settlement",
                    fixture(api, self.lookup, "lookup"),
                    fixture(api, self.answer, "status"),
                    fixture(api, json.dumps({"settled_cents": amount})),
                )
                self.assertEqual(row["failure"], failure)
            row, _ = self.run_script(
                api,
                "settlement",
                fixture(api, self.lookup, "lookup"),
                fixture(api, self.lookup, "lookup"),
            )
            self.assertEqual(row["failure"], "wrong_tool")
            self.assertNotIn("result", row["requests"][-1])

    def test_recovery_discards_cut_without_execution(self):
        for api in ("chat", "responses"):
            for fragment in (self.lookup[:-1], self.lookup):
                row, requests = self.run_script(
                    api,
                    "recovery",
                    fixture(api, fragment, "lookup", cut=True),
                    fixture(api, self.lookup, "lookup"),
                    fixture(api, '{"sku":"S-456","quantity":3}'),
                )
                self.assertTrue(row["success"], row)
                self.assertEqual(row["usage"]["output_tokens"], 24)
                self.assertEqual(
                    [t["phase"] for t in row["requests"] if "result" in t], ["lookup"]
                )
                limit = "max_tokens" if api == "chat" else "max_output_tokens"
                self.assertEqual(requests[0].pop(limit), 8)
                self.assertGreater(requests[1].pop(limit), 8)
                self.assertEqual(requests[0], requests[1])

    def test_recovery_requires_matching_argument_prefix(self):
        for api in ROUTES:
            for fragment in ('{"order_id":"O-42', "not JSON", "  "):
                row, _ = self.run_script(
                    api,
                    "recovery",
                    fixture(api, fragment, "lookup", cut=True),
                    fixture(api, self.lookup, "lookup"),
                )
                self.assertEqual(row["failure"], "inconsistent_retry")
                self.assertNotIn("result", row["requests"][-1])

    def test_never_records_arbitrary_model_output(self):
        for api in ROUTES:
            secret = "output_sentinel_8501"
            for frames in (
                [fixture(api, secret, "lookup")],
                [fixture(api, self.lookup, secret)],
                [fixture(api, self.lookup, "lookup"), fixture(api, secret)],
            ):
                row, _ = self.run_script(api, "lookup", *frames)
                self.assertFalse(row["success"])
                self.assertNotIn(secret, json.dumps(row))
            row, _ = self.run_script(
                api,
                "lookup",
                fixture(api, self.lookup, "lookup"),
                fixture(api, self.answer),
            )
            for turn in row["requests"]:
                self.assertFalse({"id", "call_id", "payload"}.intersection(turn))
                self.assertRegex(turn["payload_sha256"], r"^[a-f0-9]{64}$")

    def test_tool_control_tokens_are_included_in_usage(self):
        for api in ROUTES:
            for index, n in [(0, 1), (0, 4), (1, 1)]:
                with self.subTest(api=api, index=index, n=n):
                    turns = [
                        fixture(api, self.lookup, "lookup"),
                        fixture(api, self.answer),
                    ]
                    frames = turns[index]
                    if api == "chat":
                        frames[-2]["usage"].update(
                            completion_tokens=n, total_tokens=20 + n
                        )
                    else:
                        frames[-1]["response"]["usage"].update(
                            output_tokens=n, total_tokens=20 + n
                        )
                    send = Mock(side_effect=[sse(turn) for turn in turns])
                    row = evaluate(api, "lookup", self.case, send)
                    self.assertEqual(row["failure"], "invalid_usage")
                    self.assertEqual(send.call_count, index + 1)
                    self.assertNotIn("result", row["requests"][index])
                    self.assertNotIn("usage", row["requests"][index])
                    self.assertEqual(row["usage"]["output_tokens"], 8 * index)
                    self.assertIsNone(summarize([row])["output_tokens_s"])

    def test_malformed_stream_cannot_publish_usage(self):
        for api in ROUTES:
            with self.subTest(api=api):
                frames = fixture(api, self.lookup, "lookup")
                if api == "chat":
                    frames[-2]["usage"].update(completion_tokens=1, total_tokens=21)
                    frames[-3]["choices"][0]["finish_reason"] = "stop"
                else:
                    end = frames[-1]["response"]
                    end["usage"].update(output_tokens=1, total_tokens=21)
                    end["output"] = [dict(end["output"][0], arguments="{}")]
                row, _ = self.run_script(api, "lookup", frames)
                self.assertEqual(row["failure"], "malformed_stream")
                self.assertNotIn("usage", row["requests"][0])
                self.assertEqual(row["usage"]["output_tokens"], 0)
                self.assertIsNone(summarize([row])["output_tokens_s"])

    def test_invalid_calls_never_execute(self):
        for api in ("chat", "responses"):
            valid = fixture(api, self.lookup, "lookup")
            cut = fixture(api, self.lookup, "lookup", cut=True)
            conflict = fixture(api, self.lookup, "lookup")
            if api == "chat":
                conflict[3]["choices"][0]["delta"]["tool_calls"][0]["index"] = 1
            else:
                conflict[-1]["response"]["output"] = [
                    dict(conflict[-2]["item"], arguments="{}")
                ]
            for frames in (
                valid[:-1],
                valid + [valid[-1]],
                conflict,
                cut,
                valid[:-3],
                fixture(api, self.lookup, "read"),
                fixture(api, "{}", "lookup"),
                fixture(api, self.lookup.replace("123", "124"), "lookup"),
                fixture(api, '{"extra":1,"order_id":"O-123"}', "lookup"),
                fixture(api, '{"order_id":1,"order_id":"O-123"}', "lookup"),
                fixture(api, self.answer),
                fixture(api, "not JSON", "lookup"),
            ):
                row, _ = self.run_script(api, "lookup", frames)
                self.assertIsNotNone(row["failure"], row)
                self.assertNotIn("result", row["requests"][0])
            row, _ = self.run_script(api, "recovery", valid)
            self.assertEqual(row["failure"], "missing_truncation")
            self.assertNotIn("result", row["requests"][0])
            row, _ = self.run_script(
                api, "recovery", cut, fixture(api, self.lookup, "lookup", cut=True)
            )
            self.assertEqual(row["failure"], "truncated")

    def test_schema_alone_is_insufficient(self):
        for api in ("chat", "responses"):
            first = fixture(api, self.lookup, "lookup")
            good, _ = self.run_script(api, "lookup", first, fixture(api, self.answer))
            self.assertTrue(good["success"])
            for wrong in (
                '{"tracking":"TR-458!"}',
                '{"tracking":"TR-458","extra":false}',
                '{"tracking":"wrong","tracking":"TR-458"}',
                self.answer + " extra",
            ):
                bad, _ = self.run_script(api, "lookup", first, fixture(api, wrong))
                self.assertFalse(bad["success"])
            for quantity in ("true", "3.0", "4", '"3"'):
                bad, _ = self.run_script(
                    api,
                    "invoice",
                    first,
                    fixture(api, self.quote.replace("3", quantity), "quote"),
                )
                self.assertNotIn("result", bad["requests"][1])
            bad, _ = self.run_script(
                api,
                "invoice",
                first,
                fixture(api, self.quote, "quote"),
                fixture(api, self.invoice.replace("69", "68")),
            )
            self.assertEqual(bad["failure"], "wrong_answer")
            totals = summarize([good, bad])
            self.assertEqual((totals["successes"], totals["accuracy"]), (1, 0.5))
            self.assertEqual(totals["usage"]["total_tokens"], 140)
            self.assertEqual(totals["failures"], {"wrong_answer": 1})

    def test_bad_terminal_and_usage(self):
        for api in ROUTES:
            for mode in ("error", "interrupted", "missing", "inconsistent", "multiple"):
                frames = fixture(api, self.lookup, "lookup")
                if api == "chat":
                    tail = frames[-2]
                    if mode == "error":
                        tail["error"] = {"message": "failed"}
                    elif mode == "interrupted":
                        frames[-3]["choices"][0]["finish_reason"] = "stop"
                    elif mode == "multiple":
                        calls = frames[1]["choices"][0]["delta"]["tool_calls"]
                        calls.append(calls[0])
                else:
                    tail = frames[-1]["response"]
                    if mode == "error":
                        frames[-1]["type"] = "response.failed"
                    elif mode == "interrupted":
                        frames[2]["sequence_number"] += 1
                    elif mode == "multiple":
                        tail["output"].append(tail["output"][0])
                if mode == "missing":
                    del tail["usage"]
                if mode == "inconsistent":
                    tail["usage"]["total_tokens"] = 29
                row, _ = self.run_script(api, "lookup", frames)
                self.assertFalse(row["success"])
                self.assertNotIn("result", row["requests"][0])

    def test_bounded_and_fail_closed(self):
        for send, failure in (
            (lambda *_: io.BytesIO(b"x" * 65537), "stream_too_large"),
            (lambda *_: io.BytesIO(b"data: [DONE]\n"), "incomplete_stream"),
            (Mock(side_effect=TimeoutError("secret")), "timeout"),
            (Mock(side_effect=OSError("secret")), "transport_error"),
            (Mock(side_effect=HTTPException("secret")), "transport_error"),
            (Mock(side_effect=URLError(TimeoutError("secret"))), "timeout"),
            (Mock(side_effect=URLError(OSError("secret"))), "transport_error"),
            (
                Mock(side_effect=HTTPError("private", 403, "secret", {}, None)),
                "http_403",
            ),
        ):
            row = evaluate("chat", "lookup", self.case, send)
            self.assertEqual(row["failure"], failure)
            self.assertNotIn("secret", json.dumps(row))
            self.assertNotIn("result", row["requests"][0])

    def test_invalid_identifiers_and_payloads_do_not_enter_evidence(self):
        for api in ROUTES:
            frames = fixture(api, self.lookup, "lookup")
            if api == "chat":
                frames[1]["choices"][0]["delta"]["tool_calls"][0]["id"] = ["bad"]
            else:
                for event in frames:
                    if "item" in event:
                        event["item"]["id"] = True
                    if "item_id" in event:
                        event["item_id"] = True
            row, _ = self.run_script(api, "lookup", frames)
            self.assertEqual(row["failure"], "malformed_stream")
            self.assertNotIn("call_id", row["requests"][0])
            row, _ = self.run_script(api, "lookup", fixture(api, "x" * 4097, "lookup"))
            self.assertEqual(row["failure"], "payload_too_large")
            self.assertNotIn("payload", row["requests"][0])

    def test_mock_http_wrapper(self):
        nano = Mock(BASE="http://127.0.0.1:18765/v1")
        nano.send.return_value.status = 200
        nano.send.return_value.headers.get_content_type.return_value = "text/plain"
        with patch.dict("sys.modules", nano_http=nano):
            send = live_sender()
            with self.assertRaisesRegex(Failure, "unexpected_http_response"):
                send("/responses", {})
        nano.send.assert_called_once_with(nano.BASE + "/responses", {}, timeout=TIMEOUT)
        nano.send.return_value.close.assert_called_once()
        with self.assertRaisesRegex(Failure, "redirect_refused"):
            nano.CLIENT.add_handler.call_args.args[0].redirect_request()
        with patch.dict("sys.modules", nano_http=nano):
            nano.BASE = "http://remote.invalid/v1"
            with self.assertRaises(ValueError):
                live_sender()
            nano.BASE = "http://127.0.0.1:18765/v1"
            nano.send.return_value.headers.get_content_type.return_value = (
                "text/event-stream"
            )
            self.assertIs(live_sender()("/responses", {}), nano.send.return_value)

    def test_empty_incomplete_and_nonfinite_never_execute(self):
        events = fixture("responses", self.lookup, "lookup", cut=True)
        end = events[-1]
        end["response"]["output"] = []
        end["sequence_number"] = 2
        row, _ = self.run_script("responses", "recovery", [*events[:2], end])
        self.assertEqual(row["failure"], "missing_fragment")
        for value in ("NaN", "1e999"):
            with self.assertRaises(Failure):
                decode('{"value":' + value + "}")

    def test_unique_response_for_every_turn(self):
        for api in ROUTES:
            call = fixture(api, self.lookup, "lookup")
            answer = fixture(api, self.answer)
            for event in answer:
                if api == "chat" and isinstance(event, dict):
                    event["id"] = call[0]["id"]
                if api == "responses" and "response" in event:
                    event["response"]["id"] = call[0]["response"]["id"]
            row, _ = self.run_script(api, "lookup", call, answer)
            self.assertEqual(row["failure"], "duplicate_response_id")

    def offline_report(self, extended=False):
        tasks = EXTENDED_TASKS if extended else TASKS
        cases = [challenge() for _ in range(len(ROUTES) * len(tasks))]
        challenges = iter(cases)
        streams = []
        for api in ROUTES:
            for task in tasks:
                case = next(challenges)
                _, tools, phases, answer = scenario(task, case)
                for phase in phases:
                    if phase == "answer":
                        frames = fixture(api, json.dumps(answer))
                    else:
                        name = "lookup" if phase == "truncate" else phase
                        args = json.dumps(tools[name][0])
                        frames = fixture(
                            api,
                            args[:5] if phase == "truncate" else args,
                            name,
                            cut=phase == "truncate",
                        )
                    streams.append(sse(frames))
        with patch.dict(globals(), challenge=Mock(side_effect=cases)):
            return run_suite(1, Mock(side_effect=streams), extended=extended)

    def test_extended_review_rebuilds_documents_and_confirmations(self):
        report = self.offline_report(extended=True)
        self.assertEqual(
            validate(report, extended=True, verify_payloads=True), (26, 26)
        )
        with self.assertRaises(Failure):
            validate(report)
        for task, index, field in (
            ("redact", 0, "document"),
            ("settlement", 1, "settled_cents"),
        ):
            row = next(r for r in report["results"] if r["task"] == task)
            with patch.dict(row["requests"][index]["result"], {field: "changed"}):
                with self.assertRaises(Failure):
                    validate(report, extended=True)

    def test_offline_review_rebuilds_all_six_tasks(self):
        from copy import deepcopy

        report = self.offline_report()
        self.assertEqual(report["summary"]["successes"], 6)
        self.assertEqual(validate(report), (16, 16))
        # A digest with valid syntax can still contradict the known answer.
        bad = deepcopy(report)
        bad["results"][0]["requests"][1]["payload_sha256"] = "0" * 64
        self.assertEqual(validate(bad), (15, 16))
        with self.assertRaisesRegex(Failure, "unverified_payload"):
            validate(bad, verify_payloads=True)
        pretty = deepcopy(report)
        for row in pretty["results"]:
            raw = json.dumps(row["expected"], indent=2).encode()
            row["requests"][-1].update(
                payload_bytes=len(raw), payload_sha256=hashlib.sha256(raw).hexdigest()
            )
        self.assertEqual(validate(pretty, verify_payloads=True), (16, 16))
        # The truncated bytes have to be a prefix of that very same retry.
        cut = deepcopy(report)
        fragment = b'{\n  "'
        cut["results"][2]["requests"][0]["payload_sha256"] = hashlib.sha256(
            fragment
        ).hexdigest()
        with self.assertRaisesRegex(Failure, "unverified_payload"):
            validate(cut, verify_payloads=True)
        for path, value in (
            (("summary", "attempts"), 7),
            (("tasks", "chat.lookup", "successes"), True),
            (("results", 1, "task"), "lookup"),
            (("results", 0, "prompt"), "different prompt"),
            (("results", 2, "requests", 0, "result"), {}),
            (("results", 3, "requests", 0, "payload"), "retained"),
            (("results", 4, "requests", 1, "result", "unit_cents"), False),
            (("results", 5, "requests", 1, "payload_sha256"), "bad"),
            (("results", 0, "requests", 1, "payload_bytes"), 2),
            (("results", 2, "requests", 0, "payload_bytes"), 42),
            (("results", 5, "requests", 2, "usage", "output_tokens"), 1),
            (("results", 3, "requests", 1, "ttft_ms"), -2),
            (("results", 3, "success"), 1),
            (("results", 2, "failure"), "timeout"),
            (("results", 1, "requests", 0, "name"), "quote"),
            (("results", 0, "requests", 1, "finish"), "length"),
            (("results", 3, "expected", "tracking"), "TR-000000000000"),
            (("results", 4, "requests", 1, "started_at"), "2020-01-01T00:00:00+00:00"),
        ):
            changed = deepcopy(report)
            parent = changed
            for k in path[:-1]:
                parent = parent[k]
            parent[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(Failure):
                validate(changed)
        with self.assertRaises(Failure):
            validate(run_suite(1, Mock(side_effect=TimeoutError)))

    def test_receipt_counts_every_failure_and_fresh_challenge(self):
        with patch.object(secrets, "token_hex", side_effect=map(str, range(48))):
            report = run_suite(2, Mock(side_effect=TimeoutError))
        rows = report["results"]
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({r["prompt"] for r in rows}), len(rows))
        self.assertEqual(len({json.dumps(r["expected"]) for r in rows}), len(rows))
        self.assertEqual(report["summary"]["failures"], {"timeout": 12})
        self.assertEqual(report["summary"]["requests_without_usage"], 12)
        self.assertEqual(report["summary"]["accuracy"], 0)
        self.assertEqual(len(report["tasks"]), 6)
        for task in report["tasks"].values():
            self.assertEqual(task["attempts"], 2)
        json.dumps(report, allow_nan=False)

    def test_new_files_only(self):
        path, send = Mock(), Mock()
        path.open.side_effect = FileExistsError
        with self.assertRaises(FileExistsError):
            save(path, 1, send)
        self.assertEqual(path.open.call_args.args[0], "x")
        send.assert_not_called()
        output = io.StringIO()
        path.open.side_effect = None
        path.open.return_value = nullcontext(output)
        report = save(path, 1, Mock(side_effect=TimeoutError))
        self.assertEqual(json.loads(output.getvalue()), report)

    def test_cli_writes_failed_attempts_and_never_resumes_a_run(self):
        import sys
        from contextlib import redirect_stderr, redirect_stdout
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "attempts.json"
            arguments = ["agent_tasks.py", "--live", "--output", str(path)]
            output, errors = io.StringIO(), io.StringIO()
            send = Mock(side_effect=TimeoutError)
            with (
                patch.object(sys, "argv", arguments),
                patch.dict(globals(), live_sender=lambda: send),
                redirect_stdout(output),
                redirect_stderr(errors),
            ):
                with self.assertRaises(SystemExit) as exc:
                    main()
                self.assertEqual(exc.exception.code, 1)
                self.assertEqual(send.call_count, 6)
                original = path.read_bytes()
                self.assertEqual(
                    decode(original)["summary"]["failures"], {"timeout": 6}
                )
                self.assertIn("overall ", output.getvalue())
                with self.assertRaises(SystemExit) as exc:
                    main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("output already exists", errors.getvalue())
                self.assertEqual(path.read_bytes(), original)
                self.assertEqual(send.call_count, 6)
                with (
                    patch.dict(
                        globals(), live_sender=Mock(side_effect=OSError("private"))
                    ),
                    self.assertRaises(SystemExit) as exc,
                ):
                    main()
                self.assertEqual(exc.exception.code, 2)
                self.assertNotIn("private", errors.getvalue())

    def test_local_only(self):
        self.assertTrue(local_url("http://127.0.0.1:18765/v1"))
        for url in (
            "http://127.0.0.1@external/v1",
            "file:///v1",
            "http://127.0.0.1/v1?redirect=x",
            "http://127.0.0.1.external/v1",
            "http://[::1]:65536/v1",
        ):
            self.assertFalse(local_url(url))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="offline fixtures only")
    mode.add_argument(
        "--validate", type=Path, help="check a successful receipt offline"
    )
    mode.add_argument("--live", action="store_true", help="send requests to local Nano")
    parser.add_argument(
        "--extended",
        action="store_true",
        help="include exact redaction and settlement checks for --live or --validate",
    )
    parser.add_argument(
        "--verify-payloads",
        action="store_true",
        help="require every digest to match a known JSON serialization with --validate",
    )
    parser.add_argument(
        "--output", type=Path, help="new JSON evidence file (required for --live)"
    )
    parser.add_argument(
        "--repeats", type=int, help="attempts per API/task (1..10, default 1)"
    )
    args = parser.parse_args()
    if args.extended and args.self_test:
        parser.error("--self-test already includes the extended suite")
    if args.verify_payloads and not args.validate:
        parser.error("--verify-payloads requires --validate")
    if not args.live and (args.output or args.repeats is not None):
        parser.error("live options require --live")
    if args.self_test:
        unittest.main(argv=["agent_tasks"])
    if args.validate:
        try:
            with args.validate.open("rb") as stream:
                raw = stream.read(2**20 + 1)
            require(len(raw) <= 2**20)
            report = decode(raw)
            matched, total = validate(
                report, verify_payloads=args.verify_payloads, extended=args.extended
            )
        except Failure as error:
            if str(error) == "unverified_payload":
                parser.error(
                    "unverified JSON payload: check formatting, length or digest"
                )
            parser.error("invalid or unsuccessful agent receipt")
        except (
            OSError,
            ValueError,
            TypeError,
            LookupError,
            AttributeError,
            OverflowError,
            RecursionError,
        ):
            parser.error("invalid or unsuccessful agent receipt")
        print("Verified", len(report["results"]), "successful tasks")
        print(f"Matched {matched}/{total} JSON payloads by length and SHA-256")
        raise SystemExit(0)
    if args.repeats is None:
        args.repeats = 1
    if not args.output or not 1 <= args.repeats <= 10:
        parser.error("provide a new --output path and 1..10 repeats")
    try:
        report = save(args.output, args.repeats, live_sender(), extended=args.extended)
    except FileExistsError:
        parser.error("output already exists")
    except (ValueError, OSError) as exc:
        parser.error(
            f"check local endpoint, key and output settings ({type(exc).__name__})"
        )
    for label, metrics in report["tasks"].items():
        print(label, json.dumps(metrics))
    print("overall", json.dumps(report["summary"]))
    raise SystemExit(int(report["summary"]["accuracy"] < 1))


if __name__ == "__main__":
    main()
