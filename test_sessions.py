"""Black-box greedy equality, cache isolation, cancellation and admission."""

import concurrent.futures
import json
import threading

from sparkbench import BASE, MODEL, request
from tests.nano_http import send


def stream(ids, salt, count=20, barrier=None, ready=None, cancel=False):
    body = {
        "model": MODEL,
        "prompt": ids,
        "add_special_tokens": False,
        "cache_salt": salt,
        "temperature": 0,
        "ignore_eos": True,
        "max_tokens": count,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if barrier:
        barrier.wait()
    chunks = []
    usage = None
    done = False
    with send(BASE + "/v1/completions", body, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            event = json.loads(line[6:])
            assert "error" not in event, event
            if event.get("usage"):
                usage = event["usage"]
            for c in event["choices"]:
                if c.get("text"):
                    chunks.append(c["text"])
                    if ready:
                        ready.set()
                    if cancel:
                        return None
    assert done and usage and usage["completion_tokens"] == count
    assert usage["prompt_tokens"] == len(ids)
    return "".join(chunks), usage["prompt_tokens_details"]["cached_tokens"]


def run():
    unit = request(
        "/tokenize",
        prompt="Observation of the shore and the tide. ",
        add_special_tokens=False,
    )["tokens"]

    def prompt(n, i):
        question = request(
            "/tokenize",
            prompt=f"\nWrite a Python function named times_{i} that multiplies by {i}.",
            add_special_tokens=False,
        )["tokens"] + [4, 34, 35]
        return [1, 3] + (unit * n)[: n - len(question) - 2] + question

    for prefix, total in [(883, 886), (2047, 2050), (2051, 2053)]:
        ids = prompt(total, 5)
        salt = f"append-{prefix}"
        assert stream(ids[:prefix], salt, count=3)[1] == 0
        text, cached = stream(ids, salt)
        assert cached == prefix, (prefix, total, cached)
        assert stream(ids, f"cold-{prefix}") == (text, 0)
        assert stream(ids, salt) == (text, total)

    ids = prompt(2073, 5)
    ref, cached = stream(ids, "first")
    assert ref and cached == 0
    assert stream(ids, "first") == (ref, len(ids))
    assert stream(ids, "second") == (ref, 0)
    variant = prompt(2073, 7)
    assert variant[:2048] == ids[:2048] and variant != ids
    text, cached = stream(variant, "first")
    assert cached == 2048 and stream(variant, "third") == (text, 0)
    truncated = variant[:2048]
    extended = variant + unit
    head, cached = stream(truncated, "first")
    assert cached == 2048 and stream(truncated, "control") == (head, 0)
    tail, cached = stream(extended, "first")
    assert cached == 2048 and stream(extended, "other") == (tail, 0)
    assert stream(extended, "first") == (tail, len(extended))
    baseline = None
    for _ in range(2):
        response = request(
            "/v1/completions",
            prompt=extended,
            add_special_tokens=False,
            cache_salt="first",
            echo=True,
            logprobs=1,
            temperature=0,
            max_tokens=1,
        )
        assert response["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        scores = response["choices"][0]["logprobs"]["token_logprobs"]
        assert scores[0] is None and len(scores) >= len(extended)
        if baseline is None:
            baseline = scores
        else:
            assert baseline == scores
    print("Exact, partial, truncation, extension and salt isolation passed")
    prompts = [
        prompt(n, i) for i, n in enumerate((50, 2018, 2050, 94, 2107, 76, 2029, 97), 1)
    ]
    counts = [17, 35, 29, 47, 42, 24, 31, 51]
    refs = [stream(p, f"solo-{i}", counts[i])[0] for i, p in enumerate(prompts)]
    gate = threading.Barrier(8)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        jobs = [
            pool.submit(stream, p, f"multi-{i}", counts[i], gate)
            for i, p in enumerate(prompts)
        ]
        for i, job in enumerate(jobs):
            assert job.result() == (refs[i], 0), i
        ready = threading.Event()
        long = pool.submit(stream, prompts[0], "admission", 160, ready=ready)
        assert ready.wait(30)
        assert stream(prompts[1], "cancel", 150, cancel=True) is None
        assert stream(prompts[2], "late", counts[2])[0] == refs[2]
        assert not long.done(), "new clients queued behind the entire response"
        assert long.result()[0].startswith(refs[0])
    print("Eight streams, staggered admission, cancellation and greedy parity passed")


if __name__ == "__main__":
    run()
