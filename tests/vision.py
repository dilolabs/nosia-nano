"""Local vision qualification. Run with Pillow on a private Nano endpoint."""

import argparse
import base64
import io
import json
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError

from advanced import CHAT, MODEL, events, request
from PIL import Image, ImageDraw, ImageFont


def fixture(color, fmt="PNG", size=224, label=None, animated=False):
    img = Image.new("RGB", (size, size), color)
    if label:
        draw = ImageDraw.Draw(img)
        draw.text(
            (size / 2, size / 2),
            label,
            font=ImageFont.load_default(size=size // 4),
            fill="black",
            anchor="mm",
        )
    buf = io.BytesIO()
    options = (
        {"save_all": True, "append_images": [Image.new("RGB", img.size, "black")]}
        if animated
        else {}
    )
    img.save(buf, format=fmt, **options)
    data = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/{fmt.lower()};base64,{data}"


QUESTION = "What is the single dominant color of this image? Reply with one English color word."
COLORS = ["red", "green", "blue", "yellow"]
SCHEMA = {
    "type": "object",
    "properties": {"color": {"type": "string", "enum": COLORS}},
    "required": ["color"],
    "additionalProperties": False,
}


def chat(*urls, question=QUESTION):
    parts = [{"type": "image_url", "image_url": {"url": url}} for url in urls]
    parts.append({"type": "text", "text": question})
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": parts}],
        "max_tokens": 96,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def colors(text):
    return re.findall(r"\b(?:red|green|blue|yellow)\b", text.lower())


def cached(data):
    return data["usage"]["prompt_tokens_details"]["cached_tokens"]


def answer(body, expected_cached=None):
    start = time.monotonic()
    data = request(CHAT, **body)
    elapsed = time.monotonic() - start
    if expected_cached is not None:
        assert cached(data) == expected_cached, data["usage"]
    tokens = request(
        "/tokenize",
        messages=body["messages"],
        chat_template_kwargs=body["chat_template_kwargs"],
    )
    assert data["usage"]["prompt_tokens"] == tokens["count"] == len(tokens["tokens"])
    choice = data["choices"][0]
    assert choice["finish_reason"] == "stop"
    return choice["message"]["content"], tokens["tokens"], elapsed


def check_single(item):
    expected, url = item
    text, tokens, elapsed = answer(chat(url))
    assert colors(text) == [expected], (expected, text)
    return {"color": expected, "positions": len(tokens), "seconds": round(elapsed, 3)}


def archive_frame(page):
    img = Image.new("RGB", (784, 784), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=16)
    for row in range(35):
        text = f"Page {page} line {row}: assistant read file {row}. Tool returned OK."
        draw.text((8, 22 * row), text, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def tool_loop(red):
    # Like omp snapcompact: rebuild text, ordered archive frames and retained
    # history on both requests. Keep the tool definitions in the prefix.
    body = chat(
        archive_frame(1),
        archive_frame(2),
        red,
        question="Call record once with the dominant color of the final image. "
        "Then reply with the confirmation code returned by the tool.",
    )
    parts = body["messages"][0]["content"]
    parts.insert(0, {"type": "text", "text": "Archived conversation follows."})
    parts.insert(
        3,
        {
            "type": "text",
            "text": "End of archive. Retained log:\n"
            + "".join(f"Read file {i}: OK.\n" for i in range(100))
            + "Current screenshot:",
        },
    )
    tool = {
        "type": "function",
        "function": {"name": "record", "parameters": SCHEMA, "strict": True},
    }
    body.update(tools=[tool], parallel_tool_calls=False, cache_salt=uuid.uuid4().hex)
    first = request(CHAT, **body, tool_choice="required")
    assert cached(first) == 0 and 2048 < first["usage"]["prompt_tokens"] < 4096
    reply = first["choices"][0]
    assert reply["finish_reason"] == "tool_calls"
    call = reply["message"]["tool_calls"][0]
    assert call["function"]["name"] == "record"
    assert json.loads(call["function"]["arguments"]) == {"color": "red"}
    body["messages"].extend(
        [
            reply["message"],
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": "Confirmation: 4827",
            },
        ]
    )
    followup = request(CHAT, **body)
    assert cached(followup) == 2048, followup["usage"]
    answer = followup["choices"][0]
    assert answer["finish_reason"] == "stop" and "4827" in answer["message"]["content"]


def invalid(red):
    for bad in [
        "https://example.invalid/sensitive",
        "file:///sensitive",
        "data:image/png;base64,sensitive!",
        red.replace("png", "jpeg"),
        fixture("red", animated=True),
        fixture("red", "WEBP", animated=True),
    ]:
        try:
            request(CHAT, **chat(bad))
        except HTTPError as exc:
            msg = exc.read()
            assert exc.code == 400 and b"sensitive" not in msg and b"base64," not in msg
            continue
        raise AssertionError("invalid input accepted")
    try:
        request(CHAT, **chat(*([red] * (int(os.environ.get("NANO_MAX_IMAGES", 4)) + 1))))
    except HTTPError as exc:
        assert exc.code == 400
    else:
        raise AssertionError("too many images accepted")
    body = chat(question="What is two plus three? Reply with a single digit.")
    assert "5" in request(CHAT, **body)["choices"][0]["message"]["content"]


def live():
    red, blue = fixture("red"), fixture("blue")
    tests = [
        ("red", red),
        ("blue", blue),
        ("green", fixture("lime", "JPEG")),
        ("yellow", fixture("yellow", "WEBP")),
    ]
    for item in tests:
        print(json.dumps(check_single(item)), flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        print("concurrent", list(pool.map(check_single, tests)), flush=True)
    salt = uuid.uuid4().hex
    body = dict(chat(red), cache_salt=salt)
    _, ids, _ = answer(body, 0)
    text, _, _ = answer(body, len(ids))
    assert colors(text) == ["red"]
    text, other, _ = answer(dict(chat(blue), cache_salt=salt), 0)
    assert ids == other and colors(text) == ["blue"]
    print("exact replay and same-size image isolation OK", flush=True)
    ordered = "Give the color of image one and then of image two, in order. Only two English color words."
    previous = None
    for urls, expected in [
        ([red, blue], ["red", "blue"]),
        ([blue, red], ["blue", "red"]),
    ]:
        body = chat(*urls, question=ordered)
        text, ids, _ = answer(dict(body, cache_salt=salt), 0)
        assert colors(text) == expected, (expected, text)
        assert ids.count(13) == 2
        assert previous is None or ids == previous
        previous = ids
    print("ordered attachments and identical marker sequences OK", flush=True)
    yellow = fixture("yellow", size=1540)
    text, ids, elapsed = answer(dict(chat(yellow), cache_salt=salt), 0)
    assert colors(text) == ["yellow"] and ids.count(10) == 3025
    assert (
        ids.count(12) == 54
        and ids.count(13) == 1
        and ids.index(10) < 2048 < ids.index(13)
    )
    # Resume inside the first frame and supply a new one in the suffix.
    body = chat(yellow, blue, question=ordered)
    text, _, _ = answer(dict(body, cache_salt=salt), 2048)
    assert colors(text) == ["yellow", "blue"]
    print(f"maximum grid / resume inside image OK (cold {elapsed:.3f}s)", flush=True)
    body = chat(
        blue, question="Return the dominant color of the image as JSON with key color."
    )
    fmt = {
        "type": "json_schema",
        "json_schema": {"name": "sample", "strict": True, "schema": SCHEMA},
    }
    chunks = events(CHAT, **body, response_format=fmt)
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in chunks)
    assert json.loads(text) == {"color": "blue"}
    tool_loop(red)
    print("Chat SSE + JSON and cached multi-frame tool loop OK", flush=True)
    parts = [
        {"type": "input_image", "image_url": blue, "detail": "auto"},
        {"type": "input_text", "text": QUESTION},
    ]
    resp = {
        "model": MODEL,
        "input": [{"role": "user", "content": parts}],
        "cache_salt": uuid.uuid4().hex,
        "max_output_tokens": 512,
        "temperature": 0,
        "reasoning": {"effort": "low"},
    }
    data = request("/responses", **resp)
    assert data["status"] == "completed"
    assert data["usage"]["input_tokens_details"]["cached_tokens"] == 0
    message = next(x for x in data["output"] if x["type"] == "message")
    assert colors(message["content"][0]["text"]) == ["blue"]
    replay = request("/responses", **resp)
    assert (
        replay["usage"]["input_tokens_details"]["cached_tokens"]
        == data["usage"]["input_tokens"]
    )
    parts[0]["image_url"] = red
    chunks = events("/responses", **resp)
    assert chunks[-1]["type"] == "response.completed"
    assert chunks[-1]["response"]["usage"]["input_tokens_details"]["cached_tokens"] == 0
    text = "".join(
        e["delta"] for e in chunks if e["type"] == "response.output_text.delta"
    )
    assert colors(text) == ["red"]
    print("Responses + SSE OK", flush=True)
    text, _, _ = answer(
        chat(
            fixture("white", size=448, label="4827"),
            question="Transcribe the four digits. Reply only with the digits.",
        )
    )
    assert "4827" in text, text
    invalid(red)
    print("OCR, invalid inputs, text after failure OK", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    if parser.parse_args().live:
        live()
    else:
        for fmt in ["PNG", "JPEG", "WEBP"]:
            url = fixture("white", fmt, 448, label="4827")
            with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as img:
                assert img.format == fmt and img.size == (448, 448)
        assert archive_frame(1) == archive_frame(1) != archive_frame(2)
        print("Vision fixtures OK. Use --live to test an idle server.")
