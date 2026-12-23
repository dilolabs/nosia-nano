"""Use only the ephemeral server and synthetic key supplied by the Rust test."""

import os
import sys

import anthropic


def rejected(exc, status, action):
    try:
        action()
    except exc as error:
        assert error.status_code == status
        assert error.response.json()["type"] == "error"
    else:
        raise AssertionError(f"expected {status}")


def main():
    if not __debug__:
        raise SystemExit("SDK tests require assertions")
    port = int(sys.argv[1])
    key = os.environ["NANO_SOCKET_FIXTURE"]
    assert 1024 <= port <= 65535 and len(key) == 64
    assert (
        "ANTHROPIC_API_KEY" not in os.environ
        and "ANTHROPIC_AUTH_TOKEN" not in os.environ
    )
    model = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
    image = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": os.environ["NANO_PNG_FIXTURE"],
        },
    }
    plain = {
        "model": model,
        "system": "brief",
        "messages": [{"role": "user", "content": "read"}],
    }
    base = {
        **plain,
        "messages": [
            {"role": "user", "content": [image, {"type": "text", "text": "read"}]}
        ],
    }
    tools = [
        {
            "name": "read",
            "input_schema": {
                "type": "object",
                "properties": {"n": {"type": "integer"}},
                "required": ["n"],
            },
        }
    ]
    task = {**base, "tools": tools}
    with anthropic.Anthropic(
        base_url=f"http://127.0.0.1:{port}",
        api_key=key,
        timeout=10,
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(
            trust_env=False, follow_redirects=False
        ),
    ) as client:
        rejected(
            anthropic.AuthenticationError,
            401,
            lambda: client.with_options(api_key="invalid").messages.count_tokens(
                **plain
            ),
        )
        rejected(
            anthropic.NotFoundError,
            404,
            lambda: client.messages.count_tokens(**{**plain, "model": "unknown"}),
        )
        rejected(
            anthropic.BadRequestError,
            400,
            lambda: client.messages.create(**plain, max_tokens=8, extra_body={"n": 2}),
        )
        original = client.messages.count_tokens(**plain).input_tokens
        n = client.messages.count_tokens(**base).input_tokens
        assert n == original + 2  # one 28x28 patch and the image separator

        result = client.messages.create(**base, max_tokens=64)
        assert result.model == model and result.id.startswith("msg_")
        assert result.stop_reason == "end_turn" and result.stop_sequence is None
        assert result.usage.input_tokens == n and result.usage.output_tokens > 1
        assert len(result.content) == 1 and result.content[0].text == "OK"
        with client.messages.stream(**base, max_tokens=64) as stream:
            assert "".join(stream.text_stream) == "OK"
            final = stream.get_final_message()
        assert [(b.type, b.text) for b in final.content] == [
            (b.type, b.text) for b in result.content
        ]
        assert final.usage.input_tokens == result.usage.input_tokens
        assert final.usage.output_tokens == result.usage.output_tokens
        assert final.id != result.id and final.stop_reason == result.stop_reason
        with client.messages.create(**base, max_tokens=64, stream=True) as stream:
            events = list(stream)
        kinds = [event.type for event in events]
        assert kinds[:2] == ["message_start", "content_block_start"]
        assert kinds[-3:] == ["content_block_stop", "message_delta", "message_stop"]
        assert set(kinds[2:-3]) == {"content_block_delta"}
        assert "".join(event.delta.text for event in events[2:-3]) == "OK"

        tool_n = client.messages.count_tokens(**task).input_tokens
        result = client.messages.create(**task, max_tokens=64)
        with client.messages.stream(**task, max_tokens=64) as stream:
            turn = stream.get_final_message()
        for answer in (result, turn):
            assert (
                answer.stop_reason == "tool_use" and answer.usage.input_tokens == tool_n
            )
            (call,) = answer.content
            assert call.type == "tool_use" and call.id and call.name == "read"
            assert call.input == {"n": 1}
        follow = {
            **task,
            "messages": [
                *task["messages"],
                {"role": "assistant", "content": turn.content},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": turn.content[0].id,
                            "content": "YES",
                        }
                    ],
                },
            ],
        }
        replay_n = client.messages.count_tokens(**follow).input_tokens
        replay = client.messages.create(**follow, max_tokens=64)
        assert replay.usage.input_tokens == replay_n > tool_n
        assert replay.content[0].text == "YES"
        cut = client.messages.create(**task, max_tokens=1)
        assert cut.stop_reason == "max_tokens" and cut.content == []
        try:
            with client.messages.stream(**base, max_tokens=64) as stream:
                stream.get_final_message()
        except anthropic.APIStatusError as error:
            assert "api_error" in str(error)
        else:
            raise AssertionError("stream error was reported as success")
    print("Anthropic", anthropic.__version__, "Messages loopback passed")


if __name__ == "__main__":
    main()
