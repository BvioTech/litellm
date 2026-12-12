import json
from typing import Final

import pytest
from integration._support.upstream import aws_event_stream_frame
from integration._support.wire import Reply, Request, wire_server

import litellm

_MODEL: Final = "bedrock/arn:aws:bedrock:us-east-2:111122223333:application-inference-profile/testprofile"
_DENIED: Final = '"thinking.type.adaptive" is not supported for this model. Use "thinking.type.enabled".'
_USAGE: Final = {"inputTokens": 12, "outputTokens": 1, "totalTokens": 13}


def _success(request: Request) -> Reply:
    if request.target.endswith("converse-stream"):
        events: Final = (
            ("messageStart", {"role": "assistant"}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "ok"}}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("messageStop", {"stopReason": "end_turn"}),
            ("metadata", {"usage": _USAGE}),
        )
        return Reply(
            content_type="application/vnd.amazon.eventstream",
            body=b"".join(
                aws_event_stream_frame(
                    {":message-type": "event", ":event-type": name, ":content-type": "application/json"},
                    json.dumps(event).encode(),
                )
                for name, event in events
            ),
        )
    return Reply(
        body=json.dumps(
            {
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": _USAGE,
            }
        ).encode()
    )


def _router(url: str, base_model: str | None = None) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "profile",
                "litellm_params": {
                    "model": _MODEL,
                    "aws_region_name": "us-east-2",
                    "api_base": url,
                    "aws_access_key_id": "offline-key",
                    "aws_secret_access_key": "offline-secret",
                },
                "model_info": {"id": "testprofile", "base_model": base_model},
            }
        ],
        num_retries=0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["sync", "async", "messages"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("legacy", [True, False])
async def test_opaque_profile_budget_is_only_used_after_explicit_adaptive_rejection(
    route: str, stream: bool, legacy: bool
) -> None:
    def handle(request: Request) -> Reply:
        fields: Final = json.loads(request.body)["additionalModelRequestFields"]
        if fields["thinking"]["type"] == "adaptive" and legacy:
            return Reply(status=400, body=json.dumps({"message": _DENIED}).encode())
        return _success(request)

    with wire_server(handle) as wire:
        router: Final = _router(wire.url)
        thinking: Final = {"type": "adaptive"}
        output: Final = {"effort": "high"}
        kwargs: Final = dict(
            model="profile",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1800,
            thinking=thinking,
            output_config=output,
            stream=stream,
        )
        try:
            if route == "sync":
                response = router.completion(**kwargs)
                text = (
                    "".join(chunk.choices[0].delta.content or "" for chunk in response)
                    if stream
                    else response.choices[0].message.content
                )
            elif route == "async":
                response = await router.acompletion(**kwargs)
                text = (
                    "".join([chunk.choices[0].delta.content or "" async for chunk in response])
                    if stream
                    else response.choices[0].message.content
                )
            else:
                response = await router.anthropic_messages(**kwargs)
                text = (
                    b"".join([chunk async for chunk in response]).decode() if stream else response["content"][0]["text"]
                )
            assert "ok" in text
            requests: Final = wire.drain()
            assert len(requests) == (2 if legacy else 1)
            first: Final = json.loads(requests[0].body)
            assert first["additionalModelRequestFields"]["thinking"]["type"] == "adaptive"
            assert first["additionalModelRequestFields"]["output_config"] == output
            if legacy:
                second: Final = json.loads(requests[1].body)
                assert requests[1].target == requests[0].target
                assert requests[1].headers["authorization"] != requests[0].headers["authorization"]
                assert second["messages"] == first["messages"]
                fields: Final = second["additionalModelRequestFields"]
                assert fields["thinking"] == {"type": "enabled", "budget_tokens": 1799}
                assert "output_config" not in fields
            assert thinking == {"type": "adaptive"} and output == {"effort": "high"}
        finally:
            router.reset()


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [True, False])
async def test_profile_stream_keeps_bedrock_usage_when_metadata_omits_latency(sync: bool) -> None:
    with wire_server(_success) as wire:
        router: Final = _router(wire.url)
        kwargs: Final = dict(
            model="profile",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            stream_options={"include_usage": True},
        )
        try:
            chunks: Final = (
                list(router.completion(**kwargs))
                if sync
                else [chunk async for chunk in await router.acompletion(**kwargs)]
            )
            usages: Final = [chunk.usage for chunk in chunks if getattr(chunk, "usage", None) is not None]
            assert [(u.prompt_tokens, u.completion_tokens, u.total_tokens) for u in usages] == [(12, 1, 13)]
            assert len(wire.drain()) == 1
        finally:
            router.reset()


@pytest.mark.parametrize(
    "status,message,base_model,limit,attempts",
    [
        (400, _DENIED, None, 4096, 2),
        (400, f"The model returned the following errors: {_DENIED}", None, 4096, 2),
        (
            400,
            "thinking: Input tag 'adaptive' found using 'type' does not match any of the expected tags: 'enabled', 'disabled'",
            None,
            4096,
            2,
        ),
        (400, _DENIED, None, 1024, 1),
        (400, _DENIED, "us.anthropic.claude-opus-4-6-v1", 4096, 1),
        (400, f"Invalid input echo: {_DENIED}", None, 4096, 1),
        (400, '"thinking.type.enabled" is not supported for this model.', None, 4096, 1),
        (403, _DENIED, None, 4096, 1),
    ],
)
def test_profile_retry_is_bounded_to_one_specific_validation_error(
    status: int, message: str, base_model: str | None, limit: int, attempts: int
) -> None:
    with wire_server(lambda _: Reply(status=status, body=json.dumps({"message": message}).encode())) as wire:
        router: Final = _router(wire.url, base_model)
        try:
            with pytest.raises((litellm.BadRequestError, litellm.PermissionDeniedError)):
                router.completion(
                    model="profile",
                    messages=[{"role": "user", "content": "hi"}],
                    max_tokens=limit,
                    thinking={"type": "adaptive"},
                )
            requests: Final = wire.drain()
            assert len(requests) == attempts
            if attempts == 2:
                fields: Final = json.loads(requests[1].body)["additionalModelRequestFields"]
                assert fields["thinking"]["type"] == "enabled"
                assert 1024 <= fields["thinking"]["budget_tokens"] < limit
        finally:
            router.reset()


@pytest.mark.parametrize(
    "base_model,mode",
    [("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "enabled"), ("us.anthropic.claude-opus-4-6-v1", "adaptive")],
)
def test_declared_capabilities_select_the_right_body_before_sending(base_model: str, mode: str) -> None:
    with wire_server(_success) as wire:
        router: Final = _router(wire.url, base_model)
        try:
            response: Final = router.completion(
                model="profile",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=4096,
                thinking={"type": "adaptive"},
            )
            assert response.choices[0].message.content == "ok"
            (request,) = wire.drain()
            fields: Final = json.loads(request.body)["additionalModelRequestFields"]
            assert fields["thinking"]["type"] == mode
            assert ("budget_tokens" in fields["thinking"]) is (mode == "enabled")
        finally:
            router.reset()
