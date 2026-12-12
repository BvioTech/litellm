import json
import struct
import zlib
from collections.abc import Mapping
from typing import Final
from unittest.mock import Mock

import pytest
from aiohttp import web

import litellm
from litellm import Router
from litellm.router_api import ChangeSet
from litellm.router_utils.cooldown_handlers import async_get_cooldown_deployments as _async_get_cooldown_deployments

BEDROCK_ACCOUNT_DENIED_MESSAGE: Final = "Access to Anthropic models is not allowed for this account."
BEDROCK_UNSUPPORTED_THINKING_MESSAGE: Final = "thinking.type.enabled is not supported for this model"
HEALTHY_RESPONSE: Final = "healthy-response"


def _bedrock_stream_event(event_type: str, payload: Mapping[str, object]) -> bytes:
    headers: Final = b"".join(
        bytes((len(name),)) + name.encode() + b"\x07" + struct.pack(">H", len(value)) + value.encode()
        for name, value in (
            (":message-type", "event"),
            (":event-type", event_type),
            (":content-type", "application/json"),
        )
    )
    data: Final = json.dumps(payload).encode()
    prelude: Final = struct.pack(">II", len(headers) + len(data) + 16, len(headers))
    message: Final = prelude + struct.pack(">I", zlib.crc32(prelude)) + headers + data
    return message + struct.pack(">I", zlib.crc32(message))


def _bedrock_success_stream() -> bytes:
    return b"".join(
        (
            _bedrock_stream_event("messageStart", {"role": "assistant"}),
            _bedrock_stream_event("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": HEALTHY_RESPONSE}}),
            _bedrock_stream_event("contentBlockStop", {"contentBlockIndex": 0}),
            _bedrock_stream_event("messageStop", {"stopReason": "end_turn"}),
            _bedrock_stream_event("metadata", {"usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}}),
        )
    )


def _retry_succeeds(account_denied: bool, healthy_peer: bool, num_retries: int) -> bool:
    return account_denied and healthy_peer and num_retries > 0


def _expected_cooldowns(account_denied: bool, healthy_peer: bool, num_retries: int) -> list[str]:
    # The account-level denial is never a cooldown: the deployment is blocked instead.
    return []


def _expected_blocked(account_denied: bool, healthy_peer: bool, num_retries: int) -> list[str]:
    third_deployment: Final = "healthy" if healthy_peer else "denied-2"
    if not account_denied:
        return []
    if num_retries == 0:
        return ["denied-0"]
    if healthy_peer:
        return ["denied-0", "denied-1"]
    return ["denied-0", "denied-1", third_deployment]


def _expected_requests(account_denied: bool, healthy_peer: bool, num_retries: int) -> list[str]:
    if account_denied and num_retries > 0:
        return ["denied-0", "denied-1", "healthy" if healthy_peer else "denied-2"]
    return ["denied-0"]


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["chat_completions", "anthropic_messages"])
@pytest.mark.parametrize("account_denied", [True, False])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("num_retries,healthy_peer", [(0, True), (2, True), (5, False)])
async def test_bedrock_account_denial_retries_healthy_deployment(
    entrypoint: str,
    account_denied: bool,
    stream: bool,
    num_retries: int,
    healthy_peer: bool,
    unused_tcp_port: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: Final = Mock()
    alerts: Final[list[str]] = []
    monkeypatch.setattr("litellm.router_utils.denied_account_block.schedule_feishu_text_alert", alerts.append)

    async def respond(request: web.Request) -> web.Response:
        received(request.path)
        if "denied-" in request.path:
            message: Final = BEDROCK_ACCOUNT_DENIED_MESSAGE if account_denied else BEDROCK_UNSUPPORTED_THINKING_MESSAGE
            return web.json_response(
                {"message": message},
                status=400,
            )
        if request.path.endswith("converse-stream"):
            return web.Response(
                body=_bedrock_success_stream(),
                content_type="application/vnd.amazon.eventstream",
            )
        return web.json_response(
            {
                "output": {"message": {"role": "assistant", "content": [{"text": HEALTHY_RESPONSE}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
            },
        )

    app: Final = web.Application()
    app.router.add_post("/{path:.*}", respond)
    runner: Final = web.AppRunner(app)
    await runner.setup()
    site: Final = web.TCPSite(runner, "127.0.0.1", unused_tcp_port)
    await site.start()
    # One AWS account per deployment mirrors production, where each application inference
    # profile ARN belongs to its own account. Only the denied deployment is blocked either
    # way: the handling is per deployment, not per account.
    bedrock_model_prefix: Final = "bedrock/arn:aws:bedrock:us-east-2:{account}:application-inference-profile/"
    accounts: Final = ("000000000001", "000000000002", "000000000003")
    third_deployment: Final = "healthy" if healthy_peer else "denied-2"
    router: Final = Router(
        model_list=[
            {
                "model_name": "claude-opus-5",
                "litellm_params": {
                    "model": f"{bedrock_model_prefix.format(account=account)}{deployment}",
                    "aws_region_name": "us-east-2",
                    "aws_access_key_id": "offline-access-key",
                    "aws_secret_access_key": "offline-secret-key",
                    "api_base": f"http://127.0.0.1:{unused_tcp_port}",
                    "order": order,
                },
                "model_info": {"id": deployment, "base_model": "us.anthropic.claude-opus-5"},
            }
            for order, (account, deployment) in enumerate(zip(accounts, ("denied-0", "denied-1", third_deployment)))
        ],
        num_retries=num_retries,
        allowed_fails=100,
        cooldown_time=300,
    )
    try:
        call: Final = router.acompletion if entrypoint == "chat_completions" else router.anthropic_messages
        request: Final = call(
            model="claude-opus-5",
            messages=[{"role": "user", "content": "test"}],
            max_tokens=64,
            stream=stream,
            disable_fallbacks=True,
        )
        if _retry_succeeds(account_denied, healthy_peer, num_retries):
            response: Final = await request
            if stream:
                chunks: Final = [chunk async for chunk in response]
                if entrypoint == "chat_completions":
                    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == HEALTHY_RESPONSE
                else:
                    events: Final = b"".join(chunks)
                    assert events.count(HEALTHY_RESPONSE.encode()) == 1
                    assert events.count(b"event: message_stop") == 1
            elif entrypoint == "chat_completions":
                assert response.choices[0].message.content == HEALTHY_RESPONSE
            else:
                assert response["content"][0]["text"] == HEALTHY_RESPONSE
            assert sorted(await _async_get_cooldown_deployments(router, None)) == _expected_cooldowns(
                account_denied, healthy_peer, num_retries
            )
        else:
            with pytest.raises(
                litellm.BadRequestError,
                match=BEDROCK_ACCOUNT_DENIED_MESSAGE if account_denied else BEDROCK_UNSUPPORTED_THINKING_MESSAGE,
            ):
                await request
            assert sorted(await _async_get_cooldown_deployments(router, None)) == _expected_cooldowns(
                account_denied, healthy_peer, num_retries
            )
        expected_blocked: Final = _expected_blocked(account_denied, healthy_peer, num_retries)
        model_list: Final = router.get_model_list(model_name="claude-opus-5") or []
        # Blocking leaves the candidate list intact, unlike removing the deployment: the
        # retry guard counts all_deployments, so shrinking it would strand a 2-deployment
        # model group on its first denial.
        assert sorted(d["model_info"]["id"] for d in model_list) == sorted(("denied-0", "denied-1", third_deployment))
        assert sorted(d["model_info"]["id"] for d in model_list if d["model_info"].get("blocked") is True) == sorted(
            expected_blocked
        )
        assert len(alerts) == len(expected_blocked)
        assert [mock_call.args[0].rsplit("/", 2)[1] for mock_call in received.call_args_list] == _expected_requests(
            account_denied, healthy_peer, num_retries
        )
    finally:
        router.reset()
        await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["chat_completions", "anthropic_messages"])
@pytest.mark.parametrize("replacement", [None, "profile", "credentials"])
@pytest.mark.parametrize("status", [400, 403])
@pytest.mark.parametrize("stream", [True, False])
async def test_bedrock_account_denial_falls_over_with_only_two_deployments(
    entrypoint: str,
    unused_tcp_port: int,
    monkeypatch: pytest.MonkeyPatch,
    replacement: str | None,
    status: int,
    stream: bool,
) -> None:
    """A denied deployment plus one healthy peer still serves the request.

    Regression: pausing via `blocked` keeps the deployment in `all_deployments`, which
    `should_retry_this_error` counts. Removing it from the model list instead dropped that
    count to 1 and tripped the "no other deployment to try" guard, so the smallest
    interesting model group raised the denial to the caller instead of failing over.
    """
    alerts: Final = Mock()
    monkeypatch.setattr("litellm.router_utils.denied_account_block.schedule_feishu_text_alert", alerts)
    received: Final = Mock()

    async def respond(request: web.Request) -> web.Response:
        received(request.path)
        if "denied" in request.path:
            if replacement is not None:
                original: Final = router.registry().deployment("denied-0")
                assert original is not None
                change: Final = (
                    {"model": f"{prefix.format(account='000000000003')}replacement"}
                    if replacement == "profile"
                    else {"aws_access_key_id": "new-offline-key", "aws_secret_access_key": "new-offline-secret"}
                )
                params: Final = original.litellm_params.model_copy(update=change)
                router.apply(ChangeSet(upsert=(original.model_copy(update={"litellm_params": params}),)))
            return web.json_response({"message": BEDROCK_ACCOUNT_DENIED_MESSAGE}, status=status)
        if request.path.endswith("converse-stream"):
            return web.Response(body=_bedrock_success_stream(), content_type="application/vnd.amazon.eventstream")
        return web.json_response(
            {
                "output": {"message": {"role": "assistant", "content": [{"text": HEALTHY_RESPONSE}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
            },
        )

    app: Final = web.Application()
    app.router.add_post("/{path:.*}", respond)
    runner: Final = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()
    prefix: Final = "bedrock/arn:aws:bedrock:us-east-2:{account}:application-inference-profile/"
    router: Final = Router(
        model_list=[
            {
                "model_name": "claude-opus-5",
                "litellm_params": {
                    "model": f"{prefix.format(account=account)}{deployment}",
                    "aws_region_name": "us-east-2",
                    "aws_access_key_id": "offline-access-key",
                    "aws_secret_access_key": "offline-secret-key",
                    "api_base": f"http://127.0.0.1:{unused_tcp_port}",
                    "order": order,
                },
                "model_info": {"id": deployment, "base_model": "us.anthropic.claude-opus-5"},
            }
            for order, (account, deployment) in enumerate((("000000000001", "denied-0"), ("000000000002", "healthy")))
        ],
        num_retries=2,
        allowed_fails=100,
    )
    try:
        call: Final = router.acompletion if entrypoint == "chat_completions" else router.anthropic_messages
        response: Final = await call(
            model="claude-opus-5",
            messages=[{"role": "user", "content": "test"}],
            max_tokens=64,
            disable_fallbacks=True,
            stream=stream,
        )
        if stream:
            chunks: Final = [chunk async for chunk in response]
            if entrypoint == "chat_completions":
                assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == HEALTHY_RESPONSE
            else:
                assert b"".join(chunks).count(HEALTHY_RESPONSE.encode()) == 1
        elif entrypoint == "chat_completions":
            assert response.choices[0].message.content == HEALTHY_RESPONSE
        else:
            assert response["content"][0]["text"] == HEALTHY_RESPONSE
        assert [mock_call.args[0].rsplit("/", 2)[1] for mock_call in received.call_args_list] == ["denied-0", "healthy"]
        blocked: Final = {
            d["model_info"]["id"]: d["model_info"].get("blocked") is True
            for d in router.get_model_list(model_name="claude-opus-5") or []
        }
        assert blocked == {"denied-0": replacement is None, "healthy": False}
        assert alerts.call_count == int(replacement is None)
    finally:
        router.reset()
        await runner.cleanup()
