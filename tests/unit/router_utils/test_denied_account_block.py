"""
Bedrock account-level Anthropic denial: the deployment is blocked, not cooled down.

Bedrock reports the denial as a 400 ValidationException (Error 002) whose body is
`{"message": "Access to Anthropic models is not allowed for this account."}`. Clearing it
needs an AWS-side change, so one match pauses the deployment via `model_info.blocked` and
alerts through FEISHU_WEBHOOK_URL.
"""

import asyncio
import json
import sys
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, patch

import httpx
import pytest

import litellm
from litellm.router_api import ChangeSet
from litellm.router_rust.invoke.streaming import StreamAttempt
from litellm.router_utils.cooldown_handlers import _async_get_cooldown_deployments
from litellm.router_utils.denied_account_block import (
    block_denied_bedrock_deployment,
    deployment_revision,
    is_bedrock_account_access_denied,
    persist_blocked_deployment,
    upstream_error_message,
)

DENIED: Final = "Access to Anthropic models is not allowed for this account."
UNRELATED: Final = "thinking.type.enabled is not supported for this model"
ARN: Final = "bedrock/arn:aws:bedrock:us-east-2:111111111111:application-inference-profile/{name}"
ALERT: Final = "litellm.router_utils.denied_account_block.schedule_feishu_text_alert"
PERSIST: Final = "litellm.router_utils.denied_account_block._schedule_blocked_persistence"


def _exception(
    body: str,
    provider: str = "bedrock",
    status: int = 400,
    suffix: str = ". Received Model Group=claude-opus-5",
) -> litellm.BadRequestError | litellm.PermissionDeniedError:
    """A litellm exception shaped exactly as `exception_type` builds it for Bedrock."""
    error_class: Final = litellm.BadRequestError if status == 400 else litellm.PermissionDeniedError
    return error_class(
        message=f"BedrockException - {body}{suffix}",
        model="us.anthropic.claude-opus-5",
        llm_provider=provider,
        response=httpx.Response(status, request=httpx.Request("POST", "https://bedrock.example/converse")),
    )


def _attempt(deployment_id: str) -> Mapping[str, object]:
    return {
        "model_name": "claude-opus-5",
        "litellm_params": {"model": ARN.format(name=deployment_id)},
        "model_info": {"id": deployment_id},
    }


def _router(*deployment_ids: str, **kwargs) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "claude-opus-5",
                "litellm_params": {"model": ARN.format(name=deployment_id)},
                "model_info": {"id": deployment_id},
            }
            for deployment_id in deployment_ids
        ],
        **kwargs,
    )


@pytest.mark.parametrize(
    "body,expected",
    [
        # The non-streaming Bedrock path: `err.response.text`, plain JSON.
        (json.dumps({"message": DENIED}), True),
        # The streaming path raises `BedrockError(message=str(response.read()))`, so the
        # body is a bytes *repr*. Regression: parsing this as JSON fails outright.
        (str(json.dumps({"message": DENIED}).encode()), True),
        # Bedrock appends remediation hints to the same sentence.
        (json.dumps({"message": f"{DENIED} For additional access options, contact AWS Sales."}), True),
        # AWS is inconsistent about this key's case across services.
        (json.dumps({"Message": DENIED}), True),
        (json.dumps({"__type": "AccessDeniedException", "message": DENIED}), True),
        # A body that is not JSON at all.
        (DENIED, True),
        (" access TO Anthropic  models is not allowed for this account ", True),
        (json.dumps({"message": UNRELATED}), False),
        # Regression: a request whose own prompt echoes the sentence back inside an
        # ordinary validation error must not pause the deployment.
        (json.dumps({"message": f"Invalid input: the prompt says {DENIED}"}), False),
        (json.dumps({"error": {"message": DENIED}}), False),
        (json.dumps({"message": None}), False),
        (json.dumps([DENIED]), False),
    ],
)
def test_detects_only_the_account_denial(body: str, expected: bool) -> None:
    assert is_bedrock_account_access_denied(_exception(body)) is expected


@pytest.mark.parametrize("status", [400, 403])
def test_both_status_codes_bedrock_reports_are_detected(status: int) -> None:
    assert is_bedrock_account_access_denied(_exception(json.dumps({"message": DENIED}), status=status)) is True


@pytest.mark.parametrize("provider", ["openai", "anthropic", "vertex_ai"])
def test_other_providers_are_ignored(provider: str) -> None:
    assert is_bedrock_account_access_denied(_exception(json.dumps({"message": DENIED}), provider=provider)) is False


def test_non_litellm_exceptions_are_ignored() -> None:
    assert is_bedrock_account_access_denied(RuntimeError(DENIED)) is False
    assert is_bedrock_account_access_denied(None) is False


def test_upstream_message_survives_the_appended_model_group_suffix() -> None:
    """The router appends ". Received Model Group=..." after the body; it must not be
    swallowed into the bytes literal nor break the decode."""
    assert upstream_error_message(_exception(str(json.dumps({"message": DENIED}).encode()))) == DENIED


@pytest.mark.asyncio
async def test_denial_blocks_the_deployment_and_takes_it_out_of_routing() -> None:
    router: Final = _router("denied", "healthy")
    try:
        with patch(ALERT) as alert, patch(PERSIST) as persist:
            assert block_denied_bedrock_deployment(
                router=router,
                attempted=_attempt("denied"),
                exception=_exception(json.dumps({"message": DENIED})),
                model_group="claude-opus-5",
            )
        blocked: Final = {
            d["model_info"]["id"]: d["model_info"].get("blocked")
            for d in router.get_model_list(model_name="claude-opus-5") or []
        }
        assert blocked == {"denied": True, "healthy": None}
        all_deployments = router.get_model_list(model_name="claude-opus-5") or []
        healthy = await router.select(model="claude-opus-5", request_kwargs={}, kind="healthy")
        assert [d["model_info"]["id"] for d in healthy] == ["healthy"]
        # Blocking must not shrink the candidate list the retry guard counts.
        assert sorted(d["model_info"]["id"] for d in all_deployments) == ["denied", "healthy"]
        assert await _async_get_cooldown_deployments(router, None) == []
        persist.assert_not_called()
        assert alert.call_count == 1
    finally:
        router.reset()


@pytest.mark.asyncio
async def test_only_the_failed_deployment_is_blocked() -> None:
    """A sibling on the same AWS account keeps serving until a request of its own is denied."""
    router: Final = _router("denied", "sibling-same-account")
    try:
        with patch(ALERT), patch(PERSIST):
            block_denied_bedrock_deployment(
                router=router,
                attempted=_attempt("denied"),
                exception=_exception(json.dumps({"message": DENIED})),
            )
        healthy = await router.select(model="claude-opus-5", request_kwargs={}, kind="healthy")
        assert [d["model_info"]["id"] for d in healthy] == ["sibling-same-account"]
    finally:
        router.reset()


def test_blocking_is_idempotent_and_alerts_once() -> None:
    router: Final = _router("denied", "healthy")
    error: Final = _exception(json.dumps({"message": DENIED}))
    try:
        with patch(ALERT) as alert, patch(PERSIST) as persist:
            assert block_denied_bedrock_deployment(router=router, attempted=_attempt("denied"), exception=error) is True
            assert (
                block_denied_bedrock_deployment(router=router, attempted=_attempt("denied"), exception=error) is False
            )
        assert alert.call_count == 1
        persist.assert_not_called()
    finally:
        router.reset()


def test_an_unrelated_error_does_not_block() -> None:
    router: Final = _router("denied", "healthy")
    try:
        with patch(ALERT) as alert, patch(PERSIST):
            assert (
                block_denied_bedrock_deployment(
                    router=router,
                    attempted=_attempt("denied"),
                    exception=_exception(json.dumps({"message": UNRELATED})),
                )
                is False
            )
        assert alert.call_count == 0
        deployments: Final = router.get_model_list(model_name="claude-opus-5") or []
        assert all(d["model_info"].get("blocked") is not True for d in deployments)
    finally:
        router.reset()


def test_an_unknown_deployment_id_is_a_noop() -> None:
    router: Final = _router("denied")
    try:
        with patch(ALERT) as alert, patch(PERSIST):
            assert (
                block_denied_bedrock_deployment(
                    router=router,
                    attempted=_attempt("not-in-this-router"),
                    exception=_exception(json.dumps({"message": DENIED})),
                )
                is False
            )
        assert alert.call_count == 0
    finally:
        router.reset()


def test_blocking_ignores_cooldown_settings() -> None:
    """Blocking is not a cooldown, so `disable_cooldowns` does not opt out of it."""
    router: Final = _router("denied", "healthy", disable_cooldowns=True)
    try:
        with patch(ALERT), patch(PERSIST):
            assert block_denied_bedrock_deployment(
                router=router,
                attempted=_attempt("denied"),
                exception=_exception(json.dumps({"message": DENIED})),
            )
    finally:
        router.reset()


def test_the_alert_carries_the_arn_but_never_request_credentials() -> None:
    router: Final = _router("denied")
    # str(exception) on a real failure can carry the signed request URL; only the message
    # Bedrock itself reported may reach the Feishu group.
    error: Final = _exception(
        json.dumps({"message": DENIED}),
        suffix=". Received Model Group=claude-opus-5 X-Amz-Credential=AKIAIOSFODNN7EXAMPLE/20260916/us-east-2",
    )
    try:
        with patch(ALERT) as alert, patch(PERSIST):
            block_denied_bedrock_deployment(
                router=router, attempted=_attempt("denied"), exception=error, model_group="claude-opus-5"
            )
        text: Final = alert.call_args.args[0]
        assert "arn:aws:bedrock:us-east-2:111111111111" in text
        assert DENIED in text
        assert "claude-opus-5" in text
        assert "AKIAIOSFODNN7EXAMPLE" not in text
        assert "X-Amz-Credential" not in text
    finally:
        router.reset()


@pytest.mark.asyncio
async def test_blocked_persistence_is_a_noop_outside_the_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    # The proxy module is only imported when the proxy runs; the SDK must not need it.
    monkeypatch.delitem(sys.modules, "litellm.proxy.proxy_server", raising=False)
    assert await persist_blocked_deployment("denied", "version") is False


_VERSION: Final = datetime(2026, 12, 10, 1, 2, 3, 456000, tzinfo=timezone.utc)
_REVISION: Final = deployment_revision("denied", _VERSION)


@pytest.fixture
def model_table(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    from litellm.proxy import proxy_server

    table: Final = SimpleNamespace(
        find_unique=AsyncMock(return_value=SimpleNamespace(blocked=False, updated_at=_VERSION)),
        update=AsyncMock(return_value=SimpleNamespace(model_id="denied", blocked=True)),
    )
    client: Final = SimpleNamespace(db=SimpleNamespace(litellm_proxymodeltable=table))
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "redis_usage_cache", None)
    monkeypatch.setattr(proxy_server, "premium_user", False)
    return table


@pytest.mark.asyncio
@pytest.mark.parametrize("reloaded", [False, True])
async def test_late_stream_failure_cannot_override_a_manual_unblock(
    model_table: SimpleNamespace, reloaded: bool
) -> None:
    from litellm.models.model import LiteLLM_ProxyModelTable
    from litellm.proxy.proxy_server import ProxyConfig
    from litellm.types.router import Deployment

    def deployment(stamp: datetime) -> Deployment:
        row: Final = LiteLLM_ProxyModelTable(
            model_id="denied",
            model_name="claude-opus-5",
            updated_at=stamp,
            litellm_params={"model": ARN.format(name="denied")},
            model_info=None,
        )
        info: Final = ProxyConfig().get_model_info_with_id(row, db_model=True)
        assert info.updated_at is None
        return Deployment.model_validate({**_attempt("denied"), "model_info": info})

    before: Final = deployment(_VERSION)
    router: Final = litellm.Router(model_list=[before.model_dump(exclude_none=True)])
    attempt: Final = StreamAttempt(
        core=router,
        op="acompletion",
        request={"model": "claude-opus-5"},
        kwargs={"model_info": {"id": "denied"}, "metadata": {"model_group": "claude-opus-5"}},
        group="claude-opus-5",
        order=None,
        depth=0,
        level=0,
        deployment_id="denied",
        attempted_retries=0,
        selected_deployment=before.model_dump(exclude_none=True),
    )
    written: Final = asyncio.Event()

    async def record_write(**kwargs: object) -> SimpleNamespace:
        written.set()
        return SimpleNamespace(model_id="denied", blocked=True)

    model_table.update.side_effect = record_write
    try:
        attempt.take_outcome()
        if reloaded:
            router.apply(ChangeSet(upsert=(deployment(_VERSION + timedelta(seconds=1)),)))
        with patch(ALERT) as alert:
            attempt.report_failure(_exception(json.dumps({"message": DENIED})))
            await attempt.failure_recorded()
            if not reloaded:
                await asyncio.wait_for(written.wait(), timeout=2)
        current: Final = router.registry().deployment("denied")
        assert current is not None and current.model_info.blocked is (not reloaded)
        assert alert.call_count == model_table.update.await_count == int(not reloaded)
    finally:
        router.reset()


@pytest.mark.asyncio
async def test_retry_reacquires_a_reconnected_db_client(
    model_table: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    def disconnect(**kwargs: object) -> None:
        monkeypatch.setattr(proxy_server, "prisma_client", replacement)
        raise ConnectionError

    replacement: Final = proxy_server.prisma_client
    stale: Final = SimpleNamespace(find_unique=AsyncMock(side_effect=disconnect))
    monkeypatch.setattr(
        proxy_server, "prisma_client", SimpleNamespace(db=SimpleNamespace(litellm_proxymodeltable=stale))
    )
    assert await persist_blocked_deployment("denied", _REVISION, retry_delays=(0,))
    stale.find_unique.assert_awaited_once()
    model_table.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_db_block_retries_without_another_request(model_table: SimpleNamespace) -> None:
    model_table.update.side_effect = [
        ConnectionError(),
        TimeoutError(),
        SimpleNamespace(model_id="denied", blocked=True),
    ]
    with patch(ALERT) as alert:
        assert await persist_blocked_deployment("denied", _REVISION, retry_delays=(0, 0))
    assert model_table.update.await_count == 3
    for call in model_table.update.await_args_list:
        assert call.kwargs == {
            "where": {"model_id": "denied", "blocked": False, "updated_at": _VERSION},
            "data": {"blocked": True},
        }
    alert.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("already_blocked", [True, False])
async def test_db_retry_cannot_block_an_updated_or_already_paused_row(
    model_table: SimpleNamespace, already_blocked: bool
) -> None:
    updated: Final = _VERSION if already_blocked else _VERSION + timedelta(milliseconds=1)
    model_table.find_unique.side_effect = [
        ConnectionError(),
        SimpleNamespace(blocked=already_blocked, updated_at=updated),
    ]
    assert not await persist_blocked_deployment("denied", _REVISION, retry_delays=(0,))
    model_table.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_db_race_does_not_retry_on_the_new_revision(model_table: SimpleNamespace) -> None:
    model_table.update.return_value = None
    assert not await persist_blocked_deployment("denied", _REVISION, retry_delays=(0,))
    model_table.update.assert_awaited_once()
    model_table.find_unique.assert_awaited_once_with(where={"model_id": "denied"})


@pytest.mark.asyncio
async def test_db_retry_exhaustion_reports_only_safe_details(
    model_table: SimpleNamespace, caplog: pytest.LogCaptureFixture
) -> None:
    model_table.find_unique.side_effect = ConnectionError("private-db-connection-string")
    with patch(ALERT) as alert:
        assert not await persist_blocked_deployment("denied", _REVISION, retry_delays=(0, 0))
    assert model_table.find_unique.await_count == 3
    alert.assert_called_once()
    text: Final = alert.call_args.args[0]
    assert "denied" in text and "ConnectionError" in text
    assert "private-db-connection-string" not in text + caplog.text


@pytest.mark.asyncio
async def test_db_shutdown_does_not_restart_cancelled_writes(model_table: SimpleNamespace) -> None:
    model_table.find_unique.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await persist_blocked_deployment("denied", _REVISION, retry_delays=(0,))
    model_table.find_unique.assert_awaited_once()
