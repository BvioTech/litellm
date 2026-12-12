"""
Bedrock account-level Anthropic denial: pause the deployment instead of cooling it down.

Bedrock reports the denial as a 400 ``ValidationException`` (and, in some account setups, a
403 ``AccessDeniedException``) whose body is ``{"message": "Access to Anthropic models is
not allowed for this account."}``. Clearing it needs an AWS-side change, so a TTL cooldown
just re-selects the deployment seconds later and fails again.

On a match the deployment is marked ``blocked``, the flag every routing entry point already
filters on (``Router._filter_blocked_deployments``), and an alert goes to
``FEISHU_WEBHOOK_URL``. The marker is also written to ``LiteLLM_ProxyModelTable.blocked``
under the proxy, which makes it survive a reconcile, a restart, and reach peer pods.

Scope is one deployment per match: a sibling on the same AWS account is paused when a
request of its own hits the denial.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import re
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final, cast  # noqa: TID251  # untyped router rows, literal_eval, raw_decode, getattr

import litellm
from litellm._logging import verbose_router_logger
from litellm.router_utils.cooldown_handlers import is_advisor_orchestration_failure
from litellm.router_utils.feishu_alerting import schedule_feishu_text_alert

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient
    from litellm.router_rust.core import RustCore

# Matched as a prefix, not anywhere in the message: Bedrock appends remediation hints to
# the same sentence ("... For additional access options, contact AWS Sales at ..."), so
# whole-string equality misses the denial, while a free search would also fire on a
# request whose own prompt is echoed back inside an ordinary validation error.
_ACCOUNT_ACCESS_DENIED: Final = re.compile(
    r"Access\s+to\s+Anthropic\s+models\s+is\s+not\s+allowed\s+for\s+this\s+account",
    re.IGNORECASE,
)

# The streaming Bedrock path raises `BedrockError(message=str(response.read()))`, so the
# body arrives as a bytes *repr* (`b'{"message": ...}'`) rather than JSON. The trailing
# quote is matched non-greedily so a suffix the router appends later
# (". Received Model Group=...") stays outside the literal handed to literal_eval.
_BYTES_REPR: Final = re.compile(r"""^b(?P<quote>['"]).*?(?<!\\)(?P=quote)""", re.DOTALL)

_MAX_ALERT_ERROR_CHARS: Final = 400
_PENDING_WRITES: Final[set[asyncio.Task[bool]]] = set()  # mutable-ok: keep writes alive until task completion


def deployment_revision(model_id: str, updated_at: datetime) -> str:
    """A stable comparison token without adding the DB audit timestamp to public model metadata."""
    stamp: Final = updated_at if updated_at.tzinfo is not None else updated_at.replace(tzinfo=timezone.utc)
    return hashlib.sha256(f"{model_id}:{stamp.astimezone(timezone.utc).isoformat()}".encode()).hexdigest()


def bedrock_revision_info(
    model_id: str | None, updated_at: object, params: Mapping[str, object] | None
) -> Mapping[str, str]:
    if not model_id or not isinstance(updated_at, datetime) or not params:
        return {}
    model: Final = params.get("model")
    explicit: Final = params.get("custom_llm_provider") in ("bedrock", "bedrock_converse")
    if explicit or (isinstance(model, str) and model.startswith(("bedrock/", "bedrock_converse/", "arn:aws:bedrock:"))):
        return {"_db_revision": deployment_revision(model_id, updated_at)}
    return {}


def _decoded_bytes_repr(body: str) -> str:
    """The bytes literal at the start of ``body``, decoded; ``body`` unchanged otherwise."""
    match: Final = _BYTES_REPR.match(body)
    if match is None:
        return body
    try:
        literal: Final[object] = cast(object, ast.literal_eval(body[: match.end()]))  # cast-ok: literal_eval is untyped
    except (ValueError, SyntaxError):
        return body
    return literal.decode("utf-8", "replace") if isinstance(literal, bytes) else body


def _attribute(source: object, name: str) -> object:
    """One attribute off an untyped object (a litellm exception, the proxy module)."""
    return cast(object, getattr(source, name, None))  # cast-ok: getattr on an untyped object


def _as_mapping(value: object) -> Mapping[str, object] | None:
    """``value`` as a string-keyed mapping, or None when it is not a mapping at all."""
    if not isinstance(value, Mapping):
        return None
    return cast(Mapping[str, object], value)  # cast-ok: isinstance narrowing keeps the value type unknown


def upstream_error_message(exception: BaseException) -> str | None:
    """The message Bedrock itself reported, or None when the body carries no top-level one.

    LiteLLM wraps provider bodies as ``BedrockException - <body>``. The body is JSON on the
    non-streaming path and a bytes repr of that JSON on the streaming one; a body that is
    neither is returned as-is so plain-text errors stay readable in alerts.
    """
    raw: Final = _attribute(exception, "message")
    if not isinstance(raw, str):
        return None
    body: Final = _decoded_bytes_repr(raw.partition(" - ")[2].lstrip())
    if not body:
        return None
    try:
        payload: Final[object] = cast(object, json.JSONDecoder().raw_decode(body)[0])  # cast-ok: raw_decode -> Any
    except json.JSONDecodeError:
        return body
    fields: Final = _as_mapping(payload)
    if fields is None:
        return None
    # AWS is inconsistent about the case of this key across services and SDK versions.
    return next(
        (value for key, value in fields.items() if key.lower() == "message" and isinstance(value, str)),
        None,
    )


def _denied_upstream_message(exception: BaseException | None) -> str | None:
    """The upstream message when ``exception`` is Bedrock's account-level Anthropic denial."""
    if not isinstance(exception, (litellm.BadRequestError, litellm.PermissionDeniedError)):
        return None
    if _attribute(exception, "llm_provider") != "bedrock" or is_advisor_orchestration_failure(exception):
        return None
    message: Final = upstream_error_message(exception)
    if message is None or _ACCOUNT_ACCESS_DENIED.match(message.strip()) is None:
        return None
    return message


def is_bedrock_account_access_denied(exception: BaseException | None) -> bool:
    """Whether ``exception`` is Bedrock's account-level Anthropic denial."""
    return _denied_upstream_message(exception) is not None


def _truncated(error: str | None) -> str:
    if error is None:
        return "unavailable"
    if len(error) <= _MAX_ALERT_ERROR_CHARS:
        return error
    return error[: _MAX_ALERT_ERROR_CHARS - 3] + "..."


def _alert_text(deployment_id: str, model: str | None, model_group: str | None, error: str | None) -> str:
    lines: Final = (
        "LiteLLM: Bedrock account denied Anthropic access - deployment blocked",
        f"Deployment: {deployment_id}",
        f"Model: {model or 'unknown'}",
        f"Model group: {model_group or 'unknown'}",
        f"Error: {_truncated(error)}",
    )
    return "\n".join(lines)


def block_denied_bedrock_deployment(
    router: RustCore,
    attempted: Mapping[str, object],
    exception: BaseException,
    model_group: str | None = None,
) -> bool:
    """Mark the denied deployment ``blocked`` and alert once. Returns whether it changed.

    Idempotent: the retries of one request, and the fallback path's own hook, all see the
    flag already set and neither re-alert nor re-write the DB.
    """
    message: Final = _denied_upstream_message(exception)
    if message is None:
        return False
    deployment: Final = router._registry_state.block_if_unchanged(attempted)  # pyright: ignore[reportPrivateUsage]  # atomic registry change
    if deployment is None or not deployment.model_info.id:
        return False
    deployment_id: Final = deployment.model_info.id

    verbose_router_logger.warning(
        "Bedrock account access denied - blocked deployment %s (model group %s)",
        deployment_id,
        model_group,
    )
    # Only the message Bedrock reported, never str(exception): the latter carries the
    # request context, which can include signed-URL credentials.
    schedule_feishu_text_alert(
        _alert_text(
            deployment_id=deployment_id,
            model=deployment.litellm_params.model,
            model_group=model_group,
            error=message,
        )
    )
    if deployment.model_info.db_model:
        revision: Final = deployment.model_info.get("_db_revision")
        if isinstance(revision, str):
            _schedule_blocked_persistence(deployment_id, revision)
        else:
            _report_persistence_failure(deployment_id, "missing deployment revision")
    return True


def _report_persistence_failure(deployment_id: str, reason: str) -> None:
    text: Final = (
        f"LiteLLM: could not confirm the DB block for Bedrock deployment {deployment_id} ({reason}). "
        "Check the current deployment and peer pods. A reload may resume traffic."
    )
    verbose_router_logger.error("%s", text)
    schedule_feishu_text_alert(text)


async def _write_block(proxy_module: object, deployment_id: str, revision: str) -> bool:
    from litellm.proxy.db.routing_prisma_wrapper import WriterPinnedClient
    from litellm.repositories.model_repository import ModelRepository

    prisma_client: Final = _attribute(proxy_module, "prisma_client")
    if prisma_client is None:
        raise ConnectionError("Proxy database client is unavailable")
    prisma: Final = cast("PrismaClient", prisma_client)  # cast-ok: proxy module is optional in the SDK
    table: Final = ModelRepository(WriterPinnedClient(prisma.db)).table
    row: Final = await table.find_unique(where={"model_id": deployment_id})
    if row is None or row.blocked or deployment_revision(deployment_id, row.updated_at) != revision:
        return False
    # The config-sync wrapper publishes this write. Protect the gap between the read and
    # write, including a simultaneous manual unblock or a credential rotation on a peer.
    updated: Final = await table.update(
        where={"model_id": deployment_id, "updated_at": row.updated_at, "blocked": False},
        data={"blocked": True},
    )
    return updated is not None


async def persist_blocked_deployment(
    deployment_id: str, revision: str, *, retry_delays: tuple[float, ...] = (0.5, 2.0, 8.0, 30.0)
) -> bool:
    """Retry transient DB failures without ever targeting a replacement deployment."""
    # sys.modules rather than an import: the SDK must not pull the proxy's fastapi
    # dependency chain in, as litellm/passthrough/timeout_utils.py does for the same reason.
    proxy_module: Final = sys.modules.get("litellm.proxy.proxy_server")
    if proxy_module is None:
        return False
    for attempt, delay in enumerate((0.0, *retry_delays)):
        if delay:
            await asyncio.sleep(delay)
        if _attribute(proxy_module, "store_model_in_db") is not True:
            return False
        try:
            return await _write_block(proxy_module, deployment_id, revision)
        except Exception as exc:  # noqa: BLE001  # background write, never log the connection string
            if attempt == len(retry_delays):
                _report_persistence_failure(deployment_id, type(exc).__name__)
                return False
            verbose_router_logger.warning(
                "Retrying DB block for deployment %s after %s (attempt %s)",
                deployment_id,
                type(exc).__name__,
                attempt + 1,
            )
    return False


def _schedule_blocked_persistence(deployment_id: str, revision: str) -> None:
    try:
        loop: Final = asyncio.get_running_loop()
    except RuntimeError:
        # The sync router path has no loop. The proxy is fully async, so this only skips
        # the DB write for SDK callers, which have no proxy DB to write to anyway.
        return
    task: Final = loop.create_task(persist_blocked_deployment(deployment_id, revision))
    _PENDING_WRITES.add(task)
    task.add_done_callback(_PENDING_WRITES.discard)
