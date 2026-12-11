"""Handler for Alibaba DashScope Qwen-Omni Realtime WebSocket API."""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Final

from litellm.secret_managers.main import get_secret_str
from litellm.types.realtime import RealtimeQueryParams

from ...openai.realtime.handler import OpenAIRealtime
from .transformation import DashScopeRealtimeNormalizer

DEFAULT_DASHSCOPE_REALTIME_API_BASE: Final[str] = "https://dashscope.aliyuncs.com"
DASHSCOPE_REALTIME_PATH: Final[str] = "/api-ws/v1/realtime"

_LEGACY_DASHSCOPE_HOSTS: Final[frozenset[str]] = frozenset(
    {
        "dashscope.aliyuncs.com",
        "dashscope-intl.aliyuncs.com",
        "dashscope-us.aliyuncs.com",
    }
)

_BLOCKED_EXTRA_HEADER_NAMES: Final[frozenset[str]] = frozenset(
    {
        "authorization",
        "connection",
        "host",
        "openai-beta",
        "upgrade",
    }
)

_WORKSPACE_ENDPOINT_MODEL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|/)qwen3\.(?:5|8)\b",
    re.IGNORECASE,
)


def _sanitized_extra_header_items(
    extra_headers: Mapping[str, Any] | None,
) -> tuple[tuple[str, str], ...]:
    if not isinstance(extra_headers, Mapping):
        return ()
    return tuple(
        (key, str(raw_val))
        for raw_key, raw_val in extra_headers.items()
        if isinstance(raw_key, str)
        and raw_val is not None
        and (key := raw_key.strip())
        and (lowered := key.lower()) not in _BLOCKED_EXTRA_HEADER_NAMES
        and not lowered.startswith("sec-websocket-")
    )


def build_dashscope_realtime_headers(
    api_key: str | None,
    extra_headers: Mapping[str, Any] | None = None,
) -> Mapping[str, str]:
    """Build sanitized WebSocket handshake headers for DashScope Realtime.

    Forwards deployment-level headers such as ``X-DashScope-WorkSpace`` while
    blocking hop-by-hop/WebSocket-handshake headers and preventing callers from
    overriding the resolved provider ``Authorization`` header.
    """
    items: Final = _sanitized_extra_header_items(extra_headers)
    auth_item: Final[tuple[tuple[str, str], ...]] = (
        (("Authorization", f"Bearer {api_key}"),) if api_key else ()
    )
    return MappingProxyType(dict((*items, *auth_item)))


def requires_workspace_endpoint(model: str) -> bool:
    """Return True for DashScope Realtime models that require a workspace-specific endpoint.

    Per Alibaba Cloud Model Studio docs, ``qwen3.8-omni-flash-realtime`` (and the
    ``qwen3.5-omni-*-realtime`` family) must connect via a workspace-specific host
    such as ``wss://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime``.
    """
    return bool(_WORKSPACE_ENDPOINT_MODEL_RE.search(model or ""))


def _is_legacy_dashscope_host(api_base: str) -> bool:
    from urllib.parse import urlparse

    parsed: Final = urlparse(api_base)
    host: Final = (parsed.hostname or "").lower()
    return host in _LEGACY_DASHSCOPE_HOSTS


def resolve_dashscope_realtime_config(
    *,
    model: str,
    api_base: str | None = None,
    api_key: str | None = None,
    dynamic_api_base: str | None = None,
    dynamic_api_key: str | None = None,
    litellm_api_base: str | None = None,
    litellm_api_key: str | None = None,
) -> tuple[str, str | None]:
    """Resolve ``(api_base, api_key)`` consistently for live DashScope Realtime calls and health probes.

    Explicit realtime endpoint config (`api_base` / `litellm_api_base` /
    `DASHSCOPE_REALTIME_API_BASE`) takes priority over the generic chat
    `DASHSCOPE_API_BASE` (which defaults to `dashscope.aliyuncs.com/compatible-mode/v1`
    via `get_llm_provider`).
    """
    explicit_realtime_base: Final = (
        litellm_api_base
        or api_base
        or get_secret_str("DASHSCOPE_REALTIME_API_BASE")
        or get_secret_str("DASHSCOPE_API_BASE")
    )
    resolved_base: Final = explicit_realtime_base or dynamic_api_base or DEFAULT_DASHSCOPE_REALTIME_API_BASE
    if requires_workspace_endpoint(model) and _is_legacy_dashscope_host(resolved_base):
        raise ValueError(
            f"DashScope realtime model '{model}' requires a workspace-specific WebSocket endpoint "
            "(e.g. wss://<workspace-id>.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime). "
            "Configure `api_base` on the model deployment or set `DASHSCOPE_REALTIME_API_BASE`."
        )

    resolved_key: Final = litellm_api_key or api_key or dynamic_api_key or get_secret_str("DASHSCOPE_API_KEY")
    return resolved_base, resolved_key


class DashScopeRealtime(OpenAIRealtime):
    """Handler for DashScope Qwen-Omni Realtime (e.g. ``qwen3.8-omni-flash-realtime``).

    Inherits WebSocket connection management and bidirectional streaming from
    ``OpenAIRealtime`` while adapting DashScope-specific URL construction,
    headers, beta-style flat session schema, and event normalization.
    """

    def _get_default_api_base(self) -> str:
        return (
            get_secret_str("DASHSCOPE_REALTIME_API_BASE")
            or get_secret_str("DASHSCOPE_API_BASE")
            or DEFAULT_DASHSCOPE_REALTIME_API_BASE
        )

    def _backend_uses_beta_protocol(self) -> bool:
        """DashScope expects flat beta-style ``session.update`` payloads."""
        return True

    def _make_event_normalizer(
        self,
        *,
        model: str = "",
        openai_beta_realtime: bool = False,
    ) -> DashScopeRealtimeNormalizer:
        return DashScopeRealtimeNormalizer(
            model=model,
            client_wants_beta=openai_beta_realtime,
        )

    def _get_additional_headers(
        self,
        api_key: str,
        *,
        openai_beta_realtime: bool = False,
    ) -> Mapping[str, Any]:
        """DashScope authenticates via Bearer token only (no OpenAI-Beta header)."""
        return build_dashscope_realtime_headers(api_key=api_key)

    def _merge_extra_headers(
        self,
        headers: Mapping[str, Any],
        extra_headers: Mapping[str, Any] | None,
    ) -> Mapping[str, Any]:
        """Forward sanitized deployment extra_headers (e.g. X-DashScope-WorkSpace)."""
        if not extra_headers:
            return headers
        auth_header: Final = headers.get("Authorization")
        items: Final = _sanitized_extra_header_items(extra_headers)
        auth_item: Final[tuple[tuple[str, str], ...]] = (
            (("Authorization", auth_header),) if isinstance(auth_header, str) and auth_header else ()
        )
        return MappingProxyType(dict((*items, *auth_item)))

    def _construct_url(
        self,
        api_base: str,
        query_params: RealtimeQueryParams | Mapping[str, Any],
        realtime_mode: str = "realtime",
    ) -> str:
        """Construct ``wss://<host>/api-ws/v1/realtime?model=...`` from ``api_base``.

        Accepts a workspace host (``https://{workspace}.cn-beijing.maas.aliyuncs.com``),
        a legacy DashScope host (``https://dashscope.aliyuncs.com`` or its
        ``/compatible-mode/v1`` base), or a full realtime URL
        (``wss://.../api-ws/v1/realtime``).
        """
        from httpx import URL

        parsed_url: Final = URL(api_base)
        scheme: Final = parsed_url.scheme.lower()
        ws_scheme: Final = "wss" if scheme == "https" else "ws" if scheme == "http" else parsed_url.scheme
        current_path: Final = (parsed_url.path or "").rstrip("/")
        target_path: Final = current_path if current_path.endswith("/realtime") else DASHSCOPE_REALTIME_PATH
        with_path: Final = parsed_url.copy_with(scheme=ws_scheme, path=target_path)
        final_url: Final = with_path.copy_with(params=query_params) if query_params else with_path
        return str(final_url)
