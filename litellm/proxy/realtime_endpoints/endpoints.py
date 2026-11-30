#### Realtime WebRTC Endpoints #####

import asyncio
from collections import OrderedDict
import datetime
import hashlib
import hmac
import json
import math
import time
import uuid
from typing import Any, Final

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi import status as http_status
from pydantic import ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import can_key_call_resolved_model
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    decrypt_value_helper,
    encrypt_value_helper,
)
from litellm.proxy.common_utils.http_parsing_utils import (
    _read_request_body,
    _safe_set_request_parsed_body,
)
from litellm.types.realtime import (
    RealtimeCallUsageRequest,
    RealtimeCallUsageResponse,
    RealtimeClientSecretRequest,
    RealtimeClientSecretResponse,
    RealtimeTranscriptionSessionRequest,
    RealtimeTranscriptionSessionResponse,
)
from litellm.types.utils import CallTypes

router: Final = APIRouter()

_REALTIME_TOKEN_VERSION: Final = "realtime_v1"
_REALTIME_CALL_TOKEN_VERSION: Final = "realtime_call_v1"
_REALTIME_CALL_TOKEN_TTL_SECONDS: Final = 7200
_REALTIME_USAGE_DEDUPE_INFLIGHT_TTL_SECONDS: Final = 60
_REALTIME_USAGE_DEDUPE_TTL_SECONDS: Final = 86400
_REALTIME_USAGE_SETTLEMENT_TIMEOUT_SECONDS: Final = 30.0
_MAX_REALTIME_CALLS_BODY_BYTES: Final = 256 * 1024
_MAX_REALTIME_USAGE_BODY_BYTES: Final = 128 * 1024
_DEFAULT_REALTIME_MODEL: Final = "gpt-4o-realtime-preview"
_DEFAULT_TRANSCRIPTION_MODEL: Final = "gpt-realtime-whisper"
_ALLOWED_SESSION_TYPES: Final = ("realtime", "transcription")
_MAX_USAGE_DEDUPE_ENTRIES: Final = 4096
_INFLIGHT_TURN_IDS: Final[set[str]] = set()
_RECORDED_TURN_IDS: Final[OrderedDict[str, str]] = OrderedDict()


def _coerce_realtime_session_type(session_type: str | None) -> str:
    if session_type in _ALLOWED_SESSION_TYPES:
        return session_type
    return "realtime"


def _append_model_candidate(candidates: list[str], model: Any) -> None:
    if isinstance(model, str) and model and model not in candidates:
        candidates.append(model)


def _transcription_model_candidates_from_session(session: dict) -> list[str]:
    candidates: Final[list[str]] = []

    audio: Final = session.get("audio")
    if isinstance(audio, dict):
        audio_input: Final = audio.get("input")
        if isinstance(audio_input, dict):
            nested_transcription: Final = audio_input.get("transcription")
            if isinstance(nested_transcription, dict):
                _append_model_candidate(
                    candidates,
                    nested_transcription.get("model"),
                )

    flat_transcription: Final = session.get("input_audio_transcription")
    if isinstance(flat_transcription, dict):
        _append_model_candidate(candidates, flat_transcription.get("model"))

    return candidates


def _set_transcription_model_on_session(
    session: dict,
    model: str,
    create_if_missing: bool = False,
) -> None:
    updated_existing_config = False

    flat_transcription: Final = session.get("input_audio_transcription")
    if isinstance(flat_transcription, dict):
        session["input_audio_transcription"] = {
            **flat_transcription,
            "model": model,
        }
        updated_existing_config = True

    audio = session.get("audio")
    if isinstance(audio, dict):
        audio_input = audio.get("input")
        if isinstance(audio_input, dict):
            nested_transcription: Final = audio_input.get("transcription")
            if isinstance(nested_transcription, dict):
                session["audio"] = {
                    **audio,
                    "input": {
                        **audio_input,
                        "transcription": {
                            **nested_transcription,
                            "model": model,
                        },
                    },
                }
                updated_existing_config = True

    if updated_existing_config or not create_if_missing:
        return

    audio = audio if isinstance(audio, dict) else {}
    audio_input = audio.get("input")
    audio_input = audio_input if isinstance(audio_input, dict) else {}
    session["audio"] = {
        **audio,
        "input": {
            **audio_input,
            "transcription": {"model": model},
        },
    }


async def _prepare_client_secret_session(
    req: RealtimeClientSecretRequest,
    user_api_key_dict: UserAPIKeyAuth,
    llm_model_list: list | None,
    llm_router: Any,
) -> tuple[str, dict | None, str]:
    session_type: Final = _coerce_realtime_session_type(req.session.type if req.session else None)
    session_data: Final[dict | None] = req.session.model_dump(exclude_none=True) if req.session else None
    if session_data is not None:
        session_data["type"] = session_type

    session_model: Final = req.session.model if req.session else None
    model: str = session_model or req.model or _DEFAULT_REALTIME_MODEL
    if session_type != "transcription":
        await can_key_call_resolved_model(
            model=model,
            valid_token=user_api_key_dict,
            llm_model_list=llm_model_list,
            llm_router=llm_router,
        )
        return model, session_data, session_type

    transcription_model_candidates: Final = _transcription_model_candidates_from_session(session_data or {})
    if not transcription_model_candidates:
        _append_model_candidate(transcription_model_candidates, session_model)
        _append_model_candidate(transcription_model_candidates, req.model)
    if not transcription_model_candidates:
        transcription_model_candidates.append(_DEFAULT_TRANSCRIPTION_MODEL)

    model = transcription_model_candidates[0]
    for transcription_model in transcription_model_candidates:
        await can_key_call_resolved_model(
            model=transcription_model,
            valid_token=user_api_key_dict,
            llm_model_list=llm_model_list,
            llm_router=llm_router,
        )
    if session_data is not None:
        _set_transcription_model_on_session(
            session=session_data,
            model=model,
            create_if_missing=True,
        )
        session_data.pop("model", None)
    return model, session_data, session_type


def _extract_selected_deployment_id(data: dict[str, Any]) -> str | None:
    """Extract the Router-selected deployment id populated in request metadata."""
    for meta_key in ("litellm_metadata", "metadata"):
        meta: Final = data.get(meta_key)
        if isinstance(meta, dict):
            model_info: Final = meta.get("model_info")
            if isinstance(model_info, dict):
                dep_id: Final = model_info.get("id")
                if isinstance(dep_id, str) and dep_id:
                    return dep_id
    return None


def _encode_realtime_token_payload(
    ephemeral_key: str,
    model_id: str,
    user_id: str | None,
    team_id: str | None,
    expires_at: int | None,
    session_type: str = "realtime",
    deployment_id: str | None = None,
    api_key_hash: str | None = None,
    transcription_model: str | None = None,
) -> str:
    """
    Encode metadata with the upstream ephemeral key so /realtime/calls can
    route deterministically to the same deployment without requiring query params
    and preserve any server-bound transcription model into X-LiteLLM-Call-Token.
    """
    payload: Final[dict[str, Any]] = {
        "v": _REALTIME_TOKEN_VERSION,
        "ephemeral_key": ephemeral_key,
        "model_id": model_id,
        "user_id": user_id or "",
        "team_id": team_id or "",
        "expires_at": expires_at,
        "session_type": session_type,
    }
    if deployment_id:
        payload["deployment_id"] = deployment_id
    if api_key_hash:
        payload["api_key_hash"] = api_key_hash
    if isinstance(transcription_model, str) and transcription_model.strip():
        payload["transcription_model"] = transcription_model.strip()
    return json.dumps(payload, separators=(",", ":"))


def _resolve_upstream_transcription_model(
    model: str,
    llm_router: Any,
    *,
    deployment_id: str | None = None,
    team_model_aliases: dict[str, str] | None = None,
) -> str:
    """Resolve an ASR model group/alias to its upstream provider model name."""
    transcription_upstream_model = model
    if llm_router is not None:
        t_aliases = _resolve_model_alias_candidates(
            model=model,
            llm_router=llm_router,
            team_model_aliases=team_model_aliases,
        )
        t_dep = None
        if deployment_id:
            t_dep = llm_router.get_deployment(model_id=deployment_id)
        if t_dep is None:
            for t_name in t_aliases:
                t_dep = llm_router.get_deployment_by_model_group_name(model_group_name=t_name)
                if t_dep is not None:
                    break
        if t_dep is not None and t_dep.litellm_params and getattr(t_dep.litellm_params, "model", None):
            resolved_t_model, _, _, _ = get_llm_provider(model=t_dep.litellm_params.model)
            if resolved_t_model:
                transcription_upstream_model = resolved_t_model
        elif t_aliases:
            transcription_upstream_model = t_aliases[-1]
    return transcription_upstream_model


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    """
    Read the request body while enforcing a strict upper size limit so
    unauthenticated or oversized payloads cannot exhaust proxy memory.
    """
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared = int(content_length)
        except ValueError:
            raise HTTPException(
                status_code=http_status.HTTP_400_BAD_REQUEST,
                detail="Invalid Content-Length header",
            )
        if declared > max_bytes:
            raise HTTPException(
                status_code=http_status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Request body exceeds maximum allowed size ({max_bytes} bytes)",
            )

    buf = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(
                status_code=http_status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Request body exceeds maximum allowed size ({max_bytes} bytes)",
            )
    raw = bytes(buf)
    # Cache on the Starlette Request so downstream request.form()/body() reuses it.
    setattr(request, "_body", raw)
    return raw


def _extract_call_id_from_location(location: str | None) -> str | None:
    if not isinstance(location, str) or not location.strip():
        return None
    cleaned = location.strip().split("?", 1)[0].rstrip("/")
    segment = cleaned.rsplit("/", 1)[-1]
    return segment or None


def _encode_realtime_call_token(
    *,
    call_id: str,
    model_id: str,
    deployment_id: str | None,
    api_key_hash: str | None,
    user_id: str | None,
    team_id: str | None,
    team_model_aliases: dict[str, str] | None = None,
    session_type: str = "realtime",
    transcription_model: str | None = None,
    ttl_seconds: int = _REALTIME_CALL_TOKEN_TTL_SECONDS,
) -> str:
    now = int(time.time())
    payload: Final[dict[str, Any]] = {
        "v": _REALTIME_CALL_TOKEN_VERSION,
        "call_id": call_id,
        "model_id": model_id,
        "session_type": _coerce_realtime_session_type(session_type),
        "user_id": user_id or "",
        "team_id": team_id or "",
        "issued_at": now,
        "expires_at": now + ttl_seconds,
    }
    if deployment_id:
        payload["deployment_id"] = deployment_id
    if api_key_hash:
        payload["api_key_hash"] = api_key_hash
    if isinstance(team_model_aliases, dict) and team_model_aliases:
        payload["team_model_aliases"] = team_model_aliases
    if isinstance(transcription_model, str) and transcription_model.strip():
        payload["transcription_model"] = transcription_model.strip()
    return encrypt_value_helper(json.dumps(payload, separators=(",", ":")))


def _decode_realtime_call_token(raw_token: str | None) -> dict[str, Any] | None:
    if not isinstance(raw_token, str) or not raw_token.strip():
        return None
    decrypted = decrypt_value_helper(
        value=raw_token.strip(),
        key="realtime_call_token",
        exception_type="debug",
    )
    if not decrypted:
        return None
    try:
        decoded = json.loads(decrypted)
    except Exception:
        return None
    if not isinstance(decoded, dict):
        return None
    if decoded.get("v") != _REALTIME_CALL_TOKEN_VERSION:
        return None
    if not isinstance(decoded.get("call_id"), str) or not decoded["call_id"]:
        return None
    if not isinstance(decoded.get("model_id"), str) or not decoded["model_id"]:
        return None
    expires_at = decoded.get("expires_at")
    if not isinstance(expires_at, int) or time.time() > expires_at:
        return None
    return decoded


async def _parse_realtime_calls_request(
    request: Request,
) -> tuple[bytes, dict[str, Any] | None]:
    """
    Parse POST /v1/realtime/calls body (bounded to `_MAX_REALTIME_CALLS_BODY_BYTES`).

    Supports both:
    - Raw SDP body (Content-Type: application/sdp or text/plain)
    - OpenAI GA multipart/form-data containing `sdp` and optional `session` JSON
    """
    raw_body = await _read_bounded_body(request, _MAX_REALTIME_CALLS_BODY_BYTES)
    content_type: Final = (request.headers.get("content-type") or "").lower()
    if "multipart/form-data" not in content_type:
        return raw_body, None

    form: Final = await request.form()
    sdp_field: Final = form.get("sdp")
    if sdp_field is None:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail="Missing 'sdp' field in multipart/form-data request",
        )
    if isinstance(sdp_field, str):
        sdp_bytes = sdp_field.encode("utf-8")
    elif hasattr(sdp_field, "read"):
        raw = await sdp_field.read()
        sdp_bytes = raw if isinstance(raw, bytes) else str(raw).encode("utf-8")
    else:
        sdp_bytes = str(sdp_field).encode("utf-8")

    client_session: dict[str, Any] | None = None
    session_field: Final = form.get("session")
    if session_field is not None:
        if isinstance(session_field, str):
            raw_session = session_field
        elif hasattr(session_field, "read"):
            raw_bytes = await session_field.read()
            raw_session = raw_bytes.decode("utf-8") if isinstance(raw_bytes, bytes) else str(raw_bytes)
        else:
            raw_session = str(session_field)
        if raw_session.strip():
            try:
                parsed = json.loads(raw_session)
            except json.JSONDecodeError as e:
                raise HTTPException(
                    status_code=http_status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid JSON in 'session' form field: {e}",
                ) from e
            if not isinstance(parsed, dict):
                raise HTTPException(
                    status_code=http_status.HTTP_400_BAD_REQUEST,
                    detail="'session' form field must be a JSON object",
                )
            client_session = parsed

    return sdp_bytes, client_session


def _build_realtime_calls_response_headers(
    upstream_resp: httpx.Response,
    deployment_id: str | None = None,
    call_token: str | None = None,
) -> dict[str, str]:
    headers: Final[dict[str, str]] = {}
    location: Final = upstream_resp.headers.get("location")
    if location:
        headers["Location"] = location
    if deployment_id:
        headers["X-LiteLLM-Deployment-Id"] = deployment_id
    if call_token:
        headers["X-LiteLLM-Call-Token"] = call_token
    return headers


def _decode_realtime_token_payload(
    decrypted_value: str,
) -> dict[str, Any] | None:
    """
    Decode realtime token payload; returns None for legacy/raw ephemeral tokens.
    """
    try:
        decoded: Final = json.loads(decrypted_value)
    except Exception:
        return None

    if not isinstance(decoded, dict):
        return None
    if decoded.get("v") != _REALTIME_TOKEN_VERSION:
        return None
    if not isinstance(decoded.get("ephemeral_key"), str) or not decoded["ephemeral_key"].strip():
        return None
    if not isinstance(decoded.get("model_id"), str) or not decoded["model_id"].strip():
        return None
    return decoded


@router.post(
    "/v1/realtime/client_secrets",
    dependencies=[Depends(user_api_key_auth)],
    tags=["realtime"],
)
@router.post(
    "/realtime/client_secrets",
    dependencies=[Depends(user_api_key_auth)],
    tags=["realtime"],
)
@router.post(
    "/openai/v1/realtime/client_secrets",
    dependencies=[Depends(user_api_key_auth)],
    tags=["realtime"],
)
async def create_realtime_client_secret(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> RealtimeClientSecretResponse:
    from litellm.proxy.proxy_server import (
        add_litellm_data_to_request,
        general_settings,
        llm_model_list,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        route_request,
        user_model,
        version,
    )

    data: dict = {}
    try:
        body: Final = await _read_request_body(request=request)
        req: Final = RealtimeClientSecretRequest(**body)

        model, session_data, session_type = await _prepare_client_secret_session(
            req=req,
            user_api_key_dict=user_api_key_dict,
            llm_model_list=llm_model_list,
            llm_router=llm_router,
        )

        data = {"model": model}

        # If session is provided, use it; otherwise create one from model
        if session_data is not None:
            data["session"] = session_data
        elif req.model:
            # User provided model at root level, convert to session format
            data["session"] = {"type": "realtime", "model": model}

        if req.expires_after:
            data["expires_after"] = req.expires_after.model_dump(exclude_none=True)

        data = await add_litellm_data_to_request(
            data=data,
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_config=proxy_config,
        )

        data = await proxy_logging_obj.pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            data=data,
            call_type="acreate_realtime_client_secret",
        )

        verbose_proxy_logger.debug("WebRTC: /v1/realtime/client_secrets (model=%s)", model)

        data.setdefault("litellm_metadata", {})
        llm_call: Final = await route_request(
            data=data,
            route_type="acreate_realtime_client_secret",
            llm_router=llm_router,
            user_model=user_model,
        )
        upstream_resp: Final[httpx.Response] = await llm_call

    except Exception as e:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=data,
        )
        verbose_proxy_logger.error(
            "litellm.proxy.realtime_endpoints.webrtc.create_realtime_client_secret(): Exception - %s",
            str(e),
        )
        if isinstance(e, ProxyException):
            raise e
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "message", str(e)),
                type=getattr(e, "type", "None"),
                param=getattr(e, "param", "None"),
                code=getattr(e, "status_code", http_status.HTTP_400_BAD_REQUEST),
            )
        raise ProxyException(
            message=getattr(e, "message", str(e)),
            type=getattr(e, "type", "None"),
            param=getattr(e, "param", "None"),
            code=getattr(e, "status_code", 500),
        )

    if upstream_resp.status_code != 200:
        verbose_proxy_logger.error(
            "WebRTC client_secrets upstream error %s: %s",
            upstream_resp.status_code,
            upstream_resp.text,
        )
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type="application/json",
        )

    upstream_json: Final[dict] = upstream_resp.json()

    # Encrypt upstream ephemeral key with routing metadata so /realtime/calls
    # can recover model without requiring query params.
    raw_value: Final = upstream_json.get("value")
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise ProxyException(
            message="Upstream client_secrets response omitted a valid ephemeral key value",
            type="upstream_error",
            param="value",
            code=http_status.HTTP_502_BAD_GATEWAY,
        )
    expires_at: Final = upstream_json.get("expires_at")
    selected_deployment_id: Final = _extract_selected_deployment_id(data)
    bound_asr_model: str | None = None
    final_cs_session = data.get("session") if isinstance(data, dict) else None
    upstream_cs_session = upstream_json.get("session")
    cs_asr_candidates = (
        _transcription_model_candidates_from_session(final_cs_session)
        if isinstance(final_cs_session, dict)
        else []
    )
    if not cs_asr_candidates and isinstance(upstream_cs_session, dict):
        cs_asr_candidates = _transcription_model_candidates_from_session(upstream_cs_session)
    if session_type == "transcription":
        bound_asr_model = _resolve_upstream_transcription_model(
            model=cs_asr_candidates[0] if cs_asr_candidates else model,
            llm_router=llm_router,
            deployment_id=selected_deployment_id,
            team_model_aliases=getattr(user_api_key_dict, "team_model_aliases", None),
        )
    elif cs_asr_candidates:
        bound_asr_model = _resolve_upstream_transcription_model(
            model=cs_asr_candidates[0],
            llm_router=llm_router,
            team_model_aliases=getattr(user_api_key_dict, "team_model_aliases", None),
        )
    token_payload: Final = _encode_realtime_token_payload(
        ephemeral_key=raw_value,
        model_id=model,
        user_id=getattr(user_api_key_dict, "user_id", None),
        team_id=getattr(user_api_key_dict, "team_id", None),
        expires_at=expires_at if isinstance(expires_at, int) else None,
        session_type=session_type,
        deployment_id=selected_deployment_id,
        api_key_hash=getattr(user_api_key_dict, "api_key", None) or getattr(user_api_key_dict, "token", None),
        transcription_model=bound_asr_model,
    )
    encrypted_token: Final[str] = encrypt_value_helper(token_payload)
    upstream_json["value"] = encrypted_token

    session_obj: Final[dict | None] = upstream_json.get("session")
    if isinstance(session_obj, dict):
        cs: Final = session_obj.get("client_secret")
        if isinstance(cs, dict) and "value" in cs:
            cs["value"] = encrypted_token
        upstream_json["session"] = session_obj

    return RealtimeClientSecretResponse(**upstream_json)


@router.post(
    "/v1/realtime/calls",
    tags=["realtime"],
)
@router.post(
    "/realtime/calls",
    tags=["realtime"],
)
@router.post(
    "/openai/v1/realtime/calls",
    tags=["realtime"],
)
async def proxy_realtime_calls(
    request: Request,
    fastapi_response: Response,
) -> Response:
    from litellm.proxy.proxy_server import (
        add_litellm_data_to_request,
        general_settings,
        llm_model_list,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        route_request,
        user_model,
        version,
    )

    # Auth: supports both
    #   1. Encrypted ephemeral key issued by /realtime/client_secrets (browser/client flow)
    #   2. Standard LiteLLM Virtual Key (OpenAI GA Unified Interface server/device flow)
    auth_header: Final[str | None] = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        return Response(
            content=json.dumps({"error": "Missing or invalid Authorization header"}),
            status_code=http_status.HTTP_401_UNAUTHORIZED,
            media_type="application/json",
        )

    raw_token: Final = auth_header.removeprefix("Bearer ").strip()
    if not raw_token:
        return Response(
            content=json.dumps({"error": "Missing or invalid Authorization header"}),
            status_code=http_status.HTTP_401_UNAUTHORIZED,
            media_type="application/json",
        )

    decrypted_token_value: Final = decrypt_value_helper(
        value=raw_token,
        key="realtime_calls_auth",
        exception_type="debug",
    )

    openai_ephemeral_key: str | None = None
    pinned_deployment_id: str | None = None
    token_transcription_model: str | None = None
    auth_obj: UserAPIKeyAuth

    if decrypted_token_value:
        decoded_payload: Final = _decode_realtime_token_payload(decrypted_token_value)
        if decoded_payload is not None:
            expires_at: Final = decoded_payload.get("expires_at")
            if expires_at is not None and isinstance(expires_at, int):
                if time.time() > expires_at:
                    return Response(
                        content=json.dumps({"error": "Token has expired"}),
                        status_code=http_status.HTTP_401_UNAUTHORIZED,
                        media_type="application/json",
                    )

            openai_ephemeral_key = decoded_payload["ephemeral_key"]
            model = decoded_payload.get("model_id") or request.query_params.get("model") or _DEFAULT_REALTIME_MODEL
            user_id = decoded_payload.get("user_id") or None
            team_id = decoded_payload.get("team_id") or None
            session_type = _coerce_realtime_session_type(decoded_payload.get("session_type"))
            raw_dep_id = decoded_payload.get("deployment_id")
            pinned_deployment_id = raw_dep_id if isinstance(raw_dep_id, str) and raw_dep_id else None
            raw_api_key_hash = decoded_payload.get("api_key_hash")
            api_key_hash = raw_api_key_hash if isinstance(raw_api_key_hash, str) and raw_api_key_hash else None
            raw_token_asr = decoded_payload.get("transcription_model")
            token_transcription_model = (
                raw_token_asr.strip() if isinstance(raw_token_asr, str) and raw_token_asr.strip() else None
            )
        else:
            # Reject v1 payloads that failed validation (e.g. empty ephemeral_key)
            # instead of treating them as legacy raw keys or falling back to provider credentials.
            try:
                raw_json = json.loads(decrypted_token_value)
            except Exception:
                raw_json = None
            if isinstance(raw_json, dict) and raw_json.get("v") == _REALTIME_TOKEN_VERSION:
                return Response(
                    content=json.dumps({"error": "Invalid or expired token"}),
                    status_code=http_status.HTTP_401_UNAUTHORIZED,
                    media_type="application/json",
                )
            if not decrypted_token_value.strip():
                return Response(
                    content=json.dumps({"error": "Invalid or expired token"}),
                    status_code=http_status.HTTP_401_UNAUTHORIZED,
                    media_type="application/json",
                )
            # Backward compatibility: older tokens contained only encrypted upstream key.
            openai_ephemeral_key = decrypted_token_value
            model = request.query_params.get("model", _DEFAULT_REALTIME_MODEL)
            user_id = None
            team_id = None
            session_type = "realtime"
            api_key_hash = None

        try:
            sdp_body, client_session = await _parse_realtime_calls_request(request)
        except HTTPException as e:
            return Response(
                content=json.dumps({"error": str(e.detail)}),
                status_code=e.status_code,
                media_type="application/json",
            )

        auth_obj = UserAPIKeyAuth(
            api_key=api_key_hash,
            user_id=user_id,
            team_id=team_id,
        )
    else:
        # Fallback: Unified Interface — authenticate as a standard LiteLLM Virtual Key.
        # Verify an active auth verifier is configured BEFORE reading any request body.
        from litellm.proxy.proxy_server import (
            master_key as proxy_master_key,
            user_custom_auth as proxy_user_custom_auth,
        )

        has_configured_auth = bool(proxy_master_key or proxy_user_custom_auth is not None)
        # Allow unit tests that explicitly patch `user_api_key_auth` even when
        # proxy_server globals are unset.
        is_patched_auth = not getattr(user_api_key_auth, "__module__", "").startswith(
            "litellm.proxy.auth.user_api_key_auth"
        )
        if not has_configured_auth and not is_patched_auth:
            return Response(
                content=json.dumps({"error": "Invalid or expired token"}),
                status_code=http_status.HTTP_401_UNAUTHORIZED,
                media_type="application/json",
            )

        try:
            sdp_body, client_session = await _parse_realtime_calls_request(request)
        except HTTPException as e:
            return Response(
                content=json.dumps({"error": str(e.detail)}),
                status_code=e.status_code,
                media_type="application/json",
            )

        session_type = _coerce_realtime_session_type(
            client_session.get("type") if isinstance(client_session, dict) else None
        )
        candidate_model: str | None = None
        if isinstance(client_session, dict):
            if session_type == "transcription":
                t_candidates = _transcription_model_candidates_from_session(client_session)
                candidate_model = t_candidates[0] if t_candidates else None
            if not candidate_model and isinstance(client_session.get("model"), str):
                candidate_model = client_session.get("model")
        model = (
            candidate_model
            or request.query_params.get("model")
            or (_DEFAULT_TRANSCRIPTION_MODEL if session_type == "transcription" else _DEFAULT_REALTIME_MODEL)
        )
        auth_body: dict[str, Any] = {"model": model}
        if isinstance(client_session, dict):
            auth_body["session"] = client_session

        _safe_set_request_parsed_body(request=request, parsed_body=auth_body)
        try:
            auth_obj = await user_api_key_auth(request=request, api_key=auth_header)
        except Exception as auth_err:
            err_code = getattr(auth_err, "status_code", getattr(auth_err, "code", http_status.HTTP_401_UNAUTHORIZED))
            try:
                err_code_int = int(err_code)
            except (TypeError, ValueError):
                err_code_int = http_status.HTTP_401_UNAUTHORIZED
            err_msg = str(getattr(auth_err, "message", getattr(auth_err, "detail", str(auth_err))))
            if err_code_int == http_status.HTTP_401_UNAUTHORIZED or (
                err_code_int == http_status.HTTP_400_BAD_REQUEST and "no connected db" in err_msg.lower()
            ):
                return Response(
                    content=json.dumps({"error": "Invalid or expired token"}),
                    status_code=http_status.HTTP_401_UNAUTHORIZED,
                    media_type="application/json",
                )
            return Response(
                content=json.dumps({"error": err_msg}),
                status_code=err_code_int,
                media_type="application/json",
            )

        try:
            await can_key_call_resolved_model(
                model=model,
                valid_token=auth_obj,
                llm_model_list=llm_model_list,
                llm_router=llm_router,
            )
        except ProxyException as e:
            raise e

    data: dict = {}
    try:
        session_config: Final[dict[str, Any]] = dict(client_session) if isinstance(client_session, dict) else {}
        session_config["type"] = session_type
        bound_transcription_model: str | None = None
        if session_type == "transcription":
            transcription_upstream_model = _resolve_upstream_transcription_model(
                model=token_transcription_model or model,
                llm_router=llm_router,
                deployment_id=pinned_deployment_id,
                team_model_aliases=getattr(auth_obj, "team_model_aliases", None),
            )
            bound_transcription_model = transcription_upstream_model
            _set_transcription_model_on_session(
                session=session_config,
                model=transcription_upstream_model,
                create_if_missing=True,
            )
            session_config.pop("model", None)
        else:
            session_config["model"] = model
            rt_asr_candidates = _transcription_model_candidates_from_session(session_config)
            if rt_asr_candidates:
                bound_transcription_model = _resolve_upstream_transcription_model(
                    model=rt_asr_candidates[0],
                    llm_router=llm_router,
                    team_model_aliases=getattr(auth_obj, "team_model_aliases", None),
                )
            elif token_transcription_model:
                bound_transcription_model = token_transcription_model

        # Pin to the exact deployment that minted the ephemeral key when available.
        route_model = model
        if pinned_deployment_id and llm_router is not None and llm_router.has_model_id(pinned_deployment_id):
            route_model = pinned_deployment_id

        data = {
            "model": route_model,
            "openai_ephemeral_key": openai_ephemeral_key,
            "sdp_body": sdp_body,
            "session": session_config,
        }

        data = await add_litellm_data_to_request(
            data=data,
            request=request,
            general_settings=general_settings,
            user_api_key_dict=auth_obj,
            version=version,
            proxy_config=proxy_config,
        )

        data = await proxy_logging_obj.pre_call_hook(
            user_api_key_dict=auth_obj,
            data=data,
            call_type="arealtime_calls",
        )

        verbose_proxy_logger.debug(
            "WebRTC: /v1/realtime/calls (model=%s, route_model=%s, unified=%s)",
            model,
            route_model,
            openai_ephemeral_key is None,
        )

        data.setdefault("litellm_metadata", {})
        llm_call: Final = await route_request(
            data=data,
            route_type="arealtime_calls",
            llm_router=llm_router,
            user_model=user_model,
        )
        upstream_resp: Final[httpx.Response] = await llm_call

    except Exception as e:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=auth_obj,
            original_exception=e,
            request_data=data,
        )
        verbose_proxy_logger.error(
            "litellm.proxy.realtime_endpoints.webrtc.proxy_realtime_calls(): Exception - %s",
            str(e),
        )
        if isinstance(e, ProxyException):
            raise e
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "detail", getattr(e, "message", str(e))),
                type=getattr(e, "type", "None"),
                param=getattr(e, "param", "None"),
                code=getattr(e, "status_code", http_status.HTTP_400_BAD_REQUEST),
            )
        raise ProxyException(
            message=getattr(e, "message", str(e)),
            type=getattr(e, "type", "None"),
            param=getattr(e, "param", "None"),
            code=getattr(e, "status_code", 500),
        )

    served_deployment_id: Final = _extract_selected_deployment_id(data) or pinned_deployment_id
    final_session = data.get("session") if isinstance(data, dict) else None
    final_asr_candidates = (
        _transcription_model_candidates_from_session(final_session)
        if isinstance(final_session, dict)
        else []
    )
    signed_transcription_model = (
        final_asr_candidates[0] if final_asr_candidates else bound_transcription_model
    )
    call_token: str | None = None
    if 200 <= upstream_resp.status_code < 300:
        issued_call_id = _extract_call_id_from_location(upstream_resp.headers.get("location")) or f"rtc_{uuid.uuid4().hex}"
        try:
            call_token = _encode_realtime_call_token(
                call_id=issued_call_id,
                model_id=model,
                deployment_id=served_deployment_id,
                api_key_hash=getattr(auth_obj, "api_key", None) or getattr(auth_obj, "token", None),
                user_id=getattr(auth_obj, "user_id", None),
                team_id=getattr(auth_obj, "team_id", None),
                team_model_aliases=getattr(auth_obj, "team_model_aliases", None),
                session_type=session_type,
                transcription_model=signed_transcription_model,
            )
        except Exception as enc_err:
            verbose_proxy_logger.warning(
                "WebRTC call token encryption unavailable (%s); returning SDP answer without X-LiteLLM-Call-Token",
                enc_err,
            )
    return Response(
        content=upstream_resp.content,
        status_code=upstream_resp.status_code,
        media_type=upstream_resp.headers.get("content-type", "application/sdp"),
        headers=_build_realtime_calls_response_headers(
            upstream_resp,
            deployment_id=served_deployment_id,
            call_token=call_token,
        ),
    )


@router.post(
    "/v1/realtime/transcription_sessions",
    dependencies=[Depends(user_api_key_auth)],
    tags=["realtime"],
)
@router.post(
    "/realtime/transcription_sessions",
    dependencies=[Depends(user_api_key_auth)],
    tags=["realtime"],
)
@router.post(
    "/openai/v1/realtime/transcription_sessions",
    dependencies=[Depends(user_api_key_auth)],
    tags=["realtime"],
)
async def create_realtime_transcription_session(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> RealtimeTranscriptionSessionResponse:
    """
    Create an ephemeral Realtime transcription session
    (POST /v1/realtime/transcription_sessions) for the WebRTC/WebSocket flow.

    Mirrors the client_secrets route but targets the transcription_sessions
    endpoint and encrypts the ephemeral key returned under `client_secret.value`.
    """
    from litellm.proxy.proxy_server import (
        add_litellm_data_to_request,
        general_settings,
        llm_model_list,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        route_request,
        user_model,
        version,
    )

    data: dict = {}
    try:
        body: Final = await _read_request_body(request=request)
        req: Final = RealtimeTranscriptionSessionRequest(**body)

        model: Final[str] = req.resolved_model() or "gpt-realtime-whisper"
        await can_key_call_resolved_model(
            model=model,
            valid_token=user_api_key_dict,
            llm_model_list=llm_model_list,
            llm_router=llm_router,
        )

        transcription_session: Final = {k: v for k, v in body.items() if k != "model"}
        data = {"model": model, "transcription_session": transcription_session}

        data = await add_litellm_data_to_request(
            data=data,
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_config=proxy_config,
        )

        data = await proxy_logging_obj.pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            data=data,
            call_type="acreate_realtime_transcription_session",
        )

        verbose_proxy_logger.debug("Realtime: /v1/realtime/transcription_sessions (model=%s)", model)

        data.setdefault("litellm_metadata", {})
        llm_call: Final = await route_request(
            data=data,
            route_type="acreate_realtime_transcription_session",
            llm_router=llm_router,
            user_model=user_model,
        )
        upstream_resp: Final[httpx.Response] = await llm_call

    except Exception as e:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=data,
        )
        verbose_proxy_logger.error(
            "litellm.proxy.realtime_endpoints.create_realtime_transcription_session(): Exception - %s",
            str(e),
        )
        if isinstance(e, ProxyException):
            raise e
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "detail", getattr(e, "message", str(e))),
                type=getattr(e, "type", "None"),
                param=getattr(e, "param", "None"),
                code=getattr(e, "status_code", http_status.HTTP_400_BAD_REQUEST),
            )
        raise ProxyException(
            message=getattr(e, "message", str(e)),
            type=getattr(e, "type", "None"),
            param=getattr(e, "param", "None"),
            code=getattr(e, "status_code", 500),
        )

    if upstream_resp.status_code != 200:
        verbose_proxy_logger.error(
            "Realtime transcription_sessions upstream error %s: %s",
            upstream_resp.status_code,
            upstream_resp.text,
        )
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type="application/json",
        )

    upstream_json: Final[dict] = upstream_resp.json()

    # Encrypt the ephemeral key (returned under client_secret.value) with routing
    # metadata so the follow-up /realtime/calls request can recover the model.
    client_secret: Final = upstream_json.get("client_secret")
    if isinstance(client_secret, dict) and "value" in client_secret:
        raw_value: Final[str] = client_secret.get("value", "")
        expires_at: Final = client_secret.get("expires_at")
        selected_deployment_id: Final = _extract_selected_deployment_id(data)
        ts_session = data.get("transcription_session") if isinstance(data, dict) else None
        ts_asr_candidates = (
            _transcription_model_candidates_from_session(ts_session)
            if isinstance(ts_session, dict)
            else []
        )
        bound_ts_asr = _resolve_upstream_transcription_model(
            model=ts_asr_candidates[0] if ts_asr_candidates else model,
            llm_router=llm_router,
            deployment_id=selected_deployment_id,
            team_model_aliases=getattr(user_api_key_dict, "team_model_aliases", None),
        )
        token_payload: Final = _encode_realtime_token_payload(
            ephemeral_key=raw_value,
            model_id=model,
            user_id=getattr(user_api_key_dict, "user_id", None),
            team_id=getattr(user_api_key_dict, "team_id", None),
            expires_at=expires_at if isinstance(expires_at, int) else None,
            session_type="transcription",
            deployment_id=selected_deployment_id,
            api_key_hash=getattr(user_api_key_dict, "api_key", None) or getattr(user_api_key_dict, "token", None),
            transcription_model=bound_ts_asr,
        )
        client_secret["value"] = encrypt_value_helper(token_payload)
        upstream_json["client_secret"] = client_secret

    return RealtimeTranscriptionSessionResponse(**upstream_json)


def _validate_non_negative_numbers_recursive(obj: dict[str, Any], context: str) -> None:
    for key, val in obj.items():
        if key == "type":
            if not isinstance(val, str):
                raise HTTPException(
                    status_code=http_status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid '{context}.{key}': must be a string",
                )
            continue
        if isinstance(val, dict):
            _validate_non_negative_numbers_recursive(val, f"{context}.{key}")
        elif isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
            raise HTTPException(
                status_code=http_status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid '{context}.{key}': must be a finite non-negative number",
            )


def _validate_realtime_usage_dict(usage: Any, context: str) -> dict[str, Any]:
    if not isinstance(usage, dict) or not usage:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid '{context}': must be a non-empty JSON object",
        )
    _validate_non_negative_numbers_recursive(usage, context)
    return usage


def _claim_turn_dedupe_local(dedupe_key: str) -> str:
    """
    Claim a process-local turn lease. Active in-flight keys are kept in
    `_INFLIGHT_TURN_IDS` (unbounded, never evicted while settling) while
    completed turns live in bounded `_RECORDED_TURN_IDS`.
    """
    if dedupe_key in _RECORDED_TURN_IDS:
        _RECORDED_TURN_IDS.move_to_end(dedupe_key)
        return "settled"
    if dedupe_key in _INFLIGHT_TURN_IDS:
        return "inflight"
    _INFLIGHT_TURN_IDS.add(dedupe_key)
    return "acquired"


async def _claim_turn_dedupe_lease(
    dedupe_key: str,
    user_api_key_cache: Any = None,
) -> str:
    """
    Atomically claim a short in-flight lease for a WebRTC usage turn ID across
    workers using Redis SET NX when configured, falling back to the bounded
    process-local cache when Redis is not configured.

    Returns:
    - 'acquired' when this request holds the in-flight lease and must settle spend
    - 'settled'  when the turn was already durably settled (safe idempotent 200)
    - 'inflight' when another attempt is still settling (caller must return 503)
    """
    redis_cache = getattr(user_api_key_cache, "redis_cache", None)
    if redis_cache is not None and hasattr(redis_cache, "init_async_client"):
        from litellm.caching.redis_cache import (
            RedisCircuitBreaker,
            _run_under_circuit_breaker,
        )

        raw_key = f"realtime_usage_dedupe:{dedupe_key}"
        namespaced_key = (
            redis_cache.check_and_fix_namespace(key=raw_key)
            if hasattr(redis_cache, "check_and_fix_namespace")
            else raw_key
        )
        breaker = getattr(redis_cache, "_circuit_breaker", None)

        async def _do_claim_or_inspect() -> str:
            redis_client = redis_cache.init_async_client()
            claimed = await redis_client.set(
                name=namespaced_key,
                value="inflight",
                nx=True,
                ex=_REALTIME_USAGE_DEDUPE_INFLIGHT_TTL_SECONDS,
            )
            if claimed:
                return "acquired"
            existing = await redis_client.get(namespaced_key)
            if isinstance(existing, bytes):
                existing = existing.decode("utf-8", errors="ignore")
            if existing in ("settled", "1"):
                return "settled"
            return "inflight"

        try:
            if isinstance(breaker, RedisCircuitBreaker):
                return await _run_under_circuit_breaker(
                    breaker,
                    "realtime_usage_dedupe_claim",
                    _do_claim_or_inspect,
                )
            return await _do_claim_or_inspect()
        except Exception as err:
            verbose_proxy_logger.error(
                "WebRTC usage Redis dedupe error (%s); returning retryable 503 to avoid silent drop",
                err,
            )
            raise HTTPException(
                status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Usage deduplication store temporarily unavailable; please retry",
            ) from err
    return _claim_turn_dedupe_local(dedupe_key)


async def _commit_turn_dedupe_claim(
    dedupe_key: str,
    user_api_key_cache: Any = None,
    *,
    has_durable_ledger: bool = False,
) -> None:
    """
    Commit the settled marker for a turn.

    - When Redis is configured, persists the 24h `settled` marker in Redis (never
      substituting a process-local marker for cross-worker deduplication). If
      Redis commit fails after retries:
        * When `has_durable_ledger=True` (PostgreSQL `LiteLLM_SpendLogs` already
          holds the durable `request_id` PK row), log a warning and return safely
          because cross-worker retries are deduplicated atomically by PostgreSQL.
        * When `has_durable_ledger=False` (no DB), fail with HTTP 503 instead of
          falsely confirming cross-worker deduplication.
    - When Redis is not configured (single-process mode), promotes the key from
      `_INFLIGHT_TURN_IDS` into `_RECORDED_TURN_IDS`.
    """
    _INFLIGHT_TURN_IDS.discard(dedupe_key)
    redis_cache = getattr(user_api_key_cache, "redis_cache", None)
    if redis_cache is not None and hasattr(redis_cache, "init_async_client"):
        from litellm.caching.redis_cache import (
            RedisCircuitBreaker,
            _run_under_circuit_breaker,
        )

        raw_key = f"realtime_usage_dedupe:{dedupe_key}"
        namespaced_key = (
            redis_cache.check_and_fix_namespace(key=raw_key)
            if hasattr(redis_cache, "check_and_fix_namespace")
            else raw_key
        )
        breaker = getattr(redis_cache, "_circuit_breaker", None)

        async def _do_commit() -> Any:
            redis_client = redis_cache.init_async_client()
            return await redis_client.set(
                name=namespaced_key,
                value="settled",
                ex=_REALTIME_USAGE_DEDUPE_TTL_SECONDS,
            )

        for attempt in range(2):
            try:
                if isinstance(breaker, RedisCircuitBreaker):
                    await _run_under_circuit_breaker(
                        breaker,
                        "realtime_usage_dedupe_commit",
                        _do_commit,
                    )
                else:
                    await _do_commit()
                return
            except Exception as err:
                if attempt == 0:
                    continue
                if has_durable_ledger:
                    verbose_proxy_logger.warning(
                        "WebRTC usage Redis fast-path settled cache write failed (%s); "
                        "cross-worker deduplication remains protected by durable LiteLLM_SpendLogs PK",
                        err,
                    )
                    return
                verbose_proxy_logger.error(
                    "WebRTC usage Redis dedupe commit failed without a durable DB ledger (%s)",
                    err,
                )
                raise HTTPException(
                    status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Usage deduplication commit failed; please retry",
                ) from err
        return

    _RECORDED_TURN_IDS[dedupe_key] = "settled"
    _RECORDED_TURN_IDS.move_to_end(dedupe_key)
    while len(_RECORDED_TURN_IDS) > _MAX_USAGE_DEDUPE_ENTRIES:
        _RECORDED_TURN_IDS.popitem(last=False)


async def _release_turn_dedupe_claim(
    dedupe_key: str,
    user_api_key_cache: Any = None,
) -> None:
    """Best-effort release of a dedupe claim if spend settlement fails."""
    _INFLIGHT_TURN_IDS.discard(dedupe_key)
    _RECORDED_TURN_IDS.pop(dedupe_key, None)
    redis_cache = getattr(user_api_key_cache, "redis_cache", None)
    if redis_cache is not None and hasattr(redis_cache, "init_async_client"):
        from litellm.caching.redis_cache import (
            RedisCircuitBreaker,
            _run_under_circuit_breaker,
        )

        raw_key = f"realtime_usage_dedupe:{dedupe_key}"
        namespaced_key = (
            redis_cache.check_and_fix_namespace(key=raw_key)
            if hasattr(redis_cache, "check_and_fix_namespace")
            else raw_key
        )
        breaker = getattr(redis_cache, "_circuit_breaker", None)

        async def _do_delete() -> Any:
            redis_client = redis_cache.init_async_client()
            return await redis_client.delete(namespaced_key)

        try:
            if isinstance(breaker, RedisCircuitBreaker):
                await _run_under_circuit_breaker(
                    breaker,
                    "realtime_usage_dedupe_delete",
                    _do_delete,
                )
            else:
                await _do_delete()
        except Exception:
            pass


def _with_api_key_hash(key_obj: UserAPIKeyAuth, api_key_hash: str) -> UserAPIKeyAuth:
    """
    Ensure `api_key` carries the hashed virtual key token.
    DB `combined_view` lookups populate `token` while leaving `api_key=None`,
    which would cause `_update_key_db` to skip spend updates.
    """
    if getattr(key_obj, "api_key", None):
        return key_obj
    return key_obj.model_copy(update={"api_key": api_key_hash})


async def _is_key_budget_exhausted(
    user_api_key_dict: UserAPIKeyAuth,
    additional_cost: float | None = None,
    *,
    prefer_db_floor: bool = False,
) -> bool:
    """
    Determine whether the caller's Virtual Key has reached or exceeded
    `max_budget`, reading live cumulative spend from `get_current_spend`
    (Redis/DB spend counter) rather than relying solely on the cached
    `UserAPIKeyAuth.spend` snapshot (which `_update_key_cache` does not mutate).

    `additional_cost` is only used in `fallback_spend` (when live spend cannot
    be read or lags behind the cached snapshot); live counter/DB values already
    include the just-settled turn and are compared directly against `max_budget`.
    When `prefer_db_floor=True` (post-DB-commit callback failure where the
    counter increment may not have completed), also reads durable DB spend.
    """
    key_max_budget: Final = getattr(user_api_key_dict, "max_budget", None)
    if not isinstance(key_max_budget, (int, float)):
        return False

    raw_spend: Final = getattr(user_api_key_dict, "spend", None)
    cached_spend: Final[float] = float(raw_spend) if isinstance(raw_spend, (int, float)) else 0.0
    extra: Final[float] = float(additional_cost) if isinstance(additional_cost, (int, float)) else 0.0
    fallback_spend: Final[float] = cached_spend + extra

    raw_key: Final = getattr(user_api_key_dict, "api_key", None) or getattr(user_api_key_dict, "token", None)
    if isinstance(raw_key, str) and raw_key:
        try:
            from litellm.proxy.proxy_server import get_current_spend, prisma_client
            from litellm.proxy.utils import hash_token

            hashed_key: Final[str] = hash_token(token=raw_key) if raw_key.startswith("sk-") else raw_key
            counter_key: Final[str] = f"spend:key:{hashed_key}"
            current_spend: float = float(
                await get_current_spend(
                    counter_key=counter_key,
                    fallback_spend=fallback_spend,
                    max_budget=float(key_max_budget),
                )
            )
            if prefer_db_floor and current_spend < float(key_max_budget) and prisma_client is not None:
                from litellm.proxy.db.spend_counter_reseed import SpendCounterReseed

                db_spend: Final = await SpendCounterReseed.from_db(
                    prisma_client=prisma_client,
                    counter_key=counter_key,
                )
                if db_spend is not None and float(db_spend) > current_spend:
                    current_spend = float(db_spend)
            return current_spend >= float(key_max_budget)
        except Exception as err:
            verbose_proxy_logger.debug(
                "WebRTC usage live spend check fallback to cached key spend: %s",
                err,
            )

    if isinstance(raw_spend, (int, float)):
        return fallback_spend >= float(key_max_budget)
    return False


def _validate_active_key_object(key_obj: UserAPIKeyAuth) -> None:
    """Enforce revocation, blocklist, and expiration without running budget admission."""
    if getattr(key_obj, "blocked", False) is True:
        raise HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN,
            detail="API key is blocked",
        )
    expires = getattr(key_obj, "expires", None)
    if expires is not None:
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        exp_dt: datetime.datetime | None = None
        if isinstance(expires, datetime.datetime):
            exp_dt = expires if expires.tzinfo is not None else expires.replace(tzinfo=datetime.timezone.utc)
        elif isinstance(expires, str) and expires.strip():
            try:
                parsed = datetime.datetime.fromisoformat(expires.replace("Z", "+00:00"))
                exp_dt = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=datetime.timezone.utc)
            except ValueError:
                exp_dt = None
        if exp_dt is not None and now_utc >= exp_dt:
            raise HTTPException(
                status_code=http_status.HTTP_401_UNAUTHORIZED,
                detail="API key has expired",
            )


def _resolve_model_alias_candidates(
    model: str,
    llm_router: Any,
    team_model_aliases: dict[str, str] | None = None,
) -> list[str]:
    """
    Resolve a requested model name through team_model_aliases and router
    model_group_alias so usage attribution matches the same deployment as calls.
    """
    candidates: list[str] = []

    def _add(name: Any) -> None:
        if isinstance(name, str) and name and name not in candidates:
            candidates.append(name)

    _add(model)
    if isinstance(team_model_aliases, dict):
        mapped = team_model_aliases.get(model)
        _add(mapped)

    alias_map = getattr(llm_router, "model_group_alias", None) if llm_router is not None else None
    if isinstance(alias_map, dict):
        for current in list(candidates):
            alias_entry = alias_map.get(current)
            if isinstance(alias_entry, str):
                _add(alias_entry)
            elif isinstance(alias_entry, dict):
                _add(alias_entry.get("model"))
    return candidates


def _is_known_priced_asr_model(
    model_name: str,
    custom_llm_provider: str | None = None,
    usage_types: set[str] | None = None,
) -> bool:
    """
    Return True only when LiteLLM's global model price map (`litellm.get_model_info`,
    matching `handle_realtime_transcription_cost_calculation`) has a non-zero rate
    for `model_name` covering every transcription usage type present in the batch.
    """
    import litellm

    try:
        info = litellm.get_model_info(model=model_name, custom_llm_provider=custom_llm_provider)
    except Exception:
        return False
    if not isinstance(info, dict):
        return False
    has_duration_rate = isinstance(info.get("input_cost_per_second"), (int, float)) and info["input_cost_per_second"] > 0
    has_token_rate = any(
        isinstance(info.get(k), (int, float)) and info[k] > 0
        for k in ("input_cost_per_token", "input_cost_per_audio_token")
    )
    if usage_types:
        if "duration" in usage_types and not has_duration_rate:
            return False
        if "tokens" in usage_types and not has_token_rate:
            return False
    return has_duration_rate or has_token_rate


def _normalize_realtime_usage_events(
    req: RealtimeCallUsageRequest,
    *,
    signed_transcription_model: str | None = None,
    signed_session_type: str = "realtime",
    has_signed_call: bool = False,
    resolved_model: str | None = None,
    custom_llm_provider: str | None = None,
) -> list[dict[str, Any]]:
    """
    Validate and normalize caller-reported WebRTC usage into standard OpenAI
    Realtime events (`response.done` /
    `conversation.item.input_audio_transcription.completed`) compatible with
    LiteLLM's realtime cost calculator and spend loggers.

    Requires at least one billable event so session-only batches cannot consume
    turn deduplication keys, completely ignores untrusted client `session.*`
    events for billing, and rejects transcription settlement unless an
    authoritative server-bound ASR model with non-zero pricing is confirmed.
    """
    normalized: Final[list[dict[str, Any]]] = []
    has_billable_event = False
    has_response_done = False
    has_transcription_event = False
    transcription_usage_types: set[str] = set()
    if req.events is not None:
        for idx, ev in enumerate(req.events):
            if not isinstance(ev, dict):
                raise HTTPException(
                    status_code=http_status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid 'events[{idx}]': must be a JSON object",
                )
            ev_type = ev.get("type")
            if ev_type == "response.done":
                resp_obj = ev.get("response")
                if not isinstance(resp_obj, dict):
                    raise HTTPException(
                        status_code=http_status.HTTP_400_BAD_REQUEST,
                        detail=f"Invalid 'events[{idx}].response': must be a JSON object",
                    )
                _validate_realtime_usage_dict(resp_obj.get("usage"), f"events[{idx}].response.usage")
                normalized.append(ev)
                has_billable_event = True
                has_response_done = True
            elif ev_type == "conversation.item.input_audio_transcription.completed":
                validated_tr = _validate_realtime_usage_dict(ev.get("usage"), f"events[{idx}].usage")
                u_type = validated_tr.get("type")
                if u_type not in ("duration", "tokens"):
                    raise HTTPException(
                        status_code=http_status.HTTP_400_BAD_REQUEST,
                        detail=f"Unsupported transcription usage type at events[{idx}].usage.type: {u_type!r}",
                    )
                transcription_usage_types.add(u_type)
                normalized.append(ev)
                has_billable_event = True
                has_transcription_event = True
            elif ev_type in ("session.created", "session.updated") and isinstance(ev.get("session"), dict):
                # Never trust client-supplied session events for billing pricing;
                # authoritative ASR model must come from server-bound call metadata.
                continue
            else:
                raise HTTPException(
                    status_code=http_status.HTTP_400_BAD_REQUEST,
                    detail=f"Unsupported realtime usage event type at events[{idx}]: {ev_type!r}",
                )
    if req.usage is not None:
        if has_response_done:
            raise HTTPException(
                status_code=http_status.HTTP_400_BAD_REQUEST,
                detail="Cannot provide both top-level 'usage' and a 'response.done' event in 'events'",
            )
        validated_usage = _validate_realtime_usage_dict(req.usage, "usage")
        normalized.append(
            {
                "type": "response.done",
                "response": {
                    "id": req.turn_id or req.call_id or req.session_id or "webrtc_turn",
                    "usage": validated_usage,
                },
            }
        )
        has_billable_event = True
    if not has_billable_event:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail="At least one billable realtime usage event ('response.done', transcription completed, or 'usage') is required",
        )
    if has_transcription_event:
        signed_asr = (
            signed_transcription_model.strip()
            if isinstance(signed_transcription_model, str) and signed_transcription_model.strip()
            else None
        )
        resolved_call_model = (
            resolved_model.strip()
            if isinstance(resolved_model, str) and resolved_model.strip()
            else None
        )
        authoritative_asr_model: str | None = None
        if signed_asr:
            authoritative_asr_model = signed_asr
        elif signed_session_type == "transcription" or not has_signed_call:
            authoritative_asr_model = resolved_call_model

        if not authoritative_asr_model:
            raise HTTPException(
                status_code=http_status.HTTP_400_BAD_REQUEST,
                detail="Cannot settle transcription usage without a server-bound transcription model",
            )
        if not _is_known_priced_asr_model(
            authoritative_asr_model,
            custom_llm_provider=custom_llm_provider,
            usage_types=transcription_usage_types,
        ):
            raise HTTPException(
                status_code=http_status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Cannot verify non-zero transcription pricing for authoritative model "
                    f"{authoritative_asr_model!r}"
                ),
            )
        normalized.insert(
            0,
            {
                "type": "session.updated",
                "session": {
                    "audio": {
                        "input": {
                            "transcription": {"model": authoritative_asr_model},
                        }
                    }
                },
            },
        )
    return normalized


async def _authenticate_realtime_usage_caller(
    *,
    request: Request,
    req_call_token: str | None,
    proxy_master_key: str | None,
    prisma_client: Any,
    user_api_key_cache: Any,
    proxy_logging_obj: Any,
) -> tuple[UserAPIKeyAuth, dict[str, Any] | None, bool]:
    """
    Authenticate a WebRTC usage settlement report WITHOUT running inference
    budget admission, so budget-exhausted keys can still settle already-incurred
    turns and duplicate retries never reserve budget.

    - Proxy admins (`master_key`) may report usage directly (optionally with a call token).
    - Non-admin callers MUST present both a valid proxy-issued `X-LiteLLM-Call-Token`
      (or `call_token`) and matching virtual-key credentials.
    """
    from litellm.proxy.auth.auth_checks import get_key_object
    from litellm.proxy.utils import hash_token

    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=http_status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization header",
        )
    raw_token = auth_header.removeprefix("Bearer ").strip()
    if not raw_token:
        raise HTTPException(
            status_code=http_status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization header",
        )

    raw_call_token = request.headers.get("X-LiteLLM-Call-Token") or req_call_token
    decoded_call = _decode_realtime_call_token(raw_call_token) if raw_call_token else None
    if raw_call_token and decoded_call is None:
        raise HTTPException(
            status_code=http_status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired X-LiteLLM-Call-Token",
        )

    is_master_key = bool(
        isinstance(proxy_master_key, str)
        and proxy_master_key
        and hmac.compare_digest(raw_token, proxy_master_key)
    )
    if is_master_key:
        if decoded_call is not None:
            auth_obj = UserAPIKeyAuth(
                api_key=decoded_call.get("api_key_hash") or None,
                user_id=decoded_call.get("user_id") or None,
                team_id=decoded_call.get("team_id") or None,
                team_model_aliases=decoded_call.get("team_model_aliases") or None,
            )
            return auth_obj, decoded_call, True
        return UserAPIKeyAuth(api_key=hash_token(raw_token)), None, True

    # Non-admin callers must prove the call was issued by this proxy.
    if decoded_call is None:
        raise HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN,
            detail="Missing proxy-issued X-LiteLLM-Call-Token for WebRTC usage report",
        )

    presented_hash = hash_token(raw_token)
    token_key_hash = decoded_call.get("api_key_hash")
    token_user_id = decoded_call.get("user_id") or None
    token_team_id = decoded_call.get("team_id") or None

    key_obj: UserAPIKeyAuth | None = None
    lookup_err: Exception | None = None
    try:
        key_obj = await get_key_object(
            hashed_token=presented_hash,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    except Exception as err:
        lookup_err = err

    if key_obj is not None:
        _validate_active_key_object(key_obj)
    elif prisma_client is not None:
        # DB is connected and the key was deleted/revoked or failed lookup.
        raise HTTPException(
            status_code=http_status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or revoked API key for WebRTC usage report",
        ) from lookup_err

    if isinstance(token_key_hash, str) and token_key_hash and hmac.compare_digest(presented_hash, token_key_hash):
        if key_obj is not None:
            return _with_api_key_hash(key_obj, token_key_hash), decoded_call, False
        # Stateless mode (no DB connected): exact key hash matches signed call token.
        return (
            UserAPIKeyAuth(
                api_key=token_key_hash,
                user_id=token_user_id,
                team_id=token_team_id,
                team_model_aliases=decoded_call.get("team_model_aliases") or None,
            ),
            decoded_call,
            False,
        )

    # Key may have been rotated/renewed mid-call: verify presented key is active
    # and belongs to the same user/team identity without running budget admission.
    if key_obj is None:
        raise HTTPException(
            status_code=http_status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or revoked API key for WebRTC usage report",
        ) from lookup_err

    if token_user_id and getattr(key_obj, "user_id", None) != token_user_id:
        raise HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN,
            detail="API key identity does not match X-LiteLLM-Call-Token",
        )
    if token_team_id and getattr(key_obj, "team_id", None) != token_team_id:
        raise HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN,
            detail="API key team does not match X-LiteLLM-Call-Token",
        )
    if not token_user_id and not token_team_id:
        raise HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN,
            detail="API key does not match X-LiteLLM-Call-Token",
        )
    # Keep rotated-key settlement attributed to the originating key that opened
    # the call rather than charging a different key's budget.
    if isinstance(token_key_hash, str) and token_key_hash:
        orig_key_obj: UserAPIKeyAuth | None = None
        try:
            orig_key_obj = await get_key_object(
                hashed_token=token_key_hash,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )
        except Exception:
            orig_key_obj = None
        if orig_key_obj is not None:
            return _with_api_key_hash(orig_key_obj, token_key_hash), decoded_call, False
        return (
            UserAPIKeyAuth(
                api_key=token_key_hash,
                user_id=token_user_id,
                team_id=token_team_id,
                team_model_aliases=decoded_call.get("team_model_aliases") or None,
            ),
            decoded_call,
            False,
        )
    return _with_api_key_hash(key_obj, presented_hash), decoded_call, False


@router.post(
    "/v1/realtime/calls/usage",
    tags=["realtime"],
)
@router.post(
    "/realtime/calls/usage",
    tags=["realtime"],
)
@router.post(
    "/openai/v1/realtime/calls/usage",
    tags=["realtime"],
)
async def record_realtime_call_usage(
    request: Request,
    fastapi_response: Response,
) -> RealtimeCallUsageResponse:
    """
    Record usage reported by a WebRTC Realtime client (`response.done.response.usage`
    or transcription completed events) into LiteLLM's spend tracking pipeline.

    Separated from inference budget admission so already-incurred turns settle even
    when a key hits its budget cap, and verified against a proxy-issued
    `X-LiteLLM-Call-Token` (or master key) so untrusted clients cannot forge spend.
    """
    from typing import cast

    from litellm.cost_calculator import (
        RealtimeAPITokenUsageProcessor,
        handle_realtime_stream_cost_calculation,
    )
    from litellm.proxy.proxy_server import (
        add_litellm_data_to_request,
        general_settings,
        llm_router,
        master_key as proxy_master_key,
        prisma_client,
        proxy_config,
        proxy_logging_obj,
        user_api_key_cache,
        version,
    )
    from litellm.types.llms.openai import OpenAIRealtimeStreamList

    data: dict[str, Any] = {}
    user_api_key_dict: UserAPIKeyAuth = UserAPIKeyAuth()
    try:
        auth_header = request.headers.get("Authorization")
        if not auth_header or not auth_header.startswith("Bearer ") or not auth_header.removeprefix("Bearer ").strip():
            raise HTTPException(
                status_code=http_status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid Authorization header",
            )
        raw_body = await _read_bounded_body(request, _MAX_REALTIME_USAGE_BODY_BYTES)
        try:
            body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except Exception as json_err:
            raise HTTPException(
                status_code=http_status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid JSON body: {json_err}",
            ) from json_err
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=http_status.HTTP_400_BAD_REQUEST,
                detail="Request body must be a JSON object",
            )
        try:
            req: Final = RealtimeCallUsageRequest(**body)
        except ValidationError as val_err:
            raise HTTPException(
                status_code=http_status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid realtime usage request: {val_err}",
            ) from val_err

        user_api_key_dict, decoded_call, is_admin = await _authenticate_realtime_usage_caller(
            request=request,
            req_call_token=req.call_token,
            proxy_master_key=proxy_master_key,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )

        # Authoritative routing attribution comes from the signed call token when present.
        effective_model = (
            decoded_call["model_id"] if decoded_call is not None else req.model
        )
        effective_call_id = (
            decoded_call["call_id"] if decoded_call is not None else req.call_id
        )
        effective_deployment_id = (
            decoded_call.get("deployment_id") if decoded_call is not None else req.deployment_id
        )
        signed_transcription_model = (
            decoded_call.get("transcription_model") if decoded_call is not None else None
        )
        signed_session_type = (
            _coerce_realtime_session_type(decoded_call.get("session_type"))
            if decoded_call is not None
            else "realtime"
        )

        # Resolve upstream model/provider through the same alias rules as /realtime/calls.
        alias_candidates = _resolve_model_alias_candidates(
            model=effective_model,
            llm_router=llm_router,
            team_model_aliases=getattr(user_api_key_dict, "team_model_aliases", None),
        )
        upstream_model = alias_candidates[-1] if alias_candidates else effective_model
        deployment_model_info: dict[str, Any] = {}
        if llm_router is not None:
            deployment = None
            if effective_deployment_id:
                candidate_dep = llm_router.get_deployment(model_id=effective_deployment_id)
                if candidate_dep is not None and (
                    decoded_call is not None
                    or candidate_dep.model_name in alias_candidates
                    or is_admin
                ):
                    deployment = candidate_dep
            if deployment is None:
                for candidate_name in alias_candidates:
                    deployment = llm_router.get_deployment_by_model_group_name(model_group_name=candidate_name)
                    if deployment is not None:
                        break
            if deployment is not None and deployment.litellm_params:
                upstream_model = deployment.litellm_params.model
                if deployment.model_info is not None:
                    deployment_model_info = deployment.model_info.model_dump(exclude_none=True)

        resolved_model, custom_llm_provider, _, _ = get_llm_provider(model=upstream_model)

        # Validate billable events and bind authoritative ASR pricing BEFORE touching dedupe or spend.
        normalized_events: Final = _normalize_realtime_usage_events(
            req,
            signed_transcription_model=signed_transcription_model,
            signed_session_type=signed_session_type,
            has_signed_call=(decoded_call is not None),
            resolved_model=resolved_model,
            custom_llm_provider=custom_llm_provider,
        )

        # Validate token usage normalization BEFORE claiming dedupe or enqueueing spend.
        stream_events = cast(OpenAIRealtimeStreamList, normalized_events)
        try:
            combined_usage = RealtimeAPITokenUsageProcessor.collect_and_combine_usage_from_realtime_stream_results(
                results=stream_events
            )
        except Exception as usage_err:
            raise HTTPException(
                status_code=http_status.HTTP_400_BAD_REQUEST,
                detail=f"Malformed realtime usage payload: {usage_err}",
            ) from usage_err

        data = {"model": effective_model}
        data = await add_litellm_data_to_request(
            data=data,
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_config=proxy_config,
        )
        metadata_dict: dict[str, Any] = data.get("litellm_metadata") or data.get("metadata") or {}
        if effective_call_id:
            metadata_dict["realtime_call_id"] = effective_call_id
        if req.turn_id:
            metadata_dict["realtime_turn_id"] = req.turn_id
        if req.session_id:
            metadata_dict["session_id"] = req.session_id
        if deployment_model_info:
            metadata_dict["model_info"] = deployment_model_info
        metadata_dict["model_group"] = effective_model
        data["litellm_metadata"] = metadata_dict

        now: Final = datetime.datetime.now(datetime.timezone.utc)
        if decoded_call is not None and effective_call_id and req.turn_id:
            # Scope deduplication to the signed call identity so mid-call key
            # rotation never produces a second spend ID for the same turn.
            spend_request_id = f"call:{effective_call_id}:{req.turn_id}"
        else:
            caller_identity = (
                getattr(user_api_key_dict, "api_key", None) or getattr(user_api_key_dict, "user_id", None) or ""
            )
            caller_scope = hashlib.sha256(caller_identity.encode("utf-8")).hexdigest()[:12] if caller_identity else "anon"
            if effective_call_id and req.turn_id:
                spend_request_id = f"{caller_scope}:{effective_call_id}:{req.turn_id}"
            elif req.turn_id:
                spend_request_id = f"{caller_scope}:{req.turn_id}"
            else:
                spend_request_id = f"webrtc-{uuid.uuid4().hex}"

        if req.turn_id:
            lease_state = await _claim_turn_dedupe_lease(
                dedupe_key=spend_request_id,
                user_api_key_cache=user_api_key_cache,
            )
            if lease_state == "settled":
                return RealtimeCallUsageResponse(
                    status="ok",
                    recorded_events=0,
                    response_cost=0.0,
                    budget_exceeded=await _is_key_budget_exhausted(user_api_key_dict),
                )
            if lease_state == "inflight":
                raise HTTPException(
                    status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Turn usage settlement is currently in progress; please retry",
                )

        response_cost: float | None = None
        # Mutable container shared by reference across any callback dict shallow-copies
        # (e.g. standard_logging_payload redaction) so post-commit/duplicate state is never lost.
        spend_tracking_state: dict[str, bool] = {
            "committed": False,
            "duplicate": False,
            "durable_dedupe": False,
        }
        post_commit_callback_failed = False
        try:
            logging_obj = LiteLLMLogging(
                model=resolved_model,
                messages=[],
                stream=False,
                call_type=CallTypes.arealtime.value,
                start_time=now,
                litellm_call_id=spend_request_id,
                function_id="record_realtime_call_usage",
                kwargs=data,
            )
            logging_obj.update_from_kwargs(
                kwargs=data,
                model=resolved_model,
                optional_params={"webrtc_usage_report": True},
                litellm_params={"model": upstream_model},
                custom_llm_provider=custom_llm_provider,
            )
            logging_obj.model_call_details["raise_on_spend_tracking_error"] = True
            logging_obj.model_call_details["idempotent_durable_spend_write"] = True
            logging_obj.model_call_details["_spend_tracking_state"] = spend_tracking_state

            try:
                response_cost = handle_realtime_stream_cost_calculation(
                    results=stream_events,
                    combined_usage_object=combined_usage,
                    custom_llm_provider=custom_llm_provider,
                    litellm_model_name=resolved_model,
                    litellm_logging_obj=logging_obj,
                )
            except Exception as cost_err:
                verbose_proxy_logger.debug("WebRTC usage cost calculation fallback: %s", cost_err)

            # Await atomic DB spend settlement directly before confirming success
            # or committing the Redis fast-path dedupe marker.
            await asyncio.wait_for(
                logging_obj.dispatch_success_handlers(
                    normalized_events,
                    start_time=now,
                    end_time=now,
                    prefer_async_handlers=True,
                ),
                timeout=_REALTIME_USAGE_SETTLEMENT_TIMEOUT_SECONDS,
            )
        except Exception as settle_err:
            if spend_tracking_state["committed"]:
                post_commit_callback_failed = True
                verbose_proxy_logger.warning(
                    "Post-settlement callback failed/timed out after durable spend commit for %s (%s); "
                    "retaining dedupe to prevent duplicate billing",
                    spend_request_id,
                    settle_err,
                )
            else:
                if req.turn_id:
                    await _release_turn_dedupe_claim(
                        dedupe_key=spend_request_id,
                        user_api_key_cache=user_api_key_cache,
                    )
                verbose_proxy_logger.error(
                    "WebRTC usage spend settlement failed for %s (%s); released dedupe lease for retry",
                    spend_request_id,
                    settle_err,
                )
                raise HTTPException(
                    status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Usage settlement temporarily failed; please retry",
                ) from settle_err

        if req.turn_id:
            await _commit_turn_dedupe_claim(
                dedupe_key=spend_request_id,
                user_api_key_cache=user_api_key_cache,
                has_durable_ledger=(
                    bool(spend_tracking_state["durable_dedupe"])
                    or bool(spend_tracking_state["committed"])
                ),
            )

        if spend_tracking_state["duplicate"]:
            return RealtimeCallUsageResponse(
                status="ok",
                recorded_events=0,
                response_cost=0.0,
                budget_exceeded=await _is_key_budget_exhausted(user_api_key_dict),
            )

        # Inform the client when the settled turn puts the key over max_budget so it
        # can terminate the direct WebRTC session without dropping this turn's spend.
        budget_exceeded = await _is_key_budget_exhausted(
            user_api_key_dict,
            additional_cost=response_cost,
            prefer_db_floor=post_commit_callback_failed,
        )

        return RealtimeCallUsageResponse(
            status="ok",
            recorded_events=len(normalized_events),
            response_cost=response_cost,
            budget_exceeded=budget_exceeded,
        )
    except Exception as e:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=data,
        )
        verbose_proxy_logger.error(
            "litellm.proxy.realtime_endpoints.record_realtime_call_usage(): Exception - %s",
            str(e),
        )
        if isinstance(e, ProxyException):
            raise e
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "detail", getattr(e, "message", str(e))),
                type=getattr(e, "type", "None"),
                param=getattr(e, "param", "None"),
                code=getattr(e, "status_code", http_status.HTTP_400_BAD_REQUEST),
            )
        raise ProxyException(
            message=getattr(e, "message", str(e)),
            type=getattr(e, "type", "None"),
            param=getattr(e, "param", "None"),
            code=getattr(e, "status_code", 500),
        )
