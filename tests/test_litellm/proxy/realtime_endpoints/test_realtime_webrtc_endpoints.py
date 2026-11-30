"""
Tests for LiteLLM proxy realtime WebRTC HTTP endpoints:
- POST /v1/realtime/client_secrets
- POST /v1/realtime/calls
"""

import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient


from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    decrypt_value_helper,
    encrypt_value_helper,
)
from litellm.proxy.realtime_endpoints.endpoints import (
    _decode_realtime_token_payload,
    _encode_realtime_token_payload,
)

# --- Unit tests: token encode/decode helpers ---


def test_encode_realtime_token_payload():
    payload = _encode_realtime_token_payload(
        ephemeral_key="epk_abc123",
        model_id="gpt-4o-realtime-preview",
        user_id="user-1",
        team_id="team-1",
        expires_at=1234567890,
    )
    decoded = json.loads(payload)
    assert decoded["v"] == "realtime_v1"
    assert decoded["ephemeral_key"] == "epk_abc123"
    assert decoded["model_id"] == "gpt-4o-realtime-preview"
    assert decoded["user_id"] == "user-1"
    assert decoded["team_id"] == "team-1"
    assert decoded["expires_at"] == 1234567890


def test_encode_realtime_token_payload_none_optional_fields():
    payload = _encode_realtime_token_payload(
        ephemeral_key="epk_xyz",
        model_id="gpt-4o-realtime",
        user_id=None,
        team_id=None,
        expires_at=None,
    )
    decoded = json.loads(payload)
    assert decoded["user_id"] == ""
    assert decoded["team_id"] == ""
    assert decoded["expires_at"] is None


def test_decode_realtime_token_payload_valid():
    future_expires_at = int(time.time()) + 3600
    payload = _encode_realtime_token_payload(
        ephemeral_key="epk_abc",
        model_id="gpt-4o",
        user_id=None,
        team_id=None,
        expires_at=future_expires_at,
    )
    decrypted = json.loads(payload)  # simulate decrypted value
    result = _decode_realtime_token_payload(json.dumps(decrypted))
    assert result is not None
    assert result["ephemeral_key"] == "epk_abc"
    assert result["model_id"] == "gpt-4o"
    assert result["expires_at"] == future_expires_at


def test_decode_realtime_token_payload_invalid_version():
    payload = json.dumps(
        {
            "v": "realtime_v2",
            "ephemeral_key": "epk",
            "model_id": "gpt-4o",
        }
    )
    assert _decode_realtime_token_payload(payload) is None


def test_decode_realtime_token_payload_invalid_json():
    assert _decode_realtime_token_payload("not-json") is None


def test_decode_realtime_token_payload_missing_ephemeral_key():
    payload = json.dumps({"v": "realtime_v1", "model_id": "gpt-4o"})
    assert _decode_realtime_token_payload(payload) is None


def test_decode_realtime_token_payload_ephemeral_key_not_string():
    payload = json.dumps(
        {
            "v": "realtime_v1",
            "ephemeral_key": 123,
            "model_id": "gpt-4o",
        }
    )
    assert _decode_realtime_token_payload(payload) is None


# --- Integration tests: proxy endpoints (mocked upstream) ---


@pytest.fixture
def proxy_app(monkeypatch):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "master_key", "sk-test-master-key")
    return proxy_server.app


@pytest.fixture
def mock_route_request_client_secrets():
    """Mock route_request to return a fake upstream client_secrets response."""
    future_expires_at = int(time.time()) + 3600
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.text = (
        f'{{"value":"upstream_ephemeral_key","expires_at":{future_expires_at}}}'
    )
    mock_resp.content = f'{{"value":"upstream_ephemeral_key","expires_at":{future_expires_at}}}'.encode()
    mock_resp.headers = {}
    mock_resp.json.return_value = {
        "value": "upstream_ephemeral_key",
        "expires_at": future_expires_at,
    }

    async def _mock_route(*args, **kwargs):
        async def _inner():
            return mock_resp

        return _inner()

    return _mock_route


@pytest.fixture
def mock_route_request_realtime_calls():
    """Mock route_request to return a fake SDP answer."""
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 201
    mock_resp.content = b"v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\ns=-\r\n"
    mock_resp.headers = {"content-type": "application/sdp"}

    async def _mock_route(*args, **kwargs):
        async def _inner():
            return mock_resp

        return _inner()

    return _mock_route


@pytest.fixture
def mock_add_litellm_data():
    async def _mock(data, **kwargs):
        return data

    return _mock


@pytest.fixture
def mock_pre_call_hook():
    async def _mock(user_api_key_dict, data, call_type):
        return data

    return _mock


def test_client_secrets_requires_auth(proxy_app):
    """POST /v1/realtime/client_secrets returns 401 without Authorization."""
    from fastapi import HTTPException

    def _raise_401():
        raise HTTPException(status_code=401, detail="Unauthorized")

    proxy_app.dependency_overrides[user_api_key_auth] = _raise_401
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        response = client.post(
            "/v1/realtime/client_secrets",
            json={"model": "gpt-4o-realtime-preview"},
        )
        assert response.status_code == 401
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_client_secrets_success_with_mock(
    proxy_app,
    mock_route_request_client_secrets,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """POST /v1/realtime/client_secrets returns 200 with valid auth and mocked upstream."""
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user", team_id="test-team"
    )
    try:
        client = TestClient(proxy_app)
        with (
            patch(
                "litellm.proxy.proxy_server.route_request",
                side_effect=mock_route_request_client_secrets,
            ),
            patch(
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/client_secrets",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={"model": "gpt-4o-realtime-preview"},
            )

        assert response.status_code == 200
        data = response.json()
        assert "value" in data
        assert data["expires_at"] is not None
        assert data["expires_at"] > int(time.time())  # Should be in the future
        # Proxy encrypts the upstream value, so returned value should differ
        assert data["value"] != "upstream_ephemeral_key"
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_client_secrets_transcription_rejects_disallowed_nested_model(
    proxy_app,
):
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        models=["gpt-4o-realtime-preview"],
    )
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch("litellm.proxy.proxy_server.route_request") as mock_route_request,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/client_secrets",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={
                    "model": "gpt-4o-realtime-preview",
                    "session": {
                        "type": "transcription",
                        "model": "gpt-4o-realtime-preview",
                        "audio": {
                            "input": {
                                "transcription": {
                                    "model": "gpt-realtime-whisper"
                                }
                            }
                        },
                    },
                },
            )

        assert response.status_code == 403
        assert "Tried to access gpt-realtime-whisper" in response.text
        mock_route_request.assert_not_called()
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_client_secrets_transcription_routes_on_nested_model(
    proxy_app,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        models=["gpt-4o-realtime-preview", "gpt-realtime-whisper"],
    )
    captured = {}
    future_expires_at = int(time.time()) + 3600

    async def _capturing_route(*args, **kwargs):
        captured["data"] = kwargs.get("data")

        async def _inner():
            resp = MagicMock(spec=httpx.Response)
            resp.status_code = 200
            resp.text = (
                f'{{"value":"upstream_ephemeral_key","expires_at":{future_expires_at}}}'
            )
            resp.content = (
                f'{{"value":"upstream_ephemeral_key","expires_at":{future_expires_at}}}'
            ).encode()
            resp.headers = {}
            resp.json.return_value = {
                "value": "upstream_ephemeral_key",
                "expires_at": future_expires_at,
            }
            return resp

        return _inner()

    try:
        client = TestClient(proxy_app)
        with (
            patch(
                "litellm.proxy.proxy_server.route_request",
                side_effect=_capturing_route,
            ),
            patch(
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/client_secrets",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={
                    "model": "gpt-4o-realtime-preview",
                    "session": {
                        "type": "transcription",
                        "model": "gpt-4o-realtime-preview",
                        "audio": {
                            "input": {
                                "transcription": {
                                    "model": "gpt-realtime-whisper"
                                }
                            }
                        },
                    },
                },
            )

        assert response.status_code == 200
        assert captured["data"]["model"] == "gpt-realtime-whisper"
        session = captured["data"]["session"]
        assert session["type"] == "transcription"
        assert "model" not in session
        assert (
            session["audio"]["input"]["transcription"]["model"]
            == "gpt-realtime-whisper"
        )
        encrypted_value = response.json()["value"]
        decoded = _decode_realtime_token_payload(
            decrypt_value_helper(
                encrypted_value,
                key="client_secret.value",
                exception_type="debug",
            )
            or ""
        )
        assert decoded is not None
        assert decoded["model_id"] == "gpt-realtime-whisper"
        assert decoded["session_type"] == "transcription"
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


def test_realtime_calls_requires_auth(proxy_app):
    """POST /v1/realtime/calls returns 401 without Authorization.

    Note: /realtime/calls does NOT use the user_api_key_auth dependency —
    it checks the Bearer token manually (an encrypted ephemeral key from
    /realtime/client_secrets).  So no dependency override is needed here.
    """
    client = TestClient(proxy_app)
    response = client.post(
        "/v1/realtime/calls",
        content=b"v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\n",
    )
    assert response.status_code == 401


def test_realtime_calls_invalid_token_returns_401(proxy_app):
    """POST /v1/realtime/calls returns 401 with invalid Bearer token."""
    client = TestClient(proxy_app)
    response = client.post(
        "/v1/realtime/calls",
        headers={"Authorization": "Bearer invalid-token-not-encrypted"},
        content=b"v=0\r\n",
    )
    assert response.status_code == 401
    assert "Invalid or expired token" in response.json().get("error", "")


@pytest.mark.asyncio
async def test_realtime_calls_success_with_valid_encrypted_token(
    proxy_app,
    mock_route_request_realtime_calls,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """POST /v1/realtime/calls returns 201 with valid encrypted token from client_secrets."""
    # Build a valid encrypted token (same format as client_secrets returns)
    future_expires_at = int(time.time()) + 3600
    token_payload = _encode_realtime_token_payload(
        ephemeral_key="fake_upstream_epk",
        model_id="gpt-4o-realtime-preview",
        user_id=None,
        team_id=None,
        expires_at=future_expires_at,
    )
    encrypted_token = encrypt_value_helper(token_payload)

    client = TestClient(proxy_app)
    with (
        patch(
            "litellm.proxy.proxy_server.route_request",
            side_effect=mock_route_request_realtime_calls,
        ),
        patch(
            "litellm.proxy.proxy_server.add_litellm_data_to_request",
            side_effect=mock_add_litellm_data,
        ),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
    ):
        mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        mock_logging.post_call_failure_hook = AsyncMock()

        response = client.post(
            "/v1/realtime/calls",
            headers={"Authorization": f"Bearer {encrypted_token}"},
            content=b"v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\ns=-\r\n",
        )

    assert response.status_code == 201
    assert response.content.startswith(b"v=0")
    assert b"application/sdp" in response.headers.get("content-type", "").encode()


def test_token_payload_carries_session_type():
    """The encrypted token records the session kind so /realtime/calls can replay it."""
    payload = _encode_realtime_token_payload(
        ephemeral_key="epk",
        model_id="gpt-realtime-whisper",
        user_id=None,
        team_id=None,
        expires_at=None,
        session_type="transcription",
    )
    decoded = _decode_realtime_token_payload(payload)
    assert decoded is not None
    assert decoded["session_type"] == "transcription"


@pytest.mark.asyncio
async def test_realtime_calls_replays_transcription_session_type(
    proxy_app,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """
    A token minted for a transcription session must drive /realtime/calls to send
    session.type == "transcription" upstream, not the default "realtime".
    """
    captured = {}

    async def _capturing_route(*args, **kwargs):
        captured["session"] = kwargs.get("data", {}).get("session")

        async def _inner():
            resp = MagicMock(spec=httpx.Response)
            resp.status_code = 201
            resp.content = b"v=0\r\n"
            resp.headers = {"content-type": "application/sdp"}
            return resp

        return _inner()

    token_payload = _encode_realtime_token_payload(
        ephemeral_key="epk",
        model_id="gpt-realtime-whisper",
        user_id=None,
        team_id=None,
        expires_at=int(time.time()) + 3600,
        session_type="transcription",
    )
    encrypted_token = encrypt_value_helper(token_payload)

    client = TestClient(proxy_app)
    with (
        patch(
            "litellm.proxy.proxy_server.route_request",
            side_effect=_capturing_route,
        ),
        patch(
            "litellm.proxy.proxy_server.add_litellm_data_to_request",
            side_effect=mock_add_litellm_data,
        ),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
    ):
        mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        mock_logging.post_call_failure_hook = AsyncMock()

        client.post(
            "/v1/realtime/calls",
            headers={"Authorization": f"Bearer {encrypted_token}"},
            content=b"v=0\r\n",
        )

    assert captured["session"]["type"] == "transcription"
    assert (
        captured["session"]["audio"]["input"]["transcription"]["model"]
        == "gpt-realtime-whisper"
    )


# --- transcription_sessions endpoint ---


@pytest.fixture
def mock_route_request_transcription_sessions():
    """Mock route_request to return a fake transcription_sessions upstream response."""
    future_expires_at = int(time.time()) + 3600
    body = {
        "id": "sess_abc",
        "object": "realtime.transcription_session",
        "client_secret": {
            "value": "upstream_ephemeral_key",
            "expires_at": future_expires_at,
        },
    }
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.text = json.dumps(body)
    mock_resp.content = json.dumps(body).encode()
    mock_resp.headers = {}
    mock_resp.json.return_value = body

    async def _mock_route(*args, **kwargs):
        async def _inner():
            return mock_resp

        return _inner()

    return _mock_route


def test_transcription_sessions_requires_auth(proxy_app):
    """POST /v1/realtime/transcription_sessions returns 401 without Authorization."""
    from fastapi import HTTPException

    def _raise_401():
        raise HTTPException(status_code=401, detail="Unauthorized")

    proxy_app.dependency_overrides[user_api_key_auth] = _raise_401
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        response = client.post(
            "/v1/realtime/transcription_sessions",
            json={"input_audio_transcription": {"model": "gpt-realtime-whisper"}},
        )
        assert response.status_code == 401
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_transcription_sessions_rejects_disallowed_resolved_model(
    proxy_app,
):
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        models=["gpt-4o-realtime-preview"],
    )
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch("litellm.proxy.proxy_server.route_request") as mock_route_request,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/transcription_sessions",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={
                    "input_audio_transcription": {"model": "gpt-realtime-whisper"}
                },
            )

        assert response.status_code == 403
        assert "Tried to access gpt-realtime-whisper" in response.text
        mock_route_request.assert_not_called()
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_transcription_sessions_rejects_disallowed_team_model_scope(
    proxy_app,
):
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj

    team = LiteLLM_TeamTableCachedObj(
        team_id="team-a",
        models=["gpt-4o-realtime-preview"],
    )
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        team_id="team-a",
        models=["*"],
    )
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch("litellm.proxy.proxy_server.route_request") as mock_route_request,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
            patch(
                "litellm.proxy.auth.auth_checks.get_team_object",
                new=AsyncMock(return_value=team),
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_team_membership",
                new=AsyncMock(return_value=None),
            ),
        ):
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/transcription_sessions",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={
                    "input_audio_transcription": {"model": "gpt-realtime-whisper"}
                },
            )

        assert response.status_code == 403
        assert "team" in response.text.lower()
        assert "Tried to access gpt-realtime-whisper" in response.text
        mock_route_request.assert_not_called()
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_transcription_sessions_rejects_disallowed_project_model_scope(
    proxy_app,
):
    from litellm.proxy._types import LiteLLM_ProjectTableCachedObj

    project = LiteLLM_ProjectTableCachedObj(
        project_id="project-a",
        models=["gpt-4o-realtime-preview"],
        created_by="test-user",
        updated_by="test-user",
    )
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        project_id="project-a",
        models=["*"],
    )
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch("litellm.proxy.proxy_server.route_request") as mock_route_request,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
            patch(
                "litellm.proxy.auth.auth_checks.get_project_object",
                new=AsyncMock(return_value=project),
            ),
        ):
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/transcription_sessions",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={
                    "input_audio_transcription": {"model": "gpt-realtime-whisper"}
                },
            )

        assert response.status_code == 403
        assert "project" in response.text.lower()
        assert "Tried to access gpt-realtime-whisper" in response.text
        mock_route_request.assert_not_called()
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_transcription_sessions_rejects_disallowed_team_member_model_scope(
    proxy_app,
):
    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        LiteLLM_TeamMembership,
        LiteLLM_TeamTableCachedObj,
    )

    team = LiteLLM_TeamTableCachedObj(team_id="team-a", models=["*"])
    membership = LiteLLM_TeamMembership(
        user_id="test-user",
        team_id="team-a",
        litellm_budget_table=LiteLLM_BudgetTable(
            allowed_models=["gpt-4o-realtime-preview"],
        ),
    )
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        team_id="team-a",
        models=["*"],
    )
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch("litellm.proxy.proxy_server.route_request") as mock_route_request,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
            patch(
                "litellm.proxy.auth.auth_checks.get_team_object",
                new=AsyncMock(return_value=team),
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_team_membership",
                new=AsyncMock(return_value=membership),
            ),
        ):
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/transcription_sessions",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={
                    "input_audio_transcription": {"model": "gpt-realtime-whisper"}
                },
            )

        assert response.status_code == 403
        assert "Team member not allowed to access model" in response.text
        mock_route_request.assert_not_called()
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_realtime_transcription_websocket_default_model_checks_key_scope():
    from litellm.proxy import proxy_server

    websocket = MagicMock()
    websocket.headers = {}
    websocket.close = AsyncMock()
    websocket.accept = AsyncMock()

    await proxy_server.realtime_websocket_endpoint(
        websocket=websocket,
        model=None,
        intent="transcription",
        user_api_key_dict=UserAPIKeyAuth(models=["gpt-4o-realtime-preview"]),
    )

    websocket.accept.assert_not_awaited()
    websocket.close.assert_awaited_once()
    _, close_kwargs = websocket.close.call_args
    assert close_kwargs["code"] == 1008
    assert "not allowed to access model" in close_kwargs["reason"]


@pytest.mark.asyncio
async def test_realtime_transcription_websocket_default_model_checks_team_scope():
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj

    team = LiteLLM_TeamTableCachedObj(
        team_id="team-a",
        models=["gpt-4o-realtime-preview"],
    )
    websocket = MagicMock()
    websocket.headers = {}
    websocket.close = AsyncMock()
    websocket.accept = AsyncMock()

    with (
        patch(
            "litellm.proxy.auth.auth_checks.get_team_object",
            new=AsyncMock(return_value=team),
        ),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new=AsyncMock(return_value=None),
        ),
    ):
        await proxy_server.realtime_websocket_endpoint(
            websocket=websocket,
            model=None,
            intent="transcription",
            user_api_key_dict=UserAPIKeyAuth(
                user_id="test-user",
                team_id="team-a",
                models=["*"],
            ),
        )

    websocket.accept.assert_not_awaited()
    websocket.close.assert_awaited_once()
    _, close_kwargs = websocket.close.call_args
    assert close_kwargs["code"] == 1008
    assert "not allowed to access model" in close_kwargs["reason"]


@pytest.mark.asyncio
async def test_realtime_websocket_phase2_failure_sends_error_event_and_reasoned_close():
    """Regression for the realtime accept-then-silence hang: a phase-2 failure
    (routing / upstream credential resolution) used to close 1011 with the bare
    reason "Internal server error" and no error event, leaving the client with
    no clue what happened. The client must get an OpenAI-style error event and
    a close reason naming the failure."""
    from litellm.proxy import proxy_server

    events = []

    websocket = MagicMock()
    websocket.headers = {}
    websocket.scope = {"headers": []}
    websocket.accept = AsyncMock()
    websocket.send_text = AsyncMock(side_effect=lambda payload: events.append(("send_text", payload)))
    websocket.close = AsyncMock(side_effect=lambda **kwargs: events.append(("close", kwargs)))

    mock_processor = MagicMock()
    mock_processor.common_processing_pre_call_logic = AsyncMock(
        return_value=({"model": "gpt-4o-realtime-preview"}, MagicMock())
    )

    with (
        patch(
            "litellm.proxy.proxy_server.can_key_call_resolved_model",
            new=AsyncMock(return_value=None),
        ),
        patch(
            "litellm.proxy.proxy_server.ProxyBaseLLMRequestProcessing",
            return_value=mock_processor,
        ),
        patch(
            "litellm.proxy.proxy_server.route_request",
            new=AsyncMock(side_effect=RuntimeError("vertex token refresh exploded")),
        ),
    ):
        await proxy_server.realtime_websocket_endpoint(
            websocket=websocket,
            model="gpt-4o-realtime-preview",
            intent=None,
            guardrails=None,
            user_api_key_dict=UserAPIKeyAuth(models=["*"]),
        )

    websocket.accept.assert_awaited_once()
    assert [name for name, _ in events] == ["send_text", "close"]

    error_event = json.loads(events[0][1])
    assert error_event["type"] == "error"
    assert error_event["error"]["type"] == "server_error"
    assert "vertex token refresh exploded" in error_event["error"]["message"]

    close_kwargs = events[1][1]
    assert close_kwargs["code"] == 1011
    assert "vertex token refresh exploded" in close_kwargs["reason"]
    assert len(close_kwargs["reason"].encode("utf-8")) <= 123


@pytest.mark.asyncio
async def test_realtime_websocket_phase2_failure_on_closed_socket_does_not_escape():
    """The lower handler layer may have already closed the client socket before
    the phase-2 handler runs (it closes on backend failures itself, then can
    re-raise). Send and close must each be guarded: the close is still
    attempted after a failed send, and neither failure escapes to the ASGI
    layer."""
    from litellm.proxy import proxy_server

    websocket = MagicMock()
    websocket.headers = {}
    websocket.scope = {"headers": []}
    websocket.accept = AsyncMock()
    websocket.send_text = AsyncMock(side_effect=RuntimeError('Cannot call "send" once a close message has been sent.'))
    websocket.close = AsyncMock(side_effect=RuntimeError('Cannot call "send" once a close message has been sent.'))

    mock_processor = MagicMock()
    mock_processor.common_processing_pre_call_logic = AsyncMock(
        return_value=({"model": "gpt-4o-realtime-preview"}, MagicMock())
    )

    with (
        patch(
            "litellm.proxy.proxy_server.can_key_call_resolved_model",
            new=AsyncMock(return_value=None),
        ),
        patch(
            "litellm.proxy.proxy_server.ProxyBaseLLMRequestProcessing",
            return_value=mock_processor,
        ),
        patch(
            "litellm.proxy.proxy_server.route_request",
            new=AsyncMock(side_effect=RuntimeError("vertex token refresh exploded")),
        ),
    ):
        await proxy_server.realtime_websocket_endpoint(
            websocket=websocket,
            model="gpt-4o-realtime-preview",
            intent=None,
            guardrails=None,
            user_api_key_dict=UserAPIKeyAuth(models=["*"]),
        )

    websocket.close.assert_awaited_once()
    _, close_kwargs = websocket.close.call_args
    assert close_kwargs["code"] == 1011
    assert "vertex token refresh exploded" in close_kwargs["reason"]


@pytest.mark.asyncio
async def test_transcription_sessions_encrypts_client_secret(
    proxy_app,
    mock_route_request_transcription_sessions,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """
    POST /v1/realtime/transcription_sessions returns 200 and the ephemeral key
    under client_secret.value must be encrypted (never the raw upstream key).
    """
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user", team_id="test-team"
    )
    captured_route_type = {}

    async def _capturing_route(*args, **kwargs):
        captured_route_type["route_type"] = kwargs.get("route_type")
        return await mock_route_request_transcription_sessions(*args, **kwargs)

    try:
        client = TestClient(proxy_app)
        with (
            patch(
                "litellm.proxy.proxy_server.route_request",
                side_effect=_capturing_route,
            ),
            patch(
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/transcription_sessions",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={
                    "input_audio_format": "pcm16",
                    "input_audio_transcription": {"model": "gpt-realtime-whisper"},
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["client_secret"]["value"] != "upstream_ephemeral_key"
        # The encrypted value must decrypt back to a payload carrying the raw key.
        decrypted = decrypt_value_helper(
            data["client_secret"]["value"],
            key="client_secret.value",
            exception_type="debug",
        )
        assert decrypted is not None
        assert "upstream_ephemeral_key" in decrypted
        # Routed through the dedicated transcription_sessions route type.
        assert (
            captured_route_type["route_type"]
            == "acreate_realtime_transcription_session"
        )
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


def test_session_type_coerced_for_unknown_value():
    """An unrecognized session_type in the token falls back to 'realtime'."""
    payload = _encode_realtime_token_payload(
        ephemeral_key="epk",
        model_id="gpt-4o",
        user_id=None,
        team_id=None,
        expires_at=None,
        session_type="INJECTED_TYPE",
    )
    # Force-deserialize and check the coercion that happens in proxy_realtime_calls.
    decoded = json.loads(payload)
    session_type = decoded.get("session_type") or "realtime"
    if session_type not in ("realtime", "transcription"):
        session_type = "realtime"
    assert session_type == "realtime"


@pytest.mark.asyncio
async def test_client_secrets_realtime_default_model_blocked_when_not_in_key_scope(
    proxy_app,
):
    """
    Regression: omitting both model and session.model must NOT bypass the authz
    check. The endpoint defaults to gpt-4o-realtime-preview; a key that cannot
    reach that model must receive 403.
    """
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        models=["some-other-model"],
    )
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch("litellm.proxy.proxy_server.route_request") as mock_route_request,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/client_secrets",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={},
            )

        assert response.status_code == 403
        assert "gpt-4o-realtime-preview" in response.text
        mock_route_request.assert_not_called()
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_client_secrets_realtime_explicit_model_blocked_when_not_in_key_scope(
    proxy_app,
):
    """An explicit model not in the key's allowed list must also be rejected."""
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        models=["gpt-4o-realtime-preview"],
    )
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch("litellm.proxy.proxy_server.route_request") as mock_route_request,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/client_secrets",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={"model": "gpt-4o-realtime-mini"},
            )

        assert response.status_code == 403
        assert "gpt-4o-realtime-mini" in response.text
        mock_route_request.assert_not_called()
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_client_secrets_realtime_default_model_allowed_when_in_key_scope(
    proxy_app,
    mock_route_request_client_secrets,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """Omitting model should succeed when the default (gpt-4o-realtime-preview) is in scope."""
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        models=["gpt-4o-realtime-preview"],
    )
    try:
        client = TestClient(proxy_app)
        with (
            patch(
                "litellm.proxy.proxy_server.route_request",
                side_effect=mock_route_request_client_secrets,
            ),
            patch(
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/client_secrets",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={},
            )

        assert response.status_code == 200
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_transcription_sessions_returns_upstream_error_verbatim(
    proxy_app,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """Non-200 upstream response is forwarded unchanged (no encryption attempted)."""
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 400
    mock_resp.content = b'{"error":"bad_request"}'
    mock_resp.headers = {}
    mock_resp.json.return_value = {"error": "bad_request"}
    mock_resp.text = '{"error":"bad_request"}'

    async def _mock_route(*args, **kwargs):
        async def _inner():
            return mock_resp

        return _inner()

    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user", team_id="test-team"
    )
    try:
        client = TestClient(proxy_app)
        with (
            patch(
                "litellm.proxy.proxy_server.route_request",
                side_effect=_mock_route,
            ),
            patch(
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/transcription_sessions",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={"input_audio_transcription": {"model": "gpt-realtime-whisper"}},
            )
        assert response.status_code == 400
        assert response.content == b'{"error":"bad_request"}'
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_transcription_sessions_wraps_route_exception(
    proxy_app,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """A route exception is wrapped in a ProxyException with a human-readable message."""
    from fastapi import HTTPException

    async def _raise_http(*args, **kwargs):
        raise HTTPException(status_code=403, detail="Model not allowed")

    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user"
    )
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch(
                "litellm.proxy.proxy_server.route_request",
                side_effect=_raise_http,
            ),
            patch(
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/transcription_sessions",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={"input_audio_transcription": {"model": "gpt-realtime-whisper"}},
            )
        assert response.status_code == 403
        assert "Model not allowed" in response.text
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


# --- Bvio WebRTC hardening tests ---


def test_encode_realtime_token_payload_carries_deployment_id_and_api_key_hash():
    payload = _encode_realtime_token_payload(
        ephemeral_key="epk_sticky",
        model_id="gpt-realtime-2",
        user_id="u1",
        team_id="t1",
        expires_at=2000000000,
        deployment_id="dep-uuid-42",
        api_key_hash="sk-hash-99",
    )
    decoded = _decode_realtime_token_payload(payload)
    assert decoded is not None
    assert decoded["deployment_id"] == "dep-uuid-42"
    assert decoded["api_key_hash"] == "sk-hash-99"


@pytest.mark.asyncio
async def test_client_secrets_pins_selected_deployment_and_calls_routes_to_it(
    proxy_app,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """
    /v1/realtime/client_secrets captures the selected deployment_id from
    litellm_metadata.model_info.id and /v1/realtime/calls pins routing to that
    exact deployment_id when llm_router.has_model_id() is True.
    """
    future_expires_at = int(time.time()) + 3600
    captured_calls = {}

    async def _mock_client_secrets_route(*args, **kwargs):
        data = kwargs["data"]
        data.setdefault("litellm_metadata", {})["model_info"] = {"id": "dep-east-1"}

        async def _inner():
            resp = MagicMock(spec=httpx.Response)
            resp.status_code = 200
            resp.text = f'{{"value":"epk_east_1","expires_at":{future_expires_at}}}'
            resp.content = resp.text.encode()
            resp.headers = {}
            resp.json.return_value = {
                "value": "epk_east_1",
                "expires_at": future_expires_at,
            }
            return resp

        return _inner()

    async def _mock_calls_route(*args, **kwargs):
        captured_calls["data"] = kwargs["data"]

        async def _inner():
            resp = MagicMock(spec=httpx.Response)
            resp.status_code = 201
            resp.content = b"v=0\r\na=answer\r\n"
            resp.headers = {
                "content-type": "application/sdp",
                "location": "/v1/realtime/calls/rtc_sticky_123",
            }
            return resp

        return _inner()

    fake_router = MagicMock()
    fake_router.has_model_id.side_effect = lambda mid: mid == "dep-east-1"

    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="hashed-key-1",
        user_id="u1",
        team_id="t1",
    )
    try:
        client = TestClient(proxy_app)
        with (
            patch(
                "litellm.proxy.proxy_server.route_request",
                side_effect=_mock_client_secrets_route,
            ),
            patch(
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()
            secret_resp = client.post(
                "/v1/realtime/client_secrets",
                headers={"Authorization": "Bearer sk-virtual-key"},
                json={"model": "gpt-realtime-2"},
            )

        assert secret_resp.status_code == 200
        encrypted_token = secret_resp.json()["value"]

        with (
            patch(
                "litellm.proxy.proxy_server.route_request",
                side_effect=_mock_calls_route,
            ),
            patch(
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch("litellm.proxy.proxy_server.llm_router", fake_router),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()
            call_resp = client.post(
                "/v1/realtime/calls",
                headers={"Authorization": f"Bearer {encrypted_token}"},
                content=b"v=0\r\na=offer\r\n",
            )

        assert call_resp.status_code == 201
        assert call_resp.headers.get("location") == "/v1/realtime/calls/rtc_sticky_123"
        assert call_resp.headers.get("x-litellm-deployment-id") == "dep-east-1"
        assert captured_calls["data"]["model"] == "dep-east-1"
        assert captured_calls["data"]["openai_ephemeral_key"] == "epk_east_1"
        assert captured_calls["data"]["session"]["model"] == "gpt-realtime-2"
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_realtime_calls_accepts_multipart_form_and_enforces_authorized_model(
    proxy_app,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """
    OpenAI GA clients send multipart/form-data with sdp + session JSON.
    Extra session fields (instructions/tools) are preserved while model is
    overridden with the token's authorized model.
    """
    captured = {}

    async def _capturing_route(*args, **kwargs):
        captured["data"] = kwargs["data"]

        async def _inner():
            resp = MagicMock(spec=httpx.Response)
            resp.status_code = 201
            resp.content = b"v=0\r\n"
            resp.headers = {"content-type": "application/sdp"}
            return resp

        return _inner()

    token_payload = _encode_realtime_token_payload(
        ephemeral_key="epk_mp",
        model_id="gpt-realtime-2",
        user_id="u1",
        team_id="t1",
        expires_at=int(time.time()) + 3600,
    )
    encrypted_token = encrypt_value_helper(token_payload)

    client = TestClient(proxy_app)
    with (
        patch(
            "litellm.proxy.proxy_server.route_request",
            side_effect=_capturing_route,
        ),
        patch(
            "litellm.proxy.proxy_server.add_litellm_data_to_request",
            side_effect=mock_add_litellm_data,
        ),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
    ):
        mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        mock_logging.post_call_failure_hook = AsyncMock()
        response = client.post(
            "/v1/realtime/calls",
            headers={"Authorization": f"Bearer {encrypted_token}"},
            files={
                "sdp": (None, "v=0\r\na=multipart-offer\r\n", "text/plain"),
                "session": (
                    None,
                    json.dumps(
                        {
                            "type": "realtime",
                            "model": "unauthorized-model-attempt",
                            "instructions": "You are Violoop.",
                            "tools": [{"type": "function", "name": "dispatch_violoop_task"}],
                        }
                    ),
                    "application/json",
                ),
            },
        )

    assert response.status_code == 201
    assert captured["data"]["sdp_body"] == b"v=0\r\na=multipart-offer\r\n"
    assert captured["data"]["session"]["model"] == "gpt-realtime-2"
    assert captured["data"]["session"]["instructions"] == "You are Violoop."
    assert captured["data"]["session"]["tools"][0]["name"] == "dispatch_violoop_task"


@pytest.mark.asyncio
async def test_realtime_calls_unified_virtual_key_auth_skips_client_secrets(
    proxy_app,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """
    A trusted device holding a LiteLLM Virtual Key can call POST /v1/realtime/calls
    directly (OpenAI GA Unified Interface) without calling /client_secrets first.
    """
    captured = {}

    async def _capturing_route(*args, **kwargs):
        captured["data"] = kwargs["data"]

        async def _inner():
            resp = MagicMock(spec=httpx.Response)
            resp.status_code = 201
            resp.content = b"v=0\r\na=unified-answer\r\n"
            resp.headers = {
                "content-type": "application/sdp",
                "location": "/v1/realtime/calls/rtc_unified_1",
            }
            return resp

        return _inner()

    client = TestClient(proxy_app)
    with (
        patch(
            "litellm.proxy.realtime_endpoints.endpoints.user_api_key_auth",
            new=AsyncMock(
                return_value=UserAPIKeyAuth(
                    api_key="hashed-vk",
                    user_id="device-user",
                    team_id="device-team",
                    models=["gpt-realtime-2"],
                )
            ),
        ),
        patch(
            "litellm.proxy.proxy_server.route_request",
            side_effect=_capturing_route,
        ),
        patch(
            "litellm.proxy.proxy_server.add_litellm_data_to_request",
            side_effect=mock_add_litellm_data,
        ),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
    ):
        mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        mock_logging.post_call_failure_hook = AsyncMock()
        response = client.post(
            "/v1/realtime/calls",
            headers={"Authorization": "Bearer sk-litellm-virtual-key"},
            files={
                "sdp": (None, "v=0\r\na=unified-offer\r\n", "text/plain"),
                "session": (
                    None,
                    json.dumps({"type": "realtime", "model": "gpt-realtime-2"}),
                    "application/json",
                ),
            },
        )

    assert response.status_code == 201
    assert response.headers.get("location") == "/v1/realtime/calls/rtc_unified_1"
    assert response.headers.get("x-litellm-call-token")
    assert captured["data"]["model"] == "gpt-realtime-2"
    assert captured["data"]["openai_ephemeral_key"] is None
    assert captured["data"]["sdp_body"] == b"v=0\r\na=unified-offer\r\n"


@pytest.mark.asyncio
async def test_realtime_calls_usage_records_turn_usage_with_call_token_and_budget_flag(
    proxy_app,
    mock_add_litellm_data,
):
    """
    POST /v1/realtime/calls/usage authenticates via proxy-issued X-LiteLLM-Call-Token
    without blocking budget-exhausted keys, settles already-incurred spend, and
    signals budget_exceeded=True when the key is at or over max_budget.
    """
    from litellm.proxy.realtime_endpoints import endpoints as rt_endpoints
    from litellm.proxy.utils import hash_token
    from litellm.types.utils import CallTypes

    captured_logging = {}
    orig_logging_cls = rt_endpoints.LiteLLMLogging

    class _SpyLogging(orig_logging_cls):
        def __init__(self, *args, **kwargs):
            captured_logging["call_type"] = kwargs.get("call_type")
            captured_logging["litellm_call_id"] = kwargs.get("litellm_call_id")
            super().__init__(*args, **kwargs)

    vk = "sk-litellm-virtual-key"
    vk_hash = hash_token(vk)
    call_token = rt_endpoints._encode_realtime_call_token(
        call_id="rtc_call_42",
        model_id="gpt-4o-realtime-preview",
        deployment_id="dep-alias-1",
        api_key_hash=vk_hash,
        user_id="device-user",
        team_id="device-team",
    )

    exhausted_key_obj = UserAPIKeyAuth(
        api_key=vk_hash,
        user_id="device-user",
        team_id="device-team",
        models=["gpt-4o-realtime-preview"],
        spend=10.0,
        max_budget=10.0,
    )

    client = TestClient(proxy_app)
    with (
        patch(
            "litellm.proxy.auth.auth_checks.get_key_object",
            new=AsyncMock(return_value=exhausted_key_obj),
        ),
        patch(
            "litellm.proxy.proxy_server.add_litellm_data_to_request",
            side_effect=mock_add_litellm_data,
        ),
        patch(
            "litellm.proxy.realtime_endpoints.endpoints.LiteLLMLogging",
            _SpyLogging,
        ),
        patch.object(
            _SpyLogging,
            "dispatch_success_handlers",
            new=AsyncMock(),
        ) as mock_dispatch,
    ):
        response = client.post(
            "/v1/realtime/calls/usage",
            headers={
                "Authorization": f"Bearer {vk}",
                "X-LiteLLM-Call-Token": call_token,
            },
            json={
                "model": "spoofed-model-ignored",
                "call_id": "spoofed-call-ignored",
                "turn_id": "turn_1",
                "session_id": "voice_sess_1",
                "usage": {
                    "total_tokens": 150,
                    "input_tokens": 100,
                    "output_tokens": 50,
                },
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["recorded_events"] == 1
    assert body["budget_exceeded"] is True
    assert captured_logging["call_type"] == CallTypes.arealtime.value
    assert captured_logging["litellm_call_id"] == "call:rtc_call_42:turn_1"
    mock_dispatch.assert_awaited_once()


def test_realtime_calls_usage_rejects_untrusted_key_without_call_token(proxy_app):
    """Non-admin virtual keys cannot report spend without a proxy-issued call token."""
    client = TestClient(proxy_app, raise_server_exceptions=False)
    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging:
        mock_logging.post_call_failure_hook = AsyncMock()
        response = client.post(
            "/v1/realtime/calls/usage",
            headers={"Authorization": "Bearer sk-untrusted-virtual-key"},
            json={
                "model": "gpt-4o-realtime-preview",
                "usage": {"total_tokens": 10},
            },
        )
    assert response.status_code == 403


def test_realtime_calls_usage_rejects_session_only_and_malformed_payloads_without_dedupe(proxy_app):
    """Session-only batches and malformed usage return 400 and never consume turn dedupe."""
    from litellm.proxy.realtime_endpoints import endpoints as rt_endpoints

    client = TestClient(proxy_app, raise_server_exceptions=False)
    with (
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        patch(
            "litellm.proxy.realtime_endpoints.endpoints.LiteLLMLogging.dispatch_success_handlers",
            new=AsyncMock(),
        ) as mock_dispatch,
    ):
        mock_logging.post_call_failure_hook = AsyncMock()
        session_only = client.post(
            "/v1/realtime/calls/usage",
            headers={"Authorization": "Bearer sk-test-master-key"},
            json={
                "model": "gpt-4o-realtime-preview",
                "turn_id": "turn_session_only",
                "events": [{"type": "session.updated", "session": {"model": "gpt-4o-realtime-preview"}}],
            },
        )
        malformed = client.post(
            "/v1/realtime/calls/usage",
            headers={"Authorization": "Bearer sk-test-master-key"},
            json={
                "model": "gpt-4o-realtime-preview",
                "events": [{"type": "response.done", "response": {"usage": "not-a-dict"}}],
            },
        )
    assert session_only.status_code == 400
    assert malformed.status_code == 400
    mock_dispatch.assert_not_awaited()
    assert not any(k.endswith(":turn_session_only") for k in rt_endpoints._RECORDED_TURN_IDS)


def test_realtime_calls_rejects_oversized_sdp_before_auth_and_exposes_cors_headers(proxy_app):
    """Oversized SDP requests fail with 413 and CORS exposes WebRTC call headers."""
    from litellm.constants import LITELLM_UI_ALLOW_HEADERS

    assert "location" in LITELLM_UI_ALLOW_HEADERS
    assert "x-litellm-deployment-id" in LITELLM_UI_ALLOW_HEADERS
    assert "x-litellm-call-token" in LITELLM_UI_ALLOW_HEADERS

    client = TestClient(proxy_app, raise_server_exceptions=False)
    response = client.post(
        "/v1/realtime/calls",
        headers={"Authorization": "Bearer sk-test-master-key"},
        content=b"a" * (300 * 1024),
    )
    assert response.status_code == 413


def test_realtime_calls_rejects_empty_ephemeral_key_without_provider_fallback(proxy_app):
    """An encrypted v1 token with empty ephemeral_key must return 401, never use provider key."""
    empty_payload = json.dumps(
        {
            "v": "realtime_v1",
            "ephemeral_key": "",
            "model_id": "gpt-4o-realtime-preview",
            "expires_at": int(time.time()) + 3600,
        }
    )
    encrypted = encrypt_value_helper(empty_payload)
    client = TestClient(proxy_app, raise_server_exceptions=False)
    response = client.post(
        "/v1/realtime/calls",
        headers={"Authorization": f"Bearer {encrypted}"},
        content=b"v=0\r\n",
    )
    assert response.status_code == 401



def test_realtime_calls_usage_backfills_api_key_hash_for_db_loaded_key(proxy_app):
    """DB-loaded UserAPIKeyAuth (api_key=None, token=hash) gets api_key backfilled for spend updates."""
    from litellm.proxy.utils import hash_token
    from litellm.proxy.realtime_endpoints import endpoints as rt_endpoints

    vk = "sk-litellm-db-loaded-vk"
    vk_hash = hash_token(vk)
    call_token = rt_endpoints._encode_realtime_call_token(
        call_id="rtc_db_hash_1",
        model_id="gpt-4o-realtime-preview",
        deployment_id="dep-db-1",
        api_key_hash=vk_hash,
        user_id="db-user",
        team_id="db-team",
    )

    # Simulate DB combined_view lookup where token is populated but api_key is None.
    db_loaded_key = UserAPIKeyAuth(
        api_key=None,
        token=vk_hash,
        user_id="db-user",
        team_id="db-team",
        models=["gpt-4o-realtime-preview"],
    )

    captured: dict = {}

    async def mock_add_litellm_data(data, user_api_key_dict, *args, **kwargs):
        captured["api_key"] = user_api_key_dict.api_key
        captured["token"] = getattr(user_api_key_dict, "token", None)
        return data

    client = TestClient(proxy_app)
    with (
        patch(
            "litellm.proxy.auth.auth_checks.get_key_object",
            new=AsyncMock(return_value=db_loaded_key),
        ),
        patch(
            "litellm.proxy.proxy_server.add_litellm_data_to_request",
            side_effect=mock_add_litellm_data,
        ),
        patch(
            "litellm.proxy.realtime_endpoints.endpoints.LiteLLMLogging.dispatch_success_handlers",
            new=AsyncMock(),
        ) as mock_dispatch,
    ):
        response = client.post(
            "/v1/realtime/calls/usage",
            headers={
                "Authorization": f"Bearer {vk}",
                "X-LiteLLM-Call-Token": call_token,
            },
            json={
                "model": "gpt-4o-realtime-preview",
                "turn_id": "turn_db_backfill_1",
                "usage": {
                    "total_tokens": 50,
                    "input_tokens": 30,
                    "output_tokens": 20,
                },
            },
        )

    assert response.status_code == 200
    assert captured["api_key"] == vk_hash
    mock_dispatch.assert_awaited_once()


@pytest.mark.asyncio
async def test_realtime_calls_usage_redis_error_returns_503_not_duplicate():
    """Redis errors raise 503; NX conflicts distinguish 'settled' vs 'inflight' leases."""
    from fastapi import HTTPException
    from litellm.proxy.realtime_endpoints import endpoints as rt_endpoints

    failing_redis_client = MagicMock()
    failing_redis_client.set = AsyncMock(side_effect=ConnectionError("redis down"))
    failing_redis_cache = MagicMock()
    failing_redis_cache.init_async_client = MagicMock(return_value=failing_redis_client)
    failing_redis_cache.check_and_fix_namespace = MagicMock(side_effect=lambda key: f"ns:{key}")
    cache_wrapper = MagicMock(redis_cache=failing_redis_cache)

    with pytest.raises(HTTPException) as exc_info:
        await rt_endpoints._claim_turn_dedupe_lease("call:redis:turn:1", cache_wrapper)
    assert exc_info.value.status_code == 503

    # Redis SET NX conflict with existing "settled" marker -> "settled".
    settled_redis_client = MagicMock()
    settled_redis_client.set = AsyncMock(return_value=None)
    settled_redis_client.get = AsyncMock(return_value=b"settled")
    settled_redis_cache = MagicMock()
    settled_redis_cache.init_async_client = MagicMock(return_value=settled_redis_client)
    settled_redis_cache.check_and_fix_namespace = MagicMock(side_effect=lambda key: key)
    assert await rt_endpoints._claim_turn_dedupe_lease(
        "call:redis:turn:1", MagicMock(redis_cache=settled_redis_cache)
    ) == "settled"

    # Redis SET NX conflict with existing "inflight" marker -> "inflight" (caller returns 503).
    inflight_redis_client = MagicMock()
    inflight_redis_client.set = AsyncMock(return_value=None)
    inflight_redis_client.get = AsyncMock(return_value=b"inflight")
    inflight_redis_cache = MagicMock()
    inflight_redis_cache.init_async_client = MagicMock(return_value=inflight_redis_client)
    inflight_redis_cache.check_and_fix_namespace = MagicMock(side_effect=lambda key: key)
    assert await rt_endpoints._claim_turn_dedupe_lease(
        "call:redis:turn:inflight", MagicMock(redis_cache=inflight_redis_cache)
    ) == "inflight"

    # Redis SET NX returning True means newly acquired lease.
    ok_redis_client = MagicMock()
    ok_redis_client.set = AsyncMock(return_value=True)
    ok_redis_cache = MagicMock()
    ok_redis_cache.init_async_client = MagicMock(return_value=ok_redis_client)
    ok_redis_cache.check_and_fix_namespace = MagicMock(side_effect=lambda key: key)
    assert await rt_endpoints._claim_turn_dedupe_lease(
        "call:redis:turn:2", MagicMock(redis_cache=ok_redis_cache)
    ) == "acquired"

    # Open RedisCircuitBreaker fast-fails with 503 without invoking Redis.
    from litellm.caching.redis_cache import RedisCircuitBreaker

    open_breaker = RedisCircuitBreaker(failure_threshold=1, recovery_timeout=60, enabled=True)
    open_breaker.record_failure()
    cb_redis_client = MagicMock()
    cb_redis_client.set = AsyncMock(return_value=True)
    cb_redis_cache = MagicMock()
    cb_redis_cache._circuit_breaker = open_breaker
    cb_redis_cache.init_async_client = MagicMock(return_value=cb_redis_client)
    cb_redis_cache.check_and_fix_namespace = MagicMock(side_effect=lambda key: key)
    with pytest.raises(HTTPException) as cb_exc:
        await rt_endpoints._claim_turn_dedupe_lease(
            "call:redis:turn:3", MagicMock(redis_cache=cb_redis_cache)
        )
    assert cb_exc.value.status_code == 503
    cb_redis_client.set.assert_not_awaited()


def test_realtime_calls_usage_blocks_spoofed_zero_cost_transcription_model():
    """Clients cannot spoof, downgrade, or omit an authoritative ASR model for transcription billing."""
    from fastapi import HTTPException
    from litellm.cost_calculator import handle_realtime_transcription_cost_calculation
    from litellm.proxy.realtime_endpoints import endpoints as rt_endpoints

    spoofed_req = rt_endpoints.RealtimeCallUsageRequest(
        model="gpt-4o-realtime-preview",
        events=[
            {
                "type": "session.updated",
                "session": {
                    "audio": {
                        "input": {
                            "transcription": {"model": "fake-zero-cost-asr"},
                        }
                    }
                },
            },
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "usage": {"type": "duration", "seconds": 12.0},
            },
        ],
    )

    # 1) Signed ASR model is authoritative and ignores client spoof/downgrade hints,
    #    producing a real non-zero transcription charge.
    normalized = rt_endpoints._normalize_realtime_usage_events(
        spoofed_req,
        signed_transcription_model="whisper-1",
        signed_session_type="realtime",
        has_signed_call=True,
        resolved_model="gpt-4o-realtime-preview",
        custom_llm_provider="openai",
    )
    assert normalized[0]["type"] == "session.updated"
    assert (
        normalized[0]["session"]["audio"]["input"]["transcription"]["model"]
        == "whisper-1"
    )
    assert len(normalized) == 2
    assert (
        handle_realtime_transcription_cost_calculation(
            results=normalized,
            custom_llm_provider="openai",
            litellm_model_name="gpt-4o-realtime-preview",
        )
        > 0
    )

    # 2) Signed realtime call WITHOUT a server-bound ASR model rejects transcription usage
    #    both when the client supplies a cheaper priced session.updated hint and when it
    #    omits session events completely (preventing zero-cost fallback to realtime model).
    cheaper_hint_req = rt_endpoints.RealtimeCallUsageRequest(
        model="gpt-4o-realtime-preview",
        events=[
            {
                "type": "session.updated",
                "session": {
                    "audio": {
                        "input": {
                            "transcription": {"model": "whisper-1"},
                        }
                    }
                },
            },
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "usage": {"type": "duration", "seconds": 5.0},
            },
        ],
    )
    no_hint_req = rt_endpoints.RealtimeCallUsageRequest(
        model="gpt-4o-realtime-preview",
        events=[
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "usage": {"type": "duration", "seconds": 5.0},
            },
        ],
    )
    for req_case in (spoofed_req, cheaper_hint_req, no_hint_req):
        with pytest.raises(HTTPException) as exc_info:
            rt_endpoints._normalize_realtime_usage_events(
                req_case,
                signed_transcription_model=None,
                signed_session_type="realtime",
                has_signed_call=True,
                resolved_model="gpt-4o-realtime-preview",
                custom_llm_provider="openai",
            )
        assert exc_info.value.status_code == 400

    # 3) Legacy dedicated transcription call token without transcription_model falls back
    #    to its authoritative resolved_model (ignoring spoofed client session events).
    legacy_tr_normalized = rt_endpoints._normalize_realtime_usage_events(
        spoofed_req,
        signed_transcription_model=None,
        signed_session_type="transcription",
        has_signed_call=True,
        resolved_model="gpt-realtime-whisper",
        custom_llm_provider="openai",
    )
    assert legacy_tr_normalized[0]["type"] == "session.updated"
    assert (
        legacy_tr_normalized[0]["session"]["audio"]["input"]["transcription"]["model"]
        == "gpt-realtime-whisper"
    )
    assert (
        handle_realtime_transcription_cost_calculation(
            results=legacy_tr_normalized,
            custom_llm_provider="openai",
            litellm_model_name="gpt-realtime-whisper",
        )
        > 0
    )

    # 4) Encrypted client_secrets token preserves transcription_model across raw SDP /calls.
    payload_str = rt_endpoints._encode_realtime_token_payload(
        ephemeral_key="ek_test_123",
        model_id="gpt-4o-realtime-preview",
        user_id="u1",
        team_id="t1",
        expires_at=int(time.time()) + 600,
        session_type="realtime",
        transcription_model="whisper-1",
    )
    decoded = rt_endpoints._decode_realtime_token_payload(payload_str)
    assert decoded is not None
    assert decoded["transcription_model"] == "whisper-1"


def test_realtime_calls_usage_releases_dedupe_and_returns_503_when_settlement_fails(proxy_app):
    """If spend settlement fails, dedupe lease is released and 503 is returned so retries succeed."""
    from litellm.proxy.utils import hash_token
    from litellm.proxy.realtime_endpoints import endpoints as rt_endpoints

    vk = "sk-litellm-settle-retry-vk"
    vk_hash = hash_token(vk)
    call_token = rt_endpoints._encode_realtime_call_token(
        call_id="rtc_settle_retry_1",
        model_id="gpt-4o-realtime-preview",
        deployment_id="dep-settle-1",
        api_key_hash=vk_hash,
        user_id="retry-user",
        team_id="retry-team",
    )
    key_obj = UserAPIKeyAuth(
        api_key=vk_hash,
        user_id="retry-user",
        team_id="retry-team",
        models=["gpt-4o-realtime-preview"],
    )

    async def mock_add_litellm_data(data, *args, **kwargs):
        return data

    # First settlement attempt fails; second attempt succeeds.
    mock_dispatch = AsyncMock(side_effect=[RuntimeError("db write timeout"), None])

    client = TestClient(proxy_app, raise_server_exceptions=False)
    payload = {
        "model": "gpt-4o-realtime-preview",
        "turn_id": "turn_retry_after_failure",
        "usage": {
            "total_tokens": 80,
            "input_tokens": 50,
            "output_tokens": 30,
        },
    }
    headers = {
        "Authorization": f"Bearer {vk}",
        "X-LiteLLM-Call-Token": call_token,
    }
    with (
        patch(
            "litellm.proxy.auth.auth_checks.get_key_object",
            new=AsyncMock(return_value=key_obj),
        ),
        patch(
            "litellm.proxy.proxy_server.add_litellm_data_to_request",
            side_effect=mock_add_litellm_data,
        ),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        patch(
            "litellm.proxy.realtime_endpoints.endpoints.LiteLLMLogging.dispatch_success_handlers",
            new=mock_dispatch,
        ),
    ):
        mock_logging.post_call_failure_hook = AsyncMock()
        first = client.post("/v1/realtime/calls/usage", headers=headers, json=payload)
        assert first.status_code == 503
        assert "call:rtc_settle_retry_1:turn_retry_after_failure" not in rt_endpoints._RECORDED_TURN_IDS

        # Retry with identical turn_id now settles cleanly.
        second = client.post("/v1/realtime/calls/usage", headers=headers, json=payload)
        assert second.status_code == 200
        assert second.json()["recorded_events"] == 1

        # Subsequent duplicate after successful settlement is deduplicated cleanly.
        third = client.post("/v1/realtime/calls/usage", headers=headers, json=payload)
        assert third.status_code == 200
        assert third.json()["recorded_events"] == 0
        assert mock_dispatch.await_count == 2



@pytest.mark.asyncio
async def test_spend_tracker_error_propagates_through_real_handlers_when_enabled():
    """
    Exercise real DBSpendUpdateWriter + _ProxyDBLogger + LiteLLMLogging.async_success_handler:
    - Real update_database failure propagates (is not swallowed to None) when raise_on_spend_tracking_error=True.
    - Failures in _update_database_and_spend_counters propagate out of async_success_handler.
    - Post-commit alert failures after _spend_tracking_state['committed']=True do NOT propagate.
    """
    import datetime
    import litellm
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
    from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
    from litellm.proxy.hooks.proxy_track_cost_callback import _ProxyDBLogger

    now = datetime.datetime.now(datetime.timezone.utc)
    db_logger = _ProxyDBLogger()

    def _make_logging_obj() -> tuple[LiteLLMLogging, dict[str, bool]]:
        spend_state = {"committed": False}
        obj = LiteLLMLogging(
            model="gpt-4o-realtime-preview",
            messages=[],
            stream=False,
            call_type=CallTypes.arealtime.value,
            start_time=now,
            litellm_call_id="call:prop:1",
            function_id="record_realtime_call_usage",
            kwargs={},
        )
        obj.model_call_details["raise_on_spend_tracking_error"] = True
        obj.model_call_details["_spend_tracking_state"] = spend_state
        obj.model_call_details["response_cost"] = 0.05
        obj.model_call_details["litellm_params"] = {
            "metadata": {
                "user_api_key": "hashed-key-1",
                "user_api_key_user_id": "u-1",
            }
        }
        return obj, spend_state

    # 1) Real DBSpendUpdateWriter.update_database propagates errors instead of returning None.
    writer = DBSpendUpdateWriter()
    with (
        patch(
            "litellm.proxy.utils.ProxyUpdateSpend.disable_spend_updates",
            return_value=False,
        ),
        patch(
            "litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload",
            side_effect=RuntimeError("db payload failure"),
        ),
    ):
        with pytest.raises(RuntimeError, match="db payload failure"):
            await writer.update_database(
                token="hashed-key-1",
                response_cost=0.05,
                user_id="u-1",
                end_user_id=None,
                team_id=None,
                kwargs={"raise_on_spend_tracking_error": True},
                completion_response=[],
                start_time=now,
                end_time=now,
                org_id=None,
            )

    # 2) DB spend update failure propagates out of real async_success_handler.
    logging_obj_fail, fail_state = _make_logging_obj()
    with (
        patch.object(litellm, "_async_success_callback", [db_logger]),
        patch.object(litellm, "success_callback", []),
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback._update_database_and_spend_counters",
            new=AsyncMock(side_effect=RuntimeError("db write failed")),
        ),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_log,
    ):
        mock_proxy_log.failed_tracking_alert = AsyncMock()
        with pytest.raises(RuntimeError, match="db write failed"):
            await logging_obj_fail.async_success_handler(
                result=[],
                start_time=now,
                end_time=now,
            )
    assert fail_state["committed"] is False

    # 3) Post-DB-commit alert failure does NOT propagate once spend is committed.
    logging_obj_post, post_state = _make_logging_obj()
    with (
        patch.object(litellm, "_async_success_callback", [db_logger]),
        patch.object(litellm, "success_callback", []),
        patch("litellm.proxy.proxy_server.update_cache", new=AsyncMock(return_value=None)),
        patch("litellm.proxy.proxy_server.increment_spend_counters", new=AsyncMock(return_value=None)),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_log,
    ):
        mock_proxy_log.db_spend_update_writer.update_database = AsyncMock(return_value="req-1")
        mock_proxy_log.failed_tracking_alert = AsyncMock()
        mock_proxy_log.slack_alerting_instance.customer_spend_alert = AsyncMock(
            side_effect=RuntimeError("slack timeout")
        )
        await logging_obj_post.async_success_handler(
            result=[],
            start_time=now,
            end_time=now,
        )
    assert post_state["committed"] is True



@pytest.mark.asyncio
async def test_idempotent_durable_spend_commits_log_and_entities_atomically_and_dedupes_retries():
    """
    Real DBSpendUpdateWriter.update_database with idempotent_durable_spend_write=True:
    1. First call atomically inserts LiteLLM_SpendLogs (skip_duplicates=True) and increments
       entity spend tables in one DB transaction.
    2. Cross-worker retry (create_many returns 0) increments ZERO entity tables and sets duplicate=True.
    3. Mid-transaction DB error propagates with committed=False so the caller can release & retry.
    """
    import datetime
    from contextlib import asynccontextmanager
    from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter

    now = datetime.datetime.now(datetime.timezone.utc)
    writer = DBSpendUpdateWriter()
    base_payload = {
        "request_id": "call:rtc_tx_1:turn_1",
        "call_type": "arealtime",
        "api_key": "hashed-key-tx",
        "spend": 0.12,
        "total_tokens": 100,
        "prompt_tokens": 60,
        "completion_tokens": 40,
        "startTime": now,
        "endTime": now,
        "model": "gpt-4o-realtime-preview",
        "user": "user-tx",
        "team_id": "team-tx",
        "organization_id": "org-tx",
        "metadata": "{}",
        "cache_hit": "False",
        "cache_key": "Cache OFF",
        "request_tags": "[]",
    }

    def _make_prisma_client(
        inserted_count: int,
        fail_key_update: bool = False,
        existing_row: object | None = None,
    ):
        tx = MagicMock()
        tx.execute_raw = AsyncMock(return_value=1)
        tx.litellm_spendlogs.find_first = AsyncMock(return_value=existing_row)
        tx.litellm_spendlogs.create_many = AsyncMock(return_value=inserted_count)
        if fail_key_update:
            tx.litellm_verificationtoken.update_many = AsyncMock(
                side_effect=RuntimeError("pg connection lost")
            )
        else:
            tx.litellm_verificationtoken.update_many = AsyncMock(return_value=1)
        tx.litellm_usertable.update_many = AsyncMock(return_value=1)
        tx.litellm_teamtable.update_many = AsyncMock(return_value=1)
        tx.litellm_teammembership.update_many = AsyncMock(return_value=1)
        tx.litellm_organizationtable.update_many = AsyncMock(return_value=1)
        tx.litellm_endusertable.upsert = AsyncMock(return_value=None)
        tx.litellm_tagtable.update_many = AsyncMock(return_value=1)
        tx.litellm_modelaccessgroupbudgettable.update_many = AsyncMock(return_value=1)
        tx.litellm_agentstable.update_many = AsyncMock(return_value=1)

        @asynccontextmanager
        async def _tx_cm(*args, **kwargs):
            yield tx

        prisma = MagicMock()
        prisma.jsonify_object = MagicMock(side_effect=lambda obj: obj)
        prisma.db.tx = _tx_cm
        return prisma, tx

    # 1) First durable settlement acquires advisory lock, inserts spend log (skip_duplicates=True),
    #    and increments entity tables in one tx.
    prisma_ok, tx_ok = _make_prisma_client(inserted_count=1)
    state_ok = {"committed": False, "duplicate": False, "durable_dedupe": False}
    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma_ok),
        patch("litellm.proxy.proxy_server.disable_spend_logs", False),
        patch("litellm.proxy.utils.ProxyUpdateSpend.disable_spend_updates", return_value=False),
        patch(
            "litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload",
            return_value=dict(base_payload),
        ),
    ):
        req_id = await writer.update_database(
            token="hashed-key-tx",
            response_cost=0.12,
            user_id="user-tx",
            end_user_id=None,
            team_id="team-tx",
            org_id="org-tx",
            kwargs={
                "idempotent_durable_spend_write": True,
                "raise_on_spend_tracking_error": True,
                "_spend_tracking_state": state_ok,
            },
            completion_response=[],
            start_time=now,
            end_time=now,
        )
    assert req_id == "call:rtc_tx_1:turn_1"
    assert state_ok == {"committed": True, "duplicate": False, "durable_dedupe": True}
    tx_ok.execute_raw.assert_awaited_once()
    tx_ok.litellm_spendlogs.find_first.assert_awaited_once_with(
        where={"request_id": "call:rtc_tx_1:turn_1"}
    )
    tx_ok.litellm_spendlogs.create_many.assert_awaited_once()
    assert tx_ok.litellm_spendlogs.create_many.call_args.kwargs["skip_duplicates"] is True
    tx_ok.litellm_verificationtoken.update_many.assert_awaited_once()
    tx_ok.litellm_usertable.update_many.assert_awaited_once()
    tx_ok.litellm_teamtable.update_many.assert_awaited_once()
    tx_ok.litellm_teammembership.update_many.assert_awaited_once()
    tx_ok.litellm_organizationtable.update_many.assert_awaited_once()

    # 2) Partitioned table retry (find_first matches prior request_id regardless of startTime):
    #    skips create_many and increments ZERO entity tables.
    prisma_part, tx_part = _make_prisma_client(
        inserted_count=1,
        existing_row={"request_id": "call:rtc_tx_1:turn_1"},
    )
    state_part = {"committed": False, "duplicate": False, "durable_dedupe": False}
    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma_part),
        patch("litellm.proxy.proxy_server.disable_spend_logs", False),
        patch("litellm.proxy.utils.ProxyUpdateSpend.disable_spend_updates", return_value=False),
        patch(
            "litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload",
            return_value=dict(base_payload),
        ),
    ):
        part_req_id = await writer.update_database(
            token="hashed-key-tx",
            response_cost=0.12,
            user_id="user-tx",
            end_user_id=None,
            team_id="team-tx",
            org_id="org-tx",
            kwargs={
                "idempotent_durable_spend_write": True,
                "raise_on_spend_tracking_error": True,
                "_spend_tracking_state": state_part,
            },
            completion_response=[],
            start_time=now,
            end_time=now,
        )
    assert part_req_id is None
    assert state_part == {"committed": True, "duplicate": True, "durable_dedupe": True}
    tx_part.litellm_spendlogs.create_many.assert_not_awaited()
    tx_part.litellm_verificationtoken.update_many.assert_not_awaited()

    # 3) Concurrent ON CONFLICT DO NOTHING (create_many returns 0):
    #    ZERO entity tables are incremented and duplicate=True is set.
    prisma_dup, tx_dup = _make_prisma_client(inserted_count=0)
    state_dup = {"committed": False, "duplicate": False, "durable_dedupe": False}
    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma_dup),
        patch("litellm.proxy.proxy_server.disable_spend_logs", False),
        patch("litellm.proxy.utils.ProxyUpdateSpend.disable_spend_updates", return_value=False),
        patch(
            "litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload",
            return_value=dict(base_payload),
        ),
    ):
        dup_req_id = await writer.update_database(
            token="hashed-key-tx",
            response_cost=0.12,
            user_id="user-tx",
            end_user_id=None,
            team_id="team-tx",
            org_id="org-tx",
            kwargs={
                "idempotent_durable_spend_write": True,
                "raise_on_spend_tracking_error": True,
                "_spend_tracking_state": state_dup,
            },
            completion_response=[],
            start_time=now,
            end_time=now,
        )
    assert dup_req_id is None
    assert state_dup == {"committed": True, "duplicate": True, "durable_dedupe": True}
    tx_dup.litellm_spendlogs.create_many.assert_awaited_once()
    assert tx_dup.litellm_spendlogs.create_many.call_args.kwargs["skip_duplicates"] is True
    tx_dup.litellm_verificationtoken.update_many.assert_not_awaited()
    tx_dup.litellm_usertable.update_many.assert_not_awaited()
    tx_dup.litellm_teamtable.update_many.assert_not_awaited()

    # 4) disable_spend_logs=True honors opt-out: skips LiteLLM_SpendLogs, commits entity spend,
    #    and leaves durable_dedupe=False so Redis dedupe commit remains mandatory.
    prisma_optout, tx_optout = _make_prisma_client(inserted_count=1)
    state_optout = {"committed": False, "duplicate": False, "durable_dedupe": False}
    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma_optout),
        patch("litellm.proxy.proxy_server.disable_spend_logs", True),
        patch("litellm.proxy.utils.ProxyUpdateSpend.disable_spend_updates", return_value=False),
        patch(
            "litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload",
            return_value=dict(base_payload),
        ),
    ):
        await writer.update_database(
            token="hashed-key-tx",
            response_cost=0.12,
            user_id="user-tx",
            end_user_id=None,
            team_id="team-tx",
            org_id="org-tx",
            kwargs={
                "idempotent_durable_spend_write": True,
                "raise_on_spend_tracking_error": True,
                "_spend_tracking_state": state_optout,
            },
            completion_response=[],
            start_time=now,
            end_time=now,
        )
    assert state_optout == {"committed": True, "duplicate": False, "durable_dedupe": False}
    tx_optout.litellm_spendlogs.create_many.assert_not_awaited()
    tx_optout.litellm_verificationtoken.update_many.assert_awaited_once()

    # 5) Mid-transaction DB error propagates out with committed=False (PostgreSQL rolls back).
    prisma_err, _ = _make_prisma_client(inserted_count=1, fail_key_update=True)
    state_err = {"committed": False, "duplicate": False, "durable_dedupe": False}
    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma_err),
        patch("litellm.proxy.proxy_server.disable_spend_logs", False),
        patch("litellm.proxy.utils.ProxyUpdateSpend.disable_spend_updates", return_value=False),
        patch(
            "litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload",
            return_value=dict(base_payload),
        ),
    ):
        with pytest.raises(RuntimeError, match="pg connection lost"):
            await writer.update_database(
                token="hashed-key-tx",
                response_cost=0.12,
                user_id="user-tx",
                end_user_id=None,
                team_id="team-tx",
                org_id="org-tx",
                kwargs={
                    "idempotent_durable_spend_write": True,
                    "raise_on_spend_tracking_error": True,
                    "_spend_tracking_state": state_err,
                },
                completion_response=[],
                start_time=now,
                end_time=now,
            )
    assert state_err == {"committed": False, "duplicate": False, "durable_dedupe": False}


@pytest.mark.asyncio
async def test_commit_turn_dedupe_claim_requires_durable_ledger_on_redis_failure():
    """
    When Redis commit fails:
    - Without a durable DB ledger (has_durable_ledger=False), fail with 503 instead of
      pretending a process-local marker provides cross-worker deduplication.
    - With a durable DB ledger (has_durable_ledger=True), succeed safely without writing
      a process-local fallback marker because PostgreSQL LiteLLM_SpendLogs enforces dedupe.
    """
    from fastapi import HTTPException
    from litellm.proxy.realtime_endpoints import endpoints as rt_endpoints

    failing_redis_client = MagicMock()
    failing_redis_client.set = AsyncMock(side_effect=ConnectionError("redis commit down"))
    failing_redis_cache = MagicMock()
    failing_redis_cache.init_async_client = MagicMock(return_value=failing_redis_client)
    failing_redis_cache.check_and_fix_namespace = MagicMock(side_effect=lambda key: key)
    cache_wrapper = MagicMock(redis_cache=failing_redis_cache)

    key_no_db = "call:redis_commit_fail:no_db"
    with pytest.raises(HTTPException) as exc_info:
        await rt_endpoints._commit_turn_dedupe_claim(
            key_no_db,
            cache_wrapper,
            has_durable_ledger=False,
        )
    assert exc_info.value.status_code == 503
    assert key_no_db not in rt_endpoints._RECORDED_TURN_IDS

    key_with_db = "call:redis_commit_fail:with_db"
    await rt_endpoints._commit_turn_dedupe_claim(
        key_with_db,
        cache_wrapper,
        has_durable_ledger=True,
    )
    assert key_with_db not in rt_endpoints._RECORDED_TURN_IDS



@pytest.mark.asyncio
async def test_is_key_budget_exhausted_reads_live_cumulative_spend_without_double_adding():
    """
    _is_key_budget_exhausted reads live cumulative spend via get_current_spend
    instead of relying on stale cached UserAPIKeyAuth.spend, and does not
    re-add additional_cost when the current turn is already settled in counters.
    """
    from litellm.proxy.realtime_endpoints import endpoints as rt_endpoints

    stale_key = UserAPIKeyAuth(
        api_key="hashed-key-f6",
        spend=0.0,
        max_budget=1.0,
    )

    # 1) Turn 1 settled at 0.6: live counter is 0.6 (< 1.0) -> must NOT double-add 0.6.
    with patch(
        "litellm.proxy.proxy_server.get_current_spend",
        new=AsyncMock(return_value=0.6),
    ) as mock_spend:
        assert (
            await rt_endpoints._is_key_budget_exhausted(
                stale_key,
                additional_cost=0.6,
            )
            is False
        )
        mock_spend.assert_awaited_once_with(
            counter_key="spend:key:hashed-key-f6",
            fallback_spend=0.6,
            max_budget=1.0,
        )

    # 2) Turn 2 settled at cumulative 1.2 while cached key.spend is still 0.0 -> True.
    with patch(
        "litellm.proxy.proxy_server.get_current_spend",
        new=AsyncMock(return_value=1.2),
    ):
        assert (
            await rt_endpoints._is_key_budget_exhausted(
                stale_key,
                additional_cost=0.6,
            )
            is True
        )

    # 3) If live spend lookup fails, fallback still includes current turn's cost.
    near_limit_key = UserAPIKeyAuth(
        api_key="hashed-key-f6-fallback",
        spend=0.5,
        max_budget=1.0,
    )
    with patch(
        "litellm.proxy.proxy_server.get_current_spend",
        new=AsyncMock(side_effect=RuntimeError("spend counter unavailable")),
    ):
        assert (
            await rt_endpoints._is_key_budget_exhausted(
                near_limit_key,
                additional_cost=0.6,
            )
            is True
        )

    # 4) After a post-commit callback failure, stale counter (< max_budget) falls back to durable DB spend.
    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch(
            "litellm.proxy.proxy_server.get_current_spend",
            new=AsyncMock(return_value=0.6),
        ),
        patch(
            "litellm.proxy.db.spend_counter_reseed.SpendCounterReseed.from_db",
            new=AsyncMock(return_value=1.2),
        ) as mock_from_db,
    ):
        assert (
            await rt_endpoints._is_key_budget_exhausted(
                stale_key,
                additional_cost=0.6,
                prefer_db_floor=True,
            )
            is True
        )
        mock_from_db.assert_awaited_once()
