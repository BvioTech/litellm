import asyncio
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Final

import pytest
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import InvalidStatus
from websockets.http11 import Request, Response

from litellm.cost_calculator import RealtimeAPITokenUsageProcessor, handle_realtime_stream_cost_calculation
from litellm.llms.dashscope.realtime.handler import DashScopeRealtime
from litellm.realtime_api import main as realtime_main

MODEL: Final = "qwen3.8-omni-flash-realtime"
API_KEY: Final = "sk-dashscope-test"

SESSION_UPDATE: Final = json.dumps(
    {
        "type": "session.update",
        "session": {
            "modalities": ["text", "audio"],
            "turn_detection": None,
            "audio": {
                "input": {"format": {"type": "pcm", "sample_rate": 16000, "sample_format": "s16le", "channels": 1}},
                "output": {"voice": "longanlingxin", "format": {"type": "pcm", "sample_rate": 24000}},
            },
        },
    }
)
CLIENT_FRAMES: Final = (
    SESSION_UPDATE,
    json.dumps({"type": "input_audio_buffer.append", "audio": "AAAA"}),
    json.dumps({"type": "input_image_buffer.append", "image": "BBBB"}),
    json.dumps({"type": "input_audio_buffer.commit"}),
    json.dumps({"type": "response.create"}),
)
RESPONSE_EVENTS: Final = (
    {"type": "response.audio.delta", "response_id": "resp_1", "delta": "UklGRg=="},
    {"type": "response.audio_transcript.delta", "response_id": "resp_1", "delta": "hello"},
    {
        "type": "response.done",
        "response": {
            "id": "resp_1",
            "object": "realtime.response",
            "status": "completed",
            "usage": {
                "total_tokens": 377,
                "input_tokens": 336,
                "output_tokens": 41,
                "input_tokens_details": {"text_tokens": 228, "audio_tokens": 108},
                "output_tokens_details": {"text_tokens": 9, "audio_tokens": 32},
            },
        },
    },
)
USD_PER_MILLION_TOKENS_COST: Final = (228 * 0.23 + 108 * 0.93 + 9 * 0.70 + 32 * 1.87) / 1_000_000


class FakeDashScope:
    def __init__(self) -> None:
        self.requests: list[Request] = []
        self.frames: list[str] = []
        self.port = 0

    def authorize(self, connection: ServerConnection, request: Request) -> Response | None:
        self.requests.append(request)
        if request.headers.get("Authorization") == f"Bearer {API_KEY}":
            return None
        return connection.respond(HTTPStatus.UNAUTHORIZED, "invalid api key\n")

    async def session(self, connection: ServerConnection) -> None:
        await connection.send(json.dumps({"type": "session.created", "session": {"id": "sess_1", "model": MODEL}}))
        async for frame in connection:
            self.frames.append(str(frame))
            event = json.loads(frame)
            if event["type"] == "session.update":
                await connection.send(json.dumps({"type": "session.updated", "session": event["session"]}))
            if event["type"] == "response.create":
                for reply in RESPONSE_EVENTS:
                    await connection.send(json.dumps(reply))


@asynccontextmanager
async def running_dashscope() -> AsyncIterator[FakeDashScope]:
    dashscope: Final = FakeDashScope()
    async with serve(dashscope.session, "127.0.0.1", 0, process_request=dashscope.authorize) as server:
        dashscope.port = server.sockets[0].getsockname()[1]
        yield dashscope


class FakeClientWebSocket:
    def __init__(self, frames: Sequence[str], headers: Sequence[tuple[bytes, bytes]] = ()) -> None:
        self.scope: Final = {"headers": list(headers)}
        self.received: list[Mapping[str, object]] = []
        self.closed: tuple[int, str] | None = None
        self._frames: Final = iter(frames)
        self._finished: Final = asyncio.Event()

    async def receive_text(self) -> str:
        frame: Final = next(self._frames, None)
        if frame is not None:
            return frame
        await self._finished.wait()
        raise ConnectionError("client disconnected")

    async def send_text(self, data: str) -> None:
        event: Final = json.loads(data)
        self.received.append(event)
        if event["type"] == "response.done":
            self._finished.set()

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = (code, reason)
        self._finished.set()


class RecordingLogging:
    def __init__(self) -> None:
        self.model_call_details: dict[str, object] = {}
        self.logged: tuple[Mapping[str, object], ...] = ()

    def update_from_kwargs(self, **kwargs: object) -> None:
        pass

    def pre_call(self, **kwargs: object) -> None:
        pass

    def dispatch_success_handlers(self, result: Sequence[Mapping[str, object]], **kwargs: object):
        self.logged = tuple(result)
        return asyncio.sleep(0)


async def open_session(
    dashscope: FakeDashScope, client: FakeClientWebSocket, logging: RecordingLogging, api_key: str = API_KEY
) -> None:
    await asyncio.wait_for(
        realtime_main._arealtime.__wrapped__(
            model=f"dashscope/{MODEL}",
            websocket=client,
            api_base=f"http://127.0.0.1:{dashscope.port}/compatible-mode/v1",
            api_key=api_key,
            query_params={"model": "my-voice-alias"},
            litellm_logging_obj=logging,
        ),
        timeout=10,
    )


@pytest.mark.parametrize(
    "api_base, expected_origin",
    [
        (DashScopeRealtime()._get_default_api_base(), "wss://dashscope.aliyuncs.com"),
        ("https://dashscope.aliyuncs.com/compatible-mode/v1", "wss://dashscope.aliyuncs.com"),
        ("wss://ws-1a2b3c.cn-beijing.maas.aliyuncs.com", "wss://ws-1a2b3c.cn-beijing.maas.aliyuncs.com"),
        (
            "wss://ws-1a2b3c.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/realtime",
            "wss://ws-1a2b3c.ap-southeast-1.maas.aliyuncs.com",
        ),
        ("http://127.0.0.1:8765", "ws://127.0.0.1:8765"),
    ],
)
def test_realtime_url_keeps_the_configured_host_and_uses_the_dashscope_path(api_base, expected_origin):
    url: Final = DashScopeRealtime()._construct_url(api_base=api_base, query_params={"model": MODEL})

    assert url == f"{expected_origin}/api-ws/v1/realtime?model={MODEL}"


@pytest.mark.parametrize(
    "client_headers",
    [(), ((b"openai-beta", b"realtime=v1"),)],
    ids=["ga_client", "beta_client"],
)
async def test_session_is_proxied_in_the_dashscope_dialect_and_billed_per_modality(
    client_headers, local_model_cost_map
):
    client: Final = FakeClientWebSocket(frames=CLIENT_FRAMES, headers=client_headers)
    logging: Final = RecordingLogging()

    async with running_dashscope() as dashscope:
        await open_session(dashscope, client, logging)

    upstream_request: Final = dashscope.requests[0]
    assert upstream_request.path == f"/api-ws/v1/realtime?model={MODEL}"
    assert "OpenAI-Beta" not in upstream_request.headers
    assert tuple(dashscope.frames) == CLIENT_FRAMES
    assert client.received == [
        {"type": "session.created", "session": {"id": "sess_1", "model": MODEL}},
        {"type": "session.updated", "session": json.loads(SESSION_UPDATE)["session"]},
        *RESPONSE_EVENTS,
    ]
    assert handle_realtime_stream_cost_calculation(
        results=list(logging.logged),
        combined_usage_object=RealtimeAPITokenUsageProcessor.collect_and_combine_usage_from_realtime_stream_results(
            results=list(logging.logged)
        ),
        custom_llm_provider="dashscope",
        litellm_model_name=MODEL,
    ) == pytest.approx(USD_PER_MILLION_TOKENS_COST)


async def test_api_base_and_key_fall_back_to_the_dashscope_environment(monkeypatch):
    client: Final = FakeClientWebSocket(frames=CLIENT_FRAMES)

    async with running_dashscope() as dashscope:
        monkeypatch.setenv("DASHSCOPE_API_BASE", f"http://127.0.0.1:{dashscope.port}")
        monkeypatch.setenv("DASHSCOPE_API_KEY", API_KEY)
        await asyncio.wait_for(
            realtime_main._arealtime.__wrapped__(
                model=f"dashscope/{MODEL}",
                websocket=client,
                query_params={"model": MODEL},
                litellm_logging_obj=RecordingLogging(),
            ),
            timeout=10,
        )

    assert tuple(dashscope.frames) == CLIENT_FRAMES
    assert client.received[-1] == RESPONSE_EVENTS[-1]


async def test_rejected_api_key_closes_the_client_socket_without_forwarding_frames():
    client: Final = FakeClientWebSocket(frames=CLIENT_FRAMES)

    async with running_dashscope() as dashscope:
        await open_session(dashscope, client, RecordingLogging(), api_key="sk-wrong")

    assert client.closed is not None
    close_code, close_reason = client.closed
    assert close_code == 1011
    assert "401" in close_reason
    assert "sk-wrong" not in close_reason
    assert dashscope.frames == []
    assert client.received == []


@pytest.mark.parametrize("credentials_from_environment", [False, True], ids=["deployment_params", "environment"])
async def test_health_check_connects_to_the_realtime_endpoint_with_bearer_auth(
    credentials_from_environment, monkeypatch
):
    async with running_dashscope() as dashscope:
        api_base: Final = f"http://127.0.0.1:{dashscope.port}"
        if credentials_from_environment:
            monkeypatch.setenv("DASHSCOPE_API_BASE", api_base)
            monkeypatch.setenv("DASHSCOPE_API_KEY", API_KEY)
        healthy: Final = await realtime_main._realtime_health_check(
            model=MODEL,
            custom_llm_provider="dashscope",
            api_key=None if credentials_from_environment else API_KEY,
            api_base=None if credentials_from_environment else api_base,
        )

    assert healthy is True
    assert dashscope.requests[0].path == f"/api-ws/v1/realtime?model={MODEL}"


async def test_health_check_fails_when_dashscope_rejects_the_key():
    async with running_dashscope() as dashscope:
        with pytest.raises(InvalidStatus) as rejection:
            await realtime_main._realtime_health_check(
                model=MODEL,
                custom_llm_provider="dashscope",
                api_key="sk-wrong",
                api_base=f"http://127.0.0.1:{dashscope.port}",
            )

    assert rejection.value.response.status_code == HTTPStatus.UNAUTHORIZED
