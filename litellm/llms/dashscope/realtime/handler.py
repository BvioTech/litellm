from typing import Final

from httpx import URL

from litellm.constants import REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES
from litellm.types.realtime import RealtimeQueryParams

from ...openai.realtime.handler import OpenAIRealtime

DASHSCOPE_REALTIME_PATH: Final = "/api-ws/v1/realtime"
DASHSCOPE_DEFAULT_API_BASE: Final = "https://dashscope.aliyuncs.com"


class DashScopeRealtime(OpenAIRealtime):
    def _get_default_api_base(self) -> str:
        return DASHSCOPE_DEFAULT_API_BASE

    def _get_additional_headers(
        self,
        api_key: str,
        *,
        openai_beta_realtime: bool = False,
    ) -> dict[str, str]:  # mutable-ok: overrides the OpenAIRealtime hook, whose contract is a dict
        return {"Authorization": f"Bearer {api_key}"}  # mutable-ok: same hook contract as the return type

    def _construct_url(self, api_base: str, query_params: RealtimeQueryParams) -> str:
        websocket_base: Final = api_base.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
        url: Final = URL(websocket_base).copy_with(path=DASHSCOPE_REALTIME_PATH)
        return str(url.copy_with(params=query_params) if query_params else url)

    def _backend_uses_beta_protocol(self) -> bool | None:
        # DashScope has its own session.update schema (flat `modalities` next to a nested
        # `audio.input.format` object), so the OpenAI GA remap would rewrite fields it relies on
        return True

    async def health_check(self, model: str, api_base: str | None, api_key: str) -> bool:
        import websockets

        query_params: Final[RealtimeQueryParams] = {"model": model}
        url: Final = self._construct_url(api_base or self._get_default_api_base(), query_params)
        async with websockets.connect(
            url,
            additional_headers=self._get_additional_headers(api_key),
            max_size=REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES,
            ssl=self._get_ssl_config(url),
        ):
            return True
