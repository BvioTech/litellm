"""
Cost calculator for Dashscope Chat models.

Alibaba Model Studio tiered pricing is all-or-nothing: the tier is picked from the
total input tokens of a single request, and every token of that request (input,
cached, cache-creation, output, reasoning) is billed at that one tier's rate.
See https://help.aliyun.com/zh/model-studio/billing-for-model-studio
"""

from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Final
from urllib.parse import urlparse

from litellm.litellm_core_utils.llm_cost_calc.utils import (
    billed_cache_read_rate,
    calculate_cache_writing_cost,
    call_context,
    generic_cost_per_token,
    parse_completion_tokens_details,
    parse_prompt_tokens_details,
)
from litellm.rust_bridge._native import NativePrices
from litellm.types.utils import CacheCreationTokenDetails, ModelInfo, Usage
from litellm.utils import get_model_info

_DASHSCOPE_BEIJING_HOSTS: Final[frozenset[str]] = frozenset({"dashscope.aliyuncs.com"})
_DASHSCOPE_INTL_HOST_MARKERS: Final[tuple[str, ...]] = (
    "dashscope-intl.",
    "dashscope-us.",
    ".ap-southeast-",
    ".us-",
)


def _is_dashscope_beijing_endpoint(api_base: str | None, custom_llm_provider: str) -> bool:
    if isinstance(api_base, str) and api_base.strip():
        host: Final = (urlparse(api_base.strip()).hostname or "").lower()
        if any(marker in host for marker in _DASHSCOPE_INTL_HOST_MARKERS):
            return False
        if host in _DASHSCOPE_BEIJING_HOSTS or ".cn-beijing." in host or host.startswith("cn-beijing."):
            return True
        return False
    return custom_llm_provider == "qwen_ai_platform"


_DASHSCOPE_PROVIDER_PREFIXES: Final[tuple[str, ...]] = (
    "dashscope/",
    "qwencloud/",
    "qwen_ai_platform/",
)


def _strip_dashscope_provider_prefix(model: str) -> str:
    lowered: Final = model.lower()
    for prefix in _DASHSCOPE_PROVIDER_PREFIXES:
        if lowered.startswith(prefix):
            return model[len(prefix) :]
    return model


def _resolve_dashscope_model_info(
    model: str,
    custom_llm_provider: str,
    api_base: str | None,
) -> ModelInfo:
    bare_model: Final = _strip_dashscope_provider_prefix(model)
    if _is_dashscope_beijing_endpoint(api_base, custom_llm_provider) and not bare_model.startswith("cn-beijing/"):
        try:
            return get_model_info(model=f"cn-beijing/{bare_model}", custom_llm_provider="dashscope")
        except Exception:
            pass
    return get_model_info(model=model, custom_llm_provider=custom_llm_provider)


@dataclass(frozen=True, slots=True)
class TokenBreakdown:
    text_tokens: int
    cached_tokens: int
    cache_creation_tokens: int
    cache_creation_token_details: CacheCreationTokenDetails | None
    completion_tokens: int
    reasoning_tokens: int

    @property
    def total_input_tokens(self) -> int:
        return self.text_tokens + self.cached_tokens + self.cache_creation_tokens


def _extract_token_breakdown(usage: Usage) -> TokenBreakdown:
    prompt_details: Final = parse_prompt_tokens_details(usage)
    cached_tokens: Final = prompt_details["cache_hit_tokens"]
    cache_creation_tokens: Final = prompt_details["cache_creation_tokens"]
    text_tokens: Final = max(usage.prompt_tokens - cached_tokens - cache_creation_tokens, 0)

    reasoning_tokens: Final = parse_completion_tokens_details(usage)["reasoning_tokens"]
    completion_tokens: Final = max((usage.completion_tokens or 0) - reasoning_tokens, 0)

    return TokenBreakdown(
        text_tokens=text_tokens,
        cached_tokens=cached_tokens,
        cache_creation_tokens=cache_creation_tokens,
        cache_creation_token_details=prompt_details["cache_creation_token_details"],
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
    )


def cost_per_token(
    model: str,
    usage: Usage,
    custom_llm_provider: str = "dashscope",
    current_time: datetime | None = None,
    api_base: str | None = None,
) -> tuple[float, float]:
    """
    Calculate cost per token for Dashscope models.

    Supports both tiered and flat pricing with cached and reasoning tokens, and swaps in the
    model's off_peak_pricing rates while one of its windows is open.

    Args:
        model: Model name without provider prefix
        usage: LiteLLM Usage block
        custom_llm_provider: The provider id the request resolved to; dashscope or one of its brand aliases
        current_time: The moment the request is billed at; defaults to now, UTC
        api_base: Optional deployment API base URL used to select regional pricing (e.g. China Beijing vs Singapore)

    Returns:
        Tuple[float, float] - (prompt_cost_in_usd, completion_cost_in_usd)
    """
    model_info: Final = _resolve_dashscope_model_info(
        model=model,
        custom_llm_provider=custom_llm_provider,
        api_base=api_base,
    )
    if model_info.get("mode") == "realtime" or (
        model_info.get("input_cost_per_audio_token") is not None
        or model_info.get("output_cost_per_audio_token") is not None
    ):
        return generic_cost_per_token(
            model=model,
            usage=usage,
            custom_llm_provider=custom_llm_provider,
            model_info=model_info,
            current_time=current_time,
        )
    breakdown: Final = _extract_token_breakdown(usage)
    quote: Final = NativePrices(model_info, custom_llm_provider).quote(
        breakdown.total_input_tokens, call_context(None, None, None, current_time)
    )
    prompt_cost: Final = (
        (breakdown.text_tokens * quote.input)
        + (breakdown.cached_tokens * billed_cache_read_rate(quote, usage))
        + calculate_cache_writing_cost(
            cache_creation_tokens=breakdown.cache_creation_tokens,
            cache_creation_token_details=breakdown.cache_creation_token_details,
            cache_creation_cost=quote.cache_write,
            cache_creation_cost_by_ttl=MappingProxyType({"1hr": quote.cache_write_1h}),
        )
    )
    completion_cost: Final = (breakdown.completion_tokens * quote.output) + (
        breakdown.reasoning_tokens * quote.reasoning
    )
    return prompt_cost, completion_cost
