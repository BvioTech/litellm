"""Tests for input-token counting shared across the reservation path's models."""

from __future__ import annotations

import json
from types import MappingProxyType
from typing import Final

import pytest

from litellm.constants import DEFAULT_IMAGE_TOKEN_COUNT
from litellm.proxy.spend_tracking.input_tokens import (
    TOKENIZE_OFF_EVENT_LOOP_MIN_CHARS,
    count_input_tokens,
    count_input_tokens_for_model,
)

CL100K_MODEL: Final = "gpt-4"


@pytest.mark.asyncio
async def test_large_input_is_still_counted() -> None:
    request_body: Final = {
        "model": CL100K_MODEL,
        "messages": [{"role": "user", "content": "x" * (TOKENIZE_OFF_EVENT_LOOP_MIN_CHARS + 1)}],
    }

    counts: Final = await count_input_tokens(request_body=request_body, raw_body=None, models=(CL100K_MODEL,))

    assert counts[CL100K_MODEL] == count_input_tokens_for_model(request_body=request_body, model=CL100K_MODEL)
    assert isinstance(counts, MappingProxyType)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_raw_body", [False, True])
async def test_responses_image_bytes_do_not_consume_the_text_budget(with_raw_body: bool) -> None:
    url = "data:image/png;base64," + "abcd" * 10000
    image = {"type": "input_image", "image_url": url}
    text = {"type": "input_text", "text": "read the screen"}
    tool = {"type": "function_call_output", "call_id": "call_1"}
    body = {"input": [{"role": "user", "content": [text, image]}, {**tool, "output": [image, text]}]}
    raw = json.dumps(body).encode()
    text_body = {"input": [{"role": "user", "content": [text]}, {**tool, "output": [text]}]}
    models = (CL100K_MODEL, "gpt-6-sol")

    counts = await count_input_tokens(body, raw if with_raw_body else None, models)

    for model in models:
        baseline = count_input_tokens_for_model(text_body, model)
        assert baseline is not None
        assert counts[model] == baseline + 2 * DEFAULT_IMAGE_TOKEN_COUNT
        assert count_input_tokens_for_model(body, model) == counts[model]
    assert json.dumps(body).encode() == raw
