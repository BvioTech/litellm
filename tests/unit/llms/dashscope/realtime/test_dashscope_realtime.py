"""Unit tests for DashScope Qwen-Omni Realtime handler and normalizer."""

from __future__ import annotations

import array
import base64
import json
import sys

import pytest

from litellm.llms.dashscope.realtime.handler import (
    DEFAULT_DASHSCOPE_REALTIME_API_BASE,
    DashScopeRealtime,
    build_dashscope_realtime_headers,
    requires_workspace_endpoint,
    resolve_dashscope_realtime_config,
)
from litellm.llms.dashscope.realtime.transformation import (
    DEFAULT_DASHSCOPE_LEGACY_VOICE,
    DEFAULT_DASHSCOPE_QWEN38_VOICE,
    DEFAULT_DASHSCOPE_TRANSCRIPTION_MODEL,
    DashScopeRealtimeNormalizer,
)


def _pcm16_bytes(samples: list[int]) -> bytes:
    buf = array.array("h", samples)
    if sys.byteorder == "big":
        buf.byteswap()
    return buf.tobytes()


def _pcm16_samples(data: bytes) -> list[int]:
    buf = array.array("h")
    buf.frombytes(data)
    if sys.byteorder == "big":
        buf.byteswap()
    return list(buf)


def test_dashscope_realtime_url_construction_and_workspace_requirement():
    handler = DashScopeRealtime()

    url_ws = handler._construct_url(
        api_base="https://ws-abc123.cn-beijing.maas.aliyuncs.com",
        query_params={"model": "qwen3.8-omni-flash-realtime"},
    )
    assert url_ws == "wss://ws-abc123.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime?model=qwen3.8-omni-flash-realtime"

    url_compat = handler._construct_url(
        api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
        query_params={"model": "qwen3-omni-flash-realtime"},
    )
    assert url_compat == "wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=qwen3-omni-flash-realtime"

    url_explicit = handler._construct_url(
        api_base="wss://ws-abc123.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/realtime/",
        query_params={"model": "qwen3.8-omni-flash-realtime"},
    )
    assert (
        url_explicit
        == "wss://ws-abc123.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/realtime?model=qwen3.8-omni-flash-realtime"
    )

    assert requires_workspace_endpoint("qwen3.8-omni-flash-realtime") is True
    assert requires_workspace_endpoint("qwen3-omni-flash-realtime") is False

    with pytest.raises(ValueError, match="workspace-specific"):
        resolve_dashscope_realtime_config(
            model="qwen3.8-omni-flash-realtime",
            api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key="sk-test",
        )

    base, key = resolve_dashscope_realtime_config(
        model="qwen3.8-omni-flash-realtime",
        api_base="wss://ws-abc123.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime",
        api_key="sk-test",
    )
    assert base == "wss://ws-abc123.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime"
    assert key == "sk-test"


def test_dashscope_realtime_headers_and_protocol_mode():
    handler = DashScopeRealtime()
    assert handler._backend_uses_beta_protocol() is True
    base_headers = handler._get_additional_headers("sk-dash-123", openai_beta_realtime=True)
    assert base_headers == {"Authorization": "Bearer sk-dash-123"}
    assert handler._get_default_api_base() == DEFAULT_DASHSCOPE_REALTIME_API_BASE

    # Sanitized extra_headers: forward workspace header, block auth override & hop-by-hop headers
    merged = handler._merge_extra_headers(
        base_headers,
        {
            "X-DashScope-WorkSpace": "ws-cn-001",
            "authorization": "Bearer sk-spoofed",
            "OpenAI-Beta": "realtime=v1",
            "Host": "evil.example.com",
            "Sec-WebSocket-Key": "forged",
            "Upgrade": "websocket",
        },
    )
    assert merged == {
        "X-DashScope-WorkSpace": "ws-cn-001",
        "Authorization": "Bearer sk-dash-123",
    }

    assert build_dashscope_realtime_headers(
        api_key="sk-health",
        extra_headers={"X-DashScope-WorkSpace": "ws-cn-002", "Authorization": "Bearer bad"},
    ) == {
        "X-DashScope-WorkSpace": "ws-cn-002",
        "Authorization": "Bearer sk-health",
    }

    import asyncio

    from litellm.realtime_api.main import _realtime_health_check_auth_headers

    assert dict(
        asyncio.run(
            _realtime_health_check_auth_headers(
                custom_llm_provider="dashscope",
                api_key="sk-health",
                model_params={"extra_headers": {"X-DashScope-WorkSpace": "ws-cn-002", "Host": "bad"}},
            )
        )
    ) == {
        "X-DashScope-WorkSpace": "ws-cn-002",
        "Authorization": "Bearer sk-health",
    }


def test_patch_outgoing_session_qwen38_wire_values():
    normalizer = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime")
    patched = normalizer.patch_outgoing_session(
        {
            "type": "realtime",
            "modalities": ["audio", "text"],
            "voice": "marin",
            "max_output_tokens": 1536,
            "input_audio_transcription": {"model": "gpt-4o-mini-transcribe"},
            "audio": {
                "input": {
                    "noise_reduction": {"type": "far_field"},
                    "format": {"type": "audio/pcm", "rate": 16000},
                }
            },
            "turn_detection": {
                "type": "semantic_vad",
                "eagerness": "low",
                "create_response": True,
                "interrupt_response": False,
            },
            "instructions": "Speak naturally.",
            "tools": [{"type": "function", "name": "dispatch_violoop_task"}],
            "tool_choice": "auto",
        }
    )

    assert patched["modalities"] == ["text", "audio"]
    assert patched["voice"] == DEFAULT_DASHSCOPE_QWEN38_VOICE  # "Tina"
    assert patched["input_audio_format"] == "pcm"
    assert patched["output_audio_format"] == "pcm"
    assert patched["max_tokens"] == 1536
    assert patched["turn_detection"] == {
        "type": "server_vad",
        "threshold": 0.5,
        "silence_duration_ms": 800,
        "interrupt_response": False,
    }
    assert patched["instructions"] == "Speak naturally."
    assert patched["tools"] == [{"type": "function", "name": "dispatch_violoop_task"}]
    assert patched["tool_choice"] == "auto"
    assert "type" not in patched
    assert "audio" not in patched
    assert "max_output_tokens" not in patched
    assert patched["input_audio_transcription"] == {"model": DEFAULT_DASHSCOPE_TRANSCRIPTION_MODEL}


def test_patch_outgoing_session_text_only_and_explicit_null_transcription_and_legacy_voice():
    # Text-only update must not inject audio formats; explicit null transcription must be forwarded
    norm_38 = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime")
    text_only = norm_38.patch_outgoing_session(
        {
            "modalities": ["text"],
            "input_audio_transcription": None,
        }
    )
    assert text_only == {"modalities": ["text"], "input_audio_transcription": None}
    assert "input_audio_format" not in text_only
    assert "output_audio_format" not in text_only

    # Legacy Qwen3 model uses Cherry default voice
    norm_legacy = DashScopeRealtimeNormalizer(model="qwen3-omni-flash-realtime")
    legacy = norm_legacy.patch_outgoing_session(
        {
            "output_modalities": ["audio"],
            "audio": {
                "input": {"transcription": {"model": "qwen3-asr-flash-realtime"}},
                "output": {"voice": "alloy"},
            },
        }
    )
    assert legacy["voice"] == DEFAULT_DASHSCOPE_LEGACY_VOICE  # "Cherry"
    assert legacy["input_audio_format"] == "pcm"
    assert legacy["output_audio_format"] == "pcm"
    assert legacy["input_audio_transcription"] == {"model": "qwen3-asr-flash-realtime"}

    # Disable transcription with null, then re-enable with OpenAI GA & Beta model names
    reenable_ga = norm_38.patch_outgoing_session(
        {"audio": {"input": {"transcription": {"model": "gpt-4o-transcribe", "language": "zh"}}}}
    )
    assert reenable_ga["input_audio_transcription"] == {
        "model": DEFAULT_DASHSCOPE_TRANSCRIPTION_MODEL,
        "language": "zh",
    }
    reenable_beta = norm_38.patch_outgoing_session({"input_audio_transcription": {"model": "whisper-1"}})
    assert reenable_beta["input_audio_transcription"] == {"model": DEFAULT_DASHSCOPE_TRANSCRIPTION_MODEL}

    # Native DashScope smart_turn_v2 must not inject server_vad-only defaults
    smart_turn = norm_38.patch_outgoing_session(
        {
            "turn_detection": {"type": "smart_turn_v2"},
            "speech_rate": 1.15,
            "enable_search": True,
        }
    )
    assert smart_turn["turn_detection"] == {"type": "smart_turn_v2"}
    assert smart_turn["speech_rate"] == 1.15
    assert smart_turn["enable_search"] is True


def test_audio_append_passthrough_at_16khz_and_g711_and_downsamples_at_24khz():
    norm_16k = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime")
    norm_16k.patch_outgoing_session({"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}})
    frame_16k = base64.b64encode(_pcm16_bytes([1000] * 320)).decode("ascii")
    out_16k = norm_16k.patch_outgoing_event({"type": "input_audio_buffer.append", "audio": frame_16k})
    assert out_16k is not None
    assert out_16k["audio"] == frame_16k

    # Switching back to pcm16 without an explicit rate resets input rate to 24 kHz
    norm_16k.patch_outgoing_session({"input_audio_format": "pcm16"})
    frame_reset_24k = base64.b64encode(_pcm16_bytes([1500] * 480)).decode("ascii")
    out_reset_24k = norm_16k.patch_outgoing_event({"type": "input_audio_buffer.append", "audio": frame_reset_24k})
    assert out_reset_24k is not None
    assert len(_pcm16_samples(base64.b64decode(out_reset_24k["audio"]))) == 320

    # conversation.item.create with inline input_audio is also downsampled 24 kHz -> 16 kHz
    item_evt = norm_16k.patch_outgoing_event(
        {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "listen"},
                    {"type": "input_audio", "audio": frame_reset_24k},
                ],
            },
        }
    )
    assert item_evt is not None
    assert item_evt["item"]["content"][0] == {"type": "input_text", "text": "listen"}
    assert len(_pcm16_samples(base64.b64decode(item_evt["item"]["content"][1]["audio"]))) == 320

    # Native DashScope 16 kHz multi-channel PCM preserves audio.input.format and passes bytes unchanged
    norm_stereo = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime")
    stereo_session = norm_stereo.patch_outgoing_session(
        {"audio": {"input": {"format": {"type": "pcm", "sample_rate": 16000, "channels": 2}}}}
    )
    assert stereo_session["audio"] == {"input": {"format": {"type": "pcm", "sample_rate": 16000, "channels": 2}}}
    assert "input_audio_format" not in stereo_session
    stereo_raw = bytes(range(256)) * 3 + bytes(range(192))  # 960 bytes stereo 16 kHz PCM
    assert len(stereo_raw) == 960
    stereo_b64 = base64.b64encode(stereo_raw).decode("ascii")
    out_stereo = norm_stereo.patch_outgoing_event({"type": "input_audio_buffer.append", "audio": stereo_b64})
    assert out_stereo is not None
    assert base64.b64decode(out_stereo["audio"]) == stereo_raw

    # Unsupported 24 kHz or 48 kHz multi-channel PCM (and partial channel updates on 24 kHz PCM) must be rejected
    with pytest.raises(ValueError, match="multi-channel PCM"):
        norm_stereo.patch_outgoing_session(
            {"audio": {"input": {"format": {"type": "pcm", "sample_rate": 24000, "channels": 2}}}}
        )
    with pytest.raises(ValueError, match="multi-channel PCM"):
        norm_stereo.patch_outgoing_session(
            {"audio": {"input": {"format": {"type": "pcm", "sample_rate": 48000, "channels": 2}}}}
        )
    out_stereo_after_err = norm_stereo.patch_outgoing_event(
        {"type": "input_audio_buffer.append", "audio": stereo_b64}
    )
    assert out_stereo_after_err is not None
    assert base64.b64decode(out_stereo_after_err["audio"]) == stereo_raw

    norm_partial_stereo = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime")
    norm_partial_stereo.patch_outgoing_session({"input_audio_format": "pcm16"})
    with pytest.raises(ValueError, match="multi-channel PCM"):
        norm_partial_stereo.patch_outgoing_session({"input_audio_channels": 2})

    # G.711 (GA audio/pcmu & audio/pcma, Beta g711_ulaw & g711_alaw) transcodes 8 kHz -> 16 kHz PCM16
    for client_wants_beta, session_patch, expected_ga_type, expected_beta_name in (
        (False, {"audio": {"input": {"format": {"type": "audio/pcmu"}}}}, "audio/pcmu", None),
        (False, {"audio": {"input": {"format": {"type": "audio/pcma"}}}}, "audio/pcma", None),
        (True, {"input_audio_format": "g711_ulaw"}, None, "g711_ulaw"),
        (True, {"input_audio_format": "g711_alaw"}, None, "g711_alaw"),
    ):
        norm_g711 = DashScopeRealtimeNormalizer(
            model="qwen3.8-omni-flash-realtime",
            client_wants_beta=client_wants_beta,
        )
        patched_g711_session = norm_g711.patch_outgoing_session(session_patch)
        assert patched_g711_session["input_audio_format"] == "pcm"

        raw_g711 = b"\xff\x80\x7f\x00" * 40  # 160 bytes @ 8 kHz = 20 ms
        g711_frame = base64.b64encode(raw_g711).decode("ascii")
        out_g711 = norm_g711.patch_outgoing_event({"type": "input_audio_buffer.append", "audio": g711_frame})
        assert out_g711 is not None
        pcm_bytes = base64.b64decode(out_g711["audio"])
        assert len(pcm_bytes) == len(raw_g711) * 4  # 8 kHz 8-bit -> 16 kHz 16-bit (320 samples = 640 bytes)
        pcm_samples = _pcm16_samples(pcm_bytes)
        if expected_ga_type == "audio/pcmu" or expected_beta_name == "g711_ulaw":
            # ITU-T u-law: 0xFF -> 0, 0x80 -> +32124, midpoint -> 16062
            assert pcm_samples[:4] == [0, 0, 16062, 32124]
        else:
            # ITU-T A-law: 0xFF -> +848, 0x80 -> +5504, midpoint -> +3176
            assert pcm_samples[:4] == [848, 848, 3176, 5504]

        # Splitting the same frame across two append calls yields identical interpolated PCM
        norm_g711.patch_outgoing_event({"type": "input_audio_buffer.clear"})
        part1 = norm_g711.patch_outgoing_event(
            {"type": "input_audio_buffer.append", "audio": base64.b64encode(raw_g711[:3]).decode("ascii")}
        )
        part2 = norm_g711.patch_outgoing_event(
            {"type": "input_audio_buffer.append", "audio": base64.b64encode(raw_g711[3:]).decode("ascii")}
        )
        assert part1 is not None and part2 is not None
        assert base64.b64decode(part1["audio"]) + base64.b64decode(part2["audio"]) == pcm_bytes

        g711_item = norm_g711.patch_outgoing_event(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_audio", "audio": g711_frame}],
                },
            }
        )
        assert g711_item is not None
        assert len(base64.b64decode(g711_item["item"]["content"][0]["audio"])) == len(raw_g711) * 4

        echoed = norm_g711.normalize({"type": "session.updated", "session": {"input_audio_format": "pcm"}})
        if client_wants_beta:
            assert echoed["session"]["input_audio_format"] == expected_beta_name
        else:
            assert echoed["session"]["audio"]["input"]["format"] == {"type": expected_ga_type}

    with pytest.raises(ValueError, match="output_audio_format"):
        norm_16k.patch_outgoing_session({"output_audio_format": "g711_ulaw"})
    with pytest.raises(ValueError, match="output_audio_format"):
        norm_16k.patch_outgoing_event(
            {"type": "response.create", "response": {"audio": {"output": {"format": {"type": "audio/pcmu"}}}}}
        )
    with pytest.raises(ValueError, match="mono audio"):
        norm_16k.patch_outgoing_session({"audio": {"input": {"format": {"type": "audio/pcmu", "channels": 2}}}})

    norm_24k = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime")
    norm_24k.patch_outgoing_session({"modalities": ["audio", "text"]})
    frame_24k = base64.b64encode(_pcm16_bytes([2000] * 480)).decode("ascii")
    out_24k = norm_24k.patch_outgoing_event({"type": "input_audio_buffer.append", "audio": frame_24k})
    assert out_24k is not None
    decoded_samples = _pcm16_samples(base64.b64decode(out_24k["audio"]))
    assert len(decoded_samples) == 320
    assert decoded_samples[-1] == 2000


def test_session_event_ga_and_beta_normalization_and_plural_usage_preservation():
    normalizer = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime")

    # Flat DashScope session.created -> GA nested session advertising 24 kHz (matching default resampler)
    session_evt = normalizer.normalize(
        {
            "type": "session.created",
            "session": {
                "id": "sess_1",
                "modalities": ["text", "audio"],
                "voice": "Tina",
                "input_audio_format": "pcm",
                "output_audio_format": "pcm",
                "turn_detection": {"type": "server_vad", "silence_duration_ms": 800},
            },
        }
    )
    sess = session_evt["session"]
    assert sess["type"] == "realtime"
    assert sess["output_modalities"] == ["audio"]
    assert sess["audio"]["output"]["voice"] == "Tina"
    assert sess["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert sess["audio"]["output"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert sess["audio"]["input"]["turn_detection"] == {"type": "server_vad", "silence_duration_ms": 800}

    # Once client explicitly sets 16 kHz, session.updated advertises 16 kHz
    normalizer.patch_outgoing_session({"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}})
    updated_evt = normalizer.normalize(
        {
            "type": "session.updated",
            "session": {
                "id": "sess_1",
                "modalities": ["text", "audio"],
                "input_audio_format": "pcm",
                "output_audio_format": "pcm",
            },
        }
    )
    assert updated_evt["session"]["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 16000}

    # Beta clients keep flat session.created with DashScope "pcm" translated to OpenAI beta "pcm16"
    beta_norm = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime", client_wants_beta=True)
    raw_beta = {
        "type": "session.created",
        "session": {
            "id": "sess_beta",
            "modalities": ["text", "audio"],
            "input_audio_format": "pcm",
            "output_audio_format": "pcm",
        },
    }
    beta_out = beta_norm.normalize(raw_beta)
    assert beta_out["session"]["input_audio_format"] == "pcm16"
    assert beta_out["session"]["output_audio_format"] == "pcm16"

    # OpenAI Realtime Beta also uses singular input_token_details/output_token_details
    beta_done = beta_norm.normalize(
        {
            "type": "response.done",
            "response": {
                "id": "resp_beta_1",
                "usage": {
                    "total_tokens": 120,
                    "input_tokens": 80,
                    "output_tokens": 40,
                    "input_tokens_details": {"text_tokens": 20, "audio_tokens": 60},
                    "output_tokens_details": {"text_tokens": 10, "audio_tokens": 30},
                },
            },
        }
    )
    assert beta_done["response"]["usage"]["input_token_details"]["audio_tokens"] == 60
    assert beta_done["response"]["usage"]["output_token_details"]["audio_tokens"] == 30
    assert "input_tokens_details" not in beta_done["response"]["usage"]

    # response.create metadata round-trip + plural usage details preservation
    patched_req = normalizer.patch_outgoing_event(
        {
            "type": "response.create",
            "event_id": "voice_reply_1",
            "response": {
                "instructions": "Greet the user.",
                "output_modalities": ["audio"],
                "metadata": {"voice_reply_id": "voice_reply_1"},
            },
        }
    )
    assert patched_req is not None
    assert "metadata" not in patched_req["response"]

    created = normalizer.normalize(
        {
            "type": "response.created",
            "response": {"id": "resp_dash_1", "status": "in_progress", "usage": {}},
        }
    )
    assert created["response"]["metadata"] == {"voice_reply_id": "voice_reply_1"}
    assert created["response"]["usage"] is None

    delta = normalizer.normalize({"type": "response.audio.delta", "delta": "AAAA"})
    assert delta["type"] == "response.output_audio.delta"
    assert delta["item_id"] == "item_resp_dash_1"

    done = normalizer.normalize(
        {
            "type": "response.done",
            "response": {
                "id": "resp_dash_1",
                "usage": {
                    "total_tokens": 520,
                    "input_tokens": 300,
                    "output_tokens": 220,
                    "input_tokens_details": {"text_tokens": 50, "audio_tokens": 250},
                    "output_tokens_details": {"text_tokens": 20, "audio_tokens": 200},
                },
            },
        }
    )
    usage = done["response"]["usage"]
    assert usage["input_token_details"]["audio_tokens"] == 250
    assert usage["input_token_details"]["text_tokens"] == 50
    assert usage["output_token_details"]["audio_tokens"] == 200
    assert usage["output_token_details"]["text_tokens"] == 20


def test_model_price_map_declares_dashscope_qwen_realtime_limits_and_rates():
    with open("model_prices_and_context_window.json", encoding="utf-8") as f:
        primary_map = json.load(f)
    with open("litellm/model_prices_and_context_window_backup.json", encoding="utf-8") as f:
        backup_map = json.load(f)

    for key in (
        "dashscope/qwen3.8-omni-flash-realtime",
        "dashscope/cn-beijing/qwen3.8-omni-flash-realtime",
    ):
        primary = primary_map[key]
        backup = backup_map[key]
        assert primary == backup
        assert primary["mode"] == "realtime"
        assert primary["litellm_provider"] == "dashscope"
        assert primary["max_input_tokens"] > 0
        assert primary["max_output_tokens"] > 0
        assert primary["input_cost_per_token"] > 0
        assert primary["output_cost_per_token"] > 0
        assert primary["input_cost_per_audio_token"] > 0
        assert primary["output_cost_per_audio_token"] > 0

    beijing = primary_map["dashscope/cn-beijing/qwen3.8-omni-flash-realtime"]
    singapore = primary_map["dashscope/qwen3.8-omni-flash-realtime"]
    assert beijing["input_cost_per_audio_token"] != singapore["input_cost_per_audio_token"]


def test_dashscope_realtime_audio_token_cost_calculation():
    import litellm
    from litellm.cost_calculator import (
        RealtimeAPITokenUsageProcessor,
        handle_realtime_stream_cost_calculation,
    )
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
    from litellm.llms.dashscope.cost_calculator import cost_per_token as dashscope_cost_per_token

    test_model = "qwen3.8-omni-flash-realtime-test-controlled"
    litellm.register_model(
        {
            f"dashscope/{test_model}": {
                "litellm_provider": "dashscope",
                "mode": "realtime",
                "input_cost_per_token": 2.3e-07,
                "output_cost_per_token": 7e-07,
                "input_cost_per_audio_token": 9.3e-07,
                "output_cost_per_audio_token": 1.87e-06,
            },
            f"dashscope/cn-beijing/{test_model}": {
                "litellm_provider": "dashscope",
                "mode": "realtime",
                "input_cost_per_token": 2.12e-07,
                "output_cost_per_token": 6.36e-07,
                "input_cost_per_audio_token": 8.48e-07,
                "output_cost_per_audio_token": 1.696e-06,
            },
        }
    )

    normalizer = DashScopeRealtimeNormalizer(model=test_model)
    done_event = normalizer.normalize(
        {
            "type": "response.done",
            "response": {
                "id": "resp_cost_1",
                "usage": {
                    "total_tokens": 1300,
                    "input_tokens": 1000,
                    "output_tokens": 300,
                    "input_tokens_details": {"text_tokens": 200, "audio_tokens": 800},
                    "output_tokens_details": {"text_tokens": 100, "audio_tokens": 200},
                },
            },
        }
    )

    combined_usage = RealtimeAPITokenUsageProcessor.collect_and_combine_usage_from_realtime_stream_results(
        [done_event]
    )

    # Singapore / International rates
    sg_in = 200 * 2.3e-07 + 800 * 9.3e-07
    sg_out = 100 * 7e-07 + 200 * 1.87e-06
    sg_api_base = "wss://ws-sg123.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/realtime"
    sg_logging = LiteLLMLogging(
        model=f"dashscope/{test_model}",
        messages=[],
        stream=True,
        call_type="arealtime",
        start_time=None,
        litellm_call_id="call-sg",
        function_id="fn-sg",
    )
    sg_logging.pre_call(input=None, api_key="sk-test", additional_args={"api_base": sg_api_base})
    sg_prompt, sg_completion = dashscope_cost_per_token(
        model=test_model,
        usage=combined_usage,
        api_base=sg_api_base,
    )
    assert sg_prompt == pytest.approx(sg_in)
    assert sg_completion == pytest.approx(sg_out)
    sg_total = handle_realtime_stream_cost_calculation(
        results=[done_event],
        combined_usage_object=combined_usage,
        custom_llm_provider="dashscope",
        litellm_model_name=f"dashscope/{test_model}",
        litellm_logging_obj=sg_logging,
    )
    assert sg_total == pytest.approx(sg_in + sg_out)

    # China (Beijing) rates selected automatically from cn-beijing api_base (including provider-prefixed model names)
    bj_in = 200 * 2.12e-07 + 800 * 8.48e-07
    bj_out = 100 * 6.36e-07 + 200 * 1.696e-06
    bj_api_base = "wss://ws-bj123.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime"
    bj_logging = LiteLLMLogging(
        model=f"dashscope/{test_model}",
        messages=[],
        stream=True,
        call_type="arealtime",
        start_time=None,
        litellm_call_id="call-bj",
        function_id="fn-bj",
    )
    bj_logging.pre_call(input=None, api_key="sk-test", additional_args={"api_base": bj_api_base})
    bj_prompt, bj_completion = dashscope_cost_per_token(
        model=f"dashscope/{test_model}",
        usage=combined_usage,
        api_base=bj_api_base,
    )
    assert bj_prompt == pytest.approx(bj_in)
    assert bj_completion == pytest.approx(bj_out)
    bj_total = handle_realtime_stream_cost_calculation(
        results=[done_event],
        combined_usage_object=combined_usage,
        custom_llm_provider="dashscope",
        litellm_model_name=f"dashscope/{test_model}",
        litellm_logging_obj=bj_logging,
    )
    assert bj_total == pytest.approx(bj_in + bj_out)
    assert bj_total < sg_total


@pytest.mark.asyncio
async def test_dashscope_streaming_suppresses_spurious_response_create_without_guardrails():
    from unittest.mock import AsyncMock, MagicMock

    from websockets.exceptions import ConnectionClosed

    from litellm.litellm_core_utils.realtime_streaming import RealTimeStreaming

    client_ws = MagicMock()
    client_ws.scope = {"headers": []}
    client_ws.send_text = AsyncMock()

    completed = json.dumps(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "transcript": "你好",
            "item_id": "item_cn_1",
        }
    ).encode()

    backend_ws = MagicMock()
    backend_ws.recv = AsyncMock(side_effect=[completed, ConnectionClosed(None, None)])
    backend_ws.send = AsyncMock()

    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    logging_obj.dispatch_success_handlers = AsyncMock()

    streaming = RealTimeStreaming(
        client_ws,
        backend_ws,
        logging_obj,
        model="qwen3.8-omni-flash-realtime",
        backend_uses_beta_protocol=True,
        event_normalizer=DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime"),
    )
    await streaming.backend_to_client_send_messages()

    client_ws.send_text.assert_awaited_once()
    sent_to_backend = [json.loads(call.args[0]) for call in backend_ws.send.call_args_list if call.args]
    assert all(evt.get("type") != "response.create" for evt in sent_to_backend)


def test_guardrail_flat_create_response_false_preserved_over_nested_turn_detection():
    normalizer = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime")
    patched = normalizer.patch_outgoing_session(
        {
            "type": "realtime",
            "turn_detection": {"create_response": False},
            "audio": {
                "input": {
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.6,
                        "silence_duration_ms": 500,
                        "create_response": True,
                    }
                }
            },
        }
    )
    assert patched["turn_detection"] == {
        "type": "server_vad",
        "threshold": 0.6,
        "silence_duration_ms": 500,
        "create_response": False,
    }


def test_ga_normalizer_maps_assistant_content_types_and_preserves_metadata_order():
    ga_norm = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime")

    # 1. Nested assistant content types (text/audio -> output_text/output_audio) for GA clients
    added_item = ga_norm.normalize(
        {
            "type": "response.output_item.added",
            "item": {
                "id": "item_a1",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "audio", "transcript": "hi"}, {"type": "text", "text": "hi"}],
            },
        }
    )
    assert [c["type"] for c in added_item["item"]["content"]] == ["output_audio", "output_text"]

    part_done = ga_norm.normalize(
        {
            "type": "response.content_part.done",
            "part": {"type": "audio", "transcript": "hi"},
        }
    )
    assert part_done["part"]["type"] == "output_audio"

    # User items must keep input_* content types untouched
    user_item = ga_norm.normalize(
        {
            "type": "conversation.item.created",
            "item": {
                "id": "item_u1",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hello"}],
            },
        }
    )
    assert user_item["item"]["content"][0]["type"] == "input_text"

    # 2. Metadata-free response.create followed by metadata-bearing response.create
    ga_norm.patch_outgoing_event({"type": "response.create", "event_id": "evt_plain"})
    ga_norm.patch_outgoing_event(
        {
            "type": "response.create",
            "event_id": "evt_meta",
            "response": {"metadata": {"turn": "second"}},
        }
    )
    first_created = ga_norm.normalize({"type": "response.created", "response": {"id": "resp_1"}})
    assert "metadata" not in first_created["response"]

    second_created = ga_norm.normalize({"type": "response.created", "response": {"id": "resp_2"}})
    assert second_created["response"]["metadata"] == {"turn": "second"}

    second_done = ga_norm.normalize(
        {
            "type": "response.done",
            "response": {
                "id": "resp_2",
                "output": [
                    {
                        "id": "item_a2",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "audio", "transcript": "ok"}],
                    }
                ],
            },
        }
    )
    assert second_done["response"]["metadata"] == {"turn": "second"}
    assert second_done["response"]["output"][0]["content"][0]["type"] == "output_audio"

    # 3. Speech starting before manual response.created must not drop its queued metadata,
    # while auto-VAD speech_stopped response must not steal a subsequent explicit request's metadata
    ga_norm.patch_outgoing_event(
        {
            "type": "response.create",
            "event_id": "evt_before_speech",
            "response": {"metadata": {"turn": "greeting"}},
        }
    )
    ga_norm.normalize({"type": "input_audio_buffer.speech_started"})
    greeting_created = ga_norm.normalize({"type": "response.created", "response": {"id": "resp_greet"}})
    assert greeting_created["response"]["metadata"] == {"turn": "greeting"}

    ga_norm.normalize({"type": "input_audio_buffer.speech_stopped"})
    ga_norm.patch_outgoing_event(
        {
            "type": "response.create",
            "event_id": "evt_after_vad",
            "response": {"metadata": {"turn": "explicit"}},
        }
    )
    vad_created = ga_norm.normalize({"type": "response.created", "response": {"id": "resp_vad"}})
    assert "metadata" not in vad_created["response"]
    explicit_created = ga_norm.normalize({"type": "response.created", "response": {"id": "resp_exp"}})
    assert explicit_created["response"]["metadata"] == {"turn": "explicit"}

    # 4. Rejected response.create without client event_id gets a synthetic id and is evicted on error
    rejected_req = ga_norm.patch_outgoing_event(
        {"type": "response.create", "response": {"metadata": {"turn": "rejected"}}}
    )
    assert rejected_req is not None and isinstance(rejected_req.get("event_id"), str)
    ga_norm.patch_outgoing_event(
        {"type": "response.create", "response": {"metadata": {"turn": "survivor"}}}
    )
    ga_norm.normalize({"type": "error", "error": {"event_id": rejected_req["event_id"], "message": "busy"}})
    survivor_created = ga_norm.normalize({"type": "response.created", "response": {"id": "resp_surv"}})
    assert survivor_created["response"]["metadata"] == {"turn": "survivor"}


@pytest.mark.asyncio
async def test_proxy_synthesized_response_create_enqueues_metadata_slot():
    from unittest.mock import AsyncMock, MagicMock

    from litellm.litellm_core_utils.realtime_streaming import RealTimeStreaming

    client_ws = MagicMock()
    client_ws.scope = {"headers": []}
    client_ws.send_text = AsyncMock()
    backend_ws = MagicMock()
    backend_ws.send = AsyncMock()
    normalizer = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime")

    streaming = RealTimeStreaming(
        client_ws,
        backend_ws,
        MagicMock(),
        model="qwen3.8-omni-flash-realtime",
        backend_uses_beta_protocol=True,
        event_normalizer=normalizer,
    )
    streaming._has_audio_transcription_guardrails = MagicMock(return_value=True)
    streaming.run_realtime_guardrails = AsyncMock(return_value=False)

    # Drive the real raw-backend transcription guardrail path that synthesizes response.create
    completed_evt = {
        "type": "conversation.item.input_audio_transcription.completed",
        "transcript": "hello",
        "item_id": "item_tr_1",
    }
    handled = await streaming._handle_raw_backend_message(completed_evt, json.dumps(completed_evt))
    assert handled is True

    sent_payloads = [json.loads(call.args[0]) for call in backend_ws.send.call_args_list if call.args]
    synth_creates = [evt for evt in sent_payloads if evt.get("type") == "response.create"]
    assert len(synth_creates) == 1
    assert isinstance(synth_creates[0].get("event_id"), str)

    normalizer.patch_outgoing_event(
        {
            "type": "response.create",
            "event_id": "client_meta_1",
            "response": {"metadata": {"turn": "client"}},
        }
    )

    synth_created = normalizer.normalize({"type": "response.created", "response": {"id": "resp_synth"}})
    assert "metadata" not in synth_created["response"]

    client_created = normalizer.normalize({"type": "response.created", "response": {"id": "resp_client"}})
    assert client_created["response"]["metadata"] == {"turn": "client"}


def test_conversation_item_create_remaps_client_item_id_roundtrip():
    normalizer = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime")

    # First item has no client id; second item carries a custom client item.id.
    patched_first = normalizer.patch_outgoing_event(
        {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "plain"}],
            },
        }
    )
    assert patched_first is not None
    assert isinstance(patched_first.get("event_id"), str) and patched_first["event_id"]

    patched_second = normalizer.patch_outgoing_event(
        {
            "event_id": "voice_result_inject_result_1",
            "type": "conversation.item.create",
            "item": {
                "id": "vio_result_1",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "task done"}],
            },
        }
    )
    assert patched_second is not None
    assert patched_second["event_id"] == "voice_result_inject_result_1"

    # First upstream echo must not steal the second item's client id.
    first_created = normalizer.normalize(
        {
            "type": "conversation.item.created",
            "item": {"id": "item_srv_1", "type": "message", "role": "user"},
        }
    )
    assert first_created["type"] == "conversation.item.added"
    assert first_created["item"]["id"] == "item_srv_1"

    # Second upstream echo remaps server id back to client id.
    second_created = normalizer.normalize(
        {
            "type": "conversation.item.created",
            "item": {"id": "item_srv_2", "type": "message", "role": "user"},
        }
    )
    assert second_created["type"] == "conversation.item.added"
    assert second_created["item"]["id"] == "vio_result_1"

    # Subsequent delete referencing client id translates to server id and back.
    delete_out = normalizer.patch_outgoing_event(
        {"type": "conversation.item.delete", "item_id": "vio_result_1"}
    )
    assert delete_out is not None
    assert delete_out["item_id"] == "item_srv_2"

    deleted_in = normalizer.normalize({"type": "conversation.item.deleted", "item_id": "item_srv_2"})
    assert deleted_in["item_id"] == "vio_result_1"


def test_vad_committed_and_assistant_output_items_do_not_steal_pending_client_item_id():
    normalizer = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime")

    normalizer.patch_outgoing_event(
        {
            "event_id": "evt_res_2",
            "type": "conversation.item.create",
            "item": {
                "id": "vio_result_2",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "result 2"}],
            },
        }
    )

    # Interleaved VAD-committed user audio item arrives first.
    normalizer.normalize({"type": "input_audio_buffer.committed", "item_id": "item_vad_99"})
    vad_created = normalizer.normalize(
        {
            "type": "conversation.item.created",
            "item": {"id": "item_vad_99", "type": "message", "role": "user"},
        }
    )
    assert vad_created["item"]["id"] == "item_vad_99"

    # Interleaved assistant output item arrives before client item confirmation.
    normalizer.normalize(
        {
            "type": "response.output_item.added",
            "item": {"id": "item_asst_55", "type": "message", "role": "assistant"},
        }
    )
    asst_created = normalizer.normalize(
        {
            "type": "conversation.item.created",
            "item": {"id": "item_asst_55", "type": "message", "role": "assistant"},
        }
    )
    assert asst_created["item"]["id"] == "item_asst_55"

    # Now the actual confirmation for vio_result_2 arrives and gets remapped.
    client_created = normalizer.normalize(
        {
            "type": "conversation.item.created",
            "item": {"id": "item_srv_res_2", "type": "message", "role": "user"},
        }
    )
    assert client_created["item"]["id"] == "vio_result_2"


def test_conversation_item_create_error_evicts_failed_entry():
    normalizer = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime")

    failed_evt = normalizer.patch_outgoing_event(
        {
            "type": "conversation.item.create",
            "item": {"id": "vio_bad", "type": "message", "role": "user"},
        }
    )
    assert failed_evt is not None
    normalizer.patch_outgoing_event(
        {
            "event_id": "evt_good",
            "type": "conversation.item.create",
            "item": {"id": "vio_good", "type": "message", "role": "user"},
        }
    )

    normalizer.normalize(
        {
            "type": "error",
            "error": {"message": "bad item", "event_id": failed_evt["event_id"]},
        }
    )

    good_created = normalizer.normalize(
        {
            "type": "conversation.item.created",
            "item": {"id": "item_srv_good", "type": "message", "role": "user"},
        }
    )
    assert good_created["item"]["id"] == "vio_good"

    # Malformed non-string/unhashable event types pass through without crashing the session.
    malformed = normalizer.patch_outgoing_event({"type": ["invalid"], "payload": 1})
    assert malformed == {"type": ["invalid"], "payload": 1}

    # Guardrail VAD gate disables auto-VAD metadata slot enqueueing, and GA response.audio flattens cleanly.
    gated_td = normalizer.gate_turn_detection({"type": "server_vad"})
    assert gated_td["create_response"] is False
    normalizer.normalize({"type": "input_audio_buffer.speech_stopped"})
    patched_resp = normalizer.patch_outgoing_event(
        {
            "type": "response.create",
            "response": {
                "metadata": {"trace": "ok"},
                "audio": {"output": {"voice": "marin", "format": {"type": "audio/pcm", "rate": 24000}}},
            },
        }
    )
    assert patched_resp is not None
    assert "audio" not in patched_resp["response"]
    assert patched_resp["response"]["voice"] == DEFAULT_DASHSCOPE_QWEN38_VOICE
    assert patched_resp["response"]["output_audio_format"] == "pcm"
    created_resp = normalizer.normalize({"type": "response.created", "response": {"id": "resp_gated_1"}})
    assert created_resp["response"]["metadata"] == {"trace": "ok"}


@pytest.mark.asyncio
async def test_transcription_guardrail_session_created_emits_valid_json_session_update():
    from unittest.mock import AsyncMock, MagicMock

    from litellm.litellm_core_utils.realtime_streaming import RealTimeStreaming

    client_ws = MagicMock()
    client_ws.scope = {"headers": []}
    client_ws.send_text = AsyncMock()
    backend_ws = MagicMock()
    backend_ws.send = AsyncMock()

    normalizer = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime")
    streaming = RealTimeStreaming(
        client_ws,
        backend_ws,
        MagicMock(),
        model="qwen3.8-omni-flash-realtime",
        backend_uses_beta_protocol=True,
        event_normalizer=normalizer,
    )
    streaming._has_audio_transcription_guardrails = MagicMock(return_value=True)

    session_created = {"type": "session.created", "session": {"id": "sess_guard_1", "input_audio_format": "pcm"}}
    handled = await streaming._handle_raw_backend_message(session_created, json.dumps(session_created))
    assert handled is True

    sent_payloads = [json.loads(call.args[0]) for call in backend_ws.send.call_args_list if call.args]
    gate_updates = [evt for evt in sent_payloads if evt.get("type") == "session.update"]
    assert len(gate_updates) == 1
    assert gate_updates[0]["session"]["turn_detection"]["create_response"] is False


@pytest.mark.asyncio
async def test_rate_limited_response_create_does_not_leak_metadata_to_next_response():
    from unittest.mock import AsyncMock, MagicMock

    from fastapi import WebSocketDisconnect

    from litellm.litellm_core_utils.realtime_streaming import RealTimeStreaming

    req_a = json.dumps({"type": "response.create", "event_id": "evt_a", "response": {"metadata": {"turn": "A"}}})
    req_b = json.dumps({"type": "response.create", "event_id": "evt_b", "response": {"metadata": {"turn": "B"}}})

    client_ws = MagicMock()
    client_ws.scope = {"headers": []}
    client_ws.receive_text = AsyncMock(side_effect=[req_a, req_b, WebSocketDisconnect()])
    client_ws.send_text = AsyncMock()
    backend_ws = MagicMock()
    backend_ws.send = AsyncMock()

    normalizer = DashScopeRealtimeNormalizer(model="qwen3.8-omni-flash-realtime")
    streaming = RealTimeStreaming(
        client_ws,
        backend_ws,
        MagicMock(),
        model="qwen3.8-omni-flash-realtime",
        backend_uses_beta_protocol=True,
        event_normalizer=normalizer,
    )
    streaming._refuses_turn_over_token_limit = AsyncMock(side_effect=[True, False])

    await streaming.client_ack_messages()

    sent_creates = [
        json.loads(call.args[0])
        for call in backend_ws.send.call_args_list
        if call.args and json.loads(call.args[0]).get("type") == "response.create"
    ]
    assert len(sent_creates) == 1
    assert sent_creates[0]["event_id"] == "evt_b"

    created = normalizer.normalize({"type": "response.created", "response": {"id": "resp_b"}})
    assert created["response"]["metadata"] == {"turn": "B"}
