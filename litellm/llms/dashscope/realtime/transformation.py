"""DashScope Qwen-Omni Realtime event and session normalizer.

DashScope's Qwen-Omni Realtime WebSocket API (``/api-ws/v1/realtime``) uses a
flat OpenAI-Realtime-Beta-like wire schema with several provider-specific
differences from OpenAI's Realtime GA/beta protocol:

  - Flat ``session.update`` fields (``modalities``, ``voice``,
    ``input_audio_format``, ``output_audio_format``, ``turn_detection``,
    ``instructions``, ``max_tokens``) instead of OpenAI GA's nested
    ``audio.input`` / ``audio.output`` / ``output_modalities`` / ``type: "realtime"``.
  - PCM wire value is ``"pcm"`` (16 kHz mono s16le input, 24 kHz mono s16le
    output). When a client streams 24 kHz PCM16 (OpenAI's default), the
    normalizer downsamples ``input_audio_buffer.append`` frames 24 kHz -> 16 kHz;
    clients that explicitly declare 16 kHz input pass through unchanged.
  - Model-specific default voices: ``Tina`` for Qwen3.8 / Qwen3.5 Omni Realtime
    and ``Cherry`` for legacy Qwen3 Omni Realtime (OpenAI stock voices such as
    ``marin`` / ``alloy`` are remapped to the model's default).
  - Beta-style server event names (``response.audio.delta``,
    ``response.audio_transcript.done``, ``conversation.item.created``), flat
    ``session.created`` / ``session.updated`` objects, plural
    ``input_tokens_details`` / ``output_tokens_details`` usage keys, and
    potentially omitted ``item_id`` / ``output_index`` / ``content_index``.

``DashScopeRealtimeNormalizer`` is plugged into ``RealTimeStreaming`` at
handler construction time so all DashScope adaptation stays isolated here.
"""

from __future__ import annotations

import array
import base64
import re
import sys
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Final

from litellm._logging import verbose_logger

DEFAULT_DASHSCOPE_QWEN38_VOICE: Final[str] = "Tina"
DEFAULT_DASHSCOPE_LEGACY_VOICE: Final[str] = "Cherry"
DEFAULT_DASHSCOPE_TRANSCRIPTION_MODEL: Final[str] = "qwen3-asr-flash-realtime"

OPENAI_STOCK_REALTIME_VOICES: Final[frozenset[str]] = frozenset(
    {"alloy", "ash", "ballad", "cedar", "coral", "echo", "marin", "sage", "shimmer", "verse"}
)

_OPENAI_TRANSCRIPTION_MODEL_PREFIXES: Final[tuple[str, ...]] = (
    "gpt-",
    "whisper-",
)

_DASHSCOPE_TO_GA_EVENT_TYPES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "conversation.item.created": "conversation.item.added",
        "response.audio.delta": "response.output_audio.delta",
        "response.audio.done": "response.output_audio.done",
        "response.audio_transcript.delta": "response.output_audio_transcript.delta",
        "response.audio_transcript.done": "response.output_audio_transcript.done",
        "response.text.delta": "response.output_text.delta",
        "response.text.done": "response.output_text.done",
    }
)

_BETA_TO_GA_ASSISTANT_CONTENT_TYPES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "text": "output_text",
        "audio": "output_audio",
    }
)

_EVENTS_NEEDING_OUTPUT_INDEX: Final[frozenset[str]] = frozenset(
    {
        "response.output_item.added",
        "response.output_item.done",
        "response.content_part.added",
        "response.content_part.done",
        "response.output_text.delta",
        "response.output_text.done",
        "response.output_audio_transcript.delta",
        "response.output_audio_transcript.done",
        "response.output_audio.delta",
        "response.output_audio.done",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
    }
)

_EVENTS_NEEDING_CONTENT_INDEX: Final[frozenset[str]] = frozenset(
    {
        "response.content_part.added",
        "response.content_part.done",
        "response.output_text.delta",
        "response.output_text.done",
        "response.output_audio_transcript.delta",
        "response.output_audio_transcript.done",
        "response.output_audio.delta",
        "response.output_audio.done",
    }
)

_EVENTS_NEEDING_ITEM_ID: Final[frozenset[str]] = frozenset(
    {
        "response.output_audio.delta",
        "response.output_audio.done",
        "response.output_audio_transcript.delta",
        "response.output_audio_transcript.done",
        "response.output_text.delta",
        "response.output_text.done",
    }
)

_PASSTHROUGH_SESSION_KEYS: Final[tuple[str, ...]] = (
    "instructions",
    "tools",
    "tool_choice",
    "temperature",
    "speech_rate",
    "smooth_output",
    "enable_search",
)

_EMPTY_MAPPING: Final[Mapping[str, Any]] = MappingProxyType({})
_DEFAULT_TOKEN_DETAILS: Final[tuple[tuple[str, int], ...]] = (
    ("cached_tokens", 0),
    ("text_tokens", 0),
    ("audio_tokens", 0),
)

_MAX_PENDING_RESPONSE_METADATA: Final[int] = 16
_MAX_PENDING_CREATED_ITEMS: Final[int] = 512
_MAX_TRACKED_SERVER_ITEM_IDS: Final[int] = 64
_MAX_REMAPPED_ITEM_IDS: Final[int] = 512
_CLIENT_ITEM_ID_OUTGOING_EVENTS: Final[frozenset[str]] = frozenset(
    {
        "conversation.item.delete",
        "conversation.item.truncate",
        "conversation.item.retrieve",
    }
)
_SERVER_ITEM_ID_INCOMING_EVENTS: Final[frozenset[str]] = frozenset(
    {
        "conversation.item.deleted",
        "conversation.item.truncated",
        "conversation.item.input_audio_transcription.completed",
        "conversation.item.input_audio_transcription.failed",
    }
)
_QWEN_MODERN_RE: Final[re.Pattern[str]] = re.compile(r"(?:^|/)qwen3\.(?:5|8)\b", re.IGNORECASE)


def default_dashscope_voice_for_model(model: str) -> str:
    """Return the documented default voice for a DashScope Qwen-Omni Realtime model.

    Qwen3.8 and Qwen3.5 Omni Realtime default to ``Tina`` (``Cherry`` is only
    supported by the older Qwen3 Omni Realtime family).
    """
    if _QWEN_MODERN_RE.search(model or ""):
        return DEFAULT_DASHSCOPE_QWEN38_VOICE
    if model and "qwen3-omni" in model.lower():
        return DEFAULT_DASHSCOPE_LEGACY_VOICE
    return DEFAULT_DASHSCOPE_QWEN38_VOICE


def _clamp_int16(value: int) -> int:
    if value > 32767:
        return 32767
    if value < -32768:
        return -32768
    return value


def _to_json_dict(items: tuple[tuple[str, Any], ...]) -> dict[str, Any]:  # mutable-ok: json.dumps requires dict
    return dict(items)


def _as_json_dict(mapping: Mapping[str, Any]) -> dict[str, Any]:  # mutable-ok: json.dumps requires dict
    return mapping if isinstance(mapping, dict) else _to_json_dict(tuple(mapping.items()))


_G711_AUDIO_FORMATS: Final[frozenset[str]] = frozenset({"g711_ulaw", "g711_alaw"})
_G711_TO_GA_MEDIA_TYPES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "g711_ulaw": "audio/pcmu",
        "g711_alaw": "audio/pcma",
    }
)


def _ulaw_byte_to_int16(byte_val: int) -> int:
    u: Final = (~byte_val) & 0xFF
    sign: Final = u & 0x80
    exponent: Final = (u >> 4) & 0x07
    mantissa: Final = u & 0x0F
    magnitude: Final = (((mantissa << 3) + 0x84) << exponent) - 0x84
    return -magnitude if sign else magnitude


def _alaw_byte_to_int16(byte_val: int) -> int:
    a: Final = byte_val ^ 0x55
    sign: Final = a & 0x80
    exponent: Final = (a >> 4) & 0x07
    mantissa: Final = a & 0x0F
    magnitude: Final = ((mantissa << 4) + 8) if exponent == 0 else (((mantissa << 4) + 0x108) << (exponent - 1))
    return magnitude if sign else -magnitude


_ULAW_DECODE_TABLE: Final[tuple[int, ...]] = tuple(_ulaw_byte_to_int16(b) for b in range(256))
_ALAW_DECODE_TABLE: Final[tuple[int, ...]] = tuple(_alaw_byte_to_int16(b) for b in range(256))


class _G711ToPcm16kTranscoder:
    """Stateful ITU-T G.711 (8 kHz u-law/A-law) to 16 kHz mono s16le PCM transcoder."""

    def __init__(self, codec: str) -> None:
        self._table: Final[tuple[int, ...]] = _ULAW_DECODE_TABLE if codec == "g711_ulaw" else _ALAW_DECODE_TABLE
        self._has_prev: bool = False
        self._prev: int = 0

    def reset(self) -> None:
        self._has_prev = False
        self._prev = 0

    def process(self, g711_bytes: bytes) -> bytes:
        if not g711_bytes:
            return b""
        table: Final = self._table
        out: Final = array.array("h")
        prev = self._prev  # rebind-ok: sliding sample state for 1:2 interpolation
        has_prev = self._has_prev  # rebind-ok: tracks first sample in stream
        for b in g711_bytes:
            sample: Final = table[b]
            mid: Final = _clamp_int16((prev + sample + 1) >> 1) if has_prev else sample
            out.append(mid)
            out.append(sample)
            prev = sample
            has_prev = True
        self._prev = prev
        self._has_prev = has_prev
        if sys.byteorder == "big":
            out.byteswap()
        return out.tobytes()


class _Pcm16Downsampler24kTo16k:
    """Stateful 3:2 mono signed 16-bit LE PCM downsampler (24 kHz -> 16 kHz)."""

    def __init__(self) -> None:
        self._carry: tuple[int, ...] = ()
        self._prev: int = 0

    def reset(self) -> None:
        self._carry = ()
        self._prev = 0

    def process(self, pcm_bytes: bytes) -> bytes:
        usable_len: Final = len(pcm_bytes) & ~1
        if usable_len == 0:
            return b""

        samples: Final = array.array("h")
        samples.frombytes(pcm_bytes[:usable_len])
        if sys.byteorder == "big":
            samples.byteswap()

        buf: Final[tuple[int, ...]] = (*self._carry, *samples) if self._carry else tuple(samples)
        total: Final = len(buf)
        triples: Final = total // 3
        if triples == 0:
            self._carry = buf
            return b""

        out: Final = array.array("h")
        prev = self._prev  # rebind-ok: sliding filter state across samples in frame
        limit: Final = triples * 3
        for idx in range(0, limit, 3):
            s0: Final = buf[idx]
            s1: Final = buf[idx + 1]
            s2: Final = buf[idx + 2]
            # 3-tap anti-aliasing [0.25, 0.5, 0.25] at t=0 and midpoint at t=1.5
            y0: Final = _clamp_int16((prev + (s0 << 1) + s1 + 2) >> 2)
            y1: Final = _clamp_int16((s1 + s2 + 1) >> 1)
            out.append(y0)
            out.append(y1)
            prev = s2

        self._prev = prev
        self._carry = buf[limit:]

        if sys.byteorder == "big":
            out.byteswap()
        return out.tobytes()


class DashScopeRealtimeNormalizer:
    """Per-session normalizer adapting OpenAI Realtime traffic to DashScope Qwen-Omni."""

    def __init__(self, model: str = "", *, client_wants_beta: bool = False) -> None:
        self._model: str = model or ""
        self._client_wants_beta: bool = bool(client_wants_beta)
        self._default_voice: str = default_dashscope_voice_for_model(self._model)
        self._client_input_sample_rate: int = 24000
        self._client_input_channels: int = 1
        self._client_input_audio_format: str = "pcm"
        self._voice_configured: bool = False
        self._in_format_configured: bool = False
        self._out_format_configured: bool = False
        self._auto_vad_enabled: bool = True
        self._downsampler = _Pcm16Downsampler24kTo16k()
        self._g711_transcoder: _G711ToPcm16kTranscoder | None = None
        self._current_response_id: str | None = None
        self._current_output_item_id: str | None = None
        self._response_create_seq: int = 0
        self._item_create_seq: int = 0
        self._pending_response_metadata: tuple[tuple[str | None, Mapping[str, Any] | None], ...] = ()
        self._metadata_by_response_id: dict[str, Mapping[str, Any]] = {}  # mutable-ok: bounded per-session cache
        self._pending_created_items: tuple[tuple[str, str | None, str | None, str | None], ...] = ()
        self._committed_audio_item_ids: tuple[str, ...] = ()
        self._output_item_ids: tuple[str, ...] = ()
        self._client_to_server_item_id: dict[str, str] = {}  # mutable-ok: bounded per-session cache
        self._server_to_client_item_id: dict[str, str] = {}  # mutable-ok: bounded per-session cache

    # -----------------------------------------------------------------------
    # Public interface consumed by RealTimeStreaming
    # -----------------------------------------------------------------------

    def should_drop(self, event: object) -> bool:
        return isinstance(event, Mapping) and event.get("type") == "ping"

    def gate_turn_detection(
        self,
        turn_detection: object,
        /,
    ) -> dict[str, object]:  # mutable-ok: RealTimeStreaming serializes returned dict with json.dumps
        self._auto_vad_enabled = False
        base: Final = self._normalize_turn_detection(turn_detection)
        if base is None:
            return _to_json_dict((("type", "server_vad"), ("create_response", False)))
        return _to_json_dict((*base.items(), ("create_response", False)))

    @property
    def deletes_conversation_items(self) -> bool:
        return True

    def patch_outgoing_session(
        self,
        session: Mapping[str, Any],
    ) -> dict[str, Any]:  # mutable-ok: json.dumps requires dict
        """Translate an OpenAI beta or GA ``session.update.session`` into DashScope's flat schema."""
        audio: Final = session.get("audio")
        audio_input: Final[Mapping[str, Any]] = (
            audio["input"] if isinstance(audio, Mapping) and isinstance(audio.get("input"), Mapping) else _EMPTY_MAPPING
        )
        audio_output: Final[Mapping[str, Any]] = (
            audio["output"]
            if isinstance(audio, Mapping) and isinstance(audio.get("output"), Mapping)
            else _EMPTY_MAPPING
        )

        # Validate output audio format early before mutating any session input state.
        has_out_fmt: Final = "format" in audio_output or "output_audio_format" in session
        raw_out_fmt: Final = (
            audio_output.get("format") if "format" in audio_output else session.get("output_audio_format")
        )
        normalized_out_fmt: Final = self._normalize_audio_format(raw_out_fmt) if has_out_fmt else "pcm"
        if has_out_fmt and normalized_out_fmt in _G711_AUDIO_FORMATS:
            raise ValueError(
                f"DashScope Realtime does not support output_audio_format='{normalized_out_fmt}'; use pcm/pcm16."
            )

        self._detect_client_input_audio_params(session, audio_input)

        # 1. Modalities: DashScope expects flat ["text", "audio"] or ["text"]
        raw_modalities: Final = (
            session["modalities"] if session.get("modalities") is not None else session.get("output_modalities")
        )
        normalized_modalities: Final = self._normalize_modalities(raw_modalities)
        wants_audio_output: Final = bool(normalized_modalities and "audio" in normalized_modalities)
        modality_items: Final[tuple[tuple[str, Any], ...]] = (
            (("modalities", list(normalized_modalities)),)
            if normalized_modalities is not None
            else ()
        )

        # 2. Voice: replace OpenAI stock voices with the model's DashScope default
        raw_voice: Final = audio_output.get("voice") if "voice" in audio_output else session.get("voice")
        voice_items: Final[tuple[tuple[str, Any], ...]]
        if isinstance(raw_voice, str) and raw_voice.strip():
            voice_items = (("voice", self._normalize_voice(raw_voice.strip())),)
            self._voice_configured = True
        elif wants_audio_output and not self._voice_configured:
            voice_items = (("voice", self._default_voice),)
            self._voice_configured = True
        else:
            voice_items = ()

        # 3. Audio formats: DashScope accepts flat "pcm" (16 kHz mono) or nested
        # audio.input.format for native 16 kHz multi-channel PCM. G.711 input is
        # transcoded to 16 kHz PCM16 on the fly because DashScope's audio decoder
        # rejects compressed G.711 frames.
        has_in_fmt: Final = "format" in audio_input or "input_audio_format" in session
        has_channel_or_rate_override: Final = any(
            k in session for k in ("input_audio_channels", "channels", "input_audio_sample_rate", "sample_rate")
        )
        in_fmt_items: Final[tuple[tuple[str, Any], ...]]
        if has_in_fmt or has_channel_or_rate_override or (wants_audio_output and not self._in_format_configured):
            raw_in_fmt: Final = (
                audio_input.get("format")
                if "format" in audio_input
                else (
                    session.get("input_audio_format")
                    if "input_audio_format" in session
                    else self._client_input_audio_format
                )
            )
            normalized_in_fmt: Final = self._normalize_audio_format(raw_in_fmt)
            self._client_input_audio_format = normalized_in_fmt
            self._in_format_configured = True
            if normalized_in_fmt in _G711_AUDIO_FORMATS:
                self._downsampler.reset()
                self._g711_transcoder = _G711ToPcm16kTranscoder(normalized_in_fmt)
                in_fmt_items = (("input_audio_format", "pcm"),)
            else:
                self._g711_transcoder = None
                if normalized_in_fmt != "pcm":
                    self._downsampler.reset()
                    in_fmt_items = (("input_audio_format", normalized_in_fmt),)
                elif self._client_input_channels > 1:
                    self._downsampler.reset()
                    in_fmt_items = (
                        (
                            "audio",
                            _to_json_dict(
                                (
                                    (
                                        "input",
                                        _to_json_dict(
                                            (
                                                (
                                                    "format",
                                                    _to_json_dict(
                                                        (
                                                            ("type", "pcm"),
                                                            ("sample_rate", self._client_input_sample_rate),
                                                            ("channels", self._client_input_channels),
                                                        )
                                                    ),
                                                ),
                                            )
                                        ),
                                    ),
                                )
                            ),
                        ),
                    )
                else:
                    in_fmt_items = (("input_audio_format", "pcm"),)
        else:
            in_fmt_items = ()

        out_fmt_items: Final[tuple[tuple[str, Any], ...]]
        if has_out_fmt or (wants_audio_output and not self._out_format_configured):
            out_fmt_items = (("output_audio_format", normalized_out_fmt),)
            self._out_format_configured = True
        else:
            out_fmt_items = ()

        # 4. Turn detection: DashScope supports server_vad (or null for manual mode).
        # Preserve guardrail overrides (`create_response: False`) even when injected
        # onto the flat `session["turn_detection"]` alongside a nested GA block.
        has_nested_td: Final = "turn_detection" in audio_input
        has_flat_td: Final = "turn_detection" in session
        td_items: Final[tuple[tuple[str, Any], ...]]
        if has_nested_td or has_flat_td:
            nested_td: Final = audio_input.get("turn_detection") if has_nested_td else None
            flat_td: Final = session.get("turn_detection") if has_flat_td else None
            raw_td: Final = nested_td if has_nested_td else flat_td
            base_td: Final = self._normalize_turn_detection(raw_td)
            force_no_auto: Final = isinstance(flat_td, Mapping) and flat_td.get("create_response") is False
            normalized_td: Final = (
                _to_json_dict((*base_td.items(), ("create_response", False)))
                if base_td is not None and force_no_auto
                else base_td
            )
            td_items = (("turn_detection", normalized_td),)
            self._auto_vad_enabled = normalized_td is not None and normalized_td.get("create_response") is not False
        else:
            td_items = ()

        # 5. Input transcription: forward explicit null to disable; drop OpenAI-only model names
        has_trans: Final = "transcription" in audio_input or "input_audio_transcription" in session
        trans_items: Final[tuple[tuple[str, Any], ...]]
        if has_trans:
            raw_trans: Final = (
                audio_input.get("transcription")
                if "transcription" in audio_input
                else session.get("input_audio_transcription")
            )
            if raw_trans is None:
                trans_items = (("input_audio_transcription", None),)
            else:
                normalized_trans: Final = self._normalize_transcription(raw_trans)
                trans_items = (("input_audio_transcription", normalized_trans),) if normalized_trans is not None else ()
        else:
            trans_items = ()

        # 6. Output token cap: OpenAI max_output_tokens / max_response_output_tokens -> DashScope max_tokens
        max_tokens: Final = self._normalize_max_tokens(session)
        max_token_items: Final[tuple[tuple[str, Any], ...]] = (
            (("max_tokens", max_tokens),) if max_tokens is not None else ()
        )

        # 7. Pass through supported top-level fields
        passthrough_items: Final = tuple(
            (key, session[key])
            for key in _PASSTHROUGH_SESSION_KEYS
            if key in session and session[key] is not None
        )

        return _to_json_dict(
            (
                *modality_items,
                *voice_items,
                *in_fmt_items,
                *out_fmt_items,
                *td_items,
                *trans_items,
                *max_token_items,
                *passthrough_items,
            )
        )

    def patch_outgoing_event(
        self,
        event: Mapping[str, Any],
    ) -> dict[str, Any] | None:  # mutable-ok: RealTimeStreaming serializes returned dict
        """Adapt non-session client events before forwarding to DashScope."""
        event_type: Final = event.get("type")
        if not isinstance(event_type, str):
            return _as_json_dict(event)

        if event_type == "input_audio_buffer.append":
            audio_b64: Final = event.get("audio")
            if not isinstance(audio_b64, str) or not audio_b64:
                return _as_json_dict(event)
            if self._client_input_audio_format in _G711_AUDIO_FORMATS and self._g711_transcoder is not None:
                try:
                    raw_g711: Final = base64.b64decode(audio_b64)
                except Exception:
                    return _as_json_dict(event)
                pcm_16k: Final = self._g711_transcoder.process(raw_g711)
                if not pcm_16k:
                    return None
                return _to_json_dict((*event.items(), ("audio", base64.b64encode(pcm_16k).decode("ascii"))))
            if (
                self._client_input_audio_format != "pcm"
                or self._client_input_sample_rate != 24000
                or self._client_input_channels != 1
            ):
                return _as_json_dict(event)
            try:
                raw_pcm: Final = base64.b64decode(audio_b64)
            except Exception:
                return _as_json_dict(event)
            resampled: Final = self._downsampler.process(raw_pcm)
            if not resampled:
                return None
            return _to_json_dict((*event.items(), ("audio", base64.b64encode(resampled).decode("ascii"))))

        if event_type in ("input_audio_buffer.clear", "input_audio_buffer.commit"):
            self._downsampler.reset()
            if self._g711_transcoder is not None:
                self._g711_transcoder.reset()
            return _as_json_dict(event)

        if event_type == "conversation.item.create":
            return self._patch_outgoing_conversation_item_create(event)

        if event_type in _CLIENT_ITEM_ID_OUTGOING_EVENTS:
            item_id: Final = event.get("item_id")
            if isinstance(item_id, str) and item_id in self._client_to_server_item_id:
                return _to_json_dict((*event.items(), ("item_id", self._client_to_server_item_id[item_id])))
            return _as_json_dict(event)

        if event_type == "response.create":
            return self._patch_outgoing_response_create(event)

        return _as_json_dict(event)

    def normalize(
        self,
        event: Mapping[str, Any],
    ) -> dict[str, Any]:  # mutable-ok: RealTimeStreaming stores and serializes returned dict
        """Normalize DashScope upstream events into OpenAI Realtime GA/beta shape."""
        raw_event_type: Final = str(event.get("type") or "")
        event_type: Final = _DASHSCOPE_TO_GA_EVENT_TYPES.get(raw_event_type, raw_event_type)
        base_event: Final[dict[str, Any]] = (  # mutable-ok: JSON event payload
            _to_json_dict((*event.items(), ("type", event_type)))
            if event_type != raw_event_type
            else _as_json_dict(event)
        )

        if event_type in ("session.created", "session.updated"):
            return self._normalize_session_event(base_event)

        if event_type == "input_audio_buffer.speech_stopped":
            if self._auto_vad_enabled:
                self._enqueue_pending_metadata(None, None)
            return base_event

        if event_type == "input_audio_buffer.committed":
            committed_id: Final = base_event.get("item_id")
            if isinstance(committed_id, str) and committed_id:
                self._committed_audio_item_ids = (*self._committed_audio_item_ids, committed_id)[
                    -_MAX_TRACKED_SERVER_ITEM_IDS:
                ]
            return self._remap_previous_item_id(base_event)

        if event_type == "error":
            err: Final = base_event.get("error")
            err_event_id: Final = err.get("event_id") if isinstance(err, Mapping) else None
            self._discard_pending_metadata(err_event_id)
            self._discard_pending_created_item(err_event_id)
            return base_event

        normalized_event: Final[dict[str, Any]] = self._normalize_turn_event(  # mutable-ok: JSON event payload
            base_event,
            event_type,
        )
        return self._inject_missing_streaming_fields(normalized_event, event_type)

    # -----------------------------------------------------------------------
    # Helpers: client -> DashScope
    # -----------------------------------------------------------------------

    @staticmethod
    def _parse_optional_positive_int(raw: object) -> int | None:
        if not isinstance(raw, (int, float, str)) or isinstance(raw, bool):
            return None
        try:
            parsed: Final = int(raw)
        except (TypeError, ValueError):
            return None
        return parsed if parsed >= 1 else None

    def _detect_client_input_audio_params(
        self,
        session: Mapping[str, Any],
        audio_input: Mapping[str, Any],
    ) -> None:
        fmt: Final = audio_input.get("format")
        has_in_fmt: Final = "format" in audio_input or "input_audio_format" in session
        raw_fmt: Final = audio_input.get("format") if "format" in audio_input else session.get("input_audio_format")
        effective_fmt: Final = self._normalize_audio_format(raw_fmt) if has_in_fmt else self._client_input_audio_format
        effective_is_pcm: Final = effective_fmt == "pcm"

        raw_channels: Final = (
            fmt.get("channels")
            if isinstance(fmt, Mapping) and fmt.get("channels") is not None
            else (
                session.get("input_audio_channels")
                if session.get("input_audio_channels") is not None
                else session.get("channels")
            )
        )
        parsed_channels: Final = self._parse_optional_positive_int(raw_channels)
        next_channels: Final = (
            parsed_channels if parsed_channels is not None else (1 if has_in_fmt else self._client_input_channels)
        )
        if effective_fmt in _G711_AUDIO_FORMATS and next_channels > 1:
            raise ValueError(
                f"DashScope Realtime G.711 input '{effective_fmt}' only supports mono audio (got channels={next_channels})."
            )

        raw_rate: Final = (
            fmt.get("rate")
            if isinstance(fmt, Mapping) and fmt.get("rate") is not None
            else (
                fmt.get("sample_rate")
                if isinstance(fmt, Mapping) and fmt.get("sample_rate") is not None
                else (
                    session.get("input_audio_sample_rate")
                    if session.get("input_audio_sample_rate") is not None
                    else session.get("sample_rate")
                )
            )
        )
        parsed_rate: Final = self._parse_optional_positive_int(raw_rate)
        if effective_is_pcm and next_channels > 1 and raw_rate is not None and parsed_rate != 16000:
            raise ValueError(
                f"DashScope Realtime multi-channel PCM input requires 16000 Hz sample_rate "
                f"(got {raw_rate!r}, channels={next_channels})."
            )
        next_rate: Final = (
            parsed_rate
            if parsed_rate in (16000, 24000)
            else (24000 if raw_rate is None and has_in_fmt and effective_is_pcm else self._client_input_sample_rate)
        )

        if effective_is_pcm and next_channels > 1 and next_rate != 16000:
            raise ValueError(
                f"DashScope Realtime multi-channel PCM input requires 16000 Hz sample_rate "
                f"(got {next_rate} Hz, channels={next_channels})."
            )

        if next_channels != self._client_input_channels or next_rate != self._client_input_sample_rate:
            self._downsampler.reset()
        self._client_input_channels = next_channels
        self._client_input_sample_rate = next_rate

    @staticmethod
    def _normalize_modalities(raw_modalities: object) -> tuple[str, ...] | None:
        if not isinstance(raw_modalities, (list, tuple)):
            return None
        mods: Final = frozenset(str(m).lower() for m in raw_modalities if isinstance(m, str))
        if "audio" in mods:
            return ("text", "audio")
        if "text" in mods:
            return ("text",)
        return None

    def _normalize_voice(self, voice: str) -> str:
        if voice.lower() in OPENAI_STOCK_REALTIME_VOICES:
            verbose_logger.debug(
                "DashScope Realtime: remapping OpenAI voice '%s' to '%s' for model '%s'",
                voice,
                self._default_voice,
                self._model,
            )
            return self._default_voice
        return voice

    @staticmethod
    def _normalize_audio_format(raw_fmt: object) -> str:
        """Map OpenAI beta/GA audio format values to DashScope's wire format (``pcm``)."""
        if isinstance(raw_fmt, Mapping):
            fmt_type: Final = str(raw_fmt.get("type") or "").lower()
            if "ulaw" in fmt_type or "pcmu" in fmt_type:
                return "g711_ulaw"
            if "alaw" in fmt_type or "pcma" in fmt_type:
                return "g711_alaw"
            return "pcm"
        if isinstance(raw_fmt, str) and raw_fmt.strip():
            lowered: Final = raw_fmt.strip().lower()
            if lowered in ("pcm", "pcm16", "pcm24"):
                return "pcm"
            if lowered in ("g711_ulaw", "g711_alaw", "opus", "mp3", "wav"):
                return lowered
        return "pcm"

    @staticmethod
    def _normalize_turn_detection(
        raw_td: object,
    ) -> dict[str, Any] | None:  # mutable-ok: JSON object for session.update
        if raw_td is None:
            return None
        if not isinstance(raw_td, Mapping):
            return _to_json_dict((("type", "server_vad"), ("threshold", 0.5), ("silence_duration_ms", 800)))

        td_type: Final = str(raw_td.get("type") or "server_vad").lower()
        normalized_type: Final = "server_vad" if td_type in ("semantic_vad", "server_vad") else td_type
        threshold: Final = raw_td.get("threshold")
        threshold_items: Final[tuple[tuple[str, Any], ...]] = (
            (("threshold", float(threshold)),)
            if isinstance(threshold, (int, float)) and not isinstance(threshold, bool)
            else ((("threshold", 0.5),) if normalized_type == "server_vad" else ())
        )
        silence_ms: Final = raw_td.get("silence_duration_ms")
        silence_items: Final[tuple[tuple[str, Any], ...]] = (
            (("silence_duration_ms", int(silence_ms)),)
            if isinstance(silence_ms, (int, float)) and not isinstance(silence_ms, bool)
            else ((("silence_duration_ms", 800),) if normalized_type == "server_vad" else ())
        )
        prefix_padding_ms: Final = raw_td.get("prefix_padding_ms")
        prefix_items: Final[tuple[tuple[str, Any], ...]] = (
            (("prefix_padding_ms", int(prefix_padding_ms)),)
            if isinstance(prefix_padding_ms, (int, float)) and not isinstance(prefix_padding_ms, bool)
            else ()
        )
        create_resp_items: Final[tuple[tuple[str, Any], ...]] = (
            (("create_response", False),) if raw_td.get("create_response") is False else ()
        )
        interrupt_resp: Final = raw_td.get("interrupt_response")
        interrupt_resp_items: Final[tuple[tuple[str, bool], ...]] = (
            (("interrupt_response", interrupt_resp),) if isinstance(interrupt_resp, bool) else ()
        )
        return _to_json_dict(
            (
                ("type", normalized_type),
                *threshold_items,
                *silence_items,
                *prefix_items,
                *create_resp_items,
                *interrupt_resp_items,
            )
        )

    @staticmethod
    def _normalize_transcription(
        raw_trans: object,
    ) -> dict[str, Any] | None:  # mutable-ok: JSON object for session.update
        if not isinstance(raw_trans, Mapping):
            return None
        model: Final = str(raw_trans.get("model") or "").strip()
        if not model:
            return None
        if model.lower().startswith(_OPENAI_TRANSCRIPTION_MODEL_PREFIXES):
            verbose_logger.debug(
                "DashScope Realtime: remapping OpenAI input transcription model '%s' to '%s'",
                model,
                DEFAULT_DASHSCOPE_TRANSCRIPTION_MODEL,
            )
            return _to_json_dict((*raw_trans.items(), ("model", DEFAULT_DASHSCOPE_TRANSCRIPTION_MODEL)))
        return _to_json_dict(tuple(raw_trans.items()))

    @staticmethod
    def _normalize_max_tokens(session: Mapping[str, Any]) -> int | None:
        for key in ("max_tokens", "max_output_tokens", "max_response_output_tokens"):
            val: Final = session.get(key)
            if isinstance(val, bool) or val is None:
                continue
            if isinstance(val, (int, float)) and val >= 1:
                return int(val)
        return None

    def _patch_outgoing_conversation_item_create(
        self,
        event: Mapping[str, Any],
    ) -> dict[str, Any]:  # mutable-ok: JSON event for conversation.item.create
        item: Final = event.get("item")
        if not isinstance(item, Mapping):
            return _as_json_dict(event)

        raw_event_id: Final = event.get("event_id")
        has_client_event_id: Final = isinstance(raw_event_id, str) and bool(raw_event_id)
        event_id: Final[str]
        if has_client_event_id:
            event_id = str(raw_event_id)
        else:
            self._item_create_seq += 1
            event_id = f"dash_ic_{self._item_create_seq}"
        event_id_override: Final[tuple[tuple[str, Any], ...]] = () if has_client_event_id else (("event_id", event_id),)

        raw_item_id: Final = item.get("id")
        client_item_id: Final[str | None] = raw_item_id if isinstance(raw_item_id, str) and raw_item_id else None
        raw_item_type: Final = item.get("type")
        item_type: Final[str | None] = raw_item_type if isinstance(raw_item_type, str) and raw_item_type else None
        raw_item_role: Final = item.get("role")
        item_role: Final[str | None] = raw_item_role if isinstance(raw_item_role, str) and raw_item_role else None
        self._enqueue_pending_created_item(event_id, client_item_id, item_type, item_role)

        prev_id: Final = event.get("previous_item_id")
        prev_override: Final[tuple[tuple[str, Any], ...]] = (
            (("previous_item_id", self._client_to_server_item_id[prev_id]),)
            if isinstance(prev_id, str) and prev_id in self._client_to_server_item_id
            else ()
        )

        item_override: Final[tuple[tuple[str, Any], ...]]
        needs_g711_item_transcode: Final = self._client_input_audio_format in _G711_AUDIO_FORMATS
        needs_pcm_item_downsample: Final = (
            self._client_input_audio_format == "pcm"
            and self._client_input_sample_rate == 24000
            and self._client_input_channels == 1
        )
        if needs_g711_item_transcode or needs_pcm_item_downsample:
            content: Final = item.get("content")
            if isinstance(content, (list, tuple)):
                patched_blocks: Final = tuple(
                    self._transcode_input_audio_block(
                        block,
                        codec=self._client_input_audio_format if needs_g711_item_transcode else "pcm",
                    )
                    for block in content
                )
                if any(new_b is not old_b for new_b, old_b in zip(patched_blocks, content)):
                    patched_item: Final = _to_json_dict((*item.items(), ("content", list(patched_blocks))))
                    item_override = (("item", patched_item),)
                else:
                    item_override = ()
            else:
                item_override = ()
        else:
            item_override = ()

        if not event_id_override and not prev_override and not item_override:
            return _as_json_dict(event)
        return _to_json_dict((*event.items(), *event_id_override, *prev_override, *item_override))

    def _enqueue_pending_created_item(
        self,
        event_id: str,
        client_item_id: str | None,
        item_type: str | None,
        item_role: str | None,
    ) -> None:
        updated: Final = (*self._pending_created_items, (event_id, client_item_id, item_type, item_role))
        self._pending_created_items = updated[-_MAX_PENDING_CREATED_ITEMS:]

    def _discard_pending_created_item(self, event_id: object) -> None:
        if not self._pending_created_items or not isinstance(event_id, str) or not event_id:
            return
        for idx, entry in enumerate(self._pending_created_items):
            if entry[0] == event_id:
                self._pending_created_items = (
                    *self._pending_created_items[:idx],
                    *self._pending_created_items[idx + 1 :],
                )
                return

    def _record_item_id_mapping(self, client_item_id: str, server_item_id: str) -> None:
        if client_item_id == server_item_id:
            return
        old_server: Final = self._client_to_server_item_id.pop(client_item_id, None)
        if old_server is not None:
            self._server_to_client_item_id.pop(old_server, None)
        old_client: Final = self._server_to_client_item_id.pop(server_item_id, None)
        if old_client is not None:
            self._client_to_server_item_id.pop(old_client, None)
        if len(self._client_to_server_item_id) >= _MAX_REMAPPED_ITEM_IDS:
            evicted_client: Final = next(iter(self._client_to_server_item_id))
            evicted_server: Final = self._client_to_server_item_id.pop(evicted_client)
            self._server_to_client_item_id.pop(evicted_server, None)
        self._client_to_server_item_id[client_item_id] = server_item_id
        self._server_to_client_item_id[server_item_id] = client_item_id

    @staticmethod
    def _consume_tracked_id(tracked: tuple[str, ...], target: str) -> tuple[bool, tuple[str, ...]]:
        for idx, item_id in enumerate(tracked):
            if item_id == target:
                return True, (*tracked[:idx], *tracked[idx + 1 :])
        return False, tracked

    def _pop_matching_created_item_id(self, item: Mapping[str, Any]) -> str | None:
        if not self._pending_created_items:
            return None
        server_id: Final = item.get("id")
        if isinstance(server_id, str) and server_id:
            is_committed, self._committed_audio_item_ids = self._consume_tracked_id(
                self._committed_audio_item_ids,
                server_id,
            )
            if is_committed:
                return None
            is_output, self._output_item_ids = self._consume_tracked_id(
                self._output_item_ids,
                server_id,
            )
            if is_output:
                return None

        raw_type: Final = item.get("type")
        item_type: Final[str | None] = raw_type if isinstance(raw_type, str) and raw_type else None
        raw_role: Final = item.get("role")
        item_role: Final[str | None] = raw_role if isinstance(raw_role, str) and raw_role else None

        for idx, (_, client_item_id, expected_type, expected_role) in enumerate(self._pending_created_items):
            if expected_type is not None and item_type is not None and expected_type != item_type:
                continue
            if expected_role is not None and item_role is not None and expected_role != item_role:
                continue
            self._pending_created_items = (
                *self._pending_created_items[:idx],
                *self._pending_created_items[idx + 1 :],
            )
            if client_item_id and isinstance(server_id, str) and server_id:
                self._record_item_id_mapping(client_item_id, server_id)
                return client_item_id
            return None
        return None

    def _remap_previous_item_id(
        self,
        event: dict[str, Any],  # mutable-ok: JSON event payload
    ) -> dict[str, Any]:  # mutable-ok: JSON event payload
        prev_id: Final = event.get("previous_item_id")
        if isinstance(prev_id, str) and prev_id in self._server_to_client_item_id:
            return _to_json_dict((*event.items(), ("previous_item_id", self._server_to_client_item_id[prev_id])))
        return event

    @staticmethod
    def _transcode_input_audio_block(block: object, *, codec: str) -> object:
        if not isinstance(block, Mapping) or block.get("type") != "input_audio":
            return block
        audio_b64: Final = block.get("audio")
        if not isinstance(audio_b64, str) or not audio_b64:
            return block
        try:
            raw_audio: Final = base64.b64decode(audio_b64, validate=True)
        except Exception:
            return block
        converted: Final = (
            _G711ToPcm16kTranscoder(codec).process(raw_audio)
            if codec in _G711_AUDIO_FORMATS
            else _Pcm16Downsampler24kTo16k().process(raw_audio)
        )
        if not converted:
            return block
        return _to_json_dict((*block.items(), ("audio", base64.b64encode(converted).decode("ascii"))))

    def _enqueue_pending_metadata(
        self,
        event_id: str | None,
        metadata: Mapping[str, Any] | None,
    ) -> None:
        updated: Final = (*self._pending_response_metadata, (event_id, metadata))
        self._pending_response_metadata = updated[-_MAX_PENDING_RESPONSE_METADATA:]

    def _patch_outgoing_response_create(
        self,
        event: Mapping[str, Any],
    ) -> dict[str, Any]:  # mutable-ok: JSON event for response.create
        raw_event_id: Final = event.get("event_id")
        has_client_event_id: Final = isinstance(raw_event_id, str) and bool(raw_event_id)
        event_id: Final[str]
        if has_client_event_id:
            event_id = str(raw_event_id)
        else:
            self._response_create_seq += 1
            event_id = f"dash_rc_{self._response_create_seq}"
        event_id_override: Final[tuple[tuple[str, Any], ...]] = () if has_client_event_id else (("event_id", event_id),)

        raw_resp: Final = event.get("response")
        if not isinstance(raw_resp, Mapping):
            self._enqueue_pending_metadata(event_id, None)
            return _to_json_dict((*event.items(), *event_id_override)) if event_id_override else _as_json_dict(event)

        raw_audio: Final = raw_resp.get("audio")
        audio_out: Final[Mapping[str, Any]] = (
            raw_audio["output"]
            if isinstance(raw_audio, Mapping) and isinstance(raw_audio.get("output"), Mapping)
            else _EMPTY_MAPPING
        )
        has_resp_out_fmt: Final = "format" in audio_out or "output_audio_format" in raw_resp
        raw_resp_out_fmt: Final = (
            audio_out.get("format") if "format" in audio_out else raw_resp.get("output_audio_format")
        )
        if has_resp_out_fmt:
            norm_resp_out_fmt: Final = self._normalize_audio_format(raw_resp_out_fmt)
            if norm_resp_out_fmt in _G711_AUDIO_FORMATS:
                raise ValueError(
                    f"DashScope Realtime does not support output_audio_format='{norm_resp_out_fmt}'; use pcm/pcm16."
                )

        raw_metadata: Final = raw_resp.get("metadata")
        queued_meta: Final[Mapping[str, Any] | None] = (
            MappingProxyType(_to_json_dict(tuple(raw_metadata.items()))) if isinstance(raw_metadata, Mapping) else None
        )
        self._enqueue_pending_metadata(event_id, queued_meta)
        raw_voice: Final = audio_out.get("voice") if "voice" in audio_out else raw_resp.get("voice")
        voice_override: Final[tuple[tuple[str, Any], ...]] = (
            (("voice", self._normalize_voice(raw_voice.strip())),)
            if isinstance(raw_voice, str) and raw_voice.strip()
            else ()
        )
        out_fmt_override: Final[tuple[tuple[str, Any], ...]] = (
            (("output_audio_format", self._normalize_audio_format(audio_out.get("format"))),)
            if "format" in audio_out and "output_audio_format" not in raw_resp
            else ()
        )

        max_tokens: Final = self._normalize_max_tokens(raw_resp)
        needs_max_tokens: Final = max_tokens is not None and "max_tokens" not in raw_resp
        dropped_keys: Final[frozenset[str]] = frozenset(
            (
                "audio",
                "metadata",
                "output_modalities",
                *(("max_output_tokens", "max_response_output_tokens") if needs_max_tokens else ()),
            )
        )

        modalities_override: Final[tuple[tuple[str, Any], ...]]
        if "output_modalities" in raw_resp:
            mods: Final = self._normalize_modalities(raw_resp.get("output_modalities"))
            modalities_override = (
                (("modalities", list(mods)),)
                if mods is not None and "modalities" not in raw_resp
                else ()
            )
        elif "modalities" in raw_resp:
            mods_existing: Final = self._normalize_modalities(raw_resp.get("modalities"))
            modalities_override = (
                (("modalities", list(mods_existing)),)
                if mods_existing is not None and list(mods_existing) != raw_resp.get("modalities")
                else ()
            )
        else:
            modalities_override = ()

        max_tokens_override: Final[tuple[tuple[str, Any], ...]] = (
            (("max_tokens", max_tokens),) if needs_max_tokens else ()
        )
        base_items: Final = tuple((k, v) for k, v in raw_resp.items() if k not in dropped_keys)
        patched_resp: Final = _to_json_dict(
            (*base_items, *modalities_override, *voice_override, *out_fmt_override, *max_tokens_override)
        )
        if patched_resp == raw_resp and not event_id_override:
            return _as_json_dict(event)
        return _to_json_dict((*event.items(), *event_id_override, ("response", patched_resp)))

    # -----------------------------------------------------------------------
    # Helpers: DashScope -> client
    # -----------------------------------------------------------------------

    def _normalize_turn_event(
        self,
        event: dict[str, Any],  # mutable-ok: JSON event payload
        event_type: str,
    ) -> dict[str, Any]:  # mutable-ok: JSON event payload
        if event_type == "response.created":
            return self._normalize_response_created(event)

        if event_type in ("response.output_item.added", "response.output_item.done", "conversation.item.added"):
            item: Final = event.get("item")
            if isinstance(item, Mapping):
                item_id: Final = item.get("id")
                if isinstance(item_id, str) and item_id:
                    if event_type == "response.output_item.added":
                        self._output_item_ids = (*self._output_item_ids, item_id)[-_MAX_TRACKED_SERVER_ITEM_IDS:]
                        self._current_output_item_id = item_id
                    elif item.get("role") == "assistant":
                        self._current_output_item_id = item_id

                remapped_item: Final[Mapping[str, Any]]
                if event_type == "conversation.item.added":
                    remapped_id: Final = self._pop_matching_created_item_id(item)
                    remapped_item = (
                        _to_json_dict((*item.items(), ("id", remapped_id)))
                        if remapped_id is not None and remapped_id != item_id
                        else item
                    )
                else:
                    remapped_item = item

                normalized_item: Final[Mapping[str, Any]] = (
                    self._normalize_assistant_item_content_types(remapped_item)
                    if not self._client_wants_beta
                    else remapped_item
                )
                base_with_prev: Final = (
                    self._remap_previous_item_id(event) if event_type == "conversation.item.added" else event
                )
                if normalized_item is not item:
                    return _to_json_dict((*base_with_prev.items(), ("item", normalized_item)))
                return base_with_prev
            return event

        if event_type in _SERVER_ITEM_ID_INCOMING_EVENTS:
            server_item_id: Final = event.get("item_id")
            if isinstance(server_item_id, str) and server_item_id in self._server_to_client_item_id:
                mapped_client_id: Final = self._server_to_client_item_id[server_item_id]
                if event_type == "conversation.item.deleted":
                    self._server_to_client_item_id.pop(server_item_id, None)
                    self._client_to_server_item_id.pop(mapped_client_id, None)
                return _to_json_dict((*event.items(), ("item_id", mapped_client_id)))
            return event

        if event_type == "conversation.item.retrieved":
            retrieved_item: Final = event.get("item")
            if isinstance(retrieved_item, Mapping):
                ret_id: Final = retrieved_item.get("id")
                if isinstance(ret_id, str) and ret_id in self._server_to_client_item_id:
                    patched_ret: Final = _to_json_dict(
                        (*retrieved_item.items(), ("id", self._server_to_client_item_id[ret_id]))
                    )
                    return _to_json_dict((*event.items(), ("item", patched_ret)))
            return event

        if event_type in ("response.content_part.added", "response.content_part.done") and not self._client_wants_beta:
            part: Final = event.get("part")
            if isinstance(part, Mapping):
                part_type: Final = part.get("type")
                if isinstance(part_type, str) and part_type in _BETA_TO_GA_ASSISTANT_CONTENT_TYPES:
                    patched_part: Final = _to_json_dict(
                        (*part.items(), ("type", _BETA_TO_GA_ASSISTANT_CONTENT_TYPES[part_type]))
                    )
                    return _to_json_dict((*event.items(), ("part", patched_part)))
            return event

        if event_type == "response.done":
            return self._normalize_response_done(event)

        return event

    def _normalize_session_event(
        self,
        event: dict[str, Any],  # mutable-ok: JSON event payload
    ) -> dict[str, Any]:  # mutable-ok: JSON event payload
        """Normalize flat DashScope ``session.created`` / ``session.updated`` events.

        Beta clients (``OpenAI-Beta: realtime=v1``) expect the flat session object
        with OpenAI's ``"pcm16"`` format names; GA clients expect the nested GA
        session schema advertising the client-facing input sample rate.
        """
        raw_session: Final = event.get("session")
        if not isinstance(raw_session, Mapping):
            return event

        if self._client_wants_beta:
            beta_in_fmt: Final[tuple[tuple[str, Any], ...]]
            if raw_session.get("input_audio_format") == "pcm":
                beta_in_name: Final = (
                    self._client_input_audio_format
                    if self._client_input_audio_format in _G711_AUDIO_FORMATS
                    else "pcm16"
                )
                beta_in_fmt = (("input_audio_format", beta_in_name),)
            else:
                beta_in_fmt = ()
            beta_out_fmt: Final[tuple[tuple[str, Any], ...]] = (
                (("output_audio_format", "pcm16"),) if raw_session.get("output_audio_format") == "pcm" else ()
            )
            if not beta_in_fmt and not beta_out_fmt:
                return event
            beta_session: Final = _to_json_dict((*raw_session.items(), *beta_in_fmt, *beta_out_fmt))
            return _to_json_dict((*event.items(), ("session", beta_session)))

        # Reuse RealTimeStreaming's shared beta -> GA session mapping. Advertise
        # the client-facing input format (G.711 media type when transcoded, or
        # PCM with the client-facing sample rate) so GA clients never double-resample.
        ga_in_fmt: Final[tuple[tuple[str, Any], ...]]
        if raw_session.get("input_audio_format") == "pcm":
            if self._client_input_audio_format in _G711_AUDIO_FORMATS:
                ga_in_fmt = (
                    ("input_audio_format", _to_json_dict((("type", _G711_TO_GA_MEDIA_TYPES[self._client_input_audio_format]),))),
                )
            else:
                ch_items: Final[tuple[tuple[str, Any], ...]] = (
                    (("channels", self._client_input_channels),) if self._client_input_channels > 1 else ()
                )
                ga_in_fmt = (
                    (
                        "input_audio_format",
                        _to_json_dict((("type", "audio/pcm"), ("rate", self._client_input_sample_rate), *ch_items)),
                    ),
                )
        else:
            ga_in_fmt = ()
        ga_out_fmt: Final[tuple[tuple[str, Any], ...]] = (
            (("output_audio_format", _to_json_dict((("type", "audio/pcm"), ("rate", 24000)))),)
            if raw_session.get("output_audio_format") == "pcm"
            else ()
        )
        prepared_session: Final = _to_json_dict((*raw_session.items(), *ga_in_fmt, *ga_out_fmt))

        try:
            from litellm.litellm_core_utils.realtime_streaming import RealTimeStreaming

            ga_session: Final = RealTimeStreaming._remap_beta_session_to_ga(prepared_session)
        except Exception:
            ga_session = self._fallback_remap_session_to_ga(prepared_session)

        return _to_json_dict((*event.items(), ("session", ga_session)))

    @staticmethod
    def _fallback_remap_session_to_ga(
        session: Mapping[str, Any],
    ) -> dict[str, Any]:  # mutable-ok: JSON session payload
        """Minimal fallback when RealTimeStreaming cannot be imported (isolated unit tests)."""
        consumed_keys: Final[frozenset[str]] = frozenset(
            {
                "modalities",
                "voice",
                "input_audio_format",
                "output_audio_format",
                "turn_detection",
                "input_audio_transcription",
                "audio",
            }
        )
        base_items: Final = tuple((k, v) for k, v in session.items() if k not in consumed_keys)
        type_items: Final[tuple[tuple[str, Any], ...]] = (("type", "realtime"),) if "type" not in session else ()

        out_mod_items: Final[tuple[tuple[str, Any], ...]]
        if "modalities" in session and "output_modalities" not in session:
            mods_set: Final = frozenset(str(m).lower() for m in (session.get("modalities") or ()))
            if "audio" in mods_set:
                out_mod_items = (("output_modalities", ["audio"]),)
            elif "text" in mods_set:
                out_mod_items = (("output_modalities", ["text"]),)
            else:
                out_mod_items = ()
        else:
            out_mod_items = ()

        existing_audio: Final = session.get("audio") if isinstance(session.get("audio"), Mapping) else _EMPTY_MAPPING
        existing_inp: Final = (
            existing_audio.get("input") if isinstance(existing_audio.get("input"), Mapping) else _EMPTY_MAPPING
        )
        existing_outp: Final = (
            existing_audio.get("output") if isinstance(existing_audio.get("output"), Mapping) else _EMPTY_MAPPING
        )
        inp_items: Final = (
            *existing_inp.items(),
            *(("format", session["input_audio_format"]) for _ in (1,) if "input_audio_format" in session),
            *(("turn_detection", session["turn_detection"]) for _ in (1,) if "turn_detection" in session),
            *(("transcription", session["input_audio_transcription"]) for _ in (1,) if "input_audio_transcription" in session),
        )
        outp_items: Final = (
            *existing_outp.items(),
            *(("voice", session["voice"]) for _ in (1,) if "voice" in session),
            *(("format", session["output_audio_format"]) for _ in (1,) if "output_audio_format" in session),
        )
        audio_items: Final = (
            *((k, v) for k, v in existing_audio.items() if k not in ("input", "output")),
            *(("input", _to_json_dict(inp_items)) for _ in (1,) if inp_items),
            *(("output", _to_json_dict(outp_items)) for _ in (1,) if outp_items),
        )
        audio_field: Final[tuple[tuple[str, Any], ...]] = (("audio", _to_json_dict(audio_items)),) if audio_items else ()
        return _to_json_dict((*type_items, *base_items, *out_mod_items, *audio_field))

    def _discard_pending_metadata(self, event_id: object) -> None:
        if not self._pending_response_metadata or not isinstance(event_id, str) or not event_id:
            return
        for idx, item in enumerate(self._pending_response_metadata):
            if item[0] == event_id:
                self._pending_response_metadata = (
                    *self._pending_response_metadata[:idx],
                    *self._pending_response_metadata[idx + 1 :],
                )
                return

    def _normalize_response_created(
        self,
        event: dict[str, Any],  # mutable-ok: JSON event payload
    ) -> dict[str, Any]:  # mutable-ok: JSON event payload
        response: Final = event.get("response")
        if not isinstance(response, Mapping):
            return event
        resp_id: Final = response.get("id")
        if isinstance(resp_id, str) and resp_id:
            self._current_response_id = resp_id
        self._current_output_item_id = None

        meta_items: Final[tuple[tuple[str, Any], ...]]
        if self._pending_response_metadata:
            _, pending_meta = self._pending_response_metadata[0]
            self._pending_response_metadata = self._pending_response_metadata[1:]
            if pending_meta and not response.get("metadata"):
                meta_items = (("metadata", _to_json_dict(tuple(pending_meta.items()))),)
                if isinstance(resp_id, str) and resp_id:
                    if len(self._metadata_by_response_id) >= _MAX_PENDING_RESPONSE_METADATA:
                        self._metadata_by_response_id.pop(next(iter(self._metadata_by_response_id)))
                    self._metadata_by_response_id[resp_id] = pending_meta
            else:
                meta_items = ()
        else:
            meta_items = ()

        usage_items: Final[tuple[tuple[str, Any], ...]]
        if "usage" in response:
            normalized_usage: Final = self._normalize_usage(
                response.get("usage"),
                empty_as_null=True,
            )
            usage_items = (("usage", normalized_usage),) if normalized_usage is not response.get("usage") else ()
        else:
            usage_items = ()

        if not meta_items and not usage_items:
            return event
        patched_resp: Final = _to_json_dict((*response.items(), *meta_items, *usage_items))
        return _to_json_dict((*event.items(), ("response", patched_resp)))

    def _normalize_response_done(
        self,
        event: dict[str, Any],  # mutable-ok: JSON event payload
    ) -> dict[str, Any]:  # mutable-ok: JSON event payload
        self._current_output_item_id = None
        response: Final = event.get("response")
        if not isinstance(response, Mapping):
            return event

        resp_id: Final = response.get("id")
        saved_meta: Final = self._metadata_by_response_id.pop(resp_id, None) if isinstance(resp_id, str) and resp_id else None
        meta_items: Final[tuple[tuple[str, Any], ...]] = (
            (("metadata", _to_json_dict(tuple(saved_meta.items()))),) if saved_meta and not response.get("metadata") else ()
        )

        usage_items: Final[tuple[tuple[str, Any], ...]]
        if "usage" in response:
            normalized_usage: Final = self._normalize_usage(
                response.get("usage"),
                empty_as_null=False,
            )
            usage_items = (("usage", normalized_usage),) if normalized_usage is not response.get("usage") else ()
        else:
            usage_items = ()

        output_items: Final[tuple[tuple[str, Any], ...]]
        raw_output: Final = response.get("output")
        if not self._client_wants_beta and isinstance(raw_output, (list, tuple)):
            normalized_output: Final = tuple(
                self._normalize_assistant_item_content_types(out_item)
                if isinstance(out_item, Mapping)
                else out_item
                for out_item in raw_output
            )
            output_items = (
                (("output", list(normalized_output)),)
                if any(new_item is not old_item for new_item, old_item in zip(normalized_output, raw_output))
                else ()
            )
        else:
            output_items = ()

        if not meta_items and not usage_items and not output_items:
            return event
        patched_resp: Final = _to_json_dict((*response.items(), *meta_items, *usage_items, *output_items))
        return _to_json_dict((*event.items(), ("response", patched_resp)))

    @staticmethod
    def _normalize_assistant_item_content_types(
        item: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Convert beta assistant content types (text/audio) to GA (output_text/output_audio)."""
        if item.get("role") != "assistant":
            return item
        content: Final = item.get("content")
        if not isinstance(content, (list, tuple)):
            return item
        normalized_blocks: Final = tuple(
            _to_json_dict((*block.items(), ("type", _BETA_TO_GA_ASSISTANT_CONTENT_TYPES[block_type])))
            if isinstance(block, Mapping)
            and isinstance((block_type := block.get("type")), str)
            and block_type in _BETA_TO_GA_ASSISTANT_CONTENT_TYPES
            else block
            for block in content
        )
        if not any(new_b is not old_b for new_b, old_b in zip(normalized_blocks, content)):
            return item
        return _to_json_dict((*item.items(), ("content", list(normalized_blocks))))

    def _inject_missing_streaming_fields(
        self,
        event: dict[str, Any],  # mutable-ok: JSON event payload
        event_type: str,
    ) -> dict[str, Any]:  # mutable-ok: JSON event payload
        needs_output: Final = event_type in _EVENTS_NEEDING_OUTPUT_INDEX
        needs_content: Final = event_type in _EVENTS_NEEDING_CONTENT_INDEX
        needs_item: Final = event_type in _EVENTS_NEEDING_ITEM_ID
        if not needs_output and not needs_content and not needs_item:
            return event

        output_items: Final[tuple[tuple[str, Any], ...]] = (
            (("output_index", 0),) if needs_output and "output_index" not in event else ()
        )
        content_items: Final[tuple[tuple[str, Any], ...]] = (
            (("content_index", 0),) if needs_content and "content_index" not in event else ()
        )
        resp_items: Final[tuple[tuple[str, Any], ...]]
        item_items: Final[tuple[tuple[str, Any], ...]]
        if needs_item:
            resp_id: Final = event.get("response_id") or self._current_response_id
            resp_items = (("response_id", resp_id),) if "response_id" not in event and resp_id else ()
            if not event.get("item_id"):
                fallback_item_id: Final = self._current_output_item_id or f"item_{resp_id or '0'}"
                self._current_output_item_id = fallback_item_id
                item_items = (("item_id", fallback_item_id),)
            else:
                item_items = ()
        else:
            resp_items = ()
            item_items = ()

        if not output_items and not content_items and not resp_items and not item_items:
            return event
        return _to_json_dict((*event.items(), *output_items, *content_items, *resp_items, *item_items))

    @staticmethod
    def _default_usage() -> dict[str, Any]:  # mutable-ok: JSON usage payload
        return _to_json_dict(
            (
                ("total_tokens", 0),
                ("input_tokens", 0),
                ("output_tokens", 0),
                ("input_token_details", _to_json_dict(_DEFAULT_TOKEN_DETAILS)),
                ("output_token_details", _to_json_dict(_DEFAULT_TOKEN_DETAILS)),
            )
        )

    @staticmethod
    def _merge_token_details(
        usage: Mapping[str, Any],
        singular_key: str,
        plural_key: str,
    ) -> dict[str, Any]:  # mutable-ok: JSON usage details
        plural_details: Final = usage.get(plural_key)
        singular_details: Final = usage.get(singular_key)
        plural_items: Final = (
            tuple((k, v) for k, v in plural_details.items() if v is not None)
            if isinstance(plural_details, Mapping)
            else ()
        )
        singular_items: Final = (
            tuple((k, v) for k, v in singular_details.items() if v is not None)
            if isinstance(singular_details, Mapping)
            else ()
        )
        return _to_json_dict((*_DEFAULT_TOKEN_DETAILS, *plural_items, *singular_items))

    @staticmethod
    def _normalize_usage(
        usage: object,
        *,
        empty_as_null: bool,
    ) -> dict[str, Any] | None:  # mutable-ok: JSON usage payload
        if not isinstance(usage, Mapping):
            return None
        if not usage:
            return None if empty_as_null else DashScopeRealtimeNormalizer._default_usage()
        input_tokens: Final = usage.get("input_tokens", 0)
        output_tokens: Final = usage.get("output_tokens", 0)
        raw_total: Final = usage.get("total_tokens")
        total_tokens: Final = (
            raw_total
            if raw_total is not None
            else (
                input_tokens + output_tokens
                if isinstance(input_tokens, int) and isinstance(output_tokens, int)
                else 0
            )
        )
        return _to_json_dict(
            (
                ("total_tokens", total_tokens),
                ("input_tokens", input_tokens),
                ("output_tokens", output_tokens),
                (
                    "input_token_details",
                    DashScopeRealtimeNormalizer._merge_token_details(
                        usage, "input_token_details", "input_tokens_details"
                    ),
                ),
                (
                    "output_token_details",
                    DashScopeRealtimeNormalizer._merge_token_details(
                        usage, "output_token_details", "output_tokens_details"
                    ),
                ),
            )
        )
