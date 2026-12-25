from __future__ import annotations

import atexit
import base64
from collections import deque
from dataclasses import dataclass
import gc
import hashlib
import inspect
import io
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.error
from urllib.parse import urljoin, urlparse
import urllib.request
import zipfile

if __package__:
    from .magnitude_backend import (
        MAGNITUDE_RUNTIME,
        MagnitudeBackendError,
        _CREATE_SUSPENDED,
        _WindowsJobObject,
        model_supports_vision as magnitude_model_supports_vision,
    )
    from .ziggart.core.security import (
        get_operator_binary_path,
        is_openai_host_allowed,
        validate_allowed_binary_path,
    )
    from .ziggart.core.vram import (
        release_aux_vram,
        should_keep_aux_warm,
        should_unload_comfy_for_vlm,
    )
else:
    from magnitude_backend import (
        MAGNITUDE_RUNTIME,
        MagnitudeBackendError,
        _CREATE_SUSPENDED,
        _WindowsJobObject,
        model_supports_vision as magnitude_model_supports_vision,
    )
    from ziggart.core.security import (
        get_operator_binary_path,
        is_openai_host_allowed,
        validate_allowed_binary_path,
    )
    from ziggart.core.vram import (
        release_aux_vram,
        should_keep_aux_warm,
        should_unload_comfy_for_vlm,
    )


class EmbeddedLlamaError(RuntimeError):
    pass


DEFAULT_LLAMA_SERVER_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "bin", "llama.cpp"
)


def default_vlm_threads() -> int:
    """Returns a consistent default CPU thread count for GGUF VLM inference."""
    return max(1, (os.cpu_count() or 4) // 2)


def _norm_path_for_compare(path_str: str) -> str:
    cleaned = (path_str or "").strip()
    if not cleaned:
        return ""
    return os.path.normcase(os.path.abspath(cleaned))


def read_gguf_metadata(path: str) -> dict[str, Any]:
    """
    Lightweight, dependency-free GGUF v2/v3 header metadata reader.
    Extracts architecture, model name, chat_template presence, and CLIP projector fields
    without mapping model tensors into memory. Returns {} on missing/invalid files.
    """
    cleaned = (path or "").strip()
    if not cleaned or not os.path.isfile(cleaned):
        return {}

    scalar_sizes = {
        0: 1,   # uint8
        1: 1,   # int8
        2: 2,   # uint16
        3: 2,   # int16
        4: 4,   # uint32
        5: 4,   # int32
        6: 4,   # float32
        7: 1,   # bool
        10: 8,  # uint64
        11: 8,  # int64
        12: 8,  # float64
    }
    interesting_exact = {
        "general.architecture",
        "general.name",
        "clip.projector_type",
        "clip.has_vision_encoder",
        "clip.has_audio_encoder",
        "tokenizer.chat_template",
        "split.no",
        "split.count",
    }

    try:
        with open(cleaned, "rb") as f:
            if f.read(4) != b"GGUF":
                return {}
            version, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            if version not in (2, 3) or n_kv > 1_000_000:
                return {}

            def _read_str() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                if n > 10_000_000:
                    raise ValueError("GGUF string length exceeds safety bound")
                return f.read(n).decode("utf-8", errors="replace")

            def _skip_or_read(vtype: int, keep: bool) -> Any:
                if vtype in scalar_sizes:
                    raw = f.read(scalar_sizes[vtype])
                    if not keep or len(raw) != scalar_sizes[vtype]:
                        return None
                    if vtype == 7:
                        return bool(raw[0])
                    if vtype == 0:
                        return struct.unpack("<B", raw)[0]
                    if vtype == 1:
                        return struct.unpack("<b", raw)[0]
                    if vtype == 2:
                        return struct.unpack("<H", raw)[0]
                    if vtype == 3:
                        return struct.unpack("<h", raw)[0]
                    if vtype == 4:
                        return struct.unpack("<I", raw)[0]
                    if vtype == 5:
                        return struct.unpack("<i", raw)[0]
                    if vtype == 10:
                        return struct.unpack("<Q", raw)[0]
                    if vtype == 11:
                        return struct.unpack("<q", raw)[0]
                    return None
                if vtype == 8:
                    n = struct.unpack("<Q", f.read(8))[0]
                    if n > 10_000_000:
                        raise ValueError("GGUF string length exceeds safety bound")
                    if keep:
                        return f.read(n).decode("utf-8", errors="replace")
                    f.seek(n, os.SEEK_CUR)
                    return None
                if vtype == 9:
                    elem_type, count = struct.unpack("<IQ", f.read(12))
                    if count > 10_000_000:
                        raise ValueError("GGUF array count exceeds safety bound")
                    if elem_type in scalar_sizes:
                        f.seek(scalar_sizes[elem_type] * count, os.SEEK_CUR)
                    else:
                        for _ in range(count):
                            _skip_or_read(elem_type, False)
                    return None
                raise ValueError(f"Unsupported GGUF value type: {vtype}")

            out: dict[str, Any] = {"gguf_version": int(version)}
            for _ in range(n_kv):
                key = _read_str()
                vtype = struct.unpack("<I", f.read(4))[0]
                keep = key in interesting_exact or key.endswith(".context_length")
                val = _skip_or_read(vtype, keep)
                if not keep or val is None:
                    continue
                if key == "tokenizer.chat_template":
                    out["has_chat_template"] = bool(str(val).strip())
                else:
                    out[key] = val
            return out
    except Exception:
        return {}


def build_json_schema_response_format(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Build a llama-cpp-python / OpenAI compatible JSON-schema response_format payload."""
    schema_copy = dict(schema)
    if name and "title" not in schema_copy:
        schema_copy["title"] = name
    return {
        "type": "json_object",
        "schema": schema_copy,
    }


def _to_openai_response_format(
    response_format: dict[str, Any] | None,
    fallback_only: bool = False,
) -> dict[str, Any] | None:
    if response_format is None:
        return None
    if fallback_only:
        return {"type": "json_object"}
    rf_type = response_format.get("type")
    if rf_type == "json_object" and isinstance(response_format.get("schema"), dict):
        schema = response_format["schema"]
        name = str(schema.get("title") or "ziggart_response")
        return {
            "type": "json_schema",
            "json_schema": {
                "name": name,
                "schema": schema,
            },
        }
    return dict(response_format)


def _is_openai_backend(backend: str | None) -> bool:
    return (backend or "in_process_gguf").strip().lower() in ("openai_compatible", "openai_api")


_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "100.100.100.200",
        "fd00:ec2::254",
    }
)


def _assert_ip_allowed(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    cleaned: str,
    host: str,
    error_cls: type[Exception],
) -> None:
    mapped = getattr(ip_obj, "ipv4_mapped", None)
    if ip_obj.is_link_local or (mapped is not None and mapped.is_link_local):
        raise error_cls(
            f"Blocked OpenAI-compatible api_base_url '{cleaned}': link-local host '{host}' is not allowed."
        )
    if str(ip_obj) in ("169.254.169.254", "100.100.100.200", "fd00:ec2::254") or (
        mapped is not None and str(mapped) in ("169.254.169.254", "100.100.100.200")
    ):
        raise error_cls(
            f"Blocked OpenAI-compatible api_base_url '{cleaned}': cloud metadata host '{host}' is not allowed."
        )


def _origin_tuple(url: str) -> tuple[str, str, int] | None:
    cleaned = (url or "").strip()
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").strip().lower()
    if scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").strip().lower().rstrip(".").split("%", 1)[0]
    if not host:
        return None
    try:
        port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    except ValueError:
        return None
    return (scheme, host, int(port))


def _validate_openai_base_url(
    base_url: str,
    *,
    error_cls: type[Exception] = EmbeddedLlamaError,
    require_allowlist: bool = True,
    allowed_origin: str = "",
) -> str:
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned.startswith(("http://", "https://")):
        raise error_cls(
            f"Invalid OpenAI-compatible api_base_url: '{cleaned}'. Must start with http:// or https://."
        )
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").strip().lower()
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise error_cls(f"Invalid OpenAI-compatible api_base_url: '{cleaned}'. Hostname is missing.")
    try:
        port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise error_cls(f"Invalid OpenAI-compatible api_base_url: '{cleaned}'. Invalid port.") from exc
    host_clean = host.rstrip(".")
    host_no_zone = host_clean.split("%", 1)[0]
    if (
        host_clean in _BLOCKED_METADATA_HOSTS
        or host_no_zone in _BLOCKED_METADATA_HOSTS
        or host_clean.startswith("metadata.")
        or host_clean.endswith(".metadata.internal")
    ):
        raise error_cls(
            f"Blocked OpenAI-compatible api_base_url '{cleaned}': cloud metadata host '{host}' is not allowed."
        )
    try:
        ip_obj = ipaddress.ip_address(host_no_zone)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        _assert_ip_allowed(ip_obj, cleaned, host, error_cls)
    else:
        try:
            addr_infos = socket.getaddrinfo(host_clean, int(port), type=socket.SOCK_STREAM)
        except OSError:
            addr_infos = []
        for _fam, _socktype, _proto, _canon, sockaddr in addr_infos:
            if not sockaddr:
                continue
            resolved_host = str(sockaddr[0]).split("%", 1)[0]
            try:
                resolved_ip = ipaddress.ip_address(resolved_host)
            except ValueError:
                continue
            _assert_ip_allowed(resolved_ip, cleaned, host, error_cls)

    if allowed_origin:
        expected_origin = _origin_tuple(allowed_origin)
        actual_origin = (scheme, host_no_zone, int(port))
        if expected_origin is None or actual_origin != expected_origin:
            raise error_cls(
                f"Blocked OpenAI-compatible URL '{cleaned}': origin does not match managed server '{allowed_origin}'."
            )
    elif require_allowlist:
        if not is_openai_host_allowed(host_no_zone, int(port)):
            host_disp = f"[{host_no_zone}]:{int(port)}" if ":" in host_no_zone else f"{host_no_zone}:{int(port)}"
            raise error_cls(
                f"Blocked OpenAI-compatible api_base_url '{cleaned}': host '{host_disp}' is not in "
                "the operator allow-list. Add it (e.g. '127.0.0.1:11434') to 'allowed_openai_hosts' "
                "in ziggart_config.json or set ZIGGART_ALLOWED_OPENAI_HOSTS."
            )
    return cleaned


class _ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validates 3xx redirect targets to prevent SSRF via OpenAI-compatible endpoints."""

    def __init__(self, *, allowed_origin: str = "", require_allowlist: bool = True) -> None:
        super().__init__()
        self._allowed_origin = allowed_origin
        self._require_allowlist = require_allowlist

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target_url = urljoin(req.full_url, newurl)
        _validate_openai_base_url(
            target_url,
            error_cls=EmbeddedLlamaError,
            require_allowlist=self._require_allowlist,
            allowed_origin=self._allowed_origin,
        )
        return super().redirect_request(req, fp, code, msg, headers, target_url)


_STDLIB_URLOPEN = urllib.request.urlopen
_OPENAI_URL_OPENER = urllib.request.build_opener(_ValidatingRedirectHandler())


def _urlopen_validated(
    req: urllib.request.Request,
    *,
    timeout: float,
    allowed_origin: str = "",
    require_allowlist: bool = True,
) -> Any:
    _validate_openai_base_url(
        req.full_url,
        error_cls=EmbeddedLlamaError,
        require_allowlist=require_allowlist,
        allowed_origin=allowed_origin,
    )
    if urllib.request.urlopen is _STDLIB_URLOPEN:
        if not allowed_origin and require_allowlist:
            return _OPENAI_URL_OPENER.open(req, timeout=timeout)
        opener = urllib.request.build_opener(
            _ValidatingRedirectHandler(
                allowed_origin=allowed_origin,
                require_allowlist=require_allowlist,
            )
        )
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


VALID_REASONING_EFFORTS: tuple[str, ...] = ("auto", "max", "xhigh", "high", "medium", "low", "off")
_OVERRIDE_TENSOR_ENTRY_RE = re.compile(r"^(?!-)[\w.\-|*+?()\[\]\\]+=[\w]+$")


def validate_override_tensors(raw: str) -> list[str]:
    """
    Parse and validate comma/newline-separated llama-server `-ot` tensor override rules
    (e.g. `per_layer_token_embd=CPU`). Raises ValueError on malformed entries.
    """
    text = (raw or "").strip()
    if not text:
        return []
    entries: list[str] = []
    for part in re.split(r"[\r\n,]+", text):
        item = part.strip()
        if not item:
            continue
        if not _OVERRIDE_TENSOR_ENTRY_RE.match(item):
            raise ValueError(
                f"Invalid override_tensors entry {item!r}. Expected 'pattern=BUFFER_TYPE' "
                "(e.g. 'per_layer_token_embd=CPU')."
            )
        entries.append(item)
    return entries


def _detect_reasoning_family(arch: str = "", model_id: str = "", extra_hint: str = "") -> str:
    """Detect model families with custom reasoning_effort / thinking semantics."""
    hay = f"{arch or ''} {model_id or ''} {extra_hint or ''}".strip().lower()
    if any(tok in hay for tok in ("nemochonk", "mistral5", "mistral-5", "mistral_5")):
        return "nemochonk"
    if any(tok in hay for tok in ("muse-glimmer", "muse_glimmer", "museglimmer")):
        return "muse_glimmer"
    if any(tok in hay for tok in ("qwen4", "qwen-4", "qwen_4")):
        return "qwen4"
    return ""


def _resolve_model_reasoning_payload(
    enable_thinking: bool,
    reasoning_effort: str = "auto",
    family: str = "",
) -> tuple[dict[str, Any], str]:
    """
    Return `(chat_template_kwargs, top_level_reasoning_effort)` tailored for `family`.
    - `nemochonk`: reasoning-only (`low` / `high` / `max`); never emits `enable_thinking: False` or `off`.
    - `muse_glimmer`: accepts `low` / `medium` / `high` / `xhigh`.
    - `qwen4`: accepts `xhigh` / `high` / `low` / `off` (maps `max` -> `xhigh`, `medium` -> `high`).
    - default (`""`): preserves exact `_build_chat_template_kwargs()` behavior with no top-level override.
    """
    effort = (reasoning_effort or "auto").strip().lower()
    if effort not in VALID_REASONING_EFFORTS:
        effort = "auto"

    if family == "nemochonk":
        if effort in ("low", "high", "max"):
            mapped = effort
        elif effort == "xhigh":
            mapped = "max"
        elif effort == "medium":
            mapped = "high"
        elif effort == "off":
            mapped = "low"
        else:  # auto
            mapped = "high" if enable_thinking else "low"
        return {"reasoning_effort": mapped}, mapped

    if family == "muse_glimmer":
        if effort in ("low", "medium", "high", "xhigh"):
            mapped = effort
        elif effort == "max":
            mapped = "xhigh"
        elif effort == "off":
            mapped = "low"
        else:  # auto
            mapped = "high" if enable_thinking else "low"
        return {"reasoning_effort": mapped}, mapped

    if family == "qwen4":
        if effort == "max":
            mapped = "xhigh"
        elif effort == "medium":
            mapped = "high"
        else:
            mapped = effort
        return _build_chat_template_kwargs(enable_thinking, mapped), ""

    return _build_chat_template_kwargs(enable_thinking, effort), ""


def _build_chat_template_kwargs(
    enable_thinking: bool,
    reasoning_effort: str = "auto",
) -> dict[str, Any]:
    """
    Build llama-server `chat_template_kwargs` without conflicting `enable_thinking` /
    `reasoning_effort` combinations (Qwen4's Jinja template raises on conflicts).
    """
    effort = (reasoning_effort or "auto").strip().lower()
    if effort not in VALID_REASONING_EFFORTS:
        effort = "auto"
    if not enable_thinking or effort == "off":
        if effort == "auto":
            return {"enable_thinking": False}
        return {"enable_thinking": False, "reasoning_effort": "off"}
    if effort == "auto":
        return {"enable_thinking": True}
    return {"enable_thinking": True, "reasoning_effort": effort}


@dataclass(frozen=True)
class ModelConfig:
    model_path: str = ""
    mmproj_path: str = ""
    context_size: int = 8192
    gpu_layers: int = -1
    threads: int = 4
    flash_attention: bool = True
    mmproj_on_gpu: bool = True
    enable_prefix_cache: bool = True
    prefix_cache_mb: int = 256
    kv_cache_type: str = "f16"
    n_batch: int = 512
    backend: str = "in_process_gguf"
    api_base_url: str = ""
    api_key: str = ""
    api_model: str = ""
    request_timeout: float = 300.0
    llama_server_path: str = ""
    auto_download_llama_server: bool = False
    image_min_tokens: int = -1
    verbose_cli: bool = False
    extra_shards: tuple[str, ...] = ()
    n_cpu_moe: int = 0
    override_tensors: str = ""
    speculative_mtp: bool = False
    draft_model_path: str = ""
    speculative_dflash: str = "off"
    magnitude_path: str = ""
    magnitude_ssd_dir: str = ""
    magnitude_local_gguf_dir: str = ""
    magnitude_auto_download: bool = True
    magnitude_auto_pull: bool = True
    magnitude_unload_mode: str = "stop_model"

    @property
    def uses_local_vram(self) -> bool:
        """True for any backend occupying local GPU VRAM (in_process_gguf, auto, llama_server, magnitude)."""
        return not _is_openai_backend(self.backend)

    @property
    def requires_explicit_mmproj(self) -> bool:
        """True only for local GGUF backends that require a separate mmproj GGUF file for vision."""
        b = (self.backend or "in_process_gguf").strip().lower()
        return not _is_openai_backend(b) and b != "magnitude"

    @property
    def is_configured(self) -> bool:
        """True if this config targets a usable local GGUF, Magnitude model, or OpenAI-compatible endpoint."""
        b = (self.backend or "in_process_gguf").strip().lower()
        if _is_openai_backend(b):
            return bool((self.api_base_url or "").strip())
        if b == "magnitude":
            return bool((self.api_model or "").strip())
        return bool((self.model_path or "").strip())


_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_UNCLOSED_THINK_CLOSE_RE = re.compile(r"^[\s\S]*?</think>", re.IGNORECASE)
_UNCLOSED_THINK_OPEN_RE = re.compile(r"<think>[\s\S]*$", re.IGNORECASE)

# Gemma 4 reasoning blocks (<|channel>thought ... <channel|> and variants)
_GEMMA_CHANNEL_BLOCK_RE = re.compile(
    r"<\|channel\|?>\s*thought\b[\s\S]*?<\|?channel\|?>",
    re.IGNORECASE,
)
_GEMMA_CHANNEL_UNCLOSED_RE = re.compile(
    r"<\|channel\|?>\s*thought\b[\s\S]*$",
    re.IGNORECASE,
)
_GEMMA_CHANNEL_ORPHAN_CLOSE_RE = re.compile(
    r"^[\s\S]*?<channel\|>",
    re.IGNORECASE,
)

# Alternate <thought> / <|thought|> markers
_THOUGHT_TAG_BLOCK_RE = re.compile(
    r"<\|?thought\|?>[\s\S]*?</\|?thought\|?>",
    re.IGNORECASE,
)
_THOUGHT_TAG_UNCLOSED_RE = re.compile(
    r"<\|?thought\|?>[\s\S]*$",
    re.IGNORECASE,
)

_MISTRAL_THINK_BLOCK_RE = re.compile(r"\[THINK\][\s\S]*?\[/THINK\]", re.IGNORECASE)
_MISTRAL_UNCLOSED_CLOSE_RE = re.compile(r"^[\s\S]*?\[/THINK\]", re.IGNORECASE)
_MISTRAL_UNCLOSED_OPEN_RE = re.compile(r"\[THINK\][\s\S]*$", re.IGNORECASE)
_MUSE_SELF_CHANNEL_BLOCK_RE = re.compile(
    r"<\|start\|>\s*assistant\s+to\s*=\s*self\s*<\|message\|>[\s\S]*?(?:<\|eom\|>|<\|eot\|>|<\|end\|>|(?=<\|start\|>))",
    re.IGNORECASE,
)
_MUSE_SELF_CHANNEL_UNCLOSED_RE = re.compile(
    r"<\|start\|>\s*assistant\s+to\s*=\s*self\s*<\|message\|>[\s\S]*$",
    re.IGNORECASE,
)
_MUSE_PLAIN_CHANNEL_RE = re.compile(
    r"(?:^|\n)\s*(?:assistant\s+)?to\s*=\s*self\b[\s\S]*?(?:^|\n)\s*(?:assistant\s+)?to\s*=\s*user\b\s*:?\s*",
    re.IGNORECASE,
)
_HARMONY_ANALYSIS_BLOCK_RE = re.compile(
    r"<\|channel\|?>\s*analysis\s*<\|message\|>[\s\S]*?(?:<\|end\|>|<\|return\|>|(?=<\|start\|>)|(?=<\|channel\|?>))",
    re.IGNORECASE,
)
_HARMONY_ANALYSIS_UNCLOSED_RE = re.compile(
    r"<\|channel\|?>\s*analysis\s*<\|message\|>[\s\S]*$",
    re.IGNORECASE,
)
_MUSE_CHANNEL_MARKER_RE = re.compile(
    r"<\|start\|>\s*assistant(?:\s+to\s*=\s*[\w.:-]+)?\s*<\|message\|>"
    r"|<\|channel\|?>\s*(?:final|commentary|analysis)\s*<\|message\|>"
    r"|<\|(?:eom|eot|end|start|message|return)\|>",
    re.IGNORECASE,
)
_ATEM_FUNC_CALLS_BLOCK_RE = re.compile(
    r"<atem:function_calls\b[^>]*>[\s\S]*?</atem:function_calls>",
    re.IGNORECASE,
)
_ATEM_SELF_BLOCK_RE = re.compile(
    r"<(atem:[a-z0-9_-]+)\b[^>]*\bto\s*=\s*['\"]?self['\"]?[^>]*>[\s\S]*?</\1>",
    re.IGNORECASE,
)
_ATEM_TAG_RE = re.compile(r"</?atem:[^>]+>", re.IGNORECASE)

_ALL_THINK_MARKERS_RE = re.compile(
    r"</?think>|\[/?THINK\]|<\|?thought\|?>|</\|?thought\|?>|<\|channel\|?>\s*thought\b|<\|?channel\|?>|</?answer>"
    r"|<\|start\|>\s*assistant(?:\s+to\s*=\s*[\w.:-]+)?\s*<\|message\|>|<\|(?:eom|eot|end|start|message)\|>"
    r"|</?atem:[^>]+>",
    re.IGNORECASE,
)

# GLM-4.1V-Thinking wraps final output in <answer>...</answer>
_ANSWER_TAG_RE = re.compile(r"</?answer>", re.IGNORECASE)


def strip_thinking_tags(text: str, *, fallback_to_inner: bool = True) -> str:
    """
    Removes <think>...</think>, Mistral [THINK]...[/THINK], Gemma 4 <|channel>thought...<channel|>,
    Harmony <|channel|>analysis<|message|>..., Muse-Glimmer ATEM to=self channels &
    <atem:function_calls>...</atem:function_calls>, and <thought>...</thought> reasoning blocks
    emitted by thinking VLMs, unwraps <answer>...</answer> tags (e.g. GLM-4.1V-9B-Thinking),
    and handles truncated unclosed blocks. When `fallback_to_inner=False`, returns "" instead of
    leaking raw internal thoughts if no final answer was emitted outside the reasoning block.
    """
    if not isinstance(text, str) or not text:
        return ""
    low = text.lower()
    if (
        "<think" not in low
        and "</think>" not in low
        and "[think]" not in low
        and "[/think]" not in low
        and "<|channel" not in low
        and "<channel|>" not in low
        and "<thought>" not in low
        and "</thought>" not in low
        and "<|thought|>" not in low
        and "</|thought|>" not in low
        and "<answer" not in low
        and "</answer>" not in low
        and "<atem:" not in low
        and "</atem:" not in low
        and "<|start|>" not in low
        and "<|message|>" not in low
        and "<|eom|>" not in low
        and "<|eot|>" not in low
        and "<|end|>" not in low
        and not ("to=self" in low and "to=user" in low)
    ):
        return text.strip()

    cleaned = text
    cleaned = _THINK_BLOCK_RE.sub("", cleaned)
    cleaned = _MISTRAL_THINK_BLOCK_RE.sub("", cleaned)
    cleaned = _GEMMA_CHANNEL_BLOCK_RE.sub("", cleaned)
    cleaned = _HARMONY_ANALYSIS_BLOCK_RE.sub("", cleaned)
    cleaned = _THOUGHT_TAG_BLOCK_RE.sub("", cleaned)
    cleaned = _MUSE_SELF_CHANNEL_BLOCK_RE.sub("", cleaned)
    cleaned = _ATEM_FUNC_CALLS_BLOCK_RE.sub("", cleaned)
    cleaned = _ATEM_SELF_BLOCK_RE.sub("", cleaned)
    if "to=self" in cleaned.lower() and "to=user" in cleaned.lower():
        cleaned = _MUSE_PLAIN_CHANNEL_RE.sub("", cleaned)

    if "</think>" in cleaned.lower():
        cleaned = _UNCLOSED_THINK_CLOSE_RE.sub("", cleaned)
    if "[/think]" in cleaned.lower():
        cleaned = _MISTRAL_UNCLOSED_CLOSE_RE.sub("", cleaned)
    if "<channel|>" in cleaned.lower():
        cleaned = _GEMMA_CHANNEL_ORPHAN_CLOSE_RE.sub("", cleaned)

    if "<think>" in cleaned.lower():
        before_open = _UNCLOSED_THINK_OPEN_RE.sub("", cleaned).strip()
        cleaned = before_open if before_open else ""
    if "[think]" in cleaned.lower():
        before_open = _MISTRAL_UNCLOSED_OPEN_RE.sub("", cleaned).strip()
        cleaned = before_open if before_open else ""
    if "<|channel" in cleaned.lower():
        before_open = _HARMONY_ANALYSIS_UNCLOSED_RE.sub("", cleaned).strip()
        before_open = _GEMMA_CHANNEL_UNCLOSED_RE.sub("", before_open).strip()
        cleaned = before_open if before_open else ""
    if "<thought>" in cleaned.lower() or "<|thought|>" in cleaned.lower():
        before_open = _THOUGHT_TAG_UNCLOSED_RE.sub("", cleaned).strip()
        cleaned = before_open if before_open else ""
    if "<|start|>" in cleaned.lower():
        before_open = _MUSE_SELF_CHANNEL_UNCLOSED_RE.sub("", cleaned).strip()
        cleaned = before_open if before_open else ""

    cleaned = _MUSE_CHANNEL_MARKER_RE.sub("", cleaned)
    cleaned = _ATEM_TAG_RE.sub("", cleaned)
    cleaned = _ANSWER_TAG_RE.sub("", cleaned).strip()
    if cleaned:
        return cleaned

    if not fallback_to_inner:
        return ""

    # Fallback: if the model only emitted text inside a reasoning tag before hitting max_tokens,
    # unwrap the inner text (returning "" if there were only empty markers).
    inner = _ALL_THINK_MARKERS_RE.sub("", text).strip()
    return inner


_VRAM_EVICTORS_LOCK = threading.Lock()
_VRAM_EVICTORS: dict[str, Callable[[], None]] = {}


def register_vram_evictor(name: str, fn: Callable[[], None]) -> None:
    """Register a named VRAM eviction callback for cross-manager coordination."""
    key = (name or "").strip()
    if not key or not callable(fn):
        raise ValueError("register_vram_evictor requires a non-empty name and callable fn.")
    with _VRAM_EVICTORS_LOCK:
        _VRAM_EVICTORS[key] = fn


def release_ziggart_vram(
    exclude: str | None = None,
    *,
    skip_prefixes: tuple[str, ...] = (),
) -> None:
    """Invoke all registered Ziggart VRAM evictors except `exclude` and `skip_prefixes`."""
    with _VRAM_EVICTORS_LOCK:
        snapshot = list(_VRAM_EVICTORS.items())
    for name, fn in snapshot:
        if exclude is not None and name == exclude:
            continue
        if skip_prefixes and name.startswith(skip_prefixes):
            continue
        try:
            fn()
        except Exception as exc:
            logging.warning(f"[Ziggart VRAM] Evictor '{name}' failed: {exc}")


def release_comfy_vram() -> None:
    """Ask ComfyUI to evict its managed models before loading the VLM."""
    try:
        import comfy.model_management as model_management

        model_management.unload_all_models()
        model_management.soft_empty_cache()
    except (ImportError, AttributeError):
        pass


def empty_accelerator_cache() -> None:
    gc.collect()
    try:
        import comfy.model_management as model_management

        model_management.soft_empty_cache()
    except (ImportError, AttributeError):
        pass


def _messages_have_images(messages: list[dict[str, Any]]) -> bool:
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    return True
    return False


def _count_message_images(messages: list[dict[str, Any]]) -> int:
    count = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    count += 1
    return count


def _count_message_text_chars(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    total += len(str(part.get("text") or ""))
    return total


def _estimate_image_kv_tokens(url: str, *, image_min_tokens: int = -1, arch: str = "") -> int:
    est = 1024
    if isinstance(url, str) and url.startswith("data:image/") and ";base64," in url:
        try:
            b64_part = url.split(";base64,", 1)[1]
            raw = base64.b64decode(b64_part, validate=False)
            from PIL import Image

            with Image.open(io.BytesIO(raw)) as pil_img:
                w, h = pil_img.size
            grid_est = ((int(w) + 27) // 28) * ((int(h) + 27) // 28)
            est = min(grid_est, 1120) if arch in ("gemma3", "gemma4") else grid_est
        except Exception:
            est = 1024
    elif arch in ("gemma3", "gemma4"):
        est = min(est, 1120)
    min_floor = int(image_min_tokens) if int(image_min_tokens) > 0 else 0
    return max(256, min_floor, int(est))


def _estimate_prompt_kv_tokens(
    messages: list[dict[str, Any]],
    *,
    image_min_tokens: int = -1,
    arch: str = "",
) -> tuple[int, int]:
    est_text = max(16, _count_message_text_chars(messages) // 3 + 32)
    est_img = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    img_obj = part.get("image_url")
                    url = img_obj.get("url", "") if isinstance(img_obj, dict) else str(img_obj or "")
                    est_img += _estimate_image_kv_tokens(
                        url,
                        image_min_tokens=image_min_tokens,
                        arch=arch,
                    )
    return est_text, est_img


def _is_kv_cache_exhausted_error(exc: Exception) -> bool:
    low = str(exc).lower()
    return any(
        needle in low
        for needle in (
            "failed completely even with batch size 1",
            "failed to find a memory slot",
            "kv slots full",
            "exceed context window",
        )
    )


def _extract_local_perf(model: Any) -> dict[str, float | int]:
    ctx = getattr(model, "_ctx", None)
    perf_fn = getattr(ctx, "perf_context", None)
    if not callable(perf_fn):
        return {}
    try:
        perf = perf_fn()
    except Exception:
        return {}
    if perf is None:
        return {}
    out: dict[str, float | int] = {}
    for int_field in ("n_eval", "n_p_eval", "n_reused"):
        val = getattr(perf, int_field, None)
        if isinstance(val, (int, float)):
            out[int_field] = int(val)
    for float_field in ("t_eval_ms", "t_p_eval_ms", "t_start_ms", "t_load_ms"):
        val = getattr(perf, float_field, None)
        if isinstance(val, (int, float)):
            out[float_field] = float(val)
    return out


def _format_vlm_stats_line(
    stats: dict[str, Any],
    *,
    elapsed_s: float,
    raw_chars: int,
    out_chars: int,
    stripped_thinking: bool,
) -> str:
    parts: list[str] = [f"Done in {elapsed_s:.2f}s"]
    usage = stats.get("usage") if isinstance(stats.get("usage"), dict) else {}
    timings = stats.get("timings") if isinstance(stats.get("timings"), dict) else {}
    perf = stats.get("perf") if isinstance(stats.get("perf"), dict) else {}

    prompt_tok = int(timings.get("prompt_n") or usage.get("prompt_tokens") or perf.get("n_p_eval") or 0)
    prompt_ms = float(timings.get("prompt_ms") or perf.get("t_p_eval_ms") or 0.0)
    prompt_tps = float(timings.get("prompt_per_second") or 0.0)
    if prompt_tps <= 0.0 and prompt_tok > 0 and prompt_ms > 0.0:
        prompt_tps = prompt_tok / (prompt_ms / 1000.0)
    cache_n = int(timings.get("cache_n") or 0)

    if prompt_tok > 0 or prompt_ms > 0.0 or cache_n > 0:
        prompt_bits: list[str] = []
        if prompt_tok > 0:
            prompt_bits.append(f"{prompt_tok} tok")
        if prompt_tps > 0.0:
            prompt_bits.append(f"@ {prompt_tps:.1f} tok/s")
        if prompt_ms > 0.0:
            prompt_bits.append(f"({prompt_ms / 1000.0:.2f}s)")
        if cache_n > 0:
            prompt_bits.append(f"cached: {cache_n} tok")
        parts.append("prompt: " + " ".join(prompt_bits))

    gen_tok = int(timings.get("predicted_n") or usage.get("completion_tokens") or perf.get("n_eval") or 0)
    eval_ms = float(timings.get("predicted_ms") or perf.get("t_eval_ms") or 0.0)
    gen_tps = float(timings.get("predicted_per_second") or 0.0)
    if gen_tps <= 0.0:
        n_eval = int(perf.get("n_eval") or 0)
        t_eval_ms = float(perf.get("t_eval_ms") or 0.0)
        if n_eval > 0 and t_eval_ms > 0.0:
            gen_tps = n_eval / (t_eval_ms / 1000.0)
        elif gen_tok > 0 and elapsed_s > 0.0:
            gen_tps = gen_tok / elapsed_s

    ttft_s = stats.get("ttft_s")
    chunk_count = int(stats.get("chunk_count") or 0)
    if gen_tok > 0:
        gen_bits: list[str] = [f"{gen_tok} tok"]
        if gen_tps > 0.0:
            gen_bits.append(f"@ {gen_tps:.1f} tok/s")
        if eval_ms > 0.0:
            gen_bits.append(f"(eval: {eval_ms / 1000.0:.2f}s)")
        parts.append("gen: " + " ".join(gen_bits))
    elif chunk_count > 0:
        gen_s = max(1e-6, elapsed_s - float(ttft_s)) if isinstance(ttft_s, (int, float)) else elapsed_s
        if gen_s > 0.0:
            parts.append(f"gen: {chunk_count} chunks @ {chunk_count / gen_s:.1f} chunks/s")

    if isinstance(ttft_s, (int, float)) and ttft_s >= 0.0:
        parts.append(f"ttft: {float(ttft_s):.2f}s")

    finish_reason = stats.get("finish_reason")
    if finish_reason:
        parts.append(f"finish: {finish_reason}")

    out_part = f"out: {out_chars} chars"
    if stripped_thinking and raw_chars > out_chars:
        out_part += f" (thinking stripped: {raw_chars - out_chars} chars)"
    parts.append(out_part)
    return " | ".join(parts)


def _close_handler_safely(handler: Any) -> None:
    if handler is None:
        return
    try:
        if hasattr(handler, "close"):
            handler.close()
        elif hasattr(handler, "_exit_stack") and handler._exit_stack is not None:
            handler._exit_stack.close()
    except Exception:
        pass


def _find_llama_server_in_dir(target_dir: str) -> str:
    """Locate `llama-server` inside an explicit installer/managed directory."""
    cleaned = (target_dir or "").strip().strip('"')
    if not cleaned:
        return ""
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    for cand in (
        os.path.join(cleaned, exe_name),
        os.path.join(cleaned, "build", "bin", exe_name),
    ):
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return ""


def find_llama_server_binary(custom_path: str = "") -> str:
    """
    Locate a trusted local `llama-server` binary inside Ziggart-Nodes/bin/llama.cpp/
    (or its build/bin/ subdirectory) or matching the exact operator-configured path
    from ziggart_config.json / ZIGGART_LLAMA_SERVER_PATH.
    Raises EmbeddedLlamaError if an untrusted workflow-supplied *custom_path* is given.
    """
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    exe_names = (
        ("llama-server.exe", "llama-server")
        if os.name == "nt"
        else ("llama-server", "llama-server.exe")
    )
    op_path = get_operator_binary_path("llama_server")

    custom_clean = (custom_path or "").strip().strip('"')
    if custom_clean:
        try:
            validated = validate_allowed_binary_path(
                custom_clean,
                allowed_bin_dir=DEFAULT_LLAMA_SERVER_DIR,
                operator_path=op_path,
                exe_names=exe_names,
            )
        except PermissionError as exc:
            raise EmbeddedLlamaError(str(exc)) from exc
        if validated and os.path.isfile(validated):
            return os.path.abspath(validated)
        return ""

    candidates: list[str] = []
    if op_path:
        if os.path.isdir(op_path):
            candidates.append(os.path.join(op_path, exe_name))
            candidates.append(os.path.join(op_path, "build", "bin", exe_name))
        else:
            candidates.append(op_path)

    candidates.append(os.path.join(DEFAULT_LLAMA_SERVER_DIR, exe_name))
    candidates.append(os.path.join(DEFAULT_LLAMA_SERVER_DIR, "build", "bin", exe_name))

    for cand in candidates:
        if cand and os.path.isfile(cand):
            return os.path.abspath(cand)
    return ""


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            parts = _validate_archive_relpath(member.filename)
            if not parts:
                continue
            target_path = (dest_resolved / Path(*parts)).resolve()
            if not target_path.is_relative_to(dest_resolved):
                raise EmbeddedLlamaError(f"Blocked unsafe zip entry path: {member.filename}")
            posix_attr = (member.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(posix_attr):
                with zf.open(member, "r") as src:
                    linkname = src.read().decode("utf-8", errors="replace").strip()
                link_parts = _validate_archive_relpath(linkname)
                if not link_parts:
                    raise EmbeddedLlamaError(
                        f"Blocked unsafe zip symlink entry '{member.filename}' -> '{linkname}'"
                    )
                link_target = (target_path.parent / Path(*link_parts)).resolve()
                if not link_target.is_relative_to(dest_resolved):
                    raise EmbeddedLlamaError(
                        f"Blocked zip symlink escaping destination '{member.filename}' -> '{linkname}'"
                    )
                target_path.parent.mkdir(parents=True, exist_ok=True)
                if target_path.exists() or target_path.is_symlink():
                    target_path.unlink()
                os.symlink(linkname, target_path)
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(target_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            if os.name != "nt":
                unix_mode = posix_attr & 0o777
                if unix_mode:
                    try:
                        os.chmod(target_path, unix_mode)
                    except OSError:
                        pass


def _validate_archive_relpath(raw_name: str) -> list[str]:
    if not raw_name or "\x00" in raw_name:
        raise EmbeddedLlamaError(f"Blocked unsafe archive entry name: {raw_name!r}")
    if raw_name.startswith(("/", "\\")) or Path(raw_name).is_absolute():
        raise EmbeddedLlamaError(f"Blocked absolute archive entry path: {raw_name!r}")
    normalized = raw_name.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts) or any(":" in p for p in parts):
        raise EmbeddedLlamaError(f"Blocked archive path traversal entry: {raw_name!r}")
    return parts


def _safe_extract_tar_gz(archive_path: Path, dest_path: Path) -> None:
    dest_resolved = dest_path.resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            parts = _validate_archive_relpath(member.name)
            if not parts:
                continue
            target_path = (dest_resolved / Path(*parts)).resolve()
            if not target_path.is_relative_to(dest_resolved):
                raise EmbeddedLlamaError(f"Blocked unsafe tar entry path: {member.name}")

            if member.issym() or member.islnk():
                linkname = member.linkname or ""
                link_parts = _validate_archive_relpath(linkname)
                if not link_parts:
                    raise EmbeddedLlamaError(
                        f"Blocked unsafe tar link entry '{member.name}' -> '{linkname}'"
                    )
                if member.issym():
                    link_target = (target_path.parent / Path(*link_parts)).resolve()
                else:
                    link_target = (dest_resolved / Path(*link_parts)).resolve()
                if not link_target.is_relative_to(dest_resolved):
                    raise EmbeddedLlamaError(
                        f"Blocked tar link escaping destination '{member.name}' -> '{linkname}'"
                    )
                target_path.parent.mkdir(parents=True, exist_ok=True)
                if target_path.exists() or target_path.is_symlink():
                    target_path.unlink()
                if member.issym():
                    os.symlink(linkname, target_path)
                else:
                    if link_target.exists():
                        os.link(link_target, target_path)
                continue

            if member.isdir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue

            if not member.isfile():
                raise EmbeddedLlamaError(f"Blocked unsupported tar entry type for: {member.name}")

            target_path.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, open(target_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            if member.mode:
                try:
                    os.chmod(target_path, member.mode & 0o777)
                except OSError:
                    pass


def _verify_asset_sha256(archive_path: Path, asset: dict[str, Any]) -> None:
    digest = str(asset.get("digest") or "").strip()
    if not digest.lower().startswith("sha256:"):
        logging.warning("Asset '%s' missing sha256 digest prefix or digest: %r", asset.get("name", archive_path.name), digest)
        return
    expected = digest.split(":", 1)[1].strip().lower()
    if not expected:
        raise EmbeddedLlamaError(f"Malformed sha256 digest metadata for '{asset.get('name', '')}': {digest!r}")
    hasher = hashlib.sha256()
    with open(archive_path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    actual = hasher.hexdigest().lower()
    if actual != expected:
        raise EmbeddedLlamaError(
            f"SHA-256 verification failed for '{asset.get('name', archive_path.name)}': "
            f"expected {expected}, got {actual}."
        )


def _select_official_llama_assets(assets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select the best matching Windows CUDA (or CPU fallback) assets from a llama.cpp release."""
    by_name = {str(a.get("name") or ""): a for a in assets if a.get("browser_download_url")}
    names = list(by_name.keys())

    if os.name == "nt":
        for cuda_tag in ("cuda-12.4-x64", "cuda-13.5-x64"):
            main_matches = [
                n for n in names if n.startswith("llama-") and cuda_tag in n and n.endswith(".zip")
            ]
            if not main_matches:
                continue
            selected = [by_name[main_matches[0]]]
            cudart_matches = [
                n for n in names if n.startswith("cudart-llama-") and cuda_tag in n and n.endswith(".zip")
            ]
            if cudart_matches:
                selected.append(by_name[cudart_matches[0]])
            return selected

        # Fallback: match any newer Windows CUDA x64 tag (e.g. cuda-13.6-x64, cuda-12.8-x64)
        generic_cuda = sorted(
            n for n in names if n.startswith("llama-") and "win-cuda-" in n and n.endswith("-x64.zip")
        )
        if generic_cuda:
            chosen = generic_cuda[-1]
            selected = [by_name[chosen]]
            suffix_idx = chosen.find("win-cuda-")
            if suffix_idx != -1:
                cuda_suffix = chosen[suffix_idx:]
                cudart_matches = [
                    n for n in names if n.startswith("cudart-llama-") and n.endswith(cuda_suffix)
                ]
                if cudart_matches:
                    selected.append(by_name[cudart_matches[0]])
            return selected

        cpu_matches = [
            n for n in names if n.startswith("llama-") and "cpu-x64" in n and n.endswith(".zip")
        ]
        if cpu_matches:
            return [by_name[cpu_matches[0]]]
    else:
        for linux_tag in ("ubuntu-x64", "ubuntu-vulkan-x64"):
            main_matches = [
                n for n in names if n.startswith("llama-") and linux_tag in n and n.endswith((".zip", ".tar.gz", ".tgz"))
            ]
            if main_matches:
                return [by_name[main_matches[0]]]
    return []


_LLAMA_SERVER_RELEASE_TAG_FILE = ".release_tag"

_OUTDATED_LLAMA_SERVER_SIGNATURES: tuple[str, ...] = (
    "unknown model architecture",
    "unknown projector type",
    "unknown clip projector",
    "unsupported model architecture",
    "invalid argument: --spec-type",
    "unknown speculative type",
)


def _is_portable_llama_server_binary(
    exe_path: str,
    dest_dir: str | None = None,
) -> bool:
    if not exe_path:
        return False
    target_dir = dest_dir or DEFAULT_LLAMA_SERVER_DIR
    try:
        return Path(exe_path).resolve().is_relative_to(Path(target_dir).resolve())
    except OSError:
        return False


def _read_llama_server_release_tag(dest_dir: str | None = None) -> str:
    target_dir = dest_dir or DEFAULT_LLAMA_SERVER_DIR
    tag_file = Path(target_dir).resolve() / _LLAMA_SERVER_RELEASE_TAG_FILE
    if not tag_file.is_file():
        return ""
    try:
        return tag_file.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _stderr_indicates_outdated_llama_server(stderr_tail: str) -> bool:
    low = (stderr_tail or "").lower()
    return any(sig in low for sig in _OUTDATED_LLAMA_SERVER_SIGNATURES)


def download_official_llama_server(
    dest_dir: str | None = None,
    release_tag: str = "latest",
    *,
    force_update: bool = False,
    skip_if_same_tag: bool = False,
) -> str:
    """
    Downloads the official ggml-org/llama.cpp Windows CUDA binary bundle (including `llama-server.exe`
    and `cudart` DLLs) into gitignored `bin/llama.cpp/` and returns the executable path.
    """
    target_dir = dest_dir or DEFAULT_LLAMA_SERVER_DIR
    if not force_update:
        existing = _find_llama_server_in_dir(target_dir)
        if existing:
            return existing

    clean_tag = urllib.parse.quote(str(release_tag).strip(), safe="")
    api_url = (
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15"
        if clean_tag in ("", "latest")
        else f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{clean_tag}"
    )
    req = urllib.request.Request(
        api_url,
        headers={"User-Agent": "Ziggart-Nodes/1.10", "Accept": "application/vnd.github+json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        raise EmbeddedLlamaError(
            f"Failed to query official ggml-org/llama.cpp release metadata ({api_url}): {exc}"
        ) from exc

    releases = raw_payload if isinstance(raw_payload, list) else [raw_payload]
    release_data: dict[str, Any] = releases[0] if releases else {}
    selected_assets: list[dict[str, Any]] = []
    for candidate_rel in releases:
        if candidate_rel.get("draft"):
            continue
        assets = _select_official_llama_assets(candidate_rel.get("assets") or [])
        if assets:
            release_data = candidate_rel
            selected_assets = assets
            break

    if not selected_assets:
        raise EmbeddedLlamaError(
            "Could not find a compatible Windows/Linux llama.cpp release archive in "
            f"release {release_data.get('tag_name', release_tag)!r}."
        )

    dest_path = Path(target_dir).resolve()
    dest_path.mkdir(parents=True, exist_ok=True)
    selected_tag = str(release_data.get("tag_name") or "").strip()
    if skip_if_same_tag and selected_tag:
        installed_tag = _read_llama_server_release_tag(str(dest_path))
        if installed_tag and installed_tag == selected_tag:
            existing = _find_llama_server_in_dir(str(dest_path))
            if existing:
                return existing

    print(
        f"[Ziggart LLM] Downloading official llama.cpp {selected_tag} "
        f"into {dest_path}...",
        file=sys.stderr,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        for asset in selected_assets:
            asset_name = str(asset["name"])
            asset_url = str(asset["browser_download_url"])
            parsed_url = urllib.parse.urlparse(asset_url)
            if parsed_url.scheme.lower() != "https":
                raise EmbeddedLlamaError(f"Unsupported asset URL scheme (must be https): {asset_url}")
            hostname = (parsed_url.hostname or "").lower()
            if hostname != "github.com" and not hostname.endswith(".githubusercontent.com") and not hostname.endswith(".github.com"):
                raise EmbeddedLlamaError(f"Unsupported asset URL hostname (must be GitHub): {asset_url}")
            archive_path = tmp_root / asset_name
            dl_req = urllib.request.Request(asset_url, headers={"User-Agent": "Ziggart-Nodes/1.10"})
            try:
                with urllib.request.urlopen(dl_req, timeout=300) as dl_resp, open(archive_path, "wb") as out_f:
                    shutil.copyfileobj(dl_resp, out_f)
            except Exception as exc:
                raise EmbeddedLlamaError(
                    f"Failed to download llama.cpp asset '{asset_name}': {exc}"
                ) from exc

            _verify_asset_sha256(archive_path, asset)

            lower_name = asset_name.lower()
            if lower_name.endswith(".zip"):
                _safe_extract_zip(archive_path, dest_path)
            elif lower_name.endswith((".tar.gz", ".tgz")):
                _safe_extract_tar_gz(archive_path, dest_path)

    # Flatten nested subfolder if release archive packaged binaries inside a subdirectory
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    direct_exe = dest_path / exe_name
    if force_update or not direct_exe.is_file():
        for found in dest_path.rglob(exe_name):
            parent = found.parent
            if parent != dest_path:
                for item in parent.iterdir():
                    target = dest_path / item.name
                    if item.is_file() or item.is_symlink():
                        if force_update and (target.exists() or target.is_symlink()):
                            try:
                                target.unlink()
                            except OSError:
                                pass
                        if not (target.exists() or target.is_symlink()):
                            shutil.move(str(item), str(target))
                try:
                    if not any(parent.iterdir()):
                        parent.rmdir()
                except OSError:
                    pass
                break

    final_exe = _find_llama_server_in_dir(str(dest_path))
    if not final_exe:
        raise EmbeddedLlamaError(
            f"Downloaded llama.cpp archive into {dest_path}, but '{exe_name}' was not found."
        )
    if selected_tag:
        try:
            (dest_path / _LLAMA_SERVER_RELEASE_TAG_FILE).write_text(
                selected_tag + "\n", encoding="utf-8"
            )
        except OSError:
            pass
    if os.name != "nt":
        try:
            os.chmod(final_exe, 0o755)
        except OSError:
            pass
    return final_exe


_SERVER_PREFERRED_ARCHS: frozenset[str] = frozenset(
    {"qwen4exp", "qwen4", "qwen4moe", "muse-glimmer", "muse_glimmer", "mistral5", "nemochonk"}
)

_ARCH_HANDLER_PRIORITY: dict[str, tuple[str, ...]] = {
    "gemma4": ("Gemma4ChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "gemma3": ("Gemma3ChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "qwen4exp": ("GenericMTMDChatHandler", "MTMDChatHandler"),
    "qwen4": ("GenericMTMDChatHandler", "MTMDChatHandler"),
    "qwen4moe": ("GenericMTMDChatHandler", "MTMDChatHandler"),
    "qwen35": ("Qwen35ChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "qwen3_5": ("Qwen35ChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "qwen35moe": ("Qwen35ChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "qwen3vl": ("Qwen3VLChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "qwen3vlmoe": ("Qwen3VLChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "qwen3": ("Qwen3VLChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "qwen3moe": ("Qwen3VLChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "qwen25vl": ("Qwen25VLChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "qwen2_5_vl": ("Qwen25VLChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "qwen2vl": ("Qwen25VLChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "glm41v": ("GLM41VChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "glm46v": ("GLM46VChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "lfm2vl": ("LFM2VLChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "lfm25vl": ("LFM25VLChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "minicpmv": ("MiniCPMV46ChatHandler", "MiniCPMv45ChatHandler", "MiniCPMv26ChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"),
    "inkling2": ("GenericMTMDChatHandler", "MTMDChatHandler"),
    "inkling2_loop": ("GenericMTMDChatHandler", "MTMDChatHandler"),
}


def _resolve_handler_class(
    arch: str,
    has_chat_template: bool,
    chat_format_mod: Any,
    multimodal_mod: Any = None,
) -> tuple[Any, str]:
    arch_norm = (arch or "").strip().lower()
    candidates = _ARCH_HANDLER_PRIORITY.get(arch_norm)
    if candidates is None:
        candidates = ("GenericMTMDChatHandler", "MTMDChatHandler") if has_chat_template else ("MTMDChatHandler",)

    for cls_name in candidates:
        for mod in (chat_format_mod, multimodal_mod):
            if mod is None:
                continue
            cls = getattr(mod, cls_name, None)
            if cls is not None:
                return cls, cls_name
    raise ImportError("MTMDChatHandler could not be imported from llama_cpp")


def _create_mtmd_chat_handler(
    *,
    mmproj_path: str,
    arch: str,
    has_chat_template: bool,
    use_gpu: bool,
    image_min_tokens: int = -1,
    verbose: bool = False,
) -> tuple[Any, str]:
    """
    Instantiates the best MTMD chat handler in `llama_cpp` for the detected GGUF architecture,
    adapting constructor arguments across different versions of `llama-cpp-python`.
    """
    import llama_cpp.llama_chat_format as chat_format_mod

    try:
        import llama_cpp.llama_multimodal as multimodal_mod
    except ImportError:
        multimodal_mod = None

    cls, cls_name = _resolve_handler_class(arch, has_chat_template, chat_format_mod, multimodal_mod)

    sig_params: dict[str, Any] = {}
    accepts_kwargs = False
    try:
        sig = inspect.signature(cls.__init__)
        sig_params = dict(sig.parameters)
        accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_kwargs = True

    kwargs: dict[str, Any] = {
        "verbose": verbose,
        "use_gpu": use_gpu,
    }
    if "mmproj_path" in sig_params:
        kwargs["mmproj_path"] = mmproj_path
    else:
        kwargs["clip_model_path"] = mmproj_path

    if "chat_format" in sig_params:
        # GenericMTMDChatHandler expects chat_format=None to read tokenizer.chat_template from the GGUF.
        kwargs["chat_format"] = None

    if "enable_thinking" in sig_params:
        kwargs["enable_thinking"] = False

    if int(image_min_tokens) > 0 and ("image_min_tokens" in sig_params or accepts_kwargs):
        kwargs["image_min_tokens"] = int(image_min_tokens)

    try:
        return cls(**kwargs), cls_name
    except TypeError:
        # Defensive retry stripping optional parameters on older wrappers
        for key in ("image_min_tokens", "enable_thinking"):
            kwargs.pop(key, None)
        return cls(**kwargs), cls_name


class EmbeddedModelManager:
    """
    Caches one in-process llama.cpp model (multimodal or text-only), its optional MTMD
    projector, optional RAM prefix KV cache, a managed local llama-server subprocess,
    or an OpenAI-compatible remote VLM/LLM endpoint.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stderr_lock = threading.Lock()
        self._model: Any = None
        self._handler: Any = None
        self._cache: Any = None
        self._config: ModelConfig | None = None
        self._server_proc: subprocess.Popen[bytes] | None = None
        self._server_win_job: Any = None
        self._server_base_url: str = ""
        self._server_stderr_tail: deque[str] = deque(maxlen=60)
        self._server_stderr_thread: threading.Thread | None = None
        self._checked_llama_server_upgrade: bool = False
        self._magnitude_active: bool = False
        self._magnitude_modalities: tuple[str, ...] = ()
        self._magnitude_resolved_model: str = ""
        self._resolved_openai_model: str = ""
        self._verbose_cli: bool = False
        self._handler_name: str = ""
        self._arch: str = ""
        self.last_stats: dict[str, Any] = {}
        self.last_schema_fallback: bool = False
        self.load_count: int = 0
        self.reuse_count: int = 0
        self.batch_calls_count: int = 0
        self._active_requests: int = 0
        self._idle_timer: threading.Timer | None = None
        self._idle_unload_deadline: float | None = None
        self._thread_local_stats = threading.local()

    def _read_stderr_tail(self, limit: int = 12) -> str:
        with self._stderr_lock:
            if not self._server_stderr_tail:
                return ""
            return "\n".join(list(self._server_stderr_tail)[-limit:])

    def acquire_request(self) -> int:
        """Increment active request refcount and cancel any pending idle-unload timer."""
        with self._lock:
            self.cancel_idle_unload()
            self._active_requests += 1
            return self._active_requests

    def release_request(
        self,
        keep_alive_seconds: float | None = None,
        *,
        apply_keep_alive: bool = True,
    ) -> int:
        """Decrement active request refcount and apply keep-alive policy when idle."""
        with self._lock:
            self._active_requests = max(0, self._active_requests - 1)
            if apply_keep_alive and self._active_requests == 0 and keep_alive_seconds is not None:
                delay = float(keep_alive_seconds)
                if delay <= 0.0:
                    self.unload()
                else:
                    self.schedule_idle_unload(delay)
            return self._active_requests

    def get_active_config(self) -> ModelConfig | None:
        """Return a thread-safe reference to the currently loaded ModelConfig, if any."""
        with self._lock:
            return self._config

    def _run_chat_impl(
        self,
        cfg: ModelConfig | None,
        messages: list[dict[str, Any]],
        *,
        stream: bool,
        unload_comfy_models: bool = True,
        keep_alive_seconds: float | None = None,
        **chat_kwargs: Any,
    ) -> tuple[str, dict[str, Any]]:
        self.acquire_request()
        loaded_or_used = False
        try:
            with self._lock:
                if cfg is not None:
                    self.load(cfg, unload_comfy_models)
                elif not self.is_loaded():
                    raise EmbeddedLlamaError("No active VLM model is currently loaded.")
                loaded_or_used = True
                if not self._is_remote_openai_active():
                    fn = self.chat_stream if stream else self.chat
                    text = fn(messages, **chat_kwargs)
                    return text, dict(self.last_stats)

            fn = self.chat_stream if stream else self.chat
            text = fn(messages, **chat_kwargs)
            with self._lock:
                return text, dict(getattr(self._thread_local_stats, "last", self.last_stats))
        finally:
            self.release_request(keep_alive_seconds, apply_keep_alive=loaded_or_used)

    def run_chat(
        self,
        cfg: ModelConfig | None,
        messages: list[dict[str, Any]],
        *,
        unload_comfy_models: bool = True,
        keep_alive_seconds: float | None = None,
        **chat_kwargs: Any,
    ) -> tuple[str, dict[str, Any]]:
        """Atomically load (if needed), run `chat()`, snapshot `last_stats`, and manage keep-alive."""
        return self._run_chat_impl(
            cfg,
            messages,
            stream=False,
            unload_comfy_models=unload_comfy_models,
            keep_alive_seconds=keep_alive_seconds,
            **chat_kwargs,
        )

    def run_chat_stream(
        self,
        cfg: ModelConfig | None,
        messages: list[dict[str, Any]],
        *,
        unload_comfy_models: bool = True,
        keep_alive_seconds: float | None = None,
        **chat_kwargs: Any,
    ) -> tuple[str, dict[str, Any]]:
        """Atomically load (if needed), run `chat_stream()`, snapshot `last_stats`, and manage keep-alive."""
        return self._run_chat_impl(
            cfg,
            messages,
            stream=True,
            unload_comfy_models=unload_comfy_models,
            keep_alive_seconds=keep_alive_seconds,
            **chat_kwargs,
        )

    def _is_verbose(self) -> bool:
        return bool(self._verbose_cli or getattr(self._config, "verbose_cli", False))

    def _vlm_log(self, message: str, *, force: bool = False) -> None:
        if force or self._is_verbose():
            print(f"[Ziggart VLM] {message}", flush=True)

    def _model_display_name(self, config: ModelConfig | None = None) -> str:
        cfg = config or self._config
        if cfg is None:
            return "unknown"
        model_path = getattr(cfg, "model_path", "") or ""
        if model_path:
            return os.path.basename(model_path)
        api_model = getattr(cfg, "api_model", "") or ""
        if api_model:
            return str(api_model)
        api_base_url = getattr(cfg, "api_base_url", "") or ""
        if api_base_url:
            return str(api_base_url)
        return "unknown"

    def _active_openai_url(self) -> str:
        if self._magnitude_active and self._server_base_url:
            return self._server_base_url
        if self._server_proc is not None and self._server_base_url:
            return self._server_base_url
        if self._config is not None and _is_openai_backend(getattr(self._config, "backend", "in_process_gguf")):
            return self._config.api_base_url.rstrip("/")
        return ""

    def _is_remote_openai_active(self) -> bool:
        """True only for external OpenAI-compatible servers (vLLM, Ollama, LM Studio, remote APIs)."""
        return (
            self._server_proc is None
            and not self._magnitude_active
            and bool(self._active_openai_url())
        )

    def _discover_openai_model_id(self, base_url: str, api_key: str = "", timeout: float = 10.0) -> str:
        """Query `GET {base_url}/models` (e.g. vLLM / Ollama / LM Studio) to auto-detect a served model ID."""
        models_url = base_url.rstrip("/") + "/models"
        headers: dict[str, str] = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(models_url, headers=headers, method="GET")
        try:
            with _urlopen_validated(req, timeout=min(10.0, max(2.0, float(timeout)))) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            data = payload.get("data") if isinstance(payload, dict) else payload
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and str(item.get("id") or "").strip():
                        return str(item["id"]).strip()
                    if isinstance(item, str) and item.strip():
                        return item.strip()
        except Exception as exc:
            self._vlm_log(f"Could not auto-discover model ID from '{models_url}': {exc}")
        return ""

    def cancel_idle_unload(self) -> None:
        """Cancel any pending idle-unload timer in a thread-safe manner."""
        with self._lock:
            timer = self._idle_timer
            self._idle_timer = None
            self._idle_unload_deadline = None
            if timer is not None:
                try:
                    timer.cancel()
                except Exception:
                    pass

    def schedule_idle_unload(self, seconds: float) -> None:
        """Schedule an automatic `unload()` after `seconds`, or unload immediately if `<= 0`."""
        delay = float(seconds)
        self.cancel_idle_unload()
        if delay <= 0.0:
            with self._lock:
                if self._active_requests == 0:
                    self.unload()
            return

        with self._lock:
            def _on_idle_timeout() -> None:
                with self._lock:
                    if self._idle_timer is not timer:
                        return
                    self._idle_timer = None
                    self._idle_unload_deadline = None
                    if self._active_requests > 0:
                        return
                    self.unload()

            timer = threading.Timer(delay, _on_idle_timeout)
            timer.daemon = True
            self._idle_timer = timer
            self._idle_unload_deadline = time.time() + delay
            timer.start()

    def get_status(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of the current VLM manager state."""
        with self._lock:
            cfg = self._config
            loaded = self.is_loaded()
            idle_remaining: float | None = None
            if self._idle_unload_deadline is not None:
                idle_remaining = max(0.0, self._idle_unload_deadline - time.time())
            return {
                "loaded": loaded,
                "backend": getattr(cfg, "backend", "") if cfg is not None else "",
                "model": self._model_display_name(cfg) if cfg is not None else "",
                "resolved_model": (
                    self._magnitude_resolved_model
                    if self._magnitude_active
                    else self._resolved_openai_model
                ),
                "model_path": getattr(cfg, "model_path", "") if cfg is not None else "",
                "mmproj_path": getattr(cfg, "mmproj_path", "") if cfg is not None else "",
                "context_size": int(getattr(cfg, "context_size", 0)) if cfg is not None else 0,
                "arch": self._arch,
                "handler": self._handler_name,
                "uses_local_vram": bool(getattr(cfg, "uses_local_vram", False)) if cfg is not None else False,
                "magnitude_active": bool(self._magnitude_active),
                "server_running": (
                    (self._server_proc is not None and self._server_proc.poll() is None)
                    or (self._magnitude_active and bool(self._server_base_url))
                ),
                "active_requests": self._active_requests,
                "idle_unload_scheduled": self._idle_timer is not None,
                "idle_unload_in_seconds": round(idle_remaining, 2) if idle_remaining is not None else None,
                "load_count": self.load_count,
                "reuse_count": self.reuse_count,
                "batch_calls_count": self.batch_calls_count,
                "last_stats": dict(self.last_stats),
            }

    def is_loaded(self) -> bool:
        with self._lock:
            if self._magnitude_active:
                if not self._server_base_url:
                    return False
                mag_proc = getattr(MAGNITUDE_RUNTIME, "_proc", None)
                if mag_proc is not None and mag_proc.poll() is not None:
                    return False
                return True
            if self._server_proc is not None:
                return self._server_proc.poll() is None and bool(self._server_base_url)
            if self._config is not None and _is_openai_backend(self._config.backend):
                return bool(self._config.api_base_url)
            return self._model is not None

    def _is_compatible_loaded_config(self, config: ModelConfig) -> bool:
        """
        Checks whether `config` refers to the same loaded GGUF weights, projector, context,
        KV cache settings, and GPU offload configuration, or the same OpenAI-compatible backend.
        """
        if self._config is None:
            return False
        cur = self._config
        cur_backend = getattr(cur, "backend", "in_process_gguf")
        new_backend = getattr(config, "backend", "in_process_gguf")
        if cur_backend != new_backend:
            return False
        if _is_openai_backend(new_backend):
            return (
                cur.api_base_url.rstrip("/") == config.api_base_url.rstrip("/")
                and cur.api_key == config.api_key
                and cur.api_model == config.api_model
                and cur.context_size == config.context_size
            )
        if new_backend == "magnitude":
            if not self._magnitude_active or not self._server_base_url:
                return False
            mag_proc = getattr(MAGNITUDE_RUNTIME, "_proc", None)
            if mag_proc is not None and mag_proc.poll() is not None:
                return False
            return (
                cur.api_model == config.api_model
                and cur.context_size == config.context_size
                and _norm_path_for_compare(getattr(cur, "magnitude_path", ""))
                == _norm_path_for_compare(getattr(config, "magnitude_path", ""))
                and _norm_path_for_compare(cur.magnitude_ssd_dir)
                == _norm_path_for_compare(config.magnitude_ssd_dir)
                and _norm_path_for_compare(cur.magnitude_local_gguf_dir)
                == _norm_path_for_compare(config.magnitude_local_gguf_dir)
                and cur.magnitude_unload_mode == config.magnitude_unload_mode
            )
        if self._server_proc is not None:
            if self._server_proc.poll() is not None:
                return False
        elif self._model is None:
            return False

        return (
            _norm_path_for_compare(cur.model_path) == _norm_path_for_compare(config.model_path)
            and _norm_path_for_compare(cur.mmproj_path) == _norm_path_for_compare(config.mmproj_path)
            and cur.context_size == config.context_size
            and cur.gpu_layers == config.gpu_layers
            and int(getattr(cur, "threads", 4)) == int(getattr(config, "threads", 4))
            and cur.flash_attention == config.flash_attention
            and cur.mmproj_on_gpu == config.mmproj_on_gpu
            and getattr(cur, "enable_prefix_cache", True) == getattr(config, "enable_prefix_cache", True)
            and int(getattr(cur, "prefix_cache_mb", 256)) == int(getattr(config, "prefix_cache_mb", 256))
            and getattr(cur, "kv_cache_type", "f16") == getattr(config, "kv_cache_type", "f16")
            and int(getattr(cur, "n_batch", 512)) == int(getattr(config, "n_batch", 512))
            and _norm_path_for_compare(getattr(cur, "llama_server_path", ""))
            == _norm_path_for_compare(getattr(config, "llama_server_path", ""))
            and int(getattr(cur, "image_min_tokens", -1)) == int(getattr(config, "image_min_tokens", -1))
            and tuple(_norm_path_for_compare(p) for p in (getattr(cur, "extra_shards", ()) or ()))
            == tuple(_norm_path_for_compare(p) for p in (getattr(config, "extra_shards", ()) or ()))
            and int(getattr(cur, "n_cpu_moe", 0)) == int(getattr(config, "n_cpu_moe", 0))
            and (getattr(cur, "override_tensors", "") or "").strip()
            == (getattr(config, "override_tensors", "") or "").strip()
            and bool(getattr(cur, "speculative_mtp", False))
            == bool(getattr(config, "speculative_mtp", False))
            and _norm_path_for_compare(getattr(cur, "draft_model_path", ""))
            == _norm_path_for_compare(getattr(config, "draft_model_path", ""))
            and str(getattr(cur, "speculative_dflash", "off") or "off").strip().lower()
            == str(getattr(config, "speculative_dflash", "off") or "off").strip().lower()
        )

    def _start_llama_server(
        self,
        config: ModelConfig,
        arch: str,
        *,
        _allow_upgrade_retry: bool = True,
    ) -> None:
        exe_path = find_llama_server_binary(getattr(config, "llama_server_path", ""))
        if not exe_path and getattr(config, "auto_download_llama_server", False):
            exe_path = download_official_llama_server()
        if not exe_path:
            raise EmbeddedLlamaError(
                "No llama-server binary found. Enable auto_download_llama_server or provide "
                "llama_server_path (or place llama-server.exe inside Ziggart-Nodes/bin/llama.cpp/)."
            )

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])

        n_batch = max(1, int(getattr(config, "n_batch", 512)))
        eff_ubatch: int | None = None
        if arch == "gemma4":
            eff_ubatch = min(max(n_batch, 2048), int(config.context_size))
            n_batch = max(n_batch, eff_ubatch)
        ngl = 999 if int(config.gpu_layers) < 0 else int(config.gpu_layers)
        cmd: list[str] = [
            exe_path,
            "--model",
            config.model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            str(int(config.context_size)),
            "--parallel",
            "1",
            "--n-gpu-layers",
            str(ngl),
            "--threads",
            str(max(1, int(config.threads))),
            "--threads-batch",
            str(max(1, int(config.threads))),
            "--batch-size",
            str(n_batch),
            "--flash-attn",
            "on" if config.flash_attention else "off",
            "--jinja",
        ]
        if (config.mmproj_path or "").strip():
            cmd.extend(["--mmproj", config.mmproj_path])
            if not config.mmproj_on_gpu:
                cmd.append("--no-mmproj-offload")
        if eff_ubatch is not None:
            cmd.extend(["--ubatch-size", str(eff_ubatch)])

        kv_type = str(getattr(config, "kv_cache_type", "f16") or "f16").lower()
        if kv_type in ("q8_0", "q4_0"):
            cmd.extend(["--cache-type-k", kv_type, "--cache-type-v", kv_type])

        img_min = int(getattr(config, "image_min_tokens", -1))
        if img_min > 0:
            cmd.extend(["--image-min-tokens", str(img_min)])

        extra_shards = tuple(
            str(p).strip() for p in (getattr(config, "extra_shards", ()) or ()) if str(p).strip()
        )
        if extra_shards:
            cmd.extend(["--shard", ",".join(extra_shards)])

        n_cpu_moe = int(getattr(config, "n_cpu_moe", 0))
        if n_cpu_moe > 0:
            cmd.extend(["--n-cpu-moe", str(n_cpu_moe)])

        override_tensors_raw = str(getattr(config, "override_tensors", "") or "").strip()
        if override_tensors_raw:
            try:
                ot_entries = validate_override_tensors(override_tensors_raw)
            except ValueError as exc:
                raise EmbeddedLlamaError(str(exc)) from exc
            if ot_entries:
                cmd.extend(["-ot", ",".join(ot_entries)])

        draft_model_path = str(getattr(config, "draft_model_path", "") or "").strip()
        spec_dflash = str(getattr(config, "speculative_dflash", "off") or "off").strip().lower()
        if spec_dflash not in ("", "off", "none", "draft-dflash", "draft-dflash2"):
            raise EmbeddedLlamaError(
                f"Invalid speculative_dflash mode: {spec_dflash!r}. Expected 'off', 'draft-dflash', or 'draft-dflash2'."
            )
        if bool(getattr(config, "speculative_mtp", False)) and (
            spec_dflash not in ("", "off", "none") or bool(draft_model_path)
        ):
            raise EmbeddedLlamaError(
                "speculative_mtp cannot be combined with draft_model_path or speculative_dflash. "
                "Enable only one speculative decoding mode."
            )
        if spec_dflash not in ("", "off", "none") and not draft_model_path:
            raise EmbeddedLlamaError(
                f"speculative_dflash='{spec_dflash}' requires draft_model_path to be set."
            )
        if draft_model_path:
            cmd.extend(["--model-draft", draft_model_path])
        if spec_dflash in ("draft-dflash", "draft-dflash2"):
            cmd.extend(["--spec-type", spec_dflash])
        elif bool(getattr(config, "speculative_mtp", False)):
            cmd.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"])

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "cwd": os.path.dirname(exe_path),
        }
        win_job: _WindowsJobObject | None = None
        if os.name == "nt":
            win_job = _WindowsJobObject()
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            if win_job.handle:
                flags |= _CREATE_SUSPENDED
            popen_kwargs["creationflags"] = flags

        with self._stderr_lock:
            self._server_stderr_tail.clear()
        mmproj_name = os.path.basename(config.mmproj_path) if (config.mmproj_path or "").strip() else "none"
        self._vlm_log(
            f"Launching managed llama-server on 127.0.0.1:{port} for '{os.path.basename(config.model_path)}' "
            f"(ctx={int(config.context_size)}, kv={kv_type}, batch={n_batch}, ngl={ngl}, "
            f"threads={max(1, int(config.threads))}, fa={'on' if config.flash_attention else 'off'}, "
            f"mmproj={mmproj_name})..."
        )
        t_server_start = time.perf_counter()
        try:
            proc = subprocess.Popen(cmd, **popen_kwargs)
        except Exception:
            if win_job is not None:
                win_job.close(terminate=False)
            raise
        if win_job is not None and win_job.handle:
            win_job.assign_and_resume(proc)
        self._server_proc = proc
        self._server_win_job = win_job

        def _drain_stderr() -> None:
            pipe = proc.stderr
            if pipe is None:
                return
            try:
                for raw in iter(pipe.readline, b""):
                    line = raw.decode("utf-8", errors="replace").rstrip()
                    if line:
                        with self._stderr_lock:
                            self._server_stderr_tail.append(line)
            except Exception:
                pass

        t = threading.Thread(target=_drain_stderr, daemon=True)
        t.start()
        self._server_stderr_thread = t

        health_url = f"http://127.0.0.1:{port}/health"
        deadline = time.monotonic() + max(60.0, float(getattr(config, "request_timeout", 120.0)))
        last_err = ""
        while time.monotonic() < deadline:
            exit_code = proc.poll()
            if exit_code is not None:
                time.sleep(0.05)
                tail = self._read_stderr_tail(12)
                tail_low = tail.lower()
                self._stop_server_process()
                if (
                    _allow_upgrade_retry
                    and _stderr_indicates_outdated_llama_server(tail)
                    and bool(getattr(config, "auto_download_llama_server", False))
                    and not str(getattr(config, "llama_server_path", "") or "").strip()
                    and _is_portable_llama_server_binary(exe_path)
                    and not self._checked_llama_server_upgrade
                ):
                    self._checked_llama_server_upgrade = True
                    before_tag = _read_llama_server_release_tag(DEFAULT_LLAMA_SERVER_DIR)
                    self._vlm_log(
                        "Portable llama-server appears outdated for this model/projector "
                        f"(arch='{arch or 'unknown'}'). Checking for a newer official ggml-org/llama.cpp release...",
                        force=True,
                    )
                    try:
                        download_official_llama_server(
                            dest_dir=DEFAULT_LLAMA_SERVER_DIR,
                            release_tag="latest",
                            force_update=True,
                            skip_if_same_tag=True,
                        )
                    except Exception as upg_exc:
                        self._vlm_log(
                            f"Automatic llama-server upgrade failed ({upg_exc}); keeping existing binary.",
                            force=True,
                        )
                    else:
                        after_tag = _read_llama_server_release_tag(DEFAULT_LLAMA_SERVER_DIR)
                        if not before_tag or not after_tag or after_tag != before_tag:
                            self._vlm_log(
                                f"Upgraded portable llama-server ({before_tag or 'unknown'} -> {after_tag or 'latest'}). "
                                "Retrying server startup...",
                                force=True,
                            )
                            return self._start_llama_server(config, arch, _allow_upgrade_retry=False)
                        self._vlm_log(
                            f"Portable llama-server is already at the latest official release ({after_tag}).",
                            force=True,
                        )
                legacy_hint = ""
                if arch == "inkling2" and ("check_tensor_dims" in tail or "not found" in tail):
                    legacy_hint = (
                        "\nHint: This file uses the early pre-mainline 'inkling2' schema (logical block_count=48 "
                        "and legacy tensor names) instead of mainline 'inkling2_loop' (physical block_count=24). "
                        "Download an updated GGUF from unsloth/Inkling-2-Mini-GGUF (arch='inkling2_loop') and matching mmproj."
                    )
                elif "unknown projector type" in tail_low or "unknown clip projector" in tail_low:
                    legacy_hint = (
                        "\nHint: The selected vision projector (mmproj) uses a newer llama.cpp mtmd projector type "
                        "(e.g. 'muse-glimmer-1.5', added in llama.cpp PR #35153). "
                        "Update Ziggart-Nodes/bin/llama.cpp/ with auto_download_llama_server=True, point "
                        "llama_server_path to a newer llama-server build, or select '[None (Text-Only LLM)]' "
                        "in mmproj to run text-only."
                    )
                elif "unknown model architecture" in tail_low and arch in ("nemochonk", "mistral5"):
                    legacy_hint = (
                        "\nHint: NemoChonk-Nano ('nemochonk' architecture) requires llama.cpp build b13465+ (PR #35028). "
                        "Delete/replace Ziggart-Nodes/bin/llama.cpp/ and re-run with auto_download_llama_server=True "
                        "or point llama_server_path to a newer llama-server binary."
                    )
                elif "unknown model architecture" in tail_low and arch in ("muse-glimmer", "muse_glimmer"):
                    legacy_hint = (
                        "\nHint: Muse-Glimmer ('muse-glimmer' architecture) requires a recent llama.cpp release "
                        "with muse-glimmer / draft-dflash2 support. Update Ziggart-Nodes/bin/llama.cpp/ or set llama_server_path."
                    )
                raise EmbeddedLlamaError(
                    f"Managed llama-server exited during startup (code {exit_code}) "
                    f"for model '{os.path.basename(config.model_path)}' (arch='{arch or 'unknown'}').\n{tail}{legacy_hint}"
                )
            try:
                health_req = urllib.request.Request(health_url, method="GET")
                with _urlopen_validated(
                    health_req,
                    timeout=1.5,
                    allowed_origin=f"http://127.0.0.1:{port}",
                    require_allowlist=False,
                ) as resp:
                    if resp.status == 200:
                        self._server_base_url = f"http://127.0.0.1:{port}/v1"
                        self._config = config
                        self._arch = arch
                        self._handler_name = "llama-server"
                        self.load_count += 1
                        self._vlm_log(
                            f"llama-server ready in {time.perf_counter() - t_server_start:.2f}s on 127.0.0.1:{port}."
                        )
                        return
            except urllib.error.HTTPError as http_exc:
                # 503 = llama-server still loading weights
                last_err = f"HTTP {http_exc.code}"
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.25)

        tail = self._read_stderr_tail(12)
        self._stop_server_process()
        raise EmbeddedLlamaError(
            f"Timed out waiting for managed llama-server readiness ({last_err}).\n{tail}"
        )

    def _stop_server_process(self) -> None:
        proc = self._server_proc
        win_job = self._server_win_job
        stderr_thread = self._server_stderr_thread
        self._server_proc = None
        self._server_win_job = None
        self._server_base_url = ""
        self._server_stderr_thread = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
            except Exception:
                pass
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except Exception:
                    pass
        if win_job is not None:
            try:
                win_job.close(terminate=True)
            except Exception:
                pass
        if stderr_thread is not None and stderr_thread.is_alive():
            try:
                stderr_thread.join(timeout=1.0)
            except Exception:
                pass

    def load(self, config: ModelConfig, unload_comfy_models: bool, *, force_reload: bool = False) -> None:
        with self._lock:
            self.cancel_idle_unload()
            self._verbose_cli = bool(getattr(config, "verbose_cli", False))
            if not force_reload and self._is_compatible_loaded_config(config):
                self._config = config
                self.reuse_count += 1
                self._vlm_log(
                    f"Reusing loaded model '{self._model_display_name(config)}' "
                    f"(reuse #{self.reuse_count}, backend={getattr(config, 'backend', 'in_process_gguf')}, "
                    f"ctx={config.context_size})."
                )
                return
            self.unload(force=True)
            self._verbose_cli = bool(getattr(config, "verbose_cli", False))
            t_load_start = time.perf_counter()

            backend = getattr(config, "backend", "in_process_gguf") or "in_process_gguf"
            if _is_openai_backend(backend):
                base_url = _validate_openai_base_url(config.api_base_url or "", error_cls=EmbeddedLlamaError)
                req_model = (config.api_model or "").strip()
                resolved_model = req_model
                if not req_model or req_model.lower() == "auto":
                    discovered = self._discover_openai_model_id(
                        base_url,
                        api_key=(config.api_key or "").strip(),
                        timeout=float(getattr(config, "request_timeout", 30.0)),
                    )
                    resolved_model = discovered or "local-model"
                self._resolved_openai_model = resolved_model
                self._config = config
                self._arch = "openai_compatible"
                self._handler_name = "http"
                self.load_count += 1
                self._vlm_log(
                    f"Configured OpenAI-compatible backend '{base_url}' "
                    f"(model='{resolved_model}', ctx={config.context_size}, "
                    f"timeout={float(getattr(config, 'request_timeout', 120.0)):.0f}s)."
                )
                return

            if getattr(config, "uses_local_vram", True):
                if should_keep_aux_warm():
                    release_ziggart_vram(exclude="vlm", skip_prefixes=("aux_",))
                else:
                    release_ziggart_vram(exclude="vlm")
                    release_aux_vram()

            if should_unload_comfy_for_vlm(explicit_flag=bool(unload_comfy_models)):
                self._vlm_log("Evicting ComfyUI models from VRAM before VLM load...")
                release_comfy_vram()

            if backend == "magnitude":
                self._start_magnitude_server(config)
                return

            # Safety net: if a previous Magnitude run stayed warm in VRAM (e.g. keep_warm mode),
            # evict its GPU weights before loading llama-server or in-process GGUF.
            if getattr(MAGNITUDE_RUNTIME, "active_model_id", ""):
                self._vlm_log(
                    f"Evicting warm Magnitude model '{MAGNITUDE_RUNTIME.active_model_id}' before switching to '{backend}'..."
                )
                try:
                    MAGNITUDE_RUNTIME.unload(unload_mode="stop_model")
                except Exception:
                    pass
                empty_accelerator_cache()

            meta = read_gguf_metadata(config.model_path)
            arch = str(meta.get("general.architecture") or "").lower()
            has_chat_template = bool(meta.get("has_chat_template", False))

            if backend == "llama_server":
                self._start_llama_server(config, arch)
                return

            extra_shards = tuple(
                str(p).strip() for p in (getattr(config, "extra_shards", ()) or ()) if str(p).strip()
            )
            if extra_shards:
                if backend == "in_process_gguf":
                    raise EmbeddedLlamaError(
                        "extra_shards (--shard / --ple) is only supported by the 'llama_server' "
                        "or 'auto' backend, not 'in_process_gguf'."
                    )
                self._vlm_log(
                    f"extra_shards configured ({len(extra_shards)} file(s)); routing to managed llama-server..."
                )
                self._start_llama_server(config, arch)
                return

            has_server_only_opts = (
                int(getattr(config, "n_cpu_moe", 0) or 0) > 0
                or bool((getattr(config, "override_tensors", "") or "").strip())
                or bool(getattr(config, "speculative_mtp", False))
                or bool((getattr(config, "draft_model_path", "") or "").strip())
                or str(getattr(config, "speculative_dflash", "off") or "off").strip().lower() not in ("", "off", "none")
            )
            if has_server_only_opts:
                if backend == "in_process_gguf":
                    self._vlm_log(
                        "Warning: n_cpu_moe, override_tensors, speculative_mtp, draft_model_path, and "
                        "speculative_dflash are only supported by 'llama_server'/'auto' and will be ignored by 'in_process_gguf'.",
                        force=True,
                    )
                elif backend == "auto" and (
                    find_llama_server_binary(getattr(config, "llama_server_path", ""))
                    or getattr(config, "auto_download_llama_server", False)
                ):
                    self._vlm_log(
                        "llama-server options (n_cpu_moe / override_tensors / speculative_mtp / draft_model / speculative_dflash) "
                        "enabled with backend='auto'; routing directly to managed llama-server..."
                    )
                    self._start_llama_server(config, arch)
                    return
                elif backend == "auto":
                    self._vlm_log(
                        "Warning: llama-server options (n_cpu_moe, override_tensors, speculative_mtp, draft_model_path, "
                        "speculative_dflash) require llama-server, which was not found (auto_download_llama_server=False); "
                        "they will be ignored by 'in_process_gguf'.",
                        force=True,
                    )

            attempted_server = False
            last_server_error: Exception | None = None
            has_mmproj = bool((config.mmproj_path or "").strip())
            if (
                backend == "auto"
                and arch in _SERVER_PREFERRED_ARCHS
                and (
                    find_llama_server_binary(getattr(config, "llama_server_path", ""))
                    or getattr(config, "auto_download_llama_server", False)
                )
            ):
                self._vlm_log(
                    f"Architecture '{arch}' with backend='auto'; routing directly to managed llama-server..."
                )
                attempted_server = True
                try:
                    self._start_llama_server(config, arch)
                    return
                except Exception as srv_exc:
                    last_server_error = srv_exc
                    self._stop_server_process()
                    self._vlm_log(
                        f"Managed llama-server start failed for arch='{arch}' ({srv_exc}); "
                        "falling back to in_process_gguf..."
                    )

            if (
                backend == "auto"
                and not attempted_server
                and not has_mmproj
                and arch in ("qwen35", "qwen3_5", "qwen35moe", "qwen3", "qwen3moe", "gemma4")
                and (
                    find_llama_server_binary(getattr(config, "llama_server_path", ""))
                    or getattr(config, "auto_download_llama_server", False)
                )
            ):
                self._vlm_log(
                    f"Text-only thinking model (arch='{arch}') with backend='auto'; "
                    "preferring managed llama-server so chat_template_kwargs/enable_thinking is honored..."
                )
                attempted_server = True
                try:
                    self._start_llama_server(config, arch)
                    return
                except Exception as srv_exc:
                    last_server_error = srv_exc
                    self._stop_server_process()
                    self._vlm_log(
                        f"Managed llama-server start failed for text-only arch='{arch}' ({srv_exc}); "
                        "falling back to in_process_gguf..."
                    )

            llama_cpp_ver = "unknown"
            try:
                import llama_cpp
                from llama_cpp import Llama

                llama_cpp_ver = str(getattr(llama_cpp, "__version__", "unknown"))
            except (ImportError, OSError) as exc:
                if backend == "auto" and (
                    find_llama_server_binary(getattr(config, "llama_server_path", ""))
                    or getattr(config, "auto_download_llama_server", False)
                ):
                    self._vlm_log(
                        f"llama-cpp-python unavailable ({exc}); falling back to managed llama-server..."
                    )
                    self._start_llama_server(config, arch)
                    return
                raise EmbeddedLlamaError(
                    "llama-cpp-python is required inside ComfyUI. "
                    "Install llama-cpp-python >= 0.3.35 using a wheel that matches your "
                    "CUDA/ROCm/Vulkan setup, then restart ComfyUI."
                ) from exc

            handler: Any = None
            handler_name = "text-only"
            n_batch = max(1, int(getattr(config, "n_batch", 512)))
            eff_ubatch: int | None = None
            if arch == "gemma4":
                eff_ubatch = min(max(n_batch, 2048), int(config.context_size))
                n_batch = max(n_batch, eff_ubatch)
            kv_type = str(getattr(config, "kv_cache_type", "f16") or "f16").lower()
            mmproj_name = os.path.basename(config.mmproj_path) if has_mmproj else "none"
            self._vlm_log(
                f"Loading '{os.path.basename(config.model_path)}' "
                f"(arch='{arch or 'unknown'}', backend='{backend}', ctx={config.context_size}, "
                f"kv={kv_type}, batch={n_batch}, ngl={config.gpu_layers}, threads={config.threads}, "
                f"fa={'on' if config.flash_attention else 'off'}, mmproj='{mmproj_name}' "
                f"[{'GPU' if config.mmproj_on_gpu else 'CPU'}])..."
            )
            try:
                if has_mmproj:
                    handler, handler_name = _create_mtmd_chat_handler(
                        mmproj_path=config.mmproj_path,
                        arch=arch,
                        has_chat_template=has_chat_template,
                        use_gpu=config.mmproj_on_gpu,
                        image_min_tokens=int(getattr(config, "image_min_tokens", -1)),
                        verbose=False,
                    )

                llama_kwargs: dict[str, Any] = {
                    "model_path": config.model_path,
                    "n_ctx": config.context_size,
                    "n_gpu_layers": config.gpu_layers,
                    "n_threads": config.threads,
                    "n_threads_batch": config.threads,
                    "n_batch": n_batch,
                    "flash_attn": config.flash_attention,
                    "verbose": False,
                }
                if eff_ubatch is not None:
                    llama_kwargs["n_ubatch"] = eff_ubatch
                if handler is not None:
                    llama_kwargs["chat_handler"] = handler

                if kv_type in ("q8_0", "q4_0"):
                    ggml_const = getattr(
                        llama_cpp,
                        "GGML_TYPE_Q8_0" if kv_type == "q8_0" else "GGML_TYPE_Q4_0",
                        None,
                    )
                    if ggml_const is not None:
                        llama_kwargs["type_k"] = ggml_const
                        llama_kwargs["type_v"] = ggml_const

                model = None
                for _ in range(8):
                    try:
                        model = Llama(**llama_kwargs)
                        break
                    except TypeError as type_exc:
                        exc_str = str(type_exc)
                        removed = False
                        for opt_key in (
                            "type_k",
                            "type_v",
                            "n_ubatch",
                            "n_batch",
                            "n_threads_batch",
                            "flash_attn",
                        ):
                            if opt_key in exc_str and opt_key in llama_kwargs:
                                llama_kwargs.pop(opt_key, None)
                                removed = True
                        if not removed:
                            for opt_key in ("type_k", "type_v", "n_ubatch", "n_batch"):
                                if opt_key in llama_kwargs:
                                    llama_kwargs.pop(opt_key, None)
                                    removed = True
                                    break
                        if not removed:
                            raise
                if model is None:
                    model = Llama(**llama_kwargs)

                ram_cache = None
                if getattr(config, "enable_prefix_cache", True):
                    cache_cls = getattr(llama_cpp, "LlamaRAMCache", None)
                    if cache_cls is not None and hasattr(model, "set_cache"):
                        try:
                            cap_bytes = max(16, int(getattr(config, "prefix_cache_mb", 256))) * 1024 * 1024
                            ram_cache = cache_cls(capacity_bytes=cap_bytes)
                            model.set_cache(ram_cache)
                        except Exception:
                            ram_cache = None
            except Exception as exc:
                _close_handler_safely(handler)
                empty_accelerator_cache()

                if backend == "auto" and not attempted_server and (
                    find_llama_server_binary(getattr(config, "llama_server_path", ""))
                    or getattr(config, "auto_download_llama_server", False)
                ):
                    self._vlm_log(
                        f"In-process load failed ({exc}); falling back to managed llama-server..."
                    )
                    try:
                        self._start_llama_server(config, arch)
                        return
                    except Exception as srv_exc:
                        raise EmbeddedLlamaError(
                            f"Could not load GGUF (arch='{arch or 'unknown'}', llama-cpp-python {llama_cpp_ver}): "
                            f"{exc}\nFallback managed llama-server also failed: {srv_exc}"
                        ) from srv_exc
                if backend == "auto" and attempted_server and last_server_error is not None:
                    raise EmbeddedLlamaError(
                        f"Managed llama-server failed for arch='{arch or 'unknown'}': {last_server_error}\n"
                        f"In-process fallback (llama-cpp-python {llama_cpp_ver}) also failed: {exc}"
                    ) from last_server_error

                arch_hint = (
                    f" Detected GGUF architecture '{arch}' may not be supported by llama-cpp-python {llama_cpp_ver} — "
                    "switch backend to 'auto' / 'llama_server' or update llama-cpp-python."
                    if arch
                    else ""
                )
                raise EmbeddedLlamaError(f"Could not load the GGUF model/mmproj: {exc}{arch_hint}") from exc

            self._model = model
            self._handler = handler
            self._handler_name = handler_name
            self._arch = arch
            self._cache = ram_cache
            self._config = config
            self.load_count += 1
            prefix_str = (
                f"on ({max(16, int(getattr(config, 'prefix_cache_mb', 256)))}MB)"
                if ram_cache is not None
                else "off"
            )
            self._vlm_log(
                f"Model ready in {time.perf_counter() - t_load_start:.2f}s "
                f"(handler={handler_name}, prefix_cache={prefix_str})."
            )

    def _invoke_local_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        enable_thinking: bool,
        response_format: dict[str, Any] | None,
        stream: bool,
        min_p: float | None = None,
        repeat_penalty: float | None = None,
        presence_penalty: float | None = None,
        reasoning_effort: str = "auto",
    ) -> Any:
        if self._model is None:
            raise EmbeddedLlamaError("The embedded model is not loaded.")

        model_hint = ""
        if self._config is not None and getattr(self._config, "model_path", ""):
            model_hint = os.path.basename(self._config.model_path)
        reasoning_family = _detect_reasoning_family(self._arch, model_hint)
        think_kwargs, _ = _resolve_model_reasoning_payload(
            enable_thinking, reasoning_effort, reasoning_family
        )

        if self._handler is not None:
            if hasattr(self._handler, "enable_thinking") and (
                "enable_thinking" in think_kwargs or reasoning_family != "nemochonk"
            ):
                try:
                    self._handler.enable_thinking = bool(think_kwargs.get("enable_thinking", enable_thinking))
                except Exception:
                    pass
            extra_args = getattr(self._handler, "extra_template_arguments", None)
            if isinstance(extra_args, dict):
                extra_args.update(think_kwargs)

            call_kwargs: dict[str, Any] = {
                "llama": self._model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "seed": None if seed < 0 else seed,
                "stream": stream,
            }
            if int(top_k) >= 0:
                call_kwargs["top_k"] = int(top_k)
            if "enable_thinking" in think_kwargs or reasoning_family != "nemochonk":
                call_kwargs["enable_thinking"] = bool(think_kwargs.get("enable_thinking", enable_thinking))
            if response_format is not None:
                call_kwargs["response_format"] = response_format
            target = self._handler
        else:
            if _messages_have_images(messages):
                raise EmbeddedLlamaError(
                    "Image input requires an mmproj GGUF (or an OpenAI-compatible vision server). "
                    "Select a matching mmproj or use text-only prompts."
                )
            fallback_handler = getattr(self._model, "chat_handler", None)
            if fallback_handler is not None:
                if hasattr(fallback_handler, "enable_thinking") and (
                    "enable_thinking" in think_kwargs or reasoning_family != "nemochonk"
                ):
                    try:
                        fallback_handler.enable_thinking = bool(think_kwargs.get("enable_thinking", enable_thinking))
                    except Exception:
                        pass
                extra_args = getattr(fallback_handler, "extra_template_arguments", None)
                if isinstance(extra_args, dict):
                    extra_args.update(think_kwargs)
            call_kwargs = {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "seed": None if seed < 0 else seed,
                "stream": stream,
            }
            if int(top_k) >= 0:
                call_kwargs["top_k"] = int(top_k)
            if response_format is not None:
                call_kwargs["response_format"] = response_format
            target = self._model.create_chat_completion

        if min_p is not None and float(min_p) >= 0.0:
            call_kwargs["min_p"] = float(min_p)
        if repeat_penalty is not None and float(repeat_penalty) >= 0.0:
            call_kwargs["repeat_penalty"] = float(repeat_penalty)
        if presence_penalty is not None and float(presence_penalty) >= 0.0:
            call_kwargs["presence_penalty"] = float(presence_penalty)

        for _ in range(8):
            try:
                return target(**call_kwargs)
            except TypeError as type_exc:
                err_msg = str(type_exc)
                removed = False
                popped_rf = False
                for opt_key in (
                    "enable_thinking",
                    "response_format",
                    "top_k",
                    "seed",
                    "min_p",
                    "repeat_penalty",
                    "presence_penalty",
                ):
                    if opt_key in err_msg and opt_key in call_kwargs:
                        call_kwargs.pop(opt_key, None)
                        if opt_key == "response_format":
                            popped_rf = True
                        removed = True
                if not removed and "response_format" in call_kwargs:
                    call_kwargs.pop("response_format", None)
                    popped_rf = True
                    removed = True
                if popped_rf:
                    self.last_schema_fallback = True
                    logging.warning(
                        "[Ziggart VLM] Local completion handler rejected response_format; falling back to unconstrained output."
                    )
                    self._vlm_log(
                        "Warning: local completion handler rejected response_format; falling back to unconstrained output.",
                        force=True,
                    )
                if not removed:
                    raise
        return target(**call_kwargs)

    def _start_magnitude_server(self, config: ModelConfig) -> None:
        t_start = time.perf_counter()
        requested_model = (config.api_model or "").strip()
        if not requested_model:
            raise EmbeddedLlamaError("Magnitude backend requires a model ID (api_model).")
        try:
            api_base = MAGNITUDE_RUNTIME.ensure_server_running(
                binary_path=getattr(config, "magnitude_path", "") or "",
                auto_download=bool(getattr(config, "magnitude_auto_download", True)),
                ssd_models_dir=getattr(config, "magnitude_ssd_dir", "") or "",
                local_gguf_dir=getattr(config, "magnitude_local_gguf_dir", "") or "",
                startup_timeout=max(60.0, min(300.0, float(getattr(config, "request_timeout", 600.0)))),
                progress_cb=lambda msg: self._vlm_log(msg, force=True),
            )
            allow_runtime_upgrade = (
                bool(getattr(config, "magnitude_auto_download", True))
                and not bool((getattr(config, "magnitude_path", "") or "").strip())
            )
            progress_fn = lambda msg: self._vlm_log(msg, force=True)
            assess_timeout = min(
                max(60.0, float(getattr(config, "request_timeout", 600.0)) * 0.25),
                180.0,
            )
            try:
                model_info = MAGNITUDE_RUNTIME.ensure_model_available(
                    requested_model,
                    auto_pull=bool(getattr(config, "magnitude_auto_pull", True)),
                    assess_timeout=assess_timeout,
                    allow_runtime_upgrade=allow_runtime_upgrade,
                    progress_cb=progress_fn,
                )
            except TypeError as type_exc:
                err_txt = str(type_exc)
                if "allow_runtime_upgrade" not in err_txt and "assess_timeout" not in err_txt:
                    raise
                model_info = MAGNITUDE_RUNTIME.ensure_model_available(
                    requested_model,
                    auto_pull=bool(getattr(config, "magnitude_auto_pull", True)),
                    progress_cb=progress_fn,
                )
        except MagnitudeBackendError as exc:
            raise EmbeddedLlamaError(str(exc)) from exc

        resolved_id = str(model_info.get("id") or requested_model)
        modalities = tuple(str(m).lower() for m in (model_info.get("input_modalities") or ()))
        self._server_base_url = api_base
        self._magnitude_active = True
        self._magnitude_resolved_model = resolved_id
        self._magnitude_modalities = modalities
        self._config = config
        self._arch = "magnitude"
        self._handler_name = "magnitude"
        self.load_count += 1
        self._vlm_log(
            f"Magnitude ready in {time.perf_counter() - t_start:.2f}s "
            f"(model='{resolved_id}', modalities={list(modalities) or ['auto']}, "
            f"ctx={config.context_size}, unload_mode={getattr(config, 'magnitude_unload_mode', 'stop_model')})."
        )

    def _guard_magnitude_modality(self, messages: list[dict[str, Any]]) -> None:
        if not self._magnitude_active:
            return
        if _count_message_images(messages) <= 0:
            return
        model_id = self._magnitude_resolved_model or (self._config.api_model if self._config else "")
        if not magnitude_model_supports_vision(model_id, self._magnitude_modalities):
            raise EmbeddedLlamaError(
                f"Magnitude model '{model_id}' is text-only and does not support image inputs. "
                "Disconnect the image input for pure text chat, or select a multimodal MoE preset "
                "(e.g. Qwen4 35B-A3B, Gemma 4 26B-A4B, Nemotron 3.5 Super VL, or GLM-5.3 Flash)."
            )

    def _guard_local_server_modality(self, messages: list[dict[str, Any]]) -> None:
        if self._server_proc is None or self._config is None:
            return
        if _count_message_images(messages) <= 0:
            return
        if not (self._config.mmproj_path or "").strip():
            raise EmbeddedLlamaError(
                "Image input requires an mmproj GGUF (or an OpenAI-compatible / Magnitude vision model). "
                "Select a matching mmproj or use text-only prompts."
            )

    def _read_managed_error_tail(self, limit: int = 10) -> str:
        if self._magnitude_active:
            tail = MAGNITUDE_RUNTIME._read_output_tail(limit)
            return ("\nMagnitude server output:\n" + tail) if tail else ""
        if self._server_proc is not None:
            tail = self._read_stderr_tail(limit)
            return ("\nllama-server stderr:\n" + tail) if tail else ""
        return ""

    def _chat_openai_compatible(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        enable_thinking: bool = False,
        response_format: dict[str, Any] | None = None,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
        min_p: float | None = None,
        repeat_penalty: float | None = None,
        presence_penalty: float | None = None,
        reasoning_effort: str = "auto",
        preserve_reasoning: bool = False,
    ) -> str:
        with self._lock:
            cfg = self._config
            if cfg is None:
                raise EmbeddedLlamaError("OpenAI-compatible backend configuration is missing.")
            base_url = self._active_openai_url()
            if not base_url:
                raise EmbeddedLlamaError("OpenAI-compatible base URL is missing.")
            endpoint = base_url.rstrip("/") + "/chat/completions"

            is_magnitude = bool(self._magnitude_active)
            is_llama_server = self._server_proc is not None
            is_managed_server = is_llama_server or is_magnitude
            managed_origin = self._server_base_url if is_managed_server else ""
            headers: dict[str, str] = {"Content-Type": "application/json"}
            if cfg.api_key and not is_managed_server:
                headers["Authorization"] = f"Bearer {cfg.api_key}"

            if is_magnitude:
                model_id = self._magnitude_resolved_model or cfg.api_model or "local-model"
            elif is_llama_server and cfg.model_path:
                model_id = os.path.basename(cfg.model_path)
            else:
                model_id = self._resolved_openai_model or cfg.api_model or "local-model"
            timeout_s = float(getattr(cfg, "request_timeout", 300.0))
            stderr_suffix = self._read_managed_error_tail(10) if is_managed_server else ""
            self.last_schema_fallback = False

        base_payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stream": bool(stream),
        }
        if int(seed) >= 0:
            base_payload["seed"] = int(seed)
        if presence_penalty is not None and float(presence_penalty) >= 0.0:
            base_payload["presence_penalty"] = float(presence_penalty)

        extra_hint = f"{getattr(cfg, 'api_model', '') or ''} {getattr(cfg, 'model_path', '') or ''}"
        reasoning_family = _detect_reasoning_family(self._arch, model_id, extra_hint)
        think_kwargs, top_level_effort = _resolve_model_reasoning_payload(
            enable_thinking, reasoning_effort, reasoning_family
        )
        payload_variants: list[dict[str, Any]] = []

        def _append_unique(candidate: dict[str, Any]) -> None:
            if candidate not in payload_variants:
                payload_variants.append(candidate)

        if is_managed_server:
            extended_no_effort = dict(base_payload)
            if int(top_k) >= 0:
                extended_no_effort["top_k"] = int(top_k)
            if min_p is not None and float(min_p) >= 0.0:
                extended_no_effort["min_p"] = float(min_p)
            if repeat_penalty is not None and float(repeat_penalty) >= 0.0:
                extended_no_effort["repeat_penalty"] = float(repeat_penalty)

            extended_payload = dict(extended_no_effort)
            if top_level_effort:
                extended_payload["reasoning_effort"] = top_level_effort

            with_think = dict(extended_payload)
            with_think["chat_template_kwargs"] = dict(think_kwargs)

            with_think_no_top_effort = dict(extended_no_effort)
            with_think_no_top_effort["chat_template_kwargs"] = dict(think_kwargs)

            base_with_think_no_top_effort = dict(base_payload)
            base_with_think_no_top_effort["chat_template_kwargs"] = dict(think_kwargs)

            base_with_think = dict(base_with_think_no_top_effort)
            if top_level_effort:
                base_with_think["reasoning_effort"] = top_level_effort

            _append_unique(with_think)
            if reasoning_family in ("nemochonk", "muse_glimmer"):
                # Preserve sampling guards (min_p=0.005 on NemoChonk, top_k=64 on Muse-Glimmer)
                # across both chat_template_kwargs and top-level reasoning_effort fallbacks.
                _append_unique(dict(extended_payload))
                _append_unique(with_think_no_top_effort)
                _append_unique(dict(extended_no_effort))
                _append_unique(base_with_think)
                _append_unique(base_with_think_no_top_effort)
            else:
                _append_unique(base_with_think)
                _append_unique(dict(extended_no_effort))
            _append_unique(dict(base_payload))
        else:
            # External OpenAI-compatible servers (vLLM, Ollama, LM Studio, external llama-server, cloud APIs):
            # 1. Full vLLM-friendly payload (chat_template_kwargs + top_k/min_p/repetition_penalty + stream usage)
            # 2. (NemoChonk / Muse-Glimmer) Fallbacks dropping chat_template_kwargs / top-level reasoning_effort
            #    while preserving sampling guards (min_p=0.005 / top_k=64 / repetition_penalty)
            # 3. Mid fallback without extended sampling/stream_options (still honors chat_template_kwargs)
            # 4. Strict OpenAI base_payload fallback for APIs rejecting extra fields (400/422)
            vllm_no_effort = dict(base_payload)
            if int(top_k) > 0:
                vllm_no_effort["top_k"] = int(top_k)
            if min_p is not None and float(min_p) >= 0.0:
                vllm_no_effort["min_p"] = float(min_p)
            if repeat_penalty is not None and float(repeat_penalty) >= 0.0:
                vllm_no_effort["repetition_penalty"] = float(repeat_penalty)
            if stream:
                vllm_no_effort["stream_options"] = {"include_usage": True}

            vllm_payload = dict(vllm_no_effort)
            if top_level_effort:
                vllm_payload["reasoning_effort"] = top_level_effort

            vllm_with_think = dict(vllm_payload)
            vllm_with_think["chat_template_kwargs"] = dict(think_kwargs)
            _append_unique(vllm_with_think)

            if reasoning_family in ("nemochonk", "muse_glimmer"):
                vllm_with_think_no_top_effort = dict(vllm_no_effort)
                vllm_with_think_no_top_effort["chat_template_kwargs"] = dict(think_kwargs)
                _append_unique(dict(vllm_payload))
                _append_unique(vllm_with_think_no_top_effort)
                _append_unique(dict(vllm_no_effort))

            mid_no_top_effort = dict(base_payload)
            mid_no_top_effort["chat_template_kwargs"] = dict(think_kwargs)

            mid_payload = dict(mid_no_top_effort)
            if top_level_effort:
                mid_payload["reasoning_effort"] = top_level_effort
            _append_unique(mid_payload)
            if top_level_effort:
                _append_unique(mid_no_top_effort)
            _append_unique(dict(base_payload))

        rf_primary = _to_openai_response_format(response_format, fallback_only=False) if response_format is not None else None
        rf_fallback = _to_openai_response_format(response_format, fallback_only=True) if response_format is not None else None
        has_schema = response_format is not None and rf_primary != rf_fallback

        attempts: list[tuple[dict[str, Any], str]] = []
        for variant in payload_variants:
            if response_format is not None:
                p1 = dict(variant)
                p1["response_format"] = rf_primary
                if has_schema:
                    p2 = dict(variant)
                    p2["response_format"] = rf_fallback
                    attempts.extend([(p1, "json_schema"), (p2, "json_object"), (dict(variant), "unconstrained")])
                else:
                    attempts.extend([(p1, "json_object"), (dict(variant), "unconstrained")])
            else:
                attempts.append((variant, "none"))

        backend_kind = "magnitude" if is_magnitude else ("llama_server" if is_llama_server else "openai_compatible")

        def _combine_content_and_reasoning(content_str: str, reasoning_str: str) -> str:
            if not content_str and reasoning_str:
                self._vlm_log(
                    f"Warning: model exhausted max_tokens={int(max_tokens)} inside internal reasoning "
                    f"({len(reasoning_str)} chars) without emitting a final answer. "
                    "Increase max_tokens or lower reasoning_effort.",
                    force=True,
                )
                if preserve_reasoning:
                    low_r = reasoning_str.lstrip().lower()
                    if low_r.startswith(("<think", "[think]", "<|channel", "<|start|>")):
                        return reasoning_str
                    return f"<think>{reasoning_str}</think>"
                return ""
            if preserve_reasoning and reasoning_str and content_str and "<think" not in content_str.lower():
                return f"<think>{reasoning_str}</think>\n{content_str}"
            return content_str

        def _record_success(stats_dict: dict[str, Any], rf_mode: str) -> None:
            fell_back = (
                response_format is not None
                and ((has_schema and rf_mode in ("json_object", "unconstrained")) or rf_mode == "unconstrained")
            )
            if fell_back:
                logging.warning(
                    f"[Ziggart VLM] OpenAI-compatible endpoint rejected structured response_format; fell back to {rf_mode}."
                )
                self._vlm_log(
                    f"Warning: endpoint rejected structured response_format; fell back to {rf_mode}.",
                    force=True,
                )
            self._thread_local_stats.last = dict(stats_dict)
            with self._lock:
                self.last_schema_fallback = fell_back
                self.last_stats = stats_dict

        def _execute_http_attempts() -> str:
            last_exc: Exception | None = None
            for attempt_idx, (payload, rf_mode) in enumerate(attempts):
                req = urllib.request.Request(
                    endpoint,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                try:
                    t_req_start = time.perf_counter()
                    with _urlopen_validated(
                        req,
                        timeout=timeout_s,
                        allowed_origin=managed_origin,
                        require_allowlist=not is_managed_server,
                    ) as resp:

                        def _parse_non_stream_json(raw_body: str) -> str:
                            parsed = json.loads(raw_body)
                            choice0 = (parsed.get("choices") or [{}])[0]
                            msg_obj = choice0.get("message") or {}
                            raw_reasoning = msg_obj.get("reasoning_content") or msg_obj.get("reasoning") or ""
                            reasoning_str = raw_reasoning if isinstance(raw_reasoning, str) else str(raw_reasoning or "")
                            raw_content = msg_obj.get("content")
                            content_str = raw_content if isinstance(raw_content, str) else str(raw_content or "")
                            text = _combine_content_and_reasoning(content_str, reasoning_str)
                            _record_success(
                                {
                                    "backend": backend_kind,
                                    "usage": parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {},
                                    "timings": parsed.get("timings") if isinstance(parsed.get("timings"), dict) else {},
                                    "finish_reason": choice0.get("finish_reason"),
                                    "reasoning_chars": len(reasoning_str),
                                    "content_chars": len(text),
                                },
                                rf_mode,
                            )
                            if on_token and text:
                                on_token(text)
                            return text

                        if not stream or not hasattr(resp, "__iter__"):
                            return _parse_non_stream_json(resp.read().decode("utf-8", errors="replace"))

                        chunks: list[str] = []
                        reasoning_chunks: list[str] = []
                        chunk_count = 0
                        t_first_token: float | None = None
                        usage_obj: dict[str, Any] = {}
                        timings_obj: dict[str, Any] = {}
                        finish_reason: Any = None
                        saw_non_empty = False
                        for raw_line in resp:
                            if stop_event is not None and stop_event.is_set():
                                break
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if not line:
                                continue
                            if not saw_non_empty:
                                saw_non_empty = True
                                if line.startswith("{"):
                                    rest = b"".join(resp)
                                    full_body = (raw_line + rest).decode("utf-8", errors="replace")
                                    return _parse_non_stream_json(full_body)
                            if not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                evt = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(evt.get("usage"), dict):
                                usage_obj = evt["usage"]
                            if isinstance(evt.get("timings"), dict):
                                timings_obj = evt["timings"]
                            choices = evt.get("choices") or []
                            if not choices:
                                continue
                            if choices[0].get("finish_reason"):
                                finish_reason = choices[0].get("finish_reason")
                            delta_obj = choices[0].get("delta") or choices[0].get("message") or {}
                            delta_text = delta_obj.get("content") or ""
                            delta_reasoning = delta_obj.get("reasoning_content") or delta_obj.get("reasoning") or ""
                            if delta_reasoning:
                                if t_first_token is None:
                                    t_first_token = time.perf_counter()
                                chunk_count += 1
                                reasoning_chunks.append(delta_reasoning)
                            if delta_text:
                                if t_first_token is None:
                                    t_first_token = time.perf_counter()
                                chunk_count += 1
                                chunks.append(delta_text)
                                if on_token is not None:
                                    on_token(delta_text)
                        content_str = "".join(chunks)
                        reasoning_str = "".join(reasoning_chunks)
                        out_text = _combine_content_and_reasoning(content_str, reasoning_str)
                        _record_success(
                            {
                                "backend": backend_kind,
                                "usage": usage_obj,
                                "timings": timings_obj,
                                "finish_reason": finish_reason,
                                "reasoning_chars": len(reasoning_str),
                                "content_chars": len(out_text),
                                "chunk_count": chunk_count,
                                "ttft_s": (t_first_token - t_req_start) if t_first_token is not None else None,
                            },
                            rf_mode,
                        )
                        return out_text
                except urllib.error.HTTPError as http_exc:
                    err_body = ""
                    try:
                        err_body = http_exc.read().decode("utf-8", errors="replace")
                    except Exception:
                        pass
                    cur_stderr = (self._read_managed_error_tail(10) or stderr_suffix) if is_managed_server else ""
                    last_exc = EmbeddedLlamaError(
                        f"OpenAI-compatible endpoint returned HTTP {http_exc.code}: {err_body or http_exc.reason}{cur_stderr}"
                    )
                    if http_exc.code in (400, 422) and attempt_idx < len(attempts) - 1:
                        err_low = err_body.lower()
                        if any(
                            marker in err_low
                            for marker in (
                                "exceeds the available context",
                                "maximum context length",
                                "max_model_len",
                                "n_ctx",
                                "context length",
                                "invalid image",
                            )
                        ):
                            raise last_exc from http_exc
                        continue
                    if http_exc.code == 500 and attempt_idx < len(attempts) - 1:
                        err_low = err_body.lower()
                        if any(
                            marker in err_low
                            for marker in (
                                "jinja",
                                "chat_template",
                                "reasoning_effort",
                                "enable_thinking",
                            )
                        ):
                            continue
                    raise last_exc from http_exc
                except EmbeddedLlamaError:
                    raise
                except Exception as exc:
                    cur_stderr = (self._read_managed_error_tail(10) or stderr_suffix) if is_managed_server else ""
                    is_timeout = isinstance(exc, (TimeoutError, socket.timeout)) or ("timed out" in str(exc).lower())
                    timeout_hint = (
                        f" (idle timeout={timeout_s:.0f}s; raise request_timeout on GGUF VLM Loader or reduce max_image_dimension/max_tokens)"
                        if is_timeout
                        else ""
                    )
                    raise EmbeddedLlamaError(
                        f"OpenAI-compatible request failed: {exc}{timeout_hint}{cur_stderr}"
                    ) from exc

            if last_exc is not None:
                raise last_exc
            raise EmbeddedLlamaError("OpenAI-compatible request failed with no response.")

        if is_managed_server:
            with self._lock:
                return _execute_http_attempts()
        return _execute_http_attempts()

    def _guard_local_kv_budget(self, messages: list[dict[str, Any]], max_tokens: int) -> int:
        if self._model is None or self._config is None or _count_message_images(messages) <= 0:
            return int(max_tokens)
        n_ctx = int(getattr(self._config, "context_size", 0) or 0)
        if n_ctx <= 0:
            return int(max_tokens)
        est_text, est_img = _estimate_prompt_kv_tokens(
            messages,
            image_min_tokens=int(getattr(self._config, "image_min_tokens", -1)),
            arch=self._arch,
        )
        est_prefill = est_text + est_img
        safety_margin = 128
        available_gen = n_ctx - est_prefill - safety_margin
        if available_gen < int(max_tokens):
            if available_gen >= 64:
                eff_max = available_gen
                self._vlm_log(
                    f"Warning: estimated prefill uses ~{est_prefill} KV tokens (~{est_text} text + ~{est_img} vision) "
                    f"out of context_size={n_ctx}; clamping max_tokens from {int(max_tokens)} to {eff_max} "
                    f"to avoid M-RoPE KV exhaustion.",
                    force=True,
                )
                return eff_max
            eff_max = max(64, min(int(max_tokens), max(64, n_ctx // 4)))
            self._vlm_log(
                f"Warning: context_size={n_ctx} is tight for estimated prefill (~{est_prefill} KV tokens: "
                f"~{est_text} text + ~{est_img} vision); clamping max_tokens to {eff_max}. "
                f"Raise context_size or lower max_image_dimension if decode fails.",
                force=True,
            )
            return eff_max
        return int(max_tokens)

    def _handle_local_kv_error(self, exc: Exception, eff_max_tokens: int) -> None:
        if _is_kv_cache_exhausted_error(exc):
            reset_fn = getattr(self._model, "reset", None)
            if callable(reset_fn):
                try:
                    reset_fn()
                except Exception:
                    pass
            n_ctx_val = getattr(self._config, "context_size", "unknown")
            raise EmbeddedLlamaError(
                f"KV cache exhausted during multimodal inference (context_size={n_ctx_val}, "
                f"max_tokens={eff_max_tokens}). On M-RoPE/Qwen-VL models, high-resolution images use "
                f"thousands of physical KV cells that are not counted in Python's token budget. "
                f"Increase context_size, reduce max_tokens or max_image_dimension, or switch backend "
                f"to 'llama_server'. Original error: {exc}"
            ) from exc

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        enable_thinking: bool,
        response_format: dict[str, Any] | None = None,
        strip_thinking: bool = True,
        min_p: float | None = None,
        repeat_penalty: float | None = None,
        presence_penalty: float | None = None,
        log_label: str = "",
        reasoning_effort: str = "auto",
    ) -> str:
        t0 = time.perf_counter()
        n_imgs = _count_message_images(messages)
        prompt_chars = _count_message_text_chars(messages)
        mode_desc = f"vision ({n_imgs} img)" if n_imgs > 0 else "text-only"
        label_part = f" [{log_label}]" if log_label else ""

        with self._lock:
            self._guard_magnitude_modality(messages)
            self._guard_local_server_modality(messages)
            is_remote_openai = self._is_remote_openai_active()
            if not is_remote_openai:
                self.last_stats = {}
                self.last_schema_fallback = False
            self._vlm_log(
                f"Generating{label_part} | {mode_desc} | thinking={'ON' if enable_thinking else 'OFF'} | "
                f"max_tokens={max_tokens}, temp={temperature}, top_p={top_p}, top_k={top_k}, seed={seed} | "
                f"prompt={prompt_chars} chars..."
            )

        if is_remote_openai:
            self._thread_local_stats.last = {}
            try:
                raw_text = self._chat_openai_compatible(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    seed=seed,
                    enable_thinking=enable_thinking,
                    response_format=response_format,
                    stream=False,
                    min_p=min_p,
                    repeat_penalty=repeat_penalty,
                    presence_penalty=presence_penalty,
                    reasoning_effort=reasoning_effort,
                    preserve_reasoning=(not strip_thinking),
                )
            except Exception as exc:
                self._vlm_log(f"Failed{label_part} after {time.perf_counter() - t0:.2f}s: {exc}")
                raise
            text = raw_text.strip()
            final_text = strip_thinking_tags(text) if strip_thinking else text
            elapsed_s = time.perf_counter() - t0
            tls_stats = dict(getattr(self._thread_local_stats, "last", None) or {})
            tls_stats["elapsed_s"] = elapsed_s
            tls_stats["raw_chars"] = len(text)
            tls_stats["out_chars"] = len(final_text)
            self._thread_local_stats.last = dict(tls_stats)
            with self._lock:
                self.last_stats = dict(tls_stats)
                stats_snap = dict(tls_stats)
            self._vlm_log(
                _format_vlm_stats_line(
                    stats_snap,
                    elapsed_s=elapsed_s,
                    raw_chars=len(text),
                    out_chars=len(final_text),
                    stripped_thinking=(strip_thinking and len(final_text) < len(text)),
                )
            )
            return final_text

        with self._lock:
            try:
                if self._active_openai_url():
                    raw_text = self._chat_openai_compatible(
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        seed=seed,
                        enable_thinking=enable_thinking,
                        response_format=response_format,
                        stream=(self._server_proc is not None or self._magnitude_active),
                        min_p=min_p,
                        repeat_penalty=repeat_penalty,
                        presence_penalty=presence_penalty,
                        reasoning_effort=reasoning_effort,
                        preserve_reasoning=(not strip_thinking),
                    )
                else:
                    if self._model is None:
                        raise EmbeddedLlamaError("The embedded model is not loaded.")
                    eff_max_tokens = self._guard_local_kv_budget(messages, max_tokens)
                    try:
                        result = self._invoke_local_completion(
                            messages,
                            max_tokens=eff_max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            seed=seed,
                            enable_thinking=enable_thinking,
                            response_format=response_format,
                            stream=False,
                            min_p=min_p,
                            repeat_penalty=repeat_penalty,
                            presence_penalty=presence_penalty,
                            reasoning_effort=reasoning_effort,
                        )
                        choice0 = (result.get("choices") or [{}])[0] if isinstance(result, dict) else {}
                        msg_obj = choice0.get("message") or {}
                        content = msg_obj.get("content")
                        raw_text = str(content or "")
                        self.last_stats = {
                            "backend": "in_process_gguf",
                            "usage": result.get("usage") if isinstance(result, dict) and isinstance(result.get("usage"), dict) else {},
                            "finish_reason": choice0.get("finish_reason"),
                            "perf": _extract_local_perf(self._model),
                        }
                    except EmbeddedLlamaError:
                        raise
                    except Exception as exc:
                        self._handle_local_kv_error(exc, eff_max_tokens)
                        raise EmbeddedLlamaError(f"Multimodal inference failed: {exc}") from exc
            except Exception as exc:
                self._vlm_log(f"Failed{label_part} after {time.perf_counter() - t0:.2f}s: {exc}")
                raise

            text = raw_text.strip()
            final_text = strip_thinking_tags(text) if strip_thinking else text
            elapsed_s = time.perf_counter() - t0
            self.last_stats["elapsed_s"] = elapsed_s
            self.last_stats["raw_chars"] = len(text)
            self.last_stats["out_chars"] = len(final_text)
            self._vlm_log(
                _format_vlm_stats_line(
                    self.last_stats,
                    elapsed_s=elapsed_s,
                    raw_chars=len(text),
                    out_chars=len(final_text),
                    stripped_thinking=(strip_thinking and len(final_text) < len(text)),
                )
            )
            return final_text

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        enable_thinking: bool,
        response_format: dict[str, Any] | None = None,
        strip_thinking: bool = True,
        on_token: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
        min_p: float | None = None,
        repeat_penalty: float | None = None,
        presence_penalty: float | None = None,
        log_label: str = "",
        reasoning_effort: str = "auto",
    ) -> str:
        """
        Streams completion tokens through `on_token(delta)` and honors `stop_event`
        between chunks. Falls back cleanly to non-streaming completion if unsupported.
        """
        t0 = time.perf_counter()
        n_imgs = _count_message_images(messages)
        prompt_chars = _count_message_text_chars(messages)
        mode_desc = f"vision ({n_imgs} img)" if n_imgs > 0 else "text-only"
        label_part = f" [{log_label}]" if log_label else ""

        with self._lock:
            self._guard_magnitude_modality(messages)
            self._guard_local_server_modality(messages)
            is_remote_openai = self._is_remote_openai_active()
            if not is_remote_openai:
                self.last_stats = {}
                self.last_schema_fallback = False
            self._vlm_log(
                f"Streaming{label_part} | {mode_desc} | thinking={'ON' if enable_thinking else 'OFF'} | "
                f"max_tokens={max_tokens}, temp={temperature}, top_p={top_p}, top_k={top_k}, seed={seed} | "
                f"prompt={prompt_chars} chars..."
            )

        if is_remote_openai:
            self._thread_local_stats.last = {}
            try:
                raw_text = self._chat_openai_compatible(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    seed=seed,
                    enable_thinking=enable_thinking,
                    response_format=response_format,
                    stream=True,
                    on_token=on_token,
                    stop_event=stop_event,
                    min_p=min_p,
                    repeat_penalty=repeat_penalty,
                    presence_penalty=presence_penalty,
                    reasoning_effort=reasoning_effort,
                    preserve_reasoning=(not strip_thinking),
                )
            except Exception as exc:
                self._vlm_log(f"Stream failed{label_part} after {time.perf_counter() - t0:.2f}s: {exc}")
                raise
            text = raw_text.strip()
            final_text = strip_thinking_tags(text) if strip_thinking else text
            elapsed_s = time.perf_counter() - t0
            tls_stats = dict(getattr(self._thread_local_stats, "last", None) or {})
            tls_stats["elapsed_s"] = elapsed_s
            tls_stats["raw_chars"] = len(text)
            tls_stats["out_chars"] = len(final_text)
            self._thread_local_stats.last = dict(tls_stats)
            with self._lock:
                self.last_stats = dict(tls_stats)
                stats_snap = dict(tls_stats)
            self._vlm_log(
                _format_vlm_stats_line(
                    stats_snap,
                    elapsed_s=elapsed_s,
                    raw_chars=len(text),
                    out_chars=len(final_text),
                    stripped_thinking=(strip_thinking and len(final_text) < len(text)),
                )
            )
            return final_text

        with self._lock:
            logged_via_fallback = False
            try:
                if self._active_openai_url():
                    raw_text = self._chat_openai_compatible(
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        seed=seed,
                        enable_thinking=enable_thinking,
                        response_format=response_format,
                        stream=True,
                        on_token=on_token,
                        stop_event=stop_event,
                        min_p=min_p,
                        repeat_penalty=repeat_penalty,
                        presence_penalty=presence_penalty,
                        reasoning_effort=reasoning_effort,
                        preserve_reasoning=(not strip_thinking),
                    )
                else:
                    if self._model is None:
                        raise EmbeddedLlamaError("The embedded model is not loaded.")

                    eff_max_tokens = self._guard_local_kv_budget(messages, max_tokens)
                    try:
                        stream_unsupported = False
                        try:
                            result = self._invoke_local_completion(
                                messages,
                                max_tokens=eff_max_tokens,
                                temperature=temperature,
                                top_p=top_p,
                                top_k=top_k,
                                seed=seed,
                                enable_thinking=enable_thinking,
                                response_format=response_format,
                                stream=True,
                                min_p=min_p,
                                repeat_penalty=repeat_penalty,
                                presence_penalty=presence_penalty,
                                reasoning_effort=reasoning_effort,
                            )
                        except TypeError:
                            stream_unsupported = True

                        if stream_unsupported:
                            logged_via_fallback = True
                            raw_text = self.chat(
                                messages,
                                max_tokens=eff_max_tokens,
                                temperature=temperature,
                                top_p=top_p,
                                top_k=top_k,
                                seed=seed,
                                enable_thinking=enable_thinking,
                                response_format=response_format,
                                strip_thinking=False,
                                min_p=min_p,
                                repeat_penalty=repeat_penalty,
                                presence_penalty=presence_penalty,
                                log_label=log_label,
                                reasoning_effort=reasoning_effort,
                            )
                            if on_token is not None and raw_text:
                                on_token(raw_text)
                        elif isinstance(result, dict):
                            choice0 = (result.get("choices") or [{}])[0]
                            content = (choice0.get("message") or {}).get("content")
                            raw_text = str(content or "")
                            self.last_stats = {
                                "backend": "in_process_gguf",
                                "usage": result.get("usage") if isinstance(result.get("usage"), dict) else {},
                                "finish_reason": choice0.get("finish_reason"),
                                "perf": _extract_local_perf(self._model),
                            }
                            if on_token is not None and raw_text:
                                on_token(raw_text)
                        else:
                            chunks: list[str] = []
                            chunk_count = 0
                            t_first_token: float | None = None
                            usage_obj: dict[str, Any] = {}
                            finish_reason: Any = None
                            try:
                                for chunk in result:
                                    if stop_event is not None and stop_event.is_set():
                                        break
                                    if isinstance(chunk, dict):
                                        if isinstance(chunk.get("usage"), dict):
                                            usage_obj = chunk["usage"]
                                        choices = chunk.get("choices") or []
                                        if not choices:
                                            continue
                                        if choices[0].get("finish_reason"):
                                            finish_reason = choices[0].get("finish_reason")
                                        delta_obj = choices[0].get("delta") or choices[0].get("message") or {}
                                        delta_text = delta_obj.get("content") or ""
                                        if delta_text:
                                            if t_first_token is None:
                                                t_first_token = time.perf_counter()
                                            chunk_count += 1
                                            chunks.append(delta_text)
                                            if on_token is not None:
                                                on_token(delta_text)
                            finally:
                                close_fn = getattr(result, "close", None)
                                if callable(close_fn):
                                    try:
                                        close_fn()
                                    except Exception:
                                        pass
                            raw_text = "".join(chunks)
                            self.last_stats = {
                                "backend": "in_process_gguf",
                                "usage": usage_obj,
                                "finish_reason": finish_reason,
                                "perf": _extract_local_perf(self._model),
                                "chunk_count": chunk_count,
                                "ttft_s": (t_first_token - t0) if t_first_token is not None else None,
                            }
                    except EmbeddedLlamaError:
                        raise
                    except Exception as exc:
                        self._handle_local_kv_error(exc, eff_max_tokens)
                        raise EmbeddedLlamaError(f"Multimodal streaming inference failed: {exc}") from exc
            except Exception as exc:
                if not logged_via_fallback:
                    self._vlm_log(f"Stream failed{label_part} after {time.perf_counter() - t0:.2f}s: {exc}")
                raise

            text = raw_text.strip()
            final_text = strip_thinking_tags(text) if strip_thinking else text
            if not logged_via_fallback:
                elapsed_s = time.perf_counter() - t0
                self.last_stats["elapsed_s"] = elapsed_s
                self.last_stats["raw_chars"] = len(text)
                self.last_stats["out_chars"] = len(final_text)
                self._vlm_log(
                    _format_vlm_stats_line(
                        self.last_stats,
                        elapsed_s=elapsed_s,
                        raw_chars=len(text),
                        out_chars=len(final_text),
                        stripped_thinking=(strip_thinking and len(final_text) < len(text)),
                    )
                )
            return final_text

    def chat_batch(
        self,
        messages_batch: list[list[dict[str, Any]]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float = 0.9,
        top_k: int = 30,
        seeds: list[int] | int = 0,
        enable_thinking: bool = False,
        response_format: dict[str, Any] | None = None,
        strip_thinking: bool = True,
        min_p: float | None = None,
        repeat_penalty: float | None = None,
        presence_penalty: float | None = None,
        reasoning_effort: str = "auto",
    ) -> list[str]:
        """
        Executes a batch of multi-modal or text chat requests in a single locked session,
        reusing the loaded model and prefix KV cache across all items in the batch.
        """
        if not messages_batch:
            return []

        with self._lock:
            has_openai = bool(self._active_openai_url())
            if not has_openai and self._model is None:
                raise EmbeddedLlamaError("The embedded model is not loaded.")
            is_remote_openai = self._is_remote_openai_active()
            self.batch_calls_count += 1

        def _run_batch() -> list[str]:
            outputs: list[str] = []
            for idx, messages in enumerate(messages_batch):
                if isinstance(seeds, list):
                    if not seeds:
                        cur_seed = 0
                    else:
                        cur_seed = int(seeds[idx]) if idx < len(seeds) else int(seeds[-1])
                else:
                    cur_seed = int(seeds) if int(seeds) < 0 else int((int(seeds) + idx * 13) & 0x7FFFFFFF)
                resp = self.chat(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    seed=cur_seed,
                    enable_thinking=enable_thinking,
                    response_format=response_format,
                    strip_thinking=strip_thinking,
                    min_p=min_p,
                    repeat_penalty=repeat_penalty,
                    presence_penalty=presence_penalty,
                    reasoning_effort=reasoning_effort,
                )
                outputs.append(resp)
            return outputs

        if is_remote_openai:
            return _run_batch()
        with self._lock:
            return _run_batch()

    def unload(self, *, force: bool = False) -> None:
        with self._lock:
            self.cancel_idle_unload()
            if self._magnitude_active:
                unload_mode = str(
                    getattr(self._config, "magnitude_unload_mode", "stop_model") or "stop_model"
                ).strip().lower()
                if unload_mode == "keep_warm" and not force:
                    self._vlm_log(
                        f"Keeping Magnitude model '{self._model_display_name()}' warm (unload_mode=keep_warm)."
                    )
                    return
                effective_mode = "stop_model" if unload_mode == "keep_warm" else unload_mode
                self._vlm_log(
                    f"Unloading Magnitude '{self._model_display_name()}' (mode={effective_mode}) and releasing VRAM..."
                )
                try:
                    MAGNITUDE_RUNTIME.unload(unload_mode=effective_mode)
                except Exception:
                    pass
                self._magnitude_active = False
                self._magnitude_modalities = ()
                self._magnitude_resolved_model = ""
            elif self._model is not None or self._server_proc is not None:
                self._vlm_log(f"Unloading '{self._model_display_name()}' and releasing VRAM...")
            self._stop_server_process()
            model = self._model
            handler = self._handler
            self._model = None
            self._handler = None
            self._handler_name = ""
            self._arch = ""
            self._cache = None
            self._config = None
            self._resolved_openai_model = ""
            self._verbose_cli = False
            if model is not None:
                try:
                    model.close()
                except Exception:
                    pass
                finally:
                    del model
            if handler is not None:
                _close_handler_safely(handler)
                del handler
            empty_accelerator_cache()


MODEL_MANAGER = EmbeddedModelManager()
register_vram_evictor("vlm", lambda: MODEL_MANAGER.unload(force=True))
atexit.register(lambda: MODEL_MANAGER.unload(force=True))
