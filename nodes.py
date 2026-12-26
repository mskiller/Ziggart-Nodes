from __future__ import annotations

import asyncio
import base64
import copy
import fnmatch
import hashlib
import hmac
import io
import ipaddress
import json
import logging
import math
import os
import queue
import random
import re
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageDraw, ImageOps

try:
    import torch
except ImportError:
    torch = None

try:
    import folder_paths
except ImportError:  # Allows lightweight unit tests outside ComfyUI.
    folder_paths = None

try:
    from server import PromptServer
    from aiohttp import web
except Exception:
    PromptServer = None
    web = None

from .embedded_model import (
    DEFAULT_LLAMA_SERVER_DIR,
    MODEL_MANAGER,
    VALID_REASONING_EFFORTS,
    EmbeddedLlamaError,
    ModelConfig,
    _validate_openai_base_url,
    build_json_schema_response_format,
    find_llama_server_binary,
    read_gguf_metadata,
    strip_thinking_tags,
    validate_override_tensors,
)
from .ziggart.api.vlm_routes import register_ziggart_api_routes
from .ziggart.core.http_auth import require_local_or_token
from .ziggart.core.manifests import record_manifest
from .ziggart.core.vision_session import VisionChatSession, is_vision_chat_session

if __package__:
    from .ziggart.core.security import (
        get_allowed_gguf_roots,
        get_allowed_host_path_roots,
        get_operator_binary_path,
        is_path_within_dir,
        validate_allowed_binary_path,
    )
else:
    from ziggart.core.security import (
        get_allowed_gguf_roots,
        get_allowed_host_path_roots,
        get_operator_binary_path,
        is_path_within_dir,
        validate_allowed_binary_path,
    )


MODEL_FOLDER = "llm_gguf"
NO_MODEL = "[No model GGUF found]"
NO_MMPROJ = "[No mmproj GGUF found]"
NO_MMPROJ_TEXT_ONLY = "[None (Text-Only LLM)]"
NO_DRAFT_MODEL = "[None]"
_DRAFT_MODEL_KEYWORDS: tuple[str, ...] = ("dflash", "draft", "eagle", "mtp", "spec")


def _register_model_folder() -> None:
    if folder_paths is None:
        return
    model_dir = os.path.join(folder_paths.models_dir, "LLM", "GGUF")
    try:
        folder_paths.add_model_folder_path(MODEL_FOLDER, model_dir, is_default=True)
    except TypeError:  # Older ComfyUI versions do not have is_default.
        folder_paths.add_model_folder_path(MODEL_FOLDER, model_dir)


_register_model_folder()


_SPLIT_GGUF_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$",
    re.IGNORECASE,
)


def _is_secondary_split_shard(name: str) -> bool:
    """Return True if `name` is shard 00002+ of a split GGUF set (e.g. -00002-of-00002.gguf)."""
    match = _SPLIT_GGUF_RE.match(Path(name).name)
    if not match:
        return False
    return int(match.group("part")) > 1 and int(match.group("total")) > 1


def _split_gguf_siblings(model_path: str) -> tuple[str, list[str]]:
    """
    Given a GGUF path, normalize any secondary shard (`-00002-of-0000N.gguf`) to shard 1
    and return `(shard_1_path, missing_sibling_names)`.
    Checks both filename pattern (`-00001-of-0000N.gguf`) and GGUF header `split.count`.
    """
    path = Path(model_path)
    out_path = model_path
    match = _SPLIT_GGUF_RE.match(path.name)
    total_from_name = 0
    prefix = ""
    if match:
        part = int(match.group("part"))
        total_from_name = int(match.group("total"))
        prefix = match.group("prefix")
        if part > 1 and total_from_name > 1:
            shard1 = path.with_name(f"{prefix}-00001-of-{total_from_name:05d}.gguf")
            if not shard1.is_file():
                raise ValueError(
                    f"Selected split GGUF shard '{path.name}' (part {part} of {total_from_name}), "
                    f"but shard 1 '{shard1.name}' is missing in '{path.parent}'. "
                    "Download all split parts into the same folder and select shard 1."
                )
            logging.info(
                "[Ziggart VLM] Normalized split GGUF shard '%s' -> '%s'.",
                path.name,
                shard1.name,
            )
            path = shard1
            out_path = str(shard1)

    meta = read_gguf_metadata(out_path)
    split_count_meta = int(meta.get("split.count") or 0)
    expected_total = max(total_from_name, split_count_meta)
    missing: list[str] = []
    if expected_total > 1 and match:
        for idx in range(2, expected_total + 1):
            sib = path.with_name(f"{prefix}-{idx:05d}-of-{expected_total:05d}.gguf")
            if not sib.is_file():
                missing.append(sib.name)
    return out_path, missing


def _assert_allowed_gguf_path(path: Path, label: str) -> Path:
    """Confine GGUF model/mmproj/shard/draft paths to LLM folders or operator allowed_model_dirs."""
    resolved = Path(os.path.realpath(str(path)))
    for root in get_allowed_gguf_roots():
        if is_path_within_dir(root, resolved):
            return resolved
    raise PermissionError(
        f"Access denied: {label} must reside inside ComfyUI's LLM model folder or an "
        "operator-configured 'allowed_model_dirs' entry in ziggart_config.json."
    )


def _resolve_extra_shards(raw: str) -> tuple[str, ...]:
    """
    Parse comma- or newline-separated extra shard paths (e.g. Qwen4 engram `.gguf_file`
    or shards inside ComfyUI's LLM folder / operator allowed_model_dirs). Validates each
    file exists, is allowed, and ends with `.gguf` or `.gguf_file`.
    """
    text = (raw or "").strip()
    if not text:
        return ()
    resolved: list[str] = []
    for part in re.split(r"[\r\n,]+", text):
        cleaned = part.strip().strip('"').strip("'")
        if not cleaned:
            continue
        if "\x00" in cleaned:
            raise ValueError("extra_shards entry contains invalid null bytes.")
        candidate = Path(os.path.expanduser(cleaned)).resolve()
        path = _assert_allowed_gguf_path(candidate, "extra_shards")
        if not path.is_file():
            raise ValueError("extra_shards entry does not exist or is not a file.")
        if path.suffix.lower() not in (".gguf", ".gguf_file"):
            raise ValueError("extra_shards entry must be a .gguf or .gguf_file file.")
        resolved.append(str(path))
    return tuple(resolved)


_VALID_SPECULATIVE_DFLASH_MODES: tuple[str, ...] = ("off", "draft-dflash", "draft-dflash2")


def _resolve_draft_model_gguf(raw: str) -> str:
    """
    Resolve an optional draft GGUF path (filename in `models/LLM/GGUF` or path inside
    allowed LLM / `allowed_model_dirs` roots) for llama-server speculative decoding
    (`--model-draft`). Returns empty string if unset.
    """
    cleaned = (raw or "").strip().strip('"').strip("'")
    if not cleaned or cleaned in (NO_DRAFT_MODEL, NO_MODEL):
        return ""
    if "\x00" in cleaned:
        raise ValueError("draft_model contains invalid null bytes.")
    direct = Path(os.path.expanduser(cleaned))
    if direct.is_absolute():
        fp = _assert_allowed_gguf_path(direct.resolve(), "draft_model")
        if not fp.is_file():
            raise ValueError("draft_model does not exist or is not a file.")
        if fp.suffix.lower() != ".gguf":
            raise ValueError("draft_model must be a .gguf file.")
        return str(fp)
    if folder_paths is not None:
        full_path = folder_paths.get_full_path(MODEL_FOLDER, cleaned)
        if full_path:
            fp = _assert_allowed_gguf_path(Path(full_path).resolve(), "draft_model")
            if not fp.is_file():
                raise ValueError("draft_model does not exist or is not a file.")
            if fp.suffix.lower() != ".gguf":
                raise ValueError("draft_model must be a .gguf file.")
            return str(fp)
    if direct.exists():
        fp = _assert_allowed_gguf_path(direct.resolve(), "draft_model")
        if fp.is_file():
            if fp.suffix.lower() != ".gguf":
                raise ValueError("draft_model must be a .gguf file.")
            return str(fp)
    raise ValueError(
        f"draft_model does not exist or could not be found in {MODEL_FOLDER}."
    )


def _normalize_speculative_dflash(raw: str | bool) -> str:
    if isinstance(raw, bool):
        return "draft-dflash2" if raw else "off"
    cleaned = str(raw or "off").strip().lower()
    if cleaned in ("", "none"):
        cleaned = "off"
    if cleaned not in _VALID_SPECULATIVE_DFLASH_MODES:
        raise ValueError(
            f"Invalid speculative_dflash value {raw!r}. Expected one of {_VALID_SPECULATIVE_DFLASH_MODES}."
        )
    return cleaned


def _normalize_and_validate_split_gguf(
    model_path: str,
    extra_shards: tuple[str, ...] = (),
) -> str:
    """
    Normalize secondary split shards to shard 1 and verify all sibling shards exist
    (unless `extra_shards` is explicitly supplied, e.g. for llama.cpp `--ple` engram swaps).
    """
    normalized_path, missing = _split_gguf_siblings(model_path)
    if missing and not extra_shards:
        missing_str = ", ".join(missing)
        raise ValueError(
            f"Split GGUF '{Path(normalized_path).name}' is missing sibling shard(s) in "
            f"'{Path(normalized_path).parent}': {missing_str}. "
            "Download all split parts into the same folder, or provide a replacement "
            "engram/shard file via extra_shards (llama.cpp --shard / --ple)."
        )
    return normalized_path


def _gguf_files() -> tuple[list[str], list[str]]:
    if folder_paths is None:
        return [NO_MODEL], [NO_MMPROJ]
    names = [
        name
        for name in folder_paths.get_filename_list(MODEL_FOLDER)
        if name.lower().endswith(".gguf")
    ]
    projectors = [
        name
        for name in names
        if any(tag in Path(name).name.lower() for tag in ("mmproj", "projector"))
    ]
    models = [
        name
        for name in names
        if name not in projectors and not _is_secondary_split_shard(name)
    ]
    return models or [NO_MODEL], projectors or [NO_MMPROJ]


def _gguf_draft_files() -> list[str]:
    """
    Return dropdown choices for `draft_model`, starting with `[None]` followed by
    draft/speculative GGUFs (`dflash`, `draft`, `eagle`, `mtp`, `spec`) prioritized
    ahead of other primary GGUF models in `models/LLM/GGUF`.
    """
    if folder_paths is None:
        return [NO_DRAFT_MODEL]
    names = [
        name
        for name in folder_paths.get_filename_list(MODEL_FOLDER)
        if name.lower().endswith(".gguf")
    ]
    candidates = [
        name
        for name in names
        if not any(tag in Path(name).name.lower() for tag in ("mmproj", "projector"))
        and not _is_secondary_split_shard(name)
    ]
    draft_like = sorted(
        [
            name
            for name in candidates
            if any(tag in Path(name).name.lower() for tag in _DRAFT_MODEL_KEYWORDS)
        ],
        key=lambda n: n.lower(),
    )
    draft_set = set(draft_like)
    others = sorted(
        [name for name in candidates if name not in draft_set],
        key=lambda n: n.lower(),
    )
    return [NO_DRAFT_MODEL] + draft_like + others


def _resolve_gguf(selected: str, override: str, label: str, *, allow_empty: bool = False) -> str:
    candidate = (override or "").strip()
    if candidate:
        if "\x00" in candidate:
            raise ValueError(f"{label} contains invalid null bytes.")
        path = _assert_allowed_gguf_path(Path(os.path.expanduser(candidate)).resolve(), label)
    else:
        if allow_empty and selected in (NO_MMPROJ_TEXT_ONLY, "[Use vision_session]", "", NO_MMPROJ):
            return ""
        if selected in (NO_MODEL, NO_MMPROJ, NO_MMPROJ_TEXT_ONLY):
            raise ValueError(
                f"No {label} was found. Put it in ComfyUI/models/LLM/GGUF and refresh "
                f"ComfyUI, or configure 'allowed_model_dirs' in ziggart_config.json."
            )
        if folder_paths is None:
            raise ValueError(
                f"Could not resolve selected {label} outside ComfyUI without an allowed override path."
            )
        full_path = folder_paths.get_full_path(MODEL_FOLDER, selected)
        if not full_path:
            raise ValueError(f"Could not resolve selected {label}.")
        path = _assert_allowed_gguf_path(Path(full_path).resolve(), label)
    if not path.is_file():
        raise ValueError(f"{label} does not exist or is not a file.")
    if path.suffix.lower() != ".gguf":
        raise ValueError(f"{label} must be a .gguf file.")
    return str(path)


def image_to_data_uri(image: Any, max_dimension: int = 0) -> str:
    """Convert one Comfy IMAGE tensor/array (HWC float 0..1) to a PNG data URI."""
    if hasattr(image, "detach"):
        image = image.detach().cpu().float().numpy()
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] not in (1, 3, 4):
        raise ValueError(f"Expected an HWC image with 1, 3, or 4 channels; got {array.shape}")
    array = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0)
    array = (np.clip(array, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.shape[-1] == 4:
        # Multimodal encoders expect RGB; composite transparent pixels onto black.
        rgb = array[..., :3].astype(np.float32)
        alpha = array[..., 3:4].astype(np.float32) / 255.0
        array = (rgb * alpha + 0.5).astype(np.uint8)
    pil_image = Image.fromarray(array)
    if max_dimension > 0 and max(pil_image.size) > max_dimension:
        scale = max_dimension / max(pil_image.size)
        target = (
            max(1, round(pil_image.width * scale)),
            max(1, round(pil_image.height * scale)),
        )
        pil_image = pil_image.resize(target, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def image_to_thumbnail_uri(image: Any, max_dimension: int = 384) -> str:
    """Convert one Comfy IMAGE tensor/array (HWC float 0..1) to a compact JPEG data URI for UI preview."""
    if hasattr(image, "detach"):
        image = image.detach().cpu().float().numpy()
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] not in (1, 3, 4):
        return ""
    array = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0)
    array = (np.clip(array, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.shape[-1] == 4:
        rgb = array[..., :3].astype(np.float32)
        alpha = array[..., 3:4].astype(np.float32) / 255.0
        array = (rgb * alpha + 0.5).astype(np.uint8)
    pil_image = Image.fromarray(array)
    if max_dimension > 0 and max(pil_image.size) > max_dimension:
        scale = max_dimension / max(pil_image.size)
        target = (
            max(1, round(pil_image.width * scale)),
            max(1, round(pil_image.height * scale)),
        )
        pil_image = pil_image.resize(target, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=82, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _tensor_to_uint8_rgb(image: Any, max_dimension: int = 2048) -> np.ndarray | None:
    """Convert one Comfy IMAGE tensor/array (HWC float 0..1) into an RGB uint8 numpy array."""
    if image is None:
        return None
    if hasattr(image, "detach"):
        image = image.detach().cpu().float().numpy()
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] not in (1, 3, 4):
        return None
    array = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0)
    array = (np.clip(array, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.shape[-1] == 4:
        rgb = array[..., :3].astype(np.float32)
        alpha = array[..., 3:4].astype(np.float32) / 255.0
        array = (rgb * alpha + 0.5).astype(np.uint8)
    if max_dimension > 0 and max(array.shape[0], array.shape[1]) > max_dimension:
        pil_img = Image.fromarray(array)
        scale = max_dimension / max(pil_img.size)
        target = (
            max(1, round(pil_img.width * scale)),
            max(1, round(pil_img.height * scale)),
        )
        pil_img = pil_img.resize(target, Image.Resampling.LANCZOS)
        return np.asarray(pil_img, dtype=np.uint8)
    return array


VISION_CAPTION_PRESETS: dict[str, dict[str, str]] = {
    "custom (use system_prompt & prompt)": {
        "system": "",
        "prompt": "",
    },
    "krea2_qwen3vl_prose": {
        "system": (
            "You are an expert Krea2 / Qwen3VL image prompt writer. Produce a single cohesive, "
            "high-signal visual generation prompt with zero markdown headers, zero bullet points, "
            "and zero conversational preamble."
        ),
        "prompt": (
            "Describe this image as a single continuous Krea2 generation prompt covering subject identity, "
            "appearance, attire, pose, spatial placement, environment, lighting, camera framing, and artistic medium."
        ),
    },
    "flux_detailed_description": {
        "system": (
            "You are an expert Flux / SD3 prompt engineer. Write vivid, concrete natural-language "
            "descriptions grounded strictly in what is visible. Output only the prompt text."
        ),
        "prompt": (
            "Write a detailed natural-language Flux generation prompt describing the visual scene, "
            "materials, textures, colors, lighting direction, lens qualities, and composition."
        ),
    },
    "danbooru_pony_tags": {
        "system": (
            "You are an anime/illustration tagger. Output ONLY comma-separated Danbooru-style tags "
            "in lowercase, ordered from subject count and character traits to clothing, pose, setting, and style."
        ),
        "prompt": (
            "Tag every visible element of this image as clean comma-separated Danbooru tags. "
            "Do not write full sentences or explanations."
        ),
    },
    "lora_neutral_ground_truth": {
        "system": (
            "You are a neutral LoRA dataset captioner. Describe only objective visual facts in plain "
            "prose without subjective quality buzzwords like masterpiece, best quality, 8k, or stunning."
        ),
        "prompt": (
            "Write an accurate, objective single-line training caption describing the subject, clothing, "
            "pose, background, lighting, and camera angle."
        ),
    },
    "json_structured_metadata": {
        "system": (
            "You are a visual metadata extractor. Return ONLY a valid JSON object with keys: "
            '"subject", "pose", "attire", "setting", "lighting", "style", "tags".'
        ),
        "prompt": (
            "Analyze the image and return structured JSON metadata describing subject, pose, attire, "
            "setting, lighting, artistic style, and concise tags."
        ),
    },
}

_VERBOSITY_INSTRUCTIONS: dict[str, str] = {
    "short": "Keep the output concise (around 35-60 words or 10-18 tags).",
    "medium": "Use balanced detail (around 75-130 words or 20-35 tags).",
    "detailed": "Be richly detailed and thorough (around 140-220 words or 35-60 tags).",
}


def _resolve_caption_prompts(
    caption_preset: str,
    verbosity: str,
    system_prompt: str,
    prompt: str,
) -> tuple[str, str]:
    preset = VISION_CAPTION_PRESETS.get(caption_preset)
    if not preset or caption_preset == "custom (use system_prompt & prompt)":
        return system_prompt, prompt
    eff_sys = preset["system"]
    verb_note = _VERBOSITY_INSTRUCTIONS.get(verbosity, "")
    eff_prompt = preset["prompt"]
    if verb_note:
        eff_prompt = f"{eff_prompt} {verb_note}"
    return eff_sys, eff_prompt


# VisionChatSession is defined in ziggart.core.vision_session and re-exported here
# for backward compatibility across Ziggart Vision/Magnitude nodes and tests.


def _resolve_vlm_node_config(
    model: str,
    mmproj: str,
    model_path_override: str,
    mmproj_path_override: str,
    context_size: int,
    gpu_layers: int,
    threads: int,
    flash_attention: bool,
    mmproj_on_gpu: bool,
    vlm_config: ModelConfig | None = None,
    *,
    allow_empty_mmproj: bool = False,
    enable_prefix_cache: bool = True,
    prefix_cache_mb: int = 256,
    kv_cache_type: str = "f16",
    n_batch: int = 512,
    backend: str = "",
    llama_server_path: str = "",
    auto_download_llama_server: bool = False,
    image_min_tokens: int = -1,
    verbose_cli: bool = False,
    extra_shards: str = "",
    n_cpu_moe: int = 0,
    override_tensors: str = "",
    speculative_mtp: bool = False,
) -> ModelConfig:
    if isinstance(vlm_config, ModelConfig):
        if verbose_cli and not getattr(vlm_config, "verbose_cli", False):
            return replace(vlm_config, verbose_cli=True)
        return vlm_config
    parsed_shards = _resolve_extra_shards(extra_shards)
    ot_clean = (override_tensors or "").strip()
    if ot_clean:
        validate_override_tensors(ot_clean)
    model_path = _resolve_gguf(model, model_path_override, "model GGUF")
    model_path = _normalize_and_validate_split_gguf(model_path, parsed_shards)
    projector_path = _resolve_gguf(
        mmproj,
        mmproj_path_override,
        "mmproj GGUF",
        allow_empty=allow_empty_mmproj,
    )
    eff_backend = (backend or "").strip()
    if not eff_backend:
        if parsed_shards:
            eff_backend = "llama_server"
        else:
            eff_backend = "auto" if find_llama_server_binary(llama_server_path) else "in_process_gguf"
    elif parsed_shards and eff_backend == "in_process_gguf":
        raise ValueError(
            "extra_shards (--shard / --ple) is only supported by 'auto' or 'llama_server' backend, "
            "not 'in_process_gguf'."
        )
    return ModelConfig(
        model_path=model_path,
        mmproj_path=projector_path,
        context_size=int(context_size),
        gpu_layers=int(gpu_layers),
        threads=int(threads),
        flash_attention=bool(flash_attention),
        mmproj_on_gpu=bool(mmproj_on_gpu),
        enable_prefix_cache=bool(enable_prefix_cache),
        prefix_cache_mb=int(prefix_cache_mb),
        kv_cache_type=str(kv_cache_type or "f16"),
        n_batch=int(n_batch),
        backend=eff_backend,
        llama_server_path=(llama_server_path or "").strip(),
        auto_download_llama_server=bool(auto_download_llama_server),
        image_min_tokens=int(image_min_tokens),
        verbose_cli=bool(verbose_cli),
        extra_shards=parsed_shards,
        n_cpu_moe=max(0, int(n_cpu_moe)),
        override_tensors=ot_clean,
        speculative_mtp=bool(speculative_mtp),
    )


class GGUFVisionPrompt:
    """Describe ComfyUI images with a local GGUF vision-language model and mmproj."""

    DESCRIPTION = (
        "Runs a local multimodal GGUF directly inside ComfyUI through llama-cpp-python. "
        "When free_vram_after is enabled, the LLM and mmproj are closed after the answer."
    )
    CATEGORY = "Ziggart/LLM"
    FUNCTION = "generate"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "ZIGGART_VISION_SESSION")
    RETURN_NAMES = ("answer", "composition", "subject", "style", "vision_session")
    OUTPUT_TOOLTIPS = (
        "The final response. Batch responses are separated by a divider.",
        "Composition specialist notes, when enabled.",
        "Subject specialist notes, when enabled.",
        "Style specialist notes, when enabled.",
        "Vision session snapshot (images, VLM config, and initial conversation) for GGUF Vision Prompt Review & Chat.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        models, projectors = _gguf_files()
        draft_models = _gguf_draft_files()
        return {
            "required": {
                "model": (models, {"tooltip": "Language-model GGUF from models/LLM/GGUF."}),
                "mmproj": (
                    list(projectors) + [NO_MMPROJ_TEXT_ONLY],
                    {
                        "tooltip": (
                            "Matching mmproj GGUF from models/LLM/GGUF, or '[None (Text-Only LLM)]' "
                            "for pure text-only LLM mode."
                        )
                    },
                ),
                "system_prompt": (
                    "STRING",
                    {
                        "default": "You are an expert image prompt writer. Describe the image accurately as a detailed generation prompt. Output only the prompt.",
                        "multiline": True,
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "default": "Turn this image into a detailed image-generation prompt.",
                        "multiline": True,
                    },
                ),
                "free_vram_after": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Close the embedded LLM and mmproj after inference to release their VRAM.",
                    },
                ),
                "enable_thinking": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Enable Qwen3.5's internal thinking mode for every enabled pass.",
                    },
                ),
            },
            "optional": {
                "image": (
                    "IMAGE",
                    {
                        "tooltip": "Optional image or image batch to describe. Leave unconnected for pure text-only LLM mode."
                    },
                ),
                "detail_crop": (
                    "IMAGE",
                    {"tooltip": "Optional high-resolution crop containing details from the main image."},
                ),
                "reference_image": (
                    "IMAGE",
                    {"tooltip": "Optional second reference image for additional visual context."},
                ),
                "max_image_dimension": (
                    ["original", "512", "768", "1024", "1536", "2048", "3072", "4096"],
                    {
                        "default": "2048",
                        "tooltip": "Downscale each image so its longest side is at most this size. Images are never enlarged.",
                    },
                ),
                "analyze_composition": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "Run a separate composition-analysis inference pass."},
                ),
                "analyze_subject": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "Run a separate subject-analysis inference pass."},
                ),
                "analyze_style": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "Run a separate style-analysis inference pass."},
                ),
                "max_tokens": ("INT", {"default": 1024, "min": 1, "max": 32768}),
                "temperature": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "-1.0 = default (0.9).",
                    },
                ),
                "top_k": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 1000,
                        "tooltip": "-1 = default (40); 0 = disabled.",
                    },
                ),
                "seed": ("INT", {"default": -1, "min": -1, "max": 0x7FFFFFFF}),
                "context_size": ("INT", {"default": 8192, "min": 2048, "max": 262144, "step": 1024}),
                "gpu_layers": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 999,
                        "tooltip": "-1 offloads all possible layers; reduce this if VRAM is insufficient.",
                    },
                ),
                "threads": ("INT", {"default": max(1, (os.cpu_count() or 4) // 2), "min": 1, "max": 256}),
                "flash_attention": ("BOOLEAN", {"default": True}),
                "mmproj_on_gpu": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Disable to keep the vision projector on CPU and save VRAM."},
                ),
                "unload_comfy_models_before": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Evict diffusion models before loading the VLM. They reload automatically when generation starts.",
                    },
                ),
                "model_path_override": (
                    "STRING",
                    {"default": "", "tooltip": "Optional absolute model GGUF path."},
                ),
                "mmproj_path_override": (
                    "STRING",
                    {"default": "", "tooltip": "Optional absolute mmproj GGUF path."},
                ),
                "vlm_config": (
                    "GGUF_VL_MODEL",
                    {
                        "tooltip": "Optional shared VLM configuration from GGUF VLM Loader (overrides local model/mmproj settings)."
                    },
                ),
                "caption_preset": (
                    list(VISION_CAPTION_PRESETS.keys()),
                    {
                        "default": "custom (use system_prompt & prompt)",
                        "tooltip": "Optional captioning style preset; leave on 'custom' to use your own system_prompt and prompt.",
                    },
                ),
                "verbosity": (
                    ["medium", "short", "detailed"],
                    {
                        "default": "medium",
                        "tooltip": "Target description length when a caption_preset is active.",
                    },
                ),
                "min_p": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 1.0,
                        "step": 0.005,
                        "tooltip": "-1.0 = backend default; 0.0 = disabled (recommended 0.005 for NemoChonk-Nano).",
                    },
                ),
                "repeat_penalty": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 2.0,
                        "step": 0.01,
                        "tooltip": "-1.0 = backend default; 1.0 = disabled (recommended 1.1 for GLM-4V, 1.03-1.20 for MiniCPM-V 4.5).",
                    },
                ),
                "presence_penalty": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "-1.0 = backend default; 0.0 = disabled (recommended 1.5 for Qwen3.5 / Qwen3.8 non-thinking / Ornith).",
                    },
                ),
                "prompt_bundle": (
                    "ZIGGART_VLM_PROMPT_BUNDLE",
                    {
                        "tooltip": "Optional 1-wire bundle from GGUF Vision Prompt Templates (Krea2) applying system_prompt, prompt, enable_thinking, sampling parameters, penalties, max_tokens, and context_size."
                    },
                ),
                "verbose_cli": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Print live VLM lifecycle stages (load, prefill, thinking/generation, unload) and performance stats (tok/s, token counts, timings) to the ComfyUI console.",
                    },
                ),
                "json_schema": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Optional JSON Schema to enforce structured JSON output (forces enable_thinking=False).",
                    },
                ),
                "reasoning_effort": (
                    list(VALID_REASONING_EFFORTS),
                    {
                        "default": "auto",
                        "tooltip": "Optional reasoning effort level for models like Qwen4, NemoChonk-Nano, and Muse-Glimmer (auto = follow enable_thinking; max/xhigh/high/medium/low/off).",
                    },
                ),
                "extra_shards": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional comma- or newline-separated absolute paths to extra GGUF shards or engram tables (.gguf / .gguf_file) passed to llama-server via --shard / --ple.",
                    },
                ),
                "n_cpu_moe": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 256,
                        "tooltip": "Keep MoE expert weights of the first N layers in system RAM (--n-cpu-moe) to fit large MoE models like Qwen4-35B-A3B in 16-24 GB VRAM. 0 = disabled.",
                    },
                ),
                "override_tensors": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional llama-server -ot tensor buffer overrides (comma-separated pattern=buft, e.g. per_layer_token_embd=CPU).",
                    },
                ),
                "speculative_mtp": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Enable built-in MTP speculative decoding (--spec-type draft-mtp --spec-draft-n-max 2) for ~1.5x faster generation on Qwen4.",
                    },
                ),
            },
            "hidden": {
                "prompt_id": "PROMPT_ID",
            },
        }

    @classmethod
    def IS_CHANGED(cls, seed: int = -1, **kwargs: Any) -> Any:
        if int(seed) < 0:
            return float("nan")
        return None

    def generate(
        self,
        model,
        mmproj,
        system_prompt,
        prompt,
        free_vram_after,
        enable_thinking,
        image=None,
        detail_crop=None,
        reference_image=None,
        max_image_dimension="2048",
        analyze_composition=False,
        analyze_subject=False,
        analyze_style=False,
        max_tokens=1024,
        temperature=0.2,
        top_p=0.9,
        top_k=40,
        seed=-1,
        context_size=8192,
        gpu_layers=-1,
        threads=4,
        flash_attention=True,
        mmproj_on_gpu=True,
        unload_comfy_models_before=True,
        model_path_override="",
        mmproj_path_override="",
        vlm_config=None,
        caption_preset="custom (use system_prompt & prompt)",
        verbosity="medium",
        min_p=-1.0,
        repeat_penalty=-1.0,
        presence_penalty=-1.0,
        prompt_bundle=None,
        verbose_cli=False,
        json_schema="",
        reasoning_effort="auto",
        extra_shards="",
        n_cpu_moe=0,
        override_tensors="",
        speculative_mtp=False,
        prompt_id="",
    ):
        if isinstance(prompt_bundle, dict):
            if "system_prompt" in prompt_bundle:
                system_prompt = str(prompt_bundle["system_prompt"])
            if "user_prompt" in prompt_bundle:
                prompt = str(prompt_bundle["user_prompt"])
            if "enable_thinking" in prompt_bundle:
                enable_thinking = bool(prompt_bundle["enable_thinking"])
            if "reasoning_effort" in prompt_bundle:
                reasoning_effort = str(prompt_bundle["reasoning_effort"] or "auto")
            if "temperature" in prompt_bundle:
                temperature = float(prompt_bundle["temperature"])
            if "top_p" in prompt_bundle:
                top_p = float(prompt_bundle["top_p"])
            if "top_k" in prompt_bundle:
                top_k = int(prompt_bundle["top_k"])
            if "min_p" in prompt_bundle:
                min_p = float(prompt_bundle["min_p"])
            if "repeat_penalty" in prompt_bundle:
                repeat_penalty = float(prompt_bundle["repeat_penalty"])
            if "presence_penalty" in prompt_bundle:
                presence_penalty = float(prompt_bundle["presence_penalty"])
            if "max_tokens" in prompt_bundle:
                max_tokens = int(prompt_bundle["max_tokens"])
            if vlm_config is None and "context_size" in prompt_bundle:
                context_size = int(prompt_bundle["context_size"])
            elif isinstance(vlm_config, ModelConfig) and "context_size" in prompt_bundle:
                bundle_ctx = int(prompt_bundle["context_size"])
                if int(vlm_config.context_size) < bundle_ctx:
                    print(
                        f"[Ziggart VLM] Warning: connected GGUF VLM Loader uses context_size={vlm_config.context_size}, "
                        f"which is smaller than the prompt bundle's recommended context_size={bundle_ctx}. "
                        "Raise context_size on GGUF VLM Loader if long vision/thinking passes hit KV limits.",
                        flush=True,
                    )

        eff_top_p = 0.9 if float(top_p) < 0.0 else float(top_p)
        eff_top_k = 40 if int(top_k) < 0 else int(top_k)
        eff_min_p = None if float(min_p) < 0.0 else float(min_p)
        eff_repeat_penalty = None if float(repeat_penalty) < 0.0 else float(repeat_penalty)
        eff_presence_penalty = None if float(presence_penalty) < 0.0 else float(presence_penalty)

        response_format: dict[str, Any] | None = None
        eff_enable_thinking = bool(enable_thinking)
        eff_reasoning_effort = str(reasoning_effort or "auto").strip().lower()
        if eff_reasoning_effort not in VALID_REASONING_EFFORTS:
            eff_reasoning_effort = "auto"
        if eff_reasoning_effort == "off":
            eff_enable_thinking = False
        widget_schema = str(json_schema or "").strip()
        raw_schema: Any = (
            widget_schema
            if widget_schema
            else (prompt_bundle.get("json_schema") if isinstance(prompt_bundle, dict) else None)
        )
        schema_obj: dict[str, Any] | None = None
        if isinstance(raw_schema, dict):
            if raw_schema:
                schema_obj = raw_schema
        elif isinstance(raw_schema, str):
            schema_raw = raw_schema.strip()
            if schema_raw:
                try:
                    parsed_schema = json.loads(schema_raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid json_schema JSON: {exc}") from exc
                if not isinstance(parsed_schema, dict):
                    raise ValueError("json_schema must decode to a JSON object (dict).")
                schema_obj = parsed_schema
        elif raw_schema is not None:
            raise ValueError("json_schema must be a JSON object (dict) or JSON schema string.")

        if schema_obj is not None:
            response_format = build_json_schema_response_format("ziggart_output", schema_obj)
            if eff_enable_thinking:
                logging.warning(
                    "[Ziggart VLM] json_schema grammar constraint is active; forcing enable_thinking=False."
                )
                print(
                    "[Ziggart VLM] Warning: json_schema grammar constraint is active; forcing enable_thinking=False.",
                    flush=True,
                )
                eff_enable_thinking = False
            if eff_reasoning_effort != "auto":
                eff_reasoning_effort = "off"

        config = _resolve_vlm_node_config(
            model=model,
            mmproj=mmproj,
            model_path_override=model_path_override,
            mmproj_path_override=mmproj_path_override,
            context_size=context_size,
            gpu_layers=gpu_layers,
            threads=threads,
            flash_attention=flash_attention,
            mmproj_on_gpu=mmproj_on_gpu,
            vlm_config=vlm_config,
            allow_empty_mmproj=True,
            verbose_cli=bool(verbose_cli),
            extra_shards=extra_shards,
            n_cpu_moe=int(n_cpu_moe),
            override_tensors=override_tensors,
            speculative_mtp=bool(speculative_mtp),
        )
        is_text_only = (image is None) or (
            not config.mmproj_path
            and bool(getattr(config, "requires_explicit_mmproj", getattr(config, "uses_local_vram", True)))
        )
        if isinstance(prompt_bundle, dict):
            eff_system_prompt, eff_prompt = system_prompt, prompt
        else:
            eff_system_prompt, eff_prompt = _resolve_caption_prompts(
                caption_preset, verbosity, system_prompt, prompt
            )

        try:
            MODEL_MANAGER.load(config, bool(unload_comfy_models_before))
            maximum = 0 if max_image_dimension == "original" else int(max_image_dimension)
            answers: list[str] = []
            pass_results: dict[str, list[str]] = {
                "composition": [],
                "subject": [],
                "style": [],
            }
            pass_prompts = {
                "composition": (
                    "Analyze the visual composition only. Identify framing, camera angle, perspective, "
                    "subject placement, depth, balance, focal hierarchy, and lighting direction. Return "
                    "concise factual notes useful for reconstructing the image."
                ),
                "subject": (
                    "Analyze the subjects only. Describe identity or type, count, appearance, pose, "
                    "expression, clothing, materials, important objects, and spatial relationships. "
                    "Return concise factual notes useful for reconstructing the image."
                ),
                "style": (
                    "Analyze the visual style only. Describe medium, genre, rendering technique, palette, "
                    "contrast, texture, lens or photographic qualities, era, and aesthetic influences. "
                    "Return concise factual notes useful for reconstructing the image."
                ),
            }
            enabled_passes = {
                "composition": bool(analyze_composition),
                "subject": bool(analyze_subject),
                "style": bool(analyze_style),
            }
            fallback_specialist_system = (
                "You are a precise visual-analysis specialist. Do not invent unseen details."
            )

            def specialist_system_message():
                return eff_system_prompt.strip() or fallback_specialist_system

            def specialist_instruction(pass_name):
                custom_prompt = eff_prompt.strip()
                if not custom_prompt:
                    return pass_prompts[pass_name]
                return (
                    custom_prompt
                    + "\n\nThis is the separate "
                    + pass_name
                    + " analysis pass. Concentrate on "
                    + pass_name
                    + " while following the prompt above."
                )

            def frame_for(batch, index):
                if batch is None:
                    return None
                return batch[index] if len(batch) > 1 and index < len(batch) else batch[0]

            def visual_content(index, instruction):
                if is_text_only:
                    return instruction
                content = [{"type": "text", "text": instruction + "\n\nMain image:"}]
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": image_to_data_uri(image[index], maximum)},
                    }
                )
                crop = frame_for(detail_crop, index)
                if crop is not None:
                    content.append(
                        {
                            "type": "text",
                            "text": "High-resolution detail crop from the main image; use it to recover fine details:",
                        }
                    )
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": image_to_data_uri(crop, maximum)},
                        }
                    )
                reference = frame_for(reference_image, index)
                if reference is not None:
                    content.append(
                        {
                            "type": "text",
                            "text": "Secondary reference image; treat it as supporting context and do not confuse it with the main image:",
                        }
                    )
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": image_to_data_uri(reference, maximum)},
                        }
                    )
                return content

            def infer(messages, item_seed: int, *, use_response_format: bool = True):
                chat_kwargs: dict[str, Any] = {
                    "max_tokens": int(max_tokens),
                    "temperature": float(temperature),
                    "top_p": eff_top_p,
                    "top_k": eff_top_k,
                    "seed": item_seed,
                    "enable_thinking": eff_enable_thinking,
                    "response_format": response_format if use_response_format else None,
                    "min_p": eff_min_p,
                    "repeat_penalty": eff_repeat_penalty,
                    "presence_penalty": eff_presence_penalty,
                }
                if eff_reasoning_effort != "auto":
                    chat_kwargs["reasoning_effort"] = eff_reasoning_effort
                return MODEL_MANAGER.chat(messages, **chat_kwargs)

            first_visual_parts: list[dict[str, Any]] = []
            first_messages: list[dict[str, Any]] = []
            thumbnail_uri = ""
            source_rgb_0: np.ndarray | None = None
            if not is_text_only and len(image) > 0:
                try:
                    thumbnail_uri = image_to_thumbnail_uri(image[0], 384)
                except Exception:
                    thumbnail_uri = ""
                try:
                    source_rgb_0 = _tensor_to_uint8_rgb(image[0], max_dimension=2048)
                except Exception:
                    source_rgb_0 = None

            base_seed = int(seed)
            batch_count = 1 if is_text_only else len(image)
            for index in range(batch_count):
                item_seed = base_seed if base_seed < 0 else int((base_seed + index * 13) & 0x7FFFFFFF)
                notes = []
                for pass_name, enabled in enabled_passes.items():
                    if not enabled:
                        continue
                    specialist_messages = [
                        {
                            "role": "system",
                            "content": specialist_system_message(),
                        },
                        {
                            "role": "user",
                            "content": visual_content(
                                index, specialist_instruction(pass_name)
                            ),
                        },
                    ]
                    result = infer(specialist_messages, item_seed, use_response_format=False)
                    pass_results[pass_name].append(result)
                    notes.append(f"{pass_name.title()} analysis:\n{result}")

                final_instruction = eff_prompt
                if notes:
                    final_instruction += (
                        "\n\nSpecialist analysis notes are provided below. Use them as evidence, resolve any "
                        "conflicts against the images, and produce the requested final response.\n\n"
                        + "\n\n".join(notes)
                    )
                user_visual_content = visual_content(index, final_instruction)
                messages = []
                if eff_system_prompt.strip():
                    messages.append({"role": "system", "content": eff_system_prompt})
                messages.append({"role": "user", "content": user_visual_content})
                answer_text = infer(messages, item_seed, use_response_format=True)
                answers.append(answer_text)
                if index == 0:
                    if isinstance(user_visual_content, list):
                        first_visual_parts = [
                            copy.deepcopy(part)
                            for part in user_visual_content
                            if part.get("type") == "image_url" or (
                                part.get("type") == "text"
                                and part is not user_visual_content[0]
                            )
                        ]
                    else:
                        first_visual_parts = []
                    first_messages = copy.deepcopy(messages)

            separator = "\n\n---\n\n"
            joined_answer = separator.join(answers)
            first_answer = answers[0] if answers else ""
            session_messages = copy.deepcopy(first_messages)
            if session_messages:
                session_messages.append({"role": "assistant", "content": first_answer})
            vision_session = VisionChatSession(
                model_config=config,
                unload_comfy_models_before=bool(unload_comfy_models_before),
                system_prompt=str(eff_system_prompt or ""),
                initial_prompt=str(eff_prompt or ""),
                initial_answer=first_answer,
                visual_parts=first_visual_parts,
                messages=session_messages,
                thumbnail_uri=thumbnail_uri,
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                top_p=eff_top_p,
                top_k=eff_top_k,
                seed=int(seed),
                enable_thinking=eff_enable_thinking,
                source_image_rgb=source_rgb_0,
                min_p=eff_min_p,
                repeat_penalty=eff_repeat_penalty,
                presence_penalty=eff_presence_penalty,
                reasoning_effort=eff_reasoning_effort,
            )
            try:
                mgr_stats = getattr(MODEL_MANAGER, "last_stats", None)
                stats_dict = dict(mgr_stats) if isinstance(mgr_stats, dict) else {}
                record_manifest(
                    "ZiggartGGUFVisionPrompt",
                    prompt_id=str(prompt_id or ""),
                    texts=[joined_answer],
                    metrics={
                        "batch_count": batch_count,
                        "has_composition": bool(analyze_composition),
                        "has_subject": bool(analyze_subject),
                        "has_style": bool(analyze_style),
                        "model": getattr(config, "api_model", "")
                        or os.path.basename(getattr(config, "model_path", "") or ""),
                        **stats_dict,
                    },
                )
            except Exception:
                pass
            return (
                joined_answer,
                separator.join(pass_results["composition"]),
                separator.join(pass_results["subject"]),
                separator.join(pass_results["style"]),
                vision_session,
            )
        except EmbeddedLlamaError as exc:
            raise RuntimeError(f"GGUF Vision Prompt failed: {exc}") from exc
        finally:
            if free_vram_after:
                MODEL_MANAGER.unload()


class ZiggartGGUFVLMLoader:
    """Shared GGUF Vision-Language (or text-only GGUF LLM) model configuration node."""

    DESCRIPTION = (
        "Creates a reusable GGUF_VL_MODEL configuration shared across GGUF Vision Prompt, "
        "Batch Captioner, Detailers, and Wildcard Harmonizer (select [None (Text-Only LLM)] "
        "in mmproj for pure text models)."
    )
    CATEGORY = "Ziggart/LLM"
    FUNCTION = "create_config"
    RETURN_TYPES = ("GGUF_VL_MODEL",)
    RETURN_NAMES = ("vlm_config",)
    OUTPUT_TOOLTIPS = ("Shared GGUF VLM / LLM configuration object.",)

    @classmethod
    def INPUT_TYPES(cls):
        models, projectors = _gguf_files()
        draft_models = _gguf_draft_files()
        return {
            "required": {
                "model": (models, {"tooltip": "Language-model GGUF from models/LLM/GGUF."}),
                "mmproj": (
                    list(projectors) + [NO_MMPROJ_TEXT_ONLY],
                    {"tooltip": "Matching mmproj GGUF, or '[None (Text-Only LLM)]' for pure text models."},
                ),
                "context_size": ("INT", {"default": 8192, "min": 1024, "max": 262144, "step": 1024}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 999}),
                "threads": ("INT", {"default": max(1, (os.cpu_count() or 4) // 2), "min": 1, "max": 256}),
                "flash_attention": ("BOOLEAN", {"default": True}),
                "mmproj_on_gpu": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "model_path_override": ("STRING", {"default": ""}),
                "mmproj_path_override": ("STRING", {"default": ""}),
                "kv_cache_type": (
                    ["f16", "q8_0", "q4_0"],
                    {
                        "default": "f16",
                        "tooltip": "Quantize KV cache ('q8_0' or 'q4_0') to fit larger contexts inside 8-16 GB VRAM.",
                    },
                ),
                "n_batch": (
                    "INT",
                    {"default": 512, "min": 64, "max": 4096, "step": 64},
                ),
                "enable_prefix_cache": ("BOOLEAN", {"default": True}),
                "prefix_cache_mb": ("INT", {"default": 256, "min": 16, "max": 4096, "step": 32}),
                "backend": (
                    ["auto", "in_process_gguf", "llama_server"],
                    {
                        "default": "auto",
                        "tooltip": "auto: in-process llama-cpp-python with automatic fallback to local llama-server for newer architectures (e.g. Inkling-2-Mini).",
                    },
                ),
                "llama_server_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional path to llama-server.exe (leave empty to auto-detect in Ziggart-Nodes/bin/llama.cpp/ or PATH).",
                    },
                ),
                "auto_download_llama_server": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Automatically download the official llama.cpp Windows CUDA llama-server binary into bin/llama.cpp/ if needed for unsupported architectures.",
                    },
                ),
                "image_min_tokens": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 4096,
                        "step": 64,
                        "tooltip": "-1 = model default; set 1024 for higher Qwen-VL / Ornith grounding accuracy.",
                    },
                ),
                "verbose_cli": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Print live VLM lifecycle stages (load, reuse, generation, unload) and performance stats (tok/s, token counts, timings) to the ComfyUI console for all connected VLM nodes.",
                    },
                ),
                "request_timeout": (
                    "FLOAT",
                    {
                        "default": 300.0,
                        "min": 10.0,
                        "max": 3600.0,
                        "step": 10.0,
                        "tooltip": "Idle/startup timeout in seconds for managed llama-server requests (per-token idle timeout when streaming).",
                    },
                ),
                "extra_shards": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional comma- or newline-separated absolute paths to extra GGUF shards or engram tables (.gguf / .gguf_file) passed to llama-server via --shard / --ple.",
                    },
                ),
                "n_cpu_moe": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 256,
                        "tooltip": "Keep MoE expert weights of the first N layers in system RAM (--n-cpu-moe) to fit large MoE models like Qwen4-35B-A3B in 16-24 GB VRAM. 0 = disabled.",
                    },
                ),
                "override_tensors": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional llama-server -ot tensor buffer overrides (comma-separated pattern=buft, e.g. per_layer_token_embd=CPU).",
                    },
                ),
                "speculative_mtp": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Enable built-in MTP speculative decoding (--spec-type draft-mtp --spec-draft-n-max 2) for ~1.5x faster generation on Qwen4.",
                    },
                ),
                "draft_model": (
                    draft_models,
                    {
                        "default": NO_DRAFT_MODEL,
                        "tooltip": "Optional draft GGUF from models/LLM/GGUF for speculative decoding (--model-draft, e.g. dflash-Muse-Glimmer-1.5-30B-SpeedD3-Compact.gguf). Select '[None]' to disable.",
                    },
                ),
                "speculative_dflash": (
                    list(_VALID_SPECULATIVE_DFLASH_MODES),
                    {
                        "default": "off",
                        "tooltip": "Enable DFlash / DFlash2 speculative decoding (--spec-type draft-dflash / draft-dflash2) with draft_model on llama-server (ideal for Muse-Glimmer-1.5-30B).",
                    },
                ),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, draft_model=NO_DRAFT_MODEL):
        """Allow legacy empty string '' and allowed .gguf paths in addition to dropdown choices."""
        raw = str(draft_model or "").strip().strip('"').strip("'")
        if not raw or raw in (NO_DRAFT_MODEL, NO_MODEL):
            return True
        if "\x00" in raw:
            return "Draft model GGUF contains invalid null bytes."
        if raw in _gguf_draft_files():
            return True
        direct = Path(os.path.expanduser(raw))
        if direct.is_absolute():
            try:
                fp = _assert_allowed_gguf_path(direct.resolve(), "draft_model")
            except PermissionError:
                return "Draft model GGUF path is outside allowed LLM model directories."
            if fp.is_file() and fp.suffix.lower() == ".gguf":
                return True
            return "Draft model GGUF not found in allowed LLM model directories."
        if folder_paths is not None:
            full = folder_paths.get_full_path(MODEL_FOLDER, raw)
            if full:
                try:
                    _assert_allowed_gguf_path(Path(full).resolve(), "draft_model")
                    return True
                except PermissionError:
                    return "Draft model GGUF path is outside allowed LLM model directories."
        return "Draft model GGUF not found in allowed LLM model directories."

    def create_config(
        self,
        model: str,
        mmproj: str,
        context_size: int = 8192,
        gpu_layers: int = -1,
        threads: int = 4,
        flash_attention: bool = True,
        mmproj_on_gpu: bool = True,
        model_path_override: str = "",
        mmproj_path_override: str = "",
        kv_cache_type: str = "f16",
        n_batch: int = 512,
        enable_prefix_cache: bool = True,
        prefix_cache_mb: int = 256,
        backend: str = "auto",
        llama_server_path: str = "",
        auto_download_llama_server: bool = True,
        image_min_tokens: int = -1,
        verbose_cli: bool = False,
        request_timeout: float = 300.0,
        extra_shards: str = "",
        n_cpu_moe: int = 0,
        override_tensors: str = "",
        speculative_mtp: bool = False,
        draft_model: str = NO_DRAFT_MODEL,
        speculative_dflash: str | bool = "off",
    ) -> tuple[ModelConfig]:
        parsed_shards = _resolve_extra_shards(extra_shards)
        ot_clean = (override_tensors or "").strip()
        if ot_clean:
            validate_override_tensors(ot_clean)
        eff_dflash = _normalize_speculative_dflash(speculative_dflash)
        resolved_draft = _resolve_draft_model_gguf(draft_model)
        if eff_dflash != "off" and not resolved_draft:
            raise ValueError(
                f"speculative_dflash='{eff_dflash}' requires draft_model to be set."
            )
        if bool(speculative_mtp) and (eff_dflash != "off" or bool(resolved_draft)):
            raise ValueError(
                "speculative_mtp and draft_model / speculative_dflash are mutually exclusive. Enable only one speculative decoding mode."
            )
        eff_backend = str(backend or "auto")
        if parsed_shards and eff_backend == "in_process_gguf":
            raise ValueError(
                "extra_shards (--shard / --ple) is only supported by 'auto' or 'llama_server' backend, "
                "not 'in_process_gguf'."
            )
        if (resolved_draft or eff_dflash != "off") and eff_backend == "in_process_gguf":
            raise ValueError(
                "draft_model / speculative_dflash is only supported by 'auto' or 'llama_server' backend, "
                "not 'in_process_gguf'."
            )
        cleaned_server_path = (llama_server_path or "").strip()
        if cleaned_server_path:
            exe_names = (
                ("llama-server.exe", "llama-server")
                if os.name == "nt"
                else ("llama-server", "llama-server.exe")
            )
            try:
                validate_allowed_binary_path(
                    cleaned_server_path,
                    allowed_bin_dir=DEFAULT_LLAMA_SERVER_DIR,
                    operator_path=get_operator_binary_path("llama_server"),
                    exe_names=exe_names,
                )
            except PermissionError as exc:
                raise ValueError(
                    f"{exc} Place llama-server inside Ziggart-Nodes/bin/llama.cpp/ or configure "
                    "'llama_server_path' in ziggart_config.json (or ZIGGART_LLAMA_SERVER_PATH)."
                ) from exc
        model_path = _resolve_gguf(model, model_path_override, "model GGUF")
        model_path = _normalize_and_validate_split_gguf(model_path, parsed_shards)
        projector_path = _resolve_gguf(
            mmproj, mmproj_path_override, "mmproj GGUF", allow_empty=True
        )
        return (
            ModelConfig(
                model_path=model_path,
                mmproj_path=projector_path,
                context_size=int(context_size),
                gpu_layers=int(gpu_layers),
                threads=int(threads),
                flash_attention=bool(flash_attention),
                mmproj_on_gpu=bool(mmproj_on_gpu),
                enable_prefix_cache=bool(enable_prefix_cache),
                prefix_cache_mb=int(prefix_cache_mb),
                kv_cache_type=str(kv_cache_type or "f16"),
                n_batch=int(n_batch),
                backend=eff_backend,
                llama_server_path=cleaned_server_path,
                auto_download_llama_server=bool(auto_download_llama_server),
                image_min_tokens=int(image_min_tokens),
                verbose_cli=bool(verbose_cli),
                request_timeout=float(request_timeout),
                extra_shards=parsed_shards,
                n_cpu_moe=max(0, int(n_cpu_moe)),
                override_tensors=ot_clean,
                speculative_mtp=bool(speculative_mtp),
                draft_model_path=resolved_draft,
                speculative_dflash=eff_dflash,
            ),
        )


class ZiggartOpenAIVLMLoader:
    """OpenAI-compatible remote/local server configuration (llama-server, Ollama, LM Studio, vLLM)."""

    DESCRIPTION = (
        "Connects any Ziggart VLM / Detailer / Captioner node to a running OpenAI-compatible "
        "vision or text server (llama-server, Ollama, LM Studio, vLLM) without unloading ComfyUI diffusion models."
    )
    CATEGORY = "Ziggart/LLM"
    FUNCTION = "create_config"
    RETURN_TYPES = ("GGUF_VL_MODEL",)
    RETURN_NAMES = ("vlm_config",)
    OUTPUT_TOOLTIPS = ("Shared OpenAI-compatible VLM/LLM configuration object.",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_base_url": (
                    "STRING",
                    {
                        "default": "http://127.0.0.1:8080/v1",
                        "tooltip": "Base URL of the OpenAI-compatible server (e.g. http://127.0.0.1:8000/v1 for vLLM, http://127.0.0.1:8080/v1 for llama-server, http://127.0.0.1:11434/v1 for Ollama).",
                    },
                ),
                "model_name": (
                    "STRING",
                    {
                        "default": "local-vlm",
                        "tooltip": "Model identifier served by the endpoint (e.g. Qwen/Qwen3-VL-8B-Instruct, or 'auto' / blank to auto-detect from /v1/models).",
                    },
                ),
                "context_size": ("INT", {"default": 8192, "min": 1024, "max": 262144, "step": 1024}),
            },
            "optional": {
                "api_key": ("STRING", {"default": ""}),
                "request_timeout": ("FLOAT", {"default": 120.0, "min": 5.0, "max": 3600.0, "step": 5.0}),
                "verbose_cli": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Print live VLM request stages and performance stats (tok/s, token counts, timings) to the ComfyUI console for all connected VLM nodes.",
                    },
                ),
            },
        }

    def create_config(
        self,
        api_base_url: str = "http://127.0.0.1:8080/v1",
        model_name: str = "local-vlm",
        context_size: int = 8192,
        api_key: str = "",
        request_timeout: float = 120.0,
        verbose_cli: bool = False,
    ) -> tuple[ModelConfig]:
        cleaned_url = _validate_openai_base_url(api_base_url, error_cls=ValueError)
        cleaned_model = (model_name or "").strip()
        return (
            ModelConfig(
                backend="openai_compatible",
                api_base_url=cleaned_url,
                api_key=(api_key or "").strip(),
                api_model=cleaned_model,
                context_size=int(context_size),
                request_timeout=float(request_timeout),
                verbose_cli=bool(verbose_cli),
            ),
        )


def _strip_json_fences(text: str) -> str:
    cleaned = strip_thinking_tags(text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _format_diff_items(label: str, value: Any) -> str | None:
    if isinstance(value, list):
        items = [str(item).strip() for item in value if str(item).strip()]
        if items:
            return f"{label}: " + "; ".join(items)
        return None
    text = str(value).strip() if value is not None else ""
    return f"{label}: {text}" if text else None


def _parse_revision_response(raw_text: str, fallback_prompt: str) -> tuple[str, str, float]:
    """Parse structured JSON revision output from the VLM with a safe text fallback."""
    cleaned = _strip_json_fences(raw_text)
    payload: dict[str, Any] | None = None

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            candidate = json.loads(cleaned[start : end + 1])
            if isinstance(candidate, dict):
                payload = candidate
        except json.JSONDecodeError:
            payload = None

    if payload is None:
        revised = cleaned or fallback_prompt
        return revised, "Raw VLM response (non-JSON fallback).", 5.0

    try:
        score = float(payload.get("fidelity_score", 5.0))
    except (TypeError, ValueError):
        score = 5.0
    score = max(1.0, min(10.0, score))

    raw_revised = payload.get("revised_prompt")
    revised = (str(raw_revised) if raw_revised is not None else "").strip() or fallback_prompt

    report_parts = [
        f"Fidelity score: {score:.1f}/10.0",
        _format_diff_items("Missing or wrong", payload.get("missing_or_wrong")),
        _format_diff_items("Hallucinated elements", payload.get("hallucinated_elements")),
        _format_diff_items("Notes", payload.get("notes") or payload.get("summary")),
    ]
    diff_report = "\n".join(part for part in report_parts if part)
    return revised, diff_report, score


class ZiggartGGUFVisionPromptReviser:
    """Compare original and generated images against the current prompt and output a corrected prompt."""

    DESCRIPTION = (
        "Compares an original target image against a generated image and the prompt used to create it, "
        "diagnoses visual discrepancies, and produces a revised prompt for iterative refinement loops."
    )
    CATEGORY = "Ziggart/LLM"
    FUNCTION = "revise"
    RETURN_TYPES = ("STRING", "STRING", "FLOAT", "BOOLEAN")
    RETURN_NAMES = ("revised_prompt", "diff_report", "fidelity_score", "needs_revision")
    OUTPUT_TOOLTIPS = (
        "Corrected prompt ready for the next generation pass.",
        "Structured diff report listing missing, wrong, and hallucinated elements.",
        "Estimated visual fidelity score (1.0-10.0) of generated_image vs original_image.",
        "True when fidelity_score is below fidelity_threshold.",
    )

    FOCUS_INSTRUCTIONS = {
        "all": "all visual aspects: subject identity, pose, clothing, objects, composition, background, colors, lighting, and artistic style",
        "subject_and_details": "subject identity, facial features, accessories, clothing details, and key objects",
        "composition_and_pose": "framing, camera angle, spatial layout, body pose, gaze direction, and proportions",
        "style_and_lighting": "medium, rendering technique, lighting direction, contrast, mood, and texture",
        "colors_and_background": "color palette, materials, environment, and background elements",
    }

    MODE_INSTRUCTIONS = {
        "surgical_edit": (
            "Keep accurate parts and effective phrasing from current_prompt; surgically fix, replace, "
            "or add only what diverges from the original target image, and remove hallucinated elements."
        ),
        "full_rewrite": (
            "Rewrite the prompt cleanly from scratch so it faithfully reproduces the original target image "
            "while correcting every discrepancy observed in the generated image."
        ),
    }

    @classmethod
    def INPUT_TYPES(cls):
        models, projectors = _gguf_files()
        draft_models = _gguf_draft_files()
        return {
            "required": {
                "original_image": ("IMAGE", {"tooltip": "Target reference image to match."}),
                "generated_image": ("IMAGE", {"tooltip": "Image generated from current_prompt."}),
                "current_prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Prompt used to generate generated_image.",
                    },
                ),
                "model": (models, {"tooltip": "Language-model GGUF from models/LLM/GGUF."}),
                "mmproj": (projectors, {"tooltip": "Matching mmproj GGUF from models/LLM/GGUF."}),
                "free_vram_after": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Close the embedded LLM and mmproj after inference to release VRAM.",
                    },
                ),
                "enable_thinking": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Enable internal thinking mode before producing the final JSON.",
                    },
                ),
            },
            "optional": {
                "revision_mode": (
                    ["surgical_edit", "full_rewrite"],
                    {
                        "default": "surgical_edit",
                        "tooltip": "surgical_edit preserves accurate parts of current_prompt; full_rewrite rewrites cleanly.",
                    },
                ),
                "revision_focus": (
                    list(cls.FOCUS_INSTRUCTIONS.keys()),
                    {
                        "default": "all",
                        "tooltip": "Visual aspect to prioritize when auditing discrepancies.",
                    },
                ),
                "fidelity_threshold": (
                    "FLOAT",
                    {
                        "default": 8.5,
                        "min": 1.0,
                        "max": 10.0,
                        "step": 0.5,
                        "tooltip": "If fidelity_score is below this threshold, needs_revision is True.",
                    },
                ),
                "previous_diff_notes": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional diff notes from prior iterations to avoid repeating or oscillating edits.",
                    },
                ),
                "custom_instruction": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional extra instruction for the prompt reviser.",
                    },
                ),
                "max_image_dimension": (
                    ["original", "512", "768", "1024", "1536", "2048", "3072", "4096"],
                    {
                        "default": "2048",
                        "tooltip": "Downscale each image so its longest side is at most this size.",
                    },
                ),
                "max_tokens": ("INT", {"default": 1024, "min": 1, "max": 32768}),
                "temperature": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "-1.0 = default (0.9).",
                    },
                ),
                "top_k": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 1000,
                        "tooltip": "-1 = default (40); 0 = disabled.",
                    },
                ),
                "seed": ("INT", {"default": -1, "min": -1, "max": 0x7FFFFFFF}),
                "context_size": ("INT", {"default": 8192, "min": 2048, "max": 262144, "step": 1024}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 999}),
                "threads": ("INT", {"default": max(1, (os.cpu_count() or 4) // 2), "min": 1, "max": 256}),
                "flash_attention": ("BOOLEAN", {"default": True}),
                "mmproj_on_gpu": ("BOOLEAN", {"default": True}),
                "unload_comfy_models_before": ("BOOLEAN", {"default": True}),
                "model_path_override": ("STRING", {"default": ""}),
                "mmproj_path_override": ("STRING", {"default": ""}),
                "vlm_config": ("GGUF_VL_MODEL",),
            },
            "hidden": {
                "prompt_id": "PROMPT_ID",
            },
        }

    @classmethod
    def IS_CHANGED(cls, seed: int = -1, **kwargs: Any) -> Any:
        if int(seed) < 0:
            return float("nan")
        return None

    def revise(
        self,
        original_image,
        generated_image,
        current_prompt,
        model,
        mmproj,
        free_vram_after,
        enable_thinking,
        revision_mode="surgical_edit",
        revision_focus="all",
        fidelity_threshold=8.5,
        previous_diff_notes="",
        custom_instruction="",
        max_image_dimension="2048",
        max_tokens=1024,
        temperature=0.15,
        top_p=0.9,
        top_k=40,
        seed=-1,
        context_size=8192,
        gpu_layers=-1,
        threads=4,
        flash_attention=True,
        mmproj_on_gpu=True,
        unload_comfy_models_before=True,
        model_path_override="",
        mmproj_path_override="",
        vlm_config=None,
        prompt_id="",
    ):
        config = _resolve_vlm_node_config(
            model=model,
            mmproj=mmproj,
            model_path_override=model_path_override,
            mmproj_path_override=mmproj_path_override,
            context_size=context_size,
            gpu_layers=gpu_layers,
            threads=threads,
            flash_attention=flash_attention,
            mmproj_on_gpu=mmproj_on_gpu,
            vlm_config=vlm_config,
        )

        system_prompt = (
            "You are an expert image-generation prompt auditor and reviser. "
            "You will receive two images: (1) the TARGET ORIGINAL IMAGE and (2) the GENERATED IMAGE "
            "produced from the current prompt. Compare them carefully, diagnose every mismatch, "
            "and return ONLY a valid JSON object with keys: "
            '"fidelity_score" (float 1.0 to 10.0), '
            '"missing_or_wrong" (array of concise strings), '
            '"hallucinated_elements" (array of concise strings), '
            '"notes" (concise string), and '
            '"revised_prompt" (string containing only the ready-to-use image-generation prompt).'
        )

        focus_desc = self.FOCUS_INSTRUCTIONS.get(revision_focus, self.FOCUS_INSTRUCTIONS["all"])
        mode_desc = self.MODE_INSTRUCTIONS.get(revision_mode, self.MODE_INSTRUCTIONS["surgical_edit"])
        response_schema = build_json_schema_response_format(
            "vision_prompt_revision",
            {
                "type": "object",
                "properties": {
                    "fidelity_score": {"type": "number"},
                    "missing_or_wrong": {"type": "array", "items": {"type": "string"}},
                    "hallucinated_elements": {"type": "array", "items": {"type": "string"}},
                    "notes": {"type": "string"},
                    "revised_prompt": {"type": "string"},
                },
                "required": [
                    "fidelity_score",
                    "missing_or_wrong",
                    "hallucinated_elements",
                    "notes",
                    "revised_prompt",
                ],
            },
        )

        def frame_for(batch, index):
            return batch[index] if len(batch) > 1 and index < len(batch) else batch[0]

        try:
            MODEL_MANAGER.load(config, bool(unload_comfy_models_before))
            maximum = 0 if max_image_dimension == "original" else int(max_image_dimension)
            count = max(len(original_image), len(generated_image))
            revised_prompts: list[str] = []
            diff_reports: list[str] = []
            scores: list[float] = []

            for index in range(count):
                orig_uri = image_to_data_uri(frame_for(original_image, index), maximum)
                gen_uri = image_to_data_uri(frame_for(generated_image, index), maximum)

                instruction_lines = [
                    f"Revision focus: {focus_desc}.",
                    f"Editing strategy: {mode_desc}",
                    f"\nCurrent prompt:\n{current_prompt.strip() or '(empty)'}",
                ]
                if previous_diff_notes.strip():
                    instruction_lines.append(
                        f"\nPrevious iteration notes (avoid oscillating on resolved items):\n{previous_diff_notes.strip()}"
                    )
                if custom_instruction.strip():
                    instruction_lines.append(f"\nAdditional user instruction:\n{custom_instruction.strip()}")

                messages = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "\n".join(instruction_lines) + "\n\nImage 1 — TARGET ORIGINAL IMAGE:"},
                            {"type": "image_url", "image_url": {"url": orig_uri}},
                            {"type": "text", "text": "Image 2 — GENERATED IMAGE (from current prompt):"},
                            {"type": "image_url", "image_url": {"url": gen_uri}},
                        ],
                    },
                ]
                item_seed = int(seed) if int(seed) < 0 else int((int(seed) + index * 13) & 0x7FFFFFFF)
                eff_top_p = 0.9 if float(top_p) < 0.0 else float(top_p)
                eff_top_k = 40 if int(top_k) < 0 else int(top_k)
                eff_thinking = bool(enable_thinking)
                eff_response_format = None if eff_thinking else response_schema
                raw = MODEL_MANAGER.chat(
                    messages,
                    max_tokens=int(max_tokens),
                    temperature=float(temperature),
                    top_p=eff_top_p,
                    top_k=eff_top_k,
                    seed=item_seed,
                    enable_thinking=eff_thinking,
                    response_format=eff_response_format,
                )
                revised, diff_report, score = _parse_revision_response(raw, current_prompt)
                revised_prompts.append(revised)
                diff_reports.append(diff_report)
                scores.append(score)

            separator = "\n\n---\n\n"
            joined_revised = separator.join(revised_prompts)
            joined_diff = separator.join(diff_reports)
            avg_score = round(sum(scores) / len(scores), 2) if scores else 5.0
            needs_revision = any(s < float(fidelity_threshold) for s in scores)
            try:
                record_manifest(
                    "ZiggartGGUFVisionPromptReviser",
                    prompt_id=str(prompt_id or ""),
                    texts=[joined_revised],
                    metrics={
                        "fidelity_score": float(avg_score),
                        "needs_revision": bool(needs_revision),
                        "count": count,
                        "revision_mode": str(revision_mode),
                        "revision_focus": str(revision_focus),
                        "diff_report": joined_diff,
                    },
                )
            except Exception:
                pass
            return (
                joined_revised,
                joined_diff,
                float(avg_score),
                bool(needs_revision),
            )
        except EmbeddedLlamaError as exc:
            raise RuntimeError(f"GGUF Vision Prompt Reviser failed: {exc}") from exc
        finally:
            if free_vram_after:
                MODEL_MANAGER.unload()


class ZiggartPromptRevisionGate:
    """Selects between current and revised prompt based on needs_revision and accumulates diff notes."""

    DESCRIPTION = (
        "Utility gate for iterative prompt revision loops: outputs revised_prompt while needs_revision is True "
        "(or keeps current_prompt once converged) and appends latest_diff_report to previous_notes."
    )
    CATEGORY = "Ziggart/LLM"
    FUNCTION = "select"
    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = ("active_prompt", "accumulated_notes", "continue_revision")
    OUTPUT_TOOLTIPS = (
        "Selected prompt: revised_prompt when needs_revision is True (or force_use_revised), else current_prompt.",
        "Cumulative diff notes combining previous_notes and latest_diff_report for the next iteration.",
        "Pass-through boolean indicating whether another revision pass is recommended.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "current_prompt": ("STRING", {"default": "", "multiline": True}),
                "revised_prompt": ("STRING", {"default": "", "multiline": True}),
                "needs_revision": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "latest_diff_report": ("STRING", {"default": "", "multiline": True}),
                "previous_notes": ("STRING", {"default": "", "multiline": True}),
                "iteration_label": ("STRING", {"default": ""}),
                "force_use_revised": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Always output revised_prompt even when needs_revision is False.",
                    },
                ),
            },
        }

    def select(
        self,
        current_prompt: str,
        revised_prompt: str,
        needs_revision: bool,
        latest_diff_report: str = "",
        previous_notes: str = "",
        iteration_label: str = "",
        force_use_revised: bool = False,
    ) -> tuple[str, str, bool]:
        use_revised = bool(needs_revision) or bool(force_use_revised)
        active_prompt = revised_prompt if (use_revised and revised_prompt.strip()) else current_prompt

        notes_chunks: list[str] = []
        if previous_notes.strip():
            notes_chunks.append(previous_notes.strip())
        if latest_diff_report.strip():
            label = iteration_label.strip()
            entry = f"[{label}]\n{latest_diff_report.strip()}" if label else latest_diff_report.strip()
            notes_chunks.append(entry)

        accumulated_notes = "\n\n".join(notes_chunks)
        return (active_prompt, accumulated_notes, bool(needs_revision))


# ---------------------------------------------------------------------------
# Interactive Vision Prompt Review & Multi-Turn Chat Gate
# ---------------------------------------------------------------------------

_VISION_CHAT_LOCK = threading.RLock()
_VISION_CHAT_SESSIONS: dict[str, "_ActiveVisionChatSession"] = {}
_LAST_VISION_CHAT_STATES: dict[str, dict[str, Any]] = {}
_MAX_LAST_VISION_CHAT_STATES = 32


def _store_last_vision_chat_state(nid: str, state: dict[str, Any]) -> None:
    """Stores a bounded cache of completed vision chat states (caller holds _VISION_CHAT_LOCK)."""
    if nid in _LAST_VISION_CHAT_STATES:
        _LAST_VISION_CHAT_STATES.pop(nid, None)
    _LAST_VISION_CHAT_STATES[nid] = copy.deepcopy(state)
    while len(_LAST_VISION_CHAT_STATES) > _MAX_LAST_VISION_CHAT_STATES:
        oldest_key = next(iter(_LAST_VISION_CHAT_STATES))
        _LAST_VISION_CHAT_STATES.pop(oldest_key, None)


def _check_comfy_interrupt() -> None:
    """Checks whether ComfyUI's Cancel/Interrupt button was pressed."""
    try:
        import comfy.model_management as model_management

        model_management.throw_exception_if_processing_interrupted()
    except ImportError:
        pass


def _raise_comfy_interrupt(reason: str = "Vision prompt review cancelled by user.") -> None:
    """Raises ComfyUI's InterruptProcessingException (or RuntimeError outside ComfyUI)."""
    try:
        import comfy.model_management as model_management

        exc_cls = getattr(model_management, "InterruptProcessingException", None)
        if exc_cls is not None:
            raise exc_cls(reason)
    except ImportError:
        pass
    raise RuntimeError(reason)


def _send_vision_chat_state(payload: dict[str, Any]) -> None:
    """Pushes the live interactive Vision Review & Chat state to the ComfyUI frontend."""
    if PromptServer is not None and getattr(PromptServer, "instance", None) is not None:
        try:
            PromptServer.instance.send_sync("ziggart-vision-chat-state", payload)
        except Exception:
            pass


def _send_vision_chat_delta(payload: dict[str, Any]) -> None:
    """Pushes live token-streaming deltas to the ComfyUI frontend."""
    if PromptServer is not None and getattr(PromptServer, "instance", None) is not None:
        try:
            PromptServer.instance.send_sync("ziggart-vision-chat-delta", payload)
        except Exception:
            pass


def _build_focus_crop_part(source_image_rgb: Any, focus_box: Any) -> list[dict[str, Any]]:
    """
    Crops a normalized [x0, y0, x1, y1] region (0..1) from source_image_rgb with 10% padding
    and returns multimodal message parts for region-pinned inspection.
    """
    if source_image_rgb is None or not isinstance(focus_box, (list, tuple)) or len(focus_box) != 4:
        return []
    try:
        arr = np.asarray(source_image_rgb)
        if arr.ndim != 3 or arr.shape[0] < 2 or arr.shape[1] < 2:
            return []
        h, w = int(arr.shape[0]), int(arr.shape[1])
        x0, y0, x1, y1 = [float(v) for v in focus_box]
        nx0, nx1 = max(0.0, min(x0, x1)), min(1.0, max(x0, x1))
        ny0, ny1 = max(0.0, min(y0, y1)), min(1.0, max(y0, y1))
        if (nx1 - nx0) < 0.01 or (ny1 - ny0) < 0.01:
            return []
        pad_x = (nx1 - nx0) * 0.10
        pad_y = (ny1 - ny0) * 0.10
        px0 = max(0, int(math.floor((nx0 - pad_x) * w)))
        py0 = max(0, int(math.floor((ny0 - pad_y) * h)))
        px1 = min(w, int(math.ceil((nx1 + pad_x) * w)))
        py1 = min(h, int(math.ceil((ny1 + pad_y) * h)))
        if px1 <= px0 or py1 <= py0:
            return []
        crop_pil = Image.fromarray(arr[py0:py1, px0:px1, :3].astype(np.uint8))
        if max(crop_pil.size) > 1024:
            scale = 1024.0 / max(crop_pil.size)
            crop_pil = crop_pil.resize(
                (max(1, round(crop_pil.width * scale)), max(1, round(crop_pil.height * scale))),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        crop_pil.save(buf, format="PNG", optimize=True)
        uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        return [
            {
                "type": "text",
                "text": (
                    f"User-selected focus region crop (normalized box [{nx0:.2f}, {ny0:.2f}, {nx1:.2f}, {ny1:.2f}]). "
                    "Inspect this zoomed-in region carefully:"
                ),
            },
            {"type": "image_url", "image_url": {"url": uri}},
        ]
    except Exception:
        return []


def _estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += max(1, len(content) // 3)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    total += max(1, len(str(part.get("text", ""))) // 3)
                elif part.get("type") == "image_url":
                    total += 768
    return total


def _trim_messages_to_budget(
    messages: list[dict[str, Any]],
    context_size: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """
    Keeps system prompt + initial assistant/user turns + most recent follow-up turns
    within the model's context budget so multi-turn chats never overflow n_ctx.
    """
    budget = max(512, int(context_size) - max(64, int(max_tokens)) - 256)
    trimmed = copy.deepcopy(messages)
    anchor = 0
    while anchor < len(trimmed) and trimmed[anchor].get("role") == "system":
        anchor += 1
    while anchor < len(trimmed) and trimmed[anchor].get("role") == "assistant":
        anchor += 1
    if anchor < len(trimmed) and trimmed[anchor].get("role") == "user":
        anchor += 1
    while anchor < len(trimmed) and trimmed[anchor].get("role") == "assistant":
        anchor += 1
    while _estimate_messages_tokens(trimmed) > budget and len(trimmed) > anchor + 2:
        # Remove oldest post-initial turn (prefer removing user+assistant pair)
        del trimmed[anchor]
        if anchor < len(trimmed) and trimmed[anchor].get("role") == "assistant" and len(trimmed) > anchor + 1:
            del trimmed[anchor]
    return trimmed


def _build_visual_parts_from_tensors(
    image: Any,
    detail_crop: Any = None,
    reference_image: Any = None,
    max_dimension: int = 2048,
) -> tuple[list[dict[str, Any]], str]:
    """Converts ComfyUI image tensors into reusable multimodal content parts + UI thumbnail."""
    parts: list[dict[str, Any]] = []
    thumbnail_uri = ""
    if image is not None and len(image) > 0:
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": image_to_data_uri(image[0], max_dimension)},
            }
        )
        try:
            thumbnail_uri = image_to_thumbnail_uri(image[0], 384)
        except Exception:
            thumbnail_uri = ""
    if detail_crop is not None and len(detail_crop) > 0:
        parts.append(
            {
                "type": "text",
                "text": "High-resolution detail crop from the main image; use it to recover fine details:",
            }
        )
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": image_to_data_uri(detail_crop[0], max_dimension)},
            }
        )
    if reference_image is not None and len(reference_image) > 0:
        parts.append(
            {
                "type": "text",
                "text": "Secondary reference image; treat it as supporting context and do not confuse it with the main image:",
            }
        )
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": image_to_data_uri(reference_image[0], max_dimension)},
            }
        )
    return parts, thumbnail_uri


class _ActiveVisionChatSession:
    """Holds live thread-safe state for a paused GGUF Vision Prompt Review & Chat node."""

    def __init__(
        self,
        *,
        node_id: str,
        initial_prompt: str,
        llm_messages: list[dict[str, Any]],
        visual_parts: list[dict[str, Any]],
        system_prompt: str,
        thumbnail_uri: str,
        can_reply: bool,
        source_image_rgb: Any = None,
        chat_mode: str = "prompt_review",
    ) -> None:
        self.node_id = str(node_id)
        self.session_token = uuid.uuid4().hex
        self.action_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self.stop_event = threading.Event()
        self.lock = threading.RLock()
        self.chat_mode: str = (
            "free_chat" if str(chat_mode or "").strip().lower() == "free_chat" else "prompt_review"
        )
        self.status: str = "waiting"
        self.error_message: str = ""
        self.initial_prompt_value: str = initial_prompt
        self.current_prompt: str = initial_prompt
        init_note = "Initial response" if self.chat_mode == "free_chat" else "Initial vision output"
        empty_placeholder = (
            "(empty initial response)" if self.chat_mode == "free_chat" else "(empty initial prompt)"
        )
        self.versions: list[dict[str, Any]] = [
            {
                "version": 1,
                "prompt": initial_prompt,
                "source": "initial",
                "note": init_note,
            }
        ]
        self.active_version_index: int = 0
        self.chat_log: list[dict[str, Any]] = [
            {
                "role": "assistant",
                "mode": "initial",
                "content": initial_prompt or empty_placeholder,
                "version": 1,
            }
        ]
        self.llm_messages: list[dict[str, Any]] = copy.deepcopy(llm_messages)
        self.initial_llm_messages: list[dict[str, Any]] = copy.deepcopy(llm_messages)
        self.visual_parts: list[dict[str, Any]] = copy.deepcopy(visual_parts)
        self.system_prompt: str = system_prompt
        self.thumbnail_uri: str = thumbnail_uri
        self.can_reply: bool = bool(can_reply)
        self.source_image_rgb: Any = source_image_rgb
        self.turn_count: int = 0
        self.state_rev: int = 0

    def reset_context(self) -> None:
        """Prunes prior follow-up turns back to the initial context + current active text."""
        with self.lock:
            base_msgs = copy.deepcopy(self.initial_llm_messages)
            if base_msgs and base_msgs[-1].get("role") == "assistant":
                base_msgs[-1]["content"] = self.current_prompt
            elif self.current_prompt or self.chat_mode != "free_chat":
                base_msgs.append({"role": "assistant", "content": self.current_prompt})
            self.llm_messages = base_msgs
            self.error_message = ""
            ver = int(self.versions[self.active_version_index]["version"]) if self.versions else 1
            origin_desc = "original image" if self.visual_parts else "initial context"
            item_desc = "active response" if self.chat_mode == "free_chat" else "active prompt"
            self.chat_log.append(
                {
                    "role": "system",
                    "mode": "undo",
                    "content": f"Reset conversation context to v{ver} (kept {origin_desc} + {item_desc}).",
                    "version": ver,
                }
            )
            self.state_rev += 1

    def record_prompt_version(self, prompt_text: str, source: str, note: str) -> int:
        """Records a new prompt version when text changed and returns the active 1-based version number."""
        with self.lock:
            cleaned = str(prompt_text)
            if cleaned == self.current_prompt and self.versions:
                return int(self.versions[self.active_version_index]["version"])
            next_ver = len(self.versions) + 1
            self.versions.append(
                {
                    "version": next_ver,
                    "prompt": cleaned,
                    "source": source,
                    "note": note,
                }
            )
            self.active_version_index = len(self.versions) - 1
            self.current_prompt = cleaned
            self.state_rev += 1
            return next_ver

    def undo(self) -> bool:
        with self.lock:
            if self.active_version_index <= 0:
                return False
            self.active_version_index -= 1
            target = self.versions[self.active_version_index]
            self.current_prompt = target["prompt"]
            self.error_message = ""
            self.chat_log.append(
                {
                    "role": "system",
                    "mode": "undo",
                    "content": f"Reverted to v{target['version']} ({target['note']}).",
                    "version": target["version"],
                }
            )
            self.state_rev += 1
            return True

    def restore_version(self, version_index: int) -> bool:
        with self.lock:
            idx = int(version_index)
            if idx < 0 or idx >= len(self.versions):
                return False
            if idx == self.active_version_index:
                return True
            self.active_version_index = idx
            target = self.versions[idx]
            self.current_prompt = target["prompt"]
            self.error_message = ""
            self.chat_log.append(
                {
                    "role": "system",
                    "mode": "undo",
                    "content": f"Switched to v{target['version']} ({target['note']}).",
                    "version": target["version"],
                }
            )
            self.state_rev += 1
            return True

    def format_transcript(self) -> str:
        with self.lock:
            lines: list[str] = []
            for entry in self.chat_log:
                role = entry.get("role", "system").upper()
                mode = entry.get("mode", "")
                ver = entry.get("version")
                tag = f"[{role}"
                if mode:
                    tag += f" · {mode}"
                if ver is not None:
                    tag += f" · v{ver}"
                tag += "]"
                lines.append(f"{tag}\n{entry.get('content', '')}")
            return "\n\n".join(lines)

    def to_client_state(self, include_token: bool = True) -> dict[str, Any]:
        with self.lock:
            return {
                "node_id": self.node_id,
                "session_token": self.session_token if include_token else "",
                "status": self.status,
                "error": self.error_message,
                "current_prompt": self.current_prompt,
                "active_version_index": self.active_version_index,
                "active_version": int(self.versions[self.active_version_index]["version"])
                if self.versions
                else 1,
                "version_count": len(self.versions),
                "can_undo": self.active_version_index > 0,
                "versions": [
                    {
                        "index": idx,
                        "version": int(v["version"]),
                        "source": v["source"],
                        "note": v["note"],
                        "prompt": v["prompt"],
                    }
                    for idx, v in enumerate(self.versions)
                ],
                "chat_log": copy.deepcopy(self.chat_log),
                "thumbnail_uri": self.thumbnail_uri,
                "can_reply": self.can_reply,
                "has_source_image": self.source_image_rgb is not None,
                "chat_mode": self.chat_mode,
                "turn_count": self.turn_count,
                "state_rev": self.state_rev,
            }


def get_vision_chat_state(node_id: Any, include_token: bool = True) -> dict[str, Any]:
    """Returns the current (or most recent) UI state for a Vision Prompt Review & Chat node."""
    nid = str(node_id or "").strip()
    with _VISION_CHAT_LOCK:
        session = _VISION_CHAT_SESSIONS.get(nid)
        if session is not None:
            return session.to_client_state(include_token=include_token)
        last = _LAST_VISION_CHAT_STATES.get(nid)
        if last is not None:
            state = copy.deepcopy(last)
            if not include_token:
                state["session_token"] = ""
            return state
    return {
        "node_id": nid,
        "session_token": "",
        "status": "idle",
        "error": "",
        "current_prompt": "",
        "active_version_index": 0,
        "active_version": 0,
        "version_count": 0,
        "can_undo": False,
        "versions": [],
        "chat_log": [],
        "thumbnail_uri": "",
        "can_reply": False,
        "has_source_image": False,
        "chat_mode": "prompt_review",
        "turn_count": 0,
        "state_rev": 0,
    }


def submit_vision_chat_action(
    node_id: Any,
    action: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Applies an interactive UI action to a paused ZiggartGGUFVisionPromptChatGate node.
    Actions: 'refine', 'discuss', 'update_prompt', 'undo', 'restore_version', 'continue', 'cancel'.
    """
    nid = str(node_id or "").strip()
    act = str(action or "").strip().lower()
    data = dict(payload or {})

    with _VISION_CHAT_LOCK:
        session = _VISION_CHAT_SESSIONS.get(nid)

    if session is None:
        return {
            "ok": False,
            "error": "No active paused review session for this node. Queue the workflow first.",
            "state": get_vision_chat_state(nid),
        }

    req_token = str(data.get("session_token", "") or "").strip()
    if not req_token or not hmac.compare_digest(req_token, session.session_token):
        return {
            "ok": False,
            "error": "Invalid or missing session token; syncing latest state.",
            "state": session.to_client_state(include_token=False),
        }

    with session.lock:
        if act in ("update_prompt", "undo", "restore_version", "reset_context"):
            if session.status != "waiting":
                return {
                    "ok": False,
                    "error": "Cannot modify prompt while VLM is thinking.",
                    "state": session.to_client_state(),
                }
            if act == "update_prompt":
                new_prompt = str(data.get("prompt", ""))
                prev_err = session.error_message
                session.record_prompt_version(new_prompt, source="manual_edit", note="Manual edit")
                session.error_message = ""
                if prev_err:
                    session.state_rev += 1
            elif act == "undo":
                if not session.undo():
                    return {
                        "ok": False,
                        "error": "Already at the earliest prompt version.",
                        "state": session.to_client_state(),
                    }
            elif act == "restore_version":
                raw_idx = data.get("version_index", 0)
                if not session.restore_version(int(raw_idx)):
                    return {
                        "ok": False,
                        "error": "Invalid version index.",
                        "state": session.to_client_state(),
                    }
            elif act == "reset_context":
                session.reset_context()
            state = session.to_client_state()
            _send_vision_chat_state(state)
            return {"ok": True, "state": state}

        if act == "stop":
            if session.status != "thinking":
                return {
                    "ok": False,
                    "error": "No active VLM generation to stop.",
                    "state": session.to_client_state(),
                }
            session.stop_event.set()
            return {"ok": True, "state": session.to_client_state()}

        if act in ("refine", "discuss", "chat"):
            effective_act = "refine" if act == "chat" else act
            if session.status != "waiting":
                return {
                    "ok": False,
                    "error": "VLM is currently generating a reply. Please wait.",
                    "state": session.to_client_state(),
                }
            if not session.can_reply:
                return {
                    "ok": False,
                    "error": (
                        "No VLM session or model configured. Connect vision_session from GGUF Vision Prompt "
                        "or Ziggart Magnitude Chat & Vision (or provide vlm_config / model + mmproj) to enable replies."
                    ),
                    "state": session.to_client_state(),
                }
            message = str(data.get("message", "") or "").strip()
            if not message:
                return {
                    "ok": False,
                    "error": "Please enter a reply or question first.",
                    "state": session.to_client_state(),
                }
            session.stop_event.clear()
            session.status = "thinking"
            session.error_message = ""
            session.state_rev += 1
            state = session.to_client_state()
            _send_vision_chat_state(state)
            session.action_queue.put(
                {
                    "action": effective_act,
                    "message": message,
                    "prompt": data.get("prompt"),
                    "focus_box": data.get("focus_box"),
                }
            )
            return {"ok": True, "state": state}

        if act == "continue":
            if session.status not in ("waiting", "thinking"):
                return {
                    "ok": False,
                    "error": "Session is no longer active.",
                    "state": session.to_client_state(),
                }
            if session.status == "thinking":
                return {
                    "ok": False,
                    "error": "Please wait for the current VLM reply to finish before continuing.",
                    "state": session.to_client_state(),
                }
            session.action_queue.put(
                {
                    "action": "continue",
                    "prompt": data.get("prompt"),
                }
            )
            return {"ok": True, "state": session.to_client_state()}

        if act == "cancel":
            session.stop_event.set()
            session.action_queue.put({"action": "cancel"})
            return {"ok": True, "state": session.to_client_state()}

    return {
        "ok": False,
        "error": f"Unknown action: {act}",
        "state": session.to_client_state(),
    }


class ZiggartGGUFVisionPromptChatGate:
    """
    Interactive human-in-the-loop gate placed after GGUF Vision Prompt.
    Pauses workflow execution so the user can read the output prompt, ask/discuss details with the VLM,
    iteratively refine the prompt over unlimited turns, manually edit or undo versions, and then continue.
    """

    DESCRIPTION = (
        "Pauses workflow execution after GGUF Vision Prompt or Ziggart Magnitude Chat & Vision so you can "
        "inspect the generated output, discuss details ('Ask / Discuss'), refine prompts ('Refine Prompt'), "
        "or hold a natural multi-turn conversation (chat_mode='free_chat', vision or text-only), manually edit "
        "or undo versions, and click 'Continue Workflow' when satisfied. "
        "Tip: set free_vram_after=False (or unload_after_run=False on Magnitude Chat & Vision) and leave "
        "free_vram_on_continue=True here for fast multi-turn replies with clean VRAM release before diffusion."
    )
    CATEGORY = "Ziggart/LLM"
    FUNCTION = "review"
    RETURN_TYPES = ("STRING", "STRING", "INT", "ZIGGART_VISION_SESSION")
    RETURN_NAMES = ("final_prompt", "chat_history", "turn_count", "vision_session")
    OUTPUT_TOOLTIPS = (
        "Approved (or manually edited) prompt sent to the rest of the workflow.",
        "Readable transcript of all initial, Refine, Discuss, and Undo steps.",
        "Total number of VLM reply passes (Refine + Discuss) executed during review.",
        "Updated VisionChatSession snapshot containing the full conversation.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        models, projectors = _gguf_files()
        draft_models = _gguf_draft_files()
        return {
            "required": {
                "prompt_text": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "forceInput": True,
                        "tooltip": "Connect 'answer' from GGUF Vision Prompt, 'response' from Ziggart Magnitude Chat & Vision, or any upstream text node.",
                    },
                ),
                "pause_mode": (
                    ["always_pause", "bypass_passthrough"],
                    {
                        "default": "always_pause",
                        "tooltip": "'always_pause' waits for your approval/replies; 'bypass_passthrough' passes prompt_text through immediately for unattended batch runs.",
                    },
                ),
                "free_vram_on_continue": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Unload the embedded GGUF VLM right before releasing final_prompt downstream so diffusion has full VRAM.",
                    },
                ),
                "keep_full_history": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Keep all prior Refine & Discuss turns in the VLM conversation context. Disable to send only the original image(s), current prompt, and latest reply.",
                    },
                ),
            },
            "optional": {
                "vision_session": (
                    "ZIGGART_VISION_SESSION",
                    {
                        "tooltip": "Connect 'vision_session' from GGUF Vision Prompt or Ziggart Magnitude Chat & Vision to auto-supply image(s), model config, sampling params, and initial context.",
                    },
                ),
                "image": (
                    "IMAGE",
                    {
                        "tooltip": "Optional fallback main image when vision_session is not connected (e.g. with third-party vision nodes).",
                    },
                ),
                "detail_crop": (
                    "IMAGE",
                    {"tooltip": "Optional fallback high-resolution detail crop when vision_session is not connected."},
                ),
                "reference_image": (
                    "IMAGE",
                    {"tooltip": "Optional fallback reference image when vision_session is not connected."},
                ),
                "vlm_config": (
                    "GGUF_VL_MODEL",
                    {
                        "tooltip": "Optional shared VLM configuration (fallback when vision_session is absent, or override).",
                    },
                ),
                "model": (
                    ["[Use vision_session]"] + list(models),
                    {
                        "default": "[Use vision_session]",
                        "tooltip": "Optional fallback/override GGUF model if vision_session is not connected.",
                    },
                ),
                "mmproj": (
                    ["[Use vision_session]"] + list(projectors),
                    {
                        "default": "[Use vision_session]",
                        "tooltip": "Optional fallback/override mmproj GGUF if vision_session is not connected.",
                    },
                ),
                "max_image_dimension": (
                    ["original", "512", "768", "1024", "1536", "2048", "3072", "4096"],
                    {
                        "default": "2048",
                        "tooltip": "Downscale fallback images so their longest side is at most this size.",
                    },
                ),
                "system_prompt_override": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional system prompt override for follow-up Refine / Discuss passes.",
                    },
                ),
                "max_tokens": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 32768,
                        "tooltip": "0 = inherit from vision_session (or default 1024).",
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "-1.0 = inherit from vision_session (or default 0.2).",
                    },
                ),
                "top_p": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "-1.0 = inherit from vision_session (or default 0.9).",
                    },
                ),
                "top_k": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 1000,
                        "tooltip": "-1 = inherit from vision_session (or default 40); 0 = disabled.",
                    },
                ),
                "seed": ("INT", {"default": -1, "min": -1, "max": 0x7FFFFFFF}),
                "enable_thinking": (
                    ["inherit", "disable", "enable"],
                    {
                        "default": "inherit",
                        "tooltip": "Control VLM thinking mode during follow-up replies.",
                    },
                ),
                "context_size": ("INT", {"default": 8192, "min": 2048, "max": 262144, "step": 1024}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 999}),
                "threads": ("INT", {"default": max(1, (os.cpu_count() or 4) // 2), "min": 1, "max": 256}),
                "flash_attention": ("BOOLEAN", {"default": True}),
                "mmproj_on_gpu": ("BOOLEAN", {"default": True}),
                "unload_comfy_models_before": ("BOOLEAN", {"default": True}),
                "model_path_override": ("STRING", {"default": ""}),
                "mmproj_path_override": ("STRING", {"default": ""}),
                "timeout_seconds": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 86400,
                        "tooltip": "0 = wait indefinitely until you click Continue/Cancel or interrupt ComfyUI; >0 = auto-continue with current prompt after N seconds.",
                    },
                ),
                "chat_mode": (
                    ["prompt_review", "free_chat"],
                    {
                        "default": "prompt_review",
                        "tooltip": (
                            "'prompt_review': interactive vision/prompt refinement (Refine Prompt rewrites the prompt, "
                            "Ask / Discuss answers without overwriting). "
                            "'free_chat': natural multi-turn chat with the model (vision or text-only, e.g. Magnitude MoE) "
                            "without prompt-rewriting wrappers; each reply updates the active output."
                        ),
                    },
                ),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        prompt_text: str = "",
        pause_mode: str = "always_pause",
        **kwargs: Any,
    ) -> Any:
        if pause_mode == "always_pause":
            return float("nan")
        return f"bypass:{prompt_text}"

    def _resolve_reply_context(
        self,
        *,
        initial_prompt: str,
        vision_session: VisionChatSession | None,
        image: Any,
        detail_crop: Any,
        reference_image: Any,
        vlm_config: ModelConfig | None,
        model: str,
        mmproj: str,
        max_image_dimension: str,
        system_prompt_override: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        enable_thinking: str,
        context_size: int,
        gpu_layers: int,
        threads: int,
        flash_attention: bool,
        mmproj_on_gpu: bool,
        unload_comfy_models_before: bool,
        model_path_override: str,
        mmproj_path_override: str,
        chat_mode: str = "prompt_review",
    ) -> dict[str, Any]:
        base = vision_session if is_vision_chat_session(vision_session) else None
        eff_chat_mode = (
            "free_chat" if str(chat_mode or "").strip().lower() == "free_chat" else "prompt_review"
        )

        active_config: ModelConfig | None = None
        if isinstance(vlm_config, ModelConfig):
            active_config = vlm_config
        elif (
            model not in ("", "[Use vision_session]", NO_MODEL)
            or model_path_override.strip()
        ) and (
            mmproj not in ("", "[Use vision_session]", NO_MMPROJ)
            or mmproj_path_override.strip()
            or (image is None and mmproj in ("", NO_MMPROJ_TEXT_ONLY))
        ):
            active_config = _resolve_vlm_node_config(
                model=model,
                mmproj=mmproj,
                model_path_override=model_path_override,
                mmproj_path_override=mmproj_path_override,
                context_size=context_size,
                gpu_layers=gpu_layers,
                threads=threads,
                flash_attention=flash_attention,
                mmproj_on_gpu=mmproj_on_gpu,
                vlm_config=None,
                allow_empty_mmproj=(image is None or mmproj == NO_MMPROJ_TEXT_ONLY),
            )
        elif base is not None:
            active_config = base.model_config

        maximum = 0 if max_image_dimension == "original" else int(max_image_dimension)
        visual_parts: list[dict[str, Any]] = []
        thumbnail_uri = ""
        source_image_rgb: Any = None
        if image is not None:
            visual_parts, thumbnail_uri = _build_visual_parts_from_tensors(
                image=image,
                detail_crop=detail_crop,
                reference_image=reference_image,
                max_dimension=maximum,
            )
            if len(image) > 0:
                source_image_rgb = _tensor_to_uint8_rgb(image[0], max_dimension=2048)
        elif base is not None:
            visual_parts = copy.deepcopy(base.visual_parts)
            thumbnail_uri = base.thumbnail_uri
            source_image_rgb = getattr(base, "source_image_rgb", None)

        if eff_chat_mode == "free_chat":
            default_sys = "You are a helpful, accurate AI assistant."
        elif visual_parts:
            default_sys = (
                "You are an expert image prompt writer and visual analyst. Inspect the provided image(s) carefully, "
                "follow the user's corrections accurately, and do not invent unseen details unless the user explicitly asks for them."
            )
        else:
            default_sys = (
                "You are an expert image prompt writer. Follow the user's corrections accurately and preserve "
                "valid details unless the user explicitly asks to change or remove them."
            )
        if system_prompt_override.strip():
            eff_system_prompt = system_prompt_override.strip()
        elif base is not None and base.system_prompt.strip():
            eff_system_prompt = base.system_prompt.strip()
        else:
            eff_system_prompt = default_sys

        if base is not None and base.messages and image is None:
            llm_messages = copy.deepcopy(base.messages)
            if system_prompt_override.strip():
                if llm_messages and llm_messages[0].get("role") == "system":
                    llm_messages[0]["content"] = eff_system_prompt
                else:
                    llm_messages.insert(0, {"role": "system", "content": eff_system_prompt})
            if llm_messages and llm_messages[-1].get("role") == "assistant":
                llm_messages[-1]["content"] = initial_prompt
            elif initial_prompt or eff_chat_mode != "free_chat":
                llm_messages.append({"role": "assistant", "content": initial_prompt})
        else:
            llm_messages = []
            if eff_system_prompt:
                llm_messages.append({"role": "system", "content": eff_system_prompt})
            if eff_chat_mode == "free_chat":
                if visual_parts:
                    user_content: list[dict[str, Any]] = [
                        {
                            "type": "text",
                            "text": "Describe or discuss this image.\n\nMain image:",
                        }
                    ]
                    user_content.extend(copy.deepcopy(visual_parts))
                    llm_messages.append({"role": "user", "content": user_content})
                    if initial_prompt:
                        llm_messages.append({"role": "assistant", "content": initial_prompt})
                elif initial_prompt:
                    llm_messages.append({"role": "user", "content": "Continue the conversation."})
                    llm_messages.append({"role": "assistant", "content": initial_prompt})
            else:
                if visual_parts:
                    user_content = [
                        {
                            "type": "text",
                            "text": "Turn this image into a detailed image-generation prompt.\n\nMain image:",
                        }
                    ]
                    user_content.extend(copy.deepcopy(visual_parts))
                    llm_messages.append({"role": "user", "content": user_content})
                else:
                    llm_messages.append(
                        {
                            "role": "user",
                            "content": "Review and refine the following image-generation prompt as requested.",
                        }
                    )
                llm_messages.append({"role": "assistant", "content": initial_prompt})

        eff_max_tokens = int(max_tokens) if int(max_tokens) > 0 else (base.max_tokens if base else 1024)
        eff_temperature = float(temperature) if float(temperature) >= 0.0 else (base.temperature if base else 0.2)
        eff_top_p = float(top_p) if float(top_p) >= 0.0 else (float(base.top_p) if base is not None else 0.9)
        eff_top_k = int(top_k) if int(top_k) >= 0 else (int(base.top_k) if base is not None else 40)
        eff_min_p = base.min_p if base is not None else None
        eff_repeat_penalty = base.repeat_penalty if base is not None else None
        eff_presence_penalty = base.presence_penalty if base is not None else None
        eff_seed = int(seed) if int(seed) >= 0 else (base.seed if base else -1)
        eff_reasoning_effort = str(getattr(base, "reasoning_effort", "auto") or "auto") if base is not None else "auto"
        if enable_thinking == "enable":
            eff_thinking = True
        elif enable_thinking == "disable":
            eff_thinking = False
        else:
            eff_thinking = bool(base.enable_thinking) if base is not None else False

        eff_unload_before = bool(unload_comfy_models_before)

        return {
            "config": active_config,
            "unload_comfy_models_before": eff_unload_before,
            "system_prompt": eff_system_prompt,
            "visual_parts": visual_parts,
            "thumbnail_uri": thumbnail_uri,
            "source_image_rgb": source_image_rgb,
            "llm_messages": llm_messages,
            "max_tokens": eff_max_tokens,
            "temperature": eff_temperature,
            "top_p": eff_top_p,
            "top_k": eff_top_k,
            "min_p": eff_min_p,
            "repeat_penalty": eff_repeat_penalty,
            "presence_penalty": eff_presence_penalty,
            "seed": eff_seed,
            "enable_thinking": eff_thinking,
            "reasoning_effort": eff_reasoning_effort,
            "initial_instruction": base.initial_prompt if base is not None else "",
        }

    def _build_followup_messages(
        self,
        *,
        session: _ActiveVisionChatSession,
        mode: str,
        user_message: str,
        keep_full_history: bool,
        focus_parts: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        has_images = bool(session.visual_parts)
        if session.chat_mode == "free_chat":
            formatted_user = user_message
        elif mode == "discuss":
            if has_images:
                formatted_user = (
                    "The user has a question or observation about the image(s) or current prompt. "
                    "Re-examine the image(s) carefully and answer concisely and factually. "
                    "Do NOT rewrite the entire prompt unless the user asks you to.\n\n"
                    f"Current prompt:\n{session.current_prompt or '(empty)'}\n\n"
                    f"User message:\n{user_message}"
                )
            else:
                formatted_user = (
                    "The user has a question or observation about the current prompt. "
                    "Answer concisely and factually. "
                    "Do NOT rewrite the entire prompt unless the user asks you to.\n\n"
                    f"Current prompt:\n{session.current_prompt or '(empty)'}\n\n"
                    f"User message:\n{user_message}"
                )
        else:
            if has_images:
                formatted_user = (
                    "Re-examine the image(s) carefully and update the image-generation prompt to incorporate "
                    "the user's feedback below. Preserve accurate details from the current prompt unless the "
                    "user asked to change or remove them.\n\n"
                    f"Current prompt:\n{session.current_prompt or '(empty)'}\n\n"
                    f"User feedback:\n{user_message}\n\n"
                    "Output ONLY the complete updated image-generation prompt ready for generation, "
                    "with no explanations or preamble."
                )
            else:
                formatted_user = (
                    "Update the prompt to incorporate the user's feedback below. "
                    "Preserve accurate details from the current prompt unless the "
                    "user asked to change or remove them.\n\n"
                    f"Current prompt:\n{session.current_prompt or '(empty)'}\n\n"
                    f"User feedback:\n{user_message}\n\n"
                    "Output ONLY the complete updated prompt, "
                    "with no explanations or preamble."
                )

        if focus_parts:
            user_entry: dict[str, Any] = {
                "role": "user",
                "content": [{"type": "text", "text": formatted_user}, *copy.deepcopy(focus_parts)],
            }
        else:
            user_entry = {"role": "user", "content": formatted_user}

        if keep_full_history:
            messages = copy.deepcopy(session.llm_messages)
            messages.append(user_entry)
            return messages, user_entry

        # Stateless mode: always attach the original image(s) fresh alongside latest turn
        messages = []
        if session.system_prompt:
            messages.append({"role": "system", "content": session.system_prompt})
        if session.chat_mode == "free_chat" and session.current_prompt:
            if session.visual_parts:
                init_content: list[dict[str, Any]] = [{"type": "text", "text": "Reference image:"}]
                init_content.extend(copy.deepcopy(session.visual_parts))
                messages.append({"role": "user", "content": init_content})
            else:
                messages.append({"role": "user", "content": "Previous message."})
            messages.append({"role": "assistant", "content": session.current_prompt})
            messages.append(user_entry)
        elif session.visual_parts or focus_parts:
            content: list[dict[str, Any]] = [
                {"type": "text", "text": formatted_user + ("\n\nMain image:" if session.visual_parts else "")}
            ]
            if session.visual_parts:
                content.extend(copy.deepcopy(session.visual_parts))
            if focus_parts:
                content.extend(copy.deepcopy(focus_parts))
            messages.append({"role": "user", "content": content})
        else:
            messages.append(user_entry)
        return messages, user_entry

    def review(
        self,
        prompt_text: str,
        pause_mode: str = "always_pause",
        free_vram_on_continue: bool = True,
        keep_full_history: bool = True,
        vision_session: VisionChatSession | None = None,
        image: Any = None,
        detail_crop: Any = None,
        reference_image: Any = None,
        vlm_config: ModelConfig | None = None,
        model: str = "[Use vision_session]",
        mmproj: str = "[Use vision_session]",
        max_image_dimension: str = "2048",
        system_prompt_override: str = "",
        max_tokens: int = 0,
        temperature: float = -1.0,
        top_p: float = -1.0,
        top_k: int = -1,
        seed: int = -1,
        enable_thinking: str = "inherit",
        context_size: int = 8192,
        gpu_layers: int = -1,
        threads: int = 4,
        flash_attention: bool = True,
        mmproj_on_gpu: bool = True,
        unload_comfy_models_before: bool = True,
        model_path_override: str = "",
        mmproj_path_override: str = "",
        timeout_seconds: int = 0,
        chat_mode: str = "prompt_review",
        unique_id: Any = None,
    ):
        eff_chat_mode = (
            "free_chat" if str(chat_mode or "").strip().lower() == "free_chat" else "prompt_review"
        )
        initial_prompt = str(prompt_text or "").strip()
        ctx = self._resolve_reply_context(
            initial_prompt=initial_prompt,
            vision_session=vision_session,
            image=image,
            detail_crop=detail_crop,
            reference_image=reference_image,
            vlm_config=vlm_config,
            model=model,
            mmproj=mmproj,
            max_image_dimension=max_image_dimension,
            system_prompt_override=system_prompt_override,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            enable_thinking=enable_thinking,
            context_size=context_size,
            gpu_layers=gpu_layers,
            threads=threads,
            flash_attention=flash_attention,
            mmproj_on_gpu=mmproj_on_gpu,
            unload_comfy_models_before=unload_comfy_models_before,
            model_path_override=model_path_override,
            mmproj_path_override=mmproj_path_override,
            chat_mode=eff_chat_mode,
        )

        def _make_output_session(final_prompt_str: str, messages_list: list[dict[str, Any]]) -> VisionChatSession | None:
            if ctx["config"] is None:
                return vision_session
            return VisionChatSession(
                model_config=ctx["config"],
                unload_comfy_models_before=ctx["unload_comfy_models_before"],
                system_prompt=ctx["system_prompt"],
                initial_prompt=ctx["initial_instruction"],
                initial_answer=final_prompt_str,
                visual_parts=copy.deepcopy(ctx["visual_parts"]),
                messages=copy.deepcopy(messages_list),
                thumbnail_uri=ctx["thumbnail_uri"],
                max_tokens=ctx["max_tokens"],
                temperature=ctx["temperature"],
                top_p=ctx["top_p"],
                top_k=ctx["top_k"],
                seed=ctx["seed"],
                enable_thinking=ctx["enable_thinking"],
                source_image_rgb=ctx["source_image_rgb"],
                min_p=ctx.get("min_p"),
                repeat_penalty=ctx.get("repeat_penalty"),
                presence_penalty=ctx.get("presence_penalty"),
                reasoning_effort=ctx.get("reasoning_effort", "auto"),
            )

        nid = str(unique_id) if unique_id is not None else f"ephemeral_{uuid.uuid4().hex[:8]}"
        is_headless = os.environ.get("ZIGGART_HEADLESS", "").strip().lower() in ("1", "true", "yes")

        if pause_mode == "bypass_passthrough" or is_headless:
            if free_vram_on_continue and ctx["config"] is not None:
                MODEL_MANAGER.unload()
            out_sess = _make_output_session(initial_prompt, ctx["llm_messages"])
            pass_note = "Headless auto-passthrough" if is_headless and pause_mode != "bypass_passthrough" else "Bypass passthrough"
            bypass_state = {
                "node_id": nid,
                "session_token": "",
                "status": "approved",
                "error": "",
                "current_prompt": initial_prompt,
                "active_version_index": 0,
                "active_version": 1,
                "version_count": 1,
                "can_undo": False,
                "versions": [{"index": 0, "version": 1, "source": "initial", "note": pass_note}],
                "chat_log": [
                    {
                        "role": "assistant",
                        "mode": "initial",
                        "content": initial_prompt or "(empty prompt)",
                        "version": 1,
                    }
                ],
                "thumbnail_uri": ctx["thumbnail_uri"],
                "can_reply": ctx["config"] is not None,
                "has_source_image": ctx["source_image_rgb"] is not None,
                "chat_mode": eff_chat_mode,
                "turn_count": 0,
                "state_rev": 1,
            }
            with _VISION_CHAT_LOCK:
                _store_last_vision_chat_state(nid, bypass_state)
            _send_vision_chat_state(bypass_state)
            transcript = f"[ASSISTANT · initial · v1]\n{initial_prompt}"
            return (initial_prompt, transcript, 0, out_sess)

        session = _ActiveVisionChatSession(
            node_id=nid,
            initial_prompt=initial_prompt,
            llm_messages=ctx["llm_messages"],
            visual_parts=ctx["visual_parts"],
            system_prompt=ctx["system_prompt"],
            thumbnail_uri=ctx["thumbnail_uri"],
            can_reply=ctx["config"] is not None,
            source_image_rgb=ctx["source_image_rgb"],
            chat_mode=eff_chat_mode,
        )

        with _VISION_CHAT_LOCK:
            _VISION_CHAT_SESSIONS[nid] = session

        init_state = session.to_client_state()
        _send_vision_chat_state(init_state)

        deadline = time.monotonic() + float(timeout_seconds) if int(timeout_seconds) > 0 else None
        cancelled = False

        try:
            while True:
                _check_comfy_interrupt()
                if deadline is not None and time.monotonic() >= deadline:
                    with session.lock:
                        session.chat_log.append(
                            {
                                "role": "system",
                                "mode": "timeout",
                                "content": f"Review timeout ({timeout_seconds}s) reached; continuing with current prompt.",
                                "version": int(session.versions[session.active_version_index]["version"]),
                            }
                        )
                        session.state_rev += 1
                    break

                try:
                    cmd = session.action_queue.get(timeout=0.15)
                except queue.Empty:
                    continue

                action = str(cmd.get("action", "")).lower()

                if action == "cancel":
                    cancelled = True
                    with session.lock:
                        session.status = "cancelled"
                        session.chat_log.append(
                            {
                                "role": "system",
                                "mode": "cancel",
                                "content": "Workflow cancelled by user during vision prompt review.",
                                "version": None,
                            }
                        )
                        session.state_rev += 1
                    _send_vision_chat_state(session.to_client_state())
                    _raise_comfy_interrupt("Vision prompt review cancelled by user.")

                if action == "continue":
                    edited_prompt = cmd.get("prompt")
                    if edited_prompt is not None:
                        session.record_prompt_version(
                            str(edited_prompt),
                            source="manual_edit",
                            note="Manual edit before continue",
                        )
                    break

                if action in ("refine", "discuss"):
                    edited_prompt = cmd.get("prompt")
                    if edited_prompt is not None:
                        session.record_prompt_version(
                            str(edited_prompt),
                            source="manual_edit",
                            note="Manual edit",
                        )
                    user_msg = str(cmd.get("message", "") or "").strip()
                    if not user_msg:
                        with session.lock:
                            session.status = "waiting"
                            session.error_message = "Empty reply ignored."
                            session.state_rev += 1
                        _send_vision_chat_state(session.to_client_state())
                        continue

                    try:
                        MODEL_MANAGER.load(ctx["config"], ctx["unload_comfy_models_before"])
                        focus_parts = _build_focus_crop_part(session.source_image_rgb, cmd.get("focus_box"))
                        with session.lock:
                            messages_to_send, user_entry = self._build_followup_messages(
                                session=session,
                                mode=action,
                                user_message=user_msg,
                                keep_full_history=bool(keep_full_history),
                                focus_parts=focus_parts,
                            )
                            if keep_full_history and ctx["config"] is not None:
                                messages_to_send = _trim_messages_to_budget(
                                    messages_to_send,
                                    context_size=int(getattr(ctx["config"], "context_size", 8192)),
                                    max_tokens=int(ctx["max_tokens"]),
                                )

                        partial_chunks: list[str] = []
                        last_emit = [0.0]

                        def _on_stream_token(delta: str) -> None:
                            partial_chunks.append(delta)
                            now = time.monotonic()
                            if (now - last_emit[0]) >= 0.05 or len(partial_chunks) <= 2:
                                last_emit[0] = now
                                _send_vision_chat_delta(
                                    {
                                        "node_id": nid,
                                        "session_token": session.session_token,
                                        "mode": action,
                                        "delta": delta,
                                        "partial_text": "".join(partial_chunks),
                                    }
                                )

                        extra_penalty_kwargs: dict[str, Any] = {}
                        if ctx.get("min_p") is not None:
                            extra_penalty_kwargs["min_p"] = float(ctx["min_p"])
                        if ctx.get("repeat_penalty") is not None:
                            extra_penalty_kwargs["repeat_penalty"] = float(ctx["repeat_penalty"])
                        if ctx.get("presence_penalty") is not None:
                            extra_penalty_kwargs["presence_penalty"] = float(ctx["presence_penalty"])
                        if str(ctx.get("reasoning_effort", "auto") or "auto") != "auto":
                            extra_penalty_kwargs["reasoning_effort"] = str(ctx["reasoning_effort"])

                        if hasattr(MODEL_MANAGER, "chat_stream"):
                            reply_text = MODEL_MANAGER.chat_stream(
                                messages_to_send,
                                max_tokens=int(ctx["max_tokens"]),
                                temperature=float(ctx["temperature"]),
                                top_p=float(ctx["top_p"]),
                                top_k=int(ctx["top_k"]),
                                seed=int(ctx["seed"]),
                                enable_thinking=bool(ctx["enable_thinking"]),
                                on_token=_on_stream_token,
                                stop_event=session.stop_event,
                                **extra_penalty_kwargs,
                            )
                        else:
                            reply_text = MODEL_MANAGER.chat(
                                messages_to_send,
                                max_tokens=int(ctx["max_tokens"]),
                                temperature=float(ctx["temperature"]),
                                top_p=float(ctx["top_p"]),
                                top_k=int(ctx["top_k"]),
                                seed=int(ctx["seed"]),
                                enable_thinking=bool(ctx["enable_thinking"]),
                                **extra_penalty_kwargs,
                            )

                        was_stopped = session.stop_event.is_set()
                        with session.lock:
                            if was_stopped and not reply_text.strip():
                                session.chat_log.append(
                                    {
                                        "role": "system",
                                        "mode": "stop",
                                        "content": "Generation stopped by user.",
                                        "version": None,
                                    }
                                )
                            else:
                                session.turn_count += 1
                                # Store compact text-only entry in long-term history to preserve context budget
                                compact_user_entry = (
                                    {"role": "user", "content": user_entry["content"][0]["text"]}
                                    if isinstance(user_entry.get("content"), list)
                                    else user_entry
                                )
                                session.llm_messages.append(compact_user_entry)
                                session.llm_messages.append({"role": "assistant", "content": reply_text})
                                user_note = f"{user_msg} [region focus]" if focus_parts else user_msg
                                is_free = session.chat_mode == "free_chat"
                                user_log_mode = "chat" if (is_free and action == "refine") else action
                                session.chat_log.append(
                                    {
                                        "role": "user",
                                        "mode": user_log_mode,
                                        "content": user_note,
                                        "version": None,
                                    }
                                )
                                if action == "refine":
                                    note_suffix = " · stopped early" if was_stopped else ""
                                    reply_source = "chat" if is_free else "refine"
                                    reply_note = (
                                        f"Chat Reply (turn {session.turn_count}{note_suffix})"
                                        if is_free
                                        else f"VLM Refine (turn {session.turn_count}{note_suffix})"
                                    )
                                    new_ver = session.record_prompt_version(
                                        reply_text,
                                        source=reply_source,
                                        note=reply_note,
                                    )
                                    session.chat_log.append(
                                        {
                                            "role": "assistant",
                                            "mode": reply_source,
                                            "content": reply_text,
                                            "version": new_ver,
                                        }
                                    )
                                else:
                                    session.chat_log.append(
                                        {
                                            "role": "assistant",
                                            "mode": "discuss",
                                            "content": reply_text + (" [stopped]" if was_stopped else ""),
                                            "version": None,
                                        }
                                    )
                            session.status = "waiting"
                            session.error_message = ""
                            session.state_rev += 1
                    except Exception as exc:
                        with session.lock:
                            session.status = "waiting"
                            session.error_message = f"VLM reply failed: {exc}"
                            session.chat_log.append(
                                {
                                    "role": "system",
                                    "mode": "error",
                                    "content": f"VLM reply failed: {exc}",
                                    "version": None,
                                }
                            )
                            session.state_rev += 1
                    _send_vision_chat_state(session.to_client_state())
                    if deadline is not None:
                        deadline = time.monotonic() + float(timeout_seconds)

            with session.lock:
                session.status = "approved"
                session.error_message = ""
                session.state_rev += 1
                final_prompt = session.current_prompt
                turn_count = session.turn_count
                transcript = session.format_transcript()
                final_messages = copy.deepcopy(session.llm_messages)
                final_state = session.to_client_state()

            _send_vision_chat_state(final_state)
            out_session = _make_output_session(final_prompt, final_messages)
            return (final_prompt, transcript, int(turn_count), out_session)
        except BaseException:
            if not cancelled:
                cancelled = True
                with session.lock:
                    session.status = "cancelled"
                    session.chat_log.append(
                        {
                            "role": "system",
                            "mode": "cancel",
                            "content": "Workflow interrupted during vision prompt review.",
                            "version": None,
                        }
                    )
                    session.state_rev += 1
                _send_vision_chat_state(session.to_client_state())
            raise
        finally:
            with _VISION_CHAT_LOCK:
                if _VISION_CHAT_SESSIONS.get(nid) is session:
                    _VISION_CHAT_SESSIONS.pop(nid, None)
                if cancelled and session.status != "cancelled":
                    with session.lock:
                        session.status = "cancelled"
                        session.state_rev += 1
                _store_last_vision_chat_state(nid, session.to_client_state())
            if free_vram_on_continue and ctx["config"] is not None:
                MODEL_MANAGER.unload()


# ---------------------------------------------------------------------------
# Folder Image Queue Loader & Vision Prompt TXT Saver Helpers
# ---------------------------------------------------------------------------

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".bmp",
        ".tif",
        ".tiff",
        ".gif",
        ".avif",
        ".tga",
        ".ico",
        ".jfif",
    }
)

FOLDER_SORT_METHODS = [
    "natural_alphabetical",
    "date_modified_asc",
    "date_modified_desc",
    "random_seeded",
]

TXT_WRITE_MODES = [
    "append_new_line",
    "overwrite_file",
]

_NATURAL_SPLIT_RE = re.compile(r"(\d+)")
_MD_HEADER_ONLY_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s+.*|\*\*[^*\n]+:\*\*|__[^_\n]+:__)\s*$"
)
_MD_HEADING_PREFIX_RE = re.compile(r"^\s*#{1,6}\s+")
_MD_BULLET_BOLD_LABEL_RE = re.compile(
    r"^\s*(?:[-*•]|\d+[.)])\s*(?:\*\*[^*\n]+:\*\*|__[^_\n]+:__)\s*"
)
_MD_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_MD_BOLD_INLINE_LABEL_RE = re.compile(r"\*\*[^*\n]+:\*\*\s*")
_MD_EMPHASIS_RE = re.compile(r"(\*{1,3}|_{2})([^*_\n]+?)\1")


def _send_node_feedback(node_id: Any, widget_name: str, value: Any) -> None:
    """Sends a synchronous WebSocket event to update a widget value in the ComfyUI frontend."""
    if node_id is None:
        return
    if PromptServer is not None and getattr(PromptServer, "instance", None) is not None:
        try:
            PromptServer.instance.send_sync(
                "ziggart-node-feedback",
                {
                    "node_id": str(node_id),
                    "widget_name": widget_name,
                    "type": "STRING",
                    "value": value,
                },
            )
        except Exception:
            pass


def _natural_sort_key(path: Path) -> list[Any]:
    return [
        int(chunk) if chunk.isdigit() else chunk.lower()
        for chunk in _NATURAL_SPLIT_RE.split(str(path))
    ]


def _is_loopback_host(host: str) -> bool:
    cleaned = (host or "").strip().strip("[]")
    if not cleaned:
        return False
    if cleaned.lower() == "localhost":
        return True
    try:
        ip_obj = ipaddress.ip_address(cleaned)
        if ip_obj.is_loopback:
            return True
        mapped = getattr(ip_obj, "ipv4_mapped", None)
        return bool(mapped is not None and mapped.is_loopback)
    except ValueError:
        return False


def _is_remote_http_request(request: Any) -> bool:
    """
    Returns True if an HTTP request originates from a non-loopback client.
    Delegates to is_loopback_request from .ziggart.core.http_auth with standalone fallback.
    """
    try:
        from .ziggart.core.http_auth import is_loopback_request
    except ImportError:
        try:
            from ziggart.core.http_auth import is_loopback_request
        except ImportError:
            is_loopback_request = None

    if is_loopback_request is not None:
        try:
            return not is_loopback_request(request)
        except Exception:
            pass

    if request is None:
        return True
    remote = str(getattr(request, "remote", "") or "").strip()
    if not remote:
        transport = getattr(request, "transport", None)
        if transport is not None and hasattr(transport, "get_extra_info"):
            try:
                peer = transport.get_extra_info("peername")
                if isinstance(peer, (tuple, list)) and peer:
                    remote = str(peer[0] or "").strip()
            except Exception:
                remote = ""
    if not _is_loopback_host(remote):
        return True

    headers = getattr(request, "headers", None)
    if headers is not None and hasattr(headers, "get"):
        xff = str(headers.get("X-Forwarded-For") or headers.get("x-forwarded-for") or "").strip()
        if xff:
            for hop in xff.split(","):
                hop_ip = hop.strip()
                if hop_ip and not _is_loopback_host(hop_ip):
                    return True
    return False


def _allowed_host_path_roots() -> list[Path]:
    return get_allowed_host_path_roots()


def _assert_allowed_host_path(path_str: str | Path, *, is_remote: bool = False) -> Path:
    """
    Enforce host path confinement for all workflow (/prompt) and remote HTTP requests.
    Paths must resolve inside ComfyUI input/, output/, temp/, models/, wildcards/,
    pack output/example_workflows/, or operator-configured `allowed_path_roots` /
    `allowed_model_dirs` (ziggart_config.json or env vars).
    """
    del is_remote  # Always enforced identically regardless of request origin.
    raw = str(path_str or "").strip().strip('"').strip("'")
    if not raw:
        raise ValueError("No path provided.")
    if "\x00" in raw:
        raise PermissionError("Access denied: path contains null bytes.")
    resolved = Path(os.path.realpath(os.path.expanduser(raw)))

    cand_norm = os.path.normcase(str(resolved))
    for root in _allowed_host_path_roots():
        root_norm = os.path.normcase(str(Path(os.path.realpath(str(root)))))
        try:
            if os.path.commonpath([root_norm, cand_norm]) == root_norm:
                return resolved
        except ValueError:
            continue

    raise PermissionError(
        "Access denied: path is outside allowed ComfyUI directories. "
        "Add custom directories to 'allowed_path_roots' in ziggart_config.json "
        "(or ZIGGART_ALLOWED_PATH_ROOTS)."
    )


def _resolve_image_folder(folder_path: str, *, is_remote: bool = False) -> Path:
    cleaned = (folder_path or "").strip().strip('"').strip("'")
    if not cleaned:
        raise ValueError(
            "No folder_path provided. Please enter a folder path containing images."
        )
    expanded = Path(os.path.expanduser(cleaned))
    if expanded.is_absolute():
        resolved = _assert_allowed_host_path(expanded, is_remote=is_remote)
        if resolved.is_dir():
            return resolved
        raise ValueError("Image folder does not exist or is not a directory.")
    if folder_paths is not None:
        get_input_dir = getattr(folder_paths, "get_input_directory", None)
        if callable(get_input_dir):
            candidate = Path(get_input_dir()) / expanded
            if candidate.is_dir():
                return _assert_allowed_host_path(candidate, is_remote=is_remote)
    if expanded.is_dir():
        return _assert_allowed_host_path(expanded, is_remote=is_remote)
    _assert_allowed_host_path(expanded, is_remote=is_remote)
    raise ValueError("Image folder does not exist or is not a directory.")


def _matches_filename_filter(filename: str, pattern: str) -> bool:
    pat = (pattern or "").strip()
    if not pat:
        return True
    low_name = filename.lower()
    low_pat = pat.lower()
    if any(ch in low_pat for ch in ("*", "?", "[")):
        return fnmatch.fnmatch(low_name, low_pat)
    return low_pat in low_name


def _has_nonempty_sidecar_txt(image_path: Path) -> bool:
    txt_path = image_path.with_suffix(".txt")
    try:
        return txt_path.is_file() and txt_path.stat().st_size > 0
    except OSError:
        return False


def scan_image_folder(
    folder_path: str,
    include_subfolders: bool = False,
    skip_existing_txt: bool = False,
    sort_method: str = "natural_alphabetical",
    filename_filter: str = "",
    seed: int = 42,
    is_remote: bool = False,
) -> dict[str, Any]:
    """
    Scans a directory for supported image files, applies optional subfolder recursion,
    filename filtering, existing .txt skipping, and deterministic sorting.
    """
    folder = _resolve_image_folder(folder_path, is_remote=is_remote)
    folder_resolved = folder.resolve()
    iterator = folder.rglob("*") if include_subfolders else folder.iterdir()

    all_matched: list[Path] = []
    for entry in iterator:
        try:
            if not entry.is_file():
                continue
        except OSError:
            continue
        if entry.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        if not _matches_filename_filter(entry.name, filename_filter):
            continue
        try:
            resolved_entry = entry.resolve()
        except OSError:
            continue
        if not resolved_entry.is_relative_to(folder_resolved):
            continue
        try:
            _assert_allowed_host_path(resolved_entry, is_remote=is_remote)
        except PermissionError:
            continue
        all_matched.append(resolved_entry)

    total_found = len(all_matched)
    skipped_txt_count = 0
    if skip_existing_txt:
        filtered: list[Path] = []
        for img_path in all_matched:
            if _has_nonempty_sidecar_txt(img_path):
                skipped_txt_count += 1
            else:
                filtered.append(img_path)
    else:
        filtered = all_matched

    if sort_method == "date_modified_asc":
        filtered.sort(key=lambda p: (_safe_mtime(p), _natural_sort_key(p)))
    elif sort_method == "date_modified_desc":
        filtered.sort(key=lambda p: (-_safe_mtime(p), _natural_sort_key(p)))
    elif sort_method == "random_seeded":
        filtered.sort(key=_natural_sort_key)
        rng = random.Random(int(seed) & 0xFFFFFFFFFFFFFFFF)
        rng.shuffle(filtered)
    else:
        filtered.sort(key=_natural_sort_key)

    return {
        "resolved_folder": folder,
        "files": filtered,
        "total_found": total_found,
        "skipped_txt_count": skipped_txt_count,
        "queues_needed": len(filtered),
    }


def _safe_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _compute_folder_digest(
    folder_path: str,
    *,
    include_subfolders: bool = False,
    skip_existing_txt: bool = False,
    filename_filter: str = "",
    params: dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic SHA-256 digest of folder files, mtimes, sidecars, and params."""
    scan = scan_image_folder(
        folder_path=folder_path,
        include_subfolders=include_subfolders,
        skip_existing_txt=skip_existing_txt,
        sort_method="natural_alphabetical",
        filename_filter=filename_filter,
    )
    hasher = hashlib.sha256()
    hasher.update(str(scan["resolved_folder"]).encode("utf-8", errors="replace"))
    hasher.update(f"|{scan['total_found']}|{scan['skipped_txt_count']}|".encode("utf-8"))
    for img_p in scan["files"]:
        txt_p = img_p.with_suffix(".txt")
        has_txt = txt_p.is_file()
        txt_mtime = _safe_mtime(txt_p) if has_txt else 0.0
        hasher.update(
            f"{img_p}:{_safe_mtime(img_p)}:{int(has_txt)}:{txt_mtime}\n".encode(
                "utf-8", errors="replace"
            )
        )
    hasher.update(
        json.dumps(params or {}, sort_keys=True, default=str).encode("utf-8", errors="replace")
    )
    return hasher.hexdigest()


def _resolve_active_index(index: int, total: int, loop_index: bool) -> int:
    if total <= 0:
        return 0
    idx = max(0, int(index))
    if loop_index:
        return idx % total
    return min(idx, total - 1)


def _build_folder_scan_status(
    scan_result: dict[str, Any],
    image_index: int = 0,
    loop_index: bool = False,
    executing: bool = False,
) -> dict[str, Any]:
    files: list[Path] = scan_result["files"]
    total_found: int = scan_result["total_found"]
    skipped_txt: int = scan_result["skipped_txt_count"]
    queues_needed: int = scan_result["queues_needed"]
    folder: Path = scan_result["resolved_folder"]

    if queues_needed == 0:
        if total_found > 0 and skipped_txt > 0:
            msg = (
                f"✅ All {total_found} images in '{folder.name}' already have a .txt file "
                f"(0 queues needed)."
            )
        else:
            msg = f"⚠️ No matching images found in '{folder}' (0 queues needed)."
        return {
            "active_index": 0,
            "remaining_queues": 0,
            "current_filename": "",
            "current_file_path": "",
            "status_text": msg,
            "queue_summary": msg,
        }

    active_idx = _resolve_active_index(image_index, queues_needed, loop_index)
    remaining_from_index = max(0, queues_needed - active_idx - (1 if executing else 0))
    current_path = files[active_idx]
    skip_note = f" ({skipped_txt} skipped with existing .txt)" if skipped_txt > 0 else ""

    prefix_icon = "🔄 Processing" if executing else "📂 Ready"
    status_lines = [
        f"{prefix_icon} [{active_idx + 1}/{queues_needed}]: {current_path.name}",
        f"📊 Total Queues Needed: {queues_needed} (from {total_found} images{skip_note})",
        f"⏳ Remaining from Index {active_idx}: {max(0, queues_needed - active_idx)} run(s) "
        f"(after current: {remaining_from_index})",
    ]
    status_text = "\n".join(status_lines)

    preview_limit = 50
    preview_items = []
    for idx, fpath in enumerate(files[:preview_limit]):
        marker = "👉 " if idx == active_idx else "   "
        preview_items.append(f"{marker}[{idx}] {fpath.name}")
    if len(files) > preview_limit:
        preview_items.append(f"   ... and {len(files) - preview_limit} more image(s)")

    summary_text = (
        status_text
        + f"\n📁 Folder: {folder}\n"
        + "----------------------------------------\n"
        + "\n".join(preview_items)
    )
    return {
        "active_index": active_idx,
        "remaining_queues": max(0, queues_needed - active_idx - 1),
        "remaining_to_queue": max(0, queues_needed - active_idx),
        "current_filename": current_path.name,
        "current_file_path": str(current_path),
        "status_text": status_text,
        "queue_summary": summary_text,
    }


def _load_pil_image_as_tensor_and_mask(image_path: Path) -> tuple[Any, Any]:
    with Image.open(image_path) as raw_img:
        pil_img = ImageOps.exif_transpose(raw_img)
        if pil_img.mode == "I":
            pil_img = pil_img.point(lambda i: i * (1 / 255))
        rgb_img = pil_img.convert("RGB")
        rgb_np = np.asarray(rgb_img, dtype=np.float32) / 255.0
        image_batch = rgb_np[np.newaxis, ...]  # (1, H, W, 3)

        if "A" in pil_img.getbands():
            alpha_np = np.asarray(pil_img.getchannel("A"), dtype=np.float32) / 255.0
            mask_batch = (1.0 - alpha_np)[np.newaxis, ...]
        elif pil_img.mode == "P" and "transparency" in pil_img.info:
            alpha_np = (
                np.asarray(pil_img.convert("RGBA").getchannel("A"), dtype=np.float32)
                / 255.0
            )
            mask_batch = (1.0 - alpha_np)[np.newaxis, ...]
        else:
            mask_batch = np.zeros(
                (1, rgb_np.shape[0], rgb_np.shape[1]), dtype=np.float32
            )

    if torch is not None:
        return torch.from_numpy(image_batch), torch.from_numpy(mask_batch)
    return image_batch, mask_batch


class ZiggartFolderImageQueueLoader:
    """
    Scans a folder of images (jpeg, png, webp, etc.), reports how many queues are needed
    to process all images one-by-one into Ziggart Vision, and loads one image per queue pass.
    """

    DESCRIPTION = (
        "Lists all images in a folder, tells you exactly how many queues are needed to parse "
        "them one-by-one into GGUF Vision Prompt, and loads one image per run as image_index increments."
    )
    CATEGORY = "Ziggart/LLM"
    FUNCTION = "load_image"
    RETURN_TYPES = (
        "IMAGE",
        "MASK",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "INT",
        "INT",
        "INT",
        "STRING",
    )
    RETURN_NAMES = (
        "image",
        "mask",
        "filename_stem",
        "filename",
        "file_path",
        "directory",
        "current_index",
        "total_queues_needed",
        "remaining_queues",
        "queue_summary",
    )
    OUTPUT_TOOLTIPS = (
        "Loaded RGB image tensor [1, H, W, 3] for GGUF Vision Prompt.",
        "Alpha channel mask [1, H, W] (or zeros if opaque).",
        "Image filename without extension (e.g. 'photo_001').",
        "Image filename with extension (e.g. 'photo_001.webp').",
        "Full resolved path to the active image file.",
        "Resolved directory containing the active image file.",
        "Active 0-based index loaded on this run.",
        "Total number of queues required to process all matching images in the folder.",
        "Number of queues remaining after this image.",
        "Full status report and indexed file list preview.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Path to the folder containing images (JPEG, PNG, WEBP, BMP, TIFF, GIF, AVIF, etc.).",
                    },
                ),
                "image_index": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 999999,
                        "step": 1,
                        "control_after_generate": True,
                        "tooltip": "0-based image index. Set control_after_generate to 'increment' (or click 'Queue All Remaining Images').",
                    },
                ),
                "sort_method": (
                    FOLDER_SORT_METHODS,
                    {
                        "default": "natural_alphabetical",
                        "tooltip": "How images in the folder are ordered across queue passes.",
                    },
                ),
                "include_subfolders": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Recursively scan subfolders inside folder_path.",
                    },
                ),
                "skip_existing_txt": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Skip images that already have a non-empty companion <image_name>.txt file next to them.",
                    },
                ),
                "loop_index": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "When enabled, wraps image_index modulo total images; otherwise clamps at the last image.",
                    },
                ),
            },
            "optional": {
                "filename_filter": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional substring or glob filter (e.g. '*.webp' or 'V3-Vision').",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 42,
                        "min": 0,
                        "max": 0x7FFFFFFF,
                        "tooltip": "Seed used when sort_method is set to 'random_seeded'.",
                    },
                ),
                "status_text": (
                    "STRING",
                    {
                        "default": "Enter a folder_path and click '🔍 Scan Folder & Count Queues'.",
                        "multiline": True,
                        "tooltip": "Live folder scan and queue progress readout.",
                    },
                ),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        folder_path: str = "",
        image_index: int = 0,
        sort_method: str = "natural_alphabetical",
        include_subfolders: bool = False,
        skip_existing_txt: bool = False,
        loop_index: bool = False,
        filename_filter: str = "",
        seed: int = 42,
        status_text: str = "",
        unique_id: Any = None,
    ) -> Any:
        try:
            scan = scan_image_folder(
                folder_path=folder_path,
                include_subfolders=include_subfolders,
                skip_existing_txt=skip_existing_txt,
                sort_method=sort_method,
                filename_filter=filename_filter,
                seed=seed,
            )
            files = scan["files"]
            if not files:
                return f"empty:{folder_path}:{include_subfolders}:{skip_existing_txt}"
            active_idx = _resolve_active_index(image_index, len(files), loop_index)
            target = files[active_idx]
            return f"{target}:{_safe_mtime(target)}:{active_idx}:{len(files)}"
        except Exception:
            return float("nan")

    def load_image(
        self,
        folder_path: str,
        image_index: int = 0,
        sort_method: str = "natural_alphabetical",
        include_subfolders: bool = False,
        skip_existing_txt: bool = False,
        loop_index: bool = False,
        filename_filter: str = "",
        seed: int = 42,
        status_text: str = "",
        unique_id: Any = None,
    ):
        scan = scan_image_folder(
            folder_path=folder_path,
            include_subfolders=bool(include_subfolders),
            skip_existing_txt=bool(skip_existing_txt),
            sort_method=sort_method,
            filename_filter=filename_filter,
            seed=int(seed),
        )
        info = _build_folder_scan_status(
            scan,
            image_index=int(image_index),
            loop_index=bool(loop_index),
            executing=True,
        )
        _send_node_feedback(unique_id, "status_text", info["status_text"])

        files: list[Path] = scan["files"]
        if not files:
            raise ValueError(info["status_text"])

        active_idx: int = info["active_index"]
        active_file: Path = files[active_idx]
        image_tensor, mask_tensor = _load_pil_image_as_tensor_and_mask(active_file)

        return (
            image_tensor,
            mask_tensor,
            active_file.stem,
            active_file.name,
            str(active_file),
            str(active_file.parent),
            int(active_idx),
            int(scan["queues_needed"]),
            int(info["remaining_queues"]),
            info["queue_summary"],
        )


# ---------------------------------------------------------------------------
# Node 2: ZiggartVisionPromptTxtSaver
# ---------------------------------------------------------------------------


def format_vision_prompt_text(
    text: str,
    flatten_to_single_line: bool = True,
    clean_markdown_formatting: bool = False,
    line_prefix: str = "",
    line_suffix: str = "",
) -> str:
    """
    Cleans and optionally flattens a Vision LLM output prompt into a single line with zero
    internal line breaks or empty lines (matching the Krea2 one-prompt-per-line format).
    """
    cleaned = strip_thinking_tags(str(text or "")).strip()
    if not cleaned:
        return ""

    if clean_markdown_formatting:
        processed_lines: list[str] = []
        for raw_line in cleaned.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            if _MD_HEADER_ONLY_LINE_RE.match(stripped):
                continue
            line = _MD_HEADING_PREFIX_RE.sub("", stripped)
            line = _MD_BULLET_BOLD_LABEL_RE.sub("", line)
            line = _MD_BULLET_PREFIX_RE.sub("", line)
            line = _MD_BOLD_INLINE_LABEL_RE.sub("", line)
            line = _MD_EMPHASIS_RE.sub(r"\2", line)
            line = line.replace("**", "").strip()
            if line:
                processed_lines.append(line)
        cleaned = "\n".join(processed_lines)

    if flatten_to_single_line:
        cleaned = " ".join(cleaned.split())
    else:
        non_empty_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        cleaned = "\n".join(non_empty_lines)

    if not cleaned:
        return ""

    prefix = str(line_prefix or "")
    suffix = str(line_suffix or "")
    if flatten_to_single_line:
        prefix = " ".join(prefix.split())
        suffix = " ".join(suffix.split())
        parts = [p for p in (prefix, cleaned, suffix) if p]
        return " ".join(parts).strip()

    return f"{prefix}{cleaned}{suffix}".strip()


def _resolve_output_folder(output_folder: str, source_image_path: str = "") -> Path:
    cleaned = (output_folder or "").strip().strip('"').strip("'")
    if cleaned:
        path = Path(os.path.expanduser(cleaned))
        if not path.is_absolute() and folder_paths is not None:
            get_out_dir = getattr(folder_paths, "get_output_directory", None)
            if callable(get_out_dir):
                path = Path(get_out_dir()) / path
        resolved_out = _assert_allowed_host_path(path, is_remote=False)
        resolved_out.mkdir(parents=True, exist_ok=True)
        return resolved_out

    src_clean = (source_image_path or "").strip().strip('"').strip("'")
    if src_clean:
        src_path = Path(os.path.expanduser(src_clean))
        if src_path.is_dir():
            resolved_src = _assert_allowed_host_path(src_path, is_remote=False)
            resolved_src.mkdir(parents=True, exist_ok=True)
            return resolved_src
        if src_path.parent and str(src_path.parent) not in ("", "."):
            resolved_parent = _assert_allowed_host_path(src_path.parent, is_remote=False)
            resolved_parent.mkdir(parents=True, exist_ok=True)
            return resolved_parent

    if folder_paths is not None:
        get_out_dir = getattr(folder_paths, "get_output_directory", None)
        if callable(get_out_dir):
            out = Path(get_out_dir()).resolve()
            out.mkdir(parents=True, exist_ok=True)
            return out

    fallback = Path.cwd() / "output"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback.resolve()


def _sanitize_filename(name: str, default: str = "all_prompts_krea2.txt") -> str:
    raw = (name or "").replace("\\", "/").strip()
    leaf = raw.rsplit("/", 1)[-1].strip()
    leaf = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", leaf).strip(" .")
    if not leaf or leaf in (".", ".."):
        return default
    return leaf


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _read_existing_nonempty_lines(file_path: Path) -> list[str]:
    if not file_path.is_file():
        return []
    with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
        return [line.rstrip("\r\n") for line in fh if line.strip()]


class ZiggartVisionPromptTxtSaver:
    """
    Takes the prompt output from GGUF Vision Prompt, optionally flattens multiline/markdown
    descriptions into a single clean line, and appends a new line to a master .txt file
    on every queue pass (with optional per-image sidecar .txt saving).
    """

    DESCRIPTION = (
        "Receives prompt text from GGUF Vision Prompt, optionally converts multi-line or markdown "
        "descriptions into a single line, and appends each prompt as a new line in a master .txt "
        "file (guaranteed 1 prompt = 1 line, 0 empty lines)."
    )
    CATEGORY = "Ziggart/LLM"
    FUNCTION = "save_prompt"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "STRING", "INT", "STRING")
    RETURN_NAMES = (
        "formatted_prompt",
        "master_file_path",
        "total_lines_in_file",
        "status_report",
    )
    OUTPUT_TOOLTIPS = (
        "The cleaned/flattened prompt text.",
        "Full path to the master .txt file.",
        "Total non-empty prompt lines currently stored in the master .txt file.",
        "Detailed status report of the save operation.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt_text": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "forceInput": True,
                        "tooltip": "Connect the 'answer' output from GGUF Vision Prompt.",
                    },
                ),
                "output_folder": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Destination folder for the master .txt file. If left blank, uses source_image_path's folder or ComfyUI's output folder.",
                    },
                ),
                "master_filename": (
                    "STRING",
                    {
                        "default": "all_prompts_krea2.txt",
                        "tooltip": "Filename for the consolidated .txt file ('.txt' is added automatically if omitted).",
                    },
                ),
                "write_mode": (
                    TXT_WRITE_MODES,
                    {
                        "default": "append_new_line",
                        "tooltip": "'append_new_line' adds a new line on each queue pass; 'overwrite_file' replaces the file.",
                    },
                ),
                "flatten_to_single_line": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Collapses multiline Vision prompts and line breaks into a single line (1 prompt = 1 line, 0 empty lines).",
                    },
                ),
                "clean_markdown_formatting": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Strips Markdown section headers (**Attire:**, ### Heading), bullet points (- ), and bold/italic markers before flattening.",
                    },
                ),
                "skip_duplicate_lines": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Prevents writing a prompt line if the exact same line is already present in the master .txt file.",
                    },
                ),
                "save_individual_sidecar_txt": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Also saves an individual <image_name>.txt file per pass (works with skip_existing_txt on the Folder Loader).",
                    },
                ),
            },
            "optional": {
                "line_prefix": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional text prepended to every prompt line before saving.",
                    },
                ),
                "line_suffix": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional text appended to every prompt line before saving.",
                    },
                ),
                "source_image_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional: connect 'file_path' (or 'filename_stem') from Ziggart Folder Image Batch & Queue Loader.",
                    },
                ),
                "status_text": (
                    "STRING",
                    {
                        "default": "Ready to save Vision prompts line-by-line.",
                        "multiline": True,
                        "tooltip": "Live readout of saved line count and file destination.",
                    },
                ),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        prompt_text: str = "",
        output_folder: str = "",
        master_filename: str = "all_prompts_krea2.txt",
        write_mode: str = "append_new_line",
        flatten_to_single_line: bool = True,
        clean_markdown_formatting: bool = False,
        skip_duplicate_lines: bool = True,
        save_individual_sidecar_txt: bool = False,
        line_prefix: str = "",
        line_suffix: str = "",
        source_image_path: str = "",
        status_text: str = "",
        unique_id: Any = None,
    ) -> Any:
        try:
            dest_candidate: Path | None = None
            out_clean = (output_folder or "").strip().strip('"').strip("'")
            src_clean = (source_image_path or "").strip().strip('"').strip("'")
            if out_clean:
                p = Path(os.path.expanduser(out_clean))
                if not p.is_absolute() and folder_paths is not None and hasattr(folder_paths, "get_output_directory"):
                    p = Path(folder_paths.get_output_directory()) / p
                dest_candidate = _assert_allowed_host_path(p, is_remote=False)
            elif src_clean:
                sp = Path(os.path.expanduser(src_clean))
                dest_candidate = _assert_allowed_host_path(
                    sp if sp.is_dir() else sp.parent, is_remote=False
                )
            elif folder_paths is not None and hasattr(folder_paths, "get_output_directory"):
                dest_candidate = Path(folder_paths.get_output_directory()).resolve()
            else:
                dest_candidate = (Path.cwd() / "output").resolve()

            fname = _sanitize_filename(master_filename, "all_prompts_krea2.txt")
            if not fname.lower().endswith(".txt"):
                fname += ".txt"
            master_path = (dest_candidate / fname).resolve()
            master_mtime = _safe_mtime(master_path) if master_path.is_file() else 0.0
            src_mtime = 0.0
            if src_clean:
                sp = _assert_allowed_host_path(src_clean, is_remote=False)
                if sp.exists():
                    src_mtime = _safe_mtime(sp)

            payload = {
                "prompt_text": prompt_text,
                "dest": str(dest_candidate),
                "master_path": str(master_path),
                "master_mtime": master_mtime,
                "src_mtime": src_mtime,
                "write_mode": write_mode,
                "flatten_to_single_line": bool(flatten_to_single_line),
                "clean_markdown_formatting": bool(clean_markdown_formatting),
                "skip_duplicate_lines": bool(skip_duplicate_lines),
                "save_individual_sidecar_txt": bool(save_individual_sidecar_txt),
                "line_prefix": line_prefix,
                "line_suffix": line_suffix,
                "source_image_path": source_image_path,
            }
            return hashlib.sha256(
                json.dumps(payload, sort_keys=True, default=str).encode("utf-8", errors="replace")
            ).hexdigest()
        except Exception:
            return float("nan")

    def save_prompt(
        self,
        prompt_text: str,
        output_folder: str = "",
        master_filename: str = "all_prompts_krea2.txt",
        write_mode: str = "append_new_line",
        flatten_to_single_line: bool = True,
        clean_markdown_formatting: bool = False,
        skip_duplicate_lines: bool = True,
        save_individual_sidecar_txt: bool = False,
        line_prefix: str = "",
        line_suffix: str = "",
        source_image_path: str = "",
        status_text: str = "",
        unique_id: Any = None,
    ):
        raw_text = str(prompt_text or "").strip()
        if "\n\n---\n\n" in raw_text:
            raw_segments = [seg for seg in raw_text.split("\n\n---\n\n") if seg.strip()]
        else:
            raw_segments = [raw_text] if raw_text else []

        formatted_entries: list[str] = []
        for seg in raw_segments:
            formatted = format_vision_prompt_text(
                seg,
                flatten_to_single_line=bool(flatten_to_single_line),
                clean_markdown_formatting=bool(clean_markdown_formatting),
                line_prefix=line_prefix,
                line_suffix=line_suffix,
            )
            if formatted:
                formatted_entries.append(formatted)

        dest_dir = _resolve_output_folder(output_folder, source_image_path)
        fname = _sanitize_filename(master_filename, "all_prompts_krea2.txt")
        if not fname.lower().endswith(".txt"):
            fname += ".txt"
        master_path = (dest_dir / fname).resolve()
        if not master_path.is_relative_to(dest_dir.resolve()):
            raise ValueError(f"master_filename escapes output directory: {master_filename}")
        master_path.parent.mkdir(parents=True, exist_ok=True)

        existing_lines = (
            []
            if write_mode == "overwrite_file"
            else _read_existing_nonempty_lines(master_path)
        )
        existing_set = set(existing_lines)
        existing_joined = "\n".join(existing_lines)

        added_count = 0
        skipped_dup_count = 0
        for entry in formatted_entries:
            if flatten_to_single_line:
                if skip_duplicate_lines and entry in existing_set:
                    skipped_dup_count += 1
                    continue
                existing_lines.append(entry)
                existing_set.add(entry)
                added_count += 1
            else:
                entry_lines = [ln for ln in entry.splitlines() if ln.strip()]
                candidate_block = "\n".join(entry_lines)
                if skip_duplicate_lines and candidate_block and (
                    candidate_block in existing_set
                    or f"\n{candidate_block}\n" in f"\n{existing_joined}\n"
                ):
                    skipped_dup_count += 1
                    continue
                existing_lines.extend(entry_lines)
                existing_set.add(candidate_block)
                existing_joined = (existing_joined + "\n" + candidate_block) if existing_joined else candidate_block
                added_count += len(entry_lines)

        # Write with zero empty lines and trailing newline
        final_content = "\n".join(ln for ln in existing_lines if ln.strip())
        if final_content:
            final_content += "\n"
        _write_text_atomic(master_path, final_content)

        total_lines = len([ln for ln in existing_lines if ln.strip()])
        combined_formatted = "\n".join(formatted_entries)

        sidecar_saved_path = ""
        if save_individual_sidecar_txt and combined_formatted:
            sidecar_path = _resolve_sidecar_txt_path(
                dest_dir=dest_dir,
                source_image_path=source_image_path,
                master_stem=master_path.stem,
                line_number=total_lines,
            )
            _write_text_atomic(sidecar_path, combined_formatted + "\n")
            sidecar_saved_path = str(sidecar_path)

        preview_snippet = (
            combined_formatted[:120] + ("..." if len(combined_formatted) > 120 else "")
            if combined_formatted
            else "(empty input)"
        )
        action_label = (
            f"✅ Saved {added_count} new line(s)"
            if added_count > 0
            else (
                f"⏭️ Skipped duplicate line"
                if skipped_dup_count > 0
                else "⚠️ Empty prompt (nothing written)"
            )
        )
        sidecar_note = f"\n📄 Sidecar: {sidecar_saved_path}" if sidecar_saved_path else ""
        report = (
            f"{action_label} | Total Lines in File: {total_lines}\n"
            f"📁 Master File: {master_path}{sidecar_note}\n"
            f"📝 Last Line: {preview_snippet}"
        )
        _send_node_feedback(unique_id, "status_text", report)

        return {
            "ui": {"text": [report]},
            "result": (
                combined_formatted,
                str(master_path),
                int(total_lines),
                report,
            ),
        }


def _resolve_sidecar_txt_path(
    dest_dir: Path,
    source_image_path: str,
    master_stem: str,
    line_number: int,
) -> Path:
    dest_root = dest_dir.resolve()
    src_clean = (source_image_path or "").strip().strip('"').strip("'")
    if src_clean:
        src_p = Path(os.path.expanduser(src_clean))
        if src_p.is_absolute():
            validated_src = _assert_allowed_host_path(src_p, is_remote=False)
            if validated_src.parent and validated_src.parent.is_dir():
                candidate = (validated_src.parent / f"{validated_src.stem}.txt").resolve()
                return _assert_allowed_host_path(candidate, is_remote=False)
        else:
            norm_parts = Path(src_clean.replace("\\", "/")).parts
            if ".." in src_p.parts or ".." in norm_parts:
                raise ValueError(f"Relative sidecar path escapes destination directory: {source_image_path}")

            if (
                src_p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
                and src_p.parent
                and str(src_p.parent) not in ("", ".")
            ):
                parent_in_dest = (dest_root / src_p.parent).resolve()
                if parent_in_dest.is_dir() and parent_in_dest.is_relative_to(dest_root):
                    candidate = (parent_in_dest / f"{src_p.stem}.txt").resolve()
                elif src_p.parent.is_dir():
                    candidate = (src_p.parent / f"{src_p.stem}.txt").resolve()
                else:
                    candidate = None
                if candidate is not None:
                    if not candidate.is_relative_to(dest_root):
                        raise ValueError(
                            f"Relative sidecar path escapes destination directory: {source_image_path}"
                        )
                    return _assert_allowed_host_path(candidate, is_remote=False)

        stem = (src_p.stem or src_clean).strip()
        if not stem or stem in (".", ".."):
            raise ValueError(f"Invalid sidecar filename stem: {source_image_path}")
        candidate = (dest_root / f"{stem}.txt").resolve()
        if not candidate.is_relative_to(dest_root):
            raise ValueError(f"Relative sidecar path escapes destination directory: {source_image_path}")
        return candidate

    idx = max(1, int(line_number))
    candidate = (dest_root / f"{master_stem}__{idx:05d}.txt").resolve()
    while candidate.exists():
        idx += 1
        candidate = (dest_root / f"{master_stem}__{idx:05d}.txt").resolve()
    if not candidate.is_relative_to(dest_root):
        raise ValueError(f"Sidecar path escapes destination directory: {candidate}")
    return candidate


_VLM_BOILERPLATE_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:sure[!,.]?\s*)?(?:here\s+is|this\s+is)\s+(?:a\s+|the\s+)?(?:detailed\s+|concise\s+|visual\s+)?(?:description|caption|prompt|analysis)(?:\s+of\s+the\s+(?:image|picture|photo|scene))?\s*[:\-–—]\s*"
    r"|(?:in\s+this\s+(?:image|picture|photo|scene|frame|shot)\s*[,:\-–—]?\s*(?:we\s+see\s+|there\s+is\s+)?)"
    r"|(?:the\s+(?:image|picture|photo|scene|illustration)\s+(?:shows|depicts|features|presents|portrays|captures)\s+)"
    r"|(?:this\s+(?:image|picture|photo|scene|illustration)\s+(?:shows|depicts|features|presents|portrays|captures)\s+)"
    r")+",
    re.IGNORECASE,
)


def _estimate_caption_tokens(text: str) -> int:
    """Fast token estimator for CLIP / Qwen3VL / T5 captions."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    words = re.findall(r"\w+|[^\w\s]", cleaned)
    return max(1, int(round(len(words) * 1.12)))


def _inject_trigger_words(
    working: str,
    trigger_word_prefix: str = "",
    trigger_word_suffix: str = "",
    format_mode: str = "keep_original",
) -> str:
    """Idempotently inject prefix/suffix trigger words using word/delimiter boundaries."""
    pref = (trigger_word_prefix or "").strip().strip(",")
    suff = (trigger_word_suffix or "").strip().strip(",")
    if pref:
        pref_re = re.compile(r"^" + re.escape(pref) + r"(?=$|[\s,.:;!?)\]}])", re.IGNORECASE)
        if not working:
            working = pref
        elif not pref_re.match(working):
            sep = ", " if not pref.endswith((".", ",", ":")) else " "
            working = f"{pref}{sep}{working}"
    if suff:
        suff_re = re.compile(r"(?:^|[\s,;:(\[{])" + re.escape(suff) + r"$", re.IGNORECASE)
        trimmed_end = working.rstrip(".!? ")
        if not working:
            working = suff
        elif not suff_re.search(trimmed_end):
            if format_mode == "natural_prose" and working.endswith("."):
                working = f"{working[:-1]}, {suff}."
            else:
                working = f"{working.rstrip(', ')}, {suff}"
    return working


def curate_single_caption_text(
    raw_text: str,
    *,
    trigger_word_prefix: str = "",
    trigger_word_suffix: str = "",
    strip_vlm_boilerplate: bool = True,
    clean_markdown: bool = True,
    find_and_replace_rules: str = "",
    banned_phrases: str = "",
    format_mode: str = "keep_original",
    flatten_to_single_line: bool = True,
) -> tuple[str, dict[str, Any]]:
    """
    Cleans, normalizes, and injects trigger words into a single dataset caption string.
    Returns (curated_text, metadata_dict).
    """
    working = format_vision_prompt_text(
        raw_text or "",
        flatten_to_single_line=bool(flatten_to_single_line),
        clean_markdown_formatting=bool(clean_markdown),
    )

    boilerplate_stripped = False
    if strip_vlm_boilerplate and working:
        new_working = _VLM_BOILERPLATE_PREFIX_RE.sub("", working).strip()
        if new_working and new_working != working:
            boilerplate_stripped = True
            working = new_working

    replacements_applied = 0
    if find_and_replace_rules and find_and_replace_rules.strip():
        for raw_rule in find_and_replace_rules.splitlines():
            rule = raw_rule.strip()
            if not rule or rule.startswith("#"):
                continue
            sep = "->" if "->" in rule else ("=>" if "=>" in rule else ("=" if "=" in rule else None))
            if not sep:
                continue
            src_pat, dst_val = rule.split(sep, 1)
            src_pat = src_pat.strip()
            dst_val = dst_val.strip()
            if not src_pat:
                continue
            pattern = re.compile(re.escape(src_pat), re.IGNORECASE)
            updated, n_subs = pattern.subn(lambda _m, rep=dst_val: rep, working)
            if n_subs > 0:
                replacements_applied += n_subs
                working = updated

    banned_removed = 0
    if banned_phrases and banned_phrases.strip():
        phrases = sorted(
            {
                p.strip()
                for line in banned_phrases.splitlines()
                for p in line.split(",")
                if p.strip()
            },
            key=len,
            reverse=True,
        )
        for phrase in phrases:
            pat = re.compile(
                r"(?:^|(?<=[\s,;:(\[\"\']))" + re.escape(phrase) + r"(?=$|[\s,;.:!?)\]\}\"\'])",
                re.IGNORECASE,
            )
            updated, n_rem = pat.subn("", working)
            if n_rem > 0:
                banned_removed += n_rem
                working = updated

    # Collapse repeated punctuation and whitespace left after removals
    if flatten_to_single_line:
        working = re.sub(r"\s*,\s*(?:,\s*)+", ", ", working)
        working = re.sub(r"\s{2,}", " ", working).strip(" ,;-")
    else:
        cleaned_lines = [
            re.sub(r"[ \t]{2,}", " ", re.sub(r"[ \t]*,[ \t]*(?:,[ \t]*)+", ", ", ln)).strip(" ,;-")
            for ln in working.splitlines()
        ]
        working = "\n".join(ln for ln in cleaned_lines if ln)

    if format_mode == "normalized_tags" and working:
        raw_tags = [t.strip(" .") for t in working.split(",") if t.strip(" .")]
        dedup_tags: list[str] = []
        seen_t: set[str] = set()
        for t in raw_tags:
            low_t = t.lower()
            if low_t not in seen_t:
                seen_t.add(low_t)
                dedup_tags.append(t)
        working = ", ".join(dedup_tags)
    elif format_mode == "natural_prose" and working:
        working = working[0].upper() + working[1:] if len(working) > 1 else working.upper()
        if not working.endswith((".", "!", "?")):
            working += "."

    working = _inject_trigger_words(
        working,
        trigger_word_prefix=trigger_word_prefix,
        trigger_word_suffix=trigger_word_suffix,
        format_mode=format_mode,
    )

    tok_count = _estimate_caption_tokens(working)
    clip_chunks = max(1, (tok_count + 74) // 75) if tok_count > 0 else 0
    return working, {
        "boilerplate_stripped": boilerplate_stripped,
        "replacements_applied": replacements_applied,
        "banned_removed": banned_removed,
        "estimated_tokens": tok_count,
        "clip_77_chunks": clip_chunks,
    }


def _render_dataset_curator_contact_sheet(
    items: list[dict[str, Any]],
    summary_stats: dict[str, Any],
    max_token_budget: int,
    max_tiles: int = 16,
) -> Any:
    """
    Renders a visual QA contact sheet [1, H, W, 3] displaying dataset image thumbnails,
    token count badges (green=OK, amber=near budget, red=over budget or missing),
    and a top summary banner.
    """
    shown = items[: max(1, min(36, int(max_tiles)))]
    n = len(shown)
    cols = max(1, min(4, int(np.ceil(np.sqrt(max(1, n))))))
    rows = max(1, int(np.ceil(max(1, n) / float(cols))))
    tile_w, tile_h = 220, 220
    header_h = 54
    canvas_w = max(440, cols * tile_w)
    canvas_h = header_h + rows * tile_h

    sheet = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 28))
    draw = ImageDraw.Draw(sheet)

    # Top Summary Banner
    draw.rectangle([0, 0, canvas_w, header_h], fill=(28, 32, 46))
    title_line = (
        f"ZIGGART DATASET QA | Images: {summary_stats.get('total_images', 0)} | "
        f"Captioned: {summary_stats.get('captioned_count', 0)} | "
        f"Missing: {summary_stats.get('missing_txt_count', 0)}"
    )
    sub_line = (
        f"Avg Tokens: {summary_stats.get('avg_tokens', 0):.1f} (Budget: {max_token_budget}) | "
        f"Over Budget: {summary_stats.get('over_budget_count', 0)} | "
        f"Duplicates: {summary_stats.get('duplicate_caption_count', 0)} | "
        f"Mode: {summary_stats.get('write_mode', 'dry_run')}"
    )
    draw.text((12, 8), title_line, fill=(235, 242, 255))
    draw.text((12, 28), sub_line, fill=(148, 163, 184))

    for idx, rec in enumerate(shown):
        r = idx // cols
        c = idx % cols
        x0 = c * tile_w
        y0 = header_h + r * tile_h
        pad = 6
        box_w = tile_w - pad * 2
        box_h = tile_h - pad * 2

        try:
            with Image.open(rec["image_path"]) as im:
                im_rgb = ImageOps.exif_transpose(im).convert("RGB")
                im_thumb = ImageOps.fit(im_rgb, (box_w, box_h), method=Image.Resampling.BILINEAR)
        except Exception:
            im_thumb = Image.new("RGB", (box_w, box_h), (40, 44, 58))

        sheet.paste(im_thumb, (x0 + pad, y0 + pad))

        toks = int(rec.get("estimated_tokens", 0))
        missing = bool(rec.get("missing_sidecar", False))
        if missing or toks == 0:
            badge_col = (225, 65, 85)
            status_tag = "MISSING TXT"
        elif toks > max_token_budget:
            badge_col = (235, 75, 75)
            status_tag = f"{toks} tok (OVER)"
        elif toks > int(max_token_budget * 0.85):
            badge_col = (235, 175, 50)
            status_tag = f"{toks} tok (HIGH)"
        else:
            badge_col = (45, 195, 115)
            status_tag = f"{toks} tok (OK)"

        draw.rectangle(
            [x0 + pad, y0 + pad, x0 + pad + box_w, y0 + pad + box_h],
            outline=badge_col,
            width=2,
        )
        draw.rectangle(
            [x0 + pad, y0 + pad, x0 + pad + min(box_w, 130), y0 + pad + 20],
            fill=badge_col,
        )
        draw.text((x0 + pad + 5, y0 + pad + 4), status_tag, fill=(12, 14, 20))

        # Bottom filename & caption snippet strip
        draw.rectangle(
            [x0 + pad, y0 + pad + box_h - 36, x0 + pad + box_w, y0 + pad + box_h],
            fill=(14, 16, 24),
        )
        fname_short = Path(rec["image_path"]).name[:26]
        cap_short = (rec.get("curated_caption") or "[No caption]")[:30]
        draw.text((x0 + pad + 5, y0 + pad + box_h - 33), fname_short, fill=(226, 232, 240))
        draw.text((x0 + pad + 5, y0 + pad + box_h - 17), cap_short, fill=(148, 163, 184))

    arr = np.asarray(sheet, dtype=np.float32) / 255.0
    batch = arr[None, ...]
    if torch is not None:
        return torch.from_numpy(batch)
    return batch


class ZiggartDatasetCaptionCuratorAndTriggerInjector:
    """
    Dataset Caption Curator, Trigger Word Injector & Token QA Inspector for LoRA / Finetuning datasets.
    Scans a folder of images + .txt sidecars, strips VLM boilerplate phrases, applies search/replace
    and banned-phrase rules, injects trigger words idempotently, audits CLIP/Qwen3VL token budgets,
    and outputs a visual QA Contact Sheet + JSON report.
    """

    DESCRIPTION = (
        "Batch Dataset Caption Curator & Trigger Injector for LoRA / Model training folders. "
        "Scans images + .txt sidecars, strips VLM boilerplate ('In this image...'), injects trigger words "
        "without duplication, enforces token budgets, flags missing/duplicate captions, and renders a QA contact sheet."
    )
    CATEGORY = "Ziggart/LLM"
    FUNCTION = "curate_dataset"
    OUTPUT_NODE = True
    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "INT")
    RETURN_NAMES = (
        "qa_contact_sheet",
        "curated_captions_joined",
        "qa_report_json",
        "processed_count",
    )
    OUTPUT_TOOLTIPS = (
        "Visual QA Contact Sheet showing dataset thumbnails with color-coded token budget & sidecar status badges.",
        "All curated captions joined one-per-line (ready for wildcard files or master prompt lists).",
        "Structured JSON QA report detailing token stats, missing sidecars, duplicates, and over-budget files.",
        "Total number of dataset captions processed.",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "folder_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Path to dataset folder containing images and .txt sidecar captions.",
                    },
                ),
                "write_mode": (
                    [
                        "dry_run_preview_only",
                        "write_in_place_atomic",
                        "export_to_output_folder",
                    ],
                    {
                        "default": "dry_run_preview_only",
                        "tooltip": "dry_run_preview_only: inspects without modifying files. write_in_place_atomic: atomically updates .txt sidecars beside images. export_to_output_folder: writes curated .txt files to output_folder_override.",
                    },
                ),
                "trigger_word_prefix": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional LoRA trigger word or style tag prepended to every caption (idempotent: never duplicated if already present).",
                    },
                ),
                "trigger_word_suffix": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional trigger word or quality suffix appended to every caption.",
                    },
                ),
                "strip_vlm_boilerplate": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Removes meta VLM openings like 'In this image, we see...', 'The image shows...', 'Here is a description:'.",
                    },
                ),
                "clean_markdown": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Strips Markdown headers, bold markers, and bullet formatting.",
                    },
                ),
                "format_mode": (
                    ["keep_original", "natural_prose", "normalized_tags"],
                    {
                        "default": "keep_original",
                        "tooltip": "keep_original: preserves prose/tags. natural_prose: capitalizes & adds period. normalized_tags: deduplicates comma-separated tags.",
                    },
                ),
                "max_token_budget": (
                    "INT",
                    {
                        "default": 225,
                        "min": 30,
                        "max": 2048,
                        "step": 5,
                        "tooltip": "Token budget threshold used to flag over-length captions in the QA report and contact sheet.",
                    },
                ),
                "include_subfolders": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "find_and_replace_rules": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "One rule per line using 'old -> new' or 'old = new' syntax.",
                    },
                ),
                "banned_phrases": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Comma- or newline-separated phrases to strip from all captions.",
                    },
                ),
                "default_caption_if_missing": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional fallback caption used when an image has no .txt sidecar file.",
                    },
                ),
                "output_folder_override": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Target directory when write_mode is 'export_to_output_folder'.",
                    },
                ),
                "max_preview_tiles": (
                    "INT",
                    {"default": 16, "min": 4, "max": 36, "step": 4},
                ),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        folder_path: str = "",
        write_mode: str = "dry_run_preview_only",
        trigger_word_prefix: str = "",
        trigger_word_suffix: str = "",
        strip_vlm_boilerplate: bool = True,
        clean_markdown: bool = True,
        format_mode: str = "keep_original",
        max_token_budget: int = 225,
        include_subfolders: bool = False,
        find_and_replace_rules: str = "",
        banned_phrases: str = "",
        default_caption_if_missing: str = "",
        output_folder_override: str = "",
        max_preview_tiles: int = 16,
    ) -> Any:
        try:
            return _compute_folder_digest(
                folder_path=folder_path,
                include_subfolders=bool(include_subfolders),
                skip_existing_txt=False,
                params={
                    "write_mode": write_mode,
                    "trigger_word_prefix": trigger_word_prefix,
                    "trigger_word_suffix": trigger_word_suffix,
                    "strip_vlm_boilerplate": bool(strip_vlm_boilerplate),
                    "clean_markdown": bool(clean_markdown),
                    "format_mode": format_mode,
                    "max_token_budget": int(max_token_budget),
                    "include_subfolders": bool(include_subfolders),
                    "find_and_replace_rules": find_and_replace_rules,
                    "banned_phrases": banned_phrases,
                    "default_caption_if_missing": default_caption_if_missing,
                    "output_folder_override": output_folder_override,
                    "max_preview_tiles": int(max_preview_tiles),
                },
            )
        except Exception:
            return float("nan")

    def curate_dataset(
        self,
        folder_path: str,
        write_mode: str = "dry_run_preview_only",
        trigger_word_prefix: str = "",
        trigger_word_suffix: str = "",
        strip_vlm_boilerplate: bool = True,
        clean_markdown: bool = True,
        format_mode: str = "keep_original",
        max_token_budget: int = 225,
        include_subfolders: bool = False,
        find_and_replace_rules: str = "",
        banned_phrases: str = "",
        default_caption_if_missing: str = "",
        output_folder_override: str = "",
        max_preview_tiles: int = 16,
    ) -> tuple[Any, str, str, int]:
        scan = scan_image_folder(
            folder_path=folder_path,
            include_subfolders=include_subfolders,
            skip_existing_txt=False,
            sort_method="natural_alphabetical",
        )
        image_files: list[Path] = scan["files"]

        export_dir: Path | None = None
        if write_mode == "export_to_output_folder":
            if output_folder_override and output_folder_override.strip():
                export_dir = _assert_allowed_host_path(output_folder_override.strip(), is_remote=False)
            elif folder_paths is not None and hasattr(folder_paths, "get_output_directory"):
                export_dir = (Path(folder_paths.get_output_directory()) / "ziggart_curated_dataset").resolve()
            else:
                export_dir = (scan["resolved_folder"] / "curated_captions").resolve()
            export_dir.mkdir(parents=True, exist_ok=True)

        records: list[dict[str, Any]] = []
        curated_lines: list[str] = []
        caption_counts: dict[str, int] = {}
        token_lengths: list[int] = []
        missing_files: list[str] = []
        over_budget_files: list[dict[str, Any]] = []
        files_written = 0

        for img_p in image_files:
            sidecar_p = img_p.with_suffix(".txt")
            has_sidecar = sidecar_p.is_file()
            raw_caption = ""
            if has_sidecar:
                try:
                    raw_caption = sidecar_p.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    raw_caption = ""

            missing_sidecar = not has_sidecar or not raw_caption
            if missing_sidecar and default_caption_if_missing.strip():
                raw_caption = default_caption_if_missing.strip()
                missing_sidecar = False

            if missing_sidecar:
                missing_files.append(img_p.name)
                records.append(
                    {
                        "image_path": str(img_p),
                        "sidecar_path": str(sidecar_p),
                        "missing_sidecar": True,
                        "curated_caption": "",
                        "estimated_tokens": 0,
                        "clip_77_chunks": 0,
                    }
                )
                continue

            curated_text, meta = curate_single_caption_text(
                raw_caption,
                trigger_word_prefix=trigger_word_prefix,
                trigger_word_suffix=trigger_word_suffix,
                strip_vlm_boilerplate=strip_vlm_boilerplate,
                clean_markdown=clean_markdown,
                find_and_replace_rules=find_and_replace_rules,
                banned_phrases=banned_phrases,
                format_mode=format_mode,
            )

            toks = int(meta["estimated_tokens"])
            token_lengths.append(toks)
            if curated_text:
                curated_lines.append(curated_text)
                norm_cap = curated_text.lower()
                caption_counts[norm_cap] = caption_counts.get(norm_cap, 0) + 1

            if toks > int(max_token_budget):
                over_budget_files.append(
                    {
                        "file": img_p.name,
                        "estimated_tokens": toks,
                        "clip_77_chunks": meta["clip_77_chunks"],
                    }
                )

            target_write_path: Path | None = None
            if write_mode == "write_in_place_atomic":
                target_write_path = sidecar_p
            elif write_mode == "export_to_output_folder" and export_dir is not None:
                if include_subfolders:
                    try:
                        rel_img = img_p.relative_to(scan["resolved_folder"])
                        target_write_path = (export_dir / rel_img).with_suffix(".txt")
                    except ValueError:
                        target_write_path = export_dir / f"{img_p.stem}.txt"
                else:
                    target_write_path = export_dir / f"{img_p.stem}.txt"

            if target_write_path is not None and curated_text:
                _write_text_atomic(target_write_path, curated_text + "\n")
                files_written += 1

            records.append(
                {
                    "image_path": str(img_p),
                    "sidecar_path": str(target_write_path or sidecar_p),
                    "missing_sidecar": False,
                    "curated_caption": curated_text,
                    "estimated_tokens": toks,
                    "clip_77_chunks": meta["clip_77_chunks"],
                    "boilerplate_stripped": meta["boilerplate_stripped"],
                    "replacements_applied": meta["replacements_applied"],
                }
            )

        duplicate_captions = [cap for cap, cnt in caption_counts.items() if cnt > 1]
        avg_tokens = round(float(np.mean(token_lengths)), 2) if token_lengths else 0.0
        min_tokens = int(min(token_lengths)) if token_lengths else 0
        max_tokens = int(max(token_lengths)) if token_lengths else 0

        summary_stats = {
            "folder": str(scan["resolved_folder"]),
            "write_mode": write_mode,
            "total_images": len(image_files),
            "captioned_count": len(token_lengths),
            "missing_txt_count": len(missing_files),
            "files_written": files_written,
            "avg_tokens": avg_tokens,
            "min_tokens": min_tokens,
            "max_tokens": max_tokens,
            "max_token_budget": int(max_token_budget),
            "over_budget_count": len(over_budget_files),
            "duplicate_caption_count": len(duplicate_captions),
            "missing_files": missing_files,
            "over_budget_files": over_budget_files,
        }

        contact_sheet = _render_dataset_curator_contact_sheet(
            records,
            summary_stats=summary_stats,
            max_token_budget=int(max_token_budget),
            max_tiles=int(max_preview_tiles),
        )
        return (
            contact_sheet,
            "\n".join(curated_lines),
            json.dumps(summary_stats, indent=2, ensure_ascii=False),
            len(token_lengths),
        )


class ZiggartBatchFolderVisionCaptioner:
    """
    Single-load batch folder captioner with built-in caption presets, prefix KV caching,
    ComfyUI progress bar, interrupt checking, and resumable atomic sidecar + master TXT saving.
    """

    DESCRIPTION = (
        "Loads the VLM/LLM once and captions an entire folder of images in a single ComfyUI run "
        "using prefix KV caching, built-in caption presets, atomic per-image .txt sidecars, "
        "consolidated master .txt export, and resumable checkpointing."
    )
    CATEGORY = "Ziggart/LLM"
    FUNCTION = "caption_folder"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "STRING", "INT", "INT", "STRING")
    RETURN_NAMES = (
        "master_file_path",
        "captions_joined",
        "processed_count",
        "skipped_count",
        "report_json",
    )
    OUTPUT_TOOLTIPS = (
        "Path to the consolidated master .txt file (if save_master_txt is enabled).",
        "All newly generated captions joined one-per-line.",
        "Number of images captioned in this run.",
        "Number of images skipped due to existing .txt sidecars.",
        "Structured JSON report with counts, presets, and any per-file errors.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        models, projectors = _gguf_files()
        draft_models = _gguf_draft_files()
        return {
            "required": {
                "folder_path": ("STRING", {"default": "", "tooltip": "Folder of images to caption."}),
                "model": (models, {"tooltip": "Language-model GGUF from models/LLM/GGUF."}),
                "mmproj": (projectors, {"tooltip": "Matching mmproj GGUF from models/LLM/GGUF."}),
                "caption_preset": (
                    list(VISION_CAPTION_PRESETS.keys()),
                    {"default": "krea2_qwen3vl_prose"},
                ),
                "verbosity": (["medium", "short", "detailed"], {"default": "medium"}),
                "system_prompt": (
                    "STRING",
                    {
                        "default": "You are an expert image prompt writer. Describe the image accurately as a single cohesive prompt.",
                        "multiline": True,
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "default": "Describe this image in detail as an image generation prompt.",
                        "multiline": True,
                    },
                ),
                "skip_existing_txt": ("BOOLEAN", {"default": True}),
                "include_subfolders": ("BOOLEAN", {"default": False}),
                "save_sidecar_txt": ("BOOLEAN", {"default": True}),
                "save_master_txt": ("BOOLEAN", {"default": True}),
                "master_filename": ("STRING", {"default": "all_prompts_krea2.txt"}),
                "flatten_to_single_line": ("BOOLEAN", {"default": True}),
                "clean_markdown": ("BOOLEAN", {"default": True}),
                "strip_vlm_boilerplate": ("BOOLEAN", {"default": True}),
                "free_vram_after": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "filename_filter": ("STRING", {"default": ""}),
                "max_images": (
                    "INT",
                    {"default": 0, "min": 0, "max": 100000, "tooltip": "0 = process all matching images."},
                ),
                "max_image_dimension": (
                    ["original", "512", "768", "1024", "1536", "2048", "3072", "4096"],
                    {"default": "1536"},
                ),
                "trigger_word_prefix": ("STRING", {"default": ""}),
                "trigger_word_suffix": ("STRING", {"default": ""}),
                "max_tokens": ("INT", {"default": 512, "min": 16, "max": 32768}),
                "temperature": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "top_k": ("INT", {"default": 40, "min": 0, "max": 1000}),
                "seed": ("INT", {"default": 42, "min": -1, "max": 0x7FFFFFFF}),
                "enable_thinking": ("BOOLEAN", {"default": False}),
                "context_size": ("INT", {"default": 8192, "min": 2048, "max": 262144, "step": 1024}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 999}),
                "threads": ("INT", {"default": max(1, (os.cpu_count() or 4) // 2), "min": 1, "max": 256}),
                "flash_attention": ("BOOLEAN", {"default": True}),
                "mmproj_on_gpu": ("BOOLEAN", {"default": True}),
                "unload_comfy_models_before": ("BOOLEAN", {"default": True}),
                "model_path_override": ("STRING", {"default": ""}),
                "mmproj_path_override": ("STRING", {"default": ""}),
                "vlm_config": ("GGUF_VL_MODEL",),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        folder_path: str = "",
        model: str = "",
        mmproj: str = "",
        caption_preset: str = "krea2_qwen3vl_prose",
        verbosity: str = "medium",
        system_prompt: str = "",
        prompt: str = "",
        skip_existing_txt: bool = True,
        include_subfolders: bool = False,
        save_sidecar_txt: bool = True,
        save_master_txt: bool = True,
        master_filename: str = "all_prompts_krea2.txt",
        flatten_to_single_line: bool = True,
        clean_markdown: bool = True,
        strip_vlm_boilerplate: bool = True,
        free_vram_after: bool = True,
        filename_filter: str = "",
        max_images: int = 0,
        max_image_dimension: str = "1536",
        trigger_word_prefix: str = "",
        trigger_word_suffix: str = "",
        max_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.9,
        top_k: int = 40,
        seed: int = 42,
        enable_thinking: bool = False,
        context_size: int = 8192,
        gpu_layers: int = -1,
        threads: int = 4,
        flash_attention: bool = True,
        mmproj_on_gpu: bool = True,
        unload_comfy_models_before: bool = True,
        model_path_override: str = "",
        mmproj_path_override: str = "",
        vlm_config: Any = None,
    ) -> Any:
        try:
            if int(seed) < 0:
                return float("nan")
            return _compute_folder_digest(
                folder_path=folder_path,
                include_subfolders=bool(include_subfolders),
                skip_existing_txt=bool(skip_existing_txt),
                filename_filter=filename_filter,
                params={
                    "model": model,
                    "mmproj": mmproj,
                    "caption_preset": caption_preset,
                    "verbosity": verbosity,
                    "system_prompt": system_prompt,
                    "prompt": prompt,
                    "skip_existing_txt": bool(skip_existing_txt),
                    "include_subfolders": bool(include_subfolders),
                    "save_sidecar_txt": bool(save_sidecar_txt),
                    "save_master_txt": bool(save_master_txt),
                    "master_filename": master_filename,
                    "flatten_to_single_line": bool(flatten_to_single_line),
                    "clean_markdown": bool(clean_markdown),
                    "strip_vlm_boilerplate": bool(strip_vlm_boilerplate),
                    "filename_filter": filename_filter,
                    "max_images": int(max_images),
                    "max_image_dimension": max_image_dimension,
                    "trigger_word_prefix": trigger_word_prefix,
                    "trigger_word_suffix": trigger_word_suffix,
                    "max_tokens": int(max_tokens),
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    "top_k": int(top_k),
                    "seed": int(seed),
                    "enable_thinking": bool(enable_thinking),
                    "context_size": int(context_size),
                    "gpu_layers": int(gpu_layers),
                    "threads": int(threads),
                    "flash_attention": bool(flash_attention),
                    "mmproj_on_gpu": bool(mmproj_on_gpu),
                    "unload_comfy_models_before": bool(unload_comfy_models_before),
                    "model_path_override": model_path_override,
                    "mmproj_path_override": mmproj_path_override,
                    "vlm_config": repr(vlm_config) if vlm_config is not None else "",
                },
            )
        except Exception:
            return float("nan")

    def caption_folder(
        self,
        folder_path: str,
        model: str,
        mmproj: str,
        caption_preset: str = "krea2_qwen3vl_prose",
        verbosity: str = "medium",
        system_prompt: str = "",
        prompt: str = "",
        skip_existing_txt: bool = True,
        include_subfolders: bool = False,
        save_sidecar_txt: bool = True,
        save_master_txt: bool = True,
        master_filename: str = "all_prompts_krea2.txt",
        flatten_to_single_line: bool = True,
        clean_markdown: bool = True,
        strip_vlm_boilerplate: bool = True,
        free_vram_after: bool = True,
        filename_filter: str = "",
        max_images: int = 0,
        max_image_dimension: str = "1536",
        trigger_word_prefix: str = "",
        trigger_word_suffix: str = "",
        max_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.9,
        top_k: int = 40,
        seed: int = 42,
        enable_thinking: bool = False,
        context_size: int = 8192,
        gpu_layers: int = -1,
        threads: int = 4,
        flash_attention: bool = True,
        mmproj_on_gpu: bool = True,
        unload_comfy_models_before: bool = True,
        model_path_override: str = "",
        mmproj_path_override: str = "",
        vlm_config: ModelConfig | None = None,
    ) -> tuple[str, str, int, int, str]:
        scan = scan_image_folder(
            folder_path=folder_path,
            include_subfolders=bool(include_subfolders),
            skip_existing_txt=bool(skip_existing_txt),
            sort_method="natural_alphabetical",
            filename_filter=filename_filter,
        )
        root_dir: Path = scan["resolved_folder"]
        pending_files: list[Path] = list(scan["files"])
        skipped_count = int(scan["skipped_txt_count"])
        if int(max_images) > 0:
            pending_files = pending_files[: int(max_images)]

        master_path_str = ""
        master_path: Path | None = None
        if save_master_txt:
            safe_master = _sanitize_filename(master_filename, "all_prompts_krea2.txt")
            if not safe_master.lower().endswith(".txt"):
                safe_master += ".txt"
            master_path = (root_dir / safe_master).resolve()
            if not master_path.is_relative_to(root_dir.resolve()):
                raise ValueError(f"master_filename escapes folder_path: {master_filename}")
            master_path_str = str(master_path)

        if not pending_files:
            report = {
                "folder": str(root_dir),
                "preset": caption_preset,
                "total_found": scan["total_found"],
                "skipped_count": skipped_count,
                "processed_count": 0,
                "errors": [],
                "status": "nothing_pending",
            }
            return (master_path_str, "", 0, skipped_count, json.dumps(report, indent=2))

        config = _resolve_vlm_node_config(
            model=model,
            mmproj=mmproj,
            model_path_override=model_path_override,
            mmproj_path_override=mmproj_path_override,
            context_size=context_size,
            gpu_layers=gpu_layers,
            threads=threads,
            flash_attention=flash_attention,
            mmproj_on_gpu=mmproj_on_gpu,
            vlm_config=vlm_config,
        )
        eff_system, eff_prompt = _resolve_caption_prompts(
            caption_preset, verbosity, system_prompt, prompt
        )
        maximum = 0 if max_image_dimension == "original" else int(max_image_dimension)

        pbar = None
        try:
            import comfy.utils

            pbar = comfy.utils.ProgressBar(len(pending_files))
        except Exception:
            pbar = None

        existing_master = _read_existing_nonempty_lines(master_path) if master_path else []
        existing_set = set(existing_master)
        generated_captions: list[str] = []
        errors: list[dict[str, str]] = []
        manifest_path = root_dir / ".ziggart_batch_manifest.json"
        processed_count = 0

        try:
            MODEL_MANAGER.load(config, bool(unload_comfy_models_before))
            chunk_size = 4
            for start_idx in range(0, len(pending_files), chunk_size):
                _check_comfy_interrupt()
                chunk_paths = pending_files[start_idx : start_idx + chunk_size]
                messages_batch: list[list[dict[str, Any]]] = []
                valid_paths: list[Path] = []
                chunk_seeds: list[int] = []

                for offset, img_path in enumerate(chunk_paths):
                    _check_comfy_interrupt()
                    try:
                        img_tensor, _ = _load_pil_image_as_tensor_and_mask(img_path)
                        uri = image_to_data_uri(img_tensor[0], maximum)
                        msgs: list[dict[str, Any]] = []
                        if eff_system.strip():
                            msgs.append({"role": "system", "content": eff_system.strip()})
                        msgs.append(
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": eff_prompt},
                                    {"type": "image_url", "image_url": {"url": uri}},
                                ],
                            }
                        )
                        messages_batch.append(msgs)
                        valid_paths.append(img_path)
                        g_idx = start_idx + offset
                        c_seed = int(seed) if int(seed) < 0 else int((int(seed) + g_idx * 13) & 0x7FFFFFFF)
                        chunk_seeds.append(c_seed)
                    except Exception as exc:
                        errors.append({"file": str(img_path), "error": str(exc)})

                if not messages_batch:
                    if pbar is not None:
                        pbar.update(len(chunk_paths))
                    continue

                if hasattr(MODEL_MANAGER, "chat_batch"):
                    raw_outputs = MODEL_MANAGER.chat_batch(
                        messages_batch,
                        max_tokens=int(max_tokens),
                        temperature=float(temperature),
                        top_p=float(top_p),
                        top_k=int(top_k),
                        seeds=chunk_seeds,
                        enable_thinking=bool(enable_thinking),
                    )
                else:
                    raw_outputs = [
                        MODEL_MANAGER.chat(
                            msgs,
                            max_tokens=int(max_tokens),
                            temperature=float(temperature),
                            top_p=float(top_p),
                            top_k=int(top_k),
                            seed=c_seed,
                            enable_thinking=bool(enable_thinking),
                        )
                        for msgs, c_seed in zip(messages_batch, chunk_seeds)
                    ]

                for img_path, raw_out in zip(valid_paths, raw_outputs):
                    if trigger_word_prefix.strip() or trigger_word_suffix.strip() or strip_vlm_boilerplate:
                        curated, _ = curate_single_caption_text(
                            raw_out,
                            trigger_word_prefix=trigger_word_prefix,
                            trigger_word_suffix=trigger_word_suffix,
                            strip_vlm_boilerplate=bool(strip_vlm_boilerplate),
                            clean_markdown=bool(clean_markdown),
                            flatten_to_single_line=bool(flatten_to_single_line),
                        )
                    else:
                        curated = format_vision_prompt_text(
                            raw_out,
                            flatten_to_single_line=bool(flatten_to_single_line),
                            clean_markdown_formatting=bool(clean_markdown),
                        )

                    if curated:
                        generated_captions.append(curated)
                        processed_count += 1
                        if save_sidecar_txt:
                            _write_text_atomic(img_path.with_suffix(".txt"), curated + "\n")
                        if master_path is not None:
                            flat_line = " ".join(curated.splitlines()).strip()
                            if flat_line and flat_line not in existing_set:
                                existing_master.append(flat_line)
                                existing_set.add(flat_line)

                if master_path is not None and existing_master:
                    _write_text_atomic(master_path, "\n".join(existing_master) + "\n")

                try:
                    _write_text_atomic(
                        manifest_path,
                        json.dumps(
                            {
                                "folder": str(root_dir),
                                "preset": caption_preset,
                                "processed_count": processed_count,
                                "skipped_count": skipped_count,
                                "last_file": str(valid_paths[-1]),
                                "updated_at": time.time(),
                            },
                            indent=2,
                        ),
                    )
                except OSError:
                    pass

                if pbar is not None:
                    pbar.update(len(chunk_paths))
        except EmbeddedLlamaError as exc:
            raise RuntimeError(f"Batch Folder Vision Captioner failed: {exc}") from exc
        finally:
            if free_vram_after:
                MODEL_MANAGER.unload()

        report = {
            "folder": str(root_dir),
            "preset": caption_preset,
            "verbosity": verbosity,
            "total_found": scan["total_found"],
            "skipped_count": skipped_count,
            "processed_count": processed_count,
            "master_file_path": master_path_str,
            "errors": errors,
        }
        return (
            master_path_str,
            "\n".join(generated_captions),
            int(processed_count),
            int(skipped_count),
            json.dumps(report, indent=2, ensure_ascii=False),
        )


if (
    PromptServer is not None
    and getattr(PromptServer, "instance", None) is not None
    and web is not None
):

    @PromptServer.instance.routes.post("/ziggart/folder_queue/scan")
    async def ziggart_scan_image_folder_api(request):
        denied = require_local_or_token(request)
        if denied is not None:
            return denied
        try:
            data = await request.json()
            folder_path = str(data.get("folder_path", "") or "")
            include_subfolders = bool(data.get("include_subfolders", False))
            skip_existing_txt = bool(data.get("skip_existing_txt", False))
            sort_method = str(data.get("sort_method", "natural_alphabetical") or "natural_alphabetical")
            filename_filter = str(data.get("filename_filter", "") or "")
            raw_seed = data.get("seed")
            seed = 42 if raw_seed is None or raw_seed == "" else int(raw_seed)
            raw_image_index = data.get("image_index")
            image_index = 0 if raw_image_index is None or raw_image_index == "" else int(raw_image_index)
            loop_index = bool(data.get("loop_index", False))

            is_remote = _is_remote_http_request(request)
            scan = await asyncio.to_thread(
                scan_image_folder,
                folder_path=folder_path,
                include_subfolders=include_subfolders,
                skip_existing_txt=skip_existing_txt,
                sort_method=sort_method,
                filename_filter=filename_filter,
                seed=seed,
                is_remote=is_remote,
            )
            info = _build_folder_scan_status(
                scan,
                image_index=image_index,
                loop_index=loop_index,
                executing=False,
            )
            return web.json_response(
                {
                    "ok": True,
                    "folder": str(scan["resolved_folder"]),
                    "total_found": scan["total_found"],
                    "skipped_txt_count": scan["skipped_txt_count"],
                    "queues_needed": scan["queues_needed"],
                    "active_index": info["active_index"],
                    "remaining_queues": info["remaining_queues"],
                    "remaining_to_queue": info.get("remaining_to_queue", scan["queues_needed"]),
                    "current_filename": info["current_filename"],
                    "status_text": info["status_text"],
                    "queue_summary": info["queue_summary"],
                }
            )
        except PermissionError as exc:
            msg = f"⚠️ {exc}"
            return web.json_response(
                {
                    "ok": False,
                    "error": str(exc),
                    "queues_needed": 0,
                    "remaining_to_queue": 0,
                    "status_text": msg,
                },
                status=403,
            )
        except Exception as exc:
            msg = f"⚠️ {exc}"
            return web.json_response(
                {
                    "ok": False,
                    "error": str(exc),
                    "queues_needed": 0,
                    "remaining_to_queue": 0,
                    "status_text": msg,
                },
                status=200,
            )

    @PromptServer.instance.routes.get("/ziggart/vision_chat/state")
    async def ziggart_vision_chat_state_api(request):
        denied = require_local_or_token(request)
        if denied is not None:
            return denied
        node_id = request.rel_url.query.get("node_id", "")
        return web.json_response({"ok": True, "state": get_vision_chat_state(node_id)})

    @PromptServer.instance.routes.post("/ziggart/vision_chat/action")
    async def ziggart_vision_chat_action_api(request):
        denied = require_local_or_token(request)
        if denied is not None:
            return denied
        try:
            data = await request.json()
            node_id = data.get("node_id", "")
            action = data.get("action", "")
            result = await asyncio.to_thread(submit_vision_chat_action, node_id, action, data)
            return web.json_response(result, status=200)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=200)

    register_ziggart_api_routes(PromptServer.instance)


NODE_CLASS_MAPPINGS = {
    "ZiggartGGUFVisionPrompt": GGUFVisionPrompt,
    "ZiggartGGUFVLMLoader": ZiggartGGUFVLMLoader,
    "ZiggartOpenAIVLMLoader": ZiggartOpenAIVLMLoader,
    "ZiggartGGUFVisionPromptReviser": ZiggartGGUFVisionPromptReviser,
    "ZiggartPromptRevisionGate": ZiggartPromptRevisionGate,
    "ZiggartGGUFVisionPromptChatGate": ZiggartGGUFVisionPromptChatGate,
    "ZiggartFolderImageQueueLoader": ZiggartFolderImageQueueLoader,
    "ZiggartBatchFolderVisionCaptioner": ZiggartBatchFolderVisionCaptioner,
    "ZiggartVisionPromptTxtSaver": ZiggartVisionPromptTxtSaver,
    "ZiggartDatasetCaptionCuratorAndTriggerInjector": ZiggartDatasetCaptionCuratorAndTriggerInjector,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ZiggartGGUFVisionPrompt": "GGUF Vision Prompt",
    "ZiggartGGUFVLMLoader": "GGUF VLM Loader",
    "ZiggartOpenAIVLMLoader": "OpenAI-Compatible VLM Loader (llama-server / Ollama)",
    "ZiggartGGUFVisionPromptReviser": "GGUF Vision Prompt Reviser",
    "ZiggartPromptRevisionGate": "Ziggart Prompt Revision Gate",
    "ZiggartGGUFVisionPromptChatGate": "GGUF Vision Prompt Review & Chat",
    "ZiggartFolderImageQueueLoader": "Ziggart Folder Image Batch & Queue Loader",
    "ZiggartBatchFolderVisionCaptioner": "Ziggart Batch Folder Vision Captioner (Single-Load)",
    "ZiggartVisionPromptTxtSaver": "Ziggart Vision Prompt TXT & Wildcard Line Saver",
    "ZiggartDatasetCaptionCuratorAndTriggerInjector": "Ziggart Dataset Caption Curator & Trigger Injector (QA)",
}
