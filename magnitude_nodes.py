"""ComfyUI nodes for zero-install portable Magnitude SSD-tiered MoE chat & vision models."""

from __future__ import annotations

import base64
import copy
import io
import json
import re
import threading
from typing import Any

import numpy as np
from PIL import Image

if __package__:
    from .embedded_model import (
        EmbeddedLlamaError,
        MODEL_MANAGER,
        ModelConfig,
        VALID_REASONING_EFFORTS,
        strip_thinking_tags,
    )
    from .magnitude_backend import (
        CUSTOM_MAGNITUDE_PRESET,
        MAGNITUDE_CATALOG_PRESETS,
        MAGNITUDE_RUNTIME,
        MagnitudeBackendError,
        resolve_local_gguf_folder,
        resolve_preset_model_id,
        resolve_ssd_root,
        scan_local_gguf_folder,
    )
    from .ziggart.core.vision_session import VisionChatSession
else:
    from embedded_model import (
        EmbeddedLlamaError,
        MODEL_MANAGER,
        ModelConfig,
        VALID_REASONING_EFFORTS,
        strip_thinking_tags,
    )
    from magnitude_backend import (
        CUSTOM_MAGNITUDE_PRESET,
        MAGNITUDE_CATALOG_PRESETS,
        MAGNITUDE_RUNTIME,
        MagnitudeBackendError,
        resolve_local_gguf_folder,
        resolve_preset_model_id,
        resolve_ssd_root,
        scan_local_gguf_folder,
    )
    from ziggart.core.vision_session import VisionChatSession

try:
    from server import PromptServer
    from aiohttp import web
except Exception:
    PromptServer = None
    web = None

try:
    if __package__:
        from .ziggart.core.http_auth import require_local_or_token
    else:
        from ziggart.core.http_auth import require_local_or_token
except Exception:  # pragma: no cover
    def require_local_or_token(request: Any) -> Any:
        return None


_EXTRACT_THINK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE),
    re.compile(r"\[THINK\]([\s\S]*?)\[/THINK\]", re.IGNORECASE),
    re.compile(r"<\|channel\|?>\s*thought\b([\s\S]*?)<\|?channel\|?>", re.IGNORECASE),
    re.compile(
        r"<\|channel\|?>\s*analysis\s*<\|message\|>([\s\S]*?)(?:<\|end\|>|<\|return\|>|(?=<\|start\|>)|(?=<\|channel\|?>))",
        re.IGNORECASE,
    ),
    re.compile(r"<\|?thought\|?>([\s\S]*?)</\|?thought\|?>", re.IGNORECASE),
    re.compile(
        r"<\|start\|>\s*assistant\s+to\s*=\s*self\s*<\|message\|>([\s\S]*?)(?:<\|eom\|>|<\|eot\|>|<\|end\|>|(?=<\|start\|>))",
        re.IGNORECASE,
    ),
    re.compile(
        r"<(atem:[a-z0-9_-]+)\b[^>]*\bto\s*=\s*['\"]?self['\"]?[^>]*>([\s\S]*?)</\1>",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|\n)\s*(?:assistant\s+)?to\s*=\s*self\b([\s\S]*?)(?:^|\n)\s*(?:assistant\s+)?to\s*=\s*user\b\s*:?\s*",
        re.IGNORECASE,
    ),
)
_EXTRACT_UNCLOSED_THINK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<think>([\s\S]*)$", re.IGNORECASE),
    re.compile(r"\[THINK\]([\s\S]*)$", re.IGNORECASE),
    re.compile(r"<\|channel\|?>\s*thought\b([\s\S]*)$", re.IGNORECASE),
    re.compile(r"<\|channel\|?>\s*analysis\s*<\|message\|>([\s\S]*)$", re.IGNORECASE),
    re.compile(r"<\|?thought\|?>([\s\S]*)$", re.IGNORECASE),
    re.compile(
        r"<\|start\|>\s*assistant\s+to\s*=\s*self\s*<\|message\|>([\s\S]*)$",
        re.IGNORECASE,
    ),
)

_CHAT_HISTORY_LOCK = threading.Lock()
_CHAT_HISTORIES: dict[str, list[dict[str, Any]]] = {}
_MAX_HISTORY_MESSAGES = 40  # 20 user/assistant turns
_MAX_BATCH_IMAGES = 4
_DEFAULT_USER_PROMPT = "Describe this image in detail."


def extract_thinking_and_response(raw_text: str) -> tuple[str, str]:
    """
    Split a raw VLM/LLM reply into `(clean_response, thinking_trace)` across
    `<think>...</think>`, Mistral `[THINK]...[/THINK]`, Gemma 4 `<|channel>thought...<channel|>`,
    Muse-Glimmer ATEM `to=self` channels, and `<thought>...</thought>` formats
    (including truncated unclosed blocks).
    """
    text = (raw_text or "").strip()
    if not text:
        return "", ""

    thoughts: list[str] = []
    remainder = text
    for pat in _EXTRACT_THINK_PATTERNS:
        for match in pat.finditer(remainder):
            group_idx = match.lastindex or 1
            chunk = (match.group(group_idx) or "").strip()
            if chunk:
                thoughts.append(chunk)
        remainder = pat.sub("", remainder)

    for pat in _EXTRACT_UNCLOSED_THINK_PATTERNS:
        match = pat.search(remainder)
        if match:
            group_idx = match.lastindex or 1
            chunk = (match.group(group_idx) or "").strip()
            if chunk:
                thoughts.append(chunk)
            remainder = pat.sub("", remainder)

    clean = (
        strip_thinking_tags(remainder, fallback_to_inner=False).strip()
        if thoughts
        else strip_thinking_tags(text, fallback_to_inner=False).strip()
    )
    thinking = "\n\n".join(thoughts).strip()
    return clean, thinking


def _frame_to_uint8_rgb(frame: np.ndarray, max_dimension: int = 0) -> np.ndarray:
    """Convert one HWC float (0..1) image frame into an RGB uint8 numpy array."""
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[-1] not in (1, 3, 4):
        raise ValueError(f"Expected HWC image with 1, 3, or 4 channels; got shape {arr.shape}.")
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    u8 = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if u8.shape[-1] == 1:
        u8 = np.repeat(u8, 3, axis=-1)
    elif u8.shape[-1] == 4:
        rgb = u8[..., :3].astype(np.float32)
        alpha = u8[..., 3:4].astype(np.float32) / 255.0
        u8 = (rgb * alpha + 0.5).astype(np.uint8)
    if max_dimension > 0 and max(u8.shape[0], u8.shape[1]) > max_dimension:
        pil_img = Image.fromarray(u8)
        scale = max_dimension / max(pil_img.size)
        pil_img = pil_img.resize(
            (max(1, round(pil_img.width * scale)), max(1, round(pil_img.height * scale))),
            Image.Resampling.LANCZOS,
        )
        return np.asarray(pil_img, dtype=np.uint8)
    return u8


def _frame_to_png_data_uri(frame: np.ndarray, max_dimension: int = 0) -> str:
    """Convert one HWC float (0..1) image frame to a PNG base64 data URI."""
    u8 = _frame_to_uint8_rgb(frame, max_dimension=max_dimension)
    pil_img = Image.fromarray(u8)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _frame_to_thumbnail_uri(frame: np.ndarray, max_dimension: int = 384) -> str:
    """Convert one HWC float (0..1) image frame to a lightweight JPEG thumbnail data URI."""
    u8 = _frame_to_uint8_rgb(frame, max_dimension=max_dimension)
    pil_img = Image.fromarray(u8)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=82, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_image_frames(image: Any) -> list[np.ndarray]:
    """Extract up to `_MAX_BATCH_IMAGES` HWC frames from a ComfyUI IMAGE tensor."""
    if image is None:
        return []
    arr = image.detach().cpu().float().numpy() if hasattr(image, "detach") else np.asarray(image)
    if arr.ndim == 3:
        return [arr]
    if arr.ndim == 4:
        return [arr[i] for i in range(min(int(arr.shape[0]), _MAX_BATCH_IMAGES))]
    raise ValueError(f"Expected IMAGE tensor with 3 or 4 dims (HWC or BHWC), got shape {arr.shape}.")


def _encode_image_batch_to_data_uris(image: Any, max_image_side: int) -> list[str]:
    """Encode a ComfyUI IMAGE tensor (`[B, H, W, C]` or `[H, W, C]`) into PNG data URIs."""
    frames = _extract_image_frames(image)
    return [_frame_to_png_data_uri(frame, max_dimension=max(0, int(max_image_side))) for frame in frames]


class ZiggartMagnitudeMoELoader:
    """
    Zero-install portable Magnitude MoE loader (`backend='magnitude'`).
    Automatically downloads the portable Magnitude runtime into `bin/magnitude/`,
    stores large MoE weights on your configured NVMe SSD, discovers local GGUF + mmproj
    folders, and outputs a drop-in `GGUF_VL_MODEL` config compatible with all Ziggart
    Vision, Chat, Captioner, Critic, and Detailer nodes.
    """

    DESCRIPTION = (
        "Loads large SSD-tiered MoE and HF GGUF models via Magnitude (Qwen4 35B-A3B, Gemma 4 26B-A4B, "
        "Qwen3.8 Flash Next 180B-A6B, Nemotron 3.5 Super VL 120B-A12B, GLM-5.3 Flash 321B-A18B, "
        "DeepSeek V4.1 Flash, NemoChonk-Nano 95B-A7B Uncensored, Muse-Glimmer 1.5 30B Uncensored, "
        "or local GGUFs) automatically inside ComfyUI without manual installation."
    )
    CATEGORY = "Ziggart/LLM"
    FUNCTION = "create_config"
    RETURN_TYPES = ("GGUF_VL_MODEL",)
    RETURN_NAMES = ("vlm_config",)
    OUTPUT_TOOLTIPS = (
        "Shared Magnitude MoE configuration object compatible with ZiggartMagnitudeChatVision "
        "and all existing Ziggart Vision/Captioner/Detailer/Chat Gate nodes.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        preset_names = list(MAGNITUDE_CATALOG_PRESETS.keys())
        return {
            "required": {
                "model_preset": (
                    preset_names,
                    {
                        "default": preset_names[0],
                        "tooltip": "Curated Magnitude MoE model catalog entry (or select Custom to use custom_model_id).",
                    },
                ),
                "context_size": (
                    "INT",
                    {
                        "default": 8192,
                        "min": 1024,
                        "max": 262144,
                        "step": 1024,
                        "tooltip": "Target context window passed to connected Ziggart VLM/Chat nodes.",
                    },
                ),
            },
            "optional": {
                "custom_model_id": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional override: any Magnitude catalog ID, Hugging Face owner/repo[:QUANT], or local GGUF model name.",
                    },
                ),
                "ssd_models_dir": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "NVMe SSD directory for Magnitude weights & compiled kernels (blank = <ComfyUI>/models/magnitude).",
                    },
                ),
                "local_gguf_dir": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional extra folder containing local .gguf + mmproj-*.gguf files to reuse without duplicating.",
                    },
                ),
                "auto_download_runtime": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Automatically download & SHA-256 verify the portable ~96 MB Magnitude engine "
                            "into Ziggart-nodes/bin/magnitude/ if missing (does NOT download LLM weights — "
                            "use auto_pull_model for models). Keep True for zero-install execution."
                        ),
                    },
                ),
                "auto_pull_model": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Automatically pull the selected MoE model onto your SSD via Magnitude if not downloaded yet.",
                    },
                ),
                "unload_mode": (
                    ["stop_model", "stop_server", "keep_warm"],
                    {
                        "default": "stop_model",
                        "tooltip": (
                            "stop_model: evict MoE from VRAM after run while keeping daemon warm; "
                            "stop_server: stop model AND terminate managed server (0 MB residual); "
                            "keep_warm: keep loaded across consecutive queues."
                        ),
                    },
                ),
                "request_timeout": (
                    "FLOAT",
                    {
                        "default": 600.0,
                        "min": 15.0,
                        "max": 3600.0,
                        "step": 15.0,
                        "tooltip": "Timeout in seconds (generous default for first-run kernel compilation and SSD cold starts).",
                    },
                ),
                "magnitude_binary_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": (
                            "Optional path to magnitude.exe / magnitude. For security, workflows may only "
                            "select a binary inside Ziggart-Nodes/bin/magnitude/ or the operator-configured "
                            "path in ziggart_config.json (leave empty for automatic portable management)."
                        ),
                    },
                ),
                "verbose_cli": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Print live Magnitude bootstrap, download, model pull, and tok/s telemetry to the ComfyUI console.",
                    },
                ),
            },
        }

    def create_config(
        self,
        model_preset: str = "Qwen4 35B-A3B (MoE · Vision + Chat)",
        context_size: int = 8192,
        custom_model_id: str = "",
        ssd_models_dir: str = "",
        local_gguf_dir: str = "",
        auto_download_runtime: bool = True,
        auto_pull_model: bool = True,
        unload_mode: str = "stop_model",
        request_timeout: float = 600.0,
        magnitude_binary_path: str = "",
        verbose_cli: bool = False,
    ) -> tuple[ModelConfig]:
        try:
            resolved_model_id = resolve_preset_model_id(model_preset, custom_model_id)
        except MagnitudeBackendError as exc:
            raise ValueError(str(exc)) from exc

        clean_unload = str(unload_mode or "stop_model").strip().lower()
        if clean_unload not in ("stop_model", "stop_server", "keep_warm"):
            clean_unload = "stop_model"

        clean_ssd = (ssd_models_dir or "").strip()
        clean_local = (local_gguf_dir or "").strip()
        try:
            if clean_ssd or "\x00" in (ssd_models_dir or ""):
                resolve_ssd_root(ssd_models_dir)
            resolved_local = (
                resolve_local_gguf_folder(local_gguf_dir, ssd_models_dir)
                if (clean_local or "\x00" in (local_gguf_dir or ""))
                else ""
            )
        except MagnitudeBackendError as exc:
            raise ValueError(str(exc)) from exc

        return (
            ModelConfig(
                backend="magnitude",
                api_model=resolved_model_id,
                context_size=int(context_size),
                request_timeout=float(request_timeout),
                verbose_cli=bool(verbose_cli),
                magnitude_path=(magnitude_binary_path or "").strip(),
                magnitude_ssd_dir=clean_ssd,
                magnitude_local_gguf_dir=resolved_local,
                magnitude_auto_download=bool(auto_download_runtime),
                magnitude_auto_pull=bool(auto_pull_model),
                magnitude_unload_mode=clean_unload,
            ),
        )


class ZiggartMagnitudeChatVision:
    """
    Streamlined standalone Chat & Vision node for Magnitude SSD-tiered MoE models
    (or any Ziggart `GGUF_VL_MODEL` loader). Leave `image` disconnected for pure text
    chat, or connect an `IMAGE` (or batch up to 4 images) for multimodal vision analysis.
    """

    DESCRIPTION = (
        "Standalone Chat & Vision node for Magnitude MoE models (and any Ziggart VLM loader). "
        "Supports pure text chat, multimodal vision, multi-turn conversation history, "
        "thinking/reasoning trace separation, Krea2 prompt bundles, interactive Review & Chat "
        "sessions via vision_session, and automatic VRAM handoff."
    )
    CATEGORY = "Ziggart/LLM"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "ZIGGART_VISION_SESSION")
    RETURN_NAMES = ("response", "thinking", "history_json", "stats_json", "vision_session")
    OUTPUT_TOOLTIPS = (
        "Clean final response text (thinking tags removed).",
        "Extracted internal reasoning/thinking trace (empty when non-thinking).",
        "JSON array of the active conversation turns.",
        "JSON telemetry (model, tok/s, token counts, timings).",
        "Vision/chat session snapshot (images, Magnitude VLM config, sampling params, and conversation) for GGUF Vision Prompt Review & Chat.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vlm_config": ("GGUF_VL_MODEL",),
                "user_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": _DEFAULT_USER_PROMPT,
                        "tooltip": "Chat message or vision question to send to the model.",
                    },
                ),
                "max_tokens": ("INT", {"default": 1024, "min": 32, "max": 32768, "step": 32}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.05, "max": 1.0, "step": 0.05}),
                "seed": ("INT", {"default": 0, "min": -1, "max": 2147483647}),
                "unload_after_run": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Release VRAM after generation (respects Magnitude unload_mode). "
                            "Tip: set False when chaining into GGUF Vision Prompt Review & Chat "
                            "(with free_vram_on_continue=True there) to keep the model warm across chat turns."
                        ),
                    },
                ),
            },
            "optional": {
                "image": ("IMAGE",),
                "system_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "You are a helpful, accurate AI assistant.",
                        "tooltip": "System instruction (overridden when a prompt_bundle is connected).",
                    },
                ),
                "prompt_bundle": ("ZIGGART_VLM_PROMPT_BUNDLE",),
                "use_bundle_sampling": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Apply thinking mode, reasoning_effort, and sampling params from a connected prompt_bundle.",
                    },
                ),
                "thinking_mode": (["auto", "non_thinking", "thinking"], {"default": "auto"}),
                "reasoning_effort": (list(VALID_REASONING_EFFORTS), {"default": "auto"}),
                "conversation_id": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional conversation key to persist multi-turn chat history across runs.",
                    },
                ),
                "reset_history": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Clear saved history for conversation_id before running this turn.",
                    },
                ),
                "max_image_side": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "unload_comfy_models": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Evict ComfyUI diffusion/3D models from VRAM before loading local MoE/VLM.",
                    },
                ),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        seed: int = 0,
        conversation_id: str = "",
        reset_history: bool = False,
        **kwargs: Any,
    ) -> Any:
        if int(seed) < 0 or bool((conversation_id or "").strip()) or bool(reset_history):
            return float("nan")
        return None

    def run(
        self,
        vlm_config: ModelConfig,
        user_prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.9,
        seed: int = 0,
        unload_after_run: bool = True,
        image: Any = None,
        system_prompt: str = "You are a helpful, accurate AI assistant.",
        prompt_bundle: dict[str, Any] | None = None,
        use_bundle_sampling: bool = True,
        thinking_mode: str = "auto",
        reasoning_effort: str = "auto",
        conversation_id: str = "",
        reset_history: bool = False,
        max_image_side: int = 1024,
        unload_comfy_models: bool = True,
    ) -> tuple[str, str, str, str, VisionChatSession]:
        eff_system = (system_prompt or "").strip()
        eff_user = (user_prompt or "").strip()
        eff_max_tokens = int(max_tokens)
        eff_temp = float(temperature)
        eff_top_p = float(top_p)
        eff_top_k = -1
        eff_min_p: float | None = None
        eff_repeat_penalty: float | None = None
        eff_presence_penalty: float | None = None
        eff_reasoning = str(reasoning_effort or "auto").strip().lower()
        if eff_reasoning not in VALID_REASONING_EFFORTS:
            eff_reasoning = "auto"
        eff_enable_thinking = thinking_mode == "thinking"

        if isinstance(prompt_bundle, dict) and prompt_bundle:
            bundle_sys = str(prompt_bundle.get("system_prompt") or "").strip()
            if bundle_sys:
                eff_system = bundle_sys
            if not eff_user or eff_user == _DEFAULT_USER_PROMPT:
                bundle_user = str(prompt_bundle.get("user_prompt") or "").strip()
                if bundle_user:
                    eff_user = bundle_user
            if use_bundle_sampling:
                if thinking_mode == "auto" and "enable_thinking" in prompt_bundle:
                    eff_enable_thinking = bool(prompt_bundle["enable_thinking"])
                if eff_reasoning == "auto" and prompt_bundle.get("reasoning_effort"):
                    cand_effort = str(prompt_bundle["reasoning_effort"]).strip().lower()
                    eff_reasoning = cand_effort if cand_effort in VALID_REASONING_EFFORTS else "auto"
                if prompt_bundle.get("temperature") is not None:
                    eff_temp = float(prompt_bundle["temperature"])
                if prompt_bundle.get("top_p") is not None:
                    eff_top_p = float(prompt_bundle["top_p"])
                if prompt_bundle.get("top_k") is not None:
                    eff_top_k = int(prompt_bundle["top_k"])
                if prompt_bundle.get("min_p") is not None:
                    eff_min_p = float(prompt_bundle["min_p"])
                if prompt_bundle.get("repeat_penalty") is not None:
                    eff_repeat_penalty = float(prompt_bundle["repeat_penalty"])
                if prompt_bundle.get("presence_penalty") is not None:
                    eff_presence_penalty = float(prompt_bundle["presence_penalty"])
                if prompt_bundle.get("max_tokens") is not None:
                    eff_max_tokens = int(prompt_bundle["max_tokens"])

        if eff_reasoning == "off":
            eff_enable_thinking = False

        if not eff_user and image is None:
            raise ValueError("Provide a non-empty user_prompt or connect an image.")

        conv_key = (conversation_id or "").strip()
        prior_turns: list[dict[str, Any]] = []
        if conv_key:
            with _CHAT_HISTORY_LOCK:
                if reset_history:
                    _CHAT_HISTORIES.pop(conv_key, None)
                prior_turns = [dict(m) for m in _CHAT_HISTORIES.get(conv_key, [])]

        frames = _extract_image_frames(image)
        image_uris = [
            _frame_to_png_data_uri(frame, max_dimension=max(0, int(max_image_side)))
            for frame in frames
        ]
        thumbnail_uri = ""
        source_image_rgb: np.ndarray | None = None
        if frames:
            try:
                thumbnail_uri = _frame_to_thumbnail_uri(frames[0], max_dimension=384)
            except Exception:
                thumbnail_uri = ""
            try:
                source_image_rgb = _frame_to_uint8_rgb(frames[0], max_dimension=2048)
            except Exception:
                source_image_rgb = None

        visual_parts = [
            {"type": "image_url", "image_url": {"url": uri}} for uri in image_uris
        ]
        if image_uris:
            user_content: Any = [{"type": "text", "text": eff_user or "Describe this image."}]
            user_content.extend(copy.deepcopy(visual_parts))
        else:
            user_content = eff_user

        messages: list[dict[str, Any]] = []
        if eff_system:
            messages.append({"role": "system", "content": eff_system})
        messages.extend(prior_turns)
        messages.append({"role": "user", "content": user_content})

        should_unload = (
            bool(unload_after_run)
            and bool(getattr(vlm_config, "uses_local_vram", True))
            and str(getattr(vlm_config, "magnitude_unload_mode", "stop_model")).lower() != "keep_warm"
        )

        try:
            MODEL_MANAGER.load(vlm_config, unload_comfy_models=bool(unload_comfy_models))
            raw_reply = MODEL_MANAGER.chat(
                messages,
                max_tokens=eff_max_tokens,
                temperature=eff_temp,
                top_p=eff_top_p,
                top_k=eff_top_k,
                seed=int(seed),
                enable_thinking=bool(eff_enable_thinking),
                strip_thinking=False,
                min_p=eff_min_p,
                repeat_penalty=eff_repeat_penalty,
                presence_penalty=eff_presence_penalty,
                log_label="MagnitudeChatVision",
                reasoning_effort=eff_reasoning,
            )
            stats_snapshot = dict(getattr(MODEL_MANAGER, "last_stats", {}) or {})
        except EmbeddedLlamaError as exc:
            raise RuntimeError(f"Magnitude Chat & Vision failed: {exc}") from exc
        finally:
            if should_unload:
                MODEL_MANAGER.unload()

        response_text, thinking_text = extract_thinking_and_response(raw_reply)
        truncated_in_thinking = bool(thinking_text and not response_text)
        if truncated_in_thinking:
            print(
                f"[Ziggart VLM] Warning: Model exhausted max_tokens={eff_max_tokens} during internal "
                f"reasoning ({len(thinking_text)} chars) without emitting a final response. "
                "Raise max_tokens or lower reasoning_effort.",
                flush=True,
            )

        # Store text-only compact turns in history to avoid retaining multi-MB base64 payloads in RAM
        user_history_text = (
            f"[+{len(image_uris)} image(s)] {eff_user or 'Describe this image.'}"
            if image_uris
            else eff_user
        )
        updated_history = list(prior_turns)
        updated_history.append({"role": "user", "content": user_history_text})
        updated_history.append({"role": "assistant", "content": response_text})
        if len(updated_history) > _MAX_HISTORY_MESSAGES:
            updated_history = updated_history[-_MAX_HISTORY_MESSAGES:]

        if conv_key:
            with _CHAT_HISTORY_LOCK:
                _CHAT_HISTORIES[conv_key] = list(updated_history)

        stats_payload = {
            "backend": getattr(vlm_config, "backend", ""),
            "model": getattr(vlm_config, "api_model", "") or getattr(vlm_config, "model_path", ""),
            "images_attached": len(image_uris),
            "thinking_chars": len(thinking_text),
            "response_chars": len(response_text),
            "truncated_in_thinking": truncated_in_thinking,
            **stats_snapshot,
        }

        session_messages = copy.deepcopy(messages)
        session_messages.append({"role": "assistant", "content": response_text})
        vision_session = VisionChatSession(
            model_config=vlm_config,
            unload_comfy_models_before=bool(unload_comfy_models),
            system_prompt=eff_system,
            initial_prompt=eff_user,
            initial_answer=response_text,
            visual_parts=copy.deepcopy(visual_parts),
            messages=session_messages,
            thumbnail_uri=thumbnail_uri,
            max_tokens=eff_max_tokens,
            temperature=eff_temp,
            top_p=eff_top_p,
            top_k=eff_top_k,
            seed=int(seed),
            enable_thinking=bool(eff_enable_thinking),
            source_image_rgb=source_image_rgb,
            min_p=eff_min_p,
            repeat_penalty=eff_repeat_penalty,
            presence_penalty=eff_presence_penalty,
            reasoning_effort=eff_reasoning,
        )

        return (
            response_text,
            thinking_text,
            json.dumps(updated_history, ensure_ascii=False),
            json.dumps(stats_payload, ensure_ascii=False),
            vision_session,
        )


def scan_local_folder_payload(
    folder_path: str = "",
    ssd_models_dir: str = "",
) -> tuple[dict[str, Any], int]:
    """Scan a local GGUF directory and return `(json_payload, http_status)` for the UI button."""
    raw_folder = (folder_path or "").strip()
    raw_ssd = (ssd_models_dir or "").strip()
    if "\x00" in (folder_path or "") or "\x00" in (ssd_models_dir or ""):
        return (
            {
                "ok": False,
                "error": "Invalid folder path (null byte rejected).",
                "models": [],
                "count": 0,
                "status_text": "Invalid folder path.",
            },
            400,
        )

    target_dir = ""
    try:
        target_dir = resolve_local_gguf_folder(raw_folder, raw_ssd)
        if not target_dir:
            return (
                {
                    "ok": False,
                    "error": "Enter a folder path in local_gguf_dir or ssd_models_dir (e.g. C:\\LLM\\GGUF).",
                    "models": [],
                    "count": 0,
                    "status_text": "Enter local_gguf_dir or ssd_models_dir (e.g. C:\\LLM\\GGUF) and click Scan.",
                },
                400,
            )
        models = scan_local_gguf_folder(target_dir)
    except MagnitudeBackendError as exc:
        msg = str(exc)
        status = 403 if msg.lower().startswith("blocked") else 400
        return (
            {
                "ok": False,
                "error": msg,
                "scanned_folder": target_dir if status == 400 else "",
                "models": [],
                "count": 0,
                "status_text": f"Scan failed: {msg}",
            },
            status,
        )

    count = len(models)
    status_text = (
        f"Found {count} local GGUF model(s) in {target_dir}"
        if count > 0
        else f"No .gguf models found in {target_dir}"
    )
    return (
        {
            "ok": True,
            "scanned_folder": target_dir,
            "count": count,
            "models": models,
            "status_text": status_text,
        },
        200,
    )


def _register_magnitude_routes() -> None:
    if PromptServer is None or web is None or getattr(PromptServer, "instance", None) is None:
        return
    routes = getattr(PromptServer.instance, "routes", None)
    if routes is None:
        return

    @routes.get("/ziggart/magnitude/models")
    async def ziggart_magnitude_models(request: Any) -> Any:
        auth_err = require_local_or_token(request)
        if auth_err is not None:
            return auth_err
        return web.json_response(MAGNITUDE_RUNTIME.get_runtime_status())

    @routes.post("/ziggart/magnitude/scan_folder")
    async def ziggart_magnitude_scan_folder(request: Any) -> Any:
        auth_err = require_local_or_token(request)
        if auth_err is not None:
            return auth_err
        try:
            body = await request.json()
            if not isinstance(body, dict):
                body = {}
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON body."}, status=400)
        payload, status = scan_local_folder_payload(
            folder_path=str(body.get("folder_path") or ""),
            ssd_models_dir=str(body.get("ssd_models_dir") or ""),
        )
        return web.json_response(payload, status=status)


_register_magnitude_routes()


NODE_CLASS_MAPPINGS = {
    "ZiggartMagnitudeMoELoader": ZiggartMagnitudeMoELoader,
    "ZiggartMagnitudeChatVision": ZiggartMagnitudeChatVision,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZiggartMagnitudeMoELoader": "Ziggart Magnitude MoE Loader (SSD Auto-Install)",
    "ZiggartMagnitudeChatVision": "Ziggart Magnitude Chat & Vision",
}
