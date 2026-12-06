"""ComfyUI V1 nodes for Unlimited-SVG Image-to-SVG vectorization and preview.

Upstream attribution:
- Model: Baidu ERNIE Multimodal Team — https://huggingface.co/baidu/Unlimited-SVG (MIT)
- ComfyUI native CLIP backend & checkpoint format:
  Terry Jia (jtydhr88) — https://github.com/jtydhr88/ComfyUI-UnlimitedSVG (MIT)
  and https://huggingface.co/jtydhr88/Unlimited-SVG-ComfyUI
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
from pathlib import Path
from time import monotonic
from typing import Any

try:
    import folder_paths
except Exception:  # pragma: no cover - allows standalone pytest execution
    folder_paths = None  # type: ignore[assignment]

try:
    import comfy.model_management as comfy_mm
except Exception:  # pragma: no cover
    comfy_mm = None  # type: ignore[assignment]

try:
    from server import PromptServer
except Exception:  # pragma: no cover
    PromptServer = None  # type: ignore[assignment]

from .unlimited_svg_backend import (
    AUTO_DOWNLOAD_OPTION,
    VALID_COMPILE_MODES,
    apply_white_mask,
    close_svg,
    crop_canvas,
    ensure_unlimited_svg_weights,
    extract_all_svg_texts_from_input,
    extract_svg,
    list_text_encoder_files,
    load_unlimited_svg_clip,
    simplify_image_colors,
    stream_generated_tokens,
    vectorize_image_vtracer,
    wrap_comfy_svg,
)
from .ziggart.core.manifests import build_ui_result
from .ziggart.core.vram import detect_gpu_vram_info, release_aux_vram


SAMPLING_PRESETS: dict[str, dict[str, Any]] = {
    "Diagram / Logo (temp 0.0)": {"temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.0},
    "Fast Icon / Emblem (temp 0.0)": {
        "temperature": 0.0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        "max_length_cap": 4096,
    },
    "Illustration (temp 0.25)": {"temperature": 0.25, "top_p": 0.95, "repetition_penalty": 1.0},
    "Photo / Natural (temp 0.65)": {"temperature": 0.65, "top_p": 0.95, "repetition_penalty": 1.05},
    "Custom": {},
}

VTRACER_PRESETS: dict[str, dict[str, Any]] = {
    "Color Icon / Emblem": {
        "colormode": "color",
        "hierarchical": "stacked",
        "mode": "spline",
        "filter_speckle": 4,
        "color_precision": 6,
        "layer_difference": 16,
        "corner_threshold": 60,
    },
    "B&W Foil / Spot-UV Mask": {
        "colormode": "binary",
        "hierarchical": "stacked",
        "mode": "spline",
        "filter_speckle": 6,
        "color_precision": 6,
        "layer_difference": 16,
        "corner_threshold": 55,
    },
    "Crisp Polygon / Badge": {
        "colormode": "color",
        "hierarchical": "cutout",
        "mode": "polygon",
        "filter_speckle": 4,
        "color_precision": 6,
        "layer_difference": 16,
        "corner_threshold": 60,
    },
    "Pixel Art": {
        "colormode": "color",
        "hierarchical": "cutout",
        "mode": "none",
        "filter_speckle": 0,
        "color_precision": 8,
        "layer_difference": 8,
        "corner_threshold": 60,
    },
    "Custom": {},
}


_SAFE_PREFIX_RE = re.compile(r"[^A-Za-z0-9._/-]+")
_VIEWBOX_RE = re.compile(r'viewBox="([^"]+)"')


def _evict_competing_vram(unload_other_models: bool) -> None:
    """Release Ziggart auxiliary caches, GGUF VLM, and 3D managers before Unlimited-SVG inference."""
    if not unload_other_models:
        return

    release_aux_vram()

    try:
        from .embedded_model import release_ziggart_vram

        release_ziggart_vram()
    except Exception:
        try:
            from .embedded_model import MODEL_MANAGER

            if MODEL_MANAGER is not None:
                MODEL_MANAGER.unload()
        except Exception as exc:
            logging.debug("[Ziggart Unlimited-SVG] Skipping GGUF VLM eviction: %s", exc)


def _post_inference_vram_cleanup(unload_other_models: bool = True) -> None:
    """Release temporary KV-cache buffers only on low_8gb GPUs when unload_other_models is enabled."""
    if not unload_other_models:
        return
    tier = detect_gpu_vram_info().get("resolved_tier", "low_8gb")
    if tier == "low_8gb" and comfy_mm is not None:
        try:
            comfy_mm.soft_empty_cache()
        except Exception:
            pass


def _resolve_sampling_params(
    preset: str,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
) -> tuple[float, float, float]:
    """Resolve effective `(temperature, top_p, repetition_penalty)` from preset or custom values."""
    spec = SAMPLING_PRESETS.get(preset, {})
    if spec:
        return (
            float(spec["temperature"]),
            float(spec["top_p"]),
            float(spec["repetition_penalty"]),
        )
    return float(temperature), float(top_p), float(repetition_penalty)


def _generate_svg_text(
    clip: Any,
    tokens: Any,
    node_id: Any,
    height: int,
    width: int,
    stream_preview: bool = False,
    **sampling: Any,
) -> tuple[str, int]:
    """Generate SVG text from `clip`, optionally streaming throttled live previews when running in ComfyUI."""
    server = getattr(PromptServer, "instance", None) if PromptServer is not None else None
    client_id = getattr(server, "client_id", None) if server is not None else None
    token_count = 0

    if not stream_preview or node_id is None or server is None or client_id is None:
        token_ids = clip.generate(tokens, **sampling)
        try:
            token_count = len(token_ids)
        except Exception:
            token_count = 0
        return clip.decode(token_ids), token_count

    next_preview = 0.0

    def _preview(ids: list[int]) -> None:
        nonlocal next_preview, token_count
        token_count = len(ids)
        now = monotonic()
        if now < next_preview:
            return
        next_preview = now + 1.5
        try:
            svg, _ = close_svg(clip.decode(ids))
            if svg:
                server.send_progress_text(
                    crop_canvas(svg, height, width, fit=True),
                    node_id,
                    client_id,
                )
        except Exception:
            pass

    with stream_generated_tokens(_preview):
        token_ids = clip.generate(tokens, **sampling)
        if token_count == 0:
            try:
                token_count = len(token_ids)
            except Exception:
                token_count = 0
        return clip.decode(token_ids), token_count


def _resolve_svg_output_path(filename_prefix: str) -> tuple[Path, str, str]:
    """Resolve a safe, non-colliding `.svg` output path under ComfyUI's output directory."""
    cleaned = _SAFE_PREFIX_RE.sub("_", (filename_prefix or "ziggart_svg/vector").replace("\\", "/")).strip("/")
    if not cleaned:
        cleaned = "ziggart_svg/vector"
    # Prevent path traversal
    parts = [p for p in cleaned.split("/") if p not in ("", ".", "..")]
    if not parts:
        parts = ["ziggart_svg", "vector"]

    if folder_paths is not None:
        try:
            base_output = Path(folder_paths.get_output_directory()).resolve()
        except Exception:
            base_output = (Path(__file__).resolve().parent / ".cache" / "svg_output").resolve()
    else:
        base_output = (Path(__file__).resolve().parent / ".cache" / "svg_output").resolve()

    subfolder_parts = parts[:-1]
    stem = parts[-1]
    if stem.lower().endswith(".svg"):
        stem = stem[:-4] or "vector"

    subfolder = "/".join(subfolder_parts)
    out_dir = (base_output / Path(*subfolder_parts)).resolve() if subfolder_parts else base_output
    # Ensure resolved directory remains strictly inside base_output
    try:
        out_dir.relative_to(base_output)
    except ValueError:
        out_dir = base_output
        subfolder = ""
    out_dir.mkdir(parents=True, exist_ok=True)

    counter = 1
    while True:
        filename = f"{stem}_{counter:05d}.svg"
        candidate = out_dir / filename
        if not candidate.exists():
            return candidate, filename, subfolder
        counter += 1


class ZiggartUnlimitedSVGLoader:
    """Load jtydhr88's single-file `unlimited_svg.safetensors` into ComfyUI's standard CLIP type."""

    CATEGORY = "Ziggart/Vector"
    FUNCTION = "load_model"
    RETURN_TYPES = ("CLIP",)
    RETURN_NAMES = ("clip",)
    DESCRIPTION = (
        "Loads Baidu Unlimited-SVG (via jtydhr88/Unlimited-SVG-ComfyUI single-file safetensors) "
        "as a native ComfyUI CLIP encoder with optional HuggingFace Hub auto-download."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model_name": (
                    list_text_encoder_files(),
                    {
                        "default": AUTO_DOWNLOAD_OPTION,
                        "tooltip": (
                            "Select unlimited_svg.safetensors from ComfyUI/models/text_encoders "
                            "or choose Auto-download to fetch it from jtydhr88/Unlimited-SVG-ComfyUI."
                        ),
                    },
                ),
                "auto_download": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Automatically download unlimited_svg.safetensors from HuggingFace when missing.",
                    },
                ),
            },
            "optional": {
                "keep_on_gpu": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Pin all weights on GPU on >=12 GB GPUs (free VRAM >= 9 GB) to avoid dynamic "
                            "CPU<->GPU staging during token generation. Disable if tight on VRAM."
                        ),
                    },
                ),
                "compile_mode": (
                    list(VALID_COMPILE_MODES),
                    {
                        "default": "off",
                        "tooltip": (
                            "Optional torch.compile mode for the DeepSeek MoE decoder ('default' or "
                            "'reduce-overhead' can speed up decoding 2x-5x when Triton/Inductor is available)."
                        ),
                    },
                ),
            },
        }

    def load_model(
        self,
        model_name: str,
        auto_download: bool = True,
        keep_on_gpu: bool = True,
        compile_mode: str = "off",
    ) -> tuple[Any]:
        if model_name == AUTO_DOWNLOAD_OPTION:
            model_path = ensure_unlimited_svg_weights(auto_download=bool(auto_download))
        else:
            if folder_paths is None:
                raise RuntimeError("folder_paths is unavailable; select Auto-download or run inside ComfyUI.")
            model_path = folder_paths.get_full_path_or_raise("text_encoders", model_name)

        clip = load_unlimited_svg_clip(
            model_path,
            keep_on_gpu=bool(keep_on_gpu),
            compile_mode=str(compile_mode),
        )
        return (clip,)


class ZiggartImageToSVG:
    """Convert an IMAGE (with optional transparency MASK) into editable SVG using Unlimited-SVG."""

    CATEGORY = "Ziggart/Vector"
    FUNCTION = "convert"
    RETURN_TYPES = ("SVG", "STRING", "STRING")
    RETURN_NAMES = ("svg", "svg_code", "stats_json")
    DESCRIPTION = (
        "Vectorizes an input image into layered, editable SVG using Baidu Unlimited-SVG "
        "and jtydhr88's native ComfyUI CLIP backend. Supports optional alpha masks "
        "(e.g. from Load Image or ZiggartAlphaMatteAndCutout) and live token streaming."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "clip": ("CLIP",),
                "preset": (
                    list(SAMPLING_PRESETS.keys()),
                    {
                        "default": "Diagram / Logo (temp 0.0)",
                        "tooltip": (
                            "0.0 is deterministic (best for logos, diagrams, CAD); "
                            "Fast Icon / Emblem caps max_length to 4096 for crisp UI icons/emblems; "
                            "0.25 works well for illustrations; 0.65 helps photos avoid path loops."
                        ),
                    },
                ),
                "max_length": (
                    "INT",
                    {
                        "default": 16384,
                        "min": 256,
                        "max": 32768,
                        "step": 256,
                        "tooltip": "Maximum SVG tokens to generate (up to 32768 for dense illustrations/photos).",
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.01,
                        "tooltip": "Used when preset is set to Custom.",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True,
                        "tooltip": "Random seed used when temperature > 0.",
                    },
                ),
                "unload_other_models": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Evict Ziggart auxiliary caches and resident GGUF VLM before inference to protect VRAM.",
                    },
                ),
            },
            "optional": {
                "mask": (
                    "MASK",
                    {
                        "tooltip": (
                            "Transparent regions filled with white before vectorization. "
                            "Default expects Load Image convention (1.0 = transparent); enable invert_mask for foreground masks."
                        ),
                    },
                ),
                "invert_mask": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Invert mask polarity (enable when feeding a foreground alpha mask such as ZiggartAlphaMatteAndCutout).",
                    },
                ),
                "top_p": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.05,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Nucleus sampling cutoff (used when preset is Custom).",
                    },
                ),
                "repetition_penalty": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 1.0,
                        "max": 1.5,
                        "step": 0.01,
                        "tooltip": "Repetition penalty (used when preset is Custom).",
                    },
                ),
                "stream_preview": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "Stream throttled live SVG previews to the ComfyUI UI during generation "
                            "(off by default to avoid O(N^2) CPU decode overhead on long generations)."
                        ),
                    },
                ),
                "simplify_colors": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 64,
                        "step": 2,
                        "tooltip": (
                            "Optional median-cut color quantization before vectorization (0 = off; "
                            "16-24 flattens micro-shading noise and cuts SVG token count 2x-4x)."
                        ),
                    },
                ),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    def convert(
        self,
        image: Any,
        clip: Any,
        preset: str = "Diagram / Logo (temp 0.0)",
        max_length: int = 16384,
        temperature: float = 0.0,
        seed: int = 0,
        unload_other_models: bool = True,
        mask: Any = None,
        invert_mask: bool = False,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        stream_preview: bool = False,
        simplify_colors: int = 0,
        unique_id: Any = None,
    ) -> tuple[Any, str, str]:
        _evict_competing_vram(bool(unload_other_models))

        eff_temp, eff_top_p, eff_rep = _resolve_sampling_params(
            preset, temperature, top_p, repetition_penalty
        )
        eff_max_length = int(max_length)
        preset_cap = SAMPLING_PRESETS.get(preset, {}).get("max_length_cap")
        if preset_cap is not None:
            eff_max_length = min(eff_max_length, int(preset_cap))

        proc_image = apply_white_mask(image, mask, invert_mask=bool(invert_mask))
        if int(simplify_colors or 0) > 0:
            proc_image = simplify_image_colors(proc_image, int(simplify_colors))

        batch_size = int(proc_image.shape[0])
        height = int(proc_image.shape[1])
        width = int(proc_image.shape[2])

        if comfy_mm is not None:
            patcher = getattr(clip, "patcher", None)
            if patcher is not None:
                try:
                    comfy_mm.load_model_gpu(patcher)
                except Exception as exc:
                    logging.debug("[Ziggart Unlimited-SVG] load_model_gpu skipped: %s", exc)

        svg_texts: list[str] = []
        total_tokens = 0
        total_closed_tags = 0
        t0 = monotonic()

        try:
            for i in range(batch_size):
                tokens = clip.tokenize("SVG:", images=[proc_image[i : i + 1]])
                raw_text, tok_count = _generate_svg_text(
                    clip,
                    tokens,
                    unique_id,
                    height,
                    width,
                    stream_preview=bool(stream_preview),
                    do_sample=eff_temp > 0.0,
                    max_length=eff_max_length,
                    temperature=eff_temp,
                    top_k=0,
                    top_p=eff_top_p,
                    min_p=0.0,
                    repetition_penalty=eff_rep,
                    seed=int(seed) + i,
                )
                extracted, closed_tags = extract_svg(raw_text)
                cropped = crop_canvas(extracted, height, width, fit=False)
                svg_texts.append(cropped)
                total_tokens += tok_count
                total_closed_tags += closed_tags
        finally:
            _post_inference_vram_cleanup(bool(unload_other_models))

        elapsed = round(monotonic() - t0, 2)
        svg_obj = wrap_comfy_svg(svg_texts)
        primary_svg_code = svg_texts[0] if svg_texts else ""

        stats = {
            "batch_size": batch_size,
            "width": width,
            "height": height,
            "preset": preset,
            "temperature": eff_temp,
            "top_p": eff_top_p,
            "repetition_penalty": eff_rep,
            "max_length": eff_max_length,
            "simplify_colors": int(simplify_colors or 0),
            "stream_preview": bool(stream_preview),
            "tokens_generated": total_tokens,
            "truncated_closed_tags": total_closed_tags,
            "svg_bytes": len(primary_svg_code.encode("utf-8")),
            "elapsed_sec": elapsed,
        }
        return (svg_obj, primary_svg_code, json.dumps(stats, indent=2))


class ZiggartFastImageToSVG:
    """Ultra-fast (<0.3s) zero-VRAM CPU Image-to-SVG vectorizer using optional Rust `vtracer`."""

    CATEGORY = "Ziggart/Vector"
    FUNCTION = "convert"
    RETURN_TYPES = ("SVG", "STRING", "STRING")
    RETURN_NAMES = ("svg", "svg_code", "stats_json")
    DESCRIPTION = (
        "Ultra-fast (<0.3s), zero-VRAM CPU vectorization using VTracer (Rust). "
        "Ideal for flat icons, emblems, set symbols, badges, and B&W foil/spot-UV print masks "
        "without swapping GPU models. Requires optional `pip install vtracer`."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "preset": (
                    list(VTRACER_PRESETS.keys()),
                    {
                        "default": "Color Icon / Emblem",
                        "tooltip": (
                            "Color Icon / Emblem for flat symbols & medallions; "
                            "B&W Foil / Spot-UV Mask for monochrome print masks; "
                            "Crisp Polygon / Badge for geometric art; Pixel Art for crisp pixel blocks."
                        ),
                    },
                ),
            },
            "optional": {
                "mask": (
                    "MASK",
                    {
                        "tooltip": (
                            "Optional transparency mask (Load Image convention: 1.0 = transparent). "
                            "Enable invert_mask for foreground masks like ZiggartAlphaMatteAndCutout."
                        ),
                    },
                ),
                "invert_mask": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Invert mask polarity (enable for foreground alpha masks).",
                    },
                ),
                "transparent_mask": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Keep masked-out background transparent in the SVG (no background rectangle). "
                            "Disable to composite masked areas onto white."
                        ),
                    },
                ),
                "simplify_colors": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 64,
                        "step": 2,
                        "tooltip": "Optional median-cut color quantization before tracing (0 = off; 8-24 for cleaner flat shapes).",
                    },
                ),
                "colormode": (
                    ["color", "binary"],
                    {
                        "default": "color",
                        "tooltip": "Used when preset is Custom: 'color' for multi-color SVG, 'binary' for B&W masks.",
                    },
                ),
                "hierarchical": (
                    ["stacked", "cutout"],
                    {
                        "default": "stacked",
                        "tooltip": "Used when preset is Custom: 'stacked' layers shapes cleanly without gaps; 'cutout' avoids overlap.",
                    },
                ),
                "mode": (
                    ["spline", "polygon", "none"],
                    {
                        "default": "spline",
                        "tooltip": "Used when preset is Custom: 'spline' (smooth curves), 'polygon', or 'none' (pixel blocks).",
                    },
                ),
                "filter_speckle": (
                    "INT",
                    {
                        "default": 4,
                        "min": 0,
                        "max": 64,
                        "step": 1,
                        "tooltip": "Discard patches smaller than this pixel threshold (used when preset is Custom).",
                    },
                ),
                "color_precision": (
                    "INT",
                    {
                        "default": 6,
                        "min": 1,
                        "max": 8,
                        "step": 1,
                        "tooltip": "Significant bits per RGB channel (1-8; lower merges similar shades; used when preset is Custom).",
                    },
                ),
                "layer_difference": (
                    "INT",
                    {
                        "default": 16,
                        "min": 1,
                        "max": 128,
                        "step": 1,
                        "tooltip": "Color difference threshold between layers (used when preset is Custom).",
                    },
                ),
                "corner_threshold": (
                    "INT",
                    {
                        "default": 60,
                        "min": 0,
                        "max": 180,
                        "step": 1,
                        "tooltip": "Minimum angle (degrees) to keep a sharp corner instead of smoothing (used when preset is Custom).",
                    },
                ),
                "path_precision": (
                    "INT",
                    {
                        "default": 3,
                        "min": 1,
                        "max": 8,
                        "step": 1,
                        "tooltip": "Decimal precision for SVG path coordinates.",
                    },
                ),
            },
        }

    def convert(
        self,
        image: Any,
        preset: str = "Color Icon / Emblem",
        mask: Any = None,
        invert_mask: bool = False,
        transparent_mask: bool = True,
        simplify_colors: int = 0,
        colormode: str = "color",
        hierarchical: str = "stacked",
        mode: str = "spline",
        filter_speckle: int = 4,
        color_precision: int = 6,
        layer_difference: int = 16,
        corner_threshold: int = 60,
        path_precision: int = 3,
    ) -> tuple[Any, str, str]:
        spec = VTRACER_PRESETS.get(preset, {})
        eff_colormode = str(spec.get("colormode", colormode))
        eff_hierarchical = str(spec.get("hierarchical", hierarchical))
        eff_mode = str(spec.get("mode", mode))
        eff_speckle = int(spec.get("filter_speckle", filter_speckle))
        eff_color_prec = int(spec.get("color_precision", color_precision))
        eff_layer_diff = int(spec.get("layer_difference", layer_difference))
        eff_corner = int(spec.get("corner_threshold", corner_threshold))

        proc_image = image
        if proc_image is not None and proc_image.shape[0] == 0:
            return (wrap_comfy_svg([]), "", json.dumps({"batch_size": 0}, indent=2))
        if int(simplify_colors or 0) > 0:
            proc_image = simplify_image_colors(proc_image, int(simplify_colors))

        batch_size = int(proc_image.shape[0])
        if batch_size == 0:
            return (wrap_comfy_svg([]), "", json.dumps({"batch_size": 0}, indent=2))
        height = int(proc_image.shape[1])
        width = int(proc_image.shape[2])

        svg_texts: list[str] = []
        t0 = monotonic()
        for i in range(batch_size):
            m_frame = None
            if mask is not None:
                m_ndim = getattr(mask, "ndim", 0)
                if m_ndim == 2:
                    m_frame = mask
                elif m_ndim >= 3:
                    m_frame = mask[min(i, int(mask.shape[0]) - 1)]
            svg_text = vectorize_image_vtracer(
                proc_image[i],
                mask_frame=m_frame,
                invert_mask=bool(invert_mask),
                transparent_mask=bool(transparent_mask),
                colormode=eff_colormode,
                hierarchical=eff_hierarchical,
                mode=eff_mode,
                filter_speckle=eff_speckle,
                color_precision=eff_color_prec,
                layer_difference=eff_layer_diff,
                corner_threshold=eff_corner,
                path_precision=int(path_precision),
            )
            svg_texts.append(svg_text)

        elapsed = round(monotonic() - t0, 4)
        svg_obj = wrap_comfy_svg(svg_texts)
        primary_svg_code = svg_texts[0] if svg_texts else ""

        stats = {
            "backend": "vtracer",
            "batch_size": batch_size,
            "width": width,
            "height": height,
            "preset": preset,
            "colormode": eff_colormode,
            "hierarchical": eff_hierarchical,
            "mode": eff_mode,
            "filter_speckle": eff_speckle,
            "color_precision": eff_color_prec,
            "layer_difference": eff_layer_diff,
            "corner_threshold": eff_corner,
            "path_precision": int(path_precision),
            "simplify_colors": int(simplify_colors or 0),
            "transparent_mask": bool(transparent_mask),
            "svg_bytes": len(primary_svg_code.encode("utf-8")),
            "elapsed_sec": elapsed,
        }
        return (svg_obj, primary_svg_code, json.dumps(stats, indent=2))


class ZiggartSVGSaverAndPreview:
    """Save SVG output to disk and render a crisp browser-native preview without Cairo dependencies."""

    CATEGORY = "Ziggart/Vector"
    FUNCTION = "save_and_preview"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("file_path", "svg_code")
    OUTPUT_NODE = True
    DESCRIPTION = (
        "Saves an SVG to ComfyUI's output directory and displays a live, sandboxed "
        "browser-native SVG preview directly on the node (no Cairo or resvg required)."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "ziggart_svg/vector",
                        "tooltip": "Output filename prefix relative to ComfyUI's output directory.",
                    },
                ),
                "save_to_disk": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Write the .svg file to ComfyUI's output directory.",
                    },
                ),
                "preview_background": (
                    ["checkerboard", "white", "dark"],
                    {
                        "default": "checkerboard",
                        "tooltip": "Background style for the browser-native SVG preview widget.",
                    },
                ),
            },
            "optional": {
                "svg": ("SVG",),
                "svg_code": ("STRING", {"forceInput": True}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "unique_id": "UNIQUE_ID",
            },
        }

    def save_and_preview(
        self,
        filename_prefix: str = "ziggart_svg/vector",
        save_to_disk: bool = True,
        preview_background: str = "checkerboard",
        svg: Any = None,
        svg_code: str = "",
        prompt: Any = None,
        unique_id: Any = None,
    ) -> dict[str, Any]:
        raw_items = extract_all_svg_texts_from_input(svg_obj=svg, svg_code=svg_code)
        if not raw_items:
            raise ValueError("ZiggartSVGSaverAndPreview requires either an 'svg' or 'svg_code' input.")

        validated_items = [extract_svg(item)[0] for item in raw_items]
        primary_svg = validated_items[0]
        primary_bytes = primary_svg.encode("utf-8")

        artifact_list: list[dict[str, Any]] = []
        file_path_str = ""
        filename = ""
        subfolder = ""

        if save_to_disk:
            for idx, item_svg in enumerate(validated_items):
                item_bytes = item_svg.encode("utf-8")
                out_path, fname, sub = _resolve_svg_output_path(filename_prefix)
                out_path.write_bytes(item_bytes)
                artifact_list.append(
                    {
                        "type": "svg",
                        "path": str(out_path),
                        "filename": fname,
                        "subfolder": sub,
                        "bytes": len(item_bytes),
                    }
                )
                if idx == 0:
                    file_path_str = str(out_path)
                    filename = fname
                    subfolder = sub

        vb_match = _VIEWBOX_RE.search(primary_svg)
        viewbox = vb_match.group(1) if vb_match else ""
        svg_b64 = base64.b64encode(primary_bytes).decode("ascii")

        batch_count = len(validated_items)
        metrics = {
            "bytes": len(primary_bytes),
            "batch_size": batch_count,
            "viewBox": viewbox,
            "saved": bool(save_to_disk),
        }
        if file_path_str:
            summary_text = (
                f"Saved {batch_count} SVGs ({filename}..., {len(primary_bytes):,} bytes)"
                if batch_count > 1
                else f"Saved {filename} ({len(primary_bytes):,} bytes)"
            )
        else:
            summary_text = f"Preview only ({len(primary_bytes):,} bytes)"

        ui_result = build_ui_result(
            (file_path_str, primary_svg),
            node_class="ZiggartSVGSaverAndPreview",
            texts=[summary_text],
            artifacts=artifact_list,
            metrics=metrics,
        )
        ui_result["ui"]["ziggart_svg_preview"] = [
            {
                "svg_b64": svg_b64,
                "filename": filename or "preview.svg",
                "subfolder": subfolder,
                "bytes": len(primary_bytes),
                "batch_size": batch_count,
                "viewBox": viewbox,
                "background": preview_background,
            }
        ]
        return ui_result


NODE_CLASS_MAPPINGS = {
    "ZiggartUnlimitedSVGLoader": ZiggartUnlimitedSVGLoader,
    "ZiggartImageToSVG": ZiggartImageToSVG,
    "ZiggartFastImageToSVG": ZiggartFastImageToSVG,
    "ZiggartSVGSaverAndPreview": ZiggartSVGSaverAndPreview,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZiggartUnlimitedSVGLoader": "Ziggart Unlimited-SVG Loader",
    "ZiggartImageToSVG": "Ziggart Image to SVG (Unlimited-SVG)",
    "ZiggartFastImageToSVG": "Ziggart Fast Image to SVG (VTracer)",
    "ZiggartSVGSaverAndPreview": "Ziggart SVG Saver & Preview",
}
