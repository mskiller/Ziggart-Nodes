"""Native ComfyUI CLIP backend for Baidu Unlimited-SVG (Image-to-SVG).

Upstream attribution & MIT License notice:
- Model & architecture: Baidu ERNIE Multimodal Team — https://huggingface.co/baidu/Unlimited-SVG
- ComfyUI native PyTorch / CLIP implementation & single-file checkpoint format:
  Terry Jia (jtydhr88) — https://github.com/jtydhr88/ComfyUI-UnlimitedSVG
  Repackaged weights: https://huggingface.co/jtydhr88/Unlimited-SVG-ComfyUI

Adapted from ComfyUI-UnlimitedSVG (MIT License, Copyright (c) 2026 Terry Jia,
Copyright (c) 2026 Baidu) for Ziggart-Nodes with standalone-testable helpers,
hardened XML tag recovery, and optional HuggingFace Hub auto-download.
"""

from __future__ import annotations

import logging
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from xml.etree import ElementTree

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover - allows pure-Python utility imports without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

try:
    import comfy.model_management as _comfy_mm
    import comfy.ops as _comfy_ops
    from comfy import sd1_clip as _sd1_clip
    from comfy.clip_model import CLIPEncoder as _CLIPEncoder
    from comfy.ldm.modules.attention import optimized_attention_for_device as _optimized_attention_for_device
    from comfy.ldm.sam3.sam import window_partition as _window_partition
    from comfy.ldm.sam3.sam import window_unpartition as _window_unpartition
    from comfy.text_encoders.llama import (
        MLP as _LlamaMLP,
        BaseGenerate as _BaseGenerate,
        BaseLlama as _BaseLlama,
        Llama2_ as _Llama2_,
        moe_experts_forward as _moe_experts_forward,
    )
    import comfy.sd as _comfy_sd
    import comfy.utils as _comfy_utils

    _HAS_COMFY_BACKEND = True
except Exception:  # pragma: no cover - allows standalone pytest execution outside ComfyUI
    _comfy_mm = None  # type: ignore[assignment]
    _comfy_ops = None  # type: ignore[assignment]
    _sd1_clip = None  # type: ignore[assignment]
    _CLIPEncoder = None  # type: ignore[assignment]
    _optimized_attention_for_device = None  # type: ignore[assignment]
    _window_partition = None  # type: ignore[assignment]
    _window_unpartition = None  # type: ignore[assignment]
    _LlamaMLP = None  # type: ignore[assignment]
    _BaseGenerate = None  # type: ignore[assignment]
    _BaseLlama = None  # type: ignore[assignment]
    _Llama2_ = None  # type: ignore[assignment]
    _moe_experts_forward = None  # type: ignore[assignment]
    _comfy_sd = None  # type: ignore[assignment]
    _comfy_utils = None  # type: ignore[assignment]
    _HAS_COMFY_BACKEND = False

try:
    import folder_paths as _folder_paths
except Exception:  # pragma: no cover
    _folder_paths = None  # type: ignore[assignment]


DEFAULT_HF_REPO_ID = "jtydhr88/Unlimited-SVG-ComfyUI"
DEFAULT_HF_FILENAME = "unlimited_svg.safetensors"
AUTO_DOWNLOAD_OPTION = f"Auto-download: {DEFAULT_HF_FILENAME} ({DEFAULT_HF_REPO_ID})"

IMAGE_TOKEN = 128815
IMAGE_SIZE = 2048

TAG_RE = re.compile(r"""<(/?)([A-Za-z][\w:.-]*)(?:[^<>"']|"[^"]*"|'[^']*')*?(/?)>""")
SVG_OPEN_TAG_RE = re.compile(r"<svg\b[^>]*>")

_sampled_tokens: ContextVar[tuple[list[int], Callable[[list[int]], None]] | None] = ContextVar(
    "ziggart_unlimited_svg_sampled_tokens", default=None
)

try:
    from comfy.text_encoders.token_stream import stream_generated_tokens
except Exception:  # pragma: no cover - fallback when ComfyUI lacks token_stream
    @contextmanager
    def stream_generated_tokens(callback: Callable[[list[int]], None]):
        token = _sampled_tokens.set(([], callback))
        try:
            yield
        finally:
            _sampled_tokens.reset(token)


# ---------------------------------------------------------------------------
# Pure geometry, canvas & SVG post-processing helpers (testable without ComfyUI)
# ---------------------------------------------------------------------------


def fit_box(height: int, width: int, size: int = IMAGE_SIZE) -> tuple[int, int, int, int]:
    """Compute centered aspect-preserving (x, y, new_width, new_height) inside a square canvas."""
    h = max(1, int(height))
    w = max(1, int(width))
    s = max(1, int(size))
    if w > h:
        new_width, new_height = s, max(1, round(h / w * s))
    else:
        new_width, new_height = max(1, round(w / h * s)), s
    return round((s - new_width) * 0.5), round((s - new_height) * 0.5), new_width, new_height


def pad_image(image: Any, size: int = IMAGE_SIZE) -> Any:
    """Resize and center an NHWC [0, 1] RGB tensor onto a 2048x2048 gray canvas normalized to [-1, 1]."""
    if torch is None or F is None:
        raise RuntimeError("PyTorch is required for pad_image().")
    img = image[:, :, :, :3].movedim(-1, 1)
    x, y, width, height = fit_box(int(img.shape[2]), int(img.shape[3]), size)
    if img.shape[2:] != (height, width):
        img = F.interpolate(img, size=(height, width), mode="bicubic", antialias=True)
    img = torch.clip(255.0 * img, 0, 255).round() / 255.0
    canvas = torch.full((img.shape[0], 3, size, size), 127 / 255, device=img.device, dtype=img.dtype)
    canvas[:, :, y : y + height, x : x + width] = img
    return canvas * 2.0 - 1.0


def simplify_image_colors(image: Any, num_colors: int = 0) -> Any:
    """Optionally denoise and median-cut quantize an NHWC [0, 1] RGB tensor to reduce SVG token count."""
    colors = int(num_colors or 0)
    if colors <= 0:
        return image
    if torch is None:
        raise RuntimeError("PyTorch is required for simplify_image_colors().")
    colors = max(2, min(256, colors))

    try:
        import numpy as np
        from PIL import Image, ImageFilter
    except ImportError as exc:  # pragma: no cover
        logging.warning("[Ziggart Unlimited-SVG] Pillow/numpy unavailable; skipping simplify_colors: %s", exc)
        return image

    if image.shape[0] == 0:
        return image

    rgb = image[..., :3]
    device = rgb.device
    dtype = rgb.dtype
    arr = torch.clamp(rgb.detach().float().cpu() * 255.0, 0.0, 255.0).round().to(torch.uint8).numpy()

    out_frames = []
    for i in range(arr.shape[0]):
        pil_img = Image.fromarray(arr[i], mode="RGB")
        pil_img = pil_img.filter(ImageFilter.MedianFilter(size=3))
        quantized = pil_img.quantize(
            colors=colors,
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.NONE,
        ).convert("RGB")
        out_frames.append(np.asarray(quantized, dtype=np.float32) / 255.0)

    stacked = np.stack(out_frames, axis=0)
    return torch.from_numpy(stacked).to(device=device, dtype=dtype)


def apply_white_mask(image: Any, mask: Any, invert_mask: bool = False) -> Any:
    """Composite masked regions onto white (1.0), supporting soft masks from LoadImage or AlphaMatte."""
    if mask is None or image is None or image.shape[0] == 0:
        return image
    if torch is None or F is None:
        raise RuntimeError("PyTorch is required for apply_white_mask().")
    m = mask
    if m.shape[0] == 0:
        return image
    if m.ndim == 2:
        m = m.unsqueeze(0)
    m = m.reshape(-1, 1, m.shape[-2], m.shape[-1]).float()
    if m.shape[0] == 1 and image.shape[0] > 1:
        m = m.expand(image.shape[0], -1, -1, -1)
    elif m.shape[0] < image.shape[0]:
        pad_n = image.shape[0] - m.shape[0]
        m = torch.cat([m, m[-1:].expand(pad_n, -1, -1, -1)], dim=0)
    elif m.shape[0] > image.shape[0]:
        m = m[: image.shape[0]]
    m = F.interpolate(m, size=image.shape[1:3], mode="bilinear", align_corners=False).movedim(1, -1)
    m = torch.clamp(m, 0.0, 1.0)
    if invert_mask:
        m = 1.0 - m
    if image.shape[0] == 0:
        return image

    rgb = image[..., :3]
    return torch.lerp(rgb, torch.ones_like(rgb), m.to(device=rgb.device, dtype=rgb.dtype))


def close_svg(text: str) -> tuple[str, int]:
    """Extract the first `<svg>...</svg>` block and auto-close any open tags left by max_length truncation."""
    if not text:
        return "", 0
    start = text.find("<svg")
    if start < 0:
        return "", 0
    open_tags: list[str] = []
    end = start
    for tag in TAG_RE.finditer(text, start):
        end = tag.end()
        is_closing = bool(tag.group(1))
        name = tag.group(2)
        is_self_closing = bool(tag.group(3))
        if is_closing:
            if open_tags:
                if open_tags[-1] == name:
                    open_tags.pop()
                elif name in open_tags:
                    # Unwind up to matching tag to stay XML-balanced.
                    idx = len(open_tags) - 1 - open_tags[::-1].index(name)
                    del open_tags[idx:]
        elif not is_self_closing:
            open_tags.append(name)
        if not open_tags and end > start:
            break
    if end <= start:
        return "", 0
    closed = text[start:end] + "".join(f"</{name}>" for name in reversed(open_tags))
    return closed, len(open_tags)


def extract_svg(text: str) -> tuple[str, int]:
    """Validate and return `(svg_markup, closed_open_tag_count)` from raw model text."""
    svg, open_tags = close_svg(text)
    if not svg:
        raise RuntimeError("The model did not write an SVG. Try another temperature or seed.")
    if open_tags:
        logging.warning(
            "[Ziggart Unlimited-SVG] SVG stopped at max_length; auto-closed %d open element(s). "
            "Increase max_length for the full drawing.",
            open_tags,
        )
    try:
        ElementTree.fromstring(svg)
    except ElementTree.ParseError as exc:
        raise RuntimeError(
            f"The model wrote an invalid SVG ({exc}). Try another temperature or seed."
        ) from exc
    return svg, open_tags


def ensure_svg_viewbox(svg: str, width: int, height: int) -> str:
    """Ensure the root `<svg>` tag defines a `viewBox` so the SVG scales cleanly in browsers and editors."""
    match = SVG_OPEN_TAG_RE.match(svg)
    if match is None:
        return svg
    root = match.group()
    if re.search(r'(?<=\s)viewBox=["\'][^"\']*["\']', root):
        return svg
    closing = "/>" if root.endswith("/>") else ">"
    body = root[: -len(closing)]
    body += f' viewBox="0 0 {int(width)} {int(height)}"'
    return body + closing + svg[len(root) :]


def vectorize_image_vtracer(
    image_frame: Any,
    mask_frame: Any = None,
    *,
    invert_mask: bool = False,
    transparent_mask: bool = True,
    colormode: str = "color",
    hierarchical: str = "stacked",
    mode: str = "spline",
    filter_speckle: int = 4,
    color_precision: int = 6,
    layer_difference: int = 16,
    corner_threshold: int = 60,
    length_threshold: float = 4.0,
    max_iterations: int = 10,
    splice_threshold: int = 45,
    path_precision: int = 3,
) -> str:
    """Vectorize a single HWC [0, 1] RGB/RGBA frame into SVG using the optional Rust `vtracer` package."""
    try:
        import vtracer
    except ImportError as exc:
        raise RuntimeError(
            "The optional 'vtracer' package is required for ZiggartFastImageToSVG. "
            "Install it in your ComfyUI Python environment with: pip install vtracer"
        ) from exc

    import numpy as np
    from PIL import Image

    if torch is not None and isinstance(image_frame, torch.Tensor):
        arr = image_frame.detach().float().cpu().numpy()
    else:
        arr = np.asarray(image_frame, dtype=np.float32)

    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected HWC RGB/RGBA image frame, got shape {arr.shape}.")

    height, width = int(arr.shape[0]), int(arr.shape[1])
    rgb_f = np.clip(arr[..., :3], 0.0, 1.0)

    alpha_u8 = None
    if mask_frame is not None:
        if torch is not None and isinstance(mask_frame, torch.Tensor):
            m = mask_frame.detach().float().cpu().numpy()
        else:
            m = np.asarray(mask_frame, dtype=np.float32)
        while m.ndim > 2:
            m = m[0]
        m = np.clip(m, 0.0, 1.0)
        if m.shape != (height, width):
            m_pil = Image.fromarray((m * 255.0).round().astype(np.uint8), mode="L").resize(
                (width, height), resample=Image.Resampling.BILINEAR
            )
            m = np.asarray(m_pil, dtype=np.float32) / 255.0
        if invert_mask:
            m = 1.0 - m
        # ComfyUI LoadImage convention: m=1.0 is transparent background, m=0.0 is foreground
        if transparent_mask:
            alpha_u8 = np.clip((1.0 - m) * 255.0, 0.0, 255.0).round().astype(np.uint8)
        else:
            rgb_f = rgb_f * (1.0 - m[..., None]) + m[..., None]
    elif arr.shape[2] >= 4:
        alpha_u8 = np.clip(arr[..., 3] * 255.0, 0.0, 255.0).round().astype(np.uint8)

    rgb_u8 = np.clip(rgb_f * 255.0, 0.0, 255.0).round().astype(np.uint8)
    if alpha_u8 is not None:
        rgba_u8 = np.concatenate([rgb_u8, alpha_u8[..., None]], axis=-1)
        pil_img = Image.fromarray(rgba_u8, mode="RGBA")
    else:
        pil_img = Image.fromarray(rgb_u8, mode="RGB")

    buf = BytesIO()
    pil_img.save(buf, format="PNG")

    raw_svg = vtracer.convert_raw_image_to_svg(
        buf.getvalue(),
        img_format="png",
        colormode=str(colormode),
        hierarchical=str(hierarchical),
        mode=str(mode),
        filter_speckle=int(filter_speckle),
        color_precision=int(color_precision),
        layer_difference=int(layer_difference),
        corner_threshold=int(corner_threshold),
        length_threshold=float(length_threshold),
        max_iterations=int(max_iterations),
        splice_threshold=int(splice_threshold),
        path_precision=int(path_precision),
    )
    svg, _ = extract_svg(raw_svg)
    return ensure_svg_viewbox(svg, width=width, height=height)


def crop_canvas(svg: str, height: int, width: int, fit: bool = False) -> str:
    """Rewrite root `<svg>` viewBox/width/height from the padded 1024-unit canvas back to image aspect."""
    match = SVG_OPEN_TAG_RE.match(svg)
    if match is None:
        return svg
    x, y, w, h = (v * 1024 / IMAGE_SIZE for v in fit_box(height, width, IMAGE_SIZE))
    root = match.group()
    closing = "/>" if root.endswith("/>") else ">"
    body = root[: -len(closing)]

    if re.search(r'(?<=\s)viewBox=["\'][^"\']*["\']', body):
        body = re.sub(r'(?<=\s)viewBox=["\'][^"\']*["\']', f'viewBox="{x:g} {y:g} {w:g} {h:g}"', body)
    else:
        body += f' viewBox="{x:g} {y:g} {w:g} {h:g}"'

    if re.search(r'(?<=\s)width=["\'][^"\']*["\']', body):
        body = re.sub(
            r'(?<=\s)width=["\'][^"\']*["\']',
            'width="100%"' if fit else f'width="{int(width)}"',
            body,
        )
    elif not fit:
        body += f' width="{int(width)}"'

    if re.search(r'(?<=\s)height=["\'][^"\']*["\']', body):
        body = re.sub(
            r'(?<=\s)height=["\'][^"\']*["\']',
            "" if fit else f'height="{int(height)}"',
            body,
        )
    elif not fit:
        body += f' height="{int(height)}"'

    return body + closing + svg[len(root) :]


def extract_all_svg_texts_from_input(svg_obj: Any = None, svg_code: str = "") -> list[str]:
    """Extract all UTF-8 SVG strings from a ComfyUI `SVG` batch object, `BytesIO`, or `svg_code`."""
    if svg_obj is not None:
        data = getattr(svg_obj, "data", None)
        if isinstance(data, (list, tuple)) and data:
            out: list[str] = []
            for item in data:
                if isinstance(item, BytesIO):
                    out.append(item.getvalue().decode("utf-8", errors="replace"))
                elif isinstance(item, (bytes, bytearray)):
                    out.append(bytes(item).decode("utf-8", errors="replace"))
                else:
                    out.append(str(item))
            if any(s.strip() for s in out):
                return [s for s in out if s.strip()]
        if isinstance(svg_obj, BytesIO):
            txt = svg_obj.getvalue().decode("utf-8", errors="replace")
            if txt.strip():
                return [txt]
        elif isinstance(svg_obj, (bytes, bytearray)):
            txt = bytes(svg_obj).decode("utf-8", errors="replace")
            if txt.strip():
                return [txt]
        elif isinstance(svg_obj, str) and svg_obj.strip():
            return [svg_obj]
    if svg_code and str(svg_code).strip():
        return [str(svg_code)]
    return []


def extract_svg_text_from_input(svg_obj: Any = None, svg_code: str = "") -> str:
    """Extract primary UTF-8 SVG string from either a ComfyUI `SVG` object, `BytesIO`, or `svg_code`."""
    items = extract_all_svg_texts_from_input(svg_obj=svg_obj, svg_code=svg_code)
    return items[0] if items else ""


def wrap_comfy_svg(svg_texts: list[str]) -> Any:
    """Wrap UTF-8 SVG strings in ComfyUI's native `SVG` container when available."""
    buffers = [BytesIO(s.encode("utf-8")) for s in svg_texts]
    try:
        from comfy_api.latest._util.image_types import SVG

        return SVG(buffers)
    except Exception:
        # Lightweight compatible fallback for standalone/test execution
        return SimpleNamespace(data=buffers)


# ---------------------------------------------------------------------------
# Weight resolution & HuggingFace Hub auto-download
# ---------------------------------------------------------------------------


def get_text_encoders_dirs() -> list[str]:
    """Return sanitized ComfyUI `text_encoders` directories, preferring `text_encoders/` over legacy `clip/`."""
    raw_paths: list[str] = []
    if _folder_paths is not None:
        try:
            raw_paths = list(_folder_paths.get_folder_paths("text_encoders") or [])
        except Exception:
            raw_paths = []
    cleaned: list[str] = []
    for p in raw_paths:
        # Guard against inline YAML comments parsed into folder_paths entries
        s = re.split(r"\s+#", str(p), maxsplit=1)[0].strip()
        if s:
            stripped = s.rstrip("/\\")
            if stripped and not (len(stripped) == 2 and stripped[1] == ":"):
                s = stripped
            s = os.path.normpath(s)
            if s not in cleaned:
                cleaned.append(s)

    def _dir_leaf_lower(path_str: str) -> str:
        parts = [part for part in re.split(r"[/\\]+", path_str) if part]
        return parts[-1].lower() if parts else ""

    # Prefer dedicated text_encoders/ directory over legacy clip/
    cleaned.sort(key=lambda d: (0 if _dir_leaf_lower(d) == "text_encoders" else 1))
    if cleaned:
        return cleaned
    fallback = Path(__file__).resolve().parent / ".cache" / "text_encoders"
    fallback.mkdir(parents=True, exist_ok=True)
    return [str(fallback)]


def list_text_encoder_files() -> list[str]:
    """List available files in ComfyUI `text_encoders` with the auto-download option first."""
    files: list[str] = []
    if _folder_paths is not None:
        try:
            files = list(_folder_paths.get_filename_list("text_encoders") or [])
        except Exception:
            files = []
    options = [AUTO_DOWNLOAD_OPTION]
    for name in files:
        if name not in options:
            options.append(name)
    return options


def ensure_unlimited_svg_weights(
    auto_download: bool = True,
    repo_id: str = DEFAULT_HF_REPO_ID,
    filename: str = DEFAULT_HF_FILENAME,
    target_dir: str | None = None,
) -> str:
    """Locate `unlimited_svg.safetensors` in `text_encoders`, optionally downloading from HuggingFace."""
    search_dirs = [target_dir] if target_dir else get_text_encoders_dirs()
    for d in search_dirs:
        candidate = Path(d) / filename
        if candidate.is_file() and candidate.stat().st_size > 0:
            return str(candidate)

    if not auto_download:
        raise FileNotFoundError(
            f"Unlimited-SVG weights '{filename}' not found in {search_dirs} and auto_download is disabled. "
            f"Download from https://huggingface.co/{repo_id} into ComfyUI/models/text_encoders/."
        )

    dest_dir = Path(search_dirs[0])
    dest_dir.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for auto-downloading Unlimited-SVG weights. "
            f"Install it or manually place '{filename}' from https://huggingface.co/{repo_id} "
            f"into '{dest_dir}'."
        ) from exc

    logging.info("[Ziggart Unlimited-SVG] Downloading %s/%s into %s ...", repo_id, filename, dest_dir)
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(dest_dir),
    )
    return str(downloaded)


# ---------------------------------------------------------------------------
# Native PyTorch DeepEncoder + DeepSeek MoE Decoder (adapted from jtydhr88)
# ---------------------------------------------------------------------------

if _HAS_COMFY_BACKEND and torch is not None and nn is not None:

    def _rel_pos_table(rel_pos, size):
        length = 2 * size - 1
        if rel_pos.shape[0] != length:
            rel_pos = (
                F.interpolate(rel_pos.float().T.unsqueeze(0), size=length, mode="linear")
                .squeeze(0)
                .T.to(rel_pos.dtype)
            )
        coords = torch.arange(size, device=rel_pos.device)
        return rel_pos[coords[:, None] - coords[None, :] + size - 1]

    def _resize_grid(grid, size):
        if grid.shape[1:3] == size:
            return grid
        return (
            F.interpolate(
                grid.permute(0, 3, 1, 2).float(),
                size=size,
                mode="bicubic",
                antialias=True,
                align_corners=False,
            )
            .permute(0, 2, 3, 1)
            .to(grid.dtype)
        )

    class SamAttention(nn.Module):
        def __init__(self, dim, num_heads, input_size, device=None, dtype=None, operations=None):
            super().__init__()
            self.num_heads = num_heads
            self.qkv = operations.Linear(dim, dim * 3, device=device, dtype=dtype)
            self.proj = operations.Linear(dim, dim, device=device, dtype=dtype)
            self.rel_pos_h = nn.Parameter(
                torch.empty(2 * input_size - 1, dim // num_heads, device=device, dtype=dtype)
            )
            self.rel_pos_w = nn.Parameter(
                torch.empty(2 * input_size - 1, dim // num_heads, device=device, dtype=dtype)
            )

        def forward(self, x, optimized_attention):
            B, H, W, _ = x.shape
            q, k, v = (
                self.qkv(x)
                .view(B, H * W, 3, self.num_heads, -1)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            rel_h = _rel_pos_table(_comfy_ops.cast_to_input(self.rel_pos_h, x), H)
            rel_w = _rel_pos_table(_comfy_ops.cast_to_input(self.rel_pos_w, x), W)
            out = []
            for head in range(self.num_heads):
                r_q = q[:, head].reshape(B, H, W, -1)
                bias = (
                    torch.einsum("bhwc,hkc->bhwk", r_q, rel_h).unsqueeze(-1)
                    + torch.einsum("bhwc,wkc->bhwk", r_q, rel_w).unsqueeze(-2)
                )
                out.append(
                    optimized_attention(
                        q[:, head : head + 1],
                        k[:, head : head + 1],
                        v[:, head : head + 1],
                        1,
                        mask=bias.reshape(B, 1, H * W, H * W),
                        skip_reshape=True,
                    )
                )
            return self.proj(torch.cat(out, dim=-1).view(B, H, W, -1))

    class SamBlock(nn.Module):
        def __init__(self, dim, num_heads, window_size, input_size, device=None, dtype=None, operations=None):
            super().__init__()
            self.window_size = window_size
            self.norm1 = operations.LayerNorm(dim, eps=1e-6, device=device, dtype=dtype)
            self.attn = SamAttention(
                dim, num_heads, window_size or input_size, device=device, dtype=dtype, operations=operations
            )
            self.norm2 = operations.LayerNorm(dim, eps=1e-6, device=device, dtype=dtype)
            self.lin1 = operations.Linear(dim, dim * 4, device=device, dtype=dtype)
            self.lin2 = operations.Linear(dim * 4, dim, device=device, dtype=dtype)

        def forward(self, x, optimized_attention):
            h = self.norm1(x)
            if self.window_size > 0:
                H, W = h.shape[1:3]
                h, pad_hw = _window_partition(h, self.window_size)
                h = _window_unpartition(self.attn(h, optimized_attention), self.window_size, pad_hw, (H, W))
            else:
                h = self.attn(h, optimized_attention)
            x = x + h
            return x + self.lin2(F.gelu(self.lin1(self.norm2(x))))

    class SamEncoder(nn.Module):
        def __init__(self, device=None, dtype=None, operations=None):
            super().__init__()
            self.patch_embed = operations.Conv2d(3, 768, kernel_size=16, stride=16, device=device, dtype=dtype)
            self.pos_embed = nn.Parameter(torch.empty(1, 64, 64, 768, device=device, dtype=dtype))
            self.blocks = nn.ModuleList(
                [
                    SamBlock(
                        768,
                        12,
                        0 if i in (2, 5, 8, 11) else 14,
                        64,
                        device=device,
                        dtype=dtype,
                        operations=operations,
                    )
                    for i in range(12)
                ]
            )
            self.neck = nn.ModuleList(
                [
                    operations.Conv2d(768, 256, kernel_size=1, bias=False, device=device, dtype=dtype),
                    operations.LayerNorm(256, eps=1e-6, device=device, dtype=dtype),
                    operations.Conv2d(256, 256, kernel_size=3, padding=1, bias=False, device=device, dtype=dtype),
                    operations.LayerNorm(256, eps=1e-6, device=device, dtype=dtype),
                ]
            )
            self.net_2 = operations.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False, device=device, dtype=dtype)
            self.net_3 = operations.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1, bias=False, device=device, dtype=dtype)

        def forward(self, x):
            x = self.patch_embed(x).permute(0, 2, 3, 1)
            x = x + _resize_grid(_comfy_ops.cast_to_input(self.pos_embed, x), x.shape[1:3])
            optimized_attention = _optimized_attention_for_device(x.device, mask=True, small_input=True)
            for block in self.blocks:
                x = block(x, optimized_attention)
            x = self.neck[1](self.neck[0](x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1))
            x = self.neck[3](self.neck[2](x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1))
            return self.net_3(self.net_2(x.permute(0, 3, 1, 2)))

    class ClipEncoder(nn.Module):
        def __init__(self, device=None, dtype=None, operations=None):
            super().__init__()
            self.class_embedding = nn.Parameter(torch.empty(1024, device=device, dtype=dtype))
            self.position_embedding = nn.Parameter(torch.empty(257, 1024, device=device, dtype=dtype))
            self.pre_layrnorm = operations.LayerNorm(1024, device=device, dtype=dtype)
            self.encoder = _CLIPEncoder(24, 1024, 16, 4096, "quick_gelu", dtype, device, operations)

        def forward(self, x):
            B, C, H, W = x.shape
            pos = _comfy_ops.cast_to_input(self.position_embedding, x)
            x = x.permute(0, 2, 3, 1) + _resize_grid(pos[1:].view(1, 16, 16, C), (H, W))
            cls = _comfy_ops.cast_to_input(self.class_embedding, x) + pos[0]
            x = torch.cat((cls.expand(B, 1, C), x.view(B, H * W, C)), dim=1)
            return self.encoder(self.pre_layrnorm(x))[0][:, 1:]

    class DeepEncoder(nn.Module):
        def __init__(self, hidden_size, device=None, dtype=None, operations=None):
            super().__init__()
            self.sam = SamEncoder(device=device, dtype=dtype, operations=operations)
            self.clip = ClipEncoder(device=device, dtype=dtype, operations=operations)
            self.projector = operations.Linear(2048, hidden_size, device=device, dtype=dtype)
            self.image_newline = nn.Parameter(torch.empty(hidden_size, device=device, dtype=dtype))
            self.view_separator = nn.Parameter(torch.empty(hidden_size, device=device, dtype=dtype))

        def forward(self, x):
            sam = self.sam(x)
            H, W = sam.shape[2:]
            x = self.projector(torch.cat((self.clip(sam), sam.flatten(2).transpose(1, 2)), dim=-1))
            newline = _comfy_ops.cast_to_input(self.image_newline, x).expand(H, 1, -1)
            x = torch.cat((x.view(H, W, -1), newline), dim=1).view(H * (W + 1), -1)
            return torch.cat((x, _comfy_ops.cast_to_input(self.view_separator, x).unsqueeze(0)))

    @dataclass
    class UnlimitedSVGConfig:
        vocab_size: int = 129280
        hidden_size: int = 1280
        intermediate_size: int = 6848
        moe_intermediate_size: int = 896
        num_hidden_layers: int = 12
        num_attention_heads: int = 10
        num_key_value_heads: int = 10
        num_experts: int = 64
        num_experts_per_tok: int = 6
        num_shared_experts: int = 2
        rms_norm_eps: float = 1e-6
        rope_theta: float = 10000.0
        transformer_type: str = "llama"
        head_dim: int = 128
        rms_norm_add: bool = False
        mlp_activation: str = "silu"
        qkv_bias: bool = False
        rope_dims: Any = None
        q_norm: Any = None
        k_norm: Any = None
        rope_scale: Any = None
        final_norm: bool = True
        lm_head: bool = True
        stop_tokens: Any = None

        def __post_init__(self):
            if self.stop_tokens is None:
                self.stop_tokens = [1]

    class DeepseekExperts(nn.Module):
        def __init__(self, config, device=None, dtype=None, ops=None):
            super().__init__()
            self.num_experts = config.num_experts
            self.gate_up_proj = ops.MoEExperts(
                num_experts=config.num_experts,
                in_features=config.hidden_size,
                out_features=2 * config.moe_intermediate_size,
                bias=False,
                device=device,
                dtype=dtype,
            )
            self.down_proj = ops.MoEExperts(
                num_experts=config.num_experts,
                in_features=config.moe_intermediate_size,
                out_features=config.hidden_size,
                bias=False,
                device=device,
                dtype=dtype,
            )

        def forward(self, x, topk_idx, topk_weight):
            return _moe_experts_forward(
                x,
                topk_idx,
                topk_weight,
                self.num_experts,
                self.gate_up_proj,
                self.down_proj,
                _comfy_ops._swiglu_eager,
            )

    class DeepseekMoE(nn.Module):
        def __init__(self, config, device=None, dtype=None, ops=None):
            super().__init__()
            self.top_k = config.num_experts_per_tok
            self.gate = ops.Linear(config.hidden_size, config.num_experts, bias=False, device=device, dtype=dtype)
            self.experts = DeepseekExperts(config, device=device, dtype=dtype, ops=ops)
            self.shared_experts = _LlamaMLP(
                config,
                device=device,
                dtype=dtype,
                ops=ops,
                intermediate_size=config.moe_intermediate_size * config.num_shared_experts,
            )

        def forward(self, x):
            flat = x.reshape(-1, x.shape[-1])
            topk_weight, topk_idx = torch.topk(
                self.gate(flat.float()).softmax(dim=-1), k=self.top_k, dim=-1, sorted=False
            )
            return self.experts(flat, topk_idx, topk_weight.to(x.dtype)).view(x.shape) + self.shared_experts(x)

    class DeepseekDecoder(_Llama2_):
        def __init__(self, config, device=None, dtype=None, ops=None):
            super().__init__(config, device=device, dtype=dtype, ops=ops)
            for layer in self.layers[1:]:
                layer.mlp = DeepseekMoE(config, device=device, dtype=dtype, ops=ops)

    class UnlimitedSVG(_BaseLlama, _BaseGenerate, nn.Module):
        def __init__(self, config_dict, dtype, device, operations):
            super().__init__()
            config = UnlimitedSVGConfig(**config_dict)
            self.num_layers = config.num_hidden_layers
            self.model = DeepseekDecoder(config, device=device, dtype=dtype, ops=operations)
            self.vision = DeepEncoder(config.hidden_size, device=device, dtype=dtype, operations=operations)
            self.dtype = dtype

        def preprocess_embed(self, embed, device):
            if embed["type"] == "image":
                return self.vision(pad_image(embed["data"].to(device, dtype=torch.float32))), None
            return None, None

        def sample_token(self, *args, **kwargs):
            token = super().sample_token(*args, **kwargs)
            stream = _sampled_tokens.get()
            if stream is not None:
                ids, callback = stream
                ids.append(token.item())
                callback(ids)
            return token

    class UnlimitedSVGTokenizer_(_sd1_clip.SDTokenizer):
        def __init__(self, embedding_directory=None, tokenizer_data=None):
            super().__init__(
                pad_with_end=False,
                embedding_directory=embedding_directory,
                embedding_size=1280,
                embedding_key="unlimited_svg",
                has_start_token=True,
                has_end_token=False,
                pad_to_max_length=False,
                max_length=99999999,
                min_length=1,
                pad_token=2,
                disable_weights=True,
                tokenizer_data=tokenizer_data or {},
            )

    class UnlimitedSVGTokenizer(_sd1_clip.SD1Tokenizer):
        def __init__(self, embedding_directory=None, tokenizer_data=None):
            super().__init__(
                embedding_directory=embedding_directory,
                tokenizer_data=tokenizer_data or {},
                name="unlimited_svg",
                tokenizer=UnlimitedSVGTokenizer_,
            )

        def tokenize_with_weights(self, text, return_word_ids=False, images=None, **kwargs):
            img_list = list(images) if images is not None else []
            image = kwargs.get("image", None)
            if image is not None and len(img_list) == 0:
                img_list = [image[i : i + 1] for i in range(image.shape[0])]
            tokens = super().tokenize_with_weights(
                "<image> " * len(img_list) + text, return_word_ids=return_word_ids, **kwargs
            )
            img_iter = iter(img_list)
            for r in tokens["unlimited_svg"]:
                for i in range(len(r)):
                    if r[i][0] == IMAGE_TOKEN:
                        r[i] = ({"type": "image", "data": next(img_iter)},) + r[i][1:]
            return tokens

    class UnlimitedSVGClipModel(_sd1_clip.SDClipModel):
        def __init__(self, device="cpu", dtype=None, model_options=None):
            super().__init__(
                device=device,
                layer="last",
                layer_idx=None,
                textmodel_json_config={},
                dtype=dtype,
                special_tokens={"pad": 2},
                layer_norm_hidden_state=False,
                model_class=UnlimitedSVG,
                model_options=model_options or {},
            )

    class UnlimitedSVGTEModel(_sd1_clip.SD1ClipModel):
        def __init__(self, device="cpu", dtype=None, model_options=None):
            super().__init__(
                device=device,
                dtype=dtype,
                name="unlimited_svg",
                clip_model=UnlimitedSVGClipModel,
                model_options=model_options or {},
            )

        def memory_estimation_function(self, tokens, device=None):
            return 6 * 1024**3

    def build_unlimited_svg_te(dtype_llama):
        class UnlimitedSVGTEModel_(UnlimitedSVGTEModel):
            def __init__(self, device="cpu", dtype=None, model_options=None):
                opts = (model_options or {}).copy()
                opts["custom_operations"] = _comfy_ops.mixed_precision_ops(
                    {}, dtype_llama, full_precision_mm=False
                )
                super().__init__(device=device, dtype=dtype_llama, model_options=opts)

        return UnlimitedSVGTEModel_

else:  # pragma: no cover - placeholders when ComfyUI runtime is unavailable
    UnlimitedSVGTokenizer = None  # type: ignore[assignment]

    def build_unlimited_svg_te(dtype_llama):
        raise RuntimeError(
            "ComfyUI runtime (comfy.sd, comfy.ops, comfy.text_encoders.llama) is required to instantiate Unlimited-SVG."
        )


def validate_unlimited_svg_state_dict(sd: dict[str, Any]) -> None:
    """Validate that a loaded safetensors state_dict is a jtydhr88 ComfyUI Unlimited-SVG checkpoint."""
    if "tokenizer_json" not in sd or "vision.sam.pos_embed" not in sd or "model.norm.weight" not in sd:
        raise ValueError(
            "Not a ComfyUI Unlimited-SVG model file (missing 'tokenizer_json', 'vision.sam.pos_embed', or 'model.norm.weight'). "
            f"Use the pre-converted checkpoint from https://huggingface.co/{DEFAULT_HF_REPO_ID} "
            "(or convert raw baidu/Unlimited-SVG weights with jtydhr88's scripts/convert_weights.py)."
        )


_KEEP_ON_GPU_MIN_FREE_BYTES = 9 * 1024**3
_KEEP_ON_GPU_MIN_TOTAL_BYTES = int(11.5 * 1024**3)
VALID_COMPILE_MODES = ("off", "default", "reduce-overhead")


def _should_pin_on_gpu(keep_on_gpu: bool, device: Any) -> bool:
    """Return True when weights should be pinned on GPU (avoiding dynamic CPU<->GPU staging)."""
    if not keep_on_gpu or device is None:
        return False
    dev_type = getattr(device, "type", str(device))
    if str(dev_type).lower() == "cpu":
        return False
    free_bytes = 0
    total_bytes = 0
    if _comfy_mm is not None:
        try:
            free_bytes = int(_comfy_mm.get_free_memory(device) or 0)
        except Exception:
            free_bytes = 0
        try:
            total_bytes = int(_comfy_mm.get_total_memory(device) or 0)
        except Exception:
            total_bytes = 0
    if free_bytes == 0 and total_bytes == 0 and torch is not None and torch.cuda.is_available():
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
        except Exception:
            pass
    if free_bytes >= _KEEP_ON_GPU_MIN_FREE_BYTES:
        return True
    if total_bytes >= _KEEP_ON_GPU_MIN_TOTAL_BYTES:
        return True
    return False


def _maybe_compile_decoder(clip: Any, compile_mode: str) -> bool:
    """Compile the loaded DeepseekDecoder in-place when requested (after state_dict load)."""
    mode = (compile_mode or "off").strip().lower()
    if mode == "off" or torch is None or not hasattr(torch, "compile"):
        return False
    if mode not in VALID_COMPILE_MODES:
        logging.warning("[Ziggart Unlimited-SVG] Unknown compile_mode '%s'; skipping torch.compile.", mode)
        return False
    try:
        cond_stage = getattr(clip, "cond_stage_model", None)
        clip_model = getattr(cond_stage, "unlimited_svg", None)
        transformer = getattr(clip_model, "transformer", None)
        decoder = getattr(transformer, "model", None)
        if decoder is None:
            return False
        if hasattr(decoder, "compile"):
            decoder.compile(mode=mode, dynamic=True)
        else:
            transformer.model = torch.compile(decoder, mode=mode, dynamic=True)
        logging.info("[Ziggart Unlimited-SVG] Enabled torch.compile(mode=%s, dynamic=True) on DeepseekDecoder.", mode)
        return True
    except Exception as exc:
        logging.warning("[Ziggart Unlimited-SVG] torch.compile(%s) skipped: %s", mode, exc)
        return False


def load_unlimited_svg_clip(
    path: str,
    keep_on_gpu: bool = True,
    compile_mode: str = "off",
) -> Any:
    """Load `unlimited_svg.safetensors` into ComfyUI's native `comfy.sd.CLIP` wrapper."""
    if _comfy_utils is None or _comfy_sd is None:
        raise RuntimeError("ComfyUI runtime (comfy.utils, comfy.sd) is required to load Unlimited-SVG.")
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"Unlimited-SVG checkpoint not found: {path}")

    sd = _comfy_utils.load_torch_file(path, safe_load=True)
    validate_unlimited_svg_state_dict(sd)

    tokenizer_tensor = sd.pop("tokenizer_json")
    tokenizer_json = tokenizer_tensor.numpy().tobytes().decode("utf-8")
    tokenizer_data = {"unlimited_svg_tokenizer_json": tokenizer_json}

    model_dtype = sd["model.norm.weight"].dtype
    if torch is not None and torch.cuda.is_available() and model_dtype == torch.bfloat16:
        try:
            if not torch.cuda.is_bf16_supported():
                logging.warning(
                    "[Ziggart Unlimited-SVG] Active GPU does not report native BF16 support; "
                    "inference may be slower or require FP32 fallback."
                )
        except Exception:
            pass

    model_options: dict[str, Any] = {}
    if _comfy_mm is not None:
        try:
            gpu_device = _comfy_mm.get_torch_device()
            if _should_pin_on_gpu(bool(keep_on_gpu), gpu_device):
                model_options["load_device"] = gpu_device
                model_options["offload_device"] = gpu_device
                logging.info(
                    "[Ziggart Unlimited-SVG] Pinning weights on %s (keep_on_gpu=True; dynamic CPU staging disabled).",
                    gpu_device,
                )
        except Exception as exc:
            logging.debug("[Ziggart Unlimited-SVG] Could not configure keep_on_gpu: %s", exc)

    target = SimpleNamespace(
        params={},
        clip=build_unlimited_svg_te(model_dtype),
        tokenizer=UnlimitedSVGTokenizer,
    )
    emb_dir = _folder_paths.get_folder_paths("embeddings") if _folder_paths is not None else None
    clip = _comfy_sd.CLIP(
        target,
        embedding_directory=emb_dir,
        tokenizer_data=tokenizer_data,
        parameters=_comfy_utils.calculate_parameters(sd),
        model_options=model_options,
        state_dict=[sd],
    )
    _maybe_compile_decoder(clip, compile_mode)
    return clip
