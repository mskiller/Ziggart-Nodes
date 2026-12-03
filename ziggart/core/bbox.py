"""Shared bounding-box parsing, mod-8 padded cropping, and preview drawing helpers."""

from __future__ import annotations

import importlib
import json
import math
import re
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from .imaging import ensure_rgb_tensor


def _import_root_module(module_name: str) -> Any:
    pkg = __package__ or ""
    if ".ziggart." in pkg:
        root_pkg = pkg.split(".ziggart.", 1)[0]
        return importlib.import_module(f"{root_pkg}.{module_name}")
    if pkg.endswith(".ziggart"):
        root_pkg = pkg.rsplit(".ziggart", 1)[0]
        return importlib.import_module(f"{root_pkg}.{module_name}")
    return importlib.import_module(module_name)


def _strip_thinking_tags(text: str) -> str:
    try:
        return _import_root_module("embedded_model").strip_thinking_tags(text)
    except Exception:
        return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE)


def _infer_coord_scales(
    coords: tuple[float, float, float, float],
    raw_strings: tuple[str, str, str, str],
    img_w: int,
    img_h: int,
) -> tuple[float, float]:
    """
    Infer `(scale_x, scale_y)` uniformly across all 4 coordinates of a bounding box:
    - `[0..1]` normalized floats -> `(img_w, img_h)`
    - `[0..1000]` normalized coords -> `(img_w / 1000.0, img_h / 1000.0)`
    - raw pixel coords (`> 1000`) -> `(1.0, 1.0)`
    """
    max_val = max(coords)
    has_decimal = any("." in s for s in raw_strings)
    if max_val < 1.0 or (max_val == 1.0 and has_decimal):
        return float(img_w), float(img_h)
    if max_val <= 1000.0:
        return img_w / 1000.0, img_h / 1000.0
    return 1.0, 1.0


def _safe_float(raw: str) -> float | None:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def parse_bounding_boxes(text: str, img_w: int, img_h: int) -> list[tuple[int, int, int, int]]:
    """
    Extract bounding boxes `(x0, y0, x1, y1)` in image pixel coordinates from VLM response text.
    Handles multiple coordinate representations:
    1. Qwen-VL style: `"box_2d": [ymin, xmin, ymax, xmax]`
    2. WeVisOne-VL discrete token syntax: `<x0><y0><x1><y1>` (with optional whitespace)
    3. Point-pair syntax: `(x0, y0), (x1, y1)` or `<box>(x0, y0), (x1, y1)</box>`
    4. Bracketed sequences: `[x0, y0, x1, y1]` normalized to 1000, 1.0, or raw pixels.
    """
    cleaned_text = _strip_thinking_tags(text or "")
    boxes: list[tuple[int, int, int, int]] = []

    def _append_scaled(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        scale_x: float,
        scale_y: float,
    ) -> None:
        px0 = int(round(min(x0, x1) * scale_x))
        py0 = int(round(min(y0, y1) * scale_y))
        px1 = int(round(max(x0, x1) * scale_x))
        py1 = int(round(max(y0, y1) * scale_y))
        px0 = max(0, min(img_w, px0))
        py0 = max(0, min(img_h, py0))
        px1 = max(0, min(img_w, px1))
        py1 = max(0, min(img_h, py1))
        if px1 > px0 and py1 > py0:
            boxes.append((px0, py0, px1, py1))

    # 1. Explicit JSON-like box_2d: [ymin, xmin, ymax, xmax]
    box_2d_matches = re.findall(
        r'box_2d[\"\'\s]*:\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]',
        cleaned_text,
        re.IGNORECASE,
    )
    if box_2d_matches:
        for y0_s, x0_s, y1_s, x1_s in box_2d_matches:
            vals = (_safe_float(x0_s), _safe_float(y0_s), _safe_float(x1_s), _safe_float(y1_s))
            if any(v is None for v in vals):
                continue
            x0, y0, x1, y1 = vals  # type: ignore[misc]
            scale_x, scale_y = _infer_coord_scales(
                (x0, y0, x1, y1), (x0_s, y0_s, x1_s, y1_s), img_w, img_h
            )
            _append_scaled(x0, y0, x1, y1, scale_x, scale_y)
        if boxes:
            return boxes

    # 2. WeVisOne discrete coordinate tokens: <x0><y0><x1><y1> (with optional spaces)
    token_matches = re.findall(
        r"<(\d{1,4})>\s*<(\d{1,4})>\s*<(\d{1,4})>\s*<(\d{1,4})>",
        cleaned_text,
    )
    if token_matches:
        for x0_s, y0_s, x1_s, y1_s in token_matches:
            vals = (_safe_float(x0_s), _safe_float(y0_s), _safe_float(x1_s), _safe_float(y1_s))
            if any(v is None for v in vals):
                continue
            x0, y0, x1, y1 = vals  # type: ignore[misc]
            scale_x, scale_y = _infer_coord_scales(
                (x0, y0, x1, y1), (x0_s, y0_s, x1_s, y1_s), img_w, img_h
            )
            _append_scaled(x0, y0, x1, y1, scale_x, scale_y)
        if boxes:
            return boxes

    # 3. Tuple-pair syntax: (x0, y0), (x1, y1) or (x0, y0) (x1, y1)
    pair_matches = re.findall(
        r"\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)\s*,?\s*\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)",
        cleaned_text,
    )
    if pair_matches:
        for x0_s, y0_s, x1_s, y1_s in pair_matches:
            vals = (_safe_float(x0_s), _safe_float(y0_s), _safe_float(x1_s), _safe_float(y1_s))
            if any(v is None for v in vals):
                continue
            x0, y0, x1, y1 = vals  # type: ignore[misc]
            scale_x, scale_y = _infer_coord_scales(
                (x0, y0, x1, y1), (x0_s, y0_s, x1_s, y1_s), img_w, img_h
            )
            _append_scaled(x0, y0, x1, y1, scale_x, scale_y)
        if boxes:
            return boxes

    # 4. Standard bracketed sequence: [x0, y0, x1, y1] or (x0, y0, x1, y1)
    bracket_matches = re.findall(
        r"[\[\(]\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*[\]\)]",
        cleaned_text,
    )
    for a_s, b_s, c_s, d_s in bracket_matches:
        vals = (_safe_float(a_s), _safe_float(b_s), _safe_float(c_s), _safe_float(d_s))
        if any(v is None for v in vals):
            continue
        a, b, c, d = vals  # type: ignore[misc]
        scale_x, scale_y = _infer_coord_scales(
            (a, b, c, d), (a_s, b_s, c_s, d_s), img_w, img_h
        )
        _append_scaled(a, b, c, d, scale_x, scale_y)

    return boxes


def _align_window_mod8(center: float, desired_span: float, max_bound: int) -> tuple[int, int]:
    """
    Compute an integer interval `[p0, p1]` inside `[0, max_bound]` centered near `center`
    whose length `(p1 - p0)` is guaranteed to be a multiple of 8 whenever `max_bound >= 8`.
    """
    if max_bound < 8:
        return 0, max(1, max_bound)

    max_aligned_span = (max_bound // 8) * 8
    raw_span = max(8, int(round(desired_span)))
    rem = raw_span % 8
    aligned_span = raw_span + (8 - rem if rem != 0 else 0)
    span = min(max_aligned_span, aligned_span)

    p0 = int(round(center - span / 2.0))
    p0 = max(0, min(max_bound - span, p0))
    p1 = p0 + span
    return p0, p1


def crop_with_padding(
    box: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    crop_factor: float = 1.5,
) -> tuple[int, int, int, int]:
    """
    Expand a bounding box by `crop_factor` around its center,
    clamp to image boundaries, and align dimensions to multiples of 8.
    """
    x0, y0, x1, y1 = box
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0

    nw = bw * max(1.0, crop_factor)
    nh = bh * max(1.0, crop_factor)

    px0, px1 = _align_window_mod8(cx, nw, img_w)
    py0, py1 = _align_window_mod8(cy, nh, img_h)
    return px0, py0, px1, py1


def draw_boxes_on_image(
    image_tensor: torch.Tensor,
    boxes: list[tuple[int, int, int, int]],
    label: str = "detected",
) -> torch.Tensor:
    """
    Draw bounding boxes and text tags on an image tensor `[H, W, C]` or `[1, H, W, C]`.
    Returns `[1, H, W, 3]` float tensor in range `[0, 1]`.
    """
    if image_tensor.ndim == 4:
        image_tensor = image_tensor[0]

    rgb_t = ensure_rgb_tensor(image_tensor.detach().cpu().float())
    np_clean = np.nan_to_num(rgb_t.numpy(), nan=0.0, posinf=1.0, neginf=0.0)
    np_img = (np.clip(np_clean, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    pil_img = Image.fromarray(np_img)
    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.load_default()

    box_colors = [
        (0, 229, 255),   # Bright cyan
        (0, 255, 128),   # Spring green
        (255, 64, 128),  # Coral pink
        (255, 215, 0),   # Gold
        (180, 100, 255), # Neon purple
    ]

    for i, (x0, y0, x1, y1) in enumerate(boxes):
        color = box_colors[i % len(box_colors)]
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)

        tag = f"{label} #{i + 1} [{x1 - x0}x{y1 - y0}]"
        bbox = font.getbbox(tag)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        tag_y0 = max(0, y0 - th - 6)
        tag_y1 = tag_y0 + th + 6
        draw.rectangle([x0, tag_y0, x0 + tw + 8, tag_y1], fill=color)
        draw.text((x0 + 4, tag_y0 + 2), tag, fill=(0, 0, 0), font=font)

    res_np = np.array(pil_img, dtype=np.float32) / 255.0
    return torch.from_numpy(res_np).unsqueeze(0)


def _coerce_4_ints(raw: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    out: list[int] = []
    for val in raw:
        if isinstance(val, bool) or val is None:
            return None
        try:
            num = float(val)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(num):
            return None
        out.append(int(num))
    return (out[0], out[1], out[2], out[3])


def _clamp_rect(
    rect: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int] | None:
    x0 = max(0, min(img_w, rect[0]))
    y0 = max(0, min(img_h, rect[1]))
    x1 = max(0, min(img_w, rect[2]))
    y1 = max(0, min(img_h, rect[3]))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _coerce_frame_index(raw_idx: Any, batch_size: int) -> int:
    if raw_idx is None or isinstance(raw_idx, bool):
        return 0
    try:
        idx = int(raw_idx)
    except (TypeError, ValueError):
        idx = 0
    return min(max(0, idx), max(0, batch_size - 1))


def parse_bboxes_json_payload(
    bboxes_json: str,
    batch_size: int,
    img_w: int,
    img_h: int,
    crop_factor_override: float,
) -> list[dict[str, Any]]:
    """
    Normalize `bboxes_json` into a flat list of crop descriptors:
    `[{"frame_index": int, "box": (x0, y0, x1, y1), "padded_crop": (cx0, cy0, cx1, cy1)}]`
    """
    records: list[dict[str, Any]] = []
    if batch_size <= 0 or img_w <= 0 or img_h <= 0:
        return records
    raw_str = bboxes_json if isinstance(bboxes_json, str) else ""
    try:
        data = json.loads(raw_str) if raw_str.strip() else []
    except (json.JSONDecodeError, TypeError):
        boxes = parse_bounding_boxes(raw_str, img_w, img_h)
        data = [{"frame_index": 0, "detections": [{"box": list(b)} for b in boxes]}]

    if isinstance(data, dict):
        data = [data]

    eff_factor = crop_factor_override if crop_factor_override > 0.0 else 1.5
    force_recompute = crop_factor_override > 0.0

    def _build_record(det: dict[str, Any], default_f: int) -> dict[str, Any] | None:
        raw_box = _coerce_4_ints(det.get("box"))
        if raw_box is None:
            return None
        box_t = _clamp_rect(raw_box, img_w, img_h)
        if box_t is None:
            return None
        raw_pc = det.get("padded_crop")
        if force_recompute or raw_pc is None:
            pc_vals: tuple[int, int, int, int] | None = crop_with_padding(
                box_t, img_w, img_h, crop_factor=eff_factor
            )
        else:
            pc_vals = _coerce_4_ints(raw_pc)
            if pc_vals is None:
                return None
        padded = _clamp_rect(pc_vals, img_w, img_h)
        if padded is None:
            return None
        f_idx = _coerce_frame_index(det.get("frame_index", default_f), batch_size)
        return {"frame_index": f_idx, "box": box_t, "padded_crop": padded}

    if isinstance(data, list):
        for entry in data:
            try:
                if isinstance(entry, dict) and "detections" in entry:
                    f_idx = _coerce_frame_index(entry.get("frame_index", 0), batch_size)
                    detections = entry.get("detections")
                    if not isinstance(detections, list):
                        continue
                    for det in detections:
                        try:
                            if not isinstance(det, dict):
                                continue
                            rec = _build_record(det, f_idx)
                            if rec is not None:
                                records.append(rec)
                        except (TypeError, ValueError, KeyError):
                            continue
                elif isinstance(entry, dict) and "box" in entry:
                    rec = _build_record(entry, 0)
                    if rec is not None:
                        records.append(rec)
                elif isinstance(entry, (list, tuple)) and len(entry) == 4:
                    raw_box = _coerce_4_ints(entry)
                    if raw_box is None:
                        continue
                    box_t = _clamp_rect(raw_box, img_w, img_h)
                    if box_t is None:
                        continue
                    padded = _clamp_rect(
                        crop_with_padding(box_t, img_w, img_h, crop_factor=eff_factor),
                        img_w,
                        img_h,
                    )
                    if padded is None:
                        continue
                    records.append({"frame_index": 0, "box": box_t, "padded_crop": padded})
            except (TypeError, ValueError, KeyError):
                continue

    return records
