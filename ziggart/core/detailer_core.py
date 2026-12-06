"""Shared detailer crop sizing, latent noise-mask creation, and NHWC blending helpers."""

from __future__ import annotations

from typing import Any

import torch

from .imaging import (
    compute_scaled_feather,
    create_feathered_mask,
    ensure_rgb_tensor,
    safe_interpolate_nhwc,
)


def resolve_vae_downscale(vae: Any, default: int = 8) -> int:
    """Resolve `vae.downscale_ratio` whether it is an int, tuple/list, or callable."""
    raw = getattr(vae, "downscale_ratio", default)
    if callable(raw):
        raw = raw()
    if isinstance(raw, (tuple, list)):
        raw = raw[0] if raw else default
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return default


def compute_target_crop_size(
    cw: int,
    ch: int,
    target_detail_resolution: int,
    *,
    skip_upscale_if_larger: bool = True,
    align: int = 8,
    min_size: int = 64,
) -> tuple[int, int]:
    """
    Compute aligned `(target_w, target_h)` for a crop of dimensions `(cw, ch)`.
    Preserves original mod-8 size when `skip_upscale_if_larger` is True and the crop
    already meets or exceeds `target_detail_resolution`.
    """
    align = max(1, int(align))
    min_size = max(align, int(min_size))
    max_side = max(1, int(ch), int(cw))
    if skip_upscale_if_larger and max_side >= int(target_detail_resolution):
        target_w = max(min_size, (int(cw) // align) * align)
        target_h = max(min_size, (int(ch) // align) * align)
    else:
        scale = float(target_detail_resolution) / float(max_side)
        target_w = max(min_size, int(round(int(cw) * scale / float(align))) * align)
        target_h = max(min_size, int(round(int(ch) * scale / float(align))) * align)
    return int(target_w), int(target_h)


def build_crop_noise_mask(
    cw: int,
    ch: int,
    target_w: int,
    target_h: int,
    feather_mask: int,
    *,
    use_latent_mask: bool = True,
) -> torch.Tensor | None:
    """Build a `[1, target_h, target_w]` feathered latent noise mask, or None when disabled."""
    if not use_latent_mask or int(feather_mask) <= 0:
        return None
    scaled_feather = max(1, compute_scaled_feather(int(feather_mask), cw, ch, target_w, target_h))
    return create_feathered_mask(target_w, target_h, feather_radius=scaled_feather).unsqueeze(0)


def blend_crop_into_frame(
    out_frame: torch.Tensor,
    full_mask: torch.Tensor,
    refined_high: torch.Tensor,
    crop_box: tuple[int, int, int, int],
    feather_mask: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Resize `refined_high` back to `crop_box` `(cx0, cy0, cx1, cy1)`, ensure RGB channels,
    and feathered-composite it onto `out_frame` while preserving any alpha channel.
    Updates and returns `(out_frame, full_mask)`.
    """
    if out_frame.ndim == 3:
        out_frame = out_frame.unsqueeze(0)
    if out_frame.shape[-1] < 3:
        out_frame = ensure_rgb_tensor(out_frame).clone()

    frame_h, frame_w = int(out_frame.shape[1]), int(out_frame.shape[2])
    raw_cx0, raw_cy0, raw_cx1, raw_cy1 = crop_box
    cx0 = max(0, min(frame_w, int(raw_cx0)))
    cy0 = max(0, min(frame_h, int(raw_cy0)))
    cx1 = max(0, min(frame_w, int(raw_cx1)))
    cy1 = max(0, min(frame_h, int(raw_cy1)))
    ch, cw = cy1 - cy0, cx1 - cx0
    if ch <= 0 or cw <= 0:
        return out_frame, full_mask

    if refined_high.ndim == 3:
        refined_high = refined_high.unsqueeze(0)

    if refined_high.shape[1] == ch and refined_high.shape[2] == cw:
        refined_orig = refined_high.clamp(0.0, 1.0)
    else:
        refined_orig = safe_interpolate_nhwc(refined_high, size=(ch, cw), mode="bicubic")

    refined_orig = refined_orig.to(device=out_frame.device, dtype=out_frame.dtype)
    feather_m = create_feathered_mask(cw, ch, feather_radius=int(feather_mask)).to(
        device=out_frame.device, dtype=out_frame.dtype
    )
    feather_4d = feather_m.unsqueeze(0).unsqueeze(-1)

    current_rgb = out_frame[:, cy0:cy1, cx0:cx1, :3]
    refined_rgb = ensure_rgb_tensor(refined_orig)
    out_frame[:, cy0:cy1, cx0:cx1, :3] = refined_rgb * feather_4d + current_rgb * (1.0 - feather_4d)

    feather_for_mask = feather_m.detach().to(device=full_mask.device, dtype=full_mask.dtype)
    full_mask[cy0:cy1, cx0:cx1] = torch.maximum(
        full_mask[cy0:cy1, cx0:cx1], feather_for_mask
    )
    return out_frame, full_mask


def standardize_and_batch_crops(crop_list: list[torch.Tensor]) -> torch.Tensor:
    """
    Safely batch a list of image tensors `[1, H, W, C]` or `[H, W, C]` along dimension 0.
    Resizes crops to matching max `(H, W)` dimensions via bicubic interpolation if needed,
    preserving channel count when consistent (e.g. RGBA 4-channel crops).
    """
    if not crop_list:
        return torch.zeros((1, 64, 64, 3), dtype=torch.float32)

    normalized = [c if c.ndim == 4 else c.unsqueeze(0) for c in crop_list]
    target_device = normalized[0].device
    target_dtype = normalized[0].dtype
    normalized = [c.to(device=target_device, dtype=target_dtype) for c in normalized]
    first_channels = normalized[0].shape[-1]
    if not all(c.shape[-1] == first_channels for c in normalized):
        normalized = [ensure_rgb_tensor(c) for c in normalized]

    first_shape = normalized[0].shape[1:3]
    if all(c.shape[1:3] == first_shape for c in normalized):
        return torch.cat(normalized, dim=0)

    max_h = max(c.shape[1] for c in normalized)
    max_w = max(c.shape[2] for c in normalized)

    standardized = [
        c if (c.shape[1] == max_h and c.shape[2] == max_w) else safe_interpolate_nhwc(c, size=(max_h, max_w), mode="bicubic")
        for c in normalized
    ]
    return torch.cat(standardized, dim=0)
