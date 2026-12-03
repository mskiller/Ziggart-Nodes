"""Shared PyTorch/NumPy imaging, masking, defringing, and bilateral depth helpers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - allows import without torch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


def ensure_rgb_tensor(tensor: Any) -> Any:
    """Ensure a `[..., C]` torch tensor or numpy array has 3 RGB channels."""
    channels = int(tensor.shape[-1])
    if channels == 3:
        return tensor
    if channels >= 4:
        return tensor[..., :3]
    if channels == 1:
        if hasattr(tensor, "repeat") and torch is not None and isinstance(tensor, torch.Tensor):
            return tensor.repeat(*([1] * (tensor.ndim - 1)), 3)
        return np.repeat(tensor, 3, axis=-1)
    if torch is not None and isinstance(tensor, torch.Tensor) and F is not None:
        return F.pad(tensor, (0, 3 - channels))
    pad_width = [(0, 0)] * (tensor.ndim - 1) + [(0, 3 - channels)]
    return np.pad(tensor, pad_width)


def safe_interpolate_nhwc(
    tensor: torch.Tensor,
    size: tuple[int, int],
    mode: str = "bicubic",
) -> torch.Tensor:
    """Safely resize `[B, H, W, C]` tensors even when CPU fp16/bf16 bicubic is unsupported."""
    orig_dtype = tensor.dtype
    nchw = tensor.permute(0, 3, 1, 2)
    if mode == "bicubic" and nchw.device.type == "cpu" and orig_dtype in (torch.float16, torch.bfloat16):
        nchw = nchw.float()
    if mode in ("bilinear", "bicubic", "linear", "trilinear"):
        out = F.interpolate(nchw, size=size, mode=mode, align_corners=False)
    else:
        out = F.interpolate(nchw, size=size, mode=mode)
    return out.permute(0, 2, 3, 1).to(dtype=orig_dtype).clamp(0.0, 1.0)


def create_feathered_mask(
    crop_w: int,
    crop_h: int,
    feather_radius: int = 16,
) -> torch.Tensor:
    """
    Create a 2D float tensor `[crop_h, crop_w]` with smooth alpha falloff near boundaries
    for seamless inpainting and detailer blends.
    """
    if feather_radius <= 0 or crop_w < 3 or crop_h < 3:
        return torch.ones((crop_h, crop_w), dtype=torch.float32)

    eff_radius = min(int(feather_radius), max(1, (min(crop_w, crop_h) - 1) // 2))
    mask_img = Image.new("L", (crop_w, crop_h), 0)
    draw = ImageDraw.Draw(mask_img)
    pad = max(1, eff_radius)
    draw.rectangle([pad, pad, crop_w - pad - 1, crop_h - pad - 1], fill=255)

    blurred = mask_img.filter(ImageFilter.GaussianBlur(radius=eff_radius))
    arr = np.array(blurred, dtype=np.float32) / 255.0
    edge_min = float(min(arr[0, :].min(), arr[-1, :].min(), arr[:, 0].min(), arr[:, -1].min()))
    if edge_min > 0.0:
        arr = np.maximum(0.0, arr - edge_min)
    max_val = float(arr.max())
    if max_val > 0.0:
        arr = arr / max_val
    return torch.from_numpy(arr)


def compute_scaled_feather(
    feather_mask: int,
    cw: int,
    ch: int,
    target_w: int,
    target_h: int,
) -> int:
    """Scale a crop feather radius proportionally to the target upscaled crop size."""
    scale = min(target_w / max(1, cw), target_h / max(1, ch))
    return max(0, int(round(int(feather_mask) * scale)))


def defringe_rgb_with_alpha(
    rgb: torch.Tensor,
    alpha: torch.Tensor,
    strength: float,
) -> torch.Tensor:
    """
    GPU-friendly RGB color-decontamination / edge-bleed defringing.
    Bleeds clean foreground colors outward across semi-transparent edges so
    cutouts and upscales do not exhibit dark or haloed borders.
    """
    strength = float(max(0.0, min(1.0, strength)))
    if strength <= 0.0:
        return rgb
    rgb_nchw = rgb.permute(0, 3, 1, 2).float()
    a_nchw = alpha.to(device=rgb_nchw.device, dtype=torch.float32).unsqueeze(1).clamp(0.0, 1.0)
    solid = (a_nchw >= 0.75).float()
    dilated_rgb = rgb_nchw * solid
    dilated_w = solid
    for _ in range(4):
        num = F.avg_pool2d(dilated_rgb, kernel_size=3, stride=1, padding=1)
        den = F.avg_pool2d(dilated_w, kernel_size=3, stride=1, padding=1)
        valid = den > 1e-5
        fill = torch.where(valid, num / den.clamp(min=1e-5), dilated_rgb)
        keep_old = dilated_w > 0.5
        dilated_rgb = torch.where(keep_old, dilated_rgb, fill)
        dilated_w = torch.where(keep_old | valid, torch.ones_like(dilated_w), dilated_w)

    edge_band = ((a_nchw > 0.01) & (a_nchw < 0.85)).float() * strength
    out_nchw = rgb_nchw * (1.0 - edge_band) + dilated_rgb * edge_band
    bg_band = (a_nchw <= 0.01).float() * strength
    out_nchw = out_nchw * (1.0 - bg_band) + dilated_rgb * bg_band
    return out_nchw.permute(0, 2, 3, 1).clamp(0.0, 1.0)


def morphological_alpha_adjust(
    alpha: torch.Tensor,
    erode_px: int,
    feather_px: float,
) -> torch.Tensor:
    """Adjust mask boundary with erosion/dilation and Gaussian-like smoothing."""
    a_nchw = alpha.unsqueeze(1).float().clamp(0.0, 1.0)
    steps = abs(int(erode_px))
    if steps > 0:
        k = steps * 2 + 1
        if erode_px > 0:
            a_nchw = -F.max_pool2d(-a_nchw, kernel_size=k, stride=1, padding=steps)
        else:
            a_nchw = F.max_pool2d(a_nchw, kernel_size=k, stride=1, padding=steps)
    rad = float(max(0.0, feather_px))
    if rad > 0.0:
        k_f = max(3, int(round(rad)) * 2 + 1)
        a_nchw = F.avg_pool2d(a_nchw, kernel_size=k_f, stride=1, padding=k_f // 2)
    return a_nchw.squeeze(1).clamp(0.0, 1.0)


def _normalize_guide_rgb(
    guide_rgb: torch.Tensor | None,
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
) -> torch.Tensor | None:
    if guide_rgb is None:
        return None
    g = guide_rgb.to(device=device, dtype=torch.float32)
    if g.ndim == 3:
        g = g.unsqueeze(0)
    g = ensure_rgb_tensor(g)
    if g.shape[0] == 1 and batch_size > 1:
        g = g.expand(batch_size, -1, -1, -1)
    if g.shape[1] != height or g.shape[2] != width:
        g = safe_interpolate_nhwc(g, size=(height, width), mode="bilinear")
    return g


def _bilateral_1d_pass(
    depth: torch.Tensor,
    guide: torch.Tensor | None,
    *,
    radius: int,
    axis: str,
    inv_2_sigma_s2: float,
    inv_2_sigma_r2: float,
    inv_2_sigma_c2: float,
) -> torch.Tensor:
    """Vectorized 1D bilateral pass along `'w'` or `'h'` without Python pixel loops."""
    b, h, w = depth.shape
    num = torch.zeros_like(depth)
    den = torch.zeros_like(depth)

    if axis == "w":
        d_pad = F.pad(depth.unsqueeze(1), (radius, radius, 0, 0), mode="replicate").squeeze(1)
        g_pad = (
            F.pad(guide.permute(0, 3, 1, 2), (radius, radius, 0, 0), mode="replicate").permute(0, 2, 3, 1)
            if guide is not None
            else None
        )
    else:
        d_pad = F.pad(depth.unsqueeze(1), (0, 0, radius, radius), mode="replicate").squeeze(1)
        g_pad = (
            F.pad(guide.permute(0, 3, 1, 2), (0, 0, radius, radius), mode="replicate").permute(0, 2, 3, 1)
            if guide is not None
            else None
        )

    for offset in range(-radius, radius + 1):
        w_spatial = math.exp(-(offset * offset) * inv_2_sigma_s2)
        if axis == "w":
            start = radius + offset
            d_nbr = d_pad[:, :, start : start + w]
        else:
            start = radius + offset
            d_nbr = d_pad[:, start : start + h, :]

        diff_r = d_nbr - depth
        exponent = -(diff_r * diff_r) * inv_2_sigma_r2
        if g_pad is not None and guide is not None:
            if axis == "w":
                g_nbr = g_pad[:, :, start : start + w, :]
            else:
                g_nbr = g_pad[:, start : start + h, :, :]
            diff_c = g_nbr - guide
            exponent = exponent - ((diff_c * diff_c).sum(dim=-1) / 3.0) * inv_2_sigma_c2

        weight = w_spatial * torch.exp(exponent.clamp(min=-60.0, max=0.0))
        num = num + weight * d_nbr
        den = den + weight

    return num / den.clamp(min=1e-6)


def bilateral_smooth_depth(
    depth_01: torch.Tensor,
    guide_rgb: torch.Tensor | None = None,
    sigma_spatial: float = 2.0,
    sigma_range: float = 0.08,
    sigma_color: float = 0.12,
) -> torch.Tensor:
    """
    Separable GPU/PyTorch bilateral (optionally RGB-guided) depth smoother.
    Smooths flat regions cleanly while preserving sharp depth and color edges.
    Accepts `[B, H, W]`, `[H, W]`, or `[B, 1, H, W]` tensors and returns the same shape/dtype.
    """
    orig_ndim = depth_01.ndim
    orig_dtype = depth_01.dtype
    if float(sigma_spatial) <= 0.0 or float(sigma_range) <= 0.0 or depth_01.numel() == 0:
        return depth_01

    if orig_ndim == 2:
        d = depth_01.unsqueeze(0)
    elif orig_ndim == 4 and depth_01.shape[1] == 1:
        d = depth_01.squeeze(1)
    else:
        d = depth_01

    b, h, w = d.shape
    if b == 0 or h < 2 or w < 2:
        return depth_01

    d_f = d.float()
    guide = _normalize_guide_rgb(guide_rgb, b, h, w, d_f.device)

    radius = max(1, min(6, int(math.ceil(2.0 * float(sigma_spatial)))))
    inv_2_sigma_s2 = 1.0 / (2.0 * max(1e-6, float(sigma_spatial)) ** 2)
    inv_2_sigma_r2 = 1.0 / (2.0 * max(1e-6, float(sigma_range)) ** 2)
    inv_2_sigma_c2 = 1.0 / (2.0 * max(1e-6, float(sigma_color)) ** 2)

    d_h = _bilateral_1d_pass(
        d_f,
        guide,
        radius=radius,
        axis="w",
        inv_2_sigma_s2=inv_2_sigma_s2,
        inv_2_sigma_r2=inv_2_sigma_r2,
        inv_2_sigma_c2=inv_2_sigma_c2,
    )
    d_out = _bilateral_1d_pass(
        d_h,
        guide,
        radius=radius,
        axis="h",
        inv_2_sigma_s2=inv_2_sigma_s2,
        inv_2_sigma_r2=inv_2_sigma_r2,
        inv_2_sigma_c2=inv_2_sigma_c2,
    ).clamp(0.0, 1.0)

    if orig_ndim == 2:
        d_out = d_out.squeeze(0)
    elif orig_ndim == 4:
        d_out = d_out.unsqueeze(1)
    return d_out.to(dtype=orig_dtype)
