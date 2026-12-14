"""High-leverage Studio nodes for Ziggart-Nodes v1.13.0:
1. ZiggartAlphaMatteAndCutout (GPU BiRefNet / BEN + edge defringe + RGBA)
2. ZiggartDepthNormalPBRMaps (GPU Depth/Normal/Roughness/Metallic/AO + seamless tiling)
3. ZiggartSemanticFoilAndFinishPlates (Foil, Spot-UV & Emboss plates)
4. ZiggartKrea2ReferenceLock (Hybrid ReferenceLatent + VLM Visual DNA + LoRA + ColorLock)
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import folder_paths
except ImportError:
    folder_paths = None

try:
    import nodes as _comfy_nodes_mod

    comfy_nodes = (
        _comfy_nodes_mod
        if hasattr(_comfy_nodes_mod, "CLIPTextEncode")
        else None
    )
except ImportError:
    comfy_nodes = None

from .core.clip_utils import encode_clip_prompt, inject_reference_latents
from .core.imaging import (
    bilateral_smooth_depth,
    defringe_rgb_with_alpha,
    ensure_rgb_tensor,
    morphological_alpha_adjust,
)
from .core.manifests import build_ui_result
from .core.vlm_config import extract_first_json_object
from .core.vram import register_aux_vram_evictor, should_keep_aux_warm


def _import_root_module(module_name: str) -> Any:
    pkg = __package__ or ""
    if "." in pkg:
        root_pkg = pkg.split(".", 1)[0]
        return importlib.import_module(f"{root_pkg}.{module_name}")
    return importlib.import_module(module_name)


def _should_trust_remote_code() -> bool:
    val = os.environ.get("ZIGGART_TRUST_REMOTE_CODE", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


# ---------------------------------------------------------------------------
# Auxiliary Model Caches (BiRefNet, DepthAnythingV2, DepthPro) with Tiered VRAM

_AUX_LOCK = threading.Lock()
_BIREFNET_CACHE: dict[str, Any] = {"model": None, "device": None, "source": None}
_DEPTH_CACHE: dict[str, Any] = {
    "pipe": None,
    "device": None,
    "depth_pro": None,
    "depth_pro_device": None,
}
_DNA_CACHE: dict[str, dict[str, Any]] = {}


def _unload_birefnet() -> None:
    with _AUX_LOCK:
        model = _BIREFNET_CACHE.get("model")
        _BIREFNET_CACHE["model"] = None
        _BIREFNET_CACHE["device"] = None
        _BIREFNET_CACHE["source"] = None
    if model is not None:
        del model
        try:
            _import_root_module("embedded_model").empty_accelerator_cache()
        except Exception:
            pass


def _unload_depth_model() -> None:
    with _AUX_LOCK:
        pipe = _DEPTH_CACHE.get("pipe")
        depth_pro = _DEPTH_CACHE.get("depth_pro")
        _DEPTH_CACHE["pipe"] = None
        _DEPTH_CACHE["device"] = None
        _DEPTH_CACHE["depth_pro"] = None
        _DEPTH_CACHE["depth_pro_device"] = None
    had_models = (pipe is not None) or (depth_pro is not None)
    if pipe is not None:
        del pipe
    if depth_pro is not None:
        del depth_pro
    if had_models:
        try:
            _import_root_module("embedded_model").empty_accelerator_cache()
        except Exception:
            pass


register_aux_vram_evictor("aux_birefnet", _unload_birefnet)
register_aux_vram_evictor("aux_depth", _unload_depth_model)


# ---------------------------------------------------------------------------
# Node 1: ZiggartAlphaMatteAndCutout
# ---------------------------------------------------------------------------

# Compatibility aliases delegated to ziggart/core/imaging.py
_defringe_rgb_with_alpha = defringe_rgb_with_alpha
_morphological_alpha_adjust = morphological_alpha_adjust


def _safe_quantile(t: torch.Tensor, q: float, max_elems: int = 2_000_000) -> float:
    """Compute quantile safely by subsampling tensors exceeding `max_elems`."""
    flat = t.reshape(-1).float()
    n = flat.numel()
    if n == 0:
        return 0.0
    q_clamped = max(0.0, min(1.0, float(q)))
    if n > max_elems:
        step = (n + max_elems - 1) // max_elems
        flat = flat[::step]
    return float(torch.quantile(flat, q_clamped).item())


def _fallback_saliency_alpha(rgb_3d: torch.Tensor) -> torch.Tensor:
    """Fast GPU/PyTorch border-contrast + Sobel silhouette matte fallback."""
    h, w, _ = rgb_3d.shape
    img = rgb_3d.float()
    border = torch.cat(
        [
            img[0, :, :],
            img[-1, :, :],
            img[:, 0, :],
            img[:, -1, :],
        ],
        dim=0,
    )
    bg_color = border.median(dim=0).values.view(1, 1, 3)
    color_dist = torch.sqrt(((img - bg_color) ** 2).sum(dim=-1).clamp(min=0.0))

    # Edge energy to protect internal foreground details
    gray = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).unsqueeze(0).unsqueeze(0)
    gx = gray[:, :, :, 2:] - gray[:, :, :, :-2]
    gy = gray[:, :, 2:, :] - gray[:, :, :-2, :]
    gx_p = F.pad(gx, (1, 1, 0, 0))
    gy_p = F.pad(gy, (0, 0, 1, 1))
    edge = torch.sqrt((gx_p ** 2 + gy_p ** 2).clamp(min=0.0)).squeeze(0).squeeze(0)

    # Central radial prior so centered subjects stay intact even on textured backgrounds
    yy = torch.linspace(-1.0, 1.0, h, device=img.device).view(h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=img.device).view(1, w)
    center_prior = torch.exp(-(xx ** 2 + yy ** 2) * 1.4)

    q95 = _safe_quantile(color_dist, 0.95) if color_dist.numel() > 0 else 0.3
    dist_norm = color_dist / max(0.18, q95)
    raw = (dist_norm * 0.78 + edge * 0.45 + center_prior * 0.22).clamp(0.0, 1.0)
    # Soft ramp
    matte = ((raw - 0.24) / 0.34).clamp(0.0, 1.0)
    matte_4d = F.avg_pool2d(matte.unsqueeze(0).unsqueeze(0), kernel_size=5, stride=1, padding=2)
    return matte_4d.squeeze(0).squeeze(0).clamp(0.0, 1.0)


def _load_single_file_state_dict(weight_file: Path) -> dict[str, Any]:
    if weight_file.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file as load_safetensors  # type: ignore[import-not-found]

        return load_safetensors(str(weight_file), device="cpu")
    loaded = torch.load(str(weight_file), map_location="cpu", weights_only=True)
    if isinstance(loaded, dict) and isinstance(loaded.get("state_dict"), dict):
        return loaded["state_dict"]
    return loaded


def _load_birefnet_model(
    weight_path: Path | str | None,
    *,
    auto_download_weights: bool,
    hf_token: str,
) -> tuple[Any, str]:
    """
    Load BiRefNet from either an HF/local directory containing `config.json`
    or a single `.safetensors` file cached via `find_or_download_idol_weight`.
    """
    from transformers import AutoConfig, AutoModelForImageSegmentation

    hf_repo = "ZhengPeng7/BiRefNet-matting"
    base_kwargs: dict[str, Any] = {"trust_remote_code": _should_trust_remote_code()}
    if hf_token.strip():
        base_kwargs["token"] = hf_token.strip()

    wp = Path(weight_path) if weight_path is not None else None
    if wp is not None:
        if wp.is_dir() and (wp / "config.json").is_file():
            dir_kwargs = dict(base_kwargs)
            if not auto_download_weights:
                dir_kwargs["local_files_only"] = True
            return AutoModelForImageSegmentation.from_pretrained(str(wp), **dir_kwargs), str(wp)
        if wp.is_file() and (wp.parent / "config.json").is_file():
            dir_kwargs = dict(base_kwargs)
            if not auto_download_weights:
                dir_kwargs["local_files_only"] = True
            return AutoModelForImageSegmentation.from_pretrained(str(wp.parent), **dir_kwargs), str(wp.parent)
        if wp.is_file():
            repo_kwargs = dict(base_kwargs)
            if not auto_download_weights:
                repo_kwargs["local_files_only"] = True
            try:
                cfg = AutoConfig.from_pretrained(hf_repo, **repo_kwargs)
                model = AutoModelForImageSegmentation.from_config(cfg, trust_remote_code=_should_trust_remote_code())
            except Exception:
                model = AutoModelForImageSegmentation.from_pretrained(hf_repo, **repo_kwargs)
            state_dict = _load_single_file_state_dict(wp)
            model.load_state_dict(state_dict, strict=False)
            return model, str(wp)

    repo_kwargs = dict(base_kwargs)
    if not auto_download_weights:
        repo_kwargs["local_files_only"] = True
    return AutoModelForImageSegmentation.from_pretrained(hf_repo, **repo_kwargs), hf_repo


def _try_birefnet_alpha(
    rgb_batch: torch.Tensor,
    *,
    auto_download_weights: bool,
    hf_token: str,
    keep_model_warm: bool,
) -> tuple[torch.Tensor | None, str]:
    """Attempt real GPU BiRefNet inference if transformers & weights are available locally."""
    three_d_mod = None
    try:
        three_d_mod = _import_root_module("three_d_nodes")
    except Exception:
        three_d_mod = None

    weight_path = None
    if three_d_mod is not None and hasattr(three_d_mod, "find_or_download_idol_weight"):
        try:
            weight_path = three_d_mod.find_or_download_idol_weight(
                "birefnet_matting",
                auto_download=bool(auto_download_weights),
                hf_token=hf_token,
            )
        except Exception:
            weight_path = None

    if weight_path is None and not auto_download_weights:
        return None, "contour_saliency_fallback (BiRefNet weights not cached)"

    try:
        from transformers import AutoModelForImageSegmentation  # noqa: F401
    except Exception:
        return None, "contour_saliency_fallback (transformers AutoModelForImageSegmentation unavailable)"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    desired_source = str(weight_path) if weight_path is not None else "ZhengPeng7/BiRefNet-matting"
    try:
        with _AUX_LOCK:
            model = _BIREFNET_CACHE.get("model")
            cached_dev = _BIREFNET_CACHE.get("device")
            cached_src = _BIREFNET_CACHE.get("source")
            if model is None or cached_dev != device or cached_src != desired_source:
                model, _loaded_src = _load_birefnet_model(
                    weight_path,
                    auto_download_weights=bool(auto_download_weights),
                    hf_token=hf_token,
                )
                model.eval().to(device)
                _BIREFNET_CACHE["model"] = model
                _BIREFNET_CACHE["device"] = device
                _BIREFNET_CACHE["source"] = desired_source

        # Run BiRefNet at 1024x1024 and resize prediction back
        _b, orig_h, orig_w, _ = rgb_batch.shape
        x = rgb_batch.permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        x_in = (F.interpolate(x, size=(1024, 1024), mode="bilinear", align_corners=False) - mean) / std
        with torch.no_grad():
            preds = model(x_in)
            if isinstance(preds, (list, tuple)):
                logits = preds[-1]
            elif hasattr(preds, "logits"):
                logits = preds.logits
            else:
                logits = preds
            prob = torch.sigmoid(logits)
            if prob.ndim == 3:
                prob = prob.unsqueeze(1)
            prob = F.interpolate(prob.float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        alphas = prob.squeeze(1).cpu().clamp(0.0, 1.0)
        if not (keep_model_warm and should_keep_aux_warm(1200)):
            _unload_birefnet()
        return alphas, "birefnet_gpu"
    except Exception as exc:
        logging.warning(f"[Ziggart AlphaMatte] BiRefNet inference fell back to contour saliency: {exc}")
        _unload_birefnet()
        return None, f"contour_saliency_fallback ({type(exc).__name__})"


def _try_ben_alpha(
    rgb_batch: torch.Tensor,
    *,
    auto_download_weights: bool,
    hf_token: str,
    keep_model_warm: bool,
) -> tuple[torch.Tensor | None, str]:
    """Attempt real GPU/CPU BEN/BEN2/BEN3 inference if weights are cached or auto-download is enabled."""
    try:
        ben_mod = _import_root_module("ben_backend")
    except Exception as exc:
        return None, f"contour_saliency_fallback ({type(exc).__name__})"

    cached = ben_mod.find_cached_ben_checkpoint()
    if cached is not None:
        model_choice = cached[0].name
    elif auto_download_weights:
        model_choice = ben_mod.DEFAULT_BEN_MODEL_OPTION
    else:
        return None, "contour_saliency_fallback (BEN weights not cached)"

    try:
        alphas, stats = ben_mod.predict_ben_alpha_batch(
            rgb_batch,
            model_name=model_choice,
            precision="auto",
            device="auto",
            batch_size=1,
            keep_model_warm=keep_model_warm,
            auto_download=bool(auto_download_weights),
            hf_token=hf_token,
        )
        ver = str(stats.get("version") or "BEN")
        return alphas, f"ben_gpu ({ver})"
    except Exception as exc:
        logging.warning(f"[Ziggart AlphaMatte] BEN inference fell back to contour saliency: {exc}")
        try:
            ben_mod.unload_ben_model()
        except Exception:
            pass
        return None, f"contour_saliency_fallback ({type(exc).__name__})"


class ZiggartAlphaMatteAndCutout:
    """
    Foreground segmentation + GPU edge defringe + optional subject crop,
    outputting RGBA cutout, defringed RGB, alpha mask, and bounding box JSON.
    """

    DESCRIPTION = (
        "Extracts a clean foreground alpha matte (GPU BiRefNet or PramaLLC BEN/BEN2/BEN3 when "
        "selected/cached, with fast GPU/PyTorch contour-saliency fallback), defringes border color "
        "halos, and optionally crops tightly to the subject."
    )
    CATEGORY = "Ziggart/Detector"
    FUNCTION = "extract_matte"
    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("rgba_image", "rgb_defringed", "alpha_mask", "subject_bbox_json")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "backend": (
                    ["auto (BiRefNet / Fast Fallback)", "birefnet_gpu", "ben_gpu", "contour_saliency_fallback"],
                    {"default": "auto (BiRefNet / Fast Fallback)"},
                ),
                "defringe_strength": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.05}),
                "edge_erode_px": ("INT", {"default": 0, "min": -8, "max": 8, "step": 1}),
                "edge_feather_px": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 16.0, "step": 0.5}),
                "crop_to_subject": ("BOOLEAN", {"default": False}),
                "crop_padding_pct": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.5, "step": 0.01}),
                "keep_model_warm": ("BOOLEAN", {"default": True}),
                "auto_download_weights": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "hf_token": ("STRING", {"default": ""}),
            },
        }

    def extract_matte(
        self,
        image: torch.Tensor,
        backend: str = "auto (BiRefNet / Fast Fallback)",
        defringe_strength: float = 0.75,
        edge_erode_px: int = 0,
        edge_feather_px: float = 1.0,
        crop_to_subject: bool = False,
        crop_padding_pct: float = 0.08,
        keep_model_warm: bool = True,
        auto_download_weights: bool = False,
        hf_token: str = "",
    ) -> dict[str, Any]:
        rgb = ensure_rgb_tensor(image).float().clamp(0.0, 1.0)
        b, h, w, _ = rgb.shape
        if b == 0:
            empty_rgba = torch.zeros((0, h, w, 4), dtype=torch.float32)
            empty_rgb = torch.zeros((0, h, w, 3), dtype=torch.float32)
            empty_mask = torch.zeros((0, h, w), dtype=torch.float32)
            return build_ui_result(
                (empty_rgba, empty_rgb, empty_mask, "[]"),
                node_class="ZiggartAlphaMatteAndCutout",
                texts=["[]"],
                metrics={"batch_size": 0, "backend_used": backend},
            )

        alphas: torch.Tensor | None = None
        backend_used = "contour_saliency_fallback"
        if backend == "ben_gpu":
            alphas, backend_used = _try_ben_alpha(
                rgb,
                auto_download_weights=bool(auto_download_weights),
                hf_token=hf_token,
                keep_model_warm=keep_model_warm,
            )
        elif backend != "contour_saliency_fallback":
            alphas, backend_used = _try_birefnet_alpha(
                rgb,
                auto_download_weights=bool(auto_download_weights),
                hf_token=hf_token,
                keep_model_warm=keep_model_warm,
            )
            if alphas is None and backend == "auto (BiRefNet / Fast Fallback)":
                ben_alphas, ben_backend_used = _try_ben_alpha(
                    rgb,
                    auto_download_weights=False,
                    hf_token=hf_token,
                    keep_model_warm=keep_model_warm,
                )
                if ben_alphas is not None:
                    alphas, backend_used = ben_alphas, ben_backend_used

        if alphas is None:
            alphas = torch.stack([_fallback_saliency_alpha(rgb[i]) for i in range(b)], dim=0)

        alphas = alphas.to(device=rgb.device, dtype=torch.float32)
        alphas = _morphological_alpha_adjust(alphas, erode_px=edge_erode_px, feather_px=edge_feather_px)
        rgb_defringed = _defringe_rgb_with_alpha(rgb, alphas, strength=defringe_strength)
        rgba = torch.cat([rgb_defringed, alphas.unsqueeze(-1)], dim=-1)

        bboxes: list[dict[str, Any]] = []
        cropped_rgba_list: list[torch.Tensor] = []
        cropped_rgb_list: list[torch.Tensor] = []
        cropped_mask_list: list[torch.Tensor] = []

        for i in range(b):
            m = alphas[i]
            ys, xs = torch.where(m > 0.1)
            if ys.numel() > 0:
                y0 = int(ys.min().item())
                y1 = int(ys.max().item()) + 1
                x0 = int(xs.min().item())
                x1 = int(xs.max().item()) + 1
            else:
                x0, y0, x1, y1 = 0, 0, w, h

            pad_x = int(round((x1 - x0) * float(max(0.0, crop_padding_pct))))
            pad_y = int(round((y1 - y0) * float(max(0.0, crop_padding_pct))))
            cx0 = max(0, x0 - pad_x)
            cy0 = max(0, y0 - pad_y)
            cx1 = min(w, x1 + pad_x)
            cy1 = min(h, y1 + pad_y)
            bboxes.append(
                {
                    "index": i,
                    "x0": cx0,
                    "y0": cy0,
                    "x1": cx1,
                    "y1": cy1,
                    "width": cx1 - cx0,
                    "height": cy1 - cy0,
                    "coverage": round(float((m > 0.5).float().mean().item()), 4),
                }
            )
            if crop_to_subject:
                cropped_rgba_list.append(rgba[i, cy0:cy1, cx0:cx1, :])
                cropped_rgb_list.append(rgb_defringed[i, cy0:cy1, cx0:cx1, :])
                cropped_mask_list.append(alphas[i, cy0:cy1, cx0:cx1])

        if crop_to_subject and cropped_rgba_list:
            # Standardize batch crop resolution to max crop dimensions if b > 1
            max_ch = max(t.shape[0] for t in cropped_rgba_list)
            max_cw = max(t.shape[1] for t in cropped_rgba_list)
            if b > 1:
                rgba = torch.stack(
                    [
                        F.interpolate(t.permute(2, 0, 1).unsqueeze(0), size=(max_ch, max_cw), mode="bilinear", align_corners=False)
                        .squeeze(0)
                        .permute(1, 2, 0)
                        for t in cropped_rgba_list
                    ],
                    dim=0,
                )
                rgb_defringed = rgba[..., :3]
                alphas = rgba[..., 3]
            else:
                rgba = cropped_rgba_list[0].unsqueeze(0)
                rgb_defringed = cropped_rgb_list[0].unsqueeze(0)
                alphas = cropped_mask_list[0].unsqueeze(0)

        bbox_json = json.dumps(bboxes, indent=2)
        return build_ui_result(
            (rgba, rgb_defringed, alphas, bbox_json),
            node_class="ZiggartAlphaMatteAndCutout",
            texts=[bbox_json],
            metrics={"batch_size": b, "backend_used": backend_used},
        )


# ---------------------------------------------------------------------------
# Node 2: ZiggartDepthNormalPBRMaps
# ---------------------------------------------------------------------------

def _has_nonzero_padding(padding: Any) -> bool:
    """Return True if a Conv2d padding specification (`str`, `int`, or `tuple`) adds padding."""
    if isinstance(padding, str):
        return padding.strip().lower() == "same"
    if isinstance(padding, (int, float)):
        return padding > 0
    if isinstance(padding, (tuple, list)):
        return any(isinstance(p, (int, float)) and p > 0 for p in padding)
    return False


def _clone_module_with_circular_conv(
    module: nn.Module,
    memo: dict[int, nn.Module] | None = None,
) -> nn.Module:
    """Shallow-clone an `nn.Module` tree (sharing tensors) with circular Conv2d padding."""
    if memo is None:
        memo = {}
    mod_id = id(module)
    if mod_id in memo:
        return memo[mod_id]
    has_padded_conv = any(
        isinstance(m, nn.Conv2d) and _has_nonzero_padding(m.padding)
        for m in module.modules()
    )
    if not has_padded_conv:
        return module
    cloned = copy.copy(module)
    memo[mod_id] = cloned
    cloned._parameters = dict(module._parameters)
    cloned._buffers = dict(module._buffers)
    cloned._modules = {
        k: (_clone_module_with_circular_conv(v, memo) if v is not None else None)
        for k, v in module._modules.items()
    }
    if isinstance(cloned, nn.Conv2d) and _has_nonzero_padding(cloned.padding):
        cloned.padding_mode = "circular"
    return cloned


def _apply_circular_conv_padding(model: Any) -> Any:
    """Clone `model` (if supported) and set circular Conv2d padding without mutating `model`."""
    if isinstance(model, nn.Module):
        return _clone_module_with_circular_conv(model)
    cloned = model.clone() if hasattr(model, "clone") else copy.copy(model)
    diff_model = getattr(cloned, "model", None)
    if isinstance(diff_model, nn.Module):
        cloned_diff = _clone_module_with_circular_conv(diff_model)
        try:
            cloned.model = cloned_diff
        except Exception:
            pass
        return cloned
    target_mod = getattr(diff_model, "diffusion_model", None) if diff_model is not None else None
    if isinstance(target_mod, nn.Module):
        cloned_target = _clone_module_with_circular_conv(target_mod)
        if diff_model is getattr(model, "model", None):
            diff_model = copy.copy(diff_model)
            try:
                cloned.model = diff_model
            except Exception:
                pass
        try:
            diff_model.diffusion_model = cloned_target
        except Exception:
            pass
    return cloned


def _try_depth_anything_v2(
    rgb_batch: torch.Tensor,
    *,
    keep_model_warm: bool,
) -> tuple[torch.Tensor | None, str]:
    """Run DepthAnythingV2 via transformers when locally cached, else return None."""
    try:
        from transformers import pipeline as hf_pipeline
    except Exception:
        return None, "gpu_structure_fast"

    device = 0 if torch.cuda.is_available() else -1
    try:
        with _AUX_LOCK:
            pipe = _DEPTH_CACHE.get("pipe")
            if pipe is None or _DEPTH_CACHE.get("device") != device:
                pipe = hf_pipeline(
                    "depth-estimation",
                    model="depth-anything/Depth-Anything-V2-Small-hf",
                    device=device,
                    local_files_only=True,
                )
                _DEPTH_CACHE["pipe"] = pipe
                _DEPTH_CACHE["device"] = device

        b, h, w, _ = rgb_batch.shape
        depths: list[torch.Tensor] = []
        for i in range(b):
            arr = (rgb_batch[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            pil_img = Image.fromarray(arr)
            out = pipe(pil_img)
            d_pil = out["depth"].resize((w, h), Image.Resampling.BILINEAR)
            d_np = np.asarray(d_pil, dtype=np.float32)
            d_min, d_max = float(d_np.min()), float(d_np.max())
            if d_max > d_min + 1e-6:
                d_np = (d_np - d_min) / (d_max - d_min)
            else:
                d_np = np.zeros_like(d_np)
            depths.append(torch.from_numpy(d_np))
        if not (keep_model_warm and should_keep_aux_warm(600)):
            _unload_depth_model()
        return torch.stack(depths, dim=0), "depth_anything_v2"
    except Exception:
        _unload_depth_model()
        return None, "gpu_structure_fast"


def _normalize_depth_2d(depth: torch.Tensor) -> torch.Tensor:
    d = depth.float()
    d_min, d_max = d.min(), d.max()
    if (d_max - d_min) > 1e-6:
        return ((d - d_min) / (d_max - d_min)).clamp(0.0, 1.0)
    return torch.zeros_like(d)


def _try_depth_pro(
    rgb_batch: torch.Tensor,
    *,
    keep_model_warm: bool,
) -> tuple[torch.Tensor | None, str]:
    """Run Apple DepthPro (`apple/DepthPro-hf`) via transformers when locally cached, else return None."""
    try:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except Exception:
        return None, "gpu_structure_fast"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    repo_id = "apple/DepthPro-hf"
    try:
        with _AUX_LOCK:
            entry = _DEPTH_CACHE.get("depth_pro")
            if entry is None or _DEPTH_CACHE.get("depth_pro_device") != device:
                processor = AutoImageProcessor.from_pretrained(repo_id, local_files_only=True)
                model = AutoModelForDepthEstimation.from_pretrained(repo_id, local_files_only=True)
                model.eval().to(device)
                entry = {"processor": processor, "model": model}
                _DEPTH_CACHE["depth_pro"] = entry
                _DEPTH_CACHE["depth_pro_device"] = device

        processor = entry["processor"]
        model = entry["model"]
        b, h, w, _ = rgb_batch.shape
        depths: list[torch.Tensor] = []
        for i in range(b):
            arr = (rgb_batch[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            pil_img = Image.fromarray(arr)
            inputs = processor(images=pil_img, return_tensors="pt")
            inputs = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in inputs.items()
            }
            with torch.no_grad():
                outputs = model(**inputs)
            if hasattr(processor, "post_process_depth_estimation"):
                post = processor.post_process_depth_estimation(outputs, target_sizes=[(h, w)])
                pred = post[0]["predicted_depth"] if isinstance(post, list) else post["predicted_depth"]
                d_2d = pred.reshape(h, w)
            else:
                pred = outputs.predicted_depth if hasattr(outputs, "predicted_depth") else outputs[0]
                if pred.ndim == 2:
                    pred = pred.unsqueeze(0).unsqueeze(0)
                elif pred.ndim == 3:
                    pred = pred.unsqueeze(1)
                d_2d = F.interpolate(pred.float(), size=(h, w), mode="bilinear", align_corners=False).reshape(h, w)
            depths.append(_normalize_depth_2d(d_2d.cpu()))
        if not (keep_model_warm and should_keep_aux_warm(1800)):
            _unload_depth_model()
        return torch.stack(depths, dim=0), "depth_pro"
    except Exception:
        _unload_depth_model()
        return None, "gpu_structure_fast"


def _compute_gpu_structure_depth(rgb_batch: torch.Tensor) -> torch.Tensor:
    """Fast GPU/PyTorch multi-scale luminance + edge-aware relative depth estimator."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = rgb_batch.to(device=device, dtype=torch.float32)
    lum = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    sat = x.max(dim=-1).values - x.min(dim=-1).values
    b, h, w = lum.shape
    l4 = lum.unsqueeze(1)
    coarse = F.avg_pool2d(l4, kernel_size=15, stride=1, padding=7)
    mid = F.avg_pool2d(l4, kernel_size=5, stride=1, padding=2)
    detail = (l4 - mid).abs()
    yy = torch.linspace(0.0, 1.0, h, device=device).view(1, 1, h, 1)
    # Mild perspective ground-plane bias + local luminance/saturation relief
    raw = (0.48 * coarse + 0.27 * mid + 0.15 * sat.unsqueeze(1) + 0.10 * yy - 0.08 * detail).squeeze(1)
    out: list[torch.Tensor] = []
    for i in range(b):
        d = raw[i]
        d_min, d_max = d.min(), d.max()
        if (d_max - d_min) > 1e-6:
            d = (d - d_min) / (d_max - d_min)
        else:
            d = torch.zeros_like(d)
        out.append(d)
    return torch.stack(out, dim=0).cpu().clamp(0.0, 1.0)


def _normalize_mask_batch(
    mask: torch.Tensor | None,
    batch_size: int,
    height: int,
    width: int,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor | None:
    """Normalize `[H,W]`, `[B,H,W]`, `[B,1,H,W]`, or `[B,H,W,1]` masks to `[B,H,W]`."""
    if mask is None:
        return None
    m = mask.float()
    if device is not None:
        m = m.to(device=device)
    if m.numel() == 0 or (m.ndim >= 3 and m.shape[0] == 0):
        return None
    if m.ndim == 2:
        m = m.unsqueeze(0)
    elif m.ndim == 4:
        if m.shape[1] == 1:
            m = m.squeeze(1)
        elif m.shape[-1] == 1:
            m = m.squeeze(-1)
        else:
            m = m[:, 0, :, :]
    elif m.ndim != 3:
        raise ValueError(f"Expected 2D, 3D, or 4D mask tensor; got shape {tuple(mask.shape)}")

    m = m.clamp(0.0, 1.0)
    if m.shape[0] == 1 and batch_size > 1:
        m = m.expand(batch_size, -1, -1)
    elif m.shape[0] < batch_size:
        pad_n = batch_size - m.shape[0]
        m = torch.cat([m, m[-1:].expand(pad_n, -1, -1)], dim=0)
    elif m.shape[0] > batch_size:
        m = m[:batch_size]

    if m.shape[1] != height or m.shape[2] != width:
        m = F.interpolate(m.unsqueeze(1), size=(height, width), mode="bilinear", align_corners=False).squeeze(1)
    return m.clamp(0.0, 1.0)


def _bake_normal_and_pbr_from_depth(
    rgb_batch: torch.Tensor,
    depth_01: torch.Tensor,
    *,
    normal_strength: float,
    roughness_bias: float,
    metallic_threshold: float,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute aligned depth RGB, OpenGL tangent normal, roughness, metallic, and AO."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rgb = rgb_batch.to(device=device, dtype=torch.float32)
    d = bilateral_smooth_depth(depth_01.to(device=device, dtype=torch.float32), guide_rgb=rgb)
    norm_mask = _normalize_mask_batch(mask, d.shape[0], d.shape[1], d.shape[2], device=device)
    if norm_mask is not None:
        d = d * norm_mask

    d4 = d.unsqueeze(1)
    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device).view(1, 1, 3, 3) / 8.0
    sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=device).view(1, 1, 3, 3) / 8.0
    dx = F.conv2d(F.pad(d4, (1, 1, 1, 1), mode="replicate"), sobel_x) * float(normal_strength) * 6.0
    dy = F.conv2d(F.pad(d4, (1, 1, 1, 1), mode="replicate"), sobel_y) * float(normal_strength) * 6.0
    ones = torch.ones_like(dx)
    n_vec = torch.cat([-dx, dy, ones], dim=1)
    n_vec = n_vec / torch.linalg.norm(n_vec, dim=1, keepdim=True).clamp(min=1e-6)
    normal_rgb = (n_vec * 0.5 + 0.5).permute(0, 2, 3, 1).clamp(0.0, 1.0)

    # PBR Roughness: local detail variance + roughness bias
    lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).unsqueeze(1)
    local_mean = F.avg_pool2d(lum, kernel_size=7, stride=1, padding=3)
    local_var = F.avg_pool2d((lum - local_mean) ** 2, kernel_size=7, stride=1, padding=3).sqrt()
    rough_s = (float(roughness_bias) * 0.65 + (local_var * 4.5) * 0.55 - (lum - 0.5) * 0.25).clamp(0.05, 1.0)
    rough_rgb = rough_s.permute(0, 2, 3, 1).repeat(1, 1, 1, 3)

    # PBR Metallic: bright/specular or warm-metallic chromaticity cues
    sat = (rgb.max(dim=-1).values - rgb.min(dim=-1).values).unsqueeze(1)
    spec_score = (lum * 0.68 + sat * 0.22 + (1.0 - rough_s) * 0.20).clamp(0.0, 1.0)
    metal_s = ((spec_score - float(metallic_threshold)) / 0.25).clamp(0.0, 1.0)
    metal_rgb = metal_s.permute(0, 2, 3, 1).repeat(1, 1, 1, 3)

    # Multi-scale horizon Ambient Occlusion
    d_blur_sm = F.avg_pool2d(d4, kernel_size=9, stride=1, padding=4)
    d_blur_lg = F.avg_pool2d(d4, kernel_size=25, stride=1, padding=12)
    cavity = ((d_blur_sm - d4).clamp(min=0.0) * 3.5 + (d_blur_lg - d4).clamp(min=0.0) * 2.5).clamp(0.0, 0.85)
    ao_s = (1.0 - cavity).clamp(0.15, 1.0)
    ao_rgb = ao_s.permute(0, 2, 3, 1).repeat(1, 1, 1, 3)

    depth_rgb = d.unsqueeze(-1).repeat(1, 1, 1, 3).clamp(0.0, 1.0)
    return depth_rgb.cpu(), normal_rgb.cpu(), rough_rgb.cpu(), metal_rgb.cpu(), ao_rgb.cpu()


class ZiggartDepthNormalPBRMaps:
    """
    Unified GPU baker for Depth, Tangent Normal, Roughness, Metallic & AO maps,
    plus optional seamless circular-padding UNET patching for tileable textures.
    """

    DESCRIPTION = (
        "Generates aligned Depth, Tangent Normal, Roughness, Metallic, and AO maps on GPU "
        "for 2.5D parallax/relief cards, 3D tabletop pawns, and PBR textures, with optional "
        "circular-padding model patching for seamless Krea2 texture generation."
    )
    CATEGORY = "Ziggart/3D"
    FUNCTION = "bake_maps"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "MODEL")
    RETURN_NAMES = ("depth_map", "normal_map", "roughness_map", "metallic_map", "ao_map", "seamless_model")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "depth_backend": (
                    ["auto (DepthAnythingV2 / GPU Structure)", "depth_anything_v2", "depth_pro", "gpu_structure_fast"],
                    {"default": "auto (DepthAnythingV2 / GPU Structure)"},
                ),
                "normal_strength": ("FLOAT", {"default": 2.5, "min": 0.1, "max": 10.0, "step": 0.1}),
                "depth_contrast": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 3.0, "step": 0.05}),
                "invert_depth": ("BOOLEAN", {"default": False}),
                "pbr_roughness_bias": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                "pbr_metallic_threshold": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05}),
                "keep_model_warm": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "mask": ("MASK",),
                "model": ("MODEL",),
                "enable_seamless_tiling": ("BOOLEAN", {"default": False}),
            },
        }

    def bake_maps(
        self,
        image: torch.Tensor,
        depth_backend: str = "auto (DepthAnythingV2 / GPU Structure)",
        normal_strength: float = 2.5,
        depth_contrast: float = 1.0,
        invert_depth: bool = False,
        pbr_roughness_bias: float = 0.5,
        pbr_metallic_threshold: float = 0.65,
        keep_model_warm: bool = True,
        mask: torch.Tensor | None = None,
        model: Any = None,
        enable_seamless_tiling: bool = False,
    ) -> dict[str, Any]:
        rgb = ensure_rgb_tensor(image).float().clamp(0.0, 1.0)
        b, h, w, _ = rgb.shape
        out_model = _apply_circular_conv_padding(model) if (model is not None and enable_seamless_tiling) else model

        if b == 0:
            z = torch.zeros((0, h, w, 3), dtype=torch.float32)
            return build_ui_result(
                (z, z, z, z, z, out_model),
                node_class="ZiggartDepthNormalPBRMaps",
                metrics={"batch_size": 0, "backend_used": depth_backend},
            )

        depth_01: torch.Tensor | None = None
        backend_used = "gpu_structure_fast"
        if depth_backend == "depth_pro":
            depth_01, backend_used = _try_depth_pro(rgb, keep_model_warm=keep_model_warm)
        elif depth_backend != "gpu_structure_fast":
            depth_01, backend_used = _try_depth_anything_v2(rgb, keep_model_warm=keep_model_warm)
        if depth_01 is None:
            depth_01 = _compute_gpu_structure_depth(rgb)
            backend_used = "gpu_structure_fast"

        if float(depth_contrast) != 1.0:
            depth_01 = (((depth_01 - 0.5) * float(depth_contrast)) + 0.5).clamp(0.0, 1.0)
        if invert_depth:
            depth_01 = (1.0 - depth_01).clamp(0.0, 1.0)

        depth_rgb, normal_rgb, rough_rgb, metal_rgb, ao_rgb = _bake_normal_and_pbr_from_depth(
            rgb,
            depth_01,
            normal_strength=normal_strength,
            roughness_bias=pbr_roughness_bias,
            metallic_threshold=pbr_metallic_threshold,
            mask=mask,
        )

        return build_ui_result(
            (depth_rgb, normal_rgb, rough_rgb, metal_rgb, ao_rgb, out_model),
            node_class="ZiggartDepthNormalPBRMaps",
            metrics={
                "batch_size": b,
                "backend_used": backend_used,
                "seamless_tiling": bool(enable_seamless_tiling and model is not None),
            },
        )


# ---------------------------------------------------------------------------
# Node 3: ZiggartSemanticFoilAndFinishPlates
# ---------------------------------------------------------------------------

def _calibrate_plate_mask(
    score_map: torch.Tensor,
    base_threshold: float,
    min_cov_pct: float,
    max_cov_pct: float,
    feather_px: float,
) -> torch.Tensor:
    """Threshold a `[H, W]` signal map while respecting `[min_cov_pct, max_cov_pct]`."""
    s = score_map.float().clamp(0.0, 1.0)
    flat = s.reshape(-1)
    n = flat.numel()
    if n == 0:
        return s

    min_frac = max(0.0, min(1.0, float(min_cov_pct) / 100.0))
    max_frac = max(min_frac, min(1.0, float(max_cov_pct) / 100.0))

    thresh = float(base_threshold)
    cov = float((s >= thresh).float().mean().item())
    if cov < min_frac and min_frac > 0.0:
        thresh = _safe_quantile(flat, max(0.0, 1.0 - min_frac))
    elif cov > max_frac and max_frac < 1.0:
        thresh = _safe_quantile(flat, min(1.0, 1.0 - max_frac))

    mask = ((s - (thresh - 0.08)) / 0.16).clamp(0.0, 1.0)
    rad = float(max(0.0, feather_px))
    if rad > 0.0:
        k = max(3, int(round(rad)) * 2 + 1)
        mask = F.avg_pool2d(mask.unsqueeze(0).unsqueeze(0), kernel_size=k, stride=1, padding=k // 2).squeeze(0).squeeze(0)
    return mask.clamp(0.0, 1.0)


def _vlm_boxes_to_soft_mask(
    frame_3d: torch.Tensor,
    targets_prompt: str,
    vlm_config: Any,
) -> tuple[torch.Tensor | None, int]:
    """Use WeVisOne-VL + contour matting to build a soft semantic region mask."""
    if vlm_config is None or not targets_prompt.strip():
        return None, 0
    try:
        detailer_mod = _import_root_module("detailer_nodes")
        addon_mod = _import_root_module("addon_nodes")
        h, w = int(frame_3d.shape[0]), int(frame_3d.shape[1])
        detect_fn = detailer_mod.detect_objects_with_vlm
        detect_kwargs: dict[str, Any] = {
            "model_path": getattr(vlm_config, "model_path", ""),
            "mmproj_path": getattr(vlm_config, "mmproj_path", ""),
            "detection_prompt": targets_prompt.strip(),
            "max_detections": 8,
            "gpu_layers": getattr(vlm_config, "gpu_layers", -1),
            "context_size": getattr(vlm_config, "context_size", 4096),
            "unload_detector_before_sampling": False,
            "vlm_config": vlm_config,
        }
        try:
            if "skip_load_if_loaded" in inspect.signature(detect_fn).parameters:
                detect_kwargs["skip_load_if_loaded"] = True
        except Exception:
            pass
        boxes, _raw = detect_fn(frame_3d, **detect_kwargs)
        if not boxes:
            return None, 0
        union = torch.zeros((h, w), dtype=torch.float32, device=frame_3d.device)
        for bx in boxes:
            x0, y0, x1, y1 = bx
            if x1 <= x0 or y1 <= y0:
                continue
            crop_4d = frame_3d[y0:y1, x0:x1, :].unsqueeze(0)
            contour = addon_mod._extract_subject_contour_mask(crop_4d, feather_px=6)
            union[y0:y1, x0:x1] = torch.maximum(
                union[y0:y1, x0:x1], contour.to(device=frame_3d.device, dtype=torch.float32)
            )
        return union.clamp(0.0, 1.0), len(boxes)
    except Exception as exc:
        logging.warning(f"[Ziggart SemanticPlates] VLM grounding skipped: {exc}")
        return None, 0


class ZiggartSemanticFoilAndFinishPlates:
    """
    Generates registration-aligned Foil, Spot-UV, and Emboss finish plates
    using hybrid WeVisOne-VL semantic grounding + GPU specular/relief signals.
    """

    DESCRIPTION = (
        "Produces registration-aligned Foil, Spot-UV, and Emboss grayscale finish masks for "
        "Trading Card WebGL shaders and CMYK print plates, combining optional VLM grounding "
        "with specular/chromaticity/edge-relief cues and coverage calibration."
    )
    CATEGORY = "Ziggart/Detailer"
    FUNCTION = "generate_plates"
    RETURN_TYPES = ("MASK", "MASK", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("foil_mask", "spot_uv_mask", "emboss_mask", "preview_overlay", "plates_report_json")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "foil_targets": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "metallic armor, gold trim, glowing magic, weapon blade, eyes, crown, frame border",
                    },
                ),
                "spot_uv_targets": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "character silhouette, title emblem, focal gems, glowing effects",
                    },
                ),
                "emboss_targets": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "raised metal border, crest, armor plates, sculpted relief",
                    },
                ),
                "detection_mode": (
                    ["hybrid_vlm_and_signal", "vlm_grounding_only", "signal_specular_only"],
                    {"default": "hybrid_vlm_and_signal"},
                ),
                "foil_threshold": ("FLOAT", {"default": 0.45, "min": 0.05, "max": 0.95, "step": 0.05}),
                "edge_feather_px": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 12.0, "step": 0.5}),
                "min_coverage_pct": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 50.0, "step": 0.5}),
                "max_coverage_pct": ("FLOAT", {"default": 45.0, "min": 5.0, "max": 95.0, "step": 1.0}),
            },
            "optional": {
                "vlm_config": ("GGUF_VL_MODEL",),
                "subject_mask": ("MASK",),
            },
        }

    def generate_plates(
        self,
        image: torch.Tensor,
        foil_targets: str = "metallic armor, gold trim, glowing magic, weapon blade, eyes, crown, frame border",
        spot_uv_targets: str = "character silhouette, title emblem, focal gems, glowing effects",
        emboss_targets: str = "raised metal border, crest, armor plates, sculpted relief",
        detection_mode: str = "hybrid_vlm_and_signal",
        foil_threshold: float = 0.45,
        edge_feather_px: float = 2.0,
        min_coverage_pct: float = 3.0,
        max_coverage_pct: float = 45.0,
        vlm_config: Any = None,
        subject_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        rgb = ensure_rgb_tensor(image).float().clamp(0.0, 1.0)
        b, h, w, _ = rgb.shape
        if b == 0:
            em = torch.zeros((0, h, w), dtype=torch.float32)
            ei = torch.zeros((0, h, w, 3), dtype=torch.float32)
            return build_ui_result(
                (em, em, em, ei, "{}"),
                node_class="ZiggartSemanticFoilAndFinishPlates",
                texts=["{}"],
                metrics={"batch_size": 0},
            )

        foil_list: list[torch.Tensor] = []
        uv_list: list[torch.Tensor] = []
        emboss_list: list[torch.Tensor] = []
        preview_list: list[torch.Tensor] = []
        frame_reports: list[dict[str, Any]] = []

        use_vlm = detection_mode != "signal_specular_only" and vlm_config is not None
        norm_subject_mask = _normalize_mask_batch(subject_mask, b, h, w, device=rgb.device)
        manager = None
        try:
            if use_vlm:
                manager = _import_root_module("embedded_model").MODEL_MANAGER
                manager.load(
                    vlm_config,
                    unload_comfy_models=bool(getattr(vlm_config, "uses_local_vram", True)),
                )
            for i in range(b):
                fr = rgb[i]
                lum = 0.299 * fr[..., 0] + 0.587 * fr[..., 1] + 0.114 * fr[..., 2]
                sat = fr.max(dim=-1).values - fr.min(dim=-1).values
                l4 = lum.unsqueeze(0).unsqueeze(0)
                gx = F.pad(l4[:, :, :, 2:] - l4[:, :, :, :-2], (1, 1, 0, 0))
                gy = F.pad(l4[:, :, 2:, :] - l4[:, :, :-2, :], (0, 0, 1, 1))
                edge = torch.sqrt((gx ** 2 + gy ** 2).clamp(min=0.0)).squeeze(0).squeeze(0).clamp(0.0, 1.0)
                local_peak = (l4 - F.avg_pool2d(l4, kernel_size=9, stride=1, padding=4)).clamp(min=0.0).squeeze(0).squeeze(0)

                sig_foil = (0.48 * lum + 0.30 * sat + 0.22 * (local_peak * 4.0).clamp(0.0, 1.0)).clamp(0.0, 1.0)
                sig_uv = (0.45 * sat + 0.35 * lum + 0.20 * edge).clamp(0.0, 1.0)
                sig_emboss = (0.60 * edge + 0.40 * (local_peak * 5.0).clamp(0.0, 1.0)).clamp(0.0, 1.0)

                if norm_subject_mask is not None:
                    sig_uv = (0.55 * sig_uv + 0.45 * norm_subject_mask[i]).clamp(0.0, 1.0)

                vlm_counts = {"foil": 0, "spot_uv": 0, "emboss": 0}
                if use_vlm:
                    f_vlm, f_cnt = _vlm_boxes_to_soft_mask(fr, foil_targets, vlm_config)
                    u_vlm, u_cnt = _vlm_boxes_to_soft_mask(fr, spot_uv_targets, vlm_config)
                    e_vlm, e_cnt = _vlm_boxes_to_soft_mask(fr, emboss_targets, vlm_config)
                    vlm_counts = {"foil": f_cnt, "spot_uv": u_cnt, "emboss": e_cnt}
                    if f_vlm is not None and f_cnt > 0:
                        f_vlm = f_vlm.to(device=fr.device, dtype=torch.float32)
                        sig_foil = f_vlm if detection_mode == "vlm_grounding_only" else (0.55 * f_vlm + 0.45 * sig_foil)
                    elif detection_mode == "vlm_grounding_only":
                        sig_foil = torch.zeros_like(sig_foil)
                    if u_vlm is not None and u_cnt > 0:
                        u_vlm = u_vlm.to(device=fr.device, dtype=torch.float32)
                        sig_uv = u_vlm if detection_mode == "vlm_grounding_only" else (0.55 * u_vlm + 0.45 * sig_uv)
                    elif detection_mode == "vlm_grounding_only":
                        sig_uv = torch.zeros_like(sig_uv)
                    if e_vlm is not None and e_cnt > 0:
                        e_vlm = e_vlm.to(device=fr.device, dtype=torch.float32)
                        sig_emboss = e_vlm if detection_mode == "vlm_grounding_only" else (0.55 * e_vlm + 0.45 * sig_emboss)
                    elif detection_mode == "vlm_grounding_only":
                        sig_emboss = torch.zeros_like(sig_emboss)

                foil_m = _calibrate_plate_mask(sig_foil, foil_threshold, min_coverage_pct, max_coverage_pct, edge_feather_px)
                uv_m = _calibrate_plate_mask(sig_uv, foil_threshold * 0.95, min_coverage_pct, max_coverage_pct, edge_feather_px)
                emb_m = _calibrate_plate_mask(sig_emboss, foil_threshold * 0.85, min_coverage_pct, max_coverage_pct, edge_feather_px)

                # Color-coded overlay: Gold = Foil, Cyan = Spot-UV, Magenta = Emboss
                overlay = fr * 0.45
                overlay = overlay + foil_m.unsqueeze(-1) * torch.tensor([0.55, 0.45, 0.05], device=fr.device, dtype=fr.dtype)
                overlay = overlay + uv_m.unsqueeze(-1) * torch.tensor([0.05, 0.45, 0.55], device=fr.device, dtype=fr.dtype)
                overlay = overlay + emb_m.unsqueeze(-1) * torch.tensor([0.50, 0.08, 0.48], device=fr.device, dtype=fr.dtype)
                overlay = overlay.clamp(0.0, 1.0)

                foil_list.append(foil_m)
                uv_list.append(uv_m)
                emboss_list.append(emb_m)
                preview_list.append(overlay)
                frame_reports.append(
                    {
                        "index": i,
                        "mode_used": detection_mode if use_vlm else "signal_specular_only",
                        "vlm_detections": vlm_counts,
                        "foil_coverage_pct": round(float((foil_m > 0.5).float().mean().item() * 100.0), 2),
                        "spot_uv_coverage_pct": round(float((uv_m > 0.5).float().mean().item() * 100.0), 2),
                        "emboss_coverage_pct": round(float((emb_m > 0.5).float().mean().item() * 100.0), 2),
                    }
                )
        finally:
            if use_vlm and manager is not None and bool(getattr(vlm_config, "uses_local_vram", True)):
                try:
                    manager.unload()
                except Exception:
                    pass

        report_json = json.dumps({"frames": frame_reports}, indent=2)
        return build_ui_result(
            (
                torch.stack(foil_list, dim=0),
                torch.stack(uv_list, dim=0),
                torch.stack(emboss_list, dim=0),
                torch.stack(preview_list, dim=0),
                report_json,
            ),
            node_class="ZiggartSemanticFoilAndFinishPlates",
            texts=[report_json],
            metrics={"batch_size": b, "used_vlm": use_vlm},
        )


# ---------------------------------------------------------------------------
# Node 4: ZiggartKrea2ReferenceLock
# ---------------------------------------------------------------------------

def _lora_list() -> list[str]:
    if folder_paths is None:
        return ["[None]"]
    try:
        return ["[None]"] + list(folder_paths.get_filename_list("loras"))
    except Exception:
        return ["[None]"]


def _first_frame_4d(ref: torch.Tensor | None) -> torch.Tensor | None:
    """Normalize a 3D `[H,W,C]` or 4D `[B,H,W,C]` reference tensor to `[1,H,W,C]`, or None if empty."""
    if ref is None or ref.ndim not in (3, 4):
        return None
    if ref.ndim == 4 and ref.shape[0] == 0:
        return None
    return ref.unsqueeze(0) if ref.ndim == 3 else ref[:1]


def _extract_palette_dna(refs: list[torch.Tensor]) -> dict[str, Any]:
    """Deterministic image-statistics DNA (palette, brightness, contrast) without VLM."""
    first_4d = next((f for r in refs if (f := _first_frame_4d(r)) is not None), None)
    if first_4d is None:
        return {
            "source": "deterministic_palette_stats",
            "mean_rgb": [0.0, 0.0, 0.0],
            "std_rgb": [0.0, 0.0, 0.0],
            "lighting_tone": "balanced mid-tone",
            "dna_clause": "balanced mid-tone lighting, cohesive reference color palette and character fidelity",
        }
    img = first_4d[0]
    rgb = ensure_rgb_tensor(img).float().clamp(0.0, 1.0)
    mean_rgb = [round(float(rgb[..., c].mean().item()), 3) for c in range(3)]
    std_rgb = [round(float(rgb[..., c].std().item()), 3) for c in range(3)]
    lum = float((0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).mean().item())
    tone = "high-key bright" if lum > 0.62 else ("low-key moody" if lum < 0.35 else "balanced mid-tone")
    return {
        "source": "deterministic_palette_stats",
        "mean_rgb": mean_rgb,
        "std_rgb": std_rgb,
        "lighting_tone": tone,
        "dna_clause": f"{tone} lighting, cohesive reference color palette and character fidelity",
    }


def _extract_vlm_visual_dna(
    refs: list[torch.Tensor],
    vlm_config: Any,
    dna_focus: str,
) -> dict[str, Any]:
    """Extract and SHA-256 cache structured Visual DNA via local/API VLM."""
    nodes_mod = _import_root_module("nodes")
    embedded_mod = _import_root_module("embedded_model")

    h_hash = hashlib.sha256()
    uris: list[str] = []
    for ref in refs:
        ref_4d = _first_frame_4d(ref)
        if ref_4d is None:
            continue
        frame = ref_4d[0]
        arr = (ensure_rgb_tensor(frame).float().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        h_hash.update(repr(arr.shape).encode("utf-8"))
        h_hash.update(arr.tobytes())
        uris.append(nodes_mod.image_to_data_uri(frame, max_dimension=768))
    if not uris:
        return _extract_palette_dna(refs)
    model_id = (
        getattr(vlm_config, "model_path", "")
        or getattr(vlm_config, "api_model", "")
        or getattr(vlm_config, "api_base_url", "")
        or ""
    )
    backend_id = str(getattr(vlm_config, "backend", "") or "")
    h_hash.update(f"|{dna_focus}|{backend_id}|{model_id}".encode("utf-8"))
    cache_key = h_hash.hexdigest()

    with _AUX_LOCK:
        if cache_key in _DNA_CACHE:
            return dict(_DNA_CACHE[cache_key])

    focus_inst = {
        "character_identity_only": "Focus strictly on character facial structure, eyes, hair style/color, body build, and signature outfit details.",
        "style_and_palette_only": "Focus strictly on artistic medium, brushwork/linework, color palette, lighting contrast, and shading style.",
        "character_and_style": "Capture both character identity (face, hair, eyes, signature outfit) AND rendering style/palette/lighting.",
    }.get(dna_focus, "Capture character identity and rendering style.")

    schema = embedded_mod.build_json_schema_response_format(
        "krea2_visual_dna",
        {
            "type": "object",
            "properties": {
                "identity_anchor": {"type": "string"},
                "outfit_anchor": {"type": "string"},
                "style_anchor": {"type": "string"},
                "palette_anchor": {"type": "string"},
                "dna_clause": {"type": "string"},
            },
            "required": ["dna_clause"],
        },
    )
    content_parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": f"{focus_inst} Return concise JSON with identity_anchor, outfit_anchor, style_anchor, palette_anchor, and combined dna_clause.",
        }
    ]
    for uri in uris:
        content_parts.append({"type": "image_url", "image_url": {"url": uri}})

    manager = embedded_mod.MODEL_MANAGER
    try:
        manager.load(vlm_config, unload_comfy_models=bool(getattr(vlm_config, "uses_local_vram", True)))
        raw = manager.chat(
            [
                {"role": "system", "content": "You extract concise Krea2 visual consistency DNA JSON."},
                {"role": "user", "content": content_parts},
            ],
            max_tokens=320,
            temperature=0.15,
            top_p=0.9,
            top_k=30,
            seed=42,
            enable_thinking=False,
            response_format=schema,
        )
        parsed = extract_first_json_object(raw) or {}
        if not parsed.get("dna_clause"):
            parsed["dna_clause"] = embedded_mod.strip_thinking_tags(raw).strip()
        parsed["source"] = "vlm_visual_dna"
    except Exception as exc:
        logging.warning(f"[Ziggart Krea2RefLock] VLM DNA extraction fell back to palette stats: {exc}")
        parsed = _extract_palette_dna(refs)
    finally:
        if bool(getattr(vlm_config, "uses_local_vram", True)):
            try:
                manager.unload()
            except Exception:
                pass

    if parsed.get("source") == "vlm_visual_dna":
        with _AUX_LOCK:
            if len(_DNA_CACHE) >= 64:
                _DNA_CACHE.clear()
            _DNA_CACHE[cache_key] = dict(parsed)
    return parsed


# Compatibility aliases delegated to ziggart/core/clip_utils.py
_encode_clip_prompt = encode_clip_prompt
_inject_reference_latents = inject_reference_latents


class ZiggartKrea2ReferenceLock:
    """
    Hybrid Multi-Layer Reference & Style Consistency Lock for Krea2:
    combines optional LoRA stacking, VLM Visual DNA prompt injection,
    native ReferenceLatent VAE conditioning, and a ZIGGART_STYLE_REF pipe
    for post-KSampler Reinhard color locking.
    """

    DESCRIPTION = (
        "Locks character identity and faction/comic style across generations using a hybrid "
        "stack: VAE ReferenceLatent conditioning + cached VLM Visual DNA prompt anchor + "
        "optional LoRA hook + ZIGGART_STYLE_REF for post-pass Reinhard color locking."
    )
    CATEGORY = "Ziggart/Krea2 Prompt Director"
    FUNCTION = "apply_reference_lock"
    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "STRING", "STRING", "ZIGGART_STYLE_REF")
    RETURN_NAMES = ("model", "positive_cond", "negative_cond", "compiled_prompt", "visual_dna_json", "style_ref")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "positive_prompt": ("STRING", {"multiline": True, "default": ""}),
                "reference_image": ("IMAGE",),
                "lock_mode": (
                    ["hybrid_full", "reference_latent_only", "vlm_visual_dna_only"],
                    {"default": "hybrid_full"},
                ),
                "reference_strength": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.5, "step": 0.05}),
                "color_lock_strength": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.05}),
                "dna_focus": (
                    ["character_and_style", "character_identity_only", "style_and_palette_only"],
                    {"default": "character_and_style"},
                ),
            },
            "optional": {
                "reference_image_2": ("IMAGE",),
                "reference_image_3": ("IMAGE",),
                "vlm_config": ("GGUF_VL_MODEL",),
                "lora_name": (_lora_list(), {"default": "[None]"}),
                "lora_strength": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 2.0, "step": 0.05}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "base_positive_cond": ("CONDITIONING",),
            },
        }

    def apply_reference_lock(
        self,
        model: Any,
        clip: Any,
        vae: Any,
        positive_prompt: str,
        reference_image: torch.Tensor,
        lock_mode: str = "hybrid_full",
        reference_strength: float = 0.75,
        color_lock_strength: float = 0.55,
        dna_focus: str = "character_and_style",
        reference_image_2: torch.Tensor | None = None,
        reference_image_3: torch.Tensor | None = None,
        vlm_config: Any = None,
        lora_name: str = "[None]",
        lora_strength: float = 0.85,
        negative_prompt: str = "",
        base_positive_cond: Any = None,
    ) -> dict[str, Any]:
        refs = [
            ref_4d
            for r in (reference_image, reference_image_2, reference_image_3)
            if (ref_4d := _first_frame_4d(r)) is not None
        ]
        patched_model = model.clone() if hasattr(model, "clone") else model

        # Optional LoRA hook on cloned model
        if (
            lora_name
            and lora_name != "[None]"
            and float(lora_strength) != 0.0
            and comfy_nodes is not None
        ):
            try:
                if hasattr(comfy_nodes, "LoraLoaderModelOnly"):
                    patched_model = comfy_nodes.LoraLoaderModelOnly().load_lora_model_only(
                        model=patched_model,
                        lora_name=lora_name,
                        strength_model=float(lora_strength),
                    )[0]
                elif hasattr(comfy_nodes, "LoraLoader"):
                    patched_model, clip = comfy_nodes.LoraLoader().load_lora(
                        model=patched_model,
                        clip=clip,
                        lora_name=lora_name,
                        strength_model=float(lora_strength),
                        strength_clip=float(lora_strength),
                    )
            except Exception as exc:
                logging.warning(f"[Ziggart Krea2RefLock] Optional LoRA '{lora_name}' failed: {exc}")

        if lock_mode == "reference_latent_only":
            dna_info = _extract_palette_dna(refs)
            dna_info["skipped_prompt_injection"] = True
        elif vlm_config is not None:
            dna_info = _extract_vlm_visual_dna(refs, vlm_config, dna_focus)
        else:
            dna_info = _extract_palette_dna(refs)

        dna_clause = str(dna_info.get("dna_clause") or "").strip()
        if lock_mode != "reference_latent_only" and dna_clause:
            base_p = (positive_prompt or "").strip()
            compiled_prompt = f"({dna_clause}), {base_p}" if base_p else f"({dna_clause})"
        else:
            compiled_prompt = (positive_prompt or "").strip()

        if base_positive_cond is not None:
            pos_cond = copy.deepcopy(base_positive_cond)
            dna_info["base_positive_cond_overrode_prompt"] = True
            logging.info("[Ziggart Krea2RefLock] base_positive_cond provided; overriding VLM DNA / compiled prompt text injection.")
        else:
            pos_cond = _encode_clip_prompt(clip, compiled_prompt)
        neg_cond = _encode_clip_prompt(clip, (negative_prompt or "").strip())

        if lock_mode != "vlm_visual_dna_only":
            pos_cond = _inject_reference_latents(pos_cond, vae, refs, reference_strength=reference_strength)

        primary_ref = refs[0] if refs else torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        style_ref = {
            "reference_image": ensure_rgb_tensor(primary_ref).float().clamp(0.0, 1.0),
            "color_lock_strength": float(color_lock_strength),
            "palette_stats": _extract_palette_dna(refs),
            "dna_focus": dna_focus,
            "lock_mode": lock_mode,
        }
        dna_json = json.dumps(dna_info, indent=2)
        return build_ui_result(
            (patched_model, pos_cond, neg_cond, compiled_prompt, dna_json, style_ref),
            node_class="ZiggartKrea2ReferenceLock",
            texts=[compiled_prompt, dna_json],
            metrics={"lock_mode": lock_mode, "num_refs": len(refs), "reference_strength": float(reference_strength)},
        )


NODE_CLASS_MAPPINGS = {
    "ZiggartAlphaMatteAndCutout": ZiggartAlphaMatteAndCutout,
    "ZiggartDepthNormalPBRMaps": ZiggartDepthNormalPBRMaps,
    "ZiggartSemanticFoilAndFinishPlates": ZiggartSemanticFoilAndFinishPlates,
    "ZiggartKrea2ReferenceLock": ZiggartKrea2ReferenceLock,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZiggartAlphaMatteAndCutout": "Ziggart Alpha Matte & Cutout (BiRefNet / BEN GPU)",
    "ZiggartDepthNormalPBRMaps": "Ziggart Depth, Normal & PBR Map Baker (GPU)",
    "ZiggartSemanticFoilAndFinishPlates": "Ziggart Semantic Foil, Spot-UV & Emboss Plates",
    "ZiggartKrea2ReferenceLock": "Ziggart Krea2 Reference & Style Lock (Hybrid)",
}
