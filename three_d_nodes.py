from __future__ import annotations

import atexit
import contextlib
import gc
import importlib
import inspect
import json
import logging
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import uuid
import numpy as np
from PIL import Image

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    import folder_paths
except ImportError:  # Allows lightweight unit tests outside ComfyUI.
    folder_paths = None

from .embedded_model import empty_accelerator_cache, release_comfy_vram
if __package__:
    from .ziggart.core.security import (
        get_allowed_3d_model_dirs,
        is_allowed_3d_model_path,
        is_path_within_dir,
    )
else:
    from ziggart.core.security import (
        get_allowed_3d_model_dirs,
        is_allowed_3d_model_path,
        is_path_within_dir,
    )

logger = logging.getLogger(__name__)

THREED_MODEL_FOLDER = "ziggart_3d"
SH_C0 = 0.28209479177387814
DEFAULT_IDOL_CAMERA: dict[str, float] = {
    "azimuth": 0.0,
    "elevation": 15.0,
    "fov": 40.0,
    "distance": 2.0,
}


def _record_3d_manifest(
    node_class: str,
    *,
    artifacts: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
) -> None:
    try:
        from .ziggart.core.manifests import record_manifest  # type: ignore[import-not-found]
    except ImportError:
        try:
            from ziggart.core.manifests import record_manifest  # type: ignore[import-not-found]
        except ImportError:
            return
    try:
        record_manifest(node_class, artifacts=artifacts, metrics=metrics)
    except Exception:
        pass


def _register_3d_folders() -> None:
    if folder_paths is None:
        return
    model_dir = os.path.join(folder_paths.models_dir, "3d")
    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass
    try:
        folder_paths.add_model_folder_path(THREED_MODEL_FOLDER, model_dir, is_default=True)
    except TypeError:
        folder_paths.add_model_folder_path(THREED_MODEL_FOLDER, model_dir)


_register_3d_folders()


# ---------------------------------------------------------------------------
# 3D Model Registry & Auto-Downloader
# ---------------------------------------------------------------------------

IDOL_MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "idol_denoiser_fp16": {
        "repo_id": "PedroMarinhoDev/Idol-ComfyUI",
        "filename": "diffusion_models/idol_fp16.safetensors",
        "subfolder": "diffusion_models",
        "local_name": "idol_fp16.safetensors",
        "description": "Idol TripoSplat Denoiser fp16 (~740 MB)",
    },
    "idol_denoiser_fp32": {
        "repo_id": "PedroMarinhoDev/Idol-ComfyUI",
        "filename": "diffusion_models/idol_fp32.safetensors",
        "subfolder": "diffusion_models",
        "local_name": "idol_fp32.safetensors",
        "description": "Idol TripoSplat Denoiser fp32 (~1.48 GB)",
    },
    "idol_vae_fp16": {
        "repo_id": "PedroMarinhoDev/Idol-ComfyUI",
        "filename": "vae/idol_vae_decoder_fp16.safetensors",
        "subfolder": "vae",
        "local_name": "idol_vae_decoder_fp16.safetensors",
        "description": "Idol Gaussian VAE Decoder fp16 (~580 MB)",
    },
    "idol_vae_fp32": {
        "repo_id": "PedroMarinhoDev/Idol-ComfyUI",
        "filename": "vae/idol_vae_decoder_fp32.safetensors",
        "subfolder": "vae",
        "local_name": "idol_vae_decoder_fp32.safetensors",
        "description": "Idol Gaussian VAE Decoder fp32 (~1.15 GB)",
    },
    "triposplat_dino": {
        "repo_id": "VAST-AI/TripoSplat",
        "filename": "clip_vision/dino_v3_vit_h.safetensors",
        "subfolder": "clip_vision",
        "local_name": "dino_v3_vit_h.safetensors",
        "description": "TripoSplat DINOv3 ViT-H Vision Encoder (~850 MB)",
    },
    "triposplat_flux2_vae": {
        "repo_id": "VAST-AI/TripoSplat",
        "filename": "vae/flux2-vae.safetensors",
        "subfolder": "vae",
        "local_name": "flux2-vae.safetensors",
        "description": "TripoSplat Flux2 VAE (~330 MB)",
    },
    "birefnet_matting": {
        "repo_id": "ZhengPeng7/BiRefNet-matting",
        "filename": "model.safetensors",
        "subfolder": "3d/birefnet",
        "local_name": "birefnet_matting.safetensors",
        "description": "BiRefNet high-precision alpha matting weights (~850 MB)",
    },
}


def get_3d_models_root() -> Path:
    """Returns persistent directory where 3D models are cached."""
    if folder_paths is not None and hasattr(folder_paths, "models_dir"):
        root = Path(folder_paths.models_dir) / "3d" / THREED_MODEL_FOLDER
    else:
        root = Path(__file__).resolve().parent / ".cache" / "models_3d" / THREED_MODEL_FOLDER
    root.mkdir(parents=True, exist_ok=True)
    return root


def find_or_download_idol_weight(
    key: str,
    auto_download: bool = True,
    force_redownload: bool = False,
    hf_token: str = "",
) -> Path | None:
    spec = IDOL_MODEL_REGISTRY.get(key)
    if spec is None:
        return None

    subfolder = spec["subfolder"]
    local_name = spec["local_name"]
    candidates: list[Path] = []

    if folder_paths is not None:
        if hasattr(folder_paths, "get_full_path"):
            try:
                full = folder_paths.get_full_path(subfolder, local_name)
                if full and Path(full).is_file():
                    candidates.append(Path(full))
            except Exception:
                pass
        if hasattr(folder_paths, "models_dir"):
            m_dir = Path(folder_paths.models_dir)
            candidates.append(m_dir / subfolder / local_name)
            candidates.append(m_dir / spec["filename"])
            candidates.append(m_dir / "3d" / THREED_MODEL_FOLDER / "idol" / subfolder / local_name)
            candidates.append(m_dir / "3d" / THREED_MODEL_FOLDER / "idol" / local_name)
            candidates.append(m_dir / "3d" / local_name)

    root_3d = get_3d_models_root()
    candidates.append(root_3d / "idol" / subfolder / local_name)
    candidates.append(root_3d / "idol" / spec["filename"])
    candidates.append(root_3d / "idol" / local_name)
    candidates.append(root_3d / local_name)

    if not force_redownload:
        for c in candidates:
            if c.is_file() and c.stat().st_size > 1024:
                return c

    if not auto_download:
        return None

    if folder_paths is not None and hasattr(folder_paths, "models_dir"):
        dest_dir = Path(folder_paths.models_dir) / subfolder
    else:
        dest_dir = root_3d / "idol" / subfolder
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / local_name

    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        token = hf_token.strip() if (hf_token and hf_token.strip()) else os.environ.get("HF_TOKEN")
        downloaded = hf_hub_download(
            repo_id=spec["repo_id"],
            filename=spec["filename"],
            local_dir=str(dest_dir.parent if spec["filename"].startswith(subfolder) else dest_dir),
            token=token,
            force_download=bool(force_redownload),
        )
        downloaded_path = Path(downloaded)
        if downloaded_path.is_file():
            if dest_file != downloaded_path and (force_redownload or not dest_file.exists()):
                try:
                    tmp_dest = dest_file.with_name(f".{dest_file.name}.{uuid.uuid4().hex[:8]}.tmp")
                    shutil.copyfile(downloaded_path, tmp_dest)
                    os.replace(tmp_dest, dest_file)
                except Exception as exc:
                    logger.warning("Failed to atomically copy Idol weight alias '%s' -> '%s': %s", downloaded_path, dest_file, exc)
                    if 'tmp_dest' in locals() and tmp_dest.exists():
                        try:
                            tmp_dest.unlink()
                        except Exception:
                            pass
            return downloaded_path if downloaded_path.exists() else dest_file
    except Exception as exc:
        logger.warning("Failed to download Idol weight '%s': %s", key, exc)

    return dest_file if (not force_redownload and dest_file.is_file() and dest_file.stat().st_size > 1024) else None


def ensure_all_idol_models_cached(
    precision: str = "fp16",
    auto_download: bool = True,
    force_redownload: bool = False,
    hf_token: str = "",
) -> dict[str, Any]:
    prec = "fp32" if str(precision).lower() == "fp32" else "fp16"
    keys_to_fetch = [
        f"idol_denoiser_{prec}",
        f"idol_vae_{prec}",
        "triposplat_dino",
        "triposplat_flux2_vae",
    ]
    results: dict[str, Any] = {}
    all_ready = True
    total_size_mb = 0.0

    for k in keys_to_fetch:
        p = find_or_download_idol_weight(
            k,
            auto_download=auto_download,
            force_redownload=force_redownload,
            hf_token=hf_token,
        )
        if p is not None and p.is_file():
            sz = p.stat().st_size / (1024 * 1024)
            total_size_mb += sz
            results[k] = {"status": "ready", "path": str(p), "size_mb": round(sz, 2)}
        else:
            all_ready = False
            results[k] = {"status": "missing_or_failed", "repo": IDOL_MODEL_REGISTRY[k]["repo_id"]}

    return {
        "status": "ready" if all_ready else "incomplete",
        "precision": prec,
        "total_cached_mb": round(total_size_mb, 2),
        "weights": results,
    }


def prune_gaussian_splat(
    gsplat_data: dict[str, Any],
    opacity_threshold: float = 0.05,
    min_gaussians_keep: int = 16,
) -> dict[str, Any]:
    """Drops Gaussians with opacity below threshold to eliminate floaters and haze."""
    opacities = np.nan_to_num(
        np.asarray(gsplat_data["opacities"], dtype=np.float32),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )
    mask = opacities >= float(opacity_threshold)
    if np.count_nonzero(mask) < min_gaussians_keep:
        k = min(len(opacities), max(min_gaussians_keep, int(len(opacities) * 0.1)))
        top_k_indices = np.argsort(opacities)[-k:]
        mask = np.zeros_like(opacities, dtype=bool)
        mask[top_k_indices] = True

    pruned: dict[str, Any] = {
        "positions": np.ascontiguousarray(gsplat_data["positions"][mask]),
        "colors": np.ascontiguousarray(gsplat_data["colors"][mask]),
        "opacities": np.ascontiguousarray(opacities[mask]),
        "num_gaussians": int(np.count_nonzero(mask)),
        "ply_path": gsplat_data.get("ply_path", ""),
    }
    if "scales" in gsplat_data and gsplat_data["scales"] is not None:
        pruned["scales"] = np.ascontiguousarray(gsplat_data["scales"][mask])
    if "rotations" in gsplat_data and gsplat_data["rotations"] is not None:
        pruned["rotations"] = np.ascontiguousarray(gsplat_data["rotations"][mask])
    if "camera" in gsplat_data and gsplat_data["camera"] is not None:
        cam = gsplat_data["camera"]
        pruned["camera"] = dict(cam) if isinstance(cam, dict) else cam
    return pruned


def create_animated_gif(
    frames: list[Image.Image],
    output_path: Path,
    fps: int = 12,
    loop_count: int = 0,
    ping_pong: bool = False,
    optimize_for_discord: bool = True,
    max_dimension: int = 512,
) -> Path:
    """Create an optimized animated GIF with ping-pong, palette optimization, and discord size constraints."""
    if not frames:
        raise ValueError("Cannot create GIF from empty frames list.")

    output_frames = list(frames)
    if ping_pong and len(output_frames) > 2:
        output_frames = output_frames + output_frames[-2:0:-1]

    if max_dimension > 0:
        processed_frames: list[Image.Image] = []
        for f in output_frames:
            w, h = f.size
            if max(w, h) > max_dimension:
                scale = max_dimension / float(max(w, h))
                nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                processed_frames.append(f.resize((nw, nh), Image.Resampling.BILINEAR))
            else:
                processed_frames.append(f)
        output_frames = processed_frames

    duration_ms = max(10, int(round(1000.0 / max(1, fps))))

    prepared_frames: list[Image.Image] = []
    for f in output_frames:
        if f.mode == "RGBA":
            alpha = f.split()[-1]
            p_img = f.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=255)
            mask = Image.eval(alpha, lambda a: 255 if a <= 128 else 0)
            p_img.paste(255, mask)
            p_img.info["transparency"] = 255
            prepared_frames.append(p_img)
        else:
            p_img = f.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
            prepared_frames.append(p_img)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    first_frame = prepared_frames[0]
    first_frame.save(
        output_path,
        save_all=True,
        append_images=prepared_frames[1:],
        duration=duration_ms,
        loop=int(loop_count),
        optimize=bool(optimize_for_discord),
        disposal=2,
    )
    return output_path


def _get_output_3d_dir(subfolder: str = "ziggart_3d") -> Path:
    if folder_paths is not None and hasattr(folder_paths, "get_output_directory"):
        base = Path(folder_paths.get_output_directory()).resolve()
    else:
        base = (Path(tempfile.gettempdir()) / "comfyui_output").resolve()
    clean_sub = str(subfolder or "").strip().replace("\\", "/").strip("/")
    if clean_sub:
        if "\x00" in clean_sub or ":" in clean_sub or any(p in (".", "..") for p in clean_sub.split("/") if p):
            raise ValueError(f"Unsafe output subfolder rejected: {subfolder!r}")
        target = (base / clean_sub).resolve()
        if os.path.commonpath([os.path.normcase(str(base)), os.path.normcase(str(target))]) != os.path.normcase(str(base)):
            raise ValueError(f"Output subfolder escapes base output directory: {subfolder!r}")
    else:
        target = base
    target.mkdir(parents=True, exist_ok=True)
    return target


def _next_output_path(prefix: str, ext: str, output_dir: Path | None = None) -> Path:
    raw_prefix = str(prefix or "ziggart_3d").strip()
    if "\x00" in raw_prefix or ":" in raw_prefix:
        raise ValueError(f"Unsafe output prefix rejected: {prefix!r}")
    norm_prefix = raw_prefix.replace("\\", "/").strip("/")
    if any(p in (".", "..") for p in norm_prefix.split("/") if p):
        raise ValueError(f"Path traversal in output prefix rejected: {prefix!r}")

    if output_dir is not None:
        out_dir = output_dir.resolve()
        file_prefix = norm_prefix.rsplit("/", 1)[-1] if "/" in norm_prefix else (norm_prefix or "model_3d")
    else:
        if "/" in norm_prefix:
            subfolder, file_prefix = norm_prefix.rsplit("/", 1)
            out_dir = _get_output_3d_dir(subfolder=subfolder)
        else:
            out_dir = _get_output_3d_dir(subfolder="ziggart_3d")
            file_prefix = norm_prefix

    out_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in (file_prefix or "model_3d"))
    ext = ext.lstrip(".").lower()
    timestamp = int(time.time() * 1000) % 100000000
    candidate = out_dir / f"{safe_prefix}_{timestamp}.{ext}"
    counter = 1
    while candidate.exists():
        candidate = out_dir / f"{safe_prefix}_{timestamp}_{counter}.{ext}"
        counter += 1
    return candidate


# ---------------------------------------------------------------------------
# Image & Mask Tensor Utilities
# ---------------------------------------------------------------------------


def tensor_to_pil(image: Any, mask: Any = None) -> Image.Image:
    """Convert a ComfyUI IMAGE tensor/ndarray ([B,H,W,C] or [H,W,C]) and optional MASK to PIL."""
    if hasattr(image, "detach"):
        arr = image.detach().cpu().float().numpy()
    else:
        arr = np.asarray(image, dtype=np.float32)

    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[-1] not in (1, 3, 4):
        raise ValueError(f"Expected HWC or BHWC image with 1, 3, or 4 channels; got shape {arr.shape}")

    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    arr_u8 = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if arr_u8.shape[-1] == 1:
        arr_u8 = np.repeat(arr_u8, 3, axis=-1)

    if mask is not None:
        if hasattr(mask, "detach"):
            m_arr = mask.detach().cpu().float().numpy()
        else:
            m_arr = np.asarray(mask, dtype=np.float32)
        while m_arr.ndim > 2:
            m_arr = m_arr[0]
        if m_arr.shape != arr_u8.shape[:2]:
            m_pil = Image.fromarray((np.clip(m_arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="L")
            m_pil = m_pil.resize((arr_u8.shape[1], arr_u8.shape[0]), Image.Resampling.BILINEAR)
            alpha_u8 = np.asarray(m_pil, dtype=np.uint8)
        else:
            alpha_u8 = (np.clip(m_arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        rgba = np.dstack([arr_u8[..., :3], alpha_u8])
        return Image.fromarray(rgba, mode="RGBA")

    if arr_u8.shape[-1] == 4:
        return Image.fromarray(arr_u8, mode="RGBA")
    return Image.fromarray(arr_u8, mode="RGB")


def pil_to_tensor(pil_img: Image.Image) -> Any:
    """Convert PIL Image to ComfyUI [1, H, W, 3] float32 tensor (or numpy array if torch unavailable)."""
    if pil_img.mode == "RGBA":
        arr = np.asarray(pil_img, dtype=np.float32) / 255.0
        rgb = arr[..., :3]
        alpha = arr[..., 3:4]
        comp = rgb * alpha + (1.0 - alpha) * 1.0  # White background for clean 3D preview
        out = np.clip(comp, 0.0, 1.0)[None, ...]
    else:
        rgb_img = pil_img.convert("RGB")
        out = (np.asarray(rgb_img, dtype=np.float32) / 255.0)[None, ...]
    if torch is not None:
        return torch.from_numpy(out)
    return out


def numpy_batch_to_tensor(batch: np.ndarray) -> Any:
    arr = np.asarray(batch, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if torch is not None:
        return torch.from_numpy(arr)
    return arr


def remove_background_fallback(pil_img: Image.Image) -> Image.Image:
    """Remove background using hy3dgen.rembg, rembg, or corner-color heuristic fallback."""
    if pil_img.mode == "RGBA":
        alpha = np.asarray(pil_img)[..., 3]
        if np.min(alpha) < 250:
            return pil_img

    try:
        from hy3dgen.rembg import BackgroundRemover

        remover = BackgroundRemover()
        res = remover(pil_img.convert("RGB"))
        if isinstance(res, Image.Image):
            return res.convert("RGBA")
    except Exception:
        pass

    try:
        import rembg

        res = rembg.remove(pil_img.convert("RGB"))
        if isinstance(res, Image.Image):
            return res.convert("RGBA")
    except Exception:
        pass

    # Lightweight border-color keying fallback when no rembg library is installed
    rgb = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
    corners = np.vstack([rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]])
    bg_color = np.median(corners, axis=0)
    dist = np.linalg.norm(rgb - bg_color[None, None, :], axis=-1)
    alpha = np.clip((dist - 12.0) / 28.0, 0.0, 1.0)
    rgba = np.dstack([rgb.astype(np.uint8), (alpha * 255.0 + 0.5).astype(np.uint8)])
    return Image.fromarray(rgba, mode="RGBA")


# ---------------------------------------------------------------------------
# 3D Gaussian Splat (.ply) Reader, Writer & Parser
# ---------------------------------------------------------------------------


def _invert_y_rotations(rotations: np.ndarray) -> np.ndarray:
    """Apply 180-degree X-axis rotation q_x(pi) = (0, 1, 0, 0) to (w, x, y, z) quaternions -> (-x, w, -z, y)."""
    rot = np.asarray(rotations, dtype=np.float32)
    return np.ascontiguousarray(np.column_stack([-rot[:, 1], rot[:, 0], -rot[:, 3], rot[:, 2]]))


def load_gaussian_ply(ply_path: str | Path, invert_y: bool = False) -> dict[str, Any]:
    """
    Parse a 3D Gaussian Splatting .ply file (binary_little_endian or ascii) into
    activated numpy arrays:
      - positions: (N, 3) float32
      - colors: (N, 3) float32 in [0, 1]
      - opacities: (N,) float32 in [0, 1]
      - scales: (N, 3) float32 (positive world-space scales)
      - rotations: (N, 4) float32 normalized quaternions
      - ply_path: str
    """
    if not is_allowed_3d_model_path(ply_path, allowed_suffixes=(".ply",)):
        raise PermissionError(
            f"Access denied: Gaussian PLY path '{ply_path}' is outside allowed ComfyUI directories."
        )
    path = Path(ply_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Gaussian PLY file not found: {path}")

    with path.open("rb") as f:
        header_lines: list[str] = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Invalid PLY file (missing end_header): {path}")
            decoded = line.decode("ascii", errors="ignore").strip()
            header_lines.append(decoded)
            if decoded == "end_header":
                break
        body_offset = f.tell()

    if not header_lines or header_lines[0] != "ply":
        raise ValueError(f"File is not a valid PLY file: {path}")

    fmt = "ascii"
    vertex_count = 0
    properties: list[tuple[str, str]] = []
    in_vertex_element = False

    type_map = {
        "float": "<f4",
        "float32": "<f4",
        "double": "<f8",
        "float64": "<f8",
        "uchar": "<u1",
        "uint8": "<u1",
        "char": "<i1",
        "int8": "<i1",
        "ushort": "<u2",
        "uint16": "<u2",
        "short": "<i2",
        "int16": "<i2",
        "uint": "<u4",
        "uint32": "<u4",
        "int": "<i4",
        "int32": "<i4",
    }

    for line in header_lines[1:]:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            if parts[1] == "vertex":
                vertex_count = int(parts[2])
                in_vertex_element = True
            else:
                in_vertex_element = False
        elif parts[0] == "property" and in_vertex_element and len(parts) >= 3:
            if parts[1] == "list":
                continue
            prop_type, prop_name = parts[1], parts[2]
            np_dtype = type_map.get(prop_type, "<f4")
            properties.append((prop_name, np_dtype))

    if vertex_count <= 0 or not properties:
        raise ValueError(f"PLY file contains no vertices: {path}")

    if fmt == "binary_little_endian":
        dtype = np.dtype(properties)
        with path.open("rb") as f:
            f.seek(body_offset)
            raw = np.fromfile(f, dtype=dtype, count=vertex_count)
        if len(raw) == 0:
            raise ValueError(f"PLY file contains no vertex records (empty or truncated): {path}")
        if len(raw) < vertex_count:
            raise ValueError(
                f"PLY file is truncated (expected {vertex_count} vertices, got {len(raw)}): {path}"
            )
    elif fmt == "ascii":
        prop_names = [p[0] for p in properties]
        rows = []
        with path.open("r", encoding="ascii", errors="ignore") as f:
            for _ in range(len(header_lines)):
                f.readline()
            for _ in range(vertex_count):
                line = f.readline()
                if not line:
                    break
                vals = [float(v) for v in line.strip().split()]
                if len(vals) >= len(prop_names):
                    rows.append(vals[: len(prop_names)])
        if not rows:
            raise ValueError(f"ASCII PLY file contains no valid vertex rows (empty or truncated): {path}")
        if len(rows) < vertex_count:
            raise ValueError(
                f"ASCII PLY file is truncated (expected {vertex_count} vertices, got {len(rows)}): {path}"
            )
        arr_2d = np.asarray(rows, dtype=np.float32)
        dtype = np.dtype([(name, "<f4") for name in prop_names])
        raw = np.zeros(len(rows), dtype=dtype)
        for idx, name in enumerate(prop_names):
            raw[name] = arr_2d[:, idx]
    else:
        raise ValueError(f"Unsupported PLY format '{fmt}' in {path}")

    if len(raw) == 0:
        raise ValueError(f"PLY file contains no vertices: {path}")

    is_y_up = any("coordinate_system y_up" in line for line in header_lines)
    names = set(raw.dtype.names or ())
    positions = np.column_stack(
        [
            raw["x"].astype(np.float32) if "x" in names else np.zeros(len(raw), dtype=np.float32),
            raw["y"].astype(np.float32) if "y" in names else np.zeros(len(raw), dtype=np.float32),
            raw["z"].astype(np.float32) if "z" in names else np.zeros(len(raw), dtype=np.float32),
        ]
    )

    # Optional Y/Z axis inversion if a source PLY is upside down
    if invert_y:
        positions[:, 1] = -positions[:, 1]
        positions[:, 2] = -positions[:, 2]

    if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(names):
        dc = np.column_stack([raw["f_dc_0"], raw["f_dc_1"], raw["f_dc_2"]]).astype(np.float32)
        colors = np.clip(0.5 + SH_C0 * dc, 0.0, 1.0)
    elif {"red", "green", "blue"}.issubset(names):
        rgb = np.column_stack([raw["red"], raw["green"], raw["blue"]]).astype(np.float32)
        if np.max(rgb) > 1.0:
            rgb = rgb / 255.0
        colors = np.clip(rgb, 0.0, 1.0)
    else:
        colors = np.full((len(raw), 3), 0.75, dtype=np.float32)

    if "opacity" in names:
        raw_op = raw["opacity"].astype(np.float32)
        # Standard 3DGS stores logit opacity; if values lie outside [0, 1], apply sigmoid
        if np.min(raw_op) < -0.01 or np.max(raw_op) > 1.01:
            opacities = 1.0 / (1.0 + np.exp(-np.clip(raw_op, -20.0, 20.0)))
        else:
            opacities = np.clip(raw_op, 0.0, 1.0)
    else:
        opacities = np.ones(len(raw), dtype=np.float32)

    if {"scale_0", "scale_1", "scale_2"}.issubset(names):
        raw_scales = np.column_stack([raw["scale_0"], raw["scale_1"], raw["scale_2"]]).astype(np.float32)
        if np.min(raw_scales) < 0.0:
            scales = np.exp(np.clip(raw_scales, -15.0, 5.0))
        else:
            scales = np.maximum(raw_scales, 1e-5)
    else:
        scales = np.full((len(raw), 3), 0.01, dtype=np.float32)

    if {"rot_0", "rot_1", "rot_2", "rot_3"}.issubset(names):
        rot = np.column_stack([raw["rot_0"], raw["rot_1"], raw["rot_2"], raw["rot_3"]]).astype(np.float32)
        norms = np.linalg.norm(rot, axis=-1, keepdims=True)
        rotations = np.where(norms > 1e-8, rot / np.maximum(norms, 1e-8), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    else:
        rotations = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(raw), 1))
    if invert_y:
        rotations = _invert_y_rotations(rotations)

    return {
        "positions": positions,
        "colors": colors,
        "opacities": opacities,
        "scales": scales,
        "rotations": rotations,
        "num_gaussians": int(len(positions)),
        "ply_path": str(path),
    }


def save_gaussian_ply(
    output_path: str | Path,
    positions: np.ndarray,
    colors: np.ndarray,
    opacities: np.ndarray | None = None,
    scales: np.ndarray | None = None,
    rotations: np.ndarray | None = None,
) -> Path:
    """Save standard 3D Gaussian Splatting binary_little_endian .ply file."""
    path = Path(output_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    pos = np.asarray(positions, dtype=np.float32)
    n = len(pos)
    col = np.clip(np.asarray(colors, dtype=np.float32), 0.0, 1.0)
    f_dc = (col - 0.5) / SH_C0

    if opacities is None:
        logit_op = np.full(n, 2.2, dtype=np.float32)
    else:
        op = np.clip(np.asarray(opacities, dtype=np.float32), 1e-4, 1.0 - 1e-4)
        logit_op = np.log(op / (1.0 - op)).astype(np.float32)

    if scales is None:
        log_scales = np.full((n, 3), -4.6, dtype=np.float32)
    else:
        sc = np.maximum(np.asarray(scales, dtype=np.float32), 1e-6)
        log_scales = np.log(sc).astype(np.float32)

    if rotations is None:
        rot = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1))
    else:
        rot = np.asarray(rotations, dtype=np.float32)

    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("nx", "<f4"),
            ("ny", "<f4"),
            ("nz", "<f4"),
            ("f_dc_0", "<f4"),
            ("f_dc_1", "<f4"),
            ("f_dc_2", "<f4"),
            ("opacity", "<f4"),
            ("scale_0", "<f4"),
            ("scale_1", "<f4"),
            ("scale_2", "<f4"),
            ("rot_0", "<f4"),
            ("rot_1", "<f4"),
            ("rot_2", "<f4"),
            ("rot_3", "<f4"),
        ]
    )
    structured = np.zeros(n, dtype=dtype)
    structured["x"] = pos[:, 0]
    structured["y"] = pos[:, 1]
    structured["z"] = pos[:, 2]
    structured["f_dc_0"] = f_dc[:, 0]
    structured["f_dc_1"] = f_dc[:, 1]
    structured["f_dc_2"] = f_dc[:, 2]
    structured["opacity"] = logit_op
    structured["scale_0"] = log_scales[:, 0]
    structured["scale_1"] = log_scales[:, 1]
    structured["scale_2"] = log_scales[:, 2]
    structured["rot_0"] = rot[:, 0]
    structured["rot_1"] = rot[:, 1]
    structured["rot_2"] = rot[:, 2]
    structured["rot_3"] = rot[:, 3]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment coordinate_system y_up\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\n"
        "property float scale_1\n"
        "property float scale_2\n"
        "property float rot_0\n"
        "property float rot_1\n"
        "property float rot_2\n"
        "property float rot_3\n"
        "end_header\n"
    ).encode("ascii")

    with path.open("wb") as f:
        f.write(header)
        structured.tofile(f)

    return path


# ---------------------------------------------------------------------------
# Mesh Computation, Export (GLB / OBJ / PLY) & Gaussian -> Mesh Reconstruction
# ---------------------------------------------------------------------------


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted vertex normals for a triangle mesh."""
    verts = np.asarray(vertices, dtype=np.float32)
    tris = np.asarray(faces, dtype=np.int32)
    normals = np.zeros_like(verts, dtype=np.float32)
    if len(tris) == 0 or len(verts) == 0:
        normals[:, 2] = 1.0
        return normals

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    np.add.at(normals, tris[:, 0], face_normals)
    np.add.at(normals, tris[:, 1], face_normals)
    np.add.at(normals, tris[:, 2], face_normals)

    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.where(norms > 1e-8, normals / np.maximum(norms, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    return normals


def laplacian_smooth_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    iterations: int = 2,
    lam: float = 0.35,
) -> np.ndarray:
    """Apply Taubin / Laplacian smoothing to reduce voxel staircase artifacts."""
    if iterations <= 0 or len(faces) == 0 or len(vertices) == 0:
        return np.asarray(vertices, dtype=np.float32)

    verts = np.asarray(vertices, dtype=np.float32).copy()
    tris = np.asarray(faces, dtype=np.int32)
    n = len(verts)

    # Directed edges from triangle connectivity
    edges_a = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2], tris[:, 1], tris[:, 2], tris[:, 0]])
    edges_b = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0], tris[:, 0], tris[:, 1], tris[:, 2]])
    degrees = np.zeros((n, 1), dtype=np.float32)
    np.add.at(degrees[:, 0], edges_a, 1.0)
    degrees = np.maximum(degrees, 1.0)

    mu = -0.37  # Taubin inflation step to prevent shrinkage
    for _ in range(iterations):
        for factor in (lam, mu):
            neighbor_sum = np.zeros_like(verts)
            np.add.at(neighbor_sum, edges_a, verts[edges_b])
            avg = neighbor_sum / degrees
            verts = verts + factor * (avg - verts)

    return verts


def decimate_mesh_vertex_clustering(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_colors: np.ndarray | None,
    target_faces: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Fast spatial vertex-clustering mesh decimation when face count exceeds target_faces."""
    verts = np.asarray(vertices, dtype=np.float32)
    tris = np.asarray(faces, dtype=np.int32)
    cols = np.asarray(vertex_colors, dtype=np.float32) if vertex_colors is not None else None

    if target_faces <= 0 or len(tris) <= target_faces:
        return verts, tris, cols

    ratio = math.sqrt(max(target_faces, 100) / float(len(tris)))
    grid_bins = max(16, int(round(120 * ratio)))

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    extent = np.maximum(bmax - bmin, 1e-6)
    coords = np.floor(((verts - bmin) / extent) * (grid_bins - 1)).astype(np.int64)
    keys = coords[:, 0] * (grid_bins * grid_bins) + coords[:, 1] * grid_bins + coords[:, 2]

    unique_keys, inverse = np.unique(keys, return_index=False, return_inverse=True)
    num_clusters = len(unique_keys)

    counts = np.bincount(inverse, minlength=num_clusters).astype(np.float32)[:, None]
    new_verts = np.zeros((num_clusters, 3), dtype=np.float32)
    np.add.at(new_verts, inverse, verts)
    new_verts /= np.maximum(counts, 1.0)

    if cols is not None:
        new_cols = np.zeros((num_clusters, 3), dtype=np.float32)
        np.add.at(new_cols, inverse, cols[:, :3])
        new_cols /= np.maximum(counts, 1.0)
    else:
        new_cols = None

    new_tris = inverse[tris]
    non_degenerate = (
        (new_tris[:, 0] != new_tris[:, 1])
        & (new_tris[:, 1] != new_tris[:, 2])
        & (new_tris[:, 2] != new_tris[:, 0])
    )
    new_tris = new_tris[non_degenerate].astype(np.int32)
    if len(new_tris) == 0:
        return verts, tris, cols
    return new_verts, new_tris, new_cols


def export_mesh_file(
    output_path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_colors: np.ndarray | None = None,
    normals: np.ndarray | None = None,
) -> Path:
    """
    Export a triangle mesh with vertex colors and normals to .glb (glTF 2.0 binary),
    .obj, or .ply without requiring any external C++ library.
    """
    path = Path(output_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower().lstrip(".")

    verts = np.asarray(vertices, dtype=np.float32)
    tris = np.asarray(faces, dtype=np.uint32)
    if normals is None or len(normals) != len(verts):
        norms = compute_vertex_normals(verts, tris.astype(np.int32))
    else:
        norms = np.asarray(normals, dtype=np.float32)

    if vertex_colors is None or len(vertex_colors) != len(verts):
        cols = np.full((len(verts), 3), 0.8, dtype=np.float32)
    else:
        cols = np.clip(np.asarray(vertex_colors, dtype=np.float32)[:, :3], 0.0, 1.0)

    if ext == "obj":
        lines = ["# Exported by Ziggart 3D Nodes\n"]
        for v, c in zip(verts, cols):
            lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n")
        for n in norms:
            lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
        for f in tris + 1:
            lines.append(f"f {f[0]}//{f[0]} {f[1]}//{f[1]} {f[2]}//{f[2]}\n")
        path.write_text("".join(lines), encoding="utf-8")
        return path

    if ext == "ply":
        col_u8 = (cols * 255.0 + 0.5).astype(np.uint8)
        header = (
            "ply\n"
            "format ascii 1.0\n"
            f"element vertex {len(verts)}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property float nx\n"
            "property float ny\n"
            "property float nz\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            f"element face {len(tris)}\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
        )
        body = [header]
        for v, n, c in zip(verts, norms, col_u8):
            body.append(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {n[0]:.5f} {n[1]:.5f} {n[2]:.5f} {c[0]} {c[1]} {c[2]}\n")
        for f in tris:
            body.append(f"3 {f[0]} {f[1]} {f[2]}\n")
        path.write_text("".join(body), encoding="ascii")
        return path

    # Default: GLB (glTF 2.0 binary container)
    pos_bytes = verts.astype("<f4").tobytes()
    norm_bytes = norms.astype("<f4").tobytes()
    rgba_cols = np.column_stack([cols, np.ones(len(verts), dtype=np.float32)]).astype("<f4")
    col_bytes = rgba_cols.tobytes()
    idx_bytes = tris.reshape(-1).astype("<u4").tobytes()

    def _pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b if rem == 0 else b + b"\x00" * (4 - rem)

    pos_bytes = _pad4(pos_bytes)
    norm_bytes = _pad4(norm_bytes)
    col_bytes = _pad4(col_bytes)
    idx_bytes = _pad4(idx_bytes)

    offset_pos = 0
    offset_norm = offset_pos + len(pos_bytes)
    offset_col = offset_norm + len(norm_bytes)
    offset_idx = offset_col + len(col_bytes)
    bin_blob = pos_bytes + norm_bytes + col_bytes + idx_bytes

    v_min = verts.min(axis=0).astype(float).tolist() if len(verts) else [0.0, 0.0, 0.0]
    v_max = verts.max(axis=0).astype(float).tolist() if len(verts) else [0.0, 0.0, 0.0]

    gltf_dict = {
        "asset": {"version": "2.0", "generator": "Ziggart-Nodes 3D Exporter"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "ZiggartMesh"}],
        "materials": [
            {
                "name": "VertexColorMaterial",
                "pbrMetallicRoughness": {"metallicFactor": 0.05, "roughnessFactor": 0.75},
                "doubleSided": True,
            }
        ],
        "meshes": [
            {
                "name": "ZiggartMesh",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2},
                        "indices": 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offset_pos, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": offset_norm, "byteLength": len(norm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": offset_col, "byteLength": len(col_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": offset_idx, "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": int(len(verts)),
                "type": "VEC3",
                "min": v_min,
                "max": v_max,
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": int(len(verts)),
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": int(len(verts)),
                "type": "VEC4",
            },
            {
                "bufferView": 3,
                "componentType": 5125,
                "count": int( tris.size ),
                "type": "SCALAR",
            },
        ],
    }

    json_bytes = json.dumps(gltf_dict, separators=(",", ":")).encode("utf-8")
    rem_json = len(json_bytes) % 4
    if rem_json != 0:
        json_bytes += b" " * (4 - rem_json)

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<4sII", b"glTF", 2, total_length)
    json_chunk = struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes
    bin_chunk = struct.pack("<I4s", len(bin_blob), b"BIN\x00") + bin_blob

    with path.open("wb") as f:
        f.write(header)
        f.write(json_chunk)
        f.write(bin_chunk)

    return path


def _separable_blur_3d(grid: np.ndarray) -> np.ndarray:
    """Apply 3-axis separable [0.25, 0.5, 0.25] blur along spatial axes 0, 1, 2."""
    pad_width = ((1, 1), (1, 1), (1, 1)) + ((0, 0),) * (grid.ndim - 3)
    out = grid
    for axis in (0, 1, 2):
        padded = np.pad(out, pad_width, mode="edge")
        if axis == 0:
            out = 0.25 * padded[:-2, 1:-1, 1:-1] + 0.5 * padded[1:-1, 1:-1, 1:-1] + 0.25 * padded[2:, 1:-1, 1:-1]
        elif axis == 1:
            out = 0.25 * padded[1:-1, :-2, 1:-1] + 0.5 * padded[1:-1, 1:-1, 1:-1] + 0.25 * padded[1:-1, 2:, 1:-1]
        else:
            out = 0.25 * padded[1:-1, 1:-1, :-2] + 0.5 * padded[1:-1, 1:-1, 1:-1] + 0.25 * padded[1:-1, 1:-1, 2:]
    return out


def _extract_surface_from_gaussian_grid(
    positions: np.ndarray,
    colors: np.ndarray,
    opacities: np.ndarray,
    scales: np.ndarray,
    grid_resolution: int = 96,
    iso_level: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure-NumPy Gaussian density field splatting + Dual-Voxel / Marching-Cubes surface
    extractor with weighted color projection.
    """
    res = int(np.clip(grid_resolution, 24, 256))
    bmin = positions.min(axis=0)
    bmax = positions.max(axis=0)
    span = np.maximum(bmax - bmin, 1e-4)
    pad = span * 0.08
    bmin = bmin - pad
    bmax = bmax + pad
    span = bmax - bmin

    # Map points to voxel grid [0, res-1]
    coords_f = ((positions - bmin) / span) * (res - 1)
    coords_i = np.clip(np.round(coords_f).astype(np.int32), 0, res - 1)

    density = np.zeros((res, res, res), dtype=np.float32)
    color_grid = np.zeros((res, res, res, 3), dtype=np.float32)

    weights = np.clip(opacities, 0.05, 1.0)
    # Splat center + 6-neighborhood weighted by Gaussian scale so surface is continuous
    mean_scale = np.mean(scales, axis=-1)
    voxel_size = float(np.max(span)) / float(res)
    radius_voxels = np.clip(np.round(mean_scale / max(voxel_size, 1e-6)), 1, 2).astype(np.int32)

    gx, gy, gz = coords_i[:, 0], coords_i[:, 1], coords_i[:, 2]
    np.add.at(density, (gx, gy, gz), weights)
    for c_idx in range(3):
        np.add.at(color_grid[..., c_idx], (gx, gy, gz), weights * colors[:, c_idx])

    offsets = [
        (1, 0, 0, 0.5),
        (-1, 0, 0, 0.5),
        (0, 1, 0, 0.5),
        (0, -1, 0, 0.5),
        (0, 0, 1, 0.5),
        (0, 0, -1, 0.5),
    ]
    for dx, dy, dz, decay in offsets:
        nx = np.clip(gx + dx * radius_voxels, 0, res - 1)
        ny = np.clip(gy + dy * radius_voxels, 0, res - 1)
        nz = np.clip(gz + dz * radius_voxels, 0, res - 1)
        w_n = weights * decay
        np.add.at(density, (nx, ny, nz), w_n)
        for c_idx in range(3):
            np.add.at(color_grid[..., c_idx], (nx, ny, nz), w_n * colors[:, c_idx])

    # Separable 3-tap box/Gaussian blur along X, Y, Z to form a smooth implicit field
    density = _separable_blur_3d(density)
    color_grid = _separable_blur_3d(color_grid)

    max_d = float(np.max(density))
    if max_d <= 1e-8:
        raise ValueError("Gaussian density grid is empty after filtering.")
    norm_density = density / max_d
    thresh = float(np.clip(iso_level, 0.02, 0.8))

    # Try scikit-image marching cubes if installed for sub-voxel interpolation
    try:
        from skimage.measure import marching_cubes

        verts_grid, faces, _, _ = marching_cubes(norm_density, level=thresh)
        if len(verts_grid) > 0 and len(faces) > 0:
            v_idx = np.clip(np.round(verts_grid).astype(np.int32), 0, res - 1)
            raw_w = density[v_idx[:, 0], v_idx[:, 1], v_idx[:, 2], None]
            raw_c = color_grid[v_idx[:, 0], v_idx[:, 1], v_idx[:, 2]]
            v_colors = np.where(raw_w > 1e-6, raw_c / np.maximum(raw_w, 1e-6), 0.75)
            verts_world = bmin + (verts_grid / float(res - 1)) * span
            return verts_world.astype(np.float32), faces.astype(np.int32), np.clip(v_colors, 0.0, 1.0).astype(np.float32)
    except Exception:
        pass

    # Pure-NumPy Surface Net / Dual Contouring extraction across active boundary faces
    occ = norm_density >= thresh
    if not np.any(occ):
        occ = norm_density >= (float(np.max(norm_density)) * 0.25)

    # Identify occupied boundary cells and build dual vertices at cell centers shifted by gradient
    occ_indices = np.argwhere(occ)
    cell_id_grid = np.full((res, res, res), -1, dtype=np.int32)
    cell_id_grid[occ_indices[:, 0], occ_indices[:, 1], occ_indices[:, 2]] = np.arange(len(occ_indices), dtype=np.int32)

    verts_world = bmin + (occ_indices.astype(np.float32) / float(res - 1)) * span
    cell_w = density[occ_indices[:, 0], occ_indices[:, 1], occ_indices[:, 2], None]
    cell_c = color_grid[occ_indices[:, 0], occ_indices[:, 1], occ_indices[:, 2]]
    v_colors = np.where(cell_w > 1e-6, cell_c / np.maximum(cell_w, 1e-6), 0.75)

    # Connect surface boundary voxels using 2D surface quads triangulated on each exposed face
    # To avoid duplicate corner vertices, allocate corner vertex table for exposed faces
    corner_dict_keys: list[np.ndarray] = []
    quad_corners: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    # +X / -X faces
    p_x = np.argwhere(occ[:-1, :, :] & ~occ[1:, :, :])
    if len(p_x):
        i, j, k = p_x[:, 0], p_x[:, 1], p_x[:, 2]
        c_col = v_colors[cell_id_grid[i, j, k]]
        quad_corners.append(
            (
                np.column_stack([i + 1, j, k]),
                np.column_stack([i + 1, j + 1, k]),
                np.column_stack([i + 1, j + 1, k + 1]),
                np.column_stack([i + 1, j, k + 1]),
                c_col,
            )
        )
    m_x = np.argwhere(~occ[:-1, :, :] & occ[1:, :, :])
    if len(m_x):
        i, j, k = m_x[:, 0] + 1, m_x[:, 1], m_x[:, 2]
        c_col = v_colors[cell_id_grid[i, j, k]]
        quad_corners.append(
            (
                np.column_stack([i, j, k]),
                np.column_stack([i, j, k + 1]),
                np.column_stack([i, j + 1, k + 1]),
                np.column_stack([i, j + 1, k]),
                c_col,
            )
        )

    # +Y / -Y faces
    p_y = np.argwhere(occ[:, :-1, :] & ~occ[:, 1:, :])
    if len(p_y):
        i, j, k = p_y[:, 0], p_y[:, 1], p_y[:, 2]
        c_col = v_colors[cell_id_grid[i, j, k]]
        quad_corners.append(
            (
                np.column_stack([i, j + 1, k]),
                np.column_stack([i, j + 1, k + 1]),
                np.column_stack([i + 1, j + 1, k + 1]),
                np.column_stack([i + 1, j + 1, k]),
                c_col,
            )
        )
    m_y = np.argwhere(~occ[:, :-1, :] & occ[:, 1:, :])
    if len(m_y):
        i, j, k = m_y[:, 0], m_y[:, 1] + 1, m_y[:, 2]
        c_col = v_colors[cell_id_grid[i, j, k]]
        quad_corners.append(
            (
                np.column_stack([i, j, k]),
                np.column_stack([i + 1, j, k]),
                np.column_stack([i + 1, j, k + 1]),
                np.column_stack([i, j, k + 1]),
                c_col,
            )
        )

    # +Z / -Z faces
    p_z = np.argwhere(occ[:, :, :-1] & ~occ[:, :, 1:])
    if len(p_z):
        i, j, k = p_z[:, 0], p_z[:, 1], p_z[:, 2]
        c_col = v_colors[cell_id_grid[i, j, k]]
        quad_corners.append(
            (
                np.column_stack([i, j, k + 1]),
                np.column_stack([i + 1, j, k + 1]),
                np.column_stack([i + 1, j + 1, k + 1]),
                np.column_stack([i, j + 1, k + 1]),
                c_col,
            )
        )
    m_z = np.argwhere(~occ[:, :, :-1] & occ[:, :, 1:])
    if len(m_z):
        i, j, k = m_z[:, 0], m_z[:, 1], m_z[:, 2] + 1
        c_col = v_colors[cell_id_grid[i, j, k]]
        quad_corners.append(
            (
                np.column_stack([i, j, k]),
                np.column_stack([i, j + 1, k]),
                np.column_stack([i + 1, j + 1, k]),
                np.column_stack([i + 1, j, k]),
                c_col,
            )
        )

    if not quad_corners:
        raise ValueError("No surface boundary faces found in Gaussian density grid.")

    all_c0 = np.vstack([q[0] for q in quad_corners])
    all_c1 = np.vstack([q[1] for q in quad_corners])
    all_c2 = np.vstack([q[2] for q in quad_corners])
    all_c3 = np.vstack([q[3] for q in quad_corners])
    all_qcols = np.vstack([q[4] for q in quad_corners])

    num_quads = len(all_c0)
    stacked_corners = np.vstack([all_c0, all_c1, all_c2, all_c3])
    stride = res + 2
    flat_keys = (
        stacked_corners[:, 0].astype(np.int64) * (stride * stride)
        + stacked_corners[:, 1].astype(np.int64) * stride
        + stacked_corners[:, 2].astype(np.int64)
    )
    unique_keys, unique_idx, inv = np.unique(flat_keys, return_index=True, return_inverse=True)
    unique_coords = stacked_corners[unique_idx].astype(np.float32) - 0.5
    final_verts = bmin + (unique_coords / float(res - 1)) * span

    # Accumulate vertex colors from adjacent quads
    final_cols = np.zeros((len(unique_keys), 3), dtype=np.float32)
    col_counts = np.zeros((len(unique_keys), 1), dtype=np.float32)
    repeated_cols = np.vstack([all_qcols, all_qcols, all_qcols, all_qcols])
    np.add.at(final_cols, inv, repeated_cols)
    np.add.at(col_counts[:, 0], inv, 1.0)
    final_cols = np.clip(final_cols / np.maximum(col_counts, 1.0), 0.0, 1.0)

    v0 = inv[0:num_quads]
    v1 = inv[num_quads : 2 * num_quads]
    v2 = inv[2 * num_quads : 3 * num_quads]
    v3 = inv[3 * num_quads : 4 * num_quads]
    tris_a = np.column_stack([v0, v1, v2])
    tris_b = np.column_stack([v0, v2, v3])
    final_faces = np.vstack([tris_a, tris_b]).astype(np.int32)

    return final_verts.astype(np.float32), final_faces, final_cols.astype(np.float32)


def convert_gaussian_to_mesh(
    gsplat_data: dict[str, Any],
    *,
    method: str = "auto",
    opacity_threshold: float = 0.15,
    grid_resolution: int = 128,
    target_faces: int = 50000,
    smoothing_iterations: int = 3,
) -> dict[str, Any]:
    """
    Convert parsed 3D Gaussian Splat data into a watertight/smoothed polygon mesh
    with vertex colors and normals.
    """
    positions = np.asarray(gsplat_data["positions"], dtype=np.float32)
    colors = np.asarray(gsplat_data["colors"], dtype=np.float32)
    opacities = np.asarray(gsplat_data["opacities"], dtype=np.float32)
    raw_scales = gsplat_data.get("scales")
    if raw_scales is not None:
        scales = np.asarray(raw_scales, dtype=np.float32)
    else:
        scales = np.full((len(positions), 3), 0.01, dtype=np.float32)

    valid = np.isfinite(positions).all(axis=-1) & (opacities >= float(opacity_threshold))
    if np.count_nonzero(valid) < 32:
        # Relax opacity threshold if too few points survive
        valid = np.isfinite(positions).all(axis=-1)

    pos = positions[valid]
    col = colors[valid]
    op = opacities[valid]
    sc = scales[valid]

    if len(pos) < 4:
        raise ValueError("Not enough valid Gaussians to reconstruct a 3D mesh.")

    # Optional Open3D Screened Poisson / Ball Pivoting path
    if method in ("auto", "open3d_poisson", "open3d_ball_pivoting"):
        try:
            import open3d as o3d  # type: ignore[import-not-found]

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pos.astype(np.float64))
            pcd.colors = o3d.utility.Vector3dVector(col.astype(np.float64))
            pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
            pcd.orient_normals_consistent_tangent_plane(30)

            if method == "open3d_ball_pivoting":
                distances = pcd.compute_nearest_neighbor_distance()
                avg_dist = float(np.mean(distances)) if len(distances) else 0.02
                radii = [avg_dist * 1.2, avg_dist * 2.4]
                mesh_o3d = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
                    pcd, o3d.utility.DoubleVector(radii)
                )
            else:
                depth = max(6, min(10, int(round(math.log2(max(grid_resolution, 64))))))
                mesh_o3d, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
                dens_arr = np.asarray(densities)
                if len(dens_arr):
                    mesh_o3d.remove_vertices_by_mask(dens_arr < np.quantile(dens_arr, 0.04))

            if smoothing_iterations > 0:
                mesh_o3d = mesh_o3d.filter_smooth_taubin(number_of_iterations=int(smoothing_iterations))
            if target_faces > 0 and len(mesh_o3d.triangles) > target_faces:
                mesh_o3d = mesh_o3d.simplify_quadric_decimation(target_number_of_triangles=int(target_faces))
            mesh_o3d.compute_vertex_normals()

            v_out = np.asarray(mesh_o3d.vertices, dtype=np.float32)
            f_out = np.asarray(mesh_o3d.triangles, dtype=np.int32)
            c_out = (
                np.asarray(mesh_o3d.vertex_colors, dtype=np.float32)
                if mesh_o3d.has_vertex_colors()
                else np.full((len(v_out), 3), 0.75, dtype=np.float32)
            )
            n_out = np.asarray(mesh_o3d.vertex_normals, dtype=np.float32)
            if len(v_out) > 0 and len(f_out) > 0:
                return {
                    "vertices": v_out,
                    "faces": f_out,
                    "vertex_colors": np.clip(c_out, 0.0, 1.0),
                    "normals": n_out,
                    "method_used": "open3d_ball_pivoting" if method == "open3d_ball_pivoting" else "open3d_poisson",
                }
        except Exception:
            if method in ("open3d_poisson", "open3d_ball_pivoting"):
                # Fall through gracefully to built-in density grid extractor so workflows never crash
                pass

    initial_iso = max(0.08, float(opacity_threshold) * 0.8)
    verts = np.zeros((0, 3), dtype=np.float32)
    faces = np.zeros((0, 3), dtype=np.int32)
    v_cols = np.zeros((0, 3), dtype=np.float32)
    extract_err: Exception | None = None
    try:
        verts, faces, v_cols = _extract_surface_from_gaussian_grid(
            pos,
            col,
            op,
            sc,
            grid_resolution=grid_resolution,
            iso_level=initial_iso,
        )
    except ValueError as exc:
        extract_err = exc

    if len(verts) == 0 or len(faces) == 0:
        retry_opacity = max(0.01, float(opacity_threshold) * 0.5)
        retry_valid = np.isfinite(positions).all(axis=-1) & (opacities >= retry_opacity)
        if np.count_nonzero(retry_valid) < 32:
            retry_valid = np.isfinite(positions).all(axis=-1)
        retry_pos = positions[retry_valid]
        retry_col = colors[retry_valid]
        retry_op = opacities[retry_valid]
        retry_sc = scales[retry_valid]
        retry_iso = max(0.02, min(initial_iso * 0.5, retry_opacity * 0.8))
        try:
            verts, faces, v_cols = _extract_surface_from_gaussian_grid(
                retry_pos,
                retry_col,
                retry_op,
                retry_sc,
                grid_resolution=grid_resolution,
                iso_level=retry_iso,
            )
            extract_err = None
        except ValueError as exc:
            extract_err = exc

    if len(verts) == 0 or len(faces) == 0:
        detail = f" ({extract_err})" if extract_err is not None else ""
        raise Ziggart3DError(
            f"Gaussian-to-mesh surface extraction produced empty geometry "
            f"(vertices={len(verts)}, faces={len(faces)}) at opacity_threshold={float(opacity_threshold):.3f}{detail}."
        )

    if smoothing_iterations > 0:
        verts = laplacian_smooth_mesh(verts, faces, iterations=int(smoothing_iterations))
    if target_faces > 0 and len(faces) > target_faces:
        verts, faces, v_cols = decimate_mesh_vertex_clustering(verts, faces, v_cols, int(target_faces))
    if len(verts) == 0 or len(faces) == 0:
        raise Ziggart3DError(
            f"Gaussian-to-mesh post-processing produced empty geometry "
            f"(vertices={len(verts)}, faces={len(faces)})."
        )
    normals = compute_vertex_normals(verts, faces)

    return {
        "vertices": verts,
        "faces": faces,
        "vertex_colors": v_cols,
        "normals": normals,
        "method_used": "gaussian_density_surface",
    }


# ---------------------------------------------------------------------------
# Fast Vectorized Software Renderer for Gaussian Splats & 3D Meshes
# ---------------------------------------------------------------------------


_DISK_OFFSETS: dict[int, tuple[tuple[int, int], ...]] = {
    r: tuple(
        (dx, dy)
        for dy in range(-r, r + 1)
        for dx in range(-r, r + 1)
        if dx * dx + dy * dy <= r * r
    )
    for r in range(1, 5)
}


_NVDIFFRAST_CTX_CACHE: dict[int, Any] = {}
_NVDIFFRAST_CTX_LOCK = threading.Lock()


def _get_nvdiffrast_context(dr_mod: Any, dev: Any) -> Any:
    """Return a cached `dr.RasterizeCudaContext` per CUDA device index."""
    dev_idx = dev.index if getattr(dev, "index", None) is not None else torch.cuda.current_device()
    with _NVDIFFRAST_CTX_LOCK:
        ctx = _NVDIFFRAST_CTX_CACHE.get(dev_idx)
        if ctx is None:
            ctx = dr_mod.RasterizeCudaContext(device=dev)
            _NVDIFFRAST_CTX_CACHE[dev_idx] = ctx
        return ctx


def _iter_area_bounded_chunks(
    sel: Any,
    dh: Any,
    dw: Any,
    base_chunk_size: int,
    max_area: int = 4_000_000,
) -> Any:
    """Yield `(chunk_indices, bh, bw)` slices bounded by `len(chunk) * bh * bw <= max_area`."""
    n_sel = int(sel.numel())
    start = 0
    while start < n_sel:
        end = min(n_sel, start + base_chunk_size)
        chunk = sel[start:end]
        bh = int(dh[chunk].max().item())
        bw = int(dw[chunk].max().item())
        max_tris = max(1, max_area // max(1, bh * bw))
        if (end - start) > max_tris:
            end = start + max_tris
            chunk = sel[start:end]
            bh = int(dh[chunk].max().item())
            bw = int(dw[chunk].max().item())
        start = end
        yield chunk, bh, bw


def _gpu_rasterize_mesh_view(
    *,
    cam_pts: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    z: np.ndarray,
    tris: np.ndarray,
    shaded_cols: np.ndarray,
    res: int,
    bg_color: tuple[float, float, float],
    focal: float = 1.65,
) -> tuple[np.ndarray, np.ndarray]:
    """
    GPU-accelerated triangle rasterizer for `render_3d_view`.
    Uses `nvdiffrast.torch` when available, otherwise runs a vectorized CUDA PyTorch
    triangle rasterizer using deterministic `scatter_reduce("amin")` on packed int64 keys.
    """
    assert torch is not None
    dev = torch.device("cuda", torch.cuda.current_device())

    # 1. Optional nvdiffrast fast path
    try:
        import nvdiffrast.torch as dr  # type: ignore[import-not-found]

        cam_t = torch.as_tensor(cam_pts, dtype=torch.float32, device=dev)
        z_t = torch.as_tensor(z, dtype=torch.float32, device=dev).clamp(min=0.2)
        tri_t = torch.as_tensor(tris, dtype=torch.int32, device=dev).contiguous()
        col_t = torch.as_tensor(shaded_cols, dtype=torch.float32, device=dev).contiguous()

        x_clip = cam_t[:, 0] * float(focal)
        y_clip = -cam_t[:, 1] * float(focal)
        # Map z in [0.2, 5.0] monotonically into clip z in [-w, +w]
        z_ndc = ((z_t - 0.2) / 4.8) * 1.8 - 0.9
        z_clip = z_ndc * z_t
        pos_clip = torch.stack([x_clip, y_clip, z_clip, z_t], dim=-1).unsqueeze(0).contiguous()

        glctx = _get_nvdiffrast_context(dr, dev)
        rast_out, _ = dr.rasterize(glctx, pos_clip, tri_t, resolution=[res, res])
        interp_col, _ = dr.interpolate(col_t.unsqueeze(0), rast_out, tri_t)
        fg_mask = (rast_out[0, ..., 3] > 0).float()
        bg_t = torch.tensor(bg_color, dtype=torch.float32, device=dev).view(1, 1, 3)
        out_rgb = interp_col[0] * fg_mask.unsqueeze(-1) + bg_t * (1.0 - fg_mask.unsqueeze(-1))
        return (
            np.clip(out_rgb.detach().cpu().numpy().astype(np.float32), 0.0, 1.0),
            np.clip(fg_mask.detach().cpu().numpy().astype(np.float32), 0.0, 1.0),
        )
    except Exception:
        pass

    # 2. Vectorized CUDA PyTorch triangle rasterizer with deterministic scatter_reduce("amin")
    sx = torch.as_tensor(px, dtype=torch.float32, device=dev)
    sy = torch.as_tensor(py, dtype=torch.float32, device=dev)
    sz = torch.as_tensor(z, dtype=torch.float32, device=dev).clamp(min=0.2)
    tri_t = torch.as_tensor(tris, dtype=torch.long, device=dev)
    col_t = torch.as_tensor(shaded_cols, dtype=torch.float32, device=dev)

    bg_t = torch.tensor(bg_color, dtype=torch.float32, device=dev)
    img_flat = bg_t.view(1, 3).expand(res * res, 3).clone()
    mask_flat = torch.zeros((res * res,), dtype=torch.float32, device=dev)

    num_faces = int(tri_t.shape[0])
    if num_faces == 0:
        return img_flat.view(res, res, 3).cpu().numpy(), mask_flat.view(res, res).cpu().numpy()

    tx = sx[tri_t]  # (F, 3)
    ty = sy[tri_t]  # (F, 3)
    tz = sz[tri_t]  # (F, 3)
    tc = col_t[tri_t]  # (F, 3, 3)

    x_min_f = tx.min(dim=1).values
    x_max_f = tx.max(dim=1).values
    y_min_f = ty.min(dim=1).values
    y_max_f = ty.max(dim=1).values

    x0, x1, x2 = tx[:, 0], tx[:, 1], tx[:, 2]
    y0, y1, y2 = ty[:, 0], ty[:, 1], ty[:, 2]
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)

    on_screen = (
        (x_max_f >= 0.0)
        & (x_min_f <= float(res - 1))
        & (y_max_f >= 0.0)
        & (y_min_f <= float(res - 1))
        & (denom.abs() > 1e-8)
    )
    if not on_screen.any():
        return img_flat.view(res, res, 3).cpu().numpy(), mask_flat.view(res, res).cpu().numpy()

    valid_ids = torch.nonzero(on_screen, as_tuple=False).squeeze(-1)
    c_min = torch.floor(x_min_f[valid_ids]).long().clamp(0, res - 1)
    c_max = torch.ceil(x_max_f[valid_ids]).long().clamp(0, res - 1)
    r_min = torch.floor(y_min_f[valid_ids]).long().clamp(0, res - 1)
    r_max = torch.ceil(y_max_f[valid_ids]).long().clamp(0, res - 1)

    dh = (r_max - r_min + 1).clamp(min=1)
    dw = (c_max - c_min + 1).clamp(min=1)
    span = torch.maximum(dh, dw)

    max_i64 = torch.iinfo(torch.int64).max
    best_depth_bits = torch.full((res * res,), max_i64, dtype=torch.int64, device=dev)
    chunk_best = torch.empty((res * res,), dtype=torch.int64, device=dev)

    buckets = [
        (1, 16, 4096),
        (17, 64, 512),
        (65, res + 1, 32),
    ]
    for lo, hi, chunk_size in buckets:
        sel = torch.nonzero((span >= lo) & (span <= hi), as_tuple=False).squeeze(-1)
        if sel.numel() == 0:
            continue
        for b_idx, bh, bw in _iter_area_bounded_chunks(sel, dh, dw, chunk_size):
            t_ids = valid_ids[b_idx]

            dr = torch.arange(bh, device=dev, dtype=torch.long)[None, :, None]
            dc = torch.arange(bw, device=dev, dtype=torch.long)[None, None, :]
            rows = (r_min[b_idx, None, None] + dr).expand(-1, bh, bw)
            cols = (c_min[b_idx, None, None] + dc).expand(-1, bh, bw)
            in_box = (rows <= r_max[b_idx, None, None]) & (cols <= c_max[b_idx, None, None])

            px_g = cols.float()
            py_g = rows.float()

            tx0, tx1, tx2 = x0[t_ids, None, None], x1[t_ids, None, None], x2[t_ids, None, None]
            ty0, ty1, ty2 = y0[t_ids, None, None], y1[t_ids, None, None], y2[t_ids, None, None]
            den = denom[t_ids, None, None]

            b0 = ((ty1 - ty2) * (px_g - tx2) + (tx2 - tx1) * (py_g - ty2)) / den
            b1 = ((ty2 - ty0) * (px_g - tx2) + (tx0 - tx2) * (py_g - ty2)) / den
            b2 = 1.0 - b0 - b1

            inside = in_box & (b0 >= -1e-4) & (b1 >= -1e-4) & (b2 >= -1e-4)
            if not inside.any():
                continue

            tri_local, rr, cc = torch.nonzero(inside, as_tuple=True)
            b0_h = b0[tri_local, rr, cc].clamp(min=0.0)
            b1_h = b1[tri_local, rr, cc].clamp(min=0.0)
            b2_h = b2[tri_local, rr, cc].clamp(min=0.0)

            r_hit = rows[tri_local, rr, cc]
            c_hit = cols[tri_local, rr, cc]
            flat_pix = r_hit * res + c_hit

            tz_hit = tz[t_ids[tri_local]]
            # Perspective-correct depth & color interpolation
            inv_z0 = b0_h / tz_hit[:, 0]
            inv_z1 = b1_h / tz_hit[:, 1]
            inv_z2 = b2_h / tz_hit[:, 2]
            inv_z_sum = (inv_z0 + inv_z1 + inv_z2).clamp(min=1e-8)
            d_hit = 1.0 / inv_z_sum

            # Positive IEEE-754 float32 bit pattern has bit 31 == 0 and preserves monotonic order
            d_bits = d_hit.clamp(min=0.0).view(torch.int32).to(torch.int64)
            closer = d_bits < best_depth_bits[flat_pix]
            if not closer.any():
                continue

            fp_c = flat_pix[closer]
            db_c = d_bits[closer]
            tl_c = tri_local[closer]
            iz0_c = inv_z0[closer] / inv_z_sum[closer]
            iz1_c = inv_z1[closer] / inv_z_sum[closer]
            iz2_c = inv_z2[closer] / inv_z_sum[closer]
            tc_hit = tc[t_ids[tl_c]]  # (K, 3, 3)
            col_c = (
                tc_hit[:, 0, :] * iz0_c.unsqueeze(-1)
                + tc_hit[:, 1, :] * iz1_c.unsqueeze(-1)
                + tc_hit[:, 2, :] * iz2_c.unsqueeze(-1)
            )

            local_idx = torch.arange(fp_c.numel(), device=dev, dtype=torch.int64)
            keys = (db_c << 32) | local_idx
            chunk_best.fill_(max_i64)
            chunk_best.scatter_reduce_(0, fp_c, keys, reduce="amin", include_self=True)

            won = chunk_best < max_i64
            if won.any():
                win_pix = torch.nonzero(won, as_tuple=False).squeeze(-1)
                win_keys = chunk_best[win_pix]
                win_idx = win_keys & 0xFFFFFFFF
                best_depth_bits[win_pix] = win_keys >> 32
                img_flat[win_pix] = col_c[win_idx]
                mask_flat[win_pix] = 1.0

    rgb_np = np.clip(img_flat.view(res, res, 3).detach().cpu().numpy().astype(np.float32), 0.0, 1.0)
    mask_np = np.clip(mask_flat.view(res, res).detach().cpu().numpy().astype(np.float32), 0.0, 1.0)
    return rgb_np, mask_np


def _gsplat_rasterize_view(
    *,
    centered: np.ndarray,
    cols: np.ndarray,
    opacities: np.ndarray,
    rot_mat: np.ndarray,
    res: int,
    bg_color: tuple[float, float, float],
    rad: int,
    scales: np.ndarray | None = None,
    rotations: np.ndarray | None = None,
    norm_scale: float = 1.0,
    cam_dist: float = 2.4,
    focal: float = 1.65,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Optional CUDA Gaussian splat rendering via `gsplat` when installed."""
    if torch is None or not torch.cuda.is_available():
        return None
    try:
        import gsplat  # type: ignore[import-not-found]
    except Exception:
        return None

    try:
        dev = torch.device("cuda", torch.cuda.current_device())
        n_pts = len(centered)
        means = torch.as_tensor(centered, dtype=torch.float32, device=dev)
        if rotations is not None and len(rotations) == n_pts:
            quats = torch.as_tensor(rotations, dtype=torch.float32, device=dev)
            quats = quats / quats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        else:
            quats = torch.zeros((n_pts, 4), dtype=torch.float32, device=dev)
            quats[:, 0] = 1.0
        if scales is not None and len(scales) == n_pts:
            scales_t = (torch.as_tensor(scales, dtype=torch.float32, device=dev) * float(norm_scale)).clamp(
                min=1e-4, max=0.5
            )
        else:
            scale_val = max(0.002, (float(rad) / float(res)) * 1.4)
            scales_t = torch.full((n_pts, 3), scale_val, dtype=torch.float32, device=dev)
        ops = torch.as_tensor(opacities, dtype=torch.float32, device=dev).clamp(0.0, 1.0)
        rgbs = torch.as_tensor(cols, dtype=torch.float32, device=dev).clamp(0.0, 1.0)

        viewmat = np.eye(4, dtype=np.float32)
        viewmat[0, :3] = rot_mat[0]
        viewmat[1, :3] = -rot_mat[1]
        viewmat[2, :3] = -rot_mat[2]
        viewmat[2, 3] = float(cam_dist)
        viewmats = torch.as_tensor(viewmat, dtype=torch.float32, device=dev).unsqueeze(0)

        f_px = 0.5 * float(focal) * float(res - 1)
        c_px = 0.5 * float(res - 1)
        k_mat = np.array([[f_px, 0.0, c_px], [0.0, f_px, c_px], [0.0, 0.0, 1.0]], dtype=np.float32)
        ks = torch.as_tensor(k_mat, dtype=torch.float32, device=dev).unsqueeze(0)
        bg_t = torch.tensor(bg_color, dtype=torch.float32, device=dev).unsqueeze(0)

        renders, alphas, _ = gsplat.rasterization(
            means=means,
            quats=quats,
            scales=scales_t,
            opacities=ops,
            colors=rgbs,
            viewmats=viewmats,
            Ks=ks,
            width=res,
            height=res,
            backgrounds=bg_t,
        )
        rgb_np = np.clip(renders[0, ..., :3].detach().cpu().numpy().astype(np.float32), 0.0, 1.0)
        alpha_np = np.clip(alphas[0, ..., 0].detach().cpu().numpy().astype(np.float32), 0.0, 1.0)
        return rgb_np, alpha_np
    except Exception:
        return None


def _render_gaussians_gpu(
    *,
    px: np.ndarray,
    py: np.ndarray,
    z: np.ndarray,
    cols: np.ndarray,
    opacities: np.ndarray,
    res: int,
    bg_color: tuple[float, float, float],
    rad: int,
    scales: np.ndarray | None = None,
    norm_scale: float = 1.0,
    focal: float = 1.65,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fast vectorized PyTorch GPU (or CPU tensor) projected-splat depth-sorted alpha compositor.
    Supports projected splat radius from `scales` when present and front-to-back GPU
    `torch.argsort` sorting without large CPU NumPy sorts.
    """
    assert torch is not None
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    bg_t = torch.tensor(bg_color, dtype=torch.float32, device=dev)
    ops_t = torch.as_tensor(opacities, dtype=torch.float32, device=dev).clamp(0.0, 1.0)
    px_t = torch.as_tensor(px, dtype=torch.float32, device=dev)
    py_t = torch.as_tensor(py, dtype=torch.float32, device=dev)
    z_t = torch.as_tensor(z, dtype=torch.float32, device=dev).clamp(min=0.2)
    cols_t = torch.as_tensor(cols, dtype=torch.float32, device=dev).clamp(0.0, 1.0)

    keep = (
        (ops_t >= 0.08)
        & (px_t >= -4.0)
        & (px_t <= float(res + 3))
        & (py_t >= -4.0)
        & (py_t <= float(res + 3))
    )
    if not keep.any():
        img_empty = bg_t.view(1, 1, 3).expand(res, res, 3).cpu().numpy().astype(np.float32)
        mask_empty = np.zeros((res, res), dtype=np.float32)
        return img_empty, mask_empty

    px_k = px_t[keep]
    py_k = py_t[keep]
    z_k = z_t[keep]
    cols_k = cols_t[keep]
    ops_k = ops_t[keep]

    if scales is not None and len(scales) == len(px):
        sc_t = torch.as_tensor(scales, dtype=torch.float32, device=dev)[keep]
        if sc_t.ndim == 2:
            sc_mean = sc_t.mean(dim=-1)
        else:
            sc_mean = sc_t
        world_r = (sc_mean * float(norm_scale)).clamp(min=1e-5, max=0.5)
        r_proj = (world_r * 0.5 * float(focal) * float(res - 1) / z_k).clamp(min=0.85, max=4.0)
        r_int = torch.round(r_proj).long().clamp(1, 4)
        sigma_k = (r_proj * 0.6).clamp(min=0.6)
    else:
        r_int = torch.full((px_k.numel(),), max(1, min(4, int(rad))), dtype=torch.long, device=dev)
        sigma_k = torch.full((px_k.numel(),), max(0.65, 0.65 * float(rad)), dtype=torch.float32, device=dev)

    # Sort front-to-back on GPU (nearest splats first)
    order = torch.argsort(z_k, descending=False)
    ix = torch.round(px_k[order]).long()
    iy = torch.round(py_k[order]).long()
    s_cols = cols_k[order]
    s_ops = ops_k[order]
    s_r = r_int[order]
    s_sigma = sigma_k[order]

    rgb_flat = torch.zeros((res * res, 3), dtype=torch.float32, device=dev)
    T_flat = torch.ones((res * res,), dtype=torch.float32, device=dev)

    offset_tensors: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for r_val in (1, 2, 3, 4):
        offs = _DISK_OFFSETS[r_val]
        dx_t = torch.tensor([o[0] for o in offs], dtype=torch.long, device=dev)
        dy_t = torch.tensor([o[1] for o in offs], dtype=torch.long, device=dev)
        d2_t = (dx_t * dx_t + dy_t * dy_t).float()
        offset_tensors[r_val] = (dx_t, dy_t, d2_t)

    n_splats = int(ix.numel())
    chunk_size = 32768
    max_layers = 32

    for start in range(0, n_splats, chunk_size):
        end = min(n_splats, start + chunk_size)
        c_ix = ix[start:end]
        c_iy = iy[start:end]
        c_cols = s_cols[start:end]
        c_ops = s_ops[start:end]
        c_r = s_r[start:end]
        c_sig = s_sigma[start:end]
        c_ranks = torch.arange(end - start, dtype=torch.long, device=dev)

        fp_parts: list[torch.Tensor] = []
        rank_parts: list[torch.Tensor] = []
        col_parts: list[torch.Tensor] = []
        alpha_parts: list[torch.Tensor] = []

        for r_val in (1, 2, 3, 4):
            sel = torch.nonzero(c_r == r_val, as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            dx_t, dy_t, d2_t = offset_tensors[r_val]
            n_off = dx_t.numel()
            nx = c_ix[sel, None] + dx_t[None, :]
            ny = c_iy[sel, None] + dy_t[None, :]
            in_bounds = (nx >= 0) & (nx < res) & (ny >= 0) & (ny < res)
            if not in_bounds.any():
                continue

            sig_b = c_sig[sel, None]
            falloff = torch.exp(-0.5 * d2_t[None, :] / (sig_b * sig_b))
            a_b = (c_ops[sel, None] * falloff).clamp(0.0, 1.0)
            col_b = c_cols[sel, None, :].expand(-1, n_off, -1)
            rk_b = c_ranks[sel, None].expand(-1, n_off)
            fp_b = ny.clamp(0, res - 1) * res + nx.clamp(0, res - 1)

            fp_parts.append(fp_b[in_bounds])
            rank_parts.append(rk_b[in_bounds])
            col_parts.append(col_b[in_bounds])
            alpha_parts.append(a_b[in_bounds])

        if not fp_parts:
            continue

        fp_all = torch.cat(fp_parts, dim=0)
        rk_all = torch.cat(rank_parts, dim=0)
        col_all = torch.cat(col_parts, dim=0)
        alpha_all = torch.cat(alpha_parts, dim=0)

        keys = (fp_all << 20) | rk_all
        p_order = torch.argsort(keys)
        fp_s = fp_all[p_order]
        col_s = col_all[p_order]
        alpha_s = alpha_all[p_order]

        is_new = torch.ones_like(fp_s, dtype=torch.bool)
        if fp_s.numel() > 1:
            is_new[1:] = fp_s[1:] != fp_s[:-1]
        group_starts = torch.nonzero(is_new, as_tuple=False).squeeze(-1)
        group_ends = torch.empty_like(group_starts)
        if group_starts.numel() > 1:
            group_ends[:-1] = group_starts[1:]
        group_ends[-1] = fp_s.numel()
        counts = (group_ends - group_starts).clamp(max=max_layers)

        active_starts = group_starts
        active_rem = counts
        while active_starts.numel() > 0:
            pix = fp_s[active_starts]
            c = col_s[active_starts]
            a = alpha_s[active_starts]
            t_cur = T_flat[pix]
            rgb_flat[pix] += (t_cur * a).unsqueeze(-1) * c
            T_flat[pix] = t_cur * (1.0 - a)

            active_rem = active_rem - 1
            keep_a = active_rem > 0
            if not keep_a.any():
                break
            active_starts = active_starts[keep_a] + 1
            active_rem = active_rem[keep_a]

    rgb_flat += T_flat.unsqueeze(-1) * bg_t.view(1, 3)
    mask_flat = 1.0 - T_flat
    rgb_np = np.clip(rgb_flat.view(res, res, 3).detach().cpu().numpy().astype(np.float32), 0.0, 1.0)
    mask_np = np.clip(mask_flat.view(res, res).detach().cpu().numpy().astype(np.float32), 0.0, 1.0)
    return rgb_np, mask_np


def _render_gaussians_numpy_fallback(
    *,
    px: np.ndarray,
    py: np.ndarray,
    z: np.ndarray,
    cols: np.ndarray,
    raw_ops: np.ndarray,
    res: int,
    img: np.ndarray,
    mask: np.ndarray,
    offsets: tuple[tuple[int, int], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Pure NumPy fallback Gaussian compositor when PyTorch is unavailable."""
    keep = raw_ops >= 0.08
    sample_px = px[keep]
    sample_py = py[keep]
    sample_z = z[keep]
    sample_col = cols[keep]
    sample_op = raw_ops[keep]
    if len(sample_z) == 0:
        return img, mask

    order = np.argsort(-sample_z)
    ix = np.round(sample_px[order]).astype(np.int32)
    iy = np.round(sample_py[order]).astype(np.int32)
    scol = sample_col[order]
    sop = sample_op[order]

    valid = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
    ix, iy, scol, sop = ix[valid], iy[valid], scol[valid], sop[valid]
    if len(ix) == 0:
        return img, mask

    n_off = len(offsets)
    dx_arr = np.asarray([o[0] for o in offsets], dtype=np.int32)
    dy_arr = np.asarray([o[1] for o in offsets], dtype=np.int32)
    nx_all = np.clip(ix[:, None] + dx_arr[None, :], 0, res - 1).reshape(-1)
    ny_all = np.clip(iy[:, None] + dy_arr[None, :], 0, res - 1).reshape(-1)
    fp_all = (ny_all * res + nx_all).astype(np.int32)
    col_all = np.repeat(scol, n_off, axis=0)
    op_all = np.repeat(sop, n_off)

    p_order = np.argsort(fp_all, kind="stable")
    fp_s = fp_all[p_order]
    col_s = col_all[p_order]
    op_s = op_all[p_order]

    is_new = np.empty(len(fp_s), dtype=bool)
    is_new[0] = True
    is_new[1:] = fp_s[1:] != fp_s[:-1]
    group_starts = np.flatnonzero(is_new)
    group_ends = np.empty_like(group_starts)
    group_ends[:-1] = group_starts[1:]
    group_ends[-1] = len(fp_s)
    counts = group_ends - group_starts

    max_layers = 48
    over = counts > max_layers
    if np.any(over):
        group_starts[over] += counts[over] - max_layers
        counts[over] = max_layers

    img_flat = img.reshape(-1, 3)
    mask_flat = mask.reshape(-1)
    active_starts = group_starts
    active_rem = counts
    while len(active_starts) > 0:
        pix = fp_s[active_starts]
        c = col_s[active_starts]
        a = op_s[active_starts, None]
        img_flat[pix] = c * a + img_flat[pix] * (1.0 - a)
        mask_flat[pix] = a[:, 0] + mask_flat[pix] * (1.0 - a[:, 0])
        active_rem = active_rem - 1
        keep_a = active_rem > 0
        if not np.any(keep_a):
            break
        active_starts = active_starts[keep_a] + 1
        active_rem = active_rem[keep_a]

    return np.clip(img, 0.0, 1.0), np.clip(mask, 0.0, 1.0)


def render_3d_view(
    *,
    positions: np.ndarray,
    colors: np.ndarray,
    faces: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    opacities: np.ndarray | None = None,
    scales: np.ndarray | None = None,
    rotations: np.ndarray | None = None,
    azimuth_deg: float = 30.0,
    elevation_deg: float = 20.0,
    resolution: int = 512,
    bg_color: tuple[float, float, float] = (0.12, 0.13, 0.16),
    point_radius: int = 2,
    unlit: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Render a single (H, W, 3) RGB image and (H, W) alpha mask from either a 3D point/Gaussian
    cloud or a triangle mesh at the specified camera azimuth and elevation.
    """
    res = max(64, min(2048, int(resolution)))
    img = np.full((res, res, 3), bg_color, dtype=np.float32)
    mask = np.zeros((res, res), dtype=np.float32)

    pts = np.asarray(positions, dtype=np.float32)
    if len(pts) == 0:
        return img, mask

    cols = np.clip(np.asarray(colors, dtype=np.float32)[:, :3], 0.0, 1.0)

    # Center and normalize coordinates into [-0.80, 0.80]
    center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    centered = pts - center
    max_extent = float(np.max(np.linalg.norm(centered, axis=-1)))
    norm_scale = (0.80 / max_extent) if max_extent > 1e-6 else 1.0
    if max_extent > 1e-6:
        centered = centered * norm_scale

    az = math.radians(float(azimuth_deg))
    el = math.radians(float(elevation_deg))
    cos_a, sin_a = math.cos(az), math.sin(az)
    cos_e, sin_e = math.cos(el), math.sin(el)

    rot_y = np.array(
        [
            [cos_a, 0.0, sin_a],
            [0.0, 1.0, 0.0],
            [-sin_a, 0.0, cos_a],
        ],
        dtype=np.float32,
    )
    rot_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cos_e, -sin_e],
            [0.0, sin_e, cos_e],
        ],
        dtype=np.float32,
    )
    rot_mat = rot_x @ rot_y
    cam_pts = centered @ rot_mat.T

    # Simple perspective projection
    cam_dist = 2.4
    z = cam_dist - cam_pts[:, 2]
    z = np.maximum(z, 0.2)
    focal = 1.65
    px = ((cam_pts[:, 0] * focal / z) * 0.5 + 0.5) * (res - 1)
    py = ((-cam_pts[:, 1] * focal / z) * 0.5 + 0.5) * (res - 1)
    rad = max(1, min(4, int(point_radius)))
    offsets = _DISK_OFFSETS[rad]

    if faces is not None and len(faces) > 0:
        tris = np.asarray(faces, dtype=np.int32)
        if unlit:
            shaded_cols = cols
        else:
            if normals is None or len(normals) != len(pts):
                normals = compute_vertex_normals(centered, tris)
            rot_normals = normals @ rot_mat.T
            light_dir = np.array([0.45, 0.65, 0.61], dtype=np.float32)
            light_dir /= np.linalg.norm(light_dir)
            ndotl = np.clip(rot_normals @ light_dir, 0.0, 1.0)
            shade = 0.32 + 0.68 * ndotl[:, None]
            shaded_cols = np.clip(cols * shade, 0.0, 1.0)

        if torch is not None and torch.cuda.is_available():
            try:
                return _gpu_rasterize_mesh_view(
                    cam_pts=cam_pts,
                    px=px,
                    py=py,
                    z=z,
                    tris=tris,
                    shaded_cols=shaded_cols,
                    res=res,
                    bg_color=bg_color,
                    focal=focal,
                )
            except Exception as exc:
                logger.debug("GPU mesh rasterizer failed, falling back to CPU: %s", exc)

        # CPU fallback: sample vertices, centroids, and edge midpoints
        v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
        sample_px = np.concatenate(
            [
                px,
                (px[v0] + px[v1] + px[v2]) / 3.0,
                0.5 * (px[v0] + px[v1]),
                0.5 * (px[v1] + px[v2]),
                0.5 * (px[v2] + px[v0]),
            ]
        )
        sample_py = np.concatenate(
            [
                py,
                (py[v0] + py[v1] + py[v2]) / 3.0,
                0.5 * (py[v0] + py[v1]),
                0.5 * (py[v1] + py[v2]),
                0.5 * (py[v2] + py[v0]),
            ]
        )
        sample_z = np.concatenate(
            [
                z,
                (z[v0] + z[v1] + z[v2]) / 3.0,
                0.5 * (z[v0] + z[v1]),
                0.5 * (z[v1] + z[v2]),
                0.5 * (z[v2] + z[v0]),
            ]
        )
        tri_col = (shaded_cols[v0] + shaded_cols[v1] + shaded_cols[v2]) / 3.0
        sample_col = np.vstack(
            [
                shaded_cols,
                tri_col,
                0.5 * (shaded_cols[v0] + shaded_cols[v1]),
                0.5 * (shaded_cols[v1] + shaded_cols[v2]),
                0.5 * (shaded_cols[v2] + shaded_cols[v0]),
            ]
        )

        # Single back-to-front sort + direct z-buffer disk stamping (no 9x concatenation / double argsort)
        order = np.argsort(-sample_z)
        ix = np.round(sample_px[order]).astype(np.int32)
        iy = np.round(sample_py[order]).astype(np.int32)
        scol = sample_col[order]
        sz = sample_z[order]

        valid = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
        ix, iy, scol, sz = ix[valid], iy[valid], scol[valid], sz[valid]

        zbuf = np.full((res, res), np.inf, dtype=np.float32)
        for dx, dy in offsets:
            nx = np.clip(ix + dx, 0, res - 1)
            ny = np.clip(iy + dy, 0, res - 1)
            closer = sz <= zbuf[ny, nx]
            if np.any(closer):
                cy, cx = ny[closer], nx[closer]
                zbuf[cy, cx] = sz[closer]
                img[cy, cx] = scol[closer]
                mask[cy, cx] = 1.0

        return np.clip(img, 0.0, 1.0), np.clip(mask, 0.0, 1.0)

    # Gaussian splat / point cloud path (faces is None)
    raw_ops = (
        np.clip(np.asarray(opacities, dtype=np.float32), 0.0, 1.0)
        if opacities is not None
        else np.ones(len(z), dtype=np.float32)
    )
    gsplat_out = _gsplat_rasterize_view(
        centered=centered,
        cols=cols,
        opacities=raw_ops,
        rot_mat=rot_mat,
        res=res,
        bg_color=bg_color,
        rad=rad,
        scales=scales,
        rotations=rotations,
        norm_scale=norm_scale,
        cam_dist=cam_dist,
        focal=focal,
    )
    if gsplat_out is not None:
        return gsplat_out

    if torch is not None:
        try:
            return _render_gaussians_gpu(
                px=px,
                py=py,
                z=z,
                cols=cols,
                opacities=raw_ops,
                res=res,
                bg_color=bg_color,
                rad=rad,
                scales=scales,
                norm_scale=norm_scale,
                focal=focal,
            )
        except Exception as exc:
            logger.debug("PyTorch Gaussian splat renderer failed, falling back to NumPy: %s", exc)

    return _render_gaussians_numpy_fallback(
        px=px,
        py=py,
        z=z,
        cols=cols,
        raw_ops=raw_ops,
        res=res,
        img=img,
        mask=mask,
        offsets=offsets,
    )


def render_4view_contact_sheet(
    *,
    positions: np.ndarray,
    colors: np.ndarray,
    faces: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    opacities: np.ndarray | None = None,
    scales: np.ndarray | None = None,
    rotations: np.ndarray | None = None,
    tile_resolution: int = 256,
) -> Any:
    """Render a 2x2 multi-angle preview contact sheet (Front, Right, Back, Iso) as a ComfyUI IMAGE tensor."""
    angles = [(0.0, 15.0), (90.0, 15.0), (180.0, 15.0), (35.0, 28.0)]
    tiles = []
    for az, el in angles:
        rgb, _ = render_3d_view(
            positions=positions,
            colors=colors,
            faces=faces,
            normals=normals,
            opacities=opacities,
            scales=scales,
            rotations=rotations,
            azimuth_deg=az,
            elevation_deg=el,
            resolution=tile_resolution,
        )
        tiles.append(rgb)
    top = np.concatenate([tiles[0], tiles[1]], axis=1)
    bottom = np.concatenate([tiles[2], tiles[3]], axis=1)
    grid = np.concatenate([top, bottom], axis=0)[None, ...]
    return numpy_batch_to_tensor(grid)


def load_mesh_file(mesh_path: str | Path) -> dict[str, Any]:
    """
    Load a 3D mesh file (.glb, .obj, .ply, or .vrm) into a canonical ZIGGART_MESH dict.
    Uses `avatar_nodes.load_vrm_or_glb_avatar` for `.vrm` (and as a fallback for `.glb`),
    and `trimesh.load` + `_extract_trimesh_arrays` for general meshes.
    """
    resolved = Path(os.path.expandvars(os.path.expanduser(str(mesh_path).strip()))).resolve()
    if not is_allowed_3d_model_path(resolved, allowed_suffixes=(".glb", ".gltf", ".ply", ".obj", ".vrm")):
        raise PermissionError(
            f"Access denied: 3D mesh path '{mesh_path}' is outside allowed ComfyUI directories."
        )
    if not resolved.is_file():
        raise FileNotFoundError(f"Mesh file not found: {resolved}")

    suffix = resolved.suffix.lower()
    if suffix == ".vrm":
        try:
            from . import avatar_nodes as _avatar_nodes  # type: ignore[import-not-found]
        except ImportError:
            import avatar_nodes as _avatar_nodes  # type: ignore[import-not-found]
        loaded_vrm = _avatar_nodes.load_vrm_or_glb_avatar(resolved)
        if isinstance(loaded_vrm, dict) and len(loaded_vrm.get("vertices", [])) > 0:
            return {
                "vertices": loaded_vrm["vertices"],
                "faces": loaded_vrm["faces"],
                "vertex_colors": loaded_vrm["vertex_colors"],
                "normals": loaded_vrm["normals"],
                "path": str(resolved),
            }

    try:
        import trimesh

        load_kwargs: dict[str, Any] = {"file_type": "glb"} if suffix == ".vrm" else {}
        loaded_mesh = trimesh.load(str(resolved), **load_kwargs)
        arrs = _extract_trimesh_arrays(loaded_mesh)
        if len(arrs.get("vertices", [])) > 0:
            arrs["path"] = str(resolved)
            return arrs
    except Exception as exc:
        if suffix not in (".vrm", ".glb"):
            raise Ziggart3DError(f"Failed to load mesh '{resolved}': {exc}") from exc

    if suffix in (".vrm", ".glb"):
        try:
            from . import avatar_nodes as _avatar_nodes  # type: ignore[import-not-found]
        except ImportError:
            import avatar_nodes as _avatar_nodes  # type: ignore[import-not-found]
        loaded_vrm = _avatar_nodes.load_vrm_or_glb_avatar(resolved)
        if isinstance(loaded_vrm, dict) and len(loaded_vrm.get("vertices", [])) > 0:
            return {
                "vertices": loaded_vrm["vertices"],
                "faces": loaded_vrm["faces"],
                "vertex_colors": loaded_vrm["vertex_colors"],
                "normals": loaded_vrm["normals"],
                "path": str(resolved),
            }

    raise Ziggart3DError(f"Failed to load mesh '{resolved}': no geometry found.")


def _extract_trimesh_arrays(mesh_obj: Any) -> dict[str, Any]:
    """Extract vertices, faces, vertex_colors, and normals from a trimesh.Trimesh or Scene object."""
    if hasattr(mesh_obj, "to_geometry"):
        # trimesh.Scene -> collapse into a single Trimesh geometry
        mesh_obj = mesh_obj.to_geometry()
    elif hasattr(mesh_obj, "dump"):
        mesh_obj = mesh_obj.dump(concatenate=True)

    verts = np.asarray(getattr(mesh_obj, "vertices", np.zeros((0, 3))), dtype=np.float32)
    faces = np.asarray(getattr(mesh_obj, "faces", np.zeros((0, 3))), dtype=np.int32)
    cols = None
    visual = getattr(mesh_obj, "visual", None)
    if visual is not None:
        try:
            if hasattr(visual, "to_color") and getattr(visual, "kind", None) == "texture":
                color_vis = visual.to_color()
                vc = np.asarray(color_vis.vertex_colors, dtype=np.float32)
            else:
                vc = np.asarray(visual.vertex_colors, dtype=np.float32)
            if vc.ndim == 2 and len(vc) == len(verts):
                cols = vc[:, :3] / 255.0 if np.max(vc) > 1.0 else vc[:, :3]
        except Exception:
            cols = None

    if (cols is None or len(cols) != len(verts)) and visual is not None:
        try:
            uv = np.asarray(getattr(visual, "uv", None), dtype=np.float32)
            mat = getattr(visual, "material", None)
            tex_img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
            if uv is not None and uv.ndim == 2 and tex_img is not None and len(uv) == len(verts):
                tex_arr = np.asarray(tex_img.convert("RGB"), dtype=np.float32) / 255.0
                th, tw = tex_arr.shape[:2]
                u_px = np.clip(np.round(uv[:, 0] * (tw - 1)).astype(np.int32), 0, tw - 1)
                v_px = np.clip(np.round((1.0 - uv[:, 1]) * (th - 1)).astype(np.int32), 0, th - 1)
                cols = tex_arr[v_px, u_px]
        except Exception:
            pass

    if cols is None or len(cols) != len(verts):
        cols = np.full((len(verts), 3), 0.78, dtype=np.float32)
    normals = compute_vertex_normals(verts, faces)
    return {
        "vertices": verts,
        "faces": faces,
        "vertex_colors": np.clip(cols, 0.0, 1.0),
        "normals": normals,
    }


def _patch_hy3dgen_dinov2_v5_compat() -> None:
    """Remap transformers-v4 Dinov2 keys in hy3dgen SingleImageEncoder to transformers-v5."""
    try:
        import torch as _torch
    except Exception:
        return

    SingleImageEncoder = None
    for mod_path in (
        "hy3dgen.shapegen.models.conditioner",
        "hy3dgen.shapegen.models",
        "hy3dgen.shapegen.models.conditioners",
    ):
        try:
            mod = importlib.import_module(mod_path)
            SingleImageEncoder = getattr(mod, "SingleImageEncoder", None)
            if SingleImageEncoder is not None:
                break
        except Exception:
            continue
    if SingleImageEncoder is None:
        logger.warning("[Ziggart 3D] Could not locate hy3dgen SingleImageEncoder for transformers-v5 patch.")
        return

    if getattr(SingleImageEncoder, "_ziggart_v5_patched", False):
        return

    orig_load_state_dict = SingleImageEncoder.load_state_dict

    def _compat_load_state_dict(self, state_dict, strict=True, assign=False):
        expected_keys = set(self.state_dict().keys())
        needs_remap = (
            any(".attention.q_proj." in k for k in expected_keys)
            and any(".attention.attention.query." in k for k in state_dict)
        )
        if needs_remap:
            remapped = {}
            for key, val in state_dict.items():
                if ".attention.attention.query." in key:
                    remapped[key.replace(".attention.attention.query.", ".attention.q_proj.")] = val
                elif ".attention.attention.key." in key:
                    remapped[key.replace(".attention.attention.key.", ".attention.k_proj.")] = val
                elif ".attention.attention.value." in key:
                    remapped[key.replace(".attention.attention.value.", ".attention.v_proj.")] = val
                elif ".attention.output.dense." in key:
                    remapped[key.replace(".attention.output.dense.", ".attention.o_proj.")] = val
                elif ".mlp.weights_in." in key:
                    gate, up = _torch.chunk(val, 2, dim=0)
                    remapped[key.replace(".mlp.weights_in.", ".mlp.gate_proj.")] = gate
                    remapped[key.replace(".mlp.weights_in.", ".mlp.up_proj.")] = up
                elif ".mlp.weights_out." in key:
                    remapped[key.replace(".mlp.weights_out.", ".mlp.down_proj.")] = val
                else:
                    remapped[key] = val
            state_dict = remapped
        try:
            return orig_load_state_dict(self, state_dict, strict=strict, assign=assign)
        except TypeError:
            return orig_load_state_dict(self, state_dict, strict=strict)

    SingleImageEncoder.load_state_dict = _compat_load_state_dict  # type: ignore[method-assign]
    SingleImageEncoder._ziggart_v5_patched = True


def _runtime_pip_allowed() -> bool:
    """Returns True only when runtime git clone / pip install is explicitly opted in."""
    return os.environ.get("ZIGGART_ALLOW_RUNTIME_PIP", "").strip() == "1"


@contextlib.contextmanager
def _allow_diffusers_custom_pipeline_remote_code():
    """Temporarily default trust_remote_code=True for local vendored custom_pipeline calls."""
    try:
        from diffusers import DiffusionPipeline  # type: ignore[import-not-found]
    except Exception:
        yield
        return

    had_own = "from_pretrained" in DiffusionPipeline.__dict__
    orig_attr = DiffusionPipeline.__dict__.get("from_pretrained")
    orig_callable = getattr(DiffusionPipeline, "from_pretrained", None)
    if orig_callable is None:
        yield
        return

    orig_func = getattr(orig_callable, "__func__", None)
    if orig_func is not None:

        @classmethod
        def _patched_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
            if kwargs.get("custom_pipeline"):
                kwargs.setdefault("trust_remote_code", True)
            return orig_func(cls, pretrained_model_name_or_path, *args, **kwargs)

        DiffusionPipeline.from_pretrained = _patched_from_pretrained  # type: ignore[method-assign]
    else:

        def _patched_callable(pretrained_model_name_or_path, *args, **kwargs):
            if kwargs.get("custom_pipeline"):
                kwargs.setdefault("trust_remote_code", True)
            return orig_callable(pretrained_model_name_or_path, *args, **kwargs)

        DiffusionPipeline.from_pretrained = _patched_callable  # type: ignore[method-assign]

    try:
        yield
    finally:
        if had_own:
            DiffusionPipeline.from_pretrained = orig_attr  # type: ignore[method-assign]
        else:
            try:
                delattr(DiffusionPipeline, "from_pretrained")
            except AttributeError:
                DiffusionPipeline.from_pretrained = orig_callable  # type: ignore[method-assign]


@contextlib.contextmanager
def _temporary_env(**updates: str | None):
    """Temporarily set environment variables and restore prior values on exit."""
    sentinel = object()
    previous: dict[str, Any] = {}
    for key, val in updates.items():
        if val is None:
            continue
        previous[key] = os.environ.get(key, sentinel)
        os.environ[key] = val
    try:
        yield
    finally:
        for key, old_val in previous.items():
            if old_val is sentinel:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val


def _release_other_ziggart_vram() -> None:
    """Safely ask other Ziggart VRAM managers (e.g. VLM/Detailer) to evict before 3D loads."""
    try:
        mod = (
            importlib.import_module(".embedded_model", __package__)
            if __package__
            else importlib.import_module("embedded_model")
        )
        fn = getattr(mod, "release_ziggart_vram", None)
        if callable(fn):
            fn(exclude="3d")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Unified 3D Model Manager (RTX 3070 Ti 8GB-16GB VRAM Safe)
# ---------------------------------------------------------------------------


class Ziggart3DError(RuntimeError):
    pass


_BACKEND_REPOS: dict[str, tuple[str, str]] = {
    "idol": ("https://github.com/speridlabs/idol-sdk.git", "idol-sdk"),
    "spar3d": ("https://github.com/Stability-AI/stable-point-aware-3d.git", "stable-point-aware-3d"),
    "hy3dgen": ("https://github.com/Tencent/Hunyuan3D-2.git", "Hunyuan3D-2"),
    "direct3d": ("https://github.com/DreamTechAI/Direct3D-V3.git", "Direct3D-V3"),
}


def _pure_torch_assign_faces_uv_to_atlas_index(
    vertex_positions: Any,
    triangle_idxs: Any,
    face_uv: Any,
    face_index: Any,
) -> Any:
    """
    Pure-PyTorch drop-in replacement for `torch.ops.UVUnwrapper.assign_faces_uv_to_atlas_index`.
    Detects overlapping UV triangles per cube face (0..5) and shifts occluded back-layer
    triangles by +6 (into 6..12) using a vectorized 2D UV grid depth buffer.
    """
    assert torch is not None
    dev = vertex_positions.device
    tri_idx = triangle_idxs.to(dev, dtype=torch.long)
    assign_indices = face_index.to(dev, dtype=torch.long).clone()
    num_faces = int(tri_idx.shape[0])
    if num_faces == 0:
        return assign_indices

    uv_3 = face_uv.view(num_faces, 3, 2).to(dev, dtype=torch.float32)
    uv_centroids = uv_3.mean(dim=1).clamp(0.0, 1.0)
    tri_verts = vertex_positions.to(dev, dtype=torch.float32)[tri_idx]
    tri_centroids = tri_verts.mean(dim=1)  # (Nf, 3)

    grid_res = 64
    for pass_offset in (0, 6):
        for f in range(pass_offset, pass_offset + 6):
            mask = assign_indices == f
            face_ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            if face_ids.numel() <= 1:
                continue

            norm_idx = f % 6
            axis = 0 if norm_idx < 2 else (1 if norm_idx < 4 else 2)
            use_max = (f % 2) == 1
            pos_axis = tri_centroids[face_ids, axis]
            # Smaller depth = closer to camera along this cube face normal
            depth = -pos_axis if use_max else pos_axis

            # Sample 4 points per triangle in UV space (centroid + 3 vertices shifted slightly inward)
            c_uv = uv_centroids[face_ids]
            v_uv = 0.85 * uv_3[face_ids] + 0.15 * c_uv.unsqueeze(1)
            pts_uv = torch.cat([c_uv.unsqueeze(1), v_uv], dim=1).clamp(0.0, 0.9999)  # (K, 4, 2)

            gx = (pts_uv[..., 0] * grid_res).long()
            gy = (pts_uv[..., 1] * grid_res).long()
            cell_idx = gx * grid_res + gy  # (K, 4)

            depth_exp = depth.unsqueeze(1).expand_as(cell_idx).reshape(-1)
            cell_flat = cell_idx.reshape(-1)

            min_depth_grid = torch.full((grid_res * grid_res,), 1e10, device=dev, dtype=torch.float32)
            min_depth_grid.scatter_reduce_(0, cell_flat, depth_exp, reduce="amin", include_self=True)

            cell_min = min_depth_grid[cell_idx]  # (K, 4)
            span = (pos_axis.max() - pos_axis.min()).clamp(min=1e-4)
            # A triangle is occluded if at least 2 of its UV sample points land in cells
            # owned by a noticeably closer surface layer
            occluded_pts = depth.unsqueeze(1) > (cell_min + 0.08 * span)
            occluded_mask = occluded_pts.sum(dim=1) >= 2
            if occluded_mask.any():
                moved_ids = face_ids[occluded_mask]
                assign_indices[moved_ids] = (assign_indices[moved_ids] + 6).clamp(0, 12)

    return assign_indices


def _pure_torch_rasterize_uv(
    uv: Any,
    face_indices: Any,
    bake_resolution: int,
) -> Any:
    """
    Pure-PyTorch vectorized 2D UV triangle rasterizer matching `texture_baker_cpp::rasterize`.
    Returns `(H, W, 4)` float32 tensor `[u, v, w, triangle_idx]` (`-1.0` where empty) on `uv.device`.
    """
    assert torch is not None
    dev = uv.device
    res = int(bake_resolution)
    rast = torch.zeros((res, res, 4), dtype=torch.float32, device=dev)
    rast[..., 3] = -1.0

    f_idx = face_indices.to(dev, dtype=torch.long)
    num_faces = int(f_idx.shape[0])
    if num_faces == 0:
        return rast

    uv_f = uv.to(dev, dtype=torch.float32)
    v0 = uv_f[f_idx[:, 0]]
    v1 = uv_f[f_idx[:, 1]]
    v2 = uv_f[f_idx[:, 2]]

    # Pixel mapping from baker.cpp:
    # row = x in [0..res-1], col = y in [0..res-1]
    # px = col / res, py = 1.0 - row / res
    min_u = torch.minimum(torch.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
    max_u = torch.maximum(torch.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
    min_v = torch.minimum(torch.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
    max_v = torch.maximum(torch.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])

    c_min = torch.floor(min_u * res).long().clamp(0, res - 1)
    c_max = torch.ceil(max_u * res).long().clamp(0, res - 1)
    r_min = torch.floor((1.0 - max_v) * res).long().clamp(0, res - 1)
    r_max = torch.ceil((1.0 - min_v) * res).long().clamp(0, res - 1)

    dh = (r_max - r_min + 1).clamp(min=1)
    dw = (c_max - c_min + 1).clamp(min=1)
    span = torch.maximum(dh, dw)

    all_tri_ids = torch.arange(num_faces, device=dev, dtype=torch.long)

    buckets = [
        (1, 8, 16384),
        (9, 16, 8192),
        (17, 32, 2048),
        (33, 64, 512),
        (65, 128, 128),
        (129, res + 1, 16),
    ]

    for lo, hi, chunk_size in buckets:
        b_mask = (span >= lo) & (span <= hi)
        b_tris = all_tri_ids[b_mask]
        if b_tris.numel() == 0:
            continue

        for start in range(0, int(b_tris.numel()), chunk_size):
            t_ids = b_tris[start : start + chunk_size]
            for sub_t_ids, bh, bw in _iter_area_bounded_chunks(t_ids, dh, dw, chunk_size):
                dr = torch.arange(bh, device=dev, dtype=torch.long)[None, :, None]
                dc = torch.arange(bw, device=dev, dtype=torch.long)[None, None, :]

                rows = (r_min[sub_t_ids, None, None] + dr).expand(-1, bh, bw)  # (K, bh, bw)
                cols = (c_min[sub_t_ids, None, None] + dc).expand(-1, bh, bw)  # (K, bh, bw)
                in_box = (rows <= r_max[sub_t_ids, None, None]) & (cols <= c_max[sub_t_ids, None, None])

                px = (cols.float() / float(res)).clamp(0.0, 1.0)
                py = 1.0 - (rows.float() / float(res)).clamp(0.0, 1.0)

                tv0 = v0[sub_t_ids]
                tv1 = v1[sub_t_ids]
                tv2 = v2[sub_t_ids]

            v1v2 = tv1 - tv0
            v1v3 = tv2 - tv0
            d00 = (v1v2 * v1v2).sum(-1)[:, None, None]
            d01 = (v1v2 * v1v3).sum(-1)[:, None, None]
            d11 = (v1v3 * v1v3).sum(-1)[:, None, None]
            denom = d00 * d11 - d01 * d01

            xy_x = px - tv0[:, 0, None, None]
            xy_y = py - tv0[:, 1, None, None]
            d20 = xy_x * v1v2[:, 0, None, None] + xy_y * v1v2[:, 1, None, None]
            d21 = xy_x * v1v3[:, 0, None, None] + xy_y * v1v3[:, 1, None, None]

            valid_denom = denom.abs() > 1e-12
            safe_denom = torch.where(valid_denom, denom, torch.ones_like(denom))
            bv = (d11 * d20 - d01 * d21) / safe_denom
            bw_coord = (d00 * d21 - d01 * d20) / safe_denom
            bu = 1.0 - bv - bw_coord

            eps = 1e-5
            inside = in_box & valid_denom & (bv >= -eps) & (bw_coord >= -eps) & (bu >= -eps)
            if not inside.any():
                continue

            r_hit = rows[inside]
            c_hit = cols[inside]
            u_hit = bu[inside].clamp(0.0, 1.0)
            v_hit = bv[inside].clamp(0.0, 1.0)
            w_hit = bw_coord[inside].clamp(0.0, 1.0)
            t_hit = t_ids[:, None, None].expand_as(rows)[inside].float()

            rast[r_hit, c_hit] = torch.stack([u_hit, v_hit, w_hit, t_hit], dim=-1)

    return rast


def _pure_torch_interpolate_uv(
    attr: Any,
    rast: Any,
    face_indices: Any,
    uv: Any = None,
) -> Any:
    """
    Pure-PyTorch barycentric attribute interpolation matching `texture_baker_cpp::interpolate`.
    """
    assert torch is not None
    dev = attr.device
    rast_dev = rast.to(dev, dtype=torch.float32)
    mask = rast_dev[..., 3] >= 0
    tri_idx = rast_dev[..., 3].long().clamp(min=0)
    bary = rast_dev[..., :3].to(attr.dtype)
    f_idx = face_indices.to(dev, dtype=torch.long)[tri_idx]
    v0 = attr[f_idx[..., 0]]
    v1 = attr[f_idx[..., 1]]
    v2 = attr[f_idx[..., 2]]
    out = v0 * bary[..., 0:1] + v1 * bary[..., 1:2] + v2 * bary[..., 2:3]
    return torch.where(mask.unsqueeze(-1), out, torch.zeros_like(out))


def _pure_torch_custom_rasterize(
    pos: Any,
    tri: Any,
    resolution: tuple[int, int] | list[int],
    clamp_depth: Any = None,
    use_depth_prior: int = 0,
) -> tuple[Any, Any]:
    """
    Pure-PyTorch depth-buffered clip-space rasterizer matching `custom_rasterizer.rasterize`
    for `Hunyuan3DPaintPipeline`.
    """
    assert torch is not None
    dev = pos.device
    height, width = int(resolution[0]), int(resolution[1])
    findices = torch.zeros((height, width), dtype=torch.int32, device=dev)
    barycentric = torch.zeros((height, width, 3), dtype=torch.float32, device=dev)

    v_clip = pos[0] if pos.ndim == 3 else pos
    f_idx = tri.to(dev, dtype=torch.long)
    num_faces = int(f_idx.shape[0])
    if num_faces == 0:
        return findices, barycentric

    tv_all = v_clip[f_idx].float()  # (Nf, 3, 4)
    valid_w = torch.isfinite(tv_all).all(dim=(1, 2)) & (tv_all[..., 3] > 1e-6).all(dim=1)
    if not valid_w.any():
        return findices, barycentric

    orig_tri_ids = torch.nonzero(valid_w, as_tuple=False).squeeze(-1)
    tv = tv_all[orig_tri_ids]
    tw = tv[..., 3]
    sx = (tv[..., 0] / tw * 0.5 + 0.5) * (width - 1) + 0.5
    sy = (tv[..., 1] / tw * 0.5 + 0.5) * (height - 1) + 0.5
    sz = tv[..., 2] / tw * 0.49999 + 0.5

    c_min = torch.floor(sx.min(dim=1).values).long().clamp(0, width - 1)
    c_max = torch.ceil(sx.max(dim=1).values).long().clamp(0, width - 1)
    r_min = torch.floor(sy.min(dim=1).values).long().clamp(0, height - 1)
    r_max = torch.ceil(sy.max(dim=1).values).long().clamp(0, height - 1)

    dh = (r_max - r_min + 1).clamp(min=1)
    dw = (c_max - c_min + 1).clamp(min=1)
    span = torch.maximum(dh, dw)
    all_tri_ids = torch.arange(int(tv.shape[0]), device=dev, dtype=torch.long)

    max_i64 = torch.iinfo(torch.int64).max
    zbuf_flat = torch.full((height * width,), max_i64, dtype=torch.int64, device=dev)
    chunk_best = torch.empty((height * width,), dtype=torch.int64, device=dev)
    findices_flat = findices.view(-1)
    bary_flat = barycentric.view(-1, 3)

    buckets = [
        (1, 16, 4096),
        (17, 64, 512),
        (65, max(height, width) + 1, 32),
    ]
    for lo, hi, chunk_size in buckets:
        b_tris = all_tri_ids[(span >= lo) & (span <= hi)]
        if b_tris.numel() == 0:
            continue
        for t_ids, bh, bw in _iter_area_bounded_chunks(b_tris, dh, dw, chunk_size):
            dr = torch.arange(bh, device=dev, dtype=torch.long)[None, :, None]
            dc = torch.arange(bw, device=dev, dtype=torch.long)[None, None, :]
            rows = (r_min[t_ids, None, None] + dr).expand(-1, bh, bw)
            cols = (c_min[t_ids, None, None] + dc).expand(-1, bh, bw)
            in_box = (rows <= r_max[t_ids, None, None]) & (cols <= c_max[t_ids, None, None])

            px = cols.float() + 0.5
            py = rows.float() + 0.5

            x0, y0 = sx[t_ids, 0, None, None], sy[t_ids, 0, None, None]
            x1, y1 = sx[t_ids, 1, None, None], sy[t_ids, 1, None, None]
            x2, y2 = sx[t_ids, 2, None, None], sy[t_ids, 2, None, None]

            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            valid_d = denom.abs() > 1e-12
            safe_d = torch.where(valid_d, denom, torch.ones_like(denom))
            b0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / safe_d
            b1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / safe_d
            b2 = 1.0 - b0 - b1

            inside = in_box & valid_d & (b0 >= 0.0) & (b1 >= 0.0) & (b2 >= 0.0)
            if not inside.any():
                continue

            depth = (
                b0 * sz[t_ids, 0, None, None]
                + b1 * sz[t_ids, 1, None, None]
                + b2 * sz[t_ids, 2, None, None]
            )
            p0 = b0 / tw[t_ids, 0, None, None]
            p1 = b1 / tw[t_ids, 1, None, None]
            p2 = b2 / tw[t_ids, 2, None, None]
            psum = (p0 + p1 + p2).clamp(min=1e-8)
            pb0, pb1, pb2 = p0 / psum, p1 / psum, p2 / psum

            r_hit = rows[inside]
            c_hit = cols[inside]
            d_hit = depth[inside]
            t_hit = (orig_tri_ids[t_ids][:, None, None].expand_as(rows)[inside] + 1).to(torch.int32)
            b_hit = torch.stack([pb0[inside], pb1[inside], pb2[inside]], dim=-1)

            # Deterministic z-buffer resolve via packed int64 (depth_u32 << 32) | local_idx scatter_reduce("amin")
            flat_pix = r_hit * width + c_hit
            # Shift by +10.0 so positive IEEE-754 float32 bits preserve monotonic order with sign bit == 0
            d_bits = (d_hit + 10.0).clamp(min=0.0).view(torch.int32).to(torch.int64)
            closer = d_bits < zbuf_flat[flat_pix]
            if not closer.any():
                continue

            fp_c = flat_pix[closer]
            db_c = d_bits[closer]
            t_c = t_hit[closer]
            b_c = b_hit[closer]
            local_idx = torch.arange(fp_c.numel(), device=dev, dtype=torch.int64)
            keys = (db_c << 32) | local_idx
            chunk_best.fill_(max_i64)
            chunk_best.scatter_reduce_(0, fp_c, keys, reduce="amin", include_self=True)

            won = chunk_best < max_i64
            if won.any():
                win_pix = torch.nonzero(won, as_tuple=False).squeeze(-1)
                win_keys = chunk_best[win_pix]
                win_idx = win_keys & 0xFFFFFFFF
                zbuf_flat[win_pix] = win_keys >> 32
                findices_flat[win_pix] = t_c[win_idx]
                bary_flat[win_pix] = b_c[win_idx]

    return findices, barycentric


def _install_zero_build_3d_shims(vendor_root: Path, auto_install: bool = True) -> None:
    """
    Registers pure-PyTorch fallback modules for C++ extensions (`uv_unwrapper`, `texture_baker`,
    `custom_rasterizer`) and pure-Python git dependencies (`clip`, `alpha_clip`) so SPAR3D and
    Hunyuan3D run on Windows + Python 3.10-3.14 without requiring Visual Studio/CUDA compilation.
    """
    import importlib.util
    import types

    vendor_root.mkdir(parents=True, exist_ok=True)
    allow_runtime_install = bool(auto_install) and _runtime_pip_allowed()

    # 1. Ensure CLIP & AlphaCLIP are importable for SPAR3D
    extra_git_deps = [
        ("clip", "https://github.com/openai/CLIP.git", "CLIP"),
        ("alpha_clip", "https://github.com/SunzeY/AlphaCLIP.git", "AlphaCLIP"),
    ]
    git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    missing_git_deps: list[tuple[str, str, Path]] = []
    for mod_name, repo_url, folder_name in extra_git_deps:
        repo_dir = vendor_root / folder_name
        if repo_dir.is_dir() and str(repo_dir) not in sys.path:
            sys.path.append(str(repo_dir))
        if importlib.util.find_spec(mod_name) is None and auto_install:
            if not (repo_dir / ".git").exists():
                if allow_runtime_install:
                    try:
                        subprocess.run(
                            ["git", "clone", "--depth", "1", repo_url, str(repo_dir)],
                            check=False,
                            capture_output=True,
                            text=True,
                            timeout=180,
                            env=git_env,
                        )
                    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
                        pass
                else:
                    missing_git_deps.append((mod_name, repo_url, repo_dir))
            if repo_dir.is_dir() and str(repo_dir) not in sys.path:
                sys.path.append(str(repo_dir))

    if missing_git_deps:
        cmds = "; ".join(f"git clone --depth 1 {url} \"{dst}\"" for _, url, dst in missing_git_deps)
        logger.warning(
            "Runtime git clone disabled (set ZIGGART_ALLOW_RUNTIME_PIP=1 to allow). "
            "Missing optional 3D repos: %s",
            cmds,
        )

    if importlib.util.find_spec("loralib") is None and auto_install:
        if allow_runtime_install:
            try:
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "loralib", "ftfy", "regex"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
            except subprocess.TimeoutExpired:
                pass
        else:
            logger.warning(
                "Runtime pip install disabled (set ZIGGART_ALLOW_RUNTIME_PIP=1 to allow). "
                "Install manually if needed: pip install loralib ftfy regex"
            )

    # 1a. Ensure Hunyuan3D / SPAR3D pure-wheel mesh dependencies are installed
    if auto_install:
        missing_mesh_pkgs: list[str] = []
        for mod_check, pip_pkg in (
            ("trimesh", "trimesh"),
            ("pymeshlab", "pymeshlab"),
            ("pygltflib", "pygltflib"),
            ("skimage", "scikit-image"),
            ("omegaconf", "omegaconf"),
            ("cv2", "opencv-python"),
        ):
            if importlib.util.find_spec(mod_check) is None:
                missing_mesh_pkgs.append(pip_pkg)
        if missing_mesh_pkgs:
            if allow_runtime_install:
                try:
                    subprocess.run(
                        [sys.executable, "-m", "pip", "install", *missing_mesh_pkgs],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=180,
                    )
                    import importlib as _il

                    _il.invalidate_caches()
                except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
                    logger.warning("Failed to install missing 3D mesh packages via pip: %s", exc)
            else:
                logger.warning(
                    "Runtime pip install disabled (set ZIGGART_ALLOW_RUNTIME_PIP=1 to allow). "
                    "Install missing 3D mesh packages with: pip install %s (or pip install -e \".[3d]\")",
                    " ".join(missing_mesh_pkgs),
                )

    # 1a-bis. Pure-Python `pymeshlab` fallback shim if `pymeshlab` wheel is unavailable for the current Python/OS
    if "pymeshlab" not in sys.modules and importlib.util.find_spec("pymeshlab") is None:
        class _ShimMesh:
            def __init__(self, vertex_matrix: Any = None, face_matrix: Any = None) -> None:
                self._v = np.asarray(vertex_matrix if vertex_matrix is not None else np.zeros((0, 3)), dtype=np.float32)
                self._f = np.asarray(face_matrix if face_matrix is not None else np.zeros((0, 3)), dtype=np.int32)

            def vertex_matrix(self) -> np.ndarray:
                return self._v

            def face_matrix(self) -> np.ndarray:
                return self._f

            def face_number(self) -> int:
                return int(len(self._f))

            def vertex_number(self) -> int:
                return int(len(self._v))

        class _ShimMeshSet:
            def __init__(self) -> None:
                self._current = _ShimMesh()

            def current_mesh(self) -> _ShimMesh:
                return self._current

            def add_mesh(self, mesh: _ShimMesh, name: str = "mesh") -> None:
                if mesh is None:
                    raise ValueError("Cannot add None mesh to _ShimMeshSet")
                self._current = mesh

            def load_new_mesh(self, path: str) -> None:
                try:
                    import trimesh as _tm  # type: ignore[import-not-found]

                    loaded = _tm.load(path, force="mesh")
                    self._current = _ShimMesh(loaded.vertices, loaded.faces)
                except Exception as exc:
                    logger.error("Failed to load mesh from %s in _ShimMeshSet: %s", path, exc)
                    raise Ziggart3DError(f"ShimMeshSet load_new_mesh failed for {path}: {exc}") from exc

            def save_current_mesh(self, path: str) -> None:
                try:
                    import trimesh as _tm  # type: ignore[import-not-found]

                    m = _tm.Trimesh(vertices=self._current.vertex_matrix(), faces=self._current.face_matrix(), process=False)
                    m.export(path)
                except Exception:
                    export_mesh_file(
                        Path(path),
                        self._current.vertex_matrix(),
                        self._current.face_matrix(),
                        np.full((len(self._current.vertex_matrix()), 3), 0.8, dtype=np.float32),
                        compute_vertex_normals(self._current.vertex_matrix(), self._current.face_matrix()),
                    )

            def apply_filter(self, filter_name: str, **kwargs: Any) -> None:
                if "decimation" in filter_name:
                    target_faces = int(kwargs.get("targetfacenum", 40000))
                    v = self._current.vertex_matrix()
                    f = self._current.face_matrix()
                    if len(f) > target_faces > 0 and len(v) > 0:
                        cols = np.full((len(v), 3), 0.8, dtype=np.float32)
                        sv, sf, _ = decimate_mesh_vertex_clustering(v, f, cols, target_faces)
                        self._current = _ShimMesh(sv, sf)
                else:
                    logger.warning("ShimMeshSet received unsupported filter: %s (ignoring)", filter_name)

        pml_pkg = types.ModuleType("pymeshlab")
        pml_pkg.Mesh = _ShimMesh  # type: ignore[attr-defined]
        pml_pkg.MeshSet = _ShimMeshSet  # type: ignore[attr-defined]
        sys.modules["pymeshlab"] = pml_pkg

    # 1b. Compatibility shims for Transformers v5+ where legacy pruning/head-mask helpers
    # used by SPAR3D's bundled DINOv2 implementation were removed.
    try:
        import transformers.pytorch_utils as _tpu  # type: ignore[import-not-found]
        from transformers.modeling_utils import PreTrainedModel  # type: ignore[import-not-found]

        if not hasattr(_tpu, "find_pruneable_heads_and_indices"):

            def _find_pruneable_heads_and_indices(
                heads: Any,
                n_heads: int,
                head_size: int,
                already_pruned_heads: Any,
            ) -> tuple[set[int], Any]:
                assert torch is not None
                mask = torch.ones(n_heads, head_size)
                heads_set = set(heads) - set(already_pruned_heads)
                for head in heads_set:
                    head -= sum(1 if h < head else 0 for h in already_pruned_heads)
                    mask[head] = 0
                mask = mask.view(-1).contiguous().eq(1)
                index = torch.arange(len(mask))[mask].long()
                return heads_set, index

            _tpu.find_pruneable_heads_and_indices = _find_pruneable_heads_and_indices  # type: ignore[attr-defined]

        if not hasattr(_tpu, "prune_linear_layer"):

            def _prune_linear_layer(layer: Any, index: Any, dim: int = 0) -> Any:
                return layer

            _tpu.prune_linear_layer = _prune_linear_layer  # type: ignore[attr-defined]

        if not hasattr(PreTrainedModel, "get_head_mask"):

            def _get_head_mask(
                self: Any,
                head_mask: Any,
                num_hidden_layers: int,
                is_attention_chunked: bool = False,
            ) -> Any:
                if head_mask is not None:
                    return head_mask
                return [None] * int(num_hidden_layers)

            PreTrainedModel.get_head_mask = _get_head_mask  # type: ignore[attr-defined]
    except Exception:
        pass

    # 2. Pure-PyTorch `uv_unwrapper` shim if compiled C++ extension is unavailable
    has_compiled_unwrapper = False
    try:
        import uv_unwrapper as _uw  # type: ignore[import-not-found]

        has_compiled_unwrapper = hasattr(_uw, "Unwrapper") and hasattr(torch.ops, "UVUnwrapper") and hasattr(
            torch.ops.UVUnwrapper, "assign_faces_uv_to_atlas_index"
        )
    except Exception:
        has_compiled_unwrapper = False

    if not has_compiled_unwrapper and torch is not None:
        unwrap_py = vendor_root / "stable-point-aware-3d" / "uv_unwrapper" / "uv_unwrapper" / "unwrap.py"
        if unwrap_py.is_file():
            spec = importlib.util.spec_from_file_location("_ziggart_uv_unwrap", str(unwrap_py))
            if spec is not None and spec.loader is not None:
                unwrap_mod = importlib.util.module_from_spec(spec)
                try:
                    spec.loader.exec_module(unwrap_mod)
                    base_unwrapper = unwrap_mod.Unwrapper
                except Exception as exc:
                    logger.warning("Failed to execute _ziggart_uv_unwrap module: %s", exc)

                class PureTorchUnwrapper(base_unwrapper):  # type: ignore[misc, valid-type]
                    def _assign_faces_uv_to_atlas_index(
                        self,
                        vertex_positions: Any,
                        triangle_idxs: Any,
                        face_uv: Any,
                        face_index: Any,
                    ) -> Any:
                        return _pure_torch_assign_faces_uv_to_atlas_index(
                            vertex_positions, triangle_idxs, face_uv, face_index
                        )

                pkg = types.ModuleType("uv_unwrapper")
                pkg.Unwrapper = PureTorchUnwrapper  # type: ignore[attr-defined]
                sys.modules["uv_unwrapper"] = pkg

    # 3. Pure-PyTorch `texture_baker` shim if compiled C++ extension is unavailable
    has_compiled_baker = False
    try:
        import texture_baker as _tb  # type: ignore[import-not-found]

        has_compiled_baker = hasattr(_tb, "TextureBaker") and hasattr(torch.ops, "texture_baker_cpp") and hasattr(
            torch.ops.texture_baker_cpp, "rasterize"
        )
    except Exception:
        has_compiled_baker = False

    if not has_compiled_baker and torch is not None:
        class PureTorchTextureBaker(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def rasterize(self, uv: Any, face_indices: Any, bake_resolution: int) -> Any:
                return _pure_torch_rasterize_uv(uv, face_indices, int(bake_resolution))

            def get_mask(self, rast: Any) -> Any:
                return rast[..., -1] >= 0

            def interpolate(self, attr: Any, rast: Any, face_indices: Any, uv: Any = None) -> Any:
                return _pure_torch_interpolate_uv(attr, rast, face_indices, uv)

            def forward(self, attr: Any, uv: Any, face_indices: Any, bake_resolution: int) -> Any:
                rast = self.rasterize(uv, face_indices, int(bake_resolution))
                return self.interpolate(attr, rast, face_indices, uv)

        tb_pkg = types.ModuleType("texture_baker")
        tb_pkg.TextureBaker = PureTorchTextureBaker  # type: ignore[attr-defined]
        sys.modules["texture_baker"] = tb_pkg

    # 4. Pure-PyTorch `custom_rasterizer` shim for Hunyuan3DPaintPipeline
    if "custom_rasterizer" not in sys.modules and importlib.util.find_spec("custom_rasterizer") is None and torch is not None:
        cr_pkg = types.ModuleType("custom_rasterizer")
        cr_pkg.rasterize = _pure_torch_custom_rasterize  # type: ignore[attr-defined]

        def _cr_interpolate(col: Any, findices: Any, barycentric: Any, tri: Any) -> Any:
            if findices.shape[0] == 0:
                return torch.zeros((1, 0, col.shape[-1]), dtype=col.dtype, device=col.device)
            f = findices - 1 + (findices == 0).to(findices.dtype)
            vcol = col[0, tri.long()[f.long()]]
            result = barycentric.unsqueeze(-1) * vcol
            result = torch.sum(result, dim=-2)
            return result.unsqueeze(0)

        cr_pkg.interpolate = _cr_interpolate  # type: ignore[attr-defined]
        sys.modules["custom_rasterizer"] = cr_pkg


def _ensure_backend_installed(package_name: str, auto_install: bool = True) -> bool:
    """
    Ensure that a 3D backend SDK ('idol', 'spar3d', or 'hy3dgen') is importable.
    If missing and auto_install=True, automatically clones the official SDK into
    Ziggart-Nodes/.cache/vendor_3d/<repo> and installs it into the active ComfyUI Python env.
    """
    vendor_root = Path(__file__).resolve().parent / ".cache" / "vendor_3d"
    if package_name in ("spar3d", "hy3dgen"):
        _install_zero_build_3d_shims(vendor_root, auto_install=auto_install)

    if package_name in sys.modules and sys.modules[package_name] is not None:
        return True

    if package_name in _BACKEND_REPOS:
        _, folder_name = _BACKEND_REPOS[package_name]
        local_repo = vendor_root / folder_name
        if local_repo.is_dir() and str(local_repo) not in sys.path:
            sys.path.append(str(local_repo))

    try:
        import importlib.util

        if importlib.util.find_spec(package_name) is not None:
            return True
    except Exception:
        pass

    if not auto_install or package_name not in _BACKEND_REPOS:
        return False

    repo_url, folder_name = _BACKEND_REPOS[package_name]
    target_dir = vendor_root / folder_name
    if not _runtime_pip_allowed():
        logger.warning(
            "3D backend '%s' is not installed and runtime git clone / pip install is disabled "
            "(set ZIGGART_ALLOW_RUNTIME_PIP=1 to opt in). Install manually with:\n"
            "  git clone --depth 1 %s \"%s\" && pip install -e \"%s\"",
            package_name,
            repo_url,
            target_dir,
            target_dir,
        )
        return False

    vendor_root.mkdir(parents=True, exist_ok=True)

    git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    if not (target_dir / ".git").exists():
        clone_cmd = ["git", "clone", "--depth", "1", repo_url, str(target_dir)]
        try:
            subprocess.run(clone_cmd, check=False, capture_output=True, text=True, timeout=180, env=git_env)
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            pass

    if target_dir.is_dir():
        if str(target_dir) not in sys.path:
            sys.path.append(str(target_dir))
        if (target_dir / "setup.py").is_file() or (target_dir / "pyproject.toml").is_file():
            pip_cmd = [sys.executable, "-m", "pip", "install", "--no-build-isolation", "-e", str(target_dir)]
            try:
                res = subprocess.run(pip_cmd, check=False, capture_output=True, text=True, timeout=180)
                if res.returncode != 0:
                    subprocess.run(
                        [sys.executable, "-m", "pip", "install", "-e", str(target_dir)],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=180,
                    )
            except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
                pass

    if package_name in ("spar3d", "hy3dgen"):
        _install_zero_build_3d_shims(vendor_root, auto_install=auto_install)

    try:
        import importlib

        importlib.invalidate_caches()
        return importlib.util.find_spec(package_name) is not None
    except Exception:
        return False



def _normalize_idol_camera(raw_cam: Any) -> dict[str, float]:
    if isinstance(raw_cam, str):
        try:
            raw_cam = json.loads(raw_cam)
        except Exception:
            raw_cam = None
    if not isinstance(raw_cam, dict) or not raw_cam:
        return dict(DEFAULT_IDOL_CAMERA)
    return {
        "azimuth": float(raw_cam.get("azimuth", raw_cam.get("yaw", DEFAULT_IDOL_CAMERA["azimuth"]))),
        "elevation": float(raw_cam.get("elevation", raw_cam.get("pitch", DEFAULT_IDOL_CAMERA["elevation"]))),
        "fov": float(raw_cam.get("fov", DEFAULT_IDOL_CAMERA["fov"])),
        "distance": float(raw_cam.get("distance", raw_cam.get("radius", DEFAULT_IDOL_CAMERA["distance"]))),
    }


_ALLOWED_IDOL_REPOS = frozenset({"speridlabs/idol", "pedromarinhodev/idol-comfyui"})
_ALLOWED_SPAR3D_REPOS = frozenset({"stabilityai/stable-point-aware-3d"})
_ALLOWED_HUNYUAN3D_REPOS = frozenset({"tencent/hunyuan3d-2", "tencent/hunyuan3d-2mini"})
_ALLOWED_DIRECT3D_V3_REPOS = frozenset({"mostaadtech/direct3d-v3-int8", "wushuang98/direct3d-v3"})
_ALLOWED_DINOV3_REPOS = frozenset({"facebook/dinov3-vith16plus-pretrain-lvd1689m"})


def _validate_3d_model_source(
    source: str,
    *,
    allowed_repos: frozenset[str],
    label: str,
) -> str:
    """Allow only official Hugging Face repo IDs or local directories inside allowed 3D model dirs."""
    cleaned = str(source or "").strip()
    if not cleaned:
        return ""
    if "\x00" in cleaned:
        raise Ziggart3DError(f"Blocked untrusted {label} model source containing null bytes.")
    allowed_lower = {repo.lower() for repo in allowed_repos}
    if cleaned.lower() in allowed_lower:
        return cleaned
    try:
        resolved = Path(os.path.realpath(os.path.expanduser(cleaned)))
    except OSError:
        resolved = None
    if (
        resolved is not None
        and resolved.is_dir()
        and any(is_path_within_dir(root, resolved) for root in get_allowed_3d_model_dirs())
    ):
        return str(resolved)
    raise Ziggart3DError(
        f"Blocked untrusted {label} model source '{cleaned}'. "
        f"Only official repositories ({', '.join(sorted(allowed_repos))}) or local folders "
        "inside ComfyUI/models/ (or operator-configured 'allowed_3d_model_dirs' in ziggart_config.json) "
        "are allowed."
    )


class Ziggart3DModelManager:
    """
    Manages in-process 3D generation pipelines (Idol, SPAR3D, Hunyuan3D-2mini)
    and guarantees that at most one heavy 3D pipeline is resident in GPU VRAM
    at any time on an RTX 3070 Ti.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_kind: str | None = None
        self._active_key: tuple[Any, ...] | None = None
        self._pipeline: Any = None
        self._last_idol_camera: dict[str, float] = dict(DEFAULT_IDOL_CAMERA)

    def unload(self) -> None:
        with self._lock:
            pipe = self._pipeline
            self._pipeline = None
            self._active_kind = None
            self._active_key = None
            if pipe is not None:
                try:
                    if hasattr(pipe, "to"):
                        pipe.to("cpu")
                    for sub_attr in ("denoiser", "decoder", "decoder_gs", "background_remover", "image_encoder"):
                        sub_mod = getattr(pipe, sub_attr, None)
                        if sub_mod is not None and hasattr(sub_mod, "to"):
                            sub_mod.to("cpu")
                except Exception:
                    pass
                del pipe
            empty_accelerator_cache()
            if torch is not None and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    def _prepare_vram(self, kind: str, key: tuple[Any, ...], unload_comfy_models: bool) -> bool:
        """Returns True if the requested pipeline is already loaded."""
        if self._pipeline is not None and self._active_key == key and self._active_kind in (kind, None):
            return True
        self.unload()
        _release_other_ziggart_vram()
        if unload_comfy_models:
            release_comfy_vram()
        return False

    def run_idol(
        self,
        *,
        pil_image: Image.Image,
        mode: str,
        num_gaussians: int,
        precision: str,
        seed: int,
        model_id_or_path: str,
        hf_token: str,
        unload_comfy_models: bool,
        free_vram_after: bool,
        output_ply_path: Path,
        auto_download_weights: bool = True,
        prune_opacity_threshold: float = 0.05,
        **kwargs: Any,
    ) -> tuple[Path, Image.Image, dict[str, float]]:
        with self._lock:
            model_id_or_path = (
                _validate_3d_model_source(
                    model_id_or_path,
                    allowed_repos=_ALLOWED_IDOL_REPOS,
                    label="Idol",
                )
                or "speridlabs/idol"
            )
            self._last_idol_camera = dict(DEFAULT_IDOL_CAMERA)
            key = ("idol", model_id_or_path, precision)
            self._prepare_vram("idol", key, unload_comfy_models)

            # Guard against broken/stub flash_attn packages on Windows where
            # importlib.util.find_spec("flash_attn") is not None but flash_attn_func is None
            has_working_flash_attn = False
            try:
                import flash_attn  # type: ignore[import-not-found]

                has_working_flash_attn = callable(getattr(flash_attn, "flash_attn_func", None)) and callable(
                    getattr(flash_attn, "flash_attn_qkvpacked_func", None)
                )
            except Exception:
                has_working_flash_attn = False

            env_updates: dict[str, str | None] = {}
            if hf_token and hf_token.strip():
                tok = hf_token.strip()
                env_updates["HF_TOKEN"] = tok
                env_updates["HUGGING_FACE_HUB_TOKEN"] = tok
            if not has_working_flash_attn:
                env_updates["ATTN_BACKEND"] = "sdpa"

            cached_manifest: dict[str, Any] | None = None
            try:
                cached_manifest = ensure_all_idol_models_cached(
                    precision=precision,
                    auto_download=bool(auto_download_weights),
                    hf_token=hf_token,
                )
            except Exception:
                cached_manifest = None

            local_weight_paths: dict[str, str] = {}
            if isinstance(cached_manifest, dict):
                for wk, winfo in (cached_manifest.get("weights") or {}).items():
                    if isinstance(winfo, dict) and winfo.get("status") == "ready" and winfo.get("path"):
                        local_weight_paths[wk] = str(winfo["path"])
            else:
                prec_key = "fp32" if str(precision).lower() == "fp32" else "fp16"
                for wk in (f"idol_denoiser_{prec_key}", f"idol_vae_{prec_key}", "triposplat_dino", "triposplat_flux2_vae"):
                    p = find_or_download_idol_weight(wk, auto_download=False, hf_token=hf_token)
                    if p is not None and p.is_file():
                        local_weight_paths[wk] = str(p)

            local_weights_root = ""
            if local_weight_paths:
                try:
                    local_weights_root = os.path.commonpath(
                        [str(Path(p).parent) for p in local_weight_paths.values()]
                    )
                except Exception:
                    local_weights_root = str(get_3d_models_root() / "idol")
                env_updates["IDOL_LOCAL_WEIGHTS_DIR"] = local_weights_root
                for wk, wp in local_weight_paths.items():
                    if wk.startswith("idol_denoiser_"):
                        env_updates["IDOL_DENOISER_PATH"] = wp
                    elif wk.startswith("idol_vae_"):
                        env_updates["IDOL_VAE_PATH"] = wp
                    elif wk == "triposplat_dino":
                        env_updates["IDOL_DINO_PATH"] = wp
                    elif wk == "triposplat_flux2_vae":
                        env_updates["IDOL_FLUX2_VAE_PATH"] = wp

            with _temporary_env(**env_updates):
                _ensure_backend_installed("idol", auto_install=_runtime_pip_allowed())

                # Strategy 1: Direct Python SDK (`idol` package from `speridlabs/idol-sdk`)
                try:
                    import idol  # type: ignore[import-not-found]

                    try:
                        from idol.models import layers as idol_layers  # type: ignore[import-not-found]

                        if not has_working_flash_attn and getattr(idol_layers, "ATTN_BACKEND", None) == "flash_attn":
                            idol_layers.ATTN_BACKEND = "sdpa"
                    except Exception:
                        pass

                    if self._pipeline is None:
                        loader_fn = (
                            getattr(idol, "IdolPipeline", None)
                            or getattr(idol, "load_pipeline", None)
                            or getattr(idol, "Idol", None)
                        )
                        if loader_fn is not None:
                            prec_norm = str(precision).lower().strip()
                            if prec_norm == "fp16":
                                dinov3_dtype = "fp16"
                            elif prec_norm == "bf16":
                                dinov3_dtype = "bf16"
                            else:
                                dinov3_dtype = "fp32"
                            if hasattr(loader_fn, "from_pretrained"):
                                fp_kwargs: dict[str, Any] = {"dinov3_dtype": dinov3_dtype}
                                if local_weights_root:
                                    try:
                                        sig = inspect.signature(loader_fn.from_pretrained)
                                        if "local_weights_dir" in sig.parameters:
                                            fp_kwargs["local_weights_dir"] = local_weights_root
                                        elif "weights_dir" in sig.parameters:
                                            fp_kwargs["weights_dir"] = local_weights_root
                                    except (TypeError, ValueError):
                                        pass
                                try:
                                    self._pipeline = loader_fn.from_pretrained(
                                        model_id_or_path,
                                        **fp_kwargs,
                                    )
                                except TypeError:
                                    self._pipeline = loader_fn.from_pretrained(model_id_or_path)
                            else:
                                self._pipeline = loader_fn(model_id_or_path)
                            self._active_kind = "idol"
                            self._active_key = key

                    if self._pipeline is not None:
                        result = self._pipeline(
                            pil_image,
                            mode=mode,
                            num_gaussians=int(num_gaussians),
                            seed=int(seed),
                        )
                        if hasattr(result, "gaussian") and hasattr(result.gaussian, "save_ply"):
                            result.gaussian.save_ply(str(output_ply_path))
                        elif hasattr(result, "save_ply"):
                            result.save_ply(str(output_ply_path))
                        elif isinstance(result, dict) and "ply_path" in result:
                            shutil.copyfile(result["ply_path"], output_ply_path)
                        elif isinstance(result, (str, Path)) and Path(result).is_file():
                            shutil.copyfile(result, output_ply_path)

                        if isinstance(result, dict):
                            preprocessed = result.get("preprocessed_image") or result.get("input_image") or pil_image
                            raw_cam = result.get("camera") or result.get("camera_params")
                        else:
                            preprocessed = (
                                getattr(result, "preprocessed_image", None)
                                or getattr(result, "input_image", None)
                                or pil_image
                            )
                            raw_cam = getattr(result, "camera", None) or getattr(result, "camera_params", None)
                        cam_dict = _normalize_idol_camera(raw_cam)
                        self._last_idol_camera = dict(cam_dict)

                        if free_vram_after:
                            self.unload()
                        if not output_ply_path.is_file():
                            raise Ziggart3DError(
                                f"Idol Python pipeline completed without producing output PLY: {output_ply_path}"
                            )
                        if float(prune_opacity_threshold) > 0.0:
                            try:
                                s = load_gaussian_ply(output_ply_path)
                                pr = prune_gaussian_splat(s, opacity_threshold=float(prune_opacity_threshold))
                                save_gaussian_ply(
                                    output_ply_path,
                                    positions=pr["positions"],
                                    colors=pr["colors"],
                                    opacities=pr.get("opacities"),
                                    scales=pr.get("scales"),
                                    rotations=pr.get("rotations"),
                                )
                            except Exception:
                                pass
                        return output_ply_path, preprocessed, cam_dict
                except ImportError:
                    pass
                except Exception as exc:
                    if free_vram_after:
                        self.unload()
                    raise Ziggart3DError(f"Idol Python pipeline failed: {exc}") from exc

                # Strategy 2: Official CLI entrypoint `python -m idol.sample`
                self.unload()
                try:
                    import importlib.util

                    has_idol_sample = importlib.util.find_spec("idol") is not None
                except Exception:
                    has_idol_sample = False

                if not has_idol_sample:
                    raise Ziggart3DError(
                        "speridlabs/idol-sdk is not installed in this Python environment "
                        "(runtime git/pip auto-install is disabled unless ZIGGART_ALLOW_RUNTIME_PIP=1). "
                        "Install it manually with:\n"
                        "  git clone https://github.com/speridlabs/idol-sdk.git && pip install -e idol-sdk\n"
                        "And accept the gated Hugging Face terms for facebook/dinov3-vith16plus-pretrain-lvd1689m "
                        "and black-forest-labs/FLUX.2-dev."
                    )

                with tempfile.TemporaryDirectory(prefix="ziggart_idol_") as tmp_dir:
                    tmp_path = Path(tmp_dir)
                    in_img_path = tmp_path / "input.png"
                    out_dir = tmp_path / "out"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    pil_image.save(in_img_path, format="PNG")

                    supported_args = {"image", "mode", "out"}
                    cmd = [
                        sys.executable,
                        "-m",
                        "idol.sample",
                        "--image",
                        str(in_img_path),
                        "--mode",
                        str(mode),
                        "--out",
                        str(out_dir),
                    ]
                    # Log warning if any extra/unsupported CLI options are ignored
                    ignored_opts = set(kwargs.keys()) - supported_args if 'kwargs' in locals() else set()
                    if ignored_opts:
                        logger.warning("Ignored unsupported Idol CLI options in Strategy 2: %s", sorted(ignored_opts))
                    env = os.environ.copy()
                    try:
                        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False, timeout=600)
                    except subprocess.TimeoutExpired as exc:
                        raise Ziggart3DError("idol.sample timed out after 600s.") from exc
                    if proc.returncode != 0:
                        err_msg = (proc.stderr or proc.stdout or "Unknown error").strip()
                        raise Ziggart3DError(f"idol.sample failed (exit {proc.returncode}): {err_msg}")

                    ply_candidates = sorted(out_dir.rglob("*.ply"))
                    if not ply_candidates:
                        ply_candidates = sorted(tmp_path.rglob("*.ply"))
                    if not ply_candidates:
                        raise Ziggart3DError("idol.sample finished but did not produce a .ply file.")

                    shutil.copyfile(ply_candidates[0], output_ply_path)
                    if not output_ply_path.is_file():
                        raise Ziggart3DError(f"Failed to copy Idol output PLY to {output_ply_path}.")
                    cam_dict = dict(DEFAULT_IDOL_CAMERA)
                    cam_jsons = sorted(out_dir.rglob("*camera*.json"))
                    if cam_jsons:
                        try:
                            cam_dict = _normalize_idol_camera(
                                json.loads(cam_jsons[0].read_text(encoding="utf-8"))
                            )
                        except Exception:
                            cam_dict = dict(DEFAULT_IDOL_CAMERA)
                    self._last_idol_camera = dict(cam_dict)
                    input_pngs = sorted(out_dir.rglob("*_input.png"))
                    if input_pngs:
                        with Image.open(input_pngs[0]) as in_pil:
                            preprocessed = in_pil.convert("RGBA")
                    else:
                        preprocessed = pil_image
                    if float(prune_opacity_threshold) > 0.0:
                        try:
                            s = load_gaussian_ply(output_ply_path)
                            pr = prune_gaussian_splat(s, opacity_threshold=float(prune_opacity_threshold))
                            save_gaussian_ply(
                                output_ply_path,
                                positions=pr["positions"],
                                colors=pr["colors"],
                                opacities=pr.get("opacities"),
                                scales=pr.get("scales"),
                                rotations=pr.get("rotations"),
                            )
                        except Exception:
                            pass
                    return output_ply_path, preprocessed, cam_dict

    def run_spar3d(
        self,
        *,
        pil_image: Image.Image,
        model_id_or_path: str,
        low_vram_mode: bool,
        bake_resolution: int,
        remesh_option: str,
        target_vertex_count: int,
        hf_token: str,
        unload_comfy_models: bool,
        free_vram_after: bool,
        output_glb_path: Path,
        output_ply_path: Path,
    ) -> tuple[Path, Path, dict[str, Any]]:
        with self._lock:
            model_id_or_path = (
                _validate_3d_model_source(
                    model_id_or_path,
                    allowed_repos=_ALLOWED_SPAR3D_REPOS,
                    label="SPAR3D",
                )
                or "stabilityai/stable-point-aware-3d"
            )
            _ensure_backend_installed("spar3d", auto_install=_runtime_pip_allowed())
            env_updates: dict[str, str | None] = {}
            if hf_token and hf_token.strip():
                tok = hf_token.strip()
                env_updates["HF_TOKEN"] = tok
                env_updates["HUGGING_FACE_HUB_TOKEN"] = tok
            if low_vram_mode:
                env_updates["SPAR3D_LOW_VRAM"] = "1"

            key = ("spar3d", model_id_or_path, bool(low_vram_mode))
            already_loaded = self._prepare_vram("spar3d", key, unload_comfy_models)

            with _temporary_env(**env_updates):
                try:
                    if not already_loaded:
                        _ensure_backend_installed("spar3d", auto_install=_runtime_pip_allowed())
                        spar3d_cls = None
                        for mod_name, attr_name in (
                            ("spar3d.models.mesh", "SPAR3D"),
                            ("spar3d.system", "SPAR3D"),
                            ("spar3d.systems.spar3d", "SPAR3DSystem"),
                            ("spar3d", "SPAR3D"),
                        ):
                            try:
                                mod = __import__(mod_name, fromlist=[attr_name])
                                spar3d_cls = getattr(mod, attr_name, None)
                                if spar3d_cls is not None:
                                    break
                            except ImportError:
                                continue

                        if spar3d_cls is None:
                            raise Ziggart3DError(
                                "SPAR3D is not installed in this Python environment "
                                "(runtime git/pip auto-install is disabled unless ZIGGART_ALLOW_RUNTIME_PIP=1). "
                                "Install it manually from https://github.com/Stability-AI/stable-point-aware-3d."
                            )

                        device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
                        try:
                            model = spar3d_cls.from_pretrained(
                                model_id_or_path,
                                config_name="config.yaml",
                                weight_name="model.safetensors",
                                low_vram_mode=bool(low_vram_mode),
                            )
                        except TypeError:
                            model = spar3d_cls.from_pretrained(model_id_or_path)

                        if hasattr(model, "to"):
                            model = model.to(device)
                        if hasattr(model, "eval"):
                            model.eval()
                        self._pipeline = model
                        self._active_kind = "spar3d"
                        self._active_key = key

                    model = self._pipeline
                    rgba_image = remove_background_fallback(pil_image)

                    effective_remesh = remesh_option if remesh_option != "none" else "none"
                    if effective_remesh != "none":
                        try:
                            import spar3d.models.mesh as _spar_mesh  # type: ignore[import-not-found]

                            if effective_remesh == "triangle" and not getattr(_spar_mesh, "TRIANGLE_REMESH_AVAILABLE", False):
                                effective_remesh = "none"
                            elif effective_remesh == "quad" and not getattr(_spar_mesh, "QUAD_REMESH_AVAILABLE", False):
                                effective_remesh = "none"
                        except Exception:
                            effective_remesh = "none"

                    point_cloud = None
                    if hasattr(model, "run_image"):
                        res = model.run_image(
                            rgba_image,
                            bake_resolution=int(bake_resolution),
                            remesh=effective_remesh,
                            vertex_count=int(target_vertex_count) if target_vertex_count > 0 else -1,
                            return_points=True,
                        )
                        if isinstance(res, tuple) and len(res) >= 2:
                            mesh_obj, point_cloud = res[0], res[1]
                        else:
                            mesh_obj = res
                    elif hasattr(model, "generate_mesh"):
                        mesh_obj = model.generate_mesh(rgba_image)
                    else:
                        mesh_obj = model(rgba_image)

                    if isinstance(mesh_obj, (list, tuple)) and len(mesh_obj) > 0:
                        mesh_obj = mesh_obj[0]

                    mesh_arrays = _extract_trimesh_arrays(mesh_obj)
                    if mesh_arrays["vertices"].shape[0] == 0 or mesh_arrays["faces"].shape[0] == 0:
                        raise Ziggart3DError("SPAR3D produced empty vertices or faces output.")
                    if hasattr(mesh_obj, "export"):
                        mesh_obj.export(str(output_glb_path))
                    else:
                        export_mesh_file(
                            output_glb_path,
                            mesh_arrays["vertices"],
                            mesh_arrays["faces"],
                            mesh_arrays["vertex_colors"],
                            mesh_arrays["normals"],
                        )

                    pc_saved = False
                    if isinstance(point_cloud, dict) and "pointcloud" in point_cloud and torch is not None:
                        try:
                            pc_t = point_cloud["pointcloud"]
                            if hasattr(pc_t, "detach"):
                                pc_np = pc_t.detach().cpu().numpy()
                                if pc_np.ndim == 3:
                                    pc_np = pc_np[0]
                                if pc_np.ndim == 2 and pc_np.shape[1] >= 6:
                                    save_gaussian_ply(
                                        output_ply_path,
                                        pc_np[:, :3].astype(np.float32),
                                        np.clip(pc_np[:, 3:6].astype(np.float32), 0.0, 1.0),
                                    )
                                    pc_saved = True
                        except Exception:
                            pc_saved = False

                    if not pc_saved:
                        if point_cloud is not None and hasattr(point_cloud, "export"):
                            point_cloud.export(str(output_ply_path))
                        else:
                            save_gaussian_ply(
                                output_ply_path,
                                mesh_arrays["vertices"],
                                mesh_arrays["vertex_colors"],
                            )

                    if free_vram_after:
                        self.unload()

                    mesh_arrays["path"] = str(output_glb_path)
                    return output_glb_path, output_ply_path, mesh_arrays
                except Ziggart3DError:
                    if free_vram_after:
                        self.unload()
                    raise
                except Exception as exc:
                    if free_vram_after:
                        self.unload()
                    raise Ziggart3DError(f"SPAR3D inference failed: {exc}") from exc

    def run_hunyuan3d(
        self,
        *,
        pil_image: Image.Image,
        model_variant: str,
        custom_model_path: str,
        steps: int,
        guidance_scale: float,
        octree_resolution: int,
        num_chunks: int,
        generate_texture: bool,
        max_faces: int,
        seed: int,
        unload_comfy_models: bool,
        free_vram_after: bool,
        output_glb_path: Path,
    ) -> tuple[Path, Image.Image, dict[str, Any]]:
        with self._lock:
            validated_custom_model_path = ""
            if custom_model_path and custom_model_path.strip():
                validated_custom_model_path = _validate_3d_model_source(
                    custom_model_path,
                    allowed_repos=_ALLOWED_HUNYUAN3D_REPOS,
                    label="Hunyuan3D",
                )
            _ensure_backend_installed("hy3dgen", auto_install=_runtime_pip_allowed())
            if validated_custom_model_path:
                repo_id = validated_custom_model_path
                subfolder = None
            elif "Turbo" in model_variant:
                repo_id = "tencent/Hunyuan3D-2mini"
                subfolder = "hunyuan3d-dit-v2-mini-turbo"
            elif "2mini" in model_variant:
                repo_id = "tencent/Hunyuan3D-2mini"
                subfolder = "hunyuan3d-dit-v2-mini"
            else:
                repo_id = "tencent/Hunyuan3D-2"
                subfolder = "hunyuan3d-dit-v2-0"

            rgba_image = remove_background_fallback(pil_image)

            key = ("hunyuan3d_shape", repo_id, subfolder)
            already_loaded = self._prepare_vram("hunyuan3d_shape", key, unload_comfy_models)

            _ensure_backend_installed("hy3dgen", auto_install=_runtime_pip_allowed())
            try:
                from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline  # type: ignore[import-not-found]
            except ImportError as exc:
                raise Ziggart3DError(
                    f"hy3dgen (Hunyuan3D-2) import failed ({exc}). "
                    "Runtime git/pip auto-install is disabled unless ZIGGART_ALLOW_RUNTIME_PIP=1. "
                    "Install missing dependencies (pip install -e \".[3d]\") or install from "
                    "https://github.com/Tencent/Hunyuan3D-2 (pip install -e .)."
                ) from exc

            _patch_hy3dgen_dinov2_v5_compat()

            try:
                device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
                dtype = torch.float16 if (torch is not None and device == "cuda") else None

                if not already_loaded:
                    load_kwargs: dict[str, Any] = {"device": device}
                    if dtype is not None:
                        load_kwargs["torch_dtype"] = dtype
                    if subfolder:
                        load_kwargs["subfolder"] = subfolder
                    try:
                        self._pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(repo_id, **load_kwargs)
                    except TypeError:
                        load_kwargs.pop("subfolder", None)
                        self._pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(repo_id, **load_kwargs)
                    self._active_kind = "hunyuan3d_shape"
                    self._active_key = key

                gen = None
                if torch is not None and seed >= 0:
                    gen = torch.Generator(device=device).manual_seed(int(seed))

                shape_out = self._pipeline(
                    image=rgba_image,
                    num_inference_steps=int(steps),
                    guidance_scale=float(guidance_scale),
                    octree_resolution=int(octree_resolution),
                    num_chunks=int(num_chunks),
                    generator=gen,
                    output_type="trimesh",
                )
                mesh_obj = shape_out[0] if isinstance(shape_out, (list, tuple)) else shape_out

                # Optional face simplification before texturing (keeps Paint VRAM low on RTX 3070 Ti)
                try:
                    from hy3dgen.shapegen import FaceReducer  # type: ignore[import-not-found]

                    if max_faces > 0:
                        mesh_obj = FaceReducer()(mesh_obj, max_facenum=int(max_faces))
                except Exception as fr_exc:
                    logger.warning("FaceReducer failed (%s), falling back to decimate_mesh_vertex_clustering", fr_exc)
                    try:
                        v = getattr(mesh_obj, "vertices", None)
                        f = getattr(mesh_obj, "faces", None)
                        if v is not None and f is not None:
                            va = np.asarray(v, dtype=np.float32)
                            fa = np.asarray(f, dtype=np.int32)
                            if len(fa) > max_faces > 0 and len(va) > 0:
                                cols = np.full((len(va), 3), 0.8, dtype=np.float32)
                                sv, sf, _ = decimate_mesh_vertex_clustering(va, fa, cols, max_faces)
                                import trimesh as _tm
                                mesh_obj = _tm.Trimesh(vertices=sv, faces=sf, process=False)
                    except Exception as fb_exc:
                        logger.warning("Fallback decimate_mesh_vertex_clustering also failed: %s", fb_exc)

                if generate_texture:
                    # Sequential VRAM strategy: MUST unload Shape pipeline before loading Paint pipeline
                    self.unload()
                    paint_pipe = None
                    try:
                        from hy3dgen.texgen import Hunyuan3DPaintPipeline  # type: ignore[import-not-found]

                        with _allow_diffusers_custom_pipeline_remote_code():
                            try:
                                paint_pipe = Hunyuan3DPaintPipeline.from_pretrained(
                                    "tencent/Hunyuan3D-2",
                                    trust_remote_code=True,
                                )
                            except TypeError:
                                paint_pipe = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
                        if hasattr(paint_pipe, "enable_model_cpu_offload"):
                            paint_pipe.enable_model_cpu_offload()
                        mesh_obj = paint_pipe(mesh=mesh_obj, image=rgba_image)
                    except ImportError as tex_exc:
                        raise Ziggart3DError(
                            f"Hunyuan3DPaintPipeline could not be imported for texture generation: {tex_exc}"
                        ) from tex_exc
                    finally:
                        if paint_pipe is not None:
                            del paint_pipe
                        gc.collect()
                        empty_accelerator_cache()

                mesh_arrays = _extract_trimesh_arrays(mesh_obj)
                if mesh_arrays["vertices"].shape[0] == 0 or mesh_arrays["faces"].shape[0] == 0:
                    raise Ziggart3DError("Hunyuan3D produced empty vertices or faces output.")
                if hasattr(mesh_obj, "export"):
                    mesh_obj.export(str(output_glb_path))
                else:
                    export_mesh_file(
                        output_glb_path,
                        mesh_arrays["vertices"],
                        mesh_arrays["faces"],
                        mesh_arrays["vertex_colors"],
                        mesh_arrays["normals"],
                    )

                if free_vram_after:
                    self.unload()

                mesh_arrays["path"] = str(output_glb_path)
                return output_glb_path, rgba_image, mesh_arrays
            except Ziggart3DError:
                if free_vram_after:
                    self.unload()
                raise
            except Exception as exc:
                if free_vram_after:
                    self.unload()
                raise Ziggart3DError(f"Hunyuan3D inference failed: {exc}") from exc

    def run_direct3d_v3(
        self,
        *,
        view_images: dict[str, Image.Image],
        coarse_vertices: np.ndarray,
        coarse_faces: np.ndarray,
        coarse_colors: np.ndarray | None,
        model_precision: str,
        resolution: int,
        start_from: str,
        steps: int,
        guidance_scale: float,
        guidance_method: str,
        skip_guidance_last_steps: int,
        speed_mode: str,
        multiview_speed: str,
        max_tokens: int,
        fit_large_meshes: bool,
        sharp_edges: bool,
        target_faces: int,
        color_transfer: str,
        seed: int,
        custom_model_path: str,
        image_encoder_override: str,
        hf_token: str,
        auto_download_weights: bool,
        unload_comfy_models: bool,
        free_vram_after: bool,
        output_mesh_path: Path,
    ) -> tuple[Path, dict[str, Any], str]:
        from .direct3d_v3_backend import run_direct3d_v3_pipeline

        with self._lock:
            clean_custom = str(custom_model_path or "").strip()
            if clean_custom and clean_custom.lower() not in ("true", "false"):
                custom_model_path = _validate_3d_model_source(
                    clean_custom,
                    allowed_repos=_ALLOWED_DIRECT3D_V3_REPOS,
                    label="Direct3D-V3",
                )
            else:
                custom_model_path = ""
            clean_encoder = str(image_encoder_override or "").strip()
            if clean_encoder and clean_encoder.lower() not in ("true", "false"):
                image_encoder_override = _validate_3d_model_source(
                    clean_encoder,
                    allowed_repos=_ALLOWED_DINOV3_REPOS,
                    label="DINOv3 image encoder",
                )
            else:
                image_encoder_override = ""
            self.unload()
            _release_other_ziggart_vram()
            if unload_comfy_models:
                release_comfy_vram()
            try:
                return run_direct3d_v3_pipeline(
                    view_images=view_images,
                    coarse_vertices=coarse_vertices,
                    coarse_faces=coarse_faces,
                    coarse_colors=coarse_colors,
                    model_precision=model_precision,
                    resolution=resolution,
                    start_from=start_from,
                    steps=steps,
                    guidance_scale=guidance_scale,
                    guidance_method=guidance_method,
                    skip_guidance_last_steps=skip_guidance_last_steps,
                    speed_mode=speed_mode,
                    multiview_speed=multiview_speed,
                    max_tokens=max_tokens,
                    fit_large_meshes=fit_large_meshes,
                    sharp_edges=sharp_edges,
                    target_faces=target_faces,
                    color_transfer=color_transfer,
                    seed=seed,
                    custom_model_path=custom_model_path,
                    image_encoder_override=image_encoder_override,
                    hf_token=hf_token,
                    auto_download_weights=auto_download_weights,
                    output_mesh_path=output_mesh_path,
                )
            except Ziggart3DError:
                raise
            except Exception as exc:
                raise Ziggart3DError(f"Direct3D-V3 refinement failed: {exc}") from exc
            finally:
                if free_vram_after:
                    self.unload()


THREED_MANAGER = Ziggart3DModelManager()
atexit.register(THREED_MANAGER.unload)
try:
    _embedded_mod = (
        importlib.import_module(".embedded_model", __package__)
        if __package__
        else importlib.import_module("embedded_model")
    )
    _reg_evictor = getattr(_embedded_mod, "register_vram_evictor", None)
    if callable(_reg_evictor):
        _reg_evictor("3d", lambda: THREED_MANAGER.unload())
except Exception:
    pass


# ---------------------------------------------------------------------------
# ComfyUI Node Definitions
# ---------------------------------------------------------------------------


class ZiggartIdolImageToGaussian:
    """Single-image to 3D Gaussian Splat (.ply) using speridlabs/idol (~7.2 GB VRAM)."""

    DESCRIPTION = (
        "Generates a 3D Gaussian Splat (.ply) from a single image using speridlabs/idol. "
        "Optimized for 8GB-16GB GPUs (like RTX 3070 Ti) by automatically evicting ComfyUI "
        "models before inference and releasing VRAM afterward."
    )
    CATEGORY = "Ziggart/3D"
    FUNCTION = "generate_gaussian"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "ZIGGART_GSPLAT", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("ply_path", "gsplat_data", "preprocessed_image", "preview_image", "camera_json")
    OUTPUT_TOOLTIPS = (
        "Absolute path to the generated 3D Gaussian Splat (.ply) file.",
        "In-memory Gaussian Splat data for ZiggartGaussianToMesh or Ziggart3DTurntableRenderer.",
        "Preprocessed / background-stripped input image.",
        "2x2 multi-angle preview contact sheet of the 3D Gaussian Splat.",
        "Predicted input camera parameters JSON for ZiggartIdolInputCamera.",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Input single image (photo, render, or generated art)."}),
                "mode": (
                    ["synthetic", "real"],
                    {
                        "default": "synthetic",
                        "tooltip": "Use 'synthetic' for AI renders/illustrations and 'real' for real photographs.",
                    },
                ),
                "num_gaussians": (
                    ["262144", "524288", "1048576", "131072", "65536"],
                    {
                        "default": "262144",
                        "tooltip": "Number of 3D Gaussians to generate (262144 is the fast 7.2GB VRAM default).",
                    },
                ),
                "precision": (
                    ["bf16", "fp16", "fp32"],
                    {"default": "bf16", "tooltip": "Inference precision (bf16/fp16 recommended for RTX 3070 Ti)."},
                ),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647, "step": 1}),
                "filename_prefix": ("STRING", {"default": "ziggart_idol_splat"}),
                "unload_comfy_models": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Evict loaded diffusion/VLM models from VRAM before running Idol.",
                    },
                ),
                "free_vram_after": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Unload the Idol pipeline from GPU VRAM immediately after generation.",
                    },
                ),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional foreground mask to apply before 3D reconstruction."}),
                "model_id_or_path": (
                    "STRING",
                    {
                        "default": "speridlabs/idol",
                        "tooltip": "Hugging Face repo ID or local directory path for speridlabs/idol.",
                    },
                ),
                "hf_token": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional Hugging Face token for gated DINOv3 / FLUX.2-dev VAE weights.",
                    },
                ),
                "auto_download_weights": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Automatically download PedroMarinhoDev/Idol-ComfyUI weights if missing.",
                    },
                ),
                "prune_opacity_threshold": (
                    "FLOAT",
                    {
                        "default": 0.05,
                        "min": 0.0,
                        "max": 0.95,
                        "step": 0.01,
                        "tooltip": "Filter out near-transparent Gaussians to clean up floater haze.",
                    },
                ),
            },
        }

    def generate_gaussian(
        self,
        image: Any,
        mode: str = "synthetic",
        num_gaussians: str = "262144",
        precision: str = "bf16",
        seed: int = 42,
        filename_prefix: str = "ziggart_idol_splat",
        unload_comfy_models: bool = True,
        free_vram_after: bool = True,
        mask: Any = None,
        model_id_or_path: str = "speridlabs/idol",
        hf_token: str = "",
        auto_download_weights: bool = True,
        prune_opacity_threshold: float = 0.05,
    ) -> tuple[str, dict[str, Any], Any, Any, str]:
        pil_img = tensor_to_pil(image, mask=mask)
        clean_prefix = str(filename_prefix).strip()
        if not clean_prefix or clean_prefix.lower() in ("true", "false"):
            clean_prefix = "ziggart_idol_splat"
        out_ply = _next_output_path(clean_prefix, "ply")

        clean_model_id = str(model_id_or_path).strip()
        if not clean_model_id or clean_model_id.lower() in ("true", "false"):
            clean_model_id = "speridlabs/idol"

        run_res = THREED_MANAGER.run_idol(
            pil_image=pil_img,
            mode=mode,
            num_gaussians=int(num_gaussians),
            precision=precision,
            seed=int(seed),
            model_id_or_path=clean_model_id,
            hf_token=hf_token,
            unload_comfy_models=bool(unload_comfy_models),
            free_vram_after=bool(free_vram_after),
            output_ply_path=out_ply,
            auto_download_weights=bool(auto_download_weights),
            prune_opacity_threshold=float(prune_opacity_threshold),
        )
        if isinstance(run_res, tuple) and len(run_res) >= 3:
            ply_path, preprocessed_pil, cam_meta = run_res[0], run_res[1], run_res[2]
        else:
            ply_path, preprocessed_pil = run_res[0], run_res[1]
            cam_meta = getattr(THREED_MANAGER, "_last_idol_camera", None)

        if not isinstance(preprocessed_pil, Image.Image):
            preprocessed_pil = tensor_to_pil(preprocessed_pil)

        gsplat_data = load_gaussian_ply(ply_path)
        if float(prune_opacity_threshold) > 0.0:
            gsplat_data = prune_gaussian_splat(gsplat_data, opacity_threshold=float(prune_opacity_threshold))
        cam_dict = _normalize_idol_camera(cam_meta)
        gsplat_data["camera"] = dict(cam_dict)
        camera_json = json.dumps(cam_dict, indent=2)
        preview_tensor = render_4view_contact_sheet(
            positions=gsplat_data["positions"],
            colors=gsplat_data["colors"],
            opacities=gsplat_data["opacities"],
            scales=gsplat_data.get("scales"),
            rotations=gsplat_data.get("rotations"),
        )
        preprocessed_tensor = pil_to_tensor(preprocessed_pil)
        _record_3d_manifest(
            "ZiggartIdolImageToGaussian",
            artifacts=[{"kind": "gaussian_splat", "path": str(ply_path)}],
            metrics={"num_gaussians": int(gsplat_data.get("num_gaussians", len(gsplat_data["positions"])))},
        )
        return (str(ply_path), gsplat_data, preprocessed_tensor, preview_tensor, camera_json)


class ZiggartGaussianToMesh:
    """Convert a 3D Gaussian Splat (.ply or ZIGGART_GSPLAT) into a polygon 3D Mesh (.glb / .obj / .ply)."""

    DESCRIPTION = (
        "Converts an Idol 3D Gaussian Splat (.ply) into a watertight/smoothed polygon 3D Mesh "
        "(.glb, .obj, or .ply) with baked vertex colors and normals. Uses Open3D Poisson/Ball-Pivoting "
        "when available, or a built-in NumPy Gaussian density field surface extractor."
    )
    CATEGORY = "Ziggart/3D"
    FUNCTION = "convert_to_mesh"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "ZIGGART_MESH", "IMAGE")
    RETURN_NAMES = ("mesh_path", "mesh_data", "preview_image")
    OUTPUT_TOOLTIPS = (
        "Absolute path to the exported 3D mesh (.glb, .obj, or .ply).",
        "In-memory mesh dictionary (vertices, faces, vertex_colors, normals).",
        "2x2 shaded multi-angle preview render of the converted mesh.",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "method": (
                    ["auto", "gaussian_density_surface", "open3d_poisson", "open3d_ball_pivoting"],
                    {
                        "default": "auto",
                        "tooltip": "Surface reconstruction backend ('auto' uses Open3D Poisson if installed, else Gaussian density surface extraction).",
                    },
                ),
                "export_format": (
                    ["glb", "obj", "ply"],
                    {"default": "glb", "tooltip": "Output 3D mesh file format."},
                ),
                "opacity_threshold": (
                    "FLOAT",
                    {
                        "default": 0.15,
                        "min": 0.01,
                        "max": 0.95,
                        "step": 0.02,
                        "tooltip": "Filter out low-opacity floater Gaussians before surface extraction.",
                    },
                ),
                "grid_resolution": (
                    "INT",
                    {
                        "default": 112,
                        "min": 32,
                        "max": 256,
                        "step": 16,
                        "tooltip": "Voxel/Octree resolution for surface reconstruction.",
                    },
                ),
                "target_faces": (
                    "INT",
                    {
                        "default": 50000,
                        "min": 1000,
                        "max": 500000,
                        "step": 5000,
                        "tooltip": "Target triangle count after mesh decimation.",
                    },
                ),
                "smoothing_iterations": (
                    "INT",
                    {
                        "default": 3,
                        "min": 0,
                        "max": 15,
                        "step": 1,
                        "tooltip": "Taubin/Laplacian smoothing iterations to remove surface staircase noise.",
                    },
                ),
                "filename_prefix": ("STRING", {"default": "ziggart_idol_mesh"}),
            },
            "optional": {
                "gsplat_data": ("ZIGGART_GSPLAT", {"tooltip": "Gaussian splat data from ZiggartIdolImageToGaussian."}),
                "ply_path": ("STRING", {"default": "", "tooltip": "Or path to an existing .ply Gaussian Splat file."}),
                "invert_y": ("BOOLEAN", {"default": False, "tooltip": "Invert Y-axis if source model is upside down."}),
            },
        }

    def convert_to_mesh(
        self,
        method: str = "auto",
        export_format: str = "glb",
        opacity_threshold: float = 0.15,
        grid_resolution: int = 112,
        target_faces: int = 50000,
        smoothing_iterations: int = 3,
        filename_prefix: str = "ziggart_idol_mesh",
        gsplat_data: dict[str, Any] | None = None,
        ply_path: str = "",
        invert_y: bool = False,
    ) -> tuple[str, dict[str, Any], Any]:
        if gsplat_data is None:
            if not ply_path or not str(ply_path).strip():
                raise ValueError("Provide either 'gsplat_data' or a valid 'ply_path' to convert to a mesh.")
            gsplat_data = load_gaussian_ply(ply_path.strip(), invert_y=invert_y)
        elif invert_y:
            gsplat_data = dict(gsplat_data)
            pos = np.asarray(gsplat_data["positions"]).copy()
            pos[:, 1] = -pos[:, 1]
            pos[:, 2] = -pos[:, 2]
            gsplat_data["positions"] = pos

        mesh_data = convert_gaussian_to_mesh(
            gsplat_data,
            method=method,
            opacity_threshold=float(opacity_threshold),
            grid_resolution=int(grid_resolution),
            target_faces=int(target_faces),
            smoothing_iterations=int(smoothing_iterations),
        )

        verts = mesh_data.get("vertices")
        faces = mesh_data.get("faces")
        if verts is None or faces is None or len(verts) == 0 or len(faces) == 0:
            retry_threshold = max(0.01, float(opacity_threshold) * 0.5)
            mesh_data = convert_gaussian_to_mesh(
                gsplat_data,
                method=method,
                opacity_threshold=retry_threshold,
                grid_resolution=int(grid_resolution),
                target_faces=int(target_faces),
                smoothing_iterations=int(smoothing_iterations),
            )
            verts = mesh_data.get("vertices")
            faces = mesh_data.get("faces")
            if verts is None or faces is None or len(verts) == 0 or len(faces) == 0:
                raise Ziggart3DError(
                    f"ZiggartGaussianToMesh extracted empty geometry "
                    f"(vertices={0 if verts is None else len(verts)}, faces={0 if faces is None else len(faces)}) "
                    f"even after retrying with opacity_threshold={retry_threshold:.3f}. "
                    "Refusing to write an empty mesh file."
                )

        out_path = _next_output_path(filename_prefix, export_format)
        export_mesh_file(
            out_path,
            mesh_data["vertices"],
            mesh_data["faces"],
            mesh_data["vertex_colors"],
            mesh_data["normals"],
        )
        mesh_data["path"] = str(out_path)
        _record_3d_manifest(
            "ZiggartGaussianToMesh",
            artifacts=[{"kind": "mesh", "path": str(out_path)}],
            metrics={"vertices": int(len(mesh_data["vertices"])), "faces": int(len(mesh_data["faces"]))},
        )

        preview_tensor = render_4view_contact_sheet(
            positions=mesh_data["vertices"],
            colors=mesh_data["vertex_colors"],
            faces=mesh_data["faces"],
            normals=mesh_data["normals"],
        )
        return (str(out_path), mesh_data, preview_tensor)


class ZiggartSPAR3DImageToMesh:
    """Single-image to UV-unwrapped textured 3D Mesh (.glb) using Stability AI's SPAR3D (~7 GB VRAM)."""

    DESCRIPTION = (
        "Generates a UV-unwrapped, textured 3D Mesh (.glb) and intermediate point cloud (.ply) "
        "in ~1-2 seconds using Stability AI's SPAR3D. Enables low_vram_mode by default (~7 GB VRAM) "
        "so it runs smoothly on an RTX 3070 Ti."
    )
    CATEGORY = "Ziggart/3D"
    FUNCTION = "generate_mesh"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "ZIGGART_MESH", "STRING", "IMAGE")
    RETURN_NAMES = ("mesh_path", "mesh_data", "point_cloud_ply_path", "preview_image")
    OUTPUT_TOOLTIPS = (
        "Absolute path to the generated textured .glb mesh.",
        "In-memory mesh dictionary for Ziggart3DTurntableRenderer.",
        "Absolute path to SPAR3D's intermediate point cloud (.ply).",
        "2x2 shaded multi-angle preview render of the generated mesh.",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Input image to convert into a textured 3D mesh."}),
                "low_vram_mode": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Reduces peak VRAM from ~10.5 GB to ~7.0 GB (recommended for RTX 3070 Ti).",
                    },
                ),
                "bake_resolution": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 256,
                        "max": 2048,
                        "step": 256,
                        "tooltip": "UV texture bake resolution in pixels.",
                    },
                ),
                "remesh_option": (
                    ["none", "triangle", "quad"],
                    {"default": "none", "tooltip": "Optional remeshing pass on the output topology."},
                ),
                "target_vertex_count": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 200000,
                        "step": 1000,
                        "tooltip": "Target vertex count when remeshing (-1 uses SPAR3D default).",
                    },
                ),
                "filename_prefix": ("STRING", {"default": "ziggart_spar3d_mesh"}),
                "unload_comfy_models": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Evict ComfyUI models from VRAM before running SPAR3D."},
                ),
                "free_vram_after": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Unload SPAR3D from GPU VRAM after mesh generation."},
                ),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional foreground alpha mask."}),
                "model_id_or_path": (
                    "STRING",
                    {
                        "default": "stabilityai/stable-point-aware-3d",
                        "tooltip": "Hugging Face repo ID or local path for SPAR3D weights.",
                    },
                ),
                "hf_token": ("STRING", {"default": "", "tooltip": "Optional Hugging Face access token."}),
            },
        }

    def generate_mesh(
        self,
        image: Any,
        low_vram_mode: bool = True,
        bake_resolution: int = 1024,
        remesh_option: str = "none",
        target_vertex_count: int = -1,
        filename_prefix: str = "ziggart_spar3d_mesh",
        unload_comfy_models: bool = True,
        free_vram_after: bool = True,
        mask: Any = None,
        model_id_or_path: str = "stabilityai/stable-point-aware-3d",
        hf_token: str = "",
    ) -> tuple[str, dict[str, Any], str, Any]:
        pil_img = tensor_to_pil(image, mask=mask)
        clean_prefix = str(filename_prefix).strip()
        if not clean_prefix or clean_prefix.lower() in ("true", "false"):
            clean_prefix = "ziggart_spar3d_mesh"
        if "\x00" in clean_prefix or ":" in clean_prefix or ".." in clean_prefix:
            clean_prefix = "ziggart_spar3d_mesh"
        out_glb = _next_output_path(clean_prefix, "glb")
        out_ply = _next_output_path(f"{clean_prefix}_points", "ply")

        glb_path, ply_path, mesh_data = THREED_MANAGER.run_spar3d(
            pil_image=pil_img,
            model_id_or_path=model_id_or_path.strip() or "stabilityai/stable-point-aware-3d",
            low_vram_mode=bool(low_vram_mode),
            bake_resolution=int(bake_resolution),
            remesh_option=remesh_option,
            target_vertex_count=int(target_vertex_count),
            hf_token=hf_token,
            unload_comfy_models=bool(unload_comfy_models),
            free_vram_after=bool(free_vram_after),
            output_glb_path=out_glb,
            output_ply_path=out_ply,
        )

        preview_tensor = render_4view_contact_sheet(
            positions=mesh_data["vertices"],
            colors=mesh_data["vertex_colors"],
            faces=mesh_data["faces"],
            normals=mesh_data["normals"],
        )
        _record_3d_manifest(
            "ZiggartSPAR3DImageToMesh",
            artifacts=[
                {"kind": "mesh", "path": str(glb_path)},
                {"kind": "point_cloud", "path": str(ply_path)},
            ],
            metrics={"vertices": int(len(mesh_data["vertices"])), "faces": int(len(mesh_data["faces"]))},
        )
        return (str(glb_path), mesh_data, str(ply_path), preview_tensor)


class ZiggartHunyuan3DImageToMesh:
    """Single-image to high-detail 3D Mesh (.glb) using Tencent's Hunyuan3D-2mini (~5.5-6 GB VRAM)."""

    DESCRIPTION = (
        "Generates high-sharpness watertight 3D Meshes (.glb) using Hunyuan3D-2mini (0.6B). "
        "Uses a sequential VRAM pipeline on RTX 3070 Ti: Shape generation (~5.5 GB VRAM) runs first, "
        "and if generate_texture is enabled, Shape is unloaded before Hunyuan3DPaint runs."
    )
    CATEGORY = "Ziggart/3D"
    FUNCTION = "generate_mesh"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "ZIGGART_MESH", "IMAGE", "IMAGE")
    RETURN_NAMES = ("mesh_path", "mesh_data", "preprocessed_image", "preview_image")
    OUTPUT_TOOLTIPS = (
        "Absolute path to the generated .glb 3D mesh.",
        "In-memory mesh dictionary for Ziggart3DTurntableRenderer.",
        "Background-removed RGBA input image used for conditioning.",
        "2x2 shaded multi-angle preview render of the generated mesh.",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Input single image to reconstruct into a 3D mesh."}),
                "model_variant": (
                    [
                        "Hunyuan3D-2mini (0.6B - 6GB VRAM)",
                        "Hunyuan3D-2mini-Turbo (Fast 6GB VRAM)",
                        "Hunyuan3D-2 (Full 10GB+ VRAM)",
                    ],
                    {
                        "default": "Hunyuan3D-2mini (0.6B - 6GB VRAM)",
                        "tooltip": "Hunyuan3D-2mini variants fit comfortably in 6GB-8GB VRAM.",
                    },
                ),
                "steps": ("INT", {"default": 30, "min": 4, "max": 100, "step": 1}),
                "guidance_scale": ("FLOAT", {"default": 5.5, "min": 1.0, "max": 15.0, "step": 0.5}),
                "octree_resolution": (
                    "INT",
                    {
                        "default": 256,
                        "min": 128,
                        "max": 512,
                        "step": 32,
                        "tooltip": "Marching cubes octree resolution (256-380 is ideal for RTX 3070 Ti).",
                    },
                ),
                "num_chunks": (
                    "INT",
                    {
                        "default": 8000,
                        "min": 2000,
                        "max": 50000,
                        "step": 2000,
                        "tooltip": "Volume decoding chunk size (lower values use less peak VRAM).",
                    },
                ),
                "generate_texture": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Sequentially unload Shape model and run Hunyuan3DPaint texture synthesis.",
                    },
                ),
                "max_faces": (
                    "INT",
                    {
                        "default": 40000,
                        "min": 5000,
                        "max": 200000,
                        "step": 5000,
                        "tooltip": "Maximum triangle count after face reduction.",
                    },
                ),
                "seed": ("INT", {"default": 12345, "min": 0, "max": 2147483647, "step": 1}),
                "filename_prefix": ("STRING", {"default": "ziggart_hunyuan3d_mesh"}),
                "unload_comfy_models": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Evict ComfyUI models from VRAM before loading Hunyuan3D."},
                ),
                "free_vram_after": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Unload Hunyuan3D from GPU VRAM after inference."},
                ),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional foreground mask."}),
                "custom_model_path": (
                    "STRING",
                    {"default": "", "tooltip": "Optional local path or custom Hugging Face repo override."},
                ),
            },
        }

    def generate_mesh(
        self,
        image: Any,
        model_variant: str = "Hunyuan3D-2mini (0.6B - 6GB VRAM)",
        steps: int = 30,
        guidance_scale: float = 5.5,
        octree_resolution: int = 256,
        num_chunks: int = 8000,
        generate_texture: bool = False,
        max_faces: int = 40000,
        seed: int = 12345,
        filename_prefix: str = "ziggart_hunyuan3d_mesh",
        unload_comfy_models: bool = True,
        free_vram_after: bool = True,
        mask: Any = None,
        custom_model_path: str = "",
    ) -> tuple[str, dict[str, Any], Any, Any]:
        pil_img = tensor_to_pil(image, mask=mask)
        clean_prefix = str(filename_prefix).strip()
        if not clean_prefix or clean_prefix.lower() in ("true", "false"):
            clean_prefix = "ziggart_hunyuan3d_mesh"
        out_glb = _next_output_path(clean_prefix, "glb")

        clean_custom = str(custom_model_path).strip()
        if clean_custom.lower() in ("true", "false"):
            clean_custom = ""

        glb_path, rgba_pil, mesh_data = THREED_MANAGER.run_hunyuan3d(
            pil_image=pil_img,
            model_variant=model_variant,
            custom_model_path=clean_custom,
            steps=int(steps),
            guidance_scale=float(guidance_scale),
            octree_resolution=int(octree_resolution),
            num_chunks=int(num_chunks),
            generate_texture=bool(generate_texture),
            max_faces=int(max_faces),
            seed=int(seed),
            unload_comfy_models=bool(unload_comfy_models),
            free_vram_after=bool(free_vram_after),
            output_glb_path=out_glb,
        )

        preprocessed_tensor = pil_to_tensor(rgba_pil)
        preview_tensor = render_4view_contact_sheet(
            positions=mesh_data["vertices"],
            colors=mesh_data["vertex_colors"],
            faces=mesh_data["faces"],
            normals=mesh_data["normals"],
        )
        _record_3d_manifest(
            "ZiggartHunyuan3DImageToMesh",
            artifacts=[{"kind": "mesh", "path": str(glb_path)}],
            metrics={"vertices": int(len(mesh_data["vertices"])), "faces": int(len(mesh_data["faces"]))},
        )
        return (str(glb_path), mesh_data, preprocessed_tensor, preview_tensor)


class Ziggart3DTurntableRenderer:
    """Render turntable IMAGE and MASK batches from a ZIGGART_GSPLAT or ZIGGART_MESH."""

    DESCRIPTION = (
        "Renders single or multi-frame 360-degree turntable IMAGE and MASK batches from "
        "either a 3D Gaussian Splat (ZIGGART_GSPLAT / .ply) or a 3D Mesh (ZIGGART_MESH) "
        "so you can pipe 3D views directly into KSampler, ControlNet, or video nodes."
    )
    CATEGORY = "Ziggart/3D"
    FUNCTION = "render_turntable"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("images", "masks")
    OUTPUT_TOOLTIPS = (
        "Rendered turntable frames as a ComfyUI IMAGE batch [N, H, W, 3].",
        "Foreground alpha masks for each rendered frame [N, H, W].",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "num_frames": ("INT", {"default": 8, "min": 1, "max": 120, "step": 1}),
                "azimuth_start": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 5.0}),
                "azimuth_sweep": ("FLOAT", {"default": 360.0, "min": -360.0, "max": 360.0, "step": 15.0}),
                "elevation": ("FLOAT", {"default": 20.0, "min": -89.0, "max": 89.0, "step": 5.0}),
                "resolution": ("INT", {"default": 512, "min": 128, "max": 1536, "step": 64}),
                "point_radius": ("INT", {"default": 2, "min": 1, "max": 4, "step": 1}),
            },
            "optional": {
                "gsplat_data": ("ZIGGART_GSPLAT",),
                "mesh_data": ("ZIGGART_MESH",),
                "ply_path": ("STRING", {"default": ""}),
                "mesh_path": ("STRING", {"default": "", "tooltip": "Optional path to a .glb, .obj, or mesh file to render directly."}),
                "vrm_path": ("STRING", {"forceInput": True, "tooltip": "Optional .vrm/.glb path from ZiggartVRMAssembler or ZiggartAutoRigger."}),
                "invert_y": ("BOOLEAN", {"default": False, "tooltip": "Invert Y-axis if model is upside down."}),
            },
        }

    def render_turntable(
        self,
        num_frames: int = 8,
        azimuth_start: float = 0.0,
        azimuth_sweep: float = 360.0,
        elevation: float = 20.0,
        resolution: int = 512,
        point_radius: int = 2,
        gsplat_data: dict[str, Any] | None = None,
        mesh_data: dict[str, Any] | None = None,
        ply_path: str = "",
        mesh_path: str = "",
        vrm_path: str = "",
        invert_y: bool = False,
    ) -> tuple[Any, Any]:
        if mesh_data is None:
            if vrm_path and str(vrm_path).strip():
                mesh_data = load_mesh_file(vrm_path)
            elif mesh_path and str(mesh_path).strip():
                mesh_data = load_mesh_file(mesh_path)

        if mesh_data is not None:
            positions = mesh_data["vertices"]
            colors = mesh_data["vertex_colors"]
            faces = mesh_data.get("faces")
            normals = mesh_data.get("normals")
            opacities = None
            scales = None
            rotations = None
            if invert_y:
                positions = np.asarray(positions).copy()
                positions[:, 1] = -positions[:, 1]
                positions[:, 2] = -positions[:, 2]
                if normals is not None:
                    normals = np.asarray(normals).copy()
                    normals[:, 1] = -normals[:, 1]
                    normals[:, 2] = -normals[:, 2]
        else:
            if gsplat_data is None:
                if not ply_path or not str(ply_path).strip():
                    raise ValueError(
                        "Connect 'gsplat_data', 'mesh_data', or provide a 'ply_path', 'mesh_path', or 'vrm_path' to render."
                    )
                gsplat_data = load_gaussian_ply(ply_path.strip(), invert_y=invert_y)
            elif invert_y:
                gsplat_data = dict(gsplat_data)
                pos = np.asarray(gsplat_data["positions"]).copy()
                pos[:, 1] = -pos[:, 1]
                pos[:, 2] = -pos[:, 2]
                gsplat_data["positions"] = pos
                if gsplat_data.get("rotations") is not None:
                    gsplat_data["rotations"] = _invert_y_rotations(gsplat_data["rotations"])
            positions = gsplat_data["positions"]
            colors = gsplat_data["colors"]
            faces = None
            normals = None
            opacities = gsplat_data.get("opacities")
            scales = gsplat_data.get("scales")
            rotations = gsplat_data.get("rotations")

        frames_count = max(1, int(num_frames))
        frames_rgb = []
        frames_mask = []
        for idx in range(frames_count):
            step_angle = float(azimuth_start) + (float(azimuth_sweep) * idx / float(frames_count))
            rgb, m = render_3d_view(
                positions=positions,
                colors=colors,
                faces=faces,
                normals=normals,
                opacities=opacities,
                scales=scales,
                rotations=rotations,
                azimuth_deg=step_angle,
                elevation_deg=float(elevation),
                resolution=int(resolution),
                point_radius=int(point_radius),
            )
            frames_rgb.append(rgb)
            frames_mask.append(m)

        batch_rgb = np.stack(frames_rgb, axis=0).astype(np.float32)
        batch_mask = np.stack(frames_mask, axis=0).astype(np.float32)
        if torch is not None:
            return (torch.from_numpy(batch_rgb), torch.from_numpy(batch_mask))
        return (batch_rgb, batch_mask)


class ZiggartIdolPreprocess:
    """Preprocess single input image for Idol (crop framing, square padding, and background matting)."""

    DESCRIPTION = (
        "Preprocesses input images specifically for Idol/TripoSplat 3D generation. "
        "Performs foreground segmentation and applies either synthetic "
        "(1.2x tight crop) or real photo (1.7x contextual crop) framing onto a 1024x1024 canvas."
    )
    CATEGORY = "Ziggart/3D"
    FUNCTION = "preprocess_image"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    OUTPUT_TOOLTIPS = (
        "Preprocessed 1024x1024 square image ready for Idol / TripoSplat conditioning.",
        "Alpha mask corresponding to the cropped and centered object.",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Input image (photo, AI render, or character drawing)."}),
                "mode": (
                    ["synthetic", "real"],
                    {
                        "default": "synthetic",
                        "tooltip": "'synthetic' applies a tighter ~1.2x bounding box; 'real' applies a wider ~1.7x crop.",
                    },
                ),
                "remove_background": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Automatically remove background if image does not have alpha."},
                ),
                "background_color": (
                    ["black", "white", "transparent"],
                    {"default": "black", "tooltip": "Background color for padding to 1024x1024 square."},
                ),
                "crop_padding": (
                    "FLOAT",
                    {"default": 1.2, "min": 1.0, "max": 3.0, "step": 0.05, "tooltip": "Custom bounding box multiplier."},
                ),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional manual foreground mask."}),
            },
        }

    def preprocess_image(
        self,
        image: Any,
        mode: str = "synthetic",
        remove_background: bool = True,
        background_color: str = "black",
        crop_padding: float = 1.2,
        mask: Any = None,
    ) -> tuple[Any, Any]:
        pil_img = tensor_to_pil(image, mask=mask)
        if remove_background:
            needs_bg_removal = (
                pil_img.mode != "RGBA"
                or int(np.min(np.asarray(pil_img.split()[-1]))) >= 250
            )
            if needs_bg_removal:
                pil_img = remove_background_fallback(pil_img)

        if pil_img.mode == "RGBA":
            alpha_np = np.asarray(pil_img.split()[-1])
            fg_indices = np.argwhere(alpha_np > 16)
            if fg_indices.size > 0:
                y0, x0 = fg_indices.min(axis=0)
                y1, x1 = fg_indices.max(axis=0) + 1
            else:
                x0, y0, x1, y1 = 0, 0, pil_img.width, pil_img.height
        else:
            x0, y0, x1, y1 = 0, 0, pil_img.width, pil_img.height

        w_box = max(1, x1 - x0)
        h_box = max(1, y1 - y0)
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0

        mult = float(crop_padding) if crop_padding != 1.2 else (1.2 if mode == "synthetic" else 1.7)
        box_side = int(round(max(w_box, h_box) * mult))

        half = box_side / 2.0
        src_x0 = int(round(cx - half))
        src_y0 = int(round(cy - half))
        src_x1 = src_x0 + box_side
        src_y1 = src_y0 + box_side

        target_size = 1024
        if background_color == "white":
            bg_tuple = (255, 255, 255, 255)
        elif background_color == "transparent":
            bg_tuple = (0, 0, 0, 0)
        else:
            bg_tuple = (0, 0, 0, 255)

        square_canvas = Image.new("RGBA", (box_side, box_side), bg_tuple)
        mask_canvas = Image.new("L", (box_side, box_side), 0)
        paste_x = max(0, -src_x0)
        paste_y = max(0, -src_y0)
        crop_src_x0 = max(0, src_x0)
        crop_src_y0 = max(0, src_y0)
        crop_src_x1 = min(pil_img.width, src_x1)
        crop_src_y1 = min(pil_img.height, src_y1)

        if crop_src_x1 > crop_src_x0 and crop_src_y1 > crop_src_y0:
            region = pil_img.crop((crop_src_x0, crop_src_y0, crop_src_x1, crop_src_y1))
            square_canvas.paste(region, (paste_x, paste_y), mask=region if region.mode == "RGBA" else None)
            if region.mode == "RGBA":
                mask_canvas.paste(region.split()[-1], (paste_x, paste_y))
            else:
                mask_canvas.paste(Image.new("L", region.size, 255), (paste_x, paste_y))

        final_img = square_canvas.resize((target_size, target_size), Image.Resampling.LANCZOS)
        final_mask_img = mask_canvas.resize((target_size, target_size), Image.Resampling.LANCZOS)
        final_alpha = np.asarray(final_mask_img, dtype=np.float32) / 255.0
        if background_color == "transparent":
            arr = np.asarray(final_img, dtype=np.float32) / 255.0
            rgb = arr[..., :3]
            alpha = arr[..., 3:4]
            comp = rgb * alpha
            out = np.clip(comp, 0.0, 1.0)[None, ...]
            img_tensor = torch.from_numpy(out) if torch is not None else out
        else:
            final_img = final_img.convert("RGB")
            img_tensor = pil_to_tensor(final_img)
        mask_tensor = final_alpha[None, ...]
        if torch is not None:
            mask_tensor = torch.from_numpy(mask_tensor)
        return (img_tensor, mask_tensor)


class ZiggartIdolInputCamera:
    """Extract or define the predicted input camera perspective for Idol 3D generations."""

    DESCRIPTION = (
        "Extracts and controls the 3D camera viewpoints predicted by Idol alongside the generated object. "
        "Allows direct chaining of predicted camera azimuth, elevation, and FOV into Ziggart3DTurntableRenderer "
        "so turntable rotations begin aligned with the original input photograph."
    )
    CATEGORY = "Ziggart/3D"
    FUNCTION = "get_camera_params"
    RETURN_TYPES = ("FLOAT", "FLOAT", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("azimuth", "elevation", "fov", "distance", "camera_info")
    OUTPUT_TOOLTIPS = (
        "Camera azimuth (yaw) angle in degrees.",
        "Camera elevation (pitch) angle in degrees.",
        "Camera field of view in degrees.",
        "Camera distance / radius from the 3D scene center.",
        "Formatted JSON camera configuration string.",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "azimuth": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 1.0, "tooltip": "Camera azimuth / yaw angle in degrees."}),
                "elevation": ("FLOAT", {"default": 15.0, "min": -90.0, "max": 90.0, "step": 1.0, "tooltip": "Camera elevation / pitch angle in degrees."}),
                "fov": ("FLOAT", {"default": 40.0, "min": 10.0, "max": 120.0, "step": 1.0, "tooltip": "Field of view angle in degrees."}),
                "distance": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 10.0, "step": 0.1, "tooltip": "Camera radius / distance from scene center."}),
            },
            "optional": {
                "camera_json": ("STRING", {"default": "", "tooltip": "Optional raw JSON camera dict from Idol pipeline output."}),
                "gsplat_data": ("ZIGGART_GSPLAT", {"tooltip": "Optional Gaussian Splat output from ZiggartIdolImageToGaussian carrying predicted camera metadata."}),
            },
        }

    def get_camera_params(
        self,
        azimuth: float = 0.0,
        elevation: float = 15.0,
        fov: float = 40.0,
        distance: float = 2.0,
        camera_json: str = "",
        gsplat_data: dict[str, Any] | None = None,
    ) -> tuple[float, float, float, float, str]:
        az, el, f_val, dist = float(azimuth), float(elevation), float(fov), float(distance)
        if camera_json and camera_json.strip():
            try:
                parsed = json.loads(camera_json.strip())
                if isinstance(parsed, dict):
                    az = float(parsed.get("azimuth", parsed.get("yaw", az)))
                    el = float(parsed.get("elevation", parsed.get("pitch", el)))
                    f_val = float(parsed.get("fov", f_val))
                    dist = float(parsed.get("distance", parsed.get("radius", dist)))
            except Exception:
                pass
        elif isinstance(gsplat_data, dict):
            cam = gsplat_data.get("camera")
            if isinstance(cam, dict) and cam:
                az = float(cam.get("azimuth", cam.get("yaw", az)))
                el = float(cam.get("elevation", cam.get("pitch", el)))
                f_val = float(cam.get("fov", f_val))
                dist = float(cam.get("distance", cam.get("radius", dist)))

        info_dict = {
            "azimuth": az,
            "elevation": el,
            "fov": f_val,
            "distance": dist,
        }
        return (az, el, f_val, dist, json.dumps(info_dict, indent=2))


class ZiggartIdolPruneSplat:
    """Filter out near-transparent / low-opacity floaters from 3D Gaussian Splats."""

    DESCRIPTION = (
        "Removes low-opacity and stray Gaussians from an Idol 3D Gaussian Splat (.ply or in-memory data). "
        "Eliminates cloudy haze, reduces export file sizes, and produces cleaner polygon meshes."
    )
    CATEGORY = "Ziggart/3D"
    FUNCTION = "prune_splat"
    RETURN_TYPES = ("STRING", "ZIGGART_GSPLAT", "IMAGE")
    RETURN_NAMES = ("ply_path", "gsplat_data", "preview_image")
    OUTPUT_TOOLTIPS = (
        "Path to the saved pruned .ply file.",
        "Cleaned in-memory Gaussian Splat data.",
        "Updated 4-view preview contact sheet.",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "opacity_threshold": (
                    "FLOAT",
                    {"default": 0.05, "min": 0.0, "max": 0.99, "step": 0.01, "tooltip": "Gaussians with opacity below this value will be pruned."},
                ),
                "save_cleaned_ply": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Save the cleaned splat to a new .ply file in the output directory."},
                ),
                "filename_prefix": ("STRING", {"default": "ziggart_pruned_splat"}),
            },
            "optional": {
                "gsplat_data": ("ZIGGART_GSPLAT", {"tooltip": "In-memory 3D Gaussian Splat dictionary from Idol."}),
                "ply_path": ("STRING", {"default": "", "tooltip": "Path to an existing .ply file."}),
            },
        }

    def prune_splat(
        self,
        opacity_threshold: float = 0.05,
        save_cleaned_ply: bool = True,
        filename_prefix: str = "ziggart_pruned_splat",
        gsplat_data: dict[str, Any] | None = None,
        ply_path: str = "",
    ) -> tuple[str, dict[str, Any], Any]:
        if gsplat_data is None:
            if not ply_path or not Path(ply_path.strip()).is_file():
                raise ValueError("Must provide either 'gsplat_data' or a valid 'ply_path'.")
            gsplat_data = load_gaussian_ply(ply_path.strip())

        cleaned = prune_gaussian_splat(gsplat_data, opacity_threshold=float(opacity_threshold))

        out_ply_str = gsplat_data.get("ply_path", "")
        if save_cleaned_ply:
            clean_prefix = str(filename_prefix).strip() or "ziggart_pruned_splat"
            out_ply = _next_output_path(clean_prefix, "ply")
            save_gaussian_ply(
                out_ply,
                positions=cleaned["positions"],
                colors=cleaned["colors"],
                opacities=cleaned.get("opacities"),
                scales=cleaned.get("scales"),
                rotations=cleaned.get("rotations"),
            )
            out_ply_str = str(out_ply)
            cleaned["ply_path"] = out_ply_str

        preview = render_4view_contact_sheet(
            positions=cleaned["positions"],
            colors=cleaned["colors"],
            opacities=cleaned.get("opacities"),
            scales=cleaned.get("scales"),
            rotations=cleaned.get("rotations"),
        )
        if out_ply_str:
            _record_3d_manifest(
                "ZiggartIdolPruneSplat",
                artifacts=[{"kind": "gaussian_splat", "path": out_ply_str}],
                metrics={"num_gaussians": int(cleaned.get("num_gaussians", len(cleaned["positions"])))},
            )
        return (out_ply_str, cleaned, preview)


class Ziggart3DModelDownloader:
    """Inspect and automatically download weights for 3D suite models (Idol, SPAR3D, Hunyuan3D)."""

    DESCRIPTION = (
        "Checks local cache status and pre-downloads weights for 3D generation pipelines "
        "(PedroMarinhoDev/Idol-ComfyUI, VAST-AI/TripoSplat, BiRefNet) into persistent model directories."
    )
    CATEGORY = "Ziggart/3D"
    FUNCTION = "download_models"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("manifest_json",)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "download_idol_fp16": ("BOOLEAN", {"default": True, "tooltip": "Download Idol fp16 denoiser + VAE (~1.3 GB)."}),
                "download_idol_fp32": ("BOOLEAN", {"default": False, "tooltip": "Download Idol fp32 denoiser + VAE (~2.6 GB)."}),
                "download_triposplat_aux": ("BOOLEAN", {"default": True, "tooltip": "Download DINOv3 ViT-H and Flux2 VAE (~1.2 GB)."}),
                "download_birefnet": ("BOOLEAN", {"default": False, "tooltip": "Download BiRefNet background matting (~0.85 GB)."}),
                "force_redownload": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "hf_token": ("STRING", {"default": "", "tooltip": "Optional Hugging Face authentication token."}),
                "download_direct3d_v3_int8": (
                    ["none", "1536_only", "1024_only", "all_stages"],
                    {
                        "default": "none",
                        "tooltip": "Download MostAadTech/Direct3D-V3-int8 (~1.3 GB/stage, 8GB VRAM friendly).",
                    },
                ),
                "download_direct3d_v3_fp16": (
                    ["none", "1536_only", "1024_only", "all_stages"],
                    {
                        "default": "none",
                        "tooltip": "Download official wushuang98/Direct3D-V3 weights (~5.0 GB/stage).",
                    },
                ),
            },
        }

    def download_models(
        self,
        download_idol_fp16: bool = True,
        download_idol_fp32: bool = False,
        download_triposplat_aux: bool = True,
        download_birefnet: bool = False,
        force_redownload: bool = False,
        hf_token: str = "",
        download_direct3d_v3_int8: str = "none",
        download_direct3d_v3_fp16: str = "none",
    ) -> tuple[str]:
        keys = []
        if download_idol_fp16:
            keys.extend(["idol_denoiser_fp16", "idol_vae_fp16"])
        if download_idol_fp32:
            keys.extend(["idol_denoiser_fp32", "idol_vae_fp32"])
        if download_triposplat_aux:
            keys.extend(["triposplat_dino", "triposplat_flux2_vae"])
        if download_birefnet:
            keys.append("birefnet_matting")

        status_dict: dict[str, Any] = {}
        total_size_mb = 0.0
        for k in keys:
            p = find_or_download_idol_weight(
                k,
                auto_download=True,
                force_redownload=force_redownload,
                hf_token=hf_token,
            )
            if p is not None and p.is_file():
                sz = round(p.stat().st_size / (1024 * 1024), 2)
                total_size_mb += sz
                status_dict[k] = {"status": "ready", "path": str(p), "size_mb": sz}
            else:
                status_dict[k] = {"status": "error_or_missing", "spec": IDOL_MODEL_REGISTRY.get(k)}

        stage_map = {
            "1536_only": (1536,),
            "1024_only": (1024,),
            "all_stages": (512, 1024, 1536),
        }
        for var, sel in (("int8", download_direct3d_v3_int8), ("fp16", download_direct3d_v3_fp16)):
            if sel in stage_map:
                from .direct3d_v3_backend import download_direct3d_v3_files

                d3d_res = download_direct3d_v3_files(
                    variant=var,
                    stages=stage_map[sel],
                    force_redownload=force_redownload,
                    hf_token=hf_token,
                )
                total_size_mb += float(d3d_res.get("total_size_mb", 0.0))
                status_dict[f"direct3d_v3_{var}"] = d3d_res

        summary = {
            "cached_models": status_dict,
            "total_size_mb": round(total_size_mb, 2),
            "all_ready": all(v.get("status") == "ready" for v in status_dict.values()),
        }
        return (json.dumps(summary, indent=2),)


class Ziggart3DTurntableGifSaver:
    """Save 3D turntable frame batch as an animated GIF with direct Discord node compatibility."""

    DESCRIPTION = (
        "Converts a 3D turntable frame batch into an optimized animated GIF showing 360-degree rotation. "
        "Saves the .gif file to disk and outputs both the IMAGE frame tensor and the absolute GIF path so you "
        "can directly connect it to Discord webhook / bot nodes."
    )
    CATEGORY = "Ziggart/3D"
    FUNCTION = "save_turntable_gif"
    OUTPUT_NODE = True
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "gif_path", "filename")
    OUTPUT_TOOLTIPS = (
        "Rendered frame batch [N, H, W, 3] for downstream image/animation nodes (including Discord image inputs).",
        "Absolute path to the saved .gif file on disk for Discord webhook attachments and file uploaders.",
        "Filename of the saved GIF relative to ComfyUI output directory.",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Rendered turntable frame batch [N, H, W, 3] from Ziggart3DTurntableRenderer."}),
                "fps": ("INT", {"default": 12, "min": 1, "max": 60, "step": 1, "tooltip": "Playback frames per second (12-15 fps recommended)."}),
                "filename_prefix": ("STRING", {"default": "ziggart_3d_turntable"}),
                "loop_count": ("INT", {"default": 0, "min": 0, "max": 100, "step": 1, "tooltip": "0 = infinite loop."}),
                "ping_pong": ("BOOLEAN", {"default": False, "tooltip": "Play forward then backward for an oscillating 3D turn."}),
                "background": (
                    ["original", "transparent", "white", "black"],
                    {"default": "original", "tooltip": "Composite frames against a clean background using alpha mask."},
                ),
                "max_dimension": (
                    "INT",
                    {"default": 512, "min": 0, "max": 2048, "step": 64, "tooltip": "0 to keep full resolution; 512 or 384 recommended for Discord limits."},
                ),
                "optimize_for_discord": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Quantizes palette & compresses frames to fit Discord webhook size limits (free tier 10MB/25MB)."},
                ),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional alpha mask batch [N, H, W] from Ziggart3DTurntableRenderer."}),
            },
        }

    def save_turntable_gif(
        self,
        images: Any,
        fps: int = 12,
        filename_prefix: str = "ziggart_3d_turntable",
        loop_count: int = 0,
        ping_pong: bool = False,
        background: str = "original",
        max_dimension: int = 512,
        optimize_for_discord: bool = True,
        mask: Any = None,
    ) -> dict[str, Any]:
        if hasattr(images, "detach"):
            arr = images.detach().cpu().float().numpy()
        else:
            arr = np.asarray(images, dtype=np.float32)

        if arr.ndim == 3:
            arr = arr[None, ...]
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        if arr.ndim == 4:
            if arr.shape[-1] == 1:
                arr = np.repeat(arr, 3, axis=-1)
            elif arr.shape[-1] >= 4:
                arr = arr[..., :3]
        n_frames = arr.shape[0]

        mask_arr = None
        if mask is not None:
            if hasattr(mask, "detach"):
                mask_arr = mask.detach().cpu().float().numpy()
            else:
                mask_arr = np.asarray(mask, dtype=np.float32)
            mask_arr = np.nan_to_num(mask_arr, nan=0.0, posinf=1.0, neginf=0.0)
            while mask_arr.ndim < 3:
                mask_arr = mask_arr[None, ...]
            if mask_arr.ndim == 4:
                if mask_arr.shape[-1] in (1, 3, 4):
                    mask_arr = mask_arr[..., 0]
                elif mask_arr.shape[1] == 1:
                    mask_arr = mask_arr[:, 0, :, :]
                else:
                    mask_arr = mask_arr[:, ..., 0] if mask_arr.shape[-1] < mask_arr.shape[1] else mask_arr[:, 0, :, :]
            if mask_arr.shape[0] == 1 and n_frames > 1:
                mask_arr = np.repeat(mask_arr, n_frames, axis=0)

        pil_frames: list[Image.Image] = []
        for idx in range(n_frames):
            frame_rgb = np.clip(np.nan_to_num(arr[idx], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            if mask_arr is not None and idx < len(mask_arr):
                frame_m = np.clip(mask_arr[idx], 0.0, 1.0)
                if frame_m.shape != frame_rgb.shape[:2]:
                    m_pil = Image.fromarray((frame_m * 255.0 + 0.5).astype(np.uint8), mode="L")
                    m_pil = m_pil.resize((frame_rgb.shape[1], frame_rgb.shape[0]), Image.Resampling.BILINEAR)
                    frame_m = np.asarray(m_pil, dtype=np.float32) / 255.0

                if background == "transparent":
                    rgba = np.dstack([(frame_rgb * 255.0 + 0.5).astype(np.uint8), (frame_m * 255.0 + 0.5).astype(np.uint8)])
                    pil_frames.append(Image.fromarray(rgba, mode="RGBA"))
                    continue
                elif background == "white":
                    comp = frame_rgb * frame_m[..., None] + 1.0 * (1.0 - frame_m[..., None])
                    pil_frames.append(Image.fromarray((np.clip(comp, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB"))
                    continue
                elif background == "black":
                    comp = frame_rgb * frame_m[..., None]
                    pil_frames.append(Image.fromarray((np.clip(comp, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB"))
                    continue

            pil_frames.append(Image.fromarray((frame_rgb * 255.0 + 0.5).astype(np.uint8), mode="RGB"))

        clean_prefix = str(filename_prefix).strip() or "ziggart_3d_turntable"
        out_gif = _next_output_path(clean_prefix, "gif")

        saved_path = create_animated_gif(
            frames=pil_frames,
            output_path=out_gif,
            fps=int(fps),
            loop_count=int(loop_count),
            ping_pong=bool(ping_pong),
            optimize_for_discord=bool(optimize_for_discord),
            max_dimension=int(max_dimension),
        )

        final_pil_frames = list(pil_frames)
        if ping_pong and len(final_pil_frames) > 2:
            final_pil_frames = final_pil_frames + final_pil_frames[-2:0:-1]
        out_tensors = [np.asarray(f.convert("RGB"), dtype=np.float32) / 255.0 for f in final_pil_frames]
        out_batch = np.stack(out_tensors, axis=0)
        output_tensor = torch.from_numpy(out_batch) if torch is not None else out_batch

        base_out_dir = _get_output_3d_dir("")
        try:
            rel_sub = saved_path.parent.resolve().relative_to(base_out_dir.resolve()).as_posix()
            subfolder = "" if rel_sub == "." else rel_sub
        except Exception:
            subfolder = "ziggart_3d"
        relative_filename = saved_path.name
        ui_info = {
            "images": [
                {
                    "filename": relative_filename,
                    "subfolder": subfolder,
                    "type": "output",
                    "format": "image/gif",
                }
            ]
        }
        _record_3d_manifest(
            "Ziggart3DTurntableGifSaver",
            artifacts=[{"kind": "gif", "path": str(saved_path)}],
            metrics={"frames": int(len(final_pil_frames)), "fps": int(fps)},
        )
        return {"ui": ui_info, "result": (output_tensor, str(saved_path), relative_filename)}


def _load_coarse_mesh_arrays(
    mesh_data: dict[str, Any] | Any | None,
    mesh_path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Load coarse mesh vertices, faces, and optional vertex colors from ZIGGART_MESH or a file path by delegating to load_mesh_file."""
    mesh_dict = None
    if mesh_data is not None:
        if isinstance(mesh_data, dict):
            mesh_dict = mesh_data
        elif isinstance(mesh_data, (str, Path)):
            if not is_allowed_3d_model_path(mesh_data, allowed_suffixes=(".glb", ".gltf", ".ply", ".obj", ".vrm")):
                raise PermissionError(
                    f"Access denied: 3D mesh path '{mesh_data}' is outside allowed ComfyUI directories."
                )
            mesh_dict = load_mesh_file(mesh_data)
        elif isinstance(mesh_data, tuple):
            mesh_dict = {"vertices": mesh_data[0], "faces": mesh_data[1], "vertex_colors": mesh_data[2] if len(mesh_data) > 2 else None}
        else:
            try:
                mesh_dict = _extract_trimesh_arrays(mesh_data)
            except Exception:
                mesh_dict = {"vertices": getattr(mesh_data, "vertices", []), "faces": getattr(mesh_data, "faces", []), "vertex_colors": getattr(mesh_data, "vertex_colors", None)}
    elif mesh_path and str(mesh_path).strip() and str(mesh_path).strip().lower() not in ("true", "false"):
        clean_path = str(mesh_path).strip()
        p = Path(os.path.expandvars(os.path.expanduser(clean_path))).resolve()
        if not is_allowed_3d_model_path(p, allowed_suffixes=(".glb", ".gltf", ".ply", ".obj", ".vrm")):
            raise PermissionError(
                f"Access denied: 3D mesh path '{mesh_path}' is outside allowed ComfyUI directories."
            )
        if p.is_file():
            try:
                import trimesh as _tm
                raw_loaded = _tm.load(str(p), force="mesh", process=False)
                raw_arrs = _extract_trimesh_arrays(raw_loaded)
                raw_verts = np.asarray(raw_arrs.get("vertices", []), dtype=np.float32)
                if len(raw_verts) > 0 and not np.isfinite(raw_verts).all():
                    raise ValueError(f"Coarse mesh '{p}' contains non-finite vertices.")
            except ValueError:
                raise
            except Exception:
                pass
        mesh_dict = load_mesh_file(p)

    if mesh_dict is None or len(mesh_dict.get("vertices", [])) == 0:
        raise ValueError("Connect 'mesh_data' (ZIGGART_MESH) or provide a valid 'mesh_path' (.glb/.obj/.ply).")

    verts = np.asarray(mesh_dict["vertices"], dtype=np.float32)
    faces = np.asarray(mesh_dict["faces"], dtype=np.int32)
    cols = mesh_dict.get("vertex_colors")
    cols_arr = np.asarray(cols, dtype=np.float32) if cols is not None else None
    if len(verts) == 0 or len(faces) == 0:
        raise ValueError("Coarse mesh has no vertices or faces.")
    if not np.isfinite(verts).all():
        raise ValueError("Coarse mesh contains non-finite vertices.")
    return verts, faces, cols_arr


class ZiggartDirect3DV3Refine:
    """Refine a coarse 3D mesh into high-detail geometry using Direct3D-V3 (INT8 Triton / FP16)."""

    DESCRIPTION = (
        "Latent-free native voxel geometry refinement using DreamTechAI Direct3D-V3 & "
        "@MostAadTech W8G32 INT8 weights. Takes a coarse ZIGGART_MESH (from Hunyuan3D, SPAR3D, "
        "or Idol) and its reference image (RGB/RGBA or normal/white-clay map) to reconstruct "
        "crisp 512/1024/1536 surface details on 8GB+ GPUs."
    )
    CATEGORY = "Ziggart/3D"
    FUNCTION = "refine_mesh"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "ZIGGART_MESH", "IMAGE", "STRING")
    RETURN_NAMES = ("mesh_path", "mesh_data", "preview_image", "refinement_info")
    OUTPUT_TOOLTIPS = (
        "Absolute path to the refined 3D mesh (.glb, .obj, or .ply).",
        "Refined in-memory ZIGGART_MESH for Turntable Renderer or Avatar Auto-Rigger.",
        "2x2 shaded multi-angle preview render of the refined mesh.",
        "JSON metadata report (stages, token counts, vertex/face counts, shims).",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Reference RGB/RGBA image, normal map, or white-clay render aligned with the coarse mesh."}),
                "model_precision": (
                    [
                        "int8 (5.9 GB - 8GB VRAM Recommended)",
                        "fp16 (Official DreamTechAI)",
                    ],
                    {
                        "default": "int8 (5.9 GB - 8GB VRAM Recommended)",
                        "tooltip": "INT8 uses MostAadTech/Direct3D-V3-int8 (W8G32 Triton); FP16 uses wushuang98/Direct3D-V3.",
                    },
                ),
                "resolution": (
                    ["512", "1024", "1536"],
                    {
                        "default": "1024",
                        "tooltip": "Target native SDF voxel resolution (1024 balanced, 1536 maximum detail).",
                    },
                ),
                "start_from": (
                    ["same_as_resolution", "512", "1024"],
                    {
                        "default": "same_as_resolution",
                        "tooltip": "Single-stage ('same_as_resolution') loads only 1 denoiser for 8GB VRAM safety.",
                    },
                ),
                "steps": ("INT", {"default": 8, "min": 1, "max": 50, "step": 1, "tooltip": "Denoising steps per stage (8 recommended for INT8, 15 for FP16)."}),
                "guidance_scale": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 15.0, "step": 0.5}),
                "guidance_method": (
                    ["cfg", "apg", "fdg"],
                    {"default": "cfg", "tooltip": "cfg = standard, apg = gentler projected guidance, fdg = boost fine surface creases."},
                ),
                "skip_guidance_last_steps": ("INT", {"default": 0, "min": 0, "max": 10, "step": 1, "tooltip": "Skip uncond pass on the last N steps for extra speed."}),
                "speed_mode": (
                    ["lossless", "fast", "fastest", "off"],
                    {"default": "lossless", "tooltip": "lossless = Triton INT8 + window cache; fast/fastest skip late CFG steps; off = FP16 dequant."},
                ),
                "max_tokens": ("INT", {"default": 150000, "min": 10000, "max": 500000, "step": 10000, "tooltip": "Max occupied voxel patches (~150k fits 8GB VRAM)."}),
                "fit_large_meshes": ("BOOLEAN", {"default": True, "tooltip": "Automatically scale down oversized coarse meshes to fit max_tokens."}),
                "sharp_edges": ("BOOLEAN", {"default": False, "tooltip": "Use Sparse Dual Contouring to preserve hard edges (props/armor/buildings)."}),
                "target_faces": ("INT", {"default": 150000, "min": 0, "max": 2000000, "step": 10000, "tooltip": "Target triangle count after decimation (0 = keep all faces)."}),
                "color_transfer": (
                    ["transfer_from_coarse", "none", "hunyuan3d_paint"],
                    {"default": "transfer_from_coarse", "tooltip": "Project vertex colors from coarse mesh, leave untextured, or run Hunyuan3DPaint sequentially."},
                ),
                "export_format": (["glb", "obj", "ply"], {"default": "glb"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647, "step": 1}),
                "filename_prefix": ("STRING", {"default": "ziggart_direct3d_v3"}),
                "unload_comfy_models": ("BOOLEAN", {"default": True}),
                "free_vram_after": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "mesh_data": ("ZIGGART_MESH", {"tooltip": "Coarse mesh from Hunyuan3D, SPAR3D, or GaussianToMesh."}),
                "mesh_path": ("STRING", {"default": "", "tooltip": "Or path to an existing coarse .glb/.obj/.ply mesh file."}),
                "mask": ("MASK", {"tooltip": "Optional foreground mask if image has no alpha channel."}),
                "custom_model_path": ("STRING", {"default": "", "tooltip": "Optional local directory or Hugging Face repo override."}),
                "image_encoder_override": ("STRING", {"default": "", "tooltip": "Optional DINOv3 ViT-H+ local path or Hugging Face repo override."}),
                "hf_token": ("STRING", {"default": "", "tooltip": "Optional Hugging Face token (for gated DINOv3 access)."}),
                "auto_download_weights": ("BOOLEAN", {"default": True}),
            },
        }

    def refine_mesh(
        self,
        image: Any,
        model_precision: str = "int8 (5.9 GB - 8GB VRAM Recommended)",
        resolution: str = "1024",
        start_from: str = "same_as_resolution",
        steps: int = 8,
        guidance_scale: float = 4.0,
        guidance_method: str = "cfg",
        skip_guidance_last_steps: int = 0,
        speed_mode: str = "lossless",
        max_tokens: int = 150000,
        fit_large_meshes: bool = True,
        sharp_edges: bool = False,
        target_faces: int = 150000,
        color_transfer: str = "transfer_from_coarse",
        export_format: str = "glb",
        seed: int = 42,
        filename_prefix: str = "ziggart_direct3d_v3",
        unload_comfy_models: bool = True,
        free_vram_after: bool = True,
        mesh_data: dict[str, Any] | None = None,
        mesh_path: str = "",
        mask: Any = None,
        custom_model_path: str = "",
        image_encoder_override: str = "",
        hf_token: str = "",
        auto_download_weights: bool = True,
    ) -> tuple[str, dict[str, Any], Any, str]:
        c_verts, c_faces, c_cols = _load_coarse_mesh_arrays(mesh_data, mesh_path)
        front_pil = tensor_to_pil(image, mask=mask)

        clean_prefix = str(filename_prefix).strip()
        if not clean_prefix or clean_prefix.lower() in ("true", "false"):
            clean_prefix = "ziggart_direct3d_v3"
        out_path = _next_output_path(clean_prefix, export_format)

        saved_path, out_mesh, info_json = THREED_MANAGER.run_direct3d_v3(
            view_images={"front": front_pil},
            coarse_vertices=c_verts,
            coarse_faces=c_faces,
            coarse_colors=c_cols,
            model_precision=model_precision,
            resolution=int(resolution),
            start_from=start_from,
            steps=int(steps),
            guidance_scale=float(guidance_scale),
            guidance_method=guidance_method,
            skip_guidance_last_steps=int(skip_guidance_last_steps),
            speed_mode=speed_mode,
            multiview_speed="fast",
            max_tokens=int(max_tokens),
            fit_large_meshes=bool(fit_large_meshes),
            sharp_edges=bool(sharp_edges),
            target_faces=int(target_faces),
            color_transfer=color_transfer,
            seed=int(seed),
            custom_model_path=custom_model_path,
            image_encoder_override=image_encoder_override,
            hf_token=hf_token,
            auto_download_weights=bool(auto_download_weights),
            unload_comfy_models=bool(unload_comfy_models),
            free_vram_after=bool(free_vram_after),
            output_mesh_path=out_path,
        )
        preview = render_4view_contact_sheet(
            positions=out_mesh["vertices"],
            colors=out_mesh["vertex_colors"],
            faces=out_mesh["faces"],
            normals=out_mesh["normals"],
        )
        _record_3d_manifest(
            "ZiggartDirect3DV3Refine",
            artifacts=[{"kind": "mesh", "path": str(saved_path)}],
            metrics={"vertices": int(len(out_mesh["vertices"])), "faces": int(len(out_mesh["faces"]))},
        )
        return (str(saved_path), out_mesh, preview, info_json)


class ZiggartDirect3DV3RefineMultiview:
    """Multiview Direct3D-V3 refinement using front + optional back/left/right/top/bottom views."""

    DESCRIPTION = (
        "Multiview Direct3D-V3 geometry refinement. Blends surface detail across up to 6 camera "
        "views (front, back, left, right, top, bottom) weighted by coarse-mesh patch normals."
    )
    CATEGORY = "Ziggart/3D"
    FUNCTION = "refine_mesh_multiview"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "ZIGGART_MESH", "IMAGE", "STRING")
    RETURN_NAMES = ("mesh_path", "mesh_data", "preview_image", "refinement_info")
    OUTPUT_TOOLTIPS = (
        "Absolute path to the refined 3D mesh (.glb, .obj, or .ply).",
        "Refined in-memory ZIGGART_MESH for Turntable Renderer or Avatar Auto-Rigger.",
        "2x2 shaded multi-angle preview render of the refined mesh.",
        "JSON metadata report (stages, token counts, active views, vertex/face counts).",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        base = ZiggartDirect3DV3Refine.INPUT_TYPES()
        req = dict(base["required"])
        req["multiview_speed"] = (
            ["fast", "standard"],
            {
                "default": "fast",
                "tooltip": "'fast' shares one unconditional guidance pass across all views (~45% faster per extra view).",
            },
        )
        opt = dict(base["optional"])
        for view in ("back", "left", "right", "top", "bottom"):
            opt[f"{view}_image"] = ("IMAGE", {"tooltip": f"Optional {view} view reference image."})
            opt[f"{view}_mask"] = ("MASK", {"tooltip": f"Optional {view} view foreground mask."})
        return {"required": req, "optional": opt}

    def refine_mesh_multiview(
        self,
        image: Any,
        model_precision: str = "int8 (5.9 GB - 8GB VRAM Recommended)",
        resolution: str = "1024",
        start_from: str = "same_as_resolution",
        steps: int = 8,
        guidance_scale: float = 4.0,
        guidance_method: str = "cfg",
        skip_guidance_last_steps: int = 0,
        speed_mode: str = "lossless",
        max_tokens: int = 150000,
        fit_large_meshes: bool = True,
        sharp_edges: bool = False,
        target_faces: int = 150000,
        color_transfer: str = "transfer_from_coarse",
        export_format: str = "glb",
        seed: int = 42,
        filename_prefix: str = "ziggart_direct3d_v3_mv",
        unload_comfy_models: bool = True,
        free_vram_after: bool = True,
        multiview_speed: str = "fast",
        mesh_data: dict[str, Any] | None = None,
        mesh_path: str = "",
        mask: Any = None,
        custom_model_path: str = "",
        image_encoder_override: str = "",
        hf_token: str = "",
        auto_download_weights: bool = True,
        back_image: Any = None,
        back_mask: Any = None,
        left_image: Any = None,
        left_mask: Any = None,
        right_image: Any = None,
        right_mask: Any = None,
        top_image: Any = None,
        top_mask: Any = None,
        bottom_image: Any = None,
        bottom_mask: Any = None,
    ) -> tuple[str, dict[str, Any], Any, str]:
        c_verts, c_faces, c_cols = _load_coarse_mesh_arrays(mesh_data, mesh_path)
        view_images: dict[str, Image.Image] = {"front": tensor_to_pil(image, mask=mask)}
        for vn, img_v, msk_v in (
            ("back", back_image, back_mask),
            ("left", left_image, left_mask),
            ("right", right_image, right_mask),
            ("top", top_image, top_mask),
            ("bottom", bottom_image, bottom_mask),
        ):
            if img_v is not None:
                view_images[vn] = tensor_to_pil(img_v, mask=msk_v)

        clean_prefix = str(filename_prefix).strip()
        if not clean_prefix or clean_prefix.lower() in ("true", "false"):
            clean_prefix = "ziggart_direct3d_v3_mv"
        out_path = _next_output_path(clean_prefix, export_format)

        saved_path, out_mesh, info_json = THREED_MANAGER.run_direct3d_v3(
            view_images=view_images,
            coarse_vertices=c_verts,
            coarse_faces=c_faces,
            coarse_colors=c_cols,
            model_precision=model_precision,
            resolution=int(resolution),
            start_from=start_from,
            steps=int(steps),
            guidance_scale=float(guidance_scale),
            guidance_method=guidance_method,
            skip_guidance_last_steps=int(skip_guidance_last_steps),
            speed_mode=speed_mode,
            multiview_speed=multiview_speed,
            max_tokens=int(max_tokens),
            fit_large_meshes=bool(fit_large_meshes),
            sharp_edges=bool(sharp_edges),
            target_faces=int(target_faces),
            color_transfer=color_transfer,
            seed=int(seed),
            custom_model_path=custom_model_path,
            image_encoder_override=image_encoder_override,
            hf_token=hf_token,
            auto_download_weights=bool(auto_download_weights),
            unload_comfy_models=bool(unload_comfy_models),
            free_vram_after=bool(free_vram_after),
            output_mesh_path=out_path,
        )
        preview = render_4view_contact_sheet(
            positions=out_mesh["vertices"],
            colors=out_mesh["vertex_colors"],
            faces=out_mesh["faces"],
            normals=out_mesh["normals"],
        )
        _record_3d_manifest(
            "ZiggartDirect3DV3RefineMultiview",
            artifacts=[{"kind": "mesh", "path": str(saved_path)}],
            metrics={"vertices": int(len(out_mesh["vertices"])), "faces": int(len(out_mesh["faces"]))},
        )
        return (str(saved_path), out_mesh, preview, info_json)


NODE_CLASS_MAPPINGS = {
    "ZiggartIdolImageToGaussian": ZiggartIdolImageToGaussian,
    "ZiggartIdolPreprocess": ZiggartIdolPreprocess,
    "ZiggartIdolInputCamera": ZiggartIdolInputCamera,
    "ZiggartIdolPruneSplat": ZiggartIdolPruneSplat,
    "Ziggart3DModelDownloader": Ziggart3DModelDownloader,
    "ZiggartGaussianToMesh": ZiggartGaussianToMesh,
    "ZiggartSPAR3DImageToMesh": ZiggartSPAR3DImageToMesh,
    "ZiggartHunyuan3DImageToMesh": ZiggartHunyuan3DImageToMesh,
    "ZiggartDirect3DV3Refine": ZiggartDirect3DV3Refine,
    "ZiggartDirect3DV3RefineMultiview": ZiggartDirect3DV3RefineMultiview,
    "Ziggart3DTurntableRenderer": Ziggart3DTurntableRenderer,
    "Ziggart3DTurntableGifSaver": Ziggart3DTurntableGifSaver,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZiggartIdolImageToGaussian": "Idol Image to 3D Gaussian Splat (PLY)",
    "ZiggartIdolPreprocess": "Idol Image Preprocess (Synthetic / Real Crop)",
    "ZiggartIdolInputCamera": "Idol Predicted Input Camera Extractor",
    "ZiggartIdolPruneSplat": "Idol Gaussian Splat Floater Pruner",
    "Ziggart3DModelDownloader": "3D Model Auto-Downloader & Cache Manager",
    "ZiggartGaussianToMesh": "Convert Idol Gaussian Splat to 3D Mesh (GLB/OBJ)",
    "ZiggartSPAR3DImageToMesh": "SPAR3D Image to 3D Mesh (Fast 7GB VRAM)",
    "ZiggartHunyuan3DImageToMesh": "Hunyuan3D-2mini Image to 3D Mesh (GLB)",
    "ZiggartDirect3DV3Refine": "Direct3D-V3 Refine Mesh (High-Detail 8GB VRAM)",
    "ZiggartDirect3DV3RefineMultiview": "Direct3D-V3 Refine Mesh Multiview (6-View)",
    "Ziggart3DTurntableRenderer": "3D Gaussian / Mesh Turntable Renderer",
    "Ziggart3DTurntableGifSaver": "3D Turntable Animated GIF Saver (Discord Ready)",
}
