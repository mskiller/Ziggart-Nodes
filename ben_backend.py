"""Native pure-PyTorch backend for PramaLLC BEN, BEN2, and BEN3 background removal.

Upstream attribution & licenses:
- BEN (v1): PramaLLC — https://huggingface.co/PramaLLC/BEN (Apache-2.0 License)
- BEN2: PramaLLC — https://huggingface.co/PramaLLC/BEN2 (MIT License)
- BEN3: PramaLLC — https://huggingface.co/PramaLLC/BEN3 & https://backgrounderase.com/research/ben3
  (MIT License; MHFNet multi-hypothesis generator with Meta AI DINOv3 ViT-B/16 encoder)

Adapted for Ziggart-Nodes with:
- Zero external `timm` / `einops` / `cv2` requirements for BEN & BEN2 (pure PyTorch)
- Safe checkpoint loading (`weights_only=True` / `safetensors`) & path-traversal confinement
- Persistent `ComfyUI/models/rembg/` storage with HuggingFace Hub auto-download
- Thread-safe model cache and `ziggart/core/vram.py` auxiliary VRAM eviction
- GPU-friendly two-stage Fast-Foreground-Estimation (`refine_foreground`) & compositing
"""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import threading
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover - allows non-torch inspection
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

try:
    import folder_paths
except Exception:  # pragma: no cover - allows standalone pytest execution
    folder_paths = None  # type: ignore[assignment]

try:
    from .ziggart.core.vram import register_aux_vram_evictor, should_keep_aux_warm
except Exception:  # pragma: no cover
    try:
        from ziggart.core.vram import register_aux_vram_evictor, should_keep_aux_warm  # type: ignore[no-redef]
    except Exception:
        def register_aux_vram_evictor(name: str, fn: Any) -> None:
            return None

        def should_keep_aux_warm(estimated_mb: int = 1500) -> bool:
            return False


REMBG_SUBFOLDER = "rembg"
BEN_INPUT_SIZE = 1024

AUTO_DOWNLOAD_BEN2 = "Auto-download: BEN2_Base.safetensors (PramaLLC/BEN2 — MIT, 380MB)"
AUTO_DOWNLOAD_BEN3 = "Auto-download: ben3.pth (PramaLLC/BEN3 — MIT, DINOv3, 465MB)"
AUTO_DOWNLOAD_BEN1 = "Auto-download: BEN_Base.pth (PramaLLC/BEN — Apache-2.0, 1.13GB)"
DEFAULT_BEN_MODEL_OPTION = AUTO_DOWNLOAD_BEN2

BEN_MODEL_SPECS: dict[str, dict[str, str]] = {
    AUTO_DOWNLOAD_BEN2: {
        "repo_id": "PramaLLC/BEN2",
        "hf_filename": "model.safetensors",
        "local_name": "BEN2_Base.safetensors",
        "arch": "ben_base",
        "version": "BEN2",
    },
    AUTO_DOWNLOAD_BEN3: {
        "repo_id": "PramaLLC/BEN3",
        "hf_filename": "ben3.pth",
        "local_name": "ben3.pth",
        "arch": "ben3",
        "version": "BEN3",
    },
    AUTO_DOWNLOAD_BEN1: {
        "repo_id": "PramaLLC/BEN",
        "hf_filename": "BEN_Base.pth",
        "local_name": "BEN_Base.pth",
        "arch": "ben_base",
        "version": "BEN1",
    },
}

_CHECKPOINT_SUFFIXES = (".safetensors", ".pth", ".pt")
_HEX_COLOR_RE = re.compile(r"^#?(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")

_BEN_CACHE_LOCK = threading.Lock()
_BEN_CACHE: dict[str, Any] = {
    "model": None,
    "arch": None,
    "version": None,
    "key": None,
}


# ---------------------------------------------------------------------------
# Checkpoint Discovery, Confinement & Auto-Download (ComfyUI/models/rembg/)
# ---------------------------------------------------------------------------


def get_rembg_models_dir(create: bool = False) -> Path:
    """Return persistent `ComfyUI/models/rembg/` directory (or `.cache/models_rembg/` standalone)."""
    if folder_paths is not None and hasattr(folder_paths, "models_dir"):
        rembg_dir = Path(folder_paths.models_dir) / REMBG_SUBFOLDER
        if create:
            try:
                rembg_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
        if hasattr(folder_paths, "add_model_folder_path"):
            try:
                folder_paths.add_model_folder_path(REMBG_SUBFOLDER, str(rembg_dir), is_default=True)
            except TypeError:
                try:
                    folder_paths.add_model_folder_path(REMBG_SUBFOLDER, str(rembg_dir))
                except Exception:
                    pass
            except Exception:
                pass
        return rembg_dir

    fallback = Path(__file__).resolve().parent / ".cache" / "models_rembg"
    if create:
        fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def get_ben_search_dirs() -> list[Path]:
    """Return deduplicated list of directories searched for BEN/BEN2/BEN3 checkpoints."""
    dirs: list[Path] = [get_rembg_models_dir(create=False)]
    if folder_paths is not None and hasattr(folder_paths, "models_dir"):
        m_dir = Path(folder_paths.models_dir)
        for sub in ("rembg", "ben", "rmbg"):
            cand = m_dir / sub
            if cand not in dirs:
                dirs.append(cand)
        if hasattr(folder_paths, "get_folder_paths"):
            for folder_key in ("rembg", "ben", "rmbg"):
                try:
                    for extra in folder_paths.get_folder_paths(folder_key) or ():
                        p = Path(extra)
                        if p not in dirs:
                            dirs.append(p)
                except Exception:
                    pass
    return dirs


def _is_within_dir(candidate: Path, base_dir: Path) -> bool:
    try:
        candidate.resolve().relative_to(base_dir.resolve())
        return True
    except (ValueError, OSError):
        return False


def _is_safe_relative_name(name: str) -> bool:
    cleaned = (name or "").strip()
    if not cleaned or cleaned.startswith(("/", "\\")):
        return False
    p = Path(cleaned)
    if p.is_absolute() or p.drive:
        return False
    if ".." in p.parts:
        return False
    return True


def list_ben_model_options() -> list[str]:
    """Return auto-download choices followed by any locally cached BEN checkpoints."""
    options: list[str] = [AUTO_DOWNLOAD_BEN2, AUTO_DOWNLOAD_BEN3, AUTO_DOWNLOAD_BEN1]
    seen_lower = {o.lower() for o in options}
    discovered: list[str] = []

    for directory in get_ben_search_dirs():
        if not directory.is_dir():
            continue
        is_ben_dedicated = directory.name.lower() == "ben"
        try:
            for item in sorted(directory.rglob("*")):
                if not item.is_file() or item.suffix.lower() not in _CHECKPOINT_SUFFIXES:
                    continue
                if not is_ben_dedicated and "ben" not in item.name.lower():
                    continue
                rel = item.relative_to(directory).as_posix()
                if rel.lower() not in seen_lower:
                    seen_lower.add(rel.lower())
                    discovered.append(rel)
        except OSError:
            continue

    return options + sorted(discovered)


def find_cached_ben_checkpoint() -> tuple[Path, str] | None:
    """Return `(path, version)` for the highest-priority BEN checkpoint already on disk."""
    priority = [
        ("BEN2_Base.safetensors", "BEN2"),
        ("ben3.pth", "BEN3"),
        ("ben3.safetensors", "BEN3"),
        ("BEN2_Base.pth", "BEN2"),
        ("BEN_Base.pth", "BEN1"),
    ]
    search_dirs = get_ben_search_dirs()
    for filename, version in priority:
        for d in search_dirs:
            cand = d / filename
            if cand.is_file() and cand.stat().st_size > 0:
                return cand, version
    return None


def _infer_version_from_name(name: str) -> str:
    low = (name or "").lower()
    if "ben3" in low:
        return "BEN3"
    if "ben2" in low:
        return "BEN2"
    return "BEN1"


def _download_hf_checkpoint(
    repo_id: str,
    hf_filename: str,
    dest_path: Path,
    hf_token: str = "",
) -> Path:
    from huggingface_hub import hf_hub_download

    kwargs: dict[str, Any] = {"repo_id": repo_id, "filename": hf_filename}
    tok = (hf_token or "").strip()
    if tok:
        kwargs["token"] = tok

    downloaded = Path(hf_hub_download(**kwargs))
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".{dest_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        shutil.copy2(downloaded, tmp_path)
        os.replace(tmp_path, dest_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return dest_path


def resolve_ben_checkpoint(
    model_name: str = DEFAULT_BEN_MODEL_OPTION,
    *,
    auto_download: bool = True,
    hf_token: str = "",
) -> tuple[Path, str]:
    """Resolve `model_name` to a safe local checkpoint file, downloading into `models/rembg/` if requested."""
    choice = (model_name or DEFAULT_BEN_MODEL_OPTION).strip()
    spec = BEN_MODEL_SPECS.get(choice)
    if spec is None and not _is_safe_relative_name(choice):
        raise ValueError(f"Invalid BEN checkpoint path '{choice}': path traversal and absolute paths are forbidden.")

    search_dirs = get_ben_search_dirs()

    if spec is not None:
        local_name = spec["local_name"]
        for d in search_dirs:
            cand = d / local_name
            if cand.is_file() and cand.stat().st_size > 0:
                return cand, spec["version"]
        if not auto_download:
            raise FileNotFoundError(
                f"BEN checkpoint '{local_name}' not found in {get_rembg_models_dir(create=False)} and auto_download=False."
            )
        dest = get_rembg_models_dir(create=True) / local_name
        logging.info("[Ziggart BEN] Downloading %s/%s -> %s", spec["repo_id"], spec["hf_filename"], dest)
        return _download_hf_checkpoint(spec["repo_id"], spec["hf_filename"], dest, hf_token=hf_token), spec["version"]

    for d in search_dirs:
        if not d.exists():
            continue
        cand = d / choice
        if _is_within_dir(cand, d) and cand.is_file() and cand.suffix.lower() in _CHECKPOINT_SUFFIXES:
            return cand, _infer_version_from_name(cand.name)

    raise FileNotFoundError(
        f"BEN checkpoint '{choice}' not found in {', '.join(str(d) for d in search_dirs)}."
    )


# ---------------------------------------------------------------------------
# Pure-PyTorch BEN / BEN2 Architecture (`BEN_Base`)
# ---------------------------------------------------------------------------


if nn is not None:

    def _to_2tuple(v: int | tuple[int, int]) -> tuple[int, int]:
        if isinstance(v, tuple):
            return v
        return (int(v), int(v))

    def _drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
        if drop_prob == 0.0 or not training:
            return x
        keep_prob = 1.0 - drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor

    class _DropPath(nn.Module):
        def __init__(self, drop_prob: float = 0.0) -> None:
            super().__init__()
            self.drop_prob = float(drop_prob)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return _drop_path(x, self.drop_prob, self.training)

    class Mlp(nn.Module):
        """Multilayer perceptron."""

        def __init__(
            self,
            in_features: int,
            hidden_features: int | None = None,
            out_features: int | None = None,
            act_layer: Any = nn.GELU,
            drop: float = 0.0,
        ) -> None:
            super().__init__()
            out_features = out_features or in_features
            hidden_features = hidden_features or in_features
            self.fc1 = nn.Linear(in_features, hidden_features)
            self.act = act_layer()
            self.fc2 = nn.Linear(hidden_features, out_features)
            self.drop = nn.Dropout(drop)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.fc1(x)
            x = self.act(x)
            x = self.drop(x)
            x = self.fc2(x)
            x = self.drop(x)
            return x

    def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
        b, h, w, c = x.shape
        x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
        return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)

    def window_reverse(windows: torch.Tensor, window_size: int, h: int, w: int) -> torch.Tensor:
        b = int(windows.shape[0] // ((h // window_size) * (w // window_size)))
        x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
        return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)

    class WindowAttention(nn.Module):
        """Window-based multi-head self attention (W-MSA) with relative position bias."""

        def __init__(
            self,
            dim: int,
            window_size: tuple[int, int],
            num_heads: int,
            qkv_bias: bool = True,
            qk_scale: float | None = None,
            attn_drop: float = 0.0,
            proj_drop: float = 0.0,
        ) -> None:
            super().__init__()
            self.dim = dim
            self.window_size = window_size
            self.num_heads = num_heads
            head_dim = dim // num_heads
            self.scale = qk_scale or head_dim ** -0.5

            self.relative_position_bias_table = nn.Parameter(
                torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
            )

            coords_h = torch.arange(self.window_size[0])
            coords_w = torch.arange(self.window_size[1])
            coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
            coords_flatten = torch.flatten(coords, 1)
            relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords[:, :, 0] += self.window_size[0] - 1
            relative_coords[:, :, 1] += self.window_size[1] - 1
            relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
            relative_position_index = relative_coords.sum(-1)
            self.register_buffer("relative_position_index", relative_position_index)

            self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
            self.attn_drop = nn.Dropout(attn_drop)
            self.proj = nn.Linear(dim, dim)
            self.proj_drop = nn.Dropout(proj_drop)

            nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
            self.softmax = nn.Softmax(dim=-1)

        def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            b_, n, c = x.shape
            qkv = self.qkv(x).reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]

            q = q * self.scale
            attn = q @ k.transpose(-2, -1)

            relative_position_bias = self.relative_position_bias_table[
                self.relative_position_index.view(-1)
            ].view(self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
            relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
            attn = attn + relative_position_bias.unsqueeze(0)

            if mask is not None:
                n_w = mask.shape[0]
                attn = attn.view(b_ // n_w, n_w, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
                attn = attn.view(-1, self.num_heads, n, n)
            attn = self.softmax(attn)
            attn = self.attn_drop(attn)

            x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
            x = self.proj(x)
            x = self.proj_drop(x)
            return x

    class SwinTransformerBlock(nn.Module):
        def __init__(
            self,
            dim: int,
            num_heads: int,
            window_size: int = 7,
            shift_size: int = 0,
            mlp_ratio: float = 4.0,
            qkv_bias: bool = True,
            qk_scale: float | None = None,
            drop: float = 0.0,
            attn_drop: float = 0.0,
            drop_path: float = 0.0,
            act_layer: Any = nn.GELU,
            norm_layer: Any = nn.LayerNorm,
        ) -> None:
            super().__init__()
            self.dim = dim
            self.num_heads = num_heads
            self.window_size = window_size
            self.shift_size = shift_size
            self.mlp_ratio = mlp_ratio
            if not (0 <= self.shift_size < self.window_size):
                raise ValueError("shift_size must in 0-window_size")

            self.norm1 = norm_layer(dim)
            self.attn = WindowAttention(
                dim,
                window_size=_to_2tuple(self.window_size),
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                proj_drop=drop,
            )

            self.drop_path = _DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
            self.norm2 = norm_layer(dim)
            mlp_hidden_dim = int(dim * mlp_ratio)
            self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

            self.H: int | None = None
            self.W: int | None = None

        def forward(self, x: torch.Tensor, mask_matrix: torch.Tensor) -> torch.Tensor:
            b, length, c = x.shape
            h, w = int(self.H), int(self.W)  # type: ignore[arg-type]
            if not (length == h * w):
                raise ValueError("input feature has wrong size")

            shortcut = x
            x = self.norm1(x).view(b, h, w, c)

            pad_r = (self.window_size - w % self.window_size) % self.window_size
            pad_b = (self.window_size - h % self.window_size) % self.window_size
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
            _, hp, wp, _ = x.shape

            if self.shift_size > 0:
                shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
                attn_mask = mask_matrix
            else:
                shifted_x = x
                attn_mask = None

            x_windows = window_partition(shifted_x, self.window_size)
            x_windows = x_windows.view(-1, self.window_size * self.window_size, c)

            attn_windows = self.attn(x_windows, mask=attn_mask)
            attn_windows = attn_windows.view(-1, self.window_size, self.window_size, c)
            shifted_x = window_reverse(attn_windows, self.window_size, hp, wp)

            if self.shift_size > 0:
                x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
            else:
                x = shifted_x

            if pad_r > 0 or pad_b > 0:
                x = x[:, :h, :w, :].contiguous()

            x = x.view(b, h * w, c)
            x = shortcut + self.drop_path(x)
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            return x

    class PatchMerging(nn.Module):
        def __init__(self, dim: int, norm_layer: Any = nn.LayerNorm) -> None:
            super().__init__()
            self.dim = dim
            self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
            self.norm = norm_layer(4 * dim)

        def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
            b, length, c = x.shape
            if not (length == h * w):
                raise ValueError("input feature has wrong size")
            x = x.view(b, h, w, c)
            if (h % 2 == 1) or (w % 2 == 1):
                x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2))
            x0 = x[:, 0::2, 0::2, :]
            x1 = x[:, 1::2, 0::2, :]
            x2 = x[:, 0::2, 1::2, :]
            x3 = x[:, 1::2, 1::2, :]
            x = torch.cat([x0, x1, x2, x3], -1).view(b, -1, 4 * c)
            return self.reduction(self.norm(x))

    class BasicLayer(nn.Module):
        def __init__(
            self,
            dim: int,
            depth: int,
            num_heads: int,
            window_size: int = 7,
            mlp_ratio: float = 4.0,
            qkv_bias: bool = True,
            qk_scale: float | None = None,
            drop: float = 0.0,
            attn_drop: float = 0.0,
            drop_path: float | list[float] = 0.0,
            norm_layer: Any = nn.LayerNorm,
            downsample: Any = None,
            use_checkpoint: bool = False,
        ) -> None:
            super().__init__()
            self.window_size = window_size
            self.shift_size = window_size // 2
            self.depth = depth
            self.use_checkpoint = use_checkpoint

            self.blocks = nn.ModuleList(
                [
                    SwinTransformerBlock(
                        dim=dim,
                        num_heads=num_heads,
                        window_size=window_size,
                        shift_size=0 if (i % 2 == 0) else window_size // 2,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        qk_scale=qk_scale,
                        drop=drop,
                        attn_drop=attn_drop,
                        drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                        norm_layer=norm_layer,
                    )
                    for i in range(depth)
                ]
            )
            self.downsample = downsample(dim=dim, norm_layer=norm_layer) if downsample is not None else None

        def forward(self, x: torch.Tensor, h: int, w: int) -> tuple[torch.Tensor, int, int, torch.Tensor, int, int]:
            hp = int(math.ceil(h / self.window_size)) * self.window_size
            wp = int(math.ceil(w / self.window_size)) * self.window_size
            img_mask = torch.zeros((1, hp, wp, 1), device=x.device, dtype=x.dtype)
            h_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            w_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            cnt = 0
            for hs in h_slices:
                for ws in w_slices:
                    img_mask[:, hs, ws, :] = cnt
                    cnt += 1

            mask_windows = window_partition(img_mask, self.window_size).view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)

            for blk in self.blocks:
                blk.H, blk.W = h, w
                x = blk(x, attn_mask)

            if self.downsample is not None:
                x_down = self.downsample(x, h, w)
                wh, ww = (h + 1) // 2, (w + 1) // 2
                return x, h, w, x_down, wh, ww
            return x, h, w, x, h, w

    class PatchEmbed(nn.Module):
        def __init__(
            self,
            patch_size: int = 4,
            in_chans: int = 3,
            embed_dim: int = 96,
            norm_layer: Any = None,
        ) -> None:
            super().__init__()
            patch_tuple = _to_2tuple(patch_size)
            self.patch_size = patch_tuple
            self.in_chans = in_chans
            self.embed_dim = embed_dim
            self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_tuple, stride=patch_tuple)
            self.norm = norm_layer(embed_dim) if norm_layer is not None else None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _, _, h, w = x.size()
            if w % self.patch_size[1] != 0:
                x = F.pad(x, (0, self.patch_size[1] - w % self.patch_size[1]))
            if h % self.patch_size[0] != 0:
                x = F.pad(x, (0, 0, 0, self.patch_size[0] - h % self.patch_size[0]))
            x = self.proj(x)
            if self.norm is not None:
                wh, ww = x.size(2), x.size(3)
                x = self.norm(x.flatten(2).transpose(1, 2)).transpose(1, 2).view(-1, self.embed_dim, wh, ww)
            return x

    class SwinTransformer(nn.Module):
        def __init__(
            self,
            pretrain_img_size: int = 224,
            patch_size: int = 4,
            in_chans: int = 3,
            embed_dim: int = 96,
            depths: list[int] | None = None,
            num_heads: list[int] | None = None,
            window_size: int = 7,
            mlp_ratio: float = 4.0,
            qkv_bias: bool = True,
            qk_scale: float | None = None,
            drop_rate: float = 0.0,
            attn_drop_rate: float = 0.0,
            drop_path_rate: float = 0.2,
            norm_layer: Any = nn.LayerNorm,
            ape: bool = False,
            patch_norm: bool = True,
            out_indices: tuple[int, ...] = (0, 1, 2, 3),
            frozen_stages: int = -1,
            use_checkpoint: bool = False,
        ) -> None:
            super().__init__()
            depths = depths or [2, 2, 6, 2]
            num_heads = num_heads or [3, 6, 12, 24]
            self.pretrain_img_size = pretrain_img_size
            self.num_layers = len(depths)
            self.embed_dim = embed_dim
            self.ape = ape
            self.patch_norm = patch_norm
            self.out_indices = out_indices
            self.frozen_stages = frozen_stages

            self.patch_embed = PatchEmbed(
                patch_size=patch_size,
                in_chans=in_chans,
                embed_dim=embed_dim,
                norm_layer=norm_layer if self.patch_norm else None,
            )
            if self.ape:
                ps_img = _to_2tuple(pretrain_img_size)
                ps_patch = _to_2tuple(patch_size)
                res = [ps_img[0] // ps_patch[0], ps_img[1] // ps_patch[1]]
                self.absolute_pos_embed = nn.Parameter(torch.zeros(1, embed_dim, res[0], res[1]))
                nn.init.trunc_normal_(self.absolute_pos_embed, std=0.02)

            self.pos_drop = nn.Dropout(p=drop_rate)
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

            self.layers = nn.ModuleList()
            for i_layer in range(self.num_layers):
                layer = BasicLayer(
                    dim=int(embed_dim * 2 ** i_layer),
                    depth=depths[i_layer],
                    num_heads=num_heads[i_layer],
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[sum(depths[:i_layer]):sum(depths[: i_layer + 1])],
                    norm_layer=norm_layer,
                    downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                    use_checkpoint=use_checkpoint,
                )
                self.layers.append(layer)

            num_features = [int(embed_dim * 2 ** i) for i in range(self.num_layers)]
            self.num_features = num_features
            for i_layer in out_indices:
                self.add_module(f"norm{i_layer}", norm_layer(num_features[i_layer]))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            x = self.patch_embed(x)
            wh, ww = x.size(2), x.size(3)
            if self.ape:
                abs_pos = F.interpolate(self.absolute_pos_embed, size=(wh, ww), mode="bicubic")
                x = x + abs_pos
            outs: list[torch.Tensor] = [x.contiguous()]
            x = self.pos_drop(x.flatten(2).transpose(1, 2))
            for i in range(self.num_layers):
                layer = self.layers[i]
                x_out, h, w, x, wh, ww = layer(x, wh, ww)
                if i in self.out_indices:
                    norm_layer = getattr(self, f"norm{i}")
                    x_out = norm_layer(x_out)
                    outs.append(x_out.view(-1, h, w, self.num_features[i]).permute(0, 3, 1, 2).contiguous())
            return tuple(outs)

    def _make_cbr(in_dim: int, out_dim: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1), nn.InstanceNorm2d(out_dim), nn.GELU())

    def _make_cbg(in_dim: int, out_dim: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1), nn.InstanceNorm2d(out_dim), nn.GELU())

    def _rescale_to(x: torch.Tensor, scale_factor: float = 2.0, interpolation: str = "nearest") -> torch.Tensor:
        return F.interpolate(x, scale_factor=scale_factor, mode=interpolation)

    def _resize_as(x: torch.Tensor, y: torch.Tensor, interpolation: str = "bilinear") -> torch.Tensor:
        return F.interpolate(x, size=y.shape[-2:], mode=interpolation)

    def _image2patches(x: torch.Tensor) -> torch.Tensor:
        """`b c (2 h) (2 w) -> (4 b) c h w`."""
        b, c, H, W = x.shape
        return x.view(b, c, 2, H // 2, 2, W // 2).permute(2, 4, 0, 1, 3, 5).contiguous().view(4 * b, c, H // 2, W // 2)

    def _patches2image(x: torch.Tensor) -> torch.Tensor:
        """`(4 b) c h w -> b c (2 h) (2 w)`."""
        n, c, h, w = x.shape
        b = n // 4
        return x.view(2, 2, b, c, h, w).permute(2, 3, 0, 4, 1, 5).contiguous().view(b, c, 2 * h, 2 * w)

    class PositionEmbeddingSine:
        def __init__(self, num_pos_feats: int = 64, temperature: int = 10000, normalize: bool = False, scale: float | None = None) -> None:
            self.num_pos_feats = num_pos_feats
            self.temperature = temperature
            self.normalize = normalize
            if scale is not None and not normalize:
                raise ValueError("normalize should be True if scale is passed")
            self.scale = 2 * math.pi if scale is None else scale

        def __call__(self, b: int, h: int, w: int, device: torch.device) -> torch.Tensor:
            not_mask = torch.ones((b, h, w), dtype=torch.bool, device=device)
            y_embed = not_mask.cumsum(dim=1, dtype=torch.float32)
            x_embed = not_mask.cumsum(dim=2, dtype=torch.float32)
            if self.normalize:
                eps = 1e-6
                y_embed = (y_embed - 0.5) / (y_embed[:, -1:, :] + eps) * self.scale
                x_embed = (x_embed - 0.5) / (x_embed[:, :, -1:] + eps) * self.scale

            dim_t = torch.arange(0, self.num_pos_feats, dtype=torch.float32, device=device)
            dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)
            pos_x = x_embed[:, :, :, None] / dim_t
            pos_y = y_embed[:, :, :, None] / dim_t

            pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
            pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
            return torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)

    class MCLM(nn.Module):
        def __init__(self, d_model: int, num_heads: int, pool_ratios: list[int] | None = None) -> None:
            super().__init__()
            self.attention = nn.ModuleList([nn.MultiheadAttention(d_model, num_heads, dropout=0.1) for _ in range(5)])
            self.linear1 = nn.Linear(d_model, d_model * 2)
            self.linear2 = nn.Linear(d_model * 2, d_model)
            self.linear3 = nn.Linear(d_model, d_model * 2)
            self.linear4 = nn.Linear(d_model * 2, d_model)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(0.1)
            self.dropout1 = nn.Dropout(0.1)
            self.dropout2 = nn.Dropout(0.1)
            self.activation = F.gelu
            self.pool_ratios = pool_ratios or [1, 4, 8]
            self.positional_encoding = PositionEmbeddingSine(num_pos_feats=d_model // 2, normalize=True)

        def forward(self, loc: torch.Tensor, glb: torch.Tensor) -> torch.Tensor:
            _, _, h, w = loc.size()
            concated_locs = _patches2image(loc)

            pools = []
            p_poses_list = []
            for pool_ratio in self.pool_ratios:
                tgt_hw = (max(1, round(h / pool_ratio)), max(1, round(w / pool_ratio)))
                pool = F.adaptive_avg_pool2d(concated_locs, tgt_hw)
                pools.append(pool.flatten(2).permute(2, 0, 1))
                pos_emb = self.positional_encoding(pool.shape[0], pool.shape[2], pool.shape[3], device=loc.device)
                p_poses_list.append(pos_emb.flatten(2).permute(2, 0, 1))

            pools_cat = torch.cat(pools, dim=0)
            p_poses = torch.cat(p_poses_list, dim=0).to(dtype=loc.dtype)
            g_pos = self.positional_encoding(glb.shape[0], glb.shape[2], glb.shape[3], device=loc.device)
            g_pos = g_pos.flatten(2).permute(2, 0, 1).to(dtype=loc.dtype)

            g_hw_b_c = glb.flatten(2).permute(2, 0, 1)
            g_hw_b_c = g_hw_b_c + self.dropout1(self.attention[0](g_hw_b_c + g_pos, pools_cat + p_poses, pools_cat)[0])
            g_hw_b_c = self.norm1(g_hw_b_c)
            g_hw_b_c = g_hw_b_c + self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(g_hw_b_c)))))
            g_hw_b_c = self.norm2(g_hw_b_c)

            l_hw_b_c = loc.flatten(2).permute(2, 0, 1)
            gb, gc = g_hw_b_c.shape[1], g_hw_b_c.shape[2]
            _g_hw_b_c = g_hw_b_c.view(h, w, gb, gc)
            sh, sw = h // 2, w // 2
            _g_hw_b_c = _g_hw_b_c.view(2, sh, 2, sw, gb, gc).permute(1, 3, 0, 2, 4, 5).contiguous().view(sh * sw, 4 * gb, gc)

            outputs_re = [
                self.attention[i + 1](_l, _g, _g)[0]
                for i, (_l, _g) in enumerate(zip(l_hw_b_c.chunk(4, dim=1), _g_hw_b_c.chunk(4, dim=1)))
            ]
            l_hw_b_c = l_hw_b_c + self.dropout1(torch.cat(outputs_re, dim=1))
            l_hw_b_c = self.norm1(l_hw_b_c)
            l_hw_b_c = l_hw_b_c + self.dropout2(self.linear4(self.dropout(self.activation(self.linear3(l_hw_b_c)))))
            l_hw_b_c = self.norm2(l_hw_b_c)

            merged = torch.cat((l_hw_b_c, g_hw_b_c), dim=1)
            return merged.permute(1, 2, 0).contiguous().view(merged.shape[1], merged.shape[2], h, w)

    class MCRM(nn.Module):
        def __init__(self, d_model: int, num_heads: int, pool_ratios: list[int] | None = None) -> None:
            super().__init__()
            self.attention = nn.ModuleList([nn.MultiheadAttention(d_model, num_heads, dropout=0.1) for _ in range(4)])
            self.linear3 = nn.Linear(d_model, d_model * 2)
            self.linear4 = nn.Linear(d_model * 2, d_model)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(0.1)
            self.dropout1 = nn.Dropout(0.1)
            self.dropout2 = nn.Dropout(0.1)
            self.sigmoid = nn.Sigmoid()
            self.activation = F.gelu
            self.sal_conv = nn.Conv2d(d_model, 1, 1)
            self.pool_ratios = pool_ratios or [4, 8, 16]

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            _, c, h, w = x.size()
            loc, glb = x.split([4, 1], dim=0)

            patched_glb = _image2patches(glb)
            token_attention_map = self.sigmoid(self.sal_conv(glb))
            token_attention_map = F.interpolate(token_attention_map, size=_patches2image(loc).shape[-2:], mode="nearest")
            loc = loc * _image2patches(token_attention_map)

            pools = []
            for pool_ratio in self.pool_ratios:
                tgt_hw = (max(1, round(h / pool_ratio)), max(1, round(w / pool_ratio)))
                pool = F.adaptive_avg_pool2d(patched_glb, tgt_hw)
                pools.append(pool.flatten(2))

            pools_t = torch.cat(pools, dim=2).permute(0, 2, 1).unsqueeze(2)
            loc_ = loc.flatten(2).permute(0, 2, 1).unsqueeze(2)

            outputs = [self.attention[i](q, pools_t[i], pools_t[i])[0] for i, q in enumerate(loc_.unbind(dim=0))]
            outputs_cat = torch.cat(outputs, dim=1)
            src = loc.view(4, c, -1).permute(2, 0, 1) + self.dropout1(outputs_cat)
            src = self.norm1(src)
            src = src + self.dropout2(self.linear4(self.dropout(self.activation(self.linear3(src)))))
            src = self.norm2(src)
            src = src.permute(1, 2, 0).contiguous().reshape(4, c, h, w)
            glb = glb + F.interpolate(_patches2image(src), size=glb.shape[-2:], mode="nearest")
            return torch.cat((src, glb), dim=0), token_attention_map

    class BEN_Base(nn.Module):
        """Swin-B + Multi-Scale Local-Global Attention network for BEN v1 and BEN2."""

        def __init__(self) -> None:
            super().__init__()
            self.backbone = SwinTransformer(embed_dim=128, depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32], window_size=12)
            emb_dim = 128
            self.sideout5 = nn.Sequential(nn.Conv2d(emb_dim, 1, kernel_size=3, padding=1))
            self.sideout4 = nn.Sequential(nn.Conv2d(emb_dim, 1, kernel_size=3, padding=1))
            self.sideout3 = nn.Sequential(nn.Conv2d(emb_dim, 1, kernel_size=3, padding=1))
            self.sideout2 = nn.Sequential(nn.Conv2d(emb_dim, 1, kernel_size=3, padding=1))
            self.sideout1 = nn.Sequential(nn.Conv2d(emb_dim, 1, kernel_size=3, padding=1))

            self.output5 = _make_cbr(1024, emb_dim)
            self.output4 = _make_cbr(512, emb_dim)
            self.output3 = _make_cbr(256, emb_dim)
            self.output2 = _make_cbr(128, emb_dim)
            self.output1 = _make_cbr(128, emb_dim)

            self.multifieldcrossatt = MCLM(emb_dim, 1, [1, 4, 8])
            self.conv1 = _make_cbr(emb_dim, emb_dim)
            self.conv2 = _make_cbr(emb_dim, emb_dim)
            self.conv3 = _make_cbr(emb_dim, emb_dim)
            self.conv4 = _make_cbr(emb_dim, emb_dim)
            self.dec_blk1 = MCRM(emb_dim, 1, [2, 4, 8])
            self.dec_blk2 = MCRM(emb_dim, 1, [2, 4, 8])
            self.dec_blk3 = MCRM(emb_dim, 1, [2, 4, 8])
            self.dec_blk4 = MCRM(emb_dim, 1, [2, 4, 8])

            self.insmask_head = nn.Sequential(
                nn.Conv2d(emb_dim, 384, kernel_size=3, padding=1),
                nn.InstanceNorm2d(384),
                nn.GELU(),
                nn.Conv2d(384, 384, kernel_size=3, padding=1),
                nn.InstanceNorm2d(384),
                nn.GELU(),
                nn.Conv2d(384, emb_dim, kernel_size=3, padding=1),
            )
            self.shallow = nn.Sequential(nn.Conv2d(3, emb_dim, kernel_size=3, padding=1))
            self.upsample1 = _make_cbg(emb_dim, emb_dim)
            self.upsample2 = _make_cbg(emb_dim, emb_dim)
            self.output = nn.Sequential(nn.Conv2d(emb_dim, 1, kernel_size=3, padding=1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            real_batch = x.size(0)
            shallow_batch = self.shallow(x)
            glb_batch = _rescale_to(x, scale_factor=0.5, interpolation="bilinear")

            per_item_inputs = [
                torch.cat((_image2patches(x[i : i + 1]), glb_batch[i : i + 1]), dim=0)
                for i in range(real_batch)
            ]
            final_input = torch.cat(per_item_inputs, dim=0)
            features = self.backbone(final_input)

            outputs = []
            for i in range(real_batch):
                start, end = i * 5, (i + 1) * 5
                e5 = self.output5(features[4][start:end])
                e4 = self.output4(features[3][start:end])
                e3 = self.output3(features[2][start:end])
                e2 = self.output2(features[1][start:end])
                e1 = self.output1(features[0][start:end])

                loc_e5, glb_e5 = e5.split([4, 1], dim=0)
                e5 = self.multifieldcrossatt(loc_e5, glb_e5)

                e4, _ = self.dec_blk4(e4 + _resize_as(e5, e4))
                e4 = self.conv4(e4)
                e3, _ = self.dec_blk3(e3 + _resize_as(e4, e3))
                e3 = self.conv3(e3)
                e2, _ = self.dec_blk2(e2 + _resize_as(e3, e2))
                e2 = self.conv2(e2)
                e1, _ = self.dec_blk1(e1 + _resize_as(e2, e1))
                e1 = self.conv1(e1)

                loc_e1, glb_e1 = e1.split([4, 1], dim=0)
                output1_cat = _patches2image(loc_e1)
                output1_cat = output1_cat + _resize_as(glb_e1, output1_cat)
                final_output = self.insmask_head(output1_cat)
                shallow = shallow_batch[i : i + 1]
                final_output = final_output + _resize_as(shallow, final_output)
                final_output = self.upsample1(_rescale_to(final_output))
                final_output = _rescale_to(final_output + _resize_as(shallow, final_output))
                final_output = self.upsample2(final_output)
                final_output = self.output(final_output)
                outputs.append(final_output.sigmoid())

            return torch.cat(outputs, dim=0)


# ---------------------------------------------------------------------------
# Pure-PyTorch BEN3 Architecture (`DPTSegmentation` with DINOv3 ViT-B/16)
# ---------------------------------------------------------------------------


if nn is not None:

    class ResidualConvUnit(nn.Module):
        def __init__(self, features: int, activation: nn.Module, bn: bool) -> None:
            super().__init__()
            self.bn = bn
            self.groups = 1
            self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=1)
            self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=1)
            if self.bn:
                self.bn1 = nn.BatchNorm2d(features)
                self.bn2 = nn.BatchNorm2d(features)
            self.activation = activation

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.conv1(self.activation(x))
            if self.bn:
                out = self.bn1(out)
            out = self.conv2(self.activation(out))
            if self.bn:
                out = self.bn2(out)
            return out + x

    class FeatureFusionBlock(nn.Module):
        def __init__(
            self,
            features: int,
            activation: nn.Module,
            deconv: bool = False,
            bn: bool = False,
            expand: bool = False,
            align_corners: bool = False,
            size: tuple[int, int] | None = None,
        ) -> None:
            super().__init__()
            self.deconv = deconv
            self.align_corners = align_corners
            self.groups = 1
            self.expand = expand
            self.size = size
            out_features = features // 2 if expand else features
            self.out_conv = nn.Conv2d(features, out_features, kernel_size=1, stride=1, padding=0, bias=True, groups=1)
            self.resConfUnit1 = ResidualConvUnit(features, activation, bn)
            self.resConfUnit2 = ResidualConvUnit(features, activation, bn)

        def forward(self, *xs: torch.Tensor, size: tuple[int, int] | None = None) -> torch.Tensor:
            output = xs[0]
            if len(xs) == 2:
                output = output + self.resConfUnit1(xs[1])
            output = self.resConfUnit2(output)
            if size is not None:
                modifier: dict[str, Any] = {"size": size}
            elif self.size is not None:
                modifier = {"size": self.size}
            else:
                modifier = {"scale_factor": 2}
            output = F.interpolate(output, **modifier, mode="bilinear", align_corners=self.align_corners)
            return self.out_conv(output)

    def _make_scratch(in_shape: list[int], out_shape: int, groups: int = 1, expand: bool = False) -> nn.Module:
        scratch = nn.Module()
        out_shapes = [out_shape * (2 ** i) if expand else out_shape for i in range(4)]
        scratch.layer1_rn = nn.Conv2d(in_shape[0], out_shapes[0], kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
        scratch.layer2_rn = nn.Conv2d(in_shape[1], out_shapes[1], kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
        scratch.layer3_rn = nn.Conv2d(in_shape[2], out_shapes[2], kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
        if len(in_shape) >= 4:
            scratch.layer4_rn = nn.Conv2d(in_shape[3], out_shapes[3], kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
        return scratch

    def _make_fusion_block(features: int, use_bn: bool, size: tuple[int, int] | None = None) -> FeatureFusionBlock:
        return FeatureFusionBlock(features, nn.ReLU(False), deconv=False, bn=use_bn, expand=False, align_corners=False, size=size)

    class MultiMaskHead(nn.Module):
        def __init__(self, in_features: int, n_masks: int, inter_features: int = 32) -> None:
            super().__init__()
            self.output_conv1 = nn.Conv2d(in_features, in_features // 2, kernel_size=3, stride=1, padding=1)
            self.upsample_2x = nn.Sequential(
                nn.ConvTranspose2d(in_features // 2, inter_features * 2, kernel_size=4, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(inter_features * 2, inter_features * 2, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            )
            self.mask_heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(inter_features * 2, inter_features, kernel_size=3, stride=1, padding=1),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(inter_features, 1, kernel_size=1, stride=1, padding=0),
                    )
                    for _ in range(n_masks)
                ]
            )

        def forward(self, x: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
            feat = self.upsample_2x(self.output_conv1(x))
            feat = F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False, antialias=False)
            return torch.cat([head(feat) for head in self.mask_heads], dim=1)

    class BaseDPTSegmentationHead(nn.Module):
        def __init__(
            self,
            nclass: int,
            in_channels: int,
            num_outputs: int = 3,
            features: int = 256,
            use_bn: bool = False,
            out_channels: list[int] | None = None,
            use_clstoken: bool = False,
            patch_size: int = 16,
        ) -> None:
            super().__init__()
            out_channels = out_channels or [256, 512, 1024, 1024]
            self.nclass = nclass
            self.patch_size = patch_size
            self.use_clstoken = use_clstoken
            self.projects = nn.ModuleList(
                [nn.Conv2d(in_channels, oc, kernel_size=1, stride=1, padding=0) for oc in out_channels]
            )
            self.resize_layers = nn.ModuleList(
                [
                    nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0),
                    nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0),
                    nn.Identity(),
                    nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),
                ]
            )
            self.readout_projects = (
                nn.ModuleList([nn.Sequential(nn.Linear(2 * in_channels, in_channels), nn.GELU()) for _ in range(4)])
                if use_clstoken
                else None
            )
            self.scratch = _make_scratch(out_channels, features, groups=1, expand=False)
            self.scratch.refinenet1 = _make_fusion_block(features, use_bn)
            self.scratch.refinenet2 = _make_fusion_block(features, use_bn)
            self.scratch.refinenet3 = _make_fusion_block(features, use_bn)
            self.scratch.refinenet4 = _make_fusion_block(features, use_bn)
            self.mask_head = MultiMaskHead(features, num_outputs, inter_features=32)
            self.classifier_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(features, 64),
                nn.ReLU(True),
                nn.Linear(64, num_outputs),
            )

        def process_encoder_features(
            self, out_features: list[tuple[torch.Tensor, ...]], patch_h: int, patch_w: int
        ) -> list[torch.Tensor]:
            processed = []
            for i, feature_tuple in enumerate(out_features):
                if self.use_clstoken and self.readout_projects is not None:
                    patch_tokens, cls_token = feature_tuple[0], feature_tuple[1]
                    readout = cls_token.unsqueeze(1).expand_as(patch_tokens)
                    x = self.readout_projects[i](torch.cat((patch_tokens, readout), dim=-1))
                else:
                    x = feature_tuple[0]
                x = x.permute(0, 2, 1).reshape(x.shape[0], x.shape[-1], patch_h, patch_w)
                x = self.resize_layers[i](self.projects[i](x))
                processed.append(x)
            return processed

    class DPTSegmentationHead(BaseDPTSegmentationHead):
        def forward(
            self, out_features: list[tuple[torch.Tensor, ...]], patch_h: int, patch_w: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            pf = self.process_encoder_features(out_features, patch_h, patch_w)
            layer_1_rn = self.scratch.layer1_rn(pf[0])
            layer_2_rn = self.scratch.layer2_rn(pf[1])
            layer_3_rn = self.scratch.layer3_rn(pf[2])
            layer_4_rn = self.scratch.layer4_rn(pf[3])
            path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
            path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
            path_2 = self.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
            path_1 = self.scratch.refinenet1(path_2, layer_1_rn)
            aux_out = self.classifier_head(path_1)
            pred_masks = self.mask_head(path_1, (int(patch_h * self.patch_size), int(patch_w * self.patch_size)))
            return pred_masks, aux_out

    class BEN3_DPTSegmentation(nn.Module):
        """BEN3 multi-hypothesis segmentation network (DINOv3 ViT-B/16 + DPT head)."""

        def __init__(
            self,
            num_classes: int = 1,
            num_outputs: int = 3,
            encoder_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
            features: int = 256,
            out_channels: list[int] | None = None,
            use_bn: bool = True,
            use_clstoken: bool = False,
        ) -> None:
            super().__init__()
            self.patch_size = 16
            self.encoder_name = encoder_name
            if encoder_name != "facebook/dinov3-vitb16-pretrain-lvd1689m":
                raise ValueError("This BEN3 checkpoint is built for facebook/dinov3-vitb16-pretrain-lvd1689m.")

            try:
                from transformers import DINOv3ViTConfig, DINOv3ViTModel  # type: ignore[import-not-found]
            except Exception as exc:
                raise RuntimeError(
                    "BEN3 requires `transformers>=4.56.0` (with DINOv3ViTConfig / DINOv3ViTModel). "
                    'Install or upgrade with: pip install -U "transformers>=4.56.0"'
                ) from exc

            encoder_config = DINOv3ViTConfig(
                patch_size=16,
                hidden_size=768,
                intermediate_size=3072,
                num_hidden_layers=12,
                num_attention_heads=12,
                hidden_act="gelu",
                attention_dropout=0.0,
                initializer_range=0.02,
                layer_norm_eps=1e-5,
                rope_theta=100.0,
                image_size=224,
                num_channels=3,
                query_bias=True,
                key_bias=False,
                value_bias=True,
                proj_bias=True,
                mlp_bias=True,
                layerscale_value=1.0,
                drop_path_rate=0.0,
                use_gated_mlp=False,
                num_register_tokens=4,
                pos_embed_shift=None,
                pos_embed_jitter=None,
                pos_embed_rescale=2.0,
            )
            self.encoder = DINOv3ViTModel(encoder_config)
            self.intermediate_layer_idx = {"facebook/dinov3-vitb16-pretrain-lvd1689m": [2, 5, 8, 11]}
            dim = int(self.encoder.config.hidden_size)
            self.n_register_tokens = int(getattr(self.encoder.config, "num_register_tokens", 4))
            out_channels = out_channels or [256, 512, 1024, 1024]
            self.seg_head = DPTSegmentationHead(
                nclass=num_classes,
                num_outputs=num_outputs,
                in_channels=dim,
                features=features,
                use_bn=use_bn,
                out_channels=out_channels,
                use_clstoken=use_clstoken,
                patch_size=self.patch_size,
            )

        def extract_intermediate_features(self, x: torch.Tensor) -> list[tuple[torch.Tensor, ...]]:
            layer_indices = self.intermediate_layer_idx.get(self.encoder_name, [2, 5, 8, 11])
            outputs = self.encoder(pixel_values=x, output_hidden_states=True, return_dict=True)
            hidden_states = outputs.hidden_states
            features: list[tuple[torch.Tensor, ...]] = []
            for layer_idx in layer_indices:
                hidden_state = hidden_states[layer_idx]
                if self.seg_head.use_clstoken:
                    cls_token = hidden_state[:, 0]
                    patch_tokens = hidden_state[:, 1 + self.n_register_tokens :]
                    features.append((patch_tokens, cls_token))
                else:
                    patch_tokens = hidden_state[:, 1 + self.n_register_tokens :]
                    features.append((patch_tokens,))
            return features

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h, w = x.shape[-2:]
            features = self.extract_intermediate_features(x)
            return self.seg_head(features, h // 16, w // 16)


# ---------------------------------------------------------------------------
# Checkpoint Loading, Caching & VRAM Coordination
# ---------------------------------------------------------------------------


def load_ben_state_dict(checkpoint_path: Path | str) -> dict[str, Any]:
    """Load a `.safetensors` or `.pth`/`.pt` BEN checkpoint safely on CPU."""
    if torch is None:
        raise RuntimeError("PyTorch is required to load BEN checkpoints.")
    path = Path(checkpoint_path)
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file as load_safetensors  # type: ignore[import-not-found]

        raw = load_safetensors(str(path), device="cpu")
    else:
        raw = torch.load(str(path), map_location="cpu", weights_only=True)

    if isinstance(raw, dict):
        if isinstance(raw.get("model_state_dict"), dict):
            raw = raw["model_state_dict"]
        elif isinstance(raw.get("state_dict"), dict):
            raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported checkpoint format in {path.name}")

    cleaned: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(k, str):
            key = k[7:] if k.startswith("module.") else k
            if key.startswith("_orig_mod."):
                key = key[10:]
        else:
            key = k
        cleaned[key] = v
    return cleaned


def detect_ben_arch(state_dict: dict[str, Any]) -> str:
    """Detect whether `state_dict` belongs to BEN3 (`ben3`) or BEN/BEN2 (`ben_base`)."""
    keys = list(state_dict.keys())
    if any(k.startswith("encoder.") or k.startswith("seg_head.") for k in keys):
        return "ben3"
    if any(k.startswith("backbone.") or k.startswith("multifieldcrossatt.") for k in keys):
        return "ben_base"
    raise ValueError("Unrecognized BEN checkpoint architecture (expected Swin `backbone.` or BEN3 `encoder.`).")


def unload_ben_model() -> None:
    """Evict cached BEN/BEN2/BEN3 model from VRAM/RAM."""
    with _BEN_CACHE_LOCK:
        model = _BEN_CACHE.get("model")
        _BEN_CACHE["model"] = None
        _BEN_CACHE["arch"] = None
        _BEN_CACHE["version"] = None
        _BEN_CACHE["key"] = None
    if model is not None:
        del model
        try:
            from .embedded_model import empty_accelerator_cache
        except Exception:
            try:
                from embedded_model import empty_accelerator_cache  # type: ignore[no-redef]
            except Exception:
                empty_accelerator_cache = None  # type: ignore[assignment]
        if empty_accelerator_cache is not None:
            try:
                empty_accelerator_cache()
            except Exception:
                pass


try:
    register_aux_vram_evictor("aux_ben", unload_ben_model)
except Exception:  # pragma: no cover
    pass


def _resolve_device_and_dtype(device_pref: str, precision_pref: str) -> tuple[torch.device, torch.dtype, str]:
    pref_dev = (device_pref or "auto").strip().lower()
    if pref_dev == "cpu" or not torch.cuda.is_available():
        dev = torch.device("cpu")
    else:
        dev = torch.device("cuda")

    pref_prec = (precision_pref or "auto").strip().lower()
    if dev.type == "cpu":
        return dev, torch.float32, "fp32"
    if pref_prec == "fp32":
        return dev, torch.float32, "fp32"
    bf16_ok = bool(hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
    if pref_prec == "bf16":
        if bf16_ok:
            return dev, torch.bfloat16, "bf16"
        return dev, torch.float16, "fp16"
    if pref_prec == "auto" and bf16_ok:
        return dev, torch.bfloat16, "bf16"
    return dev, torch.float16, "fp16"


def _remap_ben3_state_dict_keys(model: nn.Module, state_dict: dict[str, Any]) -> dict[str, Any]:
    """Align `encoder.layer.*` vs `encoder.model.layer.*` across transformers versions."""
    expected_keys = set(model.state_dict().keys())
    remapped: dict[str, Any] = {}
    for k, v in state_dict.items():
        new_k = k
        if new_k not in expected_keys:
            if new_k.startswith("encoder.") and not new_k.startswith("encoder.model."):
                cand = "encoder.model." + new_k[len("encoder.") :]
                if cand in expected_keys and cand not in state_dict and cand not in remapped:
                    new_k = cand
            elif new_k.startswith("encoder.model."):
                cand = "encoder." + new_k[len("encoder.model.") :]
                if cand in expected_keys and cand not in state_dict and cand not in remapped:
                    new_k = cand
        remapped[new_k] = v
    return remapped


def get_or_load_ben_model(
    checkpoint_path: Path,
    version_hint: str,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[nn.Module, str, str]:
    """Load and cache BEN/BEN2/BEN3 on `(device, dtype)`."""
    cache_key = (str(checkpoint_path.resolve()), str(device), str(dtype))
    with _BEN_CACHE_LOCK:
        cached = _BEN_CACHE.get("model")
        if cached is not None and _BEN_CACHE.get("key") == cache_key:
            return cached, str(_BEN_CACHE.get("arch")), str(_BEN_CACHE.get("version"))

    state_dict = load_ben_state_dict(checkpoint_path)
    arch = detect_ben_arch(state_dict)
    version = "BEN3" if arch == "ben3" else (version_hint or _infer_version_from_name(checkpoint_path.name))

    if arch == "ben3":
        model: nn.Module = BEN3_DPTSegmentation()
        state_dict = _remap_ben3_state_dict_keys(model, state_dict)
        model.load_state_dict(state_dict, strict=True)
    else:
        model = BEN_Base()
        model.load_state_dict(state_dict, strict=True)

    # Evict any previously cached model before allocating the replacement on GPU.
    unload_ben_model()
    model = model.to(device=device, dtype=dtype).eval()

    with _BEN_CACHE_LOCK:
        _BEN_CACHE["model"] = model
        _BEN_CACHE["arch"] = arch
        _BEN_CACHE["version"] = version
        _BEN_CACHE["key"] = cache_key
    return model, arch, version


# ---------------------------------------------------------------------------
# Inference, Foreground Refinement & Compositing Helpers
# ---------------------------------------------------------------------------


def select_ben3_hypothesis(
    pred_masks: torch.Tensor,
    aux_out: torch.Tensor,
    hypothesis_mode: str = "auto (best score)",
) -> torch.Tensor:
    """Convert BEN3 `(pred_masks [B, K, H, W], aux_out [B, K])` into `[B, H, W]` probabilities."""
    probs = torch.sigmoid(pred_masks.float())
    num_k = int(probs.shape[1])
    mode = (hypothesis_mode or "auto (best score)").strip().lower()
    if mode == "mean_all":
        return probs.mean(dim=1)
    if mode.startswith("hypothesis_"):
        try:
            idx = max(0, min(num_k - 1, int(mode.split("_", 1)[1])))
            return probs[:, idx]
        except Exception:
            pass
    best_idx = aux_out.argmax(dim=1)
    batch_idx = torch.arange(probs.shape[0], device=probs.device)
    return probs[batch_idx, best_idx]


def _box_blur_nchw(tensor: torch.Tensor, radius: int) -> torch.Tensor:
    """Pure-PyTorch box blur matching `cv2.blur(..., (r, r))` using replicate padding."""
    _, _, h, w = tensor.shape
    k = max(1, min(int(radius), max(1, min(h, w) * 2 - 1)))
    if k <= 1:
        return tensor
    if k % 2 == 0:
        k += 1
    pad = k // 2
    padded = F.pad(tensor, (pad, pad, pad, pad), mode="replicate")
    return F.avg_pool2d(padded, kernel_size=k, stride=1, padding=0)


def fb_blur_fusion_foreground_torch(
    rgb_nhwc: torch.Tensor,
    alpha_nhw: torch.Tensor,
    r1: int = 90,
    r2: int = 6,
) -> torch.Tensor:
    """
    Two-stage Fast Blur Fusion Foreground Estimation (adapted to pure PyTorch).
    Reduces color bleeding from the original background onto semi-transparent borders.
    """
    img = rgb_nhwc.permute(0, 3, 1, 2).float().clamp(0.0, 1.0)
    a = alpha_nhw.to(device=img.device, dtype=torch.float32).unsqueeze(1).clamp(0.0, 1.0)

    def _estimate(f_in: torch.Tensor, b_in: torch.Tensor, rad: int) -> tuple[torch.Tensor, torch.Tensor]:
        blurred_a = _box_blur_nchw(a, rad)
        blurred_fa = _box_blur_nchw(f_in * a, rad)
        blurred_f = blurred_fa / (blurred_a + 1e-5)
        blurred_b1a = _box_blur_nchw(b_in * (1.0 - a), rad)
        blurred_b = blurred_b1a / ((1.0 - blurred_a) + 1e-5)
        fg = blurred_f + a * (img - a * blurred_f - (1.0 - a) * blurred_b)
        return fg.clamp(0.0, 1.0), blurred_b

    fg1, blur_b = _estimate(img, img, r1)
    fg2, _ = _estimate(fg1, blur_b, r2)
    return fg2.permute(0, 2, 3, 1).clamp(0.0, 1.0)


def parse_hex_color(hex_str: str) -> tuple[float, float, float]:
    """Parse `#RRGGBB` or `#RGB` into normalized `(r, g, b)` floats in `[0.0, 1.0]`."""
    raw = (hex_str or "").strip()
    if not raw:
        return (0.0, 0.0, 0.0)
    if not _HEX_COLOR_RE.match(raw):
        logging.warning("[Ziggart BEN] Invalid background_hex '%s'; falling back to #000000.", hex_str)
        return (0.0, 0.0, 0.0)
    code = raw.lstrip("#")
    if len(code) == 3:
        code = "".join(ch * 2 for ch in code)
    r = int(code[0:2], 16) / 255.0
    g = int(code[2:4], 16) / 255.0
    b = int(code[4:6], 16) / 255.0
    return (r, g, b)


def composite_foreground(
    rgb_fg: torch.Tensor,
    alpha: torch.Tensor,
    background_mode: str = "transparent (RGBA)",
    background_hex: str = "#000000",
) -> torch.Tensor:
    """Composite `[B, H, W, 3]` foreground with `[B, H, W]` alpha into RGBA or solid RGB."""
    mode = (background_mode or "transparent (RGBA)").strip().lower()
    a_exp = alpha.to(device=rgb_fg.device, dtype=rgb_fg.dtype).unsqueeze(-1).clamp(0.0, 1.0)
    if mode.startswith("transparent"):
        return torch.cat([rgb_fg, a_exp], dim=-1)

    if mode == "white":
        bg_rgb = (1.0, 1.0, 1.0)
    elif mode == "chroma_green":
        bg_rgb = (0.0, 1.0, 0.0)
    elif mode == "custom_color":
        bg_rgb = parse_hex_color(background_hex)
    else:
        bg_rgb = (0.0, 0.0, 0.0)

    bg_tensor = torch.tensor(bg_rgb, device=rgb_fg.device, dtype=rgb_fg.dtype).view(1, 1, 1, 3)
    return (rgb_fg * a_exp + bg_tensor * (1.0 - a_exp)).clamp(0.0, 1.0)


def predict_ben_alpha_batch(
    rgb_batch: torch.Tensor,
    *,
    model_name: str = DEFAULT_BEN_MODEL_OPTION,
    precision: str = "auto",
    device: str = "auto",
    batch_size: int = 1,
    keep_model_warm: bool = True,
    auto_download: bool = True,
    hf_token: str = "",
    ben3_hypothesis: str = "auto (best score)",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run BEN, BEN2, or BEN3 foreground matte prediction on an `[B, H, W, 3]` tensor in `[0, 1]`."""
    if torch is None or F is None:
        raise RuntimeError("PyTorch is required for BEN background removal.")

    t0 = time.perf_counter()
    b, orig_h, orig_w, _ = rgb_batch.shape
    if b == 0:
        return torch.zeros((0, orig_h, orig_w), dtype=torch.float32), {
            "version": _infer_version_from_name(model_name),
            "arch": "none",
            "checkpoint": "",
            "device": "cpu",
            "precision": "fp32",
            "batch_size": 0,
            "elapsed_ms": 0.0,
        }

    ckpt_path, version_hint = resolve_ben_checkpoint(
        model_name,
        auto_download=auto_download,
        hf_token=hf_token,
    )
    dev, dtype, prec_label = _resolve_device_and_dtype(device, precision)
    model, arch, version = get_or_load_ben_model(ckpt_path, version_hint, dev, dtype)

    mean = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.float32).view(1, 3, 1, 1)

    chunk = max(1, int(batch_size))
    alpha_chunks: list[torch.Tensor] = []
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=dtype)
        if dev.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
        else nullcontext()
    )

    try:
        with torch.inference_mode():
            for start in range(0, b, chunk):
                sub = rgb_batch[start : start + chunk].permute(0, 3, 1, 2).to(device=dev, dtype=torch.float32)
                resized = F.interpolate(
                    sub,
                    size=(BEN_INPUT_SIZE, BEN_INPUT_SIZE),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                normed = (resized - mean) / std
                with amp_ctx:
                    if arch == "ben3":
                        pred_masks, aux_out = model(normed.to(dtype=dtype))
                        prob = select_ben3_hypothesis(pred_masks, aux_out, hypothesis_mode=ben3_hypothesis)
                    else:
                        prob = model(normed.to(dtype=dtype))
                        if prob.ndim == 4:
                            prob = prob[:, 0]

                if prob.ndim == 3:
                    prob_4d = prob.unsqueeze(1).float()
                else:
                    prob_4d = prob.float()

                restored = F.interpolate(prob_4d, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
                alpha_chunks.append(restored.squeeze(1).cpu().clamp(0.0, 1.0))
    finally:
        if not (keep_model_warm and should_keep_aux_warm(1400)):
            unload_ben_model()

    alphas = torch.cat(alpha_chunks, dim=0)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    stats: dict[str, Any] = {
        "version": version,
        "arch": arch,
        "checkpoint": ckpt_path.name,
        "checkpoint_dir": str(ckpt_path.parent),
        "device": dev.type,
        "precision": prec_label,
        "batch_size": chunk,
        "elapsed_ms": elapsed_ms,
    }
    if arch == "ben3":
        stats["ben3_hypothesis"] = ben3_hypothesis
    return alphas, stats
