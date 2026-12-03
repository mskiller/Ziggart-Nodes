"""VRAM tier detection, policy evaluation, and auxiliary VRAM eviction coordination."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Callable


VALID_VRAM_POLICIES = ("auto", "low_8gb", "balanced_16gb", "keep_warm_24gb")

_AUX_EVICTORS_LOCK = threading.Lock()
_AUX_EVICTORS: dict[str, Callable[[], None]] = {}


def get_vram_policy() -> str:
    """Return normalized VRAM policy from `ZIGGART_VRAM_POLICY`."""
    raw = (os.environ.get("ZIGGART_VRAM_POLICY") or "auto").strip().lower()
    if raw in VALID_VRAM_POLICIES:
        return raw
    return "auto"


def _tier_from_total_mb(total_mb: int, cuda_available: bool) -> str:
    if not cuda_available or total_mb < 11000:
        return "low_8gb"
    if total_mb < 19500:
        return "balanced_16gb"
    return "keep_warm_24gb"


def detect_gpu_vram_info() -> dict[str, Any]:
    """Detect CUDA GPU VRAM capacity/free memory and resolve the effective VRAM tier."""
    cuda_available = False
    device_name = "cpu"
    total_mb = 0
    free_mb = 0

    try:
        import torch

        if torch.cuda.is_available():
            cuda_available = True
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            device_name = str(getattr(props, "name", "") or torch.cuda.get_device_name(idx))
            total_bytes = int(getattr(props, "total_memory", 0) or 0)
            total_mb = total_bytes // (1024 * 1024)
            try:
                free_bytes, mem_total_bytes = torch.cuda.mem_get_info(idx)
                free_mb = int(free_bytes) // (1024 * 1024)
                if total_mb <= 0 and mem_total_bytes:
                    total_mb = int(mem_total_bytes) // (1024 * 1024)
            except Exception:
                free_mb = 0
    except Exception:
        pass

    policy = get_vram_policy()
    if policy == "auto":
        resolved_tier = _tier_from_total_mb(total_mb, cuda_available)
    else:
        resolved_tier = policy

    return {
        "cuda_available": bool(cuda_available),
        "device_name": device_name,
        "total_mb": int(total_mb),
        "free_mb": int(free_mb),
        "resolved_tier": resolved_tier,
    }


def register_aux_vram_evictor(name: str, fn: Callable[[], None]) -> None:
    """Register a thread-safe auxiliary VRAM eviction callback."""
    key = (name or "").strip()
    if not key or not callable(fn):
        raise ValueError("register_aux_vram_evictor requires a non-empty name and callable fn.")
    with _AUX_EVICTORS_LOCK:
        _AUX_EVICTORS[key] = fn


def release_aux_vram(exclude: str | None = None) -> None:
    """Invoke all registered auxiliary VRAM evictors except `exclude`."""
    with _AUX_EVICTORS_LOCK:
        snapshot = list(_AUX_EVICTORS.items())
    for name, fn in snapshot:
        if exclude is not None and name == exclude:
            continue
        try:
            fn()
        except Exception as exc:
            logging.warning(f"[Ziggart VRAM] Aux evictor '{name}' failed: {exc}")


def should_keep_aux_warm(estimated_mb: int = 1500) -> bool:
    """
    Return True when auxiliary helpers can remain warm in VRAM based on the
    resolved VRAM tier and currently available free (or total) VRAM.
    """
    info = detect_gpu_vram_info()
    if info["resolved_tier"] not in ("balanced_16gb", "keep_warm_24gb"):
        return False
    free_mb = int(info.get("free_mb", 0) or 0)
    total_mb = int(info.get("total_mb", 0) or 0)
    if free_mb > 0:
        return free_mb > int(estimated_mb) + 2048
    return total_mb >= 14000


def should_unload_comfy_for_vlm(estimated_vlm_mb: int = 6000, explicit_flag: bool = True) -> bool:
    """
    Determine whether ComfyUI diffusion models should be unloaded before loading a VLM.
    Skips unloading only when `explicit_flag` is False, or when smart/24GB VRAM mode
    is active and free VRAM exceeds `estimated_vlm_mb + 3072`.
    """
    if not explicit_flag:
        return False
    policy = get_vram_policy()
    smart_enabled = policy == "keep_warm_24gb" or (os.environ.get("ZIGGART_SMART_VRAM") == "1")
    if smart_enabled:
        info = detect_gpu_vram_info()
        free_mb = int(info.get("free_mb", 0) or 0)
        if free_mb > int(estimated_vlm_mb) + 3072:
            return False
    return True
