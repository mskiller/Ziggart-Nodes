"""Shared CLIP encoding and ComfyUI ReferenceLatent injection utilities."""

from __future__ import annotations

import logging
from typing import Any

import torch

try:
    import nodes as _comfy_nodes_mod

    _COMFY_NODES = (
        _comfy_nodes_mod
        if hasattr(_comfy_nodes_mod, "CLIPTextEncode")
        else None
    )
except Exception:  # pragma: no cover - allows import outside ComfyUI
    _COMFY_NODES = None

from .imaging import ensure_rgb_tensor


def encode_clip_prompt(clip: Any, text: str) -> Any:
    """Encode a text prompt using ComfyUI CLIPTextEncode or standalone CLIP methods."""
    if _COMFY_NODES is not None and hasattr(_COMFY_NODES, "CLIPTextEncode"):
        return _COMFY_NODES.CLIPTextEncode().encode(clip=clip, text=text)[0]

    tokens = clip.tokenize(text)
    if hasattr(clip, "encode_from_tokens"):
        try:
            cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
            return [[cond, {"pooled_output": pooled}]]
        except TypeError:
            pass
    if hasattr(clip, "encode_from_tokens_scheduled"):
        return clip.encode_from_tokens_scheduled(tokens)
    cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
    return [[cond, {"pooled_output": pooled}]]


def encode_clip_pair(
    clip: Any,
    positive_prompt: str,
    negative_prompt: str,
) -> tuple[Any, Any]:
    """Encode positive and negative prompts as a `(pos_cond, neg_cond)` pair."""
    return (
        encode_clip_prompt(clip, positive_prompt),
        encode_clip_prompt(clip, negative_prompt),
    )


def _get_comfy_reference_latent_cls() -> Any | None:
    """Auto-detect ComfyUI's built-in `ReferenceLatent` node class if available."""
    try:
        from comfy_extras import nodes_edit_model  # type: ignore[import-not-found]

        cls = getattr(nodes_edit_model, "ReferenceLatent", None)
        if cls is not None:
            return cls
    except Exception:
        pass
    try:
        import nodes as _nodes_mod  # type: ignore[import-not-found]

        mappings = getattr(_nodes_mod, "NODE_CLASS_MAPPINGS", None)
        if isinstance(mappings, dict):
            cls = mappings.get("ReferenceLatent")
            if cls is not None:
                return cls
    except Exception:
        pass
    return None


def _unwrap_node_output(res: Any) -> Any:
    if hasattr(res, "result"):
        res = res.result
    if isinstance(res, (tuple, list)) and len(res) >= 1 and isinstance(res[0], list):
        return res[0]
    return res


def _attach_reference_metadata(
    conditioning: Any,
    latents: list[torch.Tensor] | None,
    reference_strength: float,
) -> Any:
    out_cond: list[Any] = []
    for item in conditioning:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], dict):
            meta = dict(item[1])
            if latents:
                existing = list(meta.get("reference_latents") or [])
                meta["reference_latents"] = existing + latents
            meta["reference_strength"] = float(reference_strength)
            out_cond.append([item[0], meta])
        else:
            out_cond.append(item)
    return out_cond


def _encode_ref_latent_tensor(vae: Any, frame: torch.Tensor) -> torch.Tensor | None:
    if _COMFY_NODES is not None and hasattr(_COMFY_NODES, "VAEEncode"):
        enc = _COMFY_NODES.VAEEncode().encode(vae=vae, pixels=frame)[0]
    else:
        enc = vae.encode(frame)

    if isinstance(enc, dict):
        samples = enc.get("samples")
        return samples if isinstance(samples, torch.Tensor) else None
    if isinstance(enc, torch.Tensor):
        return enc
    return None


def inject_reference_latents(
    conditioning: Any,
    vae: Any,
    refs: list[torch.Tensor],
    reference_strength: float,
) -> Any:
    """
    Encode reference images via `vae` and attach ComfyUI-native `reference_latents`.
    Uses ComfyUI's built-in `ReferenceLatent` node when available, falling back
    cleanly to direct conditioning metadata injection for standalone execution.
    """
    strength = float(reference_strength)
    if vae is None or not refs or strength <= 0.0:
        return conditioning

    latents: list[torch.Tensor] = []
    for ref in refs:
        if ref is None or ref.ndim not in (3, 4):
            continue
        if ref.ndim == 4 and ref.shape[0] == 0:
            continue
        ref_4d = ref.unsqueeze(0) if ref.ndim == 3 else ref[:1]
        try:
            frame = ensure_rgb_tensor(ref_4d).float().clamp(0.0, 1.0)
            lat = _encode_ref_latent_tensor(vae, frame)
            if isinstance(lat, torch.Tensor):
                if strength != 1.0:
                    lat = lat * strength
                latents.append(lat)
        except Exception as exc:
            logging.warning(f"[Ziggart clip_utils] VAE reference encode skipped: {exc}")

    if not latents:
        return conditioning

    ref_latent_cls = _get_comfy_reference_latent_cls()
    if ref_latent_cls is not None:
        try:
            cur_cond = conditioning
            ref_node = ref_latent_cls() if callable(ref_latent_cls) else ref_latent_cls
            for lat in latents:
                latent_dict = {"samples": lat}
                if hasattr(ref_node, "append"):
                    res = ref_node.append(conditioning=cur_cond, latent=latent_dict)
                elif hasattr(ref_latent_cls, "execute"):
                    res = ref_latent_cls.execute(conditioning=cur_cond, latent=latent_dict)
                else:
                    raise AttributeError("ReferenceLatent has neither append nor execute")
                cur_cond = _unwrap_node_output(res)
            return _attach_reference_metadata(cur_cond, latents=None, reference_strength=strength)
        except Exception as exc:
            logging.warning(f"[Ziggart clip_utils] Native ReferenceLatent hook fell back to metadata: {exc}")

    return _attach_reference_metadata(conditioning, latents=latents, reference_strength=strength)
