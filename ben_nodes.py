"""ComfyUI node for BEN, BEN2, and BEN3 background removal."""

from __future__ import annotations

import json
from typing import Any

import torch

from .ben_backend import (
    DEFAULT_BEN_MODEL_OPTION,
    composite_foreground,
    fb_blur_fusion_foreground_torch,
    list_ben_model_options,
    predict_ben_alpha_batch,
)
from .ziggart.core.imaging import (
    defringe_rgb_with_alpha,
    ensure_rgb_tensor,
    morphological_alpha_adjust,
)
from .ziggart.core.manifests import build_ui_result


class ZiggartBENRemoveBackground:
    """
    High-precision foreground segmentation and background removal powered by
    PramaLLC BEN (Apache-2.0), BEN2 (MIT), and BEN3 (MIT, DINOv3 multi-hypothesis),
    with automatic checkpoint download into `ComfyUI/models/rembg/`, optional
    GPU fast-blur foreground estimation, edge defringing, and RGBA/solid compositing.
    """

    DESCRIPTION = (
        "Removes image or video-batch backgrounds using PramaLLC BEN, BEN2, or BEN3 (DINOv3). "
        "Auto-downloads weights into ComfyUI/models/rembg/, supports optional foreground color "
        "refinement & edge defringing, and outputs RGBA cutouts or solid/chroma composites."
    )
    CATEGORY = "Ziggart/Detector"
    FUNCTION = "remove_background"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("image", "mask", "rgb_defringed", "stats_json")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "model_name": (list_ben_model_options(), {"default": DEFAULT_BEN_MODEL_OPTION}),
                "precision": (["auto", "fp16", "bf16", "fp32"], {"default": "auto"}),
                "background_mode": (
                    ["transparent (RGBA)", "black", "white", "chroma_green", "custom_color"],
                    {"default": "transparent (RGBA)"},
                ),
                "refine_foreground": ("BOOLEAN", {"default": False}),
                "defringe_strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                "mask_threshold": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "edge_erode_px": ("INT", {"default": 0, "min": -8, "max": 8, "step": 1}),
                "edge_feather_px": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 16.0, "step": 0.5}),
                "invert_mask": ("BOOLEAN", {"default": False}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 32, "step": 1}),
                "keep_model_warm": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "background_hex": ("STRING", {"default": "#000000"}),
                "ben3_hypothesis": (
                    ["auto (best score)", "hypothesis_0", "hypothesis_1", "hypothesis_2", "mean_all"],
                    {"default": "auto (best score)"},
                ),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
                "hf_token": ("STRING", {"default": ""}),
            },
        }

    def remove_background(
        self,
        image: torch.Tensor,
        model_name: str = DEFAULT_BEN_MODEL_OPTION,
        precision: str = "auto",
        background_mode: str = "transparent (RGBA)",
        refine_foreground: bool = False,
        defringe_strength: float = 0.5,
        mask_threshold: float = 0.0,
        edge_erode_px: int = 0,
        edge_feather_px: float = 0.0,
        invert_mask: bool = False,
        batch_size: int = 1,
        keep_model_warm: bool = True,
        background_hex: str = "#000000",
        ben3_hypothesis: str = "auto (best score)",
        device: str = "auto",
        hf_token: str = "",
    ) -> dict[str, Any]:
        rgb = ensure_rgb_tensor(image).float().clamp(0.0, 1.0)
        b, h, w, _ = rgb.shape
        out_channels = 4 if (background_mode or "").strip().lower().startswith("transparent") else 3

        if b == 0:
            empty_out = torch.zeros((0, h, w, out_channels), dtype=torch.float32, device=rgb.device)
            empty_rgb = torch.zeros((0, h, w, 3), dtype=torch.float32, device=rgb.device)
            empty_mask = torch.zeros((0, h, w), dtype=torch.float32, device=rgb.device)
            stats = {
                "frame_count": 0,
                "model_name": model_name,
                "background_mode": background_mode,
                "foreground_coverage": 0.0,
            }
            stats_json = json.dumps(stats, indent=2)
            return build_ui_result(
                (empty_out, empty_mask, empty_rgb, stats_json),
                node_class="ZiggartBENRemoveBackground",
                texts=[stats_json],
                metrics=stats,
            )

        alphas, stats = predict_ben_alpha_batch(
            rgb,
            model_name=model_name,
            precision=precision,
            device=device,
            batch_size=batch_size,
            keep_model_warm=keep_model_warm,
            auto_download=True,
            hf_token=hf_token,
            ben3_hypothesis=ben3_hypothesis,
        )
        alphas = alphas.to(device=rgb.device, dtype=torch.float32)

        thresh = float(max(0.0, min(1.0, mask_threshold)))
        if thresh > 0.0:
            alphas = torch.where(alphas >= thresh, alphas, torch.zeros_like(alphas))

        alphas = morphological_alpha_adjust(alphas, erode_px=edge_erode_px, feather_px=edge_feather_px)

        rgb_fg = fb_blur_fusion_foreground_torch(rgb, alphas) if refine_foreground else rgb
        if float(defringe_strength) > 0.0:
            rgb_defringed = defringe_rgb_with_alpha(rgb_fg, alphas, strength=float(defringe_strength))
        else:
            rgb_defringed = rgb_fg

        out_image = composite_foreground(
            rgb_defringed,
            alphas,
            background_mode=background_mode,
            background_hex=background_hex,
        )
        out_mask = (1.0 - alphas) if invert_mask else alphas

        stats["frame_count"] = int(b)
        stats["width"] = int(w)
        stats["height"] = int(h)
        stats["background_mode"] = background_mode
        stats["refine_foreground"] = bool(refine_foreground)
        stats["foreground_coverage"] = round(float((alphas > 0.5).float().mean().item()), 4)
        stats_json = json.dumps(stats, indent=2)

        return build_ui_result(
            (out_image, out_mask, rgb_defringed, stats_json),
            node_class="ZiggartBENRemoveBackground",
            texts=[stats_json],
            metrics=stats,
        )


NODE_CLASS_MAPPINGS = {
    "ZiggartBENRemoveBackground": ZiggartBENRemoveBackground,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZiggartBENRemoveBackground": "Ziggart Remove Background (BEN / BEN2 / BEN3)",
}
