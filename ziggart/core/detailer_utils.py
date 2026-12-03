"""Shared helper utilities for Ziggart detailer and VLM nodes (compatibility barrel)."""

from __future__ import annotations

from .bbox import (
    crop_with_padding,
    draw_boxes_on_image,
    parse_bboxes_json_payload,
    parse_bounding_boxes,
)
from .clip_utils import (
    encode_clip_pair,
    encode_clip_prompt,
    inject_reference_latents,
)
from .detailer_core import (
    blend_crop_into_frame,
    build_crop_noise_mask,
    compute_target_crop_size,
    resolve_vae_downscale,
    standardize_and_batch_crops,
)
from .imaging import (
    bilateral_smooth_depth,
    compute_scaled_feather,
    create_feathered_mask,
    defringe_rgb_with_alpha,
    ensure_rgb_tensor,
    morphological_alpha_adjust,
    safe_interpolate_nhwc,
)
from .vlm_config import (
    _import_root_module,
    extract_first_json_object,
    resolve_vlm_config_unified,
    send_node_feedback,
)

__all__ = [
    "_import_root_module",
    "bilateral_smooth_depth",
    "blend_crop_into_frame",
    "build_crop_noise_mask",
    "compute_scaled_feather",
    "compute_target_crop_size",
    "create_feathered_mask",
    "crop_with_padding",
    "defringe_rgb_with_alpha",
    "draw_boxes_on_image",
    "encode_clip_pair",
    "encode_clip_prompt",
    "ensure_rgb_tensor",
    "extract_first_json_object",
    "inject_reference_latents",
    "morphological_alpha_adjust",
    "parse_bboxes_json_payload",
    "parse_bounding_boxes",
    "resolve_vae_downscale",
    "resolve_vlm_config_unified",
    "safe_interpolate_nhwc",
    "send_node_feedback",
    "standardize_and_batch_crops",
]
