from __future__ import annotations

import json
import math
import os
import re
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .detailer_nodes import (
    SAMPLER_NAMES,
    SCHEDULER_NAMES,
    ZiggartDetailerKrea2,
    _safe_interpolate_nhwc,
    create_feathered_mask,
    crop_with_padding,
    detect_objects_with_vlm,
    draw_boxes_on_image,
    parse_bounding_boxes,
    standardize_and_batch_crops,
)
from .embedded_model import (
    MODEL_MANAGER,
    EmbeddedLlamaError,
    ModelConfig,
    build_json_schema_response_format,
    default_vlm_threads,
    find_llama_server_binary,
    strip_thinking_tags,
)
from .nodes import (
    NO_MMPROJ,
    NO_MODEL,
    _gguf_files,
    _resolve_gguf,
    image_to_data_uri,
)

_ORIG_RESOLVE_GGUF = _resolve_gguf

try:
    from .ziggart.core.detailer_utils import (
        compute_scaled_feather,
        ensure_rgb_tensor,
        resolve_vlm_config_unified,
    )
except ImportError:
    try:
        from ziggart.core.detailer_utils import (
            compute_scaled_feather,
            ensure_rgb_tensor,
            resolve_vlm_config_unified,
        )
    except ImportError:
        def resolve_vlm_config_unified(
            model: str = "",
            mmproj: str = "",
            model_override: str = "",
            mmproj_override: str = "",
            gpu_layers: int = -1,
            context_size: int = 4096,
            vlm_config: ModelConfig | None = None,
            label_prefix: str = "model",
            allow_text_only: bool = False,
        ) -> ModelConfig:
            if isinstance(vlm_config, ModelConfig):
                return vlm_config
            model_path = _resolve_gguf(model, model_override, f"{label_prefix}_model")
            mmproj_path = _resolve_gguf(
                mmproj,
                mmproj_override,
                f"{label_prefix}_mmproj",
                allow_empty=allow_text_only,
            )
            eff_backend = "auto" if find_llama_server_binary("") else "in_process_gguf"
            return ModelConfig(
                model_path=model_path,
                mmproj_path=mmproj_path,
                context_size=int(context_size),
                gpu_layers=int(gpu_layers),
                threads=default_vlm_threads(),
                flash_attention=True,
                mmproj_on_gpu=True,
                backend=eff_backend,
            )

        def ensure_rgb_tensor(tensor: torch.Tensor) -> torch.Tensor:
            """Ensures [..., C] tensor has exactly 3 RGB channels (expands 1-channel grayscale)."""
            c = int(tensor.shape[-1])
            if c >= 3:
                return tensor[..., :3]
            if c == 1:
                return tensor.repeat(*([1] * (tensor.ndim - 1)), 3)
            return F.pad(tensor, (0, 3 - c))

        def compute_scaled_feather(
            feather_mask: int,
            cw: int,
            ch: int,
            target_w: int,
            target_h: int,
        ) -> int:
            if feather_mask <= 0:
                return 0
            scale_m = min(target_w / float(max(1, cw)), target_h / float(max(1, ch)))
            return max(1, int(round(feather_mask * scale_m)))

try:
    from .ziggart.core.manifests import record_manifest
except ImportError:
    try:
        from ziggart.core.manifests import record_manifest
    except ImportError:
        def record_manifest(
            node_class: str,
            *,
            prompt_id: str = "",
            texts: list[str] | None = None,
            artifacts: list[dict[str, Any]] | None = None,
            metrics: dict[str, Any] | None = None,
        ) -> None:
            return None


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    """Extracts the first balanced JSON object from raw model text."""
    decoder = json.JSONDecoder()
    idx = 0
    n = len(text)
    while idx < n:
        brace_pos = text.find("{", idx)
        if brace_pos == -1:
            return None
        try:
            obj, _end = decoder.raw_decode(text, brace_pos)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = brace_pos + 1
    return None


def _build_vlm_config(
    model: str,
    mmproj: str,
    model_override: str,
    mmproj_override: str,
    gpu_layers: int,
    context_size: int,
    vlm_config: ModelConfig | None,
    label_prefix: str = "model",
) -> ModelConfig:
    if isinstance(vlm_config, ModelConfig):
        return vlm_config
    if _resolve_gguf is not _ORIG_RESOLVE_GGUF:
        model_path = _resolve_gguf(model, model_override, f"{label_prefix}_model")
        mmproj_path = _resolve_gguf(mmproj, mmproj_override, f"{label_prefix}_mmproj")
        eff_backend = "auto" if find_llama_server_binary("") else "in_process_gguf"
        return ModelConfig(
            model_path=model_path,
            mmproj_path=mmproj_path,
            context_size=int(context_size),
            gpu_layers=int(gpu_layers),
            threads=default_vlm_threads(),
            flash_attention=True,
            mmproj_on_gpu=True,
            backend=eff_backend,
        )
    return resolve_vlm_config_unified(
        model=model,
        mmproj=mmproj,
        model_override=model_override,
        mmproj_override=mmproj_override,
        gpu_layers=gpu_layers,
        context_size=context_size,
        vlm_config=vlm_config,
        label_prefix=label_prefix,
    )


def _describe_crop_with_vlm(
    crop_tensor_3d: torch.Tensor,
    instruction: str,
    max_tokens: int = 160,
    seed: int = 42,
) -> str:
    return _describe_crops_batch_with_vlm([crop_tensor_3d], instruction=instruction, max_tokens=max_tokens, seeds=[seed])[0]


def _describe_crops_batch_with_vlm(
    crop_tensors_3d: list[torch.Tensor],
    instruction: str,
    max_tokens: int = 160,
    seeds: list[int] | int = 42,
) -> list[str]:
    """
    Describes multiple image crops in a single loaded VLM session using MODEL_MANAGER.chat_batch(),
    reusing the prefix KV cache for the shared system and instruction prompt across all crops.
    """
    if not crop_tensors_3d:
        return []
    sys_content = (
        "You are an expert visual prompt engineer for diffusion detail refinement. "
        "Describe only what is visible in the region concisely and accurately. "
        "Output only the descriptive prompt text without markdown or preamble."
    )
    messages_batch: list[list[dict[str, Any]]] = []
    for crop_3d in crop_tensors_3d:
        data_uri = image_to_data_uri(crop_3d, max_dimension=768)
        messages_batch.append(
            [
                {"role": "system", "content": sys_content},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": instruction},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                },
            ]
        )
    if hasattr(MODEL_MANAGER, "chat_batch"):
        return MODEL_MANAGER.chat_batch(
            messages_batch,
            max_tokens=max_tokens,
            temperature=0.2,
            top_p=0.9,
            top_k=30,
            seeds=seeds,
            enable_thinking=False,
        )
    results: list[str] = []
    for idx, messages in enumerate(messages_batch):
        item_seed = seeds[idx % len(seeds)] if isinstance(seeds, list) and seeds else (int(seeds) if not isinstance(seeds, list) else 42)
        results.append(
            MODEL_MANAGER.chat(
                messages,
                max_tokens=max_tokens,
                temperature=0.2,
                top_p=0.9,
                top_k=30,
                seed=item_seed,
                enable_thinking=False,
            )
        )
    return results


# ---------------------------------------------------------------------------
# 1. ZiggartAutoPromptDetailer
# ---------------------------------------------------------------------------


class ZiggartAutoPromptDetailer(ZiggartDetailerKrea2):
    """
    Detects regions using WeVisOne-VL / GGUF VLM, inspects each cropped region to write
    a tailored micro-prompt, and refines each crop with Krea 2 Turbo.
    """

    DESCRIPTION = (
        "Detects target zones with a GGUF VLM, writes a custom visual prompt for each "
        "individual crop while the VLM is in memory, then unloads the VLM and refines "
        "every crop with Krea 2 Turbo."
    )
    CATEGORY = "Ziggart/Detailer"
    FUNCTION = "auto_refine"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = (
        "image",
        "cropped_refined",
        "cropped_base",
        "detection_preview",
        "mask",
        "generated_prompts",
    )
    OUTPUT_TOOLTIPS = (
        "Final composited image with auto-prompted refined regions blended.",
        "Batch of high-resolution refined crops.",
        "Batch of base crops before refinement.",
        "Detection preview image with bounding boxes.",
        "Full-size composite mask of refined regions.",
        "JSON list of per-crop prompts generated by the VLM.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        models, projectors = _gguf_files()
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Source image or batch to refine."}),
                "model": ("MODEL", {"tooltip": "Krea 2 Turbo diffusion model."}),
                "clip": ("CLIP", {"tooltip": "CLIP text encoder."}),
                "vae": ("VAE", {"tooltip": "VAE encoder/decoder."}),
                "detector_model": (models, {"tooltip": "GGUF VLM for detection and crop captioning."}),
                "detector_mmproj": (projectors, {"tooltip": "Matching mmproj GGUF."}),
                "detection_prompt": (
                    "STRING",
                    {
                        "default": "eyes",
                        "multiline": False,
                        "tooltip": "Object or region to detect (e.g., 'eyes', 'hands', 'face').",
                    },
                ),
                "prompt_instruction": (
                    "STRING",
                    {
                        "default": (
                            "Describe this cropped region in rich visual detail for high-resolution "
                            "image refinement. Focus on texture, lighting, and anatomy. Output only the positive prompt."
                        ),
                        "multiline": True,
                        "tooltip": "Instruction telling the VLM how to write the per-crop positive prompt.",
                    },
                ),
                "base_positive_suffix": (
                    "STRING",
                    {
                        "default": "ultra-detailed, sharp focus, high resolution, 8k",
                        "multiline": True,
                        "tooltip": "Quality tags appended to every VLM-generated crop prompt.",
                    },
                ),
                "detail_negative_prompt": (
                    "STRING",
                    {
                        "default": "blurry, noisy, distorted, low quality, artifacts, deformed",
                        "multiline": True,
                        "tooltip": "Negative prompt applied during crop refinement.",
                    },
                ),
                "crop_factor": (
                    "FLOAT",
                    {"default": 1.5, "min": 1.0, "max": 4.0, "step": 0.1},
                ),
                "target_detail_resolution": (
                    "INT",
                    {"default": 768, "min": 256, "max": 2048, "step": 64},
                ),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 20.0, "step": 0.1}),
                "denoise": ("FLOAT", {"default": 0.40, "min": 0.0, "max": 1.0, "step": 0.05}),
                "sampler_name": (SAMPLER_NAMES, {"default": "euler"}),
                "scheduler": (SCHEDULER_NAMES, {"default": "simple"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "max_detections": ("INT", {"default": 2, "min": 1, "max": 20}),
                "feather_mask": ("INT", {"default": 16, "min": 0, "max": 128}),
                "free_vram_after": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "detector_model_override": ("STRING", {"default": ""}),
                "detector_mmproj_override": ("STRING", {"default": ""}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 999}),
                "context_size": ("INT", {"default": 4096, "min": 1024, "max": 262144}),
                "use_latent_mask": ("BOOLEAN", {"default": True}),
                "skip_upscale_if_larger": ("BOOLEAN", {"default": True}),
                "vlm_config": ("GGUF_VL_MODEL",),
            },
        }

    def auto_refine(
        self,
        image: torch.Tensor,
        model: Any,
        clip: Any,
        vae: Any,
        detector_model: str,
        detector_mmproj: str,
        detection_prompt: str,
        prompt_instruction: str,
        base_positive_suffix: str,
        detail_negative_prompt: str,
        crop_factor: float,
        target_detail_resolution: int,
        steps: int,
        cfg: float,
        denoise: float,
        sampler_name: str,
        scheduler: str,
        seed: int,
        max_detections: int,
        feather_mask: int,
        free_vram_after: bool,
        detector_model_override: str = "",
        detector_mmproj_override: str = "",
        gpu_layers: int = -1,
        context_size: int = 4096,
        use_latent_mask: bool = True,
        skip_upscale_if_larger: bool = True,
        vlm_config: ModelConfig | None = None,
    ):
        config = _build_vlm_config(
            detector_model,
            detector_mmproj,
            detector_model_override,
            detector_mmproj_override,
            gpu_layers,
            context_size,
            vlm_config,
            label_prefix="detector",
        )

        batch_size, img_h, img_w, _ = image.shape
        if batch_size == 0:
            empty_img = torch.zeros((0, img_h, img_w, 3), dtype=torch.float32)
            empty_mask = torch.zeros((0, img_h, img_w), dtype=torch.float32)
            empty_crops = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
            return (empty_img, empty_crops, empty_crops, empty_img, empty_mask, "[]")
        final_images: list[torch.Tensor] = []
        detection_previews: list[torch.Tensor] = []
        all_masks: list[torch.Tensor] = []
        cropped_base_list: list[torch.Tensor] = []
        cropped_refined_list: list[torch.Tensor] = []
        generated_prompts_log: list[dict[str, Any]] = []

        # Phase 1: VLM Grounding + Per-Crop Auto-Prompting (single model load)
        batch_boxes: list[list[tuple[int, int, int, int]]] = []
        batch_crop_prompts: list[list[str]] = []

        try:
            for b in range(batch_size):
                frame_3d = image[b]
                boxes, _ = detect_objects_with_vlm(
                    frame_image=frame_3d,
                    model_path=config.model_path,
                    mmproj_path=config.mmproj_path,
                    detection_prompt=detection_prompt,
                    max_detections=max_detections,
                    gpu_layers=config.gpu_layers,
                    context_size=config.context_size,
                    unload_detector_before_sampling=False,
                    vlm_config=config,
                )
                batch_boxes.append(boxes)
                detection_previews.append(draw_boxes_on_image(frame_3d, boxes, label=detection_prompt))

                frame_prompts: list[str] = []
                if boxes:
                    unload_comfy = bool(getattr(config, "uses_local_vram", True))
                    MODEL_MANAGER.load(config, unload_comfy_models=unload_comfy)
                    crop_tensors: list[torch.Tensor] = []
                    crop_coords: list[tuple[int, int, int, int]] = []
                    crop_seeds: list[int] = []
                    for idx, box in enumerate(boxes):
                        cx0, cy0, cx1, cy1 = crop_with_padding(box, img_w, img_h, crop_factor=crop_factor)
                        crop_coords.append((cx0, cy0, cx1, cy1))
                        crop_tensors.append(frame_3d[cy0:cy1, cx0:cx1, :])
                        crop_seeds.append(int((seed + b * 97 + idx * 13) & 0x7FFFFFFF))

                    vlm_descs = _describe_crops_batch_with_vlm(
                        crop_tensors,
                        instruction=prompt_instruction,
                        seeds=crop_seeds,
                    )
                    suffix = base_positive_suffix.strip()
                    for idx, (box, (cx0, cy0, cx1, cy1), vlm_desc) in enumerate(zip(boxes, crop_coords, vlm_descs)):
                        full_pos = f"{vlm_desc}, {suffix}" if (vlm_desc and suffix) else (vlm_desc or suffix)
                        frame_prompts.append(full_pos)
                        generated_prompts_log.append(
                            {
                                "frame_index": b,
                                "detection_id": idx + 1,
                                "box": list(box),
                                "padded_crop": [cx0, cy0, cx1, cy1],
                                "prompt": full_pos,
                            }
                        )
                batch_crop_prompts.append(frame_prompts)
        finally:
            if free_vram_after:
                MODEL_MANAGER.unload()

        # Phase 2: Diffusion Refinement with Krea 2 Turbo
        any_detections = any(len(b_boxes) > 0 for b_boxes in batch_boxes)
        neg_cond = None
        if any_detections:
            neg_cond = self._encode_single_prompt(clip, detail_negative_prompt)

        for b in range(batch_size):
            frame = image[b : b + 1]
            out_frame = frame.clone() if frame.shape[-1] >= 3 else ensure_rgb_tensor(frame).clone()
            full_mask = torch.zeros((img_h, img_w), dtype=torch.float32)
            boxes = batch_boxes[b]
            prompts = batch_crop_prompts[b]

            if not boxes:
                final_images.append(out_frame)
                all_masks.append(full_mask.unsqueeze(0))
                continue

            for idx, box in enumerate(boxes):
                cx0, cy0, cx1, cy1 = crop_with_padding(box, img_w, img_h, crop_factor=crop_factor)
                crop_orig = frame[:, cy0:cy1, cx0:cx1, :]
                ch, cw = cy1 - cy0, cx1 - cx0

                max_side = max(ch, cw)
                if skip_upscale_if_larger and max_side >= target_detail_resolution:
                    target_w = max(64, (cw // 8) * 8)
                    target_h = max(64, (ch // 8) * 8)
                else:
                    scale = target_detail_resolution / float(max_side)
                    target_w = max(64, int(round(cw * scale / 8.0)) * 8)
                    target_h = max(64, int(round(ch * scale / 8.0)) * 8)

                if target_h == ch and target_w == cw:
                    crop_high = crop_orig.clone()
                else:
                    crop_high = _safe_interpolate_nhwc(crop_orig, size=(target_h, target_w), mode="bicubic")

                cropped_base_list.append(ensure_rgb_tensor(crop_high).clone())

                crop_pos_prompt = prompts[idx]
                pos_cond = self._encode_single_prompt(clip, crop_pos_prompt)

                latent_noise_mask = None
                if use_latent_mask and feather_mask > 0:
                    scaled_feather = compute_scaled_feather(feather_mask, cw, ch, target_w, target_h)
                    latent_noise_mask = create_feathered_mask(
                        target_w, target_h, feather_radius=scaled_feather
                    ).unsqueeze(0)

                cur_seed = (seed + b * 997 + idx * 31) & 0xFFFFFFFFFFFFFFFF
                refined_high = self._execute_sampling(
                    model=model,
                    clip=clip,
                    vae=vae,
                    crop_tensor=crop_high,
                    positive_prompt=crop_pos_prompt,
                    negative_prompt=detail_negative_prompt,
                    steps=steps,
                    cfg=cfg,
                    sampler_name=sampler_name,
                    scheduler=scheduler,
                    denoise=denoise,
                    seed=cur_seed,
                    pos_cond=pos_cond,
                    neg_cond=neg_cond,
                    noise_mask=latent_noise_mask,
                )
                cropped_refined_list.append(ensure_rgb_tensor(refined_high).clone())

                if refined_high.shape[1] == ch and refined_high.shape[2] == cw:
                    refined_orig = refined_high.clamp(0.0, 1.0)
                else:
                    refined_orig = _safe_interpolate_nhwc(refined_high, size=(ch, cw), mode="bicubic")

                refined_orig = refined_orig.to(device=out_frame.device, dtype=out_frame.dtype)
                feather_m = create_feathered_mask(cw, ch, feather_radius=feather_mask).to(
                    device=out_frame.device, dtype=out_frame.dtype
                )
                feather_4d = feather_m.unsqueeze(0).unsqueeze(-1)

                current_rgb = out_frame[:, cy0:cy1, cx0:cx1, :3]
                blended_rgb = ensure_rgb_tensor(refined_orig) * feather_4d + current_rgb * (1.0 - feather_4d)
                out_frame[:, cy0:cy1, cx0:cx1, :3] = blended_rgb

                full_mask[cy0:cy1, cx0:cx1] = torch.maximum(
                    full_mask[cy0:cy1, cx0:cx1], feather_m.detach().cpu().float()
                )

            final_images.append(out_frame)
            all_masks.append(full_mask.unsqueeze(0))

        return (
            torch.cat(final_images, dim=0),
            standardize_and_batch_crops(cropped_refined_list),
            standardize_and_batch_crops(cropped_base_list),
            torch.cat(detection_previews, dim=0),
            torch.cat(all_masks, dim=0),
            json.dumps(generated_prompts_log, indent=2),
        )


# ---------------------------------------------------------------------------
# 2. ZiggartVLMImageCritic
# ---------------------------------------------------------------------------


class ZiggartVLMImageCritic:
    """
    Uses a local GGUF VLM to inspect generated images for anatomical or rendering defects,
    localizing problem areas with bounding boxes and generating a repair prompt.
    """

    DESCRIPTION = (
        "Scans images with a local GGUF VLM for diffusion defects (hands, eyes, anatomy, text, "
        "blur) and outputs bounding boxes, a defect mask, a repair prompt, and a boolean pass gate."
    )
    CATEGORY = "Ziggart/LLM"
    FUNCTION = "critique"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = (
        "preview_image",
        "defect_mask",
        "bboxes_json",
        "fix_positive_prompt",
        "critique_report",
        "needs_refinement",
    )
    OUTPUT_TOOLTIPS = (
        "Image annotated with detected defect bounding boxes.",
        "Mask covering the detected defect regions.",
        "JSON bounding boxes compatible with BBox Crop and Detailers.",
        "Suggested positive prompt to repair the detected defects.",
        "Structured JSON report with quality score and defect notes.",
        "True if at least one defect was localized and needs refinement.",
    )

    FOCUS_PROMPTS = {
        "all_defects": "anatomical errors, malformed hands or fingers, asymmetrical or blurry eyes, distorted faces, mangled text, or severe rendering artifacts",
        "hands_and_limbs": "malformed hands, extra or fused fingers, broken wrists, or unnatural limb anatomy",
        "faces_and_eyes": "blurry pupils, asymmetrical irises, distorted facial features, or unnatural skin artifacts",
        "text_and_logos": "misspelled, garbled, blurry, or illegible text, lettering, and logos",
        "custom": "visual defects matching the user's custom criteria",
    }

    @classmethod
    def INPUT_TYPES(cls):
        models, projectors = _gguf_files()
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Image or batch to inspect."}),
                "model": (models, {"tooltip": "GGUF VLM from models/LLM/GGUF."}),
                "mmproj": (projectors, {"tooltip": "Matching mmproj GGUF."}),
                "inspection_focus": (
                    ["all_defects", "hands_and_limbs", "faces_and_eyes", "text_and_logos", "custom"],
                    {"default": "all_defects"},
                ),
                "crop_factor": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 4.0, "step": 0.1}),
                "max_detections": ("INT", {"default": 4, "min": 1, "max": 20}),
                "feather_mask": ("INT", {"default": 16, "min": 0, "max": 128}),
                "free_vram_after": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "custom_criteria": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Custom defect description when inspection_focus is 'custom' (or additional criteria).",
                    },
                ),
                "generation_prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional original prompt to check prompt adherence.",
                    },
                ),
                "model_path_override": ("STRING", {"default": ""}),
                "mmproj_path_override": ("STRING", {"default": ""}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 999}),
                "context_size": ("INT", {"default": 4096, "min": 1024, "max": 262144}),
                "vlm_config": ("GGUF_VL_MODEL",),
                "score_threshold": (
                    "FLOAT",
                    {
                        "default": 7.0,
                        "min": 1.0,
                        "max": 10.0,
                        "step": 0.1,
                        "tooltip": "Minimum score (1-10) required for a frame to pass without needing refinement.",
                    },
                ),
                "batch_mode": (
                    ["single_session_per_image", "contact_sheet_single_pass"],
                    {
                        "default": "single_session_per_image",
                        "tooltip": "Batch scoring mode: single_session_per_image keeps the VLM loaded across all frames; contact_sheet_single_pass packs multiple frames into numbered contact-sheet grids (up to 9 frames per VLM call) for rapid 1-pass scoring.",
                    },
                ),
            },
        }

    @staticmethod
    def _build_contact_sheet(
        chunk_frames: list[tuple[int, torch.Tensor]],
        img_w: int,
        img_h: int,
    ) -> tuple[torch.Tensor, int, int]:
        """Packs up to 9 frames into a numbered RGB contact-sheet grid tensor [H, W, 3]."""
        from PIL import Image, ImageDraw, ImageFont

        count = len(chunk_frames)
        cols = count if count <= 3 else (2 if count == 4 else 3)
        rows = max(1, math.ceil(count / cols))
        scale = min(1.0, 384.0 / float(max(1, img_w, img_h)))
        cell_w = max(64, int(round(img_w * scale)))
        cell_h = max(64, int(round(img_h * scale)))

        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (18, 20, 28))
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default()

        for local_idx, (frame_idx, frame_t) in enumerate(chunk_frames):
            col = local_idx % cols
            row = local_idx // cols
            ox = col * cell_w
            oy = row * cell_h

            rgb_t = ensure_rgb_tensor(frame_t.detach().cpu().float())
            np_clean = np.nan_to_num(rgb_t.numpy(), nan=0.0, posinf=1.0, neginf=0.0)
            np_img = (np.clip(np_clean, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            tile_pil = Image.fromarray(np_img).resize((cell_w, cell_h), Image.Resampling.BILINEAR)
            sheet.paste(tile_pil, (ox, oy))

            tag = f"[{frame_idx}]"
            bbox = font.getbbox(tag)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            draw.rectangle([ox + 2, oy + 2, ox + tw + 10, oy + th + 8], fill=(12, 14, 22))
            draw.text((ox + 6, oy + 4), tag, fill=(255, 220, 90), font=font)

        arr = np.asarray(sheet, dtype=np.float32) / 255.0
        return torch.from_numpy(arr), cols, rows

    @staticmethod
    def _convert_contact_item_boxes(
        raw_boxes: Any,
        local_pos: int,
        cols: int,
        rows: int,
        img_w: int,
        img_h: int,
        chunk_looks_full_grid: bool,
    ) -> list[tuple[int, int, int, int]]:
        """Converts normalized 0..1000 boxes (cell-local or full-grid) into frame pixel boxes."""
        if not isinstance(raw_boxes, list) or not raw_boxes:
            return []

        numeric_boxes: list[list[float]] = []
        for b in raw_boxes:
            if isinstance(b, (list, tuple)) and len(b) == 4:
                try:
                    numeric_boxes.append([float(b[0]), float(b[1]), float(b[2]), float(b[3])])
                except (TypeError, ValueError):
                    continue
        if not numeric_boxes:
            return []

        if cols == 1 and rows == 1:
            return parse_bounding_boxes(json.dumps(numeric_boxes), img_w, img_h)

        col = local_pos % cols
        row = local_pos // cols
        cell_norm_w = 1000.0 / float(cols)
        cell_norm_h = 1000.0 / float(rows)
        gx0 = col * cell_norm_w
        gx1 = (col + 1) * cell_norm_w
        gy0 = row * cell_norm_h
        gy1 = (row + 1) * cell_norm_h

        all_fit_cell = all(
            (gx0 - 20.0) <= min(bx0, bx1) and max(bx0, bx1) <= (gx1 + 20.0)
            and (gy0 - 20.0) <= min(by0, by1) and max(by0, by1) <= (gy1 + 20.0)
            for bx0, by0, bx1, by1 in numeric_boxes
        )
        use_full_grid = all_fit_cell and ((col > 0 or row > 0) or chunk_looks_full_grid)

        if not use_full_grid:
            return parse_bounding_boxes(json.dumps(numeric_boxes), img_w, img_h)

        local_boxes: list[list[float]] = []
        for bx0, by0, bx1, by1 in numeric_boxes:
            lx0 = max(0.0, min(1000.0, ((bx0 - gx0) / cell_norm_w) * 1000.0))
            ly0 = max(0.0, min(1000.0, ((by0 - gy0) / cell_norm_h) * 1000.0))
            lx1 = max(0.0, min(1000.0, ((bx1 - gx0) / cell_norm_w) * 1000.0))
            ly1 = max(0.0, min(1000.0, ((by1 - gy0) / cell_norm_h) * 1000.0))
            local_boxes.append([lx0, ly0, lx1, ly1])
        return parse_bounding_boxes(json.dumps(local_boxes), img_w, img_h)

    def _critique_single_frame(
        self,
        frame: torch.Tensor,
        img_w: int,
        img_h: int,
        focus_desc: str,
        adherence_clause: str,
        max_detections: int,
        critic_schema: dict[str, Any],
    ) -> tuple[float, str, str, list[tuple[int, int, int, int]]]:
        """Scores and localizes defects on a single frame using the already-loaded VLM."""
        data_uri = image_to_data_uri(frame, max_dimension=1024)
        user_msg = (
            f"Inspect this image for {focus_desc}.{adherence_clause}\n"
            "Return a JSON object with keys:\n"
            "- \"score\": integer quality rating from 1 to 10\n"
            "- \"issues\": short summary of any defects found (or \"none\")\n"
            "- \"fix_prompt\": a positive detailer prompt to repair the defects with sharp anatomy and detail\n"
            "- \"boxes\": array of bounding boxes [x0, y0, x1, y1] normalized 0 to 1000 for each defective region."
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a strict image quality and anatomy critic. Locate defects with bounding "
                    "boxes normalized 0..1000 and respond with valid JSON."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_msg},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            },
        ]
        raw_response = MODEL_MANAGER.chat(
            messages,
            max_tokens=384,
            temperature=0.1,
            top_p=0.9,
            top_k=20,
            seed=42,
            enable_thinking=False,
            response_format=critic_schema,
        )

        parsed_json = _extract_first_json_object(strip_thinking_tags(raw_response))

        if parsed_json is not None and isinstance(parsed_json.get("boxes"), list):
            boxes = parse_bounding_boxes(json.dumps(parsed_json["boxes"]), img_w, img_h)
        else:
            boxes = parse_bounding_boxes(raw_response, img_w, img_h)
        if max_detections > 0:
            boxes = boxes[:max_detections]

        score: float = 8.0 if not boxes else 5.0
        default_issues = "No major defects localized." if not boxes else "Localized defects requiring refinement."
        default_fix_prompt = "ultra-detailed, anatomically correct, sharp focus, natural texture, 8k"
        issues = default_issues
        fix_prompt = default_fix_prompt
        if parsed_json is not None:
            try:
                raw_score = float(parsed_json.get("score", score))
                score = float(int(round(raw_score))) if raw_score.is_integer() else round(raw_score, 2)
            except (TypeError, ValueError):
                pass
            issues = str(parsed_json.get("issues") or "").strip() or default_issues
            fix_prompt = str(parsed_json.get("fix_prompt") or "").strip() or default_fix_prompt

        return score, issues, fix_prompt, boxes

    def _finalize_frame_result(
        self,
        frame_idx: int,
        frame: torch.Tensor,
        img_w: int,
        img_h: int,
        score: float,
        issues: str,
        fix_prompt: str,
        boxes: list[tuple[int, int, int, int]],
        crop_factor: float,
        feather_mask: int,
        score_threshold: float,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any], dict[str, Any]]:
        """Builds preview, mask, bboxes entry, and report entry for one frame."""
        passed = (len(boxes) == 0) and (float(score) >= float(score_threshold))
        preview = draw_boxes_on_image(frame, boxes, label="defect")
        full_mask = torch.zeros((img_h, img_w), dtype=torch.float32)
        frame_bboxes: list[dict[str, Any]] = []
        for i, box in enumerate(boxes):
            cx0, cy0, cx1, cy1 = crop_with_padding(box, img_w, img_h, crop_factor=crop_factor)
            bx0, by0, bx1, by1 = box
            bw, bh = bx1 - bx0, by1 - by0
            if feather_mask > 0 and bw > 0 and bh > 0:
                fm = create_feathered_mask(bw, bh, feather_radius=feather_mask)
                full_mask[by0:by1, bx0:bx1] = torch.maximum(full_mask[by0:by1, bx0:bx1], fm)
            else:
                full_mask[by0:by1, bx0:bx1] = 1.0
            frame_bboxes.append(
                {
                    "id": i + 1,
                    "box": list(box),
                    "padded_crop": [cx0, cy0, cx1, cy1],
                    "label": "defect",
                }
            )

        bbox_entry = {
            "frame_index": frame_idx,
            "score": score,
            "passed": passed,
            "detections": frame_bboxes,
        }
        report_entry = {
            "frame_index": frame_idx,
            "score": score,
            "issues": issues,
            "fix_prompt": fix_prompt,
            "defect_count": len(boxes),
            "num_detections": len(boxes),
            "passed": passed,
        }
        return preview, full_mask.unsqueeze(0), bbox_entry, report_entry

    def critique(
        self,
        image: torch.Tensor,
        model: str,
        mmproj: str,
        inspection_focus: str,
        crop_factor: float,
        max_detections: int,
        feather_mask: int,
        free_vram_after: bool,
        custom_criteria: str = "",
        generation_prompt: str = "",
        model_path_override: str = "",
        mmproj_path_override: str = "",
        gpu_layers: int = -1,
        context_size: int = 4096,
        vlm_config: ModelConfig | None = None,
        score_threshold: float = 7.0,
        batch_mode: str = "single_session_per_image",
    ):
        batch_size, img_h, img_w, _ = image.shape
        if batch_size == 0:
            empty_preview = torch.zeros((0, img_h, img_w, 3), dtype=torch.float32)
            empty_mask = torch.zeros((0, img_h, img_w), dtype=torch.float32)
            empty_report = json.dumps(
                {
                    "score_threshold": float(score_threshold),
                    "batch_mode": batch_mode,
                    "per_frame_scores": [],
                    "passing_frame_indices": [],
                    "failing_frame_indices": [],
                    "frames": [],
                },
                indent=2,
            )
            return (empty_preview, empty_mask, "[]", "", empty_report, False)

        config = _build_vlm_config(
            model,
            mmproj,
            model_path_override,
            mmproj_path_override,
            gpu_layers,
            context_size,
            vlm_config,
        )

        focus_desc = self.FOCUS_PROMPTS.get(inspection_focus, self.FOCUS_PROMPTS["all_defects"])
        if custom_criteria.strip():
            focus_desc = f"{focus_desc}. Specifically check for: {custom_criteria.strip()}"
        adherence_clause = (
            f"\nIntended generation prompt: \"{generation_prompt.strip()}\""
            if generation_prompt.strip()
            else ""
        )

        previews: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        all_bboxes_data: list[dict[str, Any]] = []
        reports: list[dict[str, Any]] = []
        fix_prompts: list[str] = []
        any_defect_found = False

        try:
            unload_comfy = bool(getattr(config, "uses_local_vram", True))
            MODEL_MANAGER.load(config, unload_comfy_models=unload_comfy)
            critic_schema = build_json_schema_response_format(
                "vlm_image_critic",
                {
                    "type": "object",
                    "properties": {
                        "score": {"type": "number"},
                        "issues": {"type": "string"},
                        "fix_prompt": {"type": "string"},
                        "boxes": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "number"}},
                        },
                    },
                    "required": ["score", "issues", "fix_prompt", "boxes"],
                },
            )

            frame_results: dict[int, tuple[float, str, str, list[tuple[int, int, int, int]]]] = {}
            if batch_mode == "contact_sheet_single_pass" and batch_size > 1:
                sheet_schema = build_json_schema_response_format(
                    "vlm_contact_sheet_critic",
                    {
                        "type": "object",
                        "properties": {
                            "items": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "index": {"type": "integer"},
                                        "score": {"type": "number"},
                                        "issues": {"type": "string"},
                                        "fix_prompt": {"type": "string"},
                                        "boxes": {
                                            "type": "array",
                                            "items": {"type": "array", "items": {"type": "number"}},
                                        },
                                    },
                                    "required": ["index", "score", "issues", "fix_prompt", "boxes"],
                                },
                            }
                        },
                        "required": ["items"],
                    },
                )
                for chunk_start in range(0, batch_size, 9):
                    chunk_end = min(batch_size, chunk_start + 9)
                    chunk_frames = [(b, image[b]) for b in range(chunk_start, chunk_end)]
                    chunk_indices = [b for b, _ in chunk_frames]
                    chunk_idx_set = set(chunk_indices)
                    sheet_tensor, cols, rows = self._build_contact_sheet(chunk_frames, img_w, img_h)
                    data_uri = image_to_data_uri(sheet_tensor, max_dimension=1280)
                    indices_str = ", ".join(f"[{idx}]" for idx in chunk_indices)
                    sheet_user_msg = (
                        f"This contact sheet contains {len(chunk_frames)} images labeled {indices_str} "
                        f"arranged in a {cols}x{rows} grid (left-to-right, top-to-bottom).\n"
                        f"Inspect every tile for {focus_desc}.{adherence_clause}\n"
                        "Return a JSON object with key \"items\" containing one object per tile index with keys:\n"
                        "- \"index\": integer index matching the [N] label on the tile\n"
                        "- \"score\": quality rating from 1 to 10\n"
                        "- \"issues\": short summary of defects found (or \"none\")\n"
                        "- \"fix_prompt\": positive detailer prompt to repair any defects\n"
                        "- \"boxes\": array of bounding boxes [x0, y0, x1, y1] normalized 0 to 1000 relative to that tile."
                    )
                    messages = [
                        {
                            "role": "system",
                            "content": (
                                "You are a strict image quality and anatomy critic. Inspect every labeled tile "
                                "in the contact sheet and respond with valid JSON."
                            ),
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": sheet_user_msg},
                                {"type": "image_url", "image_url": {"url": data_uri}},
                            ],
                        },
                    ]
                    raw_sheet = MODEL_MANAGER.chat(
                        messages,
                        max_tokens=1024,
                        temperature=0.1,
                        top_p=0.9,
                        top_k=20,
                        seed=42,
                        enable_thinking=False,
                        response_format=sheet_schema,
                    )
                    parsed_sheet = _extract_first_json_object(strip_thinking_tags(raw_sheet))
                    raw_items = parsed_sheet.get("items") if isinstance(parsed_sheet, dict) else None

                    mapped_items: dict[int, tuple[int, dict[str, Any]]] = {}
                    if isinstance(raw_items, list):
                        raw_idx_values = []
                        for item in raw_items:
                            if isinstance(item, dict) and "index" in item:
                                try:
                                    raw_idx_values.append(int(item["index"]))
                                except (TypeError, ValueError):
                                    pass
                        use_local_idx = (
                            bool(raw_idx_values)
                            and not any(idx in chunk_idx_set for idx in raw_idx_values)
                            and all(0 <= idx < len(chunk_frames) for idx in raw_idx_values)
                        )
                        for item in raw_items:
                            if not isinstance(item, dict) or "index" not in item:
                                continue
                            try:
                                raw_idx = int(item["index"])
                            except (TypeError, ValueError):
                                continue
                            if use_local_idx and 0 <= raw_idx < len(chunk_frames):
                                local_pos = raw_idx
                                g_idx = chunk_frames[local_pos][0]
                            elif raw_idx in chunk_idx_set:
                                g_idx = raw_idx
                                local_pos = g_idx - chunk_start
                            else:
                                continue
                            mapped_items[g_idx] = (local_pos, item)

                    # Detect if non-(0,0) items used full-grid normalized boxes
                    chunk_looks_full_grid = False
                    if cols > 1 or rows > 1:
                        cell_nw = 1000.0 / float(cols)
                        cell_nh = 1000.0 / float(rows)
                        for g_idx, (local_pos, item) in mapped_items.items():
                            col = local_pos % cols
                            row = local_pos // cols
                            if col == 0 and row == 0:
                                continue
                            raw_b = item.get("boxes")
                            if isinstance(raw_b, list) and raw_b:
                                gx0, gx1 = col * cell_nw, (col + 1) * cell_nw
                                gy0, gy1 = row * cell_nh, (row + 1) * cell_nh
                                numeric_b: list[tuple[float, float, float, float]] = []
                                for box_item in raw_b:
                                    if isinstance(box_item, (list, tuple)) and len(box_item) == 4:
                                        try:
                                            numeric_b.append(
                                                (
                                                    float(box_item[0]),
                                                    float(box_item[1]),
                                                    float(box_item[2]),
                                                    float(box_item[3]),
                                                )
                                            )
                                        except (TypeError, ValueError):
                                            pass
                                if numeric_b and all(
                                    (gx0 - 20.0) <= min(bx0, bx1)
                                    and max(bx0, bx1) <= (gx1 + 20.0)
                                    and (gy0 - 20.0) <= min(by0, by1)
                                    and max(by0, by1) <= (gy1 + 20.0)
                                    for bx0, by0, bx1, by1 in numeric_b
                                ):
                                    chunk_looks_full_grid = True
                                    break

                    for local_pos, (b, frame_t) in enumerate(chunk_frames):
                        if b in mapped_items:
                            _, item = mapped_items[b]
                            boxes = self._convert_contact_item_boxes(
                                item.get("boxes"),
                                local_pos=local_pos,
                                cols=cols,
                                rows=rows,
                                img_w=img_w,
                                img_h=img_h,
                                chunk_looks_full_grid=chunk_looks_full_grid,
                            )
                            if max_detections > 0:
                                boxes = boxes[:max_detections]
                            score: float = 8.0 if not boxes else 5.0
                            try:
                                raw_score = float(item.get("score", score))
                                score = float(int(round(raw_score))) if raw_score.is_integer() else round(raw_score, 2)
                            except (TypeError, ValueError):
                                pass
                            default_issues = (
                                "No major defects localized."
                                if not boxes
                                else "Localized defects requiring refinement."
                            )
                            default_fix = "ultra-detailed, anatomically correct, sharp focus, natural texture, 8k"
                            issues = str(item.get("issues") or "").strip() or default_issues
                            fix_prompt = str(item.get("fix_prompt") or "").strip() or default_fix
                            frame_results[b] = (score, issues, fix_prompt, boxes)
                        else:
                            frame_results[b] = self._critique_single_frame(
                                frame=frame_t,
                                img_w=img_w,
                                img_h=img_h,
                                focus_desc=focus_desc,
                                adherence_clause=adherence_clause,
                                max_detections=max_detections,
                                critic_schema=critic_schema,
                            )
            else:
                for b in range(batch_size):
                    frame_results[b] = self._critique_single_frame(
                        frame=image[b],
                        img_w=img_w,
                        img_h=img_h,
                        focus_desc=focus_desc,
                        adherence_clause=adherence_clause,
                        max_detections=max_detections,
                        critic_schema=critic_schema,
                    )

            for b in range(batch_size):
                score, issues, fix_prompt, boxes = frame_results[b]
                if boxes:
                    any_defect_found = True
                fix_prompts.append(fix_prompt)
                preview, mask_t, bbox_entry, report_entry = self._finalize_frame_result(
                    frame_idx=b,
                    frame=image[b],
                    img_w=img_w,
                    img_h=img_h,
                    score=score,
                    issues=issues,
                    fix_prompt=fix_prompt,
                    boxes=boxes,
                    crop_factor=crop_factor,
                    feather_mask=feather_mask,
                    score_threshold=score_threshold,
                )
                previews.append(preview)
                masks.append(mask_t)
                all_bboxes_data.append(bbox_entry)
                reports.append(report_entry)
        except EmbeddedLlamaError as exc:
            raise RuntimeError(f"GGUF Quality & Anatomy Critic failed: {exc}") from exc
        finally:
            if free_vram_after:
                MODEL_MANAGER.unload()

        passing_frame_indices = [r["frame_index"] for r in reports if r["passed"]]
        failing_frame_indices = [r["frame_index"] for r in reports if not r["passed"]]
        needs_refinement = bool(
            any_defect_found or any(float(r["score"]) < float(score_threshold) for r in reports)
        )
        report_payload = {
            "score_threshold": float(score_threshold),
            "batch_mode": batch_mode,
            "per_frame_scores": [r["score"] for r in reports],
            "passing_frame_indices": passing_frame_indices,
            "failing_frame_indices": failing_frame_indices,
            "frames": reports,
        }
        report_json = json.dumps(report_payload, indent=2)
        record_manifest(
            "ZiggartVLMImageCritic",
            texts=[report_json],
            metrics={
                "batch_size": batch_size,
                "any_defect_found": any_defect_found,
                "needs_refinement": needs_refinement,
                "total_defects": sum(int(r.get("defect_count", 0)) for r in reports),
            },
        )
        return (
            torch.cat(previews, dim=0),
            torch.cat(masks, dim=0),
            json.dumps(all_bboxes_data, indent=2),
            fix_prompts[0] if len(fix_prompts) == 1 else "\n".join(fix_prompts),
            report_json,
            needs_refinement,
        )


# ---------------------------------------------------------------------------
# 3. ZiggartCropByBBox & ZiggartStitchByBBox
# ---------------------------------------------------------------------------


def _coerce_4_ints(raw: Any) -> tuple[int, int, int, int] | None:
    """Coerce a 4-element numeric sequence to a tuple of ints, or return None."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    vals: list[int] = []
    for v in raw:
        if v is None or isinstance(v, bool):
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fv):
            return None
        vals.append(int(round(fv)))
    return (vals[0], vals[1], vals[2], vals[3])


def _sanitize_bbox_item(
    item: Any,
    img_w: int,
    img_h: int,
    batch_size: int,
    *,
    crop_factor: float = 1.5,
    force_recompute_padded: bool = False,
    default_frame_index: int = 0,
) -> dict[str, Any] | None:
    """
    Validate and normalize a bbox/crop descriptor (4-sequence or dict) against image
    and batch bounds. Returns None for null, malformed, or degenerate entries.
    """
    if batch_size <= 0 or img_w <= 0 or img_h <= 0:
        return None

    def _clamp_rect(rect: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
        x0 = max(0, min(img_w, rect[0]))
        y0 = max(0, min(img_h, rect[1]))
        x1 = max(0, min(img_w, rect[2]))
        y1 = max(0, min(img_h, rect[3]))
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1, y1)

    safe_default_f = min(max(0, int(default_frame_index)), batch_size - 1)

    if isinstance(item, (list, tuple)):
        raw_box = _coerce_4_ints(item)
        if raw_box is None:
            return None
        box_t = _clamp_rect(raw_box)
        if box_t is None:
            return None
        padded = _clamp_rect(crop_with_padding(box_t, img_w, img_h, crop_factor=crop_factor))
        if padded is None:
            return None
        return {"frame_index": safe_default_f, "box": box_t, "padded_crop": padded}

    if not isinstance(item, dict):
        return None

    raw_f = item.get("frame_index", safe_default_f)
    if raw_f is None or isinstance(raw_f, bool):
        f_idx = safe_default_f
    else:
        try:
            f_idx = int(raw_f)
        except (TypeError, ValueError):
            f_idx = safe_default_f
    f_idx = min(max(0, f_idx), batch_size - 1)

    if "box" in item:
        raw_box = _coerce_4_ints(item.get("box"))
        if raw_box is None:
            return None
        box_t = _clamp_rect(raw_box)
        if box_t is None:
            return None
        raw_pc = item.get("padded_crop")
        if force_recompute_padded or raw_pc is None:
            pc_vals: tuple[int, int, int, int] | None = crop_with_padding(
                box_t, img_w, img_h, crop_factor=crop_factor
            )
        else:
            pc_vals = _coerce_4_ints(raw_pc)
            if pc_vals is None:
                return None
        padded = _clamp_rect(pc_vals)
        if padded is None:
            return None
    elif all(k in item for k in ("cx0", "cy0", "cx1", "cy1")):
        pc_vals = _coerce_4_ints([item.get("cx0"), item.get("cy0"), item.get("cx1"), item.get("cy1")])
        if pc_vals is None:
            return None
        padded = _clamp_rect(pc_vals)
        if padded is None:
            return None
        box_t = padded
    elif "padded_crop" in item:
        pc_vals = _coerce_4_ints(item.get("padded_crop"))
        if pc_vals is None:
            return None
        padded = _clamp_rect(pc_vals)
        if padded is None:
            return None
        box_t = padded
    else:
        return None

    record: dict[str, Any] = {"frame_index": f_idx, "box": box_t, "padded_crop": padded}
    if "contour_mask" in item:
        record["contour_mask"] = item.get("contour_mask")
    return record


def _parse_bboxes_json_payload(
    bboxes_json: str,
    batch_size: int,
    img_w: int,
    img_h: int,
    crop_factor_override: float = 0.0,
) -> list[dict[str, Any]]:
    """
    Normalizes bboxes_json into a flat list of crop descriptors:
    [{"frame_index": int, "box": (x0, y0, x1, y1), "padded_crop": (cx0, cy0, cx1, cy1)}]
    """
    records: list[dict[str, Any]] = []
    if batch_size <= 0 or img_w <= 0 or img_h <= 0:
        return records
    try:
        data = json.loads(bboxes_json) if bboxes_json and bboxes_json.strip() else []
    except json.JSONDecodeError:
        boxes = parse_bounding_boxes(bboxes_json, img_w, img_h)
        data = [{"frame_index": 0, "detections": [{"box": list(b)} for b in boxes]}]

    if isinstance(data, dict):
        data = [data]

    eff_factor = crop_factor_override if crop_factor_override > 0.0 else 1.5
    force_recompute = crop_factor_override > 0.0

    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict) and "detections" in entry:
                raw_f = entry.get("frame_index", 0)
                try:
                    entry_f = int(raw_f) if raw_f is not None and not isinstance(raw_f, bool) else 0
                except (TypeError, ValueError):
                    entry_f = 0
                entry_f = min(max(0, entry_f), batch_size - 1)
                detections = entry.get("detections")
                if not isinstance(detections, list):
                    continue
                for det in detections:
                    rec = _sanitize_bbox_item(
                        det,
                        img_w,
                        img_h,
                        batch_size,
                        crop_factor=eff_factor,
                        force_recompute_padded=force_recompute,
                        default_frame_index=entry_f,
                    )
                    if rec is not None:
                        records.append(rec)
            else:
                rec = _sanitize_bbox_item(
                    entry,
                    img_w,
                    img_h,
                    batch_size,
                    crop_factor=eff_factor,
                    force_recompute_padded=force_recompute,
                )
                if rec is not None:
                    records.append(rec)

    return records


class ZiggartCropByBBox:
    """
    Crops detected bounding boxes from an image using bboxes_json and outputs a
    stitch_pipe so modified crops from any ComfyUI workflow can be feathered back in.
    """

    DESCRIPTION = (
        "Extracts mod-8 padded, resolution-standardized crops from bboxes_json and "
        "outputs a stitch_pipe for ZiggartStitchByBBox."
    )
    CATEGORY = "Ziggart/Detector"
    FUNCTION = "crop"
    RETURN_TYPES = ("IMAGE", "MASK", "ZIGGART_STITCH_PIPE")
    RETURN_NAMES = ("cropped_images", "crop_masks", "stitch_pipe")
    OUTPUT_TOOLTIPS = (
        "Batch of cropped regions ready for external processing.",
        "Batch of feathered masks matching the cropped regions.",
        "Stitch metadata pipe required by BBox Feathered Stitch.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Base image or batch."}),
                "bboxes_json": ("STRING", {"default": "[]", "multiline": True}),
                "target_resolution": ("INT", {"default": 768, "min": 64, "max": 2048, "step": 64}),
                "crop_factor_override": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 4.0,
                        "step": 0.1,
                        "tooltip": "0.0 uses padded_crop from bboxes_json; >0.0 recomputes padding from box.",
                    },
                ),
                "skip_upscale_if_larger": ("BOOLEAN", {"default": True}),
                "feather_mask": ("INT", {"default": 16, "min": 0, "max": 128}),
            },
            "optional": {
                "bboxes": (
                    "ZIGGART_BBOX",
                    {
                        "tooltip": "Optional ZIGGART_BBOX connection from ZiggartSpatialLayoutDesigner, ZiggartRegionalConditioningComposer, or ZiggartContourMaskRefiner.",
                    },
                ),
            },
        }

    def crop(
        self,
        image: torch.Tensor,
        bboxes_json: str = "[]",
        target_resolution: int = 768,
        crop_factor_override: float = 0.0,
        skip_upscale_if_larger: bool = True,
        feather_mask: int = 16,
        bboxes: Any = None,
    ):
        batch_size, img_h, img_w, _ = image.shape
        if batch_size == 0:
            empty_crops = torch.zeros((0, 64, 64, 3), dtype=torch.float32)
            empty_masks = torch.zeros((0, 64, 64), dtype=torch.float32)
            return (empty_crops, empty_masks, {"base_image": image, "crops": []})

        records: list[dict[str, Any]] = []
        eff_factor = crop_factor_override if crop_factor_override > 0.0 else 1.4
        if bboxes is not None and isinstance(bboxes, list):
            for item in bboxes:
                rec = _sanitize_bbox_item(
                    item,
                    img_w,
                    img_h,
                    batch_size,
                    crop_factor=eff_factor,
                    force_recompute_padded=(crop_factor_override > 0.0),
                )
                if rec is not None:
                    records.append(rec)
        if not records:
            records = _parse_bboxes_json_payload(
                bboxes_json, batch_size, img_w, img_h, crop_factor_override
            )

        crops_list: list[torch.Tensor] = []
        masks_list: list[torch.Tensor] = []
        crop_meta: list[dict[str, int]] = []

        for rec in records:
            f_idx = rec["frame_index"]
            cx0, cy0, cx1, cy1 = rec["padded_crop"]
            ch, cw = cy1 - cy0, cx1 - cx0
            if ch <= 0 or cw <= 0:
                continue

            crop_orig = image[f_idx : f_idx + 1, cy0:cy1, cx0:cx1, :]
            max_side = max(ch, cw)
            if skip_upscale_if_larger and max_side >= target_resolution:
                target_w = max(64, (cw // 8) * 8)
                target_h = max(64, (ch // 8) * 8)
            else:
                scale = target_resolution / float(max_side)
                target_w = max(64, int(round(cw * scale / 8.0)) * 8)
                target_h = max(64, int(round(ch * scale / 8.0)) * 8)

            if target_h == ch and target_w == cw:
                crop_high = crop_orig.clone()
            else:
                crop_high = _safe_interpolate_nhwc(crop_orig, size=(target_h, target_w), mode="bicubic")

            crops_list.append(crop_high)
            scaled_feather = compute_scaled_feather(feather_mask, cw, ch, target_w, target_h)
            fm = create_feathered_mask(target_w, target_h, feather_radius=scaled_feather)
            masks_list.append(fm.unsqueeze(0))
            crop_meta.append(
                {
                    "frame_index": f_idx,
                    "cx0": cx0,
                    "cy0": cy0,
                    "cx1": cx1,
                    "cy1": cy1,
                    "target_h": target_h,
                    "target_w": target_w,
                }
            )

        batched_crops = standardize_and_batch_crops(crops_list)
        if not masks_list:
            batched_masks = torch.zeros((1, 64, 64), dtype=torch.float32)
        else:
            max_mh = batched_crops.shape[1]
            max_mw = batched_crops.shape[2]
            norm_masks = []
            for m in masks_list:
                if m.shape[1] == max_mh and m.shape[2] == max_mw:
                    norm_masks.append(m)
                else:
                    m_res = F.interpolate(
                        m.unsqueeze(1), size=(max_mh, max_mw), mode="bilinear", align_corners=False
                    ).squeeze(1)
                    norm_masks.append(m_res)
            batched_masks = torch.cat(norm_masks, dim=0)

        stitch_pipe = {
            "base_image": image,
            "crops": crop_meta,
        }
        return (batched_crops, batched_masks, stitch_pipe)


class ZiggartStitchByBBox:
    """
    Blends refined crops back into the original image using the stitch_pipe from
    ZiggartCropByBBox and Gaussian alpha feathering.
    """

    DESCRIPTION = (
        "Stitches modified crops back into their original bounding-box locations "
        "with Gaussian border feathering."
    )
    CATEGORY = "Ziggart/Detector"
    FUNCTION = "stitch"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "composite_mask")
    OUTPUT_TOOLTIPS = (
        "Full image with modified crops seamlessly blended in.",
        "Full-size composite mask of all stitched regions.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "stitch_pipe": ("ZIGGART_STITCH_PIPE",),
                "refined_crops": ("IMAGE",),
                "feather_mask": ("INT", {"default": 16, "min": 0, "max": 128}),
                "blend_opacity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "custom_crop_masks": (
                    "MASK",
                    {
                        "tooltip": "Optional contour masks from ZiggartContourMaskRefiner to use instead of rectangular feathered masks.",
                    },
                ),
            },
        }

    def stitch(
        self,
        stitch_pipe: dict[str, Any],
        refined_crops: torch.Tensor,
        feather_mask: int = 16,
        blend_opacity: float = 1.0,
        custom_crop_masks: torch.Tensor | None = None,
    ):
        base_image: torch.Tensor = stitch_pipe["base_image"]
        crop_meta: list[dict[str, int]] = stitch_pipe.get("crops", [])

        batch_size, img_h, img_w, _ = base_image.shape
        out_image = base_image.clone() if base_image.shape[-1] >= 3 else ensure_rgb_tensor(base_image).clone()
        full_masks = torch.zeros((batch_size, img_h, img_w), dtype=torch.float32)

        if batch_size == 0 or not crop_meta:
            return (out_image, full_masks)

        opacity = float(max(0.0, min(1.0, blend_opacity)))
        num_available = refined_crops.shape[0]

        for idx, meta in enumerate(crop_meta):
            if idx >= num_available:
                break
            rec = _sanitize_bbox_item(meta, img_w, img_h, batch_size)
            if rec is None:
                continue
            f_idx = rec["frame_index"]
            cx0, cy0, cx1, cy1 = rec["padded_crop"]
            ch, cw = cy1 - cy0, cx1 - cx0

            crop_tensor = refined_crops[idx : idx + 1]
            if crop_tensor.shape[1] == ch and crop_tensor.shape[2] == cw:
                resized_crop = crop_tensor.clamp(0.0, 1.0)
            else:
                resized_crop = _safe_interpolate_nhwc(crop_tensor, size=(ch, cw), mode="bicubic")

            resized_crop = resized_crop.to(device=out_image.device, dtype=out_image.dtype)
            if (
                isinstance(custom_crop_masks, torch.Tensor)
                and custom_crop_masks.ndim in (2, 3)
            ):
                if custom_crop_masks.ndim == 2:
                    cm = custom_crop_masks.unsqueeze(0).unsqueeze(1).float()
                elif idx < custom_crop_masks.shape[0]:
                    cm = custom_crop_masks[idx : idx + 1].unsqueeze(1).float()
                else:
                    cm = None
                if cm is not None:
                    if cm.shape[2] != ch or cm.shape[3] != cw:
                        cm = F.interpolate(cm, size=(ch, cw), mode="bilinear", align_corners=False)
                    feather_m = cm.squeeze(0).squeeze(0).clamp(0.0, 1.0).to(
                        device=out_image.device, dtype=out_image.dtype
                    ) * opacity
                else:
                    feather_m = (
                        create_feathered_mask(cw, ch, feather_radius=feather_mask).to(
                            device=out_image.device, dtype=out_image.dtype
                        )
                        * opacity
                    )
            else:
                feather_m = (
                    create_feathered_mask(cw, ch, feather_radius=feather_mask).to(
                        device=out_image.device, dtype=out_image.dtype
                    )
                    * opacity
                )
            feather_4d = feather_m.unsqueeze(0).unsqueeze(-1)

            current_rgb = out_image[f_idx : f_idx + 1, cy0:cy1, cx0:cx1, :3]
            refined_rgb = ensure_rgb_tensor(resized_crop)
            out_image[f_idx : f_idx + 1, cy0:cy1, cx0:cx1, :3] = (
                refined_rgb * feather_4d + current_rgb * (1.0 - feather_4d)
            )
            full_masks[f_idx, cy0:cy1, cx0:cx1] = torch.maximum(
                full_masks[f_idx, cy0:cy1, cx0:cx1], feather_m.detach().cpu().float()
            )

        return (out_image, full_masks)


# ---------------------------------------------------------------------------
# 4. ZiggartVLMInpaintPrompter
# ---------------------------------------------------------------------------


def _mask_to_bounding_box(mask_2d: torch.Tensor, threshold: float = 0.05) -> tuple[int, int, int, int]:
    """Finds the bounding box (x0, y0, x1, y1) of non-zero pixels in a 2D mask [H, W]."""
    h, w = int(mask_2d.shape[0]), int(mask_2d.shape[1])
    active = torch.nonzero(mask_2d > threshold, as_tuple=False)
    if active.numel() == 0:
        return (0, 0, w, h)
    y0 = int(active[:, 0].min().item())
    y1 = min(h, int(active[:, 0].max().item()) + 1)
    x0 = int(active[:, 1].min().item())
    x1 = min(w, int(active[:, 1].max().item()) + 1)
    if x1 <= x0 or y1 <= y0:
        return (0, 0, w, h)
    return (x0, y0, x1, y1)


class ZiggartVLMInpaintPrompter:
    """
    Takes an IMAGE, an inpaint MASK, and a short user edit instruction, highlights
    the masked target region for a local GGUF VLM, and outputs a scene-consistent
    inpainting prompt plus bounding-box coordinates.
    """

    DESCRIPTION = (
        "Highlights a user mask on the image so a local GGUF VLM can see both the global "
        "scene lighting/style and the exact masked region, producing a harmonized inpainting prompt."
    )
    CATEGORY = "Ziggart/LLM"
    FUNCTION = "generate_inpaint_prompt"
    RETURN_TYPES = ("STRING", "STRING", "IMAGE", "STRING")
    RETURN_NAMES = (
        "inpaint_positive_prompt",
        "inpaint_negative_prompt",
        "annotated_preview",
        "bboxes_json",
    )
    OUTPUT_TOOLTIPS = (
        "Scene-harmonized positive prompt for inpainting the masked region.",
        "Negative prompt for inpainting.",
        "Preview image showing the highlighted mask bounding box sent to the VLM.",
        "JSON bounding box of the mask region (compatible with BBox Crop).",
    )

    @classmethod
    def INPUT_TYPES(cls):
        models, projectors = _gguf_files()
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Source image."}),
                "mask": ("MASK", {"tooltip": "Mask indicating the region to inpaint or edit."}),
                "model": (models, {"tooltip": "GGUF VLM from models/LLM/GGUF."}),
                "mmproj": (projectors, {"tooltip": "Matching mmproj GGUF."}),
                "edit_instruction": (
                    "STRING",
                    {
                        "default": (
                            "Enhance and reconstruct the masked region seamlessly matching "
                            "the scene's lighting, camera angle, and artistic style."
                        ),
                        "multiline": True,
                    },
                ),
                "crop_factor": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 4.0, "step": 0.1}),
                "free_vram_after": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "negative_prompt_hint": (
                    "STRING",
                    {
                        "default": "blurry, visible seams, mismatched lighting, deformed, low quality, artifacts",
                        "multiline": True,
                    },
                ),
                "model_path_override": ("STRING", {"default": ""}),
                "mmproj_path_override": ("STRING", {"default": ""}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 999}),
                "context_size": ("INT", {"default": 4096, "min": 1024, "max": 262144}),
                "vlm_config": ("GGUF_VL_MODEL",),
            },
        }

    def generate_inpaint_prompt(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        model: str,
        mmproj: str,
        edit_instruction: str,
        crop_factor: float = 1.5,
        free_vram_after: bool = True,
        negative_prompt_hint: str = "blurry, visible seams, mismatched lighting, deformed, low quality, artifacts",
        model_path_override: str = "",
        mmproj_path_override: str = "",
        gpu_layers: int = -1,
        context_size: int = 4096,
        vlm_config: ModelConfig | None = None,
    ):
        batch_size, img_h, img_w, _ = image.shape
        if batch_size == 0:
            empty_preview = torch.zeros((0, img_h, img_w, 3), dtype=torch.float32)
            return ("", negative_prompt_hint.strip(), empty_preview, "[]")

        config = _build_vlm_config(
            model,
            mmproj,
            model_path_override,
            mmproj_path_override,
            gpu_layers,
            context_size,
            vlm_config,
        )

        if mask.ndim == 2:
            mask_batch = mask.unsqueeze(0)
        elif mask.ndim >= 3:
            mask_batch = mask
        else:
            mask_batch = torch.zeros((0, img_h, img_w), dtype=torch.float32)

        previews: list[torch.Tensor] = []
        positive_prompts: list[str] = []
        bboxes_payload: list[dict[str, Any]] = []

        try:
            unload_comfy = bool(getattr(config, "uses_local_vram", True))
            MODEL_MANAGER.load(config, unload_comfy_models=unload_comfy)
            for b in range(batch_size):
                frame = image[b]
                if mask_batch.shape[0] == 0:
                    frame_mask = torch.zeros((img_h, img_w), dtype=torch.float32, device=image.device)
                else:
                    m_idx = min(b, mask_batch.shape[0] - 1)
                    frame_mask = mask_batch[m_idx]
                    if frame_mask.ndim > 2:
                        frame_mask = frame_mask[..., 0]
                    if frame_mask.shape[0] != img_h or frame_mask.shape[1] != img_w:
                        frame_mask = F.interpolate(
                            frame_mask.float().unsqueeze(0).unsqueeze(0),
                            size=(img_h, img_w),
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(0).squeeze(0)

                box = _mask_to_bounding_box(frame_mask)
                cx0, cy0, cx1, cy1 = crop_with_padding(box, img_w, img_h, crop_factor=crop_factor)
                annotated = draw_boxes_on_image(frame, [box], label="inpaint_target")
                previews.append(annotated)

                crop_patch = frame[cy0:cy1, cx0:cx1, :]
                annotated_uri = image_to_data_uri(annotated[0], max_dimension=1024)
                crop_uri = image_to_data_uri(crop_patch, max_dimension=768)

                user_text = (
                    f"User edit instruction for the highlighted target box: \"{edit_instruction.strip()}\"\n\n"
                    "Image 1 shows the full scene with the target region marked. Image 2 shows the close-up "
                    "context around the target region. Write a detailed, scene-consistent positive generation "
                    "prompt specifically for inpainting this target region so that lighting, colors, perspective, "
                    "and style blend seamlessly. Output only the positive prompt."
                )
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are an expert inpainting prompt writer. Produce a rich, descriptive "
                            "generation prompt for the target region that harmonizes with the full scene. "
                            "Output only the prompt text."
                        ),
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_text},
                            {"type": "image_url", "image_url": {"url": annotated_uri}},
                            {"type": "image_url", "image_url": {"url": crop_uri}},
                        ],
                    },
                ]
                pos_prompt = MODEL_MANAGER.chat(
                    messages,
                    max_tokens=256,
                    temperature=0.2,
                    top_p=0.9,
                    top_k=30,
                    seed=42,
                    enable_thinking=False,
                )
                positive_prompts.append(pos_prompt)
                bboxes_payload.append(
                    {
                        "frame_index": b,
                        "detections": [
                            {
                                "id": 1,
                                "box": list(box),
                                "padded_crop": [cx0, cy0, cx1, cy1],
                                "label": "inpaint_target",
                            }
                        ],
                    }
                )
        except EmbeddedLlamaError as exc:
            raise RuntimeError(f"GGUF Mask-Aware Inpaint Prompter failed: {exc}") from exc
        finally:
            if free_vram_after:
                MODEL_MANAGER.unload()

        return (
            positive_prompts[0] if len(positive_prompts) == 1 else "\n\n---\n\n".join(positive_prompts),
            negative_prompt_hint.strip(),
            torch.cat(previews, dim=0),
            json.dumps(bboxes_payload, indent=2),
        )


# ---------------------------------------------------------------------------
# 5. ZiggartSmartTileUpscaler
# ---------------------------------------------------------------------------


def _create_tile_feather_mask(
    tw: int,
    th: int,
    feather_radius: int,
    tx0: int,
    ty0: int,
    tx1: int,
    ty1: int,
    canvas_w: int,
    canvas_h: int,
) -> torch.Tensor:
    """Create a [th, tw] feather mask that tapers only on interior tile edges."""
    if feather_radius <= 0:
        return torch.ones((th, tw), dtype=torch.float32)

    r_x = min(int(feather_radius), max(1, tw // 2))
    r_y = min(int(feather_radius), max(1, th // 2))
    wx = torch.ones((tw,), dtype=torch.float32)
    wy = torch.ones((th,), dtype=torch.float32)

    if tx0 > 0:
        ramp = torch.linspace(0.0, 1.0, steps=r_x + 2, dtype=torch.float32)[1:-1]
        wx[:r_x] = torch.minimum(wx[:r_x], ramp)
    if tx1 < canvas_w:
        ramp = torch.linspace(1.0, 0.0, steps=r_x + 2, dtype=torch.float32)[1:-1]
        wx[-r_x:] = torch.minimum(wx[-r_x:], ramp)
    if ty0 > 0:
        ramp = torch.linspace(0.0, 1.0, steps=r_y + 2, dtype=torch.float32)[1:-1]
        wy[:r_y] = torch.minimum(wy[:r_y], ramp)
    if ty1 < canvas_h:
        ramp = torch.linspace(1.0, 0.0, steps=r_y + 2, dtype=torch.float32)[1:-1]
        wy[-r_y:] = torch.minimum(wy[-r_y:], ramp)

    return wy.unsqueeze(1) * wx.unsqueeze(0)


def _compute_tile_grid(canvas_w: int, canvas_h: int, tile_size: int, overlap: int) -> list[tuple[int, int, int, int]]:
    """
    Computes mod-8 aligned overlapping tile coordinates (x0, y0, x1, y1) covering
    the entire (canvas_w, canvas_h) image.
    """
    tw = min(canvas_w, max(64, (tile_size // 8) * 8))
    th = min(canvas_h, max(64, (tile_size // 8) * 8))
    actual_overlap = min(overlap, tw - max(8, tw // 4))
    stride_x = max(8, tw - actual_overlap)
    stride_y = max(8, th - actual_overlap)

    def _positions(total: int, span: int, stride: int) -> list[int]:
        if span >= total:
            return [0]
        coords = list(range(0, total - span, stride))
        if not coords or coords[-1] + span < total:
            coords.append(total - span)
        return coords

    xs = _positions(canvas_w, tw, stride_x)
    ys = _positions(canvas_h, th, stride_y)
    tiles: list[tuple[int, int, int, int]] = []
    for y0 in ys:
        for x0 in xs:
            tiles.append((x0, y0, x0 + tw, y0 + th))
    return tiles


def _defringe_rgba_for_upscale(image: torch.Tensor, passes: int = 4) -> torch.Tensor:
    """Bleeds foreground RGB colors into alpha < 0.05 pixels to avoid dark edge halos when upscaling."""
    rgb = image[:, :, :, :3].permute(0, 3, 1, 2).float()
    alpha = image[:, :, :, 3:4].permute(0, 3, 1, 2).float()
    valid = (alpha >= 0.05).float()
    cur_rgb = rgb * valid
    cur_valid = valid
    kernel = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=image.device)
    for _ in range(passes):
        need = (cur_valid < 0.5).float()
        if not bool(need.any()):
            break
        sum_rgb = F.conv2d(cur_rgb, kernel.expand(3, 1, 3, 3), padding=1, groups=3)
        cnt = F.conv2d(cur_valid, kernel, padding=1)
        has_nbr = (cnt > 0.0).float() * need
        avg_rgb = sum_rgb / cnt.clamp(min=1.0)
        cur_rgb = cur_rgb * (1.0 - has_nbr) + avg_rgb * has_nbr
        cur_valid = torch.maximum(cur_valid, has_nbr)
    out = image.clone()
    out[:, :, :, :3] = cur_rgb.permute(0, 2, 3, 1).to(dtype=image.dtype).clamp(0.0, 1.0)
    return out


class ZiggartSmartTileUpscaler(ZiggartDetailerKrea2):
    """
    Tiled upscaler for Krea 2 Turbo with optional local GGUF VLM per-tile prompting
    (preventing subject hallucinations in background tiles) and seamless feathered blending.
    """

    DESCRIPTION = (
        "Upsamples an image into overlapping tiles, optionally uses a local GGUF VLM to write "
        "tile-specific prompts, refines each tile with Krea 2 Turbo, and blends them seamlessly."
    )
    CATEGORY = "Ziggart/Detailer"
    FUNCTION = "upscale"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("upscaled_image", "tile_batch", "tile_prompts")
    OUTPUT_TOOLTIPS = (
        "Final seamlessly blended high-resolution image.",
        "Batch of refined tiles.",
        "JSON list of prompts used for each tile.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        models, projectors = _gguf_files()
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Source image or batch to upscale."}),
                "model": ("MODEL", {"tooltip": "Krea 2 Turbo diffusion model."}),
                "clip": ("CLIP", {"tooltip": "CLIP text encoder."}),
                "vae": ("VAE", {"tooltip": "VAE encoder/decoder."}),
                "upscale_by": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 4.0, "step": 0.25}),
                "tile_size": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 64}),
                "tile_overlap": ("INT", {"default": 128, "min": 16, "max": 512, "step": 16}),
                "enable_vlm_tile_prompts": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "When enabled, uses the GGUF VLM to describe each tile individually. Disable for fast pure-Krea2 tiled upscaling.",
                    },
                ),
                "base_positive_prompt": (
                    "STRING",
                    {
                        "default": "ultra-detailed, sharp focus, high resolution, natural texture, 8k",
                        "multiline": True,
                    },
                ),
                "negative_prompt": (
                    "STRING",
                    {
                        "default": "blurry, pixelated, artifacts, seams, oversharpened, noise, low quality",
                        "multiline": True,
                    },
                ),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 20.0, "step": 0.1}),
                "denoise": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05}),
                "sampler_name": (SAMPLER_NAMES, {"default": "euler"}),
                "scheduler": (SCHEDULER_NAMES, {"default": "simple"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "free_vram_after": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "vlm_model": (models, {"tooltip": "GGUF VLM used when enable_vlm_tile_prompts is True."}),
                "vlm_mmproj": (projectors, {"tooltip": "Matching mmproj GGUF."}),
                "vlm_model_override": ("STRING", {"default": ""}),
                "vlm_mmproj_override": ("STRING", {"default": ""}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 999}),
                "context_size": ("INT", {"default": 4096, "min": 1024, "max": 262144}),
                "use_latent_mask": ("BOOLEAN", {"default": True}),
                "vlm_config": ("GGUF_VL_MODEL",),
                "alpha_aware": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "When input is RGBA, defringe RGB edges before tiling and smoothly upscale alpha without dark halos.",
                    },
                ),
                "only_frame_indices": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional comma-separated frame indices (e.g. '0,3,5') or ZiggartVLMImageCritic critique_report JSON to run Krea2 tile upscaling only on selected/failing frames while bicubic-preserving the rest.",
                    },
                ),
            },
        }

    @staticmethod
    def _parse_only_frame_indices(only_frame_indices: str, batch_size: int) -> set[int] | None:
        raw = (only_frame_indices or "").strip()
        if not raw:
            return None
        if raw.startswith("{"):
            try:
                payload = json.loads(raw)
                if isinstance(payload, dict):
                    if isinstance(payload.get("failing_frame_indices"), list):
                        return {
                            int(i)
                            for i in payload["failing_frame_indices"]
                            if isinstance(i, (int, float)) and 0 <= int(i) < batch_size
                        }
                    if isinstance(payload.get("frames"), list):
                        return {
                            int(f["frame_index"])
                            for f in payload["frames"]
                            if isinstance(f, dict)
                            and "frame_index" in f
                            and not bool(f.get("passed", True))
                            and 0 <= int(f["frame_index"]) < batch_size
                        }
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        selected: set[int] = set()
        for tok in re.split(r"[,;\s]+", raw):
            t = tok.strip()
            if not t:
                continue
            try:
                idx = int(t)
            except ValueError:
                continue
            if 0 <= idx < batch_size:
                selected.add(idx)
        return selected

    def upscale(
        self,
        image: torch.Tensor,
        model: Any,
        clip: Any,
        vae: Any,
        upscale_by: float,
        tile_size: int,
        tile_overlap: int,
        enable_vlm_tile_prompts: bool,
        base_positive_prompt: str,
        negative_prompt: str,
        steps: int,
        cfg: float,
        denoise: float,
        sampler_name: str,
        scheduler: str,
        seed: int,
        free_vram_after: bool,
        vlm_model: str = NO_MODEL,
        vlm_mmproj: str = NO_MMPROJ,
        vlm_model_override: str = "",
        vlm_mmproj_override: str = "",
        gpu_layers: int = -1,
        context_size: int = 4096,
        use_latent_mask: bool = True,
        vlm_config: ModelConfig | None = None,
        alpha_aware: bool = True,
        only_frame_indices: str = "",
    ):
        batch_size, img_h, img_w, channels = image.shape
        up_w = max(64, int(round(img_w * max(1.0, upscale_by) / 8.0)) * 8)
        up_h = max(64, int(round(img_h * max(1.0, upscale_by) / 8.0)) * 8)

        if batch_size == 0:
            empty_out = torch.zeros((0, up_h, up_w, channels), dtype=image.dtype, device=image.device)
            empty_tiles = torch.zeros((0, min(up_h, max(64, int(tile_size))), min(up_w, max(64, int(tile_size))), channels), dtype=image.dtype, device=image.device)
            return (empty_out, empty_tiles, "[]")

        # Bicubic upscale full batch (with optional RGBA edge defringing + smooth bilinear alpha)
        if channels == 4 and alpha_aware:
            defringed = _defringe_rgba_for_upscale(image)
            rgb_up = _safe_interpolate_nhwc(defringed[:, :, :, :3], size=(up_h, up_w), mode="bicubic")
            alpha_up = _safe_interpolate_nhwc(image[:, :, :, 3:4], size=(up_h, up_w), mode="bilinear").clamp(0.0, 1.0)
            upscaled_base = torch.cat([rgb_up, alpha_up], dim=-1)
        else:
            upscaled_base = _safe_interpolate_nhwc(image, size=(up_h, up_w), mode="bicubic")

        tiles = _compute_tile_grid(up_w, up_h, tile_size=tile_size, overlap=tile_overlap)
        base_suffix = base_positive_prompt.strip()
        selected_frames = self._parse_only_frame_indices(only_frame_indices, batch_size)
        active_frame_set = set(range(batch_size)) if selected_frames is None else selected_frames

        if not active_frame_set:
            skipped_log = [
                {
                    "frame_index": b,
                    "status": "skipped_bicubic_preserved",
                    "tile_index": None,
                    "tile_box": None,
                    "prompt": "",
                }
                for b in range(batch_size)
            ]
            t0_w = (tiles[0][2] - tiles[0][0]) if tiles else min(up_w, max(64, int(tile_size)))
            t0_h = (tiles[0][3] - tiles[0][1]) if tiles else min(up_h, max(64, int(tile_size)))
            empty_tiles = torch.zeros((0, t0_h, t0_w, channels), dtype=upscaled_base.dtype, device=upscaled_base.device)
            return (upscaled_base, empty_tiles, json.dumps(skipped_log, indent=2))

        # Phase 1: Optional VLM per-tile captioning (only on selected frames)
        batch_tile_prompts: dict[int, list[str]] = {}
        prompts_log: list[dict[str, Any]] = []

        if enable_vlm_tile_prompts:
            config = _build_vlm_config(
                vlm_model,
                vlm_mmproj,
                vlm_model_override,
                vlm_mmproj_override,
                gpu_layers,
                context_size,
                vlm_config,
                label_prefix="vlm",
            )
            try:
                unload_comfy = bool(getattr(config, "uses_local_vram", True))
                MODEL_MANAGER.load(config, unload_comfy_models=unload_comfy)
                tile_inst = (
                    "Briefly describe only the visible content, textures, and lighting in this image tile "
                    "in one concise sentence. Do not guess unseen objects outside the tile."
                )
                for b in range(batch_size):
                    if b not in active_frame_set:
                        prompts_log.append(
                            {
                                "frame_index": b,
                                "status": "skipped_bicubic_preserved",
                                "tile_index": None,
                                "tile_box": None,
                                "prompt": "",
                            }
                        )
                        continue
                    tile_tensors = [upscaled_base[b, ty0:ty1, tx0:tx1, :] for tx0, ty0, tx1, ty1 in tiles]
                    tile_seeds = [
                        int((seed + b * 101 + t_idx * 17) & 0x7FFFFFFF)
                        for t_idx in range(len(tiles))
                    ]
                    descs = _describe_crops_batch_with_vlm(
                        tile_tensors,
                        instruction=tile_inst,
                        max_tokens=96,
                        seeds=tile_seeds,
                    )
                    frame_prompts: list[str] = []
                    for t_idx, ((tx0, ty0, tx1, ty1), desc) in enumerate(zip(tiles, descs)):
                        combined = f"{desc}, {base_suffix}" if (desc and base_suffix) else (desc or base_suffix)
                        frame_prompts.append(combined)
                        prompts_log.append(
                            {
                                "frame_index": b,
                                "tile_index": t_idx,
                                "tile_box": [tx0, ty0, tx1, ty1],
                                "prompt": combined,
                            }
                        )
                    batch_tile_prompts[b] = frame_prompts
            finally:
                if free_vram_after:
                    MODEL_MANAGER.unload()
        else:
            fallback_prompt = base_suffix or "high resolution, sharp details"
            for b in range(batch_size):
                if b not in active_frame_set:
                    prompts_log.append(
                        {
                            "frame_index": b,
                            "status": "skipped_bicubic_preserved",
                            "tile_index": None,
                            "tile_box": None,
                            "prompt": "",
                        }
                    )
                    continue
                frame_prompts = [fallback_prompt for _ in tiles]
                batch_tile_prompts[b] = frame_prompts
                for t_idx, (tx0, ty0, tx1, ty1) in enumerate(tiles):
                    prompts_log.append(
                        {
                            "frame_index": b,
                            "tile_index": t_idx,
                            "tile_box": [tx0, ty0, tx1, ty1],
                            "prompt": fallback_prompt,
                        }
                    )

        # Phase 2: Tiled Krea 2 Turbo Sampling & Feathered Accumulation
        shared_pos_cond, shared_neg_cond = self._encode_prompts(
            clip, base_suffix or "high resolution, sharp details", negative_prompt
        )
        all_refined_tiles: list[torch.Tensor] = []
        final_frames: list[torch.Tensor] = []
        feather_radius = max(4, tile_overlap // 2)

        for b in range(batch_size):
            frame_up = upscaled_base[b : b + 1]
            if b not in active_frame_set:
                final_frames.append(ensure_rgb_tensor(frame_up) if channels < 3 else frame_up)
                continue

            accum_rgb = torch.zeros((1, up_h, up_w, 3), dtype=frame_up.dtype, device=frame_up.device)
            accum_weight = torch.zeros((1, up_h, up_w, 1), dtype=frame_up.dtype, device=frame_up.device)

            for t_idx, (tx0, ty0, tx1, ty1) in enumerate(tiles):
                tw, th = tx1 - tx0, ty1 - ty0
                tile_crop = ensure_rgb_tensor(frame_up[:, ty0:ty1, tx0:tx1, :])
                tile_prompt = batch_tile_prompts[b][t_idx]

                if enable_vlm_tile_prompts:
                    pos_cond = self._encode_single_prompt(clip, tile_prompt)
                else:
                    pos_cond = shared_pos_cond

                weight_2d = _create_tile_feather_mask(
                    tw, th, feather_radius, tx0, ty0, tx1, ty1, up_w, up_h
                )
                latent_mask = weight_2d.unsqueeze(0) if use_latent_mask and len(tiles) > 1 else None

                cur_seed = (seed + b * 997 + t_idx * 37) & 0xFFFFFFFFFFFFFFFF
                refined_tile = self._execute_sampling(
                    model=model,
                    clip=clip,
                    vae=vae,
                    crop_tensor=tile_crop,
                    positive_prompt=tile_prompt,
                    negative_prompt=negative_prompt,
                    steps=steps,
                    cfg=cfg,
                    sampler_name=sampler_name,
                    scheduler=scheduler,
                    denoise=denoise,
                    seed=cur_seed,
                    pos_cond=pos_cond,
                    neg_cond=shared_neg_cond,
                    noise_mask=latent_mask,
                )
                refined_tile_rgb = ensure_rgb_tensor(refined_tile)
                all_refined_tiles.append(refined_tile_rgb.clone())

                if refined_tile_rgb.shape[1] != th or refined_tile_rgb.shape[2] != tw:
                    refined_tile_rgb = _safe_interpolate_nhwc(refined_tile_rgb, size=(th, tw), mode="bicubic")
                refined_tile_rgb = refined_tile_rgb.clamp(0.0, 1.0).to(
                    device=frame_up.device, dtype=frame_up.dtype
                )

                w_4d = weight_2d.to(device=frame_up.device, dtype=frame_up.dtype).unsqueeze(0).unsqueeze(-1)
                # Ensure strictly positive weight everywhere so boundary pixels never divide by zero
                w_4d = torch.clamp(w_4d, min=1e-3)
                accum_rgb[:, ty0:ty1, tx0:tx1, :] += refined_tile_rgb * w_4d
                accum_weight[:, ty0:ty1, tx0:tx1, :] += w_4d

            blended_rgb = (accum_rgb / torch.clamp(accum_weight, min=1e-5)).clamp(0.0, 1.0)
            if channels == 4:
                out_frame = torch.cat([blended_rgb, frame_up[:, :, :, 3:]], dim=-1)
            else:
                out_frame = blended_rgb
            final_frames.append(out_frame)

        t0_w = (tiles[0][2] - tiles[0][0]) if tiles else min(up_w, max(64, int(tile_size)))
        t0_h = (tiles[0][3] - tiles[0][1]) if tiles else min(up_h, max(64, int(tile_size)))
        out_tile_channels = 4 if channels == 4 else 3
        tiles_out = (
            standardize_and_batch_crops(all_refined_tiles)
            if all_refined_tiles
            else torch.zeros((0, t0_h, t0_w, out_tile_channels), dtype=upscaled_base.dtype, device=upscaled_base.device)
        )
        return (
            torch.cat(final_frames, dim=0),
            tiles_out,
            json.dumps(prompts_log, indent=2),
        )


# ---------------------------------------------------------------------------
# 6. ZiggartMultiSubjectDetailer
# ---------------------------------------------------------------------------


class ZiggartMultiSubjectDetailer(ZiggartDetailerKrea2):
    """
    Multi-Subject Grounded Detailer designed for Duo / Trio / Multi-Character scenes.
    Locates up to 3 distinct targets with WeVisOne-VL in Phase 1, then refines each
    subject crop with Krea 2 Turbo using its own dedicated positive prompt in Phase 2.
    """

    DESCRIPTION = (
        "Locates up to 3 distinct characters or subjects using WeVisOne-VL and refines "
        "each subject crop with Krea 2 Turbo using its own dedicated character prompt "
        "(pairs directly with Ziggart Canonical Theme Resolver's character_1/2/3_prompt outputs)."
    )
    CATEGORY = "Ziggart/Detailer"
    FUNCTION = "refine_multi_subject"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = (
        "image",
        "cropped_refined",
        "detection_preview",
        "composite_mask",
        "subjects_log_json",
    )
    OUTPUT_TOOLTIPS = (
        "Final composited image with all detected subjects refined using their respective prompts.",
        "Batch of refined subject crops.",
        "Preview image showing bounding boxes for all detected subjects.",
        "Full-size composite mask of all refined regions.",
        "JSON log of detected subjects, boxes, and applied prompts.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        models, projectors = _gguf_files()
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "detector_model": (models,),
                "detector_mmproj": (projectors,),
                "subject_1_target": ("STRING", {"default": "female character", "multiline": False}),
                "subject_1_detail_prompt": (
                    "STRING",
                    {"default": "ultra-detailed female character, sharp eyes and facial features, 8k", "multiline": True},
                ),
                "subject_2_target": ("STRING", {"default": "male character", "multiline": False}),
                "subject_2_detail_prompt": (
                    "STRING",
                    {"default": "", "multiline": True, "tooltip": "Leave blank to skip Subject 2."},
                ),
                "subject_3_target": ("STRING", {"default": "creature or companion", "multiline": False}),
                "subject_3_detail_prompt": (
                    "STRING",
                    {"default": "", "multiline": True, "tooltip": "Leave blank to skip Subject 3."},
                ),
                "detail_negative_prompt": (
                    "STRING",
                    {"default": "blurry, noisy, deformed, low quality, artifacts", "multiline": True},
                ),
                "crop_factor": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 4.0, "step": 0.1}),
                "target_detail_resolution": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 64}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 20.0, "step": 0.1}),
                "denoise": ("FLOAT", {"default": 0.40, "min": 0.0, "max": 1.0, "step": 0.05}),
                "sampler_name": (SAMPLER_NAMES, {"default": "euler"}),
                "scheduler": (SCHEDULER_NAMES, {"default": "simple"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "feather_mask": ("INT", {"default": 16, "min": 0, "max": 128}),
                "free_vram_after": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "detector_model_override": ("STRING", {"default": ""}),
                "detector_mmproj_override": ("STRING", {"default": ""}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 999}),
                "context_size": ("INT", {"default": 4096, "min": 1024, "max": 262144}),
                "use_latent_mask": ("BOOLEAN", {"default": True}),
                "skip_upscale_if_larger": ("BOOLEAN", {"default": True}),
                "vlm_config": ("GGUF_VL_MODEL",),
            },
        }

    def refine_multi_subject(
        self,
        image: torch.Tensor,
        model: Any,
        clip: Any,
        vae: Any,
        detector_model: str,
        detector_mmproj: str,
        subject_1_target: str,
        subject_1_detail_prompt: str,
        subject_2_target: str,
        subject_2_detail_prompt: str,
        subject_3_target: str,
        subject_3_detail_prompt: str,
        detail_negative_prompt: str,
        crop_factor: float,
        target_detail_resolution: int,
        steps: int,
        cfg: float,
        denoise: float,
        sampler_name: str,
        scheduler: str,
        seed: int,
        feather_mask: int,
        free_vram_after: bool,
        detector_model_override: str = "",
        detector_mmproj_override: str = "",
        gpu_layers: int = -1,
        context_size: int = 4096,
        use_latent_mask: bool = True,
        skip_upscale_if_larger: bool = True,
        vlm_config: ModelConfig | None = None,
    ):
        config = _build_vlm_config(
            detector_model,
            detector_mmproj,
            detector_model_override,
            detector_mmproj_override,
            gpu_layers,
            context_size,
            vlm_config,
            label_prefix="detector",
        )

        active_subjects: list[tuple[int, str, str]] = []
        for s_idx, (tgt, prm) in enumerate(
            [
                (subject_1_target, subject_1_detail_prompt),
                (subject_2_target, subject_2_detail_prompt),
                (subject_3_target, subject_3_detail_prompt),
            ],
            start=1,
        ):
            if tgt.strip() and prm.strip():
                active_subjects.append((s_idx, tgt.strip(), prm.strip()))

        batch_size, img_h, img_w, _ = image.shape
        if batch_size == 0:
            empty_img = torch.zeros((0, img_h, img_w, 3), dtype=torch.float32)
            empty_mask = torch.zeros((0, img_h, img_w), dtype=torch.float32)
            empty_crops = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
            return (empty_img, empty_crops, empty_img, empty_mask, "[]")
        final_images: list[torch.Tensor] = []
        previews: list[torch.Tensor] = []
        all_masks: list[torch.Tensor] = []
        refined_crops_list: list[torch.Tensor] = []
        subjects_log: list[dict[str, Any]] = []

        # Phase 1: Ground all active subjects across all frames while VLM is loaded once
        # frame_tasks[b] = list of (s_idx, target_label, box, detail_prompt)
        frame_tasks: list[list[tuple[int, str, tuple[int, int, int, int], str]]] = []
        try:
            for b in range(batch_size):
                frame_3d = image[b]
                tasks_for_frame: list[tuple[int, str, tuple[int, int, int, int], str]] = []
                all_frame_boxes: list[tuple[int, int, int, int]] = []
                for s_idx, tgt_label, pos_prompt in active_subjects:
                    boxes, _ = detect_objects_with_vlm(
                        frame_image=frame_3d,
                        model_path=config.model_path,
                        mmproj_path=config.mmproj_path,
                        detection_prompt=tgt_label,
                        max_detections=1,
                        gpu_layers=config.gpu_layers,
                        context_size=config.context_size,
                        unload_detector_before_sampling=False,
                        vlm_config=config,
                    )
                    if boxes:
                        box = boxes[0]
                        tasks_for_frame.append((s_idx, tgt_label, box, pos_prompt))
                        all_frame_boxes.append(box)
                        subjects_log.append(
                            {
                                "frame_index": b,
                                "subject_slot": s_idx,
                                "target": tgt_label,
                                "box": list(box),
                                "detail_prompt": pos_prompt,
                            }
                        )
                frame_tasks.append(tasks_for_frame)
                previews.append(draw_boxes_on_image(frame_3d, all_frame_boxes, label="subject"))
        finally:
            if free_vram_after:
                MODEL_MANAGER.unload()

        # Phase 2: Resample each grounded subject with its own CLIP conditioning
        any_tasks = any(len(t) > 0 for t in frame_tasks)
        neg_cond = None
        if any_tasks:
            neg_cond = self._encode_single_prompt(clip, detail_negative_prompt)

        for b in range(batch_size):
            frame = image[b : b + 1]
            out_frame = frame.clone() if frame.shape[-1] >= 3 else ensure_rgb_tensor(frame).clone()
            full_mask = torch.zeros((img_h, img_w), dtype=torch.float32)
            tasks = frame_tasks[b]

            for t_i, (s_idx, _tgt_label, box, pos_prompt) in enumerate(tasks):
                cx0, cy0, cx1, cy1 = crop_with_padding(box, img_w, img_h, crop_factor=crop_factor)
                crop_orig = frame[:, cy0:cy1, cx0:cx1, :]
                ch, cw = cy1 - cy0, cx1 - cx0

                max_side = max(ch, cw)
                if skip_upscale_if_larger and max_side >= target_detail_resolution:
                    target_w = max(64, (cw // 8) * 8)
                    target_h = max(64, (ch // 8) * 8)
                else:
                    scale = target_detail_resolution / float(max_side)
                    target_w = max(64, int(round(cw * scale / 8.0)) * 8)
                    target_h = max(64, int(round(ch * scale / 8.0)) * 8)

                if target_h == ch and target_w == cw:
                    crop_high = crop_orig.clone()
                else:
                    crop_high = _safe_interpolate_nhwc(crop_orig, size=(target_h, target_w), mode="bicubic")

                pos_cond = self._encode_single_prompt(clip, pos_prompt)
                latent_noise_mask = None
                if use_latent_mask and feather_mask > 0:
                    scaled_feather = compute_scaled_feather(feather_mask, cw, ch, target_w, target_h)
                    latent_noise_mask = create_feathered_mask(
                        target_w, target_h, feather_radius=scaled_feather
                    ).unsqueeze(0)

                cur_seed = (seed + b * 997 + s_idx * 53 + t_i * 19) & 0xFFFFFFFFFFFFFFFF
                refined_high = self._execute_sampling(
                    model=model,
                    clip=clip,
                    vae=vae,
                    crop_tensor=crop_high,
                    positive_prompt=pos_prompt,
                    negative_prompt=detail_negative_prompt,
                    steps=steps,
                    cfg=cfg,
                    sampler_name=sampler_name,
                    scheduler=scheduler,
                    denoise=denoise,
                    seed=cur_seed,
                    pos_cond=pos_cond,
                    neg_cond=neg_cond,
                    noise_mask=latent_noise_mask,
                )
                refined_crops_list.append(ensure_rgb_tensor(refined_high).clone())

                if refined_high.shape[1] == ch and refined_high.shape[2] == cw:
                    refined_orig = refined_high.clamp(0.0, 1.0)
                else:
                    refined_orig = _safe_interpolate_nhwc(refined_high, size=(ch, cw), mode="bicubic")

                refined_orig = refined_orig.to(device=out_frame.device, dtype=out_frame.dtype)
                feather_m = create_feathered_mask(cw, ch, feather_radius=feather_mask).to(
                    device=out_frame.device, dtype=out_frame.dtype
                )
                feather_4d = feather_m.unsqueeze(0).unsqueeze(-1)

                current_rgb = out_frame[:, cy0:cy1, cx0:cx1, :3]
                out_frame[:, cy0:cy1, cx0:cx1, :3] = (
                    ensure_rgb_tensor(refined_orig) * feather_4d + current_rgb * (1.0 - feather_4d)
                )
                full_mask[cy0:cy1, cx0:cx1] = torch.maximum(
                    full_mask[cy0:cy1, cx0:cx1], feather_m.detach().cpu().float()
                )

            final_images.append(out_frame)
            all_masks.append(full_mask.unsqueeze(0))

        return (
            torch.cat(final_images, dim=0),
            standardize_and_batch_crops(refined_crops_list),
            torch.cat(previews, dim=0),
            torch.cat(all_masks, dim=0),
            json.dumps(subjects_log, indent=2),
        )


# ---------------------------------------------------------------------------
# 8. Upgrade B Node 1: ZiggartContourMaskRefiner
# ---------------------------------------------------------------------------


def _safe_quantile_2d(tensor_2d: torch.Tensor, q: float) -> torch.Tensor:
    """Computes quantile safely on large 2D tensors without exceeding PyTorch's 16M element cap."""
    flat = tensor_2d.reshape(-1)
    if flat.numel() > 1_000_000:
        step = max(1, flat.numel() // 1_000_000)
        flat = flat[::step]
    return torch.quantile(flat, q)


def _extract_subject_contour_mask(
    crop_rgb: torch.Tensor,
    mode: str = "edge_and_chroma_guided",
    expand_px: int = 6,
    feather_px: int = 12,
    min_fill: float = 0.15,
) -> torch.Tensor:
    """
    Computes a tight [H, W] float32 subject contour mask from an RGB crop [1, H, W, 3]
    using border background modeling, chroma/luma contrast, Sobel edge energy,
    morphological dilation/closing, and smooth boundary feathering.
    """
    _, ch, cw, _ = crop_rgb.shape
    device = crop_rgb.device
    rgb = ensure_rgb_tensor(crop_rgb)[0].float().clamp(0.0, 1.0)

    yy = torch.linspace(-1.0, 1.0, steps=ch, device=device).unsqueeze(1).expand(ch, cw)
    xx = torch.linspace(-1.0, 1.0, steps=cw, device=device).unsqueeze(0).expand(ch, cw)
    dist_sq = xx * xx + yy * yy
    ellipse_prior = torch.exp(-1.65 * dist_sq).clamp(0.0, 1.0)

    if mode == "soft_ellipse_fallback":
        raw_mask = (ellipse_prior > 0.28).float()
    else:
        # Sample outer border strip (top/bottom/left/right 8% rim) to estimate local background color
        rim_h = max(1, int(round(ch * 0.08)))
        rim_w = max(1, int(round(cw * 0.08)))
        border_pixels = torch.cat(
            [
                rgb[:rim_h, :, :].reshape(-1, 3),
                rgb[-rim_h:, :, :].reshape(-1, 3),
                rgb[:, :rim_w, :].reshape(-1, 3),
                rgb[:, -rim_w:, :].reshape(-1, 3),
            ],
            dim=0,
        )
        bg_mean = border_pixels.mean(dim=0, keepdim=True).unsqueeze(0)  # [1, 1, 3]
        bg_std = border_pixels.std(dim=0, keepdim=True).unsqueeze(0).clamp(min=0.04)

        color_dist = torch.sqrt(((rgb - bg_mean) / bg_std).pow(2).mean(dim=-1) + 1e-6)
        color_norm = (color_dist / (_safe_quantile_2d(color_dist, 0.92).clamp(min=0.15))).clamp(0.0, 1.0)

        # Sobel edge energy on luminance
        luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).unsqueeze(0).unsqueeze(0)
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device).view(1, 1, 3, 3)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=device).view(1, 1, 3, 3)
        luma_pad = F.pad(luma, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(luma_pad, kx)
        gy = F.conv2d(luma_pad, ky)
        grad = torch.sqrt(gx * gx + gy * gy + 1e-6).squeeze(0).squeeze(0)
        grad_norm = (grad / (_safe_quantile_2d(grad, 0.92).clamp(min=0.05))).clamp(0.0, 1.0)

        if mode == "adaptive_otsu_silhouette":
            salience = 0.70 * color_norm + 0.30 * ellipse_prior
        elif mode == "center_salience_matting":
            salience = 0.45 * color_norm + 0.20 * grad_norm + 0.35 * ellipse_prior
        else:  # edge_and_chroma_guided
            salience = 0.55 * color_norm + 0.25 * grad_norm + 0.20 * ellipse_prior

        thresh = float(salience.mean().item()) * 0.92
        raw_mask = (salience >= thresh).float()

        # Guarantee minimum foreground fill so sparse crops never collapse to zero
        fill_ratio = float(raw_mask.mean().item())
        if fill_ratio < float(min_fill):
            q_val = max(0.05, min(0.95, 1.0 - float(min_fill)))
            q_thresh = _safe_quantile_2d(salience, q_val)
            raw_mask = torch.maximum(raw_mask, (salience >= q_thresh).float())

    # Morphological closing (dilate then erode) to fill interior holes
    m4 = raw_mask.unsqueeze(0).unsqueeze(0)
    close_k = 5
    m4 = F.max_pool2d(m4, kernel_size=close_k, stride=1, padding=close_k // 2)
    m4 = -F.max_pool2d(-m4, kernel_size=close_k, stride=1, padding=close_k // 2)

    # Apply user expand / contract
    if expand_px > 0:
        k = int(expand_px) * 2 + 1
        m4 = F.max_pool2d(m4, kernel_size=k, stride=1, padding=int(expand_px))
    elif expand_px < 0:
        k = abs(int(expand_px)) * 2 + 1
        m4 = -F.max_pool2d(-m4, kernel_size=k, stride=1, padding=abs(int(expand_px)))

    # Smooth feathering via repeated average pooling + outer boundary taper
    if feather_px > 0:
        fk = max(3, (int(feather_px) // 2) * 2 + 1)
        pad_f = fk // 2
        for _ in range(2):
            m4 = F.avg_pool2d(F.pad(m4, (pad_f, pad_f, pad_f, pad_f), mode="replicate"), kernel_size=fk, stride=1)

    contour = m4.squeeze(0).squeeze(0).clamp(0.0, 1.0)
    border_feather = create_feathered_mask(cw, ch, feather_radius=max(2, int(feather_px))).to(
        device=device, dtype=contour.dtype
    )
    return (contour * border_feather).clamp(0.0, 1.0)


class ZiggartContourMaskRefiner:
    """
    Refines rectangular bounding boxes (from WeVisOne-VL, VLM Critic, or Spatial Layout Designer)
    into tight subject-contour alpha masks so detailer passes never cause background halos
    around fingers, hair strands, or weapons.
    """

    DESCRIPTION = (
        "Converts rectangular bounding boxes into tight subject-contour alpha masks using "
        "border-background contrast, Sobel edge energy, morphological closing, and smooth feathering."
    )
    CATEGORY = "Ziggart/Detector"
    FUNCTION = "refine_contours"
    RETURN_TYPES = ("MASK", "MASK", "IMAGE", "ZIGGART_BBOX")
    RETURN_NAMES = (
        "combined_contour_mask",
        "crop_contour_masks",
        "contour_overlay_preview",
        "refined_bboxes",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "refinement_mode": (
                    [
                        "edge_and_chroma_guided",
                        "center_salience_matting",
                        "adaptive_otsu_silhouette",
                        "soft_ellipse_fallback",
                    ],
                    {"default": "edge_and_chroma_guided"},
                ),
                "crop_factor": ("FLOAT", {"default": 1.3, "min": 1.0, "max": 3.0, "step": 0.05}),
                "expand_contour_px": ("INT", {"default": 6, "min": -32, "max": 64, "step": 1}),
                "feather_radius_px": ("INT", {"default": 12, "min": 0, "max": 128, "step": 1}),
                "min_foreground_fill": ("FLOAT", {"default": 0.15, "min": 0.02, "max": 0.95, "step": 0.01}),
            },
            "optional": {
                "bboxes_json": ("STRING", {"default": "[]", "multiline": True}),
                "bboxes": ("ZIGGART_BBOX",),
            },
        }

    def refine_contours(
        self,
        image: torch.Tensor,
        refinement_mode: str = "edge_and_chroma_guided",
        crop_factor: float = 1.3,
        expand_contour_px: int = 6,
        feather_radius_px: int = 12,
        min_foreground_fill: float = 0.15,
        bboxes_json: str = "[]",
        bboxes: Any = None,
    ):
        batch_size, img_h, img_w, _ = image.shape
        if batch_size == 0:
            empty_combined = torch.zeros((0, img_h, img_w), dtype=torch.float32)
            empty_crops = torch.zeros((0, 64, 64), dtype=torch.float32)
            empty_preview = torch.zeros((0, img_h, img_w, 3), dtype=torch.float32)
            return (empty_combined, empty_crops, empty_preview, [])

        records: list[dict[str, Any]] = []
        if bboxes is not None:
            if isinstance(bboxes, list):
                for item in bboxes:
                    rec = _sanitize_bbox_item(item, img_w, img_h, batch_size, crop_factor=crop_factor)
                    if rec is not None:
                        records.append(rec)
        if not records and bboxes_json and bboxes_json.strip():
            records = _parse_bboxes_json_payload(bboxes_json, batch_size, img_w, img_h, crop_factor)
        if not records:
            # Default to full frame if no boxes were provided
            records = [
                {"frame_index": i, "box": (0, 0, img_w, img_h), "padded_crop": (0, 0, img_w, img_h)}
                for i in range(batch_size)
            ]

        combined_masks = torch.zeros((batch_size, img_h, img_w), dtype=torch.float32)
        crop_masks_list: list[torch.Tensor] = []
        refined_bboxes_out: list[dict[str, Any]] = []
        preview_frames = ensure_rgb_tensor(image).clone().detach().cpu()

        for rec in records:
            f_idx = min(max(0, int(rec["frame_index"])), batch_size - 1)
            cx0, cy0, cx1, cy1 = rec["padded_crop"]
            ch, cw = cy1 - cy0, cx1 - cx0
            if ch <= 0 or cw <= 0:
                continue

            crop_rgb = ensure_rgb_tensor(image[f_idx : f_idx + 1, cy0:cy1, cx0:cx1, :])
            contour_m = _extract_subject_contour_mask(
                crop_rgb,
                mode=refinement_mode,
                expand_px=expand_contour_px,
                feather_px=feather_radius_px,
                min_fill=min_foreground_fill,
            ).detach().cpu()

            crop_masks_list.append(contour_m.unsqueeze(0))
            combined_masks[f_idx, cy0:cy1, cx0:cx1] = torch.maximum(
                combined_masks[f_idx, cy0:cy1, cx0:cx1], contour_m
            )

            # Tint contour region on preview frame
            tint = torch.tensor([0.15, 0.95, 0.65], dtype=torch.float32).view(1, 1, 3)
            alpha = (contour_m.unsqueeze(-1) * 0.42).clamp(0.0, 1.0)
            preview_frames[f_idx, cy0:cy1, cx0:cx1, :] = (
                preview_frames[f_idx, cy0:cy1, cx0:cx1, :] * (1.0 - alpha) + tint * alpha
            )

            refined_bboxes_out.append(
                {
                    "frame_index": f_idx,
                    "box": rec["box"],
                    "padded_crop": (cx0, cy0, cx1, cy1),
                    "contour_mask": contour_m,
                }
            )

        if not crop_masks_list:
            batched_crop_masks = torch.zeros((1, 64, 64), dtype=torch.float32)
        else:
            max_h = max(m.shape[1] for m in crop_masks_list)
            max_w = max(m.shape[2] for m in crop_masks_list)
            norm_m = []
            for m in crop_masks_list:
                if m.shape[1] == max_h and m.shape[2] == max_w:
                    norm_m.append(m)
                else:
                    norm_m.append(
                        F.interpolate(m.unsqueeze(1), size=(max_h, max_w), mode="bilinear", align_corners=False).squeeze(1)
                    )
            batched_crop_masks = torch.cat(norm_m, dim=0)

        return (
            combined_masks,
            batched_crop_masks,
            preview_frames.clamp(0.0, 1.0),
            refined_bboxes_out,
        )


# ---------------------------------------------------------------------------
# 9. Upgrade B Node 2: ZiggartColorAndFrequencyMatcher
# ---------------------------------------------------------------------------


def _rgb_to_ycbcr(rgb: torch.Tensor) -> torch.Tensor:
    """Converts [..., 3] RGB in [0, 1] to YCbCr perceptual luminance + chrominance."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 0.5 + (-0.168736 * r - 0.331264 * g + 0.5 * b)
    cr = 0.5 + (0.5 * r - 0.418688 * g - 0.081312 * b)
    return torch.stack([y, cb, cr], dim=-1)


def _ycbcr_to_rgb(ycbcr: torch.Tensor) -> torch.Tensor:
    """Converts [..., 3] YCbCr back to RGB in [0, 1]."""
    y = ycbcr[..., 0]
    cb = ycbcr[..., 1] - 0.5
    cr = ycbcr[..., 2] - 0.5
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.stack([r, g, b], dim=-1).clamp(0.0, 1.0)


def _gaussian_blur_nhwc(img_nhwc: torch.Tensor, radius: int) -> torch.Tensor:
    """Applies a separable smoothing filter on an [N, H, W, C] tensor."""
    if img_nhwc.shape[1] == 0 or img_nhwc.shape[2] == 0:
        return img_nhwc
    r = max(1, int(radius))
    k_size = r * 2 + 1
    sigma = max(0.8, r / 2.0)
    coords = torch.arange(k_size, dtype=img_nhwc.dtype, device=img_nhwc.device) - r
    kernel_1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()

    nchw = img_nhwc.permute(0, 3, 1, 2)
    _, c, h, w = nchw.shape
    kx = kernel_1d.view(1, 1, 1, k_size).expand(c, 1, 1, k_size)
    ky = kernel_1d.view(1, 1, k_size, 1).expand(c, 1, k_size, 1)

    pad_mode_x = "reflect" if r < w else "replicate"
    pad_mode_y = "reflect" if r < h else "replicate"
    padded_x = F.pad(nchw, (r, r, 0, 0), mode=pad_mode_x)
    blurred_x = F.conv2d(padded_x, kx, groups=c)
    padded_y = F.pad(blurred_x, (0, 0, r, r), mode=pad_mode_y)
    blurred_y = F.conv2d(padded_y, ky, groups=c)
    return blurred_y.permute(0, 2, 3, 1)


def _normalize_mask_4d(
    weight_mask: torch.Tensor,
    batch_size: int,
    height: int,
    width: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Normalize a 2D/3D/4D mask to [B, H, W, 1] aligned to target size/device/dtype."""
    if weight_mask is None or weight_mask.numel() == 0 or (weight_mask.ndim >= 1 and weight_mask.shape[0] == 0):
        return torch.zeros((batch_size, height, width, 1), dtype=dtype, device=device)
    wm = weight_mask.to(device=device, dtype=dtype)
    if wm.ndim == 2:
        wm = wm.unsqueeze(0)
    elif wm.ndim == 4:
        if wm.shape[-1] == 1:
            wm = wm.squeeze(-1)
        elif wm.shape[1] == 1:
            wm = wm.squeeze(1)
        else:
            wm = wm[..., 0]
    if wm.shape[0] == 1 and batch_size > 1:
        wm = wm.expand(batch_size, -1, -1)
    elif wm.shape[0] > batch_size:
        wm = wm[:batch_size]
    elif wm.shape[0] < batch_size:
        pad_count = batch_size - wm.shape[0]
        wm = torch.cat([wm, wm[-1:].expand(pad_count, -1, -1)], dim=0)
    if wm.shape[1] != height or wm.shape[2] != width:
        wm = F.interpolate(
            wm.unsqueeze(1), size=(height, width), mode="bilinear", align_corners=False
        ).squeeze(1)
    return wm.unsqueeze(-1).clamp(0.0, 1.0)


def _align_rgb_to_target(
    tensor: torch.Tensor,
    target_b: int,
    target_h: int,
    target_w: int,
    device: torch.device,
) -> torch.Tensor:
    """Convert to float32 RGB in [0, 1] and align batch, spatial size, and device to target."""
    if tensor is None or tensor.numel() == 0 or (tensor.ndim >= 1 and tensor.shape[0] == 0):
        return torch.zeros((target_b, target_h, target_w, 3), dtype=torch.float32, device=device)
    rgb = ensure_rgb_tensor(tensor).float().clamp(0.0, 1.0).to(device=device)
    if rgb.shape[0] == 1 and target_b > 1:
        rgb = rgb.expand(target_b, -1, -1, -1)
    elif rgb.shape[0] > target_b:
        rgb = rgb[:target_b]
    elif rgb.shape[0] < target_b:
        pad_count = target_b - rgb.shape[0]
        rgb = torch.cat([rgb, rgb[-1:].expand(pad_count, -1, -1, -1)], dim=0)
    if rgb.shape[1] != target_h or rgb.shape[2] != target_w:
        rgb = _safe_interpolate_nhwc(rgb, size=(target_h, target_w), mode="bicubic")
    return rgb


def match_color_and_frequency_tensor(
    original_rgb: torch.Tensor,
    refined_rgb: torch.Tensor,
    color_match_mode: str = "lab_reinhard_transfer",
    color_match_strength: float = 0.85,
    high_freq_detail_preserve: float = 1.0,
    low_freq_blur_radius: int = 9,
    weight_mask: torch.Tensor | None = None,
    unmasked_base_rgb: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Matches low-frequency color/lighting of `refined_rgb` to `original_rgb` while preserving
    crisp high-frequency details from `refined_rgb`. Supports optional `unmasked_base_rgb`
    for blending unmasked (`1 - wm_4d`) regions when `original_rgb` comes from a style ref.
    """
    ref = ensure_rgb_tensor(refined_rgb).float().clamp(0.0, 1.0)
    target_b, target_h, target_w, _ = ref.shape
    orig = _align_rgb_to_target(original_rgb, target_b, target_h, target_w, ref.device)

    if unmasked_base_rgb is None:
        unmasked_base = orig
    else:
        unmasked_base = _align_rgb_to_target(unmasked_base_rgb, target_b, target_h, target_w, ref.device)

    # Compute masked or full-frame statistics
    if isinstance(weight_mask, torch.Tensor):
        wm_4d = _normalize_mask_4d(weight_mask, target_b, target_h, target_w, ref.dtype, ref.device)
    else:
        wm_4d = torch.ones((target_b, target_h, target_w, 1), dtype=ref.dtype, device=ref.device)

    denom = wm_4d.sum(dim=(1, 2), keepdim=True).clamp(min=1e-6)

    if color_match_mode == "rgb_mean_std":
        orig_mean = (orig * wm_4d).sum(dim=(1, 2), keepdim=True) / denom
        ref_mean = (ref * wm_4d).sum(dim=(1, 2), keepdim=True) / denom
        orig_std = torch.sqrt(((orig - orig_mean).pow(2) * wm_4d).sum(dim=(1, 2), keepdim=True) / denom + 1e-6)
        ref_std = torch.sqrt(((ref - ref_mean).pow(2) * wm_4d).sum(dim=(1, 2), keepdim=True) / denom + 1e-6)
        color_matched = ((ref - ref_mean) * (orig_std / ref_std.clamp(min=1e-4)) + orig_mean).clamp(0.0, 1.0)
    else:
        orig_ycc = _rgb_to_ycbcr(orig)
        ref_ycc = _rgb_to_ycbcr(ref)
        o_mean = (orig_ycc * wm_4d).sum(dim=(1, 2), keepdim=True) / denom
        r_mean = (ref_ycc * wm_4d).sum(dim=(1, 2), keepdim=True) / denom
        o_std = torch.sqrt(((orig_ycc - o_mean).pow(2) * wm_4d).sum(dim=(1, 2), keepdim=True) / denom + 1e-6)
        r_std = torch.sqrt(((ref_ycc - r_mean).pow(2) * wm_4d).sum(dim=(1, 2), keepdim=True) / denom + 1e-6)
        transferred_ycc = (ref_ycc - r_mean) * (o_std / r_std.clamp(min=1e-4)) + o_mean

        if color_match_mode == "luminance_only_lock":
            out_ycc = torch.cat([transferred_ycc[..., :1], ref_ycc[..., 1:]], dim=-1)
        elif color_match_mode == "chroma_only_lock":
            out_ycc = torch.cat([ref_ycc[..., :1], transferred_ycc[..., 1:]], dim=-1)
        else:  # lab_reinhard_transfer
            out_ycc = transferred_ycc
        color_matched = _ycbcr_to_rgb(out_ycc)

    strength = float(max(0.0, min(1.0, color_match_strength)))
    base_toned = ref * (1.0 - strength) + color_matched * strength

    # Frequency separation: combine low-frequency tone from `base_toned` with high-frequency crisp detail from `ref`
    low_toned = _gaussian_blur_nhwc(base_toned, radius=low_freq_blur_radius)
    low_ref = _gaussian_blur_nhwc(ref, radius=low_freq_blur_radius)
    high_ref = ref - low_ref
    reconstructed = (low_toned + high_ref * float(high_freq_detail_preserve)).clamp(0.0, 1.0)

    return (reconstructed * wm_4d + unmasked_base * (1.0 - wm_4d)).clamp(0.0, 1.0)


class ZiggartColorAndFrequencyMatcher:
    """
    Eliminates skin-tone shifts and local lighting seams after high-denoise detailer passes
    using Reinhard perceptual color transfer and frequency-separated detail reconstruction.
    """

    DESCRIPTION = (
        "Locks skin tone and local lighting between an original image and a refined image "
        "using perceptual Reinhard color transfer and frequency-separated high-detail blending."
    )
    CATEGORY = "Ziggart/Detailer"
    FUNCTION = "match_color"
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("matched_image", "difference_heatmap")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original_image": ("IMAGE",),
                "refined_image": ("IMAGE",),
                "color_match_mode": (
                    [
                        "lab_reinhard_transfer",
                        "rgb_mean_std",
                        "luminance_only_lock",
                        "chroma_only_lock",
                    ],
                    {"default": "lab_reinhard_transfer"},
                ),
                "color_match_strength": (
                    "FLOAT",
                    {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
                "high_freq_detail_preserve": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05},
                ),
                "low_freq_blur_radius": (
                    "INT",
                    {"default": 9, "min": 1, "max": 64, "step": 1},
                ),
            },
            "optional": {
                "mask": ("MASK",),
                "style_ref": ("ZIGGART_STYLE_REF",),
            },
        }

    def match_color(
        self,
        original_image: torch.Tensor,
        refined_image: torch.Tensor,
        color_match_mode: str = "lab_reinhard_transfer",
        color_match_strength: float = 0.85,
        high_freq_detail_preserve: float = 1.0,
        low_freq_blur_radius: int = 9,
        mask: torch.Tensor | None = None,
        style_ref: dict[str, Any] | None = None,
    ):
        ref_source = original_image
        eff_strength = color_match_strength
        has_style_ref = isinstance(style_ref, dict) and isinstance(style_ref.get("reference_image"), torch.Tensor)
        if has_style_ref:
            ref_source = style_ref["reference_image"]
            if "color_lock_strength" in style_ref:
                eff_strength = float(style_ref["color_lock_strength"])
        matched = match_color_and_frequency_tensor(
            original_rgb=ref_source,
            refined_rgb=refined_image,
            color_match_mode=color_match_mode,
            color_match_strength=eff_strength,
            high_freq_detail_preserve=high_freq_detail_preserve,
            low_freq_blur_radius=low_freq_blur_radius,
            weight_mask=mask,
            unmasked_base_rgb=original_image if has_style_ref else None,
        )
        ref_rgb = ensure_rgb_tensor(refined_image).float().to(device=matched.device, dtype=matched.dtype)
        diff = (matched - ref_rgb).abs() * 4.0
        heatmap = diff.clamp(0.0, 1.0)
        if refined_image.shape[-1] == 4:
            matched = torch.cat([matched, refined_image[:, :, :, 3:4].to(matched.device, dtype=matched.dtype)], dim=-1)
        return (matched, heatmap)


# ---------------------------------------------------------------------------
# 10. Upgrade B Node 3: ZiggartClosedLoopSelfHealingDetailer
# ---------------------------------------------------------------------------


def _score_crop_signal_quality(crop_rgb: torch.Tensor) -> float:
    """
    Computes an intrinsic [1.0, 10.0] visual quality score based on Laplacian sharpness,
    micro-contrast, dynamic range, and absence of clipping/flat-burn artifacts.
    """
    rgb = ensure_rgb_tensor(crop_rgb)[0].float().clamp(0.0, 1.0)
    luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).unsqueeze(0).unsqueeze(0)
    lap_k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=rgb.device).view(1, 1, 3, 3)
    lap = F.conv2d(F.pad(luma, (1, 1, 1, 1), mode="replicate"), lap_k)
    sharpness = float(lap.std().item())
    contrast = float(luma.std().item())
    clipped_frac = float(((rgb <= 0.01) | (rgb >= 0.99)).float().mean().item())

    sharp_score = min(5.0, sharpness * 42.0)
    contrast_score = min(3.5, contrast * 14.0)
    penalty = clipped_frac * 3.0
    total = 2.5 + sharp_score + contrast_score - penalty
    return round(float(max(1.0, min(10.0, total))), 2)


def _has_configured_vlm(vlm_config: ModelConfig | None) -> bool:
    if vlm_config is None:
        return False
    is_cfg = getattr(vlm_config, "is_configured", None)
    if isinstance(is_cfg, bool):
        return is_cfg
    return (
        bool(getattr(vlm_config, "model_path", ""))
        or (
            str(getattr(vlm_config, "backend", "") or "").strip().lower() == "magnitude"
            and bool(getattr(vlm_config, "api_model", ""))
        )
        or not bool(getattr(vlm_config, "uses_local_vram", True))
    )


def _build_crop_score_messages_and_schema(
    crop_rgb: torch.Tensor,
    detail_prompt: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data_uri = image_to_data_uri(crop_rgb[0], max_dimension=768)
    sys_prompt = (
        "You are a strict image quality critic. Rate the anatomical and rendering quality "
        'of this image crop from 1.0 to 10.0. Reply ONLY with JSON: {"score": 8.0, "fix_hint": "..."}'
    )
    user_msg = f"Target subject: {detail_prompt or 'high detail subject'}. Rate quality 1-10."
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "text", "text": user_msg},
            ],
        },
    ]
    score_schema = build_json_schema_response_format(
        "crop_quality_score",
        {
            "type": "object",
            "properties": {
                "score": {"type": "number"},
                "fix_hint": {"type": "string"},
            },
            "required": ["score", "fix_hint"],
        },
    )
    return messages, score_schema


def _parse_vlm_score_response(raw: str, sig_score: float) -> tuple[float, str]:
    cleaned = strip_thinking_tags(raw)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and "score" in parsed:
            vlm_s = float(max(1.0, min(10.0, float(parsed["score"]))))
            hint = str(parsed.get("fix_hint", "")).strip()
            blended = round(0.70 * vlm_s + 0.30 * sig_score, 2)
            return blended, hint
    except Exception:
        pass
    m = re.search(r'"score"\s*:\s*([0-9]+(?:\.[0-9]+)?)', cleaned)
    if m:
        vlm_s = float(max(1.0, min(10.0, float(m.group(1)))))
        hint_m = re.search(r'"fix_hint"\s*:\s*"([^"]*)"', cleaned)
        hint = hint_m.group(1).strip() if hint_m else ""
        blended = round(0.70 * vlm_s + 0.30 * sig_score, 2)
        return blended, hint
    return sig_score, "signal_fallback"


def _score_crop_with_vlm_or_signal(
    crop_rgb: torch.Tensor,
    vlm_config: ModelConfig | None,
    detail_prompt: str,
) -> tuple[float, str]:
    """
    Scores a crop from 1.0 to 10.0. If a valid `vlm_config` is provided, queries the VLM
    with structured JSON output + blends with signal sharpness; otherwise uses `_score_crop_signal_quality`.
    """
    sig_score = _score_crop_signal_quality(crop_rgb)
    if not _has_configured_vlm(vlm_config):
        return sig_score, "signal_sharpness_and_contrast"

    try:
        messages, score_schema = _build_crop_score_messages_and_schema(crop_rgb, detail_prompt)
        unload_comfy = bool(getattr(vlm_config, "uses_local_vram", True))
        MODEL_MANAGER.load(vlm_config, unload_comfy_models=unload_comfy)
        raw = MODEL_MANAGER.chat(
            messages=messages,
            max_tokens=128,
            temperature=0.1,
            top_p=0.9,
            top_k=20,
            seed=42,
            enable_thinking=False,
            response_format=score_schema,
        )
        return _parse_vlm_score_response(raw, sig_score)
    except Exception:
        pass
    return sig_score, "signal_fallback"


def _score_crops_batch_with_vlm_or_signal(
    crops_rgb: list[torch.Tensor],
    vlm_config: ModelConfig | None,
    detail_prompt: str,
) -> list[tuple[float, str]]:
    """
    Batch-scores multiple crops in a single loaded VLM session using `MODEL_MANAGER.chat_batch`
    when a VLM is configured, avoiding repeated VLM/Diffusion VRAM ping-pong across regions.
    """
    if not crops_rgb:
        return []
    sig_scores = [_score_crop_signal_quality(crop) for crop in crops_rgb]
    if not _has_configured_vlm(vlm_config):
        return [(s, "signal_sharpness_and_contrast") for s in sig_scores]

    try:
        messages_batch: list[list[dict[str, Any]]] = []
        score_schema: dict[str, Any] | None = None
        for crop in crops_rgb:
            msgs, schema = _build_crop_score_messages_and_schema(crop, detail_prompt)
            messages_batch.append(msgs)
            score_schema = schema

        unload_comfy = bool(getattr(vlm_config, "uses_local_vram", True))
        MODEL_MANAGER.load(vlm_config, unload_comfy_models=unload_comfy)
        if hasattr(MODEL_MANAGER, "chat_batch"):
            raw_responses = MODEL_MANAGER.chat_batch(
                messages_batch,
                max_tokens=128,
                temperature=0.1,
                top_p=0.9,
                top_k=20,
                seeds=42,
                enable_thinking=False,
                response_format=score_schema,
            )
        else:
            raw_responses = [
                MODEL_MANAGER.chat(
                    messages=msgs,
                    max_tokens=128,
                    temperature=0.1,
                    top_p=0.9,
                    top_k=20,
                    seed=42,
                    enable_thinking=False,
                    response_format=score_schema,
                )
                for msgs in messages_batch
            ]
        return [
            _parse_vlm_score_response(raw, sig_s)
            for raw, sig_s in zip(raw_responses, sig_scores)
        ]
    except Exception:
        pass
    return [(s, "signal_fallback") for s in sig_scores]


class ZiggartClosedLoopSelfHealingDetailer(ZiggartDetailerKrea2):
    """
    Autonomous closed-loop self-healing detailer:
    1. Evaluates each detected region's quality score (1..10).
    2. Skips regions already >= target_score.
    3. Iteratively resamples failing regions up to `max_iterations` with adaptive denoise stepping,
       optional contour matting (ZiggartContourMaskRefiner), and color/frequency lock
       (ZiggartColorAndFrequencyMatcher).
    4. Always keeps the highest-scoring pass so a detailer pass can never degrade an image.
    """

    DESCRIPTION = (
        "Closed-loop self-healing Krea2 Detailer. Scores each region (1-10), skips regions already "
        "above target_score, iteratively repairs failing crops up to max_iterations with contour "
        "matting and color lock, and retains the highest-scoring pass."
    )
    CATEGORY = "Ziggart/Detailer"
    FUNCTION = "self_heal"
    RETURN_TYPES = ("IMAGE", "FLOAT", "INT", "MASK", "STRING")
    RETURN_NAMES = (
        "healed_image",
        "final_best_score",
        "iterations_run",
        "healed_mask",
        "healing_audit_json",
    )
    OUTPUT_TOOLTIPS = (
        "Final composited image retaining the highest-scoring refinement pass per region.",
        "Average quality score (1.0-10.0) across all evaluated regions after self-healing.",
        "Total number of iterative Krea2 resampling passes executed across all regions.",
        "Full-size composite mask of all regions modified during self-healing.",
        "Structured JSON audit report detailing initial score, per-iteration scores, and final status.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "detail_positive_prompt": (
                    "STRING",
                    {
                        "default": "masterpiece, ultra-detailed, anatomically perfect, sharp focus",
                        "multiline": True,
                        "dynamicPrompts": False,
                    },
                ),
                "detail_negative_prompt": (
                    "STRING",
                    {
                        "default": "blurry, deformed, malformed hands, extra fingers, bad anatomy, artifacts",
                        "multiline": True,
                        "dynamicPrompts": False,
                    },
                ),
                "target_score": ("FLOAT", {"default": 7.8, "min": 1.0, "max": 10.0, "step": 0.1}),
                "max_iterations": ("INT", {"default": 2, "min": 1, "max": 6, "step": 1}),
                "crop_factor": ("FLOAT", {"default": 1.4, "min": 1.0, "max": 3.0, "step": 0.1}),
                "target_detail_resolution": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 20.0, "step": 0.1}),
                "base_denoise": ("FLOAT", {"default": 0.42, "min": 0.05, "max": 0.95, "step": 0.01}),
                "step_denoise_boost": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.30, "step": 0.01}),
                "sampler_name": (SAMPLER_NAMES, {"default": "euler"}),
                "scheduler": (SCHEDULER_NAMES, {"default": "simple"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "feather_mask": ("INT", {"default": 16, "min": 0, "max": 128}),
                "use_contour_mask": ("BOOLEAN", {"default": True}),
                "lock_color_and_lighting": ("BOOLEAN", {"default": True}),
                "never_degrade": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "bboxes_json": ("STRING", {"default": "[]", "multiline": True}),
                "bboxes": ("ZIGGART_BBOX",),
                "vlm_config": ("GGUF_VL_MODEL",),
                "batch_skip_passing": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Skip Krea2 refinement on frames marked as passing by critic_report_json or bboxes_json.",
                    },
                ),
                "critic_report_json": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Optional critique_report JSON from ZiggartVLMImageCritic to skip passing frames cleanly.",
                    },
                ),
            },
        }

    @staticmethod
    def _parse_critic_pass_fail(
        critic_report_json: str,
        bboxes_json: str,
        batch_size: int,
        default_score: float,
    ) -> tuple[set[int], set[int], dict[int, float], bool]:
        """Extracts passing/failing frame indices and per-frame scores from critic JSON or bboxes JSON."""
        passing: set[int] = set()
        failing: set[int] = set()
        frame_scores: dict[int, float] = {}
        has_info = False

        raw_report = (critic_report_json or "").strip()
        if raw_report:
            try:
                data = json.loads(raw_report)
                if isinstance(data, dict):
                    if isinstance(data.get("per_frame_scores"), list):
                        for i, s in enumerate(data["per_frame_scores"]):
                            if 0 <= i < batch_size:
                                try:
                                    frame_scores[i] = float(s)
                                except (TypeError, ValueError):
                                    pass
                    if isinstance(data.get("frames"), list):
                        for f in data["frames"]:
                            if not isinstance(f, dict) or "frame_index" not in f:
                                continue
                            try:
                                idx = int(f["frame_index"])
                            except (TypeError, ValueError):
                                continue
                            if not (0 <= idx < batch_size):
                                continue
                            if "score" in f:
                                try:
                                    frame_scores[idx] = float(f["score"])
                                except (TypeError, ValueError):
                                    pass
                            if "passed" in f:
                                has_info = True
                                if bool(f["passed"]):
                                    passing.add(idx)
                                else:
                                    failing.add(idx)
                    if "passing_frame_indices" in data or "failing_frame_indices" in data:
                        has_info = True
                        if isinstance(data.get("passing_frame_indices"), list):
                            for i in data["passing_frame_indices"]:
                                if isinstance(i, (int, float)) and 0 <= int(i) < batch_size:
                                    passing.add(int(i))
                        if isinstance(data.get("failing_frame_indices"), list):
                            failing = {
                                int(i)
                                for i in data["failing_frame_indices"]
                                if isinstance(i, (int, float)) and 0 <= int(i) < batch_size
                            }
                elif isinstance(data, list):
                    for f in data:
                        if isinstance(f, dict) and "frame_index" in f and "passed" in f:
                            try:
                                idx = int(f["frame_index"])
                            except (TypeError, ValueError):
                                continue
                            if 0 <= idx < batch_size:
                                has_info = True
                                if "score" in f:
                                    try:
                                        frame_scores[idx] = float(f["score"])
                                    except (TypeError, ValueError):
                                        pass
                                if bool(f["passed"]):
                                    passing.add(idx)
                                else:
                                    failing.add(idx)
            except (json.JSONDecodeError, TypeError, ValueError):
                pass

        if not has_info and (bboxes_json or "").strip():
            try:
                bdata = json.loads(bboxes_json)
                if isinstance(bdata, list):
                    passed_entries = [
                        e for e in bdata if isinstance(e, dict) and isinstance(e.get("passed"), bool)
                    ]
                    if len(passed_entries) > 1 or (batch_size > 1 and len(passed_entries) >= 1):
                        has_info = True
                        for e in passed_entries:
                            try:
                                idx = int(e.get("frame_index", 0))
                            except (TypeError, ValueError):
                                idx = 0
                            if 0 <= idx < batch_size:
                                if "score" in e:
                                    try:
                                        frame_scores[idx] = float(e["score"])
                                    except (TypeError, ValueError):
                                        pass
                                if e["passed"]:
                                    passing.add(idx)
                                else:
                                    failing.add(idx)
            except (json.JSONDecodeError, TypeError, ValueError):
                pass

        passing -= failing
        for idx in range(batch_size):
            if idx not in frame_scores:
                frame_scores[idx] = float(default_score)
        return passing, failing, frame_scores, has_info

    def self_heal(
        self,
        image: torch.Tensor,
        model: Any,
        clip: Any,
        vae: Any,
        detail_positive_prompt: str,
        detail_negative_prompt: str,
        target_score: float = 7.8,
        max_iterations: int = 2,
        crop_factor: float = 1.4,
        target_detail_resolution: int = 1024,
        steps: int = 8,
        cfg: float = 1.5,
        base_denoise: float = 0.42,
        step_denoise_boost: float = 0.08,
        sampler_name: str = "euler",
        scheduler: str = "simple",
        seed: int = 42,
        feather_mask: int = 16,
        use_contour_mask: bool = True,
        lock_color_and_lighting: bool = True,
        never_degrade: bool = True,
        bboxes_json: str = "[]",
        bboxes: Any = None,
        vlm_config: ModelConfig | None = None,
        batch_skip_passing: bool = True,
        critic_report_json: str = "",
    ):
        batch_size, img_h, img_w, _ = image.shape
        if batch_size == 0:
            empty_img = torch.zeros((0, img_h, img_w, 3), dtype=torch.float32)
            empty_mask = torch.zeros((0, img_h, img_w), dtype=torch.float32)
            empty_audit = {
                "target_score": target_score,
                "max_iterations": max_iterations,
                "total_iterations_run": 0,
                "final_best_score": 0.0,
                "use_contour_mask": use_contour_mask,
                "lock_color_and_lighting": lock_color_and_lighting,
                "regions": [],
            }
            return (empty_img, 0.0, 0, empty_mask, json.dumps(empty_audit, indent=2))

        out_image = image.clone() if image.shape[-1] >= 3 else ensure_rgb_tensor(image).clone()
        healed_masks = torch.zeros((batch_size, img_h, img_w), dtype=torch.float32)

        passing_frames, failing_frames, critic_scores, has_critic_info = (
            self._parse_critic_pass_fail(
                critic_report_json=critic_report_json,
                bboxes_json=bboxes_json,
                batch_size=batch_size,
                default_score=float(target_score),
            )
            if batch_skip_passing
            else (set(), set(), {}, False)
        )

        records: list[dict[str, Any]] = []
        if bboxes is not None and isinstance(bboxes, list):
            for item in bboxes:
                rec = _sanitize_bbox_item(item, img_w, img_h, batch_size, crop_factor=crop_factor)
                if rec is not None:
                    records.append(rec)
        if not records and bboxes_json and bboxes_json.strip():
            records = _parse_bboxes_json_payload(bboxes_json, batch_size, img_w, img_h, crop_factor)

        if batch_skip_passing and has_critic_info and not failing_frames:
            skipped_indices = sorted(passing_frames) if passing_frames else list(range(batch_size))
            skipped_scores = [critic_scores.get(idx, float(target_score)) for idx in skipped_indices]
            skipped_regions = [
                {
                    "region_index": i,
                    "frame_index": idx,
                    "padded_crop": [0, 0, img_w, img_h],
                    "initial_score": critic_scores.get(idx, float(target_score)),
                    "final_score": critic_scores.get(idx, float(target_score)),
                    "iterations_executed": 0,
                    "status": "skipped_passed_critic",
                }
                for i, idx in enumerate(skipped_indices)
            ]
            avg_skipped = round(sum(skipped_scores) / max(1, len(skipped_scores)), 2) if skipped_scores else float(target_score)
            audit_payload = {
                "target_score": target_score,
                "max_iterations": max_iterations,
                "total_iterations_run": 0,
                "final_best_score": avg_skipped,
                "use_contour_mask": use_contour_mask,
                "lock_color_and_lighting": lock_color_and_lighting,
                "regions": skipped_regions,
            }
            audit_json = json.dumps(audit_payload, indent=2)
            record_manifest(
                "ZiggartClosedLoopSelfHealingDetailer",
                texts=[audit_json],
                metrics={
                    "final_best_score": float(avg_skipped),
                    "iterations_run": 0,
                    "regions_count": len(skipped_regions),
                },
            )
            return (out_image, float(avg_skipped), 0, healed_masks, audit_json)

        if batch_skip_passing and has_critic_info and failing_frames:
            frames_with_records = {
                min(max(0, int(rec["frame_index"])), batch_size - 1) for rec in records
            }
            for f_idx in sorted(failing_frames):
                if f_idx not in frames_with_records:
                    records.append(
                        {"frame_index": f_idx, "box": (0, 0, img_w, img_h), "padded_crop": (0, 0, img_w, img_h)}
                    )
        elif not records:
            records = [
                {"frame_index": i, "box": (0, 0, img_w, img_h), "padded_crop": (0, 0, img_w, img_h)}
                for i in range(batch_size)
            ]

        pos_cond, neg_cond = self._encode_prompts(
            clip=clip,
            positive_prompt=detail_positive_prompt,
            negative_prompt=detail_negative_prompt,
        )

        total_iterations_run = 0
        region_scores: list[float] = []
        audit_regions: list[dict[str, Any]] = []
        has_vlm = _has_configured_vlm(vlm_config)
        uses_local_vram = bool(getattr(vlm_config, "uses_local_vram", True))

        def _unload_local_vlm_once() -> None:
            if has_vlm and uses_local_vram and MODEL_MANAGER.is_loaded():
                MODEL_MANAGER.unload()

        # Pre-score failing regions in one VLM batch before unloading VLM for diffusion sampling
        pending_regions: list[tuple[int, int, int, int, int, int, torch.Tensor]] = []
        skipped_passing_recorded: set[int] = set()
        for r_idx, rec in enumerate(records):
            f_idx = min(max(0, int(rec["frame_index"])), batch_size - 1)
            cx0, cy0, cx1, cy1 = rec["padded_crop"]
            ch, cw = cy1 - cy0, cx1 - cx0
            if ch <= 0 or cw <= 0:
                continue
            if batch_skip_passing and has_critic_info and (
                f_idx in passing_frames or (failing_frames and f_idx not in failing_frames)
            ):
                skipped_passing_recorded.add(f_idx)
                sc = critic_scores.get(f_idx, float(target_score))
                region_scores.append(sc)
                audit_regions.append(
                    {
                        "region_index": r_idx,
                        "frame_index": f_idx,
                        "padded_crop": [cx0, cy0, cx1, cy1],
                        "initial_score": sc,
                        "final_score": sc,
                        "iterations_executed": 0,
                        "status": "skipped_passed_critic",
                    }
                )
                continue
            crop_orig = ensure_rgb_tensor(out_image[f_idx : f_idx + 1, cy0:cy1, cx0:cx1, :]).clone()
            pending_regions.append((r_idx, f_idx, cx0, cy0, cx1, cy1, crop_orig))

        if batch_skip_passing and has_critic_info:
            next_r_idx = len(records)
            for f_idx in sorted(passing_frames):
                if f_idx not in skipped_passing_recorded:
                    sc = critic_scores.get(f_idx, float(target_score))
                    region_scores.append(sc)
                    audit_regions.append(
                        {
                            "region_index": next_r_idx,
                            "frame_index": f_idx,
                            "padded_crop": [0, 0, img_w, img_h],
                            "initial_score": sc,
                            "final_score": sc,
                            "iterations_executed": 0,
                            "status": "skipped_passed_critic",
                        }
                    )
                    next_r_idx += 1

        initial_evals: list[tuple[int, int, int, int, int, torch.Tensor, float, str]] = []
        try:
            init_scores = _score_crops_batch_with_vlm_or_signal(
                [item[6] for item in pending_regions],
                vlm_config,
                detail_positive_prompt,
            )
            for (r_idx, f_idx, cx0, cy0, cx1, cy1, crop_orig), (initial_score, init_note) in zip(
                pending_regions, init_scores
            ):
                initial_evals.append((r_idx, f_idx, cx0, cy0, cx1, cy1, crop_orig, initial_score, init_note))
        finally:
            _unload_local_vlm_once()

        region_states: list[dict[str, Any]] = []
        for r_idx, f_idx, cx0, cy0, cx1, cy1, crop_orig, initial_score, init_note in initial_evals:
            ch, cw = cy1 - cy0, cx1 - cx0
            rec = records[r_idx]
            if initial_score >= float(target_score):
                region_scores.append(initial_score)
                audit_regions.append(
                    {
                        "region_index": r_idx,
                        "frame_index": f_idx,
                        "padded_crop": [cx0, cy0, cx1, cy1],
                        "initial_score": initial_score,
                        "final_score": initial_score,
                        "iterations_executed": 0,
                        "status": "skipped_already_above_target",
                    }
                )
                continue

            max_side = max(ch, cw)
            scale = float(target_detail_resolution) / float(max(1, max_side))
            target_w = max(64, int(round(cw * scale / 8.0)) * 8)
            target_h = max(64, int(round(ch * scale / 8.0)) * 8)

            if target_h == ch and target_w == cw:
                crop_high = crop_orig.clone()
            else:
                crop_high = _safe_interpolate_nhwc(crop_orig, size=(target_h, target_w), mode="bicubic")

            scaled_feather = compute_scaled_feather(feather_mask, cw, ch, target_w, target_h)
            latent_noise_mask = (
                create_feathered_mask(target_w, target_h, feather_radius=scaled_feather).unsqueeze(0)
                if feather_mask > 0
                else None
            )
            active_hint = (
                init_note
                if init_note and init_note not in ("signal_sharpness_and_contrast", "signal_fallback")
                else ""
            )
            region_states.append(
                {
                    "r_idx": r_idx,
                    "f_idx": f_idx,
                    "cx0": cx0,
                    "cy0": cy0,
                    "cx1": cx1,
                    "cy1": cy1,
                    "ch": ch,
                    "cw": cw,
                    "rec": rec,
                    "crop_orig": crop_orig,
                    "crop_high": crop_high,
                    "latent_noise_mask": latent_noise_mask,
                    "initial_score": initial_score,
                    "best_crop_orig": crop_orig.clone(),
                    "best_score": initial_score if never_degrade else -1.0,
                    "best_iter": 0,
                    "iter_history": [],
                    "active_hint": active_hint,
                    "converged": False,
                }
            )

        try:
            # Outer iteration loop across all active regions eliminates 2*R*K VRAM ping-pong
            for it in range(1, max(1, int(max_iterations)) + 1):
                active_states = [st for st in region_states if not st["converged"]]
                if not active_states:
                    break

                # Phase A (Diffusion Batch): unload local VLM once, then sample all active regions
                _unload_local_vlm_once()
                candidates: list[tuple[dict[str, Any], torch.Tensor, float, int]] = []
                for st in active_states:
                    total_iterations_run += 1
                    cur_denoise = float(max(0.05, min(0.92, base_denoise + (it - 1) * step_denoise_boost)))
                    cur_seed = (int(seed) + st["r_idx"] * 313 + it * 101) & 0xFFFFFFFFFFFFFFFF

                    active_hint = st["active_hint"]
                    iter_prompt = (
                        f"{detail_positive_prompt}, {active_hint}"
                        if active_hint
                        else detail_positive_prompt
                    )
                    iter_pos_cond = (
                        self._encode_single_prompt(clip, iter_prompt)
                        if active_hint
                        else pos_cond
                    )

                    cand_high = self._execute_sampling(
                        model=model,
                        clip=clip,
                        vae=vae,
                        crop_tensor=st["crop_high"],
                        positive_prompt=iter_prompt,
                        negative_prompt=detail_negative_prompt,
                        steps=steps,
                        cfg=cfg,
                        sampler_name=sampler_name,
                        scheduler=scheduler,
                        denoise=cur_denoise,
                        seed=cur_seed,
                        pos_cond=iter_pos_cond,
                        neg_cond=neg_cond,
                        noise_mask=st["latent_noise_mask"],
                    )

                    ch, cw = st["ch"], st["cw"]
                    cand_rgb_high = ensure_rgb_tensor(cand_high)
                    if cand_rgb_high.shape[1] == ch and cand_rgb_high.shape[2] == cw:
                        cand_orig = cand_rgb_high.clamp(0.0, 1.0)
                    else:
                        cand_orig = _safe_interpolate_nhwc(
                            cand_rgb_high, size=(ch, cw), mode="bicubic"
                        )

                    crop_orig = st["crop_orig"]
                    cand_orig = cand_orig.to(device=crop_orig.device, dtype=crop_orig.dtype)
                    if lock_color_and_lighting:
                        cand_orig = match_color_and_frequency_tensor(
                            original_rgb=crop_orig,
                            refined_rgb=cand_orig,
                            color_match_mode="lab_reinhard_transfer",
                            color_match_strength=0.80,
                            high_freq_detail_preserve=1.0,
                            low_freq_blur_radius=7,
                        )
                    candidates.append((st, cand_orig, cur_denoise, cur_seed))

                # Phase B (VLM Scoring Batch): score all candidate crops together, then unload local VLM once
                try:
                    batch_scores = _score_crops_batch_with_vlm_or_signal(
                        [item[1] for item in candidates],
                        vlm_config,
                        detail_positive_prompt,
                    )
                finally:
                    _unload_local_vlm_once()

                for (st, cand_orig, cur_denoise, cur_seed), (cand_score, cand_note) in zip(candidates, batch_scores):
                    if cand_note and cand_note not in ("signal_sharpness_and_contrast", "signal_fallback"):
                        st["active_hint"] = cand_note
                    st["iter_history"].append(
                        {
                            "iteration": it,
                            "denoise": round(cur_denoise, 3),
                            "seed": cur_seed,
                            "score": cand_score,
                            "note": cand_note,
                        }
                    )
                    if cand_score >= st["best_score"]:
                        st["best_score"] = cand_score
                        st["best_crop_orig"] = cand_orig.clone()
                        st["best_iter"] = it
                    if cand_score >= float(target_score):
                        st["converged"] = True

            # Blend final best crops back into out_image using contour or feathered mask
            for st in region_states:
                r_idx = st["r_idx"]
                f_idx = st["f_idx"]
                cx0, cy0, cx1, cy1 = st["cx0"], st["cy0"], st["cx1"], st["cy1"]
                ch, cw = st["ch"], st["cw"]
                rec = st["rec"]
                crop_orig = st["crop_orig"]
                best_score = st["best_score"]
                best_crop_orig = st["best_crop_orig"]

                if isinstance(rec.get("contour_mask"), torch.Tensor):
                    cm_ten = rec["contour_mask"]
                    if cm_ten.ndim == 4:
                        cm_ten = cm_ten[0, :, :, 0] if cm_ten.shape[-1] in (1, 3, 4) else cm_ten[0, 0]
                    elif cm_ten.ndim == 3:
                        cm_ten = (
                            cm_ten[:, :, 0]
                            if cm_ten.shape[-1] in (1, 3, 4) and cm_ten.shape[0] != 1
                            else cm_ten[0]
                        )
                    elif cm_ten.ndim == 1:
                        cm_ten = cm_ten.unsqueeze(0)
                    elif cm_ten.ndim == 0:
                        cm_ten = cm_ten.view(1, 1)
                    if cm_ten.shape[0] != ch or cm_ten.shape[1] != cw:
                        cm_ten = F.interpolate(
                            cm_ten.unsqueeze(0).unsqueeze(0).float(),
                            size=(ch, cw),
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(0).squeeze(0)
                    blend_m = cm_ten.clamp(0.0, 1.0).to(device=out_image.device, dtype=out_image.dtype)
                elif use_contour_mask:
                    blend_m = _extract_subject_contour_mask(
                        crop_orig,
                        mode="edge_and_chroma_guided",
                        expand_px=6,
                        feather_px=max(4, int(feather_mask)),
                    ).to(device=out_image.device, dtype=out_image.dtype)
                else:
                    blend_m = create_feathered_mask(cw, ch, feather_radius=feather_mask).to(
                        device=out_image.device, dtype=out_image.dtype
                    )

                blend_4d = blend_m.unsqueeze(0).unsqueeze(-1)
                current_rgb = out_image[f_idx : f_idx + 1, cy0:cy1, cx0:cx1, :3]
                out_image[f_idx : f_idx + 1, cy0:cy1, cx0:cx1, :3] = (
                    best_crop_orig * blend_4d + current_rgb * (1.0 - blend_4d)
                )
                healed_masks[f_idx, cy0:cy1, cx0:cx1] = torch.maximum(
                    healed_masks[f_idx, cy0:cy1, cx0:cx1], blend_m.detach().cpu().float()
                )
                region_scores.append(best_score)
                audit_regions.append(
                    {
                        "region_index": r_idx,
                        "frame_index": f_idx,
                        "padded_crop": [cx0, cy0, cx1, cy1],
                        "initial_score": st["initial_score"],
                        "final_score": best_score,
                        "best_iteration": st["best_iter"],
                        "iterations_executed": len(st["iter_history"]),
                        "history": st["iter_history"],
                        "status": "healed_to_target" if best_score >= float(target_score) else "best_effort_retained",
                    }
                )
        finally:
            _unload_local_vlm_once()

        audit_regions.sort(key=lambda item: int(item.get("region_index", 0)))
        final_avg_score = round(sum(region_scores) / max(1, len(region_scores)), 2) if region_scores else 0.0
        audit_payload = {
            "target_score": target_score,
            "max_iterations": max_iterations,
            "total_iterations_run": total_iterations_run,
            "final_best_score": final_avg_score,
            "use_contour_mask": use_contour_mask,
            "lock_color_and_lighting": lock_color_and_lighting,
            "regions": audit_regions,
        }
        audit_json = json.dumps(audit_payload, indent=2)
        record_manifest(
            "ZiggartClosedLoopSelfHealingDetailer",
            texts=[audit_json],
            metrics={
                "final_best_score": float(final_avg_score),
                "iterations_run": int(total_iterations_run),
                "regions_count": len(audit_regions),
            },
        )
        return (
            out_image,
            float(final_avg_score),
            int(total_iterations_run),
            healed_masks,
            audit_json,
        )


NODE_CLASS_MAPPINGS = {
    "ZiggartAutoPromptDetailer": ZiggartAutoPromptDetailer,
    "ZiggartVLMImageCritic": ZiggartVLMImageCritic,
    "ZiggartCropByBBox": ZiggartCropByBBox,
    "ZiggartStitchByBBox": ZiggartStitchByBBox,
    "ZiggartVLMInpaintPrompter": ZiggartVLMInpaintPrompter,
    "ZiggartSmartTileUpscaler": ZiggartSmartTileUpscaler,
    "ZiggartMultiSubjectDetailer": ZiggartMultiSubjectDetailer,
    "ZiggartContourMaskRefiner": ZiggartContourMaskRefiner,
    "ZiggartColorAndFrequencyMatcher": ZiggartColorAndFrequencyMatcher,
    "ZiggartClosedLoopSelfHealingDetailer": ZiggartClosedLoopSelfHealingDetailer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZiggartAutoPromptDetailer": "Detailers Krea2 (VLM Auto-Prompt)",
    "ZiggartVLMImageCritic": "GGUF Quality & Anatomy Critic",
    "ZiggartCropByBBox": "BBox Crop",
    "ZiggartStitchByBBox": "BBox Feathered Stitch",
    "ZiggartVLMInpaintPrompter": "GGUF Mask-Aware Inpaint Prompter",
    "ZiggartSmartTileUpscaler": "Krea2 VLM Smart Tile Upscaler",
    "ZiggartMultiSubjectDetailer": "Multi-Character Grounded Krea2 Detailer",
    "ZiggartContourMaskRefiner": "Ziggart Contour Mask Refiner (Silhouette Matting)",
    "ZiggartColorAndFrequencyMatcher": "Ziggart Color & Frequency Matcher (Reinhard Tone Lock)",
    "ZiggartClosedLoopSelfHealingDetailer": "Ziggart Closed-Loop Self-Healing Detailer (Iterative Krea2)",
}
