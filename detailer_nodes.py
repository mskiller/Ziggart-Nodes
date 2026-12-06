from __future__ import annotations

import json
import logging
import os
from typing import Any

import torch

try:
    import comfy.sample
    import comfy.samplers
    SAMPLER_NAMES = comfy.samplers.KSampler.SAMPLERS
    SCHEDULER_NAMES = comfy.samplers.KSampler.SCHEDULERS
except Exception:
    comfy = None
    SAMPLER_NAMES = [
        "euler",
        "euler_ancestral",
        "heun",
        "dpm_2",
        "dpm_2_ancestral",
        "lms",
        "dpm_fast",
        "dpm_adaptive",
        "dpmpp_2s_ancestral",
        "dpmpp_sde",
        "dpmpp_sde_gpu",
        "dpmpp_2m",
        "dpmpp_2m_sde",
        "dpmpp_2m_sde_gpu",
        "dpmpp_3m_sde",
        "dpmpp_3m_sde_gpu",
        "ddpm",
        "lcm",
        "ddim",
        "uni_pc",
        "uni_pc_bh2",
    ]
    SCHEDULER_NAMES = [
        "normal",
        "karras",
        "exponential",
        "sgm_uniform",
        "simple",
        "ddim_uniform",
        "beta",
    ]

try:
    import nodes as _comfy_nodes_mod

    comfy_nodes = (
        _comfy_nodes_mod
        if (hasattr(_comfy_nodes_mod, "KSampler") and hasattr(_comfy_nodes_mod, "CLIPTextEncode"))
        else None
    )
except ImportError:
    comfy_nodes = None

from .embedded_model import (
    MODEL_MANAGER,
    EmbeddedLlamaError,
    ModelConfig,
    build_json_schema_response_format,
    default_vlm_threads,
    find_llama_server_binary,
    strip_thinking_tags,
)
from .nodes import _gguf_files, _resolve_gguf, image_to_data_uri

try:
    from .ziggart.core.bbox import crop_with_padding, draw_boxes_on_image, parse_bounding_boxes
    from .ziggart.core.clip_utils import encode_clip_pair, encode_clip_prompt
    from .ziggart.core.detailer_core import (
        blend_crop_into_frame,
        build_crop_noise_mask,
        compute_target_crop_size,
        resolve_vae_downscale,
        standardize_and_batch_crops,
    )
    from .ziggart.core.imaging import (
        compute_scaled_feather,
        create_feathered_mask,
        ensure_rgb_tensor,
        safe_interpolate_nhwc,
    )
    from .ziggart.core.vlm_config import (
        extract_first_json_object,
        resolve_vlm_config_unified,
        send_node_feedback,
    )
except ImportError:
    from ziggart.core.bbox import crop_with_padding, draw_boxes_on_image, parse_bounding_boxes
    from ziggart.core.clip_utils import encode_clip_pair, encode_clip_prompt
    from ziggart.core.detailer_core import (
        blend_crop_into_frame,
        build_crop_noise_mask,
        compute_target_crop_size,
        resolve_vae_downscale,
        standardize_and_batch_crops,
    )
    from ziggart.core.imaging import (
        compute_scaled_feather,
        create_feathered_mask,
        ensure_rgb_tensor,
        safe_interpolate_nhwc,
    )
    from ziggart.core.vlm_config import (
        extract_first_json_object,
        resolve_vlm_config_unified,
        send_node_feedback,
    )

_ORIG_RESOLVE_GGUF = _resolve_gguf

# Module-level compatibility aliases preserved for external callers and mock.patch targets
_safe_interpolate_nhwc = safe_interpolate_nhwc
_ensure_rgb_tensor = ensure_rgb_tensor
_resolve_vae_downscale = resolve_vae_downscale


def _resolve_detailer_vlm_config(
    model: str = "",
    mmproj: str = "",
    model_override: str = "",
    mmproj_override: str = "",
    gpu_layers: int = -1,
    context_size: int = 4096,
    vlm_config: ModelConfig | None = None,
    label_prefix: str = "detector",
) -> ModelConfig:
    """Resolve VLM config via `resolve_vlm_config_unified` while respecting test mocks on `_resolve_gguf`."""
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


_build_vlm_config = _resolve_detailer_vlm_config


def detect_objects_with_vlm(
    frame_image: Any,
    model_path: str = "",
    mmproj_path: str = "",
    detection_prompt: str = "eyes",
    max_detections: int = 4,
    gpu_layers: int = -1,
    context_size: int = 4096,
    unload_detector_before_sampling: bool = True,
    vlm_config: ModelConfig | None = None,
    skip_load_if_loaded: bool = False,
) -> tuple[list[tuple[int, int, int, int]], str]:
    """
    Runs WeVisOne-VL GGUF in-process to detect objects specified by detection_prompt.
    """
    if isinstance(vlm_config, ModelConfig):
        config = vlm_config
    else:
        is_model_path = bool(model_path and (os.path.isabs(model_path) or os.path.isfile(model_path)))
        is_mmproj_path = bool(mmproj_path and (os.path.isabs(mmproj_path) or os.path.isfile(mmproj_path)))
        config = _resolve_detailer_vlm_config(
            model="" if is_model_path else model_path,
            mmproj="" if is_mmproj_path else mmproj_path,
            model_override=model_path if is_model_path else "",
            mmproj_override=mmproj_path if is_mmproj_path else "",
            gpu_layers=gpu_layers,
            context_size=context_size,
            vlm_config=vlm_config,
            label_prefix="detector",
        )
    unload_comfy = bool(getattr(config, "uses_local_vram", True))

    system_instruction = (
        "You are an expert visual grounding AI. Locate the requested objects precisely in the image. "
        'Return JSON {"boxes": [[x0, y0, x1, y1], ...]} with coordinates normalized to 1000.'
    )
    user_instruction = (
        f"Detect and locate: '{detection_prompt}'.\n"
        "Return coordinates for all occurrences in the format [x0, y0, x1, y1] normalized from 0 to 1000."
    )

    data_uri = image_to_data_uri(frame_image, max_dimension=1024)
    messages = [
        {"role": "system", "content": system_instruction},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_instruction},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        },
    ]
    det_schema = build_json_schema_response_format(
        "wevisone_detection",
        {
            "type": "object",
            "properties": {
                "boxes": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}},
                }
            },
            "required": ["boxes"],
        },
    )
    det_max_tokens = max(256, min(1024, max(1, int(max_detections)) * 48))

    try:
        if not (skip_load_if_loaded and MODEL_MANAGER.is_loaded()):
            MODEL_MANAGER.load(config, unload_comfy_models=unload_comfy)
        raw_response = MODEL_MANAGER.chat(
            messages,
            max_tokens=det_max_tokens,
            temperature=0.1,
            top_p=0.9,
            top_k=20,
            seed=42,
            enable_thinking=False,
            response_format=det_schema,
        )
    except EmbeddedLlamaError as exc:
        raise RuntimeError(f"VLM object detection failed: {exc}") from exc
    finally:
        if unload_detector_before_sampling:
            MODEL_MANAGER.unload()

    if hasattr(frame_image, "shape"):
        if len(frame_image.shape) >= 4:
            h, w = int(frame_image.shape[1]), int(frame_image.shape[2])
        else:
            h, w = int(frame_image.shape[0]), int(frame_image.shape[1])
    elif hasattr(frame_image, "size"):
        w, h = int(frame_image.size[0]), int(frame_image.size[1])
    else:
        h, w = 1024, 1024

    boxes = parse_bounding_boxes(raw_response, w, h)
    if max_detections > 0:
        boxes = boxes[:max_detections]

    return boxes, raw_response


class ZiggartDetailerKrea2:
    """
    ComfyUI Detailer node using WeVisOne-VL for prompt-driven zone detection
    and Krea 2 Turbo for fast, high-quality resampling and refinement.
    """

    DESCRIPTION = (
        "Detects regions of interest with WeVisOne-VL (eyes, faces, objects, etc.) "
        "and resamples/refines them with Krea 2 Turbo using dedicated prompts and feathered blending."
    )
    CATEGORY = "Ziggart/Detailer"
    FUNCTION = "refine"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "MASK", "LATENT")
    RETURN_NAMES = (
        "image",
        "cropped_refined",
        "cropped_base",
        "detection_preview",
        "mask",
        "latent",
    )
    OUTPUT_TOOLTIPS = (
        "The final full composited image with refined regions seamlessly blended.",
        "High-resolution refined crops.",
        "Original base crops before refinement.",
        "Visual preview image showing detected bounding boxes and labels.",
        "Full composite mask corresponding to the modified regions.",
        "Latent representation of the final image.",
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
                "detector_model": (models, {"tooltip": "WeVisOne-VL GGUF model from models/LLM/GGUF."}),
                "detector_mmproj": (projectors, {"tooltip": "Matching mmproj GGUF from models/LLM/GGUF."}),
                "detection_prompt": (
                    "STRING",
                    {
                        "default": "eyes",
                        "multiline": False,
                        "tooltip": "Prompt for WeVisOne-VL to locate (e.g., 'eyes', 'face', 'jewelry').",
                    },
                ),
                "detail_positive_prompt": (
                    "STRING",
                    {
                        "default": "ultra-detailed sharp eyes, realistic iris reflections, crystal clear, 8k",
                        "multiline": True,
                        "tooltip": "Positive prompt applied specifically when resampling the detected zone.",
                    },
                ),
                "detail_negative_prompt": (
                    "STRING",
                    {
                        "default": "blurry, noisy, distorted, low quality, artifacts",
                        "multiline": True,
                        "tooltip": "Negative prompt applied when resampling the detected zone.",
                    },
                ),
                "crop_factor": (
                    "FLOAT",
                    {
                        "default": 1.5,
                        "min": 1.0,
                        "max": 4.0,
                        "step": 0.1,
                        "tooltip": "Padding multiplier around the detected box to give context to Krea2.",
                    },
                ),
                "target_detail_resolution": (
                    "INT",
                    {
                        "default": 768,
                        "min": 256,
                        "max": 2048,
                        "step": 64,
                        "tooltip": "Resolution to which crops are scaled before sampling (768 recommended for Krea2).",
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 8,
                        "min": 1,
                        "max": 100,
                        "tooltip": "Sampling steps (8 is optimal for Krea 2 Turbo).",
                    },
                ),
                "cfg": (
                    "FLOAT",
                    {
                        "default": 1.5,
                        "min": 0.0,
                        "max": 20.0,
                        "step": 0.1,
                        "tooltip": "Classifier-free guidance scale (1.5 recommended for Krea 2 Turbo).",
                    },
                ),
                "denoise": (
                    "FLOAT",
                    {
                        "default": 0.40,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Denoise strength (0.3-0.5 for detail refinement, higher for strong redraw).",
                    },
                ),
                "sampler_name": (SAMPLER_NAMES, {"default": "euler"}),
                "scheduler": (SCHEDULER_NAMES, {"default": "simple"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "max_detections": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 20,
                        "tooltip": "Maximum number of detected regions to process per image.",
                    },
                ),
                "feather_mask": (
                    "INT",
                    {
                        "default": 16,
                        "min": 0,
                        "max": 128,
                        "tooltip": "Feather blur radius in pixels for seamless border blending.",
                    },
                ),
                "free_vram_after": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Release detector VRAM immediately before running Krea 2 Turbo sampling.",
                    },
                ),
            },
            "optional": {
                "detector_model_override": (
                    "STRING",
                    {"default": "", "tooltip": "Optional absolute path to WeVisOne-VL GGUF."},
                ),
                "detector_mmproj_override": (
                    "STRING",
                    {"default": "", "tooltip": "Optional absolute path to mmproj GGUF."},
                ),
                "gpu_layers": (
                    "INT",
                    {"default": -1, "min": -1, "max": 999, "tooltip": "Detector GPU layers (-1 for all)."},
                ),
                "context_size": (
                    "INT",
                    {"default": 4096, "min": 1024, "max": 262144, "step": 1024, "tooltip": "Detector context size."},
                ),
                "use_latent_mask": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Attach feathered noise_mask to the crop latent during KSampler steps for seamless context locking.",
                    },
                ),
                "skip_upscale_if_larger": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Keep original crop resolution when a padded crop is already larger than target_detail_resolution.",
                    },
                ),
                "encode_final_latent": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Encode the final composited full image into the latent output pin. Disable to save VRAM on 4K images.",
                    },
                ),
                "vlm_config": (
                    "GGUF_VL_MODEL",
                    {
                        "tooltip": "Optional shared VLM configuration from GGUF VLM Loader (overrides local detector model settings)."
                    },
                ),
            },
        }

    def _encode_single_prompt(self, clip: Any, text: str) -> Any:
        if comfy_nodes is not None:
            return comfy_nodes.CLIPTextEncode().encode(clip=clip, text=text)[0]
        return encode_clip_prompt(clip, text)

    def _encode_prompts(
        self,
        clip: Any,
        positive_prompt: str,
        negative_prompt: str,
    ) -> tuple[Any, Any]:
        """Encodes positive and negative prompts once per Detailer execution."""
        if comfy_nodes is not None:
            return (
                self._encode_single_prompt(clip, positive_prompt),
                self._encode_single_prompt(clip, negative_prompt),
            )
        return encode_clip_pair(clip, positive_prompt, negative_prompt)

    def _execute_sampling(
        self,
        model: Any,
        clip: Any,
        vae: Any,
        crop_tensor: torch.Tensor,
        positive_prompt: str,
        negative_prompt: str,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        denoise: float,
        seed: int,
        pos_cond: Any = None,
        neg_cond: Any = None,
        noise_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encodes crop with VAE, runs KSampler, and decodes back to image tensor."""
        if pos_cond is None or neg_cond is None:
            pos_cond, neg_cond = self._encode_prompts(clip, positive_prompt, negative_prompt)

        rgb_crop = _ensure_rgb_tensor(crop_tensor)
        if comfy_nodes is not None:
            vae_encoder = comfy_nodes.VAEEncode()
            latent_crop = dict(vae_encoder.encode(vae=vae, pixels=rgb_crop)[0])
            if noise_mask is not None:
                latent_crop["noise_mask"] = noise_mask

            ksampler = comfy_nodes.KSampler()
            refined_latent = ksampler.sample(
                model=model,
                seed=seed,
                steps=steps,
                cfg=cfg,
                sampler_name=sampler_name,
                scheduler=scheduler,
                positive=pos_cond,
                negative=neg_cond,
                latent_image=latent_crop,
                denoise=denoise,
            )[0]

            vae_decoder = comfy_nodes.VAEDecode()
            refined_crop = vae_decoder.decode(vae=vae, samples=refined_latent)[0]
            return refined_crop
        else:
            latent_crop = {"samples": vae.encode(rgb_crop)}
            if noise_mask is not None:
                latent_crop["noise_mask"] = noise_mask
            if comfy is not None and hasattr(comfy, "sample") and hasattr(comfy.sample, "sample"):
                if hasattr(comfy.sample, "prepare_noise"):
                    noise = comfy.sample.prepare_noise(latent_crop["samples"], seed)
                else:
                    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
                    noise = torch.randn(
                        latent_crop["samples"].shape,
                        generator=gen,
                        dtype=latent_crop["samples"].dtype,
                    ).to(latent_crop["samples"].device)
                samples = comfy.sample.sample(
                    model,
                    noise,
                    steps,
                    cfg,
                    sampler_name,
                    scheduler,
                    pos_cond,
                    neg_cond,
                    latent_crop["samples"],
                    denoise=denoise,
                    noise_mask=noise_mask,
                    seed=seed,
                )
                refined_latent = {"samples": samples}
            else:
                refined_latent = latent_crop

            return vae.decode(refined_latent["samples"])

    def refine(
        self,
        image: torch.Tensor,
        model: Any,
        clip: Any,
        vae: Any,
        detector_model: str,
        detector_mmproj: str,
        detection_prompt: str,
        detail_positive_prompt: str,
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
        encode_final_latent: bool = True,
        vlm_config: ModelConfig | None = None,
    ):
        resolved_config = _resolve_detailer_vlm_config(
            model=detector_model,
            mmproj=detector_mmproj,
            model_override=detector_model_override,
            mmproj_override=detector_mmproj_override,
            gpu_layers=gpu_layers,
            context_size=context_size,
            vlm_config=vlm_config,
            label_prefix="detector",
        )
        model_path = resolved_config.model_path
        mmproj_path = resolved_config.mmproj_path
        gpu_layers = resolved_config.gpu_layers
        context_size = resolved_config.context_size

        batch_size, img_h, img_w, _channels = image.shape
        if batch_size == 0:
            empty_img = torch.zeros((0, img_h, img_w, 3), dtype=torch.float32)
            empty_mask = torch.zeros((0, img_h, img_w), dtype=torch.float32)
            empty_crops = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
            latent_channels = int(getattr(vae, "latent_channels", 16))
            downscale = _resolve_vae_downscale(vae, 8)
            empty_lat = {"samples": torch.zeros((0, latent_channels, max(1, img_h // downscale), max(1, img_w // downscale)))}
            return (empty_img, empty_crops, empty_crops, empty_img, empty_mask, empty_lat)
        final_images: list[torch.Tensor] = []
        detection_previews: list[torch.Tensor] = []
        all_masks: list[torch.Tensor] = []
        cropped_base_list: list[torch.Tensor] = []
        cropped_refined_list: list[torch.Tensor] = []

        # Phase 1: Detect bounding boxes across all frames before loading diffusion models
        batch_boxes: list[list[tuple[int, int, int, int]]] = []
        try:
            for b in range(batch_size):
                frame_3d = image[b]
                unload_now = bool(free_vram_after) and (b == batch_size - 1)
                boxes, _raw_text = detect_objects_with_vlm(
                    frame_image=frame_3d,
                    model_path=model_path,
                    mmproj_path=mmproj_path,
                    detection_prompt=detection_prompt,
                    max_detections=max_detections,
                    gpu_layers=gpu_layers,
                    context_size=context_size,
                    unload_detector_before_sampling=unload_now,
                    vlm_config=resolved_config,
                )
                batch_boxes.append(boxes)
                detection_previews.append(draw_boxes_on_image(frame_3d, boxes, label=detection_prompt))
        finally:
            if free_vram_after and MODEL_MANAGER.is_loaded():
                MODEL_MANAGER.unload()

        # Phase 2: Encode static CLIP prompts once if any detections exist
        any_detections = any(len(boxes) > 0 for boxes in batch_boxes)
        pos_cond, neg_cond = (None, None)
        if any_detections:
            pos_cond, neg_cond = self._encode_prompts(
                clip=clip,
                positive_prompt=detail_positive_prompt,
                negative_prompt=detail_negative_prompt,
            )

        # Phase 3: Resample and blend all detected crops with Krea 2 Turbo
        for b in range(batch_size):
            frame = image[b : b + 1]
            out_frame = frame.clone() if frame.shape[-1] >= 3 else _ensure_rgb_tensor(frame).clone()
            full_mask = torch.zeros((img_h, img_w), dtype=torch.float32)
            boxes = batch_boxes[b]

            if not boxes:
                final_images.append(out_frame)
                all_masks.append(full_mask.unsqueeze(0))
                continue

            for idx, box in enumerate(boxes):
                # Step 2: Compute padded crop from the clean base frame
                cx0, cy0, cx1, cy1 = crop_with_padding(box, img_w, img_h, crop_factor=crop_factor)
                crop_orig = frame[:, cy0:cy1, cx0:cx1, :]
                ch, cw = cy1 - cy0, cx1 - cx0

                # Step 3: Resize crop to target detail resolution (unless already larger and skip_upscale_if_larger)
                target_w, target_h = compute_target_crop_size(
                    cw,
                    ch,
                    target_detail_resolution,
                    skip_upscale_if_larger=skip_upscale_if_larger,
                )

                if target_h == ch and target_w == cw:
                    crop_high = crop_orig.clone()
                else:
                    crop_high = _safe_interpolate_nhwc(crop_orig, size=(target_h, target_w), mode="bicubic")

                cropped_base_list.append(_ensure_rgb_tensor(crop_high).clone())

                # Prepare latent noise mask at target resolution if enabled
                latent_noise_mask = build_crop_noise_mask(
                    cw,
                    ch,
                    target_w,
                    target_h,
                    feather_mask,
                    use_latent_mask=use_latent_mask,
                )

                # Step 4: Resample using Krea 2 Turbo
                cur_seed = (seed + b * 997 + idx * 31) & 0xFFFFFFFFFFFFFFFF
                refined_high = self._execute_sampling(
                    model=model,
                    clip=clip,
                    vae=vae,
                    crop_tensor=crop_high,
                    positive_prompt=detail_positive_prompt,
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
                cropped_refined_list.append(_ensure_rgb_tensor(refined_high).clone())

                # Step 5 & 6: Resize refined crop back and feathered-composite into out_frame + full_mask
                out_frame, full_mask = blend_crop_into_frame(
                    out_frame,
                    full_mask,
                    refined_high,
                    (cx0, cy0, cx1, cy1),
                    feather_mask,
                )

            final_images.append(out_frame)
            all_masks.append(full_mask.unsqueeze(0))

        final_image_tensor = torch.cat(final_images, dim=0)
        final_preview_tensor = torch.cat(detection_previews, dim=0)
        final_mask_tensor = torch.cat(all_masks, dim=0)

        # Safely batch crops (resizing to matching dimensions if detections had different aspect ratios)
        final_refined_crops = standardize_and_batch_crops(cropped_refined_list)
        final_base_crops = standardize_and_batch_crops(cropped_base_list)

        # Encode final composited image to latent
        latent_channels = int(getattr(vae, "latent_channels", 16))
        downscale = _resolve_vae_downscale(vae, 8)
        if encode_final_latent:
            try:
                rgb_final = _ensure_rgb_tensor(final_image_tensor)
                if comfy_nodes is not None:
                    vae_encoder = comfy_nodes.VAEEncode()
                    final_latent = vae_encoder.encode(vae=vae, pixels=rgb_final)[0]
                else:
                    final_latent = {"samples": vae.encode(rgb_final)}
            except Exception as exc:
                logging.warning("ZiggartDetailerKrea2: encode_final_latent failed, returning zero latent: %s", exc)
                final_latent = {
                    "samples": torch.zeros((batch_size, latent_channels, max(1, img_h // downscale), max(1, img_w // downscale)))
                }
        else:
            final_latent = {
                "samples": torch.zeros((batch_size, latent_channels, max(1, img_h // downscale), max(1, img_w // downscale)))
            }

        return (
            final_image_tensor,
            final_refined_crops,
            final_base_crops,
            final_preview_tensor,
            final_mask_tensor,
            final_latent,
        )


class ZiggartWeVisOneDetector:
    """
    Dedicated detection node using WeVisOne-VL for prompt-guided object detection
    returning preview overlays, masks, cropped patches, and JSON coordinates.
    """

    DESCRIPTION = (
        "Locates objects using WeVisOne-VL open-vocabulary detection and generates "
        "bounding-box overlays, segment masks, cropped image batches, and JSON coordinates."
    )
    CATEGORY = "Ziggart/Detector"
    FUNCTION = "detect"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("detection_preview", "mask", "cropped_images", "bboxes_json")
    OUTPUT_TOOLTIPS = (
        "Preview image showing detected bounding boxes and tags.",
        "Full-size mask containing the detected bounding boxes.",
        "Batch of cropped detected areas with padding.",
        "JSON array containing detected bounding box coordinates [x0, y0, x1, y1].",
    )

    @classmethod
    def INPUT_TYPES(cls):
        models, projectors = _gguf_files()
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Image to detect objects in."}),
                "detector_model": (models, {"tooltip": "WeVisOne-VL GGUF model."}),
                "detector_mmproj": (projectors, {"tooltip": "Matching mmproj GGUF."}),
                "detection_prompt": (
                    "STRING",
                    {
                        "default": "eyes",
                        "multiline": False,
                        "tooltip": "Prompt describing the objects to locate.",
                    },
                ),
                "crop_factor": (
                    "FLOAT",
                    {
                        "default": 1.5,
                        "min": 1.0,
                        "max": 4.0,
                        "step": 0.1,
                        "tooltip": "Padding multiplier around the detected box.",
                    },
                ),
                "max_detections": (
                    "INT",
                    {"default": 4, "min": 1, "max": 20, "tooltip": "Maximum detections to keep."},
                ),
                "feather_mask": (
                    "INT",
                    {"default": 0, "min": 0, "max": 128, "tooltip": "Feather blur radius for the mask."},
                ),
                "free_vram_after": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Unload WeVisOne-VL after detection."},
                ),
            },
            "optional": {
                "detector_model_override": (
                    "STRING",
                    {"default": "", "tooltip": "Optional absolute path to WeVisOne-VL GGUF."},
                ),
                "detector_mmproj_override": (
                    "STRING",
                    {"default": "", "tooltip": "Optional absolute path to mmproj GGUF."},
                ),
                "gpu_layers": (
                    "INT",
                    {"default": -1, "min": -1, "max": 999, "tooltip": "Detector GPU layers (-1 for all)."},
                ),
                "context_size": (
                    "INT",
                    {"default": 4096, "min": 1024, "max": 262144, "step": 1024, "tooltip": "Detector context size."},
                ),
                "vlm_config": (
                    "GGUF_VL_MODEL",
                    {
                        "tooltip": "Optional shared VLM configuration from GGUF VLM Loader (overrides local detector model settings)."
                    },
                ),
            },
        }

    def detect(
        self,
        image: torch.Tensor,
        detector_model: str,
        detector_mmproj: str,
        detection_prompt: str,
        crop_factor: float,
        max_detections: int,
        feather_mask: int,
        free_vram_after: bool,
        detector_model_override: str = "",
        detector_mmproj_override: str = "",
        gpu_layers: int = -1,
        context_size: int = 4096,
        vlm_config: ModelConfig | None = None,
    ):
        resolved_config = _resolve_detailer_vlm_config(
            model=detector_model,
            mmproj=detector_mmproj,
            model_override=detector_model_override,
            mmproj_override=detector_mmproj_override,
            gpu_layers=gpu_layers,
            context_size=context_size,
            vlm_config=vlm_config,
            label_prefix="detector",
        )
        model_path = resolved_config.model_path
        mmproj_path = resolved_config.mmproj_path
        gpu_layers = resolved_config.gpu_layers
        context_size = resolved_config.context_size

        batch_size, img_h, img_w, _ = image.shape
        if batch_size == 0:
            empty_img = torch.zeros((0, img_h, img_w, 3), dtype=torch.float32)
            empty_mask = torch.zeros((0, img_h, img_w), dtype=torch.float32)
            empty_crops = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
            return (empty_img, empty_mask, empty_crops, "[]")
        previews: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        all_crops: list[torch.Tensor] = []
        all_bboxes_data: list[dict[str, Any]] = []

        try:
            for b in range(batch_size):
                frame = image[b]
                unload_now = bool(free_vram_after) and (b == batch_size - 1)
                boxes, _raw_text = detect_objects_with_vlm(
                    frame_image=frame,
                    model_path=model_path,
                    mmproj_path=mmproj_path,
                    detection_prompt=detection_prompt,
                    max_detections=max_detections,
                    gpu_layers=gpu_layers,
                    context_size=context_size,
                    unload_detector_before_sampling=unload_now,
                    vlm_config=resolved_config,
                )

                preview = draw_boxes_on_image(frame, boxes, label=detection_prompt)
                previews.append(preview)

                full_mask = torch.zeros((img_h, img_w), dtype=torch.float32)
                frame_bboxes = []

                for i, box in enumerate(boxes):
                    cx0, cy0, cx1, cy1 = crop_with_padding(box, img_w, img_h, crop_factor=crop_factor)
                    crop_patch = _ensure_rgb_tensor(frame[cy0:cy1, cx0:cx1, :]).unsqueeze(0)
                    all_crops.append(crop_patch)

                    # Fill mask consistently over the detected bounding box region
                    bx0, by0, bx1, by1 = box
                    bw, bh = bx1 - bx0, by1 - by0
                    if feather_mask > 0 and bw > 0 and bh > 0:
                        fm = create_feathered_mask(bw, bh, feather_radius=feather_mask)
                        full_mask[by0:by1, bx0:bx1] = torch.maximum(full_mask[by0:by1, bx0:bx1], fm)
                    else:
                        full_mask[by0:by1, bx0:bx1] = 1.0

                    frame_bboxes.append({
                        "id": i + 1,
                        "box": list(box),
                        "padded_crop": [cx0, cy0, cx1, cy1],
                        "label": detection_prompt,
                    })

                masks.append(full_mask.unsqueeze(0))
                all_bboxes_data.append({"frame_index": b, "detections": frame_bboxes})
        finally:
            if free_vram_after and MODEL_MANAGER.is_loaded():
                MODEL_MANAGER.unload()

        preview_tensor = torch.cat(previews, dim=0)
        mask_tensor = torch.cat(masks, dim=0)
        crop_tensor = standardize_and_batch_crops(all_crops)

        return (
            preview_tensor,
            mask_tensor,
            crop_tensor,
            json.dumps(all_bboxes_data, indent=2),
        )


NODE_CLASS_MAPPINGS = {
    "ZiggartDetailerKrea2": ZiggartDetailerKrea2,
    "ZiggartWeVisOneDetector": ZiggartWeVisOneDetector,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZiggartDetailerKrea2": "Detailers Krea2",
    "ZiggartWeVisOneDetector": "WeVisOne-VL Detector",
}
