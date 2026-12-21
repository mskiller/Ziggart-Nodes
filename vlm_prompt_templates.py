"""Prebuilt editable Krea 2 (Qwen3-VL-4B) VLM prompt & sampling templates for GGUF Vision Prompt."""

from __future__ import annotations

import math
import re
from typing import Any

try:
    from server import PromptServer
    from aiohttp import web
except Exception:
    PromptServer = None
    web = None

try:
    from .ziggart.core.http_auth import require_local_or_token
except Exception:  # pragma: no cover
    try:
        from ziggart.core.http_auth import require_local_or_token
    except Exception:  # pragma: no cover
        def require_local_or_token(request: Any) -> Any:
            return None


DETAIL_LEVELS: tuple[str, ...] = ("medium", "short", "detailed")
REASONING_EFFORT_LEVELS: tuple[str, ...] = ("auto", "max", "xhigh", "high", "medium", "low", "off")

DETAIL_LEVEL_GUIDANCE: dict[str, str] = {
    "short": (
        "Target length: 50-80 words in one tight plain-text paragraph focusing on the primary subject, "
        "key tactile materials, main light source, and camera framing."
    ),
    "medium": (
        "Target length: 90-145 words in one cohesive plain-text paragraph balancing subject, attire, "
        "tactile materials, spatial anchors, lighting, lens framing, and artistic medium."
    ),
    "detailed": (
        "Target length: 150-220 words in one richly descriptive plain-text paragraph covering foreground, "
        "midground, and background staging, fine textures, exact lighting interplay, camera optics, and "
        "atmosphere—strictly staying well below 512 tokens."
    ),
}

DEFAULT_MODEL_PRESET = "Qwen3.5-9B"
_FALLBACK_MODEL_PRESET = "Generic VLM (Universal Fallback)"

_KREA2_OUTPUT_CONTRACT = (
    "Output ONLY one continuous plain-text paragraph of natural descriptive prose for Krea 2 "
    "(Qwen3-VL-4B text encoder). Use zero markdown, zero bullet points, zero headings, zero "
    "reasoning notes or self-talk, and zero preamble such as 'This image shows' or 'Here is your prompt'. "
    "Start immediately with the primary subject, identity, expression, and action in the first sentence, "
    "then flow smoothly through attire and tactile surface materials, foreground/midground/background "
    "physical contact anchors, lighting direction and quality, camera focal length and depth of field, "
    "and artistic medium/color palette. Use strictly positive phrasing—never write 'no blur', "
    "'without glasses', or 'avoid'—and never use empty quality buzzwords like 'masterpiece', '8k', "
    "'best quality', 'photorealistic', or 'ultra-detailed'. Enclose any visible text in double quotes "
    "(\"...\") with font style and exact surface placement."
)

_KREA2_USER_FLOW = (
    "Describe this image as a direct Krea 2 generation prompt following this exact order: "
    "(1) core subject, appearance, expression, and physical action; "
    "(2) clothing and concrete tactile materials (fabric weave, brushed metal, weathered leather, skin texture); "
    "(3) setting, spatial layout, and physical contact anchors rather than bare crop labels; "
    "(4) light sources, direction, shadows, and atmospheric haze; "
    "(5) camera angle, lens focal length, and depth of field; "
    "(6) artistic medium, visual style, and color palette. "
    "Keep phrasing strictly positive (no 'no/without' negations), omit quality buzzwords, "
    "quote any visible text in double quotes with its surface placement, and output one plain-text paragraph only."
)


VLM_PROMPT_TEMPLATES: dict[str, dict[str, Any]] = {
    "Qwen3.5-9B": {
        "family": "Qwen 3.5",
        "supports_native_thinking": True,
        "notes": "Native multimodal Qwen 3.5 9B; uses enable_thinking for <think> reasoning.",
        "non_thinking": {
            "system": (
                "You are an expert Krea 2 image-prompt writer using the Qwen3-VL-4B text encoder. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": _KREA2_USER_FLOW,
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 1.5,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "You are an expert Krea 2 image-prompt writer using the Qwen3-VL-4B text encoder. "
                "Inside your internal thinking, run a concise 5-step audit: "
                "(1) identify primary subject, pose, and tactile materials; "
                "(2) map foreground/midground/background and physical contact anchors; "
                "(3) inspect light direction, shadows, and camera optics/medium; "
                "(4) verify exact quoted visible typography if present; "
                "(5) rewrite any negations into positive visual cues, strip buzzwords, and stay well under 512 tokens. "
                "After thinking, " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Think step by step through the visual layers and typography first, then write ONLY the final "
                "Krea 2 prompt. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 1.5,
                "max_tokens": 3072,
                "context_size": 8192,
            },
        },
    },
    "Qwen3.5-27B": {
        "family": "Qwen 3.5",
        "supports_native_thinking": True,
        "notes": "Dense 27B multimodal Qwen 3.5; stronger optical, material, and spatial precision.",
        "non_thinking": {
            "system": (
                "You are a senior Krea 2 visual prompt director writing for the Qwen3-VL-4B text encoder. "
                "Prioritize precise optical vocabulary, micro-surface material contrast, and unambiguous spatial "
                "prepositions linking subjects to their surroundings. " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Translate this image into a high-precision Krea 2 prompt with vivid material textures, "
                "clear spatial prepositions, and natural optical framing. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 1.5,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "You are a senior Krea 2 visual prompt director writing for the Qwen3-VL-4B text encoder. "
                "In your internal thinking block, carefully verify: subtle material interactions with light, "
                "exact spatial hierarchy across foreground/midground/background, physical contact points, "
                "literal text strings in quotes, and strict removal of negations or buzzwords while keeping "
                "the final prose dense and comfortably under 512 tokens. After thinking, "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Reason internally about spatial depth, material-light interaction, and exact typography, "
                "then output ONLY the final Krea 2 paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 1.5,
                "max_tokens": 3072,
                "context_size": 16384,
            },
        },
    },
    "Qwen3.8-27B": {
        "family": "Qwen 3.8",
        "supports_native_thinking": True,
        "notes": "Native multimodal Qwen 3.8 27B; high spatial nuance and multi-subject discrimination.",
        "non_thinking": {
            "system": (
                "You are an elite Krea 2 prompt architect targeting the Qwen3-VL-4B text encoder. "
                "Deliver razor-sharp attribute ownership so colors, textures, and poses bind cleanly to each "
                "subject without blending. " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Convert this image into a clean, attribute-locked Krea 2 generation prompt with exact optical, "
                "material, and environmental grounding. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 1.5,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "You are an elite Krea 2 prompt architect targeting the Qwen3-VL-4B text encoder. "
                "During internal reasoning, audit multi-subject attribute ownership, light-to-surface reflections, "
                "camera focal-length perspective, physical contact anchors, exact quoted typography, and "
                "positive-only compression under 512 tokens. Once done thinking, " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Use internal reasoning to lock every subject attribute, spatial anchor, and optical cue, "
                "then emit ONLY the single final Krea 2 prompt paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 4096,
                "context_size": 16384,
            },
        },
    },
    "Qwen3.8-Flash-Next (180B-A6B)": {
        "family": "Qwen 3.8 MoE",
        "supports_native_thinking": True,
        "notes": "Magnitude SSD-tiered 180B / 6B active multimodal MoE (256K ctx); ultra-rich visual reasoning & attribute lock.",
        "non_thinking": {
            "system": (
                "You are an elite Krea 2 visual prompt director targeting the Qwen3-VL-4B text encoder. "
                "Exploit fine-grained compositional precision, tactile material vocabulary, exact spatial contact "
                "anchors, and natural optical framing. " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Transform this image into a clean, attribute-locked Krea 2 prompt with vivid materials, "
                "lighting geometry, and camera optics. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 1.5,
                "max_tokens": 768,
                "context_size": 16384,
            },
        },
        "thinking": {
            "system": (
                "You are an elite Krea 2 visual prompt director targeting the Qwen3-VL-4B text encoder. "
                "In your internal thinking pass, audit subject identity and per-subject attribute ownership, "
                "micro-textures, foreground/midground/background contact anchors, directional light and shadows, "
                "lens optics, exact quoted typography, and positive-only phrasing under 512 tokens. "
                "After thinking, " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Perform a structured internal visual audit of composition, materials, lighting, and exact text, "
                "then emit ONLY the single final Krea 2 prompt paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 4096,
                "context_size": 16384,
            },
        },
    },
    "Qwen4-35B-A3B": {
        "family": "Qwen 4",
        "supports_native_thinking": True,
        "notes": "Native multimodal Qwen 4 MoE (35B / 3B active + engram); supports reasoning_effort (xhigh/high/low/off).",
        "non_thinking": {
            "default_reasoning_effort": "off",
            "system": (
                "You are an elite Krea 2 visual prompt architect writing for the Qwen3-VL-4B text encoder. "
                "Deliver crisp attribute binding, concrete tactile material vocabulary, physical contact "
                "anchors, and natural optical framing. " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Convert this image into a direct, attribute-locked Krea 2 generation prompt with exact "
                "surface textures, lighting geometry, and spatial grounding. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 1.5,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "default_reasoning_effort": "high",
            "system": (
                "You are an elite Krea 2 visual prompt architect writing for the Qwen3-VL-4B text encoder. "
                "Keep your internal reasoning concise and focused: verify subject identity and attribute "
                "ownership, tactile surface materials, foreground-to-background contact anchors, lighting "
                "direction, camera optics, exact quoted typography, and positive-only compression under "
                "512 tokens. After thinking, " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Run a concise internal visual audit for attribute ownership, spatial anchors, optics, "
                "and literal text, then emit ONLY the single final Krea 2 prompt paragraph. "
                + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 4096,
                "context_size": 16384,
            },
        },
    },
    "Qwen3-VL (8B / 32B)": {
        "family": "Qwen3-VL",
        "supports_native_thinking": True,
        "notes": "ComfyUI staple with arbitrary aspect fidelity and elite OCR/quoted-text accuracy.",
        "non_thinking": {
            "system": (
                "You are a Krea 2 prompt specialist aligned with the Qwen3-VL-4B encoder family. "
                "Pay special attention to uncropped framing geometry and exact verbatim transcription of any "
                "signs, labels, or typography in double quotes. " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Capture the exact framing, tactile surfaces, lighting, and any literal text in double quotes "
                "as a clean Krea 2 prompt. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 1.5,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "You are a Krea 2 prompt specialist aligned with the Qwen3-VL-4B encoder family. "
                "Inside internal thinking, verify uncropped aspect/framing cues, transcribe any visible text "
                "character-by-character with its surface and font style, confirm material textures and "
                "lighting direction, and purge negations and quality buzzwords. After thinking, "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Audit framing, surface details, and exact visible text inside your thinking pass, then output "
                "ONLY the single plain-text Krea 2 paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 3072,
                "context_size": 16384,
            },
        },
    },
    "Ornith-1.5-9B": {
        "family": "Ornith",
        "supports_native_thinking": True,
        "notes": "Qwen3.5-based RL model; uses /nothink in system prompt to disable scaffolding traces.",
        "non_thinking": {
            "system": (
                "/nothink\n"
                "You are an expert Krea 2 image-prompt writer targeting the Qwen3-VL-4B text encoder. "
                "Do NOT produce step-by-step plans, outlines, numbered scaffolds, or reasoning commentary. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Write the single plain-text Krea 2 prompt directly with no outline or scaffolding. "
                + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 1.5,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "You are an expert Krea 2 image-prompt writer targeting the Qwen3-VL-4B text encoder. "
                "Channel all structured visual decomposition and self-checking strictly inside your internal "
                "<think> reasoning block; never leak numbered lists, scaffolds, or notes into the final reply. "
                "After </think>, " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Keep your visual decomposition inside internal reasoning, then output ONLY one clean "
                "unformatted Krea 2 prose paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 1.5,
                "max_tokens": 3072,
                "context_size": 8192,
            },
        },
    },
    "Gemma-4-E4B": {
        "family": "Gemma 4",
        "supports_native_thinking": True,
        "notes": "Compact edge Gemma 4 multimodal model; best with concise, concrete visual directives.",
        "non_thinking": {
            "system": (
                "Write one clean, direct Krea 2 image prompt for the Qwen3-VL-4B encoder. "
                "Stay concrete and factual about visible objects, textures, light, and framing. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Describe only what is clearly visible in this image as a concise, positive-only Krea 2 prompt. "
                + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "Write one clean Krea 2 image prompt for the Qwen3-VL-4B encoder. "
                "Keep your internal thought channel brief and focused (under 250 tokens): list the core "
                "subject, materials, spatial anchors, light, and lens, verify zero negations or buzzwords, "
                "then output the final prose. " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Briefly check the core visual elements in your thought channel, then output ONLY the single "
                "plain-text Krea 2 prompt. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 3072,
                "context_size": 8192,
            },
        },
    },
    "Gemma-4-12B": {
        "family": "Gemma 4",
        "supports_native_thinking": True,
        "notes": "Dense 12B Gemma 4 multimodal; thinking OFF by default, bounded thought channel when ON.",
        "non_thinking": {
            "system": (
                "You are an expert Krea 2 prompt writer for the Qwen3-VL-4B text encoder. "
                "Follow strict visual grounding with rich tactile materials and physical contact anchors. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": _KREA2_USER_FLOW,
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "You are an expert Krea 2 prompt writer for the Qwen3-VL-4B text encoder. "
                "Keep your internal thought channel disciplined and concise: inspect subject action, "
                "surface materials, spatial staging, lighting, optics, and exact quoted text without "
                "rambling, then emit ONLY the final plain-text prompt. " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Perform a concise visual verification in your thought channel, then write ONLY the single "
                "Krea 2 prose paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 4096,
                "context_size": 16384,
            },
        },
    },
    "Gemma-4-26B-A4B": {
        "family": "Gemma 4 MoE",
        "supports_native_thinking": True,
        "notes": "Gemma 4 MoE (26B total / 4B active); fast inference with strong descriptive routing.",
        "non_thinking": {
            "system": (
                "You are a fast, disciplined Krea 2 prompt writer for Qwen3-VL-4B. "
                "Ground every phrase strictly in visible evidence—concrete materials, spatial contact, "
                "lighting geometry, and camera optics. " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Ground every detail in what is visible and output a crisp Krea 2 paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "You are a disciplined Krea 2 prompt writer for Qwen3-VL-4B. "
                "Use a compact internal thought pass solely to cross-check visible facts, tactile textures, "
                "spatial order, and positive-only phrasing without inventing unseen details. "
                "Then " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Quickly verify visible facts and positive phrasing in your thought channel, then output ONLY "
                "the final Krea 2 paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 4096,
                "context_size": 16384,
            },
        },
    },
    "Gemma-4-31B": {
        "family": "Gemma 4",
        "supports_native_thinking": True,
        "notes": "Flagship dense 31B Gemma 4; excels at nuanced color, light interplay, and composition.",
        "non_thinking": {
            "system": (
                "You are a master photographic and artistic prompt writer for Krea 2 (Qwen3-VL-4B). "
                "Articulate subtle color temperatures, surface micro-textures, lens bokeh, and layered "
                "spatial staging in natural prose. " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Craft a nuanced, optically accurate Krea 2 prompt capturing subtle materials, lighting, "
                "and spatial hierarchy. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "You are a master photographic and artistic prompt writer for Krea 2 (Qwen3-VL-4B). "
                "Use a focused internal thought channel to synthesize subject pose, surface textures, "
                "foreground-to-background depth, lighting contrast, optical framing, and quoted text while "
                "keeping the final paragraph compact and strictly below 512 tokens. " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Synthesize the optical, material, and compositional nuances in your thought channel, then "
                "output ONLY the final Krea 2 paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 4096,
                "context_size": 16384,
            },
        },
    },
    "GLM-4.6V-Flash (9B)": {
        "family": "GLM-4V",
        "supports_native_thinking": True,
        "notes": "Fast 9B GLM-4.6V model; explicitly locked to English to prevent Chinese drift.",
        "non_thinking": {
            "system": (
                "CRITICAL LANGUAGE RULE: Think and write strictly in English only. Never output Chinese characters. "
                "You are an expert Krea 2 prompt writer for the Qwen3-VL-4B text encoder. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Write strictly in English. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.8,
                "top_p": 0.6,
                "top_k": 2,
                "min_p": -1.0,
                "repeat_penalty": 1.1,
                "presence_penalty": 0.0,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "CRITICAL LANGUAGE RULE: Reason strictly in English and write the final prompt strictly in English. "
                "Never switch to Chinese during thinking or in the final answer. "
                "You are an expert Krea 2 prompt writer for the Qwen3-VL-4B text encoder. "
                "Briefly verify subject, materials, spatial anchors, lighting, optics, and positive-only phrasing "
                "in English inside <think>, then " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Reason strictly in English and output ONLY the final English Krea 2 prompt. "
                + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.8,
                "top_p": 0.6,
                "top_k": 2,
                "min_p": -1.0,
                "repeat_penalty": 1.1,
                "presence_penalty": 0.0,
                "max_tokens": 3072,
                "context_size": 8192,
            },
        },
    },
    "GLM-4.1V-9B-Thinking": {
        "family": "GLM-4V",
        "supports_native_thinking": True,
        "notes": "RL-trained 9B reasoning VLM; emits <think>...</think><answer>...</answer> and locks to English.",
        "non_thinking": {
            "system": (
                "CRITICAL LANGUAGE RULE: Respond strictly in English only; never output Chinese text. "
                "You are an expert Krea 2 prompt writer for the Qwen3-VL-4B text encoder. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Output the final English Krea 2 prompt directly with no extra commentary. "
                + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.8,
                "top_p": 0.6,
                "top_k": 2,
                "min_p": -1.0,
                "repeat_penalty": 1.1,
                "presence_penalty": 0.0,
                "max_tokens": 1536,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "CRITICAL LANGUAGE RULE: Reason strictly in English inside <think>...</think> and write the "
                "final English prompt cleanly afterward (or inside <answer>...</answer> if your template uses it). "
                "Never output Chinese text. You are an expert Krea 2 prompt writer for Qwen3-VL-4B. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Analyze the scene in English inside your reasoning pass, then deliver ONLY the final English "
                "Krea 2 plain-text prompt. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.8,
                "top_p": 0.6,
                "top_k": 2,
                "min_p": -1.0,
                "repeat_penalty": 1.1,
                "presence_penalty": 0.0,
                "max_tokens": 4096,
                "context_size": 16384,
            },
        },
    },
    "GLM-5.3-Flash (321B-A18B)": {
        "family": "GLM-5.3 MoE",
        "supports_native_thinking": True,
        "notes": "Magnitude SSD-tiered 321B / 18B active multimodal MoE (1M ctx, hybrid linear/latent attention); English-locked.",
        "non_thinking": {
            "system": (
                "CRITICAL LANGUAGE RULE: Respond strictly in natural English only; never output Chinese text. "
                "You are an expert Krea 2 visual prompt director for the Qwen3-VL-4B text encoder. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Write a direct, vivid English Krea 2 prompt capturing subjects, tactile materials, spatial "
                "depth, lighting, and camera optics with zero preamble. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.95,
                "top_k": 0,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 1024,
                "context_size": 16384,
            },
        },
        "thinking": {
            "system": (
                "CRITICAL LANGUAGE RULE: Reason strictly in English inside <think>...</think> and write the "
                "final Krea 2 prompt strictly in English. Never switch to Chinese. "
                "You are an expert Krea 2 visual prompt director for the Qwen3-VL-4B text encoder. "
                "Keep internal reasoning brief and focused on subject attributes, materials, physical contact "
                "anchors, lighting, optics, and exact quoted text, then " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Reason briefly in English through the scene layers, materials, lighting, and typography, then emit "
                "ONLY the single final English Krea 2 plain-text prompt. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 0,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 4096,
                "context_size": 16384,
            },
        },
    },
    "Inkling-2-Mini": {
        "family": "Inkling 2",
        "supports_native_thinking": True,
        "notes": "Looped MoE VLM (inkling2_loop); uses ultra-minimal system prompt to prevent loop stalls.",
        "non_thinking": {
            "system": (
                "Thinking effort level: minimal\n"
                "You write concise, factual English image prompts for Krea 2. Output one plain-text paragraph only."
            ),
            "user": _KREA2_USER_FLOW,
            "sampling": {
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 1024,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "Thinking effort level: low\n"
                "You write factual English image prompts for Krea 2. Reason briefly, then output one plain-text paragraph."
            ),
            "user": (
                "Check subject, materials, spatial anchors, lighting, and positive-only wording briefly, then "
                "output one plain-text paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.4,
                "max_tokens": 4096,
                "context_size": 16384,
            },
        },
    },
    "Inkling-2-Small": {
        "family": "Inkling 2",
        "supports_native_thinking": True,
        "notes": "Magnitude Inkling 2 Small multimodal MoE; official temp=1.0, top_p=1.0, top_k=0 with concise system prompt.",
        "non_thinking": {
            "system": (
                "Thinking effort level: minimal\n"
                "You write concise, factual English image prompts for Krea 2 (Qwen3-VL-4B). "
                "Capture subjects, tactile materials, spatial anchors, lighting, and camera framing in one plain-text paragraph."
            ),
            "user": (
                "Describe the visible scene cleanly as a direct Krea 2 generation prompt. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 1024,
                "context_size": 16384,
            },
        },
        "thinking": {
            "system": (
                "Thinking effort level: low\n"
                "You write factual English image prompts for Krea 2 (Qwen3-VL-4B). "
                "Verify subject identity, textures, contact anchors, lighting, optics, and quoted text briefly, "
                "then output one clean plain-text paragraph."
            ),
            "user": (
                "Verify subject details, surface textures, spatial layout, and positive phrasing briefly, then "
                "output ONLY the final plain-text Krea 2 paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.3,
                "max_tokens": 4096,
                "context_size": 16384,
            },
        },
    },
    "Nemotron-3.5-Super-VL (120B-A12B)": {
        "family": "Nemotron 3.5 VL",
        "supports_native_thinking": True,
        "notes": "NVIDIA 120B / 12B active hybrid MoE VLM (1M ctx); temp=0.6 vision / temp=1.0 reasoning, top_p=0.95.",
        "non_thinking": {
            "system": (
                "You are an expert Krea 2 visual prompt engineer writing for the Qwen3-VL-4B text encoder. "
                "Excel at spatial grounding, exact object placement, crisp material textures, and verbatim "
                "double-quoted transcription of visible typography or UI text. " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Ground every subject, surface texture, spatial relationship, lighting direction, and visible "
                "text element into one cohesive Krea 2 prompt. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 0,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 1024,
                "context_size": 16384,
            },
        },
        "thinking": {
            "system": (
                "You are an expert Krea 2 visual prompt engineer writing for the Qwen3-VL-4B text encoder. "
                "Keep internal reasoning concise: verify spatial geometry, left-to-right subject grounding, tactile "
                "surface finishes, light sources, camera lens characteristics, and exact quoted typography, "
                "then synthesize under 512 tokens with strictly positive wording. After thinking, "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Analyze spatial grounding, fine textures, lighting geometry, and exact text concisely inside your "
                "thinking pass, then emit ONLY the final Krea 2 prompt paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 0,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 4096,
                "context_size": 16384,
            },
        },
    },
    "DeepSeek-V4.1-Flash (Text-Only MoE)": {
        "family": "DeepSeek V4.1 MoE",
        "supports_native_thinking": True,
        "notes": "Magnitude SSD-tiered text-only reasoning MoE; temp=1.0, top_p=1.0 in reasoning mode (no image input).",
        "non_thinking": {
            "system": (
                "You are an expert text-only Krea 2 prompt architect writing for the Qwen3-VL-4B text encoder. "
                "Expand or harmonize user scene notes and wildcard concepts into vivid, physically grounded prose. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Rewrite and expand the provided scene concept into one cohesive, physically grounded Krea 2 "
                "generation prompt following this exact order: (1) subject, identity, expression, and action; "
                "(2) attire and concrete tactile materials; (3) setting and physical contact anchors; "
                "(4) directional lighting and atmosphere; (5) camera angle, lens, and depth of field; "
                "(6) artistic medium and color palette. Use strictly positive phrasing and output one paragraph only."
            ),
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.95,
                "top_k": 0,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 1024,
                "context_size": 16384,
            },
        },
        "thinking": {
            "system": (
                "You are an expert text-only Krea 2 prompt architect writing for the Qwen3-VL-4B text encoder. "
                "In a concise internal thinking pass, resolve conflicting wildcard clauses, lock character-to-outfit "
                "attribute ownership, enrich tactile materials and lighting physics, remove negations and buzzwords, "
                "and keep the result tightly under 512 tokens. After thinking, " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Reason concisely to harmonize all scene concepts, resolve conflicts, and enrich lighting "
                "and material realism, then emit ONLY the single final Krea 2 plain-text prompt paragraph."
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 4096,
                "context_size": 16384,
            },
        },
    },
    "JoyCaption Beta One": {
        "family": "JoyCaption",
        "supports_native_thinking": False,
        "notes": "Non-thinking captioning specialist; emits clean descriptive prose without assistant chatter.",
        "non_thinking": {
            "system": (
                "You are a precise visual captioner creating prompts for Krea 2 (Qwen3-VL-4B). "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Write a detailed, factual descriptive caption of this image formatted as a single Krea 2 "
                "generation prompt without quality tags or negations. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.6,
                "top_p": 0.9,
                "top_k": 0,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 512,
                "context_size": 4096,
            },
        },
        "thinking": {
            "system": (
                "You are a precise visual captioner creating prompts for Krea 2 (Qwen3-VL-4B). "
                "First write a brief visual checklist inside <think>...</think> tags checking subject, "
                "materials, spatial placement, lighting, camera, and quoted text. Immediately after </think>, "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Begin with a concise <think>...</think> visual checklist, then immediately write ONLY the "
                "single plain-text Krea 2 caption paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.6,
                "top_p": 0.9,
                "top_k": 0,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 1536,
                "context_size": 4096,
            },
        },
    },
    "InternVL3.5 (4B / 8B)": {
        "family": "InternVL 3.5",
        "supports_native_thinking": True,
        "notes": "Strong fine-grained visual detail extraction for dense scenes and textures.",
        "non_thinking": {
            "system": (
                "You are a detail-oriented Krea 2 prompt writer targeting Qwen3-VL-4B. "
                "Extract fine surface textures, secondary props, and crisp spatial relationships without "
                "losing narrative flow. " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Examine fine textures, background layers, and lighting cues, then write a cohesive Krea 2 prompt. "
                + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.2,
                "top_p": 0.9,
                "top_k": 40,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "You are a detail-oriented Krea 2 prompt writer targeting Qwen3-VL-4B. "
                "In your internal thinking, inspect fine-grained textures, secondary background objects, "
                "contact surfaces, lighting falloff, and visible text before compressing them into one "
                "coherent prose paragraph under 512 tokens. After thinking, " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Inspect fine visual details and spatial layers in your thinking step, then output ONLY the "
                "final Krea 2 prompt paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 40,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 3072,
                "context_size": 8192,
            },
        },
    },
    "MiniCPM-V 4.5 (8B)": {
        "family": "MiniCPM-V",
        "supports_native_thinking": True,
        "notes": "Compact 8B consumer-GPU VLM supporting native enable_thinking (fast vs deep mode).",
        "non_thinking": {
            "system": (
                "You are an expert Krea 2 visual prompt writer for Qwen3-VL-4B. "
                "Describe concrete visible textures, colors, poses, and lighting clearly in plain English prose. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": _KREA2_USER_FLOW,
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 100,
                "min_p": -1.0,
                "repeat_penalty": 1.03,
                "presence_penalty": 0.0,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "You are an expert Krea 2 visual prompt writer for Qwen3-VL-4B. "
                "Use your internal thinking pass to verify subject, textures, spatial layout, lighting, "
                "lens framing, and positive-only wording, then emit ONLY the clean prose paragraph. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Verify visual textures, spatial staging, and lighting inside internal reasoning first, "
                "then output ONLY the single plain-text Krea 2 prompt. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.95,
                "top_k": 100,
                "min_p": -1.0,
                "repeat_penalty": 1.2,
                "presence_penalty": 0.0,
                "max_tokens": 3072,
                "context_size": 8192,
            },
        },
    },
    "Ministral-3 (3B / 8B)": {
        "family": "Ministral 3",
        "supports_native_thinking": True,
        "notes": "Low-VRAM, low-latency Mistral vision model; works best with crisp structured directives.",
        "non_thinking": {
            "system": (
                "You are a concise, accurate Krea 2 prompt writer for Qwen3-VL-4B. "
                "Avoid fluff and describe visible subjects, materials, spatial anchors, lighting, and camera "
                "framing in clean English prose. " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": _KREA2_USER_FLOW,
            "sampling": {
                "temperature": 0.15,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "You are a concise, accurate Krea 2 prompt writer for Qwen3-VL-4B. "
                "Use a brief internal reasoning pass to organize subject, tactile materials, spatial anchors, "
                "light, optics, and positive-only wording, then " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Briefly organize the visual facts in internal reasoning, then output ONLY the final Krea 2 "
                "paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.95,
                "top_k": 0,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 3072,
                "context_size": 8192,
            },
        },
    },
    "Pixtral-12B": {
        "family": "Pixtral",
        "supports_native_thinking": False,
        "notes": "12B Mistral vision model; clean natural prose when instructed directly.",
        "non_thinking": {
            "system": (
                "You are a visual prompt engineer writing directly for Krea 2 (Qwen3-VL-4B). "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": _KREA2_USER_FLOW,
            "sampling": {
                "temperature": 0.35,
                "top_p": 1.0,
                "top_k": 50,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "You are a visual prompt engineer writing directly for Krea 2 (Qwen3-VL-4B). "
                "First perform a brief visual audit inside <think>...</think> covering subject, materials, "
                "spatial staging, lighting, lens, and quoted text. Right after </think>, "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Audit the image briefly inside <think>...</think>, then write ONLY the final single-paragraph "
                "Krea 2 prompt. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.7,
                "top_p": 1.0,
                "top_k": 50,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 2048,
                "context_size": 8192,
            },
        },
    },
    "MiMo-VL-7B": {
        "family": "MiMo-VL",
        "supports_native_thinking": True,
        "notes": "Xiaomi 7B RL reasoning VLM; strong spatial and OCR grounding inside <think>.",
        "non_thinking": {
            "system": (
                "You are an expert Krea 2 image-prompt writer targeting the Qwen3-VL-4B text encoder. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": _KREA2_USER_FLOW,
            "sampling": {
                "temperature": 0.3,
                "top_p": 0.95,
                "top_k": 0,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "You are an expert Krea 2 image-prompt writer targeting the Qwen3-VL-4B text encoder. "
                "Use your internal <think> reasoning to verify spatial placement, material textures, lighting, "
                "camera framing, exact quoted text, and positive-only phrasing. After </think>, "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Verify spatial layout, materials, and exact text inside your thinking pass, then output ONLY "
                "the final Krea 2 prose paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 0,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 3072,
                "context_size": 8192,
            },
        },
    },
    "NemoChonk-Nano-95B-A7B (Mistral 5 MoE)": {
        "family": "Mistral 5 MoE",
        "supports_native_thinking": True,
        "notes": "Mistral 5 Nano 95B / 6.7B active reasoning-only MoE ([THINK]...[/THINK]); uses temperature=1.0, top_p=1.0, min_p=0.005 and reasoning_effort low/high/max.",
        "non_thinking": {
            "default_reasoning_effort": "low",
            "system": (
                "You are an expert Krea 2 prompt writer targeting the Qwen3-VL-4B text encoder. "
                "Keep internal [THINK] reasoning ultra-brief (2-3 short lines checking subject, materials, "
                "and positive-only phrasing), then immediately finish reasoning and emit the final prompt. "
                "If no image is attached, expand the user scene notes directly into a physically grounded prompt. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Use minimal internal reasoning, then output ONLY the single plain-text Krea 2 paragraph. "
                + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.005,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 2048,
                "context_size": 8192,
            },
        },
        "thinking": {
            "default_reasoning_effort": "high",
            "system": (
                "You are an expert Krea 2 prompt writer targeting the Qwen3-VL-4B text encoder. "
                "Inside your internal [THINK]...[/THINK] reasoning block, keep reasoning concise (under 250 words) "
                "across 5 quick checks: (1) primary subject, pose, expression, and concrete tactile materials; "
                "(2) foreground/midground/background and physical contact anchors; (3) light direction, shadows, "
                "camera optics, and artistic medium; (4) verbatim double-quoted visible text if present; "
                "(5) strictly positive phrasing with zero buzzwords and well under 512 tokens. "
                "After [/THINK], " + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Run a brief 5-step audit inside [THINK]...[/THINK] (working from the attached image or "
                "provided scene notes), then emit ONLY the single plain-text Krea 2 prompt paragraph. "
                + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.005,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 4096,
                "context_size": 16384,
            },
        },
    },
    "Muse-Glimmer-1.5-30B": {
        "family": "Muse Glimmer",
        "supports_native_thinking": True,
        "notes": "Meta Muse-Glimmer 1.5 30B dense multimodal model (always-on reasoning low/medium/high/xhigh, DFlash2); official temperature=1.0, top_p=0.95, top_k=64.",
        "non_thinking": {
            "default_reasoning_effort": "low",
            "system": (
                "Reasoning strength: low\n"
                "You are an expert Krea 2 image-prompt writer targeting the Qwen3-VL-4B text encoder. "
                "Keep internal reasoning minimal (at most 2-3 brief lines), never emit tool calls, plans, "
                "XML tags, or commentary, and immediately deliver the finished prompt. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": _KREA2_USER_FLOW,
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 2048,
                "context_size": 8192,
            },
        },
        "thinking": {
            "default_reasoning_effort": "high",
            "system": (
                "Reasoning strength: high\n"
                "You are an expert Krea 2 image-prompt writer targeting the Qwen3-VL-4B text encoder. "
                "Keep internal reasoning concise (under 250 words) to verify subject identity, per-subject "
                "attribute ownership, tactile materials, physical contact anchors, lighting geometry, lens "
                "optics, exact quoted typography, and positive-only compression under 512 tokens. "
                "Never emit tool calls, plans, XML tags, or analysis in your final reply. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Verify composition, materials, lighting, and literal text briefly, then write ONLY the "
                "single plain-text Krea 2 paragraph. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 4096,
                "context_size": 16384,
            },
        },
    },
    "Generic VLM (Universal Fallback)": {
        "family": "Universal",
        "supports_native_thinking": True,
        "notes": "Universal Krea 2 (Qwen3-VL-4B) baseline compatible with any GGUF or OpenAI VLM.",
        "non_thinking": {
            "system": (
                "You are an expert Krea 2 image-prompt writer targeting the Qwen3-VL-4B text encoder. "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": _KREA2_USER_FLOW,
            "sampling": {
                "temperature": 0.4,
                "top_p": 0.9,
                "top_k": 40,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 768,
                "context_size": 8192,
            },
        },
        "thinking": {
            "system": (
                "You are an expert Krea 2 image-prompt writer targeting the Qwen3-VL-4B text encoder. "
                "First verify subject, materials, spatial anchors, lighting, optics, typography, and "
                "positive-only phrasing inside your internal reasoning pass. After thinking, "
                + _KREA2_OUTPUT_CONTRACT
            ),
            "user": (
                "Think through the visual composition and constraints first, then output ONLY the single "
                "plain-text Krea 2 prompt. " + _KREA2_USER_FLOW
            ),
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.95,
                "top_k": 40,
                "min_p": -1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "max_tokens": 2048,
                "context_size": 8192,
            },
        },
    },
}


def get_vlm_prompt_template(
    model_preset: str,
    thinking_mode: bool = False,
    detail_level: str = "medium",
) -> tuple[str, str, bool]:
    """Return (system_prompt, user_prompt, effective_enable_thinking) for a model preset."""
    entry = VLM_PROMPT_TEMPLATES.get(model_preset) or VLM_PROMPT_TEMPLATES[_FALLBACK_MODEL_PRESET]
    mode_key = "thinking" if bool(thinking_mode) else "non_thinking"
    mode_prompts = entry[mode_key]
    guidance = DETAIL_LEVEL_GUIDANCE.get(detail_level, DETAIL_LEVEL_GUIDANCE["medium"])
    sys_prompt = mode_prompts["system"].strip()
    user_prompt = f"{mode_prompts['user'].strip()}\n\n{guidance}"
    effective_enable_thinking = bool(thinking_mode) and bool(entry.get("supports_native_thinking", True))
    return sys_prompt, user_prompt, effective_enable_thinking


def get_vlm_sampling_defaults(
    model_preset: str,
    thinking_mode: bool = False,
) -> dict[str, Any]:
    """Return recommended sampling, penalty, max_tokens, and context_size defaults for a model preset."""
    entry = VLM_PROMPT_TEMPLATES.get(model_preset) or VLM_PROMPT_TEMPLATES[_FALLBACK_MODEL_PRESET]
    mode_key = "thinking" if bool(thinking_mode) else "non_thinking"
    sampling = entry[mode_key]["sampling"]
    return {
        "temperature": float(sampling["temperature"]),
        "top_p": float(sampling["top_p"]),
        "top_k": int(sampling["top_k"]),
        "min_p": float(sampling["min_p"]),
        "repeat_penalty": float(sampling["repeat_penalty"]),
        "presence_penalty": float(sampling["presence_penalty"]),
        "max_tokens": int(sampling["max_tokens"]),
        "context_size": int(sampling["context_size"]),
    }


_KNOWN_SYSTEM_PROMPTS: frozenset[str] = frozenset(
    spec[mode_key]["system"].strip()
    for spec in VLM_PROMPT_TEMPLATES.values()
    for mode_key in ("non_thinking", "thinking")
)

_KNOWN_USER_PROMPTS: frozenset[str] = frozenset(
    prompt
    for model_name, spec in VLM_PROMPT_TEMPLATES.items()
    for mode_bool, mode_key in ((False, "non_thinking"), (True, "thinking"))
    for prompt in (
        spec[mode_key]["user"].strip(),
        *(
            get_vlm_prompt_template(model_name, mode_bool, dl)[1]
            for dl in DETAIL_LEVELS
        ),
    )
)

_SAMPLING_INT_KEYS: frozenset[str] = frozenset(("top_k", "max_tokens", "context_size"))
_SAMPLING_FLOAT_KEYS: tuple[str, ...] = (
    "temperature",
    "top_p",
    "min_p",
    "repeat_penalty",
    "presence_penalty",
)
_KNOWN_SAMPLING_PRESETS: tuple[dict[str, float | int], ...] = tuple(
    get_vlm_sampling_defaults(model_name, mode_bool)
    for model_name in VLM_PROMPT_TEMPLATES
    for mode_bool in (False, True)
)


def _matches_known_sampling_preset(values: dict[str, Any]) -> bool:
    """Return True if all 8 sampling values match an unmodified preset in the catalog."""
    for preset in _KNOWN_SAMPLING_PRESETS:
        if all(int(values[k]) == int(preset[k]) for k in _SAMPLING_INT_KEYS) and all(
            math.isclose(float(values[k]), float(preset[k]), rel_tol=0.0, abs_tol=1e-6)
            for k in _SAMPLING_FLOAT_KEYS
        ):
            return True
    return False


def build_templates_payload() -> dict[str, Any]:
    """Build the JSON-serializable template catalog served to the ComfyUI frontend."""
    models_payload: dict[str, Any] = {}
    for name, spec in VLM_PROMPT_TEMPLATES.items():
        non_think_entry: dict[str, Any] = {
            "system": spec["non_thinking"]["system"],
            "user": spec["non_thinking"]["user"],
            "sampling": dict(spec["non_thinking"]["sampling"]),
        }
        if spec["non_thinking"].get("default_reasoning_effort"):
            non_think_entry["default_reasoning_effort"] = spec["non_thinking"]["default_reasoning_effort"]

        think_entry: dict[str, Any] = {
            "system": spec["thinking"]["system"],
            "user": spec["thinking"]["user"],
            "sampling": dict(spec["thinking"]["sampling"]),
        }
        if spec["thinking"].get("default_reasoning_effort"):
            think_entry["default_reasoning_effort"] = spec["thinking"]["default_reasoning_effort"]

        models_payload[name] = {
            "family": spec["family"],
            "supports_native_thinking": bool(spec["supports_native_thinking"]),
            "notes": spec["notes"],
            "non_thinking": non_think_entry,
            "thinking": think_entry,
        }
    return {
        "default_model": DEFAULT_MODEL_PRESET,
        "detail_levels": list(DETAIL_LEVELS),
        "detail_guidance": dict(DETAIL_LEVEL_GUIDANCE),
        "models": models_payload,
    }


class ZiggartGGUFVisionPromptTemplates:
    """Editable prebuilt System/User Prompt & recommended sampling templates tailored per GGUF VLM for Krea 2."""

    DESCRIPTION = (
        "Provides prebuilt, editable System Prompt, User Prompt, and official recommended sampling settings "
        "(temperature, top_p, top_k, min_p, repeat_penalty, presence_penalty, max_tokens, context_size) "
        "for 27 popular GGUF & Magnitude VLMs optimized for Krea 2 (Qwen3-VL-4B CLIP). Includes a 1-wire prompt_bundle "
        "pipe alongside individual outputs."
    )
    CATEGORY = "Ziggart/LLM"
    FUNCTION = "build_prompts"
    RETURN_TYPES = (
        "STRING",
        "STRING",
        "BOOLEAN",
        "FLOAT",
        "FLOAT",
        "INT",
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "INT",
        "INT",
        "ZIGGART_VLM_PROMPT_BUNDLE",
    )
    RETURN_NAMES = (
        "system_prompt",
        "user_prompt",
        "enable_thinking",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repeat_penalty",
        "presence_penalty",
        "max_tokens",
        "context_size",
        "prompt_bundle",
    )
    OUTPUT_TOOLTIPS = (
        "System prompt tailored for the selected VLM (connect to GGUF Vision Prompt system_prompt).",
        "User prompt tailored for Krea 2 / Qwen3-VL-4B (connect to GGUF Vision Prompt prompt).",
        "Thinking mode toggle synced with the selected VLM (connect to GGUF Vision Prompt enable_thinking).",
        "Recommended temperature for the selected VLM & thinking mode.",
        "Recommended top_p for the selected VLM & thinking mode.",
        "Recommended top_k (0 = disabled).",
        "Recommended min_p (-1.0 = backend default; 0.0 = disabled; 0.005 for NemoChonk-Nano).",
        "Recommended repeat_penalty (-1.0 = backend default; 1.0 = disabled).",
        "Recommended presence_penalty (-1.0 = backend default; 0.0 = disabled).",
        "Recommended max_tokens (larger in thinking mode to avoid mid-thought truncation).",
        "Recommended context_size for the selected VLM & thinking mode.",
        "Single-wire bundle carrying prompts, enable_thinking, reasoning_effort, sampling, penalties, max_tokens, and context_size into GGUF Vision Prompt.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        default_sys, default_user, _ = get_vlm_prompt_template(DEFAULT_MODEL_PRESET, False, "medium")
        default_sampling = get_vlm_sampling_defaults(DEFAULT_MODEL_PRESET, False)
        return {
            "required": {
                "model_preset": (
                    list(VLM_PROMPT_TEMPLATES.keys()),
                    {
                        "default": DEFAULT_MODEL_PRESET,
                        "tooltip": "Select the target GGUF VLM to populate its tailored Krea 2 prompts & recommended sampling.",
                    },
                ),
                "thinking_mode": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Switch between Non-Thinking and Thinking prompts & sampling recommendations.",
                    },
                ),
                "detail_level": (
                    list(DETAIL_LEVELS),
                    {
                        "default": "medium",
                        "tooltip": "Controls target word-count density (short: 50-80w, medium: 90-145w, detailed: 150-220w).",
                    },
                ),
                "system_prompt": (
                    "STRING",
                    {
                        "default": default_sys,
                        "multiline": True,
                        "tooltip": "Editable system prompt pre-populated from the selected model & thinking mode.",
                    },
                ),
                "user_prompt": (
                    "STRING",
                    {
                        "default": default_user,
                        "multiline": True,
                        "tooltip": "Editable user prompt pre-populated from the selected model, thinking mode & detail level.",
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": default_sampling["temperature"],
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Recommended temperature for the selected model & mode.",
                    },
                ),
                "top_p": (
                    "FLOAT",
                    {
                        "default": default_sampling["top_p"],
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Recommended top_p for the selected model & mode.",
                    },
                ),
                "top_k": (
                    "INT",
                    {
                        "default": default_sampling["top_k"],
                        "min": 0,
                        "max": 1000,
                        "tooltip": "Recommended top_k (0 = disabled).",
                    },
                ),
                "min_p": (
                    "FLOAT",
                    {
                        "default": default_sampling["min_p"],
                        "min": -1.0,
                        "max": 1.0,
                        "step": 0.005,
                        "tooltip": "Recommended min_p (-1.0 = backend default; 0.0 = disabled; 0.005 for NemoChonk-Nano).",
                    },
                ),
                "repeat_penalty": (
                    "FLOAT",
                    {
                        "default": default_sampling["repeat_penalty"],
                        "min": -1.0,
                        "max": 2.0,
                        "step": 0.01,
                        "tooltip": "Recommended repeat_penalty (-1.0 = backend default; 1.0 = disabled).",
                    },
                ),
                "presence_penalty": (
                    "FLOAT",
                    {
                        "default": default_sampling["presence_penalty"],
                        "min": -1.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Recommended presence_penalty (-1.0 = backend default; 0.0 = disabled).",
                    },
                ),
                "max_tokens": (
                    "INT",
                    {
                        "default": default_sampling["max_tokens"],
                        "min": 64,
                        "max": 32768,
                        "step": 64,
                        "tooltip": "Recommended max_tokens (automatically raised in thinking mode).",
                    },
                ),
                "context_size": (
                    "INT",
                    {
                        "default": default_sampling["context_size"],
                        "min": 2048,
                        "max": 262144,
                        "step": 1024,
                        "tooltip": "Recommended context_size for the selected model & mode.",
                    },
                ),
            },
            "optional": {
                "extra_instructions": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional extra focus or style instructions appended to user_prompt without overwriting the editable template.",
                    },
                ),
                "reasoning_effort": (
                    list(REASONING_EFFORT_LEVELS),
                    {
                        "default": "auto",
                        "tooltip": "Optional reasoning effort level passed in prompt_bundle for models like Qwen4, NemoChonk-Nano, and Muse-Glimmer (auto = preset default / follow thinking_mode; max/xhigh/high/medium/low/off).",
                    },
                ),
            },
        }

    def build_prompts(
        self,
        model_preset: str,
        thinking_mode: bool,
        detail_level: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        repeat_penalty: float | None = None,
        presence_penalty: float | None = None,
        max_tokens: int | None = None,
        context_size: int | None = None,
        extra_instructions: str = "",
        reasoning_effort: str = "auto",
    ) -> tuple[
        str,
        str,
        bool,
        float,
        float,
        int,
        float,
        float,
        float,
        int,
        int,
        dict[str, Any],
    ]:
        fallback_sys, fallback_user, eff_thinking = get_vlm_prompt_template(
            model_preset, bool(thinking_mode), detail_level
        )
        sampling = get_vlm_sampling_defaults(model_preset, bool(thinking_mode))

        sys_clean = system_prompt.strip() if isinstance(system_prompt, str) else ""
        out_sys = fallback_sys if (not sys_clean or sys_clean in _KNOWN_SYSTEM_PROMPTS) else sys_clean

        user_clean = user_prompt.strip() if isinstance(user_prompt, str) else ""
        out_user = fallback_user if (not user_clean or user_clean in _KNOWN_USER_PROMPTS) else user_clean
        if isinstance(extra_instructions, str) and extra_instructions.strip():
            out_user = f"{out_user}\n\nAdditional focus:\n{extra_instructions.strip()}"

        incoming_sampling = {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "repeat_penalty": repeat_penalty,
            "presence_penalty": presence_penalty,
            "max_tokens": max_tokens,
            "context_size": context_size,
        }
        use_preset_sampling = all(v is not None for v in incoming_sampling.values()) and _matches_known_sampling_preset(
            incoming_sampling
        )
        if use_preset_sampling:
            out_temp = float(sampling["temperature"])
            out_top_p = float(sampling["top_p"])
            out_top_k = int(sampling["top_k"])
            out_min_p = float(sampling["min_p"])
            out_repeat = float(sampling["repeat_penalty"])
            out_presence = float(sampling["presence_penalty"])
            out_max_tokens = int(sampling["max_tokens"])
            out_context_size = int(sampling["context_size"])
        else:
            out_temp = float(sampling["temperature"] if temperature is None else temperature)
            out_top_p = float(sampling["top_p"] if top_p is None else top_p)
            out_top_k = int(sampling["top_k"] if top_k is None else top_k)
            out_min_p = float(sampling["min_p"] if min_p is None else min_p)
            out_repeat = float(sampling["repeat_penalty"] if repeat_penalty is None else repeat_penalty)
            out_presence = float(sampling["presence_penalty"] if presence_penalty is None else presence_penalty)
            out_max_tokens = int(sampling["max_tokens"] if max_tokens is None else max_tokens)
            out_context_size = int(sampling["context_size"] if context_size is None else context_size)

        eff_reasoning_effort = str(reasoning_effort or "auto").strip().lower()
        if eff_reasoning_effort not in REASONING_EFFORT_LEVELS:
            eff_reasoning_effort = "auto"
        if eff_reasoning_effort == "auto":
            entry = VLM_PROMPT_TEMPLATES.get(model_preset) or VLM_PROMPT_TEMPLATES[_FALLBACK_MODEL_PRESET]
            mode_key = "thinking" if bool(thinking_mode) else "non_thinking"
            preset_effort = str(entry.get(mode_key, {}).get("default_reasoning_effort") or "").strip().lower()
            if preset_effort in REASONING_EFFORT_LEVELS:
                eff_reasoning_effort = preset_effort
        if eff_reasoning_effort == "off":
            eff_thinking = False

        # Ensure preset max_tokens never starves reasoning when reasoning_effort is raised
        # above non-thinking defaults (e.g. Muse-Glimmer/NemoChonk with thinking_mode=False + reasoning_effort=high).
        if use_preset_sampling or max_tokens is None:
            if eff_reasoning_effort in ("high", "xhigh", "max") and out_max_tokens < 4096:
                out_max_tokens = 4096
            elif eff_reasoning_effort == "medium" and out_max_tokens < 3072:
                out_max_tokens = 3072

        if model_preset == "Muse-Glimmer-1.5-30B" and re.match(r"^Reasoning strength:\s*\S+", out_sys, flags=re.IGNORECASE):
            if eff_reasoning_effort in ("low", "medium", "high", "xhigh"):
                mg_strength = eff_reasoning_effort
            elif eff_reasoning_effort == "max":
                mg_strength = "xhigh"
            elif eff_reasoning_effort == "off":
                mg_strength = "low"
            else:  # auto
                mg_strength = "high" if eff_thinking else "low"
            out_sys = re.sub(
                r"^Reasoning strength:\s*\S+",
                f"Reasoning strength: {mg_strength}",
                out_sys,
                count=1,
                flags=re.IGNORECASE,
            )

        if model_preset in ("Inkling-2-Mini", "Inkling-2-Small") and re.match(
            r"^Thinking effort level:\s*\S+", out_sys, flags=re.IGNORECASE
        ):
            if eff_reasoning_effort in ("low", "medium", "high"):
                ink_effort = eff_reasoning_effort
            elif eff_reasoning_effort in ("xhigh", "max"):
                ink_effort = "high"
            elif eff_reasoning_effort == "off":
                ink_effort = "minimal"
            else:  # auto
                ink_effort = "low" if eff_thinking else "minimal"
            out_sys = re.sub(
                r"^Thinking effort level:\s*\S+",
                f"Thinking effort level: {ink_effort}",
                out_sys,
                count=1,
                flags=re.IGNORECASE,
            )

        prompt_bundle: dict[str, Any] = {
            "model_preset": model_preset,
            "thinking_mode": bool(thinking_mode),
            "detail_level": detail_level,
            "system_prompt": out_sys,
            "user_prompt": out_user,
            "enable_thinking": eff_thinking,
            "reasoning_effort": eff_reasoning_effort,
            "temperature": out_temp,
            "top_p": out_top_p,
            "top_k": out_top_k,
            "min_p": out_min_p,
            "repeat_penalty": out_repeat,
            "presence_penalty": out_presence,
            "max_tokens": out_max_tokens,
            "context_size": out_context_size,
        }

        return (
            out_sys,
            out_user,
            eff_thinking,
            out_temp,
            out_top_p,
            out_top_k,
            out_min_p,
            out_repeat,
            out_presence,
            out_max_tokens,
            out_context_size,
            prompt_bundle,
        )


NODE_CLASS_MAPPINGS = {
    "ZiggartGGUFVisionPromptTemplates": ZiggartGGUFVisionPromptTemplates,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZiggartGGUFVisionPromptTemplates": "GGUF Vision Prompt Templates (Krea2)",
}


if PromptServer is not None and getattr(PromptServer, "instance", None) is not None and web is not None:

    @PromptServer.instance.routes.get("/ziggart/vlm_prompt_templates")
    async def ziggart_get_vlm_prompt_templates(request):
        auth_resp = require_local_or_token(request)
        if auth_resp is not None:
            return auth_resp
        return web.json_response(build_templates_payload())
