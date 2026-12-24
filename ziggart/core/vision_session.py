"""Shared VisionChatSession snapshot dataclass for multi-turn VLM/LLM review & chat."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from embedded_model import ModelConfig


@dataclass(frozen=True)
class VisionChatSession:
    """Immutable snapshot of a Vision/Chat run for multi-turn interactive review & chat."""

    model_config: Any  # ModelConfig
    unload_comfy_models_before: bool = True
    system_prompt: str = ""
    initial_prompt: str = ""
    initial_answer: str = ""
    visual_parts: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    thumbnail_uri: str = ""
    max_tokens: int = 1024
    temperature: float = 0.2
    top_p: float = 0.9
    top_k: int = 40
    seed: int = -1
    enable_thinking: bool = False
    source_image_rgb: Any = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    presence_penalty: float | None = None
    state_rev: int = 0
    reasoning_effort: str = "auto"


def is_vision_chat_session(obj: Any) -> bool:
    """Return True if *obj* is a VisionChatSession (robust across test package loaders)."""
    if isinstance(obj, VisionChatSession):
        return True
    return (
        obj is not None
        and type(obj).__name__ == "VisionChatSession"
        and hasattr(obj, "model_config")
        and hasattr(obj, "messages")
        and hasattr(obj, "visual_parts")
    )
