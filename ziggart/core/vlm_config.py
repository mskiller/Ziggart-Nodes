"""Shared VLM configuration resolution, JSON extraction, and UI feedback helpers."""

from __future__ import annotations

import importlib
import json
from typing import Any

try:
    from server import PromptServer
except Exception:  # pragma: no cover - allows import outside ComfyUI
    PromptServer = None  # type: ignore[assignment]


def _import_root_module(module_name: str) -> Any:
    pkg = __package__ or ""
    if ".ziggart." in pkg:
        root_pkg = pkg.split(".ziggart.", 1)[0]
        return importlib.import_module(f"{root_pkg}.{module_name}")
    if pkg.endswith(".ziggart"):
        root_pkg = pkg.rsplit(".ziggart", 1)[0]
        return importlib.import_module(f"{root_pkg}.{module_name}")
    return importlib.import_module(module_name)


def resolve_vlm_config_unified(
    model: str = "",
    mmproj: str = "",
    model_override: str = "",
    mmproj_override: str = "",
    gpu_layers: int = -1,
    context_size: int = 4096,
    vlm_config: Any = None,
    label_prefix: str = "model",
    allow_text_only: bool = False,
) -> Any:
    """
    Resolve a `ModelConfig` either from a connected `vlm_config` object (returned
    directly without validating widget strings) or from GGUF model/mmproj widgets.
    """
    embedded_mod = _import_root_module("embedded_model")
    model_config_cls = embedded_mod.ModelConfig
    if isinstance(vlm_config, model_config_cls):
        return vlm_config

    nodes_mod = _import_root_module("nodes")
    prefix = (label_prefix or "model").strip()
    model_label = f"{prefix} GGUF" if prefix != "model" else "model GGUF"
    mmproj_label = f"{prefix} mmproj GGUF" if prefix != "model" else "mmproj GGUF"

    model_path = nodes_mod._resolve_gguf(model, model_override, model_label)
    normalize_split = getattr(nodes_mod, "_normalize_and_validate_split_gguf", None)
    if callable(normalize_split):
        model_path = normalize_split(model_path)
    projector_path = nodes_mod._resolve_gguf(
        mmproj,
        mmproj_override,
        mmproj_label,
        allow_empty=bool(allow_text_only),
    )
    backend = "auto" if embedded_mod.find_llama_server_binary() else "in_process_gguf"
    threads_fn = getattr(embedded_mod, "default_vlm_threads", None)
    threads = int(threads_fn()) if callable(threads_fn) else 4
    return model_config_cls(
        model_path=model_path,
        mmproj_path=projector_path,
        context_size=int(context_size),
        gpu_layers=int(gpu_layers),
        threads=threads,
        flash_attention=True,
        mmproj_on_gpu=True,
        backend=backend,
    )


def send_node_feedback(node_id: str | None, widget_name: str, value: Any) -> None:
    """Send a synchronous WebSocket event to update a widget value in ComfyUI."""
    if node_id is None:
        return
    if PromptServer is not None and getattr(PromptServer, "instance", None) is not None:
        try:
            PromptServer.instance.send_sync(
                "ziggart-node-feedback",
                {
                    "node_id": str(node_id),
                    "widget_name": widget_name,
                    "type": "STRING",
                    "value": value,
                },
            )
        except Exception:
            pass


def extract_first_json_object(text: str) -> dict[str, Any] | None:
    """Strip thinking tags and extract the first valid JSON object (`dict`) from `text`."""
    embedded_mod = _import_root_module("embedded_model")
    cleaned = embedded_mod.strip_thinking_tags(text or "").strip()
    if not cleaned:
        return None

    decoder = json.JSONDecoder()
    idx = 0
    length = len(cleaned)
    while idx < length:
        brace_pos = cleaned.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, _end = decoder.raw_decode(cleaned, brace_pos)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = brace_pos + 1
    return None
