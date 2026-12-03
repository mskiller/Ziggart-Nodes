"""Thread-safe bounded artifact manifest registry and ComfyUI UI result builders."""

from __future__ import annotations

import copy
import threading
import time
import uuid
from collections import deque
from typing import Any

try:
    from server import PromptServer
except Exception:  # pragma: no cover - allows import outside ComfyUI
    PromptServer = None  # type: ignore[assignment]


class ArtifactManifestRegistry:
    """Thread-safe bounded registry of recent node artifact manifests."""

    def __init__(self, max_entries: int = 128) -> None:
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.RLock()
        self._entries: deque[dict[str, Any]] = deque()
        self._by_prompt: dict[str, list[dict[str, Any]]] = {}

    def record(
        self,
        node_class: str,
        *,
        prompt_id: str = "",
        texts: list[str] | None = None,
        artifacts: list[dict[str, Any]] | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "id": uuid.uuid4().hex,
            "timestamp": time.time(),
            "prompt_id": str(prompt_id or ""),
            "node_class": str(node_class or ""),
            "texts": [str(t) for t in (texts or [])],
            "artifacts": copy.deepcopy(list(artifacts or [])),
            "metrics": copy.deepcopy(dict(metrics or {})),
        }
        with self._lock:
            if len(self._entries) >= self._max_entries:
                evicted = self._entries.popleft()
                evicted_pid = evicted.get("prompt_id", "")
                if evicted_pid and evicted_pid in self._by_prompt:
                    bucket = [e for e in self._by_prompt[evicted_pid] if e.get("id") != evicted.get("id")]
                    if bucket:
                        self._by_prompt[evicted_pid] = bucket
                    else:
                        self._by_prompt.pop(evicted_pid, None)
            self._entries.append(entry)
            pid = entry["prompt_id"]
            if pid:
                self._by_prompt.setdefault(pid, []).append(entry)
        return copy.deepcopy(entry)

    def get_recent(
        self,
        node_class: str = "",
        since_ts: float = 0.0,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        cls_filter = (node_class or "").strip()
        since_val = float(since_ts or 0.0)
        lim = int(limit)
        if lim <= 0:
            return []
        with self._lock:
            matched: list[dict[str, Any]] = []
            for entry in self._entries:
                if cls_filter and entry.get("node_class") != cls_filter:
                    continue
                if since_val > 0.0 and float(entry.get("timestamp", 0.0)) <= since_val:
                    continue
                matched.append(copy.deepcopy(entry))
        return matched[-lim:]

    def get_by_prompt(self, prompt_id: str) -> list[dict[str, Any]]:
        pid = str(prompt_id or "").strip()
        if not pid:
            return []
        with self._lock:
            return copy.deepcopy(self._by_prompt.get(pid, []))

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._by_prompt.clear()


MANIFEST_REGISTRY = ArtifactManifestRegistry(max_entries=128)


def record_manifest(
    node_class: str,
    *,
    prompt_id: str = "",
    texts: list[str] | None = None,
    artifacts: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record an artifact manifest and emit a `ziggart-artifact-manifest` WS event if available."""
    resolved_prompt_id = str(prompt_id or "").strip()
    server_inst = getattr(PromptServer, "instance", None) if PromptServer is not None else None
    if not resolved_prompt_id and server_inst is not None:
        resolved_prompt_id = str(getattr(server_inst, "last_prompt_id", "") or "").strip()

    entry = MANIFEST_REGISTRY.record(
        node_class,
        prompt_id=resolved_prompt_id,
        texts=texts,
        artifacts=artifacts,
        metrics=metrics,
    )
    if server_inst is not None:
        try:
            server_inst.send_sync("ziggart-artifact-manifest", entry)
        except Exception:
            pass
    return entry


def build_ui_result(
    result_tuple: tuple[Any, ...],
    *,
    node_class: str,
    prompt_id: str = "",
    texts: list[str] | None = None,
    artifacts: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record a manifest and return a ComfyUI `{ui, result}` payload."""
    text_list = list(texts or [])
    artifact_list = list(artifacts or [])
    metrics_dict = dict(metrics or {})
    record_manifest(
        node_class,
        prompt_id=prompt_id,
        texts=text_list,
        artifacts=artifact_list,
        metrics=metrics_dict,
    )
    return {
        "ui": {
            "text": text_list,
            "ziggart_artifacts": artifact_list,
            "metrics": [metrics_dict],
        },
        "result": result_tuple,
    }


def get_recent_manifests(
    node_class: str = "",
    since_ts: float = 0.0,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Return recent recorded artifact manifests filtered by optional class/timestamp."""
    return MANIFEST_REGISTRY.get_recent(node_class=node_class, since_ts=since_ts, limit=limit)


def get_manifest_by_prompt(prompt_id: str) -> list[dict[str, Any]]:
    """Return all recorded manifests associated with `prompt_id`."""
    return MANIFEST_REGISTRY.get_by_prompt(prompt_id)
