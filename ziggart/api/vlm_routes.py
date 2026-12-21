"""HTTP API routes for OpenAI-compatible VLM chat, status, capabilities, and manifests."""

from __future__ import annotations

import asyncio
import importlib
import json
import math
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

try:
    from aiohttp import web
except Exception:  # pragma: no cover - allows import in minimal test envs
    web = None  # type: ignore[assignment]

try:
    from server import PromptServer
except Exception:  # pragma: no cover - allows import outside ComfyUI
    PromptServer = None  # type: ignore[assignment]

from ..core.http_auth import require_local_or_token
from ..core.manifests import get_manifest_by_prompt, get_recent_manifests
from ..core.vram import detect_gpu_vram_info, get_vram_policy


def _import_root_module(module_name: str) -> Any:
    pkg = __package__ or ""
    if ".ziggart." in pkg:
        root_pkg = pkg.split(".ziggart.", 1)[0]
        return importlib.import_module(f"{root_pkg}.{module_name}")
    if pkg.endswith(".ziggart"):
        root_pkg = pkg.rsplit(".ziggart", 1)[0]
        return importlib.import_module(f"{root_pkg}.{module_name}")
    try:
        return importlib.import_module(module_name)
    except ImportError:
        init_mod = importlib.import_module("__init__")
        root_pkg = getattr(init_mod, "__package__", "") or "_ziggart_root_pkg"
        return importlib.import_module(f"{root_pkg}.{module_name}")


def _normalize_response_format(raw_rf: Any, embedded_mod: Any) -> dict[str, Any] | None:
    if raw_rf is None:
        return None
    if not isinstance(raw_rf, dict):
        raise ValueError("response_format must be a JSON object.")
    rf_type = str(raw_rf.get("type") or "").strip().lower()
    if rf_type == "json_schema" and isinstance(raw_rf.get("json_schema"), dict):
        js_obj = raw_rf["json_schema"]
        schema = js_obj.get("schema")
        if not isinstance(schema, dict):
            raise ValueError("response_format.json_schema.schema must be a JSON object.")
        name = str(js_obj.get("name") or "ziggart_output")
        return embedded_mod.build_json_schema_response_format(name, schema)
    return dict(raw_rf)


def _get_package_version() -> str:
    """Read package version from `pyproject.toml`, falling back to `importlib.metadata`."""
    pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    if pyproject_path.is_file():
        try:
            try:
                import tomllib  # Python 3.11+

                data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
                ver = str((data.get("project") or {}).get("version") or "").strip()
                if ver:
                    return ver
            except ImportError:
                in_project = False
                for line in pyproject_path.read_text(encoding="utf-8").splitlines():
                    stripped = line.strip()
                    if stripped.startswith("["):
                        in_project = stripped == "[project]"
                        continue
                    if in_project and stripped.startswith("version"):
                        _, _, rhs = stripped.partition("=")
                        ver = rhs.strip().strip('"').strip("'")
                        if ver:
                            return ver
        except Exception:
            pass
    try:
        import importlib.metadata

        return importlib.metadata.version("ziggart-nodes")
    except Exception:
        return "0.0.0"


def _opt_float(data: dict[str, Any], key: str, default: float | None) -> float | None:
    val = data.get(key)
    if val is None:
        return default
    if isinstance(val, bool):
        raise ValueError(f"{key} must be a number, not a boolean.")
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"{key} must be a finite number.")
    return num


def _opt_int(data: dict[str, Any], key: str, default: int | None) -> int | None:
    val = data.get(key)
    if val is None:
        return default
    if isinstance(val, bool):
        raise ValueError(f"{key} must be an integer, not a boolean.")
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError(f"{key} must be an integer.")
        return int(val)
    return int(val)


def _opt_bool(data: dict[str, Any], key: str, default: bool) -> bool:
    val = data.get(key)
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    raise ValueError(f"{key} must be a boolean.")


def _get_folder_paths(nodes_mod: Any) -> Any | None:
    fp = getattr(nodes_mod, "folder_paths", None)
    if fp is not None:
        return fp
    try:
        import folder_paths as fp_mod  # type: ignore[import-not-found]

        return fp_mod
    except Exception:
        return None


def _resolve_model_config_for_request(
    data: dict[str, Any],
    embedded_mod: Any,
    nodes_mod: Any,
) -> tuple[Any | None, str]:
    manager = embedded_mod.MODEL_MANAGER
    model_cls = embedded_mod.ModelConfig

    raw_model_val = data.get("model")
    if raw_model_val is not None and not isinstance(raw_model_val, str):
        raise ValueError("model must be a string.")
    raw_mmproj_val = data.get("mmproj")
    if raw_mmproj_val is not None and not isinstance(raw_mmproj_val, str):
        raise ValueError("mmproj must be a string.")

    raw_model = (raw_model_val or "").strip()
    raw_mmproj = (raw_mmproj_val or "").strip()

    if raw_model.lower() in ("", "active"):
        cur_cfg = (
            manager.get_active_config()
            if hasattr(manager, "get_active_config")
            else getattr(manager, "_config", None)
        )
        if cur_cfg is not None and (isinstance(cur_cfg, model_cls) or hasattr(cur_cfg, "model_path") or hasattr(cur_cfg, "api_model")):
            model_path_val = getattr(cur_cfg, "model_path", None)
            api_model_val = getattr(cur_cfg, "api_model", "active")
            label = os.path.basename(model_path_val) if model_path_val else (api_model_val or "active")
            return cur_cfg, label
        if manager.is_loaded():
            return None, "active"
        raise ValueError("No active VLM model is currently loaded.")

    fp = _get_folder_paths(nodes_mod)
    registered: set[str] = set()
    if fp is not None and hasattr(fp, "get_filename_list"):
        try:
            registered = {str(name) for name in (fp.get_filename_list("llm_gguf") or [])}
        except Exception:
            registered = set()

    if raw_model not in registered:
        raise ValueError("Requested model is not registered in llm_gguf.")
    try:
        model_path = nodes_mod._resolve_gguf(raw_model, "", "model GGUF")
        normalize_split = getattr(nodes_mod, "_normalize_and_validate_split_gguf", None)
        if callable(normalize_split):
            model_path = normalize_split(model_path)
    except ValueError as exc:
        raise ValueError("Requested model GGUF could not be resolved.") from exc

    if raw_mmproj in ("", "[None (Text-Only LLM)]"):
        mmproj_path = ""
    else:
        if raw_mmproj not in registered:
            raise ValueError("Requested mmproj is not registered in llm_gguf.")
        try:
            mmproj_path = nodes_mod._resolve_gguf(raw_mmproj, "", "mmproj GGUF", allow_empty=True)
        except ValueError as exc:
            raise ValueError("Requested mmproj GGUF could not be resolved.") from exc

    raw_backend_val = data.get("backend")
    if raw_backend_val is not None and not isinstance(raw_backend_val, str):
        raise ValueError("backend must be a string.")
    raw_backend = (raw_backend_val or "").strip()

    kv_cache_val = data.get("kv_cache_type")
    if kv_cache_val is not None and not isinstance(kv_cache_val, str):
        raise ValueError("kv_cache_type must be a string.")
    kv_cache_type = (kv_cache_val or "f16").strip() or "f16"

    context_size = _opt_int(data, "context_size", 8192)
    gpu_layers = _opt_int(data, "gpu_layers", -1)

    eff_backend = raw_backend or ("auto" if embedded_mod.find_llama_server_binary() else "in_process_gguf")
    cfg = model_cls(
        model_path=model_path,
        mmproj_path=mmproj_path,
        context_size=context_size if context_size is not None else 8192,
        gpu_layers=gpu_layers if gpu_layers is not None else -1,
        kv_cache_type=kv_cache_type,
        backend=eff_backend,
    )
    return cfg, os.path.basename(model_path) or raw_model or "local-vlm"


async def vlm_chat_completions_handler(request: Any) -> Any:
    """OpenAI-compatible `POST /ziggart/v1/chat/completions` handler."""
    denied = require_local_or_token(request)
    if denied is not None:
        return denied

    embedded_mod = _import_root_module("embedded_model")
    nodes_mod = _import_root_module("nodes")
    manager = embedded_mod.MODEL_MANAGER

    try:
        data = await request.json()
    except Exception as exc:
        return web.json_response({"ok": False, "error": f"Invalid JSON payload: {exc}"}, status=400)

    if not isinstance(data, dict):
        return web.json_response({"ok": False, "error": "Request body must be a JSON object."}, status=400)

    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        return web.json_response({"ok": False, "error": "messages must be a non-empty list."}, status=400)

    try:
        response_format = _normalize_response_format(data.get("response_format"), embedded_mod)
        cfg, model_label = _resolve_model_config_for_request(data, embedded_mod, nodes_mod)
        temperature = max(0.0, float(_opt_float(data, "temperature", 0.2)))  # type: ignore[arg-type]
        top_p = float(_opt_float(data, "top_p", 0.9))  # type: ignore[arg-type]
        top_k = int(_opt_int(data, "top_k", 40))  # type: ignore[arg-type]
        min_p = _opt_float(data, "min_p", None)
        repeat_penalty = _opt_float(data, "repeat_penalty", None)
        presence_penalty = _opt_float(data, "presence_penalty", None)
        max_tokens = max(1, int(_opt_int(data, "max_tokens", 1024)))  # type: ignore[arg-type]
        seed = int(_opt_int(data, "seed", -1))  # type: ignore[arg-type]
        stream = _opt_bool(data, "stream", False)
        enable_thinking = _opt_bool(data, "enable_thinking", False)
        valid_efforts = tuple(
            getattr(
                embedded_mod,
                "VALID_REASONING_EFFORTS",
                ("auto", "max", "xhigh", "high", "medium", "low", "off"),
            )
        )
        raw_effort = data.get("reasoning_effort")
        if raw_effort is not None and not isinstance(raw_effort, str):
            raise ValueError("reasoning_effort must be a string.")
        reasoning_effort = (raw_effort or "auto").strip().lower() or "auto"
        if reasoning_effort not in valid_efforts:
            raise ValueError(
                f"Invalid reasoning_effort {raw_effort!r}. Expected one of {valid_efforts}."
            )
        keep_alive_seconds = max(0.0, float(_opt_float(data, "keep_alive_seconds", 300.0)))  # type: ignore[arg-type]
        unload_comfy_models = _opt_bool(data, "unload_comfy_models", True)
    except (ValueError, TypeError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)

    if reasoning_effort == "off":
        enable_thinking = False
    if response_format is not None:
        enable_thinking = False
        if reasoning_effort != "auto":
            reasoning_effort = "off"

    cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created_ts = int(time.time())

    if not stream:
        try:
            extra_chat_kw: dict[str, Any] = {}
            if reasoning_effort != "auto":
                extra_chat_kw["reasoning_effort"] = reasoning_effort
            answer, stats = await asyncio.to_thread(
                manager.run_chat,
                cfg,
                messages,
                unload_comfy_models=unload_comfy_models,
                keep_alive_seconds=keep_alive_seconds,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                enable_thinking=enable_thinking,
                response_format=response_format,
                min_p=min_p,
                repeat_penalty=repeat_penalty,
                presence_penalty=presence_penalty,
                **extra_chat_kw,
            )
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

        usage = stats.get("usage") if isinstance(stats.get("usage"), dict) else {}
        finish_reason = stats.get("finish_reason") or "stop"
        return web.json_response(
            {
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created_ts,
                "model": model_label,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": usage,
            }
        )

    # SSE streaming branch
    resp = web.StreamResponse(
        status=200,
        reason="OK",
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
    await resp.prepare(request)

    loop = asyncio.get_running_loop()
    async_q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    stop_event = threading.Event()

    def _emit(kind: str, payload: Any) -> None:
        try:
            loop.call_soon_threadsafe(async_q.put_nowait, (kind, payload))
        except RuntimeError:
            pass

    def _stream_worker() -> None:
        try:
            extra_chat_kw: dict[str, Any] = {}
            if reasoning_effort != "auto":
                extra_chat_kw["reasoning_effort"] = reasoning_effort
            manager.run_chat_stream(
                cfg,
                messages,
                unload_comfy_models=unload_comfy_models,
                keep_alive_seconds=keep_alive_seconds,
                on_token=lambda tok: _emit("token", tok),
                stop_event=stop_event,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                enable_thinking=enable_thinking,
                response_format=response_format,
                min_p=min_p,
                repeat_penalty=repeat_penalty,
                presence_penalty=presence_penalty,
                **extra_chat_kw,
            )
            _emit("done", None)
        except Exception as exc:
            _emit("error", str(exc))

    worker_task = asyncio.create_task(asyncio.to_thread(_stream_worker))
    try:
        while True:
            kind, payload = await async_q.get()
            if kind == "token":
                chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model_label,
                    "choices": [{"index": 0, "delta": {"content": payload}, "finish_reason": None}],
                }
                await resp.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
            elif kind == "error":
                err_evt = {"error": {"message": str(payload), "type": "server_error"}}
                await resp.write(f"data: {json.dumps(err_evt, ensure_ascii=False)}\n\n".encode("utf-8"))
                await resp.write(b"data: [DONE]\n\n")
                break
            elif kind == "done":
                final_chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model_label,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                await resp.write(f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                await resp.write(b"data: [DONE]\n\n")
                break
        await resp.write_eof()
    except (ConnectionResetError, asyncio.CancelledError, ConnectionError):
        stop_event.set()
    finally:
        stop_event.set()
        await asyncio.gather(worker_task, return_exceptions=True)

    return resp


async def vlm_unload_handler(request: Any) -> Any:
    """`POST /ziggart/vlm/unload` handler."""
    denied = require_local_or_token(request)
    if denied is not None:
        return denied

    embedded_mod = _import_root_module("embedded_model")
    manager = embedded_mod.MODEL_MANAGER

    def _force_unload() -> None:
        try:
            manager.unload(force=True)
        except TypeError:
            manager.unload()

    await asyncio.to_thread(_force_unload)
    return web.json_response({"ok": True, "status": manager.get_status()})


async def vlm_status_handler(request: Any) -> Any:
    """`GET /ziggart/vlm/status` handler."""
    denied = require_local_or_token(request)
    if denied is not None:
        return denied

    embedded_mod = _import_root_module("embedded_model")
    manager = embedded_mod.MODEL_MANAGER
    return web.json_response({"ok": True, "status": manager.get_status()})


async def capabilities_handler(request: Any) -> Any:
    """`GET /ziggart/capabilities` handler."""
    denied = require_local_or_token(request)
    if denied is not None:
        return denied

    embedded_mod = _import_root_module("embedded_model")
    nodes_mod = _import_root_module("nodes")
    manager = embedded_mod.MODEL_MANAGER

    gguf_models, gguf_mmprojs = nodes_mod._gguf_files()

    nodes_by_category: dict[str, list[str]] = {}
    node_count = 0
    try:
        pkg = __package__ or ""
        if ".ziggart." in pkg:
            root_pkg_name = pkg.split(".ziggart.", 1)[0]
            root_pkg = importlib.import_module(root_pkg_name)
        elif pkg.endswith(".ziggart"):
            root_pkg_name = pkg.rsplit(".ziggart", 1)[0]
            root_pkg = importlib.import_module(root_pkg_name)
        else:
            root_pkg = importlib.import_module("__init__")
        mappings = getattr(root_pkg, "NODE_CLASS_MAPPINGS", {}) or {}
        node_count = len(mappings)
        for cls_name, cls_obj in mappings.items():
            cat = str(getattr(cls_obj, "CATEGORY", "Ziggart") or "Ziggart")
            nodes_by_category.setdefault(cat, []).append(cls_name)
        for cat in nodes_by_category:
            nodes_by_category[cat].sort()
    except Exception:
        pass

    attention_info: dict[str, Any] = {}
    try:
        attn_mod = _import_root_module("attention_nodes")
        attention_info = attn_mod.detect_available_attentions()
    except Exception:
        pass

    model_caches: dict[str, Any] = {}
    try:
        three_d_mod = _import_root_module("three_d_nodes")
        model_caches["3d_root"] = str(three_d_mod.get_3d_models_root())
    except Exception:
        pass
    try:
        avatar_mod = _import_root_module("avatar_nodes")
        model_caches["avatar_root"] = str(avatar_mod.get_avatar_models_root())
    except Exception:
        pass

    magnitude_available = False
    try:
        mag_mod = _import_root_module("magnitude_backend")
        magnitude_available = bool(mag_mod.find_magnitude_binary())
    except Exception:
        pass

    return web.json_response(
        {
            "ok": True,
            "version": _get_package_version(),
            "node_count": node_count,
            "nodes_by_category": nodes_by_category,
            "gguf_models": gguf_models,
            "gguf_mmprojs": gguf_mmprojs,
            "attention_backends": attention_info.get("backends", []),
            "attention_sub_kernels": attention_info.get("sub_kernels", []),
            "model_caches": model_caches,
            "vram": detect_gpu_vram_info(),
            "vram_policy": get_vram_policy(),
            "llama_server_available": bool(embedded_mod.find_llama_server_binary()),
            "magnitude_available": magnitude_available,
            "vlm_status": manager.get_status(),
        }
    )


async def artifacts_recent_handler(request: Any) -> Any:
    """`GET /ziggart/artifacts/recent` handler."""
    denied = require_local_or_token(request)
    if denied is not None:
        return denied

    query = getattr(getattr(request, "rel_url", None), "query", None) or getattr(request, "query", None) or {}
    node_class = str(query.get("node_class", "") or "")
    try:
        since_ts = float(query.get("since_ts", 0.0) or 0.0)
    except (TypeError, ValueError):
        since_ts = 0.0
    try:
        limit = max(1, min(128, int(query.get("limit", 20) or 20)))
    except (TypeError, ValueError):
        limit = 20

    manifests = get_recent_manifests(node_class=node_class, since_ts=since_ts, limit=limit)
    return web.json_response({"ok": True, "manifests": manifests})


async def artifacts_by_prompt_handler(request: Any) -> Any:
    """`GET /ziggart/artifacts/by_prompt/{prompt_id}` handler."""
    denied = require_local_or_token(request)
    if denied is not None:
        return denied

    match_info = getattr(request, "match_info", None)
    prompt_id = ""
    if match_info is not None and hasattr(match_info, "get"):
        prompt_id = str(match_info.get("prompt_id", "") or "").strip()
    if not prompt_id:
        rel_url = getattr(request, "rel_url", None)
        path_str = str(getattr(rel_url, "path", "") or getattr(request, "path", "") or "")
        if path_str:
            prompt_id = path_str.rstrip("/").rsplit("/", 1)[-1].strip()

    manifests = get_manifest_by_prompt(prompt_id)
    return web.json_response({"ok": True, "prompt_id": prompt_id, "manifests": manifests})


def register_ziggart_api_routes(server_instance: Any = None) -> bool:
    """Register Ziggart HTTP API routes on `PromptServer.instance` if available."""
    server = server_instance or (PromptServer.instance if PromptServer is not None else None)
    if server is None or getattr(server, "routes", None) is None or web is None:
        return False
    if getattr(server, "_ziggart_api_routes_registered", False):
        return True

    routes = server.routes
    routes.post("/ziggart/v1/chat/completions")(vlm_chat_completions_handler)
    routes.post("/ziggart/vlm/unload")(vlm_unload_handler)
    routes.get("/ziggart/vlm/status")(vlm_status_handler)
    routes.get("/ziggart/capabilities")(capabilities_handler)
    routes.get("/ziggart/artifacts/recent")(artifacts_recent_handler)
    routes.get("/ziggart/artifacts/by_prompt/{prompt_id}")(artifacts_by_prompt_handler)
    try:
        setattr(server, "_ziggart_api_routes_registered", True)
    except Exception:
        pass
    return True
