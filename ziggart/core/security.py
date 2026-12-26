"""Shared operator-controlled security configuration and path/host/binary guards.

ComfyUI workflows (.json / .png) are untrusted input: node widget values must never
be allowed to execute arbitrary host binaries, read/write arbitrary host files
outside ComfyUI directories, probe arbitrary localhost/LAN services, or load
untrusted remote code.

Operators who intentionally want to grant access to additional local folders
(e.g. a dedicated NVMe GGUF drive), custom binary paths, or specific OpenAI-compatible
endpoints can configure them on disk in `<Ziggart-Nodes>/ziggart_config.json`
(gitignored; see `ziggart_config.example.json`) or via `ZIGGART_*` environment variables.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
from typing import Any
from urllib.parse import urlparse

try:
    import folder_paths  # type: ignore
except Exception:  # pragma: no cover - allows standalone unit tests outside ComfyUI
    folder_paths = None  # type: ignore[assignment]


PACK_ROOT = Path(__file__).resolve().parents[2]
OPERATOR_CONFIG_FILENAME = "ziggart_config.json"

_CONFIG_LOCK = threading.Lock()
_CONFIG_CACHE_KEY: tuple[str, int, int] | None = None
_CONFIG_CACHE_DATA: dict[str, Any] = {}


def get_operator_config_path() -> Path:
    """Return the path to the operator-only JSON config file on disk."""
    override = os.environ.get("ZIGGART_OPERATOR_CONFIG_PATH", "").strip()
    if override:
        return Path(os.path.expanduser(override)).resolve()
    return (PACK_ROOT / OPERATOR_CONFIG_FILENAME).resolve()


def load_operator_config() -> dict[str, Any]:
    """Load and cache `<pack>/ziggart_config.json` (returns `{}` if missing or invalid)."""
    global _CONFIG_CACHE_KEY, _CONFIG_CACHE_DATA
    cfg_path = get_operator_config_path()
    try:
        st = cfg_path.stat()
    except OSError:
        with _CONFIG_LOCK:
            _CONFIG_CACHE_KEY = None
            _CONFIG_CACHE_DATA = {}
        return {}

    key = (str(cfg_path), int(st.st_mtime_ns), int(st.st_size))
    with _CONFIG_LOCK:
        if _CONFIG_CACHE_KEY == key:
            return dict(_CONFIG_CACHE_DATA)
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        data = raw if isinstance(raw, dict) else {}
    except Exception:
        data = {}
    with _CONFIG_LOCK:
        _CONFIG_CACHE_KEY = key
        _CONFIG_CACHE_DATA = dict(data)
    return data


def is_path_within_dir(root: str | Path, candidate: str | Path) -> bool:
    """Return True if *candidate* resolves inside (or equal to) *root*."""
    try:
        root_res = Path(os.path.realpath(str(root)))
        cand_res = Path(os.path.realpath(str(candidate)))
        root_norm = os.path.normcase(str(root_res))
        cand_norm = os.path.normcase(str(cand_res))
        return os.path.commonpath([root_norm, cand_norm]) == root_norm
    except Exception:
        return False


def get_comfy_models_dir() -> Path | None:
    """Return resolved ComfyUI `models/` directory when running inside ComfyUI."""
    if folder_paths is None:
        return None
    models_dir = getattr(folder_paths, "models_dir", None)
    if models_dir:
        try:
            return Path(models_dir).resolve()
        except Exception:
            return None
    return None


def get_comfy_output_dir() -> Path:
    """Return resolved ComfyUI `output/` directory (fallback `<pack>/output`)."""
    if folder_paths is not None:
        fn = getattr(folder_paths, "get_output_directory", None)
        if callable(fn):
            try:
                p = fn()
                if p:
                    return Path(p).resolve()
            except Exception:
                pass
    return (PACK_ROOT / "output").resolve()


def _parse_operator_dir_entries(key: str, env_var: str = "") -> list[Path]:
    cfg = load_operator_config()
    raw_items: list[str] = []
    cfg_val = cfg.get(key)
    if isinstance(cfg_val, str) and cfg_val.strip():
        raw_items.append(cfg_val.strip())
    elif isinstance(cfg_val, list):
        for item in cfg_val:
            if isinstance(item, str) and item.strip():
                raw_items.append(item.strip())
    if env_var:
        env_raw = os.environ.get(env_var, "")
        for part in env_raw.split(os.pathsep):
            if part.strip():
                raw_items.append(part.strip())
    out: list[Path] = []
    seen: set[str] = set()
    for raw in raw_items:
        try:
            p = Path(os.path.expandvars(os.path.expanduser(raw))).resolve()
            norm = os.path.normcase(str(p))
            if norm not in seen:
                seen.add(norm)
                out.append(p)
        except OSError:
            continue
    return out


def get_operator_binary_path(kind: str) -> str:
    """Return operator-configured binary path on disk for `'llama_server'` or `'magnitude'`."""
    cfg = load_operator_config()
    if kind == "llama_server":
        cfg_val = str(cfg.get("llama_server_path") or "").strip().strip('"')
        env_val = os.environ.get("ZIGGART_LLAMA_SERVER_PATH", "").strip().strip('"')
        return cfg_val or env_val
    if kind == "magnitude":
        cfg_val = str(cfg.get("magnitude_binary_path") or "").strip().strip('"')
        env_val = os.environ.get("ZIGGART_MAGNITUDE_PATH", "").strip().strip('"')
        return cfg_val or env_val
    return ""


def validate_allowed_binary_path(
    candidate: str,
    *,
    allowed_bin_dir: str | Path,
    operator_path: str = "",
    exe_names: tuple[str, ...],
) -> str:
    """
    Validate that *candidate* is either:
      1. Inside the pack's own *allowed_bin_dir* with a permitted executable basename, OR
      2. Matching the exact binary (or binary inside the directory) configured by the
         operator on disk (*operator_path*).
    Raises PermissionError if *candidate* is an arbitrary workflow-supplied executable.
    """
    cleaned = (candidate or "").strip().strip('"')
    if not cleaned:
        return ""
    if "\x00" in cleaned:
        raise PermissionError("Binary path contains null bytes.")

    cand_path = Path(os.path.expanduser(cleaned))
    if cand_path.is_dir():
        cand_path = cand_path / exe_names[0]
    resolved_cand = Path(os.path.realpath(str(cand_path)))
    cand_name_low = resolved_cand.name.lower()
    allowed_names = {n.lower() for n in exe_names}

    # 1. Pack's own managed bin/<runtime>/ directory
    if is_path_within_dir(allowed_bin_dir, resolved_cand) and cand_name_low in allowed_names:
        return str(resolved_cand)

    # 2. Exact match with operator-configured path on disk
    op_clean = (operator_path or "").strip().strip('"')
    if op_clean:
        op_path = Path(os.path.expanduser(op_clean))
        if op_path.is_dir():
            if is_path_within_dir(op_path, resolved_cand) and cand_name_low in allowed_names:
                return str(resolved_cand)
        else:
            op_resolved = Path(os.path.realpath(str(op_path)))
            if os.path.normcase(str(resolved_cand)) == os.path.normcase(str(op_resolved)):
                return str(resolved_cand)

    raise PermissionError(
        f"Blocked untrusted server binary path '{cleaned}'. "
        "Workflows may only execute binaries installed in Ziggart-Nodes/bin/ or explicitly "
        "configured by the operator in ziggart_config.json on disk."
    )


def get_allowed_magnitude_roots() -> list[Path]:
    """Allowed roots for Magnitude SSD model storage & local GGUF scanning."""
    roots: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path | None) -> None:
        if p is None:
            return
        try:
            res = p.resolve()
        except OSError:
            return
        norm = os.path.normcase(str(res))
        if norm not in seen:
            seen.add(norm)
            roots.append(res)

    models_dir = get_comfy_models_dir()
    if models_dir is not None:
        _add(models_dir)
    else:
        _add(PACK_ROOT / ".cache" / "magnitude")

    for extra in _parse_operator_dir_entries("magnitude_ssd_dir"):
        _add(extra)
    for extra in _parse_operator_dir_entries("allowed_model_dirs", "ZIGGART_ALLOWED_MODEL_DIRS"):
        _add(extra)
    return roots


def get_operator_magnitude_ssd_dir() -> str:
    """Return optional operator-configured default `magnitude_ssd_dir` from `ziggart_config.json`."""
    cfg = load_operator_config()
    val = cfg.get("magnitude_ssd_dir")
    return str(val).strip().strip('"') if isinstance(val, str) and val.strip() else ""


def get_allowed_host_path_roots() -> list[Path]:
    """Allowed host directory roots for workflow file I/O (ComfyUI dirs + operator config)."""
    roots: list[Path] = []
    seen: set[str] = set()

    def _add(p: str | Path | None) -> None:
        if not p:
            return
        try:
            res = Path(os.path.expandvars(os.path.expanduser(str(p)))).resolve()
        except OSError:
            return
        norm = os.path.normcase(str(res))
        if norm not in seen:
            seen.add(norm)
            roots.append(res)

    if folder_paths is not None:
        for getter in ("get_input_directory", "get_output_directory", "get_temp_directory"):
            fn = getattr(folder_paths, getter, None)
            if callable(fn):
                try:
                    _add(fn())
                except Exception:
                    pass
        base_path = getattr(folder_paths, "base_path", None)
        if base_path:
            _add(Path(base_path) / "wildcards")
        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            _add(models_dir)

    _add(PACK_ROOT / "wildcards")
    _add(PACK_ROOT / "output")
    _add(PACK_ROOT / "example_workflows")

    for extra in _parse_operator_dir_entries("allowed_path_roots", "ZIGGART_ALLOWED_PATH_ROOTS"):
        _add(extra)
    for extra in _parse_operator_dir_entries("allowed_model_dirs", "ZIGGART_ALLOWED_MODEL_DIRS"):
        _add(extra)
    return roots


def get_allowed_openai_hosts() -> list[str]:
    """
    Return the operator-configured OpenAI-compatible host allow-list from
    `ziggart_config.json` (`allowed_openai_hosts`) and `ZIGGART_ALLOWED_OPENAI_HOSTS`.
    Each entry is normalized lowercase `'host'` or `'host:port'` (or `'[ipv6]:port'`).
    """
    cfg = load_operator_config()
    raw_entries: list[str] = []
    cfg_val = cfg.get("allowed_openai_hosts")
    if isinstance(cfg_val, str) and cfg_val.strip():
        raw_entries.extend(cfg_val.replace(";", ",").split(","))
    elif isinstance(cfg_val, list):
        for item in cfg_val:
            if isinstance(item, str) and item.strip():
                raw_entries.append(item.strip())

    env_val = os.environ.get("ZIGGART_ALLOWED_OPENAI_HOSTS", "")
    if env_val.strip():
        raw_entries.extend(env_val.replace(";", ",").split(","))

    normalized: list[str] = []
    seen: set[str] = set()
    for raw in raw_entries:
        cleaned = raw.strip().lower()
        if not cleaned:
            continue
        if "://" in cleaned:
            parsed = urlparse(cleaned)
            host = (parsed.hostname or "").strip().lower().rstrip(".")
            if not host:
                continue
            port = parsed.port
            if port is not None:
                entry = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
            else:
                entry = host
        else:
            entry = cleaned.rstrip("/")
        if entry and entry not in seen:
            seen.add(entry)
            normalized.append(entry)
    return normalized


def is_openai_host_allowed(host: str, port: int) -> bool:
    """Return True only if `(host, port)` matches an entry in the operator allow-list on disk."""
    allowlist = get_allowed_openai_hosts()
    if not allowlist:
        return False
    host_clean = (host or "").strip().lower().rstrip(".")
    if not host_clean:
        return False
    host_port = f"[{host_clean}]:{int(port)}" if ":" in host_clean else f"{host_clean}:{int(port)}"
    for entry in allowlist:
        if entry == host_clean or entry == host_port:
            return True
    return False


def get_allowed_gguf_roots() -> list[Path]:
    """Allowed roots for GGUF model, mmproj, extra_shards, and draft_model overrides."""
    roots: list[Path] = []
    seen: set[str] = set()

    def _add(p: str | Path | None) -> None:
        if not p:
            return
        try:
            res = Path(os.path.realpath(str(p)))
        except OSError:
            return
        norm = os.path.normcase(str(res))
        if norm not in seen:
            seen.add(norm)
            roots.append(res)

    if folder_paths is not None:
        get_fp = getattr(folder_paths, "get_folder_paths", None)
        if callable(get_fp):
            try:
                for entry in get_fp("llm_gguf") or []:
                    _add(entry)
            except Exception:
                pass
        models_dir = get_comfy_models_dir()
        if models_dir is not None:
            for sub in ("LLM", "llm", "gguf"):
                _add(models_dir / sub)

    for extra in _parse_operator_dir_entries("magnitude_ssd_dir"):
        _add(extra)
    for extra in _parse_operator_dir_entries("allowed_model_dirs", "ZIGGART_ALLOWED_MODEL_DIRS"):
        _add(extra)
    return roots


def get_allowed_magnitude_models() -> list[str]:
    """Return operator-configured Magnitude model IDs from `ziggart_config.json` / env."""
    cfg = load_operator_config()
    raw_items: list[str] = []
    cfg_val = cfg.get("allowed_magnitude_models")
    if isinstance(cfg_val, str) and cfg_val.strip():
        raw_items.extend(cfg_val.replace(";", ",").split(","))
    elif isinstance(cfg_val, list):
        for item in cfg_val:
            if isinstance(item, str) and item.strip():
                raw_items.append(item.strip())

    env_val = os.environ.get("ZIGGART_ALLOWED_MAGNITUDE_MODELS", "")
    if env_val.strip():
        raw_items.extend(env_val.replace(";", ",").split(","))

    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_items:
        cleaned = raw.strip()
        if not cleaned or cleaned.startswith("-") or "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
            continue
        low = cleaned.lower()
        if low not in seen:
            seen.add(low)
            out.append(cleaned)
    return out


def get_allowed_3d_model_dirs() -> list[Path]:
    """Return ONLY operator-configured local directories allowed for 3D model loaders."""
    return _parse_operator_dir_entries("allowed_3d_model_dirs", "ZIGGART_ALLOWED_3D_MODEL_DIRS")


def is_allowed_3d_model_path(
    path: str | Path,
    *,
    allowed_suffixes: tuple[str, ...] = (".vrm", ".glb", ".gltf", ".ply", ".obj"),
) -> bool:
    """Verify that a 3D model file path resolves inside an allowed ComfyUI or operator directory."""
    try:
        resolved = Path(os.path.realpath(str(path)))
    except Exception:
        return False
    if resolved.suffix.lower() not in allowed_suffixes:
        return False

    allowed_roots: list[Path] = [PACK_ROOT]
    if folder_paths is not None:
        for getter in ("get_output_directory", "get_input_directory", "get_temp_directory"):
            fn = getattr(folder_paths, getter, None)
            if callable(fn):
                try:
                    p_str = fn()
                    if p_str:
                        allowed_roots.append(Path(p_str).resolve())
                except Exception:
                    pass
        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            try:
                allowed_roots.append(Path(models_dir).resolve())
            except Exception:
                pass

    allowed_roots.extend(_parse_operator_dir_entries("allowed_3d_model_dirs", "ZIGGART_ALLOWED_3D_MODEL_DIRS"))
    allowed_roots.extend(_parse_operator_dir_entries("allowed_path_roots", "ZIGGART_ALLOWED_PATH_ROOTS"))

    return any(is_path_within_dir(root, resolved) for root in allowed_roots)
