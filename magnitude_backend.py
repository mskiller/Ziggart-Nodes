"""Portable, zero-install Magnitude MoE runtime manager for Ziggart-nodes."""

from __future__ import annotations

import atexit
from collections import deque
import ctypes
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tarfile
import threading
import time
from typing import Any, Callable
import urllib.error
from urllib.parse import urlparse
import urllib.request

if __package__:
    from .ziggart.core.security import (
        PACK_ROOT,
        get_allowed_magnitude_models,
        get_allowed_magnitude_roots,
        get_comfy_models_dir,
        get_operator_binary_path,
        get_operator_magnitude_ssd_dir,
        is_path_within_dir,
        validate_allowed_binary_path,
    )
else:
    from ziggart.core.security import (
        PACK_ROOT,
        get_allowed_magnitude_models,
        get_allowed_magnitude_roots,
        get_comfy_models_dir,
        get_operator_binary_path,
        get_operator_magnitude_ssd_dir,
        is_path_within_dir,
        validate_allowed_binary_path,
    )


class MagnitudeBackendError(RuntimeError):
    """Raised for Magnitude portable runtime, download, storage, or server errors."""


DEFAULT_MAGNITUDE_BIN_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "bin", "magnitude"
)
DEFAULT_MAGNITUDE_HOST = "127.0.0.1"
DEFAULT_MAGNITUDE_PORT = 10100
DEFAULT_MAGNITUDE_ORIGIN = f"http://{DEFAULT_MAGNITUDE_HOST}:{DEFAULT_MAGNITUDE_PORT}"
DEFAULT_MAGNITUDE_API_BASE = f"{DEFAULT_MAGNITUDE_ORIGIN}/inference/v1"

PINNED_MAGNITUDE_RELEASE_TAG = "@magnitudedev/cli@0.3.52"
PINNED_MAGNITUDE_VERSION = "0.3.52"
PINNED_MAGNITUDE_DOWNLOAD_BASE = (
    "https://github.com/magnitudedev/magnitude/releases/download/%40magnitudedev%2Fcli%400.3.52"
)
PINNED_MAGNITUDE_ARTIFACTS: dict[str, dict[str, Any]] = {
    "darwin-arm64": {
        "filename": "magnitude-cli-only-darwin-arm64.tar.gz",
        "bytes": 143256580,
        "sha256": "7148cd85cd2b1e8bab17d4fe800e289369d94bd136aee0c510e26fe67d2d7c65",
    },
    "darwin-x64": {
        "filename": "magnitude-cli-only-darwin-x64.tar.gz",
        "bytes": 148086474,
        "sha256": "9b2ab34a905dc9c9182c7ddc87ff1e15e04e22ed2aa62da341c6b655d8b5f98e",
    },
    "linux-arm64-gnu": {
        "filename": "magnitude-cli-only-linux-arm64-gnu.tar.gz",
        "bytes": 164192770,
        "sha256": "d718dfb5fe5390c3e1d27c41935a153100eccefefee8a0112c76db6b3225ab16",
    },
    "linux-x64-gnu": {
        "filename": "magnitude-cli-only-linux-x64-gnu.tar.gz",
        "bytes": 163641621,
        "sha256": "b58648657031f4d6bbb1c2f32f7b31f2905c57a678966ee2f6d558c7ae0cfeac",
    },
    "windows-arm64-msvc": {
        "filename": "magnitude-cli-only-windows-arm64-msvc.tar.gz",
        "bytes": 163848765,
        "sha256": "aaf6a43839f3abd8f4b0a1462167effba75bb4c670727ee5e64388e677f09aaa",
    },
    "windows-x64-msvc": {
        "filename": "magnitude-cli-only-windows-x64-msvc.tar.gz",
        "bytes": 170598148,
        "sha256": "bb2b5807deef57f82e25af49619e557892511dba59af2bf06c070d967e0f985a",
    },
}
_ALLOWED_DOWNLOAD_HOSTS = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    }
)
_MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety ceiling
_MIN_FREE_SSD_BYTES_FOR_PULL = 4 * 1024 * 1024 * 1024  # 4 GiB minimum free guard

CUSTOM_MAGNITUDE_PRESET = "[Custom / Local GGUF / HuggingFace Repo]"

MAGNITUDE_CATALOG_PRESETS: dict[str, dict[str, Any]] = {
    "Qwen4 35B-A3B (MoE · Vision + Chat)": {
        "id": "qwen4-35b-a3b",
        "modalities": ("text", "image"),
        "description": "35B total / 3B active multimodal MoE (1M ctx, fast SSD streaming).",
    },
    "Gemma 4 26B-A4B (MoE · Vision + Chat)": {
        "id": "gemma-4-26b-a4b",
        "modalities": ("text", "image"),
        "description": "Google Gemma 4 26B total / 4B active multimodal MoE.",
    },
    "Qwen3.8 Flash Next 180B-A6B (MoE · Vision + Chat)": {
        "id": "qwen3.8-flash-next",
        "modalities": ("text", "image"),
        "description": "180B total / 6B active frontier multimodal MoE (256K ctx).",
    },
    "Nemotron 3.5 Super VL 120B-A12B (MoE · Vision + Chat)": {
        "id": "nemotron-3.5-super-vl",
        "modalities": ("text", "image"),
        "description": "NVIDIA 120B total / 12B active hybrid MoE VLM for vision/GUI/docs (1M ctx).",
    },
    "GLM-5.3 Flash 321B-A18B (MoE · Vision + Chat)": {
        "id": "glm-5.3-flash",
        "modalities": ("text", "image"),
        "description": "Z.ai 321B total / 18B active multimodal MoE (1M ctx).",
    },
    "Inkling 2 Small (MoE · Vision + Chat)": {
        "id": "inkling-2-small",
        "modalities": ("text", "image"),
        "description": "Magnitude Inkling 2 multimodal model.",
    },
    "DeepSeek V4.1 Flash (MoE · Text Chat Only)": {
        "id": "deepseek-v4.1-flash",
        "modalities": ("text",),
        "description": "DeepSeek V4.1 Flash reasoning MoE (text-only chat & prompt writing).",
    },
    "NemoChonk-Nano 95B-A7B Uncensored Q4 (MoE · HF)": {
        "id": "AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF:Q4_K_M",
        "modalities": (),
        "description": "Mistral 5 Nano 95B total / 6.7B active uncensored MoE (~59 GB Q4_K_M, SSD streaming; add mmproj locally for vision).",
    },
    "Muse-Glimmer 1.5 30B Uncensored (Dense · Vision + Chat)": {
        "id": "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M",
        "modalities": (),
        "description": "Meta Muse-Glimmer 1.5 30B uncensored multimodal dense model (ATEM reasoning, 1M ctx, DFlash2).",
    },
    CUSTOM_MAGNITUDE_PRESET: {
        "id": "",
        "modalities": (),
        "description": "Use custom_model_id (catalog ID, HF owner/repo[:QUANT], or local GGUF name).",
    },
}

_KNOWN_TEXT_ONLY_MODEL_HINTS = (
    "deepseek-v4",
    "deepseek-r1",
    "deepseek-v3",
    "qwen3-coder",
)

_DOWNLOAD_LOCK = threading.Lock()


def _magnitude_exe_name() -> str:
    return "magnitude.exe" if os.name == "nt" else "magnitude"


def get_magnitude_host_triple(
    system: str | None = None,
    machine: str | None = None,
) -> str:
    """Return Magnitude's release host triple for the current (or given) OS and CPU arch."""
    os_name = (system or platform.system() or "").strip().lower()
    arch_raw = (machine or platform.machine() or "").strip().lower()

    if arch_raw in ("amd64", "x86_64", "x64"):
        arch = "x64"
    elif arch_raw in ("arm64", "aarch64"):
        arch = "arm64"
    else:
        raise MagnitudeBackendError(
            f"Unsupported CPU architecture for Magnitude: '{arch_raw or 'unknown'}'. "
            "Supported architectures are x64 and arm64."
        )

    if os_name == "windows":
        return f"windows-{arch}-msvc"
    if os_name == "linux":
        return f"linux-{arch}-gnu"
    if os_name == "darwin":
        return f"darwin-{arch}"
    raise MagnitudeBackendError(
        f"Unsupported operating system for Magnitude: '{os_name or 'unknown'}'. "
        "Supported operating systems are Windows, Linux, and macOS."
    )


def _validate_https_url(url: str) -> str:
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").strip().lower()
    if parsed.scheme != "https" or not host:
        raise MagnitudeBackendError(f"Blocked non-HTTPS Magnitude download URL: '{cleaned}'")
    if host not in _ALLOWED_DOWNLOAD_HOSTS:
        raise MagnitudeBackendError(
            f"Blocked unexpected Magnitude download host '{host}' in URL '{cleaned}'."
        )
    return cleaned


def _validate_archive_relpath(raw_name: str) -> list[str]:
    if not raw_name or "\x00" in raw_name:
        raise MagnitudeBackendError(f"Blocked unsafe archive entry name: {raw_name!r}")
    if raw_name.startswith(("/", "\\")) or Path(raw_name).is_absolute():
        raise MagnitudeBackendError(f"Blocked absolute archive entry path: {raw_name!r}")
    normalized = raw_name.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts) or any(":" in p for p in parts):
        raise MagnitudeBackendError(f"Blocked archive path traversal entry: {raw_name!r}")
    return parts


def _safe_extract_tar_gz(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            parts = _validate_archive_relpath(member.name)
            if not parts:
                continue
            target_path = (dest_resolved / Path(*parts)).resolve()
            if not target_path.is_relative_to(dest_resolved):
                raise MagnitudeBackendError(f"Blocked unsafe tar entry path: {member.name}")
            if member.issym() or member.islnk():
                raise MagnitudeBackendError(
                    f"Blocked unsafe tar link entry in Magnitude archive: {member.name}"
                )
            if member.isdir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise MagnitudeBackendError(
                    f"Blocked unsupported tar entry type for: {member.name}"
                )
            target_path.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, open(target_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            if os.name != "nt" and member.mode:
                try:
                    os.chmod(target_path, member.mode & 0o777)
                except OSError:
                    pass


def find_magnitude_binary(custom_path: str = "") -> str:
    """
    Locate a trusted Magnitude CLI executable in strict priority order:
    1. Validated custom_path (must reside inside DEFAULT_MAGNITUDE_BIN_DIR or match
       the operator-configured path from ziggart_config.json / ZIGGART_MAGNITUDE_PATH;
       arbitrary workflow-supplied executables raise MagnitudeBackendError)
    2. Operator-configured path on disk (ziggart_config.json / ZIGGART_MAGNITUDE_PATH)
    3. Portable plugin-local bin/magnitude/cli/current -> bin/magnitude/cli/<ver>/magnitude(.exe)
       (auto-migrating legacy bin/magnitude/<ver>/ layout inside bin/magnitude/)
    4. Direct bin/magnitude/magnitude(.exe) or bin/magnitude/bin/magnitude(.exe)
    Returns empty string if not found.
    """
    exe_name = _magnitude_exe_name()
    exe_names = (
        ("magnitude.exe", "magnitude")
        if os.name == "nt"
        else ("magnitude", "magnitude.exe")
    )
    op_path = get_operator_binary_path("magnitude")

    if "\x00" in (custom_path or ""):
        raise MagnitudeBackendError("Binary path contains null bytes.")
    cleaned_custom = (custom_path or "").strip().strip('"')
    if cleaned_custom:
        try:
            validated_custom = validate_allowed_binary_path(
                cleaned_custom,
                allowed_bin_dir=DEFAULT_MAGNITUDE_BIN_DIR,
                operator_path=op_path,
                exe_names=exe_names,
            )
        except PermissionError as exc:
            raise MagnitudeBackendError(str(exc)) from exc
        if validated_custom and os.path.isfile(validated_custom):
            return os.path.abspath(validated_custom)

    if op_path and "\x00" not in op_path:
        op_cand = Path(os.path.expanduser(op_path))
        if op_cand.is_dir():
            op_cand = op_cand / exe_name
        try:
            op_resolved = str(Path(os.path.realpath(str(op_cand))))
        except OSError:
            op_resolved = ""
        if op_resolved and os.path.isfile(op_resolved):
            return os.path.abspath(op_resolved)

    bin_root = Path(DEFAULT_MAGNITUDE_BIN_DIR)
    cli_root = bin_root / "cli"
    cli_current = cli_root / "current"
    candidates: list[str] = []
    if cli_current.is_file():
        try:
            ver = cli_current.read_text(encoding="utf-8").strip()
            if ver and "/" not in ver and "\\" not in ver and ".." not in ver:
                candidates.append(str(cli_root / ver / exe_name))
        except OSError:
            pass

    # Auto-migrate legacy bin/magnitude/<version>/ layout to bin/magnitude/cli/<version>/
    # (Magnitude's standalone check requires the parent of <version>/ to be named 'cli').
    legacy_current = bin_root / "current"
    if legacy_current.is_file():
        try:
            ver = legacy_current.read_text(encoding="utf-8").strip()
            if ver and "/" not in ver and "\\" not in ver and ".." not in ver:
                legacy_ver_dir = bin_root / ver
                target_ver_dir = cli_root / ver
                if (
                    is_path_within_dir(bin_root, legacy_ver_dir)
                    and is_path_within_dir(bin_root, target_ver_dir)
                    and (legacy_ver_dir / exe_name).is_file()
                ):
                    cli_root.mkdir(parents=True, exist_ok=True)
                    if not (target_ver_dir / exe_name).is_file():
                        if target_ver_dir.exists():
                            shutil.rmtree(target_ver_dir, ignore_errors=True)
                        shutil.move(str(legacy_ver_dir), str(target_ver_dir))
                    tmp_cur = cli_root / f".current-{os.getpid()}.tmp"
                    tmp_cur.write_text(f"{ver}\n", encoding="utf-8")
                    os.replace(str(tmp_cur), str(cli_current))
                    try:
                        legacy_current.unlink()
                    except OSError:
                        pass
                    candidates.append(str(target_ver_dir / exe_name))
        except OSError:
            pass

    candidates.append(str(bin_root / exe_name))
    candidates.append(str(bin_root / "bin" / exe_name))

    for cand in candidates:
        if cand and os.path.isfile(cand):
            try:
                resolved_cand = os.path.realpath(cand)
            except OSError:
                continue
            if is_path_within_dir(bin_root, resolved_cand) and os.path.isfile(resolved_cand):
                return os.path.abspath(resolved_cand)

    return ""


def _http_download_to_file(
    url: str,
    dest_file: Path,
    *,
    timeout: float = 300.0,
    max_bytes: int = _MAX_ARCHIVE_BYTES,
) -> tuple[int, str]:
    safe_url = _validate_https_url(url)
    req = urllib.request.Request(
        safe_url,
        headers={"User-Agent": "Ziggart-Nodes/1.15 (ComfyUI Magnitude Runtime)"},
    )
    hasher = hashlib.sha256()
    total = 0
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest_file, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise MagnitudeBackendError(
                    f"Archive download from '{safe_url}' exceeded safety limit ({max_bytes} bytes)."
                )
            hasher.update(chunk)
            out.write(chunk)
    return total, hasher.hexdigest().lower()


def download_magnitude_runtime(
    dest_dir: str | Path | None = None,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> str:
    """
    Download, verify (hardcoded pinned SHA-256 + exact byte length), and extract the
    pinned `magnitude-cli-only-<host>.tar.gz` release into `Ziggart-nodes/bin/magnitude/`.
    Returns the absolute path to the installed `magnitude(.exe)` binary.
    """
    log = progress_cb or (lambda msg: logging.info("[Ziggart Magnitude] %s", msg))
    target_root = Path(dest_dir) if dest_dir is not None else Path(DEFAULT_MAGNITUDE_BIN_DIR)
    host = get_magnitude_host_triple()
    artifact_meta = PINNED_MAGNITUDE_ARTIFACTS.get(host)
    if not isinstance(artifact_meta, dict):
        raise MagnitudeBackendError(
            f"No pinned Magnitude release artifact is available for host '{host}'."
        )
    version = PINNED_MAGNITUDE_VERSION
    if not version or not re.match(r"^[0-9A-Za-z._+-]{1,96}$", version) or ".." in version:
        raise MagnitudeBackendError(f"Invalid pinned Magnitude version: {version!r}")

    expected_filename = str(artifact_meta.get("filename") or "").strip()
    if not expected_filename or "/" in expected_filename or "\\" in expected_filename or ".." in expected_filename:
        raise MagnitudeBackendError(f"Invalid pinned Magnitude filename for '{host}': {expected_filename!r}")
    expected_sha = str(artifact_meta.get("sha256") or "").strip().lower()
    expected_bytes = int(artifact_meta.get("bytes") or 0)
    if not re.match(r"^[a-f0-9]{64}$", expected_sha):
        raise MagnitudeBackendError(f"Pinned metadata has invalid SHA-256 for '{expected_filename}'.")
    if expected_bytes <= 0 or expected_bytes > _MAX_ARCHIVE_BYTES:
        raise MagnitudeBackendError(f"Pinned metadata has invalid byte size for '{expected_filename}'.")

    archive_url = _validate_https_url(f"{PINNED_MAGNITUDE_DOWNLOAD_BASE}/{expected_filename}")
    exe_name = _magnitude_exe_name()

    with _DOWNLOAD_LOCK:
        # Magnitude's standalone runtime check requires .../cli/<version>/magnitude(.exe)
        cli_root = target_root / "cli"
        version_dir = cli_root / version
        existing_exe = version_dir / exe_name
        if existing_exe.is_file():
            cli_root.mkdir(parents=True, exist_ok=True)
            (cli_root / "current").write_text(f"{version}\n", encoding="utf-8")
            return str(existing_exe.resolve())

        cli_root.mkdir(parents=True, exist_ok=True)
        staging_dir = cli_root / f".staging-{version}-{os.getpid()}"
        archive_file = cli_root / f".download-{version}-{os.getpid()}.tar.gz"
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        if archive_file.exists():
            archive_file.unlink(missing_ok=True)

        try:
            log(
                f"Downloading pinned Magnitude {version} ({PINNED_MAGNITUDE_RELEASE_TAG}) "
                f"portable CLI for {host} ({expected_bytes / (1024 * 1024):.1f} MB)..."
            )
            actual_bytes, actual_sha = _http_download_to_file(
                archive_url, archive_file, timeout=300.0, max_bytes=_MAX_ARCHIVE_BYTES
            )
            if actual_bytes != expected_bytes:
                raise MagnitudeBackendError(
                    f"Download size mismatch for '{expected_filename}': "
                    f"expected {expected_bytes} bytes, got {actual_bytes}."
                )
            if actual_sha != expected_sha:
                raise MagnitudeBackendError(
                    f"SHA-256 verification failed for '{expected_filename}': "
                    f"expected {expected_sha}, got {actual_sha}."
                )

            staging_dir.mkdir(parents=True, exist_ok=True)
            log(f"Extracting Magnitude {version} into {version_dir}...")
            _safe_extract_tar_gz(archive_file, staging_dir)

            staged_exe = staging_dir / exe_name
            if not staged_exe.is_file():
                # Check one level nested (e.g. bin/magnitude)
                nested = list(staging_dir.rglob(exe_name))
                if nested and nested[0].is_file():
                    staged_exe = nested[0]
                else:
                    raise MagnitudeBackendError(
                        f"Extracted Magnitude archive is missing expected executable '{exe_name}'."
                    )

            if version_dir.exists():
                shutil.rmtree(version_dir, ignore_errors=True)
            shutil.move(str(staging_dir), str(version_dir))
            final_rel = staged_exe.relative_to(staging_dir)
            final_exe = version_dir / final_rel

            tmp_current = cli_root / f".current-{os.getpid()}.tmp"
            tmp_current.write_text(f"{version}\n", encoding="utf-8")
            os.replace(str(tmp_current), str(cli_root / "current"))
            log(f"Magnitude {version} portable runtime ready at {final_exe}.")
            return str(final_exe.resolve())
        finally:
            if archive_file.exists():
                try:
                    archive_file.unlink()
                except OSError:
                    pass
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)


def _discover_comfy_models_root() -> Path | None:
    return get_comfy_models_dir()


def _discover_default_local_gguf_dirs() -> list[str]:
    dirs: list[str] = []
    models_root = _discover_comfy_models_root()
    if models_root is not None:
        for sub in ("LLM", "llm", "clip", "text_encoders", "gguf"):
            cand = models_root / sub
            if cand.is_dir():
                resolved = str(Path(os.path.realpath(str(cand))))
                if is_path_within_dir(models_root, resolved) and resolved not in dirs:
                    dirs.append(resolved)
    return dirs


def _is_magnitude_path_allowed(candidate: str | Path, allowed_roots: list[Path] | None = None) -> bool:
    roots = allowed_roots if allowed_roots is not None else get_allowed_magnitude_roots()
    return any(is_path_within_dir(root, candidate) for root in roots)


def resolve_ssd_root(ssd_models_dir: str = "") -> Path:
    """
    Resolve the confined NVMe SSD root directory used for Magnitude models, cache, and config.
    Workflow-provided paths must remain inside ComfyUI's `models/` directory (or
    `PACK_ROOT/.cache/magnitude` when running standalone) or an operator-configured directory
    in `ziggart_config.json` / `ZIGGART_ALLOWED_MODEL_DIRS`.
    """
    if "\x00" in (ssd_models_dir or ""):
        raise MagnitudeBackendError("Blocked ssd_models_dir: path contains null bytes.")

    models_root = _discover_comfy_models_root()
    default_base = (
        (models_root / "magnitude").resolve()
        if models_root is not None
        else (PACK_ROOT / ".cache" / "magnitude").resolve()
    )
    cleaned = (ssd_models_dir or "").strip().strip('"')
    if not cleaned:
        op_ssd = get_operator_magnitude_ssd_dir()
        if op_ssd and "\x00" not in op_ssd:
            return Path(os.path.realpath(os.path.expandvars(os.path.expanduser(op_ssd))))
        return default_base

    cand = Path(os.path.expanduser(cleaned))
    if not cand.is_absolute():
        anchor = models_root if models_root is not None else (PACK_ROOT / ".cache" / "magnitude")
        cand = anchor / cand
    resolved = Path(os.path.realpath(str(cand)))
    allowed_roots = get_allowed_magnitude_roots()
    if not _is_magnitude_path_allowed(resolved, allowed_roots):
        raise MagnitudeBackendError(
            f"Blocked ssd_models_dir '{cleaned}': Magnitude storage must stay inside "
            "ComfyUI's models/ directory (or an operator-configured directory in "
            "ziggart_config.json / ZIGGART_ALLOWED_MODEL_DIRS)."
        )
    return resolved


_SPLIT_GGUF_RE = re.compile(
    r"^(?P<base>.+?)-(?P<part>\d{4,5})-of-(?P<total>\d{4,5})\.gguf$",
    re.IGNORECASE,
)


def _format_human_size(num_bytes: int) -> str:
    if num_bytes >= 1024**3:
        return f"{num_bytes / (1024**3):.1f} GB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / (1024**2):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def resolve_local_gguf_folder(local_gguf_dir: str = "", ssd_models_dir: str = "") -> str:
    """
    Resolve a confined local GGUF folder path. Supports:
    - Direct absolute path in `local_gguf_dir` inside allowed roots
    - Relative subfolder name in `local_gguf_dir` resolved under `ssd_models_dir`
      (or ComfyUI `models/` / `PACK_ROOT/.cache/magnitude` when `ssd_models_dir` is blank)
    - Fallback to `ssd_models_dir` if `local_gguf_dir` is empty
    Raises MagnitudeBackendError if any path escapes allowed Magnitude roots.
    """
    if "\x00" in (local_gguf_dir or "") or "\x00" in (ssd_models_dir or ""):
        raise MagnitudeBackendError("Blocked local GGUF path: path contains null bytes.")

    cleaned_local = (local_gguf_dir or "").strip().strip('"')
    cleaned_ssd = (ssd_models_dir or "").strip().strip('"')
    allowed_roots = get_allowed_magnitude_roots()

    validated_ssd: Path | None = None
    if cleaned_ssd:
        validated_ssd = resolve_ssd_root(cleaned_ssd)

    if cleaned_local:
        local_cand = Path(os.path.expanduser(cleaned_local))
        if local_cand.is_absolute():
            resolved = Path(os.path.realpath(str(local_cand)))
            if not _is_magnitude_path_allowed(resolved, allowed_roots):
                raise MagnitudeBackendError(
                    f"Blocked local_gguf_dir '{cleaned_local}': path must stay inside "
                    "ComfyUI's models/ directory (or an operator-configured directory in "
                    "ziggart_config.json / ZIGGART_ALLOWED_MODEL_DIRS)."
                )
            return str(resolved)

        if validated_ssd is not None:
            combined = Path(os.path.realpath(str(validated_ssd / local_cand)))
            if not _is_magnitude_path_allowed(combined, allowed_roots):
                raise MagnitudeBackendError(
                    f"Blocked local_gguf_dir '{cleaned_local}': path escapes allowed "
                    "Magnitude roots."
                )
            return str(combined)

        models_root = _discover_comfy_models_root()
        anchor = models_root if models_root is not None else (PACK_ROOT / ".cache" / "magnitude")
        combined = Path(os.path.realpath(str(anchor / local_cand)))
        if not _is_magnitude_path_allowed(combined, allowed_roots):
            raise MagnitudeBackendError(
                f"Blocked local_gguf_dir '{cleaned_local}': path escapes allowed "
                "Magnitude roots."
            )
        if not combined.is_dir():
            op_ssd = get_operator_magnitude_ssd_dir()
            if op_ssd and "\x00" not in op_ssd:
                op_base = Path(os.path.realpath(os.path.expandvars(os.path.expanduser(op_ssd))))
                op_combined = Path(os.path.realpath(str(op_base / local_cand)))
                if _is_magnitude_path_allowed(op_combined, allowed_roots) and op_combined.is_dir():
                    return str(op_combined)
        return str(combined)

    if validated_ssd is not None:
        return str(validated_ssd)
    return ""


def scan_local_gguf_folder(folder_path: str, *, max_depth: int = 3) -> list[dict[str, Any]]:
    """
    Recursively scan a confined `folder_path` for local `.gguf` models (grouping multi-part
    split GGUFs like `*-00001-of-00002.gguf` into one entry and pairing sibling `mmproj*.gguf`
    projectors for vision detection). Returns entries sorted alphabetically by model_name.
    """
    if "\x00" in (folder_path or ""):
        raise MagnitudeBackendError("Blocked local GGUF folder: path contains null bytes.")
    cleaned = (folder_path or "").strip().strip('"')
    if not cleaned:
        return []
    root_resolved = Path(os.path.realpath(os.path.expanduser(cleaned)))
    allowed_roots = get_allowed_magnitude_roots()
    if not _is_magnitude_path_allowed(root_resolved, allowed_roots):
        raise MagnitudeBackendError(
            f"Blocked local GGUF folder '{cleaned}': path must stay inside "
            "ComfyUI's models/ directory (or an operator-configured directory in "
            "ziggart_config.json / ZIGGART_ALLOWED_MODEL_DIRS)."
        )
    if not root_resolved.is_dir():
        raise MagnitudeBackendError(f"Local GGUF folder does not exist: '{cleaned}'")

    mmproj_by_dir: dict[Path, list[Path]] = {}
    grouped_models: dict[tuple[Path, str], dict[str, Any]] = {}

    def _walk(cur_dir: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = sorted(cur_dir.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for entry in entries:
            if entry.is_symlink():
                try:
                    if not is_path_within_dir(root_resolved, entry):
                        continue
                except OSError:
                    continue
            if entry.is_dir():
                if entry.name.startswith("."):
                    continue
                _walk(entry, depth + 1)
                continue
            if not entry.is_file() or entry.suffix.lower() != ".gguf":
                continue

            name_low = entry.name.lower()
            if "mmproj" in name_low:
                mmproj_by_dir.setdefault(cur_dir, []).append(entry)
                continue

            split_match = _SPLIT_GGUF_RE.match(entry.name)
            if split_match:
                base_name = split_match.group("base")
                part_num = int(split_match.group("part"))
            else:
                base_name = entry.stem
                part_num = 1

            try:
                fsize = entry.stat().st_size
            except OSError:
                fsize = 0

            key = (cur_dir, base_name)
            rec = grouped_models.get(key)
            if rec is None:
                grouped_models[key] = {
                    "model_name": base_name,
                    "folder": str(cur_dir.resolve()),
                    "primary_file": str(entry.resolve()),
                    "primary_part": part_num,
                    "files": [str(entry.resolve())],
                    "shard_count": 1,
                    "total_bytes": fsize,
                }
            else:
                rec["files"].append(str(entry.resolve()))
                rec["shard_count"] += 1
                rec["total_bytes"] += fsize
                if part_num < rec["primary_part"]:
                    rec["primary_part"] = part_num
                    rec["primary_file"] = str(entry.resolve())

    _walk(root_resolved, 0)

    results: list[dict[str, Any]] = []
    for (parent_dir, base_name), rec in grouped_models.items():
        mmproj_candidates = mmproj_by_dir.get(parent_dir, [])
        paired_mmproj = ""
        if mmproj_candidates:
            # Prefer an mmproj whose filename shares the model base prefix
            base_low = base_name.lower()
            exact_prefix = [p for p in mmproj_candidates if base_low in p.name.lower()]
            chosen = exact_prefix[0] if exact_prefix else mmproj_candidates[0]
            paired_mmproj = str(chosen.resolve())

        has_vision = bool(paired_mmproj)
        size_label = _format_human_size(int(rec["total_bytes"]))
        tags: list[str] = []
        if has_vision:
            tags.append("Vision")
        if int(rec["shard_count"]) > 1:
            tags.append(f"{rec['shard_count']} shards")
        tags.append(size_label)
        display_label = f"{base_name} [{' · '.join(tags)}]"

        results.append(
            {
                "model_name": base_name,
                "display_label": display_label,
                "folder": rec["folder"],
                "primary_file": rec["primary_file"],
                "mmproj_file": paired_mmproj,
                "has_vision": has_vision,
                "shard_count": int(rec["shard_count"]),
                "total_bytes": int(rec["total_bytes"]),
            }
        )

    results.sort(key=lambda item: item["model_name"].lower())
    return results


def prepare_magnitude_env(
    ssd_models_dir: str = "",
    local_gguf_dir: str = "",
) -> tuple[dict[str, str], Path]:
    """
    Prepare confined portable SSD storage layout, merge `<ssd_root>/.magnitude/config.json`
    non-destructively (filtering model directory entries to allowed roots), and return
    `(subprocess_env, ssd_root)`.
    """
    ssd_root = resolve_ssd_root(ssd_models_dir)
    allowed_roots = get_allowed_magnitude_roots()

    def _confine_dir_entry(raw_entry: Any) -> str:
        if not isinstance(raw_entry, str):
            return ""
        text = raw_entry.strip()
        if not text or "\x00" in text:
            return ""
        try:
            res = Path(os.path.realpath(os.path.expanduser(text)))
        except OSError:
            return ""
        return str(res) if _is_magnitude_path_allowed(res, allowed_roots) else ""

    models_store = ssd_root / "models"
    cfg_dir = ssd_root / ".magnitude"
    cfg_file = cfg_dir / "config.json"

    models_store.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)

    existing_cfg: dict[str, Any] = {}
    if cfg_file.is_file():
        try:
            loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_cfg = loaded
        except Exception:
            existing_cfg = {}

    extra_dirs: list[str] = []
    for raw_existing in existing_cfg.get("extraModelDirs") or []:
        norm = _confine_dir_entry(raw_existing)
        if norm and norm not in extra_dirs:
            extra_dirs.append(norm)

    resolved_local = resolve_local_gguf_folder(local_gguf_dir, ssd_models_dir)
    has_explicit_local = False
    if resolved_local:
        local_path = Path(resolved_local)
        if local_path.is_dir():
            s = _confine_dir_entry(str(local_path))
            if s and s not in extra_dirs:
                extra_dirs.append(s)
            has_explicit_local = True
            # Also add parent folder if user pointed directly at a single model subfolder
            if (ssd_models_dir or "").strip().strip('"'):
                ssd_p = resolve_ssd_root(ssd_models_dir)
                if ssd_p.is_dir():
                    ssd_s = _confine_dir_entry(str(ssd_p))
                    if ssd_s and ssd_s not in extra_dirs:
                        extra_dirs.append(ssd_s)

    if not has_explicit_local:
        for comfy_dir in _discover_default_local_gguf_dirs():
            confined = _confine_dir_entry(comfy_dir)
            if confined and confined not in extra_dirs:
                extra_dirs.append(confined)

    models_section = existing_cfg.get("models")
    if not isinstance(models_section, dict):
        models_section = {}
    merged_model_paths: list[str] = []
    for p in models_section.get("paths") or []:
        norm_p = _confine_dir_entry(p)
        if norm_p and norm_p not in merged_model_paths:
            merged_model_paths.append(norm_p)
    for d in extra_dirs:
        if d not in merged_model_paths:
            merged_model_paths.append(d)
    models_section["paths"] = merged_model_paths

    existing_cfg["autoDownloadUpdates"] = False
    existing_cfg["modelsDirectory"] = str(models_store.resolve())
    existing_cfg["extraModelDirs"] = extra_dirs
    existing_cfg["models"] = models_section

    tmp_cfg = cfg_dir / f".config-{os.getpid()}.tmp"
    tmp_cfg.write_text(json.dumps(existing_cfg, indent=2) + "\n", encoding="utf-8")
    os.replace(str(tmp_cfg), str(cfg_file))

    env = dict(os.environ)
    if os.name == "nt":
        env["USERPROFILE"] = str(ssd_root)
        # Preserve LOCALAPPDATA / APPDATA / SystemRoot / CUDA_PATH so NVIDIA drivers work cleanly
        drive, tail = os.path.splitdrive(str(ssd_root))
        if drive:
            env["HOMEDRIVE"] = drive
            env["HOMEPATH"] = tail or "\\"
    else:
        env["HOME"] = str(ssd_root)
    env["MAGNITUDE_HOME"] = str(cfg_dir)
    env["MAGNITUDE_MODELS_DIR"] = str(models_store.resolve())
    return env, ssd_root


def _validate_magnitude_cli_arg(model_id: str) -> str:
    """Reject empty, control-char, or flag-like (`-...`) Magnitude CLI model arguments."""
    cleaned = str(model_id or "").strip()
    if not cleaned:
        raise MagnitudeBackendError("Requested Magnitude model_id is empty.")
    if "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
        raise MagnitudeBackendError("Magnitude model_id contains invalid control characters.")
    if cleaned.startswith("-"):
        raise MagnitudeBackendError(
            "Invalid Magnitude model_id: model identifiers cannot start with '-'."
        )
    return cleaned


def validate_magnitude_model_id(model_id: str) -> str:
    """
    Validate that *model_id* is safe (no leading `-`, null bytes, or newlines) AND
    matches either a curated catalog entry in `MAGNITUDE_CATALOG_PRESETS` or an
    operator-configured entry in `allowed_magnitude_models` (`ziggart_config.json` /
    `ZIGGART_ALLOWED_MAGNITUDE_MODELS`).
    """
    cleaned = _validate_magnitude_cli_arg(model_id)
    allowed_low = {
        str(entry["id"]).strip().lower()
        for entry in MAGNITUDE_CATALOG_PRESETS.values()
        if entry.get("id")
    }
    for op_model in get_allowed_magnitude_models():
        allowed_low.add(op_model.strip().lower())
    if cleaned.lower() not in allowed_low:
        raise MagnitudeBackendError(
            f"Blocked unapproved Magnitude model ID '{cleaned}'. "
            "Only curated catalog models or IDs listed in 'allowed_magnitude_models' in "
            "ziggart_config.json on disk are allowed."
        )
    return cleaned


def resolve_preset_model_id(model_preset: str, custom_model_id: str = "") -> str:
    """Resolve effective Magnitude model identifier (`custom_model_id` overrides `model_preset`)."""
    custom = (custom_model_id or "").strip()
    if custom:
        return validate_magnitude_model_id(custom)
    entry = MAGNITUDE_CATALOG_PRESETS.get(model_preset)
    if entry and entry.get("id"):
        return str(entry["id"])
    raise MagnitudeBackendError(
        "No Magnitude model specified. Choose a preset from model_preset or enter an "
        "approved model ID in custom_model_id (see 'allowed_magnitude_models' in ziggart_config.json)."
    )


def model_supports_vision(
    model_id: str,
    input_modalities: tuple[str, ...] | list[str] | None = None,
) -> bool:
    """
    Return False only when the model explicitly reports text-only modalities or
    matches a known text-only MoE preset. Returns True when vision is supported
    or unknown (let server decide for custom GGUFs with mmproj).
    """
    if input_modalities:
        normalized = {str(m).strip().lower() for m in input_modalities if str(m).strip()}
        if normalized:
            return bool(normalized & {"image", "vision", "video", "multimodal"})
    low = (model_id or "").strip().lower()
    if any(hint in low for hint in _KNOWN_TEXT_ONLY_MODEL_HINTS):
        return False
    return True


def _normalize_model_match_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (value or "").strip().lower())


def _extract_modalities(entry: dict[str, Any]) -> tuple[str, ...]:
    raw = entry.get("input_modalities") or entry.get("modalities")
    if isinstance(raw, (list, tuple)) and raw:
        return tuple(str(x).strip().lower() for x in raw if str(x).strip())
    arch = entry.get("architecture")
    if isinstance(arch, dict):
        arch_mods = arch.get("input_modalities") or arch.get("modalities")
        if isinstance(arch_mods, (list, tuple)) and arch_mods:
            return tuple(str(x).strip().lower() for x in arch_mods if str(x).strip())
    caps = entry.get("capabilities")
    if isinstance(caps, dict):
        if caps.get("vision") is True or caps.get("image") is True:
            return ("text", "image")
        if caps.get("vision") is False:
            return ("text",)
    return ()


_CREATE_SUSPENDED = 0x00000004
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


if os.name == "nt":
    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]


class _WindowsJobObject:
    """
    Holds a Windows Job Object configured with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.
    Required by `magnitude.exe serve` on Windows (`native.guardParent(0)`) so
    `magnitude-service.exe` and its workers are guaranteed to terminate if ComfyUI
    stops or crashes. Safely no-ops on non-Windows platforms.
    """

    def __init__(self) -> None:
        self.handle: int = 0
        if os.name != "nt":
            return
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        kernel32.SetInformationJobObject.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        kernel32.SetInformationJobObject.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int

        h_job = kernel32.CreateJobObjectW(None, None)
        if not h_job:
            return
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(
            h_job,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            kernel32.CloseHandle(h_job)
            return
        self.handle = int(h_job)

    def assign_and_resume(self, proc: Any) -> bool:
        """Assign a suspended Popen process to this Job Object, then resume it."""
        if os.name != "nt":
            return False
        raw_handle = getattr(proc, "_handle", None)
        if not isinstance(raw_handle, int) or isinstance(raw_handle, bool) or raw_handle <= 0:
            return False
        proc_handle = int(raw_handle)

        assigned = False
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel32.AssignProcessToJobObject.restype = ctypes.c_int

        ntdll = ctypes.WinDLL("ntdll", use_last_error=True)
        ntdll.NtResumeProcess.argtypes = [ctypes.c_void_p]
        ntdll.NtResumeProcess.restype = ctypes.c_long

        try:
            if self.handle:
                assigned = bool(
                    kernel32.AssignProcessToJobObject(
                        ctypes.c_void_p(self.handle),
                        ctypes.c_void_p(proc_handle),
                    )
                )
        finally:
            # Always resume the suspended child so it can never stay frozen
            ntdll.NtResumeProcess(ctypes.c_void_p(proc_handle))
        return assigned

    def close(self, *, terminate: bool = True) -> None:
        h = self.handle
        self.handle = 0
        if os.name != "nt" or not h:
            return
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.TerminateJobObject.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int
        try:
            if terminate:
                kernel32.TerminateJobObject(ctypes.c_void_p(h), 0)
        except Exception:
            pass
        try:
            kernel32.CloseHandle(ctypes.c_void_p(h))
        except Exception:
            pass


_SERVABLE_CLI_TAGS = frozenset(
    {
        "ready",
        "servable",
        "available",
        "loaded",
        "unloaded",
        "stopped",
        "idle",
        "can_serve",
        "canserve",
    }
)


def _format_cli_serving_state(cli_hit: dict[str, Any]) -> tuple[str, str]:
    """Extract `(tag, detail)` from a Magnitude CLI inventory model entry."""
    state = cli_hit.get("servingState")
    if not isinstance(state, dict):
        state = {}
    tag = str(state.get("_tag") or "").strip()
    detail_parts: list[str] = []
    seen_vals: set[str] = set()
    diag_keys = (
        "reason",
        "message",
        "error",
        "detail",
        "details",
        "cause",
        "code",
        "unservableReason",
        "fitReason",
    )
    for src in (state, cli_hit):
        for key in diag_keys:
            val = src.get(key)
            if val is None or val == "":
                continue
            text = str(val).strip() if isinstance(val, (str, int, float, bool)) else json.dumps(val, ensure_ascii=False)
            if text and text not in seen_vals:
                seen_vals.add(text)
                detail_parts.append(f"{key}={text}")
    if not detail_parts:
        extra = {k: v for k, v in state.items() if k != "_tag" and v is not None and v != ""}
        if extra:
            detail_parts.append(json.dumps(extra, ensure_ascii=False))
    detail = "; ".join(detail_parts)
    if len(detail) > 300:
        detail = detail[:297] + "..."
    return tag, detail


def _extract_installed_magnitude_version(binary_path: str) -> str:
    """Return `<version>` from `.../cli/<version>/magnitude(.exe)` if present, else ''."""
    cleaned = (binary_path or "").strip()
    if not cleaned:
        return ""
    p = Path(cleaned)
    parent = p.parent
    grandparent = parent.parent
    if grandparent.name.lower() == "cli" and parent.name:
        return parent.name
    return ""


def _parse_version_tuple(version: str) -> tuple[int, ...] | None:
    parts = (version or "").strip().split(".")
    if not parts or not all(p.isdigit() for p in parts):
        return None
    return tuple(int(p) for p in parts)


def _is_portable_managed_binary(binary_path: str) -> bool:
    """Return True if `binary_path` lives inside Ziggart's portable `bin/magnitude/` folder."""
    cleaned = (binary_path or "").strip()
    if not cleaned:
        return False
    return is_path_within_dir(DEFAULT_MAGNITUDE_BIN_DIR, cleaned)


class ManagedMagnitudeRuntime:
    """
    Manages the portable Magnitude inference service (`magnitude serve`) inside ComfyUI:
    - Auto-downloads portable CLI into `Ziggart-nodes/bin/magnitude/` if missing
    - Configures portable NVMe SSD storage and local GGUF discovery
    - Reuses an existing healthy server on 127.0.0.1:10100 or spawns a managed child
    - Auto-pulls missing catalog/HF models with low-disk-space protection
    - Releases GPU VRAM via `magnitude models stop` / process termination on unload
    """

    def __init__(self, origin: str = DEFAULT_MAGNITUDE_ORIGIN) -> None:
        self._origin = origin.rstrip("/")
        self._api_base = f"{self._origin}/inference/v1"
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._win_job: _WindowsJobObject | None = None
        self._owns_process: bool = False
        self._output_tail: deque[str] = deque(maxlen=200)
        self._output_thread: threading.Thread | None = None
        self._binary_path: str = ""
        self._ssd_root: Path | None = None
        self._env: dict[str, str] = {}
        self._active_model_id: str = ""
        self._active_modalities: tuple[str, ...] = ()
        self._registered_folders: set[str] = set()
        self._last_folder_register_ts: float = 0.0
        self._last_ssd_models_dir: str = ""
        self._last_local_gguf_dir: str = ""
        self._last_startup_timeout: float = 90.0
        self._checked_portable_upgrade: bool = False

    @property
    def api_base_url(self) -> str:
        return self._api_base

    @property
    def owns_process(self) -> bool:
        return self._owns_process and self._proc is not None and self._proc.poll() is None

    @property
    def active_model_id(self) -> str:
        return self._active_model_id

    @property
    def active_modalities(self) -> tuple[str, ...]:
        return self._active_modalities

    def _read_output_tail(self, limit: int = 25) -> str:
        lines = list(self._output_tail)[-limit:]
        return "\n".join(lines)

    def probe_health(self, timeout: float = 1.5) -> bool:
        try:
            with urllib.request.urlopen(f"{self._origin}/health", timeout=timeout) as resp:
                return int(getattr(resp, "status", 0)) == 200
        except Exception:
            return False

    def fetch_served_models(self, timeout: float = 5.0) -> list[dict[str, Any]]:
        try:
            with urllib.request.urlopen(f"{self._api_base}/models", timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return []
        data = payload.get("data") if isinstance(payload, dict) else payload
        if not isinstance(data, list):
            return []
        out: list[dict[str, Any]] = []
        for item in data:
            if isinstance(item, dict) and item.get("id"):
                out.append(item)
            elif isinstance(item, str) and item.strip():
                out.append({"id": item.strip()})
        return out

    def _resolve_binary(
        self,
        *,
        binary_path: str = "",
        auto_download: bool = True,
        progress_cb: Callable[[str], None] | None = None,
    ) -> str:
        exe = find_magnitude_binary(binary_path)
        if exe:
            return exe
        if not auto_download:
            raise MagnitudeBackendError(
                "Magnitude portable runtime was not found. Enable 'auto_download_runtime' "
                "on ZiggartMagnitudeMoELoader to download it automatically into "
                "Ziggart-nodes/bin/magnitude/, or configure 'magnitude_binary_path' in "
                "ziggart_config.json."
            )
        return download_magnitude_runtime(progress_cb=progress_cb)

    def register_local_model_folders(
        self,
        folders: list[str],
        *,
        progress_cb: Callable[[str], None] | None = None,
    ) -> list[str]:
        """Register local GGUF folders with Magnitude via `magnitude models folders add <path>`."""
        log = progress_cb or (lambda msg: logging.info("[Ziggart Magnitude] %s", msg))
        if not self._binary_path or not os.path.isfile(self._binary_path):
            return []
        added: list[str] = []
        run_kwargs: dict[str, Any] = {
            "env": self._env or dict(os.environ),
            "capture_output": True,
            "text": True,
            "timeout": 20.0,
        }
        if os.name == "nt":
            run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        for raw_dir in folders:
            cleaned = (raw_dir or "").strip().strip('"')
            if not cleaned:
                continue
            p = Path(os.path.expanduser(cleaned))
            if not p.is_dir():
                continue
            resolved = str(p.resolve())
            norm_key = os.path.normcase(resolved)
            if norm_key in self._registered_folders:
                continue
            try:
                res = subprocess.run(
                    [self._binary_path, "models", "folders", "add", resolved],
                    **run_kwargs,
                )
                if res.returncode == 0:
                    self._registered_folders.add(norm_key)
                    self._last_folder_register_ts = time.monotonic()
                    added.append(resolved)
                    log(f"Registered local GGUF folder with Magnitude: {resolved}")
            except Exception as exc:
                log(f"Warning: could not register local folder '{resolved}' with Magnitude: {exc}")
        return added

    def _collect_candidate_local_folders(self, ssd_models_dir: str, local_gguf_dir: str) -> list[str]:
        folders: list[str] = []
        cleaned_local = (local_gguf_dir or "").strip().strip('"')
        cleaned_ssd = (ssd_models_dir or "").strip().strip('"')
        if cleaned_local:
            resolved_local = resolve_local_gguf_folder(cleaned_local, cleaned_ssd)
            if resolved_local and os.path.isdir(resolved_local):
                folders.append(resolved_local)
        if cleaned_ssd:
            ssd_p = resolve_ssd_root(cleaned_ssd)
            if ssd_p.is_dir():
                try:
                    has_ggufs = bool(scan_local_gguf_folder(str(ssd_p), max_depth=2))
                except Exception:
                    has_ggufs = False
                if has_ggufs:
                    s = str(ssd_p.resolve())
                    if s not in folders:
                        folders.append(s)
        return folders

    def ensure_server_running(
        self,
        *,
        binary_path: str = "",
        auto_download: bool = True,
        ssd_models_dir: str = "",
        local_gguf_dir: str = "",
        startup_timeout: float = 90.0,
        progress_cb: Callable[[str], None] | None = None,
    ) -> str:
        log = progress_cb or (lambda msg: logging.info("[Ziggart Magnitude] %s", msg))
        with self._lock:
            exe = self._resolve_binary(
                binary_path=binary_path,
                auto_download=auto_download,
                progress_cb=log,
            )
            env, ssd_root = prepare_magnitude_env(ssd_models_dir, local_gguf_dir)
            prev_ssd_root = self._ssd_root
            prev_binary_path = self._binary_path
            ssd_changed = prev_ssd_root is not None and prev_ssd_root != ssd_root
            bin_changed = bool(prev_binary_path) and os.path.normcase(prev_binary_path) != os.path.normcase(exe)
            self._binary_path = exe
            self._env = env
            self._ssd_root = ssd_root
            self._last_ssd_models_dir = ssd_models_dir
            self._last_local_gguf_dir = local_gguf_dir
            self._last_startup_timeout = float(startup_timeout)

            candidate_folders = self._collect_candidate_local_folders(ssd_models_dir, local_gguf_dir)

            if self._proc is not None and self._proc.poll() is None and self.probe_health(timeout=1.5):
                if self._owns_process and (ssd_changed or bin_changed):
                    log(
                        f"Restarting managed Magnitude server to apply updated "
                        f"{'SSD path' if ssd_changed else 'binary'}..."
                    )
                    if self._active_model_id:
                        self._run_stop_model_cli(self._active_model_id)
                    self._active_model_id = ""
                    self._active_modalities = ()
                    self._registered_folders.clear()
                    self._terminate_owned_process()
                else:
                    if candidate_folders:
                        self.register_local_model_folders(candidate_folders, progress_cb=log)
                    return self._api_base

            if self.probe_health(timeout=1.5):
                self._owns_process = False
                log(f"Connected to existing healthy Magnitude server at {self._origin}.")
                if candidate_folders:
                    self.register_local_model_folders(candidate_folders, progress_cb=log)
                return self._api_base

            # Clean up any dead prior managed child
            self._terminate_owned_process()
            self._output_tail.clear()

            popen_kwargs: dict[str, Any] = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "cwd": os.path.dirname(exe),
                "env": env,
            }
            win_job: _WindowsJobObject | None = None
            if os.name == "nt":
                win_job = _WindowsJobObject()
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                if win_job.handle:
                    flags |= _CREATE_SUSPENDED
                popen_kwargs["creationflags"] = flags

            log(f"Starting managed Magnitude server ({self._binary_path}) with SSD store '{ssd_root}'...")
            try:
                proc = subprocess.Popen([self._binary_path, "serve"], **popen_kwargs)
            except Exception:
                if win_job is not None:
                    win_job.close(terminate=False)
                raise
            if win_job is not None and win_job.handle:
                win_job.assign_and_resume(proc)
            self._proc = proc
            self._win_job = win_job
            self._owns_process = True

            def _drain() -> None:
                pipe = proc.stdout
                if pipe is None:
                    return
                try:
                    for raw in iter(pipe.readline, b""):
                        line = raw.decode("utf-8", errors="replace").rstrip()
                        if line:
                            self._output_tail.append(line)
                except Exception:
                    pass

            t = threading.Thread(target=_drain, daemon=True)
            t.start()
            self._output_thread = t

            deadline = time.monotonic() + max(5.0, float(startup_timeout))
            while time.monotonic() < deadline:
                exit_code = proc.poll()
                if exit_code is not None:
                    time.sleep(0.05)
                    tail = self._read_output_tail(25)
                    self._terminate_owned_process()
                    raise MagnitudeBackendError(
                        f"Managed Magnitude server exited during startup (code {exit_code}).\n{tail}"
                    )
                if self.probe_health(timeout=1.5):
                    log(f"Magnitude server ready at {self._api_base}.")
                    if candidate_folders:
                        self.register_local_model_folders(candidate_folders, progress_cb=log)
                    return self._api_base
                time.sleep(0.25)

            tail = self._read_output_tail(25)
            self._terminate_owned_process()
            raise MagnitudeBackendError(
                f"Timed out waiting for Magnitude server at {self._origin} after {startup_timeout:.0f}s.\n{tail}"
            )

    def _match_served_model(self, requested_id: str, served: list[dict[str, Any]]) -> dict[str, Any] | None:
        req_clean = (requested_id or "").strip()
        if not req_clean:
            return None
        req_low = req_clean.lower()
        req_norm = _normalize_model_match_key(req_clean)

        # 1. Exact case-insensitive match on id or name
        for entry in served:
            eid = str(entry.get("id") or "").strip()
            ename = str(entry.get("name") or "").strip()
            if eid.lower() == req_low or (ename and ename.lower() == req_low):
                return entry
        # 2. Normalized alphanumeric match on id or name
        for entry in served:
            eid = str(entry.get("id") or "").strip()
            ename = str(entry.get("name") or "").strip()
            if req_norm and (
                _normalize_model_match_key(eid) == req_norm
                or (ename and _normalize_model_match_key(ename) == req_norm)
            ):
                return entry
        # 3. Substring match on normalized id (only if unambiguous)
        id_matches: list[dict[str, Any]] = []
        if req_norm and len(req_norm) >= 6:
            for entry in served:
                eid = str(entry.get("id") or "").strip()
                enorm = _normalize_model_match_key(eid)
                if enorm and (req_norm in enorm or enorm in req_norm):
                    id_matches.append(entry)
            if len(id_matches) == 1:
                return id_matches[0]

        # 4. Substring match on normalized display name (only if unambiguous and no
        #    explicit quantization tag like q4/q8/iq4/fp4/bf16 would be ignored)
        name_matches: list[dict[str, Any]] = []
        has_quant_hint = bool(re.search(r"(?:^|[-_:])(?:ud[-_])?(?:i?q[2-8]|bf16|f16|fp4|nvfp4|mxfp4)", req_low))
        if req_norm and len(req_norm) >= 6:
            for entry in served:
                ename = str(entry.get("name") or "").strip()
                nnorm = _normalize_model_match_key(ename)
                if nnorm and len(nnorm) >= 6 and (req_norm in nnorm or nnorm in req_norm):
                    name_matches.append(entry)
            if len(name_matches) == 1 and not has_quant_hint:
                return name_matches[0]
        return None

    def _fetch_cli_models_inventory(self) -> dict[str, Any]:
        """Run `magnitude models list --json --all` to inspect canonical IDs and assessment status."""
        if not self._binary_path or not os.path.isfile(self._binary_path):
            return {}
        run_kwargs: dict[str, Any] = {
            "env": self._env or dict(os.environ),
            "capture_output": True,
            "text": True,
            "timeout": 20.0,
        }
        if os.name == "nt":
            run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        try:
            res = subprocess.run(
                [self._binary_path, "models", "list", "--json", "--all"],
                **run_kwargs,
            )
            if res.returncode != 0 or not (res.stdout or "").strip():
                return {}
            doc = json.loads(res.stdout)
            return doc if isinstance(doc, dict) else {}
        except Exception:
            return {}

    def _match_cli_model(self, requested_id: str, cli_models: list[dict[str, Any]]) -> dict[str, Any] | None:
        req_clean = (requested_id or "").strip()
        if not req_clean or not cli_models:
            return None
        req_low = req_clean.lower()
        req_norm = _normalize_model_match_key(req_clean)

        def _keys_for(entry: dict[str, Any]) -> tuple[list[str], list[str]]:
            mid = str(entry.get("modelId") or "").strip()
            pres = entry.get("presentation") if isinstance(entry.get("presentation"), dict) else {}
            dname = str(pres.get("displayName") or "").strip()
            vlabel = str(pres.get("variantLabel") or "").strip()
            aliases = [str(a).strip() for a in (entry.get("legacyAliases") or []) if str(a).strip()]
            combined = f"{dname}-{vlabel}" if dname and vlabel else dname
            raw_keys = [k for k in (mid, combined, dname, *aliases) if k]
            norm_keys = [_normalize_model_match_key(k) for k in raw_keys if _normalize_model_match_key(k)]
            return raw_keys, norm_keys

        # 1. Exact case-insensitive match
        for entry in cli_models:
            if not isinstance(entry, dict):
                continue
            raw_keys, _ = _keys_for(entry)
            if any(k.lower() == req_low for k in raw_keys):
                return entry
        # 2. Exact normalized match (e.g. Qwen4-35B-A3B-UD-Q8_K_XL == "Qwen4 35B A3B" + "UD-Q8_K_XL")
        for entry in cli_models:
            if not isinstance(entry, dict):
                continue
            _, norm_keys = _keys_for(entry)
            if req_norm and req_norm in norm_keys:
                return entry
        # 3. Substring match on normalized keys
        for entry in cli_models:
            if not isinstance(entry, dict):
                continue
            _, norm_keys = _keys_for(entry)
            if req_norm and len(req_norm) >= 6:
                for nk in norm_keys:
                    if len(nk) >= 6 and (req_norm in nk or nk in req_norm):
                        return entry
        return None

    def maybe_upgrade_portable_runtime(
        self,
        *,
        progress_cb: Callable[[str], None] | None = None,
    ) -> str:
        """
        Check once per runtime session whether the portable Magnitude CLI is older than
        `PINNED_MAGNITUDE_VERSION` and restart the managed server with the pinned runtime
        if upgraded. Never fetches unpinned releases.
        Returns the new executable path when upgraded, else ''.
        """
        log = progress_cb or (lambda msg: logging.info("[Ziggart Magnitude] %s", msg))
        with self._lock:
            if self._checked_portable_upgrade or not _is_portable_managed_binary(self._binary_path):
                return ""
            self._checked_portable_upgrade = True
            old_exe = self._binary_path
            old_ver = _extract_installed_magnitude_version(old_exe)
            if old_ver == PINNED_MAGNITUDE_VERSION:
                return ""
            old_tuple = _parse_version_tuple(old_ver)
            pinned_tuple = _parse_version_tuple(PINNED_MAGNITUDE_VERSION)
            if old_tuple is not None and pinned_tuple is not None and old_tuple >= pinned_tuple:
                return ""
            try:
                new_exe = download_magnitude_runtime(progress_cb=log)
            except Exception as exc:
                log(
                    f"Warning: could not upgrade portable Magnitude runtime to pinned "
                    f"v{PINNED_MAGNITUDE_VERSION}: {exc}"
                )
                return ""
            if not new_exe or os.path.normcase(os.path.abspath(new_exe)) == os.path.normcase(os.path.abspath(old_exe)):
                return ""
            new_ver = _extract_installed_magnitude_version(new_exe) or PINNED_MAGNITUDE_VERSION
            log(
                f"Upgraded portable Magnitude runtime ({old_ver or 'unknown'} -> {new_ver}); "
                "restarting managed server..."
            )
            if self._active_model_id:
                self._run_stop_model_cli(self._active_model_id)
            self._active_model_id = ""
            self._active_modalities = ()
            self._registered_folders.clear()
            self._terminate_owned_process()
            self.ensure_server_running(
                binary_path="",
                auto_download=True,
                ssd_models_dir=self._last_ssd_models_dir,
                local_gguf_dir=self._last_local_gguf_dir,
                startup_timeout=self._last_startup_timeout,
                progress_cb=log,
            )
            return new_exe

    def _run_load_model_cli(
        self,
        model_id: str,
        *,
        timeout: float = 120.0,
    ) -> tuple[bool, str, bool]:
        """
        Explicitly invoke `magnitude models load <model_id>` to prioritize/load a local model.
        Returns `(ok, error_detail, subcommand_unsupported)`.
        """
        if not model_id or not self._binary_path or not os.path.isfile(self._binary_path):
            return False, "", True
        model_id = _validate_magnitude_cli_arg(model_id)
        run_kwargs: dict[str, Any] = {
            "env": self._env or dict(os.environ),
            "capture_output": True,
            "text": True,
            "timeout": max(15.0, float(timeout)),
        }
        if os.name == "nt":
            run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        try:
            res = subprocess.run(
                [self._binary_path, "models", "load", model_id],
                **run_kwargs,
            )
        except subprocess.TimeoutExpired:
            return False, f"'magnitude models load' timed out after {timeout:.0f}s", False
        except Exception as exc:
            return False, str(exc), True
        if res.returncode == 0:
            return True, "", False
        detail = (res.stderr or res.stdout or "").strip()
        if len(detail) > 600:
            detail = detail[-600:]
        low = detail.lower()
        unsupported = any(
            marker in low
            for marker in (
                "unrecognized subcommand",
                "unknown command",
                "unknown subcommand",
                "not a valid command",
                "no such command",
                "unexpected argument 'load'",
            )
        )
        return False, detail or f"exit code {res.returncode}", unsupported

    def _resolve_model_via_cli_inventory(
        self,
        requested: str,
        *,
        log: Callable[[str], None],
        max_attempts: int = 80,
        assess_timeout: float = 120.0,
        wait_if_preparing: bool = True,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], dict[str, Any] | None, str]:
        """Resolve `requested` via `magnitude models list --json --all` and wait/load if assessing."""
        matched: dict[str, Any] | None = None
        served: list[dict[str, Any]] = []
        cli_canonical_id = ""
        last_cli_hit: dict[str, Any] | None = None
        load_error = ""
        logged_assess = False
        tried_explicit_load = False
        servable_retries = 0
        t_start = time.monotonic()
        last_heartbeat = t_start
        effective_deadline = t_start + max(5.0, float(assess_timeout))

        for _attempt in range(max_attempts):
            cli_doc = self._fetch_cli_models_inventory()
            cli_models = cli_doc.get("models") if isinstance(cli_doc.get("models"), list) else []
            cli_hit = self._match_cli_model(requested, cli_models)
            if cli_hit is not None:
                last_cli_hit = cli_hit
                cli_canonical_id = str(cli_hit.get("modelId") or "").strip()
                serving_tag = str(
                    (cli_hit.get("servingState") or {}).get("_tag") or ""
                ).strip().lower()
                served = self.fetch_served_models()
                matched = (
                    self._match_served_model(cli_canonical_id, served)
                    or self._match_served_model(requested, served)
                )
                if matched is not None:
                    break
                if serving_tag == "assessing":
                    now = time.monotonic()
                    if not logged_assess:
                        log(
                            f"Waiting for Magnitude to finish assessing local model "
                            f"'{cli_canonical_id or requested}'..."
                        )
                        logged_assess = True
                        last_heartbeat = now
                    elif now - last_heartbeat >= 15.0:
                        log(
                            f"Still waiting for Magnitude to finish assessing "
                            f"'{cli_canonical_id or requested}' ({now - t_start:.0f}s elapsed)..."
                        )
                        last_heartbeat = now

                    if (
                        not tried_explicit_load
                        and cli_canonical_id
                        and (_attempt >= 4 or (now - t_start) >= 3.0)
                    ):
                        tried_explicit_load = True
                        log(
                            f"Requesting Magnitude to load local model '{cli_canonical_id}'..."
                        )
                        remaining = max(30.0, effective_deadline - time.monotonic())
                        ok, err, unsupported_cmd = self._run_load_model_cli(
                            cli_canonical_id,
                            timeout=min(remaining, 180.0),
                        )
                        if ok:
                            served = self.fetch_served_models()
                            matched = (
                                self._match_served_model(cli_canonical_id, served)
                                or self._match_served_model(requested, served)
                            )
                            if matched is None:
                                matched = {
                                    "id": cli_canonical_id,
                                    "input_modalities": list(_extract_modalities(cli_hit)),
                                    "raw": cli_hit,
                                }
                            break
                        if err and not unsupported_cmd:
                            load_error = err
                            log(f"Magnitude 'models load' failed for '{cli_canonical_id}': {err}")
                            refreshed = self._fetch_cli_models_inventory()
                            ref_models = (
                                refreshed.get("models")
                                if isinstance(refreshed.get("models"), list)
                                else []
                            )
                            ref_hit = self._match_cli_model(requested, ref_models)
                            if ref_hit is not None:
                                last_cli_hit = ref_hit
                            break

                    if time.monotonic() >= effective_deadline:
                        break
                    time.sleep(0.5 if _attempt < 4 else 1.5)
                    continue
                if serving_tag in _SERVABLE_CLI_TAGS and servable_retries < 6:
                    servable_retries += 1
                    time.sleep(0.5)
                    continue
                # Model exists in CLI inventory and is either non-servable or retries exhausted
                break

            if not wait_if_preparing:
                break
            prep = cli_doc.get("preparation") if isinstance(cli_doc.get("preparation"), dict) else {}
            assess_done = bool((prep.get("assessment") or {}).get("complete", True))
            disc_done = bool((prep.get("discovery") or {}).get("complete", True))
            if (not assess_done or not disc_done) and (
                (time.monotonic() - self._last_folder_register_ts) < 30.0 or _attempt < 6
            ):
                if not logged_assess:
                    log("Waiting for Magnitude local model discovery & assessment...")
                    logged_assess = True
                time.sleep(0.5)
                continue
            break

        if matched is None and cli_canonical_id:
            served = self.fetch_served_models()
            matched = self._match_served_model(cli_canonical_id, served)
            if matched is None and last_cli_hit is not None and not load_error:
                last_tag = str(
                    (last_cli_hit.get("servingState") or {}).get("_tag") or ""
                ).strip().lower()
                if last_tag in _SERVABLE_CLI_TAGS:
                    matched = {
                        "id": cli_canonical_id,
                        "input_modalities": list(_extract_modalities(last_cli_hit)),
                        "raw": last_cli_hit,
                    }
                elif last_tag == "assessing":
                    log(
                        f"Magnitude still reports '{cli_canonical_id}' as 'Assessing' after "
                        f"{time.monotonic() - t_start:.0f}s; proceeding with canonical model ID "
                        "to trigger on-demand loading..."
                    )
                    matched = {
                        "id": cli_canonical_id,
                        "input_modalities": list(_extract_modalities(last_cli_hit)),
                        "raw": last_cli_hit,
                    }
        return matched, served, last_cli_hit, load_error

    def ensure_model_available(
        self,
        model_id: str,
        *,
        auto_pull: bool = True,
        pull_timeout: float = 3600.0,
        assess_timeout: float = 120.0,
        allow_runtime_upgrade: bool = False,
        progress_cb: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        log = progress_cb or (lambda msg: logging.info("[Ziggart Magnitude] %s", msg))
        requested = validate_magnitude_model_id(model_id)

        with self._lock:
            served = self.fetch_served_models()
            matched = self._match_served_model(requested, served)
            cli_hit: dict[str, Any] | None = None
            load_error = ""

            # Check Magnitude CLI inventory (`models list --json --all`) to resolve local
            # displayName + variantLabel (e.g. Qwen4-35B-A3B-UD-Q8_K_XL -> local:qwen4-35b-a3b-q8_0:...)
            # and wait cleanly while Magnitude finishes background hardware assessment.
            if matched is None:
                matched, cli_served, cli_hit, load_error = self._resolve_model_via_cli_inventory(
                    requested,
                    log=log,
                    assess_timeout=assess_timeout,
                )
                if cli_served:
                    served = cli_served

            if matched is None and cli_hit is not None:
                tag, detail = _format_cli_serving_state(cli_hit)
                cid = str(cli_hit.get("modelId") or requested).strip()
                ver = _extract_installed_magnitude_version(self._binary_path)
                if (
                    allow_runtime_upgrade
                    and _is_portable_managed_binary(self._binary_path)
                    and not self._checked_portable_upgrade
                ):
                    ver_label = ver or "portable"
                    log(
                        f"Magnitude {ver_label} marked local model '{cid}' as '{tag or 'unservable'}'; "
                        f"checking whether portable Magnitude can be upgraded to pinned "
                        f"v{PINNED_MAGNITUDE_VERSION}..."
                    )
                    if self.maybe_upgrade_portable_runtime(progress_cb=log):
                        served = self.fetch_served_models()
                        matched = self._match_served_model(requested, served)
                        if matched is None:
                            matched, post_upg_served, cli_hit, load_error = self._resolve_model_via_cli_inventory(
                                requested,
                                log=log,
                                assess_timeout=assess_timeout,
                            )
                            if post_upg_served:
                                served = post_upg_served

                if matched is None and cli_hit is not None:
                    tag, detail = _format_cli_serving_state(cli_hit)
                    cid = str(cli_hit.get("modelId") or requested).strip()
                    ver = _extract_installed_magnitude_version(self._binary_path)
                    ver_str = f"v{ver}" if ver else "(current runtime)"
                    detail_part = f": {detail}" if detail else ""
                    load_err_part = f"\nMagnitude models load output: {load_error}" if load_error else ""
                    server_tail = self._read_output_tail(12)
                    tail_part = f"\nMagnitude server log:\n{server_tail}" if server_tail else ""
                    raise MagnitudeBackendError(
                        f"Local Magnitude model '{cid}' was discovered on disk, but Magnitude {ver_str} "
                        f"cannot serve it (servingState={tag or 'unservable'}{detail_part}).{load_err_part} "
                        "Check RAM/VRAM fit, verify all split GGUF shards are complete, or reinstall "
                        f"the pinned Magnitude v{PINNED_MAGNITUDE_VERSION} runtime "
                        f"(delete bin/magnitude/ and re-run with auto_download_runtime=True).{tail_part}"
                    )

            if matched is None:
                if not auto_pull:
                    avail = ", ".join(str(m.get("id") or "") for m in served[:12]) or "(none)"
                    raise MagnitudeBackendError(
                        f"Magnitude model '{requested}' is not downloaded locally and "
                        f"auto_pull_model=False. Available local models: {avail}"
                    )
                if not self._binary_path:
                    raise MagnitudeBackendError(
                        "Cannot pull Magnitude model because Magnitude binary is not resolved."
                    )
                ssd_root = self._ssd_root or resolve_ssd_root()
                try:
                    usage = shutil.disk_usage(ssd_root)
                    if usage.free < _MIN_FREE_SSD_BYTES_FOR_PULL:
                        free_gb = usage.free / (1024**3)
                        raise MagnitudeBackendError(
                            f"Insufficient free space on SSD '{ssd_root}' ({free_gb:.2f} GiB free; "
                            f"at least {_MIN_FREE_SSD_BYTES_FOR_PULL // (1024**3)} GiB required) "
                            f"before pulling '{requested}'."
                        )
                except MagnitudeBackendError:
                    raise
                except OSError:
                    pass

                log(f"Pulling Magnitude MoE model '{requested}' onto SSD '{ssd_root}' (first download may take several minutes)...")
                run_kwargs: dict[str, Any] = {
                    "env": self._env or dict(os.environ),
                    "capture_output": True,
                    "text": True,
                    "timeout": max(60.0, float(pull_timeout)),
                }
                if os.name == "nt":
                    run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                res = subprocess.run([self._binary_path, "models", "pull", requested], **run_kwargs)
                if res.returncode != 0:
                    err_detail = (res.stderr or res.stdout or "").strip()[-800:]
                    raise MagnitudeBackendError(
                        f"Failed to pull Magnitude model '{requested}' (exit {res.returncode}): {err_detail}"
                    )
                served = self.fetch_served_models()
                matched = self._match_served_model(requested, served)
                if matched is None:
                    matched, post_served, _, _ = self._resolve_model_via_cli_inventory(
                        requested,
                        log=log,
                        assess_timeout=assess_timeout,
                    )
                    if post_served:
                        served = post_served

            resolved_id = str(matched.get("id")) if matched else requested
            modalities = _extract_modalities(matched) if matched else ()
            if not modalities:
                # Fall back to curated catalog modality hint when API omits input_modalities
                for preset in MAGNITUDE_CATALOG_PRESETS.values():
                    if preset.get("id") and _normalize_model_match_key(str(preset["id"])) == _normalize_model_match_key(requested):
                        modalities = tuple(preset.get("modalities") or ())
                        break
            self._active_model_id = resolved_id
            self._active_modalities = modalities
            return {
                "id": resolved_id,
                "input_modalities": list(modalities),
                "raw": matched or {"id": resolved_id},
            }

    def _run_stop_model_cli(self, model_id: str) -> None:
        if not self._binary_path or not os.path.isfile(self._binary_path):
            return
        safe_id = ""
        if model_id:
            try:
                safe_id = _validate_magnitude_cli_arg(model_id)
            except MagnitudeBackendError:
                return
        run_kwargs: dict[str, Any] = {
            "env": self._env or dict(os.environ),
            "capture_output": True,
            "text": True,
            "timeout": 20.0,
        }
        if os.name == "nt":
            run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        cmd = [self._binary_path, "models", "stop"]
        if safe_id:
            cmd.append(safe_id)
        try:
            res = subprocess.run(cmd, **run_kwargs)
            if res.returncode != 0 and safe_id:
                subprocess.run([self._binary_path, "models", "stop"], **run_kwargs)
        except Exception:
            pass

    def _terminate_owned_process(self) -> None:
        proc = self._proc
        win_job = self._win_job
        thread = self._output_thread
        owns = self._owns_process
        self._proc = None
        self._win_job = None
        self._output_thread = None
        self._owns_process = False
        if owns and proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
            except Exception:
                pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
        if win_job is not None:
            try:
                win_job.close(terminate=owns)
            except Exception:
                pass
        if thread is not None and thread.is_alive():
            try:
                thread.join(timeout=1.0)
            except Exception:
                pass

    def unload(self, *, unload_mode: str = "stop_model", force_stop_server: bool = False) -> None:
        mode = (unload_mode or "stop_model").strip().lower()
        with self._lock:
            model_id = self._active_model_id
            if mode == "keep_warm" and not force_stop_server:
                return
            if model_id or force_stop_server:
                self._run_stop_model_cli(model_id)
            self._active_model_id = ""
            self._active_modalities = ()
            if mode == "stop_server" or force_stop_server:
                self._terminate_owned_process()

    def get_runtime_status(self) -> dict[str, Any]:
        exe = find_magnitude_binary(self._binary_path)
        healthy = self.probe_health(timeout=1.0)
        served = self.fetch_served_models(timeout=2.0) if healthy else []
        return {
            "installed": bool(exe),
            "binary_path": exe,
            "server_running": healthy,
            "owns_process": self.owns_process,
            "api_base_url": self._api_base,
            "active_model_id": self._active_model_id,
            "served_models": [
                {
                    "id": str(m.get("id") or ""),
                    "input_modalities": list(_extract_modalities(m)),
                }
                for m in served
            ],
            "catalog_presets": [
                {
                    "label": label,
                    "id": str(meta.get("id") or ""),
                    "modalities": list(meta.get("modalities") or ()),
                    "description": str(meta.get("description") or ""),
                }
                for label, meta in MAGNITUDE_CATALOG_PRESETS.items()
                if meta.get("id")
            ],
        }


MAGNITUDE_RUNTIME = ManagedMagnitudeRuntime()
atexit.register(lambda: MAGNITUDE_RUNTIME.unload(unload_mode="stop_server", force_stop_server=True))
