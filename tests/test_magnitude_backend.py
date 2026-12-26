from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from unittest import mock

import pytest


def _make_tar_gz_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class _FakeHTTPResponse:
    def __init__(self, payload: bytes, status: int = 200):
        self._buf = io.BytesIO(payload)
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_host_triple_mapping():
    import magnitude_backend as mb

    assert mb.get_magnitude_host_triple("Windows", "AMD64") == "windows-x64-msvc"
    assert mb.get_magnitude_host_triple("Windows", "ARM64") == "windows-arm64-msvc"
    assert mb.get_magnitude_host_triple("Linux", "x86_64") == "linux-x64-gnu"
    assert mb.get_magnitude_host_triple("Linux", "aarch64") == "linux-arm64-gnu"
    assert mb.get_magnitude_host_triple("Darwin", "arm64") == "darwin-arm64"
    assert mb.get_magnitude_host_triple("Darwin", "x86_64") == "darwin-x64"
    with pytest.raises(mb.MagnitudeBackendError):
        mb.get_magnitude_host_triple("FreeBSD", "mips")


def test_find_magnitude_binary_priority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import magnitude_backend as mb

    exe_name = "magnitude.exe" if os.name == "nt" else "magnitude"
    bin_root = tmp_path / "bin" / "magnitude"
    ver_dir = bin_root / "cli" / "0.3.29"
    ver_dir.mkdir(parents=True)
    portable_exe = ver_dir / exe_name
    portable_exe.write_bytes(b"portable")
    (bin_root / "cli" / "current").write_text("0.3.29\n", encoding="utf-8")

    bin_override_exe = bin_root / "alt" / exe_name
    bin_override_exe.parent.mkdir(parents=True)
    bin_override_exe.write_bytes(b"bin-override")

    env_exe = tmp_path / "env_dir" / exe_name
    env_exe.parent.mkdir(parents=True)
    env_exe.write_bytes(b"env")

    custom_exe = tmp_path / "custom_dir" / exe_name
    custom_exe.parent.mkdir(parents=True)
    custom_exe.write_bytes(b"custom")

    monkeypatch.setattr(mb, "DEFAULT_MAGNITUDE_BIN_DIR", str(bin_root))
    monkeypatch.delenv("ZIGGART_MAGNITUDE_PATH", raising=False)

    # 1. Portable bin/magnitude/cli/current/<exe>
    assert Path(mb.find_magnitude_binary()) == portable_exe.resolve()

    # 2. Operator env var overrides portable
    monkeypatch.setenv("ZIGGART_MAGNITUDE_PATH", str(env_exe.parent))
    assert Path(mb.find_magnitude_binary()) == env_exe.resolve()

    # 3. Explicit custom_path matching operator path is allowed
    assert Path(mb.find_magnitude_binary(str(env_exe))) == env_exe.resolve()

    # 4. Explicit custom_path inside DEFAULT_MAGNITUDE_BIN_DIR is allowed and overrides env var
    assert Path(mb.find_magnitude_binary(str(bin_override_exe))) == bin_override_exe.resolve()

    # 5. Arbitrary custom_path outside bin/magnitude and operator path is rejected
    with pytest.raises(mb.MagnitudeBackendError, match="Blocked untrusted"):
        mb.find_magnitude_binary(str(custom_exe))


def test_find_magnitude_binary_rejects_arbitrary_path_and_ignores_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import magnitude_backend as mb

    exe_name = "magnitude.exe" if os.name == "nt" else "magnitude"
    bin_root = tmp_path / "bin" / "magnitude"
    bin_root.mkdir(parents=True)

    path_exe = tmp_path / "on_path" / exe_name
    path_exe.parent.mkdir(parents=True)
    path_exe.write_bytes(b"path-exe")

    fake_home = tmp_path / "home"
    home_exe = fake_home / ".magnitude" / "cli" / "0.3.52" / exe_name
    home_exe.parent.mkdir(parents=True)
    home_exe.write_bytes(b"home-exe")
    (fake_home / ".magnitude" / "cli" / "current").write_text("0.3.52\n", encoding="utf-8")

    fake_local_app = tmp_path / "localapp"
    local_app_exe = fake_local_app / "Programs" / "Magnitude CLI" / exe_name
    local_app_exe.parent.mkdir(parents=True)
    local_app_exe.write_bytes(b"localapp-exe")

    monkeypatch.setattr(mb, "DEFAULT_MAGNITUDE_BIN_DIR", str(bin_root))
    monkeypatch.setattr(mb.shutil, "which", lambda _name: str(path_exe))
    monkeypatch.setattr(mb.Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setenv("LOCALAPPDATA", str(fake_local_app))
    monkeypatch.delenv("ZIGGART_MAGNITUDE_PATH", raising=False)

    # Unmanaged PATH, ~/.magnitude, and %LOCALAPPDATA% installs must never be executed
    assert mb.find_magnitude_binary() == ""

    # Null byte rejected
    with pytest.raises(mb.MagnitudeBackendError, match="null byte"):
        mb.find_magnitude_binary("bad\x00path")

    # Operator config file on disk enables explicit magnitude_binary_path
    op_cfg = tmp_path / "ziggart_config.json"
    op_cfg.write_text(json.dumps({"magnitude_binary_path": str(path_exe)}), encoding="utf-8")
    monkeypatch.setenv("ZIGGART_OPERATOR_CONFIG_PATH", str(op_cfg))
    assert Path(mb.find_magnitude_binary()) == path_exe.resolve()
    assert Path(mb.find_magnitude_binary(str(path_exe))) == path_exe.resolve()

    # Different executable is still rejected even when another operator path is set
    with pytest.raises(mb.MagnitudeBackendError, match="Blocked untrusted"):
        mb.find_magnitude_binary(str(home_exe))


def test_download_magnitude_runtime_verifies_sha256_and_promotes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import magnitude_backend as mb

    exe_name = "magnitude.exe" if os.name == "nt" else "magnitude"
    archive_bytes = _make_tar_gz_bytes(
        {
            exe_name: b"MZ-fake-magnitude-binary",
            "magnitude-service.exe" if os.name == "nt" else "magnitude-service": b"fake-service",
        }
    )
    sha256_hex = hashlib.sha256(archive_bytes).hexdigest()
    host = mb.get_magnitude_host_triple()
    asset_name = f"magnitude-cli-only-{host}.tar.gz"
    expected_url = f"{mb.PINNED_MAGNITUDE_DOWNLOAD_BASE}/{asset_name}"

    monkeypatch.setitem(
        mb.PINNED_MAGNITUDE_ARTIFACTS,
        host,
        {"filename": asset_name, "bytes": len(archive_bytes), "sha256": sha256_hex},
    )

    requested_urls: list[str] = []

    def fake_urlopen(req, timeout=30):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        requested_urls.append(url)
        assert url == expected_url
        return _FakeHTTPResponse(archive_bytes)

    monkeypatch.setattr(mb.urllib.request, "urlopen", fake_urlopen)

    installed_path = mb.download_magnitude_runtime(dest_dir=tmp_path / "mag")
    installed = Path(installed_path)
    assert requested_urls == [expected_url]
    assert installed.is_file()
    assert installed.name == exe_name
    # Magnitude's standalone check requires .../cli/<version>/magnitude(.exe)
    assert installed.parent.name == mb.PINNED_MAGNITUDE_VERSION
    assert installed.parent.parent.name == "cli"
    assert (tmp_path / "mag" / "cli" / "current").read_text(encoding="utf-8").strip() == mb.PINNED_MAGNITUDE_VERSION
    assert installed.read_bytes() == b"MZ-fake-magnitude-binary"


def test_download_magnitude_runtime_rejects_bad_sha256(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import magnitude_backend as mb

    exe_name = "magnitude.exe" if os.name == "nt" else "magnitude"
    archive_bytes = _make_tar_gz_bytes({exe_name: b"binary"})
    host = mb.get_magnitude_host_triple()
    asset_name = f"magnitude-cli-only-{host}.tar.gz"
    expected_url = f"{mb.PINNED_MAGNITUDE_DOWNLOAD_BASE}/{asset_name}"

    monkeypatch.setitem(
        mb.PINNED_MAGNITUDE_ARTIFACTS,
        host,
        {"filename": asset_name, "bytes": len(archive_bytes), "sha256": "0" * 64},
    )

    def fake_urlopen(req, timeout=30):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        assert url == expected_url
        return _FakeHTTPResponse(archive_bytes)

    monkeypatch.setattr(mb.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(mb.MagnitudeBackendError, match="SHA-256"):
        mb.download_magnitude_runtime(dest_dir=tmp_path / "mag_bad")
    assert not (tmp_path / "mag_bad" / "cli" / "current").exists()

    # Byte size mismatch is also rejected
    monkeypatch.setitem(
        mb.PINNED_MAGNITUDE_ARTIFACTS,
        host,
        {
            "filename": asset_name,
            "bytes": len(archive_bytes) + 10,
            "sha256": hashlib.sha256(archive_bytes).hexdigest(),
        },
    )
    with pytest.raises(mb.MagnitudeBackendError, match="size mismatch"):
        mb.download_magnitude_runtime(dest_dir=tmp_path / "mag_bad_size")
    assert not (tmp_path / "mag_bad_size" / "cli" / "current").exists()


def test_download_magnitude_runtime_blocks_path_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import magnitude_backend as mb

    archive_bytes = _make_tar_gz_bytes({"../evil.exe": b"pwned"})
    sha256_hex = hashlib.sha256(archive_bytes).hexdigest()
    host = mb.get_magnitude_host_triple()
    asset_name = f"magnitude-cli-only-{host}.tar.gz"
    expected_url = f"{mb.PINNED_MAGNITUDE_DOWNLOAD_BASE}/{asset_name}"

    monkeypatch.setitem(
        mb.PINNED_MAGNITUDE_ARTIFACTS,
        host,
        {"filename": asset_name, "bytes": len(archive_bytes), "sha256": sha256_hex},
    )

    def fake_urlopen(req, timeout=30):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        assert url == expected_url
        return _FakeHTTPResponse(archive_bytes)

    monkeypatch.setattr(mb.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(mb.MagnitudeBackendError, match="traversal|unsafe"):
        mb.download_magnitude_runtime(dest_dir=tmp_path / "mag_trav")
    assert not (tmp_path / "evil.exe").exists()


def test_pinned_magnitude_constants_and_upgrade_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import re
    import magnitude_backend as mb

    assert not hasattr(mb, "MAGNITUDE_GITHUB_RELEASES_API")
    assert mb.PINNED_MAGNITUDE_RELEASE_TAG == "@magnitudedev/cli@0.3.52"
    assert mb.PINNED_MAGNITUDE_VERSION == "0.3.52"
    assert mb.PINNED_MAGNITUDE_DOWNLOAD_BASE == (
        "https://github.com/magnitudedev/magnitude/releases/download/%40magnitudedev%2Fcli%400.3.52"
    )
    expected_hosts = {
        "darwin-arm64",
        "darwin-x64",
        "linux-arm64-gnu",
        "linux-x64-gnu",
        "windows-arm64-msvc",
        "windows-x64-msvc",
    }
    assert set(mb.PINNED_MAGNITUDE_ARTIFACTS.keys()) == expected_hosts
    for meta in mb.PINNED_MAGNITUDE_ARTIFACTS.values():
        assert re.match(r"^[a-f0-9]{64}$", meta["sha256"])
        assert meta["bytes"] > 0

    monkeypatch.setattr(mb, "DEFAULT_MAGNITUDE_BIN_DIR", str(tmp_path))
    dl_calls: list[str] = []
    monkeypatch.setattr(mb, "download_magnitude_runtime", lambda progress_cb=None: dl_calls.append("dl") or "")

    # Same version as pin -> does not invoke download
    cur_exe = tmp_path / "cli" / mb.PINNED_MAGNITUDE_VERSION / "magnitude.exe"
    cur_exe.parent.mkdir(parents=True)
    cur_exe.write_bytes(b"")
    rt_same = mb.ManagedMagnitudeRuntime()
    rt_same._binary_path = str(cur_exe)
    assert rt_same.maybe_upgrade_portable_runtime() == ""
    assert dl_calls == []

    # Newer version than pin -> does not downgrade
    newer_exe = tmp_path / "cli" / "0.3.55" / "magnitude.exe"
    newer_exe.parent.mkdir(parents=True)
    newer_exe.write_bytes(b"")
    rt_newer = mb.ManagedMagnitudeRuntime()
    rt_newer._binary_path = str(newer_exe)
    assert rt_newer.maybe_upgrade_portable_runtime() == ""
    assert dl_calls == []

    # Older version than pin -> invokes download
    older_exe = tmp_path / "cli" / "0.3.44" / "magnitude.exe"
    older_exe.parent.mkdir(parents=True)
    older_exe.write_bytes(b"")
    rt_older = mb.ManagedMagnitudeRuntime()
    rt_older._binary_path = str(older_exe)
    rt_older.maybe_upgrade_portable_runtime()
    assert dl_calls == ["dl"]


def test_prepare_magnitude_env_writes_ssd_config_non_destructively(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import magnitude_backend as mb

    monkeypatch.setenv("ZIGGART_ALLOWED_MODEL_DIRS", str(tmp_path))
    ssd_dir = tmp_path / "nvme_magnitude"
    local_gguf = tmp_path / "local_ggufs"
    local_gguf.mkdir()
    outside_dir = str(Path(tmp_path.anchor) / "outside_untrusted_dir")
    cfg_dir = ssd_dir / ".magnitude"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "userCustomFlag": 42,
                "extraModelDirs": [outside_dir],
                "models": {"paths": [outside_dir]},
            }
        ),
        encoding="utf-8",
    )

    env, root = mb.prepare_magnitude_env(str(ssd_dir), str(local_gguf))
    assert root == ssd_dir.resolve()
    cfg = json.loads((cfg_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["userCustomFlag"] == 42
    assert cfg["autoDownloadUpdates"] is False
    assert Path(cfg["modelsDirectory"]) == (ssd_dir / "models").resolve()
    assert str(local_gguf.resolve()) in cfg["extraModelDirs"]
    assert str(local_gguf.resolve()) in cfg["models"]["paths"]
    assert not any("outside_untrusted_dir" in p for p in cfg["extraModelDirs"])
    assert not any("outside_untrusted_dir" in p for p in cfg["models"]["paths"])
    if os.name == "nt":
        assert env["USERPROFILE"] == str(ssd_dir.resolve())
    else:
        assert env["HOME"] == str(ssd_dir.resolve())


def test_resolve_ssd_root_and_local_gguf_confinement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import types
    import magnitude_backend as mb
    import ziggart.core.security as sec

    models_dir = tmp_path / "comfy_models"
    models_dir.mkdir()
    outside_dir = tmp_path / "outside_models"
    outside_dir.mkdir()
    (outside_dir / "secret.gguf").write_bytes(b"gguf")

    fake_fp = types.SimpleNamespace(models_dir=str(models_dir))
    monkeypatch.setattr(sec, "folder_paths", fake_fp)
    monkeypatch.delenv("ZIGGART_ALLOWED_MODEL_DIRS", raising=False)

    # Defaults stay inside ComfyUI models/
    assert mb.resolve_ssd_root("") == (models_dir / "magnitude").resolve()
    assert mb.resolve_ssd_root("my_mag") == (models_dir / "my_mag").resolve()

    # Outside absolute path and traversal are rejected
    with pytest.raises(mb.MagnitudeBackendError, match="Blocked ssd_models_dir"):
        mb.resolve_ssd_root(str(outside_dir))
    with pytest.raises(mb.MagnitudeBackendError, match="Blocked ssd_models_dir"):
        mb.resolve_ssd_root("../outside_models")
    with pytest.raises(mb.MagnitudeBackendError, match="null byte"):
        mb.resolve_ssd_root("foo\x00bar")

    with pytest.raises(mb.MagnitudeBackendError, match="Blocked local_gguf_dir"):
        mb.resolve_local_gguf_folder(str(outside_dir))
    with pytest.raises(mb.MagnitudeBackendError, match="escapes allowed"):
        mb.resolve_local_gguf_folder("../../outside_models", str(models_dir / "magnitude"))
    with pytest.raises(mb.MagnitudeBackendError, match="Blocked local GGUF folder"):
        mb.scan_local_gguf_folder(str(outside_dir))

    # Allowed once configured via ZIGGART_ALLOWED_MODEL_DIRS
    monkeypatch.setenv("ZIGGART_ALLOWED_MODEL_DIRS", str(outside_dir))
    assert mb.resolve_ssd_root(str(outside_dir)) == outside_dir.resolve()
    assert Path(mb.resolve_local_gguf_folder(str(outside_dir))) == outside_dir.resolve()
    scanned = mb.scan_local_gguf_folder(str(outside_dir))
    assert len(scanned) == 1
    assert scanned[0]["model_name"] == "secret"

    # Operator magnitude_ssd_dir in ziggart_config.json becomes default when ssd_models_dir=""
    op_ssd = tmp_path / "nvme_op"
    op_ssd.mkdir()
    op_cfg = tmp_path / "ziggart_config.json"
    op_cfg.write_text(json.dumps({"magnitude_ssd_dir": str(op_ssd)}), encoding="utf-8")
    monkeypatch.setenv("ZIGGART_OPERATOR_CONFIG_PATH", str(op_cfg))
    monkeypatch.delenv("ZIGGART_ALLOWED_MODEL_DIRS", raising=False)
    assert mb.resolve_ssd_root("") == op_ssd.resolve()
    assert mb.resolve_ssd_root(str(op_ssd)) == op_ssd.resolve()


class _FakePopenProcess:
    def __init__(self, exit_code: int | None = None, stderr_lines: list[bytes] | None = None):
        self._exit_code = exit_code
        self.stdout = io.BytesIO(b"".join(stderr_lines or []))
        self.stderr = None
        self.terminated = False
        self.killed = False

    def poll(self):
        return self._exit_code

    def terminate(self):
        self.terminated = True
        self._exit_code = 0

    def kill(self):
        self.killed = True
        self._exit_code = -9

    def wait(self, timeout=None):
        if self._exit_code is None:
            self._exit_code = 0
        return self._exit_code


def test_managed_runtime_reuses_healthy_external_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import magnitude_backend as mb

    exe = tmp_path / ("magnitude.exe" if os.name == "nt" else "magnitude")
    exe.write_bytes(b"fake")
    monkeypatch.setenv("ZIGGART_MAGNITUDE_PATH", str(exe))
    monkeypatch.setenv("ZIGGART_ALLOWED_MODEL_DIRS", str(tmp_path))
    rt = mb.ManagedMagnitudeRuntime()

    spawned = []
    monkeypatch.setattr(rt, "probe_health", lambda timeout=1.5: True)
    monkeypatch.setattr(mb.subprocess, "Popen", lambda *a, **kw: spawned.append(a))

    api_base = rt.ensure_server_running(
        binary_path=str(exe),
        auto_download=False,
        ssd_models_dir=str(tmp_path / "ssd"),
    )
    assert api_base == mb.DEFAULT_MAGNITUDE_API_BASE
    assert spawned == []
    assert rt.owns_process is False

    # External server must NOT be killed on stop_server
    rt.unload(unload_mode="stop_server", force_stop_server=True)
    assert rt.owns_process is False


def test_managed_runtime_spawns_serve_and_unloads_by_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import magnitude_backend as mb

    exe = tmp_path / ("magnitude.exe" if os.name == "nt" else "magnitude")
    exe.write_bytes(b"fake")
    monkeypatch.setenv("ZIGGART_MAGNITUDE_PATH", str(exe))
    monkeypatch.setenv("ZIGGART_ALLOWED_MODEL_DIRS", str(tmp_path))
    rt = mb.ManagedMagnitudeRuntime()

    proc = _FakePopenProcess(exit_code=None, stderr_lines=[b"Magnitude server listening\n"])
    health_calls = {"n": 0}

    def fake_health(timeout=1.5):
        health_calls["n"] += 1
        return health_calls["n"] >= 3  # False before spawn, False once, then True

    run_calls = []

    def fake_run(cmd, **kwargs):
        run_calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="stopped", stderr="")

    monkeypatch.setattr(rt, "probe_health", fake_health)
    monkeypatch.setattr(mb.subprocess, "Popen", lambda *a, **kw: proc)
    monkeypatch.setattr(mb.subprocess, "run", fake_run)

    import subprocess

    api_base = rt.ensure_server_running(
        binary_path=str(exe),
        auto_download=False,
        ssd_models_dir=str(tmp_path / "ssd"),
        startup_timeout=5.0,
    )
    assert api_base == mb.DEFAULT_MAGNITUDE_API_BASE
    assert rt.owns_process is True

    rt._active_model_id = "qwen4-35b-a3b"
    # keep_warm does nothing without force_stop_server
    rt.unload(unload_mode="keep_warm")
    assert run_calls == []
    assert proc.terminated is False

    # stop_model calls `magnitude models stop <id>` but keeps daemon alive
    rt.unload(unload_mode="stop_model")
    assert any(cmd[-3:] == ["models", "stop", "qwen4-35b-a3b"] for cmd in run_calls)
    assert proc.terminated is False

    # stop_server terminates managed child process
    rt._active_model_id = "qwen4-35b-a3b"
    rt.unload(unload_mode="stop_server")
    assert proc.terminated is True
    assert rt.owns_process is False


def test_managed_runtime_reports_stderr_when_serve_crashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import magnitude_backend as mb

    exe = tmp_path / ("magnitude.exe" if os.name == "nt" else "magnitude")
    exe.write_bytes(b"fake")
    monkeypatch.setenv("ZIGGART_MAGNITUDE_PATH", str(exe))
    monkeypatch.setenv("ZIGGART_ALLOWED_MODEL_DIRS", str(tmp_path))
    rt = mb.ManagedMagnitudeRuntime()

    proc = _FakePopenProcess(exit_code=1, stderr_lines=[b"CUDA init failed: unsupported arch\n"])
    monkeypatch.setattr(rt, "probe_health", lambda timeout=1.5: False)
    monkeypatch.setattr(mb.subprocess, "Popen", lambda *a, **kw: proc)

    with pytest.raises(mb.MagnitudeBackendError, match="CUDA init failed"):
        rt.ensure_server_running(
            binary_path=str(exe),
            auto_download=False,
            ssd_models_dir=str(tmp_path / "ssd"),
            startup_timeout=5.0,
        )


def test_ensure_model_available_pulls_missing_model_and_checks_disk_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import subprocess
    import magnitude_backend as mb

    exe = tmp_path / ("magnitude.exe" if os.name == "nt" else "magnitude")
    exe.write_bytes(b"fake")
    ssd_dir = tmp_path / "ssd"
    ssd_dir.mkdir()
    rt = mb.ManagedMagnitudeRuntime()
    rt._binary_path = str(exe)
    rt._ssd_root = ssd_dir
    rt._env = dict(os.environ)

    # First query returns empty; after pull returns the model with vision modality
    served_state = {"pulled": False}

    def fake_fetch():
        if not served_state["pulled"]:
            return []
        return [{"id": "qwen4-35b-a3b", "input_modalities": ["text", "image"]}]

    def fake_run(cmd, **kwargs):
        assert cmd[1:4] == ["models", "pull", "qwen4-35b-a3b"]
        served_state["pulled"] = True
        return subprocess.CompletedProcess(cmd, 0, stdout="Pulled ok", stderr="")

    monkeypatch.setattr(rt, "fetch_served_models", fake_fetch)
    monkeypatch.setattr(mb.subprocess, "run", fake_run)
    monkeypatch.setattr(
        mb.shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(100 * 1024**3, 10 * 1024**3, 90 * 1024**3),
    )

    # With auto_pull=False -> raises actionable error
    with pytest.raises(mb.MagnitudeBackendError, match="auto_pull_model"):
        rt.ensure_model_available("qwen4-35b-a3b", auto_pull=False)

    # Low disk space guard (< 4 GiB) -> raises before pulling
    monkeypatch.setattr(
        mb.shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(100 * 1024**3, 98 * 1024**3, 2 * 1024**3),
    )
    with pytest.raises(mb.MagnitudeBackendError, match="free space"):
        rt.ensure_model_available("qwen4-35b-a3b", auto_pull=True)

    # Sufficient disk space -> pulls and returns resolved metadata
    monkeypatch.setattr(
        mb.shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(100 * 1024**3, 10 * 1024**3, 90 * 1024**3),
    )
    info = rt.ensure_model_available("qwen4-35b-a3b", auto_pull=True)
    assert info["id"] == "qwen4-35b-a3b"
    assert "image" in info["input_modalities"]
    assert mb.model_supports_vision("qwen4-35b-a3b", info["input_modalities"]) is True
    assert mb.model_supports_vision("deepseek-v4.1-flash", ("text",)) is False


def test_scan_local_gguf_folder_groups_splits_and_pairs_mmproj(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import magnitude_backend as mb

    monkeypatch.setenv("ZIGGART_ALLOWED_MODEL_DIRS", str(tmp_path))
    root = tmp_path / "GGUF"
    m1 = root / "Qwen4-35B-A3B-UD-Q8_K_XL"
    m1.mkdir(parents=True)
    (m1 / "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf").write_bytes(b"a" * 2048)
    (m1 / "Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf").write_bytes(b"b" * 1024)
    (m1 / "Qwen4-35B-A3B-UD-Q8_K_XL-mmproj-BF16.gguf").write_bytes(b"m" * 512)

    m2 = root / "DeepSeek-V4.1-Flash-Q4_K_M.gguf"
    m2.write_bytes(b"c" * 4096)

    models = mb.scan_local_gguf_folder(str(root))
    names = [m["model_name"] for m in models]
    assert "Qwen4-35B-A3B-UD-Q8_K_XL" in names
    assert "DeepSeek-V4.1-Flash-Q4_K_M" in names
    assert len(models) == 2

    qwen = next(m for m in models if m["model_name"] == "Qwen4-35B-A3B-UD-Q8_K_XL")
    assert qwen["shard_count"] == 2
    assert qwen["has_vision"] is True
    assert qwen["mmproj_file"].endswith("mmproj-BF16.gguf")
    assert qwen["total_bytes"] == 3072
    assert "Vision" in qwen["display_label"]

    ds = next(m for m in models if m["model_name"] == "DeepSeek-V4.1-Flash-Q4_K_M")
    assert ds["shard_count"] == 1
    assert ds["has_vision"] is False
    assert ds["mmproj_file"] == ""


def test_managed_runtime_registers_local_folders_via_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import magnitude_backend as mb

    exe = tmp_path / ("magnitude.exe" if os.name == "nt" else "magnitude")
    exe.write_bytes(b"fake")
    monkeypatch.setenv("ZIGGART_MAGNITUDE_PATH", str(exe))
    monkeypatch.setenv("ZIGGART_ALLOWED_MODEL_DIRS", str(tmp_path))
    gguf_dir = tmp_path / "my_ggufs"
    sub = gguf_dir / "Qwen4-35B-A3B-UD-Q8_K_XL"
    sub.mkdir(parents=True)
    (sub / "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf").write_bytes(b"data")

    rt = mb.ManagedMagnitudeRuntime()
    monkeypatch.setattr(rt, "probe_health", lambda timeout=1.5: True)

    cli_calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cli_calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="added", stderr="")

    monkeypatch.setattr(mb.subprocess, "run", fake_run)

    rt.ensure_server_running(
        binary_path=str(exe),
        auto_download=False,
        ssd_models_dir=str(tmp_path / "ssd"),
        local_gguf_dir=str(gguf_dir),
    )

    assert any(
        len(cmd) >= 5 and cmd[1:4] == ["models", "folders", "add"] and Path(cmd[4]) == gguf_dir.resolve()
        for cmd in cli_calls
    )


def test_find_magnitude_binary_auto_migrates_legacy_layout_to_cli_subdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import magnitude_backend as mb

    exe_name = "magnitude.exe" if os.name == "nt" else "magnitude"
    svc_name = "magnitude-service.exe" if os.name == "nt" else "magnitude-service"
    bin_root = tmp_path / "bin" / "magnitude"
    legacy_ver = bin_root / "0.3.29"
    legacy_ver.mkdir(parents=True)
    (legacy_ver / exe_name).write_bytes(b"legacy-exe")
    (legacy_ver / svc_name).write_bytes(b"legacy-svc")
    (bin_root / "current").write_text("0.3.29\n", encoding="utf-8")

    monkeypatch.setattr(mb, "DEFAULT_MAGNITUDE_BIN_DIR", str(bin_root))
    monkeypatch.setattr(mb.shutil, "which", lambda _: None)
    monkeypatch.delenv("ZIGGART_MAGNITUDE_PATH", raising=False)

    found = Path(mb.find_magnitude_binary())
    assert found.is_file()
    assert found.parent.name == "0.3.29"
    assert found.parent.parent.name == "cli"
    assert (found.parent / svc_name).is_file()
    assert (bin_root / "cli" / "current").read_text(encoding="utf-8").strip() == "0.3.29"


def test_extract_modalities_reads_nested_architecture_field():
    import magnitude_backend as mb

    entry = {
        "id": "local:qwen4-35b-a3b-q8_0:a68ed44e2834",
        "name": "Qwen4 35B A3B",
        "architecture": {
            "input_modalities": ["text", "image"],
            "output_modalities": ["text"],
        },
    }
    assert mb._extract_modalities(entry) == ("text", "image")


def test_ensure_model_available_matches_local_display_and_variant_and_waits_for_assessment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import magnitude_backend as mb

    exe = tmp_path / ("magnitude.exe" if os.name == "nt" else "magnitude")
    exe.write_bytes(b"fake")
    rt = mb.ManagedMagnitudeRuntime()
    rt._binary_path = str(exe)
    rt._ssd_root = tmp_path
    rt._env = dict(os.environ)

    poll_state = {"n": 0}

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["models", "list"]:
            poll_state["n"] += 1
            settled = poll_state["n"] >= 2
            doc = {
                "preparation": {"assessment": {"complete": settled}},
                "models": [
                    {
                        "modelId": "local:qwen4-35b-a3b-q8_0:a68ed44e2834",
                        "legacyAliases": [],
                        "presentation": {
                            "displayName": "Qwen4 35B A3B",
                            "variantLabel": "UD-Q8_K_XL",
                        },
                        "servingState": {"_tag": "Assessed" if settled else "Assessing"},
                    }
                ],
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(doc), stderr="")
        raise AssertionError(f"Unexpected CLI call: {cmd}")

    def fake_fetch():
        if poll_state["n"] < 2:
            return []
        return [
            {
                "id": "local:qwen4-35b-a3b-q8_0:a68ed44e2834",
                "name": "Qwen4 35B A3B",
                "architecture": {"input_modalities": ["text", "image"]},
            }
        ]

    monkeypatch.setenv("ZIGGART_ALLOWED_MAGNITUDE_MODELS", "Qwen4-35B-A3B-UD-Q8_K_XL")
    monkeypatch.setattr(mb.subprocess, "run", fake_run)
    monkeypatch.setattr(rt, "fetch_served_models", fake_fetch)
    monkeypatch.setattr(mb.time, "sleep", lambda _s: None)

    info = rt.ensure_model_available("Qwen4-35B-A3B-UD-Q8_K_XL", auto_pull=False)
    assert info["id"] == "local:qwen4-35b-a3b-q8_0:a68ed44e2834"
    assert info["input_modalities"] == ["text", "image"]


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object containment is Windows-only")
def test_windows_job_object_contains_suspended_process_with_kill_on_close():
    import ctypes
    import sys
    import magnitude_backend as mb

    job = mb._WindowsJobObject()
    assert job.handle
    try:
        flags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            | mb._CREATE_SUSPENDED
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; print('contained'); time.sleep(0.05)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )
        try:
            assigned = job.assign_and_resume(proc)
            assert assigned is True
            # Verify kernel reports process is in our Job Object
            in_job = ctypes.c_int(0)
            ok = ctypes.windll.kernel32.IsProcessInJob(
                ctypes.c_void_p(int(proc._handle)),
                ctypes.c_void_p(job.handle),
                ctypes.byref(in_job),
            )
            assert ok != 0
            assert in_job.value != 0
            out, _ = proc.communicate(timeout=10)
            assert b"contained" in out
            assert proc.returncode == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2)
    finally:
        job.close(terminate=True)
        assert job.handle == 0


def test_magnitude_catalog_includes_nemochonk_and_muse_glimmer():
    import magnitude_backend as mb

    nc_label = "NemoChonk-Nano 95B-A7B Uncensored Q4 (MoE · HF)"
    mg_label = "Muse-Glimmer 1.5 30B Uncensored (Dense · Vision + Chat)"
    assert nc_label in mb.MAGNITUDE_CATALOG_PRESETS
    assert mg_label in mb.MAGNITUDE_CATALOG_PRESETS
    assert (
        mb.MAGNITUDE_CATALOG_PRESETS[nc_label]["id"]
        == "AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF:Q4_K_M"
    )
    assert (
        mb.MAGNITUDE_CATALOG_PRESETS[mg_label]["id"]
        == "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M"
    )
    assert mb.MAGNITUDE_CATALOG_PRESETS[nc_label]["modalities"] == ()
    assert mb.MAGNITUDE_CATALOG_PRESETS[mg_label]["modalities"] == ()
    assert mb.resolve_preset_model_id(nc_label) == "AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF:Q4_K_M"
    assert mb.resolve_preset_model_id(mg_label) == "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M"


def test_match_served_model_respects_colon_quant_hint():
    import magnitude_backend as mb

    rt = mb.ManagedMagnitudeRuntime()
    served = [
        {"id": "local:nemochonk-q8", "name": "NemoChonk-Nano-95B-A7B-Uncensored-GGUF"},
    ]
    assert (
        rt._match_served_model("AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF:Q4_K_M", served)
        is None
    )


def test_ensure_model_available_waits_for_cli_inventory_after_pull(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import magnitude_backend as mb

    fake_bin = tmp_path / "magnitude.exe"
    fake_bin.write_bytes(b"")
    rt = mb.ManagedMagnitudeRuntime()
    rt._binary_path = str(fake_bin)
    rt._ssd_root = tmp_path

    state = {"pulled": False, "cli_calls": 0}

    def fake_fetch_served():
        if state["pulled"] and state["cli_calls"] >= 2:
            return [{"id": "local:nemochonk-q4_k_m", "input_modalities": ["text", "image"]}]
        return []

    def fake_cli_inv():
        if not state["pulled"]:
            return {"models": [], "preparation": {"assessment": {"complete": True}, "discovery": {"complete": True}}}
        state["cli_calls"] += 1
        tag = "assessing" if state["cli_calls"] == 1 else "ready"
        return {
            "models": [
                {
                    "modelId": "local:nemochonk-q4_k_m",
                    "presentation": {"displayName": "NemoChonk-Nano-95B-A7B-Uncensored-GGUF", "variantLabel": "Q4_K_M"},
                    "servingState": {"_tag": tag},
                }
            ]
        }

    def fake_run(cmd, **kw):
        assert cmd[1:3] == ["models", "pull"]
        state["pulled"] = True
        return subprocess.CompletedProcess(cmd, 0, stdout="pulled", stderr="")

    monkeypatch.setattr(rt, "fetch_served_models", fake_fetch_served)
    monkeypatch.setattr(rt, "_fetch_cli_models_inventory", fake_cli_inv)
    monkeypatch.setattr(mb.subprocess, "run", fake_run)
    monkeypatch.setattr(mb.time, "sleep", lambda _s: None)

    info = rt.ensure_model_available(
        "AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF:Q4_K_M",
        auto_pull=True,
    )
    assert state["pulled"] is True
    assert state["cli_calls"] >= 2
    assert info["id"] == "local:nemochonk-q4_k_m"
    assert info["input_modalities"] == ["text", "image"]


def test_ensure_model_available_reports_real_serving_state_for_unservable_local_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import magnitude_backend as mb

    exe = tmp_path / "cli" / "0.3.44" / "magnitude.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    rt = mb.ManagedMagnitudeRuntime()
    rt._binary_path = str(exe)
    rt._ssd_root = tmp_path

    def fake_cli_inv():
        return {
            "models": [
                {
                    "modelId": "local:nemochonk-nano-95b-a7b-preview-uncensored-q4_k_m:8252e17fd6b6",
                    "presentation": {
                        "displayName": "NemoChonk-Nano-95B-A7B-Preview-Uncensored",
                        "variantLabel": "Q4_K_M",
                    },
                    "servingState": {
                        "_tag": "Unsupported",
                        "reason": "unsupported gguf arch nemochonk",
                    },
                }
            ]
        }

    monkeypatch.setenv(
        "ZIGGART_ALLOWED_MAGNITUDE_MODELS",
        "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M",
    )
    monkeypatch.setattr(rt, "fetch_served_models", lambda: [])
    monkeypatch.setattr(rt, "_fetch_cli_models_inventory", fake_cli_inv)
    monkeypatch.setattr(mb.time, "sleep", lambda _s: None)

    with pytest.raises(mb.MagnitudeBackendError) as exc_info:
        rt.ensure_model_available(
            "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M",
            auto_pull=False,
            allow_runtime_upgrade=False,
        )
    msg = str(exc_info.value)
    assert "local:nemochonk-nano-95b-a7b-preview-uncensored-q4_k_m:8252e17fd6b6" in msg
    assert "Unsupported" in msg
    assert "unsupported gguf arch nemochonk" in msg
    assert "v0.3.44" in msg
    assert "not downloaded locally" not in msg


def test_ensure_model_available_auto_upgrades_portable_runtime_when_local_model_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import magnitude_backend as mb

    monkeypatch.setattr(mb, "DEFAULT_MAGNITUDE_BIN_DIR", str(tmp_path))
    old_exe = tmp_path / "cli" / "0.3.44" / "magnitude.exe"
    new_exe = tmp_path / "cli" / "0.3.46" / "magnitude.exe"
    old_exe.parent.mkdir(parents=True)
    new_exe.parent.mkdir(parents=True)
    old_exe.write_bytes(b"")
    new_exe.write_bytes(b"")

    rt = mb.ManagedMagnitudeRuntime()
    rt._binary_path = str(old_exe)
    rt._ssd_root = tmp_path
    state = {"upgraded": False, "restarted": False}

    def fake_download(progress_cb=None):
        state["upgraded"] = True
        return str(new_exe)

    def fake_ensure_server(**kw):
        state["restarted"] = True
        rt._binary_path = str(new_exe)
        return rt._api_base

    def fake_served():
        if state["restarted"]:
            return [
                {
                    "id": "local:nemochonk-nano-95b-a7b-preview-uncensored-q4_k_m:8252e17fd6b6",
                    "input_modalities": ["text", "image"],
                }
            ]
        return []

    def fake_cli_inv():
        return {
            "models": [
                {
                    "modelId": "local:nemochonk-nano-95b-a7b-preview-uncensored-q4_k_m:8252e17fd6b6",
                    "presentation": {
                        "displayName": "NemoChonk-Nano-95B-A7B-Preview-Uncensored",
                        "variantLabel": "Q4_K_M",
                    },
                    "servingState": {"_tag": "Ready" if state["restarted"] else "Unsupported"},
                }
            ]
        }

    monkeypatch.setenv(
        "ZIGGART_ALLOWED_MAGNITUDE_MODELS",
        "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M",
    )
    monkeypatch.setattr(mb, "download_magnitude_runtime", fake_download)
    monkeypatch.setattr(rt, "ensure_server_running", fake_ensure_server)
    monkeypatch.setattr(rt, "fetch_served_models", fake_served)
    monkeypatch.setattr(rt, "_fetch_cli_models_inventory", fake_cli_inv)
    monkeypatch.setattr(mb.time, "sleep", lambda _s: None)

    info = rt.ensure_model_available(
        "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M",
        auto_pull=False,
        allow_runtime_upgrade=True,
    )
    assert state["upgraded"] is True
    assert state["restarted"] is True
    assert info["id"] == "local:nemochonk-nano-95b-a7b-preview-uncensored-q4_k_m:8252e17fd6b6"
    assert info["input_modalities"] == ["text", "image"]


def test_ensure_model_available_synthesizes_ready_cli_model_when_served_lags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import magnitude_backend as mb

    exe = tmp_path / "cli" / "0.3.46" / "magnitude.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    rt = mb.ManagedMagnitudeRuntime()
    rt._binary_path = str(exe)
    rt._ssd_root = tmp_path

    monkeypatch.setenv(
        "ZIGGART_ALLOWED_MAGNITUDE_MODELS",
        "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M",
    )
    monkeypatch.setattr(rt, "fetch_served_models", lambda: [])
    monkeypatch.setattr(
        rt,
        "_fetch_cli_models_inventory",
        lambda: {
            "models": [
                {
                    "modelId": "local:nemochonk-nano-95b-a7b-preview-uncensored-q4_k_m:8252e17fd6b6",
                    "presentation": {
                        "displayName": "NemoChonk-Nano-95B-A7B-Preview-Uncensored",
                        "variantLabel": "Q4_K_M",
                    },
                    "input_modalities": ["text", "image"],
                    "servingState": {"_tag": "Ready"},
                }
            ]
        },
    )
    monkeypatch.setattr(mb.time, "sleep", lambda _s: None)

    info = rt.ensure_model_available(
        "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M",
        auto_pull=False,
    )
    assert info["id"] == "local:nemochonk-nano-95b-a7b-preview-uncensored-q4_k_m:8252e17fd6b6"
    assert info["input_modalities"] == ["text", "image"]


def test_ensure_model_available_calls_models_load_when_assessing_stalls_and_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import subprocess
    import magnitude_backend as mb

    exe = tmp_path / "cli" / "0.3.47" / "magnitude.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    rt = mb.ManagedMagnitudeRuntime()
    rt._binary_path = str(exe)
    rt._ssd_root = tmp_path

    cid = "local:nemochonk-nano-95b-a7b-preview-uncensored-q4_k_m:8252e17fd6b6"
    load_cmds: list[list[str]] = []

    def fake_run(cmd, **kw):
        load_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="Loaded", stderr="")

    monkeypatch.setattr(rt, "fetch_served_models", lambda: [])
    monkeypatch.setattr(
        rt,
        "_fetch_cli_models_inventory",
        lambda: {
            "models": [
                {
                    "modelId": cid,
                    "presentation": {
                        "displayName": "NemoChonk-Nano-95B-A7B-Preview-Uncensored",
                        "variantLabel": "Q4_K_M",
                    },
                    "servingState": {"_tag": "Assessing", "profile": {"contextLength": 1048576}},
                }
            ]
        },
    )
    monkeypatch.setattr(mb.subprocess, "run", fake_run)
    monkeypatch.setattr(mb.time, "sleep", lambda _s: None)

    monkeypatch.setenv(
        "ZIGGART_ALLOWED_MAGNITUDE_MODELS",
        "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M",
    )
    info = rt.ensure_model_available(
        "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M",
        auto_pull=False,
        assess_timeout=10.0,
    )
    assert info["id"] == cid
    assert any(cmd[-3:] == ["models", "load", cid] for cmd in load_cmds)


def test_ensure_model_available_reports_models_load_error_and_server_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import subprocess
    import magnitude_backend as mb

    exe = tmp_path / "cli" / "0.3.47" / "magnitude.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    rt = mb.ManagedMagnitudeRuntime()
    rt._binary_path = str(exe)
    rt._ssd_root = tmp_path
    rt._output_tail.append("engine: nemochonk fit check failed for 1048576 ctx")

    cid = "local:nemochonk-nano-95b-a7b-preview-uncensored-q4_k_m:8252e17fd6b6"

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr="Error: Model requires 64 GiB RAM+VRAM for 1048576 context",
        )

    monkeypatch.setattr(rt, "fetch_served_models", lambda: [])
    monkeypatch.setattr(
        rt,
        "_fetch_cli_models_inventory",
        lambda: {
            "models": [
                {
                    "modelId": cid,
                    "presentation": {
                        "displayName": "NemoChonk-Nano-95B-A7B-Preview-Uncensored",
                        "variantLabel": "Q4_K_M",
                    },
                    "servingState": {"_tag": "Assessing", "profile": {"contextLength": 1048576}},
                }
            ]
        },
    )
    monkeypatch.setattr(mb.subprocess, "run", fake_run)
    monkeypatch.setattr(mb.time, "sleep", lambda _s: None)

    monkeypatch.setenv(
        "ZIGGART_ALLOWED_MAGNITUDE_MODELS",
        "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M",
    )
    with pytest.raises(mb.MagnitudeBackendError) as exc_info:
        rt.ensure_model_available(
            "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M",
            auto_pull=False,
            allow_runtime_upgrade=False,
            assess_timeout=10.0,
        )
    msg = str(exc_info.value)
    assert "Model requires 64 GiB RAM+VRAM" in msg
    assert "nemochonk fit check failed" in msg


def test_ensure_model_available_proceeds_on_demand_when_assessing_and_load_subcmd_unsupported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import subprocess
    import magnitude_backend as mb

    exe = tmp_path / "cli" / "0.3.47" / "magnitude.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    rt = mb.ManagedMagnitudeRuntime()
    rt._binary_path = str(exe)
    rt._ssd_root = tmp_path

    cid = "local:nemochonk-nano-95b-a7b-preview-uncensored-q4_k_m:8252e17fd6b6"

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(
            cmd,
            2,
            stdout="",
            stderr="error: unrecognized subcommand 'load'",
        )

    monkeypatch.setattr(rt, "fetch_served_models", lambda: [])
    monkeypatch.setattr(
        rt,
        "_fetch_cli_models_inventory",
        lambda: {
            "models": [
                {
                    "modelId": cid,
                    "presentation": {
                        "displayName": "NemoChonk-Nano-95B-A7B-Preview-Uncensored",
                        "variantLabel": "Q4_K_M",
                    },
                    "servingState": {"_tag": "Assessing", "profile": {"contextLength": 1048576}},
                }
            ]
        },
    )
    monkeypatch.setattr(mb.subprocess, "run", fake_run)
    monkeypatch.setattr(mb.time, "sleep", lambda _s: None)

    # Simulate wall-clock passing the assess deadline after a few polls
    ticks = iter([0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 4.0, 5.0, 20.0, 25.0, 30.0])
    monkeypatch.setattr(mb.time, "monotonic", lambda: next(ticks, 30.0))

    monkeypatch.setenv(
        "ZIGGART_ALLOWED_MAGNITUDE_MODELS",
        "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M",
    )
    info = rt.ensure_model_available(
        "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M",
        auto_pull=False,
        assess_timeout=10.0,
    )
    assert info["id"] == cid
