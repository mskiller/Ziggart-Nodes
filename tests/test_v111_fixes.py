from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import os
import struct
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "ziggart_v111_fixes_test"


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(f"{PACKAGE}.{name}", ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package

embedded_model = load_module("embedded_model", "embedded_model.py")
nodes = load_module("nodes", "nodes.py")
detailer_nodes = load_module("detailer_nodes", "detailer_nodes.py")
addon_nodes = load_module("addon_nodes", "addon_nodes.py")
three_d_nodes = load_module("three_d_nodes", "three_d_nodes.py")
avatar_nodes = load_module("avatar_nodes", "avatar_nodes.py")


def _make_humanoid_dummy_mesh() -> dict:
    """Create a minimal synthetic humanoid-proportioned triangle mesh."""
    verts = []
    faces = []
    n_rings = 14
    n_seg = 10
    for r_i in range(n_rings):
        y = -0.75 + (1.50 * r_i / float(n_rings - 1))
        radius = 0.14 if abs(y) < 0.45 else 0.12
        for s_i in range(n_seg):
            ang = (2.0 * np.pi * s_i) / n_seg
            x = np.cos(ang) * radius
            z = np.sin(ang) * radius
            if 0.30 <= y <= 0.44 and abs(np.cos(ang)) > 0.7:
                x *= 3.0
            verts.append([x, y, z])

    for r_i in range(n_rings - 1):
        for s_i in range(n_seg):
            i0 = r_i * n_seg + s_i
            i1 = r_i * n_seg + ((s_i + 1) % n_seg)
            i2 = (r_i + 1) * n_seg + ((s_i + 1) % n_seg)
            i3 = (r_i + 1) * n_seg + s_i
            faces.append([i0, i1, i2])
            faces.append([i0, i2, i3])

    v_arr = np.asarray(verts, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    c_arr = np.full((len(v_arr), 3), [0.85, 0.72, 0.68], dtype=np.float32)
    return {
        "vertices": v_arr,
        "faces": f_arr,
        "vertex_colors": c_arr,
        "normals": three_d_nodes.compute_vertex_normals(v_arr, f_arr),
    }


def _strip_glb_extras_ziggart_spring_chains(vrm_path: Path) -> None:
    """Rewrite a binary .vrm/.glb removing extras.ziggart_spring_chains to exercise VRMC_springBone fallback."""
    raw = vrm_path.read_bytes()
    magic, version, _total_len = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF" and version == 2
    json_len, json_type = struct.unpack_from("<I4s", raw, 12)
    assert json_type == b"JSON"
    json_end = 20 + json_len
    gltf = json.loads(raw[20:json_end].decode("utf-8").strip())
    bin_len, bin_type = struct.unpack_from("<I4s", raw, json_end)
    assert bin_type == b"BIN\x00"
    bin_blob = raw[json_end + 8 : json_end + 8 + bin_len]

    extras = gltf.get("extras")
    if isinstance(extras, dict):
        extras.pop("ziggart_spring_chains", None)
        if not extras:
            gltf.pop("extras", None)

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    rem = len(json_bytes) % 4
    if rem:
        json_bytes += b" " * (4 - rem)
    new_total = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    out = (
        struct.pack("<4sII", b"glTF", 2, new_total)
        + struct.pack("<I4s", len(json_bytes), b"JSON")
        + json_bytes
        + struct.pack("<I4s", len(bin_blob), b"BIN\x00")
        + bin_blob
    )
    vrm_path.write_bytes(out)


class V111EmbeddedModelFixesTests(unittest.TestCase):
    def test_model_config_uses_local_vram(self):
        for local_backend in ("auto", "in_process_gguf", "llama_server"):
            cfg = embedded_model.ModelConfig(backend=local_backend)
            self.assertTrue(cfg.uses_local_vram, f"Expected uses_local_vram=True for {local_backend}")

        for remote_backend in ("openai_compatible", "openai_api"):
            cfg = embedded_model.ModelConfig(backend=remote_backend)
            self.assertFalse(cfg.uses_local_vram, f"Expected uses_local_vram=False for {remote_backend}")

    def test_vram_evictor_registry_and_exclude(self):
        calls: list[str] = []
        with embedded_model._VRAM_EVICTORS_LOCK:
            saved_evictors = dict(embedded_model._VRAM_EVICTORS)
            embedded_model._VRAM_EVICTORS.clear()

        try:
            with self.assertRaises(ValueError):
                embedded_model.register_vram_evictor("", lambda: None)
            with self.assertRaises(ValueError):
                embedded_model.register_vram_evictor("bad", "not_callable")  # type: ignore[arg-type]

            embedded_model.register_vram_evictor("3d", lambda: calls.append("3d"))
            embedded_model.register_vram_evictor("vlm", lambda: calls.append("vlm"))
            embedded_model.register_vram_evictor("boom", lambda: (_ for _ in ()).throw(RuntimeError("ignore")))

            embedded_model.release_ziggart_vram(exclude="3d")
            self.assertEqual(calls, ["vlm"])

            calls.clear()
            embedded_model.release_ziggart_vram()
            self.assertEqual(set(calls), {"3d", "vlm"})
        finally:
            with embedded_model._VRAM_EVICTORS_LOCK:
                embedded_model._VRAM_EVICTORS.clear()
                embedded_model._VRAM_EVICTORS.update(saved_evictors)

    def test_is_compatible_loaded_config_reuses_threads_and_timeout_and_detects_ctx_kv(self):
        base_local = embedded_model.ModelConfig(
            model_path="model.gguf",
            mmproj_path="mmproj.gguf",
            context_size=8192,
            gpu_layers=-1,
            threads=4,
            request_timeout=300.0,
            kv_cache_type="f16",
            backend="in_process_gguf",
        )
        mgr = embedded_model.EmbeddedModelManager()
        mgr._model = object()
        mgr._config = base_local

        # Changing threads triggers reload (L3), while changing request_timeout reuses the loaded local model cleanly
        self.assertFalse(
            mgr._is_compatible_loaded_config(
                embedded_model.ModelConfig(
                    model_path="model.gguf",
                    mmproj_path="mmproj.gguf",
                    context_size=8192,
                    gpu_layers=-1,
                    threads=8,
                    request_timeout=600.0,
                    kv_cache_type="f16",
                    backend="in_process_gguf",
                )
            )
        )
        self.assertTrue(
            mgr._is_compatible_loaded_config(
                embedded_model.ModelConfig(
                    model_path="model.gguf",
                    mmproj_path="mmproj.gguf",
                    context_size=8192,
                    gpu_layers=-1,
                    threads=4,
                    request_timeout=600.0,
                    kv_cache_type="f16",
                    backend="in_process_gguf",
                )
            )
        )
        # load() updates self._config with the new request_timeout on reuse
        reused_cfg = embedded_model.ModelConfig(
            model_path="model.gguf",
            mmproj_path="mmproj.gguf",
            context_size=8192,
            gpu_layers=-1,
            threads=4,
            request_timeout=600.0,
            kv_cache_type="f16",
            backend="in_process_gguf",
        )
        mgr.load(reused_cfg, unload_comfy_models=False)
        self.assertEqual(mgr._config.request_timeout, 600.0)
        self.assertEqual(mgr._config.threads, 4)
        self.assertEqual(mgr.reuse_count, 1)

        # Changing context_size or kv_cache_type triggers reload
        self.assertFalse(
            mgr._is_compatible_loaded_config(
                embedded_model.ModelConfig(
                    model_path="model.gguf",
                    mmproj_path="mmproj.gguf",
                    context_size=16384,
                    gpu_layers=-1,
                    threads=4,
                    request_timeout=300.0,
                    kv_cache_type="f16",
                    backend="in_process_gguf",
                )
            )
        )
        self.assertFalse(
            mgr._is_compatible_loaded_config(
                embedded_model.ModelConfig(
                    model_path="model.gguf",
                    mmproj_path="mmproj.gguf",
                    context_size=8192,
                    gpu_layers=-1,
                    threads=4,
                    request_timeout=300.0,
                    kv_cache_type="q8_0",
                    backend="in_process_gguf",
                )
            )
        )

        base_openai = embedded_model.ModelConfig(
            backend="openai_compatible",
            api_base_url="http://127.0.0.1:8080/v1",
            api_model="local-vlm",
            context_size=8192,
            threads=4,
            request_timeout=120.0,
        )
        mgr_api = embedded_model.EmbeddedModelManager()
        mgr_api._config = base_openai
        self.assertTrue(
            mgr_api._is_compatible_loaded_config(
                embedded_model.ModelConfig(
                    backend="openai_compatible",
                    api_base_url="http://127.0.0.1:8080/v1",
                    api_model="local-vlm",
                    context_size=8192,
                    threads=8,
                    request_timeout=240.0,
                )
            )
        )
        self.assertFalse(
            mgr_api._is_compatible_loaded_config(
                embedded_model.ModelConfig(
                    backend="openai_compatible",
                    api_base_url="http://127.0.0.1:8080/v1",
                    api_model="local-vlm",
                    context_size=16384,
                    threads=4,
                    request_timeout=120.0,
                )
            )
        )

    def test_safe_extract_tar_gz_extracts_valid_and_blocks_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            valid_tar = tmp_dir / "valid.tar.gz"
            dest_ok = tmp_dir / "dest_ok"
            dest_ok.mkdir()

            with tarfile.open(valid_tar, "w:gz") as tf:
                payload = b"hello llama-server"
                info = tarfile.TarInfo("bin/hello.txt")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))

            embedded_model._safe_extract_tar_gz(valid_tar, dest_ok)
            self.assertEqual((dest_ok / "bin" / "hello.txt").read_bytes(), b"hello llama-server")

            evil_tar = tmp_dir / "evil.tar.gz"
            dest_parent = tmp_dir / "jail"
            dest_bad = dest_parent / "inner"
            dest_bad.mkdir(parents=True)
            with tarfile.open(evil_tar, "w:gz") as tf:
                payload = b"pwned"
                info = tarfile.TarInfo("../escape.txt")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))

            with self.assertRaises(embedded_model.EmbeddedLlamaError):
                embedded_model._safe_extract_tar_gz(evil_tar, dest_bad)
            self.assertFalse((dest_parent / "escape.txt").exists())

    def test_invoke_local_completion_syncs_enable_thinking_to_model_chat_handler_when_handler_is_none(self):
        class FakeChatHandler:
            def __init__(self):
                self.enable_thinking = True
                self.extra_template_arguments = {"enable_thinking": True}

        class FakeModel:
            def __init__(self):
                self.chat_handler = FakeChatHandler()
                self.observed_states: list[tuple[bool, bool]] = []

            def create_chat_completion(self, **kwargs):
                self.observed_states.append(
                    (
                        bool(self.chat_handler.enable_thinking),
                        bool(self.chat_handler.extra_template_arguments.get("enable_thinking")),
                    )
                )
                return {"choices": [{"message": {"content": "ok"}}]}

        mgr = embedded_model.EmbeddedModelManager()
        fake_model = FakeModel()
        mgr._model = fake_model
        mgr._handler = None

        res = mgr._invoke_local_completion(
            [{"role": "user", "content": "hello"}],
            max_tokens=32,
            temperature=0.2,
            top_p=0.9,
            top_k=40,
            seed=-1,
            enable_thinking=False,
            response_format=None,
            stream=False,
        )
        self.assertEqual(res["choices"][0]["message"]["content"], "ok")
        self.assertIs(fake_model.chat_handler.enable_thinking, False)
        self.assertIs(fake_model.chat_handler.extra_template_arguments["enable_thinking"], False)
        self.assertEqual(fake_model.observed_states, [(False, False)])

    def test_load_auto_text_only_thinking_arch_routes_to_llama_server_when_binary_available(self):
        cfg = embedded_model.ModelConfig(
            model_path="C:/models/qwen35-text.gguf",
            mmproj_path="",
            backend="auto",
            llama_server_path="C:/fake/llama-server.exe",
            auto_download_llama_server=False,
        )
        mgr = embedded_model.EmbeddedModelManager()

        with (
            mock.patch.object(embedded_model, "release_ziggart_vram"),
            mock.patch.object(
                embedded_model,
                "read_gguf_metadata",
                return_value={"general.architecture": "qwen35", "has_chat_template": True},
            ),
            mock.patch.object(
                embedded_model,
                "find_llama_server_binary",
                return_value="C:/fake/llama-server.exe",
            ),
            mock.patch.object(mgr, "_start_llama_server") as m_start_srv,
        ):
            mgr.load(cfg, unload_comfy_models=False)

        m_start_srv.assert_called_once_with(cfg, "qwen35")


class V111NodesAndSecurityFixesTests(unittest.TestCase):
    def test_gguf_vision_prompt_bundle_json_schema_validation_and_thinking_override(self):
        opt = nodes.GGUFVisionPrompt.INPUT_TYPES()["optional"]
        self.assertEqual(
            list(opt.keys())[-7:],
            [
                "verbose_cli",
                "json_schema",
                "reasoning_effort",
                "extra_shards",
                "n_cpu_moe",
                "override_tensors",
                "speculative_mtp",
            ],
        )

        api_cfg = embedded_model.ModelConfig(
            backend="openai_compatible",
            api_base_url="http://127.0.0.1:8080/v1",
            api_model="test-vlm",
            context_size=4096,
        )
        node = nodes.GGUFVisionPrompt()

        # Invalid JSON syntax in prompt_bundle["json_schema"] must raise ValueError
        with self.assertRaises(ValueError):
            node.generate(
                model="[No model GGUF found]",
                mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
                system_prompt="sys",
                prompt="usr",
                free_vram_after=True,
                enable_thinking=True,
                vlm_config=api_cfg,
                prompt_bundle={"json_schema": "{not valid json"},
            )

        # Non-object JSON schema (list string or non-dict) must raise ValueError
        with self.assertRaises(ValueError):
            node.generate(
                model="[No model GGUF found]",
                mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
                system_prompt="sys",
                prompt="usr",
                free_vram_after=True,
                enable_thinking=True,
                vlm_config=api_cfg,
                prompt_bundle={"json_schema": "[1, 2, 3]"},
            )
        with self.assertRaises(ValueError):
            node.generate(
                model="[No model GGUF found]",
                mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
                system_prompt="sys",
                prompt="usr",
                free_vram_after=True,
                enable_thinking=True,
                vlm_config=api_cfg,
                prompt_bundle={"json_schema": [1, 2, 3]},
            )

        # Valid json_schema (JSON string or dict) in prompt_bundle must force enable_thinking=False and pass response_format
        schema_dict = {"type": "object", "properties": {"title": {"type": "string"}}}
        expected_rf = {
            "type": "json_object",
            "schema": {
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "title": "ziggart_output",
            },
        }
        for schema_val in (json.dumps(schema_dict), schema_dict):
            fake_mgr = mock.MagicMock()
            fake_mgr.chat.return_value = '{"title": "Cyber Cat"}'

            with mock.patch.object(nodes, "MODEL_MANAGER", fake_mgr):
                answer, _comp, _subj, _style, _sess = node.generate(
                    model="[No model GGUF found]",
                    mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
                    system_prompt="sys",
                    prompt="Describe as JSON",
                    free_vram_after=True,
                    enable_thinking=True,
                    vlm_config=api_cfg,
                    prompt_bundle={"json_schema": schema_val, "enable_thinking": True},
                )

            self.assertEqual(answer, '{"title": "Cyber Cat"}')
            fake_mgr.chat.assert_called_once()
            chat_kwargs = fake_mgr.chat.call_args.kwargs
            self.assertIs(chat_kwargs["enable_thinking"], False)
            self.assertEqual(chat_kwargs["response_format"], expected_rf)

    def test_submit_vision_chat_action_requires_valid_session_token(self):
        node_id = "test_v111_token_gate"
        session = nodes._ActiveVisionChatSession(
            node_id=node_id,
            initial_prompt="Initial prompt",
            llm_messages=[{"role": "user", "content": "init"}],
            visual_parts=[],
            system_prompt="sys",
            thumbnail_uri="",
            can_reply=False,
        )
        with nodes._VISION_CHAT_LOCK:
            nodes._VISION_CHAT_SESSIONS[node_id] = session

        try:
            # Missing / empty session_token must be rejected
            res_missing = nodes.submit_vision_chat_action(node_id, "update_prompt", {"prompt": "hacked"})
            self.assertFalse(res_missing["ok"])
            self.assertIn("token", res_missing["error"].lower())

            res_empty = nodes.submit_vision_chat_action(
                node_id, "update_prompt", {"prompt": "hacked", "session_token": ""}
            )
            self.assertFalse(res_empty["ok"])
            self.assertIn("token", res_empty["error"].lower())

            # Mismatched session_token must be rejected
            res_wrong = nodes.submit_vision_chat_action(
                node_id, "update_prompt", {"prompt": "hacked", "session_token": "wrong-token-123"}
            )
            self.assertFalse(res_wrong["ok"])
            self.assertIn("token", res_wrong["error"].lower())
            self.assertEqual(session.current_prompt, "Initial prompt")

            # Matching token succeeds
            res_ok = nodes.submit_vision_chat_action(
                node_id,
                "update_prompt",
                {"prompt": "Edited prompt", "session_token": session.session_token},
            )
            self.assertTrue(res_ok["ok"])
            self.assertEqual(session.current_prompt, "Edited prompt")
        finally:
            with nodes._VISION_CHAT_LOCK:
                nodes._VISION_CHAT_SESSIONS.pop(node_id, None)

    def test_option_a_path_confinement_and_folder_queue_scan_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            outside_dir = Path(tmp) / "outside"
            allowed_dir = Path(tmp) / "allowed"
            outside_dir.mkdir()
            allowed_dir.mkdir()
            Image.new("RGB", (8, 8), (10, 20, 30)).save(outside_dir / "img_out.png")
            Image.new("RGB", (8, 8), (40, 50, 60)).save(allowed_dir / "img_ok.png")

            # Direct _assert_allowed_host_path checks — always enforced even when is_remote=False
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ZIGGART_ALLOWED_PATH_ROOTS", None)
                os.environ.pop("ZIGGART_ALLOWED_MODEL_DIRS", None)
                os.environ["ZIGGART_ALLOW_EXTERNAL_PATHS"] = "1"
                os.environ.pop("ZIGGART_STRICT_LOCAL_PATHS", None)

                with self.assertRaises(PermissionError):
                    nodes._assert_allowed_host_path(outside_dir, is_remote=False)
                with self.assertRaises(PermissionError):
                    nodes._assert_allowed_host_path(outside_dir, is_remote=True)

            with mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": str(allowed_dir)}):
                self.assertEqual(
                    nodes._assert_allowed_host_path(allowed_dir / "img_ok.png", is_remote=False),
                    (allowed_dir / "img_ok.png").resolve(),
                )
                self.assertEqual(
                    nodes._assert_allowed_host_path(allowed_dir / "img_ok.png", is_remote=True),
                    (allowed_dir / "img_ok.png").resolve(),
                )
                with self.assertRaises(PermissionError):
                    nodes._assert_allowed_host_path(outside_dir, is_remote=False)
                with self.assertRaises(PermissionError):
                    nodes._assert_allowed_host_path(outside_dir, is_remote=True)

            # Route handler check for POST /ziggart/folder_queue/scan
            registered_post_routes: dict[str, object] = {}

            class FakeRoutes:
                def post(self, path: str):
                    def _decorator(fn):
                        registered_post_routes[path] = fn
                        return fn

                    return _decorator

                def get(self, path: str):
                    return lambda fn: fn

            class FakePromptServer:
                instance = types.SimpleNamespace(routes=FakeRoutes())

            fake_server_mod = types.ModuleType("server")
            fake_server_mod.PromptServer = FakePromptServer

            try:
                with mock.patch.dict(sys.modules, {"server": fake_server_mod}):
                    route_nodes = load_module("nodes_route_check", "nodes.py")
            finally:
                sys.modules.pop(f"{PACKAGE}.nodes_route_check", None)

            self.assertIn("/ziggart/folder_queue/scan", registered_post_routes)
            scan_handler = registered_post_routes["/ziggart/folder_queue/scan"]
            self.assertIsNotNone(route_nodes)

            class FakeRequest:
                def __init__(self, payload: dict, remote: str, headers: dict | None = None):
                    self._payload = payload
                    self.remote = remote
                    self.headers = headers or {}
                    self.method = "POST"

                async def json(self):
                    return self._payload

            async def _invoke(folder: Path, remote_ip: str, headers: dict | None = None):
                req = FakeRequest({"folder_path": str(folder)}, remote=remote_ip, headers=headers)
                return await scan_handler(req)

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ZIGGART_ALLOWED_PATH_ROOTS", None)
                os.environ.pop("ZIGGART_ALLOWED_MODEL_DIRS", None)
                os.environ.pop("ZIGGART_ALLOW_EXTERNAL_PATHS", None)
                os.environ.pop("ZIGGART_STRICT_LOCAL_PATHS", None)
                os.environ.pop("ZIGGART_API_KEY", None)

                # Loopback rejected with 403 for out-of-root directory
                resp_local_denied = asyncio.run(_invoke(outside_dir, "127.0.0.1"))
                self.assertEqual(resp_local_denied.status, 403)
                self.assertFalse(json.loads(resp_local_denied.text)["ok"])

                # Unauthenticated remote rejected with 403 by require_local_or_token (H3)
                resp_remote_unauth = asyncio.run(_invoke(allowed_dir, "192.168.1.50"))
                self.assertEqual(resp_remote_unauth.status, 403)

                # Authenticated remote still rejected with 403 for out-of-root directory
                with mock.patch.dict(os.environ, {"ZIGGART_API_KEY": "test-scan-token"}):
                    resp_remote_denied = asyncio.run(
                        _invoke(outside_dir, "192.168.1.50", headers={"Authorization": "Bearer test-scan-token"})
                    )
                    self.assertEqual(resp_remote_denied.status, 403)
                    self.assertFalse(json.loads(resp_remote_denied.text)["ok"])

            # Both loopback and authenticated remote allowed when folder is inside ZIGGART_ALLOWED_PATH_ROOTS
            with mock.patch.dict(
                os.environ,
                {"ZIGGART_ALLOWED_PATH_ROOTS": str(allowed_dir), "ZIGGART_API_KEY": "test-scan-token"},
            ):
                resp_local_ok = asyncio.run(_invoke(allowed_dir, "127.0.0.1"))
                self.assertEqual(resp_local_ok.status, 200)
                self.assertTrue(json.loads(resp_local_ok.text)["ok"])

                resp_remote_ok = asyncio.run(
                    _invoke(allowed_dir, "192.168.1.50", headers={"Authorization": "Bearer test-scan-token"})
                )
                self.assertEqual(resp_remote_ok.status, 200)
                body_ok = json.loads(resp_remote_ok.text)
                self.assertTrue(body_ok["ok"])
                self.assertEqual(body_ok["total_found"], 1)

    def test_openai_vlm_loader_rejects_metadata_ip_and_non_http_schemes(self):
        loader = nodes.ZiggartOpenAIVLMLoader()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ZIGGART_ALLOWED_OPENAI_HOSTS", None)
            for bad_url in (
                "http://169.254.169.254/latest/meta-data",
                "https://169.254.169.254/v1",
                "file:///etc/passwd",
                "ftp://127.0.0.1:8080/v1",
                "javascript:alert(1)",
                "http://127.0.0.1:11434/v1",
            ):
                with self.assertRaises(ValueError, msg=f"Should reject {bad_url}"):
                    loader.create_config(api_base_url=bad_url, model_name="test")

    def test_addon_nodes_extract_first_json_object_non_greedy(self):
        raw = (
            'Here is the first object: {"label": "face", "confidence": 0.95} '
            'and a second object: {"label": "hand", "confidence": 0.80}'
        )
        parsed = addon_nodes._extract_first_json_object(raw)
        self.assertEqual(parsed, {"label": "face", "confidence": 0.95})

        nested = 'prefix {"outer": {"a": 1}, "b": [1, 2]} trailing {"other": true}'
        self.assertEqual(addon_nodes._extract_first_json_object(nested), {"outer": {"a": 1}, "b": [1, 2]})

        broken_then_valid = "not json {bad} then {\"ok\": 1} and {\"ok\": 2}"
        self.assertEqual(addon_nodes._extract_first_json_object(broken_then_valid), {"ok": 1})


class V111AvatarAndMocapFixesTests(unittest.TestCase):
    def test_vrm_pose_and_mocap_studio_is_changed_behavior(self):
        cls = avatar_nodes.ZiggartVRMPoseAndMocapStudio
        self.assertIsNone(cls.IS_CHANGED(studio_mode="Pose Preset / Manual Sliders"))
        self.assertIsNone(cls.IS_CHANGED(studio_mode="Animated Pose Turntable Batch"))

        tok1 = cls.IS_CHANGED(
            studio_mode="Live Webcam Mocap Capture (Browser Studio)",
            session_id="v111_test_sess",
            webcam_pose_json="",
        )
        self.assertIsInstance(tok1, str)
        self.assertIn("Live Webcam", tok1)

        tok2 = cls.IS_CHANGED(
            studio_mode="Live Webcam Mocap Capture (Browser Studio)",
            session_id="v111_test_sess",
            webcam_pose_json='{"head_yaw": 12}',
        )
        self.assertNotEqual(tok1, tok2)

        avatar_nodes.store_live_studio_capture("v111_test_sess", {"frame_data_url": "data:image/png;base64,AA=="})
        try:
            tok3 = cls.IS_CHANGED(
                studio_mode="Live Webcam Mocap Capture (Browser Studio)",
                session_id="v111_test_sess",
                webcam_pose_json='{"head_yaw": 12}',
            )
            self.assertNotEqual(tok2, tok3)
        finally:
            avatar_nodes._STUDIO_LIVE_CAPTURE_CACHE.pop("v111_test_sess", None)

    def test_vrm_spring_bone_roundtrip_and_fun_fx_preservation(self):
        mesh_data = _make_humanoid_dummy_mesh()
        char_img = np.zeros((1, 32, 32, 3), dtype=np.float32)
        char_img[:, :, :, 0] = 0.7

        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": tmp}),
                mock.patch.object(avatar_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
                mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
            ):
                rigger = avatar_nodes.ZiggartAutoRigger()
                rigged_mesh, _, _ = rigger.rig_character(
                    mesh_data=mesh_data,
                    rig_backend="geometric_capsule_heat",
                    auto_download_weights=False,
                )
                bs_node = avatar_nodes.ZiggartFacialBlendshapeBuilder()
                rigged_with_bs, _ = bs_node.build_blendshapes(rigged_mesh=rigged_mesh)

                hair_node = avatar_nodes.ZiggartHairDeckGenerator()
                hair_data, _, _ = hair_node.generate_hair(
                    image=char_img,
                    style_preset="anime_layered",
                    num_strands=8,
                    segments_per_strand=4,
                    auto_download_weights=False,
                )

                assembler = avatar_nodes.ZiggartVRMAssembler()
                avatar_data, vrm_path_str, _ = assembler.assemble_vrm(
                    rigged_mesh=rigged_with_bs,
                    avatar_title="Spring Roundtrip",
                    export_extension="vrm",
                    hair_data=hair_data,
                    accessory="none",
                )
                vrm_path = Path(vrm_path_str)
                expected_springs = list(avatar_data["spring_chains"])
                self.assertEqual(len(expected_springs), len(hair_data["spring_chains"]))
                self.assertEqual(len(expected_springs), 8)
                orig_hair_start = int(avatar_data["hair_vertex_start"])
                orig_hair_count = int(avatar_data["hair_vertex_count"])
                self.assertGreater(orig_hair_count, 0)

                # 1. Round-trip via extras.ziggart_spring_chains
                loaded_extras = avatar_nodes.load_vrm_or_glb_avatar(vrm_path)
                self.assertIsNotNone(loaded_extras)
                self.assertEqual(len(loaded_extras["spring_chains"]), len(expected_springs))
                self.assertEqual(loaded_extras["spring_chains"][0]["name"], expected_springs[0]["name"])
                self.assertEqual(
                    len(loaded_extras["spring_chains"][0]["joints"]),
                    len(expected_springs[0]["joints"]),
                )

                # 2. Fallback round-trip via VRMC_springBone when extras.ziggart_spring_chains is stripped
                _strip_glb_extras_ziggart_spring_chains(vrm_path)
                loaded_fallback = avatar_nodes.load_vrm_or_glb_avatar(vrm_path)
                self.assertIsNotNone(loaded_fallback)
                self.assertEqual(len(loaded_fallback["spring_chains"]), len(expected_springs))
                self.assertEqual(loaded_fallback["spring_chains"][0]["name"], expected_springs[0]["name"])
                np.testing.assert_allclose(
                    loaded_fallback["spring_chains"][0]["joints"],
                    expected_springs[0]["joints"],
                    atol=1e-4,
                )

                # 3. ZiggartAvatarFunFX preserves existing hair_vertex_start, hair_vertex_count, and spring_chains
                fx_node = avatar_nodes.ZiggartAvatarFunFX()
                updated_avatar, _fx_json = fx_node.apply_fun_fx(
                    avatar_data=avatar_data,
                    physics_preset="Bouncy Anime",
                    add_accessory="cat_ears",
                )
                self.assertEqual(int(updated_avatar["hair_vertex_start"]), orig_hair_start)
                self.assertEqual(int(updated_avatar["hair_vertex_count"]), orig_hair_count)
                self.assertGreaterEqual(len(updated_avatar["spring_chains"]), len(expected_springs))
                self.assertEqual(
                    [c["name"] for c in updated_avatar["spring_chains"][: len(expected_springs)]],
                    [c["name"] for c in expected_springs],
                )


if __name__ == "__main__":
    unittest.main()
