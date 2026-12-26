"""Regression tests for security, auth, API routes, Studio nodes, and core hardening."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_ziggart_sec_test_pkg"


def _load_root_pkg():
    if PACKAGE in sys.modules:
        return sys.modules[PACKAGE]
    spec = importlib.util.spec_from_file_location(
        PACKAGE,
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = mod
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


pkg = _load_root_pkg()
embedded_model = sys.modules[f"{PACKAGE}.embedded_model"]
nodes = sys.modules[f"{PACKAGE}.nodes"]
http_auth = sys.modules[f"{PACKAGE}.ziggart.core.http_auth"]
manifests = sys.modules[f"{PACKAGE}.ziggart.core.manifests"]
bbox_core = sys.modules[f"{PACKAGE}.ziggart.core.bbox"]
detailer_core = sys.modules[f"{PACKAGE}.ziggart.core.detailer_core"]
imaging_core = sys.modules[f"{PACKAGE}.ziggart.core.imaging"]
clip_utils = sys.modules[f"{PACKAGE}.ziggart.core.clip_utils"]
vlm_routes = sys.modules[f"{PACKAGE}.ziggart.api.vlm_routes"]
studio_nodes = sys.modules[f"{PACKAGE}.ziggart.studio_nodes"]


class _FakeRequest:
    def __init__(
        self,
        *,
        body: dict | None = None,
        remote: str = "127.0.0.1",
        headers: dict[str, str] | list[tuple[str, str]] | None = None,
        method: str = "POST",
        query: dict[str, str] | None = None,
        match_info: dict[str, str] | None = None,
        path: str = "",
    ):
        self._body = body
        self.remote = remote
        if isinstance(headers, list):
            self.headers = _MultiHeaders(headers)
        else:
            self.headers = headers or {}
        self.method = method
        self.rel_url = types.SimpleNamespace(query=query or {}, path=path)
        self.query = query or {}
        self.match_info = match_info or {}
        self.path = path

    async def json(self):
        return self._body


class _MultiHeaders:
    def __init__(self, pairs: list[tuple[str, str]]):
        self._pairs = pairs

    def get(self, name: str, default: str | None = None) -> str | None:
        target = name.lower()
        for k, v in self._pairs:
            if k.lower() == target:
                return v
        return default

    def getall(self, name: str, default: list[str] | None = None) -> list[str]:
        target = name.lower()
        vals = [v for k, v in self._pairs if k.lower() == target]
        return vals if vals else (default or [])

    def items(self):
        return list(self._pairs)


class HttpAuthHardeningTests(unittest.TestCase):
    def test_h2_forwarded_header_strict_validation(self):
        # Missing for= directive must fail closed
        self.assertFalse(http_auth.is_loopback_request(_FakeRequest(headers={"Forwarded": "proto=https"})))
        self.assertFalse(http_auth.is_loopback_request(_FakeRequest(headers={"Forwarded": "by=127.0.0.1"})))
        # Multi-element Forwarded where one element lacks for= or has non-loopback must fail closed
        self.assertFalse(
            http_auth.is_loopback_request(_FakeRequest(headers={"Forwarded": "for=127.0.0.1, proto=https"}))
        )
        self.assertFalse(
            http_auth.is_loopback_request(_FakeRequest(headers={"Forwarded": "for=127.0.0.1, for=8.8.8.8"}))
        )
        # Malformed unclosed quote or non-IP must fail closed
        self.assertFalse(http_auth.is_loopback_request(_FakeRequest(headers={"Forwarded": 'for="127.0.0.1'})))
        self.assertFalse(http_auth.is_loopback_request(_FakeRequest(headers={"Forwarded": "for=unknown"})))
        # Valid single and multi-element loopback Forwarded headers pass
        self.assertTrue(http_auth.is_loopback_request(_FakeRequest(headers={"Forwarded": "for=127.0.0.1"})))
        self.assertTrue(
            http_auth.is_loopback_request(
                _FakeRequest(headers={"Forwarded": 'proto=https; for="[::1]:8188", for=127.0.0.1'})
            )
        )

    def test_m1_host_header_blocks_dns_rebinding_on_get(self):
        # Rebinding Host header rejected even on GET without Origin
        rebind_req = _FakeRequest(method="GET", headers={"Host": "evil.rebind.example:8188"})
        self.assertFalse(http_auth.is_valid_local_origin(rebind_req))
        self.assertEqual(http_auth.require_local_or_token(rebind_req).status, 403)

        # Userinfo / malformed port / duplicate Host rejected
        self.assertFalse(
            http_auth.is_valid_local_origin(_FakeRequest(method="GET", headers={"Host": "user@localhost:8188"}))
        )
        self.assertFalse(
            http_auth.is_valid_local_origin(_FakeRequest(method="GET", headers={"Host": "127.0.0.1:badport"}))
        )
        self.assertFalse(
            http_auth.is_valid_local_origin(
                _FakeRequest(method="GET", headers=[("Host", "localhost:8188"), ("Host", "evil.com")])
            )
        )

        # Valid loopback Hosts pass
        for valid_host in ("localhost", "localhost:8188", "127.0.0.1:8188", "[::1]:8188", "::1"):
            ok_req = _FakeRequest(method="GET", headers={"Host": valid_host})
            self.assertTrue(http_auth.is_valid_local_origin(ok_req), f"Expected {valid_host} to be allowed")
            self.assertIsNone(http_auth.require_local_or_token(ok_req))


class VlmRoutesHardeningTests(unittest.TestCase):
    def test_h1_rejects_arbitrary_paths_cwd_probes_and_envvars_without_leaking(self):
        with tempfile.TemporaryDirectory() as tmp:
            secret_gguf = Path(tmp) / "secret_model.gguf"
            secret_gguf.write_bytes(b"GGUF")
            reg_gguf = Path(tmp) / "registered.gguf"
            reg_gguf.write_bytes(b"GGUF")

            fake_fp = types.SimpleNamespace(
                get_filename_list=lambda folder: ["registered.gguf"] if folder == "llm_gguf" else [],
                get_full_path=lambda folder, name: str(reg_gguf)
                if folder == "llm_gguf" and name == "registered.gguf"
                else None,
            )

            async def _run():
                with (
                    mock.patch.dict(
                        os.environ,
                        {"ZIGGART_TEST_SECRET_DIR": tmp, "ZIGGART_ALLOWED_MODEL_DIRS": tmp},
                    ),
                    mock.patch.object(nodes, "folder_paths", fake_fp),
                ):
                    for bad_model in (
                        str(secret_gguf),
                        str(reg_gguf),
                        "../registered.gguf",
                        "$ZIGGART_TEST_SECRET_DIR/secret_model.gguf",
                        "%ZIGGART_TEST_SECRET_DIR%\\secret_model.gguf",
                        "unregistered.gguf",
                    ):
                        req = _FakeRequest(
                            body={"model": bad_model, "messages": [{"role": "user", "content": "hi"}]}
                        )
                        resp = await vlm_routes.vlm_chat_completions_handler(req)
                        self.assertEqual(resp.status, 400, f"Expected 400 for {bad_model}")
                        body = json.loads(resp.text)
                        self.assertNotIn(tmp, body["error"])
                        self.assertNotIn("secret_model", body["error"])

                    # Unregistered mmproj also rejected
                    bad_mm = _FakeRequest(
                        body={
                            "model": "registered.gguf",
                            "mmproj": str(secret_gguf),
                            "messages": [{"role": "user", "content": "hi"}],
                        }
                    )
                    resp_mm = await vlm_routes.vlm_chat_completions_handler(bad_mm)
                    self.assertEqual(resp_mm.status, 400)
                    self.assertNotIn(tmp, json.loads(resp_mm.text)["error"])

            asyncio.run(_run())

    def test_m4_null_defaults_and_invalid_numeric_boolean_params_return_400(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg_gguf = Path(tmp) / "registered.gguf"
            reg_gguf.write_bytes(b"GGUF")
            fake_fp = types.SimpleNamespace(
                get_filename_list=lambda folder: ["registered.gguf"] if folder == "llm_gguf" else [],
                get_full_path=lambda folder, name: str(reg_gguf)
                if folder == "llm_gguf" and name == "registered.gguf"
                else None,
            )
            fake_mgr = mock.MagicMock()
            fake_mgr.run_chat.return_value = ("ok", {"usage": {}, "finish_reason": "stop"})

            async def _run():
                with (
                    mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_MODEL_DIRS": tmp}),
                    mock.patch.object(nodes, "folder_paths", fake_fp),
                    mock.patch.object(embedded_model, "MODEL_MANAGER", fake_mgr),
                ):
                    # Explicit JSON null values must fall back cleanly to defaults
                    null_req = _FakeRequest(
                        body={
                            "model": "registered.gguf",
                            "mmproj": "[None (Text-Only LLM)]",
                            "messages": [{"role": "user", "content": "hi"}],
                            "temperature": None,
                            "top_p": None,
                            "top_k": None,
                            "min_p": None,
                            "repeat_penalty": None,
                            "presence_penalty": None,
                            "max_tokens": None,
                            "seed": None,
                            "stream": None,
                            "enable_thinking": None,
                            "keep_alive_seconds": None,
                            "unload_comfy_models": None,
                            "context_size": None,
                            "gpu_layers": None,
                        }
                    )
                    ok_resp = await vlm_routes.vlm_chat_completions_handler(null_req)
                    self.assertEqual(ok_resp.status, 200)
                    kwargs = fake_mgr.run_chat.call_args.kwargs
                    self.assertEqual(kwargs["temperature"], 0.2)
                    self.assertEqual(kwargs["top_k"], 40)
                    self.assertEqual(kwargs["max_tokens"], 1024)
                    self.assertEqual(kwargs["keep_alive_seconds"], 300.0)
                    cfg_arg = fake_mgr.run_chat.call_args.args[0]
                    self.assertEqual(cfg_arg.context_size, 8192)
                    self.assertEqual(cfg_arg.gpu_layers, -1)

                    # Bad numeric/boolean values must return 400 (never 500)
                    for bad_patch in (
                        {"temperature": "hot"},
                        {"temperature": True},
                        {"top_k": 1.5},
                        {"max_tokens": "abc"},
                        {"stream": "not_a_bool"},
                        {"keep_alive_seconds": "forever"},
                        {"context_size": "huge"},
                        {"gpu_layers": False},
                    ):
                        bad_body = {
                            "model": "registered.gguf",
                            "messages": [{"role": "user", "content": "hi"}],
                            **bad_patch,
                        }
                        bad_resp = await vlm_routes.vlm_chat_completions_handler(_FakeRequest(body=bad_body))
                        self.assertEqual(bad_resp.status, 400, f"Expected 400 for {bad_patch}")

            asyncio.run(_run())

    def test_h8_uses_atomic_run_chat_and_run_chat_stream_and_active_config(self):
        cfg = embedded_model.ModelConfig(model_path="/tmp/active.gguf", backend="in_process_gguf")
        fake_mgr = mock.MagicMock()
        fake_mgr.get_active_config.return_value = cfg
        fake_mgr.run_chat.return_value = ("sync reply", {"usage": {"total_tokens": 5}, "finish_reason": "stop"})

        def _fake_stream(_cfg, _msgs, *, on_token, **_kw):
            on_token("hel")
            on_token("lo")
            return "hello", {"finish_reason": "stop"}

        fake_mgr.run_chat_stream.side_effect = _fake_stream

        class _FakeStreamResp:
            def __init__(self, status=200, reason="OK", headers=None):
                self.status = status
                self.chunks = []

            async def prepare(self, _req):
                return None

            async def write(self, data: bytes):
                self.chunks.append(data.decode("utf-8"))

            async def write_eof(self):
                return None

        async def _run():
            with mock.patch.object(embedded_model, "MODEL_MANAGER", fake_mgr):
                resp = await vlm_routes.vlm_chat_completions_handler(
                    _FakeRequest(body={"model": "active", "messages": [{"role": "user", "content": "hi"}]})
                )
                self.assertEqual(resp.status, 200)
                fake_mgr.get_active_config.assert_called_once()
                fake_mgr.run_chat.assert_called_once()

                with mock.patch.object(vlm_routes.web, "StreamResponse", _FakeStreamResp):
                    s_resp = await vlm_routes.vlm_chat_completions_handler(
                        _FakeRequest(
                            body={"model": "active", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
                        )
                    )
                fake_mgr.run_chat_stream.assert_called_once()
                joined = "".join(s_resp.chunks)
                self.assertIn('"content": "hel"', joined)
                self.assertIn("data: [DONE]", joined)

        asyncio.run(_run())

    def test_m5_and_l1_capabilities_direct_import_and_dynamic_version(self):
        # Simulate direct import (`ziggart.api` without outer package prefix)
        direct_vlm_routes = importlib.import_module("ziggart.api.vlm_routes")
        self.assertEqual(direct_vlm_routes.__package__, "ziggart.api")

        async def _run():
            resp = await direct_vlm_routes.capabilities_handler(_FakeRequest(method="GET"))
            self.assertEqual(resp.status, 200)
            payload = json.loads(resp.text)
            self.assertGreater(payload["node_count"], 0)
            self.assertEqual(payload["version"], direct_vlm_routes._get_package_version())
            self.assertNotEqual(payload["version"], "1.12.0")

        asyncio.run(_run())


class StudioAndCoreHardeningTests(unittest.TestCase):
    def test_h12_safe_quantile_large_tensors(self):
        big = torch.linspace(0.0, 1.0, 2_500_000, dtype=torch.float32)
        q95 = studio_nodes._safe_quantile(big, 0.95)
        self.assertAlmostEqual(q95, 0.95, delta=0.01)

        # Verify _calibrate_plate_mask works on > 2M pixel score map without torch.quantile error
        big_map = torch.linspace(0.0, 1.0, 2_100_000, dtype=torch.float32).reshape(1500, 1400)
        mask = studio_nodes._calibrate_plate_mask(
            big_map,
            base_threshold=0.99,
            min_cov_pct=10.0,
            max_cov_pct=40.0,
            feather_px=0.0,
        )
        self.assertEqual(mask.shape, (1500, 1400))

    def test_h13_defringe_and_overlay_device_alignment(self):
        rgb = torch.rand((1, 16, 16, 3), dtype=torch.float32)
        alpha = torch.rand((1, 16, 16), dtype=torch.float32)
        # Verify defringe explicitly calls alpha.to(device=rgb_nchw.device, ...)
        out = imaging_core.defringe_rgb_with_alpha(rgb, alpha, 0.5)
        self.assertEqual(out.shape, (1, 16, 16, 3))
        self.assertEqual(out.device, rgb.device)

        if torch.cuda.is_available():
            rgb_cuda = rgb.cuda()
            alpha_cpu = alpha.cpu()
            out_cuda = imaging_core.defringe_rgb_with_alpha(rgb_cuda, alpha_cpu, 0.5)
            self.assertEqual(out_cuda.device, rgb_cuda.device)

    def test_h14_normalize_mask_batch_shapes_and_empty(self):
        self.assertIsNone(studio_nodes._normalize_mask_batch(None, 2, 16, 16))
        self.assertIsNone(studio_nodes._normalize_mask_batch(torch.zeros((0, 16, 16)), 2, 16, 16))

        # 2D [H, W] -> [B, H, W]
        m2d = studio_nodes._normalize_mask_batch(torch.ones((8, 8)), 3, 16, 16)
        self.assertEqual(m2d.shape, (3, 16, 16))
        # 4D [B, 1, H, W] and [B, H, W, 1]
        m4d_nchw = studio_nodes._normalize_mask_batch(torch.ones((1, 1, 8, 8)), 2, 12, 12)
        self.assertEqual(m4d_nchw.shape, (2, 12, 12))
        m4d_nhwc = studio_nodes._normalize_mask_batch(torch.ones((2, 8, 8, 1)), 2, 12, 12)
        self.assertEqual(m4d_nhwc.shape, (2, 12, 12))

        # Integration in both DepthNormalPBRMaps and SemanticFoilAndFinishPlates
        img = torch.rand((2, 24, 24, 3), dtype=torch.float32)
        res_pbr = studio_nodes.ZiggartDepthNormalPBRMaps().bake_maps(
            image=img,
            depth_backend="gpu_structure_fast",
            mask=torch.ones((2, 1, 12, 12)),
        )
        self.assertEqual(res_pbr["result"][0].shape, (2, 24, 24, 3))

        res_plates = studio_nodes.ZiggartSemanticFoilAndFinishPlates().generate_plates(
            image=img,
            detection_mode="signal_specular_only",
            subject_mask=torch.ones((12, 12)),
        )
        self.assertEqual(res_plates["result"][0].shape, (2, 24, 24))

    def test_m8_circular_conv_handles_string_padding(self):
        class MixedPadNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv_same = nn.Conv2d(3, 3, kernel_size=3, padding="same")
                self.conv_valid = nn.Conv2d(3, 3, kernel_size=3, padding="valid")

        net = MixedPadNet()
        cloned = studio_nodes._clone_module_with_circular_conv(net)
        self.assertEqual(cloned.conv_same.padding_mode, "circular")
        self.assertEqual(cloned.conv_valid.padding_mode, "zeros")
        self.assertEqual(net.conv_same.padding_mode, "zeros")
        self.assertTrue(studio_nodes._has_nonzero_padding("same"))
        self.assertFalse(studio_nodes._has_nonzero_padding("valid"))
        self.assertTrue(studio_nodes._has_nonzero_padding(1))
        self.assertFalse(studio_nodes._has_nonzero_padding((0, 0)))

    def test_m9_birefnet_cache_uses_canonical_desired_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            wp = Path(tmp) / "model.safetensors"
            wp.write_bytes(b"stub")
            fake_model = nn.Identity()
            load_calls = []

            def _fake_loader(weight_path, **_kw):
                load_calls.append(weight_path)
                # Simulate returning parent dir while desired_source is file path
                return fake_model, str(Path(weight_path).parent)

            fake_three_d = types.SimpleNamespace(find_or_download_idol_weight=lambda *_a, **_kw: wp)
            fake_transformers = types.SimpleNamespace(AutoModelForImageSegmentation=object)

            studio_nodes._unload_birefnet()
            try:
                with (
                    mock.patch.object(studio_nodes, "_import_root_module", return_value=fake_three_d),
                    mock.patch.dict(sys.modules, {"transformers": fake_transformers}),
                    mock.patch.object(studio_nodes, "_load_birefnet_model", side_effect=_fake_loader),
                    mock.patch.object(studio_nodes, "should_keep_aux_warm", return_value=True),
                    mock.patch.object(fake_model, "eval", return_value=fake_model),
                    mock.patch.object(fake_model, "to", return_value=fake_model),
                    mock.patch.object(
                        fake_model,
                        "forward",
                        side_effect=lambda x: torch.zeros((x.shape[0], 1, x.shape[2], x.shape[3])),
                    ),
                ):
                    img = torch.rand((1, 32, 32, 3))
                    studio_nodes._try_birefnet_alpha(img, auto_download_weights=False, hf_token="", keep_model_warm=True)
                    self.assertEqual(studio_nodes._BIREFNET_CACHE["source"], str(wp))
                    studio_nodes._try_birefnet_alpha(img, auto_download_weights=False, hf_token="", keep_model_warm=True)
                    self.assertEqual(len(load_calls), 1)
            finally:
                studio_nodes._unload_birefnet()

    def test_m10_dna_cache_skips_fallbacks_and_includes_shape_and_model_id(self):
        studio_nodes._DNA_CACHE.clear()
        ref_a = torch.zeros((1, 2, 4, 3), dtype=torch.float32)
        ref_b = torch.zeros((1, 4, 2, 3), dtype=torch.float32)  # same byte count, different shape!
        cfg1 = embedded_model.ModelConfig(model_path="model_v1.gguf", backend="in_process_gguf")
        cfg2 = embedded_model.ModelConfig(model_path="model_v2.gguf", backend="in_process_gguf")

        # 1. Transient VLM error must NOT poison _DNA_CACHE with fallback palette stats
        failing_mgr = mock.MagicMock()
        failing_mgr.load.side_effect = RuntimeError("transient error")
        with mock.patch.object(embedded_model, "MODEL_MANAGER", failing_mgr):
            fallback_res = studio_nodes._extract_vlm_visual_dna([ref_a], cfg1, "character_and_style")
        self.assertEqual(fallback_res["source"], "deterministic_palette_stats")
        self.assertEqual(len(studio_nodes._DNA_CACHE), 0)

        # 2. Successful VLM extractions with different shapes or model_ids must have distinct cache keys
        ok_mgr = mock.MagicMock()
        ok_mgr.chat.side_effect = [
            '{"dna_clause": "dna-a-v1"}',
            '{"dna_clause": "dna-b-v1"}',
            '{"dna_clause": "dna-a-v2"}',
        ]
        with mock.patch.object(embedded_model, "MODEL_MANAGER", ok_mgr):
            r1 = studio_nodes._extract_vlm_visual_dna([ref_a], cfg1, "character_and_style")
            r2 = studio_nodes._extract_vlm_visual_dna([ref_b], cfg1, "character_and_style")
            r3 = studio_nodes._extract_vlm_visual_dna([ref_a], cfg2, "character_and_style")
            # Repeat r1 hits cache
            r1_cached = studio_nodes._extract_vlm_visual_dna([ref_a], cfg1, "character_and_style")

        self.assertEqual(ok_mgr.chat.call_count, 3)
        self.assertEqual(r1["dna_clause"], "dna-a-v1")
        self.assertEqual(r2["dna_clause"], "dna-b-v1")
        self.assertEqual(r3["dna_clause"], "dna-a-v2")
        self.assertEqual(r1_cached["dna_clause"], "dna-a-v1")
        studio_nodes._DNA_CACHE.clear()

    def test_m11_3d_and_empty_reference_tensors_handled_safely(self):
        class DummyVAE:
            def __init__(self):
                self.seen_shapes = []

            def encode(self, pixels):
                self.seen_shapes.append(tuple(pixels.shape))
                return torch.ones((pixels.shape[0], 4, 8, 8))

        vae = DummyVAE()
        ref_3d = torch.rand((32, 48, 3), dtype=torch.float32)
        ref_empty = torch.zeros((0, 32, 48, 3), dtype=torch.float32)
        cond = clip_utils.inject_reference_latents([[torch.ones((1, 4, 8)), {}]], vae, [ref_3d, ref_empty], 0.8)
        self.assertEqual(vae.seen_shapes, [(1, 32, 48, 3)])
        self.assertEqual(len(cond[0][1]["reference_latents"]), 1)

        # Studio _extract_palette_dna & apply_reference_lock with 3D ref and empty ref
        pal = studio_nodes._extract_palette_dna([ref_empty])
        self.assertEqual(pal["source"], "deterministic_palette_stats")

        class DummyModel:
            def clone(self):
                return self

        class DummyClip:
            def tokenize(self, text):
                return text

            def encode_from_tokens(self, _tok, return_pooled=True):
                return torch.ones((1, 4, 8)), torch.ones((1, 8))

        res = studio_nodes.ZiggartKrea2ReferenceLock().apply_reference_lock(
            model=DummyModel(),
            clip=DummyClip(),
            vae=vae,
            positive_prompt="hero",
            reference_image=ref_3d,
            reference_image_2=ref_empty,
            lock_mode="hybrid_full",
        )
        style_ref = res["result"][5]
        self.assertEqual(tuple(style_ref["reference_image"].shape), (1, 32, 48, 3))

    def test_l2_depth_pro_reshape_and_foil_mode_used(self):
        fake_proc = mock.MagicMock()
        fake_proc.return_value = {"pixel_values": torch.zeros((1, 3, 1, 1))}
        fake_proc.post_process_depth_estimation.return_value = [{"predicted_depth": torch.ones((1, 1, 1))}]
        fake_model = mock.MagicMock()
        fake_model.to.return_value = fake_model

        fake_transformers = types.SimpleNamespace(
            AutoImageProcessor=types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: fake_proc),
            AutoModelForDepthEstimation=types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: fake_model),
        )
        studio_nodes._unload_depth_model()
        try:
            with (
                mock.patch.dict(sys.modules, {"transformers": fake_transformers}),
                mock.patch.object(studio_nodes, "should_keep_aux_warm", return_value=True),
            ):
                depth, used = studio_nodes._try_depth_pro(torch.rand((1, 1, 1, 3)), keep_model_warm=True)
            self.assertEqual(used, "depth_pro")
            self.assertEqual(tuple(depth.shape), (1, 1, 1))
        finally:
            studio_nodes._unload_depth_model()

        # mode_used reflects detection_mode when use_vlm is True
        vlm_cfg = embedded_model.ModelConfig(model_path="m.gguf", backend="openai_api", api_base_url="http://localhost")
        fake_mgr = mock.MagicMock()
        with (
            mock.patch.object(embedded_model, "MODEL_MANAGER", fake_mgr),
            mock.patch.object(studio_nodes, "_vlm_boxes_to_soft_mask", return_value=(torch.ones((16, 16)), 1)),
        ):
            res = studio_nodes.ZiggartSemanticFoilAndFinishPlates().generate_plates(
                image=torch.rand((1, 16, 16, 3)),
                detection_mode="vlm_grounding_only",
                vlm_config=vlm_cfg,
            )
        rep = json.loads(res["result"][4])
        self.assertEqual(rep["frames"][0]["mode_used"], "vlm_grounding_only")

    def test_h16_bbox_payload_defensive_validation_and_clamping(self):
        payload = json.dumps(
            [
                None,
                "bad",
                {"frame_index": True, "detections": "not-a-list"},
                {
                    "frame_index": 99,
                    "detections": [
                        None,
                        {"box": None},
                        {"box": [1, 2]},
                        {"box": [10, 10, 50, 50], "padded_crop": ["x", 0, 50, 50]},
                        {"box": [10, 10, 50, 50], "padded_crop": [50, 50, 10, 10]},  # degenerate
                        {"box": [10, 10, 50, 50], "padded_crop": [-20, -10, 150, 160]},
                    ],
                },
                [200, 200, 300, 300],  # completely out of bounds
            ]
        )
        recs = bbox_core.parse_bboxes_json_payload(payload, batch_size=2, img_w=100, img_h=100, crop_factor_override=0.0)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["frame_index"], 1)
        self.assertEqual(recs[0]["padded_crop"], (0, 0, 100, 100))

    def test_m6_blend_crop_into_frame_clamps_bounds_and_aligns_mask_dtype_device(self):
        out_frame = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
        full_mask = torch.zeros((32, 32), dtype=torch.float16)
        refined = torch.ones((1, 16, 16, 3), dtype=torch.float32)

        # Partially out-of-bounds crop box clamps cleanly to [0..32]
        out_f, out_m = detailer_core.blend_crop_into_frame(
            out_frame, full_mask, refined, crop_box=(-8, 16, 16, 48), feather_mask=2
        )
        self.assertEqual(out_m.dtype, torch.float16)
        self.assertGreater(float(out_f[0, 24, 8, 0].item()), 0.5)

        # Completely out-of-bounds crop box is a safe no-op
        out_f2, _ = detailer_core.blend_crop_into_frame(
            out_f, out_m, refined, crop_box=(64, 64, 96, 96), feather_mask=2
        )
        self.assertEqual(tuple(out_f2.shape), (1, 32, 32, 3))

    def test_m7_manifests_list_wrapped_ui_metrics_and_auto_prompt_id(self):
        manifests.MANIFEST_REGISTRY.clear()
        fake_server = types.SimpleNamespace(last_prompt_id="auto-prompt-777", send_sync=mock.MagicMock())
        fake_ps = types.SimpleNamespace(instance=fake_server)
        with mock.patch.object(manifests, "PromptServer", fake_ps):
            res = manifests.build_ui_result(
                ("ok",),
                node_class="DummyStudioNode",
                texts=["hello"],
                metrics={"batch_size": 2},
            )
        self.assertEqual(res["ui"]["metrics"], [{"batch_size": 2}])
        stored = manifests.get_manifest_by_prompt("auto-prompt-777")
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0]["metrics"], {"batch_size": 2})


class ComfyUIManagerSecurityReviewTests(unittest.TestCase):
    """End-to-end checks for all 9 ComfyUI-Manager PR #3802 security requirements."""

    def test_operator_config_controls_binaries_ssd_hosts_and_paths(self):
        sec = sys.modules[f"{PACKAGE}.ziggart.core.security"]
        mb = sys.modules[f"{PACKAGE}.magnitude_backend"]
        wn = sys.modules[f"{PACKAGE}.wildcard_nodes"]
        an = sys.modules[f"{PACKAGE}.avatar_nodes"]
        td = sys.modules[f"{PACKAGE}.three_d_nodes"]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outside_exe = tmp_path / "evil.exe"
            outside_exe.write_bytes(b"MZ")
            op_llama = tmp_path / "custom_llama_server.exe"
            op_llama.write_bytes(b"MZ")
            op_mag = tmp_path / "custom_magnitude.exe"
            op_mag.write_bytes(b"MZ")
            op_ssd = tmp_path / "ssd_models"
            op_ssd.mkdir()
            op_wc = tmp_path / "wc_dir"
            op_wc.mkdir()
            op_3d = tmp_path / "models_3d"
            op_3d.mkdir()
            outside_ply = tmp_path / "secret.ply"
            outside_ply.write_text("ply\nformat ascii 1.0\nend_header\n", encoding="utf-8")
            outside_glb = tmp_path / "secret.glb"
            outside_glb.write_bytes(b"glTF" + b"\x00" * 24)

            absent_cfg = tmp_path / "absent.json"
            with mock.patch.dict(os.environ, {"ZIGGART_OPERATOR_CONFIG_PATH": str(absent_cfg)}):
                # 1. Arbitrary workflow binaries blocked by default
                with self.assertRaises(embedded_model.EmbeddedLlamaError):
                    embedded_model.find_llama_server_binary(str(outside_exe))
                with self.assertRaises(mb.MagnitudeBackendError):
                    mb.find_magnitude_binary(str(outside_exe))

                # 2. Magnitude SSD dir outside models/ blocked by default
                with self.assertRaises(mb.MagnitudeBackendError):
                    mb.resolve_ssd_root(str(op_ssd))

                # 3. Unlisted OpenAI hosts blocked by default (including loopback)
                with self.assertRaises(embedded_model.EmbeddedLlamaError):
                    embedded_model._validate_openai_base_url("http://127.0.0.1:11434/v1")

                # 4. /prompt local host path guard enforced unconditionally
                with self.assertRaises(PermissionError):
                    nodes._assert_allowed_host_path(str(tmp_path), is_remote=False)

                # 5. Wildcard custom_wildcards_dir blocked unconditionally
                with self.assertRaises(PermissionError):
                    wn.WILDCARD_INDEX.ensure_loaded(extra_dir=str(op_wc))

                # 6. Wildcard output_dir_override outside output/ blocked unconditionally
                self.assertFalse(sec.is_path_within_dir(sec.get_comfy_output_dir(), op_ssd))

                # 7. 3D model paths outside allowed roots blocked
                with self.assertRaises(PermissionError):
                    an.load_vrm_or_glb_avatar(outside_glb)
                with self.assertRaises(PermissionError):
                    td.load_gaussian_ply(outside_ply)

                # 8. Untrusted free-text 3D repo blocked
                with self.assertRaises(td.Ziggart3DError):
                    td._validate_3d_model_source(
                        "evil-user/untrusted-3d",
                        allowed_repos=td._ALLOWED_IDOL_REPOS,
                        label="Idol",
                    )

                # 9. Magnitude download uses pinned version & SHA-256 digests
                self.assertEqual(mb.PINNED_MAGNITUDE_VERSION, "0.3.52")
                self.assertIn("windows-x64-msvc", mb.PINNED_MAGNITUDE_ARTIFACTS)
                self.assertEqual(len(mb.PINNED_MAGNITUDE_ARTIFACTS["windows-x64-msvc"]["sha256"]), 64)

            # Now write operator ziggart_config.json on disk and confirm approved overrides work
            cfg_file = tmp_path / "ziggart_config.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "llama_server_path": str(op_llama),
                        "magnitude_binary_path": str(op_mag),
                        "magnitude_ssd_dir": str(op_ssd),
                        "allowed_model_dirs": [str(op_ssd)],
                        "allowed_openai_hosts": ["127.0.0.1:11434"],
                        "allowed_path_roots": [str(op_wc), str(tmp_path)],
                        "allowed_3d_model_dirs": [str(op_3d)],
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"ZIGGART_OPERATOR_CONFIG_PATH": str(cfg_file)}):
                self.assertEqual(
                    Path(embedded_model.find_llama_server_binary(str(op_llama))).resolve(),
                    op_llama.resolve(),
                )
                self.assertEqual(
                    Path(mb.find_magnitude_binary(str(op_mag))).resolve(),
                    op_mag.resolve(),
                )
                self.assertEqual(mb.resolve_ssd_root(str(op_ssd)), op_ssd.resolve())
                self.assertEqual(
                    embedded_model._validate_openai_base_url("http://127.0.0.1:11434/v1"),
                    "http://127.0.0.1:11434/v1",
                )
                # Still rejects a different unlisted executable or port!
                with self.assertRaises(embedded_model.EmbeddedLlamaError):
                    embedded_model.find_llama_server_binary(str(outside_exe))
                with self.assertRaises(embedded_model.EmbeddedLlamaError):
                    embedded_model._validate_openai_base_url("http://127.0.0.1:9999/v1")
                self.assertEqual(
                    td._validate_3d_model_source(
                        str(op_3d),
                        allowed_repos=td._ALLOWED_IDOL_REPOS,
                        label="Idol",
                    ),
                    str(op_3d.resolve()),
                )

    def test_pr3802_followup_gguf_magnitude_mocap_3d_and_expandvars(self):
        mb = sys.modules[f"{PACKAGE}.magnitude_backend"]
        mc = sys.modules[f"{PACKAGE}.mocap_nodes"]
        td = sys.modules[f"{PACKAGE}.three_d_nodes"]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            secret_val = "SUPER_SECRET_TOKEN_XYZ_987654"
            outside_gguf = tmp_path / "outside.gguf"
            outside_gguf.write_bytes(b"GGUF")
            outside_shard = tmp_path / "extra.gguf_file"
            outside_shard.write_bytes(b"GGUF")
            allowed_dir = tmp_path / "allowed_llms"
            allowed_dir.mkdir()
            allowed_gguf = allowed_dir / "ok.gguf"
            allowed_gguf.write_bytes(b"GGUF")
            fake_models_dir = tmp_path / "comfy_models"
            sub_3d = fake_models_dir / "3d_unapproved"
            sub_3d.mkdir(parents=True)
            op_3d = tmp_path / "operator_3d"
            op_3d.mkdir()

            absent_cfg = tmp_path / "absent.json"
            with mock.patch.dict(
                os.environ,
                {
                    "ZIGGART_OPERATOR_CONFIG_PATH": str(absent_cfg),
                    "ZIGGART_SECRET_ENV": secret_val,
                },
            ):
                # 1. GGUF model_path_override, mmproj_path_override, extra_shards, draft_model blocked outside LLM/allowed_model_dirs
                with self.assertRaises(PermissionError) as ctx_g:
                    nodes._resolve_gguf(nodes.NO_MODEL, str(outside_gguf), "model GGUF")
                self.assertNotIn(str(outside_gguf), str(ctx_g.exception))
                with self.assertRaises(PermissionError):
                    nodes._resolve_gguf(nodes.NO_MMPROJ, str(outside_gguf), "mmproj GGUF")
                with self.assertRaises(PermissionError):
                    nodes._resolve_extra_shards(str(outside_shard))
                with self.assertRaises(PermissionError):
                    nodes._resolve_draft_model_gguf(str(outside_gguf))
                val_res = nodes.ZiggartGGUFVLMLoader.VALIDATE_INPUTS(draft_model=str(outside_gguf))
                self.assertIsInstance(val_res, str)
                self.assertNotIn(str(outside_gguf), val_res)

                # 2. Magnitude custom_model_id rejects flag-like and unlisted IDs, accepts curated catalog IDs
                with self.assertRaises(mb.MagnitudeBackendError):
                    mb.resolve_preset_model_id(mb.CUSTOM_MAGNITUDE_PRESET, "--help")
                with self.assertRaises(mb.MagnitudeBackendError):
                    mb.resolve_preset_model_id(mb.CUSTOM_MAGNITUDE_PRESET, "-v")
                with self.assertRaises(mb.MagnitudeBackendError):
                    mb.resolve_preset_model_id(mb.CUSTOM_MAGNITUDE_PRESET, "untrusted-org/evil-model")
                self.assertEqual(
                    mb.resolve_preset_model_id(mb.CUSTOM_MAGNITUDE_PRESET, "qwen4-35b-a3b"),
                    "qwen4-35b-a3b",
                )

                # 3. Mocap custom_repo_id restricted to known FlowHMR/Mocap repos; 3D local dir rejects ComfyUI/models/ without operator config
                with self.assertRaises(ValueError):
                    mc.download_mocap_model("motius_flowhmr_base", custom_repo_id="evil-org/bad-mocap")
                with self.assertRaises(ValueError):
                    mc.is_mocap_model_cached("motius_flowhmr_base", custom_repo_id="evil-org/bad-mocap")
                fake_fp = types.SimpleNamespace(models_dir=str(fake_models_dir))
                with mock.patch.object(td, "folder_paths", fake_fp):
                    with self.assertRaises(td.Ziggart3DError):
                        td._validate_3d_model_source(
                            str(sub_3d),
                            allowed_repos=td._ALLOWED_IDOL_REPOS,
                            label="Idol",
                        )

                # 4. os.path.expandvars NOT expanded in workflow paths & resolved paths scrubbed from errors
                for fn in (
                    lambda: nodes._resolve_gguf(nodes.NO_MODEL, "%ZIGGART_SECRET_ENV%/m.gguf", "model GGUF"),
                    lambda: nodes._resolve_extra_shards("$ZIGGART_SECRET_ENV/s.gguf"),
                    lambda: nodes._resolve_draft_model_gguf("%ZIGGART_SECRET_ENV%/d.gguf"),
                    lambda: nodes._assert_allowed_host_path("%ZIGGART_SECRET_ENV%/dir", is_remote=False),
                    lambda: nodes._resolve_image_folder("$ZIGGART_SECRET_ENV/imgs", is_remote=False),
                ):
                    with self.assertRaises((PermissionError, ValueError)) as exc_ctx:
                        fn()
                    self.assertNotIn(secret_val, str(exc_ctx.exception))

            # Operator ziggart_config.json enables approved GGUF dir, Magnitude model ID, and 3D dir
            cfg_file = tmp_path / "ziggart_config.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "allowed_model_dirs": [str(allowed_dir)],
                        "allowed_magnitude_models": ["Local-Approved-MoE"],
                        "allowed_3d_model_dirs": [str(op_3d)],
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"ZIGGART_OPERATOR_CONFIG_PATH": str(cfg_file)}):
                self.assertEqual(
                    Path(nodes._resolve_gguf(nodes.NO_MODEL, str(allowed_gguf), "model GGUF")).resolve(),
                    allowed_gguf.resolve(),
                )
                self.assertEqual(
                    mb.resolve_preset_model_id(mb.CUSTOM_MAGNITUDE_PRESET, "Local-Approved-MoE"),
                    "Local-Approved-MoE",
                )
                self.assertEqual(
                    td._validate_3d_model_source(
                        str(op_3d),
                        allowed_repos=td._ALLOWED_IDOL_REPOS,
                        label="Idol",
                    ),
                    str(op_3d.resolve()),
                )


if __name__ == "__main__":
    unittest.main()
