from __future__ import annotations

import importlib.util
import io
import json
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "ziggart_nodes_qwen4_test"


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(f"{PACKAGE}.{name}", ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package

embedded_model = _load_module("embedded_model", "embedded_model.py")
nodes = _load_module("nodes", "nodes.py")
vlm_prompt_templates = _load_module("vlm_prompt_templates", "vlm_prompt_templates.py")


def _write_synthetic_gguf(
    path: Path,
    *,
    arch: str = "qwen4exp",
    split_no: int | None = None,
    split_count: int | None = None,
    chat_template: str | None = "{% if enable_thinking %}<think>{% endif %}",
) -> Path:
    """Write a minimal valid GGUF v3 file header with chosen KV entries."""
    kvs: list[bytes] = []

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _add_str(key: str, val: str) -> None:
        kvs.append(_pack_str(key) + struct.pack("<I", 8) + _pack_str(val))

    def _add_u16(key: str, val: int) -> None:
        kvs.append(_pack_str(key) + struct.pack("<I", 2) + struct.pack("<H", val))

    _add_str("general.architecture", arch)
    if split_no is not None:
        _add_u16("split.no", split_no)
    if split_count is not None:
        _add_u16("split.count", split_count)
    if chat_template is not None:
        _add_str("tokenizer.chat_template", chat_template)

    header = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header)
    return path


class Qwen4SplitGGUFTests(unittest.TestCase):
    def test_gguf_files_hides_secondary_split_shards(self):
        fake_fp = types.SimpleNamespace(
            get_filename_list=lambda folder: [
                "Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                "Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                "Qwen4-35B-A3B/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
                "Qwen4-35B-A3B/BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf",
                "Qwen4-35B-A3B/BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf",
                "Qwen4-35B-A3B/mmproj-F16.gguf",
                "single-model.gguf",
            ]
        )
        with mock.patch.object(nodes, "folder_paths", fake_fp):
            models, projectors = nodes._gguf_files()

        self.assertEqual(
            models,
            [
                "Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                "Qwen4-35B-A3B/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
                "single-model.gguf",
            ],
        )
        self.assertEqual(projectors, ["Qwen4-35B-A3B/mmproj-F16.gguf"])

    def test_read_gguf_metadata_parses_split_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write_synthetic_gguf(
                Path(tmp) / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                arch="qwen4exp",
                split_no=0,
                split_count=2,
            )
            meta = embedded_model.read_gguf_metadata(str(p))

        self.assertEqual(meta["general.architecture"], "qwen4exp")
        self.assertEqual(meta["split.no"], 0)
        self.assertEqual(meta["split.count"], 2)
        self.assertTrue(meta["has_chat_template"])

    def test_split_gguf_normalization_and_missing_sibling_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard1 = _write_synthetic_gguf(
                root / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                split_no=0,
                split_count=2,
            )
            shard2 = _write_synthetic_gguf(
                root / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                split_no=1,
                split_count=2,
            )
            # Picking shard 2 normalizes to shard 1
            norm = nodes._normalize_and_validate_split_gguf(str(shard2))
            self.assertEqual(Path(norm).name, shard1.name)

            # Removing shard 2 raises a clear error mentioning the missing file & extra_shards
            shard2.unlink()
            with self.assertRaises(ValueError) as ctx:
                nodes._normalize_and_validate_split_gguf(str(shard1))
            self.assertIn("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", str(ctx.exception))
            self.assertIn("extra_shards", str(ctx.exception))

            # Providing extra_shards (e.g. --ple engram swap) permits missing shard 2
            engram = root / "Qwen4-35B-A3B-engram-Q8_0.gguf_file"
            engram.write_bytes(b"GGUF")
            with mock.patch.dict("os.environ", {"ZIGGART_ALLOWED_MODEL_DIRS": str(root)}):
                parsed_shards = nodes._resolve_extra_shards(str(engram))
            self.assertEqual(parsed_shards, (str(engram.resolve()),))
            norm_with_ple = nodes._normalize_and_validate_split_gguf(str(shard1), parsed_shards)
            self.assertEqual(Path(norm_with_ple).name, shard1.name)

            # Missing shard 1 when shard 2 is selected raises clear error
            shard1.unlink()
            shard2_only = _write_synthetic_gguf(
                root / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                split_no=1,
                split_count=2,
            )
            with self.assertRaises(ValueError) as ctx2:
                nodes._normalize_and_validate_split_gguf(str(shard2_only))
            self.assertIn("00001-of-00002.gguf", str(ctx2.exception))

    def test_extra_shards_validation_and_in_process_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard1 = _write_synthetic_gguf(
                root / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                split_no=0,
                split_count=2,
            )
            bad_ext = root / "not_a_shard.txt"
            bad_ext.write_text("hi", encoding="utf-8")
            engram = root / "Qwen4-35B-A3B-engram-Q8_0.gguf_file"
            engram.write_bytes(b"GGUF")
            loader = nodes.ZiggartGGUFVLMLoader()
            with mock.patch.dict("os.environ", {"ZIGGART_ALLOWED_MODEL_DIRS": str(root)}):
                with self.assertRaises(ValueError):
                    nodes._resolve_extra_shards(str(bad_ext))
                with self.assertRaises(ValueError):
                    loader.create_config(
                        model=nodes.NO_MODEL,
                        mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
                        model_path_override=str(shard1),
                        backend="in_process_gguf",
                        extra_shards=str(engram),
                    )

                (cfg,) = loader.create_config(
                    model=nodes.NO_MODEL,
                    mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
                    model_path_override=str(shard1),
                    backend="auto",
                    extra_shards=str(engram),
                    n_cpu_moe=12,
                    override_tensors="per_layer_token_embd=CPU",
                    speculative_mtp=True,
                )
            self.assertEqual(cfg.extra_shards, (str(engram.resolve()),))
            self.assertEqual(cfg.n_cpu_moe, 12)
            self.assertEqual(cfg.override_tensors, "per_layer_token_embd=CPU")
            self.assertTrue(cfg.speculative_mtp)

    def test_validate_override_tensors(self):
        self.assertEqual(
            embedded_model.validate_override_tensors("per_layer_token_embd=CPU, \\.ffn_.*_exps\\.=CPU"),
            ["per_layer_token_embd=CPU", "\\.ffn_.*_exps\\.=CPU"],
        )
        for bad in ("--port=8080", "a=CPU; rm -rf /", "no_equals", "a=CPU extra"):
            with self.assertRaises(ValueError):
                embedded_model.validate_override_tensors(bad)

    def test_llama_server_cli_flags_and_config_compatibility(self):
        mgr = embedded_model.EmbeddedModelManager()
        captured_cmd: list[str] = []

        class FakeProc:
            stderr = io.BytesIO(b"")

            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

        class FakeResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_popen(cmd, **kwargs):
            captured_cmd.extend(cmd)
            return FakeProc()

        cfg = embedded_model.ModelConfig(
            model_path="C:/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            mmproj_path="C:/models/mmproj-F16.gguf",
            backend="llama_server",
            extra_shards=("C:/models/engram-Q8_0.gguf_file",),
            n_cpu_moe=16,
            override_tensors="per_layer_token_embd=CPU",
            speculative_mtp=True,
        )
        with (
            mock.patch.object(embedded_model, "find_llama_server_binary", return_value="C:/bin/llama-server.exe"),
            mock.patch.object(embedded_model.subprocess, "Popen", side_effect=fake_popen),
            mock.patch.object(embedded_model.urllib.request, "urlopen", return_value=FakeResp()),
        ):
            mgr._start_llama_server(cfg, "qwen4exp")

        self.assertIn("--shard", captured_cmd)
        self.assertEqual(captured_cmd[captured_cmd.index("--shard") + 1], "C:/models/engram-Q8_0.gguf_file")
        self.assertIn("--n-cpu-moe", captured_cmd)
        self.assertEqual(captured_cmd[captured_cmd.index("--n-cpu-moe") + 1], "16")
        self.assertIn("-ot", captured_cmd)
        self.assertEqual(captured_cmd[captured_cmd.index("-ot") + 1], "per_layer_token_embd=CPU")
        self.assertIn("--spec-type", captured_cmd)
        self.assertEqual(captured_cmd[captured_cmd.index("--spec-type") + 1], "draft-mtp")
        self.assertIn("--spec-draft-n-max", captured_cmd)
        self.assertEqual(captured_cmd[captured_cmd.index("--spec-draft-n-max") + 1], "2")

        # Compatibility check detects changes in each new field
        self.assertTrue(mgr._is_compatible_loaded_config(cfg))
        self.assertFalse(mgr._is_compatible_loaded_config(embedded_model.ModelConfig(**{**cfg.__dict__, "n_cpu_moe": 8})))
        self.assertFalse(mgr._is_compatible_loaded_config(embedded_model.ModelConfig(**{**cfg.__dict__, "speculative_mtp": False})))
        self.assertFalse(mgr._is_compatible_loaded_config(embedded_model.ModelConfig(**{**cfg.__dict__, "override_tensors": ""})))
        self.assertFalse(mgr._is_compatible_loaded_config(embedded_model.ModelConfig(**{**cfg.__dict__, "extra_shards": ()})))
        mgr._stop_server_process()

    def test_qwen4exp_auto_routes_directly_to_llama_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = _write_synthetic_gguf(
                Path(tmp) / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                arch="qwen4exp",
            )
            mmproj_path = Path(tmp) / "mmproj-F16.gguf"
            mmproj_path.write_bytes(b"GGUF")

            mgr = embedded_model.EmbeddedModelManager()
            cfg = embedded_model.ModelConfig(
                model_path=str(model_path),
                mmproj_path=str(mmproj_path),
                backend="auto",
            )
            with (
                mock.patch.object(embedded_model, "find_llama_server_binary", return_value="C:/bin/llama-server.exe"),
                mock.patch.object(mgr, "_start_llama_server") as start_srv,
            ):
                mgr.load(cfg, unload_comfy_models=False)

            start_srv.assert_called_once_with(cfg, "qwen4exp")

    def test_chat_template_kwargs_preserved_and_conflict_free(self):
        self.assertEqual(
            embedded_model._build_chat_template_kwargs(False, "auto"),
            {"enable_thinking": False},
        )
        self.assertEqual(
            embedded_model._build_chat_template_kwargs(True, "auto"),
            {"enable_thinking": True},
        )
        self.assertEqual(
            embedded_model._build_chat_template_kwargs(True, "low"),
            {"enable_thinking": True, "reasoning_effort": "low"},
        )
        # Conflicting combinations are normalized safely
        self.assertEqual(
            embedded_model._build_chat_template_kwargs(True, "off"),
            {"enable_thinking": False, "reasoning_effort": "off"},
        )
        self.assertEqual(
            embedded_model._build_chat_template_kwargs(False, "xhigh"),
            {"enable_thinking": False, "reasoning_effort": "off"},
        )

        # Managed server fallback payload still carries chat_template_kwargs
        mgr = embedded_model.EmbeddedModelManager()
        mgr._config = embedded_model.ModelConfig(model_path="qwen4.gguf", backend="llama_server")
        mgr._server_proc = mock.Mock()
        mgr._server_base_url = "http://127.0.0.1:9999/v1"

        sent_payloads: list[dict] = []

        class FakeHTTPResponse:
            def read(self):
                return json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=300.0, **_kwargs):
            payload = json.loads(req.data.decode("utf-8"))
            sent_payloads.append(payload)
            if len(sent_payloads) == 1:
                raise embedded_model.urllib.error.HTTPError(
                    req.full_url, 400, "Bad Request", {}, io.BytesIO(b"unsupported min_p")
                )
            return FakeHTTPResponse()

        with mock.patch.object(embedded_model, "_urlopen_validated", side_effect=fake_urlopen):
            out = mgr._chat_openai_compatible(
                [{"role": "user", "content": "describe"}],
                max_tokens=128,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                seed=1,
                enable_thinking=False,
                min_p=0.0,
                reasoning_effort="off",
            )

        self.assertEqual(out, "ok")
        self.assertEqual(len(sent_payloads), 2)
        for payload in sent_payloads:
            self.assertEqual(
                payload["chat_template_kwargs"],
                {"enable_thinking": False, "reasoning_effort": "off"},
            )

    def test_qwen4_template_and_reasoning_effort_bundle_forwarding(self):
        q4_off = vlm_prompt_templates.get_vlm_sampling_defaults("Qwen4-35B-A3B", thinking_mode=False)
        q4_on = vlm_prompt_templates.get_vlm_sampling_defaults("Qwen4-35B-A3B", thinking_mode=True)
        self.assertAlmostEqual(q4_off["temperature"], 0.7)
        self.assertAlmostEqual(q4_off["top_p"], 0.8)
        self.assertEqual(q4_off["top_k"], 20)
        self.assertAlmostEqual(q4_off["presence_penalty"], 1.5)
        self.assertAlmostEqual(q4_on["temperature"], 1.0)
        self.assertAlmostEqual(q4_on["top_p"], 0.95)
        self.assertEqual(q4_on["top_k"], 20)
        self.assertAlmostEqual(q4_on["presence_penalty"], 0.0)
        self.assertEqual(q4_on["max_tokens"], 4096)

        tmpl = vlm_prompt_templates.ZiggartGGUFVisionPromptTemplates()
        *_, bundle = tmpl.build_prompts(
            model_preset="Qwen4-35B-A3B",
            thinking_mode=True,
            detail_level="medium",
            system_prompt="",
            user_prompt="",
            reasoning_effort="low",
        )
        self.assertEqual(bundle["reasoning_effort"], "low")
        self.assertTrue(bundle["enable_thinking"])

        # reasoning_effort="off" forces enable_thinking=False in the bundle
        _, _, eff_think_off, *_, bundle_off = tmpl.build_prompts(
            model_preset="Qwen4-35B-A3B",
            thinking_mode=True,
            detail_level="medium",
            system_prompt="",
            user_prompt="",
            reasoning_effort="off",
        )
        self.assertFalse(eff_think_off)
        self.assertFalse(bundle_off["enable_thinking"])
        self.assertEqual(bundle_off["reasoning_effort"], "off")

        # GGUFVisionPrompt forwards reasoning_effort from prompt_bundle to MODEL_MANAGER.chat
        class FakeManager:
            def __init__(self):
                self.calls = []

            def load(self, config, unload_comfy_models_before):
                pass

            def chat(self, messages, **kwargs):
                self.calls.append(kwargs)
                return "prompt result"

            def unload(self):
                pass

        orig_mgr = nodes.MODEL_MANAGER
        fake = FakeManager()
        nodes.MODEL_MANAGER = fake
        try:
            with (
                mock.patch.object(nodes, "_resolve_gguf", side_effect=["model.gguf", ""]),
                mock.patch.object(nodes, "_normalize_and_validate_split_gguf", return_value="model.gguf"),
            ):
                nodes.GGUFVisionPrompt().generate(
                    model=nodes.NO_MODEL,
                    mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
                    system_prompt="S",
                    prompt="P",
                    free_vram_after=False,
                    enable_thinking=False,
                    prompt_bundle=bundle,
                )
            self.assertEqual(fake.calls[0]["reasoning_effort"], "low")
            self.assertTrue(fake.calls[0]["enable_thinking"])
        finally:
            nodes.MODEL_MANAGER = orig_mgr


if __name__ == "__main__":
    unittest.main()
