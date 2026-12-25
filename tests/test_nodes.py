import base64
import importlib.util
import io
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "ziggart_nodes_test"


def load_module(name, filename):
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


class ImageConversionTests(unittest.TestCase):
    def decode(self, uri):
        self.assertTrue(uri.startswith("data:image/png;base64,"))
        return Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))

    def test_rgb_float_image_becomes_png(self):
        array = np.zeros((2, 3, 3), dtype=np.float32)
        array[0, 0] = [1.0, 0.5, 0.0]
        image = self.decode(nodes.image_to_data_uri(array))
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (3, 2))
        self.assertEqual(image.getpixel((0, 0)), (255, 128, 0))

    def test_rgba_is_composited_to_rgb(self):
        array = np.array([[[1.0, 0.0, 0.0, 0.5]]], dtype=np.float32)
        image = self.decode(nodes.image_to_data_uri(array))
        self.assertEqual(image.getpixel((0, 0)), (128, 0, 0))

    def test_invalid_layout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Expected an HWC image"):
            nodes.image_to_data_uri(np.zeros((3, 4), dtype=np.float32))

    def test_max_dimension_downscales_without_changing_aspect_ratio(self):
        array = np.zeros((100, 200, 3), dtype=np.float32)
        image = self.decode(nodes.image_to_data_uri(array, max_dimension=50))
        self.assertEqual(image.size, (50, 25))

    def test_max_dimension_never_upscales(self):
        array = np.zeros((10, 20, 3), dtype=np.float32)
        image = self.decode(nodes.image_to_data_uri(array, max_dimension=50))
        self.assertEqual(image.size, (20, 10))


class EmbeddedManagerTests(unittest.TestCase):
    def test_chat_passes_thinking_flag_to_mtmd_handler(self):
        calls = {}

        def handler(**kwargs):
            calls.update(kwargs)
            return {"choices": [{"message": {"content": " answer "}}]}

        manager = embedded_model.EmbeddedModelManager()
        manager._model = object()
        manager._handler = handler
        answer = manager.chat(
            [{"role": "user", "content": "hello"}],
            max_tokens=32,
            temperature=0.2,
            top_p=0.9,
            top_k=40,
            seed=-1,
            enable_thinking=False,
        )
        self.assertEqual(answer, "answer")
        self.assertFalse(calls["enable_thinking"])
        self.assertIsNone(calls["seed"])

    def test_unload_closes_model(self):
        class FakeModel:
            closed = False

            def close(self):
                self.closed = True

        class FakeHandler:
            closed = False

            def close(self):
                self.closed = True

        model = FakeModel()
        handler = FakeHandler()
        manager = embedded_model.EmbeddedModelManager()
        manager._model = model
        manager._handler = handler
        manager._config = object()
        manager.unload()
        self.assertTrue(model.closed)
        self.assertTrue(handler.closed)
        self.assertIsNone(manager._model)
        self.assertIsNone(manager._handler)

    def test_strip_thinking_tags_and_type_error_fallback(self):
        def legacy_handler(llama, messages, max_tokens, temperature, top_p, top_k, seed, stream):
            return {"choices": [{"message": {"content": "<think>draft thoughts</think>\nClean final prompt"}}]}

        manager = embedded_model.EmbeddedModelManager()
        manager._model = object()
        manager._handler = legacy_handler
        answer = manager.chat(
            [{"role": "user", "content": "hi"}],
            max_tokens=16,
            temperature=0.2,
            top_p=0.9,
            top_k=40,
            seed=42,
            enable_thinking=True,
        )
        self.assertEqual(answer, "Clean final prompt")

    def test_strip_thinking_tags_unwraps_answer_tags(self):
        self.assertEqual(
            embedded_model.strip_thinking_tags("<think>reasoning</think>\n<answer>Clean Krea2 prompt.</answer>"),
            "Clean Krea2 prompt.",
        )
        self.assertEqual(
            embedded_model.strip_thinking_tags("<answer>Direct wrapped answer.</answer>"),
            "Direct wrapped answer.",
        )
        self.assertEqual(
            embedded_model.strip_thinking_tags("<think>reasoning</think>\n<answer>Truncated answer"),
            "Truncated answer",
        )

    def test_chat_forwards_penalties_and_pops_for_legacy_handlers(self):
        seen_kwargs = {}

        def modern_handler(**kwargs):
            seen_kwargs.update(kwargs)
            return {"choices": [{"message": {"content": "ok"}}]}

        manager = embedded_model.EmbeddedModelManager()
        manager._model = object()
        manager._handler = modern_handler
        ans = manager.chat(
            [{"role": "user", "content": "hi"}],
            max_tokens=64,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            seed=1,
            enable_thinking=False,
            min_p=0.0,
            repeat_penalty=1.1,
            presence_penalty=1.5,
        )
        self.assertEqual(ans, "ok")
        self.assertEqual(seen_kwargs["min_p"], 0.0)
        self.assertEqual(seen_kwargs["repeat_penalty"], 1.1)
        self.assertEqual(seen_kwargs["presence_penalty"], 1.5)

        def legacy_handler(llama, messages, max_tokens, temperature, top_p, top_k, seed, stream):
            return {"choices": [{"message": {"content": "legacy ok"}}]}

        manager._handler = legacy_handler
        ans2 = manager.chat(
            [{"role": "user", "content": "hi"}],
            max_tokens=64,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            seed=1,
            enable_thinking=False,
            min_p=0.0,
            repeat_penalty=1.1,
            presence_penalty=1.5,
        )
        self.assertEqual(ans2, "legacy ok")

    def test_llama_server_payload_sends_explicit_top_k_zero_and_penalties(self):
        import json

        sent_payloads = []

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"choices": [{"message": {"content": "srv ok"}}]}).encode("utf-8")

        def fake_urlopen(req, timeout=None):
            sent_payloads.append(json.loads(req.data.decode("utf-8")))
            return FakeResp()

        manager = embedded_model.EmbeddedModelManager()
        manager._config = embedded_model.ModelConfig(model_path="Inkling-2-Mini.gguf")
        manager._server_proc = object()
        manager._server_base_url = "http://127.0.0.1:9999/v1"

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = manager.chat(
                [{"role": "user", "content": "hi"}],
                max_tokens=512,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                seed=7,
                enable_thinking=True,
                min_p=0.0,
                repeat_penalty=1.1,
                presence_penalty=1.5,
            )
        self.assertEqual(res, "srv ok")
        self.assertEqual(len(sent_payloads), 1)
        p = sent_payloads[0]
        self.assertEqual(p["top_k"], 0)
        self.assertEqual(p["min_p"], 0.0)
        self.assertEqual(p["repeat_penalty"], 1.1)
        self.assertEqual(p["presence_penalty"], 1.5)
        self.assertEqual(p["chat_template_kwargs"], {"enable_thinking": True})

    def test_is_compatible_loaded_config_checks_threads_and_chat_batch(self):
        cfg_a = embedded_model.ModelConfig(
            model_path="model.gguf",
            mmproj_path="mmproj.gguf",
            context_size=8192,
            gpu_layers=-1,
            threads=14,
            flash_attention=True,
            mmproj_on_gpu=True,
        )
        cfg_b_threads_diff = embedded_model.ModelConfig(
            model_path="model.gguf",
            mmproj_path="mmproj.gguf",
            context_size=8192,
            gpu_layers=-1,
            threads=8,
            flash_attention=True,
            mmproj_on_gpu=True,
        )
        cfg_c_ctx_diff = embedded_model.ModelConfig(
            model_path="model.gguf",
            mmproj_path="mmproj.gguf",
            context_size=4096,
            gpu_layers=-1,
            threads=14,
            flash_attention=True,
            mmproj_on_gpu=True,
        )
        cfg_d_same = embedded_model.ModelConfig(
            model_path="model.gguf",
            mmproj_path="mmproj.gguf",
            context_size=8192,
            gpu_layers=-1,
            threads=14,
            flash_attention=True,
            mmproj_on_gpu=True,
        )
        manager = embedded_model.EmbeddedModelManager()
        manager._model = object()
        manager._config = cfg_a
        self.assertTrue(manager._is_compatible_loaded_config(cfg_d_same))
        self.assertFalse(manager._is_compatible_loaded_config(cfg_b_threads_diff))
        self.assertFalse(manager._is_compatible_loaded_config(cfg_c_ctx_diff))

        seen_seeds = []

        def batch_handler(**kwargs):
            seen_seeds.append(kwargs.get("seed"))
            return {"choices": [{"message": {"content": f"<think>x</think>item-{len(seen_seeds)}"}}]}

        manager._handler = batch_handler
        outputs = manager.chat_batch(
            [
                [{"role": "user", "content": "crop 1"}],
                [{"role": "user", "content": "crop 2"}],
            ],
            max_tokens=32,
            temperature=0.2,
            top_p=0.9,
            top_k=30,
            seeds=[101, 202],
            enable_thinking=False,
        )
        self.assertEqual(outputs, ["item-1", "item-2"])
        self.assertEqual(seen_seeds, [101, 202])


class NodeExecutionTests(unittest.TestCase):
    def test_optional_images_and_specialist_pass_feed_final_synthesis(self):
        class FakeManager:
            def __init__(self):
                self.calls = []
                self.unloaded = False

            def load(self, config, unload_comfy_models):
                self.config = config

            def chat(self, messages, **kwargs):
                self.calls.append(messages)
                return "composition notes" if len(self.calls) == 1 else "final prompt"

            def unload(self):
                self.unloaded = True

        fake = FakeManager()
        original = nodes.MODEL_MANAGER
        nodes.MODEL_MANAGER = fake
        try:
            with mock.patch.object(
                nodes, "_resolve_gguf", side_effect=["model.gguf", "mmproj.gguf"]
            ):
                image = np.zeros((1, 8, 12, 3), dtype=np.float32)
                crop = np.zeros((1, 4, 4, 3), dtype=np.float32)
                reference = np.zeros((1, 6, 6, 3), dtype=np.float32)
                result = nodes.GGUFVisionPrompt().generate(
                    image=image,
                    model=nodes.NO_MODEL,
                    mmproj=nodes.NO_MMPROJ,
                    system_prompt="Write a prompt.",
                    prompt="Describe it.",
                    free_vram_after=True,
                    enable_thinking=False,
                    detail_crop=crop,
                    reference_image=reference,
                    analyze_composition=True,
                )
        finally:
            nodes.MODEL_MANAGER = original

        self.assertEqual(len(result), 5)
        self.assertEqual(result[:4], ("final prompt", "composition notes", "", ""))
        session = result[4]
        self.assertIsInstance(session, nodes.VisionChatSession)
        self.assertEqual(session.initial_answer, "final prompt")
        self.assertTrue(session.thumbnail_uri.startswith("data:image/jpeg;base64,"))
        self.assertEqual(session.messages[-1], {"role": "assistant", "content": "final prompt"})
        self.assertEqual(len(fake.calls), 2)
        specialist_messages = fake.calls[0]
        self.assertEqual(specialist_messages[0]["content"], "Write a prompt.")
        specialist_text = specialist_messages[-1]["content"][0]["text"]
        self.assertIn("Describe it.", specialist_text)
        self.assertIn("separate composition analysis pass", specialist_text)
        self.assertNotIn("Analyze the visual composition only", specialist_text)
        final_text = fake.calls[-1][-1]["content"][0]["text"]
        self.assertIn("Composition analysis", final_text)
        content_types = [part["type"] for part in fake.calls[-1][-1]["content"]]
        self.assertEqual(content_types.count("image_url"), 3)
        self.assertTrue(fake.unloaded)

    def test_prompt_reviser_parses_json_and_sends_both_images(self):
        class FakeManager:
            def __init__(self):
                self.calls = []
                self.loaded_config = None
                self.unloaded = False

            def load(self, config, unload_comfy_models):
                self.loaded_config = config

            def chat(self, messages, **kwargs):
                self.calls.append(messages)
                return (
                    "```json\n"
                    '{"fidelity_score": 6.5, '
                    '"missing_or_wrong": ["red scarf missing"], '
                    '"hallucinated_elements": ["extra hat"], '
                    '"notes": "Keep pose, fix outfit.", '
                    '"revised_prompt": "a woman wearing a red scarf, no hat"}\n'
                    "```"
                )

            def unload(self):
                self.unloaded = True

        fake = FakeManager()
        original = nodes.MODEL_MANAGER
        nodes.MODEL_MANAGER = fake
        cfg = embedded_model.ModelConfig(
            model_path="shared.gguf",
            mmproj_path="shared-mm.gguf",
            context_size=8192,
            gpu_layers=-1,
            threads=4,
            flash_attention=True,
            mmproj_on_gpu=True,
        )
        try:
            orig_img = np.zeros((1, 8, 8, 3), dtype=np.float32)
            gen_img = np.ones((1, 8, 8, 3), dtype=np.float32)
            revised, report, score, needs_revision = nodes.ZiggartGGUFVisionPromptReviser().revise(
                original_image=orig_img,
                generated_image=gen_img,
                current_prompt="a woman wearing a hat",
                model=nodes.NO_MODEL,
                mmproj=nodes.NO_MMPROJ,
                free_vram_after=True,
                enable_thinking=False,
                fidelity_threshold=8.5,
                previous_diff_notes="Pass 1: fix background",
                vlm_config=cfg,
            )
        finally:
            nodes.MODEL_MANAGER = original

        self.assertEqual(fake.loaded_config, cfg)
        self.assertEqual(revised, "a woman wearing a red scarf, no hat")
        self.assertAlmostEqual(score, 6.5)
        self.assertTrue(needs_revision)
        self.assertIn("red scarf missing", report)
        self.assertIn("extra hat", report)
        user_content = fake.calls[0][-1]["content"]
        self.assertEqual([p["type"] for p in user_content].count("image_url"), 2)
        self.assertIn("a woman wearing a hat", user_content[0]["text"])
        self.assertIn("Pass 1: fix background", user_content[0]["text"])
        self.assertTrue(fake.unloaded)

    def test_prompt_reviser_plain_text_fallback(self):
        class FakeManager:
            def load(self, config, unload_comfy_models):
                pass

            def chat(self, messages, **kwargs):
                return "clean fallback prompt"

            def unload(self):
                pass

        original = nodes.MODEL_MANAGER
        nodes.MODEL_MANAGER = FakeManager()
        try:
            with mock.patch.object(nodes, "_resolve_gguf", side_effect=["m.gguf", "mm.gguf"]):
                orig_img = np.zeros((1, 4, 4, 3), dtype=np.float32)
                gen_img = np.zeros((1, 4, 4, 3), dtype=np.float32)
                revised, report, score, needs_revision = nodes.ZiggartGGUFVisionPromptReviser().revise(
                    original_image=orig_img,
                    generated_image=gen_img,
                    current_prompt="initial prompt",
                    model=nodes.NO_MODEL,
                    mmproj=nodes.NO_MMPROJ,
                    free_vram_after=False,
                    enable_thinking=False,
                    fidelity_threshold=4.0,
                )
        finally:
            nodes.MODEL_MANAGER = original

        self.assertEqual(revised, "clean fallback prompt")
        self.assertEqual(score, 5.0)
        self.assertFalse(needs_revision)
        self.assertIn("fallback", report.lower())

    def test_prompt_revision_gate_selection_and_notes_accumulation(self):
        gate = nodes.ZiggartPromptRevisionGate()
        active, notes, cont = gate.select(
            current_prompt="old prompt",
            revised_prompt="new prompt",
            needs_revision=True,
            latest_diff_report="Fixed scarf",
            previous_notes="Pass 1: initial",
            iteration_label="Pass 2",
        )
        self.assertEqual(active, "new prompt")
        self.assertTrue(cont)
        self.assertEqual(notes, "Pass 1: initial\n\n[Pass 2]\nFixed scarf")

        active_done, _, cont_done = gate.select(
            current_prompt="converged prompt",
            revised_prompt="tweaked prompt",
            needs_revision=False,
        )
        self.assertEqual(active_done, "converged prompt")
        self.assertFalse(cont_done)

        active_forced, _, _ = gate.select(
            current_prompt="converged prompt",
            revised_prompt="tweaked prompt",
            needs_revision=False,
            force_use_revised=True,
        )
        self.assertEqual(active_forced, "tweaked prompt")

    def test_revision_nodes_registered_in_mappings(self):
        self.assertIn("ZiggartGGUFVisionPromptReviser", nodes.NODE_CLASS_MAPPINGS)
        self.assertIn("ZiggartPromptRevisionGate", nodes.NODE_CLASS_MAPPINGS)
        self.assertIn("ZiggartGGUFVisionPromptReviser", nodes.NODE_DISPLAY_NAME_MAPPINGS)
        self.assertIn("ZiggartPromptRevisionGate", nodes.NODE_DISPLAY_NAME_MAPPINGS)

    def test_gguf_vision_prompt_text_only_and_openai_modes(self):
        class FakeManager:
            def __init__(self):
                self.calls = []

            def load(self, config, unload_comfy_models_before):
                self.loaded_config = config

            def chat(self, messages, **kwargs):
                self.calls.append(messages)
                return "text reply"

            def unload(self):
                pass

        original = nodes.MODEL_MANAGER
        try:
            # 1. Pure text-only with image=None and NO_MMPROJ_TEXT_ONLY
            fake1 = FakeManager()
            nodes.MODEL_MANAGER = fake1
            with mock.patch.object(nodes, "_resolve_gguf", side_effect=["model.gguf", ""]):
                res1 = nodes.GGUFVisionPrompt().generate(
                    model=nodes.NO_MODEL,
                    mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
                    system_prompt="You are helpful.",
                    prompt="Say hello.",
                    free_vram_after=False,
                    enable_thinking=False,
                    image=None,
                )
            self.assertEqual(res1[0], "text reply")
            self.assertIsInstance(fake1.calls[0][-1]["content"], str)
            self.assertEqual(res1[4].visual_parts, [])

            # 2. Local text-only vlm_config with dummy EmptyImage still skips image attachment
            fake2 = FakeManager()
            nodes.MODEL_MANAGER = fake2
            text_cfg = nodes.ModelConfig(model_path="model.gguf", mmproj_path="")
            dummy_empty = np.zeros((1, 8, 8, 3), dtype=np.float32)
            res2 = nodes.GGUFVisionPrompt().generate(
                model=nodes.NO_MODEL,
                mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
                system_prompt="Sys",
                prompt="Just text.",
                free_vram_after=False,
                enable_thinking=False,
                image=dummy_empty,
                vlm_config=text_cfg,
            )
            self.assertEqual(res2[0], "text reply")
            self.assertIsInstance(fake2.calls[0][-1]["content"], str)

            # 3. OpenAI-compatible vision server (mmproj_path="") still attaches images
            fake3 = FakeManager()
            nodes.MODEL_MANAGER = fake3
            api_cfg = nodes.ModelConfig(
                model_path="",
                mmproj_path="",
                backend="openai_compatible",
                api_base_url="http://localhost:8000/v1",
                api_model="gpt-4o-mini",
            )
            res3 = nodes.GGUFVisionPrompt().generate(
                model=nodes.NO_MODEL,
                mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
                system_prompt="Sys",
                prompt="Describe.",
                free_vram_after=False,
                enable_thinking=False,
                image=dummy_empty,
                vlm_config=api_cfg,
            )
            self.assertEqual(res3[0], "text reply")
            self.assertIsInstance(fake3.calls[0][-1]["content"], list)
            self.assertTrue(any(p.get("type") == "image_url" for p in fake3.calls[0][-1]["content"]))
        finally:
            nodes.MODEL_MANAGER = original

    def test_gguf_vision_prompt_applies_prompt_bundle(self):
        class FakeManager:
            def __init__(self):
                self.calls = []

            def load(self, config, unload_comfy_models_before):
                self.loaded_config = config

            def chat(self, messages, **kwargs):
                self.calls.append((messages, kwargs))
                return "bundled reply"

            def unload(self):
                pass

        original = nodes.MODEL_MANAGER
        fake = FakeManager()
        nodes.MODEL_MANAGER = fake
        try:
            bundle = {
                "system_prompt": "Bundle sys",
                "user_prompt": "Bundle user",
                "enable_thinking": True,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "repeat_penalty": 1.1,
                "presence_penalty": 1.5,
                "max_tokens": 3072,
                "context_size": 16384,
            }
            with mock.patch.object(nodes, "_resolve_gguf", side_effect=["model.gguf", ""]):
                res = nodes.GGUFVisionPrompt().generate(
                    model=nodes.NO_MODEL,
                    mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
                    system_prompt="Ignored sys",
                    prompt="Ignored user",
                    free_vram_after=False,
                    enable_thinking=False,
                    prompt_bundle=bundle,
                )
            self.assertEqual(res[0], "bundled reply")
            self.assertEqual(fake.loaded_config.context_size, 16384)
            msgs, chat_kw = fake.calls[0]
            self.assertEqual(msgs[0]["content"], "Bundle sys")
            self.assertEqual(msgs[1]["content"], "Bundle user")
            self.assertEqual(chat_kw["max_tokens"], 3072)
            self.assertEqual(chat_kw["temperature"], 1.0)
            self.assertEqual(chat_kw["top_p"], 0.95)
            self.assertEqual(chat_kw["top_k"], 20)
            self.assertEqual(chat_kw["min_p"], 0.0)
            self.assertEqual(chat_kw["repeat_penalty"], 1.1)
            self.assertEqual(chat_kw["presence_penalty"], 1.5)
            self.assertTrue(chat_kw["enable_thinking"])
            session = res[4]
            self.assertEqual(session.min_p, 0.0)
            self.assertEqual(session.repeat_penalty, 1.1)
            self.assertEqual(session.presence_penalty, 1.5)
        finally:
            nodes.MODEL_MANAGER = original

    def test_gguf_vision_prompt_widget_order_and_bundle_precedence_and_reviser_sentinels(self):
        opt_keys = list(nodes.GGUFVisionPrompt.INPUT_TYPES()["optional"].keys())
        self.assertLess(opt_keys.index("caption_preset"), opt_keys.index("min_p"))
        self.assertLess(opt_keys.index("verbosity"), opt_keys.index("min_p"))
        self.assertEqual(
            opt_keys[opt_keys.index("caption_preset") :],
            [
                "caption_preset",
                "verbosity",
                "min_p",
                "repeat_penalty",
                "presence_penalty",
                "prompt_bundle",
                "verbose_cli",
                "json_schema",
                "reasoning_effort",
                "extra_shards",
                "n_cpu_moe",
                "override_tensors",
                "speculative_mtp",
            ],
        )

        class FakeManager:
            def __init__(self):
                self.calls = []

            def load(self, config, unload_comfy_models_before):
                pass

            def chat(self, messages, **kwargs):
                self.calls.append((messages, kwargs))
                return "bundle wins"

            def unload(self):
                pass

        original = nodes.MODEL_MANAGER
        fake = FakeManager()
        nodes.MODEL_MANAGER = fake
        try:
            bundle = {
                "system_prompt": "Bundle sys",
                "user_prompt": "Bundle user",
                "enable_thinking": False,
            }
            with mock.patch.object(nodes, "_resolve_gguf", side_effect=["model.gguf", ""]):
                nodes.GGUFVisionPrompt().generate(
                    model=nodes.NO_MODEL,
                    mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
                    system_prompt="Ignored",
                    prompt="Ignored",
                    free_vram_after=False,
                    enable_thinking=False,
                    caption_preset="danbooru_pony_tags",
                    prompt_bundle=bundle,
                )
            msgs, _ = fake.calls[0]
            self.assertEqual(msgs[0]["content"], "Bundle sys")
            self.assertEqual(msgs[1]["content"], "Bundle user")

            # ZiggartGGUFVisionPromptReviser normalizes negative sentinel top_p / top_k
            fake.calls.clear()
            with mock.patch.object(nodes, "_resolve_gguf", side_effect=["m.gguf", "mm.gguf"]):
                orig_img = np.zeros((1, 4, 4, 3), dtype=np.float32)
                gen_img = np.zeros((1, 4, 4, 3), dtype=np.float32)
                nodes.ZiggartGGUFVisionPromptReviser().revise(
                    original_image=orig_img,
                    generated_image=gen_img,
                    current_prompt="initial",
                    model=nodes.NO_MODEL,
                    mmproj=nodes.NO_MMPROJ,
                    free_vram_after=False,
                    enable_thinking=False,
                    top_p=-1.0,
                    top_k=-1,
                )
            _, rev_kw = fake.calls[0]
            self.assertEqual(rev_kw["top_p"], 0.9)
            self.assertEqual(rev_kw["top_k"], 40)
        finally:
            nodes.MODEL_MANAGER = original

    def test_verbose_cli_widget_defaults_and_config_compatibility(self):
        gguf_opt = nodes.GGUFVisionPrompt.INPUT_TYPES()["optional"]
        self.assertEqual(
            list(gguf_opt.keys())[-7:],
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
        self.assertEqual(gguf_opt["verbose_cli"][0], "BOOLEAN")
        self.assertFalse(gguf_opt["verbose_cli"][1]["default"])
        self.assertEqual(gguf_opt["json_schema"][0], "STRING")
        self.assertEqual(gguf_opt["json_schema"][1]["default"], "")

        oai_opt = nodes.ZiggartOpenAIVLMLoader.INPUT_TYPES()["optional"]
        self.assertEqual(list(oai_opt.keys())[-1], "verbose_cli")
        self.assertEqual(oai_opt["verbose_cli"][0], "BOOLEAN")
        self.assertFalse(oai_opt["verbose_cli"][1]["default"])

        loader_opt = nodes.ZiggartGGUFVLMLoader.INPUT_TYPES()["optional"]
        self.assertEqual(
            list(loader_opt.keys())[-8:],
            [
                "verbose_cli",
                "request_timeout",
                "extra_shards",
                "n_cpu_moe",
                "override_tensors",
                "speculative_mtp",
                "draft_model",
                "speculative_dflash",
            ],
        )
        self.assertEqual(loader_opt["verbose_cli"][0], "BOOLEAN")
        self.assertFalse(loader_opt["verbose_cli"][1]["default"])
        self.assertEqual(loader_opt["request_timeout"][0], "FLOAT")
        self.assertEqual(loader_opt["request_timeout"][1]["default"], 300.0)

        cfg_quiet = embedded_model.ModelConfig(
            model_path="model.gguf",
            mmproj_path="mmproj.gguf",
            context_size=8192,
            verbose_cli=False,
        )
        cfg_verbose = embedded_model.ModelConfig(
            model_path="model.gguf",
            mmproj_path="mmproj.gguf",
            context_size=8192,
            verbose_cli=True,
        )
        manager = embedded_model.EmbeddedModelManager()
        manager._model = object()
        manager._config = cfg_quiet
        self.assertTrue(manager._is_compatible_loaded_config(cfg_verbose))

    def test_verbose_cli_logs_local_and_server_stats_with_tok_per_sec(self):
        import contextlib
        import json

        class FakePerf:
            n_p_eval = 730
            t_p_eval_ms = 3050.0
            n_eval = 412
            t_eval_ms = 15370.0
            n_reused = 0

        class FakeCtx:
            def perf_context(self):
                return FakePerf()

        class FakeLocalModel:
            _ctx = FakeCtx()

        def fake_handler(**kwargs):
            return {
                "choices": [{"message": {"content": "<think>plan</think>\nFinal caption"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 730, "completion_tokens": 412, "total_tokens": 1142},
            }

        manager = embedded_model.EmbeddedModelManager()
        manager._model = FakeLocalModel()
        manager._handler = fake_handler
        manager._config = embedded_model.ModelConfig(model_path="gemma4.gguf", verbose_cli=False)
        manager._verbose_cli = False

        # Silent when verbose_cli=False
        buf_quiet = io.StringIO()
        with contextlib.redirect_stdout(buf_quiet):
            ans = manager.chat(
                [{"role": "user", "content": "describe"}],
                max_tokens=512,
                temperature=0.2,
                top_p=0.9,
                top_k=40,
                seed=42,
                enable_thinking=True,
            )
        self.assertEqual(ans, "Final caption")
        self.assertEqual(buf_quiet.getvalue(), "")

        # Emits [Ziggart VLM] lifecycle + tok/s stats when verbose_cli=True
        manager._verbose_cli = True
        buf_verbose = io.StringIO()
        with contextlib.redirect_stdout(buf_verbose):
            ans2 = manager.chat(
                [{"role": "user", "content": [{"type": "text", "text": "describe"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}],
                max_tokens=512,
                temperature=0.2,
                top_p=0.9,
                top_k=40,
                seed=42,
                enable_thinking=True,
            )
        self.assertEqual(ans2, "Final caption")
        out_local = buf_verbose.getvalue()
        self.assertIn("[Ziggart VLM] Generating", out_local)
        self.assertIn("vision (1 img)", out_local)
        self.assertIn("[Ziggart VLM] Done in", out_local)
        self.assertIn("730 tok", out_local)
        self.assertIn("412 tok @ 26.8 tok/s", out_local)
        self.assertIn("finish: stop", out_local)
        self.assertIn("thinking stripped:", out_local)

        # Managed llama_server timings path
        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({
                    "choices": [{"message": {"content": "server caption"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 120, "total_tokens": 620},
                    "timings": {
                        "prompt_n": 500,
                        "prompt_ms": 1250.0,
                        "prompt_per_second": 400.0,
                        "predicted_n": 120,
                        "predicted_ms": 4000.0,
                        "predicted_per_second": 30.0,
                        "cache_n": 128,
                    },
                }).encode("utf-8")

        srv_mgr = embedded_model.EmbeddedModelManager()
        srv_mgr._config = embedded_model.ModelConfig(model_path="qwen.gguf", backend="llama_server", verbose_cli=True)
        srv_mgr._verbose_cli = True
        srv_mgr._server_proc = object()
        srv_mgr._server_base_url = "http://127.0.0.1:9999/v1"

        buf_srv = io.StringIO()
        with mock.patch("urllib.request.urlopen", return_value=FakeResp()), contextlib.redirect_stdout(buf_srv):
            srv_ans = srv_mgr.chat(
                [{"role": "user", "content": "hi"}],
                max_tokens=256,
                temperature=0.2,
                top_p=0.9,
                top_k=40,
                seed=1,
                enable_thinking=False,
            )
        self.assertEqual(srv_ans, "server caption")
        out_srv = buf_srv.getvalue()
        self.assertIn("[Ziggart VLM] Generating", out_srv)
        self.assertIn("500 tok @ 400.0 tok/s", out_srv)
        self.assertIn("cached: 128 tok", out_srv)
        self.assertIn("120 tok @ 30.0 tok/s", out_srv)

    def test_verbose_cli_streaming_and_vlm_config_upgrade(self):
        import contextlib

        class FakePerf:
            n_p_eval = 100
            t_p_eval_ms = 500.0
            n_eval = 50
            t_eval_ms = 2000.0

        class FakeCtx:
            def perf_context(self):
                return FakePerf()

        class FakeLocalModel:
            _ctx = FakeCtx()

        def fake_stream_handler(**kwargs):
            def gen():
                yield {"choices": [{"delta": {"content": "hello "}}]}
                yield {"choices": [{"delta": {"content": "world"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 50}}
            return gen()

        manager = embedded_model.EmbeddedModelManager()
        manager._model = FakeLocalModel()
        manager._handler = fake_stream_handler
        manager._config = embedded_model.ModelConfig(model_path="qwen.gguf", verbose_cli=True)
        manager._verbose_cli = True

        seen = []
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = manager.chat_stream(
                [{"role": "user", "content": "hi"}],
                max_tokens=64,
                temperature=0.2,
                top_p=0.9,
                top_k=40,
                seed=1,
                enable_thinking=False,
                on_token=seen.append,
            )
        self.assertEqual(out, "hello world")
        self.assertEqual(seen, ["hello ", "world"])
        log_txt = buf.getvalue()
        self.assertIn("[Ziggart VLM] Streaming", log_txt)
        self.assertIn("[Ziggart VLM] Done in", log_txt)
        self.assertIn("50 tok @ 25.0 tok/s", log_txt)
        self.assertIn("ttft:", log_txt)
        self.assertIn("finish: stop", log_txt)

        # GGUFVisionPrompt upgrades verbose_cli=True without mutating input vlm_config
        class FakeManager:
            def __init__(self):
                self.loaded_config = None

            def load(self, config, unload_comfy_models_before):
                self.loaded_config = config

            def chat(self, messages, **kwargs):
                return "ok"

            def unload(self):
                pass

        cfg_quiet = embedded_model.ModelConfig(model_path="m.gguf", mmproj_path="", verbose_cli=False)
        fake_mgr = FakeManager()
        original = nodes.MODEL_MANAGER
        nodes.MODEL_MANAGER = fake_mgr
        try:
            nodes.GGUFVisionPrompt().generate(
                model=nodes.NO_MODEL,
                mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
                system_prompt="Sys",
                prompt="Hi",
                free_vram_after=False,
                enable_thinking=False,
                vlm_config=cfg_quiet,
                verbose_cli=True,
            )
        finally:
            nodes.MODEL_MANAGER = original
        self.assertFalse(cfg_quiet.verbose_cli)
        self.assertTrue(fake_mgr.loaded_config.verbose_cli)

    def test_fix1_kv_budget_guard_reset_and_bundle_context_warning(self):
        import contextlib

        # Large 2048x2048 image in a tight 8192 context_size on Qwen3.5 clamps max_tokens
        big_img = np.zeros((2048, 2048, 3), dtype=np.float32)
        big_uri = nodes.image_to_data_uri(big_img, max_dimension=0)
        vision_msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image in detail."},
                    {"type": "image_url", "image_url": {"url": big_uri}},
                ],
            }
        ]

        mgr = embedded_model.EmbeddedModelManager()
        mgr._model = object()
        mgr._arch = "qwen35"
        mgr._config = embedded_model.ModelConfig(model_path="qwen35.gguf", context_size=8192)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            clamped = mgr._guard_local_kv_budget(vision_msgs, 8000)
        self.assertLess(clamped, 8000)
        self.assertGreaterEqual(clamped, 64)
        self.assertIn("clamping max_tokens", buf.getvalue())

        # Gemma4 caps image token estimate (1120) and ample context leaves max_tokens unclamped
        mgr._arch = "gemma4"
        mgr._config = embedded_model.ModelConfig(model_path="gemma4.gguf", context_size=16384)
        self.assertEqual(mgr._guard_local_kv_budget(vision_msgs, 4096), 4096)

        # KV cache exhaustion triggers model.reset() and actionable EmbeddedLlamaError
        class ResettableModel:
            def __init__(self):
                self.reset_called = False

            def reset(self):
                self.reset_called = True

        def failing_handler(**kwargs):
            raise RuntimeError("Llama.eval(decode): Failed completely even with batch size 1.")

        mgr_err = embedded_model.EmbeddedModelManager()
        reset_model = ResettableModel()
        mgr_err._model = reset_model
        mgr_err._handler = failing_handler
        mgr_err._arch = "qwen35"
        mgr_err._config = embedded_model.ModelConfig(model_path="qwen35.gguf", context_size=8192)
        with self.assertRaises(embedded_model.EmbeddedLlamaError) as ctx:
            mgr_err.chat(
                vision_msgs,
                max_tokens=1024,
                temperature=0.2,
                top_p=0.9,
                top_k=40,
                seed=1,
                enable_thinking=False,
            )
        self.assertTrue(reset_model.reset_called)
        self.assertIn("KV cache exhausted", str(ctx.exception))
        self.assertIn("llama_server", str(ctx.exception))

        # GGUFVisionPrompt warns when vlm_config.context_size < prompt_bundle['context_size']
        class FakeManager:
            def load(self, config, unload_comfy_models_before):
                pass

            def chat(self, messages, **kwargs):
                return "ok"

            def unload(self):
                pass

        original = nodes.MODEL_MANAGER
        nodes.MODEL_MANAGER = FakeManager()
        warn_buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(warn_buf):
                nodes.GGUFVisionPrompt().generate(
                    model=nodes.NO_MODEL,
                    mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
                    system_prompt="Sys",
                    prompt="Hi",
                    free_vram_after=False,
                    enable_thinking=False,
                    vlm_config=embedded_model.ModelConfig(model_path="m.gguf", context_size=8192),
                    prompt_bundle={"context_size": 16384, "system_prompt": "S", "user_prompt": "U"},
                )
        finally:
            nodes.MODEL_MANAGER = original
        self.assertIn("smaller than the prompt bundle's recommended context_size=16384", warn_buf.getvalue())

    def test_fix2_llama_server_parallel_internal_streaming_timeout_and_reuse(self):
        import json

        class FakeResp:
            def __init__(self, status=200):
                self.status = status

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        # 1. _start_llama_server passes --parallel 1, and load() updates request_timeout on reuse without restart
        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.stderr = io.BytesIO(b"")

        mgr = embedded_model.EmbeddedModelManager()
        cfg1 = embedded_model.ModelConfig(
            model_path="qwen.gguf",
            mmproj_path="mm.gguf",
            context_size=16384,
            backend="llama_server",
            request_timeout=300.0,
        )
        cfg2 = embedded_model.ModelConfig(
            model_path="qwen.gguf",
            mmproj_path="mm.gguf",
            context_size=16384,
            backend="llama_server",
            request_timeout=600.0,
        )
        with mock.patch.object(embedded_model, "read_gguf_metadata", return_value={"general.architecture": "qwen35"}), \
             mock.patch.object(embedded_model, "find_llama_server_binary", return_value="C:/fake/llama-server.exe"), \
             mock.patch("subprocess.Popen", return_value=fake_proc) as m_popen, \
             mock.patch("urllib.request.urlopen", return_value=FakeResp(200)):
            mgr.load(cfg1, unload_comfy_models=False)
            cmd = m_popen.call_args[0][0]
            self.assertIn("--parallel", cmd)
            idx = cmd.index("--parallel")
            self.assertEqual(cmd[idx + 1], "1")
            self.assertTrue(mgr._is_compatible_loaded_config(cfg2))
            mgr.load(cfg2, unload_comfy_models=False)
            self.assertEqual(m_popen.call_count, 1)
            self.assertEqual(mgr._config.request_timeout, 600.0)

        # 2. Managed llama_server chat() uses stream=True internally and reassembles SSE chunks + timings
        sse_lines = [
            b'data: {"choices":[{"delta":{"reasoning_content":"think "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"hello "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"world"},"finish_reason":"stop"}],"timings":{"predicted_n":2,"predicted_per_second":42.0}}\n',
            b"data: [DONE]\n",
        ]

        class FakeSSEStream:
            def __iter__(self):
                return iter(sse_lines)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        sent_payloads = []

        def fake_urlopen(req, timeout=None):
            sent_payloads.append((json.loads(req.data.decode("utf-8")), timeout))
            return FakeSSEStream()

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = mgr.chat(
                [{"role": "user", "content": "hi"}],
                max_tokens=128,
                temperature=0.2,
                top_p=0.9,
                top_k=40,
                seed=1,
                enable_thinking=True,
            )
        self.assertEqual(res, "hello world")
        self.assertTrue(sent_payloads[0][0]["stream"])
        self.assertEqual(sent_payloads[0][1], 600.0)
        self.assertEqual(mgr.last_stats["timings"]["predicted_per_second"], 42.0)

        # 3. TimeoutError includes idle-timeout hint and llama-server stderr tail
        mgr._server_stderr_tail.append("slot 0: decoding batch")
        with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaises(embedded_model.EmbeddedLlamaError) as t_ctx:
                mgr.chat(
                    [{"role": "user", "content": "hi"}],
                    max_tokens=128,
                    temperature=0.2,
                    top_p=0.9,
                    top_k=40,
                    seed=1,
                    enable_thinking=False,
                )
        err_msg = str(t_ctx.exception)
        self.assertIn("idle timeout=600s", err_msg)
        self.assertIn("llama-server stderr:", err_msg)
        self.assertIn("slot 0: decoding batch", err_msg)


class AuditRegressionTests(unittest.TestCase):
    def test_h6_stderr_lock_and_thread_join_on_stop(self):
        mgr = embedded_model.EmbeddedModelManager()
        self.assertTrue(hasattr(mgr, "_stderr_lock"))

        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.stderr = mock.MagicMock()
        fake_thread = mock.MagicMock()
        fake_thread.is_alive.return_value = True

        mgr._server_proc = fake_proc
        mgr._server_base_url = "http://127.0.0.1:9999/v1"
        mgr._server_stderr_thread = fake_thread
        with mgr._stderr_lock:
            mgr._server_stderr_tail.append("line 1")
        self.assertEqual(mgr._read_stderr_tail(10), "line 1")

        mgr._stop_server_process()
        fake_thread.join.assert_called_once_with(timeout=1.0)
        self.assertIsNone(mgr._server_stderr_thread)

    def test_h7_gemma4_raises_n_batch_for_ubatch_in_server_and_inprocess(self):
        class FakeResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.stderr = io.BytesIO(b"")

        mgr = embedded_model.EmbeddedModelManager()
        cfg = embedded_model.ModelConfig(
            model_path="gemma4.gguf",
            mmproj_path="mm.gguf",
            context_size=8192,
            n_batch=512,
            backend="llama_server",
        )
        with mock.patch.object(embedded_model, "read_gguf_metadata", return_value={"general.architecture": "gemma4"}), \
             mock.patch.object(embedded_model, "find_llama_server_binary", return_value="C:/fake/llama-server.exe"), \
             mock.patch("subprocess.Popen", return_value=fake_proc) as m_popen, \
             mock.patch("urllib.request.urlopen", return_value=FakeResp()):
            mgr.load(cfg, unload_comfy_models=False)
            cmd = m_popen.call_args[0][0]
            self.assertEqual(cmd[cmd.index("--batch-size") + 1], "2048")
            self.assertEqual(cmd[cmd.index("--ubatch-size") + 1], "2048")
        mgr.unload()

        captured_kwargs = {}

        class FakeLlama:
            def __init__(self, **kwargs):
                captured_kwargs.update(kwargs)

            def close(self):
                pass

        fake_llama_mod = types.SimpleNamespace(__version__="0.3.99", Llama=FakeLlama)
        cfg_local = embedded_model.ModelConfig(
            model_path="gemma4.gguf",
            mmproj_path="",
            context_size=8192,
            n_batch=512,
            backend="in_process_gguf",
            enable_prefix_cache=False,
        )
        with mock.patch.dict(sys.modules, {"llama_cpp": fake_llama_mod}), \
             mock.patch.object(embedded_model, "read_gguf_metadata", return_value={"general.architecture": "gemma4"}):
            mgr.load(cfg_local, unload_comfy_models=False)
        self.assertEqual(captured_kwargs["n_batch"], 2048)
        self.assertEqual(captured_kwargs["n_ubatch"], 2048)
        mgr.unload()

    def test_m2_ssrf_ipv4_mapped_metadata_dns_and_redirect_validation(self):
        for bad_url in (
            "http://[::ffff:169.254.169.254]/latest/meta-data",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://metadata.goog/v1",
        ):
            with self.assertRaises(embedded_model.EmbeddedLlamaError, msg=f"Should reject {bad_url}"):
                embedded_model._validate_openai_base_url(bad_url)

        fake_addrinfo = [(2, 1, 6, "", ("169.254.169.254", 80))]
        with mock.patch("socket.getaddrinfo", return_value=fake_addrinfo):
            with self.assertRaises(embedded_model.EmbeddedLlamaError):
                embedded_model._validate_openai_base_url("http://rebind.example.com/v1")

        handler = embedded_model._ValidatingRedirectHandler()
        req = embedded_model.urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions")
        with self.assertRaises(embedded_model.EmbeddedLlamaError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://169.254.169.254/latest/meta-data")

        # Operator allow-list enforced on OpenAI URLs and redirects (fail closed when empty/unlisted)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ZIGGART_ALLOWED_OPENAI_HOSTS", None)
            with self.assertRaises(embedded_model.EmbeddedLlamaError):
                embedded_model._validate_openai_base_url("http://127.0.0.1:11434/v1")

        with mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_OPENAI_HOSTS": "127.0.0.1:8000"}):
            self.assertEqual(
                embedded_model._validate_openai_base_url("http://127.0.0.1:8000/v1/"),
                "http://127.0.0.1:8000/v1",
            )
            with self.assertRaises(embedded_model.EmbeddedLlamaError):
                handler.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1:11434/v1")

        # Managed server origin check allows only exact internal origin and blocks redirect pivots
        self.assertEqual(
            embedded_model._validate_openai_base_url(
                "http://127.0.0.1:9999/v1",
                require_allowlist=False,
                allowed_origin="http://127.0.0.1:9999/v1",
            ),
            "http://127.0.0.1:9999/v1",
        )
        managed_handler = embedded_model._ValidatingRedirectHandler(
            allowed_origin="http://127.0.0.1:9999/v1",
            require_allowlist=False,
        )
        managed_req = embedded_model.urllib.request.Request("http://127.0.0.1:9999/v1/chat/completions")
        with self.assertRaises(embedded_model.EmbeddedLlamaError):
            managed_handler.redirect_request(managed_req, None, 302, "Found", {}, "http://127.0.0.1:11434/v1")

    def test_llama_server_binary_allowlist_and_no_path_fallback(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ZIGGART_LLAMA_SERVER_PATH", None)
            with self.assertRaises(embedded_model.EmbeddedLlamaError):
                embedded_model.find_llama_server_binary("C:/Windows/System32/cmd.exe")

            with mock.patch.object(embedded_model.shutil, "which", return_value="C:/untrusted/llama-server.exe"), \
                 mock.patch.object(embedded_model.os.path, "isfile", side_effect=lambda p: "untrusted" in str(p)):
                self.assertEqual(embedded_model.find_llama_server_binary(""), "")

            loader = nodes.ZiggartGGUFVLMLoader()
            with self.assertRaises(ValueError):
                loader.create_config(
                    model="m.gguf",
                    mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
                    llama_server_path="C:/Windows/System32/cmd.exe",
                )

    def test_m13_llama_init_iterative_type_error_strip_loop(self):
        attempts = []

        class StrictFakeLlama:
            def __init__(self, **kwargs):
                attempts.append(dict(kwargs))
                for bad_key in ("type_k", "type_v", "n_ubatch"):
                    if bad_key in kwargs:
                        raise TypeError(f"__init__() got an unexpected keyword argument '{bad_key}'")

            def close(self):
                pass

        fake_llama_mod = types.SimpleNamespace(
            __version__="0.3.1",
            Llama=StrictFakeLlama,
            GGML_TYPE_Q8_0=8,
        )
        mgr = embedded_model.EmbeddedModelManager()
        cfg = embedded_model.ModelConfig(
            model_path="gemma4.gguf",
            mmproj_path="",
            context_size=4096,
            kv_cache_type="q8_0",
            backend="in_process_gguf",
            enable_prefix_cache=False,
        )
        with mock.patch.dict(sys.modules, {"llama_cpp": fake_llama_mod}), \
             mock.patch.object(embedded_model, "read_gguf_metadata", return_value={"general.architecture": "gemma4"}):
            mgr.load(cfg, unload_comfy_models=False)
        self.assertGreaterEqual(len(attempts), 4)
        self.assertNotIn("type_k", attempts[-1])
        self.assertNotIn("type_v", attempts[-1])
        self.assertNotIn("n_ubatch", attempts[-1])
        mgr.unload()

    def test_m15_and_l3_null_content_narrow_stream_catch_and_schema_fallback_flag(self):
        def handler_returns_none(**kwargs):
            return {"choices": [{"message": {"content": None}}]}

        mgr = embedded_model.EmbeddedModelManager()
        mgr._model = object()
        mgr._handler = handler_returns_none

        self.assertEqual(
            mgr.chat(
                [{"role": "user", "content": "hi"}],
                max_tokens=16,
                temperature=0.1,
                top_p=0.9,
                top_k=40,
                seed=-1,
                enable_thinking=False,
            ),
            "",
        )
        self.assertEqual(
            mgr.chat_stream(
                [{"role": "user", "content": "hi"}],
                max_tokens=16,
                temperature=0.1,
                top_p=0.9,
                top_k=40,
                seed=-1,
                enable_thinking=False,
            ),
            "",
        )

        # L3: TypeError inside on_token must NOT fall back to self.chat()
        def stream_handler(**kwargs):
            return iter([{"choices": [{"delta": {"content": "tok"}}]}])

        mgr._handler = stream_handler
        with mock.patch.object(mgr, "chat", side_effect=AssertionError("Should not fall back to chat()")):
            with self.assertRaises(embedded_model.EmbeddedLlamaError):
                mgr.chat_stream(
                    [{"role": "user", "content": "hi"}],
                    max_tokens=16,
                    temperature=0.1,
                    top_p=0.9,
                    top_k=40,
                    seed=-1,
                    enable_thinking=False,
                    on_token=lambda _tok: (_ for _ in ()).throw(TypeError("bad callback")),
                )

        # L3: last_schema_fallback = True when response_format is popped
        def no_schema_handler(llama, messages, max_tokens, temperature, top_p, top_k, seed, stream):
            return {"choices": [{"message": {"content": "{}"}}]}

        mgr._handler = no_schema_handler
        mgr.last_schema_fallback = False
        mgr._invoke_local_completion(
            [{"role": "user", "content": "hi"}],
            max_tokens=16,
            temperature=0.1,
            top_p=0.9,
            top_k=40,
            seed=-1,
            enable_thinking=False,
            response_format={"type": "json_object", "schema": {"type": "object"}},
            stream=False,
        )
        self.assertTrue(mgr.last_schema_fallback)

    def test_contract1_run_chat_and_active_request_refcount_prevent_premature_unload(self):
        mgr = embedded_model.EmbeddedModelManager()
        unload_calls = []

        def fake_load(cfg, unload_comfy_models):
            mgr._model = object()
            mgr._config = cfg

        def fake_unload():
            unload_calls.append("unload")
            mgr._model = None
            mgr._config = None

        cfg = embedded_model.ModelConfig(model_path="m.gguf")
        with mock.patch.object(mgr, "load", side_effect=fake_load), \
             mock.patch.object(mgr, "unload", side_effect=fake_unload), \
             mock.patch.object(mgr, "chat", return_value="ok") as m_chat:
            # While another request is acquired, keep_alive_seconds=0 must NOT unload
            mgr.acquire_request()
            try:
                text, stats = mgr.run_chat(
                    cfg,
                    [{"role": "user", "content": "hi"}],
                    keep_alive_seconds=0,
                    max_tokens=16,
                    temperature=0.1,
                    top_p=0.9,
                    top_k=40,
                    seed=-1,
                    enable_thinking=False,
                )
                self.assertEqual(text, "ok")
                self.assertIsInstance(stats, dict)
                self.assertEqual(unload_calls, [])
            finally:
                mgr.release_request(keep_alive_seconds=0)
            # Once final refcount drops to 0 with keep_alive_seconds <= 0, it unloads
            self.assertEqual(len(unload_calls), 1)
            self.assertEqual(m_chat.call_count, 1)

    def test_m16_m19_and_l14_reviser_thinking_and_specialist_response_format(self):
        # L14: _parse_revision_response handles revised_prompt: null without returning "None"
        revised, _, _ = nodes._parse_revision_response(
            '{"fidelity_score": 6.0, "revised_prompt": null, "notes": "n"}',
            "fallback prompt",
        )
        self.assertEqual(revised, "fallback prompt")

        # M16: ZiggartGGUFVisionPromptReviser with enable_thinking=True passes response_format=None
        seen_calls = []

        class FakeMgr:
            def load(self, cfg, unload_before):
                pass

            def chat(self, messages, **kwargs):
                seen_calls.append(kwargs)
                return '{"fidelity_score": 9.0, "missing_or_wrong": [], "hallucinated_elements": [], "notes": "ok", "revised_prompt": "fixed"}'

            def unload(self):
                pass

        orig_mgr = nodes.MODEL_MANAGER
        nodes.MODEL_MANAGER = FakeMgr()
        try:
            img = np.zeros((1, 8, 8, 3), dtype=np.float32)
            nodes.ZiggartGGUFVisionPromptReviser().revise(
                original_image=img,
                generated_image=img,
                current_prompt="orig",
                model="m",
                mmproj="mm",
                free_vram_after=False,
                enable_thinking=True,
                vlm_config=embedded_model.ModelConfig(model_path="m.gguf", mmproj_path="mm.gguf"),
            )
            self.assertTrue(seen_calls[0]["enable_thinking"])
            self.assertIsNone(seen_calls[0]["response_format"])

            # M19: GGUFVisionPrompt applies response_format only on final synthesis pass
            seen_calls.clear()
            nodes.GGUFVisionPrompt().generate(
                model=nodes.NO_MODEL,
                mmproj=nodes.NO_MMPROJ,
                system_prompt="sys",
                prompt="final",
                free_vram_after=False,
                enable_thinking=False,
                image=img,
                analyze_composition=True,
                analyze_subject=True,
                analyze_style=False,
                json_schema='{"type":"object","properties":{"prompt":{"type":"string"}}}',
                vlm_config=embedded_model.ModelConfig(model_path="m.gguf", mmproj_path="mm.gguf"),
            )
            self.assertEqual(len(seen_calls), 3)
            self.assertIsNone(seen_calls[0]["response_format"])
            self.assertIsNone(seen_calls[1]["response_format"])
            self.assertIsNotNone(seen_calls[2]["response_format"])
        finally:
            nodes.MODEL_MANAGER = orig_mgr


if __name__ == "__main__":
    unittest.main()
