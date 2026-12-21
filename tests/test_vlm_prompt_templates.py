from __future__ import annotations

import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "ziggart_nodes_vlm_templates_test"


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(f"{PACKAGE}.{name}", ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package

vlm_prompt_templates = load_module("vlm_prompt_templates", "vlm_prompt_templates.py")


EXPECTED_MODELS = [
    "Qwen3.5-9B",
    "Qwen3.5-27B",
    "Qwen3.8-27B",
    "Qwen3.8-Flash-Next (180B-A6B)",
    "Qwen4-35B-A3B",
    "Qwen3-VL (8B / 32B)",
    "Ornith-1.5-9B",
    "Gemma-4-E4B",
    "Gemma-4-12B",
    "Gemma-4-26B-A4B",
    "Gemma-4-31B",
    "GLM-4.6V-Flash (9B)",
    "GLM-4.1V-9B-Thinking",
    "GLM-5.3-Flash (321B-A18B)",
    "Inkling-2-Mini",
    "Inkling-2-Small",
    "Nemotron-3.5-Super-VL (120B-A12B)",
    "DeepSeek-V4.1-Flash (Text-Only MoE)",
    "JoyCaption Beta One",
    "InternVL3.5 (4B / 8B)",
    "MiniCPM-V 4.5 (8B)",
    "Ministral-3 (3B / 8B)",
    "Pixtral-12B",
    "MiMo-VL-7B",
    "NemoChonk-Nano-95B-A7B (Mistral 5 MoE)",
    "Muse-Glimmer-1.5-30B",
    "Generic VLM (Universal Fallback)",
]


class VLMPromptTemplatesTests(unittest.TestCase):
    def test_all_expected_models_present_in_catalog_and_input_types(self):
        self.assertEqual(len(EXPECTED_MODELS), 27)
        catalog_keys = list(vlm_prompt_templates.VLM_PROMPT_TEMPLATES.keys())
        self.assertEqual(catalog_keys, EXPECTED_MODELS)

        input_types = vlm_prompt_templates.ZiggartGGUFVisionPromptTemplates.INPUT_TYPES()
        dropdown_choices = input_types["required"]["model_preset"][0]
        self.assertEqual(dropdown_choices, EXPECTED_MODELS)
        self.assertEqual(
            vlm_prompt_templates.ZiggartGGUFVisionPromptTemplates.RETURN_TYPES,
            (
                "STRING",
                "STRING",
                "BOOLEAN",
                "FLOAT",
                "FLOAT",
                "INT",
                "FLOAT",
                "FLOAT",
                "FLOAT",
                "INT",
                "INT",
                "ZIGGART_VLM_PROMPT_BUNDLE",
            ),
        )
        self.assertEqual(
            vlm_prompt_templates.ZiggartGGUFVisionPromptTemplates.RETURN_NAMES,
            (
                "system_prompt",
                "user_prompt",
                "enable_thinking",
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "repeat_penalty",
                "presence_penalty",
                "max_tokens",
                "context_size",
                "prompt_bundle",
            ),
        )
        for req_key in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repeat_penalty",
            "presence_penalty",
            "max_tokens",
            "context_size",
        ):
            self.assertIn(req_key, input_types["required"])

    def test_every_model_mode_and_detail_level_generates_valid_krea2_prompts(self):
        for model_name in EXPECTED_MODELS:
            entry = vlm_prompt_templates.VLM_PROMPT_TEMPLATES[model_name]
            native_think = bool(entry["supports_native_thinking"])

            for detail_level in ("short", "medium", "detailed"):
                sys_off, user_off, flag_off = vlm_prompt_templates.get_vlm_prompt_template(
                    model_name, thinking_mode=False, detail_level=detail_level
                )
                sys_on, user_on, flag_on = vlm_prompt_templates.get_vlm_prompt_template(
                    model_name, thinking_mode=True, detail_level=detail_level
                )

                self.assertTrue(sys_off.strip(), f"{model_name} non-thinking system_prompt empty")
                self.assertTrue(user_off.strip(), f"{model_name} non-thinking user_prompt empty")
                self.assertTrue(sys_on.strip(), f"{model_name} thinking system_prompt empty")
                self.assertTrue(user_on.strip(), f"{model_name} thinking user_prompt empty")

                self.assertNotEqual(
                    (sys_off, user_off),
                    (sys_on, user_on),
                    f"{model_name} thinking vs non-thinking prompts should differ",
                )
                self.assertIn("Krea 2", user_off)
                self.assertIn("Krea 2", user_on)
                self.assertIn(vlm_prompt_templates.DETAIL_LEVEL_GUIDANCE[detail_level], user_off)
                self.assertIn(vlm_prompt_templates.DETAIL_LEVEL_GUIDANCE[detail_level], user_on)

                self.assertFalse(flag_off)
                self.assertEqual(flag_on, native_think)

            samp_off = vlm_prompt_templates.get_vlm_sampling_defaults(model_name, thinking_mode=False)
            samp_on = vlm_prompt_templates.get_vlm_sampling_defaults(model_name, thinking_mode=True)
            expected_keys = {
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "repeat_penalty",
                "presence_penalty",
                "max_tokens",
                "context_size",
            }
            self.assertEqual(set(samp_off.keys()), expected_keys)
            self.assertEqual(set(samp_on.keys()), expected_keys)
            self.assertGreaterEqual(samp_on["max_tokens"], samp_off["max_tokens"])
            self.assertGreaterEqual(samp_on["context_size"], samp_off["context_size"])
            self.assertGreater(samp_off["temperature"], 0.0)
            self.assertGreater(samp_on["temperature"], 0.0)
            self.assertGreaterEqual(samp_off["top_k"], 0)
            self.assertGreaterEqual(samp_on["top_k"], 0)

    def test_model_specific_invariants(self):
        # Ornith-1.5-9B uses /nothink only in non-thinking mode
        ornith_off_sys, _, ornith_off_flag = vlm_prompt_templates.get_vlm_prompt_template(
            "Ornith-1.5-9B", thinking_mode=False
        )
        ornith_on_sys, _, ornith_on_flag = vlm_prompt_templates.get_vlm_prompt_template(
            "Ornith-1.5-9B", thinking_mode=True
        )
        self.assertIn("/nothink", ornith_off_sys)
        self.assertNotIn("/nothink", ornith_on_sys)
        self.assertFalse(ornith_off_flag)
        self.assertTrue(ornith_on_flag)

        # GLM-4V models explicitly lock English in both modes
        for glm_name in ("GLM-4.6V-Flash (9B)", "GLM-4.1V-9B-Thinking"):
            for mode in (False, True):
                glm_sys, glm_user, _ = vlm_prompt_templates.get_vlm_prompt_template(glm_name, thinking_mode=mode)
                combined = f"{glm_sys}\n{glm_user}"
                self.assertIn("English", combined)

        # Inkling-2-Mini keeps system prompt ultra-minimal and declares effort level
        for mode, expected_effort in ((False, "Thinking effort level: minimal"), (True, "Thinking effort level: low")):
            ink_sys, ink_user, ink_flag = vlm_prompt_templates.get_vlm_prompt_template(
                "Inkling-2-Mini", thinking_mode=mode
            )
            self.assertLessEqual(len(ink_sys), 320)
            self.assertIn(expected_effort, ink_sys)
            self.assertIn("Krea 2", ink_user)
            self.assertEqual(ink_flag, mode)

        # Non-native-thinking models emit enable_thinking=False even when thinking_mode=True
        for non_native in ("JoyCaption Beta One", "Pixtral-12B"):
            th_sys, th_user, th_flag = vlm_prompt_templates.get_vlm_prompt_template(
                non_native, thinking_mode=True
            )
            self.assertFalse(th_flag)
            self.assertIn("<think>", th_sys)
            self.assertIn("<think>", th_user)

        # MiniCPM-V 4.5 supports native enable_thinking and uses specific repeat_penalty
        mc_sys, mc_user, mc_flag = vlm_prompt_templates.get_vlm_prompt_template(
            "MiniCPM-V 4.5 (8B)", thinking_mode=True
        )
        self.assertTrue(mc_flag)
        self.assertIn("Krea 2", mc_user)
        self.assertTrue(mc_sys)
        mc_off = vlm_prompt_templates.get_vlm_sampling_defaults("MiniCPM-V 4.5 (8B)", thinking_mode=False)
        mc_on = vlm_prompt_templates.get_vlm_sampling_defaults("MiniCPM-V 4.5 (8B)", thinking_mode=True)
        self.assertEqual(mc_off["top_k"], 100)
        self.assertEqual(mc_on["top_k"], 100)
        self.assertEqual(mc_off["repeat_penalty"], 1.03)
        self.assertEqual(mc_on["repeat_penalty"], 1.2)

        # Verify official sampling values across key model families
        q35_off = vlm_prompt_templates.get_vlm_sampling_defaults("Qwen3.5-9B", thinking_mode=False)
        q35_on = vlm_prompt_templates.get_vlm_sampling_defaults("Qwen3.5-9B", thinking_mode=True)
        self.assertEqual((q35_off["temperature"], q35_off["top_p"], q35_off["top_k"], q35_off["presence_penalty"]), (0.7, 0.8, 20, 1.5))
        self.assertEqual((q35_on["temperature"], q35_on["top_p"], q35_on["top_k"], q35_on["presence_penalty"]), (1.0, 0.95, 20, 1.5))

        q38_off = vlm_prompt_templates.get_vlm_sampling_defaults("Qwen3.8-27B", thinking_mode=False)
        q38_on = vlm_prompt_templates.get_vlm_sampling_defaults("Qwen3.8-27B", thinking_mode=True)
        self.assertEqual(q38_off["presence_penalty"], 1.5)
        self.assertEqual(q38_on["presence_penalty"], 0.0)

        g4_off = vlm_prompt_templates.get_vlm_sampling_defaults("Gemma-4-12B", thinking_mode=False)
        g4_on = vlm_prompt_templates.get_vlm_sampling_defaults("Gemma-4-12B", thinking_mode=True)
        self.assertEqual((g4_off["temperature"], g4_off["top_p"], g4_off["top_k"]), (1.0, 0.95, 64))
        self.assertEqual((g4_on["temperature"], g4_on["top_p"], g4_on["top_k"]), (1.0, 0.95, 64))

        for glm_name in ("GLM-4.6V-Flash (9B)", "GLM-4.1V-9B-Thinking"):
            glm_s = vlm_prompt_templates.get_vlm_sampling_defaults(glm_name, thinking_mode=True)
            self.assertEqual((glm_s["temperature"], glm_s["top_p"], glm_s["top_k"], glm_s["repeat_penalty"]), (0.8, 0.6, 2, 1.1))

        ink_off = vlm_prompt_templates.get_vlm_sampling_defaults("Inkling-2-Mini", thinking_mode=False)
        self.assertEqual((ink_off["temperature"], ink_off["top_p"], ink_off["top_k"], ink_off["min_p"]), (1.0, 1.0, 0, 0.0))

        min_off = vlm_prompt_templates.get_vlm_sampling_defaults("Ministral-3 (3B / 8B)", thinking_mode=False)
        min_on = vlm_prompt_templates.get_vlm_sampling_defaults("Ministral-3 (3B / 8B)", thinking_mode=True)
        self.assertEqual(min_off["temperature"], 0.15)
        self.assertEqual(min_on["temperature"], 0.7)

        # NemoChonk-Nano-95B-A7B (reasoning-only, strict min_p=0.005 & top_p=1.0)
        nc_off = vlm_prompt_templates.get_vlm_sampling_defaults("NemoChonk-Nano-95B-A7B (Mistral 5 MoE)", thinking_mode=False)
        nc_on = vlm_prompt_templates.get_vlm_sampling_defaults("NemoChonk-Nano-95B-A7B (Mistral 5 MoE)", thinking_mode=True)
        self.assertEqual((nc_off["temperature"], nc_off["top_p"], nc_off["top_k"], nc_off["min_p"]), (1.0, 1.0, 0, 0.005))
        self.assertEqual((nc_on["temperature"], nc_on["top_p"], nc_on["top_k"], nc_on["min_p"]), (1.0, 1.0, 0, 0.005))
        nc_sys_on, nc_user_on, nc_flag_on = vlm_prompt_templates.get_vlm_prompt_template(
            "NemoChonk-Nano-95B-A7B (Mistral 5 MoE)", thinking_mode=True
        )
        self.assertTrue(nc_flag_on)
        self.assertIn("[THINK]", nc_sys_on)
        self.assertIn("[/THINK]", nc_user_on)
        node = vlm_prompt_templates.ZiggartGGUFVisionPromptTemplates()
        nc_bundle_off = node.build_prompts("NemoChonk-Nano-95B-A7B (Mistral 5 MoE)", False, "medium", "", "")[-1]
        nc_bundle_on = node.build_prompts("NemoChonk-Nano-95B-A7B (Mistral 5 MoE)", True, "medium", "", "")[-1]
        self.assertEqual(nc_bundle_off["reasoning_effort"], "low")
        self.assertEqual(nc_bundle_on["reasoning_effort"], "high")
        self.assertAlmostEqual(
            vlm_prompt_templates.ZiggartGGUFVisionPromptTemplates.INPUT_TYPES()["required"]["min_p"][1]["step"],
            0.005,
        )

        # Muse-Glimmer-1.5-30B (ATEM to=self/to=user, Reasoning strength header, top_k=64)
        mg_off = vlm_prompt_templates.get_vlm_sampling_defaults("Muse-Glimmer-1.5-30B", thinking_mode=False)
        mg_on = vlm_prompt_templates.get_vlm_sampling_defaults("Muse-Glimmer-1.5-30B", thinking_mode=True)
        self.assertEqual((mg_off["temperature"], mg_off["top_p"], mg_off["top_k"]), (1.0, 0.95, 64))
        self.assertEqual((mg_on["temperature"], mg_on["top_p"], mg_on["top_k"]), (1.0, 0.95, 64))
        mg_sys_off, _, _ = vlm_prompt_templates.get_vlm_prompt_template("Muse-Glimmer-1.5-30B", thinking_mode=False)
        mg_sys_on, _, _ = vlm_prompt_templates.get_vlm_prompt_template("Muse-Glimmer-1.5-30B", thinking_mode=True)
        self.assertIn("Reasoning strength: low", mg_sys_off)
        self.assertIn("Reasoning strength: high", mg_sys_on)
        mg_bundle_off = node.build_prompts("Muse-Glimmer-1.5-30B", False, "medium", "", "")[-1]
        mg_bundle_on = node.build_prompts("Muse-Glimmer-1.5-30B", True, "medium", "", "")[-1]
        self.assertEqual(mg_bundle_off["reasoning_effort"], "low")
        self.assertEqual(mg_bundle_on["reasoning_effort"], "high")

        # Verify extended reasoning_effort choices include max and medium
        for level in ("auto", "max", "xhigh", "high", "medium", "low", "off"):
            self.assertIn(level, vlm_prompt_templates.REASONING_EFFORT_LEVELS)

    def test_node_preserves_manual_edits_falls_back_when_blank_and_appends_extra(self):
        node = vlm_prompt_templates.ZiggartGGUFVisionPromptTemplates()

        # Preserves custom prompt & numeric overrides + populates prompt_bundle
        res = node.build_prompts(
            model_preset="Gemma-4-12B",
            thinking_mode=True,
            detail_level="detailed",
            system_prompt="My custom system prompt.",
            user_prompt="My custom user prompt.",
            temperature=0.55,
            top_p=0.88,
            top_k=32,
            min_p=0.05,
            repeat_penalty=1.08,
            presence_penalty=0.25,
            max_tokens=2560,
            context_size=12288,
            extra_instructions="Focus on warm tungsten rim lighting.",
        )
        out_sys, out_user, out_think, out_t, out_p, out_k, out_minp, out_rep, out_pres, out_max, out_ctx, bundle = res
        self.assertEqual(out_sys, "My custom system prompt.")
        self.assertEqual(
            out_user,
            "My custom user prompt.\n\nAdditional focus:\nFocus on warm tungsten rim lighting.",
        )
        self.assertTrue(out_think)
        self.assertEqual((out_t, out_p, out_k, out_minp, out_rep, out_pres, out_max, out_ctx), (0.55, 0.88, 32, 0.05, 1.08, 0.25, 2560, 12288))
        self.assertEqual(bundle["system_prompt"], out_sys)
        self.assertEqual(bundle["user_prompt"], out_user)
        self.assertEqual(bundle["enable_thinking"], out_think)
        self.assertEqual(bundle["temperature"], 0.55)
        self.assertEqual(bundle["max_tokens"], 2560)
        self.assertEqual(bundle["context_size"], 12288)

        # Blank fields & omitted numeric kwargs fall back to selected preset template + sampling defaults
        fb = node.build_prompts(
            model_preset="Ornith-1.5-9B",
            thinking_mode=False,
            detail_level="short",
            system_prompt="   ",
            user_prompt="",
            extra_instructions="",
        )
        fb_sys, fb_user, fb_think, fb_t, fb_p, fb_k, fb_minp, fb_rep, fb_pres, fb_max, fb_ctx, fb_bundle = fb
        exp_sys, exp_user, exp_think = vlm_prompt_templates.get_vlm_prompt_template(
            "Ornith-1.5-9B", thinking_mode=False, detail_level="short"
        )
        exp_samp = vlm_prompt_templates.get_vlm_sampling_defaults("Ornith-1.5-9B", thinking_mode=False)
        self.assertEqual(fb_sys, exp_sys)
        self.assertEqual(fb_user, exp_user)
        self.assertEqual(fb_think, exp_think)
        self.assertEqual(fb_t, exp_samp["temperature"])
        self.assertEqual(fb_p, exp_samp["top_p"])
        self.assertEqual(fb_k, exp_samp["top_k"])
        self.assertEqual(fb_minp, exp_samp["min_p"])
        self.assertEqual(fb_rep, exp_samp["repeat_penalty"])
        self.assertEqual(fb_pres, exp_samp["presence_penalty"])
        self.assertEqual(fb_max, exp_samp["max_tokens"])
        self.assertEqual(fb_ctx, exp_samp["context_size"])
        self.assertEqual(fb_bundle["presence_penalty"], 1.5)

    def test_payload_is_json_serializable_and_matches_python_helper(self):
        payload = vlm_prompt_templates.build_templates_payload()
        encoded = json.dumps(payload)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["default_model"], vlm_prompt_templates.DEFAULT_MODEL_PRESET)
        self.assertEqual(list(decoded["models"].keys()), EXPECTED_MODELS)

        for model_name in (
            "Qwen3.5-9B",
            "Inkling-2-Mini",
            "GLM-4.1V-9B-Thinking",
            "NemoChonk-Nano-95B-A7B (Mistral 5 MoE)",
            "Muse-Glimmer-1.5-30B",
        ):
            for mode_bool, mode_key in ((False, "non_thinking"), (True, "thinking")):
                for detail_level in ("short", "medium", "detailed"):
                    py_sys, py_user, _ = vlm_prompt_templates.get_vlm_prompt_template(
                        model_name, thinking_mode=mode_bool, detail_level=detail_level
                    )
                    js_sys = decoded["models"][model_name][mode_key]["system"].strip()
                    js_user = (
                        decoded["models"][model_name][mode_key]["user"].strip()
                        + "\n\n"
                        + decoded["detail_guidance"][detail_level]
                    )
                    self.assertEqual(js_sys, py_sys)
                    self.assertEqual(js_user, py_user)
                    self.assertEqual(
                        decoded["models"][model_name][mode_key]["sampling"],
                        vlm_prompt_templates.get_vlm_sampling_defaults(model_name, thinking_mode=mode_bool),
                    )

    def test_registered_in_root_init_mappings(self):
        init_spec = importlib.util.spec_from_file_location(
            "ziggart_root_init_test",
            ROOT / "__init__.py",
            submodule_search_locations=[str(ROOT)],
        )
        init_mod = importlib.util.module_from_spec(init_spec)
        sys.modules["ziggart_root_init_test"] = init_mod
        init_spec.loader.exec_module(init_mod)

        self.assertIn("ZiggartGGUFVisionPromptTemplates", init_mod.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            init_mod.NODE_DISPLAY_NAME_MAPPINGS["ZiggartGGUFVisionPromptTemplates"],
            "GGUF Vision Prompt Templates (Krea2)",
        )

    def test_h25_headless_preset_switching_updates_unmodified_defaults_and_preserves_custom_overrides(self):
        node = vlm_prompt_templates.ZiggartGGUFVisionPromptTemplates()
        it = node.INPUT_TYPES()["required"]
        default_sys = it["system_prompt"][1]["default"]
        default_user = it["user_prompt"][1]["default"]

        # Simulate headless/API execution where defaults from Qwen3.5-9B non-thinking medium remain,
        # while the user switched model_preset, thinking_mode, and detail_level.
        res = node.build_prompts(
            model_preset="Gemma-4-12B",
            thinking_mode=True,
            detail_level="detailed",
            system_prompt=default_sys,
            user_prompt=default_user,
            temperature=it["temperature"][1]["default"],
            top_p=it["top_p"][1]["default"],
            top_k=it["top_k"][1]["default"],
            min_p=it["min_p"][1]["default"],
            repeat_penalty=it["repeat_penalty"][1]["default"],
            presence_penalty=it["presence_penalty"][1]["default"],
            max_tokens=it["max_tokens"][1]["default"],
            context_size=it["context_size"][1]["default"],
        )
        out_sys, out_user, out_think, out_t, out_p, out_k, out_minp, out_rep, out_pres, out_max, out_ctx, _ = res
        exp_sys, exp_user, exp_think = vlm_prompt_templates.get_vlm_prompt_template(
            "Gemma-4-12B", thinking_mode=True, detail_level="detailed"
        )
        exp_samp = vlm_prompt_templates.get_vlm_sampling_defaults("Gemma-4-12B", thinking_mode=True)
        self.assertEqual(out_sys, exp_sys)
        self.assertEqual(out_user, exp_user)
        self.assertEqual(out_think, exp_think)
        self.assertEqual(
            (out_t, out_p, out_k, out_minp, out_rep, out_pres, out_max, out_ctx),
            (
                exp_samp["temperature"],
                exp_samp["top_p"],
                exp_samp["top_k"],
                exp_samp["min_p"],
                exp_samp["repeat_penalty"],
                exp_samp["presence_penalty"],
                exp_samp["max_tokens"],
                exp_samp["context_size"],
            ),
        )

        # Changing only detail_level on the default model updates unmodified user_prompt
        res_short = node.build_prompts(
            model_preset="Qwen3.5-9B",
            thinking_mode=False,
            detail_level="short",
            system_prompt=default_sys,
            user_prompt=default_user,
        )
        _, exp_short_user, _ = vlm_prompt_templates.get_vlm_prompt_template("Qwen3.5-9B", False, "short")
        self.assertEqual(res_short[1], exp_short_user)

        # Customizing even a single sampling parameter prevents preset sampling overwrite
        res_custom_num = node.build_prompts(
            model_preset="Gemma-4-12B",
            thinking_mode=True,
            detail_level="medium",
            system_prompt=default_sys,
            user_prompt=default_user,
            temperature=0.42,
            top_p=it["top_p"][1]["default"],
            top_k=it["top_k"][1]["default"],
            min_p=it["min_p"][1]["default"],
            repeat_penalty=it["repeat_penalty"][1]["default"],
            presence_penalty=it["presence_penalty"][1]["default"],
            max_tokens=it["max_tokens"][1]["default"],
            context_size=it["context_size"][1]["default"],
        )
        self.assertAlmostEqual(res_custom_num[3], 0.42)
        self.assertAlmostEqual(res_custom_num[4], it["top_p"][1]["default"])

    def test_muse_glimmer_reasoning_strength_header_synced_with_effort(self):
        node = vlm_prompt_templates.ZiggartGGUFVisionPromptTemplates()
        for effort, expected_header, expected_thinking in (
            ("medium", "Reasoning strength: medium", True),
            ("xhigh", "Reasoning strength: xhigh", True),
            ("max", "Reasoning strength: xhigh", True),
            ("off", "Reasoning strength: low", False),
        ):
            res = node.build_prompts(
                model_preset="Muse-Glimmer-1.5-30B",
                thinking_mode=True,
                detail_level="medium",
                system_prompt="",
                user_prompt="",
                reasoning_effort=effort,
            )
            out_sys = res[0]
            out_thinking = res[2]
            out_bundle = res[-1]
            self.assertTrue(out_sys.startswith(expected_header), f"{effort}: {out_sys[:60]!r}")
            self.assertEqual(out_thinking, expected_thinking)
            self.assertEqual(out_bundle["reasoning_effort"], effort)

    def test_audited_official_sampling_and_reasoning_effort_max_tokens_floor(self):
        node = vlm_prompt_templates.ZiggartGGUFVisionPromptTemplates()

        # Official sampling alignment checks across audited families
        glm53_off = vlm_prompt_templates.get_vlm_sampling_defaults("GLM-5.3-Flash (321B-A18B)", False)
        glm53_on = vlm_prompt_templates.get_vlm_sampling_defaults("GLM-5.3-Flash (321B-A18B)", True)
        self.assertEqual((glm53_off["temperature"], glm53_off["top_p"], glm53_off["top_k"], glm53_off["repeat_penalty"]), (0.7, 0.95, 0, 1.0))
        self.assertEqual((glm53_on["temperature"], glm53_on["top_p"], glm53_on["top_k"], glm53_on["repeat_penalty"]), (1.0, 0.95, 0, 1.0))

        ink_s_off = vlm_prompt_templates.get_vlm_sampling_defaults("Inkling-2-Small", False)
        ink_s_on = vlm_prompt_templates.get_vlm_sampling_defaults("Inkling-2-Small", True)
        self.assertEqual((ink_s_off["temperature"], ink_s_off["top_p"], ink_s_off["top_k"]), (1.0, 1.0, 0))
        self.assertEqual((ink_s_on["temperature"], ink_s_on["top_p"], ink_s_on["top_k"]), (1.0, 1.0, 0))

        nemo_off = vlm_prompt_templates.get_vlm_sampling_defaults("Nemotron-3.5-Super-VL (120B-A12B)", False)
        nemo_on = vlm_prompt_templates.get_vlm_sampling_defaults("Nemotron-3.5-Super-VL (120B-A12B)", True)
        self.assertEqual((nemo_off["temperature"], nemo_off["top_p"], nemo_off["top_k"]), (0.6, 0.95, 0))
        self.assertEqual((nemo_on["temperature"], nemo_on["top_p"], nemo_on["top_k"]), (1.0, 0.95, 0))

        ds41_on = vlm_prompt_templates.get_vlm_sampling_defaults("DeepSeek-V4.1-Flash (Text-Only MoE)", True)
        self.assertEqual((ds41_on["temperature"], ds41_on["top_p"], ds41_on["top_k"]), (1.0, 1.0, 0))

        g4_12b_on = vlm_prompt_templates.get_vlm_sampling_defaults("Gemma-4-12B", True)
        self.assertEqual(g4_12b_on["repeat_penalty"], 1.0)

        # Muse-Glimmer-1.5 & NemoChonk-Nano have >=2048 max_tokens even in low-effort mode
        # and Muse-Glimmer avoids leaking channel plumbing words like 'to=self' or 'user channel'
        mg_off = vlm_prompt_templates.get_vlm_sampling_defaults("Muse-Glimmer-1.5-30B", False)
        nc_off = vlm_prompt_templates.get_vlm_sampling_defaults("NemoChonk-Nano-95B-A7B (Mistral 5 MoE)", False)
        self.assertGreaterEqual(mg_off["max_tokens"], 2048)
        self.assertGreaterEqual(nc_off["max_tokens"], 2048)
        for mode in (False, True):
            mg_sys, mg_user, _ = vlm_prompt_templates.get_vlm_prompt_template("Muse-Glimmer-1.5-30B", mode)
            self.assertNotIn("to=self", mg_sys.lower())
            self.assertNotIn("user channel", mg_sys.lower())
            self.assertNotIn("user channel", mg_user.lower())

        # Raising reasoning_effort='high' while thinking_mode=False auto-raises preset max_tokens to >=4096
        mg_res = node.build_prompts(
            model_preset="Muse-Glimmer-1.5-30B",
            thinking_mode=False,
            detail_level="detailed",
            system_prompt="",
            user_prompt="",
            reasoning_effort="high",
        )
        self.assertTrue(mg_res[0].startswith("Reasoning strength: high"))
        self.assertGreaterEqual(mg_res[9], 4096)
        self.assertGreaterEqual(mg_res[-1]["max_tokens"], 4096)

        # Inkling-2-Mini/Small sync Thinking effort level with reasoning_effort
        ink_res = node.build_prompts(
            model_preset="Inkling-2-Small",
            thinking_mode=False,
            detail_level="medium",
            system_prompt="",
            user_prompt="",
            reasoning_effort="high",
        )
        self.assertTrue(ink_res[0].startswith("Thinking effort level: high"))
        self.assertGreaterEqual(ink_res[9], 4096)


if __name__ == "__main__":
    unittest.main()
