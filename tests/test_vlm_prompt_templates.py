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
    "Qwen3-VL (8B / 32B)",
    "Ornith-1.5-9B",
    "Gemma-4-E4B",
    "Gemma-4-12B",
    "Gemma-4-26B-A4B",
    "Gemma-4-31B",
    "GLM-4.6V-Flash (9B)",
    "GLM-4.1V-9B-Thinking",
    "Inkling-2-Mini",
    "JoyCaption Beta One",
    "InternVL3.5 (4B / 8B)",
    "MiniCPM-V 4.5 (8B)",
    "Ministral-3 (3B / 8B)",
    "Pixtral-12B",
    "MiMo-VL-7B",
    "Generic VLM (Universal Fallback)",
]


class VLMPromptTemplatesTests(unittest.TestCase):
    def test_all_expected_models_present_in_catalog_and_input_types(self):
        self.assertEqual(len(EXPECTED_MODELS), 19)
        catalog_keys = list(vlm_prompt_templates.VLM_PROMPT_TEMPLATES.keys())
        self.assertEqual(catalog_keys, EXPECTED_MODELS)

        input_types = vlm_prompt_templates.ZiggartGGUFVisionPromptTemplates.INPUT_TYPES()
        dropdown_choices = input_types["required"]["model_preset"][0]
        self.assertEqual(dropdown_choices, EXPECTED_MODELS)
        self.assertEqual(
            vlm_prompt_templates.ZiggartGGUFVisionPromptTemplates.RETURN_TYPES,
            ("STRING", "STRING", "BOOLEAN"),
        )
        self.assertEqual(
            vlm_prompt_templates.ZiggartGGUFVisionPromptTemplates.RETURN_NAMES,
            ("system_prompt", "user_prompt", "enable_thinking"),
        )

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
        for non_native in ("JoyCaption Beta One", "MiniCPM-V 4.5 (8B)", "Pixtral-12B"):
            th_sys, th_user, th_flag = vlm_prompt_templates.get_vlm_prompt_template(
                non_native, thinking_mode=True
            )
            self.assertFalse(th_flag)
            self.assertIn("<think>", th_sys)
            self.assertIn("<think>", th_user)

    def test_node_preserves_manual_edits_falls_back_when_blank_and_appends_extra(self):
        node = vlm_prompt_templates.ZiggartGGUFVisionPromptTemplates()

        # Preserves custom edits
        out_sys, out_user, out_think = node.build_prompts(
            model_preset="Gemma-4-12B",
            thinking_mode=True,
            detail_level="detailed",
            system_prompt="My custom system prompt.",
            user_prompt="My custom user prompt.",
            extra_instructions="Focus on warm tungsten rim lighting.",
        )
        self.assertEqual(out_sys, "My custom system prompt.")
        self.assertEqual(
            out_user,
            "My custom user prompt.\n\nAdditional focus:\nFocus on warm tungsten rim lighting.",
        )
        self.assertTrue(out_think)

        # Blank fields fall back to selected preset template
        fb_sys, fb_user, fb_think = node.build_prompts(
            model_preset="Ornith-1.5-9B",
            thinking_mode=False,
            detail_level="short",
            system_prompt="   ",
            user_prompt="",
            extra_instructions="",
        )
        exp_sys, exp_user, exp_think = vlm_prompt_templates.get_vlm_prompt_template(
            "Ornith-1.5-9B", thinking_mode=False, detail_level="short"
        )
        self.assertEqual(fb_sys, exp_sys)
        self.assertEqual(fb_user, exp_user)
        self.assertEqual(fb_think, exp_think)

    def test_payload_is_json_serializable_and_matches_python_helper(self):
        payload = vlm_prompt_templates.build_templates_payload()
        encoded = json.dumps(payload)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["default_model"], vlm_prompt_templates.DEFAULT_MODEL_PRESET)
        self.assertEqual(list(decoded["models"].keys()), EXPECTED_MODELS)

        for model_name in ("Qwen3.5-9B", "Inkling-2-Mini", "GLM-4.1V-9B-Thinking"):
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


if __name__ == "__main__":
    unittest.main()
