from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "ziggart_nodes_wildcard_test"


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
krea2_compiler = load_module("krea2_compiler", "krea2_compiler.py")
wildcard_nodes = load_module("wildcard_nodes", "wildcard_nodes.py")
three_d_nodes = load_module("three_d_nodes", "three_d_nodes.py")
attention_nodes = load_module("attention_nodes", "attention_nodes.py")
vlm_prompt_templates = load_module("vlm_prompt_templates", "vlm_prompt_templates.py")


class WildcardEngineTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.wc_root = Path(self.temp_dir.name)

        # Create 3-level nested Ziggart.yaml
        yaml_content = (
            "Ziggart:\n"
            "  scenes:\n"
            "    all:\n"
            '      - "Scene of __Collection/Themes/01-TestTheme/Character__ wearing __Collection/Themes/01-TestTheme/Outfit__"\n'
            "    female_all:\n"
            '      - "Female portrait of __Collection/Characters/Female/Heroines__"\n'
        )
        (self.wc_root / "Ziggart.yaml").write_text(yaml_content, encoding="utf-8")

        # Create root .txt file
        (self.wc_root / "style-full-v2.txt").write_text(
            "# comment line\ncinematic anime cel shading\nultra detailed oil painting\n",
            encoding="utf-8",
        )

        # Create Collection pillar folders and Theme folder with Character-Outfits.json
        char_dir = self.wc_root / "Collection" / "Characters" / "Female"
        char_dir.mkdir(parents=True, exist_ok=True)
        (char_dir / "Heroines.txt").write_text("Zia of the Incas\n", encoding="utf-8")

        outfit_dir = self.wc_root / "Collection" / "Outfits" / "Female"
        outfit_dir.mkdir(parents=True, exist_ok=True)
        (outfit_dir / "Armor.txt").write_text("golden Valkyrie plate\n", encoding="utf-8")

        theme_dir = self.wc_root / "Collection" / "Themes" / "01-TestTheme"
        theme_dir.mkdir(parents=True, exist_ok=True)
        (theme_dir / "Character.txt").write_text("Esteban the Sun Child\n", encoding="utf-8")
        (theme_dir / "Outfit.txt").write_text("saffron tunic and sun medallion\n", encoding="utf-8")
        (theme_dir / "PoseAction.txt").write_text("holding a golden telescope\n", encoding="utf-8")
        (theme_dir / "Environment.txt").write_text("ancient golden temple of Mu\n", encoding="utf-8")
        (theme_dir / "Style.txt").write_text("1980s Franco-Japanese anime masterpiece\n", encoding="utf-8")
        (theme_dir / "ALL.txt").write_text(
            "__Collection/Themes/01-TestTheme/Character__, __Collection/Themes/01-TestTheme/Outfit__\n",
            encoding="utf-8",
        )
        (theme_dir / "Character-Outfits.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "theme": "01-TestTheme",
                    "characters": [
                        {
                            "id": "esteban",
                            "description": "ESTEBAN (Child of the Sun)",
                            "gender": "Male",
                            "canonical_outfits": ["a saffron-yellow tunic with golden sun medallion"],
                        },
                        {
                            "id": "zia",
                            "description": "ZIA (Inca Heir)",
                            "gender": "Female",
                            "canonical_outfits": ["a white Inca tunic with turquoise sash"],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_three_level_yaml_indexing_and_recursive_resolution(self):
        offsets = wildcard_nodes.index_yaml_byte_offsets(str(self.wc_root / "Ziggart.yaml"))
        self.assertIn("ziggart/scenes/all", offsets)
        self.assertIn("ziggart/scenes/female_all", offsets)

        with mock.patch.object(
            wildcard_nodes, "discover_default_wildcard_dirs", return_value=[str(self.wc_root)]
        ):
            wildcard_nodes.WILDCARD_INDEX.ensure_loaded(force_refresh=True)
            resolved = wildcard_nodes.process_wildcards("__Ziggart/scenes/all__", seed=42)
            self.assertEqual(
                resolved,
                "Scene of Esteban the Sun Child wearing saffron tunic and sun medallion",
            )

    def test_choices_quantifiers_and_multi_select_syntax(self):
        with mock.patch.object(
            wildcard_nodes, "discover_default_wildcard_dirs", return_value=[str(self.wc_root)]
        ):
            wildcard_nodes.WILDCARD_INDEX.ensure_loaded(force_refresh=True)
            res = wildcard_nodes.process_wildcards(
                "# ignored comment\n{100.0::golden|0.0::silver} armor, {2$$ and $$red|blue}",
                seed=7,
            )
            self.assertIn("golden armor", res)
            self.assertTrue("red and blue" in res or "blue and red" in res)

    def test_way_a_all_in_one_and_way_c_scene_builder(self):
        with mock.patch.object(
            wildcard_nodes, "discover_default_wildcard_dirs", return_value=[str(self.wc_root)]
        ):
            wildcard_nodes.WILDCARD_INDEX.ensure_loaded(force_refresh=True)

            all_in_one = wildcard_nodes.ZiggartWildcardProcessorAllInOne()
            proc, pop, recipe = all_in_one.process_all_in_one(
                wildcard_text="masterpiece",
                populated_text="",
                mode="populate",
                seed=12,
                combine_selected_pillars=True,
                select_macro_yaml_theme="__ziggart/scenes/female_all__",
                select_outfit_pose="__Collection/Outfits/Female/Armor__",
                select_mixed_other="__style-full-v2__",
            )
            self.assertIn("Zia of the Incas", proc)
            self.assertIn("golden Valkyrie plate", proc)
            self.assertIn("__ziggart/scenes/female_all__", recipe)

            builder = wildcard_nodes.ZiggartCollectionSceneBuilder()
            built_prompt, built_template = builder.build_scene(
                custom_prefix="epic shot",
                select_character_anatomy="__Collection/Characters/Female/Heroines__",
                select_outfit_pose="__Collection/Outfits/Female/Armor__",
                custom_suffix="8k",
                seed=12,
            )
            self.assertEqual(
                built_prompt,
                "epic shot, Zia of the Incas, golden Valkyrie plate, 8k",
            )

    def test_canonical_theme_resolver_duo_locks_authentic_outfits(self):
        with mock.patch.object(
            wildcard_nodes, "discover_default_wildcard_dirs", return_value=[str(self.wc_root)]
        ):
            wildcard_nodes.WILDCARD_INDEX.ensure_loaded(force_refresh=True)
            resolver = wildcard_nodes.ZiggartCanonicalThemeResolver()
            scene, c1, c2, c3, meta_json = resolver.resolve_theme(
                theme_selection="01-TestTheme",
                cast_mode="Duo (Female + Male)",
                include_pose_action=True,
                include_environment=True,
                include_style=True,
                seed=99,
            )
            self.assertIn("ZIA (Inca Heir), wearing a white Inca tunic with turquoise sash", c1)
            self.assertIn("ESTEBAN (Child of the Sun), wearing a saffron-yellow tunic", c2)
            self.assertEqual(c3, "")
            self.assertIn("ancient golden temple of Mu", scene)
            meta = json.loads(meta_json)
            self.assertEqual(meta["theme"], "01-TestTheme")

    @mock.patch.object(wildcard_nodes, "_resolve_gguf", return_value="dummy.gguf")
    def test_wildcard_vlm_enhancer(self, mock_resolve):
        class FakeMgr:
            def load(self, config, unload_comfy_models=True):
                pass

            def chat(self, messages, **kwargs):
                return "Harmonized natural prose scene of Zia of the Incas in golden lighting."

            def unload(self):
                pass

        with mock.patch.object(
            wildcard_nodes, "discover_default_wildcard_dirs", return_value=[str(self.wc_root)]
        ), mock.patch.object(wildcard_nodes, "MODEL_MANAGER", FakeMgr()):
            wildcard_nodes.WILDCARD_INDEX.ensure_loaded(force_refresh=True)
            enhancer = wildcard_nodes.ZiggartWildcardVLMEnhancer()
            harmonized, raw = enhancer.harmonize(
                wildcard_or_populated_text="__ziggart/scenes/female_all__",
                model="model.gguf",
                mmproj="mmproj.gguf",
                seed=1,
            )
            self.assertEqual(raw, "Female portrait of Zia of the Incas")
            self.assertIn("Harmonized natural prose", harmonized)

    def test_recipe_saver_writes_png_metadata_and_json_sidecar(self):
        saver = wildcard_nodes.ZiggartWildcardRecipeSaver()
        img = torch.ones((1, 64, 64, 3), dtype=torch.float32) * 0.8
        base_img = torch.zeros((1, 64, 64, 3), dtype=torch.float32)

        out_dir = self.wc_root / "saved_outputs"
        with mock.patch.object(wildcard_nodes, "get_comfy_output_dir", return_value=self.wc_root.resolve()):
            grid, summary, paths_json = saver.save_recipe(
                image=img,
                filename_prefix="TestRun/Img",
                wildcard_template="__Ziggart/scenes/all__",
                populated_text="Esteban in golden temple",
                seed=777,
                save_json_sidecar=True,
                build_comparison_grid=True,
                base_image=base_img,
                detailer_or_vlm_notes="eyes refined at 768px",
                output_dir_override=str(out_dir),
            )
        # Side-by-side grid doubles width: 64 -> 128
        self.assertEqual(grid.shape, (1, 64, 128, 3))
        saved_paths = json.loads(paths_json)
        self.assertEqual(len(saved_paths), 2)
        png_path = Path(saved_paths[0])
        self.assertTrue(png_path.is_file())
        with Image.open(png_path) as loaded_png:
            self.assertEqual(loaded_png.text.get("ziggart_wildcard_template"), "__Ziggart/scenes/all__")
            self.assertEqual(loaded_png.text.get("ziggart_seed"), "777")

    def test_filesystem_globs_multi_root_yaml_and_jff_folder(self):
        # 1. Create unindexed deep formats-wild glob structure
        luis_dir = self.wc_root / "Collection" / "formats-wild" / "Formats" / "luisroyo" / "Templates"
        luis_dir.mkdir(parents=True, exist_ok=True)
        (luis_dir / "Female-action-environment.txt").write_text(
            "Dark gothic painting by Luis Royo, __Collection/Characters/Female/Heroines__\n",
            encoding="utf-8",
        )
        (luis_dir / "Female-classic-style.txt").write_text(
            "Brooding oil painting by Luis Royo, __Collection/Characters/Female/Heroines__\n",
            encoding="utf-8",
        )

        # 2. Create additional root YAML (like krea2-grok.yaml) and jff/ folder
        krea_yaml = self.wc_root / "krea2-grok.yaml"
        krea_yaml.write_text(
            'krea2-grok:\n  wallpaper:\n    - "Photorealistic shot wearing ___jff/vetements-grok__ and { __Jff/lingerie outfits | silk dress }"\n',
            encoding="utf-8",
        )
        jff_dir = self.wc_root / "jff"
        (jff_dir / "animals").mkdir(parents=True, exist_ok=True)
        (jff_dir / "vetements-grok.txt").write_text("silver latex monokini\n", encoding="utf-8")
        (jff_dir / "lingerie_outfits.txt").write_text("black lace corset\n", encoding="utf-8")
        (jff_dir / "animals" / "cats.txt").write_text("persian cat\n", encoding="utf-8")

        with mock.patch.object(
            wildcard_nodes, "discover_default_wildcard_dirs", return_value=[str(self.wc_root)]
        ):
            wildcard_nodes.WILDCARD_INDEX.ensure_loaded(force_refresh=True)

            # Test `*` filesystem glob on unindexed Collection/formats-wild
            glob_out = wildcard_nodes.process_wildcards(
                "__Collection/formats-wild/Formats/luisroyo/Templates/Female-*__", seed=1
            )
            self.assertIn("Luis Royo", glob_out)
            self.assertIn("Zia of the Incas", glob_out)
            self.assertNotIn("__", glob_out)

            # Test krea2-grok.yaml with 3-underscore token and unclosed choice wildcard
            krea_out = wildcard_nodes.process_wildcards("__krea2-grok/wallpaper__", seed=2)
            self.assertIn("silver latex monokini", krea_out)
            self.assertNotIn("__", krea_out)

            # Test jff/ relative glob `__animals/*__`
            jff_glob_out = wildcard_nodes.process_wildcards("__animals/*__", seed=1)
            self.assertEqual(jff_glob_out, "persian cat")

    def test_c6_custom_wildcards_dir_isolated_from_singleton(self):
        with tempfile.TemporaryDirectory() as custom_dir:
            (Path(custom_dir) / "custom_only.txt").write_text("azure phoenix\n", encoding="utf-8")
            with (
                mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": custom_dir}),
                mock.patch.object(
                    wildcard_nodes, "discover_default_wildcard_dirs", return_value=[str(self.wc_root)]
                ),
            ):
                wildcard_nodes.WILDCARD_INDEX.ensure_loaded(force_refresh=True)
                out = wildcard_nodes.process_wildcards("__custom_only__", seed=1, extra_dir=custom_dir)
                self.assertEqual(out, "azure phoenix")
                # Default singleton must not be clobbered by custom_dir
                import random
                self.assertIsNone(wildcard_nodes.WILDCARD_INDEX.resolve_key_options("custom_only", random.Random(1)))
                self.assertEqual(
                    wildcard_nodes.process_wildcards("__Ziggart/scenes/all__", seed=42),
                    "Scene of Esteban the Sun Child wearing saffron tunic and sun medallion",
                )
                # Already-initialized index must not re-call ensure_loaded inside resolve_key_options
                custom_idx = wildcard_nodes._get_wildcard_index(custom_dir)
                with mock.patch.object(custom_idx, "ensure_loaded") as m_load:
                    opts = custom_idx.resolve_key_options("custom_only", random.Random(1), extra_dir=custom_dir)
                    self.assertEqual(opts, ["azure phoenix"])
                    m_load.assert_not_called()

    def test_h20_lora_colon_slots_exact_boundary_and_dedup(self):
        cleaned, loras = wildcard_nodes.extract_and_strip_loras(
            "heroine <lora:my_style::0.65> <lora:other:0.8:0.4>"
        )
        self.assertEqual(cleaned, "heroine")
        self.assertEqual(loras, [("my_style", 1.0, 0.65), ("other", 0.8, 0.4)])

        loaded_calls: list[tuple[str, float, float]] = []

        class FakeLoraLoader:
            def load_lora(self, model, clip, name, mw, cw):
                loaded_calls.append((name, mw, cw))
                return (model, clip)

        class FakeCLIPTextEncode:
            def encode(self, clip, text):
                return ([[torch.zeros((1, 4, 8)), {}]],)

        fake_comfy_nodes = types.SimpleNamespace(
            LoraLoader=FakeLoraLoader,
            CLIPTextEncode=FakeCLIPTextEncode,
        )
        fake_folder_paths = types.SimpleNamespace(
            get_filename_list=lambda kind: ["evil_foo.safetensors", "sub/foo.safetensors", "foo.safetensors"]
        )

        with (
            mock.patch.object(wildcard_nodes, "comfy_nodes", fake_comfy_nodes),
            mock.patch.object(wildcard_nodes, "folder_paths", fake_folder_paths),
        ):
            enc = wildcard_nodes.ZiggartWildcardEncode()
            _, _, _, out_txt = enc.encode(
                model=object(),
                clip=object(),
                wildcard_text="heroine <lora:foo:0.7:0.5>",
                populated_text="",
                mode="populate",
                select_to_add_lora="foo.safetensors",
                seed=1,
            )
            self.assertEqual(out_txt, "heroine")
            # Exact match preferred over sub/foo, evil_foo rejected, select_to_add_lora deduplicated
            self.assertEqual(loaded_calls, [("foo.safetensors", 0.7, 0.5)])

            loaded_calls.clear()
            enc.encode(
                model=object(),
                clip=object(),
                wildcard_text="heroine <lora:evil_only_miss:0.5>",
                populated_text="",
                mode="populate",
                seed=1,
            )
            self.assertEqual(loaded_calls, [])

            loaded_calls.clear()
            enc.encode(
                model=object(),
                clip=object(),
                wildcard_text="heroine <lora:bar:0.5>",
                populated_text="",
                mode="populate",
                seed=1,
            )
            self.assertEqual(loaded_calls, [])

    def test_h22_character_unit_expands_char_desc_and_validates_any_gender(self):
        theme_any = self.wc_root / "Collection" / "Themes" / "02-AnyGender"
        theme_any.mkdir(parents=True, exist_ok=True)
        (theme_any / "Character.txt").write_text("Mysterious {queen|warrior woman} of __Collection/Characters/Female/Heroines__\n", encoding="utf-8")
        (theme_any / "Outfit.txt").write_text("emerald silk cloak\n", encoding="utf-8")
        anat_f = self.wc_root / "Collection" / "Anatomy" / "Female"
        anat_f.mkdir(parents=True, exist_ok=True)
        (anat_f / "Eyes-Shape.txt").write_text("bright almond eyes\n", encoding="utf-8")

        with mock.patch.object(
            wildcard_nodes, "discover_default_wildcard_dirs", return_value=[str(self.wc_root)]
        ):
            wildcard_nodes.WILDCARD_INDEX.ensure_loaded(force_refresh=True)
            ctx_node = wildcard_nodes.ZiggartThemeUniverseContext()
            ctx, _, _, _ = ctx_node.build_context(
                source_mode="Theme (Collection/Themes)",
                theme_selection="02-AnyGender",
                seed=5,
            )
            slot, _, _ = wildcard_nodes._resolve_character_unit(
                slot_role="Primary",
                context=ctx,
                character_source="From Context (Theme / Universe)",
                gender_filter="Auto / Any",
                character_wildcard=wildcard_nodes.FROM_CONTEXT_OPTION,
                custom_character_text="",
                outfit_link_mode="Canonical (1:1 Strict Character Outfit)",
                outfit_wildcard=wildcard_nodes.FROM_CONTEXT_OPTION,
                custom_outfit_text="",
                enable_anatomy=True,
                auto_filter_anatomy_by_outfit=True,
                anatomy_wildcard=wildcard_nodes.RANDOM_POOL_OPTION,
                custom_anatomy_text="",
                individual_action_wildcard=wildcard_nodes.NONE_OPTION,
                custom_action_text="",
                seed=5,
            )
            self.assertNotIn("__", slot.character_desc)
            self.assertNotIn("{", slot.character_desc)
            self.assertIn("Zia of the Incas", slot.character_desc)
            self.assertEqual(slot.gender, "Female")
            self.assertIn("bright almond eyes", slot.anatomy_desc)

    def test_m23_yaml_quoted_keys_continuation_and_inline_list(self):
        yaml_p = self.wc_root / "quoted_test.yaml"
        yaml_p.write_text(
            '"quoted group":\n'
            "  sub_list:\n"
            '    - "first line,\n'
            '      note: deeply indented continuation"\n'
            '    - "second item"\n'
            '  inline_pool: ["red, crimson", \'blue, azure\', gold]\n',
            encoding="utf-8",
        )
        offsets = wildcard_nodes.index_yaml_byte_offsets(str(yaml_p))
        self.assertIn("quoted group/sub_list", offsets)
        self.assertIn("quoted group/inline_pool", offsets)

        s0, s1 = offsets["quoted group/sub_list"]
        sub_items = wildcard_nodes.read_yaml_slice_items(str(yaml_p), s0, s1)
        self.assertEqual(len(sub_items), 2)
        self.assertIn("second item", sub_items)

        i0, i1 = offsets["quoted group/inline_pool"]
        inline_items = wildcard_nodes.read_yaml_slice_items(str(yaml_p), i0, i1)
        self.assertEqual(inline_items, ["red, crimson", "blue, azure", "gold"])

    def test_m26_canonical_theme_resolver_bom_clean_outfit_preposition_and_expansion(self):
        theme_dir = self.wc_root / "Collection" / "Themes" / "03-BomTheme"
        theme_dir.mkdir(parents=True, exist_ok=True)
        (theme_dir / "Environment.txt").write_text("in the sunlit courtyard\n", encoding="utf-8")
        (theme_dir / "PoseAction.txt").write_text("standing ready\n", encoding="utf-8")
        (theme_dir / "Style.txt").write_text("anime cel style\n", encoding="utf-8")
        payload = json.dumps(
            {
                "characters": [
                    {
                        "id": "zia",
                        "description": "{Zia|Princess Zia} of Mu",
                        "gender": "Female",
                        "canonical_outfits": ["wearing a white tunic"],
                    }
                ]
            }
        )
        (theme_dir / "Character-Outfits.json").write_bytes(b"\xef\xbb\xbf" + payload.encode("utf-8"))

        with mock.patch.object(
            wildcard_nodes, "discover_default_wildcard_dirs", return_value=[str(self.wc_root)]
        ):
            wildcard_nodes.WILDCARD_INDEX.ensure_loaded(force_refresh=True)
            resolver = wildcard_nodes.ZiggartCanonicalThemeResolver()
            scene, c1, _, _, _ = resolver.resolve_theme(
                theme_selection="03-BomTheme",
                cast_mode="Single (Female)",
                seed=7,
            )
            self.assertNotIn("{", c1)
            self.assertNotIn("wearing wearing", c1)
            self.assertNotIn("in in ", scene)

    def test_m27_vlm_enhancer_text_only_empty_batch_and_recipe_saver_1ch_nan(self):
        captured_messages: list[Any] = []
        captured_configs: list[Any] = []

        class FakeMgr:
            def load(self, config, unload_comfy_models=True):
                captured_configs.append(config)

            def chat(self, messages, **kwargs):
                captured_messages.append(messages)
                return "Harmonized text."

            def unload(self):
                pass

        it = wildcard_nodes.ZiggartWildcardVLMEnhancer.INPUT_TYPES()
        self.assertIn(wildcard_nodes.NO_MMPROJ_TEXT_ONLY, it["required"]["mmproj"][0])

        with (
            mock.patch.object(wildcard_nodes, "discover_default_wildcard_dirs", return_value=[str(self.wc_root)]),
            mock.patch.object(wildcard_nodes, "find_llama_server_binary", return_value="/fake/llama-server"),
            mock.patch.object(wildcard_nodes, "_resolve_gguf", side_effect=["dummy.gguf", ""]),
            mock.patch.object(wildcard_nodes, "MODEL_MANAGER", FakeMgr()),
        ):
            wildcard_nodes.WILDCARD_INDEX.ensure_loaded(force_refresh=True)
            enhancer = wildcard_nodes.ZiggartWildcardVLMEnhancer()
            empty_batch = torch.zeros((0, 32, 32, 3), dtype=torch.float32)
            out_h, _ = enhancer.harmonize(
                wildcard_or_populated_text="brave hero",
                model="model.gguf",
                mmproj=wildcard_nodes.NO_MMPROJ_TEXT_ONLY,
                reference_image=empty_batch,
                seed=1,
            )
            self.assertEqual(out_h, "Harmonized text.")
            self.assertEqual(captured_configs[0].backend, "auto")
            self.assertIsInstance(captured_messages[0][1]["content"], str)

        with (
            mock.patch.object(wildcard_nodes, "discover_default_wildcard_dirs", return_value=[str(self.wc_root)]),
            mock.patch.object(wildcard_nodes, "find_llama_server_binary", return_value=""),
            mock.patch.object(wildcard_nodes, "_resolve_gguf", side_effect=["dummy.gguf", ""]),
            mock.patch.object(wildcard_nodes, "MODEL_MANAGER", FakeMgr()),
        ):
            enhancer = wildcard_nodes.ZiggartWildcardVLMEnhancer()
            enhancer.harmonize(
                wildcard_or_populated_text="brave hero",
                model="model.gguf",
                mmproj=wildcard_nodes.NO_MMPROJ_TEXT_ONLY,
                reference_image=empty_batch,
                seed=1,
            )
            self.assertEqual(captured_configs[1].backend, "in_process_gguf")

        saver = wildcard_nodes.ZiggartWildcardRecipeSaver()
        img_1ch_nan = torch.full((1, 32, 32, 1), float("nan"), dtype=torch.float32)
        out_dir = self.wc_root / "saved_1ch"
        with mock.patch.object(wildcard_nodes, "get_comfy_output_dir", return_value=self.wc_root.resolve()):
            grid, _, paths_json = saver.save_recipe(
                image=img_1ch_nan,
                filename_prefix="Test1Ch/Img",
                output_dir_override=str(out_dir),
            )
        self.assertEqual(grid.shape, (1, 32, 32, 1))
        self.assertTrue(Path(json.loads(paths_json)[0]).is_file())

    def test_l7_standalone_quantifier_fixed_mode_is_changed_cache_mtime_and_realpath(self):
        with mock.patch.object(
            wildcard_nodes, "discover_default_wildcard_dirs", return_value=[str(self.wc_root)]
        ):
            wildcard_nodes.WILDCARD_INDEX.ensure_loaded(force_refresh=True)
            q_out = wildcard_nodes.process_wildcards("style: 2#__style-full-v2__", seed=3)
            self.assertNotIn("|", q_out)
            self.assertIn(", ", q_out)

            proc = wildcard_nodes.ZiggartWildcardProcessor()
            fixed_res, fixed_pop = proc.process_text(
                wildcard_text="__style-full-v2__",
                populated_text="verbatim {a|b} __style-full-v2__",
                mode="fixed",
                seed=1,
            )
            self.assertEqual(fixed_res, "verbatim {a|b} __style-full-v2__")
            self.assertEqual(fixed_pop, "verbatim {a|b} __style-full-v2__")

            import math
            self.assertTrue(math.isnan(proc.IS_CHANGED(refresh_index=True)))
            self.assertEqual(proc.IS_CHANGED(refresh_index=False), False)

            # _options_cache invalidates when file changes on disk
            dyn_file = self.wc_root / "dyn_cache.txt"
            dyn_file.write_text("alpha_v1\n", encoding="utf-8")
            self.assertEqual(wildcard_nodes.process_wildcards("__dyn_cache__", seed=1), "alpha_v1")
            dyn_file.write_text("alpha_v2_updated\n", encoding="utf-8")
            self.assertEqual(wildcard_nodes.process_wildcards("__dyn_cache__", seed=1), "alpha_v2_updated")

        # _is_path_within_dir uses realpath
        base = self.wc_root / "base"
        outside = self.wc_root / "outside"
        base.mkdir()
        outside.mkdir()
        self.assertTrue(wildcard_nodes._is_path_within_dir(base, base / "child.txt"))
        self.assertFalse(wildcard_nodes._is_path_within_dir(base, outside / "secret.txt"))

    def test_h21_m34_l7_on_prompt_handler_and_http_json_400(self):
        import asyncio

        registered_routes: dict[str, Any] = {}
        on_prompt_handlers: list[Any] = []

        class FakeRoutes:
            def get(self, path):
                def _dec(fn):
                    registered_routes[("GET", path)] = fn
                    return fn
                return _dec

            def post(self, path):
                def _dec(fn):
                    registered_routes[("POST", path)] = fn
                    return fn
                return _dec

        fake_instance = types.SimpleNamespace(
            routes=FakeRoutes(),
            add_on_prompt_handler=lambda fn: on_prompt_handlers.append(fn),
            send_sync=lambda *a, **kw: None,
        )
        fake_server = types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=fake_instance))

        class FakeResponse:
            def __init__(self, data, status=200):
                self.data = data
                self.status = status

        fake_aiohttp = types.SimpleNamespace(
            web=types.SimpleNamespace(json_response=lambda data, status=200: FakeResponse(data, status=status))
        )

        saved_mods = {k: sys.modules.get(k) for k in ("server", "aiohttp")}
        sys.modules["server"] = fake_server
        sys.modules["aiohttp"] = fake_aiohttp
        try:
            wn_srv = load_module("wildcard_nodes_srv_test", "wildcard_nodes.py")
        finally:
            for k, v in saved_mods.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
            sys.modules.pop(f"{PACKAGE}.wildcard_nodes_srv_test", None)

        self.assertEqual(len(on_prompt_handlers), 1)
        handler = on_prompt_handlers[0]

        with mock.patch.object(
            wn_srv, "discover_default_wildcard_dirs", return_value=[str(self.wc_root)]
        ):
            wn_srv.WILDCARD_INDEX.ensure_loaded(force_refresh=True)

            # 1. Consumed input as a link (list) -> skip pre-population
            payload_linked = {
                "prompt": {
                    "1": {
                        "class_type": "ZiggartWildcardProcessor",
                        "inputs": {
                            "wildcard_text": "",
                            "populated_text": "",
                            "mode": "populate",
                            "seed": 1,
                            "select_to_add_wildcard": ["9", 0],
                        },
                    }
                }
            }
            handler(payload_linked)
            self.assertEqual(payload_linked["prompt"]["1"]["inputs"]["populated_text"], "")

            # 2. ZiggartWildcardEncode with linked model/clip + 64-bit string seed + refresh_index=True
            payload_64bit = {
                "prompt": {
                    "2": {
                        "class_type": "ZiggartWildcardEncode",
                        "inputs": {
                            "model": ["4", 0],
                            "clip": ["4", 1],
                            "wildcard_text": "__Collection/Characters/Female/Heroines__",
                            "populated_text": "",
                            "mode": "populate",
                            "seed": "9223372036854775809",
                            "refresh_index": True,
                        },
                    }
                }
            }
            handler(payload_64bit)
            self.assertEqual(payload_64bit["prompt"]["2"]["inputs"]["populated_text"], "Zia of the Incas")

            # 3. Bool seed rejected
            payload_bool_seed = {
                "prompt": {
                    "3": {
                        "class_type": "ZiggartWildcardProcessor",
                        "inputs": {
                            "wildcard_text": "__Collection/Characters/Female/Heroines__",
                            "populated_text": "",
                            "mode": "populate",
                            "seed": True,
                        },
                    }
                }
            }
            handler(payload_bool_seed)
            self.assertEqual(payload_bool_seed["prompt"]["3"]["inputs"]["populated_text"], "")

        # 4. /ziggart/wildcards/process returns HTTP 400 on invalid JSON or non-dict JSON
        api_fn = registered_routes[("POST", "/ziggart/wildcards/process")]

        class BadJsonReq:
            headers = {}
            remote = "127.0.0.1"

            async def json(self):
                raise ValueError("bad json")

        class ListJsonReq:
            headers = {}
            remote = "127.0.0.1"

            async def json(self):
                return ["not", "a", "dict"]

        resp_bad = asyncio.run(api_fn(BadJsonReq()))
        resp_list = asyncio.run(api_fn(ListJsonReq()))
        self.assertEqual(resp_bad.status, 400)
        self.assertEqual(resp_list.status, 400)

        # 5. /ziggart/wildcards/process rejects untrusted custom_wildcards_dir unconditionally (HTTP 403)
        with tempfile.TemporaryDirectory() as untrusted_dir:
            class UntrustedDirReq:
                headers = {}
                remote = "127.0.0.1"

                async def json(self):
                    return {
                        "class_type": "ZiggartWildcardProcessor",
                        "inputs": {
                            "wildcard_text": "hello",
                            "custom_wildcards_dir": untrusted_dir,
                        },
                    }

            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("ZIGGART_ALLOWED_PATH_ROOTS", "ZIGGART_STRICT_LOCAL_PATHS")
            }
            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch.object(wn_srv, "load_operator_config", return_value={}),
                mock.patch.object(wn_srv, "discover_default_wildcard_dirs", return_value=[str(self.wc_root)]),
            ):
                resp_forbidden = asyncio.run(api_fn(UntrustedDirReq()))
                self.assertEqual(resp_forbidden.status, 403)

    def test_security_custom_wildcards_dir_unconditionally_guarded(self):
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("ZIGGART_ALLOWED_PATH_ROOTS", "ZIGGART_STRICT_LOCAL_PATHS")
        }
        with tempfile.TemporaryDirectory() as outside_dir:
            (Path(outside_dir) / "secret.txt").write_text("leaked\n", encoding="utf-8")
            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch.object(wildcard_nodes, "load_operator_config", return_value={}),
                mock.patch.object(wildcard_nodes, "_TRUSTED_WILDCARD_DIRS", set()),
                mock.patch.object(wildcard_nodes, "discover_default_wildcard_dirs", return_value=[str(self.wc_root)]),
            ):
                with self.assertRaises(PermissionError):
                    wildcard_nodes.WILDCARD_INDEX.ensure_loaded(extra_dir=outside_dir)
                with self.assertRaises(PermissionError):
                    wildcard_nodes.process_wildcards("__secret__", seed=1, extra_dir=outside_dir)
                with self.assertRaises(PermissionError):
                    wildcard_nodes.ZiggartWildcardProcessor().process_text(
                        wildcard_text="__secret__",
                        populated_text="",
                        custom_wildcards_dir=outside_dir,
                    )
                bad_ctx = {"custom_wildcards_dir": outside_dir, "seed": 1}
                with self.assertRaises(PermissionError):
                    wildcard_nodes.ZiggartCharacterUnitBuilder().build_character(context=bad_ctx)
                with self.assertRaises(PermissionError):
                    wildcard_nodes.ZiggartSceneStageAtmosphere().build_stage(context=bad_ctx)
                with self.assertRaises(PermissionError):
                    wildcard_nodes.ZiggartAnatomyCharacterCreator().create_anatomy_character(context=bad_ctx)
                with self.assertRaises(PermissionError):
                    wildcard_nodes.ZiggartKrea2TrioEnsembleDirector().direct_ensemble(context=bad_ctx)

                # Symlink inside trusted root pointing outside must also be rejected
                symlink_path = self.wc_root / "escape_link"
                try:
                    symlink_path.symlink_to(outside_dir, target_is_directory=True)
                except OSError:
                    pass
                else:
                    with self.assertRaises(PermissionError):
                        wildcard_nodes.WILDCARD_INDEX.ensure_loaded(extra_dir=str(symlink_path))

                # Operator ziggart_config.json allowed_path_roots enables the directory
                with mock.patch.object(
                    wildcard_nodes,
                    "load_operator_config",
                    return_value={"allowed_path_roots": [outside_dir]},
                ):
                    self.assertEqual(
                        wildcard_nodes.process_wildcards("__secret__", seed=1, extra_dir=outside_dir),
                        "leaked",
                    )

    def test_security_output_dir_override_confined_to_output_dir(self):
        saver = wildcard_nodes.ZiggartWildcardRecipeSaver()
        img = torch.ones((1, 16, 16, 3), dtype=torch.float32) * 0.5
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("ZIGGART_ALLOWED_PATH_ROOTS", "ZIGGART_STRICT_LOCAL_PATHS")
        }
        with (
            tempfile.TemporaryDirectory() as base_out,
            tempfile.TemporaryDirectory() as outside_dir,
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch.object(wildcard_nodes, "get_comfy_output_dir", return_value=Path(base_out).resolve()),
        ):
            # Absolute path outside base_output_dir is rejected unconditionally
            with self.assertRaises(PermissionError):
                saver.save_recipe(
                    image=img,
                    filename_prefix="Run/Img",
                    output_dir_override=outside_dir,
                )

            # Parent traversal and null bytes are rejected
            with self.assertRaises(ValueError):
                saver.save_recipe(
                    image=img,
                    filename_prefix="Run/Img",
                    output_dir_override="../escape",
                )
            with self.assertRaises(ValueError):
                saver.save_recipe(
                    image=img,
                    filename_prefix="Run/Img",
                    output_dir_override="sub\x00dir",
                )

            # Relative subfolder inside base_output_dir succeeds
            _, _, paths_json = saver.save_recipe(
                image=img,
                filename_prefix="Run/Img",
                output_dir_override="nested/recipes",
            )
            saved_paths = [Path(p).resolve() for p in json.loads(paths_json)]
            self.assertEqual(len(saved_paths), 2)
            expected_root = (Path(base_out) / "nested" / "recipes").resolve()
            for p in saved_paths:
                self.assertTrue(p.is_file())
                self.assertTrue(wildcard_nodes.is_path_within_dir(expected_root, p))


class MultiSubjectDetailerTests(unittest.TestCase):
    @mock.patch.object(addon_nodes, "_resolve_gguf", return_value="dummy.gguf")
    @mock.patch.object(addon_nodes, "detect_objects_with_vlm")
    def test_multi_subject_detailer_grounds_and_refines_two_characters(self, mock_detect, mock_resolve):
        mock_detect.side_effect = [
            ([(20, 20, 90, 120)], "<20><20><90><120>"),
            ([(140, 30, 220, 130)], "<140><30><220><130>"),
        ]

        mock_model = mock.MagicMock()
        mock_clip = mock.MagicMock()
        tokenized = []
        mock_clip.tokenize.side_effect = lambda t: (tokenized.append(t) or ["tok"])
        mock_clip.encode_from_tokens.return_value = (torch.zeros((1, 8, 768)), torch.zeros((1, 768)))

        mock_vae = mock.MagicMock()
        mock_vae.encode.side_effect = lambda pixels: torch.zeros(
            (pixels.shape[0], 16, pixels.shape[1] // 8, pixels.shape[2] // 8)
        )
        mock_vae.decode.side_effect = lambda samples: torch.ones(
            (samples.shape[0], samples.shape[2] * 8, samples.shape[3] * 8, 3)
        )

        node = addon_nodes.ZiggartMultiSubjectDetailer()
        img = torch.zeros((1, 256, 256, 3), dtype=torch.float32)

        out_img, crops, preview, mask, log_json = node.refine_multi_subject(
            image=img,
            model=mock_model,
            clip=mock_clip,
            vae=mock_vae,
            detector_model="model.gguf",
            detector_mmproj="mmproj.gguf",
            subject_1_target="female character",
            subject_1_detail_prompt="Zia wearing white Inca tunic",
            subject_2_target="male character",
            subject_2_detail_prompt="Esteban wearing saffron tunic",
            subject_3_target="creature",
            subject_3_detail_prompt="",
            detail_negative_prompt="blurry",
            crop_factor=1.5,
            target_detail_resolution=256,
            steps=8,
            cfg=1.5,
            denoise=0.4,
            sampler_name="euler",
            scheduler="simple",
            seed=42,
            feather_mask=8,
            free_vram_after=True,
        )

        self.assertEqual(out_img.shape, (1, 256, 256, 3))
        self.assertEqual(crops.shape[0], 2)
        self.assertIn("Zia wearing white Inca tunic", tokenized)
        self.assertIn("Esteban wearing saffron tunic", tokenized)
        logs = json.loads(log_json)
        self.assertEqual(len(logs), 2)


class ExampleWorkflowsTests(unittest.TestCase):
    def test_example_workflows_cover_all_18_nodes_and_valid_links(self):
        all_mappings = {
            **nodes.NODE_CLASS_MAPPINGS,
            **detailer_nodes.NODE_CLASS_MAPPINGS,
            **addon_nodes.NODE_CLASS_MAPPINGS,
            **wildcard_nodes.NODE_CLASS_MAPPINGS,
            **three_d_nodes.NODE_CLASS_MAPPINGS,
            **attention_nodes.NODE_CLASS_MAPPINGS,
            **vlm_prompt_templates.NODE_CLASS_MAPPINGS,
        }
        self.assertGreaterEqual(len(all_mappings), 37)

        wf_dir = ROOT / "example_workflows"
        self.assertTrue(wf_dir.is_dir(), "example_workflows directory must exist")
        wf_files = sorted(wf_dir.glob("*.json"))
        self.assertGreaterEqual(len(wf_files), 20)

        covered_nodes: set[str] = set()
        for wf_path in wf_files:
            data = json.loads(wf_path.read_text(encoding="utf-8"))
            self.assertIn("nodes", data)
            self.assertIn("links", data)
            node_by_id = {n["id"]: n for n in data["nodes"]}

            for n in data["nodes"]:
                ntype = n.get("type")
                if ntype in all_mappings:
                    covered_nodes.add(ntype)
                    cls = all_mappings[ntype]
                    it = cls.INPUT_TYPES()
                    valid_inputs = set(it.get("required", {}).keys()) | set(it.get("optional", {}).keys())
                    for inp in n.get("inputs", []):
                        self.assertIn(
                            inp["name"],
                            valid_inputs,
                            f"{wf_path.name}: invalid input '{inp['name']}' on {ntype}",
                        )
                    ret_types = getattr(cls, "RETURN_TYPES", ())
                    self.assertEqual(len(n.get("outputs", [])), len(ret_types))

            for link in data["links"]:
                _lid, src_id, src_slot, dst_id, dst_slot, _ltype = link
                self.assertIn(src_id, node_by_id, f"{wf_path.name}: missing src node {src_id}")
                self.assertIn(dst_id, node_by_id, f"{wf_path.name}: missing dst node {dst_id}")
                self.assertLess(src_slot, len(node_by_id[src_id].get("outputs", [])))
                self.assertLess(dst_slot, len(node_by_id[dst_id].get("inputs", [])))

        core_18_mappings = {
            **nodes.NODE_CLASS_MAPPINGS,
            **detailer_nodes.NODE_CLASS_MAPPINGS,
            **addon_nodes.NODE_CLASS_MAPPINGS,
            **wildcard_nodes.NODE_CLASS_MAPPINGS,
            **vlm_prompt_templates.NODE_CLASS_MAPPINGS,
        }
        self.assertTrue(set(core_18_mappings.keys()).issubset(covered_nodes))


if __name__ == "__main__":
    unittest.main()
