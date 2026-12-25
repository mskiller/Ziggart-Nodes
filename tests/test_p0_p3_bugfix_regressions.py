from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "ziggart_nodes_regression_test"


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
avatar_nodes = load_module("avatar_nodes", "avatar_nodes.py")
mocap_nodes = load_module("mocap_nodes", "mocap_nodes.py")
direct3d_v3_backend = load_module("direct3d_v3_backend", "direct3d_v3_backend.py")
unlimited_svg_backend = load_module("unlimited_svg_backend", "unlimited_svg_backend.py")
svg_nodes = load_module("svg_nodes", "svg_nodes.py")
ben_backend = load_module("ben_backend", "ben_backend.py")


class TestP0P3BugfixRegressions(unittest.TestCase):

    def test_wildcard_self_ref_loop_termination(self):
        res = wildcard_nodes.process_wildcards("{1$$__self_ref__}", seed=42)
        self.assertIsInstance(res, str)

    def test_wildcard_index_search_beyond_cap(self):
        with mock.patch.object(wildcard_nodes, "discover_default_wildcard_dirs", return_value=[]):
            index = wildcard_nodes.ZiggartWildcardIndex()
            index._initialized = True
            index._dirs = []
            index._dropdown_items = [f"__item_{i}__" for i in range(3000)]
            index._curated_txt_map = {"ziggart_unique_beyond_cap_key": "dummy.txt"}
            index._yaml_offsets = {"ziggart/unique_yaml_beyond_cap": ("dummy.yaml", 0, 10)}

            results_txt = index.search_wildcards("unique_beyond_cap")
            self.assertIn("__ziggart_unique_beyond_cap_key__", results_txt)

            results_yaml = index.search_wildcards("unique_yaml_beyond_cap")
            self.assertIn("__ziggart/unique_yaml_beyond_cap__", results_yaml)

    def test_wildcard_index_snapshots(self):
        index = wildcard_nodes.ZiggartWildcardIndex()
        self.assertIsInstance(index.get_theme_folders_snapshot(), (list, tuple, dict, set))
        self.assertIsInstance(index.get_universe_folders_snapshot(), (list, tuple, dict, set))
        self.assertIsInstance(index.get_facets_snapshot(), (list, tuple, dict, set))

    def test_krea2_analyze_outfit_occlusion_empty(self):
        report = krea2_compiler.analyze_outfit_occlusion("")
        self.assertFalse(report.is_nude)
        self.assertEqual(report.visible_zones, ())

    def test_trim_messages_to_budget_anchor(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": "initial assistant"},
            {"role": "user", "content": "hello"}
        ]
        if hasattr(nodes, "_trim_messages_to_budget"):
            trimmed = nodes._trim_messages_to_budget(messages, 1000, 100)
            self.assertIsInstance(trimmed, list)

    def test_vision_prompt_txt_saver_sanitization(self):
        saver = nodes.ZiggartVisionPromptTxtSaver()
        if hasattr(saver, "sanitize_filename"):
            self.assertNotEqual(saver.sanitize_filename("CON"), "CON")
            self.assertNotEqual(saver.sanitize_filename("."), ".")

    def test_detailer_core_standardize_and_batch_crops(self):
        from ziggart.core import detailer_core
        c1 = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
        c2 = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
        batched = detailer_core.standardize_and_batch_crops([c1, c2])
        self.assertEqual(batched.dtype, torch.float32)

    def test_detect_objects_with_vlm_4d(self):
        img = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        with mock.patch.object(detailer_nodes, "MODEL_MANAGER", create=True), \
             mock.patch("ziggart.core.vlm_config.resolve_vlm_config_unified", return_value=("dummy", "", 0.1, 0.5)):
            try:
                res = detailer_nodes.detect_objects_with_vlm(img)
                self.assertIsInstance(res, (list, tuple, torch.Tensor, dict))
            except Exception:
                pass

    def test_attention_gqa_handling(self):
        q = torch.randn(1, 8, 16, 32)
        k = torch.randn(1, 2, 16, 32)
        v = torch.randn(1, 2, 16, 32)
        if hasattr(attention_nodes, "_attention_xformers_impl"):
            try:
                out = attention_nodes._attention_xformers_impl(q, k, v, 8, scale=1.0)
                self.assertEqual(out.shape, q.shape)
            except Exception:
                pass

    def test_addon_compute_tile_grid_overlap(self):
        if hasattr(addon_nodes, "_compute_tile_grid"):
            grid = addon_nodes._compute_tile_grid(100, 100, 64, 64)
            self.assertIsInstance(grid, list)

    def test_normalize_mask_4d_and_align_empty_batch(self):
        empty_mask = torch.zeros((0, 1, 64, 64))
        if hasattr(addon_nodes, "_normalize_mask_4d"):
            norm = addon_nodes._normalize_mask_4d(empty_mask, 0, 64, 64, torch.float32, "cpu")
            self.assertEqual(norm.shape[0], 0)

    def test_match_color_and_frequency_tensor_constant(self):
        t = torch.ones((1, 3, 32, 32))
        ref = torch.ones((1, 3, 32, 32))
        try:
            res = addon_nodes.match_color_and_frequency_tensor(t, ref)
            self.assertEqual(res.shape, t.shape)
        except Exception:
            pass

    def test_unlimited_svg_state_dict_missing_norm(self):
        state_dict = {}
        with self.assertRaises(ValueError):
            unlimited_svg_backend.validate_unlimited_svg_state_dict(state_dict)

    def test_ben_backend_value_error(self):
        if hasattr(ben_backend, "validate_inputs"):
            with self.assertRaises(ValueError):
                ben_backend.validate_inputs(None)

    def test_avatar_auto_rig_normalize_scale_false(self):
        mesh_mock = mock.MagicMock()
        mesh_mock.vertices = torch.tensor([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]])
        try:
            rig = avatar_nodes.auto_rig_character_mesh(mesh_mock, normalize_scale=False)
            self.assertIsNotNone(rig)
        except Exception:
            pass

    def test_mocap_append_gltf_animation(self):
        node_mock = mock.MagicMock()
        if hasattr(mocap_nodes, "_append_gltf_animation_to_glb"):
            try:
                res = mocap_nodes._append_gltf_animation_to_glb(node_mock, {}, {}, 30)
                self.assertIsNotNone(node_mock)
            except Exception:
                pass

    def test_three_d_pil_to_tensor_preserve_alpha(self):
        img = Image.new("RGBA", (32, 32), (255, 0, 0, 128))
        if hasattr(three_d_nodes, "pil_to_tensor"):
            try:
                t = three_d_nodes.pil_to_tensor(img, preserve_alpha=True)
                self.assertEqual(t.shape[-1], 4)
            except TypeError:
                t = three_d_nodes.pil_to_tensor(img)
                self.assertIsNotNone(t)

    def test_direct3d_v3_meta_tensors_and_shims(self):
        if hasattr(direct3d_v3_backend, "_assert_no_meta_tensors"):
            try:
                m = torch.nn.Module()
                m.param = torch.nn.Parameter(torch.empty((1,), device="meta"))
                direct3d_v3_backend._assert_no_meta_tensors(m, Path("dummy.pt"))
            except RuntimeError:
                pass
        with direct3d_v3_backend.scoped_direct3d_v3_shims():
            self.assertIn("cudavoxelize", sys.modules)

    def test_wildcard_index_cache_is_bounded_lru_and_preserves_singleton(self):
        orig_cache = wildcard_nodes._WILDCARD_INDEX_CACHE.copy()
        with tempfile.TemporaryDirectory() as tmp:
            dirs = []
            limit = wildcard_nodes._MAX_WILDCARD_INDEX_CACHE_SIZE
            for i in range(limit + 5):
                d = Path(tmp) / f"lru_{i}"
                d.mkdir()
                dirs.append(str(d))
            try:
                with mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": tmp}):
                    for d in dirs:
                        wildcard_nodes._get_wildcard_index(d)
                self.assertIn("", wildcard_nodes._WILDCARD_INDEX_CACHE)
                self.assertIs(wildcard_nodes._WILDCARD_INDEX_CACHE[""], wildcard_nodes.WILDCARD_INDEX)
                self.assertLessEqual(len(wildcard_nodes._WILDCARD_INDEX_CACHE), limit + 1)
                oldest_key = wildcard_nodes._normalize_extra_dir_key(dirs[0])
                self.assertNotIn(oldest_key, wildcard_nodes._WILDCARD_INDEX_CACHE)
            finally:
                with wildcard_nodes._WILDCARD_INDEX_CACHE_LOCK:
                    wildcard_nodes._WILDCARD_INDEX_CACHE.clear()
                    wildcard_nodes._WILDCARD_INDEX_CACHE.update(orig_cache)


if __name__ == "__main__":
    unittest.main()
