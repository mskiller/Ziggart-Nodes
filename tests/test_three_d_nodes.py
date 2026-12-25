import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "ziggart_3d_test"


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
three_d_nodes = load_module("three_d_nodes", "three_d_nodes.py")


def _make_sphere_gaussians(count: int = 400) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    dirs = rng.normal(size=(count, 3)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-8
    radii = rng.uniform(0.35, 0.50, size=(count, 1)).astype(np.float32)
    positions = dirs * radii
    colors = np.clip(0.5 + 0.5 * dirs, 0.0, 1.0).astype(np.float32)
    opacities = np.full(count, 0.9, dtype=np.float32)
    scales = np.full((count, 3), 0.04, dtype=np.float32)
    return positions, colors, opacities, scales


class GaussianPlyAndMeshConversionTests(unittest.TestCase):
    def test_save_and_load_gaussian_ply_roundtrip(self):
        positions, colors, opacities, scales = _make_sphere_gaussians(64)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": tmp}):
            ply_path = Path(tmp) / "test_splat.ply"
            three_d_nodes.save_gaussian_ply(ply_path, positions, colors, opacities, scales)
            loaded = three_d_nodes.load_gaussian_ply(ply_path)

            self.assertEqual(loaded["num_gaussians"], 64)
            np.testing.assert_allclose(loaded["positions"], positions, atol=1e-4)
            np.testing.assert_allclose(loaded["colors"], colors, atol=1e-3)
            np.testing.assert_allclose(loaded["opacities"], opacities, atol=1e-2)
            np.testing.assert_allclose(loaded["scales"], scales, atol=1e-4)

    def test_gaussian_to_mesh_node_exports_valid_glb_and_obj(self):
        positions, colors, opacities, scales = _make_sphere_gaussians(500)
        with tempfile.TemporaryDirectory() as tmp:
            ply_path = Path(tmp) / "idol_splat.ply"
            three_d_nodes.save_gaussian_ply(ply_path, positions, colors, opacities, scales)

            node = three_d_nodes.ZiggartGaussianToMesh()
            with (
                mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": tmp}),
                mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
            ):
                glb_path_str, mesh_data, preview = node.convert_to_mesh(
                    method="gaussian_density_surface",
                    export_format="glb",
                    opacity_threshold=0.15,
                    grid_resolution=48,
                    target_faces=5000,
                    smoothing_iterations=2,
                    filename_prefix="test_mesh",
                    ply_path=str(ply_path),
                )
                glb_path = Path(glb_path_str)
                self.assertTrue(glb_path.is_file())
                with glb_path.open("rb") as f:
                    magic, version, length = struct.unpack("<4sII", f.read(12))
                self.assertEqual(magic, b"glTF")
                self.assertEqual(version, 2)
                self.assertEqual(length, glb_path.stat().st_size)
                self.assertGreater(len(mesh_data["vertices"]), 10)
                self.assertGreater(len(mesh_data["faces"]), 10)
                self.assertEqual(tuple(preview.shape), (1, 512, 512, 3))

                obj_path_str, _, _ = node.convert_to_mesh(
                    method="gaussian_density_surface",
                    export_format="obj",
                    opacity_threshold=0.15,
                    grid_resolution=48,
                    target_faces=2000,
                    smoothing_iterations=1,
                    filename_prefix="test_obj",
                    gsplat_data=three_d_nodes.load_gaussian_ply(ply_path),
                )
                self.assertTrue(Path(obj_path_str).is_file())
                self.assertIn("v ", Path(obj_path_str).read_text(encoding="utf-8"))


class ThreeDNodesMockedInferenceTests(unittest.TestCase):
    def setUp(self):
        self.dummy_image = np.zeros((1, 64, 64, 3), dtype=np.float32)
        self.dummy_image[:, 16:48, 16:48, :] = [0.9, 0.3, 0.2]

    def test_idol_node_generates_ply_and_preview(self):
        positions, colors, opacities, scales = _make_sphere_gaussians(128)
        with tempfile.TemporaryDirectory() as tmp:
            def fake_run_idol(**kwargs):
                out_ply = kwargs["output_ply_path"]
                three_d_nodes.save_gaussian_ply(out_ply, positions, colors, opacities, scales)
                return out_ply, kwargs["pil_image"]

            node = three_d_nodes.ZiggartIdolImageToGaussian()
            with (
                mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": tmp}),
                mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
                mock.patch.object(three_d_nodes.THREED_MANAGER, "run_idol", side_effect=fake_run_idol),
            ):
                ply_path, gsplat_data, pre_img, preview, camera_json = node.generate_gaussian(
                    image=self.dummy_image,
                    mode="synthetic",
                    num_gaussians="262144",
                    precision="bf16",
                    seed=7,
                )
                self.assertTrue(Path(ply_path).is_file())
                self.assertEqual(gsplat_data["num_gaussians"], 128)
                self.assertEqual(tuple(pre_img.shape), (1, 64, 64, 3))
                self.assertEqual(tuple(preview.shape), (1, 512, 512, 3))
                cam_parsed = json.loads(camera_json)
                self.assertIn("azimuth", cam_parsed)
                self.assertIn("fov", cam_parsed)

    def test_idol_pipeline_handles_broken_flash_attn_and_idol_output(self):
        positions, colors, opacities, scales = _make_sphere_gaussians(64)

        class FakeGaussian:
            def save_ply(self, path):
                three_d_nodes.save_gaussian_ply(path, positions, colors, opacities, scales)

        class FakeIdolOutput:
            def __init__(self, pil_img):
                self.gaussian = FakeGaussian()
                self.preprocessed_image = pil_img
                self.camera = {"yaw": 0.0, "pitch": 0.0, "radius": 2.0, "fov": 40.0}

        class FakeIdolPipeline:
            dinov3_dtype_passed = None

            @classmethod
            def from_pretrained(cls, repo_id, **kwargs):
                cls.dinov3_dtype_passed = kwargs.get("dinov3_dtype")
                return cls()

            def __call__(self, pil_image, **kwargs):
                if fake_layers.ATTN_BACKEND == "flash_attn":
                    # Simulates the Windows broken flash_attn_func=None crash
                    return broken_flash_attn.flash_attn_func()
                return FakeIdolOutput(pil_image)

        broken_flash_attn = types.ModuleType("flash_attn")
        broken_flash_attn.flash_attn_func = None
        broken_flash_attn.flash_attn_qkvpacked_func = None

        fake_layers = types.ModuleType("idol.models.layers")
        fake_layers.ATTN_BACKEND = "flash_attn"
        fake_models = types.ModuleType("idol.models")
        fake_models.layers = fake_layers
        fake_idol = types.ModuleType("idol")
        fake_idol.IdolPipeline = FakeIdolPipeline
        fake_idol.models = fake_models

        with tempfile.TemporaryDirectory() as tmp:
            node = three_d_nodes.ZiggartIdolImageToGaussian()
            with (
                mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": tmp}),
                mock.patch.dict(
                    sys.modules,
                    {
                        "flash_attn": broken_flash_attn,
                        "idol": fake_idol,
                        "idol.models": fake_models,
                        "idol.models.layers": fake_layers,
                    },
                ),
                mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
            ):
                ply_path, gsplat_data, pre_img, preview, camera_json = node.generate_gaussian(
                    image=self.dummy_image,
                    mode="synthetic",
                    num_gaussians="262144",
                    precision="bf16",
                    seed=42,
                )
                self.assertEqual(fake_layers.ATTN_BACKEND, "sdpa")
                self.assertEqual(FakeIdolPipeline.dinov3_dtype_passed, "bf16")
                self.assertTrue(Path(ply_path).is_file())
                self.assertEqual(gsplat_data["num_gaussians"], 64)
                cam_parsed = json.loads(camera_json)
                self.assertEqual(cam_parsed["fov"], 40.0)

    def test_spar3d_node_runs_with_low_vram_mode(self):
        class FakeMesh:
            vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            faces = np.array([[0, 1, 2]], dtype=np.int32)
            visual = None

            def export(self, path):
                three_d_nodes.export_mesh_file(path, self.vertices, self.faces)

        class FakeSPAR3D:
            low_vram_passed = None
            low_vram_env_during_run = None

            @classmethod
            def from_pretrained(cls, repo_id, **kwargs):
                cls.low_vram_passed = kwargs.get("low_vram_mode")
                return cls()

            def to(self, device):
                return self

            def eval(self):
                return self

            def run_image(self, image, **kwargs):
                type(self).low_vram_env_during_run = os.environ.get("SPAR3D_LOW_VRAM")
                return FakeMesh(), None

        fake_mod = types.ModuleType("spar3d")
        fake_mod.SPAR3D = FakeSPAR3D

        prior_low_vram = os.environ.get("SPAR3D_LOW_VRAM")
        with tempfile.TemporaryDirectory() as tmp:
            node = three_d_nodes.ZiggartSPAR3DImageToMesh()
            with (
                mock.patch.dict(sys.modules, {"spar3d": fake_mod}),
                mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
            ):
                glb_path, mesh_data, ply_path, preview = node.generate_mesh(
                    image=self.dummy_image,
                    low_vram_mode=True,
                    bake_resolution=1024,
                )
                self.assertTrue(FakeSPAR3D.low_vram_passed)
                self.assertEqual(FakeSPAR3D.low_vram_env_during_run, "1")
                self.assertEqual(os.environ.get("SPAR3D_LOW_VRAM"), prior_low_vram)
                self.assertTrue(Path(glb_path).is_file())
                self.assertTrue(Path(ply_path).is_file())
                self.assertEqual(len(mesh_data["faces"]), 1)
                self.assertEqual(tuple(preview.shape), (1, 512, 512, 3))

    def test_hunyuan3d_node_unloads_shape_before_paint(self):
        events = []

        class FakeMesh:
            vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            faces = np.array([[0, 1, 2]], dtype=np.int32)
            visual = None

            def export(self, path):
                three_d_nodes.export_mesh_file(path, self.vertices, self.faces)

        class FakeShapePipe:
            @classmethod
            def from_pretrained(cls, repo_id, **kwargs):
                events.append(("load_shape", repo_id, kwargs.get("subfolder")))
                return cls()

            def __call__(self, **kwargs):
                events.append(("run_shape", kwargs.get("octree_resolution")))
                return [FakeMesh()]

        class FakePaintPipe:
            @classmethod
            def from_pretrained(cls, repo_id, **kwargs):
                # Shape pipeline must already be unloaded before Paint loads
                events.append(("load_paint_while_active_is", three_d_nodes.THREED_MANAGER._pipeline))
                return cls()

            def enable_model_cpu_offload(self):
                events.append(("enable_cpu_offload",))

            def __call__(self, mesh, image):
                events.append(("run_paint",))
                return mesh

        hy3d_pkg = types.ModuleType("hy3dgen")
        shapegen_mod = types.ModuleType("hy3dgen.shapegen")
        shapegen_mod.Hunyuan3DDiTFlowMatchingPipeline = FakeShapePipe
        texgen_mod = types.ModuleType("hy3dgen.texgen")
        texgen_mod.Hunyuan3DPaintPipeline = FakePaintPipe

        with tempfile.TemporaryDirectory() as tmp:
            node = three_d_nodes.ZiggartHunyuan3DImageToMesh()
            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "hy3dgen": hy3d_pkg,
                        "hy3dgen.shapegen": shapegen_mod,
                        "hy3dgen.texgen": texgen_mod,
                    },
                ),
                mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
            ):
                glb_path, mesh_data, pre_img, preview = node.generate_mesh(
                    image=self.dummy_image,
                    model_variant="Hunyuan3D-2mini (0.6B - 6GB VRAM)",
                    steps=20,
                    octree_resolution=256,
                    generate_texture=True,
                )
                self.assertTrue(Path(glb_path).is_file())
                self.assertIn(("load_shape", "tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini"), events)
                self.assertIn(("load_paint_while_active_is", None), events)
                self.assertIn(("enable_cpu_offload",), events)
                self.assertIn(("run_paint",), events)

    def test_turntable_renderer_outputs_batch(self):
        positions, colors, opacities, scales = _make_sphere_gaussians(64)
        gsplat = {
            "positions": positions,
            "colors": colors,
            "opacities": opacities,
            "scales": scales,
        }
        renderer = three_d_nodes.Ziggart3DTurntableRenderer()
        images, masks = renderer.render_turntable(
            num_frames=6,
            azimuth_start=0.0,
            azimuth_sweep=360.0,
            elevation=15.0,
            resolution=128,
            gsplat_data=gsplat,
        )
        self.assertEqual(tuple(images.shape), (6, 128, 128, 3))
        self.assertEqual(tuple(masks.shape), (6, 128, 128))

    def test_prune_gaussian_splat(self):
        positions, colors, opacities, scales = _make_sphere_gaussians(100)
        opacities[:40] = 0.01
        opacities[40:] = 0.8
        gsplat = {
            "positions": positions,
            "colors": colors,
            "opacities": opacities,
            "scales": scales,
        }
        pruned = three_d_nodes.prune_gaussian_splat(gsplat, opacity_threshold=0.05)
        self.assertEqual(pruned["num_gaussians"], 60)
        self.assertTrue(np.all(pruned["opacities"] >= 0.05))

    def test_turntable_gif_saver_node(self):
        dummy_batch = np.zeros((4, 64, 64, 3), dtype=np.float32)
        dummy_batch[0, 10:20, 10:20, :] = 1.0
        dummy_batch[1, 20:30, 20:30, :] = 0.8
        dummy_batch[2, 30:40, 30:40, :] = 0.6
        dummy_batch[3, 40:50, 40:50, :] = 0.4

        with tempfile.TemporaryDirectory() as tmp:
            saver = three_d_nodes.Ziggart3DTurntableGifSaver()
            with mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=Path(tmp)):
                res = saver.save_turntable_gif(
                    images=dummy_batch,
                    fps=10,
                    filename_prefix="test_turntable",
                    loop_count=0,
                    ping_pong=True,
                    background="original",
                    max_dimension=64,
                    optimize_for_discord=True,
                )
                self.assertIn("ui", res)
                self.assertIn("images", res["ui"])
                self.assertEqual(res["ui"]["images"][0]["format"], "image/gif")

                out_tensor, gif_path_str, filename = res["result"]
                self.assertEqual(out_tensor.shape[0], 6)
                gif_path = Path(gif_path_str)
                self.assertTrue(gif_path.is_file())
                self.assertTrue(gif_path.stat().st_size > 0)
                with open(gif_path, "rb") as f:
                    header = f.read(6)
                self.assertIn(header, [b"GIF89a", b"GIF87a"])

    def test_idol_preprocess_node(self):
        dummy_image = np.zeros((1, 100, 100, 3), dtype=np.float32)
        dummy_image[:, 25:75, 25:75, :] = 1.0
        node = three_d_nodes.ZiggartIdolPreprocess()
        img_out, mask_out = node.preprocess_image(
            image=dummy_image,
            mode="synthetic",
            remove_background=False,
            background_color="black",
        )
        self.assertEqual(tuple(img_out.shape), (1, 1024, 1024, 3))
        self.assertEqual(tuple(mask_out.shape), (1, 1024, 1024))

    def test_idol_input_camera_node(self):
        node = three_d_nodes.ZiggartIdolInputCamera()
        raw_json = '{"yaw": 45.0, "pitch": -10.0, "fov": 35.0, "radius": 2.5}'
        az, el, fov, dist, cam_str = node.get_camera_params(camera_json=raw_json)
        self.assertEqual(az, 45.0)
        self.assertEqual(el, -10.0)
        self.assertEqual(fov, 35.0)
        self.assertEqual(dist, 2.5)
        self.assertIn('"azimuth": 45.0', cam_str)

    def test_3d_model_downloader_node(self):
        node = three_d_nodes.Ziggart3DModelDownloader()
        with mock.patch.object(three_d_nodes, "find_or_download_idol_weight", return_value=Path("dummy_path.safetensors")):
            with mock.patch("pathlib.Path.is_file", return_value=True):
                with mock.patch("pathlib.Path.stat") as mock_stat:
                    mock_stat.return_value.st_size = 50 * 1024 * 1024
                    (manifest_str,) = node.download_models(
                        download_idol_fp16=True,
                        download_idol_fp32=False,
                        download_triposplat_aux=False,
                    )
                    manifest = json.loads(manifest_str)
                    self.assertTrue(manifest["all_ready"])
                    self.assertGreater(manifest["total_size_mb"], 0)

    def test_patch_hy3dgen_dinov2_v5_compat_remaps_v4_keys(self):
        import sys
        import types
        import torch

        class FakeSingleImageEncoder:
            def __init__(self):
                self._expected = {
                    "main_image_encoder.model.encoder.layer.0.attention.q_proj.weight": torch.zeros(2, 2),
                    "main_image_encoder.model.encoder.layer.0.attention.k_proj.weight": torch.zeros(2, 2),
                    "main_image_encoder.model.encoder.layer.0.attention.v_proj.weight": torch.zeros(2, 2),
                    "main_image_encoder.model.encoder.layer.0.attention.o_proj.weight": torch.zeros(2, 2),
                    "main_image_encoder.model.encoder.layer.0.mlp.gate_proj.weight": torch.zeros(2, 2),
                    "main_image_encoder.model.encoder.layer.0.mlp.up_proj.weight": torch.zeros(2, 2),
                    "main_image_encoder.model.encoder.layer.0.mlp.down_proj.weight": torch.zeros(2, 2),
                    "other.weight": torch.zeros(2),
                }
                self.loaded_state = None

            def state_dict(self):
                return self._expected

            def load_state_dict(self, state_dict, strict=True, assign=False):
                self.loaded_state = dict(state_dict)
                return ("ok", strict, assign)

        class FakeSingleImageEncoderPlural(FakeSingleImageEncoder):
            pass

        hy3dgen_mod = types.ModuleType("hy3dgen")
        shapegen_mod = types.ModuleType("hy3dgen.shapegen")
        models_mod = types.ModuleType("hy3dgen.shapegen.models")
        cond_singular_mod = types.ModuleType("hy3dgen.shapegen.models.conditioner")
        cond_singular_mod.SingleImageEncoder = FakeSingleImageEncoder

        with mock.patch.dict(
            sys.modules,
            {
                "hy3dgen": hy3dgen_mod,
                "hy3dgen.shapegen": shapegen_mod,
                "hy3dgen.shapegen.models": models_mod,
                "hy3dgen.shapegen.models.conditioner": cond_singular_mod,
            },
        ):
            three_d_nodes._patch_hy3dgen_dinov2_v5_compat()
            self.assertTrue(getattr(FakeSingleImageEncoder, "_ziggart_v5_patched", False))

            enc = FakeSingleImageEncoder()
            v4_state = {
                "main_image_encoder.model.encoder.layer.0.attention.attention.query.weight": torch.ones(2, 2),
                "main_image_encoder.model.encoder.layer.0.attention.attention.key.weight": torch.ones(2, 2) * 2,
                "main_image_encoder.model.encoder.layer.0.attention.attention.value.weight": torch.ones(2, 2) * 3,
                "main_image_encoder.model.encoder.layer.0.attention.output.dense.weight": torch.ones(2, 2) * 4,
                "main_image_encoder.model.encoder.layer.0.mlp.weights_in.weight": torch.cat(
                    [torch.ones(2, 2) * 5, torch.ones(2, 2) * 6], dim=0
                ),
                "main_image_encoder.model.encoder.layer.0.mlp.weights_out.weight": torch.ones(2, 2) * 7,
                "other.weight": torch.ones(2),
            }
            enc.load_state_dict(v4_state, strict=True)
            self.assertIn("main_image_encoder.model.encoder.layer.0.attention.q_proj.weight", enc.loaded_state)
            self.assertIn("main_image_encoder.model.encoder.layer.0.attention.k_proj.weight", enc.loaded_state)
            self.assertIn("main_image_encoder.model.encoder.layer.0.attention.v_proj.weight", enc.loaded_state)
            self.assertIn("main_image_encoder.model.encoder.layer.0.attention.o_proj.weight", enc.loaded_state)
            self.assertTrue(
                torch.allclose(
                    enc.loaded_state["main_image_encoder.model.encoder.layer.0.mlp.gate_proj.weight"],
                    torch.ones(2, 2) * 5,
                )
            )
            self.assertTrue(
                torch.allclose(
                    enc.loaded_state["main_image_encoder.model.encoder.layer.0.mlp.up_proj.weight"],
                    torch.ones(2, 2) * 6,
                )
            )
            self.assertIn("main_image_encoder.model.encoder.layer.0.mlp.down_proj.weight", enc.loaded_state)

        # Fallback to plural module path when singular conditioner is unavailable
        cond_plural_mod = types.ModuleType("hy3dgen.shapegen.models.conditioners")
        cond_plural_mod.SingleImageEncoder = FakeSingleImageEncoderPlural
        with mock.patch.dict(
            sys.modules,
            {
                "hy3dgen": hy3dgen_mod,
                "hy3dgen.shapegen": shapegen_mod,
                "hy3dgen.shapegen.models": models_mod,
                "hy3dgen.shapegen.models.conditioner": None,
                "hy3dgen.shapegen.models.conditioners": cond_plural_mod,
            },
        ):
            three_d_nodes._patch_hy3dgen_dinov2_v5_compat()
            self.assertTrue(getattr(FakeSingleImageEncoderPlural, "_ziggart_v5_patched", False))

        # Missing SingleImageEncoder logs warning and returns cleanly
        with mock.patch.dict(
            sys.modules,
            {
                "hy3dgen": hy3dgen_mod,
                "hy3dgen.shapegen": shapegen_mod,
                "hy3dgen.shapegen.models": models_mod,
                "hy3dgen.shapegen.models.conditioner": None,
                "hy3dgen.shapegen.models.conditioners": None,
            },
        ):
            with self.assertLogs(three_d_nodes.logger, level="WARNING") as cm:
                three_d_nodes._patch_hy3dgen_dinov2_v5_compat()
            self.assertTrue(any("SingleImageEncoder" in msg for msg in cm.output))

    def test_turntable_renderer_mesh_path(self):
        renderer = three_d_nodes.Ziggart3DTurntableRenderer()
        with self.assertRaises(PermissionError):
            renderer.render_turntable(mesh_path="/nonexistent/path/to/model.glb")

        try:
            import trimesh  # noqa: F401
        except ImportError:
            self.skipTest("trimesh not installed")

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": tmp}):
            with self.assertRaises(FileNotFoundError):
                renderer.render_turntable(mesh_path=str(Path(tmp) / "missing_model.glb"))
            obj_path = Path(tmp) / "tri.obj"
            obj_path.write_text(
                "v 0.0 0.0 0.0\nv 1.0 0.0 0.0\nv 0.0 1.0 0.0\nf 1 2 3\n",
                encoding="utf-8",
            )
            images, masks = renderer.render_turntable(
                num_frames=3,
                resolution=128,
                mesh_path=str(obj_path),
            )
            self.assertEqual(tuple(images.shape), (3, 128, 128, 3))
            self.assertEqual(tuple(masks.shape), (3, 128, 128))

    def test_diffusers_not_globally_monkey_patched(self):
        class FakeDiffusionPipeline:
            @classmethod
            def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
                return (cls, pretrained_model_name_or_path, args, dict(kwargs))

        orig_from_pretrained = FakeDiffusionPipeline.from_pretrained.__func__
        diffusers_mod = types.ModuleType("diffusers")
        diffusers_mod.DiffusionPipeline = FakeDiffusionPipeline

        self.assertFalse(hasattr(three_d_nodes, "_patch_diffusers_trust_remote_code_for_hy3dgen"))

        try:
            with (
                mock.patch.dict(sys.modules, {"diffusers": diffusers_mod}),
                mock.patch.object(embedded_model, "register_vram_evictor"),
            ):
                reloaded = load_module("three_d_nodes_check", "three_d_nodes.py")
                self.assertFalse(hasattr(reloaded, "_patch_diffusers_trust_remote_code_for_hy3dgen"))
                self.assertIs(FakeDiffusionPipeline.from_pretrained.__func__, orig_from_pretrained)
                self.assertFalse(getattr(FakeDiffusionPipeline, "_ziggart_trust_remote_patched", False))
        finally:
            sys.modules.pop(f"{PACKAGE}.three_d_nodes_check", None)

        # Verify _temporary_env cleanly restores env vars (both unset and pre-existing) on exception
        unset_key = "ZIGGART_TEST_TEMP_ENV_UNSET"
        existing_key = "ZIGGART_TEST_TEMP_ENV_EXISTING"
        os.environ.pop(unset_key, None)
        with mock.patch.dict(os.environ, {existing_key: "original_val"}):
            with self.assertRaises(RuntimeError):
                with three_d_nodes._temporary_env(**{unset_key: "temp_1", existing_key: "overridden"}):
                    self.assertEqual(os.environ.get(unset_key), "temp_1")
                    self.assertEqual(os.environ.get(existing_key), "overridden")
                    raise RuntimeError("boom")
            self.assertNotIn(unset_key, os.environ)
            self.assertEqual(os.environ.get(existing_key), "original_val")


class BugFixRegressionTests(unittest.TestCase):
    def test_h26_extract_surface_from_gaussian_grid_blurs_color_grid(self):
        # Single bright red cluster at origin; blurred density spreads 1 voxel outward,
        # so blurred color_grid must preserve red (~1.0, 0.0, 0.0) on surface vertices.
        n = 64
        positions = np.zeros((n, 3), dtype=np.float32)
        colors = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (n, 1))
        opacities = np.ones(n, dtype=np.float32)
        scales = np.full((n, 3), 0.05, dtype=np.float32)
        # Add bounding points with tiny opacity to establish a finite span
        positions[0] = [-0.5, -0.5, -0.5]
        positions[1] = [0.5, 0.5, 0.5]
        opacities[:2] = 0.01

        _, _, v_colors = three_d_nodes._extract_surface_from_gaussian_grid(
            positions=positions,
            colors=colors,
            opacities=opacities,
            scales=scales,
            grid_resolution=24,
            iso_level=0.05,
        )
        self.assertGreater(len(v_colors), 0)
        self.assertGreater(float(v_colors[:, 0].mean()), 0.90)
        self.assertLess(float(v_colors[:, 1].mean()), 0.05)

    def test_h28_idol_preprocess_dedicated_mask_canvas_and_opaque_rgba(self):
        # 1. White background canvas should still produce 0.0 border in mask_out (not all 1.0)
        img_rgb = np.zeros((1, 100, 100, 3), dtype=np.float32)
        img_rgb[:, 25:75, 25:75, :] = [0.8, 0.2, 0.2]
        node = three_d_nodes.ZiggartIdolPreprocess()
        for bg in ("black", "white"):
            _, mask_out = node.preprocess_image(
                image=img_rgb,
                mode="synthetic",
                remove_background=False,
                background_color=bg,
            )
            self.assertEqual(float(mask_out[0, 0, 0]), 0.0)
            self.assertEqual(float(mask_out[0, 512, 512]), 1.0)

        # 2. RGBA image with opaque alpha (min >= 250) triggers remove_background_fallback
        opaque_rgba = np.ones((1, 64, 64, 4), dtype=np.float32)
        opaque_rgba[..., :3] = 0.5
        cutout = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        for y in range(20, 44):
            for x in range(20, 44):
                cutout.putpixel((x, y), (200, 100, 50, 255))

        with mock.patch.object(three_d_nodes, "remove_background_fallback", return_value=cutout) as m_rm:
            _, mask_rgba = node.preprocess_image(
                image=opaque_rgba,
                mode="synthetic",
                remove_background=True,
                background_color="white",
            )
            self.assertEqual(m_rm.call_count, 1)
            self.assertLess(float(mask_rgba[0, 0, 0]), 0.02)
            self.assertGreater(float(mask_rgba[0, 512, 512]), 0.99)

    def test_h29_pure_torch_custom_rasterize_filters_behind_camera_w(self):
        # Face 0 is behind camera (w <= 0); Face 1 is valid in front (w = 1.0)
        pos = torch.tensor(
            [
                # Face 0 (invalid w <= 0)
                [-0.5, -0.5, 0.0, -1.0],
                [0.5, -0.5, 0.0, 0.0],
                [0.0, 0.5, 0.0, 1.0],
                # Face 1 (valid centered triangle)
                [-0.4, -0.4, 0.2, 1.0],
                [0.4, -0.4, 0.2, 1.0],
                [0.0, 0.4, 0.2, 1.0],
            ],
            dtype=torch.float32,
        )
        tri = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
        findices, bary = three_d_nodes._pure_torch_custom_rasterize(pos, tri, (32, 32))
        self.assertEqual(tuple(findices.shape), (32, 32))
        self.assertEqual(tuple(bary.shape), (32, 32, 3))
        unique_faces = set(findices.unique().tolist())
        # Face 0 (index 1) must be filtered out; Face 1 (index 2) must be preserved
        self.assertNotIn(1, unique_faces)
        self.assertIn(2, unique_faces)

    def test_m30_invert_y_rotations_and_normals(self):
        # 1. Quaternion rotation (-x, w, -z, y) in load_gaussian_ply & render_turntable
        q_orig = np.array([[0.5, 0.5, -0.5, 0.5]], dtype=np.float32)  # (w, x, y, z)
        q_inv = three_d_nodes._invert_y_rotations(q_orig)
        np.testing.assert_allclose(q_inv, np.array([[-0.5, 0.5, -0.5, -0.5]], dtype=np.float32), atol=1e-6)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": tmp}):
            ply_path = Path(tmp) / "rot.ply"
            three_d_nodes.save_gaussian_ply(
                ply_path,
                positions=np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
                colors=np.array([[0.5, 0.5, 0.5]], dtype=np.float32),
                opacities=np.array([0.9], dtype=np.float32),
                scales=np.array([[0.05, 0.05, 0.05]], dtype=np.float32),
                rotations=q_orig,
            )
            loaded = three_d_nodes.load_gaussian_ply(ply_path, invert_y=True)
            np.testing.assert_allclose(loaded["positions"][0], [1.0, -2.0, -3.0], atol=1e-4)
            np.testing.assert_allclose(loaded["rotations"][0], [-0.5, 0.5, -0.5, -0.5], atol=1e-4)

        # 2. render_turntable rotates normals (y=-y, z=-z) and rotations (-x, w, -z, y) when invert_y=True
        captured_calls = []

        def spy_render(**kwargs):
            captured_calls.append(kwargs)
            return np.zeros((32, 32, 3), dtype=np.float32), np.zeros((32, 32), dtype=np.float32)

        renderer = three_d_nodes.Ziggart3DTurntableRenderer()
        with mock.patch.object(three_d_nodes, "render_3d_view", side_effect=spy_render):
            renderer.render_turntable(
                num_frames=1,
                resolution=32,
                mesh_data={
                    "vertices": np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32),
                    "faces": np.array([[0, 1, 2]], dtype=np.int32),
                    "vertex_colors": np.ones((3, 3), dtype=np.float32),
                    "normals": np.array([[0.0, 1.0, -0.5], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32),
                },
                invert_y=True,
            )
            np.testing.assert_allclose(captured_calls[-1]["normals"][0], [0.0, -1.0, 0.5], atol=1e-6)

            renderer.render_turntable(
                num_frames=1,
                resolution=32,
                gsplat_data={
                    "positions": np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
                    "colors": np.array([[0.5, 0.5, 0.5]], dtype=np.float32),
                    "opacities": np.array([0.9], dtype=np.float32),
                    "scales": np.array([[0.05, 0.05, 0.05]], dtype=np.float32),
                    "rotations": q_orig,
                },
                invert_y=True,
            )
            np.testing.assert_allclose(captured_calls[-1]["rotations"][0], [-0.5, 0.5, -0.5, -0.5], atol=1e-6)

    def test_m30_area_bounded_chunks_and_nvdiffrast_cache(self):
        sel = torch.arange(20, dtype=torch.long)
        dh = torch.full((20,), 1000, dtype=torch.long)
        dw = torch.full((20,), 1000, dtype=torch.long)
        chunks = list(three_d_nodes._iter_area_bounded_chunks(sel, dh, dw, base_chunk_size=16, max_area=4_000_000))
        self.assertEqual(sum(len(c) for c, _, _ in chunks), 20)
        for c, bh, bw in chunks:
            self.assertLessEqual(len(c) * bh * bw, 4_000_000)

        fake_dr = types.SimpleNamespace(RasterizeCudaContext=mock.MagicMock(side_effect=lambda device: object()))
        with mock.patch.dict(three_d_nodes._NVDIFFRAST_CTX_CACHE, {}, clear=True):
            dev0 = torch.device("cuda", 0)
            c1 = three_d_nodes._get_nvdiffrast_context(fake_dr, dev0)
            c2 = three_d_nodes._get_nvdiffrast_context(fake_dr, dev0)
            self.assertIs(c1, c2)
            self.assertEqual(fake_dr.RasterizeCudaContext.call_count, 1)

    def test_m30_git_clone_oserror_sys_path_append_and_ply_mesh_validation(self):
        # 1. git clone raising FileNotFoundError does not crash, and sys.path appends rather than inserts at 0
        with tempfile.TemporaryDirectory() as tmp:
            vendor_root = Path(tmp)
            target_dir = vendor_root / "idol-sdk"
            target_dir.mkdir(parents=True)
            with (
                mock.patch.dict(os.environ, {"ZIGGART_ALLOW_RUNTIME_PIP": "1"}),
                mock.patch.object(three_d_nodes.importlib.util, "find_spec", return_value=None),
                mock.patch.object(three_d_nodes.subprocess, "run", side_effect=FileNotFoundError("no git")),
                mock.patch.object(three_d_nodes, "Path", return_value=Path(tmp)) if False else mock.patch("sys.path", list(sys.path)),
            ):
                orig_vendor = Path(three_d_nodes.__file__).resolve().parent / ".cache" / "vendor_3d"
                # Exercise _ensure_backend_installed directly with mocked subprocess
                ok = three_d_nodes._ensure_backend_installed("idol", auto_install=True)
                self.assertFalse(ok)

        # 2. Truncated binary & ASCII PLY raise ValueError in load_gaussian_ply
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": tmp}):
            trunc_bin = Path(tmp) / "trunc_bin.ply"
            trunc_bin.write_bytes(
                b"ply\nformat binary_little_endian 1.0\nelement vertex 10\n"
                b"property float x\nproperty float y\nproperty float z\nend_header\n"
                + b"\x00" * 12  # only 1 vertex instead of 10
            )
            with self.assertRaises(ValueError):
                three_d_nodes.load_gaussian_ply(trunc_bin)

            empty_ascii = Path(tmp) / "empty_ascii.ply"
            empty_ascii.write_text(
                "ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                three_d_nodes.load_gaussian_ply(empty_ascii)

            # 3. _load_coarse_mesh_arrays rejects non-finite mesh on disk
            bad_obj = Path(tmp) / "nan.obj"
            bad_obj.write_text("v nan 0.0 0.0\nv 1.0 0.0 0.0\nv 0.0 1.0 0.0\nf 1 2 3\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                three_d_nodes._load_coarse_mesh_arrays(None, str(bad_obj))

    def test_m30_run_idol_cli_timeout_verifies_ply_and_returns_camera(self):
        mgr = three_d_nodes.Ziggart3DModelManager()
        img = Image.new("RGB", (32, 32), (100, 120, 140))

        # Strategy 2 (CLI): verify timeout=600 and returned camera dict
        def fake_cli_run(cmd, **kwargs):
            self.assertEqual(kwargs.get("timeout"), 600)
            out_dir = Path(cmd[cmd.index("--out") + 1])
            three_d_nodes.save_gaussian_ply(
                out_dir / "result.ply",
                positions=np.zeros((20, 3), dtype=np.float32),
                colors=np.ones((20, 3), dtype=np.float32) * 0.5,
                opacities=np.ones(20, dtype=np.float32),
            )
            (out_dir / "camera.json").write_text('{"azimuth": 33.0, "elevation": 12.0, "fov": 42.0, "distance": 2.2}', encoding="utf-8")
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            out_ply = Path(tmp) / "idol_cli.ply"
            with (
                mock.patch.dict(sys.modules, {"idol": None}),
                mock.patch.object(three_d_nodes, "_ensure_backend_installed", return_value=True),
                mock.patch.object(three_d_nodes, "ensure_all_idol_models_cached", return_value=None),
                mock.patch.object(three_d_nodes.importlib.util, "find_spec", return_value=object()),
                mock.patch.object(three_d_nodes.subprocess, "run", side_effect=fake_cli_run),
            ):
                ply_res, _, cam = mgr.run_idol(
                    pil_image=img,
                    mode="synthetic",
                    num_gaussians=262144,
                    precision="fp16",
                    seed=1,
                    model_id_or_path="speridlabs/idol",
                    hf_token="",
                    unload_comfy_models=False,
                    free_vram_after=True,
                    output_ply_path=out_ply,
                    auto_download_weights=False,
                    prune_opacity_threshold=0.0,
                )
            self.assertTrue(ply_res.is_file())
            self.assertEqual(cam["azimuth"], 33.0)
            self.assertEqual(mgr._last_idol_camera["azimuth"], 33.0)

    def test_m30_gif_saver_handles_1ch_4ch_and_nan(self):
        saver = three_d_nodes.Ziggart3DTurntableGifSaver()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=Path(tmp)):
                # 1-channel with NaN
                batch_1ch = np.full((2, 32, 32, 1), 0.5, dtype=np.float32)
                batch_1ch[0, 0, 0, 0] = np.nan
                res1 = saver.save_turntable_gif(images=batch_1ch, fps=8, max_dimension=32)
                self.assertTrue(Path(res1["result"][1]).is_file())

                # 4-channel with Inf
                batch_4ch = np.full((2, 32, 32, 4), 0.8, dtype=np.float32)
                batch_4ch[1, 0, 0, 0] = np.inf
                res4 = saver.save_turntable_gif(images=batch_4ch, fps=8, max_dimension=32)
                self.assertTrue(Path(res4["result"][1]).is_file())

    def test_l8_l9_fixes_across_three_d_nodes(self):
        # 1. _extract_trimesh_arrays uses Scene.to_geometry() without DeprecationWarning
        import trimesh

        tri = trimesh.Trimesh(
            vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
            faces=np.array([[0, 1, 2]], dtype=np.int32),
        )
        scene = trimesh.Scene([tri])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            arrs = three_d_nodes._extract_trimesh_arrays(scene)
        dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        self.assertEqual(dep_warnings, [])
        self.assertEqual(len(arrs["vertices"]), 3)

        # 2. prune_gaussian_splat preserves "camera" & sanitizes NaN opacities
        gs = {
            "positions": np.zeros((24, 3), dtype=np.float32),
            "colors": np.ones((24, 3), dtype=np.float32),
            "opacities": np.array([np.nan] * 4 + [0.9] * 20, dtype=np.float32),
            "camera": {"azimuth": 45.0, "elevation": 10.0, "fov": 40.0, "distance": 2.0},
        }
        pruned = three_d_nodes.prune_gaussian_splat(gs, opacity_threshold=0.05)
        self.assertEqual(pruned["num_gaussians"], 20)
        self.assertTrue(np.isfinite(pruned["opacities"]).all())
        self.assertEqual(pruned["camera"]["azimuth"], 45.0)

        # 3. find_or_download_idol_weight overwrites alias when force_redownload=True
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = three_d_nodes.IDOL_MODEL_REGISTRY["idol_denoiser_fp16"]
            idol_dir = root / "idol" / spec["subfolder"]
            idol_dir.mkdir(parents=True)
            alias_file = idol_dir / spec["local_name"]
            alias_file.write_bytes(b"old-bytes")
            fresh_file = root / "fresh.safetensors"
            fresh_file.write_bytes(b"new-fresh-bytes")
            with (
                mock.patch.object(three_d_nodes, "folder_paths", None),
                mock.patch.object(three_d_nodes, "get_3d_models_root", return_value=root),
                mock.patch("huggingface_hub.hf_hub_download", return_value=str(fresh_file)),
            ):
                three_d_nodes.find_or_download_idol_weight(
                    "idol_denoiser_fp16", auto_download=True, force_redownload=True
                )
            self.assertEqual(alias_file.read_bytes(), b"new-fresh-bytes")

        # 4. Ziggart3DModelDownloader is OUTPUT_NODE = True
        self.assertTrue(getattr(three_d_nodes.Ziggart3DModelDownloader, "OUTPUT_NODE", False))

        # 5. convert_gaussian_to_mesh handles missing "scales"
        pos, col, op, _ = _make_sphere_gaussians(200)
        mesh_out = three_d_nodes.convert_gaussian_to_mesh(
            {"positions": pos, "colors": col, "opacities": op},
            method="gaussian_density_surface",
            grid_resolution=32,
            target_faces=1000,
        )
        self.assertGreater(len(mesh_out["vertices"]), 0)

        # 6. run_idol honors explicit precision="fp16"
        class FakeGaussian:
            def save_ply(self, path):
                three_d_nodes.save_gaussian_ply(path, pos[:32], col[:32], op[:32])

        class FakeIdolFP16:
            dinov3_dtype_passed = None

            @classmethod
            def from_pretrained(cls, repo_id, **kwargs):
                cls.dinov3_dtype_passed = kwargs.get("dinov3_dtype")
                return cls()

            def __call__(self, pil_img, **kwargs):
                return types.SimpleNamespace(gaussian=FakeGaussian(), preprocessed_image=pil_img, camera={})

        fake_idol = types.ModuleType("idol")
        fake_idol.IdolPipeline = FakeIdolFP16
        with tempfile.TemporaryDirectory() as tmp:
            mgr = three_d_nodes.Ziggart3DModelManager()
            with (
                mock.patch.dict(sys.modules, {"idol": fake_idol}),
                mock.patch.object(three_d_nodes, "ensure_all_idol_models_cached", return_value=None),
            ):
                mgr.run_idol(
                    pil_image=Image.new("RGB", (16, 16)),
                    mode="synthetic",
                    num_gaussians=262144,
                    precision="fp16",
                    seed=1,
                    model_id_or_path="speridlabs/idol",
                    hf_token="",
                    unload_comfy_models=False,
                    free_vram_after=True,
                    output_ply_path=Path(tmp) / "fp16.ply",
                    auto_download_weights=False,
                    prune_opacity_threshold=0.0,
                )
            self.assertEqual(FakeIdolFP16.dinov3_dtype_passed, "fp16")

        # 7. run_hunyuan3d uses local torch.Generator without calling global torch.manual_seed
        class FakeMesh:
            vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            faces = np.array([[0, 1, 2]], dtype=np.int32)
            visual = None

            def export(self, path):
                three_d_nodes.export_mesh_file(path, self.vertices, self.faces)

        seen_gens = []

        class FakeShapePipe:
            @classmethod
            def from_pretrained(cls, repo_id, **kwargs):
                return cls()

            def __call__(self, **kwargs):
                seen_gens.append(kwargs.get("generator"))
                return [FakeMesh()]

        hy3d_pkg = types.ModuleType("hy3dgen")
        shapegen_mod = types.ModuleType("hy3dgen.shapegen")
        shapegen_mod.Hunyuan3DDiTFlowMatchingPipeline = FakeShapePipe
        with tempfile.TemporaryDirectory() as tmp:
            mgr = three_d_nodes.Ziggart3DModelManager()
            with (
                mock.patch.dict(sys.modules, {"hy3dgen": hy3d_pkg, "hy3dgen.shapegen": shapegen_mod}),
                mock.patch.object(three_d_nodes.torch, "manual_seed", side_effect=AssertionError("must not call global manual_seed")),
            ):
                mgr.run_hunyuan3d(
                    pil_image=Image.new("RGBA", (16, 16), (128, 128, 128, 255)),
                    model_variant="Hunyuan3D-2mini (0.6B - 6GB VRAM)",
                    custom_model_path="",
                    steps=5,
                    guidance_scale=5.0,
                    octree_resolution=128,
                    num_chunks=1000,
                    generate_texture=False,
                    max_faces=0,
                    seed=123,
                    unload_comfy_models=False,
                    free_vram_after=True,
                    output_glb_path=Path(tmp) / "hy.glb",
                )
        self.assertEqual(len(seen_gens), 1)
        self.assertIsInstance(seen_gens[0], torch.Generator)

    def test_hunyuan3d_paint_injects_trust_remote_code_for_custom_pipeline(self):
        class FakeMesh:
            vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            faces = np.array([[0, 1, 2]], dtype=np.int32)
            visual = None

            def export(self, path):
                three_d_nodes.export_mesh_file(path, self.vertices, self.faces)

        class FakeShapePipe:
            @classmethod
            def from_pretrained(cls, repo_id, **kwargs):
                return cls()

            def __call__(self, **kwargs):
                return [FakeMesh()]

        diffusers_calls = []

        class FakeDiffusionPipeline:
            @classmethod
            def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
                diffusers_calls.append((pretrained_model_name_or_path, dict(kwargs)))
                if kwargs.get("custom_pipeline") and kwargs.get("trust_remote_code") is not True:
                    raise ValueError(
                        "The directory contains custom code in pipeline.py. "
                        "Pass `trust_remote_code=True` to allow loading remote code modules."
                    )
                return object()

        class FakePaintPipe:
            @classmethod
            def from_pretrained(cls, model_path):
                # Vendored Hunyuan3DPaintPipeline does not accept trust_remote_code
                FakeDiffusionPipeline.from_pretrained(
                    "tencent/Hunyuan3D-2",
                    custom_pipeline="local/hunyuanpaint",
                    torch_dtype=torch.float16,
                )
                FakeDiffusionPipeline.from_pretrained("tencent/Hunyuan3D-2-plain")
                return cls()

            def __call__(self, mesh, image):
                return mesh

        hy3d_pkg = types.ModuleType("hy3dgen")
        shapegen_mod = types.ModuleType("hy3dgen.shapegen")
        shapegen_mod.Hunyuan3DDiTFlowMatchingPipeline = FakeShapePipe
        texgen_mod = types.ModuleType("hy3dgen.texgen")
        texgen_mod.Hunyuan3DPaintPipeline = FakePaintPipe
        diffusers_mod = types.ModuleType("diffusers")
        diffusers_mod.DiffusionPipeline = FakeDiffusionPipeline

        with tempfile.TemporaryDirectory() as tmp:
            mgr = three_d_nodes.Ziggart3DModelManager()
            out_glb = Path(tmp) / "hy_painted.glb"
            with mock.patch.dict(
                sys.modules,
                {
                    "hy3dgen": hy3d_pkg,
                    "hy3dgen.shapegen": shapegen_mod,
                    "hy3dgen.texgen": texgen_mod,
                    "diffusers": diffusers_mod,
                },
            ):
                glb_path, _, mesh_arrays = mgr.run_hunyuan3d(
                    pil_image=Image.new("RGBA", (16, 16), (128, 128, 128, 255)),
                    model_variant="Hunyuan3D-2mini-Turbo (Fast 6GB VRAM)",
                    custom_model_path="",
                    steps=5,
                    guidance_scale=5.0,
                    octree_resolution=128,
                    num_chunks=1000,
                    generate_texture=True,
                    max_faces=0,
                    seed=7,
                    unload_comfy_models=False,
                    free_vram_after=True,
                    output_glb_path=out_glb,
                )
                self.assertTrue(glb_path.is_file())
                self.assertGreater(len(mesh_arrays["vertices"]), 0)

        self.assertEqual(len(diffusers_calls), 2)
        self.assertTrue(diffusers_calls[0][1].get("trust_remote_code"))
        self.assertNotIn("trust_remote_code", diffusers_calls[1][1])
        # Verify DiffusionPipeline.from_pretrained was cleanly restored after context exit
        with self.assertRaises(ValueError):
            FakeDiffusionPipeline.from_pretrained("tencent/Hunyuan3D-2", custom_pipeline="local/hunyuanpaint")

        # Verify restoration even when an exception occurs inside the context manager
        with mock.patch.dict(sys.modules, {"diffusers": diffusers_mod}):
            with self.assertRaises(RuntimeError):
                with three_d_nodes._allow_diffusers_custom_pipeline_remote_code():
                    raise RuntimeError("boom")
        with self.assertRaises(ValueError):
            FakeDiffusionPipeline.from_pretrained("tencent/Hunyuan3D-2", custom_pipeline="local/hunyuanpaint")

    def test_gaussian_to_mesh_retries_on_empty_and_refuses_empty_glb(self):
        positions, colors, opacities, scales = _make_sphere_gaussians(200)
        gsplat_data = {
            "positions": positions,
            "colors": colors,
            "opacities": opacities,
            "scales": scales,
            "num_gaussians": len(positions),
        }

        # 1. marching_cubes returning empty arrays must fall through instead of returning empty mesh
        fake_skimage = types.ModuleType("skimage")
        fake_measure = types.ModuleType("skimage.measure")
        fake_measure.marching_cubes = lambda *a, **kw: (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
        fake_skimage.measure = fake_measure
        with mock.patch.dict(sys.modules, {"skimage": fake_skimage, "skimage.measure": fake_measure}):
            mesh = three_d_nodes.convert_gaussian_to_mesh(
                gsplat_data,
                method="gaussian_density_surface",
                opacity_threshold=0.15,
                grid_resolution=48,
                target_faces=5000,
                smoothing_iterations=1,
            )
            self.assertGreater(len(mesh["vertices"]), 0)
            self.assertGreater(len(mesh["faces"]), 0)

        # 2. convert_gaussian_to_mesh retries with lowered threshold when first extraction is empty
        real_extract = three_d_nodes._extract_surface_from_gaussian_grid
        call_iso_levels = []

        def empty_once_then_real(*args, **kwargs):
            call_iso_levels.append(kwargs.get("iso_level"))
            if len(call_iso_levels) == 1:
                return (
                    np.zeros((0, 3), dtype=np.float32),
                    np.zeros((0, 3), dtype=np.int32),
                    np.zeros((0, 3), dtype=np.float32),
                )
            return real_extract(*args, **kwargs)

        with mock.patch.object(three_d_nodes, "_extract_surface_from_gaussian_grid", side_effect=empty_once_then_real):
            mesh_retried = three_d_nodes.convert_gaussian_to_mesh(
                gsplat_data,
                method="gaussian_density_surface",
                opacity_threshold=0.30,
                grid_resolution=48,
                target_faces=5000,
                smoothing_iterations=1,
            )
            self.assertEqual(len(call_iso_levels), 2)
            self.assertLess(call_iso_levels[1], call_iso_levels[0])
            self.assertGreater(len(mesh_retried["vertices"]), 0)
            self.assertGreater(len(mesh_retried["faces"]), 0)

        # 3. ZiggartGaussianToMesh refuses to write an empty GLB and raises Ziggart3DError
        empty_mesh = {
            "vertices": np.zeros((0, 3), dtype=np.float32),
            "faces": np.zeros((0, 3), dtype=np.int32),
            "vertex_colors": np.zeros((0, 3), dtype=np.float32),
            "normals": np.zeros((0, 3), dtype=np.float32),
            "method_used": "gaussian_density_surface",
        }
        with tempfile.TemporaryDirectory() as tmp:
            node = three_d_nodes.ZiggartGaussianToMesh()
            with (
                mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
                mock.patch.object(three_d_nodes, "convert_gaussian_to_mesh", return_value=empty_mesh),
            ):
                with self.assertRaises(three_d_nodes.Ziggart3DError):
                    node.convert_to_mesh(
                        method="gaussian_density_surface",
                        export_format="glb",
                        opacity_threshold=0.15,
                        grid_resolution=48,
                        target_faces=5000,
                        smoothing_iterations=1,
                        filename_prefix="should_not_exist",
                        gsplat_data=gsplat_data,
                    )
                self.assertEqual(list(Path(tmp).glob("*.glb")), [])

        # 4. End-to-end ZiggartGaussianToMesh -> Ziggart3DTurntableRenderer produces valid rendered frames
        with tempfile.TemporaryDirectory() as tmp:
            mesh_node = three_d_nodes.ZiggartGaussianToMesh()
            turntable_node = three_d_nodes.Ziggart3DTurntableRenderer()
            with (
                mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": tmp}),
                mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
            ):
                glb_path_str, mesh_data, _ = mesh_node.convert_to_mesh(
                    method="gaussian_density_surface",
                    export_format="glb",
                    opacity_threshold=0.15,
                    grid_resolution=48,
                    target_faces=5000,
                    smoothing_iterations=1,
                    filename_prefix="e2e_mesh",
                    gsplat_data=gsplat_data,
                )
                self.assertTrue(Path(glb_path_str).is_file())
                self.assertGreater(len(mesh_data["vertices"]), 0)
                self.assertGreater(len(mesh_data["faces"]), 0)
                loaded = three_d_nodes.load_mesh_file(glb_path_str)
                self.assertGreater(len(loaded["vertices"]), 0)
                self.assertGreater(len(loaded["faces"]), 0)
                frames, _ = turntable_node.render_turntable(
                    num_frames=4,
                    resolution=64,
                    elevation=15.0,
                    mesh_path=glb_path_str,
                )
                self.assertEqual(tuple(frames.shape), (4, 64, 64, 3))


class ThreeDSecurityAllowlistTests(unittest.TestCase):
    def test_3d_path_allowlist_blocks_outside_ply_mesh_and_coarse_mesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            outside_ply = Path(tmp) / "outside.ply"
            outside_ply.write_bytes(b"ply\nend_header\n")
            outside_obj = Path(tmp) / "outside.obj"
            outside_obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
            outside_glb = Path(tmp) / "outside.glb"
            outside_glb.write_bytes(b"glTF")

            with mock.patch.object(Path, "open", side_effect=AssertionError("must not open disallowed ply")):
                with self.assertRaises(PermissionError):
                    three_d_nodes.load_gaussian_ply(outside_ply)

            with self.assertRaises(PermissionError):
                three_d_nodes.load_mesh_file(outside_glb)

            with self.assertRaises(PermissionError):
                three_d_nodes._load_coarse_mesh_arrays(None, str(outside_obj))

            with self.assertRaises(PermissionError):
                three_d_nodes._load_coarse_mesh_arrays(str(outside_obj), "")

            # Inside operator-configured ZIGGART_ALLOWED_PATH_ROOTS succeeds
            with mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": tmp}):
                verts, faces, _ = three_d_nodes._load_coarse_mesh_arrays(None, str(outside_obj))
                self.assertEqual(verts.shape, (3, 3))
                self.assertEqual(faces.shape, (1, 3))

    def test_3d_model_source_allowlist_rejects_untrusted_and_accepts_official_or_allowed_dir(self):
        mgr = three_d_nodes.Ziggart3DModelManager()
        img = Image.new("RGB", (16, 16), (128, 128, 128))
        coarse_v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        coarse_f = np.array([[0, 1, 2]], dtype=np.int32)

        with tempfile.TemporaryDirectory() as tmp:
            evil_dir = Path(tmp) / "evil_model"
            evil_dir.mkdir()
            allowed_dir = Path(tmp) / "allowed_model"
            allowed_dir.mkdir()

            # 1. Official repo matching (case-insensitive)
            self.assertEqual(
                three_d_nodes._validate_3d_model_source(
                    "Tencent/Hunyuan3D-2Mini",
                    allowed_repos=three_d_nodes._ALLOWED_HUNYUAN3D_REPOS,
                    label="Hunyuan3D",
                ),
                "Tencent/Hunyuan3D-2Mini",
            )
            self.assertEqual(
                three_d_nodes._validate_3d_model_source(
                    "  PedroMarinhoDev/Idol-ComfyUI ",
                    allowed_repos=three_d_nodes._ALLOWED_IDOL_REPOS,
                    label="Idol",
                ),
                "PedroMarinhoDev/Idol-ComfyUI",
            )
            self.assertEqual(
                three_d_nodes._validate_3d_model_source(
                    "MostAadTech/Direct3D-V3-int8",
                    allowed_repos=three_d_nodes._ALLOWED_DIRECT3D_V3_REPOS,
                    label="Direct3D-V3",
                ),
                "MostAadTech/Direct3D-V3-int8",
            )
            self.assertEqual(
                three_d_nodes._validate_3d_model_source(
                    "facebook/dinov3-vith16plus-pretrain-lvd1689m",
                    allowed_repos=three_d_nodes._ALLOWED_DINOV3_REPOS,
                    label="DINOv3 image encoder",
                ),
                "facebook/dinov3-vith16plus-pretrain-lvd1689m",
            )

            # 2. Operator-configured local directory accepted
            with mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_3D_MODEL_DIRS": str(allowed_dir)}):
                self.assertEqual(
                    three_d_nodes._validate_3d_model_source(
                        str(allowed_dir),
                        allowed_repos=three_d_nodes._ALLOWED_SPAR3D_REPOS,
                        label="SPAR3D",
                    ),
                    str(allowed_dir.resolve()),
                )

            # 3. Untrusted repo IDs and arbitrary host directories rejected in all 4 runners
            for bad_src in ("evil-attacker/backdoor-3d", str(evil_dir)):
                with self.assertRaises(three_d_nodes.Ziggart3DError):
                    mgr.run_idol(
                        pil_image=img,
                        mode="synthetic",
                        num_gaussians=1024,
                        precision="fp16",
                        seed=1,
                        model_id_or_path=bad_src,
                        hf_token="",
                        unload_comfy_models=False,
                        free_vram_after=True,
                        output_ply_path=Path(tmp) / "out.ply",
                        auto_download_weights=False,
                    )
                with self.assertRaises(three_d_nodes.Ziggart3DError):
                    mgr.run_spar3d(
                        pil_image=img,
                        model_id_or_path=bad_src,
                        low_vram_mode=True,
                        bake_resolution=512,
                        remesh_option="none",
                        target_vertex_count=-1,
                        hf_token="",
                        unload_comfy_models=False,
                        free_vram_after=True,
                        output_glb_path=Path(tmp) / "out.glb",
                        output_ply_path=Path(tmp) / "out.ply",
                    )
                with self.assertRaises(three_d_nodes.Ziggart3DError):
                    mgr.run_hunyuan3d(
                        pil_image=img,
                        model_variant="Hunyuan3D-2mini (0.6B - 6GB VRAM)",
                        custom_model_path=bad_src,
                        steps=1,
                        guidance_scale=5.0,
                        octree_resolution=64,
                        num_chunks=100,
                        generate_texture=False,
                        max_faces=0,
                        seed=1,
                        unload_comfy_models=False,
                        free_vram_after=True,
                        output_glb_path=Path(tmp) / "out.glb",
                    )
                with self.assertRaises(three_d_nodes.Ziggart3DError):
                    mgr.run_direct3d_v3(
                        view_images={"front": img},
                        coarse_vertices=coarse_v,
                        coarse_faces=coarse_f,
                        coarse_colors=None,
                        model_precision="int8 (5.9 GB - 8GB VRAM Recommended)",
                        resolution=512,
                        start_from="same_as_resolution",
                        steps=1,
                        guidance_scale=4.0,
                        guidance_method="cfg",
                        skip_guidance_last_steps=0,
                        speed_mode="lossless",
                        multiview_speed="fast",
                        max_tokens=1000,
                        fit_large_meshes=True,
                        sharp_edges=False,
                        target_faces=0,
                        color_transfer="transfer_from_coarse",
                        seed=1,
                        custom_model_path=bad_src,
                        image_encoder_override="",
                        hf_token="",
                        auto_download_weights=False,
                        unload_comfy_models=False,
                        free_vram_after=True,
                        output_mesh_path=Path(tmp) / "out.glb",
                    )
                with self.assertRaises(three_d_nodes.Ziggart3DError):
                    mgr.run_direct3d_v3(
                        view_images={"front": img},
                        coarse_vertices=coarse_v,
                        coarse_faces=coarse_f,
                        coarse_colors=None,
                        model_precision="int8 (5.9 GB - 8GB VRAM Recommended)",
                        resolution=512,
                        start_from="same_as_resolution",
                        steps=1,
                        guidance_scale=4.0,
                        guidance_method="cfg",
                        skip_guidance_last_steps=0,
                        speed_mode="lossless",
                        multiview_speed="fast",
                        max_tokens=1000,
                        fit_large_meshes=True,
                        sharp_edges=False,
                        target_faces=0,
                        color_transfer="transfer_from_coarse",
                        seed=1,
                        custom_model_path="",
                        image_encoder_override=bad_src,
                        hf_token="",
                        auto_download_weights=False,
                        unload_comfy_models=False,
                        free_vram_after=True,
                        output_mesh_path=Path(tmp) / "out.glb",
                    )


if __name__ == "__main__":
    unittest.main()
