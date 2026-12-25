import base64
import importlib.util
import io
import json
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "ziggart_avatar_test"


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
avatar_nodes = load_module("avatar_nodes", "avatar_nodes.py")


def _make_humanoid_dummy_mesh() -> dict:
    """Create a simple synthetic humanoid-proportioned triangle mesh."""
    verts = []
    faces = []
    # Stack vertical rings from feet (y=-0.75) to head (y=+0.75)
    n_rings = 16
    n_seg = 12
    for r_i in range(n_rings):
        y = -0.75 + (1.50 * r_i / float(n_rings - 1))
        radius = 0.14 if abs(y) < 0.45 else 0.12
        for s_i in range(n_seg):
            ang = (2.0 * np.pi * s_i) / n_seg
            x = np.cos(ang) * radius
            z = np.sin(ang) * radius
            # Extend arms horizontally around y in [0.30, 0.44]
            if 0.30 <= y <= 0.44 and abs(np.cos(ang)) > 0.7:
                x *= 3.2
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


class AvatarModelAutoDownloadAndCacheTests(unittest.TestCase):
    def test_auto_download_once_and_reuse_cached_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_root = Path(tmp) / "models_3d_cache"
            download_calls = []

            def fake_snapshot_download(repo_id, local_dir, **kwargs):
                download_calls.append((repo_id, local_dir))
                p = Path(local_dir)
                p.mkdir(parents=True, exist_ok=True)
                (p / "model.safetensors").write_bytes(b"fake_weights_data" * 100)
                return str(p)

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.snapshot_download = fake_snapshot_download

            with (
                mock.patch.object(avatar_nodes, "get_avatar_models_root", return_value=cache_root),
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}),
                mock.patch("subprocess.run"),
            ):
                # 1st call: downloads weights and writes .ziggart_cached_manifest.json
                res1 = avatar_nodes.ensure_avatar_model_cached("hairdeck", auto_download=True)
                self.assertEqual(res1["status"], "ready")
                self.assertFalse(res1["cache_hit"])
                self.assertEqual(len(download_calls), 1)

                # 2nd call: immediately reuses cached local directory without calling snapshot_download!
                res2 = avatar_nodes.ensure_avatar_model_cached("hairdeck", auto_download=True)
                self.assertEqual(res2["status"], "ready")
                self.assertTrue(res2["cache_hit"])
                self.assertEqual(len(download_calls), 1)

                # Test ZiggartAvatarModelDownloader node
                dl_node = avatar_nodes.ZiggartAvatarModelDownloader()
                root_str, status_json = dl_node.ensure_models(
                    download_hairdeck=True,
                    download_make_it_animatable=True,
                    download_unirig=False,
                    download_birefnet_matting=False,
                    auto_download_if_missing=True,
                )
                self.assertEqual(Path(root_str), cache_root)
                parsed = json.loads(status_json)
                self.assertTrue(parsed["models"]["hairdeck"]["cache_hit"])
                self.assertEqual(parsed["models"]["make_it_animatable"]["status"], "ready")


class AvatarPipelineEndToEndTests(unittest.TestCase):
    def setUp(self):
        # Create a 128x128 synthetic character image (dark purple hair at top, peach face/body below)
        img = np.zeros((1, 128, 128, 3), dtype=np.float32)
        img[:, 16:48, 36:92, :] = [0.28, 0.14, 0.42]  # Hair crown + side locks
        img[:, 32:112, 46:82, :] = [0.92, 0.76, 0.68]  # Face & torso
        self.char_image = img

    def test_canonical_prep_and_hairdeck_generator(self):
        with tempfile.TemporaryDirectory() as tmp:
            prep_node = avatar_nodes.ZiggartAvatarCanonicalPrep()
            body_img, hair_img, hair_mask, head_crop = prep_node.prepare_avatar_inputs(
                image=self.char_image,
                head_top_ratio=0.38,
                suppress_draping_hair_on_body=True,
                target_resolution=256,
            )
            self.assertEqual(tuple(body_img.shape), (1, 256, 256, 3))
            self.assertEqual(tuple(hair_img.shape), (1, 256, 256, 3))
            self.assertEqual(tuple(hair_mask.shape), (1, 256, 256))
            self.assertEqual(tuple(head_crop.shape), (1, 512, 512, 3))

            hair_node = avatar_nodes.ZiggartHairDeckGenerator()
            with (
                mock.patch.object(avatar_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
                mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
            ):
                hair_data, glb_path, preview = hair_node.generate_hair(
                    image=hair_img,
                    style_preset="twin_tails",
                    num_strands=24,
                    segments_per_strand=8,
                    auto_download_weights=False,
                    hair_mask=hair_mask,
                )
                self.assertTrue(Path(glb_path).is_file())
                self.assertEqual(hair_data["num_strands"], 24)
                self.assertEqual(len(hair_data["spring_chains"]), 24)
                self.assertGreater(len(hair_data["vertices"]), 200)
                self.assertEqual(tuple(preview.shape), (1, 512, 512, 3))

    def test_auto_rigger_blendshapes_vrm_export_and_live_studio(self):
        mesh_data = _make_humanoid_dummy_mesh()
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": tmp}),
                mock.patch.object(avatar_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
                mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
            ):
                # 1. Auto-Rig
                rigger = avatar_nodes.ZiggartAutoRigger()
                rigged_mesh, rigged_glb, skel_prev = rigger.rig_character(
                    mesh_data=mesh_data,
                    rig_backend="geometric_capsule_heat",
                    skinning_smoothness=0.08,
                    auto_download_weights=False,
                )
                self.assertTrue(Path(rigged_glb).is_file())
                self.assertEqual(len(rigged_mesh["bone_names"]), 25)
                self.assertEqual(rigged_mesh["joints_0"].shape, (len(mesh_data["vertices"]), 4))
                self.assertEqual(rigged_mesh["weights_0"].shape, (len(mesh_data["vertices"]), 4))
                np.testing.assert_allclose(rigged_mesh["weights_0"].sum(axis=-1), 1.0, atol=1e-4)

                # 2. Build Facial BlendShapes
                bs_node = avatar_nodes.ZiggartFacialBlendshapeBuilder()
                rigged_with_bs, bs_sheet = bs_node.build_blendshapes(
                    rigged_mesh=rigged_mesh,
                    expression_strength=1.2,
                    include_fun_cartoon_morphs=True,
                )
                self.assertIn("aa", rigged_with_bs["morph_targets"])
                self.assertIn("blink", rigged_with_bs["morph_targets"])
                self.assertIn("happy", rigged_with_bs["morph_targets"])
                self.assertIn("chibi_big_head", rigged_with_bs["morph_targets"])
                self.assertEqual(tuple(bs_sheet.shape), (1, 512, 512, 3))

                # 3. Generate HairDeck hair & Assemble VRM 1.0 Avatar with Cat Ears
                hair_node = avatar_nodes.ZiggartHairDeckGenerator()
                hair_data, _, _ = hair_node.generate_hair(
                    image=self.char_image,
                    style_preset="anime_layered",
                    num_strands=16,
                    segments_per_strand=6,
                    auto_download_weights=False,
                )

                assembler = avatar_nodes.ZiggartVRMAssembler()
                avatar_data, vrm_path_str, vrm_preview = assembler.assemble_vrm(
                    rigged_mesh=rigged_with_bs,
                    avatar_title="Unit Test VTuber",
                    avatar_author="Ziggart",
                    export_extension="vrm",
                    hair_data=hair_data,
                    accessory="cat_ears",
                )
                vrm_path = Path(vrm_path_str)
                self.assertTrue(vrm_path.is_file())
                self.assertEqual(vrm_path.suffix, ".vrm")

                # Validate binary glTF 2.0 + VRMC_vrm + VRMC_springBone structure
                with vrm_path.open("rb") as f:
                    magic, version, total_len = struct.unpack("<4sII", f.read(12))
                    json_len, json_type = struct.unpack("<I4s", f.read(8))
                    json_payload = json.loads(f.read(json_len).decode("utf-8"))

                self.assertEqual(magic, b"glTF")
                self.assertEqual(version, 2)
                self.assertEqual(total_len, vrm_path.stat().st_size)
                self.assertEqual(json_type, b"JSON")
                self.assertIn("VRMC_vrm", json_payload["extensions"])
                self.assertIn("VRMC_springBone", json_payload["extensions"])
                self.assertGreater(len(json_payload["extensions"]["VRMC_springBone"]["springs"]), 16)
                self.assertGreater(len(json_payload["extensions"]["VRMC_springBone"].get("colliders", [])), 0)
                self.assertGreaterEqual(len(json_payload["skins"][0]["joints"]), 25)
                # Hair vertices (after body vertices) must have positive skin weights on spring-bone joints (>= 25)
                self.assertTrue(np.any(avatar_data["joints_0"] >= 25))

                # 4. Fun FX Node
                fx_node = avatar_nodes.ZiggartAvatarFunFX()
                avatar_fx, fx_json = fx_node.apply_fun_fx(
                    avatar_data=avatar_data,
                    physics_preset="Zero-Gravity Space Hair",
                    add_accessory="keep_existing",
                )
                self.assertIn("Zero-Gravity Space Hair", fx_json)

                # 5. Interactive VRM Pose & Live Webcam Mocap Studio Node
                # Simulate browser Live Webcam frame + pose capture sync
                buf = io.BytesIO()
                Image.new("RGBA", (128, 128), (40, 220, 120, 255)).save(buf, format="PNG")
                uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
                avatar_nodes.store_live_studio_capture(
                    "unit_test_session",
                    {
                        "rotations": {"head": [12.0, -18.0, 5.0]},
                        "expressions": {"aa": 0.85, "happy": 0.9},
                        "frame_data_uri": uri,
                    },
                )

                studio = avatar_nodes.ZiggartVRMPoseAndMocapStudio()
                rgb, mask, depth, normal, openpose, out_vrm = studio.execute_studio(
                    studio_mode="Live Webcam Mocap Capture (Browser Studio)",
                    pose_preset="Peace Sign ✌️ (Kawaii / VTuber)",
                    background_mode="dark_studio",
                    resolution=128,
                    session_id="unit_test_session",
                    avatar_data=avatar_fx,
                )
                self.assertEqual(tuple(rgb.shape), (1, 128, 128, 3))
                self.assertEqual(tuple(mask.shape), (1, 128, 128))
                self.assertEqual(tuple(depth.shape), (1, 128, 128, 3))
                self.assertEqual(tuple(normal.shape), (1, 128, 128, 3))
                self.assertEqual(tuple(openpose.shape), (1, 128, 128, 3))
                self.assertEqual(out_vrm, vrm_path_str)

                # 6. Verify loading .vrm directly from disk when avatar_data is None
                rgb2, mask2, _, _, _, out_vrm2 = studio.execute_studio(
                    studio_mode="Pose Preset / Manual Sliders",
                    pose_preset="Wave Hello 👋 (Friendly Streamer)",
                    resolution=128,
                    avatar_data=None,
                    vrm_or_glb_path=vrm_path_str,
                )
                self.assertEqual(tuple(rgb2.shape), (1, 128, 128, 3))
                self.assertEqual(tuple(mask2.shape), (1, 128, 128))
                self.assertEqual(out_vrm2, vrm_path_str)

    def test_avatar_model_path_allowlist_and_root_translation(self):
        # 1. Verify _is_allowed_avatar_model_path blocks arbitrary host paths and non-model extensions
        inside_glb = (ROOT / "dummy_avatar.glb").resolve()
        inside_gltf = (ROOT / "dummy_avatar.gltf").resolve()
        inside_py = (ROOT / "avatar_nodes.py").resolve()
        self.assertTrue(avatar_nodes._is_allowed_avatar_model_path(inside_glb))
        self.assertTrue(avatar_nodes._is_allowed_avatar_model_path(inside_gltf))
        self.assertFalse(avatar_nodes._is_allowed_avatar_model_path(inside_py))
        with tempfile.TemporaryDirectory() as tmp:
            outside_glb = Path(tmp).resolve() / "secret.glb"
            outside_vrm = Path(tmp).resolve() / "secret.vrm"
            outside_glb.write_bytes(b"glb")
            outside_vrm.write_bytes(b"vrm")
            self.assertFalse(avatar_nodes._is_allowed_avatar_model_path(outside_glb))
            self.assertFalse(avatar_nodes._is_allowed_avatar_model_path(outside_vrm))
            with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("must not read disallowed file")):
                with self.assertRaises(PermissionError):
                    avatar_nodes.load_vrm_or_glb_avatar(outside_glb)
                with self.assertRaises(PermissionError):
                    avatar_nodes.load_vrm_or_glb_avatar(outside_vrm)
            asm = avatar_nodes.ZiggartVRMAssembler()
            with self.assertRaises(PermissionError):
                asm.assemble_vrm(rigged_glb_path=str(outside_glb))
            with self.assertRaises(PermissionError):
                asm.assemble_vrm(rigged_mesh=_make_humanoid_dummy_mesh(), hair_glb_path=str(outside_glb))

        # 2. Verify evaluate_avatar_pose_and_physics applies root_translation
        mesh_data = _make_humanoid_dummy_mesh()
        rigged = avatar_nodes.auto_rig_humanoid_mesh(mesh_data)
        state_zero = avatar_nodes.evaluate_avatar_pose_and_physics(
            rigged, root_translation=(0.0, 0.0, 0.0)
        )
        state_shifted = avatar_nodes.evaluate_avatar_pose_and_physics(
            rigged, root_translation=(1.25, -0.5, 2.0)
        )
        expected_delta = np.array([1.25, -0.5, 2.0], dtype=np.float32)
        np.testing.assert_allclose(
            state_shifted["vertices"] - state_zero["vertices"],
            np.broadcast_to(expected_delta, state_zero["vertices"].shape),
            atol=1e-4,
        )
        np.testing.assert_allclose(
            state_shifted["world_bone_positions"] - state_zero["world_bone_positions"],
            np.broadcast_to(expected_delta, state_zero["world_bone_positions"].shape),
            atol=1e-4,
        )


def _read_glb_json(glb_path: Path) -> dict:
    raw = glb_path.read_bytes()
    json_len, _ = struct.unpack_from("<I4s", raw, 12)
    return json.loads(raw[20 : 20 + json_len].decode("utf-8"))


class AvatarRegressionFixesTests(unittest.TestCase):
    def test_h30_bind_rotation_scale_roundtrip_and_ibm_identity(self):
        # Build a 2-bone skinned GLB with non-identity bind rotation (45 deg Z) and scale (1.2, 0.8, 1.0)
        q_rot = np.array([0.0, 0.0, np.sin(np.pi / 8.0), np.cos(np.pi / 8.0)], dtype=np.float32)
        s_vec = np.array([1.2, 0.8, 1.0], dtype=np.float32)
        m_root = avatar_nodes._trs_to_mat4([0.0, 0.5, 0.0], q_rot, s_vec)
        m_child_local = avatar_nodes._trs_to_mat4([0.2, 0.3, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0])
        m_child_world = m_root @ m_child_local

        ibm_root = np.linalg.inv(m_root).astype(np.float32)
        ibm_child = np.linalg.inv(m_child_world).astype(np.float32)

        verts = np.array(
            [[-0.1, 0.4, 0.0], [0.1, 0.4, 0.0], [0.0, 0.9, 0.0]],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        joints_0 = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]], dtype=np.uint16)
        weights_0 = np.array([[1.0, 0.0, 0.0, 0.0]] * 3, dtype=np.float32)

        avatar_in = {
            "vertices": verts,
            "faces": faces,
            "vertex_colors": np.full((3, 3), 0.8, dtype=np.float32),
            "bone_names": ["hips", "head"],
            "bone_parents": [-1, 0],
            "bone_positions": np.stack([m_root[:3, 3], m_child_world[:3, 3]], axis=0),
            "local_translations": np.array([[0.0, 0.5, 0.0], [0.2, 0.3, 0.0]], dtype=np.float32),
            "local_rotations": np.stack([q_rot, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)], axis=0),
            "local_scales": np.stack([s_vec, np.ones(3, dtype=np.float32)], axis=0),
            "local_bind_matrices": np.stack([m_root, m_child_local], axis=0),
            "joints_0": joints_0,
            "weights_0": weights_0,
            "inverse_bind_matrices": np.stack([ibm_root, ibm_child], axis=0),
            "morph_targets": {},
        }

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": tmp}):
            p1 = Path(tmp) / "bind_rot.vrm"
            avatar_nodes.export_vrm_avatar_file(p1, avatar_in)
            gltf1 = _read_glb_json(p1)
            np.testing.assert_allclose(gltf1["nodes"][1]["rotation"], q_rot, atol=1e-5)
            np.testing.assert_allclose(gltf1["nodes"][1]["scale"], s_vec, atol=1e-5)

            loaded = avatar_nodes.load_vrm_or_glb_avatar(p1)
            self.assertIsNotNone(loaded)
            np.testing.assert_allclose(loaded["local_rotations"][0], q_rot, atol=1e-5)
            np.testing.assert_allclose(loaded["local_scales"][0], s_vec, atol=1e-5)

            # Verify M_world @ IBM == I at bind pose
            _, _, _, bind_mats = avatar_nodes._resolve_bind_trs_and_matrices(
                loaded, 2, loaded["local_translations"]
            )
            w_mats, _ = avatar_nodes._compute_fk_world_matrices(loaded["bone_parents"], bind_mats)
            for b_i in range(2):
                np.testing.assert_allclose(
                    w_mats[b_i] @ loaded["inverse_bind_matrices"][b_i],
                    np.eye(4, dtype=np.float32),
                    atol=1e-4,
                )

            # Evaluate in bind pose -> vertices must match rest pose exactly
            posed_rest = avatar_nodes.evaluate_avatar_pose_and_physics(loaded)
            np.testing.assert_allclose(posed_rest["vertices"], verts, atol=1e-4)

            # Save again and ensure rotation/scale survive second round-trip
            p2 = Path(tmp) / "bind_rot_rt.vrm"
            avatar_nodes.export_vrm_avatar_file(p2, loaded)
            gltf2 = _read_glb_json(p2)
            np.testing.assert_allclose(gltf2["nodes"][1]["rotation"], q_rot, atol=1e-5)
            np.testing.assert_allclose(gltf2["nodes"][1]["scale"], s_vec, atol=1e-5)

    def test_h31_topological_fk_child_before_parent_and_cycle_guard(self):
        # Child (index 0: 'head') appears BEFORE its parent (index 1: 'hips')
        verts = np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        avatar_unordered = {
            "vertices": verts,
            "faces": faces,
            "vertex_colors": np.full((3, 3), 0.7, dtype=np.float32),
            "bone_names": ["head", "hips"],
            "bone_parents": [1, -1],
            "bone_positions": np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
            "local_translations": np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
            "joints_0": np.zeros((3, 4), dtype=np.uint16),
            "weights_0": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (3, 1)),
            "inverse_bind_matrices": np.array(
                [
                    [[1, 0, 0, 0], [0, 1, 0, -1], [0, 0, 1, 0], [0, 0, 0, 1]],
                    np.eye(4, dtype=np.float32),
                ],
                dtype=np.float32,
            ),
        }
        posed = avatar_nodes.evaluate_avatar_pose_and_physics(
            avatar_unordered,
            bone_rotations_deg={"hips": [0.0, 0.0, 90.0]},
            root_translation=[1.0, 0.0, 0.0],
        )
        # Rotating hips +90 deg around Z sends head local [0, 1, 0] -> [-1, 0, 0], plus root [1, 0, 0] -> [0, 0, 0]
        np.testing.assert_allclose(posed["world_bone_positions"][1], [1.0, 0.0, 0.0], atol=1e-4)
        np.testing.assert_allclose(posed["world_bone_positions"][0], [0.0, 0.0, 0.0], atol=1e-4)

        # Cycle guard: cyclic bone_parents=[1, 0] must terminate cleanly without hanging
        avatar_cycle = {**avatar_unordered, "bone_parents": [1, 0]}
        posed_cycle = avatar_nodes.evaluate_avatar_pose_and_physics(avatar_cycle)
        self.assertEqual(posed_cycle["world_bone_positions"].shape, (2, 3))

    def test_h32_hair_extras_persisted_and_no_spring_joint_duplication_on_roundtrip(self):
        mesh = _make_humanoid_dummy_mesh()
        rigged = avatar_nodes.auto_rig_humanoid_mesh(mesh)
        char_img = Image.new("RGB", (64, 64), (160, 90, 210))
        hair = avatar_nodes.generate_stylized_hair_cards_and_chains(char_img, num_strands=4, segments_per_strand=3)

        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": tmp}),
                mock.patch.object(avatar_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
                mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
            ):
                assembler = avatar_nodes.ZiggartVRMAssembler()
                av_data, vrm_p1, _ = assembler.assemble_vrm(
                    rigged_mesh=rigged,
                    hair_data=hair,
                    export_extension="vrm",
                    filename_prefix="rt_test",
                )
                g1 = _read_glb_json(Path(vrm_p1))
                self.assertEqual(g1["extras"]["hair_vertex_start"], av_data["hair_vertex_start"])
                self.assertEqual(g1["extras"]["hair_vertex_count"], av_data["hair_vertex_count"])

                loaded = avatar_nodes.load_vrm_or_glb_avatar(vrm_p1)
                self.assertEqual(loaded["hair_vertex_start"], av_data["hair_vertex_start"])
                self.assertEqual(loaded["hair_vertex_count"], av_data["hair_vertex_count"])

                vrm_p2 = Path(tmp) / "rt_test_2.vrm"
                avatar_nodes.export_vrm_avatar_file(vrm_p2, loaded)
                g2 = _read_glb_json(vrm_p2)
                self.assertEqual(len(g2["skins"][0]["joints"]), len(g1["skins"][0]["joints"]))
                self.assertEqual(len(g2["nodes"]), len(g1["nodes"]))
                ibm_acc1 = g1["accessors"][g1["skins"][0]["inverseBindMatrices"]]["count"]
                ibm_acc2 = g2["accessors"][g2["skins"][0]["inverseBindMatrices"]]["count"]
                self.assertEqual(ibm_acc2, ibm_acc1)

    def test_m3_auth_fail_closed_and_streaming_413(self):
        import asyncio

        # 1. Fallback auth rejects empty remote ""
        fake_req_empty = types.SimpleNamespace(remote="", headers={})
        with mock.patch.dict(sys.modules, {f"{PACKAGE}.ziggart.core.http_auth": None, "ziggart.core.http_auth": None}):
            if avatar_nodes.web is not None:
                resp = avatar_nodes._require_avatar_route_auth(fake_req_empty)
                self.assertIsNotNone(resp)
                self.assertEqual(resp.status, 403)
            else:
                fake_web = types.SimpleNamespace(
                    json_response=lambda payload, status=200: types.SimpleNamespace(payload=payload, status=status)
                )
                with mock.patch.object(avatar_nodes, "web", fake_web):
                    resp = avatar_nodes._require_avatar_route_auth(fake_req_empty)
                    self.assertEqual(resp.status, 403)

        # 2. Streaming payload cap blocks chunked >4MB transfer via request.content.read(_STUDIO_MAX_PAYLOAD_BYTES + 1)
        routes_reg = {}

        class FakeRoutes:
            def post(self, path):
                def dec(fn):
                    routes_reg[("POST", path)] = fn
                    return fn
                return dec

            def get(self, path):
                def dec(fn):
                    routes_reg[("GET", path)] = fn
                    return fn
                return dec

        fake_ps = types.SimpleNamespace(instance=types.SimpleNamespace(routes=FakeRoutes()))
        fake_web = types.SimpleNamespace(
            json_response=lambda payload, status=200: types.SimpleNamespace(payload=payload, status=status),
            Response=lambda status=200, text="": types.SimpleNamespace(status=status, text=text),
            FileResponse=lambda path="": types.SimpleNamespace(path=path),
        )
        with mock.patch.dict(
            sys.modules,
            {"server": types.SimpleNamespace(PromptServer=fake_ps), "aiohttp": types.SimpleNamespace(web=fake_web)},
        ):
            mod_http = load_module("avatar_nodes_http_test", "avatar_nodes.py")

        handler = routes_reg[("POST", "/ziggart/avatar/sync_capture")]
        read_calls = []

        class FakeContent:
            async def read(self, n):
                read_calls.append(n)
                return b"x" * (mod_http._STUDIO_MAX_PAYLOAD_BYTES + 1)

        class FakeRequest:
            remote = "127.0.0.1"
            headers = {}
            content_length = None  # Simulate chunked transfer
            content = FakeContent()

            async def read(self):
                raise AssertionError("request.read() must not be called for unbounded streaming")

        resp = asyncio.run(handler(FakeRequest()))
        self.assertEqual(resp.status, 413)
        self.assertEqual(read_calls, [mod_http._STUDIO_MAX_PAYLOAD_BYTES + 1])

    def test_m31_m33_studio_overrides_normal_xform_plain_hair_and_assembler_remapping(self):
        # 1. ZiggartVRMPoseAndMocapStudio: explicit webcam_pose_json honored in Pose Preset mode,
        #    Live Webcam multi-frame batching, and t_sec = f_idx / fps.
        mesh = _make_humanoid_dummy_mesh()
        rigged = avatar_nodes.auto_rig_humanoid_mesh(mesh)
        studio = avatar_nodes.ZiggartVRMPoseAndMocapStudio()
        captured_calls = []
        orig_eval = avatar_nodes.evaluate_avatar_pose_and_physics

        def spy_eval(*args, **kwargs):
            captured_calls.append((kwargs.get("bone_rotations_deg"), kwargs.get("expression_weights"), kwargs.get("time_sec")))
            return orig_eval(*args, **kwargs)

        with mock.patch.object(avatar_nodes, "evaluate_avatar_pose_and_physics", side_effect=spy_eval):
            rgb, _, _, _, _, _ = studio.execute_studio(
                studio_mode="Pose Preset / Manual Sliders",
                pose_preset="T-Pose (Canonical)",
                resolution=128,
                avatar_data=rigged,
                webcam_pose_json=json.dumps({"rotations": {"head": [15.0, -10.0, 5.0]}, "expressions": {"aa": 0.75}}),
            )
            self.assertEqual(tuple(rgb.shape), (1, 128, 128, 3))
            self.assertEqual(captured_calls[-1][0]["head"], [15.0, -10.0, 5.0])
            self.assertEqual(captured_calls[-1][1]["aa"], 0.75)

            captured_calls.clear()
            mocap_seq = {
                "fps": 20.0,
                "bone_rotations_deg": [{"head": [1.0, 0.0, 0.0]}, {"head": [2.0, 0.0, 0.0]}, {"head": [3.0, 0.0, 0.0]}],
                "root_translations": [[0.0, 0.0, 0.0]] * 3,
            }
            rgb_live, _, _, _, _, _ = studio.execute_studio(
                studio_mode="Live Webcam Mocap Capture (Browser Studio)",
                resolution=128,
                avatar_data=rigged,
                mocap_data=mocap_seq,
            )
            self.assertEqual(tuple(rgb_live.shape), (3, 128, 128, 3))
            self.assertAlmostEqual(captured_calls[1][2], 1.0 / 20.0, places=5)
            self.assertAlmostEqual(captured_calls[2][2], 2.0 / 20.0, places=5)

        # 2. load_vrm_or_glb_avatar: inverse-transpose normals on non-uniform scale & no synthetic rig overwrite
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"ZIGGART_ALLOWED_PATH_ROOTS": tmp}):
            # Build a minimal unskinned GLB with non-uniform scale node [2, 1, 1] and JOINTS_0/WEIGHTS_0 (no skins)
            v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            n = np.full((3, 3), [1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0], dtype=np.float32)
            idx = np.array([0, 1, 2], dtype=np.uint32)
            j_raw = np.full((3, 4), 19, dtype=np.uint16)
            w_raw = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (3, 1))
            blob = v.tobytes() + n.tobytes() + idx.tobytes() + j_raw.tobytes() + w_raw.tobytes()
            off_n = v.nbytes
            off_i = off_n + n.nbytes
            off_j = off_i + idx.nbytes
            off_w = off_j + j_raw.nbytes
            gltf_unskinned = {
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"name": "ScaledMesh", "mesh": 0, "scale": [2.0, 1.0, 1.0]}],
                "meshes": [{
                    "primitives": [{
                        "attributes": {"POSITION": 0, "NORMAL": 1, "JOINTS_0": 3, "WEIGHTS_0": 4},
                        "indices": 2,
                    }]
                }],
                "buffers": [{"byteLength": len(blob)}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": v.nbytes},
                    {"buffer": 0, "byteOffset": off_n, "byteLength": n.nbytes},
                    {"buffer": 0, "byteOffset": off_i, "byteLength": idx.nbytes},
                    {"buffer": 0, "byteOffset": off_j, "byteLength": j_raw.nbytes},
                    {"buffer": 0, "byteOffset": off_w, "byteLength": w_raw.nbytes},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5125, "count": 3, "type": "SCALAR"},
                    {"bufferView": 3, "componentType": 5123, "count": 3, "type": "VEC4"},
                    {"bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC4"},
                ],
            }
            jb = json.dumps(gltf_unskinned).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_p = Path(tmp) / "scaled_unskinned.glb"
            glb_p.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(blob))
                + struct.pack("<I4s", len(jb), b"JSON") + jb
                + struct.pack("<I4s", len(blob), b"BIN\x00") + blob
            )
            loaded_plain = avatar_nodes.load_vrm_or_glb_avatar(glb_p, auto_rig_if_unskinned=False)
            expected_n = np.array([0.5, 1.0, 0.0], dtype=np.float32)
            expected_n /= np.linalg.norm(expected_n)
            np.testing.assert_allclose(loaded_plain["normals"][0], expected_n, atol=1e-4)

            loaded_u = avatar_nodes.load_vrm_or_glb_avatar(glb_p)
            # Synthetic rig joints_0 must NOT be overwritten by all-19 primitive JOINTS_0
            self.assertFalse(np.all(loaded_u["joints_0"][:, 0] == 19))

            # 3. Plain hair .glb loaded in ZiggartVRMAssembler must NOT trigger auto_rig_humanoid_mesh
            plain_hair_glb = Path(tmp) / "plain_hair.glb"
            three_d_nodes.export_mesh_file(
                plain_hair_glb,
                np.array([[0.0, 0.6, 0.0], [0.1, 0.6, 0.0], [0.05, 0.5, 0.0]], dtype=np.float32),
                np.array([[0, 1, 2]], dtype=np.int32),
                np.full((3, 4), [0.4, 0.2, 0.8, 1.0], dtype=np.float32),  # RGBA vertex_colors
            )
            with (
                mock.patch.object(avatar_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
                mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
                mock.patch.object(avatar_nodes, "auto_rig_humanoid_mesh", side_effect=AssertionError("Should not auto-rig plain hair")),
            ):
                asm = avatar_nodes.ZiggartVRMAssembler()
                av_rgba, out_vrm, _ = asm.assemble_vrm(
                    rigged_mesh=rigged,
                    hair_glb_path=str(plain_hair_glb),
                    filename_prefix="plain_hair_test",
                )
                self.assertEqual(av_rgba["vertex_colors"].shape[1], 3)
                self.assertTrue(Path(out_vrm).is_file())

            # 4. Attachment joints_0 remapped against base_spring_skin_idx
            att_pre = {
                "vertices": np.array([[0.0, 0.6, 0.0], [0.05, 0.5, 0.0], [0.1, 0.4, 0.0]], dtype=np.float32),
                "faces": np.array([[0, 1, 2]], dtype=np.int32),
                "vertex_colors": np.full((3, 4), 0.5, dtype=np.float32),
                "joints_0": np.array([[0, 1, 0, 0]] * 3, dtype=np.uint16),
                "weights_0": np.array([[0.6, 0.4, 0.0, 0.0]] * 3, dtype=np.float32),
                "spring_chains": [
                    {"name": "strand_a", "parent_bone": "head", "joints": [[0.0, 0.6, 0.0], [0.0, 0.4, 0.0]]}
                ],
            }
            with (
                mock.patch.object(avatar_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
                mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=Path(tmp)),
            ):
                av_remap, _, _ = avatar_nodes.ZiggartVRMAssembler().assemble_vrm(
                    rigged_mesh=rigged,
                    hair_data=att_pre,
                    filename_prefix="remap_test",
                )
                self.assertTrue(np.all(av_remap["joints_0"][-3:, 0] == 25))
                self.assertTrue(np.all(av_remap["joints_0"][-3:, 1] == 26))

            # 5. export_vrm_avatar_file skeleton root_bone_nodes[0] and out-of-bounds p_idx guard
            av_oob = {
                "vertices": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
                "faces": np.array([[0, 1, 2]], dtype=np.int32),
                "vertex_colors": None,
                "bone_names": ["child_b", "hips"],
                "bone_parents": [99, -1],
                "bone_positions": np.zeros((2, 3), dtype=np.float32),
                "local_translations": np.zeros((2, 3), dtype=np.float32),
                "joints_0": np.zeros((3, 4), dtype=np.uint16),
                "weights_0": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (3, 1)),
                "inverse_bind_matrices": np.broadcast_to(np.eye(4, dtype=np.float32), (2, 4, 4)).copy(),
            }
            p_oob = Path(tmp) / "oob.vrm"
            avatar_nodes.export_vrm_avatar_file(p_oob, av_oob)
            g_oob = _read_glb_json(p_oob)
            self.assertEqual(g_oob["skins"][0]["skeleton"], 1)  # root_bone_nodes[0]

            av_zero_bones = {
                **av_oob,
                "bone_names": [],
                "bone_parents": [],
                "bone_positions": np.zeros((0, 3), dtype=np.float32),
                "local_translations": np.zeros((0, 3), dtype=np.float32),
                "inverse_bind_matrices": np.zeros((0, 4, 4), dtype=np.float32),
            }
            p_zb = Path(tmp) / "zero_bones.vrm"
            avatar_nodes.export_vrm_avatar_file(p_zb, av_zero_bones)
            g_zb = _read_glb_json(p_zb)
            self.assertNotIn("skins", g_zb)

    def test_l11_cache_empty_status_zero_verts_winding_and_bobblehead(self):
        # 1. Empty directory status == "empty_or_incomplete"
        with tempfile.TemporaryDirectory() as tmp:
            cache_root = Path(tmp) / "empty_cache"
            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.snapshot_download = lambda **kwargs: Path(kwargs["local_dir"]).mkdir(parents=True, exist_ok=True)
            with (
                mock.patch.object(avatar_nodes, "get_avatar_models_root", return_value=cache_root),
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}),
                mock.patch("subprocess.run"),
            ):
                res = avatar_nodes.ensure_avatar_model_cached("hairdeck", auto_download=True)
                self.assertEqual(res["status"], "empty_or_incomplete")

        # 2. None vertex_colors and 0-vertex mesh guards
        mesh = _make_humanoid_dummy_mesh()
        mesh_none_cols = {**mesh, "vertex_colors": None}
        rigged_none = avatar_nodes.auto_rig_humanoid_mesh(mesh_none_cols)
        self.assertEqual(rigged_none["vertex_colors"].shape, (len(mesh["vertices"]), 3))

        with self.assertRaises(ValueError):
            avatar_nodes.auto_rig_humanoid_mesh(
                {"vertices": np.zeros((0, 3), dtype=np.float32), "faces": np.zeros((0, 3), dtype=np.int32)}
            )

        empty_avatar = {
            **rigged_none,
            "vertices": np.zeros((0, 3), dtype=np.float32),
            "faces": np.zeros((0, 3), dtype=np.int32),
            "vertex_colors": None,
            "joints_0": np.zeros((0, 4), dtype=np.uint16),
            "weights_0": np.zeros((0, 4), dtype=np.float32),
        }
        posed_empty = avatar_nodes.evaluate_avatar_pose_and_physics(empty_avatar)
        self.assertEqual(len(posed_empty["vertices"]), 0)
        passes_empty = avatar_nodes.render_avatar_multipass(posed_empty, resolution=128)
        self.assertEqual(passes_empty["rgb"].shape, (128, 128, 3))

        # 3. Mirrored sx < 0 winding reversal on cat_ears and demon_horns
        for kind in ("cat_ears", "demon_horns"):
            acc = avatar_nodes.generate_avatar_accessory_mesh(kind)
            v = acc["vertices"]
            f = acc["faces"]
            # Check outward orientation of first 3 side triangles of left vs right half
            for start_tri in (0, len(f) // 2):
                half_faces = f[start_tri : start_tri + 3]
                center = v[half_faces].mean(axis=(0, 1))
                for tri in half_faces:
                    e1 = v[tri[1]] - v[tri[0]]
                    e2 = v[tri[2]] - v[tri[0]]
                    tri_n = np.cross(e1, e2)
                    tri_c = v[tri].mean(axis=0)
                    self.assertGreater(float(np.dot(tri_n, tri_c - center)), 0.0)

        # 4. Bobblehead Chibi physics preset produces distinct hair sway
        char_img = Image.new("RGB", (64, 64), (160, 90, 210))
        hair = avatar_nodes.generate_stylized_hair_cards_and_chains(char_img, num_strands=4, segments_per_strand=3)
        av_hair = {
            **rigged_none,
            "vertices": np.vstack([rigged_none["vertices"], hair["vertices"]]),
            "faces": np.vstack([rigged_none["faces"], hair["faces"] + len(rigged_none["vertices"])]),
            "vertex_colors": np.vstack([rigged_none["vertex_colors"], hair["vertex_colors"]]),
            "joints_0": np.vstack([rigged_none["joints_0"], np.full((len(hair["vertices"]), 4), 5, dtype=np.uint16)]),
            "weights_0": np.vstack([rigged_none["weights_0"], np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (len(hair["vertices"]), 1))]),
            "hair_vertex_start": len(rigged_none["vertices"]),
            "hair_vertex_count": len(hair["vertices"]),
        }
        st_norm = avatar_nodes.evaluate_avatar_pose_and_physics(av_hair, physics_preset="Normal", time_sec=0.2)
        st_bobb = avatar_nodes.evaluate_avatar_pose_and_physics(av_hair, physics_preset="Bobblehead Chibi", time_sec=0.2)
        self.assertGreater(float(np.max(np.abs(st_bobb["vertices"] - st_norm["vertices"]))), 1e-4)


if __name__ == "__main__":
    unittest.main()
