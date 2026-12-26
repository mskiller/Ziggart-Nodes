from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "ziggart_mocap_test"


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
mocap_nodes = load_module("mocap_nodes", "mocap_nodes.py")

MOCAP_MODEL_REGISTRY = mocap_nodes.MOCAP_MODEL_REGISTRY
axis_angle_to_rotation_matrix = mocap_nodes.axis_angle_to_rotation_matrix
rotation_matrix_to_euler_angles_zyx = mocap_nodes.rotation_matrix_to_euler_angles_zyx
retarget_smplh_to_vrm = mocap_nodes.retarget_smplh_to_vrm
run_flowhmr_motion_extraction = mocap_nodes.run_flowhmr_motion_extraction
export_mocap_to_bvh = mocap_nodes.export_mocap_to_bvh
is_mocap_model_cached = mocap_nodes.is_mocap_model_cached
ZiggartFlowHMRModelLoader = mocap_nodes.ZiggartFlowHMRModelLoader
ZiggartFlowHMRWebcamCapture = mocap_nodes.ZiggartFlowHMRWebcamCapture
ZiggartFlowHMRVideoExtractor = mocap_nodes.ZiggartFlowHMRVideoExtractor
ZiggartMocapRetargetVRM = mocap_nodes.ZiggartMocapRetargetVRM
ZiggartAvatarMocapDrive = mocap_nodes.ZiggartAvatarMocapDrive
ZiggartMocapExporter = mocap_nodes.ZiggartMocapExporter

generate_stylized_hair_cards_and_chains = avatar_nodes.generate_stylized_hair_cards_and_chains
auto_rig_humanoid_mesh = avatar_nodes.auto_rig_humanoid_mesh
build_avatar_facial_blendshapes = avatar_nodes.build_avatar_facial_blendshapes
ZiggartVRMPoseAndMocapStudio = avatar_nodes.ZiggartVRMPoseAndMocapStudio


def test_mocap_model_registry_and_cache_paths():
    assert "motius_flowhmr_base" in MOCAP_MODEL_REGISTRY
    assert "flowhmr_latest" in MOCAP_MODEL_REGISTRY
    cached, target_dir, _ = is_mocap_model_cached("motius_flowhmr_base")
    assert isinstance(target_dir, Path)
    assert target_dir.name == "flowhmr_base"


def test_axis_angle_and_euler_conversions():
    # Identity rotation
    zero_vec = np.zeros(3, dtype=np.float32)
    R_ident = axis_angle_to_rotation_matrix(zero_vec)
    assert np.allclose(R_ident, np.eye(3), atol=1e-5)
    pitch, yaw, roll = rotation_matrix_to_euler_angles_zyx(R_ident)
    assert abs(pitch) < 1e-4 and abs(yaw) < 1e-4 and abs(roll) < 1e-4

    # 90 degrees around X-axis (Pitch = 90 deg)
    rx = np.array([math.pi / 2.0, 0.0, 0.0], dtype=np.float32)
    Rx = axis_angle_to_rotation_matrix(rx)
    p_x, y_x, r_x = rotation_matrix_to_euler_angles_zyx(Rx)
    assert np.isclose(p_x, 90.0, atol=1e-3)
    assert np.isclose(y_x, 0.0, atol=1e-3)
    assert np.isclose(r_x, 0.0, atol=1e-3)


def test_retarget_smplh_to_vrm_ground_snap_and_bones():
    num_frames = 10
    dummy_smplh = np.zeros((num_frames, 52, 3), dtype=np.float32)
    dummy_trans = np.zeros((num_frames, 3), dtype=np.float32)
    dummy_trans[:, 1] = -0.15  # Negative root position (penetrating ground)

    # Set some rotations on leftUpperArm (index 16) and hips (index 0)
    dummy_smplh[:, 16] = [0.3, 0.0, 0.0]
    dummy_smplh[:, 0] = [0.0, 0.1, 0.0]

    vrm_mocap = retarget_smplh_to_vrm(
        dummy_smplh,
        dummy_trans,
        ground_snap=True,
        smoothing_factor=0.2,
        root_motion_mode="Full 3D Root Motion",
        fps=30.0,
    )

    assert vrm_mocap["frame_count"] == num_frames
    assert len(vrm_mocap["bone_rotations_deg"]) == num_frames
    assert "leftUpperArm" in vrm_mocap["bone_rotations_deg"][0]
    assert "hips" in vrm_mocap["bone_rotations_deg"][0]

    # Ground snap should shift min Y to 0.0
    trans_arr = np.asarray(vrm_mocap["root_translations"])
    assert float(np.min(trans_arr[:, 1])) >= -1e-5


def test_bvh_export(tmp_path: Path):
    num_frames = 5
    mocap_data = {
        "frame_count": num_frames,
        "fps": 30.0,
        "bone_rotations_deg": [
            {"hips": [0.0, 0.0, 0.0], "spine": [5.0, 0.0, 0.0], "chest": [3.0, 0.0, 0.0], "neck": [0.0, 0.0, 0.0], "head": [0.0, 0.0, 0.0]}
            for _ in range(num_frames)
        ],
        "root_translations": [[0.0, 0.0, 0.0] for _ in range(num_frames)],
    }
    bvh_file = tmp_path / "test_motion.bvh"
    res = export_mocap_to_bvh(mocap_data, bvh_file)
    assert res.is_file()
    content = res.read_text(encoding="utf-8")
    assert "HIERARCHY" in content
    assert "ROOT Hips" in content
    assert "MOTION" in content
    assert f"Frames: {num_frames}" in content


def test_mocap_nodes_end_to_end_drive(tmp_path: Path):
    from unittest import mock
    with mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=tmp_path), mock.patch.object(
        mocap_nodes,
        "_next_output_path",
        side_effect=lambda prefix, ext, output_dir_override=None: tmp_path / f"{prefix}.{ext.lstrip('.')}",
    ):
        _run_mocap_nodes_end_to_end_drive(tmp_path)


def _run_mocap_nodes_end_to_end_drive(tmp_path: Path):
    # 1. Model Loader
    loader = ZiggartFlowHMRModelLoader()
    model_handle, info = loader.load_model(
        model_variant="Motius-FlowHMR-Base (Hugging Face)",
        device="cpu",
        use_static_camera=True,
        auto_download_weights=False,
    )
    assert model_handle["ready"] is True
    assert "FlowHMR Model Ready" in info

    # 2. Webcam Capture Simulator
    capture = ZiggartFlowHMRWebcamCapture()
    img_batch, f_count, fps = capture.capture_webcam(
        camera_index=99,  # trigger fallback
        duration_seconds=0.2,
        target_fps=15,
        resolution=128,
    )
    assert f_count == 3
    assert fps == 15.0

    # 3. Video Extractor
    extractor = ZiggartFlowHMRVideoExtractor()
    mocap, preview, summary = extractor.extract_mocap(
        model_handle,
        img_batch,
        camera_mode="static_camera (Webcam / Fixed Shot)",
        flow_steps=10,
        fps=fps,
    )
    assert mocap["frame_count"] == 3
    assert "FlowHMR Mocap Extracted" in summary

    # 4. Retargeter
    retargeter = ZiggartMocapRetargetVRM()
    retargeted, r_log = retargeter.retarget_mocap(mocap, root_motion_mode="Full 3D Root Motion")
    assert retargeted["frame_count"] == 3

    # 5. Drive Procedural Avatar
    dummy_pil = Image.new("RGB", (128, 128), (200, 150, 220))
    hair = generate_stylized_hair_cards_and_chains(dummy_pil, num_strands=10, segments_per_strand=4)
    rigged = auto_rig_humanoid_mesh(hair)
    rigged = build_avatar_facial_blendshapes(rigged)
    avatar_data = {
        **rigged,
        "spring_chains": hair["spring_chains"],
        "hair_vertex_start": 0,
        "hair_vertex_count": len(hair["vertices"]),
    }

    driver = ZiggartAvatarMocapDrive()
    rgb_b, mask_b, depth_b, norm_b, pose_b, glb_path = driver.drive_avatar(
        avatar_data,
        retargeted,
        resolution=128,
        camera_azimuth=15.0,
        camera_elevation=10.0,
        export_animated_glb=True,
        filename_prefix="test_mocap_drive",
    )

    # Check batch shapes (T=3 frames)
    if torch is not None and isinstance(rgb_b, torch.Tensor):
        assert rgb_b.shape[0] == 3
        assert mask_b.shape[0] == 3
        assert depth_b.shape[0] == 3
    else:
        assert len(rgb_b) == 3

    # 6. Exporter (verify full 17-joint BVH hierarchy including arms and legs)
    exporter = ZiggartMocapExporter()
    exported_bvh = exporter.export_mocap(retargeted, format="BVH", filename_prefix="test_exp_mocap")
    bvh_file = Path(exported_bvh[0])
    assert bvh_file.is_file()
    bvh_text = bvh_file.read_text(encoding="utf-8")
    assert "JOINT LeftUpperArm" in bvh_text
    assert "JOINT RightLowerArm" in bvh_text
    assert "JOINT LeftUpperLeg" in bvh_text
    assert "JOINT RightFoot" in bvh_text
    assert len(bvh_text.strip().splitlines()[-1].split()) == 54

    # 7. VRM Studio with Mocap Support
    studio = ZiggartVRMPoseAndMocapStudio()
    s_rgb, s_mask, s_depth, s_norm, s_pose, v_path = studio.execute_studio(
        studio_mode="FlowHMR Mocap Animation Drive",
        avatar_data=avatar_data,
        mocap_data=retargeted,
        resolution=128,
    )
    if torch is not None and isinstance(s_rgb, torch.Tensor):
        assert s_rgb.shape[0] == 3


def test_h33_model_loader_passes_custom_repo_id(tmp_path: Path):
    import pytest
    from unittest import mock

    loader = ZiggartFlowHMRModelLoader()
    with mock.patch.object(mocap_nodes, "get_mocap_models_root", return_value=tmp_path):
        handle_default, _ = loader.load_model(
            model_variant="Motius-FlowHMR-Base (Hugging Face)",
            auto_download_weights=False,
            custom_repo_id="",
        )
        assert Path(handle_default["cache_dir"]).name == "flowhmr_base"

        # Known FlowHMR repo is allowed
        handle_custom, _ = loader.load_model(
            model_variant="Motius-FlowHMR-Base (Hugging Face)",
            auto_download_weights=False,
            custom_repo_id="fafsaf1/flowhmr-0.46B",
        )
        assert Path(handle_custom["cache_dir"]).name.startswith("custom_")

        # Untrusted free-text repo is rejected
        with pytest.raises(ValueError, match="Unsupported custom_repo_id"):
            loader.load_model(
                model_variant="Motius-FlowHMR-Base (Hugging Face)",
                auto_download_weights=False,
                custom_repo_id="org/my-custom-flowhmr",
            )


def test_m32_webcam_capture_extractor_edge_cases_and_gltf_anim(tmp_path: Path):
    import struct
    from unittest import mock

    # 1. Webcam capture: CAP_PROP_FPS set, None frames skipped with retry, measured FPS returned
    set_calls = []

    class FakeCap:
        def __init__(self):
            self.reads = 0

        def isOpened(self):
            return True

        def set(self, prop, val):
            set_calls.append((prop, val))
            return True

        def read(self):
            self.reads += 1
            if self.reads <= 2:
                return (False, None)
            frame = np.full((64, 64, 3), 128, dtype=np.uint8)
            return (True, frame)

        def release(self):
            pass

    fake_cv2 = types.SimpleNamespace(
        CAP_PROP_FPS=5,
        COLOR_BGR2RGB=4,
        INTER_AREA=3,
        VideoCapture=lambda *a, **kw: FakeCap(),
        cvtColor=lambda img, code: img,
        resize=lambda img, size, interpolation=0: np.zeros((size[1], size[0], 3), dtype=np.uint8),
    )
    cap_node = ZiggartFlowHMRWebcamCapture()
    with mock.patch.dict(sys.modules, {"cv2": fake_cv2}):
        batch, f_cnt, out_fps = cap_node.capture_webcam(
            camera_index=0, duration_seconds=0.1, target_fps=20, resolution=64
        )
    assert f_cnt == 2
    assert set_calls == [(5, 20)]
    assert 1.0 <= out_fps <= 240.0

    # Clamp num_frames >= 1 even when duration * fps < 0.5
    _, f_cnt_min, _ = cap_node.capture_webcam(camera_index=99, duration_seconds=0.01, target_fps=10, resolution=64)
    assert f_cnt_min == 1

    # 2. run_flowhmr_motion_extraction & ZiggartFlowHMRVideoExtractor: empty, 1-ch grayscale, NaN/Inf
    empty_res = run_flowhmr_motion_extraction(np.zeros((0, 64, 64, 3), dtype=np.float32), {})
    assert empty_res["smplh_poses"].shape == (0, 52, 3)

    gray_batch = np.full((3, 64, 64, 1), 0.5, dtype=np.float32)
    gray_batch[1, 0, 0, 0] = np.nan
    gray_batch[2, 0, 0, 0] = np.inf
    extractor = ZiggartFlowHMRVideoExtractor()
    mocap_gray, prev_gray, _ = extractor.extract_mocap({}, gray_batch, fps=24.0)
    assert mocap_gray["frame_count"] == 3
    assert np.all(np.isfinite(np.asarray(mocap_gray["root_translations"])))
    if torch is not None and isinstance(prev_gray, torch.Tensor):
        assert prev_gray.shape[-1] == 3

    mocap_empty, prev_empty, _ = extractor.extract_mocap({}, np.zeros((0, 64, 64, 3), dtype=np.float32), fps=24.0)
    assert mocap_empty["frame_count"] == 0
    if torch is not None and isinstance(prev_empty, torch.Tensor):
        assert prev_empty.shape == (1, 64, 64, 3)

    # 3. _append_gltf_animation_to_glb: ndarray translations + prefer skins[0]["joints"]
    glb_path = tmp_path / "anim_pref.glb"
    bin_blob = b"\x00" * 16
    gltf = {
        "asset": {"version": "2.0"},
        "nodes": [
            {"name": "hips"},  # node 0: non-skin decoy with same name
            {"name": "hips", "translation": [0.0, 1.0, 0.0]},  # node 1: actual skin joint
        ],
        "skins": [{"joints": [1]}],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [],
        "accessors": [],
    }
    jb = json.dumps(gltf).encode("utf-8")
    jb += b" " * ((4 - len(jb) % 4) % 4)
    glb_path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
        + struct.pack("<I4s", len(jb), b"JSON") + jb
        + struct.pack("<I4s", len(bin_blob), b"BIN\x00") + bin_blob
    )
    trans_np = np.array([[0.0, 0.1, 0.0], [0.0, 0.2, 0.0]], dtype=np.float32)
    mocap_nodes._append_gltf_animation_to_glb(
        glb_path,
        [{"hips": [0.0, 10.0, 0.0]}, {"hips": [0.0, 20.0, 0.0]}],
        trans_np,
        30.0,
    )
    raw = glb_path.read_bytes()
    j_len, _ = struct.unpack_from("<I4s", raw, 12)
    gltf_out = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    channels = gltf_out["animations"][0]["channels"]
    assert all(ch["target"]["node"] == 1 for ch in channels)
    assert any(ch["target"]["path"] == "translation" for ch in channels)


def test_l12_empty_mismatched_trans_json_export_and_avatar_height_scale(tmp_path: Path):
    from unittest import mock

    # 1. Empty and mismatched-length root_translations in retarget_smplh_to_vrm
    poses = np.zeros((4, 52, 3), dtype=np.float32)
    res_empty = retarget_smplh_to_vrm(poses, [])
    assert len(res_empty["root_translations"]) == 4

    res_short = retarget_smplh_to_vrm(poses, [[1.0, 0.2, 0.0], [2.0, 0.4, 0.0]], ground_snap=False)
    assert len(res_short["root_translations"]) == 4
    assert res_short["root_translations"][3] == pytest.approx([2.0, 0.4, 0.0])

    # 2. ZiggartMocapExporter JSON handles np.ndarray and np.generic
    exporter = ZiggartMocapExporter()
    mocap_np = {
        "frame_count": np.int64(2),
        "fps": np.float32(30.0),
        "bone_rotations_deg": [{"hips": np.array([1.0, 2.0, 3.0], dtype=np.float32)}] * 2,
        "root_translations": np.zeros((2, 3), dtype=np.float32),
    }
    with mock.patch.object(
        mocap_nodes,
        "_next_output_path",
        side_effect=lambda prefix, ext, output_dir_override=None: tmp_path / f"{prefix}.{ext.lstrip('.')}",
    ):
        (json_out,) = exporter.export_mocap(mocap_np, format="JSON", filename_prefix="np_json_test")
    parsed = json.loads(Path(json_out).read_text(encoding="utf-8"))
    assert parsed["frame_count"] == 2
    assert parsed["fps"] == pytest.approx(30.0)

    # 3. ZiggartMocapRetargetVRM height scaling with avatar_data
    retargeter = ZiggartMocapRetargetVRM()
    base_mocap = {
        "frame_count": 2,
        "fps": 30.0,
        "bone_rotations_deg": [{"hips": [0.0, 0.0, 0.0]}, {"hips": [0.0, 0.0, 0.0]}],
        "root_translations": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    }
    chibi_avatar = {
        "vertices": np.array([[0.0, -0.38, 0.0], [0.0, 0.38, 0.0]], dtype=np.float32),  # height = 0.76m (0.5x of 1.52m)
    }
    scaled_mocap, log_str = retargeter.retarget_mocap(
        base_mocap, ground_snap=False, temporal_smoothing=0.0, avatar_data=chibi_avatar
    )
    assert scaled_mocap["avatar_height_scale"] == pytest.approx(0.5, abs=1e-4)
    assert scaled_mocap["root_translations"][1][0] == pytest.approx(0.5, abs=1e-4)
    assert "0.500" in log_str
