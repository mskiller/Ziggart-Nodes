"""Tests covering Ziggart-Nodes v1.13.0–v1.15.0 (Phases 2, 3, and 4)."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "_ziggart_v115_test_pkg"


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
    spec.loader.exec_module(mod)
    return mod


pkg = _load_root_pkg()
addon_nodes = importlib.import_module(f"{PACKAGE}.addon_nodes")
avatar_nodes = importlib.import_module(f"{PACKAGE}.avatar_nodes")
detailer_nodes = importlib.import_module(f"{PACKAGE}.detailer_nodes")
three_d_nodes = importlib.import_module(f"{PACKAGE}.three_d_nodes")
studio_nodes = importlib.import_module(f"{PACKAGE}.ziggart.studio_nodes")
core_bbox = importlib.import_module(f"{PACKAGE}.ziggart.core.bbox")
core_clip = importlib.import_module(f"{PACKAGE}.ziggart.core.clip_utils")
core_detailer = importlib.import_module(f"{PACKAGE}.ziggart.core.detailer_core")
detailer_utils = importlib.import_module(f"{PACKAGE}.ziggart.core.detailer_utils")
core_imaging = importlib.import_module(f"{PACKAGE}.ziggart.core.imaging")
core_vlm = importlib.import_module(f"{PACKAGE}.ziggart.core.vlm_config")


# ---------------------------------------------------------------------------
# Phase 2: Modular ziggart/core Extraction & Studio Node Enhancements
# ---------------------------------------------------------------------------


def test_ziggart_core_submodules_and_facade_exports():
    # Core submodules export expected helpers and match detailer_utils / detailer_nodes facades
    assert detailer_utils.ensure_rgb_tensor is core_imaging.ensure_rgb_tensor
    assert detailer_utils.compute_scaled_feather is core_imaging.compute_scaled_feather
    assert detailer_utils.parse_bounding_boxes is core_bbox.parse_bounding_boxes
    assert detailer_utils.resolve_vlm_config_unified is core_vlm.resolve_vlm_config_unified
    assert detailer_utils.inject_reference_latents is core_clip.inject_reference_latents
    assert detailer_utils.standardize_and_batch_crops is core_detailer.standardize_and_batch_crops

    assert detailer_nodes.parse_bounding_boxes is core_bbox.parse_bounding_boxes
    assert detailer_nodes.crop_with_padding is core_bbox.crop_with_padding
    assert detailer_nodes.create_feathered_mask is core_imaging.create_feathered_mask

    # Bilateral depth smoothing preserves hard edges better than flat blur
    depth = torch.zeros((1, 32, 32), dtype=torch.float32)
    depth[:, :, 16:] = 1.0
    guide = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
    guide[:, :, 16:] = 1.0
    smoothed = core_imaging.bilateral_smooth_depth(depth, guide_rgb=guide)
    assert smoothed.shape == (1, 32, 32)
    assert float(smoothed[0, 16, 4]) < 0.1
    assert float(smoothed[0, 16, 28]) > 0.9


def test_depth_normal_pbr_supports_depth_pro_choice_and_pure_circular_clone():
    choices = studio_nodes.ZiggartDepthNormalPBRMaps.INPUT_TYPES()["required"]["depth_backend"][0]
    assert "depth_pro" in choices

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = torch.nn.Conv2d(3, 3, kernel_size=3, padding=1)

        def clone(self):
            c = FakeModel()
            c.diffusion_model.load_state_dict(self.diffusion_model.state_dict())
            return c

    orig = FakeModel()
    orig.model = orig
    img = torch.rand((1, 48, 48, 3), dtype=torch.float32)
    res = studio_nodes.ZiggartDepthNormalPBRMaps().bake_maps(
        image=img,
        depth_backend="gpu_structure_fast",
        model=orig,
        enable_seamless_tiling=True,
    )
    depth_map, normal_map, rough_map, metal_map, ao_map, patched_model = res["result"]
    assert depth_map.shape == (1, 48, 48, 3)
    assert normal_map.shape == (1, 48, 48, 3)
    assert orig.diffusion_model.padding_mode == "zeros"
    assert patched_model is not orig
    assert patched_model.diffusion_model.padding_mode == "circular"


def test_clip_utils_detects_reference_latent_node_when_present():
    class FakeRefLatentNode:
        calls = []

        def append(self, conditioning, latent):
            self.calls.append(latent)
            out = [[conditioning[0][0], dict(conditioning[0][1], used_native_ref_node=True)]]
            return (out,)

    class FakeVAE:
        def encode(self, pixels):
            return torch.ones((1, 4, 8, 8), dtype=torch.float32)

    base_cond = [[torch.zeros((1, 4, 8)), {"pooled_output": torch.zeros((1, 8))}]]
    refs = [torch.rand((1, 64, 64, 3), dtype=torch.float32)]

    with mock.patch.object(core_clip, "_get_comfy_reference_latent_cls", return_value=FakeRefLatentNode):
        out = core_clip.inject_reference_latents(base_cond, FakeVAE(), refs, reference_strength=0.6)

    assert len(FakeRefLatentNode.calls) == 1
    assert out[0][1].get("used_native_ref_node") is True
    assert abs(float(out[0][1]["reference_strength"]) - 0.6) < 1e-6


# ---------------------------------------------------------------------------
# Phase 3: GPU Splat Fallback, Camera JSON Wiring, Typed Path Wiring & AutoRigger
# ---------------------------------------------------------------------------


def test_idol_camera_json_wires_into_idol_input_camera_and_turntable(tmp_path):
    positions = np.random.default_rng(7).normal(0.0, 0.25, size=(120, 3)).astype(np.float32)
    colors = np.full((120, 3), 0.7, dtype=np.float32)
    opacities = np.full((120,), 0.9, dtype=np.float32)
    scales = np.full((120, 3), 0.03, dtype=np.float32)

    def fake_run_idol(**kwargs):
        out_ply = kwargs["output_ply_path"]
        three_d_nodes.save_gaussian_ply(out_ply, positions, colors, opacities, scales)
        three_d_nodes.THREED_MANAGER._last_idol_camera = {
            "azimuth": 18.0,
            "elevation": 12.5,
            "fov": 42.0,
            "distance": 2.4,
        }
        return out_ply, kwargs["pil_image"]

    idol_node = three_d_nodes.ZiggartIdolImageToGaussian()
    img = torch.rand((1, 64, 64, 3), dtype=torch.float32)
    with (
        mock.patch.dict("os.environ", {"ZIGGART_ALLOWED_PATH_ROOTS": str(tmp_path)}),
        mock.patch.object(three_d_nodes, "_get_output_3d_dir", return_value=tmp_path),
        mock.patch.object(three_d_nodes.THREED_MANAGER, "run_idol", side_effect=fake_run_idol),
    ):
        ply_path, gsplat_data, pre_img, preview, camera_json = idol_node.generate_gaussian(image=img)

    cam_dict = json.loads(camera_json)
    assert cam_dict["azimuth"] == pytest.approx(18.0)
    assert cam_dict["fov"] == pytest.approx(42.0)

    az, el, fov, dist, _ = three_d_nodes.ZiggartIdolInputCamera().get_camera_params(camera_json=camera_json)
    assert (az, el, fov, dist) == pytest.approx((18.0, 12.5, 42.0, 2.4))

    # GPU splat renderer path works cleanly without gsplat installed
    with mock.patch.object(three_d_nodes, "_gsplat_rasterize_view", return_value=None):
        frames, masks = three_d_nodes.Ziggart3DTurntableRenderer().render_turntable(
            gsplat_data=gsplat_data,
            num_frames=3,
            resolution=64,
        )
    assert frames.shape == (3, 64, 64, 3)
    assert masks.shape == (3, 64, 64)


def test_typed_upstream_path_wiring_mesh_to_rigger_to_vrm_to_turntable(tmp_path):
    # Create a simple procedural mesh file (.glb)
    verts = np.array(
        [
            [0.0, 1.7, 0.0],
            [-0.25, 1.3, 0.05],
            [0.25, 1.3, 0.05],
            [0.0, 0.9, -0.05],
            [-0.12, 0.1, 0.0],
            [0.12, 0.1, 0.0],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [1, 3, 2], [1, 4, 3], [2, 3, 5]], dtype=np.int32)
    mesh_file = tmp_path / "upstream_char.glb"
    three_d_nodes.export_mesh_file(mesh_file, verts, faces)

    rigger = avatar_nodes.ZiggartAutoRigger()
    choices = rigger.INPUT_TYPES()["required"]["rig_backend"][0]
    assert "fast_geometric_fallback" in choices

    with (
        mock.patch.dict("os.environ", {"ZIGGART_ALLOWED_PATH_ROOTS": str(tmp_path)}),
        mock.patch.object(
            avatar_nodes,
            "_next_output_path",
            side_effect=lambda prefix, ext: tmp_path / f"{prefix}.{ext}",
        ),
        mock.patch.object(
            three_d_nodes,
            "_get_output_3d_dir",
            return_value=tmp_path,
        ),
    ):
        rigged, rigged_glb_path, _skel_preview = rigger.rig_character(
            mesh_path=str(mesh_file),
            rig_backend="fast_geometric_fallback",
            auto_download_weights=False,
        )
        assert rigged["engine_used"] == "fast_geometric_fallback"
        assert Path(rigged_glb_path).is_file()

        assembler = avatar_nodes.ZiggartVRMAssembler()
        avatar_data, vrm_path, _preview = assembler.assemble_vrm(
            rigged_glb_path=rigged_glb_path,
            export_extension="vrm",
        )
        assert Path(vrm_path).is_file()
        assert Path(vrm_path).suffix.lower() == ".vrm"
        assert len(avatar_data["bone_names"]) >= 25

        # VRM path wires directly into Ziggart3DTurntableRenderer via vrm_path
        frames, masks = three_d_nodes.Ziggart3DTurntableRenderer().render_turntable(
            vrm_path=vrm_path,
            num_frames=2,
            resolution=64,
        )
    assert frames.shape == (2, 64, 64, 3)
    assert masks.shape == (2, 64, 64)


# ---------------------------------------------------------------------------
# Phase 4: Batch Critic, Selective Self-Healing, Selective Alpha Upscaler & JS
# ---------------------------------------------------------------------------


@mock.patch.object(addon_nodes, "_resolve_gguf", return_value="dummy.gguf")
def test_phase4_batch_critic_contact_sheet_and_selective_heal_and_upscale(_mock_resolve):
    chat_calls = []

    class FakeManager:
        def load(self, config, unload_comfy_models=True):
            pass

        def chat(self, messages, **kwargs):
            chat_calls.append(messages)
            return json.dumps(
                {
                    "items": [
                        {"index": 0, "score": 9.2, "issues": "none", "fix_prompt": "clean", "boxes": []},
                        {
                            "index": 1,
                            "score": 4.0,
                            "issues": "distorted hand",
                            "fix_prompt": "sharp five-fingered hand",
                            "boxes": [[200, 200, 450, 450]],
                        },
                        {"index": 2, "score": 8.5, "issues": "none", "fix_prompt": "clean", "boxes": []},
                    ]
                }
            )

        def unload(self):
            pass

    batch_rgb = torch.rand((3, 128, 128, 3), dtype=torch.float32)
    critic = addon_nodes.ZiggartVLMImageCritic()
    with mock.patch.object(addon_nodes, "MODEL_MANAGER", FakeManager()):
        preview, defect_mask, bboxes_json, fix_prompt, report_json, needs_ref = critic.critique(
            image=batch_rgb,
            model="m.gguf",
            mmproj="mm.gguf",
            inspection_focus="all_defects",
            crop_factor=1.4,
            max_detections=4,
            feather_mask=8,
            free_vram_after=True,
            score_threshold=7.0,
            batch_mode="contact_sheet_single_pass",
        )

    assert len(chat_calls) == 1  # Entire 3-frame batch scored in 1 contact-sheet call!
    assert needs_ref is True
    report = json.loads(report_json)
    assert report["passing_frame_indices"] == [0, 2]
    assert report["failing_frame_indices"] == [1]

    # Selective self-healing detailer skips passing frames [0, 2] and heals only frame [1]
    sampled_count = {"n": 0}
    healer = addon_nodes.ZiggartClosedLoopSelfHealingDetailer()
    mock_clip = mock.MagicMock()
    mock_clip.tokenize.return_value = ["tok"]
    mock_clip.encode_from_tokens.return_value = (torch.zeros((1, 8, 768)), torch.zeros((1, 768)))

    def fake_sample(**kwargs):
        sampled_count["n"] += 1
        return torch.full_like(kwargs["crop_tensor"], 0.65)

    score_calls = {"n": 0}

    def fake_score(crops, *a, **kw):
        score_calls["n"] += 1
        val = 5.0 if score_calls["n"] == 1 else 8.9
        note = "fix blurry fingers" if score_calls["n"] == 1 else "fixed"
        return [(val, note) for _ in crops]

    with (
        mock.patch.object(healer, "_execute_sampling", side_effect=fake_sample),
        mock.patch.object(
            addon_nodes,
            "_score_crops_batch_with_vlm_or_signal",
            side_effect=fake_score,
        ),
    ):
        healed, best_score, iters, healed_mask, audit_json = healer.self_heal(
            image=batch_rgb,
            model=mock.MagicMock(),
            clip=mock_clip,
            vae=mock.MagicMock(),
            detail_positive_prompt="sharp hands",
            detail_negative_prompt="blurry",
            target_score=7.5,
            max_iterations=2,
            bboxes_json=bboxes_json,
            batch_skip_passing=True,
            critic_report_json=report_json,
        )

    assert sampled_count["n"] == 1
    assert iters == 1
    assert torch.allclose(healed[0], batch_rgb[0])
    assert torch.allclose(healed[2], batch_rgb[2])
    audit = json.loads(audit_json)
    statuses = {r["frame_index"]: r["status"] for r in audit["regions"]}
    assert statuses[0] == "skipped_passed_critic"
    assert statuses[2] == "skipped_passed_critic"

    # Selective ZiggartSmartTileUpscaler upscales ONLY failing frame [1] with RGBA alpha preservation
    rgba_batch = torch.cat([batch_rgb, torch.ones((3, 128, 128, 1))], dim=-1)
    upscaler = addon_nodes.ZiggartSmartTileUpscaler()
    tile_sample_calls = {"n": 0}

    def fake_upscale_sample(**kwargs):
        tile_sample_calls["n"] += 1
        return torch.full_like(kwargs["crop_tensor"][..., :3], 0.9)

    mock_vae = mock.MagicMock()
    with mock.patch.object(upscaler, "_execute_sampling", side_effect=fake_upscale_sample):
        up_img, _tiles, tile_prompts_json = upscaler.upscale(
            image=rgba_batch,
            model=mock.MagicMock(),
            clip=mock_clip,
            vae=mock_vae,
            upscale_by=1.0,
            tile_size=128,
            tile_overlap=0,
            enable_vlm_tile_prompts=False,
            base_positive_prompt="sharp",
            negative_prompt="blurry",
            steps=4,
            cfg=1.5,
            denoise=0.3,
            sampler_name="euler",
            scheduler="simple",
            seed=1,
            free_vram_after=True,
            alpha_aware=True,
            only_frame_indices=report_json,
        )

    assert up_img.shape == (3, 128, 128, 4)
    assert tile_sample_calls["n"] == 1
    tile_log = json.loads(tile_prompts_json)
    skipped_frames = [
        entry["frame_index"]
        for entry in tile_log
        if entry.get("status") == "skipped_bicubic_preserved"
    ]
    assert skipped_frames == [0, 2]


def test_web_js_nodes20_hardening_static_checks():
    wildcards_js = (ROOT / "web" / "ziggart_wildcards.js").read_text(encoding="utf-8")
    vision_chat_js = (ROOT / "web" / "ziggart_vision_chat.js").read_text(encoding="utf-8")
    avatar_js = (ROOT / "web" / "ziggart_avatar_studio.js").read_text(encoding="utf-8")

    for src in (wildcards_js, vision_chat_js, avatar_js):
        assert "serialize = false" in src or "serialize: false" in src
        assert "--comfy-input-bg" in src
        assert "--border-color" in src
        assert "new Event(\"change\"" in src or "new Event('change'" in src
    assert "addDOMWidget" in wildcards_js
