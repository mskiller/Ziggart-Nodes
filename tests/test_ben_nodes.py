"""Standalone unit tests for BEN, BEN2, and BEN3 background removal nodes and backend."""

from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.nn as nn

from tests.conftest import load_ziggart_package


def _get_modules():
    pkg = load_ziggart_package()
    ben_nodes = sys.modules[f"{pkg.__name__}.ben_nodes"]
    ben_backend = sys.modules[f"{pkg.__name__}.ben_backend"]
    studio_nodes = sys.modules[f"{pkg.__name__}.ziggart.studio_nodes"]
    vram_core = sys.modules[f"{pkg.__name__}.ziggart.core.vram"]
    return pkg, ben_nodes, ben_backend, studio_nodes, vram_core


def test_ben_node_registered_in_package():
    pkg, ben_nodes, ben_backend, studio_nodes, _ = _get_modules()
    assert "ZiggartBENRemoveBackground" in pkg.NODE_CLASS_MAPPINGS
    assert (
        pkg.NODE_DISPLAY_NAME_MAPPINGS["ZiggartBENRemoveBackground"]
        == "Ziggart Remove Background (BEN / BEN2 / BEN3)"
    )
    cls = pkg.NODE_CLASS_MAPPINGS["ZiggartBENRemoveBackground"]
    assert cls is ben_nodes.ZiggartBENRemoveBackground
    assert cls.CATEGORY == "Ziggart/Detector"
    assert cls.RETURN_TYPES == ("IMAGE", "MASK", "IMAGE", "STRING")
    assert cls.OUTPUT_NODE is True

    it = cls.INPUT_TYPES()
    assert ben_backend.DEFAULT_BEN_MODEL_OPTION in it["required"]["model_name"][0]
    assert ben_backend.AUTO_DOWNLOAD_BEN3 in it["required"]["model_name"][0]
    assert ben_backend.AUTO_DOWNLOAD_BEN1 in it["required"]["model_name"][0]

    alpha_cls = studio_nodes.ZiggartAlphaMatteAndCutout
    assert "ben_gpu" in alpha_cls.INPUT_TYPES()["required"]["backend"][0]


def test_ben_base_state_dict_and_forward_shapes():
    _, _, ben_backend, _, _ = _get_modules()
    model = ben_backend.BEN_Base().eval()
    sd = model.state_dict()
    assert len(sd) == 535
    for expected_key in (
        "backbone.layers.0.blocks.0.attn.relative_position_index",
        "multifieldcrossatt.linear1.weight",
        "dec_blk4.sal_conv.weight",
        "sideout5.0.weight",
        "upsample2.0.weight",
    ):
        assert expected_key in sd

    with torch.no_grad():
        out1 = model(torch.rand((1, 3, 128, 128), dtype=torch.float32))
        out2 = model(torch.rand((2, 3, 128, 128), dtype=torch.float32))
    assert out1.shape == (1, 1, 128, 128)
    assert out2.shape == (2, 1, 128, 128)
    assert float(out2.min()) >= 0.0 and float(out2.max()) <= 1.0


def test_ben3_dpt_segmentation_and_hypothesis_selection():
    _, _, ben_backend, _, _ = _get_modules()

    pred_masks = torch.tensor(
        [
            [
                [[0.0, 0.0]],   # hyp 0 -> sigmoid 0.5
                [[4.0, 4.0]],   # hyp 1 -> sigmoid ~0.982
                [[-4.0, -4.0]], # hyp 2 -> sigmoid ~0.018
            ],
            [
                [[4.0, 4.0]],
                [[-4.0, -4.0]],
                [[0.0, 0.0]],
            ],
        ],
        dtype=torch.float32,
    )
    aux_out = torch.tensor([[0.1, 0.9, 0.2], [0.8, 0.1, 0.3]], dtype=torch.float32)

    best = ben_backend.select_ben3_hypothesis(pred_masks, aux_out, "auto (best score)")
    assert best.shape == (2, 1, 2)
    assert float(best[0].mean()) > 0.95
    assert float(best[1].mean()) > 0.95

    h2 = ben_backend.select_ben3_hypothesis(pred_masks, aux_out, "hypothesis_2")
    assert float(h2[0].mean()) < 0.05
    assert abs(float(h2[1].mean()) - 0.5) < 1e-4

    mean_all = ben_backend.select_ben3_hypothesis(pred_masks, aux_out, "mean_all")
    assert abs(float(mean_all[0].mean()) - 0.5) < 1e-3

    # Test DPTSegmentation instantiation with a lightweight stubbed transformers DINOv3 module
    class _FakeConfig:
        def __init__(self, **_kw):
            self.hidden_size = 768
            self.num_register_tokens = 4

    class _FakeDINOv3(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.config = cfg
            self.proj = nn.Linear(3, 768)

        def forward(self, pixel_values, output_hidden_states=True, return_dict=True):
            b, _, h, w = pixel_values.shape
            n_tokens = (h // 16) * (w // 16) + 1 + self.config.num_register_tokens
            hs = [torch.zeros((b, n_tokens, 768), dtype=pixel_values.dtype) for _ in range(12)]
            return types.SimpleNamespace(hidden_states=hs)

    fake_transformers = types.SimpleNamespace(DINOv3ViTConfig=_FakeConfig, DINOv3ViTModel=_FakeDINOv3)
    with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
        ben3_net = ben_backend.BEN3_DPTSegmentation().eval()
        with torch.no_grad():
            masks_out, scores_out = ben3_net(torch.rand((1, 3, 64, 64), dtype=torch.float32))
        assert masks_out.shape == (1, 3, 64, 64)
        assert scores_out.shape == (1, 3)

    # Clear actionable error when transformers lacks DINOv3ViTConfig
    with mock.patch.dict(sys.modules, {"transformers": types.SimpleNamespace()}):
        with pytest.raises(RuntimeError, match="transformers>=4.56.0"):
            ben_backend.BEN3_DPTSegmentation()


def test_checkpoint_detection_loading_and_path_confinement():
    _, _, ben_backend, _, _ = _get_modules()

    assert ben_backend.detect_ben_arch({"backbone.layers.0.weight": torch.zeros(1)}) == "ben_base"
    assert ben_backend.detect_ben_arch({"encoder.embeddings.weight": torch.zeros(1)}) == "ben3"
    with pytest.raises(ValueError, match="Unrecognized BEN checkpoint"):
        ben_backend.detect_ben_arch({"foo.bar": torch.zeros(1)})

    with tempfile.TemporaryDirectory() as tmp:
        pth_wrapped = Path(tmp) / "BEN_Base.pth"
        torch.save({"model_state_dict": {"module.backbone.w": torch.ones(2)}}, pth_wrapped)
        loaded = ben_backend.load_ben_state_dict(pth_wrapped)
        assert "backbone.w" in loaded
        assert torch.allclose(loaded["backbone.w"], torch.ones(2))

        from safetensors.torch import save_file

        st_file = Path(tmp) / "BEN2_Base.safetensors"
        save_file({"backbone.w": torch.full((2,), 3.0)}, str(st_file))
        loaded_st = ben_backend.load_ben_state_dict(st_file)
        assert torch.allclose(loaded_st["backbone.w"], torch.full((2,), 3.0))

    with pytest.raises(ValueError, match="path traversal"):
        ben_backend.resolve_ben_checkpoint("../evil.pth", auto_download=False)
    with pytest.raises(ValueError, match="path traversal"):
        ben_backend.resolve_ben_checkpoint("/etc/passwd.pth", auto_download=False)


def test_auto_download_into_rembg_and_local_listing():
    _, _, ben_backend, _, _ = _get_modules()

    with tempfile.TemporaryDirectory() as tmp:
        models_dir = Path(tmp) / "models"
        fake_fp = types.SimpleNamespace(models_dir=str(models_dir))

        hf_cache_dir = Path(tmp) / "hf_cache"
        hf_cache_dir.mkdir(parents=True, exist_ok=True)
        src_ckpt = hf_cache_dir / "downloaded.bin"
        src_ckpt.write_bytes(b"weights")

        calls = []

        def _fake_hf_download(**kwargs):
            calls.append(kwargs)
            return str(src_ckpt)

        with (
            mock.patch.object(ben_backend, "folder_paths", fake_fp),
            mock.patch("huggingface_hub.hf_hub_download", side_effect=_fake_hf_download),
        ):
            for option, expected_name, expected_ver in (
                (ben_backend.AUTO_DOWNLOAD_BEN2, "BEN2_Base.safetensors", "BEN2"),
                (ben_backend.AUTO_DOWNLOAD_BEN3, "ben3.pth", "BEN3"),
                (ben_backend.AUTO_DOWNLOAD_BEN1, "BEN_Base.pth", "BEN1"),
            ):
                resolved, ver = ben_backend.resolve_ben_checkpoint(option, auto_download=True)
                assert ver == expected_ver
                assert resolved == models_dir / "rembg" / expected_name
                assert resolved.is_file()

            # Second call hits local rembg/ cache without calling hf_hub_download again
            prev_calls = len(calls)
            resolved_again, _ = ben_backend.resolve_ben_checkpoint(
                ben_backend.AUTO_DOWNLOAD_BEN2, auto_download=True
            )
            assert resolved_again.is_file()
            assert len(calls) == prev_calls

            listed = ben_backend.list_ben_model_options()
            assert "BEN2_Base.safetensors" in listed
            assert "ben3.pth" in listed
            assert "BEN_Base.pth" in listed


def test_node_execution_modes_batching_refine_and_vram_eviction():
    _, ben_nodes, ben_backend, _, vram_core = _get_modules()
    node = ben_nodes.ZiggartBENRemoveBackground()

    # Empty batch handling
    empty_res = node.remove_background(
        image=torch.zeros((0, 16, 16, 3), dtype=torch.float32),
        background_mode="transparent (RGBA)",
    )
    e_img, e_mask, e_rgb, e_stats = empty_res["result"]
    assert e_img.shape == (0, 16, 16, 4)
    assert e_mask.shape == (0, 16, 16)
    assert e_rgb.shape == (0, 16, 16, 3)
    assert json.loads(e_stats)["frame_count"] == 0

    # Fake batch of 3 frames with centered foreground square
    img = torch.zeros((3, 32, 32, 3), dtype=torch.float32)
    img[:, 8:24, 8:24, 0] = 0.8
    img[:, 8:24, 8:24, 2] = 0.6

    fake_alpha = torch.zeros((3, 32, 32), dtype=torch.float32)
    fake_alpha[:, 8:24, 8:24] = 1.0
    fake_alpha[:, 0:4, 0:4] = 0.1  # subtle noise to test mask_threshold

    with mock.patch.object(
        ben_nodes,
        "predict_ben_alpha_batch",
        return_value=(
            fake_alpha,
            {
                "version": "BEN2",
                "arch": "ben_base",
                "checkpoint": "BEN2_Base.safetensors",
                "device": "cpu",
                "precision": "fp32",
                "batch_size": 2,
                "elapsed_ms": 12.5,
            },
        ),
    ):
        res_rgba = node.remove_background(
            image=img,
            background_mode="transparent (RGBA)",
            refine_foreground=True,
            defringe_strength=0.6,
            mask_threshold=0.25,
            batch_size=2,
            invert_mask=False,
        )
        out_rgba, out_mask, out_def, stats_json = res_rgba["result"]
        assert out_rgba.shape == (3, 32, 32, 4)
        assert out_def.shape == (3, 32, 32, 3)
        assert out_mask.shape == (3, 32, 32)
        assert float(out_mask[:, 0:4, 0:4].max()) == 0.0
        assert float(out_mask[:, 12:20, 12:20].min()) > 0.99
        parsed = json.loads(stats_json)
        assert parsed["version"] == "BEN2"
        assert parsed["frame_count"] == 3
        assert "ui" in res_rgba

        # Chroma green + invert_mask
        res_green = node.remove_background(
            image=img,
            background_mode="chroma_green",
            defringe_strength=0.0,
            mask_threshold=0.25,
            invert_mask=True,
        )
        green_img, inv_mask, _, _ = res_green["result"]
        assert green_img.shape == (3, 32, 32, 3)
        assert torch.allclose(green_img[0, 0, 0], torch.tensor([0.0, 1.0, 0.0]))
        assert float(inv_mask[:, 0:4, 0:4].min()) == 1.0

        # Custom hex color
        res_hex = node.remove_background(
            image=img,
            background_mode="custom_color",
            background_hex="#336699",
            defringe_strength=0.0,
            mask_threshold=0.25,
        )
        hex_img = res_hex["result"][0]
        assert torch.allclose(
            hex_img[0, 0, 0],
            torch.tensor([0x33 / 255.0, 0x66 / 255.0, 0x99 / 255.0]),
            atol=1e-4,
        )

    # Verify aux_ben evictor registration & unload
    with ben_backend._BEN_CACHE_LOCK:
        ben_backend._BEN_CACHE["model"] = nn.Identity()
        ben_backend._BEN_CACHE["key"] = ("dummy", "cpu", "float32")
    vram_core.release_aux_vram()
    with ben_backend._BEN_CACHE_LOCK:
        assert ben_backend._BEN_CACHE["model"] is None


def test_alpha_matte_cutout_ben_gpu_backend():
    _, _, ben_backend, studio_nodes, _ = _get_modules()
    img = torch.rand((1, 32, 32, 3), dtype=torch.float32)
    fake_alpha = torch.ones((1, 32, 32), dtype=torch.float32)

    node = studio_nodes.ZiggartAlphaMatteAndCutout()
    with (
        mock.patch.object(ben_backend, "find_cached_ben_checkpoint", return_value=(Path("BEN2_Base.safetensors"), "BEN2")),
        mock.patch.object(
            ben_backend,
            "predict_ben_alpha_batch",
            return_value=(fake_alpha, {"version": "BEN2"}),
        ) as m_pred,
    ):
        res = node.extract_matte(image=img, backend="ben_gpu")
        assert m_pred.call_count == 1
        assert res["ui"]["metrics"][0]["backend_used"] == "ben_gpu (BEN2)"
        assert res["result"][0].shape == (1, 32, 32, 4)

    # Fallback gracefully if BEN raises
    with (
        mock.patch.object(ben_backend, "find_cached_ben_checkpoint", return_value=None),
        mock.patch.object(ben_backend, "predict_ben_alpha_batch", side_effect=RuntimeError("offline")),
    ):
        res_fb = node.extract_matte(image=img, backend="ben_gpu")
        assert "contour_saliency_fallback" in res_fb["ui"]["metrics"][0]["backend_used"]
