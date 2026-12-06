"""Standalone unit tests for Ziggart Unlimited-SVG nodes and native backend helpers."""

from __future__ import annotations

import base64
import json
import posixpath
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tests.conftest import load_ziggart_package

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def _get_modules():
    pkg = load_ziggart_package()
    svg_nodes = sys.modules[f"{pkg.__name__}.svg_nodes"]
    backend = sys.modules[f"{pkg.__name__}.unlimited_svg_backend"]
    return pkg, svg_nodes, backend


def test_svg_nodes_registered_in_package():
    pkg, _, _ = _get_modules()
    expected = {
        "ZiggartUnlimitedSVGLoader": "Ziggart Unlimited-SVG Loader",
        "ZiggartImageToSVG": "Ziggart Image to SVG (Unlimited-SVG)",
        "ZiggartFastImageToSVG": "Ziggart Fast Image to SVG (VTracer)",
        "ZiggartSVGSaverAndPreview": "Ziggart SVG Saver & Preview",
    }
    for key, display in expected.items():
        assert key in pkg.NODE_CLASS_MAPPINGS
        assert pkg.NODE_DISPLAY_NAME_MAPPINGS[key] == display
        cls = pkg.NODE_CLASS_MAPPINGS[key]
        assert cls.CATEGORY == "Ziggart/Vector"
        assert isinstance(cls.INPUT_TYPES(), dict)

    assert pkg.NODE_CLASS_MAPPINGS["ZiggartUnlimitedSVGLoader"].RETURN_TYPES == ("CLIP",)
    assert pkg.NODE_CLASS_MAPPINGS["ZiggartImageToSVG"].RETURN_TYPES == ("SVG", "STRING", "STRING")
    assert pkg.NODE_CLASS_MAPPINGS["ZiggartFastImageToSVG"].RETURN_TYPES == ("SVG", "STRING", "STRING")
    assert pkg.NODE_CLASS_MAPPINGS["ZiggartSVGSaverAndPreview"].OUTPUT_NODE is True


def test_fit_box_preserves_aspect_ratio():
    _, _, backend = _get_modules()
    # Landscape 200x100 -> 2048x1024 centered vertically
    x, y, w, h = backend.fit_box(100, 200, 2048)
    assert (w, h) == (2048, 1024)
    assert (x, y) == (0, 512)

    # Portrait 100x200 -> 1024x2048 centered horizontally
    x2, y2, w2, h2 = backend.fit_box(200, 100, 2048)
    assert (w2, h2) == (1024, 2048)
    assert (x2, y2) == (512, 0)

    # Square
    assert backend.fit_box(512, 512, 2048) == (0, 0, 2048, 2048)


@pytest.mark.skipif(torch is None, reason="PyTorch not installed")
def test_pad_image_and_apply_white_mask():
    _, _, backend = _get_modules()
    img = torch.zeros((1, 64, 128, 3), dtype=torch.float32)
    padded = backend.pad_image(img, size=128)
    assert padded.shape == (1, 3, 128, 128)
    assert float(padded.min()) >= -1.01
    assert float(padded.max()) <= 1.01

    # LoadImage convention: mask=1.0 becomes white (1.0)
    mask = torch.ones((1, 64, 128), dtype=torch.float32)
    masked = backend.apply_white_mask(img, mask, invert_mask=False)
    assert torch.allclose(masked, torch.ones_like(img))

    # AlphaMatte foreground convention: invert_mask=True keeps foreground (mask=1.0) unchanged
    fg_kept = backend.apply_white_mask(img, mask, invert_mask=True)
    assert torch.allclose(fg_kept, torch.zeros_like(img))


def test_close_svg_and_extract_svg_recovery():
    _, _, backend = _get_modules()

    complete = 'prefix <svg viewBox="0 0 1024 1024" width="1024" height="1024"><g><circle cx="10" cy="10" r="5"/></g></svg> trailing'
    svg, open_count = backend.extract_svg(complete)
    assert open_count == 0
    assert svg.startswith("<svg ") and svg.endswith("</svg>")

    # Truncated mid-generation -> auto-closes <g> and <svg>
    truncated = '<svg viewBox="0 0 1024 1024" width="1024" height="1024"><g><rect x="0" y="0" width="10" height="10"/>'
    recovered, open_count = backend.extract_svg(truncated)
    assert open_count == 2
    assert recovered.endswith("</g></svg>")

    # Stray closing tag should not crash with IndexError
    stray, _ = backend.close_svg("<svg></g><rect/></svg>")
    assert stray.startswith("<svg>")

    # Missing <svg raises RuntimeError
    with pytest.raises(RuntimeError, match="did not write an SVG"):
        backend.extract_svg("no vector output here")

    # Malformed XML raises RuntimeError
    with pytest.raises(RuntimeError, match="invalid SVG"):
        backend.extract_svg('<svg viewBox="0 0 10 10"><path d="M0 0" unclosed_attr=123></svg>')


def test_crop_canvas_rewrites_viewbox_and_dimensions():
    _, _, backend = _get_modules()
    raw = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" width="1024" height="1024"><rect width="1024" height="1024"/></svg>'

    cropped = backend.crop_canvas(raw, height=500, width=1000, fit=False)
    assert 'viewBox="0 256 1024 512"' in cropped
    assert 'width="1000"' in cropped
    assert 'height="500"' in cropped

    preview = backend.crop_canvas(raw, height=500, width=1000, fit=True)
    root_tag = preview.split(">", 1)[0] + ">"
    assert 'width="100%"' in root_tag
    assert 'height="' not in root_tag


def test_validate_state_dict_and_ensure_weights(tmp_path):
    _, _, backend = _get_modules()

    backend.validate_unlimited_svg_state_dict(
        {"tokenizer_json": b"{}", "vision.sam.pos_embed": object(), "model.norm.weight": object()}
    )

    with pytest.raises(ValueError, match="Not a ComfyUI Unlimited-SVG model file"):
        backend.validate_unlimited_svg_state_dict({"model.embed_tokens.weight": object()})

    # Offline mode raises FileNotFoundError when file is missing
    with pytest.raises(FileNotFoundError, match="auto_download is disabled"):
        backend.ensure_unlimited_svg_weights(auto_download=False, target_dir=str(tmp_path))

    # Existing cached file is returned without calling hf_hub_download
    cached = tmp_path / backend.DEFAULT_HF_FILENAME
    cached.write_bytes(b"mock-safetensors")
    assert backend.ensure_unlimited_svg_weights(auto_download=False, target_dir=str(tmp_path)) == str(cached)

    # Auto-download delegates to huggingface_hub.hf_hub_download
    empty_dir = tmp_path / "dl"
    empty_dir.mkdir()
    fake_out = empty_dir / backend.DEFAULT_HF_FILENAME
    with patch("huggingface_hub.hf_hub_download", return_value=str(fake_out)) as mock_dl:
        result = backend.ensure_unlimited_svg_weights(auto_download=True, target_dir=str(empty_dir))
        assert result == str(fake_out)
        mock_dl.assert_called_once_with(
            repo_id=backend.DEFAULT_HF_REPO_ID,
            filename=backend.DEFAULT_HF_FILENAME,
            local_dir=str(empty_dir),
        )


@pytest.mark.skipif(torch is None, reason="PyTorch not installed")
def test_image_to_svg_node_end_to_end_and_vram_eviction():
    _, svg_nodes, backend = _get_modules()

    fake_clip = MagicMock()
    fake_clip.tokenize.return_value = {"unlimited_svg": [[(1, 1.0)]]}
    fake_clip.generate.return_value = [10, 20, 30]
    fake_clip.decode.return_value = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" width="1024" height="1024">'
        '<circle cx="512" cy="512" r="200" fill="#ff0000"/></svg>'
    )

    node = svg_nodes.ZiggartImageToSVG()
    img = torch.zeros((1, 256, 512, 3), dtype=torch.float32)

    with patch.object(svg_nodes, "release_aux_vram") as mock_evict:
        svg_obj, svg_code, stats_json = node.convert(
            image=img,
            clip=fake_clip,
            preset="Photo / Natural (temp 0.65)",
            max_length=4096,
            temperature=0.0,
            seed=42,
            unload_other_models=True,
        )
        mock_evict.assert_called_once()

    # Verify upstream "SVG:" prompt contract & preset resolution
    fake_clip.tokenize.assert_called_once()
    assert fake_clip.tokenize.call_args.args[0] == "SVG:"
    gen_kwargs = fake_clip.generate.call_args.kwargs
    assert gen_kwargs["do_sample"] is True
    assert gen_kwargs["temperature"] == pytest.approx(0.65)
    assert gen_kwargs["repetition_penalty"] == pytest.approx(1.05)

    assert 'width="512"' in svg_code
    assert 'height="256"' in svg_code
    assert backend.extract_svg_text_from_input(svg_obj=svg_obj) == svg_code

    stats = json.loads(stats_json)
    assert stats["width"] == 512
    assert stats["height"] == 256
    assert stats["tokens_generated"] == 3
    assert stats["truncated_closed_tags"] == 0


def test_svg_saver_and_preview_node(tmp_path):
    _, svg_nodes, backend = _get_modules()

    sample_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50" width="100" height="50">'
        '<rect width="100" height="50" fill="blue"/></svg>'
    )
    fake_fp = SimpleNamespace(get_output_directory=lambda: str(tmp_path))

    node = svg_nodes.ZiggartSVGSaverAndPreview()
    with patch.object(svg_nodes, "folder_paths", fake_fp):
        res = node.save_and_preview(
            filename_prefix="../../escape/my_logo",
            save_to_disk=True,
            preview_background="dark",
            svg=backend.wrap_comfy_svg([sample_svg]),
            unique_id="node-svg-1",
        )

    file_path, out_code = res["result"]
    saved_path = Path(file_path)
    assert saved_path.is_file()
    # Path traversal segments must be stripped so output stays strictly inside tmp_path
    assert tmp_path.resolve() in saved_path.resolve().parents
    assert saved_path.read_text(encoding="utf-8") == sample_svg
    assert out_code == sample_svg

    preview_items = res["ui"]["ziggart_svg_preview"]
    assert len(preview_items) == 1
    assert preview_items[0]["background"] == "dark"
    assert preview_items[0]["viewBox"] == "0 0 100 50"
    assert base64.b64decode(preview_items[0]["svg_b64"]).decode("utf-8") == sample_svg


def test_get_text_encoders_dirs_sanitizes_yaml_comments_and_prefers_text_encoders():
    _, _, backend = _get_modules()
    fake_fp = SimpleNamespace(
        get_folder_paths=lambda _k: [
            r"E:\New_ComfyUI\models\clip\  # legacy location still supported",
            r"E:\New_ComfyUI\models\text_encoders\   # preferred dir",
            r"E:\New_ComfyUI\models\clip",
        ]
    )
    with patch.object(backend, "_folder_paths", fake_fp):
        dirs = backend.get_text_encoders_dirs()
    assert dirs[0].endswith("text_encoders\\") or dirs[0].endswith("text_encoders")
    assert all("#" not in d for d in dirs)
    assert len(dirs) == 2


def test_get_text_encoders_dirs_handles_windows_paths_on_posix():
    _, _, backend = _get_modules()
    fake_fp = SimpleNamespace(
        get_folder_paths=lambda _k: [
            r"E:\New_ComfyUI\models\clip\  # legacy location still supported",
            r"E:\New_ComfyUI\models\text_encoders\   # preferred dir",
            r"E:\New_ComfyUI\models\clip",
            "/opt/ComfyUI/models/text_encoders/  # posix path",
        ]
    )
    with patch.object(backend, "_folder_paths", fake_fp), patch.object(
        backend.os.path, "normpath", side_effect=posixpath.normpath
    ):
        dirs = backend.get_text_encoders_dirs()
    assert dirs[0].endswith("text_encoders")
    assert all("#" not in d for d in dirs)
    assert len(dirs) == 3


def test_should_pin_on_gpu_and_vram_cleanup_tiers():
    _, svg_nodes, backend = _get_modules()

    fake_mm_high = SimpleNamespace(
        get_free_memory=lambda _d: 10 * 1024**3,
        get_total_memory=lambda _d: 16 * 1024**3,
    )
    with patch.object(backend, "_comfy_mm", fake_mm_high):
        assert backend._should_pin_on_gpu(True, SimpleNamespace(type="cuda")) is True
        assert backend._should_pin_on_gpu(False, SimpleNamespace(type="cuda")) is False
        assert backend._should_pin_on_gpu(True, SimpleNamespace(type="cpu")) is False

    fake_mm_low = SimpleNamespace(
        get_free_memory=lambda _d: 4 * 1024**3,
        get_total_memory=lambda _d: 8 * 1024**3,
    )
    with patch.object(backend, "_comfy_mm", fake_mm_low):
        assert backend._should_pin_on_gpu(True, SimpleNamespace(type="cuda")) is False

    # _post_inference_vram_cleanup only flushes on low_8gb AND unload_other_models=True
    fake_comfy_mm = MagicMock()
    with patch.object(svg_nodes, "comfy_mm", fake_comfy_mm):
        with patch.object(svg_nodes, "detect_gpu_vram_info", return_value={"resolved_tier": "balanced_16gb"}):
            svg_nodes._post_inference_vram_cleanup(unload_other_models=True)
            fake_comfy_mm.soft_empty_cache.assert_not_called()

        with patch.object(svg_nodes, "detect_gpu_vram_info", return_value={"resolved_tier": "low_8gb"}):
            svg_nodes._post_inference_vram_cleanup(unload_other_models=False)
            fake_comfy_mm.soft_empty_cache.assert_not_called()

            svg_nodes._post_inference_vram_cleanup(unload_other_models=True)
            fake_comfy_mm.soft_empty_cache.assert_called_once()


def test_generate_svg_text_stream_preview_toggle():
    _, svg_nodes, _ = _get_modules()

    fake_clip = MagicMock()
    fake_clip.generate.return_value = [1, 2, 3]
    fake_clip.decode.return_value = "<svg></svg>"
    fake_server = SimpleNamespace(client_id="client-1", send_progress_text=MagicMock())
    fake_ps = SimpleNamespace(instance=fake_server)

    with patch.object(svg_nodes, "PromptServer", fake_ps), patch.object(
        svg_nodes, "stream_generated_tokens"
    ) as mock_stream:
        # Default stream_preview=False must bypass stream_generated_tokens completely
        svg_nodes._generate_svg_text(fake_clip, {}, "node-1", 512, 512, stream_preview=False)
        mock_stream.assert_not_called()

        # stream_preview=True enters stream_generated_tokens
        svg_nodes._generate_svg_text(fake_clip, {}, "node-1", 512, 512, stream_preview=True)
        mock_stream.assert_called_once()


def test_loader_and_converter_new_speed_inputs_and_fast_preset():
    _, svg_nodes, backend = _get_modules()

    loader_inputs = svg_nodes.ZiggartUnlimitedSVGLoader.INPUT_TYPES()
    assert "keep_on_gpu" in loader_inputs["optional"]
    assert "compile_mode" in loader_inputs["optional"]
    assert loader_inputs["optional"]["keep_on_gpu"][1]["default"] is True
    assert loader_inputs["optional"]["compile_mode"][1]["default"] == "off"

    conv_inputs = svg_nodes.ZiggartImageToSVG.INPUT_TYPES()
    assert "stream_preview" in conv_inputs["optional"]
    assert conv_inputs["optional"]["stream_preview"][1]["default"] is False
    assert "simplify_colors" in conv_inputs["optional"]
    assert conv_inputs["optional"]["simplify_colors"][1]["default"] == 0
    assert "Fast Icon / Emblem (temp 0.0)" in svg_nodes.SAMPLING_PRESETS
    assert svg_nodes.SAMPLING_PRESETS["Fast Icon / Emblem (temp 0.0)"]["max_length_cap"] == 4096

    # simplify_image_colors(x, 0) is a fast no-op
    sentinel = object()
    assert backend.simplify_image_colors(sentinel, 0) is sentinel


def test_maybe_compile_decoder_handles_off_and_in_place_compile():
    _, _, backend = _get_modules()

    decoder = MagicMock()
    clip = SimpleNamespace(
        cond_stage_model=SimpleNamespace(
            unlimited_svg=SimpleNamespace(transformer=SimpleNamespace(model=decoder))
        )
    )
    fake_torch = SimpleNamespace(compile=MagicMock())
    with patch.object(backend, "torch", fake_torch):
        assert backend._maybe_compile_decoder(clip, "off") is False
        decoder.compile.assert_not_called()

        assert backend._maybe_compile_decoder(clip, "reduce-overhead") is True
        decoder.compile.assert_called_once_with(mode="reduce-overhead", dynamic=True)


def test_ensure_svg_viewbox_adds_missing_viewbox_and_preserves_existing():
    _, _, backend = _get_modules()

    no_vb = '<svg version="1.1" xmlns="http://www.w3.org/2000/svg" width="512" height="256"><path d="M0 0"/></svg>'
    with_vb = backend.ensure_svg_viewbox(no_vb, 512, 256)
    assert 'viewBox="0 0 512 256"' in with_vb

    already = '<svg viewBox="0 0 100 100" width="512" height="256"><rect/></svg>'
    assert backend.ensure_svg_viewbox(already, 512, 256) == already


def test_fast_image_to_svg_vtracer_missing_package_gives_clear_error():
    import numpy as np

    _, svg_nodes, _ = _get_modules()
    node = svg_nodes.ZiggartFastImageToSVG()
    img = np.zeros((1, 32, 32, 3), dtype=np.float32)

    with patch.dict(sys.modules, {"vtracer": None}):
        with pytest.raises(RuntimeError, match="pip install vtracer"):
            node.convert(image=img)


def test_fast_image_to_svg_vtracer_end_to_end_presets_and_transparent_mask():
    import numpy as np
    from PIL import Image

    _, svg_nodes, backend = _get_modules()
    captured: dict[str, object] = {}

    def fake_convert(raw_bytes, **kwargs):
        captured["bytes"] = raw_bytes
        captured["kwargs"] = kwargs
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<svg version="1.1" xmlns="http://www.w3.org/2000/svg" width="64" height="32">'
            '<path d="M0 0 L10 10 Z" fill="#000000"/></svg>'
        )

    fake_vtracer = SimpleNamespace(convert_raw_image_to_svg=fake_convert)
    node = svg_nodes.ZiggartFastImageToSVG()
    img = np.ones((1, 32, 64, 3), dtype=np.float32) * 0.5
    # Top half transparent (mask=1.0), bottom half opaque (mask=0.0)
    mask = np.zeros((1, 32, 64), dtype=np.float32)
    mask[:, :16, :] = 1.0

    with patch.dict(sys.modules, {"vtracer": fake_vtracer}):
        svg_obj, svg_code, stats_json = node.convert(
            image=img,
            preset="B&W Foil / Spot-UV Mask",
            mask=mask,
            invert_mask=False,
            transparent_mask=True,
        )

    # Preset resolved to binary mode and viewBox was injected automatically
    assert captured["kwargs"]["colormode"] == "binary"
    assert captured["kwargs"]["mode"] == "spline"
    assert 'viewBox="0 0 64 32"' in svg_code
    assert backend.extract_svg_text_from_input(svg_obj=svg_obj) == svg_code

    # Verify PNG passed to vtracer has RGBA alpha channel with top row alpha=0 and bottom row alpha=255
    decoded = Image.open(BytesIO(captured["bytes"]))
    assert decoded.mode == "RGBA"
    assert decoded.size == (64, 32)
    assert decoded.getpixel((0, 0))[3] == 0
    assert decoded.getpixel((0, 31))[3] == 255

    stats = json.loads(stats_json)
    assert stats["backend"] == "vtracer"
    assert stats["colormode"] == "binary"
    assert stats["width"] == 64
    assert stats["height"] == 32
    assert stats["transparent_mask"] is True
