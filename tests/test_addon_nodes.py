from __future__ import annotations

import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "ziggart_nodes_addon_test"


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


class CropAndStitchNodesTests(unittest.TestCase):
    def test_crop_and_stitch_roundtrip_rgba(self):
        crop_node = addon_nodes.ZiggartCropByBBox()
        stitch_node = addon_nodes.ZiggartStitchByBBox()

        base_img = torch.zeros((1, 256, 256, 4), dtype=torch.float32)
        base_img[:, :, :, 3] = 0.85

        bboxes_json = json.dumps(
            [
                {
                    "frame_index": 0,
                    "detections": [
                        {
                            "id": 1,
                            "box": [40, 40, 100, 100],
                            "padded_crop": [24, 24, 120, 120],
                            "label": "eye",
                        }
                    ],
                }
            ]
        )

        crops, crop_masks, pipe = crop_node.crop(
            image=base_img,
            bboxes_json=bboxes_json,
            target_resolution=256,
            crop_factor_override=0.0,
            skip_upscale_if_larger=False,
            feather_mask=8,
        )
        self.assertEqual(crops.shape, (1, 256, 256, 4))
        self.assertEqual(crop_masks.shape, (1, 256, 256))

        # Simulate external node modifying the RGB crop to white (1.0)
        refined_crops = torch.ones((1, 256, 256, 3), dtype=torch.float32)
        stitched_img, comp_mask = stitch_node.stitch(
            stitch_pipe=pipe,
            refined_crops=refined_crops,
            feather_mask=8,
            blend_opacity=1.0,
        )

        self.assertEqual(stitched_img.shape, (1, 256, 256, 4))
        self.assertEqual(comp_mask.shape, (1, 256, 256))
        # Center of crop (72, 72) should now be close to 1.0 in RGB, outside (5, 5) should remain 0.0
        self.assertGreater(stitched_img[0, 72, 72, 0].item(), 0.9)
        self.assertEqual(stitched_img[0, 5, 5, 0].item(), 0.0)
        # Alpha channel preserved
        self.assertAlmostEqual(stitched_img[0, 72, 72, 3].item(), 0.85, places=5)


class AutoPromptDetailerTests(unittest.TestCase):
    @mock.patch.object(addon_nodes, "_resolve_gguf", return_value="dummy.gguf")
    @mock.patch.object(addon_nodes, "detect_objects_with_vlm")
    def test_auto_prompt_detailer_generates_custom_prompts_per_crop(self, mock_detect, mock_resolve):
        mock_detect.return_value = (
            [(20, 20, 80, 80), (140, 140, 200, 200)],
            "<20><20><80><80><140><140><200><200>",
        )

        class FakeManager:
            def __init__(self):
                self.chat_calls = 0
                self.unloaded = False

            def load(self, config, unload_comfy_models=True):
                pass

            def chat(self, messages, **kwargs):
                self.chat_calls += 1
                return f"custom micro prompt #{self.chat_calls}"

            def unload(self):
                self.unloaded = True

        fake_mgr = FakeManager()
        mock_model = mock.MagicMock()
        mock_clip = mock.MagicMock()
        tokenized_texts = []

        def record_tokenize(text):
            tokenized_texts.append(text)
            return ["tok"]

        mock_clip.tokenize.side_effect = record_tokenize
        mock_clip.encode_from_tokens.return_value = (torch.zeros((1, 8, 768)), torch.zeros((1, 768)))

        mock_vae = mock.MagicMock()
        mock_vae.encode.side_effect = lambda pixels: torch.zeros(
            (pixels.shape[0], 16, pixels.shape[1] // 8, pixels.shape[2] // 8)
        )
        mock_vae.decode.side_effect = lambda samples: torch.ones(
            (samples.shape[0], samples.shape[2] * 8, samples.shape[3] * 8, 3)
        )

        node = addon_nodes.ZiggartAutoPromptDetailer()
        img = torch.zeros((1, 256, 256, 3), dtype=torch.float32)

        with mock.patch.object(addon_nodes, "MODEL_MANAGER", fake_mgr):
            out_img, crops_ref, crops_base, preview, mask, prompts_json = node.auto_refine(
                image=img,
                model=mock_model,
                clip=mock_clip,
                vae=mock_vae,
                detector_model="model.gguf",
                detector_mmproj="mmproj.gguf",
                detection_prompt="hands",
                prompt_instruction="Describe hand.",
                base_positive_suffix="sharp 8k",
                detail_negative_prompt="blurry",
                crop_factor=1.5,
                target_detail_resolution=256,
                steps=8,
                cfg=1.5,
                denoise=0.4,
                sampler_name="euler",
                scheduler="simple",
                seed=42,
                max_detections=2,
                feather_mask=8,
                free_vram_after=True,
            )

        self.assertEqual(out_img.shape, (1, 256, 256, 3))
        self.assertEqual(fake_mgr.chat_calls, 2)
        self.assertTrue(fake_mgr.unloaded)
        parsed_prompts = json.loads(prompts_json)
        self.assertEqual(len(parsed_prompts), 2)
        self.assertEqual(parsed_prompts[0]["prompt"], "custom micro prompt #1, sharp 8k")
        self.assertEqual(parsed_prompts[1]["prompt"], "custom micro prompt #2, sharp 8k")
        self.assertIn("custom micro prompt #1, sharp 8k", tokenized_texts)
        self.assertIn("custom micro prompt #2, sharp 8k", tokenized_texts)


class CriticAndInpaintPrompterTests(unittest.TestCase):
    @mock.patch.object(addon_nodes, "_resolve_gguf", return_value="dummy.gguf")
    def test_vlm_image_critic_parses_defects_and_sets_gate(self, mock_resolve):
        class FakeManager:
            def load(self, config, unload_comfy_models=True):
                pass

            def chat(self, messages, **kwargs):
                return json.dumps(
                    {
                        "score": 4,
                        "issues": "Six fingers on left hand",
                        "fix_prompt": "anatomically correct five-fingered hand, natural skin texture",
                        "boxes": [[200, 300, 400, 500]],
                    }
                )

            def unload(self):
                pass

        node = addon_nodes.ZiggartVLMImageCritic()
        img = torch.ones((1, 200, 200, 3), dtype=torch.float32)

        with mock.patch.object(addon_nodes, "MODEL_MANAGER", FakeManager()):
            preview, mask, bboxes_json, fix_prompt, report_json, needs_refinement = node.critique(
                image=img,
                model="model.gguf",
                mmproj="mmproj.gguf",
                inspection_focus="hands_and_limbs",
                crop_factor=1.5,
                max_detections=4,
                feather_mask=8,
                free_vram_after=True,
            )

        self.assertTrue(needs_refinement)
        self.assertEqual(fix_prompt, "anatomically correct five-fingered hand, natural skin texture")
        self.assertEqual(preview.shape, (1, 200, 200, 3))
        self.assertEqual(mask.shape, (1, 200, 200))
        report = json.loads(report_json)
        self.assertEqual(report["frames"][0]["score"], 4)
        self.assertEqual(report["frames"][0]["defect_count"], 1)
        self.assertEqual(report["failing_frame_indices"], [0])
        self.assertEqual(report["passing_frame_indices"], [])

    @mock.patch.object(addon_nodes, "_resolve_gguf", return_value="dummy.gguf")
    def test_vlm_inpaint_prompter_extracts_mask_bbox(self, mock_resolve):
        class FakeManager:
            def load(self, config, unload_comfy_models=True):
                pass

            def chat(self, messages, **kwargs):
                return "vintage gold aviator sunglasses with warm sunset reflections"

            def unload(self):
                pass

        node = addon_nodes.ZiggartVLMInpaintPrompter()
        img = torch.ones((1, 200, 200, 3), dtype=torch.float32)
        mask = torch.zeros((1, 200, 200), dtype=torch.float32)
        mask[0, 50:100, 60:140] = 1.0

        with mock.patch.object(addon_nodes, "MODEL_MANAGER", FakeManager()):
            pos, neg, preview, bboxes_json = node.generate_inpaint_prompt(
                image=img,
                mask=mask,
                model="model.gguf",
                mmproj="mmproj.gguf",
                edit_instruction="add aviator sunglasses",
                crop_factor=1.5,
                free_vram_after=True,
            )

        self.assertEqual(pos, "vintage gold aviator sunglasses with warm sunset reflections")
        self.assertEqual(preview.shape, (1, 200, 200, 3))
        bbox_data = json.loads(bboxes_json)
        self.assertEqual(bbox_data[0]["detections"][0]["box"], [60, 50, 140, 100])


class SmartTileUpscalerTests(unittest.TestCase):
    def test_smart_tile_upscaler_pure_krea2_mode_without_vlm(self):
        node = addon_nodes.ZiggartSmartTileUpscaler()
        mock_model = mock.MagicMock()
        mock_clip = mock.MagicMock()
        mock_clip.tokenize.return_value = ["tok"]
        mock_clip.encode_from_tokens.return_value = (torch.zeros((1, 8, 768)), torch.zeros((1, 768)))

        mock_vae = mock.MagicMock()
        mock_vae.encode.side_effect = lambda pixels: torch.zeros(
            (pixels.shape[0], 16, pixels.shape[1] // 8, pixels.shape[2] // 8)
        )
        mock_vae.decode.side_effect = lambda samples: torch.ones(
            (samples.shape[0], samples.shape[2] * 8, samples.shape[3] * 8, 3)
        ) * 0.5

        img = torch.zeros((1, 128, 128, 3), dtype=torch.float32)
        # With enable_vlm_tile_prompts=False, no GGUF files are resolved or loaded
        upscaled, tile_batch, tile_prompts_json = node.upscale(
            image=img,
            model=mock_model,
            clip=mock_clip,
            vae=mock_vae,
            upscale_by=2.0,
            tile_size=128,
            tile_overlap=32,
            enable_vlm_tile_prompts=False,
            base_positive_prompt="sharp 8k",
            negative_prompt="blurry",
            steps=8,
            cfg=1.5,
            denoise=0.35,
            sampler_name="euler",
            scheduler="simple",
            seed=42,
            free_vram_after=True,
        )

        # 128x128 upscaled by 2.0 -> 256x256
        self.assertEqual(upscaled.shape, (1, 256, 256, 3))
        self.assertTrue(torch.allclose(upscaled, torch.full((1, 256, 256, 3), 0.5), atol=1e-4))
        self.assertGreater(tile_batch.shape[0], 1)
        # CLIP tokenize called only once for positive and once for negative
        self.assertEqual(mock_clip.tokenize.call_count, 2)


class UpgradeBSelfHealingAndMattingTests(unittest.TestCase):
    def test_contour_mask_refiner_and_stitch_integration(self):
        img = torch.zeros((1, 128, 128, 3), dtype=torch.float32)
        # Bright foreground object in the center of bbox [20, 20, 100, 100]
        img[:, 40:80, 40:80, :] = torch.tensor([0.9, 0.3, 0.2])

        refiner = addon_nodes.ZiggartContourMaskRefiner()
        bboxes = [(20, 20, 100, 100)]
        comb_mask, crop_masks, preview, refined_bboxes = refiner.refine_contours(
            image=img,
            refinement_mode="edge_and_chroma_guided",
            crop_factor=1.2,
            expand_contour_px=4,
            feather_radius_px=6,
            bboxes=bboxes,
        )
        self.assertEqual(comb_mask.shape, (1, 128, 128))
        self.assertEqual(preview.shape, (1, 128, 128, 3))
        self.assertEqual(len(refined_bboxes), 1)
        self.assertIn("contour_mask", refined_bboxes[0])
        # Center of object should have higher mask value than outer corner
        self.assertGreater(comb_mask[0, 60, 60].item(), comb_mask[0, 22, 22].item())

    def test_color_and_frequency_matcher_locks_tone_and_preserves_detail(self):
        orig = torch.full((1, 64, 64, 3), 0.35, dtype=torch.float32)
        # Refined has shifted overall brightness (0.75) plus high-frequency checkerboard detail
        refined = torch.full((1, 64, 64, 3), 0.75, dtype=torch.float32)
        refined[:, ::2, ::2, :] += 0.12

        matcher = addon_nodes.ZiggartColorAndFrequencyMatcher()
        matched, heatmap = matcher.match_color(
            original_image=orig,
            refined_image=refined,
            color_match_mode="lab_reinhard_transfer",
            color_match_strength=1.0,
            high_freq_detail_preserve=1.0,
            low_freq_blur_radius=5,
        )
        self.assertEqual(matched.shape, (1, 64, 64, 3))
        self.assertEqual(heatmap.shape, (1, 64, 64, 3))
        # Mean luminance of matched should be much closer to orig (0.35) than refined (0.78)
        self.assertLess(abs(matched.mean().item() - orig.mean().item()), 0.08)
        # High-frequency detail (std > 0) preserved
        self.assertGreater(matched.std().item(), 0.01)

    def test_closed_loop_self_healing_detailer_iterates_and_improves(self):
        node = addon_nodes.ZiggartClosedLoopSelfHealingDetailer()
        mock_model = mock.MagicMock()
        mock_clip = mock.MagicMock()
        mock_clip.tokenize.return_value = ["tok"]
        mock_clip.encode_from_tokens.return_value = (torch.zeros((1, 8, 64)), torch.zeros((1, 64)))

        mock_vae = mock.MagicMock()
        mock_vae.encode.side_effect = lambda pixels: torch.zeros(
            (pixels.shape[0], 16, pixels.shape[1] // 8, pixels.shape[2] // 8)
        )

        # Decode produces a crisp textured crop so signal quality score increases
        def fake_decode(samples):
            h = samples.shape[2] * 8
            w = samples.shape[3] * 8
            out = torch.full((samples.shape[0], h, w, 3), 0.5, dtype=torch.float32)
            out[:, ::2, ::2, :] = 0.85
            out[:, 1::2, 1::2, :] = 0.15
            return out

        mock_vae.decode.side_effect = fake_decode

        # Flat blurry input image -> low initial score
        img = torch.full((1, 128, 128, 3), 0.5, dtype=torch.float32)
        healed_img, best_score, iters_run, healed_mask, audit_json = node.self_heal(
            image=img,
            model=mock_model,
            clip=mock_clip,
            vae=mock_vae,
            detail_positive_prompt="sharp detailed face",
            detail_negative_prompt="blurry",
            target_score=8.5,
            max_iterations=2,
            crop_factor=1.2,
            target_detail_resolution=128,
            steps=4,
            cfg=1.5,
            base_denoise=0.40,
            step_denoise_boost=0.10,
            sampler_name="euler",
            scheduler="simple",
            seed=42,
            feather_mask=8,
            use_contour_mask=True,
            lock_color_and_lighting=True,
            never_degrade=True,
            bboxes=[(16, 16, 112, 112)],
        )
        self.assertEqual(healed_img.shape, (1, 128, 128, 3))
        self.assertGreaterEqual(iters_run, 1)
        self.assertGreater(best_score, 3.0)
        audit = json.loads(audit_json)
        self.assertEqual(len(audit["regions"]), 1)

        # Test VLM scoring via MODEL_MANAGER.chat + mismatched contour_mask resizing + ZiggartCropByBBox ZIGGART_BBOX support
        fake_vlm_cfg = mock.MagicMock()
        fake_vlm_cfg.model_path = "dummy_qwen3vl.gguf"
        with mock.patch.object(addon_nodes.MODEL_MANAGER, "load") as mock_load, mock.patch.object(
            addon_nodes.MODEL_MANAGER,
            "chat",
            return_value='{"score": 9.2, "fix_hint": "clean hands"}',
        ) as mock_chat:
            v_score, v_hint = addon_nodes._score_crop_with_vlm_or_signal(
                img[:, :64, :64, :], fake_vlm_cfg, "hero portrait"
            )
            mock_load.assert_called_once()
            mock_chat.assert_called_once()
            self.assertGreater(v_score, 6.0)
            self.assertEqual(v_hint, "clean hands")

        # Test mismatched contour_mask tensor inside bboxes dict
        mismatched_bbox_payload = [
            {
                "frame_index": 0,
                "box": (16, 16, 112, 112),
                "padded_crop": (8, 8, 120, 120),
                "contour_mask": torch.ones((32, 32), dtype=torch.float32),
            }
        ]
        healed_img2, _, _, _, _ = node.self_heal(
            image=img,
            model=mock_model,
            clip=mock_clip,
            vae=mock_vae,
            detail_positive_prompt="sharp detailed face",
            detail_negative_prompt="blurry",
            target_score=8.5,
            max_iterations=1,
            bboxes=mismatched_bbox_payload,
        )
        self.assertEqual(healed_img2.shape, (1, 128, 128, 3))

        # Test ZiggartCropByBBox with ZIGGART_BBOX input
        crop_node = addon_nodes.ZiggartCropByBBox()
        crops_t, masks_t, pipe = crop_node.crop(
            image=img,
            bboxes=[(16, 16, 80, 80)],
            target_resolution=64,
        )
        self.assertEqual(crops_t.shape[0], 1)
        self.assertEqual(masks_t.shape[0], 1)


class BugfixRegressionTests(unittest.TestCase):
    def test_c4_color_matcher_preserves_ref_resolution_and_blends_unmasked_with_original(self):
        # Original image is 64x64 black (0.0); refined is 128x128 mid-gray; style_ref is 32x32 bright (0.9)
        orig_img = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        refined_img = torch.full((1, 128, 128, 3), 0.4, dtype=torch.float32)
        style_tensor = torch.full((1, 32, 32, 3), 0.9, dtype=torch.float32)

        # 4D mask [1, 128, 128, 1]: left half masked (1.0), right half unmasked (0.0)
        mask_4d = torch.zeros((1, 128, 128, 1), dtype=torch.float32)
        mask_4d[:, :, :64, :] = 1.0

        matcher = addon_nodes.ZiggartColorAndFrequencyMatcher()
        matched, heatmap = matcher.match_color(
            original_image=orig_img,
            refined_image=refined_img,
            color_match_mode="rgb_mean_std",
            color_match_strength=1.0,
            high_freq_detail_preserve=1.0,
            low_freq_blur_radius=5,
            mask=mask_4d,
            style_ref={"reference_image": style_tensor, "color_lock_strength": 1.0},
        )
        # Must keep refined_img's 128x128 resolution (never resize ref to orig!)
        self.assertEqual(matched.shape, (1, 128, 128, 3))
        self.assertEqual(heatmap.shape, (1, 128, 128, 3))
        # Masked left half takes bright color stats (~0.9) from style_ref
        self.assertGreater(matched[0, :, :64, :].mean().item(), 0.75)
        # Unmasked right half blends with original_image (0.0), NOT style_ref (0.9)
        self.assertLess(matched[0, :, 64:, :].mean().item(), 0.05)

        # Also verify 1-channel grayscale inputs + 2D mask work cleanly
        gray_orig = torch.full((1, 32, 32, 1), 0.2, dtype=torch.float32)
        gray_ref = torch.full((1, 64, 64, 1), 0.7, dtype=torch.float32)
        mask_2d = torch.ones((64, 64), dtype=torch.float32)
        out_gray = addon_nodes.match_color_and_frequency_tensor(
            gray_orig, gray_ref, weight_mask=mask_2d
        )
        self.assertEqual(out_gray.shape, (1, 64, 64, 3))

    def test_h15_gaussian_blur_small_crop_with_large_radius(self):
        tiny = torch.rand((1, 4, 4, 3), dtype=torch.float32)
        blurred = addon_nodes._gaussian_blur_nhwc(tiny, radius=64)
        self.assertEqual(blurred.shape, (1, 4, 4, 3))
        self.assertTrue(torch.isfinite(blurred).all())

    def test_h16_sanitize_bbox_item_and_json_payload_guards_malformed_and_clamps(self):
        payload = json.dumps(
            [
                None,
                "not_a_dict",
                [10, 20],
                {"frame_index": None, "detections": None},
                {
                    "frame_index": 99,
                    "detections": [
                        None,
                        {"box": None},
                        {"box": [10, 20]},
                        {"box": [200, 200, 300, 300], "padded_crop": [200, 200, 100, 100]},  # degenerate padded_crop
                        {"box": [300, 300, 400, 400]},  # completely out of bounds -> degenerate after clamp
                        {"box": [10, 10, 50, 50], "padded_crop": [-20, -10, 150, 160]},
                    ],
                },
            ]
        )
        records = addon_nodes._parse_bboxes_json_payload(payload, batch_size=2, img_w=100, img_h=100)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["frame_index"], 1)  # clamped to batch_size - 1
        self.assertEqual(records[0]["padded_crop"], (0, 0, 100, 100))  # clamped to image bounds

        # Stitch with out-of-bounds / degenerate meta safely skips without crashing
        stitch_node = addon_nodes.ZiggartStitchByBBox()
        pipe = {
            "base_image": torch.zeros((1, 64, 64, 1), dtype=torch.float32),
            "crops": [
                {"frame_index": 5, "cx0": 100, "cy0": 100, "cx1": 150, "cy1": 150},
                {"frame_index": 0, "cx0": 0, "cy0": 0, "cx1": 32, "cy1": 32},
            ],
        }
        stitched, comp_mask = stitch_node.stitch(
            stitch_pipe=pipe,
            refined_crops=torch.ones((2, 32, 32, 1), dtype=torch.float32),
            feather_mask=0,
            blend_opacity=1.0,
        )
        self.assertEqual(stitched.shape, (1, 64, 64, 3))
        self.assertGreater(stitched[0, 16, 16, 0].item(), 0.9)

    def test_h17_self_heal_overlapping_regions_do_not_overwrite_with_stale_crop_orig(self):
        node = addon_nodes.ZiggartClosedLoopSelfHealingDetailer()
        mock_model = mock.MagicMock()
        mock_clip = mock.MagicMock()
        mock_clip.tokenize.return_value = ["tok"]
        mock_clip.encode_from_tokens.return_value = (torch.zeros((1, 8, 64)), torch.zeros((1, 64)))
        mock_vae = mock.MagicMock()
        mock_vae.encode.side_effect = lambda pixels: torch.zeros(
            (pixels.shape[0], 16, pixels.shape[1] // 8, pixels.shape[2] // 8)
        )

        # First region paints 0.8 with alpha=1.0; second overlapping region has alpha=0.0,
        # so its (1 - blend_4d) * current_rgb must preserve 0.8 instead of reverting to stale crop_orig (0.0).
        mock_vae.decode.side_effect = lambda samples: torch.full(
            (samples.shape[0], samples.shape[2] * 8, samples.shape[3] * 8, 3), 0.8, dtype=torch.float32
        )
        img = torch.zeros((1, 128, 128, 3), dtype=torch.float32)  # initial black image (0.0, score=1.0)
        boxes = [
            {
                "frame_index": 0,
                "box": (16, 16, 112, 112),
                "padded_crop": (16, 16, 112, 112),
                "contour_mask": torch.ones((96, 96), dtype=torch.float32),
            },
            {
                "frame_index": 0,
                "box": (16, 16, 112, 112),
                "padded_crop": (16, 16, 112, 112),
                "contour_mask": torch.zeros((96, 96), dtype=torch.float32),
            },
        ]
        healed, _, _, _, _ = node.self_heal(
            image=img,
            model=mock_model,
            clip=mock_clip,
            vae=mock_vae,
            detail_positive_prompt="sharp",
            detail_negative_prompt="blurry",
            target_score=9.9,
            max_iterations=1,
            target_detail_resolution=96,
            lock_color_and_lighting=False,
            bboxes=boxes,
        )
        self.assertAlmostEqual(healed[0, 64, 64, :].mean().item(), 0.8, places=4)

    def test_h18_and_m21_grayscale_and_tile_outer_border_weights(self):
        # 1-channel grayscale in contour refiner
        gray = torch.zeros((1, 64, 64, 1), dtype=torch.float32)
        gray[:, 16:48, 16:48, :] = 0.8
        refiner = addon_nodes.ZiggartContourMaskRefiner()
        comb, crop_m, preview, _ = refiner.refine_contours(image=gray, bboxes=[(8, 8, 56, 56)])
        self.assertEqual(comb.shape, (1, 64, 64))
        self.assertEqual(preview.shape, (1, 64, 64, 3))

        # Tile feather mask keeps outer canvas border at 1.0 and feathers interior edge
        m_tl = addon_nodes._create_tile_feather_mask(
            tw=64, th=64, feather_radius=16, tx0=0, ty0=0, tx1=64, ty1=64, canvas_w=128, canvas_h=128
        )
        self.assertEqual(m_tl[0, 0].item(), 1.0)  # outer corner stays 1.0
        self.assertLess(m_tl[32, 63].item(), 0.2)  # interior right edge tapers

        # SmartTileUpscaler with 1-channel grayscale mixed active/skipped frames
        upscaler = addon_nodes.ZiggartSmartTileUpscaler()
        mock_model = mock.MagicMock()
        mock_clip = mock.MagicMock()
        mock_clip.tokenize.return_value = ["tok"]
        mock_clip.encode_from_tokens.return_value = (torch.zeros((1, 8, 64)), torch.zeros((1, 64)))
        mock_vae = mock.MagicMock()
        mock_vae.encode.side_effect = lambda px: torch.zeros((px.shape[0], 16, px.shape[1] // 8, px.shape[2] // 8))
        mock_vae.decode.side_effect = lambda sm: torch.ones((sm.shape[0], sm.shape[2] * 8, sm.shape[3] * 8, 3)) * 0.5
        gray_batch = torch.zeros((2, 64, 64, 1), dtype=torch.float32)
        up_out, tiles_out, _ = upscaler.upscale(
            image=gray_batch,
            model=mock_model,
            clip=mock_clip,
            vae=mock_vae,
            upscale_by=2.0,
            tile_size=128,
            tile_overlap=16,
            enable_vlm_tile_prompts=False,
            base_positive_prompt="sharp",
            negative_prompt="blurry",
            steps=4,
            cfg=1.5,
            denoise=0.3,
            sampler_name="euler",
            scheduler="simple",
            seed=1,
            free_vram_after=False,
            only_frame_indices="1",
        )
        self.assertEqual(up_out.shape, (2, 128, 128, 3))
        self.assertEqual(tiles_out.shape[-1], 3)

    def test_h19_empty_batch_and_inpaint_prompter_mask_guards(self):
        empty_img = torch.zeros((0, 64, 64, 3), dtype=torch.float32)
        crop_node = addon_nodes.ZiggartCropByBBox()
        c_img, c_mask, _ = crop_node.crop(image=empty_img)
        self.assertEqual(c_img.shape[0], 0)
        self.assertEqual(c_mask.shape[0], 0)

        refiner = addon_nodes.ZiggartContourMaskRefiner()
        r_comb, r_crops, r_prev, r_boxes = refiner.refine_contours(image=empty_img)
        self.assertEqual(r_comb.shape[0], 0)
        self.assertEqual(r_crops.shape[0], 0)
        self.assertEqual(r_prev.shape[0], 0)
        self.assertEqual(r_boxes, [])

        prompter = addon_nodes.ZiggartVLMInpaintPrompter()
        pos, neg, prev, b_json = prompter.generate_inpaint_prompt(
            image=empty_img,
            mask=torch.zeros((0, 64, 64), dtype=torch.float32),
            model="m.gguf",
            mmproj="p.gguf",
            edit_instruction="add hat",
        )
        self.assertEqual(pos, "")
        self.assertEqual(prev.shape[0], 0)
        self.assertEqual(b_json, "[]")

        # Empty mask + non-empty image + integer mask resizing via .float()
        class FakeMgr:
            def load(self, *a, **kw):
                pass

            def chat(self, *a, **kw):
                return "hat"

            def unload(self):
                pass

        with mock.patch.object(addon_nodes, "_resolve_gguf", return_value="dummy.gguf"), \
            mock.patch.object(addon_nodes, "MODEL_MANAGER", FakeMgr()):
            pos2, _, prev2, _ = prompter.generate_inpaint_prompt(
                image=torch.ones((1, 64, 64, 3), dtype=torch.float32),
                mask=torch.zeros((0, 64, 64), dtype=torch.float32),
                model="m.gguf",
                mmproj="p.gguf",
                edit_instruction="add hat",
            )
            self.assertEqual(pos2, "hat")
            self.assertEqual(prev2.shape, (1, 64, 64, 3))

            int_mask = torch.ones((1, 32, 32), dtype=torch.uint8)
            pos3, _, _, _ = prompter.generate_inpaint_prompt(
                image=torch.ones((1, 64, 64, 3), dtype=torch.float32),
                mask=int_mask,
                model="m.gguf",
                mmproj="p.gguf",
                edit_instruction="add hat",
            )
            self.assertEqual(pos3, "hat")

    def test_m20_critic_handles_none_strings_and_non_numeric_boxes(self):
        class FakeMgr:
            def load(self, *a, **kw):
                pass

            def chat(self, *a, **kw):
                return json.dumps(
                    {
                        "items": [
                            {
                                "index": 0,
                                "score": 4,
                                "issues": None,
                                "fix_prompt": None,
                                "boxes": [[10, 10, 100, 100]],
                            },
                            {
                                "index": 1,
                                "score": 8,
                                "issues": None,
                                "fix_prompt": None,
                                "boxes": [[None, "bad", 200, 300]],
                            },
                        ]
                    }
                )

            def unload(self):
                pass

        critic = addon_nodes.ZiggartVLMImageCritic()
        img = torch.ones((2, 64, 64, 3), dtype=torch.float32)
        with mock.patch.object(addon_nodes, "_resolve_gguf", return_value="dummy.gguf"), \
            mock.patch.object(addon_nodes, "MODEL_MANAGER", FakeMgr()):
            _, _, _, fix_prompt, report_json, _ = critic.critique(
                image=img,
                model="m.gguf",
                mmproj="p.gguf",
                inspection_focus="all_defects",
                crop_factor=1.5,
                max_detections=4,
                feather_mask=8,
                free_vram_after=True,
                batch_mode="contact_sheet_single_pass",
            )
        report = json.loads(report_json)
        self.assertNotEqual(report["frames"][0]["issues"], "None")
        self.assertNotEqual(fix_prompt, "None")

    def test_m21_self_heal_does_not_unload_when_vlm_unconfigured_and_normalizes_1px_contour_mask(self):
        node = addon_nodes.ZiggartClosedLoopSelfHealingDetailer()
        mock_model = mock.MagicMock()
        mock_clip = mock.MagicMock()
        mock_clip.tokenize.return_value = ["tok"]
        mock_clip.encode_from_tokens.return_value = (torch.zeros((1, 8, 64)), torch.zeros((1, 64)))
        mock_vae = mock.MagicMock()
        mock_vae.encode.side_effect = lambda pixels: torch.zeros(
            (pixels.shape[0], 16, pixels.shape[1] // 8, pixels.shape[2] // 8)
        )
        mock_vae.decode.side_effect = lambda samples: torch.ones(
            (samples.shape[0], samples.shape[2] * 8, samples.shape[3] * 8, 3)
        )

        img = torch.full((1, 64, 64, 3), 0.5, dtype=torch.float32)
        # 3D contour_mask with height=1 (bare .squeeze() would collapse to 1D!)
        one_px_mask = torch.ones((1, 1, 32), dtype=torch.float32)
        with mock.patch.object(addon_nodes.MODEL_MANAGER, "is_loaded", return_value=True), \
            mock.patch.object(addon_nodes.MODEL_MANAGER, "unload") as mock_unload:
            healed, _, _, _, _ = node.self_heal(
                image=img,
                model=mock_model,
                clip=mock_clip,
                vae=mock_vae,
                detail_positive_prompt="sharp",
                detail_negative_prompt="blurry",
                target_score=9.5,
                max_iterations=1,
                vlm_config=None,
                bboxes=[
                    {
                        "frame_index": 0,
                        "box": (8, 8, 40, 40),
                        "padded_crop": (8, 8, 40, 40),
                        "contour_mask": one_px_mask,
                    }
                ],
            )
        mock_unload.assert_not_called()
        self.assertEqual(healed.shape, (1, 64, 64, 3))


if __name__ == "__main__":
    unittest.main()
