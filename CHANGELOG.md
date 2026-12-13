# Changelog

All notable changes to **Ziggart Nodes for ComfyUI** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security
- **Path, Remote Execution, and Route Hardening (`nodes.py`, `embedded_model.py`, `wildcard_nodes.py`, `vlm_prompt_templates.py`, `avatar_nodes.py`, `mocap_nodes.py`, `three_d_nodes.py`, `direct3d_v3_backend.py`, `ziggart/studio_nodes.py`)**:
  - Delegated `_is_remote_http_request` to `not is_loopback_request(request)`, skipped `os.path.expandvars`/`expanduser` on remote requests to avoid leaking expanded host paths in HTTP 403 responses, and guarded `GET /ziggart/vlm_prompt_templates` with `require_local_or_token`.
  - Stopped inserting Hugging Face weight cache directories into `sys.path[0]` or executing scripts from untrusted weight caches in `avatar_nodes.py`, sanitized `subfolder`/`vendor_dir` with `.resolve().is_relative_to(...)`, isolated `custom_repo_id` caches, and prevented failed/partial manifests from promoting into `"status": "ready"`.
  - Validated & URL-encoded `release_tag`, enforced GitHub HTTPS hosts on `asset_url`, and logged warnings when release SHA-256 digests are absent in `download_official_llama_server`.
  - Serialized `DiffusionPipeline.from_pretrained` scoped patching under `_DIFFUSERS_PATCH_LOCK` and added `ZIGGART_TRUST_REMOTE_CODE` opt-out (`0`/`false`/`no`) across diffusers/transformers loaders; enforced `_is_allowed_wildcard_dir()` and traversal/null-byte checks on wildcard & recipe output paths.
  - Bounded `/ziggart/avatar/sync_capture` request reads to 64 KB chunks up to the 4 MB limit and returned HTTP 400 on `json.JSONDecodeError` before HTTP 413 handling.

### Fixed
- **Example Workflow Schemas & CI Guard (`example_workflows/*.json`, `tests/test_example_workflows_schema.py`)**:
  - Fixed input pin `"hair_image"` -> `"image"` on `ZiggartHairDeckGenerator` in Workflow 14 and removed duplicate/spurious widget entries on `ZiggartVisionPromptTxtSaver` (Workflow 15) and `ZiggartGGUFVisionPromptChatGate` (Workflows 17 & 20); added automated schema validation across all 25 example workflows.
- **Wildcards, Krea2 Compiler & Vision Nodes (`wildcard_nodes.py`, `krea2_compiler.py`, `nodes.py`, `embedded_model.py`, `ziggart/api/vlm_routes.py`)**:
  - Guarded `comfy_nodes` attribute checks (`CLIPTextEncode`/`LoraLoader`), concatenated all `BREAK` segments in the encoder fallback path, added case-insensitive LoRA matching + unmatched tag warnings, capped self-referential `{...}` choice-block loops, purged stale YAML offsets & verified mtimes on re-index, made `search_wildcards` search all wildcard sources beyond the 3,000-entry dropdown cap, added lock-protected index snapshot helpers and disk-cache locking, and bounded `_WILDCARD_INDEX_CACHE`.
  - Fixed `ZiggartRegionalConditioningComposer` early-step global conditioning and `bg_strength` floor branch, `ZiggartAnatomyCharacterCreator` occlusion/SFW filtering, `ZiggartCharacterUnitBuilder` strict SFW filtering, `ZiggartWildcardRecipeSaver` device/dtype alignment & zero-batch guard, and `analyze_outfit_occlusion("")` returning `is_nude=False`.
  - Advanced `_trim_messages_to_budget` past initial assistant messages, sanitized bare stems & Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM*`, `LPT*`) in `ZiggartVisionPromptTxtSaver`, hardened empty batches/partial `mmproj` overrides/`int(raw_idx)` HTTP 400/bypass prompts, added thread-local per-call stats tracking in `embedded_model.py`, and clamped sampling parameters + caught `ConnectionError` in SSE streaming in `vlm_routes.py`.
- **Attention, Detailer, Addon, Studio, BEN & SVG (`attention_nodes.py`, `detailer_nodes.py`, `ziggart/core/detailer_core.py`, `addon_nodes.py`, `ziggart/studio_nodes.py`, `ben_backend.py`, `svg_nodes.py`, `unlimited_svg_backend.py`)**:
  - Updated `_attention_flash_impl` and `_attention_xformers_impl` to use `_to_b_h_n_d` and `_expand_kv_for_gqa` for GQA models, fixed 4D `[B, H, W, C]` coordinate scaling in `detect_objects_with_vlm`, and aligned crop device/dtype in `standardize_and_batch_crops`.
  - Fixed 2D `custom_crop_masks` stitching, capped `_compute_tile_grid` overlap stride, guarded empty batches in `_normalize_mask_4d`/`_align_rgb_to_target`/`simplify_image_colors`/`apply_white_mask`/`ZiggartFastImageToSVG`, clamped `match_color_and_frequency_tensor` denominator to `1e-6`, generated multi-frame fallback bboxes, fixed zero-detection `vlm_grounding_only` & `bfloat16` DNA extraction, enforced `model.norm.weight` validation in Unlimited-SVG, used UUID temp filenames in `ben_backend.py`, and replaced runtime `assert` statements with explicit `ValueError`/`RuntimeError` checks.
- **3D, Avatar, Mocap & Frontend Web UI (`three_d_nodes.py`, `direct3d_v3_backend.py`, `avatar_nodes.py`, `mocap_nodes.py`, `web/*.js`)**:
  - Preserved alpha for `ZiggartIdolPreprocess` `background_color="transparent"`, made Idol weight copy atomic, bounded `_pure_torch_rasterize_uv` with `_iter_area_bounded_chunks`, validated non-empty geometry across exporters/generators, freed `BackgroundRemover` in `finally:` and cleared `_NVDIFFRAST_CTX_CACHE` on unload, prevented boundary wrap-around in `sparse_dc_infer`, masked 64-bit seeds, restored `cudavoxelize`/`fillhole_cpp` shims cleanly, and enforced `local_files_only` when `auto_download_weights=False`.
  - Centered `normalize_scale=False` auto-rig bones around mesh bounds, subtracted `root_offset` from hair spring lag & avoided duplicate spring-chain matrices, guarded VRM colliderGroups/0-vert morphs/`_read_acc` bounds, composed glTF animation rotations with bind pose (`R_bind @ R`), padded 2-ch preview images to RGB, and added comprehensive P0–P3 regression tests in `tests/test_p0_p3_bugfix_regressions.py`.
  - Hardened `web/ziggart_avatar_studio.js`, `web/ziggart_wildcards.js`, and `web/ziggart_vision_chat.js` (drag pointer/window cleanup listeners, `Number.MAX_SAFE_INTEGER` numeric seed clamping, modal detached button ref cleanup, non-blocking UI status instead of `alert()`, hierarchical FK, `pointercancel`, cross-origin popup `try/catch`, and `webcam_pose_json` hydration).

### Added
- **Zero-Install Portable Magnitude SSD-Tiered MoE Suite (`magnitude_backend.py`, `magnitude_nodes.py`, `embedded_model.py`, `vlm_prompt_templates.py`, `example_workflows/26_Magnitude_SSD_MoE_Chat_and_Vision.json`)**:
  - **`ZiggartMagnitudeMoELoader`** (`Ziggart/LLM`): Zero-install portable Magnitude MoE loader (`backend="magnitude"`) that automatically downloads, SHA-256 verifies, and extracts Magnitude's official `magnitude-cli-only` release into gitignored `bin/magnitude/` (no system installer, PATH, or registry modifications), configures portable NVMe SSD weight storage (`ssd_models_dir`, defaulting to `<ComfyUI>/models/magnitude`) plus local GGUF + `mmproj` folder discovery, manages `magnitude serve` lifecycle & auto-pulls missing catalog/HF models with a 4 GiB disk-space guard, coordinates ComfyUI VRAM eviction and `unload_mode` (`stop_model` / `stop_server` / `keep_warm`), and outputs a drop-in `GGUF_VL_MODEL` compatible with all existing Ziggart Vision, Chat Gate, Captioner, Critic, and Detailer nodes.
  - **`ZiggartMagnitudeChatVision`** (`Ziggart/LLM`): Streamlined standalone Chat & Vision node supporting pure text chat or multimodal vision (up to 4 image frames), `<think>` / Gemma `<|channel>thought` reasoning separation, multi-turn `conversation_id` memory + `reset_history`, `prompt_bundle` integration from `ZiggartGGUFVisionPromptTemplates`, and guaranteed `finally:` VRAM unloading.
  - **`GET /ziggart/magnitude/models` & `POST /ziggart/magnitude/scan_folder` (`web/ziggart_magnitude.js`)**: Localhost/token-gated runtime status, live served-model discovery, and interactive **`🔍 Scan Folder for Local Models`** button + **`📂 Pick Local Model`** dropdown on `ZiggartMagnitudeMoELoader` (grouping split GGUF shards, pairing sibling `mmproj` projectors, and registering local folders automatically via `magnitude models folders add`).
  - **`ZiggartGGUFVisionPromptTemplates` (`vlm_prompt_templates.py`)**: Expanded from 20 to **25 templates**, adding Thinking & Non-Thinking Krea 2 presets for `Qwen3.8-Flash-Next (180B-A6B)`, `Nemotron-3.5-Super-VL (120B-A12B)`, `GLM-5.3-Flash (321B-A18B)`, `Inkling-2-Small`, and `DeepSeek-V4.1-Flash (Text-Only MoE)`.
  - Upstream attribution added for **Magnitude AI Inc.** (`magnitudedev/magnitude`, Apache-2.0).
- **BEN / BEN2 / BEN3 Background Removal (`ben_nodes.py`, `ben_backend.py`, `ziggart/studio_nodes.py`, `example_workflows/25_BEN_Background_Removal.json`)**:
  - **`ZiggartBENRemoveBackground`** (`Ziggart/Detector`): Pure-PyTorch implementation supporting **PramaLLC BEN** (Apache-2.0), **BEN2** (MIT), and **BEN3** (MIT, DINOv3 multi-hypothesis segmentation with `ben3_hypothesis` selector), automatic checkpoint downloads into `ComfyUI/models/rembg/`, chunked batching (`batch_size`), GPU two-stage blur-fusion foreground color refinement (`refine_foreground`), edge defringing, morphological erode/feather, `mask_threshold`, `invert_mask`, RGBA/solid/chroma compositing, and `aux_ben` VRAM eviction integration.
  - **`ZiggartAlphaMatteAndCutout`**: Added `"ben_gpu"` backend option (and automatic cached BEN fallback when BiRefNet is not cached) without breaking existing workflow widget layouts.
  - Upstream attribution & licenses added for **Prama LLC / BackgroundErase** (`PramaLLC/BEN`, `PramaLLC/BEN2`, `PramaLLC/BEN3`) and **Meta AI** (DINOv3).
- **Unlimited-SVG Image-to-SVG Vectorization Suite (`svg_nodes.py`, `unlimited_svg_backend.py`, `web/ziggart_svg_preview.js`, `example_workflows/24_Unlimited_SVG_Image_to_Vector.json`)**:
  - **`ZiggartUnlimitedSVGLoader`** (`Ziggart/Vector`): Loads `jtydhr88/Unlimited-SVG-ComfyUI`'s single-file `unlimited_svg.safetensors` as a standard ComfyUI `CLIP` with optional HuggingFace Hub auto-download into `ComfyUI/models/text_encoders/` and zero extra Python dependencies.
  - **`ZiggartImageToSVG`** (`Ziggart/Vector`): Converts `IMAGE` (with optional `MASK` + `invert_mask` for `Load Image` or `ZiggartAlphaMatteAndCutout`) into native `SVG`, `svg_code`, and `stats_json` with Diagram/Illustration/Photo sampling presets, `ziggart/core/vram.py` + `MODEL_MANAGER` VRAM eviction, throttled live token streaming, `viewBox` aspect restoration, and hardened XML truncation recovery.
  - **`ZiggartSVGSaverAndPreview`** (`Ziggart/Vector`): Saves `.svg` files to ComfyUI's output directory with path-traversal confinement, records artifact manifests, and renders a sandboxed browser-native SVG preview (`<img src="data:image/svg+xml;base64,...">`) with background toggle, Copy SVG, and Download buttons (no Cairo/resvg required).
  - Upstream attribution & MIT citations added for **Baidu ERNIE Multimodal Team** (`baidu/Unlimited-SVG`) and **Terry Jia (`jtydhr88`)** (`jtydhr88/ComfyUI-UnlimitedSVG` & `jtydhr88/Unlimited-SVG-ComfyUI`).

## [1.15.1] - 2026-12-03

### Security
- **HTTP Auth & Route Confinement (`ziggart/core/http_auth.py`, `ziggart/api/vlm_routes.py`, `nodes.py`, `avatar_nodes.py`, `wildcard_nodes.py`)**:
  - Made `Forwarded` header parsing fail-closed (requiring valid loopback `for=` directives per comma-separated element) and added HTTP `Host` header validation in `is_valid_local_origin` to block DNS rebinding on local `GET` endpoints.
  - Restricted `POST /ziggart/v1/chat/completions` `model`/`mmproj` inputs to registered `llm_gguf` names (eliminating environment-variable expansion disclosure and arbitrary path probing) and enforced `require_local_or_token` on `POST /ziggart/folder_queue/scan`.
  - Blocked symlink escapes in `scan_image_folder`, tightened `..` traversal and host-path allowlist checks in `_resolve_sidecar_txt_path` / `_resolve_output_folder`, switched `_is_path_within_dir` to `os.path.realpath`, added IPv4-mapped IPv6 + redirect validation in `_validate_openai_base_url`, and bounded chunked body streaming + fail-closed fallback auth on `/ziggart/avatar/sync_capture`.

### Fixed
- **Direct3D-V3 & 3D Pipeline (`direct3d_v3_backend.py`, `three_d_nodes.py`)**:
  - Fixed `int32` index overflow in `_voxelize_sat_kernel` (`tl.int64` indexing + `faces[:num_triangles]` slicing at `dim=1536`), wrapped DINOv3 ViT-H+ encoding in `encoder.eval()` + `torch.inference_mode()` with per-stage conditioning eviction, and guarded `sample_x0_advanced` against import-time `torch is None`.
  - Implemented true multi-plane edge-crossing QEF in `sparse_dc_infer`, passed adaptive `scale` to `compute_patch_normals`, matched `int8`/`fp16` safetensors metadata in `find_existing_direct3d_v3_dir`, guarded `meta`/integer buffers in `load_direct3d_v3_denoiser`, and added triangle subdivision in `voxelize_mesh_pure_torch`.
  - Blurred `color_grid` alongside `density` in `_extract_surface_from_gaussian_grid`, built `ZiggartIdolPreprocess` foreground masks on a dedicated `"L"` canvas, culled behind-camera vertices (`w <= 1e-6`) in `_pure_torch_custom_rasterize`, rotated normals/quaternions for `invert_y`, bounded GPU rasterizer chunks by pixel area + cached `RasterizeCudaContext`, and replaced `Scene.dump(concatenate=True)` with `to_geometry()`.
- **VLM Runtime, Vision Nodes & Attention (`embedded_model.py`, `nodes.py`, `attention_nodes.py`)**:
  - Added dedicated `_stderr_lock` + thread join for `_server_stderr_tail`, raised `n_batch >= n_ubatch` for Gemma 4, added atomic refcounted `run_chat`/`run_chat_stream` coordination for concurrent VLM HTTP requests, converted `Llama(**kwargs)` retry to a bounded multi-kwarg loop, and fixed Linux `.so` symlink/chmod extraction.
  - Fixed `ZiggartAttentionSelector` `global_override` to delegate to per-model `transformer_options` overrides and restore cleanly across instances, added GQA (`enable_gqa` / K/V expansion) support, expanded xFormers bias masks to `(B, H, Q, K)`, and fixed `transformer_options=None` + `sdpa_cudnn` legacy fallback.
  - Enabled `enable_thinking=True` in `ZiggartGGUFVisionPromptReviser`, preserved `strip_vlm_boilerplate` when `flatten_to_single_line=False` in `ZiggartBatchFolderVisionCaptioner`, fixed multiline block duplicate matching in `ZiggartVisionPromptTxtSaver`, and kept specialist passes schema-free in `GGUFVisionPrompt`.
- **Addon, Detailer & Studio Nodes (`addon_nodes.py`, `detailer_nodes.py`, `ziggart/studio_nodes.py`, `ziggart/core/*`)**:
  - Fixed `match_color_and_frequency_tensor` resolution/device/grayscale/unmasked-`style_ref` handling, switched `_gaussian_blur_nhwc` to `"replicate"` padding on small crops, sanitized/clamped `bboxes_json` & `frame_index`, fixed overlapping region blending in `ZiggartClosedLoopSelfHealingDetailer`, feathered only interior tile edges in `ZiggartSmartTileUpscaler`, and guarded 1-channel/empty batches across detailers.
  - Added subsampled `torch.quantile` (>16.7M px safety), CUDA/CPU device alignment, 2D/4D mask normalization, `Conv2d(padding="same")` support, canonical BiRefNet cache keys, VLM-only `_DNA_CACHE` writes, 3D ref normalization, and ComfyUI list-wrapped `"ui.metrics"` + `prompt_id` manifest fallback.
- **Wildcards, Krea2 Compiler & VLM Templates (`wildcard_nodes.py`, `krea2_compiler.py`, `vlm_prompt_templates.py`)**:
  - Fixed `custom_wildcards_dir` index wiping in `resolve_key_options` and isolated per-`extra_dir` indexes, fixed LoRA `/` boundary matching + `select_to_add_lora` deduplication + `<lora:name::clip_w>` parsing, fixed `_ziggart_on_prompt_handler` linked inputs & 64-bit string seeds, expanded context character wildcards, fixed YAML byte-offset indexer quoted keys/`active_indent`, fixed `mode="fixed"`, `ZiggartPromptTokenInspectorAndCompressor`, `ZiggartCanonicalThemeResolver`, and `ZiggartRegionalConditioningComposer`.
  - Fixed `load_universe_bundle` per-branch outfit pairing + missing pools + O(1) dedup, refined `"nude"`-colored garment vs unclothed occlusion heuristics + multi-zone anatomy filtering, and enabled headless/API preset auto-application in `ZiggartGGUFVisionPromptTemplates`.
- **Avatar, Mocap & Web UI (`avatar_nodes.py`, `mocap_nodes.py`, `web/*.js`)**:
  - Preserved non-identity bind rotations/scales and `M_world @ IBM == I` consistency, added topological FK evaluation, persisted hair vertex ranges + deduplicated SpringBone joints across VRM round-trips, fixed `ZiggartFlowHMRModelLoader` `custom_repo_id` caching, webcam capture FPS/pacing, and GLB NumPy `root_translations`.
  - Fixed Vision Chat subgraph node IDs, token-mismatch re-hydration, serialized action queue + monotonic `state_rev`, capture-phase `Escape`, Avatar Studio webcam/`AudioContext`/recording lifecycle cleanup + DOM viewport updates, Folder Queue `seed=0` + scan cancellation/403 display, and exact subgraph `findNodeByAnyId` routing.

### Changed
- **Packaging & Capabilities (`pyproject.toml`, `ziggart/api/vlm_routes.py`)**: Added `[build-system]` and explicit `[tool.setuptools]` flat-layout package/module configuration so `pip install -e ".[3d]"` works cleanly, and sourced `/ziggart/capabilities` version dynamically from `pyproject.toml`.

## [1.15.0] - 2026-12-03

### Added
- **Batch Quality Loops (`addon_nodes.py`, Workflow `23`)**:
  - **`ZiggartVLMImageCritic`**: Appended `score_threshold` and `batch_mode` (`single_session_per_image` | `contact_sheet_single_pass`, scoring up to 9 frames per numbered 3×3 contact sheet in 1 VLM call) and enriched `critique_report` with `per_frame_scores`, `passing_frame_indices`, `failing_frame_indices`, and per-frame `passed` gates.
  - **`ZiggartClosedLoopSelfHealingDetailer`**: Appended `batch_skip_passing` and socket-only `critic_report_json` to skip passing frames cleanly with `"status": "skipped_passed_critic"` and heal only defective frames in 1 Krea2 pass.
  - **`ZiggartSmartTileUpscaler`**: Appended `only_frame_indices` (CSV indices or `ZiggartVLMImageCritic` `critique_report` JSON) so only selected/failing frames undergo Krea2 tile diffusion while passing RGBA/RGB frames keep crisp alpha-aware bicubic upscaling.
- **Nodes 2.0 Web UI Hardening (`web/*.js`)**:
  - Updated `ZiggartSpatialLayoutDesigner`, `ZiggartGGUFVisionPromptChatGate`, `ZiggartVRMPoseAndMocapStudio`, and `ZiggartGGUFVisionPromptTemplates` to use ComfyUI theme CSS variables dynamically, set `serialize = false` on all action buttons and DOM/canvas widgets, add `addDOMWidget` canvas fallback when `addCustomWidget` is absent, and dispatch DOM `input`/`change` events on all widget syncs.

## [1.14.0] - 2026-12-03

### Added & Fixed
- **GPU 3D Splat Fallback & Camera JSON Output (`three_d_nodes.py`)**:
  - `ZiggartIdolImageToGaussian` now emits `camera_json` as a 5th `STRING` output (and guarantees `ensure_all_idol_models_cached()` reuse without spurious 2.5 GB re-downloads).
  - Added vectorized GPU `_render_gaussians_gpu` projected-splat depth/alpha compositor fallback alongside `gsplat` and `nvdiffrast`/deterministic CUDA `scatter_reduce("amin")`.
- **Typed Upstream Path Wiring & Production VRM 1.0 (`three_d_nodes.py`, `avatar_nodes.py`, `mocap_nodes.py`)**:
  - Added socket-only (`forceInput: True`) `mesh_path` on `ZiggartAutoRigger`, `rigged_glb_path`/`hair_glb_path` on `ZiggartVRMAssembler`, and `vrm_path` on `Ziggart3DTurntableRenderer` (supporting unified `load_mesh_file` across `.glb`/`.obj`/`.ply`/`.vrm`).
  - Enhanced `_try_neural_auto_rig` for cached `Make-It-Animatable` / `UniRig` Python packages and vendor CLI scripts while exposing `"fast_geometric_fallback"` explicitly alongside `"auto (MIA / Geometric)"`.

## [1.13.0] - 2026-12-03

### Changed & Added
- **Modular `ziggart/core/` Decomposition**: Extracted `ziggart/core/imaging.py` (`ensure_rgb_tensor`, `safe_interpolate_nhwc`, `create_feathered_mask`, `compute_scaled_feather`, `defringe_rgb_with_alpha`, `morphological_alpha_adjust`, GPU separable `bilateral_smooth_depth`), `ziggart/core/bbox.py`, `ziggart/core/vlm_config.py`, `ziggart/core/clip_utils.py` (with native ComfyUI `ReferenceLatent` node auto-detection), and `ziggart/core/detailer_core.py`, while preserving 100% backwards-compatible facade exports in `detailer_nodes.py` and `ziggart/core/detailer_utils.py`.
- **Studio Node Upgrades (`ziggart/studio_nodes.py`)**: Added `"depth_pro"` (`apple/DepthPro-hf`) backend support and bilateral edge-preserving depth smoothing in `ZiggartDepthNormalPBRMaps`, single-file `.safetensors` cache resolution in `ZiggartAlphaMatteAndCutout`, single-session VLM batch loading in `ZiggartSemanticFoilAndFinishPlates`, and native `ReferenceLatent` auto-detection in `ZiggartKrea2ReferenceLock`.

## [1.12.0] - 2026-12-03

### Added
- **Direct OpenAI-Compatible VLM HTTP/SSE & Discovery Layer (`ziggart/api/vlm_routes.py`)**:
  - `POST /ziggart/v1/chat/completions`: Direct OpenAI-compatible chat & multimodal vision endpoint backed by `MODEL_MANAGER` with grammar-enforced `response_format` (`json_schema` / `json_object`), SSE token streaming (`stream: true`), `keep_alive_seconds` idle unload timer (eliminating `EmptyImage(64×64)` + `SaveText` graph hacks and repeated cold GGUF reloads), and automatic ComfyUI VRAM coordination.
  - `POST /ziggart/vlm/unload` & `GET /ziggart/vlm/status`: Explicit VRAM release and live backend/timer status.
  - `GET /ziggart/capabilities`: Single-call discovery of all 71 Ziggart nodes, GGUF/mmproj files, attention backends, 3D/Avatar model cache roots, and GPU VRAM telemetry/tier.
  - `GET /ziggart/artifacts/recent` & `GET /ziggart/artifacts/by_prompt/{prompt_id}` + WebSocket `ziggart-artifact-manifest` (`ziggart/core/manifests.py`): Structured artifact/report tracking across VLM, Critic, Self-Healing, 3D, Avatar, Mocap, and Studio nodes (ending `mtime` disk globbing).
- **4 High-Leverage Studio Nodes (`ziggart/studio_nodes.py`, bringing total to 71 nodes)**:
  - **`ZiggartAlphaMatteAndCutout` (`Ziggart/Detector`)**: GPU `BiRefNet` segmentation (with fast GPU/PyTorch contour-saliency fallback), RGB edge-bleed color-decontamination defringing, morphological/feather adjustment, optional tight subject crop, and `rgba_image` + `rgb_defringed` + `alpha_mask` + `subject_bbox_json`.
  - **`ZiggartDepthNormalPBRMaps` (`Ziggart/3D`)**: Unified GPU baker for `depth_map` (`DepthAnythingV2` when cached or fast multi-scale GPU structure), tangent-space `normal_map`, `roughness_map`, `metallic_map`, `ao_map`, plus optional circular Conv2d `MODEL` cloning (`enable_seamless_tiling`) for tileable Krea2 textures.
  - **`ZiggartSemanticFoilAndFinishPlates` (`Ziggart/Detailer`)**: Registration-aligned `foil_mask`, `spot_uv_mask`, and `emboss_mask` plates combining optional `WeVisOne-VL` + `ZiggartContourMaskRefiner` grounding with GPU specular/chromaticity/edge-relief cues and coverage calibration.
  - **`ZiggartKrea2ReferenceLock` (`Ziggart/Krea2 Prompt Director`)**: Hybrid Multi-Layer Lock combining VAE `reference_latents` conditioning, SHA-256 cached VLM Visual DNA prompt anchoring, optional LoRA stacking, and a `ZIGGART_STYLE_REF` pipe into `ZiggartColorAndFrequencyMatcher`.
- **Direct `json_schema` Widget on `ZiggartGGUFVisionPrompt`** (appended after `verbose_cli`) & **`alpha_aware` RGBA Tiling on `ZiggartSmartTileUpscaler`**.
- **Tiered VRAM Residency (`ziggart/core/vram.py`)**: `ZIGGART_VRAM_POLICY` (`auto` / `low_8gb` / `balanced_16gb` / `keep_warm_24gb`) keeps lightweight auxiliary models (`BiRefNet`, `DepthAnythingV2`) warm on 16–24 GB+ GPUs while strictly evicting on 8 GB GPUs.
- **2 New Example Workflows (`21` & `22`) & CI/CD (`.github/workflows/ci.yml`)**: Full 71-node / 22-workflow validation, `tests/conftest.py`, and 3 side-by-side studio integration plans in `docs/integrations/`.

### Fixed & Improved
- **Phase-Batched `ZiggartClosedLoopSelfHealingDetailer`**: Restructured healing loops iteration-outer so all active crops run Krea2 diffusion together and batch-score in a single `MODEL_MANAGER.chat_batch` pass per round (`O(K)` VLM swaps instead of `2 × R × K`).
- **GPU 3D Renderer & Direct3D-V3 Windows Hardening**: Added vectorized CUDA triangle rasterizer (`nvdiffrast` / deterministic `scatter_reduce("amin")`) & alpha-composited Gaussian splats (`gsplat` / depth-sorted alpha), fixed CPU `point_radius` `1..4` without 9× double sorting, fixed `_pure_torch_custom_rasterize` CUDA Z-buffer race, wired `ZiggartIdolInputCamera` to accept `gsplat_data`, added `W8G32Linear` Triton JIT exception fallback, vectorized Windows SDPA varlen shims, and scoped `flash_attn` shims (`scoped_direct3d_v3_shims`).
- **Production VRM 1.0 & Mocap Math**: Fixed `export_vrm_avatar_file` to separate VRM `1.0` vs `0.x` exports cleanly, routed custom morphs to `expressions.custom`, genuinely skinned HairDeck SpringBone joints into `skins[0]["joints"]` + colliders, upgraded `render_avatar_multipass` (solid-face metric depth, camera-space normals, canonical COCO-18 OpenPose), wired `_try_neural_auto_rig` for cached `Make-It-Animatable` / `UniRig`, replaced Euler EMA with quaternion SLERP, and wrote real glTF `animations` clips in `ZiggartAvatarMocapDrive`.
- **Detailers, Wildcards & Web UI Hygiene**: Unified `ziggart/core/detailer_utils.py` (fixing `feather_mask`, grayscale, and `batch_size == 0` drift), removed erroneous post-harmonize `release_comfy_vram()` in `ZiggartWildcardVLMEnhancer`, preserved escaped `\{`/`\}` in wildcards, fixed `prior_w` weighting in `ZiggartRegionalConditioningComposer`, fixed `ZiggartSmartTileUpscaler` redundant negative CLIP encode, scoped `ziggart-node-feedback` in `web/ziggart_wildcards.js`, debounced `web/ziggart_folder_queue.js`, and added ComfyUI theme variables to `web/ziggart_vision_chat.js`.

### Security
- **P0 Vision Chat Token Leak Fix & Route Auth (`ziggart/core/http_auth.py`)**: Redacted `session_token` from failed auth payloads (`include_token=False`), guarded `/ziggart/v1/*`, `/ziggart/vlm/*`, `/ziggart/capabilities`, `/ziggart/artifacts/*`, `/ziggart/vision_chat/*`, `/ziggart/wildcards/*`, and `/ziggart/avatar/*` routes with `require_local_or_token` (loopback + Origin check or `ZIGGART_API_KEY`), and enforced `_assert_allowed_host_path` on sidecar TXT and dataset curator exports.

## [1.11.1] - 2026-12-01

### Fixed
- **Cross-Manager VRAM Eviction & `uses_local_vram`**: Registered `THREED_MANAGER.unload` with `embedded_model.register_vram_evictor("3d", ...)` and added `release_ziggart_vram(exclude="3d")` calls before 3D pipeline loads so VLM/Detailer and 3D models never collide in VRAM, while remote/API VLM loaders (`uses_local_vram`) skip unnecessary local ComfyUI checkpoint eviction.
- **`ZiggartVRMPoseAndMocapStudio.IS_CHANGED`**: Return `None` outside `"Live Webcam"` and `"FlowHMR"` modes so ComfyUI hashes all pose, camera, expression, and VRM inputs normally.
- **VRM Spring-Bone Export/Reload Round-Trip**: Export `ziggart_spring_chains` into `gltf["extras"]["ziggart_spring_chains"]` and fall back to parsing `VRMC_springBone` / `VRM.secondaryAnimation` on load when `extras["ziggart_spring_chains"]` is absent.
- **`ZiggartAvatarFunFX.apply_fun_fx` Hair Preservation**: Preserve existing `hair_vertex_start`, `hair_vertex_count`, and `spring_chains` when adding or updating avatar accessories.
- **Direct3D-V3 `hunyuan3d_paint` Format & CPU Guard**: Check `output_format != "glb"` and fall back to `"transfer_from_coarse"` with a warning *before* loading `Hunyuan3DPaintPipeline`; guard `torch.autocast("cuda", ...)` / `torch.amp.autocast("cuda", ...)` behind `torch.cuda.is_available()` with `contextlib.nullcontext()` fallback.
- **Structured Output (`json_schema` via `prompt_bundle`) & `v1.11.0` Widget Compatibility**: Preserved 100% widget-order compatibility with `v1.11.0` ComfyUI workflows (`verbose_cli` stays the final optional widget on `ZiggartGGUFVisionPrompt`, so saved workflow `widgets_values` remain unaffected). Optional `json_schema` (dict or JSON string) is supported through `prompt_bundle` (forcing `enable_thinking=False` and forwarding `response_format`); a dedicated UI widget is deferred to `v1.12.0`.
- **Text-Only `enable_thinking=False` Enforcement**: `EmbeddedModelManager._invoke_local_completion` now syncs `enable_thinking` and `extra_template_arguments["enable_thinking"]` onto `self._model.chat_handler` when `self._handler is None`, and `EmbeddedModelManager.load` with `backend="auto"` in text-only mode (`mmproj_path=""`) on thinking architectures (`qwen35`, `qwen3_5`, `qwen35moe`, `qwen3`, `qwen3moe`, `gemma4`) prefers managed `llama-server` (with fallback to `in_process_gguf`) when a binary or auto-download is available so `chat_template_kwargs` disables thinking reliably.

### Security
- **Opt-In Runtime `git clone` / `pip install`**: Gated all automatic runtime `git clone` and `pip install` calls across `avatar_nodes.py`, `three_d_nodes.py`, and `direct3d_v3_backend.py` behind `ZIGGART_ALLOW_RUNTIME_PIP=1` (disabled by default) with actionable manual install instructions when disabled.
- **Bounded `_STUDIO_LIVE_CAPTURE_CACHE`**: Enforced a 4 MB maximum payload limit on `/ziggart/avatar/sync_capture` and `store_live_studio_capture`, and bounded the session cache to 16 entries (evicting expired and oldest entries).
- **Scoped Environment & Diffusers Handling**: Removed the global `diffusers.DiffusionPipeline.from_pretrained` monkey-patch (passing `trust_remote_code=True` only at the direct `Hunyuan3DPaintPipeline.from_pretrained` call sites) and wrapped temporary `os.environ` mutations (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `SPAR3D_LOW_VRAM`, `ATTN_BACKEND`) in `try/finally` restoration context managers.
- **Path & Headless Environment Controls**: Documented `ZIGGART_ALLOWED_PATH_ROOTS`, `ZIGGART_ALLOW_EXTERNAL_PATHS`, `ZIGGART_ALLOW_RUNTIME_PIP`, and `ZIGGART_HEADLESS`.

### Changed
- **Transparent Procedural Engine Defaults**: Defaulted `auto_download_weights=False` on `ZiggartHairDeckGenerator`, `ZiggartAutoRigger`, and `ZiggartFlowHMRModelLoader`, and explicitly surfaced `"engine_used": "procedural_geometric"` (Avatar HairDeck / AutoRigger) and `"backend_used": "procedural_optical_baseline"` (FlowHMR extractor) in tooltips and output metadata.
- **Packaging (`v1.11.1`)**: Bumped version in `pyproject.toml` to `1.11.1`, expanded `[project.optional-dependencies] 3d` with `trimesh>=4.0.0`, `pygltflib>=1.16.0`, `omegaconf>=2.3.0`, `safetensors>=0.4.0`, and `scipy>=1.11.0`, and documented `pip install -e ".[3d]"` in `requirements.txt`.

## [1.11.0] - 2026-11-30

### Added
- **Direct3D-V3 High-Detail 3D Refinement**: Single-view (`ZiggartDirect3DV3Refine`) and 6-view (`ZiggartDirect3DV3RefineMultiview`) native SDF voxel refinement with INT8 Triton (`W8G32`), Sparse Dual Contouring (`sharp_edges`), and `APG`/`FDG`/`CFG` guidance.
- **GGUF Vision Prompt Templates & Interactive Review**: 19 editable VLM prompt templates (`ZiggartGGUFVisionPromptTemplates`) with 1-wire `prompt_bundle`, streaming multi-turn `ZiggartGGUFVisionPromptChatGate`, `ZiggartOpenAIVLMLoader`, and `ZiggartBatchFolderVisionCaptioner`.
- **3D Avatar, HairDeck & FlowHMR Mocap Suites**: Complete `.vrm`/`.glb` avatar assembly, HairDeck 3D hair cards & spring-bones, 25-bone humanoid auto-rigging, 20 facial BlendShapes, live webcam studio, and FlowHMR 3D motion capture + `.bvh`/`.npz`/`.json` export.
