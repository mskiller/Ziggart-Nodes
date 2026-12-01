# Changelog

All notable changes to **Ziggart Nodes for ComfyUI** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.11.1] - 2026-12-01

### Fixed
- **Cross-Manager VRAM Eviction & `uses_local_vram`**: Registered `THREED_MANAGER.unload` with `embedded_model.register_vram_evictor("3d", ...)` and added `release_ziggart_vram(exclude="3d")` calls before 3D pipeline loads so VLM/Detailer and 3D models never collide in VRAM, while remote/API VLM loaders (`uses_local_vram`) skip unnecessary local ComfyUI checkpoint eviction.
- **`ZiggartVRMPoseAndMocapStudio.IS_CHANGED`**: Return `None` outside `"Live Webcam"` and `"FlowHMR"` modes so ComfyUI hashes all pose, camera, expression, and VRM inputs normally.
- **VRM Spring-Bone Export/Reload Round-Trip**: Export `ziggart_spring_chains` into `gltf["extras"]["ziggart_spring_chains"]` and fall back to parsing `VRMC_springBone` / `VRM.secondaryAnimation` on load when `extras["ziggart_spring_chains"]` is absent.
- **`ZiggartAvatarFunFX.apply_fun_fx` Hair Preservation**: Preserve existing `hair_vertex_start`, `hair_vertex_count`, and `spring_chains` when adding or updating avatar accessories.
- **Direct3D-V3 `hunyuan3d_paint` Format & CPU Guard**: Check `output_format != "glb"` and fall back to `"transfer_from_coarse"` with a warning *before* loading `Hunyuan3DPaintPipeline`; guard `torch.autocast("cuda", ...)` / `torch.amp.autocast("cuda", ...)` behind `torch.cuda.is_available()` with `contextlib.nullcontext()` fallback.
- **Structured Output (`json_schema` via `prompt_bundle`) & `v1.11.0` Widget Compatibility**: Preserved 100% widget-order compatibility with `v1.11.0` ComfyUI workflows (`verbose_cli` stays the final optional widget on `ZiggartGGUFVisionPrompt`, so saved workflow `widgets_values` remain unaffected). Optional `json_schema` (dict or JSON string) is supported through `prompt_bundle` (forcing `enable_thinking=False` and forwarding `response_format`); a dedicated UI widget is deferred to `v1.12.0`.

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
