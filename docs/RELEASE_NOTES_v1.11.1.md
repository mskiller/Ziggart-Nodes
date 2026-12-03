# Ziggart Nodes v1.11.1

Hardening, VRAM coordination, 3D/Avatar/Mocap reliability fixes, and packaging updates for ComfyUI.

## Highlights

- **Cross-Manager VRAM Coordination & `uses_local_vram`**:
  - `THREED_MANAGER` registers its `unload` evictor with `embedded_model.register_vram_evictor("3d", ...)` and calls `release_ziggart_vram(exclude="3d")` before loading 3D pipelines so VLM/Detailer and 3D models cleanly evict each other.
  - Remote OpenAI-compatible API VLM loaders respect `uses_local_vram` and avoid evicting local ComfyUI checkpoints unnecessarily.
- **Structured Output (`json_schema` via `prompt_bundle`) & `v1.11.0` Workflow Compatibility**:
  - `v1.11.1` preserves 100% widget-order compatibility with `v1.11.0` ComfyUI workflows (`verbose_cli` stays the last optional widget on `ZiggartGGUFVisionPrompt` so saved workflow `widgets_values` stay intact).
  - Optional `json_schema` (dict or JSON string) is supported via `prompt_bundle` (`response_format` + automatic `enable_thinking=False`); a dedicated UI widget is deferred to `v1.12.0`.
  - Text-only `enable_thinking=False` fix: `_invoke_local_completion` syncs `enable_thinking` onto `self._model.chat_handler` when `self._handler is None`, and `backend="auto"` text-only loads for thinking architectures (`qwen35`, `qwen3_5`, `qwen35moe`, `qwen3`, `qwen3moe`, `gemma4`) prefer managed `llama-server` (falling back to `in_process_gguf`) when available so `chat_template_kwargs` honors `enable_thinking=False`.
- **3D VRM Avatar & Mocap Fixes**:
  - `ZiggartVRMPoseAndMocapStudio.IS_CHANGED` returns `None` outside `"Live Webcam"` / `"FlowHMR"` modes so ComfyUI hashes pose, camera, expression, and VRM inputs accurately.
  - Binary `.vrm` export preserves `ziggart_spring_chains` in glTF `extras`, and VRM reload falls back to parsing `VRMC_springBone` / `VRM.secondaryAnimation` when `extras` is absent.
  - `ZiggartAvatarFunFX.apply_fun_fx` preserves existing `hair_vertex_start`, `hair_vertex_count`, and `spring_chains` when updating accessories.
  - `ZiggartHairDeckGenerator`, `ZiggartAutoRigger`, and `ZiggartFlowHMRModelLoader` default `auto_download_weights=False` and report `"engine_used": "procedural_geometric"` / `"backend_used": "procedural_optical_baseline"` transparently in tooltips and metadata.
- **Direct3D-V3 & 3D Backend Hardening**:
  - Removed the global `diffusers.DiffusionPipeline.from_pretrained` monkey-patch; `trust_remote_code=True` is passed only at the direct `Hunyuan3DPaintPipeline.from_pretrained` call site.
  - `color_transfer="hunyuan3d_paint"` checks for `.glb` output and falls back to `"transfer_from_coarse"` with a warning *before* loading `Hunyuan3DPaintPipeline`.
  - Guarded `torch.autocast("cuda", ...)` / `torch.amp.autocast("cuda", ...)` behind `torch.cuda.is_available()`.

## Security & LAN Deployment Notes

- **No Silent Runtime `git clone` / `pip install`**: Runtime cloning/pip installation of optional 3D SDKs is disabled by default. Install optional 3D dependencies explicitly via `pip install -e ".[3d]"` or opt in with `ZIGGART_ALLOW_RUNTIME_PIP=1`.
- **Bounded Live Capture Cache**: `/ziggart/avatar/sync_capture` and `store_live_studio_capture` reject payloads larger than 4 MB (`413` over HTTP) and cap `_STUDIO_LIVE_CAPTURE_CACHE` at 16 sessions (evicting expired and oldest entries).
- **Scoped Environment Mutations**: Temporary `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `SPAR3D_LOW_VRAM`, and `ATTN_BACKEND` overrides are wrapped in `try/finally` restoration blocks.
- **LAN / Headless Environment Variables**:
  - `ZIGGART_ALLOWED_PATH_ROOTS`: Extra allowed local roots for path-based API routes and folder loaders.
  - `ZIGGART_ALLOW_EXTERNAL_PATHS=1`: Explicit opt-in to bypass host directory allowlists (single-user trusted setups only).
  - `ZIGGART_ALLOW_RUNTIME_PIP=1`: Explicit opt-in for runtime `git clone` / `pip install`.
  - `ZIGGART_HEADLESS=1`: Prevents interactive UI gate nodes from blocking in headless/CI runs.

## Upgrade Steps

```bash
cd ComfyUI/custom_nodes/Ziggart-Nodes
git pull origin main
pip install -e .          # Core dependencies
pip install -e ".[3d]"    # Optional 3D / Avatar mesh dependencies (trimesh, pygltflib, omegaconf, safetensors, scipy)
```

## Verification & Test Summary

- Syntax compilation (`python -m py_compile`) and targeted offline unit tests run across the modified 3D, Avatar, Mocap, and VLM suites prior to release.
- Verify full suite locally before tagging via `pytest` (see [`docs/GITHUB_PUBLISH_CHECKLIST.md`](./GITHUB_PUBLISH_CHECKLIST.md)).
