# Integration Plan 1 — `J:\Wildcard-LongCAT` (`:8901`, *Studio Light*)

> **Target Repo:** `J:\Wildcard-LongCAT` (`studio-light/`)  
> **Requires:** `Ziggart-Nodes v1.12.0+` installed in ComfyUI (`:8188`)  
> **Goal:** Eliminate the 9× cold GGUF reload per Pass-2 prompt, replace `EmptyImage(64×64)` + `SaveText` hacks, remove hardcoded `E:/Comfy/...` paths & `mtime` globbing, and wire the new GPU matting & Krea2 Reference Lock nodes.

---

## 1. Replace `EmptyImage + SaveText` LLM Transport with `/ziggart/v1/chat/completions`

### Files to Modify
- `J:\Wildcard-LongCAT\studio-light\app\llm_service.py` (`L21-24`, `L108-239`, `L305-362`, `L371-432`)
- `J:\Wildcard-LongCAT\studio-light\app\krea_pipeline_service.py` (`L416-440`)

### Concrete Changes
1. **Switch `comfyui_ziggart` text & vision calls to direct HTTP/SSE:**
   - Instead of submitting `EmptyImage(64×64)` + `ZiggartGGUFVisionPrompt` + `SaveText` to ComfyUI `/prompt` and polling `/history/{id}` every `0.45s`:
   - `POST http://127.0.0.1:8188/ziggart/v1/chat/completions` with:
     ```json
     {
       "model": "<selected_gguf_or_active>",
       "mmproj": "",
       "messages": [...],
       "response_format": {"type": "json_schema", "json_schema": {"name": "studio_pass", "schema": ...}},
       "enable_thinking": false,
       "keep_alive_seconds": 180,
       "kv_cache_type": "q8_0",
       "unload_comfy_models": true
     }
     ```
2. **Pass-2 9-Block Reformulation (`run_pass2_reformulation`):**
   - Pass `"keep_alive_seconds": 180` across all 9 block calls (with `"unload_comfy_models": true` on call 1 only, `false` on calls 2–9) — turns **9 cold 9B GGUF reloads** into **1 warm prefix-cached session**.
   - Call `POST http://127.0.0.1:8188/ziggart/vlm/unload` right before dispatching the Krea2 diffusion queue if VRAM < 20 GB.
3. **Pass-1 / A-B JSON Reliability:**
   - Forward native `response_format` JSON schemas directly to `/ziggart/v1/chat/completions` and remove `SaveText` output file polling/deletion.

---

## 2. Replace 9 `/object_info` Probes & `mtime` Globbing with `/ziggart/capabilities` & `/ziggart/artifacts/*`

### Files to Modify
- `J:\Wildcard-LongCAT\studio-light\app\routers\comfyui.py` (`L760-820`)
- `J:\Wildcard-LongCAT\studio-light\app\routers\ziggart_pipelines.py` (`L98`, `L1227-1266`)

### Concrete Changes
1. **Single-Call Discovery:** Replace the 9 sequential `GET /object_info/{node}` calls with `GET /ziggart/capabilities` (returns `version`, `node_count`, `nodes_by_category`, `gguf_models`, `gguf_mmprojs`, `attention_backends`, `model_caches`, `vram`, `vram_policy`, `vlm_status`).
2. **Deterministic Artifact Fetching:** After `/prompt` completes (`prompt_id`), fetch `GET /ziggart/artifacts/by_prompt/{prompt_id}` (or listen to `ziggart-artifact-manifest` over ComfyUI WS) instead of `rglob` + `mtime` scanning for `.glb`, `.vrm`, `critic_report*.txt`, and `healing_audit*.txt`.

---

## 3. Fix Broken & Hardcoded Ziggart Pipelines (`ziggart_pipelines.py`)

### Files to Modify
- `J:\Wildcard-LongCAT\studio-light\app\routers\ziggart_pipelines.py` (`L361-484`, `L608`, `L719`, `L773-813`, `L875-1035`)

### Concrete Changes
1. **Remove Hardcoded `E:/Comfy/...` Paths (`L484`, `L608`, `L719`):**
   - `three_d_gen`: Wire the generated `.ply` / `gsplat_data` / `mesh_data` directly into `Ziggart3DTurntableRenderer` (and optionally `ZiggartIdolInputCamera` which now accepts `gsplat_data` directly!).
   - `vrm_avatar`: Wire `LoadImage(source_image)` → `ZiggartAvatarCanonicalPrep` → `ZiggartHunyuan3DImageToMesh` (or `SPAR3D`) → `ZiggartAutoRigger` (real `UniRig`/`MIA` when cached) → `ZiggartFacialBlendshapeBuilder` → `ZiggartVRMAssembler` (`vrm_version="1.0"`).
   - `mocap_studio`: Accept user-selected or upstream-assembled `.vrm` path from `/ziggart/artifacts/by_prompt/{id}` instead of hardcoded `boy_lgm.ply` / `avatar.vrm`.
2. **Fix `detector_matting` (`L773-813`):**
   - When `target` prompt is supplied, wire `ZiggartWeVisOneDetector` → `ZiggartContourMaskRefiner`; for whole-subject cutouts, wire the new **`ZiggartAlphaMatteAndCutout`** (`BiRefNet` GPU + defringe + RGBA + bbox JSON).
3. **Fix `spatial_layout` (`L361-480`):**
   - Switch from SDXL `CheckpointLoaderSimple` to Krea2 (`UNETLoader` + `CLIPLoader(type="krea2")` + `VAELoader`) wired through **`ZiggartRegionalConditioningComposer`** (respecting `boxes_json` & `feathering`) + optional **`ZiggartKrea2ReferenceLock`** for theme/character consistency.
4. **3D/PBR View Enhancement:**
   - Wire **`ZiggartDepthNormalPBRMaps`** in `ThreeDGenView` / `DetectorMattingView` for instant GPU Depth/Normal/Roughness/Metallic/AO maps.

---

## 4. Consolidate WebSocket Completion & Model Defaults

### Files to Modify
- `J:\Wildcard-LongCAT\studio-light\app\comfy.py`, `batch_worker.py`, `experiments/dispatch.py`, `workflow_presets.py`, `krea_pipeline_service.py`

### Concrete Changes
- Route all job completion tracking through `comfy.Watcher` WebSocket listeners (`execution_success` / `execution_error`) instead of 4 separate `/history/{prompt_id}` polling loops.
- Unify default Krea2 model/CLIP/VAE filenames across `krea2_standard_v1.json`, `workflow_presets.py`, and `generation_settings.py`, and route `krea_pipeline_service.py` through `workflow_presets.build_krea2_workflow()`.
