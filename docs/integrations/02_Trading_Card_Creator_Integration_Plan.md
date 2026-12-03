# Integration Plan 2 — `J:\Trading Card Creator` (`:8902`, *Game Creator v2*)

> **Target Repo:** `J:\Trading Card Creator` (`app/`)  
> **Requires:** `Ziggart-Nodes v1.12.0+` installed in ComfyUI (`:8188`)  
> **Goal:** Eliminate `SaveText`/JSON-retry overhead in Deck Factory copywriting & QA, replace third-party `RMBG`/`DepthPro` and slow CPU flood-fill/Sobel hacks with the 4 new GPU Studio nodes, remove `mtime` disk scraping, and fix Krea2 runtime wiring & export batching.

---

## 1. Direct Grammar-Enforced Copywriting & QA via `/ziggart/v1/chat/completions`

### Files to Modify
- `J:\Trading Card Creator\app\llm_service.py` (`L264`, `L345-360`)
- `J:\Trading Card Creator\app\services\card_copywriter.py` (`L304`)
- `J:\Trading Card Creator\app\services\qa_director.py` (`L187-197`, `L665`)

### Concrete Changes
1. **Delete the `node1.pop("json_schema", None)` Hack (`llm_service.py:264`):**
   - Route `comfyui_ziggart` calls directly to `POST http://127.0.0.1:8188/ziggart/v1/chat/completions` with real `response_format: {"type": "json_schema", "json_schema": ...}`, `enable_thinking: false`, and `keep_alive_seconds: 120`.
   - Eliminates dummy 64×64 PNG uploads, `SaveText` file globbing/unlinking, and double-attempt regex JSON retry loops in `card_copywriter.py`.
2. **Batch Deck Factory Phase 1 / 1b / 3b:**
   - Keep `keep_alive_seconds: 120` warm across a 20–60 card deck generation run, then call `POST /ziggart/vlm/unload` right before Phase 2 Krea2 artwork generation.
3. **Fix Offline QA Fallback (`qa_director.py:665`):**
   - Pass `comfy_cfg` into `evaluate_card_art(...)` inside `run_aaa_qa_batch` so batch QA runs actual VLM evaluation (via `/ziggart/v1/chat/completions`) instead of silently falling back to grayscale-entropy heuristics.

---

## 2. Replace CPU Flood-Fill, Third-Party RMBG/Depth & Sobel Plates with New GPU Studio Nodes

### Files to Modify
- `J:\Trading Card Creator\app\card_asset_library.py` (`L274-380`)
- `J:\Trading Card Creator\app\three_d_service.py` (`L117-184`, `L245-448`)
- `J:\Trading Card Creator\app\game_assets_service.py` (`L80-221`)
- `J:\Trading Card Creator\app\services\prepress_service.py` (`L203-232`)

### Concrete Changes
1. **Frame-Break Cutouts, Emblems & Pawns → `ZiggartAlphaMatteAndCutout`:**
   - Replace `strip_exterior_floodfill` (`card_asset_library.py`) and external `RMBG`/`BiRefNetRMBG` calls (`three_d_service.py`) with `ZiggartAlphaMatteAndCutout` (`keep_model_warm=True` on 16–24 GB GPUs).
   - Gives crisp defringed RGBA cutouts, alpha masks, and tight subject bounding boxes in one GPU pass.
2. **2.5D WebGL Cards (`relief_25d`), Dice & Seamless PBR → `ZiggartDepthNormalPBRMaps`:**
   - Replace external `DepthPro2Preprocessor`/`DepthAnythingV2Preprocessor` and pure-Python `apply_fab_humanoid_depth_prior` / `bake_normal_map_from_depth_and_albedo` / CPU Sobel PBR heuristics with `ZiggartDepthNormalPBRMaps` (aligned `depth_map`, `normal_map`, `roughness_map`, `metallic_map`, `ao_map`, plus `enable_seamless_tiling=True` UNET patching for tileable textures!).
3. **WebGL Holo Shaders & CMYK Spot-UV/Foil/Emboss Plates → `ZiggartSemanticFoilAndFinishPlates`:**
   - Replace `prepress_service.py`'s `0.60*sat + 0.40*lum >= 0.46` luminance threshold with `ZiggartSemanticFoilAndFinishPlates` (optionally passing `vlm_config` + `subject_mask`) so foil plates target armor, magic, weapons, eyes, crowns, and borders semantically with calibrated coverage.
4. **60-Card Faction & Character Set Visual Consistency → `ZiggartKrea2ReferenceLock`:**
   - Wire `ZiggartKrea2ReferenceLock` (hybrid `ReferenceLatent` + cached VLM Visual DNA + `style_ref` → `ZiggartColorAndFrequencyMatcher`) whenever generating cards/sets tied to a World Bible faction or Character Sheet.

---

## 3. Fix Krea2 Runtime Params, Deterministic Manifests & Alpha-Aware Export

### Files to Modify
- `J:\Trading Card Creator\app\generation_settings.py` (`L140-167`)
- `J:\Trading Card Creator\app\routers\ziggart_pipelines.py` (`L102-112`, `L222-308`, `L396-434`)
- `J:\Trading Card Creator\app\card_export_service.py` (`L614-706`)
- `J:\Trading Card Creator\app\card_automation.py` (`L880-988`)

### Concrete Changes
1. **Forward Attention & Token Compression (`generation_settings.py:140-167`):**
   - Include `attention_backend` and `enable_token_compressor` in `extract_generation_runtime_params` so `ZiggartAttentionSelector` and `ZiggartPromptTokenInspectorAndCompressor` actually inject into standard card/board/dice/character renders.
2. **Replace `rglob` + `mtime` & Redundant VLM Fields (`ziggart_pipelines.py`):**
   - Probe `GET /ziggart/capabilities` once instead of parallel `/object_info` calls; fetch `.glb`/`.vrm`/`.ply`/`.gif` and reports via `GET /ziggart/artifacts/by_prompt/{prompt_id}`.
   - Omit redundant `model`/`mmproj` overrides on Ziggart VLM consumer nodes when `vlm_config` is wired (now optional in `v1.12.0`).
3. **Batch Self-Healing & Alpha-Aware HD Export:**
   - In `card_automation.py` Phase 3, batch defective cards through `ZiggartClosedLoopSelfHealingDetailer` (which now phase-batches `O(K)` rounds instead of `2×R×K` swaps).
   - In `card_export_service.py`, pass RGBA card layers directly into `ZiggartSmartTileUpscaler` with **`alpha_aware=True`** (fixing dark edge halos without CPU `defringe_transparent_rgb` + separate alpha Lanczos).
