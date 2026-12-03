# Integration Plan 3 — `J:\comic-book-creator-ANTI` (`:8903`, *Comic Book Creator*)

> **Target Repo:** `J:\comic-book-creator-ANTI` (`backend/`, `frontend/`)  
> **Requires:** `Ziggart-Nodes v1.12.0+` installed in ComfyUI (`:8188`)  
> **Goal:** Fix the broken `SaveText` LLM dependency, unlock real grammar-enforced JSON + keep-alive batch prompt generation, wire visual character consistency (`ZiggartKrea2ReferenceLock` + `ZiggartRegionalConditioningComposer`), and wire one-click Critic/Self-Heal, GPU cutouts, and print-ready upscaling.

---

## 1. Replace `SaveText` Graph Hack with `/ziggart/v1/chat/completions`

### Files to Modify
- `J:\comic-book-creator-ANTI\backend\services\llm\comfyui_ziggart.py`
- `J:\comic-book-creator-ANTI\backend\services\scenario_service.py`

### Concrete Changes
1. **Eliminate External `SaveText` & 20× Cold Reloads:**
   - Replace `build_ziggart_llm_workflow()` (`class_type: "SaveText"`) with direct HTTP calls to `POST http://127.0.0.1:8188/ziggart/v1/chat/completions` (and SSE streaming via `stream: true`).
   - Pass `keep_alive_seconds: 180` during Scenario, Storyboard, and batch per-panel prompt generation so the 9B GGUF model & Continuity Bible prefix stay hot in VRAM across all panels, then call `POST /ziggart/vlm/unload` before Krea2 image generation begins.
2. **True Grammar-Enforced JSON:**
   - Forward `response_format: {"type": "json_schema", "json_schema": ...}` directly for Scenario JSON, Storyboard page plans, and `Ideogram JSON` prompts (removing blind 3× retries & regex parsing).
   - Wire dead settings (`detector_model`, `detector_mmproj`) or clean them from `SettingsLlmVisionSection.tsx`.

---

## 2. Wire Character Consistency, Multi-Char Regional Conditioning & Self-Healing

### Files to Modify
- `J:\comic-book-creator-ANTI\backend\services\comfyui\krea2_workflow.py`
- `J:\comic-book-creator-ANTI\backend\routers\generation.py` (`L461-548`, `L722`)
- `J:\comic-book-creator-ANTI\backend\services\render_service.py` (`L15`, `L309`)
- `J:\comic-book-creator-ANTI\frontend\src\pages\PanelReviewPage.tsx` (`L28`, `L133-153`)
- `J:\comic-book-creator-ANTI\frontend\src\pages\AssetHubPage.tsx` (`L687-720`)

### Concrete Changes
1. **Use `Character.reference_images` (`krea2_workflow.py` + `generation.py`):**
   - Upload approved character reference sheet(s) via `/upload/image` and inject **`ZiggartKrea2ReferenceLock`** (`lock_mode="hybrid_full"`, `vlm_config` optional, `style_ref` → `ZiggartColorAndFrequencyMatcher`) so characters retain consistent faces, outfits, and palette across pages.
2. **Stop Multi-Character Attribute Bleeding:**
   - For panels with 2–3 resolved characters, route per-character prompts & bounding regions through **`ZiggartRegionalConditioningComposer`** instead of concatenating all characters into one flat `CLIPTextEncode`.
3. **One-Click Panel Critique, Self-Heal & Print-Preflight Upscale:**
   - Add a **"Critique & Heal Panel"** endpoint/button in `PanelReviewPage.tsx` calling `ZiggartVLMImageCritic` → `ZiggartClosedLoopSelfHealingDetailer` (using `v1.12.0`'s phase-batched `O(K)` healing loop).
   - Add a one-click **"Upscale for Print"** fix on `render_service.py`'s `<1000px` (`panel_low_resolution`) preflight warning using `ZiggartSmartTileUpscaler` (`1.5×`–`2.0×`).
4. **GPU Cutouts & Scene Kit Harmonization (`generation.py` & `AssetHubPage.tsx`):**
   - Replace CPU `rembg` (`POST /gallery/remove-bg`) with **`ZiggartAlphaMatteAndCutout`** (clean defringed RGBA cutouts).
   - Add a **"Harmonize Scene Kit"** action running `AssetHubPage`'s 2D composite through low-denoise Krea2 + `ZiggartColorAndFrequencyMatcher` so pasted characters match scene lighting & ink style.

---

## 3. Quick Glue & UI Contract Fixes

### Files to Modify
- `J:\comic-book-creator-ANTI\backend\services\comfyui\client.py` (`L350-392`)
- `J:\comic-book-creator-ANTI\backend\services\comfyui\ziggart_capabilities.py`
- `J:\comic-book-creator-ANTI\frontend\src\components\settings\SettingsConnectionsSection.tsx` (`L46-48`, `L106-112`)
- `J:\comic-book-creator-ANTI\frontend\src\pages\PanelReviewPage.tsx` (`L133-153`)

### Concrete Changes
- Connect `ComfyUIClient.generate_image()` to ComfyUI's `WS /ws?clientId=...` for real per-step progress (`value/max`) and live sampler previews instead of fake `elapsed / 600` polling.
- Query `GET /ziggart/capabilities` instead of probing 10 `/object_info/{node}` routes individually.
- Fix `SettingsConnectionsSection.tsx` to read `res[k]?.ok` / `res.comfyui.probe.*` (fixing the `0/4 online` bug) and forward `provider_options` in `PanelReviewPage.tsx:handleRegenerate`.
