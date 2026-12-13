# Design Spec: Managed Magnitude MoE Nodes (Zero-Install SSD Chat & Vision)

**Date:** 2026-12-13  
**Project:** `Ziggart-nodes` (ComfyUI Custom Nodes)  
**Status:** Draft for user review

---

## 1. Goal & Scope

Enable ComfyUI users to load and run large Mixture-of-Experts (MoE) language and vision-language models from [Magnitude](https://github.com/magnitudedev/magnitude) ([magnitude.dev/models](https://magnitude.dev/models)) using GPU VRAM + System RAM + NVMe SSD tiering — **directly inside ComfyUI with zero manual installation**.

### Core Requirements
1. **Zero manual install:** Automatically download, SHA-256 verify, and extract Magnitude's official portable `magnitude-cli-only-<host>.tar.gz` release into the gitignored `Ziggart-nodes/bin/magnitude/` directory (no system installer, no PATH/registry edits, no admin rights, no Desktop app).
2. **Configurable NVMe SSD storage + local GGUF discovery:** Allow storing large MoE weights on any chosen NVMe SSD directory (`ssd_models_dir`, defaulting to `<ComfyUI>/models/magnitude`), while also exposing existing local GGUF + `mmproj-*.gguf` folders (e.g. ComfyUI `models/LLM`, `models/clip`, or user-specified `local_gguf_dir`) without duplicating files.
3. **Full ComfyUI ecosystem compatibility:** Provide a dedicated loader node (`ZiggartMagnitudeMoELoader`) outputting `GGUF_VL_MODEL` so every existing Ziggart Vision, Chat Gate, Batch Captioner, Critic, Detailer, and Wildcard Harmonizer node works seamlessly with Magnitude MoEs.
4. **Streamlined standalone Chat & Vision node:** Provide `ZiggartMagnitudeChatVision` for direct text chat or multimodal image analysis without requiring Krea2 prompt boilerplate.
5. **Automatic VRAM handoff:** Coordinate ComfyUI VRAM eviction before MoE inference and explicit Magnitude model unloading (`magnitude models stop` / process stop) afterward so ComfyUI reclaims 100% of VRAM for diffusion and 3D pipelines.
6. **Up-to-date VLM prompt templates:** Update `vlm_prompt_templates.py` (`ZiggartGGUFVisionPromptTemplates`) with the latest frontier Magnitude MoE models (Thinking + Non-Thinking presets).

---

## 2. Architecture & Module Boundaries

Follows `Ziggart-nodes`' existing `*_backend.py` + `*_nodes.py` isolation pattern (matching `ben_backend.py`/`ben_nodes.py`, `unlimited_svg_backend.py`/`svg_nodes.py`, `direct3d_v3_backend.py`/`three_d_nodes.py`):

| File | Responsibility |
| :--- | :--- |
| `magnitude_backend.py` *(new)* | Self-contained Magnitude runtime manager: portable binary lookup/download/SHA-256 verification, portable SSD home/config management, managed `magnitude serve` subprocess lifecycle, CLI wrappers (`models list`, `models pull`, `models load`, `models stop`), HTTP probes (`/health`, `/inference/v1/models`), catalog preset definitions, and clean teardown. |
| `magnitude_nodes.py` *(new)* | ComfyUI nodes `ZiggartMagnitudeMoELoader` and `ZiggartMagnitudeChatVision`, plus localhost-gated route `GET /ziggart/magnitude/models` (protected by `require_local_or_token`). |
| `embedded_model.py` *(modified)* | Minimal `backend="magnitude"` hooks in `ModelConfig` and `EmbeddedModelManager` (`load()`, `chat()`, `unload()`, compatibility check, modality check). Reuses existing `_chat_openai_compatible()` for SSE streaming, base64 `image_url` payloads, JSON schema `response_format`, and token/speed stats. |
| `vlm_prompt_templates.py` *(modified)* | Add new frontier Magnitude MoE presets (`Qwen3.8-Flash-Next (180B-A6B)`, `Nemotron-3.5-Super-VL (120B-A12B)`, `GLM-5.3-Flash (321B-A18B)`, `Inkling-2-Small`, and `DeepSeek-V4.1-Flash (Text-Only MoE)`). |
| `__init__.py` *(modified)* | Register `magnitude_nodes.NODE_CLASS_MAPPINGS` and `NODE_DISPLAY_NAME_MAPPINGS`. |

---

## 3. Portable Zero-Install Bootstrap & SSD Storage (`magnitude_backend.py`)

### 3.1 Binary Discovery Order
`find_magnitude_binary(custom_path: str = "") -> str` searches in deterministic priority order:
1. Explicit `custom_path` argument (file or directory containing `magnitude.exe` / `magnitude`).
2. Environment variable `ZIGGART_MAGNITUDE_PATH`.
3. Plugin-local portable install `Ziggart-nodes/bin/magnitude/current` -> `Ziggart-nodes/bin/magnitude/<version>/magnitude(.exe)` (plus direct `Ziggart-nodes/bin/magnitude/magnitude(.exe)`).
4. Existing user install on `PATH` (`shutil.which("magnitude")`) or `%LOCALAPPDATA%\Programs\Magnitude CLI\magnitude.exe` / `~/.magnitude/cli/current`.

### 3.2 Automatic Portable Download & Verification
`download_magnitude_runtime(dest_dir: Path | None = None, *, progress_cb: Callable[[str], None] | None = None) -> str`:
1. Detects host target triple (`windows-x64-msvc`, `windows-arm64-msvc`, `linux-x64-gnu`, `linux-arm64-gnu`, `darwin-arm64`, `darwin-x64`).
2. Queries `https://api.github.com/repos/magnitudedev/magnitude/releases/latest` (HTTPS only, allowed hosts: `api.github.com`, `github.com`, `objects.githubusercontent.com`, `release-assets.githubusercontent.com`).
3. Fetches `magnitude-release.json` from the release assets and locates the matching `magnitude-cli-only-<host>.tar.gz` entry (`filename`, `bytes`, `sha256`, `version`).
4. Downloads the `.tar.gz` to a temporary staging file inside `Ziggart-nodes/bin/magnitude/.staging-<version>/` and validates:
   - Exact byte length matches `bytes` (and within safety ceiling `2 GiB`).
   - Exact SHA-256 digest matches `sha256` from `magnitude-release.json`.
5. Safe-extracts the archive using path-traversal & symlink-escape checks (reusing `_safe_extract_tar_gz` logic) and verifies expected binary (`magnitude.exe` on Windows, `magnitude` on POSIX) exists as a regular file inside the staging directory.
6. Atomically moves staging into `Ziggart-nodes/bin/magnitude/<version>/`, writes `Ziggart-nodes/bin/magnitude/current` with `<version>`, and returns the absolute executable path.
7. Uses a module-level threading lock so concurrent ComfyUI calls never race or corrupt downloads.

### 3.3 Portable NVMe SSD Storage & Local GGUF Discovery
`prepare_magnitude_env(ssd_models_dir: str = "", local_gguf_dir: str = "") -> tuple[dict[str, str], Path]`:
- Resolves `ssd_root`:
  - Uses explicit `ssd_models_dir` if provided; otherwise defaults to `<ComfyUI>/models/magnitude` (or `Ziggart-nodes/.cache/magnitude` if ComfyUI `folder_paths` is unavailable).
- Creates `ssd_root` and `ssd_root/.magnitude/`.
- Writes/merges `ssd_root/.magnitude/config.json` without clobbering user keys:
  - `"autoDownloadUpdates": false` (prevents unexpected self-updates mid-workflow).
  - `"modelsDirectory"` pointing to `str(ssd_root / "models")` so downloaded MoE weights and compiled kernels stay on the chosen NVMe SSD.
  - Registers extra local GGUF discovery folders (`local_gguf_dir` if provided, plus existing ComfyUI `models/LLM` and `models/clip` directories when present) into `models.paths` / `extraModelDirs` so existing `.gguf` + `mmproj-*.gguf` files are reused in place.
- Scopes the child process environment (`USERPROFILE` on Windows, `HOME` on POSIX) to `str(ssd_root)` when running the portable managed instance, ensuring Magnitude never scatters multi-gigabyte model files onto `C:\Users\<name>\.magnitude` unless the user explicitly points `ssd_models_dir` there.
  - *Windows safeguard:* Preserves critical Windows environment variables (`SystemRoot`, `LOCALAPPDATA`, `APPDATA`, `TEMP`, `TMP`, `CUDA_PATH`, `PATH`) so NVIDIA CUDA drivers and MSVC runtimes continue to load normally.

### 3.4 Managed Server Lifecycle & Model Operations
`ManagedMagnitudeRuntime` (singleton coordinated with `EmbeddedModelManager`):
- **Default endpoint:** `http://127.0.0.1:10100` (OpenAI base: `http://127.0.0.1:10100/inference/v1`, health check: `GET http://127.0.0.1:10100/health`).
- **Existing server reuse:** Before spawning, probes `GET /health` with a short timeout (`1.5s`). If a healthy Magnitude server is already listening on `127.0.0.1:10100` (e.g., user-launched or already running from a prior workflow), attaches to it cleanly and marks `_owns_process = False` so teardown does not kill an external user server.
- **Managed spawn:** Otherwise spawns `[magnitude_bin, "serve"]` with `subprocess.Popen(..., stdout=PIPE, stderr=STDOUT, env=portable_env, creationflags=CREATE_NO_WINDOW on Windows)`, streams stderr/stdout into a bounded ring buffer (`deque(maxlen=200)`), and polls `GET /health` until HTTP 200 or `startup_timeout` (default `90s`).
- **Model resolution & auto-pull:**
  1. Queries `GET /inference/v1/models` to check if the requested model ID (exact match or normalized match) is already available.
  2. If missing and `auto_pull_model=True`, checks free disk space on `ssd_root` (warns/errors clearly if `< 4 GB` free) and runs `[magnitude_bin, "models", "pull", model_id]` with live progress logging to the ComfyUI console, then re-queries `GET /inference/v1/models` to resolve the exact served model ID and `input_modalities` metadata.
  3. If missing and `auto_pull_model=False`, raises an actionable `MagnitudeBackendError` listing currently available local models.
- **Unload / VRAM handoff (`unload_mode`):**
  - `"stop_model"` *(default)*: invokes `[magnitude_bin, "models", "stop", active_model_id]` (fallback `[magnitude_bin, "models", "stop"]`) to evict the MoE from GPU VRAM/RAM while keeping the lightweight daemon warm.
  - `"stop_server"`: calls `models stop` AND terminates the managed `magnitude serve` process (`terminate()` -> wait `5s` -> `kill()`), guaranteeing zero residual VRAM/RAM.
  - `"keep_warm"`: leaves both server and model loaded for rapid consecutive queues until explicit ComfyUI VRAM eviction (`register_vram_evictor("vlm", ...)`) or `atexit` shutdown.
- **Process cleanup:** `atexit` always stops any managed child process owned by ComfyUI (`_owns_process == True`).

---

## 4. Curated Catalog Presets & Template Updates

### 4.1 `ZiggartMagnitudeMoELoader` Catalog Presets
Curated dropdown mapped to Magnitude catalog / Hugging Face identifiers and modality tags:

| Dropdown Label | Default Catalog / Repo ID | Modality |
| :--- | :--- | :--- |
| `Qwen4 35B-A3B (MoE · Vision + Chat)` | `qwen4-35b-a3b` | `text + image` |
| `Gemma 4 26B-A4B (MoE · Vision + Chat)` | `gemma-4-26b-a4b` | `text + image` |
| `Qwen3.8 Flash Next 180B-A6B (MoE · Vision + Chat)` | `qwen3.8-flash-next` | `text + image` |
| `Nemotron 3.5 Super VL 120B-A12B (MoE · Vision + Chat)` | `nemotron-3.5-super-vl` | `text + image` |
| `GLM-5.3 Flash 321B-A18B (MoE · Vision + Chat)` | `glm-5.3-flash` | `text + image` |
| `Inkling 2 Small (MoE · Vision + Chat)` | `inkling-2-small` | `text + image` |
| `DeepSeek V4.1 Flash (MoE · Text Chat Only)` | `deepseek-v4.1-flash` | `text` |
| `[Custom / Local GGUF / HuggingFace Repo]` | *(uses `custom_model_id`)* | `auto` |

*(If `custom_model_id` is non-empty, it always takes precedence over `model_preset`, supporting any Magnitude catalog ID, `owner/repo[:QUANT]`, or local discovered GGUF name.)*

### 4.2 Updated `vlm_prompt_templates.py` (`ZiggartGGUFVisionPromptTemplates`)
Add 5 new frontier presets while preserving all 20 existing presets (`Qwen3.5-9B` through `Generic VLM`, including `Qwen4-35B-A3B` and `Gemma-4-26B-A4B`):
1. **`Qwen3.8-Flash-Next (180B-A6B)`** — `family: "Qwen 3.8 MoE"`, `supports_native_thinking: True`, tuned Krea2 Thinking (`temp=1.0, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=3072, context_size=16384`) & Non-Thinking (`temp=0.7, top_p=0.8, top_k=20, presence_penalty=1.5, max_tokens=768, context_size=16384`).
2. **`Nemotron-3.5-Super-VL (120B-A12B)`** — `family: "Nemotron 3.5 VL"`, `supports_native_thinking: True`, tuned for high-precision visual/GUI/scene grounding & Krea2 prompt synthesis (`temp=0.6`/`0.7`, `top_p=0.95`, `context_size=16384`).
3. **`GLM-5.3-Flash (321B-A18B)`** — `family: "GLM-5.3 MoE"`, `supports_native_thinking: True`, tuned Thinking & Non-Thinking sampling (`temp=0.8`/`0.6`, `top_p=0.9`, `repeat_penalty=1.05`, `context_size=16384`).
4. **`Inkling-2-Small`** — `family: "Inkling 2"`, `supports_native_thinking: True`, tuned for Magnitude's Inkling 2 multimodal family (`temp=0.7`/`0.8`, `top_p=0.9`, `context_size=16384`).
5. **`DeepSeek-V4.1-Flash (Text-Only MoE)`** — `family: "DeepSeek V4.1 MoE"`, `supports_native_thinking: True`, specialized for text-only prompt expansion, wildcard harmonizing, and reasoning chat (`temp=0.7`/`0.6`, `top_p=0.95`, `context_size=16384`, explicitly notes text-only mode).

---

## 5. ComfyUI Node Specifications (`magnitude_nodes.py`)

### 5.1 `ZiggartMagnitudeMoELoader`
- **Display Name:** `Ziggart Magnitude MoE Loader (SSD Auto-Install)`
- **Category:** `Ziggart/LLM`
- **Return Types / Names:** `("GGUF_VL_MODEL",)` / `("vlm_config",)`
- **Required Inputs:**
  - `model_preset`: curated dropdown from Section 4.1.
  - `context_size`: `INT` (`default=8192`, `min=1024`, `max=262144`, `step=1024`).
- **Optional Inputs:**
  - `custom_model_id`: `STRING` (`default=""`) — override with any catalog ID, HF `owner/repo[:QUANT]`, or local GGUF name.
  - `ssd_models_dir`: `STRING` (`default=""`) — NVMe SSD root for Magnitude weights/kernels (blank = `<ComfyUI>/models/magnitude`).
  - `local_gguf_dir`: `STRING` (`default=""`) — extra local GGUF + `mmproj` folder to expose to Magnitude.
  - `auto_download_runtime`: `BOOLEAN` (`default=True`) — automatically download portable Magnitude into `bin/magnitude/` if missing.
  - `auto_pull_model`: `BOOLEAN` (`default=True`) — automatically run `magnitude models pull` if the selected model isn't downloaded yet.
  - `unload_mode`: `["stop_model", "stop_server", "keep_warm"]` (`default="stop_model"`).
  - `request_timeout`: `FLOAT` (`default=600.0`, `min=15.0`, `max=3600.0`, `step=15.0`).
  - `magnitude_binary_path`: `STRING` (`default=""`) — optional manual binary override.
  - `verbose_cli`: `BOOLEAN` (`default=False`) — live console progress & tok/s telemetry.
- **Behavior:** Validates configuration and returns a frozen `ModelConfig(backend="magnitude", ...)` object (lazy runtime download & server start occur on first actual `MODEL_MANAGER.load()` call so opening/editing a workflow graph never blocks the UI).

### 5.2 `ZiggartMagnitudeChatVision`
- **Display Name:** `Ziggart Magnitude Chat & Vision`
- **Category:** `Ziggart/LLM`
- **Return Types / Names:** `("STRING", "STRING", "STRING", "STRING")` / `("response", "thinking", "history_json", "stats_json")`
- **Required Inputs:**
  - `vlm_config`: `GGUF_VL_MODEL` (accepts `ZiggartMagnitudeMoELoader`, `ZiggartGGUFVLMLoader`, or `ZiggartOpenAIVLMLoader`).
  - `user_prompt`: `STRING` (`multiline=True`, default `"Describe this image in detail."`).
  - `max_tokens`: `INT` (`default=1024`, `min=32`, `max=32768`, `step=32`).
  - `temperature`: `FLOAT` (`default=0.7`, `min=0.0`, `max=2.0`, `step=0.05`).
  - `top_p`: `FLOAT` (`default=0.9`, `min=0.05`, `max=1.0`, `step=0.05`).
  - `seed`: `INT` (`default=0`, `min=-1`, `max=2147483647`).
  - `unload_after_run`: `BOOLEAN` (`default=True`).
- **Optional Inputs:**
  - `image`: `IMAGE` (optional — omitted = pure text Chat; connected = multimodal Vision; supports multi-image batches by attaching up to 4 frames safely resized/encoded as PNG/JPEG data URIs).
  - `system_prompt`: `STRING` (`multiline=True`, default `"You are a helpful, accurate AI assistant."`).
  - `prompt_bundle`: `ZIGGART_VLM_PROMPT_BUNDLE` (optional — from `ZiggartGGUFVisionPromptTemplates`; when connected and `use_bundle_sampling=True`, applies template system prompt, thinking mode, `reasoning_effort`, and sampling parameters).
  - `use_bundle_sampling`: `BOOLEAN` (`default=True`) — apply sampling & thinking defaults from a connected `prompt_bundle`.
  - `thinking_mode`: `["auto", "non_thinking", "thinking"]` (`default="auto"`).
  - `reasoning_effort`: `["auto", "xhigh", "high", "low", "off"]` (`default="auto"`).
  - `conversation_id`: `STRING` (`default=""`) — when non-empty, keeps in-memory multi-turn conversation history across queues for that ID.
  - `reset_history`: `BOOLEAN` (`default=False`) — clears stored turns for `conversation_id` before sending.
  - `max_image_side`: `INT` (`default=1024`, `min=256`, `max=2048`, `step=64`).
  - `unload_comfy_models`: `BOOLEAN` (`default=True`).
- **Behavior:**
  1. Evicts ComfyUI models (if `unload_comfy_models=True` and `vlm_config.uses_local_vram`), loads via `MODEL_MANAGER.load(...)`.
  2. Builds OpenAI message list (`system` + prior `conversation_id` turns + current `user` message with optional base64 `image_url` parts).
  3. Calls `MODEL_MANAGER.chat(..., strip_thinking=False)` to capture raw output, splits `<think>` / `<|channel>thought` / `<thought>` into `(response, thinking)` cleanly using existing tag parsers, appends turn to `conversation_id` store (bounded to last 20 turns to avoid unbounded RAM growth), and serializes `history_json` and `stats_json`.
  4. If `unload_after_run=True` and `vlm_config.uses_local_vram` and `magnitude_unload_mode != "keep_warm"`, calls `MODEL_MANAGER.unload()` in a `finally:` block so VRAM is guaranteed released even on errors.

### 5.3 Live Model Discovery Route
- `GET /ziggart/magnitude/models` (registered on `PromptServer.instance.routes` when available, guarded by `require_local_or_token`):
  - Returns JSON with runtime installation status (`installed`, `binary_path`, `server_running`), currently served models from `/inference/v1/models` (with `input_modalities`), and curated catalog presets.

---

## 6. Data Flow & Error Handling

### End-to-End Request Flow
```text
ZiggartMagnitudeMoELoader
   └─> ModelConfig(backend="magnitude", api_model="qwen4-35b-a3b", ...)
         └─> Any Ziggart VLM node OR ZiggartMagnitudeChatVision
               1. release_ziggart_vram() + release_comfy_vram()
               2. EmbeddedModelManager.load():
                    a. find_magnitude_binary() -> if missing & auto_download: download + SHA-256 verify -> bin/magnitude/<ver>/
                    b. prepare_magnitude_env(ssd_models_dir, local_gguf_dir) -> config.json
                    c. ensure_server_running() -> reuse healthy :10100 OR spawn `magnitude serve` & wait /health
                    d. ensure_model_available() -> GET /inference/v1/models; if absent & auto_pull: `magnitude models pull`
               3. EmbeddedModelManager.chat():
                    a. Guard: if image attached & model modalities explicitly lack "image", raise clear error
                    b. POST http://127.0.0.1:10100/inference/v1/chat/completions (SSE streaming + JSON schema)
               4. finally: EmbeddedModelManager.unload():
                    - stop_model  -> `magnitude models stop <id>`
                    - stop_server -> `magnitude models stop` + terminate managed process
                    - keep_warm   -> leave loaded until VRAM evictor or atexit
```

### Error Handling Guarantees
- **Missing binary with `auto_download_runtime=False`:** Raises `MagnitudeBackendError` with clear instructions to enable `auto_download_runtime` or specify `magnitude_binary_path`.
- **Checksum / archive failure:** Never leaves a half-extracted binary in `bin/magnitude/current`; cleans up staging directory on error and raises `MagnitudeBackendError`.
- **Low NVMe disk space before pull:** Checks `shutil.disk_usage(ssd_root)` before pulling an uncached model; raises clear error if free space `< 4 GiB`.
- **Text-only MoE receiving an image:** Detects `input_modalities` missing `"image"` (or known text-only preset like `deepseek-v4.1-flash`) and raises a clear error recommending multimodal MoEs (`Qwen4 35B-A3B`, `Gemma 4 26B-A4B`, etc.) instead of hanging or returning garbled output.
- **Process crash during startup:** Captures last 25 lines of Magnitude stderr ring buffer into the raised exception for instant diagnosis.

---

## 7. Verification & Testing Strategy

All unit/integration tests run offline (zero network or real model downloads required in CI):
1. **`tests/test_magnitude_backend.py`:**
   - Host target detection (Windows/Linux/macOS, x64/ARM64).
   - Portable binary discovery priority (`custom_path` > env > `bin/magnitude/current` > PATH).
   - Mocked GitHub release + `magnitude-release.json` download, SHA-256 verification pass/fail, byte-size mismatch rejection, path-traversal/symlink-escape rejection, atomic staging promotion.
   - Portable `ssd_models_dir` `config.json` generation & non-destructive merge + local GGUF folder registration.
   - Managed `magnitude serve` spawn, `/health` polling, external healthy server reuse (`_owns_process=False`), crash stderr reporting, and clean `atexit` termination.
   - `ensure_model_available()` cache hit vs `models pull` trigger vs `auto_pull_model=False` error + low-disk-space guard.
   - Unload modes (`stop_model`, `stop_server`, `keep_warm`).
2. **`tests/test_magnitude_nodes.py`:**
   - `ZiggartMagnitudeMoELoader` produces valid `ModelConfig(backend="magnitude", ...)` with `uses_local_vram == True`, custom model override precedence, and preset catalog coverage.
   - End-to-end mocked `EmbeddedModelManager` integration (`load` -> ComfyUI VRAM eviction -> `_chat_openai_compatible` text & vision -> `unload`).
   - Text-only MoE image-rejection guardrail.
   - `ZiggartMagnitudeChatVision` pure chat, vision image attachment, `<think>` / `<|channel>thought` extraction into `(response, thinking)`, multi-turn `conversation_id` persistence + `reset_history`, `prompt_bundle` integration, and `unload_after_run` cleanup even when chat raises.
   - Node registration in `__init__.py` (`NODE_CLASS_MAPPINGS` / `NODE_DISPLAY_NAME_MAPPINGS`).
3. **`tests/test_vlm_prompt_templates.py` (extended):**
   - Validates all 5 new frontier Magnitude MoE templates (structure, sampling bounds, Thinking/Non-Thinking contracts, Krea2 token rules, and zero regressions on existing 20 templates).
4. **Full suite regression:** Run `pytest` across the entire repository to guarantee 0 regressions across all existing 76+ nodes.
