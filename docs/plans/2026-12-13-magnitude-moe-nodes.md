# Managed Magnitude MoE Nodes Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add zero-install, portable [Magnitude](https://github.com/magnitudedev/magnitude) SSD-tiered MoE support directly inside ComfyUI (`Ziggart-nodes`) with `ZiggartMagnitudeMoELoader`, `ZiggartMagnitudeChatVision`, automatic ComfyUI VRAM handoff, and updated `vlm_prompt_templates.py` MoE presets.

**Architecture:** Isolate Magnitude runtime discovery, SHA-256 verified portable download (`bin/magnitude/`), NVMe SSD `config.json` management, and managed `magnitude serve` / `models pull` / `models stop` lifecycle inside `magnitude_backend.py`. Wire `backend="magnitude"` cleanly into `embedded_model.py` (`ModelConfig` + `EmbeddedModelManager`) so every existing Ziggart VLM/Chat/Detailer/Captioner node gains Magnitude MoE support via the shared `GGUF_VL_MODEL` contract. Expose two ComfyUI nodes in `magnitude_nodes.py`, register them in `__init__.py`, and extend `vlm_prompt_templates.py` with 5 new frontier Magnitude MoE presets.

**Tech Stack:** Python 3.10+, standard library (`urllib.request`, `subprocess`, `tarfile`, `hashlib`, `json`, `threading`, `shutil`), ComfyUI (`folder_paths`, `PromptServer`, `aiohttp`), `pytest` / `unittest`.

---

### Task 1: Portable Magnitude Runtime Discovery, Download & SSD Storage (`magnitude_backend.py`)

**Files:**
- Create: `magnitude_backend.py`
- Test: `tests/test_magnitude_backend.py`

**Step 1: Write failing tests for binary discovery, host triple, SHA-256 download, archive traversal safety, and SSD config/env preparation**

Cover:
- `get_magnitude_host_triple(system, machine)` across Windows/Linux/macOS x64 & ARM64.
- `find_magnitude_binary(custom_path)` priority: explicit file/dir > `ZIGGART_MAGNITUDE_PATH` > `bin/magnitude/current` > `bin/magnitude/magnitude(.exe)` > `PATH`.
- `download_magnitude_runtime(...)` with mocked HTTPS release + `magnitude-release.json`:
  - Happy path: downloads `magnitude-cli-only-<host>.tar.gz`, verifies SHA-256 and byte length, safe-extracts, promotes atomically to `<dest>/<version>/` and writes `<dest>/current`.
  - Rejects SHA-256 mismatch and leaves no `current` pointer.
  - Rejects byte-size mismatch.
  - Rejects `../` path traversal archive entries.
  - Rejects non-allowlisted download hosts.
- `prepare_magnitude_env(ssd_models_dir, local_gguf_dir)`:
  - Creates `<ssd_root>/.magnitude/config.json` with `autoDownloadUpdates: false`, `modelsDirectory`, and local GGUF folders without clobbering existing user keys.
  - Scopes `USERPROFILE` / `HOME` to `ssd_root` while preserving critical OS/CUDA env vars.

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_magnitude_backend.py -v`  
Expected: FAIL (`ModuleNotFoundError: No module named 'magnitude_backend'`).

**Step 3: Implement Part 1 of `magnitude_backend.py`**

Implement:
- `MagnitudeBackendError`
- `DEFAULT_MAGNITUDE_BIN_DIR` (`<repo>/bin/magnitude`)
- `DEFAULT_MAGNITUDE_PORT = 10100`
- `MAGNITUDE_CATALOG_PRESETS` (ordered dict of curated MoE dropdown labels -> `{id, modalities, description}`)
- `get_magnitude_host_triple()`
- `find_magnitude_binary()`
- `download_magnitude_runtime()` (reusing archive path safety & strict SHA-256 + byte-length verification + lock + atomic staging)
- `resolve_ssd_root()` & `prepare_magnitude_env()`

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_magnitude_backend.py -v`  
Expected: PASS.

---

### Task 2: Managed Magnitude Server Lifecycle, Model Pull & Unload (`magnitude_backend.py`)

**Files:**
- Modify: `magnitude_backend.py`
- Test: `tests/test_magnitude_backend.py`

**Step 1: Write failing tests for managed `magnitude serve`, external server reuse, `models pull`, disk-space guard, and `unload_mode` (`stop_model`, `stop_server`, `keep_warm`)**

Cover:
- `ManagedMagnitudeRuntime.ensure_server_running()`:
  - Reuses an already-healthy server on `127.0.0.1:10100` (`owns_process == False`).
  - Spawns `[bin, "serve"]`, polls `/health` until 200 (`owns_process == True`), drains stdout/stderr into bounded ring buffer.
  - Raises `MagnitudeBackendError` with stderr tail if child process exits early.
- `ManagedMagnitudeRuntime.ensure_model_available(model_id, auto_pull=...)`:
  - Returns matched model info (`id`, `input_modalities`) directly if already present in `/inference/v1/models`.
  - Runs `[bin, "models", "pull", model_id]` when missing and `auto_pull=True`, then re-queries `/inference/v1/models`.
  - Raises clear error if free disk space on `ssd_root` is `< 4 GiB` before pull.
  - Raises clear error listing available models when missing and `auto_pull=False`.
- `ManagedMagnitudeRuntime.unload(unload_mode=..., force_stop_server=...)`:
  - `stop_model`: invokes `[bin, "models", "stop", model_id]`, keeps managed daemon alive unless `force_stop_server=True`.
  - `stop_server`: invokes `models stop` and terminates managed process (`terminate` -> `wait` -> `kill`).
  - `keep_warm`: no-op unless `force_stop_server=True`.
  - Never kills an external user server (`owns_process == False`).

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_magnitude_backend.py -v`  
Expected: FAIL (`AttributeError` / missing `ManagedMagnitudeRuntime`).

**Step 3: Implement `ManagedMagnitudeRuntime` and singleton `MAGNITUDE_RUNTIME` in `magnitude_backend.py`**

Include `probe_health()`, `fetch_served_models()`, `model_supports_vision()`, `ensure_server_running()`, `ensure_model_available()`, `unload()`, and `get_runtime_status()`.

**Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_magnitude_backend.py -v`  
Expected: PASS.
Commit: `feat(magnitude): add portable runtime auto-downloader and managed server backend`

---

### Task 3: Integrate `backend="magnitude"` into `embedded_model.py`

**Files:**
- Modify: `embedded_model.py` (`ModelConfig`, `EmbeddedModelManager._active_openai_url`, `_is_compatible_loaded_config`, `load`, `_start_magnitude_server`, `chat`, `unload`)
- Test: `tests/test_magnitude_nodes.py`

**Step 1: Write failing tests for `EmbeddedModelManager` with `backend="magnitude"`**

Cover:
- `ModelConfig(backend="magnitude", ...).uses_local_vram is True`.
- `EmbeddedModelManager.load()` evicts ComfyUI VRAM (`release_comfy_vram`) and calls `MAGNITUDE_RUNTIME` without attempting `read_gguf_metadata` on non-GGUF catalog IDs.
- `EmbeddedModelManager.chat()` routes through `_chat_openai_compatible` with streaming and rejects image messages cleanly when the loaded Magnitude model is text-only (`input_modalities == ["text"]` or known text-only preset like `deepseek-v4.1-flash`).
- `EmbeddedModelManager.unload()` delegates to `MAGNITUDE_RUNTIME.unload(unload_mode=...)` and clears `_config` / `_server_base_url`.

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_magnitude_nodes.py -v`  
Expected: FAIL.

**Step 3: Implement minimal `backend="magnitude"` hooks in `embedded_model.py`**

- Add optional frozen fields with safe defaults to `ModelConfig`:
  - `magnitude_path: str = ""`
  - `magnitude_ssd_dir: str = ""`
  - `magnitude_local_gguf_dir: str = ""`
  - `magnitude_auto_download: bool = True`
  - `magnitude_auto_pull: bool = True`
  - `magnitude_unload_mode: str = "stop_model"`
- Track `self._magnitude_active: bool = False`, `self._magnitude_modalities: tuple[str, ...] = ()`, `self._magnitude_resolved_model: str = ""`.
- Update `_active_openai_url()`, `_is_compatible_loaded_config()`, `load()`, `chat()` (text-only modality check + `api_model` resolution), and `unload()`.

**Step 4: Run tests to verify pass and commit**

Run: `pytest tests/test_magnitude_nodes.py tests/test_nodes.py -v`  
Expected: PASS.
Commit: `feat(vlm): integrate managed Magnitude backend into EmbeddedModelManager`

---

### Task 4: Create `ZiggartMagnitudeMoELoader`, `ZiggartMagnitudeChatVision`, HTTP Route & Registration

**Files:**
- Create: `magnitude_nodes.py`
- Modify: `__init__.py`
- Test: `tests/test_magnitude_nodes.py`

**Step 1: Write failing tests for `ZiggartMagnitudeMoELoader`, `ZiggartMagnitudeChatVision`, and `__init__.py` registration**

Cover:
- `ZiggartMagnitudeMoELoader.INPUT_TYPES()` & `create_config()` for curated presets, `custom_model_id` precedence, `[Custom / Local GGUF / HuggingFace Repo]` validation error when `custom_model_id` is empty, and `GGUF_VL_MODEL` return type.
- `ZiggartMagnitudeChatVision`:
  - Pure text chat (no `image` connected) returning `(response, thinking, history_json, stats_json)`.
  - Vision chat (`image` tensor connected) encoding PNG/JPEG base64 `image_url` payloads (up to 4 batch frames).
  - Extracting `<think>...</think>` and Gemma `<|channel>thought...<channel|>` cleanly into `thinking` while keeping `response` clean.
  - Multi-turn `conversation_id` persistence across calls + `reset_history=True` clearing history.
  - Connected `prompt_bundle` (from `ZiggartGGUFVisionPromptTemplates`) applying system prompt, thinking mode, `reasoning_effort`, and sampling parameters when `use_bundle_sampling=True`.
  - Guaranteed `MODEL_MANAGER.unload()` in `finally:` when `unload_after_run=True` (including when `chat()` raises).
- `NODE_CLASS_MAPPINGS` and `NODE_DISPLAY_NAME_MAPPINGS` in `__init__.py` include both nodes.

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_magnitude_nodes.py -v`  
Expected: FAIL (`ModuleNotFoundError: No module named 'magnitude_nodes'`).

**Step 3: Implement `magnitude_nodes.py` and register in `__init__.py`**

- Implement `extract_thinking_and_response(raw_text: str) -> tuple[str, str]` cleanly handling `<think>`, `<thought>`, `<|channel>thought...<channel|>`, and `<answer>`.
- Implement `ZiggartMagnitudeMoELoader`, `ZiggartMagnitudeChatVision`, and `GET /ziggart/magnitude/models` route (protected by `require_local_or_token`).
- Wire `magnitude_nodes` into `__init__.py`.

**Step 4: Run tests to verify pass and commit**

Run: `pytest tests/test_magnitude_nodes.py -v`  
Expected: PASS.
Commit: `feat(nodes): add ZiggartMagnitudeMoELoader and ZiggartMagnitudeChatVision nodes`

---

### Task 5: Update `vlm_prompt_templates.py` with Latest Frontier Magnitude MoE Presets

**Files:**
- Modify: `vlm_prompt_templates.py`
- Modify: `tests/test_vlm_prompt_templates.py`

**Step 1: Update `tests/test_vlm_prompt_templates.py` with the 5 new expected presets and verify RED**

Add to `EXPECTED_MODELS`:
- `"Qwen3.8-Flash-Next (180B-A6B)"`
- `"Nemotron-3.5-Super-VL (120B-A12B)"`
- `"GLM-5.3-Flash (321B-A18B)"`
- `"Inkling-2-Small"`
- `"DeepSeek-V4.1-Flash (Text-Only MoE)"`

Run: `pytest tests/test_vlm_prompt_templates.py -v`  
Expected: FAIL (count 20 vs 25, missing keys).

**Step 2: Add the 5 new presets to `VLM_PROMPT_TEMPLATES` in `vlm_prompt_templates.py`**

Each preset includes tuned Thinking & Non-Thinking Krea 2 prompts (`system`, `user`), all 8 official sampling parameters (`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `presence_penalty`, `max_tokens`, `context_size`), `family`, `supports_native_thinking`, and concise `notes`.

**Step 3: Run tests to verify pass and commit**

Run: `pytest tests/test_vlm_prompt_templates.py -v`  
Expected: PASS.
Commit: `feat(templates): add frontier Magnitude MoE presets to VLM prompt templates`

---

### Task 6: Documentation & Full Repository Verification

**Files:**
- Modify: `README.md` (document the 2 new nodes + updated 25 VLM templates count)

**Step 1: Update `README.md` node table and feature summary**

**Step 2: Run full repository test suite**

Run: `pytest -q`  
Expected: 100% pass, 0 failures.

**Step 3: Commit docs update**

Commit: `docs: document Magnitude MoE loader, chat/vision node, and updated templates`
