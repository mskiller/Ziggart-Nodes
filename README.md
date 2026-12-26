# Ziggart Nodes for ComfyUI (`v1.15.1`)

A complete collection of **78 local, in-process & API-hybrid ComfyUI nodes** plus a **direct OpenAI-compatible HTTP/SSE VLM & Studio Discovery API (`/ziggart/v1/chat/completions`, `/ziggart/capabilities`, `/ziggart/artifacts/*`)** combining:
- **Zero-Freeze 700+ MB Wildcard & Canonical Theme Engines** (Way A + Way C architectures + **`🎲 Pre-Generate Prompt (Test Without Queue)`** UI button + Token Inspector/Compressor)
- **Krea2 (`Qwen3VL-4B` CLIP) Prompt Director & Regional Conditioning Suite** (Modular & All-in-One Theme/Universe context, Trio/Ensemble Director, Interactive 2D Spatial Layout BBox Designer, Regional Conditioning Composer, Head-to-Toe 28-Section Anatomy Character Creator with per-section `[None]` & View Presets, 1:1 Character-Outfit linking, and automatic 9-zone Outfit $\rightarrow$ Anatomy occlusion filtering)
- **GGUF, Magnitude SSD-Tiered MoE & OpenAI-Compatible Vision-Language Models (VLMs)** via `llama-cpp-python` (automatic GGUF architecture inspection & handler dispatch across **Qwen2.5/3/3.5-VL**, **Ornith-1.5-9B**, **Gemma 4**, **Inkling-2-Mini** `inkling2_loop`, `[None (Text-Only LLM)]` mode, `kv_cache_type` `f16`/`q8_0`/`q4_0`, `n_batch`, **Prefix KV-Cached Batch Vision**, and JSON-schema `response_format` reliability), **Zero-Install Portable Magnitude SSD-Tiered MoE Engine** (`ZiggartMagnitudeMoELoader` + `ZiggartMagnitudeChatVision` — auto-downloads & SHA-256 verifies portable Magnitude CLI into `bin/magnitude/`, streams frontier MoEs across GPU/RAM/NVMe SSD with automatic ComfyUI VRAM handoff), **GGUF Vision Prompt Templates (Krea2)** (`ZiggartGGUFVisionPromptTemplates` — 25 prebuilt editable VLM templates including **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next (180B-A6B)**, **Nemotron-3.5-Super-VL (120B-A12B)**, **GLM-5.3-Flash (321B-A18B)**, **Inkling-2-Small**, and **DeepSeek-V4.1-Flash** with Thinking/Non-Thinking mode, `reasoning_effort`, recommended `temperature`/`top_p`/`top_k`, penalties, `max_tokens`/`context_size`, and 1-wire `prompt_bundle` for Krea 2 `Qwen3-VL-4B`), **Managed Local `llama-server` Fallback** (with automatic `ggml-org/llama.cpp` `b12774+` Windows CUDA binary download into gitignored `bin/llama.cpp/`), or **OpenAI-Compatible HTTP Endpoints** (`ZiggartOpenAIVLMLoader` for Ollama, LM Studio, `llama-server`, vLLM, and OpenAI APIs), **Streaming Interactive Vision Prompt Review & Multi-Turn Chat Gate** (live token streaming, **Stop**, **Reset Context**, **Diff**, and **Region-Pinning** crop zoom), **Single-Load Batch Folder Vision Captioner** (`ZiggartBatchFolderVisionCaptioner` with presets, verbosity & `.ziggart_batch_manifest.json` resume), **Iterative Vision Prompt Reviser & Gate**, **Folder Image Batch & Queue Loader** (1-click `"▶️ Queue All Remaining Images (1-by-1)"`), **Vision Single-Line TXT & Wildcard Saver** (`1 prompt = 1 line`, `0 empty lines`), and **Dataset Caption Curator & Trigger Injector** (LoRA trigger injection, VLM boilerplate stripping, token budget QA & visual contact sheet)
- **WeVisOne-VL Open-Vocabulary Visual Grounding & Contour Silhouette Matting**
- **Krea 2 Turbo** High-Resolution Detailing, **Autonomous Closed-Loop Self-Healing Detailer**, **Reinhard Color & Frequency Matcher**, and **Tiled Upscaling**
- **RTX 3070 Ti (8GB–16GB VRAM) 3D Generation Suite**: **`speridlabs/idol` Image-to-Gaussian Splat (`.ply`)**, **Gaussian-to-Mesh (`.glb`/`.obj`)**, **SPAR3D**, **Hunyuan3D-2mini**, **Direct3D-V3 (INT8 Triton & Multiview High-Detail Mesh Refinement)**, and **360° Turntable Rendering**
- **3D VRM Avatar, HairDeck & Live Webcam Mocap ("Replace Me!") Suite (`Ziggart/3D/Avatar`)**: One-time automatic model downloader & permanent disk cache (`ComfyUI/models/3d/ziggart_avatars/`), 2D Canonical T-Pose & Hair Splitter, **HairDeck** 3D Hair Cards & Spring-Bone physics generator, 25-Bone VRM Humanoid Auto-Rigger, 20-Morph Facial BlendShape & Viseme Builder, VRM 1.0 / 0.x Assembler, Fun Physics/Props/Emote Configurator, and **Interactive 3D VRM Pose Editor & 60 FPS Live Webcam Mocap Studio**
- **FlowHMR 3D Video & Webcam Mocap Pipeline (`Ziggart/3D/Mocap`)**: Recover physically plausible 3D motion from loaded video or live webcams via **FlowHMR** (0.46B generative flow matching with GRPO physics reinforcement learning), featuring 52 SMPL-H joint to 25-bone VRM Humanoid retargeting, ground contact locking ($Y \ge 0$), temporal EMA smoothing, synchronized multi-pass video generation (`RGB`, `MASK`, `DEPTH`, `NORMAL`, `OPENPOSE`), and full 17-joint `.bvh` (54 channels/frame), `.npz`, and `.json` export
- **Dynamic System Attention Selector (`Ziggart/Model`)**: Startup detection and per-model/global switching across **SageAttention**, **FlashAttention (v2/v3)**, **xFormers**, **PyTorch SDPA** (`flash`, `mem_efficient`, `cudnn`, `math`), **Sub-Quad**, **Split**, and **Basic** attention
- **Unlimited-SVG Image-to-SVG Vectorization Suite (`Ziggart/Vector`)**: Zero-dependency native ComfyUI `CLIP` loader with HuggingFace auto-download (`jtydhr88/Unlimited-SVG-ComfyUI`), Image-to-SVG vectorization (`baidu/Unlimited-SVG`) with optional alpha-mask white compositing (`Load Image` or `ZiggartAlphaMatteAndCutout`), sampling presets, live token streaming, automatic XML truncation recovery, and a sandboxed browser-native SVG Saver & Preview node (no Cairo/resvg required)
- **BEN / BEN2 / BEN3 Background Removal (`Ziggart/Detector`)**: Pure-PyTorch **PramaLLC BEN** (Apache-2.0), **BEN2** (MIT), and **BEN3** (MIT, DINOv3 multi-hypothesis segmentation) nodes with automatic weight caching into `ComfyUI/models/rembg/`, optional GPU blur-fusion foreground color refinement & edge defringing, RGBA/solid/chroma compositing, and `ben_gpu` integration inside `ZiggartAlphaMatteAndCutout`

---

## Included Nodes (78 Nodes)

| Display Name | Internal Class | Category | Purpose |
| :--- | :--- | :--- | :--- |
| **Ziggart Fast Wildcard Processor** | `ZiggartWildcardProcessor` | `Ziggart/Wildcards` | **(Way C1)** Ultra-fast drop-in replacement for `ImpactWildcardProcessor` with byte-offset YAML indexing, $O(1)$ `.txt` lookup, `select_to_add_wildcard` dropdown, and **`🎲 Pre-Generate Prompt (Test Without Queue)`** button. |
| **Ziggart Wildcard Processor (All-in-One Pillars & Mixed)** | `ZiggartWildcardProcessorAllInOne` | `Ziggart/Wildcards` | **(Way A)** All-in-one wildcard processor with 6 dedicated `Collection/` Pillar & Mixed dropdowns + `wildcard_text` + **`🎲 Pre-Generate Prompt`** button. |
| **Ziggart Collection Scene Builder** | `ZiggartCollectionSceneBuilder` | `Ziggart/Wildcards` | **(Way C2)** Modular visual scene composer organized around `Collection/` folders (`Macro/YAML/Themes`, `Character/Anatomy`, `Outfit/Pose`, `Environment/Vehicle`, `Style/Camera/Lighting`, and `Mixed`). |
| **Ziggart Fast Wildcard Encode (LoRA)** | `ZiggartWildcardEncode` | `Ziggart/Wildcards` | Expands wildcards, extracts & loads `<lora:name:model_w:clip_w>` tags, encodes `BREAK`-separated segments into `CONDITIONING`, and includes **`🎲 Pre-Generate Prompt`**. |
| **Ziggart Canonical Theme & Character-Outfit Resolver** | `ZiggartCanonicalThemeResolver` | `Ziggart/Wildcards` | Reads `Character-Outfits.json` inside `Collection/Themes/*/` to pair characters (`Single`, `Duo`, `Trio`) with their authentic canonical outfits and matching theme environment/style. |
| **Wildcard-to-VLM Prompt Harmonizer** | `ZiggartWildcardVLMEnhancer` | `Ziggart/Wildcards` | Uses your local GGUF LLM/VLM to rewrite stitched wildcard fragments into cohesive natural-language prose for **Krea 2 Turbo / Flux** while keeping character/outfit locks intact. |
| **Ziggart Prompt Recipe & Comparison Saver** | `ZiggartWildcardRecipeSaver` | `Ziggart/Wildcards` | Saves images (or side-by-side `Base vs Refined` comparison grids) with embedded PNG metadata (`wildcard_template`, `populated_text`, `seed`) and a `.json` recipe sidecar. |
| **Ziggart Prompt Token Inspector & Compressor (CLIP / Qwen3VL)** | `ZiggartPromptTokenInspectorAndCompressor` | `Ziggart/Wildcards` | Inspects CLIP (77-token chunks) & Qwen3VL/T5 token budgets, flags conflicting/duplicate clauses, and compacts over-budget prompts while preserving character locks. |
| **Ziggart Krea2 Theme & Universe Context** | `ZiggartThemeUniverseContext` | `Ziggart/Krea2 Prompt Director` | Selects a Theme (`Collection/Themes/*`), Universe (`Collection/Universes/*` with `source.json` branches), or `Free Crossover` context + `mood_filter` and full-prompt exclusion rules. |
| **Ziggart Krea2 Character Unit Builder (Outfit & Anatomy Filter)** | `ZiggartCharacterUnitBuilder` | `Ziggart/Krea2 Prompt Director` | Builds a Primary or Secondary Character slot with 1:1 `Canonical` / `Compatible` / `Free` / `Nude` outfit linking and automatic 9-zone Outfit $\rightarrow$ Anatomy occlusion filtering. |
| **Ziggart Krea2 Head-to-Toe Anatomy Character Creator** | `ZiggartAnatomyCharacterCreator` | `Ziggart/Krea2 Prompt Director` | Builds a character from Head to Toe across **28 anatomical sections** (`Collection/Anatomy/{Female,Male,Creature}`) where any section can be set to `[None]` or controlled via View Presets (`Front`, `Back View`, `Over-the-Shoulder`, `Portrait`, `Face Only`, `Lower Body`). |
| **Ziggart Krea2 Scene Stage (Style, Action, Env, Light, Camera)** | `ZiggartSceneStageAtmosphere` | `Ziggart/Krea2 Prompt Director` | Selects and resolves pure `(style)`, `(action / duo interaction)`, `(environment)` (including `ziggart/Env/*`), `(lighting)`, and `(camera)` components across `Collection/`, `ziggart/`, `jff/`, and `Encours/`. |
| **Ziggart Krea2 Prompt Assembler (Qwen3VL-4B)** | `ZiggartKrea2PromptAssembler` | `Ziggart/Krea2 Prompt Director` | Compiles `char_1_slot`, optional `char_2_slot`, and `stage_data` into **Krea2 (`Qwen3VL-4B`)** prompts (`scoped`, `balanced`, `compact`, `rich`) with token estimation and detailer outputs. |
| **Ziggart Krea2 Master Prompt Director (All-in-One)** | `ZiggartKrea2MasterPromptDirector` | `Ziggart/Krea2 Prompt Director` | Combines Theme/Universe selection, Solo/Duo Character & Outfit Linker, automatic Anatomy Occlusion filtering, Scene Stage, Krea2 compilation, and **`🎲 Pre-Generate Prompt`** into a single node. |
| **Ziggart Krea2 Trio & Ensemble Director (3-Char + Spatial Layout)** | `ZiggartKrea2TrioEnsembleDirector` | `Ziggart/Krea2 Prompt Director` | Assembles up to 3 Character Slots (`char_1`, `char_2`, `char_3`) + optional Companion/Prop + Scene Stage into a structured Krea2 prompt and outputs a `ZIGGART_SPATIAL_LAYOUT`. |
| **Ziggart Spatial Layout & BBox Designer (Interactive Regions)** | `ZiggartSpatialLayoutDesigner` | `Ziggart/Krea2 Prompt Director` | Interactive 2D Bounding Box Designer (up to 4 regions with mouse drag/resize canvas widget) outputting `ZIGGART_SPATIAL_LAYOUT` (connects optionally to `ZiggartRegionalConditioningComposer`), `ZIGGART_BBOX`, and a color-coded preview image. |
| **Ziggart Regional Conditioning Composer (Multi-Char Masking)** | `ZiggartRegionalConditioningComposer` | `Ziggart/Krea2 Prompt Director` | Eliminates multi-character attribute bleeding by encoding `base_scene_prompt` + `char_1..3_prompt` into feathered spatially masked ComfyUI `CONDITIONING` (uses `spatial_layout` when connected, or built-in `layout_preset` when disconnected). |
| **Detailers Krea2** | `ZiggartDetailerKrea2` | `Ziggart/Detailer` | Open-vocabulary object detection (**WeVisOne-VL**) paired with high-resolution **Krea 2 Turbo** resampling, latent noise masking, and Gaussian feathered blending. |
| **Detailers Krea2 (VLM Auto-Prompt)** | `ZiggartAutoPromptDetailer` | `Ziggart/Detailer` | Detects target zones, uses the VLM to write a custom micro-prompt for each individual crop while in VRAM, unloads once, and refines every crop with Krea 2 Turbo. |
| **Multi-Character Grounded Krea2 Detailer** | `ZiggartMultiSubjectDetailer` | `Ziggart/Detailer` | Locates up to 3 distinct subjects/characters with WeVisOne-VL and refines each subject crop with Krea 2 Turbo using its own dedicated character prompt. |
| **Ziggart Closed-Loop Self-Healing Detailer (Iterative Krea2)** | `ZiggartClosedLoopSelfHealingDetailer` | `Ziggart/Detailer` | Autonomous `1..max_iterations` self-healing loop: scores each crop (`1–10`), skips crops already `>= target_score`, iteratively resamples failing crops with contour matting & color lock, and retains the highest-scoring pass. |
| **Ziggart Color & Frequency Matcher (Reinhard Tone Lock)** | `ZiggartColorAndFrequencyMatcher` | `Ziggart/Detailer` | Eliminates skin-tone shifts and lighting seams after high-denoise passes using perceptual Reinhard color transfer and frequency-separated detail blending. |
| **Krea2 VLM Smart Tile Upscaler** | `ZiggartSmartTileUpscaler` | `Ziggart/Detailer` | Overlapping tiled upscaler (1.0×–4.0×) with optional per-tile VLM captioning (preventing background hallucinations) or fast pure-Krea2 tiled upscaling. |
| **GGUF Vision Prompt** | `ZiggartGGUFVisionPrompt` | `Ziggart/LLM` | Multimodal prompt generation, image analysis (`caption_preset`, `verbosity`), pure text-only LLM mode (`[None (Text-Only LLM)]`, optional `image`), dedicated `json_schema` widget (plus `prompt_bundle` `json_schema`), specialist passes (Composition, Subject, Style), and `vision_session` export for interactive review. |
| **GGUF Vision Prompt Templates (Krea2)** | `ZiggartGGUFVisionPromptTemplates` | `Ziggart/LLM` | Prebuilt, live-editable System/User Prompt & official sampling templates (`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `presence_penalty`, `max_tokens`, `context_size`, `reasoning_effort`) for **27 popular GGUF & Magnitude MoE VLMs** (including **NemoChonk-Nano-95B-A7B (Mistral 5 MoE)**, **Muse-Glimmer-1.5-30B**, **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next (180B-A6B)**, **Nemotron-3.5-Super-VL (120B-A12B)**, **GLM-5.3-Flash (321B-A18B)**, **Inkling-2-Small**, and **DeepSeek-V4.1-Flash**, Thinking & Non-Thinking) optimized for **Krea 2 (`Qwen3-VL-4B` CLIP)**, with 1-wire `prompt_bundle` pipe into `GGUF Vision Prompt` or `Ziggart Magnitude Chat & Vision`. |
| **GGUF VLM Loader** | `ZiggartGGUFVLMLoader` | `Ziggart/LLM` | Reusable `GGUF_VL_MODEL` configuration node shared across all Ziggart VLM & Detailer nodes, with `[None (Text-Only LLM)]` mode, `kv_cache_type` quantization (`f16`/`q8_0`/`q4_0`), `n_batch`, prefix caching, and optional `draft_model` dropdown / `speculative_dflash` (`draft-dflash` / `draft-dflash2`) speculative decoding. |
| **Ziggart Magnitude MoE Loader (SSD Auto-Install)** | `ZiggartMagnitudeMoELoader` | `Ziggart/LLM` | Zero-install portable Magnitude SSD-tiered MoE loader (`backend="magnitude"`): auto-downloads & SHA-256 verifies Magnitude into `bin/magnitude/`, stores large MoEs on your chosen NVMe SSD, includes curated presets (**Qwen4 35B-A3B**, **Gemma 4 26B-A4B**, **Qwen3.8 Flash Next 180B-A6B**, **Nemotron 3.5 Super VL 120B-A12B**, **GLM-5.3 Flash 321B-A18B**, **Inkling 2 Small**, **DeepSeek V4.1 Flash**, **NemoChonk-Nano 95B-A7B Uncensored Q4**, and **Muse-Glimmer 1.5 30B Uncensored**), includes a **`🔍 Scan Folder for Local Models`** button + **`📂 Pick Local Model`** dropdown (grouping split GGUFs & pairing `mmproj` files automatically), registers local folders via `magnitude models folders add`, manages `magnitude serve` & VRAM handoff, and outputs a drop-in `GGUF_VL_MODEL`. |
| **Ziggart Magnitude Chat & Vision** | `ZiggartMagnitudeChatVision` | `Ziggart/LLM` | Streamlined standalone Chat & Vision node for Magnitude MoEs (or any Ziggart VLM loader): pure text chat or multimodal vision (up to 4 frames), `<think>` / Gemma / ATEM reasoning separation, multi-turn `conversation_id` memory, `prompt_bundle` integration, `vision_session` export for interactive Review & Chat, and automatic VRAM unloading. |
| **Ziggart OpenAI-Compatible VLM Loader (API / Ollama / LM Studio)** | `ZiggartOpenAIVLMLoader` | `Ziggart/LLM` | Builds a drop-in `GGUF_VL_MODEL` handle pointing to any OpenAI-compatible HTTP endpoint (Ollama, LM Studio, `llama-server`, vLLM, OpenAI API) with SSE streaming and JSON schema support. |
| **Ziggart Batch Folder Vision Captioner** | `ZiggartBatchFolderVisionCaptioner` | `Ziggart/LLM` | Captions an entire folder of images in one single execution pass without reloading the model (`chat_batch`), supporting `caption_preset`, `verbosity`, atomic `.txt` sidecars, master `.txt`, and `.ziggart_batch_manifest.json` resume. |
| **GGUF Vision Prompt Review & Chat** | `ZiggartGGUFVisionPromptChatGate` | `Ziggart/LLM` | Pauses workflow execution after **GGUF Vision Prompt** or **Ziggart Magnitude Chat & Vision** with an inline + expandable modal UI to **Ask / Discuss** details with the VLM, **Refine Prompt** over unlimited turns, or chat naturally in **`chat_mode = "free_chat"`** (vision or text-only), manually edit & **Undo** versions, and release VRAM on **Continue**. |
| **GGUF Vision Prompt Reviser** | `ZiggartGGUFVisionPromptReviser` | `Ziggart/LLM` | Compares `original_image` vs `generated_image` against `current_prompt`, diagnoses discrepancies, and outputs a corrected `revised_prompt`, `diff_report`, `fidelity_score`, and `needs_revision` gate. |
| **Ziggart Prompt Revision Gate** | `ZiggartPromptRevisionGate` | `Ziggart/LLM` | Loop helper that selects `revised_prompt` while `needs_revision` is `True` (or locks in `current_prompt` once converged) and accumulates `diff_report` history across passes. |
| **Ziggart Folder Image Batch & Queue Loader** | `ZiggartFolderImageQueueLoader` | `Ziggart/LLM` | Scans a folder of images (`.jpg`, `.png`, `.webp`, etc.), reports how many queues are needed (`🔍 Scan Folder & Count Queues`), increments `image_index` one-by-one, and includes a 1-click **`▶️ Queue All Remaining Images (1-by-1)`** button. |
| **Ziggart Vision Prompt TXT & Wildcard Line Saver** | `ZiggartVisionPromptTxtSaver` | `Ziggart/LLM` | Receives Vision prompt outputs, optionally flattens multi-line/Markdown descriptions into a single clean line (`flatten_to_single_line`, `clean_markdown_formatting`), skips duplicates, and appends 1 line per pass into a master `.txt` file (`0 empty lines`) + optional `<image_name>.txt` sidecars. |
| **Ziggart Dataset Caption Curator & Trigger Injector (LoRA / Krea2)** | `ZiggartDatasetCaptionCuratorAndTriggerInjector` | `Ziggart/LLM` | Batch Dataset Caption Curator, LoRA Trigger Word Injector & Token Budget QA Inspector: strips VLM boilerplate (`"In this image..."`), injects prefix/suffix trigger words idempotently, applies find/replace & banned-phrase rules, audits CLIP/Qwen3VL token budgets, and renders a color-coded visual QA Contact Sheet (`IMAGE`) + JSON report. |
| **GGUF Quality & Anatomy Critic** | `ZiggartVLMImageCritic` | `Ziggart/LLM` | Scans generated images for defects (hands, eyes, anatomy, text, artifacts), outputting defect boxes, masks, repair prompts, and a pass/fail boolean gate. |
| **GGUF Mask-Aware Inpaint Prompter** | `ZiggartVLMInpaintPrompter` | `Ziggart/LLM` | Highlights a user `MASK` on the scene and uses the VLM to generate a lighting- and style-harmonized inpaint prompt + crop coordinates. |
| **WeVisOne-VL Detector** | `ZiggartWeVisOneDetector` | `Ziggart/Detector` | Standalone open-vocabulary grounding node outputting bounding-box previews, masks, cropped patches, and `bboxes_json`. |
| **Ziggart Contour Mask Refiner (Silhouette Matting)** | `ZiggartContourMaskRefiner` | `Ziggart/Detector` | Refines rectangular bounding boxes (`bboxes_json` or `ZIGGART_BBOX`) into tight subject-contour alpha masks using border-background contrast, Sobel edge energy, and morphological closing. |
| **BBox Crop** | `ZiggartCropByBBox` | `Ziggart/Detector` | Extracts mod-8 padded, resolution-standardized crops from `bboxes_json` and outputs a `ZIGGART_STITCH_PIPE` for custom ComfyUI workflows. |
| **BBox Feathered Stitch** | `ZiggartStitchByBBox` | `Ziggart/Detector` | Blends externally processed crops back into their original locations using `ZIGGART_STITCH_PIPE` and Gaussian alpha feathering (or optional `custom_crop_masks` from `ZiggartContourMaskRefiner`). |
| **Idol Image to 3D Gaussian Splat (PLY)** | `ZiggartIdolImageToGaussian` | `Ziggart/3D` | Generates 3D Gaussian Splats (`.ply`, up to 1,048,576 Gaussians) from a single image using **`speridlabs/idol`** (`~7.2 GB` peak VRAM, auto-evicts ComfyUI VRAM, with automatic `PedroMarinhoDev/Idol-ComfyUI` weights downloading and floater pruning). |
| **Idol Image Preprocess (Synthetic / Real Crop)** | `ZiggartIdolPreprocess` | `Ziggart/3D` | Preprocesses input images for Idol/TripoSplat: foreground alpha matting, square padding, and synthetic (1.2× tight crop) vs real photo (1.7× contextual crop) framing onto a 1024×1024 canvas. |
| **Idol Predicted Input Camera Extractor** | `ZiggartIdolInputCamera` | `Ziggart/3D` | Extracts camera azimuth, elevation, FOV, and distance predicted by Idol to align downstream 3D turntable rotations with the input camera perspective. |
| **Idol Gaussian Splat Floater Pruner** | `ZiggartIdolPruneSplat` | `Ziggart/3D` | Filters out near-transparent / low-opacity floaters from 3D Gaussian Splats (`.ply` or `ZIGGART_GSPLAT`) to eliminate haze and artifacts. |
| **3D Model Auto-Downloader & Cache Manager** | `Ziggart3DModelDownloader` | `Ziggart/3D` | Inspects and automatically downloads weights for Idol fp16/fp32, TripoSplat DINOv3 + Flux2 VAE, and BiRefNet into persistent ComfyUI model directories. |
| **Convert Idol Gaussian Splat to 3D Mesh (GLB/OBJ)** | `ZiggartGaussianToMesh` | `Ziggart/3D` | Converts `ZIGGART_GSPLAT` or `.ply` Gaussian Splats into watertight/smoothed polygon 3D meshes (`.glb`, `.obj`, `.ply`) with vertex colors and normals. |
| **SPAR3D Image to 3D Mesh (Fast 7GB VRAM)** | `ZiggartSPAR3DImageToMesh` | `Ziggart/3D` | Generates UV-unwrapped textured 3D meshes (`.glb`) + intermediate point clouds (`.ply`) in ~1–2s using Stability AI's **SPAR3D** with `low_vram_mode=True` (`~7.0 GB` VRAM). |
| **Hunyuan3D-2mini Image to 3D Mesh (GLB)** | `ZiggartHunyuan3DImageToMesh` | `Ziggart/3D` | Generates high-sharpness 3D meshes (`.glb`) using **Hunyuan3D-2mini (0.6B, ~5.5 GB VRAM)** and sequentially unloads Shape before running optional PBR Paint. |
| **Direct3D-V3 Refine Mesh (High-Detail 8GB VRAM)** | `ZiggartDirect3DV3Refine` | `Ziggart/3D` | Latent-free native SDF voxel mesh refinement (`512`/`1024`/`1536`) using **DreamTechAI/Direct3D-V3** & **@MostAadTech** `Direct3D-V3-int8` (`W8G32`, ~5.9 GB total / ~1.31 GiB per stage) with fused Triton INT8 kernels, Sparse Dual Contouring (`sharp_edges`), and coarse-to-refined color transfer / sequential `hunyuan3d_paint`. |
| **Direct3D-V3 Refine Mesh Multiview (6-View)** | `ZiggartDirect3DV3RefineMultiview` | `Ziggart/3D` | Multiview Direct3D-V3 refinement blending up to 6 views (`front`, `back`, `left`, `right`, `top`, `bottom`) weighted by coarse-mesh patch normals with `multiview_speed` (`fast` shared-uncond / `standard`). |
| **3D Gaussian / Mesh Turntable Renderer** | `Ziggart3DTurntableRenderer` | `Ziggart/3D` | Renders 360° turntable `IMAGE` and `MASK` batches from `ZIGGART_GSPLAT`, `ZIGGART_MESH`, `ply_path`, or direct `.glb`/`.obj` `mesh_path`. |
| **3D Turntable Animated GIF Saver (Discord Ready)** | `Ziggart3DTurntableGifSaver` | `Ziggart/3D` | Converts 3D turntable frame batches into optimized animated GIFs (with ping-pong, background transparency, and Discord size optimization). Outputs both `IMAGE` frame tensors and `gif_path` string for instant Discord webhook sending. |
| **Avatar 3D Model Auto-Downloader & Cache Manager** | `ZiggartAvatarModelDownloader` | `Ziggart/3D/Avatar` | Automatically downloads 3D Avatar models (`HairDeck`, `Make-It-Animatable`, `UniRig`, `BiRefNet`) on first run into `ComfyUI/models/3d/ziggart_avatars/` and keeps them permanently cached on disk. |
| **Avatar 2D Canonical T-Pose & Hair Splitter** | `ZiggartAvatarCanonicalPrep` | `Ziggart/3D/Avatar` | Segments character hair vs. body, suppresses draping shoulder hair on the body reference image (preventing fused 3D neck/shoulder geometry), and outputs `body_ready_image`, `hair_source_image`, `hair_mask`, and `head_crop_image`. |
| **HairDeck 3D Hair Cards & Spring-Bone Generator** | `ZiggartHairDeckGenerator` | `Ziggart/3D/Avatar` | Generates stylized 3D Hair Cards (`.glb` + `ZIGGART_HAIR`) and hierarchical VRM Spring-Bone physics chains (`anime_layered`, `long_flowing`, `twin_tails`, `short_spiky`) with automatic weight caching. |
| **Avatar 3D Humanoid Auto-Rigger (MIA / UniRig / Geometric)** | `ZiggartAutoRigger` | `Ziggart/3D/Avatar` | Fits a 25-bone VRM Humanoid skeleton (`hips`, `spine`, `chest`, `head`, `eyes`, `jaw`, arms, legs), 4-bone smooth skinning weights (`JOINTS_0`, `WEIGHTS_0`), and glTF 2.0 Inverse Bind Matrices to any `ZIGGART_MESH`. |
| **Avatar Facial BlendShapes & Viseme Builder** | `ZiggartFacialBlendshapeBuilder` | `Ziggart/3D/Avatar` | Adds 20 standard VRM 0.x/1.0 facial morph targets: lip-sync visemes (`aa`, `ih`, `ou`, `ee`, `oh`), eye blinks (`blink`, `blinkLeft`, `blinkRight`), gaze, emotions, and cartoon morphs (`anime_shock_eyes`, `puff_cheeks`, `chibi_big_head`). |
| **Avatar VRM 1.0 / GLB Assembler & SpringBone Linker** | `ZiggartVRMAssembler` | `Ziggart/3D/Avatar` | Merges the rigged character body, HairDeck 3D hair cards + Spring-Bones, and optional 3D accessories into a self-contained `.vrm` or `.glb` file (`VRMC_vrm`, `VRMC_springBone`, and `VRM 0.x` metadata). |
| **Avatar Fun Physics, Props & Emote Configurator** | `ZiggartAvatarFunFX` | `Ziggart/3D/Avatar` | Configures interactive physics presets (`Bouncy Anime`, `Zero-Gravity Space Hair`, `Bobblehead Chibi`, `Wind Tunnel`), 3D props (`cat_ears`, `angel_halo`, `cyber_visor`, `demon_horns`), and webcam gesture emotes. |
| **Interactive 3D VRM Pose Editor & Live Webcam Mocap** | `ZiggartVRMPoseAndMocapStudio` | `Ziggart/3D/Avatar` | Interactive 3D viewport widget + **60 FPS Live Webcam & Mic Mocap ("Replace Me!")** with Pop-Out Broadcast Window for OBS/Discord/Zoom, outputting synchronized `IMAGE`, `MASK`, `DEPTH`, `NORMAL`, and `OPENPOSE` passes. |
| **FlowHMR 3D Mocap Model Loader & Cache Manager** | `ZiggartFlowHMRModelLoader` | `Ziggart/3D/Mocap` | Downloads and manages FlowHMR (`Motius-FlowHMR-Base` / `FlowHMR-Latest` GRPO physics-refined) weights, caching under `models/3d/ziggart_mocap/`. |
| **FlowHMR Webcam Live Stream & Video Buffer** | `ZiggartFlowHMRWebcamCapture` | `Ziggart/3D/Mocap` | Captures webcam video buffer directly via OpenCV or interactive browser recording into ComfyUI `IMAGE` batch tensors for mocap extraction. |
| **FlowHMR Video-to-Mocap 3D Motion Extractor** | `ZiggartFlowHMRVideoExtractor` | `Ziggart/3D/Mocap` | Runs FlowHMR flow matching on video/webcam frames to extract 52-joint SMPL-H motion and physically grounded 3D root trajectory without foot sliding. |
| **FlowHMR Mocap to VRM 25-Bone Retargeter** | `ZiggartMocapRetargetVRM` | `Ziggart/3D/Mocap` | Retargets 52 SMPL-H joints to Ziggart's 25-bone VRM Humanoid hierarchy, with ground contact locks, in-place vs full root motion, and temporal smoothing. |
| **Avatar 3D FlowHMR Mocap Multi-Pass Video Drive** | `ZiggartAvatarMocapDrive` | `Ziggart/3D/Mocap` | Drives an assembled 3D Avatar (`ZIGGART_AVATAR`) with FlowHMR mocap, evaluating LBS skinning, HairDeck Verlet spring physics, and rendering synchronized multi-pass batches (`RGB`, `MASK`, `DEPTH`, `NORMAL`, `OPENPOSE`). |
| **FlowHMR 3D Mocap Exporter (BVH / NPZ / JSON)** | `ZiggartMocapExporter` | `Ziggart/3D/Mocap` | Exports extracted motion to `.bvh` (BioVision Hierarchy), `.npz`, or `.json` for direct import into Blender, Unity, Unreal Engine 5, VSeeFace, and Warudo. |
| **Ziggart Attention Selector** | `ZiggartAttentionSelector` | `Ziggart/Model` | Detects attention backends installed on the system at ComfyUI startup (`sage`, `flash`, `xformers`, `pytorch`, `sub_quad`, `split`, `basic`, `auto`) + optional sub-kernels and patches the connected `MODEL`. |
| **Ziggart Alpha Matte & Cutout (BiRefNet / BEN GPU)** | `ZiggartAlphaMatteAndCutout` | `Ziggart/Detector` | GPU `BiRefNet` or `PramaLLC BEN/BEN2/BEN3` (`ben_gpu`) foreground segmentation (with fast GPU contour-saliency fallback), color-decontamination edge defringing, optional tight subject crop, and `rgba_image` + `rgb_defringed` + `alpha_mask` + `subject_bbox_json`. |
| **Ziggart Remove Background (BEN / BEN2 / BEN3)** | `ZiggartBENRemoveBackground` | `Ziggart/Detector` | Pure-PyTorch background removal using `PramaLLC/BEN`, `PramaLLC/BEN2` (`BEN2_Base.safetensors`), or `PramaLLC/BEN3` (DINOv3 multi-hypothesis) auto-downloaded into `ComfyUI/models/rembg/`, with GPU `refine_foreground`, defringing, chunked batching, and RGBA/solid/chroma compositing. |
| **Ziggart Depth, Normal & PBR Map Baker (GPU)** | `ZiggartDepthNormalPBRMaps` | `Ziggart/3D` | Unified GPU baker for `depth_map`, tangent `normal_map`, `roughness_map`, `metallic_map`, and `ao_map`, plus optional circular Conv2d `MODEL` cloning (`enable_seamless_tiling`) for tileable textures. |
| **Ziggart Semantic Foil, Spot-UV & Emboss Plates** | `ZiggartSemanticFoilAndFinishPlates` | `Ziggart/Detailer` | Produces registration-aligned `foil_mask`, `spot_uv_mask`, and `emboss_mask` plates combining optional `WeVisOne-VL` + contour matting with GPU specular/relief cues and coverage calibration. |
| **Ziggart Krea2 Reference & Style Lock (Hybrid)** | `ZiggartKrea2ReferenceLock` | `Ziggart/Krea2 Prompt Director` | Hybrid multi-layer character & faction consistency lock combining VAE `reference_latents`, cached VLM Visual DNA prompt anchoring, optional LoRA stacking, and `ZIGGART_STYLE_REF` for Reinhard color locking. |
| **Ziggart Unlimited-SVG Loader** | `ZiggartUnlimitedSVGLoader` | `Ziggart/Vector` | Loads Baidu Unlimited-SVG (`jtydhr88/Unlimited-SVG-ComfyUI` single-file `unlimited_svg.safetensors`) as a standard ComfyUI `CLIP` with optional HuggingFace Hub auto-download into `ComfyUI/models/text_encoders/`. |
| **Ziggart Image to SVG (Unlimited-SVG)** | `ZiggartImageToSVG` | `Ziggart/Vector` | Vectorizes an `IMAGE` (and optional `MASK` from `Load Image` or `ZiggartAlphaMatteAndCutout`) into layered, editable `SVG` + `svg_code` + `stats_json` with presets, VRAM eviction, live streaming preview, and XML auto-closing. |
| **Ziggart Fast Image to SVG (VTracer)** | `ZiggartFastImageToSVG` | `Ziggart/Vector` | Zero-VRAM `<0.3s` CPU raster-to-vector converter using `vtracer` for flat icons, emblems, and foil/spot-UV masks. |
| **Ziggart SVG Saver & Preview** | `ZiggartSVGSaverAndPreview` | `Ziggart/Vector` | Saves `.svg` files to ComfyUI's output directory, logs artifact manifests, and renders a crisp sandboxed browser-native SVG preview widget with background toggle, clipboard copy, and download (zero Cairo dependencies). |

---

## Table of Contents

1. [Key Features & 700+ MB Wildcard Benchmarks](#key-features--700-mb-wildcard-benchmarks)
2. [Where to Place Your Wildcards (`Ziggart-Nodes/wildcards`)](#where-to-place-your-wildcards-ziggart-nodeswildcards)
3. [Wildcard & Canonical Theme Suite (`Ziggart/Wildcards`)](#wildcard--canonical-theme-suite-ziggartwildcards)
   - [1. Ziggart Fast Wildcard Processor (Way C1)](#1-ziggart-fast-wildcard-processor-way-c1)
   - [2. Ziggart Wildcard Processor — All-in-One Pillars & Mixed (Way A)](#2-ziggart-wildcard-processor--all-in-one-pillars--mixed-way-a)
   - [3. Ziggart Collection Scene Builder (Way C2)](#3-ziggart-collection-scene-builder-way-c2)
   - [4. Ziggart Fast Wildcard Encode (LoRA)](#4-ziggart-fast-wildcard-encode-lora)
   - [5. Ziggart Canonical Theme & Character-Outfit Resolver](#5-ziggart-canonical-theme--character-outfit-resolver)
   - [6. Wildcard-to-VLM Prompt Harmonizer](#6-wildcard-to-vlm-prompt-harmonizer)
   - [7. Ziggart Prompt Recipe & Comparison Saver](#7-ziggart-prompt-recipe--comparison-saver)
4. [Krea2 (`Qwen3VL-4B`) Prompt Director Suite (`Ziggart/Krea2 Prompt Director`)](#krea2-qwen3vl-4b-prompt-director-suite-ziggartkrea2-prompt-director)
   - [8. Ziggart Krea2 Theme & Universe Context](#8-ziggart-krea2-theme--universe-context)
   - [9. Ziggart Krea2 Character Unit Builder](#9-ziggart-krea2-character-unit-builder)
   - [9B. Ziggart Krea2 Head-to-Toe Anatomy Character Creator](#9b-ziggart-krea2-head-to-toe-anatomy-character-creator)
   - [10. Ziggart Krea2 Scene Stage (Style, Action, Env, Light, Camera)](#10-ziggart-krea2-scene-stage-style-action-env-light-camera)
   - [11. Ziggart Krea2 Prompt Assembler (`Qwen3VL-4B`)](#11-ziggart-krea2-prompt-assembler-qwen3vl-4b)
   - [12. Ziggart Krea2 Master Prompt Director (All-in-One)](#12-ziggart-krea2-master-prompt-director-all-in-one)
5. [Detailer, Grounding & VLM Suite](#detailer-grounding--vlm-suite)
   - [13. Detailers Krea2](#13-detailers-krea2)
   - [14. Detailers Krea2 (VLM Auto-Prompt)](#14-detailers-krea2-vlm-auto-prompt)
   - [15. Multi-Character Grounded Krea2 Detailer](#15-multi-character-grounded-krea2-detailer)
   - [16. Krea2 VLM Smart Tile Upscaler](#16-krea2-vlm-smart-tile-upscaler)
   - [17. WeVisOne-VL Detector](#17-wevisone-vl-detector)
   - [18. BBox Crop & BBox Feathered Stitch](#18-bbox-crop--bbox-feathered-stitch)
   - [19. GGUF Vision Prompt, GGUF VLM Loader, OpenAI-Compatible VLM Loader & Batch Folder Captioner](#19-gguf-vision-prompt-gguf-vlm-loader-openai-compatible-vlm-loader--batch-folder-captioner)
   - [19A. Ziggart Folder Image Batch & Queue Loader](#19a-ziggart-folder-image-batch--queue-loader)
   - [19B. Ziggart Vision Prompt TXT & Wildcard Line Saver](#19b-ziggart-vision-prompt-txt--wildcard-line-saver)
   - [19C. Ziggart Dataset Caption Curator & Trigger Injector (LoRA / Krea2)](#19c-ziggart-dataset-caption-curator--trigger-injector-lora--krea2)
   - [19D. GGUF Vision Prompt Reviser & Prompt Revision Gate](#19d-gguf-vision-prompt-reviser--prompt-revision-gate)
   - [19E. GGUF Vision Prompt Review & Chat (Interactive Pause & Multi-Turn Discussion)](#19e-gguf-vision-prompt-review--chat-interactive-pause--multi-turn-discussion)
   - [20. GGUF Quality & Anatomy Critic](#20-gguf-quality--anatomy-critic)
   - [21. GGUF Mask-Aware Inpaint Prompter](#21-gguf-mask-aware-inpaint-prompter)
6. [3D Generation Suite (`Ziggart/3D` — RTX 3070 Ti 8GB–16GB VRAM Optimized)](#3d-generation-suite-ziggart3d--rtx-3070-ti-8gb16gb-vram-optimized)
   - [22. Idol Image to 3D Gaussian Splat (PLY)](#22-idol-image-to-3d-gaussian-splat-ply)
   - [23. Convert Idol Gaussian Splat to 3D Mesh (GLB/OBJ)](#23-convert-idol-gaussian-splat-to-3d-mesh-glbobj)
   - [24. SPAR3D Image to 3D Mesh (Fast 7GB VRAM)](#24-spar3d-image-to-3d-mesh-fast-7gb-vram)
   - [25. Hunyuan3D-2mini Image to 3D Mesh (GLB)](#25-hunyuan3d-2mini-image-to-3d-mesh-glb)
   - [26. 3D Gaussian / Mesh Turntable Renderer](#26-3d-gaussian--mesh-turntable-renderer)
   - [26B. Direct3D-V3 Refine Mesh (High-Detail 8GB VRAM)](#26b-direct3d-v3-refine-mesh-high-detail-8gb-vram)
   - [26C. Direct3D-V3 Refine Mesh Multiview (6-View)](#26c-direct3d-v3-refine-mesh-multiview-6-view)
6B. [3D VRM Avatar, HairDeck & Live Webcam Mocap Suite (`Ziggart/3D/Avatar`)](#3d-vrm-avatar-hairdeck--live-webcam-mocap-suite-ziggart3davatar)
   - [26A. Avatar 3D Model Auto-Downloader & Cache Manager](#26a-avatar-3d-model-auto-downloader--cache-manager)
   - [26B. Avatar 2D Canonical T-Pose & Hair Splitter](#26b-avatar-2d-canonical-t-pose--hair-splitter)
   - [26C. HairDeck 3D Hair Cards & Spring-Bone Generator](#26c-hairdeck-3d-hair-cards--spring-bone-generator)
   - [26D. Avatar 3D Humanoid Auto-Rigger (MIA / UniRig / Geometric)](#26d-avatar-3d-humanoid-auto-rigger-mia--unirig--geometric)
   - [26E. Avatar Facial BlendShapes & Viseme Builder](#26e-avatar-facial-blendshapes--viseme-builder)
   - [26F. Avatar VRM 1.0 / GLB Assembler & SpringBone Linker](#26f-avatar-vrm-10--glb-assembler--springbone-linker)
   - [26G. Avatar Fun Physics, Props & Emote Configurator](#26g-avatar-fun-physics-props--emote-configurator)
   - [26H. Interactive 3D VRM Pose Editor & Live Webcam Mocap Studio](#26h-interactive-3d-vrm-pose-editor--live-webcam-mocap-studio)
6C. [FlowHMR 3D Video & Webcam Mocap Suite (`Ziggart/3D/Mocap`)](#6c-flowhmr-3d-video--webcam-mocap-suite-ziggart3dmocap)
   - [26I. FlowHMR 3D Mocap Model Loader & Cache Manager](#26i-flowhmr-3d-mocap-model-loader--cache-manager)
   - [26J. FlowHMR Webcam Live Stream & Video Buffer](#26j-flowhmr-webcam-live-stream--video-buffer)
   - [26K. FlowHMR Video-to-Mocap 3D Motion Extractor](#26k-flowhmr-video-to-mocap-3d-motion-extractor)
   - [26L. FlowHMR Mocap to VRM 25-Bone Retargeter](#26l-flowhmr-mocap-to-vrm-25-bone-retargeter)
   - [26M. Avatar 3D FlowHMR Mocap Multi-Pass Video Drive](#26m-avatar-3d-flowhmr-mocap-multi-pass-video-drive)
   - [26N. FlowHMR 3D Mocap Exporter (BVH / NPZ / JSON)](#26n-flowhmr-3d-mocap-exporter-bvh--npz--json)
7. [Model Optimization Suite (`Ziggart/Model`)](#model-optimization-suite-ziggartmodel)
   - [27. Ziggart Attention Selector](#27-ziggart-attention-selector)
8. [Architecture & Workflows (`example_workflows/`)](#architecture--workflows)
9. [Installation](#installation)
10. [Models Download & Setup](#models-download--setup)
11. [Hardware & VRAM Optimization](#hardware--vram-optimization)
12. [Troubleshooting](#troubleshooting)
13. [License](#license)

---

## Key Features & 700+ MB Wildcard Benchmarks

- **Zero-Freeze 700+ MB Wildcard Engine**:
  - **Streaming Byte-Offset YAML Indexer**: Indexes 50+ MB / 150,000+ line YAML files (like `Ziggart.yaml`) at **any nesting depth** (3, 4, 5+ levels) in `~195 ms` cold and **`36 ms` cached** on ComfyUI startup. Resolves keys by `seek()`ing directly to byte offsets (`~13 ms`) without loading 50 MB into RAM.
  - **$O(1)$ Direct `.txt` Lookup**: Resolves 77,000+ `.txt` files across `Collection/Themes`, `Collection/Universes`, `Collection/Combos`, and `Collection/formats-wild` in `0.05 ms` without walking 78,000 files on ComfyUI boot.
  - **Working Categorized Dropdowns**: Organizes wildcards into browser-friendly `Collection/` Pillar dropdowns + pure facet selectors so ComfyUI never chokes on an 80,000-item combo list.
- **Krea2 (`Qwen3VL-4B`) Prompt Compiler & Smart Filtering**:
  - **1:1 Character-Outfit Linker**: Supports `Canonical (1:1 Strict Character Outfit)` from `Character-Outfits.json` and `Universes/*/source.json`, `Compatible (Same Theme/Universe + Gender)`, `Free (All Outfit Wildcards across Folders)`, and `Nude / Unclothed`.
  - **Automatic 9-Zone Outfit $\rightarrow$ Anatomy Occlusion Filter**: Inspects the resolved outfit description and automatically removes anatomical wildcard descriptions that are covered by clothing or armor while preserving visible, sheer, torn, or cutout zones.
  - **Strict Full-Prompt Exclusion**: Automatically excludes pre-assembled full-scene prompts (`*-scene`, `*-prompts`, `Themes/*/ALL`, `Combos/*`, `Formats/*`) from component selectors so only pure modular building blocks are selected.
- **Zero External Servers**: Runs GGUF VLMs directly inside the ComfyUI Python process via `llama-cpp-python`. No Ollama, Docker, or standalone `llama-server` needed.
- **Two-Phase Batch Execution**: Across multi-image batches and multi-crop passes, Ziggart runs all VLM grounding/captioning operations first, unloads the VLM from VRAM **once**, caches static CLIP conditioning, and then runs all diffusion sampling passes—eliminating model-swap thrashing.
- **Latent Noise Masking + Pixel Feathering**: Attaches feathered noise masks directly to crop latents during KSampler steps and blends borders with Gaussian alpha feathering, eliminating seams and color shifts even at higher denoise values.
- **Smart `<think>` Tag Handling**: Automatically strips `<think>...</think>` reasoning blocks from thinking VLMs so CLIP prompts and bounding-box parsers stay clean.

### Benchmark vs. Impact Pack (77,146 `.txt` + 1,550 `.json` + 53.5 MB `Ziggart.yaml`)

| Operation | Impact Pack Behavior | Ziggart Wildcard Index (`v1.4.0`) |
| :--- | :--- | :--- |
| **Cold Startup / Refresh** | Minutes (`os.walk` ×2 on 78,697 files + `yaml.FullLoader`) | **195.6 ms** (streaming byte-offset YAML scan + top-level pillar scan) |
| **Warm Startup / Refresh** | Minutes | **36.5 ms** (loads `.cache/wildcard_yaml_offsets.json` verified via `mtime` + `size`) |
| **3+ Level `Ziggart.yaml` Keys** | **0 keys loaded** (silently drops `Ziggart/scenes/all` & all 11,619 nested keys in on-demand mode) | **11,619 YAML keys indexed** across arbitrary `1..N` nesting depths |
| **Dropdown Population** | Empty / broken over 50 MB | **Categorized Pillar, Facet & Mixed Dropdowns** (1,500+ Themes, Universes, 3,286 YAML Macro/Scene keys, + Collection Pillars) |
| **Recursive Resolution (`__Ziggart/scenes/all__`)** | Fails (unresolved token left in prompt) | **13.07 ms** ($O(1)$ byte-offset `seek()` + direct `.txt` path resolution) |

---

## Where to Place Your Wildcards (`Ziggart-Nodes/wildcards`)

To prevent **ComfyUI-Impact-Pack** from scanning 700+ MB / 78,000+ wildcard files on every ComfyUI startup or browser refresh (which causes multi-minute freezes and empty dropdowns in Impact Pack), **move your wildcard files out of `ComfyUI-Impact-Pack/wildcards` and place them directly inside `Ziggart-Nodes/wildcards/`**:

```text
ComfyUI/
└── custom_nodes/
    └── Ziggart-Nodes/
        └── wildcards/                  <-- PUT ALL YOUR WILDCARDS HERE (Primary Location)
            ├── Ziggart.yaml            (50+ MB multi-level YAML wildcards)
            ├── Collection/             (Structured Collection Pillars, Themes & Universes)
            │   ├── Themes/             (01-MysterieusesCitesDOr, 13-Albator, etc. + Character-Outfits.json)
            │   ├── Universes/          (Multi-branch Universes with source.json)
            │   ├── Characters/
            │   ├── Anatomy/
            │   ├── Outfits/
            │   ├── Pose/
            │   ├── Expression/
            │   ├── Environment/
            │   ├── IconicPlaces/
            │   ├── Vehicle/
            │   ├── Style/
            │   ├── Medium/
            │   ├── Lighting/
            │   ├── Camera/
            │   ├── VFX/
            │   ├── Sheet/
            │   └── Combos/
            ├── ziggart/                (Subfolder .txt pools: Style, Outfits, Location, etc.)
            ├── jff/                    (Additional component wildcards: styles, clothes, poses, places)
            ├── Encours/                (In-progress component wildcards)
            └── *.txt                   (Root .txt wildcards: female-all.txt, style-full-v2.txt, etc.)
```

### Why `Ziggart-Nodes/wildcards/` is Best
1. **Eliminates Impact Pack Startup Lag**: Once `ComfyUI-Impact-Pack/wildcards` is empty, Impact Pack no longer walks 78,000 files or runs `yaml.FullLoader` on `Ziggart.yaml` when ComfyUI boots or refreshes.
2. **Highest Discovery Priority (#1)**: `ZiggartWildcardIndex` checks `ComfyUI/custom_nodes/Ziggart-Nodes/wildcards` **first** automatically—no extra path configuration is required.
3. **Git-Safe Out of the Box**: The `Ziggart-Nodes/wildcards/` folder is pre-created in this repository and configured in `.gitignore` (`wildcards/*`, `!wildcards/.gitkeep`) so `git pull` / `git status` inside `Ziggart-Nodes` will never touch, upload, or slow down on your 700+ MB wildcard library.

### Automatic Discovery Order
If you keep wildcards in multiple places, `Ziggart-Nodes` scans directories in this priority order:
1. **`ComfyUI/custom_nodes/Ziggart-Nodes/wildcards`** *(Recommended primary folder)*
2. `custom_wildcards_dir` *(Optional widget override on the node)*
3. `ComfyUI/wildcards`
4. `ComfyUI/custom_nodes/ComfyUI-Impact-Pack/wildcards` *(Fallback if any files remain there)*

---

## Wildcard & Canonical Theme Suite (`Ziggart/Wildcards`)

Automatically discovers wildcards in `Ziggart-Nodes/wildcards` (primary), `ComfyUI/wildcards`, `ComfyUI-Impact-Pack/wildcards`, or any custom path—without modifying external folders.

### Full Wildcard Syntax Support
- **Arbitrary-Depth YAML & TXT Tokens**: `__Ziggart/scenes/all__`, `__Ziggart/scenes/01_mysterieusescitesdor/duo/romantic__`, `__Collection/Themes/01-MysterieusesCitesDOr/Character__`, `__female-full__`, multi-root YAML files (`__krea2-grok/wallpaper__`, `__krea2/all__`), or parent rollups like `__Ziggart/scenes__`.
- **Glob `*` Wildcard Patterns**: `__Collection/formats-wild/Formats/luisroyo/Templates/Female-*__`, `__jff/animals/*__`, or `__Collection/formats-wild/Formats/*/Templates/*__` resolved in $O(1)$ via cached filesystem & YAML glob matching.
- **Weighted Dynamic Choices**: `{option A|option B|2.5::weighted option C}` (supports nested braces `{a|{b|c}}`).
- **Multi-Select Ranges**: `{2$$, $$__wildcard__}` or `{1-3$$ and $$opt1|opt2|opt3}`.
- **Quantifiers**: `3#__wildcard__`.
- **LoRA Tags**: `<lora:lora_name:1.0:0.8>`.
- **Live `populated_text` UI Feedback & `"🎲 Pre-Generate Prompt (Test Without Queue)"` Button**:
  - Clicking **`🎲 Pre-Generate Prompt (Test Without Queue)`** on **Ziggart Fast Wildcard Processor**, **Ziggart Wildcard Processor (All-in-One)**, **Ziggart Fast Wildcard Encode (LoRA)**, or **Ziggart Krea2 Master Prompt Director** immediately expands and previews your wildcards inside `populated_text` **without queueing image generation**.
  - Each click automatically steps or rolls a new seed so you can test as many wildcard variations as you want; switching `mode` to `reproduce` or `fixed` locks that exact preview for your next Queue run!

---

### 1. Ziggart Fast Wildcard Processor (Way C1)

*Class: `ZiggartWildcardProcessor` | Category: `Ziggart/Wildcards`*

Drop-in replacement for `ImpactWildcardProcessor` with instant startup and a working `select_to_add_wildcard` dropdown.

#### Inputs

| Input | Type | Description |
| :--- | :--- | :--- |
| `wildcard_text` | `STRING` | Prompt with `__wildcard__` or `{a\|b}` syntax. Selecting from `select_to_add_wildcard` appends into this field in the ComfyUI UI (or resolves directly if left empty). |
| `populated_text` | `STRING` | Displays or overrides the expanded prompt when `mode` is `fixed`. |
| `mode` | Dropdown | `populate` (expands `wildcard_text` using `seed`), `fixed` (uses `populated_text` as-is), or `reproduce`. |
| `seed` | `INT` | Deterministic seed for wildcard expansion. |
| `select_to_add_wildcard` | Dropdown | Categorized wildcard list; selecting an item inserts it into `wildcard_text` and resets the dropdown to placeholder. |
| `search_wildcard_filter` *(optional)* | `STRING` | Keyword search (e.g. `albator`, `bebop`, `cyberpunk`): if `wildcard_text` is empty, resolves a matching wildcard across all 78,000+ entries. |
| `custom_wildcards_dir` *(optional)* | `STRING` | Additional wildcards directory path. |
| `refresh_index` *(optional)* | `BOOLEAN` | Enable for one run to rescan YAML/TXT files if you added new files on disk. |

#### Outputs

- `processed_text` (`STRING`): Final fully expanded prompt ready for CLIP or VLM nodes.
- `populated_text` (`STRING`): Populated prompt text.

---

### 2. Ziggart Wildcard Processor — All-in-One Pillars & Mixed (Way A)

*Class: `ZiggartWildcardProcessorAllInOne` | Category: `Ziggart/Wildcards`*

Combines `wildcard_text` and `populated_text` with **6 dedicated dropdowns** mirroring your `Collection/` structure and root folders:

| Dropdown Widget | Populated From (`Collection/` & `Ziggart.yaml`) |
| :--- | :--- |
| `select_macro_yaml_theme` | `Ziggart.yaml` scenes (`__ziggart/scenes/all__`, `female_all`, `duo_all`, `01_...`), `ziggart/generators/*`, `ziggart/random/*`, `Collection/Themes/*/ALL`, `Collection/Combos/*` |
| `select_character_anatomy` | `Collection/Characters/*`, `Collection/Anatomy/*`, `Collection/DuosTeams/*`, `Collection/Bestiary/*`, `ziggart/character/*` |
| `select_outfit_pose` | `Collection/Outfits/*`, `Collection/Pose/*`, `Collection/Expression/*`, `ziggart/outfit/*`, `ziggart/pose/*`, `ziggart/action_pose/*` |
| `select_env_vehicle` | `Collection/Environment/*`, `Collection/IconicPlaces/*`, `Collection/Vehicle/*`, `ziggart/environment/*` |
| `select_style_camera_light` | `Collection/Style/*`, `Collection/Medium/*`, `Collection/Lighting/*`, `Collection/Camera/*`, `Collection/VFX/*`, `Collection/Sheet/*`, `ziggart/style/*`, `ziggart/camera/*` |
| `select_mixed_other` | Root `.txt` files (`__female-full__`, `__style-full-v2__`, etc.), `ziggart/*`, `Master/*`, `Encours/*`, `jff/*`, `Outfits/*`, `Characters/*`, `Collection/Universes/*`, `Collection/Canonical/*`, `Collection/Index/*` |

- **Dual Mode (`combine_selected_pillars`)**:
  - When `combine_selected_pillars = True` (default): Any non-`[None]` selections across the 6 dropdowns remain visible in their slots and are automatically combined with `wildcard_text` at execution time.
  - When `combine_selected_pillars = False`: Selecting an item from any of the 6 dropdowns immediately inserts `__{wildcard}__` into `wildcard_text` and resets the dropdown to `[None]`.
- **Outputs**:
  - `processed_text` (`STRING`): Final fully expanded prompt.
  - `populated_text` (`STRING`): Populated prompt text.
  - `combined_wildcard_recipe` (`STRING`): The combined unexpanded wildcard template before resolution.

---

### 3. Ziggart Collection Scene Builder (Way C2)

*Class: `ZiggartCollectionSceneBuilder` | Category: `Ziggart/Wildcards`*

Dedicated modular scene composer with `custom_prefix`, the 6 `Collection/` Pillar & Mixed dropdowns (`select_macro_yaml_theme`, `select_character_anatomy`, `select_outfit_pose`, `select_env_vehicle`, `select_style_camera_light`, `select_mixed_other`), `custom_suffix`, and `seed`.

- **Outputs**:
  - `populated_prompt` (`STRING`): Fully resolved prompt ready for CLIP or VLM harmonization.
  - `wildcard_template` (`STRING`): Unexpanded `__...__` recipe string that can be wired into **Ziggart Fast Wildcard Processor**, **Ziggart Fast Wildcard Encode (LoRA)**, or **Ziggart Prompt Recipe & Comparison Saver**.

---

### 4. Ziggart Fast Wildcard Encode (LoRA)

*Class: `ZiggartWildcardEncode` | Category: `Ziggart/Wildcards`*

Drop-in replacement for `ImpactWildcardEncode`. Expands wildcards, strips and loads `<lora:name:model_w:clip_w>` tags onto `MODEL` and `CLIP`, and encodes `BREAK`-delimited prompt segments into `CONDITIONING`.

- **Inputs**: `model` (`MODEL`), `clip` (`CLIP`), `wildcard_text` (`STRING`), `populated_text` (`STRING`), `mode` (`populate`, `fixed`, `reproduce`), `select_to_add_lora` (appends `<lora:name:1.0:1.0>` into `wildcard_text`), `select_to_add_wildcard`, `seed` (`INT`).
- **Outputs**: `model` (`MODEL`), `clip` (`CLIP`), `conditioning` (`CONDITIONING`), `populated_text` (`STRING`).

---

### 5. Ziggart Canonical Theme & Character-Outfit Resolver

*Class: `ZiggartCanonicalThemeResolver` | Category: `Ziggart/Wildcards`*

Reads `Character-Outfits.json` inside `wildcards/Collection/Themes/<Theme>/` on-demand so characters are **always paired with their authentic `canonical_outfits`** instead of mismatched random outfit rolls, alongside `PoseAction.txt`, `Environment.txt`, `Vehicle.txt`, `Creature.txt`, and `Style.txt` from the same theme.

#### Inputs

| Input | Type | Description |
| :--- | :--- | :--- |
| `theme_selection` | Dropdown | Choose any of the 1,500+ themes or `[Random Theme]`. |
| `cast_mode` | Dropdown | `Single (Any Gender)`, `Single (Female)`, `Single (Male)`, `Duo (Any 2 Characters)`, `Duo (Female + Male)`, `Duo (Female + Female)`, or `Trio (3 Characters)`. |
| `include_pose_action` / `include_environment` / `include_vehicle` / `include_creature` / `include_style` | `BOOLEAN` | Toggle which theme pools to include in `scene_prompt`. |
| `seed` | `INT` | Deterministic seed for theme, character, and outfit selection. |
| `theme_search_filter` *(optional)* | `STRING` | Keyword filter when `theme_selection` is `[Random Theme]` (e.g. `"albator"`, `"bebop"`, `"cyberpunk"`). |

#### Outputs

- `scene_prompt` (`STRING`): Full canonical scene prompt.
- `character_1_prompt`, `character_2_prompt`, `character_3_prompt` (`STRING`): Individual canonical character + outfit descriptions—ready to wire directly into **Multi-Character Grounded Krea2 Detailer**!
- `theme_metadata_json` (`STRING`): JSON breakdown of the resolved theme, cast, and components.

---

### 6. Wildcard-to-VLM Prompt Harmonizer

*Class: `ZiggartWildcardVLMEnhancer` | Category: `Ziggart/Wildcards`*

Bridges your Wildcard Processor and your local **GGUF LLM/VLM**. Stitched wildcard snippets from 6+ `.txt` pools can sometimes contain duplicate tags or conflicting lighting. This node uses your local GGUF model to rewrite the expanded wildcard prompt into fluent, cohesive prose optimized for **Krea 2 Turbo / Flux** while strictly preserving character names, physical traits, and canonical outfits.

- **Inputs**: `wildcard_or_populated_text` (`STRING`), `model` / `mmproj` (GGUF dropdowns), `harmonization_style` (`Krea 2 Turbo / Flux Natural Prose (Strict Character Lock)`, `Cinematic Director Shot (Rich Lighting & Camera)`, `Concise High-Impact Tags & Prose Hybrid`, `Custom Instruction`), `seed`, `free_vram_after`, and optional `custom_instruction`, `reference_image` (`IMAGE`), `vlm_config` (`GGUF_VL_MODEL`).
- **Outputs**: `harmonized_prompt` (`STRING`), `raw_populated_text` (`STRING`).

---

### 7. Ziggart Prompt Recipe & Comparison Saver

*Class: `ZiggartWildcardRecipeSaver` | Category: `Ziggart/Wildcards`*

Saves generated images (and an optional side-by-side `Base vs Refined` comparison grid when `base_image` is connected and `build_comparison_grid = True`) with embedded PNG metadata (`ziggart_wildcard_template`, `ziggart_populated_text`, `ziggart_seed`, `ziggart_notes`) and an optional `.json` sidecar file so you never lose the exact wildcard recipe behind a great generation.

- **Inputs**: `image` (`IMAGE`), `filename_prefix` (`STRING`), `wildcard_template` (`STRING`), `populated_text` (`STRING`), `seed` (`INT`), `save_json_sidecar` (`BOOLEAN`), `build_comparison_grid` (`BOOLEAN`), and optional `base_image` (`IMAGE`), `detailer_or_vlm_notes` (`STRING`), `output_dir_override` (`STRING`).
- **Outputs**: `output_image_or_grid` (`IMAGE`), `recipe_summary` (`STRING`), `saved_paths_json` (`STRING`).

---

### 7B. Ziggart Prompt Token Inspector & Compressor (CLIP / Qwen3VL)

*Class: `ZiggartPromptTokenInspectorAndCompressor` | Category: `Ziggart/Wildcards`*

Inspects compiled prompts for CLIP (77-token chunks) and Qwen3VL-4B / T5 token budgets, detects duplicate or contradictory tags across wildcards (e.g. `bright daylight` vs `pitch black night`), and losslessly compacts over-budget prompts while preserving character locks (`[CHAR 1]`, `[CHAR 2]`, `[CHAR 3]`).

- **Inputs**: `prompt_text` (`STRING`), `target_token_budget` (`INT`, default `220`), `compression_mode` (`deduplicate_only`, `smart_compact`, `strict_clip_77`), `preserve_character_locks` (`BOOLEAN`), and optional `clip` (`CLIP`).
- **Outputs**: `optimized_prompt` (`STRING`), `estimated_token_count` (`INT`), `clip_chunk_count` (`INT`), `inspector_report_json` (`STRING`).

---

## Krea2 (`Qwen3VL-4B`) Prompt Director Suite (`Ziggart/Krea2 Prompt Director`)

The 6 **Krea2 Prompt Director** nodes build structured Solo or Duo prompts directly from your component wildcards (`Collection/Themes`, `Collection/Universes`, `Collection/Anatomy`, `Collection/`, `ziggart/`, `ziggart/Env/`, `jff/`, `Encours/`, `Outfits/`, `Characters/`) while **strictly excluding pre-assembled full-scene prompts** (`*-scene.txt`, `*-prompts.txt`, `Themes/*/ALL.txt`, `Universes/*/ALL.txt`, `Combos/*`, `Formats/*`).

### Target Prompt Structure for Krea2 (`Qwen3VL-4B` CLIP)

- **Solo Mode (1 Character)**:
  > `1 woman, (Render Style: <style>) (<char_1>) [(<char_1_anatomy>)] (wearing <char_1_outfit>) (<char_1_action>) (<environment>) (<lighting>) (<camera>).`
- **Duo / Interaction Mode (2 Characters)**:
  > `2 characters, (Render Style: <style>) (<char_1>) [(<char_1_anatomy>)] (wearing <char_1_outfit>) (<char_2>) [(<char_2_anatomy>)] (wearing <char_2_outfit>) (<shared_action>) (<environment>) (<lighting>) (<camera>).`

### Automatic 9-Zone Outfit $\rightarrow$ Anatomy Occlusion Filter

When `auto_filter_anatomy_by_outfit = True` (default), `OutfitOcclusionAnalyzer` inspects the resolved outfit text and only keeps anatomical descriptions for body zones that are actually visible:

| Anatomical Zone | Associated Anatomy Wildcards | Covered / Blocked By | Re-Allowed By (Transparency / Cutout / Open Modifiers) |
| :--- | :--- | :--- | :--- |
| **`BREASTS_CHEST`** *(Bust / Cleavage / Chest)* | `Breasts-Chest.txt`, `Chest-Torso.txt`, `Torso-Carapace.txt`, `jff/breast-shape.txt` | Heavy/full upper coverage (`full plate armor`, `cuirass`, `breastplate`, `heavy coat`, `cloak`, `parka`, `turtleneck`, `sweater`, `hoodie`, `spacesuit`) | `cleavage`, `plunging`, `low-cut`, `open-chest`, `bikini`, `bra`, `corset`, `bustier`, `sheer`, `see-through`, `translucent`, `lace`, `wet`, `torn`, `skin-tight`, `latex` |
| **`NIPPLES_AREOLAS`** *(Nipples / Areolas)* | `Nipples-Areolas.txt` | Any upper garment (`shirt`, `tunic`, `dress`, `gown`, `armor`, `bikini`, `swimsuit`, `bra`, `bodysuit`, `corset`, `jacket`, `top`, `kimono`) | `sheer`, `see-through`, `transparent`, `translucent`, `mesh`, `fishnet`, `lace unlined`, `wet`, `clinging`, `topless`, `open-cup`, `cupless`, `pasties`, `torn`, `micro-bikini`, `nude` |
| **`WAIST_MIDRIFF`** *(Waist / Midriff / Abs)* | `Waist-Midriff.txt`, `Hips-Waist.txt`, `Abs-Core.txt` | Full-torso garments (`dress`, `gown`, `robe`, `one-piece`, `bodysuit`, `tunic`, `hauberk`, `full armor`, `jumpsuit`, `coat`, `suit`) | `crop top`, `bare midriff`, `exposed midriff`, `bikini`, `two-piece`, `loincloth`, `low-rise`, `belly dancer`, `torn`, `cutout`, `open front`, `sheer` |
| **`BACK_SPINE`** *(Back / Spine / Scapulae)* | `Back-Spine.txt`, `Dorsal-Spines-Crests.txt` | Upper garments covering the back (`cloak`, `cape`, `full armor`, `coat`, `jacket`, `sweater`, `hoodie`, `tunic`, `shirt`, `dress`, `gown`) | `backless`, `open back`, `low back`, `bare back`, `halter`, `strapless`, `tube top`, `bikini`, `topless`, `shirtless`, `sheer`, `torn`, `nude` |
| **`ARMS_SHOULDERS`** *(Shoulders / Arms)* | `Arms-Shoulders.txt`, `Wings-Appendages.txt`, `Extra-Limbs-MultiArms.txt` | Long-sleeved or armored upper wear (`full plate armor`, `pauldrons`, `vambraces`, `long sleeves`, `heavy coat`, `parka`, `hoodie`, `sweater`, `jacket`, `suit`) | `sleeveless`, `strapless`, `off-shoulder`, `bare shoulders`, `tank top`, `halter`, `bikini`, `swimsuit`, `short sleeves`, `topless`, `sheer`, `torn`, `nude` |
| **`BUTTOCKS_HIPS`** *(Buttocks / Hips / Glutes)* | `Buttocks-Glutes.txt`, `Hips-Pelvis.txt`, `Glutes-Legs.txt`, `Tails-Stingers.txt` | Heavy/loose lower garments (`long skirt`, `ballgown`, `flowing robes`, `cloak`, `baggy pants`, `plate greaves`, `trench coat`) | `thong`, `g-string`, `micro-skirt`, `miniskirt`, `high-cut`, `cheeky`, `leotard`, `leggings`, `yoga pants`, `skin-tight`, `sheer`, `torn`, `loincloth`, `bottomless` |
| **`INTIMATE_GENITALS`** *(Intimate Lower Anatomy)* | `Vulva-Intimate.txt`, `Penis-Intimate.txt` | Any lower garment (`pants`, `trousers`, `skirt`, `dress`, `shorts`, `bikini`, `panties`, `underwear`, `briefs`, `swimsuit`, `loincloth`, `armor`, `leggings`) | `nude`, `naked`, `bottomless`, `crotchless`, `open-crotch`, `pulled aside`, `unclothed` |
| **`LEGS_THIGHS`** *(Thighs / Legs / Calves)* | `Legs-Thighs.txt`, `Glutes-Legs.txt`, `Legs-Paws-Hooves.txt` | Full leg coverage (`trousers`, `pants`, `jeans`, `ballgown`, `floor-length`, `long skirt`, `maxi dress`, `greaves`, `full plate armor`, `jumpsuit`) | `shorts`, `miniskirt`, `micro-skirt`, `high slit`, `thigh-high`, `bikini`, `swimsuit`, `leotard`, `loincloth`, `leggings`, `skin-tight`, `sheer`, `torn`, `nude` |
| **`FEET_ANKLES`** *(Feet / Ankles / Toes)* | `Feet-Ankles.txt`, `Paws-Talons-Claws.txt` | Footwear covering feet/ankles (`boots`, `greaves`, `sabatons`, `shoes`, `sneakers`, `heels`, `loafers`, `socks`, `stockings`, `spacesuit`) | `barefoot`, `bare feet`, `bare ankles`, `sandals`, `strappy sandals`, `open-toe`, `anklet`, `foot jewelry`, `toeless`, `nude` |

---

### 8. Ziggart Krea2 Theme & Universe Context

*Class: `ZiggartThemeUniverseContext` | Category: `Ziggart/Krea2 Prompt Director`*

Defines the narrative context (Theme, Universe, or Multi-Folder Free Crossover) and global filtering rules shared with downstream Krea2 Character and Scene Stage nodes.

- **Inputs**:
  - `source_mode`: `Theme (Collection/Themes)`, `Universe (Collection/Universes)`, `Random Theme`, `Random Universe`, or `Free Crossover (All Wildcard Folders)`.
  - `theme_selection`: Choose any of the 1,500+ themes or `[Random Theme]`.
  - `universe_selection`: Choose any multi-branch Universe (`Collection/Universes/*` with `source.json` metadata) or `[Random Universe]`.
  - `mood_filter`: `[Any / No Filter]`, `SFW Only`, `NSFW / Sensual / Glamour`, `Fantasy / Mythology / Medieval`, `Sci-Fi / Cyberpunk / Mecha`, `Anime / Manga / Cel Animation`, `Dark / Gothic / Horror`, or `Urban / Modern / Streetwear`.
  - `exclude_full_prompts` (`BOOLEAN`, default `True`): Excludes pre-assembled full-scene prompts from component rolls.
  - `seed` (`INT`), optional `search_or_keyword_filter` (`STRING`), `custom_wildcards_dir`.
- **Outputs**: `context` (`ZIGGART_CONTEXT`), `active_theme_or_universe` (`STRING`), `default_style` (`STRING`), `default_environment` (`STRING`).

---

### 9. Ziggart Krea2 Character Unit Builder

*Class: `ZiggartCharacterUnitBuilder` | Category: `Ziggart/Krea2 Prompt Director`*

Builds a **Primary** or **Secondary** Character slot with linked Outfit selection and automatic 9-zone Outfit $\rightarrow$ Anatomy occlusion filtering.

- **Inputs**:
  - `slot_role`: `Primary` or `Secondary`.
  - `character_source`: `From Context (Theme / Universe)` or `Wildcard Selector / Category Pool`.
  - `gender_filter`: `Auto / Any`, `Female`, `Male`, `Creature`.
  - `character_wildcard`: Pure character wildcard selector (`Collection/Characters/*`, `ziggart/character/*`, `jff/actress`, `female-all`, etc.).
  - `outfit_link_mode`:
    - `Canonical (1:1 Strict Character Outfit)`: Uses the exact character's `canonical_outfits` from `Character-Outfits.json` or `source.json`.
    - `Compatible (Same Theme/Universe + Gender)`: Restricts outfits to the matching gender pool of the active Theme/Universe or gender-matched `Collection/Outfits/<Gender>/*` and `ziggart/Outfits/*`.
    - `Free (All Outfit Wildcards across Folders)`: Unlocks all pure outfit wildcards across `Collection/Outfits`, `ziggart/Outfits`, `jff/`, and `Encours/`.
    - `Nude / Unclothed`: No clothing; unlocks all 9 anatomical zones.
  - `outfit_wildcard`: Optional specific outfit wildcard when in `Compatible` or `Free` mode.
  - `enable_anatomy` (`BOOLEAN`) & `auto_filter_anatomy_by_outfit` (`BOOLEAN`, default `True`).
  - `anatomy_wildcard`: `[Random From Category]` or a specific anatomy wildcard from `Collection/Anatomy/*` / `jff/breast-shape`.
  - `individual_action_wildcard`: Optional character pose/action wildcard.
  - `seed` (`INT`), optional `context` (`ZIGGART_CONTEXT`), `custom_char_slot_override` (`ZIGGART_CHAR_SLOT`), `custom_character_text`, `custom_outfit_text`, `custom_anatomy_text`, `custom_action_text`.
- **Outputs**: `char_slot` (`ZIGGART_CHAR_SLOT`), `character_prompt_block` (`STRING` — ready for Detailer nodes), `occlusion_debug_info` (`STRING`).

---

### 9B. Ziggart Krea2 Head-to-Toe Anatomy Character Creator

*Class: `ZiggartAnatomyCharacterCreator` | Category: `Ziggart/Krea2 Prompt Director`*

Builds a complete character description **from Head to Toe** directly from the **28 anatomical sections** of `Collection/Anatomy/{Female,Male,Creature}`. Every single section can be set to **`[None]`** (for instance when a character is seen from behind and does not show their eyes, nose, lips, or front chest, or in an upper-body portrait where legs and feet are out of frame), `[Random (Gender Default)]`, a specific wildcard, or controlled automatically via **`view_visibility_preset`**:

- **View Visibility Presets (`view_visibility_preset`)**:
  1. `Full Body — Front / 3-Quarter View` *(Default: enables head-to-toe front/3-quarter sections; sets `back_spine` and `buttocks_glutes` to `[None]`)*
  2. `Back View / Seen From Behind (No Face / No Front Chest)` *(Automatically sets `forehead_brow`, `eyebrows_eyelashes`, `eyes_shape`, `eyes_iris_color`, `nose`, `cheeks_cheekbones`, `mouth_lips`, `teeth_smile`, `chin_jawline`, `chest_breasts`, `nipples_areolas`, `abs_core`, and `intimate_anatomy` to `[None]`, while enabling `hair_*`, `neck_collarbones`, `arms_shoulders`, `back_spine`, `waist_midriff`, `hips_pelvis`, `buttocks_glutes`, `legs_thighs`, and `feet_ankles`)*
  3. `Back Over-the-Shoulder (Back + Side Gaze)` *(Back view + enables `eyes_shape`, `eyes_iris_color`, `eyebrows_eyelashes`, `cheeks_cheekbones`, `mouth_lips`, `chin_jawline` for an over-the-shoulder gaze)*
  4. `Upper Body / Waist-Up Portrait` *(Enables head, hair, full face, neck, shoulders/arms/hands, chest, and waist; sets hips, glutes, legs, and feet to `[None]`)*
  5. `Close-Up Face & Hair Only` *(Enables hair, skin, and all 10 facial/eye sections; sets all torso and limb sections to `[None]`)*
  6. `Lower Body & Legs Focus` *(Enables waist, hips, glutes, legs/thighs, and feet/ankles; sets head, face, and upper body to `[None]`)*
  7. `Custom (Use Individual Section Settings)`
- **28 Head-to-Toe Sections**:
  - **Profile & Skin**: `age_group`, `build_silhouette`, `skin_complexion`, `skin_texture_finish`, `skin_marks`
  - **Hair & Head**: `hair_cut_style`, `hair_color`, `hair_texture`, `beard_facial_hair`
  - **Face & Gaze**: `forehead_brow`, `eyebrows_eyelashes`, `eyes_shape`, `eyes_iris_color`, `ears`, `nose`, `cheeks_cheekbones`, `mouth_lips`, `teeth_smile`, `chin_jawline`
  - **Neck, Arms & Hands**: `neck_collarbones`, `arms_shoulders`, `hands_fingers`
  - **Torso, Chest, Waist & Back**: `chest_breasts`, `nipples_areolas`, `waist_midriff`, `abs_core`, `back_spine`
  - **Pelvis, Glutes, Legs & Feet**: `hips_pelvis`, `buttocks_glutes`, `intimate_anatomy`, `legs_thighs`, `feet_ankles`
- **Optional Outfit Link & 9-Zone Occlusion**: Choose `[None / Pure Anatomy Only]`, `Compatible (Theme/Universe + Gender)`, `Free (Outfit Wildcard)`, or `Nude / Unclothed` with `auto_filter_anatomy_by_outfit = True`.
- **Outputs**: `char_slot` (`ZIGGART_CHAR_SLOT` — wires directly into `ZiggartKrea2PromptAssembler` or `ZiggartCharacterUnitBuilder`), `character_full_prompt` (`STRING`), `head_and_face_prompt` (`STRING` — ideal for Face/Eyes Detailers), `body_and_outfit_prompt` (`STRING`), `anatomy_breakdown_json` (`STRING`).

---

### 10. Ziggart Krea2 Scene Stage (Style, Action, Env, Light, Camera)

*Class: `ZiggartSceneStageAtmosphere` | Category: `Ziggart/Krea2 Prompt Director`*

Selects and resolves the 5 staging facets across `Collection/`, `ziggart/` (including `ziggart/Env/*` and `ziggart/Style/*`), `jff/`, and `Encours/`.

- **Inputs**:
  - `style_wildcard`: `[From Context (Theme / Universe)]`, `[Random From Category]`, or any pure style wildcard (`Collection/Style/*`, `Collection/Medium/*`, `ziggart/Style/*`, `jff/jff-styles`, `style-full-v2`, etc.).
  - `action_or_interaction_wildcard`: `[From Context (Theme / Universe)]`, `[Random From Category]`, `[Duo Bank: Action / Combat (Back-to-Back)]`, `[Duo Bank: Heroic / Iconic Partners (Camaraderie)]`, `[Duo Bank: Romantic / Sensual / Glamour]`, or any pure pose/action wildcard.
  - `environment_wildcard`: `[From Context (Theme / Universe)]`, `[Random From Category]`, or any pure environment wildcard (`Collection/Environment/*`, `Collection/IconicPlaces/*`, `ziggart/Env/*` such as `Dance-env`, `ziggart/Zig-Location`, `jff/jfflieu`, `environnement-full`, etc.).
  - `lighting_wildcard`: `[Random From Category]`, `[None]`, or any lighting wildcard (`Collection/Lighting/*`, `jff/ambiance-light`, etc.).
  - `camera_wildcard`: `[Random From Category]`, `[None]`, or any camera wildcard (`Collection/Camera/*`, `jff/camera-angle`, etc.).
  - `seed` (`INT`), optional `context` (`ZIGGART_CONTEXT`), and optional `custom_style_text`, `custom_action_text`, `custom_environment_text`, `custom_lighting_text`, `custom_camera_text` overrides.
- **Outputs**: `stage_data` (`ZIGGART_STAGE`), `style_str` (`STRING`), `action_str` (`STRING`), `environment_str` (`STRING`), `lighting_str` (`STRING`), `camera_str` (`STRING`).

---

### 11. Ziggart Krea2 Prompt Assembler (`Qwen3VL-4B`)

*Class: `ZiggartKrea2PromptAssembler` | Category: `Ziggart/Krea2 Prompt Director`*

Assembles `char_1_slot`, optional `char_2_slot`, and `stage_data` into the final **Krea2 (`Qwen3VL-4B`)** prompt. Automatically switches between the **Solo** structure (`(char 1 action)`) and **Duo** structure (`(char 2) + (char 2 anatomy) + (char 2 outfit) + (shared action)`) when `char_2_slot` is connected and `enable_secondary_character = True`.

- **Compiler Policies (`krea2_policy`)**:
  - `scoped` *(Default)*: Parenthesized semantic blocks with a leading subject count anchor (`1 woman, (Render Style: ...) (<char_1>) ...`).
  - `balanced`: 9 ordered natural-language IR slots with clause deduplication.
  - `compact`: Condenses background clauses to maximize subject token budget.
  - `rich`: Retains all atmospheric, support, and quality clauses.
- **Outputs**: `krea2_compiled_prompt` (`STRING`), `char_1_detailer_prompt` (`STRING`), `char_2_detailer_prompt` (`STRING`), `krea2_stats_and_metadata_json` (`STRING` including `qwen3vl_tokens_estimated`).

---

### 12. Ziggart Krea2 Master Prompt Director (All-in-One)

*Class: `ZiggartKrea2MasterPromptDirector` | Category: `Ziggart/Krea2 Prompt Director`*

Combines Nodes 8–11 (`ZiggartThemeUniverseContext`, `ZiggartCharacterUnitBuilder` ×2, `ZiggartSceneStageAtmosphere`, and `ZiggartKrea2PromptAssembler`) into a **single all-in-one node** with live `populated_text` feedback and the **`🎲 Pre-Generate Prompt (Test Without Queue)`** button in ComfyUI.

- **Outputs**: `krea2_compiled_prompt` (`STRING`), `populated_text` (`STRING`), `char_1_detailer_prompt` (`STRING`), `char_2_detailer_prompt` (`STRING`), `krea2_stats_and_metadata_json` (`STRING`).

---

### 12B. Ziggart Krea2 Trio & Ensemble Director (3-Char + Spatial Layout)

*Class: `ZiggartKrea2TrioEnsembleDirector` | Category: `Ziggart/Krea2 Prompt Director`*

Extends the Krea2 Prompt Director from Duo to **3 full Character Slots** (`char_1_slot`, `char_2_slot`, `char_3_slot` — supporting `Primary`, `Secondary`, and `Tertiary` roles) + an optional **Companion / Mount / Prop** descriptor (`companion_or_prop_text`), and outputs both the compiled Krea2 prompt and an enriched `ZIGGART_SPATIAL_LAYOUT`.

- **Seamless Stage & Context Connections**:
  - `stage_data` (`ZIGGART_STAGE`): Connects directly from **Ziggart Krea2 Scene Stage (`ZiggartSceneStageAtmosphere`)**.
  - `context` (`ZIGGART_CONTEXT`): Connects directly from **Ziggart Krea2 Theme & Universe Context (`ZiggartThemeUniverseContext`)**. When `context` is connected, any unconnected character slots (`char_1_slot`, `char_2_slot`, `char_3_slot`) are **automatically populated with distinct canonical characters** from the Theme/Universe (with `used_char_ids` deduplication), and `stage_data` is auto-generated if unconnected!
- **Outputs**: `krea2_compiled_prompt` (`STRING`), `base_scene_prompt` (`STRING`), `char_1_detailer_prompt` (`STRING`), `char_2_detailer_prompt` (`STRING`), `char_3_detailer_prompt` (`STRING`), `spatial_layout` (`ZIGGART_SPATIAL_LAYOUT` — includes region boxes + embedded `base_scene_prompt`, `compiled_prompt`, `char_prompts`, and stage style/lighting context), `krea2_stats_and_metadata_json` (`STRING`).

---

### 12C. Ziggart Spatial Layout & BBox Designer (Interactive Regions)

*Class: `ZiggartSpatialLayoutDesigner` | Category: `Ziggart/Krea2 Prompt Director`*

Lets you design up to 4 normalized `[x1, y1, x2, y2]` bounding-box regions (`Char 1`, `Char 2`, `Char 3`, `Prop / Foreground`) using built-in **Layout Presets (`layout_preset`)**, sliders, or the **interactive 2D drag-and-resize canvas widget** inside the node. Selecting a `layout_preset` immediately snaps the 2D canvas boxes to that formation so you can fine-tune them visually with your mouse. Connects **optionally** to **Ziggart Regional Conditioning Composer** (or to any Detailer / **BBox Crop** via `bboxes`).

- **Outputs**: `spatial_layout` (`ZIGGART_SPATIAL_LAYOUT`), `bboxes` (`ZIGGART_BBOX`), `layout_preview_image` (`IMAGE`), `layout_json` (`STRING`).

---

### 12D. Ziggart Regional Conditioning Composer (Multi-Char Masking)

*Class: `ZiggartRegionalConditioningComposer` | Category: `Ziggart/Krea2 Prompt Director`*

Eliminates multi-character attribute bleeding and boundary seams by composing spatially masked ComfyUI `CONDITIONING` with four key architectural upgrades:
1. **Partition-of-Unity Soft Masks (`mask_mode = "gaussian_soft_partition"` | `"cosine_feathered_partition"` | `"linear_box_legacy"`, `normalize_overlap = True`)**:
   - Builds smooth 2D plateau-Gaussian or raised-cosine masks for each active region and normalizes overlapping regions weighted by priority (`weight`) so $\sum_i M_i(y, x) \le 1.0$ everywhere—preventing double-counted conditioning and fused limbs in overlap zones.
2. **Complementary Background Masking**:
   - Automatically computes $M_{\text{bg}}(y, x) = \text{clamp}(1.0 - \sum_i M_i(y, x), \text{min}=\text{base\_prompt\_strength}, \text{max}=1.0)$ so `base_scene_prompt` guides empty background areas at full `1.0` strength while softly anchoring character boxes at `base_prompt_strength` (default `0.35`).
3. **Scene Context Harmonization (`context_harmonization`)**:
   - `inject_base_style_and_lighting` *(Default)*: Automatically fuses the global render style, environment, and lighting context into each regional character prompt so every region denoises under identical lighting and art style.
   - `conditioning_concat_base`: Concatenates `base_conditioning` tokens onto each regional character conditioning.
   - `isolated_region_prompt`: Encodes only the raw regional prompt.
4. **Timestep Range Scheduling & Late-Step Global Unification (`regional_start_percent`, `regional_end_percent`, `full_scene_prompt`)**:
   - Restricts regional masks to `[regional_start_percent, regional_end_percent]` (e.g. `0.0 -> 0.70`) to lock character positions and outfits during early/mid composition steps, then automatically appends an unmasked global unification pass from `regional_end_percent -> 1.0` (using `full_scene_prompt` or the compiled ensemble prompt) so late denoising steps seamlessly unify hands, lighting, and borders while running only 1 UNet pass per step.
- **Auto-Fill from `spatial_layout`**: When `spatial_layout` is connected directly from **Ziggart Krea2 Trio & Ensemble Director**, `base_scene_prompt`, `char_1..3_prompt`, and `full_scene_prompt` are automatically read from `spatial_layout` if their text pins are left blank.
- **Outputs**: `regional_conditioning` (`CONDITIONING`), `region_masks_preview` (`IMAGE` — renders the true Partition-of-Unity soft mask heatmap), `region_bboxes` (`ZIGGART_BBOX`), `layout_summary_json` (`STRING`).

---

## Detailer, Grounding & VLM Suite

### 13. Detailers Krea2

*Class: `ZiggartDetailerKrea2` | Category: `Ziggart/Detailer`*

Prompt-guided open-vocabulary localization with **WeVisOne-VL** and high-density resampling with **Krea 2 Turbo**.

#### Inputs

| Input | Type | Description |
| :--- | :--- | :--- |
| `image` | `IMAGE` | Input RGB/RGBA image or batch of images. |
| `model` / `clip` / `vae` | `MODEL` / `CLIP` / `VAE` | Diffusion model (Krea 2 Turbo), text encoder, and VAE. |
| `detector_model` / `detector_mmproj` | Dropdown | WeVisOne-VL GGUF model and vision projector from `models/LLM/GGUF/`. |
| `detection_prompt` | `STRING` | Natural language target to detect (e.g. `eyes`, `face`, `hands`). |
| `detail_positive_prompt` | `STRING` | Positive prompt applied when resampling detected crops. |
| `detail_negative_prompt` | `STRING` | Negative prompt for crop resampling. |
| `crop_factor` | `FLOAT` (1.0 - 4.0) | Context padding multiplier around the detected box (default: `1.5`). |
| `target_detail_resolution` | `INT` (256 - 2048) | Upscaling dimension before diffusion sampling (default: `768`). |
| `steps` / `cfg` / `denoise` | `INT` / `FLOAT` / `FLOAT` | Sampling parameters (defaults: `8` steps, `1.5` CFG, `0.40` denoise). |
| `sampler_name` / `scheduler` | Dropdown | Sampler and scheduler (defaults: `euler`, `simple`). |
| `seed` | `INT` | Random seed for sampling. |
| `max_detections` | `INT` (1 - 20) | Maximum number of detected regions to refine per image (default: `2`). |
| `feather_mask` | `INT` (0 - 128) | Gaussian blur radius in pixels for seamless border blending (default: `16`). |
| `free_vram_after` | `BOOLEAN` | Unloads detector VLM from VRAM before Krea 2 Turbo sampling (default: `True`). |
| `use_latent_mask` *(optional)* | `BOOLEAN` | Attaches feathered `noise_mask` to the crop latent during sampling (default: `True`). |
| `skip_upscale_if_larger` *(optional)* | `BOOLEAN` | Preserves native crop resolution if already larger than `target_detail_resolution` (default: `True`). |
| `encode_final_latent` *(optional)* | `BOOLEAN` | Encodes the final composited image into the `latent` output pin (default: `True`). |
| `vlm_config` *(optional)* | `GGUF_VL_MODEL` | Shared model config from **GGUF VLM Loader**. |

#### Outputs

- `image` (`IMAGE`): Full composited image with refined regions seamlessly blended.
- `cropped_refined` (`IMAGE`): Batch of high-resolution refined crops.
- `cropped_base` (`IMAGE`): Batch of original crops before refinement.
- `detection_preview` (`IMAGE`): Preview image with colored bounding boxes and dimensions.
- `mask` (`MASK`): Full-size composite mask of modified areas.
- `latent` (`LATENT`): Latent representation of the final image (safely resolves scalar, tuple, or callable `vae.downscale_ratio` for Qwen Image, Flux, and Wan VAEs).

---

### 14. Detailers Krea2 (VLM Auto-Prompt)

*Class: `ZiggartAutoPromptDetailer` | Category: `Ziggart/Detailer`*

Solves multi-instance detailing where a single static prompt does not fit every detected object. While the VLM is loaded for detection, it inspects each padded crop individually and writes a custom descriptive micro-prompt before unloading once and handing off to Krea 2 Turbo.

- **Key Additional Inputs**:
  - `prompt_instruction` (`STRING`): Instructions telling the VLM how to describe each cropped region.
  - `base_positive_suffix` (`STRING`): Quality tags appended to every VLM-generated crop prompt (default: `"ultra-detailed, sharp focus, high resolution, 8k"`).
- **Additional Output**: `generated_prompts` (`STRING`) — JSON log showing the exact prompt generated for each `frame_index` and `detection_id`.

---

### 15. Multi-Character Grounded Krea2 Detailer

*Class: `ZiggartMultiSubjectDetailer` | Category: `Ziggart/Detailer`*

Purpose-built for `duo_all`, `trio_all`, `romantic_all`, **Ziggart Canonical Theme Resolver**, and **Krea2 Prompt Director** scenes. Locates up to 3 distinct targets with WeVisOne-VL in Phase 1, unloads the VLM once, and refines each subject crop with Krea 2 Turbo using its own dedicated character prompt in Phase 2.

#### Inputs

| Input | Type | Description |
| :--- | :--- | :--- |
| `image` / `model` / `clip` / `vae` | `IMAGE` / `MODEL` / `CLIP` / `VAE` | Input image batch and Krea 2 Turbo pipeline. |
| `detector_model` / `detector_mmproj` | Dropdown | WeVisOne-VL GGUF model and projector. |
| `subject_1_target` / `subject_1_detail_prompt` | `STRING` | Target label (e.g. `"female character"`) and dedicated positive prompt for Subject 1 (wire from `character_1_prompt` or `char_1_detailer_prompt`). |
| `subject_2_target` / `subject_2_detail_prompt` | `STRING` | Target label (e.g. `"male character"`) and dedicated positive prompt for Subject 2 (leave prompt blank to skip). |
| `subject_3_target` / `subject_3_detail_prompt` | `STRING` | Target label (e.g. `"creature or companion"`) and dedicated positive prompt for Subject 3 (leave prompt blank to skip). |
| `detail_negative_prompt` | `STRING` | Shared negative prompt for crop refinement. |
| `crop_factor` / `target_detail_resolution` | `FLOAT` / `INT` | Context padding (`1.5`) and crop upscale resolution (`768`). |
| `steps` / `cfg` / `denoise` / `feather_mask` | `INT` / `FLOAT` / `FLOAT` / `INT` | Sampling and blending settings (`8` steps, `1.5` CFG, `0.40` denoise, `16`px feather). |

#### Outputs

- `image` (`IMAGE`): Final composited image with all detected subjects refined using their respective prompts.
- `cropped_refined` (`IMAGE`): Batch of refined subject crops.
- `detection_preview` (`IMAGE`): Preview image showing bounding boxes for all detected subjects.
- `composite_mask` (`MASK`): Full-size composite mask of all refined regions.
- `subjects_log_json` (`STRING`): JSON log of detected subjects, boxes, and applied prompts.

---

### 15B. Ziggart Closed-Loop Self-Healing Detailer (Iterative Krea2)

*Class: `ZiggartClosedLoopSelfHealingDetailer` | Category: `Ziggart/Detailer`*

Autonomous `1..max_iterations` self-healing loop combining quality scoring (`1.0–10.0`), **Detailers Krea2** resampling, **Ziggart Contour Mask Refiner**, and **Ziggart Color & Frequency Matcher**:
1. Scores each target crop before refinement and **skips crops already `>= target_score`**.
2. Iteratively resamples failing crops up to `max_iterations` (`base_denoise + step_denoise_boost`), re-scoring each pass.
3. Always retains the **highest-scoring candidate** (`never_degrade = True`).

- **Outputs**: `healed_image` (`IMAGE`), `final_best_score` (`FLOAT`), `iterations_run` (`INT`), `healed_mask` (`MASK`), `healing_audit_json` (`STRING`).

---

### 15C. Ziggart Color & Frequency Matcher (Reinhard Tone Lock)

*Class: `ZiggartColorAndFrequencyMatcher` | Category: `Ziggart/Detailer`*

Eliminates skin-tone shifts and local lighting seams after high-denoise (`0.50–0.75`) detailer passes using perceptual Reinhard color transfer (`lab_reinhard_transfer`, `rgb_mean_std`, `luminance_only_lock`, `chroma_only_lock`) combined with frequency-separated detail reconstruction.

- **Outputs**: `matched_image` (`IMAGE`), `difference_heatmap` (`IMAGE`).

---

### 15D. Ziggart Contour Mask Refiner (Silhouette Matting)

*Class: `ZiggartContourMaskRefiner` | Category: `Ziggart/Detector`*

Refines rectangular bounding boxes (`bboxes_json` or `bboxes`) into tight subject-contour alpha masks using border-background contrast, Sobel edge energy, morphological closing, and smooth feathering—preventing background halos around fingers, hair strands, and weapons.

- **Outputs**: `combined_contour_mask` (`MASK`), `crop_contour_masks` (`MASK` — connects to `ZiggartStitchByBBox.custom_crop_masks`), `contour_overlay_preview` (`IMAGE`), `refined_bboxes` (`ZIGGART_BBOX`).

---

### 16. Krea2 VLM Smart Tile Upscaler

*Class: `ZiggartSmartTileUpscaler` | Category: `Ziggart/Detailer`*

Upsamples an image by `upscale_by` (1.0×–4.0×), divides it into overlapping mod-8 tiles, refines each tile with Krea 2 Turbo, and blends them onto a weighted feather canvas.

#### Inputs

| Input | Type | Description |
| :--- | :--- | :--- |
| `image` | `IMAGE` | Source image or batch to upscale. |
| `model` / `clip` / `vae` | `MODEL` / `CLIP` / `VAE` | Krea 2 Turbo diffusion pipeline. |
| `upscale_by` | `FLOAT` (1.0 - 4.0) | Upscale multiplier (default: `2.0`). |
| `tile_size` / `tile_overlap` | `INT` / `INT` | Tile dimensions (default: `768`) and overlap stride in pixels (default: `128`). |
| `enable_vlm_tile_prompts` | `BOOLEAN` | When `True` (default), uses the GGUF VLM to describe each tile individually so background tiles do not hallucinate subjects. Set to `False` for fast pure-Krea2 tiled upscaling without loading a VLM. |
| `base_positive_prompt` / `negative_prompt` | `STRING` | Global quality suffix and negative prompt. |
| `steps` / `cfg` / `denoise` | `INT` / `FLOAT` / `FLOAT` | Defaults: `8` steps, `1.5` CFG, `0.35` denoise. |
| `vlm_model` / `vlm_mmproj` / `vlm_config` *(optional)* | Dropdown / `GGUF_VL_MODEL` | VLM used when `enable_vlm_tile_prompts` is enabled. |

#### Outputs

- `upscaled_image` (`IMAGE`): Seamlessly blended high-resolution image.
- `tile_batch` (`IMAGE`): Batch of individual refined tiles.
- `tile_prompts` (`STRING`): JSON log of tile coordinates and prompts.

---

### 17. WeVisOne-VL Detector

*Class: `ZiggartWeVisOneDetector` | Category: `Ziggart/Detector`*

Standalone visual grounding node using WeVisOne-VL. Extracts bounding boxes, segmentation masks, cropped patches, and JSON coordinates without running diffusion.

- **Inputs**: `image`, `detector_model`, `detector_mmproj`, `detection_prompt`, `crop_factor`, `max_detections`, `feather_mask`, `free_vram_after`, and optional `vlm_config`.
- **Outputs**: `detection_preview` (`IMAGE`), `mask` (`MASK`), `cropped_images` (`IMAGE`), `bboxes_json` (`STRING`).

---

### 18. BBox Crop & BBox Feathered Stitch

*Classes: `ZiggartCropByBBox` & `ZiggartStitchByBBox` | Category: `Ziggart/Detector`*

Decouples Ziggart's mod-8 padded cropping and Gaussian feathered compositing so you can route detected regions through **any** external ComfyUI nodes (e.g. ControlNet, IPAdapter, Flux Redux, custom KSamplers, face swappers).

1. **BBox Crop (`ZiggartCropByBBox`)**:
   - **Inputs**: `image`, `bboxes_json` (from **WeVisOne-VL Detector**, **GGUF Quality & Anatomy Critic**, or **GGUF Mask-Aware Inpaint Prompter**), `target_resolution` (`768`), `crop_factor_override` (`0.0` = use JSON padding), `skip_upscale_if_larger`, `feather_mask`.
   - **Outputs**: `cropped_images` (`IMAGE`), `crop_masks` (`MASK`), `stitch_pipe` (`ZIGGART_STITCH_PIPE`).
2. **BBox Feathered Stitch (`ZiggartStitchByBBox`)**:
   - **Inputs**: `stitch_pipe` (`ZIGGART_STITCH_PIPE`), `refined_crops` (`IMAGE`), `feather_mask` (`16`), `blend_opacity` (`0.0–1.0`).
   - **Outputs**: `image` (`IMAGE`), `composite_mask` (`MASK`).

---

### 19. GGUF Vision Prompt, GGUF VLM Loader, OpenAI-Compatible VLM Loader & Batch Folder Captioner

*Classes: `ZiggartGGUFVisionPrompt`, `ZiggartGGUFVLMLoader`, `ZiggartOpenAIVLMLoader`, `ZiggartBatchFolderVisionCaptioner` | Category: `Ziggart/LLM`*

- **GGUF Vision Prompt (`ZiggartGGUFVisionPrompt`)**: Sends optional images (`image`, `detail_crop`, `reference_image`) to a local or remote VLM—or runs in pure text-only LLM mode when `image` is omitted or `mmproj = "[None (Text-Only LLM)]"` (standalone or via `ZiggartGGUFVLMLoader`)—with custom system/user instructions, optional `min_p`/`repeat_penalty`/`presence_penalty` controls, 1-wire `prompt_bundle` (`ZIGGART_VLM_PROMPT_BUNDLE`) input (warning automatically if a connected `vlm_config` has a smaller `context_size` than the bundle recommends, and supporting `json_schema` both via the dedicated node widget and `prompt_bundle` passed through to `response_format`), built-in **`caption_preset`** templates & **`verbosity`** levels (`short`, `medium`, `detailed`), optional `verbose_cli` toggle for live `[Ziggart VLM]` console lifecycle logs and `tok/s` stats, independent **Composition**, **Subject**, and **Style** specialist passes, and a `vision_session` (`ZIGGART_VISION_SESSION`) output for interactive multi-turn review.
- **GGUF Vision Prompt Templates (Krea2) (`ZiggartGGUFVisionPromptTemplates` | `web/ziggart_vlm_prompt_templates.js`)**: Provides prebuilt, editable `system_prompt` and `user_prompt` templates, a synced `enable_thinking` boolean output, optional `reasoning_effort` (`auto` / `max` / `xhigh` / `high` / `medium` / `low` / `off`), and official model-recommended sampling & loop-control widgets (`temperature`, `top_p`, `top_k`, `min_p` with `0.005` step, `repeat_penalty`, `presence_penalty`, `max_tokens`, `context_size`) plus a 1-wire `prompt_bundle` (`ZIGGART_VLM_PROMPT_BUNDLE`) pipe tailored to **27 open-source GGUF & Magnitude VLMs** (`Qwen3.5-9B`, `Qwen3.5-27B`, `Qwen3.8-27B`, `Qwen3.8-Flash-Next (180B-A6B)`, `Qwen4-35B-A3B`, `Qwen3-VL (8B / 32B)`, `Ornith-1.5-9B`, `Gemma-4-E4B`, `Gemma-4-12B`, `Gemma-4-26B-A4B`, `Gemma-4-31B`, `GLM-4.6V-Flash (9B)`, `GLM-4.1V-9B-Thinking`, `GLM-5.3-Flash (321B-A18B)`, `Inkling-2-Mini`, `Inkling-2-Small`, `Nemotron-3.5-Super-VL (120B-A12B)`, `DeepSeek-V4.1-Flash (Text-Only MoE)`, `JoyCaption Beta One`, `InternVL3.5 (4B / 8B)`, `MiniCPM-V 4.5 (8B)`, `Ministral-3 (3B / 8B)`, `Pixtral-12B`, `MiMo-VL-7B`, `NemoChonk-Nano-95B-A7B (Mistral 5 MoE)`, `Muse-Glimmer-1.5-30B`, and `Generic VLM (Universal Fallback)`). Every template enforces Krea 2 / `Qwen3-VL-4B` rules (single continuous plain-text paragraph under 512 tokens, front-loaded subject & tactile materials, physical contact anchors, positive-only phrasing without quality buzzwords, and quoted typography) alongside model-specific thinking/non-thinking controls (e.g. `/nothink` for Ornith, English-only lock for GLM-4V, ultra-minimal system prompt for Inkling-2-Mini, `[THINK]...[/THINK]` reasoning-only `min_p=0.005` / `top_p=1.0` for NemoChonk-Nano, and dynamically synced `Reasoning strength: low/medium/high/xhigh` ATEM channel isolation for Muse-Glimmer-1.5). Changing `model_preset` or `thinking_mode` live-populates the editable prompt boxes, sampling widgets, and `default_reasoning_effort` in the UI (changing `detail_level` preserves your selected `reasoning_effort`) without overwriting saved edits on workflow reload, and includes a **`🔄 Reset to Selected Template`** button plus optional `extra_instructions`. Connect either the single **`prompt_bundle`** wire (recommended) or individual `(system_prompt, user_prompt, enable_thinking, ...)` wires into **GGUF Vision Prompt** with `caption_preset` set to `custom (use system_prompt & prompt)`.
- **GGUF VLM Loader (`ZiggartGGUFVLMLoader`)**: Outputs a `GGUF_VL_MODEL` (`vlm_config`) pin shared across any Ziggart VLM or Detailer node; supports `[None (Text-Only LLM)]` mode, `kv_cache_type` (`f16`, `q8_0`, `q4_0`), `n_batch`, `enable_prefix_cache`, `prefix_cache_mb`, `image_min_tokens`, `verbose_cli` (shared across connected nodes), `request_timeout` (`default: 300s`, up to `3600s`), optional `draft_model` dropdown (listing `models/LLM/GGUF` with `dflash`/`draft` GGUFs prioritized first, defaulting to `[None]`, while preserving legacy path compatibility via `VALIDATE_INPUTS`) + `speculative_dflash` (`off` / `draft-dflash` / `draft-dflash2`, mutually exclusive with `speculative_mtp`, passed as `--model-draft` and `--spec-type` on `llama-server`), and `backend` selection (`auto`, `in_process_gguf`, `llama_server` with optional `llama_server_path` and `auto_download_llama_server` for official `ggml-org/llama.cpp` Windows CUDA builds into gitignored `bin/llama.cpp/`, including automatic once-per-session portable upgrade when an older binary reports an unknown model architecture or `mtmd` projector type — e.g. **`b13465+`** for `NemoChonk-Nano` / `nemochonk` and **PR #35153+** for `Muse-Glimmer-1.5` vision `mmproj`). Managed `llama_server` runs with `--parallel 1` (dedicating 100% of `--ctx-size` to the active request), is contained inside a Windows `KILL_ON_JOB_CLOSE` Job Object so no orphan process survives a crash, streams SSE tokens internally so `request_timeout` acts as a per-token idle timeout during long thinking passes, enforces clean VRAM eviction when switching between `in_process_gguf`, `llama_server`, and `magnitude`, and appends recent `llama-server` stderr lines on HTTP/timeout failures.
- **Multi-Architecture VLM Support**: Automatically reads GGUF header metadata (`general.architecture`, `tokenizer.chat_template`) to select the native `llama-cpp-python` handler (`Gemma4ChatHandler`, `Gemma3ChatHandler`, `Qwen35ChatHandler`, `Qwen3VLChatHandler`, `Qwen25VLChatHandler`, `GenericMTMDChatHandler`, or `MTMDChatHandler`), sets Gemma 4 `n_ubatch` sizing, propagates `enable_thinking` and `reasoning_effort` live per turn, guards in-process multimodal runs against M-RoPE / Qwen3.5 physical KV cache exhaustion (pre-flight vision KV estimation + `max_tokens` clamping, plus automatic `model.reset()` and clear guidance if KV slots fill up), strips `<think>`, Mistral `[THINK]...[/THINK]`, Gemma 4 `<|channel>thought...<channel|>`, `<thought>` reasoning blocks, Muse-Glimmer ATEM `to=self` private channels & `<atem:function_calls>...</atem:function_calls>` blocks, and stray `<atem:...>` XML tags cleanly, and unwraps `<answer>...</answer>` tags (such as `GLM-4.1V-9B-Thinking`). When `backend = "auto"`, models using newer `llama.cpp` architectures not yet in your installed `llama-cpp-python` wheel (such as **Inkling-2-Mini** `inkling2_loop`, **Muse-Glimmer-1.5-30B** `muse-glimmer`, and **Mistral 5 / NemoChonk** `mistral5`/`nemochonk`) automatically route/fail over once to the managed local `llama-server` subprocess and cleanly terminate it on unload to free VRAM. *(Note: earlier third-party `Inkling-2-Mini` quants using the pre-mainline `inkling2` metadata/`block_count=48` schema must be replaced with updated `unsloth/Inkling-2-Mini-GGUF` `inkling2_loop` weights.)*
- **Split / Multi-File GGUF Models (e.g. `unsloth/Qwen4-35B-A3B-GGUF`)**:
  - **Folder layout**: Keep all split parts of a quant together in the same folder under `ComfyUI/models/LLM/GGUF/` (e.g. `Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` + `-00002-of-00002.gguf`, with `Qwen4-35B-A3B/mmproj-F16.gguf`). The `model` dropdown automatically hides secondary shards (`-00002-of-…`), normalizes shard-2 overrides to shard 1, verifies all sibling shards exist before launch, and routes `qwen4exp`, `muse-glimmer`, `muse_glimmer`, `mistral5`, and `nemochonk` directly to managed `llama-server` when `backend = "auto"`.
  - **Engram / extra shards (`extra_shards`)**: Pass comma- or newline-separated `.gguf` / `.gguf_file` paths (e.g. `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`) to `llama-server --shard` (`--ple`) to swap the engram table or load shards stored on another drive.
  - **16–24 GB VRAM & speed**: Set `n_cpu_moe` (e.g. `12`–`24`) to keep early MoE expert layers in system RAM (`--n-cpu-moe`), optionally pin specific tensors via `override_tensors` (e.g. `per_layer_token_embd=CPU` → `-ot`), toggle `speculative_mtp = True` for built-in MTP speculative decoding (`--spec-type draft-mtp --spec-draft-n-max 2`, ~1.5× faster on Qwen4), or pass `draft_model` + `speculative_dflash = "draft-dflash2"` for DFlash/DFlash2 speculative decoding on models like **Muse-Glimmer-1.5-30B**. Enabling any of these flags under `backend = "auto"` routes directly to managed `llama-server`.
  - **NemoChonk-Nano-95B-A7B & Muse-Glimmer-1.5-30B quick settings**:
    - **`AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF` (`Q4_K_M`, ~59 GB split)**: Select `"NemoChonk-Nano 95B-A7B Uncensored Q4 (MoE · HF)"` in `ZiggartMagnitudeMoELoader` (ensure ~70–75 GB free on NVMe SSD; add a compatible `mmproj` locally if using vision). If running directly on `llama-server`, **`llama.cpp` build `b13465+`** (PR #35028) is required for the `nemochonk` architecture. Reasoning-only model (`low` / `high` / `max` only — Ziggart automatically maps `off` → `low` and `xhigh` → `max`, never sends `enable_thinking: False`, and preserves `min_p=0.005` during fallback retries).
    - **`AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF` (`IQ3_XXS`, ~11.14 GB)**: Runs on `llama-server` (`build 12774+` for text-only + `draft-dflash2`; **PR #35153+ / latest release** required for the `muse-glimmer-1.5` vision `mmproj` — auto-upgraded into `bin/llama.cpp/` when `auto_download_llama_server=True`; also available in Magnitude as `"Muse-Glimmer 1.5 30B Uncensored (Dense · Vision + Chat)"` in `Q4_K_M`). On a **16 GB VRAM GPU** with vision (`mmproj` BF16 ~3.85 GB), set `mmproj_on_gpu = False` (`--no-mmproj-offload`) and `kv_cache_type = "q8_0"` (or `"q4_0"` for `16384+` ctx) to avoid OOM; text-only fits cleanly in VRAM with `gpu_layers = -1`.
  - **Thinking effort (`reasoning_effort`)**: Available on **GGUF Vision Prompt**, **Ziggart Magnitude Chat & Vision**, and **GGUF Vision Prompt Templates (Krea2)** (`auto` / `max` / `xhigh` / `high` / `medium` / `low` / `off`, propagated through `prompt_bundle`, **Vision Prompt Review & Chat Gate**, `/ziggart/v1/chat/completions`, and mapped per model family across `llama-server`, Magnitude, and vLLM retries).
- **OpenAI-Compatible VLM Loader (`ZiggartOpenAIVLMLoader`)**: Outputs a compatible `GGUF_VL_MODEL` handle targeting vLLM, Ollama, LM Studio, external `llama-server`, or OpenAI-compatible HTTP endpoints with non-streaming and SSE streaming responses (`stream_options: {"include_usage": true}`), `model_name = "auto"` (or blank) model-ID auto-discovery via `GET /v1/models`, `chat_template_kwargs` (`enable_thinking` / `reasoning_effort`) and native `repetition_penalty` forwarding (with automatic 400/422 fallback for strict cloud APIs), `reasoning_content` / `reasoning` extraction, `request_timeout` up to `3600s`, and `verbose_cli` logging.
- **Batch Folder Vision Captioner (`ZiggartBatchFolderVisionCaptioner`)**: Captions an entire folder of images in one node pass using `MODEL_MANAGER.chat_batch` without reloading weights between images, writing atomic per-image `.txt` sidecars, optional master `.txt`, and a `.ziggart_batch_manifest.json` checkpoint for interrupt-safe resume.

---

### 19A. Ziggart Folder Image Batch & Queue Loader

*Class: `ZiggartFolderImageQueueLoader` | Category: `Ziggart/LLM` | Web UI: `web/ziggart_folder_queue.js`*

Scans a folder of images (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tif`, `.tiff`, `.gif`, `.avif`, `.tga`, `.ico`, `.jfif`), reports how many queues are needed to parse every image one-by-one into **GGUF Vision Prompt**, and loads one image per queue pass as `image_index` increments.

- **Inputs**:
  - `folder_path` (`STRING`): Folder containing images (supports absolute paths, `~`, env vars, or relative to ComfyUI `input/`).
  - `image_index` (`INT`, `control_after_generate: True`, defaults to `increment`): 0-based index of the image to load.
  - `sort_method` (`COMBO`): `natural_alphabetical`, `date_modified_asc`, `date_modified_desc`, or `random_seeded`.
  - `include_subfolders` (`BOOLEAN`): Optional toggle to recursively scan subdirectories.
  - `skip_existing_txt` (`BOOLEAN`): Optional toggle to skip images that already have a non-empty companion `<image_name>.txt` file next to them.
  - `loop_index` (`BOOLEAN`): Wraps `image_index % total` when `True`, or clamps at the last image when `False`.
  - `filename_filter` / `seed` / `status_text`: Optional filter pattern, random seed, and live status display.
- **Interactive UI Buttons**:
  - **`🔍 Scan Folder & Count Queues`**: Scans the folder immediately without running the workflow and displays total images, skipped `.txt` count, and the exact number of queues needed.
  - **`🔄 Reset Index to 0`**: Resets `image_index` back to `0`.
  - **`▶️ Queue All Remaining Images (1-by-1)`**: Scans the folder and automatically submits every remaining image (`image_index` from current index to `total_queues_needed - 1`) to ComfyUI's queue one-by-one.
- **Outputs**: `image` (`IMAGE`), `mask` (`MASK`), `filename_stem` (`STRING`), `filename` (`STRING`), `file_path` (`STRING`), `directory` (`STRING`), `current_index` (`INT`), `total_queues_needed` (`INT`), `remaining_queues` (`INT`), `queue_summary` (`STRING`).

---

### 19B. Ziggart Vision Prompt TXT & Wildcard Line Saver

*Class: `ZiggartVisionPromptTxtSaver` | Category: `Ziggart/LLM` (`OUTPUT_NODE = True`)*

Receives the prompt text output from **GGUF Vision Prompt**, optionally converts multi-line or Markdown descriptions into a single clean line, and appends a new line to a master `.txt` / wildcard file on each pass (guaranteeing **1 prompt = 1 line** and **0 empty lines**).

- **Inputs**:
  - `prompt_text` (`STRING`): Connect the `answer` output from **GGUF Vision Prompt**.
  - `output_folder` & `master_filename` (`STRING`): Destination folder and master `.txt` filename (e.g. `all_prompts_krea2.txt`).
  - `write_mode` (`COMBO`): `append_new_line` (adds a new line per pass) or `overwrite_file`.
  - `flatten_to_single_line` (`BOOLEAN`, default `True`): Collapses multi-line/multi-paragraph outputs into a single line (`' '.join(text.split())`) with zero internal newlines or empty lines.
  - `clean_markdown_formatting` (`BOOLEAN`, default `False`): Strips Markdown headers (`**Attire & Accessories:**`, `### Heading`), bold/italic markers, and bullet prefixes (`- `) before flattening.
  - `skip_duplicate_lines` (`BOOLEAN`, default `True`): Skips appending if the exact formatted line already exists in the master `.txt` file.
  - `save_individual_sidecar_txt` (`BOOLEAN`, default `False`): Also saves an individual `<image_name>.txt` sidecar file per pass (pairs with `skip_existing_txt` on `ZiggartFolderImageQueueLoader`).
  - `line_prefix`, `line_suffix`, `source_image_path` (connect `file_path` from Folder Loader), `status_text`.
- **Outputs**: `formatted_prompt` (`STRING`), `master_file_path` (`STRING`), `total_lines_in_file` (`INT`), `status_report` (`STRING`).

---

### 19C. Ziggart Dataset Caption Curator & Trigger Injector (LoRA / Krea2)

*Class: `ZiggartDatasetCaptionCuratorAndTriggerInjector` | Category: `Ziggart/LLM` (`OUTPUT_NODE = True`)*

Batch Dataset Caption Curator, Trigger Word Injector, and Token Budget QA Inspector designed for **Krea 2 / Flux / SDXL LoRA & Fine-Tuning datasets** as well as master wildcard files. Scans a folder of images and `.txt` sidecar captions, cleans VLM artifacts, enforces token budgets, and renders a color-coded visual QA Contact Sheet.

- **Inputs**:
  - `folder_path` (`STRING`): Path to the dataset folder containing images and `.txt` sidecar captions.
  - `write_mode` (`COMBO`):
    - `dry_run_preview_only`: Audits and previews curated captions and token badges without modifying files on disk.
    - `write_in_place_atomic`: Atomically updates `.txt` sidecar files next to each image via temporary file replacement.
    - `export_to_output_folder`: Writes curated `.txt` sidecar files into `output_folder_override`.
  - `trigger_word_prefix` & `trigger_word_suffix` (`STRING`): LoRA / concept trigger tokens injected idempotently at the start or end of each caption (never duplicated if already present).
  - `format_mode` (`COMBO`): `keep_original`, `natural_prose`, or `normalized_tags`.
  - `strip_vlm_boilerplate` (`BOOLEAN`, default `True`): Automatically removes VLM conversational prefixes (`"In this image, we see..."`, `"Here is a detailed description:"`, `"The image shows..."`).
  - `clean_markdown` (`BOOLEAN`, default `True`): Strips Markdown headers, bold/italic markers, and bullet lists into clean single-line prose.
  - `find_and_replace_rules` (`STRING`): Multi-line `old_phrase -> new_phrase` replacement rules (`->`, `=>`, or `=`).
  - `banned_phrases` (`STRING`): Comma- or newline-separated phrases to strip from every caption.
  - `max_token_budget` (`INT`, default `225`): Target CLIP / Qwen3VL / T5 token ceiling used to flag over-budget captions in the QA report and contact sheet.
  - `include_subfolders`, `output_folder_override`, `default_caption_if_missing`, `max_preview_tiles`.
- **Outputs**:
  - `qa_contact_sheet` (`IMAGE`): Visual contact sheet of dataset thumbnails with color-coded status badges (`OK` green, `HIGH` amber, `OVER` red, `MISSING TXT` crimson) and caption snippets.
  - `curated_captions_joined` (`STRING`): All curated captions joined one-per-line (ready for wildcard files or master prompt lists).
  - `qa_report_json` (`STRING`): Structured JSON audit report with `total_images`, `captioned_count`, `missing_txt_count`, `avg_tokens`, `min_tokens`, `max_tokens`, `over_budget_count`, and `duplicate_caption_count`.
  - `processed_count` (`INT`): Total number of captioned items processed.

---

### 19D. GGUF Vision Prompt Reviser & Prompt Revision Gate

*Classes: `ZiggartGGUFVisionPromptReviser` & `ZiggartPromptRevisionGate` | Category: `Ziggart/LLM`*

Enables iterative **Vision → Generate → Compare → Revise** loops (2–3+ passes) to converge toward a prompt that faithfully reproduces a target reference image:

```text
original_image ─► GGUF Vision Prompt ─► KSampler (Pass 1) ─► generated_image
     │                                                              │
     └──────────────────────────► GGUF Vision Prompt Reviser ◄──────┘
                                        │
                          (revised_prompt + diff_report)
                                        ▼
                                  KSampler (Pass 2 / 3)
```

- **GGUF Vision Prompt Reviser (`ZiggartGGUFVisionPromptReviser`)**:
  - **Inputs**: `original_image`, `generated_image`, `current_prompt`, VLM settings (`model`, `mmproj`, or shared `vlm_config` from `ZiggartGGUFVLMLoader`), `revision_mode` (`surgical_edit` or `full_rewrite`), `revision_focus` (`all`, `subject_and_details`, `composition_and_pose`, `style_and_lighting`, `colors_and_background`), `fidelity_threshold` (default `8.5`), `previous_diff_notes`, and `custom_instruction`.
  - **Outputs**:
    - `revised_prompt` (`STRING`): Corrected prompt ready for the next generation pass.
    - `diff_report` (`STRING`): Structured audit listing `Fidelity score`, `Missing or wrong` elements, `Hallucinated elements`, and `Notes`.
    - `fidelity_score` (`FLOAT`): Estimated visual fidelity (`1.0`–`10.0`).
    - `needs_revision` (`BOOLEAN`): `True` when `fidelity_score < fidelity_threshold`.
- **Ziggart Prompt Revision Gate (`ZiggartPromptRevisionGate`)**:
  - **Inputs**: `current_prompt`, `revised_prompt`, `needs_revision`, optional `latest_diff_report`, `previous_notes`, `iteration_label`, `force_use_revised`.
  - **Outputs**: `active_prompt` (`STRING`), `accumulated_notes` (`STRING` combining prior and latest diff reports for `previous_diff_notes`), and `continue_revision` (`BOOLEAN`).

---

### 19E. GGUF Vision Prompt Review & Chat (Interactive Pause & Multi-Turn Discussion)

*Class: `ZiggartGGUFVisionPromptChatGate` | Category: `Ziggart/LLM` | Web UI: `web/ziggart_vision_chat.js`*

Human-in-the-loop pause and multi-turn discussion gate placed directly after **GGUF Vision Prompt** or **Ziggart Magnitude Chat & Vision**. Instead of creating illegal graph cycles or re-queuing the entire workflow, the node pauses execution and lets you inspect the generated output, discuss visual or text details over unlimited turns (with either local GGUF or Magnitude SSD-tiered MoE models), hold a natural free-form conversation (`chat_mode = "free_chat"`), manually edit or roll back versions, and then release the approved text downstream:

```text
Image (optional) ─► GGUF Vision Prompt / Magnitude Chat & Vision ─(answer/response + vision_session)─► Review & Chat ─► CLIP / KSampler / SaveImage
                                                                                                             │      ▲
                                                                                             Pause & Wait ◄──┘      │
                                                                    Ask / Discuss / Refine / Free Chat ──────┴──────► In-place VLM/MoE pass (unlimited turns)
                                                                    Continue Workflow ──────────────────────────────► Frees VRAM & resumes workflow
```

- **Interactive UI (`web/ziggart_vision_chat.js`)**:
  - **Inline Panel + `⤢ Expand` Modal**: Compact review panel directly inside the ComfyUI node plus a full-size side-by-side modal showing a zoomable thumbnail preview of the source image (drag a box on the thumbnail to pin a **`focus_box`** crop on the next VLM turn!), large editable output box, word-level **`📊 Diff`** viewer, and scrollable conversation history.
  - **Live Token Streaming + `⏹ Stop` + `🧹 Reset Context`**: Watch VLM tokens stream in real time (`chat_stream` + `ziggart-vision-chat-delta`), abort generation mid-stream with **Stop**, or reset discussion history cleanly without losing edited versions.
  - **Two Conversation Modes (`chat_mode`)**:
    - **`prompt_review`** *(default)*: **`✨ Refine Prompt` (`Ctrl+Enter`)** sends your correction/instruction to the VLM (with original image(s) when present, or text-only wording when no image is attached, plus optional pinned `focus_box` crop and context-budget-trimmed history) to emit an updated complete prompt (`v2`, `v3`, ...); **`💬 Ask / Discuss` (`Ctrl+Shift+Enter`)** asks a factual question without overwriting your current prompt.
    - **`free_chat`**: Natural multi-turn chat with GGUF or Magnitude MoE models (vision or text-only) without prompt-rewriting wrappers—the UI switches to **`💬 Send` (`Ctrl+Enter`)** (sends your message as-is and updates the active output version) and **`📌 Side Question` (`Ctrl+Shift+Enter`)** (asks a quick question without replacing the active output).
  - **Manual Editing + Version History (`↩ Undo` & Version Selector)**: Edit the active output directly in the text box at any time and roll back to any previous version if an LLM pass moves away from what you wanted.
  - **`▶ Continue Workflow` & `✖ Cancel`**: Approves the active text (and automatically frees GGUF/Magnitude VRAM when `free_vram_on_continue = True`) or cleanly aborts execution via ComfyUI's interrupt mechanism.
- **Inputs**:
  - `prompt_text` (`STRING`, required): Connect `answer` from **GGUF Vision Prompt**, `response` from **Ziggart Magnitude Chat & Vision**, or any upstream text node.
  - `vision_session` (`ZIGGART_VISION_SESSION`, optional): Connect `vision_session` from **GGUF Vision Prompt** or **Ziggart Magnitude Chat & Vision** to auto-supply image(s), `ModelConfig` (GGUF, Magnitude MoE, or OpenAI-compatible), sampling/reasoning settings, and initial conversation context.
  - `pause_mode` (`always_pause` / `bypass_passthrough`): Switch to `bypass_passthrough` for unattended batch queues without rewiring.
  - `free_vram_on_continue` (`BOOLEAN`, default `True`): Unloads the GGUF/Magnitude VLM right before passing `final_prompt` downstream. *(Tip: set `free_vram_after = False` on `GGUF Vision Prompt`—or `unload_after_run = False` on `Ziggart Magnitude Chat & Vision` with `unload_mode = stop_model` on `Ziggart Magnitude MoE Loader`—so the model stays warm across chat turns, then let this node release VRAM on Continue before diffusion.)*
  - `keep_full_history` (`BOOLEAN`, default `True`): Preserves all prior turns in VLM context (disable for stateless per-turn refinement/chat).
  - Optional fallback & override inputs: `image`, `detail_crop`, `reference_image`, `vlm_config`, `model`, `mmproj`, `system_prompt_override`, `max_tokens`, `temperature`, `enable_thinking`, `timeout_seconds` (`0` = wait indefinitely), `chat_mode` (`prompt_review` / `free_chat`).
- **Outputs**: `final_prompt` (`STRING`), `chat_history` (`STRING`), `turn_count` (`INT`), `vision_session` (`ZIGGART_VISION_SESSION`).

---

### 20. GGUF Quality & Anatomy Critic

*Class: `ZiggartVLMImageCritic` | Category: `Ziggart/LLM`*

Automated self-healing inspection node. Scans generated images for defects and outputs localization boxes and repair prompts.

- **Inputs**: `image`, `model`, `mmproj`, `inspection_focus` (`all_defects`, `hands_and_limbs`, `faces_and_eyes`, `text_and_logos`, `custom`), `crop_factor`, `max_detections`, `feather_mask`, `free_vram_after`, and optional `custom_criteria`, `generation_prompt`, `vlm_config`.
- **Outputs**:
  - `preview_image` (`IMAGE`): Annotated defect boxes.
  - `defect_mask` (`MASK`): Mask of defective regions.
  - `bboxes_json` (`STRING`): Ready to wire directly into **BBox Crop**.
  - `fix_positive_prompt` (`STRING`): Tailored repair prompt ready to wire into **Detailers Krea2**.
  - `critique_report` (`STRING`): Structured JSON report with a 1–10 quality score and issue summary.
  - `needs_refinement` (`BOOLEAN`): `True` when at least one defect box was localized.

---

### 21. GGUF Mask-Aware Inpaint Prompter

*Class: `ZiggartVLMInpaintPrompter` | Category: `Ziggart/LLM`*

Takes an `IMAGE`, a `MASK` (drawn in ComfyUI's MaskEditor or from a detector), and a short `edit_instruction` (e.g. *"add vintage gold aviator sunglasses"*). It highlights the masked target on the full scene and sends both the global view and close-up crop to the VLM so the generated prompt matches surrounding lighting, perspective, and style.

- **Outputs**: `inpaint_positive_prompt` (`STRING`), `inpaint_negative_prompt` (`STRING`), `annotated_preview` (`IMAGE`), and `bboxes_json` (`STRING`).

---

## 3D Generation Suite (`Ziggart/3D` — RTX 3070 Ti 8GB–16GB VRAM Optimized)

All nodes in `Ziggart/3D` share `Ziggart3DModelManager`, which coordinates cross-manager VRAM eviction (`release_ziggart_vram(exclude="3d")` + `uses_local_vram` / `release_comfy_vram()` when `unload_comfy_models = True`), ensures only **one** 3D model is in VRAM at a time, and automatically downloads/caches missing Hugging Face weights (`PedroMarinhoDev/Idol-ComfyUI`, `VAST-AI/TripoSplat`, `BiRefNet`, `Direct3D-V3`) when `auto_download_weights = True`. *(Runtime `git clone` / `pip install` of external 3D SDKs is disabled by default for safety; install via `pip install -e ".[3d]"` or set `ZIGGART_ALLOW_RUNTIME_PIP=1` to opt in.)*

### 22. Idol Image to 3D Gaussian Splat (PLY)
*Class: `ZiggartIdolImageToGaussian` | Category: `Ziggart/3D`*
- Generates high-density 3D Gaussian Splats (`.ply`, up to `1,048,576` Gaussians) from a single image (`synthetic` render or `real` photo) using **`speridlabs/idol`** architecture with **PedroMarinhoDev native safetensors weights** (`~7.2 GB` peak VRAM).
- **Auto-Downloader**: Automatically downloads and caches `PedroMarinhoDev/Idol-ComfyUI` (`idol_fp16.safetensors` or `idol_fp32.safetensors` + VAE) and `VAST-AI/TripoSplat` (DINOv3 ViT-H + Flux2 VAE) into `ComfyUI/models/` directories on first run when `auto_download_weights = True`.
- **Integrated Floater Pruner**: Includes `prune_opacity_threshold` (default `0.05`) to automatically strip low-opacity hazy Gaussians.
- **Outputs**: `ply_path` (`STRING`), `gsplat_data` (`ZIGGART_GSPLAT`), `preprocessed_image` (`IMAGE`), and `preview_image` (`IMAGE` 2×2 contact sheet).

### 22A. Idol Image Preprocess (Synthetic / Real Crop)
*Class: `ZiggartIdolPreprocess` | Category: `Ziggart/3D`*
- Prepares input images specifically for Idol/TripoSplat 3D generation with automated foreground matting and either `synthetic` (1.2× tight crop) or `real` photo (1.7× contextual crop) framing centered onto a 1024×1024 square canvas.
- **Outputs**: `image` (`IMAGE`), `mask` (`MASK`).

### 22B. Idol Predicted Input Camera Extractor
*Class: `ZiggartIdolInputCamera` | Category: `Ziggart/3D`*
- Decodes the 3D camera viewpoint (azimuth/yaw, elevation/pitch, FOV, distance) predicted by Idol alongside the generated object.
- Connects directly into `Ziggart3DTurntableRenderer` (`azimuth_start`, `elevation`) so turntable animations start aligned with the original input photograph.
- **Outputs**: `azimuth` (`FLOAT`), `elevation` (`FLOAT`), `fov` (`FLOAT`), `distance` (`FLOAT`), `camera_info` (`STRING`).

### 22C. Idol Gaussian Splat Floater Pruner
*Class: `ZiggartIdolPruneSplat` | Category: `Ziggart/3D`*
- Standalone post-processing node that filters out near-transparent / low-opacity floaters from 3D Gaussian Splats (`.ply` or `ZIGGART_GSPLAT`), eliminating haze and reducing export file sizes.
- **Outputs**: `ply_path` (`STRING`), `gsplat_data` (`ZIGGART_GSPLAT`), `preview_image` (`IMAGE`).

### 22D. 3D Model Auto-Downloader & Cache Manager
*Class: `Ziggart3DModelDownloader` | Category: `Ziggart/3D`*
- Inspects local cache status and pre-downloads weights for 3D generation pipelines (`PedroMarinhoDev/Idol-ComfyUI`, `VAST-AI/TripoSplat`, `BiRefNet`, and **Direct3D-V3** `MostAadTech/Direct3D-V3-int8` / `wushuang98/Direct3D-V3` + `facebook/dinov3-vith16plus-pretrain-lvd1689m`) in a single click with progress reporting.
- **Outputs**: `manifest_json` (`STRING`).

### 23. Convert Idol Gaussian Splat to 3D Mesh (GLB/OBJ)
*Class: `ZiggartGaussianToMesh` | Category: `Ziggart/3D`*
- Converts `gsplat_data` or any `.ply` Gaussian Splat file into a watertight/smoothed polygon 3D mesh (`.glb`, `.obj`, or `.ply`) with baked vertex colors and normals.
- Supports `auto`, `open3d_poisson`, `open3d_ball_pivoting`, and a built-in zero-dependency `gaussian_density_surface` reconstructor with Taubin smoothing and vertex-clustering decimation.
- **Natural Upright Coordinate Preservation**: Standardizes coordinates to natural Y-up (+Y head up, -Y feet down) matching glTF 2.0 / Blender / Three.js without upside-down flips.
- **Invert Y Axis Toggle**: Optional `invert_y` boolean input to flip coordinates upside-down if processing third-party inverted models.
- **Hierarchical Relative Paths**: Automatically creates and routes output files into subdirectories when `filename_prefix` contains a path (e.g. `studio-light/3d/my_mesh`).

### 24. SPAR3D Image to 3D Mesh (Fast 7GB VRAM)
*Class: `ZiggartSPAR3DImageToMesh` | Category: `Ziggart/3D`*
- Wraps Stability AI's **`stabilityai/stable-point-aware-3d`** with `low_vram_mode = True` (`SPAR3D_LOW_VRAM=1`, `~7.0 GB` VRAM) enabled by default to produce a UV-unwrapped textured `.glb` mesh and intermediate `.ply` point cloud in ~1–2 seconds.

### 25. Hunyuan3D-2mini Image to 3D Mesh (GLB)
*Class: `ZiggartHunyuan3DImageToMesh` | Category: `Ziggart/3D`*
- Runs Tencent's **`Hunyuan3D-2mini (0.6B - 6GB VRAM)`** (`octree_resolution = 256`, `num_chunks = 8000`) for ultra-sharp watertight geometry, with automatic `transformers` v5 Dinov2 `SingleImageEncoder` `state_dict` compatibility patching.
- **Sequential VRAM Protection**: When `generate_texture = True`, it unloads the Shape DiT model and empties CUDA cache **before** loading `Hunyuan3DPaintPipeline` with CPU offload (passing `trust_remote_code=True` only at the direct `Hunyuan3DPaintPipeline.from_pretrained` call site).

### 26. 3D Gaussian / Mesh Turntable Renderer
*Class: `Ziggart3DTurntableRenderer` | Category: `Ziggart/3D`*
- Renders single or multi-frame 360° turntable `IMAGE` (`[N, H, W, 3]`) and `MASK` (`[N, H, W]`) batches from `ZIGGART_GSPLAT`, `ZIGGART_MESH`, `ply_path`, or direct `.glb`/`.obj` files via optional `mesh_path` (preserving scenes, UV textures, vertex colors, and normals).
- Standard upright perspective camera projection (+Y up) with optional `invert_y` toggle for legacy models.

### 26A. 3D Turntable Animated GIF Saver (Discord Ready)
*Class: `Ziggart3DTurntableGifSaver` | Category: `Ziggart/3D`*
- Saves 3D turntable frame batches as high-quality, lightweight animated GIFs with adaptive 256-color palette quantization, ping-pong looping, and background compositing (`transparent`, `white`, `black`, `original`).
- **Discord Ready**: Directly provides both an `IMAGE` frame batch (for Discord nodes that accept image tensors) and an absolute `gif_path` `STRING` (for webhook file uploaders), while playing the animated spinning 3D GIF live on the ComfyUI canvas node.
- **Outputs**: `image` (`IMAGE`), `gif_path` (`STRING`), `filename` (`STRING`).

### 26B. Direct3D-V3 Refine Mesh (High-Detail 8GB VRAM)
*Class: `ZiggartDirect3DV3Refine` | Category: `Ziggart/3D`*
- **Latent-Free Native SDF Voxel Refinement**: Refines any coarse `ZIGGART_MESH` (or `.glb`/`.obj`/`.ply` from Hunyuan3D-2mini, SPAR3D, or Idol) using **DreamTechAI/Direct3D-V3** (MIT) at native `512`, `1024`, or `1536` SDF voxel resolution aligned to a reference RGB/RGBA image, normal map, or white-clay render.
- **8GB VRAM INT8 Triton Acceleration**: Uses **@MostAadTech** `Direct3D-V3-int8` (`W8G32` quantization: `~5.9 GB` total across all 3 stages / `~1.31 GiB` per stage) with fused Triton INT8 linear kernels and an automatic pure-PyTorch fallback when Triton is unavailable (`fp16` official `wushuang98/Direct3D-V3` weights are also selectable). Includes a zero-VRAM `W8G32Linear.weight` metadata proxy (`.dtype`/`.device`/`.shape`) and CUDA `bf16`/`fp16` autocast + precision preservation in `forward_with_cached_windows` and `W8G32Linear.forward` so `flash_attn` stays in `bf16`/`fp16` even with `fp32` DINOv3 conditioning or `LayerNorm` upcasts.
- **Zero-Build Windows Shims**: Runs without C++ compilation on Windows via an automatic Triton SAT voxelizer + pure-PyTorch fallback and a `flash_attn` native/SDPA fallback.
- **Geometry, Guidance & Texturing Controls**:
  - `sharp_edges`: Enables **Sparse Dual Contouring** to preserve crisp hard edges on armor, props, and architecture.
  - `guidance_method`: Supports `cfg`, `apg` (gentler projected guidance), and `fdg` (boosts fine surface creases), plus `skip_guidance_last_steps`.
  - `speed_mode`: `lossless` (Triton INT8 + window cache), `fast`, `fastest`, or `off` (FP16 dequant).
  - `color_transfer`: `transfer_from_coarse` (projects coarse vertex colors onto the refined mesh), `none`, or `hunyuan3d_paint` (sequentially unloads Direct3D-V3 before running `Hunyuan3DPaintPipeline` with `trust_remote_code=True` at the call site; requires `.glb` output and automatically falls back to `transfer_from_coarse` with a warning for `.obj`/`.ply`).
- **Outputs**: `mesh_path` (`STRING`), `mesh_data` (`ZIGGART_MESH`), `preview_image` (`IMAGE` 2×2 shaded contact sheet), `refinement_info` (`STRING` JSON report).

### 26C. Direct3D-V3 Refine Mesh Multiview (6-View)
*Class: `ZiggartDirect3DV3RefineMultiview` | Category: `Ziggart/3D`*
- Extends **Direct3D-V3 Refine Mesh** to blend surface geometry details across up to **6 camera views** (`image` front + optional `back_image`, `left_image`, `right_image`, `top_image`, `bottom_image` and matching masks) weighted by coarse-mesh patch normals.
- **`multiview_speed`**: `fast` (shares a single unconditional guidance pass across all active views for ~45% speedup per extra view) or `standard`, alongside all `sharp_edges`, `guidance_method`, `speed_mode`, `color_transfer`, and `start_from` (`same_as_resolution` / `512` / `1024`) controls.
- **Outputs**: `mesh_path` (`STRING`), `mesh_data` (`ZIGGART_MESH`), `preview_image` (`IMAGE`), `refinement_info` (`STRING`).

---

## 3D VRM Avatar, HairDeck & Live Webcam Mocap Suite (`Ziggart/3D/Avatar`)

Turns any 2D character image into an articulated, expressive **`.vrm` / `.glb` 3D Avatar** with **HairDeck 3D Hair Cards**, **Spring-Bone physics**, **25-Bone VRM Humanoid rigging**, **20 Facial BlendShapes**, and an **Interactive 3D VRM Pose Editor + 60 FPS Live Webcam & Microphone Mocap ("Replace Me!") Studio**.

### 26A. Avatar 3D Model Auto-Downloader & Cache Manager
*Class: `ZiggartAvatarModelDownloader` | Category: `Ziggart/3D/Avatar`*
- Automatically downloads and permanently caches 3D Avatar models (`hyz317/HairDeck`, `jasongzy/Make-It-Animatable`, `VAST-AI-Research/UniRig`, `ZhengPeng7/BiRefNet`) inside `ComfyUI/models/3d/ziggart_avatars/` on the **first run only** (writing a `.ziggart_cached_ok.json` marker so all subsequent runs start in `0 ms` with zero network traffic).

### 26B. Avatar 2D Canonical T-Pose & Hair Splitter
*Class: `ZiggartAvatarCanonicalPrep` | Category: `Ziggart/3D/Avatar`*
- Segments the character silhouette, separates hair from the upper body, and outputs:
  - `body_ready_image`: Character reference with side/draping shoulder hair suppressed so 3D body generators (`Hunyuan3D-2mini`, `SPAR3D`, `Idol`) generate clean neck and shoulder topology without fused hair blobs.
  - `hair_source_image`, `hair_mask`, and `head_crop_image` for **HairDeck**.

### 26C. HairDeck 3D Hair Cards & Spring-Bone Generator
*Class: `ZiggartHairDeckGenerator` | Category: `Ziggart/3D/Avatar`*
- Generates stylized 3D Hair Cards (`.glb` + `ZIGGART_HAIR`) with V-profile specular anime shading and hierarchical 4-joint VRM Spring-Bone chains (`anime_layered`, `long_flowing`, `twin_tails`, `short_spiky`).
- **Engine Transparency**: Uses the built-in procedural geometric strand-card & spring-bone synthesizer (`"engine_used": "procedural_geometric"` in output metadata) and defaults `auto_download_weights = False` so workflows run offline without unexpected downloads.

### 26D. Avatar 3D Humanoid Auto-Rigger (MIA / UniRig / Geometric)
*Class: `ZiggartAutoRigger` | Category: `Ziggart/3D/Avatar`*
- Fits a standard 25-bone VRM Humanoid skeleton (`hips`, `spine`, `chest`, `upperChest`, `neck`, `head`, `leftEye`, `rightEye`, `jaw`, shoulders, arms, hands, legs, feet, toes) to any `ZIGGART_MESH` and computes smooth 4-bone skinning weights (`JOINTS_0`, `WEIGHTS_0`) + glTF 2.0 `inverseBindMatrices`.
- **Engine Transparency**: Uses the built-in procedural geometric capsule-heat humanoid rigger (`"engine_used": "procedural_geometric"` in output metadata) and defaults `auto_download_weights = False`.

### 26E. Avatar Facial BlendShapes & Viseme Builder
*Class: `ZiggartFacialBlendshapeBuilder` | Category: `Ziggart/3D/Avatar`*
- Builds 20 VRM 0.x/1.0 facial morph targets:
  - **Lip-Sync Visemes**: `aa`, `ih`, `ou`, `ee`, `oh`
  - **Blinks & Gaze**: `blink`, `blinkLeft`, `blinkRight`, `lookLeft`, `lookRight`, `lookUp`, `lookDown`
  - **Emotions**: `happy`, `angry`, `sad`, `relaxed`, `surprised`
  - **Fun Cartoon Morphs**: `anime_shock_eyes`, `puff_cheeks`, `chibi_big_head`

### 26F. Avatar VRM 1.0 / GLB Assembler & SpringBone Linker
*Class: `ZiggartVRMAssembler` | Category: `Ziggart/3D/Avatar`*
- Combines the rigged humanoid body (`ZIGGART_RIGGED_MESH`), 3D HairDeck strands & Spring-Bone chains (`ZIGGART_HAIR`), and optional 3D accessories into a self-contained binary **`.vrm`** (or `.glb`) file containing `VRMC_vrm`, `VRMC_springBone`, and `VRM 0.x` extensions (compatible with ComfyUI, Blender, VSeeFace, Warudo, and VRChat).

### 26G. Avatar Fun Physics, Props & Emote Configurator
*Class: `ZiggartAvatarFunFX` | Category: `Ziggart/3D/Avatar`*
- Adds interactive physics presets (`Normal`, `Bouncy Anime`, `Zero-Gravity Space Hair`, `Bobblehead Chibi`, `Wind Tunnel`), procedural 3D props (`cat_ears`, `angel_halo`, `cyber_visor`, `demon_horns`), and webcam gesture emotes (`happy_star_burst`, `wink_heart`, `anime_shock_zoom`, `fire_aura`).

### 26H. Interactive 3D VRM Pose Editor & Live Webcam Mocap Studio
*Class: `ZiggartVRMPoseAndMocapStudio` | Category: `Ziggart/3D/Avatar` | Web UI: `web/ziggart_avatar_studio.js`*
- Features an embedded **Interactive 3D Viewport** right inside the ComfyUI node:
  - **Interactive Bone & Expression Posing**: Drag to orbit, select bones (`head`, `neck`, `chest`, `hips`, `leftUpperArm`, `rightUpperArm`, etc.) and pose your avatar in real time with Verlet Spring-Bone hair physics.
  - **`🎥 Toggle Live Webcam & Mic Mocap (Replace Me!)`**: Uses your webcam and microphone at **60 FPS** in the browser (`getUserMedia` + WebAudio lip-sync + head/shoulder tracking) so the 3D avatar replaces you live!
  - **`🗗 Pop-Out Broadcast Window (OBS / Zoom)`**: Opens a clean chroma-key / studio window for OBS Virtual Camera, Discord, Zoom, or Twitch streaming.
  - **`📸 Capture Pose & Frame to Workflow`**: Sends the live pose and frame back to ComfyUI to output synchronized **`IMAGE`**, **`MASK`**, **`depth_image`**, **`normal_image`**, and **`openpose_image`** tensors for ControlNet & Krea2!

---

## Model Optimization Suite (`Ziggart/Model`)

### 27. Ziggart Attention Selector
*Class: `ZiggartAttentionSelector` | Category: `Ziggart/Model`*

Detects all attention implementations installed on your system at ComfyUI startup and lets you switch the attention backend used by any loaded diffusion model (`MODEL`). Place this node directly between your **Diffusion Model Loader** (`Load Checkpoint`, `UNETLoader` / `Load Diffusion Model`, `LoRALoader`) and your **`KSampler`** (or **Detailers Krea2**).

- **Startup Hardware & Library Probing**:
  - Automatically probes and caches available backends at ComfyUI boot (`[Ziggart Attention] Detected backends: ...`).
  - Only backends and sub-kernels actually available on your system appear in the node dropdowns (`auto`, `sage`, `flash`, `xformers`, `pytorch`, `sub_quad`, `split`, `basic`).
- **Inputs**:
  - `model` (`MODEL`): The loaded diffusion model.
  - `attention` (`COMBO`): Main attention backend (`auto`, `sage`, `flash`, `xformers`, `pytorch`, `sub_quad`, `split`, `basic` — filtered to installed backends).
  - `sub_kernel` (`COMBO`, default `auto`): Optional sub-kernel selector for fine-grained control:
    - **SageAttention**: `sage_auto`, `sage_cuda_fp16` (`sageattn_qk_int8_pv_fp16_cuda`), `sage_cuda_fp8` (`sageattn_qk_int8_pv_fp8_cuda`), `sage_cuda_fp8_sm90`, `sage_triton` (`sageattn_qk_int8_pv_fp16_triton`).
    - **FlashAttention**: `flash_v2` (`flash_attn`), `flash_v3` (`flash_attn_interface`).
    - **PyTorch SDPA**: `sdpa_auto`, `sdpa_flash`, `sdpa_mem_efficient`, `sdpa_cudnn`, `sdpa_math`.
  - `global_override` (`BOOLEAN`, default `False`):
    - When `False` (recommended), clones the model (`model.clone()`) and injects `transformer_options["optimized_attention_override"]` without affecting other models in the graph (allowing side-by-side comparisons of two attention backends in the same workflow).
    - When `True`, also overrides `comfy.ldm.modules.attention.optimized_attention` and `optimized_attention_masked` globally.
  - `fallback_on_error` (`BOOLEAN`, default `True`): Automatically falls back to PyTorch SDPA for any layer using an unsupported attention mask, head dimension, or dtype instead of aborting generation.
- **Outputs**:
  - `model` (`MODEL`): The patched diffusion model ready for `KSampler`.
  - `attention_info` (`STRING`): Diagnostic report showing the active backend, active sub-kernel, override scope, and all system-detected backends.

---

## 6C. FlowHMR 3D Video & Webcam Mocap Suite (`Ziggart/3D/Mocap`)

A complete monocular video-to-mocap and live webcam animation pipeline built on **FlowHMR** (*"Physically Plausible Motion Capture from Monocular Video"*, arXiv:2610.03691) and the **Motius** motion framework:

### 26I. FlowHMR 3D Mocap Model Loader & Cache Manager
*Class: `ZiggartFlowHMRModelLoader` | Category: `Ziggart/3D/Mocap`*
- Manages FlowHMR weights (`ZeyuLing/Motius-FlowHMR-Base` or `flowhmr_latest` GRPO physics-refined) inside `ComfyUI/models/3d/ziggart_mocap/` with manifest tracking, defaulting `auto_download_weights = False` to avoid unexpected downloads.
- Supports FP16/BF16/FP32 precision and integrates with `release_comfy_vram()` for low-VRAM environments.

### 26J. FlowHMR Webcam Live Stream & Video Buffer
*Class: `ZiggartFlowHMRWebcamCapture` | Category: `Ziggart/3D/Mocap`*
- Captures video buffers directly from USB/integrated webcams via OpenCV or interactive browser capture, outputting standard `IMAGE` frame batches, frame counts, and target FPS.

### 26K. FlowHMR Video-to-Mocap 3D Motion Extractor
*Class: `ZiggartFlowHMRVideoExtractor` | Category: `Ziggart/3D/Mocap`*
- Processes video frames or webcam clips using the built-in procedural optical-energy & kinetic motion baseline (`"backend_used": "procedural_optical_baseline"` in output metadata and extraction summary) to extract 52-joint SMPL-H poses and grounded root translations without external runtime dependencies.
- Includes `--static_camera` optimization for webcams and fixed shots.

### 26L. FlowHMR Mocap to VRM 25-Bone Retargeter
*Class: `ZiggartMocapRetargetVRM` | Category: `Ziggart/3D/Mocap`*
- Retargets 52 SMPL-H joints to the standard **25-bone VRM Humanoid hierarchy** with Rodrigues axis-angle to Euler angle conversion.
- Features physical **Ground Contact Snapping** ($Y \ge 0$) to eliminate foot skating and penetration, plus temporal Exponential Moving Average (EMA) smoothing and In-Place vs Full 3D Root Motion selection.

### 26M. Avatar 3D FlowHMR Mocap Multi-Pass Video Drive
*Class: `ZiggartAvatarMocapDrive` | Category: `Ziggart/3D/Mocap`*
- Drives any assembled `ZIGGART_AVATAR` frame-by-frame with extracted mocap, evaluating Linear Blend Skinning (LBS) and dynamic HairDeck Verlet spring physics.
- Outputs synchronized multi-pass video tensor batches: `RGB`, `MASK`, `DEPTH`, `NORMAL`, and `OPENPOSE`, ready for video diffusion conditioning (AnimateDiff, Wan2.1, HunyuanVideo).

### 26N. FlowHMR 3D Mocap Exporter (BVH / NPZ / JSON)
*Class: `ZiggartMocapExporter` | Category: `Ziggart/3D/Mocap`*
- Exports motion capture animations to `.bvh` (BioVision Hierarchy), `.npz`, or `.json` for direct import into Blender, Unity, Unreal Engine 5, VSeeFace, and Warudo.

---

## Architecture & Workflows

### Ready-to-Load Example Workflows (`example_workflows/`)

All **78 Ziggart nodes** and their distinct operating modes are provided as **26 ready-to-load ComfyUI workflow JSON files** inside [`example_workflows/`](./example_workflows/README.md) (drag-and-drop directly onto the ComfyUI canvas or open via **Workflow → Browse Templates → Ziggart-Nodes**):

| Workflow File | Featured Ziggart Nodes | Covered Usage Modes |
| :--- | :--- | :--- |
| [`01_Wildcards_3_Ways_and_LoRA_Encode.json`](./example_workflows/01_Wildcards_3_Ways_and_LoRA_Encode.json) | `ZiggartWildcardProcessor`, `ZiggartWildcardProcessorAllInOne`, `ZiggartCollectionSceneBuilder`, `ZiggartWildcardEncode`, `ZiggartWildcardRecipeSaver` | **Way C1** (YAML/Braces, `search_wildcard_filter` keyword search, `fixed` mode), **Way A** (`combine_selected_pillars = True` vs `False`), **Way C2** modular scene builder + `<lora:...>` & `BREAK` conditioning encode. |
| [`02_Canonical_Duo_Trio_Theme_and_MultiCharacter_Detailer.json`](./example_workflows/02_Canonical_Duo_Trio_Theme_and_MultiCharacter_Detailer.json) | `ZiggartCanonicalThemeResolver`, `ZiggartWildcardVLMEnhancer`, `ZiggartMultiSubjectDetailer`, `ZiggartWildcardRecipeSaver`, `ZiggartGGUFVLMLoader` | `Duo (Female + Male)` & `Single` canonical outfit resolution from `Character-Outfits.json`, VLM prompt harmonization, 3-subject grounded detailing, and side-by-side `Base vs Refined` comparison grid saving. |
| [`03_Detailers_Krea2_Standard_Chained_and_VLM_AutoPrompt.json`](./example_workflows/03_Detailers_Krea2_Standard_Chained_and_VLM_AutoPrompt.json) | `ZiggartDetailerKrea2`, `ZiggartAutoPromptDetailer`, `ZiggartGGUFVLMLoader`, `ZiggartWildcardRecipeSaver` | Sequential chained detailing (`face` → `eyes` with latent noise mask) vs. multi-instance autonomous per-crop VLM micro-prompting (`faces and hands`). |
| [`04_Self_Healing_Quality_Critic_and_Surgical_Repair.json`](./example_workflows/04_Self_Healing_Quality_Critic_and_Surgical_Repair.json) | `ZiggartVLMImageCritic`, `ZiggartCropByBBox`, `ZiggartStitchByBBox`, `ZiggartDetailerKrea2`, `ZiggartGGUFVLMLoader`, `ZiggartWildcardRecipeSaver` | Automated defect localization (`hands_and_limbs`) routing either through **BBox Crop → Custom KSampler → BBox Feathered Stitch** or directly into **Detailers Krea2** via `fix_positive_prompt`. |
| [`05_Mask_Aware_Inpainting_and_WeVisOne_Detector.json`](./example_workflows/05_Mask_Aware_Inpainting_and_WeVisOne_Detector.json) | `ZiggartWeVisOneDetector`, `ZiggartVLMInpaintPrompter`, `ZiggartCropByBBox`, `ZiggartStitchByBBox`, `ZiggartGGUFVLMLoader`, `ZiggartWildcardRecipeSaver` | Standalone open-vocabulary mask generation with **WeVisOne-VL Detector**, scene-harmonized prompt generation with **GGUF Mask-Aware Inpaint Prompter**, and 768px crop inpainting + feathered stitch. |
| [`06_Smart_Tile_Upscaler_VLM_vs_Fast_Mode.json`](./example_workflows/06_Smart_Tile_Upscaler_VLM_vs_Fast_Mode.json) | `ZiggartSmartTileUpscaler`, `ZiggartGGUFVLMLoader`, `ZiggartWildcardRecipeSaver` | **Mode A** (`enable_vlm_tile_prompts = True` anti-hallucination per-tile VLM captioning) vs. **Mode B** (`enable_vlm_tile_prompts = False` fast pure-Krea2 tiled upscaling). |
| [`07_Multimodal_VLM_Studio_VisionPrompt_and_Reference_Harmonizer.json`](./example_workflows/07_Multimodal_VLM_Studio_VisionPrompt_and_Reference_Harmonizer.json) | `ZiggartGGUFVisionPrompt`, `ZiggartWeVisOneDetector`, `ZiggartWildcardVLMEnhancer`, `ZiggartGGUFVLMLoader`, `ZiggartWildcardRecipeSaver` | Single-pass Image-to-Prompt, Multi-pass Specialist Analysis (`analyze_composition`, `analyze_subject`, `analyze_style`) with `detail_crop` + `reference_image`, and reference-guided wildcard harmonization. |
| [`08_Master_All_18_Nodes_Complete_Showcase.json`](./example_workflows/08_Master_All_18_Nodes_Complete_Showcase.json) | **All 18 Core 2D/VLM Ziggart Nodes** | Complete 5-column master architecture pipeline connecting the 18 Wildcard, VLM, Detector, and Detailer nodes. |
| [`09_3D_Generation_Idol_Gaussian_To_Mesh_SPAR3D_and_Hunyuan3D.json`](./example_workflows/09_3D_Generation_Idol_Gaussian_To_Mesh_SPAR3D_and_Hunyuan3D.json) | `Ziggart3DModelDownloader`, `ZiggartIdolPreprocess`, `ZiggartIdolInputCamera`, `ZiggartIdolPruneSplat`, `ZiggartIdolImageToGaussian`, `ZiggartGaussianToMesh`, `ZiggartSPAR3DImageToMesh`, `ZiggartHunyuan3DImageToMesh`, `Ziggart3DTurntableRenderer`, `Ziggart3DTurntableGifSaver` | Complete 3D showcase: **Path A** (3D model caching + Idol preprocessing $\rightarrow$ Idol `.ply` Gaussian Splat + camera extraction + floater pruning $\rightarrow$ `.glb` Mesh + 360° Turntable + Discord GIF), **Path B** (SPAR3D 7GB Low-VRAM Textured `.glb`), and **Path C** (Hunyuan3D-2mini 6GB `.glb`). |
| [`10_Krea2_Prompt_Director_Modular_and_Master_Suite.json`](./example_workflows/10_Krea2_Prompt_Director_Modular_and_Master_Suite.json) | `ZiggartThemeUniverseContext`, `ZiggartCharacterUnitBuilder`, `ZiggartAnatomyCharacterCreator`, `ZiggartSceneStageAtmosphere`, `ZiggartKrea2PromptAssembler`, `ZiggartKrea2MasterPromptDirector` | **Pipeline A (Modular 4-Node Chain)**: Theme/Universe Context $\rightarrow$ Primary & Secondary Character Unit Builders (1:1 Canonical Outfit Link + Auto 9-Zone Anatomy Occlusion) $\rightarrow$ Scene Stage (with `ziggart/Env/*`) $\rightarrow$ Krea2 Assembler (`Qwen3VL-4B` `scoped`); **Pipeline B (Head-to-Toe Anatomy Character Creator with per-section `[None]` & View Presets)**; **Pipeline C (All-in-One Master Prompt Director)**. |
| [`11_Trio_Ensemble_Spatial_Layout_and_Regional_Conditioning.json`](./example_workflows/11_Trio_Ensemble_Spatial_Layout_and_Regional_Conditioning.json) | `ZiggartKrea2TrioEnsembleDirector`, `ZiggartSpatialLayoutDesigner`, `ZiggartRegionalConditioningComposer`, `ZiggartPromptTokenInspectorAndCompressor`, `ZiggartAttentionSelector` | 3-Character Trio/Ensemble compilation, interactive 2D Bounding Box layout design, feathered multi-character regional conditioning, token budget inspection/compression, and dynamic model attention selection. |
| [`12_Self_Healing_Detailer_Contour_Matting_and_Color_Lock.json`](./example_workflows/12_Self_Healing_Detailer_Contour_Matting_and_Color_Lock.json) | `ZiggartContourMaskRefiner`, `ZiggartClosedLoopSelfHealingDetailer`, `ZiggartColorAndFrequencyMatcher`, `ZiggartWeVisOneDetector` | Contour silhouette mask extraction from rectangular detections, autonomous `1..N` iterative self-healing detailer loop, and Reinhard perceptual color + frequency-separated detail matching. |
| [`13_3D_Avatar_HairDeck_VRM_and_Live_Webcam_Mocap.json`](./example_workflows/13_3D_Avatar_HairDeck_VRM_and_Live_Webcam_Mocap.json) | `ZiggartAvatarModelDownloader`, `ZiggartAvatarCanonicalPrep`, `ZiggartHairDeckGenerator`, `ZiggartAutoRigger`, `ZiggartFacialBlendshapeBuilder`, `ZiggartVRMAssembler`, `ZiggartAvatarFunFX`, `ZiggartVRMPoseAndMocapStudio` | Complete 2D-to-3D `.vrm` Avatar creation pipeline with automatic first-run model caching, HairDeck 3D hair cards & spring-bones, 25-bone humanoid rigging, 20 facial BlendShapes, fun physics/accessories, and **Interactive 3D VRM Pose Editor + 60 FPS Live Webcam Mocap ("Replace Me!")**. |
| [`14_3D_FlowHMR_Video_and_Webcam_Mocap_to_VRM_Avatar.json`](./example_workflows/14_3D_FlowHMR_Video_and_Webcam_Mocap_to_VRM_Avatar.json) | `ZiggartFlowHMRModelLoader`, `ZiggartFlowHMRWebcamCapture`, `ZiggartFlowHMRVideoExtractor`, `ZiggartMocapRetargetVRM`, `ZiggartAvatarMocapDrive`, `ZiggartMocapExporter`, `ZiggartVRMPoseAndMocapStudio` | End-to-end FlowHMR video/webcam motion capture to VRM 3D Avatar pipeline with SMPL-H ➔ VRM 25-bone retargeting, ground contact locking, multi-pass video conditioning generation (`RGB`, `MASK`, `DEPTH`, `NORMAL`, `OPENPOSE`), and `.bvh` / `.npz` / `.json` export. |
| [`15_Folder_Image_Batch_Queue_to_Vision_and_SingleLine_TXT_Saver.json`](./example_workflows/15_Folder_Image_Batch_Queue_to_Vision_and_SingleLine_TXT_Saver.json) | `ZiggartFolderImageQueueLoader`, `ZiggartGGUFVLMLoader`, `ZiggartGGUFVisionPrompt`, `ZiggartVisionPromptTxtSaver`, `ZiggartDatasetCaptionCuratorAndTriggerInjector` | Automated 1-by-1 folder image scanning & queueing (`🔍 Scan Folder & Count Queues` + `▶️ Queue All Remaining Images (1-by-1)` + `skip_existing_txt`) into **GGUF Vision Prompt**, single-line consolidation (`flatten_to_single_line = True`, `clean_markdown_formatting = True`, `0 empty lines`) into `all_prompts_krea2.txt` + per-image `.txt` sidecars, and batch dataset curation / LoRA trigger injection + visual QA Contact Sheet inspection. |
| [`16_Vision_Prompt_Iterative_Revision_Loop.json`](./example_workflows/16_Vision_Prompt_Iterative_Revision_Loop.json) | `ZiggartGGUFVLMLoader`, `ZiggartGGUFVisionPrompt`, `ZiggartGGUFVisionPromptReviser`, `ZiggartPromptRevisionGate` | Iterative **Vision → Generate → Compare & Revise** loop comparing the original target image against the generated image and current prompt, outputting `revised_prompt`, `diff_report`, `fidelity_score`, and `needs_revision` through the revision gate for multi-pass refinement. |
| [`17_Interactive_Vision_Prompt_Review_and_Chat.json`](./example_workflows/17_Interactive_Vision_Prompt_Review_and_Chat.json) | `ZiggartGGUFVLMLoader`, `ZiggartGGUFVisionPrompt`, `ZiggartGGUFVisionPromptChatGate` | Interactive **Image → Vision Prompt → Pause, Discuss & Refine → Generate** workflow: pauses after initial VLM output so you can **Ask / Discuss** with live streaming + **Stop**, **Refine Prompt** with thumbnail region pinning + word **Diff**, **Reset Context**, edit / **Undo** versions, and release VRAM on **Continue Workflow**. |
| [`18_OpenAI_API_and_Batch_Folder_Captioner.json`](./example_workflows/18_OpenAI_API_and_Batch_Folder_Captioner.json) | `ZiggartOpenAIVLMLoader`, `ZiggartBatchFolderVisionCaptioner`, `ZiggartDatasetCaptionCuratorAndTriggerInjector` | High-speed batch folder captioning using either a local GGUF model or an OpenAI-compatible HTTP endpoint (Ollama, LM Studio, `llama-server`, vLLM, OpenAI API) in a single pass with `caption_preset`, `verbosity`, atomic `.txt` sidecars, `.ziggart_batch_manifest.json` resume, and dataset curation. |
| [`19_Direct3D_V3_HighDetail_Mesh_Refinement_and_Multiview.json`](./example_workflows/19_Direct3D_V3_HighDetail_Mesh_Refinement_and_Multiview.json) | `Ziggart3DModelDownloader`, `ZiggartHunyuan3DImageToMesh`, `ZiggartDirect3DV3Refine`, `ZiggartDirect3DV3RefineMultiview`, `Ziggart3DTurntableRenderer`, `Ziggart3DTurntableGifSaver` | Two-branch Direct3D-V3 refinement showcase: **Branch A** (Coarse mesh $\rightarrow$ `ZiggartDirect3DV3Refine` INT8 `1024` with `sharp_edges` / Sparse Dual Contouring + `transfer_from_coarse` $\rightarrow$ 360° Turntable + GIF) and **Branch B** (6-view `ZiggartDirect3DV3RefineMultiview` with `multiview_speed = "fast"` + optional sequential `hunyuan3d_paint`). |
| [`20_VLM_Prompt_Templates_Krea2_and_Vision_Pipeline.json`](./example_workflows/20_VLM_Prompt_Templates_Krea2_and_Vision_Pipeline.json) | `ZiggartGGUFVisionPromptTemplates`, `ZiggartGGUFVisionPrompt`, `ZiggartGGUFVLMLoader`, `ZiggartGGUFVisionPromptChatGate` | Editable per-VLM System/User Prompt & official sampling presets (`25` models including `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next (180B-A6B)`, `Nemotron-3.5-Super-VL (120B-A12B)`, `GLM-5.3-Flash (321B-A18B)`, `Inkling-2-Small`, and `DeepSeek-V4.1-Flash`, Thinking vs Non-Thinking, `reasoning_effort`, `detail_level`) wired via **1-wire `prompt_bundle`** (`Qwen3.5-9B` Non-Thinking → Vision Prompt → Chat Gate → KSampler) and **individual wires** (`Gemma-4-12B` Thinking). |
| [`21_Studio_Alpha_Matte_Depth_PBR_and_Semantic_Foil_Plates.json`](./example_workflows/21_Studio_Alpha_Matte_Depth_PBR_and_Semantic_Foil_Plates.json) | `ZiggartAlphaMatteAndCutout`, `ZiggartDepthNormalPBRMaps`, `ZiggartSemanticFoilAndFinishPlates` | GPU BiRefNet/contour RGBA cutout + edge defringe, aligned Depth/Tangent-Normal/Roughness/Metallic/AO baking, and registration-aligned Foil/Spot-UV/Emboss plates. |
| [`22_Krea2_Reference_Lock_Character_and_Style_Consistency.json`](./example_workflows/22_Krea2_Reference_Lock_Character_and_Style_Consistency.json) | `ZiggartKrea2ReferenceLock`, `ZiggartColorAndFrequencyMatcher`, `ZiggartGGUFVLMLoader` | Hybrid Krea2 Reference & Style Lock combining VAE `reference_latents`, cached VLM Visual DNA, optional LoRA hook, and post-pass Reinhard palette locking. |
| [`23_Batch_Quality_Loop_Critic_SelfHeal_and_Alpha_Upscaler.json`](./example_workflows/23_Batch_Quality_Loop_Critic_SelfHeal_and_Alpha_Upscaler.json) | `ZiggartVLMImageCritic`, `ZiggartClosedLoopSelfHealingDetailer`, `ZiggartAlphaMatteAndCutout`, `ZiggartSmartTileUpscaler` | Automated batch quality loop (`contact_sheet_single_pass` scoring, `batch_skip_passing` self-healing, and alpha-aware selective tile upscaling). |
| [`24_Unlimited_SVG_Image_to_Vector.json`](./example_workflows/24_Unlimited_SVG_Image_to_Vector.json) | `ZiggartUnlimitedSVGLoader`, `ZiggartImageToSVG`, `ZiggartFastImageToSVG`, `ZiggartSVGSaverAndPreview` | Zero-dependency native ComfyUI Image-to-SVG vectorization (`baidu/Unlimited-SVG` via `jtydhr88/Unlimited-SVG-ComfyUI`) + ultra-fast VTracer CPU vectorization with optional alpha-mask compositing and sandboxed browser-native SVG preview. |
| [`25_BEN_Background_Removal.json`](./example_workflows/25_BEN_Background_Removal.json) | `ZiggartBENRemoveBackground`, `ZiggartAlphaMatteAndCutout` | BEN2 RGBA cutout with GPU `refine_foreground`, BEN3 DINOv3 multi-hypothesis chroma-green compositing, and `ZiggartAlphaMatteAndCutout` (`ben_gpu` backend) tight subject cropping. |
| [`26_Magnitude_SSD_MoE_Chat_and_Vision.json`](./example_workflows/26_Magnitude_SSD_MoE_Chat_and_Vision.json) | `ZiggartMagnitudeMoELoader`, `ZiggartMagnitudeChatVision`, `ZiggartGGUFVisionPromptTemplates` | Zero-install portable Magnitude SSD-tiered MoE loader (auto-downloads & SHA-256 verifies into `bin/magnitude/`, NVMe SSD storage, ComfyUI VRAM handoff) driving both multimodal Vision (`prompt_bundle` 1-wire) and pure text Chat. |

---

## Direct Studio HTTP/SSE API & Integration Plans

External studios (**Wildcard-LongCAT `:8901`**, **Trading Card Creator `:8902`**, **Comic Book Creator `:8903`**) can call ComfyUI's Ziggart engine directly over authenticated local HTTP/SSE (loopback + Origin check, or `ZIGGART_API_KEY` Bearer token):

| Endpoint | Purpose |
| :--- | :--- |
| `POST /ziggart/v1/chat/completions` | OpenAI-compatible chat & multimodal vision via `MODEL_MANAGER` with grammar `response_format` (`json_schema`), `reasoning_effort`, SSE streaming (`stream: true`), and `keep_alive_seconds` idle unload. |
| `POST /ziggart/vlm/unload` & `GET /ziggart/vlm/status` | Force-release active VLM VRAM immediately (including Magnitude `keep_warm`) before diffusion or inspect loaded model/server/timer status. |
| `GET /ziggart/capabilities` | Single-call discovery of all 78 nodes, GGUF/mmproj models, `llama_server_available`, `magnitude_available`, attention backends, 3D/Avatar caches, and GPU VRAM tier. |
| `GET /ziggart/magnitude/models` & `POST /ziggart/magnitude/scan_folder` | Live portable Magnitude runtime status (`installed`, `server_running`), served local MoE models + `input_modalities`, and local `.gguf` + `mmproj` folder scanning for the loader's model picker. |
| `GET /ziggart/artifacts/recent` & `GET /ziggart/artifacts/by_prompt/{prompt_id}` | Deterministic artifact/report manifests (`ziggart-artifact-manifest` WS event) replacing disk `mtime` globbing. |

Side-by-side integration blueprints for all three studio apps are located in [`docs/integrations/`](./docs/integrations/):
- [`01_Wildcard_LongCAT_Integration_Plan.md`](./docs/integrations/01_Wildcard_LongCAT_Integration_Plan.md)
- [`02_Trading_Card_Creator_Integration_Plan.md`](./docs/integrations/02_Trading_Card_Creator_Integration_Plan.md)
- [`03_Comic_Book_Creator_Integration_Plan.md`](./docs/integrations/03_Comic_Book_Creator_Integration_Plan.md)

### Workflow A: Krea2 (`Qwen3VL-4B`) Modular Prompt Director + Multi-Character Detailing

```text
           [ Ziggart Krea2 Theme & Universe Context ]
         (Theme / Universe / Free Crossover + Mood Filter)
              |                  |                   |
              v                  v                   v
[ Character Unit Builder 1 ] [ Character Unit Builder 2 ] [ Krea2 Scene Stage ]
(Canonical Outfit + Anatomy  (Secondary Character +       (Style, Action/Duo,
 Auto-Occlusion Filter)       Outfit + Anatomy Filter)     Env, Light, Camera)
              |                  |                   |
              +------------------+-------------------+
                                 |
                                 v
            [ Ziggart Krea2 Prompt Assembler (Qwen3VL-4B) ]
          (scoped: 2 characters, (Render Style) (Char 1) ...)
            |                    |                       |
            | (compiled_prompt)  | (char_1_detailer)     | (char_2_detailer)
            v                    |                       |
   [ Krea 2 Base Sampler ]       |                       |
            | (base_image)       |                       |
            v                    v                       v
   [ Multi-Character Grounded Krea2 Detailer ] <---------+
            | (refined_image)
            v
   [ Ziggart Prompt Recipe & Comparison Saver ]
```

### Workflow B: Self-Healing Generation with Quality Critic + BBox Crop/Stitch

```text
[ Base Generated Image ]
           |
           v
[ GGUF Quality & Anatomy Critic ]  (inspection_focus: "hands_and_limbs")
     |                    |
     | (bboxes_json)      +---> (fix_positive_prompt)
     v                                    |
[ BBox Crop ]                             v
     | (cropped_images) --------> [ Custom KSampler / Detailer ]
     | (stitch_pipe)                      | (refined_crops)
     +--------------------+---------------+
                          |
                          v
              [ BBox Feathered Stitch ]
                          |
                          v
              [ Repaired Final Image ]
```

### Workflow C: Two-Phase Detailers Krea2 (Standard & VLM Auto-Prompt)

```text
               [ Input Image Batch ]
                         |
                         v
       [ Phase 1: WeVisOne-VL Batch Detection ]
       (Optional: VLM Per-Crop Auto-Prompting)
                         |
           (Unload VLM Once & Free VRAM)
                         |
                         v
       [ Phase 2: Krea 2 Turbo Crop Resampling ]
       (Cached CLIP + Latent Noise Mask + 8 Steps)
                         |
                         v
         [ Gaussian Feathered Alpha Blending ]
                         |
                         v
         [ Composited Image + Masks + Latents ]
```

---

## Installation

### 1. Clone into ComfyUI Custom Nodes

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/mskiller/Ziggart-Nodes.git
```

### 2. Install Dependencies

Install `llama-cpp-python` with CUDA acceleration into ComfyUI's Python environment:

```powershell
# For Windows Portable ComfyUI with CUDA 12.4:
cd C:\path\to\ComfyUI_windows_portable
.\python_embeded\python.exe -m pip install -U llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
```

*(Ensure the CUDA version matches your PyTorch build: `cu121`, `cu124`, etc.)*

To install the optional 3D mesh dependencies (`trimesh`, `pygltflib`, `omegaconf`, `safetensors`, `scipy`):

```bash
pip install -e ".[3d]"
```

### 3. Operator Security Config (`ziggart_config.json`) & Environment Variables

Workflows (`.json` / `.png`) are treated as untrusted input: by default, Ziggart Nodes blocks arbitrary workflow-supplied executable paths, paths outside ComfyUI directories, unlisted OpenAI-compatible HTTP endpoints, untrusted 3D Hugging Face repos, and unpinned runtime downloads.

If you intentionally want to grant access to an external NVMe GGUF drive, custom binary path, or specific OpenAI-compatible servers (Ollama, LM Studio, vLLM, `llama-server`), copy [`ziggart_config.example.json`](./ziggart_config.example.json) to `ziggart_config.json` (gitignored, kept strictly on disk):

```json
{
  "llama_server_path": "",
  "magnitude_binary_path": "",
  "magnitude_ssd_dir": "C:\\LLM\\GGUF",
  "allowed_model_dirs": ["C:\\LLM\\GGUF"],
  "allowed_magnitude_models": ["Qwen4-35B-A3B-Uncensored-APEX-I-Quality"],
  "allowed_openai_hosts": ["127.0.0.1:8080", "127.0.0.1:11434", "127.0.0.1:1234", "127.0.0.1:8000"],
  "allowed_path_roots": ["C:\\LLM\\GGUF"],
  "allowed_3d_model_dirs": []
}
```

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `ZIGGART_OPERATOR_CONFIG_PATH` | `<pack>/ziggart_config.json` | Optional override path to the operator-only JSON config file on disk. |
| `ZIGGART_LLAMA_SERVER_PATH` | *(unset)* | Optional operator-configured `llama-server` executable path (alternative to `ziggart_config.json`). |
| `ZIGGART_MAGNITUDE_PATH` | *(unset)* | Optional operator-configured `magnitude` executable path (alternative to `ziggart_config.json`). |
| `ZIGGART_ALLOWED_MODEL_DIRS` | *(ComfyUI `models/LLM`)* | Optional path-separator-delimited extra directories allowed for GGUF overrides/shards/drafts, Magnitude SSD storage, and local GGUF scanning. |
| `ZIGGART_ALLOWED_MAGNITUDE_MODELS` | *(curated catalog only)* | Optional comma-separated list of custom Magnitude model IDs permitted in addition to the curated catalog (values starting with `-` are always rejected). |
| `ZIGGART_ALLOWED_OPENAI_HOSTS` | *(empty — fail-closed)* | Comma-separated host / `host:port` allow-list for `ZiggartOpenAIVLMLoader` (e.g. `127.0.0.1:11434,127.0.0.1:1234`). Managed internal `llama-server` and `Magnitude` origins are allowed automatically. |
| `ZIGGART_ALLOWED_PATH_ROOTS` | *(ComfyUI input/output/temp/models/wildcards + Ziggart root)* | Optional path-separator-delimited extra directories permitted for local file/folder/wildcard API routes and workflow batch loaders. |
| `ZIGGART_ALLOWED_3D_MODEL_DIRS` | *(empty — official repos only)* | Optional path-separator-delimited operator-configured local directories permitted for 3D model loader overrides (in addition to official repositories). |
| `ZIGGART_ALLOW_RUNTIME_PIP` | `0` | Set to `1` to allow 3D/Avatar nodes to run `git clone` / `pip install` automatically at runtime when optional 3D SDKs are missing; disabled by default for safety. |
| `ZIGGART_TRUST_REMOTE_CODE` | `1` *(allowlisted pipelines)* | Set to `0` (`false`/`no`) to disallow `trust_remote_code=True` when loading custom Diffusers/Transformers pipelines in 3D & Studio nodes. |
| `ZIGGART_HEADLESS` | `0` | Set to `1` in headless/CI environments so interactive browser gates (such as `ZiggartGGUFVisionPromptChatGate`) do not block waiting on UI interaction. |
| `ZIGGART_VRAM_POLICY` | `auto` | Tiered VRAM residency policy (`auto`, `low_8gb`, `balanced_16gb`, `keep_warm_24gb`). On 16–24 GB+ GPUs, keeps lightweight helpers (`BiRefNet`, `DepthAnythingV2`) warm alongside Krea2/VLM. |
| `ZIGGART_API_KEY` | *(unset)* | Optional Bearer / `X-Ziggart-Api-Key` token required for remote (non-loopback) access to `/ziggart/*` HTTP endpoints when running ComfyUI with `--listen`. |

---

## Models Download & Setup

### Directory Layout

```text
ComfyUI/
├── custom_nodes/
│   └── Ziggart-Nodes/
│       ├── example_workflows/          <-- 24 ready-to-load ComfyUI workflow JSON templates
│       └── wildcards/                  <-- Place Ziggart.yaml, Collection/, and .txt wildcards here
│           ├── Ziggart.yaml
│           ├── Collection/
│           └── *.txt
├── models/
│   ├── 3d/
│   │   ├── ziggart_avatars/           <-- HairDeck, Make-It-Animatable, UniRig auto-cache
│   │   └── ziggart_mocap/             <-- FlowHMR Base/Latest, YOLOX, SAM 3D Body auto-cache
│   ├── LLM/
│   │   └── GGUF/
│   │       ├── WeVisOne-VL-2B-Q4_K_M.gguf
│   │       ├── WeVisOne-VL-4B-Q4_K_M.gguf
│   │       ├── mmproj-WeVisOne-VL-F16.gguf
│   │       ├── Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf
│   │       └── mmproj-Qwen2.5-VL-F16.gguf
│   ├── text_encoders/
│   │   └── unlimited_svg.safetensors  <-- Auto-downloaded from jtydhr88/Unlimited-SVG-ComfyUI (~6.7 GB BF16)
│   ├── rembg/
│   │   ├── BEN2_Base.safetensors      <-- Auto-downloaded from PramaLLC/BEN2 (~380 MB)
│   │   ├── ben3.pth                   <-- Auto-downloaded from PramaLLC/BEN3 (~465 MB)
│   │   └── BEN_Base.pth               <-- Auto-downloaded from PramaLLC/BEN (~1.13 GB)
│   └── diffusion_models/
│       └── turbo.safetensors (Krea 2 Turbo)
```

### Download Links

- **Direct3D-V3 High-Detail 3D Refinement Models** *(auto-downloaded on first run or via `Ziggart3DModelDownloader`)*:
  - [DreamTechAI / Direct3D-V3 (Official FP16) on HuggingFace](https://huggingface.co/wushuang98/Direct3D-V3) *(MIT License — [DreamTechAI/Direct3D-V3 GitHub](https://github.com/DreamTechAI/Direct3D-V3))*
  - [@MostAadTech Direct3D-V3-int8 (W8G32 8GB VRAM) on HuggingFace](https://huggingface.co/MostAadTech/Direct3D-V3-int8)
  - [DINOv3 ViT-H+ Image Encoder (`facebook/dinov3-vith16plus-pretrain-lvd1689m`) on HuggingFace](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m)
- **FlowHMR & Motius 3D Mocap Models** *(auto-downloaded on first run or manual drop-in)*:
  - [Motius-FlowHMR-Base on HuggingFace](https://huggingface.co/ZeyuLing/Motius-FlowHMR-Base)
  - [FlowHMR Latest (GRPO Physics-Refined) on HuggingFace](https://huggingface.co/fafsaf1/flowhmr-0.46B)
  - [Official FlowHMR GitHub Repository](https://github.com/flowhmr/flowhmr)
- **3D Avatar & HairDeck Models** *(auto-downloaded on first run)*:
  - [HairDeck on HuggingFace](https://huggingface.co/hyz317/HairDeck)
  - [Make-It-Animatable on HuggingFace](https://huggingface.co/jasongzy/Make-It-Animatable)
  - [UniRig on HuggingFace](https://huggingface.co/VAST-AI/UniRig)
- **WeVisOne-VL GGUFs**:
  - [WeVisOne-VL-2B-GGUF (mradermacher)](https://huggingface.co/mradermacher/WeVisOne-VL-2B-GGUF)
  - [WeVisOne-VL-4B-GGUF (mradermacher)](https://huggingface.co/mradermacher/WeVisOne-VL-4B-GGUF)
  - Matching `mmproj` files are in the respective HuggingFace repositories.
- **Krea 2 Turbo Diffusion Model**:
  - [Krea-2-Turbo on HuggingFace](https://huggingface.co/krea/Krea-2-Turbo)
  - Connect with standard ComfyUI `DiffusionModelLoader` / `UNETLoader`, `CLIPLoader`, and `VAELoader`.
- **Vision-Language Models (for GGUF Vision Prompt, Critic, Harmonizer, Auto-Prompt & Tile Upscaler)**:
  - [Qwen2.5-VL GGUF Models](https://huggingface.co/collections/Qwen/qwen25-vl-6799bbb72b53f668d227951a)
- **Unlimited-SVG Image-to-SVG Model (`Ziggart/Vector`)** *(auto-downloaded on first run into `ComfyUI/models/text_encoders/` or manual drop-in)*:
  - [jtydhr88/Unlimited-SVG-ComfyUI (`unlimited_svg.safetensors`, ~6.7 GB BF16)](https://huggingface.co/jtydhr88/Unlimited-SVG-ComfyUI)
  - [Original Model: Baidu Unlimited-SVG (`baidu/Unlimited-SVG`)](https://huggingface.co/baidu/Unlimited-SVG)
  - Recommended presets: **Diagram / Logo (`temp 0.0`)** for logos, icons, charts, and CAD; **Illustration (`temp 0.25`)** for flat/vector art; **Photo / Natural (`temp 0.65`)** for photos to prevent path-repetition loops. Chain `ZiggartAlphaMatteAndCutout` (`alpha_mask` with `invert_mask=True`) or `Load Image` (`MASK` with `invert_mask=False`) to composite transparent areas cleanly onto white before vectorizing.
- **BEN / BEN2 / BEN3 Background Removal Models (`Ziggart/Detector`)** *(auto-downloaded on first run into `ComfyUI/models/rembg/` or manual drop-in)*:
  - [PramaLLC/BEN2 (`model.safetensors` saved as `BEN2_Base.safetensors`, ~380 MB, MIT License)](https://huggingface.co/PramaLLC/BEN2) — Zero extra dependencies; default recommended model.
  - [PramaLLC/BEN3 (`ben3.pth`, ~465 MB, MIT License)](https://huggingface.co/PramaLLC/BEN3) — Multi-hypothesis DINOv3 ViT-B/16 segmentation ([BEN3 Research](https://backgrounderase.com/research/ben3)); requires `transformers>=4.56.0` (`pip install -e ".[ben3]"`), with automatic cross-version `encoder.layer.*` ↔ `encoder.model.layer.*` checkpoint key alignment and `bf16` auto-precision on supported CUDA GPUs.
  - [PramaLLC/BEN (`BEN_Base.pth`, ~1.13 GB, Apache-2.0 License)](https://huggingface.co/PramaLLC/BEN) — Original Confidence-Guided Matting base model ([GitHub](https://github.com/PramaLLC/BEN)).

---

## Hardware & VRAM Optimization

| GPU VRAM | Recommended Settings |
| :--- | :--- |
| **12 GB** | `WeVisOne-VL-2B-Q4_K_M.gguf`, `free_vram_after: True`, `target_detail_resolution: 512`, `encode_final_latent: False`, `gpu_layers: -1`. |
| **16 GB** | `WeVisOne-VL-4B-Q4_K_M.gguf`, `free_vram_after: True`, `target_detail_resolution: 768`, `gpu_layers: -1`. |
| **24 GB+** | `WeVisOne-VL-4B-BF16.gguf`, `free_vram_after: False` (instant repeated inference), `target_detail_resolution: 1024`. |

When `free_vram_after` is enabled, the node closes both the vision model and native `MTMDChatHandler` projector, runs garbage collection, and asks ComfyUI to empty its accelerator cache before the diffusion model samples. Cross-manager VRAM coordination (`register_vram_evictor` / `release_ziggart_vram`, plus `uses_local_vram` checking so remote API loaders do not unnecessarily evict local ComfyUI checkpoints) ensures VLM and 3D pipelines (`MODEL_MANAGER`, `THREED_MANAGER`) automatically evict each other cleanly before loading heavy weights.

---

## Troubleshooting

- **Added new `.yaml` or `.txt` wildcard files on disk**: Toggle `refresh_index: True` for one run on **Ziggart Fast Wildcard Processor** or **Ziggart Krea2 Theme & Universe Context** (or restart ComfyUI; the byte-offset cache automatically detects modified file size/`mtime`).
- **`No detector_model was found`**: Ensure your `.gguf` files are located in `ComfyUI/models/LLM/GGUF/` and click **Refresh** in ComfyUI.
- **`MTMDChatHandler cannot be imported`**: Update `llama-cpp-python` to `>= 0.3.35`.
- **Object not detected**: Adjust `detection_prompt` (e.g. use specific terms like `"human eyes"`, `"face"`, or `"iris"`). Check `detection_preview` output to inspect model predictions.
- **Out of Memory during sampling**: Ensure `free_vram_after` is set to `True`, disable `encode_final_latent` on 4K images, or reduce `target_detail_resolution` from `768` to `512`.
- **In-process M-RoPE / Qwen-VL KV cache exhaustion (`Failed completely even with batch size 1`)**: High-resolution images consume thousands of physical KV cells that are not reflected in logical M-RoPE position counts. Raise `context_size` on `ZiggartGGUFVLMLoader` (e.g., `16384`), lower `max_image_dimension` / `max_tokens`, or switch `backend` to `llama_server`.
- **Long VLM / thinking runs & diagnostics**: Enable `verbose_cli: True` on `ZiggartGGUFVLMLoader`, `ZiggartMagnitudeMoELoader`, or `GGUFVisionPrompt` to monitor load, prefill, generation, and `tok/s` stats in the ComfyUI console; if large-image prefill on `llama_server` or SSD MoE cold-start on `magnitude` takes longer than expected, raise `request_timeout`.
- **Magnitude SSD MoE performance & GPU compatibility**: Point `ssd_models_dir` to a fast NVMe SSD (PCIe 4.0+ ideal) with sufficient free space for large MoE weights. Native Windows CUDA acceleration requires RTX 30-series (Ampere) or newer (older GPUs fall back to Vulkan/CPU). If you need zero residual VRAM/RAM between diffusion passes, set `unload_mode: "stop_server"` on `ZiggartMagnitudeMoELoader`.

---

## Credits & Upstream Attribution

- **Magnitude SSD-Tiered MoE Inference (`Ziggart/LLM`)**:
  - **Magnitude AI Inc.** for creating and open-sourcing [magnitudedev/magnitude](https://github.com/magnitudedev/magnitude) (Apache-2.0 License) and its GPU/RAM/SSD-tiered MoE inference runtime & model catalog ([magnitude.dev/models](https://magnitude.dev/models)), managed portably inside `Ziggart-nodes/bin/magnitude/` via `magnitude_backend.py` and `magnitude_nodes.py`.
- **Unlimited-SVG (`Ziggart/Vector`)**:
  - **Baidu ERNIE Multimodal Team** for creating and open-sourcing [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT License).
  - **Terry Jia ([jtydhr88](https://github.com/jtydhr88))** for the zero-dependency native ComfyUI PyTorch/CLIP implementation in [jtydhr88/ComfyUI-UnlimitedSVG](https://github.com/jtydhr88/ComfyUI-UnlimitedSVG) (MIT License) and the single-file ComfyUI checkpoint repackaging in [jtydhr88/Unlimited-SVG-ComfyUI](https://huggingface.co/jtydhr88/Unlimited-SVG-ComfyUI), on which `unlimited_svg_backend.py` and `svg_nodes.py` are directly built.
- **BEN / BEN2 / BEN3 (`Ziggart/Detector`)**:
  - **Prama LLC / BackgroundErase** for open-sourcing [PramaLLC/BEN](https://github.com/PramaLLC/BEN) (Apache-2.0), [PramaLLC/BEN2](https://huggingface.co/PramaLLC/BEN2) (MIT), and [PramaLLC/BEN3](https://huggingface.co/PramaLLC/BEN3) (MIT — [BEN3 Research](https://backgrounderase.com/research/ben3)).
  - **Meta AI** for the DINOv3 visual encoder architecture used by BEN3.

---

## License

This project is licensed under the Apache 2.0 License. Model weights and adapted upstream components are subject to their respective creators' licenses (Magnitude Apache-2.0, PramaLLC BEN Apache-2.0, BEN2 & BEN3 MIT License, Baidu Unlimited-SVG MIT License, jtydhr88 ComfyUI-UnlimitedSVG MIT License, Tencent WeVisOne-VL, Krea 2 Community License, Qwen License).
