# Ziggart Nodes — Workflows Exemples (`example_workflows/`)

Ce dossier contient **26 workflows ComfyUI prêts à charger** (`.json`, glisser-déposer directement dans ComfyUI ou accessibles depuis le menu **Workflow -> Browse Templates -> Ziggart-Nodes**) couvrant **l'intégralité des 78 nœuds Ziggart** dans tous leurs modes et cas d'usage.

---

## Liste des 26 Workflows et des Usages Couverts

### 1. [`01_Wildcards_3_Ways_and_LoRA_Encode.json`](./01_Wildcards_3_Ways_and_LoRA_Encode.json)
Tour complet des **5 nœuds de génération par Wildcards** et de leurs différents modes :
- **`ZiggartWildcardProcessor` (Way C1 — Fast Wildcard Processor)** :
  - **Usage 1A (Standard YAML / TXT & Choix dynamiques)** : Résolution récursive `__Ziggart/scenes/all__`, choix pondérés `{optA|optB|2.0::optC}`, multi-sélections `{2$$, $$__wildcard__}`.
  - **Usage 1B (Mode Recherche `search_wildcard_filter`)** : Champ `wildcard_text` laissé vide + filtre mot-clé (`"cyberpunk"`) pour piocher automatiquement parmi les 78 000+ entrées.
  - **Usage 1C (Mode `fixed`)** : Verrouillage de `populated_text` pour figer un prompt positif ou négatif.
- **`ZiggartWildcardProcessorAllInOne` (Way A — All-in-One Pillars & Mixed)** :
  - **Usage 2A (`combine_selected_pillars = True`)** : Combine automatiquement les sélections des 6 menus déroulants `Collection/` (`Macro/YAML/Themes`, `Character/Anatomy`, `Outfit/Pose`, `Environment/Vehicle`, `Style/Camera/Light`, `Mixed/Other`) avec `wildcard_text` et expose la recette brute sur `combined_wildcard_recipe`.
  - **Usage 2B (`combine_selected_pillars = False`)** : Mode insertion interactive où chaque sélection de pilier s'ajoute directement dans `wildcard_text`.
- **`ZiggartCollectionSceneBuilder` (Way C2)** :
  - Assemble visuellement la scène (`custom_prefix` + 6 piliers `Collection/` + `custom_suffix`) et envoie `wildcard_template` vers l'encodeur LoRA et le Recipe Saver.
- **`ZiggartWildcardEncode` (Fast Wildcard Encode LoRA)** :
  - Déploie les wildcards, extrait et charge automatiquement les tags `<lora:nom:poids_model:poids_clip>` sur `MODEL` et `CLIP`, et encode les segments séparés par `BREAK` en `CONDITIONING`.
- **`ZiggartWildcardRecipeSaver`** :
  - Sauvegarde l'image finale avec les métadonnées PNG (`ziggart_wildcard_template`, `ziggart_populated_text`, `ziggart_seed`) et le fichier `.json` associé.

---

### 2. [`02_Canonical_Duo_Trio_Theme_and_MultiCharacter_Detailer.json`](./02_Canonical_Duo_Trio_Theme_and_MultiCharacter_Detailer.json)
Pipeline de bout en bout pour les **scènes Canoniques (Single, Duo, Trio)** avec retouche multi-personnages ciblée :
- **`ZiggartCanonicalThemeResolver`** :
  - **Usage 2A (`cast_mode = "Duo (Female + Male)"`)** : Lit `Character-Outfits.json` à la volée dans `Collection/Themes/*` pour associer chaque personnage à sa vraie tenue canonique, générant `scene_prompt` ainsi que `character_1_prompt`, `character_2_prompt` et `character_3_prompt`.
  - **Usage 2B (`cast_mode = "Single (Any Gender)"` + `theme_search_filter = "albator"`)** : Filtrage thématique par mot-clé.
- **`ZiggartWildcardVLMEnhancer` (Wildcard-to-VLM Prompt Harmonizer)** :
  - Utilise le modèle GGUF local (`Krea 2 Turbo / Flux Natural Prose (Strict Character Lock)`) pour réécrire les fragments de wildcards en prose fluide tout en préservant strictement les noms et tenues canoniques.
- **`ZiggartMultiSubjectDetailer` (Multi-Character Grounded Krea2 Detailer)** :
  - Reçoit `character_1_prompt`, `character_2_prompt` et `character_3_prompt` directement depuis le résolveur canonique, localise jusqu'à 3 sujets distincts avec **WeVisOne-VL**, puis raffine chaque personnage séparément avec **Krea 2 Turbo** et son propre prompt !
- **`ZiggartWildcardRecipeSaver` (Mode Grille Comparative `build_comparison_grid = True`)** :
  - Compare côte-à-côte l'image de base (`base_image`) et l'image raffinée (`image`) tout en enregistrant le journal JSON des sujets détectés (`subjects_log_json`).

---

### 3. [`03_Detailers_Krea2_Standard_Chained_and_VLM_AutoPrompt.json`](./03_Detailers_Krea2_Standard_Chained_and_VLM_AutoPrompt.json)
Tous les usages de **`Detailers Krea2`** et **`Detailers Krea2 (VLM Auto-Prompt)`** :
- **Branche A — `ZiggartDetailerKrea2` enchaînés (Passe 1 `face` -> Passe 2 `eyes`)** :
  - Partage d'un seul **`ZiggartGGUFVLMLoader`** (`vlm_config`), prévisualisation des boîtes englobantes (`detection_preview`) et des crops raffinés (`cropped_refined`), masque de bruit latent (`use_latent_mask = True`) et fusion gaussienne (`feather_mask`).
- **Branche B — `ZiggartAutoPromptDetailer` (Multi-Instance Autonomous Prompting)** :
  - Détecte plusieurs zones (`"faces and hands"`, `max_detections = 4`), inspecte chaque crop individuellement avec le VLM pour rédiger un micro-prompt descriptif sur-mesure (`generated_prompts`), décharge le VLM une seule fois, puis raffine chaque crop avec Krea 2 Turbo.

---

### 4. [`04_Self_Healing_Quality_Critic_and_Surgical_Repair.json`](./04_Self_Healing_Quality_Critic_and_Surgical_Repair.json)
Auto-inspection et réparation chirurgicale des défauts anatomiques avec **`GGUF Quality & Anatomy Critic`** :
- **`ZiggartVLMImageCritic`** :
  - Inspecte l'image générée (`inspection_focus = "hands_and_limbs"` + `generation_prompt`), attribue une note de qualité (1–10), localise les défauts (`bboxes_json`, `defect_mask`, `preview_image`) et rédige un prompt de réparation (`fix_positive_prompt`).
- **Usage A — Pipeline Chirurgical Découplé (`ZiggartCropByBBox` -> `KSampler` -> `ZiggartStitchByBBox`)** :
  - **`BBox Crop`** extrait uniquement les boîtes défectueuses signalées par le Critic (alignées mod-8 à `768px`) + `crop_masks` + `stitch_pipe`.
  - Un `KSampler` personnalisé ré-échantillonne les crops avec `fix_positive_prompt`, puis **`BBox Feathered Stitch`** les réintègre sans couture dans l'image originale.
- **Usage B — Réparation Directe via `ZiggartDetailerKrea2`** :
  - Envoie `fix_positive_prompt` du Critic directement dans `detail_positive_prompt` de **Detailers Krea2**.

---

### 5. [`05_Mask_Aware_Inpainting_and_WeVisOne_Detector.json`](./05_Mask_Aware_Inpainting_and_WeVisOne_Detector.json)
Détection Open-Vocabulary et Inpainting guidé par masque et VLM :
- **`ZiggartWeVisOneDetector` (WeVisOne-VL Detector)** :
  - Détection autonome en vocabulaire ouvert (`"eyes or sunglasses"`), générant `detection_preview`, `mask`, `cropped_images` et `bboxes_json` sans lancer de diffusion.
- **`ZiggartVLMInpaintPrompter` (GGUF Mask-Aware Inpaint Prompter)** :
  - Prend l'image, un `MASK` (issu de **WeVisOne-VL Detector** ou dessiné au **MaskEditor** sur `LoadImage`) et une instruction courte (`edit_instruction`), encadre la cible sur la scène globale et génère `inpaint_positive_prompt`, `inpaint_negative_prompt`, `annotated_preview` et `bboxes_json` harmonisés avec l'éclairage de la scène.
- **`ZiggartCropByBBox` + Inpaint `KSampler` + `ZiggartStitchByBBox`** :
  - Découpe la zone masquée en `768px`, applique l'inpainting avec `SetLatentNoiseMask`, et recolle le résultat avec fondu gaussien.

---

### 6. [`06_Smart_Tile_Upscaler_VLM_vs_Fast_Mode.json`](./06_Smart_Tile_Upscaler_VLM_vs_Fast_Mode.json)
Les 2 modes du **`Krea2 VLM Smart Tile Upscaler` (`ZiggartSmartTileUpscaler`)** :
- **Mode A (`enable_vlm_tile_prompts = True` — Upscaling Intelligent Anti-Hallucination)** :
  - Le VLM GGUF décrit chaque tuile (`768px`, `tile_overlap = 128`) individuellement avant le passage de Krea 2 Turbo, empêchant l'apparition de visages ou personnages fantômes dans les tuiles de décor lors d'un upscale `2.0x`–`4.0x`.
- **Mode B (`enable_vlm_tile_prompts = False` — Mode Rapide Pure-Krea2)** :
  - Upscaling tuilé avec recouvrement et fusion pondérée sans charger de VLM.

---

### 7. [`07_Multimodal_VLM_Studio_VisionPrompt_and_Reference_Harmonizer.json`](./07_Multimodal_VLM_Studio_VisionPrompt_and_Reference_Harmonizer.json)
Tous les usages de **`GGUF Vision Prompt` (`ZiggartGGUFVisionPrompt`)** et de l'harmonisation multimodale :
- **Usage A — Reverse Prompting Rapide (Image-to-Prompt en 1 passe)** :
  - Convertit une image en prompt descriptif pour Krea 2 Turbo / Flux.
- **Usage B — Analyse Spécialiste Multi-Passes (`analyze_composition`, `analyze_subject`, `analyze_style`) + `detail_crop` + `reference_image`** :
  - **`ZiggartWeVisOneDetector`** extrait un crop haute-résolution (`detail_crop`) du sujet principal et l'envoie avec l'image globale et une image de référence (`reference_image`) à **`GGUF Vision Prompt`**, qui produit 4 sorties distinctes (`answer`, `composition`, `subject`, `style`).
- **Usage C — `ZiggartWildcardVLMEnhancer` guidé par `reference_image`** :
  - Harmonise un prompt wildcard (`Cinematic Director Shot`) pour adopter la palette et l'éclairage d'une image de référence connectée.

---

### 8. [`08_Master_All_18_Nodes_Complete_Showcase.json`](./08_Master_All_18_Nodes_Complete_Showcase.json)
**Vitrine Architecturale Complète** réunissant **les 18 nœuds 2D/VLM Ziggart** sur un seul canevas organisé en 5 colonnes thématiques :
1. **Wildcard & Canonical Theme Suite** (`ZiggartWildcardProcessor`, `ZiggartWildcardProcessorAllInOne`, `ZiggartCollectionSceneBuilder`, `ZiggartWildcardEncode`, `ZiggartCanonicalThemeResolver`, `ZiggartWildcardVLMEnhancer`)
2. **GGUF VLM Loader, Vision Prompt & Base Diffusion** (`ZiggartGGUFVLMLoader`, `ZiggartGGUFVisionPrompt`)
3. **Detailers Krea2 Suite** (`ZiggartMultiSubjectDetailer`, `ZiggartDetailerKrea2`, `ZiggartAutoPromptDetailer`)
4. **Detector, Quality Critic, Mask Inpaint & BBox Crop/Stitch** (`ZiggartWeVisOneDetector`, `ZiggartVLMImageCritic`, `ZiggartVLMInpaintPrompter`, `ZiggartCropByBBox`, `ZiggartStitchByBBox`)
5. **Smart Tile Upscaler & Recipe Comparison Saver** (`ZiggartSmartTileUpscaler`, `ZiggartWildcardRecipeSaver`)

---

### 9. [`09_3D_Generation_Idol_Gaussian_To_Mesh_SPAR3D_and_Hunyuan3D.json`](./09_3D_Generation_Idol_Gaussian_To_Mesh_SPAR3D_and_Hunyuan3D.json)
Pipeline complet des **10 nœuds de génération 3D (`Ziggart/3D`)** optimisés pour **RTX 3070 Ti (8 Go – 16 Go VRAM)** :
- **Préparation & Cache — `Ziggart3DModelDownloader` + `ZiggartIdolPreprocess`** :
  - Télécharge et met en cache les poids Idol / TripoSplat / BiRefNet et prépare une image carrée `1024×1024` détourée (`synthetic` ou `real` crop).
- **Branche 1 — `ZiggartIdolImageToGaussian` $\rightarrow$ `ZiggartIdolPruneSplat` + `ZiggartIdolInputCamera` $\rightarrow$ `ZiggartGaussianToMesh` + `Ziggart3DTurntableRenderer` + `Ziggart3DTurntableGifSaver`** :
  - Génère un **3D Gaussian Splat (`.ply`)** à partir d'une seule image avec **`speridlabs/idol`** (`~7.2 Go` VRAM), supprime les floaters de faible opacité (`ZiggartIdolPruneSplat`), extrait la caméra d'entrée prédite (`ZiggartIdolInputCamera`), convertit en maillage polygonal **`.glb` / `.obj`** avec couleurs par sommet et lissage Taubin, calcule une séquence **Turntable 360°** (`IMAGE` + `MASK`), et exporte un **GIF animé optimisé Discord** (`Ziggart3DTurntableGifSaver`).
- **Branche 2 — `ZiggartSPAR3DImageToMesh` (`low_vram_mode = True`, `~7.0 Go` VRAM)** :
  - Génère un maillage 3D **`.glb` texturé UV** et son nuage de points intermédiaire `.ply` en ~1 à 2 secondes avec **SPAR3D** (Stability AI).
- **Branche 3 — `ZiggartHunyuan3DImageToMesh` (`Hunyuan3D-2mini`, `~5.5 Go` VRAM)** :
  - Génère un maillage 3D `.glb` haute précision avec déchargement séquentiel automatique du modèle Shape avant l'exécution optionnelle de `Hunyuan3DPaintPipeline`.

---

### 10. [`10_Krea2_Prompt_Director_Modular_and_Master_Suite.json`](./10_Krea2_Prompt_Director_Modular_and_Master_Suite.json)
Pipeline complet des **6 nœuds `Ziggart/Krea2 Prompt Director`** optimisés pour **Krea2 (Qwen3VL-4B)** :
- **Pipeline Modulaire (4 nœuds chaînables)** :
  1. **`ZiggartThemeUniverseContext`** : Sélectionne un Thème (`Collection/Themes`), un Univers (`Collection/Universes`), ou le mode `Free Crossover` (tous les dossiers : `Collection`, `ziggart`, `jff`, `Encours`), avec filtre d'ambiance (`mood_filter`) et exclusion stricte des wildcards de prompts complets (`exclude_full_prompts = True`).
  2. **`ZiggartCharacterUnitBuilder` (Primary & Secondary)** : Construit chaque personnage avec liaison Personnage $\leftrightarrow$ Tenue héritée de **Wildcard-GPT** (`Canonical` 1:1, `Compatible`, `Free`, `Nude`) et **filtrage automatique d'occlusion Vêtement $\rightarrow$ Anatomie sur 9 zones** (bloque automatiquement les descriptions de poitrine, tétons, taille/ventre, dos, épaules/bras, fesses, zones intimes, cuisses/jambes ou pieds/chevilles si la tenue tirée les recouvre).
  3. **`ZiggartSceneStageAtmosphere`** : Sélectionne le Style, l'Action / Interaction Duo, l'Environnement (incluant `ziggart/Env/*`), l'Éclairage et la Caméra.
  4. **`ZiggartKrea2PromptAssembler`** : Compile le prompt final selon la structure `scoped` entre parenthèses avec ancre de dénombrement hors parenthèses (ou politiques `balanced`, `compact`, `rich`) et fournit les prompts individuels pour les Detailers ainsi que l'estimation de tokens Qwen3VL-4B.
- **Créateur de Personnage de la Tête aux Pieds (`ZiggartAnatomyCharacterCreator`)** :
  - Construit un personnage (`Female`, `Male`, `Creature`) à travers **28 sections anatomiques** où chaque section peut être mise sur `[None]` ou pilotée par un préréglage de vue (`Full Body Front`, `Back View / Seen From Behind`, `Back Over-the-Shoulder`, `Upper Body Portrait`, `Close-Up Face Only`, `Lower Body & Legs`).
- **Nœud All-in-One (`ZiggartKrea2MasterPromptDirector`)** :
  - Regroupe l'ensemble de la création Solo / Duo, des filtres Tenue/Anatomie, du compilateur Krea2 et du bouton **`🎲 Pre-Generate Prompt (Test Without Queue)`** dans un seul nœud.

---

### 11. [`11_Trio_Ensemble_Spatial_Layout_and_Regional_Conditioning.json`](./11_Trio_Ensemble_Spatial_Layout_and_Regional_Conditioning.json)
Pipeline complet **Multi-Personnages Trio/Ensemble + Contexte Thème/Univers + Conditionnement Régional Partition-de-l'Unité + Optimisation d'Attention** :
- **`ZiggartThemeUniverseContext` $\rightarrow$ `Char 1 (Primary)`, `Char 2 (Secondary)`, `Char 3 (Tertiary)`, `Scene Stage`, et `ZiggartKrea2TrioEnsembleDirector`** :
  - Connecte `ZIGGART_CONTEXT` et `ZIGGART_STAGE` directement au **Trio & Ensemble Director**. Si certains slots personnages ne sont pas câblés, le Trio Director génère automatiquement des personnages canoniques distincts depuis le `context`.
- **`ZiggartSpatialLayoutDesigner` (Interactive Regions + Preset Snapping)** :
  - Permet de choisir un préréglage (`layout_preset`) pour positionner instantanément les boîtes sur le canevas 2D interactif, puis de les déplacer/redimensionner à la souris et de les connecter **optionnellement** à `ZiggartRegionalConditioningComposer`.
- **`ZiggartRegionalConditioningComposer` (Partition-of-Unity + Harmonisation + Timestep Range)** :
  - Utilise des masques doux **Partition-de-l'Unité (`gaussian_soft_partition`, `normalize_overlap = True`)** garantissant $\sum_i M_i(y,x) \le 1.0$, un **masque de fond complémentaire** $M_{\text{bg}}(y,x)$, l'**harmonisation automatique du style/éclairage** (`inject_base_style_and_lighting`), et la **planification temporelle (`0.0 -> 0.70` séparation régionale + `0.70 -> 1.00` unification globale avec `full_scene_prompt`)**.
- **`ZiggartPromptTokenInspectorAndCompressor`** :
  - Analyse le budget de tokens CLIP (blocs de 77 tokens) et Qwen3VL-4B, détecte les doublons/contradictions et compresse les prompts trop longs en préservant les verrous personnages.
- **`ZiggartAttentionSelector`** :
  - Détecte et applique automatiquement le meilleur backend d'attention (`sage`, `flash`, `xformers`, `pytorch` SDPA) sur le `MODEL`.

---

### 12. [`12_Self_Healing_Detailer_Contour_Matting_and_Color_Lock.json`](./12_Self_Healing_Detailer_Contour_Matting_and_Color_Lock.json)
Pipeline **Auto-Réparation en Boucle Fermée, Détourage de Silhouette & Verrouillage Colorimétrique** :
- **`ZiggartContourMaskRefiner`** :
  - Convertit les boîtes rectangulaires de **WeVisOne-VL Detector** en masques de contour ajustés à la silhouette du sujet (contraste bord/fond + énergie Sobel + fermeture morphologique + fondu), évitant les halos de fond autour des doigts ou des cheveux.
- **`ZiggartClosedLoopSelfHealingDetailer`** :
  - Évalue chaque région détectée (`1.0–10.0`), ignore les régions déjà `>= target_score`, ré-échantillonne itérativement (`1..max_iterations`) les zones défectueuses avec `step_denoise_boost`, et conserve systématiquement la meilleure passe (`never_degrade = True`).
- **`ZiggartColorAndFrequencyMatcher`** :
  - Applique un transfert colorimétrique perceptuel de Reinhard (`lab_reinhard_transfer`) combiné à une séparation de fréquences pour préserver les détails haute fréquence tout en verrouillant la teinte de peau et l'éclairage local.

---

### 13. [`13_3D_Avatar_HairDeck_VRM_and_Live_Webcam_Mocap.json`](./13_3D_Avatar_HairDeck_VRM_and_Live_Webcam_Mocap.json)
Pipeline complet des **8 nœuds `Ziggart/3D/Avatar`** pour la création d'avatars 3D VRM animables, cheveux dynamiques HairDeck et suivi Webcam temps réel :
- **`ZiggartAvatarModelDownloader` (Auto-Download & Cache Permanent)** :
  - Télécharge automatiquement les poids (`hyz317/HairDeck`, `jasongzy/Make-It-Animatable`, `VAST-AI/UniRig`, `ZhengPeng7/BiRefNet-matting`) lors de la 1ère exécution dans `ComfyUI/models/3d/ziggart_avatars` et écrit un manifeste local `.ziggart_cached_manifest.json` pour une réutilisation instantanée (< 1 ms) lors des exécutions suivantes.
- **`ZiggartAvatarCanonicalPrep` (Canonical T-Pose & Hair Splitter)** :
  - Détoure et centre le personnage, extrait le masque capillaire (`hair_mask`) pour HairDeck et produit une image corps sans mèches latérales (`body_ready_image`) afin d'éviter que Hunyuan3D / SPAR3D ne fusionne les cheveux aux épaules.
- **`ZiggartHairDeckGenerator` (HairDeck 3D Stylized Hair Cards & Spring-Bones)** :
  - Génère des **Hair Cards 3D** structurées (`anime_layered`, `long_flowing`, `twin_tails`, `short_spiky`) ainsi que leurs chaînes d'os physiques (**Spring-Bones**) attachées à la tête.
- **`ZiggartAutoRigger` + `ZiggartFacialBlendshapeBuilder` + `ZiggartVRMAssembler` + `ZiggartAvatarFunFX`** :
  - Rigge automatiquement le maillage avec une armature humanoïde **25 os VRM**, génère **20 BlendShapes faciaux & visèmes** (`aa`, `ih`, `ou`, `ee`, `oh`, `blink`, `happy`, `surprised`, `chibi_big_head`), assemble les cheveux physiques + accessoires 3D (`cat_ears`, `angel_halo`, `cyber_visor`, `demon_horns`) et exporte un fichier **`.vrm` binaire natif** (`VRMC_vrm` + `VRMC_springBone`).
- **`ZiggartVRMPoseAndMocapStudio` (Interactive 3D VRM Pose Editor & Live Webcam "Replace Me!" Mocap)** :
  - Intègre un viewport 3D interactif (`web/ziggart_avatar_studio.js`) avec manipulation d'os à la souris, simulation physique Verlet des cheveux à 60 FPS, mode **`🎥 Toggle Live Webcam & Mic Mocap (Replace Me!)`** (suivi tête/corps/mains + lip-sync micro temps réel + composite fond webcam ou fond vert), fenêtre **`🗗 Pop-Out Broadcast Window`** pour OBS / Discord / Zoom, et génération synchronisée des passes `IMAGE`, `MASK`, `DEPTH`, `NORMAL` et `OPENPOSE`.

---

### 14. [`14_3D_FlowHMR_Video_and_Webcam_Mocap_to_VRM_Avatar.json`](./14_3D_FlowHMR_Video_and_Webcam_Mocap_to_VRM_Avatar.json)
Pipeline complet **FlowHMR 3D Video & Webcam Mocap vers Avatar VRM** (`Ziggart/3D/Mocap`) :
- **`ZiggartFlowHMRModelLoader` (Cache & Gestionnaire de Poids FlowHMR)** :
  - Gère et met en cache les poids `ZeyuLing/Motius-FlowHMR-Base` ou `flowhmr_latest` (affiné par RL GRPO physique) dans `ComfyUI/models/3d/ziggart_mocap/` (`auto_download_weights = False` par défaut pour éviter les téléchargements inattendus).
- **`ZiggartFlowHMRWebcamCapture` & `ZiggartFlowHMRVideoExtractor`** :
  - Capture des séquences vidéo ou le flux webcam OpenCV / buffer interactif et extrait 52 articulations SMPL-H ainsi que la translation globale de la racine via le moteur intégré `procedural_optical_baseline` (sans dépendance externe requise).
  - Comprend l'optimisation `--static_camera` pour les webcams et plans fixes, divisant la consommation VRAM par deux.
- **`ZiggartMocapRetargetVRM` (Retargeting SMPL-H ➔ 25 Os VRM)** :
  - Convertit les 52 articulations SMPL-H en angles d'Euler pour l'armature humanoïde VRM 25 os, applique le verrouillage de contact au sol ($Y \ge 0$) et un lissage temporel anti-bruit (EMA).
- **`ZiggartAvatarMocapDrive` & `ZiggartMocapExporter`** :
  - Anime le personnage 3D VRM image par image, simule la physique dynamique Verlet des mèches HairDeck et génère les passes vidéo synchronisées (`RGB`, `MASK`, `DEPTH`, `NORMAL`, `OPENPOSE`) prêtes pour les modèles de diffusion vidéo (AnimateDiff, Wan2.1, HunyuanVideo).
  - Exporte la capture au format standard `.bvh`, `.npz` ou `.json` pour Blender, Unity, Unreal Engine 5, VSeeFace et Warudo.

---

### 15. [`15_Folder_Image_Batch_Queue_to_Vision_and_SingleLine_TXT_Saver.json`](./15_Folder_Image_Batch_Queue_to_Vision_and_SingleLine_TXT_Saver.json)
Pipeline complet **Traitement de Dossier d'Images (1 par 1) vers `GGUF Vision Prompt` & Sauvegarde `.txt` Mono-Ligne (`Ziggart/LLM`)** :
- **`ZiggartFolderImageQueueLoader` (Ziggart Folder Image Batch & Queue Loader)** :
  - Scanne un dossier d'images (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tiff`, `.gif`, `.avif`, etc.), trie les fichiers (`natural_alphabetical`, `date_modified_asc`, `date_modified_desc`, `random_seeded`), propose les options `include_subfolders` et `skip_existing_txt` (pour reprendre un batch interrompu en ignorant les images ayant déjà un `.txt`), et affiche le nombre exact de queues nécessaires.
  - Intègre 3 boutons interactifs dans l'interface ComfyUI (`web/ziggart_folder_queue.js`) : **`🔍 Scan Folder & Count Queues`**, **`🔄 Reset Index to 0`**, et **`▶️ Queue All Remaining Images (1-by-1)`** qui lance automatiquement toutes les queues nécessaires en incrémentant `image_index` image par image.
- **`ZiggartGGUFVisionPrompt` + `ZiggartGGUFVLMLoader`** :
  - Analyse chaque image chargée par le Folder Loader et rédige son prompt descriptif.
- **`ZiggartVisionPromptTxtSaver` (Ziggart Vision Prompt TXT & Wildcard Line Saver)** :
  - Reçoit la sortie `answer` du Vision Prompt et la sauvegarde dans un fichier `.txt` maître (ex. `all_prompts_krea2.txt`) en ajoutant **1 nouvelle ligne par passe** (`write_mode = "append_new_line"`, **0 ligne vide**).
  - Inclut les options `flatten_to_single_line` (convertit les prompts multi-lignes en une seule ligne propre `' '.join(text.split())`), `clean_markdown_formatting` (supprime les titres `**...:**` et puces `- `), `skip_duplicate_lines` (évite les doublons), `line_prefix`/`line_suffix`, et `save_individual_sidecar_txt` (sauvegarde également `<image_name>.txt` à côté de chaque image).
- **`ZiggartDatasetCaptionCuratorAndTriggerInjector` (Ziggart Dataset Caption Curator & Trigger Injector)** :
  - Audite et nettoie un dossier complet d'images et de fichiers `.txt` sidecars pour l'entraînement LoRA / Krea2 / Flux : suppression automatique du boilerplate VLM (`"In this image..."`, `"Here is a detailed prompt:"`), injection idempotente de `trigger_word_prefix` / `trigger_word_suffix` sans doublons, règles `find_and_replace_rules` (`ancien -> nouveau`) et `banned_phrases`, vérification du budget de tokens CLIP/Qwen3VL (`max_token_budget`), modes `dry_run_preview_only` / `write_in_place_atomic` / `export_to_output_folder`, et génération d'une planche contact QA visuelle (`qa_contact_sheet`) + rapport JSON (`qa_report_json`).

---

### 16. [`16_Vision_Prompt_Iterative_Revision_Loop.json`](./16_Vision_Prompt_Iterative_Revision_Loop.json)
Boucle itérative **Vision → Génération → Comparaison & Révision** (`Ziggart/LLM`) :
- **`ZiggartGGUFVisionPromptReviser`** : Compare l'image cible d'origine (`original_image`) et l'image générée (`generated_image`) par rapport au `current_prompt`, diagnostique les éléments manquants ou hallucinés, et produit `revised_prompt`, `diff_report`, `fidelity_score` (`1.0–10.0`) et `needs_revision`.
- **`ZiggartPromptRevisionGate`** : Sélectionne `active_prompt` selon `needs_revision` et cumule les notes d'itération (`accumulated_notes`) pour éviter les oscillations sur les passes 2 et 3.

---

### 17. [`17_Interactive_Vision_Prompt_Review_and_Chat.json`](./17_Interactive_Vision_Prompt_Review_and_Chat.json)
Pipeline interactif **Image → `GGUF Vision Prompt` → Pause & Discussion Multi-Tours en Streaming → Génération** (`Ziggart/LLM`) :
- **`ZiggartGGUFVisionPrompt`** : Génère le prompt initial (`answer`) avec `caption_preset` + `verbosity`, et transmet le contexte complet (`vision_session` : image(s), configuration GGUF et historique initial) vers le nœud de révision.
- **`ZiggartGGUFVisionPromptChatGate` (`GGUF Vision Prompt Review & Chat` — `web/ziggart_vision_chat.js`)** :
  - Met l'exécution ComfyUI en **pause** dès réception du prompt pour vous laisser lire, corriger ou discuter avec le VLM local en **streaming temps réel** avant de lancer la diffusion.
  - **`💬 Ask / Discuss` & `⏹ Stop`** : Posez une question au VLM avec streaming des tokens en direct et bouton d'arrêt instantané.
  - **`✨ Refine Prompt` / `💬 Send` (`chat_mode`) & `🧹 Reset Context`** : En mode `prompt_review` (défaut), expliquez ce que la vision a manqué pour réécrire le prompt ; en mode `free_chat`, discutez librement en multi-tours (vision ou texte seul, compatible GGUF et Magnitude MoE) sans consigne de réécriture. Réinitialisez le fil de discussion sans perdre votre texte édité.
  - **Édition manuelle + `↩ Undo` + `📊 Diff` + Ciblage de Région (`Region-Pinning`) + `⤢ Expand`** : Tracez un cadre directement sur la vignette dans la fenêtre modale pour zoomer une région précise lors du tour suivant, comparez les versions mot à mot, ou annulez à tout moment.
  - **`▶ Continue Workflow` / `✖ Cancel`** : Libère proprement la VRAM (`free_vram_on_continue = True`) et transmet `final_prompt` au reste du workflow (`CLIPTextEncode` → `KSampler` → `SaveImage`).

---

### 18. [`18_OpenAI_API_and_Batch_Folder_Captioner.json`](./18_OpenAI_API_and_Batch_Folder_Captioner.json)
Pipeline haut débit **API VLM OpenAI-Compatible + Captioning Batch Multi-Images avec Reprise (`Ziggart/LLM`)** :
- **`ZiggartOpenAIVLMLoader`** : Configure une cible HTTP OpenAI-compatible (Ollama, LM Studio, `llama-server`, vLLM, ou OpenAI API) sur la broche standard `GGUF_VL_MODEL` avec streaming SSE natif.
- **`ZiggartBatchFolderVisionCaptioner`** : Scanne tout un dossier d'images et les annote en **une seule exécution** sans recharger le modèle entre les images (`chat_batch`, barre de progression, `caption_preset`, `verbosity`), sauvegarde atomiquement les sidecars `<image>.txt` + le `.txt` maître et écrit un journal `.ziggart_batch_manifest.json` pour reprendre proprement après interruption.
- **`ZiggartDatasetCaptionCuratorAndTriggerInjector`** : Inspecte, nettoie et injecte vos trigger words sur le dataset généré.

---

### 19. [`19_Direct3D_V3_HighDetail_Mesh_Refinement_and_Multiview.json`](./19_Direct3D_V3_HighDetail_Mesh_Refinement_and_Multiview.json)
Pipeline de raffinement géométrique haute définition **Direct3D-V3 Latent-Free Voxel Refinement & Multiview (`Ziggart/3D`, 8 Go VRAM)** :
- **`Ziggart3DModelDownloader` + Génération Coarse (`ZiggartHunyuan3DImageToMesh`)** : Pré-cache les poids **Direct3D-V3 INT8** (`MostAadTech/Direct3D-V3-int8`, `W8G32`, `~5.9 Go` total / `~1.31 GiB` par stage) ou **FP16** (`wushuang98/Direct3D-V3`) + `facebook/dinov3-vith16plus-pretrain-lvd1689m`, et génère un maillage coarse initial (`ZIGGART_MESH`).
- **Branche A — `ZiggartDirect3DV3Refine` (Raffinement Single-View `512`/`1024`/`1536`)** :
  - Raffine le maillage coarse sans latent via les noyaux linéaires INT8 fusionnés sous Triton (avec fallback pure-PyTorch et shims Windows sans compilation pour le voxelizer SAT et `flash_attn`).
  - Prend en charge `sharp_edges` (Sparse Dual Contouring), le guidage `cfg` / `apg` / `fdg`, `speed_mode` (`lossless` / `fast` / `fastest` / `off`), le transfert de couleurs `transfer_from_coarse` ou `hunyuan3d_paint` séquentiel.
- **Branche B — `ZiggartDirect3DV3RefineMultiview` (Raffinement Multi-Vues 6 Caméras)** :
  - Fusionne jusqu'à 6 vues (`front`, `back`, `left`, `right`, `top`, `bottom` + masques optionnels) pondérées par les normales des patchs du maillage coarse, avec `multiview_speed = "fast"` (passe inconditionnelle partagée) avant rendu **Turntable 360°** (`Ziggart3DTurntableRenderer` + `Ziggart3DTurntableGifSaver`).

---

### 20. [`20_VLM_Prompt_Templates_Krea2_and_Vision_Pipeline.json`](./20_VLM_Prompt_Templates_Krea2_and_Vision_Pipeline.json)
Pipeline complet de **Templates Éditables par Modèle VLM pour Krea 2 (`Qwen3-VL-4B` CLIP)** (`Ziggart/LLM`) :
- **`ZiggartGGUFVisionPromptTemplates` (`GGUF Vision Prompt Templates (Krea2)`)** :
  - Fournit des prompts système/utilisateur préconstruits et éditables ainsi que les paramètres d'échantillonnage et pénalités officiellement recommandés (`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `presence_penalty`, `max_tokens`, `context_size`, `reasoning_effort`) pour **27 VLM & MoE open-source** (`Qwen3.5-9B/27B`, `Qwen3.8-27B`, `Qwen3.8-Flash-Next (180B-A6B)`, `Qwen4-35B-A3B`, `Qwen3-VL`, `Ornith-1.5-9B`, `Gemma-4-E4B/12B/26B-A4B/31B`, `GLM-4.6V-Flash`, `GLM-4.1V-9B-Thinking`, `GLM-5.3-Flash (321B-A18B)`, `Inkling-2-Mini`, `Inkling-2-Small`, `Nemotron-3.5-Super-VL (120B-A12B)`, `DeepSeek-V4.1-Flash (Text-Only MoE)`, `JoyCaption Beta One`, `InternVL3.5`, `MiniCPM-V 4.5`, `Ministral-3`, `Pixtral-12B`, `MiMo-VL-7B`, `NemoChonk-Nano-95B-A7B (Mistral 5 MoE)`, `Muse-Glimmer-1.5-30B`, et fallback universel) avec bascule **Thinking / Non-Thinking** et niveau de détail (`short`, `medium`, `detailed`).
- **Branche A (Câblage 1-Fil `prompt_bundle`, Non-Thinking)** :
  - `Qwen3.5-9B` (`thinking_mode = False`, `detail_level = "medium"`) relié en 1 seul câble `prompt_bundle` à `ZiggartGGUFVisionPrompt` $\rightarrow$ `ZiggartGGUFVisionPromptChatGate` $\rightarrow$ `CLIPTextEncode` $\rightarrow$ `KSampler` $\rightarrow$ `SaveImage`.
- **Branche B (Câblage Individuel, Thinking)** :
  - `Gemma-4-12B` (`thinking_mode = True`, `detail_level = "detailed"`, `extra_instructions`) relié fil par fil à un second `ZiggartGGUFVisionPrompt` avec ses paramètres officiels (`temperature = 1.0`, `top_p = 0.95`, `top_k = 64`, `repeat_penalty = 1.05`, `max_tokens = 4096`).

---

### 21. [`21_Studio_Alpha_Matte_Depth_PBR_and_Semantic_Foil_Plates.json`](./21_Studio_Alpha_Matte_Depth_PBR_and_Semantic_Foil_Plates.json)
Pipeline complet **Studio Assets (`Ziggart/Detector`, `Ziggart/3D`, `Ziggart/Detailer`)** pour *Trading Card Creator*, *Comic Book Creator* & *3D Prep* :
- **`ZiggartAlphaMatteAndCutout`** : Dégrossit les découpes personnage/carte via **BiRefNet GPU** ou **PramaLLC BEN (`ben_gpu`)** (avec fallback rapide GPU contour-saliency), applique un défrangeage des bordures (`defringe_strength`), et exporte `rgba_image`, `rgb_defringed`, `alpha_mask`, et `subject_bbox_json`.
- **`ZiggartDepthNormalPBRMaps`** : Génère en GPU les cartes alignées `depth_map`, `normal_map`, `roughness_map`, `metallic_map`, et `ao_map` (avec patch `enable_seamless_tiling` optionnel sur `MODEL`).
- **`ZiggartSemanticFoilAndFinishPlates`** : Produit les plaques de finition `foil_mask`, `spot_uv_mask`, et `emboss_mask` calibrées en couverture avec prévisualisation superposée.

---

### 22. [`22_Krea2_Reference_Lock_Character_and_Style_Consistency.json`](./22_Krea2_Reference_Lock_Character_and_Style_Consistency.json)
Pipeline **Verrouillage Hybride d'Identité & Style Krea2 (`Ziggart/Krea2 Prompt Director`)** :
- **`ZiggartKrea2ReferenceLock`** : Combine l'injection native **`reference_latents`** (VAE / `ReferenceLatent` auto-détecté), l'extraction cachée **VLM Visual DNA** (SHA-256), un hook **LoRA** optionnel, et la sortie **`ZIGGART_STYLE_REF`** câblée dans **`ZiggartColorAndFrequencyMatcher`** après `VAEDecode` pour verrouiller les visages, tenues et palettes d'une planche BD ou d'une faction complète de cartes.

---

### 23. [`23_Batch_Quality_Loop_Critic_SelfHeal_and_Alpha_Upscaler.json`](./23_Batch_Quality_Loop_Critic_SelfHeal_and_Alpha_Upscaler.json)
Pipeline **Qualité Batch Automatisée (`Phase 4 / v1.15.0`)** pour *Deck Factory* et *Comic Batch* :
- **`ZiggartVLMImageCritic`** : Évalue un lot complet en mode `contact_sheet_single_pass` (jusqu'à 9 vignettes numérotées par passe VLM sans rechargement) et émet `critique_report` (`passing_frame_indices` / `failing_frame_indices`).
- **`ZiggartClosedLoopSelfHealingDetailer`** (`batch_skip_passing = True`, `critic_report_json` câblé) : Ignore automatiquement les cartes/planches réussies et ne corrige que les images défectueuses en 1 passe Krea2.
- **`ZiggartAlphaMatteAndCutout` → `ZiggartSmartTileUpscaler`** (`alpha_aware = True`, `only_frame_indices` câblé sur `critique_report`) : Préserve les découpes RGBA défrangées et n'applique le raffinement par tuiles Krea2 que sur les images en échec.

---

### 24. [`24_Unlimited_SVG_Image_to_Vector.json`](./24_Unlimited_SVG_Image_to_Vector.json)
Pipeline **Image-to-SVG Vectorisation (`Ziggart/Vector`)** basé sur **`baidu/Unlimited-SVG`** et le backend natif ComfyUI `CLIP` sans dépendance de **`jtydhr88/ComfyUI-UnlimitedSVG`** :
- **`ZiggartUnlimitedSVGLoader`** : Charge `unlimited_svg.safetensors` (~6.7 Go BF16) en `CLIP` standard ComfyUI avec téléchargement automatique depuis `jtydhr88/Unlimited-SVG-ComfyUI` dans `ComfyUI/models/text_encoders/`.
- **`ZiggartImageToSVG`** : Vectorise l'image (et son `MASK` transparent depuis `LoadImage` ou `ZiggartAlphaMatteAndCutout` avec `invert_mask = True`) en `SVG` natif, `svg_code` et `stats_json` avec presets (`Diagram / Logo`, `Illustration`, `Photo / Natural`), libération VRAM coordonnée, streaming temps réel et fermeture automatique des balises XML tronquées.
- **`ZiggartSVGSaverAndPreview`** : Enregistre les fichiers `.svg` dans le dossier `output/` de ComfyUI et affiche un aperçu vectoriel natif dans le navigateur (sans dépendance Cairo/`resvg`) avec changement de fond, copie du code SVG et téléchargement direct.

---

### 25. [`25_BEN_Background_Removal.json`](./25_BEN_Background_Removal.json)
Pipeline **Suppression d'Arrière-Plan Haute Précision (`Ziggart/Detector`)** basé sur **PramaLLC BEN (Apache-2.0)**, **BEN2 (MIT)** et **BEN3 DINOv3 (MIT)** :
- **Branche A — `ZiggartBENRemoveBackground` (BEN2 + `refine_foreground`)** : Télécharge automatiquement `BEN2_Base.safetensors` (~380 Mo) dans `ComfyUI/models/rembg/`, affine les couleurs de bordure sur GPU (`refine_foreground = True`, `defringe_strength`), et exporte la découpe `transparent (RGBA)` + le masque alpha.
- **Branche B — `ZiggartBENRemoveBackground` (BEN3 DINOv3 Multi-Hypothèses)** : Utilise `ben3.pth` (encodeur DINOv3 ViT-B/16 + décodeur DPT à 3 hypothèses, `transformers>=4.56.0`) avec sélection automatique par tête de score (`auto (best score)`) et compositing `chroma_green`.
- **Branche C — `ZiggartAlphaMatteAndCutout` (`backend = "ben_gpu"`)** : Utilise directement BEN2/BEN3/BEN1 dans le nœud Studio avec recadrage serré (`crop_to_subject = True`).

---

### 26. [`26_Magnitude_SSD_MoE_Chat_and_Vision.json`](./26_Magnitude_SSD_MoE_Chat_and_Vision.json)
Pipeline **Grands Modèles MoE sur SSD NVMe via Magnitude (`Ziggart/LLM`, zéro installation manuelle)** :
- **`ZiggartMagnitudeMoELoader` (`Ziggart Magnitude MoE Loader (SSD Auto-Install)`)** : Télécharge automatiquement et vérifie par **SHA-256** le runtime portable `magnitude-cli-only` dans `Ziggart-nodes/bin/magnitude/` (laissez `auto_download_runtime = True` même pour des modèles locaux !), intègre un bouton **`🔍 Scan Folder for Local Models`** + sélecteur **`📂 Pick Local Model`** (regroupe les GGUF multi-parties et associe les `mmproj` automatiquement), enregistre vos dossiers locaux via `magnitude models folders add`, gère `magnitude serve` et libère la VRAM (`stop_model` / `stop_server` / `keep_warm`). Compatible avec tous les modèles MoE du catalogue (`Qwen4 35B-A3B`, `Gemma 4 26B-A4B`, `Qwen3.8 Flash Next 180B-A6B`, `Nemotron 3.5 Super VL 120B-A12B`, `GLM-5.3 Flash 321B-A18B`, `Inkling 2 Small`, `DeepSeek V4.1 Flash`) ou tout dépôt Hugging Face / GGUF local.
- **Branche A — Vision Multimodale + Template + Chat Interactif (`ZiggartGGUFVisionPromptTemplates` $\rightarrow$ `ZiggartMagnitudeChatVision` $\rightarrow$ `ZiggartGGUFVisionPromptChatGate`)** : Connecte l'image source et un `prompt_bundle` 1-fil (`Qwen4-35B-A3B`) pour analyser l'image avec séparation propre `response` / `thinking`, puis enchaîne directement `response` + `vision_session` dans `ZiggartGGUFVisionPromptChatGate` (`unload_after_run = False` + `free_vram_on_continue = True`, modes `prompt_review` ou `free_chat`) pour affiner le prompt ou discuter en streaming sans recharger le MoE entre les tours.
- **Branche B — Chat Texte Pur (`ZiggartMagnitudeChatVision` sans image)** : Génère des prompts ou discute librement avec le même MoE chargé sur SSD (et exporte également `vision_session` pour poursuivre la discussion en mode `chat_mode = "free_chat"`), avec relâchement automatique de la VRAM en fin de passe (`unload_after_run = True`).





