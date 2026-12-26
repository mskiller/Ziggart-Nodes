from __future__ import annotations

import json
from pathlib import Path
import pytest


def test_model_config_magnitude_uses_local_vram():
    import embedded_model as em

    cfg = em.ModelConfig(
        backend="magnitude",
        api_model="qwen4-35b-a3b",
        context_size=16384,
        magnitude_ssd_dir="D:/AI/magnitude",
        magnitude_auto_download=True,
        magnitude_auto_pull=True,
        magnitude_unload_mode="stop_model",
    )
    assert cfg.uses_local_vram is True
    assert cfg.backend == "magnitude"
    assert cfg.magnitude_unload_mode == "stop_model"


def test_embedded_manager_loads_chats_guards_modality_and_unloads_magnitude(monkeypatch: pytest.MonkeyPatch):
    import embedded_model as em
    import magnitude_backend as mb

    mgr = em.EmbeddedModelManager()
    events: list[str] = []

    monkeypatch.setattr(em, "release_comfy_vram", lambda: events.append("evict_comfy"))
    monkeypatch.setattr(em, "release_ziggart_vram", lambda **kw: events.append("evict_ziggart"))
    monkeypatch.setattr(em, "release_aux_vram", lambda: events.append("evict_aux"))
    monkeypatch.setattr(em, "empty_accelerator_cache", lambda: events.append("empty_cache"))

    def fake_ensure_server(**kw):
        events.append(f"start_server:{kw.get('ssd_models_dir')}")
        return "http://127.0.0.1:10100/inference/v1"

    def fake_ensure_model(model_id, **kw):
        events.append(f"ensure_model:{model_id}")
        if "deepseek" in model_id:
            return {"id": "deepseek-v4.1-flash", "input_modalities": ["text"]}
        return {"id": "qwen4-35b-a3b", "input_modalities": ["text", "image"]}

    def fake_unload(**kw):
        events.append(f"magnitude_unload:{kw.get('unload_mode')}")

    monkeypatch.setattr(mb.MAGNITUDE_RUNTIME, "ensure_server_running", fake_ensure_server)
    monkeypatch.setattr(mb.MAGNITUDE_RUNTIME, "ensure_model_available", fake_ensure_model)
    monkeypatch.setattr(mb.MAGNITUDE_RUNTIME, "unload", fake_unload)

    captured_chat: dict = {}

    def fake_openai_chat(messages, **kw):
        captured_chat["messages"] = messages
        captured_chat["stream"] = kw.get("stream")
        captured_chat["url"] = mgr._active_openai_url()
        captured_chat["model"] = mgr._config.api_model
        return "<think>checking scene</think>A vivid sunset over mountains."

    monkeypatch.setattr(mgr, "_chat_openai_compatible", fake_openai_chat)

    cfg = em.ModelConfig(
        backend="magnitude",
        api_model="qwen4-35b-a3b",
        context_size=8192,
        magnitude_ssd_dir="D:/ssd_mag",
        magnitude_unload_mode="stop_model",
    )
    mgr.load(cfg, unload_comfy_models=True)
    assert "evict_comfy" in events
    assert "start_server:D:/ssd_mag" in events
    assert "ensure_model:qwen4-35b-a3b" in events
    assert mgr._active_openai_url() == "http://127.0.0.1:10100/inference/v1"

    # Multimodal vision call succeeds on multimodal MoE
    vision_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }
    ]
    out = mgr.chat(
        vision_msgs,
        max_tokens=256,
        temperature=0.7,
        top_p=0.9,
        top_k=20,
        seed=0,
        enable_thinking=False,
        strip_thinking=True,
    )
    assert out == "A vivid sunset over mountains."
    assert captured_chat["stream"] is True
    assert captured_chat["url"] == "http://127.0.0.1:10100/inference/v1"

    # Unload triggers stop_model
    mgr.unload()
    assert "magnitude_unload:stop_model" in events
    assert mgr._active_openai_url() == ""

    # Text-only MoE rejects image payloads with a clear error
    text_cfg = em.ModelConfig(
        backend="magnitude",
        api_model="deepseek-v4.1-flash",
        context_size=8192,
        magnitude_unload_mode="stop_server",
    )
    mgr.load(text_cfg, unload_comfy_models=False)
    with pytest.raises(em.EmbeddedLlamaError, match="text-only"):
        mgr.chat(
            vision_msgs,
            max_tokens=128,
            temperature=0.7,
            top_p=0.9,
            top_k=20,
            seed=0,
            enable_thinking=False,
        )
    mgr.unload()
    assert "magnitude_unload:stop_server" in events


def test_magnitude_moe_loader_creates_valid_config_and_handles_custom_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import magnitude_nodes as mn
    import magnitude_backend as mb

    allowed_root = tmp_path / "NVMe"
    ssd_dir = allowed_root / "magnitude"
    gguf_dir = allowed_root / "ggufs"
    outside_dir = tmp_path / "outside_dir"
    ssd_dir.mkdir(parents=True)
    gguf_dir.mkdir(parents=True)
    outside_dir.mkdir(parents=True)

    loader = mn.ZiggartMagnitudeMoELoader()
    assert mn.ZiggartMagnitudeMoELoader.RETURN_TYPES == ("GGUF_VL_MODEL",)
    assert mn.ZiggartMagnitudeMoELoader.CATEGORY == "Ziggart/LLM"

    opt_inputs = mn.ZiggartMagnitudeMoELoader.INPUT_TYPES()["optional"]
    bin_tooltip = opt_inputs["magnitude_binary_path"][1]["tooltip"]
    assert "bin/magnitude/" in bin_tooltip
    assert "ziggart_config.json" in bin_tooltip

    # Unauthorized ssd_models_dir / local_gguf_dir rejected cleanly with ValueError
    with pytest.raises(ValueError, match="Blocked ssd_models_dir"):
        loader.create_config(
            model_preset="Qwen4 35B-A3B (MoE · Vision + Chat)",
            context_size=16384,
            ssd_models_dir=str(outside_dir),
        )
    with pytest.raises(ValueError, match="Blocked local_gguf_dir"):
        loader.create_config(
            model_preset="Qwen4 35B-A3B (MoE · Vision + Chat)",
            context_size=16384,
            local_gguf_dir=str(outside_dir),
        )

    monkeypatch.setenv("ZIGGART_ALLOWED_MODEL_DIRS", str(allowed_root))

    (cfg,) = loader.create_config(
        model_preset="Qwen4 35B-A3B (MoE · Vision + Chat)",
        context_size=16384,
        ssd_models_dir=str(ssd_dir),
        local_gguf_dir=str(gguf_dir),
        auto_download_runtime=True,
        auto_pull_model=True,
        unload_mode="stop_model",
        request_timeout=600.0,
        verbose_cli=True,
    )
    assert cfg.backend == "magnitude"
    assert cfg.api_model == "qwen4-35b-a3b"
    assert cfg.uses_local_vram is True
    assert cfg.context_size == 16384
    assert Path(cfg.magnitude_ssd_dir) == ssd_dir
    assert Path(cfg.magnitude_local_gguf_dir) == gguf_dir.resolve()
    assert cfg.magnitude_unload_mode == "stop_model"
    assert cfg.verbose_cli is True

    # custom_model_id overrides preset when approved by operator config/env
    monkeypatch.setenv(
        "ZIGGART_ALLOWED_MAGNITUDE_MODELS",
        "magnitudedev/Qwen3.8-Flash-Next-NVFP4-GGUF",
    )
    (custom_cfg,) = loader.create_config(
        model_preset="Qwen4 35B-A3B (MoE · Vision + Chat)",
        context_size=8192,
        custom_model_id="magnitudedev/Qwen3.8-Flash-Next-NVFP4-GGUF",
    )
    assert custom_cfg.api_model == "magnitudedev/Qwen3.8-Flash-Next-NVFP4-GGUF"

    # Custom preset with blank custom_model_id raises clean ValueError
    with pytest.raises(ValueError, match="custom_model_id|No Magnitude model"):
        loader.create_config(
            model_preset=mb.CUSTOM_MAGNITUDE_PRESET,
            context_size=8192,
            custom_model_id="",
        )


def test_extract_thinking_and_response_supports_think_and_gemma_channel():
    import magnitude_nodes as mn

    resp, think = mn.extract_thinking_and_response(
        "<think>Step 1: check lighting.\nStep 2: compose.</think>\nWarm sunset portrait."
    )
    assert resp == "Warm sunset portrait."
    assert "Step 1: check lighting." in think

    resp2, think2 = mn.extract_thinking_and_response(
        "<|channel>thought\nAnalyzing hands and eyes.<channel|>Sharp studio shot."
    )
    assert resp2 == "Sharp studio shot."
    assert "Analyzing hands and eyes." in think2


def test_magnitude_chat_vision_text_vision_history_bundle_and_unload(monkeypatch: pytest.MonkeyPatch):
    import numpy as np
    import embedded_model as em
    import magnitude_nodes as mn

    node = mn.ZiggartMagnitudeChatVision()
    cfg = em.ModelConfig(
        backend="magnitude",
        api_model="qwen4-35b-a3b",
        context_size=8192,
        magnitude_unload_mode="stop_model",
    )

    calls: list[dict] = []
    unloaded = {"count": 0}

    def fake_load(c, unload_comfy_models=True, force_reload=False):
        calls.append({"op": "load", "model": c.api_model, "evict": unload_comfy_models})

    def fake_chat(messages, **kw):
        calls.append({"op": "chat", "messages": messages, "kwargs": kw})
        em.MODEL_MANAGER.last_stats = {"tok_per_s": 42.5, "completion_tokens": 18}
        return "<think>reasoning trace</think>Hello from Magnitude MoE!"

    def fake_unload():
        unloaded["count"] += 1

    monkeypatch.setattr(em.MODEL_MANAGER, "load", fake_load)
    monkeypatch.setattr(em.MODEL_MANAGER, "chat", fake_chat)
    monkeypatch.setattr(em.MODEL_MANAGER, "unload", fake_unload)

    # 1. Pure text chat + conversation persistence
    resp, think, hist_json, stats_json, vision_sess = node.run(
        vlm_config=cfg,
        user_prompt="Hi there",
        max_tokens=512,
        temperature=0.7,
        top_p=0.9,
        seed=42,
        unload_after_run=True,
        conversation_id="conv_test_1",
        reset_history=True,
    )
    assert resp == "Hello from Magnitude MoE!"
    assert think == "reasoning trace"
    assert vision_sess.model_config is cfg
    assert vision_sess.visual_parts == []
    assert vision_sess.thumbnail_uri == ""
    assert vision_sess.source_image_rgb is None
    assert vision_sess.initial_answer == "Hello from Magnitude MoE!"
    assert vision_sess.messages[-1] == {"role": "assistant", "content": "Hello from Magnitude MoE!"}
    hist = json.loads(hist_json)
    assert len(hist) == 2
    assert hist[0]["role"] == "user"
    assert hist[1]["role"] == "assistant"
    stats = json.loads(stats_json)
    assert stats["tok_per_s"] == 42.5
    assert unloaded["count"] == 1

    # 2. Second turn reuses history + attaches vision image + applies prompt_bundle
    img = np.zeros((1, 64, 64, 3), dtype=np.float32)
    bundle = {
        "system_prompt": "Bundle system prompt",
        "enable_thinking": True,
        "reasoning_effort": "high",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "presence_penalty": 1.5,
        "max_tokens": 2048,
    }
    resp2, _, hist_json2, _, vision_sess2 = node.run(
        vlm_config=cfg,
        user_prompt="Now inspect this image",
        max_tokens=512,
        temperature=0.7,
        top_p=0.9,
        seed=42,
        unload_after_run=True,
        image=img,
        prompt_bundle=bundle,
        use_bundle_sampling=True,
        conversation_id="conv_test_1",
        reset_history=False,
    )
    assert resp2 == "Hello from Magnitude MoE!"
    assert len(vision_sess2.visual_parts) == 1
    assert vision_sess2.visual_parts[0]["type"] == "image_url"
    assert vision_sess2.thumbnail_uri.startswith("data:image/jpeg;base64,")
    assert vision_sess2.source_image_rgb is not None
    assert vision_sess2.source_image_rgb.shape == (64, 64, 3)
    assert vision_sess2.temperature == 1.0
    assert vision_sess2.top_p == 0.95
    assert vision_sess2.top_k == 20
    assert vision_sess2.min_p == 0.0
    assert vision_sess2.repeat_penalty == 1.0
    assert vision_sess2.presence_penalty == 1.5
    assert vision_sess2.max_tokens == 2048
    assert vision_sess2.enable_thinking is True
    assert vision_sess2.reasoning_effort == "high"
    last_chat = [c for c in calls if c["op"] == "chat"][-1]
    assert last_chat["messages"][0]["content"] == "Bundle system prompt"
    # Previous 2 turns + new user turn -> system + 3 messages
    assert len(last_chat["messages"]) == 4
    last_user_content = last_chat["messages"][-1]["content"]
    assert isinstance(last_user_content, list)
    assert any(p.get("type") == "image_url" for p in last_user_content)
    assert last_chat["kwargs"]["enable_thinking"] is True
    assert last_chat["kwargs"]["reasoning_effort"] == "high"
    assert last_chat["kwargs"]["temperature"] == 1.0
    assert last_chat["kwargs"]["max_tokens"] == 2048
    assert len(json.loads(hist_json2)) == 4
    assert unloaded["count"] == 2

    # 3. Unload still happens in finally when chat raises
    def exploding_chat(messages, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(em.MODEL_MANAGER, "chat", exploding_chat)
    with pytest.raises(RuntimeError, match="boom"):
        node.run(
            vlm_config=cfg,
            user_prompt="trigger error",
            max_tokens=128,
            temperature=0.7,
            top_p=0.9,
            seed=0,
            unload_after_run=True,
        )
    assert unloaded["count"] == 3


def test_magnitude_nodes_registered_in_package_mappings():
    import __init__ as root_pkg

    assert "ZiggartMagnitudeMoELoader" in root_pkg.NODE_CLASS_MAPPINGS
    assert "ZiggartMagnitudeChatVision" in root_pkg.NODE_CLASS_MAPPINGS
    assert "ZiggartMagnitudeMoELoader" in root_pkg.NODE_DISPLAY_NAME_MAPPINGS
    assert "ZiggartMagnitudeChatVision" in root_pkg.NODE_DISPLAY_NAME_MAPPINGS


def test_scan_local_folder_payload_handles_valid_and_missing_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import magnitude_nodes as mn

    gguf_dir = tmp_path / "GGUF"
    sub = gguf_dir / "Qwen4-35B-A3B-UD-Q8_K_XL"
    sub.mkdir(parents=True)
    (sub / "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf").write_bytes(b"1" * 1024)
    (sub / "Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf").write_bytes(b"2" * 1024)
    (sub / "Qwen4-35B-A3B-UD-Q8_K_XL-mmproj-BF16.gguf").write_bytes(b"m" * 256)

    # Outside allowed roots -> HTTP 403
    blocked_payload, blocked_status = mn.scan_local_folder_payload(
        folder_path=str(gguf_dir), ssd_models_dir=""
    )
    assert blocked_status == 403
    assert blocked_payload["ok"] is False
    assert "blocked" in blocked_payload["error"].lower()

    monkeypatch.setenv("ZIGGART_ALLOWED_MODEL_DIRS", str(tmp_path))

    ok_payload, status_code = mn.scan_local_folder_payload(
        folder_path=str(gguf_dir), ssd_models_dir=""
    )
    assert status_code == 200
    assert ok_payload["ok"] is True
    assert ok_payload["count"] == 1
    assert ok_payload["models"][0]["model_name"] == "Qwen4-35B-A3B-UD-Q8_K_XL"
    assert ok_payload["models"][0]["has_vision"] is True

    # Fallback to ssd_models_dir when folder_path is blank
    fb_payload, fb_status = mn.scan_local_folder_payload(
        folder_path="", ssd_models_dir=str(gguf_dir)
    )
    assert fb_status == 200
    assert fb_payload["count"] == 1

    # Missing folder inside allowed root returns clean HTTP 400 payload
    err_payload, err_status = mn.scan_local_folder_payload(
        folder_path=str(tmp_path / "does_not_exist"), ssd_models_dir=""
    )
    assert err_status == 400
    assert err_payload["ok"] is False
    assert "does not exist" in err_payload["error"].lower()


def test_magnitude_loader_resolves_relative_local_gguf_subfolder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import magnitude_nodes as mn

    monkeypatch.setenv("ZIGGART_ALLOWED_MODEL_DIRS", str(tmp_path))
    ssd = tmp_path / "GGUF"
    sub = ssd / "Qwen4-35B-A3B-UD-Q8_K_XL"
    sub.mkdir(parents=True)

    loader = mn.ZiggartMagnitudeMoELoader()
    (cfg,) = loader.create_config(
        model_preset="Qwen4 35B-A3B (MoE · Vision + Chat)",
        context_size=16384,
        ssd_models_dir=str(ssd),
        local_gguf_dir="Qwen4-35B-A3B-UD-Q8_K_XL",
    )
    assert Path(cfg.magnitude_local_gguf_dir) == sub.resolve()


def test_extract_thinking_supports_mistral_think_blocks_and_extended_efforts():
    import magnitude_nodes as mn

    resp, think = mn.extract_thinking_and_response(
        "[THINK]step 1: subject.\nstep 2: light.[/THINK]\nCrisp studio portrait."
    )
    assert resp == "Crisp studio portrait."
    assert "step 1: subject." in think

    resp_unclosed, think_unclosed = mn.extract_thinking_and_response(
        "[THINK]truncated reasoning trace"
    )
    assert resp_unclosed == ""
    assert think_unclosed == "truncated reasoning trace"

    efforts = mn.ZiggartMagnitudeChatVision.INPUT_TYPES()["optional"]["reasoning_effort"][0]
    for level in ("auto", "max", "xhigh", "high", "medium", "low", "off"):
        assert level in efforts


def test_extract_thinking_supports_muse_glimmer_atem_channels():
    import magnitude_nodes as mn

    raw = (
        "<|start|>assistant to=self<|message|>Audit subject, materials, light.<|eom|>"
        "<|start|>assistant to=user<|message|>Sunlit linen dress on stone steps.<|eot|>"
    )
    resp, think = mn.extract_thinking_and_response(raw)
    assert resp == "Sunlit linen dress on stone steps."
    assert "Audit subject, materials, light." in think

    raw_tag = "<atem:call to=self>private draft</atem:call>Clean final output."
    resp2, think2 = mn.extract_thinking_and_response(raw_tag)
    assert resp2 == "Clean final output."
    assert think2 == "private draft"


def test_magnitude_chat_vision_bundle_default_user_prompt_top_k_and_effort_off(
    monkeypatch: pytest.MonkeyPatch,
):
    import embedded_model as em
    import magnitude_nodes as mn

    node = mn.ZiggartMagnitudeChatVision()
    cfg = em.ModelConfig(backend="magnitude", api_model="qwen4-35b-a3b", context_size=8192)
    seen: list[dict] = []

    monkeypatch.setattr(em.MODEL_MANAGER, "load", lambda *_a, **_kw: None)
    monkeypatch.setattr(em.MODEL_MANAGER, "unload", lambda *_a, **_kw: None)

    def fake_chat(messages, **kw):
        seen.append({"messages": messages, "kwargs": kw})
        return "ok"

    monkeypatch.setattr(em.MODEL_MANAGER, "chat", fake_chat)

    # Without prompt_bundle: top_k defaults to -1 and reasoning_effort='off' forces enable_thinking=False
    node.run(
        vlm_config=cfg,
        user_prompt="Hello",
        thinking_mode="thinking",
        reasoning_effort="off",
        unload_after_run=False,
    )
    assert seen[-1]["kwargs"]["top_k"] == -1
    assert seen[-1]["kwargs"]["enable_thinking"] is False
    assert seen[-1]["kwargs"]["reasoning_effort"] == "off"

    # With prompt_bundle and default placeholder user_prompt: bundle user_prompt is applied
    bundle = {
        "system_prompt": "Bundle sys",
        "user_prompt": "Bundle Krea2 user prompt",
        "enable_thinking": True,
        "reasoning_effort": "high",
    }
    node.run(
        vlm_config=cfg,
        user_prompt=mn._DEFAULT_USER_PROMPT,
        prompt_bundle=bundle,
        unload_after_run=False,
    )
    assert seen[-1]["messages"][0]["content"] == "Bundle sys"
    assert seen[-1]["messages"][1]["content"] == "Bundle Krea2 user prompt"


def test_magnitude_chat_vision_outputs_vision_session_and_chains_into_chat_gate(
    monkeypatch: pytest.MonkeyPatch,
):
    import threading
    import time
    import numpy as np
    import __init__ as root_pkg
    import embedded_model as em
    import magnitude_nodes as mn

    assert mn.ZiggartMagnitudeChatVision.RETURN_TYPES == (
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "ZIGGART_VISION_SESSION",
    )
    assert mn.ZiggartMagnitudeChatVision.RETURN_NAMES == (
        "response",
        "thinking",
        "history_json",
        "stats_json",
        "vision_session",
    )

    loader = mn.ZiggartMagnitudeMoELoader()
    (cfg,) = loader.create_config(
        model_preset="Qwen4 35B-A3B (MoE · Vision + Chat)",
        context_size=16384,
        unload_mode="stop_model",
    )

    events: list[str] = []
    chat_calls: list[tuple[list[dict], dict]] = []

    def fake_load(c, unload_comfy_models=True, force_reload=False):
        events.append(f"load:{c.backend}:{c.api_model}")

    def fake_chat(messages, **kw):
        chat_calls.append((messages, kw))
        return "Initial Magnitude caption."

    def fake_chat_stream(messages, **kw):
        chat_calls.append((messages, kw))
        on_token = kw.get("on_token")
        reply = "Follow-up Magnitude reply with neon sign."
        if on_token:
            on_token(reply)
        return reply

    def fake_unload():
        events.append("unload")

    monkeypatch.setattr(em.MODEL_MANAGER, "load", fake_load)
    monkeypatch.setattr(em.MODEL_MANAGER, "chat", fake_chat)
    monkeypatch.setattr(em.MODEL_MANAGER, "chat_stream", fake_chat_stream)
    monkeypatch.setattr(em.MODEL_MANAGER, "unload", fake_unload)

    # Also patch the package-imported nodes.MODEL_MANAGER used by ZiggartGGUFVisionPromptChatGate
    gate_cls = root_pkg.NODE_CLASS_MAPPINGS["ZiggartGGUFVisionPromptChatGate"]
    nodes_mod = __import__(gate_cls.__module__, fromlist=["*"])
    monkeypatch.setattr(nodes_mod.MODEL_MANAGER, "load", fake_load)
    monkeypatch.setattr(nodes_mod.MODEL_MANAGER, "chat", fake_chat)
    monkeypatch.setattr(nodes_mod.MODEL_MANAGER, "chat_stream", fake_chat_stream)
    monkeypatch.setattr(nodes_mod.MODEL_MANAGER, "unload", fake_unload)

    img = np.zeros((1, 32, 32, 3), dtype=np.float32)
    chat_node = mn.ZiggartMagnitudeChatVision()
    resp, _think, _hist, _stats, session = chat_node.run(
        vlm_config=cfg,
        user_prompt="Describe this scene",
        max_tokens=1024,
        temperature=0.8,
        top_p=0.95,
        seed=7,
        unload_after_run=False,
        image=img,
        thinking_mode="thinking",
        reasoning_effort="medium",
    )
    assert resp == "Initial Magnitude caption."
    assert "unload" not in events  # Kept warm for interactive chat gate

    gate = gate_cls()
    holder: dict = {}

    def worker():
        holder["out"] = gate.review(
            prompt_text=resp,
            pause_mode="always_pause",
            free_vram_on_continue=True,
            keep_full_history=True,
            vision_session=session,
            chat_mode="free_chat",
            unique_id="node_mag_chain",
        )

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    deadline = time.monotonic() + 3.0
    st = {}
    while time.monotonic() < deadline:
        st = nodes_mod.get_vision_chat_state("node_mag_chain")
        if st.get("status") == "waiting":
            break
        time.sleep(0.02)
    assert st["status"] == "waiting"
    assert st["can_reply"] is True
    assert st["chat_mode"] == "free_chat"
    assert st["thumbnail_uri"].startswith("data:image/jpeg;base64,")
    assert st["has_source_image"] is True

    token = st["session_token"]
    res = nodes_mod.submit_vision_chat_action(
        "node_mag_chain",
        "chat",
        {"message": "Can you describe the neon sign on the left?", "session_token": token},
    )
    assert res["ok"] is True

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        st = nodes_mod.get_vision_chat_state("node_mag_chain")
        if st.get("status") == "waiting" and st.get("turn_count", 0) >= 1:
            break
        time.sleep(0.02)
    assert st["turn_count"] == 1
    assert st["current_prompt"] == "Follow-up Magnitude reply with neon sign."
    # In free_chat, the user's message is sent naturally without prompt-rewriting wrappers
    assert chat_calls[-1][0][-1]["content"] == "Can you describe the neon sign on the left?"
    assert chat_calls[-1][1]["reasoning_effort"] == "medium"

    nodes_mod.submit_vision_chat_action("node_mag_chain", "continue", {"session_token": token})
    t.join(timeout=3.0)
    assert not t.is_alive()

    final_text, transcript, turn_count, out_sess = holder["out"]
    assert final_text == "Follow-up Magnitude reply with neon sign."
    assert turn_count == 1
    assert "CHAT" in transcript.upper()
    assert out_sess.model_config.backend == "magnitude"
    assert events.count("unload") == 1
