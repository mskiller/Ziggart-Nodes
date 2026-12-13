from __future__ import annotations

import json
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
