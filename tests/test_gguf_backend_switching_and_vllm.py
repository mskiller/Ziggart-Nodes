from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest


def _load_pkg_module(name: str):
    pkg_name = "ziggart_switch_vllm_pkg"
    root = Path(__file__).resolve().parents[1]
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(root)]
        sys.modules[pkg_name] = pkg
    full_name = f"{pkg_name}.{name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, root / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeHTTPResp:
    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __iter__(self):
        return iter(self._body.splitlines(keepends=True))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeProc:
    def __init__(self, exit_code: int | None = None):
        self._exit_code = exit_code
        self.stderr = io.BytesIO(b"")
        self.stdout = io.BytesIO(b"")
        self.terminated = False

    def poll(self):
        return self._exit_code

    def terminate(self):
        self.terminated = True
        self._exit_code = 0

    def kill(self):
        self.terminated = True
        self._exit_code = -9

    def wait(self, timeout=None):
        if self._exit_code is None:
            self._exit_code = 0
        return self._exit_code


def test_magnitude_is_loaded_get_status_and_run_chat(monkeypatch: pytest.MonkeyPatch):
    import embedded_model as em
    import magnitude_backend as mb

    mgr = em.EmbeddedModelManager()
    monkeypatch.setattr(em, "release_comfy_vram", lambda: None)
    monkeypatch.setattr(em, "release_ziggart_vram", lambda **kw: None)
    monkeypatch.setattr(em, "release_aux_vram", lambda: None)
    monkeypatch.setattr(em, "empty_accelerator_cache", lambda: None)
    monkeypatch.setattr(
        mb.MAGNITUDE_RUNTIME,
        "ensure_server_running",
        lambda **kw: "http://127.0.0.1:10100/inference/v1",
    )
    monkeypatch.setattr(
        mb.MAGNITUDE_RUNTIME,
        "ensure_model_available",
        lambda model_id, **kw: {"id": "qwen4-35b-a3b", "input_modalities": ["text", "image"]},
    )
    monkeypatch.setattr(mb.MAGNITUDE_RUNTIME, "_proc", _FakeProc(exit_code=None))

    cfg = em.ModelConfig(backend="magnitude", api_model="qwen4-35b-a3b", context_size=8192)
    mgr.load(cfg, unload_comfy_models=False)

    assert mgr.is_loaded() is True
    assert mgr._is_remote_openai_active() is False
    status = mgr.get_status()
    assert status["loaded"] is True
    assert status["server_running"] is True
    assert status["magnitude_active"] is True
    assert status["resolved_model"] == "qwen4-35b-a3b"

    # run_chat with cfg=None (used by /ziggart/v1/chat/completions model='active') works
    sse_body = (
        b'data: {"choices":[{"delta":{"reasoning_content":"step 1"}}]}\n'
        b'data: {"choices":[{"delta":{"content":"Final answer"},"finish_reason":"stop"}]}\n'
        b"data: [DONE]\n"
    )
    with mock.patch.object(em, "_urlopen_validated", return_value=_FakeHTTPResp(sse_body)):
        text, stats = mgr.run_chat(
            None,
            [{"role": "user", "content": "hi"}],
            max_tokens=128,
            temperature=0.7,
            top_p=0.9,
            top_k=20,
            seed=1,
            enable_thinking=True,
            strip_thinking=False,
        )
    assert stats["backend"] == "magnitude"
    assert "<think>step 1</think>" in text
    assert "Final answer" in text

    # If the managed Magnitude process dies unexpectedly, is_loaded() and compat check detect it
    monkeypatch.setattr(mb.MAGNITUDE_RUNTIME, "_proc", _FakeProc(exit_code=137))
    assert mgr.is_loaded() is False
    assert mgr._is_compatible_loaded_config(cfg) is False


def test_switching_from_magnitude_keep_warm_to_llama_server_evicts_vram(monkeypatch: pytest.MonkeyPatch):
    import embedded_model as em
    import magnitude_backend as mb

    mgr = em.EmbeddedModelManager()
    events: list[str] = []

    monkeypatch.setattr(em, "release_comfy_vram", lambda: None)
    monkeypatch.setattr(em, "release_ziggart_vram", lambda **kw: None)
    monkeypatch.setattr(em, "release_aux_vram", lambda: None)
    monkeypatch.setattr(em, "empty_accelerator_cache", lambda: None)
    monkeypatch.setattr(
        mb.MAGNITUDE_RUNTIME,
        "ensure_server_running",
        lambda **kw: "http://127.0.0.1:10100/inference/v1",
    )
    monkeypatch.setattr(
        mb.MAGNITUDE_RUNTIME,
        "ensure_model_available",
        lambda model_id, **kw: {"id": model_id, "input_modalities": ["text", "image"]},
    )
    monkeypatch.setattr(mb.MAGNITUDE_RUNTIME, "_proc", None)
    monkeypatch.setattr(
        mb.MAGNITUDE_RUNTIME,
        "unload",
        lambda **kw: events.append(f"mag_unload:{kw.get('unload_mode')}"),
    )

    mag_cfg = em.ModelConfig(
        backend="magnitude",
        api_model="qwen4-35b-a3b",
        magnitude_unload_mode="keep_warm",
    )
    mgr.load(mag_cfg, unload_comfy_models=False)
    assert mgr.is_loaded() is True

    # Non-forced unload respects keep_warm and preserves manager state
    mgr.unload()
    assert events == []
    assert mgr.is_loaded() is True

    # Switching to llama_server forces Magnitude eviction (overrides keep_warm -> stop_model)
    llama_cfg = em.ModelConfig(
        model_path="model.gguf",
        mmproj_path="mmproj.gguf",
        backend="llama_server",
    )
    monkeypatch.setattr(em, "read_gguf_metadata", lambda _p: {"general.architecture": "qwen35"})
    monkeypatch.setattr(mgr, "_start_llama_server", lambda cfg, arch: events.append(f"start_llama:{arch}"))

    mgr.load(llama_cfg, unload_comfy_models=False)
    assert "mag_unload:stop_model" in events
    assert "start_llama:qwen35" in events
    assert events.index("mag_unload:stop_model") < events.index("start_llama:qwen35")


def test_gguf_vision_prompt_attaches_images_with_magnitude_loader(monkeypatch: pytest.MonkeyPatch):
    em = _load_pkg_module("embedded_model")
    nodes = _load_pkg_module("nodes")

    captured: list[list[dict]] = []

    class FakeMgr:
        last_stats = {}

        def load(self, cfg, unload_comfy):
            pass

        def chat(self, messages, **kwargs):
            captured.append(messages)
            return "vivid armor portrait"

        def unload(self, **kw):
            pass

    monkeypatch.setattr(nodes, "MODEL_MANAGER", FakeMgr())
    mag_cfg = em.ModelConfig(backend="magnitude", api_model="qwen4-35b-a3b", context_size=8192)
    assert mag_cfg.uses_local_vram is True
    assert mag_cfg.requires_explicit_mmproj is False
    assert mag_cfg.is_configured is True

    img = np.zeros((1, 32, 32, 3), dtype=np.float32)
    ans, *_ = nodes.GGUFVisionPrompt().generate(
        model=nodes.NO_MODEL,
        mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
        system_prompt="Sys",
        prompt="Describe image.",
        free_vram_after=False,
        enable_thinking=False,
        image=img,
        vlm_config=mag_cfg,
    )
    assert ans == "vivid armor portrait"
    assert len(captured) == 1
    user_content = captured[0][-1]["content"]
    assert isinstance(user_content, list)
    assert any(p.get("type") == "image_url" for p in user_content)


def test_addon_has_configured_vlm_accepts_magnitude():
    em = _load_pkg_module("embedded_model")
    _load_pkg_module("nodes")
    _load_pkg_module("detailer_nodes")
    addon_nodes = _load_pkg_module("addon_nodes")

    mag_cfg = em.ModelConfig(backend="magnitude", api_model="qwen4-35b-a3b")
    empty_mag = em.ModelConfig(backend="magnitude", api_model="")
    assert addon_nodes._has_configured_vlm(mag_cfg) is True
    assert addon_nodes._has_configured_vlm(empty_mag) is False


def test_auto_backend_routes_llama_server_only_options_to_llama_server(monkeypatch: pytest.MonkeyPatch):
    import embedded_model as em

    mgr = em.EmbeddedModelManager()
    started: list[tuple[str, int]] = []
    monkeypatch.setattr(em, "release_comfy_vram", lambda: None)
    monkeypatch.setattr(em, "release_ziggart_vram", lambda **kw: None)
    monkeypatch.setattr(em, "release_aux_vram", lambda: None)
    monkeypatch.setattr(em, "empty_accelerator_cache", lambda: None)
    monkeypatch.setattr(em, "read_gguf_metadata", lambda _p: {"general.architecture": "qwen35moe"})
    monkeypatch.setattr(em, "find_llama_server_binary", lambda _p="": "C:/bin/llama-server.exe")
    monkeypatch.setattr(
        mgr,
        "_start_llama_server",
        lambda cfg, arch: started.append((arch, cfg.n_cpu_moe)),
    )

    cfg = em.ModelConfig(
        model_path="Qwen3.5-35B-A3B.gguf",
        mmproj_path="mmproj.gguf",
        backend="auto",
        n_cpu_moe=12,
    )
    mgr.load(cfg, unload_comfy_models=False)
    assert started == [("qwen35moe", 12)]


def test_llama_server_guards_image_input_without_mmproj():
    import embedded_model as em

    mgr = em.EmbeddedModelManager()
    mgr._config = em.ModelConfig(model_path="text.gguf", mmproj_path="", backend="llama_server")
    mgr._server_proc = _FakeProc(exit_code=None)
    mgr._server_base_url = "http://127.0.0.1:9999/v1"

    vision_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }
    ]
    with pytest.raises(em.EmbeddedLlamaError, match="mmproj"):
        mgr.chat(
            vision_msgs,
            max_tokens=64,
            temperature=0.2,
            top_p=0.9,
            top_k=40,
            seed=1,
            enable_thinking=False,
        )


def test_vllm_auto_model_discovery_sampling_reasoning_and_fallback(monkeypatch: pytest.MonkeyPatch):
    import embedded_model as em

    mgr = em.EmbeddedModelManager()
    sent_payloads: list[dict] = []

    def fake_urlopen(req, timeout=30.0, **_kwargs):
        url = req.full_url
        if url.endswith("/models"):
            return _FakeHTTPResp(
                json.dumps({"data": [{"id": "Qwen/Qwen3-VL-8B-Instruct"}]}).encode("utf-8")
            )
        payload = json.loads(req.data.decode("utf-8"))
        sent_payloads.append(payload)
        return _FakeHTTPResp(
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "reasoning": "Inspecting lighting and pose.",
                                "content": "Warm golden-hour portrait.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 12},
                }
            ).encode("utf-8")
        )

    monkeypatch.setenv("ZIGGART_ALLOWED_OPENAI_HOSTS", "127.0.0.1:8000")
    monkeypatch.setattr(em, "_urlopen_validated", fake_urlopen)

    cfg = em.ModelConfig(
        backend="openai_compatible",
        api_base_url="http://127.0.0.1:8000/v1",
        api_model="auto",
        context_size=16384,
    )
    mgr.load(cfg, unload_comfy_models=False)
    assert mgr.get_status()["resolved_model"] == "Qwen/Qwen3-VL-8B-Instruct"

    # Non-streaming with strip_thinking=False preserves reasoning in <think> block for thinking pin
    out_with_think = mgr.chat(
        [{"role": "user", "content": "Describe"}],
        max_tokens=256,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        seed=42,
        enable_thinking=False,
        strip_thinking=False,
        min_p=0.05,
        repeat_penalty=1.1,
        reasoning_effort="off",
    )
    assert "<think>Inspecting lighting and pose.</think>" in out_with_think
    assert "Warm golden-hour portrait." in out_with_think
    assert sent_payloads[0]["model"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert sent_payloads[0]["repetition_penalty"] == 1.1
    assert "repeat_penalty" not in sent_payloads[0]
    assert sent_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "off"}

    # Strict OpenAI server rejecting extra fields (400) falls back cleanly to base_payload
    strict_attempts: list[dict] = []

    def strict_urlopen(req, timeout=30.0, **_kwargs):
        payload = json.loads(req.data.decode("utf-8"))
        strict_attempts.append(payload)
        if "chat_template_kwargs" in payload or "repetition_penalty" in payload or "stream_options" in payload:
            raise em.urllib.error.HTTPError(
                req.full_url, 400, "Bad Request", {}, io.BytesIO(b"unknown parameter")
            )
        return _FakeHTTPResp(
            json.dumps({"choices": [{"message": {"content": "Strict API ok"}}]}).encode("utf-8")
        )

    monkeypatch.setattr(em, "_urlopen_validated", strict_urlopen)
    out_strict = mgr.chat(
        [{"role": "user", "content": "Hi"}],
        max_tokens=64,
        temperature=0.2,
        top_p=0.9,
        top_k=40,
        seed=1,
        enable_thinking=False,
        repeat_penalty=1.05,
    )
    assert out_strict == "Strict API ok"
    assert len(strict_attempts) == 3
    assert "chat_template_kwargs" not in strict_attempts[-1]
    assert "repetition_penalty" not in strict_attempts[-1]


def test_magnitude_match_served_model_avoids_wrong_quantization():
    import magnitude_backend as mb

    rt = mb.ManagedMagnitudeRuntime()
    served = [
        {"id": "local:qwen4-35b-a3b-q4_0:1111", "name": "Qwen4 35B A3B"},
        {"id": "local:qwen4-35b-a3b-q8_0:2222", "name": "Qwen4 35B A3B"},
    ]
    # Must NOT blindly pick q4_0 when user requested UD-Q8_K_XL; should return None so CLI inventory resolves exact variant
    assert rt._match_served_model("Qwen4-35B-A3B-UD-Q8_K_XL", served) is None


def test_magnitude_ensure_server_restarts_when_ssd_dir_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import magnitude_backend as mb

    exe = tmp_path / ("magnitude.exe" if os.name == "nt" else "magnitude")
    exe.write_bytes(b"fake")
    rt = mb.ManagedMagnitudeRuntime()

    procs: list[_FakeProc] = []

    def fake_popen(*a, **kw):
        p = _FakeProc(exit_code=None)
        procs.append(p)
        return p

    def fake_health(timeout=1.5):
        return any(p.poll() is None for p in procs)

    monkeypatch.setattr(rt, "probe_health", fake_health)
    monkeypatch.setattr(mb.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        mb.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
    )

    ssd1 = tmp_path / "ssd1"
    ssd2 = tmp_path / "ssd2"
    monkeypatch.setenv("ZIGGART_MAGNITUDE_PATH", str(exe))
    monkeypatch.setenv("ZIGGART_ALLOWED_MODEL_DIRS", os.pathsep.join([str(ssd1), str(ssd2)]))
    rt.ensure_server_running(binary_path=str(exe), auto_download=False, ssd_models_dir=str(ssd1))
    assert len(procs) == 1
    assert procs[0].terminated is False

    # Same SSD dir -> reuses proc 1
    rt.ensure_server_running(binary_path=str(exe), auto_download=False, ssd_models_dir=str(ssd1))
    assert len(procs) == 1

    # Different SSD dir -> stops proc 1 and spawns proc 2
    rt.ensure_server_running(binary_path=str(exe), auto_download=False, ssd_models_dir=str(ssd2))
    assert procs[0].terminated is True
    assert len(procs) == 2


def test_magnitude_chat_vision_is_changed_and_unclosed_think():
    import magnitude_nodes as mn

    assert mn.ZiggartMagnitudeChatVision.IS_CHANGED(seed=-1) != mn.ZiggartMagnitudeChatVision.IS_CHANGED(seed=-1)
    assert mn.ZiggartMagnitudeChatVision.IS_CHANGED(seed=42, conversation_id="chat1") != mn.ZiggartMagnitudeChatVision.IS_CHANGED(seed=42, conversation_id="chat1")
    assert mn.ZiggartMagnitudeChatVision.IS_CHANGED(seed=42, conversation_id="", reset_history=False) is None

    clean, thinking = mn.extract_thinking_and_response("<think>partial reasoning that hit max_tokens")
    assert thinking == "partial reasoning that hit max_tokens"
    assert clean == ""


def test_strip_thinking_tags_mistral_think_and_atem_cleanup():
    import embedded_model as em

    assert em.strip_thinking_tags("[THINK]hidden reasoning[/THINK]\nFinal Krea 2 prompt.") == "Final Krea 2 prompt."
    assert em.strip_thinking_tags("orphan prefix[/THINK]Clean output.") == "Clean output."
    assert em.strip_thinking_tags("[THINK]truncated reasoning") == "truncated reasoning"
    assert (
        em.strip_thinking_tags("<atem:call to=self>note</atem:call>Sunlit wooden table.")
        == "Sunlit wooden table."
    )
    assert (
        em.strip_thinking_tags(
            "<|start|>assistant to=self<|message|>private audit<|eom|>"
            "<|start|>assistant to=user<|message|>Final Krea 2 prompt.<|eot|>"
        )
        == "Final Krea 2 prompt."
    )
    assert (
        em.strip_thinking_tags("Visible start.<|start|>assistant to=self<|message|>truncated thought")
        == "Visible start."
    )
    assert (
        em.strip_thinking_tags(
            '<atem:function_calls><atem:invoke name="search"><atem:parameter name="q">x</atem:parameter>'
            "</atem:invoke></atem:function_calls>Warm ceramic bowl."
        )
        == "Warm ceramic bowl."
    )


def test_server_preferred_archs_include_muse_glimmer_and_nemochonk():
    import embedded_model as em

    for arch in ("muse-glimmer", "muse_glimmer", "mistral5", "nemochonk"):
        assert arch in em._SERVER_PREFERRED_ARCHS


def test_nemochonk_reasoning_payload_and_min_p_preserved_on_500_jinja_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    import embedded_model as em

    mgr = em.EmbeddedModelManager()
    cfg = em.ModelConfig(
        backend="magnitude",
        api_model="AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF:Q4_K_M",
        context_size=8192,
    )
    mgr._config = cfg
    mgr._magnitude_active = True
    mgr._magnitude_resolved_model = "AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF:Q4_K_M"
    mgr._server_base_url = "http://127.0.0.1:10100/inference/v1"
    mgr._arch = "magnitude"

    sent: list[dict] = []

    def fake_urlopen(req, timeout=30.0, **_kwargs):
        payload = json.loads(req.data.decode("utf-8"))
        sent.append(payload)
        if "chat_template_kwargs" in payload:
            raise em.urllib.error.HTTPError(
                req.full_url,
                500,
                "Internal Server Error",
                {},
                io.BytesIO(b"jinja chat_template error"),
            )
        return _FakeHTTPResp(
            b'data: {"choices": [{"delta": {"content": "NemoChonk ok"}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n'
        )

    monkeypatch.setattr(em, "_urlopen_validated", fake_urlopen)
    out = mgr.chat(
        [{"role": "user", "content": "Expand scene"}],
        max_tokens=256,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        min_p=0.005,
        seed=0,
        enable_thinking=False,
        reasoning_effort="off",
    )
    assert out == "NemoChonk ok"
    assert len(sent) == 2
    first = sent[0]
    assert "enable_thinking" not in first["chat_template_kwargs"]
    assert first["chat_template_kwargs"]["reasoning_effort"] == "low"
    assert first["reasoning_effort"] == "low"
    assert first["min_p"] == 0.005
    # Fallback stripped chat_template_kwargs but preserved min_p=0.005 and top-level reasoning_effort
    second = sent[1]
    assert "chat_template_kwargs" not in second
    assert second["reasoning_effort"] == "low"
    assert second["min_p"] == 0.005


def test_muse_glimmer_reasoning_effort_mapping():
    import embedded_model as em

    assert em._detect_reasoning_family("muse-glimmer", "Muse-Glimmer-1.5-30B-IQ3_XXS.gguf") == "muse_glimmer"
    assert em._resolve_model_reasoning_payload(True, "max", "muse_glimmer") == (
        {"reasoning_effort": "xhigh"},
        "xhigh",
    )
    assert em._resolve_model_reasoning_payload(False, "off", "muse_glimmer") == (
        {"reasoning_effort": "low"},
        "low",
    )
    assert em._resolve_model_reasoning_payload(True, "medium", "muse_glimmer") == (
        {"reasoning_effort": "medium"},
        "medium",
    )
    assert em._resolve_model_reasoning_payload(True, "xhigh", "nemochonk") == (
        {"reasoning_effort": "max"},
        "max",
    )
    assert em._resolve_model_reasoning_payload(True, "medium", "nemochonk") == (
        {"reasoning_effort": "high"},
        "high",
    )


def test_gguf_loader_draft_model_and_speculative_dflash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ZIGGART_ALLOWED_MODEL_DIRS", str(tmp_path))
    em = _load_pkg_module("embedded_model")
    nodes = _load_pkg_module("nodes")

    main_gguf = tmp_path / "Muse-Glimmer-1.5-30B-IQ3_XXS.gguf"
    draft_gguf = tmp_path / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
    main_gguf.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 16)
    draft_gguf.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 16)

    loader = nodes.ZiggartGGUFVLMLoader()

    # Conflict with speculative_mtp (even when speculative_dflash='off' if draft_model is set)
    with pytest.raises(ValueError, match="mutually exclusive"):
        loader.create_config(
            model="[None]",
            mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
            model_path_override=str(main_gguf),
            speculative_mtp=True,
            draft_model=str(draft_gguf),
            speculative_dflash="off",
        )

    # Conflict with speculative_mtp + speculative_dflash
    with pytest.raises(ValueError, match="mutually exclusive"):
        loader.create_config(
            model="[None]",
            mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
            model_path_override=str(main_gguf),
            speculative_mtp=True,
            draft_model=str(draft_gguf),
            speculative_dflash="draft-dflash2",
        )

    # Requires draft_model
    with pytest.raises(ValueError, match="requires draft_model"):
        loader.create_config(
            model="[None]",
            mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
            model_path_override=str(main_gguf),
            draft_model="",
            speculative_dflash="draft-dflash2",
        )

    # Rejects in_process_gguf
    with pytest.raises(ValueError, match="in_process_gguf"):
        loader.create_config(
            model="[None]",
            mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
            model_path_override=str(main_gguf),
            backend="in_process_gguf",
            draft_model=str(draft_gguf),
            speculative_dflash="draft-dflash2",
        )

    # Valid config
    (cfg,) = loader.create_config(
        model="[None]",
        mmproj=nodes.NO_MMPROJ_TEXT_ONLY,
        model_path_override=str(main_gguf),
        backend="auto",
        draft_model=str(draft_gguf),
        speculative_dflash="draft-dflash2",
    )
    assert Path(cfg.draft_model_path) == draft_gguf.resolve()
    assert cfg.speculative_dflash == "draft-dflash2"

    # Verify backend="auto" routes directly to _start_llama_server and passes CLI flags
    mgr = em.EmbeddedModelManager()
    routed: list[str] = []
    captured_cmd: list[str] = []

    monkeypatch.setattr(em, "find_llama_server_binary", lambda _p="": str(tmp_path / "llama-server.exe"))
    monkeypatch.setattr(em, "read_gguf_metadata", lambda _p: {"general.architecture": "qwen3"})
    monkeypatch.setattr(em, "release_comfy_vram", lambda: None)
    monkeypatch.setattr(em, "release_ziggart_vram", lambda **kw: None)
    monkeypatch.setattr(em, "release_aux_vram", lambda: None)
    monkeypatch.setattr(em, "empty_accelerator_cache", lambda: None)

    def fake_popen(cmd, **kw):
        captured_cmd.extend(cmd)
        return _FakeProc(exit_code=None)

    monkeypatch.setattr(em.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(em.urllib.request, "urlopen", lambda *a, **kw: _FakeHTTPResp(b"ok", status=200))

    orig_start = mgr._start_llama_server

    def spy_start(c, arch):
        routed.append(arch)
        return orig_start(c, arch)

    monkeypatch.setattr(mgr, "_start_llama_server", spy_start)
    mgr.load(cfg, unload_comfy_models=False)
    try:
        assert routed == ["qwen3"]
        idx_md = captured_cmd.index("--model-draft")
        assert Path(captured_cmd[idx_md + 1]) == draft_gguf.resolve()
        idx_st = captured_cmd.index("--spec-type")
        assert captured_cmd[idx_st + 1] == "draft-dflash2"
    finally:
        mgr.unload(force=True)


def test_qwen4_reasoning_effort_maps_max_and_medium():
    import embedded_model as em

    assert em._detect_reasoning_family("qwen4exp", "Qwen4-35B-A3B.gguf") == "qwen4"
    assert em._resolve_model_reasoning_payload(True, "max", "qwen4") == (
        {"enable_thinking": True, "reasoning_effort": "xhigh"},
        "",
    )
    assert em._resolve_model_reasoning_payload(True, "medium", "qwen4") == (
        {"enable_thinking": True, "reasoning_effort": "high"},
        "",
    )
    assert em._resolve_model_reasoning_payload(False, "max", "qwen4") == (
        {"enable_thinking": False, "reasoning_effort": "off"},
        "",
    )


def test_nemochonk_and_muse_glimmer_fallback_without_top_level_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch,
):
    import embedded_model as em

    for model_id, extra_kw, check_key, check_val in (
        ("local:opaque-hash", {"min_p": 0.005, "top_k": 0}, "min_p", 0.005),
        ("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M", {"top_k": 64}, "top_k", 64),
    ):
        mgr = em.EmbeddedModelManager()
        mgr._config = em.ModelConfig(
            backend="magnitude",
            api_model=(
                "AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF:Q4_K_M"
                if check_key == "min_p"
                else model_id
            ),
            context_size=8192,
        )
        mgr._magnitude_active = True
        mgr._magnitude_resolved_model = model_id
        mgr._server_base_url = "http://127.0.0.1:10100/inference/v1"
        mgr._arch = "magnitude"

        sent: list[dict] = []

        def fake_urlopen(req, timeout=30.0, **_kwargs):
            payload = json.loads(req.data.decode("utf-8"))
            sent.append(payload)
            if "reasoning_effort" in payload:
                raise em.urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    {},
                    io.BytesIO(b"unknown field reasoning_effort"),
                )
            return _FakeHTTPResp(
                b'data: {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n'
            )

        monkeypatch.setattr(em, "_urlopen_validated", fake_urlopen)
        out = mgr.chat(
            [{"role": "user", "content": "Describe"}],
            max_tokens=128,
            temperature=1.0,
            top_p=0.95,
            seed=0,
            enable_thinking=True,
            reasoning_effort="high",
            **extra_kw,
        )
        assert out == "ok"
        assert "reasoning_effort" not in sent[-1]
        assert "chat_template_kwargs" in sent[-1]
        assert sent[-1][check_key] == check_val


def test_auto_backend_does_not_double_start_llama_server_and_hints_nemochonk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import embedded_model as em

    model_file = tmp_path / "NemoChonk-Nano-95B-A7B.gguf"
    model_file.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 16)
    cfg = em.ModelConfig(model_path=str(model_file), backend="auto", context_size=8192)
    mgr = em.EmbeddedModelManager()

    monkeypatch.setattr(em, "find_llama_server_binary", lambda _p="": str(tmp_path / "llama-server.exe"))
    monkeypatch.setattr(em, "read_gguf_metadata", lambda _p: {"general.architecture": "nemochonk"})
    monkeypatch.setattr(em, "release_comfy_vram", lambda: None)
    monkeypatch.setattr(em, "release_ziggart_vram", lambda **kw: None)
    monkeypatch.setattr(em, "release_aux_vram", lambda: None)
    monkeypatch.setattr(em, "empty_accelerator_cache", lambda: None)

    calls = {"server": 0}

    def fake_popen(cmd, **kw):
        calls["server"] += 1
        proc = _FakeProc(exit_code=1)
        proc.stderr = io.BytesIO(b"error: unknown model architecture: 'nemochonk'\n")
        return proc

    fake_llama_mod = types.ModuleType("llama_cpp")
    fake_llama_mod.__version__ = "0.3.35"

    class _ExplodingLlama:
        def __init__(self, **kw):
            raise RuntimeError("unknown model architecture: nemochonk")

    fake_llama_mod.Llama = _ExplodingLlama
    monkeypatch.setattr(em.subprocess, "Popen", fake_popen)
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_llama_mod)

    with pytest.raises(em.EmbeddedLlamaError, match="b13465"):
        mgr.load(cfg, unload_comfy_models=False)
    assert calls["server"] == 1


def test_start_llama_server_rejects_invalid_dflash_and_mtp_with_draft_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import embedded_model as em

    mgr = em.EmbeddedModelManager()
    draft_gguf = tmp_path / "draft.gguf"
    draft_gguf.write_bytes(b"GGUF\x03\x00\x00\x00")
    fake_exe = tmp_path / "llama-server.exe"
    fake_exe.write_bytes(b"")
    monkeypatch.setenv("ZIGGART_LLAMA_SERVER_PATH", str(fake_exe))

    cfg_bad_dflash = em.ModelConfig(
        model_path=str(draft_gguf),
        backend="llama_server",
        llama_server_path=str(fake_exe),
        draft_model_path=str(draft_gguf),
        speculative_dflash="invalid-mode",
    )
    with pytest.raises(em.EmbeddedLlamaError, match="Invalid speculative_dflash"):
        mgr._start_llama_server(cfg_bad_dflash, "muse-glimmer")

    cfg_mtp_draft = em.ModelConfig(
        model_path=str(draft_gguf),
        backend="llama_server",
        llama_server_path=str(fake_exe),
        speculative_mtp=True,
        draft_model_path=str(draft_gguf),
        speculative_dflash="off",
    )
    with pytest.raises(em.EmbeddedLlamaError, match="cannot be combined"):
        mgr._start_llama_server(cfg_mtp_draft, "muse-glimmer")


def test_vlm_api_validates_reasoning_effort_and_forces_off():
    import asyncio
    from ziggart.api import vlm_routes

    class FakeReq:
        def __init__(self, body: dict):
            self._body = body
            self.remote = "127.0.0.1"
            self.headers = {"Host": "127.0.0.1:8188"}
            self.scheme = "http"

        async def json(self):
            return self._body

    em = vlm_routes._import_root_module("embedded_model")
    captured: dict = {}

    class FakeManager:
        def get_active_config(self):
            return em.ModelConfig(backend="llama_server", model_path="fake.gguf")

        def is_loaded(self):
            return True

        def run_chat(self, cfg, messages, **kw):
            captured.update(kw)
            return "ok", {"usage": {}, "finish_reason": "stop"}

    orig_mgr = em.MODEL_MANAGER
    em.MODEL_MANAGER = FakeManager()
    try:
        # Invalid reasoning_effort -> HTTP 400
        resp_bad = asyncio.run(
            vlm_routes.vlm_chat_completions_handler(
                FakeReq(
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "reasoning_effort": "bogus",
                    }
                )
            )
        )
        assert resp_bad.status == 400

        # reasoning_effort='off' forces enable_thinking=False
        resp_ok = asyncio.run(
            vlm_routes.vlm_chat_completions_handler(
                FakeReq(
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "enable_thinking": True,
                        "reasoning_effort": "off",
                    }
                )
            )
        )
        assert resp_ok.status == 200
        assert captured["enable_thinking"] is False
        assert captured["reasoning_effort"] == "off"
    finally:
        em.MODEL_MANAGER = orig_mgr


def test_gguf_loader_draft_model_dropdown_prioritizes_draft_files_and_validates_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    znodes = _load_pkg_module("nodes")

    draft_abs = tmp_path / "custom-dflash.gguf"
    draft_abs.write_bytes(b"GGUF\x03\x00\x00\x00")

    class FakeFolderPaths:
        def get_filename_list(self, folder: str):
            return [
                "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf",
                "Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf",
                "dflash-Muse-Glimmer-1.5-30B-SpeedD3-Compact.gguf",
                "Qwen4-00001-of-00002.gguf",
                "Qwen4-00002-of-00002.gguf",
                "draft-helper.gguf",
            ]

        def get_full_path(self, folder: str, name: str):
            if name == "dflash-Muse-Glimmer-1.5-30B-SpeedD3-Compact.gguf":
                return str(draft_abs)
            return None

    monkeypatch.setattr(znodes, "folder_paths", FakeFolderPaths())

    opt = znodes.ZiggartGGUFVLMLoader.INPUT_TYPES()["optional"]
    draft_choices, draft_meta = opt["draft_model"]
    assert isinstance(draft_choices, list)
    assert draft_meta["default"] == znodes.NO_DRAFT_MODEL
    assert draft_choices == [
        znodes.NO_DRAFT_MODEL,
        "dflash-Muse-Glimmer-1.5-30B-SpeedD3-Compact.gguf",
        "draft-helper.gguf",
        "Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf",
        "Qwen4-00001-of-00002.gguf",
    ]

    assert znodes.ZiggartGGUFVLMLoader.VALIDATE_INPUTS(draft_model="") is True
    assert znodes.ZiggartGGUFVLMLoader.VALIDATE_INPUTS(draft_model="[None]") is True
    assert (
        znodes.ZiggartGGUFVLMLoader.VALIDATE_INPUTS(
            draft_model="dflash-Muse-Glimmer-1.5-30B-SpeedD3-Compact.gguf"
        )
        is True
    )
    # Outside allowed LLM / allowed_model_dirs is rejected
    outside_res = znodes.ZiggartGGUFVLMLoader.VALIDATE_INPUTS(draft_model=str(draft_abs))
    assert isinstance(outside_res, str) and "outside allowed" in outside_res.lower()
    # Inside operator-configured allowed_model_dirs is accepted
    monkeypatch.setenv("ZIGGART_ALLOWED_MODEL_DIRS", str(tmp_path))
    assert znodes.ZiggartGGUFVLMLoader.VALIDATE_INPUTS(draft_model=str(draft_abs)) is True
    missing_res = znodes.ZiggartGGUFVLMLoader.VALIDATE_INPUTS(draft_model="missing-draft.gguf")
    assert isinstance(missing_res, str) and "not found" in missing_res.lower()


def test_start_llama_server_auto_upgrades_portable_binary_on_unknown_projector_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import embedded_model as em

    portable_dir = tmp_path / "llama.cpp"
    portable_dir.mkdir()
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    portable_exe = portable_dir / exe_name
    portable_exe.write_bytes(b"old-bin")

    model_file = tmp_path / "Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf"
    mmproj_file = tmp_path / "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf"
    model_file.write_bytes(b"GGUF\x03\x00\x00\x00")
    mmproj_file.write_bytes(b"GGUF\x03\x00\x00\x00")

    monkeypatch.setattr(em, "DEFAULT_LLAMA_SERVER_DIR", str(portable_dir))
    monkeypatch.setattr(em, "find_llama_server_binary", lambda _p="": str(portable_exe))

    upgrade_calls: list[dict] = []

    def fake_download(*, dest_dir=None, release_tag="latest", force_update=False, skip_if_same_tag=False):
        upgrade_calls.append(
            {
                "dest_dir": dest_dir,
                "release_tag": release_tag,
                "force_update": force_update,
                "skip_if_same_tag": skip_if_same_tag,
            }
        )
        (portable_dir / ".release_tag").write_text("b13950\n", encoding="utf-8")
        return str(portable_exe)

    monkeypatch.setattr(em, "download_official_llama_server", fake_download)

    popen_calls = {"count": 0}

    def fake_popen(cmd, **kw):
        popen_calls["count"] += 1
        if popen_calls["count"] == 1:
            proc = _FakeProc(exit_code=1)
            proc.stderr = io.BytesIO(
                b"mtmd_init_from_file: error: load_hparams: unknown projector type: muse-glimmer-1.5\n"
            )
            return proc
        return _FakeProc(exit_code=None)

    class _FakeHealthResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(em.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(em.urllib.request, "urlopen", lambda req, timeout=1.5: _FakeHealthResp())

    mgr = em.EmbeddedModelManager()
    cfg = em.ModelConfig(
        model_path=str(model_file),
        mmproj_path=str(mmproj_file),
        backend="llama_server",
        auto_download_llama_server=True,
    )
    mgr._start_llama_server(cfg, "muse-glimmer")
    try:
        assert popen_calls["count"] == 2
        assert len(upgrade_calls) == 1
        assert upgrade_calls[0]["force_update"] is True
        assert upgrade_calls[0]["skip_if_same_tag"] is True
    finally:
        mgr._stop_server_process()

    # When auto_download_llama_server=False, no upgrade is attempted and PR #35153 hint is raised
    popen_calls["count"] = 0
    upgrade_calls.clear()
    mgr_no_dl = em.EmbeddedModelManager()
    cfg_no_dl = em.ModelConfig(
        model_path=str(model_file),
        mmproj_path=str(mmproj_file),
        backend="llama_server",
        auto_download_llama_server=False,
    )
    with pytest.raises(em.EmbeddedLlamaError, match="PR #35153"):
        mgr_no_dl._start_llama_server(cfg_no_dl, "muse-glimmer")
    assert len(upgrade_calls) == 0


def test_download_official_llama_server_force_update_overwrites_nested_binary_and_skips_same_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import zipfile
    import embedded_model as em

    dest_dir = tmp_path / "llama.cpp"
    dest_dir.mkdir()
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    old_exe = dest_dir / exe_name
    old_exe.write_bytes(b"OLD_BUILD_12774")

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr(f"build/bin/{exe_name}", b"NEW_BUILD_PR35153")
        zf.writestr("build/bin/mtmd.dll", b"NEW_MTMD")
    zip_bytes = zip_buf.getvalue()

    asset_name = (
        "llama-b13950-bin-win-cuda-12.4-x64.zip"
        if os.name == "nt"
        else "llama-b13950-bin-ubuntu-x64.zip"
    )
    release_payload = json.dumps(
        [
            {
                "tag_name": "b13950",
                "draft": False,
                "assets": [
                    {
                        "name": asset_name,
                        "browser_download_url": f"https://github.com/ggml-org/llama.cpp/releases/download/b13950/{asset_name}",
                    }
                ],
            }
        ]
    ).encode("utf-8")

    url_calls: list[str] = []

    class _FakeResp:
        def __init__(self, data: bytes):
            self._buf = io.BytesIO(data)

        def read(self, n: int = -1):
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=30):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        url_calls.append(url)
        if "api.github.com" in url:
            return _FakeResp(release_payload)
        return _FakeResp(zip_bytes)

    monkeypatch.setattr(em.urllib.request, "urlopen", fake_urlopen)

    out_exe = em.download_official_llama_server(
        dest_dir=str(dest_dir),
        release_tag="latest",
        force_update=True,
    )
    assert Path(out_exe).resolve() == old_exe.resolve()
    assert old_exe.read_bytes() == b"NEW_BUILD_PR35153"
    assert (dest_dir / "mtmd.dll").read_bytes() == b"NEW_MTMD"
    assert (dest_dir / ".release_tag").read_text(encoding="utf-8").strip() == "b13950"
    assert len(url_calls) == 2

    # Second call with skip_if_same_tag=True queries API only and skips asset download
    url_calls.clear()
    out_exe_2 = em.download_official_llama_server(
        dest_dir=str(dest_dir),
        release_tag="latest",
        force_update=True,
        skip_if_same_tag=True,
    )
    assert Path(out_exe_2).resolve() == old_exe.resolve()
    assert len(url_calls) == 1
    assert "api.github.com" in url_calls[0]


def test_reasoning_only_exhausted_max_tokens_never_leaks_into_response(monkeypatch: pytest.MonkeyPatch):
    import embedded_model as em
    import magnitude_nodes as mn

    mgr = em.EmbeddedModelManager()
    mgr._server_proc = _FakeProc(exit_code=None)
    mgr._server_base_url = "http://127.0.0.1:10100/v1"
    mgr._config = em.ModelConfig(backend="llama_server", model_path="Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf")
    mgr._arch = "muse-glimmer"

    # Server returned only reasoning_content (model exhausted max_tokens inside to=self channel)
    sse_reasoning_only = (
        b'data: {"choices":[{"delta":{"reasoning_content":"Let me inspect the subject step by step..."}}]}\n'
        b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n'
        b"data: [DONE]\n"
    )
    with mock.patch.object(em, "_urlopen_validated", return_value=_FakeHTTPResp(sse_reasoning_only)):
        raw_preserve = mgr._chat_openai_compatible(
            [{"role": "user", "content": "Describe"}],
            max_tokens=1024,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
            seed=1,
            enable_thinking=True,
            stream=True,
            preserve_reasoning=True,
        )
    assert raw_preserve.startswith("<think>") and raw_preserve.endswith("</think>")
    resp, think = mn.extract_thinking_and_response(raw_preserve)
    assert resp == ""
    assert "Let me inspect the subject" in think

    with mock.patch.object(em, "_urlopen_validated", return_value=_FakeHTTPResp(sse_reasoning_only)):
        raw_stripped = mgr._chat_openai_compatible(
            [{"role": "user", "content": "Describe"}],
            max_tokens=1024,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
            seed=1,
            enable_thinking=True,
            stream=True,
            preserve_reasoning=False,
        )
    assert raw_stripped == ""

    # Single SSE chunk containing BOTH reasoning_content and content preserves both
    sse_combined_chunk = (
        b'data: {"choices":[{"delta":{"reasoning_content":"quick check","content":"Sunlit brick alley."},"finish_reason":"stop"}]}\n'
        b"data: [DONE]\n"
    )
    with mock.patch.object(em, "_urlopen_validated", return_value=_FakeHTTPResp(sse_combined_chunk)):
        raw_both = mgr._chat_openai_compatible(
            [{"role": "user", "content": "Describe"}],
            max_tokens=1024,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
            seed=1,
            enable_thinking=True,
            stream=True,
            preserve_reasoning=True,
        )
    resp_b, think_b = mn.extract_thinking_and_response(raw_both)
    assert resp_b == "Sunlit brick alley."
    assert think_b == "quick check"

    # Plain-text ATEM and Harmony channel stripping
    assert (
        em.strip_thinking_tags("assistant to=self\nprivate notes\nassistant to=user\nWarm copper kettle.")
        == "Warm copper kettle."
    )
    assert (
        em.strip_thinking_tags(
            "<|channel|>analysis<|message|>check lighting<|end|><|channel|>final<|message|>Golden hour coast."
        )
        == "Golden hour coast."
    )
