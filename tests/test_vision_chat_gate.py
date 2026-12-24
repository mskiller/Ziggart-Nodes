import importlib.util
import sys
import threading
import time
import types
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "ziggart_vision_chat_test"


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(f"{PACKAGE}.{name}", ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package
embedded_model = load_module("embedded_model", "embedded_model.py")
nodes = load_module("nodes", "nodes.py")


class FakeModelManager:
    def __init__(self, responses=None, fail_once=False):
        self.responses = list(responses or [])
        self.fail_once = fail_once
        self.calls = []
        self.load_calls = 0
        self.unload_calls = 0

    def load(self, config, unload_comfy_models):
        self.load_calls += 1
        self.last_config = config
        self.last_unload_before = unload_comfy_models

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if self.fail_once:
            self.fail_once = False
            raise embedded_model.EmbeddedLlamaError("simulated inference error")
        if self.responses:
            return self.responses.pop(0)
        return "updated prompt"

    def unload(self):
        self.unload_calls += 1


def make_test_session(initial_answer="A woman standing in a rainy alley."):
    cfg = embedded_model.ModelConfig(
        model_path="model.gguf",
        mmproj_path="mmproj.gguf",
        context_size=8192,
        gpu_layers=-1,
        threads=4,
        flash_attention=True,
        mmproj_on_gpu=True,
    )
    img_part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    return nodes.VisionChatSession(
        model_config=cfg,
        unload_comfy_models_before=True,
        system_prompt="You are an expert prompt writer.",
        initial_prompt="Describe the image.",
        initial_answer=initial_answer,
        visual_parts=[img_part],
        messages=[
            {"role": "system", "content": "You are an expert prompt writer."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe the image.\n\nMain image:"},
                    img_part,
                ],
            },
            {"role": "assistant", "content": initial_answer},
        ],
        thumbnail_uri="data:image/jpeg;base64,BBBB",
        max_tokens=512,
        temperature=0.25,
        top_p=0.9,
        top_k=40,
        seed=42,
        enable_thinking=False,
    )


def wait_for_status(node_id, target_status, timeout=3.0, min_turns=None):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = nodes.get_vision_chat_state(node_id)
        if st.get("status") == target_status:
            if min_turns is None or st.get("turn_count", 0) >= min_turns:
                return st
        time.sleep(0.02)
    raise AssertionError(
        f"Timed out waiting for node {node_id} status={target_status} (last={nodes.get_vision_chat_state(node_id)})"
    )


class VisionPromptChatGateTests(unittest.TestCase):
    def setUp(self):
        self.original_manager = nodes.MODEL_MANAGER
        with nodes._VISION_CHAT_LOCK:
            nodes._VISION_CHAT_SESSIONS.clear()
            nodes._LAST_VISION_CHAT_STATES.clear()

    def tearDown(self):
        nodes.MODEL_MANAGER = self.original_manager
        with nodes._VISION_CHAT_LOCK:
            nodes._VISION_CHAT_SESSIONS.clear()
            nodes._LAST_VISION_CHAT_STATES.clear()

    def test_bypass_passthrough_returns_immediately_and_unloads_vram(self):
        fake = FakeModelManager()
        nodes.MODEL_MANAGER = fake
        session = make_test_session("Initial prompt")

        gate = nodes.ZiggartGGUFVisionPromptChatGate()
        final_prompt, transcript, turn_count, out_session = gate.review(
            prompt_text="Initial prompt",
            pause_mode="bypass_passthrough",
            free_vram_on_continue=True,
            vision_session=session,
            unique_id="node_bypass",
        )

        self.assertEqual(final_prompt, "Initial prompt")
        self.assertIn("Initial prompt", transcript)
        self.assertEqual(turn_count, 0)
        self.assertIsInstance(out_session, nodes.VisionChatSession)
        self.assertEqual(fake.unload_calls, 1)
        self.assertEqual(nodes.get_vision_chat_state("node_bypass")["status"], "approved")

    def test_interactive_discuss_refine_manual_edit_undo_and_continue(self):
        fake = FakeModelManager(
            responses=[
                "Yes, there is a glowing red neon sign on the left brick wall.",
                "A woman standing in a rainy neon-lit alley with a glowing red neon sign on the left brick wall and silver rings on her fingers.",
            ]
        )
        nodes.MODEL_MANAGER = fake
        session = make_test_session("A woman standing in a rainy alley.")
        gate = nodes.ZiggartGGUFVisionPromptChatGate()

        result_holder = {}
        error_holder = {}

        def worker():
            try:
                result_holder["out"] = gate.review(
                    prompt_text="A woman standing in a rainy alley.",
                    pause_mode="always_pause",
                    free_vram_on_continue=True,
                    keep_full_history=True,
                    vision_session=session,
                    unique_id="node_chat_1",
                )
            except Exception as exc:
                error_holder["err"] = exc

        t = threading.Thread(target=worker, daemon=True)
        t.start()

        # Wait for initial pause
        st = wait_for_status("node_chat_1", "waiting")
        token = st["session_token"]
        self.assertTrue(st["can_reply"])
        self.assertEqual(st["active_version"], 1)
        self.assertEqual(st["thumbnail_uri"], "data:image/jpeg;base64,BBBB")

        # 1. Ask / Discuss (should NOT overwrite current_prompt)
        res = nodes.submit_vision_chat_action(
            "node_chat_1",
            "discuss",
            {"message": "Do you see a red neon sign on the left?", "session_token": token},
        )
        self.assertTrue(res["ok"])
        st = wait_for_status("node_chat_1", "waiting", min_turns=1)
        self.assertEqual(st["current_prompt"], "A woman standing in a rainy alley.")
        self.assertEqual(st["version_count"], 1)
        self.assertEqual(st["turn_count"], 1)

        # 2. Refine Prompt (should update current_prompt to v2 and inherit discussion context)
        res = nodes.submit_vision_chat_action(
            "node_chat_1",
            "refine",
            {"message": "Include that red neon sign and mention her silver rings.", "session_token": token},
        )
        self.assertTrue(res["ok"])
        st = wait_for_status("node_chat_1", "waiting", min_turns=2)
        self.assertIn("silver rings", st["current_prompt"])
        self.assertEqual(st["version_count"], 2)
        self.assertEqual(st["active_version"], 2)
        self.assertTrue(st["can_undo"])
        # Verify full history carried the discuss turn into the refine call
        self.assertGreaterEqual(len(fake.calls[1][0]), 6)

        # 3. Manual edit -> v3
        res = nodes.submit_vision_chat_action(
            "node_chat_1",
            "update_prompt",
            {"prompt": "Manual experimental rewrite", "session_token": token},
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["state"]["active_version"], 3)
        self.assertEqual(res["state"]["current_prompt"], "Manual experimental rewrite")

        # 4. Undo -> back to v2
        res = nodes.submit_vision_chat_action("node_chat_1", "undo", {"session_token": token})
        self.assertTrue(res["ok"])
        self.assertEqual(res["state"]["active_version"], 2)
        self.assertIn("silver rings", res["state"]["current_prompt"])

        # 5. Restore v1, then back to v2
        res = nodes.submit_vision_chat_action(
            "node_chat_1", "restore_version", {"version_index": 0, "session_token": token}
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["state"]["current_prompt"], "A woman standing in a rainy alley.")
        res = nodes.submit_vision_chat_action(
            "node_chat_1", "restore_version", {"version_index": 1, "session_token": token}
        )
        self.assertTrue(res["ok"])

        # 6. Continue with a tiny final manual tweak
        final_tweaked = res["state"]["current_prompt"] + ", cinematic 35mm photography"
        res = nodes.submit_vision_chat_action(
            "node_chat_1",
            "continue",
            {"prompt": final_tweaked, "session_token": token},
        )
        self.assertTrue(res["ok"])

        t.join(timeout=3.0)
        self.assertFalse(t.is_alive())
        self.assertNotIn("err", error_holder)

        final_prompt, transcript, turn_count, out_session = result_holder["out"]
        self.assertEqual(final_prompt, final_tweaked)
        self.assertEqual(turn_count, 2)
        self.assertIn("DISCUSS", transcript.upper())
        self.assertIn("REFINE", transcript.upper())
        self.assertIsInstance(out_session, nodes.VisionChatSession)
        self.assertEqual(fake.unload_calls, 1)
        self.assertNotIn("node_chat_1", nodes._VISION_CHAT_SESSIONS)
        self.assertEqual(nodes.get_vision_chat_state("node_chat_1")["status"], "approved")

    def test_cancel_aborts_cleanly_and_unloads_vram(self):
        fake = FakeModelManager()
        nodes.MODEL_MANAGER = fake
        session = make_test_session("Initial prompt")
        gate = nodes.ZiggartGGUFVisionPromptChatGate()
        error_holder = {}

        def worker():
            try:
                gate.review(
                    prompt_text="Initial prompt",
                    pause_mode="always_pause",
                    free_vram_on_continue=True,
                    vision_session=session,
                    unique_id="node_cancel",
                )
            except Exception as exc:
                error_holder["err"] = exc

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        st = wait_for_status("node_cancel", "waiting")

        res = nodes.submit_vision_chat_action("node_cancel", "cancel", {"session_token": st["session_token"]})
        self.assertTrue(res["ok"])
        t.join(timeout=3.0)
        self.assertFalse(t.is_alive())
        self.assertIn("err", error_holder)
        self.assertIn("cancelled", str(error_holder["err"]).lower())
        self.assertEqual(fake.unload_calls, 1)
        self.assertEqual(nodes.get_vision_chat_state("node_cancel")["status"], "cancelled")

    def test_stateless_mode_and_fallback_image_with_vlm_config(self):
        fake = FakeModelManager(responses=["Refined with fallback image"])
        nodes.MODEL_MANAGER = fake
        cfg = embedded_model.ModelConfig(
            model_path="model.gguf",
            mmproj_path="mmproj.gguf",
            context_size=8192,
            gpu_layers=-1,
            threads=4,
            flash_attention=True,
            mmproj_on_gpu=True,
        )
        img = np.zeros((1, 8, 8, 3), dtype=np.float32)
        gate = nodes.ZiggartGGUFVisionPromptChatGate()
        result_holder = {}

        def worker():
            result_holder["out"] = gate.review(
                prompt_text="Draft prompt",
                pause_mode="always_pause",
                free_vram_on_continue=False,
                keep_full_history=False,
                image=img,
                vlm_config=cfg,
                unique_id="node_fallback",
            )

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        st = wait_for_status("node_fallback", "waiting")
        token = st["session_token"]

        nodes.submit_vision_chat_action(
            "node_fallback", "refine", {"message": "Make it brighter", "session_token": token}
        )
        wait_for_status("node_fallback", "waiting", min_turns=1)
        nodes.submit_vision_chat_action("node_fallback", "continue", {"session_token": token})
        t.join(timeout=3.0)

        # In stateless mode, the single user message should include the fresh image_url part
        sent_messages = fake.calls[0][0]
        self.assertEqual(len(sent_messages), 2)  # system + user(text + image)
        self.assertTrue(any(p.get("type") == "image_url" for p in sent_messages[1]["content"]))
        self.assertEqual(result_holder["out"][0], "Refined with fallback image")
        self.assertEqual(fake.unload_calls, 0)

    def test_vlm_error_recovers_to_waiting_and_manual_only_mode_blocks_reply(self):
        fake = FakeModelManager(responses=[], fail_once=True)
        nodes.MODEL_MANAGER = fake
        session = make_test_session("Safe prompt")
        gate = nodes.ZiggartGGUFVisionPromptChatGate()
        result_holder = {}

        def worker():
            result_holder["out"] = gate.review(
                prompt_text="Safe prompt",
                pause_mode="always_pause",
                free_vram_on_continue=True,
                vision_session=session,
                unique_id="node_err",
            )

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        st = wait_for_status("node_err", "waiting")
        token = st["session_token"]

        nodes.submit_vision_chat_action("node_err", "refine", {"message": "Add rain", "session_token": token})
        # Wait until error is logged and status returns to waiting
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            st = nodes.get_vision_chat_state("node_err")
            if st["status"] == "waiting" and st["error"]:
                break
            time.sleep(0.02)
        st = nodes.get_vision_chat_state("node_err")
        self.assertIn("simulated inference error", st["error"])
        self.assertEqual(st["current_prompt"], "Safe prompt")

        nodes.submit_vision_chat_action("node_err", "continue", {"session_token": token})
        t.join(timeout=3.0)
        self.assertEqual(result_holder["out"][0], "Safe prompt")

        # Manual-only mode (no vision_session, no model)
        manual_holder = {}

        def manual_worker():
            manual_holder["out"] = gate.review(
                prompt_text="Manual only",
                pause_mode="always_pause",
                unique_id="node_manual",
            )

        t2 = threading.Thread(target=manual_worker, daemon=True)
        t2.start()
        st2 = wait_for_status("node_manual", "waiting")
        token2 = st2["session_token"]
        self.assertFalse(st2["can_reply"])
        res_bad = nodes.submit_vision_chat_action(
            "node_manual", "refine", {"message": "Try reply", "session_token": token2}
        )
        self.assertFalse(res_bad["ok"])
        nodes.submit_vision_chat_action(
            "node_manual", "continue", {"prompt": "Edited manually", "session_token": token2}
        )
        t2.join(timeout=3.0)
        self.assertEqual(manual_holder["out"][0], "Edited manually")

    def test_chat_gate_inherits_and_forwards_session_penalties(self):
        fake = FakeModelManager(responses=["refined with penalties"])
        nodes.MODEL_MANAGER = fake
        base = make_test_session("Initial")
        sess = nodes.VisionChatSession(
            **{
                **base.__dict__,
                "min_p": 0.0,
                "repeat_penalty": 1.1,
                "presence_penalty": 1.5,
            }
        )
        gate = nodes.ZiggartGGUFVisionPromptChatGate()
        result_holder = {}

        def worker():
            result_holder["out"] = gate.review(
                prompt_text="Initial",
                pause_mode="always_pause",
                free_vram_on_continue=False,
                vision_session=sess,
                unique_id="node_penalties",
            )

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        st = wait_for_status("node_penalties", "waiting")
        token = st["session_token"]
        nodes.submit_vision_chat_action(
            "node_penalties", "refine", {"message": "Keep materials", "session_token": token}
        )
        wait_for_status("node_penalties", "waiting", min_turns=1)
        nodes.submit_vision_chat_action("node_penalties", "continue", {"session_token": token})
        t.join(timeout=3.0)

        self.assertEqual(len(fake.calls), 1)
        _, call_kw = fake.calls[0]
        self.assertEqual(call_kw["min_p"], 0.0)
        self.assertEqual(call_kw["repeat_penalty"], 1.1)
        self.assertEqual(call_kw["presence_penalty"], 1.5)
        out_sess = result_holder["out"][3]
        self.assertEqual(out_sess.min_p, 0.0)
        self.assertEqual(out_sess.repeat_penalty, 1.1)
        self.assertEqual(out_sess.presence_penalty, 1.5)

    def test_state_rev_monotonic_and_idle_fallback_fields(self):
        # Idle fallback must include has_source_image: False and state_rev: 0
        idle_state = nodes.get_vision_chat_state("nonexistent_idle_node")
        self.assertIn("has_source_image", idle_state)
        self.assertFalse(idle_state["has_source_image"])
        self.assertEqual(idle_state.get("state_rev"), 0)

        # VisionChatSession dataclass includes state_rev: int = 0
        sess = make_test_session("Initial")
        self.assertEqual(sess.state_rev, 0)

        # Active session monotonically increments state_rev on every mutation
        fake = FakeModelManager(responses=["Answer 1", "Refined 1"])
        nodes.MODEL_MANAGER = fake
        gate = nodes.ZiggartGGUFVisionPromptChatGate()
        holder = {}

        def worker():
            holder["out"] = gate.review(
                prompt_text="Initial",
                pause_mode="always_pause",
                free_vram_on_continue=False,
                vision_session=sess,
                unique_id="node_rev_test",
            )

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        st0 = wait_for_status("node_rev_test", "waiting")
        token = st0["session_token"]
        revs = [st0["state_rev"]]

        nodes.submit_vision_chat_action(
            "node_rev_test", "discuss", {"message": "Q1", "session_token": token}
        )
        st1 = wait_for_status("node_rev_test", "waiting", min_turns=1)
        revs.append(st1["state_rev"])

        res_edit = nodes.submit_vision_chat_action(
            "node_rev_test", "update_prompt", {"prompt": "Edited v2", "session_token": token}
        )
        revs.append(res_edit["state"]["state_rev"])

        res_undo = nodes.submit_vision_chat_action(
            "node_rev_test", "undo", {"session_token": token}
        )
        revs.append(res_undo["state"]["state_rev"])

        res_reset = nodes.submit_vision_chat_action(
            "node_rev_test", "reset_context", {"session_token": token}
        )
        revs.append(res_reset["state"]["state_rev"])

        nodes.submit_vision_chat_action(
            "node_rev_test", "continue", {"session_token": token}
        )
        t.join(timeout=3.0)
        st_final = nodes.get_vision_chat_state("node_rev_test")
        revs.append(st_final["state_rev"])

        for a, b in zip(revs, revs[1:]):
            self.assertGreater(b, a, f"Expected strictly increasing state_rev sequence, got {revs}")

    def test_chat_mode_input_appended_last_for_workflow_compat(self):
        opt = nodes.ZiggartGGUFVisionPromptChatGate.INPUT_TYPES()["optional"]
        keys = list(opt.keys())
        self.assertEqual(keys[-1], "chat_mode")
        self.assertEqual(opt["chat_mode"][0], ["prompt_review", "free_chat"])
        self.assertEqual(opt["chat_mode"][1]["default"], "prompt_review")

    def test_free_chat_mode_natural_messages_and_side_question(self):
        fake = FakeModelManager(
            responses=[
                "Sure! In cyberpunk lighting, cyan rim lights contrast nicely with warm sodium lamps.",
                "Sodium lamps typically sit around 2200K.",
            ]
        )
        nodes.MODEL_MANAGER = fake
        cfg = embedded_model.ModelConfig(
            backend="magnitude",
            api_model="qwen4-35b-a3b",
            context_size=16384,
            magnitude_unload_mode="stop_model",
        )
        text_session = nodes.VisionChatSession(
            model_config=cfg,
            unload_comfy_models_before=True,
            system_prompt="You are a helpful lighting advisor.",
            initial_prompt="Suggest a moody lighting scheme.",
            initial_answer="Try backlit rain with cyan and amber accents.",
            visual_parts=[],
            messages=[
                {"role": "system", "content": "You are a helpful lighting advisor."},
                {"role": "user", "content": "Suggest a moody lighting scheme."},
                {"role": "assistant", "content": "Try backlit rain with cyan and amber accents."},
            ],
            thumbnail_uri="",
            max_tokens=512,
            temperature=0.7,
            top_p=0.95,
            top_k=-1,
            seed=12,
            enable_thinking=False,
        )
        gate = nodes.ZiggartGGUFVisionPromptChatGate()
        holder = {}

        def worker():
            holder["out"] = gate.review(
                prompt_text="Try backlit rain with cyan and amber accents.",
                pause_mode="always_pause",
                free_vram_on_continue=True,
                keep_full_history=True,
                vision_session=text_session,
                chat_mode="free_chat",
                unique_id="node_free_chat",
            )

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        st = wait_for_status("node_free_chat", "waiting")
        token = st["session_token"]
        self.assertEqual(st["chat_mode"], "free_chat")
        self.assertTrue(st["can_reply"])

        # 1. Primary Send ('chat' alias -> updates active output & records v2)
        res1 = nodes.submit_vision_chat_action(
            "node_free_chat",
            "chat",
            {"message": "Tell me more about cyan and warm contrast.", "session_token": token},
        )
        self.assertTrue(res1["ok"])
        st = wait_for_status("node_free_chat", "waiting", min_turns=1)
        self.assertEqual(st["version_count"], 2)
        self.assertIn("sodium lamps", st["current_prompt"])
        # Exact user message sent directly (no prompt-rewriting boilerplate)
        self.assertEqual(fake.calls[0][0][-1]["content"], "Tell me more about cyan and warm contrast.")

        # 2. Side Question ('discuss' -> natural message, does NOT overwrite current_prompt)
        res2 = nodes.submit_vision_chat_action(
            "node_free_chat",
            "discuss",
            {"message": "What Kelvin are sodium lamps?", "session_token": token},
        )
        self.assertTrue(res2["ok"])
        st = wait_for_status("node_free_chat", "waiting", min_turns=2)
        self.assertEqual(st["version_count"], 2)
        self.assertIn("sodium lamps", st["current_prompt"])
        self.assertEqual(fake.calls[1][0][-1]["content"], "What Kelvin are sodium lamps?")

        nodes.submit_vision_chat_action("node_free_chat", "continue", {"session_token": token})
        t.join(timeout=3.0)
        self.assertFalse(t.is_alive())
        final_out, transcript, turns, out_sess = holder["out"]
        self.assertIn("sodium lamps", final_out)
        self.assertEqual(turns, 2)
        self.assertEqual(fake.unload_calls, 1)
        self.assertEqual(out_sess.model_config.backend, "magnitude")

    def test_text_only_prompt_review_omits_image_wording(self):
        fake = FakeModelManager(responses=["Updated text-only prompt.", "Yes, the tone is noir."])
        nodes.MODEL_MANAGER = fake
        cfg = embedded_model.ModelConfig(
            backend="magnitude",
            api_model="deepseek-v4.1-flash",
            context_size=8192,
        )
        text_only_sess = nodes.VisionChatSession(
            model_config=cfg,
            system_prompt="You are an expert prompt writer.",
            initial_prompt="Write a noir scene.",
            initial_answer="A rainy alley at midnight.",
            visual_parts=[],
            messages=[
                {"role": "system", "content": "You are an expert prompt writer."},
                {"role": "user", "content": "Write a noir scene."},
                {"role": "assistant", "content": "A rainy alley at midnight."},
            ],
        )
        gate = nodes.ZiggartGGUFVisionPromptChatGate()
        holder = {}

        def worker():
            holder["out"] = gate.review(
                prompt_text="A rainy alley at midnight.",
                pause_mode="always_pause",
                free_vram_on_continue=False,
                vision_session=text_only_sess,
                chat_mode="prompt_review",
                unique_id="node_text_review",
            )

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        st = wait_for_status("node_text_review", "waiting")
        token = st["session_token"]

        nodes.submit_vision_chat_action(
            "node_text_review", "refine", {"message": "Add fog", "session_token": token}
        )
        wait_for_status("node_text_review", "waiting", min_turns=1)
        nodes.submit_vision_chat_action(
            "node_text_review", "discuss", {"message": "Is the tone noir?", "session_token": token}
        )
        wait_for_status("node_text_review", "waiting", min_turns=2)
        nodes.submit_vision_chat_action("node_text_review", "continue", {"session_token": token})
        t.join(timeout=3.0)

        self.assertNotIn("image(s)", fake.calls[0][0][-1]["content"].lower())
        self.assertNotIn("image(s)", fake.calls[1][0][-1]["content"].lower())


if __name__ == "__main__":
    unittest.main()
