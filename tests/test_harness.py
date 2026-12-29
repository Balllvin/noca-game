"""CPU-only unit tests for harness/ and adapters/registry.py."""

from __future__ import annotations

import base64
from dataclasses import replace
from pathlib import Path
import sys
import tempfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.registry import get_default_registry
from harness.adapter_runtime import (
    AdapterRegistry,
    AdapterSpec,
    estimate_latency_budget,
    file_sha256,
)
from harness.env_base import (
    GameEnv,
    GameObs,
    ReplayRecord,
    ReplayRecorder,
    Split,
    StepResult,
    assert_no_split_overlap,
    derive_episode_seed,
    replay_episode,
    validate_reward_breakdown,
)
from harness.gemma4_format import (
    GEMMA4_BOI_TOKEN_ID,
    GEMMA4_EOI_TOKEN_ID,
    GEMMA4_IMAGE_TOKEN_ID,
    ObservableOnlyError,
    assert_natural_thinking_policy,
    build_game_turn_messages,
    build_supervised_loss_mask,
    detect_repetition_loop,
    format_gemma4_messages,
    format_gemma4_tool_call,
    format_gemma4_tool_declaration,
    lint_observable_only,
    parse_gemma4_response,
)
from harness.live_runner import OpenAIGameClient, run_episode
from harness.protocol import (
    GAME_CONTROL_TOOL_SCHEMA,
    InputState,
    KeyState,
    MouseButton,
    MouseMoveAbs,
    MouseMoveRel,
    ProtocolValidationError,
    action_seq_batch,
    canonicalize_key,
    single_tick_batch,
    tool_schema_sha256,
    validate_game_control_args,
)

# Valid 1x1 RGB PNG bytes for lightweight CPU tests.
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


class _DummyTokenizer:
    """Deterministic sub-string tokenizer covering Gemma-4 control tokens."""

    SPECIALS = (
        "<|turn>model\n",
        "<|turn>user\n",
        "<|turn>system\n",
        "<turn|>",
        "<|tool_response>",
        "<tool_response|>",
        "<|channel>thought",
        "<channel|>",
        "<|tool_call>",
        "<tool_call|>",
        "<|image|>",
    )

    def __init__(self) -> None:
        self._id_map: dict[str, int] = {
            "<|image|>": GEMMA4_IMAGE_TOKEN_ID,
        }
        next_id = 100
        for tok in self.SPECIALS:
            if tok not in self._id_map:
                self._id_map[tok] = next_id
                next_id += 1
        self._rev: dict[int, str] = {v: k for k, v in self._id_map.items()}
        self._next = 500

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(text):
            matched = None
            for sp in self.SPECIALS:
                if text.startswith(sp, i):
                    matched = sp
                    break
            if matched is not None:
                out.append(self._id_map[matched])
                i += len(matched)
            else:
                ch = text[i]
                if ch not in self._id_map:
                    self._id_map[ch] = self._next
                    self._rev[self._next] = ch
                    self._next += 1
                out.append(self._id_map[ch])
                i += 1
        return out

    def token_id(self, tok: str) -> int:
        return self._id_map[tok]


class _DummyGameEnv(GameEnv):
    game_id = "dummy"
    default_width = 640
    default_height = 480
    tick_hz = 60
    vision_tier = 560

    def __init__(self) -> None:
        self._state_id = "s0"
        self._step = 0
        self._seed = 0
        self._split: Split = "train"
        self._input = InputState()

    def _obs(self) -> GameObs:
        return GameObs(
            rgb_png_bytes=TINY_PNG,
            width=640,
            height=480,
            state_id=self._state_id,
            game_id=self.game_id,
            visible_hud_note="Rendered HUD: HP=100, Ammo=30, Mag=30, WASD indicator",
            task_prompt="Aim at the target and check HP and Ammo on screen.",
            step_index=self._step,
            vision_tier=self.vision_tier,
            split=self._split,
            seed=self._seed,
            tick_ms=self._input.tick_ms,
            input_state=self._input.snapshot(),
        )

    def reset(self, seed: int, split: Split = "train") -> GameObs:
        self._seed = seed
        self._split = split
        self._step = 0
        self._state_id = f"s_{seed}_0"
        self._input.release_all()
        self._input.tick_ms = 0
        self._input.accum_dx = 0.0
        self._input.accum_dy = 0.0
        return self._obs()

    def step(self, action_batch):
        batch = self.coerce_batch(
            action_batch,
            width=640,
            height=480,
            expected_state_id=self._state_id,
        )
        self._input.apply_batch(batch, width=640, height=480)
        self._step += 1
        self._state_id = f"s_{self._seed}_{self._step}"
        done = self._step >= 2
        breakdown = {"progress": 0.5, "hit_bonus": 0.25 if done else 0.0}
        total = sum(breakdown.values())
        return StepResult(
            obs=self._obs(),
            reward=total,
            terminated=done,
            truncated=False,
            reward_breakdown=breakdown,
            oracle_action=single_tick_batch(self._state_id, [MouseMoveRel(dx=10, dy=0)], dt_ms=16),
            oracle_reward=0.75,
            is_legal=True,
            event="hit" if done else "move",
        )


def test_schema_has_no_terminate_and_stable_hash() -> None:
    raw = str(GAME_CONTROL_TOOL_SCHEMA).lower()
    assert '"const": "terminate"' not in raw
    assert "'const': 'terminate'" not in raw
    assert len(tool_schema_sha256()) == 64


def test_protocol_validation_strict_bounds_and_no_null() -> None:
    # Exact boundary passes.
    ok = validate_game_control_args(
        single_tick_batch("s0", [MouseMoveAbs(x=639, y=479)]),
        width=640,
        height=480,
        expected_state_id="s0",
    )
    assert ok.ticks[0].actions[0] == MouseMoveAbs(x=639, y=479)

    # Zero 5% OOB slack: x=640 must fail.
    with pytest.raises(ProtocolValidationError) as exc:
        validate_game_control_args(
            {"state_id": "s0", "ticks": [{"dt_ms": 0, "actions": [{"action": "mouse_move_abs", "x": 640, "y": 10}]}]},
            width=640,
            height=480,
        )
    assert exc.value.code == "out_of_range"

    # Reject bool masquerading as int and null fields.
    with pytest.raises(ProtocolValidationError) as exc_bool:
        validate_game_control_args(
            {"state_id": "s0", "ticks": [{"dt_ms": 0, "actions": [{"action": "mouse_move_abs", "x": True, "y": 10}]}]},
            width=640,
            height=480,
        )
    assert exc_bool.value.code == "bad_arg_type"

    with pytest.raises(ProtocolValidationError) as exc_null:
        validate_game_control_args(
            {"state_id": "s0", "ticks": [{"dt_ms": 0, "actions": [{"action": "mouse_move_rel", "dx": 5, "dy": 0, "duration_ms": None}]}]},
            width=640,
            height=480,
        )
    assert exc_null.value.code == "null_field"

    # Reject terminate and stale state_id.
    with pytest.raises(ProtocolValidationError) as exc_term:
        validate_game_control_args(
            {"state_id": "s0", "ticks": [{"dt_ms": 0, "actions": [{"action": "terminate"}]}]},
            width=640,
            height=480,
        )
    assert exc_term.value.code == "forbidden_terminate"

    with pytest.raises(ProtocolValidationError) as exc_stale:
        validate_game_control_args(
            single_tick_batch("old_state", [MouseMoveRel(dx=1, dy=2)]),
            width=640,
            height=480,
            expected_state_id="new_state",
        )
    assert exc_stale.value.code == "stale_state_id"

    # Reject 17 ticks (>16) and top-level actions without ticks.
    with pytest.raises(ProtocolValidationError) as exc_ticks:
        validate_game_control_args(
            {"state_id": "s0", "ticks": [{"dt_ms": 16, "actions": [{"action": "noop"}]}] * 17},
            width=640,
            height=480,
        )
    assert exc_ticks.value.code == "too_many_ticks"

    with pytest.raises(ProtocolValidationError) as exc_flat:
        validate_game_control_args(
            {"state_id": "s0", "actions": [{"action": "noop"}]},
            width=640,
            height=480,
        )
    assert exc_flat.value.code == "missing_ticks"

    # Reject clicks != 1 when state != click, hold_ms when state != tap.
    with pytest.raises(ProtocolValidationError) as exc_clicks:
        validate_game_control_args(
            single_tick_batch("s0", [MouseButton(button="left", state="down", clicks=2)]),
            width=640,
            height=480,
        )
    assert exc_clicks.value.code == "invalid_clicks"

    with pytest.raises(ProtocolValidationError) as exc_hold:
        validate_game_control_args(
            single_tick_batch("s0", [KeyState(key="w", state="down", hold_ms=50)]),
            width=640,
            height=480,
        )
    assert exc_hold.value.code == "invalid_hold_ms"


def test_input_state_unbounded_rel_and_simultaneous_held_keys() -> None:
    st = InputState()
    batch_dict = action_seq_batch(
        "s0",
        [
            (16, [KeyState(key=canonicalize_key("W"), state="down"), KeyState(key=canonicalize_key("d"), state="down"), KeyState(key=canonicalize_key("ctrl"), state="down"), KeyState(key=canonicalize_key("shift"), state="down"), KeyState(key=canonicalize_key("spacebar"), state="down")]),
            (16, [MouseMoveRel(dx=-1800, dy=950), MouseButton(button="right", state="down")]),
            (16, [{"action": "noop"}]),
            (16, [MouseMoveRel(dx=-700, dy=-200), KeyState(key="w", state="up")]),
        ],
        width=640,
        height=480,
    )
    batch = validate_game_control_args(batch_dict, width=640, height=480)
    st.apply_batch(batch, width=640, height=480)
    assert st.accum_dx == -2500.0
    assert st.accum_dy == 750.0
    assert st.held_keys == {"Ctrl", "Shift", "Space", "d"}
    assert st.held_buttons == {"right"}
    assert st.tick_ms == 64
    st.release_all()
    assert st.held_keys == set()
    assert st.held_buttons == set()


def test_natural_thinking_policy_and_loop_detection() -> None:
    assert_natural_thinking_policy()
    for kwargs in (
        {"max_seq_len": 8192},
        {"max_new_tokens": 256},
        {"enable_thinking": False},
        {"think_budget": 128},
        {"trunc_penalty": 0.1},
        {"loop_penalty": 0.9},
        {"repeat_penalty": 1.1},
    ):
        with pytest.raises(ValueError):
            assert_natural_thinking_policy(**kwargs)  # type: ignore[arg-type]

    loop_text = "Aiming left at enemy corner then adjusting slowly. " * 6
    hit, reason = detect_repetition_loop(loop_text)
    assert hit is True
    assert "exact_cycle" in reason

    csv_text = "1,2,3,4,5,6,7,8,9,10," * 20
    assert detect_repetition_loop(csv_text)[0] is False


def test_observable_only_linter_blocks_hudless_cs2_tiny_bug() -> None:
    bad = lint_observable_only(
        "Read HP, Armor, Ammo, and Position (xyz) from the frame.",
        "CS2 replay frame (no HUD rendered, POV side=CT).",
    )
    assert any("hp" in v for v in bad)
    assert any("armor" in v for v in bad)
    assert any("ammo" in v for v in bad)
    assert any("xyz" in v for v in bad)

    with pytest.raises(ObservableOnlyError):
        build_game_turn_messages(
            system_prompt="sys",
            image_data_url="data:image/png;base64,AAAA",
            task_prompt="Do not think. Report hidden HP and mine locations.",
            visible_hud_note="No HUD rendered.",
            state_id="s0",
            width=640,
            height=480,
        )

    good = lint_observable_only(
        "Aim at the target and check HP and Ammo on screen.",
        "Rendered HUD: HP=100, Ammo=30, Mag=30, WASD indicator",
        required_hud_keys=("HP", "Ammo"),
    )
    assert good == []


def test_gemma4_formatting_image_order_and_tool_response_supervision() -> None:
    msgs = build_game_turn_messages(
        system_prompt="Play accurately.",
        image_data_url="data:image/png;base64,AAAA",
        task_prompt="Click cell (2,3).",
        visible_hud_note="Rendered 9x9 board.",
        state_id="s1",
        width=512,
        height=512,
        vision_tier=1120,
    )
    assert msgs[-1]["content"][0]["type"] == "image_url"
    assert msgs[-1]["content"][1]["type"] == "text"

    rendered = format_gemma4_messages(
        [
            *msgs,
            {
                "role": "assistant",
                "reasoning": "Cell (2,3) is safe.",
                "tool_calls": [
                    {"function": {"name": "game_control", "arguments": single_tick_batch("s1", [MouseMoveAbs(x=120, y=160)])}}
                ],
            },
        ],
        add_generation_prompt=False,
    )
    assert "<|tool>declaration:game_control{" in rendered
    assert "<|tool_call>call:game_control{" in rendered
    # Must NOT append dangling unclosed <|tool_response> after tool_calls (NOCA 1.2 bug).
    assert "<|tool_response>" not in rendered

    # Text before image must fail.
    with pytest.raises(ValueError, match="Image-before-text"):
        format_gemma4_messages(
            [{"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "x"}}]}]
        )

    # Audio content must fail.
    with pytest.raises(ValueError, match="Audio"):
        format_gemma4_messages(
            [{"role": "user", "content": [{"type": "audio", "audio": "x"}]}]
        )

    # Loss mask MUST supervise <|tool_response> and <tool_response|> (never -100!).
    tok = _DummyTokenizer()
    seq_text = (
        "<|turn>user\n<|image|>go<turn|>"
        "<|turn>model\n<|channel>thought\nok<channel|><|tool_call>call:game_control{}<tool_call|><turn|>"
        "<|tool_response>response:game_control{ok:true}<tool_response|>"
    )
    ids = tok.encode(seq_text)
    labels_default = build_supervised_loss_mask(ids, tokenizer=tok, supervise_tool_response_body=False)
    tr_start_id = tok.token_id("<|tool_response>")
    tr_end_id = tok.token_id("<tool_response|>")
    img_id = tok.token_id("<|image|>")
    turn_end_id = tok.token_id("<turn|>")

    tr_start_pos = ids.index(tr_start_id)
    tr_end_pos = ids.index(tr_end_id)
    img_pos = ids.index(img_id)
    assert labels_default[tr_start_pos] == tr_start_id
    assert labels_default[tr_end_pos] == tr_end_id
    assert labels_default[img_pos] == -100
    assert labels_default[ids.index(turn_end_id, ids.index(tok.token_id("<|turn>model\n")))] == turn_end_id
    # Body stays masked when supervise_tool_response_body=False, supervised when True.
    assert labels_default[tr_start_pos + 1] == -100
    labels_body = build_supervised_loss_mask(ids, tokenizer=tok, supervise_tool_response_body=True)
    assert labels_body[tr_start_pos + 1] == ids[tr_start_pos + 1]
    assert GEMMA4_BOI_TOKEN_ID != labels_default[tr_start_pos]
    assert GEMMA4_EOI_TOKEN_ID != labels_default[tr_end_pos]
    assert GEMMA4_IMAGE_TOKEN_ID == img_id


def test_gemma4_parser_roundtrip_and_security_checks() -> None:
    batch_dict = action_seq_batch(
        "s_42",
        [
            (16, [KeyState(key="w", state="down"), MouseMoveRel(dx=-45, dy=12)]),
            (16, [MouseButton(button="left", state="click")]),
        ],
    )
    raw = f"<|channel>thought\nFlick left and fire.\n<channel|>{format_gemma4_tool_call('game_control', batch_dict)}"
    parsed = parse_gemma4_response(raw, width=640, height=480, expected_state_id="s_42")
    assert parsed.ok is True
    assert parsed.reasoning == "Flick left and fire."
    assert parsed.action_batch is not None
    assert parsed.action_batch.to_dict() == batch_dict

    # Duplicate keys rejected in both JSON and Gemma-4 DSL.
    dup_json = '<|tool_call>call:game_control{"state_id":"s0","state_id":"s1","ticks":[]}<tool_call|>'
    assert parse_gemma4_response(dup_json).error_code == "duplicate_key"
    dup_dsl = '<|tool_call>call:game_control{state_id:<|"|>s0<|"|>,state_id:<|"|>s1<|"|>,ticks:[]}<tool_call|>'
    assert parse_gemma4_response(dup_dsl).error_code == "duplicate_key"

    # Unescaped control char rejected.
    ctrl = '<|tool_call>call:game_control{state_id:<|"|>s0\x07<|"|>,ticks:[]}<tool_call|>'
    assert parse_gemma4_response(ctrl).error_code == "invalid_args_syntax"

    # <|tool_response> leak flagged.
    leak = f"{raw}<|tool_response>response:game_control{{ok:true}}<tool_response|>"
    res_leak = parse_gemma4_response(leak, width=640, height=480, expected_state_id="s_42")
    assert res_leak.ok is False
    assert res_leak.has_tool_response_leak is True
    assert res_leak.error_code == "tool_response_leak"

    # Forbidden terminate tool and duplicate channel flags.
    term = '<|tool_call>call:terminate{reason:<|"|>done<|"|>}<tool_call|>'
    assert parse_gemma4_response(term).error_code == "forbidden_terminate"
    dup_ch = f"<|channel>thought\na<channel|><|channel>thought\nb<channel|>{format_gemma4_tool_call('game_control', batch_dict)}"
    assert parse_gemma4_response(dup_ch).dup_channel is True
    unclosed = f"<|channel>thought\nstill thinking{format_gemma4_tool_call('game_control', batch_dict)}"
    assert parse_gemma4_response(unclosed).unclosed_think is True


def test_env_base_splits_reward_breakdown_and_replay() -> None:
    s_tr = derive_episode_seed("chess", "train", 0)
    s_va = derive_episode_seed("chess", "val", 0)
    s_se = derive_episode_seed("chess", "sealed_eval", 0)
    assert len({s_tr, s_va, s_se}) == 3
    assert s_tr == derive_episode_seed("chess", "train", 0)
    assert_no_split_overlap([s_tr], [s_va], [s_se])
    with pytest.raises(ValueError, match="overlap"):
        assert_no_split_overlap([1, 2], [2, 3], [4])

    assert validate_reward_breakdown({"a": 0.4, "b": 0.6}, total_reward=1.0, non_negative=True) == {"a": 0.4, "b": 0.6}
    with pytest.raises(ValueError, match="non_negative"):
        validate_reward_breakdown({"a": -0.1}, non_negative=True)
    with pytest.raises(ValueError, match="does not match"):
        validate_reward_breakdown({"a": 0.4}, total_reward=0.8)

    env = _DummyGameEnv()
    obs = env.reset(seed=7, split="train")
    rec = ReplayRecorder(obs)
    a1 = single_tick_batch(obs.state_id, [MouseMoveRel(dx=12, dy=-3)], dt_ms=16)
    r1 = env.step(a1)
    rec.record(a1, r1)
    a2 = single_tick_batch(r1.obs.state_id, [MouseButton(button="left", state="click")], dt_ms=16)
    r2 = env.step(a2)
    rec.record(a2, r2)
    record = rec.build()
    assert replay_episode(env, record) is True

    with tempfile.TemporaryDirectory() as tmp:
        gz_path = Path(tmp) / "replays.jsonl.gz"
        sha = rec.save_jsonl_gz(gz_path)
        assert sha == record.replay_sha256()
        assert gz_path.stat().st_size < 1024

    with pytest.raises(ValueError, match="raw media"):
        ReplayRecord.from_dict({**record.to_dict(), "frames": []})

    bad_rec = replace(record, rewards=[9.9, record.rewards[1]])
    with pytest.raises(ValueError, match="reward mismatch"):
        replay_episode(env, bad_rec)


def test_adapter_registry_hotswap_and_latency_honesty() -> None:
    reg = get_default_registry()
    assert reg.list_games() == ["2048", "chess", "connect4", "fps_aim_cs2", "minesweeper", "sudoku", "tetris"]

    p1 = reg.swap_to("chess")
    assert p1.invalidate_kv_prefix is True
    p2 = reg.swap_to("chess")
    assert p2.invalidate_kv_prefix is False
    p3 = reg.swap_to("fps_aim_cs2")
    assert p3.invalidate_kv_prefix is True

    chess_budget = estimate_latency_budget(reg.get("chess"), spec_mode="ngram+assistant:B4")
    assert chess_budget.viability == "turn_based"
    assert chess_budget.measured_or_modeled == "measured_m5_hyb_q8_b4_245"

    fps_budget = estimate_latency_budget(reg.get("fps_aim_cs2"), spec_mode="ngram+assistant:B4")
    assert fps_budget.viability != "realtime_ok"
    assert fps_budget.realtime_factor < 0.5

    b6_budget = estimate_latency_budget(reg.get("fps_aim_cs2"), spec_mode="assistant:B6")
    assert "modeled" in b6_budget.measured_or_modeled

    with pytest.raises(ValueError, match="google/gemma-4-E2B-it"):
        AdapterSpec(game_id="bad", adapter_path="x", base_model="balllvin/NOCA-1.2-E2B")
    with pytest.raises(ValueError, match="refusal_rate_max"):
        AdapterSpec(game_id="bad", adapter_path="x", refusal_rate_max=0.06)

    with tempfile.TemporaryDirectory() as tmp:
        fp = Path(tmp) / "adapter_model.safetensors"
        fp.write_bytes(b"fake-weights-for-sha-test")
        good_sha = file_sha256(fp)
        spec = AdapterSpec(game_id="tiny", adapter_path=fp.name, adapter_sha256=good_sha)
        local_reg = AdapterRegistry({"tiny": spec})
        assert local_reg.verify_on_disk("tiny", root=tmp) is True
        fp.write_bytes(b"tampered")
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            local_reg.verify_on_disk("tiny", root=tmp)


def test_live_runner_retry_loop_abort_and_client_policy() -> None:
    env = _DummyGameEnv()
    seen_headers: list[dict[str, str]] = []
    calls = {"n": 0}

    def model_fn(messages, headers):
        seen_headers.append(headers)
        assert messages[-1]["content"][0]["type"] == "image_url"
        calls["n"] += 1
        if calls["n"] == 1:
            return '<|tool_call>call:terminate{reason:<|"|>quit<|"|>}<tool_call|>'
        if calls["n"] == 2:
            # Verify retry hint was fed back as tool response.
            assert messages[-1]["role"] == "user"
            assert any(m.get("role") == "tool" and "forbidden_terminate" in str(m.get("content")) for m in messages)
            b1 = single_tick_batch("s_5_0", [MouseMoveRel(dx=10, dy=0)], dt_ms=16)
            return f"<|channel>thought\nretry with game_control\n<channel|>{format_gemma4_tool_call('game_control', b1)}"
        b2 = single_tick_batch("s_5_1", [MouseButton(button="left", state="click")], dt_ms=16)
        return f"<|channel>thought\nshoot\n<channel|>{format_gemma4_tool_call('game_control', b2)}"

    summary = run_episode(env, model_fn, seed=5, split="train")
    assert summary.terminated is True
    assert summary.truncated is False
    assert summary.steps == 2
    assert summary.parse_errors == 1
    assert summary.loop_detected is False
    assert seen_headers[0]["X-Vision-Tier"] == "560"
    assert replay_episode(env, summary.replay) is True

    def looping_model(messages, headers):
        return "Wait Wait Wait Wait Wait repeating the same exact thought forever. " * 6

    loop_summary = run_episode(env, looping_model, seed=6, split="val")
    assert loop_summary.loop_detected is True
    assert loop_summary.truncated is True
    assert loop_summary.events == ["loop_abort"]

    with pytest.raises(ValueError, match="max_seq_len"):
        OpenAIGameClient("http://127.0.0.1:18210", max_seq_len=8192)
    client = OpenAIGameClient("http://127.0.0.1:18210")
    assert client.url == "http://127.0.0.1:18210/v1/chat/completions"

    import io
    import json
    import urllib.request

    captured: dict[str, object] = {}

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _fake_urlopen(req, timeout=0):
        captured["body"] = json.loads(req.data.decode("utf-8"))
        captured["headers"] = dict(req.header_items())
        return _FakeResp(
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "reasoning_content": "aim right",
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "game_control",
                                            "arguments": {"state_id": "s0", "ticks": [{"dt_ms": 16, "actions": [{"action": "noop"}]}]},
                                        }
                                    }
                                ],
                            }
                        }
                    ]
                }
            ).encode("utf-8")
        )

    orig_urlopen = urllib.request.urlopen
    urllib.request.urlopen = _fake_urlopen  # type: ignore[assignment]
    try:
        out = client([{"role": "user", "content": "hi"}], {"X-Vision-Tier": "1120"})
    finally:
        urllib.request.urlopen = orig_urlopen  # type: ignore[assignment]
    sent = captured["body"]
    assert isinstance(sent, dict)
    assert "max_tokens" not in sent
    assert "max_completion_tokens" not in sent
    assert sent["enable_thinking"] is True
    assert sent["repeat_penalty"] == 1.0
    assert "<|channel>thought\naim right\n<channel|>" in out
    assert "<|tool_call>call:game_control{" in out
    assert captured["headers"]["X-vision-tier"] == "1120"
