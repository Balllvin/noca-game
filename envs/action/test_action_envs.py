"""Comprehensive CPU tests for envs/action (Minesweeper, Tetris, FPS Aim, CS2 Replay)."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.action import (
    CS2ReplayEnv,
    FPSAimEnv,
    FPSActionSpec,
    HF_CS2_DATASETS,
    MinesweeperEnv,
    ReplayFrame,
    TetrisEnv,
    dellacherie_score,
    generate_synthetic_cs2_fixture,
    get_dataset_spec,
    load_replay_jsonl,
    rows_to_action_batch,
    score_action_imitation,
    solve_minesweeper_constraints,
    strip_unobservable_prompt_clauses,
    wrap_angle_180,
)
from envs.action._common import lint_observable_text
from harness.env_base import (
    VALID_SPLITS,
    ReplayRecorder,
    assert_no_split_overlap,
    derive_episode_seed,
    replay_episode,
)
from harness.protocol import (
    ActionBatch,
    ActionTick,
    KeyState,
    MouseButton,
    MouseMoveAbs,
    MouseMoveRel,
    Noop,
    single_tick_batch,
    validate_game_control_args,
)


def _is_nonblank_png(png_bytes: bytes, expected_size: tuple[int, int]) -> bool:
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    img = Image.open(io.BytesIO(png_bytes))
    assert img.mode == "RGB"
    assert img.size == expected_size
    extrema = img.getextrema()
    return any(hi > lo + 20 for lo, hi in extrema)


def _play_oracle(env, seed: int, split: str = "train", max_steps: int = 200):
    obs = env.reset(seed=seed, split=split)
    total_r = 0.0
    steps = 0
    last = None
    while steps < max_steps:
        act = env.oracle_step_action()
        assert act is not None
        validate_game_control_args(act, width=obs.width, height=obs.height, expected_state_id=obs.state_id)
        last = env.step(act)
        assert last.is_legal
        total_r += last.reward
        obs = last.obs
        steps += 1
        if last.terminated or last.truncated:
            break
    return total_r, steps, last


def test_cross_env_disjoint_splits_and_observable_prompts() -> None:
    envs = [MinesweeperEnv("9x9"), TetrisEnv(), FPSAimEnv(), CS2ReplayEnv()]
    for env in envs:
        train_s = [derive_episode_seed(env.game_id, "train", i) for i in range(100)]
        val_s = [derive_episode_seed(env.game_id, "val", i) for i in range(100)]
        sealed_s = [derive_episode_seed(env.game_id, "sealed_eval", i) for i in range(100)]
        assert_no_split_overlap(train_s, val_s, sealed_s)

        obs = env.reset(seed=42, split="train")
        assert _is_nonblank_png(obs.rgb_png_bytes, (obs.width, obs.height))
        vis = getattr(env, "visible_hud_fields", env.spec.visible_hud_fields if hasattr(env, "spec") else ())
        hud_on = True
        ok, violations = lint_observable_text(obs.task_prompt, vis, hud_rendered=hud_on)
        assert ok, f"{env.game_id} prompt failed HUD lint: {violations}"


def test_protocol_errors_are_recoverable() -> None:
    for env in (MinesweeperEnv("9x9"), TetrisEnv(), FPSAimEnv(), CS2ReplayEnv()):
        obs = env.reset(seed=1, split="train")
        bad_terminate = {"state_id": obs.state_id, "ticks": [{"dt_ms": 0, "actions": [{"action": "terminate"}]}]}
        res = env.step(bad_terminate)
        assert not res.is_legal
        assert res.reward == 0.0
        assert "forbidden_terminate" in res.event

        stale = single_tick_batch("stale-id", [Noop()], dt_ms=0)
        res2 = env.step(stale)
        assert not res2.is_legal
        assert res2.reward == 0.0
        assert "stale_state_id" in res2.event


# ---------------------------------------------------------------------------
# Minesweeper
# ---------------------------------------------------------------------------


def test_minesweeper_presets_and_safe_first_click() -> None:
    for preset, dims in (("9x9", (9, 9, 10)), ("12x12", (12, 12, 20)), ("16x16", (16, 16, 40))):
        env = MinesweeperEnv(preset)
        assert (env.rows, env.cols, env.total_mines) == dims
        for seed in range(5):
            obs = env.reset(seed=seed, split="train")
            assert _is_nonblank_png(obs.rgb_png_bytes, (env.width, env.height))
            cx, cy = env.cell_center_px(0, 0)
            res = env.step(single_tick_batch(obs.state_id, [MouseMoveAbs(cx, cy), MouseButton("left", "click")]))
            assert res.is_legal
            assert res.event == "safe_first_click"
            assert (0, 0) not in env.mines
            assert res.reward >= 1.0


def test_minesweeper_exact_csp_121_and_wrong_flag_resilience() -> None:
    # Classic 1-2-1 along row 1 (cols 1,2,3) with row 1 & 2 revealed; row 0 cols 1,2,3 unknown.
    # Clues imply (0,1) and (0,3) are MINES, (0,2) is SAFE!
    revealed = {(1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (2, 0), (2, 1), (2, 2), (2, 3), (2, 4)}
    clues = {
        (1, 0): 1,
        (1, 1): 1,
        (1, 2): 2,
        (1, 3): 1,
        (1, 4): 1,
        (2, 0): 0,
        (2, 1): 0,
        (2, 2): 0,
        (2, 3): 0,
        (2, 4): 0,
    }
    sol = solve_minesweeper_constraints(3, 5, 2, revealed, clues)
    assert sol.consistent and sol.exact
    assert (0, 1) in sol.known_mine and sol.probs[(0, 1)] == 1.0
    assert (0, 3) in sol.known_mine and sol.probs[(0, 3)] == 1.0
    assert (0, 2) in sol.known_safe and sol.probs[(0, 2)] == 0.0
    assert (0, 0) in sol.known_safe and (0, 4) in sol.known_safe

    # Symmetric 2-cell 1-mine forced guess (2x2 with (0,0)=1 and (1,1)=1) -> exact 0.5 probability.
    sol_guess = solve_minesweeper_constraints(2, 2, 1, {(0, 0), (1, 1)}, {(0, 0): 1, (1, 1): 1})
    assert sol_guess.exact
    assert abs(sol_guess.probs[(0, 1)] - 0.5) < 1e-9
    assert abs(sol_guess.probs[(1, 0)] - 0.5) < 1e-9

    # Wrong flag must NOT corrupt deduction: oracle unflags it cleanly.
    env = MinesweeperEnv("9x9")
    env.reset(seed=7, split="val")
    env.mines_placed = True
    env.mines = {(0, 1), (0, 3), (8, 8), (8, 7), (8, 6), (7, 8), (7, 7), (7, 6), (6, 8), (6, 7)}
    env.clues = {}
    for r in range(9):
        for c in range(9):
            if (r, c) not in env.mines:
                cnt = sum(
                    1
                    for dr in (-1, 0, 1)
                    for dc in (-1, 0, 1)
                    if (dr or dc) and (r + dr, c + dc) in env.mines
                )
                env.clues[(r, c)] = cnt
    env.revealed = {(1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (2, 0), (2, 1), (2, 2), (2, 3), (2, 4)}
    env.flagged = {(0, 2)}  # Wrongly flagged safe cell!
    # Verify oracle ignores the wrong flag and targets unflagging (0, 2).
    assert env.oracle_action_spec()["kind"] == "unflag_wrong_flag"
    assert env.oracle_action_spec()["cell"] == (0, 2)
    # Also clicking revealed cell is redundant.
    rx, ry = env.cell_center_px(1, 2)
    red = env.step(single_tick_batch(env._state_id, [MouseMoveAbs(rx, ry), MouseButton("left", "click")]))
    assert red.event == "redundant_click" and red.reward == 0.0

    # Clicking provably mine cell (0,1) returns provably_mine_click with reward 0.0!
    mx, my = env.cell_center_px(0, 1)
    deadly = env.step(single_tick_batch(env._state_id, [MouseMoveAbs(mx, my), MouseButton("left", "click")]))
    assert deadly.terminated and deadly.event == "provably_mine_click" and deadly.reward == 0.0


def test_minesweeper_oracle_beats_random_and_replays() -> None:
    import random

    oracle_wins = 0
    oracle_rewards = []
    rand_wins = 0
    rand_rewards = []

    for seed in range(12):
        env = MinesweeperEnv("9x9", max_steps=160)
        tot, _, last = _play_oracle(env, seed=seed, split="train", max_steps=160)
        oracle_rewards.append(tot)
        if last and last.info.get("status") == "win":
            oracle_wins += 1

        # Random baseline
        obs = env.reset(seed=seed, split="train")
        rng = random.Random(1000 + seed)
        rtot = 0.0
        rlast = None
        for _ in range(160):
            r = rng.randrange(env.rows)
            c = rng.randrange(env.cols)
            x, y = env.cell_center_px(r, c)
            btn = "left" if rng.random() < 0.9 else "right"
            rlast = env.step(single_tick_batch(obs.state_id, [MouseMoveAbs(x, y), MouseButton(btn, "click")]))
            rtot += rlast.reward
            obs = rlast.obs
            if rlast.terminated or rlast.truncated:
                break
        rand_rewards.append(rtot)
        if rlast and rlast.info.get("status") == "win":
            rand_wins += 1

    assert oracle_wins > rand_wins
    assert sum(oracle_rewards) / len(oracle_rewards) > sum(rand_rewards) / len(rand_rewards) + 5.0

    # Replay check
    env = MinesweeperEnv("9x9")
    obs = env.reset(seed=3, split="val")
    rec = ReplayRecorder(obs)
    for _ in range(6):
        act = env.oracle_step_action()
        if act is None:
            break
        res = env.step(act)
        rec.record(act, res)
        if res.terminated:
            break
    assert replay_episode(env, rec.build())


# ---------------------------------------------------------------------------
# Tetris
# ---------------------------------------------------------------------------


def test_tetris_7bag_hold_action_seq_and_dellacherie() -> None:
    from envs.action.game_tetris import PIECE_COLORS, SRS_SHAPES, HIDDEN_ROWS

    env = TetrisEnv()
    obs0 = env.reset(seed=10, split="train")
    # Every newly spawned active piece must render visibly in the top rows of the well.
    img0 = Image.open(io.BytesIO(obs0.rgb_png_bytes))
    expected_rgb = PIECE_COLORS[env.active_piece]
    for dx, dy in SRS_SHAPES[env.active_piece][env.prot]:
        gx = env.px + dx
        gy_vis = env.py + dy - HIDDEN_ROWS
        assert 0 <= gy_vis < 20, f"Spawned {env.active_piece} mino clipped at gy_vis={gy_vis}"
        px_x = env.well_x0 + gx * env.cell_px + env.cell_px // 2
        px_y = env.well_y0 + gy_vis * env.cell_px + env.cell_px // 2
        assert img0.getpixel((px_x, px_y)) == expected_rgb

    seen_14 = [env.active_piece] + env.bag[:13]
    env._refill_bag()
    seen_14 = [env.active_piece] + env.bag[:13]
    assert set(seen_14[:7]) == {"I", "O", "T", "S", "Z", "J", "L"}
    assert set(seen_14[7:14]) == {"I", "O", "T", "S", "Z", "J", "L"}

    # action_seq combo: hold + rotate + move + hard drop in ONE step!
    obs = env.reset(seed=11, split="train")
    first_piece = env.active_piece
    batch = ActionBatch(
        state_id=obs.state_id,
        ticks=(
            ActionTick(dt_ms=50, actions=(KeyState("c", "tap"),)),
            ActionTick(dt_ms=50, actions=(KeyState("ArrowUp", "tap"),)),
            ActionTick(dt_ms=50, actions=(KeyState("ArrowLeft", "tap"),)),
            ActionTick(dt_ms=50, actions=(KeyState("Space", "tap"),)),
        ),
    )
    res = env.step(batch)
    assert res.is_legal
    assert env.hold_piece == first_piece
    assert env.pieces_locked == 1

    # Pierre Dellacherie prefers flat bottom row line clear over hole-creating drop.
    board = [[None] * 10 for _ in range(22)]
    for c in range(6):
        board[21][c] = "J"
    # I horizontal completes row 21 cleanly!
    sc_clear, f_clear = dellacherie_score(board, "I", 6, 20, 0)
    # I horizontal suspended above creates buried holes in row 21!
    board_gap = [r[:] for r in board]
    board_gap[20][6] = "O"
    sc_hole, f_hole = dellacherie_score(board_gap, "I", 6, 18, 0)
    assert f_clear["lines_cleared"] == 1.0
    assert sc_clear > sc_hole + 20.0


def test_tetris_oracle_beats_random_and_replays() -> None:
    import random

    oracle_lines = 0
    oracle_score = 0
    oracle_r = 0.0
    rand_lines = 0
    rand_score = 0
    rand_r = 0.0

    for seed in range(5):
        env = TetrisEnv(max_steps=40)
        tot, _, _ = _play_oracle(env, seed=seed, split="train", max_steps=40)
        oracle_lines += env.lines
        oracle_score += env.score
        oracle_r += tot

        obs = env.reset(seed=seed, split="train")
        rng = random.Random(2000 + seed)
        rtot = 0.0
        for _ in range(40):
            keys = rng.choices(["ArrowLeft", "ArrowRight", "ArrowUp", "z", "Space"], k=rng.randint(1, 3))
            ticks = tuple(ActionTick(dt_ms=50, actions=(KeyState(k, "tap"),)) for k in keys)
            res = env.step(ActionBatch(state_id=obs.state_id, ticks=ticks))
            rtot += res.reward
            obs = res.obs
            if res.terminated or res.truncated:
                break
        rand_lines += env.lines
        rand_score += env.score
        rand_r += rtot

    assert oracle_lines > rand_lines
    assert oracle_score > rand_score
    assert oracle_r > rand_r

    # Exact replay
    env = TetrisEnv(max_steps=20)
    obs = env.reset(seed=5, split="val")
    rec = ReplayRecorder(obs)
    for _ in range(10):
        act = env.oracle_step_action()
        assert act is not None
        res = env.step(act)
        rec.record(act, res)
        if res.terminated:
            break
    assert replay_episode(env, rec.build())


# ---------------------------------------------------------------------------
# FPS Aim
# ---------------------------------------------------------------------------


def test_fps_aim_relative_mouse_counter_strafe_ads_and_reload() -> None:
    env = FPSAimEnv()
    obs = env.reset(seed=1, split="train")
    init_yaw = env.yaw
    init_pitch = env.pitch

    # Large unbounded relative mouse delta (+dx right/+yaw, +dy down/-pitch).
    res = env.step(single_tick_batch(obs.state_id, [MouseMoveRel(dx=4000, dy=200)], dt_ms=50))
    assert res.is_legal
    assert abs(res.obs.input_state["accum_dx"] - 4000.0) < 1e-6
    expected_yaw = wrap_angle_180(init_yaw + 4000 * env.sens)
    expected_pitch = max(-85.0, min(85.0, init_pitch - 200 * env.sens))
    assert abs(env.yaw - expected_yaw) < 1e-4
    assert abs(env.pitch - expected_pitch) < 1e-4

    # Counter-strafe decelerates strictly faster than coasting friction alone.
    e_cs = FPSAimEnv()
    o_cs = e_cs.reset(seed=2, split="train")
    e_cs.yaw = 0.0
    e_cs.vx = 5.0
    e_cs.held_keys = {"d"}
    e_cs.step(
        single_tick_batch(
            o_cs.state_id,
            [KeyState("d", "up"), KeyState("a", "down")],
            dt_ms=50,
        )
    )

    e_coast = FPSAimEnv()
    o_coast = e_coast.reset(seed=2, split="train")
    e_coast.yaw = 0.0
    e_coast.vx = 5.0
    e_coast.held_keys = {"d"}
    e_coast.step(single_tick_batch(o_coast.state_id, [KeyState("d", "up")], dt_ms=50))
    assert e_cs._speed() < e_coast._speed()

    # ADS zoom toggle via right mouse down/up + simultaneous Ctrl crouch.
    res_ads = e_cs.step(
        single_tick_batch(
            e_cs._state_id,
            [MouseButton("right", "down"), KeyState("Ctrl", "down")],
            dt_ms=50,
        )
    )
    assert e_cs.ads is True
    assert "ctrl" in e_cs.held_keys
    assert res_ads.obs.input_state["held_buttons"] == ["right"]
    e_cs.step(single_tick_batch(e_cs._state_id, [MouseButton("right", "up"), KeyState("Ctrl", "up")], dt_ms=50))
    assert e_cs.ads is False
    assert "ctrl" not in e_cs.held_keys

    # Empty mag triggers reload in oracle.
    e_cs.mag = 0
    e_cs.reserve = 12
    spec = e_cs.oracle_action_spec()
    assert spec["reload"] is True


def test_fps_aim_oracle_beats_random_and_replays() -> None:
    import random

    oracle_kills = 0
    oracle_hs = 0
    oracle_r = 0.0
    rand_kills = 0
    rand_r = 0.0

    for seed in range(8):
        env = FPSAimEnv(max_steps=80, target_quota=5)
        obs = env.reset(seed=seed, split="train")
        tot = 0.0
        for _ in range(80):
            act = env.oracle_step_action()
            assert act is not None
            res = env.step(act)
            assert res.is_legal and res.oracle_reward is not None
            assert abs(res.reward - res.oracle_reward) < 1e-5, (
                f"seed={seed} step={res.obs.step_index}: reward={res.reward} != oracle_reward={res.oracle_reward}"
            )
            tot += res.reward
            obs = res.obs
            if res.terminated or res.truncated:
                break
        oracle_kills += env.kills
        oracle_hs += env.headshots
        oracle_r += tot

        obs = env.reset(seed=seed, split="train")
        rng = random.Random(3000 + seed)
        rtot = 0.0
        for _ in range(80):
            act = single_tick_batch(
                obs.state_id,
                [
                    MouseMoveRel(dx=rng.randint(-120, 120), dy=rng.randint(-40, 40)),
                    MouseButton("left", "click"),
                ],
                dt_ms=50,
            )
            res = env.step(act)
            rtot += res.reward
            obs = res.obs
            if res.terminated or res.truncated:
                break
        rand_kills += env.kills
        rand_r += rtot

    assert oracle_kills >= 35  # 8 * 5 = 40 quota
    assert oracle_hs >= 30
    assert oracle_kills > rand_kills
    assert oracle_r > rand_r

    # Replay determinism
    env = FPSAimEnv(max_steps=40)
    obs = env.reset(seed=4, split="sealed_eval")
    rec = ReplayRecorder(obs)
    for _ in range(12):
        act = env.oracle_step_action()
        if act is None:
            break
        res = env.step(act)
        rec.record(act, res)
        if res.terminated:
            break
    assert replay_episode(env, rec.build())


# ---------------------------------------------------------------------------
# CS2 Replay Adapter
# ---------------------------------------------------------------------------


def test_cs2_replay_catalog_rejects_unavailable_repos() -> None:
    for repo in (
        "wangyz1999/X-EGO-CS",
        "TeaPearce/CounterStrike_Deathmatch",
        "YeyingLab/CrossFPS-train",
        "blanchon/opencs2_dataset",
        "blanchon/opencs2_dataset_demo",
        "ArnieRamesh/CounterStrike-Dataset",
    ):
        assert get_dataset_spec(repo).status == "verified"

    with pytest.raises(RuntimeError, match="unavailable_takedown"):
        get_dataset_spec("RekaAI/CS2-10k")
    with pytest.raises(RuntimeError, match="unavailable_401"):
        get_dataset_spec("blanchon/opencs2")


def test_cs2_replay_hud_lint_rejects_hudless_labels() -> None:
    cs2_tiny_bug = (
        "(no HUD rendered, POV side=CT) Report the player HP, Armor, Ammo, Kills, "
        "Score T/CT, and Position (xyz)."
    )
    ok, violations = lint_observable_text(cs2_tiny_bug, visible_fields=(), hud_rendered=False)
    assert not ok
    for expected in ("hp", "armor", "ammo", "position_xyz"):
        assert expected in violations

    cleaned, stripped = strip_unobservable_prompt_clauses(
        "Aim toward the enemy on mid. Report player HP and Armor.",
        visible_hud_fields=(),
        hud_rendered=False,
    )
    assert "HP" not in cleaned and "Armor" not in cleaned
    assert "Aim toward the enemy on mid." in cleaned
    assert "hp" in stripped and "armor" in stripped

    # Strict CS2ReplayEnv rejects HUD-less frame asking for HP/ammo.
    fx = generate_synthetic_cs2_fixture(1, "train", repo_id="ArnieRamesh/CounterStrike-Dataset", num_frames=1)
    bad = ReplayFrame(
        rgb_png_bytes=fx[0].rgb_png_bytes,
        width=fx[0].width,
        height=fx[0].height,
        prompt="Read player HP, Armor, and Ammo from the frame.",
        target_rows=fx[0].target_rows,
        hud_rendered=False,
        visible_hud_fields=(),
        repo_id="ArnieRamesh/CounterStrike-Dataset",
    )
    with pytest.raises(ValueError, match="HUD-lint violation"):
        CS2ReplayEnv(repo_id="ArnieRamesh/CounterStrike-Dataset", frames=[bad], strict_hud_lint=True).reset(1, "train")

    # Non-strict mode strips offending clause cleanly.
    env_strip = CS2ReplayEnv(repo_id="ArnieRamesh/CounterStrike-Dataset", frames=[bad], strict_hud_lint=False)
    obs = env_strip.reset(1, "train")
    assert "HP" not in obs.task_prompt and "Ammo" not in obs.task_prompt


def test_cs2_replay_mapping_imitation_and_offline_jsonl(tmp_path: Path) -> None:
    # X-EGO-CS kbm_usercmd oracle exact match == 1.0, opposite delta strictly lower!
    env = CS2ReplayEnv(repo_id="wangyz1999/X-EGO-CS", num_synthetic_frames=4)
    tot, steps, last = _play_oracle(env, seed=9, split="train", max_steps=10)
    assert steps == 4 and last is not None and last.terminated
    assert abs(tot - 4.0) < 1e-5

    # Compare opposite relative mouse delta.
    obs = env.reset(seed=9, split="train")
    gold = ActionBatch(state_id=obs.state_id, ticks=(ActionTick(dt_ms=16, actions=(MouseMoveRel(40, -10), KeyState("w", "down"))),))
    wrong = ActionBatch(state_id=obs.state_id, ticks=(ActionTick(dt_ms=16, actions=(MouseMoveRel(-40, 10), KeyState("s", "down"))),))
    bd_good = score_action_imitation(gold, gold)
    bd_bad = score_action_imitation(wrong, gold)
    assert abs(sum(bd_good.values()) - 1.0) < 1e-5
    assert bd_bad["mouse_dir"] == 0.0
    assert bd_bad["key_f1"] == 0.0
    assert sum(bd_bad.values()) < 0.25

    # CrossFPS gamepad_10dof fixture mapping
    env_cfps = CS2ReplayEnv(repo_id="YeyingLab/CrossFPS-train", num_synthetic_frames=3)
    tot_cfps, steps_cfps, _ = _play_oracle(env_cfps, seed=12, split="val", max_steps=10)
    assert steps_cfps == 3 and abs(tot_cfps - 3.0) < 1e-5

    # Offline JSONL manifest with one valid row and one HUD-less violation row.
    fx = generate_synthetic_cs2_fixture(2, "train", repo_id="ArnieRamesh/CounterStrike-Dataset", num_frames=1)
    img_file = tmp_path / "f0.png"
    img_file.write_bytes(fx[0].rgb_png_bytes)
    manifest = tmp_path / "replay.jsonl"
    manifest.write_text(
        "\n".join(
            [
                json.dumps({
                    "image_path": "f0.png",
                    "prompt": "Move crosshair toward the visible target.",
                    "target_rows": fx[0].target_rows,
                    "hud_rendered": False,
                    "visible_hud_fields": [],
                }),
                json.dumps({
                    "image_path": "f0.png",
                    "prompt": "(no HUD rendered) Give exact HP and Ammo count.",
                    "target_rows": fx[0].target_rows,
                    "hud_rendered": False,
                    "visible_hud_fields": [],
                }),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    loaded, rejected = load_replay_jsonl(manifest, repo_id="ArnieRamesh/CounterStrike-Dataset", strict_hud_lint=True)
    assert len(loaded) == 1 and rejected == 1

    # Direct batch conversion check on X-EGO-CS 64 Hz columns
    batch = rows_to_action_batch(
        "s0",
        [
            {"usercmd_mouse_dx": 12.5, "usercmd_mouse_dy": -4.0, "k_w": 1, "k_shift": 1, "buttons": 1},
            {"usercmd_mouse_dx": 0.0, "usercmd_mouse_dy": 0.0, "k_w": 1, "k_shift": 0, "buttons": 0},
        ],
        action_format="kbm_usercmd",
        dt_ms=16,
    )
    validate_game_control_args(batch.to_dict(), width=640, height=400)
    assert len(batch.ticks) == 2
