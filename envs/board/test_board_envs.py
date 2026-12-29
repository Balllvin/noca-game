"""Comprehensive CPU unit tests for the 4 board/puzzle RL environments."""

from __future__ import annotations

import io
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from envs.board.chess_engine import START_FEN, ChessBoard, Move
from envs.board.game_2048 import (
    DIR_KEYS,
    Game2048Env,
    apply_move,
    legal_directions,
)
from envs.board.game_chess import ChessEnv, move_to_action_batch, square_center_px
from envs.board.game_connect4 import Connect4Env, column_center_px
from envs.board.game_sudoku import (
    SudokuEnv,
    cell_center_px,
    count_solutions,
    generate_unique_puzzle,
)
from envs.board.stockfish_uci import StockfishEngine, find_stockfish_binary
from harness.env_base import (
    ReplayRecorder,
    assert_no_split_overlap,
    derive_episode_seed,
    replay_episode,
    validate_reward_breakdown,
)
from harness.protocol import (
    KeyState,
    MouseButton,
    MouseMoveAbs,
    action_seq_batch,
    single_tick_batch,
    validate_game_control_args,
)

SAMPLE_DIR = Path("/tmp/noca-game-samples")


def _assert_crisp_rgb_png(obs_bytes: bytes, width: int, height: int) -> np.ndarray:
    assert obs_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    img = Image.open(io.BytesIO(obs_bytes)).convert("RGB")
    assert img.size == (width, height)
    arr = np.asarray(img)
    assert arr.std() > 25.0, f"Rendered frame looks too flat/blank (std={arr.std():.2f})"
    assert len(np.unique(arr.reshape(-1, 3), axis=0)) > 20
    return arr


def _split_disjoint_check(game_id: str) -> None:
    tr = [derive_episode_seed(game_id, "train", s) for s in range(200)]
    va = [derive_episode_seed(game_id, "val", s) for s in range(200)]
    se = [derive_episode_seed(game_id, "sealed_eval", s) for s in range(200)]
    assert_no_split_overlap(tr, va, se)


def test_2048_rules_oracle_and_replay() -> None:
    _split_disjoint_check("2048")
    # Exact single-merge-per-pair rule.
    board = (2, 2, 2, 2, 0, 0, 0, 0, 4, 4, 8, 0, 0, 0, 0, 0)
    nb, gain, merges, changed = apply_move(board, "left")
    assert changed is True
    assert nb[:4] == (4, 4, 0, 0)
    assert nb[8:12] == (8, 8, 0, 0)
    assert gain == 16 and merges == 3

    env = Game2048Env(expectimax_depth=2, max_steps=160)
    obs = env.reset(seed=7, split="train")
    _assert_crisp_rgb_png(obs.rgb_png_bytes, env.default_width, env.default_height)

    # Illegal/no-op move returns 0.0 and is_legal=False.
    res_noop = env.step(single_tick_batch(obs.state_id, [KeyState("x", "tap")]))
    assert res_noop.is_legal is False and res_noop.reward == 0.0

    # Drag gesture executes cleanly.
    drag_batch = action_seq_batch(
        res_noop.obs.state_id,
        [
            (0, [MouseMoveAbs(120, 220), MouseButton("left", "down")]),
            (50, [MouseMoveAbs(340, 220), MouseButton("left", "up")]),
        ],
    )
    validate_game_control_args(drag_batch, width=env.default_width, height=env.default_height, expected_state_id=res_noop.obs.state_id)
    env.step(drag_batch)

    # Gold oracle round-trip + deterministic replay.
    obs0 = env.reset(seed=11, split="val")
    rec = ReplayRecorder(obs0)
    for _ in range(30):
        act = env.oracle_step_action()
        if act is None:
            break
        validate_game_control_args(act, width=env.default_width, height=env.default_height, expected_state_id=obs0.state_id)
        res = env.step(act)
        validate_reward_breakdown(res.reward_breakdown, total_reward=res.reward, non_negative=True)
        assert res.is_legal is True
        assert res.reward >= 0.80
        assert res.info["regret"] == 0.0
        rec.record(act, res)
        obs0 = res.obs
        if res.terminated or res.truncated:
            break
    assert replay_episode(env, rec.build()) is True

    # Verify oracle decisively beats random across episodes.
    oracle_scores: list[int] = []
    random_scores: list[int] = []
    rng = random.Random(42)
    for ep in range(4):
        o = env.reset(seed=100 + ep, split="train")
        for _ in range(80):
            act = env.oracle_step_action()
            if act is None:
                break
            r = env.step(act)
            if r.terminated or r.truncated:
                oracle_scores.append(r.info["score"])
                break
        else:
            oracle_scores.append(env._score)

        o = env.reset(seed=100 + ep, split="train")
        for _ in range(80):
            dirs = legal_directions(env._board)
            if not dirs:
                break
            r = env.step(single_tick_batch(o.state_id, [KeyState(DIR_KEYS[rng.choice(dirs)], "tap")]))
            o = r.obs
            if r.terminated or r.truncated:
                break
        random_scores.append(env._score)
    assert sum(oracle_scores) > sum(random_scores) * 1.5, f"oracle={oracle_scores} random={random_scores}"


def test_chess_perft_matches_stockfish_18() -> None:
    sf_path = find_stockfish_binary()
    positions = [
        (START_FEN, 3),
        ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2),  # Kiwipete
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3),  # En passant pin cases
        ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 2),  # Promotions + checks
        ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 2),
    ]
    with StockfishEngine(binary_path=sf_path) as eng:
        for fen, depth in positions:
            py_nodes = ChessBoard(fen).perft(depth)
            sf_nodes = eng.perft(fen, depth)
            assert py_nodes == sf_nodes, f"perft mismatch fen={fen} depth={depth}: py={py_nodes} sf={sf_nodes}"


def test_chess_stockfish_eval_blunder_and_zero_orphans() -> None:
    _split_disjoint_check("chess")
    spawned_pids: list[int] = []
    with ChessEnv(analysis_depth=8, opponent_depth=1, opponent_mode="stockfish", max_plies=16) as env:
        assert env.stockfish_pid is not None
        spawned_pids.append(env.stockfish_pid)

        # Mate-in-1 (Scholar's mate setup: Qxf7#).
        obs = env.reset(seed=0, split="train")
        _assert_crisp_rgb_png(obs.rgb_png_bytes, env.default_width, env.default_height)

        env.fixed_start_fen = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
        obs_mate = env.reset(seed=1, split="val")
        act_mate = env.oracle_step_action()
        assert act_mate is not None
        res_mate = env.step(act_mate)
        validate_reward_breakdown(res_mate.reward_breakdown, total_reward=res_mate.reward, non_negative=True)
        assert res_mate.is_legal is True
        assert res_mate.info["best_move"] == "h5f7"
        assert res_mate.info["chosen_move"] == "h5f7"
        assert res_mate.terminated is True and res_mate.event == "checkmate"
        assert res_mate.reward == pytest.approx(1.25)

        # Blunder vs best move check.
        env.fixed_start_fen = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
        obs_blunder = env.reset(seed=2, split="val")
        res_bl = env.step(move_to_action_batch(obs_blunder.state_id, Move.from_uci("h5h4")))
        assert res_bl.is_legal is True
        assert res_bl.reward < 1.0
        assert res_bl.info["wp_loss"] > 0.15

        # Illegal move returns 0.0 and is_legal=False.
        env.fixed_start_fen = START_FEN
        obs_ill = env.reset(seed=3, split="sealed_eval")
        res_ill = env.step(move_to_action_batch(obs_ill.state_id, Move.from_uci("e2e5")))
        assert res_ill.is_legal is False and res_ill.reward == 0.0

        # Single click selects piece without farming reward.
        sx, sy = square_center_px(12)  # e2
        res_sel = env.step(single_tick_batch(res_ill.obs.state_id, [MouseMoveAbs(sx, sy), MouseButton("left", "click")]))
        assert res_sel.is_legal is True and res_sel.event == "piece_selected" and res_sel.reward == 0.0

        # Promotion + click-to after selection works (e7->e8=r).
        env.fixed_start_fen = "8/4P2k/8/8/8/8/8/4K3 w - - 0 1"
        obs_pr = env.reset(seed=4, split="train")
        res_pr = env.step(move_to_action_batch(obs_pr.state_id, Move.from_uci("e7e8q")))
        assert res_pr.is_legal is True and res_pr.info["chosen_move"] == "e7e8q"

        # Oracle decisively beats random in mean per-step reward & WDL retention.
        env.fixed_start_fen = None
        env.opponent_mode = "stockfish"
        oracle_rewards: list[float] = []
        random_rewards: list[float] = []
        rng = random.Random(123)
        for ep in range(2):
            o = env.reset(seed=10 + ep, split="train")
            for _ in range(5):
                act = env.oracle_step_action()
                if act is None:
                    break
                r = env.step(act)
                oracle_rewards.append(r.reward)
                if r.terminated or r.truncated:
                    break
            o = env.reset(seed=10 + ep, split="train")
            for _ in range(5):
                mv = rng.choice(env.board.legal_moves())
                r = env.step(move_to_action_batch(o.state_id, mv))
                random_rewards.append(r.reward)
                o = r.obs
                if r.terminated or r.truncated:
                    break
        assert sum(oracle_rewards) / len(oracle_rewards) > sum(random_rewards) / len(random_rewards) + 0.15

    # Verify zero orphan Stockfish PIDs remain alive after closing.
    for pid in spawned_pids:
        ps = subprocess.run(["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True, check=False)
        stat = ps.stdout.strip()
        assert stat == "" or stat.startswith("Z"), f"Orphan Stockfish PID {pid} still alive (stat={stat!r})"


def test_connect4_rules_oracle_beats_random_and_replay() -> None:
    _split_disjoint_check("connect4")
    env = Connect4Env(oracle_depth=6, opponent_depth=3, opponent_mode="minimax")
    obs = env.reset(seed=3, split="train")
    _assert_crisp_rgb_png(obs.rgb_png_bytes, env.default_width, env.default_height)

    # Column click works.
    cx, cy = column_center_px(3)
    res_click = env.step(single_tick_batch(obs.state_id, [MouseMoveAbs(cx, cy), MouseButton("left", "click")]))
    validate_reward_breakdown(res_click.reward_breakdown, total_reward=res_click.reward, non_negative=True)
    assert res_click.is_legal is True and res_click.info["chosen_col"] == 4

    # Illegal key returns 0.0.
    res_bad = env.step(single_tick_batch(res_click.obs.state_id, [KeyState("9", "tap")]))
    assert res_bad.is_legal is False and res_bad.reward == 0.0

    # Gold oracle beats random decisively vs minimax_d3 opponent.
    oracle_wins = 0
    oracle_reward_sum = 0.0
    oracle_steps = 0
    random_wins = 0
    random_reward_sum = 0.0
    random_steps = 0
    rng = random.Random(99)
    n_eps = 6
    for ep in range(n_eps):
        o = env.reset(seed=ep, split="val")
        rec = ReplayRecorder(o)
        while True:
            act = env.oracle_step_action()
            assert act is not None
            r = env.step(act)
            validate_reward_breakdown(r.reward_breakdown, total_reward=r.reward, non_negative=True)
            assert r.info["regret"] == 0
            rec.record(act, r)
            oracle_reward_sum += r.reward
            oracle_steps += 1
            if r.terminated:
                if r.info["winner"] == 1:
                    oracle_wins += 1
                break
        if ep == 0:
            assert replay_episode(env, rec.build()) is True

        o = env.reset(seed=ep, split="val")
        while True:
            legal = [c for c in range(7) if (env._mask & (1 << (c * 7 + 5))) == 0]
            r = env.step(single_tick_batch(o.state_id, [KeyState(str(rng.choice(legal) + 1), "tap")]))
            random_reward_sum += r.reward
            random_steps += 1
            o = r.obs
            if r.terminated:
                if r.info["winner"] == 1:
                    random_wins += 1
                break

    assert oracle_wins > random_wins, f"oracle_wins={oracle_wins} random_wins={random_wins}"
    assert (oracle_reward_sum / oracle_steps) > (random_reward_sum / random_steps) + 0.25


def test_sudoku_uniqueness_oracle_solve_and_conflicts() -> None:
    _split_disjoint_check("sudoku")
    for diff in ("easy", "medium", "hard"):
        puzzle, sol = generate_unique_puzzle(random.Random(2026), diff)
        assert count_solutions(puzzle, limit=2) == 1
        assert all(puzzle[i] == 0 or puzzle[i] == sol[i] for i in range(81))

    env = SudokuEnv(difficulty="easy")
    obs = env.reset(seed=1, split="train")
    _assert_crisp_rgb_png(obs.rgb_png_bytes, env.default_width, env.default_height)

    # Overwriting a given is rejected with is_legal=False and reward=0.0.
    given_idx = next(i for i, g in enumerate(env._givens) if g)
    gx, gy = cell_center_px(given_idx)
    res_gv = env.step(
        action_seq_batch(
            obs.state_id,
            [
                (0, [MouseMoveAbs(gx, gy), MouseButton("left", "click")]),
                (0, [KeyState("5", "tap")]),
            ],
        )
    )
    assert res_gv.is_legal is False and res_gv.event == "overwrite_given" and res_gv.reward == 0.0

    # Wrong digit yields 0.0 and erase_wrong recovers 0.15.
    empty_idx = next(i for i, v in enumerate(env._grid) if v == 0)
    wrong_digit = 1 if env._solution[empty_idx] != 1 else 2
    ex, ey = cell_center_px(empty_idx)
    res_wr = env.step(
        action_seq_batch(
            res_gv.obs.state_id,
            [
                (0, [MouseMoveAbs(ex, ey), MouseButton("left", "click")]),
                (0, [KeyState(str(wrong_digit), "tap")]),
            ],
        )
    )
    assert res_wr.is_legal is True and res_wr.reward == 0.0
    res_er = env.step(single_tick_batch(res_wr.obs.state_id, [KeyState("Backspace", "tap")]))
    assert res_er.event == "erase_wrong" and res_er.reward == pytest.approx(0.15)

    # Gold oracle solves entire puzzle with 100% legal positive steps and exact replay.
    obs0 = env.reset(seed=5, split="sealed_eval")
    rec = ReplayRecorder(obs0)
    steps = 0
    while True:
        act = env.oracle_step_action()
        assert act is not None
        validate_game_control_args(act, width=env.default_width, height=env.default_height, expected_state_id=obs0.state_id)
        r = env.step(act)
        validate_reward_breakdown(r.reward_breakdown, total_reward=r.reward, non_negative=True)
        assert r.is_legal is True and r.reward >= 0.75
        rec.record(act, r)
        obs0 = r.obs
        steps += 1
        if r.terminated:
            assert r.event == "solved" and r.reward >= 1.25
            break
        assert steps <= 81
    assert replay_episode(env, rec.build()) is True


def test_generate_sample_pngs_and_check_all_4() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    # 2048 mid-game with rich colored tiles.
    e2048 = Game2048Env(expectimax_depth=2)
    e2048.reset(seed=7, split="train")
    obs_2048 = None
    for _ in range(45):
        act = e2048.oracle_step_action()
        if act is None:
            break
        res = e2048.step(act)
        obs_2048 = res.obs
        if res.terminated:
            break
    assert obs_2048 is not None
    (SAMPLE_DIR / "2048.png").write_bytes(obs_2048.rgb_png_bytes)
    _assert_crisp_rgb_png(obs_2048.rgb_png_bytes, 640, 512)

    # Chess mid-opening with highlighted last move and selected square.
    with ChessEnv(analysis_depth=8, opponent_depth=2, opponent_mode="stockfish") as ec:
        ec.fixed_start_fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
        ec.reset(seed=1, split="train")
        act = ec.oracle_step_action()
        assert act is not None
        res_c = ec.step(act)
        # Select a knight/bishop briefly so selection dots show cleanly on sample? Keep clean post-move frame with last-move highlight.
        (SAMPLE_DIR / "chess.png").write_bytes(res_c.obs.rgb_png_bytes)
        _assert_crisp_rgb_png(res_c.obs.rgb_png_bytes, 640, 512)

    # Connect-4 mid-game with red/yellow discs and last-move ring.
    ec4 = Connect4Env(oracle_depth=6, opponent_depth=3, opponent_mode="minimax")
    ec4.reset(seed=1, split="train")
    obs_c4 = None
    for _ in range(5):
        act = ec4.oracle_step_action()
        if act is None:
            break
        res_c4 = ec4.step(act)
        obs_c4 = res_c4.obs
        if res_c4.terminated:
            break
    assert obs_c4 is not None
    (SAMPLE_DIR / "connect4.png").write_bytes(obs_c4.rgb_png_bytes)
    _assert_crisp_rgb_png(obs_c4.rgb_png_bytes, 640, 512)

    # Sudoku mid-solve showing givens (dark), valid placements (blue), selected cell, and one visible conflict (red).
    es = SudokuEnv(difficulty="medium")
    es.reset(seed=3, split="train")
    for _ in range(6):
        act = es.oracle_step_action()
        assert act is not None
        res_s = es.step(act)
    # Place one wrong digit to illustrate conflict styling clearly in the sample frame.
    empty_i = next(i for i, v in enumerate(es._grid) if v == 0)
    r0, c0 = divmod(empty_i, 9)
    peer_val = next(es._grid[r0 * 9 + c] for c in range(9) if es._grid[r0 * 9 + c] != 0)
    ex, ey = cell_center_px(empty_i)
    res_s = es.step(
        action_seq_batch(
            res_s.obs.state_id,
            [
                (0, [MouseMoveAbs(ex, ey), MouseButton("left", "click")]),
                (0, [KeyState(str(peer_val), "tap")]),
            ],
        )
    )
    (SAMPLE_DIR / "sudoku.png").write_bytes(res_s.obs.rgb_png_bytes)
    _assert_crisp_rgb_png(res_s.obs.rgb_png_bytes, 640, 512)
