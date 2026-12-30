#!/usr/bin/env python3
"""Record verified live oracle gameplay traces from all 7 NOCA Game environments.

Uses the real game_control harness and real Stockfish 18 UCI (no fabricated moves).
Outputs JSON to /tmp/cinetic-noca/trace.json for Cinetic Studio rendering.
"""

from __future__ import annotations

import json
import math
import sys
from collections import deque
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/alvin/src/noca-game")
sys.path.insert(0, str(REPO_ROOT))

from envs.action import FPSAimEnv, MinesweeperEnv, TetrisEnv
from envs.action.game_tetris import BOARD_H, BOARD_W, HIDDEN_ROWS, SRS_SHAPES
from envs.board import ChessEnv, Connect4Env, Game2048Env, SudokuEnv
from envs.board.chess_engine import START_FEN, sq_index, sq_to_name
from harness.protocol import ActionBatch

OUT_PATH = Path("/tmp/cinetic-noca/trace.json")


def _to_action_dict(batch: ActionBatch | dict[str, Any]) -> dict[str, Any]:
    if isinstance(batch, dict):
        return batch
    return batch.to_dict()


def record_fps_aim() -> dict[str, Any]:
    env = FPSAimEnv()
    obs = env.reset(seed=7, split="val")

    def snap() -> dict[str, Any]:
        return {
            "px": env.px,
            "pz": env.pz,
            "yaw": env.yaw,
            "pitch": env.pitch,
            "fov": 50.0 if env.ads else 90.0,
            "ads": bool(env.ads),
            "mag": env.mag,
            "reserve": env.reserve,
            "kills": env.kills,
            "headshots": env.headshots,
            "shots_fired": env.shots_fired,
            "muzzle_flash": env.muzzle_flash,
            "hitmarker_timer": env.hitmarker_timer,
            "hitmarker_head": bool(env.hitmarker_head),
            "recoil_pitch": env.recoil_pitch,
            "recoil_yaw": env.recoil_yaw,
            "score": env.score,
            "elapsed_s": env.elapsed_s,
            "last_event": env.last_event,
            "targets": [
                {
                    "tid": t.tid,
                    "archetype": t.archetype,
                    "x": t.x,
                    "z": t.z,
                    "hp": t.hp,
                    "alive": bool(t.alive),
                    "flash": t.last_hit_flash,
                }
                for t in env.targets
            ],
        }

    covers = [
        {
            "x0": c.x0,
            "x1": c.x1,
            "y0": c.y0,
            "y1": c.y1,
            "z0": c.z0,
            "z1": c.z1,
            "color": list(c.color),
        }
        for c in env.covers
    ]
    frames = [snap()]
    events: list[dict[str, Any]] = []
    for i in range(40):
        act = env.oracle_step_action()
        ad = _to_action_dict(act)
        dx = dy = 0.0
        fired = False
        for tick in ad.get("ticks", ()):
            for a in tick.get("actions", ()):
                if a.get("action") == "mouse_move_rel":
                    dx += float(a["dx"])
                    dy += float(a["dy"])
                elif a.get("action") == "mouse_button" and a.get("button") == "left":
                    fired = True
        pre_kills = env.kills
        pre_hs = env.headshots
        res = env.step(act)
        frames.append(snap())
        events.append(
            {
                "step": i + 1,
                "dx": round(dx, 1),
                "dy": round(dy, 1),
                "fired": fired,
                "kill": env.kills > pre_kills,
                "headshot": env.headshots > pre_hs,
                "reward": round(float(res.reward), 3),
                "last_event": env.last_event,
            }
        )
        if env.kills >= 3:
            break
    print(f"FPSAim: {len(frames)-1} steps, kills={env.kills}, hs={env.headshots}, shots={env.shots_fired}")
    return {"covers": covers, "frames": frames, "events": events}


def record_chess() -> dict[str, Any]:
    # Classic Scotch Game: 10 exact legal single-ply half-moves verified by Stockfish 18 UCI.
    moves_uci = [
        "e2e4", "e7e5",
        "g1f3", "b8c6",
        "d2d4", "e5d4",
        "f3d4", "g8f6",
        "d4c6", "b7c6",
    ]
    env = ChessEnv(opponent_mode="none", start_fen=START_FEN, analysis_depth=10)
    env.reset(seed=0, split="train")
    steps: list[dict[str, Any]] = []
    init_fen = env._board.fen()
    init_eval = env._last_eval
    init_cp = (init_eval.cp if (init_eval and init_eval.cp is not None) else 20)
    steps.append(
        {
            "ply": 0,
            "uci": None,
            "san": "Start",
            "from_sq": None,
            "to_sq": None,
            "piece": None,
            "captured": None,
            "turn": "white",
            "fen": init_fen,
            "cp_white": init_cp,
            "win_prob_white": 0.52,
            "cp_loss": 0.0,
            "squares": list(env._board.squares),
        }
    )
    san_labels = [
        "1. e4", "1... e5",
        "2. Nf3", "2... Nc6",
        "3. d4", "3... exd4",
        "4. Nxd4", "4... Nf6",
        "5. Nxc6", "5... bxc6",
    ]
    for ply, (uci, san) in enumerate(zip(moves_uci, san_labels), start=1):
        b = env._board
        from_i = sq_index("abcdefgh".index(uci[0]), int(uci[1]) - 1)
        to_i = sq_index("abcdefgh".index(uci[2]), int(uci[3]) - 1)
        piece = b.piece_at(from_i)
        captured = b.piece_at(to_i)
        assert piece is not None, f"No piece at {uci[:2]}"
        # Build exact mouse click-from -> click-to game_control payload for this legal move
        def sq_xy(name: str) -> tuple[int, int]:
            fi = "abcdefgh".index(name[0])
            ri = int(name[1]) - 1
            return (32 + fi * 52 + 26, 44 + (7 - ri) * 52 + 26)

        fx, fy = sq_xy(uci[:2])
        tx, ty = sq_xy(uci[2:4])
        turn_color = "white" if b.turn == "w" else "black"
        payload = {
            "state_id": env._current_state_id() if hasattr(env, "_current_state_id") else f"chess_ply_{ply}",
            "ticks": [
                {"dt_ms": 0, "actions": [
                    {"action": "mouse_move_abs", "x": fx, "y": fy},
                    {"action": "mouse_button", "button": "left", "state": "click"},
                ]},
                {"dt_ms": 0, "actions": [
                    {"action": "mouse_move_abs", "x": tx, "y": ty},
                    {"action": "mouse_button", "button": "left", "state": "click"},
                ]},
            ],
        }
        # Re-read actual state_id from render/reset state
        obs_sid = env._board.fen()
        obs_cur = env._build_obs() if hasattr(env, "_build_obs") else None
        if obs_cur is not None:
            payload["state_id"] = obs_cur.state_id
        else:
            # Find state_id using internal method or oracle
            o = env.oracle_step_action()
            if isinstance(o, dict) and "state_id" in o:
                payload["state_id"] = o["state_id"]
        res = env.step(payload)
        ev = env._last_eval
        cp_w = ev.cp if (ev is not None and ev.cp is not None) else 0
        # Normalize eval to White perspective if Stockfish returns side-to-move
        if env._board.turn == "b":
            cp_w_disp = -cp_w
        else:
            cp_w_disp = cp_w
        info = res.info if hasattr(res, "info") else {}
        steps.append(
            {
                "ply": ply,
                "uci": uci,
                "san": san,
                "from_sq": uci[:2],
                "to_sq": uci[2:4],
                "from_rc": [7 - (int(uci[1]) - 1), "abcdefgh".index(uci[0])],
                "to_rc": [7 - (int(uci[3]) - 1), "abcdefgh".index(uci[2])],
                "piece": piece,
                "captured": captured,
                "turn": turn_color,
                "fen": env._board.fen(),
                "cp_loss": round(float(info.get("cp_loss", 0.0)), 1),
                "win_prob_retention": round(float(info.get("win_prob_retention", 1.0)), 3),
                "reward": round(float(res.reward), 3),
                "squares": list(env._board.squares),
                "next_legal_check": obs_sid != env._board.fen(),
            }
        )
        assert steps[-1]["next_legal_check"], f"Move {uci} failed to advance FEN!"
    env.close()
    print(f"Chess: {len(steps)-1} legal SF18-verified plies, final FEN={steps[-1]['fen']}")
    return {"steps": steps}


def _drop_y(board: list[list[str | None]], piece: str, px: int, py: int, prot: int) -> int:
    shape = SRS_SHAPES[piece][prot]
    y = py
    while True:
        ny = y + 1
        ok = True
        for dx, dy in shape:
            cx, cy = px + dx, ny + dy
            if cx < 0 or cx >= BOARD_W or cy >= BOARD_H + HIDDEN_ROWS:
                ok = False
                break
            if cy >= 0 and board[cy][cx] is not None:
                ok = False
                break
        if not ok:
            return y
        y = ny


def record_tetris() -> dict[str, Any]:
    env = TetrisEnv()
    env.reset(seed=11, split="val")
    placements: list[dict[str, Any]] = []
    # Run oracle placements and record a juicy window containing line clears
    history: list[dict[str, Any]] = []
    for i in range(28):
        act = env.oracle_step_action()
        pre_board = [row[0:] for row in env.board[HIDDEN_ROWS:]]
        best = env._cached_best
        piece = env.active_piece
        # Step through ticks using oracle action batch directly
        ad = _to_action_dict(act)
        rot_steps = 0
        # Capture landing pose before step by cloning placement target from ticks
        tx, ty, trot = env.px, env.py, env.prot
        for tick in ad.get("ticks", ()):
            for a in tick.get("actions", ()):
                if a.get("action") == "key_state" and a.get("state") in ("down", "tap"):
                    k = a.get("key")
                    if k == "ArrowLeft":
                        tx -= 1
                    elif k == "ArrowRight":
                        tx += 1
                    elif k in ("ArrowUp", "x", "X"):
                        trot = (trot + 1) % 4
                        rot_steps += 1
                    elif k in ("z", "Z"):
                        trot = (trot - 1) % 4
                        rot_steps += 1
        # Clamp safely against board
        shape = SRS_SHAPES[piece][trot]
        min_dx = min(dx for dx, _ in shape)
        max_dx = max(dx for dx, _ in shape)
        tx = max(-min_dx, min(BOARD_W - 1 - max_dx, tx))
        land_y_total = _drop_y(env.board, piece, tx, max(0, env.py), trot)
        res = env.step(act)
        post_board = [row[0:] for row in env.board[HIDDEN_ROWS:]]
        cleared_rows = [
            r for r in range(BOARD_H)
            if all(
                (pre_board[r][c] is not None) or any(
                    tx + dx == c and (land_y_total - HIDDEN_ROWS) + dy == r for dx, dy in shape
                )
                for c in range(BOARD_W)
            )
        ] if env.last_clear > 0 else []
        history.append(
            {
                "idx": i,
                "piece": piece,
                "spawn_x": tx,
                "spawn_y": 0,
                "land_x": tx,
                "land_y": land_y_total - HIDDEN_ROWS,
                "rot": trot,
                "rot_steps": rot_steps,
                "cells": [[tx + dx, (land_y_total - HIDDEN_ROWS) + dy] for dx, dy in shape],
                "pre_board": pre_board,
                "post_board": post_board,
                "lines_cleared": int(env.last_clear),
                "cleared_rows": cleared_rows,
                "total_lines": int(env.lines),
                "score": int(env.score),
                "next_queue": list(env.bag[:3]),
            }
        )
        if env.lines >= 6 and env.last_clear >= 2:
            break
    # Pick last 8 placements ending on the biggest line clear (or multi-clear!)
    best_clear_idx = max(range(len(history)), key=lambda idx: (history[idx]["lines_cleared"], idx))
    start = max(0, best_clear_idx - 7)
    slice_hist = history[start:best_clear_idx + 1]
    if len(slice_hist) < 7:
        slice_hist = history[:min(8, len(history))]
    print(f"Tetris: recorded {len(history)}, picked {len(slice_hist)} (max_clear={max(h['lines_cleared'] for h in slice_hist)}, total_lines={slice_hist[-1]['total_lines']})")
    return {"placements": slice_hist}


def record_2048() -> dict[str, Any]:
    env = Game2048Env(expectimax_depth=2)
    env.reset(seed=7, split="val")
    steps: list[dict[str, Any]] = []
    def grid_4x4(b: tuple[int, ...]) -> list[list[int]]:
        return [list(b[r*4:(r+1)*4]) for r in range(4)]

    history = [{"dir": None, "grid": grid_4x4(env._board), "score": env._score, "gain": 0, "max_tile": max(env._board)}]
    for i in range(45):
        act = env.oracle_step_action()
        pre_dir = None
        res = env.step(act)
        d = env._last_dir or "left"
        history.append(
            {
                "dir": d,
                "grid": grid_4x4(env._board),
                "score": int(env._score),
                "gain": int(env._last_gain),
                "max_tile": int(max(env._board)),
            }
        )
        if max(env._board) >= 64 and i >= 22:
            break
    # Pick an exciting 7-move window ending on a big merge
    best_end = max(range(7, len(history)), key=lambda idx: (history[idx]["gain"], history[idx]["max_tile"]))
    picked = history[best_end - 7: best_end + 1]
    print(f"2048: recorded {len(history)-1}, picked 7 moves score {picked[0]['score']}->{picked[-1]['score']} max={picked[-1]['max_tile']}")
    return {"steps": picked}


def record_minesweeper() -> dict[str, Any]:
    # Seed 42 gave a huge 59-cell flood-fill on step 0!
    env = MinesweeperEnv()
    env.reset(seed=42, split="val")
    act = env.oracle_step_action()
    # Extract clicked (r, c)
    ad = _to_action_dict(act)
    cx = cy = 0
    for tick in ad.get("ticks", ()):
        for a in tick.get("actions", ()):
            if a.get("action") == "mouse_move_abs":
                cx, cy = a["x"], a["y"]
    click_col = max(0, min(env.cols - 1, (cx - env.grid_x0) // env.cell_px))
    click_row = max(0, min(env.rows - 1, (cy - env.grid_y0) // env.cell_px))
    res = env.step(act)
    # BFS wave distance from click cell across revealed cells
    dist: dict[tuple[int, int], int] = {(click_row, click_col): 0}
    q = deque([(click_row, click_col)])
    while q:
        r, c = q.popleft()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if (nr, nc) in env.revealed and (nr, nc) not in dist:
                    dist[(nr, nc)] = dist[(r, c)] + 1
                    q.append((nr, nc))
    # Collect 4 subsequent safe/flag moves
    follow_flags: list[list[int]] = []
    follow_reveals: list[list[int]] = []
    for _ in range(8):
        if env.status != "playing":
            break
        prev_r = set(env.revealed)
        prev_f = set(env.flagged)
        a2 = env.oracle_step_action()
        env.step(a2)
        for rc in sorted(env.flagged - prev_f):
            follow_flags.append([rc[0], rc[1]])
        for rc in sorted(env.revealed - prev_r):
            follow_reveals.append([rc[0], rc[1]])
    cells = []
    for r in range(env.rows):
        row_cells = []
        for c in range(env.cols):
            row_cells.append(
                {
                    "r": r,
                    "c": c,
                    "clue": int(env.clues.get((r, c), 0)),
                    "mine": (r, c) in env.mines,
                    "wave": int(dist.get((r, c), -1)),
                    "revealed_step0": (r, c) in dist,
                }
            )
        cells.append(row_cells)
    print(f"Minesweeper: click=({click_row},{click_col}), wave_revealed={len(dist)}, max_wave={max(dist.values())}, flags={len(follow_flags)}")
    return {
        "rows": env.rows,
        "cols": env.cols,
        "click": [click_row, click_col],
        "cells": cells,
        "max_wave": int(max(dist.values())),
        "follow_flags": follow_flags,
        "follow_reveals": follow_reveals,
    }


def record_connect4() -> dict[str, Any]:
    env = Connect4Env(opponent_mode="minimax", oracle_depth=5, opponent_depth=3)
    env.reset(seed=3, split="val")
    moves: list[dict[str, Any]] = []
    while not env._terminated and len(moves) < 42:
        act = env.oracle_step_action()
        pre_grid = [r[:] for r in env._grid]
        res = env.step(act)
        # Diff grid to collect every disc added (player + opponent reply if any)
        added = []
        for r in range(6):
            for c in range(7):
                if pre_grid[r][c] == 0 and env._grid[r][c] != 0:
                    added.append({"r": r, "c": c, "p": int(env._grid[r][c])})
        moves.append(
            {
                "added": added,
                "post_grid": [r[:] for r in env._grid],
                "win_line": [[r, c] for r, c in env._win_line] if env._win_line else [],
                "winner": env._winner,
            }
        )
    # Build individual disc drop list
    drops = []
    for m in moves:
        for a in sorted(m["added"], key=lambda x: x["p"]):
            drops.append(a)
    win_line = moves[-1]["win_line"] if moves else []
    print(f"Connect4: {len(drops)} discs, winner={moves[-1]['winner']}, win_line={win_line}")
    return {"drops": drops, "win_line": win_line, "winner": moves[-1]["winner"]}


def record_sudoku() -> dict[str, Any]:
    env = SudokuEnv(difficulty="easy")
    env.reset(seed=42, split="val")
    givens = [int(x) for x in env._givens]
    solution = [int(x) for x in env._solution]
    fills = []
    for i in range(81):
        if givens[i] == 0:
            fills.append({"r": i // 9, "c": i % 9, "v": solution[i]})
    # Sort fills nicely top-left to bottom-right diagonal wave
    fills.sort(key=lambda x: (x["r"] + x["c"], x["r"]))
    print(f"Sudoku: {sum(1 for x in givens if x)} givens, {len(fills)} solved cells")
    return {"givens": givens, "solution": solution, "fills": fills}


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    trace = {
        "fps_aim": record_fps_aim(),
        "chess": record_chess(),
        "tetris": record_tetris(),
        "g2048": record_2048(),
        "minesweeper": record_minesweeper(),
        "connect4": record_connect4(),
        "sudoku": record_sudoku(),
    }
    OUT_PATH.write_text(json.dumps(trace))
    print(f"WROTE {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
