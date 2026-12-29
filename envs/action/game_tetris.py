"""SRS 7-bag Tetris RL environment with Pierre Dellacherie oracle and action_seq support."""

from __future__ import annotations

import math
import random
from collections import deque
from collections.abc import Mapping
from typing import Any

from PIL import Image, ImageDraw

from harness.env_base import (
    GameEnv,
    GameObs,
    Split,
    StepResult,
    derive_episode_seed,
    validate_split,
)
from harness.protocol import (
    ActionBatch,
    ActionTick,
    InputState,
    KeyState,
    ProtocolValidationError,
    canonicalize_key,
)

from ._common import (
    encode_png,
    load_font,
    text_size,
)

BOARD_W = 10
BOARD_H = 20
HIDDEN_ROWS = 2
TOTAL_H = BOARD_H + HIDDEN_ROWS

PIECE_NAMES = ("I", "O", "T", "S", "Z", "J", "L")

PIECE_COLORS: dict[str, tuple[int, int, int]] = {
    "I": (34, 211, 238),
    "O": (250, 204, 21),
    "T": (192, 132, 252),
    "S": (74, 222, 128),
    "Z": (248, 113, 113),
    "J": (96, 165, 250),
    "L": (251, 146, 60),
}

# Standard SRS rotation shapes as (dx, dy) inside spawn box (dy increases downward).
SRS_SHAPES: dict[str, tuple[tuple[tuple[int, int], ...], ...]] = {
    "I": (
        ((0, 1), (1, 1), (2, 1), (3, 1)),
        ((2, 0), (2, 1), (2, 2), (2, 3)),
        ((0, 2), (1, 2), (2, 2), (3, 2)),
        ((1, 0), (1, 1), (1, 2), (1, 3)),
    ),
    "O": (
        ((1, 0), (2, 0), (1, 1), (2, 1)),
        ((1, 0), (2, 0), (1, 1), (2, 1)),
        ((1, 0), (2, 0), (1, 1), (2, 1)),
        ((1, 0), (2, 0), (1, 1), (2, 1)),
    ),
    "T": (
        ((1, 0), (0, 1), (1, 1), (2, 1)),
        ((1, 0), (1, 1), (2, 1), (1, 2)),
        ((0, 1), (1, 1), (2, 1), (1, 2)),
        ((1, 0), (0, 1), (1, 1), (1, 2)),
    ),
    "S": (
        ((1, 0), (2, 0), (0, 1), (1, 1)),
        ((1, 0), (1, 1), (2, 1), (2, 2)),
        ((1, 1), (2, 1), (0, 2), (1, 2)),
        ((0, 0), (0, 1), (1, 1), (1, 2)),
    ),
    "Z": (
        ((0, 0), (1, 0), (1, 1), (2, 1)),
        ((2, 0), (1, 1), (2, 1), (1, 2)),
        ((0, 1), (1, 1), (1, 2), (2, 2)),
        ((1, 0), (0, 1), (1, 1), (0, 2)),
    ),
    "J": (
        ((0, 0), (0, 1), (1, 1), (2, 1)),
        ((1, 0), (2, 0), (1, 1), (1, 2)),
        ((0, 1), (1, 1), (2, 1), (2, 2)),
        ((1, 0), (1, 1), (0, 2), (1, 2)),
    ),
    "L": (
        ((2, 0), (0, 1), (1, 1), (2, 1)),
        ((1, 0), (1, 1), (1, 2), (2, 2)),
        ((0, 1), (1, 1), (2, 1), (0, 2)),
        ((0, 0), (1, 0), (1, 1), (1, 2)),
    ),
}

# Official SRS kick tables converted to +y-down row coordinates.
JLSTZ_KICKS: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {
    (0, 1): ((0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)),
    (1, 0): ((0, 0), (1, 0), (1, 1), (0, -2), (1, -2)),
    (1, 2): ((0, 0), (1, 0), (1, 1), (0, -2), (1, -2)),
    (2, 1): ((0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)),
    (2, 3): ((0, 0), (1, 0), (1, -1), (0, 2), (1, 2)),
    (3, 2): ((0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)),
    (3, 0): ((0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)),
    (0, 3): ((0, 0), (1, 0), (1, -1), (0, 2), (1, 2)),
}

I_KICKS: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {
    (0, 1): ((0, 0), (-2, 0), (1, 0), (-2, 1), (1, -2)),
    (1, 0): ((0, 0), (2, 0), (-1, 0), (2, -1), (-1, 2)),
    (1, 2): ((0, 0), (-1, 0), (2, 0), (-1, -2), (2, 1)),
    (2, 1): ((0, 0), (1, 0), (-2, 0), (1, 2), (-2, -1)),
    (2, 3): ((0, 0), (2, 0), (-1, 0), (2, -1), (-1, 2)),
    (3, 2): ((0, 0), (-2, 0), (1, 0), (-2, 1), (1, -2)),
    (3, 0): ((0, 0), (1, 0), (-2, 0), (1, 2), (-2, -1)),
    (0, 3): ((0, 0), (-1, 0), (2, 0), (-1, -2), (2, 1)),
}

LINE_SCORES = {0: 0, 1: 100, 2: 300, 3: 500, 4: 800}

# Pierre Dellacherie / El-Tetris heuristic weights.
W_LANDING_HEIGHT = -4.500158825082766
W_ERODED_CELLS = 3.4181268101392694
W_ROW_TRANS = -3.2178882868487753
W_COL_TRANS = -9.348695305445199
W_HOLES = -7.899265427351652
W_WELLS = -3.3855972247263626


def _collides(board: list[list[str | None]], piece: str, x: int, y: int, rot: int) -> bool:
    for dx, dy in SRS_SHAPES[piece][rot]:
        bx, by = x + dx, y + dy
        if bx < 0 or bx >= BOARD_W or by >= TOTAL_H:
            return True
        if by >= 0 and board[by][bx] is not None:
            return True
    return False


def _try_rotate(board: list[list[str | None]], piece: str, x: int, y: int, rot: int, delta: int) -> tuple[int, int, int] | None:
    if piece == "O":
        return (x, y, (rot + delta) % 4)
    nrot = (rot + delta) % 4
    kicks = I_KICKS[(rot, nrot)] if piece == "I" else JLSTZ_KICKS[(rot, nrot)]
    for kx, ky in kicks:
        nx, ny = x + kx, y + ky
        if not _collides(board, piece, nx, ny, nrot):
            return (nx, ny, nrot)
    return None


def _place_and_clear(board: list[list[str | None]], piece: str, x: int, y: int, rot: int) -> tuple[list[list[str | None]], int, int, float]:
    """Return (new_board, lines_cleared, eroded_piece_cells, landing_height)."""
    tmp = [row[:] for row in board]
    placed_rows: set[int] = set()
    piece_cells: list[tuple[int, int]] = []
    for dx, dy in SRS_SHAPES[piece][rot]:
        bx, by = x + dx, y + dy
        if 0 <= by < TOTAL_H and 0 <= bx < BOARD_W:
            tmp[by][bx] = piece
            placed_rows.add(by)
            piece_cells.append((bx, by))
    if not piece_cells:
        return (tmp, 0, 0, float(TOTAL_H))

    min_y = min(by for _, by in piece_cells)
    max_y = max(by for _, by in piece_cells)
    landing_height = ((TOTAL_H - max_y) + (TOTAL_H - min_y)) / 2.0

    full_rows = {r for r in range(TOTAL_H) if all(tmp[r][c] is not None for c in range(BOARD_W))}
    lines_cleared = len(full_rows)
    eroded_cells = lines_cleared * sum(1 for _, by in piece_cells if by in full_rows)

    kept = [tmp[r] for r in range(TOTAL_H) if r not in full_rows]
    cleared_board = [[None] * BOARD_W for _ in range(lines_cleared)] + kept
    return (cleared_board, lines_cleared, eroded_cells, landing_height)


def dellacherie_score(board: list[list[str | None]], piece: str, x: int, y: int, rot: int) -> tuple[float, dict[str, float]]:
    """Evaluate a locked placement with exact Pierre Dellacherie / El-Tetris features."""
    after, lines, eroded, landing_h = _place_and_clear(board, piece, x, y, rot)

    row_trans = 0
    for r in range(HIDDEN_ROWS, TOTAL_H):
        row = after[r]
        prev = True  # Left wall
        for c in range(BOARD_W):
            cur = row[c] is not None
            if cur != prev:
                row_trans += 1
            prev = cur
        if not prev:  # Right wall
            row_trans += 1

    col_trans = 0
    holes = 0
    for c in range(BOARD_W):
        prev = False
        seen_block = False
        for r in range(TOTAL_H):
            cur = after[r][c] is not None
            if cur != prev and r >= HIDDEN_ROWS:
                col_trans += 1
            if cur:
                seen_block = True
            elif seen_block and r >= HIDDEN_ROWS:
                holes += 1
            prev = cur
        if not prev:  # Floor
            col_trans += 1

    well_sums = 0
    for c in range(BOARD_W):
        depth = 0
        for r in range(HIDDEN_ROWS, TOTAL_H):
            if after[r][c] is None:
                left_filled = (c == 0) or (after[r][c - 1] is not None)
                right_filled = (c == BOARD_W - 1) or (after[r][c + 1] is not None)
                if left_filled and right_filled:
                    depth += 1
                    well_sums += depth
                else:
                    depth = 0
            else:
                depth = 0

    score = (
        W_LANDING_HEIGHT * landing_h
        + W_ERODED_CELLS * eroded
        + W_ROW_TRANS * row_trans
        + W_COL_TRANS * col_trans
        + W_HOLES * holes
        + W_WELLS * well_sums
    )
    feats = {
        "score": score,
        "lines_cleared": float(lines),
        "landing_height": float(landing_h),
        "eroded_cells": float(eroded),
        "row_transitions": float(row_trans),
        "col_transitions": float(col_trans),
        "holes": float(holes),
        "well_sums": float(well_sums),
    }
    return (score, feats)


def _reachable_placements(
    board: list[list[str | None]],
    piece: str,
    spawn_x: int = 3,
    spawn_y: int = 0,
    spawn_rot: int = 0,
    *,
    allow_fast_only: bool = False,
) -> list[tuple[int, int, int, float, dict[str, float], list[str]]]:
    """Find reachable locking placements and shortest key sequences via BFS."""
    if _collides(board, piece, spawn_x, spawn_y, spawn_rot):
        return []

    start = (spawn_x, spawn_y, spawn_rot)
    if allow_fast_only:
        # Fast direct rotate + slide + hard-drop enumeration for fallback checks.
        results = []
        seen_land: set[tuple[int, int, int]] = set()
        for rot in (0, 1, 2, 3):
            seq_rot: list[str] = []
            cur = (spawn_x, spawn_y, spawn_rot)
            if rot == 1:
                nxt = _try_rotate(board, piece, *cur, 1)
                if nxt is None:
                    continue
                cur = nxt
                seq_rot = ["ArrowUp"]
            elif rot == 2:
                n1 = _try_rotate(board, piece, *cur, 1)
                n2 = _try_rotate(board, piece, *n1, 1) if n1 else None
                if n2 is None:
                    continue
                cur = n2
                seq_rot = ["ArrowUp", "ArrowUp"]
            elif rot == 3:
                nxt = _try_rotate(board, piece, *cur, -1)
                if nxt is None:
                    continue
                cur = nxt
                seq_rot = ["z"]
            for dx in range(-5, 6):
                cx, cy, cr = cur
                seq = list(seq_rot)
                ok = True
                step_dir = -1 if dx < 0 else 1
                key = "ArrowLeft" if dx < 0 else "ArrowRight"
                for _ in range(abs(dx)):
                    if _collides(board, piece, cx + step_dir, cy, cr):
                        ok = False
                        break
                    cx += step_dir
                    seq.append(key)
                if not ok:
                    continue
                while not _collides(board, piece, cx, cy + 1, cr):
                    cy += 1
                if (cx, cy, cr) in seen_land:
                    continue
                seen_land.add((cx, cy, cr))
                sc, feats = dellacherie_score(board, piece, cx, cy, cr)
                results.append((cx, cy, cr, sc, feats, seq + ["Space"]))
        return results

    q = deque([start])
    parent: dict[tuple[int, int, int], tuple[tuple[int, int, int], str] | None] = {start: None}
    while q:
        x, y, rot = q.popleft()
        moves: list[tuple[tuple[int, int, int], str]] = []
        if not _collides(board, piece, x - 1, y, rot):
            moves.append(((x - 1, y, rot), "ArrowLeft"))
        if not _collides(board, piece, x + 1, y, rot):
            moves.append(((x + 1, y, rot), "ArrowRight"))
        r_cw = _try_rotate(board, piece, x, y, rot, 1)
        if r_cw is not None:
            moves.append((r_cw, "ArrowUp"))
        r_ccw = _try_rotate(board, piece, x, y, rot, -1)
        if r_ccw is not None:
            moves.append((r_ccw, "z"))
        if not _collides(board, piece, x, y + 1, rot):
            moves.append(((x, y + 1, rot), "ArrowDown"))

        for nxt, key in moves:
            if nxt not in parent:
                parent[nxt] = ((x, y, rot), key)
                q.append(nxt)

    def build_seq(state: tuple[int, int, int]) -> list[str]:
        raw: list[str] = []
        cur = state
        while parent[cur] is not None:
            prev, key = parent[cur]  # type: ignore[misc]
            raw.append(key)
            cur = prev
        raw.reverse()
        # Trim trailing ArrowDowns since Space hard-drops straight to the bottom if drop path is open.
        tx, ty, tr = state
        while raw and raw[-1] == "ArrowDown":
            # Keep soft drop only if the drop is tucked under an overhang.
            par_state = parent[state]
            if par_state is None:
                break
            px, py, pr = par_state[0]
            drop_y = py
            while not _collides(board, piece, px, drop_y + 1, pr):
                drop_y += 1
            if drop_y == ty:
                raw.pop()
                state = (px, py, pr)
            else:
                break
        return raw + ["Space"]

    # Collect unique grounded placements (prefer shortest sequence when tied).
    grounded: list[tuple[int, int, int, float, dict[str, float], list[str]]] = []
    for state in parent:
        x, y, rot = state
        if _collides(board, piece, x, y + 1, rot):
            sc, feats = dellacherie_score(board, piece, x, y, rot)
            seq = build_seq(state)
            # Cap action_seq cleanly to avoid absurdly long soft-drop micro-tick chains (>14 ticks).
            if len(seq) <= 16:
                grounded.append((x, y, rot, sc, feats, seq))
    if not grounded:
        return _reachable_placements(board, piece, spawn_x, spawn_y, spawn_rot, allow_fast_only=True)
    return grounded


class TetrisEnv(GameEnv):
    """Full SRS / 7-bag Tetris with Pierre Dellacherie oracle and micro-tick action_seq."""

    game_id = "tetris"
    default_width = 560
    default_height = 640
    tick_hz = 20
    visible_hud_fields = ("score", "lines", "level", "piece", "hold", "next", "step", "status", "split")

    def __init__(self, max_steps: int = 200, gravity_every_ticks: int = 4) -> None:
        self.max_steps = max_steps
        self.gravity_every_ticks = gravity_every_ticks
        self.cell_px = 28
        self.well_x0 = 20
        self.well_y0 = 54
        self.side_x0 = self.well_x0 + BOARD_W * self.cell_px + 22
        self.width = 560
        self.height = 640

        self.split: Split = "train"
        self._raw_seed = 0
        self.seed = 0
        self.rng = random.Random(0)
        self.board: list[list[str | None]] = []
        self.bag: list[str] = []
        self.active_piece = "T"
        self.px = 3
        self.py = 0
        self.prot = 0
        self.hold_piece: str | None = None
        self.hold_used = False
        self.score = 0
        self.lines = 0
        self.level = 1
        self.pieces_locked = 0
        self.last_clear = 0
        self.step_index = 0
        self.ticks_since_gravity = 0
        self.status = "playing"
        self._cached_best: tuple[float, dict[str, Any]] | None = None
        self._input = InputState()
        self._state_id = ""

    def _refill_bag(self) -> None:
        while len(self.bag) < 7:
            chunk = list(PIECE_NAMES)
            self.rng.shuffle(chunk)
            self.bag.extend(chunk)

    def _pop_piece(self) -> str:
        self._refill_bag()
        return self.bag.pop(0)

    @staticmethod
    def _spawn_y(piece: str) -> int:
        # Place every newly spawned SRS piece in the top visible rows of the well.
        return HIDDEN_ROWS - 1 if piece == "I" else HIDDEN_ROWS

    def _spawn_piece(self, piece: str) -> None:
        self.active_piece = piece
        self.px = 3
        self.py = self._spawn_y(piece)
        self.prot = 0
        self.ticks_since_gravity = 0
        self._cached_best = None
        if _collides(self.board, self.active_piece, self.px, self.py, self.prot):
            self.status = "loss"

    def _ghost_y(self) -> int:
        gy = self.py
        while not _collides(self.board, self.active_piece, self.px, gy + 1, self.prot):
            gy += 1
        return gy

    def _next_state_id(self) -> str:
        return f"tetris:{self.split}:{self._raw_seed}:s{self.step_index}"

    def _make_obs(self) -> GameObs:
        return GameObs(
            rgb_png_bytes=self.render_png(),
            width=self.width,
            height=self.height,
            state_id=self._state_id,
            game_id=self.game_id,
            visible_hud_note=self.visible_hud_note(),
            task_prompt=self.task_prompt(),
            step_index=self.step_index,
            vision_tier=self.vision_tier,
            split=self.split,
            seed=self._raw_seed,
            tick_ms=self._input.tick_ms,
            input_state=self._input.snapshot(),
        )

    def reset_state(self, seed: int = 0, split: str = "train") -> dict[str, Any]:
        self.split = validate_split(split)
        self._raw_seed = int(seed)
        self.seed = derive_episode_seed(self.game_id, self.split, self._raw_seed)
        self.rng = random.Random(self.seed)
        self.board = [[None] * BOARD_W for _ in range(TOTAL_H)]
        self.bag = []
        self.hold_piece = None
        self.hold_used = False
        self.score = 0
        self.lines = 0
        self.level = 1
        self.pieces_locked = 0
        self.last_clear = 0
        self.step_index = 0
        self.ticks_since_gravity = 0
        self.status = "playing"
        self._cached_best = None
        self._input = InputState()
        self._state_id = self._next_state_id()
        self._spawn_piece(self._pop_piece())
        return self._state_summary()

    def reset(self, seed: int, split: Split = "train") -> GameObs:
        self.reset_state(seed=seed, split=split)
        return self._make_obs()

    def oracle_step_action(self) -> dict[str, Any] | None:
        if self.status != "playing":
            return None
        spec = self.oracle_action_spec()
        keys = list(spec.get("keys") or ["Space"])[:16]
        ticks = [ActionTick(dt_ms=50, actions=(KeyState(key=canonicalize_key(k), state="tap"),)) for k in keys]
        return ActionBatch(state_id=self._state_id, ticks=tuple(ticks)).to_dict()

    def step(self, action_batch: ActionBatch | Mapping[str, Any]) -> StepResult:
        try:
            batch = self.coerce_batch(
                action_batch,
                width=self.width,
                height=self.height,
                expected_state_id=self._state_id,
            )
        except ProtocolValidationError as exc:
            oracle_act = self.oracle_step_action()
            self.step_index += 1
            self._state_id = self._next_state_id()
            return StepResult(
                obs=self._make_obs(),
                reward=0.0,
                terminated=self.status != "playing",
                truncated=self.step_index >= self.max_steps and self.status == "playing",
                info=exc.to_tool_response(state_id=self._state_id),
                reward_breakdown={"placement_quality": 0.0, "line_bonus": 0.0},
                oracle_action=oracle_act,
                oracle_reward=1.0 if oracle_act is not None else 0.0,
                is_legal=False,
                event=f"protocol_error:{exc.code}",
            )

        oracle_act = self.oracle_step_action()
        self._input.apply_batch(batch, width=self.width, height=self.height)
        keys = [
            act.key
            for tick in batch.ticks
            for act in tick.actions
            if isinstance(act, KeyState) and act.state in ("down", "tap")
        ]
        res = self.apply_keys(keys if keys else ["noop"])
        self._state_id = self._next_state_id()
        bd = dict(res["reward_breakdown"])
        regret = float(bd.pop("regret", 0.0))
        return StepResult(
            obs=self._make_obs(),
            reward=float(res["reward"]),
            terminated=bool(res["terminated"]),
            truncated=bool(res["truncated"]),
            info={
                "regret": regret,
                "locked": bool(res.get("locked", False)),
                "oracle_placement": res["oracle_spec"].get("placement"),
                **res.get("state", self._state_summary()),
            },
            reward_breakdown=bd,
            oracle_action=oracle_act,
            oracle_reward=float(res["oracle_reward"]),
            is_legal=bool(res["is_legal"]),
            event=str(res["event"]),
        )

    def oracle_action_spec(self) -> dict[str, Any]:
        """Compute optimal reachable (x, y, rot, use_hold) and micro-tick key sequence."""
        if self.status != "playing":
            return {"keys": [], "score": 0.0, "use_hold": False, "placement": None}
        if self._cached_best is not None:
            return self._cached_best[1]

        best_score = -1e18
        best_spec: dict[str, Any] = {"keys": ["Space"], "score": best_score, "use_hold": False, "placement": (self.px, self._ghost_y(), self.prot)}

        # Current piece placements from current state.
        for x, y, rot, sc, feats, seq in _reachable_placements(self.board, self.active_piece, self.px, self.py, self.prot):
            if sc > best_score:
                best_score = sc
                best_spec = {
                    "keys": seq,
                    "score": sc,
                    "use_hold": False,
                    "piece": self.active_piece,
                    "placement": (x, y, rot),
                    "features": feats,
                }

        # Optional hold swap (only if hold wasn't used yet for this piece).
        if not self.hold_used:
            self._refill_bag()
            cand_piece = self.hold_piece if self.hold_piece is not None else self.bag[0]
            for x, y, rot, sc, feats, seq in _reachable_placements(self.board, cand_piece, 3, self._spawn_y(cand_piece), 0):
                if len(seq) + 1 <= 16 and sc > best_score + 1e-6:
                    best_score = sc
                    best_spec = {
                        "keys": ["c"] + seq,
                        "score": sc,
                        "use_hold": True,
                        "piece": cand_piece,
                        "placement": (x, y, rot),
                        "features": feats,
                    }

        self._cached_best = (best_score, best_spec)
        return best_spec

    def _lock_current_piece(self, oracle_best_score: float) -> tuple[float, dict[str, float], str]:
        placed_score, feats = dellacherie_score(self.board, self.active_piece, self.px, self.py, self.prot)
        self.board, lines_cleared, _, _ = _place_and_clear(self.board, self.active_piece, self.px, self.py, self.prot)
        self.last_clear = lines_cleared
        self.lines += lines_cleared
        self.score += LINE_SCORES[lines_cleared] * self.level
        self.level = 1 + (self.lines // 10)
        self.pieces_locked += 1
        self.hold_used = False

        # Non-negative placement quality mapped cleanly from regret relative to oracle optimum.
        regret = max(0.0, oracle_best_score - placed_score)
        quality = max(0.0, min(1.0, math.exp(-max(0.0, min(50.0, regret / 20.0)))))
        line_bonus = min(0.40, 0.10 * lines_cleared)
        total = round(quality + line_bonus, 6)

        next_piece = self._pop_piece()
        self._spawn_piece(next_piece)
        event = f"lock_clear_{lines_cleared}" if lines_cleared > 0 else "lock_piece"
        if self.status == "loss":
            event = "top_out"
        return (
            total,
            {
                "placement_quality": round(quality, 6),
                "line_bonus": round(line_bonus, 6),
                "regret": round(regret, 6),
            },
            event,
        )

    def apply_keys(self, keys: list[str]) -> dict[str, Any]:
        """Execute a sequence of micro-tick Tetris keys in one VLM turn."""
        self.step_index += 1
        if self.status != "playing":
            return {
                "reward": 0.0,
                "reward_breakdown": {"placement_quality": 0.0, "line_bonus": 0.0, "regret": 0.0},
                "terminated": True,
                "truncated": False,
                "is_legal": False,
                "event": "already_terminal",
                "oracle_reward": 0.0,
                "oracle_spec": self.oracle_action_spec(),
                "state": self._state_summary(),
            }

        oracle_spec = self.oracle_action_spec()
        oracle_best = float(oracle_spec["score"])
        oracle_lines = int(oracle_spec.get("features", {}).get("lines_cleared", 0))
        oracle_reward = round(1.0 + min(0.40, 0.10 * oracle_lines), 6)

        locked = False
        lock_reward = 0.0
        breakdown = {"placement_quality": 0.0, "line_bonus": 0.0, "regret": 0.0}
        events: list[str] = []
        valid_any = False
        moved_any = False

        for raw_key in keys[:16]:
            k = raw_key.strip().lower()
            if k in ("left", "arrowleft", "a"):
                valid_any = True
                if not _collides(self.board, self.active_piece, self.px - 1, self.py, self.prot):
                    self.px -= 1
                    moved_any = True
            elif k in ("right", "arrowright", "d"):
                valid_any = True
                if not _collides(self.board, self.active_piece, self.px + 1, self.py, self.prot):
                    self.px += 1
                    moved_any = True
            elif k in ("up", "arrowup", "x", "w"):
                valid_any = True
                res = _try_rotate(self.board, self.active_piece, self.px, self.py, self.prot, 1)
                if res is not None:
                    self.px, self.py, self.prot = res
                    moved_any = True
            elif k in ("z", "control", "ctrl", "q"):
                valid_any = True
                res = _try_rotate(self.board, self.active_piece, self.px, self.py, self.prot, -1)
                if res is not None:
                    self.px, self.py, self.prot = res
                    moved_any = True
            elif k in ("c", "shift", "h"):
                valid_any = True
                if not self.hold_used:
                    self.hold_used = True
                    moved_any = True
                    if self.hold_piece is None:
                        self.hold_piece = self.active_piece
                        self._spawn_piece(self._pop_piece())
                    else:
                        self.hold_piece, nxt = self.active_piece, self.hold_piece
                        self._spawn_piece(nxt)
                    events.append("hold")
                    if self.status != "playing":
                        break
            elif k in ("down", "arrowdown", "s"):
                valid_any = True
                if not _collides(self.board, self.active_piece, self.px, self.py + 1, self.prot):
                    self.py += 1
                    self.score += 1
                    moved_any = True
                else:
                    lock_reward, breakdown, ev = self._lock_current_piece(oracle_best)
                    events.append(ev)
                    locked = True
                    break
            elif k in ("space", " ", "hard_drop"):
                valid_any = True
                moved_any = True
                gy = self._ghost_y()
                self.score += 2 * (gy - self.py)
                self.py = gy
                lock_reward, breakdown, ev = self._lock_current_piece(oracle_best)
                events.append(ev)
                locked = True
                break
            elif k in ("noop", "wait"):
                valid_any = True
            else:
                events.append(f"unknown_key:{k}")

        # Gentle gravity tick if turn didn't lock.
        if not locked and self.status == "playing":
            self.ticks_since_gravity += 1
            if self.ticks_since_gravity >= max(2, self.gravity_every_ticks - (self.level // 4)):
                self.ticks_since_gravity = 0
                if not _collides(self.board, self.active_piece, self.px, self.py + 1, self.prot):
                    self.py += 1
                else:
                    lock_reward, breakdown, ev = self._lock_current_piece(oracle_best)
                    events.append(ev)
                    locked = True

        # Non-locking positioning steps receive tiny neutral shaping (0.02 if valid progress).
        if not locked:
            if valid_any and moved_any:
                total_reward = 0.02
                breakdown = {"placement_quality": 0.02, "line_bonus": 0.0, "regret": 0.0}
            else:
                total_reward = 0.0
                breakdown = {"placement_quality": 0.0, "line_bonus": 0.0, "regret": 0.0}
        else:
            total_reward = lock_reward

        terminated = self.status == "loss"
        truncated = (not terminated) and (self.step_index >= self.max_steps)
        return {
            "reward": total_reward,
            "reward_breakdown": breakdown,
            "terminated": terminated,
            "truncated": truncated,
            "is_legal": valid_any,
            "event": events[-1] if events else ("move" if moved_any else "noop"),
            "oracle_reward": oracle_reward,
            "oracle_spec": oracle_spec,
            "locked": locked,
            "state": self._state_summary(),
        }

    def _state_summary(self) -> dict[str, Any]:
        self._refill_bag()
        return {
            "score": self.score,
            "lines": self.lines,
            "level": self.level,
            "piece": self.active_piece,
            "hold": self.hold_piece or "NONE",
            "next": list(self.bag[:3]),
            "pieces_locked": self.pieces_locked,
            "last_clear": self.last_clear,
            "step": self.step_index,
            "status": self.status,
            "split": self.split,
            "seed": self.seed,
        }

    def _draw_mini_piece(self, draw: ImageDraw.ImageDraw, piece: str, bx: int, by: int, bw: int, bh: int, cell: int = 18) -> None:
        coords = SRS_SHAPES[piece][0]
        xs = [dx for dx, _ in coords]
        ys = [dy for _, dy in coords]
        pw = (max(xs) - min(xs) + 1) * cell
        ph = (max(ys) - min(ys) + 1) * cell
        ox = bx + (bw - pw) // 2 - min(xs) * cell
        oy = by + (bh - ph) // 2 - min(ys) * cell
        col = PIECE_COLORS[piece]
        hi = tuple(min(255, v + 55) for v in col)
        lo = tuple(max(0, v - 65) for v in col)
        for dx, dy in coords:
            x0, y0 = ox + dx * cell, oy + dy * cell
            x1, y1 = x0 + cell - 2, y0 + cell - 2
            draw.rectangle([x0, y0, x1, y1], fill=col, outline=lo, width=1)
            draw.line([x0 + 1, y0 + 1, x1 - 1, y0 + 1], fill=hi, width=2)

    def render_image(self) -> Image.Image:
        img = Image.new("RGB", (self.width, self.height), (15, 20, 32))
        draw = ImageDraw.Draw(img)

        f_title = load_font(18, mono=True, bold=True)
        f_hud = load_font(15, mono=True, bold=True)
        f_lbl = load_font(13, mono=True, bold=True)
        f_sub = load_font(12, mono=True, bold=False)

        # Header bar
        draw.rectangle([0, 0, self.width, 40], fill=(10, 14, 24))
        draw.line([0, 39, self.width, 39], fill=(51, 65, 85), width=2)
        draw.text((20, 10), "TETRIS SRS", font=f_title, fill=(241, 245, 249))
        draw.text((168, 13), "A/D Move  Up/Z Rot  C Hold  Space Drop", font=f_sub, fill=(148, 163, 184))
        st_lbl = self.status.upper()
        st_col = (248, 113, 113) if self.status == "loss" else (74, 222, 128)
        sw, _ = text_size(draw, st_lbl, f_lbl)
        draw.text((self.width - sw - 18, 12), st_lbl, font=f_lbl, fill=st_col)

        # Well background and grid lines
        well_w = BOARD_W * self.cell_px
        well_h = BOARD_H * self.cell_px
        draw.rectangle(
            [self.well_x0 - 3, self.well_y0 - 3, self.well_x0 + well_w + 2, self.well_y0 + well_h + 2],
            fill=(11, 17, 29),
            outline=(100, 116, 139),
            width=3,
        )
        for r in range(BOARD_H):
            y = self.well_y0 + r * self.cell_px
            draw.line([self.well_x0, y, self.well_x0 + well_w, y], fill=(27, 38, 59), width=1)
        for c in range(BOARD_W):
            x = self.well_x0 + c * self.cell_px
            draw.line([x, self.well_y0, x, self.well_y0 + well_h], fill=(27, 38, 59), width=1)

        def draw_cell(gx: int, gy_vis: int, col: tuple[int, int, int], outline_only: bool = False) -> None:
            if not (0 <= gx < BOARD_W and 0 <= gy_vis < BOARD_H):
                return
            x0 = self.well_x0 + gx * self.cell_px + 1
            y0 = self.well_y0 + gy_vis * self.cell_px + 1
            x1 = x0 + self.cell_px - 3
            y1 = y0 + self.cell_px - 3
            if outline_only:
                draw.rectangle([x0 + 1, y0 + 1, x1 - 1, y1 - 1], outline=col, width=2)
                return
            hi = tuple(min(255, v + 60) for v in col)
            lo = tuple(max(0, v - 70) for v in col)
            draw.rectangle([x0, y0, x1, y1], fill=col, outline=lo, width=1)
            draw.line([x0 + 1, y0 + 1, x1 - 1, y0 + 1], fill=hi, width=2)
            draw.line([x0 + 1, y0 + 1, x0 + 1, y1 - 1], fill=hi, width=2)

        # Locked cells
        for r in range(HIDDEN_ROWS, TOTAL_H):
            for c in range(BOARD_W):
                val = self.board[r][c]
                if val is not None:
                    draw_cell(c, r - HIDDEN_ROWS, PIECE_COLORS[val])

        # Ghost piece
        if self.status == "playing":
            gy = self._ghost_y()
            gcol = tuple(int(v * 0.55) for v in PIECE_COLORS[self.active_piece])
            for dx, dy in SRS_SHAPES[self.active_piece][self.prot]:
                draw_cell(self.px + dx, gy + dy - HIDDEN_ROWS, gcol, outline_only=True)
            # Active piece
            acol = PIECE_COLORS[self.active_piece]
            for dx, dy in SRS_SHAPES[self.active_piece][self.prot]:
                draw_cell(self.px + dx, self.py + dy - HIDDEN_ROWS, acol)

        # Right sidebar HUD
        self._refill_bag()
        sx = self.side_x0
        sw_box = self.width - sx - 20

        # HOLD box
        draw.rectangle([sx, 54, sx + sw_box, 146], fill=(22, 30, 48), outline=(71, 85, 105), width=2)
        draw.text((sx + 10, 61), "HOLD (C)", font=f_lbl, fill=(148, 163, 184))
        if self.hold_piece is not None:
            self._draw_mini_piece(draw, self.hold_piece, sx + 10, 82, sw_box - 20, 56, cell=20)
        else:
            draw.text((sx + 14, 102), "EMPTY", font=f_sub, fill=(100, 116, 139))

        # NEXT queue (3 pieces)
        draw.rectangle([sx, 160, sx + sw_box, 378], fill=(22, 30, 48), outline=(71, 85, 105), width=2)
        draw.text((sx + 10, 168), "NEXT", font=f_lbl, fill=(148, 163, 184))
        for i in range(3):
            self._draw_mini_piece(draw, self.bag[i], sx + 10, 190 + i * 60, sw_box - 20, 54, cell=18)

        # Numeric HUD panel
        draw.rectangle([sx, 392, sx + sw_box, 614], fill=(22, 30, 48), outline=(71, 85, 105), width=2)
        metrics = [
            ("SCORE", f"{self.score}"),
            ("LINES", f"{self.lines}"),
            ("LEVEL", f"{self.level}"),
            ("PIECE", f"{self.active_piece} ({self.px},{self.py}) R{self.prot}"),
            ("LAST CLR", f"{self.last_clear}"),
            ("STEP", f"{self.step_index}"),
            ("SPLIT", f"{self.split}"),
        ]
        yy = 406
        for k, v in metrics:
            draw.text((sx + 12, yy), k, font=f_sub, fill=(148, 163, 184))
            vw, _ = text_size(draw, v, f_hud)
            draw.text((sx + sw_box - vw - 12, yy - 2), v, font=f_hud, fill=(241, 245, 249))
            yy += 29

        return img

    def render_png(self) -> bytes:
        return encode_png(self.render_image())

    def visible_hud_note(self) -> str:
        return (
            "All state is visible in pixels: 10x20 well with colored locked blocks, active piece, "
            "outlined ghost drop target, HOLD box, NEXT 3 queue, SCORE, LINES, LEVEL, PIECE coords/rot, "
            "LAST CLR, STEP, STATUS, and split."
        )

    def task_prompt(self) -> str:
        return (
            "Play SRS Tetris. Inspect the 10x20 well, active piece, ghost landing, HOLD box, and NEXT queue. "
            "Use key_state or action_seq micro-ticks (ArrowLeft/ArrowRight move, ArrowUp CW rotate, z CCW rotate, "
            "c hold, ArrowDown soft drop, Space hard drop) to clear lines while avoiding holes, tall stacks, and wells."
        )
