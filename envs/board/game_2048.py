"""2048 game environment with expectimax oracle and crisp pixel rendering."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import hashlib
import math
import random
from typing import Any

from PIL import Image, ImageDraw

from envs.board._render import draw_centered_text, draw_hud_panel, encode_png, load_font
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
    InputState,
    KeyState,
    MouseButton,
    MouseMoveAbs,
    ProtocolValidationError,
    single_tick_batch,
)

DIRS: tuple[str, ...] = ("up", "down", "left", "right")
DIR_KEYS: dict[str, str] = {
    "up": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
}
KEY_TO_DIR: dict[str, str] = {
    "ArrowUp": "up",
    "w": "up",
    "ArrowDown": "down",
    "s": "down",
    "ArrowLeft": "left",
    "a": "left",
    "ArrowRight": "right",
    "d": "right",
}

_TILE_COLORS: dict[int, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    0: ((205, 193, 180), (119, 110, 101)),
    2: ((238, 228, 218), (60, 52, 44)),
    4: ((237, 224, 200), (60, 52, 44)),
    8: ((242, 177, 121), (255, 255, 255)),
    16: ((245, 149, 99), (255, 255, 255)),
    32: ((246, 124, 95), (255, 255, 255)),
    64: ((246, 94, 59), (255, 255, 255)),
    128: ((237, 207, 114), (40, 35, 25)),
    256: ((237, 204, 97), (40, 35, 25)),
    512: ((237, 200, 80), (40, 35, 25)),
    1024: ((237, 197, 63), (25, 22, 16)),
    2048: ((237, 194, 46), (255, 255, 255)),
}

Board = tuple[int, ...]


def _slide_row_left(row: tuple[int, int, int, int]) -> tuple[tuple[int, int, int, int], int, int]:
    nz = [v for v in row if v]
    out: list[int] = []
    gain = 0
    merges = 0
    i = 0
    while i < len(nz):
        if i + 1 < len(nz) and nz[i] == nz[i + 1]:
            merged = nz[i] * 2
            out.append(merged)
            gain += merged
            merges += 1
            i += 2
        else:
            out.append(nz[i])
            i += 1
    while len(out) < 4:
        out.append(0)
    return (out[0], out[1], out[2], out[3]), gain, merges


@lru_cache(maxsize=None)
def _slide_row_cached(row: tuple[int, int, int, int]) -> tuple[tuple[int, int, int, int], int, int]:
    return _slide_row_left(row)


def apply_move(board: Board, direction: str) -> tuple[Board, int, int, bool]:
    """Return (new_board, score_gain, merge_count, changed)."""
    out = [0] * 16
    total_gain = 0
    total_merges = 0
    if direction == "left":
        for r in range(4):
            row = (board[4 * r], board[4 * r + 1], board[4 * r + 2], board[4 * r + 3])
            nrow, g, m = _slide_row_cached(row)
            out[4 * r : 4 * r + 4] = nrow
            total_gain += g
            total_merges += m
    elif direction == "right":
        for r in range(4):
            row = (board[4 * r + 3], board[4 * r + 2], board[4 * r + 1], board[4 * r])
            nrow, g, m = _slide_row_cached(row)
            out[4 * r : 4 * r + 4] = nrow[::-1]
            total_gain += g
            total_merges += m
    elif direction == "up":
        for c in range(4):
            col = (board[c], board[4 + c], board[8 + c], board[12 + c])
            ncol, g, m = _slide_row_cached(col)
            for r in range(4):
                out[4 * r + c] = ncol[r]
            total_gain += g
            total_merges += m
    elif direction == "down":
        for c in range(4):
            col = (board[12 + c], board[8 + c], board[4 + c], board[c])
            ncol, g, m = _slide_row_cached(col)
            for r in range(4):
                out[4 * (3 - r) + c] = ncol[r]
            total_gain += g
            total_merges += m
    else:
        raise ValueError(f"Unknown direction {direction!r}.")
    new_board = tuple(out)
    return new_board, total_gain, total_merges, new_board != board


def legal_directions(board: Board) -> list[str]:
    return [d for d in DIRS if apply_move(board, d)[3]]


def _log_tile(v: int) -> float:
    return math.log2(v) if v > 0 else 0.0


def evaluate_board(board: Board) -> float:
    """Exact monotonicity + corner-anchor + empty-cell + merge-potential heuristic."""
    empties = 0
    max_val = 0
    max_idx = 0
    mono_score = 0.0
    merge_potential = 0.0

    for i, v in enumerate(board):
        if v == 0:
            empties += 1
        elif v > max_val:
            max_val = v
            max_idx = i

    logs = [_log_tile(v) for v in board]

    for r in range(4):
        inc = 0.0
        dec = 0.0
        for c in range(3):
            a = logs[4 * r + c]
            b = logs[4 * r + c + 1]
            if a > b:
                dec += a - b
            else:
                inc += b - a
            va = board[4 * r + c]
            vb = board[4 * r + c + 1]
            if va and va == vb:
                merge_potential += logs[4 * r + c]
        mono_score -= min(inc, dec)

    for c in range(4):
        inc = 0.0
        dec = 0.0
        for r in range(3):
            a = logs[4 * r + c]
            b = logs[4 * (r + 1) + c]
            if a > b:
                dec += a - b
            else:
                inc += b - a
            va = board[4 * r + c]
            vb = board[4 * (r + 1) + c]
            if va and va == vb:
                merge_potential += logs[4 * r + c]
        mono_score -= min(inc, dec)

    # Smoothness penalizes large jumps between adjacent occupied cells.
    smoothness = 0.0
    for r in range(4):
        for c in range(4):
            a = logs[4 * r + c]
            if a == 0.0:
                continue
            if c + 1 < 4 and logs[4 * r + c + 1] > 0.0:
                smoothness -= abs(a - logs[4 * r + c + 1])
            if r + 1 < 4 and logs[4 * (r + 1) + c] > 0.0:
                smoothness -= abs(a - logs[4 * (r + 1) + c])

    corner_bonus = 0.0
    if max_idx in (0, 3, 12, 15):
        corner_bonus = 2.5 * _log_tile(max_val)

    # Prefer top-left snake order slightly to break corner symmetries consistently.
    snake_weights = (
        15, 14, 13, 12,
        8, 9, 10, 11,
        7, 6, 5, 4,
        0, 1, 2, 3,
    )
    snake = sum(board[i] * snake_weights[i] for i in range(16)) * 0.002

    return (
        2.7 * empties
        + 1.4 * mono_score
        + 0.45 * smoothness
        + 1.2 * merge_potential
        + corner_bonus
        + snake
    )


def _expectimax_chance(board: Board, depth: int, score_acc: float) -> float:
    if depth <= 0:
        return evaluate_board(board) + 0.08 * score_acc
    empty_idxs = [i for i, v in enumerate(board) if v == 0]
    if not empty_idxs:
        return evaluate_board(board) + 0.08 * score_acc
    # Cap sampled empty cells only when branching is huge so CPU depth-3 stays responsive.
    if depth >= 2 and len(empty_idxs) > 6:
        sample = empty_idxs[:6]
    else:
        sample = empty_idxs
    total = 0.0
    for idx in sample:
        b2 = list(board)
        b2[idx] = 2
        v2 = _expectimax_max(tuple(b2), depth - 1, score_acc)
        b4 = list(board)
        b4[idx] = 4
        v4 = _expectimax_max(tuple(b4), depth - 1, score_acc)
        total += 0.9 * v2 + 0.1 * v4
    return total / len(sample)


def _expectimax_max(board: Board, depth: int, score_acc: float) -> float:
    best = -1e18
    moved = False
    for d in DIRS:
        nb, gain, _merges, changed = apply_move(board, d)
        if not changed:
            continue
        moved = True
        if depth <= 0:
            val = evaluate_board(nb) + 0.08 * (score_acc + gain)
        else:
            val = _expectimax_chance(nb, depth, score_acc + gain)
        if val > best:
            best = val
    if not moved:
        return -500.0 + evaluate_board(board) + 0.08 * score_acc
    return best


def expectimax_score_actions(board: Board, *, depth: int = 2) -> tuple[str | None, dict[str, float]]:
    """Evaluate every legal direction using depth-2/3 expectimax."""
    scores: dict[str, float] = {}
    for d in DIRS:
        nb, gain, _merges, changed = apply_move(board, d)
        if not changed:
            continue
        scores[d] = _expectimax_chance(nb, depth - 1, float(gain))
    if not scores:
        return None, {}
    best_dir = max(DIRS, key=lambda d: scores.get(d, -1e18))
    return best_dir, scores


class Game2048Env(GameEnv):
    """Exact 4x4 2048 with deterministic (seed, step) spawn RNG and expectimax oracle."""

    game_id = "2048"
    default_width = 640
    default_height = 512
    tick_hz = 1

    def __init__(
        self,
        *,
        expectimax_depth: int = 2,
        max_steps: int = 1200,
        target_tile: int = 2048,
        vision_tier: int = 560,
    ) -> None:
        if expectimax_depth < 1 or expectimax_depth > 3:
            raise ValueError("expectimax_depth must be in [1, 3].")
        self.expectimax_depth = expectimax_depth
        self.max_steps = max_steps
        self.target_tile = target_tile
        self.vision_tier = vision_tier

        self._episode_seed = 0
        self._split: Split = "train"
        self._raw_seed = 0
        self._board: Board = (0,) * 16
        self._score = 0
        self._step_index = 0
        self._last_dir: str | None = None
        self._last_gain = 0
        self._won = False
        self._terminated = False
        self._truncated = False
        self._input = InputState()

    def _spawn_tile(self, board: Board, step_tag: int) -> Board:
        empties = [i for i, v in enumerate(board) if v == 0]
        if not empties:
            return board
        digest = hashlib.sha256(f"{self._episode_seed}:{step_tag}".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        idx = rng.choice(empties)
        val = 4 if rng.random() < 0.1 else 2
        nxt = list(board)
        nxt[idx] = val
        return tuple(nxt)

    def _state_id(self) -> str:
        payload = f"{self.game_id}:{self._split}:{self._raw_seed}:{self._step_index}:{self._board}:{self._score}"
        return "g2048_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def _board_layout(self) -> tuple[int, int, int]:
        # 4x4 grid centered on the left side, leaving right panel for HUD.
        return 24, 52, 412

    def _render(self) -> bytes:
        img = Image.new("RGB", (self.default_width, self.default_height), (15, 19, 27))
        draw = ImageDraw.Draw(img)

        bx, by, bsize = self._board_layout()
        pad = 12
        cell = (bsize - pad * 5) / 4.0

        f_hdr = load_font(18, bold=True)
        draw.text((bx, 18), "2048", font=f_hdr, fill=(248, 250, 252))
        f_sub = load_font(13, bold=False)
        draw.text((bx + 62, 21), "Merge matching tiles toward 2048", font=f_sub, fill=(148, 163, 184))

        draw.rounded_rectangle((bx, by, bx + bsize, by + bsize), radius=12, fill=(147, 134, 120))

        for r in range(4):
            for c in range(4):
                val = self._board[4 * r + c]
                x0 = bx + pad + c * (cell + pad)
                y0 = by + pad + r * (cell + pad)
                x1 = x0 + cell
                y1 = y0 + cell
                bg, fg = _TILE_COLORS.get(val, ((60, 58, 50), (255, 255, 255)))
                draw.rounded_rectangle((x0, y0, x1, y1), radius=8, fill=bg)
                if val > 0:
                    fsize = 34 if val < 100 else (28 if val < 1000 else 23)
                    draw_centered_text(draw, (x0, y0, x1, y1), str(val), load_font(fsize, bold=True), fg)

        legal = legal_directions(self._board)
        max_tile = max(self._board)
        empties = sum(1 for v in self._board if v == 0)
        status = "WON" if self._won else ("GAME OVER" if not legal else "PLAYING")
        status_color = (74, 222, 128) if self._won else ((248, 113, 113) if not legal else (125, 211, 252))

        draw_hud_panel(
            draw,
            (456, 52, 620, 464),
            title="HUD",
            rows=[
                ("SCORE", str(self._score), (251, 191, 36)),
                ("BEST TILE", str(max_tile), (248, 250, 252)),
                ("EMPTY", f"{empties} / 16", (226, 232, 240)),
                ("STEP", str(self._step_index), (226, 232, 240)),
                ("LAST", f"{(self._last_dir or '-').upper()} (+{self._last_gain})", (186, 230, 253)),
                ("LEGAL", " ".join(d[0].upper() for d in legal) or "NONE", (167, 243, 208)),
                ("STATUS", status, status_color),
            ],
            footer="Keys: Arrows / WASD\nor drag across board",
        )

        # Tiny directional guide beneath the board for visual clarity.
        f_tip = load_font(12, bold=True)
        draw.text((bx, by + bsize + 14), "Controls: ArrowUp / ArrowDown / ArrowLeft / ArrowRight", font=f_tip, fill=(148, 163, 184))
        return encode_png(img)

    def _make_obs(self) -> GameObs:
        legal = legal_directions(self._board)
        hud_note = (
            f"score={self._score}, max_tile={max(self._board)}, "
            f"empty={sum(1 for v in self._board if v == 0)}, step={self._step_index}, "
            f"legal={legal}"
        )
        prompt = (
            "Play 2048. Inspect the 4x4 board and HUD shown in the image. "
            "Emit one game_control call using ArrowUp, ArrowDown, ArrowLeft, or ArrowRight "
            "(or drag on the board) to maximize score and reach the highest tile."
        )
        return GameObs(
            rgb_png_bytes=self._render(),
            width=self.default_width,
            height=self.default_height,
            state_id=self._state_id(),
            game_id=self.game_id,
            visible_hud_note=hud_note,
            task_prompt=prompt,
            step_index=self._step_index,
            vision_tier=self.vision_tier,
            split=self._split,
            seed=self._raw_seed,
            tick_ms=self._input.tick_ms,
            input_state=self._input.snapshot(),
        )

    def reset(self, seed: int, split: Split = "train") -> GameObs:
        validate_split(split)
        self._split = split
        self._raw_seed = int(seed)
        self._episode_seed = derive_episode_seed(self.game_id, split, self._raw_seed)
        self._score = 0
        self._step_index = 0
        self._last_dir = None
        self._last_gain = 0
        self._won = False
        self._terminated = False
        self._truncated = False
        self._input = InputState()

        board: Board = (0,) * 16
        board = self._spawn_tile(board, -2)
        board = self._spawn_tile(board, -1)
        self._board = board
        return self._make_obs()

    def _extract_direction(self, batch: ActionBatch) -> str | None:
        # Check explicit keyboard directional inputs first.
        for action in batch.flat_actions():
            if isinstance(action, KeyState) and action.state in ("tap", "down"):
                d = KEY_TO_DIR.get(action.key)
                if d is not None:
                    return d

        # Otherwise interpret mouse drag vector between down and up events.
        down_pos: tuple[float, float] | None = None
        cur_pos = (self._input.cursor_x, self._input.cursor_y)
        for action in batch.flat_actions():
            if isinstance(action, MouseMoveAbs):
                cur_pos = (float(action.x), float(action.y))
            elif isinstance(action, MouseButton) and action.button == "left":
                if action.state == "down":
                    down_pos = cur_pos
                elif action.state == "up" and down_pos is not None:
                    dx = cur_pos[0] - down_pos[0]
                    dy = cur_pos[1] - down_pos[1]
                    if abs(dx) >= 12.0 or abs(dy) >= 12.0:
                        if abs(dx) >= abs(dy):
                            return "right" if dx > 0 else "left"
                        return "down" if dy > 0 else "up"
        return None

    def oracle_step_action(self) -> dict[str, Any] | None:
        if self._terminated or self._truncated:
            return None
        best_dir, _ = expectimax_score_actions(self._board, depth=self.expectimax_depth)
        if best_dir is None:
            return None
        return single_tick_batch(self._state_id(), [KeyState(DIR_KEYS[best_dir], "tap")])

    def step(self, action_batch: ActionBatch | Mapping[str, Any]) -> StepResult:
        if self._terminated or self._truncated:
            raise RuntimeError("Episode has already ended; call reset().")
        expected_id = self._state_id()
        try:
            batch = self.coerce_batch(
                action_batch,
                width=self.default_width,
                height=self.default_height,
                expected_state_id=expected_id,
            )
        except ProtocolValidationError as exc:
            return StepResult(
                obs=self._make_obs(),
                reward=0.0,
                terminated=False,
                truncated=False,
                info={"error": exc.to_tool_response(state_id=expected_id)},
                reward_breakdown={"legal_base": 0.0, "oracle_quality": 0.0, "merge_bonus": 0.0},
                oracle_action=self.oracle_step_action(),
                oracle_reward=1.0,
                is_legal=False,
                event="invalid_protocol",
            )

        best_dir, dir_scores = expectimax_score_actions(self._board, depth=self.expectimax_depth)
        oracle_action = (
            single_tick_batch(expected_id, [KeyState(DIR_KEYS[best_dir], "tap")])
            if best_dir is not None
            else None
        )

        self._input.apply_batch(batch, width=self.default_width, height=self.default_height)
        direction = self._extract_direction(batch)

        if direction is None or direction not in dir_scores:
            self._step_index += 1
            if self._step_index >= self.max_steps:
                self._truncated = True
            return StepResult(
                obs=self._make_obs(),
                reward=0.0,
                terminated=self._terminated,
                truncated=self._truncated,
                info={
                    "chosen_dir": direction,
                    "oracle_dir": best_dir,
                    "score": self._score,
                    "max_tile": max(self._board),
                    "regret": None,
                },
                reward_breakdown={"legal_base": 0.0, "oracle_quality": 0.0, "merge_bonus": 0.0},
                oracle_action=oracle_action,
                oracle_reward=1.0,
                is_legal=False,
                event="illegal_move",
            )

        assert best_dir is not None
        oracle_val = dir_scores[best_dir]
        chosen_val = dir_scores[direction]
        regret = max(0.0, oracle_val - chosen_val)
        new_board, gain, merges, _ = apply_move(self._board, direction)

        # Compute exact oracle merge bonus for consistent oracle_reward comparison.
        _, oracle_gain, oracle_merges, _ = apply_move(self._board, best_dir)
        oracle_merge_bonus = min(0.20, 0.04 * oracle_merges + (0.04 if oracle_gain >= 64 else 0.0))

        self._board = self._spawn_tile(new_board, self._step_index)
        self._score += gain
        self._last_dir = direction
        self._last_gain = gain
        self._step_index += 1
        if max(self._board) >= self.target_tile:
            self._won = True

        next_legal = legal_directions(self._board)
        if not next_legal:
            self._terminated = True
        elif self._step_index >= self.max_steps:
            self._truncated = True

        # Non-negative bounded reward: legal_base + expectimax optimality + merge bonus.
        spread = max(12.0, oracle_val - min(dir_scores.values()))
        oracle_quality = 0.75 * max(0.0, 1.0 - regret / spread)
        merge_bonus = min(0.20, 0.04 * merges + (0.04 if gain >= 64 else 0.0))
        breakdown = {
            "legal_base": 0.05,
            "oracle_quality": round(oracle_quality, 6),
            "merge_bonus": round(merge_bonus, 6),
        }
        reward = round(sum(breakdown.values()), 6)
        oracle_reward = round(0.05 + 0.75 + oracle_merge_bonus, 6)

        event = "game_over" if self._terminated else ("win_tile" if (gain > 0 and max(self._board) == self.target_tile and not self._truncated) else "move")
        return StepResult(
            obs=self._make_obs(),
            reward=reward,
            terminated=self._terminated,
            truncated=self._truncated,
            info={
                "chosen_dir": direction,
                "oracle_dir": best_dir,
                "oracle_val": round(oracle_val, 4),
                "chosen_val": round(chosen_val, 4),
                "regret": round(regret, 4),
                "score_gain": gain,
                "merges": merges,
                "score": self._score,
                "max_tile": max(self._board),
                "won": self._won,
            },
            reward_breakdown=breakdown,
            oracle_action=oracle_action,
            oracle_reward=oracle_reward,
            is_legal=True,
            event=event,
        )
