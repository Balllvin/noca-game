"""Connect-4 environment with bitboard alpha-beta minimax oracle and crisp rendering."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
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

COLS = 7
ROWS = 6
_HEIGHT_P1 = ROWS + 1  # 7 bits per column (top bit sentinel 0)
_BOTTOM_MASK = sum(1 << (c * _HEIGHT_P1) for c in range(COLS))
_BOARD_MASK = _BOTTOM_MASK * ((1 << ROWS) - 1)
_CENTER_ORDER: tuple[int, ...] = (3, 2, 4, 1, 5, 0, 6)

# Board frame inside 640x512 RGB image.
_BOARD_X = 28
_BOARD_Y = 76
_CELL = 58
_BOARD_W = _CELL * COLS  # 406
_BOARD_H = _CELL * ROWS  # 348

_P1_COLOR = (239, 68, 68)
_P1_DARK = (185, 28, 28)
_P2_COLOR = (250, 204, 21)
_P2_DARK = (202, 138, 4)


def _has_won(pos: int) -> bool:
    # Horizontal
    m = pos & (pos >> _HEIGHT_P1)
    if m & (m >> (2 * _HEIGHT_P1)):
        return True
    # Diagonal \
    m = pos & (pos >> ROWS)
    if m & (m >> (2 * ROWS)):
        return True
    # Diagonal /
    m = pos & (pos >> (ROWS + 2))
    if m & (m >> (2 * (ROWS + 2))):
        return True
    # Vertical
    m = pos & (pos >> 1)
    if m & (m >> 2):
        return True
    return False


def _mirror_bits(bits: int) -> int:
    col_mask = (1 << _HEIGHT_P1) - 1
    out = 0
    for c in range(COLS):
        col = (bits >> (c * _HEIGHT_P1)) & col_mask
        out |= col << ((COLS - 1 - c) * _HEIGHT_P1)
    return out


def _col_bit(mask: int, col: int) -> int:
    return (mask + (1 << (col * _HEIGHT_P1))) & (((1 << ROWS) - 1) << (col * _HEIGHT_P1))


def _can_play(mask: int, col: int) -> bool:
    return (mask & (1 << (col * _HEIGHT_P1 + ROWS - 1))) == 0


def _evaluate_heuristic(pos: int, mask: int) -> int:
    """Fast positional eval: center column control + open 2/3-in-a-row threats."""
    opp = mask ^ pos
    score = 0
    center_col = (pos >> (3 * _HEIGHT_P1)) & ((1 << ROWS) - 1)
    opp_center = (opp >> (3 * _HEIGHT_P1)) & ((1 << ROWS) - 1)
    score += 4 * (center_col.bit_count() - opp_center.bit_count())

    # Score every 4-cell window across board.
    for c in range(COLS):
        for r in range(ROWS):
            for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
                ec, er = c + 3 * dc, r + 3 * dr
                if not (0 <= ec < COLS and 0 <= er < ROWS):
                    continue
                p_cnt = 0
                o_cnt = 0
                for k in range(4):
                    bit = 1 << ((c + k * dc) * _HEIGHT_P1 + (r + k * dr))
                    if pos & bit:
                        p_cnt += 1
                    elif opp & bit:
                        o_cnt += 1
                if p_cnt and o_cnt:
                    continue
                if p_cnt == 3:
                    score += 18
                elif p_cnt == 2:
                    score += 4
                elif o_cnt == 3:
                    score -= 18
                elif o_cnt == 2:
                    score -= 4
    return score


class Connect4Solver:
    """Transposition-table alpha-beta minimax solver on 49-bit Connect-4 bitboards."""

    WIN_SCORE = 10000

    def __init__(self, max_tt: int = 200_000) -> None:
        self._max_tt = max_tt
        self._tt: dict[tuple[int, int, int], tuple[int, int]] = {}  # (key, depth) -> (flag, val)

    def clear(self) -> None:
        self._tt.clear()

    def _canon_key(self, pos: int, mask: int) -> int:
        k1 = pos + mask
        k2 = _mirror_bits(pos) + _mirror_bits(mask)
        return k1 if k1 < k2 else k2

    def _negamax(self, pos: int, mask: int, depth: int, alpha: int, beta: int) -> int:
        if mask == _BOARD_MASK:
            return 0
        # Immediate win check before recursing.
        for c in _CENTER_ORDER:
            if _can_play(mask, c):
                mv = _col_bit(mask, c)
                if _has_won(pos | mv):
                    return self.WIN_SCORE + depth
        if depth <= 0:
            return _evaluate_heuristic(pos, mask)

        orig_alpha = alpha
        key = (self._canon_key(pos, mask), depth)
        cached = self._tt.get(key)
        if cached is not None:
            flag, val = cached
            if flag == 0:
                return val
            if flag == 1 and val > alpha:
                alpha = val
            elif flag == -1 and val < beta:
                beta = val
            if alpha >= beta:
                return val

        best = -self.WIN_SCORE * 2
        for c in _CENTER_ORDER:
            if not _can_play(mask, c):
                continue
            mv = _col_bit(mask, c)
            nmask = mask | mv
            npos = nmask ^ (pos | mv)  # switch to opponent
            val = -self._negamax(npos, nmask, depth - 1, -beta, -alpha)
            if val > best:
                best = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break

        if len(self._tt) >= self._max_tt:
            self._tt.clear()
        if best <= orig_alpha:
            flag = -1
        elif best >= beta:
            flag = 1
        else:
            flag = 0
        self._tt[key] = (flag, best)
        return best

    def score_columns(self, pos: int, mask: int, *, depth: int = 7) -> dict[int, int]:
        scores: dict[int, int] = {}
        for c in _CENTER_ORDER:
            if not _can_play(mask, c):
                continue
            mv = _col_bit(mask, c)
            if _has_won(pos | mv):
                scores[c] = self.WIN_SCORE + depth
            else:
                nmask = mask | mv
                npos = nmask ^ (pos | mv)
                scores[c] = -self._negamax(npos, nmask, depth - 1, -self.WIN_SCORE * 2, self.WIN_SCORE * 2)
        return scores


def column_center_px(col: int) -> tuple[int, int]:
    return _BOARD_X + col * _CELL + _CELL // 2, _BOARD_Y + _BOARD_H // 2


def px_to_column(x: float, y: float) -> int | None:
    if not (_BOARD_X <= x < _BOARD_X + _BOARD_W and _BOARD_Y - 34 <= y < _BOARD_Y + _BOARD_H):
        return None
    col = int((x - _BOARD_X) // _CELL)
    return col if 0 <= col < COLS else None


class Connect4Env(GameEnv):
    """7x6 Connect-4 environment scored against exact alpha-beta minimax solver."""

    game_id = "connect4"
    default_width = 640
    default_height = 512
    tick_hz = 1

    def __init__(
        self,
        *,
        oracle_depth: int = 6,
        opponent_depth: int = 3,
        opponent_mode: str = "minimax",
        vision_tier: int = 560,
    ) -> None:
        if opponent_mode not in ("minimax", "tactical", "random", "none"):
            raise ValueError(f"Unsupported opponent_mode {opponent_mode!r}.")
        self.oracle_depth = max(1, int(oracle_depth))
        self.opponent_depth = max(1, int(opponent_depth))
        self.opponent_mode = opponent_mode
        self.vision_tier = vision_tier
        self._solver = Connect4Solver()

        self._pos = 0  # current player's discs
        self._mask = 0  # all discs
        self._grid: list[list[int]] = [[0] * COLS for _ in range(ROWS)]  # row 0 = bottom
        self._turn = 1  # 1=Red, 2=Yellow
        self._split: Split = "train"
        self._raw_seed = 0
        self._episode_seed = 0
        self._rng = random.Random(0)
        self._step_index = 0
        self._last_move: tuple[int, int] | None = None
        self._win_line: list[tuple[int, int]] = []
        self._winner: int | None = None
        self._terminated = False
        self._input = InputState()

    def _state_id(self) -> str:
        payload = f"{self.game_id}:{self._split}:{self._raw_seed}:{self._step_index}:{self._pos}:{self._mask}:{self._turn}"
        return "c4_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def _find_win_line(self, player: int) -> list[tuple[int, int]]:
        for r in range(ROWS):
            for c in range(COLS):
                if self._grid[r][c] != player:
                    continue
                for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
                    line = [(r + k * dr, c + k * dc) for k in range(4)]
                    if all(0 <= lr < ROWS and 0 <= lc < COLS and self._grid[lr][lc] == player for lr, lc in line):
                        return line
        return []

    def _drop_disc(self, col: int, player: int) -> tuple[int, int]:
        mv = _col_bit(self._mask, col)
        new_mask = self._mask | mv
        self._pos |= mv
        won = _has_won(self._pos)
        row = -1
        for r in range(ROWS):
            if self._grid[r][col] == 0:
                self._grid[r][col] = player
                row = r
                break
        self._mask = new_mask
        self._last_move = (row, col)
        if won:
            self._winner = player
            self._win_line = self._find_win_line(player)
            self._terminated = True
        elif self._mask == _BOARD_MASK:
            self._winner = None
            self._terminated = True
        # Flip side-to-move bitboard.
        self._pos = self._mask ^ self._pos
        self._turn = 2 if player == 1 else 1
        return row, col

    def _render(self) -> bytes:
        img = Image.new("RGB", (self.default_width, self.default_height), (15, 19, 27))
        draw = ImageDraw.Draw(img)

        f_hdr = load_font(18, bold=True)
        draw.text((_BOARD_X, 14), "CONNECT-4", font=f_hdr, fill=(248, 250, 252))
        f_sub = load_font(12, bold=False)
        draw.text((_BOARD_X + 122, 18), "Click column or press key 1-7", font=f_sub, fill=(148, 163, 184))

        f_col = load_font(16, bold=True, mono=True)
        for c in range(COLS):
            cx0 = _BOARD_X + c * _CELL
            legal = _can_play(self._mask, c)
            col_fg = (226, 232, 240) if legal else (71, 85, 105)
            draw_centered_text(draw, (cx0, _BOARD_Y - 28, cx0 + _CELL, _BOARD_Y - 4), str(c + 1), f_col, col_fg)
            draw_centered_text(draw, (cx0, _BOARD_Y + _BOARD_H + 6, cx0 + _CELL, _BOARD_Y + _BOARD_H + 30), str(c + 1), f_col, col_fg)

        # Classic blue Connect-4 frame.
        draw.rounded_rectangle(
            (_BOARD_X - 4, _BOARD_Y - 4, _BOARD_X + _BOARD_W + 4, _BOARD_Y + _BOARD_H + 4),
            radius=12,
            fill=(29, 78, 216),
            outline=(96, 165, 250),
            width=2,
        )

        win_set = set(self._win_line)
        for r in range(ROWS):
            for c in range(COLS):
                x0 = _BOARD_X + c * _CELL + 6
                y0 = _BOARD_Y + (ROWS - 1 - r) * _CELL + 6
                x1 = x0 + _CELL - 12
                y1 = y0 + _CELL - 12
                cell = self._grid[r][c]
                if cell == 0:
                    draw.ellipse((x0, y0, x1, y1), fill=(21, 27, 40), outline=(59, 130, 246), width=2)
                elif cell == 1:
                    draw.ellipse((x0, y0, x1, y1), fill=_P1_COLOR, outline=_P1_DARK, width=3)
                else:
                    draw.ellipse((x0, y0, x1, y1), fill=_P2_COLOR, outline=_P2_DARK, width=3)

                if self._last_move == (r, c):
                    draw.ellipse((x0 + 3, y0 + 3, x1 - 3, y1 - 3), outline=(255, 255, 255), width=3)
                if (r, c) in win_set:
                    draw.ellipse((x0 - 2, y0 - 2, x1 + 2, y1 + 2), outline=(74, 222, 128), width=4)

        moves_played = self._mask.bit_count()
        legal_cols = [str(c + 1) for c in range(COLS) if _can_play(self._mask, c)]
        if self._terminated:
            status = "DRAW" if self._winner is None else ("RED WINS" if self._winner == 1 else "YELLOW WINS")
            status_col = (251, 191, 36) if self._winner is None else (74, 222, 128)
        else:
            status = "RED TURN" if self._turn == 1 else "YELLOW TURN"
            status_col = _P1_COLOR if self._turn == 1 else _P2_COLOR

        draw_hud_panel(
            draw,
            (458, _BOARD_Y - 4, 620, _BOARD_Y + _BOARD_H + 4),
            title="HUD",
            rows=[
                ("PLAYER", "RED (P1)" if self._turn == 1 else "YELLOW (P2)", _P1_COLOR if self._turn == 1 else _P2_COLOR),
                ("DISCS", f"{moves_played} / 42", (226, 232, 240)),
                ("LAST COL", str(self._last_move[1] + 1) if self._last_move else "-", (253, 224, 71)),
                ("LEGAL", " ".join(legal_cols) or "NONE", (167, 243, 208)),
                ("OPPONENT", self.opponent_mode.upper(), (186, 230, 253)),
                ("STATUS", status, status_col),
            ],
            footer="Keys: 1-7\nor click column",
        )
        return encode_png(img)

    def _make_obs(self) -> GameObs:
        legal_cols = [c + 1 for c in range(COLS) if _can_play(self._mask, c)]
        turn_label = "Red (P1)" if self._turn == 1 else "Yellow (P2)"
        hud_note = (
            f"turn={turn_label}, discs={self._mask.bit_count()}/42, "
            f"last_col={self._last_move[1] + 1 if self._last_move else '-'}, legal_cols={legal_cols}"
        )
        prompt = (
            f"Play Connect-4 as {turn_label}. Connect 4 discs horizontally, vertically, or diagonally. "
            "Emit one game_control call tapping key '1'-'7' or clicking a column."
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
        self._rng = random.Random(self._episode_seed)
        self._pos = 0
        self._mask = 0
        self._grid = [[0] * COLS for _ in range(ROWS)]
        self._turn = 1
        self._step_index = 0
        self._last_move = None
        self._win_line = []
        self._winner = None
        self._terminated = False
        self._input = InputState()
        self._solver.clear()

        # Apply 0 or 2 seeded opening plies so episodes across splits are disjoint & varied.
        if (self._raw_seed % 3) != 0:
            c1 = self._rng.choice((1, 2, 3, 4, 5))
            self._drop_disc(c1, 1)
            c2 = self._rng.choice([c for c in (1, 2, 3, 4, 5) if _can_play(self._mask, c)])
            self._drop_disc(c2, 2)
        return self._make_obs()

    def _extract_col(self, batch: ActionBatch) -> int | None:
        for action in batch.flat_actions():
            if isinstance(action, KeyState) and action.state in ("tap", "down"):
                if len(action.key) == 1 and action.key in "1234567":
                    return int(action.key) - 1
        cur_x, cur_y = self._input.cursor_x, self._input.cursor_y
        for action in batch.flat_actions():
            if isinstance(action, MouseMoveAbs):
                cur_x, cur_y = float(action.x), float(action.y)
            elif isinstance(action, MouseButton) and action.button == "left" and action.state in ("click", "down"):
                col = px_to_column(cur_x, cur_y)
                if col is not None:
                    return col
        return None

    def _choose_opponent_col(self) -> int:
        legal = [c for c in _CENTER_ORDER if _can_play(self._mask, c)]
        if self.opponent_mode == "random":
            return self._rng.choice(legal)
        if self.opponent_mode == "tactical":
            # Take immediate win or block immediate loss, otherwise random.
            for c in legal:
                if _has_won(self._pos | _col_bit(self._mask, c)):
                    return c
            opp_pos = self._mask ^ self._pos
            for c in legal:
                if _has_won(opp_pos | _col_bit(self._mask, c)):
                    return c
            return self._rng.choice(legal)
        scores = self._solver.score_columns(self._pos, self._mask, depth=self.opponent_depth)
        best_val = max(scores.values())
        best_cols = [c for c, v in scores.items() if v == best_val]
        return self._rng.choice(best_cols)

    def oracle_step_action(self) -> dict[str, Any] | None:
        if self._terminated:
            return None
        scores = self._solver.score_columns(self._pos, self._mask, depth=self.oracle_depth)
        if not scores:
            return None
        best_col = max(_CENTER_ORDER, key=lambda c: scores.get(c, -10**9))
        return single_tick_batch(self._state_id(), [KeyState(str(best_col + 1), "tap")])

    def step(self, action_batch: ActionBatch | Mapping[str, Any]) -> StepResult:
        if self._terminated:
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
                reward_breakdown={"legal_base": 0.0, "minimax_quality": 0.0, "optimal_bonus": 0.0, "win_bonus": 0.0},
                oracle_action=self.oracle_step_action(),
                oracle_reward=1.0,
                is_legal=False,
                event="invalid_protocol",
            )

        scores = self._solver.score_columns(self._pos, self._mask, depth=self.oracle_depth)
        best_col = max(_CENTER_ORDER, key=lambda c: scores.get(c, -10**9))
        best_val = scores[best_col]
        oracle_action = single_tick_batch(expected_id, [KeyState(str(best_col + 1), "tap")])

        self._input.apply_batch(batch, width=self.default_width, height=self.default_height)
        col = self._extract_col(batch)

        if col is None or col not in scores:
            self._step_index += 1
            return StepResult(
                obs=self._make_obs(),
                reward=0.0,
                terminated=False,
                truncated=False,
                info={"chosen_col": None if col is None else col + 1, "oracle_col": best_col + 1},
                reward_breakdown={"legal_base": 0.0, "minimax_quality": 0.0, "optimal_bonus": 0.0, "win_bonus": 0.0},
                oracle_action=oracle_action,
                oracle_reward=1.0,
                is_legal=False,
                event="illegal_move",
            )

        chosen_val = scores[col]
        regret = max(0, best_val - chosen_val)
        player = self._turn
        self._drop_disc(col, player)
        self._step_index += 1

        immediate_win = self._terminated and self._winner == player
        # Normalize minimax regret cleanly so missing forced win/block sharply drops quality.
        worst_val = min(scores.values())
        if best_val > 5000 and chosen_val < 5000:
            quality = 0.0
        elif best_val >= -5000 and chosen_val < -5000:
            quality = 0.0
        else:
            spread = max(16.0, float(best_val - worst_val))
            quality = 0.75 * max(0.0, 1.0 - float(regret) / spread)

        optimal_bonus = 0.20 if chosen_val == best_val else 0.0
        win_bonus = 0.25 if immediate_win else 0.0
        breakdown = {
            "legal_base": 0.05,
            "minimax_quality": round(quality, 6),
            "optimal_bonus": round(optimal_bonus, 6),
            "win_bonus": round(win_bonus, 6),
        }
        reward = round(sum(breakdown.values()), 6)
        oracle_win = 0.25 if best_val >= self._solver.WIN_SCORE + self.oracle_depth else 0.0
        oracle_reward = round(0.05 + 0.75 + 0.20 + oracle_win, 6)

        opp_col: int | None = None
        event = "win" if immediate_win else ("draw" if self._terminated else "move")
        if not self._terminated and self.opponent_mode != "none":
            opp_col = self._choose_opponent_col()
            self._drop_disc(opp_col, self._turn)
            if self._terminated:
                event = "loss" if self._winner is not None else "draw"

        return StepResult(
            obs=self._make_obs(),
            reward=reward,
            terminated=self._terminated,
            truncated=False,
            info={
                "chosen_col": col + 1,
                "oracle_col": best_col + 1,
                "opponent_col": None if opp_col is None else opp_col + 1,
                "chosen_score": chosen_val,
                "oracle_score": best_val,
                "regret": regret,
                "winner": self._winner,
            },
            reward_breakdown=breakdown,
            oracle_action=oracle_action,
            oracle_reward=oracle_reward,
            is_legal=True,
            event=event,
        )
