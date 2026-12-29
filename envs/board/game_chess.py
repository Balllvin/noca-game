"""Chess environment backed by real Stockfish 18 UCI centipawn/WDL evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import hashlib
import random
from typing import Any

from PIL import Image, ImageDraw

from envs.board._render import draw_centered_text, draw_hud_panel, encode_png, load_font
from envs.board.chess_engine import (
    FILES,
    RANKS,
    START_FEN,
    ChessBoard,
    Move,
    sq_index,
    sq_to_name,
)
from envs.board.stockfish_uci import EngineAnalysis, StockfishEngine, cp_to_win_prob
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
    action_seq_batch,
)

# Board geometry inside 640x512 RGB frame.
_BOARD_X = 32
_BOARD_Y = 44
_SQ_SIZE = 52
_BOARD_PX = _SQ_SIZE * 8  # 416

_LIGHT_SQ = (232, 220, 194)
_DARK_SQ = (122, 148, 110)
_LAST_LIGHT = (242, 229, 134)
_LAST_DARK = (176, 184, 78)
_SELECT_COLOR = (56, 189, 248)
_CHECK_COLOR = (220, 53, 69)

_WHITE_FILL = (249, 246, 238)
_WHITE_STROKE = (26, 30, 38)
_BLACK_FILL = (32, 36, 46)
_BLACK_STROKE = (232, 236, 244)

# Diverse opening move prefixes so train/val/sealed_eval play varied real positions.
_OPENING_SEEDS: dict[Split, tuple[tuple[str, ...], ...]] = {
    "train": (
        (),
        ("e2e4", "e7e5", "g1f3", "b8c6"),
        ("d2d4", "d7d5", "c2c4", "e7e6"),
        ("e2e4", "c7c5", "g1f3", "d7d6"),
        ("c2c4", "e7e5", "b1c3", "g8f6"),
        ("g1f3", "d7d5", "d2d4", "g8f6"),
    ),
    "val": (
        ("e2e4", "e7e6", "d2d4", "d7d5"),
        ("d2d4", "g8f6", "c2c4", "g7g6"),
        ("e2e4", "c7c6", "d2d4", "d7d5"),
    ),
    "sealed_eval": (
        ("e2e4", "e7e5", "f1c4", "g8f6"),
        ("d2d4", "d7d5", "g1f3", "g8f6", "c2c4", "c7c6"),
        ("e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4"),
    ),
}


def _pts(coords: list[tuple[float, float]], s: int) -> list[tuple[float, float]]:
    return [(x * s, y * s) for x, y in coords]


@lru_cache(maxsize=32)
def _render_piece_sprite(piece: str, size: int) -> Image.Image:
    """Render a crisp 4x supersampled Staunton-style chess piece RGBA sprite."""
    ss = 4
    s = size * ss
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    is_white = piece.isupper()
    fill = _WHITE_FILL if is_white else _BLACK_FILL
    stroke = _WHITE_STROKE if is_white else _BLACK_STROKE
    detail = stroke if is_white else (188, 198, 214)
    w = max(4, s // 26)
    pt = piece.lower()

    def base() -> None:
        d.polygon(_pts([(0.20, 0.88), (0.80, 0.88), (0.74, 0.78), (0.26, 0.78)], s), fill=fill, outline=stroke, width=w)
        d.rectangle(_pts([(0.16, 0.86), (0.84, 0.92)], s), fill=fill, outline=stroke, width=w)

    if pt == "p":
        base()
        d.polygon(_pts([(0.34, 0.78), (0.66, 0.78), (0.58, 0.48), (0.42, 0.48)], s), fill=fill, outline=stroke, width=w)
        d.ellipse(_pts([(0.34, 0.42), (0.66, 0.50)], s), fill=fill, outline=stroke, width=w)
        d.ellipse(_pts([(0.33, 0.19), (0.67, 0.46)], s), fill=fill, outline=stroke, width=w)
    elif pt == "r":
        base()
        d.polygon(_pts([(0.28, 0.78), (0.72, 0.78), (0.68, 0.36), (0.32, 0.36)], s), fill=fill, outline=stroke, width=w)
        # Battlements.
        d.polygon(
            _pts(
                [
                    (0.24, 0.38), (0.24, 0.17), (0.36, 0.17), (0.36, 0.25),
                    (0.44, 0.25), (0.44, 0.17), (0.56, 0.17), (0.56, 0.25),
                    (0.64, 0.25), (0.64, 0.17), (0.76, 0.17), (0.76, 0.38),
                ],
                s,
            ),
            fill=fill,
            outline=stroke,
            width=w,
        )
        d.line(_pts([(0.33, 0.45), (0.67, 0.45)], s), fill=detail, width=max(2, w // 2))
    elif pt == "n":
        base()
        d.polygon(
            _pts(
                [
                    (0.26, 0.78), (0.74, 0.78), (0.74, 0.52), (0.70, 0.31),
                    (0.58, 0.18), (0.54, 0.10), (0.46, 0.18), (0.35, 0.22),
                    (0.18, 0.40), (0.22, 0.50), (0.36, 0.46), (0.42, 0.44),
                    (0.32, 0.62),
                ],
                s,
            ),
            fill=fill,
            outline=stroke,
            width=w,
        )
        d.ellipse(_pts([(0.38, 0.29), (0.44, 0.35)], s), fill=detail)
        d.line(_pts([(0.60, 0.26), (0.66, 0.56)], s), fill=detail, width=max(2, w // 2))
    elif pt == "b":
        base()
        d.polygon(_pts([(0.31, 0.78), (0.69, 0.78), (0.62, 0.55), (0.38, 0.55)], s), fill=fill, outline=stroke, width=w)
        d.polygon(
            _pts(
                [
                    (0.36, 0.57), (0.64, 0.57), (0.67, 0.42), (0.59, 0.26),
                    (0.50, 0.17), (0.41, 0.26), (0.33, 0.42),
                ],
                s,
            ),
            fill=fill,
            outline=stroke,
            width=w,
        )
        d.ellipse(_pts([(0.44, 0.08), (0.56, 0.19)], s), fill=fill, outline=stroke, width=w)
        d.line(_pts([(0.44, 0.33), (0.58, 0.48)], s), fill=detail, width=max(3, int(w * 0.85)))
        d.ellipse(_pts([(0.31, 0.53), (0.69, 0.60)], s), fill=fill, outline=stroke, width=w)
    elif pt == "q":
        base()
        d.polygon(
            _pts(
                [
                    (0.27, 0.78), (0.73, 0.78), (0.84, 0.30), (0.66, 0.48),
                    (0.64, 0.22), (0.50, 0.45), (0.36, 0.22), (0.34, 0.48),
                    (0.16, 0.30),
                ],
                s,
            ),
            fill=fill,
            outline=stroke,
            width=w,
        )
        for cx, cy in ((0.16, 0.28), (0.36, 0.19), (0.50, 0.14), (0.64, 0.19), (0.84, 0.28)):
            if cx == 0.50:
                d.line(_pts([(0.50, 0.45), (0.50, 0.17)], s), fill=stroke, width=w)
            d.ellipse(_pts([(cx - 0.055, cy - 0.055), (cx + 0.055, cy + 0.055)], s), fill=fill, outline=stroke, width=w)
        d.line(_pts([(0.30, 0.67), (0.70, 0.67)], s), fill=detail, width=max(2, w // 2))
    elif pt == "k":
        base()
        d.line(_pts([(0.50, 0.07), (0.50, 0.29)], s), fill=stroke, width=w * 2)
        d.line(_pts([(0.39, 0.16), (0.61, 0.16)], s), fill=stroke, width=w * 2)
        if not is_white:
            d.line(_pts([(0.50, 0.09), (0.50, 0.27)], s), fill=fill, width=max(2, w))
            d.line(_pts([(0.41, 0.16), (0.59, 0.16)], s), fill=fill, width=max(2, w))
        d.polygon(
            _pts(
                [
                    (0.28, 0.78), (0.72, 0.78), (0.80, 0.45), (0.69, 0.30),
                    (0.56, 0.30), (0.50, 0.39), (0.44, 0.30), (0.31, 0.30),
                    (0.20, 0.45),
                ],
                s,
            ),
            fill=fill,
            outline=stroke,
            width=w,
        )
        d.line(_pts([(0.50, 0.39), (0.50, 0.73)], s), fill=detail, width=max(2, w // 2))
        d.line(_pts([(0.30, 0.66), (0.70, 0.66)], s), fill=detail, width=max(2, w // 2))

    return img.resize((size, size), Image.Resampling.LANCZOS)


def square_center_px(sq: int) -> tuple[int, int]:
    """Return capture_px center of board square (white bottom, a1 bottom-left)."""
    f = sq & 7
    r = sq >> 3
    x = _BOARD_X + f * _SQ_SIZE + _SQ_SIZE // 2
    y = _BOARD_Y + (7 - r) * _SQ_SIZE + _SQ_SIZE // 2
    return x, y


def px_to_square(x: float, y: float) -> int | None:
    if not (_BOARD_X <= x < _BOARD_X + _BOARD_PX and _BOARD_Y <= y < _BOARD_Y + _BOARD_PX):
        return None
    f = int((x - _BOARD_X) // _SQ_SIZE)
    r = 7 - int((y - _BOARD_Y) // _SQ_SIZE)
    if 0 <= f < 8 and 0 <= r < 8:
        return sq_index(f, r)
    return None


def move_to_action_batch(state_id: str, move: Move) -> dict[str, Any]:
    """Encode a chess Move as a game_control click-from / click-to (+ promo key) batch."""
    sx, sy = square_center_px(move.src)
    dx, dy = square_center_px(move.dst)
    ticks: list[tuple[int, list[Any]]] = [
        (0, [MouseMoveAbs(sx, sy), MouseButton("left", "click")]),
        (0, [MouseMoveAbs(dx, dy), MouseButton("left", "click")]),
    ]
    if move.promotion:
        ticks.append((0, [KeyState(move.promotion, "tap")]))
    return action_seq_batch(state_id, ticks)


class ChessEnv(GameEnv):
    """Full-rules chess environment scored against real Stockfish 18 UCI."""

    game_id = "chess"
    default_width = 640
    default_height = 512
    tick_hz = 1

    def __init__(
        self,
        *,
        stockfish_path: str | None = None,
        analysis_depth: int = 8,
        opponent_depth: int = 2,
        opponent_mode: str = "stockfish",
        max_plies: int = 120,
        start_fen: str | None = None,
        vision_tier: int = 560,
        engine: StockfishEngine | None = None,
    ) -> None:
        if opponent_mode not in ("stockfish", "none", "random"):
            raise ValueError(f"Unsupported opponent_mode {opponent_mode!r}.")
        self.analysis_depth = max(1, int(analysis_depth))
        self.opponent_depth = max(1, int(opponent_depth))
        self.opponent_mode = opponent_mode
        self.max_plies = max(1, int(max_plies))
        self.fixed_start_fen = start_fen
        self.vision_tier = vision_tier
        self._owns_engine = engine is None
        self._engine = engine if engine is not None else StockfishEngine(binary_path=stockfish_path)

        self._board = ChessBoard()
        self._split: Split = "train"
        self._raw_seed = 0
        self._episode_seed = 0
        self._rng = random.Random(0)
        self._player_color = "w"
        self._step_index = 0
        self._plies_played = 0
        self._selected_sq: int | None = None
        self._last_move: Move | None = None
        self._last_eval: EngineAnalysis | None = None
        self._terminated = False
        self._truncated = False
        self._winner: str | None = None
        self._end_reason = "ongoing"
        self._input = InputState()

    def close(self) -> None:
        if self._owns_engine and self._engine is not None:
            self._engine.close()

    @property
    def board(self) -> ChessBoard:
        return self._board

    @property
    def stockfish_pid(self) -> int | None:
        return self._engine.pid

    def _state_id(self) -> str:
        payload = f"{self.game_id}:{self._split}:{self._raw_seed}:{self._step_index}:{self._selected_sq}:{self._board.fen()}"
        return "chess_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def _eval_text(self, analysis: EngineAnalysis | None) -> str:
        if analysis is None:
            return "-"
        if analysis.mate is not None:
            wmate = analysis.mate if self._board.turn == "w" else -analysis.mate
            return f"M{wmate:+d}"
        if analysis.cp is not None:
            wcp = analysis.cp if self._board.turn == "w" else -analysis.cp
            sign = "+" if wcp >= 0 else ""
            return f"{sign}{wcp / 100.0:.2f}"
        return "-"

    def _white_win_prob(self, analysis: EngineAnalysis | None) -> float:
        if analysis is None:
            return 0.5
        return analysis.win_prob if self._board.turn == "w" else (1.0 - analysis.win_prob)

    def _render(self) -> bytes:
        img = Image.new("RGB", (self.default_width, self.default_height), (15, 19, 27))
        draw = ImageDraw.Draw(img)

        f_hdr = load_font(18, bold=True)
        draw.text((_BOARD_X, 14), "CHESS", font=f_hdr, fill=(248, 250, 252))
        f_sub = load_font(12, bold=False)
        draw.text((_BOARD_X + 74, 18), "Click source square, then destination square", font=f_sub, fill=(148, 163, 184))

        # Outer border + squares.
        draw.rectangle(
            (_BOARD_X - 2, _BOARD_Y - 2, _BOARD_X + _BOARD_PX + 2, _BOARD_Y + _BOARD_PX + 2),
            outline=(71, 85, 105),
            width=2,
        )
        in_check_sq = self._board.king_square(self._board.turn) if self._board.is_in_check() else -1
        legal_targets: set[int] = set()
        if self._selected_sq is not None:
            for mv in self._board.legal_moves():
                if mv.src == self._selected_sq:
                    legal_targets.add(mv.dst)

        for r in range(8):
            for f in range(8):
                sq = sq_index(f, r)
                x0 = _BOARD_X + f * _SQ_SIZE
                y0 = _BOARD_Y + (7 - r) * _SQ_SIZE
                x1 = x0 + _SQ_SIZE
                y1 = y0 + _SQ_SIZE
                is_light = (f + r) % 2 == 1
                if self._last_move and sq in (self._last_move.src, self._last_move.dst):
                    color = _LAST_LIGHT if is_light else _LAST_DARK
                else:
                    color = _LIGHT_SQ if is_light else _DARK_SQ
                draw.rectangle((x0, y0, x1, y1), fill=color)
                if sq == in_check_sq:
                    draw.rectangle((x0 + 2, y0 + 2, x1 - 2, y1 - 2), outline=_CHECK_COLOR, width=4)
                if sq == self._selected_sq:
                    draw.rectangle((x0 + 2, y0 + 2, x1 - 2, y1 - 2), outline=_SELECT_COLOR, width=4)
                if sq in legal_targets:
                    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                    if self._board.squares[sq]:
                        draw.ellipse((x0 + 4, y0 + 4, x1 - 4, y1 - 4), outline=_SELECT_COLOR, width=3)
                    else:
                        draw.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=_SELECT_COLOR)

                piece = self._board.squares[sq]
                if piece:
                    sprite = _render_piece_sprite(piece, _SQ_SIZE - 4)
                    img.paste(sprite, (x0 + 2, y0 + 2), sprite)

        # Rank (1-8) and file (a-h) labels.
        f_coord = load_font(13, bold=True, mono=True)
        for r in range(8):
            y0 = _BOARD_Y + (7 - r) * _SQ_SIZE
            draw_centered_text(draw, (8, y0, _BOARD_X - 2, y0 + _SQ_SIZE), RANKS[r], f_coord, (203, 213, 225))
        for f in range(8):
            x0 = _BOARD_X + f * _SQ_SIZE
            draw_centered_text(draw, (x0, _BOARD_Y + _BOARD_PX + 4, x0 + _SQ_SIZE, _BOARD_Y + _BOARD_PX + 28), FILES[f], f_coord, (203, 213, 225))

        # Vertical White/Black win-probability eval bar between board and HUD.
        bar_x0, bar_x1 = _BOARD_X + _BOARD_PX + 8, _BOARD_X + _BOARD_PX + 18
        wp_w = max(0.0, min(1.0, self._white_win_prob(self._last_eval)))
        bar_y1 = _BOARD_Y + _BOARD_PX - 1
        split_y = _BOARD_Y + int(round(_BOARD_PX * (1.0 - wp_w)))
        draw.rectangle((bar_x0, _BOARD_Y, bar_x1, _BOARD_Y + _BOARD_PX), fill=(30, 34, 42), outline=(71, 85, 105), width=1)
        if split_y <= bar_y1:
            draw.rectangle((bar_x0 + 1, max(_BOARD_Y + 1, split_y), bar_x1 - 1, bar_y1), fill=(242, 240, 232))

        turn_str = "WHITE" if self._board.turn == "w" else "BLACK"
        if self._terminated:
            status = "DRAW" if self._winner is None else f"{'WHITE' if self._winner == 'w' else 'BLACK'} WINS"
            status_col = (251, 191, 36) if self._winner is None else (74, 222, 128)
        elif self._board.is_in_check():
            status = "CHECK!"
            status_col = (248, 113, 113)
        else:
            status = "PLAYING"
            status_col = (125, 211, 252)

        mat = self._board.material_balance_white()
        mat_str = f"W{mat:+d}" if mat != 0 else "EVEN"
        last_str = self._last_move.uci() if self._last_move else "-"
        sel_str = sq_to_name(self._selected_sq) if self._selected_sq is not None else "-"
        cast_str = self._board.castling or "-"

        draw_hud_panel(
            draw,
            (474, _BOARD_Y, 626, _BOARD_Y + _BOARD_PX),
            title="HUD",
            rows=[
                ("TURN", turn_str, (248, 250, 252)),
                ("MOVE / PLY", f"{self._board.fullmove} / {self._plies_played}", (226, 232, 240)),
                ("CASTLING", cast_str, (226, 232, 240)),
                ("LAST MOVE", last_str, (253, 224, 71)),
                ("SELECTED", sel_str, (56, 189, 248)),
                ("MATERIAL", mat_str, (226, 232, 240)),
                ("EVAL (W)", self._eval_text(self._last_eval), (167, 243, 208)),
                ("STATUS", status, status_col),
            ],
            footer="Promo: q/r/b/n key\nWhite at bottom",
        )
        return encode_png(img)

    def _make_obs(self) -> GameObs:
        turn_name = "White" if self._board.turn == "w" else "Black"
        hud_note = (
            f"turn={turn_name}, move={self._board.fullmove}, castling={self._board.castling or '-'}, "
            f"in_check={self._board.is_in_check()}, last_move={self._last_move.uci() if self._last_move else '-'}, "
            f"selected={sq_to_name(self._selected_sq) if self._selected_sq is not None else '-'}"
        )
        prompt = (
            f"Play Chess as {turn_name}. White pieces are bright (bottom), Black pieces are dark (top). "
            "Emit one game_control call clicking the source square and destination square "
            "(optionally tapping q/r/b/n for pawn promotion) to play the strongest legal move."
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
        self._board = ChessBoard(self.fixed_start_fen or START_FEN)
        self._last_move = None
        if self.fixed_start_fen is None:
            openings = _OPENING_SEEDS[split]
            seq = openings[self._raw_seed % len(openings)]
            for uci in seq:
                mv = Move.from_uci(uci)
                self._board.push(mv)
                self._last_move = mv
            # Add a light seeded random opening deviation on half of episodes for variety.
            if (self._episode_seed & 1) == 1:
                extra_plies = self._rng.choice((0, 2))
                for _ in range(extra_plies):
                    legals = self._board.legal_moves()
                    if not legals:
                        break
                    mv = self._rng.choice(legals)
                    self._board.push(mv)
                    self._last_move = mv

        self._player_color = self._board.turn
        self._step_index = 0
        self._plies_played = 0
        self._selected_sq = None
        self._terminated = False
        self._truncated = False
        self._winner = None
        self._end_reason = "ongoing"
        self._input = InputState()
        self._engine.new_game()
        term, winner, reason = self._board.outcome()
        if term:
            self._terminated = True
            self._winner = winner
            self._end_reason = reason
            self._last_eval = None
        else:
            self._last_eval = self._engine.analyse(self._board.fen(), depth=self.analysis_depth, multipv=1)
        return self._make_obs()

    def _extract_move_intent(self, batch: ActionBatch) -> tuple[int | None, int | None, str]:
        """Parse click-click, drag, or second-turn click-to plus optional promotion key."""
        clicks: list[int] = []
        down_sq: int | None = None
        drag_pair: tuple[int, int] | None = None
        promo = ""
        cur_x, cur_y = self._input.cursor_x, self._input.cursor_y

        for action in batch.flat_actions():
            if isinstance(action, MouseMoveAbs):
                cur_x, cur_y = float(action.x), float(action.y)
            elif isinstance(action, MouseButton) and action.button == "left":
                sq = px_to_square(cur_x, cur_y)
                if action.state == "click" and sq is not None:
                    clicks.append(sq)
                elif action.state == "down":
                    down_sq = sq
                elif action.state == "up" and down_sq is not None and sq is not None and sq != down_sq:
                    drag_pair = (down_sq, sq)
                    down_sq = None
            elif isinstance(action, KeyState) and action.state in ("tap", "down") and action.key in ("q", "r", "b", "n"):
                promo = action.key

        if drag_pair is not None:
            return drag_pair[0], drag_pair[1], promo
        if len(clicks) >= 2:
            return clicks[0], clicks[1], promo
        if len(clicks) == 1:
            if self._selected_sq is not None and clicks[0] != self._selected_sq:
                return self._selected_sq, clicks[0], promo
            return clicks[0], None, promo
        return None, None, promo

    def oracle_step_action(self) -> dict[str, Any] | None:
        if self._terminated or self._truncated:
            return None
        analysis = self._last_eval or self._engine.analyse(self._board.fen(), depth=self.analysis_depth, multipv=1)
        if not analysis.best_move:
            return None
        return move_to_action_batch(self._state_id(), Move.from_uci(analysis.best_move))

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
                reward_breakdown={"legal_base": 0.0, "win_prob_retention": 0.0, "best_move_bonus": 0.0, "mate_bonus": 0.0},
                oracle_action=self.oracle_step_action(),
                oracle_reward=1.0,
                is_legal=False,
                event="invalid_protocol",
            )

        pre_fen = self._board.fen()
        pre_analysis = self._last_eval or self._engine.analyse(pre_fen, depth=self.analysis_depth, multipv=1)
        best_uci = pre_analysis.best_move
        oracle_action = move_to_action_batch(expected_id, Move.from_uci(best_uci)) if best_uci else None

        src, dst, promo = self._extract_move_intent(batch)
        self._input.apply_batch(batch, width=self.default_width, height=self.default_height)

        # Single click on own piece selects it without farming reward.
        if src is not None and dst is None:
            piece = self._board.squares[src]
            is_own = bool(piece) and (piece.isupper() if self._board.turn == "w" else piece.islower())
            if is_own:
                self._selected_sq = src
                self._step_index += 1
                if self._step_index >= self.max_plies * 2:
                    self._truncated = True
                return StepResult(
                    obs=self._make_obs(),
                    reward=0.0,
                    terminated=False,
                    truncated=self._truncated,
                    info={"selected": sq_to_name(src), "best_move": best_uci},
                    reward_breakdown={"legal_base": 0.0, "win_prob_retention": 0.0, "best_move_bonus": 0.0, "mate_bonus": 0.0},
                    oracle_action=oracle_action,
                    oracle_reward=1.0,
                    is_legal=True,
                    event="piece_selected",
                )

        chosen_move: Move | None = None
        if src is not None and dst is not None:
            legals = self._board.legal_moves()
            matches = [m for m in legals if m.src == src and m.dst == dst]
            if matches:
                if promo:
                    chosen_move = next((m for m in matches if m.promotion == promo), None)
                else:
                    chosen_move = next((m for m in matches if m.promotion in ("", "q")), matches[0])

        if chosen_move is None:
            self._selected_sq = None
            self._step_index += 1
            if self._step_index >= self.max_plies * 2:
                self._truncated = True
            return StepResult(
                obs=self._make_obs(),
                reward=0.0,
                terminated=False,
                truncated=self._truncated,
                info={
                    "src": sq_to_name(src) if src is not None else None,
                    "dst": sq_to_name(dst) if dst is not None else None,
                    "best_move": best_uci,
                    "fen": pre_fen,
                },
                reward_breakdown={"legal_base": 0.0, "win_prob_retention": 0.0, "best_move_bonus": 0.0, "mate_bonus": 0.0},
                oracle_action=oracle_action,
                oracle_reward=1.0,
                is_legal=False,
                event="illegal_move",
            )

        # Apply player's legal move.
        self._selected_sq = None
        self._board.push(chosen_move)
        self._last_move = chosen_move
        self._plies_played += 1
        self._step_index += 1

        term, winner, reason = self._board.outcome()
        wp_before = pre_analysis.win_prob
        cp_before = pre_analysis.cp
        mate_before = pre_analysis.mate
        chosen_uci = chosen_move.uci()

        if term:
            wp_after = 1.0 if winner == ( "b" if self._board.turn == "w" else "w" ) else 0.5
            cp_after = None
            mate_after = 0 if winner is not None else None
            post_eval = None
        elif chosen_uci == best_uci:
            wp_after = wp_before
            cp_after = cp_before
            mate_after = (mate_before - 1) if (mate_before is not None and mate_before > 1) else mate_before
            post_eval = (
                self._engine.analyse(self._board.fen(), depth=self.analysis_depth, multipv=1)
                if (self.opponent_mode == "none" or self._plies_played >= self.max_plies)
                else None
            )
        else:
            post_eval = self._engine.analyse(self._board.fen(), depth=self.analysis_depth, multipv=1)
            wp_after = 1.0 - post_eval.win_prob
            cp_after = -post_eval.cp if post_eval.cp is not None else None
            mate_after = -post_eval.mate if post_eval.mate is not None else None

        delta_wp = wp_after - wp_before
        wp_loss = max(0.0, wp_before - wp_after)
        cp_loss = (
            max(0, cp_before - cp_after)
            if (cp_before is not None and cp_after is not None)
            else None
        )
        is_best = (chosen_uci == best_uci) or (
            mate_before is None and mate_after is None and wp_loss <= 0.005
        )
        is_blunder = wp_loss >= 0.20

        # Non-negative verifiable Stockfish-anchored reward.
        win_prob_retention = 0.75 * max(0.0, 1.0 - min(1.0, wp_loss / 0.35))
        best_bonus = 0.20 if is_best else 0.0
        mate_bonus = 0.25 if (term and winner is not None) else 0.0
        breakdown = {
            "legal_base": 0.05,
            "win_prob_retention": round(win_prob_retention, 6),
            "best_move_bonus": round(best_bonus, 6),
            "mate_bonus": round(mate_bonus, 6),
        }
        reward = round(sum(breakdown.values()), 6)
        oracle_mate = 0.25 if ((term and winner is not None and is_best) or mate_before == 1) else 0.0
        oracle_reward = round(0.05 + 0.75 + 0.20 + oracle_mate, 6)

        event = "move"
        opp_move_uci: str | None = None
        if term:
            self._terminated = True
            self._winner = winner
            self._end_reason = reason
            self._last_eval = None
            event = reason
        else:
            if self._plies_played >= self.max_plies:
                self._truncated = True
                self._last_eval = post_eval
                event = "max_plies"
            elif self.opponent_mode == "none":
                self._last_eval = post_eval
            else:
                if self.opponent_mode == "random":
                    opp_mv = self._rng.choice(self._board.legal_moves())
                else:
                    opp_ana = self._engine.analyse(self._board.fen(), depth=self.opponent_depth, multipv=1)
                    if opp_ana.best_move:
                        opp_mv = Move.from_uci(opp_ana.best_move)
                    else:
                        opp_mv = self._rng.choice(self._board.legal_moves())
                self._board.push(opp_mv)
                self._last_move = opp_mv
                opp_move_uci = opp_mv.uci()
                self._plies_played += 1
                term2, winner2, reason2 = self._board.outcome()
                if term2:
                    self._terminated = True
                    self._winner = winner2
                    self._end_reason = reason2
                    self._last_eval = None
                    event = f"opponent_{reason2}"
                elif self._plies_played >= self.max_plies:
                    self._truncated = True
                    self._last_eval = self._engine.analyse(self._board.fen(), depth=self.analysis_depth, multipv=1)
                    event = "max_plies"
                else:
                    self._last_eval = self._engine.analyse(self._board.fen(), depth=self.analysis_depth, multipv=1)

        return StepResult(
            obs=self._make_obs(),
            reward=reward,
            terminated=self._terminated,
            truncated=self._truncated,
            info={
                "chosen_move": chosen_uci,
                "best_move": best_uci,
                "opponent_move": opp_move_uci,
                "cp_before": cp_before,
                "cp_after": cp_after,
                "mate_before": mate_before,
                "mate_after": mate_after,
                "cp_loss": cp_loss,
                "wp_before": round(wp_before, 5),
                "wp_after": round(wp_after, 5),
                "delta_win_prob": round(delta_wp, 5),
                "wp_loss": round(wp_loss, 5),
                "is_best": is_best,
                "is_blunder": is_blunder,
                "winner": self._winner,
                "end_reason": self._end_reason,
                "fen_after": self._board.fen(),
            },
            reward_breakdown=breakdown,
            oracle_action=oracle_action,
            oracle_reward=oracle_reward,
            is_legal=True,
            event=event,
        )
