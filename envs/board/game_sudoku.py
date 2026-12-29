"""Sudoku environment with unique-solution generator and constraint solver oracle."""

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
    action_seq_batch,
)

_FULL_MASK = (1 << 9) - 1  # bits 0..8 correspond to digits 1..9

_DIFFICULTY_GIVENS: dict[str, int] = {
    "easy": 44,
    "medium": 34,
    "hard": 28,
}

# Board geometry inside 640x512 RGB frame.
_BOARD_X = 48
_BOARD_Y = 66
_CELL = 46
_BOARD_PX = _CELL * 9  # 414

_CLEAR_KEYS = frozenset({"0", "Backspace", "Delete"})


def _box_idx(r: int, c: int) -> int:
    return (r // 3) * 3 + (c // 3)


def _init_masks(grid: list[int]) -> tuple[list[int], list[int], list[int]] | None:
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    for idx, val in enumerate(grid):
        if val == 0:
            continue
        r, c = divmod(idx, 9)
        b = _box_idx(r, c)
        bit = 1 << (val - 1)
        if (rows[r] & bit) or (cols[c] & bit) or (boxes[b] & bit):
            return None
        rows[r] |= bit
        cols[c] |= bit
        boxes[b] |= bit
    return rows, cols, boxes


def count_solutions(grid: list[int], *, limit: int = 2) -> int:
    """Count Sudoku solutions up to `limit` using MRV + bitmask backtracking."""
    masks = _init_masks(grid)
    if masks is None:
        return 0
    rows, cols, boxes = masks
    work = grid.copy()
    found = 0

    def dfs() -> None:
        nonlocal found
        if found >= limit:
            return
        best_idx = -1
        best_mask = 0
        best_cnt = 10
        for idx, val in enumerate(work):
            if val != 0:
                continue
            r, c = divmod(idx, 9)
            b = _box_idx(r, c)
            cand = _FULL_MASK & ~(rows[r] | cols[c] | boxes[b])
            cnt = cand.bit_count()
            if cnt == 0:
                return
            if cnt < best_cnt:
                best_cnt = cnt
                best_idx = idx
                best_mask = cand
                if cnt == 1:
                    break
        if best_idx < 0:
            found += 1
            return
        r, c = divmod(best_idx, 9)
        b = _box_idx(r, c)
        m = best_mask
        while m and found < limit:
            bit = m & -m
            m ^= bit
            digit = bit.bit_length()
            work[best_idx] = digit
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            dfs()
            work[best_idx] = 0
            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit

    dfs()
    return found


def generate_full_grid(rng: random.Random) -> list[int]:
    """Generate a valid completed 9x9 Sudoku grid deterministically from rng."""
    grid = [0] * 81
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9

    def fill(pos: int) -> bool:
        if pos == 81:
            return True
        r, c = divmod(pos, 9)
        b = _box_idx(r, c)
        cand = _FULL_MASK & ~(rows[r] | cols[c] | boxes[b])
        if not cand:
            return False
        digits = [d for d in range(1, 10) if cand & (1 << (d - 1))]
        rng.shuffle(digits)
        for d in digits:
            bit = 1 << (d - 1)
            grid[pos] = d
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            if fill(pos + 1):
                return True
            grid[pos] = 0
            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit
        return False

    assert fill(0)
    return grid


def generate_unique_puzzle(rng: random.Random, difficulty: str = "medium") -> tuple[list[int], list[int]]:
    """Return (puzzle_with_zeros, unique_solution) guaranteed to have exactly 1 solution."""
    if difficulty not in _DIFFICULTY_GIVENS:
        raise ValueError(f"Unsupported difficulty {difficulty!r}; choose from {sorted(_DIFFICULTY_GIVENS)}.")
    target_givens = _DIFFICULTY_GIVENS[difficulty]
    solution = generate_full_grid(rng)
    puzzle = solution.copy()
    indices = list(range(81))
    rng.shuffle(indices)
    givens = 81
    for idx in indices:
        if givens <= target_givens:
            break
        saved = puzzle[idx]
        puzzle[idx] = 0
        if count_solutions(puzzle, limit=2) != 1:
            puzzle[idx] = saved
        else:
            givens -= 1
    return puzzle, solution


def find_conflicts(grid: list[int]) -> set[int]:
    """Return cell indices violating row, column, or 3x3 box uniqueness."""
    conflicts: set[int] = set()
    for r in range(9):
        seen: dict[int, list[int]] = {}
        for c in range(9):
            v = grid[r * 9 + c]
            if v:
                seen.setdefault(v, []).append(r * 9 + c)
        for idxs in seen.values():
            if len(idxs) > 1:
                conflicts.update(idxs)
    for c in range(9):
        seen = {}
        for r in range(9):
            v = grid[r * 9 + c]
            if v:
                seen.setdefault(v, []).append(r * 9 + c)
        for idxs in seen.values():
            if len(idxs) > 1:
                conflicts.update(idxs)
    for br in range(3):
        for bc in range(3):
            seen = {}
            for dr in range(3):
                for dc in range(3):
                    idx = (br * 3 + dr) * 9 + (bc * 3 + dc)
                    v = grid[idx]
                    if v:
                        seen.setdefault(v, []).append(idx)
            for idxs in seen.values():
                if len(idxs) > 1:
                    conflicts.update(idxs)
    return conflicts


def cell_candidates(grid: list[int], idx: int) -> int:
    r, c = divmod(idx, 9)
    b = _box_idx(r, c)
    used = 0
    for k in range(9):
        vr = grid[r * 9 + k]
        vc = grid[k * 9 + c]
        if vr:
            used |= 1 << (vr - 1)
        if vc:
            used |= 1 << (vc - 1)
    br, bc = (b // 3) * 3, (b % 3) * 3
    for dr in range(3):
        for dc in range(3):
            vb = grid[(br + dr) * 9 + (bc + dc)]
            if vb:
                used |= 1 << (vb - 1)
    return _FULL_MASK & ~used


def peer_eliminations(grid_before: list[int], idx: int, digit: int) -> int:
    """Count how many empty peers lose `digit` as a candidate when placed at `idx`."""
    bit = 1 << (digit - 1)
    r, c = divmod(idx, 9)
    br, bc = (r // 3) * 3, (c // 3) * 3
    peers: set[int] = set()
    for k in range(9):
        peers.add(r * 9 + k)
        peers.add(k * 9 + c)
    for dr in range(3):
        for dc in range(3):
            peers.add((br + dr) * 9 + (bc + dc))
    peers.discard(idx)
    eliminated = 0
    for p in peers:
        if grid_before[p] == 0 and (cell_candidates(grid_before, p) & bit):
            eliminated += 1
    return eliminated


def choose_oracle_cell(grid: list[int], solution: list[int]) -> tuple[int, int, str] | None:
    """Return (cell_idx, digit, reason) preferring wrong-cell fix, naked single, hidden single, MRV."""
    # First fix any incorrectly filled non-given cell if present.
    for idx in range(81):
        if grid[idx] != 0 and grid[idx] != solution[idx]:
            return idx, solution[idx], "fix_wrong"

    empties = [i for i, v in enumerate(grid) if v == 0]
    if not empties:
        return None

    cand_map = {i: cell_candidates(grid, i) for i in empties}
    # Naked single.
    for i in empties:
        if cand_map[i].bit_count() == 1:
            return i, solution[i], "naked_single"

    # Hidden single across rows, cols, boxes.
    units: list[list[int]] = []
    for r in range(9):
        units.append([r * 9 + c for c in range(9)])
    for c in range(9):
        units.append([r * 9 + c for r in range(9)])
    for br in range(3):
        for bc in range(3):
            units.append([(br * 3 + dr) * 9 + (bc * 3 + dc) for dr in range(3) for dc in range(3)])
    for unit in units:
        for d in range(1, 10):
            bit = 1 << (d - 1)
            spots = [i for i in unit if grid[i] == 0 and (cand_map[i] & bit)]
            if len(spots) == 1:
                idx = spots[0]
                return idx, solution[idx], "hidden_single"

    # Fallback: MRV fewest candidates.
    best_idx = min(empties, key=lambda i: (cand_map[i].bit_count(), i))
    return best_idx, solution[best_idx], "mrv"


def cell_center_px(idx: int) -> tuple[int, int]:
    r, c = divmod(idx, 9)
    return _BOARD_X + c * _CELL + _CELL // 2, _BOARD_Y + r * _CELL + _CELL // 2


def px_to_cell(x: float, y: float) -> int | None:
    if not (_BOARD_X <= x < _BOARD_X + _BOARD_PX and _BOARD_Y <= y < _BOARD_Y + _BOARD_PX):
        return None
    c = int((x - _BOARD_X) // _CELL)
    r = int((y - _BOARD_Y) // _CELL)
    if 0 <= r < 9 and 0 <= c < 9:
        return r * 9 + c
    return None


def sudoku_action_batch(state_id: str, cell_idx: int, digit: int) -> dict[str, Any]:
    cx, cy = cell_center_px(cell_idx)
    return action_seq_batch(
        state_id,
        [
            (0, [MouseMoveAbs(cx, cy), MouseButton("left", "click")]),
            (0, [KeyState(str(digit), "tap")]),
        ],
    )


class SudokuEnv(GameEnv):
    """9x9 unique-solution Sudoku environment with exact constraint solver oracle."""

    game_id = "sudoku"
    default_width = 640
    default_height = 512
    tick_hz = 1

    def __init__(
        self,
        *,
        difficulty: str = "medium",
        max_steps: int = 160,
        vision_tier: int = 560,
    ) -> None:
        if difficulty not in _DIFFICULTY_GIVENS:
            raise ValueError(f"Unsupported difficulty {difficulty!r}.")
        self.difficulty = difficulty
        self.max_steps = max(1, int(max_steps))
        self.vision_tier = vision_tier

        self._split: Split = "train"
        self._raw_seed = 0
        self._episode_seed = 0
        self._givens: list[bool] = [False] * 81
        self._grid: list[int] = [0] * 81
        self._solution: list[int] = [0] * 81
        self._selected_idx: int | None = None
        self._step_index = 0
        self._mistakes = 0
        self._terminated = False
        self._truncated = False
        self._input = InputState()

    def _state_id(self) -> str:
        payload = f"{self.game_id}:{self._split}:{self._raw_seed}:{self._step_index}:{self._selected_idx}:{''.join(map(str, self._grid))}"
        return "sud_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def _render(self) -> bytes:
        img = Image.new("RGB", (self.default_width, self.default_height), (15, 19, 27))
        draw = ImageDraw.Draw(img)

        f_hdr = load_font(18, bold=True)
        draw.text((_BOARD_X, 12), "SUDOKU", font=f_hdr, fill=(248, 250, 252))
        f_sub = load_font(12, bold=False)
        draw.text((_BOARD_X + 92, 16), f"Click cell (r,c) + digit key 1-9 ({self.difficulty})", font=f_sub, fill=(148, 163, 184))

        f_coord = load_font(12, bold=True, mono=True)
        for c in range(9):
            x0 = _BOARD_X + c * _CELL
            draw_centered_text(draw, (x0, _BOARD_Y - 22, x0 + _CELL, _BOARD_Y - 2), f"c{c + 1}", f_coord, (203, 213, 225))
        for r in range(9):
            y0 = _BOARD_Y + r * _CELL
            draw_centered_text(draw, (12, y0, _BOARD_X - 4, y0 + _CELL), f"r{r + 1}", f_coord, (203, 213, 225))

        conflicts = find_conflicts(self._grid)
        wrong_cells = {i for i in range(81) if self._grid[i] != 0 and not self._givens[i] and self._grid[i] != self._solution[i]}
        f_given = load_font(22, bold=True)
        f_user = load_font(22, bold=True)

        # Cell backgrounds.
        for r in range(9):
            for c in range(9):
                idx = r * 9 + c
                x0 = _BOARD_X + c * _CELL
                y0 = _BOARD_Y + r * _CELL
                x1 = x0 + _CELL
                y1 = y0 + _CELL
                is_alt_box = ((r // 3) + (c // 3)) % 2 == 1
                bg = (232, 236, 242) if is_alt_box else (248, 250, 252)
                if idx in conflicts or idx in wrong_cells:
                    bg = (254, 202, 202)
                elif idx == self._selected_idx:
                    bg = (186, 230, 253)
                draw.rectangle((x0, y0, x1, y1), fill=bg)
                if idx == self._selected_idx:
                    draw.rectangle((x0 + 1, y0 + 1, x1 - 1, y1 - 1), outline=(2, 132, 199), width=3)

                val = self._grid[idx]
                if val:
                    if self._givens[idx]:
                        fg = (15, 23, 42)
                        font = f_given
                    elif idx in conflicts or idx in wrong_cells:
                        fg = (185, 28, 28)
                        font = f_user
                    else:
                        fg = (29, 78, 216)
                        font = f_user
                    draw_centered_text(draw, (x0, y0, x1, y1), str(val), font, fg)

        # Thin cell grid lines, then bold 3x3 box lines.
        for i in range(10):
            lw = 3 if i % 3 == 0 else 1
            col = (15, 23, 42) if i % 3 == 0 else (148, 163, 184)
            x = _BOARD_X + i * _CELL
            y = _BOARD_Y + i * _CELL
            draw.line((x, _BOARD_Y, x, _BOARD_Y + _BOARD_PX), fill=col, width=lw)
            draw.line((_BOARD_X, y, _BOARD_X + _BOARD_PX, y), fill=col, width=lw)

        empties = sum(1 for v in self._grid if v == 0)
        sel_txt = f"r{self._selected_idx // 9 + 1}c{self._selected_idx % 9 + 1}" if self._selected_idx is not None else "-"
        status = "SOLVED!" if self._terminated else ("CONFLICT" if conflicts else "PLAYING")
        status_col = (74, 222, 128) if self._terminated else ((248, 113, 113) if conflicts else (125, 211, 252))

        draw_hud_panel(
            draw,
            (478, _BOARD_Y, 626, _BOARD_Y + _BOARD_PX),
            title="HUD",
            rows=[
                ("DIFFICULTY", self.difficulty.upper(), (251, 191, 36)),
                ("EMPTY", f"{empties} / 81", (226, 232, 240)),
                ("MISTAKES", str(self._mistakes), (248, 113, 113) if self._mistakes else (167, 243, 208)),
                ("CONFLICTS", str(len(conflicts)), (248, 113, 113) if conflicts else (167, 243, 208)),
                ("SELECTED", sel_txt, (56, 189, 248)),
                ("STEP", str(self._step_index), (226, 232, 240)),
                ("STATUS", status, status_col),
            ],
            footer="Dark=given Blue=you\nRed=wrong 0=clear",
        )
        return encode_png(img)

    def _make_obs(self) -> GameObs:
        empties = sum(1 for v in self._grid if v == 0)
        conflicts = len(find_conflicts(self._grid))
        sel_txt = f"r{self._selected_idx // 9 + 1}c{self._selected_idx % 9 + 1}" if self._selected_idx is not None else "-"
        hud_note = (
            f"difficulty={self.difficulty}, empty={empties}/81, mistakes={self._mistakes}, "
            f"conflicts={conflicts}, selected={sel_txt}"
        )
        prompt = (
            "Solve the 9x9 Sudoku. Rows are labeled r1..r9, columns c1..c9. "
            "Dark digits are fixed givens, blue digits are valid placements, red indicates errors/conflicts. "
            "Emit one game_control call clicking a target cell and tapping digit key '1'-'9' (or '0'/'Backspace' to clear)."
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
        rng = random.Random(self._episode_seed)
        puzzle, solution = generate_unique_puzzle(rng, self.difficulty)
        self._grid = puzzle
        self._solution = solution
        self._givens = [v != 0 for v in puzzle]
        self._selected_idx = None
        self._step_index = 0
        self._mistakes = 0
        self._terminated = False
        self._truncated = False
        self._input = InputState()
        return self._make_obs()

    def _extract_cell_and_key(self, batch: ActionBatch) -> tuple[int | None, str | None]:
        clicked: int | None = None
        key: str | None = None
        cur_x, cur_y = self._input.cursor_x, self._input.cursor_y
        for action in batch.flat_actions():
            if isinstance(action, MouseMoveAbs):
                cur_x, cur_y = float(action.x), float(action.y)
            elif isinstance(action, MouseButton) and action.button == "left" and action.state in ("click", "down"):
                cell = px_to_cell(cur_x, cur_y)
                if cell is not None:
                    clicked = cell
            elif isinstance(action, KeyState) and action.state in ("tap", "down"):
                if action.key in _CLEAR_KEYS or (len(action.key) == 1 and action.key in "123456789"):
                    key = action.key
        return clicked, key

    def oracle_step_action(self) -> dict[str, Any] | None:
        if self._terminated or self._truncated:
            return None
        choice = choose_oracle_cell(self._grid, self._solution)
        if choice is None:
            return None
        idx, digit, _reason = choice
        return sudoku_action_batch(self._state_id(), idx, digit)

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
                reward_breakdown={"correct_base": 0.0, "constraint_bonus": 0.0, "oracle_bonus": 0.0, "solve_bonus": 0.0},
                oracle_action=self.oracle_step_action(),
                oracle_reward=1.0,
                is_legal=False,
                event="invalid_protocol",
            )

        oracle_choice = choose_oracle_cell(self._grid, self._solution)
        oracle_action = sudoku_action_batch(expected_id, oracle_choice[0], oracle_choice[1]) if oracle_choice else None
        oracle_idx = oracle_choice[0] if oracle_choice else -1
        oracle_reason = oracle_choice[2] if oracle_choice else ""

        clicked, key = self._extract_cell_and_key(batch)
        self._input.apply_batch(batch, width=self.default_width, height=self.default_height)
        target_idx = clicked if clicked is not None else self._selected_idx

        if clicked is not None and key is None:
            self._selected_idx = clicked
            self._step_index += 1
            if self._step_index >= self.max_steps:
                self._truncated = True
            return StepResult(
                obs=self._make_obs(),
                reward=0.0,
                terminated=False,
                truncated=self._truncated,
                info={"selected": f"r{clicked // 9 + 1}c{clicked % 9 + 1}"},
                reward_breakdown={"correct_base": 0.0, "constraint_bonus": 0.0, "oracle_bonus": 0.0, "solve_bonus": 0.0},
                oracle_action=oracle_action,
                oracle_reward=1.0,
                is_legal=True,
                event="cell_selected",
            )

        self._step_index += 1
        if self._step_index >= self.max_steps:
            self._truncated = True

        if target_idx is None or key is None:
            return StepResult(
                obs=self._make_obs(),
                reward=0.0,
                terminated=False,
                truncated=self._truncated,
                info={"reason": "missing_cell_or_key"},
                reward_breakdown={"correct_base": 0.0, "constraint_bonus": 0.0, "oracle_bonus": 0.0, "solve_bonus": 0.0},
                oracle_action=oracle_action,
                oracle_reward=1.0,
                is_legal=False,
                event="illegal_move",
            )

        self._selected_idx = target_idx
        if self._givens[target_idx]:
            return StepResult(
                obs=self._make_obs(),
                reward=0.0,
                terminated=False,
                truncated=self._truncated,
                info={"cell": f"r{target_idx // 9 + 1}c{target_idx % 9 + 1}"},
                reward_breakdown={"correct_base": 0.0, "constraint_bonus": 0.0, "oracle_bonus": 0.0, "solve_bonus": 0.0},
                oracle_action=oracle_action,
                oracle_reward=1.0,
                is_legal=False,
                event="overwrite_given",
            )

        if key in _CLEAR_KEYS:
            prev = self._grid[target_idx]
            self._grid[target_idx] = 0
            was_wrong = prev != 0 and prev != self._solution[target_idx]
            rec = 0.15 if was_wrong else 0.0
            return StepResult(
                obs=self._make_obs(),
                reward=rec,
                terminated=False,
                truncated=self._truncated,
                info={"cell": f"r{target_idx // 9 + 1}c{target_idx % 9 + 1}", "cleared": prev},
                reward_breakdown={"correct_base": rec, "constraint_bonus": 0.0, "oracle_bonus": 0.0, "solve_bonus": 0.0},
                oracle_action=oracle_action,
                oracle_reward=1.0,
                is_legal=True,
                event="erase_wrong" if was_wrong else "erase_cell",
            )

        digit = int(key)
        expected_digit = self._solution[target_idx]
        grid_before = self._grid.copy()
        was_already_correct = grid_before[target_idx] == expected_digit
        self._grid[target_idx] = digit
        has_conflict = target_idx in find_conflicts(self._grid)

        if digit != expected_digit:
            self._mistakes += 1
            return StepResult(
                obs=self._make_obs(),
                reward=0.0,
                terminated=False,
                truncated=self._truncated,
                info={
                    "cell": f"r{target_idx // 9 + 1}c{target_idx % 9 + 1}",
                    "digit": digit,
                    "expected": expected_digit,
                    "conflict": has_conflict,
                    "oracle_reason": oracle_reason,
                },
                reward_breakdown={"correct_base": 0.0, "constraint_bonus": 0.0, "oracle_bonus": 0.0, "solve_bonus": 0.0},
                oracle_action=oracle_action,
                oracle_reward=1.0,
                is_legal=True,
                event="conflict" if has_conflict else "wrong_digit",
            )

        if was_already_correct:
            return StepResult(
                obs=self._make_obs(),
                reward=0.0,
                terminated=False,
                truncated=self._truncated,
                info={"cell": f"r{target_idx // 9 + 1}c{target_idx % 9 + 1}", "digit": digit, "redundant": True},
                reward_breakdown={"correct_base": 0.0, "constraint_bonus": 0.0, "oracle_bonus": 0.0, "solve_bonus": 0.0},
                oracle_action=oracle_action,
                oracle_reward=1.0,
                is_legal=True,
                event="redundant_fill",
            )

        eliminated = peer_eliminations(grid_before, target_idx, digit)
        constraint_bonus = 0.25 * min(1.0, eliminated / 12.0)
        is_naked = cell_candidates(grid_before, target_idx).bit_count() == 1
        oracle_bonus = 0.15 if target_idx == oracle_idx else (0.10 if is_naked else 0.0)
        solved = all(self._grid[i] == self._solution[i] for i in range(81))
        if solved:
            self._terminated = True
            self._truncated = False
        solve_bonus = 0.50 if solved else 0.0

        breakdown = {
            "correct_base": 0.60,
            "constraint_bonus": round(constraint_bonus, 6),
            "oracle_bonus": round(oracle_bonus, 6),
            "solve_bonus": round(solve_bonus, 6),
        }
        reward = round(sum(breakdown.values()), 6)
        oracle_elim = peer_eliminations(grid_before, oracle_idx, self._solution[oracle_idx]) if oracle_idx >= 0 else 0
        oracle_cb = 0.25 * min(1.0, oracle_elim / 12.0)
        oracle_solve = 0.50 if sum(1 for v in grid_before if v == 0) == 1 else 0.0
        oracle_reward = round(0.60 + oracle_cb + 0.15 + oracle_solve, 6)

        return StepResult(
            obs=self._make_obs(),
            reward=reward,
            terminated=self._terminated,
            truncated=self._truncated,
            info={
                "cell": f"r{target_idx // 9 + 1}c{target_idx % 9 + 1}",
                "digit": digit,
                "eliminated_candidates": eliminated,
                "oracle_cell": f"r{oracle_idx // 9 + 1}c{oracle_idx % 9 + 1}" if oracle_idx >= 0 else None,
                "oracle_reason": oracle_reason,
                "empty_left": sum(1 for v in self._grid if v == 0),
                "solved": solved,
            },
            reward_breakdown=breakdown,
            oracle_action=oracle_action,
            oracle_reward=oracle_reward,
            is_legal=True,
            event="solved" if solved else "correct_digit",
        )
