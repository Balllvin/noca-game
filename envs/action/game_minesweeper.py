"""Minesweeper RL environment with exact CSP solver and crisp HUD rendering."""

from __future__ import annotations

import math
import random
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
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
    InputState,
    MouseButton,
    MouseMoveAbs,
    MouseMoveRel,
    ProtocolValidationError,
    single_tick_batch,
)

from ._common import (
    encode_png,
    load_font,
    text_size,
)

PRESETS: dict[str, tuple[int, int, int, int]] = {
    # name: (rows, cols, mines, cell_px)
    "9x9": (9, 9, 10, 48),
    "easy": (9, 9, 10, 48),
    "12x12": (12, 12, 20, 40),
    "medium": (12, 12, 20, 40),
    "16x16": (16, 16, 40, 34),
    "hard": (16, 16, 40, 34),
}

NUMBER_COLORS: dict[int, tuple[int, int, int]] = {
    1: (29, 78, 216),
    2: (21, 128, 61),
    3: (185, 28, 28),
    4: (67, 56, 202),
    5: (146, 64, 14),
    6: (15, 118, 110),
    7: (30, 41, 59),
    8: (100, 116, 139),
}

MAX_EXACT_COMPONENT_VARS = 20
MAX_EXACT_BACKTRACK_NODES = 40_000


@dataclass
class SolverResult:
    known_safe: set[tuple[int, int]] = field(default_factory=set)
    known_mine: set[tuple[int, int]] = field(default_factory=set)
    probs: dict[tuple[int, int], float] = field(default_factory=dict)
    exact: bool = True
    consistent: bool = True


def _neighbors(rows: int, cols: int, r: int, c: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for dr in (-1, 0, 1):
        nr = r + dr
        if nr < 0 or nr >= rows:
            continue
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nc = c + dc
            if 0 <= nc < cols:
                out.append((nr, nc))
    return out


def solve_minesweeper_constraints(
    rows: int,
    cols: int,
    total_mines: int,
    revealed: set[tuple[int, int]],
    clues: dict[tuple[int, int], int],
    *,
    max_comp_vars: int = MAX_EXACT_COMPONENT_VARS,
    max_nodes: int = MAX_EXACT_BACKTRACK_NODES,
) -> SolverResult:
    """Exact CSP solver (subset reduction + connected-component DP with global mine count).

    Uses revealed clues over unrevealed cells ONLY (ignores player flags so a
    wrong flag can never corrupt soundness).
    """
    result = SolverResult()
    unrevealed = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in revealed]
    if not unrevealed:
        return result

    if not revealed:
        p = total_mines / len(unrevealed)
        result.probs = {cell: p for cell in unrevealed}
        return result

    constraints: list[tuple[frozenset[tuple[int, int]], int]] = []
    for r, c in revealed:
        k = clues.get((r, c), 0)
        adj_u = frozenset(n for n in _neighbors(rows, cols, r, c) if n not in revealed)
        if adj_u:
            constraints.append((adj_u, k))

    known_safe: set[tuple[int, int]] = set()
    known_mine: set[tuple[int, int]] = set()
    changed = True

    while changed:
        changed = False
        reduced: dict[frozenset[tuple[int, int]], int] = {}
        for scope, target in constraints:
            rem_scope = set()
            rem_target = target
            for cell in scope:
                if cell in known_mine:
                    rem_target -= 1
                elif cell in known_safe:
                    continue
                else:
                    rem_scope.add(cell)
            if rem_target < 0 or rem_target > len(rem_scope):
                result.consistent = False
                return result
            if not rem_scope:
                continue
            if rem_target == 0:
                for cell in rem_scope:
                    if cell not in known_safe:
                        known_safe.add(cell)
                        changed = True
                continue
            if rem_target == len(rem_scope):
                for cell in rem_scope:
                    if cell not in known_mine:
                        known_mine.add(cell)
                        changed = True
                continue
            fs = frozenset(rem_scope)
            if fs in reduced:
                if reduced[fs] != rem_target:
                    result.consistent = False
                    return result
            else:
                reduced[fs] = rem_target

        # Global remaining-mine bound check
        rem_cells = [u for u in unrevealed if u not in known_safe and u not in known_mine]
        rem_mines = total_mines - len(known_mine)
        if rem_mines < 0 or rem_mines > len(rem_cells):
            result.consistent = False
            return result
        if rem_mines == 0 and rem_cells:
            known_safe.update(rem_cells)
            changed = True
            constraints = list(reduced.items())
            continue
        if rem_mines == len(rem_cells) and rem_cells:
            known_mine.update(rem_cells)
            changed = True
            constraints = list(reduced.items())
            continue

        # Pairwise subset reduction (A < B => B - A = tb - ta)
        items = list(reduced.items())
        new_items: list[tuple[frozenset[tuple[int, int]], int]] = list(items)
        # Index constraints by smallest cell? Usually <= 120 constraints so O(m^2) is < 0.2ms.
        for i in range(len(items)):
            sa, ta = items[i]
            if len(sa) > 8:
                continue
            for j in range(len(items)):
                if i == j:
                    continue
                sb, tb = items[j]
                if len(sa) < len(sb) and sa.issubset(sb):
                    diff = sb - sa
                    td = tb - ta
                    if td < 0 or td > len(diff):
                        result.consistent = False
                        return result
                    if td == 0:
                        for cell in diff:
                            if cell not in known_safe:
                                known_safe.add(cell)
                                changed = True
                    elif td == len(diff):
                        for cell in diff:
                            if cell not in known_mine:
                                known_mine.add(cell)
                                changed = True
                    elif diff not in reduced:
                        reduced[diff] = td
                        new_items.append((diff, td))
                        changed = True
        constraints = new_items

    result.known_safe = set(known_safe)
    result.known_mine = set(known_mine)
    for cell in known_safe:
        result.probs[cell] = 0.0
    for cell in known_mine:
        result.probs[cell] = 1.0

    rem_cells = [u for u in unrevealed if u not in known_safe and u not in known_mine]
    rem_mines = total_mines - len(known_mine)
    if not rem_cells:
        return result

    active_constraints = [(scope, target) for scope, target in constraints if scope]
    frontier_set: set[tuple[int, int]] = set()
    for scope, _ in active_constraints:
        frontier_set.update(scope)
    interior = [u for u in rem_cells if u not in frontier_set]

    if not active_constraints:
        p = rem_mines / len(rem_cells)
        for u in rem_cells:
            result.probs[u] = p
        return result

    # Partition frontier variables into connected components.
    adj_vars: dict[tuple[int, int], set[tuple[int, int]]] = {v: set() for v in frontier_set}
    for scope, _ in active_constraints:
        slist = list(scope)
        for a in slist:
            adj_vars[a].update(slist)
            adj_vars[a].discard(a)

    components: list[list[tuple[int, int]]] = []
    seen: set[tuple[int, int]] = set()
    for v in sorted(frontier_set):
        if v in seen:
            continue
        q = deque([v])
        seen.add(v)
        comp: list[tuple[int, int]] = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in sorted(adj_vars[cur]):
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        components.append(comp)

    # Enumerate valid assignments per component.
    comp_data: list[tuple[list[tuple[int, int]], dict[int, int], dict[int, list[int]]]] = []
    all_exact = True
    for comp in components:
        comp_set = set(comp)
        comp_cons = [(s, t) for s, t in active_constraints if s.issubset(comp_set)]
        if len(comp) > max_comp_vars:
            all_exact = False
            # Local upper-bound estimate per variable from tightest constraint.
            for v in comp:
                est = max((t / len(s) for s, t in comp_cons if v in s), default=rem_mines / len(rem_cells))
                result.probs[v] = min(0.999, max(0.001, est))
            continue

        var_to_idx = {v: idx for idx, v in enumerate(comp)}
        # Order variables by degree descending for fast pruning.
        order = sorted(range(len(comp)), key=lambda i: len(adj_vars[comp[i]]), reverse=True)
        idx_cons: list[tuple[list[int], int]] = [([var_to_idx[v] for v in s], t) for s, t in comp_cons]
        var_cons: list[list[int]] = [[] for _ in range(len(comp))]
        for ci, (vs, _) in enumerate(idx_cons):
            for vi in vs:
                var_cons[vi].append(ci)

        con_assigned_mines = [0] * len(idx_cons)
        con_unassigned = [len(vs) for vs, _ in idx_cons]
        assign = [0] * len(comp)
        dist: dict[int, int] = {}
        hits: dict[int, list[int]] = {}
        nodes = 0
        aborted = False

        def dfs(pos: int, mines_so_far: int) -> None:
            nonlocal nodes, aborted
            if aborted or mines_so_far > rem_mines:
                return
            nodes += 1
            if nodes > max_nodes:
                aborted = True
                return
            if pos == len(comp):
                dist[mines_so_far] = dist.get(mines_so_far, 0) + 1
                h = hits.get(mines_so_far)
                if h is None:
                    h = [0] * len(comp)
                    hits[mines_so_far] = h
                for vi, val in enumerate(assign):
                    if val:
                        h[vi] += 1
                return
            vi = order[pos]
            for val in (0, 1):
                ok = True
                touched = var_cons[vi]
                for ci in touched:
                    con_unassigned[ci] -= 1
                    con_assigned_mines[ci] += val
                    target = idx_cons[ci][1]
                    if con_assigned_mines[ci] > target or con_assigned_mines[ci] + con_unassigned[ci] < target:
                        ok = False
                if ok:
                    assign[vi] = val
                    dfs(pos + 1, mines_so_far + val)
                for ci in touched:
                    con_assigned_mines[ci] -= val
                    con_unassigned[ci] += 1

        dfs(0, 0)
        if aborted or not dist:
            if not aborted and not dist:
                result.consistent = False
                return result
            all_exact = False
            for v in comp:
                est = max((t / len(s) for s, t in comp_cons if v in s), default=rem_mines / len(rem_cells))
                result.probs[v] = min(0.999, max(0.001, est))
            continue
        comp_data.append((comp, dist, hits))

    result.exact = all_exact
    if not all_exact:
        for u in interior:
            result.probs[u] = rem_mines / len(rem_cells)
        return result

    # Combine component distributions exactly with interior binomial counts.
    n_comp = len(comp_data)
    pref: list[dict[int, int]] = [{0: 1}]
    for _, dist, _ in comp_data:
        nxt: dict[int, int] = {}
        for pm, pw in pref[-1].items():
            for cm, cw in dist.items():
                tm = pm + cm
                if tm <= rem_mines:
                    nxt[tm] = nxt.get(tm, 0) + pw * cw
        pref.append(nxt)

    suff: list[dict[int, int]] = [{} for _ in range(n_comp + 1)]
    suff[n_comp] = {0: 1}
    for i in range(n_comp - 1, -1, -1):
        dist = comp_data[i][1]
        nxt = {}
        for sm, sw in suff[i + 1].items():
            for cm, cw in dist.items():
                tm = sm + cm
                if tm <= rem_mines:
                    nxt[tm] = nxt.get(tm, 0) + sw * cw
        suff[i] = nxt

    num_int = len(interior)
    total_ways = 0
    int_mine_num = 0
    for fm, fw in pref[n_comp].items():
        im = rem_mines - fm
        if 0 <= im <= num_int:
            ways = fw * math.comb(num_int, im)
            total_ways += ways
            int_mine_num += ways * im

    if total_ways == 0:
        result.consistent = False
        return result

    for u in interior:
        if int_mine_num == 0:
            result.known_safe.add(u)
            result.probs[u] = 0.0
        elif int_mine_num == total_ways * num_int:
            result.known_mine.add(u)
            result.probs[u] = 1.0
        else:
            result.probs[u] = int_mine_num / (total_ways * num_int)

    for i, (comp, dist, hits) in enumerate(comp_data):
        other: dict[int, int] = {}
        for pm, pw in pref[i].items():
            for sm, sw in suff[i + 1].items():
                tm = pm + sm
                if tm <= rem_mines:
                    other[tm] = other.get(tm, 0) + pw * sw
        weights: dict[int, int] = {}
        for cm in dist:
            w = 0
            for om, ow in other.items():
                im = rem_mines - cm - om
                if 0 <= im <= num_int:
                    w += ow * math.comb(num_int, im)
            weights[cm] = w
        for vi, cell in enumerate(comp):
            num = 0
            for cm, hvec in hits.items():
                if hvec[vi]:
                    num += hvec[vi] * weights[cm]
            if num == 0:
                result.known_safe.add(cell)
                result.probs[cell] = 0.0
            elif num == total_ways:
                result.known_mine.add(cell)
                result.probs[cell] = 1.0
            else:
                result.probs[cell] = num / total_ways

    return result


class MinesweeperEnv(GameEnv):
    """Pixel-rendered Minesweeper with exact CSP action grading and oracle."""

    game_id = "minesweeper"
    default_width = 476
    default_height = 542
    tick_hz = 1
    visible_hud_fields = ("mines", "flags", "safe_left", "step", "status", "grid_size", "split")

    def __init__(self, preset: str = "9x9", max_steps: int = 400) -> None:
        if preset not in PRESETS:
            raise ValueError(f"Unknown Minesweeper preset {preset!r}; choose from {sorted(PRESETS)}")
        self.preset = preset
        self.rows, self.cols, self.total_mines, self.cell_px = PRESETS[preset]
        self.max_steps = max_steps

        self.hud_h = 68
        self.margin = 16
        self.hdr_w = 28
        self.hdr_h = 26
        self.grid_x0 = self.margin + self.hdr_w
        self.grid_y0 = self.hud_h + self.hdr_h
        self.width = self.grid_x0 + self.cols * self.cell_px + self.margin
        self.height = self.grid_y0 + self.rows * self.cell_px + self.margin
        self.default_width = self.width
        self.default_height = self.height

        self.split: Split = "train"
        self._raw_seed = 0
        self.seed = 0
        self.rng = random.Random(0)
        self.mines: set[tuple[int, int]] = set()
        self.clues: dict[tuple[int, int], int] = {}
        self.revealed: set[tuple[int, int]] = set()
        self.flagged: set[tuple[int, int]] = set()
        self.mines_placed = False
        self.exploded_cell: tuple[int, int] | None = None
        self.last_click_px: tuple[int, int] | None = None
        self.step_index = 0
        self.status = "playing"  # playing | win | loss
        self._input = InputState()
        self._state_id = ""

    def cell_center_px(self, r: int, c: int) -> tuple[int, int]:
        """Return exact capture_px center for grid cell (r, c)."""
        x = self.grid_x0 + c * self.cell_px + self.cell_px // 2
        y = self.grid_y0 + r * self.cell_px + self.cell_px // 2
        return (x, y)

    def px_to_cell(self, x: float, y: float) -> tuple[int, int] | None:
        """Map capture_px coordinates to (r, c), or None if outside the board."""
        c = int((x - self.grid_x0) // self.cell_px)
        r = int((y - self.grid_y0) // self.cell_px)
        if 0 <= r < self.rows and 0 <= c < self.cols and x >= self.grid_x0 and y >= self.grid_y0:
            return (r, c)
        return None

    def _place_mines(self, safe_r: int, safe_c: int) -> None:
        excluded = {(safe_r, safe_c)}
        if self.rows * self.cols - 9 >= self.total_mines:
            excluded.update(_neighbors(self.rows, self.cols, safe_r, safe_c))
        candidates = [(r, c) for r in range(self.rows) for c in range(self.cols) if (r, c) not in excluded]
        self.mines = set(self.rng.sample(candidates, self.total_mines))
        self.clues = {}
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) in self.mines:
                    continue
                cnt = sum(1 for nb in _neighbors(self.rows, self.cols, r, c) if nb in self.mines)
                self.clues[(r, c)] = cnt
        self.mines_placed = True

    def _flood_reveal(self, r: int, c: int) -> int:
        q = deque([(r, c)])
        added = 0
        while q:
            cr, cc = q.popleft()
            if (cr, cc) in self.revealed:
                continue
            self.revealed.add((cr, cc))
            self.flagged.discard((cr, cc))
            added += 1
            if self.clues[(cr, cc)] == 0:
                for nb in _neighbors(self.rows, self.cols, cr, cc):
                    if nb not in self.revealed and nb not in self.mines:
                        q.append(nb)
        return added

    def solve(self) -> SolverResult:
        vis_clues = {cell: self.clues[cell] for cell in self.revealed if cell in self.clues}
        return solve_minesweeper_constraints(self.rows, self.cols, self.total_mines, self.revealed, vis_clues)

    def oracle_action_spec(self) -> dict[str, Any]:
        """Return the optimal exact-CSP next action (click pixel + button + grade label)."""
        if self.status != "playing":
            return {"button": "left", "cell": None, "x": self.width // 2, "y": self.height // 2, "kind": "terminal"}
        if not self.mines_placed:
            r, c = self.rows // 2, self.cols // 2
            x, y = self.cell_center_px(r, c)
            return {"button": "left", "cell": (r, c), "x": x, "y": y, "kind": "safe_first_click", "risk": 0.0}

        sol = self.solve()
        # 1. Remove any wrong flag on a provably safe cell.
        wrong_flags = sorted(self.flagged & sol.known_safe)
        if wrong_flags:
            r, c = wrong_flags[0]
            x, y = self.cell_center_px(r, c)
            return {"button": "right", "cell": (r, c), "x": x, "y": y, "kind": "unflag_wrong_flag", "risk": 0.0}
        # 2. Reveal provably safe unrevealed cell (prefer cells adjacent to frontier, then center).
        safe_unrev = sorted(
            (c for c in sol.known_safe if c not in self.revealed and c not in self.flagged),
            key=lambda rc: (abs(rc[0] - self.rows / 2) + abs(rc[1] - self.cols / 2), rc[0], rc[1]),
        )
        if safe_unrev:
            r, c = safe_unrev[0]
            x, y = self.cell_center_px(r, c)
            return {"button": "left", "cell": (r, c), "x": x, "y": y, "kind": "provably_safe_reveal", "risk": 0.0}
        # 3. Flag provably mine cell if not flagged yet.
        unflagged_mines = sorted(c for c in sol.known_mine if c not in self.flagged and c not in self.revealed)
        if unflagged_mines:
            r, c = unflagged_mines[0]
            x, y = self.cell_center_px(r, c)
            return {"button": "right", "cell": (r, c), "x": x, "y": y, "kind": "provably_mine_flag", "risk": 1.0}
        # 4. Forced guess: minimize exact mine probability (prefer corners/edges on tie).
        candidates = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in self.revealed and (r, c) not in self.flagged
        ]
        if not candidates:
            # All non-revealed cells are flagged; unflag lowest-risk wrongly flagged cell if any.
            flagged_list = sorted(self.flagged, key=lambda rc: sol.probs.get(rc, 1.0))
            r, c = flagged_list[0]
            x, y = self.cell_center_px(r, c)
            return {"button": "right", "cell": (r, c), "x": x, "y": y, "kind": "unflag_wrong_flag", "risk": sol.probs.get((r, c), 0.5)}

        best_cell = min(
            candidates,
            key=lambda rc: (
                sol.probs.get(rc, 0.5),
                abs(rc[0] - self.rows / 2) + abs(rc[1] - self.cols / 2),
                rc[0],
                rc[1],
            ),
        )
        r, c = best_cell
        x, y = self.cell_center_px(r, c)
        return {
            "button": "left",
            "cell": (r, c),
            "x": x,
            "y": y,
            "kind": "unavoidable_guess_optimal",
            "risk": sol.probs.get(best_cell, 0.5),
        }

    def _next_state_id(self) -> str:
        return f"minesweeper:{self.preset}:{self.split}:{self._raw_seed}:s{self.step_index}"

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
        self.mines = set()
        self.clues = {}
        self.revealed = set()
        self.flagged = set()
        self.mines_placed = False
        self.exploded_cell = None
        self.last_click_px = None
        self.step_index = 0
        self.status = "playing"
        self._input = InputState()
        self._state_id = self._next_state_id()
        return self._state_summary()

    def reset(self, seed: int, split: Split = "train") -> GameObs:
        self.reset_state(seed=seed, split=split)
        return self._make_obs()

    def oracle_step_action(self) -> dict[str, Any] | None:
        if self.status != "playing":
            return None
        spec = self.oracle_action_spec()
        if spec.get("cell") is None:
            return None
        btn = "right" if spec["button"] == "right" else "left"
        return single_tick_batch(
            self._state_id,
            [
                MouseMoveAbs(x=int(spec["x"]), y=int(spec["y"])),
                MouseButton(button=btn, state="click"),
            ],
            dt_ms=0,
        )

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
                reward_breakdown={"action_quality": 0.0, "progress": 0.0, "terminal_bonus": 0.0},
                oracle_action=oracle_act,
                oracle_reward=1.0 if oracle_act is not None else 0.0,
                is_legal=False,
                event=f"protocol_error:{exc.code}",
            )

        oracle_act = self.oracle_step_action()
        click_result: dict[str, Any] | None = None
        for tick in batch.ticks:
            for act in tick.actions:
                if isinstance(act, MouseMoveRel):
                    self._input.cursor_x = max(0.0, min(self.width - 1.0, self._input.cursor_x + act.dx))
                    self._input.cursor_y = max(0.0, min(self.height - 1.0, self._input.cursor_y + act.dy))
                    self._input.accum_dx += float(act.dx)
                    self._input.accum_dy += float(act.dy)
                else:
                    self._input.apply_action(act, width=self.width, height=self.height)
                if isinstance(act, MouseButton) and act.state in ("click", "down"):
                    if click_result is None and self.status == "playing":
                        click_result = self.apply_click(self._input.cursor_x, self._input.cursor_y, button=act.button)
            self._input.tick_ms += tick.dt_ms

        if click_result is None:
            self.step_index += 1
            self._state_id = self._next_state_id()
            return StepResult(
                obs=self._make_obs(),
                reward=0.0,
                terminated=self.status != "playing",
                truncated=self.step_index >= self.max_steps and self.status == "playing",
                info=self._state_summary(),
                reward_breakdown={"action_quality": 0.0, "progress": 0.0, "terminal_bonus": 0.0},
                oracle_action=oracle_act,
                oracle_reward=1.0 if oracle_act is not None else 0.0,
                is_legal=True,
                event="no_click",
            )

        self._state_id = self._next_state_id()
        return StepResult(
            obs=self._make_obs(),
            reward=float(click_result["reward"]),
            terminated=bool(click_result["terminated"]),
            truncated=bool(click_result["truncated"]),
            info={
                "cell": click_result.get("cell"),
                "oracle_kind": click_result["oracle_spec"].get("kind"),
                **click_result.get("state", self._state_summary()),
            },
            reward_breakdown=dict(click_result["reward_breakdown"]),
            oracle_action=oracle_act,
            oracle_reward=float(click_result["oracle_reward"]),
            is_legal=bool(click_result["is_legal"]),
            event=str(click_result["event"]),
        )

    def apply_click(self, x: float, y: float, button: str = "left") -> dict[str, Any]:
        """Apply a left (reveal) or right (flag/unflag) click at capture_px (x, y)."""
        self.step_index += 1
        btn = button.lower()
        self.last_click_px = (int(round(x)), int(round(y)))
        cell = self.px_to_cell(x, y)

        if cell is None or btn not in ("left", "right"):
            return {
                "reward": 0.0,
                "reward_breakdown": {"action_quality": 0.0, "progress": 0.0, "terminal_bonus": 0.0},
                "terminated": self.status != "playing",
                "truncated": self.step_index >= self.max_steps and self.status == "playing",
                "is_legal": False,
                "event": "out_of_bounds" if cell is None else f"unsupported_button:{btn}",
                "oracle_reward": 1.0 if self.status == "playing" else 0.0,
                "oracle_spec": self.oracle_action_spec(),
                "hint": f"Click inside grid x=[{self.grid_x0},{self.grid_x0 + self.cols * self.cell_px - 1}], y=[{self.grid_y0},{self.grid_y0 + self.rows * self.cell_px - 1}] with left or right button.",
            }

        if self.status != "playing":
            return {
                "reward": 0.0,
                "reward_breakdown": {"action_quality": 0.0, "progress": 0.0, "terminal_bonus": 0.0},
                "terminated": True,
                "truncated": False,
                "is_legal": False,
                "event": "already_terminal",
                "oracle_reward": 0.0,
                "oracle_spec": self.oracle_action_spec(),
                "hint": "Episode already ended.",
            }

        sol = self.solve()
        oracle_spec = self.oracle_action_spec()
        oracle_reward = 1.0 if oracle_spec["kind"] in ("safe_first_click", "provably_safe_reveal", "provably_mine_flag", "unflag_wrong_flag") else 0.60

        r, c = cell
        safe_total = self.rows * self.cols - self.total_mines
        reward_q = 0.0
        progress = 0.0
        term_bonus = 0.0
        event = ""
        is_legal = True

        if btn == "right":
            if cell in self.revealed:
                event = "redundant_flag"
                reward_q = 0.0
            elif cell in self.flagged:
                self.flagged.remove(cell)
                if cell in sol.known_safe:
                    event = "unflag_wrong_flag"
                    reward_q = 0.90
                elif cell in sol.known_mine:
                    event = "unflag_correct_mine"
                    reward_q = 0.0
                else:
                    event = "unflag_uncertain"
                    reward_q = 0.25
            else:
                self.flagged.add(cell)
                if cell in sol.known_mine:
                    event = "provably_mine_flag"
                    reward_q = 0.95
                elif cell in sol.known_safe:
                    event = "wrong_flag_safe_cell"
                    reward_q = 0.0
                else:
                    event = "wrong_flag_uncertain"
                    reward_q = 0.05
        else:  # left click -> reveal
            if cell in self.revealed:
                event = "redundant_click"
                reward_q = 0.0
            elif cell in self.flagged:
                event = "redundant_click_flagged"
                reward_q = 0.0
            elif not self.mines_placed:
                self._place_mines(r, c)
                added = self._flood_reveal(r, c)
                event = "safe_first_click"
                reward_q = 1.0
                progress = min(0.20, 0.20 * (added / max(1, safe_total)))
            else:
                p_mine = sol.probs.get(cell, 0.5)
                has_provably_safe = any(sc not in self.revealed and sc not in self.flagged for sc in sol.known_safe)
                unrevealed_unflagged = [
                    (rr, cc)
                    for rr in range(self.rows)
                    for cc in range(self.cols)
                    if (rr, cc) not in self.revealed and (rr, cc) not in self.flagged
                ]
                min_p = min((sol.probs.get(u, 0.5) for u in unrevealed_unflagged), default=1.0)

                if cell in self.mines:
                    self.exploded_cell = cell
                    self.status = "loss"
                    if cell in sol.known_mine:
                        event = "provably_mine_click"
                        reward_q = 0.0
                    elif has_provably_safe:
                        event = "avoidable_mine_click"
                        reward_q = 0.0
                    elif p_mine <= min_p + 1e-6:
                        event = "unavoidable_guess_optimal_loss"
                        reward_q = 0.40
                    else:
                        event = "suboptimal_guess_loss"
                        reward_q = 0.10
                else:
                    added = self._flood_reveal(r, c)
                    progress = min(0.20, 0.20 * (added / max(1, safe_total)))
                    if cell in sol.known_safe:
                        event = "provably_safe_reveal"
                        reward_q = 1.0
                    elif has_provably_safe:
                        event = "lucky_unsafe_guess"
                        reward_q = 0.15
                    elif p_mine <= min_p + 1e-6:
                        event = "unavoidable_guess_optimal"
                        reward_q = 0.65
                    else:
                        event = "suboptimal_guess_survived"
                        reward_q = 0.30

        if self.status == "playing" and self.mines_placed and len(self.revealed) >= safe_total:
            self.status = "win"
            term_bonus = 0.25
            # Auto-flag remaining mines on win for crisp final frame.
            self.flagged.update(self.mines)

        terminated = self.status in ("win", "loss")
        truncated = (not terminated) and (self.step_index >= self.max_steps)
        # Non-negative bounded reward in [0.0, 1.45]; deadly mistakes score strictly 0.0.
        total_reward = round(reward_q + progress + term_bonus, 6)
        return {
            "reward": total_reward,
            "reward_breakdown": {
                "action_quality": round(reward_q, 6),
                "progress": round(progress, 6),
                "terminal_bonus": round(term_bonus, 6),
            },
            "terminated": terminated,
            "truncated": truncated,
            "is_legal": is_legal,
            "event": event,
            "oracle_reward": round(oracle_reward, 6),
            "oracle_spec": oracle_spec,
            "cell": cell,
            "state": self._state_summary(),
        }

    def _state_summary(self) -> dict[str, Any]:
        safe_total = self.rows * self.cols - self.total_mines
        return {
            "rows": self.rows,
            "cols": self.cols,
            "mines_total": self.total_mines,
            "flags": len(self.flagged),
            "mines_left": self.total_mines - len(self.flagged),
            "safe_left": max(0, safe_total - len(self.revealed)),
            "step": self.step_index,
            "status": self.status,
            "split": self.split,
            "seed": self.seed,
        }

    def render_image(self) -> Image.Image:
        img = Image.new("RGB", (self.width, self.height), (22, 27, 38))
        draw = ImageDraw.Draw(img)

        f_hud = load_font(15, mono=True, bold=True)
        f_sub = load_font(12, mono=True, bold=False)
        f_hdr = load_font(12, mono=True, bold=True)
        f_num = load_font(max(16, int(self.cell_px * 0.56)), mono=True, bold=True)

        # Top HUD panel
        draw.rectangle([0, 0, self.width, self.hud_h], fill=(15, 23, 42))
        draw.line([0, self.hud_h - 1, self.width, self.hud_h - 1], fill=(56, 72, 102), width=2)

        st = self._state_summary()
        status_color = (74, 222, 128) if st["status"] == "win" else ((248, 113, 113) if st["status"] == "loss" else (96, 165, 250))
        row1 = f"MINES:{st['mines_left']:>2}  FLAGS:{st['flags']:>2}  SAFE:{st['safe_left']:>3}  STEP:{st['step']:>3}"
        draw.text((14, 12), row1, font=f_hud, fill=(241, 245, 249))

        status_label = st["status"].upper()
        sw, _ = text_size(draw, status_label, f_hud)
        draw.rectangle([self.width - sw - 26, 9, self.width - 12, 34], fill=(30, 41, 59), outline=status_color, width=2)
        draw.text((self.width - sw - 19, 12), status_label, font=f_hud, fill=status_color)

        row2 = f"MINESWEEPER {self.rows}x{self.cols} ({self.total_mines}) | L-Click Reveal  R-Click Flag | {self.split}"
        draw.text((14, 41), row2, font=f_sub, fill=(148, 163, 184))

        # Column and row headers (1-indexed for crisp human/VLM readability)
        for c in range(self.cols):
            lbl = str(c + 1)
            lw, lh = text_size(draw, lbl, f_hdr)
            cx = self.grid_x0 + c * self.cell_px + (self.cell_px - lw) // 2
            cy = self.hud_h + (self.hdr_h - lh) // 2
            draw.text((cx, cy), lbl, font=f_hdr, fill=(203, 213, 225))
        for r in range(self.rows):
            lbl = str(r + 1)
            lw, lh = text_size(draw, lbl, f_hdr)
            rx = self.margin + (self.hdr_w - lw) // 2 - 2
            ry = self.grid_y0 + r * self.cell_px + (self.cell_px - lh) // 2
            draw.text((rx, ry), lbl, font=f_hdr, fill=(203, 213, 225))

        # Grid outer border
        gx1 = self.grid_x0 + self.cols * self.cell_px
        gy1 = self.grid_y0 + self.rows * self.cell_px
        draw.rectangle([self.grid_x0 - 2, self.grid_y0 - 2, gx1 + 1, gy1 + 1], fill=(10, 14, 22), outline=(71, 85, 105), width=2)

        for r in range(self.rows):
            for c in range(self.cols):
                x0 = self.grid_x0 + c * self.cell_px
                y0 = self.grid_y0 + r * self.cell_px
                x1 = x0 + self.cell_px - 1
                y1 = y0 + self.cell_px - 1
                cell = (r, c)

                if cell in self.revealed:
                    draw.rectangle([x0, y0, x1, y1], fill=(229, 234, 242), outline=(182, 192, 207), width=1)
                    k = self.clues.get(cell, 0)
                    if k > 0:
                        txt = str(k)
                        tw, th = text_size(draw, txt, f_num)
                        draw.text((x0 + (self.cell_px - tw) // 2, y0 + (self.cell_px - th) // 2 - 1), txt, font=f_num, fill=NUMBER_COLORS[k])
                elif self.status == "loss" and cell in self.mines:
                    bg = (220, 38, 38) if cell == self.exploded_cell else (203, 213, 225)
                    draw.rectangle([x0, y0, x1, y1], fill=bg, outline=(100, 116, 139), width=1)
                    cx, cy = x0 + self.cell_px // 2, y0 + self.cell_px // 2
                    rad = max(5, int(self.cell_px * 0.25))
                    draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(15, 23, 42))
                    for dx, dy in ((rad + 3, 0), (-rad - 3, 0), (0, rad + 3), (0, -rad - 3)):
                        draw.line([cx, cy, cx + dx, cy + dy], fill=(15, 23, 42), width=2)
                    draw.ellipse([cx - 2, cy - 2, cx + 1, cy + 1], fill=(241, 245, 249))
                else:
                    # Raised unrevealed bevel tile
                    draw.rectangle([x0, y0, x1, y1], fill=(100, 116, 139))
                    draw.line([x0, y0, x1, y0], fill=(160, 174, 192), width=2)
                    draw.line([x0, y0, x0, y1], fill=(160, 174, 192), width=2)
                    draw.line([x0, y1, x1, y1], fill=(51, 65, 85), width=2)
                    draw.line([x1, y0, x1, y1], fill=(51, 65, 85), width=2)
                    if cell in self.flagged:
                        cx, cy = x0 + self.cell_px // 2, y0 + self.cell_px // 2
                        s = max(6, int(self.cell_px * 0.28))
                        # Flagpole + base + bright crimson pennant
                        draw.line([cx - s // 3, cy - s, cx - s // 3, cy + s], fill=(15, 23, 42), width=3)
                        draw.line([cx - s, cy + s, cx + s, cy + s], fill=(15, 23, 42), width=3)
                        draw.polygon([(cx - s // 3 + 1, cy - s), (cx + s, cy - s // 3), (cx - s // 3 + 1, cy + s // 5)], fill=(239, 68, 68))

        return img

    def render_png(self) -> bytes:
        return encode_png(self.render_image())

    def visible_hud_note(self) -> str:
        return (
            f"All state is visible in pixels: {self.rows}x{self.cols} grid (rows 1-{self.rows}, cols 1-{self.cols}), "
            f"grid top-left pixel ({self.grid_x0},{self.grid_y0}), cell size {self.cell_px}px, "
            "top HUD shows MINES remaining, FLAGS placed, SAFE cells left, STEP, STATUS, and split. "
            "Left-click reveals a cell; right-click toggles a flag."
        )

    def task_prompt(self) -> str:
        return (
            f"Play Minesweeper ({self.rows}x{self.cols}, {self.total_mines} mines). "
            "Inspect the rendered grid numbers and top HUD counters. Choose the safest next action: "
            "left-click a provably safe tile to reveal it, or right-click a provably mine tile to flag it. "
            "If forced to guess, click the tile with the lowest mine risk. Never click a revealed tile or known mine."
        )
