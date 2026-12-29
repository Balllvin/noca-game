"""CS2 / CS:GO Hugging Face frame-action replay adapter with strict HUD linting.

No fake world physics: episodes step through verified frame-aligned action logs
(or deterministic offline synthetic mini-fixtures for CI) and score predicted
game_control batches with exact directional/delta imitation metrics.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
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
    GameAction,
    InputState,
    KeyState,
    MouseButton,
    MouseMoveRel,
    Noop,
    ProtocolValidationError,
    canonicalize_key,
    validate_game_control_args,
)

from ._common import encode_png, lint_observable_text, load_font

REPLAY_WIDTH = 640
REPLAY_HEIGHT = 400


@dataclass(frozen=True)
class HFDatasetSpec:
    repo_id: str
    status: str  # verified | unavailable_takedown | unavailable_401
    license: str
    used_gib: float
    hud_rendered: bool
    visible_hud_fields: tuple[str, ...]
    action_format: str  # kbm_usercmd | kbm_dm | gamepad_10dof | demo_events | unavailable
    notes: str


# Verified verbatim against HF API by @game-scout (#104).
HF_CS2_DATASETS: dict[str, HFDatasetSpec] = {
    "wangyz1999/X-EGO-CS": HFDatasetSpec(
        repo_id="wangyz1999/X-EGO-CS",
        status="verified",
        license="mit",
        used_gib=420.197,
        hud_rendered=True,
        visible_hud_fields=("hp", "armor", "ammo", "round_timer", "score", "kills"),
        action_format="kbm_usercmd",
        notes="Primary CS2 source: 21,680 clips, HUD rendered, 64 Hz state_action/*.parquet + align/*.json.",
    ),
    "TeaPearce/CounterStrike_Deathmatch": HFDatasetSpec(
        repo_id="TeaPearce/CounterStrike_Deathmatch",
        status="verified",
        license="mit",
        used_gib=713.945,
        hud_rendered=True,
        visible_hud_fields=("hp", "armor", "ammo", "kills"),
        action_format="kbm_dm",
        notes="CS:GO Dust2 deathmatch video+actions (use subset dataset_dm_expert_dust2_npy_1_to_5.zip 0.60 GiB or dataset_aim_expert.tar 5.38 GiB).",
    ),
    "YeyingLab/CrossFPS-train": HFDatasetSpec(
        repo_id="YeyingLab/CrossFPS-train",
        status="verified",
        license="cc-by-nc-4.0",
        used_gib=117.321,
        hud_rendered=False,
        visible_hud_fields=(),
        action_format="gamepad_10dof",
        notes="Stage 9 crops out residual HUD; 10-DoF gamepad actions (LX,LY,RX,RY,RT,LT,R3,A,X,Y). Zero HUD questions allowed.",
    ),
    "blanchon/opencs2_dataset": HFDatasetSpec(
        repo_id="blanchon/opencs2_dataset",
        status="verified",
        license="cc-by-4.0",
        used_gib=9898.6,
        hud_rendered=False,
        visible_hud_fields=(),
        action_format="demo_events",
        notes="Events/clips parquet (HUGE: stream/subset only). Replacement for HTTP 401 blanchon/opencs2.",
    ),
    "blanchon/opencs2_dataset_demo": HFDatasetSpec(
        repo_id="blanchon/opencs2_dataset_demo",
        status="verified",
        license="cc-by-4.0",
        used_gib=1115.732,
        hud_rendered=False,
        visible_hud_fields=(),
        action_format="demo_events",
        notes="1,988 HLTV .dem binaries + analysis parquet/JSON (no rendered video).",
    ),
    "ArnieRamesh/CounterStrike-Dataset": HFDatasetSpec(
        repo_id="ArnieRamesh/CounterStrike-Dataset",
        status="verified",
        license="cc-by-nc-4.0",
        used_gib=21622.878,
        hud_rendered=False,
        visible_hud_fields=(),
        action_format="kbm_usercmd",
        notes="HUD-less! Do NOT ask for HP/Armor/Ammo/Kills/Score/Position(xyz). Visual/aim-action imitation only.",
    ),
    "RekaAI/CS2-10k": HFDatasetSpec(
        repo_id="RekaAI/CS2-10k",
        status="unavailable_takedown",
        license="unknown",
        used_gib=0.0,
        hud_rendered=False,
        visible_hud_fields=(),
        action_format="unavailable",
        notes="TAKEN DOWN BY VALVE per HF README; do not download.",
    ),
    "blanchon/opencs2": HFDatasetSpec(
        repo_id="blanchon/opencs2",
        status="unavailable_401",
        license="unknown",
        used_gib=0.0,
        hud_rendered=False,
        visible_hud_fields=(),
        action_format="unavailable",
        notes="HTTP 401 on HF API; use blanchon/opencs2_dataset or blanchon/opencs2_dataset_demo.",
    ),
}

# Mapping from X-EGO-CS 25-key column naming (k_*) into canonical game_control keys.
_XEGO_KEY_MAP: dict[str, str] = {
    "k_w": "w",
    "k_a": "a",
    "k_s": "s",
    "k_d": "d",
    "k_space": "Space",
    "k_shift": "Shift",
    "k_lshift": "Shift",
    "k_ctrl": "Ctrl",
    "k_lctrl": "Ctrl",
    "k_r": "r",
    "k_e": "e",
    "k_f": "f",
    "k_g": "g",
    "k_q": "q",
    "k_1": "1",
    "k_2": "2",
    "k_3": "3",
    "k_4": "4",
    "k_5": "5",
    "k_tab": "Tab",
    "k_b": "b",
}

_CLAUSE_SPLIT = re.compile(r"(?<=[.!?;\n])\s+")


def get_dataset_spec(repo_id: str, *, allow_unavailable: bool = False) -> HFDatasetSpec:
    if repo_id not in HF_CS2_DATASETS:
        raise ValueError(f"Unverified HF repo {repo_id!r}. Allowed: {sorted(HF_CS2_DATASETS)}")
    spec = HF_CS2_DATASETS[repo_id]
    if not allow_unavailable and spec.status != "verified":
        raise RuntimeError(f"Dataset {repo_id!r} is not downloadable ({spec.status}): {spec.notes}")
    return spec


def strip_unobservable_prompt_clauses(
    prompt: str,
    visible_hud_fields: Iterable[str],
    *,
    hud_rendered: bool,
) -> tuple[str, list[str]]:
    """Strip any sentence/clause querying unrendered HUD state; return (clean_prompt, stripped_fields)."""
    ok, initial_violations = lint_observable_text(prompt, visible_hud_fields, hud_rendered=hud_rendered)
    if ok:
        return (prompt.strip(), [])
    kept: list[str] = []
    for clause in _CLAUSE_SPLIT.split(prompt.strip()):
        c = clause.strip()
        if not c:
            continue
        c_ok, _ = lint_observable_text(c, visible_hud_fields, hud_rendered=hud_rendered)
        if c_ok:
            kept.append(c)
    cleaned = " ".join(kept).strip()
    if not cleaned:
        cleaned = "Observe the gameplay frame and emit the next frame-aligned mouse and keyboard game_control action."
    return (cleaned, initial_violations)


def _xego_row_to_actions(
    row: Mapping[str, Any],
    prev_keys: set[str],
    prev_buttons: set[str],
    *,
    deg_per_count: float = 0.08,
) -> tuple[list[GameAction], set[str], set[str]]:
    actions: list[GameAction] = []
    # Prefer direct usercmd_mouse_dx/dy; fall back to delta_yaw/delta_pitch scaled cleanly.
    if "usercmd_mouse_dx" in row or "usercmd_mouse_dy" in row:
        dx = float(row.get("usercmd_mouse_dx", 0.0) or 0.0)
        dy = float(row.get("usercmd_mouse_dy", 0.0) or 0.0)
    else:
        d_yaw = float(row.get("delta_yaw", 0.0) or 0.0)
        d_pitch = float(row.get("delta_pitch", 0.0) or 0.0)
        dx = d_yaw / max(1e-6, deg_per_count)
        dy = -d_pitch / max(1e-6, deg_per_count)

    if abs(dx) > 1e-4 or abs(dy) > 1e-4:
        actions.append(MouseMoveRel(dx=round(dx, 2), dy=round(dy, 2)))

    cur_keys: set[str] = set()
    for col, canon in _XEGO_KEY_MAP.items():
        if row.get(col):
            cur_keys.add(canon)
    for k in row.get("keys", ()) or ():
        cur_keys.add(canonicalize_key(k))

    for k in sorted(cur_keys - prev_keys):
        if len(actions) < 8:
            actions.append(KeyState(key=k, state="down"))
    for k in sorted(prev_keys - cur_keys):
        if len(actions) < 8:
            actions.append(KeyState(key=k, state="up"))

    cur_buttons: set[str] = set()
    btns = row.get("buttons", 0)
    if isinstance(btns, int):
        if btns & 1:
            cur_buttons.add("left")
        if btns & 2:
            cur_buttons.add("right")
        if btns & 4:
            cur_buttons.add("middle")
    elif isinstance(btns, Mapping):
        for b in ("left", "right", "middle"):
            if btns.get(b):
                cur_buttons.add(b)
    if row.get("fire") or row.get("attack"):
        cur_buttons.add("left")
    if row.get("ads") or row.get("attack2"):
        cur_buttons.add("right")

    for b in sorted(cur_buttons - prev_buttons):
        if len(actions) < 8:
            actions.append(MouseButton(button=b, state="down"))  # type: ignore[arg-type]
    for b in sorted(prev_buttons - cur_buttons):
        if len(actions) < 8:
            actions.append(MouseButton(button=b, state="up"))  # type: ignore[arg-type]

    if not actions:
        actions.append(Noop())
    return (actions, cur_keys, cur_buttons)


def _crossfps_row_to_actions(
    row: Mapping[str, Any],
    prev_keys: set[str],
    prev_buttons: set[str],
    *,
    stick_to_px: float = 28.0,
) -> tuple[list[GameAction], set[str], set[str]]:
    """Map CrossFPS 10-DoF gamepad (LX,LY,RX,RY,RT,LT,R3,A,X,Y) into game_control."""
    actions: list[GameAction] = []
    rx = float(row.get("RX", 0.0) or 0.0)
    ry = float(row.get("RY", 0.0) or 0.0)
    if abs(rx) > 0.04 or abs(ry) > 0.04:
        actions.append(MouseMoveRel(dx=round(rx * stick_to_px, 2), dy=round(ry * stick_to_px, 2)))

    cur_keys: set[str] = set()
    lx = float(row.get("LX", 0.0) or 0.0)
    ly = float(row.get("LY", 0.0) or 0.0)
    if lx < -0.25:
        cur_keys.add("a")
    elif lx > 0.25:
        cur_keys.add("d")
    if ly > 0.25:
        cur_keys.add("w")
    elif ly < -0.25:
        cur_keys.add("s")
    if row.get("A"):
        cur_keys.add("Space")
    if row.get("X"):
        cur_keys.add("r")
    if row.get("R3"):
        cur_keys.add("Ctrl")

    for k in sorted(cur_keys - prev_keys):
        if len(actions) < 8:
            actions.append(KeyState(key=k, state="down"))
    for k in sorted(prev_keys - cur_keys):
        if len(actions) < 8:
            actions.append(KeyState(key=k, state="up"))

    cur_buttons: set[str] = set()
    if float(row.get("RT", 0.0) or 0.0) > 0.3:
        cur_buttons.add("left")
    if float(row.get("LT", 0.0) or 0.0) > 0.3:
        cur_buttons.add("right")

    for b in sorted(cur_buttons - prev_buttons):
        if len(actions) < 8:
            actions.append(MouseButton(button=b, state="down"))  # type: ignore[arg-type]
    for b in sorted(prev_buttons - cur_buttons):
        if len(actions) < 8:
            actions.append(MouseButton(button=b, state="up"))  # type: ignore[arg-type]

    if not actions:
        actions.append(Noop())
    return (actions, cur_keys, cur_buttons)


def rows_to_action_batch(
    state_id: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    action_format: str = "kbm_usercmd",
    dt_ms: int = 16,
    initial_keys: Iterable[str] = (),
    initial_buttons: Iterable[str] = (),
) -> ActionBatch:
    """Convert 1..16 consecutive frame/tick rows into a validated game_control ActionBatch."""
    if not rows:
        return ActionBatch(state_id=state_id, ticks=(ActionTick(dt_ms=dt_ms, actions=(Noop(),)),))
    prev_keys = {canonicalize_key(k) for k in initial_keys}
    prev_buttons = set(initial_buttons)
    ticks: list[ActionTick] = []
    for row in rows[:16]:
        if action_format == "gamepad_10dof":
            acts, prev_keys, prev_buttons = _crossfps_row_to_actions(row, prev_keys, prev_buttons)
        else:
            acts, prev_keys, prev_buttons = _xego_row_to_actions(row, prev_keys, prev_buttons)
        ticks.append(ActionTick(dt_ms=dt_ms, actions=tuple(acts)))
    return ActionBatch(state_id=state_id, ticks=tuple(ticks))


@dataclass(frozen=True)
class ReplayFrame:
    rgb_png_bytes: bytes
    width: int
    height: int
    prompt: str
    target_rows: list[dict[str, Any]]
    hud_rendered: bool
    visible_hud_fields: tuple[str, ...]
    repo_id: str
    dt_ms: int = 16
    meta: dict[str, Any] = field(default_factory=dict)


def _extract_batch_signature(batch: ActionBatch) -> tuple[float, float, set[str], set[str]]:
    dx = 0.0
    dy = 0.0
    keys: set[str] = set()
    buttons: set[str] = set()
    for tick in batch.ticks:
        for act in tick.actions:
            if isinstance(act, MouseMoveRel):
                dx += float(act.dx)
                dy += float(act.dy)
            elif isinstance(act, KeyState) and act.state in ("down", "tap"):
                keys.add(act.key)
            elif isinstance(act, MouseButton) and act.state in ("down", "click"):
                buttons.add(act.button)
    return (dx, dy, keys, buttons)


def _set_f1(pred: set[str], gold: set[str]) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    inter = len(pred & gold)
    if inter == 0:
        return 0.0
    return (2.0 * inter) / (len(pred) + len(gold))


def score_action_imitation(pred_batch: ActionBatch, gold_batch: ActionBatch) -> dict[str, float]:
    """Deterministic imitation + directional/delta accuracy score summing strictly to total."""
    pdx, pdy, pkeys, pbtns = _extract_batch_signature(pred_batch)
    gdx, gdy, gkeys, gbtns = _extract_batch_signature(gold_batch)

    pmag = math.hypot(pdx, pdy)
    gmag = math.hypot(gdx, gdy)
    if gmag < 1e-4 and pmag < 1e-4:
        dir_score = 1.0
        mag_score = 1.0
    elif gmag < 1e-4 or pmag < 1e-4:
        dir_score = 0.0
        mag_score = math.exp(-abs(pmag - gmag) / 12.0)
    else:
        cos = (pdx * gdx + pdy * gdy) / (pmag * gmag)
        dir_score = max(0.0, (cos + 1.0) * 0.5)
        dist = math.hypot(pdx - gdx, pdy - gdy)
        mag_score = math.exp(-dist / max(8.0, gmag))

    key_f1 = _set_f1(pkeys, gkeys)
    btn_f1 = _set_f1(pbtns, gbtns)

    breakdown = {
        "mouse_dir": round(0.35 * dir_score, 6),
        "mouse_delta": round(0.25 * mag_score, 6),
        "key_f1": round(0.25 * key_f1, 6),
        "button_f1": round(0.15 * btn_f1, 6),
    }
    return breakdown


def _render_synthetic_replay_frame(
    rng: random.Random,
    *,
    frame_idx: int,
    hud_rendered: bool,
    repo_id: str,
    width: int = REPLAY_WIDTH,
    height: int = REPLAY_HEIGHT,
) -> tuple[bytes, dict[str, Any]]:
    img = Image.new("RGB", (width, height), (30, 38, 52))
    draw = ImageDraw.Draw(img)
    # Perspective hallway background + dust-palette wall blocks
    draw.rectangle([0, 0, width, height // 2], fill=(42, 58, 82))
    draw.rectangle([0, height // 2, width, height], fill=(92, 82, 66))
    draw.polygon([(0, 0), (180, 120), (180, 280), (0, height)], fill=(120, 106, 84), outline=(72, 62, 48))
    draw.polygon([(width, 0), (width - 180, 120), (width - 180, 280), (width, height)], fill=(112, 98, 78), outline=(72, 62, 48))

    tx = rng.randint(210, 430)
    ty = rng.randint(155, 225)
    draw.rectangle([tx - 16, ty + 10, tx + 16, ty + 62], fill=(180, 56, 56), outline=(25, 20, 20))
    draw.ellipse([tx - 11, ty - 14, tx + 11, ty + 8], fill=(244, 114, 52), outline=(255, 255, 255), width=2)

    cx, cy = width // 2, height // 2
    draw.line([cx - 10, cy, cx + 10, cy], fill=(74, 222, 128), width=2)
    draw.line([cx, cy - 10, cx, cy + 10], fill=(74, 222, 128), width=2)

    hp = rng.randint(35, 100)
    armor = rng.randint(0, 100)
    ammo = rng.randint(4, 30)
    if hud_rendered:
        f_hud = load_font(14, mono=True, bold=True)
        draw.rectangle([10, height - 38, 220, height - 10], fill=(15, 23, 42), outline=(71, 85, 105))
        draw.text((18, height - 32), f"HP {hp}  ARM {armor}", font=f_hud, fill=(241, 245, 249))
        draw.rectangle([width - 170, height - 38, width - 10, height - 10], fill=(15, 23, 42), outline=(71, 85, 105))
        draw.text((width - 158, height - 32), f"AMMO {ammo}/90", font=f_hud, fill=(250, 204, 21))
        draw.rectangle([width // 2 - 70, 10, width // 2 + 70, 34], fill=(15, 23, 42), outline=(71, 85, 105))
        draw.text((width // 2 - 54, 15), f"T 1:2{frame_idx % 10}", font=f_hud, fill=(226, 232, 240))

    dx = round((tx - cx) * 0.65, 2)
    dy = round((ty - cy) * 0.65, 2)
    meta = {"hp": hp, "armor": armor, "ammo": ammo, "target_px": [tx, ty], "repo_id": repo_id}
    row = {
        "usercmd_mouse_dx": dx,
        "usercmd_mouse_dy": dy,
        "k_w": rng.random() < 0.5,
        "k_a": rng.random() < 0.4,
        "k_d": rng.random() < 0.4,
        "buttons": 1 if (abs(tx - cx) < 40 and abs(ty - cy) < 40) else 0,
    }
    return (encode_png(img), {"row": row, "meta": meta})


def generate_synthetic_cs2_fixture(
    seed: int,
    split: Split = "train",
    *,
    repo_id: str = "wangyz1999/X-EGO-CS",
    num_frames: int = 5,
    force_hud_rendered: bool | None = None,
) -> list[ReplayFrame]:
    """Build deterministic offline synthetic CS2 replay frames for CI without HF downloads."""
    validate_split(split)
    spec = get_dataset_spec(repo_id, allow_unavailable=False)
    hud_on = spec.hud_rendered if force_hud_rendered is None else force_hud_rendered
    vis_fields = spec.visible_hud_fields if hud_on else ()
    rng = random.Random(derive_episode_seed("cs2_replay", split, seed))
    frames: list[ReplayFrame] = []
    for i in range(num_frames):
        png_bytes, payload = _render_synthetic_replay_frame(rng, frame_idx=i, hud_rendered=hud_on, repo_id=repo_id)
        if hud_on and "hp" in vis_fields and "ammo" in vis_fields:
            prompt = (
                "Predict the next frame-aligned game_control micro-tick action toward the visible target. "
                "The rendered HUD shows HP, armor, and ammo."
            )
        else:
            prompt = "Predict the next frame-aligned mouse and keyboard game_control action based strictly on the visible scene."
        rows = [payload["row"]]
        if spec.action_format == "gamepad_10dof":
            r = payload["row"]
            rows = [
                {
                    "LX": (-1.0 if r["k_a"] else (1.0 if r["k_d"] else 0.0)),
                    "LY": 1.0 if r["k_w"] else 0.0,
                    "RX": max(-1.0, min(1.0, r["usercmd_mouse_dx"] / 28.0)),
                    "RY": max(-1.0, min(1.0, r["usercmd_mouse_dy"] / 28.0)),
                    "RT": 1.0 if r["buttons"] & 1 else 0.0,
                    "LT": 0.0,
                    "R3": 0,
                    "A": 0,
                    "X": 0,
                    "Y": 0,
                }
            ]
        frames.append(
            ReplayFrame(
                rgb_png_bytes=png_bytes,
                width=REPLAY_WIDTH,
                height=REPLAY_HEIGHT,
                prompt=prompt,
                target_rows=rows,
                hud_rendered=hud_on,
                visible_hud_fields=vis_fields,
                repo_id=repo_id,
                dt_ms=16,
                meta=payload["meta"],
            )
        )
    return frames


def load_replay_jsonl(
    manifest_path: str | Path,
    *,
    repo_id: str = "wangyz1999/X-EGO-CS",
    strict_hud_lint: bool = True,
) -> tuple[list[ReplayFrame], int]:
    """Load local JSONL replay frames (relative image paths), enforcing HUD linting.

    Returns (accepted_frames, rejected_count).
    """
    spec = get_dataset_spec(repo_id, allow_unavailable=False)
    path = Path(manifest_path)
    base_dir = path.parent
    frames: list[ReplayFrame] = []
    rejected = 0

    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        obj = json.loads(line)
        hud_on = bool(obj.get("hud_rendered", spec.hud_rendered))
        vis = tuple(obj.get("visible_hud_fields", spec.visible_hud_fields if hud_on else ()))
        prompt = str(obj.get("prompt", ""))
        ok, violations = lint_observable_text(prompt, vis, hud_rendered=hud_on)
        if not ok:
            if strict_hud_lint:
                rejected += 1
                continue
            prompt, _ = strip_unobservable_prompt_clauses(prompt, vis, hud_rendered=hud_on)
        img_path = base_dir / str(obj["image_path"])
        png_bytes = img_path.read_bytes()
        rows = obj.get("target_rows") or [obj.get("action_row") or {}]
        frames.append(
            ReplayFrame(
                rgb_png_bytes=png_bytes,
                width=int(obj.get("width", REPLAY_WIDTH)),
                height=int(obj.get("height", REPLAY_HEIGHT)),
                prompt=prompt,
                target_rows=[dict(r) for r in rows],
                hud_rendered=hud_on,
                visible_hud_fields=vis,
                repo_id=repo_id,
                dt_ms=int(obj.get("dt_ms", 16)),
                meta={"line_no": line_no, **dict(obj.get("meta") or {})},
            )
        )
    return (frames, rejected)


class CS2ReplayEnv(GameEnv):
    """Frame-aligned CS2/CS:GO replay action-imitation env (no fake physics)."""

    game_id = "cs2_replay"
    default_width = REPLAY_WIDTH
    default_height = REPLAY_HEIGHT
    tick_hz = 60

    def __init__(
        self,
        *,
        repo_id: str = "wangyz1999/X-EGO-CS",
        frames: Sequence[ReplayFrame] | None = None,
        strict_hud_lint: bool = True,
        num_synthetic_frames: int = 5,
    ) -> None:
        self.spec = get_dataset_spec(repo_id, allow_unavailable=False)
        self.repo_id = repo_id
        self.strict_hud_lint = strict_hud_lint
        self.num_synthetic_frames = num_synthetic_frames
        self._provided_frames = list(frames) if frames is not None else None

        self._frames: list[ReplayFrame] = []
        self._frame_idx = 0
        self._step_index = 0
        self._split: Split = "train"
        self._seed = 0
        self._input = InputState()
        self._state_id = ""
        self._rejected_prompts = 0

    def _next_state_id(self) -> str:
        return f"cs2_replay:{self._split}:{self._seed}:s{self._step_index}"

    def _validate_frames(self, frames: Sequence[ReplayFrame]) -> list[ReplayFrame]:
        accepted: list[ReplayFrame] = []
        self._rejected_prompts = 0
        for f in frames:
            ok, violations = lint_observable_text(f.prompt, f.visible_hud_fields, hud_rendered=f.hud_rendered)
            if ok:
                accepted.append(f)
            elif self.strict_hud_lint:
                raise ValueError(
                    f"HUD-lint violation in {f.repo_id} prompt ({violations}): {f.prompt!r}"
                )
            else:
                cleaned, _ = strip_unobservable_prompt_clauses(f.prompt, f.visible_hud_fields, hud_rendered=f.hud_rendered)
                accepted.append(
                    ReplayFrame(
                        rgb_png_bytes=f.rgb_png_bytes,
                        width=f.width,
                        height=f.height,
                        prompt=cleaned,
                        target_rows=f.target_rows,
                        hud_rendered=f.hud_rendered,
                        visible_hud_fields=f.visible_hud_fields,
                        repo_id=f.repo_id,
                        dt_ms=f.dt_ms,
                        meta=f.meta,
                    )
                )
                self._rejected_prompts += 1
        if not accepted:
            raise ValueError("CS2ReplayEnv received zero valid frames after HUD linting.")
        return accepted

    def _make_obs(self) -> GameObs:
        idx = min(self._frame_idx, len(self._frames) - 1)
        f = self._frames[idx]
        hud_note = (
            f"Source: {f.repo_id} ({self.spec.license}). "
            f"Visible HUD fields: {list(f.visible_hud_fields) if f.hud_rendered else 'NONE (scene only; do not infer HP/Armor/Ammo/xyz)'}. "
            "Action imitation mode (no fake world physics)."
        )
        return GameObs(
            rgb_png_bytes=f.rgb_png_bytes,
            width=f.width,
            height=f.height,
            state_id=self._state_id,
            game_id=self.game_id,
            visible_hud_note=hud_note,
            task_prompt=f.prompt,
            step_index=self._step_index,
            vision_tier=self.vision_tier,
            split=self._split,
            seed=self._seed,
            tick_ms=self._input.tick_ms,
            input_state=self._input.snapshot(),
        )

    def reset(self, seed: int, split: Split = "train") -> GameObs:
        validate_split(split)
        self._split = split
        self._seed = int(seed)
        raw_frames = (
            self._provided_frames
            if self._provided_frames is not None
            else generate_synthetic_cs2_fixture(seed, split, repo_id=self.repo_id, num_frames=self.num_synthetic_frames)
        )
        self._frames = self._validate_frames(raw_frames)
        self._frame_idx = 0
        self._step_index = 0
        self._input = InputState()
        self._state_id = self._next_state_id()
        return self._make_obs()

    def oracle_step_action(self) -> dict[str, Any] | None:
        if not self._frames or self._frame_idx >= len(self._frames):
            return None
        f = self._frames[self._frame_idx]
        batch = rows_to_action_batch(
            self._state_id,
            f.target_rows,
            action_format=self.spec.action_format,
            dt_ms=f.dt_ms,
            initial_keys=self._input.held_keys,
            initial_buttons=self._input.held_buttons,
        )
        return batch.to_dict()

    def step(self, action_batch: ActionBatch | Mapping[str, Any]) -> StepResult:
        idx = min(self._frame_idx, len(self._frames) - 1)
        f = self._frames[idx]
        try:
            batch = self.coerce_batch(
                action_batch,
                width=f.width,
                height=f.height,
                expected_state_id=self._state_id,
            )
        except ProtocolValidationError as exc:
            self._step_index += 1
            self._state_id = self._next_state_id()
            return StepResult(
                obs=self._make_obs(),
                reward=0.0,
                terminated=False,
                truncated=self._frame_idx >= len(self._frames) - 1,
                info=exc.to_tool_response(state_id=self._state_id),
                reward_breakdown={"mouse_dir": 0.0, "mouse_delta": 0.0, "key_f1": 0.0, "button_f1": 0.0},
                oracle_action=self.oracle_step_action(),
                oracle_reward=1.0,
                is_legal=False,
                event=f"protocol_error:{exc.code}",
            )

        gold_dict = self.oracle_step_action()
        assert gold_dict is not None
        gold_batch = validate_game_control_args(gold_dict, width=f.width, height=f.height)
        breakdown = score_action_imitation(batch, gold_batch)
        total = round(sum(breakdown.values()), 6)

        self._input.apply_batch(gold_batch, width=f.width, height=f.height)
        self._step_index += 1
        self._frame_idx += 1
        terminated = self._frame_idx >= len(self._frames)
        self._state_id = self._next_state_id()

        return StepResult(
            obs=self._make_obs(),
            reward=total,
            terminated=terminated,
            truncated=False,
            info={
                "repo_id": self.repo_id,
                "frame_idx": idx,
                "action_format": self.spec.action_format,
                "hud_rendered": f.hud_rendered,
                "rejected_prompts": self._rejected_prompts,
            },
            reward_breakdown=breakdown,
            oracle_action=gold_dict,
            oracle_reward=1.0,
            is_legal=True,
            event="exact_match" if total >= 0.999 else "replay_imitation",
        )
