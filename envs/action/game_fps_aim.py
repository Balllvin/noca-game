"""3D FPS Aim, Tracking & Counter-Strafe Trainer using true relative mouse + WASD."""

from __future__ import annotations

import math
import random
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
    ActionTick,
    GameAction,
    InputState,
    KeyState,
    MouseButton,
    MouseMoveRel,
    Noop,
    ProtocolValidationError,
    canonicalize_key,
)

from ._common import (
    encode_png,
    load_font,
    text_size,
)

WIDTH = 640
HEIGHT = 480
HFOV_NORMAL_DEG = 90.0
HFOV_ADS_DEG = 50.0
DEFAULT_SENS_DEG_PER_COUNT = 0.08

EYE_STAND = 1.65
EYE_CROUCH = 1.15
ARENA_HALF_W = 8.0
ARENA_MIN_Z = -4.0
ARENA_MAX_Z = 34.0
CEILING_H = 5.2
NEAR_PLANE = 0.18

MAX_SPEED_RUN = 6.2
MAX_SPEED_WALK = 3.1
MAX_SPEED_CROUCH = 2.2
ACCEL_RATE = 28.0
FRICTION_COAST = 14.0
COUNTER_STRAFE_DECEL = 40.0
ACCURATE_SPEED_THRESHOLD = 0.85

MAG_SIZE = 12
RESERVE_INIT = 36
HEAD_RADIUS = 0.22
BODY_HALF_W = 0.28
BODY_HALF_D = 0.22
BODY_H = 1.32
HEAD_CENTER_Y = 1.56
TARGET_MAX_HP = 100
HEADSHOT_DMG = 100
BODYSHOT_DMG = 35
TICK_DT = 0.05  # 20 Hz simulation tick for RL turn realism


def wrap_angle_180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _v_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_norm(a: tuple[float, float, float]) -> tuple[float, float, float]:
    mag = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if mag <= 1e-12:
        return (0.0, 0.0, 1.0)
    return (a[0] / mag, a[1] / mag, a[2] / mag)


def _camera_basis(yaw_deg: float, pitch_deg: float) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    yr = math.radians(yaw_deg)
    pr = math.radians(pitch_deg)
    cp = math.cos(pr)
    fwd = (math.sin(yr) * cp, math.sin(pr), math.cos(yr) * cp)
    right = (math.cos(yr), 0.0, -math.sin(yr))
    up = _v_cross(fwd, right)
    return (right, up, fwd)


def _clip_poly_near(pts_cam: list[tuple[float, float, float]], near: float = NEAR_PLANE) -> list[tuple[float, float, float]]:
    if not pts_cam:
        return []
    out: list[tuple[float, float, float]] = []
    n = len(pts_cam)
    for i in range(n):
        a = pts_cam[i]
        b = pts_cam[(i + 1) % n]
        a_in = a[2] >= near
        b_in = b[2] >= near
        if a_in and b_in:
            out.append(b)
        elif a_in and not b_in:
            t = (near - a[2]) / (b[2] - a[2])
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), near))
        elif not a_in and b_in:
            t = (near - a[2]) / (b[2] - a[2])
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), near))
            out.append(b)
    return out


def _ray_sphere_hit(
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    center: tuple[float, float, float],
    radius: float,
) -> float | None:
    oc = _v_sub(origin, center)
    b = _v_dot(oc, direction)
    c = _v_dot(oc, oc) - radius * radius
    disc = b * b - c
    if disc < 0.0:
        return None
    sd = math.sqrt(disc)
    t = -b - sd
    if t > 0.05:
        return t
    t2 = -b + sd
    return t2 if t2 > 0.05 else None


def _ray_aabb_hit(
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> float | None:
    tmin = -1e18
    tmax = 1e18
    for i in range(3):
        if abs(direction[i]) < 1e-8:
            if origin[i] < bmin[i] or origin[i] > bmax[i]:
                return None
        else:
            inv = 1.0 / direction[i]
            t1 = (bmin[i] - origin[i]) * inv
            t2 = (bmax[i] - origin[i]) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return None
    if tmax < 0.05:
        return None
    return tmin if tmin > 0.05 else tmax


@dataclass
class CoverBox:
    x0: float
    x1: float
    y0: float
    y1: float
    z0: float
    z1: float
    color: tuple[int, int, int] = (74, 85, 104)

    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return ((self.x0, self.y0, self.z0), (self.x1, self.y1, self.z1))


@dataclass
class Target:
    tid: int
    archetype: str  # static | strafe | peek
    base_x: float
    z: float
    x: float
    amp: float
    freq: float
    phase: float
    hp: int = TARGET_MAX_HP
    alive: bool = True
    spawn_time: float = 0.0
    cover_x: float = 0.0
    last_hit_flash: float = 0.0

    def head_center(self) -> tuple[float, float, float]:
        return (self.x, HEAD_CENTER_Y, self.z)

    def body_bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return (
            (self.x - BODY_HALF_W, 0.0, self.z - BODY_HALF_D),
            (self.x + BODY_HALF_W, BODY_H, self.z + BODY_HALF_D),
        )


@dataclass
class FPSActionSpec:
    dx: float = 0.0
    dy: float = 0.0
    fire: bool = False
    ads: bool | None = None
    reload: bool = False
    keys_down: set[str] = field(default_factory=set)
    keys_up: set[str] = field(default_factory=set)
    keys_tap: set[str] = field(default_factory=set)
    duration_ms: int = 50


class FPSAimEnv(GameEnv):
    """Fast 3D-projected FPS aim/tracking/counter-strafe trainer with true relative mouselook."""

    game_id = "fps_aim"
    default_width = WIDTH
    default_height = HEIGHT
    tick_hz = 20
    visible_hud_fields = (
        "hp",
        "ammo",
        "score",
        "kills",
        "headshots",
        "time",
        "distance",
        "yaw",
        "pitch",
        "vel",
        "recoil",
        "wasd",
        "ads",
        "step",
        "split",
    )

    def __init__(
        self,
        *,
        width: int = WIDTH,
        height: int = HEIGHT,
        sens_deg_per_count: float = DEFAULT_SENS_DEG_PER_COUNT,
        max_steps: int = 160,
        target_quota: int = 5,
        time_limit_s: float = 20.0,
    ) -> None:
        self.width = width
        self.height = height
        self.default_width = width
        self.default_height = height
        self.sens = sens_deg_per_count
        self.max_steps = max_steps
        self.target_quota = target_quota
        self.time_limit_s = time_limit_s

        self.split: Split = "train"
        self._raw_seed = 0
        self.seed = 0
        self.rng = random.Random(0)
        self._input = InputState()
        self._state_id = ""

        self.px = 0.0
        self.pz = 1.5
        self.vx = 0.0
        self.vz = 0.0
        self.yaw = 0.0
        self.pitch = 0.0
        self.hp = 100
        self.mag = MAG_SIZE
        self.reserve = RESERVE_INIT
        self.reloading_timer = 0.0
        self.recoil_pitch = 0.0
        self.recoil_yaw = 0.0
        self.fire_cooldown = 0.0
        self.muzzle_flash = 0.0
        self.hitmarker_timer = 0.0
        self.hitmarker_head = False
        self.ads = False
        self.held_keys: set[str] = set()
        self.score = 0
        self.kills = 0
        self.headshots = 0
        self.bodyshots = 0
        self.shots_fired = 0
        self.shots_hit = 0
        self.elapsed_s = 0.0
        self.step_index = 0
        self.status = "playing"
        self.covers: list[CoverBox] = []
        self.targets: list[Target] = []
        self._next_tid = 1
        self.last_event = "ready"

    def _eye_pos(self) -> tuple[float, float, float]:
        py = EYE_CROUCH if "ctrl" in self.held_keys else EYE_STAND
        return (self.px, py, self.pz)

    def _hfov(self) -> float:
        return HFOV_ADS_DEG if self.ads else HFOV_NORMAL_DEG

    def _focal(self) -> float:
        return (self.width * 0.5) / math.tan(math.radians(self._hfov() * 0.5))

    def _speed(self) -> float:
        return math.hypot(self.vx, self.vz)

    def _effective_yaw_pitch(self) -> tuple[float, float]:
        return (self.yaw + self.recoil_yaw, max(-85.0, min(85.0, self.pitch + self.recoil_pitch)))

    def _build_arena_covers(self) -> list[CoverBox]:
        return [
            CoverBox(-4.6, -2.2, 0.0, 1.9, 13.5, 14.7, (82, 96, 118)),
            CoverBox(2.2, 4.6, 0.0, 1.9, 19.5, 20.7, (82, 96, 118)),
            CoverBox(-1.1, 1.1, 0.0, 1.15, 10.5, 11.4, (112, 92, 68)),
        ]

    def _spawn_wave_target(self, slot_idx: int) -> Target:
        archetype = ("static", "strafe", "peek")[slot_idx % 3]
        tid = self._next_tid
        self._next_tid += 1
        if archetype == "peek":
            # Peek out sideways from one of the tall cover boxes.
            cover = self.covers[slot_idx % 2]
            side = -1.0 if cover.x0 < 0 else 1.0
            base_x = (cover.x0 + cover.x1) * 0.5
            z = cover.z1 + 1.8
            return Target(
                tid=tid,
                archetype="peek",
                base_x=base_x,
                z=z,
                x=base_x + side * 1.45,
                amp=1.95,
                freq=0.9 + 0.2 * self.rng.random(),
                phase=self.rng.uniform(0.0, math.tau),
                spawn_time=self.elapsed_s,
                cover_x=base_x,
            )
        if archetype == "strafe":
            z = self.rng.uniform(13.0, 23.0)
            base_x = self.rng.uniform(-3.0, 3.0)
            return Target(
                tid=tid,
                archetype="strafe",
                base_x=base_x,
                z=z,
                x=base_x,
                amp=self.rng.uniform(1.4, 2.8),
                freq=self.rng.uniform(0.8, 1.5),
                phase=self.rng.uniform(0.0, math.tau),
                spawn_time=self.elapsed_s,
            )
        # Static crisp angle target (offset horizontally so first turn demonstrates mouselook!)
        z = self.rng.uniform(11.5, 25.5)
        x = self.rng.choice([-1.0, 1.0]) * self.rng.uniform(1.2, 5.2)
        return Target(
            tid=tid,
            archetype="static",
            base_x=x,
            z=z,
            x=x,
            amp=0.0,
            freq=0.0,
            phase=0.0,
            spawn_time=self.elapsed_s,
        )

    def _update_targets(self, dt: float) -> None:
        t_now = self.elapsed_s
        for tgt in self.targets:
            if tgt.last_hit_flash > 0.0:
                tgt.last_hit_flash = max(0.0, tgt.last_hit_flash - dt)
            if not tgt.alive:
                continue
            if tgt.archetype == "strafe":
                tgt.x = max(-ARENA_HALF_W + 0.8, min(ARENA_HALF_W - 0.8, tgt.base_x + tgt.amp * math.sin(t_now * tgt.freq + tgt.phase)))
            elif tgt.archetype == "peek":
                # Smoothly peek past cover edge and duck behind.
                s = math.sin(t_now * tgt.freq + tgt.phase)
                side = 1.0 if tgt.cover_x < 0 else -1.0
                tgt.x = tgt.cover_x + side * (0.4 + max(0.0, s) * tgt.amp)

    def _is_point_occluded(self, eye: tuple[float, float, float], point: tuple[float, float, float]) -> bool:
        delta = _v_sub(point, eye)
        dist = math.sqrt(_v_dot(delta, delta))
        if dist < 1e-6:
            return False
        direction = (delta[0] / dist, delta[1] / dist, delta[2] / dist)
        for cov in self.covers:
            bmin, bmax = cov.bounds()
            t = _ray_aabb_hit(eye, direction, bmin, bmax)
            if t is not None and t < dist - 0.08:
                return True
        return False

    def _angles_to_point(self, point: tuple[float, float, float]) -> tuple[float, float, float]:
        eye = self._eye_pos()
        dx = point[0] - eye[0]
        dy = point[1] - eye[1]
        dz = point[2] - eye[2]
        horiz = math.hypot(dx, dz)
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        tgt_yaw = math.degrees(math.atan2(dx, dz))
        tgt_pitch = math.degrees(math.atan2(dy, max(1e-6, horiz)))
        return (tgt_yaw, tgt_pitch, dist)

    def closest_threat(self) -> tuple[Target | None, float, float, float, bool]:
        """Return (target, ang_err_deg, yaw_err_deg, pitch_err_deg, head_visible)."""
        eye = self._eye_pos()
        eff_yaw, eff_pitch = self._effective_yaw_pitch()
        best: tuple[Target | None, float, float, float, bool] = (None, 180.0, 0.0, 0.0, False)
        best_score = 1e18
        for tgt in self.targets:
            if not tgt.alive:
                continue
            hc = tgt.head_center()
            ty, tp, dist = self._angles_to_point(hc)
            dyaw = wrap_angle_180(ty - eff_yaw)
            dpitch = tp - eff_pitch
            ang = math.hypot(dyaw, dpitch)
            vis = not self._is_point_occluded(eye, hc)
            # Prefer visible threats with smallest angular error (ties by distance).
            rank = (0.0 if vis else 1000.0) + ang + 0.1 * dist
            if rank < best_score:
                best_score = rank
                best = (tgt, ang, dyaw, dpitch, vis)
        return best

    def _next_state_id(self) -> str:
        return f"fps_aim:{self.split}:{self._raw_seed}:s{self.step_index}"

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

        self.px = self.rng.uniform(-1.5, 1.5)
        self.pz = 1.5
        self.vx = 0.0
        self.vz = 0.0
        # Start offset off-center so turning with mouse_move_rel is immediately meaningful.
        self.yaw = self.rng.uniform(-18.0, 18.0)
        self.pitch = self.rng.uniform(-4.0, 4.0)
        self.hp = 100
        self.mag = MAG_SIZE
        self.reserve = RESERVE_INIT
        self.reloading_timer = 0.0
        self.recoil_pitch = 0.0
        self.recoil_yaw = 0.0
        self.fire_cooldown = 0.0
        self.muzzle_flash = 0.0
        self.hitmarker_timer = 0.0
        self.hitmarker_head = False
        self.ads = False
        self.held_keys = set()
        self.score = 0
        self.kills = 0
        self.headshots = 0
        self.bodyshots = 0
        self.shots_fired = 0
        self.shots_hit = 0
        self.elapsed_s = 0.0
        self.step_index = 0
        self.status = "playing"
        self.covers = self._build_arena_covers()
        self._next_tid = 1
        self.targets = [self._spawn_wave_target(i) for i in range(3)]
        self._update_targets(0.0)
        self.last_event = "ready"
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
        acts: list[GameAction] = []
        for k in spec.get("keys_up", ()):
            acts.append(KeyState(key=canonicalize_key(k), state="up"))
        for k in spec.get("keys_down", ()):
            acts.append(KeyState(key=canonicalize_key(k), state="down"))
        if spec.get("ads") is not None and bool(spec["ads"]) != self.ads and len(acts) < 5:
            acts.append(MouseButton(button="right", state="down" if spec["ads"] else "up"))
        if spec.get("reload"):
            acts.append(KeyState(key="r", state="tap"))
        dx, dy = int(spec.get("dx", 0)), int(spec.get("dy", 0))
        if dx != 0 or dy != 0:
            acts.append(MouseMoveRel(dx=dx, dy=dy))
        if spec.get("fire") and len(acts) < 8:
            acts.append(MouseButton(button="left", state="click"))
        if not acts:
            acts.append(Noop())
        return ActionBatch(state_id=self._state_id, ticks=(ActionTick(dt_ms=50, actions=tuple(acts[:8])),)).to_dict()

    def _clone_sim(self) -> FPSAimEnv:
        clone = FPSAimEnv(
            width=self.width,
            height=self.height,
            sens_deg_per_count=self.sens,
            max_steps=self.max_steps,
            target_quota=self.target_quota,
            time_limit_s=self.time_limit_s,
        )
        clone.split = self.split
        clone._raw_seed = self._raw_seed
        clone.seed = self.seed
        clone.rng = random.Random()
        clone.rng.setstate(self.rng.getstate())
        clone.px = self.px
        clone.pz = self.pz
        clone.vx = self.vx
        clone.vz = self.vz
        clone.yaw = self.yaw
        clone.pitch = self.pitch
        clone.hp = self.hp
        clone.mag = self.mag
        clone.reserve = self.reserve
        clone.reloading_timer = self.reloading_timer
        clone.recoil_pitch = self.recoil_pitch
        clone.recoil_yaw = self.recoil_yaw
        clone.fire_cooldown = self.fire_cooldown
        clone.muzzle_flash = self.muzzle_flash
        clone.hitmarker_timer = self.hitmarker_timer
        clone.hitmarker_head = self.hitmarker_head
        clone.ads = self.ads
        clone.held_keys = set(self.held_keys)
        clone.score = self.score
        clone.kills = self.kills
        clone.headshots = self.headshots
        clone.bodyshots = self.bodyshots
        clone.shots_fired = self.shots_fired
        clone.shots_hit = self.shots_hit
        clone.elapsed_s = self.elapsed_s
        clone.step_index = self.step_index
        clone.status = self.status
        clone.covers = self.covers
        clone._next_tid = self._next_tid
        clone.targets = [
            Target(
                tid=t.tid,
                archetype=t.archetype,
                base_x=t.base_x,
                z=t.z,
                x=t.x,
                amp=t.amp,
                freq=t.freq,
                phase=t.phase,
                hp=t.hp,
                alive=t.alive,
                spawn_time=t.spawn_time,
                cover_x=t.cover_x,
                last_hit_flash=t.last_hit_flash,
            )
            for t in self.targets
        ]
        clone.last_event = self.last_event
        clone._input = self._input.copy()
        clone._state_id = self._state_id
        return clone

    @staticmethod
    def _unpack_tick_action(tick: ActionTick, cur_ads: bool) -> FPSActionSpec:
        dx = 0.0
        dy = 0.0
        fire = False
        ads: bool | None = None
        reload_flag = False
        kdown: set[str] = set()
        kup: set[str] = set()
        ktap: set[str] = set()
        for act in tick.actions:
            if isinstance(act, MouseMoveRel):
                dx += float(act.dx)
                dy += float(act.dy)
            elif isinstance(act, MouseButton):
                if act.button == "left" and act.state in ("click", "down"):
                    fire = True
                elif act.button == "right":
                    if act.state == "down":
                        ads = True
                    elif act.state == "up":
                        ads = False
                    else:
                        ads = not cur_ads
            elif isinstance(act, KeyState):
                kl = act.key.lower()
                if kl == "r" and act.state in ("tap", "down"):
                    reload_flag = True
                elif act.state == "down":
                    kdown.add(kl)
                    kup.discard(kl)
                elif act.state == "up":
                    kup.add(kl)
                    kdown.discard(kl)
                else:
                    ktap.add(kl)
        dt_ms = tick.dt_ms if tick.dt_ms > 0 else 50
        return FPSActionSpec(
            dx=dx,
            dy=dy,
            fire=fire,
            ads=ads,
            reload=reload_flag,
            keys_down=kdown,
            keys_up=kup,
            keys_tap=ktap,
            duration_ms=dt_ms,
        )

    def _eval_oracle_reward(self, oracle_act: dict[str, Any] | None) -> float:
        if oracle_act is None or self.status != "playing":
            return 0.0
        clone = self._clone_sim()
        obatch = self.coerce_batch(
            oracle_act,
            width=clone.width,
            height=clone.height,
            expected_state_id=clone._state_id,
        )
        total = 0.0
        for tick in obatch.ticks:
            spec = self._unpack_tick_action(tick, clone.ads)
            res = clone.step_action(spec, _compute_oracle=False)
            total += float(res["reward"])
            if res["terminated"]:
                break
        return round(total, 6)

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
            oracle_reward = self._eval_oracle_reward(oracle_act)
            self.step_index += 1
            self._state_id = self._next_state_id()
            return StepResult(
                obs=self._make_obs(),
                reward=0.0,
                terminated=self.status != "playing",
                truncated=self.step_index >= self.max_steps and self.status == "playing",
                info=exc.to_tool_response(state_id=self._state_id),
                reward_breakdown={
                    "angular_error_reduction": 0.0,
                    "hit_bonus": 0.0,
                    "kill_bonus": 0.0,
                    "counter_strafe_bonus": 0.0,
                    "recoil_discipline": 0.0,
                    "reload_discipline": 0.0,
                },
                oracle_action=oracle_act,
                oracle_reward=oracle_reward,
                is_legal=False,
                event=f"protocol_error:{exc.code}",
            )

        oracle_act = self.oracle_step_action()
        oracle_reward = self._eval_oracle_reward(oracle_act)
        self._input.apply_batch(batch, width=self.width, height=self.height)
        agg = {
            "angular_error_reduction": 0.0,
            "hit_bonus": 0.0,
            "kill_bonus": 0.0,
            "counter_strafe_bonus": 0.0,
            "recoil_discipline": 0.0,
            "reload_discipline": 0.0,
        }
        last_res: dict[str, Any] | None = None
        orig_step_idx = self.step_index
        for tick in batch.ticks:
            tick_spec = self._unpack_tick_action(tick, self.ads)
            last_res = self.step_action(tick_spec, _compute_oracle=False)
            for k, v in last_res["reward_breakdown"].items():
                agg[k] = round(agg[k] + float(v), 6)
            if last_res["terminated"]:
                break

        self.step_index = orig_step_idx + 1
        self._state_id = self._next_state_id()
        assert last_res is not None
        total = round(sum(agg.values()), 6)
        terminated = bool(last_res["terminated"])
        truncated = (not terminated) and (self.step_index >= self.max_steps)
        return StepResult(
            obs=self._make_obs(),
            reward=total,
            terminated=terminated,
            truncated=truncated,
            info=last_res.get("state", self._state_summary()),
            reward_breakdown=agg,
            oracle_action=oracle_act,
            oracle_reward=oracle_reward,
            is_legal=True,
            event=str(last_res["event"]),
        )

    def oracle_action_spec(self) -> dict[str, Any]:
        """Exact aim_oracle computing relative mouse_move_rel(dx, dy) + counter-strafe + fire/reload."""
        if self.status != "playing":
            return {"dx": 0, "dy": 0, "fire": False, "reload": False, "keys_down": [], "keys_up": [], "reason": "terminal"}

        tgt, ang_err, dyaw, dpitch, vis = self.closest_threat()
        # Counter-strafe if moving too fast for accurate first bullet.
        keys_down: list[str] = []
        keys_up: list[str] = []
        speed = self._speed()
        if speed >= ACCURATE_SPEED_THRESHOLD:
            # Release current movement keys and tap opposite strafe to stop fast.
            for k in ("w", "a", "s", "d"):
                if k in self.held_keys:
                    keys_up.append(k)
            if self.vx > 0.3:
                keys_down.append("a")
            elif self.vx < -0.3:
                keys_down.append("d")
            if self.vz > 0.3:
                keys_down.append("s")
            elif self.vz < -0.3:
                keys_down.append("w")
        else:
            # Already within accurate stop band: release held movement keys so we don't overshoot.
            for k in ("w", "a", "s", "d"):
                if k in self.held_keys:
                    keys_up.append(k)

        if self.mag == 0 and self.reserve > 0 and self.reloading_timer <= 0.0:
            return {
                "dx": 0,
                "dy": 0,
                "fire": False,
                "reload": True,
                "keys_down": keys_down,
                "keys_up": keys_up,
                "reason": "reload_empty_mag",
            }

        if tgt is None:
            return {"dx": 0, "dy": 0, "fire": False, "reload": False, "keys_down": keys_down, "keys_up": keys_up, "reason": "no_target"}

        # True relative mouse delta (unclamped signed counts): +dx right (+yaw), +dy down (-pitch).
        dx_counts = int(round(dyaw / self.sens))
        dy_counts = int(round(-dpitch / self.sens))

        # Predict angular error after applying this exact relative turn.
        _, _, dist = self._angles_to_point(tgt.head_center())
        head_ang_r = math.degrees(math.atan2(HEAD_RADIUS, max(0.5, dist)))
        rem_err = math.hypot(dyaw - dx_counts * self.sens, dpitch + dy_counts * self.sens)

        will_be_accurate = (speed < ACCURATE_SPEED_THRESHOLD) or bool(keys_down)
        # Allow fire on the exact turn that puts the crosshair onto the head (snap-shot), provided ammo/cooldown ready.
        can_fire = (
            vis
            and self.mag > 0
            and self.reloading_timer <= 0.0
            and self.fire_cooldown <= 0.0
            and rem_err <= head_ang_r * 0.90
            and speed < ACCURATE_SPEED_THRESHOLD
            and self.recoil_pitch < 1.8
        )
        # If currently moving fast, snap aim + counter-strafe first, fire next tick once stopped!
        return {
            "dx": dx_counts,
            "dy": dy_counts,
            "fire": can_fire,
            "reload": False,
            "ads": dist > 18.0,
            "keys_down": keys_down,
            "keys_up": keys_up,
            "target_id": tgt.tid,
            "target_visible": vis,
            "pred_err_deg": round(rem_err, 3),
            "reason": "fire_headshot" if can_fire else ("counter_strafe_aim" if not will_be_accurate or speed >= ACCURATE_SPEED_THRESHOLD else "snap_aim"),
        }

    def _step_movement(self, dt: float) -> None:
        wish_x = (1.0 if "d" in self.held_keys else 0.0) - (1.0 if "a" in self.held_keys else 0.0)
        wish_z = (1.0 if "w" in self.held_keys else 0.0) - (1.0 if "s" in self.held_keys else 0.0)
        wmag = math.hypot(wish_x, wish_z)
        if wmag > 0.0:
            wish_x /= wmag
            wish_z /= wmag
        max_spd = MAX_SPEED_CROUCH if "ctrl" in self.held_keys else (MAX_SPEED_WALK if "shift" in self.held_keys else MAX_SPEED_RUN)

        # World wish direction rotated by player yaw (strafing follows camera look!).
        yr = math.radians(self.yaw)
        fx, fz = math.sin(yr), math.cos(yr)
        rx, rz = math.cos(yr), -math.sin(yr)
        w_vx = (rx * wish_x + fx * wish_z) * max_spd
        w_vz = (rz * wish_x + fz * wish_z) * max_spd

        if wmag > 0.0:
            # Check for counter-strafe (input opposes current velocity!).
            dot_v = self.vx * w_vx + self.vz * w_vz
            accel = COUNTER_STRAFE_DECEL if dot_v < -0.5 else ACCEL_RATE
            dvx = w_vx - self.vx
            dvz = w_vz - self.vz
            dmag = math.hypot(dvx, dvz)
            step = accel * dt
            if dmag <= step:
                self.vx, self.vz = w_vx, w_vz
            else:
                self.vx += (dvx / dmag) * step
                self.vz += (dvz / dmag) * step
        else:
            spd = self._speed()
            drop = FRICTION_COAST * dt
            if spd <= drop:
                self.vx = 0.0
                self.vz = 0.0
            else:
                scale = (spd - drop) / spd
                self.vx *= scale
                self.vz *= scale

        self.px = max(-ARENA_HALF_W + 0.9, min(ARENA_HALF_W - 0.9, self.px + self.vx * dt))
        self.pz = max(ARENA_MIN_Z + 0.9, min(8.2, self.pz + self.vz * dt))

    def _fire_shot(self) -> tuple[str, float, float, float]:
        """Execute hitscan shot; return (event, hit_bonus, kill_bonus, counter_strafe_bonus)."""
        self.shots_fired += 1
        self.mag -= 1
        self.fire_cooldown = 0.14
        self.muzzle_flash = 0.08
        spd = self._speed()
        is_stopped = spd < ACCURATE_SPEED_THRESHOLD

        # Spread scales with movement speed, recoil, and ADS zoom.
        base_spread = 0.05 if self.ads else 0.10
        move_spread = 0.0 if is_stopped else (spd / MAX_SPEED_RUN) * 3.8
        recoil_spread = self.recoil_pitch * 0.25
        tot_spread = (base_spread + move_spread + recoil_spread) * (0.55 if self.ads else 1.0)
        syaw_off = self.rng.gauss(0.0, tot_spread * 0.35) if tot_spread > 0.05 else 0.0
        spitch_off = self.rng.gauss(0.0, tot_spread * 0.35) if tot_spread > 0.05 else 0.0

        eff_yaw, eff_pitch = self._effective_yaw_pitch()
        _, _, shot_dir = _camera_basis(eff_yaw + syaw_off, eff_pitch + spitch_off)
        eye = self._eye_pos()

        # Apply recoil kick for subsequent shots.
        self.recoil_pitch = min(7.0, self.recoil_pitch + (0.65 if self.ads else 1.05))
        self.recoil_yaw = max(-2.5, min(2.5, self.recoil_yaw + self.rng.uniform(-0.22, 0.22)))

        # Find nearest cover hit distance.
        cover_t = 1e18
        for cov in self.covers:
            t = _ray_aabb_hit(eye, shot_dir, *cov.bounds())
            if t is not None and t < cover_t:
                cover_t = t

        best_hit: tuple[float, Target, bool] | None = None
        for tgt in self.targets:
            if not tgt.alive:
                continue
            th = _ray_sphere_hit(eye, shot_dir, tgt.head_center(), HEAD_RADIUS)
            if th is not None and th < cover_t:
                if best_hit is None or th < best_hit[0]:
                    best_hit = (th, tgt, True)
            tb = _ray_aabb_hit(eye, shot_dir, *tgt.body_bounds())
            if tb is not None and tb < cover_t:
                if best_hit is None or tb < best_hit[0]:
                    best_hit = (tb, tgt, False)

        cs_bonus = 0.20 if is_stopped else 0.0
        if best_hit is None:
            return ("miss", 0.0, 0.0, 0.0)

        _, hit_tgt, is_head = best_hit
        self.shots_hit += 1
        self.hitmarker_timer = 0.16
        self.hitmarker_head = is_head
        hit_tgt.last_hit_flash = 0.12

        if is_head:
            hit_tgt.hp -= HEADSHOT_DMG
            self.headshots += 1
            self.score += 100
            hit_bonus = 1.0
            ev = "headshot"
        else:
            hit_tgt.hp -= BODYSHOT_DMG
            self.bodyshots += 1
            self.score += 35
            hit_bonus = 0.45
            ev = "bodyshot"

        kill_bonus = 0.0
        if hit_tgt.hp <= 0:
            hit_tgt.alive = False
            hit_tgt.hp = 0
            self.kills += 1
            ttk = max(0.1, self.elapsed_s - hit_tgt.spawn_time)
            # Faster TTK earns higher kill bonus in [0.15, 0.40].
            kill_bonus = round(0.15 + 0.25 * math.exp(-ttk / 2.5), 4)
            ev = "headshot_kill" if is_head else "bodyshot_kill"
            if self.kills >= self.target_quota:
                self.status = "win"
            else:
                # Respawn replacement target to keep 3 active threats.
                new_t = self._spawn_wave_target(self._next_tid)
                self.targets.append(new_t)
                self.targets = [t for t in self.targets if t.alive][-3:]

        return (ev, hit_bonus, kill_bonus, cs_bonus)

    def step_action(self, action: FPSActionSpec, *, _compute_oracle: bool = True) -> dict[str, Any]:
        """Advance simulation by one control frame with relative mouselook, keys, ADS, fire, reload."""
        oracle_spec: dict[str, Any] = {}
        oracle_reward = 0.0
        if _compute_oracle and self.status == "playing":
            oracle_spec = self.oracle_action_spec()
            clone = self._clone_sim()
            osim = clone.step_action(
                FPSActionSpec(
                    dx=float(oracle_spec.get("dx", 0.0)),
                    dy=float(oracle_spec.get("dy", 0.0)),
                    fire=bool(oracle_spec.get("fire", False)),
                    ads=oracle_spec.get("ads"),
                    reload=bool(oracle_spec.get("reload", False)),
                    keys_down=set(oracle_spec.get("keys_down", ())),
                    keys_up=set(oracle_spec.get("keys_up", ())),
                    duration_ms=50,
                ),
                _compute_oracle=False,
            )
            oracle_reward = float(osim["reward"])

        self.step_index += 1
        if self.status != "playing":
            return {
                "reward": 0.0,
                "reward_breakdown": {
                    "angular_error_reduction": 0.0,
                    "hit_bonus": 0.0,
                    "kill_bonus": 0.0,
                    "counter_strafe_bonus": 0.0,
                    "recoil_discipline": 0.0,
                    "reload_discipline": 0.0,
                },
                "terminated": True,
                "truncated": False,
                "is_legal": False,
                "event": "already_terminal",
                "oracle_reward": 0.0,
                "oracle_spec": oracle_spec,
                "state": self._state_summary(),
            }

        _, prev_err, _, _, _ = self.closest_threat()
        prev_recoil = self.recoil_pitch

        # Update held keys
        for k in action.keys_up:
            self.held_keys.discard(k.lower())
        for k in action.keys_down:
            kl = k.lower()
            if kl in ("w", "a", "s", "d", "shift", "ctrl"):
                self.held_keys.add(kl)
        if action.ads is not None:
            self.ads = bool(action.ads)

        # TRUE relative mouselook (unbounded signed counts): +dx right (+yaw), +dy down (-pitch).
        self.yaw = wrap_angle_180(self.yaw + float(action.dx) * self.sens)
        self.pitch = max(-85.0, min(85.0, self.pitch - float(action.dy) * self.sens))

        # Timers and recoil recovery
        dt = max(0.01, min(0.25, action.duration_ms / 1000.0))
        self.elapsed_s += dt
        self.fire_cooldown = max(0.0, self.fire_cooldown - dt)
        self.muzzle_flash = max(0.0, self.muzzle_flash - dt)
        self.hitmarker_timer = max(0.0, self.hitmarker_timer - dt)
        self.recoil_pitch = max(0.0, self.recoil_pitch - 6.5 * dt)
        self.recoil_yaw *= max(0.0, 1.0 - 8.0 * dt)

        if self.reloading_timer > 0.0:
            self.reloading_timer -= dt
            if self.reloading_timer <= 0.0:
                self.reloading_timer = 0.0
                need = MAG_SIZE - self.mag
                take = min(need, self.reserve)
                self.mag += take
                self.reserve -= take

        self._step_movement(dt)
        self._update_targets(dt)

        reload_disc = 0.0
        recoil_disc = 0.0
        hit_bonus = 0.0
        kill_bonus = 0.0
        cs_bonus = 0.0
        event = "aim"

        do_reload = action.reload or ("r" in {k.lower() for k in action.keys_tap})
        if do_reload:
            if self.reloading_timer <= 0.0 and self.mag < MAG_SIZE and self.reserve > 0:
                self.reloading_timer = 0.35
                reload_disc = 0.30 if self.mag == 0 else (0.15 if self.mag <= 3 else 0.0)
                event = "reload_start"
            else:
                event = "redundant_reload"

        if action.fire:
            if self.reloading_timer > 0.0:
                event = "fire_while_reloading"
            elif self.mag <= 0:
                event = "dry_fire_empty"
            elif self.fire_cooldown > 0.0:
                event = "fire_on_cooldown"
            else:
                recoil_disc = 0.15 if prev_recoil < 1.8 else 0.0
                event, hit_bonus, kill_bonus, cs_bonus = self._fire_shot()

        _, curr_err, _, _, _ = self.closest_threat()
        # Reward exact angular error reduction (clamped cleanly to [0.0, 0.50]).
        if hit_bonus > 0.0:
            ang_red = 0.50
        else:
            delta_err = prev_err - curr_err
            ang_red = max(0.0, min(0.50, 0.50 * (delta_err / max(1.0, prev_err))))

        if self.status == "playing" and self.elapsed_s >= self.time_limit_s:
            self.status = "timeout"

        terminated = self.status in ("win", "timeout")
        truncated = (not terminated) and (self.step_index >= self.max_steps)
        total = round(ang_red + hit_bonus + kill_bonus + cs_bonus + recoil_disc + reload_disc, 6)
        self.last_event = event

        return {
            "reward": total,
            "reward_breakdown": {
                "angular_error_reduction": round(ang_red, 6),
                "hit_bonus": round(hit_bonus, 6),
                "kill_bonus": round(kill_bonus, 6),
                "counter_strafe_bonus": round(cs_bonus, 6),
                "recoil_discipline": round(recoil_disc, 6),
                "reload_discipline": round(reload_disc, 6),
            },
            "terminated": terminated,
            "truncated": truncated,
            "is_legal": True,
            "event": event,
            "oracle_reward": round(oracle_reward, 6),
            "oracle_spec": oracle_spec,
            "state": self._state_summary(),
        }

    def _state_summary(self) -> dict[str, Any]:
        tgt, ang_err, _, _, vis = self.closest_threat()
        dist = self._angles_to_point(tgt.head_center())[2] if tgt is not None else 0.0
        return {
            "hp": self.hp,
            "mag": self.mag,
            "reserve": self.reserve,
            "score": self.score,
            "kills": self.kills,
            "target_quota": self.target_quota,
            "headshots": self.headshots,
            "bodyshots": self.bodyshots,
            "time_left": round(max(0.0, self.time_limit_s - self.elapsed_s), 2),
            "yaw": round(self.yaw, 2),
            "pitch": round(self.pitch, 2),
            "speed": round(self._speed(), 2),
            "recoil": round(self.recoil_pitch, 2),
            "ads": self.ads,
            "held_keys": sorted(self.held_keys),
            "closest_dist": round(dist, 2),
            "ang_err_deg": round(ang_err, 2),
            "closest_visible": vis,
            "step": self.step_index,
            "status": self.status,
            "split": self.split,
            "seed": self.seed,
            "last_event": self.last_event,
        }

    def render_image(self) -> Image.Image:
        img = Image.new("RGB", (self.width, self.height), (24, 34, 52))
        draw = ImageDraw.Draw(img)

        eye = self._eye_pos()
        eff_yaw, eff_pitch = self._effective_yaw_pitch()
        right, up, fwd = _camera_basis(eff_yaw, eff_pitch)
        focal = self._focal()
        cx0 = self.width * 0.5
        cy0 = self.height * 0.5

        def to_cam(pt: tuple[float, float, float]) -> tuple[float, float, float]:
            d = _v_sub(pt, eye)
            return (_v_dot(d, right), _v_dot(d, up), _v_dot(d, fwd))

        def project_poly(pts_world: list[tuple[float, float, float]]) -> list[tuple[float, float]] | None:
            clipped = _clip_poly_near([to_cam(p) for p in pts_world])
            if len(clipped) < 3:
                return None
            return [(cx0 + (c[0] / c[2]) * focal, cy0 - (c[1] / c[2]) * focal) for c in clipped]

        def project_pt(pt_world: tuple[float, float, float]) -> tuple[float, float, float] | None:
            c = to_cam(pt_world)
            if c[2] < NEAR_PLANE:
                return None
            return (cx0 + (c[0] / c[2]) * focal, cy0 - (c[1] / c[2]) * focal, c[2])

        # Horizon sky/floor backdrop split by current pitch.
        horizon_y = int(cy0 + math.tan(math.radians(eff_pitch)) * focal)
        horizon_y = max(0, min(self.height, horizon_y))
        if horizon_y > 0:
            draw.rectangle([0, 0, self.width, horizon_y], fill=(28, 41, 64))
        if horizon_y < self.height:
            draw.rectangle([0, horizon_y, self.width, self.height], fill=(42, 49, 62))

        # Floor tiles & lane markers for unmistakable optic flow during mouse_move_rel!
        floor_z_step = 4.0
        z_vals = [ARENA_MIN_Z + i * floor_z_step for i in range(int((ARENA_MAX_Z - ARENA_MIN_Z) / floor_z_step) + 1)]
        x_lanes = [-8.0, -4.0, 0.0, 4.0, 8.0]
        for zi in range(len(z_vals) - 1):
            za, zb = z_vals[zi], z_vals[zi + 1]
            for xi in range(len(x_lanes) - 1):
                xa, xb = x_lanes[xi], x_lanes[xi + 1]
                shade = (54, 63, 78) if (xi + zi) % 2 == 0 else (45, 53, 66)
                poly = project_poly([(xa, 0.0, za), (xb, 0.0, za), (xb, 0.0, zb), (xa, 0.0, zb)])
                if poly:
                    draw.polygon(poly, fill=shade, outline=(74, 86, 108))

        # Center tactical lane guide stripe
        stripe = project_poly([(-0.18, 0.01, ARENA_MIN_Z), (0.18, 0.01, ARENA_MIN_Z), (0.18, 0.01, ARENA_MAX_Z), (-0.18, 0.01, ARENA_MAX_Z)])
        if stripe:
            draw.polygon(stripe, fill=(104, 128, 160))

        # Side walls & back wall with architectural depth panels
        back_poly = project_poly([
            (-ARENA_HALF_W, 0.0, ARENA_MAX_Z),
            (ARENA_HALF_W, 0.0, ARENA_MAX_Z),
            (ARENA_HALF_W, CEILING_H, ARENA_MAX_Z),
            (-ARENA_HALF_W, CEILING_H, ARENA_MAX_Z),
        ])
        if back_poly:
            draw.polygon(back_poly, fill=(52, 65, 85), outline=(92, 108, 134))

        for side_x, wall_col in ((-ARENA_HALF_W, (60, 74, 96)), (ARENA_HALF_W, (56, 70, 92))):
            for zi in range(len(z_vals) - 1):
                za, zb = z_vals[zi], z_vals[zi + 1]
                col = wall_col if zi % 2 == 0 else (wall_col[0] - 8, wall_col[1] - 8, wall_col[2] - 8)
                wp = project_poly([(side_x, 0.0, za), (side_x, 0.0, zb), (side_x, CEILING_H, zb), (side_x, CEILING_H, za)])
                if wp:
                    draw.polygon(wp, fill=col, outline=(88, 103, 128))

        # Painter's algorithm draw queue for cover boxes and targets sorted back-to-front by z distance.
        drawables: list[tuple[float, str, Any]] = []
        for cov in self.covers:
            cc = ((cov.x0 + cov.x1) * 0.5, (cov.y0 + cov.y1) * 0.5, (cov.z0 + cov.z1) * 0.5)
            d_cam = to_cam(cc)[2]
            drawables.append((d_cam, "cover", cov))
        for tgt in self.targets:
            if tgt.alive:
                d_cam = to_cam((tgt.x, 1.0, tgt.z))[2]
                drawables.append((d_cam, "target", tgt))

        drawables.sort(key=lambda item: item[0], reverse=True)
        f_tag = load_font(12, mono=True, bold=True)
        placed_label_boxes: list[tuple[int, int, int, int]] = []

        for _, kind, obj in drawables:
            if kind == "cover":
                c: CoverBox = obj
                faces = [
                    ([(c.x0, c.y0, c.z0), (c.x1, c.y0, c.z0), (c.x1, c.y1, c.z0), (c.x0, c.y1, c.z0)], c.color),
                    ([(c.x0, c.y1, c.z0), (c.x1, c.y1, c.z0), (c.x1, c.y1, c.z1), (c.x0, c.y1, c.z1)], tuple(min(255, v + 24) for v in c.color)),
                    ([(c.x0, c.y0, c.z0), (c.x0, c.y0, c.z1), (c.x0, c.y1, c.z1), (c.x0, c.y1, c.z0)], tuple(max(0, v - 14) for v in c.color)),
                    ([(c.x1, c.y0, c.z0), (c.x1, c.y0, c.z1), (c.x1, c.y1, c.z1), (c.x1, c.y1, c.z0)], tuple(max(0, v - 14) for v in c.color)),
                ]
                for pts, col in faces:
                    poly = project_poly(pts)
                    if poly:
                        draw.polygon(poly, fill=col, outline=(30, 41, 59))
            else:
                tgt: Target = obj
                flash = tgt.last_hit_flash > 0.0
                # Body quad facing camera plane in world XY.
                b_col = (255, 224, 130) if flash else (196, 52, 52)
                leg_col = (58, 66, 82)
                legs = project_poly([
                    (tgt.x - 0.22, 0.0, tgt.z),
                    (tgt.x + 0.22, 0.0, tgt.z),
                    (tgt.x + 0.22, 0.56, tgt.z),
                    (tgt.x - 0.22, 0.56, tgt.z),
                ])
                if legs:
                    draw.polygon(legs, fill=leg_col, outline=(18, 24, 38))
                torso = project_poly([
                    (tgt.x - BODY_HALF_W, 0.54, tgt.z),
                    (tgt.x + BODY_HALF_W, 0.54, tgt.z),
                    (tgt.x + BODY_HALF_W, BODY_H, tgt.z),
                    (tgt.x - BODY_HALF_W, BODY_H, tgt.z),
                ])
                if torso:
                    draw.polygon(torso, fill=b_col, outline=(255, 241, 242) if flash else (24, 18, 24))
                hp_proj = project_pt(tgt.head_center())
                if hp_proj is not None:
                    hx, hy, hdepth = hp_proj
                    rad = max(4.0, (HEAD_RADIUS / hdepth) * focal)
                    head_fill = (255, 240, 138) if flash else (255, 96, 52)
                    draw.ellipse([hx - rad, hy - rad, hx + rad, hy + rad], fill=head_fill, outline=(255, 255, 255), width=2)
                    # Tactical visor strip
                    draw.rectangle([hx - rad * 0.65, hy - rad * 0.15, hx + rad * 0.65, hy + rad * 0.22], fill=(22, 27, 38))
                    # Floating HP bar + distance tag only when head is unoccluded (no wallhack bars!).
                    if not self._is_point_occluded(eye, tgt.head_center()):
                        bw = max(26, int(rad * 2.2))
                        dlabel = f"{hdepth:.0f}m"
                        dw, _ = text_size(draw, dlabel, f_tag)
                        box_w = max(bw, dw + 4)
                        lx0 = int(hx - box_w * 0.5)
                        bx0 = int(hx - bw * 0.5)
                        by0 = int(hy - rad - 12)
                        orig_by0 = by0
                        for _ in range(4):
                            cand_box = (lx0 - 2, by0 - 15, lx0 + box_w + 2, by0 + 6)
                            if not any(
                                cand_box[0] < ox1 and cand_box[2] > ox0 and cand_box[1] < oy1 and cand_box[3] > oy0
                                for ox0, oy0, ox1, oy1 in placed_label_boxes
                            ):
                                break
                            by0 = max(72, by0 - 22)
                        placed_label_boxes.append((lx0 - 2, by0 - 15, lx0 + box_w + 2, by0 + 6))
                        if by0 < orig_by0:
                            draw.line([int(hx), by0 + 6, int(hx), int(hy - rad - 2)], fill=(148, 163, 184), width=1)
                        draw.rectangle([bx0, by0, bx0 + bw, by0 + 5], fill=(15, 23, 42), outline=(226, 232, 240))
                        fill_w = int(bw * max(0.0, tgt.hp / TARGET_MAX_HP))
                        if fill_w > 0:
                            draw.rectangle([bx0 + 1, by0 + 1, bx0 + fill_w - 1, by0 + 4], fill=(74, 222, 128) if tgt.hp > 50 else (250, 204, 21))
                        draw.text((int(hx - dw * 0.5), by0 - 14), dlabel, font=f_tag, fill=(241, 245, 249))

        # Weapon barrel silhouette & muzzle flash positioned cleanly left of the MAG HUD box
        if self.muzzle_flash > 0.0:
            draw.ellipse([self.width - 234, self.height - 178, self.width - 176, self.height - 120], fill=(255, 196, 70))
            draw.ellipse([self.width - 220, self.height - 164, self.width - 190, self.height - 134], fill=(255, 250, 210))
        draw.polygon(
            [
                (self.width - 216, self.height - 132),
                (self.width - 186, self.height - 132),
                (self.width - 152, self.height - 72),
                (self.width - 198, self.height - 72),
            ],
            fill=(26, 33, 46),
            outline=(71, 85, 105),
        )

        # ADS subtle scope vignette ring
        if self.ads:
            draw.ellipse([120, 40, self.width - 120, self.height - 40], outline=(94, 234, 212), width=2)

        # Dynamic center crosshair reflecting recoil + movement spread
        spd = self._speed()
        gap = int(4 + (0 if spd < ACCURATE_SPEED_THRESHOLD else spd * 1.4) + self.recoil_pitch * 2.5)
        arm = 9
        xh_col = (74, 222, 128) if spd < ACCURATE_SPEED_THRESHOLD else (250, 204, 21)
        icx, icy = int(cx0), int(cy0)
        draw.line([icx - gap - arm, icy, icx - gap, icy], fill=xh_col, width=2)
        draw.line([icx + gap, icy, icx + gap + arm, icy], fill=xh_col, width=2)
        draw.line([icx, icy - gap - arm, icx, icy - gap], fill=xh_col, width=2)
        draw.line([icx, icy + gap, icx, icy + gap + arm], fill=xh_col, width=2)
        draw.ellipse([icx - 1, icy - 1, icx + 1, icy + 1], fill=xh_col)

        if self.hitmarker_timer > 0.0:
            hm_col = (248, 113, 113) if self.hitmarker_head else (255, 255, 255)
            for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                draw.line([icx + sx * 5, icy + sy * 5, icx + sx * 12, icy + sy * 12], fill=hm_col, width=2)

        # Complete Visible HUD Overlay (zero HUD-less prompts!)
        f_hud = load_font(14, mono=True, bold=True)
        f_sm = load_font(12, mono=True, bold=True)
        st = self._state_summary()

        # Top-left bar
        draw.rectangle([10, 10, 316, 46], fill=(15, 23, 42), outline=(71, 85, 105), width=1)
        draw.text((18, 18), f"SCORE:{st['score']:>3} K:{st['kills']}/{st['target_quota']} HS:{st['headshots']} T:{st['time_left']:>4.1f}s", font=f_hud, fill=(241, 245, 249))

        # Top-right bar (encloses both target error telemetry and orientation/split)
        draw.rectangle([332, 10, self.width - 10, 62], fill=(15, 23, 42), outline=(71, 85, 105), width=1)
        draw.text((342, 16), f"TGT:{st['closest_dist']:>4.1f}m ERR:{st['ang_err_deg']:>4.1f}° S:{st['step']}", font=f_sm, fill=(226, 232, 240))
        draw.text((342, 38), f"YAW:{st['yaw']:>+6.1f} PCH:{st['pitch']:>+5.1f} {self.split}", font=f_sm, fill=(186, 230, 253))

        # Bottom-left: HP + VEL accuracy pill + stance pills
        draw.rectangle([10, self.height - 72, 224, self.height - 10], fill=(15, 23, 42), outline=(71, 85, 105), width=1)
        draw.text((18, self.height - 64), f"HP {st['hp']:>3}", font=f_hud, fill=(74, 222, 128))
        draw.rectangle([82, self.height - 60, 212, self.height - 48], fill=(30, 41, 59))
        draw.rectangle([82, self.height - 60, 82 + int(130 * st["hp"] / 100.0), self.height - 48], fill=(74, 222, 128))
        vel_ok = st["speed"] < ACCURATE_SPEED_THRESHOLD
        vel_col = (74, 222, 128) if vel_ok else (251, 191, 36)
        vel_lbl = "STOP" if vel_ok else "MOVE"
        draw.text((18, self.height - 38), f"VEL {st['speed']:.1f} [{vel_lbl}]", font=f_sm, fill=vel_col)
        if self.ads:
            draw.text((152, self.height - 38), "ADS", font=f_sm, fill=(94, 234, 212))

        # Bottom-center: Live WASD + Shift + Ctrl keycap indicators
        kc_x, kc_y = 250, self.height - 70
        draw.rectangle([kc_x, kc_y, kc_x + 144, self.height - 10], fill=(15, 23, 42), outline=(71, 85, 105), width=1)
        caps = [
            ("W", kc_x + 56, kc_y + 6, 28, 22),
            ("A", kc_x + 24, kc_y + 32, 28, 22),
            ("S", kc_x + 56, kc_y + 32, 28, 22),
            ("D", kc_x + 88, kc_y + 32, 28, 22),
            ("SHF", kc_x + 4, kc_y + 6, 46, 22),
            ("CTL", kc_x + 92, kc_y + 6, 46, 22),
        ]
        kmap = {"W": "w", "A": "a", "S": "s", "D": "d", "SHF": "shift", "CTL": "ctrl"}
        for lbl, kx, ky, kw, kh in caps:
            active = kmap[lbl] in self.held_keys
            bg = (14, 165, 233) if active else (30, 41, 59)
            fg = (15, 23, 42) if active else (148, 163, 184)
            draw.rectangle([kx, ky, kx + kw, ky + kh], fill=bg, outline=(100, 116, 139), width=1)
            lw, lh = text_size(draw, lbl, f_sm)
            draw.text((kx + (kw - lw) // 2, ky + (kh - lh) // 2 - 1), lbl, font=f_sm, fill=fg)

        # Bottom-right: Ammo / Reload / Recoil
        draw.rectangle([416, self.height - 72, self.width - 10, self.height - 10], fill=(15, 23, 42), outline=(71, 85, 105), width=1)
        ammo_txt = "RELOAD..." if self.reloading_timer > 0.0 else f"MAG {st['mag']:>2} / {st['reserve']:>2}"
        ammo_col = (251, 191, 36) if (self.reloading_timer > 0.0 or st["mag"] <= 3) else (241, 245, 249)
        draw.text((428, self.height - 64), ammo_txt, font=f_hud, fill=ammo_col)
        draw.text((428, self.height - 38), f"RECOIL {st['recoil']:.1f}", font=f_sm, fill=(226, 232, 240))
        rec_w = int(min(1.0, st["recoil"] / 7.0) * 86)
        draw.rectangle([532, self.height - 35, 618, self.height - 24], fill=(30, 41, 59))
        if rec_w > 0:
            draw.rectangle([532, self.height - 35, 532 + rec_w, self.height - 24], fill=(248, 113, 113) if st["recoil"] > 2.5 else (56, 189, 248))

        return img

    def render_png(self) -> bytes:
        return encode_png(self.render_image())

    def visible_hud_note(self) -> str:
        return (
            f"All state is visible in pixels ({self.width}x{self.height}): crosshair at screen center, "
            "targets with orange helmet head hitbox, red torso body hitbox, floating HP bar and distance tag; "
            "HUD displays SCORE, KILLS, HS, TIME, TGT distance, ERR deg, YAW, PCH, HP, VEL [STOP/MOVE], "
            "active WASD/SHF/CTL keys, ADS badge, MAG/RESERVE ammo, and RECOIL bar. "
            f"Sensitivity: {self.sens} deg/count (+dx turns right/+yaw, +dy looks down/-pitch)."
        )

    def task_prompt(self) -> str:
        return (
            f"Play FPS Aim Trainer ({self.width}x{self.height}). Use true relative mouselook mouse_move_rel(dx, dy) "
            f"(+dx right, +dy down, {self.sens} deg/count) to snap the center crosshair onto the closest visible "
            "target's orange head hitbox. Counter-strafe with key_state(W/A/S/D/Shift/Ctrl) until VEL shows [STOP] "
            "for accurate shots, hold right mouse for ADS at range, left-click to fire, and tap R when MAG hits 0."
        )
