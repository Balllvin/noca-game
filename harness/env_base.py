"""Clean multi-game GameEnv protocol, split enforcement, and deterministic replays."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

from harness.protocol import (
    ActionBatch,
    validate_game_control_args,
)

Split = Literal["train", "val", "sealed_eval"]
VALID_SPLITS: tuple[Split, ...] = ("train", "val", "sealed_eval")
SUPPORTED_VISION_TIERS: tuple[int, ...] = (560, 1120)

SPLIT_SEED_RANGES: dict[Split, tuple[int, int]] = {
    "train": (0, 1_000_000),
    "val": (1_000_000, 2_000_000),
    "sealed_eval": (2_000_000, 3_000_000),
}


def validate_split(split: str) -> Split:
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split {split!r}; expected one of {VALID_SPLITS}.")
    return split  # type: ignore[return-value]


def derive_episode_seed(game_id: str, split: Split, seed: int) -> int:
    """Derive a deterministic 63-bit RNG seed namespaced by (game_id, split, seed)."""
    validate_split(split)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {type(seed).__name__}.")
    digest = hashlib.sha256(f"{game_id}:{split}:{seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def assert_no_split_overlap(
    train_seeds: Iterable[int],
    val_seeds: Iterable[int],
    sealed_eval_seeds: Iterable[int],
) -> None:
    s_train = set(train_seeds)
    s_val = set(val_seeds)
    s_sealed = set(sealed_eval_seeds)
    tv = s_train & s_val
    ts = s_train & s_sealed
    vs = s_val & s_sealed
    if tv or ts or vs:
        raise ValueError(
            f"Split seed overlap detected: train&val={len(tv)}, train&sealed={len(ts)}, val&sealed={len(vs)}."
        )


def validate_reward_breakdown(
    reward_breakdown: Mapping[str, float],
    *,
    total_reward: float | None = None,
    min_component: float = -10.0,
    max_component: float = 10.0,
    non_negative: bool = False,
    tol: float = 1e-5,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in reward_breakdown.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"reward_breakdown key must be non-empty str, got {k!r}.")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"reward_breakdown[{k!r}] must be numeric, got {type(v).__name__}.")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"reward_breakdown[{k!r}] must be finite, got {v!r}.")
        if fv < min_component or fv > max_component:
            raise ValueError(
                f"reward_breakdown[{k!r}]={fv} outside bounds [{min_component}, {max_component}]."
            )
        if non_negative and fv < 0.0:
            raise ValueError(f"reward_breakdown[{k!r}]={fv} violates non_negative=True.")
        out[k] = fv
    if total_reward is not None and out:
        summed = sum(out.values())
        if abs(summed - float(total_reward)) > tol:
            raise ValueError(
                f"reward_breakdown sum {summed:.6f} does not match reward {float(total_reward):.6f}."
            )
    return out


@dataclass(frozen=True)
class GameObs:
    rgb_png_bytes: bytes
    width: int
    height: int
    state_id: str
    game_id: str
    visible_hud_note: str
    task_prompt: str
    step_index: int
    vision_tier: int = 560
    split: Split = "train"
    seed: int = 0
    tick_ms: int = 0
    input_state: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.rgb_png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("GameObs.rgb_png_bytes must start with a valid PNG signature.")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"GameObs dimensions must be positive, got ({self.width}, {self.height}).")
        if not self.state_id or not self.game_id:
            raise ValueError("GameObs requires non-empty state_id and game_id.")
        if self.vision_tier not in SUPPORTED_VISION_TIERS:
            raise ValueError(f"vision_tier must be one of {SUPPORTED_VISION_TIERS}, got {self.vision_tier}.")
        validate_split(self.split)
        if self.step_index < 0:
            raise ValueError(f"step_index must be >= 0, got {self.step_index}.")

    def image_sha256(self) -> str:
        return hashlib.sha256(self.rgb_png_bytes).hexdigest()


@dataclass(frozen=True)
class StepResult:
    obs: GameObs
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)
    reward_breakdown: dict[str, float] = field(default_factory=dict)
    oracle_action: dict[str, Any] | None = None
    oracle_reward: float | None = None
    is_legal: bool = True
    event: str = "step"

    def __post_init__(self) -> None:
        if isinstance(self.reward, bool) or not math.isfinite(float(self.reward)):
            raise ValueError(f"StepResult.reward must be finite float, got {self.reward!r}.")
        if self.oracle_reward is not None and (
            isinstance(self.oracle_reward, bool) or not math.isfinite(float(self.oracle_reward))
        ):
            raise ValueError(f"StepResult.oracle_reward must be finite float, got {self.oracle_reward!r}.")
        if self.reward_breakdown:
            validate_reward_breakdown(self.reward_breakdown, total_reward=float(self.reward))


class GameEnv(ABC):
    """Abstract base interface shared by all NOCA Game environments."""

    game_id: str = "base"
    default_width: int = 512
    default_height: int = 512
    tick_hz: int = 1
    vision_tier: int = 560

    @abstractmethod
    def reset(self, seed: int, split: Split = "train") -> GameObs:
        """Reset environment deterministically for (seed, split) and return initial GameObs."""

    @abstractmethod
    def step(self, action_batch: ActionBatch | Mapping[str, Any]) -> StepResult:
        """Apply one validated game_control ActionBatch and return StepResult."""

    def close(self) -> None:
        """Release any external resources (e.g. Stockfish subprocess)."""

    def oracle_step_action(self) -> dict[str, Any] | None:
        """Return canonical game_control dict for the current optimal move, if available."""
        return None

    def coerce_batch(
        self,
        action_batch: ActionBatch | Mapping[str, Any],
        *,
        width: int,
        height: int,
        expected_state_id: str | None = None,
    ) -> ActionBatch:
        if isinstance(action_batch, ActionBatch):
            return validate_game_control_args(
                action_batch.to_dict(),
                width=width,
                height=height,
                expected_state_id=expected_state_id,
            )
        return validate_game_control_args(
            action_batch,
            width=width,
            height=height,
            expected_state_id=expected_state_id,
        )

    def __enter__(self) -> GameEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


@dataclass(frozen=True)
class ReplayRecord:
    """Compact deterministic episode replay with zero raw video/PNG blobs."""

    game_id: str
    seed: int
    split: Split
    initial_state_id: str
    actions: list[dict[str, Any]]
    rewards: list[float]
    events: list[str]
    terminated: bool
    truncated: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_id": self.game_id,
            "seed": self.seed,
            "split": self.split,
            "initial_state_id": self.initial_state_id,
            "actions": self.actions,
            "rewards": self.rewards,
            "events": self.events,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "metadata": self.metadata,
        }

    def replay_sha256(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReplayRecord:
        for forbidden in ("frames", "rgb_png_bytes", "video_bytes", "screenshots"):
            if forbidden in data:
                raise ValueError(f"ReplayRecord forbids raw media field {forbidden!r}.")
        return cls(
            game_id=str(data["game_id"]),
            seed=int(data["seed"]),
            split=validate_split(str(data["split"])),
            initial_state_id=str(data["initial_state_id"]),
            actions=[dict(a) for a in data["actions"]],
            rewards=[float(r) for r in data["rewards"]],
            events=[str(e) for e in data["events"]],
            terminated=bool(data["terminated"]),
            truncated=bool(data["truncated"]),
            metadata=dict(data.get("metadata") or {}),
        )


class ReplayRecorder:
    """Records (game_id, seed, actions) without storing multi-GB raw images."""

    def __init__(self, initial_obs: GameObs, *, metadata: Mapping[str, Any] | None = None) -> None:
        self.game_id = initial_obs.game_id
        self.seed = initial_obs.seed
        self.split: Split = initial_obs.split
        self.initial_state_id = initial_obs.state_id
        self.metadata: dict[str, Any] = dict(metadata or {})
        self._actions: list[dict[str, Any]] = []
        self._rewards: list[float] = []
        self._events: list[str] = []
        self._terminated = False
        self._truncated = False

    def record(self, action_batch: ActionBatch | Mapping[str, Any], result: StepResult) -> None:
        act_dict = action_batch.to_dict() if isinstance(action_batch, ActionBatch) else dict(action_batch)
        self._actions.append(act_dict)
        self._rewards.append(float(result.reward))
        self._events.append(str(result.event))
        self._terminated = bool(result.terminated)
        self._truncated = bool(result.truncated)

    def build(self) -> ReplayRecord:
        return ReplayRecord(
            game_id=self.game_id,
            seed=self.seed,
            split=self.split,
            initial_state_id=self.initial_state_id,
            actions=list(self._actions),
            rewards=list(self._rewards),
            events=list(self._events),
            terminated=self._terminated,
            truncated=self._truncated,
            metadata=dict(self.metadata),
        )

    def save_jsonl_gz(self, path: Path | str) -> str:
        rec = self.build()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
        with gzip.open(target, "at", encoding="utf-8") as fh:
            fh.write(line)
        return rec.replay_sha256()


def replay_episode(env: GameEnv, record: ReplayRecord, *, tol: float = 1e-5) -> bool:
    """Re-execute a ReplayRecord on env and verify exact reproducibility."""
    obs = env.reset(seed=record.seed, split=record.split)
    if obs.game_id != record.game_id or obs.state_id != record.initial_state_id:
        raise ValueError(
            f"Replay mismatch at reset: got ({obs.game_id}, {obs.state_id}), "
            f"expected ({record.game_id}, {record.initial_state_id})."
        )
    last_term = False
    last_trunc = False
    for i, action in enumerate(record.actions):
        res = env.step(action)
        if abs(float(res.reward) - record.rewards[i]) > tol:
            raise ValueError(
                f"Replay reward mismatch at step {i}: got {res.reward}, expected {record.rewards[i]}."
            )
        if res.event != record.events[i]:
            raise ValueError(
                f"Replay event mismatch at step {i}: got {res.event!r}, expected {record.events[i]!r}."
            )
        last_term = bool(res.terminated)
        last_trunc = bool(res.truncated)
    if last_term != record.terminated or last_trunc != record.truncated:
        raise ValueError(
            f"Replay terminal mismatch: got ({last_term}, {last_trunc}), "
            f"expected ({record.terminated}, {record.truncated})."
        )
    return True
