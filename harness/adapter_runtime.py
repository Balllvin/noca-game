"""Per-game LoRA adapter registry validation, hot-swap state, and latency budgets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Any, Literal

from harness.protocol import GAME_CONTROL_TOOL_NAME, tool_schema_sha256

BASE_MODEL_ID = "google/gemma-4-E2B-it"
DEFAULT_MAX_REFUSAL_RATE = 0.05
SUPPORTED_VISION_TIERS: tuple[int, ...] = (560, 1120)

# Measured Apple M5 Pro baselines from /Users/alvin/src/gemma4-mac-infer/README.md
MEASURED_M5_BASE_TOK_S = 126.0
MEASURED_M5_HYB_Q8_B4_AVG_TOK_S = 245.1
MEASURED_M5_HYB_Q8_B4_JSON_TOK_S = 324.6
MEASURED_M5_PREFILL_TOK_S = 5281.0
MEASURED_M5_VIT_560_MS = 103.0
MEASURED_M5_VIT_1120_MS = 124.0

ViabilityClass = Literal["turn_based", "realtime_ok", "playable_chunked", "needs_distilled_actor"]


@dataclass(frozen=True)
class AdapterSpec:
    game_id: str
    adapter_path: str
    base_model: str = BASE_MODEL_ID
    trunk_id: str = "noca-game-trunk-v1"
    lora_rank: int = 16
    lora_alpha: int = 32
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    tool_name: str = GAME_CONTROL_TOOL_NAME
    tool_schema_hash: str = field(default_factory=tool_schema_sha256)
    adapter_sha256: str | None = None
    vision_tier: int = 560
    tick_hz: int = 1
    ticks_per_turn: int = 1
    avg_output_tokens: int = 180
    refusal_rate_max: float = DEFAULT_MAX_REFUSAL_RATE
    enabled: bool = True
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.game_id:
            raise ValueError("AdapterSpec.game_id must be non-empty.")
        if self.base_model != BASE_MODEL_ID:
            raise ValueError(
                f"Adapter {self.game_id!r} must derive from {BASE_MODEL_ID!r}, got {self.base_model!r}."
            )
        if self.tool_name != GAME_CONTROL_TOOL_NAME:
            raise ValueError(
                f"Adapter {self.game_id!r} tool_name must be {GAME_CONTROL_TOOL_NAME!r}, got {self.tool_name!r}."
            )
        expected_hash = tool_schema_sha256()
        if self.tool_schema_hash != expected_hash:
            raise ValueError(
                f"Adapter {self.game_id!r} schema hash mismatch: {self.tool_schema_hash[:12]} != {expected_hash[:12]}."
            )
        if self.lora_rank <= 0 or self.lora_alpha <= 0:
            raise ValueError(f"Adapter {self.game_id!r} requires positive lora_rank and lora_alpha.")
        if self.vision_tier not in SUPPORTED_VISION_TIERS:
            raise ValueError(f"Adapter {self.game_id!r} unsupported vision_tier={self.vision_tier}.")
        if self.tick_hz <= 0 or not (1 <= self.ticks_per_turn <= 16):
            raise ValueError(
                f"Adapter {self.game_id!r} invalid tick_hz={self.tick_hz} or ticks_per_turn={self.ticks_per_turn}."
            )
        if not (0.0 <= self.refusal_rate_max <= DEFAULT_MAX_REFUSAL_RATE):
            raise ValueError(
                f"Adapter {self.game_id!r} refusal_rate_max={self.refusal_rate_max} exceeds {DEFAULT_MAX_REFUSAL_RATE}."
            )


@dataclass(frozen=True)
class SwapPlan:
    previous_game_id: str | None
    next_game_id: str
    adapter_path: str
    adapter_sha256: str | None
    invalidate_kv_prefix: bool
    reason: str


@dataclass(frozen=True)
class LatencyBudget:
    game_id: str
    spec_mode: str
    measured_or_modeled: str
    vision_ms: float
    prefill_ms: float
    decode_ms: float
    turn_latency_ms: float
    target_tick_hz: float
    ticks_per_turn: int
    effective_hz: float
    realtime_factor: float
    viability: ViabilityClass


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def estimate_latency_budget(
    spec: AdapterSpec,
    *,
    prompt_tokens: int = 320,
    spec_mode: Literal["base", "ngram+assistant:B4", "assistant:B6", "schema:B4"] = "ngram+assistant:B4",
    overhead_ms: float = 12.0,
) -> LatencyBudget:
    """Estimate turn latency and tick viability using gemma4-mac-infer benchmarks."""
    vit_ms = MEASURED_M5_VIT_1120_MS if spec.vision_tier == 1120 else MEASURED_M5_VIT_560_MS
    prefill_ms = (prompt_tokens / MEASURED_M5_PREFILL_TOK_S) * 1000.0
    if spec_mode == "base":
        tok_s = MEASURED_M5_BASE_TOK_S
        basis = "measured_m5_base_126"
    elif spec_mode == "ngram+assistant:B4":
        tok_s = MEASURED_M5_HYB_Q8_B4_AVG_TOK_S
        basis = "measured_m5_hyb_q8_b4_245"
    elif spec_mode == "assistant:B6":
        # Modeled extrapolation above measured B=4 (245.1 tok/s); requires live benchmark before claim.
        tok_s = MEASURED_M5_HYB_Q8_B4_AVG_TOK_S * 1.12
        basis = "modeled_extrapolation_b6"
    elif spec_mode == "schema:B4":
        # Modeled from measured json_tool Q8_0 B=4 (324.6 tok/s) for constrained tool spans.
        tok_s = MEASURED_M5_HYB_Q8_B4_JSON_TOK_S
        basis = "measured_m5_json_tool_b4_324"
    else:
        raise ValueError(f"Unsupported spec_mode={spec_mode!r}.")

    decode_ms = (spec.avg_output_tokens / tok_s) * 1000.0
    turn_ms = vit_ms + prefill_ms + decode_ms + overhead_ms
    eff_hz = spec.ticks_per_turn / (turn_ms / 1000.0)
    rtf = eff_hz / float(spec.tick_hz)

    if spec.tick_hz <= 1:
        viability: ViabilityClass = "turn_based"
    elif rtf >= 1.0:
        viability = "realtime_ok"
    elif rtf >= 0.25:
        viability = "playable_chunked"
    else:
        viability = "needs_distilled_actor"

    return LatencyBudget(
        game_id=spec.game_id,
        spec_mode=spec_mode,
        measured_or_modeled=basis,
        vision_ms=round(vit_ms, 2),
        prefill_ms=round(prefill_ms, 2),
        decode_ms=round(decode_ms, 2),
        turn_latency_ms=round(turn_ms, 2),
        target_tick_hz=float(spec.tick_hz),
        ticks_per_turn=spec.ticks_per_turn,
        effective_hz=round(eff_hz, 3),
        realtime_factor=round(rtf, 4),
        viability=viability,
    )


class AdapterRegistry:
    """Validated registry of per-game LoRA adapters with hot-swap tracking."""

    def __init__(self, specs: Mapping[str, AdapterSpec] | None = None) -> None:
        self._specs: dict[str, AdapterSpec] = {}
        self._active_game_id: str | None = None
        if specs:
            for spec in specs.values():
                self.register(spec)

    @property
    def active_game_id(self) -> str | None:
        return self._active_game_id

    def register(self, spec: AdapterSpec) -> None:
        self._specs[spec.game_id] = spec

    def get(self, game_id: str) -> AdapterSpec:
        if game_id not in self._specs:
            raise KeyError(f"Unknown game adapter {game_id!r}; known: {sorted(self._specs)}.")
        return self._specs[game_id]

    def list_games(self) -> list[str]:
        return sorted(self._specs.keys())

    def verify_on_disk(self, game_id: str, root: Path | str = ".") -> bool:
        spec = self.get(game_id)
        path = Path(root) / spec.adapter_path
        if not path.is_file():
            raise FileNotFoundError(f"Adapter file missing for {game_id!r}: {path}")
        if spec.adapter_sha256:
            actual = file_sha256(path)
            if actual != spec.adapter_sha256:
                raise ValueError(
                    f"Adapter SHA256 mismatch for {game_id!r}: {actual} != {spec.adapter_sha256}."
                )
        return True

    def swap_to(self, game_id: str) -> SwapPlan:
        spec = self.get(game_id)
        if not spec.enabled:
            raise ValueError(f"Adapter {game_id!r} is disabled.")
        prev = self._active_game_id
        changed = prev != game_id
        self._active_game_id = game_id
        return SwapPlan(
            previous_game_id=prev,
            next_game_id=game_id,
            adapter_path=spec.adapter_path,
            adapter_sha256=spec.adapter_sha256,
            invalidate_kv_prefix=changed,
            reason="adapter_changed" if changed else "already_active",
        )

    def latency_table(
        self,
        *,
        spec_mode: Literal["base", "ngram+assistant:B4", "assistant:B6", "schema:B4"] = "ngram+assistant:B4",
    ) -> list[LatencyBudget]:
        return [estimate_latency_budget(self._specs[gid], spec_mode=spec_mode) for gid in self.list_games()]
