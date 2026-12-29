"""Unified true mouse and keyboard game_control schema and virtual InputState.

Backward-compatible with Gemma-4 <|tool_call> syntax and capture_px coordinates.
No terminate tool exists: episodes end strictly on environment termination.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any, Literal, TypeAlias

GAME_CONTROL_TOOL_NAME = "game_control"
MAX_TICKS_PER_BATCH = 16
MAX_ACTIONS_PER_TICK = 8
MAX_WAIT_MS = 5000
MAX_TOTAL_BATCH_MS = 10000
MAX_DURATION_MS = 1000
MAX_WHEEL_DELTA = 10000
MAX_CLICKS = 3
MAX_REL_DELTA = 1_000_000

MOUSE_BUTTONS: tuple[str, ...] = ("left", "right", "middle")
MOUSE_BUTTON_STATES: tuple[str, ...] = ("down", "up", "click")
KEY_STATES: tuple[str, ...] = ("down", "up", "tap")
FORBIDDEN_ACTION_NAMES: frozenset[str] = frozenset(
    {"terminate", "finish", "done", "end_game", "stop", "exit", "quit"}
)

_KEY_ALIASES: dict[str, str] = {
    " ": "Space",
    "space": "Space",
    "spacebar": "Space",
    "enter": "Enter",
    "return": "Enter",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "backspace": "Backspace",
    "delete": "Delete",
    "del": "Delete",
    "up": "ArrowUp",
    "arrowup": "ArrowUp",
    "arrow_up": "ArrowUp",
    "down": "ArrowDown",
    "arrowdown": "ArrowDown",
    "arrow_down": "ArrowDown",
    "left": "ArrowLeft",
    "arrowleft": "ArrowLeft",
    "arrow_left": "ArrowLeft",
    "right": "ArrowRight",
    "arrowright": "ArrowRight",
    "arrow_right": "ArrowRight",
    "ctrl": "Ctrl",
    "control": "Ctrl",
    "lctrl": "Ctrl",
    "rctrl": "Ctrl",
    "shift": "Shift",
    "lshift": "Shift",
    "rshift": "Shift",
    "alt": "Alt",
    "lalt": "Alt",
    "ralt": "Alt",
    "option": "Alt",
    "meta": "Meta",
    "cmd": "Meta",
    "command": "Meta",
    "super": "Meta",
}

_ALLOWED_NAMED_KEYS: frozenset[str] = frozenset(
    {
        "Space",
        "Enter",
        "Escape",
        "Tab",
        "Backspace",
        "Delete",
        "ArrowUp",
        "ArrowDown",
        "ArrowLeft",
        "ArrowRight",
        "Ctrl",
        "Shift",
        "Alt",
        "Meta",
        "Home",
        "End",
        "PageUp",
        "PageDown",
        "Insert",
        *(f"F{i}" for i in range(1, 13)),
    }
)


def _action_variants_schema() -> list[dict[str, Any]]:
    return [
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["action", "x", "y"],
            "properties": {
                "action": {"type": "string", "const": "mouse_move_abs"},
                "x": {"type": "integer", "minimum": 0, "description": "Pixel X in capture_px [0, width-1]."},
                "y": {"type": "integer", "minimum": 0, "description": "Pixel Y in capture_px [0, height-1]."},
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["action", "dx", "dy"],
            "properties": {
                "action": {"type": "string", "const": "mouse_move_rel"},
                "dx": {"type": "number", "description": "Unbounded signed horizontal delta for mouselook."},
                "dy": {"type": "number", "description": "Unbounded signed vertical delta for mouselook."},
                "duration_ms": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_DURATION_MS,
                    "description": "Optional sweep duration in milliseconds.",
                },
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["action", "button", "state"],
            "properties": {
                "action": {"type": "string", "const": "mouse_button"},
                "button": {"type": "string", "enum": list(MOUSE_BUTTONS)},
                "state": {"type": "string", "enum": list(MOUSE_BUTTON_STATES)},
                "clicks": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_CLICKS,
                    "description": "Click count (only valid when state='click').",
                },
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["action", "delta_x", "delta_y"],
            "properties": {
                "action": {"type": "string", "const": "mouse_wheel"},
                "delta_x": {"type": "integer", "minimum": -MAX_WHEEL_DELTA, "maximum": MAX_WHEEL_DELTA},
                "delta_y": {"type": "integer", "minimum": -MAX_WHEEL_DELTA, "maximum": MAX_WHEEL_DELTA},
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["action", "key", "state"],
            "properties": {
                "action": {"type": "string", "const": "key_state"},
                "key": {"type": "string", "description": "Key name: a-z, 0-9, ArrowUp/Down/Left/Right, Space, Ctrl, Shift, Alt, Enter, Escape, Tab, F1-F12."},
                "state": {"type": "string", "enum": list(KEY_STATES)},
                "hold_ms": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_WAIT_MS,
                    "description": "Optional hold duration in milliseconds for tap.",
                },
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["action", "ms"],
            "properties": {
                "action": {"type": "string", "const": "wait_ms"},
                "ms": {"type": "integer", "minimum": 0, "maximum": MAX_WAIT_MS},
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["action"],
            "properties": {
                "action": {"type": "string", "const": "noop"},
            },
        },
    ]


GAME_CONTROL_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": GAME_CONTROL_TOOL_NAME,
        "description": (
            "Control the game with true mouse and keyboard events in capture_px space. "
            "Emit a micro-tick sequence (ticks: 1..16) with simultaneous held keys/buttons "
            "and unbounded signed mouse_move_rel(dx, dy) for FPS mouselook. "
            "Omit optional fields rather than passing null. There is no terminate action."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["state_id", "ticks"],
            "properties": {
                "state_id": {
                    "type": "string",
                    "description": "Exact state_id of the observed frame this command acts on.",
                },
                "ticks": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_TICKS_PER_BATCH,
                    "description": "Ordered micro-ticks (1..16) executed sequentially from the current input state.",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["dt_ms", "actions"],
                        "properties": {
                            "dt_ms": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": MAX_WAIT_MS,
                                "description": "Elapsed milliseconds for this micro-tick (e.g. 16 for ~60 Hz).",
                            },
                            "actions": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": MAX_ACTIONS_PER_TICK,
                                "items": {"anyOf": _action_variants_schema()},
                            },
                        },
                    },
                },
            },
        },
    },
}


def tool_schema_sha256(schema: Mapping[str, Any] = GAME_CONTROL_TOOL_SCHEMA) -> str:
    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ProtocolValidationError(ValueError):
    """Structured validation error carrying a crisp retry hint for the agent."""

    def __init__(self, code: str, message: str, hint: str) -> None:
        super().__init__(f"{code}: {message} Hint: {hint}")
        self.code = code
        self.message = message
        self.hint = hint

    def to_tool_response(self, *, state_id: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": False,
            "error_code": self.code,
            "error": self.message,
            "hint": self.hint,
        }
        if state_id:
            payload["expected_state_id"] = state_id
        return payload


@dataclass(frozen=True)
class MouseMoveAbs:
    x: int
    y: int
    action: Literal["mouse_move_abs"] = "mouse_move_abs"

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "x": self.x, "y": self.y}


@dataclass(frozen=True)
class MouseMoveRel:
    dx: float
    dy: float
    duration_ms: int = 0
    action: Literal["mouse_move_rel"] = "mouse_move_rel"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "action": self.action,
            "dx": int(self.dx) if float(self.dx).is_integer() else float(self.dx),
            "dy": int(self.dy) if float(self.dy).is_integer() else float(self.dy),
        }
        if self.duration_ms:
            out["duration_ms"] = self.duration_ms
        return out


@dataclass(frozen=True)
class MouseButton:
    button: Literal["left", "right", "middle"]
    state: Literal["down", "up", "click"]
    clicks: int = 1
    action: Literal["mouse_button"] = "mouse_button"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "action": self.action,
            "button": self.button,
            "state": self.state,
        }
        if self.clicks != 1:
            out["clicks"] = self.clicks
        return out


@dataclass(frozen=True)
class MouseWheel:
    delta_x: int
    delta_y: int
    action: Literal["mouse_wheel"] = "mouse_wheel"

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "delta_x": self.delta_x, "delta_y": self.delta_y}


@dataclass(frozen=True)
class KeyState:
    key: str
    state: Literal["down", "up", "tap"]
    hold_ms: int = 0
    action: Literal["key_state"] = "key_state"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "action": self.action,
            "key": self.key,
            "state": self.state,
        }
        if self.hold_ms:
            out["hold_ms"] = self.hold_ms
        return out


@dataclass(frozen=True)
class WaitMs:
    ms: int
    action: Literal["wait_ms"] = "wait_ms"

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "ms": self.ms}


@dataclass(frozen=True)
class Noop:
    action: Literal["noop"] = "noop"

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action}


GameAction: TypeAlias = (
    MouseMoveAbs | MouseMoveRel | MouseButton | MouseWheel | KeyState | WaitMs | Noop
)


@dataclass(frozen=True)
class ActionTick:
    dt_ms: int
    actions: tuple[GameAction, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dt_ms": self.dt_ms,
            "actions": [a.to_dict() for a in self.actions],
        }


@dataclass(frozen=True)
class ActionBatch:
    state_id: str
    ticks: tuple[ActionTick, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_id": self.state_id,
            "ticks": [t.to_dict() for t in self.ticks],
        }

    def total_dt_ms(self) -> int:
        return sum(t.dt_ms for t in self.ticks)

    def flat_actions(self) -> list[GameAction]:
        return [a for t in self.ticks for a in t.actions]


@dataclass(frozen=True)
class AppliedEvent:
    tick_ms: int
    action: str
    detail: dict[str, Any]


def _reject_nulls(value: Any, path: str = "$") -> None:
    if value is None:
        raise ProtocolValidationError(
            "null_field",
            f"Null value at {path}.",
            "Omit optional fields instead of sending null.",
        )
    if isinstance(value, Mapping):
        for k, v in value.items():
            _reject_nulls(v, f"{path}.{k}")
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _reject_nulls(item, f"{path}[{idx}]")


def _require_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ProtocolValidationError(
            "bad_arg_type",
            f"Field {name!r} must be an integer, got {type(val).__name__}.",
            f"Pass an integer for {name!r} (no strings, floats, booleans, or null).",
        )
    if lo is not None and val < lo:
        raise ProtocolValidationError(
            "out_of_range",
            f"Field {name!r}={val} is below minimum {lo}.",
            f"Set {name!r} within [{lo}, {hi if hi is not None else 'inf'}].",
        )
    if hi is not None and val > hi:
        raise ProtocolValidationError(
            "out_of_range",
            f"Field {name!r}={val} exceeds maximum {hi}.",
            f"Set {name!r} within [{lo if lo is not None else '-inf'}, {hi}].",
        )
    return val


def _require_number(val: Any, name: str, *, abs_max: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ProtocolValidationError(
            "bad_arg_type",
            f"Field {name!r} must be a finite number, got {type(val).__name__}.",
            f"Pass an int or float for {name!r}.",
        )
    fval = float(val)
    if not math.isfinite(fval):
        raise ProtocolValidationError(
            "non_finite",
            f"Field {name!r} must be finite, got {val!r}.",
            f"Use a finite signed delta for {name!r}.",
        )
    if abs_max is not None and abs(fval) > abs_max:
        raise ProtocolValidationError(
            "out_of_range",
            f"|{name}|={abs(fval)} exceeds safety limit {abs_max}.",
            f"Keep {name!r} within [{-abs_max}, {abs_max}].",
        )
    return fval


def _reject_extra_keys(obj: Mapping[str, Any], allowed: frozenset[str], ctx: str) -> None:
    extra = sorted(k for k in obj.keys() if k not in allowed)
    if extra:
        raise ProtocolValidationError(
            "unknown_field",
            f"Unexpected field(s) in {ctx}: {extra}.",
            f"Allowed fields for {ctx}: {sorted(allowed)}.",
        )


def canonicalize_key(raw_key: Any) -> str:
    if not isinstance(raw_key, str) or not raw_key:
        raise ProtocolValidationError(
            "bad_key",
            f"Key must be a non-empty string, got {raw_key!r}.",
            "Use a key like 'w', 'a', 's', 'd', 'Space', 'ArrowUp', 'Ctrl', 'Shift', '1'.",
        )
    if raw_key == " ":
        return "Space"
    stripped = raw_key.strip()
    if not stripped:
        raise ProtocolValidationError(
            "bad_key",
            "Key cannot be whitespace other than single space.",
            "Pass 'Space' for the spacebar.",
        )
    if len(stripped) == 1 and stripped.isascii() and (stripped.isalnum() or stripped in "-=[]\\;',./`"):
        return stripped.lower()
    lower = stripped.lower()
    if lower in _KEY_ALIASES:
        return _KEY_ALIASES[lower]
    if stripped.upper().startswith("F") and stripped[1:].isdigit():
        fkey = f"F{int(stripped[1:])}"
        if fkey in _ALLOWED_NAMED_KEYS:
            return fkey
    if stripped in _ALLOWED_NAMED_KEYS:
        return stripped
    raise ProtocolValidationError(
        "bad_key",
        f"Unsupported key name {raw_key!r}.",
        "Use a-z, 0-9, ArrowUp/Down/Left/Right, Space, Ctrl, Shift, Alt, Enter, Escape, Tab, or F1-F12.",
    )


def _validate_action(
    raw: Any,
    *,
    width: int,
    height: int,
    ctx: str,
) -> GameAction:
    if not isinstance(raw, Mapping):
        raise ProtocolValidationError(
            "bad_action",
            f"{ctx} must be an object, got {type(raw).__name__}.",
            "Each action must be an object with an 'action' field.",
        )
    act = raw.get("action")
    if not isinstance(act, str) or not act:
        raise ProtocolValidationError(
            "missing_action",
            f"{ctx} is missing string field 'action'.",
            "Set action to mouse_move_abs, mouse_move_rel, mouse_button, mouse_wheel, key_state, wait_ms, or noop.",
        )
    if act in FORBIDDEN_ACTION_NAMES:
        raise ProtocolValidationError(
            "forbidden_terminate",
            f"Action {act!r} is not part of game_control.",
            "There is no terminate tool; play until the environment ends the episode.",
        )
    if act == "action_seq":
        raise ProtocolValidationError(
            "nested_action_seq",
            "action_seq cannot be nested inside a tick.",
            "Place micro-ticks directly in the top-level 'ticks' array (1..16 items).",
        )
    if act == "mouse_move_abs":
        _reject_extra_keys(raw, frozenset({"action", "x", "y"}), ctx)
        if "x" not in raw or "y" not in raw:
            raise ProtocolValidationError(
                "missing_field",
                f"{ctx} mouse_move_abs requires 'x' and 'y'.",
                f"Pass integer capture_px coordinates x in [0, {width - 1}], y in [0, {height - 1}].",
            )
        x = _require_int(raw["x"], "x", lo=0, hi=width - 1)
        y = _require_int(raw["y"], "y", lo=0, hi=height - 1)
        return MouseMoveAbs(x=x, y=y)
    if act == "mouse_move_rel":
        _reject_extra_keys(raw, frozenset({"action", "dx", "dy", "duration_ms"}), ctx)
        if "dx" not in raw or "dy" not in raw:
            raise ProtocolValidationError(
                "missing_field",
                f"{ctx} mouse_move_rel requires 'dx' and 'dy'.",
                "Pass unbounded signed deltas dx, dy (e.g. dx:-40, dy:8).",
            )
        dx = _require_number(raw["dx"], "dx", abs_max=MAX_REL_DELTA)
        dy = _require_number(raw["dy"], "dy", abs_max=MAX_REL_DELTA)
        duration_ms = (
            _require_int(raw["duration_ms"], "duration_ms", lo=0, hi=MAX_DURATION_MS)
            if "duration_ms" in raw
            else 0
        )
        return MouseMoveRel(dx=dx, dy=dy, duration_ms=duration_ms)
    if act == "mouse_button":
        _reject_extra_keys(raw, frozenset({"action", "button", "state", "clicks"}), ctx)
        button = raw.get("button")
        state = raw.get("state")
        if button not in MOUSE_BUTTONS:
            raise ProtocolValidationError(
                "bad_button",
                f"{ctx} invalid button {button!r}.",
                f"Choose button from {list(MOUSE_BUTTONS)}.",
            )
        if state not in MOUSE_BUTTON_STATES:
            raise ProtocolValidationError(
                "bad_button_state",
                f"{ctx} invalid button state {state!r}.",
                f"Choose state from {list(MOUSE_BUTTON_STATES)}.",
            )
        clicks = _require_int(raw["clicks"], "clicks", lo=1, hi=MAX_CLICKS) if "clicks" in raw else 1
        if state != "click" and clicks != 1:
            raise ProtocolValidationError(
                "invalid_clicks",
                f"{ctx} clicks={clicks} is only valid with state='click'.",
                "Omit clicks when state is 'down' or 'up'.",
            )
        return MouseButton(button=button, state=state, clicks=clicks)
    if act == "mouse_wheel":
        _reject_extra_keys(raw, frozenset({"action", "delta_x", "delta_y"}), ctx)
        if "delta_x" not in raw or "delta_y" not in raw:
            raise ProtocolValidationError(
                "missing_field",
                f"{ctx} mouse_wheel requires 'delta_x' and 'delta_y'.",
                "Pass signed integer deltas (use 0 for the unused axis).",
            )
        dx_w = _require_int(raw["delta_x"], "delta_x", lo=-MAX_WHEEL_DELTA, hi=MAX_WHEEL_DELTA)
        dy_w = _require_int(raw["delta_y"], "delta_y", lo=-MAX_WHEEL_DELTA, hi=MAX_WHEEL_DELTA)
        if dx_w == 0 and dy_w == 0:
            raise ProtocolValidationError(
                "zero_wheel",
                f"{ctx} mouse_wheel has delta_x=0 and delta_y=0.",
                "Use a non-zero delta or emit noop.",
            )
        return MouseWheel(delta_x=dx_w, delta_y=dy_w)
    if act == "key_state":
        _reject_extra_keys(raw, frozenset({"action", "key", "state", "hold_ms"}), ctx)
        key = canonicalize_key(raw.get("key"))
        state = raw.get("state")
        if state not in KEY_STATES:
            raise ProtocolValidationError(
                "bad_key_state",
                f"{ctx} invalid key state {state!r}.",
                f"Choose state from {list(KEY_STATES)}.",
            )
        hold_ms = _require_int(raw["hold_ms"], "hold_ms", lo=0, hi=MAX_WAIT_MS) if "hold_ms" in raw else 0
        if state != "tap" and hold_ms != 0:
            raise ProtocolValidationError(
                "invalid_hold_ms",
                f"{ctx} hold_ms={hold_ms} is only valid with state='tap'.",
                "Use state='down' followed by a later tick with state='up' for sustained holds.",
            )
        return KeyState(key=key, state=state, hold_ms=hold_ms)
    if act == "wait_ms":
        _reject_extra_keys(raw, frozenset({"action", "ms"}), ctx)
        if "ms" not in raw:
            raise ProtocolValidationError(
                "missing_field",
                f"{ctx} wait_ms requires 'ms'.",
                f"Pass integer ms in [0, {MAX_WAIT_MS}].",
            )
        ms = _require_int(raw["ms"], "ms", lo=0, hi=MAX_WAIT_MS)
        return WaitMs(ms=ms)
    if act == "noop":
        _reject_extra_keys(raw, frozenset({"action"}), ctx)
        return Noop()
    raise ProtocolValidationError(
        "unknown_action",
        f"{ctx} unknown action {act!r}.",
        "Use mouse_move_abs, mouse_move_rel, mouse_button, mouse_wheel, key_state, wait_ms, or noop.",
    )


def validate_game_control_args(
    args: Mapping[str, Any],
    *,
    width: int,
    height: int,
    expected_state_id: str | None = None,
) -> ActionBatch:
    if width <= 0 or height <= 0:
        raise ValueError(f"Frame dimensions must be positive, got ({width}, {height}).")
    if not isinstance(args, Mapping):
        raise ProtocolValidationError(
            "bad_args",
            f"game_control arguments must be an object, got {type(args).__name__}.",
            "Pass {state_id: '...', ticks: [{dt_ms: 16, actions: [...]}]}.",
        )
    _reject_nulls(args)
    if "action" in args and args["action"] in FORBIDDEN_ACTION_NAMES:
        raise ProtocolValidationError(
            "forbidden_terminate",
            f"Action {args['action']!r} is forbidden.",
            "There is no terminate tool; send {state_id, ticks:[...]} until the game ends.",
        )
    if "actions" in args and "ticks" not in args:
        raise ProtocolValidationError(
            "missing_ticks",
            "Top-level 'actions' found without 'ticks'.",
            "Wrap actions as ticks: [{dt_ms: 16, actions: [...]}].",
        )
    _reject_extra_keys(args, frozenset({"state_id", "ticks"}), "game_control")
    state_id = args.get("state_id")
    if not isinstance(state_id, str) or not state_id.strip():
        raise ProtocolValidationError(
            "missing_state_id",
            "game_control requires non-empty string 'state_id'.",
            f"Copy the latest observed state_id{f' ({expected_state_id!r})' if expected_state_id else ''}.",
        )
    if expected_state_id is not None and state_id != expected_state_id:
        raise ProtocolValidationError(
            "stale_state_id",
            f"Received stale state_id={state_id!r}, expected {expected_state_id!r}.",
            f"Re-issue your action against the current frame state_id={expected_state_id!r}.",
        )
    raw_ticks = args.get("ticks")
    if not isinstance(raw_ticks, list) or not raw_ticks:
        raise ProtocolValidationError(
            "bad_ticks",
            "Field 'ticks' must be a non-empty list.",
            f"Provide 1..{MAX_TICKS_PER_BATCH} micro-ticks with dt_ms and actions.",
        )
    if len(raw_ticks) > MAX_TICKS_PER_BATCH:
        raise ProtocolValidationError(
            "too_many_ticks",
            f"Received {len(raw_ticks)} ticks; maximum is {MAX_TICKS_PER_BATCH}.",
            f"Split into multiple turns of at most {MAX_TICKS_PER_BATCH} micro-ticks.",
        )
    parsed_ticks: list[ActionTick] = []
    total_ms = 0
    for ti, raw_tick in enumerate(raw_ticks):
        ctx = f"ticks[{ti}]"
        if not isinstance(raw_tick, Mapping):
            raise ProtocolValidationError(
                "bad_tick",
                f"{ctx} must be an object.",
                "Each tick must have {dt_ms: int, actions: [...]}.",
            )
        _reject_extra_keys(raw_tick, frozenset({"dt_ms", "actions"}), ctx)
        if "dt_ms" not in raw_tick:
            raise ProtocolValidationError(
                "missing_dt_ms",
                f"{ctx} missing 'dt_ms'.",
                "Specify elapsed ms for each tick (e.g. 16 for 60 Hz, 0 for turn-based).",
            )
        dt_ms = _require_int(raw_tick["dt_ms"], f"{ctx}.dt_ms", lo=0, hi=MAX_WAIT_MS)
        total_ms += dt_ms
        raw_actions = raw_tick.get("actions")
        if not isinstance(raw_actions, list) or not raw_actions:
            raise ProtocolValidationError(
                "bad_actions",
                f"{ctx}.actions must be a non-empty list.",
                f"Provide 1..{MAX_ACTIONS_PER_TICK} actions per tick.",
            )
        if len(raw_actions) > MAX_ACTIONS_PER_TICK:
            raise ProtocolValidationError(
                "too_many_actions",
                f"{ctx}.actions has {len(raw_actions)} items; maximum is {MAX_ACTIONS_PER_TICK}.",
                "Spread simultaneous or sequential inputs across additional micro-ticks.",
            )
        parsed_actions = tuple(
            _validate_action(a, width=width, height=height, ctx=f"{ctx}.actions[{ai}]")
            for ai, a in enumerate(raw_actions)
        )
        parsed_ticks.append(ActionTick(dt_ms=dt_ms, actions=parsed_actions))
    if total_ms > MAX_TOTAL_BATCH_MS:
        raise ProtocolValidationError(
            "batch_duration_exceeded",
            f"Total batch duration {total_ms} ms exceeds {MAX_TOTAL_BATCH_MS} ms.",
            f"Keep sum(dt_ms) <= {MAX_TOTAL_BATCH_MS}.",
        )
    return ActionBatch(state_id=state_id, ticks=tuple(parsed_ticks))


def action_batch_to_dict(batch: ActionBatch) -> dict[str, Any]:
    return batch.to_dict()


def action_batch_from_dict(
    args: Mapping[str, Any],
    *,
    width: int,
    height: int,
    expected_state_id: str | None = None,
) -> ActionBatch:
    return validate_game_control_args(
        args,
        width=width,
        height=height,
        expected_state_id=expected_state_id,
    )


def single_tick_batch(
    state_id: str,
    actions: Sequence[GameAction | Mapping[str, Any]],
    *,
    dt_ms: int = 0,
    width: int | None = None,
    height: int | None = None,
) -> dict[str, Any]:
    raw_actions = [a.to_dict() if not isinstance(a, Mapping) else dict(a) for a in actions]
    payload = {"state_id": state_id, "ticks": [{"dt_ms": dt_ms, "actions": raw_actions}]}
    if width is not None and height is not None:
        return validate_game_control_args(payload, width=width, height=height).to_dict()
    return payload


def action_seq_batch(
    state_id: str,
    ticks: Sequence[tuple[int, Sequence[GameAction | Mapping[str, Any]]]],
    *,
    width: int | None = None,
    height: int | None = None,
) -> dict[str, Any]:
    raw_ticks = [
        {
            "dt_ms": dt_ms,
            "actions": [a.to_dict() if not isinstance(a, Mapping) else dict(a) for a in acts],
        }
        for dt_ms, acts in ticks
    ]
    payload = {"state_id": state_id, "ticks": raw_ticks}
    if width is not None and height is not None:
        return validate_game_control_args(payload, width=width, height=height).to_dict()
    return payload


@dataclass
class InputState:
    """Stateful virtual keyboard and mouse tracker across micro-ticks and turns."""

    cursor_x: float = 0.0
    cursor_y: float = 0.0
    accum_dx: float = 0.0
    accum_dy: float = 0.0
    wheel_dx: int = 0
    wheel_dy: int = 0
    held_keys: set[str] = field(default_factory=set)
    held_buttons: set[str] = field(default_factory=set)
    tick_ms: int = 0

    def snapshot(self) -> dict[str, Any]:
        return {
            "cursor_x": round(self.cursor_x, 3),
            "cursor_y": round(self.cursor_y, 3),
            "accum_dx": round(self.accum_dx, 3),
            "accum_dy": round(self.accum_dy, 3),
            "held_keys": sorted(self.held_keys),
            "held_buttons": sorted(self.held_buttons),
            "tick_ms": self.tick_ms,
        }

    def copy(self) -> InputState:
        return InputState(
            cursor_x=self.cursor_x,
            cursor_y=self.cursor_y,
            accum_dx=self.accum_dx,
            accum_dy=self.accum_dy,
            wheel_dx=self.wheel_dx,
            wheel_dy=self.wheel_dy,
            held_keys=set(self.held_keys),
            held_buttons=set(self.held_buttons),
            tick_ms=self.tick_ms,
        )

    def release_all(self) -> None:
        self.held_keys.clear()
        self.held_buttons.clear()

    def apply_action(
        self,
        action: GameAction,
        *,
        width: int | None = None,
        height: int | None = None,
    ) -> AppliedEvent:
        if isinstance(action, MouseMoveAbs):
            if width is not None and not (0 <= action.x < width):
                raise ProtocolValidationError(
                    "out_of_range",
                    f"x={action.x} outside [0, {width - 1}].",
                    f"Clamp cursor x to [0, {width - 1}].",
                )
            if height is not None and not (0 <= action.y < height):
                raise ProtocolValidationError(
                    "out_of_range",
                    f"y={action.y} outside [0, {height - 1}].",
                    f"Clamp cursor y to [0, {height - 1}].",
                )
            self.cursor_x = float(action.x)
            self.cursor_y = float(action.y)
            return AppliedEvent(self.tick_ms, action.action, {"x": action.x, "y": action.y})
        if isinstance(action, MouseMoveRel):
            # True relative delta mouselook: never clamp accum_dx/accum_dy to screen dimensions.
            self.accum_dx += float(action.dx)
            self.accum_dy += float(action.dy)
            self.tick_ms += action.duration_ms
            return AppliedEvent(
                self.tick_ms,
                action.action,
                {
                    "dx": action.dx,
                    "dy": action.dy,
                    "duration_ms": action.duration_ms,
                    "accum_dx": self.accum_dx,
                    "accum_dy": self.accum_dy,
                },
            )
        if isinstance(action, MouseButton):
            if action.state == "down":
                self.held_buttons.add(action.button)
            elif action.state == "up":
                self.held_buttons.discard(action.button)
            else:
                self.held_buttons.discard(action.button)
            return AppliedEvent(
                self.tick_ms,
                action.action,
                {
                    "button": action.button,
                    "state": action.state,
                    "clicks": action.clicks,
                    "x": self.cursor_x,
                    "y": self.cursor_y,
                },
            )
        if isinstance(action, MouseWheel):
            self.wheel_dx += action.delta_x
            self.wheel_dy += action.delta_y
            return AppliedEvent(
                self.tick_ms,
                action.action,
                {"delta_x": action.delta_x, "delta_y": action.delta_y},
            )
        if isinstance(action, KeyState):
            if action.state == "down":
                self.held_keys.add(action.key)
            elif action.state == "up":
                self.held_keys.discard(action.key)
            else:
                self.tick_ms += action.hold_ms
                self.held_keys.discard(action.key)
            return AppliedEvent(
                self.tick_ms,
                action.action,
                {
                    "key": action.key,
                    "state": action.state,
                    "hold_ms": action.hold_ms,
                    "held_keys": sorted(self.held_keys),
                },
            )
        if isinstance(action, WaitMs):
            self.tick_ms += action.ms
            return AppliedEvent(
                self.tick_ms,
                action.action,
                {"ms": action.ms, "held_keys": sorted(self.held_keys), "held_buttons": sorted(self.held_buttons)},
            )
        return AppliedEvent(
            self.tick_ms,
            "noop",
            {"held_keys": sorted(self.held_keys), "held_buttons": sorted(self.held_buttons)},
        )

    def apply_batch(
        self,
        batch: ActionBatch,
        *,
        width: int | None = None,
        height: int | None = None,
    ) -> list[AppliedEvent]:
        events: list[AppliedEvent] = []
        for tick in batch.ticks:
            for action in tick.actions:
                events.append(self.apply_action(action, width=width, height=height))
            self.tick_ms += tick.dt_ms
        return events
