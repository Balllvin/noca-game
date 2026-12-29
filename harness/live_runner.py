"""Live episode runner connecting GameEnv to an OpenAI/gemma4-mac-infer endpoint.

No local Mac Metal policy inference is started here. Callers supply an explicit
endpoint_url (e.g. Colab rollout server or future Mac playtest) or an injected
model_fn for CPU testing. Physics-only limits are enforced (no max_tokens clamp,
enable_thinking=True, repeat_penalty=1.0, loop detection only).
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import json
from typing import Any
import urllib.error
import urllib.request

from harness.env_base import GameEnv, GameObs, ReplayRecord, ReplayRecorder, Split
from harness.gemma4_format import (
    assert_natural_thinking_policy,
    build_game_turn_messages,
    detect_repetition_loop,
    parse_gemma4_response,
)
from harness.protocol import GAME_CONTROL_TOOL_SCHEMA

DEFAULT_SYSTEM_PROMPT = (
    "You are NOCA Game. Observe the rendered frame strictly as shown in pixels. "
    "Think naturally inside <|channel>thought ... <channel|>, then invoke exactly "
    "one game_control tool call with the latest state_id and 1..16 micro-ticks. "
    "Never invent unrendered HUD numbers and never attempt to terminate the episode."
)

ModelFn = Callable[[list[dict[str, Any]], dict[str, str]], str]


@dataclass(frozen=True)
class EpisodeSummary:
    game_id: str
    seed: int
    split: Split
    steps: int
    total_reward: float
    terminated: bool
    truncated: bool
    parse_errors: int
    loop_detected: bool
    replay: ReplayRecord
    events: list[str] = field(default_factory=list)


class OpenAIGameClient:
    """Minimal stdlib HTTP client for OpenAI-compatible / gemma4-mac-infer servers."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        model: str = "google/gemma-4-E2B-it",
        api_key: str | None = None,
        timeout_s: float = 120.0,
        max_seq_len: int = 0,
        enable_thinking: bool = True,
        think_budget: int | None = None,
        repeat_penalty: float = 1.0,
    ) -> None:
        assert_natural_thinking_policy(
            max_seq_len=max_seq_len,
            max_new_tokens=None,
            enable_thinking=enable_thinking,
            think_budget=think_budget,
            repeat_penalty=repeat_penalty,
        )
        base = endpoint_url.rstrip("/")
        if not base.endswith("/v1/chat/completions"):
            base = f"{base}/v1/chat/completions"
        self.url = base
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s

    def __call__(self, messages: list[dict[str, Any]], headers: dict[str, str]) -> str:
        # Deliberately omit max_tokens / max_completion_tokens (physics-only rule).
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": [GAME_CONTROL_TOOL_SCHEMA],
            "tool_choice": "auto",
            "temperature": 0.0,
            "repeat_penalty": 1.0,
            "enable_thinking": True,
            "stream": False,
        }
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        req_headers = {"Content-Type": "application/json", **headers}
        if self.api_key:
            req_headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=body, headers=req_headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Inference endpoint HTTP {exc.code}: {err_body[:400]}") from exc
        choice = data["choices"][0]
        msg = choice.get("message") or {}
        reasoning = str(msg.get("reasoning_content") or "").strip()
        tool_calls = msg.get("tool_calls") or []
        parts: list[str] = []
        if reasoning:
            parts.append(f"<|channel>thought\n{reasoning}\n<channel|>")
        if tool_calls:
            fn = tool_calls[0].get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, Mapping):
                args_str = json.dumps(raw_args, sort_keys=True, separators=(",", ":"))
            else:
                args_str = str(raw_args or "{}")
            parts.append(f"<|tool_call>call:{name}{args_str}<tool_call|>")
        elif msg.get("content"):
            parts.append(str(msg["content"]))
        return "".join(parts)


def _obs_to_data_url(obs: GameObs) -> str:
    b64 = base64.b64encode(obs.rgb_png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"


def run_episode(
    env: GameEnv,
    model_fn: ModelFn,
    *,
    seed: int,
    split: Split = "train",
    max_env_steps: int = 200,
    max_parse_retries: int = 2,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    history_window: int = 6,
) -> EpisodeSummary:
    """Run one complete episode with recoverable retry hints and loop detection."""
    if max_env_steps <= 0:
        raise ValueError(f"max_env_steps must be positive, got {max_env_steps}.")
    obs = env.reset(seed=seed, split=split)
    recorder = ReplayRecorder(obs, metadata={"history_window": history_window})
    history: list[dict[str, Any]] = []
    total_reward = 0.0
    parse_errors = 0
    loop_detected = False
    terminated = False
    truncated = False
    steps = 0
    events: list[str] = []

    for _ in range(max_env_steps):
        prefix_key = f"noca-game:{obs.game_id}:{split}:{seed}"
        headers = {
            "X-Vision-Tier": str(obs.vision_tier),
            "X-Sun-Prefix-Key": prefix_key,
        }
        accepted_batch = None
        last_raw = ""
        retry_history = list(history[-history_window:]) if history_window > 0 else []

        for attempt in range(max_parse_retries + 1):
            messages = build_game_turn_messages(
                system_prompt=system_prompt,
                image_data_url=_obs_to_data_url(obs),
                task_prompt=obs.task_prompt,
                visible_hud_note=obs.visible_hud_note,
                state_id=obs.state_id,
                width=obs.width,
                height=obs.height,
                vision_tier=obs.vision_tier,
                history=retry_history,
            )
            last_raw = model_fn(messages, headers)
            loop_hit, _ = detect_repetition_loop(last_raw)
            if loop_hit:
                loop_detected = True
                truncated = True
                break
            parsed = parse_gemma4_response(
                last_raw,
                width=obs.width,
                height=obs.height,
                expected_state_id=obs.state_id,
                require_tool_call=True,
            )
            if parsed.ok and parsed.action_batch is not None:
                accepted_batch = parsed.action_batch
                break
            parse_errors += 1
            if attempt < max_parse_retries:
                retry_history.append({"role": "assistant", "content": last_raw})
                retry_history.append(
                    {
                        "role": "tool",
                        "name": "game_control",
                        "content": parsed.to_retry_tool_response(expected_state_id=obs.state_id),
                    }
                )

        if loop_detected or accepted_batch is None:
            truncated = True
            events.append("loop_abort" if loop_detected else "parse_retry_exhausted")
            break

        res = env.step(accepted_batch)
        recorder.record(accepted_batch, res)
        total_reward += float(res.reward)
        events.append(res.event)
        steps += 1
        history.append(
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "game_control", "arguments": accepted_batch.to_dict()}}
                ],
            }
        )
        history.append(
            {
                "role": "tool",
                "name": "game_control",
                "content": {
                    "ok": res.is_legal,
                    "event": res.event,
                    "next_state_id": res.obs.state_id,
                },
            }
        )
        obs = res.obs
        terminated = bool(res.terminated)
        truncated = bool(res.truncated)
        if terminated or truncated:
            break
    else:
        truncated = True

    return EpisodeSummary(
        game_id=obs.game_id,
        seed=seed,
        split=split,
        steps=steps,
        total_reward=total_reward,
        terminated=terminated,
        truncated=truncated,
        parse_errors=parse_errors,
        loop_detected=loop_detected,
        replay=recorder.build(),
        events=events,
    )
